//! Lift: x86 -> IR (§7).
//!
//! Two levels (§7.1): an operand-lowering layer beneath the per-mnemonic lift.
//! Every operand is reduced to a [`Val`] via `lower_read` / `lower_write_target`
//! before an op is emitted; memory operands expand to effective-address arithmetic
//! (the single `effective_address` helper, §17.5) plus `Load`/`Store`.

pub(crate) mod fused;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use fused::{set_stack_fusion_for_test, take_fused_headers_for_test};
pub(crate) mod i8086;
pub(crate) mod legacy;
mod mmx;

use iced_x86::{
    Code, CodeSize, Decoder, DecoderError, DecoderOptions, Instruction, Mnemonic, OpKind, Register,
};

use crate::ir::{
    AesOp, BcdKind, BtOp, Cond, FPrec, FenceKind, FlagMask, FloatBinOp, FloatUnOp, GfniOp,
    HFloatOp, HIntOp, IrBlock, IrOp, IrRegion, LoopKind, MemOrder, PackedBinOp, PackedCvtKind,
    RegionCaps, RepKind, RmwOp, ShaOp, StrOp, Temp, TempGen, VKLogicOp, VLogicOp, Val, VpUnaryOp,
};
use crate::jit_abi::MAX_GUEST_ACCESS_DESCRIPTORS;
use crate::memory::Memory;
use crate::state::{iced_gpr_index, Reg};

mod control;
mod evex;
mod integer;
mod vector;

use control::*;
use integer::*;
use vector::*;

pub(crate) trait LiftBuffer: std::ops::DerefMut<Target = [IrOp]> {
    fn push(&mut self, op: IrOp);
    fn legacy_context(&self) -> Option<crate::MachineContext> {
        None
    }
    /// The selected catalogue entry, for a model whose lowering must not
    /// read another entry through the generation projection (decision-23 §2).
    fn model_profile(&self) -> Option<&'static crate::ModelProfile> {
        None
    }
    /// CR0.AM of the state the Machine block is lifted for; with CPL 3 it
    /// decides whether the 486 lowering keeps its alignment gate. A buffer
    /// that does not know it answers `true`, which keeps the gate.
    fn alignment_mask(&self) -> bool {
        true
    }
    /// The instruction's `kind` field as a value read when it executes
    /// (`LegacyOp::LiveField`), or `None` to bake the decoded value. Only a
    /// Machine proof lift asks for live fields (xj-to9.46).
    fn live_field(&mut self, _kind: LiveFieldKind, _tg: &mut TempGen) -> Option<Val> {
        None
    }
}

/// An instruction field that a lowering can read live (xj-to9.46): the
/// immediate operand, or the memory operand's displacement.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LiveFieldKind {
    Immediate,
    Displacement,
}
impl LiftBuffer for Vec<IrOp> {
    #[inline(always)]
    fn push(&mut self, op: IrOp) {
        Vec::push(self, op);
    }
}
struct BoundedOps<'a> {
    ops: &'a mut Vec<IrOp>,
    full: bool,
}
impl std::ops::Deref for BoundedOps<'_> {
    type Target = [IrOp];
    fn deref(&self) -> &[IrOp] {
        self.ops
    }
}
impl std::ops::DerefMut for BoundedOps<'_> {
    fn deref_mut(&mut self) -> &mut [IrOp] {
        self.ops
    }
}
impl LiftBuffer for BoundedOps<'_> {
    fn push(&mut self, op: IrOp) {
        if self.ops.len() < self.ops.capacity() {
            self.ops.push(op);
        } else {
            self.full = true;
        }
    }
}

/// Guest decode/lift context (§17.3): the effective operand/address-size default a
/// block of bytes decodes and lifts under. This is a *decode context*, not the
/// architectural mode register — a value threaded from Vm construction through the
/// dispatcher into the decoder, keeping the literal `64` out of `Decoder::new`. It is
/// also block-cache key material (§17.4, `BlockKey`): the same bytes decode
/// differently per mode, so each mode gets its own translation.
///
/// `Compat32` (32-bit protected/compat, flat segments) wires 32-bit control-flow and
/// stack semantics here: EIP truncation on jmp/jcc/call/ret, 4-byte push/pop/call
/// frames (2-byte under 66h), and ESP wrap mod 2^32.
///
/// `Real16` (16-bit real mode, §17.6 sub-seam a) wires 16-bit decode + segmented
/// addressing + near intra-segment control flow for straight-line code: IP/SP wrap at
/// 2^16, 2-byte push/pop/call frames, and every memory access is `segment_base +
/// (offset & 0xFFFF)`. Segment bases are `selector << 4` (no descriptor tables). The
/// code-fetch model keeps `CpuState.rip` holding the 16-bit **IP** (offset within CS);
/// the dispatcher forms the physical fetch address `cs_base + (rip & 0xFFFF)` and keys
/// the block cache on it, so blocks never collide across segments (§17.4). This
/// sub-seam does NOT model interrupts, `int`/`iret`, far `jmp`/`call`, or mode
/// switches — those return the existing `Exit`/`Unsupported`.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum CpuMode {
    Long64,
    Compat32,
    Real16,
}

impl CpuMode {
    pub fn bits(self) -> u32 {
        match self {
            CpuMode::Long64 => 64,
            CpuMode::Compat32 => 32,
            CpuMode::Real16 => 16,
        }
    }

    /// `true` when the instruction-pointer and stack-pointer wrap at 2^32 (§16, §17.3):
    /// Compat32 truncates every computed EIP/ESP to 32 bits. Long mode does not.
    /// Real16 wraps at 2^16 instead (see [`Self::wraps_16`]).
    fn wraps_32(self) -> bool {
        matches!(self, CpuMode::Compat32)
    }

    /// `true` when the IP and SP wrap at 2^16 (§17.6): Real16 truncates every computed
    /// IP/SP and 16-bit effective offset to 16 bits. The 16-bit *effective-address*
    /// wrap is already applied by the address-size mask logic in
    /// [`effective_address_no_segment`] (2-byte base/index registers); this flag drives
    /// the control-flow (IP) and stack-pointer (SP) wraps.
    fn wraps_16(self) -> bool {
        matches!(self, CpuMode::Real16)
    }
}

/// A destination a result can be written to (§7.1).
pub enum WriteTarget {
    Reg {
        reg: Reg,
        size: u8,
    },
    Mem {
        addr: Val,
        size: u8,
    },
    /// A high-byte register (AH/BH/CH/DH — bits 8–15 of a GPR). Written by a
    /// read-mask-merge sequence on the parent; not expressible as a `Reg`.
    HighByte {
        parent: Reg,
    },
}

#[derive(Clone, Copy)]
pub(crate) enum FetchFailure {
    Memory(crate::MemTrap),
    Policy(crate::FetchVerdict),
}

// Initialized prefix only: refills touch the next page/region only after iced
// reports NoMoreBytes. An incomplete instruction is decoded again after refill.
struct FetchWindow<const CAP: usize> {
    bytes: std::mem::MaybeUninit<[u8; CAP]>,
    len: usize,
    limit: usize,
    stopped: bool,
    failure: Option<FetchFailure>,
    approved_page: Option<u64>,
}
impl<const CAP: usize> FetchWindow<CAP> {
    fn new(mode: CpuMode, ip: u64) -> Self {
        Self {
            bytes: std::mem::MaybeUninit::uninit(),
            len: 0,
            // SDM Vol 3A §7.15, Event 13; Vol 3B §23.1.4, Table 23-1: a fetch beyond
            // the real-mode CS limit raises #GP, even if linear RAM exists there.
            limit: if mode.wraps_16() {
                CAP.min((0x1_0000 - ip) as usize)
            } else {
                CAP
            },
            stopped: false,
            failure: None,
            approved_page: None,
        }
    }
    fn code(&self) -> &[u8] {
        // SAFETY: refill initializes exactly this prefix; no guest slice escapes.
        unsafe { std::slice::from_raw_parts(self.bytes.as_ptr().cast(), self.len) }
    }
    fn refill<const WATCH: bool>(
        &mut self,
        mem: &Memory,
        start: u64,
        source: Option<&crate::memory::LiftSource<'_>>,
    ) -> bool {
        if self.stopped || self.len == self.limit {
            return false;
        }
        let at = start + self.len as u64;
        let mut chunk = match mem.fetch_chunk_len(
            at,
            (self.limit - self.len).min(if self.len == 0 { 128 } else { CAP }),
        ) {
            Ok(chunk) => chunk,
            Err(trap) => {
                self.failure = Some(FetchFailure::Memory(trap));
                self.stopped = true;
                return false;
            }
        };
        if let Some(policy) = &mem.fetch_policy {
            let verdict = policy.region_verdict(at, mem);
            if verdict != crate::FetchVerdict::Allow {
                self.failure = Some(FetchFailure::Policy(verdict));
                self.stopped = true;
                return false;
            }
            let page = at >> crate::memory::CODE_PAGE_BITS;
            if self.approved_page != Some(page) {
                let verdict = policy.approve(page, mem);
                if verdict != crate::FetchVerdict::Allow {
                    self.failure = Some(FetchFailure::Policy(verdict));
                    self.stopped = true;
                    return false;
                }
                self.approved_page = Some(page);
            }
            chunk = chunk.min(
                (crate::memory::CODE_PAGE_SIZE - (at % crate::memory::CODE_PAGE_SIZE)) as usize,
            );
        }
        if WATCH {
            source.unwrap().watch(at, chunk);
        }
        // SAFETY: this writable tail is disjoint from the initialized prefix.
        // No reference to its uninitialized bytes is formed before the copy.
        let out = unsafe { self.bytes.as_mut_ptr().cast::<u8>().add(self.len) };
        match unsafe { mem.fetch_code_into(at, out, chunk) } {
            Ok(copied) => {
                if WATCH {
                    // SAFETY: the copy initialized exactly this prefix of the tail.
                    source
                        .unwrap()
                        .record(at, unsafe { std::slice::from_raw_parts(out, copied) });
                }
                self.len += copied;
                self.stopped = copied < chunk;
                if self.stopped {
                    self.failure = Some(FetchFailure::Memory(crate::MemTrap::HostFault));
                }
                copied > 0
            }
            Err(trap) => {
                self.failure = Some(FetchFailure::Memory(trap));
                self.stopped = true;
                false
            }
        }
    }
}

/// Lift errors are mapped to `Exit` in the dispatcher, never to a panic (§7.3).
#[derive(Debug)]
pub enum LiftError {
    /// Decoded by iced, but the lift does not handle it yet.
    Unsupported { addr: u64, bytes: [u8; 15], len: u8 },
    /// Instruction fetch failed; `addr` is the first unavailable physical byte
    /// (unmapped or Trap). Invalid opcodes lift to #UD; over-length instructions to #GP.
    DecodeFault { addr: u64 },
}

/// Bytes fetched per block-lift attempt. A block ends at its first control-flow
/// instruction, so this only bounds a *branchless* stretch: one exceeding it is cut
/// at the last complete instruction and falls through to a continuation block (see
/// `lift_block`). 4 KiB (one page) comfortably holds any real basic block.
pub(crate) const BLOCK_FETCH_WINDOW: usize = 4096;

/// The physical code-fetch address and the decode IP for a lift.
///
/// In Long64/Compat32 these are the same value: `rip` is a flat linear address that is
/// both where code is fetched and the IP the decoder resolves branch targets against.
///
/// In Real16 (§17.6) they differ: `rip` holds the 16-bit **IP** offset within CS, while
/// code is fetched from the physical address `cs_base + (IP & 0xFFFF)`. Splitting them
/// lets iced decode under the 16-bit IP (so `near_branch_target()` wraps correctly to a
/// 16-bit offset) while the private fetch window reads the right physical bytes.
#[derive(Copy, Clone)]
pub struct FetchAddr {
    /// Physical linear address the code bytes are read from.
    pub pa: u64,
    /// The IP the decoder resolves against (== `pa` outside Real16).
    pub ip: u64,
}

impl FetchAddr {
    /// A flat address where fetch-PA and decode-IP coincide (Long64/Compat32, and the
    /// degenerate Real16 case CS = 0).
    pub fn flat(addr: u64) -> Self {
        Self { pa: addr, ip: addr }
    }

    /// Real-mode split (§17.6): decode IP is the 16-bit offset `ip`; the physical fetch
    /// address is `cs_base + ip`, with `cs_base = cs_selector << 4`.
    pub fn real16(cs_selector: u16, ip: u16) -> Self {
        let ip = ip as u64;
        Self {
            pa: ((cs_selector as u64) << 4) + ip,
            ip,
        }
    }

    /// The fetch/decode address to pass to lift for a mode + guest `rip`.
    pub fn for_mode(mode: CpuMode, rip: u64, cs: u16) -> Self {
        match mode {
            CpuMode::Real16 => Self::real16(cs, rip as u16),
            _ => Self::flat(rip),
        }
    }
}

/// Decoder validity policy per mode. Long64/Compat32 use the strict default
/// (`DecoderOptions::NONE`). Real16 uses `NO_INVALID_CHECK` to match the 80286's
/// permissiveness (§17.6): the 286 (like the 8086) does NOT raise `#UD` for a `LOCK`
/// prefix on a register operand — that check is 486+ — so `lock add ah,ch` must
/// execute, not fault-to-decode. It also lets `8E /1` (`mov cs, r/m16`) decode so the
/// lift can raise the architectural `#UD` for it, rather than a spurious decode fault.
pub(crate) fn decoder_options(mode: CpuMode) -> u32 {
    if mode.wraps_16() {
        DecoderOptions::NO_INVALID_CHECK
    } else {
        DecoderOptions::NONE
    }
}

/// iced reports both length exhaustion and a complete invalid 15-byte encoding as
/// `InvalidInstruction`. Probe the first 15 bytes with length-neutral prefixes
/// removed: needing more bytes still means the original exceeded the limit.
/// Prefix formats: SDM Vol 2A §§2.1.1, 2.2.1; maximum length: §2.3.11.
fn exceeds_length_limit(code: &[u8], mode: CpuMode) -> bool {
    let prefix_len = code
        .iter()
        .take_while(|&&b| {
            matches!(
                b,
                0x26 | 0x2e | 0x36 | 0x3e | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3
            ) || (mode == CpuMode::Long64 && matches!(b, 0x40..=0x4f))
        })
        .count();
    let mut probe = [0; 15];
    let mut probe_len = 0;
    for (i, &b) in code[..prefix_len].iter().enumerate() {
        let later = &code[i + 1..prefix_len];
        let keep = match b {
            0x66 | 0x67 => !later.contains(&b),
            0xf2 | 0xf3 => !later.iter().any(|b| matches!(b, 0xf2 | 0xf3)),
            0x40..=0x4f => i + 1 == prefix_len,
            _ => false, // LOCK and segment overrides do not change field lengths.
        };
        if keep {
            probe[probe_len] = b;
            probe_len += 1;
        }
    }
    let suffix = &code[prefix_len..];
    probe[probe_len..probe_len + suffix.len()].copy_from_slice(suffix);
    probe_len += suffix.len();
    let mut decoder = Decoder::new(mode.bits(), &probe[..probe_len], decoder_options(mode));
    let _ = decoder.decode();
    decoder.last_error() == DecoderError::NoMoreBytes
}

/// SDM Vol 3A §7.15, Event 6; AMD APM Vol 2 §8.2.7: an invalid opcode
/// raises #UD (vector 6), with saved IP on that instruction. Real16 delivers it
/// through the IVT (§17.6); flat modes surface the existing exception exit.
/// SDM Vol 3A §7.15, Event 13: exceeding 15 bytes raises #GP(0),
/// with saved IP on that instruction. A decoded lifter gap remains `Unsupported`;
/// missing bytes remain `DecodeFault` unless they exceed the Real16 CS limit.
fn emit_decode_exception(
    insn: &Instruction,
    last_error: DecoderError,
    code: &[u8],
    mode: CpuMode,
    ops: &mut impl LiftBuffer,
) -> bool {
    if mode.wraps_16() && last_error == DecoderError::NoMoreBytes && insn.next_ip() == 0x1_0000 {
        // The bounded fetch window ended inside this instruction at CS:FFFF.
        // SDM Vol 3A §7.15, Event 13; Vol 3B §23.1.4, Table 23-1:
        // segment overrun is #GP through the IVT, saving the faulting IP.
        push_real16_fault(insn, mode, 13, ops);
        true
    } else if last_error == DecoderError::InvalidInstruction {
        let vector = if insn.len() == 15 && exceeds_length_limit(code, mode) {
            13
        } else {
            6
        };
        if mode.wraps_16() {
            push_real16_fault(insn, mode, vector, ops);
        } else {
            ops.push(IrOp::InsnStart {
                guest_addr: insn.ip(),
            });
            ops.push(IrOp::Trap { vector, advance: 0 });
        }
        true
    } else {
        false
    }
}

/// The 80286 aborts any instruction longer than 10 bytes with `#GP` (vector 13) — a
/// real-mode fetch/decode limit neither the 8086 nor later CPUs enforce. Such an encoding
/// is only reachable by padding with redundant prefixes; the 286 detects the overrun and
/// faults before the instruction executes. `#UD` still wins for a genuinely invalid
/// opcode that also happens to be overlong (checked first).
const MAX_INSN_LEN_286: u32 = 10;

/// Push a real-mode in-guest fault gate (`InsnStart` + `IntGate`) for `insn`, saving the
/// faulting instruction itself as the return IP (these are all faults, restartable by
/// `iret`). Shared by the #UD (invalid opcode) and 286 instruction-length #GP paths.
fn push_real16_fault(insn: &Instruction, mode: CpuMode, vector: u8, ops: &mut impl LiftBuffer) {
    ops.push(IrOp::InsnStart {
        guest_addr: insn.ip(),
    });
    ops.push(IrOp::IntGate {
        vector,
        saved_ip: mask_pc(insn.ip(), mode),
    });
}

// Bound distinct (instruction owner, direction, transfer width) descriptors,
// rather than transfers: vector chunks share a width and direction. Helper-only
// memory ops are counted too, conservatively. Reverse-subtract atomics emit both
// an initial read and a read/write CAS; other memory IR ops need at most one.
pub(crate) fn guest_access_descriptors(ops: &[IrOp]) -> usize {
    use IrOp::*;
    ops.iter()
        .map(|op| match op {
            IrOp::Legacy(_) => 0,
            AtomicRmw {
                op: RmwOp::Rsub, ..
            } => 2,
            Load { .. }
            | Store { .. }
            | X87 { .. }
            | FxState { .. }
            | XState { .. }
            | AtomicRmw { .. }
            | AtomicCas { .. }
            | AtomicCasPair { .. }
            | VLoad { .. }
            | VStore { .. }
            | VPackedBinM { .. }
            | VLogicM { .. }
            | VBlendWM { .. }
            | VFmaM { .. }
            | VAesM { .. }
            | VAesImcM { .. }
            | VAesKeygenM { .. }
            | VShaM { .. }
            | VGfniM { .. }
            | VPclmulM { .. }
            | VPsignM { .. }
            | VPackWideM { .. }
            | VPMaddM { .. }
            | VShuffle16M { .. }
            | VShufpsM { .. }
            | VPshufbM { .. }
            | VAlignrM { .. }
            | VUnpackLowM { .. }
            | VLoadWide { .. }
            | VStoreWide { .. }
            | VMaskLoadMem { .. }
            | VMaskStoreMem { .. }
            | VGather { .. }
            | VVecMaskLoadMem { .. }
            | VVecMaskStoreMem { .. }
            | VLogic256M { .. }
            | VLogicWideM { .. }
            | VPopcntM { .. }
            | VExtractLaneWideM { .. }
            | VPcmpStrM { .. }
            | VPcmpStrMaskM { .. }
            | VInsertPsM { .. }
            | VInsertPsM3 { .. }
            | VDppsM { .. }
            | VPMovExtendM { .. }
            | VPBlendVM { .. }
            | VPBlendVXM { .. }
            | VBlendIM { .. }
            | VDppdM { .. }
            | VDp3M { .. }
            | VPRoundM { .. }
            | VShiftRegM { .. }
            | VGf2p8M { .. }
            | VPTernlogM { .. }
            | VPackedBin256M { .. }
            | VPackedWideM { .. }
            | VBroadcastM { .. }
            | VBroadcastLaneM { .. }
            | VPCmpToMaskM { .. }
            | VPTestToMaskM { .. }
            | VPmovNarrowMem { .. }
            | VPermT2M { .. }
            | VPerm1M { .. }
            | VInsert128M { .. }
            | VPshufb256M { .. }
            | VPermilVarM { .. }
            | VPerm2i128M { .. }
            | VShiftVarM { .. }
            | VCvtPs2PhM { .. }
            | VPtestM { .. }
            | VFloatBinM { .. }
            | VFloatUnaryM { .. }
            | VHFloatM { .. }
            | VHIntM { .. }
            | VFloatCmpMaskM { .. }
            | VFloatCmpMask256M { .. }
            | VMpsadbwM { .. }
            | VFloatBin256M { .. }
            | VFloatUnary256M { .. }
            | VPackedCvt256M { .. }
            | VShufps256M { .. }
            | VUnpack256M { .. }
            | VLoadHalf { .. }
            | VStoreHalf { .. }
            | Call { .. }
            | Ret { .. }
            | PushFlags { .. } => 1,
            InsnStart { .. }
            | CheckAlign { .. }
            | ReadReg { .. }
            | WriteReg { .. }
            | Add { .. }
            | Sub { .. }
            | Adc { .. }
            | Adox { .. }
            | Sbb { .. }
            | And { .. }
            | Or { .. }
            | Xor { .. }
            | Shl { .. }
            | Shr { .. }
            | Sar { .. }
            | DoubleShift { .. }
            | Rol { .. }
            | Ror { .. }
            | Rcl { .. }
            | Rcr { .. }
            | Sext { .. }
            | Bswap { .. }
            | Mul { .. }
            | Div { .. }
            | GetCond { .. }
            | Bt { .. }
            | Cpuid
            | ReadTsc { .. }
            | Random { .. }
            | Xgetbv
            | Popcnt { .. }
            | Crc32 { .. }
            | BitScan { .. }
            | Bmi { .. }
            | VMov { .. }
            | VMov256 { .. }
            | VFromGpr { .. }
            | VToGpr { .. }
            | VReadChunk { .. }
            | VWriteChunk { .. }
            | VLogic { .. }
            | VPackedBin { .. }
            | VPackedShift { .. }
            | VByteShift { .. }
            | VShuffle32 { .. }
            | VBlendW { .. }
            | VBlendD { .. }
            | VFma { .. }
            | VAes { .. }
            | VAesImc { .. }
            | VAesKeygen { .. }
            | VSha { .. }
            | VGfni { .. }
            | MmxRead { .. }
            | MmxWrite { .. }
            | MmxState { .. }
            | MmxCompute { .. }
            | MmxConvert { .. }
            | Movq2dq { .. }
            | Movdq2q { .. }
            | VPclmul { .. }
            | VPsign { .. }
            | VPackWide { .. }
            | VPMAddWd { .. }
            | VPMadd { .. }
            | VShuffle32Wide { .. }
            | VShuffle16 { .. }
            | VShufps { .. }
            | VPshufb { .. }
            | VPshufbWide { .. }
            | VAlignr { .. }
            | VUnpackLow { .. }
            | VPackUsWB { .. }
            | VInsertW { .. }
            | VExtractW { .. }
            | VExtractLane { .. }
            | VInsertLane { .. }
            | VMoveMaskB { .. }
            | VMoveMaskFp { .. }
            | VZeroUpper { .. }
            | VZeroUpperAll { .. }
            | VMovWide { .. }
            | VMaskMov { .. }
            | VLogic256 { .. }
            | VLogicWide { .. }
            | VPopcnt { .. }
            | VInsertLaneWide { .. }
            | VExtractLaneWide { .. }
            | VPcmpStr { .. }
            | VPcmpStrMask { .. }
            | VInsertPs { .. }
            | VInsertPs3 { .. }
            | VDpps { .. }
            | VAlign { .. }
            | VPMovExtend { .. }
            | VPMovExtendWide { .. }
            | VPAbs { .. }
            | VpUnaryLane { .. }
            | VpBlendm { .. }
            | VShuffLane { .. }
            | VpMultishift { .. }
            | VPBlendV { .. }
            | VPBlendVX { .. }
            | VBlendI { .. }
            | VDppd { .. }
            | VDp3 { .. }
            | VPRound { .. }
            | VMaskedLogic { .. }
            | VMaskedPacked { .. }
            | VMaskedShift { .. }
            | VShiftReg { .. }
            | VShiftVar { .. }
            | VGf2p8 { .. }
            | VPTernlog { .. }
            | VPackedBin256 { .. }
            | VPackedWide { .. }
            | VMoveMaskB256 { .. }
            | VBroadcast { .. }
            | VBroadcastGpr { .. }
            | VBroadcastLane { .. }
            | VPCmpToMask { .. }
            | VPTestToMask { .. }
            | VKOrTest { .. }
            | VKFromGpr { .. }
            | VKToGpr { .. }
            | VKMovKK { .. }
            | VKUnpack { .. }
            | VKBinOp { .. }
            | VKNot { .. }
            | VKShift { .. }
            | VPmovNarrow { .. }
            | VPermT2 { .. }
            | VPerm1 { .. }
            | VInsert128 { .. }
            | VExtract128 { .. }
            | VPshufb256 { .. }
            | VPackedShift256 { .. }
            | VPermq { .. }
            | VPermd { .. }
            | VPermilVar { .. }
            | VPerm2i128 { .. }
            | VPalignr256 { .. }
            | VPtest { .. }
            | VTestFp { .. }
            | VFloatBin { .. }
            | VHFloat { .. }
            | VHInt { .. }
            | VFloatMov { .. }
            | VFloatCmp { .. }
            | VFloatCmpMask { .. }
            | VFloatCmpMask256 { .. }
            | VCvtFromInt { .. }
            | VCvtToInt { .. }
            | VCvtFloat { .. }
            | VPackedCvt { .. }
            | VPhMinPosUw { .. }
            | VMpsadbw { .. }
            | VCvtPh2Ps { .. }
            | VCvtPs2Ph { .. }
            | VPackedCvtWide256 { .. }
            | VFloatUnary { .. }
            | VFloatBin256 { .. }
            | VFloatUnary256 { .. }
            | VPackedCvt256 { .. }
            | VShufps256 { .. }
            | VUnpack256 { .. }
            | VMoveHalf { .. }
            | SetDf { .. }
            | SetIf { .. }
            | SetSsShadow
            | RestoreFlags { .. }
            | ReadSelector { .. }
            | CheckIretNt
            | CheckIret { .. }
            | Unsupported { .. }
            | PushfReal
            | PopfReal
            | IntGate { .. }
            | IntoGate { .. }
            | BoundGate { .. }
            | SegLimitCheck { .. }
            | IretReal
            | SetCf { .. }
            | Bcd { .. }
            | LoopCx { .. }
            | FarJump { .. }
            | FarCall { .. }
            | FarRet { .. }
            | RepString { .. }
            | RepStringReal { .. }
            | Lahf
            | Sahf
            | PushaReal
            | PopaReal
            | EnterReal { .. }
            | Jump { .. }
            | Branch { .. }
            | Syscall { .. }
            | Fence { .. }
            | Hlt
            | Trap { .. }
            | GetMxcsr { .. }
            | SetMxcsr { .. }
            | PortString { .. }
            | PortIo { .. } => 0,
        })
        .sum()
}

/// Lift a single basic block starting at `at` (§7.3).
///
/// The block ends at the first control-flow instruction (per iced's flow-control
/// classification, not a hand list), before the guest-access descriptor limit,
/// at the Real16 IP wrap, or when the mapped code runs out. `TempGen`
/// grows across the whole block. Emits `IrOp::InsnStart` at each instruction
/// boundary so a mid-block trap can set RIP to the faulting instruction (§8, §16).
///
/// The block's `guest_start`/`InsnStart` addresses are decode-IPs (`at.ip`), so in
/// Real16 they are the 16-bit IP the dispatcher writes back into `rip` — never the
/// physical fetch address.
pub fn lift_block(mem: &Memory, at: FetchAddr, mode: CpuMode) -> Result<IrBlock, LiftError> {
    lift_block_with_fault(mem, at, mode, &mut None)
}

pub(crate) fn lift_block_with_fault(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
) -> Result<IrBlock, LiftError> {
    let source = crate::memory::LiftSource::new(mem);
    lift_block_watched(mem, at, mode, details, &source)
}

pub(crate) fn lift_block_watched(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
    source: &crate::memory::LiftSource<'_>,
) -> Result<IrBlock, LiftError> {
    lift_block_context(mem, at, mode, details, source, None)
}

pub(crate) fn lift_block_context(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
    source: &crate::memory::LiftSource<'_>,
    context: Option<crate::MachineContext>,
) -> Result<IrBlock, LiftError> {
    lift_block_ops(mem, at, mode, details, source, context, Vec::new())
}

/// [`lift_block_watched`] into `ops`, an empty list whose capacity the
/// block keeps (xj-to9.71).
pub(crate) fn lift_block_reusing(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
    source: &crate::memory::LiftSource<'_>,
    ops: Vec<IrOp>,
) -> Result<IrBlock, LiftError> {
    lift_block_ops(mem, at, mode, details, source, None, ops)
}

fn lift_block_ops(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
    source: &crate::memory::LiftSource<'_>,
    context: Option<crate::MachineContext>,
    mut ops: Vec<IrOp>,
) -> Result<IrBlock, LiftError> {
    loop {
        let permit = mem.fetch_permit();
        *details = None;
        let result = lift_block_attempt(
            mem,
            at,
            mode,
            details,
            source,
            context,
            std::mem::take(&mut ops),
        );
        let valid = source.validate();
        if valid && permit.as_ref().is_none_or(|p| p.is_current()) {
            return result;
        }
        // A retry refills the discarded attempt's list.
        if let Ok(block) = result {
            ops = block.ops;
            ops.clear();
        }
    }
}

/// The capacity a list of ops grown one entry at a time from empty has once
/// it held `peak` entries: amortized doubling from four (pinned by
/// `fresh_capacity_is_the_growth_of_an_empty_list`).
fn fresh_capacity(peak: usize) -> usize {
    if peak == 0 {
        0
    } else {
        peak.next_power_of_two().max(4)
    }
}

fn lift_block_attempt(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
    source: &crate::memory::LiftSource<'_>,
    context: Option<crate::MachineContext>,
    mut ops: Vec<IrOp>,
) -> Result<IrBlock, LiftError> {
    debug_assert!(ops.is_empty());
    // A reused list (xj-to9.71) must end at the capacity a fresh one would
    // have: the cache's memory statistics count op capacity. Every lowering
    // grows the list one op at a time; it shrinks only by truncation.
    let reused = ops.capacity() != 0;
    let mut peak = 0;
    let start = at.ip;
    let mut window = FetchWindow::<BLOCK_FETCH_WINDOW>::new(mode, start);
    if !window.refill::<true>(mem, at.pa, Some(source)) {
        *details = window.failure;
        return Err(LiftError::DecodeFault { addr: at.pa });
    }
    let code = window.code();
    let mut decoder = Decoder::with_ip(mode.bits(), code, start, decoder_options(mode));

    let mut tg = TempGen::new();
    let mut descriptors = 0;
    let mut mmx_sequence = mmx::Sequence::default();
    let mut icount = 0u32;
    let mut guest_len = 0u32;
    let mut insn = Instruction::default();

    loop {
        let position = decoder.position();
        if !decoder.can_decode() {
            if !window.refill::<true>(mem, at.pa, Some(source)) {
                break;
            }
            decoder = Decoder::with_ip(mode.bits(), window.code(), start, decoder_options(mode));
            decoder.set_position(position).unwrap();
            decoder.set_ip(start + position as u64);
        }
        let position = decoder.position();
        decoder.decode_out(&mut insn);
        if insn.is_invalid() && decoder.last_error() == DecoderError::NoMoreBytes {
            if window.refill::<true>(mem, at.pa, Some(source)) {
                decoder =
                    Decoder::with_ip(mode.bits(), window.code(), start, decoder_options(mode));
                decoder.set_position(position).unwrap();
                decoder.set_ip(start + position as u64);
                continue;
            }
            decoder = Decoder::with_ip(mode.bits(), window.code(), start, decoder_options(mode));
            decoder.set_position(position).unwrap();
            decoder.set_ip(start + position as u64);
            decoder.decode_out(&mut insn);
        }
        let code = window.code();
        if insn.is_invalid() {
            let offset = decoder.position() - insn.len();
            if emit_decode_exception(
                &insn,
                decoder.last_error(),
                &code[offset..decoder.position()],
                mode,
                &mut ops,
            ) {
                icount += 1;
                guest_len += insn.len() as u32;
                break;
            }
            // Execute the complete prefix before retrying a truncated instruction
            // with a fresh fetch window (or reporting its unavailable fetch byte).
            if decoder.last_error() == DecoderError::NoMoreBytes && guest_len > 0 {
                break;
            }
            // SDM Vol 3A §7.15, Event 14: CR2 names the unavailable byte,
            // while saved IP stays on the instruction that attempted the fetch.
            *details = window.failure;
            return Err(LiftError::DecodeFault {
                addr: at.pa + code.len() as u64,
            });
        }
        // 286 instruction-length limit: a valid but overlong (>10 byte) encoding raises
        // #GP in-guest before it executes (a prefix-padded encoding). #UD already won
        // above for an invalid opcode. Terminates the block on the faulting instruction.
        if mode.wraps_16() && insn.len() as u32 > MAX_INSN_LEN_286 {
            push_real16_fault(&insn, mode, 13, &mut ops);
            icount += 1;
            guest_len += insn.len() as u32;
            break;
        }
        let ops_start = ops.len();
        ops.push(IrOp::InsnStart {
            guest_addr: insn.ip(),
        });

        let lowered = if let Some(context) = context {
            let mut shared = legacy::ContextOps {
                ops: &mut ops,
                context,
                profile: None,
            };
            lift_insn(&insn, &mut shared, &mut tg, mode, &mut mmx_sequence)
        } else {
            lift_insn(&insn, &mut ops, &mut tg, mode, &mut mmx_sequence)
        };
        let terminated = match lowered {
            Ok(terminated) => terminated,
            Err(e) => {
                // Lowering can emit ops before discovering an unsupported operand.
                // None may execute; dispatch retries this instruction after the prefix.
                peak = peak.max(ops.len());
                ops.truncate(ops_start);
                if !lower_real16_esc_gap(&insn, code, start, mode, &mut ops, &mut tg)? {
                    if icount > 0 {
                        break;
                    }
                    return Err(refill_unsupported_bytes(e, code, start));
                }
                false
            }
        };
        mark_memory_accesses(&insn, mode, &mut ops[ops_start..]);
        fill_ir_bytes(&insn, code, start, &mut ops[ops_start..]);
        let instruction_descriptors = guest_access_descriptors(&ops[ops_start..]);
        if icount > 0 && descriptors + instruction_descriptors > MAX_GUEST_ACCESS_DESCRIPTORS {
            peak = peak.max(ops.len());
            ops.truncate(ops_start);
            break;
        }
        descriptors += instruction_descriptors;
        if mode == CpuMode::Real16 && fused::candidate(&insn) {
            fused::fuse_instruction(&mut ops, ops_start);
        }
        icount += 1;
        guest_len += insn.len() as u32;
        if terminated || (mode.wraps_16() && insn.next_ip() == 0x1_0000) {
            break;
        }
    }
    // A list reused for a block of another shape is replaced: one allocation
    // when the shape changes, none while a key relifts to the same ops.
    let fresh = fresh_capacity(peak.max(ops.len()));
    if reused && ops.capacity() != fresh {
        let mut exact = Vec::with_capacity(fresh);
        exact.append(&mut ops);
        ops = exact;
    }

    Ok(IrBlock {
        legacy_context: None,
        mode,
        guest_start: start,
        ops,
        temp_count: tg.count(),
        guest_len,
        icount,
        link_exit: false,
    })
}

/// Lift exactly one instruction at `start` into a single-instruction block (§5.2,
/// M4-T10). The dispatcher uses this to single-step the interpreter over an
/// instruction the JIT deferred (an MMIO access): the interpreter re-executes just
/// that instruction — trapping out, or consuming a pending MMIO value/ack on resume
/// — then hands control back to compiled code.
pub fn lift_one(mem: &Memory, at: FetchAddr, mode: CpuMode) -> Result<IrBlock, LiftError> {
    lift_one_with_fault(mem, at, mode, &mut None)
}

pub(crate) fn lift_one_with_fault(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
) -> Result<IrBlock, LiftError> {
    loop {
        let permit = mem.fetch_permit();
        *details = None;
        let result = lift_one_attempt(mem, at, mode, details);
        if permit.as_ref().is_none_or(|p| p.is_current()) {
            return result;
        }
    }
}

fn lift_one_attempt(
    mem: &Memory,
    at: FetchAddr,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
) -> Result<IrBlock, LiftError> {
    let start = at.ip;
    let mut window = FetchWindow::<15>::new(mode, start);
    if !window.refill::<false>(mem, at.pa, None) {
        *details = window.failure;
        return Err(LiftError::DecodeFault { addr: at.pa });
    }
    let code = window.code();
    let mut decoder = Decoder::with_ip(mode.bits(), code, start, decoder_options(mode));

    let mut ops = Vec::new();
    let mut tg = TempGen::new();
    let mut insn = Instruction::default();
    if !decoder.can_decode() {
        *details = window.failure;
        return Err(LiftError::DecodeFault { addr: at.pa });
    }
    loop {
        decoder.decode_out(&mut insn);
        if !insn.is_invalid() || decoder.last_error() != DecoderError::NoMoreBytes {
            break;
        }
        if !window.refill::<false>(mem, at.pa, None) {
            decoder = Decoder::with_ip(mode.bits(), window.code(), start, decoder_options(mode));
            decoder.decode_out(&mut insn);
            break;
        }
        decoder = Decoder::with_ip(mode.bits(), window.code(), start, decoder_options(mode));
    }
    let code = window.code();
    if insn.is_invalid() {
        if emit_decode_exception(
            &insn,
            decoder.last_error(),
            &code[..decoder.position()],
            mode,
            &mut ops,
        ) {
            return Ok(IrBlock {
                legacy_context: None,
                mode,
                guest_start: start,
                ops,
                temp_count: tg.count(),
                guest_len: insn.len() as u32,
                icount: 1,
                link_exit: false,
            });
        }
        *details = window.failure;
        return Err(LiftError::DecodeFault {
            addr: at.pa + code.len() as u64,
        });
    }
    // 286 instruction-length limit: a valid but overlong (>10 byte) encoding vectors #GP
    // in-guest before it executes (#UD above already handled an invalid opcode).
    if mode.wraps_16() && insn.len() as u32 > MAX_INSN_LEN_286 {
        push_real16_fault(&insn, mode, 13, &mut ops);
        return Ok(IrBlock {
            legacy_context: None,
            mode,
            guest_start: start,
            ops,
            temp_count: tg.count(),
            guest_len: insn.len() as u32,
            icount: 1,
            link_exit: false,
        });
    }
    if let Err(error) = lower_one::<false>(&insn, code, start, mode, &mut ops, &mut tg) {
        ops.clear();
        if !lower_real16_esc_gap(&insn, code, start, mode, &mut ops, &mut tg)? {
            return Err(error);
        }
    }

    Ok(IrBlock {
        legacy_context: None,
        mode,
        guest_start: start,
        ops,
        temp_count: tg.count(),
        guest_len: insn.len() as u32,
        icount: 1,
        link_exit: false,
    })
}

/// Preserve CPU operand checks even when the Present engine cannot execute ESC.
fn lower_real16_esc_gap(
    insn: &Instruction,
    code: &[u8],
    start: u64,
    mode: CpuMode,
    ops: &mut Vec<IrOp>,
    tg: &mut TempGen,
) -> Result<bool, LiftError> {
    let offset = insn.ip().wrapping_sub(start) as usize;
    let raw = &code[offset..offset + insn.len()];
    if mode != CpuMode::Real16 || !crate::x87::is_esc(raw) {
        return Ok(false);
    }
    let mut bytes = [0; 15];
    bytes[..raw.len()].copy_from_slice(raw);
    ops.push(IrOp::InsnStart {
        guest_addr: insn.ip(),
    });
    // Present exits here, before the absent-coprocessor operand checks.
    ops.push(IrOp::Unsupported {
        bytes,
        len: insn.len() as u8,
    });
    if (0..insn.op_count()).any(|i| insn.op_kind(i) == OpKind::Memory) {
        let offset = effective_address_no_segment(insn, ops, tg)?;
        // SDM Vol 2A §3.3 FBLD/FRSTOR, Real-Address Mode Exceptions:
        // the entire operand must fit. Vector 13 retains Real16's scalar policy;
        // see the documented SS divergence at `with_segment`.
        ops.push(IrOp::SegLimitCheck {
            alias_low16: true,
            offset,
            size: insn.memory_size().size() as u8,
            vector: 13,
            fault_ip: mask_pc(insn.ip(), mode),
        });
    }
    Ok(true)
}

fn lower_one<const CHILD: bool>(
    insn: &Instruction,
    code: &[u8],
    start: u64,
    mode: CpuMode,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Result<(), LiftError> {
    // IRET lowering uses a temporary heap vector and descriptor helpers.
    if CHILD
        && matches!(
            insn.mnemonic(),
            Mnemonic::Iret | Mnemonic::Iretd | Mnemonic::Iretq
        )
    {
        return Err(unsupported_insn(insn));
    }
    ops.push(IrOp::InsnStart {
        guest_addr: insn.ip(),
    });
    lift_insn(insn, ops, tg, mode, &mut mmx::Sequence::default())
        .map_err(|e| refill_unsupported_bytes(e, code, start))?;
    mark_memory_accesses(insn, mode, ops);
    fill_ir_bytes(insn, code, start, ops);

    Ok(())
}

/// Returns None while the decoder needs another fetch byte. Child fetch is
/// incremental, so an inaccessible byte past a complete instruction is never read.
pub(crate) fn lift_child(
    code: &[u8],
    start: u64,
    mode: CpuMode,
    ir: &mut IrBlock,
) -> Result<Option<bool>, LiftError> {
    let mut decoder = Decoder::with_ip(mode.bits(), code, start, decoder_options(mode));
    let insn = decoder.decode();
    if insn.is_invalid() && decoder.last_error() == DecoderError::NoMoreBytes {
        return Ok(None);
    }
    ir.ops.clear();
    let mut ops = BoundedOps {
        ops: &mut ir.ops,
        full: false,
    };
    let mut tg = TempGen::new();
    if !emit_decode_exception(&insn, decoder.last_error(), code, mode, &mut ops) {
        lower_one::<true>(&insn, code, start, mode, &mut ops, &mut tg)?;
    }
    let full = ops.full;
    ir.temp_count = tg.count();
    ir.mode = mode;
    ir.guest_start = start;
    ir.guest_len = insn.len() as u32;
    ir.icount = 1;
    Ok(Some(full))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{MemoryModel, Prot, RegionKind};

    // A reused op list is matched to `fresh_capacity`, so the cache's op
    // accounting equals a fresh lift's only while this holds for `Vec`.
    #[test]
    fn fresh_capacity_is_the_growth_of_an_empty_list() {
        let mut ops = Vec::new();
        assert_eq!(ops.capacity(), fresh_capacity(0));
        for peak in 1..=1024 {
            ops.push(IrOp::Hlt);
            assert_eq!(ops.capacity(), fresh_capacity(peak), "{peak} ops");
        }
    }

    // SMC relifts reuse a dropped block's list (xj-to9.71): a list of
    // another capacity ends as a fresh lift's, an equal one is kept.
    #[test]
    fn a_reused_op_list_ends_at_a_fresh_lift_capacity() {
        let mut mem = Memory::new(MemoryModel::Flat { size: 0x2_0000 });
        mem.map(0, 0x2_0000, Prot::RWX, RegionKind::Ram).unwrap();
        // mov byte [0x7c06],0x42; mov al,0; jmp 0x7c00
        mem.write_bytes(0x7c00, &[0xc6, 6, 6, 0x7c, 0x42, 0xb0, 0, 0xeb, 0xf7])
            .unwrap();
        let at = FetchAddr::real16(0, 0x7c00);
        let fresh = lift_block(&mem, at, CpuMode::Real16).unwrap().ops;
        for capacity in [1, 4, fresh.capacity(), 64] {
            let source = crate::memory::LiftSource::new(&mem);
            let reused = Vec::with_capacity(capacity);
            let lifted = lift_block_reusing(&mem, at, CpuMode::Real16, &mut None, &source, reused)
                .unwrap()
                .ops;
            assert_eq!(lifted.len(), fresh.len());
            assert_eq!(lifted.capacity(), fresh.capacity(), "reused {capacity}");
        }
    }

    #[test]
    fn mmx_sequences_check_once_and_transition_before_commit() {
        // SDM Vol 3A §§15.2, 15.5.1: MMX cannot raise a new pending x87
        // exception. Any x87 instruction/restore ends that knowledge.
        for (bytes, states, waits) in [
            (&[0x0f, 0xef, 0xc0, 0x0f, 0xef, 0xc9, 0xf4][..], 1, 1),
            (
                &[0x0f, 0xef, 0xc0, 0x0f, 0x77, 0x0f, 0xef, 0xc9, 0xf4],
                3,
                2,
            ),
            (
                &[0x0f, 0xef, 0xc0, 0xd9, 0xe8, 0x0f, 0xef, 0xc9, 0xf4],
                2,
                2,
            ),
            // FXRSTOR terminates this block; its continuation is tested below.
            (
                &[0x0f, 0xef, 0xc0, 0x0f, 0xae, 0x08, 0x0f, 0xef, 0xc9, 0xf4],
                1,
                1,
            ),
            (
                &[0xf2, 0x0f, 0xd6, 0xc0, 0xf3, 0x0f, 0xd6, 0xc9, 0xf4],
                1,
                1,
            ),
            (&[0x66, 0x0f, 0x2a, 0x00, 0xf4], 0, 0),
        ] {
            let mem = mem_with(bytes);
            let block = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).unwrap();
            assert_eq!(
                block
                    .ops
                    .iter()
                    .filter(|o| matches!(o, IrOp::MmxState { .. }))
                    .count(),
                states,
                "{bytes:02x?}"
            );
            assert_eq!(
                block
                    .ops
                    .iter()
                    .filter(|o| matches!(
                        o,
                        IrOp::X87 {
                            kind: crate::x87::FpuKind::Fwait,
                            ..
                        }
                    ))
                    .count(),
                waits,
                "{bytes:02x?}"
            );
            if block.guest_len < bytes.len() as u32 {
                let continuation = lift_block(
                    &mem,
                    FetchAddr::flat(BASE + u64::from(block.guest_len)),
                    CpuMode::Long64,
                )
                .unwrap();
                assert_eq!(
                    continuation
                        .ops
                        .iter()
                        .filter(|o| matches!(o, IrOp::MmxState { empty: false }))
                        .count(),
                    1
                );
                assert!(matches!(
                    continuation.ops[1],
                    IrOp::X87 {
                        kind: crate::x87::FpuKind::Fwait,
                        ..
                    }
                ));
            }
        }
        for bytes in [
            &[0x0f, 0xef, 0x00, 0xf4][..],
            &[0x66, 0x0f, 0x2d, 0x00, 0xf4],
            &[0x0f, 0x7f, 0x00, 0xf4],
        ] {
            let mem = mem_with(bytes);
            let block = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).unwrap();
            let transition = block
                .ops
                .iter()
                .position(|o| matches!(o, IrOp::MmxState { empty: false }))
                .unwrap();
            let wait = block
                .ops
                .iter()
                .position(|o| {
                    matches!(
                        o,
                        IrOp::X87 {
                            kind: crate::x87::FpuKind::Fwait,
                            ..
                        }
                    )
                })
                .unwrap();
            for (n, op) in block.ops.iter().enumerate() {
                if matches!(
                    op,
                    IrOp::Load { .. } | IrOp::Store { .. } | IrOp::CheckAlign { .. }
                ) {
                    assert!(wait < n && n < transition, "{bytes:02x?}: {op:?}");
                }
                if matches!(op, IrOp::MmxWrite { .. } | IrOp::MmxConvert { .. }) {
                    assert!(transition < n, "{bytes:02x?}: {op:?}");
                }
            }
        }
    }

    #[test]
    fn guest_descriptor_limit_ends_blocks_at_instruction_boundaries() {
        for (insn, count) in [
            (&[0x48, 0x8b, 0x07][..], 249),
            (&[0xf3, 0x0f, 0x51, 0x07][..], 249),
            (&[0xf0, 0x48, 0xf7, 0x1f][..], 124),
            (&[0x48, 0x83, 0x07, 1][..], 124),
        ] {
            let mut bytes = insn.repeat(320);
            bytes.push(0xf4);
            let mem = mem_with(&bytes);
            let first = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).unwrap();
            assert_eq!(first.icount, count);
            assert_eq!(first.guest_len as usize, count as usize * insn.len());
            assert!(!matches!(first.ops.last(), Some(IrOp::Hlt)));
            let next = BASE + u64::from(first.guest_len);
            let second = lift_block(&mem, FetchAddr::flat(next), CpuMode::Long64).unwrap();
            assert_eq!(second.guest_start, next);
            // The remainder is preserved exactly, including the final HLT.
            if count == 249 {
                assert_eq!(first.icount + second.icount, 321);
            }
            assert!(
                matches!(second.ops.first(), Some(IrOp::InsnStart { guest_addr }) if *guest_addr == next)
            );
        }
    }

    #[test]
    fn budget_discarded_successor_releases_its_page() {
        let mut mem = Memory::new(crate::MemoryModel::Flat { size: 0x6000 });
        mem.map(0, 0x6000, Prot::RWX, RegionKind::Ram).unwrap();
        for (at, target) in [(0x1000, 0x3000), (0x3000, 0x5000)] {
            let mut bytes = [0x48, 0x8b, 0x07].repeat(100);
            let next = at + bytes.len() as u64 + 5;
            bytes.push(0xe9);
            bytes.extend_from_slice(&((target as i64 - next as i64) as i32).to_le_bytes());
            mem.write_bytes(at, &bytes).unwrap();
        }
        let mut last = [0x48, 0x8b, 0x07].repeat(100);
        last.push(0xf4);
        mem.write_bytes(0x5000, &last).unwrap();
        {
            let source = crate::memory::LiftSource::new(&mem);
            let region = lift_region_watched(
                &mem,
                0x1000,
                RegionCaps {
                    max_blocks: 8,
                    max_icount: 1000,
                },
                CpuMode::Long64,
                &mut None,
                &source,
            )
            .unwrap();
            assert_eq!(region.blocks.len(), 2);
            assert!(mem.is_code_page(5));
            for (start, len) in region.spans() {
                mem.mark_code(start, len);
            }
            assert_eq!(
                mem.source_barriers
                    .load(std::sync::atomic::Ordering::Relaxed),
                1
            );
        }
        assert!(mem.is_code_page(1));
        assert!(mem.is_code_page(3));
        assert!(!mem.is_code_page(5));
        mem.write_bytes(0x5000, &[0x90]).unwrap();
        assert!(!mem.has_dirty_code());
    }

    #[test]
    fn guest_descriptor_limit_caps_region_before_successor() {
        let mut bytes = Vec::new();
        for _ in 0..3 {
            bytes.extend([0x48, 0x8b, 0x07].repeat(100));
            bytes.extend([0xeb, 0]); // a distinct fall-through successor
        }
        bytes.push(0xf4);
        let mem = mem_with(&bytes);
        let region = lift_region(
            &mem,
            BASE,
            RegionCaps {
                max_blocks: 16,
                max_icount: 1000,
            },
            CpuMode::Long64,
        )
        .unwrap();
        assert_eq!(region.blocks.len(), 2);
        assert_eq!(region.blocks[1].guest_start, BASE + 302);
    }

    #[test]
    fn flag_reader_masks() {
        // SDM Vol 2A, AAA/AAS and DAA/DAS, Operation; Vol 2B,
        // PUSHF/PUSHFD/PUSHFQ, Operation; Vol 2A, CMC and LAHF, Operation.
        for kind in [BcdKind::Aaa, BcdKind::Aas] {
            assert_eq!(op_reads(&IrOp::Bcd { kind }), F_AF);
        }
        for kind in [BcdKind::Daa, BcdKind::Das] {
            assert_eq!(op_reads(&IrOp::Bcd { kind }), F_CF | F_AF);
        }
        assert_eq!(op_reads(&IrOp::PushfReal), FlagMask::ALL.0);
        assert_eq!(
            op_reads(&IrOp::PushFlags {
                fault: Default::default(),
                size: 8,
                wrap_sp: false
            }),
            FlagMask::ALL.0
        );
        assert_eq!(op_reads(&IrOp::SetCf { value: None }), F_CF);
        assert_eq!(op_reads(&IrOp::Lahf), F_CF | F_PF | F_AF | F_ZF | F_SF);
    }

    #[test]
    fn machine_flag_reader_masks() {
        // xj-to9.93: SDM Vol 2A LOOP/LOOPcc, Operation; Vol 2B PUSHF and
        // POPF, Operation; Vol 2A CMPS, Vol 2B SCAS and REP, Operation.
        use crate::legacy::{LegacyOp as L, SegmentId};
        let legacy = |op| op_reads(&IrOp::Legacy(op));
        let lp = |kind| L::Loop {
            kind,
            count_bits: 32,
            check_target: false,
            taken: 0,
            next: 0,
        };
        assert_eq!(legacy(lp(LoopKind::Loope)), F_ZF);
        assert_eq!(legacy(lp(LoopKind::Loopne)), F_ZF);
        assert_eq!(legacy(lp(LoopKind::Loop)), 0);
        assert_eq!(legacy(lp(LoopKind::Jcxz)), 0);
        for pop in [false, true] {
            assert_eq!(legacy(L::Flags { size: 4, pop }), FlagMask::ALL.0);
        }
        let string = |kind| L::String {
            kind,
            elem: 4,
            rep: RepKind::Rep,
            address_bits: 32,
            source: SegmentId::Ds,
        };
        assert_eq!(legacy(string(StrOp::Cmps)), FlagMask::ALL.0);
        assert_eq!(legacy(string(StrOp::Scas)), FlagMask::ALL.0);
        assert_eq!(legacy(string(StrOp::Movs)), 0);
        // The checks and fields a compiled Machine access stands behind.
        let address = L::Flat32Address {
            dst: 0,
            segment: SegmentId::Ds,
            offset: Val::Imm(0),
            bytes: 4,
            access: crate::AccessKind::Read,
        };
        for op in [
            address,
            L::Checkpoint,
            L::I486Gate,
            L::LiveField {
                dst: 0,
                bus: 0,
                bytes: 4,
                extend: 0,
            },
            L::Privileged {
                kind: crate::legacy::PrivilegeCheck::Iopl,
            },
        ] {
            assert_eq!(legacy(op), 0);
        }
    }

    #[test]
    fn random_flag_elision_masks() {
        // SDM Vol 2B RDRAND/RDSEED, Flags Affected: full status-flag writer.
        // JIT fault exits recover omitted ADD flags before Random commits.
        // SETB still needs CF eagerly. The conservative liveness walk also
        // carries SETO's OF across Random; later XOR kills the other flags.
        for opcode in [0xf0, 0xf8] {
            for reader in [false, true] {
                let mut bytes = vec![0x48, 0x01, 0xc0]; // add rax,rax
                if reader {
                    bytes.extend([0x0f, 0x92, 0xc3]);
                } // setb bl
                bytes.extend([0x48, 0x0f, 0xc7, opcode]); // rdrand/rdseed rax
                bytes.extend([0x0f, 0x90, 0xc1, 0x31, 0xc0, 0xf4]); // seto cl; xor eax,eax; hlt
                let mem = mem_with(&bytes);
                let mut ir = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).unwrap();
                elide_dead_flags(&mut ir.ops);
                let add = ir
                    .ops
                    .iter()
                    .find_map(|op| {
                        if let IrOp::Add { set_flags, .. } = op {
                            Some(*set_flags)
                        } else {
                            None
                        }
                    })
                    .unwrap();
                let random = ir
                    .ops
                    .iter()
                    .find_map(|op| {
                        if let IrOp::Random { set_flags, .. } = op {
                            Some(*set_flags)
                        } else {
                            None
                        }
                    })
                    .unwrap();
                assert_eq!(
                    add,
                    if reader {
                        FlagMask::CF_OF
                    } else {
                        FlagMask(32)
                    }
                );
                assert_eq!(random, FlagMask::ALL);
            }
        }
    }

    const BASE: u64 = 0x1000;

    fn mem_with(bytes: &[u8]) -> Memory {
        let mut m = Memory::new(MemoryModel::Flat { size: 0x4000 });
        m.map(BASE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
        m.write_bytes(BASE, bytes).unwrap();
        m
    }

    /// Real16 decode-policy decisions (§17.6), pinned so an iced upgrade can't silently
    /// shift them. Under `NO_INVALID_CHECK` (the Real16 policy) the 286-permissive forms
    /// decode where the strict default would reject them; the group-2 `/6` alias and the
    /// undocumented `salc`/`xlatb` decode identically either way.
    #[test]
    fn real16_decode_policy() {
        let decode = |bytes: &[u8], opts: u32| {
            let mut d = Decoder::with_ip(16, bytes, 0, opts);
            let mut insn = Instruction::default();
            d.decode_out(&mut insn);
            insn
        };
        // `lock add ah,ch` (F0 00 EC): strict iced rejects lock-on-register (486+ #UD),
        // but the 8086/286 execute it — NO_INVALID_CHECK decodes it as a plain `add`.
        assert!(decode(&[0xF0, 0x00, 0xEC], DecoderOptions::NONE).is_invalid());
        let lock_add = decode(&[0xF0, 0x00, 0xEC], DecoderOptions::NO_INVALID_CHECK);
        assert_eq!(lock_add.mnemonic(), Mnemonic::Add);
        assert!(!lock_add.is_invalid());
        // `mov cs, ax` (8E /1): strict rejects; NO_INVALID_CHECK decodes it so the lift
        // can raise the architectural #UD (matches Unicorn/QEMU MODE_16).
        assert!(decode(&[0x8E, 0xC8], DecoderOptions::NONE).is_invalid());
        assert_eq!(
            decode(&[0x8E, 0xC8], DecoderOptions::NO_INVALID_CHECK).code(),
            Code::Mov_Sreg_rm16
        );
        // Group-2 `/6` is the documented `/4` (SAL/SHL) alias on the 286 — NOT the
        // 8086/8088 undocumented SETMO. iced decodes it as `Sal` under either policy.
        assert_eq!(
            decode(&[0xD0, 0xF0], DecoderOptions::NO_INVALID_CHECK).mnemonic(),
            Mnemonic::Sal
        );
        assert_eq!(
            decode(&[0xD0, 0xF0], DecoderOptions::NONE).mnemonic(),
            Mnemonic::Sal
        );
        // `salc` (D6) / `xlatb` (D7): 286-valid undocumented ops.
        assert_eq!(
            decode(&[0xD6], DecoderOptions::NONE).mnemonic(),
            Mnemonic::Salc
        );
        assert_eq!(
            decode(&[0xD7], DecoderOptions::NONE).mnemonic(),
            Mnemonic::Xlatb
        );
    }

    /// The last op of a lifted block, for asserting the terminating gate.
    fn last_op(ir: &IrBlock) -> &IrOp {
        ir.ops.last().expect("non-empty block")
    }

    /// The exact real-mode #UD rule (§17.6): an opcode iced *rejects* under the Real16
    /// decoder options is architecturally invalid on the 286 and vectors #UD (6) in-guest;
    /// an opcode iced *decodes* but the lifter has no arm for stays a real `Unsupported`
    /// gap (→ `Exit::UnknownInstruction`), never masked as #UD.
    #[test]
    fn real16_invalid_opcode_is_ud_not_gap() {
        // `les ax,ax` (C4 C0): a register source is illegal for `les` → iced-invalid →
        // #UD gate (vector 6), saved IP = the faulting instruction (BASE).
        let mem = mem_with(&[0xC4, 0xC0]);
        let ir = lift_one(&mem, FetchAddr::real16(0, BASE as u16), CpuMode::Real16).expect("ud");
        assert!(
            matches!(last_op(&ir), IrOp::IntGate { vector: 6, saved_ip } if *saved_ip == BASE),
            "invalid opcode → in-guest #UD gate, got {:?}",
            last_op(&ir),
        );
        // SDM Vol 3A §7.15, Event 6: flat-mode invalid encodings also fault with #UD.
        let ir = lift_one(&mem, FetchAddr::flat(BASE), CpuMode::Long64).expect("ud");
        assert!(matches!(
            last_op(&ir),
            IrOp::Trap {
                vector: 6,
                advance: 0
            }
        ));

        // A valid-decoding opcode the lifter does not implement must remain a reported gap.
        // `lar ax, ax` (0F 02 C0) decodes but is outside this engine's mode model.
        let mem = mem_with(&[0x0F, 0x02, 0xC0]);
        assert!(matches!(
            lift_one(&mem, FetchAddr::real16(0, BASE as u16), CpuMode::Real16),
            Err(LiftError::Unsupported { .. })
        ));
    }

    /// The 80286 instruction-length limit (§17.6): a valid but >10-byte encoding vectors
    /// #GP (13) in-guest, saved IP = the instruction. Reachable only via redundant
    /// prefixes. Long64/Compat32 impose no such limit.
    #[test]
    fn real16_overlong_instruction_is_gp() {
        // Nine `CS:` (2E) prefixes + `mov ax,[bx]` (8B 07) = 11 bytes.
        let mut code = vec![0x2Eu8; 9];
        code.extend_from_slice(&[0x8B, 0x07]);
        let mem = mem_with(&code);
        let ir = lift_one(&mem, FetchAddr::real16(0, BASE as u16), CpuMode::Real16).expect("gp");
        assert!(
            matches!(last_op(&ir), IrOp::IntGate { vector: 13, saved_ip } if *saved_ip == BASE),
            "overlong instruction → in-guest #GP gate, got {:?}",
            last_op(&ir),
        );
        // A 10-byte encoding (eight prefixes) is within the limit → normal lift, no gate.
        let mut ok = vec![0x2Eu8; 8];
        ok.extend_from_slice(&[0x8B, 0x07]);
        let mem = mem_with(&ok);
        let ir = lift_one(&mem, FetchAddr::real16(0, BASE as u16), CpuMode::Real16).expect("ok");
        assert!(!matches!(last_op(&ir), IrOp::IntGate { .. }));
    }

    /// `fnstenv` lifts only as the 28-byte image. `D9 /6` with the default
    /// operand size (the reported faulting bytes `d9 75 d8`) is the 32-bit-layout
    /// 28-byte environment; the same opcode under a `66` prefix is the 14-byte image,
    /// a different field layout with 16-bit pointer offsets, and is refused outright
    /// rather than written in the 32-bit shape.
    #[test]
    fn fnstenv_lifts_only_the_28_byte_form() {
        let mem = mem_with(&[0xD9, 0x75, 0xD8, 0xC3]); // fnstenv -0x28(%rbp); ret
        let ir = lift_one(&mem, FetchAddr::flat(BASE), CpuMode::Long64).expect("28-byte fnstenv");
        assert!(
            ir.ops.iter().any(|o| matches!(
                o,
                IrOp::X87 {
                    kind: crate::x87::FpuKind::Fnstenv,
                    ..
                }
            )),
            "expected an Fnstenv op, got {:?}",
            ir.ops
        );

        // The waiting form `9B D9 /6` (`fstenv`): iced decodes the `9B` as a separate
        // `fwait`, so the block must lift both and still reach the environment store.
        let mem = mem_with(&[0x9B, 0xD9, 0x75, 0xD8, 0xC3]);
        let ir = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).expect("fstenv");
        assert!(ir.ops.iter().any(|o| matches!(
            o,
            IrOp::X87 {
                kind: crate::x87::FpuKind::Fnstenv,
                ..
            }
        )));

        let mem = mem_with(&[0x66, 0xD9, 0x75, 0xD8, 0xC3]); // 14-byte form
        assert!(matches!(
            lift_one(&mem, FetchAddr::flat(BASE), CpuMode::Long64),
            Err(LiftError::Unsupported { .. })
        ));
    }

    /// The exact 16 guest bytes that faulted inside a libm `powf` routine —
    /// a whole FreeBSD `<fenv.h>` restore sequence, not just
    /// the one opcode. It has to lift as *one block*: an unsupported instruction
    /// anywhere in it fails the whole block, so this is what proves lifting `fldenv`
    /// unblocks the site rather than moving the trap one instruction along.
    ///
    /// ```text
    /// d9 65 d8            fldenv  -0x28(%rbp)
    /// 0f ae 5d f4         stmxcsr -0xc(%rbp)
    /// c4 e2 40 f2 4d f4   andn    -0xc(%rbp),%edi,%ecx
    /// 09 d1               or      %edx,%ecx
    /// ```
    #[test]
    fn fldenv_and_the_fenv_restore_block_around_it_lift() {
        let code = [
            0xD9, 0x65, 0xD8, // fldenv -0x28(%rbp)
            0x0F, 0xAE, 0x5D, 0xF4, // stmxcsr -0xc(%rbp)
            0xC4, 0xE2, 0x40, 0xF2, 0x4D, 0xF4, // andn -0xc(%rbp),%edi,%ecx
            0x09, 0xD1, // or %edx,%ecx
            0xC3, // ret
        ];
        let mem = mem_with(&code);
        let ir = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).expect("fenv restore");
        assert!(
            ir.ops.iter().any(|o| matches!(
                o,
                IrOp::X87 {
                    kind: crate::x87::FpuKind::Fldenv,
                    ..
                }
            )),
            "expected an Fldenv op, got {:?}",
            ir.ops
        );

        // The 14-byte image (`66 D9 /4`) is a different field layout — refused, as
        // `fnstenv` refuses its own 14-byte form.
        let mem = mem_with(&[0x66, 0xD9, 0x65, 0xD8, 0xC3]);
        assert!(matches!(
            lift_one(&mem, FetchAddr::flat(BASE), CpuMode::Long64),
            Err(LiftError::Unsupported { .. })
        ));

        // `fnsave`/`frstor` stay refused on purpose (see `x87::load_env28`): they move
        // the eight data registers, which this change deliberately does not touch.
        for code in [
            &[0xDD, 0x75, 0xD8, 0xC3][..], // fnsave -0x28(%rbp)
            &[0xDD, 0x65, 0xD8, 0xC3][..], // frstor -0x28(%rbp)
        ] {
            let mem = mem_with(code);
            assert!(matches!(
                lift_one(&mem, FetchAddr::flat(BASE), CpuMode::Long64),
                Err(LiftError::Unsupported { .. })
            ));
        }
    }

    /// §17.3 seam: decoder bitness is driven purely by the threaded `CpuMode`, never a
    /// hardcoded literal. `48 FF C0 C3` decodes differently per mode — `48` is REX.W in
    /// long mode (`inc rax`, one 3-byte insn) but a full instruction in 32-bit mode
    /// (`dec eax`, one byte). Same bytes, same entry, distinct lifts driven only by the
    /// mode argument — so `lift_block`/`lift_one` really honor the parameter.
    #[test]
    fn lift_bitness_comes_from_mode_argument() {
        let bytes = &[0x48, 0xFF, 0xC0, 0xC3]; // long: inc rax; ret — 32-bit: dec eax; inc eax; ret
        let mem = mem_with(bytes);

        let long = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).expect("lift long");
        let compat =
            lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Compat32).expect("lift compat");
        assert!(
            compat.icount > long.icount,
            "32-bit decode splits the REX.W prefix into more instructions \
             (long={}, compat={})",
            long.icount,
            compat.icount,
        );

        // lift_one honors the mode too: the first instruction's guest length differs
        // (3 bytes `inc rax` in long mode vs 1 byte `dec eax` in 32-bit).
        let one_long = lift_one(&mem, FetchAddr::flat(BASE), CpuMode::Long64).expect("one long");
        let one_compat =
            lift_one(&mem, FetchAddr::flat(BASE), CpuMode::Compat32).expect("one compat");
        assert_eq!(one_long.guest_len, 3);
        assert_eq!(one_compat.guest_len, 1);
    }

    /// `int 0x80` (`CD 80`) is the Linux i386 syscall gate: it lifts to `IrOp::Syscall`
    /// (surfaced as `Exit::Syscall`, like `syscall`), while any other `int n` is a
    /// guest-raised software interrupt lifting to a `Trap` to that vector.
    #[test]
    fn int_0x80_is_syscall_other_int_is_trap() {
        let syscall_gate = mem_with(&[0xCD, 0x80]); // int 0x80
        let blk = lift_one(&syscall_gate, FetchAddr::flat(BASE), CpuMode::Compat32)
            .expect("lift int 0x80");
        assert!(
            matches!(blk.ops.last(), Some(IrOp::Syscall { is_amd64: false })),
            "int 0x80 must lift to Syscall (i386, no RCX/R11 latch), got {:?}",
            blk.ops.last()
        );

        let other = mem_with(&[0xCD, 0x2A]); // int 0x2a
        let blk =
            lift_one(&other, FetchAddr::flat(BASE), CpuMode::Compat32).expect("lift int 0x2a");
        assert!(
            matches!(
                blk.ops.last(),
                Some(IrOp::Trap {
                    vector: 0x2a,
                    advance: 2
                })
            ),
            "int 0x2a must trap to vector 0x2a, got {:?}",
            blk.ops.last()
        );
    }
}

/// The static (`Val::Imm`) successor addresses of a block: an unconditional jump's
/// target, or a conditional branch's two arms. Indirect jumps / call / ret / etc.
/// have no static successors (their edges leave the region).
pub(crate) fn static_succs(block: &IrBlock) -> Vec<u64> {
    assert!(
        block.legacy_context.is_none(),
        "legacy IR cannot form application regions"
    );
    if block.ops.iter().any(|op| {
        matches!(
            op,
            IrOp::SetMxcsr { .. }
                | IrOp::FxState { restore: true, .. }
                | IrOp::XState {
                    kind: crate::x87::xstate::XStateKind::Restore,
                    ..
                }
        )
    }) {
        return Vec::new();
    }

    match block.ops.last() {
        Some(IrOp::Jump {
            target: Val::Imm(t),
        }) => vec![*t],
        Some(IrOp::Branch {
            taken, fallthrough, ..
        }) => vec![*taken, *fallthrough],
        _ => vec![],
    }
}

/// Lift a **superblock region** (§12 M5-T3): the entry block and all blocks
/// reachable from it by **static** control-flow edges (unconditional jumps and both
/// arms of conditional branches), up to the caps. Indirect jumps, calls, rets,
/// syscalls, and `hlt` end the region (their edges become normal exits at codegen);
/// so do edges to already-lifted blocks (whether a merge or a back-edge — codegen
/// classifies them by reverse-post-order). A lift error on the *entry* propagates;
/// on any *successor* it just drops that edge to an exit. Blocks are returned in
/// **reverse post-order** (`blocks[0]` is the entry), which lets codegen internalize
/// exactly the forward/merge edges and route back-edges (loops) out to the dispatcher.
pub fn lift_region(
    mem: &Memory,
    entry: u64,
    caps: RegionCaps,
    mode: CpuMode,
) -> Result<IrRegion, LiftError> {
    lift_region_with_fault(mem, entry, caps, mode, &mut None)
}

pub(crate) fn lift_region_with_fault(
    mem: &Memory,
    entry: u64,
    caps: RegionCaps,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
) -> Result<IrRegion, LiftError> {
    let source = crate::memory::LiftSource::new(mem);
    lift_region_watched(mem, entry, caps, mode, details, &source)
}

pub(crate) fn lift_region_watched(
    mem: &Memory,
    entry: u64,
    caps: RegionCaps,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
    source: &crate::memory::LiftSource<'_>,
) -> Result<IrRegion, LiftError> {
    loop {
        let permit = mem.fetch_permit();
        *details = None;
        let result = lift_region_attempt(mem, entry, caps, mode, details, source);
        let valid = source.validate();
        if valid && permit.as_ref().is_none_or(|p| p.is_current()) {
            return result;
        }
    }
}

fn lift_region_attempt(
    mem: &Memory,
    entry: u64,
    caps: RegionCaps,
    mode: CpuMode,
    details: &mut Option<FetchFailure>,
    source: &crate::memory::LiftSource<'_>,
) -> Result<IrRegion, LiftError> {
    use std::collections::HashMap;

    // DFS from the entry, lifting each block once, collecting a post-order.
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        mem: &Memory,
        addr: u64,
        caps: RegionCaps,
        mode: CpuMode,
        blocks: &mut HashMap<u64, IrBlock>,
        post: &mut Vec<u64>,
        icount: &mut u32,
        descriptors: &mut usize,
        source: &crate::memory::LiftSource<'_>,
    ) {
        for s in static_succs(&blocks[&addr]) {
            if blocks.contains_key(&s) {
                continue; // already in region — merge/back edge, classified at codegen
            }
            if blocks.len() >= caps.max_blocks || *icount >= caps.max_icount {
                continue; // cap reached — this edge stays an exit
            }
            // Region compilation is a JIT tier-up path; Real16 never JITs (§17.6, it
            // stays on the interpreter), so successor addresses are flat here.
            if let Ok(b) = lift_block_attempt(
                mem,
                FetchAddr::flat(s),
                mode,
                &mut None,
                source,
                None,
                Vec::new(),
            ) {
                let count = guest_access_descriptors(&b.ops);
                if *descriptors + count > MAX_GUEST_ACCESS_DESCRIPTORS {
                    continue;
                }
                *descriptors += count;
                *icount += b.icount;
                blocks.insert(s, b);
                dfs(
                    mem,
                    s,
                    caps,
                    mode,
                    blocks,
                    post,
                    icount,
                    descriptors,
                    source,
                );
            }
            // An unliftable first instruction stays an exit edge at `s`. A valid
            // prefix is retained as a block, so it executes before that exit.
        }
        post.push(addr); // finished: post-order
    }

    let first = lift_block_attempt(
        mem,
        FetchAddr::flat(entry),
        mode,
        details,
        source,
        None,
        Vec::new(),
    )?;
    let mut descriptors = guest_access_descriptors(&first.ops);
    let mut icount = first.icount;
    let mut blocks = HashMap::from([(entry, first)]);
    let mut post = Vec::new();
    dfs(
        mem,
        entry,
        caps,
        mode,
        &mut blocks,
        &mut post,
        &mut icount,
        &mut descriptors,
        source,
    );

    // Reverse post-order (entry first). Remove from the map in this order so each
    // `IrBlock` moves out exactly once.
    let ordered: Vec<IrBlock> = post
        .into_iter()
        .rev()
        .map(|a| blocks.remove(&a).unwrap())
        .collect();

    // A back-edge is an in-region static successor at an equal-or-earlier RPO index
    // (a self-loop or an ancestor). Only regions with one iterate enough to pay off.
    let index: HashMap<u64, usize> = ordered
        .iter()
        .enumerate()
        .map(|(i, b)| (b.guest_start, i))
        .collect();
    let has_loop = ordered.iter().enumerate().any(|(i, b)| {
        static_succs(b)
            .iter()
            .any(|s| index.get(s).is_some_and(|&j| j <= i))
    });

    Ok(IrRegion {
        entry,
        blocks: ordered,
        has_loop,
    })
}

// Flag bit positions in a `FlagMask` (matches `store_flags` order): CF PF AF ZF SF OF.
const F_CF: u8 = 1 << 0;
const F_PF: u8 = 1 << 1;
// AF is read as data by LAHF, DAA, DAS, AAA and AAS.
const F_AF: u8 = 1 << 2;
const F_ZF: u8 = 1 << 3;
const F_SF: u8 = 1 << 4;
const F_OF: u8 = 1 << 5;

/// Which flags a condition code inspects.
pub(crate) fn cond_reads(cond: Cond) -> u8 {
    use Cond::*;
    match cond {
        Eq | Ne => F_ZF,
        Below | AboveEq => F_CF,
        BelowEq | Above => F_CF | F_ZF,
        Less | GreaterEq => F_SF | F_OF,
        LessEq | Greater => F_SF | F_OF | F_ZF,
        Sign | NoSign => F_SF,
        Overflow | NoOverflow => F_OF,
        Parity | NoParity => F_PF,
    }
}

/// The flag inputs of a Machine-profile op (xj-to9.93), under `op_reads`'s
/// rule: the CF/PF/AF/ZF/SF/OF the op reads on a path that stays in compiled
/// code, or ALL for an op whose execution writes them outside
/// `Translator::store_flag` (a helper or the interpreter), so that no omitted
/// recipe survives it. Every flag image a fault, a defer or a device exit
/// exposes leaves compiled code through an exit, and every exit recovers the
/// omitted flags (`Translator::exit`): a check that only faults reads nothing.
/// IF, TF, AC, NT and IOPL live in `rflags_system`, outside the six. Enumerate
/// every op so adding one requires reviewing its flag inputs. Only the ops the
/// Machine lowering compiles make a read set load-bearing; an ALL on an op
/// that always ends translation with a defer (INT, IRET, LAR/LSL, CMPS/SCAS
/// and the like) costs precision, not correctness.
fn legacy_reads(op: &crate::legacy::LegacyOp) -> u8 {
    use crate::ir::{LoopKind, StrOp};
    use crate::legacy::LegacyOp as L;
    const ALL: u8 = FlagMask::ALL.0;
    match op {
        // SDM Vol 2A LOOP/LOOPcc, Operation: LOOPE and LOOPNE test ZF; LOOP
        // and JECXZ test only the count.
        L::Loop { kind, .. } => match kind {
            LoopKind::Loope | LoopKind::Loopne => F_ZF,
            LoopKind::Loop | LoopKind::Jcxz => 0,
        },
        // SDM Vol 2B PUSHF/PUSHFD, Operation: the image holds every flag.
        // POPF (Vol 2B POPF, Operation) and IRET (Vol 2A IRET, Operation)
        // load them from the stack in a helper.
        L::Flags { .. } | L::Iret { .. } => ALL,
        // SDM Vol 2A INT n/INTO, Operation: the delivery pushes EFLAGS; INTO
        // tests OF. The twenty-bit deliveries push the FLAGS image the same
        // way (8086 Family UM §2.6 pp. 2-24-28; NEC UM pp. 12-169-170), the
        // divide interrupt's included, and FlagsImage is PUSHF's image.
        L::Interrupt { .. }
        | L::Interrupt20 { .. }
        | L::CheckIndex20 { .. }
        | L::Brkem20 { .. }
        | L::DivideTrap { .. }
        | L::FlagsImage { .. } => ALL,
        // Helper writers of the six: the PSW loads, LAR/LSL/VERR/VERW and
        // ARPL's ZF (SDM Vol 2A LAR, LSL; Vol 2B VERR/VERW; Vol 2A ARPL),
        // LOADALL's image, the NEC string, bit-field and locked forms.
        L::LoadFlagsWord { .. }
        | L::Reti20 { .. }
        | L::PopPsw20 { .. }
        | L::QueryDescriptor { .. }
        | L::AdjustRpl { .. }
        | L::Loadall
        | L::BcdString20 { .. }
        | L::BitField20 { .. }
        | L::LockedRmw20 { .. } => ALL,
        // SDM Vol 3A §8.3: a task switch saves EFLAGS into the old TSS and
        // loads the new task's; a far transfer through a task gate or TSS and
        // an IRET with NT set switch tasks.
        L::Transfer { cs: Some(_), .. } | L::CheckTaskReturn => ALL,
        L::Transfer { cs: None, .. } => 0,
        // SDM Vol 2A CMPS, Vol 2B SCAS: they write the six, and REPE/REPNE
        // test ZF (Vol 2B REP, Operation); NEC REPC/REPNC test CY (NEC UM
        // p. 12-14). MOVS, STOS, LODS, INS and OUTS read none.
        L::String { kind, .. } => match kind {
            StrOp::Cmps | StrOp::Scas => ALL,
            _ => 0,
        },
        L::WrappedString { kind, mode, .. } => {
            if matches!(kind, StrOp::Cmps | StrOp::Scas) || mode.carry() {
                ALL
            } else {
                0
            }
        }
        // A coprocessor escape runs in a helper, as `X87` does.
        L::Coprocessor { .. } | L::Coprocessor20 { .. } | L::Fpo2Escape20 { .. } => ALL,
        // Address formation, segment and descriptor-table loads, stack
        // transfers, system-register moves, privilege and alignment gates:
        // their faults leave through an exit. CPUID, INVD/WBINVD, INVLPG,
        // PUSHA/POPA, ENTER/LEAVE and RET leave the six unchanged (SDM Vol 2A
        // CPUID, ENTER, INVD, INVLPG, LEAVE; Vol 2B PUSHA, POPA, RET, WBINVD).
        // For MOV to/from CR and DR, SDM Vol 2B MOV (Control/Debug Registers),
        // Flags Affected, leaves the six undefined; the engine's policy is to
        // leave them unchanged (interp/legacy.rs), so these ops read none.
        L::I486Gate
        | L::I486Cpuid { .. }
        | L::I486Invalidate
        | L::SharedWalk
        | L::Checkpoint
        | L::LiveField { .. }
        | L::Address { .. }
        | L::Flat32Address { .. }
        | L::SegmentedAddress { .. }
        | L::ReadSelector { .. }
        | L::LoadSegment { .. }
        | L::Push { .. }
        | L::Pop { .. }
        | L::AdjustStack { .. }
        | L::All { .. }
        | L::Return { .. }
        | L::Enter { .. }
        | L::Leave { .. }
        | L::Table { .. }
        | L::ReadControl { .. }
        | L::WriteControl { .. }
        | L::ReadDebugTest { .. }
        | L::WriteDebugTest { .. }
        | L::LoadMsw { .. }
        | L::ClearTs
        | L::ReadSystemSegment { .. }
        | L::LoadSystemSegment { .. }
        | L::Bound { .. }
        | L::Refuse { .. }
        | L::CoprocessorOverrun { .. }
        | L::DirectStackAddress { .. }
        | L::FusedPush { .. }
        | L::FusedPop { .. }
        | L::FusedPush20 { .. }
        | L::FusedPop20 { .. }
        | L::FusedPush32 { .. }
        | L::FusedPop32 { .. }
        | L::WrappedLoad { .. }
        | L::WrappedStore { .. }
        | L::InhibitIrq20
        | L::HoldExternal20
        | L::Privileged { .. }
        | L::LockedTransfer
        | L::InvalidatePage { .. } => 0,
    }
}

/// Flags consumed as data, plus conservative barriers for helpers and flag writers
/// whose recovery cannot use the straight-line ALU recipe. Enumerate every op so
/// adding an IR operation requires reviewing its flag inputs and fault behaviour.
/// Any lowering/helper that writes CF/PF/AF/ZF/SF/OF without Translator::store_flag,
/// or reads them outside the readers listed here, must return ALL. This includes
/// X87 (FCOMI/FUCOMI and FCMOV) and RepString (CMPS/SCAS).
pub(crate) fn op_reads(op: &IrOp) -> u8 {
    use IrOp::*;
    match op {
        Legacy(op) => legacy_reads(op),
        // SDM Vol 1 Appendix A Table A-2: Jcc/SETcc/CMOVcc test condition flags.
        Branch { cond, .. } | GetCond { cond, .. } => cond_reads(*cond),
        // SDM Vol 1 Appendix A Table A-2: ADC/SBB test CF.
        Adc { .. } | Sbb { .. } => F_CF,
        // SDM Vol 2A §3.3 ADOX, Operation: OF is the unsigned carry input.
        Adox { .. } => F_OF,
        // SDM Vol 2A, LAHF, Operation.
        Lahf => F_CF | F_PF | F_AF | F_ZF | F_SF,
        // SDM Vol 2B, PUSHF/PUSHFD/PUSHFQ, Operation.
        PushfReal | PushFlags { .. } => FlagMask::ALL.0,
        // SDM Vol 2A, DAA / DAS, Operation: both old CF and AF are inputs.
        Bcd {
            kind: BcdKind::Daa | BcdKind::Das,
        } => F_CF | F_AF,
        // SDM Vol 2A, AAA / AAS, Operation: only AF is tested.
        Bcd {
            kind: BcdKind::Aaa | BcdKind::Aas,
        } => F_AF,
        // SDM Vol 2A, AAM / AAD, Flags Affected: no flag inputs.
        // Keep a conservative barrier for their helper.
        Bcd {
            kind: BcdKind::Aam(_) | BcdKind::Aad(_),
        } => FlagMask::ALL.0,
        // SDM Vol 2A, CMC, Operation.
        SetCf { value: None } => F_CF,
        SetCf { value: Some(_) } => 0,
        // Count-conditional writers use materialized flags on both paths. Keeping
        // their inputs live avoids carrying cold recipes through their internal joins.
        Rcl { set_flags, .. } | Rcr { set_flags, .. } => {
            // SDM Vol 1 Appendix A Table A-2: RCL/RCR test CF.
            if !set_flags.is_none() && shift_flags_may_skip(op) {
                FlagMask::ALL.0
            } else {
                F_CF
            }
        }
        Shl { set_flags, .. }
        | Shr { set_flags, .. }
        | Sar { set_flags, .. }
        | Rol { set_flags, .. }
        | Ror { set_flags, .. }
        | DoubleShift { set_flags, .. } => {
            if !set_flags.is_none() && shift_flags_may_skip(op) {
                FlagMask::ALL.0
            } else {
                0
            }
        }
        X87 { .. }
        | RestoreFlags { .. }
        | CheckIretNt
        | CheckIret { .. }
        | Unsupported { .. }
        | PopfReal
        | IntGate { .. }
        | IntoGate { .. }
        | BoundGate { .. }
        | SegLimitCheck { .. }
        | IretReal
        | LoopCx { .. }
        | FarCall { .. }
        | FarRet { .. }
        | RepString { .. }
        | RepStringReal { .. }
        | PushaReal
        | PopaReal
        | EnterReal { .. }
        | PortString { .. }
        | PortIo { .. } => FlagMask::ALL.0,
        // SDM Vol 2B §4.3 RDRAND/RDSEED, Flags Affected: no flag inputs.
        // JIT #UD exits recover prior recipes; successful helpers discard them.
        Random { .. } => 0,
        // SDM Vol 2A CMPXCHG8B/CMPXCHG16B, Flags Affected: preserve the
        // non-ZF inputs across the shared helper and its fault exits.
        AtomicCasPair { .. } => FlagMask::ALL.0,
        InsnStart { .. }
        | CheckAlign { .. }
        | ReadReg { .. }
        | WriteReg { .. }
        | Add { .. }
        | Sub { .. }
        | And { .. }
        | Or { .. }
        | Xor { .. }
        | Sext { .. }
        | Bswap { .. }
        | Mul { .. }
        | Div { .. }
        | FxState { .. }
        | XState { .. }
        | GetMxcsr { .. }
        | SetMxcsr { .. }
        | Load { .. }
        | Store { .. }
        | Bt { .. }
        | Popcnt { .. }
        | BitScan { .. }
        | Bmi { .. }
        | AtomicRmw { .. }
        | AtomicCas { .. }
        | VPcmpStr { .. }
        | VPcmpStrM { .. }
        | VPcmpStrMask { .. }
        | VPcmpStrMaskM { .. }
        | VKOrTest { .. }
        | VPtest { .. }
        | VPermilVarM { .. }
        | VPerm2i128M { .. }
        | VShiftVarM { .. }
        | VCvtPs2PhM { .. }
        | VPtestM { .. }
        | VTestFp { .. }
        | VFloatCmp { .. }
        | VCvtToInt { .. }
        | Sahf
        | Cpuid
        | Xgetbv
        | ReadTsc { .. }
        | Crc32 { .. }
        | VLoad { .. }
        | VStore { .. }
        | VMov { .. }
        | VMov256 { .. }
        | VFromGpr { .. }
        | VToGpr { .. }
        | VReadChunk { .. }
        | VWriteChunk { .. }
        | VLogic { .. }
        | VPackedBin { .. }
        | VPackedBinM { .. }
        | VLogicM { .. }
        | VPackedShift { .. }
        | VByteShift { .. }
        | VShuffle32 { .. }
        | VBlendW { .. }
        | VBlendWM { .. }
        | VMpsadbwM { .. }
        | VShuffle16M { .. }
        | VShiftRegM { .. }
        | VBlendD { .. }
        | VFma { .. }
        | VFmaM { .. }
        | VAes { .. }
        | VAesM { .. }
        | VAesImc { .. }
        | VAesImcM { .. }
        | VAesKeygen { .. }
        | VAesKeygenM { .. }
        | VSha { .. }
        | VShaM { .. }
        | VGfni { .. }
        | VGfniM { .. }
        | MmxRead { .. }
        | MmxWrite { .. }
        | MmxState { .. }
        | MmxCompute { .. }
        | MmxConvert { .. }
        | Movq2dq { .. }
        | Movdq2q { .. }
        | VPclmul { .. }
        | VPclmulM { .. }
        | VPsign { .. }
        | VPsignM { .. }
        | VPackWide { .. }
        | VPackWideM { .. }
        | VPMAddWd { .. }
        | VPMadd { .. }
        | VPMaddM { .. }
        | VShuffle32Wide { .. }
        | VShuffle16 { .. }
        | VShufps { .. }
        | VShufpsM { .. }
        | VPshufb { .. }
        | VPshufbM { .. }
        | VPshufbWide { .. }
        | VAlignr { .. }
        | VAlignrM { .. }
        | VUnpackLow { .. }
        | VUnpackLowM { .. }
        | VPackUsWB { .. }
        | VInsertW { .. }
        | VExtractW { .. }
        | VExtractLane { .. }
        | VInsertLane { .. }
        | VMoveMaskB { .. }
        | VMoveMaskFp { .. }
        | VZeroUpper { .. }
        | VZeroUpperAll { .. }
        | VLoadWide { .. }
        | VStoreWide { .. }
        | VMovWide { .. }
        | VMaskMov { .. }
        | VMaskLoadMem { .. }
        | VMaskStoreMem { .. }
        | VGather { .. }
        | VVecMaskLoadMem { .. }
        | VVecMaskStoreMem { .. }
        | VLogic256 { .. }
        | VLogic256M { .. }
        | VLogicWide { .. }
        | VLogicWideM { .. }
        | VPopcnt { .. }
        | VPopcntM { .. }
        | VInsertLaneWide { .. }
        | VExtractLaneWide { .. }
        | VExtractLaneWideM { .. }
        | VInsertPs { .. }
        | VInsertPsM { .. }
        | VInsertPs3 { .. }
        | VInsertPsM3 { .. }
        | VDpps { .. }
        | VDppsM { .. }
        | VAlign { .. }
        | VPMovExtend { .. }
        | VPMovExtendM { .. }
        | VPMovExtendWide { .. }
        | VPAbs { .. }
        | VpUnaryLane { .. }
        | VpBlendm { .. }
        | VShuffLane { .. }
        | VpMultishift { .. }
        | VPBlendV { .. }
        | VPBlendVM { .. }
        | VPBlendVX { .. }
        | VPBlendVXM { .. }
        | VBlendI { .. }
        | VBlendIM { .. }
        | VDppd { .. }
        | VDppdM { .. }
        | VDp3 { .. }
        | VDp3M { .. }
        | VPRound { .. }
        | VPRoundM { .. }
        | VMaskedLogic { .. }
        | VMaskedPacked { .. }
        | VMaskedShift { .. }
        | VShiftReg { .. }
        | VShiftVar { .. }
        | VGf2p8 { .. }
        | VGf2p8M { .. }
        | VPTernlog { .. }
        | VPTernlogM { .. }
        | VPackedBin256 { .. }
        | VPackedBin256M { .. }
        | VPackedWide { .. }
        | VPackedWideM { .. }
        | VMoveMaskB256 { .. }
        | VBroadcast { .. }
        | VBroadcastM { .. }
        | VBroadcastGpr { .. }
        | VBroadcastLane { .. }
        | VBroadcastLaneM { .. }
        | VPCmpToMask { .. }
        | VPCmpToMaskM { .. }
        | VPTestToMask { .. }
        | VPTestToMaskM { .. }
        | VKFromGpr { .. }
        | VKToGpr { .. }
        | VKMovKK { .. }
        | VKUnpack { .. }
        | VKBinOp { .. }
        | VKNot { .. }
        | VKShift { .. }
        | VPmovNarrow { .. }
        | VPmovNarrowMem { .. }
        | VPermT2 { .. }
        | VPermT2M { .. }
        | VPerm1 { .. }
        | VPerm1M { .. }
        | VInsert128 { .. }
        | VInsert128M { .. }
        | VExtract128 { .. }
        | VPshufb256 { .. }
        | VPshufb256M { .. }
        | VPackedShift256 { .. }
        | VPermq { .. }
        | VPermd { .. }
        | VPermilVar { .. }
        | VPerm2i128 { .. }
        | VPalignr256 { .. }
        | VFloatBin { .. }
        | VFloatBinM { .. }
        | VHFloat { .. }
        | VHFloatM { .. }
        | VHInt { .. }
        | VHIntM { .. }
        | VFloatMov { .. }
        | VFloatCmpMask { .. }
        | VFloatCmpMaskM { .. }
        | VFloatCmpMask256 { .. }
        | VFloatCmpMask256M { .. }
        | VCvtFromInt { .. }
        | VCvtFloat { .. }
        | VPackedCvt { .. }
        | VPhMinPosUw { .. }
        | VMpsadbw { .. }
        | VCvtPh2Ps { .. }
        | VCvtPs2Ph { .. }
        | VPackedCvtWide256 { .. }
        | VFloatUnary { .. }
        | VFloatUnaryM { .. }
        | VFloatBin256 { .. }
        | VFloatBin256M { .. }
        | VFloatUnary256 { .. }
        | VFloatUnary256M { .. }
        | VPackedCvt256 { .. }
        | VPackedCvt256M { .. }
        | VShufps256 { .. }
        | VShufps256M { .. }
        | VUnpack256 { .. }
        | VUnpack256M { .. }
        | VMoveHalf { .. }
        | VLoadHalf { .. }
        | VStoreHalf { .. }
        | ReadSelector { .. }
        | SetDf { .. }
        | SetIf { .. }
        | SetSsShadow
        | FarJump { .. }
        | Jump { .. }
        | Call { .. }
        | Ret { .. }
        | Syscall { .. }
        | Fence { .. }
        | Hlt
        | Trap { .. } => 0,
    }
}

/// Whether an op is a *count-conditional* flag writer whose count could be 0 (§16).
/// The variable-count shifts and rotates (`shl/shr/sar/rol/ror/rcl/rcr reg,cl`, and
/// `shld/shrd`) write NO flags when the masked count is 0 — the write is only a
/// *possibility*, not a certainty. For dead-flag liveness this is the dangerous case:
/// such an op must NOT be treated as killing a prior flag producer, because on the
/// count==0 path the earlier flags flow straight through and can still be read after it.
///
/// Returns `true` when the flag write may be skipped:
///   * the count is a runtime `Temp` (CL) — it could be 0 at run time, or
///   * the count is an immediate that masks to 0 (e.g. `shl r32, 32`) — a definite no-op.
///
/// Returns `false` for an immediate count that masks to non-zero (a definite write) and
/// for any op that is not a count-conditional shift/rotate.
///
/// The mask (0x3f for 64-bit operands, 0x1f otherwise) is applied before the zero test,
/// matching the interpreter/JIT `shift_mask`, so a CL immediate of 32 on a 32-bit shift
/// (masks to 0) is correctly seen as possibly-skipping its flag write.
fn shift_flags_may_skip(op: &IrOp) -> bool {
    use IrOp::*;
    // `through_carry` marks rcl/rcr, whose count is further reduced modulo (bits+1) before
    // the flag-write decision — so an immediate that masks to non-zero can still reduce to 0
    // on 8/16-bit ops (e.g. `rcl al, 9` → 9 % 9 == 0) and skip the flag write.
    let (count, size, through_carry) = match op {
        Shl { b, size, .. }
        | Shr { b, size, .. }
        | Sar { b, size, .. }
        | Rol { b, size, .. }
        | Ror { b, size, .. } => (b, size, false),
        Rcl { b, size, .. } | Rcr { b, size, .. } => (b, size, true),
        DoubleShift { count, size, .. } => (count, size, false),
        _ => return false,
    };
    let cmask: u64 = if *size == 8 { 0x3f } else { 0x1f };
    match count {
        // Static count: the flag write is skipped iff the effective count is 0.
        Val::Imm(n) => {
            let masked = n & cmask;
            let eff = if through_carry {
                masked % (*size as u64 * 8 + 1) // rcl/rcr reduce modulo (bits+1)
            } else {
                masked
            };
            eff == 0
        }
        // Runtime count (CL): could be 0, so the flag write is only conditional.
        Val::Temp(_) => true,
    }
}

/// The mutable flag-write mask of an op that carries one (the ALU ops).
pub(crate) fn op_set_flags_mut(op: &mut IrOp) -> Option<&mut FlagMask> {
    use IrOp::*;
    match op {
        Add { set_flags, .. }
        | Adc { set_flags, .. }
        | Adox { set_flags, .. }
        | Sub { set_flags, .. }
        | Sbb { set_flags, .. }
        | And { set_flags, .. }
        | Or { set_flags, .. }
        | Xor { set_flags, .. }
        | Shl { set_flags, .. }
        | Shr { set_flags, .. }
        | Sar { set_flags, .. }
        | Rol { set_flags, .. }
        | Ror { set_flags, .. }
        | Rcl { set_flags, .. }
        | Rcr { set_flags, .. }
        | DoubleShift { set_flags, .. }
        | Mul { set_flags, .. } => Some(set_flags),
        _ => None,
    }
}

/// Narrow a JIT copy of the architectural IR's ALU masks (spec §3.2).
/// The interpreter uses the original masks. JIT translation retains them beside
/// this copy to recover omitted flags at explicit mid-block exits. Flags remain
/// live at block boundaries; helper and conditional-writer barriers use full flags.
/// Returns the original mask for each op (NONE for ops without an ALU mask).
pub fn elide_dead_flags(ops: &mut [IrOp]) -> Vec<FlagMask> {
    elide_dead_flags_with_options(ops, true)
}

/// Narrow flag masks only when `enabled`; always return the original masks.
/// This option affects a JIT copy, never the interpreter's architectural IR.
pub fn elide_dead_flags_with_options(ops: &mut [IrOp], enabled: bool) -> Vec<FlagMask> {
    let original = ops
        .iter_mut()
        .map(|op| op_set_flags_mut(op).copied().unwrap_or(FlagMask::NONE))
        .collect();
    if !enabled {
        return original;
    }
    let mut live: u8 = 0b11_1111; // all flags live-out at the block boundary
    for op in ops.iter_mut().rev() {
        let reads = op_reads(op);
        // A variable-count shift/rotate writes NO flags when the masked count is 0, so
        // it is only a *possible* clobber: a prior flag producer stays live across it.
        // Conditional writers keep their complete masks: their internal joins
        // use materialized flags rather than cold recovery recipes.
        let may_skip = shift_flags_may_skip(op);
        if let Some(mask) = op_set_flags_mut(op) {
            if !may_skip {
                mask.0 &= live;
            }
            // A possible count-zero path cannot kill an earlier writer.
            let kills = if may_skip { 0 } else { mask.0 };
            live = (live & !kills) | reads;
        } else {
            live |= reads;
        }
    }
    original
}

/// The reg-or-memory source trichotomy every 2-/3-operand vector lift repeats: operand
/// `$idx` is a register (`|$b|` arm), a memory reference (`|$addr|` arm — the effective
/// address is computed once, §7.1), or unsupported. `$ext` picks the register file
/// (`reg_xmm`/`reg_ymm`/…). The per-op emits stay at the call site; only the guard, the
/// compute-address-once, and the error path live here. Defined before `lift_insn` so the
/// dispatch match can use it too (a `macro_rules!` must precede its use sites).
macro_rules! vec_src_dispatch {
    ($insn:expr, $ops:expr, $tg:expr, $ext:ident, $idx:expr,
     |$b:ident| $reg:expr, |$addr:ident| $mem:expr $(,)?) => {
        match $ext($insn, $idx) {
            Some($b) => {
                $reg;
            }
            None if $insn.op_kind($idx) == OpKind::Memory => {
                let $addr = effective_address($insn, $ops, $tg)?;
                $mem;
            }
            None => return Err(unsupported_insn($insn)),
        }
    };
}
pub(crate) use vec_src_dispatch;

/// Lift one instruction; returns `true` if it ends the block (control flow).
fn lift_insn(
    insn: &Instruction,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
    mode: CpuMode,
    sequence: &mut mmx::Sequence,
) -> Result<bool, LiftError> {
    if ops.legacy_context().is_some() {
        return legacy::lower(insn, ops, tg);
    }
    if mode == CpuMode::Real16 && legacy::shared_family(insn) {
        if !legacy::alias_supported(insn) {
            return Err(unsupported_insn(insn));
        }
        let first = ops.len();
        let mut shared = legacy::ContextOps {
            ops,
            context: legacy::alias_context(),
            profile: None,
        };
        let ends = legacy::lower(insn, &mut shared, tg)?;
        // The alias has selector-derived segments and inert retained state;
        // segment/frame commits preserve its existing application block boundary.
        for op in &mut shared[first..] {
            match op {
                IrOp::Legacy(crate::legacy::LegacyOp::Loop { next, .. }) => *next &= 0xffff,
                IrOp::LoopCx { fallthrough, .. } => *fallthrough &= 0xffff,
                _ => {}
            }
        }
        return Ok(ends
            && (matches!(
                insn.mnemonic(),
                Mnemonic::Jmp
                    | Mnemonic::Call
                    | Mnemonic::Ret
                    | Mnemonic::Retf
                    | Mnemonic::Iret
                    | Mnemonic::Iretd
                    | Mnemonic::Loop
                    | Mnemonic::Loope
                    | Mnemonic::Loopne
                    | Mnemonic::Jcxz
                    | Mnemonic::Jecxz
                    | Mnemonic::Bound
            ) || (insn.mnemonic() == Mnemonic::Mov && insn.op0_register() == Register::CS)));
    }
    sequence.check(insn, ops);
    let start = ops.len();
    let result = if insn.is_broadcast() || evex_is_masked(insn) {
        evex::lift(insn, ops, tg, mode, sequence)
    } else {
        lift_insn_inner(insn, ops, tg, mode, sequence)
    };
    // SDM Vol 2A §3.3, VADDPD, Description; Vol 2B §4.3, PXOR/VPXOR,
    // Description: a VEX/EVEX.256 destination clears bits MAXVL-1:256.
    // Shared lane operations preserve the upper state for legacy SSE. Apply
    // the encoding's write rule here, after every potentially faulting read.
    if result.is_ok()
        && matches!(
            insn.encoding(),
            iced_x86::EncodingKind::VEX | iced_x86::EncodingKind::EVEX
        )
        && insn.op0_kind() == OpKind::Register
        && insn.op0_register().is_ymm()
        && !matches!(
            insn.mnemonic(),
            Mnemonic::Vptest | Mnemonic::Vtestps | Mnemonic::Vtestpd
        )
    {
        let dst = insn.op0_register().number() as u8;
        ops.push(IrOp::VMovWide {
            dst,
            src: dst,
            bytes: 32,
        });
    }
    // Exclude our own FWAIT: it checks state without changing it. Every real
    // x87 op (including no-wait controls), FXRSTOR and EMMS ends the sequence.
    sequence.observe(&ops[start..]);
    result
}

fn lift_insn_inner(
    insn: &Instruction,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
    mode: CpuMode,
    sequence: &mut mmx::Sequence,
) -> Result<bool, LiftError> {
    use Mnemonic::*;
    if mmx::handles(insn) {
        return mmx::lift(insn, ops, tg, sequence);
    }
    match insn.mnemonic() {
        // CET markers / hints that are no-ops without shadow stacks: endbr, pause,
        // and rdssp (leaves its register — glibc's `xor eax; rdsspq rax; test`
        // then correctly detects "no shadow stack"). Prefetch (`0F 18`, `0F 0D`) is a
        // pure cache hint with no architectural effect (Go's runtime memmove emits it).
        Nop | Endbr64 | Endbr32 | Pause | Rdsspd | Rdsspq | Prefetchnta | Prefetcht0
        | Prefetcht1 | Prefetcht2 | Prefetchw | Prefetchwt1 => Ok(false),

        Mov if !mode.wraps_16()
            && (insn.op_register(0).is_segment_register()
                || insn.op_register(1).is_segment_register()) =>
        {
            lift_mov_sreg_user(insn, ops, tg)
        }
        Pop if !mode.wraps_16() && insn.op_register(0).is_segment_register() => {
            lift_unsupported(insn, ops)
        }

        // SDM Vol 3A §11.2.2, §11.2.5: MOVNTI stores can need SFENCE.
        // We lower MOVNTI to an ordinary store. SFENCE still emits a full JIT
        // barrier in every aarch64 tier to enforce explicit store ordering
        // independently of the tier; it is a no-op for ordinary stores on x86.
        // Host non-temporal lowering would require a real SFENCE on x86 too.
        Mov | Movnti => {
            let src = lower_read(insn, 1, ops, tg)?;
            let dst = lower_write_target(insn, 0, ops, tg)?;
            emit_write(ops, tg, dst, src);
            Ok(false)
        }
        Lea => {
            // Address arithmetic only — no Load, and the segment base is ignored:
            // `lea rax, fs:[rbx]` yields `rbx`, not `rbx + fs_base`. So compute the
            // offset via the no-segment path (§16).
            let addr = effective_address_no_segment(insn, ops, tg)?;
            let dst = lower_write_target(insn, 0, ops, tg)?;
            emit_write(ops, tg, dst, addr);
            Ok(false)
        }

        Add => lift_binop(insn, ops, tg, BinOp::Add, FlagMask::ALL, true).map(|_| false),
        // SDM Vol 2A §3.3 ADCX/ADOX: independent partial flag writers.
        Adcx => lift_binop(insn, ops, tg, BinOp::Adc, FlagMask(F_CF), true).map(|_| false),
        Adox => lift_binop(insn, ops, tg, BinOp::Adox, FlagMask(F_OF), true).map(|_| false),
        Adc => lift_binop(insn, ops, tg, BinOp::Adc, FlagMask::ALL, true).map(|_| false),
        Sub => lift_binop(insn, ops, tg, BinOp::Sub, FlagMask::ALL, true).map(|_| false),
        Sbb => lift_binop(insn, ops, tg, BinOp::Sbb, FlagMask::ALL, true).map(|_| false),
        And => lift_binop(insn, ops, tg, BinOp::And, FlagMask::ALL, true).map(|_| false),
        Or => lift_binop(insn, ops, tg, BinOp::Or, FlagMask::ALL, true).map(|_| false),
        Xor => lift_binop(insn, ops, tg, BinOp::Xor, FlagMask::ALL, true).map(|_| false),
        // cmp / test set flags but discard the result (no write-back).
        Cmp => lift_binop(insn, ops, tg, BinOp::Sub, FlagMask::ALL, false).map(|_| false),
        Test => lift_binop(insn, ops, tg, BinOp::And, FlagMask::ALL, false).map(|_| false),

        // shifts: count-conditional flags (§16), AF undefined → FlagMask::SHIFT.
        // SAL is the /6 encoding alias of SHL — identical semantics.
        Shl | Sal => lift_binop(insn, ops, tg, BinOp::Shl, FlagMask::SHIFT, true).map(|_| false),
        Shr => lift_binop(insn, ops, tg, BinOp::Shr, FlagMask::SHIFT, true).map(|_| false),
        Sar => lift_binop(insn, ops, tg, BinOp::Sar, FlagMask::SHIFT, true).map(|_| false),
        // rotates: only CF/OF, count-conditional (CF_OF mask).
        Rol => lift_binop(insn, ops, tg, BinOp::Rol, FlagMask::CF_OF, true).map(|_| false),
        Ror => lift_binop(insn, ops, tg, BinOp::Ror, FlagMask::CF_OF, true).map(|_| false),
        // rotate-through-carry: like the rotates but consume CF (§16).
        Rcl => lift_binop(insn, ops, tg, BinOp::Rcl, FlagMask::CF_OF, true).map(|_| false),
        Rcr => lift_binop(insn, ops, tg, BinOp::Rcr, FlagMask::CF_OF, true).map(|_| false),
        // double-precision shifts (SHLD/SHRD): shift op0 by count, fill from op1.
        Shld => lift_double_shift(insn, ops, tg, true).map(|_| false),
        Shrd => lift_double_shift(insn, ops, tg, false).map(|_| false),

        // inc/dec keep CF (ALL_BUT_CF); neg is 0 - operand; not is bitwise, no flags.
        Inc => lift_incdec(insn, ops, tg, BinOp::Add).map(|_| false),
        Dec => lift_incdec(insn, ops, tg, BinOp::Sub).map(|_| false),
        Neg => lift_neg(insn, ops, tg).map(|_| false),
        Not => lift_not(insn, ops, tg).map(|_| false),

        Mul => lift_widening_mul(insn, ops, tg, false).map(|_| false),
        Imul => lift_imul(insn, ops, tg).map(|_| false),
        Div => lift_div(insn, ops, tg, false).map(|_| false),
        Idiv => lift_div(insn, ops, tg, true).map(|_| false),

        Bswap => lift_bswap(insn, ops, tg).map(|_| false),
        Movbe => lift_movbe(insn, ops, tg).map(|_| false),
        // BMI1/BMI2 single-dst family.
        Andn => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Andn).map(|_| false),
        Blsi => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Blsi).map(|_| false),
        Blsr => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Blsr).map(|_| false),
        Blsmsk => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Blsmsk).map(|_| false),
        Bextr => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Bextr).map(|_| false),
        Bzhi => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Bzhi).map(|_| false),
        // BMI2 flagless shifts/rotate — reuse the existing shift/rotate IR ops.
        Shlx => lift_bmi_shift(insn, ops, tg, |dst, a, b, size, set_flags| IrOp::Shl {
            dst,
            a,
            b,
            size,
            set_flags,
        })
        .map(|_| false),
        Shrx => lift_bmi_shift(insn, ops, tg, |dst, a, b, size, set_flags| IrOp::Shr {
            dst,
            a,
            b,
            size,
            set_flags,
        })
        .map(|_| false),
        Sarx => lift_bmi_shift(insn, ops, tg, |dst, a, b, size, set_flags| IrOp::Sar {
            dst,
            a,
            b,
            size,
            set_flags,
        })
        .map(|_| false),
        Rorx => lift_bmi_shift(insn, ops, tg, |dst, a, b, size, set_flags| IrOp::Ror {
            dst,
            a,
            b,
            size,
            set_flags,
        })
        .map(|_| false),
        Pdep => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Pdep).map(|_| false),
        Pext => lift_bmi(insn, ops, tg, crate::ir::BmiOp::Pext).map(|_| false),
        Mulx => lift_mulx(insn, ops, tg).map(|_| false),
        Xchg => lift_xchg(insn, ops, tg).map(|_| false),
        Xadd => lift_xadd(insn, ops, tg).map(|_| false),
        Cmpxchg => lift_cmpxchg(insn, ops, tg).map(|_| false),
        Cmpxchg8b | Cmpxchg16b => lift_cmpxchg_pair(insn, ops, tg).map(|_| false),
        Cpuid => {
            // SDM Vol 3A §11.3: serializing instructions drain prior writes.
            ops.push(IrOp::Fence {
                kind: FenceKind::Full,
            });
            ops.push(IrOp::Cpuid);
            Ok(false)
        }
        // xgetbv: EDX:EAX = the extended control register selected by ECX. Guests read
        // XCR0 (ECX=0) after seeing CPUID.1.ECX.OSXSAVE. Runtime op: XCR0 comes from
        // the per-vCPU override, else the feature set.
        Xgetbv => {
            ops.push(IrOp::Xgetbv);
            Ok(false)
        }
        // §14: sample the embedder's source at runtime; without one the TSC is
        // 0x12345678 and TSC_AUX is zero. SDM Vol 2B RDTSC/RDTSCP, Description.
        Rdtsc | Rdtscp => {
            ops.push(IrOp::ReadTsc {
                aux: insn.mnemonic() == Rdtscp,
            });
            Ok(false)
        }
        Rdrand | Rdseed => {
            let size = operand_size(insn, 0);
            let target = lower_write_target(insn, 0, ops, tg)?;
            let dst = tg.fresh();
            ops.push(IrOp::Random {
                dst,
                kind: if insn.mnemonic() == Rdrand {
                    crate::state::RandomKind::Rdrand
                } else {
                    crate::state::RandomKind::Rdseed
                },
                size,
                set_flags: FlagMask::ALL,
            });
            emit_write(ops, tg, target, Val::Temp(dst));
            Ok(false)
        }
        Fld | Fst | Fstp | Fild | Fistp | Fisttp | Fadd | Faddp | Fsub | Fsubp | Fsubr | Fsubrp
        | Fmul | Fmulp | Fdiv | Fdivp | Fdivr | Fdivrp | Fld1 | Fldz | Fabs | Fchs | Fxch
        | Fucomi | Fucomip | Fcomi | Fcomip | Fldcw | Fnstcw | Fnstsw | Fprem | Fsin | Fcos
        | Fptan | Fpatan | F2xm1 | Fyl2x | Fyl2xp1 | Fsincos | Fninit | Finit | Fnclex | Fclex
        | Fnstenv | Fstenv | Fldenv | Fiadd | Fimul | Fisub | Fisubr | Fidiv | Fidivr | Ficom
        | Ficomp | Fcmovb | Fcmove | Fcmovbe | Fcmovu | Fcmovnb | Fcmovne | Fcmovnbe | Fcmovnu
        | Fsqrt | Fprem1 | Fscale | Fcom | Fcomp | Fcompp | Fucom | Fucomp | Fucompp | Ftst
        | Fxam | Frndint | Fxtract | Fldpi | Fldl2e | Fldl2t | Fldlg2 | Fldln2 | Fist | Fnop
        | Wait | Ffree | Fincstp | Fdecstp | Fsave | Fnsave | Frstor => {
            lift_x87(insn, ops, tg).map(|_| false)
        }
        Bsf => lift_bitscan(insn, ops, tg, crate::ir::BitScanOp::Bsf).map(|_| false),
        Bsr => lift_bitscan(insn, ops, tg, crate::ir::BitScanOp::Bsr).map(|_| false),
        Tzcnt => lift_bitscan(insn, ops, tg, crate::ir::BitScanOp::Tzcnt).map(|_| false),
        Lzcnt => lift_bitscan(insn, ops, tg, crate::ir::BitScanOp::Lzcnt).map(|_| false),
        Popcnt => {
            let size = operand_size(insn, 0);
            let src = lower_read(insn, 1, ops, tg)?;
            let t = tg.fresh();
            ops.push(IrOp::Popcnt { dst: t, src, size });
            let dst = lower_write_target(insn, 0, ops, tg)?;
            emit_write(ops, tg, dst, Val::Temp(t));
            Ok(false)
        }
        Crc32 => {
            let crc = lower_read(insn, 0, ops, tg)?;
            let src = lower_read(insn, 1, ops, tg)?;
            let bytes = operand_size(insn, 1);
            let t = tg.fresh();
            ops.push(IrOp::Crc32 {
                dst: t,
                crc,
                src,
                bytes,
            });
            let dst = lower_write_target(insn, 0, ops, tg)?;
            emit_write(ops, tg, dst, Val::Temp(t));
            Ok(false)
        }
        // SDM Vol 1 §10.2.3: mode writes end the translation before the next instruction.
        Stmxcsr | Vstmxcsr => {
            let addr = effective_address(insn, ops, tg)?;
            let dst = tg.fresh();
            ops.push(IrOp::GetMxcsr { dst });
            ops.push(IrOp::Store {
                fault: Default::default(),
                addr,
                src: Val::Temp(dst),
                size: 4,
                order: MemOrder::None,
            });
            Ok(false)
        }
        Ldmxcsr | Vldmxcsr => {
            let src = lower_read(insn, 0, ops, tg)?;
            ops.push(IrOp::SetMxcsr { src });
            Ok(true)
        }
        Xsave | Xsave64 | Xrstor | Xrstor64 | Xsaveopt | Xsaveopt64 | Xsavec | Xsavec64 => {
            use crate::x87::xstate::XStateKind;
            let kind = match insn.mnemonic() {
                Xrstor | Xrstor64 => XStateKind::Restore,
                Xsaveopt | Xsaveopt64 => XStateKind::SaveOpt,
                Xsavec | Xsavec64 => XStateKind::SaveCompact,
                _ => XStateKind::Save,
            };
            let addr = effective_address(insn, ops, tg)?;
            ops.push(IrOp::XState {
                fault: Default::default(),
                addr,
                kind,
                wide: matches!(insn.mnemonic(), Xsave64 | Xrstor64 | Xsaveopt64 | Xsavec64),
            });
            Ok(kind == XStateKind::Restore)
        }
        Fxsave | Fxsave64 => {
            let addr = effective_address(insn, ops, tg)?;
            ops.push(IrOp::FxState {
                fault: Default::default(),
                addr,
                restore: false,
                wide: insn.mnemonic() == Fxsave64,
            });
            Ok(false)
        }
        Fxrstor | Fxrstor64 => {
            let addr = effective_address(insn, ops, tg)?;
            ops.push(IrOp::FxState {
                fault: Default::default(),
                addr,
                restore: true,
                wide: insn.mnemonic() == Fxrstor64,
            });
            Ok(true)
        }
        // SDM Vol 2B §4.3 MFENCE/SFENCE; Vol 2A §3.3 LFENCE; Vol 3A §11.2.2:
        // MFENCE is a full host/compiler barrier in every tier and on every host.
        // LFENCE/SFENCE conservatively emit a full DMB ISH in every aarch64
        // JIT tier to enforce explicit ordering independently of the tier.
        // On x86, ordinary loads/stores already have the needed ordering, so
        // LFENCE/SFENCE are JIT no-ops. Non-temporal guest stores currently use
        // ordinary stores; host non-temporal stores would need SFENCE on x86 too.
        // The interpreter uses SeqCst/Acquire/Release for explicit fences;
        // ordinary accesses and helpers honour MemConsistency on aarch64. Guest
        // instructions retire in order, including LFENCE's instruction-stream ordering.
        Mfence | Lfence | Sfence => {
            let kind = match insn.mnemonic() {
                Mfence => FenceKind::Full,
                Lfence => FenceKind::Load,
                Sfence => FenceKind::Store,
                _ => unreachable!(),
            };
            ops.push(IrOp::Fence { kind });
            Ok(false)
        }
        Bt => lift_bt(insn, ops, tg, BtOp::Test).map(|_| false),
        Bts => lift_bt(insn, ops, tg, BtOp::Set).map(|_| false),
        Btr => lift_bt(insn, ops, tg, BtOp::Reset).map(|_| false),
        Btc => lift_bt(insn, ops, tg, BtOp::Complement).map(|_| false),

        // --- string ops + direction flag (§10) ---
        Std => {
            ops.push(IrOp::SetDf { value: true });
            Ok(false)
        }
        Cld => {
            ops.push(IrOp::SetDf { value: false });
            Ok(false)
        }
        Movsb => lift_string(insn, ops, tg, StrOp::Movs, 1, mode),
        Movsw => lift_string(insn, ops, tg, StrOp::Movs, 2, mode),
        Movsq => lift_string(insn, ops, tg, StrOp::Movs, 8, mode),
        Stosb => lift_string(insn, ops, tg, StrOp::Stos, 1, mode),
        Stosw => lift_string(insn, ops, tg, StrOp::Stos, 2, mode),
        Stosd => lift_string(insn, ops, tg, StrOp::Stos, 4, mode),
        Stosq => lift_string(insn, ops, tg, StrOp::Stos, 8, mode),
        Lodsb => lift_string(insn, ops, tg, StrOp::Lods, 1, mode),
        Lodsw => lift_string(insn, ops, tg, StrOp::Lods, 2, mode),
        Lodsd => lift_string(insn, ops, tg, StrOp::Lods, 4, mode),
        Lodsq => lift_string(insn, ops, tg, StrOp::Lods, 8, mode),
        Scasb => lift_string(insn, ops, tg, StrOp::Scas, 1, mode),
        Scasw => lift_string(insn, ops, tg, StrOp::Scas, 2, mode),
        Scasd => lift_string(insn, ops, tg, StrOp::Scas, 4, mode),
        Scasq => lift_string(insn, ops, tg, StrOp::Scas, 8, mode),
        Cmpsb => lift_string(insn, ops, tg, StrOp::Cmps, 1, mode),
        Cmpsw => lift_string(insn, ops, tg, StrOp::Cmps, 2, mode),
        Cmpsq => lift_string(insn, ops, tg, StrOp::Cmps, 8, mode),
        // Movsd/Cmpsd/Movss... also name SSE scalar moves — route the memory-operand
        // (string) form here, defer the xmm form.
        Movsd if reg_xmm(insn, 0).is_none() && reg_xmm(insn, 1).is_none() => {
            lift_string(insn, ops, tg, StrOp::Movs, 4, mode)
        }
        Cmpsd if reg_xmm(insn, 0).is_none() && reg_xmm(insn, 1).is_none() => {
            lift_string(insn, ops, tg, StrOp::Cmps, 4, mode)
        }
        // xmm form: compare-scalar-double with a predicate imm.
        Cmpsd => lift_float_cmp_mask(insn, ops, tg, FPrec::F64, true).map(|_| false),

        // --- SSE data movement + logic (§3.1 M8) ---
        // Non-temporal 128-bit vector stores (`movntdq`/`movntps`/`movntpd`): the
        // cache-bypass hint is a no-op in our model, so they lower like `movdqu` — a
        // plain 16-byte vector store. `movntdqa` ([mem] -> xmm, 66 0F38 2A) is the
        // non-temporal aligned *load*; the streaming-read hint is likewise a no-op in
        // our coherent model, so it lowers like `movdqa`. `lddqu` ([mem] -> xmm,
        // F2 0F F0) is an unaligned 128-bit load whose only difference from `movdqu` is
        // a microarchitectural hint about how the two halves may be fetched —
        // architecturally it loads the same 16 bytes (SDM Vol 2A, LDDQU).
        // SDM Vol 3A §11.2.2, §11.2.5: MOVNTDQ/MOVNTPS/MOVNTPD stores
        // lower to ordinary stores. SFENCE emits DMB ISH in every aarch64 tier
        // for explicit store ordering independently of the tier. Host non-temporal
        // lowering would require a real SFENCE on x86 as well. MOVNTDQA is a load
        // (SDM Vol 2B §4.3 MOVNTDQA), not one of these stores.
        Movdqa | Movdqu | Lddqu | Movaps | Movups | Movapd | Movupd | Movntdq | Movntps
        | Movntpd | Movntdqa => lift_vmov(insn, ops, tg, 16).map(|_| false),
        Movq => lift_vmov(insn, ops, tg, 8).map(|_| false),
        Movd => lift_vmov(insn, ops, tg, 4).map(|_| false),
        Movlhps => lift_move_half(insn, ops, true, false).map(|_| false),
        Movhlps => lift_move_half(insn, ops, false, true).map(|_| false),
        // VEX.128 3-operand forms — reg-only, a 64-bit-lane unpack.
        Vmovlhps => lift_vmov_packed_half(insn, ops, false).map(|_| false),
        Vmovhlps => lift_vmov_packed_half(insn, ops, true).map(|_| false),
        Movhps | Movhpd => lift_half_mem(insn, ops, tg, true).map(|_| false),
        Movlps | Movlpd => lift_half_mem(insn, ops, tg, false).map(|_| false),
        // VEX half-vector moves. The store form `[mem], xmm` is operand-identical
        // to SSE; the 3-operand VEX load form is handled inside `lift_half_mem`.
        Vmovhps | Vmovhpd => lift_vhalf_mem(insn, ops, tg, true).map(|_| false),
        Vmovlps | Vmovlpd => lift_vhalf_mem(insn, ops, tg, false).map(|_| false),
        Pxor | Xorps | Xorpd => lift_vlogic(insn, ops, tg, VLogicOp::Xor).map(|_| false),
        Pand | Andps | Andpd => lift_vlogic(insn, ops, tg, VLogicOp::And).map(|_| false),
        Por | Orps | Orpd => lift_vlogic(insn, ops, tg, VLogicOp::Or).map(|_| false),
        Pandn | Andnps | Andnpd => lift_vlogic(insn, ops, tg, VLogicOp::Andn).map(|_| false),

        // packed integer arithmetic (register source only for now)
        Paddb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::Add).map(|_| false),
        Paddw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::Add).map(|_| false),
        Paddd => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::Add).map(|_| false),
        Paddq => lift_vpacked_bin(insn, ops, tg, 8, PackedBinOp::Add).map(|_| false),
        Psubb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::Sub).map(|_| false),
        Psubw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::Sub).map(|_| false),
        Psubd => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::Sub).map(|_| false),
        Psubq => lift_vpacked_bin(insn, ops, tg, 8, PackedBinOp::Sub).map(|_| false),
        Pcmpeqb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::CmpEq).map(|_| false),
        Pcmpeqw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::CmpEq).map(|_| false),
        Pcmpeqd => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::CmpEq).map(|_| false),
        Pcmpgtb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::CmpGt).map(|_| false),
        Pcmpgtw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::CmpGt).map(|_| false),
        Pcmpgtd => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::CmpGt).map(|_| false),
        Pcmpgtq => lift_vpacked_bin(insn, ops, tg, 8, PackedBinOp::CmpGt).map(|_| false),
        Pcmpeqq => lift_vpacked_bin(insn, ops, tg, 8, PackedBinOp::CmpEq).map(|_| false),
        Pminub => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::MinU).map(|_| false),
        Pmaxub => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::MaxU).map(|_| false),
        Pminsw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MinS).map(|_| false),
        Pmaxsw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MaxS).map(|_| false),
        // SSE2 saturating add/sub + rounding average.
        Paddsb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::AddSatS).map(|_| false),
        Paddsw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::AddSatS).map(|_| false),
        Paddusb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::AddSatU).map(|_| false),
        Paddusw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::AddSatU).map(|_| false),
        Psubsb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::SubSatS).map(|_| false),
        Psubsw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::SubSatS).map(|_| false),
        Psubusb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::SubSatU).map(|_| false),
        Psubusw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::SubSatU).map(|_| false),
        Pavgb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::AvgU).map(|_| false),
        Pavgw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::AvgU).map(|_| false),
        // packed shift by immediate
        Psllw => lift_vpacked_shift(insn, ops, tg, 2, false, false).map(|_| false),
        Pslld => lift_vpacked_shift(insn, ops, tg, 4, false, false).map(|_| false),
        Psllq => lift_vpacked_shift(insn, ops, tg, 8, false, false).map(|_| false),
        Psrlw => lift_vpacked_shift(insn, ops, tg, 2, true, false).map(|_| false),
        Psrld => lift_vpacked_shift(insn, ops, tg, 4, true, false).map(|_| false),
        Psrlq => lift_vpacked_shift(insn, ops, tg, 8, true, false).map(|_| false),
        Psraw => lift_vpacked_shift(insn, ops, tg, 2, true, true).map(|_| false),
        Psrad => lift_vpacked_shift(insn, ops, tg, 4, true, true).map(|_| false),
        Psrldq => lift_byteshift(insn, ops, true).map(|_| false),
        Pslldq => lift_byteshift(insn, ops, false).map(|_| false),
        // VEX.128 whole-lane byte shift: 3-operand `dst,a,imm8` + 255:128 clear.
        Vpsrldq => lift_byteshift_avx(insn, ops, true).map(|_| false),
        Vpslldq => lift_byteshift_avx(insn, ops, false).map(|_| false),

        // shuffles / unpacks / pack / insert
        Pshufd => lift_pshufd(insn, ops, tg).map(|_| false),
        Vpshufd => lift_vpshufd(insn, ops, tg).map(|_| false),
        // SSE3 lane-duplicating moves — fixed dword shuffles reusing VShuffle32.
        Movsldup => lift_movdup(insn, ops, tg, 0xA0, false, 16).map(|_| false),
        Movshdup => lift_movdup(insn, ops, tg, 0xF5, false, 16).map(|_| false),
        Movddup => lift_movdup(insn, ops, tg, 0x44, true, 16).map(|_| false),
        Vmovsldup => lift_vmovdup(insn, ops, tg, 0xA0, false).map(|_| false),
        Vmovshdup => lift_vmovdup(insn, ops, tg, 0xF5, false).map(|_| false),
        Vmovddup => lift_vmovdup(insn, ops, tg, 0x44, true).map(|_| false),
        Pshuflw => lift_pshufw(insn, ops, tg, false, false).map(|_| false),
        Pshufhw => lift_pshufw(insn, ops, tg, true, false).map(|_| false),
        // VEX.128/256 `vpshuflw`/`vpshufhw`: in-lane word shuffle widened to ymm.
        Vpshuflw => lift_pshufw(insn, ops, tg, false, true).map(|_| false),
        Vpshufhw => lift_pshufw(insn, ops, tg, true, true).map(|_| false),
        Shufps | Shufpd => lift_shufps(insn, ops, tg).map(|_| false),
        // AVX `vshufps`/`vshufpd`: the VEX 3-operand shuffle — distinct merge base
        // (vvvv), register or m128 src2, + VEX.128 upper-lane zeroing. Reuses VShufps.
        Vshufps | Vshufpd => lift_vshufps(insn, ops, tg).map(|_| false),
        // `vpermil{ps,pd}` has an imm8-control form and a variable (vector-control)
        // form; the imm form is tried first (its op2 is Immediate8), else the
        // register-control in-lane permute.
        Vpermilps if insn.op_kind(2) == OpKind::Immediate8 => {
            lift_vpermil_imm(insn, ops, tg, false).map(|_| false)
        }
        Vpermilpd if insn.op_kind(2) == OpKind::Immediate8 => {
            lift_vpermil_imm(insn, ops, tg, true).map(|_| false)
        }
        Vpermilps => lift_vpermil_var(insn, ops, tg, 4).map(|_| false),
        Vpermilpd => lift_vpermil_var(insn, ops, tg, 8).map(|_| false),
        Pshufb => {
            let d = reg_xmm(insn, 0).or_unsupported(insn)?;
            vec_src_dispatch!(
                insn,
                ops,
                tg,
                reg_xmm,
                1,
                |idx| ops.push(IrOp::VPshufb { dst: d, a: d, idx }),
                |addr| ops.push(IrOp::VPshufbM {
                    fault: Default::default(),
                    dst: d,
                    a: d,
                    addr
                })
            );
            Ok(false)
        }
        Palignr => {
            let d = reg_xmm(insn, 0).or_unsupported(insn)?;
            let imm = insn.immediate(2) as u8;
            vec_src_dispatch!(
                insn,
                ops,
                tg,
                reg_xmm,
                1,
                |src| ops.push(IrOp::VAlignr {
                    dst: d,
                    a: d,
                    src,
                    imm
                }),
                |addr| ops.push(IrOp::VAlignrM {
                    a: d,
                    bytes: 16,
                    fault: Default::default(),
                    dst: d,
                    addr,
                    imm
                })
            );
            Ok(false)
        }
        // --- AES-NI. SSE 2-operand `op xmm1, xmm2/m128` (in-place, a=dst)
        // and VEX.128 3-operand `vop xmm1, xmm2, xmm3/m128` (a=op1, dst distinct,
        // 255:128 cleared). reg_xmm returns None for any ymm form → those stay deferred. ---
        Aesenc => lift_aes(insn, ops, tg, AesOp::Enc).map(|_| false),
        Aesdec => lift_aes(insn, ops, tg, AesOp::Dec).map(|_| false),
        Aesenclast => lift_aes(insn, ops, tg, AesOp::EncLast).map(|_| false),
        Aesdeclast => lift_aes(insn, ops, tg, AesOp::DecLast).map(|_| false),
        Vaesenc => lift_vaes(insn, ops, tg, AesOp::Enc).map(|_| false),
        Vaesdec => lift_vaes(insn, ops, tg, AesOp::Dec).map(|_| false),
        Vaesenclast => lift_vaes(insn, ops, tg, AesOp::EncLast).map(|_| false),
        Vaesdeclast => lift_vaes(insn, ops, tg, AesOp::DecLast).map(|_| false),
        Aesimc => lift_aes_imc(insn, ops, tg, false).map(|_| false),
        Vaesimc => lift_aes_imc(insn, ops, tg, true).map(|_| false),
        Aeskeygenassist => lift_aes_keygen(insn, ops, tg, false).map(|_| false),
        Vaeskeygenassist => lift_aes_keygen(insn, ops, tg, true).map(|_| false),
        // PCLMULQDQ. SSE in-place; VEX.128 3-operand clears bits 255:128.
        Pclmulqdq => lift_pclmul(insn, ops, tg).map(|_| false),
        Vpclmulqdq => lift_vpclmul(insn, ops, tg).map(|_| false),
        // MMX↔XMM bridge (SSE2). MMX aliases the low 64 bits of physical fpr[i].
        Movq2dq => {
            let dst = reg_xmm(insn, 0).or_unsupported(insn)?;
            let src_mm = reg_mmx(insn, 1).or_unsupported(insn)?;
            sequence.enter(ops);
            ops.push(IrOp::Movq2dq { dst, src_mm });
            Ok(false)
        }
        Movdq2q => {
            let dst_mm = reg_mmx(insn, 0).or_unsupported(insn)?;
            let src_xmm = reg_xmm(insn, 1).or_unsupported(insn)?;
            sequence.enter(ops);
            ops.push(IrOp::Movdq2q { dst_mm, src_xmm });
            Ok(false)
        }
        // SDM Vol 3A §15.2 Table 15-2; AMD APM Vol 1 §5.6.2 (FEMMS).
        // FEMMS feature gating belongs to the separate 3DNow! profile check.
        Emms | Femms => {
            ops.push(IrOp::MmxState { empty: true });
            Ok(false)
        }
        // --- SHA-NI. SSE 2-operand `sha... xmm1, xmm2/m128[, imm8]`
        // (in-place, a=dst); sha256rnds2 reads xmm0 implicitly at runtime. ---
        Sha256rnds2 => lift_sha(insn, ops, tg, ShaOp::Sha256Rnds2).map(|_| false),
        Sha256msg1 => lift_sha(insn, ops, tg, ShaOp::Sha256Msg1).map(|_| false),
        Sha256msg2 => lift_sha(insn, ops, tg, ShaOp::Sha256Msg2).map(|_| false),
        Sha1rnds4 => lift_sha(insn, ops, tg, ShaOp::Sha1Rnds4).map(|_| false),
        Sha1nexte => lift_sha(insn, ops, tg, ShaOp::Sha1NextE).map(|_| false),
        Sha1msg1 => lift_sha(insn, ops, tg, ShaOp::Sha1Msg1).map(|_| false),
        Sha1msg2 => lift_sha(insn, ops, tg, ShaOp::Sha1Msg2).map(|_| false),
        // --- GFNI. SSE 2-operand `op xmm1, xmm2/m128[, imm8]` (in-place)
        // and VEX.128 3-operand `vop xmm1, xmm2, xmm3/m128[, imm8]` (255:128 cleared). ---
        Gf2p8mulb => lift_gfni(insn, ops, tg, GfniOp::Mulb).map(|_| false),
        Gf2p8affineqb => lift_gfni(insn, ops, tg, GfniOp::AffineQb).map(|_| false),
        Gf2p8affineinvqb => lift_gfni(insn, ops, tg, GfniOp::AffineInvQb).map(|_| false),
        Vgf2p8mulb => lift_vgfni(insn, ops, tg, GfniOp::Mulb).map(|_| false),
        Vgf2p8affineqb => lift_vgfni(insn, ops, tg, GfniOp::AffineQb).map(|_| false),
        Vgf2p8affineinvqb => lift_vgfni(insn, ops, tg, GfniOp::AffineInvQb).map(|_| false),
        // --- SSSE3 psign. SSE 2-operand (in-place) + VEX.128 3-operand. ---
        Psignb => lift_psign(insn, ops, tg, 1).map(|_| false),
        Psignw => lift_psign(insn, ops, tg, 2).map(|_| false),
        Psignd => lift_psign(insn, ops, tg, 4).map(|_| false),
        Vpsignb => lift_vpsign(insn, ops, tg, 1).map(|_| false),
        Vpsignw => lift_vpsign(insn, ops, tg, 2).map(|_| false),
        Vpsignd => lift_vpsign(insn, ops, tg, 4).map(|_| false),
        Punpcklbw => lift_vunpack(insn, ops, tg, 1, false).map(|_| false),
        Punpcklwd => lift_vunpack(insn, ops, tg, 2, false).map(|_| false),
        Punpckldq => lift_vunpack(insn, ops, tg, 4, false).map(|_| false),
        Punpcklqdq => lift_vunpack(insn, ops, tg, 8, false).map(|_| false),
        Punpckhbw => lift_vunpack(insn, ops, tg, 1, true).map(|_| false),
        Punpckhwd => lift_vunpack(insn, ops, tg, 2, true).map(|_| false),
        Punpckhdq => lift_vunpack(insn, ops, tg, 4, true).map(|_| false),
        Punpckhqdq => lift_vunpack(insn, ops, tg, 8, true).map(|_| false),
        // SSE float unpacks: byte-identical to the integer interleave at the
        // matching lane width (4 = dword for *ps, 8 = qword for *pd), so they reuse the same
        // shared helper. dst == src1 (in-place), register or m128 src2.
        Unpcklps => lift_vunpack(insn, ops, tg, 4, false).map(|_| false),
        Unpckhps => lift_vunpack(insn, ops, tg, 4, true).map(|_| false),
        Unpcklpd => lift_vunpack(insn, ops, tg, 8, false).map(|_| false),
        Unpckhpd => lift_vunpack(insn, ops, tg, 8, true).map(|_| false),
        // VEX.128 interleave: 3-operand `dst,a,b` (b reg or 128-bit mem) + bits 255:128
        // cleared. reg_xmm returns None for the VEX.256/ymm forms → those stay deferred.
        Vpunpcklbw => lift_vunpack_avx(insn, ops, tg, 1, false).map(|_| false),
        Vpunpcklwd => lift_vunpack_avx(insn, ops, tg, 2, false).map(|_| false),
        Vpunpckldq => lift_vunpack_avx(insn, ops, tg, 4, false).map(|_| false),
        Vpunpcklqdq => lift_vunpack_avx(insn, ops, tg, 8, false).map(|_| false),
        Vpunpckhbw => lift_vunpack_avx(insn, ops, tg, 1, true).map(|_| false),
        Vpunpckhwd => lift_vunpack_avx(insn, ops, tg, 2, true).map(|_| false),
        Vpunpckhdq => lift_vunpack_avx(insn, ops, tg, 4, true).map(|_| false),
        Vpunpckhqdq => lift_vunpack_avx(insn, ops, tg, 8, true).map(|_| false),
        // VEX float unpacks: the 3-operand form — byte-identical to the VEX integer
        // interleave at the matching lane width, so they reuse lift_vunpack_avx (which already
        // handles reg/m128 src2 and appends VZeroUpper for the 255:128 clear).
        Vunpcklps => lift_vunpack_avx(insn, ops, tg, 4, false).map(|_| false),
        Vunpckhps => lift_vunpack_avx(insn, ops, tg, 4, true).map(|_| false),
        Vunpcklpd => lift_vunpack_avx(insn, ops, tg, 8, false).map(|_| false),
        Vunpckhpd => lift_vunpack_avx(insn, ops, tg, 8, true).map(|_| false),
        Packuswb => lift_packuswb(insn, ops, tg).map(|_| false),
        // Legacy SSE2 signed packs + pmaddwd.
        Packsswb => lift_pack(insn, ops, tg, 2, true).map(|_| false),
        Packssdw => lift_pack(insn, ops, tg, 4, true).map(|_| false),
        // SDM Vol 2B §4.3, PACKUSDW: signed dwords to unsigned saturated words.
        Packusdw => lift_pack(insn, ops, tg, 4, false).map(|_| false),
        Pmaddwd => lift_pmaddwd(insn, ops, tg).map(|_| false),
        // VEX/EVEX saturating pack `vpack{ss,us}{wb,dw}`: python3 hits vpackusdw.
        // Register src (any width) or a 128-bit memory src2. VEX upper-zeroing is
        // implicit in the helper's set_vec (reg) or explicit (mem).
        Vpacksswb => lift_vpack(insn, ops, tg, 2, true).map(|_| false),
        Vpackuswb => lift_vpack(insn, ops, tg, 2, false).map(|_| false),
        Vpackssdw => lift_vpack(insn, ops, tg, 4, true).map(|_| false),
        Vpackusdw => lift_vpack(insn, ops, tg, 4, false).map(|_| false),
        Pinsrw => lift_pinsrw(insn, ops, tg).map(|_| false),
        Pextrw | Vpextrw => lift_pextrw(insn, ops, tg).map(|_| false),
        Pextrb | Vpextrb => lift_pextr(insn, ops, tg, 1).map(|_| false),
        // vextractps (VEX.128.66.0F3A.W0 17) extracts one 32-bit float lane
        // (imm8[1:0]) from the xmm source to a GPR32 (upper 32 bits zeroed) or a
        // dword in memory — semantically identical to vpextrd's 32-bit lane
        // extract, so it shares the same `VExtractLane { size: 4 }` path.
        // SDM Vol 2A §3.3, EXTRACTPS: the same raw dword extraction and GPR zero-extension.
        Pextrd | Vpextrd | Extractps | Vextractps => lift_pextr(insn, ops, tg, 4).map(|_| false),
        Pextrq | Vpextrq => lift_pextr(insn, ops, tg, 8).map(|_| false),
        // pinsrb/d/q + VEX vpinsr{b,w,d,q}.
        Pinsrb | Vpinsrb => lift_pinsr(insn, ops, tg, 1).map(|_| false),
        Vpinsrw => lift_pinsr(insn, ops, tg, 2).map(|_| false),
        Pinsrd | Vpinsrd => lift_pinsr(insn, ops, tg, 4).map(|_| false),
        Pinsrq | Vpinsrq => lift_pinsr(insn, ops, tg, 8).map(|_| false),
        Pmovmskb => {
            let src = reg_xmm(insn, 1).or_unsupported(insn)?;
            let t = tg.fresh();
            ops.push(IrOp::VMoveMaskB { dst: t, src });
            let dst = lower_write_target(insn, 0, ops, tg)?;
            emit_write(ops, tg, dst, Val::Temp(t));
            Ok(false)
        }
        // movmskps/movmskpd: pack the packed-float sign bits into a GPR.
        // SSE/VEX.128 gives a 4/2-bit mask; VEX.256 (ymm src) gives an 8/4-bit mask.
        Movmskps | Vmovmskps | Movmskpd | Vmovmskpd => {
            let elem = if matches!(insn.mnemonic(), Movmskpd | Vmovmskpd) {
                8
            } else {
                4
            };
            let (src, bytes) = if let Some(y) = reg_ymm(insn, 1) {
                (y, 32u16)
            } else {
                (reg_xmm(insn, 1).or_unsupported(insn)?, 16u16)
            };
            let t = tg.fresh();
            ops.push(IrOp::VMoveMaskFp {
                dst: t,
                src,
                elem,
                bytes,
            });
            let dst = lower_write_target(insn, 0, ops, tg)?;
            emit_write(ops, tg, dst, Val::Temp(t));
            Ok(false)
        }

        // --- AVX (VEX.128). Reuse the u128 vector IR (already 3-operand `dst,a,b`); a
        // register destination also clears bits 255:128 of the YMM via `VZeroUpper`.
        // 256-bit/YMM forms fall through to `unsupported` (`reg_xmm` rejects YMM). ---
        // VEX non-temporal moves: a cache-bypass hint is a no-op in our coherent
        // model, so the stores (`vmovntdq`/`vmovntps`/`vmovntpd`, xmm -> [mem]) and the load
        // (`vmovntdqa`, [mem] -> xmm, with VEX.128 upper-zeroing) lower exactly like the
        // aligned `vmovdqa`/`vmovaps` path. libc's memmove emits `vmovntdq [rdi], xmm0`.
        // SDM Vol 2A, LDDQU: VLDDQU loads unaligned m128/m256 like VMOVDQU.
        // The MOVNTDQ/MOVNTPS/MOVNTPD store rule also applies to their VEX
        // forms: ordinary stores today, a conservative full SFENCE barrier in
        // every aarch64 tier for explicit ordering, and a real SFENCE on x86 if
        // host non-temporal stores are introduced (SDM Vol 3A §11.2.2, §11.2.5).
        // VMOVNTDQA is a load (SDM Vol 2B §4.3 MOVNTDQA).
        Vmovdqa | Vmovdqu | Vlddqu | Vmovaps | Vmovups | Vmovntdq | Vmovntps | Vmovntpd
        | Vmovntdqa => lift_vmov_avx(insn, ops, tg, 4).map(|_| false),
        // SDM Vol 2B §4.3, MOVAPD/MOVUPD: EVEX masks select 64-bit elements.
        Vmovapd | Vmovupd => lift_vmov_avx(insn, ops, tg, 8).map(|_| false),
        // EVEX data movement. The element suffix is the write-mask granularity:
        // 8/16/32/64 → 1/2/4/8 bytes.
        Vmovdqu8 => lift_vmov_avx(insn, ops, tg, 1).map(|_| false),
        Vmovdqu16 => lift_vmov_avx(insn, ops, tg, 2).map(|_| false),
        Vmovdqu32 | Vmovdqa32 => lift_vmov_avx(insn, ops, tg, 4).map(|_| false),
        Vmovdqu64 | Vmovdqa64 => lift_vmov_avx(insn, ops, tg, 8).map(|_| false),
        Vmovq => lift_vmov_vex(insn, ops, tg, 8).map(|_| false),
        Vmovd => lift_vmov_vex(insn, ops, tg, 4).map(|_| false),
        Vpxor | Vxorps | Vxorpd => lift_vlogic_avx(insn, ops, tg, VLogicOp::Xor).map(|_| false),
        Vpand | Vandps | Vandpd => lift_vlogic_avx(insn, ops, tg, VLogicOp::And).map(|_| false),
        Vpor | Vorps | Vorpd => lift_vlogic_avx(insn, ops, tg, VLogicOp::Or).map(|_| false),
        Vpandn | Vandnps | Vandnpd => lift_vlogic_avx(insn, ops, tg, VLogicOp::Andn).map(|_| false),
        // EVEX bitwise logic. The d/q suffix sets the masking granularity
        // (elem 4 vs 8).
        Vpxord => lift_evex_vlogic(insn, ops, tg, VLogicOp::Xor, 4).map(|_| false),
        Vpxorq => lift_evex_vlogic(insn, ops, tg, VLogicOp::Xor, 8).map(|_| false),
        Vpandd => lift_evex_vlogic(insn, ops, tg, VLogicOp::And, 4).map(|_| false),
        Vpandq => lift_evex_vlogic(insn, ops, tg, VLogicOp::And, 8).map(|_| false),
        Vpord => lift_evex_vlogic(insn, ops, tg, VLogicOp::Or, 4).map(|_| false),
        Vporq => lift_evex_vlogic(insn, ops, tg, VLogicOp::Or, 8).map(|_| false),
        Vpandnd => lift_evex_vlogic(insn, ops, tg, VLogicOp::Andn, 4).map(|_| false),
        Vpandnq => lift_evex_vlogic(insn, ops, tg, VLogicOp::Andn, 8).map(|_| false),
        Vpternlogd | Vpternlogq => lift_vpternlog(insn, ops, tg).map(|_| false),
        // AVX512-VPOPCNTDQ per-lane population count: register or memory src.
        Vpopcntd => lift_vpopcnt(insn, ops, tg, 4).map(|_| false),
        Vpopcntq => lift_vpopcnt(insn, ops, tg, 8).map(|_| false),
        // Opmask interleave `kunpck{bw,wd,dq}`: (a_low << half) | b_low.
        Kunpckbw => lift_kunpck(insn, ops, 8).map(|_| false),
        Kunpckwd => lift_kunpck(insn, ops, 16).map(|_| false),
        Kunpckdq => lift_kunpck(insn, ops, 32).map(|_| false),
        // Opmask bitwise logic `k{or,and,andn,xor,xnor}{b,w,d,q}`: glibc's
        // AVX-512 string routines combine per-chunk compare masks with these.
        Korb => lift_kbinop(insn, ops, VKLogicOp::Or, 8).map(|_| false),
        Korw => lift_kbinop(insn, ops, VKLogicOp::Or, 16).map(|_| false),
        Kord => lift_kbinop(insn, ops, VKLogicOp::Or, 32).map(|_| false),
        Korq => lift_kbinop(insn, ops, VKLogicOp::Or, 64).map(|_| false),
        Kandb => lift_kbinop(insn, ops, VKLogicOp::And, 8).map(|_| false),
        Kandw => lift_kbinop(insn, ops, VKLogicOp::And, 16).map(|_| false),
        Kandd => lift_kbinop(insn, ops, VKLogicOp::And, 32).map(|_| false),
        Kandq => lift_kbinop(insn, ops, VKLogicOp::And, 64).map(|_| false),
        Kandnb => lift_kbinop(insn, ops, VKLogicOp::Andn, 8).map(|_| false),
        Kandnw => lift_kbinop(insn, ops, VKLogicOp::Andn, 16).map(|_| false),
        Kandnd => lift_kbinop(insn, ops, VKLogicOp::Andn, 32).map(|_| false),
        Kandnq => lift_kbinop(insn, ops, VKLogicOp::Andn, 64).map(|_| false),
        Kxorb => lift_kbinop(insn, ops, VKLogicOp::Xor, 8).map(|_| false),
        Kxorw => lift_kbinop(insn, ops, VKLogicOp::Xor, 16).map(|_| false),
        Kxord => lift_kbinop(insn, ops, VKLogicOp::Xor, 32).map(|_| false),
        Kxorq => lift_kbinop(insn, ops, VKLogicOp::Xor, 64).map(|_| false),
        Kxnorb => lift_kbinop(insn, ops, VKLogicOp::Xnor, 8).map(|_| false),
        Kxnorw => lift_kbinop(insn, ops, VKLogicOp::Xnor, 16).map(|_| false),
        Kxnord => lift_kbinop(insn, ops, VKLogicOp::Xnor, 32).map(|_| false),
        Kxnorq => lift_kbinop(insn, ops, VKLogicOp::Xnor, 64).map(|_| false),
        Knotb => lift_knot(insn, ops, 8).map(|_| false),
        Knotw => lift_knot(insn, ops, 16).map(|_| false),
        Knotd => lift_knot(insn, ops, 32).map(|_| false),
        Knotq => lift_knot(insn, ops, 64).map(|_| false),
        // Opmask shift `kshift{l,r}{b,w,d,q}`: shift by imm8 within `width` bits.
        Kshiftlb => lift_kshift(insn, ops, 8, true).map(|_| false),
        Kshiftlw => lift_kshift(insn, ops, 16, true).map(|_| false),
        Kshiftld => lift_kshift(insn, ops, 32, true).map(|_| false),
        Kshiftlq => lift_kshift(insn, ops, 64, true).map(|_| false),
        Kshiftrb => lift_kshift(insn, ops, 8, false).map(|_| false),
        Kshiftrw => lift_kshift(insn, ops, 16, false).map(|_| false),
        Kshiftrd => lift_kshift(insn, ops, 32, false).map(|_| false),
        Kshiftrq => lift_kshift(insn, ops, 64, false).map(|_| false),
        // Two-table cross-lane permute `vpermt2{b,w,d,q}`: register src only.
        Vpermt2b => lift_vpermt2(insn, ops, tg, 1).map(|_| false),
        Vpermt2w => lift_vpermt2(insn, ops, tg, 2).map(|_| false),
        Vpermt2d => lift_vpermt2(insn, ops, tg, 4).map(|_| false),
        Vpermt2q => lift_vpermt2(insn, ops, tg, 8).map(|_| false),
        // Index-mode `vpermi2{b,w,d,q}`: old dst is the index, src1/src2 the
        // tables. python3 hits vpermi2w.
        Vpermi2b => lift_vpermi2(insn, ops, tg, 1).map(|_| false),
        Vpermi2w => lift_vpermi2(insn, ops, tg, 2).map(|_| false),
        Vpermi2d => lift_vpermi2(insn, ops, tg, 4).map(|_| false),
        Vpermi2q => lift_vpermi2(insn, ops, tg, 8).map(|_| false),
        // SSE4.1 pmovzx/pmovsx: zero/sign-extend narrow → wide lanes.
        Pmovzxbw => lift_pmovx(insn, ops, tg, 1, 2, false).map(|_| false),
        Pmovzxbd => lift_pmovx(insn, ops, tg, 1, 4, false).map(|_| false),
        Pmovzxbq => lift_pmovx(insn, ops, tg, 1, 8, false).map(|_| false),
        Pmovzxwd => lift_pmovx(insn, ops, tg, 2, 4, false).map(|_| false),
        Pmovzxwq => lift_pmovx(insn, ops, tg, 2, 8, false).map(|_| false),
        Pmovzxdq => lift_pmovx(insn, ops, tg, 4, 8, false).map(|_| false),
        Pmovsxbw => lift_pmovx(insn, ops, tg, 1, 2, true).map(|_| false),
        Pmovsxbd => lift_pmovx(insn, ops, tg, 1, 4, true).map(|_| false),
        Pmovsxbq => lift_pmovx(insn, ops, tg, 1, 8, true).map(|_| false),
        Pmovsxwd => lift_pmovx(insn, ops, tg, 2, 4, true).map(|_| false),
        Pmovsxwq => lift_pmovx(insn, ops, tg, 2, 8, true).map(|_| false),
        Pmovsxdq => lift_pmovx(insn, ops, tg, 4, 8, true).map(|_| false),
        // VEX-128 pmov{z,s}x: same extend + VEX upper-zeroing.
        Vpmovzxbw => lift_vpmovx(insn, ops, tg, 1, 2, false).map(|_| false),
        Vpmovzxbd => lift_vpmovx(insn, ops, tg, 1, 4, false).map(|_| false),
        Vpmovzxbq => lift_vpmovx(insn, ops, tg, 1, 8, false).map(|_| false),
        Vpmovzxwd => lift_vpmovx(insn, ops, tg, 2, 4, false).map(|_| false),
        Vpmovzxwq => lift_vpmovx(insn, ops, tg, 2, 8, false).map(|_| false),
        Vpmovzxdq => lift_vpmovx(insn, ops, tg, 4, 8, false).map(|_| false),
        Vpmovsxbw => lift_vpmovx(insn, ops, tg, 1, 2, true).map(|_| false),
        Vpmovsxbd => lift_vpmovx(insn, ops, tg, 1, 4, true).map(|_| false),
        Vpmovsxbq => lift_vpmovx(insn, ops, tg, 1, 8, true).map(|_| false),
        Vpmovsxwd => lift_vpmovx(insn, ops, tg, 2, 4, true).map(|_| false),
        Vpmovsxwq => lift_vpmovx(insn, ops, tg, 2, 8, true).map(|_| false),
        Vpmovsxdq => lift_vpmovx(insn, ops, tg, 4, 8, true).map(|_| false),
        // EVEX narrowing (truncating) move `vpmov{q,d,w}{d,w,b}`: pack each
        // src lane down to its low bytes; register dst only, masked/zeroing supported.
        Vpmovqd => lift_vpmov_narrow(insn, ops, tg, 8, 4).map(|_| false),
        Vpmovqw => lift_vpmov_narrow(insn, ops, tg, 8, 2).map(|_| false),
        Vpmovqb => lift_vpmov_narrow(insn, ops, tg, 8, 1).map(|_| false),
        Vpmovdw => lift_vpmov_narrow(insn, ops, tg, 4, 2).map(|_| false),
        Vpmovdb => lift_vpmov_narrow(insn, ops, tg, 4, 1).map(|_| false),
        Vpmovwb => lift_vpmov_narrow(insn, ops, tg, 2, 1).map(|_| false),
        // SSE2 pmullw / AVX vpmullw: per-lane low 16 bits of the 16×16 product.
        Pmullw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MulLo16).map(|_| false),
        Vpmullw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MulLo16).map(|_| false),
        // pmulhuw/pmulhw: per-lane high 16 bits of the unsigned/signed 16×16 product.
        Pmulhuw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MulHiU16).map(|_| false),
        Vpmulhuw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MulHiU16).map(|_| false),
        Pmulhw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MulHiS16).map(|_| false),
        Vpmulhw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MulHiS16).map(|_| false),
        // SSE4.1 pmulld / AVX vpmulld: per-lane low 32 bits of the 32×32 product.
        Pmulld => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::MulLo32).map(|_| false),
        Vpmulld => lift_vpacked_bin_avx(insn, ops, tg, 4, PackedBinOp::MulLo32).map(|_| false),
        // pmuludq/vpmuludq: unsigned low-dword × low-dword → full 64-bit lane.
        Pmuludq => lift_vpacked_bin(insn, ops, tg, 8, PackedBinOp::MulU32).map(|_| false),
        Vpmuludq => lift_vpacked_bin_avx(insn, ops, tg, 8, PackedBinOp::MulU32).map(|_| false),
        // pmuldq/vpmuldq: signed low-dword × low-dword → full 64-bit lane.
        Pmuldq => lift_vpacked_bin(insn, ops, tg, 8, PackedBinOp::MulS32).map(|_| false),
        Vpmuldq => lift_vpacked_bin_avx(insn, ops, tg, 8, PackedBinOp::MulS32).map(|_| false),
        // SSE4.1 dword min/max (the 16/8-bit forms are SSE2; these reuse the same ops).
        Pminsd => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::MinS).map(|_| false),
        Pmaxsd => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::MaxS).map(|_| false),
        Pminud => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::MinU).map(|_| false),
        Pmaxud => lift_vpacked_bin(insn, ops, tg, 4, PackedBinOp::MaxU).map(|_| false),
        // SSE4.1 variable blend (mask = XMM0 lane MSBs) and imm8 rounding.
        Blendvps => lift_blendv(insn, ops, tg, 4).map(|_| false),
        Blendvpd => lift_blendv(insn, ops, tg, 8).map(|_| false),
        Pblendvb => lift_blendv(insn, ops, tg, 1).map(|_| false),
        // AVX VEX 4-operand variable blends: explicit mask register; src2 is a register
        // or m128 (`vblendvps ...,[rip+disp32],...`).
        Vblendvps => lift_vblendv(insn, ops, tg, 4).map(|_| false),
        Vblendvpd => lift_vblendv(insn, ops, tg, 8).map(|_| false),
        Vpblendvb => lift_vblendv(insn, ops, tg, 1).map(|_| false),
        Vpgatherdd | Vgatherdps => lift_gather(insn, ops, tg, 4, 4),
        Vpgatherqd | Vgatherqps => lift_gather(insn, ops, tg, 4, 8),
        Vpgatherdq | Vgatherdpd => lift_gather(insn, ops, tg, 8, 4),
        Vpgatherqq | Vgatherqpd => lift_gather(insn, ops, tg, 8, 8),
        // AVX1 vector-mask conditional load/store: mask is a vector reg's
        // per-element sign bits; masked-off lanes never fault (a real-software blocker).
        // SDM Vol 2C, VPMASKMOV: element sign bits gate dword/qword accesses.
        Vpmaskmovd | Vmaskmovps => lift_vmaskmov(insn, ops, tg, 4).map(|_| false),
        Vpmaskmovq | Vmaskmovpd => lift_vmaskmov(insn, ops, tg, 8).map(|_| false),
        // SSE4.1 imm8 static blends `blendps`/`blendpd`: dst==src1; per lane,
        // imm8 bit i picks src2 lane i else keeps dst. Register or m128 src2.
        Blendps => lift_blendi(insn, ops, tg, 4).map(|_| false),
        Blendpd => lift_blendi(insn, ops, tg, 8).map(|_| false),
        // AVX `vblendps`/`vblendpd`: the VEX 3-operand imm8 static blend —
        // distinct merge base (vvvv) + VEX.128 upper-lane zeroing.
        Vblendps => lift_vblendi(insn, ops, tg, 4).map(|_| false),
        Vblendpd => lift_vblendi(insn, ops, tg, 8).map(|_| false),
        // VEX.128 `vpblendw`: per-word imm8 blend; python3 hits it. Register src.
        // SSE4.1 pblendw: imm8 word blend; dst is also src1, upper bits preserved.
        Pblendw => {
            let dst = reg_xmm(insn, 0).or_unsupported(insn)?;
            // SDM Vol 2B, PBLENDW: memory source is m128.
            if insn.op_kind(1) == OpKind::Memory {
                let addr = legacy_sse_memory(insn, ops, tg)?;
                ops.push(IrOp::VBlendWM {
                    fault: Default::default(),
                    dst,
                    a: dst,
                    addr,
                    imm: insn.immediate(2) as u8,
                    bytes: 16,
                });
                return Ok(false);
            }
            let b = reg_xmm(insn, 1).or_unsupported(insn)?;
            let imm = insn.immediate(2) as u8;
            ops.push(IrOp::VBlendW {
                dst,
                a: dst,
                b,
                imm,
                bytes: 16,
            });
            Ok(false)
        }
        Vpblendw => lift_vpblendw(insn, ops, tg).map(|_| false),
        Vpblendd => lift_vpblendd(insn, ops, tg).map(|_| false),
        Roundps => lift_round(insn, ops, tg, FPrec::F32, false).map(|_| false),
        Roundpd => lift_round(insn, ops, tg, FPrec::F64, false).map(|_| false),
        Roundss => lift_round(insn, ops, tg, FPrec::F32, true).map(|_| false),
        Roundsd => lift_round(insn, ops, tg, FPrec::F64, true).map(|_| false),
        // VEX.128 `vround{ps,pd,ss,sd}`: the SSE4.1 round plus VEX upper-zeroing.
        // Packed forms round every lane (2-operand + imm8); scalar forms are 3-operand and
        // keep the upper bits of op1. A managed runtime's Math.Round/Floor/Ceiling emit `vroundsd`.
        Vroundps => lift_vround(insn, ops, tg, FPrec::F32).map(|_| false),
        Vroundpd => lift_vround(insn, ops, tg, FPrec::F64).map(|_| false),
        Vroundss => lift_vround_scalar(insn, ops, tg, FPrec::F32).map(|_| false),
        Vroundsd => lift_vround_scalar(insn, ops, tg, FPrec::F64).map(|_| false),
        // EVEX scalar `vrndscale{ss,sd}`: for scale M=0 this is exactly a
        // 3-operand `round{ss,sd}` (same imm8 rounding-control bits). glibc's `floor`/
        // `ceil`/`rint` use it. Scaled (M≠0) and masked forms are deferred.
        Vrndscaless => lift_vrndscale(insn, ops, tg, FPrec::F32).map(|_| false),
        Vrndscalesd => lift_vrndscale(insn, ops, tg, FPrec::F64).map(|_| false),
        // SSE4.2 string-compare aggregation → ECX index + flags. SSE4.2 and its VEX-128
        // encoding are operand-identical (op0, op1, imm8) and write only ECX + flags —
        // no vector destination, so no upper-zeroing.
        Pcmpistri | Vpcmpistri => lift_pcmpstr_idx(insn, ops, tg, false).map(|_| false),
        // The `*64` mnemonics are the REX.W explicit-length forms (RAX/RDX): identical
        // aggregation, and the length clamps to ≤16, so they share the same lift.
        Pcmpestri | Vpcmpestri | Pcmpestri64 | Vpcmpestri64 => {
            lift_pcmpstr_idx(insn, ops, tg, true).map(|_| false)
        }
        // SSE4.2 string compare → mask in XMM0. Same aggregation as the index
        // form; imm8[6] selects byte/word vs bit mask. VEX-128 is operand-identical.
        Pcmpistrm | Vpcmpistrm => lift_pcmpstr_mask(insn, ops, tg, false).map(|_| false),
        Pcmpestrm | Vpcmpestrm | Pcmpestrm64 | Vpcmpestrm64 => {
            lift_pcmpstr_mask(insn, ops, tg, true).map(|_| false)
        }
        // SSE4.1 insertps: lane insert + zero mask; register or m32 source.
        Insertps => lift_insertps(insn, ops, tg).map(|_| false),
        // AVX vinsertps: the VEX 3-operand form — distinct merge base (vvvv) +
        // VEX.128 upper-lane zeroing; reuses the insert-and-zero semantics.
        Vinsertps => lift_vinsertps(insn, ops, tg).map(|_| false),
        // SSE4.1 dpps: single-precision dot product; register or m128 source.
        Dpps => lift_dpps(insn, ops, tg).map(|_| false),
        // SSE4.1 dppd: double-precision dot product; register or m128 source.
        Dppd => lift_dppd(insn, ops, tg).map(|_| false),
        // AVX vdppd: VEX double-precision dot product (xmm only, no 256 form) —
        // distinct merge base (vvvv) + VEX.128 upper-lane zeroing; reuses dppd().
        Vdppd => lift_vdp(insn, ops, tg, FPrec::F64).map(|_| false),
        // VEX vdpps: 3-operand single-precision dot product, xmm and ymm (the dot
        // product runs per 128-bit lane); register or memory source 2. Supersedes the
        // xmm-only lift_vdp path for vdpps.
        Vdpps => lift_vdpps(insn, ops, tg).map(|_| false),
        // SSE4.1 phminposuw / VEX vphminposuw: min unsigned word + index.
        Phminposuw => lift_phminposuw(insn, ops, tg, false).map(|_| false),
        Vphminposuw => lift_phminposuw(insn, ops, tg, true).map(|_| false),
        // SSE4.1 mpsadbw / VEX vmpsadbw: sum-of-abs-diff windows (imm8), xmm/ymm.
        Mpsadbw => lift_mpsadbw(insn, ops, tg, false).map(|_| false),
        Vmpsadbw => lift_mpsadbw(insn, ops, tg, true).map(|_| false),
        Vpaddb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::Add).map(|_| false),
        Vpaddw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::Add).map(|_| false),
        Vpaddd => lift_vpacked_bin_avx(insn, ops, tg, 4, PackedBinOp::Add).map(|_| false),
        Vpaddq => lift_vpacked_bin_avx(insn, ops, tg, 8, PackedBinOp::Add).map(|_| false),
        Vpsubb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::Sub).map(|_| false),
        Vpsubw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::Sub).map(|_| false),
        Vpsubd => lift_vpacked_bin_avx(insn, ops, tg, 4, PackedBinOp::Sub).map(|_| false),
        Vpsubq => lift_vpacked_bin_avx(insn, ops, tg, 8, PackedBinOp::Sub).map(|_| false),
        // vpcmpeq*/vpcmpgt*: EVEX form (k destination) → opmask; else packed (xmm/ymm).
        // Predicate encoding (ir.rs): 0 = EQ, 6 = GT (signed).
        Vpcmpeqb => lift_vpcmp_fixed_or_packed(insn, ops, tg, 1, PackedBinOp::CmpEq, 0, false)
            .map(|_| false),
        Vpcmpeqw => lift_vpcmp_fixed_or_packed(insn, ops, tg, 2, PackedBinOp::CmpEq, 0, false)
            .map(|_| false),
        Vpcmpeqd => lift_vpcmp_fixed_or_packed(insn, ops, tg, 4, PackedBinOp::CmpEq, 0, false)
            .map(|_| false),
        Vpcmpeqq => lift_vpcmp_fixed_or_packed(insn, ops, tg, 8, PackedBinOp::CmpEq, 0, false)
            .map(|_| false),
        Vpcmpgtb => {
            lift_vpcmp_fixed_or_packed(insn, ops, tg, 1, PackedBinOp::CmpGt, 6, true).map(|_| false)
        }
        Vpcmpgtw => {
            lift_vpcmp_fixed_or_packed(insn, ops, tg, 2, PackedBinOp::CmpGt, 6, true).map(|_| false)
        }
        Vpcmpgtd => {
            lift_vpcmp_fixed_or_packed(insn, ops, tg, 4, PackedBinOp::CmpGt, 6, true).map(|_| false)
        }
        Vpcmpgtq => {
            lift_vpcmp_fixed_or_packed(insn, ops, tg, 8, PackedBinOp::CmpGt, 6, true).map(|_| false)
        }
        Vpminub => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::MinU).map(|_| false),
        Vpmaxub => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::MaxU).map(|_| false),
        // Dword packed min/max (SSE4.1 VEX + EVEX): perl/python3 hit vpminud.
        // Width-generic (128/256/512) + masked via lift_vpacked_bin_avx.
        Vpminud => lift_vpacked_bin_avx(insn, ops, tg, 4, PackedBinOp::MinU).map(|_| false),
        Vpmaxud => lift_vpacked_bin_avx(insn, ops, tg, 4, PackedBinOp::MaxU).map(|_| false),
        Vpminsd => lift_vpacked_bin_avx(insn, ops, tg, 4, PackedBinOp::MinS).map(|_| false),
        Vpmaxsd => lift_vpacked_bin_avx(insn, ops, tg, 4, PackedBinOp::MaxS).map(|_| false),
        // VEX packed-int sweep: saturating add/sub, rounding average, and the
        // byte/word min/max forms missing until now. All width-generic (xmm/ymm) + mem via
        // lift_vpacked_bin_avx, reusing the existing PackedBinOp primitives (jit == interp).
        Vpaddsb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::AddSatS).map(|_| false),
        Vpaddsw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::AddSatS).map(|_| false),
        Vpaddusb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::AddSatU).map(|_| false),
        Vpaddusw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::AddSatU).map(|_| false),
        Vpsubsb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::SubSatS).map(|_| false),
        Vpsubsw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::SubSatS).map(|_| false),
        Vpsubusb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::SubSatU).map(|_| false),
        Vpsubusw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::SubSatU).map(|_| false),
        Vpavgb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::AvgU).map(|_| false),
        Vpavgw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::AvgU).map(|_| false),
        Vpmaxsb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::MaxS).map(|_| false),
        Vpmaxsw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MaxS).map(|_| false),
        Vpmaxuw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MaxU).map(|_| false),
        Vpminsb => lift_vpacked_bin_avx(insn, ops, tg, 1, PackedBinOp::MinS).map(|_| false),
        Vpminsw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MinS).map(|_| false),
        Vpminuw => lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MinU).map(|_| false),
        // SDM Vol 2B §4.3, PMINSB/PMINSW, PMINUB/PMINUW,
        // PMAXSB/PMAXSW/PMAXSD/PMAXSQ, PMAXUB/PMAXUW: legacy in-place forms.
        Pminsb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::MinS).map(|_| false),
        Pminuw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MinU).map(|_| false),
        Pmaxsb => lift_vpacked_bin(insn, ops, tg, 1, PackedBinOp::MaxS).map(|_| false),
        Pmaxuw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MaxU).map(|_| false),
        // SSSE3 rounded-high multiply `pmulhrsw`/`vpmulhrsw`: per signed word,
        // bits [16:1] of the product, rounded. New PackedBinOp primitive; SSE + VEX.
        Pmulhrsw => lift_vpacked_bin(insn, ops, tg, 2, PackedBinOp::MulHiRoundedS16).map(|_| false),
        Vpmulhrsw => {
            lift_vpacked_bin_avx(insn, ops, tg, 2, PackedBinOp::MulHiRoundedS16).map(|_| false)
        }
        // VEX multiply-add `vpmaddwd`/`vpmaddubsw`: width-generic (xmm/ymm) +
        // reg/mem src2 via the shared exec_v_pmadd. `vpmaddwd` reuses the same core widened
        // from the legacy SSE2 form; `vpmaddubsw` is the SSSE3 unsigned×signed byte-pair
        // saturating multiply-add.
        Vpmaddwd => lift_vpmadd(insn, ops, tg, false).map(|_| false),
        Vpmaddubsw => lift_vpmadd(insn, ops, tg, true).map(|_| false),
        // SSSE3 legacy `pmaddubsw`: the SSE 2-operand form (dst == src1).
        Pmaddubsw => lift_pmaddubsw(insn, ops, tg).map(|_| false),
        // Packed absolute value `vpabs{b,w,d,q}` (VEX/EVEX): any width, masked.
        Pabsb => lift_pabs(insn, ops, tg, 1).map(|_| false),
        Pabsw => lift_pabs(insn, ops, tg, 2).map(|_| false),
        Pabsd => lift_pabs(insn, ops, tg, 4).map(|_| false),
        Vpabsb => lift_vpabs(insn, ops, tg, 1).map(|_| false),
        Vpabsw => lift_vpabs(insn, ops, tg, 2).map(|_| false),
        Vpabsd => lift_vpabs(insn, ops, tg, 4).map(|_| false),
        Vpabsq => lift_vpabs(insn, ops, tg, 8).map(|_| false),
        // Masked EVEX unary lane ops: lzcnt / rotate-imm / conflict-detect.
        Vplzcntd => lift_vp_unary_lane(insn, ops, VpUnaryOp::Lzcnt, 4).map(|_| false),
        Vplzcntq => lift_vp_unary_lane(insn, ops, VpUnaryOp::Lzcnt, 8).map(|_| false),
        Vprold => lift_vp_unary_lane(insn, ops, VpUnaryOp::Rol, 4).map(|_| false),
        Vprolq => lift_vp_unary_lane(insn, ops, VpUnaryOp::Rol, 8).map(|_| false),
        Vpconflictd => lift_vp_unary_lane(insn, ops, VpUnaryOp::Conflict, 4).map(|_| false),
        Vpconflictq => lift_vp_unary_lane(insn, ops, VpUnaryOp::Conflict, 8).map(|_| false),
        // Masked EVEX blend `vpblendm{d,q}`: opmask is the blend control.
        Vpblendmd => lift_vp_blendm(insn, ops, tg, 4).map(|_| false),
        Vpblendmq => lift_vp_blendm(insn, ops, tg, 8).map(|_| false),
        // Masked EVEX 128-bit-lane shuffle: elem = masking granularity.
        Vshuff32x4 => lift_vshuf_lane(insn, ops, 4).map(|_| false),
        Vshuff64x2 => lift_vshuf_lane(insn, ops, 8).map(|_| false),
        // Masked EVEX per-qword unaligned byte gather `vpmultishiftqb` (VBMI).
        Vpmultishiftqb => lift_vp_multishift(insn, ops).map(|_| false),
        // EVEX-only 64-bit packed min/max (AVX-512). 128-bit only.
        Vpmaxuq => lift_evex_packed_bin_128(insn, ops, tg, 8, PackedBinOp::MaxU).map(|_| false),
        Vpminuq => lift_evex_packed_bin_128(insn, ops, tg, 8, PackedBinOp::MinU).map(|_| false),
        Vpmaxsq => lift_evex_packed_bin_128(insn, ops, tg, 8, PackedBinOp::MaxS).map(|_| false),
        Vpminsq => lift_evex_packed_bin_128(insn, ops, tg, 8, PackedBinOp::MinS).map(|_| false),
        // AVX-512DQ 64-bit packed multiply-low `vpmullq`: width-generic
        // (128/256/512) register or memory src2, masked/zeroing. openssl/curl hit it.
        Vpmullq => lift_vpacked_bin_avx(insn, ops, tg, 8, PackedBinOp::MulLo64).map(|_| false),
        // EVEX vpcmp{,u}{b,w,d,q} → opmask.
        // EVEX vptestm/vptestnm → opmask (glibc AVX-512 strlen/memchr).
        Vptestmb => lift_vptest(insn, ops, tg, 1, false).map(|_| false),
        Vptestmw => lift_vptest(insn, ops, tg, 2, false).map(|_| false),
        Vptestmd => lift_vptest(insn, ops, tg, 4, false).map(|_| false),
        Vptestmq => lift_vptest(insn, ops, tg, 8, false).map(|_| false),
        Vptestnmb => lift_vptest(insn, ops, tg, 1, true).map(|_| false),
        Vptestnmw => lift_vptest(insn, ops, tg, 2, true).map(|_| false),
        Vptestnmd => lift_vptest(insn, ops, tg, 4, true).map(|_| false),
        Vptestnmq => lift_vptest(insn, ops, tg, 8, true).map(|_| false),
        Vpcmpb => lift_vpcmp(insn, ops, tg, 1, true).map(|_| false),
        Vpcmpw => lift_vpcmp(insn, ops, tg, 2, true).map(|_| false),
        Vpcmpd => lift_vpcmp(insn, ops, tg, 4, true).map(|_| false),
        Vpcmpq => lift_vpcmp(insn, ops, tg, 8, true).map(|_| false),
        Vpcmpub => lift_vpcmp(insn, ops, tg, 1, false).map(|_| false),
        Vpcmpuw => lift_vpcmp(insn, ops, tg, 2, false).map(|_| false),
        Vpcmpud => lift_vpcmp(insn, ops, tg, 4, false).map(|_| false),
        Vpcmpuq => lift_vpcmp(insn, ops, tg, 8, false).map(|_| false),
        // Opmask flag tests kortest{b,w,d,q}.
        Kortestb => lift_kortest(insn, ops, 8).map(|_| false),
        Kortestw => lift_kortest(insn, ops, 16).map(|_| false),
        Kortestd => lift_kortest(insn, ops, 32).map(|_| false),
        Kortestq => lift_kortest(insn, ops, 64).map(|_| false),
        Kmovb => lift_kmov(insn, ops, tg, 8).map(|_| false),
        Kmovw => lift_kmov(insn, ops, tg, 16).map(|_| false),
        Kmovd => lift_kmov(insn, ops, tg, 32).map(|_| false),
        Kmovq => lift_kmov(insn, ops, tg, 64).map(|_| false),
        Vpmovmskb => {
            let t = tg.fresh();
            if let Some(src) = reg_ymm(insn, 1) {
                ops.push(IrOp::VMoveMaskB256 { dst: t, src }); // 32-byte mask
            } else {
                let src = reg_xmm(insn, 1).or_unsupported(insn)?;
                ops.push(IrOp::VMoveMaskB { dst: t, src });
            }
            let dst = lower_write_target(insn, 0, ops, tg)?;
            emit_write(ops, tg, dst, Val::Temp(t));
            Ok(false)
        }
        Vpshufb => {
            // EVEX zmm (or any masked EVEX form) → the shared wide helper. Register idx
            // only (memory idx deferred for the 512-bit form). cal hits `vpshufb zmm`.
            if reg_zmm(insn, 0).is_some() || evex_is_masked(insn) {
                let (d, bytes) = vec_operand(insn, 0).or_unsupported(insn)?;
                let a = vec_operand_reg(insn, 1).or_unsupported(insn)?;
                let idx = vec_operand_reg(insn, 2).or_unsupported(insn)?;
                ops.push(IrOp::VPshufbWide {
                    dst: d,
                    a,
                    idx,
                    bytes,
                    writemask: evex_writemask(insn),
                    zeroing: insn.zeroing_masking(),
                });
                return Ok(false);
            }
            // 3-operand `dst = pshufb(op1, op2)`. YMM → the 256-bit per-lane form.
            if let Some(d) = reg_ymm(insn, 0) {
                let a = reg_ymm(insn, 1).or_unsupported(insn)?;
                vec_src_dispatch!(
                    insn,
                    ops,
                    tg,
                    reg_ymm,
                    2,
                    |idx| ops.push(IrOp::VPshufb256 { dst: d, a, idx }),
                    |addr| ops.push(IrOp::VPshufb256M {
                        fault: Default::default(),
                        dst: d,
                        a,
                        addr
                    })
                );
                return Ok(false);
            }
            // VEX.128 3-operand `vpshufb dst, op1, op2`.
            let d = reg_xmm(insn, 0).or_unsupported(insn)?;
            let a = reg_xmm(insn, 1).or_unsupported(insn)?;
            vec_src_dispatch!(
                insn,
                ops,
                tg,
                reg_xmm,
                2,
                // Register idx: shuffle op1's data directly; `VPshufb` reads `a` and
                // `idx` before writing `dst`, so an idx that aliases dst is safe. No
                // pre-copy of op1 into dst.
                |idx| ops.push(IrOp::VPshufb { dst: d, a, idx }),
                |addr| {
                    ops.push(IrOp::VPshufbM {
                        fault: Default::default(),
                        dst: d,
                        a,
                        addr,
                    });
                }
            );
            ops.push(IrOp::VZeroUpper { reg: d }); // VEX.128 clears bits 255:128
            Ok(false)
        }
        Vzeroupper | Vzeroall => {
            // vzeroall zeros the whole register (incl. low 128); vzeroupper preserves it.
            ops.push(IrOp::VZeroUpperAll {
                clear_low: insn.mnemonic() == Vzeroall,
            });
            Ok(false)
        }
        // AVX2 broadcast: replicate the low element across the dest.
        Vpbroadcastb => lift_broadcast(insn, ops, tg, 1).map(|_| false),
        Vpbroadcastw => lift_broadcast(insn, ops, tg, 2).map(|_| false),
        Vpbroadcastd => lift_broadcast(insn, ops, tg, 4).map(|_| false),
        Vpbroadcastq => lift_broadcast(insn, ops, tg, 8).map(|_| false),
        // Scalar float broadcast `vbroadcastss`/`vbroadcastsd` (AVX + EVEX):
        // replicate a 32/64-bit scalar across the dest — semantically vpbroadcastd/q.
        Vbroadcastss => lift_broadcast(insn, ops, tg, 4).map(|_| false),
        Vbroadcastsd => lift_broadcast(insn, ops, tg, 8).map(|_| false),
        // EVEX lane broadcast: replicate a 64/128/256-bit chunk across lanes.
        // openssl's v4 PRNG/crypto paths hit `vbroadcasti64x2` (previously trapped). The
        // `x` element size is the mask granularity (32→4, 64→8).
        Vbroadcastf32x2 | Vbroadcasti32x2 => {
            lift_broadcast_lane(insn, ops, tg, 8, 4).map(|_| false)
        }
        Vbroadcastf32x4 | Vbroadcasti32x4 => {
            lift_broadcast_lane(insn, ops, tg, 16, 4).map(|_| false)
        }
        Vbroadcastf64x2 | Vbroadcasti64x2 => {
            lift_broadcast_lane(insn, ops, tg, 16, 8).map(|_| false)
        }
        Vbroadcastf32x8 | Vbroadcasti32x8 => {
            lift_broadcast_lane(insn, ops, tg, 32, 4).map(|_| false)
        }
        Vbroadcastf64x4 | Vbroadcasti64x4 => {
            lift_broadcast_lane(insn, ops, tg, 32, 8).map(|_| false)
        }
        Vbroadcasti128 | Vbroadcastf128 => {
            lift_broadcast_lane(insn, ops, tg, 16, 16).map(|_| false)
        }
        // 128-bit lane insert / extract between XMM and YMM.
        Vinserti128 | Vinsertf128 => {
            let dst = reg_ymm(insn, 0).or_unsupported(insn)?;
            let src = reg_ymm(insn, 1).or_unsupported(insn)?;
            let hi = insn.immediate(3) & 1 != 0;
            if insn.op_kind(2) == OpKind::Memory {
                let addr = effective_address(insn, ops, tg)?;
                ops.push(IrOp::VInsert128M {
                    fault: Default::default(),
                    dst,
                    src,
                    addr,
                    hi,
                });
                return Ok(false);
            }
            let ins = reg_xmm(insn, 2).or_unsupported(insn)?;
            ops.push(IrOp::VInsert128 { dst, src, ins, hi });
            Ok(false)
        }
        Vextracti128 | Vextractf128 => {
            if insn.op_kind(0) == OpKind::Memory {
                return lift_vextract_wide(insn, ops, tg, 1).map(|_| false);
            }
            let dst = reg_xmm(insn, 0).or_unsupported(insn)?;
            let src = reg_ymm(insn, 1).or_unsupported(insn)?;
            let hi = insn.immediate(2) & 1 != 0;
            ops.push(IrOp::VExtract128 { dst, src, hi });
            Ok(false)
        }
        // EVEX lane inserts: 128-bit (x4/x2) or 256-bit (x4) into ZMM/YMM.
        Vinserti32x4 | Vinsertf32x4 | Vinserti64x2 | Vinsertf64x2 => {
            lift_vinsert_wide(insn, ops, 1).map(|_| false)
        }
        Vinserti64x4 | Vinsertf64x4 | Vinserti32x8 | Vinsertf32x8 => {
            lift_vinsert_wide(insn, ops, 2).map(|_| false)
        }
        // EVEX lane extracts: 128-bit (x4/x2) or 256-bit (x8/x4) out of ZMM/YMM.
        Vextracti32x4 | Vextractf32x4 | Vextracti64x2 | Vextractf64x2 => {
            lift_vextract_wide(insn, ops, tg, 1).map(|_| false)
        }
        Vextracti64x4 | Vextractf64x4 | Vextracti32x8 | Vextractf32x8 => {
            lift_vextract_wide(insn, ops, tg, 2).map(|_| false)
        }
        // EVEX cross-lane align.
        Valignd => lift_valign(insn, ops, 4).map(|_| false),
        Valignq => lift_valign(insn, ops, 8).map(|_| false),
        // VEX packed shift-by-immediate (128 + 256).
        Vpsllw => lift_vpacked_shift_avx(insn, ops, tg, 2, false, false).map(|_| false),
        Vpslld => lift_vpacked_shift_avx(insn, ops, tg, 4, false, false).map(|_| false),
        Vpsllq => lift_vpacked_shift_avx(insn, ops, tg, 8, false, false).map(|_| false),
        Vpsrlw => lift_vpacked_shift_avx(insn, ops, tg, 2, true, false).map(|_| false),
        Vpsrld => lift_vpacked_shift_avx(insn, ops, tg, 4, true, false).map(|_| false),
        Vpsrlq => lift_vpacked_shift_avx(insn, ops, tg, 8, true, false).map(|_| false),
        Vpsraw => lift_vpacked_shift_avx(insn, ops, tg, 2, true, true).map(|_| false),
        Vpsrad => lift_vpacked_shift_avx(insn, ops, tg, 4, true, true).map(|_| false),
        // vpsraq: AVX-512 only (no VEX form) — arithmetic 64-bit right shift.
        Vpsraq => lift_vpacked_shift_avx(insn, ops, tg, 8, true, true).map(|_| false),
        // AVX2/AVX-512 per-element variable shifts `vp{sll,srl,sra}v{w,d,q}`.
        Vpsllvw => lift_vshift_var(insn, ops, tg, 2, false, false).map(|_| false),
        Vpsllvd => lift_vshift_var(insn, ops, tg, 4, false, false).map(|_| false),
        Vpsllvq => lift_vshift_var(insn, ops, tg, 8, false, false).map(|_| false),
        Vpsrlvw => lift_vshift_var(insn, ops, tg, 2, true, false).map(|_| false),
        Vpsrlvd => lift_vshift_var(insn, ops, tg, 4, true, false).map(|_| false),
        Vpsrlvq => lift_vshift_var(insn, ops, tg, 8, true, false).map(|_| false),
        Vpsravw => lift_vshift_var(insn, ops, tg, 2, true, true).map(|_| false),
        Vpsravd => lift_vshift_var(insn, ops, tg, 4, true, true).map(|_| false),
        Vpsravq => lift_vshift_var(insn, ops, tg, 8, true, true).map(|_| false),

        // AVX2 cross-lane permutes, register or memory sources.
        Vpermq | Vpermpd if insn.op_kind(2) == OpKind::Immediate8 => {
            // imm8 4-qword cross-lane permute (vpermq and vpermpd are identical on the
            // 4×64-bit lanes). Register OR memory source — the mem form loads 256 bits
            // into dst first (openssl rsaz signing emits `vpermq ymm,[mem],imm`).
            let dst = reg_ymm(insn, 0).or_unsupported(insn)?;
            let imm = insn.immediate8();
            let src = match reg_ymm(insn, 1) {
                Some(s) => s,
                None if insn.op_kind(1) == OpKind::Memory => {
                    let addr = effective_address(insn, ops, tg)?;
                    ops.push(IrOp::VLoadWide {
                        fault: Default::default(),
                        dst,
                        addr,
                        bytes: 32,
                    });
                    dst
                }
                None => return Err(unsupported_insn(insn)),
            };
            ops.push(IrOp::VPermq { dst, src, imm });
            Ok(false)
        }
        // Vector-index `vpermq` (VEX.256 / EVEX) — single-source cross-lane permute. The
        // imm8 form is matched above; python3 hits the EVEX-512 vector-index form.
        Vpermq => lift_vperm1(insn, ops, tg, 8).map(|_| false),
        // `vpermd` and `vpermps` are bit-identical: both cross-lane gather 8 dwords by a full
        // per-lane index vector (`vpermps` is the float name, same encoding). This DOES cross
        // 128-bit lanes — genuine 256-bit gather, not a two-half split.
        Vpermd | Vpermps => {
            // EVEX-512 or masked → the shared single-source permute; VEX.256 → ymm fast path.
            if reg_zmm(insn, 0).is_some()
                || evex_is_masked(insn)
                || (insn.encoding() == iced_x86::EncodingKind::VEX
                    && insn.op_kind(2) == OpKind::Memory)
            {
                return lift_vperm1(insn, ops, tg, 4).map(|_| false);
            }
            let dst = reg_ymm(insn, 0).or_unsupported(insn)?;
            let ctrl = reg_ymm(insn, 1).or_unsupported(insn)?;
            let src = reg_ymm(insn, 2).or_unsupported(insn)?;
            ops.push(IrOp::VPermd { dst, ctrl, src });
            Ok(false)
        }
        Vperm2i128 | Vperm2f128 => {
            let dst = reg_ymm(insn, 0).or_unsupported(insn)?;
            let a = reg_ymm(insn, 1).or_unsupported(insn)?;
            if insn.op_kind(2) == OpKind::Memory {
                let addr = effective_address(insn, ops, tg)?;
                ops.push(IrOp::VPerm2i128M {
                    fault: Default::default(),
                    dst,
                    a,
                    addr,
                    imm: insn.immediate(3) as u8,
                });
                return Ok(false);
            }
            let b = reg_ymm(insn, 2).or_unsupported(insn)?;
            let imm = insn.immediate(3) as u8;
            ops.push(IrOp::VPerm2i128 { dst, a, b, imm });
            Ok(false)
        }
        // AVX `vptest` (+ legacy `ptest`): flags-only AND test. op0 = DEST, op1 =
        // SRC. YMM → 256-bit form; memory sources read the full operand.
        Ptest | Vptest => {
            // SDM Vol 2B, PTEST: legacy memory source is m128.
            if insn.op_kind(1) == OpKind::Memory {
                let (a, bytes) = vec_operand(insn, 0).or_unsupported(insn)?;
                let addr = if insn.mnemonic() == Ptest {
                    legacy_sse_memory(insn, ops, tg)?
                } else {
                    effective_address(insn, ops, tg)?
                };
                ops.push(IrOp::VPtestM {
                    bytes,
                    elem: 0,
                    fault: Default::default(),
                    a,
                    addr,
                });
                return Ok(false);
            }
            if let Some(a) = reg_ymm(insn, 0) {
                let b = reg_ymm(insn, 1).or_unsupported(insn)?;
                ops.push(IrOp::VPtest { a, b, w256: true });
                return Ok(false);
            }
            let a = reg_xmm(insn, 0).or_unsupported(insn)?;
            let b = reg_xmm(insn, 1).or_unsupported(insn)?;
            ops.push(IrOp::VPtest { a, b, w256: false });
            Ok(false)
        }
        // AVX `vtestps`/`vtestpd`: flags-only sign-bit AND/ANDN test (xmm/ymm).
        // op0 = DEST, op1 = SRC. `elem` = 4 (ps) / 8 (pd). Register src.
        Vtestps | Vtestpd => {
            let elem = if matches!(insn.mnemonic(), Vtestpd) {
                8
            } else {
                4
            };
            let (a, bytes) = if let Some(y) = reg_ymm(insn, 0) {
                (y, 32u16)
            } else {
                (reg_xmm(insn, 0).or_unsupported(insn)?, 16u16)
            };
            if insn.op_kind(1) == OpKind::Memory {
                let addr = effective_address(insn, ops, tg)?;
                ops.push(IrOp::VPtestM {
                    fault: Default::default(),
                    a,
                    addr,
                    bytes,
                    elem,
                });
                return Ok(false);
            }
            let b = if bytes == 32 {
                reg_ymm(insn, 1).or_unsupported(insn)?
            } else {
                reg_xmm(insn, 1).or_unsupported(insn)?
            };
            ops.push(IrOp::VTestFp { a, b, elem, bytes });
            Ok(false)
        }
        Vpalignr => {
            let imm = insn.immediate(3) as u8;
            if insn.op_kind(2) == OpKind::Memory {
                if insn.encoding() != iced_x86::EncodingKind::VEX {
                    return Err(unsupported_insn(insn));
                }
                let (dst, bytes) = vec_operand(insn, 0).or_unsupported(insn)?;
                let a = vec_operand_reg(insn, 1).or_unsupported(insn)?;
                let addr = effective_address(insn, ops, tg)?;
                ops.push(IrOp::VAlignrM {
                    fault: Default::default(),
                    dst,
                    a,
                    addr,
                    imm,
                    bytes,
                });
                if bytes == 16 {
                    ops.push(IrOp::VZeroUpper { reg: dst });
                }
                return Ok(false);
            }
            // YMM → per-lane 256-bit form; VEX.128 → 3-operand in-place align.
            if let Some(dst) = reg_ymm(insn, 0) {
                let a = reg_ymm(insn, 1).or_unsupported(insn)?;
                let b = reg_ymm(insn, 2).or_unsupported(insn)?;
                ops.push(IrOp::VPalignr256 { dst, a, b, imm });
                return Ok(false);
            }
            let d = reg_xmm(insn, 0).or_unsupported(insn)?;
            let a = reg_xmm(insn, 1).or_unsupported(insn)?;
            let b = reg_xmm(insn, 2).or_unsupported(insn)?;
            // `VAlignr` reads `a` (high) and `src`=b (low) before writing dst, so a
            // register op2 aliasing dst is safe — no pre-copy of op1 into dst.
            ops.push(IrOp::VAlignr {
                dst: d,
                a,
                src: b,
                imm,
            });
            ops.push(IrOp::VZeroUpper { reg: d }); // VEX.128 clears bits 255:128
            Ok(false)
        }

        // --- SSE/SSE2 floating point (§3.1 M8) ---
        // Scalar float move (xmm forms; the mem `Movsd` string form is handled above).
        // AMD APM Vol 4, MOVNTSS/MOVNTSD: scalar stores. As with MOVNTI,
        // the memory model currently uses ordinary sized stores for the hint.
        Movntss => lift_scalar_fmove(insn, ops, tg, FPrec::F32).map(|_| false),
        Movntsd => lift_scalar_fmove(insn, ops, tg, FPrec::F64).map(|_| false),
        Extrq | Insertq => lift_sse4a_bitfield(insn, ops, tg).map(|_| false),
        Movss => lift_scalar_fmove(insn, ops, tg, FPrec::F32).map(|_| false),
        Movsd => lift_scalar_fmove(insn, ops, tg, FPrec::F64).map(|_| false),
        Vmovss => lift_vscalar_fmove(insn, ops, tg, FPrec::F32).map(|_| false),
        Vmovsd => lift_vscalar_fmove(insn, ops, tg, FPrec::F64).map(|_| false),
        Addss => lift_float_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F32, true).map(|_| false),
        Addsd => lift_float_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F64, true).map(|_| false),
        Addps => lift_float_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F32, false).map(|_| false),
        Addpd => lift_float_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F64, false).map(|_| false),
        Subss => lift_float_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F32, true).map(|_| false),
        Subsd => lift_float_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F64, true).map(|_| false),
        Subps => lift_float_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F32, false).map(|_| false),
        Subpd => lift_float_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F64, false).map(|_| false),
        Mulss => lift_float_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F32, true).map(|_| false),
        Mulsd => lift_float_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F64, true).map(|_| false),
        Mulps => lift_float_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F32, false).map(|_| false),
        Mulpd => lift_float_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F64, false).map(|_| false),
        Divss => lift_float_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F32, true).map(|_| false),
        Divsd => lift_float_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F64, true).map(|_| false),
        Divps => lift_float_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F32, false).map(|_| false),
        Divpd => lift_float_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F64, false).map(|_| false),
        // VEX forms are operand-identical and set the same flags (no vector dest → no
        // upper-zeroing), so they share the SSE lowering.
        Ucomiss | Comiss | Vucomiss | Vcomiss => {
            lift_float_cmp(insn, ops, tg, FPrec::F32).map(|_| false)
        }
        Ucomisd | Comisd | Vucomisd | Vcomisd => {
            lift_float_cmp(insn, ops, tg, FPrec::F64).map(|_| false)
        }
        Cmpss => lift_float_cmp_mask(insn, ops, tg, FPrec::F32, true).map(|_| false),
        Cmppd => lift_float_cmp_mask(insn, ops, tg, FPrec::F64, false).map(|_| false),
        Cmpps => lift_float_cmp_mask(insn, ops, tg, FPrec::F32, false).map(|_| false),
        // VEX 3-operand `vcmp{ss,sd,ps,pd}` (VEX.128 + VEX.256): op1 != dst, imm8
        // predicate is the last operand; VEX.128 zeroes 255:128, VEX.256 fills 255:128.
        Vcmpss => lift_vfloat_cmp_mask(insn, ops, tg, FPrec::F32, true).map(|_| false),
        Vcmpsd => lift_vfloat_cmp_mask(insn, ops, tg, FPrec::F64, true).map(|_| false),
        Vcmpps => lift_vfloat_cmp_mask(insn, ops, tg, FPrec::F32, false).map(|_| false),
        Vcmppd => lift_vfloat_cmp_mask(insn, ops, tg, FPrec::F64, false).map(|_| false),
        Cvtsi2ss => lift_cvt_from_int(insn, ops, tg, FPrec::F32).map(|_| false),
        Cvtsi2sd => lift_cvt_from_int(insn, ops, tg, FPrec::F64).map(|_| false),
        Vcvtsi2ss => lift_vcvt_from_int(insn, ops, tg, FPrec::F32, true).map(|_| false),
        Vcvtsi2sd => lift_vcvt_from_int(insn, ops, tg, FPrec::F64, true).map(|_| false),
        Vcvtusi2ss => lift_vcvt_from_int(insn, ops, tg, FPrec::F32, false).map(|_| false),
        Vcvtusi2sd => lift_vcvt_from_int(insn, ops, tg, FPrec::F64, false).map(|_| false),
        Cvttss2si | Vcvttss2si => lift_cvt_to_int(insn, ops, tg, FPrec::F32, true).map(|_| false),
        Cvtss2si | Vcvtss2si => lift_cvt_to_int(insn, ops, tg, FPrec::F32, false).map(|_| false),
        Cvttsd2si | Vcvttsd2si => lift_cvt_to_int(insn, ops, tg, FPrec::F64, true).map(|_| false),
        Cvtsd2si | Vcvtsd2si => lift_cvt_to_int(insn, ops, tg, FPrec::F64, false).map(|_| false),
        // AVX-512 unsigned conversions `cvt(t)s*2usi`.
        Vcvttss2usi => {
            lift_cvt_to_int_signed(insn, ops, tg, FPrec::F32, true, false).map(|_| false)
        }
        Vcvtss2usi => {
            lift_cvt_to_int_signed(insn, ops, tg, FPrec::F32, false, false).map(|_| false)
        }
        Vcvttsd2usi => {
            lift_cvt_to_int_signed(insn, ops, tg, FPrec::F64, true, false).map(|_| false)
        }
        Vcvtsd2usi => {
            lift_cvt_to_int_signed(insn, ops, tg, FPrec::F64, false, false).map(|_| false)
        }
        Cvtss2sd => lift_cvt_float(insn, ops, tg, FPrec::F32, FPrec::F64).map(|_| false),
        Cvtsd2ss => lift_cvt_float(insn, ops, tg, FPrec::F64, FPrec::F32).map(|_| false),
        // Packed float↔int converts `cvt*p*`. SSE + VEX.128; 256/512 deferred.
        Cvtdq2ps => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Dq2Ps, false).map(|_| false),
        Cvtps2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Ps2Dq, false).map(|_| false),
        Cvttps2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Tps2Dq, false).map(|_| false),
        Cvtdq2pd => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Dq2Pd, false).map(|_| false),
        Cvtps2pd => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Ps2Pd, false).map(|_| false),
        Cvtpd2ps => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Pd2Ps, false).map(|_| false),
        Cvtpd2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Pd2Dq, false).map(|_| false),
        Cvttpd2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Tpd2Dq, false).map(|_| false),
        Vcvtdq2ps => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Dq2Ps, true).map(|_| false),
        Vcvtps2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Ps2Dq, true).map(|_| false),
        Vcvttps2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Tps2Dq, true).map(|_| false),
        Vcvtdq2pd => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Dq2Pd, true).map(|_| false),
        Vcvtps2pd => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Ps2Pd, true).map(|_| false),
        Vcvtpd2ps => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Pd2Ps, true).map(|_| false),
        Vcvtpd2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Pd2Dq, true).map(|_| false),
        Vcvttpd2dq => lift_packed_cvt(insn, ops, tg, PackedCvtKind::Tpd2Dq, true).map(|_| false),
        // F16C half↔single converts: vcvtph2ps (half→single, xmm/ymm dst),
        // vcvtps2ph (single→half, imm8 rounding; register or memory destination).
        Vcvtph2ps => lift_vcvtph2ps(insn, ops, tg).map(|_| false),
        Vcvtps2ph => lift_vcvtps2ph(insn, ops, tg).map(|_| false),
        // VEX scalar float convert: 3-operand — bits 127:32/64 from op1,
        // converted low element from op2, and bits 255:128 zeroed.
        Vcvtss2sd => lift_vcvt_scalar(insn, ops, tg, FPrec::F32, FPrec::F64).map(|_| false),
        Vcvtsd2ss => lift_vcvt_scalar(insn, ops, tg, FPrec::F64, FPrec::F32).map(|_| false),
        Minss => lift_float_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F32, true).map(|_| false),
        Minsd => lift_float_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F64, true).map(|_| false),
        Minps => lift_float_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F32, false).map(|_| false),
        Minpd => lift_float_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F64, false).map(|_| false),
        Maxss => lift_float_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F32, true).map(|_| false),
        Maxsd => lift_float_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F64, true).map(|_| false),
        Maxps => lift_float_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F32, false).map(|_| false),
        Maxpd => lift_float_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F64, false).map(|_| false),
        // VEX-128 scalar/packed float arithmetic: 3-operand `dst = op(a, b)`.
        Vaddss => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F32, true).map(|_| false),
        Vaddsd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F64, true).map(|_| false),
        Vaddps => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F32, false).map(|_| false),
        Vaddpd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Add, FPrec::F64, false).map(|_| false),
        Vsubss => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F32, true).map(|_| false),
        Vsubsd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F64, true).map(|_| false),
        Vsubps => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F32, false).map(|_| false),
        Vsubpd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Sub, FPrec::F64, false).map(|_| false),
        Vmulss => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F32, true).map(|_| false),
        Vmulsd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F64, true).map(|_| false),
        Vmulps => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F32, false).map(|_| false),
        Vmulpd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Mul, FPrec::F64, false).map(|_| false),
        Vdivss => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F32, true).map(|_| false),
        Vdivsd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F64, true).map(|_| false),
        Vdivps => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F32, false).map(|_| false),
        Vdivpd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Div, FPrec::F64, false).map(|_| false),
        Vminss => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F32, true).map(|_| false),
        Vminsd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F64, true).map(|_| false),
        Vminps => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F32, false).map(|_| false),
        Vminpd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Min, FPrec::F64, false).map(|_| false),
        Vmaxss => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F32, true).map(|_| false),
        Vmaxsd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F64, true).map(|_| false),
        Vmaxps => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F32, false).map(|_| false),
        Vmaxpd => lift_vfloat_bin(insn, ops, tg, FloatBinOp::Max, FPrec::F64, false).map(|_| false),
        // SSE3 lane-combining packed float `h{add,sub}p` / `addsubp`: legacy
        // 2-operand + VEX.128 3-operand, register or 128-bit memory src. a managed runtime
        // math emits `vhaddpd`. VEX forms clear bits 255:128.
        Haddps => lift_hfloat(insn, ops, tg, HFloatOp::HAdd, FPrec::F32).map(|_| false),
        Haddpd => lift_hfloat(insn, ops, tg, HFloatOp::HAdd, FPrec::F64).map(|_| false),
        Hsubps => lift_hfloat(insn, ops, tg, HFloatOp::HSub, FPrec::F32).map(|_| false),
        Hsubpd => lift_hfloat(insn, ops, tg, HFloatOp::HSub, FPrec::F64).map(|_| false),
        Addsubps => lift_hfloat(insn, ops, tg, HFloatOp::AddSub, FPrec::F32).map(|_| false),
        Addsubpd => lift_hfloat(insn, ops, tg, HFloatOp::AddSub, FPrec::F64).map(|_| false),
        Vhaddps => lift_vhfloat(insn, ops, tg, HFloatOp::HAdd, FPrec::F32).map(|_| false),
        Vhaddpd => lift_vhfloat(insn, ops, tg, HFloatOp::HAdd, FPrec::F64).map(|_| false),
        Vhsubps => lift_vhfloat(insn, ops, tg, HFloatOp::HSub, FPrec::F32).map(|_| false),
        Vhsubpd => lift_vhfloat(insn, ops, tg, HFloatOp::HSub, FPrec::F64).map(|_| false),
        Vaddsubps => lift_vhfloat(insn, ops, tg, HFloatOp::AddSub, FPrec::F32).map(|_| false),
        Vaddsubpd => lift_vhfloat(insn, ops, tg, HFloatOp::AddSub, FPrec::F64).map(|_| false),
        // SSSE3 packed-integer horizontal `ph{add,sub}{w,d,sw}`: legacy 2-operand
        // + VEX.128 3-operand, register or 128-bit memory src. a managed runtime's JIT'd code
        // emits `vphaddd`. The `sw` variants signed-saturate; VEX forms clear bits 255:128.
        Phaddw => lift_hint(insn, ops, tg, HIntOp::AddW).map(|_| false),
        Phaddd => lift_hint(insn, ops, tg, HIntOp::AddD).map(|_| false),
        Phaddsw => lift_hint(insn, ops, tg, HIntOp::AddSw).map(|_| false),
        Phsubw => lift_hint(insn, ops, tg, HIntOp::SubW).map(|_| false),
        Phsubd => lift_hint(insn, ops, tg, HIntOp::SubD).map(|_| false),
        Phsubsw => lift_hint(insn, ops, tg, HIntOp::SubSw).map(|_| false),
        Vphaddw => lift_vhint(insn, ops, tg, HIntOp::AddW).map(|_| false),
        Vphaddd => lift_vhint(insn, ops, tg, HIntOp::AddD).map(|_| false),
        Vphaddsw => lift_vhint(insn, ops, tg, HIntOp::AddSw).map(|_| false),
        Vphsubw => lift_vhint(insn, ops, tg, HIntOp::SubW).map(|_| false),
        Vphsubd => lift_vhint(insn, ops, tg, HIntOp::SubD).map(|_| false),
        Vphsubsw => lift_vhint(insn, ops, tg, HIntOp::SubSw).map(|_| false),
        // psadbw / vpsadbw — packed sum-of-absolute-differences of bytes (66.0F.WIG F6).
        // Not horizontal, but same operand shape as the ph* ops, so it rides the
        // `HIntOp::Sad` path through lift_hint/lift_vhint. VEX forms clear bits 255:128.
        Psadbw => lift_hint(insn, ops, tg, HIntOp::Sad).map(|_| false),
        Vpsadbw => lift_vhint(insn, ops, tg, HIntOp::Sad).map(|_| false),
        Sqrtss => lift_float_unary(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F32, true).map(|_| false),
        Sqrtsd => lift_float_unary(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F64, true).map(|_| false),
        // VEX scalar sqrt: 3-operand — sqrt(op2 low), upper from op1, 255:128
        // cleared. python3 hits vsqrtsd.
        Vsqrtss => {
            lift_vfloat_unary_scalar(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F32).map(|_| false)
        }
        Vsqrtsd => {
            lift_vfloat_unary_scalar(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F64).map(|_| false)
        }
        // VEX packed sqrt: 2-operand — whole dst = sqrt(op1) lane-wise, 255:128
        // cleared. Register or m128 source.
        Vsqrtps => {
            lift_vfloat_unary_packed(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F32).map(|_| false)
        }
        Vsqrtpd => {
            lift_vfloat_unary_packed(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F64).map(|_| false)
        }
        // Reciprocal-sqrt / reciprocal — single-precision only, exact IEEE
        // 1.0/sqrt(x) / 1.0/x (see FloatUnOp docs for the approximation choice). a real guest's
        // c5 fa 52 d0 = `vrsqrtss xmm2, xmm0, xmm0` was the concrete blocker.
        Vrsqrtss => {
            lift_vfloat_unary_scalar(insn, ops, tg, FloatUnOp::Rsqrt, FPrec::F32).map(|_| false)
        }
        Vrcpss => {
            lift_vfloat_unary_scalar(insn, ops, tg, FloatUnOp::Rcp, FPrec::F32).map(|_| false)
        }
        Vrsqrtps => {
            lift_vfloat_unary_packed(insn, ops, tg, FloatUnOp::Rsqrt, FPrec::F32).map(|_| false)
        }
        Vrcpps => {
            lift_vfloat_unary_packed(insn, ops, tg, FloatUnOp::Rcp, FPrec::F32).map(|_| false)
        }
        // FMA3 `vf[n]m{add,sub}{132,213,231}{ss,sd,ps,pd}`. python3 numerics.
        Vfmadd132ss => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, true, false, false, 0).map(|_| false)
        }
        Vfmadd132sd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, true, false, false, 0).map(|_| false)
        }
        Vfmadd132ps => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, false, false, false, 0).map(|_| false)
        }
        Vfmadd132pd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, false, false, false, 0).map(|_| false)
        }
        Vfmadd213ss => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, true, false, false, 0).map(|_| false)
        }
        Vfmadd213sd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, true, false, false, 0).map(|_| false)
        }
        Vfmadd213ps => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, false, false, false, 0).map(|_| false)
        }
        Vfmadd213pd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, false, false, false, 0).map(|_| false)
        }
        Vfmadd231ss => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, true, false, false, 0).map(|_| false)
        }
        Vfmadd231sd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, true, false, false, 0).map(|_| false)
        }
        Vfmadd231ps => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, false, false, false, 0).map(|_| false)
        }
        Vfmadd231pd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, false, false, false, 0).map(|_| false)
        }
        Vfmsub132ss => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, true, false, true, 0).map(|_| false)
        }
        Vfmsub132sd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, true, false, true, 0).map(|_| false)
        }
        Vfmsub132ps => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, false, false, true, 0).map(|_| false)
        }
        Vfmsub132pd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, false, false, true, 0).map(|_| false)
        }
        Vfmsub213ss => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, true, false, true, 0).map(|_| false)
        }
        Vfmsub213sd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, true, false, true, 0).map(|_| false)
        }
        Vfmsub213ps => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, false, false, true, 0).map(|_| false)
        }
        Vfmsub213pd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, false, false, true, 0).map(|_| false)
        }
        Vfmsub231ss => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, true, false, true, 0).map(|_| false)
        }
        Vfmsub231sd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, true, false, true, 0).map(|_| false)
        }
        Vfmsub231ps => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, false, false, true, 0).map(|_| false)
        }
        Vfmsub231pd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, false, false, true, 0).map(|_| false)
        }
        Vfnmadd132ss => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, true, true, false, 0).map(|_| false)
        }
        Vfnmadd132sd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, true, true, false, 0).map(|_| false)
        }
        Vfnmadd132ps => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, false, true, false, 0).map(|_| false)
        }
        Vfnmadd132pd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, false, true, false, 0).map(|_| false)
        }
        Vfnmadd213ss => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, true, true, false, 0).map(|_| false)
        }
        Vfnmadd213sd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, true, true, false, 0).map(|_| false)
        }
        Vfnmadd213ps => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, false, true, false, 0).map(|_| false)
        }
        Vfnmadd213pd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, false, true, false, 0).map(|_| false)
        }
        Vfnmadd231ss => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, true, true, false, 0).map(|_| false)
        }
        Vfnmadd231sd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, true, true, false, 0).map(|_| false)
        }
        Vfnmadd231ps => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, false, true, false, 0).map(|_| false)
        }
        Vfnmadd231pd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, false, true, false, 0).map(|_| false)
        }
        Vfnmsub132ss => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, true, true, true, 0).map(|_| false)
        }
        Vfnmsub132sd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, true, true, true, 0).map(|_| false)
        }
        Vfnmsub132ps => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, false, true, true, 0).map(|_| false)
        }
        Vfnmsub132pd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, false, true, true, 0).map(|_| false)
        }
        Vfnmsub213ss => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, true, true, true, 0).map(|_| false)
        }
        Vfnmsub213sd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, true, true, true, 0).map(|_| false)
        }
        Vfnmsub213ps => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, false, true, true, 0).map(|_| false)
        }
        Vfnmsub213pd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, false, true, true, 0).map(|_| false)
        }
        Vfnmsub231ss => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, true, true, true, 0).map(|_| false)
        }
        Vfnmsub231sd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, true, true, true, 0).map(|_| false)
        }
        Vfnmsub231ps => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, false, true, true, 0).map(|_| false)
        }
        Vfnmsub231pd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, false, true, true, 0).map(|_| false)
        }
        // FMA alternating-sign family: fmaddsub = even lanes SUBTRACT z / odd
        // ADD z; fmsubadd = even ADD / odd SUBTRACT. Packed only (xmm+ymm); alt_sign 1/2
        // overrides the per-lane add sign. neg_prod/neg_add stay false (base FMA).
        Vfmaddsub132ps => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, false, false, false, 1).map(|_| false)
        }
        Vfmaddsub132pd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, false, false, false, 1).map(|_| false)
        }
        Vfmaddsub213ps => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, false, false, false, 1).map(|_| false)
        }
        Vfmaddsub213pd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, false, false, false, 1).map(|_| false)
        }
        Vfmaddsub231ps => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, false, false, false, 1).map(|_| false)
        }
        Vfmaddsub231pd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, false, false, false, 1).map(|_| false)
        }
        Vfmsubadd132ps => {
            lift_fma(insn, ops, tg, 132, FPrec::F32, false, false, false, 2).map(|_| false)
        }
        Vfmsubadd132pd => {
            lift_fma(insn, ops, tg, 132, FPrec::F64, false, false, false, 2).map(|_| false)
        }
        Vfmsubadd213ps => {
            lift_fma(insn, ops, tg, 213, FPrec::F32, false, false, false, 2).map(|_| false)
        }
        Vfmsubadd213pd => {
            lift_fma(insn, ops, tg, 213, FPrec::F64, false, false, false, 2).map(|_| false)
        }
        Vfmsubadd231ps => {
            lift_fma(insn, ops, tg, 231, FPrec::F32, false, false, false, 2).map(|_| false)
        }
        Vfmsubadd231pd => {
            lift_fma(insn, ops, tg, 231, FPrec::F64, false, false, false, 2).map(|_| false)
        }
        Sqrtps => {
            lift_float_unary(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F32, false).map(|_| false)
        }
        Sqrtpd => {
            lift_float_unary(insn, ops, tg, FloatUnOp::Sqrt, FPrec::F64, false).map(|_| false)
        }

        Movzx => lift_movzx(insn, ops, tg).map(|_| false),
        Movsx | Movsxd => lift_movsx(insn, ops, tg).map(|_| false),
        Cbw => lift_cbw_family(ops, tg, 1, 2).map(|_| false),
        Cwde => lift_cbw_family(ops, tg, 2, 4).map(|_| false),
        Cdqe => lift_cbw_family(ops, tg, 4, 8).map(|_| false),
        Cwd => lift_sign_into_dx(ops, tg, 2).map(|_| false),
        Cdq => lift_sign_into_dx(ops, tg, 4).map(|_| false),
        Cqo => lift_sign_into_dx(ops, tg, 8).map(|_| false),

        Push => lift_push(insn, ops, tg, mode).map(|_| false),
        Pop => lift_pop(insn, ops, tg, mode).map(|_| false),

        // --- control flow: ends the block ---
        Jmp => {
            let target = branch_target(insn, ops, tg, mode)?;
            ops.push(IrOp::Jump { target });
            Ok(true)
        }
        Call => {
            let slot = call_ret_slot(insn, mode)?;
            let target = branch_target(insn, ops, tg, mode)?;
            ops.push(IrOp::Call {
                fault: Default::default(),
                target,
                return_addr: mask_pc(insn.next_ip(), mode),
                slot,
                wrap_sp: mode.wraps_32(),
            });
            Ok(true)
        }
        Ret => {
            let slot = call_ret_slot(insn, mode)?;
            // `ret imm16` adds a caller-cleanup immediate to the stack pointer after
            // popping EIP; plain `ret` has no immediate (pop_extra = 0).
            let pop_extra = if insn.op_count() > 0 {
                insn.immediate16()
            } else {
                0
            };
            ops.push(IrOp::Ret {
                fault: Default::default(),
                slot,
                pop_extra,
                wrap_sp: mode.wraps_32(),
            });
            Ok(true)
        }
        // leave = mov rsp, rbp; pop rbp. A 66h override (`Leavew`) makes the pop
        // 16-bit: BP is written 16-bit (upper bits preserved) and SP advances by 2,
        // while RSP itself is still a full-width stack-pointer write (§16).
        Leave => {
            let stk = if insn.code() == Code::Leavew {
                2
            } else {
                stack_slot(mode)
            };
            let rbp = read_reg(Reg::Rbp, ops, tg);
            let rbp = stack_addr(rbp, ops, tg, mode);
            let val = tg.fresh();
            ops.push(IrOp::Load {
                fault: Default::default(),
                dst: val,
                addr: rbp,
                size: stk,
            });
            let new_rsp = tg.fresh();
            ops.push(IrOp::Add {
                dst: new_rsp,
                a: rbp,
                b: Val::Imm(stk as u64),
                size: 8,
                set_flags: FlagMask::NONE,
            });
            ops.push(IrOp::WriteReg {
                reg: Reg::Rbp,
                src: Val::Temp(val),
                size: stk,
            });
            // A 4-byte RSP write in Compat32 zero-extends → ESP wraps mod 2^32.
            ops.push(IrOp::WriteReg {
                reg: Reg::Rsp,
                src: Val::Temp(new_rsp),
                size: sp_write_size(mode),
            });
            Ok(false)
        }
        Syscall => {
            // The real AMD64 `syscall` instruction latches RCX/R11.
            ops.push(IrOp::Syscall { is_amd64: true });
            Ok(true)
        }
        Hlt => {
            ops.push(IrOp::Hlt);
            Ok(true)
        }

        // Port I/O follows the embedder-owned permission/device policy (§5.2).
        In => lift_port_io(insn, ops, tg, false).map(|_| true),
        Out => lift_port_io(insn, ops, tg, true).map(|_| true),
        Insb => lift_port_string(insn, ops, tg, mode, false, 1),
        Insw => lift_port_string(insn, ops, tg, mode, false, 2),
        Insd => lift_port_string(insn, ops, tg, mode, false, 4),
        Outsb => lift_port_string(insn, ops, tg, mode, true, 1),
        Outsw => lift_port_string(insn, ops, tg, mode, true, 2),
        Outsd => lift_port_string(insn, ops, tg, mode, true, 4),

        // Instructions that architecturally *raise an exception* rather than
        // executing: they are not lift gaps (so must NOT become
        // `UnknownInstruction`) — the guest deliberately faults here. Each ends the
        // block with RIP on the instruction so the dispatcher reports the vector.
        //   ud2  (0f 0b)  -> #UD (invalid opcode, vector 6)
        //   int3 (cc)     -> #BP (breakpoint,     vector 3)
        //   int1 (f1)     -> #DB (debug,          vector 1)
        // #UD is a fault (RIP stays on ud2); #BP/#DB are traps (RIP resumes past the
        // instruction) — `advance` carries that, HW-accurately and host-independently.

        // --- Real-mode (§17.6, sub-seam b): interrupts/exceptions are delivered
        // in-guest through the IVT, not surfaced as `Exit::Exception`. `int n`/`int3`/
        // `into` push the frame and vector; `ud2` (#UD) is a *fault* (saved IP = the
        // instruction itself), `int n`/`int3` are traps (saved IP = next instruction).
        // These arms come FIRST so Long64/Compat32 keep their existing `Trap`/`Syscall`
        // behaviour unchanged (the guards fall through when not in Real16).
        Ud2 if mode.wraps_16() => {
            // #UD fault: saved IP is the faulting instruction's own IP.
            ops.push(IrOp::IntGate {
                vector: 6,
                saved_ip: mask_pc(insn.ip(), mode),
            });
            Ok(true)
        }
        Int3 if mode.wraps_16() => {
            ops.push(IrOp::IntGate {
                vector: 3,
                saved_ip: mask_pc(insn.next_ip(), mode),
            });
            Ok(true)
        }
        Int if mode.wraps_16() => {
            // Real mode: every `int n` (incl. 0x80) is a genuine software interrupt to
            // that IVT vector — the Linux `int 0x80` syscall gate is a long/compat-mode
            // convention only.
            ops.push(IrOp::IntGate {
                vector: insn.immediate8(),
                saved_ip: mask_pc(insn.next_ip(), mode),
            });
            Ok(true)
        }
        Into if mode.wraps_16() => {
            // #OF (vector 4) iff OF set, else fall through — the OF test is at runtime.
            ops.push(IrOp::IntoGate {
                next_ip: mask_pc(insn.next_ip(), mode),
            });
            Ok(true)
        }
        Ud2 => {
            ops.push(IrOp::Trap {
                vector: 6,
                advance: 0,
            });
            Ok(true)
        }
        Int3 => {
            ops.push(IrOp::Trap {
                vector: 3,
                advance: insn.len() as u8,
            });
            Ok(true)
        }
        Int1 => {
            ops.push(IrOp::Trap {
                vector: 1,
                advance: insn.len() as u8,
            });
            Ok(true)
        }
        // `int imm8` (`CD ib`). Vector `0x80` is the Linux i386 syscall gate: surface
        // it as `Exit::Syscall` exactly like `syscall`/`sysenter` in long mode — the
        // embedder inspects `cpu_mode()` to pick the i386 vs x86-64 ABI (exit.rs). RIP
        // already advances past the 2-byte instruction (`block_end`/`guest_end`), the
        // same convention `syscall` uses. Any other `int n` is a guest-raised software
        // interrupt: model it as a trap to that vector (like `int3`/`int1`); in-guest
        // #GP/IVT delivery is out of scope in long/compat mode.
        Int => {
            if insn.immediate8() == 0x80 {
                // i386 `int 0x80` gate: same `Exit::Syscall`, but the i386 ABI
                // passes args in ECX/… so it must NOT clobber RCX/R11.
                ops.push(IrOp::Syscall { is_amd64: false });
            } else {
                ops.push(IrOp::Trap {
                    vector: insn.immediate8(),
                    advance: insn.len() as u8,
                });
            }
            Ok(true)
        }

        // Real-mode IF + FLAGS-image + IRET (§17.6, sub-seam b). Gated to Real16 so
        // Long64/Compat32 keep returning `UnknownInstruction` for these (unchanged).
        Cli if mode.wraps_16() => {
            ops.push(IrOp::SetIf { value: false });
            Ok(false)
        }
        Sti if mode.wraps_16() => {
            ops.push(IrOp::SetIf { value: true });
            Ok(false)
        }
        Pushf | Pushfd | Pushfq if !mode.wraps_16() => {
            lift_flag_stack(insn, ops, tg, mode, false)?;
            Ok(false)
        }
        Popf | Popfd | Popfq if !mode.wraps_16() => {
            lift_flag_stack(insn, ops, tg, mode, true)?;
            Ok(false)
        }
        Iret | Iretd | Iretq if !mode.wraps_16() => {
            lift_iret_user(insn, ops, tg, mode)?;
            Ok(true)
        }

        // Carry-flag ops (§17.6): `clc`/`stc`/`cmc`. (`cld`/`std` are handled above for
        // all modes via `SetDf`; `cli`/`sti` by the `SetIf` arms.)
        // SDM Vol 2A §3.2 CLC/CMC; Vol 2B §4.3 STC: only CF changes.
        Clc => {
            ops.push(IrOp::SetCf { value: Some(false) });
            Ok(false)
        }
        Stc => {
            ops.push(IrOp::SetCf { value: Some(true) });
            Ok(false)
        }
        Cmc => {
            ops.push(IrOp::SetCf { value: None });
            Ok(false)
        }

        // BCD / ASCII adjust (§17.6): `daa`/`das`/`aaa`/`aas`/`aam`/`aad`. `aam`/`aad`
        // carry the base immediate (10 for the plain `D4 0A`/`D5 0A`, any imm8 otherwise).
        // Non-terminating like `div`: `aam` may raise `#DE` (base 0) from the exec, which
        // ends the block itself.
        Daa if mode.wraps_16() => {
            ops.push(IrOp::Bcd { kind: BcdKind::Daa });
            Ok(false)
        }
        Das if mode.wraps_16() => {
            ops.push(IrOp::Bcd { kind: BcdKind::Das });
            Ok(false)
        }
        Aaa if mode.wraps_16() => {
            ops.push(IrOp::Bcd { kind: BcdKind::Aaa });
            Ok(false)
        }
        Aas if mode.wraps_16() => {
            ops.push(IrOp::Bcd { kind: BcdKind::Aas });
            Ok(false)
        }
        Aam if mode.wraps_16() => {
            ops.push(IrOp::Bcd {
                kind: BcdKind::Aam(insn.immediate8()),
            });
            Ok(false)
        }
        Aad if mode.wraps_16() => {
            ops.push(IrOp::Bcd {
                kind: BcdKind::Aad(insn.immediate8()),
            });
            Ok(false)
        }

        // Undocumented but 286-valid accumulator ops (§17.6). `salc` (`D6`): `AL = CF ?
        // 0xFF : 0x00`, no flags touched. `xlatb` (`D7`): `AL = [seg:(BX + AL)]`.
        Salc if mode.wraps_16() => {
            let cf = tg.fresh();
            ops.push(IrOp::GetCond {
                dst: cf,
                cond: Cond::Below,
            });
            // AL = 0 - CF → 0x00 (CF=0) or 0xFF (CF=1); the 1-byte WriteReg keeps AH..AX.
            let al = alu_none(ops, tg, |dst| IrOp::Sub {
                dst,
                a: Val::Imm(0),
                b: Val::Temp(cf),
                size: 1,
                set_flags: FlagMask::NONE,
            });
            ops.push(IrOp::WriteReg {
                reg: Reg::Rax,
                src: al,
                size: 1,
            });
            Ok(false)
        }

        // Flag-image transfers: `lahf` (`9F`) loads AH from the FLAGS low byte, `sahf`
        // (`9E`) stores AH into it. Valid in EVERY mode — 64-bit included, where AMD has
        // always supported them and Intel has since Nehalem; `features.rs` advertises
        // CPUID.8000_0001H:ECX.LAHF-SAHF unconditionally. Compilers emit the pair in
        // setjmp/unwind sequences, so they show up in ordinary long-mode code.
        Lahf => {
            ops.push(IrOp::Lahf);
            Ok(false)
        }
        Sahf => {
            ops.push(IrOp::Sahf);
            Ok(false)
        }

        _ => {
            if let Some(cond) = jcc_cond(insn.mnemonic()) {
                ops.push(IrOp::Branch {
                    cond,
                    taken: mask_pc(insn.near_branch_target(), mode),
                    fallthrough: mask_pc(insn.next_ip(), mode),
                });
                return Ok(true);
            }
            if let Some(cond) = setcc_cond(insn.mnemonic()) {
                return lift_setcc(insn, ops, tg, cond).map(|_| false);
            }
            if let Some(cond) = cmovcc_cond(insn.mnemonic()) {
                return lift_cmovcc(insn, ops, tg, cond).map(|_| false);
            }
            Err(unsupported_insn(insn))
        }
    }
}

// --- per-mnemonic helpers ---

#[derive(Copy, Clone)]
pub(crate) enum BinOp {
    Add,
    Adc,
    Adox,
    Sub,
    Sbb,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
    Rcl,
    Rcr,
}

/// The atomic RMW opcode a lock-prefixed ALU op maps to, if any. `adc`/`sbb`
/// (carry-dependent) and the shifts/rotates have no single-op atomic form and
/// fall back to the (non-atomic) load/op/store path.
pub(crate) fn rmw_of_binop(op: BinOp) -> Option<RmwOp> {
    match op {
        BinOp::Add => Some(RmwOp::Add),
        BinOp::Sub => Some(RmwOp::Sub),
        BinOp::And => Some(RmwOp::And),
        BinOp::Or => Some(RmwOp::Or),
        BinOp::Xor => Some(RmwOp::Xor),
        _ => None,
    }
}

pub(crate) fn mk_binop(op: BinOp, dst: u32, a: Val, b: Val, size: u8, set_flags: FlagMask) -> IrOp {
    // Every `BinOp` variant maps to the identically-named `IrOp` variant with the
    // same `{dst, a, b, size, set_flags}` payload — list the names once, stamp the arms.
    macro_rules! dispatch {
        ($($v:ident),+ $(,)?) => {
            match op {
                $(BinOp::$v => IrOp::$v { dst, a, b, size, set_flags },)+
            }
        };
    }
    dispatch!(Add, Adc, Adox, Sub, Sbb, And, Or, Xor, Shl, Shr, Sar, Rol, Ror, Rcl, Rcr)
}

/// Define a vector/opmask register-index extractor: `Some(index)` when operand
/// `op_idx` is a register of the given class, else `None`. Indices are relative to
/// the class base (XMM0/YMM0/ZMM0/K0), so EVEX high regs (16–31) come through.
macro_rules! reg_extractor {
    ($(#[$m:meta])* $name:ident, $pred:ident, $base:ident) => {
        $(#[$m])*
        pub(crate) fn $name(insn: &Instruction, op_idx: u32) -> Option<u8> {
            if insn.op_kind(op_idx) != OpKind::Register {
                return None;
            }
            let r = insn.op_register(op_idx);
            r.$pred().then(|| (r as u32 - Register::$base as u32) as u8)
        }
    };
}

reg_extractor!(
    /// XMM register index (0–31) for an operand, or `None` if it isn't an XMM reg.
    reg_xmm, is_xmm, XMM0
);
reg_extractor!(
    /// YMM register index (0–31) for an operand (AVX-256 path).
    reg_ymm, is_ymm, YMM0
);
reg_extractor!(
    /// ZMM register index (0–31) for an operand (AVX-512 path).
    reg_zmm, is_zmm, ZMM0
);
reg_extractor!(
    /// Opmask register index (k0–k7) for an operand.
    reg_kmask, is_k, K0
);
reg_extractor!(
    /// MMX register index (mm0–mm7) for an operand. MMX aliases the low 64
    /// bits of the *physical* x87 register `fpr[i]`.
    reg_mmx, is_mm, MM0
);

/// A vector operand's `(register index, byte width)` — XMM=16, YMM=32, ZMM=64.
pub(crate) fn vec_operand(insn: &Instruction, op_idx: u32) -> Option<(u8, u16)> {
    if let Some(z) = reg_zmm(insn, op_idx) {
        Some((z, 64))
    } else if let Some(y) = reg_ymm(insn, op_idx) {
        Some((y, 32))
    } else {
        reg_xmm(insn, op_idx).map(|x| (x, 16))
    }
}

/// Vector register index for an XMM *or* YMM operand (they share the 0–15 file).
pub(crate) fn reg_vec(insn: &Instruction, op_idx: u32) -> Option<u8> {
    reg_xmm(insn, op_idx).or_else(|| reg_ymm(insn, op_idx))
}

/// Register index of a vector operand (XMM/YMM/ZMM, 0–31), dropping the width — the
/// register-vs-memory `$ext` for [`vec_src_dispatch!`] on EVEX ops.
pub(crate) fn vec_operand_reg(insn: &Instruction, op_idx: u32) -> Option<u8> {
    vec_operand(insn, op_idx).map(|(r, _)| r)
}

/// True if an EVEX instruction carries a write-mask (k1–k7) or zeroing.
/// These forms pass through shared EVEX lowering before mnemonic dispatch.
pub(crate) fn evex_is_masked(insn: &Instruction) -> bool {
    insn.op_mask() != Register::None || insn.zeroing_masking()
}

/// The EVEX write-mask register index (k1–k7), or `None` for unmasked (k0/none).
pub(crate) fn evex_writemask(insn: &Instruction) -> Option<u8> {
    let r = insn.op_mask();
    if r == Register::None || r == Register::K0 {
        None
    } else {
        Some((r as u32 - Register::K0 as u32) as u8)
    }
}

/// Mask covering the low `size` bytes.
pub(crate) fn size_mask(size: u8) -> u64 {
    if size >= 8 {
        u64::MAX
    } else {
        (1u64 << (size * 8)) - 1
    }
}

// --- operand lowering (§7.1) ---

/// Reduce a SOURCE operand to a `Val` (reads reg / immediate / loads memory).
pub(crate) fn lower_read(
    insn: &Instruction,
    op_idx: u32,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Result<Val, LiftError> {
    match insn.op_kind(op_idx) {
        OpKind::Register => {
            let r = insn.op_register(op_idx);
            if let Some(parent) = high_byte_parent(r) {
                // Read AH/BH/CH/DH = (parent >> 8) & 0xff.
                let p = read_reg(parent, ops, tg);
                let sh = alu_none(ops, tg, |dst| IrOp::Shr {
                    dst,
                    a: p,
                    b: Val::Imm(8),
                    size: 8,
                    set_flags: FlagMask::NONE,
                });
                return Ok(alu_none(ops, tg, |dst| IrOp::And {
                    dst,
                    a: sh,
                    b: Val::Imm(0xff),
                    size: 8,
                    set_flags: FlagMask::NONE,
                }));
            }
            let reg = iced_to_reg(r).or_unsupported(insn)?;
            Ok(read_reg(reg, ops, tg))
        }
        OpKind::Memory => {
            let addr = effective_address(insn, ops, tg)?;
            let size = scalar_mem_size(insn, op_idx)?;
            let t = tg.fresh();
            ops.push(IrOp::Load {
                fault: Default::default(),
                dst: t,
                addr,
                size,
            });
            Ok(Val::Temp(t))
        }
        kind if is_immediate(kind) => Ok(ops
            .live_field(LiveFieldKind::Immediate, tg)
            .unwrap_or(Val::Imm(insn.immediate(op_idx)))),
        _ => Err(unsupported_insn(insn)),
    }
}

/// The byte width of a *scalar* memory operand, rejecting widths the generic
/// integer path can't represent (far-pointer `fword`=6, `tbyte`=10, `xmmword`=16 —
/// handled by dedicated x87/SSE arms, not here, or genuinely unsupported). Keeps a
/// malformed guest instruction from lifting to a `Load`/`Store` the JIT can't type
/// (`int_ty`) — it becomes a clean `Exit::UnknownInstruction` instead of a panic.
pub(crate) fn scalar_mem_size(insn: &Instruction, op_idx: u32) -> Result<u8, LiftError> {
    let size = operand_size(insn, op_idx);
    if matches!(size, 1 | 2 | 4 | 8) {
        Ok(size)
    } else {
        Err(unsupported_insn(insn))
    }
}

/// Reduce a DESTINATION operand to a write handle (reg or memory address).
pub(crate) fn lower_write_target(
    insn: &Instruction,
    op_idx: u32,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Result<WriteTarget, LiftError> {
    match insn.op_kind(op_idx) {
        OpKind::Register => {
            let r = insn.op_register(op_idx);
            if let Some(parent) = high_byte_parent(r) {
                return Ok(WriteTarget::HighByte { parent });
            }
            let reg = iced_to_reg(r).or_unsupported(insn)?;
            Ok(WriteTarget::Reg {
                reg,
                size: operand_size(insn, op_idx),
            })
        }
        OpKind::Memory => {
            let addr = effective_address(insn, ops, tg)?;
            Ok(WriteTarget::Mem {
                addr,
                size: scalar_mem_size(insn, op_idx)?,
            })
        }
        _ => Err(unsupported_insn(insn)),
    }
}

/// The GPR whose bits 8–15 a high-byte register names, or `None`.
pub(crate) fn high_byte_parent(reg: Register) -> Option<Reg> {
    match reg {
        Register::AH => Some(Reg::Rax),
        Register::BH => Some(Reg::Rbx),
        Register::CH => Some(Reg::Rcx),
        Register::DH => Some(Reg::Rdx),
        _ => None,
    }
}

/// Emit `base + index*scale + disp`, returning a `Val` holding the address.
/// The ONE place an address is computed (§17.5). Uses iced's folded RIP-relative
/// value (next-insn base) and adds FS/GS base when a segment prefix is present.
pub(crate) fn effective_address(
    insn: &Instruction,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Result<Val, LiftError> {
    Ok(effective_address_parts(insn, ops, tg)?.0)
}

/// §17.5 VSIB address parts: apply address-size wrapping after the vector index,
/// then add the segment base (SDM Vol 2C §5.2, VPGATHERDD/VPGATHERQD).
fn effective_address_vsib(
    insn: &Instruction,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Result<(Val, Val, bool), LiftError> {
    let addr32 = insn.code_size() == CodeSize::Code32
        || insn.memory_base().size() == 4
        || (insn.memory_base() == Register::None && insn.memory_displ_size() == 4);
    let mut scalar = *insn;
    scalar.set_memory_index(Register::None);
    let base = effective_address_no_segment(&scalar, ops, tg)?;
    let segment = with_segment(insn, Val::Imm(0), ops, tg);
    Ok((base, segment, addr32))
}

/// Keep the architectural offset alongside the linear address for x87 FDP.
fn effective_address_parts(
    insn: &Instruction,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Result<(Val, Val), LiftError> {
    let offset = effective_address_no_segment(insn, ops, tg)?;
    let addr = with_segment(insn, offset, ops, tg);
    if let Some(bytes) = memory_alignment(insn) {
        ops.push(IrOp::CheckAlign { addr, bytes });
    }
    Ok((addr, offset))
}

fn fill_ir_bytes(insn: &Instruction, code: &[u8], start: u64, ops: &mut [IrOp]) {
    for op in ops {
        if let IrOp::X87 {
            instruction, kind, ..
        } = op
        {
            use crate::x87::{FpuKind::*, X87_MEMORY, X87_RECORD};
            if matches!(
                *kind,
                Fldcw
                    | Fnstcw
                    | Fnstsw
                    | FnstswMem
                    | Fnstenv
                    | Fldenv
                    | Fninit
                    | Fnclex
                    | Fwait
                    | Fnsave
                    | Frstor
            ) {
                continue;
            }
            // SDM Vol 1 §8.1.9, Fig. 8-8: prefixes are excluded from FOP.
            let offset = insn.ip().wrapping_sub(start) as usize;
            let bytes = &code[offset..offset + insn.len()];
            if let Some(i) = bytes.iter().position(|b| (0xd8..=0xdf).contains(b)) {
                *instruction = X87_RECORD
                    | if crate::x87::mem_operand_bytes(*kind) != 0 {
                        X87_MEMORY
                    } else {
                        0
                    }
                    | (u32::from(bytes[i] & 7) << 8)
                    | u32::from(bytes[i + 1])
                    | ((match insn.memory_segment() {
                        Register::CS => std::mem::offset_of!(crate::state::CpuState, cs),
                        Register::ES => std::mem::offset_of!(crate::state::CpuState, es),
                        Register::SS => std::mem::offset_of!(crate::state::CpuState, ss),
                        Register::FS => std::mem::offset_of!(crate::state::CpuState, fs),
                        Register::GS => std::mem::offset_of!(crate::state::CpuState, gs),
                        _ => std::mem::offset_of!(crate::state::CpuState, ds),
                    } as u32)
                        << 16);
            }
        }
        if let IrOp::Unsupported { bytes, len } = op {
            let offset = insn.ip().wrapping_sub(start) as usize;
            bytes[..*len as usize].copy_from_slice(&code[offset..offset + *len as usize]);
        }
    }
}

fn mark_memory_accesses(insn: &Instruction, mode: CpuMode, ops: &mut [IrOp]) {
    // SDM Vol 1 §3.3.7.1: CS/DS/ES/SS overrides are ignored, including
    // ss:[rbx]. Only FS/GS replace RSP/RBP's default SS in Long64.
    let stack = !matches!(insn.segment_prefix(), Register::FS | Register::GS)
        && matches!(
            insn.memory_base(),
            Register::RSP | Register::RBP | Register::ESP | Register::EBP
        );
    let long64 = mode == CpuMode::Long64;
    for op in ops {
        let (width, ss) = match op {
            IrOp::Store { size, .. }
                if matches!(
                    insn.mnemonic(),
                    Mnemonic::Push | Mnemonic::Pushf | Mnemonic::Pushfd | Mnemonic::Pushfq
                ) =>
            {
                (u16::from(*size), true)
            }
            IrOp::Load { size, .. }
                if matches!(
                    insn.mnemonic(),
                    Mnemonic::Pop
                        | Mnemonic::Leave
                        | Mnemonic::Popf
                        | Mnemonic::Popfd
                        | Mnemonic::Popfq
                        | Mnemonic::Iret
                        | Mnemonic::Iretd
                        | Mnemonic::Iretq
                ) =>
            {
                (u16::from(*size), true)
            }
            IrOp::Store { size, .. } if insn.mnemonic() == Mnemonic::Call => {
                (u16::from(*size), true)
            }
            IrOp::Load { size, .. } if insn.mnemonic() == Mnemonic::Ret => (u16::from(*size), true),
            IrOp::Call { slot, .. } | IrOp::Ret { slot, .. } => (u16::from(*slot), true),
            IrOp::PushFlags { size, .. } => (u16::from(*size), true),
            IrOp::RepString { elem, .. } => (u16::from(*elem), false),
            IrOp::FxState { .. } => (512, stack),
            IrOp::VGather { elem, .. } => (u16::from(*elem), stack),
            // The helper validates the dynamically selected component spans.
            IrOp::XState { .. } => (1, stack),
            _ => (insn.memory_size().size() as u16, stack),
        };
        op.set_memory_access(crate::ir::MemoryAccess::new(width, long64, ss));
    }
}

fn memory_alignment(insn: &Instruction) -> Option<u8> {
    use iced_x86::EncodingKind;
    use Mnemonic::*;
    let size = insn.memory_size().size();
    match insn.mnemonic() {
        // SDM Vol 3B §25.25.3 Table 25-4: these m128 forms have no XMM
        // operand, so the general legacy-XMM alignment predicate misses them.
        Cvtpd2pi | Cvttpd2pi => Some(16),
        // SDM Vol 2A, FXSAVE/FXRSTOR, Protected Mode Exceptions: 16 bytes.
        Fxsave | Fxsave64 | Fxrstor | Fxrstor64 => Some(16),
        // SDM Vol 1 §§14.9/15.7, Tables 14-22/15-6: every encoding.
        Movaps | Movapd | Movdqa | Movntps | Movntpd | Movntdq | Movntdqa | Vmovaps | Vmovapd
        | Vmovdqa | Vmovdqa32 | Vmovdqa64 | Vmovntps | Vmovntpd | Vmovntdq | Vmovntdqa => {
            Some(size as u8)
        }
        // SDM Vol 2A §2.5 (exception classes), Vol 1 §14.9: legacy m128
        // arithmetic requires alignment, except the explicitly unaligned forms
        // and SSE4.2 string compares (Vol 2B, PCMPxSTRx exceptions).
        Movups | Movupd | Movdqu | Lddqu | Pcmpestri | Pcmpestrm | Pcmpestri64 | Pcmpestrm64
        | Pcmpistri | Pcmpistrm => None,
        _ if insn.encoding() == EncodingKind::Legacy
            && size == 16
            && (0..insn.op_count())
                .any(|i| insn.op_kind(i) == OpKind::Register && insn.op_register(i).is_xmm()) =>
        {
            Some(16)
        }
        _ => None,
    }
}

/// The address arithmetic without the segment base — for `lea`, which computes the
/// offset and *ignores* the segment (`lea rax, fs:[rbx]` is `rax = rbx`, not
/// `rbx + fs_base`). Every memory *access* goes through [`effective_address`], which
/// wraps this with [`with_segment`].
pub(crate) fn effective_address_no_segment(
    insn: &Instruction,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Result<Val, LiftError> {
    let base = insn.memory_base();
    let index = insn.memory_index();
    let scale = insn.memory_index_scale();
    let disp = insn.memory_displacement64();

    // RIP-relative addressing exists only in 64-bit mode (§17.5). iced already folded
    // RIP+disp into an absolute address. Under a 32-bit address-size override (67h)
    // *in long mode* iced reports `EIP` (not `RIP`) and folds the same way; truncate
    // the folded value to 32 bits, matching the register-form wrap below. A 32-bit
    // (`Compat32`) decode NEVER yields an IP-relative operand — its ModRM disp32 form
    // is absolute (`base == None`) — so an EIP/RIP base under a 32-bit decode is a
    // decoder invariant break, not a real address: fail loudly rather than compute
    // garbage.
    if base == Register::RIP {
        debug_assert_ne!(
            insn.code_size(),
            CodeSize::Code32,
            "RIP-relative operand under a 32-bit (Compat32) decode",
        );
        return Ok(Val::Imm(disp));
    }
    if base == Register::EIP {
        debug_assert_ne!(
            insn.code_size(),
            CodeSize::Code32,
            "EIP-relative operand under a 32-bit (Compat32) decode",
        );
        return Ok(Val::Imm(disp & 0xFFFF_FFFF));
    }

    let mut acc: Option<Val> = None;

    if base != Register::None {
        let reg = iced_to_reg(base).or_unsupported(insn)?;
        acc = Some(read_reg(reg, ops, tg));
    }

    if index != Register::None {
        let reg = iced_to_reg(index).or_unsupported(insn)?;
        let idx = read_reg(reg, ops, tg);
        let scaled = if scale <= 1 {
            idx
        } else {
            // scale ∈ {2,4,8} → shift by {1,2,3}. No flags.
            let shift = scale.trailing_zeros() as u64;
            let t = tg.fresh();
            ops.push(IrOp::Shl {
                dst: t,
                a: idx,
                b: Val::Imm(shift),
                size: 8,
                set_flags: FlagMask::NONE,
            });
            Val::Temp(t)
        };
        acc = Some(match acc {
            None => scaled,
            Some(a) => add_addr(a, scaled, ops, tg),
        });
    }

    // A live displacement keeps its addition whatever value it holds now.
    // Only a displacement field is ever requested live.
    let live = ops.live_field(LiveFieldKind::Displacement, tg);
    let addr = match (acc, live) {
        (None, Some(disp)) => disp,
        (Some(a), Some(disp)) => add_addr(a, disp, ops, tg),
        (None, None) => Val::Imm(disp),
        (Some(a), None) if disp == 0 => a,
        (Some(a), None) => add_addr(a, Val::Imm(disp), ops, tg),
    };

    // Address-size truncation (§17.5). The effective address wraps modulo the
    // addressing width, which iced encodes in the base/index register *size*:
    //   - 4-byte regs (EBX, not RBX) → 32-bit addressing, wrap mod 2^32. This is both
    //     `Compat32`'s default and long mode's 0x67 override.
    //   - 2-byte regs (BX/BP/SI/DI) → 16-bit addressing (0x67 in `Compat32`; classic
    //     ModRM forms with no SIB), wrap mod 2^16.
    //   - 8-byte regs (or a pure absolute disp) → 64-bit, no wrap.
    // A pure `[disp]` absolute (base == index == None) needs no mask: iced hands a
    // displacement already sized to the decode width (≤32 bits for disp32, ≤16 for the
    // 67h disp16 form).
    let addr_mask = if base.size() == 2 || index.size() == 2 {
        Some(0xFFFFu64)
    } else if base.size() == 4 || index.size() == 4 {
        Some(0xFFFF_FFFFu64)
    } else {
        None
    };
    if let Some(mask) = addr_mask {
        return Ok(match addr {
            Val::Imm(v) => Val::Imm(v & mask),
            a => {
                let t = tg.fresh();
                ops.push(IrOp::And {
                    dst: t,
                    a,
                    b: Val::Imm(mask),
                    size: 8,
                    set_flags: FlagMask::NONE,
                });
                Val::Temp(t)
            }
        });
    }

    Ok(addr)
}

/// Add the segment base to an effective offset (§7.1, §17.6).
///
/// * Long64 / Compat32 (flat segments): only FS/GS carry a non-zero base (TLS); CS/
///   DS/ES/SS are 0. So add a base only for an FS/GS prefix, exactly as before.
/// * Real16: every access is `segment_base + (offset & 0xFFFF)` and the base is
///   `selector << 4` (no descriptor tables). iced's `memory_segment()` returns the
///   *effective* segment register — DS by default, SS for BP/SP-based operands, plus
///   any override prefix — so the implicit-segment rules are not hand-rolled here. The
///   16-bit offset wrap was already applied by the address-size mask in
///   [`effective_address_no_segment`] (2-byte base/index registers).
///
/// Machine lowering supplies its context through LiftBuffer: Direct emits a
/// selector-derived address and constant limit check; Checked retains the cache
/// access (decision-23 §5). The Application Real16 lowering below stays frozen.
pub(crate) fn with_segment(
    insn: &Instruction,
    addr: Val,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
) -> Val {
    if let Some(context) = ops.legacy_context() {
        if context.segment_class == crate::SegmentClass::Direct {
            return legacy::direct_address(
                ops,
                tg,
                legacy::segment(insn.memory_segment()).expect("memory segment"),
                addr,
                insn.memory_size().size() as u8,
                context,
                insn.ip(),
            );
        }
        // Legacy real mode, including big real, checks the runtime cached limit
        // in legacy::access. The fixed Application Real16 check below is separate.
        let dst = tg.fresh();
        ops.push(IrOp::Legacy(crate::legacy::LegacyOp::Address {
            dst,
            segment: legacy::segment(insn.memory_segment()).expect("memory segment"),
            offset: addr,
            bytes: insn.memory_size().size() as u8,
            access: crate::AccessKind::Read,
        }));
        return Val::Temp(dst);
    }
    if insn.code_size() == CodeSize::Code16 {
        // Application Real16: fold in `effective_segment_base = memory_segment() << 4`.
        let seg = match iced_segment_reg(insn.memory_segment()) {
            Some(r) => r,
            // A memory operand with no resolvable segment is a decoder invariant break
            // (iced always names one); leave the raw offset rather than compute garbage.
            None => return addr,
        };
        // 80286 segment-limit fault (§17.6): an effective-address access whose (16-bit-
        // wrapped) offset + width runs past the 0xFFFF segment limit raises `#GP` (13),
        // where the 8086 silently wrapped. Emitted here — the single site where a real-mode
        // access folds in its segment base — so every scalar r/m operand is covered from
        // one place, before the `Load`/`Store` that follows. The width is iced's memory-
        // operand size; an unknown/zero width (nothing to bound) is skipped.
        //
        // Compatibility policy: retain #GP for ordinary SS-relative data operands
        // (including x87). This deliberately diverges from 80386 PRM §14.7 item 7,
        // p. 14-6, and SDM Vol 2A §3.3 FLD, Real-Address Mode Exceptions: both
        // prescribe #SS when SS addresses an operand crossing the segment limit.
        // SS:SP stack operations use their separate path.
        let size = insn.memory_size().size();
        if (1..=4).contains(&size) {
            ops.push(IrOp::SegLimitCheck {
                alias_low16: true,
                offset: addr,
                size: size as u8,
                vector: 13,
                fault_ip: mask_pc(insn.ip(), CpuMode::Real16),
            });
        }
        let sel = read_reg(seg, ops, tg);
        let base = alu_none(ops, tg, |dst| IrOp::Shl {
            dst,
            a: sel,
            b: Val::Imm(4),
            size: 8,
            set_flags: FlagMask::NONE,
        });
        return add_addr(addr, base, ops, tg);
    }
    let seg = match insn.segment_prefix() {
        Register::FS => Reg::FsBase,
        Register::GS => Reg::GsBase,
        _ => return addr,
    };
    let base = read_reg(seg, ops, tg);
    add_addr(addr, base, ops, tg)
}

/// Map an iced segment `Register` to our real-mode selector `Reg` (§17.6). `None` for
/// anything that isn't a segment register.
pub(crate) fn iced_segment_reg(reg: Register) -> Option<Reg> {
    Some(match reg {
        Register::CS => Reg::Cs,
        Register::DS => Reg::Ds,
        Register::ES => Reg::Es,
        Register::SS => Reg::Ss,
        // FS/GS in real mode still use a `sel << 4` base; reuse the selector regs.
        // (This sub-seam's corpus exercises CS/DS/ES/SS; FS/GS real-mode bases are
        // wired for completeness but not separately covered.)
        Register::FS | Register::GS => return None,
        _ => return None,
    })
}

/// Flat stack addressing for the Application Long64/Compat32 lowering.
/// Real16 and Machine stacks use `legacy::stack_address`.
pub(crate) fn stack_addr(
    offset: Val,
    _ops: &mut impl LiftBuffer,
    _tg: &mut TempGen,
    mode: CpuMode,
) -> Val {
    debug_assert!(!mode.wraps_16());
    offset
}

/// Emit a non-flag-setting address addition for the execution context.
pub(crate) fn add_addr(a: Val, b: Val, ops: &mut impl LiftBuffer, tg: &mut TempGen) -> Val {
    // SDM Vol 3A §3.4: legacy linear addresses are 32 bits, including
    // subsequent parts of a segmented memory operand.
    // Direct offsets are truncated before segmentation and the whole operand
    // fits the ordinary 64-KiB segment, so its linear sum cannot overflow 32 bits.
    let size = if ops
        .legacy_context()
        .is_some_and(|context| context.segment_class != crate::SegmentClass::Direct)
    {
        4
    } else {
        8
    };
    let t = tg.fresh();
    ops.push(IrOp::Add {
        dst: t,
        a,
        b,
        size,
        set_flags: FlagMask::NONE,
    });
    Val::Temp(t)
}

/// Emit a `ReadReg` and return the temp holding the value.
pub(crate) fn read_reg(reg: Reg, ops: &mut impl LiftBuffer, tg: &mut TempGen) -> Val {
    let t = tg.fresh();
    ops.push(IrOp::ReadReg { dst: t, reg });
    Val::Temp(t)
}

pub(crate) fn emit_write(
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
    target: WriteTarget,
    value: Val,
) {
    match target {
        WriteTarget::Reg { reg, size } => ops.push(IrOp::WriteReg {
            reg,
            src: value,
            size,
        }),
        WriteTarget::Mem { addr, size } => ops.push(IrOp::Store {
            fault: Default::default(),
            addr,
            src: value,
            size,
            order: MemOrder::None,
        }),
        // AH/BH/CH/DH: parent = (parent & ~0xff00) | ((value & 0xff) << 8).
        WriteTarget::HighByte { parent } => {
            let cur = read_reg(parent, ops, tg);
            let clear = alu_none(ops, tg, |dst| IrOp::And {
                dst,
                a: cur,
                b: Val::Imm(!0xff00u64),
                size: 8,
                set_flags: FlagMask::NONE,
            });
            let byte = alu_none(ops, tg, |dst| IrOp::And {
                dst,
                a: value,
                b: Val::Imm(0xff),
                size: 8,
                set_flags: FlagMask::NONE,
            });
            let shifted = alu_none(ops, tg, |dst| IrOp::Shl {
                dst,
                a: byte,
                b: Val::Imm(8),
                size: 8,
                set_flags: FlagMask::NONE,
            });
            let merged = alu_none(ops, tg, |dst| IrOp::Or {
                dst,
                a: clear,
                b: shifted,
                size: 8,
                set_flags: FlagMask::NONE,
            });
            ops.push(IrOp::WriteReg {
                reg: parent,
                src: merged,
                size: 8,
            });
        }
    }
}

/// Emit a flag-free op producing a fresh temp, returning it as a `Val`.
pub(crate) fn alu_none(
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
    mk: impl FnOnce(u32) -> IrOp,
) -> Val {
    let t = tg.fresh();
    ops.push(mk(t));
    Val::Temp(t)
}

/// Target `Val` for a jmp/call: an immediate for a near (rel) branch, otherwise the
/// value of the indirect register/memory operand.
pub(crate) fn branch_target(
    insn: &Instruction,
    ops: &mut impl LiftBuffer,
    tg: &mut TempGen,
    mode: CpuMode,
) -> Result<Val, LiftError> {
    match insn.op_kind(0) {
        // Direct near branch: iced resolves the target already truncated to the
        // decode bitness, so a 32-bit decode yields a target < 2^32 (mask is a no-op
        // but pins the invariant); no runtime op needed.
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
            Ok(Val::Imm(mask_pc(insn.near_branch_target(), mode)))
        }
        // Indirect near branch: the loaded target must be truncated to the effective
        // operand width. A 66h `jmp r/m16` (`Jmp_rm16`, Compat32/16-bit only — long
        // mode forces 64-bit and ignores 66h) takes only the low 16 bits of the
        // operand as the new (E)IP; the wider forms wrap mod 2^32 in Compat32.
        _ => {
            let target = lower_read(insn, 0, ops, tg)?;
            let width_mask = match operand_size(insn, 0) {
                2 => Some(0xFFFFu64),
                _ if mode.wraps_32() => Some(0xFFFF_FFFF),
                _ => None,
            };
            if let Some(m) = width_mask {
                let masked = tg.fresh();
                ops.push(IrOp::And {
                    dst: masked,
                    a: target,
                    b: Val::Imm(m),
                    size: 8,
                    set_flags: FlagMask::NONE,
                });
                Ok(Val::Temp(masked))
            } else {
                Ok(target)
            }
        }
    }
}

// --- small helpers ---

/// Map an iced register (any width GPR) to our `Reg`. `None` for high-byte
/// registers (AH/BH/CH/DH, which write bits 8–15 and can't be expressed by the
/// 64-bit `Reg` enum) and non-GPRs — the caller turns `None` into `Unsupported`
/// rather than mis-lowering to the low byte.
pub(crate) fn iced_to_reg(reg: Register) -> Option<Reg> {
    if matches!(
        reg,
        Register::AH | Register::BH | Register::CH | Register::DH
    ) {
        return None;
    }
    iced_gpr_index(reg).map(Reg::from_gpr_index)
}

pub(crate) fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate8_2nd
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}

/// Size in bytes of one operand (register width or memory-access width).
pub(crate) fn operand_size(insn: &Instruction, op_idx: u32) -> u8 {
    match insn.op_kind(op_idx) {
        OpKind::Register => insn.op_register(op_idx).size() as u8,
        OpKind::Memory => insn.memory_size().size() as u8,
        _ => 0,
    }
}

/// Width of a binary operation = size of operand 0 (the destination), falling back
/// to operand 1 for the rare all-immediate/implicit form.
pub(crate) fn operation_size(insn: &Instruction) -> u8 {
    let s = operand_size(insn, 0);
    if s != 0 {
        s
    } else {
        operand_size(insn, 1)
    }
}

/// push/pop transfer size. iced already reflects the effective operand size in the
/// operand width: long-mode default 8 (66h → 2), Compat32 default 4 (66h → 2). The
/// zero fallback covers immediate/implicit forms with no operand width: a 66h
/// `push imm` (`Push_imm16`/`Pushw_imm8`) transfers 2 bytes; everything else uses the
/// mode default.
pub(crate) fn push_pop_size(insn: &Instruction, mode: CpuMode) -> u8 {
    let s = operand_size(insn, 0);
    if s != 0 {
        return s;
    }
    // `push imm` carries no operand width; the 16-bit (66h) forms push 2 bytes.
    if matches!(insn.code(), Code::Push_imm16 | Code::Pushw_imm8) {
        return 2;
    }
    stack_slot(mode)
}

/// Default stack-frame width for the mode: 8 in long mode, 4 in Compat32, 2 in Real16.
pub(crate) fn stack_slot(mode: CpuMode) -> u8 {
    match mode {
        CpuMode::Long64 => 8,
        CpuMode::Compat32 => 4,
        CpuMode::Real16 => 2,
    }
}

/// Width of a full-width RSP/ESP write: 8 in long mode (leaves RSP intact), 4 in
/// Compat32 (zero-extends → ESP wraps mod 2^32 via the central GPR write path).
pub(crate) fn sp_write_size(mode: CpuMode) -> u8 {
    stack_slot(mode)
}

/// Truncate a computed PC/return address to the mode's pointer width (Compat32: mod
/// 2^32; Real16: mod 2^16). Long mode passes through. Used for direct-branch targets
/// and return addresses, which are `Val::Imm` literals resolved at lift time.
///
/// In Real16 `rip` holds the 16-bit **IP** offset within CS (§17.6): iced already
/// wraps a near branch's `near_branch_target()` to 16 bits (it decodes under a 16-bit
/// IP), but `next_ip()` does not wrap, so masking here pins both to a valid IP.
pub(crate) fn mask_pc(addr: u64, mode: CpuMode) -> u64 {
    match mode {
        CpuMode::Compat32 => addr & 0xFFFF_FFFF,
        CpuMode::Real16 => addr & 0xFFFF,
        CpuMode::Long64 => addr,
    }
}

/// Emit a mask on a freshly-computed stack pointer temp so it is a valid pointer
/// before it is used as a store address (§16): mod 2^32 in Compat32.
/// Long mode passes through. Real16 stacks use the context-aware lowering.
pub(crate) fn emit_sp_wrap(ops: &mut impl LiftBuffer, sp: Temp, mode: CpuMode) {
    let mask = match mode {
        CpuMode::Compat32 => 0xFFFF_FFFFu64,
        CpuMode::Real16 => unreachable!("Real16 stacks use the context-aware lowering"),
        CpuMode::Long64 => return,
    };
    ops.push(IrOp::And {
        dst: sp,
        a: Val::Temp(sp),
        b: Val::Imm(mask),
        size: 8,
        set_flags: FlagMask::NONE,
    });
}

/// Stack-frame width pushed/popped by `call`/`ret`: the effective operand size (8 in
/// long mode, 4 in Compat32; a 66h override makes it 2). The rare 66h operand-size-16
/// near call/ret would truncate EIP mod 2^16 — §17.7: reject it loudly rather than
/// mis-execute.
pub(crate) fn call_ret_slot(insn: &Instruction, mode: CpuMode) -> Result<u8, LiftError> {
    // iced exposes the 66h operand-size override on near call/ret as the `w`
    // (16-bit) code forms; those wrap EIP mod 2^16, which we do not model.
    if matches!(
        insn.code(),
        Code::Call_rel16 | Code::Call_rm16 | Code::Retnw | Code::Retnw_imm16
    ) {
        return Err(unsupported_insn(insn));
    }
    Ok(stack_slot(mode))
}

// The Jcc / SETcc / CMOVcc families share one condition set in one order; each row below
// is a condition and its three mnemonics, so the `Cond` is named once for all three tables.
macro_rules! cond_tables {
    ($( $cond:ident : $jcc:ident, $setcc:ident, $cmovcc:ident ; )+) => {
        fn jcc_cond(m: Mnemonic) -> Option<Cond> {
            use Mnemonic::*;
            Some(match m { $($jcc => Cond::$cond,)+ _ => return None })
        }
        fn setcc_cond(m: Mnemonic) -> Option<Cond> {
            use Mnemonic::*;
            Some(match m { $($setcc => Cond::$cond,)+ _ => return None })
        }
        fn cmovcc_cond(m: Mnemonic) -> Option<Cond> {
            use Mnemonic::*;
            Some(match m { $($cmovcc => Cond::$cond,)+ _ => return None })
        }
    };
}
cond_tables! {
    Eq:         Je,  Sete,  Cmove;
    Ne:         Jne, Setne, Cmovne;
    Below:      Jb,  Setb,  Cmovb;
    AboveEq:    Jae, Setae, Cmovae;
    BelowEq:    Jbe, Setbe, Cmovbe;
    Above:      Ja,  Seta,  Cmova;
    Less:       Jl,  Setl,  Cmovl;
    GreaterEq:  Jge, Setge, Cmovge;
    LessEq:     Jle, Setle, Cmovle;
    Greater:    Jg,  Setg,  Cmovg;
    Sign:       Js,  Sets,  Cmovs;
    NoSign:     Jns, Setns, Cmovns;
    Overflow:   Jo,  Seto,  Cmovo;
    NoOverflow: Jno, Setno, Cmovno;
    Parity:     Jp,  Setp,  Cmovp;
    NoParity:   Jnp, Setnp, Cmovnp;
}

pub(crate) fn unsupported_insn(insn: &Instruction) -> LiftError {
    LiftError::Unsupported {
        addr: insn.ip(),
        bytes: [0; 15],
        len: insn.len() as u8,
    }
}

/// `Option`-returning operand accessor → this instruction is unsupported.
///
/// The lifter's accessors (`reg_xmm`, `vec_operand`, `reg_kmask`, …) return `None` for
/// an operand shape that is not handled, and every call site turns that into the same
/// `LiftError::Unsupported`. Written out, that is
/// `.or_unsupported(insn)?` — 220 times in the vector lifter alone,
/// where the interesting part of the line is the accessor, not the error.
pub(crate) trait OrUnsupported<T> {
    fn or_unsupported(self, insn: &Instruction) -> Result<T, LiftError>;
}

impl<T> OrUnsupported<T> for Option<T> {
    #[inline]
    fn or_unsupported(self, insn: &Instruction) -> Result<T, LiftError> {
        self.ok_or_else(|| unsupported_insn(insn))
    }
}

/// Fill in the real instruction bytes on an `Unsupported` error (the ~40 lift
/// helpers build it with a zeroed placeholder, since they don't hold the code
/// slice). Called once at the decode loop, which does — so `Exit::UnknownInstruction`
/// reports the actual opcode for compat triage instead of 15 zero bytes.
pub(crate) fn refill_unsupported_bytes(err: LiftError, code: &[u8], block_start: u64) -> LiftError {
    if let LiftError::Unsupported {
        addr,
        mut bytes,
        len,
    } = err
    {
        let off = (addr - block_start) as usize;
        if let Some(slice) = code.get(off..off + len as usize) {
            bytes[..len as usize].copy_from_slice(slice);
        }
        return LiftError::Unsupported { addr, bytes, len };
    }
    err
}
