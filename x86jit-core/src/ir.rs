//! Intermediate representation: three-address code over temporaries (§6).

#[cfg(any(debug_assertions, test))]
mod verify;
#[cfg(any(debug_assertions, test))]
pub use verify::UndefinedTemp;

/// A block-local temporary value. Defined before use within each block (§7.2).
pub type Temp = u32;

/// An IR operand: a prior temporary or a constant.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Val {
    Temp(Temp),
    Imm(u64),
}

/// Guest accesses use the Vm's `MemConsistency` policy (§8.2.3): at codegen
/// time for JIT inline accesses and helper calls, and at execution time for
/// interpreter accesses and helpers on aarch64.
/// Explicit synchronization is carried by `Fence`, `AtomicRmw` and `AtomicCas`.
#[derive(Copy, Clone, Debug)]
pub enum MemOrder {
    None,
}

/// Explicit guest memory ordering (§8.2.3).
/// SDM Vol 2B §4.3 MFENCE/SFENCE; Vol 2A §3.3 LFENCE.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FenceKind {
    Full,
    Load,
    Store,
}

/// jcc conditions. These map to flag combinations, distinguishing signed
/// (l/g) from unsigned (b/a) comparisons (§6.2).
#[derive(Copy, Clone, Debug)]
pub enum Cond {
    Eq,
    Ne, // ZF
    Below,
    BelowEq, // CF, CF|ZF  (unsigned)
    Above,
    AboveEq, // !CF&!ZF    (unsigned)
    Less,
    LessEq, // SF!=OF     (signed)
    Greater,
    GreaterEq, // SF==OF     (signed)
    Sign,
    NoSign, // SF
    Overflow,
    NoOverflow, // OF
    Parity,
    NoParity, // PF
}

/// Which flags an operation updates (§6.2). x86 is NOT all-or-nothing:
/// `inc`/`dec` keep CF; logic ops force CF=OF=0; shifts update flags only when
/// the count != 0 (runtime-conditional). A plain `bool` cannot express any of it.
/// Bit layout: CF=1, PF=2, AF=4, ZF=8, SF=16, OF=32.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct FlagMask(pub u8);

impl FlagMask {
    pub const NONE: FlagMask = FlagMask(0);
    pub const ALL: FlagMask = FlagMask(0b11_1111);
    pub const ALL_BUT_CF: FlagMask = FlagMask(0b11_1110); // inc/dec
                                                          // Shifts touch CF/PF/ZF/SF/OF (AF is left undefined) — and only when the
                                                          // masked count != 0 (a runtime condition the backends apply). (§16)
    pub const SHIFT: FlagMask = FlagMask(0b11_1011);
    // mul/imul touch only CF and OF (the rest are undefined).
    pub const CF_OF: FlagMask = FlagMask(0b10_0001);
    pub fn is_none(self) -> bool {
        self.0 == 0
    }
}

/// Lift-time data read only on a memory miss. Width covers the entire operand,
/// including pieces served by separate transfers. Long64 and SS fit in padding.
#[derive(Copy, Clone, Debug, Default)]
#[repr(transparent)]
pub struct MemoryAccess(u16);

impl MemoryAccess {
    pub fn new(bytes: u16, long64: bool, stack: bool) -> Self {
        Self((bytes << 2) | u16::from(long64) | (u16::from(stack) << 1))
    }
    pub fn bytes(self) -> u16 {
        self.0 >> 2
    }
    pub fn stack(self) -> bool {
        self.0 & 2 != 0
    }
    pub fn long64(self) -> bool {
        self.0 & 1 != 0
    }
    #[cold]
    pub fn unmapped_exit(
        self,
        rip: u64,
        base: u64,
        fault_addr: u64,
        access: crate::exit::AccessKind,
    ) -> crate::exit::Exit {
        crate::memory::unmapped_exit(
            rip,
            base,
            u64::from(self.bytes()),
            self.long64(),
            self.stack(),
            fault_addr,
            access,
        )
    }
}

/// IR operations. Extended as the lift grows (§6.2). Any control-flow op ends
/// the block.
#[derive(Clone, Debug)]
pub enum IrOp {
    // --- instruction boundary marker (emitted by the lift at the start of each
    // guest instruction) ---
    // Carries the guest address so a backend can set cpu.rip = this address when a
    // load/store TRAPS (Unmapped/MMIO) or an exception fires (§8, §16). Without it
    // the RIP-on-trap / retry convention has no address to point at — guest_len only
    // gives the block END (correct for syscall, wrong for a mid-block fault).
    // Interpreter: keep it in a `cur_addr` local. JIT: bake it as a const for the
    // trapping accesses that follow. Also marks instruction boundaries for SMC.
    InsnStart {
        guest_addr: u64,
    },

    // --- data movement ---
    // NOTE: ReadReg(Reg::Rip) is FORBIDDEN — cpu.rip is stale mid-block; anything
    // that reads RIP is known statically at lift time and lowered to Imm (§6.2).
    ReadReg {
        dst: Temp,
        reg: crate::state::Reg,
    },
    // `size` (bytes: 1/2/4/8) drives the x86 sub-register write rule centrally: a
    // 4-byte write zeroes the upper 32 bits, 1/2-byte writes preserve them (§7.1,
    // §16). rip/fs/gs writes always use size 8. Applied by CpuState::write_gpr.
    WriteReg {
        reg: crate::state::Reg,
        src: Val,
        size: u8,
    },

    // --- arithmetic / logic (size in bytes: 1,2,4,8) ---
    Add {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Sub {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    // Adc/Sbb CONSUME CF as input (a + b + CF); needed for `adc`/`sbb` and every
    // 128-bit add chain glibc/compilers emit. Flags computed over the full sum.
    Adc {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    /// SDM Vol 2A §3.3 ADOX: unsigned add with OF as carry-in/out.
    /// `set_flags` contains only OF (or NONE after dead-flag elision).
    Adox {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Sbb {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    And {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Or {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Xor {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Shl {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Shr {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    // Arithmetic (sign-propagating) shift right — also lowers `cqo`/`cdq`.
    Sar {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    // Double-precision shift (`SHLD`/`SHRD`): shift `a` by `count` (masked mod
    // width), filling the vacated bits from `b`. `left` picks SHLD (fill low from b's
    // high) vs SHRD (fill high from b's low). CF = last bit shifted out of `a`,
    // SF/ZF/PF from the result; OF defined only for count 1; a masked count of 0 is a
    // no-op leaving flags unchanged. (§16)
    DoubleShift {
        dst: Temp,
        a: Val,
        b: Val,
        count: Val,
        size: u8,
        left: bool,
        set_flags: FlagMask,
    },
    // Rotates. Only CF/OF are affected, and only when the masked count != 0
    // (CF_OF mask); OF is defined for count 1. (§16)
    Rol {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Ror {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    // Rotate-through-carry (rcl/rcr): rotate a (size*8 + 1)-bit value that includes CF.
    // Unlike Rol/Ror these CONSUME CF as input (like Adc/Sbb). Only CF/OF are affected,
    // count-conditional; OF defined for count 1. Go's div-by-constant strength reduction
    // emits `rcr r/m,1` to fold the multiply's carry back in. (§16)
    Rcl {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    Rcr {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        set_flags: FlagMask,
    },
    // Sign-extend `a`'s low `from` bytes to 64 bits (movsx/movsxd/cdqe).
    Sext {
        dst: Temp,
        a: Val,
        from: u8,
    },
    // Reverse the byte order of the low `size` bytes (bswap; size 4 or 8). No flags.
    Bswap {
        dst: Temp,
        a: Val,
        size: u8,
    },
    // Widening multiply: `lo`/`hi` get the low/high `size`-byte halves of the
    // `size`-width product. `signed` picks imul vs mul. CF=OF set iff the product
    // doesn't fit in the low half (SF/ZF/PF/AF undefined → CF_OF mask). (§16)
    Mul {
        lo: Temp,
        hi: Temp,
        a: Val,
        b: Val,
        size: u8,
        signed: bool,
        set_flags: FlagMask,
    },
    // Divide the `size`-width `hi:lo` dividend by `divisor`: `quot`/`rem` get the
    // quotient/remainder. Raises `#DE` (a guest exception, not a lift error) on a
    // zero divisor or a quotient that overflows the destination. Flags undefined.
    Div {
        quot: Temp,
        rem: Temp,
        hi: Val,
        lo: Val,
        divisor: Val,
        size: u8,
        signed: bool,
    },

    // --- flags as DATA (setcc, cmovcc, adc/sbb lowering, rcl/rcr) ---
    // Materialize a condition as 0/1 (§6.2). CF alone = GetCond(Below).
    GetCond {
        dst: Temp,
        cond: Cond,
    },

    // --- memory ---
    Fence {
        kind: FenceKind,
    },
    Load {
        fault: MemoryAccess,
        dst: Temp,
        addr: Val,
        size: u8,
    },
    Store {
        fault: MemoryAccess,
        addr: Val,
        src: Val,
        size: u8,
        order: MemOrder,
    },

    // bt/bts/btr/btc: CF <- bit `bit % (size*8)` of `a`; `result` is `a` with that
    // bit set/cleared/toggled (unchanged for plain `bt`). Only CF is written (the
    // other flags are left as x86 leaves them undefined).
    Bt {
        result: Temp,
        a: Val,
        bit: Val,
        size: u8,
        op: BtOp,
    },

    // cpuid: leaf in EAX, subleaf in ECX -> EAX/EBX/ECX/EDX. Handled by a shared
    // routine so both backends answer identically (§14).
    Cpuid,

    // Runtime sample from the per-vCPU source; deterministic without a source (§14).
    ReadTsc {
        aux: bool,
    },

    // SDM Vol 2B RDRAND/RDSEED, Flags Affected: all six status flags written.
    // A helper barrier: set_flags stays ALL through dead-flag elision.
    Random {
        dst: Temp,
        kind: crate::state::RandomKind,
        size: u8,
        set_flags: FlagMask,
    },

    // xgetbv: EDX:EAX = extended control register selected by ECX. Guests read XCR0
    // (ECX=0). Runtime op: XCR0 comes from the per-vCPU override, else the
    // feature set.
    Xgetbv,

    // x87 FPU op (§14). `addr` is the effective address for memory forms (ignored
    // otherwise); `sti` selects ST(i) for register forms. Executed by the shared
    // `exec_x87` in both backends. May trap on a memory access.
    X87 {
        fault: MemoryAccess,
        kind: crate::x87::FpuKind,
        // Lift-time opcode/segment and update flags; see x87::X87_RECORD.
        instruction: u32,
        addr: Val,
        // Effective offset before segmentation (SDM Vol 1 §8.1.8).
        operand_offset: Val,
        // ST(i), or X87_ENV16/X87_ENV_REAL for environment operations.
        sti: u8,
    },

    // Architectural MXCSR storage (SDM Vol 1 §10.2.3). Memory accesses remain
    // ordinary Load/Store ops. SetMxcsr faults on reserved bits before committing.
    // RC | FTZ | DAZ govern SIMD arithmetic; mode writes end the block.
    GetMxcsr {
        dst: Temp,
    },
    SetMxcsr {
        src: Val,
    },

    // fxsave/fxrstor (§14): the 512-byte legacy FP/SSE image, including MXCSR.
    // Restoring MXCSR ends the block so its successor is specialised to the new mode.
    // Shared exec_fxstate may fault on memory or reserved MXCSR bits.
    FxState {
        fault: MemoryAccess,
        addr: Val,
        restore: bool,
        wide: bool,
    },

    // SDM Vol 1 §§13.7–13.10: selective extended-state image transfer.
    XState {
        fault: MemoryAccess,
        addr: Val,
        kind: crate::x87::xstate::XStateKind,
        wide: bool,
    },

    // popcnt: `dst` = set-bit count of `src`. ZF <- (src == 0); CF/OF/SF/AF/PF = 0.
    Popcnt {
        dst: Temp,
        src: Val,
        size: u8,
    },

    // crc32 (SSE4.2): accumulate the CRC-32C of `src`'s low `bytes` bytes into the
    // running CRC `crc` (the destination register). No flags. Shared routine.
    Crc32 {
        dst: Temp,
        crc: Val,
        src: Val,
        bytes: u8,
    },

    // bsf/bsr/tzcnt/lzcnt — one op, the variant is a `BitScanOp` (conventions.md:
    // family = enum). bsf/bsr set only ZF and keep `old` on a zero source; tzcnt/lzcnt
    // are defined on zero (= operand bit-width) and set ZF (result==0) + CF (src==0).
    BitScan {
        dst: Temp,
        src: Val,
        old: Val,
        size: u8,
        op: BitScanOp,
    },

    // BMI1/BMI2 single-dst bit op: `dst = op(a, b)` at `size` (4/8),
    // flags per `BmiOp`. The unary bls* ops ignore `b`.
    Bmi {
        dst: Temp,
        a: Val,
        b: Val,
        size: u8,
        op: BmiOp,
    },

    // --- atomics (§8.2.3, §11). Atomic in every consistency tier. ---
    // SDM Vol 3A §11.2.3.9 requires full locked-op ordering. This remains a
    // limitation on aarch64 LL/SC paths: Cranelift emits no trailing DMB for
    // non-LSE RMW/CAS, and XCHG uses LL/SC even with LSE. These ops do not
    // themselves promise that full ordering; explicit Fence is tier-independent.
    // Atomic read-modify-write: `[addr] = op([addr], src)`, `old` <- prior value.
    // Sets NO flags — the lift emits a separate ALU op on `old`/`src` (reusing the
    // materialized-flag machinery) so locked ALU ops flag exactly like their plain
    // forms. Backs `lock add`/`and`/`or`/`xor`/`sub`/`inc`/`dec`, `xadd`, `xchg`.
    AtomicRmw {
        fault: MemoryAccess,
        old: Temp,
        addr: Val,
        src: Val,
        size: u8,
        op: RmwOp,
    },
    // Atomic compare-exchange (`cmpxchg`): if `[addr] == expected` then
    // `[addr] = src`; `old` <- prior value either way. ZF/etc. come from a
    // separate `cmp expected, old` the lift emits.
    AtomicCas {
        fault: MemoryAccess,
        old: Temp,
        addr: Val,
        expected: Val,
        src: Val,
        size: u8,
    },

    /// Paired compare-exchange (CMPXCHG8B/16B): implicit accumulator/source
    /// register pairs and ZF only. `size` is 8 or 16 bytes.
    AtomicCasPair {
        fault: MemoryAccess,
        addr: Val,
        size: u8,
        /// Decoded instruction length for an unsupported MMIO exit.
        len: u8,
    },

    /// Physical MMn aliases R(n), independent of TOP (SDM Vol 3A §15.2).
    MmxRead {
        dst: Temp,
        reg: u8,
    },
    /// A write also sets exponent bits 79:64 (SDM Vol 3A §15.2 Table 15-2).
    MmxWrite {
        reg: u8,
        src: Val,
    },
    /// Commit after all fault-capable accesses (SDM Vol 1 §9.6.2).
    MmxState {
        empty: bool,
    },
    MmxConvert {
        dst: u8,
        lo: Val,
        hi: Val,
        kind: PackedCvtKind,
        to_mmx: bool,
    },
    MmxCompute {
        dst: Temp,
        a: Val,
        b: Val,
        op: MmxOp,
    },

    // --- SIMD (SSE, §3.1 M8). XMM registers by index (0..15), 128-bit values. ---
    // Load 16/8/4 bytes from memory into xmm `dst` (upper bytes zeroed for <16).
    VLoad {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        size: u8,
    },
    VStore {
        fault: MemoryAccess,
        addr: Val,
        src: u8,
        size: u8,
    },
    // xmm -> xmm move (movaps/movdqa/movdqu reg form).
    VMov {
        dst: u8,
        src: u8,
    },
    // ymm -> ymm register copy: both 128-bit lanes. Used to seat op1 into
    // the destination for in-place 256-bit memory-source forms (e.g. `vphaddw ymm`).
    VMov256 {
        dst: u8,
        src: u8,
    },
    // movd/movq: GPR/imm -> xmm low, upper zeroed (`size` 4 or 8).
    VFromGpr {
        dst: u8,
        src: Val,
        size: u8,
    },
    // movd/movq: xmm low `size` bytes -> GPR temp.
    VToGpr {
        dst: Temp,
        src: u8,
        size: u8,
    },
    /// Preserve a vector's 64-bit chunk in an SSA temporary during operand lowering.
    VReadChunk {
        dst: Temp,
        src: u8,
        chunk: u8,
    },
    /// Restore a preserved chunk without changing any other part of the vector.
    VWriteChunk {
        dst: u8,
        src: Val,
        chunk: u8,
    },
    // Bitwise vector logic: pxor/pand/por/pandn (and the *ps aliases).
    VLogic {
        dst: u8,
        a: u8,
        b: u8,
        op: VLogicOp,
    },
    // Packed integer arithmetic per `lane` bytes (1/2/4/8): padd*/psub*/pcmpeq*.
    VPackedBin {
        dst: u8,
        a: u8,
        b: u8,
        lane: u8,
        op: PackedBinOp,
    },
    // Memory-source forms: `dst = op(a, load128(addr))` (e.g. `paddd xmm,[mem]`).
    VPackedBinM {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 or scalar merge base; committed only after the load succeeds.
        a: u8,
        addr: Val,
        lane: u8,
        op: PackedBinOp,
    },
    VLogicM {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 or scalar merge base; committed only after the load succeeds.
        a: u8,
        addr: Val,
        op: VLogicOp,
    },
    // Packed shift of each `lane`-byte element by `imm`: left (`right`=false) or
    // right; a right shift is arithmetic (sign-propagating) when `arith` else
    // logical (psll*/psrl*/psra*).
    VPackedShift {
        dst: u8,
        a: u8,
        imm: u8,
        lane: u8,
        right: bool,
        arith: bool,
    },
    // Byte-shift each 128-bit lane by `shift` bytes, right if `right` else left
    // (psrldq/pslldq); vacated bytes are zero. `width` (16/32) selects xmm vs the AVX2
    // ymm form, where the shift is applied **per 128-bit lane independently** (not a full
    // 256-bit shift). `set_vec` zeroes above `width` (VEX upper-clear).
    VByteShift {
        dst: u8,
        a: u8,
        shift: u8,
        right: bool,
        width: u16,
    },
    // pshufd: permute the four 32-bit lanes of `a` per the imm8 selector, applied to each
    // 128-bit lane independently over `bytes` (16 = xmm, 32 = the AVX2 ymm form used by
    // `vpermilps`-imm and the ymm lane-dup moves).
    VShuffle32 {
        dst: u8,
        a: u8,
        imm: u8,
        bytes: u16,
    },
    /// `vpblendw` (VEX.128/256): per 16-bit word lane, take it from `b` when the
    /// corresponding `imm8` bit is set, else from `a`; bits above `bytes` cleared. For the
    /// ymm form the imm8's 8 bits apply to each 128-bit lane independently.
    /// Register src.
    VBlendW {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        bytes: u16,
    },
    /// Word blend with a by-value memory source; no destination staging.
    /// SDM Vol 2B, PBLENDW: m128/m256 for VEX.128/256.
    VBlendWM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
        bytes: u16,
    },
    /// `vpblendd` — per-dword immediate blend over `bytes` (16/32): dword `i` is taken
    /// from `b` when `imm8[i]` is set, else from `a`. VEX form clears bits
    /// above `bytes`.
    VBlendD {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        bytes: u16,
    },
    /// FMA3 fused multiply-add `vf[n]m{add,sub}{132,213,231}{ss,sd,ps,pd}`:
    /// per lane `dst = ±(x*y) ± z` with a SINGLE rounding. The 132/213/231 operand order
    /// is resolved at lift time into the `x`/`y`/`z` register roles; `neg_prod`/`neg_add`
    /// pick the `vfnm`/`vf*sub` sign. `scalar` = low-element only (upper of dst preserved,
    /// 255:128 cleared); else packed over `bytes`. Register src. Cold → shared `exec_fma`.
    /// `alt_sign` picks the alternating add/subtract family: 0 = plain FMA,
    /// 1 = `vfmaddsub` (even lanes subtract z, odd lanes add z), 2 = `vfmsubadd` (even add,
    /// odd subtract). When set it overrides `neg_add` per lane; packed-only, never scalar.
    VFma {
        dst: u8,
        x: u8,
        y: u8,
        z: u8,
        prec: FPrec,
        scalar: bool,
        neg_prod: bool,
        neg_add: bool,
        bytes: u16,
        alt_sign: u8,
        /// EVEX write-mask k-register (`None` = unmasked VEX/EVEX-k0); masks at `prec`
        /// element granularity.
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// As [`VFma`] but one source (`mem_role`: 0=x, 1=y, 2=z) is a memory operand `[addr]`
    /// — the FMA3 memory form always puts it in op2. A load fault traps.
    VFmaM {
        fault: MemoryAccess,
        dst: u8,
        x: u8,
        y: u8,
        z: u8,
        addr: Val,
        mem_role: u8,
        prec: FPrec,
        scalar: bool,
        neg_prod: bool,
        neg_add: bool,
        bytes: u16,
        alt_sign: u8,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// AES-NI round op `aes{enc,dec}{,last}` (SSE + VEX.128): `dst = f(a, b)`
    /// where `f` is picked by `op` — `a` is the state, `b` the round key. The SSE form
    /// is in-place (`a == dst`); the VEX 3-operand form passes op1 as `a` and reads both
    /// `a` and `b` before writing `dst`, so a VEX `b`/`dst` alias is safe (no pre-copy).
    /// VEX zeroes bits 255:128 via a following `VZeroUpper`. Cold → shared `aes.rs`.
    VAes {
        dst: u8,
        a: u8,
        b: u8,
        op: AesOp,
    },
    /// As [`VAes`] but the round key `b` is a memory operand `[addr]`. Load fault traps.
    VAesM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        op: AesOp,
    },
    /// `aesimc dst, src` (SSE + VEX.128): `dst = InvMixColumns(src)` — single
    /// source, no XOR. VEX zeroes 255:128 via a following `VZeroUpper`.
    VAesImc {
        dst: u8,
        src: u8,
    },
    /// As [`VAesImc`] with a memory source `[addr]`. Load fault traps.
    VAesImcM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
    },
    /// `aeskeygenassist dst, src, imm8` (SSE + VEX.128): SubWord/RotWord/RCON
    /// per Intel SDM (`imm8` = RCON). VEX zeroes 255:128 via a following `VZeroUpper`.
    VAesKeygen {
        dst: u8,
        src: u8,
        imm: u8,
    },
    /// As [`VAesKeygen`] with a memory source `[addr]`. Load fault traps.
    VAesKeygenM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        imm: u8,
    },
    /// SHA-NI op `sha{256,1}...` (SSE): `dst = f(dst, src[, xmm0/imm])`.
    /// Two-source register form. `a` = op1 (== dst), `b` = op2. `sha256rnds2` reads
    /// xmm0 implicitly (`ShaOp::Sha256Rnds2`); `sha1rnds4` folds `imm8[1:0]` into
    /// the op selection. Cold → shared `sha.rs` primitives.
    VSha {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        op: ShaOp,
    },
    /// As [`VSha`] but op2 is a memory operand `[addr]`. Load fault traps.
    VShaM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
        op: ShaOp,
    },
    /// GFNI op `gf2p8{mulb,affineqb,affineinvqb}` (SSE + VEX.128): `dst =
    /// f(a, b[, imm8])`. `a` = op1 (state / affine input), `b` = op2 (multiplier /
    /// affine matrix), `imm` = affine constant (0 for mulb). The SSE form is in-place
    /// (`a == dst`); the VEX 3-operand form passes op1 as `a` and reads both sources
    /// before writing `dst`, so a VEX `b`/`dst` alias is safe (no pre-copy). VEX zeroes
    /// bits 255:128 via a following `VZeroUpper`. Cold → shared `gfni.rs`.
    VGfni {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        op: GfniOp,
    },
    /// As [`VGfni`] but op2 is a memory operand `[addr]`. Load fault traps.
    VGfniM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
        op: GfniOp,
    },
    /// `movq2dq xmm, mm` (SSE2): copy MMX register `src_mm` (= low 64 bits of
    /// physical `fpr[src_mm]`) into the low 64 bits of `dst`, zeroing the upper 64.
    Movq2dq {
        dst: u8,
        src_mm: u8,
    },
    /// `movdq2q mm, xmm` (SSE2): copy the low 64 bits of `src_xmm` into MMX
    /// register `dst_mm` (= low 64 bits of physical `fpr[dst_mm]`; the x87 exponent field
    /// is set all-ones, as writing an MMX register does on hardware).
    Movdq2q {
        dst_mm: u8,
        src_xmm: u8,
    },
    /// `pclmulqdq dst, a, b, imm8` (PCLMULQDQ): carry-less GF(2)[x] product of
    /// two `imm8`-selected 64-bit halves → full 128-bit. `a` = op1, `b` = op2; `imm8[0]`
    /// selects `a`'s half, `imm8[4]` selects `b`'s half. The SSE form is in-place
    /// (`a == dst`); the VEX 3-operand form passes op1 as `a` and reads both sources
    /// before writing `dst`, so a VEX `b`/`dst` alias is safe (no pre-copy). VEX zeroes
    /// bits 255:128 via a following `VZeroUpper`. Cold → shared `pclmul.rs`.
    VPclmul {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
    },
    /// As [`VPclmul`] but op2 `b` is a memory operand `[addr]`. Load fault traps.
    VPclmulM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
    },
    /// SSSE3 `psign{b,w,d}` (SSE + VEX.128): per `lane`-byte element
    /// (1/2/4), `dst[i] = ctrl[i] < 0 ? -src[i] : (ctrl[i] == 0 ? 0 : src[i])`.
    /// `a` = src (op1/dst for SSE, op1 for VEX), `b` = ctrl (op2). Reads both sources
    /// before writing dst → a VEX `b`/`dst` alias is safe. VEX zeroes bits 255:128.
    /// Pure element-wise codegen (no helper).
    VPsign {
        dst: u8,
        a: u8,
        b: u8,
        lane: u8,
        /// 16 = xmm/VEX.128, 32 = VEX.256 (per-128-bit-lane).
        bytes: u16,
    },
    /// As [`VPsign`] but the control operand is a memory operand `[addr]`. Load fault traps.
    VPsignM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        lane: u8,
        /// 16 = xmm/VEX.128, 32 = VEX.256.
        bytes: u16,
    },
    /// Pack `pack{ss,us}{wb,dw}` (SSE/VEX/EVEX): saturate each `from_elem`-byte
    /// source lane (always read signed) to a `from_elem/2`-byte lane — `signed` picks the
    /// signed vs unsigned saturation range — packing `a`'s lanes low and `b`'s high within
    /// each 128-bit lane, over `bytes`. Register src. Cold → shared `exec_vpack`.
    VPackWide {
        dst: u8,
        a: u8,
        b: u8,
        from_elem: u8,
        signed: bool,
        bytes: u16,
    },
    /// As [`IrOp::VPackWide`] with a `bytes`-wide memory operand: `dst = pack(a, [addr])`.
    /// SDM Vol 2B §4.3, PACKSSWB/PACKSSDW and PACKUSWB/PACKUSDW: VEX m128/m256.
    ///
    /// `a` is carried EXPLICITLY, like [`IrOp::VHFloatM`]. Pre-copying it into `dst`
    /// instead would put a write to the destination BEFORE the load that can fault, so a
    /// faulting operand would leave `dst` holding `a` (§16). Reading the source here means
    /// nothing touches `dst` until the load has succeeded, and it stops the IR from
    /// requiring every future backend to get the same ordering right.
    VPackWideM {
        fault: MemoryAccess,
        bytes: u16,
        dst: u8,
        a: u8,
        addr: Val,
        from_elem: u8,
        signed: bool,
    },
    /// `pmaddwd` (SSE2): multiply the 8 signed 16-bit lanes of `a` by the 8
    /// signed 16-bit lanes of `b` pairwise, then add adjacent products into 4 signed
    /// 32-bit dwords (`dst.dword[i] = a.word[2i]*b.word[2i] + a.word[2i+1]*b.word[2i+1]`,
    /// two's-complement wrap on the one overflowing case). Register src. Cold → shared
    /// `exec_pmaddwd` (jit == interp).
    VPMAddWd {
        dst: u8,
        a: u8,
        b: u8,
    },
    /// VEX `vpmaddwd`/`vpmaddubsw`: the width-generic multiply-add over `bytes`
    /// (16 for VEX.128, 32 for VEX.256), applied to each 128-bit lane independently.
    /// `ubsw == false` → `vpmaddwd` (signed word pairs → i32 dwords, two's-complement wrap);
    /// `ubsw == true` → `vpmaddubsw` (per adjacent byte pair, unsigned `a` × signed `b`,
    /// the two products summed and signed-saturated into a word). Register src2. VEX.128
    /// upper-zeroing is a following `VZeroUpper`; VEX.256 writes the full register. Cold →
    /// shared `exec_v_pmadd` (jit == interp).
    VPMadd {
        dst: u8,
        a: u8,
        b: u8,
        ubsw: bool,
        bytes: u16,
    },
    /// As [`IrOp::VPMadd`] but the second source is a `bytes`-wide memory operand `[addr]`:
    /// `dst = madd(a, [addr])`. Keeps `a` as a distinct field (like `VPackedBin256M`), so
    /// no pre-copy is needed and `dst == a` aliasing is safe.
    VPMaddM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        ubsw: bool,
        bytes: u16,
    },
    /// EVEX/VEX-256 `vpshufd`: per-128-bit-lane dword shuffle by `imm8` over
    /// `bytes` (any width), dword-granularity masking; bits above `bytes` zeroed (EVEX
    /// dest). Register src only. Cold/masked → shared `exec_vshuffle32_wide`.
    VShuffle32Wide {
        dst: u8,
        a: u8,
        imm: u8,
        bytes: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    // pshuflw (`high`=false) / pshufhw (`high`=true): permute the four 16-bit words
    // of the low (resp. high) 64 bits per imm8; the other half is copied unchanged.
    // Applied to each 128-bit lane independently over `bytes` (16 = xmm, 32 = the AVX2
    // ymm form — the imm8 shuffles the low/high 4 words within EACH lane).
    VShuffle16 {
        dst: u8,
        a: u8,
        imm: u8,
        high: bool,
        bytes: u16,
    },
    /// Memory-source word shuffle. SDM Vol 2B, PSHUFHW/PSHUFLW: m128.
    VShuffle16M {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        imm: u8,
        high: bool,
    },
    // shufps: dst lanes 0,1 selected from `a`'s 32-bit lanes, lanes 2,3 from `b`'s,
    // per the imm8 (2 bits each).
    VShufps {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
    },
    /// As [`IrOp::VShufps`] but the second source is a 128-bit memory operand (the VEX
    /// 3-operand `vshufps`/`vshufpd` m128 form). Lanes 0,1 come from `a`, lanes 2,3
    /// from `[addr]`, per the (already dword-expanded for `shufpd`) imm8. `a` is read before
    /// `dst` is written, so `a` aliasing `dst` is safe; a fault on the load traps. The VEX
    /// caller appends `VZeroUpper`.
    VShufpsM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
    },
    // pshufb (SSSE3): `dst[i] = (idx[i] & 0x80) ? 0 : a[i's low nibble of idx]`.
    // `a` is the data source (dst for the in-place SSE form, op1 for the 3-operand
    // VEX form) — kept explicit so a VEX `idx` that aliases `dst` isn't clobbered by a
    // pre-copy. Index vector from a register or memory (`VPshufbM`).
    VPshufb {
        dst: u8,
        a: u8,
        idx: u8,
    },
    VPshufbM {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 or scalar merge base; committed only after the load succeeds.
        a: u8,
        addr: Val,
    },
    /// EVEX `vpshufb`: per-128-bit-lane byte shuffle `dst = pshufb(a, idx)`
    /// over `bytes` (any width), with byte-granularity masking. Register idx only; bits
    /// above `bytes` zeroed (EVEX dest). Cold/masked → shared `exec_vpshufb_wide`.
    VPshufbWide {
        dst: u8,
        a: u8,
        idx: u8,
        bytes: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    // palignr (SSSE3): concatenate `a` (high 16 bytes) with the source (low 16),
    // shift the 32-byte value right by `imm` bytes, keep the low 16. `a` is dst for
    // the in-place SSE form, op1 for the 3-operand VEX form — explicit so a VEX `src`
    // aliasing `dst` isn't clobbered by a pre-copy. Source from a register
    // (`VAlignr`) or memory (`VAlignrM`).
    VAlignr {
        dst: u8,
        a: u8,
        src: u8,
        imm: u8,
    },
    VAlignrM {
        fault: MemoryAccess,
        a: u8,
        bytes: u16,
        dst: u8,
        addr: Val,
        imm: u8,
    },
    // punpckl*/punpckh*: interleave the low (`high`=false) or high halves of `a`
    // and `b` at `lane`-byte granularity.
    VUnpackLow {
        dst: u8,
        a: u8,
        b: u8,
        lane: u8,
        high: bool,
    },
    /// As [`IrOp::VUnpackLow`] but the second source is a 128-bit memory operand:
    /// `dst = unpack(a, [addr])`. `a` is explicit — see [`IrOp::VPackWideM`] for why (§16).
    VUnpackLowM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        lane: u8,
        high: bool,
    },
    // packuswb: pack 8+8 signed 16-bit lanes to 16 unsigned-saturated bytes.
    VPackUsWB {
        dst: u8,
        a: u8,
        b: u8,
    },
    // pinsrw: insert the low 16 bits of `src` into word lane `index` of `dst`.
    VInsertW {
        dst: u8,
        src: Val,
        index: u8,
    },
    // pextrw: extract word lane `index` of xmm `src` into gpr `dst` (zero-extended).
    VExtractW {
        dst: Temp,
        src: u8,
        index: u8,
    },
    // pextrb/pextrd/pextrq: extract the `size`-byte lane (`size` ∈ {1,4,8}) at `index`
    // of xmm `src` into `dst`, zero-extended.
    VExtractLane {
        dst: Temp,
        src: u8,
        index: u8,
        size: u8,
    },
    // pinsrb/pinsrd/pinsrq (+ VEX vpinsr): xmm `dst` = xmm `base` with its `size`-byte
    // lane (`size` ∈ {1,4,8}) at `index` replaced by the low `size` bytes of `src`.
    // Legacy form passes `base == dst`; the VEX form passes src1 and zeroes the upper
    // bits via a following VZeroUpper.
    VInsertLane {
        dst: u8,
        base: u8,
        src: Val,
        index: u8,
        size: u8,
    },
    // pmovmskb: the high bit of each of the 16 bytes of `src` → low 16 bits of gpr `dst`.
    VMoveMaskB {
        dst: Temp,
        src: u8,
    },
    // movmskps/movmskpd: the sign bit of each packed float lane of `src` → the
    // low `16/elem` bits of gpr `dst` (upper bits zeroed). `elem` = 4 (ps, 4 lanes) or 8
    // (pd, 2 lanes).
    VMoveMaskFp {
        dst: Temp,
        src: u8,
        elem: u8,
        /// 16 = xmm/VEX.128, 32 = VEX.256 ymm source.
        bytes: u16,
    },

    // --- AVX upper-half state. ---
    /// Zero the upper 128 bits of YMM `reg` — a VEX.128 write clears bits 255:128.
    VZeroUpper {
        reg: u8,
    },
    /// `vzeroupper`/`vzeroall`: zero the upper bits (255:128, and 511:256 of ZMM) of
    /// every vector register 0–15. `clear_low` additionally zeros the low 128 bits
    /// (xmm) — the difference between `vzeroall` (whole register) and `vzeroupper`
    /// (uppers only, low 128 preserved).
    VZeroUpperAll {
        clear_low: bool,
    },

    // --- AVX-256 (VEX.256) data movement. A 256-bit vector = the low
    // 128 (`xmm[reg]`) plus the high 128 (`ymm_hi[reg]`). ---
    // Width-parameterized VEX/EVEX data movement: `bytes` (32 or 64) as
    // `bytes/16` 128-bit lanes over xmm/ymm_hi/zmm_hi, gathered/zero-extended by
    // `vec_lanes`/`set_vec`. The SSE 128-bit VLoad/VStore/VMov (preserve-upper
    // semantics) stay separate above.
    /// Load `bytes` (32/64) from `[addr]` into the low lanes of vector `dst`.
    VLoadWide {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        bytes: u16,
    },
    /// Store `bytes` (32/64) from vector `src` to `[addr]`.
    VStoreWide {
        fault: MemoryAccess,
        addr: Val,
        src: u8,
        bytes: u16,
    },
    /// Copy the low `bytes` (32/64) of vector `src` into `dst`.
    VMovWide {
        dst: u8,
        src: u8,
        bytes: u16,
    },
    /// EVEX masked register move `vmovdqu{32,64}/vmovdqa{32,64} v{k}{z}, v`: commit `src`
    /// into `dst` under opmask `k` at `elem`-byte granularity across `bytes` (16/32/64),
    /// merging or zeroing per `zeroing`. Delegates to the shared `CpuState::write_masked`.
    VMaskMov {
        dst: u8,
        src: u8,
        k: u8,
        elem: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// EVEX write-masked vector **load** `vmovdqu{8,16,32,64} v{k}{z}, [mem]`:
    /// load the low `bytes` of `dst` element-wise from `addr` under opmask `k` at `elem`-byte
    /// granularity — masked-off lanes are zeroed (`zeroing`) or kept (merge) and never touch
    /// memory (hardware fault suppression). glibc's AVX-512 string routines head/tail with
    /// this. `k == 0` selects all elements (SDM Vol 1 §15.6.1.1). An optional
    /// broadcast reads one scalar if any mask bit participates. Shared helpers
    /// keep interpreter and JIT accesses identical.
    VMaskLoadMem {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        k: u8,
        elem: u8,
        zeroing: bool,
        bytes: u16,
        /// SDM Vol 2 §2.7.7: stage a replicated source operand from this many bytes.
        /// The mask only gates the scalar read; all source lanes are filled for
        /// the computation. Apply its destination mask afterwards. `elem` is the
        /// destination mask granularity, which can differ from the source width.
        broadcast: Option<u8>,
    },
    /// EVEX write-masked vector **store** `vmovdqu{8,16,32,64} [mem]{k}, v`:
    /// store the active `k` lanes of `src` to `addr` element-wise (no zeroing form). Inactive
    /// lanes never touch memory. Delegates to the shared `masked_store_run`.
    VMaskStoreMem {
        fault: MemoryAccess,
        src: u8,
        addr: Val,
        k: u8,
        elem: u8,
        bytes: u16,
    },
    /// AVX2 VSIB gather. SDM Vol 2C §5.2, VPGATHERDD/VPGATHERQD and
    /// VPGATHERDQ/VPGATHERQQ: completed elements commit independently and clear
    /// their vector-mask elements; faults are delivered from low to high element.
    VGather {
        fault: MemoryAccess,
        dst: u8,
        mask: u8,
        index: u8,
        base: Val,
        segment: Val,
        elem: u8,
        index_elem: u8,
        bytes: u16,
        scale: u8,
        addr32: bool,
    },
    /// AVX1 vector-mask conditional **load** `vmaskmovps/pd v, vmask, [mem]`
    /// (VEX.128/256.66.0F38.W0 2C/2D). Per `elem`-byte element across `bytes`
    /// (16/32), load from `addr` when the corresponding element of the vector register
    /// `mask` has its sign bit (MSB) set, else write 0 (AVX load form always zeroes
    /// masked-off lanes). Masked-off lanes never touch memory — hardware fault
    /// suppression, matching the EVEX [`VMaskLoadMem`]. Distinct from `VMaskLoadMem`:
    /// the mask is a *vector register's* element MSBs, not an opmask `k`. Delegates to
    /// the shared `masked_load_run` after converting the MSBs to a bitfield.
    VVecMaskLoadMem {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        mask: u8,
        elem: u8,
        bytes: u16,
    },
    /// AVX1 vector-mask conditional **store** `vmaskmovps/pd [mem], vmask, v`
    /// (VEX.128/256.66.0F38.W0 2E/2F). Per `elem`-byte element, store the
    /// active lanes of `src` to `addr` when the vector register `mask`'s element MSB is
    /// set; inactive lanes never touch memory (no zeroing form). Delegates to the shared
    /// `masked_store_run`.
    VVecMaskStoreMem {
        fault: MemoryAccess,
        src: u8,
        addr: Val,
        mask: u8,
        elem: u8,
        bytes: u16,
    },
    /// 256-bit bitwise logic `dst = op(a, b)` applied to both 128-bit halves.
    VLogic256 {
        dst: u8,
        a: u8,
        b: u8,
        op: VLogicOp,
    },
    /// 256-bit logic with a 32-byte memory source: `dst = op(a, [addr..32])`.
    VLogic256M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        op: VLogicOp,
    },
    /// Width-generic EVEX bitwise logic `dst = op(a, b)` over `bytes` (16/32/64) —
    /// `vpxor{d,q}`/`vpand{d,q}`/`vpor{d,q}`/`vpandn{d,q}`. Bitwise, so
    /// the `d`/`q` element suffix is irrelevant unmasked; writes clear the register above
    /// `bytes` (VEX/EVEX upper-zeroing). Register src2 only; masked forms are deferred.
    VLogicWide {
        dst: u8,
        a: u8,
        b: u8,
        op: VLogicOp,
        bytes: u16,
    },
    /// Memory-source `src2` form of [`IrOp::VLogicWide`]: `b` is a `bytes`-wide
    /// vector at `addr` (`vpxorq xmm, xmm, [mem]`). glibc folds the second logic operand.
    VLogicWideM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        op: VLogicOp,
        bytes: u16,
    },
    /// AVX512-VPOPCNTDQ `vpopcnt{d,q}`: per `lane`-byte element over the low
    /// `bytes` (16/32/64), `dst[i] = popcount(a[i])`; clears the register above `bytes`.
    /// CachyOS builds coreutils with VPOPCNTDQ on, so `sort`/`base64` hit `vpopcntq zmm`.
    VPopcnt {
        dst: u8,
        a: u8,
        lane: u8,
        bytes: u16,
    },
    /// Memory-source form of [`IrOp::VPopcnt`]: `a` is a `bytes`-wide vector at
    /// `addr` (`vpopcntq zmm, [mem]`).
    VPopcntM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        lane: u8,
        bytes: u16,
    },
    /// EVEX lane insert `vinserti32x4`/`vinserti64x2`/`vinserti64x4`:
    /// `dst = src` with the `idx`-th group of `num_lanes` 128-bit lanes replaced by the
    /// low lanes of `ins`. `num_lanes` is 1 for a 128-bit insert, 2 for a 256-bit insert.
    VInsertLaneWide {
        dst: u8,
        src: u8,
        ins: u8,
        idx: u8,
        num_lanes: u8,
        bytes: u16,
    },
    /// EVEX lane extract `vextracti32x4`/`vextracti64x2`/`vextracti32x8`/`vextracti64x4`:
    /// `dst` (128- or 256-bit) = the `idx`-th group of `num_lanes` 128-bit lanes of `src`,
    /// zero-extended above. `num_lanes` is 1 (128-bit extract) or 2 (256-bit).
    VExtractLaneWide {
        dst: u8,
        src: u8,
        idx: u8,
        num_lanes: u8,
    },
    /// As [`VExtractLaneWide`] but the destination is memory `[addr]`: store the
    /// `idx`-th group of `num_lanes` 128-bit lanes of `src` to `[addr]`. `num_lanes` is 1
    /// (128-bit / 16 bytes, e.g. `vextracti32x4 [mem],zmm,imm`) or 2 (256-bit / 32 bytes).
    /// A fault on the store traps like any vector store.
    VExtractLaneWideM {
        fault: MemoryAccess,
        src: u8,
        addr: Val,
        idx: u8,
        num_lanes: u8,
    },
    /// SSE4.2 `pcmpistri`/`pcmpestri`: string-compare aggregation writing
    /// the index to ECX and CF/ZF/SF/OF. `b` is a register (memory deferred); `explicit`
    /// selects `pcmpestri` (lengths from EAX/EDX) vs `pcmpistri` (implicit null length).
    VPcmpStr {
        a: u8,
        b: u8,
        imm: u8,
        explicit: bool,
    },
    /// As [`VPcmpStr`] but source 2 is a memory operand `[addr]` — the loaded 128-bit
    /// value is compared against `cpu.xmm[a]`. glibc's SSE4.2 `strchr`/`strstr`
    /// use `pcmpistri xmm, [mem], imm`. A fault on the load traps like any vector load.
    VPcmpStrM {
        fault: MemoryAccess,
        a: u8,
        addr: Val,
        imm: u8,
        explicit: bool,
    },
    /// SSE4.2 `pcmpistrm`/`pcmpestrm`: the same string-compare aggregation as
    /// [`VPcmpStr`] but the per-element result is written as a **mask** to XMM0 (not an index
    /// to ECX). `imm[6]` selects byte/word mask vs bit mask; the same CF/ZF/SF/OF flags are
    /// set. `explicit` selects the explicit-length (`pcmpestrm`, lengths from EAX/EDX) form.
    /// `b` is a register.
    VPcmpStrMask {
        a: u8,
        b: u8,
        imm: u8,
        explicit: bool,
    },
    /// As [`VPcmpStrMask`] but source 2 is a memory operand `[addr]` loaded as a 128-bit
    /// value. A fault on the load traps like any vector load.
    VPcmpStrMaskM {
        fault: MemoryAccess,
        a: u8,
        addr: Val,
        imm: u8,
        explicit: bool,
    },
    /// SSE4.1 `insertps xmm, xmm, imm8`: insert `src.dword[imm[7:6]]` into
    /// `dst.dword[imm[5:4]]`, then zero each dword `i` with `imm[i]` set. Only the low 128
    /// bits change (legacy SSE preserves 255:128). Register source.
    VInsertPs {
        dst: u8,
        src: u8,
        imm: u8,
    },
    /// As [`VInsertPs`] but the inserted dword is loaded from `[addr]` (m32 form):
    /// the `imm[7:6]` source-lane select is ignored (the memory dword is the source). A
    /// fault on the load traps like any vector load.
    VInsertPsM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        imm: u8,
    },
    /// AVX `vinsertps xmm1, xmm2, xmm3, imm8`: the VEX 3-operand form of
    /// [`VInsertPs`]. `a` is the merge base (op1, `vvvv`), distinct from `dst`; the inserted
    /// dword is `src.dword[imm[7:6]]`. Both `a` and `src` are read before `dst` is written,
    /// so either aliasing `dst` is safe. The lifter appends a `VZeroUpper` (VEX zeroes
    /// 255:128); only the low 128 bits are computed here.
    VInsertPs3 {
        dst: u8,
        a: u8,
        src: u8,
        imm: u8,
    },
    /// As [`VInsertPs3`] but the inserted dword is loaded from `[addr]` (m32 form):
    /// the `imm[7:6]` source-lane select is ignored (the memory dword is the source). `a` is
    /// read before `dst` is written, so `a` aliasing `dst` is safe. A fault on the load traps
    /// like any vector load.
    VInsertPsM3 {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
    },
    /// SSE4.1 `dpps xmm, xmm, imm8`: single-precision dot product. `imm[7:4]`
    /// masks the four `a[i]*b[i]` products entering the sum; `imm[3:0]` selects which result
    /// dwords receive the broadcast sum. `dst` is also source 1. Register source 2. Only the
    /// low 128 bits change. Cold + horizontal FP → shared helper (jit == interp).
    VDpps {
        dst: u8,
        /// Source 1 (= `dst` for the SSE 2-operand form, op1 for VEX). Read before writing.
        a: u8,
        b: u8,
        imm: u8,
        /// 16 = xmm/VEX.128, 32 = VEX.256 (dpps runs per 128-bit lane).
        bytes: u16,
    },
    /// As [`VDpps`] but source 2 is a memory operand `[addr]` loaded as 128/256 bits. A
    /// fault on the load traps before writing `dst`.
    VDppsM {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 (= `dst` for SSE, op1 for VEX). Read before writing.
        a: u8,
        addr: Val,
        imm: u8,
        /// 16 = xmm/VEX.128, 32 = VEX.256.
        bytes: u16,
    },
    /// EVEX `valignd`/`valignq`: shift the concatenation `a:b` (a high, b
    /// low) right by `shift` elements of `elem` bytes and keep the low `bytes`.
    VAlign {
        dst: u8,
        a: u8,
        b: u8,
        shift: u8,
        elem: u8,
        bytes: u16,
    },
    /// SSE4.1 `pmovzx`/`pmovsx`: read `16/to` low elements of `from`
    /// bytes each from `src` (a register's low bytes), zero- or sign-extend each to `to`
    /// bytes, and write the 128-bit result to `dst` (`from` < `to`, both powers of two).
    VPMovExtend {
        dst: u8,
        src: u8,
        from: u8,
        to: u8,
        signed: bool,
    },
    /// As [`IrOp::VPMovExtend`] but the `16/to * from` source bytes come from memory.
    VPMovExtendM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        from: u8,
        to: u8,
        signed: bool,
    },
    /// EVEX/VEX-256 widening move `vpmov{s,z}x{bw,bd,bq,wd,wq,dq}` to a ymm/zmm dest, or
    /// the masked xmm form: zero/sign-extend `dst_width/to` low `from`-byte
    /// source lanes to `to` bytes each; bits above the packed result are zeroed (EVEX
    /// dest). Masked/zeroing per `writemask` at `to` granularity. Register src only.
    /// Cold/masked → shared `exec_vpmov_extend_wide` (jit == interp).
    VPMovExtendWide {
        dst: u8,
        src: u8,
        from: u8,
        to: u8,
        signed: bool,
        dst_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// Packed absolute value `vpabs{b,w,d,q}` (VEX/EVEX): per `elem`-byte lane,
    /// `dst = |src|` (signed; `abs(MIN)` wraps to `MIN`, matching x86). Any width; bits
    /// above `dst_width` zeroed (VEX/EVEX dest). Masked/zeroing per `writemask`. Register
    /// src only. Cold/masked → shared `exec_vpabs` (jit == interp).
    VPAbs {
        dst: u8,
        src: u8,
        elem: u8,
        dst_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// Masked EVEX unary lane op: per `elem`-byte lane (4=d/32-bit, 8=q/64-bit)
    /// `dst = f(src)`, where `f` is `op` — leading-zero count (`vplzcnt`), rotate-left by
    /// `imm` (`vprol`), or conflict-detect (`vpconflict`, `dst[i]` = bitmask of lower lanes
    /// equal to lane `i`). Any width; bits above `dst_width` zeroed. Masked/zeroing per
    /// `writemask`. Register src only. Cold/masked → shared `exec_vp_unary_lane`.
    VpUnaryLane {
        dst: u8,
        src: u8,
        op: VpUnaryOp,
        imm: u8,
        elem: u8,
        dst_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// Masked EVEX blend `vpblendm{d,q}`: per `elem`-byte lane (4=d, 8=q),
    /// `dst[i] = k[i] ? b[i] : (zeroing ? 0 : a[i])`. The opmask `k` is the blend control
    /// (not a plain writemask). Any width; bits above `dst_width` zeroed. Register srcs
    /// only. Cold/masked → shared `exec_vp_blendm`.
    VpBlendm {
        dst: u8,
        a: u8,
        b: u8,
        k: u8,
        elem: u8,
        dst_width: u16,
        zeroing: bool,
    },
    /// Masked EVEX 128-bit-lane shuffle `vshuff32x4` / `vshuff64x2`: select
    /// whole 128-bit lanes from `a` (low half of dst) and `b` (high half) per `imm8`;
    /// `elem` (4/8) is only the masking granularity. `dst_width` is 256 or 512. Masked/
    /// zeroing per `writemask`. Register srcs only. Cold/masked → shared `exec_vshuf_lane`.
    VShuffLane {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        elem: u8,
        dst_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// Masked EVEX `vpmultishiftqb` (AVX512-VBMI): for each qword, each output
    /// byte `i` = `data.qword` rotated right by `(ctrl.byte[i] & 63)`, low 8 bits. `ctrl`
    /// = src1, `data` = src2. Masked at byte granularity. Register srcs only. Cold/masked
    /// → shared `exec_vp_multishift`.
    VpMultishift {
        dst: u8,
        ctrl: u8,
        data: u8,
        dst_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// SSE4.1 variable blend `blendvps`/`blendvpd`/`pblendvb`: for each
    /// `lane`-byte lane, take it from `src` when the lane's most-significant bit in the
    /// implicit mask register (XMM0) is set, else keep `dst`.
    VPBlendV {
        dst: u8,
        src: u8,
        lane: u8,
    },
    /// As [`IrOp::VPBlendV`] but the blend source is a 128-bit memory operand.
    VPBlendVM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        lane: u8,
    },
    /// AVX `vblendv{ps,pd}`/`vpblendvb`: the VEX 4-operand variable blend —
    /// `dst = mask-msb ? b : a` per `lane`-byte lane, with `a` (src1), `b` (src2), and the
    /// blend-control `mask` all explicit registers (unlike the SSE form's fixed XMM0 mask /
    /// dst=src1). `bytes` (16/32) selects xmm vs the ymm form; each 128-bit lane blends
    /// independently. Register src2; `set_vec` zeroes above `bytes`.
    VPBlendVX {
        dst: u8,
        a: u8,
        b: u8,
        mask: u8,
        lane: u8,
        bytes: u16,
    },
    /// As [`IrOp::VPBlendVX`] but source 2 is a `bytes`-wide memory operand `[addr]` — the
    /// VEX 4-operand variable blend with an m128/m256 second source, e.g. the m128 form
    /// `vblendvps xmm3, xmm4, [rip+disp32], xmm3` real guests emit. `a` (src1) and `mask`
    /// are read before `dst` is written, so either aliasing `dst` is safe; a fault on the
    /// load traps like any vector load. Bits above `bytes` cleared.
    VPBlendVXM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        mask: u8,
        lane: u8,
        bytes: u16,
    },
    /// imm8 static blend `blendps`/`blendpd` and their VEX forms: per lane of
    /// `lane` bytes (4 = dword/`blendps`, 8 = qword/`blendpd`), take it from `b` (src2)
    /// when `imm8[lane_index]` is set, else from `a` (merge base). The SSE form has
    /// `a == dst`; the VEX form has a distinct `a` (vvvv). `bytes` (16/32) selects xmm vs
    /// the ymm form (up to 8 dword lanes across both 128-bit halves); `set_vec`
    /// zeroes above `bytes`. Register src2 (the m128/m256 form is [`IrOp::VBlendIM`]).
    VBlendI {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        lane: u8,
        bytes: u16,
    },
    /// As [`IrOp::VBlendI`] but source 2 is a `bytes`-wide memory operand `[addr]`.
    /// `a` is read before `dst` is written, so `a` aliasing `dst` is safe; a fault on the
    /// load traps like any vector load.
    VBlendIM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
        lane: u8,
        bytes: u16,
    },
    /// SSE4.1 `dppd xmm, xmm, imm8`: double-precision dot product. `imm[5:4]`
    /// masks the two `a[i]*b[i]` products entering the sum; `imm[1:0]` selects which result
    /// qwords receive the broadcast sum. `dst` is also source 1. Register source 2. Only the
    /// low 128 bits change. Cold + horizontal FP → shared helper (jit == interp).
    VDppd {
        dst: u8,
        b: u8,
        imm: u8,
    },
    /// As [`VDppd`] but source 2 is a memory operand `[addr]` loaded as 128 bits.
    /// A fault on the load traps like any vector load.
    VDppdM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        imm: u8,
    },
    /// AVX `vdpps`/`vdppd xmm1, xmm2, xmm3/m128, imm8`: the VEX 3-operand form of
    /// [`VDpps`]/[`VDppd`]. `a` is the merge base (op1, `vvvv`), distinct from `dst`, and
    /// read before `dst` is written so `a` aliasing `dst` is safe. `prec` picks the f32
    /// (`vdpps`) vs f64 (`vdppd`) helper. Register src2. The lifter appends a `VZeroUpper`
    /// (VEX zeroes 255:128); only the low 128 bits are computed here.
    VDp3 {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        prec: FPrec,
    },
    /// As [`VDp3`] but source 2 is a 128-bit memory operand `[addr]`. `a` is read
    /// before `dst` is written, so `a` aliasing `dst` is safe; a fault on the load traps.
    VDp3M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
        prec: FPrec,
    },
    /// SSE4.1 `round{ps,pd,ss,sd}`: round each lane (or, when `scalar`,
    /// only lane 0, keeping the rest of `a`) per the imm8 `mode` — bits[1:0] select
    /// nearest-even/floor/ceil/truncate; bit[2] selects MXCSR.RC (SDM Vol 2B §4.3 ROUNDPS).
    /// `a` is the merge base (dst for SSE, op1 for the 3-operand VEX form) — explicit so
    /// a VEX `src` aliasing `dst` isn't clobbered by a pre-copy.
    VPRound {
        dst: u8,
        a: u8,
        src: u8,
        prec: FPrec,
        mode: u8,
        scalar: bool,
        /// 16 = xmm/VEX.128/scalar, 32 = VEX.256 packed ymm.
        bytes: u16,
    },
    /// As [`IrOp::VPRound`] but the source is a memory operand.
    VPRoundM {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 or scalar merge base; committed only after the load succeeds.
        a: u8,
        addr: Val,
        prec: FPrec,
        mode: u8,
        scalar: bool,
        /// 16 = xmm/VEX.128/scalar, 32 = VEX.256 packed ymm.
        bytes: u16,
    },
    /// Masked EVEX bitwise logic `vpxor{d,q}{k}{z}` etc.: compute
    /// `op(a, b)` per lane, then write it into `dst` under opmask `k` at `elem`-byte
    /// granularity — merge (keep `dst`) or, when `zeroing`, zero the masked-off elements.
    VMaskedLogic {
        dst: u8,
        a: u8,
        b: u8,
        op: VLogicOp,
        k: u8,
        elem: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// EVEX masked packed arithmetic `vp{add,sub,min,max,mull}{b,w,d,q}{k}{z}`: compute the
    /// packed op per `elem`-byte lane, then merge/zero-mask the result under `k`. Register
    /// src2 only (masked mem-src deferred). Cold + masked → shared `exec_masked_packed`
    /// helper (jit == interp), like [`VMaskedLogic`].
    VMaskedPacked {
        dst: u8,
        a: u8,
        b: u8,
        op: PackedBinOp,
        k: u8,
        elem: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// EVEX packed shift-by-immediate over any width (128/256/512) with optional
    /// write-masking: `dst = a shift imm` per `elem`-byte lane, then merge/
    /// zero under `k`. `k == 0` is the unmasked EVEX form (full-width write, upper bits
    /// cleared). Generalizes [`IrOp::VPackedShift`]/[`IrOp::VPackedShift256`] (the VEX
    /// 128/256 paths) to ZMM + opmask, which glibc/openssl's AVX-512 crypto emits.
    VMaskedShift {
        dst: u8,
        a: u8,
        imm: u8,
        elem: u8,
        right: bool,
        arith: bool,
        k: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// Packed shift by a **scalar register count** `vp{sll,srl,sra}{w,d,q} v,v,xmm`: every
    /// `elem`-byte lane of `a` is shifted by the low 64 bits of `count`'s xmm (uniform,
    /// runtime). A count ≥ the lane width yields 0 (logical/left) or the smeared sign
    /// (arithmetic right). Optional EVEX write-masking under `k`.
    /// VEX memory counts use [`IrOp::VShiftRegM`].
    VShiftReg {
        dst: u8,
        a: u8,
        count: u8,
        elem: u8,
        right: bool,
        arith: bool,
        k: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// Memory-count uniform packed shift. `a` is explicit so a load cannot clobber dst.
    /// SDM Vol 2B §4.3, PSLLW/PSLLD/PSLLQ,
    /// PSRLW/PSRLD/PSRLQ and PSRAW/PSRAD: the count operand is m128,
    /// even though only its low 64 bits determine the count.
    VShiftRegM {
        fault: MemoryAccess,
        a: u8,
        bytes: u16,
        dst: u8,
        addr: Val,
        elem: u8,
        right: bool,
        arith: bool,
    },
    /// AVX2/AVX-512 per-element **variable** shift `vp{sll,srl,sra}v{w,d,q}`:
    /// each `elem`-byte lane of `a` is shifted by the count in the corresponding lane of
    /// `count` (unlike the imm/xmm-count shifts, the count is NOT reduced modulo the lane
    /// width — a count ≥ width yields 0 for logical/left and the smeared sign for arithmetic
    /// right). Optional EVEX write-masking under `k` (`k == 0` = unmasked, full-width write).
    /// VEX memory counts use [`IrOp::VShiftVarM`].
    VShiftVar {
        dst: u8,
        a: u8,
        count: u8,
        elem: u8,
        right: bool,
        arith: bool,
        k: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// GFNI `gf2p8affineqb` / `gf2p8affineinvqb` / `gf2p8mulb`: per-byte
    /// operations in GF(2⁸) with the AES reduction polynomial. `mode` = 0 affine, 1 affine-
    /// of-inverse, 2 multiply. For affine, `b`'s qword is the 8×8 bit matrix applied to each
    /// byte of `a` (with `imm` the XOR constant); for multiply, `b` is the per-byte
    /// multiplier. Any width (128/256/512) + optional EVEX byte-granular write-masking.
    /// Register src2 only (memory-source deferred). openssl's vectorized AES uses these.
    VGf2p8 {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        mode: u8,
        k: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// As [`VGf2p8`] but the second source (matrix/multiplier) is a memory operand `[addr]`:
    /// handles openssl's `vgf2p8affineqb ymm,ymm,[rip+matrix]` including the `dst == src1`
    /// aliasing case that the load-into-dst lowering can't. A fault on the load traps like
    /// any vector load.
    VGf2p8M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
        mode: u8,
        k: u8,
        zeroing: bool,
        bytes: u16,
    },
    /// EVEX `vpternlog{d,q}`: 3-input arbitrary bitwise logic over `bytes`.
    /// Each result bit is `imm8[(a<<2)|(b<<1)|c]` where `a`/`b`/`c` are the corresponding
    /// bits of the three sources; `dst` is both the first source and the destination.
    /// Register src3 only; masked forms are deferred.
    VPTernlog {
        dst: u8,
        b: u8,
        c: u8,
        imm: u8,
        bytes: u16,
    },
    /// Memory-source `src3` form of [`IrOp::VPTernlog`]: `c` is a `bytes`-wide
    /// vector at `addr` (`vpternlogd ymm, ymm, [mem], imm8`).
    VPTernlogM {
        fault: MemoryAccess,
        dst: u8,
        b: u8,
        addr: Val,
        imm: u8,
        bytes: u16,
    },
    /// 256-bit packed integer arithmetic per `lane` bytes, both halves.
    VPackedBin256 {
        dst: u8,
        a: u8,
        b: u8,
        lane: u8,
        op: PackedBinOp,
    },
    /// 256-bit packed arithmetic with a 32-byte memory source.
    VPackedBin256M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        lane: u8,
        op: PackedBinOp,
    },
    /// Width-generic EVEX packed integer arithmetic `dst = a OP b` over `bytes` (16/32/64)
    /// per `lane`-byte element — the 512-bit `vpaddq`/`vpsubb`/… glibc
    /// uses. Writes clear the register above `bytes`. Register src2; masked forms deferred.
    VPackedWide {
        dst: u8,
        a: u8,
        b: u8,
        lane: u8,
        op: PackedBinOp,
        bytes: u16,
    },
    /// Memory-source `src2` form of [`IrOp::VPackedWide`]: `b` is a `bytes`-wide
    /// vector at `addr` (`vpaddq zmm, zmm, [mem]`).
    VPackedWideM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        lane: u8,
        op: PackedBinOp,
        bytes: u16,
    },
    /// `vpmovmskb` on a YMM: a 32-bit mask of the top bit of each of 32 bytes.
    VMoveMaskB256 {
        dst: Temp,
        src: u8,
    },

    // --- AVX2 specials. ---
    /// `vpbroadcast{b,w,d,q}`: replicate the low `elem`-byte element of XMM `src`
    /// across `dst`. `w256` fills the full YMM; else the XMM (upper 128 zeroed).
    VBroadcast {
        dst: u8,
        src: u8,
        elem: u8,
        w256: bool,
    },
    /// `vpbroadcast{b,w,d,q}` from a memory scalar at `addr`.
    VBroadcastM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        elem: u8,
        w256: bool,
    },
    /// EVEX `vpbroadcast{b,w,d,q}` from a GPR: replicate the low `elem`-byte value of
    /// `src` across the low `width` bytes of `dst` (16/32/64), zeroing above `width` (unmasked).
    VBroadcastGpr {
        dst: u8,
        src: Val,
        elem: u8,
        width: u16,
    },
    /// EVEX lane broadcast `vbroadcast{i,f}{32x2,32x4,32x8,64x2,64x4,128}`:
    /// replicate the low `chunk`-byte block (8/16/32) of vector `src` across every
    /// `chunk`-sized slot of the `dst_width`-byte dest. Masked/zeroing per `writemask` at
    /// `elem` granularity (4=`32x*`, 8=`64x*`). Register src. Cold/masked → shared helper.
    VBroadcastLane {
        dst: u8,
        src: u8,
        chunk: u8,
        elem: u8,
        dst_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// As [`VBroadcastLane`] but the `chunk`-byte block is a memory operand `[addr]`.
    /// Load fault traps.
    VBroadcastLaneM {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        chunk: u8,
        elem: u8,
        dst_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// EVEX `vpcmp{b,w,d,q}` / `vpcmpu{b,w,d,q}` → opmask. Compares the
    /// `elem`-byte lanes of vectors `a` and `b` across the low `width` bytes with
    /// predicate `pred` (0=EQ 1=LT 2=LE 3=FALSE 4=NE 5=GE 6=GT 7=TRUE), signed vs
    /// unsigned per `signed`, and writes one bit per lane into opmask `k` (unmasked).
    VPCmpToMask {
        k: u8,
        a: u8,
        b: u8,
        elem: u8,
        width: u16,
        pred: u8,
        signed: bool,
        /// EVEX write-mask k1–k7: result bits are ANDed with it (only those lanes are
        /// compared; the rest are zeroed). `None` = unmasked (k0).
        writemask: Option<u8>,
    },
    /// Memory-source `src2` form of [`IrOp::VPCmpToMask`]: `b` is a `width`-byte
    /// vector loaded from `addr`. glibc's AVX-512 string/memcmp routines fold the second
    /// operand as a memory load (`vpcmpeqb k, zmm, [rsi]`).
    VPCmpToMaskM {
        fault: MemoryAccess,
        k: u8,
        a: u8,
        addr: Val,
        elem: u8,
        width: u16,
        pred: u8,
        signed: bool,
        writemask: Option<u8>,
    },
    /// EVEX `vptestm{b,w,d,q}` / `vptestnm{b,w,d,q}` → opmask: per
    /// `elem`-byte lane over the low `width` bytes, `k[i] = (a[i] & b[i]) != 0`, or
    /// `== 0` when `neg` (the `nm` "not-mask" form — glibc's AVX-512 strlen tests for
    /// zero bytes). Result ANDed with the write-mask. `#DE` etc. unaffected.
    VPTestToMask {
        k: u8,
        a: u8,
        b: u8,
        elem: u8,
        width: u16,
        neg: bool,
        writemask: Option<u8>,
    },
    /// Memory-source `src2` form of [`IrOp::VPTestToMask`]: `b` is a `width`-byte
    /// vector loaded from `addr`.
    VPTestToMaskM {
        fault: MemoryAccess,
        k: u8,
        a: u8,
        addr: Val,
        elem: u8,
        width: u16,
        neg: bool,
        writemask: Option<u8>,
    },
    /// `kortest{b,w,d,q}`: `t = k[a] | k[b]` over `width` bits; `ZF = (t == 0)`,
    /// `CF = (t == all-ones)`, other flags cleared.
    VKOrTest {
        a: u8,
        b: u8,
        width: u8,
    },
    /// `kmov{b,w,d,q}` GPR/immediate → opmask `k` (low `width` bits kept).
    VKFromGpr {
        k: u8,
        src: Val,
        width: u8,
    },
    /// `kmov{b,w,d,q}` opmask `k` → GPR `dst` (zero-extended, low `width` bits).
    VKToGpr {
        dst: Temp,
        k: u8,
        width: u8,
    },
    /// `kmov{b,w,d,q}` opmask → opmask (`dst = src` over `width` bits).
    VKMovKK {
        dst: u8,
        src: u8,
        width: u8,
    },
    /// `kunpck{bw,wd,dq}`: interleave two opmasks — `k[dst] = (k[a]_low <<
    /// half) | k[b]_low`, keeping the low `half` bits of each (`half` = 8/16/32). glibc's
    /// AVX-512 routines build a wide mask from two narrow compares this way.
    VKUnpack {
        dst: u8,
        a: u8,
        b: u8,
        half: u8,
    },
    /// `k{or,and,andn,xor,xnor}{b,w,d,q}`: bitwise op on two opmasks over
    /// the low `width` bits (8/16/32/64), high bits cleared. glibc's AVX-512 string
    /// routines combine per-chunk compare masks with these (`kord`, `korb`, …).
    VKBinOp {
        dst: u8,
        a: u8,
        b: u8,
        op: VKLogicOp,
        width: u8,
    },
    /// `knot{b,w,d,q}`: `k[dst] = ~k[a]` over the low `width` bits.
    VKNot {
        dst: u8,
        a: u8,
        width: u8,
    },
    /// `kshift{l,r}{b,w,d,q}`: shift opmask `a` left/right by `amount` bits
    /// within the low `width` bits (`left` = shift-left). Shifts ≥ `width` clear the mask.
    VKShift {
        dst: u8,
        a: u8,
        amount: u8,
        width: u8,
        left: bool,
    },
    /// EVEX narrowing move `vpmov{q,d,w}{d,w,b}`: truncate each `from`-byte
    /// src lane to its low `to` bytes and pack contiguously into dst's low lanes; bits
    /// above the packed result are zeroed (EVEX dest). Masked/zeroing per `writemask`
    /// at `to` granularity. Register dst only (memory dst deferred). Cold → shared
    /// `exec_vpmov_narrow` (jit == interp).
    VPmovNarrow {
        dst: u8,
        src: u8,
        from: u8,
        to: u8,
        src_width: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// EVEX narrowing move to a **memory** destination `vpmov{q,d,w}{d,w,b} [addr], src`
    /// (unmasked): truncate each `from`-byte source lane to `to` bytes and store
    /// them contiguously at `addr`. A store fault traps like any vector store. Masked
    /// memory-dest forms (per-lane fault suppression) are deferred.
    VPmovNarrowMem {
        fault: MemoryAccess,
        src: u8,
        addr: Val,
        from: u8,
        to: u8,
        src_width: u16,
    },
    /// `vpermt2{b,w,d,q}`: two-table cross-lane permute. For each `elem`-byte
    /// lane, `idx` selects one of the `2*(bytes/elem)` lanes across the concatenation of
    /// `dst`'s old value (table 0) and `tbl` (table 1); the picked lane overwrites `dst`.
    /// Masked/zeroing per `writemask`. glibc/coreutils build shuffle tables with it.
    /// Cold + masked → executed by the shared `exec_vpermt2` helper (jit == interp).
    VPermT2 {
        dst: u8,
        idx: u8,
        tbl: u8,
        elem: u8,
        writemask: Option<u8>,
        zeroing: bool,
        bytes: u16,
        /// `vpermi2*` (index-mode) vs `vpermt2*`: in i-mode the index is the OLD `dst`
        /// and table 0 is the `idx` operand; in t-mode the index is `idx` and table 0 is
        /// the old `dst`. Table 1 is `tbl` in both. Result overwrites `dst`.
        imode: bool,
    },
    /// As [`VPermT2`] but table 1 is a memory operand `[addr]`. A load fault
    /// traps like any vector load; `imode` selects `vpermi2`/`vpermt2` as above.
    VPermT2M {
        fault: MemoryAccess,
        dst: u8,
        idx: u8,
        addr: Val,
        elem: u8,
        writemask: Option<u8>,
        zeroing: bool,
        bytes: u16,
        imode: bool,
    },
    /// Single-source cross-lane permute `vperm{d,q}` (vector-index form): for
    /// each `elem`-byte lane, `dst[i] = src[idx[i] & (n-1)]` where `n = bytes/elem` and the
    /// whole register is one table. Masked/zeroing per `writemask`. Register src only.
    /// Cold/masked → shared `exec_vperm1` (jit == interp).
    VPerm1 {
        dst: u8,
        idx: u8,
        src: u8,
        elem: u8,
        bytes: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// As [`VPerm1`] but the source table is a memory operand `[addr]`:
    /// `vpermq zmm, zmm, [mem]`. A load fault traps like any vector load. openssl's
    /// AVX-512 RSA folds the permute table as a memory operand.
    VPerm1M {
        fault: MemoryAccess,
        dst: u8,
        idx: u8,
        addr: Val,
        elem: u8,
        bytes: u16,
        writemask: Option<u8>,
        zeroing: bool,
    },
    /// `vinserti128`/`vinsertf128`: `dst` = YMM `src` with its `hi`-selected 128-bit
    /// lane replaced by XMM `ins`.
    VInsert128 {
        dst: u8,
        src: u8,
        ins: u8,
        hi: bool,
    },
    /// As [`VInsert128`] but the inserted 128-bit lane comes from memory `[addr]`. A load
    /// fault traps like any vector load.
    VInsert128M {
        fault: MemoryAccess,
        dst: u8,
        src: u8,
        addr: Val,
        hi: bool,
    },
    /// `vextracti128`/`vextractf128`: XMM `dst` = the `hi`-selected 128-bit lane of
    /// YMM `src`.
    VExtract128 {
        dst: u8,
        src: u8,
        hi: bool,
    },
    /// 256-bit `vpshufb`: per-128-lane byte shuffle, `dst = pshufb(a, idx)` on each
    /// half independently.
    VPshufb256 {
        dst: u8,
        a: u8,
        idx: u8,
    },
    /// 256-bit `vpshufb` with a 32-byte memory index.
    VPshufb256M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
    },
    /// 256-bit packed shift by immediate on both halves.
    VPackedShift256 {
        dst: u8,
        a: u8,
        imm: u8,
        lane: u8,
        right: bool,
        arith: bool,
    },
    /// `vpermq`: permute the four 64-bit quadwords of the 256-bit `src` across the
    /// full register, `dst[i] = src[(imm >> 2i) & 3]` (cross-lane).
    VPermq {
        dst: u8,
        src: u8,
        imm: u8,
    },
    /// `vpermd`: cross-lane 32-bit gather over 8 dwords, `dst[i] = src[ctrl[i] & 7]`
    /// where `ctrl` supplies the per-lane indices.
    VPermd {
        dst: u8,
        ctrl: u8,
        src: u8,
    },
    /// AVX `vpermilps`/`vpermilpd` with a **variable** (register/memory) control vector
    /// (VEX.128/256.66.0F38.W0 0C/0D): an IN-LANE permute. Per 128-bit lane, each
    /// `elem`-byte lane (4 = ps, 8 = pd) of `src` (op0/vvvv) is replaced by the element the
    /// control `ctrl` selects **within the same 128-bit lane** — for ps the control dword's
    /// bits [1:0] pick one of the 4 dwords in that lane; for pd the control qword's bit [1]
    /// picks one of the 2 qwords. `bytes` (16/32) = xmm vs ymm; the control is a register
    /// (`VPermilVar`) or an explicitly loaded memory value ([`IrOp::VPermilVarM`]).
    /// `set_vec` zeroes above `bytes`.
    VPermilVar {
        dst: u8,
        src: u8,
        ctrl: u8,
        elem: u8,
        bytes: u16,
    },
    /// `vperm2i128`/`vperm2f128`: select each 128-bit output lane from the four
    /// input halves {a.lo, a.hi, b.lo, b.hi}; imm bit 3/7 zeroes the lo/hi lane.
    VPerm2i128 {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
    },
    /// 256-bit `vpalignr`: per-128-lane byte concatenate-and-shift, applied to the
    /// low and high halves independently.
    VPalignr256 {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
    },
    /// `vptest`/`ptest`: `ZF = (b & a == 0)`, `CF = (b & !a == 0)` over the full
    /// width (`a` = DEST/op0, `b` = SRC/op1); OF/SF/AF/PF cleared. `w256` selects
    /// the 256-bit form. Writes flags only, no vector register.
    VPtest {
        a: u8,
        b: u8,
        w256: bool,
    },
    /// Flags-only memory test. SDM Vol 2B §4.3, PTEST; Vol 2C §5.2, VTESTPS/PD: m128/m256.
    VPtestM {
        fault: MemoryAccess,
        bytes: u16,
        /// Zero tests all bits; 4/8 tests only the floating-point sign bits.
        elem: u8,
        a: u8,
        addr: Val,
    },
    /// AVX `vtestps`/`vtestpd`: like [`VPtest`] but tests only each element's
    /// **sign bit** (MSB of the `elem`-byte float lane). `ZF = (a & b & signmask == 0)`,
    /// `CF = (b & !a & signmask == 0)`; OF/SF/AF/PF cleared. `a` = op0, `b` = op1.
    /// `bytes` = 16 (xmm) or 32 (ymm). Writes flags only.
    VTestFp {
        a: u8,
        b: u8,
        elem: u8,
        bytes: u16,
    },

    // --- SSE/SSE2 floating point (§3.1 M8). ---
    // Scalar/packed float arithmetic: add/sub/mul/div{ss,sd,ps,pd}. `scalar` =
    // operate on lane 0 only, preserving the upper bytes of `dst`; else every
    // `prec`-wide lane. `a` is `dst` for the two-operand x86 form.
    VFloatBin {
        dst: u8,
        a: u8,
        b: u8,
        op: FloatBinOp,
        prec: FPrec,
        scalar: bool,
    },
    // Memory-source form: `dst = op(a, mem)`. Loads `prec` bytes when `scalar`,
    // else the full 16.
    VFloatBinM {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 or scalar merge base; committed only after the load succeeds.
        a: u8,
        addr: Val,
        op: FloatBinOp,
        prec: FPrec,
        scalar: bool,
    },
    /// SSE3 lane-combining packed float `h{add,sub}p{s,d}` / `addsubp{s,d}`:
    /// `dst = op(a, b)` where `op` mixes lanes per [`HFloatOp`]. `a` is `dst` for the
    /// two-operand SSE form, op1 for the 3-operand VEX form. Packed only. `bytes` is 16
    /// (xmm) or 32 (VEX.256 ymm); the horizontal op runs *per 128-bit lane*
    /// independently, so each half is a self-contained hadd of that half's own `a`/`b`.
    VHFloat {
        dst: u8,
        a: u8,
        b: u8,
        op: HFloatOp,
        prec: FPrec,
        bytes: u16,
    },
    /// As [`IrOp::VHFloat`] but source 2 is a memory operand: `dst = op(a, [addr])`.
    /// `a` is op1 (the register source); reading it explicitly avoids a full-ymm pre-copy.
    /// `bytes` = 16/32.
    VHFloatM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        op: HFloatOp,
        prec: FPrec,
        bytes: u16,
    },
    /// SSSE3 packed-integer horizontal `ph{add,sub}{w,d,sw}`: `dst = op(a, b)`
    /// combining adjacent lane pairs per [`HIntOp`]. `a` is `dst` for the two-operand SSE
    /// form, op1 for the 3-operand VEX form. Packed only.
    VHInt {
        dst: u8,
        a: u8,
        b: u8,
        op: HIntOp,
        /// 16 = xmm/VEX.128, 32 = VEX.256 (per-128-bit-lane).
        bytes: u16,
    },
    /// As [`IrOp::VHInt`] but source 2 is a 128/256-bit memory operand:
    /// `dst = op(a, [addr])`. `a` is explicit — see [`IrOp::VPackWideM`] for why (§16).
    VHIntM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        op: HIntOp,
        /// 16 = xmm/VEX.128, 32 = VEX.256.
        bytes: u16,
    },
    // movss/movsd reg,reg: merge the low `prec`-wide lane of `src` into `dst`,
    // preserving `a`'s upper bytes (distinct from the zero-extending mem form). `a` is
    // the upper-bytes source (dst for SSE, op1 for the 3-operand VEX form) — explicit
    // so a VEX `src` aliasing `dst` isn't clobbered by a pre-copy.
    VFloatMov {
        dst: u8,
        a: u8,
        src: u8,
        prec: FPrec,
    },
    // ucomis{s,d}/comis{s,d}: set ZF/PF/CF from an ordered float compare of the low
    // lanes (`a`,`b` are the raw float bits), clearing OF/SF/AF. Unordered → all set.
    VFloatCmp {
        a: Val,
        b: Val,
        prec: FPrec,
    },
    // cmp{ss,sd,ps,pd}: compare each lane per the `pred` (imm8: EQ/LT/LE/UNORD/
    // NEQ/NLT/NLE/ORD) → all-ones or zero mask. `scalar` = lane 0 only, upper of
    // `dst` preserved. `a` is `dst`.
    VFloatCmpMask {
        dst: u8,
        a: u8,
        b: u8,
        prec: FPrec,
        scalar: bool,
        pred: u8,
    },
    // cmp{ss,sd,ps,pd} with a memory second source: identical to `VFloatCmpMask`
    // but the comparand `b` is loaded from `addr` (`prec.bytes()` for the scalar
    // form, 16 for packed). `a` is dst for SSE, source 1 for VEX.
    VFloatCmpMaskM {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 or scalar merge base; committed only after the load succeeds.
        a: u8,
        addr: Val,
        prec: FPrec,
        scalar: bool,
        pred: u8,
    },
    // 256-bit `vcmp{ps,pd}` (VEX.256): packed per-lane float compare with a predicate
    // imm → all-ones/zero mask across both 128-bit halves. `dst = cmp(a, b)`; `a`/`b`
    // are distinct from `dst` (3-operand VEX). Always packed — the scalar ss/sd forms
    // are 128-bit only. Writes clear the register above 256 bits (VEX zeroing).
    VFloatCmpMask256 {
        dst: u8,
        a: u8,
        b: u8,
        prec: FPrec,
        pred: u8,
    },
    // 256-bit `vcmp{ps,pd}` with a 32-byte memory second source: like `VFloatCmpMask256`
    // but the comparand `b` is a ymm-wide vector loaded from `[addr]`.
    VFloatCmpMask256M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        prec: FPrec,
        pred: u8,
    },
    // cvt{,u}si2s{s,d}: `int_size`-byte integer `src` -> float in `dst`'s low lane,
    // preserving the upper bytes. `signed` selects `cvtsi2s*` vs the AVX-512 unsigned
    // `cvtusi2s*` form.
    VCvtFromInt {
        dst: u8,
        src: Val,
        int_size: u8,
        prec: FPrec,
        signed: bool,
    },
    // cvt(t)s{s,d}2{si,usi}: `prec`-wide float `src` (raw bits) -> `int_size`-byte integer
    // in `dst`. `trunc` = toward zero (cvtt*), else round according to MXCSR.RC. `signed` selects
    // the signed (`*2si`) vs the AVX-512 unsigned (`*2usi`) form.
    VCvtToInt {
        dst: Temp,
        src: Val,
        int_size: u8,
        prec: FPrec,
        trunc: bool,
        signed: bool,
    },
    // cvtss2sd/cvtsd2ss: convert the low-lane float `src` (raw bits) from `from` to
    // `to` precision into `dst`'s low lane, preserving the upper bytes.
    VCvtFloat {
        dst: u8,
        src: Val,
        from: FPrec,
        to: FPrec,
    },
    // Packed SIMD float↔int convert `cvt*p*`: read xmm `src`, write the
    // converted lanes to xmm `dst` per `kind`. Register source only — a memory operand
    // is materialised into `dst` by a preceding `VLoad`, then `src == dst` (the pshufd
    // pattern). The narrowing forms zero dst[127:64]; the whole result is written, so
    // an SSE op leaves dst[127:X] as the kind dictates and a VEX form appends VZeroUpper.
    VPackedCvt {
        dst: u8,
        src: u8,
        kind: PackedCvtKind,
    },
    /// SSE4.1 `phminposuw`/`vphminposuw`: find the minimum of the eight unsigned
    /// 16-bit words of `src`; write it to dst word 0, its index (0–7) to word 1, zero the
    /// rest. Cold → shared `phminposuw` primitive (jit == interp).
    VPhMinPosUw {
        dst: u8,
        src: u8,
    },
    /// SSE4.1 `mpsadbw`/`vmpsadbw`: eight sum-of-absolute-differences of 4-byte
    /// windows, selected by imm8. `a` = op1 (src1), `b` = op2 (src2). Per 128-bit lane for
    /// the VEX.256 ymm form (`bytes` = 16/32). Cold → shared `mpsadbw` primitive.
    VMpsadbw {
        dst: u8,
        a: u8,
        b: u8,
        imm: u8,
        bytes: u16,
    },
    /// Sum of absolute differences with a by-value memory source.
    /// SDM Vol 2B, MPSADBW: m128/m256 for VEX.128/256.
    VMpsadbwM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
        bytes: u16,
    },
    /// F16C `vcvtph2ps`: convert `lanes` binary16 halves from the low bits of the
    /// register `src` (m64/m128 materialised into `dst` first) to f32 into `dst`, zeroing
    /// dst[255:128] for the 128-bit form. `lanes` = 4 (xmm dst) or 8 (ymm dst).
    VCvtPh2Ps {
        dst: u8,
        src: u8,
        lanes: u8,
    },
    /// VEX memory control for VPERMILPS/PD. SDM Vol 2C §5.2, VPERMILPS/PD.
    VPermilVarM {
        fault: MemoryAccess,
        dst: u8,
        src: u8,
        addr: Val,
        elem: u8,
        bytes: u16,
    },
    /// VEX memory table for VPERM2I128/F128. SDM Vol 2C §5.2, VPERM2I128/F128.
    VPerm2i128M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm: u8,
    },
    /// VEX per-element memory counts. SDM Vol 2C §5.2, VPSLLV/VPSRLV/VPSRAV.
    VShiftVarM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        elem: u8,
        right: bool,
        arith: bool,
        bytes: u16,
    },
    /// F16C memory destination: m64 for xmm source, m128 for ymm source.
    /// SDM Vol 2C §5.2, VCVTPS2PH. Conversion commits no vector register.
    VCvtPs2PhM {
        fault: MemoryAccess,
        addr: Val,
        src: u8,
        lanes: u8,
        rc: u8,
    },
    /// F16C register destination: convert `lanes` f32 values under imm8[2:0] `rc`.
    /// SDM Vol 2C §5.2, VCVTPS2PH; memory destination uses [`IrOp::VCvtPs2PhM`].
    VCvtPs2Ph {
        dst: u8,
        src: u8,
        lanes: u8,
        rc: u8,
    },
    /// VEX.256 width-changing packed convert: the widening forms (`vcvtdq2pd`,
    /// `vcvtps2pd`) read a 128-bit `src` (4 lanes) and write a 256-bit `dst` (4×f64); the
    /// narrowing forms (`vcvtpd2ps`, `vcvtpd2dq`, `vcvttpd2dq`) read a 256-bit `src`
    /// (4×f64) and write a 128-bit `dst`, zeroing dst[255:128]. `src` is a register (a
    /// memory operand is materialised into `dst` by a preceding `VLoad`/`VLoadWide`).
    VPackedCvtWide256 {
        dst: u8,
        src: u8,
        kind: PackedCvtKind,
    },
    // sqrts{s,d}/sqrtp{s,d}: `scalar` = lane 0 only (upper preserved from `a`), else
    // all lanes. `a` is the merge base (dst for SSE, op1 for the 3-operand VEX form) —
    // explicit so a VEX `src` aliasing `dst` isn't clobbered by a pre-copy.
    // Register source.
    VFloatUnary {
        dst: u8,
        a: u8,
        src: u8,
        op: FloatUnOp,
        prec: FPrec,
        scalar: bool,
    },
    /// As [`IrOp::VFloatUnary`] but the source is a memory operand: the packed
    /// forms load 16 bytes and apply the op to every lane (the merge base `a` is unused);
    /// the scalar forms load `prec.bytes()` into lane 0, apply the op there, and keep the
    /// upper lane(s) from the merge base `a`. `a` is read before `dst` is written, so `a`
    /// aliasing `dst` is safe; a fault on the load traps like any vector load. VEX callers
    /// append `VZeroUpper`.
    VFloatUnaryM {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        src_addr: Val,
        op: FloatUnOp,
        prec: FPrec,
        scalar: bool,
    },
    /// 256-bit VEX packed float arithmetic `vadd/sub/mul/div/min/max{ps,pd} ymm, ymm,
    /// ymm`: `dst = op(a, b)` applied independently to each 128-bit half. Always
    /// packed (the scalar forms are 128-bit only). Non-destructive — reads `a` and `b`
    /// before writing `dst`, so a src aliasing `dst` is safe. VEX.256 writes the
    /// WHOLE 256-bit register (both `xmm` low and `ymm_hi`); no upper-zeroing.
    VFloatBin256 {
        dst: u8,
        a: u8,
        b: u8,
        op: FloatBinOp,
        prec: FPrec,
    },
    /// As [`IrOp::VFloatBin256`] but the second source is a 32-byte memory operand `[addr]`
    /// (both 128-bit halves loaded, so a fault reports the exact faulting 16-byte access).
    /// `a` is read before `dst` is written, so `a` aliasing `dst` is safe.
    VFloatBin256M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        op: FloatBinOp,
        prec: FPrec,
    },
    /// 256-bit VEX packed float unary `vsqrt{ps,pd} ymm, ymm/[mem]`: `dst =
    /// op(src)` per lane, each 128-bit half independent. 2-operand (whole `dst` overwritten).
    /// VEX.256 writes the full 256-bit register; no upper-zeroing.
    VFloatUnary256 {
        dst: u8,
        src: u8,
        op: FloatUnOp,
        prec: FPrec,
    },
    /// As [`IrOp::VFloatUnary256`] but the source is a 32-byte memory operand `[addr]`.
    VFloatUnary256M {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        op: FloatUnOp,
        prec: FPrec,
    },
    /// 256-bit VEX packed float↔int convert `vcvtdq2ps`/`vcvtps2dq`/`vcvttps2dq ymm, ymm/
    /// [mem]`: the lane-*preserving* ps↔dq converts (8 dword lanes → 8 lanes),
    /// applied to each 128-bit half independently via the shared [`PackedCvtKind`]. Register
    /// source (a memory operand is materialised into `dst` first by a preceding 32-byte
    /// `VLoad`). VEX.256 writes the full 256-bit register; no upper-zeroing. The
    /// width-*changing* pd converts are 128↔256 cross-lane and stay out of scope (deferred).
    VPackedCvt256 {
        dst: u8,
        src: u8,
        kind: PackedCvtKind,
    },
    /// As [`IrOp::VPackedCvt256`] but the source is a 32-byte memory operand `[addr]` (both
    /// 128-bit halves loaded, so a fault reports the exact faulting 16-byte access).
    VPackedCvt256M {
        fault: MemoryAccess,
        dst: u8,
        addr: Val,
        kind: PackedCvtKind,
    },
    /// 256-bit VEX `vshufps`/`vshufpd ymm, ymm, ymm/[mem], imm8`: the per-128-lane
    /// dword shuffle applied to each 128-bit half independently. Lanes 0,1 of each half come
    /// from `a`, lanes 2,3 from `b`, per a (dword-expanded) selector. `vshufps` uses the SAME
    /// imm8 for both halves (`imm_lo == imm_hi`); `vshufpd`'s imm has distinct bits per half
    /// (imm[1:0] → low half, imm[3:2] → high half), each expanded to the dword form by the
    /// lift. Non-destructive; VEX.256 writes the full 256-bit register (no upper-zeroing).
    VShufps256 {
        dst: u8,
        a: u8,
        b: u8,
        imm_lo: u8,
        imm_hi: u8,
    },
    /// As [`IrOp::VShufps256`] but the second source is a 32-byte memory operand `[addr]`.
    VShufps256M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        imm_lo: u8,
        imm_hi: u8,
    },
    /// 256-bit VEX `vunpck{l,h}p{s,d} ymm, ymm, ymm/[mem]`: per-128-lane float
    /// interleave (`lane` = 4 for ps, 8 for pd; `high` selects unpckh), applied to each
    /// 128-bit half independently. Non-destructive; VEX.256 writes the full 256-bit register.
    VUnpack256 {
        dst: u8,
        a: u8,
        b: u8,
        lane: u8,
        high: bool,
    },
    /// As [`IrOp::VUnpack256`] but the second source is a 32-byte memory operand `[addr]`.
    VUnpack256M {
        fault: MemoryAccess,
        dst: u8,
        a: u8,
        addr: Val,
        lane: u8,
        high: bool,
    },
    // movlhps/movhlps: copy one 64-bit half of `src` into one half of `dst`, the
    // other half of `dst` preserved.
    VMoveHalf {
        dst: u8,
        src: u8,
        dst_high: bool,
        src_high: bool,
    },
    // movhps/movlps load: replace the high/low half of `a` with 8 memory bytes.
    VLoadHalf {
        fault: MemoryAccess,
        dst: u8,
        /// Source 1 or scalar merge base; committed only after the load succeeds.
        a: u8,
        addr: Val,
        high: bool,
    },
    // movhps/movlps store: the high/low 8 bytes of `src` to memory.
    VStoreHalf {
        fault: MemoryAccess,
        addr: Val,
        src: u8,
        high: bool,
    },

    // --- string ops (§10). ---
    // Set/clear the direction flag (std/cld).
    SetDf {
        value: bool,
    },

    /// User-mode image, SDM Vol 2B §4.3 PUSHF (RF/VM cleared in the image).
    PushFlags {
        fault: MemoryAccess,
        size: u8,
        wrap_sp: bool,
    },
    /// CPL 3 restore, SDM Vol 2B §4.3 POPF / Vol 2A §3.2 IRET.
    RestoreFlags {
        src: Val,
        size: u8,
        iret: bool,
    },
    /// Configured visible selector (ModRM encoding), SDM Vol 2B §4.3 MOV.
    ReadSelector {
        dst: Temp,
        segment: u8,
    },
    /// SDM Vol 2A §3.2 IRET, Operation, IA-32e-MODE: NT raises #GP(0)
    /// before any return-frame load, in Long64 and Compat32.
    CheckIretNt,
    /// Flat-model IRET validation, before any state commits. A different selector
    /// or noncanonical long-mode RIP raises #GP.
    CheckIret {
        cs: Val,
        ss: Option<Val>,
        ip: Val,
    },
    /// A decoded form delegated exactly to the embedder (including Real16 ESC gaps).
    Unsupported {
        bytes: [u8; 15],
        len: u8,
    },

    // --- real-mode interrupt-flag + interrupt/exception delivery (§17.6, sub-seam b) ---
    // These are emitted ONLY when lifting under `CpuMode::Real16`; Long64/Compat32 never
    // produce them (so no compiled block ever sees them — they stay interpreter-only,
    // like all of Real16).
    //
    // `cli`/`sti`: set/clear IF; STI arms inhibition only if entry IF=0
    // (SDM Vol 2B §4.3 STI).
    SetIf {
        value: bool,
    },
    // After a successful MOV/POP SS commit, inhibit IRQs through the next instruction
    // (SDM Vol 3A §7.8.3; Vol 2B §4.3 MOV/POP). Does not change IF.
    // Decision-16 §4: an incoming SS shadow is consumed without rearming.
    SetSsShadow,
    // `pushf` (16-bit): push the real-mode FLAGS image (`Flags::to_flags16`, incl. IF)
    // onto SS:SP with a 16-bit SP wrap. May trap on the stack store.
    PushfReal,
    // `popf` (16-bit): pop a 16-bit FLAGS image off SS:SP (16-bit wrap) and restore the
    // modeled flags incl. IF (`Flags::set_flags16`). May trap on the stack load.
    PopfReal,
    // Software interrupt / in-guest exception delivery through the real-mode IVT
    // (§17.6). Pushes FLAGS(2), CS(2), `saved_ip`(2) onto SS:SP (16-bit wraps), clears
    // IF+TF, then loads CS:IP from the IVT (new IP = word at `vector*4`, new CS = word at
    // `vector*4+2`). Ends the block. `saved_ip` is the IP to return to: the *next*
    // instruction for `int n`/`int3` (a trap), the *faulting* instruction for a fault
    // that vectors in-guest (`ud2`→#UD). May trap on the stack store or an unmapped IVT.
    IntGate {
        vector: u8,
        saved_ip: u64,
    },
    // `into` (§17.6): deliver `#OF` (vector 4) through the IVT iff OF is set, else fall
    // through to `next_ip`. Split from `IntGate` because the vector is conditional on a
    // runtime flag. `next_ip` is both the return IP pushed on delivery and the
    // fall-through target when OF is clear.
    IntoGate {
        next_ip: u64,
    },
    // `bound r16, m16&16` (§17.6): array-bounds check. `lower`/`upper` are the two
    // consecutive 16-bit words the memory operand points at (loaded by the preceding
    // `Load` ops; a faulting load already trapped before this op runs); `index` is the
    // register operand. If the signed 16-bit index is below `lower` or above `upper`,
    // deliver `#BR` (vector 5) through the IVT with the *faulting* instruction as the
    // saved IP (a fault — `iret` re-runs the `bound`); otherwise fall through to
    // `next_ip`. Emitted only under Real16 (interpreter-only, like every real-mode op).
    BoundGate {
        index: Val,
        lower: Val,
        upper: Val,
        fault_ip: u64,
        next_ip: u64,
    },
    // 80286 real-mode segment-limit check on an effective-address memory access (§17.6).
    // Unlike the 8086 (which silently wraps the offset at 64 KB), the 286 raises a fault
    // when an access runs past the segment's 0xFFFF byte limit. `offset` is the 16-bit
    // effective offset (pre-segment-base); `size` the access width. If
    // `(offset & 0xFFFF) + size > 0x10000` the access would cross the limit: deliver the
    // fault in-guest through the IVT with `fault_ip` (the faulting instruction — a fault,
    // restartable) as the saved IP. `vector` is the fault vector to raise — `#GP` (13) for
    // every effective-address data operand, including SS-relative (BP-based) ones, which
    // the 80286 corpus captures as #GP, not #SS. Otherwise a no-op (the following
    // `Load`/`Store` runs). Emitted before the access, only under Real16 (interpreter-only).
    SegLimitCheck {
        /// Decision-23 §6: ordinary alias operands gate the low word only.
        alias_low16: bool,
        offset: Val,
        size: u8,
        vector: u8,
        fault_ip: u64,
    },
    // `iret` (16-bit real mode, §17.6): pop IP, CS, FLAGS from SS:SP (16-bit wraps,
    // restoring IF etc. via `set_flags16`), then resume at CS:IP. Ends the block. May
    // trap on the stack loads.
    IretReal,
    // `clc`/`stc`/`cmc` (§17.6): set/clear/complement CF only, no other flag touched.
    // `Some(false)` = `clc`, `Some(true)` = `stc`, `None` = `cmc` (complement). Emitted
    // in every execution mode.
    SetCf {
        value: Option<bool>,
    },
    // Decimal/ASCII adjust of the accumulator (§17.6): `daa`/`das`/`aaa`/`aas`/`aam`/
    // `aad`. Each reads/writes AL (or AX for aam/aad) and sets flags per the 80286.
    // `aam`/`aad` carry the divide/multiply base (usually 10, but any imm8). `aam`
    // divides by zero → `#DE`, so it may end the block by faulting. Interpreter-only.
    Bcd {
        kind: BcdKind,
    },
    // `loop`/`loope`/`loopne`/`jcxz` (§17.6): a CX-driven conditional near branch with a
    // 16-bit IP wrap. `loop*` predecrement CX (16-bit) and branch on CX != 0 (plus the
    // ZF condition for `loope`/`loopne`); `jcxz` branches on CX == 0 without touching CX.
    // Both targets are known at lift time (already 16-bit-masked). Ends the block.
    LoopCx {
        kind: LoopKind,
        taken: u64,
        fallthrough: u64,
    },
    // Far (inter-segment) `jmp` (§17.6): load CS:IP directly. `cs`/`ip` are `Imm` for a
    // direct `ptr16:16` (`EA`) or `Temp`s loaded from an `m16:16` memory operand
    // (`FF /5`). Ends the block; the dispatcher recomputes the fetch address from the new
    // CS:IP. Interpreter-only.
    FarJump {
        cs: Val,
        ip: Val,
    },
    // Far `call` (§17.6): push the current CS then the 16-bit return IP onto SS:SP
    // (16-bit wraps, CS at the higher address), then load CS:IP from `cs`/`ip` (`Imm` for
    // `9A`, loaded `Temp`s for `FF /3`). `ret_ip` is the offset of the next instruction.
    // Ends the block; may trap on a stack store.
    FarCall {
        cs: Val,
        ip: Val,
        ret_ip: u16,
    },
    // Far `ret` / `retf` (§17.6): pop IP then CS off SS:SP (16-bit wraps), then add
    // `pop_extra` to SP (`retf imm16` caller cleanup). Ends the block; may trap on a
    // stack load. Interpreter-only.
    FarRet {
        pop_extra: u16,
    },
    // A movs/stos/scas/cmps/lods, optionally `rep`/`repe`/`repne`. Runs the whole
    // (restartable) loop; updates RSI/RDI/RCX/flags. May trap on a memory access
    // (RIP left on the instruction for retry).
    RepString {
        fault: MemoryAccess,
        op: StrOp,
        elem: u8,
        rep: RepKind,
        /// Address size in bits: 64 (default long mode), or 32 under a `67h`
        /// prefix — ESI/EDI/ECX are used and pointer arithmetic wraps mod 2^32.
        addr_bits: u8,
        /// Base to add to the DS-relative *source* pointer (RSI, i.e. the read
        /// side of movs/lods/cmps). `Imm(0)` for the default `ds:` (base 0);
        /// a `Temp` holding the FS/GS base under a segment override. ES:[RDI]
        /// (stos/scas dest, cmps second operand) is never overridable, so the
        /// destination side always uses base 0.
        seg_base: Val,
    },
    // Real-mode (§17.6) movs/stos/scas/cmps/lods, optionally `rep`/`repe`/`repne`.
    // Separate from [`IrOp::RepString`] because both the source and destination
    // segment bases are non-zero in real mode (`ds<<4` / `es<<4`), whereas the long/
    // compat op hardcodes the ES destination base to 0 and threads only one source
    // base. `ds_base` is the DS-relative *source* base (`selector<<4`, honouring a
    // segment override on the read side of movs/lods/cmps); `es_base` is the ES
    // *destination* base (`es<<4`, never overridable).
    // Interpreter-only (real mode never reaches the JIT); may trap on a memory access.
    RepStringReal {
        op: StrOp,
        elem: u8,
        rep: RepKind,
        /// 16 by default, 32 under 67h (ECX/ESI/EDI, wrapping mod 2^32).
        addr_bits: u8,
        ds_base: Val,
        es_base: Val,
    },
    // `lahf`: load AH from the low byte of the FLAGS image — SF(7) ZF(6) 0(5) AF(4)
    // 0(3) PF(2) 1(1) CF(0). Reads flags, writes AH, modifies no flag. Valid in every
    // mode including 64-bit, and lowered by both engines.
    Lahf,
    // `sahf`: store AH into the low FLAGS byte — sets SF/ZF/AF/PF/CF from AH bits
    // 7/6/4/2/0 (OF, DF, IF and the high byte are untouched). Valid in every mode
    // including 64-bit, and lowered by both engines.
    Sahf,
    // `pusha` (§17.6): push AX, CX, DX, BX, the *original* SP, BP, SI, DI onto SS:SP
    // (16-bit wraps, in that order → DI ends at the lowest address). SP is decremented
    // by 16 total. May trap on a stack store. Interpreter-only.
    PushaReal,
    // `popa` (§17.6): pop DI, SI, BP, (discard SP), BX, DX, CX, AX off SS:SP (16-bit
    // wraps, the inverse order of `pusha`; the saved SP word is skipped, not loaded).
    // SP is incremented by 16 total. May trap on a stack load. Interpreter-only.
    PopaReal,
    // `enter alloc, level` (§17.6): build a nested stack frame. Push BP; for
    // `level & 0x1F` iterations copy the saved frame pointers (the display); push the
    // new frame pointer; set BP to it and subtract `alloc` from SP. All SS-relative
    // with 16-bit wraps. May trap on a stack store. Interpreter-only.
    EnterReal {
        alloc: u16,
        level: u8,
    },

    // --- control flow: each of these ENDS the block ---
    Jump {
        target: Val,
    }, // direct: Imm, indirect: Temp
    Branch {
        cond: Cond,
        taken: u64,
        fallthrough: u64,
    }, // jcc — both targets known
    Call {
        fault: MemoryAccess,
        target: Val,
        return_addr: u64,
        /// Stack-frame width in bytes: 8 in long mode, 4 for a 32-bit push of the
        /// return address (Compat32 default operand size), 2 under a 66h override.
        slot: u8,
        /// Truncate the stack pointer to 32 bits after adjusting it (Compat32: ESP
        /// wraps mod 2^32; the return address stored is already truncated at lift).
        wrap_sp: bool,
    },
    Ret {
        fault: MemoryAccess,
        /// Bytes popped for the return address (8 long, 4 Compat32, 2 under 66h).
        slot: u8,
        /// Extra bytes added to the stack pointer after the pop (`ret imm16`).
        pop_extra: u16,
        /// Truncate the stack pointer and the popped EIP to 32 bits (Compat32).
        wrap_sp: bool,
    },
    /// `syscall`/`sysenter` (long mode) and the i386 `int 0x80` gate both surface
    /// `Exit::Syscall`, but differ in register side effects: the AMD64 `syscall`
    /// instruction latches RCX <- next-instruction RIP and R11 <- RFLAGS (hardware),
    /// while `int 0x80` must NOT touch RCX/R11 (its i386 ABI passes args in
    /// ECX/…). `is_amd64` = true only for the real `syscall` instruction.
    Syscall {
        is_amd64: bool,
    },
    Hlt,
    /// A guest CPU exception raised *by the instruction itself* (not a lift gap and
    /// not a memory fault): `ud2` → `#UD` (vector 6), `int3` → `#BP` (3), `int1` →
    /// `#DB` (1). Ends the block and surfaces `Exit::Exception { vector, addr }`.
    ///
    /// `advance` is the x86 saved-RIP delta, following the fault/trap distinction
    /// (portable — it models the architecture, not the host): a **fault** (`#UD`)
    /// leaves RIP on the instruction (`advance = 0`); a **trap** (`#BP`, `#DB`)
    /// resumes *past* it (`advance = instruction length`). `#DE` (div, vector 0) is a
    /// fault with its own path (`IrOp::Divide`) and does not go through here.
    Trap {
        vector: u8,
        advance: u8,
    },
    /// A port-I/O instruction (`in`/`out`, imm8 or `dx` form) — a trap-out to the
    /// embedder (§5.2), the machine counterpart of MMIO. Ends the block with RIP
    /// *past* the instruction (like `Syscall`), surfacing `Exit::PortIo`. For `out`,
    /// `value` carries the accumulator (`al`/`ax`/`eax`) contents; for `in`, `value`
    /// is unused and the embedder answers by writing the result into the accumulator
    /// via `Vcpu::complete_port_in` (which honours 32-bit-zero / 16/8-bit-merge).
    /// `port` is the 16-bit port (`Imm` for imm8, a `Temp` holding `dx` otherwise);
    /// `size` is the access width (1/2/4). String I/O uses `PortString`.
    PortIo {
        port: Val,
        value: Val,
        size: u8,
        dir_out: bool,
    },
    /// One string port-I/O element (§5.2). SDM Vol 2A §3.3 INS;
    /// Vol 2B §4.3 OUTS/REP. Ends the block at every port handoff.
    PortString {
        elem: u8,
        rep: bool,
        addr_bits: u8,
        base: Val,
        dir_out: bool,
        /// OUTS selected SS for its source (segment-limit fault classification).
        stack: bool,
    },
    // Append guards so ordinary-op dispatch discriminants match the base IR.
    /// Raise #GP(0) before the first access if addr is not aligned to bytes.
    /// SDM Vol 1 §§14.9, 15.7; Vol 2A §2.5 and FXSAVE/FXRSTOR exceptions.
    CheckAlign {
        addr: Val,
        bytes: u8,
    },
    /// Interpreter-only legacy operation; requires authoritative legacy_context.
    Legacy(crate::legacy::LegacyOp),
}

/// Bitwise vector logic op (§3.1 M8).
#[derive(Copy, Clone, Debug)]
pub enum VLogicOp {
    Xor,
    And,
    Or,
    Andn,
}

/// Masked EVEX unary lane function for [`IrOp::VpUnaryLane`]. The `u8`
/// discriminant is the wire value the JIT helper passes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VpUnaryOp {
    /// `vplzcnt{d,q}` — leading-zero count within the element width.
    Lzcnt = 0,
    /// `vprol{d,q}` — rotate-left each lane by the immediate.
    Rol = 1,
    /// `vpconflict{d,q}` — `dst[i]` = bitmask of lower lanes `j<i` equal to lane `i`.
    Conflict = 2,
}

impl VpUnaryOp {
    /// Reconstruct from the JIT helper's `u8` wire value.
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => VpUnaryOp::Lzcnt,
            1 => VpUnaryOp::Rol,
            _ => VpUnaryOp::Conflict,
        }
    }
}

/// Bitwise op for the opmask logical family `k{or,and,andn,xor,xnor}{b,w,d,q}`. Distinct
/// from [`VLogicOp`] because opmasks add `Xnor` (glibc uses `kxnor k,k,k` as an all-ones
/// idiom) and never carry `Andn`'s vector width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VKLogicOp {
    Or,
    And,
    Andn,
    Xor,
    Xnor,
}

/// Bit-scan family. `Bsf`/`Bsr` are the SSE-era scans (only ZF defined,
/// destination preserved on a zero source); `Tzcnt`/`Lzcnt` are the BMI1/v3 counts,
/// defined on zero (= operand bit-width) and setting ZF (result==0) + CF (src==0).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BitScanOp {
    Bsf,
    Bsr,
    Tzcnt,
    Lzcnt,
}

/// BMI1/BMI2 single-destination bit op. One `IrOp::Bmi` carries the
/// variant + `size`; each computes its result and flags per Intel. `a` is the primary
/// source, `b` the secondary (control/mask; ignored by the unary bls* ops). `pdep`/
/// `pext` (need a helper — no native Cranelift op) and `mulx` (two destinations) are
/// handled separately, not here.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BmiOp {
    /// `andn`: `~a & b`. SF/ZF per result, CF=OF=0.
    Andn,
    /// `blsi`: `a & -a` (isolate lowest set bit). CF = (a != 0).
    Blsi,
    /// `blsr`: `a & (a - 1)` (clear lowest set bit). CF = (a == 0).
    Blsr,
    /// `blsmsk`: `a ^ (a - 1)` (mask up to lowest set bit). CF = (a == 0).
    Blsmsk,
    /// `bextr`: extract `b[15:8]` bits of `a` starting at bit `b[7:0]`. ZF per result.
    Bextr,
    /// `bzhi`: zero bits of `a` from index `b[7:0]` up. CF = (index > width-1).
    Bzhi,
    /// `pdep`: deposit the contiguous low bits of `a` into the positions set in mask
    /// `b`. Sets NO flags.
    Pdep,
    /// `pext`: extract the bits of `a` at the positions set in mask `b`, packed low.
    /// Sets NO flags.
    Pext,
}

impl BmiOp {
    /// `pdep`/`pext` leave the flags untouched; the rest set CF/ZF/SF (OF=0).
    pub fn writes_flags(self) -> bool {
        !matches!(self, BmiOp::Pdep | BmiOp::Pext)
    }
}

/// One 64-bit packed lane. Integer families share their SSE primitives.
/// SDM Vol 1 §9.2–9.4, §11.4; Vol 2B §4.3 (packed integer instructions).
#[derive(Copy, Clone, Debug)]
pub enum MmxOp {
    Packed { lane: u8, op: PackedBinOp },
    Logic(VLogicOp),
    Shift { lane: u8, right: bool, arith: bool },
    Unpack { lane: u8, high: bool },
    Pack { from: u8, signed: bool },
    Madd { unsigned: bool },
    Horizontal(HIntOp),
    Abs { lane: u8 },
    Sign { lane: u8 },
    ShuffleBytes,
    ShuffleWords(u8),
    Align(u8),
    Insert(u8),
    Extract(u8),
    Mask,
}

/// Packed integer arithmetic op (§3.1 M8).
#[derive(Copy, Clone, Debug)]
pub enum PackedBinOp {
    Add,
    Sub,
    CmpEq,
    /// `pcmpgt*` — signed greater-than (per lane, all-ones / zero).
    CmpGt,
    MinU,
    MaxU,
    MinS,
    MaxS,
    /// `pmullw` — per-lane low 16 bits of the 16×16 product.
    MulLo16,
    /// `pmulhuw` — per-lane high 16 bits of the unsigned 16×16 product.
    MulHiU16,
    /// `pmulhw` — per-lane high 16 bits of the signed 16×16 product.
    MulHiS16,
    /// `pmulld` — per-lane low 32 bits of the 32×32 product.
    MulLo32,
    /// `vpmullq` (AVX-512DQ) — per-lane low 64 bits of the 64×64 product.
    MulLo64,
    /// `pmuludq`/`vpmuludq` — unsigned 32×32→64 product of each 64-bit lane's low
    /// dword; result is the full 64-bit product.
    MulU32,
    /// `pmuldq`/`vpmuldq` (SSE4.1/AVX-512) — signed 32×32→64 product of each 64-bit
    /// lane's low dword, sign-extended before multiply; full 64-bit product.
    MulS32,
    /// `paddsb`/`paddsw` — per-lane signed saturating add.
    AddSatS,
    /// `paddusb`/`paddusw` — per-lane unsigned saturating add.
    AddSatU,
    /// `psubsb`/`psubsw` — per-lane signed saturating subtract.
    SubSatS,
    /// `psubusb`/`psubusw` — per-lane unsigned saturating subtract.
    SubSatU,
    /// `pavgb`/`pavgw` — per-lane unsigned rounding average `(a + b + 1) >> 1`.
    AvgU,
    /// `pmulhrsw`/`vpmulhrsw` (SSSE3) — per signed 16-bit lane, the rounded high
    /// word of the product: `dst.word = (((a*b) >> 14) + 1) >> 1` (bits [16:1] of the
    /// signed 32-bit product, rounded). Lane width is always 2.
    MulHiRoundedS16,
}

/// Bit-test operation (`bt`/`bts`/`btr`/`btc`).
#[derive(Copy, Clone, Debug)]
pub enum BtOp {
    /// `bt` — test only.
    Test,
    /// `bts` — set the bit.
    Set,
    /// `btr` — clear the bit.
    Reset,
    /// `btc` — toggle the bit.
    Complement,
}

/// Atomic read-modify-write operation (§8.2.3). `Xchg` ignores the current value
/// (unconditional store); the rest combine it with the source.
#[derive(Copy, Clone, Debug)]
pub enum RmwOp {
    Add,
    Sub,
    /// Reverse subtract: `new = src - old`. Used for atomic `lock neg` (`src = 0`);
    /// no host has a native reverse-subtract atomic, so both backends emit a CAS
    /// loop for it.
    Rsub,
    And,
    Or,
    Xor,
    Xchg,
}

/// AES-NI round variant for [`IrOp::VAes`] / [`IrOp::VAesM`]. The `u8`
/// discriminant is the wire value passed to the JIT helper.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AesOp {
    /// `aesenc`: MixColumns(ShiftRows(SubBytes(state))) XOR rk.
    Enc = 0,
    /// `aesdec`: InvMixColumns(InvShiftRows(InvSubBytes(state))) XOR rk.
    Dec = 1,
    /// `aesenclast`: ShiftRows(SubBytes(state)) XOR rk.
    EncLast = 2,
    /// `aesdeclast`: InvShiftRows(InvSubBytes(state)) XOR rk.
    DecLast = 3,
}

impl AesOp {
    /// Reconstruct from the JIT-helper wire value.
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => AesOp::Enc,
            1 => AesOp::Dec,
            2 => AesOp::EncLast,
            _ => AesOp::DecLast,
        }
    }
    /// Apply the round: `f(state, rk)` on the raw 128-bit xmm patterns.
    pub fn apply(self, state: u128, rk: u128) -> u128 {
        match self {
            AesOp::Enc => crate::aes::aes_enc(state, rk),
            AesOp::Dec => crate::aes::aes_dec(state, rk),
            AesOp::EncLast => crate::aes::aes_enc_last(state, rk),
            AesOp::DecLast => crate::aes::aes_dec_last(state, rk),
        }
    }
}

/// SHA-NI variant for [`IrOp::VSha`] / [`IrOp::VShaM`]. The `u8`
/// discriminant is the wire value passed to the JIT helper.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShaOp {
    /// `sha256rnds2 dst, src, <xmm0>` — two SHA-256 rounds (xmm0 = W+K, implicit).
    Sha256Rnds2 = 0,
    /// `sha256msg1 dst, src`.
    Sha256Msg1 = 1,
    /// `sha256msg2 dst, src`.
    Sha256Msg2 = 2,
    /// `sha1rnds4 dst, src, imm8` — four SHA-1 rounds (imm8[1:0] selects f/K).
    Sha1Rnds4 = 3,
    /// `sha1nexte dst, src`.
    Sha1NextE = 4,
    /// `sha1msg1 dst, src`.
    Sha1Msg1 = 5,
    /// `sha1msg2 dst, src`.
    Sha1Msg2 = 6,
}

impl ShaOp {
    /// Reconstruct from the JIT-helper wire value.
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => ShaOp::Sha256Rnds2,
            1 => ShaOp::Sha256Msg1,
            2 => ShaOp::Sha256Msg2,
            3 => ShaOp::Sha1Rnds4,
            4 => ShaOp::Sha1NextE,
            5 => ShaOp::Sha1Msg1,
            _ => ShaOp::Sha1Msg2,
        }
    }

    /// Apply the op on the raw 128-bit xmm patterns. `a` = op1 (dst), `b` = op2,
    /// `xmm0` = the implicit W+K operand (only used by `sha256rnds2`), `imm` = the
    /// `sha1rnds4` immediate (ignored by the others).
    pub fn apply(self, a: u128, b: u128, xmm0: u128, imm: u8) -> u128 {
        match self {
            ShaOp::Sha256Rnds2 => crate::sha::sha256rnds2(a, b, xmm0),
            ShaOp::Sha256Msg1 => crate::sha::sha256msg1(a, b),
            ShaOp::Sha256Msg2 => crate::sha::sha256msg2(a, b),
            ShaOp::Sha1Rnds4 => crate::sha::sha1rnds4(a, b, imm),
            ShaOp::Sha1NextE => crate::sha::sha1nexte(a, b),
            ShaOp::Sha1Msg1 => crate::sha::sha1msg1(a, b),
            ShaOp::Sha1Msg2 => crate::sha::sha1msg2(a, b),
        }
    }
}

/// GFNI variant for [`IrOp::VGfni`] / [`IrOp::VGfniM`]. The `u8`
/// discriminant is the wire value passed to the JIT helper.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GfniOp {
    /// `gf2p8mulb`: per-byte GF(2^8) multiply mod 0x11B (ignores `imm`).
    Mulb = 0,
    /// `gf2p8affineqb`: per-byte affine transform (8x8 matrix from `b`) XOR `imm`.
    AffineQb = 1,
    /// `gf2p8affineinvqb`: `AffineQb` after mapping the input byte through the
    /// GF(2^8) multiplicative inverse.
    AffineInvQb = 2,
}

impl GfniOp {
    /// Reconstruct from the JIT-helper wire value.
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => GfniOp::Mulb,
            1 => GfniOp::AffineQb,
            _ => GfniOp::AffineInvQb,
        }
    }
    /// Apply the op on the raw 128-bit xmm patterns. `a` = op1 (affine input / left
    /// multiplicand), `b` = op2 (affine matrix / right multiplicand), `imm` = affine
    /// constant (ignored by `Mulb`).
    pub fn apply(self, a: u128, b: u128, imm: u8) -> u128 {
        match self {
            GfniOp::Mulb => crate::gfni::gf2p8mulb(a, b),
            GfniOp::AffineQb => crate::gfni::gf2p8affineqb(a, b, imm),
            GfniOp::AffineInvQb => crate::gfni::gf2p8affineinvqb(a, b, imm),
        }
    }
}

/// Floating-point element width for scalar/packed SSE float ops (§3.1 M8).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FPrec {
    /// 32-bit `f32` (`*ss`/`*ps`).
    F32,
    /// 64-bit `f64` (`*sd`/`*pd`).
    F64,
}

impl FPrec {
    /// Byte width of one lane.
    pub fn bytes(self) -> u8 {
        match self {
            FPrec::F32 => 4,
            FPrec::F64 => 8,
        }
    }
}

/// Scalar/packed floating-point arithmetic op (§3.1 M8). `Min`/`Max` use x86 SSE
/// semantics: on a NaN operand or equal values, the second operand wins.
#[derive(Copy, Clone, Debug)]
pub enum FloatBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

/// Scalar/packed floating-point unary op (§3.1 M8).
///
/// `Rsqrt`/`Rcp` are single-precision only — there are no `rsqrtpd`/`rcppd`
/// encodings. On real hardware `rsqrtss`/`rsqrtps`/`rcpss`/`rcpps` return an
/// **implementation-defined ~11–12-bit approximation** whose low mantissa bits are not
/// specified, so a bit-exact match against a host CPU is impossible. We therefore implement
/// the **exact IEEE reciprocal** (`1.0/x` and `1.0/sqrt(x)`) in both the interpreter and the
/// JIT. Per the Intel SDM the guaranteed relative error of the hardware estimate is
/// `|approx − exact| / |exact| <= 1.5 * 2^-12 (~3.66e-4)` (SDM Vol 2B §4.3 RCPPS/RSQRTPS); our exact result trivially lies
/// inside that bound of the true reciprocal, so we validate against it with a tolerance test
/// rather than a bit-exact native oracle.
#[derive(Copy, Clone, Debug)]
pub enum FloatUnOp {
    Sqrt,
    /// Reciprocal square root `1.0/sqrt(x)` (single-precision only; exact IEEE, see above).
    Rsqrt,
    /// Reciprocal `1.0/x` (single-precision only; exact IEEE, see above).
    Rcp,
}

/// SSE3 lane-combining packed-float op: the two-source operations that mix
/// adjacent/paired lanes rather than operating lane-wise. All are packed-only (no scalar
/// form) and come in F32/F64 precisions.
#[derive(Copy, Clone, Debug)]
pub enum HFloatOp {
    /// `haddp{s,d}`: adjacent-pair horizontal add. Result lanes are
    /// `[a0+a1, a2+a3, b0+b1, b2+b3]` (F32) / `[a0+a1, b0+b1]` (F64).
    HAdd,
    /// `hsubp{s,d}`: adjacent-pair horizontal subtract (`a0-a1`, …).
    HSub,
    /// `addsubp{s,d}`: subtract in even lanes, add in odd lanes
    /// (`[a0-b0, a1+b1, a2-b2, a3+b3]`).
    AddSub,
}

/// SSSE3 packed-integer horizontal op: `ph{add,sub}{w,d,sw}`. Like [`HFloatOp`]
/// but on 16-/32-bit integer lanes; combine adjacent pairs within each source. The `Sw`
/// (`phaddsw`/`phsubsw`) variants signed-saturate each 16-bit result. The `Sad` variant is
/// not horizontal but shares this op's operand shape (packed, 2-op SSE / 3-op VEX, reg or
/// m128) so it reuses the same [`IrOp::VHInt`]/[`IrOp::VHIntM`] path.
#[derive(Copy, Clone, Debug)]
pub enum HIntOp {
    /// `phaddw`: adjacent-pair add of the eight 16-bit lanes → `[a0+a1, .., b6+b7]`.
    AddW,
    /// `phaddd`: adjacent-pair add of the four 32-bit lanes → `[a0+a1, a2+a3, b0+b1, b2+b3]`.
    AddD,
    /// `phaddsw`: adjacent-pair signed-saturating add of the eight 16-bit lanes.
    AddSw,
    /// `phsubw`: adjacent-pair subtract (`a0-a1`, …) of the eight 16-bit lanes.
    SubW,
    /// `phsubd`: adjacent-pair subtract of the four 32-bit lanes.
    SubD,
    /// `phsubsw`: adjacent-pair signed-saturating subtract of the eight 16-bit lanes.
    SubSw,
    /// `psadbw`: per 64-bit half, `sum(abs(a.byte[i] - b.byte[i]))` for the
    /// eight unsigned bytes, stored in the low 16 bits of that half (bits 63:16 zeroed).
    Sad,
}

/// Packed SIMD float↔int conversion (SSE2/AVX `cvt*p*`). Each variant fixes
/// the source/destination lane types, count, and rounding. Invalid float-to-integer
/// results return the integer indefinite (`0x8000_0000`) per lane after rounding
/// (SDM Vol 2A §3.3, CVTPS2DQ/CVTPD2DQ and CVTT forms).
#[derive(Copy, Clone, Debug)]
pub enum PackedCvtKind {
    /// `cvtdq2ps`: i32×4 → f32×4.
    Dq2Ps,
    /// `cvtps2dq`: f32×4 → i32×4, round according to MXCSR.RC.
    Ps2Dq,
    /// `cvttps2dq`: f32×4 → i32×4, truncate toward zero.
    Tps2Dq,
    /// `cvtdq2pd`: i32×2 (low 64) → f64×2.
    Dq2Pd,
    /// `cvtps2pd`: f32×2 (low 64) → f64×2.
    Ps2Pd,
    /// `cvtpd2ps`: f64×2 → f32×2 (low 64), high 64 zeroed.
    Pd2Ps,
    /// `cvtpd2dq`: f64×2 → i32×2 (low 64), round according to MXCSR.RC; high 64 zeroed.
    Pd2Dq,
    /// `cvttpd2dq`: f64×2 → i32×2 (low 64), truncate; high 64 zeroed.
    Tpd2Dq,
}

impl PackedCvtKind {
    /// Bytes read from a memory source: the pd-widening forms take m64, the rest m128.
    pub fn mem_bytes(self) -> u8 {
        match self {
            PackedCvtKind::Dq2Pd | PackedCvtKind::Ps2Pd => 8,
            _ => 16,
        }
    }
}

/// String operation (§10).
#[derive(Copy, Clone, Debug)]
pub enum StrOp {
    Movs,
    Stos,
    Scas,
    Cmps,
    Lods,
    /// INS restart metadata; execution uses `IrOp::PortString`.
    Ins,
    /// OUTS restart metadata; execution uses `IrOp::PortString`.
    Outs,
}

/// Repeat prefix on a string op (§10).
#[derive(Copy, Clone, Debug)]
pub enum RepKind {
    None,
    Rep,
    Repe,
    Repne,
}

/// Decimal/ASCII accumulator adjust (§17.6). `aam`/`aad` carry the base byte from the
/// instruction's immediate (10 for the plain `D4 0A`/`D5 0A` encodings, any imm8
/// otherwise). Interpreter-only — the JIT never lifts real mode.
#[derive(Copy, Clone, Debug)]
pub enum BcdKind {
    Daa,
    Das,
    Aaa,
    Aas,
    Aam(u8),
    Aad(u8),
}

/// A CX-driven near branch (§17.6): the `loop`/`loope`/`loopne`/`jcxz` family.
#[derive(Copy, Clone, Debug)]
pub enum LoopKind {
    /// `loop`: predecrement CX, branch if CX != 0.
    Loop,
    /// `loope`/`loopz`: predecrement CX, branch if CX != 0 and ZF.
    Loope,
    /// `loopne`/`loopnz`: predecrement CX, branch if CX != 0 and not ZF.
    Loopne,
    /// `jcxz`: branch if CX == 0 (CX is not modified).
    Jcxz,
}

impl IrOp {
    /// Compile-time access metadata; non-memory operations have no fault class.
    pub fn memory_access(&self) -> MemoryAccess {
        match self {
            Self::Load { fault, .. } => *fault,
            Self::Store { fault, .. } => *fault,
            Self::X87 { fault, .. } => *fault,
            Self::FxState { fault, .. } | Self::XState { fault, .. } => *fault,
            Self::AtomicRmw { fault, .. } => *fault,
            Self::AtomicCas { fault, .. } => *fault,
            Self::AtomicCasPair { fault, .. } => *fault,
            Self::VLoad { fault, .. } => *fault,
            Self::VStore { fault, .. } => *fault,
            Self::VPackedBinM { fault, .. } => *fault,
            Self::VLogicM { fault, .. } => *fault,
            Self::VBlendWM { fault, .. } => *fault,
            Self::VFmaM { fault, .. } => *fault,
            Self::VAesM { fault, .. } => *fault,
            Self::VAesImcM { fault, .. } => *fault,
            Self::VAesKeygenM { fault, .. } => *fault,
            Self::VShaM { fault, .. } => *fault,
            Self::VGfniM { fault, .. } => *fault,
            Self::VPclmulM { fault, .. } => *fault,
            Self::VPsignM { fault, .. } => *fault,
            Self::VPackWideM { fault, .. } => *fault,
            Self::VPMaddM { fault, .. } => *fault,
            Self::VShuffle16M { fault, .. } => *fault,
            Self::VShufpsM { fault, .. } => *fault,
            Self::VPshufbM { fault, .. } => *fault,
            Self::VAlignrM { fault, .. } => *fault,
            Self::VUnpackLowM { fault, .. } => *fault,
            Self::VLoadWide { fault, .. } => *fault,
            Self::VStoreWide { fault, .. } => *fault,
            Self::VMaskLoadMem { fault, .. } => *fault,
            Self::VMaskStoreMem { fault, .. } => *fault,
            Self::VGather { fault, .. } => *fault,
            Self::VVecMaskLoadMem { fault, .. } => *fault,
            Self::VVecMaskStoreMem { fault, .. } => *fault,
            Self::VLogic256M { fault, .. } => *fault,
            Self::VLogicWideM { fault, .. } => *fault,
            Self::VPopcntM { fault, .. } => *fault,
            Self::VExtractLaneWideM { fault, .. } => *fault,
            Self::VPcmpStrM { fault, .. } => *fault,
            Self::VPcmpStrMaskM { fault, .. } => *fault,
            Self::VInsertPsM { fault, .. } => *fault,
            Self::VInsertPsM3 { fault, .. } => *fault,
            Self::VDppsM { fault, .. } => *fault,
            Self::VPMovExtendM { fault, .. } => *fault,
            Self::VPBlendVM { fault, .. } => *fault,
            Self::VPBlendVXM { fault, .. } => *fault,
            Self::VBlendIM { fault, .. } => *fault,
            Self::VDppdM { fault, .. } => *fault,
            Self::VDp3M { fault, .. } => *fault,
            Self::VPRoundM { fault, .. } => *fault,
            Self::VShiftRegM { fault, .. } => *fault,
            Self::VGf2p8M { fault, .. } => *fault,
            Self::VPTernlogM { fault, .. } => *fault,
            Self::VPackedBin256M { fault, .. } => *fault,
            Self::VPackedWideM { fault, .. } => *fault,
            Self::VBroadcastM { fault, .. } => *fault,
            Self::VBroadcastLaneM { fault, .. } => *fault,
            Self::VPCmpToMaskM { fault, .. } => *fault,
            Self::VPTestToMaskM { fault, .. } => *fault,
            Self::VPmovNarrowMem { fault, .. } => *fault,
            Self::VPermT2M { fault, .. } => *fault,
            Self::VPerm1M { fault, .. } => *fault,
            Self::VInsert128M { fault, .. } => *fault,
            Self::VPshufb256M { fault, .. } => *fault,
            Self::VPermilVarM { fault, .. } => *fault,
            Self::VPerm2i128M { fault, .. } => *fault,
            Self::VShiftVarM { fault, .. } => *fault,
            Self::VCvtPs2PhM { fault, .. } => *fault,
            Self::VPtestM { fault, .. } => *fault,
            Self::VFloatBinM { fault, .. } => *fault,
            Self::VHFloatM { fault, .. } => *fault,
            Self::VHIntM { fault, .. } => *fault,
            Self::VFloatCmpMaskM { fault, .. } => *fault,
            Self::VFloatCmpMask256M { fault, .. } => *fault,
            Self::VMpsadbwM { fault, .. } => *fault,
            Self::VFloatUnaryM { fault, .. } => *fault,
            Self::VFloatBin256M { fault, .. } => *fault,
            Self::VFloatUnary256M { fault, .. } => *fault,
            Self::VPackedCvt256M { fault, .. } => *fault,
            Self::VShufps256M { fault, .. } => *fault,
            Self::VUnpack256M { fault, .. } => *fault,
            Self::VLoadHalf { fault, .. } => *fault,
            Self::VStoreHalf { fault, .. } => *fault,
            Self::RepString { fault, .. } => *fault,
            Self::PushFlags { fault, .. } => *fault,
            Self::Call { fault, .. } => *fault,
            Self::Ret { fault, .. } => *fault,
            _ => MemoryAccess::default(),
        }
    }
    pub(crate) fn set_memory_access(&mut self, value: MemoryAccess) {
        match self {
            Self::Load { fault, .. } => *fault = value,
            Self::Store { fault, .. } => *fault = value,
            Self::X87 { fault, .. } => *fault = value,
            Self::FxState { fault, .. } | Self::XState { fault, .. } => *fault = value,
            Self::AtomicRmw { fault, .. } => *fault = value,
            Self::AtomicCas { fault, .. } => *fault = value,
            Self::AtomicCasPair { fault, .. } => *fault = value,
            Self::VLoad { fault, .. } => *fault = value,
            Self::VStore { fault, .. } => *fault = value,
            Self::VPackedBinM { fault, .. } => *fault = value,
            Self::VLogicM { fault, .. } => *fault = value,
            Self::VBlendWM { fault, .. } => *fault = value,
            Self::VFmaM { fault, .. } => *fault = value,
            Self::VAesM { fault, .. } => *fault = value,
            Self::VAesImcM { fault, .. } => *fault = value,
            Self::VAesKeygenM { fault, .. } => *fault = value,
            Self::VShaM { fault, .. } => *fault = value,
            Self::VGfniM { fault, .. } => *fault = value,
            Self::VPclmulM { fault, .. } => *fault = value,
            Self::VPsignM { fault, .. } => *fault = value,
            Self::VPackWideM { fault, .. } => *fault = value,
            Self::VPMaddM { fault, .. } => *fault = value,
            Self::VShuffle16M { fault, .. } => *fault = value,
            Self::VShufpsM { fault, .. } => *fault = value,
            Self::VPshufbM { fault, .. } => *fault = value,
            Self::VAlignrM { fault, .. } => *fault = value,
            Self::VUnpackLowM { fault, .. } => *fault = value,
            Self::VLoadWide { fault, .. } => *fault = value,
            Self::VStoreWide { fault, .. } => *fault = value,
            Self::VMaskLoadMem { fault, .. } => *fault = value,
            Self::VMaskStoreMem { fault, .. } => *fault = value,
            Self::VGather { fault, .. } => *fault = value,
            Self::VVecMaskLoadMem { fault, .. } => *fault = value,
            Self::VVecMaskStoreMem { fault, .. } => *fault = value,
            Self::VLogic256M { fault, .. } => *fault = value,
            Self::VLogicWideM { fault, .. } => *fault = value,
            Self::VPopcntM { fault, .. } => *fault = value,
            Self::VExtractLaneWideM { fault, .. } => *fault = value,
            Self::VPcmpStrM { fault, .. } => *fault = value,
            Self::VPcmpStrMaskM { fault, .. } => *fault = value,
            Self::VInsertPsM { fault, .. } => *fault = value,
            Self::VInsertPsM3 { fault, .. } => *fault = value,
            Self::VDppsM { fault, .. } => *fault = value,
            Self::VPMovExtendM { fault, .. } => *fault = value,
            Self::VPBlendVM { fault, .. } => *fault = value,
            Self::VPBlendVXM { fault, .. } => *fault = value,
            Self::VBlendIM { fault, .. } => *fault = value,
            Self::VDppdM { fault, .. } => *fault = value,
            Self::VDp3M { fault, .. } => *fault = value,
            Self::VPRoundM { fault, .. } => *fault = value,
            Self::VShiftRegM { fault, .. } => *fault = value,
            Self::VGf2p8M { fault, .. } => *fault = value,
            Self::VPTernlogM { fault, .. } => *fault = value,
            Self::VPackedBin256M { fault, .. } => *fault = value,
            Self::VPackedWideM { fault, .. } => *fault = value,
            Self::VBroadcastM { fault, .. } => *fault = value,
            Self::VBroadcastLaneM { fault, .. } => *fault = value,
            Self::VPCmpToMaskM { fault, .. } => *fault = value,
            Self::VPTestToMaskM { fault, .. } => *fault = value,
            Self::VPmovNarrowMem { fault, .. } => *fault = value,
            Self::VPermT2M { fault, .. } => *fault = value,
            Self::VPerm1M { fault, .. } => *fault = value,
            Self::VInsert128M { fault, .. } => *fault = value,
            Self::VPshufb256M { fault, .. } => *fault = value,
            Self::VPermilVarM { fault, .. } => *fault = value,
            Self::VPerm2i128M { fault, .. } => *fault = value,
            Self::VShiftVarM { fault, .. } => *fault = value,
            Self::VCvtPs2PhM { fault, .. } => *fault = value,
            Self::VPtestM { fault, .. } => *fault = value,
            Self::VFloatBinM { fault, .. } => *fault = value,
            Self::VHFloatM { fault, .. } => *fault = value,
            Self::VHIntM { fault, .. } => *fault = value,
            Self::VFloatCmpMaskM { fault, .. } => *fault = value,
            Self::VFloatCmpMask256M { fault, .. } => *fault = value,
            Self::VMpsadbwM { fault, .. } => *fault = value,
            Self::VFloatUnaryM { fault, .. } => *fault = value,
            Self::VFloatBin256M { fault, .. } => *fault = value,
            Self::VFloatUnary256M { fault, .. } => *fault = value,
            Self::VPackedCvt256M { fault, .. } => *fault = value,
            Self::VShufps256M { fault, .. } => *fault = value,
            Self::VUnpack256M { fault, .. } => *fault = value,
            Self::VLoadHalf { fault, .. } => *fault = value,
            Self::VStoreHalf { fault, .. } => *fault = value,
            Self::RepString { fault, .. } => *fault = value,
            Self::PushFlags { fault, .. } => *fault = value,
            Self::Call { fault, .. } => *fault = value,
            Self::Ret { fault, .. } => *fault = value,
            _ => {}
        }
    }
}

/// A lifted basic block, keyed by guest start address in the cache (§6.3).
// Keep the Application layout when MachineContext grows: Rust's default layout
// moves every hot scalar field when the optional context reaches eight bytes.
#[repr(C)]
#[derive(Clone)]
pub struct IrBlock {
    pub ops: Vec<IrOp>,
    pub guest_start: u64,
    /// Number of temporaries allocated (backend reserves this many slots).
    pub temp_count: u32,
    /// Guest bytes covered by the block (for SMC invalidation).
    pub guest_len: u32,
    /// x86 instruction count (for budget/stats).
    pub icount: u32,
    /// Application decode mode. With `legacy_context`, this is compatibility
    /// metadata, never a legacy regime or stack-size input.
    pub mode: crate::CpuMode,
    /// Authoritative legacy context; application lifting always leaves this absent.
    pub legacy_context: Option<crate::legacy::MachineContext>,
    /// Whether the last transfer has a lift-time target or is a near RET
    /// (`vm/legacy/links.rs`, `link_exit`), recorded when the Machine dispatcher
    /// publishes the block. Only the cost of consulting its successor links
    /// reads it (xj-to9.27, xj-to9.30); a block that leaves it `false` takes
    /// the full lookup after it.
    /// Segmented far transfers carry the hint for compiled admission, while
    /// their context change suppresses interpreted links (decision-34 §7).
    pub link_exit: bool,
}

impl core::fmt::Debug for IrBlock {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IrBlock")
            .field("mode", &self.mode)
            .field("guest_start", &self.guest_start)
            .field("ops", &self.ops)
            .field("temp_count", &self.temp_count)
            .field("guest_len", &self.guest_len)
            .field("icount", &self.icount)
            .field("legacy_context", &self.legacy_context)
            .finish()
    }
}

impl IrBlock {
    /// Whether the block's last transfer has a lift-time target: a
    /// conditional branch, a CX or ECX loop, or a jump to an immediate other
    /// than the block's sequential end. A block cut at the lifter's length,
    /// page or instruction-class bound continues there; its successor lookup
    /// is amortised over the whole block and is not worth a link.
    pub fn ends_direct(&self) -> bool {
        for op in self.ops.iter().rev() {
            match op {
                IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk) => {}
                IrOp::Branch { .. }
                | IrOp::LoopCx { .. }
                | IrOp::Legacy(crate::legacy::LegacyOp::Loop { .. }) => return true,
                IrOp::Jump {
                    target: Val::Imm(target),
                } => return *target != self.next_ip(),
                _ => return false,
            }
        }
        false
    }

    /// Sequential successor, distinct from the byte span used for invalidation.
    pub fn next_ip(&self) -> u64 {
        let end = self.guest_start.wrapping_add(u64::from(self.guest_len));
        // SDM Vol 1 §3.5; Vol 3B §23.1: real-mode IP advances in 16 bits.
        if self.mode == crate::CpuMode::Real16 {
            crate::lift::mask_pc(end, self.mode)
        } else {
            end
        }
    }
}

/// Bounds on how large a superblock region may grow (§12 M5-T3). Region formation
/// stops when either is reached, keeping compile time and code size bounded.
#[derive(Copy, Clone, Debug)]
pub struct RegionCaps {
    pub max_blocks: usize,
    pub max_icount: u32,
}

/// A superblock: a sequence of basic blocks compiled into one function (§12 M5-T3).
/// `blocks[0]` starts at `entry`; the region's internal control flow connects the
/// rest. Sub-blocks may be non-contiguous, so SMC invalidation uses [`Self::spans`].
#[derive(Clone, Debug)]
pub struct IrRegion {
    pub entry: u64,
    pub blocks: Vec<IrBlock>,
    /// Whether the region contains a back-edge (a loop). Only loop regions amortize
    /// their (heavier) compile over many iterations, so the dispatcher forms a
    /// region only when this holds; loop-free code stays single-block (§12 M5-T3f).
    pub has_loop: bool,
}

impl IrRegion {
    /// Guest byte ranges the region covers (one per sub-block) — for SMC.
    pub fn spans(&self) -> Vec<(u64, u32)> {
        self.blocks
            .iter()
            .map(|b| (b.guest_start, b.guest_len))
            .collect()
    }
}

/// Monotonic per-block temporary allocator (§7.2).
pub struct TempGen(u32);

impl TempGen {
    pub fn new() -> Self {
        TempGen(0)
    }
    /// Continue a lift that has already allocated `count` temporaries.
    pub(crate) fn starting_at(count: u32) -> Self {
        TempGen(count)
    }
    pub fn fresh(&mut self) -> Temp {
        let t = self.0;
        self.0 += 1;
        t
    }
    pub fn count(&self) -> u32 {
        self.0
    }
}

impl Default for TempGen {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod memory_layout_tests {
    #[test]
    fn memory_access_metadata_uses_existing_ir_padding() {
        assert_eq!(std::mem::size_of::<super::IrOp>(), 72);
        assert_eq!(std::mem::size_of::<super::MemoryAccess>(), 2);
    }
}
