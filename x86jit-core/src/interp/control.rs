//! Extracted `interpret_block` dispatch arm bodies (control); see `super`.

use super::*;
use crate::ir::*;

// Keep the default Real16 IR independent of per-vCPU policy. EM must win
// before effective-address checks, and an absent FPU must not report stale ES.
#[inline(never)]
pub(super) fn real16_x87_gate<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    ir: &IrBlock,
    start: usize,
    ip: u64,
) -> Option<WalkResult> {
    if !ir.ops[start + 1..]
        .iter()
        .take_while(|op| !matches!(op, IrOp::InsnStart { .. }))
        .any(|op| {
            matches!(
                op,
                IrOp::X87 { .. } | IrOp::IntGate { vector: 6, .. } | IrOp::Unsupported { .. }
            )
        })
    {
        return None;
    }
    let mut bytes = [0; 15];
    // SDM Vol 3B §23.1.4, Table 23-1: fetching beyond CS:FFFF faults.
    let available = bytes.len().min((0x10000 - ip) as usize);
    let pa = (u64::from(cpu.cs) << 4) + ip;
    let fetched = mem
        .0
        .normal()
        .fetch_code(pa, &mut bytes[..available])
        .ok()?;
    if !crate::x87::is_esc(&bytes[..fetched]) {
        return None; // WAIT/FWAIT is opcode 9B, outside the ESC class.
    }
    // 80386 PRM §§11.1.2–11.1.3, pp. 11-1–11-2: the first five opcode
    // bits identify ESC, including reserved encodings, before coprocessor decode.
    // SDM Vol 3A §2.5, Table 2-2: EM traps ESC, not WAIT (MP/TS unmodeled).
    if cpu.fpu_emulation {
        return Some(WalkResult::delivered_fault(deliver_interrupt_mode(
            cpu, mem, ip, 7, ip,
        )));
    }
    if cpu.fpu_model == crate::FpuModel::None && crate::x87::esc_output(&bytes[..fetched]) {
        // The pinned CPU manuals do not specify empty-socket transfer values.
        // Leave the instruction for the embedder rather than inventing a result.
        let mut decoder = iced_x86::Decoder::with_ip(
            16,
            &bytes[..fetched],
            ip,
            crate::lift::decoder_options(crate::CpuMode::Real16),
        );
        let len = decoder.decode().len();
        bytes[len..].fill(0);
        cpu.rip = ip;
        return Some(WalkResult::exit(Exit::UnknownInstruction {
            addr: ip,
            bytes,
            len: len as u8,
        }));
    }
    None
}

// Keep the descriptor commit in the interpreter dispatch, without a new frame.
#[inline(always)]
pub(crate) fn exec_x87<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    op: &IrOp,
) -> Option<InterpResult> {
    let IrOp::X87 {
        kind,
        addr,
        sti,
        instruction,
        operand_offset,
        ..
    } = op
    else {
        unreachable!("x87 dispatch requires an X87 op");
    };
    let a = read_val(*addr, &*temps);
    // An unmasked exception raised by an EARLIER op is reported here, before this one
    // runs (SDM Vol 1 §8.6) — the architectural reporting point is the next waiting
    // floating-point instruction, not the one that caused it. Vector 16 is #MF.
    if crate::x87::mf_pending_before(cpu, *kind) {
        cpu.rip = cur_addr;
        return Some(InterpResult::exit(crate::fault::exception_exit(
            cur_addr,
            16,
            crate::FaultCause::PendingX87,
        )));
    }
    // Through `Memory`: RAM region check + SMC `note_write` on stores, so
    // a self-modifying x87 store invalidates like a scalar `Store` (§10).
    if let Some((fault, write)) = crate::x87::exec_x87(cpu, mem, *kind, a, *sti) {
        let access = if write {
            AccessKind::Write
        } else {
            AccessKind::Read
        };
        // RIP already on the faulting instruction (cur_addr) via InsnStart.
        cpu.rip = cur_addr;
        return Some(InterpResult::exit(crate::fault::fp_exit(
            cur_addr,
            fault,
            crate::x87::mem_operand_bytes_format(*kind, *sti) as u16,
            access,
        )));
    }
    crate::x87::record_x87_instruction(
        cpu,
        read_val(*operand_offset, temps),
        cur_addr,
        *instruction,
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_fx_state<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    addr: &Val,
    restore: &bool,
    wide: &bool,
) -> Option<InterpResult> {
    let a = read_val(*addr, &*temps);
    // Through `Memory` (RAM check + SMC note_write), like the x87 arm.
    if let Some(fault) = crate::x87::exec_fxstate_format(cpu, mem, a, *restore, *wide) {
        cpu.rip = cur_addr;
        return Some(InterpResult::exit(match fault {
            crate::x87::FpStateFault::Memory { addr, write } => crate::fault::fp_exit(
                cur_addr,
                addr,
                512,
                if write {
                    AccessKind::Write
                } else {
                    AccessKind::Read
                },
            ),
            crate::x87::FpStateFault::GeneralProtection => {
                crate::fault::exception_exit(cur_addr, 13, crate::FaultCause::InvalidMxcsr)
            }
        }));
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_set_df(cpu: &mut CpuState, value: &bool) -> Option<InterpResult> {
    cpu.flags.df = *value;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_rep_string<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &[u64],
    cur_addr: u64,
    op: &StrOp,
    elem: &u8,
    rep: &RepKind,
    addr_bits: &u8,
    seg_base: &Val,
    exit_request: Option<&std::sync::atomic::AtomicU64>,
) -> Option<InterpResult> {
    // Resolve the DS-source segment base (0, or the FS/GS base under an override).
    let seg_base = read_val(*seg_base, temps);
    // Route every element through `Memory` (region check + SMC `note_write`),
    // exactly like a scalar `Store` — so `rep stos` onto a code page is
    // caught and an MMIO/unmapped target traps (§10).
    if let Some(stop) = string_run_interruptible(
        cpu,
        mem,
        *op,
        *elem,
        *rep,
        cur_addr,
        *addr_bits,
        seg_base,
        0,
        exit_request,
    ) {
        return Some(InterpResult::exit(match stop {
            StringStop::Fault(f) => str_fault_exit(f),
            StringStop::Interrupted => Exit::Interrupted,
        }));
    }
    None
}

/// Real-mode (§17.6) string op: like [`exec_rep_string`] but with both segment bases
/// resolved (`ds<<4` source, `es<<4` dest, already computed into the temps). Address
/// size follows the decoded instruction. `string_run_interruptible` honours the ES destination
/// base (the long/compat caller passes 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_rep_string_real<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, 0, impl InterpreterMemory>,
    temps: &[u64],
    cur_addr: u64,
    op: &StrOp,
    elem: &u8,
    rep: &RepKind,
    addr_bits: &u8,
    ds_base: &Val,
    es_base: &Val,
    exit_request: Option<&std::sync::atomic::AtomicU64>,
) -> Option<InterpResult> {
    let ds_base = read_val(*ds_base, temps);
    let es_base = read_val(*es_base, temps);
    if let Some(stop) = string_run_interruptible(
        cpu,
        mem,
        *op,
        *elem,
        *rep,
        cur_addr,
        *addr_bits,
        ds_base,
        es_base,
        exit_request,
    ) {
        return Some(InterpResult::exit(match stop {
            StringStop::Fault(f) => str_fault_exit(f),
            StringStop::Interrupted => Exit::Interrupted,
        }));
    }
    None
}

/// `lahf`: AH = the low byte of the FLAGS image (SF ZF 0 AF 0 PF 1 CF). `to_flags16`
/// is the same word in every mode below bit 8, and the mask drops IF, so this is
/// correct for Long64/Compat32 too. The JIT's `emit_lahf` mirrors it.
pub(crate) fn exec_lahf(cpu: &mut CpuState) -> Option<InterpResult> {
    let ah = (cpu.flags.to_flags16() & 0xFF) as u64;
    cpu.gpr[RAX] = (cpu.gpr[RAX] & !0xFF00) | (ah << 8);
    None
}

/// `sahf`: set SF/ZF/AF/PF/CF from AH bits 7/6/4/2/0. OF, DF and IF are untouched.
/// Valid in every mode; the JIT's `emit_sahf` mirrors it.
pub(crate) fn exec_sahf(cpu: &mut CpuState) -> Option<InterpResult> {
    let ah = (cpu.gpr[RAX] >> 8) as u8;
    cpu.flags.cf = ah & (1 << 0) != 0;
    cpu.flags.set_pf(ah & (1 << 2) != 0);
    cpu.flags.set_af(ah & (1 << 4) != 0);
    cpu.flags.zf = ah & (1 << 6) != 0;
    cpu.flags.sf = ah & (1 << 7) != 0;
    None
}

/// `pusha` (§17.6): push AX, CX, DX, BX, the *original* SP, BP, SI, DI onto SS:SP
/// (16-bit wraps; AX ends at the highest address, DI at the lowest). A store fault traps
/// out (RIP left on the instruction; a partial-frame SP change is possible mid-push, as
/// in IVT delivery).
pub(crate) fn exec_pusha_real<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
) -> Option<InterpResult> {
    let orig_sp = cpu.gpr[RSP] as u16;
    let words = [
        cpu.gpr[RAX] as u16,
        cpu.gpr[RCX] as u16,
        cpu.gpr[RDX] as u16,
        cpu.gpr[RBX] as u16,
        orig_sp,
        cpu.gpr[RBP] as u16,
        cpu.gpr[RSI] as u16,
        cpu.gpr[RDI] as u16,
    ];
    for w in words {
        if let Err(e) = push16(cpu, mem, cur_addr, w) {
            return Some(e);
        }
    }
    None
}

/// `popa` (§17.6): pop DI, SI, BP, (discard the saved SP word), BX, DX, CX, AX off SS:SP
/// (16-bit wraps, the inverse order of `pusha`). Each 16-bit register write preserves the
/// upper GPR bits. A load fault traps out (RIP left on the instruction).
pub(crate) fn exec_popa_real<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
) -> Option<InterpResult> {
    // Reverse of `pusha`: DI, SI, BP, [SP slot — read and discarded], BX, DX, CX, AX.
    // `None` marks the saved-SP slot: the word is read (advancing SP) but not written back.
    let order = [
        Some(RDI),
        Some(RSI),
        Some(RBP),
        None,
        Some(RBX),
        Some(RDX),
        Some(RCX),
        Some(RAX),
    ];
    for slot in order {
        let v = match pop16(cpu, mem, cur_addr) {
            Ok(v) => v,
            Err(e) => return Some(e),
        };
        if let Some(i) = slot {
            cpu.gpr[i] = (cpu.gpr[i] & !0xFFFF) | v as u64;
        }
    }
    None
}

/// `enter alloc, level` (§17.6): build a nested stack frame. Push BP; copy `level & 0x1F`
/// saved frame pointers (the display) from the enclosing frames; push the new frame
/// pointer; set BP to it; then subtract `alloc` from SP. All SS-relative with 16-bit
/// wraps. A store or display-read fault traps out (RIP left on the instruction).
pub(crate) fn exec_enter_real<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
    alloc: u16,
    level: u8,
) -> Option<InterpResult> {
    let level = level & 0x1F;
    // PUSH BP.
    if let Err(e) = push16(cpu, mem, cur_addr, cpu.gpr[RBP] as u16) {
        return Some(e);
    }
    // frame_ptr = SP after the first push (the new BP).
    let frame_ptr = cpu.gpr[RSP] as u16;
    if level > 0 {
        // Copy the display: for each enclosing level, step BP down by 2 and re-push the
        // frame pointer stored there.
        let mut bp = cpu.gpr[RBP] as u16;
        for _ in 1..level {
            bp = bp.wrapping_sub(2);
            cpu.gpr[RBP] = (cpu.gpr[RBP] & !0xFFFF) | bp as u64;
            let w = match mem.read_across_regions(ss_addr(cpu, bp), 2) {
                Ok(v) => v as u16,
                Err(t) => {
                    return Some(trap_out(
                        cpu,
                        cur_addr,
                        t,
                        ss_addr(cpu, bp),
                        2,
                        AccessKind::Read,
                        0,
                    ))
                }
            };
            if let Err(e) = push16(cpu, mem, cur_addr, w) {
                return Some(e);
            }
        }
        // Push the new frame pointer itself.
        if let Err(e) = push16(cpu, mem, cur_addr, frame_ptr) {
            return Some(e);
        }
    }
    // BP = frame_ptr; SP -= alloc (16-bit wrap).
    cpu.gpr[RBP] = (cpu.gpr[RBP] & !0xFFFF) | frame_ptr as u64;
    let new_sp = (cpu.gpr[RSP] as u16).wrapping_sub(alloc);
    cpu.gpr[RSP] = (cpu.gpr[RSP] & !0xFFFF) | new_sp as u64;
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_jump(
    cpu: &mut CpuState,
    temps: &mut [u64],
    target: &Val,
) -> Option<InterpResult> {
    cpu.rip = read_val(*target, &*temps);
    Some(InterpResult::Continue)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_branch(
    cpu: &mut CpuState,
    cond: &Cond,
    taken: &u64,
    fallthrough: &u64,
) -> Option<InterpResult> {
    cpu.rip = if eval_cond(*cond, &cpu.flags) {
        *taken
    } else {
        *fallthrough
    };
    Some(InterpResult::Continue)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_call<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &mut [u64],
    cur_addr: u64,
    target: &Val,
    return_addr: &u64,
    slot: &u8,
    wrap_sp: &bool,
) -> Option<InterpResult> {
    let mut sp = cpu.gpr[RSP].wrapping_sub(*slot as u64);
    if *wrap_sp {
        sp &= 0xFFFF_FFFF;
    }
    if let Err(t) = mem.write(sp, *return_addr, *slot) {
        return Some(classify_access(
            trap_out(cpu, cur_addr, t, sp, *slot, AccessKind::Write, *return_addr),
            cur_addr,
            sp,
            crate::ir::MemoryAccess::new(u16::from(*slot), !*wrap_sp, true),
        ));
    }
    cpu.gpr[RSP] = sp;
    cpu.rip = read_val(*target, &*temps);
    Some(InterpResult::Continue)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_ret<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
    slot: &u8,
    pop_extra: &u16,
    wrap_sp: &bool,
) -> Option<InterpResult> {
    let sp = cpu.gpr[RSP];
    match mem.read(sp, *slot) {
        Ok(ret) => {
            let mut nsp = sp
                .wrapping_add(*slot as u64)
                .wrapping_add(*pop_extra as u64);
            if *wrap_sp {
                nsp &= 0xFFFF_FFFF;
            }
            cpu.gpr[RSP] = nsp;
            cpu.rip = ret;
        }
        Err(t) => {
            return Some(classify_access(
                trap_out(cpu, cur_addr, t, sp, *slot, AccessKind::Read, 0),
                cur_addr,
                sp,
                crate::ir::MemoryAccess::new(u16::from(*slot), !*wrap_sp, true),
            ))
        }
    }
    Some(InterpResult::Continue)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_syscall(
    cpu: &mut CpuState,
    block_end: u64,
    is_amd64: bool,
) -> Option<InterpResult> {
    // The AMD64 `syscall` instruction latches RCX <- next-instruction RIP and
    // R11 <- RFLAGS (hardware). The i386 `int 0x80` gate must NOT — its ABI passes
    // args in ECX/… (see `IrOp::Syscall`). The JIT's `emit_syscall` mirrors this.
    if is_amd64 {
        cpu.gpr[RCX] = block_end;
        // SDM Vol 3B §20.3.1.1: RF clears at instruction start, before the
        // RFLAGS snapshot in SDM Vol 2B §4.3 SYSCALL, Operation.
        cpu.gpr[R11] = cpu.rflags() & !(1 << 16);
    }
    cpu.rip = block_end;
    Some(InterpResult::exit(Exit::Syscall))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_port_io(
    cpu: &mut CpuState,
    temps: &mut [u64],
    block_end: u64,
    port: &Val,
    value: &Val,
    size: &u8,
    dir_out: &bool,
) -> Option<InterpResult> {
    let port = read_val(*port, &*temps) as u16;
    let value = read_val(*value, &*temps) & mask(*size);
    // RIP past the instruction (like `Syscall`): the embedder services the
    // port and re-enters. For `in`, `complete_port_in` will merge the
    // result into the accumulator, so record the pending width.
    cpu.rip = block_end;
    let dir = if *dir_out {
        PortDir::Out
    } else {
        cpu.pending_port_in = Some(*size);
        PortDir::In
    };
    Some(InterpResult::exit(Exit::PortIo {
        port,
        size: *size,
        dir,
        value,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_hlt(cpu: &mut CpuState, block_end: u64) -> Option<InterpResult> {
    cpu.rip = block_end;
    Some(InterpResult::exit(Exit::Hlt))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn exec_trap(
    cpu: &mut CpuState,
    cur_addr: u64,
    mode: crate::CpuMode,
    vector: &u8,
    advance: &u8,
) -> Option<InterpResult> {
    // x86 saved-RIP: a fault (advance 0) leaves RIP on the instruction, a
    // trap (advance = length) resumes past it. `addr` mirrors that RIP.
    cpu.rip = crate::lift::mask_pc(cur_addr.wrapping_add(*advance as u64), mode);
    Some(InterpResult::exit(Exit::exception(cpu.rip, *vector)))
}

// --- real-mode interrupt-flag + IVT delivery (§17.6, sub-seam b) ---

/// The physical stack address for real-mode SS:SP (`ss_base + (sp & 0xFFFF)`).
#[inline]
fn ss_addr(cpu: &CpuState, sp: u16) -> u64 {
    ((cpu.ss as u64) << 4) + sp as u64
}

/// Push a 16-bit word onto the real-mode stack SS:SP: `SP -= 2` (16-bit wrap), then
/// store at SS:SP. Returns the trap on a faulting store (RIP left on `cur_addr`), or
/// `Ok(())` with SP committed. Used by `int`/`pushf`/IVT delivery.
///
/// SP is committed word by word, so the frame helpers are not restartable after a
/// later word misses. A word over two adjacent RAM/ROM regions is therefore stored
/// here (`write_across_regions`) instead of being left to the re-execution after a
/// containment miss (`interp::split_block`); `pop16` and the frame helpers' other
/// reads do the same.
fn push16<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
    word: u16,
) -> Result<(), InterpResult> {
    let sp = (cpu.gpr[RSP] as u16).wrapping_sub(2);
    let addr = ss_addr(cpu, sp);
    if let Err(t) = mem.write_across_regions(addr, word as u64, 2) {
        return Err(trap_out(
            cpu,
            cur_addr,
            t,
            addr,
            2,
            AccessKind::Write,
            word as u64,
        ));
    }
    // Commit SP (16-bit write: preserve the upper GPR bits).
    cpu.gpr[RSP] = (cpu.gpr[RSP] & !0xFFFF) | sp as u64;
    Ok(())
}

/// Pop a 16-bit word off the real-mode stack SS:SP: load at SS:SP, then `SP += 2`
/// (16-bit wrap). Returns the trap on a faulting load (RIP left on `cur_addr`, SP
/// un-advanced), or the popped word with SP committed. Used by `popf`/`iret`.
fn pop16<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
) -> Result<u16, InterpResult> {
    let sp = cpu.gpr[RSP] as u16;
    let addr = ss_addr(cpu, sp);
    match mem.read_across_regions(addr, 2) {
        Ok(v) => {
            let nsp = sp.wrapping_add(2);
            cpu.gpr[RSP] = (cpu.gpr[RSP] & !0xFFFF) | nsp as u64;
            Ok(v as u16)
        }
        Err(t) => Err(trap_out(cpu, cur_addr, t, addr, 2, AccessKind::Read, 0)),
    }
}

/// `pushf` (16-bit, §17.6): push the real-mode FLAGS image (incl. IF) onto SS:SP.
pub(crate) fn exec_pushf_real<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
) -> Option<InterpResult> {
    let image = cpu.flags.to_flags16();
    if let Err(e) = push16(cpu, mem, cur_addr, image) {
        return Some(e);
    }
    None
}

/// `popf` (16-bit, §17.6): pop a FLAGS image off SS:SP and restore the modeled flags
/// incl. IF.
pub(crate) fn exec_popf_real<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
) -> Option<InterpResult> {
    match pop16(cpu, mem, cur_addr) {
        Ok(image) => {
            cpu.flags.set_flags16(image);
            None
        }
        Err(e) => Some(e),
    }
}

/// Deliver a software interrupt / in-guest exception through the real-mode IVT (§17.6).
///
/// SDM Vol 3B §23.1.4: real-address interrupt frames and IVT entries.
/// Pushes FLAGS(2), CS(2), `saved_ip`(2) onto SS:SP (16-bit wraps), clears IF+TF, then
/// loads CS:IP from the IVT (new IP = word at physical `vector*4`, new CS = word at
/// `vector*4 + 2`). The pushes are ordered high-to-low (FLAGS, then CS, then IP) so the
/// popped order on `iret` is IP, CS, FLAGS — matching hardware. A store fault or an
/// unmapped IVT word traps out (RIP left on the faulting instruction for a retry);
/// partial SP damage is possible on a mid-push fault, but a mapped stack (the normal
/// case) never hits it. Ends the block (returns a terminating `InterpResult`).
pub(crate) fn deliver_interrupt(
    cpu: &mut CpuState,
    mem: &Memory,
    cur_addr: u64,
    vector: u8,
    saved_ip: u64,
    consistency: crate::MemConsistency,
) -> InterpResult {
    #[cfg(target_arch = "aarch64")]
    match consistency {
        crate::MemConsistency::AcqRel => {
            return deliver_interrupt_ordered::<1>(cpu, mem, cur_addr, vector, saved_ip);
        }
        crate::MemConsistency::FullTso => {
            return deliver_interrupt_ordered::<2>(cpu, mem, cur_addr, vector, saved_ip);
        }
        crate::MemConsistency::Fast => {}
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = consistency;
    deliver_interrupt_ordered::<0>(cpu, mem, cur_addr, vector, saved_ip)
}

fn deliver_interrupt_ordered<const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Memory,
    cur_addr: u64,
    vector: u8,
    saved_ip: u64,
) -> InterpResult {
    if mem.host_fault_recovery() {
        deliver_interrupt_mode(
            cpu,
            Access::<true, ORDER>::new(mem),
            cur_addr,
            vector,
            saved_ip,
        )
    } else {
        deliver_interrupt_mode(
            cpu,
            Access::<false, ORDER>::new(mem),
            cur_addr,
            vector,
            saved_ip,
        )
    }
}

pub(crate) fn deliver_interrupt_mode<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
    vector: u8,
    saved_ip: u64,
) -> InterpResult {
    let flags = cpu.flags.to_flags16();
    // Frame: FLAGS, CS, IP (pushed in that order → highest address is FLAGS).
    if let Err(e) = push16(cpu, mem, cur_addr, flags) {
        return e;
    }
    if let Err(e) = push16(cpu, mem, cur_addr, cpu.cs) {
        return e;
    }
    if let Err(e) = push16(cpu, mem, cur_addr, saved_ip as u16) {
        return e;
    }
    // IF and TF are cleared on entry (TF is a no-op — not modeled, see `Flags`).
    cpu.flags.if_ = false;
    // Vector through the IVT: IP = [vector*4], CS = [vector*4 + 2].
    let ivt = vector as u64 * 4;
    let new_ip = match mem.read_across_regions(ivt, 2) {
        Ok(v) => v as u16,
        Err(t) => return trap_out(cpu, cur_addr, t, ivt, 2, AccessKind::Read, 0),
    };
    let new_cs = match mem.read_across_regions(ivt + 2, 2) {
        Ok(v) => v as u16,
        Err(t) => return trap_out(cpu, cur_addr, t, ivt + 2, 2, AccessKind::Read, 0),
    };
    cpu.cs = new_cs;
    cpu.rip = new_ip as u64;
    crate::legacy::REAL16_ALIAS.derive_caches(cpu);
    InterpResult::Continue
}

/// `iret` (16-bit real mode, §17.6): pop IP, CS, FLAGS off SS:SP (16-bit wraps),
/// restoring IF etc., then resume at CS:IP. The pop order is the inverse of the
/// `deliver_interrupt` push order. Ends the block.
pub(crate) fn exec_iret_real<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
) -> InterpResult {
    let ip = match pop16(cpu, mem, cur_addr) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let cs = match pop16(cpu, mem, cur_addr) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let flags = match pop16(cpu, mem, cur_addr) {
        Ok(v) => v,
        Err(e) => return e,
    };
    // SDM Vol 3A §11.3: the serializing instruction completes its memory
    // transactions before the next guest instruction, including these stack reads.
    let order = std::sync::atomic::Ordering::SeqCst;
    std::sync::atomic::fence(order);
    #[cfg(test)]
    super::FENCE_ORDERS.with(|orders| {
        let mut values = orders.get();
        values[3] = Some(order);
        orders.set(values);
    });
    cpu.flags.set_flags16(flags);
    cpu.cs = cs;
    cpu.rip = ip as u64;
    InterpResult::Continue
}

/// `loop`/`loope`/`loopne`/`jcxz` (§17.6): a CX-driven near branch. `loop*` predecrement
/// CX (16-bit, preserving the upper GPR bits) and branch on CX != 0 — additionally
/// gated by ZF for `loope` (ZF set) / `loopne` (ZF clear). `jcxz` branches on CX == 0
/// without touching CX. Both targets are already 16-bit IP offsets. Ends the block.
pub(crate) fn exec_loop_cx(
    cpu: &mut CpuState,
    kind: &LoopKind,
    taken: &u64,
    fallthrough: &u64,
) -> InterpResult {
    // The compact Direct form has a lift-time-proven target and CX width.
    // Machine and the alias share the same width-aware count/branch algorithm.
    super::legacy::execute_loop(
        cpu,
        crate::lift::legacy::alias_context(),
        *kind,
        16,
        false,
        *taken as u32,
        *fallthrough as u32,
    )
    .expect("Direct loop target was proven by lowering");
    InterpResult::Continue
}

/// Far (inter-segment) `jmp` (§17.6): load CS:IP (both 16-bit-masked). For an `m16:16`
/// operand the CS/IP `Val`s are `Temp`s the preceding `Load` ops filled; a faulting
/// load already trapped before this op runs. Ends the block — the dispatcher recomputes
/// the fetch address from the new CS:IP.
pub(crate) fn exec_far_jump(cpu: &mut CpuState, temps: &[u64], cs: &Val, ip: &Val) -> InterpResult {
    cpu.cs = (read_val(*cs, temps) & 0xFFFF) as u16;
    cpu.rip = read_val(*ip, temps) & 0xFFFF;
    InterpResult::Continue
}

/// Far `call` (§17.6): push the current CS then the 16-bit return IP onto SS:SP (16-bit
/// wraps, CS at the higher address so `retf` pops IP then CS), then load the target
/// CS:IP. May trap on a stack store (RIP left on the instruction; a partial-frame SP
/// change is possible mid-push, as in IVT delivery). Ends the block.
pub(crate) fn exec_far_call<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    temps: &[u64],
    cur_addr: u64,
    cs: &Val,
    ip: &Val,
    ret_ip: &u16,
) -> InterpResult {
    let target_cs = (read_val(*cs, temps) & 0xFFFF) as u16;
    let target_ip = read_val(*ip, temps) & 0xFFFF;
    if let Err(e) = push16(cpu, mem, cur_addr, cpu.cs) {
        return e;
    }
    if let Err(e) = push16(cpu, mem, cur_addr, *ret_ip) {
        return e;
    }
    cpu.cs = target_cs;
    cpu.rip = target_ip;
    InterpResult::Continue
}

/// Far `ret` / `retf` (§17.6): pop IP then CS off SS:SP (16-bit wraps), then add
/// `pop_extra` to SP (`retf imm16` caller cleanup, 16-bit wrap). May trap on a stack
/// load. Ends the block.
pub(crate) fn exec_far_ret<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Access<ROUTED, ORDER, impl InterpreterMemory>,
    cur_addr: u64,
    pop_extra: &u16,
) -> InterpResult {
    let ip = match pop16(cpu, mem, cur_addr) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let cs = match pop16(cpu, mem, cur_addr) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if *pop_extra != 0 {
        let sp = (cpu.gpr[RSP] as u16).wrapping_add(*pop_extra);
        cpu.gpr[RSP] = (cpu.gpr[RSP] & !0xFFFF) | sp as u64;
    }
    cpu.cs = cs;
    cpu.rip = ip as u64;
    InterpResult::Continue
}

/// Finish an answered INS without another port access or accounting unit.
/// The public completion method has no memory argument; execution entry performs
/// the faultable store. SDM Vol 2A §3.3 INS, p. 3-465 permits the port read
/// to precede a failing write; the captured answer survives until that write succeeds.
pub(crate) fn finish_port_string_in<const ROUTED: bool>(
    cpu: &mut CpuState,
    mem: &Memory,
    mode: crate::CpuMode,
    consistency: crate::MemConsistency,
) -> Result<(), Exit> {
    match consistency {
        crate::MemConsistency::Fast => finish_port_string_in_ordered::<ROUTED, 0>(cpu, mem, mode),
        crate::MemConsistency::AcqRel => finish_port_string_in_ordered::<ROUTED, 1>(cpu, mem, mode),
        crate::MemConsistency::FullTso => {
            finish_port_string_in_ordered::<ROUTED, 2>(cpu, mem, mode)
        }
    }
}
fn finish_port_string_in_ordered<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &Memory,
    mode: crate::CpuMode,
) -> Result<(), Exit> {
    let Some(p) = cpu.port_string_in else {
        return Ok(());
    };
    let Some(value) = p.value else {
        return Err(Exit::port_io(cpu.gpr[2] as u16, p.elem, PortDir::In, 0));
    };
    let access = Access::<ROUTED, ORDER>::new(mem);
    let (access, _ordering) = access.helper(Some(ordering::Direction::Write));
    let addr = p.base.wrapping_add(p.offset);
    if let Err(t) = string_store::<true, false, false, _>(cpu, access, p.rip, addr, value, p.elem) {
        // SDM Vol 2A §3.3 INS, 64-Bit Mode Exceptions: ES is never SS.
        let exit = if matches!(t, MemTrap::Unmapped | MemTrap::NonCanonical) {
            crate::memory::unmapped_exit(
                p.rip,
                addr,
                u64::from(p.elem),
                mode == crate::CpuMode::Long64,
                false,
                t.fault_addr(addr),
                AccessKind::Write,
            )
        } else {
            str_fault_exit(StrFault {
                addr: t.fault_addr(addr),
                write: true,
                trap: t,
                value,
                elem: p.elem,
            })
        };
        let op = IrOp::PortString {
            elem: p.elem,
            rep: p.rep,
            addr_bits: p.addr_bits,
            base: Val::Imm(p.base),
            dir_out: false,
            stack: false,
        };
        let info = crate::fault::InstructionFaultInfo::from_ops(
            p.rip,
            Some(p.instruction_end),
            &[op],
            mode,
        );
        return Err(crate::fault::finish(
            exit,
            Some(&info),
            cpu,
            mem,
            mode,
            false,
        ));
    }
    cpu.write_gpr(RDI, p.next_index, p.addr_bits / 8);
    if p.rep {
        cpu.write_gpr(RCX, p.next_count, p.addr_bits / 8);
    }
    cpu.rip = p.next_ip;
    cpu.port_string_in = None;
    cpu.clear_mmio_parts();
    Ok(())
}
