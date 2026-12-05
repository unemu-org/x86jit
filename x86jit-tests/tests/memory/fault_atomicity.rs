//! Fault atomicity (spec.md §16): an instruction may not commit any guest-visible state
//! until every read that can fault has succeeded.
//!
//! A precise fault leaves the destination unchanged and names the address that
//! actually faulted. Both halves are needed and they break independently — one probe
//! caught each backend failing a different one:
//!
//! ```text
//! interp: UnmappedMemory{addr: 0x10000}  xmm0 1.0 -> 3.0   <- destination committed
//! jit:    UnmappedMemory{addr: 0xfff0}   xmm0 1.0 -> 1.0   <- base address, not the fault
//! ```
//!
//! **Why `jit_eq_interp` cannot check any of this.** The differential harness compares
//! two tiers that share the IR and, for the wide handlers, the shape of the bug. It also
//! compares state after a *completed* run; a trapped instruction's partial state is
//! exactly what it does not look at. So these assert against the architecture directly.
//!
//! The 256-bit shape matters because `dst == src1` is legal and common
//! (`vaddps ymm0, ymm0, [mem]`): committing the low half and then faulting on the high
//! one means the retry reads its own output as the source and adds twice.

use iced_x86::code_asm::*;
use x86jit_core::{Backend, Exit, InterpreterBackend, Prot, Reg, RegionKind, Vm, VmConfig};
use x86jit_cranelift::JitBackend;

const SPAN: u64 = 0x1_0000;
const CODE: u64 = 0x1000;
/// The last 16 bytes of the guest span: a 32-byte operand here has its low half in
/// bounds and its high half past the end.
///
/// Out of span, not in-span-but-unmapped, because those are different on the two tiers:
/// the JIT bounds-checks against `MemCtx.size` alone and has no region map, so an
/// in-span unmapped read is demand-zero there and never faults — a deliberate
/// divergence, whose fix is guard pages in the embedder. Measured, not assumed: the same
/// probe with the operand inside the span returned `Hlt` on the JIT and `UnmappedMemory`
/// on the interpreter. Out of span is where both tiers must agree.
const STRADDLE: u64 = SPAN - 16;

const ONE: f32 = 1.0;
const TWO: f32 = 2.0;

fn splat(v: f32) -> u128 {
    let b = v.to_bits() as u128;
    b | (b << 32) | (b << 64) | (b << 96)
}

/// `vaddps ymm0, ymm0, [rax]` — destination aliases source 1, second source in memory.
fn run_straddling_vaddps(backend: Box<dyn Backend>) -> (Exit, u128) {
    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, SPAN as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    a.vaddps(ymm0, ymm0, ymmword_ptr(rax)).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    vm.write_bytes(STRADDLE, &splat(TWO).to_le_bytes()).unwrap();

    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, STRADDLE);
    cpu.set_xmm(0, splat(ONE));
    let exit = cpu.run(&vm, None);
    (exit, cpu.xmm(0))
}

/// The destination must be untouched when the high half faults.
fn destination_survives(backend: Box<dyn Backend>) {
    let (exit, dst) = run_straddling_vaddps(backend);
    assert!(
        matches!(exit, Exit::UnmappedMemory { .. }),
        "expected a fault on the high half, got {exit:?}"
    );
    assert_eq!(
        dst,
        splat(ONE),
        "the low half was committed before the high half faulted; with dst == src1 the \
         retry would read its own output and add twice"
    );
}

#[test]
fn straddling_vaddps_leaves_the_destination_untouched_interp() {
    destination_survives(Box::new(InterpreterBackend));
}

#[test]
fn straddling_vaddps_leaves_the_destination_untouched_jit() {
    destination_survives(Box::new(JitBackend::new()));
}

/// The reported address must be the sub-access that faulted, not the operand base.
///
/// A 32-byte access is four 8-byte operations; reporting the base tells the embedder to
/// map a page it has already mapped. It retries, faults identically, and loops — and it
/// cannot work around this, because the information was discarded before the `Exit` was
/// built.
fn fault_names_the_failing_half(backend: Box<dyn Backend>) {
    let (exit, _) = run_straddling_vaddps(backend);
    match exit {
        Exit::UnmappedMemory { addr, .. } => assert_eq!(
            addr, SPAN,
            "reported the operand base {STRADDLE:#x} instead of the faulting half \
             {SPAN:#x}; the embedder is told to map a page it already has"
        ),
        other => panic!("expected UnmappedMemory, got {other:?}"),
    }
}

#[test]
fn straddling_vaddps_names_the_failing_half_interp() {
    fault_names_the_failing_half(Box::new(InterpreterBackend));
}

#[test]
fn straddling_vaddps_names_the_failing_half_jit() {
    fault_names_the_failing_half(Box::new(JitBackend::new()));
}

/// A faulting 256-bit op must be RESUMABLE: after the embedder supplies the missing
/// memory, re-running the instruction produces the architectural result exactly once.
///
/// Interpreter only, and not by preference. Resuming needs the faulting address to
/// become valid, which needs it to be inside the guest span; and inside the span the
/// JIT does not fault at all (see [`STRADDLE`]). So the JIT cannot produce a resumable
/// RAM fault in this configuration — that is the deliberate divergence, not a gap in this
/// test. What the JIT *can* be held to is the two assertions above, and it is.
#[test]
fn a_faulting_256bit_op_is_resumable_interp() {
    const BIG: u64 = 0x2_0000;
    const OPERAND: u64 = SPAN - 16; // low half mapped, high half in span but unmapped

    let mut vm = Vm::with_backend(VmConfig::flat(BIG), Box::new(InterpreterBackend));
    vm.map(0, SPAN as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    a.vaddps(ymm0, ymm0, ymmword_ptr(rax)).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    vm.write_bytes(OPERAND, &splat(TWO).to_le_bytes()).unwrap();

    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, OPERAND);
    cpu.set_xmm(0, splat(ONE));
    cpu.set_ymm_hi(0, splat(ONE));

    let exit = cpu.run(&vm, None);
    let Exit::UnmappedMemory { addr, .. } = exit else {
        panic!("expected a fault on the high half, got {exit:?}");
    };
    assert_eq!(addr, SPAN, "must name the faulting half");

    // The embedder answers the fault, exactly as it would for demand paging.
    vm.map(SPAN, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(SPAN, &splat(TWO).to_le_bytes()).unwrap();

    match cpu.run(&vm, None) {
        Exit::Hlt => {}
        other => panic!("retry did not complete: {other:?}"),
    }
    assert_eq!(
        cpu.xmm(0),
        splat(ONE + TWO),
        "low lanes added twice — the first attempt committed them before faulting"
    );
    assert_eq!(cpu.ymm_hi(0), splat(ONE + TWO), "high lanes");
}

/// A three-operand VEX op whose second source is memory must not touch its destination
/// when that load faults.
///
/// `VPackWideM`, `VUnpackLowM` and `VHIntM` are declared as in-place
/// `dst = op(dst, [addr])` and rely on the LIFTER emitting a `VMov dst, a` first. That
/// copy lands before the faulting load, so a fault leaves `dst` holding `a`. The result
/// after a retry is still right — `a` is intact in its own register — but the
/// architectural state at the fault is not, which is what a debugger, a guest fault
/// handler, or anything else that inspects registers mid-trap actually reads.
///
/// `VHFloatM` carries its first source explicitly and is the shape that does not have
/// this problem; the point of fixing the op rather than only the interpreter is that the
/// IR must not keep inviting the next backend to reintroduce it.
fn three_operand_vex_mem_leaves_dst_untouched(backend: Box<dyn Backend>) {
    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, SPAN as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();

    // 16-byte operand whose second 8-byte half is past the end of the guest span.
    const HALF: u64 = SPAN - 8;
    let mut a = CodeAssembler::new(64).unwrap();
    a.vpunpcklbw(xmm1, xmm2, xmmword_ptr(rax)).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();

    const SENTINEL: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, HALF);
    cpu.set_xmm(1, SENTINEL);
    cpu.set_xmm(2, 0);

    let exit = cpu.run(&vm, None);
    // The operand is 16 bytes at SPAN-8, so its FIRST 8-byte half is in bounds and the
    // second is not. This is the sub-address `vload`/`vstore` can discard: they do two
    // 8-byte accesses, and if only the `MemTrap` comes back the caller reports the
    // operand base. Nothing else in the suite covers that inner half — the 256-bit tests
    // above split at 16 bytes, and the `vextract` straddle test stores lane-by-lane.
    match exit {
        Exit::UnmappedMemory { addr, .. } => assert_eq!(
            addr, SPAN,
            "reported the operand base {HALF:#x} instead of the faulting 8-byte half"
        ),
        other => panic!("expected a fault on the second half, got {other:?}"),
    }
    assert_eq!(
        cpu.xmm(1),
        SENTINEL,
        "the destination was written before the faulting load"
    );
}

#[test]
fn three_operand_vex_mem_leaves_dst_untouched_interp() {
    three_operand_vex_mem_leaves_dst_untouched(Box::new(InterpreterBackend));
}

#[test]
fn three_operand_vex_mem_leaves_dst_untouched_jit() {
    three_operand_vex_mem_leaves_dst_untouched(Box::new(JitBackend::new()));
}

/// A vector access to an MMIO (`Trap`) region completes once the embedder answers each
/// transfer.
///
/// A 16-byte access is TWO 8-byte transfers while `complete_mmio_read` carries ONE
/// value, so it is reported as two `MmioRead { size: 8 }` exits rather than one
/// `size: 16` the embedder has no way to satisfy. Reporting it whole loops forever: the
/// retry re-executes the whole instruction and a single `pending_mmio` is consumed by
/// the FIRST transfer — answer the second, re-enter, and the first traps again with
/// nothing pending. `CpuState::mmio_parts` remembers the answered transfers so the
/// instruction makes progress across attempts.
#[test]
fn vector_mmio_read_completes_transfer_by_transfer() {
    const MMIO: u64 = 0x4000;
    const LO: u64 = 0x1111_2222_3333_4444;
    const HI: u64 = 0x5555_6666_7777_8888;

    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), Box::new(InterpreterBackend));
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(
        MMIO + 0x1000,
        (SPAN - MMIO - 0x1000) as usize,
        Prot::RW,
        RegionKind::Ram,
    )
    .unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    a.movdqu(xmm0, xmmword_ptr(rax)).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();

    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, MMIO);

    let mut asked = Vec::new();
    for round in 0..8 {
        match cpu.run(&vm, None) {
            Exit::MmioRead { addr, size, .. } => {
                assert_eq!(
                    size, 8,
                    "round {round}: a transfer must be answerable by complete_mmio_read"
                );
                asked.push(addr);
                cpu.complete_mmio_read(if addr == MMIO { LO } else { HI });
            }
            Exit::Hlt => {
                assert_eq!(asked, vec![MMIO, MMIO + 8], "each half asked for once");
                assert_eq!(
                    cpu.xmm(0),
                    (LO as u128) | ((HI as u128) << 64),
                    "both answered halves must reach the destination"
                );
                return;
            }
            other => panic!("round {round}: {other:?}"),
        }
    }
    panic!("still trapping after 8 rounds — the access never converged");
}

/// The same instruction, at the same RIP, executed twice must ask again the second time.
///
/// The answered transfers are keyed by RIP, so relying on that key alone leaves them
/// visible to the NEXT execution of the same instruction — an MMIO register that returns
/// a fresh value per read would be read once and cached for the rest of the loop. They
/// are dropped when the faulting instruction completes.
///
/// This needs a real backward jump. An earlier version of this test used two `movdqu`s
/// at *different* addresses and passed with the clearing removed, because the RIP key
/// alone already separated them — it never exercised the thing it was named after.
#[test]
fn vector_mmio_in_a_loop_asks_again_each_iteration() {
    const MMIO: u64 = 0x4000;

    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), Box::new(InterpreterBackend));
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(
        MMIO + 0x1000,
        (SPAN - MMIO - 0x1000) as usize,
        Prot::RW,
        RegionKind::Ram,
    )
    .unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    a.mov(ecx, 2i32).unwrap();
    a.set_label(&mut top).unwrap();
    a.movdqu(xmm0, xmmword_ptr(rax)).unwrap();
    a.dec(ecx).unwrap();
    a.jnz(top).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();

    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, MMIO);

    let mut answers = 0u64;
    for _ in 0..12 {
        match cpu.run(&vm, None) {
            Exit::MmioRead { .. } => {
                answers += 1;
                cpu.complete_mmio_read(answers);
            }
            Exit::Hlt => {
                assert_eq!(
                    answers, 4,
                    "two iterations of a 16-byte read are four transfers; reusing the \
                     first iteration's answers stops at 2"
                );
                return;
            }
            other => panic!("{other:?}"),
        }
    }
    panic!("never converged");
}

/// A vector STORE to MMIO must announce each transfer's real width and real value.
///
/// Reporting `MmioWrite { size: 16, value }` with `value` holding only the low 8 bytes
/// announces half the transaction as whole, and an embedder that trusts `size` writes
/// garbage for the upper half. Each 8-byte transfer carries its own bytes instead.
fn vector_mmio_write_carries_each_half(backend: Box<dyn Backend>) {
    const MMIO: u64 = 0x4000;
    const VAL: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;

    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(
        MMIO + 0x1000,
        (SPAN - MMIO - 0x1000) as usize,
        Prot::RW,
        RegionKind::Ram,
    )
    .unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    a.movdqu(xmmword_ptr(rax), xmm0).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();

    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, MMIO);
    cpu.set_xmm(0, VAL);

    let mut seen = Vec::new();
    for round in 0..8 {
        match cpu.run(&vm, None) {
            Exit::MmioWrite {
                addr, size, value, ..
            } => {
                assert_eq!(size, 8, "round {round}: transfer width");
                seen.push((addr, value));
                cpu.complete_mmio_write();
            }
            Exit::Hlt => {
                assert_eq!(
                    seen,
                    vec![(MMIO, VAL as u64), (MMIO + 8, (VAL >> 64) as u64)],
                    "each half must carry its OWN bytes"
                );
                return;
            }
            other => panic!("round {round}: {other:?}"),
        }
    }
    panic!("still trapping after 8 rounds");
}

#[test]
fn vector_mmio_write_carries_each_half_interp() {
    vector_mmio_write_carries_each_half(Box::new(InterpreterBackend));
}

/// The JIT defers MMIO to the interpreter (`RET_MMIO_DEFER`), so it must converge too —
/// asserted rather than assumed to be shared.
#[test]
fn vector_mmio_write_carries_each_half_jit() {
    vector_mmio_write_carries_each_half(Box::new(JitBackend::new()));
}

/// `vextractf128 [mmio], ymm, imm` must complete, like every other vector MMIO access.
///
/// `exec_v_extract_lane_wide_m` pre-probes its destination with a **load** helper, on the
/// reasoning that a load shares the region and Trap checks with a store. That holds only
/// while there is ONE answer channel: with `pending_mmio` for reads and
/// `pending_mmio_write` for writes, the probe consumes a channel the embedder never fills
/// for a write, so the retry re-probes, re-traps, and loops forever.
///
/// The `movdqu` case above cannot catch it: that goes through `exec_v_store`, a different
/// helper with no probe.
fn vector_extract_to_mmio_completes(backend: Box<dyn Backend>) {
    const MMIO: u64 = 0x4000;
    const VAL_LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;

    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(
        MMIO + 0x1000,
        (SPAN - MMIO - 0x1000) as usize,
        Prot::RW,
        RegionKind::Ram,
    )
    .unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    a.vextractf128(xmmword_ptr(rax), ymm0, 0u32).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();

    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, MMIO);
    cpu.set_xmm(0, VAL_LO);

    let mut seen = Vec::new();
    for round in 0..8 {
        match cpu.run(&vm, None) {
            Exit::MmioWrite {
                addr, size, value, ..
            } => {
                assert_eq!(size, 8, "round {round}: transfer width");
                seen.push((addr, value));
                cpu.complete_mmio_write();
            }
            Exit::Hlt => {
                assert_eq!(
                    seen,
                    vec![(MMIO, VAL_LO as u64), (MMIO + 8, (VAL_LO >> 64) as u64)],
                    "each transfer must carry its own bytes"
                );
                return;
            }
            other => panic!("round {round}: {other:?}"),
        }
    }
    panic!("still trapping after 8 rounds — the access never converged");
}

#[test]
fn vector_extract_to_mmio_completes_interp() {
    vector_extract_to_mmio_completes(Box::new(InterpreterBackend));
}

#[test]
fn vector_extract_to_mmio_completes_jit() {
    vector_extract_to_mmio_completes(Box::new(JitBackend::new()));
}

#[derive(Clone, Copy)]
enum VectorRead {
    Dpps,
    Psign,
}

/// SDM Vol 3A §§7.5–7.6: a fault restores the pre-instruction state and retries
/// the instruction. MMIO retries follow the same commit-last contract (spec.md §16).
fn aliased_wide_read_retries(backend: Box<dyn Backend>, case: VectorRead, mmio: bool) {
    vector_read_retries(backend, case, mmio, 32, false);
}

fn vector_read_retries(
    backend: Box<dyn Backend>,
    case: VectorRead,
    mmio: bool,
    bytes: usize,
    distinct: bool,
) {
    const MMIO: u64 = 0x4000;
    const VALID: u64 = 0x8000;
    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    if mmio {
        vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
            .unwrap();
        vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    } else {
        vm.map(0, SPAN as usize, Prot::RWX, RegionKind::Ram)
            .unwrap();
    }
    let backed = if bytes == 32 { 16 } else { 8 };
    let operand = if mmio { MMIO } else { SPAN } - backed as u64;
    let mut a = CodeAssembler::new(64).unwrap();
    let src = if distinct { 1 } else { 0 };
    let (initial, memory, mut expected) = match case {
        // SDM Vol 2A §3.3, DPPS Operation (VEX.256): four selected products are
        // summed and broadcast independently in each 128-bit half.
        VectorRead::Dpps => {
            if bytes == 32 {
                a.vdpps(
                    ymm0,
                    if distinct { ymm1 } else { ymm0 },
                    ymmword_ptr(rax),
                    0xffu32,
                )
                .unwrap();
            } else {
                a.vdpps(
                    xmm0,
                    if distinct { xmm1 } else { xmm0 },
                    xmmword_ptr(rax),
                    0xffu32,
                )
                .unwrap();
            }
            (
                [splat(1.0), splat(3.0)],
                [splat(2.0), splat(2.0)],
                [splat(8.0), splat(24.0)],
            )
        }
        // SDM Vol 2B §4.3, PSIGNB/PSIGNW/PSIGND Operation (VPSIGNB): negative
        // control bytes negate source bytes exactly once.
        VectorRead::Psign => {
            if bytes == 32 {
                a.vpsignb(ymm0, if distinct { ymm1 } else { ymm0 }, ymmword_ptr(rax))
                    .unwrap();
            } else {
                a.vpsignb(xmm0, if distinct { xmm1 } else { xmm0 }, xmmword_ptr(rax))
                    .unwrap();
            }
            (
                [u128::from_le_bytes([5; 16]), u128::from_le_bytes([7; 16])],
                [u128::MAX; 2],
                [
                    u128::from_le_bytes([0xfb; 16]),
                    u128::from_le_bytes([0xf9; 16]),
                ],
            )
        }
    };
    // SDM Vol 2A §3.3, DPPS Operation; Vol 2B §4.3, PSIGNB/PSIGNW/PSIGND
    // Operation: VEX.128 clears bits 255:128 on completion.
    if bytes == 16 {
        expected[1] = 0;
    }
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    vm.write_bytes(operand, &memory[0].to_le_bytes()[..backed])
        .unwrap();
    if !mmio {
        for (i, lane) in memory.iter().enumerate() {
            vm.write_bytes(VALID + i as u64 * 16, &lane.to_le_bytes())
                .unwrap();
        }
    }
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, operand);
    let destination = if distinct {
        [0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00, u128::MAX]
    } else {
        initial
    };
    cpu.set_xmm(0, destination[0]);
    cpu.set_ymm_hi(0, destination[1]);
    cpu.set_xmm(src, initial[0]);
    cpu.set_ymm_hi(src, initial[1]);
    let mut trapped = Vec::new();
    if mmio {
        for offset in (backed..bytes).step_by(8) {
            let exit = cpu.run(&vm, None);
            assert!(
                matches!(exit, Exit::MmioRead { addr, size: 8, .. } if addr == operand + offset as u64),
                "expected the next high-half transfer, got {exit:?}"
            );
            assert_eq!(cpu.reg(Reg::Rip), CODE);
            trapped.push([cpu.xmm(0), cpu.ymm_hi(0)]);
            cpu.complete_mmio_read((memory[offset / 16] >> ((offset % 16) * 8)) as u64);
        }
    } else {
        let exit = cpu.run(&vm, None);
        assert!(
            matches!(exit, Exit::UnmappedMemory { addr: SPAN, .. }),
            "expected a fault on the high half, got {exit:?}"
        );
        assert_eq!(cpu.reg(Reg::Rip), CODE);
        trapped.push([cpu.xmm(0), cpu.ymm_hi(0)]);
        // Repair the operand address so both backends can retry within the fixed span.
        cpu.set_reg(Reg::Rax, VALID);
    }
    assert!(matches!(cpu.run(&vm, None), Exit::Hlt), "retry must finish");
    assert_eq!(
        [cpu.xmm(0), cpu.ymm_hi(0)],
        expected,
        "retry must use the original source exactly once"
    );
    if distinct {
        assert_eq!([cpu.xmm(src), cpu.ymm_hi(src)], initial, "source preserved");
    }
    for state in trapped {
        assert_eq!(
            state, destination,
            "a failed load must leave both halves intact"
        );
    }
}

#[test]
fn straddling_vdpps_retries_once_interp() {
    aliased_wide_read_retries(Box::new(InterpreterBackend), VectorRead::Dpps, false);
}

#[test]
fn straddling_vdpps_retries_once_jit() {
    aliased_wide_read_retries(Box::new(JitBackend::new()), VectorRead::Dpps, false);
}

#[test]
fn straddling_vpsignb_retries_once_interp() {
    aliased_wide_read_retries(Box::new(InterpreterBackend), VectorRead::Psign, false);
}

#[test]
fn straddling_vpsignb_retries_once_jit() {
    aliased_wide_read_retries(Box::new(JitBackend::new()), VectorRead::Psign, false);
}

#[test]
fn mmio_vdpps_retries_once_interp() {
    aliased_wide_read_retries(Box::new(InterpreterBackend), VectorRead::Dpps, true);
}

#[test]
fn mmio_vdpps_retries_once_jit() {
    aliased_wide_read_retries(Box::new(JitBackend::new()), VectorRead::Dpps, true);
}

#[test]
fn mmio_vpsignb_retries_once_interp() {
    aliased_wide_read_retries(Box::new(InterpreterBackend), VectorRead::Psign, true);
}

#[test]
fn mmio_vpsignb_retries_once_jit() {
    aliased_wide_read_retries(Box::new(JitBackend::new()), VectorRead::Psign, true);
}

/// SDM Vol 3A §§7.5–7.6: a faulting store leaves the pre-instruction state intact.
fn straddling_wide_store_leaves_memory_untouched(backend: Box<dyn Backend>) {
    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, SPAN as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.vmovdqu(ymmword_ptr(rax), ymm0).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    for backed in [16, 8, 24] {
        let operand = SPAN - backed;
        let sentinel = vec![0xa5; backed as usize];
        vm.write_bytes(operand, &sentinel).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        cpu.set_reg(Reg::Rax, operand);
        cpu.set_xmm(0, u128::from_le_bytes([1; 16]));
        cpu.set_ymm_hi(0, u128::from_le_bytes([2; 16]));
        let exit = cpu.run(&vm, None);
        assert!(
            matches!(
                exit,
                Exit::UnmappedMemory {
                    addr: SPAN,
                    access: x86jit_core::AccessKind::Write,
                    ..
                }
            ),
            "expected a store fault at the span end, got {exit:?}"
        );
        assert_eq!(cpu.reg(Reg::Rip), CODE);
        let mut actual = vec![0; backed as usize];
        vm.read_bytes(operand, &mut actual).unwrap();
        assert_eq!(actual, sentinel, "no part of a faulting store may commit");
    }
}

#[test]
fn straddling_wide_store_leaves_memory_untouched_interp() {
    straddling_wide_store_leaves_memory_untouched(Box::new(InterpreterBackend));
}

#[test]
fn straddling_wide_store_leaves_memory_untouched_jit() {
    straddling_wide_store_leaves_memory_untouched(Box::new(JitBackend::new()));
}

fn wide_store_to_mmio_completes(backend: Box<dyn Backend>) {
    const MMIO: u64 = 0x4000;
    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.vmovdqu(ymmword_ptr(rax), ymm0).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    // Include a 128-bit lane split between RAM and MMIO: probes must use the
    // same transfer boundaries as vstore rather than requiring one region per lane.
    for ram_bytes in [0, 8] {
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        cpu.set_reg(Reg::Rax, MMIO - ram_bytes);
        let values = [1u64, 2, 3, 4];
        cpu.set_xmm(0, (values[0] as u128) | ((values[1] as u128) << 64));
        cpu.set_ymm_hi(0, (values[2] as u128) | ((values[3] as u128) << 64));
        for (i, &expected) in values.iter().enumerate().skip(ram_bytes as usize / 8) {
            let exit = cpu.run(&vm, None);
            assert!(
                matches!(exit, Exit::MmioWrite { addr, size: 8, value, .. }
                    if addr == MMIO - ram_bytes + i as u64 * 8 && value == expected),
                "expected the next store transfer with its own value, got {exit:?}"
            );
            cpu.complete_mmio_write();
        }
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt), "store must finish");
        if ram_bytes != 0 {
            let mut actual = [0; 8];
            vm.read_bytes(MMIO - ram_bytes, &mut actual).unwrap();
            assert_eq!(actual, values[0].to_le_bytes());
        }
    }
}

#[test]
fn wide_store_to_mmio_completes_interp() {
    wide_store_to_mmio_completes(Box::new(InterpreterBackend));
}

#[test]
fn wide_store_to_mmio_completes_jit() {
    wide_store_to_mmio_completes(Box::new(JitBackend::new()));
}

macro_rules! distinct_vector_read_test {
    ($name:ident, $backend:expr, $case:ident, $mmio:expr, $bytes:expr) => {
        #[test]
        fn $name() {
            vector_read_retries(Box::new($backend), VectorRead::$case, $mmio, $bytes, true);
        }
    };
}

distinct_vector_read_test!(
    distinct_vdpps256_fault_interp,
    InterpreterBackend,
    Dpps,
    false,
    32
);
distinct_vector_read_test!(
    distinct_vdpps256_fault_jit,
    JitBackend::new(),
    Dpps,
    false,
    32
);
distinct_vector_read_test!(
    distinct_vdpps128_fault_interp,
    InterpreterBackend,
    Dpps,
    false,
    16
);
distinct_vector_read_test!(
    distinct_vdpps128_fault_jit,
    JitBackend::new(),
    Dpps,
    false,
    16
);
distinct_vector_read_test!(
    distinct_vdpps256_mmio_interp,
    InterpreterBackend,
    Dpps,
    true,
    32
);
distinct_vector_read_test!(
    distinct_vdpps256_mmio_jit,
    JitBackend::new(),
    Dpps,
    true,
    32
);
distinct_vector_read_test!(
    distinct_vdpps128_mmio_interp,
    InterpreterBackend,
    Dpps,
    true,
    16
);
distinct_vector_read_test!(
    distinct_vdpps128_mmio_jit,
    JitBackend::new(),
    Dpps,
    true,
    16
);
distinct_vector_read_test!(
    distinct_vpsignb256_fault_interp,
    InterpreterBackend,
    Psign,
    false,
    32
);
distinct_vector_read_test!(
    distinct_vpsignb256_fault_jit,
    JitBackend::new(),
    Psign,
    false,
    32
);
distinct_vector_read_test!(
    distinct_vpsignb128_fault_interp,
    InterpreterBackend,
    Psign,
    false,
    16
);
distinct_vector_read_test!(
    distinct_vpsignb128_fault_jit,
    JitBackend::new(),
    Psign,
    false,
    16
);
distinct_vector_read_test!(
    distinct_vpsignb256_mmio_interp,
    InterpreterBackend,
    Psign,
    true,
    32
);
distinct_vector_read_test!(
    distinct_vpsignb256_mmio_jit,
    JitBackend::new(),
    Psign,
    true,
    32
);
distinct_vector_read_test!(
    distinct_vpsignb128_mmio_interp,
    InterpreterBackend,
    Psign,
    true,
    16
);
distinct_vector_read_test!(
    distinct_vpsignb128_mmio_jit,
    JitBackend::new(),
    Psign,
    true,
    16
);

// SDM Vol 3A §§7.5–7.6: faults restore pre-instruction state and save the
// faulting RIP. MMIO deferral follows the same commit-last contract (spec.md §16).
fn distinct_memory_source_preserves_state(
    backend: Box<dyn Backend>,
    assemble: impl Fn(&mut CodeAssembler),
    bytes: u64,
    crossing: bool,
    mmio: bool,
) {
    const MMIO: u64 = 0x4000;
    const VALID: u64 = 0x8000;
    let boundary = if mmio { MMIO } else { SPAN };
    let backed = if crossing { bytes / 2 } else { 0 };
    let operand = boundary - backed;
    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, boundary as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    if mmio {
        vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        vm.map(VALID, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
    }
    let mut a = CodeAssembler::new(64).unwrap();
    assemble(&mut a);
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    let sentinel = vec![0xa5; boundary as usize];
    // Snapshot all data RAM, including both sides of the repaired operand.
    vm.write_bytes(0x2000, &sentinel[0x2000..]).unwrap();
    vm.write_bytes(VALID, &[0x40; 16]).unwrap();
    let mut before = vec![0; boundary as usize];
    vm.read_bytes(0, &mut before).unwrap();
    let mut valid_before = [0; 0x1000];
    if mmio {
        vm.read_bytes(VALID, &mut valid_before).unwrap();
    }
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rax, operand);
    let destination = [0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00, u128::MAX];
    let source = [splat(1.0), splat(3.0)];
    cpu.set_xmm(0, destination[0]);
    cpu.set_ymm_hi(0, destination[1]);
    cpu.set_xmm(1, source[0]);
    cpu.set_ymm_hi(1, source[1]);
    for transfer in 0..if mmio { bytes.div_ceil(8) } else { 1 } {
        let exit = cpu.run(&vm, None);
        if mmio {
            assert!(
                matches!(exit, Exit::MmioRead { addr, size, .. }
                if addr == operand + transfer * 8 && u64::from(size) == bytes.min(8)),
                "{exit:?}"
            );
        } else {
            assert!(matches!(exit, Exit::UnmappedMemory { .. }), "{exit:?}");
        }
        assert_eq!(cpu.reg(Reg::Rip), CODE);
        assert_eq!([cpu.xmm(0), cpu.ymm_hi(0)], destination);
        assert_eq!([cpu.xmm(1), cpu.ymm_hi(1)], source);
        if mmio {
            cpu.complete_mmio_read(0x4040_4040_4040_4040);
        }
    }
    assert_eq!(cpu.reg(Reg::Rip), CODE);
    assert_eq!([cpu.xmm(0), cpu.ymm_hi(0)], destination);
    assert_eq!([cpu.xmm(1), cpu.ymm_hi(1)], source);
    let mut after = vec![0; boundary as usize];
    vm.read_bytes(0, &mut after).unwrap();
    assert_eq!(after, before, "a deferred read must leave memory intact");
    if mmio {
        let mut valid_after = [0; 0x1000];
        vm.read_bytes(VALID, &mut valid_after).unwrap();
        assert_eq!(valid_after, valid_before);
    }
    {
        // Retry with a valid operand and compare with a fresh execution from the
        // same pre-instruction state, including the scalar merge source.
        if !mmio {
            cpu.set_reg(Reg::Rax, VALID);
        }
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        let mut control = vm.new_vcpu();
        control.set_reg(Reg::Rip, CODE);
        control.set_reg(Reg::Rax, VALID);
        control.set_xmm(0, destination[0]);
        control.set_ymm_hi(0, destination[1]);
        control.set_xmm(1, source[0]);
        control.set_ymm_hi(1, source[1]);
        assert!(matches!(control.run(&vm, None), Exit::Hlt));
        assert_eq!(
            [cpu.xmm(0), cpu.ymm_hi(0)],
            [control.xmm(0), control.ymm_hi(0)]
        );
    }
}

macro_rules! distinct_memory_source_tests {
    ($name:ident, $bytes:expr, $assemble:expr) => {
        mod $name {
            use super::*;
            macro_rules! case {
                ($test:ident, $backend:expr, $crossing:expr, $mmio:expr) => {
                    #[test]
                    fn $test() {
                        distinct_memory_source_preserves_state(
                            Box::new($backend),
                            $assemble,
                            $bytes,
                            $crossing,
                            $mmio,
                        );
                    }
                };
            }
            case!(unmapped_interp, InterpreterBackend, false, false);
            case!(unmapped_jit, JitBackend::new(), false, false);
            case!(straddling_interp, InterpreterBackend, true, false);
            case!(straddling_jit, JitBackend::new(), true, false);
            case!(mmio_interp, InterpreterBackend, false, true);
            case!(mmio_jit, JitBackend::new(), false, true);
        }
    };
}

distinct_memory_source_tests!(precise_logic, 16, |a| {
    a.vpxor(xmm0, xmm1, xmmword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_packed, 16, |a| {
    a.vpaddd(xmm0, xmm1, xmmword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_round_ss, 4, |a| {
    a.vroundss(xmm0, xmm1, dword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_round_sd, 8, |a| {
    a.vroundsd(xmm0, xmm1, qword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_rndscale_ss, 4, |a| {
    a.vrndscaless(xmm0, xmm1, dword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_rndscale_sd, 8, |a| {
    a.vrndscalesd(xmm0, xmm1, qword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_movlps, 8, |a| {
    a.vmovlps_3(xmm0, xmm1, qword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_movhps, 8, |a| {
    a.vmovhps_3(xmm0, xmm1, qword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_movlpd, 8, |a| {
    a.vmovlpd_3(xmm0, xmm1, qword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_movhpd, 8, |a| {
    a.vmovhpd_3(xmm0, xmm1, qword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_float_ps, 16, |a| {
    a.vaddps(xmm0, xmm1, xmmword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_float_pd, 16, |a| {
    a.vaddpd(xmm0, xmm1, xmmword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_float_ss, 4, |a| {
    a.vaddss(xmm0, xmm1, dword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_float_sd, 8, |a| {
    a.vaddsd(xmm0, xmm1, qword_ptr(rax)).unwrap();
});
distinct_memory_source_tests!(precise_cmp_ps, 16, |a| {
    a.vcmpps(xmm0, xmm1, xmmword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_cmp_pd, 16, |a| {
    a.vcmppd(xmm0, xmm1, xmmword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_cmp_ss, 4, |a| {
    a.vcmpss(xmm0, xmm1, dword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_cmp_sd, 8, |a| {
    a.vcmpsd(xmm0, xmm1, qword_ptr(rax), 0u32).unwrap();
});
distinct_memory_source_tests!(precise_pshufb, 16, |a| {
    a.vpshufb(xmm0, xmm1, xmmword_ptr(rax)).unwrap();
});

/// SDM Vol 3A §§7.5–7.6: a faulting SSE store leaves memory unchanged.
fn straddling_xmm_store_is_atomic(backend: Box<dyn Backend>) {
    let mut vm = Vm::with_backend(VmConfig::flat(SPAN), backend);
    vm.map(0, SPAN as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.movdqu(xmmword_ptr(rax), xmm0).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    for backed in [8, 4, 12] {
        let operand = SPAN - backed;
        let sentinel = vec![0xa5; backed as usize];
        vm.write_bytes(operand, &sentinel).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        cpu.set_reg(Reg::Rax, operand);
        cpu.set_xmm(0, u128::from_le_bytes([1; 16]));
        let exit = cpu.run(&vm, None);
        assert!(
            matches!(
                exit,
                Exit::UnmappedMemory {
                    access: x86jit_core::AccessKind::Write,
                    ..
                }
            ),
            "{exit:?}"
        );
        assert_eq!(cpu.reg(Reg::Rip), CODE);
        let mut actual = vec![0; backed as usize];
        vm.read_bytes(operand, &mut actual).unwrap();
        assert_eq!(
            actual, sentinel,
            "no part of a faulting SSE store may commit"
        );
    }
}
#[test]
fn precise_xmm_store_interp() {
    straddling_xmm_store_is_atomic(Box::new(InterpreterBackend));
}
#[test]
fn precise_xmm_store_jit() {
    straddling_xmm_store_is_atomic(Box::new(JitBackend::new()));
}
