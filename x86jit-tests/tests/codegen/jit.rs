//! JIT config-matrix acceptance (M4, testing.md §8.1): the Cranelift backend must
//! produce identical state to the interpreter on every input. The interpreter is
//! the oracle for the JIT (§8).

use iced_x86::code_asm::*;
use x86jit_core::jit_abi::run_compiled;
use x86jit_core::lift::{lift_block, CpuMode, FetchAddr, LiftError};
use x86jit_core::GuestCpuFeatures;
use x86jit_core::{
    CachedBlock, Exit, InterpreterBackend, Prot, Reg, RegionKind, StepResult, Vm, VmConfig,
};
use x86jit_cranelift::{HostTarget, JitBackend};
use x86jit_tests::compare::{check, compare};
use x86jit_tests::oracle::{
    run_with_backend, run_with_backend_features, run_with_backend_inspected, InterpreterOracle,
    Oracle, VectorInput,
};
use x86jit_tests::snippets::{
    atomics_body, bit_test_body, bitscan_cdq_body, float_packed_body, float_scalar_body,
    sse_half_body, sse_shuffle_cmp_body, sse_string_body, x87_body, x87_fldenv_body, SCRATCH,
};
use x86jit_tests::vector::{
    CpuSnapshot, ExitKind, FlagName, MemChunk, MemKind, RunSpec, TestVector,
};

const CODE: u64 = 0x1000;
const SCRATCH_LEN: usize = 0x1000;

/// Assemble a snippet, run it on the interpreter and the JIT, assert identical
/// final state (undefined flags masked), HLT completion, and compiled computation.
/// Shared semantic helpers require an explicit `SharedSemantics` expectation.
fn jit_eq_interp(
    build: impl FnOnce(&mut CodeAssembler),
    init: impl FnOnce(&mut CpuSnapshot),
    dont_care: &[FlagName],
) {
    jit_eq_interp_features(GuestCpuFeatures::default(), build, init, dont_care);
}

/// The standard snippet layout: code at `CODE`, a zeroed RW scratch page at `SCRATCH`,
/// run until exit.
fn vector_input(
    build: impl FnOnce(&mut CodeAssembler),
    init: impl FnOnce(&mut CpuSnapshot),
) -> VectorInput {
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();

    let mut cpu = CpuSnapshot {
        rip: CODE,
        ..Default::default()
    };
    init(&mut cpu);

    VectorInput {
        cpu_init: cpu,
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: SCRATCH,
                bytes: vec![0u8; SCRATCH_LEN],
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    }
}

/// As [`jit_eq_interp`] but with an explicit guest CPU feature set, so an AVX-512
/// snippet can run under `GuestCpuFeatures::v4()`.
fn jit_eq_interp_features(
    features: GuestCpuFeatures,
    build: impl FnOnce(&mut CodeAssembler),
    init: impl FnOnce(&mut CpuSnapshot),
    dont_care: &[FlagName],
) {
    compare_snippet(features, build, init, dont_care, None, ExitKind::Hlt);
}

/// These ops lift, but their computation in compiled code calls the interpreter.
/// Pin that limitation exactly: a new helper or a new direct lowering needs review.
/// `oracle` names an independent semantic check, or explicitly records its absence.
struct SharedSemantics {
    ops: &'static str,
    helpers: &'static [(&'static str, u64)],
    oracle: &'static str,
}

fn jit_shared_helpers_eq_interp(
    shared: SharedSemantics,
    features: GuestCpuFeatures,
    build: impl FnOnce(&mut CodeAssembler),
    init: impl FnOnce(&mut CpuSnapshot),
    dont_care: &[FlagName],
) {
    assert!(!shared.ops.is_empty() && !shared.oracle.is_empty());
    compare_snippet(
        features,
        build,
        init,
        dont_care,
        Some(shared),
        ExitKind::Hlt,
    );
}

fn assert_compiled(vm: &Vm) {
    let stats = vm.cache_stats();
    assert_eq!(stats.interpreted_entries, 0, "JIT fell back to interpreter");
    assert!(
        stats.compiled_entries + stats.region_entries > 0,
        "JIT compiled no code"
    );
}

fn semantic_helpers(vm: &Vm) -> Vec<(&'static str, u64)> {
    let mut helpers: Vec<_> = vm
        .backend()
        .helper_calls()
        .into_iter()
        // Store invalidation is bookkeeping, not shared instruction computation.
        .filter(|(name, _)| *name != "note_write_helper")
        .collect();
    helpers.sort_unstable();
    helpers
}

fn compare_snippet(
    features: GuestCpuFeatures,
    build: impl FnOnce(&mut CodeAssembler),
    init: impl FnOnce(&mut CpuSnapshot),
    dont_care: &[FlagName],
    shared: Option<SharedSemantics>,
    expected_exit: ExitKind,
) {
    let input = vector_input(build, init);
    let interp = run_with_backend_features(&input, Box::new(InterpreterBackend), features);
    assert_eq!(
        interp.exit, expected_exit,
        "interpreter did not reach expected terminator"
    );
    let mut helpers = Vec::new();
    let jit = run_with_backend_inspected(
        &input,
        Box::new(JitBackend::new()),
        features,
        CpuMode::Long64,
        |vm| {
            assert_compiled(vm);
            helpers = semantic_helpers(vm);
        },
    );

    assert_eq!(
        jit.exit, expected_exit,
        "JIT did not reach expected terminator"
    );
    if let Some(shared) = shared {
        assert_eq!(
            helpers, shared.helpers,
            "{}: expected unsupported direct JIT computation changed; semantic oracle: {}",
            shared.ops, shared.oracle
        );
    } else {
        assert!(helpers.is_empty(), "shared interpreter helpers: {helpers:?}; name the ops and their semantic oracle explicitly");
    }
    if let Some(d) = compare(&interp, &jit, dont_care) {
        panic!("JIT diverges from interpreter:\n{d}");
    }
}

#[test]
#[should_panic(expected = "interpreter did not reach expected terminator")]
fn comparator_rejects_expected_unsupported_vpmovm2d() {
    let build = |a: &mut CodeAssembler| {
        a.vpmovm2d(zmm0, k1).unwrap();
        a.hlt().unwrap();
    };
    let input = vector_input(build, |_| {});
    let mut vm = Vm::new(VmConfig::flat(0x2000));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &input.mem_init[0].bytes).unwrap();
    assert!(
        matches!(
            x86jit_core::lift::lift_one(vm.memory(), FetchAddr::flat(CODE), CpuMode::Long64),
            Err(LiftError::Unsupported { .. })
        ),
        "VPMOVM2D is expected unsupported; review this witness if it starts lifting"
    );
    for backend in [
        Box::new(InterpreterBackend) as Box<dyn x86jit_core::Backend>,
        Box::new(JitBackend::new()),
    ] {
        let out = run_with_backend_features(&input, backend, GuestCpuFeatures::v4());
        assert_eq!(
            out.exit,
            ExitKind::UnknownInstruction { addr: CODE },
            "VPMOVM2D expected unsupported"
        );
    }
    jit_eq_interp_features(GuestCpuFeatures::v4(), build, |_| {}, &[]);
}

#[test]
#[should_panic(expected = "interpreter did not reach expected terminator")]
fn comparator_rejects_matching_exceptions() {
    jit_eq_interp(
        |a| {
            a.ud2().unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
#[should_panic(expected = "shared interpreter helpers")]
fn comparator_rejects_unacknowledged_shared_semantics() {
    jit_eq_interp(
        |a| {
            a.cpuid().unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
#[should_panic(expected = "JIT fell back to interpreter")]
fn comparator_rejects_interpreter_fallback() {
    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    // Cold tiered code is interpreted: the execution check must reject it.
    vm.set_tier_up_after(Some(100));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &[0xb8, 5, 0, 0, 0, 0xf4]).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    assert!(matches!(cpu.run(&vm, Some(10)), Exit::Hlt));
    assert_compiled(&vm);
}

#[test]
#[should_panic(expected = "expected unsupported direct JIT computation changed")]
fn comparator_rejects_a_stale_shared_helper_expectation() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "CPUID",
            helpers: &[("cpuid_helper", 1)],
            oracle: "negative control: stand in for a newly inlined CPUID",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(eax, 5).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn mov_and_zero_extend() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0xFFFF_FFFF_FFFF_FFFFu64).unwrap();
            a.mov(eax, 5i32).unwrap();
            a.mov(cx, 0x1234i32).unwrap(); // 16-bit preserves upper
            a.hlt().unwrap();
        },
        |c| c.gpr[1] = 0xAAAA_BBBB_CCCC_DDDD,
        &[],
    );
}

/// Prefetch (`0F 18`) is a pure cache hint: it lifts to a no-op, never faults on its
/// memory operand, and execution continues past it identically under interp and JIT.
/// Go's runtime memmove emits it — a real caddy binary trapped here.
#[test]
fn prefetch_is_a_noop() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.prefetcht0(byte_ptr(rax)).unwrap();
            a.prefetchnta(byte_ptr(rax + 8)).unwrap();
            a.prefetchw(byte_ptr(rax + 16)).unwrap();
            a.mov(ecx, 42i32).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn fwait_is_a_noop() {
    // 0x9B (FWAIT/WAIT) lifts to zero IR ops, so the JIT must produce the same
    // state as the interpreter with no codegen for it.
    jit_eq_interp(
        |a| {
            a.mov(eax, 41i32).unwrap();
            a.wait().unwrap(); // 0x9B
            a.inc(eax).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn add_sub_flags() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0x7FFF_FFFFi32).unwrap();
            a.add(eax, 1i32).unwrap(); // OF, SF
            a.mov(ebx, 0i32).unwrap();
            a.sub(ebx, 1i32).unwrap(); // CF, SF
            a.cmp(eax, eax).unwrap(); // ZF
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// The JIT assembles the flag byte from its own materialized flag state — including PF
/// and AF, which are stored as SOURCES and so have to be derived on this path — while
/// the interpreter goes through `Flags::to_flags16`. Two independent constructions of
/// the same byte is exactly what this comparison is for.
#[test]
fn lahf_sahf_round_trip() {
    // CF(0), PF(2), AF(4), ZF(6), SF(7) individually, then none and all.
    for byte in [0x00u64, 0x01, 0x04, 0x10, 0x40, 0x80, 0xD5, 0xFF] {
        jit_eq_interp(
            |a| {
                a.mov(rax, byte << 8).unwrap();
                a.sahf().unwrap();
                a.lahf().unwrap();
                a.hlt().unwrap();
            },
            |_| {},
            &[],
        );
    }
}

/// `sahf` writes CF/PF/AF/ZF/SF only; OF must come through untouched.
#[test]
fn sahf_preserves_overflow() {
    jit_eq_interp(
        |a| {
            a.mov(eax, i32::MAX).unwrap();
            a.add(eax, 1i32).unwrap(); // OF=1
            a.mov(rax, 0u64).unwrap();
            a.sahf().unwrap(); // clears CF/PF/AF/ZF/SF, must leave OF set
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// `lahf` on genuinely computed flags, not on a byte a `sahf` just planted.
#[test]
fn lahf_captures_computed_flags() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0xFFFF_FFFFu32 as i32).unwrap();
            a.add(eax, 1i32).unwrap(); // CF=1 ZF=1 PF=1 AF=1
            a.lahf().unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn adc_sbb_chain() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0xFFFF_FFFF_FFFF_FFFFu64).unwrap();
            a.add(rax, 1i32).unwrap();
            a.mov(rcx, 5u64).unwrap();
            a.adc(rcx, 0i32).unwrap();
            a.mov(edx, 0i32).unwrap();
            a.sub(edx, 1i32).unwrap();
            a.mov(esi, 10i32).unwrap();
            a.sbb(esi, 3i32).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn logic_inc_dec_neg_not() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0xF0F0i32).unwrap();
            a.and(eax, 0x0FF0i32).unwrap();
            a.or(eax, 0x0003i32).unwrap();
            a.xor(eax, 0x00FFi32).unwrap();
            a.inc(eax).unwrap();
            a.dec(eax).unwrap();
            a.neg(eax).unwrap();
            a.not(eax).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[FlagName::Af],
    );
}

#[test]
fn extend_and_convert() {
    jit_eq_interp(
        |a| {
            a.mov(ebx, 0x80i32).unwrap();
            a.movzx(eax, bl).unwrap();
            a.movsx(ecx, bl).unwrap();
            a.mov(eax, -3i32).unwrap();
            a.movsxd(rdx, eax).unwrap();
            a.cdqe().unwrap();
            a.mov(rax, 0xFFFF_FFFF_FFFF_FFFFu64).unwrap();
            a.cqo().unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn addressing_load_store() {
    jit_eq_interp(
        |a| {
            a.mov(rbx, 0x10u64).unwrap();
            a.mov(rcx, 0x3u64).unwrap();
            a.lea(rax, qword_ptr(rbx + rcx * 4 + 8)).unwrap();
            a.mov(rax, 0x1122_3344_5566_7788u64).unwrap();
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rdx, qword_ptr(SCRATCH)).unwrap();
            a.mov(byte_ptr(SCRATCH + 16), 0xABi32).unwrap();
            a.movzx(esi, byte_ptr(SCRATCH + 16)).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn conditional_loop_and_setcc_cmov() {
    jit_eq_interp(
        |a| {
            let mut top = a.create_label();
            a.mov(ecx, 5i32).unwrap();
            a.mov(eax, 0i32).unwrap();
            a.set_label(&mut top).unwrap();
            a.add(eax, ecx).unwrap();
            a.sub(ecx, 1i32).unwrap();
            a.jnz(top).unwrap();
            a.cmp(eax, 10i32).unwrap();
            a.setg(bl).unwrap();
            a.mov(edx, 0x1111i32).unwrap();
            a.mov(esi, 0x2222i32).unwrap();
            a.cmovg(edx, esi).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn shifts_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0x8001_0003u32 as i32).unwrap();
            a.shl(eax, 1i32).unwrap();
            a.shr(eax, 3i32).unwrap();
            a.sar(eax, 2i32).unwrap();
            a.mov(rbx, 0xFF00_0000_0000_00F0u64).unwrap();
            a.sar(rbx, 4i32).unwrap();
            a.mov(ecx, 5i32).unwrap();
            a.mov(edx, 0x1234i32).unwrap();
            a.shl(edx, cl).unwrap(); // shift by CL
            a.shr(edx, 0i32).unwrap(); // count 0: flags unchanged
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// `SAL` is the `/6` encoding alias of `SHL` (identical semantics). iced's
/// assembler emits the `/4` form for `.shl(...)`, so the `/6` alias is hand-encoded:
/// `C1 F0 03` = `sal eax, 3` and `D1 E3`→ use `C1 F3 01` = `sal ebx, 1`. Before the
/// fix the alias lifted to `UnknownInstruction`.
#[test]
fn sal_alias_matches_interp() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0x8001_0003u32 as i32).unwrap();
            a.db(&[0xC1, 0xF0, 0x03]).unwrap(); // sal eax, 3  (/6 alias)
            a.mov(ebx, 0x1i32).unwrap();
            a.db(&[0xC1, 0xF3, 0x1F]).unwrap(); // sal ebx, 31 (/6 alias)
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// `bsf`/`bsr` with a zero source set ZF=1 and leave the destination as its
/// prior value (the low `size` bits are preserved; a 32-bit form still zero-extends
/// the upper half through the normal register write). Exercise all three widths for
/// both mnemonics with a zero source so the "keep old dest" path is covered jit==interp.
#[test]
fn bsf_bsr_zero_source_preserves_dest() {
    jit_eq_interp(
        |a| {
            // 64-bit: full register preserved (source rbx = 0).
            a.mov(rax, 0xDEAD_BEEF_1234_5678u64).unwrap();
            a.xor(rbx, rbx).unwrap();
            a.bsf(rax, rbx).unwrap();
            // 32-bit: low 32 preserved, upper 32 zeroed by the write.
            a.mov(rcx, 0xCAFE_F00D_0BAD_C0DEu64).unwrap();
            a.xor(edx, edx).unwrap();
            a.bsr(ecx, edx).unwrap();
            // 16-bit: only the low 16 bits are the destination; upper bits preserved.
            a.mov(rsi, 0x1111_2222_3333_4444u64).unwrap();
            a.xor(edi, edi).unwrap();
            a.bsf(si, di).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// A 66h `push imm16` transfers 2 bytes (not the 8-byte long-mode default),
/// and 66h `leave` (`Leavew`) pops BP 16-bit with SP advancing by 2. Hand-encoded:
/// `66 68 34 12` = `push 0x1234` (imm16), `66 C9` = `leave` (op-size 16).
#[test]
fn op66_push_imm16_and_leave_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rsp, SCRATCH + 0x800).unwrap();
            a.db(&[0x66, 0x68, 0x34, 0x12]).unwrap(); // push imm16 0x1234
            a.movzx(ecx, word_ptr(rsp)).unwrap(); // observe the 2 pushed bytes
                                                  // 66h leave: rbp frame at scratch+0x900 holds a saved value.
            a.mov(rbp, SCRATCH + 0x900).unwrap();
            a.mov(rax, 0x4433_2211_DEAD_BEEFu64).unwrap();
            a.mov(qword_ptr(rbp), rax).unwrap();
            a.db(&[0x66, 0xC9]).unwrap(); // leave (op-size 16)
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn rotates_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0x8000_0001u32 as i32).unwrap();
            a.rol(eax, 1i32).unwrap();
            a.ror(eax, 3i32).unwrap();
            a.mov(rbx, 0x1234_5678_9ABC_DEF0u64).unwrap();
            a.rol(rbx, 13i32).unwrap();
            a.mov(cl, 5i32).unwrap();
            a.mov(edx, 0x00FF_00FFi32).unwrap();
            a.ror(edx, cl).unwrap();
            a.mov(si, 0x1234i32).unwrap();
            a.rol(si, 4i32).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// A variable-count shift/rotate with a runtime count of 0 must leave EVERY
/// flag untouched (§16). The differential suite is blind to this — interp and JIT could
/// be wrong the same way — so this test both asserts jit==interp AND pins the concrete
/// expected flag bits (= the pre-set values, i.e. the hardware truth: flags preserved).
///
/// It also exercises the dangerous elision-liveness direction: `cmp` sets all six flags,
/// then `<shift> reg, cl` (cl == 0) writes none of them, so `cmp`'s flags must NOT be
/// elided as dead — they are still live and observable at the block exit.
#[test]
fn count0_runtime_shift_preserves_flags() {
    // Pre-set a distinctive, self-consistent flag state via `cmp`, then run each
    // variable-count shift/rotate with cl == 0. Every flag must come out unchanged.
    // `cmp 0x80, 0x01` (8-bit): 0x80 - 0x01 = 0x7F. CF=0 (no borrow), ZF=0, SF=0
    // (bit7 of 0x7F is 0), OF=1 (signed -128 - 1 overflows i8), AF=1 (low-nibble
    // borrow: 0x0 - 0x1), PF=0 (0x7F has 7 set bits → odd parity). These are the
    // hardware truth we pin.
    const EXPECT: (bool, bool, bool, bool, bool, bool) =
        //  cf     pf     af    zf     sf     of
        (false, false, true, false, false, true);

    let one_shift = |shift: fn(&mut CodeAssembler)| {
        let build = |a: &mut CodeAssembler| {
            a.xor(ecx, ecx).unwrap(); // cl = 0 — a *runtime* count (a Temp in the IR)
            a.mov(edx, 0x1234_5678i32).unwrap();
            // Establish the known flag state immediately before the shift (nothing
            // between them touches flags), so "flags preserved across a count-0 shift"
            // is exactly what the exit state measures.
            a.mov(al, 0x80i32).unwrap();
            a.cmp(al, 0x01i32).unwrap();
            shift(a); // <shift> edx, cl  with cl == 0 — must touch NO flag
            a.hlt().unwrap();
        };

        let mut asm = CodeAssembler::new(64).unwrap();
        build(&mut asm);
        let code = asm.assemble(CODE).unwrap();
        let input = VectorInput {
            cpu_init: CpuSnapshot {
                rip: CODE,
                ..Default::default()
            },
            mem_init: vec![
                MemChunk {
                    addr: CODE,
                    bytes: code,
                    kind: MemKind::Ram,
                },
                MemChunk {
                    addr: SCRATCH,
                    bytes: vec![0u8; SCRATCH_LEN],
                    kind: MemKind::Ram,
                },
            ],
            entry: CODE,
            run: RunSpec::UntilExit,
        };
        let interp = run_with_backend(&input, Box::new(InterpreterBackend));
        let jit = run_with_backend_inspected(
            &input,
            Box::new(JitBackend::new()),
            GuestCpuFeatures::default(),
            CpuMode::Long64,
            |vm| {
                assert_compiled(vm);
                assert!(semantic_helpers(vm).is_empty());
            },
        );
        assert_eq!(interp.exit, ExitKind::Hlt);
        assert_eq!(jit.exit, ExitKind::Hlt);
        // jit == interp (differential), but that alone can't prove hardware-correctness.
        if let Some(d) = compare(&interp, &jit, &[]) {
            panic!("JIT diverges from interpreter on count-0 shift:\n{d}");
        }
        // Pin the hardware truth: the count-0 shift preserved `cmp`'s exact flags.
        let f = interp.cpu.flags;
        assert_eq!(
            (f.cf, f.pf, f.af, f.zf, f.sf, f.of),
            EXPECT,
            "count-0 shift/rotate must leave all flags at their pre-set (cmp) values"
        );
    };

    one_shift(|a| a.shl(edx, cl).unwrap());
    one_shift(|a| a.shr(edx, cl).unwrap());
    one_shift(|a| a.sar(edx, cl).unwrap());
    one_shift(|a| a.rol(edx, cl).unwrap());
    one_shift(|a| a.ror(edx, cl).unwrap());
    one_shift(|a| a.rcl(edx, cl).unwrap());
    one_shift(|a| a.rcr(edx, cl).unwrap());
}

#[test]
fn carry_rotate_all_cl_counts() {
    // SDM Vol 2B §4.3, RCL/RCR/ROL/ROR, Operation: mask CL to 5/6 bits,
    // reduce byte/word counts modulo 9/17, and rotate the operand together with CF.
    for size in [1u8, 2, 4, 8] {
        let width = u32::from(size) * 8;
        let mask = (1u128 << width) - 1;
        let ring_mask = (1u128 << (width + 1)) - 1;
        for left in [false, true] {
            let mut code = match size {
                2 => vec![0x66],
                8 => vec![0x48],
                _ => vec![],
            };
            code.extend([
                if size == 1 { 0xd2 } else { 0xd3 },
                if left { 0xd0 } else { 0xd8 },
                0xf4,
            ]);
            for backend in [
                Box::new(InterpreterBackend) as Box<dyn x86jit_core::Backend>,
                Box::new(JitBackend::with_opt_level(x86jit_cranelift::OptLevel::None)),
                Box::new(JitBackend::with_opt_level(
                    x86jit_cranelift::OptLevel::Speed,
                )),
            ] {
                let mut vm = Vm::with_backend(VmConfig::flat(0x2000), backend);
                vm.map(CODE, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
                vm.write_bytes(CODE, &code).unwrap();
                for carry in [false, true] {
                    for count in 0..=255u64 {
                        let initial = 0x8192_a3b4_c5d6_e7f8u64;
                        let n = (count as u32 & if size == 8 { 63 } else { 31 }) % (width + 1);
                        let ring = ((u128::from(initial) & mask) << 1) | u128::from(carry);
                        let rotated = if n == 0 {
                            ring
                        } else if left {
                            ((ring << n) | (ring >> (width + 1 - n))) & ring_mask
                        } else {
                            ((ring >> n) | (ring << (width + 1 - n))) & ring_mask
                        };
                        let mut cpu = vm.new_vcpu();
                        cpu.set_reg(Reg::Rip, CODE);
                        cpu.set_reg(Reg::Rax, initial);
                        cpu.set_reg(Reg::Rcx, count);
                        cpu.set_flags(
                            x86jit_tests::vector::SnapFlags::from_rflags(0x8d4 | u64::from(carry))
                                .into(),
                        );
                        let flags = cpu.flags();
                        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
                        assert_eq!(
                            (u128::from(cpu.reg(Reg::Rax)) & mask, cpu.flags().cf),
                            (rotated >> 1, rotated & 1 != 0),
                            "size={size}, left={left}, carry={carry}, count={count}"
                        );
                        if n == 0 {
                            assert_eq!(cpu.flags(), flags);
                        }
                    }
                }
            }
        }
    }
}

/// A flag *read* AFTER a possibly-no-op variable-count shift. Here
/// `cmp` is NOT the block's last flag writer, so plain dead-flag elision would treat the
/// intervening `shl edx, cl` as a definite CF/SF/ZF/... clobber and drop `cmp`'s flags as
/// dead. But with cl == 0 the shift writes nothing, so `setcc`/`cmovcc` must observe
/// `cmp`'s flags — the earlier producer is still live. This is the case the block-boundary
/// "everything live" rule does NOT cover. `elide_dead_flags` runs at JIT translation
/// time on a copy; interpreter and cached IR retain architectural masks.
#[test]
fn count0_shift_keeps_prior_flags_live_for_later_read() {
    let build = |a: &mut CodeAssembler| {
        a.xor(ecx, ecx).unwrap(); // cl = 0 (runtime count)
        a.mov(edx, 0x1234_5678i32).unwrap();
        a.mov(al, 0x80i32).unwrap();
        a.cmp(al, 0x01i32).unwrap(); // CF=0, ZF=0, SF=0, OF=1 (see above)
        a.shl(edx, cl).unwrap(); // cl==0 → writes NO flags; must not elide `cmp`'s
                                 // Materialise the flags into GPRs so they are observable at the exit state.
        a.setb(bl).unwrap(); // CF  -> bl  (expect 0)
        a.sete(bh).unwrap(); // ZF  -> bh  (expect 0)
        a.seto(dil).unwrap(); // OF  -> dil (expect 1)
        a.sets(sil).unwrap(); // SF  -> sil (expect 0)
        a.hlt().unwrap();
    };
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();
    let input = VectorInput {
        cpu_init: CpuSnapshot {
            rip: CODE,
            ..Default::default()
        },
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: SCRATCH,
                bytes: vec![0u8; SCRATCH_LEN],
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    };
    let interp = run_with_backend(&input, Box::new(InterpreterBackend));
    let jit = run_with_backend_inspected(
        &input,
        Box::new(JitBackend::new()),
        GuestCpuFeatures::default(),
        CpuMode::Long64,
        |vm| {
            assert_compiled(vm);
            assert!(semantic_helpers(vm).is_empty());
        },
    );
    assert_eq!(interp.exit, ExitKind::Hlt);
    assert_eq!(jit.exit, ExitKind::Hlt);
    if let Some(d) = compare(&interp, &jit, &[]) {
        panic!("JIT diverges from interpreter on count-0-shift flag read:\n{d}");
    }
    // Hardware truth: the reads see `cmp 0x80,0x01`'s flags, untouched by the count-0 shift.
    let g = interp.cpu.gpr;
    assert_eq!(g[3] & 0xff, 0, "CF (setb bl) must be 0"); // rbx low = bl
    assert_eq!((g[3] >> 8) & 0xff, 0, "ZF (sete bh) must be 0"); // rbx bits 8..16 = bh
    assert_eq!(g[7] & 0xff, 1, "OF (seto dil) must be 1"); // rdi low = dil
    assert_eq!(g[6] & 0xff, 0, "SF (sets sil) must be 0"); // rsi low = sil
}

#[test]
fn mul_imul_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0x0012_3456i32).unwrap();
            a.mov(ebx, 0x0000_789Ai32).unwrap();
            a.mul(ebx).unwrap(); // one-op unsigned -> edx:eax
            a.mov(eax, -100_000i32).unwrap();
            a.mov(ecx, 7i32).unwrap();
            a.imul(ecx).unwrap(); // one-op signed
            a.mov(esi, 0x0001_0000i32).unwrap();
            a.imul_2(esi, esi).unwrap(); // two-op, overflows
            a.imul_3(edi, esi, -3i32).unwrap(); // three-op
            a.mov(rax, 0x1_0000_0000u64).unwrap();
            a.mov(rbx, 0x1_0000_0000u64).unwrap();
            a.mul(rbx).unwrap(); // 64-bit -> rdx=1
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// Non-temporal stores lower to plain stores — `movntdq`/`movntps`/`movntpd`
/// (16-byte vector) and `movnti` (GPR). Store to scratch, read back, jit==interp.
#[test]
fn movnt_stores_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movntdq(xmmword_ptr(rax), xmm1).unwrap();
            a.movntps(xmmword_ptr(rax + 16), xmm1).unwrap();
            a.movntpd(xmmword_ptr(rax + 32), xmm1).unwrap();
            a.movdqu(xmm3, xmmword_ptr(rax)).unwrap();
            a.movdqu(xmm4, xmmword_ptr(rax + 32)).unwrap();
            a.movnti(qword_ptr(rax + 48), rbx).unwrap();
            a.mov(rcx, qword_ptr(rax + 48)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
            c.gpr[3] = 0xDEAD_BEEF_CAFE_F00D;
        },
        &[],
    );
}

/// 8-bit one-operand `mul r/m8` / `imul r/m8` (F6 /4,/5) — AL*src8 → AX (AH:AL), CF/OF
/// from a non-zero AH. Covers no-overflow, overflow, and signed cases. The fuzzer found
/// this form unlifted; this pins the AH:AL + flag semantics.
#[test]
fn mul8_imul8_match_interp() {
    jit_eq_interp(
        |a| {
            // Dirty RAX upper bits so "only AX is written" is observable.
            a.mov(rax, 0x7777_7777_7777_00FFu64).unwrap();
            a.mov(bl, 0x12i32).unwrap();
            a.mul(bl).unwrap(); // 0xFF * 0x12 = 0x11EE -> AX, CF/OF set (AH != 0)
            a.mov(al, 5i32).unwrap();
            a.mov(cl, 6i32).unwrap();
            a.mul(cl).unwrap(); // 30 -> AX, AH == 0 -> CF/OF clear
            a.mov(al, -3i32).unwrap(); // 0xFD
            a.mov(dl, 4i32).unwrap();
            a.imul(dl).unwrap(); // signed -3 * 4 = -12 -> AX = 0xFFF4, CF/OF set
            a.mov(al, 2i32).unwrap();
            a.mov(bl, 3i32).unwrap();
            a.imul(bl).unwrap(); // 6 -> fits in AL, CF/OF clear
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// 8-bit one-operand `div r/m8` / `idiv r/m8` (F6 /6,/7) — AX / src8, quotient
/// → AL, remainder → AH (not the RDX:RAX split). Pins the AX-dividend read + AL:AH pack
/// and the signed path; `dil` reached via REX is the exact retail wall shape. Dirties
/// RAX[63:16] so "only AX read / AL:AH written" is observable across both tiers.
#[test]
fn div8_idiv8_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "div/idiv",
            helpers: &[("div_helper", 4)],
            oracle: "differential.rs::div8_idiv8_match_unicorn (Unicorn)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, 0x7777_7777_7777_0000u64).unwrap();
            a.mov(ax, 1003i32).unwrap();
            a.mov(bl, 10i32).unwrap();
            a.div(bl).unwrap(); // 1003 / 10 = 100 rem 3 -> AL=100, AH=3
            a.mov(ax, (-100i32) & 0xFFFF).unwrap();
            a.mov(dil, (-7i32) & 0xFF).unwrap();
            a.idiv(dil).unwrap(); // signed via dil (REX): -100 / -7 = 14 rem -2
            a.mov(ax, (-100i32) & 0xFFFF).unwrap();
            a.mov(cl, 7i32).unwrap();
            a.idiv(cl).unwrap(); // mixed sign: -100 / 7 = -14 rem -2 -> AL=0xF2, AH=0xFE
            a.mov(ax, 0x7Fu16 as i32).unwrap();
            a.mov(cl, 1i32).unwrap();
            a.div(cl).unwrap(); // 127 / 1 = 127 rem 0 -> AL=0x7F, AH=0
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// Assemble `build` + `hlt`, run it on BOTH the interpreter and the JIT, and assert each
/// tier exits with #DE (vector 0). Shared by the 8-bit divide exception tests so the
/// exception path is oracle-checked on both tiers, not just one.
fn assert_div8_raises_de(build: impl Fn(&mut CodeAssembler)) {
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    for jit in [false, true] {
        let mut vm = if jit {
            Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()))
        } else {
            Vm::new(VmConfig::flat(0x2000))
        };
        vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        let tier = if jit { "jit" } else { "interp" };
        match cpu.run(&vm, Some(100)) {
            Exit::Exception { vector, .. } => assert_eq!(vector, 0, "#DE is vector 0 ({tier})"),
            other => panic!("expected #DE on {tier}, got {other:?}"),
        }
    }
}

/// 8-bit `div r/m8` by zero raises #DE (vector 0), like the wider forms.
#[test]
fn div8_by_zero_raises_de() {
    assert_div8_raises_de(|a| {
        a.mov(ax, 100i32).unwrap();
        a.mov(cl, 0i32).unwrap();
        a.div(cl).unwrap();
    });
}

/// 8-bit `div r/m8` quotient overflow raises #DE. AX=0x2000 / 1 = 0x2000, which
/// does not fit in AL (> 0xFF) — the architecture raises #DE before any register write.
#[test]
fn div8_overflow_raises_de() {
    assert_div8_raises_de(|a| {
        a.mov(ax, 0x2000i32).unwrap();
        a.mov(cl, 1i32).unwrap();
        a.div(cl).unwrap(); // 0x2000 / 1 = 0x2000 -> overflows AL
    });
}

/// 8-bit `idiv r/m8` quotient overflow raises #DE via the SIGNED bound (a
/// separate branch from the unsigned one above). AX=0x8000 = -32768, idiv by 1 = -32768,
/// far outside the signed AL range [-128, 127].
#[test]
fn idiv8_overflow_raises_de() {
    assert_div8_raises_de(|a| {
        a.mov(ax, 0x8000i32).unwrap();
        a.mov(cl, 1i32).unwrap();
        a.idiv(cl).unwrap(); // -32768 / 1 = -32768 -> out of [-128, 127]
    });
}

#[test]
fn div_idiv_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "div/idiv",
            helpers: &[("div_helper", 3)],
            oracle: "differential.rs::div_idiv_match_unicorn (Unicorn)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(edx, 0i32).unwrap();
            a.mov(eax, 1_000_000i32).unwrap();
            a.mov(ecx, 7i32).unwrap();
            a.div(ecx).unwrap(); // unsigned 32
            a.mov(edx, 0i32).unwrap();
            a.mov(rax, 0x1_0000_0000u64).unwrap();
            a.mov(rbx, 3u64).unwrap();
            a.div(rbx).unwrap(); // unsigned 64
            a.mov(eax, -1000i32).unwrap();
            a.mov(edx, -1i32).unwrap(); // sign-extend dividend
            a.mov(esi, 7i32).unwrap();
            a.idiv(esi).unwrap(); // signed 32
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn div_by_zero_raises_de() {
    let mut asm = CodeAssembler::new(64).unwrap();
    asm.mov(edx, 0i32).unwrap();
    asm.mov(eax, 10i32).unwrap();
    asm.mov(ecx, 0i32).unwrap();
    asm.div(ecx).unwrap();
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    match cpu.run(&vm, Some(100)) {
        Exit::Exception { vector, .. } => assert_eq!(vector, 0, "#DE is vector 0"),
        other => panic!("expected #DE, got {other:?}"),
    }
}

#[test]
fn idiv_overflow_raises_de() {
    // 64-bit `idiv` of RDX:RAX = i128::MIN by -1: the quotient (2^127) overflows a
    // signed 64-bit result, so the architecture raises #DE. Regression for the
    // `divide()` checked-div fix — before it, this panicked the host process
    // ("attempt to divide with overflow") instead of yielding an exception exit.
    let mut asm = CodeAssembler::new(64).unwrap();
    asm.mov(rdx, 0x8000_0000_0000_0000u64).unwrap();
    asm.xor(eax, eax).unwrap(); // RAX = 0 -> RDX:RAX = i128::MIN
    asm.mov(rcx, -1i64).unwrap();
    asm.idiv(rcx).unwrap();
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    match cpu.run(&vm, Some(100)) {
        Exit::Exception { vector, .. } => assert_eq!(vector, 0, "#DE is vector 0"),
        other => panic!("expected #DE, got {other:?}"),
    }
}

/// `ud2`/`int3`/`int1` are architectural exceptions, not lift gaps: they must
/// surface as `Exit::Exception` with the right vector (`#UD`=6, `#BP`=3, `#DB`=1),
/// NOT `Exit::UnknownInstruction`. Pinned under both backends so interp and JIT agree
/// on the vector carried out through the MemCtx out-field.
fn assert_trap_vector(code: &[u8], expected: u8, expected_rip: u64, jit: bool) {
    let backend: Box<dyn x86jit_core::Backend> = if jit {
        Box::new(JitBackend::new())
    } else {
        Box::new(InterpreterBackend)
    };
    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), backend);
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    match cpu.run(&vm, Some(100)) {
        Exit::Exception { vector, addr, .. } => {
            assert_eq!(vector, expected, "trap vector (jit={jit})");
            // x86 saved-RIP: on the instruction for a fault, past it for a trap.
            assert_eq!(addr, expected_rip, "saved RIP (jit={jit})");
            assert_eq!(cpu.reg(Reg::Rip), expected_rip, "vcpu RIP (jit={jit})");
        }
        other => panic!("expected Exception vector {expected} (jit={jit}), got {other:?}"),
    }
}

#[test]
fn ud2_raises_ud() {
    let code = [0x0f, 0x0b]; // ud2 — fault, RIP stays on the instruction
    assert_trap_vector(&code, 6, CODE, false);
    assert_trap_vector(&code, 6, CODE, true);
}

#[test]
fn int3_raises_bp() {
    let code = [0xcc]; // int3 — trap, RIP resumes past the 1-byte instruction
    assert_trap_vector(&code, 3, CODE + 1, false);
    assert_trap_vector(&code, 3, CODE + 1, true);
}

#[test]
fn int1_raises_db() {
    let code = [0xf1]; // int1 (icebp) — trap, RIP resumes past it
    assert_trap_vector(&code, 1, CODE + 1, false);
    assert_trap_vector(&code, 1, CODE + 1, true);
}

// The in-span-but-unmapped interp/JIT oracle gap is closed for every host-backed span
// by guard pages: the runner's non-Go Flat and Go Reserved paths both fault
// `UnmappedMemory` under the JIT now, pinned in
// `x86jit-tests/tests/guard_pages.rs`. A `Vec`-backed VM built by `Vm::with_backend`
// (test-only — no host pages to `mprotect`) still can't guard, but no real guest is
// Vec-backed, so there is nothing left to pin here.

#[test]
fn unknown_instruction_reports_real_bytes() {
    // An unsupported memory form must preserve the real opcode in lift errors.
    let mut asm = CodeAssembler::new(64).unwrap();
    asm.vexpandps(xmm0, xmmword_ptr(rax)).unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(InterpreterBackend));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();

    match lift_block(vm.memory(), FetchAddr::flat(CODE), CpuMode::Long64) {
        Err(LiftError::Unsupported { bytes, len, .. }) => {
            assert_ne!(bytes, [0u8; 15], "must not report 15 zero bytes");
            assert_eq!(
                &bytes[..len as usize],
                &code[..len as usize],
                "reported bytes must be the real vexpandps opcode"
            );
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn run_compiled_decodes_exception_not_panic() {
    // The `run_compiled` convenience helper must decode RET_EXCEPTION to
    // `Exit::Exception`, not fall through to its `panic!`. Materialize a #DE
    // (idiv overflow) block and run it through the helper directly.
    let mut asm = CodeAssembler::new(64).unwrap();
    asm.mov(rdx, 0x8000_0000_0000_0000u64).unwrap();
    asm.xor(eax, eax).unwrap();
    asm.mov(rcx, -1i64).unwrap();
    asm.idiv(rcx).unwrap();
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();

    let ir =
        lift_block(vm.memory(), FetchAddr::flat(CODE), CpuMode::Long64).expect("lift the block");
    let entry = match vm.backend().materialize(
        &ir,
        vm.consistency,
        vm.memory().trap_window(),
        vm.memory().guest_base(),
    ) {
        CachedBlock::Compiled { entry, .. } => entry,
        _ => panic!("JIT backend must compile the block"),
    };
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    // SAFETY: `entry` is a freshly compiled block for `vm`'s memory, run once.
    match unsafe {
        run_compiled(
            entry,
            &mut cpu.cpu,
            vm.memory(),
            CpuMode::Long64,
            vm.consistency,
        )
    } {
        StepResult::Exit(Exit::Exception { vector, .. }) => {
            assert_eq!(vector, 0, "#DE is vector 0")
        }
        StepResult::Exit(e) => panic!("expected an exception exit, got {e:?}"),
        StepResult::Continue => panic!("expected an exception exit, got Continue"),
    }
}

#[test]
fn sse_movement_and_logic_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0x1122_3344_5566_7788u64).unwrap();
            a.movq(xmm0, rax).unwrap(); // gpr -> xmm (zero upper)
            a.mov(rbx, 0xAABB_CCDD_EEFF_0011u64).unwrap();
            a.movq(xmm1, rbx).unwrap();
            a.pxor(xmm2, xmm2).unwrap(); // zero
            a.por(xmm2, xmm0).unwrap();
            a.pand(xmm2, xmm1).unwrap();
            a.movdqu(xmmword_ptr(SCRATCH), xmm2).unwrap(); // store 128
            a.movdqu(xmm3, xmmword_ptr(SCRATCH)).unwrap(); // load 128
            a.movdqa(xmm4, xmm3).unwrap(); // reg-reg
            a.pandn(xmm0, xmm1).unwrap();
            a.movd(ecx, xmm3).unwrap(); // xmm -> gpr32
            a.movq(rdx, xmm1).unwrap(); // xmm -> gpr64
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn packed_arith_shift_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0x0000_0002_0000_0001u64).unwrap();
            a.movq(xmm0, rax).unwrap();
            a.mov(rax, 0x0000_0004_0000_0003u64).unwrap();
            a.movq(xmm1, rax).unwrap();
            a.paddd(xmm0, xmm1).unwrap();
            a.psubd(xmm1, xmm0).unwrap();
            a.pcmpeqd(xmm2, xmm2).unwrap();
            a.mov(rax, 0xFF00_FF00_FF00_FF00u64).unwrap();
            a.movq(xmm3, rax).unwrap();
            a.pslld(xmm3, 4).unwrap();
            a.psrld(xmm3, 8).unwrap();
            a.psrlw(xmm3, 2).unwrap();
            a.paddq(xmm0, xmm1).unwrap();
            a.paddw(xmm2, xmm3).unwrap();
            a.movdqa(xmm4, xmm3).unwrap();
            a.psrldq(xmm4, 3).unwrap();
            a.movdqa(xmm5, xmm3).unwrap();
            a.pslldq(xmm5, 4).unwrap(); // byte-shift left (ld.so strcmp path)
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn float_scalar_match_interp() {
    jit_eq_interp(float_scalar_body, |_| {}, &[]);
}

#[test]
fn float_packed_match_interp() {
    jit_eq_interp(float_packed_body, |_| {}, &[]);
}

#[test]
fn atomics_match_interp() {
    jit_eq_interp(atomics_body, |_| {}, &[]);
}

/// `lock bts/btr/btc [mem], reg|imm`: the locked memory bit-ops lift to an atomic RMW.
/// Single-threaded this can't observe the atomicity, but it pins that
/// the atomic path (mask + `AtomicRmw` + CF-from-old) produces the same memory result
/// and CF as the plain load-modify-store — across both the register-index (byte-string
/// addressing) and immediate-index (operand-width) forms, JIT == interp.
fn locked_bit_ops_body(a: &mut CodeAssembler) {
    a.mov(dword_ptr(SCRATCH), 0b1010i32).unwrap(); // bits 1 and 3 set
                                                   // register-index → byte-string addressing; each `setb` captures the pre-op bit (CF).
    a.mov(ecx, 5i32).unwrap();
    a.lock().bts(dword_ptr(SCRATCH), ecx).unwrap(); // set bit 5 (was 0 → CF 0)
    a.setb(r8b).unwrap();
    a.mov(edx, 1i32).unwrap();
    a.lock().btr(dword_ptr(SCRATCH), edx).unwrap(); // reset bit 1 (was 1 → CF 1)
    a.setb(r9b).unwrap();
    a.mov(esi, 3i32).unwrap();
    a.lock().btc(dword_ptr(SCRATCH), esi).unwrap(); // flip bit 3 (was 1 → CF 1)
    a.setb(r10b).unwrap();
    // immediate index → operand-width access, locked + non-locked.
    a.lock().bts(dword_ptr(SCRATCH), 6i32).unwrap(); // set bit 6 (was 0 → CF 0)
    a.setb(r11b).unwrap();
    a.btc(dword_ptr(SCRATCH), 3i32).unwrap(); // flip bit 3 again (non-atomic path)
    a.setb(r13b).unwrap();
    a.mov(r12d, dword_ptr(SCRATCH)).unwrap();
    a.hlt().unwrap();
}

#[test]
fn locked_bit_ops_match_interp() {
    jit_eq_interp(locked_bit_ops_body, |_| {}, &[]);
}

#[test]
fn bit_test_match_interp() {
    jit_eq_interp(bit_test_body, |_| {}, &[]);
}

#[test]
fn bitscan_and_cdq_match_interp() {
    jit_eq_interp(bitscan_cdq_body, |_| {}, &[]);
}

#[test]
fn x87_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "x87 arithmetic/load/store",
            helpers: &[("x87_helper::<false>", 12), ("x87_helper::<true>", 6)],
            oracle: "differential.rs::x87_matches_unicorn (Unicorn)",
        },
        GuestCpuFeatures::default(),
        x87_body,
        |_| {},
        &[],
    );
}

/// `fnstenv m28byte` writes 28 bytes of guest memory through the JIT's raw
/// guest view (`RawFpMem`) — a different `FpMem` impl from the interpreter's mapped-RAM
/// path — and then masks the FP exceptions in the control word. The whole image plus the
/// post-store control word are compared, so a divergence in either shows up.
#[test]
fn x87_fnstenv_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "fnstenv/fld/fstp",
            helpers: &[("x87_helper::<false>", 7), ("x87_helper::<true>", 5)],
            oracle: "differential.rs::x87_fnstenv_env28_matches_unicorn (Unicorn)",
        },
        GuestCpuFeatures::default(),
        x87_fnstenv_body,
        |_| {},
        &[],
    );
}

fn x87_fnstenv_body(a: &mut CodeAssembler) {
    a.mov(rax, SCRATCH).unwrap();
    for (off, bits) in [
        (0x100u64, 0x3FF8_0000_0000_0000u64), // 1.5
        (0x110, 0x7FF0_0000_0000_0000),       // +inf
        (0x118, 0x7FF8_0000_0000_0000),       // QNaN
        (0x120, 3),                           // subnormal 3 * 2^-1074 (f64)
        (0x128, 0x0320),                      // control word: IM/DM/ZM clear
        (0x130, 1),                           // 80-bit denormal: mantissa 1, exponent 0
    ] {
        a.mov(rcx, bits).unwrap();
        a.mov(qword_ptr(rax + off), rcx).unwrap();
    }
    a.fninit().unwrap();
    a.fld(qword_ptr(rax + 0x100u64)).unwrap(); // R7 valid
    a.fldz().unwrap(); // R6 zero
    a.fld(qword_ptr(rax + 0x110u64)).unwrap(); // R5 special (+inf)
    a.fld(qword_ptr(rax + 0x120u64)).unwrap(); // R4 valid (an f64 subnormal normalizes)
    a.fld(qword_ptr(rax + 0x118u64)).unwrap(); // R3 special (NaN)
    a.fld(tbyte_ptr(rax + 0x130u64)).unwrap(); // R2 special (80-bit denormal)
    a.fld1().unwrap(); // R1 valid
    a.fld1().unwrap(); // R0 valid
    a.fldcw(word_ptr(rax + 0x128u64)).unwrap();
    a.fnstenv(ptr(rax)).unwrap();
    a.fnstcw(word_ptr(rax + 0x40u64)).unwrap();
    a.hlt().unwrap();
}

/// `fldenv m28byte` reads 28 bytes of guest memory through the JIT's raw
/// guest view (`RawFpMem`) and restores the control word from them.
///
/// `jit_eq_interp` alone would be worthless here: an *unlifted* opcode traps
/// identically in both tiers, so the parity check passes with zero coverage. The
/// explicit `ExitKind::Hlt` assertion is what rules that out, and the rounding probes
/// are checked against the same independently-derived table the Unicorn differential
/// uses — `fistp` of (0.75, -0.75) is (1, -1) under round-to-nearest but (0, -1) once
/// `fldenv` has restored a control word selecting round-toward-negative-infinity.
#[test]
fn x87_fldenv_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "fldenv/fnstenv/fldcw/fistp",
            helpers: &[("x87_helper::<false>", 9), ("x87_helper::<true>", 16)],
            oracle: "differential.rs::x87_fldenv_restores_control_word_matches_unicorn (Unicorn); explicit result values below",
        },
        GuestCpuFeatures::default(),x87_fldenv_body, |_| {}, &[]);

    let input = vector_input(x87_fldenv_body, |_| {});
    let jit = run_with_backend(&input, Box::new(JitBackend::new()));
    assert_eq!(
        jit.exit,
        ExitKind::Hlt,
        "the JIT run must reach the final hlt, not trap on an unlifted fldenv"
    );
    let res = jit
        .mem
        .iter()
        .find(|c| c.addr == SCRATCH)
        .expect("scratch page read back");
    let at = |off: usize| i16::from_le_bytes([res.bytes[off], res.bytes[off + 1]]);
    for (rc, name, want) in [
        (0usize, "nearest", (1i16, -1i16)),
        (1, "down", (0, -1)),
        (2, "up", (1, 0)),
        (3, "truncate", (0, 0)),
    ] {
        assert_eq!(
            (at(0x180 + rc * 4), at(0x182 + rc * 4)),
            want,
            "JIT: fistp of (0.75, -0.75) under RC={name}"
        );
    }
}

/// x87 integer-operand arithmetic — all twelve encodings (`DA /n` = m32int,
/// `DE /n` = m16int; witnessed `da 00/08/20/28/30/38` and `de 00/08/20/28/30/38`).
/// The JIT routes these through the existing `x87` helper, so this is the check that
/// the new `FpuKind` discriminants survive the `kind as u16` round-trip into the helper
/// and hit the same arms as the interpreter. Results are stored with `fstp tbyte`
/// (full 80-bit) and the whole scratch page is compared.
#[test]
fn x87_integer_operand_arith_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "fiadd/ficom/ficomp/fisub/fisubr/fimul/fidiv/fidivr",
            helpers: &[("x87_helper::<true>", 63)],
            oracle: "differential.rs::x87_integer_operand_arith_matches_unicorn (Unicorn)",
        },
        GuestCpuFeatures::default(),
        x87_int_arith_body,
        |_| {},
        &[],
    );
}

/// Where [`x87_int_arith_body`] parks its 80-bit results (16-byte stride).
const FI_RES: u64 = SCRATCH + 0x200;

/// The twelve `fi*` forms on asymmetric operands, so a reversed form with swapped
/// operands lands on a different value: ST(0)=100.0 with mem=7 gives `fisub` 93 vs
/// `fisubr` -93, and ST(0)=12.0 with mem=96 gives `fidiv` 0.125 vs `fidivr` 8.0.
/// Plus `fidiv` by zero (±inf, not a fault) and a dword whose halves differ
/// (`0x0001_0007`) to pin the m16-vs-m32 operand width.
fn x87_int_arith_body(a: &mut CodeAssembler) {
    for (off, val) in [
        (0x100u64, 7u32),
        (0x104, 96),
        (0x108, (-9i32) as u32),
        (0x10C, 0),
        (0x110, 0x0001_0007),
        (0x114, 0xFFFF_FFFF),
    ] {
        a.mov(dword_ptr(SCRATCH + off), val as i32).unwrap();
    }

    const HUNDRED: u64 = 0x4059_0000_0000_0000; // 100.0
    const NEG_HUNDRED: u64 = 0xC059_0000_0000_0000; // -100.0
    const TWELVE: u64 = 0x4028_0000_0000_0000; // 12.0
    const NEG_3_5: u64 = 0xC00C_0000_0000_0000; // -3.5

    // (ST(0) value, mnemonic, m16?, operand offset). Named `stv`, not `st0`: `st0` is
    // an iced register constant, and a binding of that name would match it instead.
    let cases: &[(u64, &str, bool, u64)] = &[
        (HUNDRED, "fiadd", false, 0x100),
        (HUNDRED, "fimul", false, 0x100),
        (HUNDRED, "fisub", false, 0x100),
        (HUNDRED, "fisubr", false, 0x100),
        (TWELVE, "fidiv", false, 0x104),
        (TWELVE, "fidivr", false, 0x104),
        (HUNDRED, "fiadd", true, 0x100),
        (HUNDRED, "fimul", true, 0x100),
        (HUNDRED, "fisub", true, 0x100),
        (HUNDRED, "fisubr", true, 0x100),
        (TWELVE, "fidiv", true, 0x104),
        (TWELVE, "fidivr", true, 0x104),
        (NEG_3_5, "fidiv", false, 0x108), // inexact -> 80-bit rounding
        (NEG_3_5, "fidivr", false, 0x108), // inexact
        (HUNDRED, "fidivr", false, 0x100), // inexact
        (HUNDRED, "fidiv", false, 0x10C), // +inf
        (NEG_HUNDRED, "fidiv", false, 0x10C), // -inf
        (HUNDRED, "fiadd", true, 0x110),  // 107 (m32 would give 65643)
        (HUNDRED, "fiadd", false, 0x110), // 65643
        (HUNDRED, "fiadd", true, 0x114),  // 99 (sign-extended -1)
        (HUNDRED, "fiadd", false, 0x114), // 99
    ];
    for (i, (stv, op, w16, off)) in cases.iter().enumerate() {
        a.mov(rax, *stv).unwrap();
        a.mov(qword_ptr(SCRATCH), rax).unwrap();
        a.fld(qword_ptr(SCRATCH)).unwrap();
        let m = if *w16 {
            word_ptr(SCRATCH + off)
        } else {
            dword_ptr(SCRATCH + off)
        };
        match *op {
            "fiadd" => a.fiadd(m).unwrap(),
            "fimul" => a.fimul(m).unwrap(),
            "fisub" => a.fisub(m).unwrap(),
            "fisubr" => a.fisubr(m).unwrap(),
            "fidiv" => a.fidiv(m).unwrap(),
            "fidivr" => a.fidivr(m).unwrap(),
            _ => unreachable!("unknown fi-op {op}"),
        }
        a.fstp(tbyte_ptr(FI_RES + i as u64 * 16)).unwrap();
    }
    a.hlt().unwrap();
}

#[test]
fn sse_half_moves_match_interp() {
    jit_eq_interp(sse_half_body, |_| {}, &[]);
}

#[test]
fn sse_string_ops_match_interp() {
    jit_eq_interp(sse_string_body, |_| {}, &[]);
}

/// x87 `fisttp` (SSE3): store ST(0) as an integer truncating toward zero (unlike
/// `fistp`, which rounds per the FPU control word), then pop. 13.7 → 13 (round would give
/// 14) and -2.9 → -2, at 16/32/64-bit widths. glibc number formatting (seq) uses it.
/// JIT == interp on the stored GPRs.
#[test]
fn x87_fisttp_truncates_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "fld/fisttp",
            helpers: &[("x87_helper::<true>", 6)],
            oracle: "GAP: no independent oracle named for FISTTP truncation in this test",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, 0x402B_6666_6666_6666u64).unwrap(); // 13.7
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rax, 0xC007_3333_3333_3333u64).unwrap(); // -2.9
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.fld(qword_ptr(SCRATCH)).unwrap(); // 13.7
            a.fisttp(qword_ptr(SCRATCH + 16)).unwrap(); // -> 13 (i64), pop
            a.fld(qword_ptr(SCRATCH + 8)).unwrap(); // -2.9
            a.fisttp(dword_ptr(SCRATCH + 24)).unwrap(); // -> -2 (i32), pop
            a.fld(qword_ptr(SCRATCH)).unwrap(); // 13.7
            a.fisttp(word_ptr(SCRATCH + 32)).unwrap(); // -> 13 (i16), pop
            a.mov(r8, qword_ptr(SCRATCH + 16)).unwrap();
            a.movsxd(r9, dword_ptr(SCRATCH + 24)).unwrap();
            a.movzx(r10d, word_ptr(SCRATCH + 32)).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// VEX-128 `vpmov{z,s}x*`: zero/sign-extend narrow → wide lanes with VEX's
/// upper-zeroing (bits 255:128 cleared). Register and memory sources; the mask-check on
/// the destination's high lane confirms the VEX zeroing. JIT == interp.
#[test]
fn vex_pmovx_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vpmovzxdq(xmm0, qword_ptr(rax)).unwrap(); // 2 dwords -> 2 qwords (mem)
            a.vpmovzxbw(xmm1, xmm3).unwrap(); // 8 bytes -> 8 words (reg)
            a.vpmovsxwd(xmm2, xmm3).unwrap(); // 4 words -> 4 dwords, signed
            a.vpmovzxbq(xmm4, qword_ptr(rax)).unwrap(); // 2 bytes -> 2 qwords (mem)
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[3] = 0x8001_7F02_00FF_8040_1020_4080_C0A0_9070;
            // Dirty the destinations' upper 128 bits so VEX zeroing is observable.
            c.ymm_hi[0] = u128::MAX;
            c.ymm_hi[1] = u128::MAX;
            c.ymm_hi[2] = u128::MAX;
            c.ymm_hi[4] = u128::MAX;
        },
        &[],
    );
}

#[test]
fn sse_shuffle_cmp_match_interp() {
    jit_eq_interp(sse_shuffle_cmp_body, |_| {}, &[]);
}

/// The exact instruction bytes `c5 ea c2 e0 01` = `vcmpltss xmm4, xmm2, xmm0`
/// (VEX.128, predicate 0x01 = LT). This 3-operand VEX scalar-single compare used to
/// decode to a mnemonic no lift arm matched and faulted as `UnknownInstruction`; this
/// test pins the exact encoding, asserts it now runs to completion on both backends,
/// and checks the result: `xmm4.f32[0] = (xmm2 < xmm0) ? all-ones : 0`, upper 96 bits
/// merged from src1 (xmm2), bits 255:128 zeroed (VEX.128).
#[test]
fn vcmpltss_exact_bytes_lifts() {
    let mut asm = CodeAssembler::new(64).unwrap();
    asm.db(&[0xc5, 0xea, 0xc2, 0xe0, 0x01]).unwrap(); // vcmpltss xmm4, xmm2, xmm0
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut cpu = CpuSnapshot {
        rip: CODE,
        ..Default::default()
    };
    cpu.xmm[2] = 0xDEAD_BEEF_CAFE_F00D_1122_3344_3F80_0000; // src1: low32 = 1.0f
    cpu.xmm[0] = 0x0000_0000_0000_0000_0000_0000_4000_0000; // src2: low32 = 2.0f
    cpu.ymm_hi[4] = u128::MAX; // dirty the dest upper so VEX zeroing is observable

    let input = VectorInput {
        cpu_init: cpu,
        mem_init: vec![MemChunk {
            addr: CODE,
            bytes: code,
            kind: MemKind::Ram,
        }],
        entry: CODE,
        run: RunSpec::UntilExit,
    };

    // 1.0 < 2.0 → the LT predicate is true → low dword all-ones; upper 96 from src1.
    let want = 0xDEAD_BEEF_CAFE_F00D_1122_3344_FFFF_FFFF;
    for (label, backend) in [
        (
            "interp",
            Box::new(InterpreterBackend) as Box<dyn x86jit_core::Backend>,
        ),
        (
            "jit",
            Box::new(JitBackend::new()) as Box<dyn x86jit_core::Backend>,
        ),
    ] {
        let out = run_with_backend(&input, backend);
        assert_eq!(
            out.exit,
            ExitKind::Hlt,
            "{label}: vcmpltss must decode+lift and run to HLT, not fault"
        );
        assert_eq!(
            out.cpu.xmm[4], want,
            "{label}: vcmpltss low-dword mask / merge"
        );
        assert_eq!(
            out.cpu.ymm_hi[4], 0,
            "{label}: VEX.128 must zero bits 255:128"
        );
    }
}

/// The VEX register-merge form of `vmovss`/`vmovsd` (`c5 da 10 d6` / `c5 db 10 d6`),
/// with its zero-extending memory form as the control. The merge bits above the scalar
/// come from SRC1 = VEX.vvvv — never from the destination's previous contents, which is
/// what separates the VEX form from legacy `movss`. Distinguishing the two needs a
/// destination that differs from SRC1 in *every* lane; seed them alike (the common
/// post-`vxorps` state) and a destination-merge is invisible.
#[test]
fn vmovs_vex_merge_takes_upper_from_vvvv() {
    // dst, src1 and src2 all differ in all four lanes; ymm upper pre-dirtied.
    let init = |c: &mut CpuSnapshot| {
        c.xmm[6] = 0x8888_8888_7777_7777_6666_6666_3fb6_cd8e; // src2
        c.xmm[4] = 0xcccc_cccc_bbbb_bbbb_aaaa_aaaa_9999_9999; // src1 = vvvv
        c.xmm[2] = 0x4444_4444_3333_3333_2222_2222_1111_1111; // dst, prior
        c.ymm_hi[2] = u128::MAX;
    };
    for (label, bytes, want) in [
        (
            "vmovss xmm2,xmm4,xmm6",
            &[0xc5u8, 0xda, 0x10, 0xd6][..],
            0xcccc_cccc_bbbb_bbbb_aaaa_aaaa_3fb6_cd8eu128,
        ),
        (
            "vmovsd xmm2,xmm4,xmm6",
            &[0xc5, 0xdb, 0x10, 0xd6][..],
            0xcccc_cccc_bbbb_bbbb_6666_6666_3fb6_cd8e,
        ),
        // Controls: the memory form merges nothing — it zeroes bits 127:32 / 127:64.
        (
            "vmovss (rax),xmm2",
            &[0xc5, 0xfa, 0x10, 0x10][..],
            0x0000_0000_0000_0000_0000_0000_3fb6_cd8e,
        ),
        (
            "vmovsd (rax),xmm2",
            &[0xc5, 0xfb, 0x10, 0x10][..],
            0x0000_0000_0000_0000_6666_6666_3fb6_cd8e,
        ),
    ] {
        let mut asm = CodeAssembler::new(64).unwrap();
        asm.mov(rax, SCRATCH).unwrap();
        asm.vmovdqu(xmmword_ptr(rax), xmm6).unwrap(); // the mem forms read src2's bytes
        asm.db(bytes).unwrap();
        asm.hlt().unwrap();
        let code = asm.assemble(CODE).unwrap();

        let mut cpu = CpuSnapshot {
            rip: CODE,
            ..Default::default()
        };
        init(&mut cpu);

        let input = VectorInput {
            cpu_init: cpu,
            mem_init: vec![
                MemChunk {
                    addr: CODE,
                    bytes: code,
                    kind: MemKind::Ram,
                },
                MemChunk {
                    addr: SCRATCH,
                    bytes: vec![0; SCRATCH_LEN],
                    kind: MemKind::Ram,
                },
            ],
            entry: CODE,
            run: RunSpec::UntilExit,
        };

        for (engine, backend) in [
            (
                "interp",
                Box::new(InterpreterBackend) as Box<dyn x86jit_core::Backend>,
            ),
            (
                "jit",
                Box::new(JitBackend::new()) as Box<dyn x86jit_core::Backend>,
            ),
        ] {
            let out = run_with_backend(&input, backend);
            assert_eq!(out.exit, ExitKind::Hlt, "{label}/{engine}: must reach HLT");
            assert_eq!(
                out.cpu.xmm[2], want,
                "{label}/{engine}: merge source (want {want:032x})"
            );
            assert_eq!(
                out.cpu.ymm_hi[2], 0,
                "{label}/{engine}: VEX.128 must zero bits 255:128"
            );
        }
    }
}

/// VEX `vcmp{ss,sd,ps,pd}` — the 3-operand `dst = cmp(src1, src2)` form (VEX.128 and
/// VEX.256). Unicorn's QEMU build mis-decodes VEX 3-operand ops (it drops `vvvv`), so
/// it can't be the AVX oracle; instead the JIT must match the interpreter, which the
/// legacy-SSE compares validate against Unicorn. Every legacy predicate (0..7) runs
/// with a register and a memory second source, scalar + packed, at both widths. The
/// destinations' upper halves are pre-dirtied so VEX.128 zeroing (255:128 → 0) and the
/// VEX.256 upper fill are both observable to `compare` (which checks `ymm_hi`).
#[test]
fn vcmp_vex_match_interp() {
    // All 8 legacy predicates plus a spread of the VEX-only extended ones: GE (0x0D),
    // GT (0x0E), EQ_UQ (0x08), NGE_US (0x09), FALSE_OQ (0x0B), TRUE_UQ (0x0F), and a
    // high-bit alias (0x1D GE_OQ) — the JIT and interpreter must agree on every one.
    let preds: &[u32] = &[
        0, 1, 2, 3, 4, 5, 6, 7, 0x08, 0x09, 0x0B, 0x0D, 0x0E, 0x0F, 0x1D,
    ];
    for &pred in preds {
        jit_eq_interp(
            move |a| {
                a.mov(rax, SCRATCH).unwrap();
                // 256-bit src operands in memory (for the ymm mem-source forms) and regs.
                a.vmovdqu(ymmword_ptr(rax), ymm1).unwrap(); // src2 (32 bytes)
                                                            // VEX.128 scalar + packed, register src2.
                a.vcmpss(xmm2, xmm0, xmm1, pred).unwrap();
                a.vcmpsd(xmm3, xmm0, xmm1, pred).unwrap();
                a.vcmpps(xmm4, xmm0, xmm1, pred).unwrap();
                a.vcmppd(xmm5, xmm0, xmm1, pred).unwrap();
                // VEX.128, memory src2 (scalar loads prec.bytes(), packed loads 16).
                a.vcmpss(xmm6, xmm0, dword_ptr(rax), pred).unwrap();
                a.vcmppd(xmm7, xmm0, xmmword_ptr(rax), pred).unwrap();
                // VEX.256 packed, register src2.
                a.vcmpps(ymm8, ymm0, ymm1, pred).unwrap();
                a.vcmppd(ymm9, ymm0, ymm1, pred).unwrap();
                // VEX.256 packed, 32-byte memory src2.
                a.vcmpps(ymm10, ymm0, ymmword_ptr(rax), pred).unwrap();
                a.vcmppd(ymm11, ymm0, ymmword_ptr(rax), pred).unwrap();
                a.hlt().unwrap();
            },
            |c| {
                // src1 = ymm0, src2 = ymm1. Lanes chosen so ordered/unordered/negated
                // predicates all take a real branch (equal, less, greater, NaN).
                c.xmm[0] = 0x7FC0_0000_4000_0000_3F80_0000_4000_0000; // f32: 2,1,2,NaN
                c.ymm_hi[0] = 0x4010_0000_0000_0000_3FF0_0000_0000_0000; // f64: 1.0, 4.0
                c.xmm[1] = 0x4000_0000_4000_0000_4000_0000_4000_0000; // f32: 2,2,2,2
                c.ymm_hi[1] = 0x4000_0000_0000_0000_4000_0000_0000_0000; // f64: 2.0, 2.0
                                                                         // Dirty every destination's upper 128 bits so VEX.128 zeroing and the
                                                                         // VEX.256 upper fill are both visible in the ymm_hi comparison.
                for d in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
                    c.ymm_hi[d] = u128::MAX;
                }
            },
            &[],
        );
    }
}

/// 256-bit VEX float sweep — vcvt{dq2ps,ps2dq,tps2dq}, vadd/sub/mul/div/min/max
/// {ps,pd}, vsqrt{ps,pd}, vshuf{ps,pd}, vunpck{l,h}p{s,d} on YMM. The JIT must match the
/// interpreter on both 128-bit halves (`compare` checks `ymm_hi`), including the register and
/// 32-byte memory source forms and a dst==src2 alias. Every dest's upper is dirtied so the
/// VEX.256 full-register write is observable.
#[test]
fn avx256_ymm_float_sweep_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(ymmword_ptr(rax), ymm1).unwrap(); // 32-byte src2 in memory
                                                        // --- lane-preserving converts (reg + m256) ---
            a.vcvtdq2ps(ymm2, ymm0).unwrap();
            a.vcvtps2dq(ymm3, ymm1).unwrap();
            a.vcvttps2dq(ymm4, ymm1).unwrap();
            a.vcvtdq2ps(ymm5, ymmword_ptr(rax)).unwrap();
            // --- packed arithmetic (reg + m256 + dst==src2 wild) ---
            a.vaddps(ymm6, ymm0, ymm1).unwrap();
            a.vsubpd(ymm7, ymm0, ymm1).unwrap();
            a.vmulps(ymm8, ymm0, ymm1).unwrap();
            a.vdivpd(ymm9, ymm0, ymm1).unwrap();
            a.vminps(ymm10, ymm0, ymm1).unwrap();
            a.vmaxpd(ymm11, ymm0, ymm1).unwrap();
            a.vaddps(ymm12, ymm0, ymmword_ptr(rax)).unwrap(); // m256 src2
            a.vaddps(ymm13, ymm1, ymm13).unwrap(); // wild: dst == src2
                                                   // --- packed sqrt (reg + m256) ---
            a.vsqrtps(ymm14, ymm0).unwrap();
            a.vsqrtpd(ymm15, ymm1).unwrap();
            a.vsqrtps(ymm2, ymmword_ptr(rax)).unwrap();
            // --- shuffles + unpacks (reg + m256 + dst==src2 wild) ---
            a.vshufps(ymm3, ymm0, ymm1, 0x1Bi32).unwrap();
            a.vshufpd(ymm4, ymm0, ymm1, 0x09i32).unwrap(); // per-half imm differs
            a.vunpcklps(ymm5, ymm0, ymm1).unwrap();
            a.vunpckhps(ymm6, ymm0, ymm1).unwrap();
            a.vunpcklpd(ymm7, ymm0, ymm1).unwrap();
            a.vunpckhpd(ymm8, ymm0, ymm1).unwrap();
            a.vshufps(ymm9, ymm0, ymmword_ptr(rax), 0x4Ei32).unwrap(); // m256 src2
            a.vunpcklps(ymm10, ymm1, ymm10).unwrap(); // wild: dst == src2
            a.hlt().unwrap();
        },
        |c| {
            // ymm0: low = f32 4,3,2,1 / int32 4,3,2,1 (same bits reinterpreted by the
            // int-consuming converts — the interp is the oracle either way).
            c.xmm[0] = 0x40800000_40400000_40000000_3f800000;
            c.ymm_hi[0] = 0x41000000_40e00000_40c00000_40a00000; // f32 8,7,6,5
            c.xmm[1] = 0x40000000_40000000_40000000_40000000; // f32 2,2,2,2
            c.ymm_hi[1] = 0x40800000_40800000_40800000_40800000; // f32 4,4,4,4
            for d in 2..=15 {
                c.ymm_hi[d] = u128::MAX; // observe the VEX.256 full-register write
            }
        },
        &[],
    );
}

/// AVX1 `vmaskmovps`/`vmaskmovpd` — vector-mask conditional load/store, xmm+ymm,
/// ps+pd. The JIT must match the interpreter: masked-off **store** lanes leave the sentinel
/// in memory untouched, masked-off **load** lanes read as 0, and the mask (a vector reg's
/// per-element sign bits) is mixed set/clear. Store targets are pre-seeded with a sentinel
/// and results read back into ymm regs so `compare` observes them.
#[test]
fn avx1_vmaskmov_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vmaskmovpd/vmaskmovps",
            helpers: &[("vec_maskmov_mem_helper", 8)],
            oracle: "native.rs::native_vmaskmov_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            // Seed load sources: ps data at [rax], pd data at [rax+32].
            a.vmovdqu(ymmword_ptr(rax), ymm0).unwrap();
            a.vmovdqu(ymmword_ptr(rax + 32), ymm1).unwrap();
            // Seed store targets with the sentinel (ymm3) so masked-off lanes are visible.
            a.vmovdqu(ymmword_ptr(rax + 64), ymm3).unwrap();
            a.vmovdqu(ymmword_ptr(rax + 96), ymm3).unwrap();
            a.vmovdqu(ymmword_ptr(rax + 128), ymm3).unwrap();
            a.vmovdqu(ymmword_ptr(rax + 160), ymm3).unwrap();
            // --- ymm masked stores (ps mask ymm2, pd mask ymm4) then read back ---
            a.vmaskmovps(ymmword_ptr(rax + 64), ymm2, ymm0).unwrap();
            a.vmovdqu(ymm6, ymmword_ptr(rax + 64)).unwrap();
            a.vmaskmovpd(ymmword_ptr(rax + 96), ymm4, ymm1).unwrap();
            a.vmovdqu(ymm8, ymmword_ptr(rax + 96)).unwrap();
            // --- ymm masked loads (masked-off lanes -> 0) ---
            a.vmaskmovps(ymm7, ymm2, ymmword_ptr(rax)).unwrap();
            a.vmaskmovpd(ymm9, ymm4, ymmword_ptr(rax + 32)).unwrap();
            // --- xmm forms (VEX.128 upper-lane zeroing must match too) ---
            a.vmaskmovps(xmmword_ptr(rax + 128), xmm2, xmm0).unwrap();
            a.vmovdqu(xmm10, xmmword_ptr(rax + 128)).unwrap();
            a.vmaskmovpd(xmmword_ptr(rax + 160), xmm4, xmm1).unwrap();
            a.vmovdqu(xmm12, xmmword_ptr(rax + 160)).unwrap();
            a.vmaskmovps(xmm11, xmm2, xmmword_ptr(rax)).unwrap();
            a.vmaskmovpd(xmm13, xmm4, xmmword_ptr(rax + 32)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            // Data operands.
            c.xmm[0] = 0x40800000_40400000_40000000_3f800000; // f32 4,3,2,1
            c.ymm_hi[0] = 0x41000000_40e00000_40c00000_40a00000; // f32 8,7,6,5
            c.xmm[1] = 0x4010000000000000_3ff0000000000000; // f64 4.0, 1.0
            c.ymm_hi[1] = 0x4022000000000000_4008000000000000; // f64 9.0, 3.0
                                                               // ps mask ymm2: per-32-bit lane MSB set/clear, mixed across all 8 lanes.
            c.xmm[2] = 0x80000000_00000000_ffffffff_00000001; // set, clear, set, clear
            c.ymm_hi[2] = 0x00000000_80000000_7fffffff_80000000; // clear, set, clear, set
                                                                 // pd mask ymm4: per-64-bit lane MSB.
            c.xmm[4] = 0x8000000000000000_0000000000000000; // set, clear
            c.ymm_hi[4] = 0x0000000000000000_ffffffffffffffff; // clear, set
                                                               // Sentinel written into store targets; distinctive so masked-off lanes show.
            c.xmm[3] = 0xdeadbeef_deadbeef_deadbeef_deadbeef;
            c.ymm_hi[3] = 0xcafef00d_cafef00d_cafef00d_cafef00d;
            // Dirty destinations' uppers so VEX.128 zeroing / VEX.256 fill are observable.
            for d in [6, 7, 8, 9, 10, 11, 12, 13] {
                c.ymm_hi[d] = u128::MAX;
            }
        },
        &[],
    );
}

#[test]
fn cpuid_match_interp() {
    // cpuid reports engine-chosen features (not the host's), so it's validated
    // interp-vs-JIT only — never against Unicorn/the real CPU.
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "cpuid",
            helpers: &[("cpuid_helper", 3)],
            oracle: "isa/cpuid.rs::cpuid_whole_leaves_match_on_interpreter_and_jit (explicit table values)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(eax, 0i32).unwrap();
            a.cpuid().unwrap();
            a.mov(r8d, ebx).unwrap(); // vendor "Genu"
            a.mov(r9d, edx).unwrap();
            a.mov(eax, 1i32).unwrap();
            a.xor(ecx, ecx).unwrap();
            a.cpuid().unwrap();
            a.mov(r10d, edx).unwrap(); // feature flags (SSE2 etc.)
            a.mov(r11d, ecx).unwrap(); // 0 (no SSE3+/AVX)
            a.mov(eax, 7i32).unwrap();
            a.xor(ecx, ecx).unwrap();
            a.cpuid().unwrap();
            a.mov(r12d, ebx).unwrap(); // 0 (no SHA/AVX2)
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn string_ops_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "rep movs/stos/cmps/scas",
            helpers: &[("string_helper::<true>", 4)],
            oracle: "differential.rs::string_ops_match_unicorn (Unicorn)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.cld().unwrap();
            a.mov(edi, SCRATCH as i32).unwrap();
            a.mov(ecx, 12i32).unwrap();
            a.mov(eax, 0xA5i32).unwrap();
            a.rep().stosb().unwrap();
            a.mov(esi, SCRATCH as i32).unwrap();
            a.mov(edi, (SCRATCH + 64) as i32).unwrap();
            a.mov(ecx, 3i32).unwrap();
            a.rep().movsq().unwrap(); // 24 bytes qword copy
            a.mov(edi, SCRATCH as i32).unwrap();
            a.mov(ecx, 12i32).unwrap();
            a.mov(al, 0xA5i32).unwrap();
            a.repne().scasb().unwrap();
            a.std().unwrap();
            a.mov(esi, (SCRATCH + 8) as i32).unwrap();
            a.mov(edi, (SCRATCH + 128) as i32).unwrap();
            a.mov(ecx, 4i32).unwrap();
            a.rep().movsb().unwrap(); // backward copy (DF=1)
            a.cld().unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

#[test]
fn push_pop_call_ret() {
    jit_eq_interp(
        |a| {
            let mut func = a.create_label();
            a.mov(rax, 0xDEAD_BEEFu64).unwrap();
            a.push(rax).unwrap();
            a.pop(rbx).unwrap();
            a.call(func).unwrap();
            a.hlt().unwrap();
            a.set_label(&mut func).unwrap();
            a.mov(ecx, 42i32).unwrap();
            a.ret().unwrap();
        },
        |c| c.gpr[4] = SCRATCH + 0x800,
        &[],
    );
}

#[test]
fn store_out_of_bounds_traps_like_interp() {
    // A store to an address past the flat buffer must trap identically.
    compare_snippet(
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, 1u64).unwrap();
            a.mov(qword_ptr(0x9_0000u64), rax).unwrap(); // > flat size (0x9000)
            a.hlt().unwrap();
        },
        |_| {},
        &[],
        None,
        ExitKind::UnmappedMemory {
            addr: 0x9_0000,
            access: x86jit_tests::vector::Access::Write,
        },
    );
}

// --- corpus replay on the JIT + whole programs ---

#[test]
fn corpus_replays_on_jit() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("vectors");
    let mut files = Vec::new();
    collect_ron(&root, &mut files);
    assert!(!files.is_empty());

    for file in &files {
        let vector = TestVector::from_ron(&std::fs::read_to_string(file).unwrap()).unwrap();
        let input = VectorInput {
            cpu_init: vector.cpu_init.clone(),
            mem_init: vector.mem_init.clone(),
            entry: vector.entry,
            run: vector.run,
        };
        let jit = run_with_backend(&input, Box::new(JitBackend::new()));
        if let Some(d) = check(&vector, &jit) {
            panic!("JIT diverges from vector {}:\n{d}", vector.name);
        }
        // And the JIT agrees with the interpreter directly.
        let interp = InterpreterOracle.run(&input);
        assert!(compare(&interp, &jit, &vector.dont_care_flags).is_none());
    }
}

/// Preemption under chaining (M5-T1-preempt, §9.2): a tight chained loop must
/// still honor the block budget, or it would starve other vcpus at M7.
#[test]
fn chained_loop_still_yields_budget() {
    // Infinite loop: jmp self.
    let mut asm = CodeAssembler::new(64).unwrap();
    let mut top = asm.create_label();
    asm.set_label(&mut top).unwrap();
    asm.jmp(top).unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);

    // Would spin forever without preemption; the budget stops it.
    assert!(matches!(cpu.run(&vm, Some(1000)), Exit::BudgetExhausted));
}

/// Block chaining "fires" (M5, testing.md §8.2): a JIT loop must take the chained
/// link-slot path, not re-dispatch every iteration. Catches a silent no-op where
/// chaining does nothing yet still passes correctness ("nothing changed").
#[test]
fn chaining_fires_on_a_loop() {
    let mut asm = CodeAssembler::new(64).unwrap();
    let mut top = asm.create_label();
    asm.mov(ecx, 1000i32).unwrap();
    asm.set_label(&mut top).unwrap();
    asm.sub(ecx, 1i32).unwrap();
    asm.jnz(top).unwrap();
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    assert!(matches!(cpu.run(&vm, Some(100_000)), Exit::Hlt));

    // The loop back-edge chains every iteration after it's linked.
    assert!(
        vm.cache_stats().chained > 500,
        "chaining didn't fire: {}",
        vm.cache_stats().chained
    );
}

/// Direct-call chaining (fast-dispatch R2): a loop that `call`s a leaf subroutine every
/// iteration must chain the call edge (callee entry) through a link slot, not
/// re-dispatch. The loop has one back-edge (`jnz`) and one `call` per iteration;
/// with call chaining the "fires" counter roughly doubles vs the back-edge alone,
/// so a count well above the iteration count proves the call edge chains too.
/// Result correctness (sum 1000..=1) guards the control flow end to end.
#[test]
fn direct_call_chains_the_callee_edge() {
    // mov ecx,1000; mov eax,0; loop: call sub; add eax,ecx; sub ecx,1; jnz loop;
    // hlt; sub: ret   — eax accumulates 1000+999+...+1 = 500500.
    let build = |a: &mut CodeAssembler| {
        let mut top = a.create_label();
        let mut sub = a.create_label();
        a.mov(ecx, 1000i32).unwrap();
        a.mov(eax, 0i32).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(sub).unwrap();
        a.add(eax, ecx).unwrap();
        a.sub(ecx, 1i32).unwrap();
        a.jnz(top).unwrap();
        a.hlt().unwrap();
        a.set_label(&mut sub).unwrap();
        a.ret().unwrap();
    };
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();

    let mut vm = Vm::with_backend(VmConfig::flat(0x1_0000), Box::new(JitBackend::new()));
    vm.map(0, 0x1_0000, Prot::RW, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rsp, 0x8000);
    assert!(matches!(cpu.run(&vm, Some(100_000)), Exit::Hlt));

    assert_eq!(cpu.reg(Reg::Rax) as u32, 500_500, "call/ret loop result");
    // Back-edge alone would give ~1000; the call edge chaining pushes it well past.
    assert!(
        vm.cache_stats().chained > 1500,
        "direct call edge didn't chain: {}",
        vm.cache_stats().chained
    );
}

/// `Blocks(n)` exactness with a `call` in the loop body (fast-dispatch R2 preserves
/// §9.2): a chained call must tick the block budget exactly like the interpreter,
/// so a partial budget stops both backends at the identical guest state.
#[test]
fn call_loop_budget_stops_at_the_same_state() {
    let build = |a: &mut CodeAssembler| {
        let mut top = a.create_label();
        let mut sub = a.create_label();
        a.mov(ecx, 1000i32).unwrap();
        a.mov(eax, 0i32).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(sub).unwrap();
        a.add(eax, ecx).unwrap();
        a.sub(ecx, 1i32).unwrap();
        a.jnz(top).unwrap();
        a.hlt().unwrap();
        a.set_label(&mut sub).unwrap();
        a.ret().unwrap();
    };
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();

    let run = |backend: Box<dyn x86jit_core::Backend>| {
        let mut vm = Vm::with_backend(VmConfig::flat(0x1_0000), backend);
        vm.map(0, 0x1_0000, Prot::RW, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        cpu.set_reg(Reg::Rsp, 0x8000);
        // Mid-run budget: enough to spin the loop but stop well before hlt.
        let exit = cpu.run(&vm, Some(777));
        assert!(matches!(exit, Exit::BudgetExhausted));
        (
            cpu.reg(Reg::Rax),
            cpu.reg(Reg::Rcx),
            cpu.reg(Reg::Rsp),
            cpu.reg(Reg::Rip),
        )
    };

    let interp = run(Box::new(InterpreterBackend));
    let jit = run(Box::new(JitBackend::new()));
    assert_eq!(
        jit, interp,
        "JIT and interpreter must stop at the same state"
    );
}

/// Build a `Vm`, run `build`'s program from CODE to `Hlt` on `backend`, and return
/// the finished vm + vcpu so counters and registers can be inspected.
fn run_flat_to_hlt(
    build: impl FnOnce(&mut CodeAssembler),
    backend: Box<dyn x86jit_core::Backend>,
) -> (Vm, x86jit_core::Vcpu) {
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();

    let expect_compiled = backend.codegen_description() != "interpreter";
    let mut vm = Vm::with_backend(VmConfig::flat(0x1_0000), backend);
    vm.map(0, 0x1_0000, Prot::RW, RegionKind::Ram).unwrap();
    vm.write_bytes(CODE, &code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rsp, 0x8000);
    assert!(matches!(cpu.run(&vm, Some(1_000_000)), Exit::Hlt));
    if expect_compiled {
        assert_compiled(&vm);
        assert!(semantic_helpers(&vm).is_empty());
    }
    (vm, cpu)
}

/// Call/return-heavy microbenchmark for the fast-dispatch track (R6).
/// Ignored by default (timing is machine-dependent); run with
/// `cargo test -p x86jit-tests --test codegen --release jit::fast_dispatch_call_bench -- --ignored --nocapture`.
/// Recursive Fibonacci is almost pure call/ret, so it isolates the dispatch cost
/// the track attacks. Prints JIT vs interpreter wall-clock and the fast-dispatch
/// counters (chained transfers, IBTC fills, fast-resolve hits) proving the
/// mechanisms fire.
#[test]
#[ignore]
fn fast_dispatch_call_bench() {
    // fib(n) by recursion: fib: cmp edi,2; jb base; push, edi-1, call, save, edi-2,
    // call, add; ret. Guest computes fib(N) into eax.
    const N: i32 = 32;
    let build = |a: &mut CodeAssembler| {
        let mut fib = a.create_label();
        let mut base = a.create_label();
        a.mov(edi, N).unwrap();
        a.call(fib).unwrap();
        a.hlt().unwrap();
        // fib(edi) -> eax
        a.set_label(&mut fib).unwrap();
        a.cmp(edi, 2i32).unwrap();
        a.jb(base).unwrap();
        a.push(rdi).unwrap(); // save n
        a.sub(edi, 1i32).unwrap();
        a.call(fib).unwrap(); // fib(n-1)
        a.pop(rdi).unwrap(); // restore n
        a.push(rax).unwrap(); // save fib(n-1)
        a.sub(edi, 2i32).unwrap();
        a.call(fib).unwrap(); // fib(n-2)
        a.pop(rcx).unwrap(); // fib(n-1)
        a.add(eax, ecx).unwrap(); // fib(n-1)+fib(n-2)
        a.ret().unwrap();
        a.set_label(&mut base).unwrap();
        a.mov(eax, edi).unwrap(); // fib(0)=0, fib(1)=1
        a.ret().unwrap();
    };

    let time = |backend: Box<dyn x86jit_core::Backend>| {
        let mut asm = CodeAssembler::new(64).unwrap();
        build(&mut asm);
        let code = asm.assemble(CODE).unwrap();
        let mut vm = Vm::with_backend(VmConfig::flat(0x10_0000), backend);
        vm.map(0, 0x10_0000, Prot::RW, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        cpu.set_reg(Reg::Rsp, 0x8_0000);
        let t0 = std::time::Instant::now();
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        let dt = t0.elapsed();
        (dt, cpu.reg(Reg::Rax) as u32, vm, cpu)
    };

    let (it, ires, _iv, _ic) = time(Box::new(InterpreterBackend));
    let (jt, jres, jv, jc) = time(Box::new(JitBackend::new()));
    assert_eq!(ires, jres, "interp and JIT must agree on fib({N})");
    println!("fib({N}) = {jres}");
    println!("  interp : {it:?}");
    println!(
        "  jit    : {jt:?}  ({:.2}x over interp)",
        it.as_secs_f64() / jt.as_secs_f64()
    );
    println!(
        "  counters: chained={} ibtc_filled={} fast_hits={} misses={}",
        jv.cache_stats().chained,
        jv.cache_stats().ibtc_filled,
        jc.fast_hits(),
        jv.cache_stats().misses
    );
}

/// IBTC for a monomorphic indirect jump (fast-dispatch R4): a `jmp reg` back-edge whose
/// target never changes must fill its per-site slot once and then chain, not
/// re-dispatch every iteration.
#[test]
fn monomorphic_indirect_jump_fills_and_chains_via_ibtc() {
    // mov ecx,1000; lea rdx,[top]; top: sub ecx,1; jz done; jmp rdx; done: hlt
    let build = |a: &mut CodeAssembler| {
        let mut top = a.create_label();
        let mut done = a.create_label();
        a.mov(ecx, 1000i32).unwrap();
        a.lea(rdx, qword_ptr(top)).unwrap();
        a.set_label(&mut top).unwrap();
        a.sub(ecx, 1i32).unwrap();
        a.jz(done).unwrap();
        a.jmp(rdx).unwrap();
        a.set_label(&mut done).unwrap();
        a.hlt().unwrap();
    };

    let (vm, cpu) = run_flat_to_hlt(build, Box::new(JitBackend::new()));
    assert_eq!(cpu.reg(Reg::Rcx) as u32, 0, "loop ran to completion");
    // The single indirect site is monomorphic: fill the descriptor a handful of
    // times at most (ideally once), then chain every remaining iteration.
    assert!(
        vm.cache_stats().ibtc_filled >= 1,
        "IBTC never fired: {}",
        vm.cache_stats().ibtc_filled
    );
    assert!(
        vm.cache_stats().ibtc_filled <= 3,
        "monomorphic site refilled too often: {}",
        vm.cache_stats().ibtc_filled
    );
    assert!(
        vm.cache_stats().chained > 500,
        "indirect back-edge didn't chain: {}",
        vm.cache_stats().chained
    );
}

/// A polymorphic `jmp reg` (two alternating targets) must stay correct through
/// repeated IBTC refills and the megamorphic cap (R4): the target compare guards
/// every hit, and a mismatch/over-cap simply re-dispatches. Validated against the
/// interpreter.
#[test]
fn polymorphic_indirect_jump_matches_interpreter() {
    // Alternate the jmp-reg target between tA and tB each iteration; accumulate a
    // target-dependent value so a wrong transfer would corrupt eax.
    let build = |a: &mut CodeAssembler| {
        let mut loop_top = a.create_label();
        let mut ta = a.create_label();
        let mut tb = a.create_label();
        let mut next = a.create_label();
        a.mov(ecx, 200i32).unwrap();
        a.xor(eax, eax).unwrap();
        a.lea(r8, qword_ptr(ta)).unwrap();
        a.lea(r9, qword_ptr(tb)).unwrap();
        a.mov(rdx, r8).unwrap();
        a.set_label(&mut loop_top).unwrap();
        a.jmp(rdx).unwrap();
        a.set_label(&mut ta).unwrap();
        a.add(eax, 1i32).unwrap();
        a.mov(rdx, r9).unwrap(); // next target = B
        a.jmp(next).unwrap();
        a.set_label(&mut tb).unwrap();
        a.add(eax, 3i32).unwrap();
        a.mov(rdx, r8).unwrap(); // next target = A
        a.set_label(&mut next).unwrap();
        a.sub(ecx, 1i32).unwrap();
        a.jnz(loop_top).unwrap();
        a.hlt().unwrap();
    };

    let (_vj, jit) = run_flat_to_hlt(build, Box::new(JitBackend::new()));
    let (_vi, interp) = run_flat_to_hlt(build, Box::new(InterpreterBackend));
    assert_eq!(
        (jit.reg(Reg::Rax), jit.reg(Reg::Rcx)),
        (interp.reg(Reg::Rax), interp.reg(Reg::Rcx)),
        "polymorphic jmp reg diverged from the interpreter"
    );
    // 100×1 (A) + 100×3 (B) = 400.
    assert_eq!(jit.reg(Reg::Rax) as u32, 400, "alternation result");
}

/// Return prediction (fast-dispatch R5): a loop calling a leaf subroutine must chain
/// *both* the call edge (R2) and the return edge (R5), so the chained-transfer
/// count runs well past the R2-only level (call + back-edge ≈ 2/iter → ≈ 3/iter).
#[test]
fn return_prediction_chains_the_ret_edge() {
    let build = |a: &mut CodeAssembler| {
        let mut top = a.create_label();
        let mut sub = a.create_label();
        a.mov(ecx, 1000i32).unwrap();
        a.mov(eax, 0i32).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(sub).unwrap();
        a.add(eax, ecx).unwrap();
        a.sub(ecx, 1i32).unwrap();
        a.jnz(top).unwrap();
        a.hlt().unwrap();
        a.set_label(&mut sub).unwrap();
        a.ret().unwrap();
    };

    let (vm, cpu) = run_flat_to_hlt(build, Box::new(JitBackend::new()));
    assert_eq!(cpu.reg(Reg::Rax) as u32, 500_500, "call/ret loop result");
    // R2 alone (call + back-edge) would give ~2000; the predicted ret adds ~1000.
    assert!(
        vm.cache_stats().chained > 2500,
        "return edge didn't chain: {}",
        vm.cache_stats().chained
    );
}

/// A mispredicted return must never follow the shadow ring (R5): the guest
/// overwrites its return address on the stack, so the actual popped target differs
/// from the prediction. The addr compare must reject the prediction and dispatch
/// to the real target. Validated for exact control flow and against the interpreter.
#[test]
fn overwritten_return_address_is_not_mispredicted() {
    // call sub; (predicted return: mov ebx,111) ; sub rewrites [rsp] to target_b,
    // so ret lands on target_b (ebx=222) instead.
    let build = |a: &mut CodeAssembler| {
        let mut sub = a.create_label();
        let mut target_b = a.create_label();
        let mut end = a.create_label();
        a.call(sub).unwrap();
        a.mov(ebx, 111i32).unwrap(); // predicted continuation — must be skipped
        a.jmp(end).unwrap();
        a.set_label(&mut target_b).unwrap();
        a.mov(ebx, 222i32).unwrap(); // real target after the stack rewrite
        a.set_label(&mut end).unwrap();
        a.hlt().unwrap();
        a.set_label(&mut sub).unwrap();
        a.lea(rax, qword_ptr(target_b)).unwrap();
        a.mov(qword_ptr(rsp), rax).unwrap(); // clobber the return address
        a.ret().unwrap();
    };

    let (_vj, jit) = run_flat_to_hlt(build, Box::new(JitBackend::new()));
    let (_vi, interp) = run_flat_to_hlt(build, Box::new(InterpreterBackend));
    assert_eq!(
        jit.reg(Reg::Rbx) as u32,
        222,
        "ret must honor the rewritten stack"
    );
    assert_eq!(
        jit.reg(Reg::Rbx),
        interp.reg(Reg::Rbx),
        "JIT and interpreter must agree on the mispredicted return"
    );
}

/// Recursion deeper than the shadow ring (64 frames) must stay correct (R5): frames
/// beyond the ring wrap and overwrite older ones, so the deepest returns mispredict
/// and fall back to dispatch — never a wrong transfer. Sum 1..=100 via recursion.
#[test]
fn deep_recursion_beyond_ring_wraps_correctly() {
    let build = |a: &mut CodeAssembler| {
        let mut rec = a.create_label();
        let mut done = a.create_label();
        a.mov(ecx, 100i32).unwrap();
        a.xor(eax, eax).unwrap();
        a.call(rec).unwrap();
        a.hlt().unwrap();
        // rec: if ecx==0 ret; else acc += ecx; ecx -= 1; call rec; ret
        a.set_label(&mut rec).unwrap();
        a.test(ecx, ecx).unwrap();
        a.jz(done).unwrap();
        a.add(eax, ecx).unwrap();
        a.dec(ecx).unwrap();
        a.call(rec).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();
    };

    let (_vj, jit) = run_flat_to_hlt(build, Box::new(JitBackend::new()));
    let (_vi, interp) = run_flat_to_hlt(build, Box::new(InterpreterBackend));
    assert_eq!(jit.reg(Reg::Rax) as u32, 5050, "recursive sum 1..=100");
    assert_eq!(
        (jit.reg(Reg::Rax), jit.reg(Reg::Rcx)),
        (interp.reg(Reg::Rax), interp.reg(Reg::Rcx)),
        "deep recursion diverged from the interpreter"
    );
}

/// fxsave/fxrstor round-trip (glibc's PLT resolver uses them to preserve XMM):
/// load a known value into an XMM reg, fxsave the FP state, clobber the reg,
/// fxrstor, and the reg must come back. Interp and JIT must agree (the shared
/// exec_fxstate routine), also validated against native by the busybox:glibc tests.
#[test]
fn fxsave_fxrstor_round_trips_xmm() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "fxrstor/fxsave",
            helpers: &[("fxstate_helper", 2)],
            oracle: "GAP: no independent semantic oracle in this round-trip; shared save/restore can agree incorrectly",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, 0x1122_3344_5566_7788u64).unwrap();
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.movdqu(xmm3, xmmword_ptr(SCRATCH)).unwrap();
            a.fxsave(xmmword_ptr(SCRATCH + 64)).unwrap(); // 512-byte save area
            a.pxor(xmm3, xmm3).unwrap(); // clobber
            a.fxrstor(xmmword_ptr(SCRATCH + 64)).unwrap(); // restore → xmm3 back
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// Hotness-gated tier-up (FD tiering): a block starts interpreted and is JIT-
/// compiled only after it runs `tier_up_after` times. The tiered run must produce
/// the identical result to eager compilation, and a hot loop must actually tier up
/// (its back-edge chains once compiled — proof the JIT engaged).
#[test]
fn tiering_matches_eager_and_tiers_up() {
    let build = |a: &mut CodeAssembler| {
        let mut top = a.create_label();
        a.mov(ecx, 5000i32).unwrap();
        a.mov(eax, 0i32).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(eax, ecx).unwrap();
        a.sub(ecx, 1i32).unwrap();
        a.jnz(top).unwrap();
        a.hlt().unwrap();
    };
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();

    let run = |tier: Option<u32>| {
        let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
        vm.set_tier_up_after(tier);
        vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        assert!(matches!(cpu.run(&vm, Some(1_000_000)), Exit::Hlt));
        (cpu.reg(Reg::Rax), vm.cache_stats().chained)
    };

    let (eager_rax, _) = run(None);
    let (tier_rax, tier_chained) = run(Some(10));
    assert_eq!(tier_rax, eager_rax, "tiered result must match eager");
    assert!(
        tier_chained > 100,
        "hot loop never tiered up to the chaining JIT: chained={tier_chained}"
    );
}

/// Measured JIT speedup over the interpreter on a hot arithmetic loop (§12 M4).
/// Ignored by default (timing is machine-dependent); run with `--ignored --nocapture`.
#[test]
#[ignore]
fn jit_speedup() {
    let n = 5_000_000i32;
    let build = |a: &mut CodeAssembler| {
        let mut top = a.create_label();
        a.mov(ecx, n).unwrap();
        a.mov(eax, 0i32).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(eax, ecx).unwrap();
        a.sub(ecx, 1i32).unwrap();
        a.jnz(top).unwrap();
        a.hlt().unwrap();
    };
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();
    let input = VectorInput {
        cpu_init: CpuSnapshot {
            rip: CODE,
            ..Default::default()
        },
        mem_init: vec![MemChunk {
            addr: CODE,
            bytes: code,
            kind: MemKind::Ram,
        }],
        entry: CODE,
        run: RunSpec::Blocks(u64::MAX),
    };

    let t0 = std::time::Instant::now();
    let i = run_with_backend(&input, Box::new(InterpreterBackend));
    let interp_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = std::time::Instant::now();
    let j = run_with_backend(&input, Box::new(JitBackend::new()));
    assert_eq!(i.exit, ExitKind::Hlt);
    assert_eq!(j.exit, ExitKind::Hlt);
    let jit_ms = t1.elapsed().as_secs_f64() * 1e3;

    assert!(
        compare(&i, &j, &[]).is_none(),
        "JIT result must match interpreter"
    );
    eprintln!(
        "loop of {n} iters: interp {interp_ms:.1} ms, jit {jit_ms:.1} ms, speedup {:.1}x",
        interp_ms / jit_ms
    );
    assert!(
        jit_ms < interp_ms,
        "JIT should beat the interpreter on a hot loop"
    );
}

fn collect_ron(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_ron(&path, out);
        } else if path.extension().is_some_and(|e| e == "ron") {
            out.push(path);
        }
    }
}

/// AVX-256 data movement: the JIT must handle 256-bit `vmovdqu`
/// (memory round-trip) and reg-reg `vmovdqa` on YMM identically to the interpreter,
/// including the upper 128-bit halves (`compare` checks `ymm_hi`).
#[test]
fn avx256_vmovdqu_and_vmov_match_interp() {
    const LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const HI: u128 = 0xFF00_FF00_1234_5678_9ABC_DEF0_0011_2233;
    jit_eq_interp(
        |a| {
            a.vmovdqu(ymmword_ptr(SCRATCH), ymm0).unwrap(); // store 32 bytes
            a.vmovdqu(ymm1, ymmword_ptr(SCRATCH)).unwrap(); // load back
            a.vmovdqa(ymm2, ymm0).unwrap(); // reg-reg 256-bit copy
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LO;
            c.ymm_hi[0] = HI;
        },
        &[],
    );
}

/// AVX-256 logic / packed arithmetic / movemask: register and 32-byte
/// memory-source forms, plus the 32-bit `vpmovmskb` on a YMM — JIT must match the
/// interpreter on both halves.
#[test]
fn avx256_logic_packed_movemask_match_interp() {
    const LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const HI: u128 = 0xFF00_FF00_1234_5678_9ABC_DEF0_0011_2233;
    jit_eq_interp(
        |a| {
            a.vpxor(ymm3, ymm0, ymm1).unwrap();
            a.vpand(ymm4, ymm0, ymm1).unwrap();
            a.vpcmpeqb(ymm5, ymm0, ymm1).unwrap();
            a.vpsubb(ymm6, ymm0, ymm1).unwrap();
            a.vpmovmskb(eax, ymm5).unwrap(); // 32-bit mask across 32 bytes
            a.vmovdqu(ymmword_ptr(SCRATCH), ymm1).unwrap(); // seed a 32-byte source
            a.vpor(ymm7, ymm0, ymmword_ptr(SCRATCH)).unwrap(); // 256 logic, mem source
            a.vpaddb(ymm8, ymm0, ymmword_ptr(SCRATCH)).unwrap(); // 256 packed, mem source
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LO;
            c.ymm_hi[0] = HI;
            c.xmm[1] = HI;
            c.ymm_hi[1] = LO;
        },
        &[],
    );
}

/// AVX2 broadcast / 128-lane insert+extract: register and memory-source
/// vpbroadcast (128 and 256 dests), vinserti128, vextracti128 — JIT == interp.
#[test]
fn avx2_broadcast_insert_extract_match_interp() {
    const LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const HI: u128 = 0xFF00_FF00_1234_5678_9ABC_DEF0_0011_2233;
    const INS: u128 = 0xAAAA_BBBB_CCCC_DDDD_1111_2222_3333_4444;
    jit_eq_interp(
        |a| {
            a.vpbroadcastb(ymm1, xmm0).unwrap(); // byte -> full YMM
            a.vpbroadcastd(xmm2, xmm0).unwrap(); // dword -> XMM (upper zeroed)
            a.vpbroadcastq(ymm3, xmm0).unwrap();
            a.vinserti128(ymm4, ymm0, xmm5, 1).unwrap(); // insert into the high lane
            a.vextracti128(xmm6, ymm0, 1).unwrap(); // extract the high lane
            a.vmovdqu(ymmword_ptr(SCRATCH), ymm0).unwrap(); // seed a source
            a.vpbroadcastw(ymm7, word_ptr(SCRATCH)).unwrap(); // memory-source broadcast
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LO;
            c.ymm_hi[0] = HI;
            c.xmm[5] = INS;
        },
        &[],
    );
}

/// AVX2 256-bit vpshufb (per-lane) + VEX shift-by-immediate, 256 and 128.
#[test]
fn avx256_shift_and_shuffle_match_interp() {
    const LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const HI: u128 = 0xFF00_FF00_1234_5678_9ABC_DEF0_0011_2233;
    // Shuffle indices: some in-lane byte positions, some with the high bit (zeroing).
    const IDX: u128 = 0x8000_0102_0304_0506_0708_090A_0B0C_0D0E;
    jit_eq_interp(
        |a| {
            a.vpshufb(ymm2, ymm0, ymm1).unwrap(); // per-128-lane shuffle across 256
            a.vpsllw(ymm3, ymm0, 3i32).unwrap();
            a.vpsrld(ymm4, ymm0, 5i32).unwrap();
            a.vpsraw(ymm5, ymm0, 2i32).unwrap();
            a.vpslld(xmm6, xmm0, 4i32).unwrap(); // 128-bit VEX shift (zeroes upper)
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LO;
            c.ymm_hi[0] = HI;
            c.xmm[1] = IDX;
            c.ymm_hi[1] = IDX;
        },
        &[],
    );
}

/// AVX2 cross-lane permutes: vpermq (imm), vpermd (reg control),
/// vperm2i128 (lane select + zero), vpalignr 256 and VEX.128 — JIT == interp.
#[test]
fn avx2_cross_lane_permutes_match_interp() {
    const LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const HI: u128 = 0xFF00_FF00_1234_5678_9ABC_DEF0_0011_2233;
    // vpermd control: one dword index per lane (only low 3 bits matter).
    const CTRL: u128 = 0x0000_0007_0000_0003_0000_0005_0000_0001;
    jit_eq_interp(
        |a| {
            a.vpermq(ymm2, ymm0, 0b_00_01_10_11i32).unwrap(); // reverse the 4 qwords
            a.vpermd(ymm3, ymm1, ymm0).unwrap(); // gather dwords by ymm1 control
            a.vperm2i128(ymm4, ymm0, ymm1, 0x31i32).unwrap(); // hi<-b.hi, lo<-a.hi
            a.vperm2i128(ymm5, ymm0, ymm1, 0x08i32).unwrap(); // lo lane zeroed
            a.vpalignr(ymm6, ymm0, ymm1, 5i32).unwrap(); // per-lane byte align
            a.vpalignr(xmm7, xmm0, xmm1, 3i32).unwrap(); // VEX.128 (zeroes upper)
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LO;
            c.ymm_hi[0] = HI;
            c.xmm[1] = CTRL;
            c.ymm_hi[1] = HI;
        },
        &[],
    );
}

/// CPU feature selection: the guest's `cpuid`/`xgetbv` observe the
/// embedder-chosen feature set, identically on interp and JIT. Default advertises no
/// AVX-512 (leaf-7 EBX bit 16 clear, XCR0=0x7); `v4` advertises it (bit 16 set,
/// XCR0=0xE7).
#[test]
fn cpu_features_drive_cpuid_and_xgetbv() {
    let snippet = |a: &mut CodeAssembler| {
        a.mov(eax, 7i32).unwrap();
        a.xor(ecx, ecx).unwrap();
        a.cpuid().unwrap();
        a.mov(dword_ptr(SCRATCH), ebx).unwrap(); // leaf-7 EBX
        a.mov(eax, 0i32).unwrap();
        a.xor(ecx, ecx).unwrap();
        a.xgetbv().unwrap();
        a.mov(dword_ptr(SCRATCH + 8), eax).unwrap(); // XCR0
        a.hlt().unwrap();
    };
    let run = |features: GuestCpuFeatures, backend: Box<dyn x86jit_core::Backend>| -> (u32, u32) {
        let mut asm = CodeAssembler::new(64).unwrap();
        snippet(&mut asm);
        let code = asm.assemble(CODE).unwrap();
        let input = VectorInput {
            cpu_init: CpuSnapshot {
                rip: CODE,
                ..Default::default()
            },
            mem_init: vec![
                MemChunk {
                    addr: CODE,
                    bytes: code,
                    kind: MemKind::Ram,
                },
                MemChunk {
                    addr: SCRATCH,
                    bytes: vec![0u8; SCRATCH_LEN],
                    kind: MemKind::Ram,
                },
            ],
            entry: CODE,
            run: RunSpec::UntilExit,
        };
        let out = run_with_backend_features(&input, backend, features);
        let scratch = out.mem.iter().find(|c| c.addr == SCRATCH).unwrap();
        let leaf7 = u32::from_le_bytes(scratch.bytes[0..4].try_into().unwrap());
        let xcr0v = u32::from_le_bytes(scratch.bytes[8..12].try_into().unwrap());
        (leaf7, xcr0v)
    };

    for (feat, avx512, xcr0) in [
        (GuestCpuFeatures::default(), false, 0x7u32),
        (GuestCpuFeatures::v4(), true, 0xE7u32),
    ] {
        let i = run(feat, Box::new(InterpreterBackend));
        let j = run(feat, Box::new(JitBackend::new()));
        assert_eq!(i, j, "interp and JIT must observe the same features");
        assert_eq!((i.0 & (1 << 16)) != 0, avx512, "AVX512F bit for {feat:?}");
        assert_eq!(i.1, xcr0, "XCR0 for {feat:?}");
    }
}

/// BMI2 pdep/pext (flagless bit gather/scatter) + mulx (flagless widening multiply)
/// — JIT == interp; both flagless, so flags stay put.
#[test]
fn pdep_pext_mulx_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "pdep/pext",
            helpers: &[("bmi_helper", 2)],
            oracle: "core interp::bmi_tests::bmi_result_semantics (explicit result constants; limited inputs)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, 0x1234_5678_9ABC_DEF0u64).unwrap();
            a.mov(rbx, 0x0F0F_0F0F_0F0F_0F0Fu64).unwrap(); // mask
            a.pdep(rcx, rax, rbx).unwrap();
            a.pext(rsi, rax, rbx).unwrap();
            a.mov(rdx, 0x1_0000_0003u64).unwrap(); // mulx's implicit multiplier
            a.mulx(r8, r9, rax).unwrap(); // r8=hi, r9=lo = rdx*rax
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// BMI2 flagless shifts/rotate: shlx/shrx/sarx/rorx reuse the existing
/// shift/rotate IR with FlagMask::NONE — same result, flags untouched — JIT == interp.
#[test]
fn bmi_flagless_shifts_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0xF234_5678_9ABC_DEF0u64).unwrap();
            a.mov(rcx, 12u64).unwrap();
            a.shlx(rbx, rax, rcx).unwrap();
            a.shrx(rdx, rax, rcx).unwrap();
            a.sarx(rsi, rax, rcx).unwrap(); // arithmetic: sign fill
            a.rorx(rdi, rax, 20u32).unwrap(); // imm8 count
            a.shlx(r8d, eax, ecx).unwrap(); // 32-bit
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// BMI1/BMI2 family: andn/blsi/blsr/blsmsk/bextr/bzhi — the JIT's bmi
/// helper path (stack-slot result+CF, flag extraction) matches interp. Semantics are
/// pinned separately by the bmi_result unit test.
#[test]
fn bmi_family_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "andn/bextr/blsi/blsmsk/blsr/bzhi",
            helpers: &[("bmi_helper", 8)],
            oracle: "core interp::bmi_tests::bmi_result_semantics (explicit result constants; limited inputs)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, 0x0F0F_0F0Cu64).unwrap();
            a.mov(rbx, 0xFF00_FF00u64).unwrap();
            a.andn(rcx, rax, rbx).unwrap();
            a.blsi(rdx, rax).unwrap();
            a.blsr(rsi, rax).unwrap();
            a.blsmsk(rdi, rax).unwrap();
            a.mov(r8, 4u64 | (8u64 << 8)).unwrap();
            a.bextr(r9, rax, r8).unwrap();
            a.mov(r10, 8u64).unwrap();
            a.bzhi(r11, rax, r10).unwrap();
            a.andn(r12d, eax, ebx).unwrap(); // 32-bit form (size seam)
            a.mov(r13, 0u64).unwrap();
            a.blsr(r14, r13).unwrap(); // zero-source: CF=1, ZF=1
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// v3 scalars tzcnt/lzcnt/movbe: counts defined on a zero source (=
/// bit-width) with CF/ZF, and byte-swapped load/store — JIT == interp.
#[test]
fn tzcnt_lzcnt_movbe_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0x0000_0000_00FF_0000u64).unwrap(); // 16 trailing zeros
            a.tzcnt(rbx, rax).unwrap();
            a.lzcnt(rcx, rax).unwrap();
            a.tzcnt(esi, eax).unwrap(); // 32-bit form
            a.mov(rdx, 0u64).unwrap();
            a.tzcnt(rdi, rdx).unwrap(); // zero -> 64, CF=1, ZF=0
            a.lzcnt(r8, rdx).unwrap(); // zero -> 64
                                       // movbe round-trip: store rax, byteswap-load into r9, byteswap-store back.
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.movbe(r9, qword_ptr(SCRATCH)).unwrap();
            a.movbe(qword_ptr(SCRATCH + 8), r9).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// Host codegen target: a JIT pinned to `HostTarget::Baseline` (no AVX)
/// must still execute a guest AVX2 op correctly — Cranelift lowers the 256-bit lanes
/// to SSE, so interp == baseline-JIT. Proves the host-codegen axis is orthogonal to
/// the guest ISA and stays guest-invisible.
#[test]
fn baseline_host_target_lowers_guest_avx_to_sse() {
    const A: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const B: u128 = 0x1010_1010_1010_1010_2020_2020_2020_2020;
    let mut asm = CodeAssembler::new(64).unwrap();
    asm.vpaddb(ymm2, ymm0, ymm1).unwrap(); // AVX2 256-bit packed byte add
    asm.vmovdqu(ymmword_ptr(SCRATCH), ymm2).unwrap();
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();
    let mut cpu = CpuSnapshot {
        rip: CODE,
        ..Default::default()
    };
    cpu.xmm[0] = A;
    cpu.ymm_hi[0] = B;
    cpu.xmm[1] = B;
    cpu.ymm_hi[1] = A;
    let input = VectorInput {
        cpu_init: cpu,
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: SCRATCH,
                bytes: vec![0u8; SCRATCH_LEN],
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    };
    let f = GuestCpuFeatures::default();
    let interp = run_with_backend_features(&input, Box::new(InterpreterBackend), f);
    let jit = run_with_backend_inspected(
        &input,
        Box::new(JitBackend::with_host_target(HostTarget::Baseline)),
        f,
        CpuMode::Long64,
        |vm| {
            assert_compiled(vm);
            assert!(semantic_helpers(vm).is_empty());
        },
    );
    assert_eq!(interp.exit, ExitKind::Hlt);
    assert_eq!(jit.exit, ExitKind::Hlt);
    assert!(
        compare(&interp, &jit, &[]).is_none(),
        "baseline-pinned JIT diverged from interp:\n{}",
        compare(&interp, &jit, &[]).unwrap()
    );
}

/// AVX-512 write-masking: masked `vmovdqu32 xmm{k1}` merge + `{k1}{z}`
/// zero. Asserts the exact blended bytes (correctness of the shared write_masked), and
/// that interp == JIT. k1 = 0b0101 → dword lanes 0,2 written, 1,3 merged/zeroed.
#[test]
fn avx512_masked_vmovdqu32_merge_and_zero() {
    let build = |a: &mut CodeAssembler| {
        a.mov(dword_ptr(SCRATCH), 0x1111_1111u32 as i32).unwrap();
        a.mov(dword_ptr(SCRATCH + 4), 0x2222_2222u32 as i32)
            .unwrap();
        a.mov(dword_ptr(SCRATCH + 8), 0x3333_3333u32 as i32)
            .unwrap();
        a.mov(dword_ptr(SCRATCH + 12), 0x4444_4444u32 as i32)
            .unwrap();
        a.mov(eax, 0xAAAA_AAAAu32 as i32).unwrap();
        for off in [16u64, 20, 24, 28] {
            a.mov(dword_ptr(SCRATCH + off), eax).unwrap();
        }
        a.mov(eax, 0b0101i32).unwrap();
        a.kmovw(k1, eax).unwrap();
        a.vmovdqu32(xmm0, xmmword_ptr(SCRATCH)).unwrap(); // src
        a.vmovdqu32(xmm1, xmmword_ptr(SCRATCH + 16)).unwrap(); // merge base
        a.vmovdqu32(xmm1.k1(), xmm0).unwrap(); // masked merge
        a.vmovdqu32(xmmword_ptr(SCRATCH + 32), xmm1).unwrap();
        a.vmovdqu32(xmm2, xmmword_ptr(SCRATCH + 16)).unwrap();
        a.vmovdqu32(xmm2.k1().z(), xmm0).unwrap(); // masked zero
        a.vmovdqu32(xmmword_ptr(SCRATCH + 48), xmm2).unwrap();
        a.hlt().unwrap();
    };
    // interp == JIT (both route the masked op through the same write_masked helper).
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vmovdqu32",
            helpers: &[("vmaskmov_helper", 2)],
            oracle: "GAP: no independent oracle for this masked register move; this test checks helper marshalling only",
        },GuestCpuFeatures::v4(), build, |_| {}, &[]);

    // Absolute correctness: run interp, check the blended bytes.
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();
    let input = VectorInput {
        cpu_init: CpuSnapshot {
            rip: CODE,
            ..Default::default()
        },
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: SCRATCH,
                bytes: vec![0u8; SCRATCH_LEN],
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    };
    let out =
        run_with_backend_features(&input, Box::new(InterpreterBackend), GuestCpuFeatures::v4());
    let s = out.mem.iter().find(|c| c.addr == SCRATCH).unwrap();
    let dw = |off: usize| u32::from_le_bytes(s.bytes[off..off + 4].try_into().unwrap());
    // merge: lanes 0,2 from src; 1,3 kept from the 0xAAAAAAAA base.
    assert_eq!(
        [dw(32), dw(36), dw(40), dw(44)],
        [0x1111_1111, 0xAAAA_AAAA, 0x3333_3333, 0xAAAA_AAAA]
    );
    // zero: lanes 0,2 from src; 1,3 zeroed.
    assert_eq!(
        [dw(48), dw(52), dw(56), dw(60)],
        [0x1111_1111, 0, 0x3333_3333, 0]
    );
}

/// AVX-512 foundation: unmasked 512-bit `vmovdqu64` load, `vmovdqa64`
/// register move, and store round-trip all four ZMM lanes — JIT == interp. Seeds 8
/// distinct qwords, moves them through a ZMM, and compares the stored result memory.
#[test]
fn avx512_vmovdqu512_load_mov_store_match_interp() {
    jit_eq_interp(
        |a| {
            for i in 0..8u64 {
                let v = 0xDEAD_0000_0000_0000u64 | (0x1111_1111_1111u64.wrapping_mul(i + 1));
                a.mov(rax, v).unwrap();
                a.mov(qword_ptr(SCRATCH + i * 8), rax).unwrap();
            }
            a.vmovdqu64(zmm1, zmmword_ptr(SCRATCH)).unwrap(); // 512-bit load
            a.vmovdqa64(zmm3, zmm1).unwrap(); // reg-reg 512-bit move
            a.vmovdqu64(zmmword_ptr(SCRATCH + 0x80), zmm3).unwrap(); // 512-bit store
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// AVX-512 grind: EVEX/VEX scalar-ish ops that CachyOS v4 binaries
/// hit — vpinsrq/vpextrq (VEX lane in/out), vpmaxuq (EVEX 64-bit unsigned max),
/// and vpbroadcastd from a GPR — all JIT == interp.
#[test]
fn avx512_evex_scalar_ops_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0xDEAD_BEEF_1234_5678u64).unwrap();
            a.vpinsrq(xmm1, xmm0, rax, 1).unwrap(); // insert into qword lane 1
            a.vpextrq(rbx, xmm1, 1).unwrap(); // rbx == rax
            a.vpmaxuq(xmm4, xmm2, xmm3).unwrap(); // unsigned 64-bit max per lane
            a.mov(ecx, 0x0A0B_0C0Du32 as i32).unwrap();
            a.vpbroadcastd(xmm5, ecx).unwrap(); // broadcast GPR dword → xmm
            a.hlt().unwrap();
        },
        |c| {
            // lane0 low, lane1 high. High bit set → distinguishes unsigned from signed.
            c.xmm[2] = 0x0000_0000_0000_0001 | (0x8000_0000_0000_0000u128 << 64);
            c.xmm[3] = 0xFFFF_FFFF_FFFF_FFFF | (0x0000_0000_0000_0002u128 << 64);
        },
        &[],
    );
}

/// AVX-512 opmask moves: kmov{b,w,d,q} between GPR, opmask, opmask,
/// and memory — width truncation and round-trips all JIT == interp.
#[test]
fn avx512_kmov_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(eax, 0xABCD_1234u32 as i32).unwrap();
            a.kmovd(k1, eax).unwrap(); // GPR → k
            a.kmovd(ebx, k1).unwrap(); // k → GPR (rbx = 0xABCD1234)
            a.kmovw(k2, k1).unwrap(); // k → k (16-bit)
            a.kmovw(ecx, k2).unwrap(); // rcx = 0x1234
            a.kmovb(k3, eax).unwrap(); // GPR → k (8-bit)
            a.kmovb(edx, k3).unwrap(); // rdx = 0x34
            a.kmovd(dword_ptr(SCRATCH), k1).unwrap(); // k → mem
            a.kmovd(k4, dword_ptr(SCRATCH)).unwrap(); // mem → k
            a.kmovd(esi, k4).unwrap(); // rsi = 0xABCD1234
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// AVX-512 opmask subsystem: mask-producing compare `vpcmpb` → k and
/// the `kortest` flag test that consumes it. Captures ZF/CF for an all-equal mask
/// (→ CF=1) and a partially-equal mask (→ CF=0, ZF=0) — JIT == interp.
#[test]
fn avx512_vpcmp_kortest_match_interp() {
    const A: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    // B differs from A in some bytes → EQ mask has holes; all-equal case uses A vs A.
    const B: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_01FF;
    jit_eq_interp(
        |a| {
            a.vpcmpb(k1, xmm0, xmm1, 0).unwrap(); // EQ, 16 byte lanes → k1
            a.kortestw(k1, k1).unwrap(); // ZF=(k1==0), CF=(k1==0xFFFF)
            a.setz(r8b).unwrap();
            a.setb(r9b).unwrap();
            a.vpcmpb(k2, xmm0, xmm0, 0).unwrap(); // all equal → mask = 0xFFFF
            a.kortestw(k2, k2).unwrap();
            a.setz(r10b).unwrap();
            a.setb(r11b).unwrap(); // expect CF=1
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.xmm[1] = B;
        },
        &[],
    );
}

/// Memory-source `src2` for the EVEX mask-producing compares: glibc folds the second
/// operand as a load (`vpcmpeqb k, zmm, [rsi]`). The B operand is staged into
/// SCRATCH, then each compare reads it from memory; masks move to GPRs so the opmask
/// results are compared JIT == interp across `vpcmpeqb`, `vpcmp[u]d`, and `vptestnmb`, at
/// 128- and 256-bit.
#[test]
fn avx512_vpcmp_vptest_mem_src_match_interp() {
    const A: u128 = 0x000E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const B: u128 = 0x800E_0D0C_0B0A_0908_0706_0504_0302_01FF;
    const HI_A: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const HI_B: u128 = 0x1111_2222_3333_4444_5555_6666_7777_9999;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // Stage B (ymm1) into SCRATCH so the compares can fold it as a memory operand.
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(ymmword_ptr(rax), ymm1).unwrap();
            // vpcmpeqb k1, xmm0, [scratch]  (128-bit, byte lanes)
            a.vpcmpeqb(k1, xmm0, xmmword_ptr(rax)).unwrap();
            a.kmovd(r8d, k1).unwrap();
            // vpcmpd k2, xmm0, [scratch], 6 (signed GT, dword lanes)
            a.vpcmpd(k2, xmm0, xmmword_ptr(rax), 6).unwrap();
            a.kmovd(r9d, k2).unwrap();
            // vpcmpud k3, xmm0, [scratch], 1 (unsigned LT, dword lanes)
            a.vpcmpud(k3, xmm0, xmmword_ptr(rax), 1).unwrap();
            a.kmovd(r10d, k3).unwrap();
            // vptestnmb k4, xmm0, [scratch]  ((a & b) == 0 per byte)
            a.vptestnmb(k4, xmm0, xmmword_ptr(rax)).unwrap();
            a.kmovd(r11d, k4).unwrap();
            // 256-bit form: vpcmpeqb k5, ymm0, [scratch] → 32 mask bits
            a.vpcmpeqb(k5, ymm0, ymmword_ptr(rax)).unwrap();
            a.kmovd(r12d, k5).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = HI_A;
            c.xmm[1] = B;
            c.ymm_hi[1] = HI_B;
        },
        &[],
    );
}

/// Memory-source `src2`/`src3` for the unmasked EVEX data ops, at 512-bit:
/// `vpxorq`/`vpternlogd` (logic), `vpaddq` (packed arith — the 512-bit form was entirely
/// unlifted), and `vpbroadcastw zmm, [mem]` (element broadcast). glibc folds these operands
/// as loads. Operands are staged in SCRATCH; results left in ZMM are compared JIT == interp.
#[test]
fn avx512_mem_src_data_ops_match_interp() {
    const A: u128 = 0xF0F0_F0F0_0F0F_0F0F_AAAA_5555_1234_5678;
    const A_HI: u128 = 0x0FF0_1234_DEAD_BEEF_5A5A_A5A5_9999_0000;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            // Stage zmm0 = {A, A_HI, A, A_HI} (512 bits) into SCRATCH, then fold as memory.
            a.vmovdqu64(zmmword_ptr(rax), zmm0).unwrap();
            a.vpxorq(zmm1, zmm0, zmmword_ptr(rax)).unwrap(); // a ^ a == 0
            a.vpternlogd(zmm2, zmm0, zmmword_ptr(rax), 0x96).unwrap(); // xor3 truth table
            a.vpaddq(zmm3, zmm0, zmmword_ptr(rax)).unwrap(); // 512-bit packed add
            a.vpbroadcastw(zmm4, word_ptr(rax)).unwrap(); // broadcast low word across 512
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = A_HI;
            c.zmm_hi[0] = [A, A_HI];
            // zmm2 is also a source of vpternlogd (dst is src1); give it a known value.
            c.xmm[2] = A_HI;
            c.ymm_hi[2] = A;
            c.zmm_hi[2] = [A_HI, A];
        },
        &[],
    );
}

/// AVX-512 write-masked **memory** moves: `vmovdqu8 v{k}{z}, [mem]` (load,
/// zeroing and merge) and `[mem]{k}, v` (store). Element-wise so masked-off lanes are
/// zeroed/kept and never touch memory. Staged through SCRATCH: store A, masked-load it two
/// ways, masked-store A into a second slot, read that slot back — all vector results are
/// compared JIT == interp.
#[test]
fn avx512_masked_mem_move_match_interp() {
    const A: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const A_HI: u128 = 0x1F1E_1D1C_1B1A_1918_1716_1514_1312_1110;
    const MERGE: u128 = 0xEEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vmovdqu8",
            helpers: &[("vmaskmov_mem_helper", 3)],
            oracle: "native.rs::native_masked_mem_move_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(ymmword_ptr(rax), ymm0).unwrap(); // stage A (ymm0) at [scratch]
            a.mov(ecx, 0x000F_A5A5u32).unwrap();
            a.kmovd(k1, ecx).unwrap(); // 32-bit byte mask over the 256-bit operand
                                       // masked load, zeroing: inactive byte lanes → 0.
            a.vmovdqu8(ymm1.k1().z(), ymmword_ptr(rax)).unwrap();
            // masked load, merge: inactive byte lanes keep ymm2's prior bytes.
            a.vmovdqu8(ymm2.k1(), ymmword_ptr(rax)).unwrap();
            // masked store into [scratch+32]; inactive byte lanes stay 0 (SCRATCH is zeroed).
            a.vmovdqu8(ymmword_ptr(rax + 32).k1(), ymm0).unwrap();
            a.vmovdqu(ymm3, ymmword_ptr(rax + 32)).unwrap(); // read the store result back
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = A_HI;
            c.xmm[2] = MERGE; // merge base (low 128)
            c.ymm_hi[2] = MERGE; // merge base (high 128)
        },
        &[],
    );
}

/// AVX-512 ops the real v4 coreutils corpus hits: per-lane population count
/// `vpopcnt{d,q}`, opmask interleave `kunpckbw`, two-table permute `vpermt2d`, and the
/// 256-bit lane extract `vextracti32x8`. Full 512-bit inputs come from the init snapshot;
/// results (ZMM + a GPR-materialized opmask) are compared JIT == interp.
#[test]
fn avx512_permute_popcnt_kunpck_match_interp() {
    const L0: u128 = 0xF0F0_FFFF_0001_8000_DEAD_BEEF_1234_5678;
    const L1: u128 = 0x0000_0000_FFFF_FFFF_8080_8080_0101_0101;
    const L2: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const L3: u128 = 0x0102_0408_1020_4080_FEFE_FEFE_AAAA_5555;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpermt2d",
            helpers: &[("vpermt2_helper", 1)],
            oracle: "native.rs::native_vpopcnt_vpermt2_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // vpopcntq/d over the full 512-bit zmm0 → zmm5 / zmm6.
            a.vpopcntq(zmm5, zmm0).unwrap();
            a.vpopcntd(zmm6, zmm0).unwrap();
            // kunpckbw k3, k1, k2 → (k1_low8 << 8) | k2_low8; materialize into a GPR.
            a.mov(eax, 0x00A5u32).unwrap();
            a.kmovd(k1, eax).unwrap();
            a.mov(eax, 0x005Au32).unwrap();
            a.kmovd(k2, eax).unwrap();
            a.kunpckbw(k3, k1, k2).unwrap();
            a.kmovd(r8d, k3).unwrap();
            // vpermt2d zmm2{}, zmm3(index), zmm1(table1); zmm2 is table0 + result.
            a.vpermt2d(zmm2, zmm3, zmm1).unwrap();
            // vextracti32x8 ymm7, zmm0, 1 → the high 256-bit lane of zmm0.
            a.vextracti32x8(ymm7, zmm0, 1).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = L0;
            c.ymm_hi[0] = L1;
            c.zmm_hi[0] = [L2, L3];
            c.xmm[1] = L3;
            c.ymm_hi[1] = L2;
            c.zmm_hi[1] = [L1, L0];
            // zmm3 = per-dword indices into the 32-lane {zmm2, zmm1} table.
            c.xmm[3] = 0x0000_0011_0000_0002_0000_0013_0000_0004;
            c.ymm_hi[3] = 0x0000_0005_0000_0016_0000_0007_0000_0018;
            c.zmm_hi[3] = [
                0x0000_0009_0000_001A_0000_000B_0000_001C,
                0x0000_000D_0000_001E_0000_000F_0000_0000,
            ];
            c.xmm[2] = L1;
            c.ymm_hi[2] = L0;
            c.zmm_hi[2] = [L3, L2];
        },
        &[],
    );
}

/// VEX/EVEX scalar float arithmetic + int conversions the coreutils corpus hits:
/// 3-operand `vmulsd`/`vaddsd`, `vmovsd` merge, the unsigned conversions `vcvtusi2sd` /
/// `vcvttsd2usi` (which glibc's number formatting uses), and `vcomisd`'s flags. The unsigned
/// input exceeds i64::MAX so the signed vs unsigned paths differ. Compared JIT == interp.
#[test]
fn avx512_vex_float_and_unsigned_cvt_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // rdx = 0xC000_0000_0000_0000 (> i64::MAX): unsigned→double must not go negative.
            a.mov(rdx, 0xC000_0000_0000_0000u64).unwrap();
            a.vcvtusi2sd(xmm0, xmm0, rdx).unwrap(); // xmm0 = (double)rdx (unsigned)
            a.vmulsd(xmm1, xmm0, xmm2).unwrap(); // xmm1 = xmm0 * xmm2
            a.vaddsd(xmm3, xmm1, xmm0).unwrap(); // xmm3 = xmm1 + xmm0
            a.vcvttsd2usi(r8, xmm0).unwrap(); // r8 = (u64)xmm0 truncated
            a.vcomisd(xmm0, xmm2).unwrap(); // set ZF/PF/CF from the compare
            a.setb(r9b).unwrap(); // capture CF into a GPR
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = 0; // built in-snippet from rdx
            c.xmm[2] = 2.5f64.to_bits() as u128; // multiplier
        },
        &[],
    );
}

/// AVX-512 `vptestm`/`vptestnm` → opmask: `k[i] = (a & b) != 0` (or `== 0`
/// for the `nm` "not-mask" form glibc's strlen uses to find zero bytes). Byte and dword
/// lanes, 128- and 256-bit, mask moved to a GPR so the opmask result is compared —
/// JIT == interp.
#[test]
fn avx512_vptest_to_mask_match_interp() {
    // Byte 2 of xmm1 is zero, so vptestnmb marks it; xmm0/xmm1 share some bits.
    const A: u128 = 0xFF01_8040_0102_0408_1020_4080_00FF_0F0F;
    const B: u128 = 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vptestmb(k1, xmm0, xmm1).unwrap(); // (a&b)!=0 per byte
            a.kmovd(r8d, k1).unwrap();
            a.vptestnmb(k2, xmm0, xmm1).unwrap(); // (a&b)==0 per byte
            a.kmovd(r9d, k2).unwrap();
            a.vptestmd(k3, xmm0, xmm1).unwrap(); // dword lanes
            a.kmovd(r10d, k3).unwrap();
            a.vptestnmb(k4, ymm2, ymm3).unwrap(); // 256-bit → 32 mask bits
            a.kmovd(r11d, k4).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.xmm[1] = B;
            c.xmm[2] = A;
            c.ymm_hi[2] = B;
            c.xmm[3] = B;
            c.ymm_hi[3] = A;
        },
        &[],
    );
}

/// AVX-512 dedicated-opcode masked compares: the EVEX forms of
/// `vpcmpeq{b,d}` / `vpcmpgt{b,d}` write an opmask `k` (glibc's heaviest AVX-512 op).
/// Each mask is moved to a GPR with `kmovd` so the *opmask result itself* — not just
/// vector state — is compared JIT == interp, across 128- and 256-bit forms and a
/// write-masked variant.
#[test]
fn avx512_vpcmpeq_gt_to_mask_match_interp() {
    // A vs B: byte lanes 0 and 15 differ; signed byte 15 is 0x80 (< everything).
    const A: u128 = 0x000E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const B: u128 = 0x800E_0D0C_0B0A_0908_0706_0504_0302_01FF;
    const HI_A: u128 = 0x1111_1111_1111_1111_2222_2222_2222_2222;
    const HI_B: u128 = 0x1111_1111_1111_1111_2222_2222_2222_3333;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // EQ, byte lanes → k1; move the mask to a GPR to compare it directly.
            a.vpcmpeqb(k1, xmm0, xmm1).unwrap();
            a.kmovd(r8d, k1).unwrap();
            // signed GT, byte lanes → k2.
            a.vpcmpgtb(k2, xmm0, xmm1).unwrap();
            a.kmovd(r9d, k2).unwrap();
            // EQ, dword lanes → k3 (4 lanes over 128 bits).
            a.vpcmpeqd(k3, xmm0, xmm1).unwrap();
            a.kmovd(r10d, k3).unwrap();
            // signed GT, dword lanes → k4.
            a.vpcmpgtd(k4, xmm0, xmm1).unwrap();
            a.kmovd(r11d, k4).unwrap();
            // 256-bit form: EQ byte lanes over ymm → k5 (32 mask bits).
            a.vpcmpeqb(k5, ymm2, ymm3).unwrap();
            a.kmovd(r12d, k5).unwrap();
            // Write-masked: k7 restricts which lanes compare; equal inputs give all-ones
            // ANDed with k7, so the result must equal k7's low 16 bits.
            a.mov(eax, 0x5A5Ai32).unwrap();
            a.kmovw(k7, eax).unwrap();
            a.vpcmpeqb(k6.k7(), xmm0, xmm0).unwrap();
            a.kmovd(r13d, k6).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.xmm[1] = B;
            c.xmm[2] = A;
            c.ymm_hi[2] = HI_A;
            c.xmm[3] = B;
            c.ymm_hi[3] = HI_B;
        },
        &[],
    );
}

/// AVX-512 EVEX lane ops: `vinserti32x4`/`64x2` (128-bit lane insert),
/// `vinserti64x4` (256-bit half insert) and `valignd`/`valignq` (cross-512 element
/// shift), each crossing a lane boundary — JIT == interp.
#[test]
fn avx512_lane_ops_match_interp() {
    // Fill all four 128-bit lanes of ZMM `r` with a register-distinct pattern.
    fn seed(c: &mut CpuSnapshot, r: usize, tag: u128) {
        c.xmm[r] = tag ^ 0x1111_1111_1111_1111_1111_1111_1111_1111;
        c.ymm_hi[r] = tag ^ 0x2222_2222_2222_2222_2222_2222_2222_2222;
        c.zmm_hi[r][0] = tag ^ 0x3333_3333_3333_3333_3333_3333_3333_3333;
        c.zmm_hi[r][1] = tag ^ 0x4444_4444_4444_4444_4444_4444_4444_4444;
    }
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "valignd/valignq",
            helpers: &[("valign_helper", 2)],
            oracle: "native.rs::native_lane_ops_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.vinserti32x4(zmm0, zmm1, xmm2, 2).unwrap(); // 128-bit into lane 2
            a.vinserti64x2(zmm3, zmm4, xmm5, 3).unwrap(); // 128-bit into lane 3
            a.vinserti64x4(zmm6, zmm7, ymm8, 1).unwrap(); // 256-bit into the high half
            a.valignd(zmm9, zmm10, zmm11, 3).unwrap(); // shift right 3 dwords
            a.valignq(zmm12, zmm13, zmm14, 5).unwrap(); // shift right 5 qwords
            a.hlt().unwrap();
        },
        |c| {
            // Seed every source register with a distinct pattern (its index as the tag).
            for r in [1usize, 2, 4, 5, 7, 8, 10, 11, 13, 14] {
                seed(c, r, r as u128);
            }
        },
        &[],
    );
}

/// AVX-512 masked EVEX logic: `vpxor/vpand/vpor{d,q}` with a write-mask,
/// covering merge (keep dst) vs zero `{z}`, and the all-ones / all-zero mask edges, at
/// 128- and 256-bit widths — JIT == interp (both route through `write_masked`).
#[test]
fn avx512_masked_logic_match_interp() {
    const A: u128 = 0xAAAA_AAAA_BBBB_BBBB_CCCC_CCCC_DDDD_DDDD;
    const B: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const D: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10; // merge-dst seed
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpandd/vpord/vpxord/vpxorq",
            helpers: &[("vmaskmov_helper", 6)],
            oracle: "native.rs::native_masked_logic_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010i32).unwrap();
            a.kmovw(k1, eax).unwrap(); // partial mask
            a.mov(eax, 0xFFFFi32).unwrap();
            a.kmovw(k2, eax).unwrap(); // all-ones
            a.xor(eax, eax).unwrap();
            a.kmovw(k3, eax).unwrap(); // all-zero
            a.vpxord(xmm0.k1(), xmm1, xmm2).unwrap(); // merge, dword granularity
            a.vpxorq(xmm3.k1().z(), xmm1, xmm2).unwrap(); // zero, qword granularity
            a.vpandd(xmm4.k2(), xmm1, xmm2).unwrap(); // all-ones merge = full write
            a.vpord(xmm5.k3().z(), xmm1, xmm2).unwrap(); // all-zero zeroing = zeroed
            a.vpord(xmm6.k3(), xmm1, xmm2).unwrap(); // all-zero merge = dst unchanged
            a.vpxord(ymm7.k1(), ymm1, ymm2).unwrap(); // 256-bit masked
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.xmm[2] = B;
            c.ymm_hi[1] = B;
            c.ymm_hi[2] = A;
            for r in [0, 3, 4, 5, 6, 7] {
                c.xmm[r] = D;
            }
            c.ymm_hi[7] = D;
        },
        &[],
    );
}

/// MMX↔XMM bridge `movq2dq` / `movdq2q`: XMM→MMX→XMM round-trip through the
/// aliased x87 register. JIT must match interp bit-for-bit (the Unicorn differential
/// validates the aliasing against a HW-ish oracle; the native oracle can't capture x87).
#[test]
fn mmx_bridge_match_interp() {
    const A: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.movdq2q(mm0, xmm0).unwrap(); // xmm0.lo -> mm0 (fpr[0])
            a.movdq2q(mm5, xmm1).unwrap(); // xmm1.lo -> mm5 (fpr[5])
            a.movq2dq(xmm2, mm0).unwrap(); // mm0 -> xmm2 (upper zeroed)
            a.movq2dq(xmm3, mm5).unwrap(); // mm5 -> xmm3
            a.emms().unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.xmm[1] = !A;
        },
        &[],
    );
}

/// Masked EVEX unary lane ops `vplzcnt{d,q}` / `vprol{d,q}` / `vpconflict{d,q}`,
/// unmasked + masked-merge + zeroing at 128/256-bit. JIT must match interp bit-for-bit
/// (the native oracle validates the lane math + opmask semantics against real hardware).
#[test]
fn vp_unary_lane_variants_match_interp() {
    const A: u128 = 0x0000_0002_0000_0002_0000_0100_0000_0002; // dwords w/ repeats for conflict
    const D: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10; // merge-dst seed
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpconflictd/vplzcntd/vplzcntq/vprold/vprolq",
            helpers: &[("vp_unary_lane_helper", 10)],
            oracle: "native.rs::native_vp_unary_lane_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010i32).unwrap();
            a.kmovw(k1, eax).unwrap(); // partial mask
            a.vplzcntd(xmm0, xmm1).unwrap();
            a.vplzcntq(xmm2, xmm1).unwrap();
            a.vprold(xmm3, xmm1, 7).unwrap();
            a.vprolq(xmm4, xmm1, 13).unwrap();
            a.vpconflictd(xmm5, xmm1).unwrap();
            a.vplzcntd(xmm6.k1(), xmm1).unwrap(); // merge
            a.vprold(xmm7.k1().z(), xmm1, 3).unwrap(); // zeroing
            a.vpconflictd(xmm8.k1().z(), xmm1).unwrap(); // zeroing
            a.vplzcntd(ymm9, ymm1).unwrap(); // 256-bit
            a.vprold(ymm10.k1(), ymm1, 5).unwrap(); // 256-bit masked merge
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.ymm_hi[1] = A ^ 0x11;
            for r in [0, 2, 3, 4, 5, 6, 7, 8, 9, 10] {
                c.xmm[r] = D;
                c.ymm_hi[r] = D;
            }
        },
        &[],
    );
}

/// Masked EVEX blend `vpblendm{d,q}`, merge + zeroing at 128/256-bit. JIT must
/// match interp bit-for-bit (native oracle validates the blend-control against hardware).
#[test]
fn vp_blendm_variants_match_interp() {
    const A: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const B: u128 = 0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000;
    const D: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpblendmd/vpblendmq",
            helpers: &[("vp_blendm_helper", 4)],
            oracle: "native.rs::native_vp_blendm_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010i32).unwrap();
            a.kmovw(k1, eax).unwrap();
            a.vpblendmd(xmm0.k1(), xmm1, xmm2).unwrap(); // merge
            a.vpblendmq(xmm3.k1().z(), xmm1, xmm2).unwrap(); // zeroing
            a.vpblendmd(xmm4.k1().z(), xmm1, xmm2).unwrap(); // zeroing
            a.vpblendmd(ymm5.k1(), ymm1, ymm2).unwrap(); // 256-bit merge
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.xmm[2] = B;
            c.ymm_hi[1] = B;
            c.ymm_hi[2] = A;
            for r in [0, 3, 4, 5] {
                c.xmm[r] = D;
                c.ymm_hi[r] = D;
            }
        },
        &[],
    );
}

/// Masked EVEX 128-bit-lane shuffle `vshuff32x4` / `vshuff64x2` at 256-bit,
/// unmasked + masked merge + zeroing. JIT must match interp bit-for-bit (native oracle
/// validates the lane selection against hardware).
#[test]
fn vshuf_lane_variants_match_interp() {
    const A: u128 = 0x1111_1111_2222_2222_3333_3333_4444_4444;
    const AH: u128 = 0x5555_5555_6666_6666_7777_7777_8888_8888;
    const B: u128 = 0x9999_9999_AAAA_AAAA_BBBB_BBBB_CCCC_CCCC;
    const BH: u128 = 0xDDDD_DDDD_EEEE_EEEE_FFFF_FFFF_0000_0000;
    const D: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vshuff32x4/vshuff64x2",
            helpers: &[("vshuf_lane_helper", 4)],
            oracle: "native.rs::native_vshuf_lane_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010i32).unwrap();
            a.kmovw(k1, eax).unwrap();
            a.vshuff32x4(ymm0, ymm1, ymm2, 0b11).unwrap(); // low from a lane1, high from b lane1
            a.vshuff64x2(ymm3, ymm1, ymm2, 0b01).unwrap();
            a.vshuff32x4(ymm4.k1(), ymm1, ymm2, 0b10).unwrap(); // merge
            a.vshuff32x4(ymm5.k1().z(), ymm1, ymm2, 0b01).unwrap(); // zeroing
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.ymm_hi[1] = AH;
            c.xmm[2] = B;
            c.ymm_hi[2] = BH;
            for r in [0, 3, 4, 5] {
                c.xmm[r] = D;
                c.ymm_hi[r] = D;
            }
        },
        &[],
    );
}

/// Masked EVEX `vpmultishiftqb` at 128-bit, unmasked + masked merge + zeroing.
/// JIT must match interp bit-for-bit (native oracle validates the byte gather against
/// hardware).
#[test]
fn vp_multishift_variants_match_interp() {
    const CTRL: u128 = 0x0038_0030_0028_0020_0018_0010_0008_0000; // per-byte shifts
    const DATA: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
    const D: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpmultishiftqb",
            helpers: &[("vp_multishift_helper", 3)],
            oracle: "native.rs::native_vp_multishift_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010_1100_0011_0101i32).unwrap();
            a.kmovw(k1, eax).unwrap();
            a.vpmultishiftqb(xmm0, xmm1, xmm2).unwrap();
            a.vpmultishiftqb(xmm3.k1(), xmm1, xmm2).unwrap(); // merge
            a.vpmultishiftqb(xmm4.k1().z(), xmm1, xmm2).unwrap(); // zeroing
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = CTRL;
            c.xmm[2] = DATA;
            for r in [0, 3, 4] {
                c.xmm[r] = D;
            }
        },
        &[],
    );
}

/// FMA3 `vf[n]m{add,sub}{132,213,231}{ss,sd,ps,pd}`: fused multiply-add across
/// all operand orders, sign variants, scalar/packed types, and a memory operand. JIT ==
/// interp (the native oracle validates the fused rounding against real hardware).
#[test]
fn fma_all_variants_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vfmadd132sd/vfmadd132ss/vfmadd213pd/vfmadd213ps/vfmadd213sd/vfmadd231pd/vfmadd231sd/vfmsub132sd/vfnmadd213sd/vfnmsub231sd",
            helpers: &[("fma_helper", 9), ("fma_mem_helper", 1)],
            oracle: "native.rs::native_fma_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // scalar double: three orders
            a.vfmadd132sd(xmm3, xmm1, xmm2).unwrap();
            a.vfmadd213sd(xmm4, xmm1, xmm2).unwrap();
            a.vfmadd231sd(xmm5, xmm1, xmm2).unwrap();
            // sign variants (scalar double)
            a.vfmsub132sd(xmm6, xmm1, xmm2).unwrap();
            a.vfnmadd213sd(xmm7, xmm1, xmm2).unwrap();
            a.vfnmsub231sd(xmm8, xmm1, xmm2).unwrap();
            // packed pd + packed ps + scalar ss
            a.vfmadd213pd(xmm9, xmm1, xmm2).unwrap();
            a.vfmadd213ps(xmm10, xmm1, xmm2).unwrap();
            a.vfmadd132ss(xmm11, xmm1, xmm2).unwrap();
            // memory operand (231, y from mem)
            a.movupd(xmmword_ptr(SCRATCH), xmm2).unwrap();
            a.vfmadd231pd(xmm12, xmm1, xmmword_ptr(SCRATCH)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            // seed all involved regs with finite doubles/singles
            c.xmm[1] = (1.5f64).to_bits() as u128 | (((2.5f64).to_bits() as u128) << 64);
            c.xmm[2] = (-0.75f64).to_bits() as u128 | (((3.25f64).to_bits() as u128) << 64);
            for r in 3..=12 {
                c.xmm[r] = (0.5f64).to_bits() as u128 | (((-1.5f64).to_bits() as u128) << 64);
            }
        },
        &[],
    );
}

/// FMA alternating-sign `vfmaddsub`/`vfmsubadd{132,213,231}{ps,pd}`, xmm AND ymm,
/// register + memory source. fmaddsub subtracts z on even lanes / adds on odd; fmsubadd is
/// the opposite. JIT must match interp bit-for-bit (the native oracle validates the fused
/// rounding + per-lane sign against real hardware). ymm_hi is dirtied to catch stale upper.
#[test]
fn fma_addsub_subadd_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vfmaddsub132pd/vfmaddsub213pd/vfmaddsub213ps/vfmaddsub231pd/vfmaddsub231ps/vfmsubadd132pd/vfmsubadd213ps/vfmsubadd231pd/vfmsubadd231ps",
            helpers: &[("fma_helper", 7), ("fma_mem_helper", 2)],
            oracle: "native.rs::native_fma_addsub_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // packed pd, all three orders (xmm)
            a.vfmaddsub132pd(xmm3, xmm1, xmm2).unwrap();
            a.vfmaddsub213pd(xmm4, xmm1, xmm2).unwrap();
            a.vfmsubadd231pd(xmm5, xmm1, xmm2).unwrap();
            // packed ps (xmm) both families
            a.vfmaddsub213ps(xmm6, xmm1, xmm2).unwrap();
            a.vfmsubadd213ps(xmm7, xmm1, xmm2).unwrap();
            // ymm forms (per-128-lane sign) both families
            a.vfmaddsub231ps(ymm8, ymm1, ymm2).unwrap();
            a.vfmsubadd132pd(ymm9, ymm1, ymm2).unwrap();
            // memory operand (231, y from mem) — xmm + ymm
            a.movupd(xmmword_ptr(SCRATCH), xmm2).unwrap();
            a.vfmaddsub231pd(xmm10, xmm1, xmmword_ptr(SCRATCH)).unwrap();
            a.vmovupd(ymmword_ptr(SCRATCH), ymm2).unwrap();
            a.vfmsubadd231ps(ymm11, ymm1, ymmword_ptr(SCRATCH)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            // seed all involved regs (incl. ymm_hi) with finite + NaN doubles/singles;
            // both tiers share the softfloat FMA path, so NaN sign is consistent here.
            c.xmm[1] = (1.5f64).to_bits() as u128 | (((2.5f64).to_bits() as u128) << 64);
            c.xmm[2] = 0x7FF8_0000_0000_0001u128 | (((3.25f64).to_bits() as u128) << 64); // NaN lane
            c.ymm_hi[1] = (0.125f64).to_bits() as u128 | (((-6.0f64).to_bits() as u128) << 64);
            c.ymm_hi[2] = (7.5f64).to_bits() as u128 | (((-0.25f64).to_bits() as u128) << 64);
            for r in 3..=11 {
                c.xmm[r] = (0.5f64).to_bits() as u128 | (((-1.5f64).to_bits() as u128) << 64);
                c.ymm_hi[r] = (2.0f64).to_bits() as u128 | (((-3.5f64).to_bits() as u128) << 64);
            }
        },
        &[],
    );
}

/// VEX.256 float horizontal to ymm — `vh{add,sub}p{s,d}` / `vaddsubp{s,d}` in the
/// `ymm,ymm,ymm/m256` form (the xmm forms already existed). The horizontal op runs per
/// 128-bit lane; register + m256 source. JIT must match interp bit-for-bit. ymm_hi seeded.
#[test]
fn hadd_addsub_ymm_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vaddsubpd/vaddsubps/vhaddpd/vhaddps/vhsubpd/vhsubps",
            helpers: &[("vhfloat_helper", 6), ("vhfloat_mem_helper", 3)],
            oracle: "native.rs::native_hadd_addsub_ymm_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovupd(ymmword_ptr(rax), ymm1).unwrap(); // src2 in memory (256-bit)
                                                        // register form (all six ops), pd + ps
            a.vhaddpd(ymm4, ymm0, ymm1).unwrap();
            a.vhsubpd(ymm5, ymm0, ymm1).unwrap();
            a.vaddsubpd(ymm6, ymm0, ymm1).unwrap();
            a.vhaddps(ymm7, ymm2, ymm3).unwrap();
            a.vhsubps(ymm8, ymm2, ymm3).unwrap();
            a.vaddsubps(ymm9, ymm2, ymm3).unwrap();
            // memory (m256) form, pd + ps
            a.vhaddpd(ymm10, ymm0, ymmword_ptr(rax)).unwrap();
            a.vaddsubpd(ymm11, ymm0, ymmword_ptr(rax)).unwrap();
            a.vmovupd(ymmword_ptr(rax), ymm3).unwrap();
            a.vhsubps(ymm12, ymm2, ymmword_ptr(rax)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            // low + high 128-bit lanes carry distinct finite values per register
            c.xmm[0] = 0x4004_0000_0000_0000_3FF8_0000_0000_0000; // [1.5, 2.5]
            c.ymm_hi[0] = 0x4014_0000_0000_0000_C000_0000_0000_0000; // [-2.0, 5.0]
            c.xmm[1] = 0x4034_0000_0000_0000_4024_0000_0000_0000; // [10.0, 20.0]
            c.ymm_hi[1] = 0xC039_0000_0000_0000_4049_0000_0000_0000; // [50.0, -25.0]
            c.xmm[2] = 0x4080_0000_4040_0000_4000_0000_3F80_0000; // [1,2,3,4]
            c.ymm_hi[2] = 0xC110_0000_40E0_0000_C0A0_0000_4120_0000; // [10,-5,7,-9]
            c.xmm[3] = 0x4220_0000_41F0_0000_41A0_0000_4120_0000; // [10,20,30,40]
            c.ymm_hi[3] = 0x42C8_0000_C296_0000_4248_0000_C21C_0000; // [-39,50,-75,100]
        },
        &[],
    );
}

/// EVEX lane broadcast `vbroadcast{i,f}{32x4,64x2,32x8,64x4}`, memory chunk,
/// unmasked + masked merge + zeroing. JIT must match interp bit-for-bit (native oracle
/// validates the replication + mask vs hardware).
#[test]
fn broadcast_lane_variants_match_interp() {
    const D: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vbroadcasti32x4/vbroadcasti64x2/vbroadcasti64x4",
            helpers: &[("broadcast_lane_mem_helper", 5)],
            oracle: "native.rs::native_broadcast_lane_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // Stage a 32-byte chunk at SCRATCH.
            a.mov(rax, 0x1122_3344_5566_7788u64).unwrap();
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rax, 0x99AA_BBCC_DDEE_FF00u64).unwrap();
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.mov(rax, 0x0011_2233_4455_6677u64).unwrap();
            a.mov(qword_ptr(SCRATCH + 16), rax).unwrap();
            a.mov(qword_ptr(SCRATCH + 24), rax).unwrap();
            a.mov(eax, 0b1010i32).unwrap();
            a.kmovw(k1, eax).unwrap();
            // 128-bit chunk → ymm/zmm.
            a.vbroadcasti64x2(ymm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vbroadcasti32x4(zmm2, xmmword_ptr(SCRATCH)).unwrap();
            // 256-bit chunk → zmm.
            a.vbroadcasti64x4(zmm3, ymmword_ptr(SCRATCH)).unwrap();
            // Masked merge + zeroing (dst pre-seeded).
            a.vbroadcasti32x4(zmm4.k1(), xmmword_ptr(SCRATCH)).unwrap();
            a.vbroadcasti64x2(zmm5.k1().z(), xmmword_ptr(SCRATCH))
                .unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for r in [0, 2, 3, 4, 5] {
                c.xmm[r] = D;
                c.ymm_hi[r] = D;
            }
        },
        &[],
    );
}

/// Masked EVEX packed FMA `vfmadd/vfmsub/vfnmadd{132,213,231}{ps,pd}` with a write-mask
/// (merge + zeroing) at 128/256-bit + a masked memory operand. JIT must
/// match interp bit-for-bit (native oracle validates the fused rounding vs hardware).
#[test]
fn fma_masked_variants_match_interp() {
    const A: u128 = 0x4000_0000_0000_0000_3FF8_0000_0000_0000; // [1.5, 2.0]
    const B: u128 = 0xBFE0_0000_0000_0000_400A_0000_0000_0000; // [3.25, -0.5]
    const D: u128 = 0x3FE0_0000_0000_0000_C002_0000_0000_0000; // merge base
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vfmadd132pd/vfmadd213pd/vfmadd231pd/vfmsub231ps/vfnmadd213ps",
            helpers: &[("fma_helper", 4), ("fma_mem_helper", 1)],
            oracle: "native.rs::native_fma_masked_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b10i32).unwrap();
            a.kmovw(k1, eax).unwrap(); // lane 0 masked-off, lane 1 active
            a.vfmadd132pd(xmm0.k1(), xmm1, xmm2).unwrap(); // 128 merge
            a.vfmadd213pd(xmm3.k1().z(), xmm1, xmm2).unwrap(); // 128 zeroing
            a.vfmsub231ps(ymm4.k1(), ymm1, ymm2).unwrap(); // 256 ps merge
            a.vfnmadd213ps(ymm5.k1().z(), ymm1, ymm2).unwrap(); // 256 ps zeroing
                                                                // masked memory operand (231, y from mem).
            a.movupd(xmmword_ptr(SCRATCH), xmm2).unwrap();
            a.vfmadd231pd(xmm6.k1(), xmm1, xmmword_ptr(SCRATCH))
                .unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.xmm[2] = B;
            c.ymm_hi[1] = B;
            c.ymm_hi[2] = A;
            for r in [0, 3, 4, 5, 6] {
                c.xmm[r] = D;
                c.ymm_hi[r] = D;
            }
        },
        &[],
    );
}

/// Dword packed min/max `vpmin/max{u,s}d` (VEX.128 + EVEX-512): perl/python3
/// hit vpminud. Register src across widths. JIT == interp.
#[test]
fn avx512_dword_minmax_match_interp() {
    const A: u128 = 0x8000_0000_7FFF_FFFF_0000_0002_FFFF_FFFE;
    const B: u128 = 0x0000_0001_8000_0000_0000_0003_0000_0005;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpminud(xmm0, xmm1, xmm2).unwrap(); // VEX.128 unsigned min
            a.vpmaxud(xmm3, xmm1, xmm2).unwrap();
            a.vpminsd(xmm4, xmm1, xmm2).unwrap(); // signed
            a.vpmaxsd(xmm5, xmm1, xmm2).unwrap();
            a.vpminud(zmm6, zmm1, zmm2).unwrap(); // EVEX-512
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.xmm[2] = B;
            c.ymm_hi[1] = B;
            c.ymm_hi[2] = A;
            c.zmm_hi[1] = [A, B];
            c.zmm_hi[2] = [B, A];
        },
        &[],
    );
}

/// Cross-lane permutes: index-mode `vpermi2d`, single-source vector-index
/// `vpermq`/`vpermd` (EVEX-512), and memory-source `vpermt2d`. JIT == interp.
#[test]
fn avx512_permute_family_match_interp() {
    const L0: u128 = 0x0000_0003_0000_0002_0000_0001_0000_0000;
    const L1: u128 = 0x0000_0007_0000_0006_0000_0005_0000_0004;
    const L2: u128 = 0x0000_000B_0000_000A_0000_0009_0000_0008;
    const L3: u128 = 0x0000_000F_0000_000E_0000_000D_0000_000C;
    // qword index (low 3 bits used): reverse-ish selection.
    const QI: u128 = 0x0000_0000_0000_0007_0000_0000_0000_0001;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpermd/vpermi2d/vpermq/vpermt2d",
            helpers: &[("vperm1_helper", 2), ("vpermt2_helper", 1), ("vpermt2_mem_helper", 1)],
            oracle: "native.rs::native_permute_family_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.vpermq(zmm4, zmm3, zmm0).unwrap(); // single-source qword permute (idx=zmm3)
            a.vpermd(zmm5, zmm3, zmm0).unwrap(); // single-source dword permute
            a.vpermi2d(zmm6, zmm1, zmm2).unwrap(); // index-mode (idx = old zmm6)
            a.vpermt2d(zmm7, zmm1, zmmword_ptr(SCRATCH)).unwrap(); // mem-source table1
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = L0;
            c.ymm_hi[0] = L1;
            c.zmm_hi[0] = [L2, L3];
            // index registers
            c.xmm[3] = QI;
            c.ymm_hi[3] = QI;
            c.zmm_hi[3] = [QI, QI];
            for r in [1, 2, 6, 7] {
                c.xmm[r] = L3;
                c.ymm_hi[r] = L2;
                c.zmm_hi[r] = [L1, L0];
            }
        },
        &[],
    );
}

/// VEX-128 grab-bag the python3 SIMD paths hit: 3-operand `vinserti128` from
/// memory, `vpblendw`, `vpackusdw`/`vpacksswb` saturating packs, and scalar `vsqrtsd`.
/// The mem operand is staged in SCRATCH. JIT == interp.
#[test]
fn avx_vinsert_blend_pack_sqrt_match_interp() {
    const A: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
    const B: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpacksswb/vpackusdw",
            helpers: &[("vpack_helper", 2)],
            oracle: "native.rs::native_vinsert_blend_pack_sqrt_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqu(xmmword_ptr(SCRATCH), xmm2).unwrap(); // stage a 128-bit lane
            a.vinserti128(ymm0, ymm1, xmmword_ptr(SCRATCH), 1).unwrap();
            a.vpblendw(xmm3, xmm1, xmm2, 0x5A).unwrap();
            a.vpackusdw(xmm4, xmm1, xmm2).unwrap(); // dword → word unsigned-sat
            a.vpacksswb(xmm5, xmm1, xmm2).unwrap(); // word → byte signed-sat
            a.vsqrtsd(xmm6, xmm1, xmm2).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.xmm[2] = B;
            c.ymm_hi[1] = B;
            // a valid positive double in xmm2's low qword for the sqrt
            c.xmm[2] = (2.25f64).to_bits() as u128;
            for r in [0, 3, 4, 5, 6] {
                c.ymm_hi[r] = u128::MAX; // prove VEX upper-zeroing
            }
        },
        &[],
    );
}

/// `vpblendw` VEX.128 with an m128 src2 (the reported form
/// `vpblendw imm8, m128, xmm, xmm`). The lifter loads the memory operand into dst and
/// blends with `b = dst`; the blend reads both sources before writing dst, so the
/// aliasing is sound. JIT == interp over several masks including the reported 0x3f.
#[test]
fn vpblendw_mem_match_interp() {
    const A: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
    const B: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqu(xmmword_ptr(SCRATCH), xmm2).unwrap(); // stage src2 (m128)
            a.vpblendw(xmm3, xmm1, xmmword_ptr(SCRATCH), 0x3f).unwrap();
            a.vpblendw(xmm4, xmm1, xmmword_ptr(SCRATCH), 0x00).unwrap();
            a.vpblendw(xmm5, xmm1, xmmword_ptr(SCRATCH), 0xff).unwrap();
            a.vpblendw(xmm6, xmm1, xmmword_ptr(SCRATCH), 0x5a).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.xmm[2] = B;
            for r in [3, 4, 5, 6] {
                c.ymm_hi[r] = u128::MAX; // prove VEX.128 upper-zeroing
            }
        },
        &[],
    );
}

/// `vpshufd` on ymm/zmm (python3): per-128-bit-lane dword shuffle, unmasked +
/// masked. JIT == interp.
#[test]
fn avx512_vpshufd_wide_match_interp() {
    const L0: u128 = 0x000102030405060708090A0B0C0D0E0F;
    const L1: u128 = 0x101112131415161718191A1B1C1D1E1F;
    const L2: u128 = 0x202122232425262728292A2B2C2D2E2F;
    const L3: u128 = 0x303132333435363738393A3B3C3D3E3F;
    const D: u128 = 0xA0A1A2A3A4A5A6A7A8A9AAABACADAEAF;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpshufd",
            helpers: &[("vmaskmov_helper", 1), ("vshuffle32_wide_helper", 3)],
            oracle: "GAP: no independent oracle for EVEX wide VPSHUFD; this test checks helper marshalling only",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010_0101i32).unwrap();
            a.kmovw(k1, eax).unwrap();
            a.vpshufd(ymm4, ymm0, 0x1B).unwrap(); // reverse dwords per lane
            a.vpshufd(zmm5, zmm0, 0x4E).unwrap(); // swap dword pairs
            a.vpshufd(zmm6.k1().z(), zmm0, 0x1B).unwrap(); // zero-masked
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = L0;
            c.ymm_hi[0] = L1;
            c.zmm_hi[0] = [L2, L3];
            c.xmm[6] = D;
            c.ymm_hi[6] = D;
            c.zmm_hi[6] = [D, D];
        },
        &[],
    );
}

/// EVEX-512 widening move `vpmovsxdq zmm←ymm` + `vpmovzxbw ymm←xmm`, and the narrowing
/// store `vpmovqd [mem]←xmm`. The store result is reloaded into a register so
/// it is observable in the snapshot. JIT == interp.
#[test]
fn avx512_pmov_wide_and_narrow_mem_match_interp() {
    const L0: u128 = 0x8000_0001_7FFF_FFFF_0000_0002_FFFF_FFFE; // dwords incl. sign bits
    const L1: u128 = 0x0000_0003_FFFF_FFFD_1234_5678_9ABC_DEF0;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpmovqd/vpmovsxdq/vpmovzxbw",
            helpers: &[("vpmov_extend_wide_helper", 2), ("vpmov_narrow_mem_helper", 1)],
            oracle: "native.rs::native_pmov_wide_narrow_mem_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.vpmovsxdq(zmm4, ymm0).unwrap(); // 8 signed dwords → 8 qwords (zmm)
            a.vpmovzxbw(ymm5, xmm0).unwrap(); // 16 bytes → 16 zero-extended words (ymm)
            a.vpmovqd(xmmword_ptr(SCRATCH), xmm0).unwrap(); // 2 qwords → 2 dwords, to memory
            a.movq(xmm6, qword_ptr(SCRATCH)).unwrap(); // reload the 8-byte store result
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = L0;
            c.ymm_hi[0] = L1;
        },
        &[],
    );
}

/// AVX-512DQ `vpmullq` (64-bit packed multiply-low) + packed absolute value
/// `vpabs{b,d,q}`: openssl/curl hit vpmullq, vim hits vpabsb. JIT == interp.
#[test]
fn avx512_vpmullq_vpabs_match_interp() {
    const A: u128 = 0x8000_0000_0000_0003_FFFF_FFFF_FFFF_FFFE;
    const B: u128 = 0x0000_0000_0000_0007_0000_0000_0000_0005;
    const N: u128 = 0x80FF_7F01_8000_0000_FE02_04F8_1234_ABCD; // mixed signs for abs
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpabsb/vpabsd/vpabsq",
            helpers: &[("vpabs_helper", 3)],
            oracle: "native.rs::native_vpmullq_vpabs_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.vpmullq(zmm3, zmm1, zmm2).unwrap(); // 64-bit multiply-low, full zmm
            a.vpabsb(zmm4, zmm0).unwrap(); // |byte| per lane
            a.vpabsd(ymm5, ymm0).unwrap(); // |dword| per lane, ymm
            a.vpabsq(xmm6, xmm0).unwrap(); // |qword| per lane
            a.hlt().unwrap();
        },
        |c| {
            for r in [1, 2] {
                c.xmm[r] = if r == 1 { A } else { B };
                c.ymm_hi[r] = if r == 1 { B } else { A };
                c.zmm_hi[r] = if r == 1 { [A, B] } else { [B, A] };
            }
            c.xmm[0] = N;
            c.ymm_hi[0] = N;
            c.zmm_hi[0] = [N, N];
        },
        &[],
    );
}

/// EVEX-512 `vpshufb zmm` per-128-bit-lane byte shuffle (cal), unmasked +
/// merge/zero write-masking. Each result byte comes from its lane's control (MSB set →
/// zero). JIT == interp across all four 128-bit lanes.
#[test]
fn avx512_vpshufb_wide_match_interp() {
    const L0: u128 = 0x000102030405060708090A0B0C0D0E0F;
    const L1: u128 = 0x101112131415161718191A1B1C1D1E1F;
    const L2: u128 = 0x202122232425262728292A2B2C2D2E2F;
    const L3: u128 = 0x303132333435363738393A3B3C3D3E3F;
    // Control: mix of in-lane indices and MSB-set (→ zero) selectors.
    const C0: u128 = 0x8000010280030405_0680070880090A0B;
    const D: u128 = 0xA0A1A2A3A4A5A6A7A8A9AAABACADAEAF;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpshufb",
            helpers: &[("vpshufb_wide_helper", 3)],
            oracle: "native.rs::native_vpshufb_wide_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64).unwrap();
            a.kmovq(k1, rax).unwrap();
            a.vpshufb(zmm4, zmm0, zmm1).unwrap(); // unmasked, full zmm
            a.vpshufb(zmm5.k1(), zmm0, zmm1).unwrap(); // merge-masked
            a.vpshufb(zmm6.k1().z(), zmm0, zmm1).unwrap(); // zero-masked
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = L0;
            c.ymm_hi[0] = L1;
            c.zmm_hi[0] = [L2, L3];
            // control replicated across all lanes so every 128-bit lane shuffles
            c.xmm[1] = C0;
            c.ymm_hi[1] = C0;
            c.zmm_hi[1] = [C0, C0];
            for r in [5, 6] {
                c.xmm[r] = D;
                c.ymm_hi[r] = D;
                c.zmm_hi[r] = [D, D];
            }
        },
        &[],
    );
}

/// Opmask shift `kshift{l,r}{b,w,d,q}` (vim): shift by imm8 within the width,
/// including a shift ≥ width that clears the mask. Materialized into GPRs. JIT == interp.
#[test]
fn avx512_kshift_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0xF0F0u32 as i32).unwrap();
            a.kmovd(k1, eax).unwrap();
            a.kshiftld(k2, k1, 3).unwrap(); // << 3 within 32 bits
            a.kshiftrd(k3, k1, 5).unwrap(); // >> 5
            a.kshiftlw(k4, k1, 20).unwrap(); // ≥ 16 → cleared
            a.kshiftrq(k5, k1, 1).unwrap();
            a.kmovd(r8d, k2).unwrap();
            a.kmovd(r9d, k3).unwrap();
            a.kmovd(r10d, k4).unwrap();
            a.hlt().unwrap();
        },
        |_c| {},
        &[],
    );
}

/// Opmask bitwise logic family `k{or,and,andn,xor,xnor}{b,d}` + `knot`: glibc's
/// AVX-512 string routines combine per-chunk compare masks with these. Each result is left
/// in an opmask (compared directly via the kmask snapshot) and a couple materialized into
/// GPRs. JIT == interp.
#[test]
fn avx512_opmask_logic_family_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0xF0F0u32 as i32).unwrap();
            a.kmovd(k1, eax).unwrap();
            a.mov(eax, 0x3C5Au32 as i32).unwrap();
            a.kmovd(k2, eax).unwrap();
            a.kord(k3, k1, k2).unwrap(); // 32-bit OR
            a.korb(k4, k1, k2).unwrap(); // 8-bit OR (high bits cleared)
            a.kandd(k5, k1, k2).unwrap();
            a.kandnd(k6, k1, k2).unwrap(); // ~k1 & k2
            a.kxord(k7, k1, k2).unwrap();
            a.kxnord(k1, k1, k2).unwrap(); // overwrites k1 last
            a.knotd(k2, k2).unwrap();
            a.kmovd(r8d, k3).unwrap();
            a.kmovd(r9d, k6).unwrap();
            a.hlt().unwrap();
        },
        |_c| {},
        &[],
    );
}

/// EVEX narrowing (truncating) move `vpmov{dw,qd,wb}`, unmasked + merge/zero
/// write-masking. Truncates each source lane to its low bytes, packs into the low lanes,
/// zeroes above; masked-off result lanes keep the old dst (merge) or clear (zeroing).
#[test]
fn avx512_narrowing_move_match_interp() {
    const L0: u128 = 0xF0F0_FFFF_0001_8000_DEAD_BEEF_1234_5678;
    const L1: u128 = 0x0000_0000_FFFF_FFFF_8080_8080_0101_0101;
    const L2: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const L3: u128 = 0x0102_0408_1020_4080_FEFE_FEFE_AAAA_5555;
    const D: u128 = 0x0A0B_0C0D_0E0F_1011_1213_1415_1617_1819;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpmovdw/vpmovqd/vpmovwb",
            helpers: &[("vpmov_narrow_helper", 5)],
            oracle: "native.rs::native_vex128_narrow_vrndscale_matches_interp (VPMOVQD only; VPMOVWB/DW oracle gap)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010_0110i32).unwrap();
            a.kmovw(k1, eax).unwrap();
            a.vpmovdw(ymm4, zmm0).unwrap(); // 16 dwords → 16 words (256-bit result)
            a.vpmovqd(ymm5, zmm0).unwrap(); // 8 qwords → 8 dwords (256-bit result)
            a.vpmovwb(xmm6, ymm0).unwrap(); // 16 words → 16 bytes (128-bit result)
            a.vpmovdw(ymm7.k1(), zmm0).unwrap(); // merge-masked
            a.vpmovqd(ymm8.k1().z(), zmm0).unwrap(); // zero-masked
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = L0;
            c.ymm_hi[0] = L1;
            c.zmm_hi[0] = [L2, L3];
            for r in [7, 8] {
                c.xmm[r] = D;
                c.ymm_hi[r] = D;
            }
        },
        &[],
    );
}

/// EVEX masked packed arithmetic `vpaddd`/`vpsubd`/`vpminud` under a write-mask:
/// compute per-lane then merge/zero-mask. Covers partial, all-ones and
/// all-zero masks across 128/256/512-bit widths. JIT == interp.
#[test]
fn avx512_masked_packed_arith_match_interp() {
    const A: u128 = 0xAAAA_AAAA_BBBB_BBBB_CCCC_CCCC_DDDD_DDDD;
    const B: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const D: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpaddd/vpaddq/vpsubd",
            helpers: &[("vmaskmov_helper", 1)],
            oracle: "native.rs::native_masked_packed_arith_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(eax, 0b1010i32).unwrap();
            a.kmovw(k1, eax).unwrap();
            a.mov(eax, 0xFFFFi32).unwrap();
            a.kmovw(k2, eax).unwrap();
            a.xor(eax, eax).unwrap();
            a.kmovw(k3, eax).unwrap();
            a.vpaddd(xmm0.k1(), xmm1, xmm2).unwrap(); // merge, dword granularity
            a.vpsubd(xmm3.k1().z(), xmm1, xmm2).unwrap(); // zero
            a.vpaddq(xmm4.k2(), xmm1, xmm2).unwrap(); // all-ones merge = full write, qword
            a.vpaddd(xmm5.k3(), xmm1, xmm2).unwrap(); // all-zero merge = dst unchanged
            a.vpaddd(zmm6.k1().z(), zmm1, zmm2).unwrap(); // 512-bit zero-masked
            a.hlt().unwrap();
        },
        |c| {
            for r in [1, 2] {
                c.xmm[r] = if r == 1 { A } else { B };
                c.ymm_hi[r] = if r == 1 { B } else { A };
                c.zmm_hi[r] = if r == 1 { [A, B] } else { [B, A] };
            }
            for r in [0, 3, 4, 5, 6] {
                c.xmm[r] = D;
            }
            c.zmm_hi[6] = [D, D];
            c.ymm_hi[6] = D;
        },
        &[],
    );
}

/// EVEX scalar `vrndscale{sd,ss}` with scale factor M=0: a 3-operand
/// `round{sd,ss}` — the low element is rounded under imm8[1:0], the upper bits come from
/// op1, bits 255:128 clear. imm8=0x01 (round down) and 0x02 (round up). JIT == interp.
#[test]
fn avx512_vrndscale_scalar_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vrndscalesd(xmm0, xmm1, xmm2, 0x01).unwrap(); // floor(double)
            a.vrndscalesd(xmm3, xmm1, xmm2, 0x02).unwrap(); // ceil(double)
            a.vrndscaless(xmm4, xmm1, xmm2, 0x03).unwrap(); // trunc(single)
            a.hlt().unwrap();
        },
        |c| {
            // low double = 13.7 in xmm2; low single = -2.9 in xmm1's low 32.
            c.xmm[2] = (13.7f64).to_bits() as u128;
            c.xmm[1] = (-2.9f32).to_bits() as u128;
        },
        &[],
    );
}

/// VEX.128 helpers the coreutils corpus hits: `vpunpcklqdq` interleave,
/// `vpsrldq` whole-lane byte shift, and 3-operand `vcvtsd2ss` — each clears bits 255:128.
/// The ymm-high dirtying proves the upper-zeroing. JIT == interp.
#[test]
fn vex_unpack_byteshift_cvt_match_interp() {
    const A: u128 = 0x1122_3344_5566_7788_99AA_BBCC_DDEE_FF00;
    const B: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpunpcklqdq(xmm0, xmm1, xmm2).unwrap();
            a.vpsrldq(xmm3, xmm1, 5).unwrap();
            a.vpslldq(xmm4, xmm2, 3).unwrap();
            a.vcvtsd2ss(xmm5, xmm1, xmm2).unwrap();
            a.vcvtss2sd(xmm6, xmm2, xmm1).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = A;
            c.xmm[2] = B;
            // Dirty the ymm-high of every dst so the VEX upper-zeroing is observable.
            for r in [0, 3, 4, 5, 6] {
                c.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// 3-operand VEX scalar/packed float ops where op2 aliases the destination —
/// `vaddsd xmm0, xmm1, xmm0` and friends. The lift must not pre-copy op1 into dst (that
/// clobbers op2 before it is read). Covers commutative (add/mul/min/max) and
/// non-commutative (sub/div) ops in both register and memory-source forms. This is the
/// shape CPython 3.14's `_PyLong_Frexp` emits, behind the `float(2**30)==0.0` bug.
#[test]
fn vex_float_bin_dst_aliases_src2_match_interp() {
    const P: u128 = 0x4008_0000_0000_0000; // 3.0
    const Q: u128 = 0x4014_0000_0000_0000; // 5.0
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // Register op2 == dst (the aliasing case that regressed).
            a.vaddsd(xmm0, xmm1, xmm0).unwrap(); // xmm0 = xmm1 + xmm0
            a.vsubsd(xmm2, xmm1, xmm2).unwrap(); // xmm2 = xmm1 - xmm2 (order matters)
            a.vmulsd(xmm3, xmm1, xmm3).unwrap();
            a.vdivss(xmm4, xmm1, xmm4).unwrap();
            a.vminsd(xmm5, xmm1, xmm5).unwrap();
            a.vmaxsd(xmm6, xmm1, xmm6).unwrap();
            a.vsubps(xmm7, xmm1, xmm7).unwrap(); // packed, dst == src2
                                                 // Memory op2 (can't alias a register) — the branch that keeps the pre-copy.
            a.vmovsd(qword_ptr(SCRATCH), xmm0).unwrap(); // stage a double in memory
            a.vaddsd(xmm8, xmm1, qword_ptr(SCRATCH)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = P;
            for r in [0, 2, 3, 4, 5, 6, 7, 8] {
                c.xmm[r] = Q;
                c.ymm_hi[r] = u128::MAX; // VEX upper-zeroing observable
            }
        },
        &[],
    );
}

/// The rest of the VEX 3-operand `op2==dst` aliasing family (siblings of the `vaddsd`
/// case above) — in-place ops that previously pre-copied op1 into dst and so clobbered a
/// register op2 aliasing dst: `vpshufb`, `vpalignr`, `vroundsd`, `vsqrtsd`, `vmovsd`.
/// Each now carries an explicit source in its IR op. Register op2 == dst below; native
/// cross-check (`native_vex_alias_family_*`) validates the semantics against the CPU.
#[test]
fn vex_alias_family_dst_aliases_src2_match_interp() {
    const DATA: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
    const CTRL: u128 = 0x8080_8080_0001_0203_0405_0607_0809_0a0b; // shuffle control
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpshufb(xmm0, xmm1, xmm0).unwrap(); // shuffle op1 by control==dst
            a.vpalignr(xmm2, xmm1, xmm2, 5).unwrap(); // concat op1:op2, op2==dst
            a.vrndscalesd(xmm3, xmm1, xmm3, 1).unwrap(); // EVEX round op2==dst, merge op1
            a.vsqrtsd(xmm4, xmm1, xmm4).unwrap(); // sqrt op2==dst, merge op1
            a.db(&[0xc5, 0xf3, 0x10, 0xed]).unwrap(); // vmovsd xmm5,xmm1,xmm5 (no 3-op asm)
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = DATA;
            c.xmm[0] = CTRL;
            for r in [2, 3, 4, 5] {
                c.xmm[r] = 0x4014_0000_0000_0000; // 5.0 in low lane (for round/sqrt/mov)
            }
            for r in [0, 2, 3, 4, 5] {
                c.ymm_hi[r] = u128::MAX; // VEX upper-zeroing observable
            }
        },
        &[],
    );
}

/// Memory-source `pcmpistri`: `pcmpistri xmm, [mem], imm` — the loaded 128-bit
/// operand is compared against xmm0, ECX gets the index and the flags are set. Staged
/// through SCRATCH (store xmm2, then compare against it); the register form is included as
/// a cross-check. imm=0x0C = equal-each, byte, least-significant index.
#[test]
fn pcmpistri_mem_src_match_interp() {
    // "hello\0..." in xmm0; a needle set in xmm2.
    const HAY: u128 = 0x0000_0000_0000_0000_0000_006F_6C6C_6568; // "hello"
    const NEEDLE: u128 = 0x0000_0000_0000_0000_0000_0000_0000_6C6C; // "ll"
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "pcmpistri",
            helpers: &[("pcmpstr_helper", 1), ("pcmpstr_mem_helper", 1)],
            oracle:
                "native.rs::native_pcmpistri_mem_src_matches_interp (x86-64 Linux, CPUID-gated)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqu(xmmword_ptr(SCRATCH), xmm2).unwrap(); // stage src2 in memory
            a.pcmpistri(xmm0, xmmword_ptr(SCRATCH), 0x0C).unwrap(); // mem form → ECX
            a.mov(dword_ptr(SCRATCH + 32), ecx).unwrap();
            a.pcmpistri(xmm0, xmm2, 0x0C).unwrap(); // register form (cross-check)
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = HAY;
            c.xmm[2] = NEEDLE;
        },
        &[],
    );
}

/// AVX-512 512-bit logic observable via the ZMM snapshot: `vpxorq`/
/// `vpternlogq` on full ZMM registers (upper 256 bits seeded through `zmm_hi`/`ymm_hi`)
/// — JIT == interp across all four 128-bit lanes, including bits 511:256.
#[test]
fn avx512_zmm_logic_observable_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpxorq(zmm0, zmm1, zmm2).unwrap(); // 512-bit xor
            a.vpternlogq(zmm3, zmm1, zmm2, 0x96).unwrap(); // zmm3 = zmm3 ^ zmm1 ^ zmm2
            a.hlt().unwrap();
        },
        |c| {
            // Seed all four 128-bit lanes of zmm1/zmm2/zmm3 (xmm + ymm_hi + zmm_hi).
            for (r, base) in [(1usize, 0x11u128), (2, 0x22), (3, 0x33)] {
                c.xmm[r] = base * 0x0101_0101_0101_0101_0101_0101_0101_0101;
                c.ymm_hi[r] = (base + 1) * 0x0101_0101_0101_0101_0101_0101_0101_0101;
                c.zmm_hi[r][0] = (base + 2) * 0x0101_0101_0101_0101_0101_0101_0101_0101;
                c.zmm_hi[r][1] = (base + 3) * 0x0101_0101_0101_0101_0101_0101_0101_0101;
            }
        },
        &[],
    );
}

/// SSE4.2 `pcmpistri`/`pcmpestri`: the string-aggregation index (ECX) and
/// flags across a few aggregation modes — JIT == interp (both route through the shared
/// pcmpstr helper; correctness vs hardware is covered by the native fuzz test). setcc
/// captures CF/ZF/SF/OF into GPRs so the flag path is compared too.
#[test]
fn sse42_pcmpstr_match_interp() {
    const S1: u128 = 0x00_00_6F_6C_6C_65_48_64_6C_72_6F_77_20_6F_6C_6C; // mixed bytes + nulls
    const S2: u128 = 0x00_00_00_00_00_00_00_00_6C_72_6F_77_20_6F_6C_6C;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "pcmpestri/pcmpistri",
            helpers: &[("pcmpstr_helper", 4)],
            oracle: "native.rs::native_pcmpstr_fuzz_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.pcmpistri(xmm0, xmm1, 0x0C).unwrap(); // equal-ordered, unsigned bytes (substring)
            a.setb(r8b).unwrap();
            a.sete(r9b).unwrap();
            a.pcmpistri(xmm0, xmm1, 0x18).unwrap(); // equal-each
            a.setb(r10b).unwrap();
            a.pcmpistri(xmm0, xmm1, 0x40).unwrap(); // equal-any, MSB index
            a.sets(r11b).unwrap();
            a.mov(eax, 6).unwrap();
            a.mov(edx, 8).unwrap();
            a.pcmpestri(xmm0, xmm1, 0x0C).unwrap(); // explicit lengths
            a.seto(r12b).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = S1;
            c.xmm[1] = S2;
        },
        &[],
    );
}

/// SSE4.2 `pcmpistrm`/`pcmpestrm`: the string-aggregation result written as a
/// MASK to XMM0 (byte-mask via imm[6]=1, bit-mask via imm[6]=0), plus flags — JIT == interp
/// (both route through the shared pcmpstrm helper). The memory-source form is exercised too.
#[test]
fn sse42_pcmpstrm_match_interp() {
    const S1: u128 = 0x00_00_6F_6C_6C_65_48_64_6C_72_6F_77_20_6F_6C_6C; // mixed bytes + nulls
    const S2: u128 = 0x00_00_00_00_00_00_00_00_6C_72_6F_77_20_6F_6C_6C;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "pcmpestrm/pcmpistrm",
            helpers: &[("pcmpstrm_helper", 2), ("pcmpstrm_mem_helper", 1)],
            oracle: "native.rs::native_pcmpistrm_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            // Byte-mask form (imm[6]=1): each result bit → a full 0x00/0xFF byte in XMM0.
            a.pcmpistrm(xmm0, xmm1, 0x4C).unwrap(); // equal-ordered, byte mask
            a.movdqu(xmmword_ptr(SCRATCH), xmm0).unwrap(); // stash the mask before it's clobbered
            a.setb(r8b).unwrap();
            a.seto(r9b).unwrap();
            // Bit-mask form (imm[6]=0): result bits packed into the low bytes of XMM0.
            a.pcmpistrm(xmm0, xmm1, 0x18).unwrap(); // equal-each, bit mask
            a.setb(r10b).unwrap();
            // Memory-source + explicit-length pcmpestrm (bit mask).
            a.movdqu(xmmword_ptr(SCRATCH + 16), xmm1).unwrap();
            a.mov(eax, 6).unwrap();
            a.mov(edx, 8).unwrap();
            a.pcmpestrm(xmm0, xmmword_ptr(SCRATCH + 16), 0x0C).unwrap();
            a.sets(r11b).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = S1;
            c.xmm[1] = S2;
        },
        &[],
    );
}

/// SSE4.1 `insertps`: insert a src dword into a dst lane and zero lanes via
/// imm[3:0] — JIT == interp. Covers register (with a source-lane select + zeroing) and the
/// m32 memory form. imm=0x4E: src lane 1 → dst lane 0, zero dword 3 (imm[3:0]=0b1000 →
/// actually 0xE low nibble zeroes dwords 1,2,3). A pure-zeroing imm and a no-zero imm too.
#[test]
fn sse41_insertps_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    jit_eq_interp(
        |a| {
            a.insertps(xmm0, xmm1, 0x4E).unwrap(); // src lane1 → dst lane0, zero lanes 1-3
            a.insertps(xmm2, xmm3, 0xA0).unwrap(); // src lane2 → dst lane2, no zeroing
            a.insertps(xmm4, xmm5, 0x0F).unwrap(); // insert dst lane0, then zero ALL dwords
            a.movd(dword_ptr(SCRATCH), xmm6).unwrap(); // stage a dword in memory for the m32 form
            a.insertps(xmm7, dword_ptr(SCRATCH), 0x10).unwrap(); // m32 → dst lane1, no zero
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = f32x4(1.0, 2.0, 3.0, 4.0);
            c.xmm[1] = f32x4(10.0, 20.0, 30.0, 40.0);
            c.xmm[2] = f32x4(5.0, 6.0, 7.0, 8.0);
            c.xmm[3] = f32x4(50.0, 60.0, 70.0, 80.0);
            c.xmm[4] = f32x4(1.5, 2.5, 3.5, 4.5);
            c.xmm[5] = f32x4(9.0, 9.0, 9.0, 9.0);
            c.xmm[6] = f32x4(123.0, 0.0, 0.0, 0.0); // dword0 = 123.0 for the m32 load
            c.xmm[7] = f32x4(-1.0, -2.0, -3.0, -4.0);
        },
        &[],
    );
}

/// SSE4.1 `dpps`: single-precision dot product with a partial product mask and a
/// NaN lane (so NaN propagation + f32 rounding are exercised) — JIT == interp (both route
/// through the shared dpps helper). Register and m128 memory forms.
#[test]
fn sse41_dpps_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    jit_eq_interp(
        |a| {
            // imm=0x71: include products 0..3? high nibble 0x7 = lanes 0,1,2; low nibble 0x1
            // = broadcast sum to dword 0 only. Lane 3 (NaN) is excluded from the sum.
            a.dpps(xmm0, xmm1, 0x71).unwrap();
            // imm=0xF5: all 4 products (incl. the NaN lane) → NaN sum; broadcast to dwords 0,2.
            a.dpps(xmm2, xmm3, 0xF5).unwrap();
            // Memory form.
            a.movdqu(xmmword_ptr(SCRATCH), xmm5).unwrap();
            a.dpps(xmm4, xmmword_ptr(SCRATCH), 0x31).unwrap();
            // imm=0xFF: every product summed, broadcast to every lane.
            a.dpps(xmm6, xmm7, 0xFF).unwrap();
            // imm=0x88: input lane 3 only, output lane 3 only (high-lane insert, others 0).
            a.dpps(xmm8, xmm9, 0x88).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = f32x4(1.0, 2.0, 3.0, 4.0);
            c.xmm[1] = f32x4(0.5, 0.25, 2.0, 100.0);
            c.xmm[2] = f32x4(1.0, f32::NAN, 3.0, 4.0);
            c.xmm[3] = f32x4(1.0, 1.0, 1.0, 1.0);
            c.xmm[4] = f32x4(2.0, 3.0, 4.0, 5.0);
            c.xmm[5] = f32x4(1.5, 2.5, 3.5, 4.5);
            c.xmm[6] = f32x4(1.0, 2.0, 3.0, 4.0);
            c.xmm[7] = f32x4(10.0, 20.0, 30.0, 40.0);
            c.xmm[8] = f32x4(7.0, 8.0, 9.0, 10.0);
            c.xmm[9] = f32x4(0.5, 0.25, 0.125, 6.0);
        },
        &[],
    );
}

/// SSE4.1 variable blend + `round`: `blendvps/blendvpd/pblendvb` select
/// lanes by XMM0's per-lane sign bit; `round{ps,pd,ss,sd}` cover all four imm8 rounding
/// modes on values with .5 fractions (so each mode differs) — JIT == interp.
#[test]
fn sse41_blendv_round_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    let f64x2 = |a: f64, b: f64| (a.to_bits() as u128) | ((b.to_bits() as u128) << 64);
    jit_eq_interp(
        |a| {
            a.pblendvb(xmm1, xmm2).unwrap(); // byte blend by XMM0 byte MSBs
            a.blendvps(xmm3, xmm4).unwrap(); // dword blend
            a.blendvpd(xmm5, xmm6).unwrap(); // qword blend
            a.roundps(xmm7, xmm8, 0).unwrap(); // nearest-even
            a.roundps(xmm9, xmm8, 1).unwrap(); // floor
            a.roundpd(xmm10, xmm11, 2).unwrap(); // ceil
            a.roundss(xmm12, xmm13, 3).unwrap(); // truncate (scalar: keeps xmm12 lanes 1-3)
            a.roundsd(xmm14, xmm15, 1).unwrap(); // floor (scalar)
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = 0x80FF_0080_FF00_8000_00FF_8080_0000_00FF; // blend mask (mixed MSBs)
            c.xmm[1] = 0x1111_1111_1111_1111_1111_1111_1111_1111;
            c.xmm[2] = 0x2222_2222_2222_2222_2222_2222_2222_2222;
            c.xmm[3] = f32x4(1.0, 2.0, 3.0, 4.0);
            c.xmm[4] = f32x4(9.0, 9.0, 9.0, 9.0);
            c.xmm[5] = f64x2(1.0, 2.0);
            c.xmm[6] = f64x2(9.0, 9.0);
            c.xmm[8] = f32x4(2.5, -2.5, 3.5, -0.5);
            c.xmm[11] = f64x2(2.5, -2.5);
            c.xmm[12] = f32x4(7.7, 1.0, 2.0, 3.0); // scalar: lane0 rounded, rest kept
            c.xmm[13] = f32x4(2.9, 5.0, 5.0, 5.0);
            c.xmm[14] = f64x2(7.7, 8.8);
            c.xmm[15] = f64x2(-2.5, 5.0);
        },
        &[],
    );
}

/// SSE4.1 dword min/max: `pmin/pmax s/u d` reuse the existing packed
/// min/max ops at 32-bit lanes — signed and unsigned differ on the high-bit values.
#[test]
fn sse41_dword_minmax_match_interp() {
    const A: u128 = 0x8000_0000_0000_0001_FFFF_FFFF_7FFF_FFFF;
    const B: u128 = 0x0000_0001_8000_0000_0000_0002_7FFF_FFFE;
    jit_eq_interp(
        |a| {
            a.pminsd(xmm0, xmm1).unwrap();
            a.pmaxsd(xmm2, xmm3).unwrap();
            a.pminud(xmm4, xmm5).unwrap();
            a.pmaxud(xmm6, xmm7).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for r in [0, 2, 4, 6] {
                c.xmm[r] = A;
            }
            for r in [1, 3, 5, 7] {
                c.xmm[r] = B;
            }
        },
        &[],
    );
}

/// SSE4.1 `pmovzx`/`pmovsx` (register + memory source) and `pmulld`:
/// lane extension with distinct zero/sign results (the source has high-bit-set bytes)
/// and per-lane 32-bit multiply — JIT == interp.
#[test]
fn sse41_pmovx_pmulld_match_interp() {
    // Bytes with bit 7 set in some lanes so zero- and sign-extend differ.
    const SRC: u128 = 0x8000_7FFF_FE01_80FF_1234_5678_9ABC_DEF0;
    const M0: u128 = 0x0000_0002_FFFF_FFFF_0000_0003_8000_0000;
    const M1: u128 = 0x0000_0003_0000_0002_0000_0004_0000_0002;
    jit_eq_interp(
        |a| {
            a.pmovzxbw(xmm0, xmm1).unwrap(); // byte→word, zero-extend
            a.pmovsxbw(xmm2, xmm1).unwrap(); // byte→word, sign-extend
            a.pmovzxbd(xmm3, xmm1).unwrap(); // byte→dword, zero
            a.pmovsxwd(xmm4, xmm1).unwrap(); // word→dword, sign
            a.pmovsxdq(xmm5, xmm1).unwrap(); // dword→qword, sign
            a.pmovzxbq(xmm6, xmm1).unwrap(); // byte→qword, zero
                                             // Seed the scratch qword, then extend from memory.
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.pmovzxbw(xmm7, qword_ptr(SCRATCH)).unwrap(); // memory source (8 bytes)
            a.pmulld(xmm8, xmm9).unwrap(); // 4× 32-bit low-product
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = SRC;
            c.xmm[8] = M0;
            c.xmm[9] = M1;
            c.gpr[0] = 0x0102_8040_00FF_7F80; // scratch source bytes
        },
        &[],
    );
}

/// AVX-512 EVEX bitwise logic + `vpternlog`: `vpxorq/vpandq/vpord/
/// vpandnq` over 128- and 256-bit forms, and `vpternlog{d,q}` with two non-trivial
/// truth tables (0x96 = a^b^c, 0xE8 = bitwise majority). Results land in xmm/ymm the
/// snapshot compares directly — JIT == interp.
#[test]
fn avx512_evex_logic_and_ternlog_match_interp() {
    const P1: u128 = 0xF0F0_F0F0_0F0F_0F0F_AAAA_5555_1234_5678;
    const P2: u128 = 0x0FF0_1234_DEAD_BEEF_5A5A_A5A5_9999_0000;
    const H1: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    const H2: u128 = 0x8765_4321_0FED_CBA9_2468_ACE0_1357_9BDF;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // 128-bit EVEX logic, each into a distinct dst.
            a.vpxorq(xmm0, xmm1, xmm2).unwrap();
            a.vpandq(xmm3, xmm1, xmm2).unwrap();
            a.vpord(xmm4, xmm1, xmm2).unwrap();
            a.vpandnq(xmm5, xmm1, xmm2).unwrap();
            // 256-bit forms (both halves).
            a.vpxord(ymm6, ymm1, ymm2).unwrap();
            a.vpandnd(ymm7, ymm1, ymm2).unwrap();
            // vpternlog: dst is also the first source. xmm8 = xmm8 ^ xmm1 ^ xmm2 (0x96).
            a.vpternlogd(xmm8, xmm1, xmm2, 0x96).unwrap();
            // ymm9 = majority(ymm9, ymm1, ymm2) per bit (0xE8), both halves.
            a.vpternlogq(ymm9, ymm1, ymm2, 0xE8).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = P1;
            c.xmm[2] = P2;
            c.ymm_hi[1] = H1;
            c.ymm_hi[2] = H2;
            // ternlog first-source/destination seeds.
            c.xmm[8] = P2 ^ P1;
            c.xmm[9] = H1 ^ P2;
            c.ymm_hi[9] = H2 ^ P1;
        },
        &[],
    );
}

/// AVX `vptest`: the flags-only AND test Go's AVX2 memory routines
/// use. Covers all-zero (ZF=1), mixed, and 128- vs 256-bit forms — JIT == interp.
#[test]
fn avx_vptest_matches_interp() {
    const LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
    const HI: u128 = 0xFF00_FF00_1234_5678_9ABC_DEF0_0011_2233;
    jit_eq_interp(
        |a| {
            // Capture each ZF/CF into distinct registers (compared directly).
            a.vptest(ymm0, ymm0).unwrap(); // non-zero → ZF=0, CF=1
            a.setz(r8b).unwrap();
            a.setb(r9b).unwrap();
            a.vptest(ymm2, ymm3).unwrap(); // both zero → ZF=1, CF=1
            a.setz(r10b).unwrap();
            a.setb(r11b).unwrap();
            a.vptest(ymm0, ymm2).unwrap(); // b=0 → ZF=1, CF=1
            a.setz(r12b).unwrap();
            a.setb(r13b).unwrap();
            a.vptest(xmm0, xmm1).unwrap(); // 128-bit form
            a.setz(r14b).unwrap();
            a.setb(r15b).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LO;
            c.ymm_hi[0] = HI;
            c.xmm[1] = HI;
            // ymm2, ymm3 left zero.
        },
        &[],
    );
}

/// AES-NI SSE + VEX: every op (aesenc/dec/enclast/declast/imc/keygen) plus a
/// VEX 3-operand form, register and memory sources. JIT must match the interpreter; the
/// VEX forms must zero bits 255:128 (ymm-high seeded dirty to prove it).
#[test]
fn aes_all_variants_match_interp() {
    const S: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
    const K: u128 = 0x1032_5476_98ba_dcfe_efcd_ab89_6745_2301;
    const DIRTY: u128 = 0xdead_beef_cafe_babe_0bad_f00d_feed_face;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "aesdec/aesdeclast/aesenc/aesenclast/aesimc/aeskeygenassist/vaesdec/vaesdeclast/vaesenc/vaesenclast/vaesimc/vaeskeygenassist",
            helpers: &[("aes_helper", 13), ("aes_mem_helper", 2)],
            oracle: "native.rs::native_aes_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // SSE in-place forms (register key).
            a.aesenc(xmm0, xmm1).unwrap();
            a.aesdec(xmm2, xmm1).unwrap();
            a.aesenclast(xmm3, xmm1).unwrap();
            a.aesdeclast(xmm4, xmm1).unwrap();
            a.aesimc(xmm5, xmm1).unwrap();
            a.aeskeygenassist(xmm6, xmm1, 0x1b).unwrap();
            // SSE memory-key form.
            a.movdqu(xmmword_ptr(SCRATCH), xmm1).unwrap();
            a.aesenc(xmm7, xmmword_ptr(SCRATCH)).unwrap();
            // VEX.128 3-operand forms (dst distinct; must zero 255:128).
            a.vaesenc(xmm8, xmm1, xmm2).unwrap();
            a.vaesdec(xmm9, xmm1, xmm2).unwrap();
            a.vaesenclast(xmm10, xmm1, xmm2).unwrap();
            a.vaesdeclast(xmm11, xmm1, xmm2).unwrap();
            a.vaesimc(xmm12, xmm1).unwrap();
            a.vaeskeygenassist(xmm13, xmm1, 0x2a).unwrap();
            // VEX memory-key form.
            a.vaesenc(xmm14, xmm1, xmmword_ptr(SCRATCH)).unwrap();
            // VEX dst aliasing the key source must not clobber early (dst==key reg).
            a.vaesenc(xmm2, xmm1, xmm2).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for r in 0..=14 {
                c.xmm[r] = S ^ ((r as u128) << 8);
                c.ymm_hi[r] = DIRTY; // dirty upper — VEX forms must clear it
            }
            c.xmm[1] = K;
        },
        &[],
    );
}

/// SHA-NI SSE: every op (sha256rnds2/msg1/msg2, sha1rnds4/nexte/msg1/msg2),
/// register and memory second-source forms. `sha256rnds2` reads xmm0 implicitly, so xmm0
/// is seeded distinctly. `sha1rnds4` is exercised with all four `imm8[1:0]` functions.
/// JIT must match the interpreter bit-for-bit.
#[test]
fn sha_all_variants_match_interp() {
    const S: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
    const WK: u128 = 0x1032_5476_98ba_dcfe_efcd_ab89_6745_2301;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "sha1msg1/sha1msg2/sha1nexte/sha1rnds4/sha256msg1/sha256msg2/sha256rnds2",
            helpers: &[("sha_helper", 10), ("sha_mem_helper", 3)],
            oracle: "native.rs::native_sha_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // SHA-256 (register second source; sha256rnds2 uses xmm0 implicitly).
            a.sha256rnds2(xmm1, xmm2).unwrap();
            a.sha256msg1(xmm3, xmm2).unwrap();
            a.sha256msg2(xmm4, xmm2).unwrap();
            // SHA-1 (all four imm-selected round functions).
            a.sha1rnds4(xmm5, xmm2, 0u32).unwrap();
            a.sha1rnds4(xmm6, xmm2, 1u32).unwrap();
            a.sha1rnds4(xmm7, xmm2, 2u32).unwrap();
            a.sha1rnds4(xmm8, xmm2, 3u32).unwrap();
            a.sha1nexte(xmm9, xmm2).unwrap();
            a.sha1msg1(xmm10, xmm2).unwrap();
            a.sha1msg2(xmm11, xmm2).unwrap();
            // Memory second-source forms.
            a.movdqu(xmmword_ptr(SCRATCH), xmm2).unwrap();
            a.sha256rnds2(xmm12, xmmword_ptr(SCRATCH)).unwrap();
            a.sha1rnds4(xmm13, xmmword_ptr(SCRATCH), 2u32).unwrap();
            a.sha1msg1(xmm14, xmmword_ptr(SCRATCH)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for r in 0..=14 {
                c.xmm[r] = S ^ ((r as u128) << 8);
            }
            c.xmm[0] = WK; // implicit W+K operand for sha256rnds2
            c.xmm[2] = WK ^ 0x55; // second source
        },
        &[],
    );
}

/// SSSE3 `psign{b,w,d}` + VEX.128 `vpsign{b,w,d}`: per-element negate/zero/keep
/// by the sign of the control operand, all three widths, register + memory second source.
/// The VEX forms must zero bits 255:128 (upper half seeded dirty). Ctrl values are chosen
/// so each lane hits all three cases (negative / zero / positive). JIT must match interp.
#[test]
fn psign_all_variants_match_interp() {
    const SRC: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
    // Mix of negative (high bit set), zero, and positive lanes across widths.
    const CTRL: u128 = 0x8000_00ff_ff00_0080_007f_0000_ff80_0001;
    const DIRTY: u128 = 0xdead_beef_cafe_babe_0bad_f00d_feed_face;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // SSE in-place forms (register ctrl in xmm1).
            a.psignb(xmm0, xmm1).unwrap();
            a.psignw(xmm2, xmm1).unwrap();
            a.psignd(xmm3, xmm1).unwrap();
            // SSE memory-ctrl form.
            a.movdqu(xmmword_ptr(SCRATCH), xmm1).unwrap();
            a.psignb(xmm4, xmmword_ptr(SCRATCH)).unwrap();
            // VEX.128 3-operand forms (dst distinct; must zero 255:128).
            a.vpsignb(xmm8, xmm5, xmm1).unwrap();
            a.vpsignw(xmm9, xmm5, xmm1).unwrap();
            a.vpsignd(xmm10, xmm5, xmm1).unwrap();
            // VEX memory-ctrl form.
            a.vpsignd(xmm11, xmm5, xmmword_ptr(SCRATCH)).unwrap();
            // VEX dst aliasing the ctrl source must not clobber early (dst==ctrl reg).
            a.vpsignb(xmm1, xmm5, xmm1).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for r in 0..=11 {
                c.xmm[r] = SRC ^ ((r as u128) << 8);
                c.ymm_hi[r] = DIRTY; // dirty upper — VEX forms must clear it
            }
            c.xmm[1] = CTRL; // control operand
            c.xmm[5] = SRC ^ 0x1234; // VEX op1 source
        },
        &[],
    );
}

/// GFNI `gf2p8mulb/gf2p8affineqb/gf2p8affineinvqb` (SSE) + VEX.128 `vgf2p8*`,
/// register + memory second source, affine imm8 exercised. The VEX forms must zero bits
/// 255:128 (upper half seeded dirty). JIT must match interp bit-for-bit.
#[test]
fn gfni_all_variants_match_interp() {
    const X: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
    const M: u128 = 0x1032_5476_98ba_dcfe_efcd_ab89_6745_2301;
    const DIRTY: u128 = 0xdead_beef_cafe_babe_0bad_f00d_feed_face;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "gf2p8affineinvqb/gf2p8affineqb/gf2p8mulb/vgf2p8affineinvqb/vgf2p8affineqb/vgf2p8mulb",
            helpers: &[("gfni_helper", 7), ("gfni_mem_helper", 3)],
            oracle: "native.rs::native_gfni_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // SSE in-place forms (register second source in xmm1).
            a.gf2p8mulb(xmm0, xmm1).unwrap();
            a.gf2p8affineqb(xmm2, xmm1, 0x5au32).unwrap();
            a.gf2p8affineinvqb(xmm3, xmm1, 0xa5u32).unwrap();
            // SSE memory second-source form.
            a.movdqu(xmmword_ptr(SCRATCH), xmm1).unwrap();
            a.gf2p8mulb(xmm4, xmmword_ptr(SCRATCH)).unwrap();
            a.gf2p8affineqb(xmm5, xmmword_ptr(SCRATCH), 0x11u32)
                .unwrap();
            // VEX.128 3-operand forms (dst distinct; must zero 255:128).
            a.vgf2p8mulb(xmm8, xmm6, xmm1).unwrap();
            a.vgf2p8affineqb(xmm9, xmm6, xmm1, 0x3cu32).unwrap();
            a.vgf2p8affineinvqb(xmm10, xmm6, xmm1, 0xc3u32).unwrap();
            // VEX memory second-source form.
            a.vgf2p8mulb(xmm11, xmm6, xmmword_ptr(SCRATCH)).unwrap();
            // VEX dst aliasing the second source must not clobber early (dst==src reg).
            a.vgf2p8mulb(xmm1, xmm6, xmm1).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for r in 0..=11 {
                c.xmm[r] = X ^ ((r as u128) << 8);
                c.ymm_hi[r] = DIRTY; // dirty upper — VEX forms must clear it
            }
            c.xmm[1] = M; // second source (multiplier / affine matrix)
            c.xmm[6] = X ^ 0x77; // VEX op1 source
        },
        &[],
    );
}

/// PCLMULQDQ `pclmulqdq` (SSE) + VEX.128 `vpclmulqdq`, register + memory second
/// source, all four imm8 half-selections. The VEX forms must zero bits 255:128 (upper half
/// seeded dirty). JIT must match interp bit-for-bit.
#[test]
fn pclmul_all_variants_match_interp() {
    const A: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    const B: u128 = 0x1032_5476_98ba_dcfe_efcd_ab89_6745_2301;
    const DIRTY: u128 = 0xdead_beef_cafe_babe_0bad_f00d_feed_face;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "pclmulqdq/vpclmulqdq",
            helpers: &[("pclmul_helper", 7), ("pclmul_mem_helper", 2)],
            oracle: "native.rs::native_pclmul_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            // SSE in-place forms: all four imm8 half-selections (register op2 in xmm1).
            a.pclmulqdq(xmm0, xmm1, 0x00).unwrap();
            a.pclmulqdq(xmm2, xmm1, 0x01).unwrap();
            a.pclmulqdq(xmm3, xmm1, 0x10).unwrap();
            a.pclmulqdq(xmm4, xmm1, 0x11).unwrap();
            // SSE memory second-source form.
            a.movdqu(xmmword_ptr(SCRATCH), xmm1).unwrap();
            a.pclmulqdq(xmm5, xmmword_ptr(SCRATCH), 0x11).unwrap();
            // VEX.128 3-operand forms (dst distinct; must zero 255:128).
            a.vpclmulqdq(xmm8, xmm6, xmm1, 0x00).unwrap();
            a.vpclmulqdq(xmm9, xmm6, xmm1, 0x11).unwrap();
            // VEX memory second-source form.
            a.vpclmulqdq(xmm10, xmm6, xmmword_ptr(SCRATCH), 0x01)
                .unwrap();
            // VEX dst aliasing the second source must not clobber early (dst==src reg).
            a.vpclmulqdq(xmm1, xmm6, xmm1, 0x10).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for r in 0..=10 {
                c.xmm[r] = A ^ ((r as u128) << 8);
                c.ymm_hi[r] = DIRTY; // dirty upper — VEX forms must clear it
            }
            c.xmm[1] = B; // second source (op2)
            c.xmm[6] = A ^ 0x77; // VEX op1 source
        },
        &[],
    );
}

/// EVEX-512 packed shift-by-imm at ZMM width, unmasked + merge/zeroing masked
/// (the openssl-genrsa trap chain). JIT (helper) must match interp bit-for-bit.
#[test]
fn masked_shift_512_match_interp() {
    const A: u128 = 0x8001_7FFF_1234_5678_FFFF_0000_ABCD_1234;
    const A_HI: u128 = 0x0FF0_1234_DEAD_BEEF_8000_0001_9999_0000;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpslld/vpsrad/vpsraq/vpsrld/vpsrlq",
            helpers: &[("vmasked_shift_helper", 7)],
            oracle: "native.rs::native_masked_shift_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.vpsrld(zmm3, zmm0, 0x1fu32).unwrap(); // the exact genrsa trap
            a.vpslld(zmm4, zmm0, 3u32).unwrap();
            a.vpsrad(zmm5, zmm0, 5u32).unwrap();
            a.vpsrlq(zmm6, zmm0, 17u32).unwrap();
            a.vpsraq(zmm7, zmm0, 63u32).unwrap();
            a.mov(eax, 0x0000_cc33u32).unwrap();
            a.kmovd(k1, eax).unwrap();
            a.vmovdqa64(zmm8, zmm1).unwrap();
            a.vpsrld(zmm8.k1(), zmm0, 4u32).unwrap(); // merge
            a.vpslld(zmm9.k1().z(), zmm0, 6u32).unwrap(); // zeroing
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = A_HI;
            c.zmm_hi[0] = [A ^ 0x55, A_HI ^ 0xaa];
            c.xmm[1] = 0xEEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE; // merge base
            c.ymm_hi[1] = 0xEEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE;
            c.zmm_hi[1] = [0xEEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE_EEEE; 2];
        },
        &[],
    );
}

/// `pmuludq`/`vpmuludq` unsigned low-dword → 64-bit product, SSE + VEX.128/256,
/// register and memory second source. JIT (inline mask+imul) must match interp.
#[test]
fn vpmuludq_match_interp() {
    const A: u128 = 0xFFFF_FFFF_1234_5678_DEAD_BEEF_9ABC_DEF0;
    const B: u128 = 0x8765_4321_FEDC_BA98_1111_2222_3333_4444;
    const A_HI: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    const B_HI: u128 = 0x1020_3040_5060_7080_90A0_B0C0_D0E0_F000;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqa(xmm2, xmm0).unwrap();
            a.pmuludq(xmm2, xmm1).unwrap(); // SSE in-place
            a.vpmuludq(xmm3, xmm0, xmm1).unwrap(); // VEX.128 reg
            a.vmovdqu(xmmword_ptr(SCRATCH), xmm1).unwrap();
            a.vpmuludq(xmm4, xmm0, xmmword_ptr(SCRATCH)).unwrap(); // VEX.128 mem
            a.vpmuludq(ymm5, ymm0, ymm1).unwrap(); // VEX.256 reg (genrsa form)
            a.vmovdqu(ymmword_ptr(SCRATCH + 32), ymm1).unwrap();
            a.vpmuludq(ymm6, ymm0, ymmword_ptr(SCRATCH + 32)).unwrap(); // VEX.256 mem
            a.vpmuludq(zmm7, zmm0, zmm1).unwrap(); // EVEX.512 reg (RSA-2048 montgomery)
            a.vmovdqu64(zmmword_ptr(SCRATCH + 64), zmm1).unwrap();
            a.vpmuludq(zmm8, zmm0, zmmword_ptr(SCRATCH + 64)).unwrap(); // EVEX.512 mem
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = A_HI;
            c.zmm_hi[0] = [A ^ 0x1234, A_HI ^ 0x5678];
            c.xmm[1] = B;
            c.ymm_hi[1] = B_HI;
            c.zmm_hi[1] = [B ^ 0x9abc, B_HI ^ 0xdef0];
        },
        &[],
    );
}

/// Memory-source single-table permute `vperm{q,d} v, idx, [mem]` (EVEX-512,
/// genrsa-1024 trap), unmasked + merge/zeroing. JIT (fault-capable helper) == interp.
#[test]
fn vperm1_mem_match_interp() {
    const IDX: u128 = 0x0000_0003_0000_0006_0000_0001_0000_0004;
    const IDX_HI: u128 = 0x0000_0000_0000_0007_0000_0005_0000_0002;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpermd/vpermq",
            helpers: &[("vperm1_mem_helper", 4)],
            oracle: "native.rs::native_vperm1_mem_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu64(zmmword_ptr(rax), zmm1).unwrap(); // stage the table at [scratch]
            a.vpermq(zmm2, zmm0, zmmword_ptr(rax)).unwrap(); // qword gather (idx=zmm0)
            a.vpermd(zmm3, zmm0, zmmword_ptr(rax)).unwrap(); // dword gather
            a.mov(ecx, 0x0000_a5c3u32).unwrap();
            a.kmovd(k1, ecx).unwrap();
            a.vmovdqa64(zmm4, zmm5).unwrap();
            a.vpermq(zmm4.k1(), zmm0, zmmword_ptr(rax)).unwrap(); // merge
            a.vpermd(zmm6.k1().z(), zmm0, zmmword_ptr(rax)).unwrap(); // zeroing
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = IDX;
            c.ymm_hi[0] = IDX_HI;
            c.zmm_hi[0] = [IDX ^ 0x0000_0002_0000_0000, IDX_HI]; // more index lanes
            let t: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
            c.xmm[1] = t;
            c.ymm_hi[1] = t ^ 0xffff;
            c.zmm_hi[1] = [t ^ 0xaaaa, t ^ 0x5555];
            c.xmm[5] = 0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF; // merge base
            c.ymm_hi[5] = 0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF;
            c.zmm_hi[5] = [0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF; 2];
        },
        &[],
    );
}

/// `vpblendd` per-dword immediate blend, VEX.128 + VEX.256. JIT (byte shuffle)
/// must match interp.
#[test]
fn vpblendd_match_interp() {
    const A: u128 = 0x1111_1111_2222_2222_3333_3333_4444_4444;
    const B: u128 = 0xAAAA_AAAA_BBBB_BBBB_CCCC_CCCC_DDDD_DDDD;
    const A_HI: u128 = 0x5555_5555_6666_6666_7777_7777_8888_8888;
    const B_HI: u128 = 0xEEEE_EEEE_FFFF_FFFF_0000_0000_9999_9999;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpblendd(xmm2, xmm0, xmm1, 0x3).unwrap();
            a.vpblendd(xmm3, xmm0, xmm1, 0xa).unwrap();
            a.vpblendd(ymm4, ymm0, ymm1, 0x3).unwrap(); // genrsa form
            a.vpblendd(ymm5, ymm0, ymm1, 0x5a).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = A_HI;
            c.xmm[1] = B;
            c.ymm_hi[1] = B_HI;
        },
        &[],
    );
}

/// `vzeroall` zeros the whole vector file (low 128 + uppers); `vzeroupper`
/// zeros only the uppers, preserving the low 128. The JIT emit must match the interp
/// for both — a prior bug cleared only the uppers for `vzeroall`, leaving xmm stale.
#[test]
fn vzeroall_vs_vzeroupper_low_lane() {
    // vzeroall clears everything.
    jit_eq_interp(
        |a| {
            a.vzeroall().unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for i in 0..16 {
                c.xmm[i] = 0x1111_2222_3333_4444_5555_6666_7777_8888 ^ (i as u128);
                c.ymm_hi[i] = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000 ^ (i as u128);
            }
        },
        &[],
    );
    // vzeroupper clears uppers only, preserves the low 128.
    jit_eq_interp(
        |a| {
            a.vzeroupper().unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for i in 0..16 {
                c.xmm[i] = 0x0123_4567_89ab_cdef_0123_4567_89ab_cdef ^ (i as u128);
                c.ymm_hi[i] = 0xfedc_ba98_7654_3210_fedc_ba98_7654_3210 ^ (i as u128);
            }
        },
        &[],
    );
}

/// `vzeroupper` under AVX-512 must zero bits 511:128 of ZMM0–15 — including
/// `zmm_hi` (511:256), not just `ymm_hi` (255:128). A prior JIT bug cleared only
/// `ymm_hi`, leaving `zmm_hi` stale → jit != interp when the zmm uppers were live.
#[test]
fn vzeroupper_clears_zmm_hi() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vzeroupper().unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for i in 0..16 {
                c.xmm[i] = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeff ^ (i as u128);
                c.ymm_hi[i] = 0xfeed_face_cafe_babe_dead_beef_0bad_f00d ^ (i as u128);
                // Live zmm upper 256 bits — must be zeroed by vzeroupper.
                c.zmm_hi[i][0] = 0x1234_5678_9abc_def0_0f0e_0d0c_0b0a_0908 ^ (i as u128);
                c.zmm_hi[i][1] = 0xa5a5_5a5a_c3c3_3c3c_9696_6969_0f0f_f0f0 ^ (i as u128);
            }
        },
        &[],
    );
    // vzeroall additionally clears the low 128 bits.
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vzeroall().unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for i in 0..16 {
                c.xmm[i] = 0x1111_2222_3333_4444_5555_6666_7777_8888 ^ (i as u128);
                c.ymm_hi[i] = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000 ^ (i as u128);
                c.zmm_hi[i][0] = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210 ^ (i as u128);
                c.zmm_hi[i][1] = 0xdead_c0de_face_feed_b105_f00d_1dea_babe ^ (i as u128);
            }
        },
        &[],
    );
}

/// The *implicit* upper-zeroing a VEX.128 write performs — lowered as a trailing
/// `IrOp::VZeroUpper` on one register, not the `vzeroupper` instruction.
///
/// The `VZeroUpperAll` fix above covers `vzeroupper`/`vzeroall`; the single-register op
/// kept clearing `ymm_hi` only, so bits 511:256 of a previously-dirtied ZMM stayed live
/// under the JIT and were zeroed under the interpreter and on hardware. Nothing caught
/// it because reaching it needs a dirty `zmm_hi` *before* a VEX.128 write, which the
/// corpus never set up.
#[test]
fn vex128_write_clears_zmm_hi_of_its_destination() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // A VEX.128 write to xmm0. Its upper 384 bits must go to zero.
            a.vaddps(xmm0, xmm1, xmm2).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            for i in 0..16 {
                c.xmm[i] = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeff ^ (i as u128);
                c.ymm_hi[i] = 0xfeed_face_cafe_babe_dead_beef_0bad_f00d ^ (i as u128);
                c.zmm_hi[i][0] = 0x1234_5678_9abc_def0_0f0e_0d0c_0b0a_0908 ^ (i as u128);
                c.zmm_hi[i][1] = 0xa5a5_5a5a_c3c3_3c3c_9696_6969_0f0f_f0f0 ^ (i as u128);
            }
        },
        &[],
    );
}

/// `pinsrw`/`vpinsrw` insert a 16-bit word into an xmm lane. A prior JIT bug
/// used the wrong vector type (I64X2) for size 2, so `insertlane` got a lane index up
/// to 7 on a 2-lane vector and the Cranelift verifier rejected the block on tier-up.
/// The correct lane type is I16X8; assert jit==interp across several word lanes.
#[test]
fn pinsrw_match_interp() {
    const BASE: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
    for lane in 0..8u32 {
        // pinsrw xmm, r32, imm (SSE2)
        jit_eq_interp(
            |a| {
                a.pinsrw(xmm1, eax, lane).unwrap();
                a.hlt().unwrap();
            },
            |c| {
                c.xmm[1] = BASE;
                c.gpr[Reg::Rax as usize] = 0xdead_beef;
            },
            &[],
        );
        // vpinsrw xmm, xmm, r32, imm (VEX.128) — three-operand form.
        jit_eq_interp(
            |a| {
                a.vpinsrw(xmm2, xmm1, eax, lane).unwrap();
                a.hlt().unwrap();
            },
            |c| {
                c.xmm[1] = BASE;
                c.gpr[Reg::Rax as usize] = 0xcafe_1234;
            },
            &[],
        );
    }
}

/// `vextractps r/m32, xmm, imm8` (VEX.128.66.0F3A.W0 17) extracts the
/// 32-bit float lane `imm8[1:0]` to a GPR32 (upper 32 bits zeroed) or a memory dword.
/// The JIT must match interp for both dst forms across all four lanes (interp is in
/// turn oracle-validated against Unicorn in differential.rs). The mem-dst form is the
/// exact shape that walled a real guest's boot (`vextractps $0x2,%xmm0,0x2c(%rsp)`).
#[test]
fn vextractps_match_interp() {
    const SRC: u128 = 0xDDDD_DDDD_CCCC_CCCC_BBBB_BBBB_AAAA_AAAA;
    for lane in 0..4u32 {
        // reg32 dst — seed with all-ones so the upper-32 zero-extend is observable.
        jit_eq_interp(
            |a| {
                a.vextractps(eax, xmm0, lane as i32).unwrap();
                a.hlt().unwrap();
            },
            |c| {
                c.xmm[0] = SRC;
                c.gpr[Reg::Rax as usize] = 0xFFFF_FFFF_FFFF_FFFF;
            },
            &[],
        );
        // mem32 dst — store the lane, read it back so the JIT/interp state diverges on a
        // bug. A sentinel in the adjacent dword, read back into ecx, pins the store to
        // exactly 4 bytes (an 8-byte store would clobber SCRATCH+4).
        jit_eq_interp(
            |a| {
                a.mov(dword_ptr(SCRATCH + 4), 0x5A5A_5A5Au32 as i32)
                    .unwrap();
                a.vextractps(dword_ptr(SCRATCH), xmm0, lane as i32).unwrap();
                a.mov(ebx, dword_ptr(SCRATCH)).unwrap();
                a.mov(ecx, dword_ptr(SCRATCH + 4)).unwrap();
                a.hlt().unwrap();
            },
            |c| {
                c.xmm[0] = SRC;
            },
            &[],
        );
    }
}

/// `vpermilps`/`vpermilpd` with imm8, VEX.128 — reg and memory source. Both
/// are in-lane single-source permutes lowered to the dword shuffle; assert jit==interp.
/// openssl's rsaz-avx2 keygen emits the memory-source `vpermilpd`.
#[test]
fn vpermil_imm_match_interp() {
    const A: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
    // vpermilps xmm, xmm, imm (reg)
    jit_eq_interp(
        |a| {
            a.vpermilps(xmm2, xmm1, 0b00_01_10_11i32).unwrap();
            a.hlt().unwrap();
        },
        |c| c.xmm[1] = A,
        &[],
    );
    // vpermilpd xmm, xmm, imm (reg): swap the two doubles
    jit_eq_interp(
        |a| {
            a.vpermilpd(xmm3, xmm1, 0b01i32).unwrap();
            a.hlt().unwrap();
        },
        |c| c.xmm[1] = A,
        &[],
    );
    // vpermilpd xmm, [mem], imm — the rsaz keygen form (memory source).
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vpermilpd(xmm4, xmmword_ptr(rax), 0b10i32).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
    // vpermilps xmm, [mem], imm (memory source).
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vpermilps(xmm5, xmmword_ptr(rax), 0b11_00_11_00i32)
                .unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// 16-bit `movbe` (byte-swap move) memory store/load. `movbe` reuses the
/// Bswap IR op; the interp did a 32-bit swap for the 16-bit operand (real `bswap r16`
/// is undefined, but movbe needs a true 2-byte swap), corrupting openssl's base64/PEM
/// key decode -> wrong RSA signatures. The JIT already swapped 16 bits correctly, so
/// this jit==interp check would have caught the interp bug (no prior 16-bit movbe test).
#[test]
fn movbe16_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0x1122_3344_5566_7788u64).unwrap();
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.movbe(cx, word_ptr(SCRATCH)).unwrap(); // 16-bit byte-swap load
            a.movbe(word_ptr(SCRATCH + 16), cx).unwrap(); // 16-bit byte-swap store
            a.movbe(edx, dword_ptr(SCRATCH)).unwrap(); // 32-bit form still correct
            a.movbe(dword_ptr(SCRATCH + 24), edx).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// `vpermq`/`vpermpd` imm8 with a MEMORY source (VEX.256) — the mem form
/// loads 256 bits then permutes the 4 qwords. openssl rsaz signing emits
/// `vpermq ymm,[mem],imm`. jit==interp for reg and mem source.
#[test]
fn vpermq_mem_imm_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            // Store 4 distinct qwords so every permutation is observable.
            a.mov(rcx, 0x1111_1111_1111_1111u64).unwrap();
            a.mov(qword_ptr(rax), rcx).unwrap();
            a.mov(rcx, 0x2222_2222_2222_2222u64).unwrap();
            a.mov(qword_ptr(rax + 8), rcx).unwrap();
            a.mov(rcx, 0x3333_3333_3333_3333u64).unwrap();
            a.mov(qword_ptr(rax + 16), rcx).unwrap();
            a.mov(rcx, 0x4444_4444_4444_4444u64).unwrap();
            a.mov(qword_ptr(rax + 24), rcx).unwrap();
            a.vpermq(ymm1, ymmword_ptr(rax), 0b00_01_10_11i32).unwrap(); // mem, reversed qwords
            a.vpermpd(ymm2, ymmword_ptr(rax), 0b11_10_01_00i32).unwrap(); // mem, identity
            a.vmovdqu(ymm3, ymmword_ptr(rax)).unwrap();
            a.vpermq(ymm4, ymm3, 0b01_00_11_10i32).unwrap(); // reg
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// Packed integer multiplies the openssl TLS handshake needs —
/// `pmullw`/`vpmullw` (low-16), `pmulhw`/`pmulhuw` (high-16 signed/unsigned),
/// `vpmulld` (VEX low-32), and `pmuldq`/`vpmuldq` (signed 32×32→64).
#[test]
fn packed_muls_match_interp() {
    const A: u128 = 0xFFFF_8001_1234_5678_DEAD_BEEF_9ABC_DEF0;
    const B: u128 = 0x8765_4321_FEDC_BA98_7FFF_0002_3333_4444;
    const A_HI: u128 = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10;
    const B_HI: u128 = 0x1020_3040_5060_7080_90A0_B0C0_D0E0_F000;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqa(xmm2, xmm0).unwrap();
            a.pmullw(xmm2, xmm1).unwrap(); // SSE low-16
            a.vpmullw(ymm3, ymm0, ymm1).unwrap(); // VEX.256 low-16
            a.movdqa(xmm4, xmm0).unwrap();
            a.pmulhw(xmm4, xmm1).unwrap(); // SSE high-16 signed
            a.vpmulhw(ymm5, ymm0, ymm1).unwrap();
            a.movdqa(xmm6, xmm0).unwrap();
            a.pmulhuw(xmm6, xmm1).unwrap(); // SSE high-16 unsigned
            a.vpmulhuw(ymm7, ymm0, ymm1).unwrap();
            a.vpmulld(ymm8, ymm0, ymm1).unwrap(); // VEX.256 low-32
            a.movdqa(xmm9, xmm0).unwrap();
            a.pmuldq(xmm9, xmm1).unwrap(); // SSE signed 32×32→64
            a.vpmuldq(zmm10, zmm0, zmm1).unwrap(); // EVEX.512 signed (openssl RSA)
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = A_HI;
            c.zmm_hi[0] = [A ^ 0x55, A_HI ^ 0xAA];
            c.xmm[1] = B;
            c.ymm_hi[1] = B_HI;
            c.zmm_hi[1] = [B ^ 0x33, B_HI ^ 0xCC];
        },
        &[],
    );
}

/// openssl TLS: per-element variable shifts `vp{sll,srl,sra}v{w,d,q}` and the
/// scalar-register-count shift `vpslld/vpsrad v,v,xmm`.
#[test]
fn variable_shifts_match_interp() {
    const A: u128 = 0x8000_0001_FEDC_BA98_7654_3210_0F1E_2D3C;
    const CNT: u128 = 0x0000_0021_0000_0003_0000_0011_0000_0007; // per-dword counts (incl over-shift)
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpslld/vpsllvd/vpsllvq/vpsllvw/vpsrad/vpsravd/vpsravq/vpsravw/vpsrld/vpsrlq/vpsrlvd/vpsrlvq/vpsrlvw",
            helpers: &[("shift_reg_helper", 4), ("var_shift_helper", 9)],
            oracle: "isa/v3_memory_forms.rs::v3_memory_forms_match_native (VEX D/Q shifts); GAP: EVEX W shifts and VPSRAVQ have no independent oracle",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.vpsllvd(ymm2, ymm0, ymm1).unwrap();
            a.vpsrlvd(ymm3, ymm0, ymm1).unwrap();
            a.vpsravd(ymm4, ymm0, ymm1).unwrap();
            a.vpsllvq(ymm5, ymm0, ymm1).unwrap();
            a.vpsrlvq(ymm6, ymm0, ymm1).unwrap();
            a.vpsravq(zmm7, zmm0, zmm1).unwrap(); // EVEX-only arith qword variable
            a.vpsllvw(ymm12, ymm0, ymm1).unwrap(); // AVX-512BW word variable
            a.vpsrlvw(ymm13, ymm0, ymm1).unwrap();
            a.vpsravw(ymm14, ymm0, ymm1).unwrap();
            // Scalar register count (low 64 bits of the count xmm apply to all lanes).
            a.vpslld(ymm8, ymm0, xmm1).unwrap();
            a.vpsrld(ymm9, ymm0, xmm1).unwrap();
            a.vpsrad(ymm10, ymm0, xmm1).unwrap();
            a.vpsrlq(ymm11, ymm0, xmm1).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A;
            c.ymm_hi[0] = A.rotate_left(19);
            c.zmm_hi[0] = [A ^ 0x1234, A.rotate_left(7)];
            c.xmm[1] = CNT;
            c.ymm_hi[1] = CNT;
            c.zmm_hi[1] = [CNT, CNT];
        },
        &[],
    );
}

/// openssl TLS: `vpsrlq zmm,[mem],imm` — EVEX imm-shift with a memory source.
#[test]
fn shift_imm_mem_src_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpslld/vpsrlq",
            helpers: &[("vmasked_shift_helper", 2)],
            oracle: "native.rs::native_masked_shift_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu64(zmmword_ptr(rax), zmm0).unwrap();
            a.vpsrlq(zmm1, zmmword_ptr(rax), 9u32).unwrap();
            a.vpslld(zmm2, zmmword_ptr(rax), 5u32).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = 0xDEAD_BEEF_1234_5678_9ABC_DEF0_0F1E_2D3C;
            c.ymm_hi[0] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
            c.zmm_hi[0] = [0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_1111, 0x1234];
        },
        &[],
    );
}

/// openssl TLS: GFNI wide/masked `vgf2p8affineqb`/`vgf2p8mulb` on ymm/zmm, register
/// and rip-relative-memory matrix (openssl's vectorized AES).
#[test]
fn gfni_wide_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vgf2p8affineqb/vgf2p8mulb",
            helpers: &[("gf2p8_helper", 3), ("gf2p8_mem_helper", 2)],
            oracle: "native.rs::native_gfni_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(ymmword_ptr(rax), ymm1).unwrap();
            a.vgf2p8affineqb(ymm2, ymm0, ymm1, 0x63u32).unwrap(); // reg matrix
            a.vgf2p8affineqb(ymm3, ymm0, ymmword_ptr(rax), 0x00u32)
                .unwrap(); // mem matrix, dst != src1
            a.vgf2p8mulb(ymm4, ymm0, ymm1).unwrap();
            a.vgf2p8affineqb(zmm5, zmm0, zmm1, 0x11u32).unwrap(); // EVEX.512
                                                                  // dst == src1 with a memory matrix (openssl AES form): the VGf2p8M path must
                                                                  // read the matrix from memory without clobbering the aliased source.
            a.vmovdqu(ymm6, ymm0).unwrap();
            a.vgf2p8affineqb(ymm6, ymm6, ymmword_ptr(rax), 0x1bu32)
                .unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFF;
            c.ymm_hi[0] = 0xFEDC_BA98_7654_3210_0123_4567_89AB_CDEF;
            c.zmm_hi[0] = [0xA5A5_5A5A_C3C3_3C3C_0F0F_F0F0_1234_5678, 0x99];
            c.xmm[1] = 0x1F_2E_3D_4C_5B_6A_79_88_97_A6_B5_C4_D3_E2_F1_00;
            c.ymm_hi[1] = 0x8040_2010_0804_0201_0102_0408_1020_4080;
            c.zmm_hi[1] = [0x0102_0408_1020_4080_8040_2010_0804_0201, 0x1];
        },
        &[],
    );
}

/// caddy HTTPS: SSE4.1 `pblendw` — imm8 word blend, dst is also src1.
#[test]
fn pblendw_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqa(xmm2, xmm0).unwrap();
            a.pblendw(xmm2, xmm1, 0xf0u32).unwrap(); // high 4 words from src2
            a.movdqa(xmm3, xmm0).unwrap();
            a.pblendw(xmm3, xmm1, 0xa5u32).unwrap(); // alternating pattern
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
            c.xmm[1] = 0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_9999;
        },
        &[],
    );
}

/// openssl TLS: VEX 4-operand variable blends and EVEX qword compare→mask.
#[test]
fn blend_and_cmpq_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            // vpblendvb/vblendvps: explicit mask register (xmm2 high bit per lane).
            a.vpblendvb(xmm3, xmm0, xmm1, xmm2).unwrap();
            a.vblendvps(xmm4, xmm0, xmm1, xmm2).unwrap();
            a.vblendvpd(xmm5, xmm0, xmm1, xmm2).unwrap();
            // vpcmpeqq/vpcmpgtq → opmask (EVEX), then materialize via a masked move.
            a.vpcmpeqq(k1, zmm0, zmm1).unwrap();
            a.vpcmpgtq(k2, zmm0, zmm1).unwrap();
            a.kmovq(rax, k1).unwrap();
            a.kmovq(rcx, k2).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = 0x0000_0000_FFFF_FFFF_8000_0000_1111_1111;
            c.xmm[1] = 0x0000_0000_FFFF_FFFF_7FFF_FFFF_1111_1111;
            c.xmm[2] = 0x80808080_00000000_FF00FF00_7F7F7F7F;
            c.ymm_hi[0] = 0xDEAD_BEEF_0000_0001_1234_5678_9ABC_DEF0;
            c.ymm_hi[1] = 0xDEAD_BEEF_0000_0000_1234_5678_9ABC_DEF1;
            c.zmm_hi[0] = [0x1, 0x2];
            c.zmm_hi[1] = [0x1, 0x3];
        },
        &[],
    );
}

/// openssl TLS: `vextracti32x4 [mem],zmm,imm` / `vextracti64x4 [mem],zmm,imm` —
/// EVEX lane extract to a memory destination.
#[test]
fn extract_lane_mem_dst_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vextracti32x4(xmmword_ptr(rax), zmm0, 1u32).unwrap();
            a.vextracti32x4(xmmword_ptr(rax + 16), zmm0, 3u32).unwrap();
            a.vextracti64x4(ymmword_ptr(rax + 32), zmm0, 1u32).unwrap();
            a.vmovdqu64(zmm1, zmmword_ptr(rax)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = 0x1111_1111_1111_1111_2222_2222_2222_2222;
            c.ymm_hi[0] = 0x3333_3333_3333_3333_4444_4444_4444_4444;
            c.zmm_hi[0] = [
                0x5555_5555_5555_5555_6666_6666_6666_6666,
                0x7777_7777_7777_7777_8888_8888_8888_8888,
            ];
        },
        &[],
    );
}

/// A boundary-straddling `vextracti64x4 [mem],zmm,imm` (two 128-bit lanes)
/// whose destination's first lane is mapped but second lane is out of the guest buffer
/// must fault IDENTICALLY on interp and JIT — same fault address AND nothing committed.
///
/// The pre-fix interp stored lane-by-lane, so it committed lane 0 and then faulted. This
/// pins both tiers at the atomic-store model: nothing written, and the fault names the
/// half that is actually unbacked.
///
/// A non-page-rounded buffer exposes every possible top inside the second
/// vector lane. Both tiers must name the first unbacked byte and commit no RAM.
#[test]
fn extract_lane_mem_dst_straddle_fault_match_interp() {
    const DST: u64 = 0x8000;
    // Sweep both eight-byte transfers of the second 128-bit lane, including
    // every off-grid top, while keeping the first lane fully backed.
    for top in DST + 16..DST + 32 {
        let mut asm = CodeAssembler::new(64).unwrap();
        asm.mov(rax, DST).unwrap();
        asm.vextracti64x4(ymmword_ptr(rax), zmm0, 1u32).unwrap();
        asm.hlt().unwrap();
        let code = asm.assemble(CODE).unwrap();

        // Distinct low/high halves of the source lane so a partial commit would be visible.
        const LANE0: u128 = 0xAAAA_AAAA_AAAA_AAAA_BBBB_BBBB_BBBB_BBBB;

        let run = |backend: Box<dyn x86jit_core::Backend>| -> (Exit, u64) {
            let mut vm = Vm::with_backend(VmConfig::flat(top), backend);
            vm.set_guest_cpu_features(GuestCpuFeatures::v4());
            vm.map(CODE, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
            vm.map(DST, (top - DST) as usize, Prot::RWX, RegionKind::Ram)
                .unwrap();
            vm.write_bytes(CODE, &code).unwrap();
            // Sentinel in lane 0's slot: a partial store would overwrite it.
            vm.write_bytes(
                DST,
                &0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEFu128.to_le_bytes(),
            )
            .unwrap();

            let mut cpu = vm.new_vcpu();
            cpu.set_reg(Reg::Rip, CODE);
            // zmm0 lane 1 (idx 1) is what `vextracti64x4 ..,1` extracts — the two 128-bit
            // chunks above the low 256 bits, i.e. zmm_hi[0][0] and zmm_hi[0][1].
            cpu.set_zmm_hi(0, 0, LANE0);
            cpu.set_zmm_hi(0, 1, 0xCCCC_CCCC_CCCC_CCCC_DDDD_DDDD_DDDD_DDDD);

            let exit = cpu.run(&vm, Some(16));
            let committed = vm.memory().read(DST, 8).unwrap();
            (exit, committed)
        };

        let (interp_exit, interp_mem) = run(Box::new(InterpreterBackend));
        let (jit_exit, jit_mem) = run(Box::new(JitBackend::new()));

        // Both must name the first unbacked byte, with no partial commit.
        match interp_exit {
            Exit::UnmappedMemory { addr, access, .. } => {
                assert_eq!(
                    addr, top,
                    "interp must name the first unbacked byte at top={top:#x}"
                );
                assert_eq!(access, x86jit_core::AccessKind::Write);
            }
            other => panic!("interp expected UnmappedMemory, got {other:?}"),
        }
        for exit in [&interp_exit, &jit_exit] {
            let metadata = exit.fault_metadata().unwrap();
            assert!(
                matches!(metadata.linear_address(), x86jit_core::Knowledge::Known(address)
            if address.precision() == x86jit_core::AddressPrecision::ExactByte)
            );
            assert_eq!(metadata.operand_size(), x86jit_core::Knowledge::Known(32));
        }
        assert!(
            matches!(jit_exit, Exit::UnmappedMemory { addr, access: x86jit_core::AccessKind::Write, .. } if addr == top),
            "{jit_exit:?}"
        );
        // Lane 0's sentinel must be untouched on both backends (atomic store).
        assert_eq!(
            interp_mem, 0xDEAD_BEEF_DEAD_BEEF,
            "interp committed a partial store"
        );
        assert_eq!(
            jit_mem, 0xDEAD_BEEF_DEAD_BEEF,
            "JIT committed a partial store"
        );
    }
}

/// spec.md §5.2: canonical misses name the exact failing byte. SDM Vol 3A
/// §5.7 (PAGE-FAULT EXCEPTIONS in the pinned SDM) records the faulting linear
/// address in CR2; a crossing reference faults in the unavailable page.
#[test]
fn span_top_fault_address_probe_table() {
    use x86jit_core::AccessKind::{Read, Write};
    const TOP: u64 = 0x10000;
    let rows: &[(&str, &[u8], u64, x86jit_core::AccessKind, u64)] = &[
        ("word load", &[0x66, 0x8b, 0x03], 0xffff, Read, TOP),
        ("word store", &[0x66, 0x89, 0x03], 0xffff, Write, TOP),
        ("dword load", &[0x8b, 0x03], 0xfffe, Read, TOP),
        ("dword store", &[0x89, 0x03], 0xfffe, Write, TOP),
        ("scalar load", &[0x48, 0x8b, 0x03], 0xfffc, Read, TOP),
        ("scalar store", &[0x48, 0x89, 0x03], 0xfffc, Write, TOP),
        ("xmm load", &[0x0f, 0x10, 0x03], 0xfffc, Read, TOP),
        ("xmm store", &[0x0f, 0x11, 0x03], 0xfffc, Write, TOP),
        ("ymm load", &[0xc5, 0xfc, 0x10, 0x03], 0xfff4, Read, TOP),
        ("ymm store", &[0xc5, 0xfc, 0x11, 0x03], 0xfff4, Write, TOP),
        ("past end", &[0x8b, 0x03], 0x10100, Read, 0x10100),
    ];
    for &(name, code, base, access, expected) in rows {
        for jit in [false, true] {
            let backend: Box<dyn x86jit_core::Backend> = if jit {
                Box::new(JitBackend::new())
            } else {
                Box::new(InterpreterBackend)
            };
            let mut vm = Vm::with_backend(VmConfig::flat(TOP), backend);
            vm.map(0, TOP as usize, Prot::RWX, RegionKind::Ram).unwrap();
            vm.write_bytes(CODE, code).unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.set_reg(Reg::Rip, CODE);
            cpu.set_reg(Reg::Rbx, base);
            let exit = cpu.run(&vm, Some(1));
            assert!(
                matches!(exit, Exit::UnmappedMemory { addr, access: actual, .. }
                if addr == expected && actual == access),
                "{name}, jit={jit}: {exit:?}"
            );
            assert!(vm.memory().read(expected, 1).is_err());
            let metadata = exit.fault_metadata().unwrap();
            assert!(
                matches!(metadata.linear_address(), x86jit_core::Knowledge::Known(a)
                if a.value() == expected && a.precision() == x86jit_core::AddressPrecision::ExactByte)
            );
            assert_eq!(metadata.operand_base(), x86jit_core::Knowledge::Known(base));
            assert_eq!(cpu.reg(Reg::Rip), CODE);
        }
    }
}

/// `pop [mem]` is restartable — if the destination store faults, RSP must be
/// left un-advanced (fault-before-commit, matching hardware). Pre-fix the lifter wrote
/// RSP back before emitting the destination store, so an `UnmappedMemory{Write}` on the
/// store left RSP already +8. Both backends must now fault at the store with RSP equal
/// to its pre-pop value, and report the identical exit.
#[test]
fn pop_mem_dst_fault_leaves_rsp_unchanged_match_interp() {
    const STACK_TOP: u64 = 0x8000;
    const STACK: u64 = STACK_TOP - 0x100; // mapped stack region below the top
    const RSP0: u64 = STACK_TOP - 8; // pre-pop RSP: one 8-byte slot from the top
                                     // Destination for `pop [rax]`: past the flat buffer, so the store faults.
    const DST: u64 = 0x9_0000;

    let mut asm = CodeAssembler::new(64).unwrap();
    asm.mov(rax, DST).unwrap();
    asm.pop(qword_ptr(rax)).unwrap();
    asm.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    let run = |backend: Box<dyn x86jit_core::Backend>| -> (Exit, u64) {
        let mut vm = Vm::with_backend(VmConfig::flat(STACK_TOP), backend);
        vm.map(CODE, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.map(STACK, 0x100, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &code).unwrap();
        // The value the pop reads off the stack (irrelevant to the fault, just present).
        vm.write_bytes(RSP0, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();

        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        cpu.set_reg(Reg::Rsp, RSP0);
        let exit = cpu.run(&vm, Some(16));
        (exit, cpu.reg(Reg::Rsp))
    };

    let (interp_exit, interp_rsp) = run(Box::new(InterpreterBackend));
    let (jit_exit, jit_rsp) = run(Box::new(JitBackend::new()));

    // Both must fault at the store destination with a Write access.
    match interp_exit {
        Exit::UnmappedMemory { addr, access, .. } => {
            assert_eq!(addr, DST, "interp must fault at the store destination");
            assert_eq!(access, x86jit_core::AccessKind::Write);
        }
        other => panic!("interp expected UnmappedMemory{{Write}}, got {other:?}"),
    }
    for exit in [&interp_exit, &jit_exit] {
        let metadata = exit.fault_metadata().unwrap();
        assert!(
            matches!(metadata.linear_address(), x86jit_core::Knowledge::Known(address)
            if address.precision() == x86jit_core::AddressPrecision::ExactByte)
        );
        assert_eq!(metadata.transfer_size(), x86jit_core::Knowledge::Known(8));
    }
    assert_eq!(
        without_fault_path(&interp_exit),
        without_fault_path(&jit_exit),
        "interp and JIT must report the same fault"
    );
    // RSP must NOT have advanced on either backend — the pop is restartable.
    assert_eq!(
        interp_rsp, RSP0,
        "interp advanced RSP past a faulting pop store"
    );
    assert_eq!(jit_rsp, RSP0, "JIT advanced RSP past a faulting pop store");
}

/// SSE2 packed saturating add/sub (byte + word). Values chosen to hit both
/// the signed clamps (INT_MIN/INT_MAX per lane) and the unsigned clamps (0 / 2^n-1).
#[test]
fn sse2_sat_addsub_match_interp() {
    jit_eq_interp(
        |a| {
            a.paddsb(xmm2, xmm3).unwrap();
            a.paddsw(xmm4, xmm5).unwrap();
            a.paddusb(xmm6, xmm7).unwrap();
            a.paddusw(xmm0, xmm1).unwrap();
            a.psubsb(xmm3, xmm2).unwrap();
            a.psubsw(xmm5, xmm4).unwrap();
            a.psubusb(xmm7, xmm6).unwrap();
            a.psubusw(xmm1, xmm0).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            // Byte lanes: 0x7f+0x7f (signed sat +127), 0x80+0x80 (signed sat -128),
            // 0xff+0x02 (unsigned sat 255), 0x01-0x02 (unsigned sat 0), plus a mix.
            c.xmm[2] = 0x7f7f_8080_0102_03fc_8000_7f01_fefe_0180;
            c.xmm[3] = 0x7f01_8080_ff02_04fd_0180_0180_0203_ff7f;
            // Word lanes: signed/unsigned boundary mix.
            c.xmm[4] = 0x7fff_8000_0001_ffff_1234_8000_7fff_0000;
            c.xmm[5] = 0x7fff_8000_ffff_0001_edcc_8000_0001_8000;
            c.xmm[6] = 0xff00_0102_8080_7f7f_ffff_0000_1234_abcd;
            c.xmm[7] = 0x0102_ff00_8080_0101_0001_ffff_dcba_5432;
            c.xmm[0] = 0xffff_0001_8000_7fff_1000_0fff_ffff_0000;
            c.xmm[1] = 0x0002_ffff_8000_0001_0fff_1000_0001_ffff;
        },
        &[],
    );
}

/// Packed unsigned rounding average `pavgb`/`pavgw` — verifies the `+1`
/// rounding (e.g. (0+1+1)>>1 == 1, (0xff+0xff+1)>>1 == 0xff, no overflow at max).
#[test]
fn sse2_pavg_match_interp() {
    jit_eq_interp(
        |a| {
            a.pavgb(xmm2, xmm3).unwrap();
            a.pavgw(xmm4, xmm5).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[2] = 0x0000_00ff_ff01_0203_8081_fefd_1122_3344;
            c.xmm[3] = 0x0001_00ff_ff02_0304_8182_0102_1123_3345;
            c.xmm[4] = 0x0000_ffff_0001_8000_1234_fffe_7fff_0001;
            c.xmm[5] = 0x0001_ffff_0002_8001_1235_0001_8000_0002;
        },
        &[],
    );
}

/// Signed packs `packsswb` (word->byte) and `packssdw` (dword->word).
/// Pins the x86 lane order (dst's lanes fill the low half, src's the high) and the
/// signed saturation at each narrower lane's INT_MIN/INT_MAX.
#[test]
fn sse2_signed_packs_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "packssdw/packsswb",
            helpers: &[("vpack_helper", 2)],
            oracle: "native.rs::native_pack_signed_upper_half_preserve_vs_clear_match_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.packsswb(xmm2, xmm3).unwrap();
            a.packssdw(xmm4, xmm5).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            // words: +0x7fff -> +127, -0x8000 -> -128, small values pass through.
            c.xmm[2] = 0x7fff_8000_0080_ff80_0001_ffff_007f_ff81;
            c.xmm[3] = 0x00ff_ff01_1234_edcc_007f_ff80_0100_fe00;
            // dwords: +0x7fffffff -> +0x7fff, -0x80000000 -> -0x8000, pass-through.
            c.xmm[4] = 0x7fff_ffff_8000_0000_0000_7fff_ffff_8000;
            c.xmm[5] = 0x0001_2345_ffff_edcb_0000_0001_ffff_ffff;
        },
        &[],
    );
}

/// `pmaddwd` — pairwise signed 16x16 multiply, adjacent products summed into
/// signed dwords. Includes the sole i32-overflowing case (0x8000*0x8000 + 0x8000*0x8000)
/// which must wrap two's-complement to match hardware.
#[test]
fn sse2_pmaddwd_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "pmaddwd",
            helpers: &[("pmaddwd_helper", 1)],
            oracle:
                "isa/sse_memory_forms.rs::sse_memory_forms_match_unicorn (Unicorn, legacy PMADDWD)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.pmaddwd(xmm2, xmm3).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            // dword0 lanes: 0x8000*0x8000 + 0x8000*0x8000 = 0x8000_0000 (overflow/wrap).
            c.xmm[2] = 0x0001_0002_ffff_7fff_8000_8000_8000_8000;
            c.xmm[3] = 0x0003_0004_0002_7fff_8000_8000_8000_8000;
        },
        &[],
    );
}

/// Packed float↔int converts: JIT == interpreter bit-for-bit, including the
/// saturating out-of-range / NaN edges (both legs use the same `as`-cast convention, so
/// they agree even where real hardware would emit the deferred integer-indefinite value —
/// hence this is a JIT-vs-interp check, not a unicorn one). Covers NaN, ±inf, huge
/// magnitudes, negatives, and the round-vs-truncate split.
#[test]
fn cvt_packed_match_interp() {
    jit_eq_interp(
        |a| {
            // f32×4 [NaN, +inf, 3.0e20, -3.0e20] — all out of i32 range / invalid.
            a.mov(rax, 0x7F80_0000_7FC0_0000u64).unwrap(); // NaN, +inf
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rax, 0xE082_3179_6082_3179u64).unwrap(); // 3.0e20, -3.0e20 (approx bits)
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.movdqu(xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.cvtps2dq(xmm1, xmm0).unwrap();
            a.cvttps2dq(xmm2, xmm0).unwrap();

            // f64×2 [NaN, 1.0e300] — both out of i32 range / invalid.
            a.mov(rax, 0x7FF8_0000_0000_0000u64).unwrap(); // NaN
            a.mov(qword_ptr(SCRATCH + 16), rax).unwrap();
            a.mov(rax, 0x7E37_E43C_8800_759Cu64).unwrap(); // 1.0e300
            a.mov(qword_ptr(SCRATCH + 24), rax).unwrap();
            a.movdqu(xmm3, xmmword_ptr(SCRATCH + 16)).unwrap();
            a.cvtpd2dq(xmm4, xmm3).unwrap();
            a.cvttpd2dq(xmm5, xmm3).unwrap();

            // In-range round-vs-truncate + widen/narrow round-trip for good measure.
            a.mov(rax, 0xC020_0000_3FC0_0000u64).unwrap(); // f32 [1.5, -2.5]
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rax, 0x0000_0000_0000_0000u64).unwrap();
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.movdqu(xmm6, xmmword_ptr(SCRATCH)).unwrap();
            a.cvtps2pd(xmm7, xmm6).unwrap();
            a.cvtpd2ps(xmm8, xmm7).unwrap();
            a.cvtdq2pd(xmm9, xmm1).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// JIT == interpreter for register-count packed shifts `psll/psrl/psra {w,d,q} xmm, xmm`
/// (the native JIT path). Same coverage as the differential test — logical L/R, arith R,
/// over-shift across word/dword/qword — asserting the native JIT lowering equals the
/// (helper-backed) interpreter bit-for-bit.
#[test]
fn shift_reg_count_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0x8899_AABB_1122_3344u64).unwrap();
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rax, 0xF000_0001_0000_0010u64).unwrap();
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.movdqu(xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.mov(rax, 3u64).unwrap();
            a.movq(xmm1, rax).unwrap();
            a.movdqa(xmm2, xmm0).unwrap();
            a.pslld(xmm2, xmm1).unwrap();
            a.movdqa(xmm3, xmm0).unwrap();
            a.psrld(xmm3, xmm1).unwrap();
            a.movdqa(xmm4, xmm0).unwrap();
            a.psrad(xmm4, xmm1).unwrap();
            a.movdqa(xmm5, xmm0).unwrap();
            a.psllw(xmm5, xmm1).unwrap();
            a.movdqa(xmm6, xmm0).unwrap();
            a.psrlq(xmm6, xmm1).unwrap();
            a.mov(rax, 40u64).unwrap();
            a.movq(xmm1, rax).unwrap();
            a.movdqa(xmm7, xmm0).unwrap();
            a.psrld(xmm7, xmm1).unwrap();
            a.movdqa(xmm8, xmm0).unwrap();
            a.psrad(xmm8, xmm1).unwrap();
            a.movdqa(xmm9, xmm0).unwrap();
            a.psllw(xmm9, xmm1).unwrap();
            a.mov(rax, 100u64).unwrap();
            a.movq(xmm1, rax).unwrap();
            a.movdqa(xmm10, xmm0).unwrap();
            a.psrlq(xmm10, xmm1).unwrap();
            a.movdqa(xmm11, xmm0).unwrap();
            a.psraw(xmm11, xmm1).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// Upper-bits (bits 255:128) handling for register-count shifts: the legacy-SSE
/// form preserves the destination's stale YMM upper, the VEX.128 form clears it. Asserts
/// the native JIT lowering matches the interpreter for BOTH (seeded stale upper).
#[test]
fn shift_reg_upper_bits_match_interp() {
    jit_eq_interp(
        |a| {
            a.pslld(xmm0, xmm1).unwrap(); // SSE: preserve ymm_hi[0]
            a.vpslld(xmm3, xmm0, xmm1).unwrap(); // VEX.128: zero ymm_hi[3]
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x0000_0004_0000_0003_0000_0002_0000_0001;
            s.xmm[1] = 2;
            s.ymm_hi[0] = 0x0000_DEAD_BEEF_CAFE; // SSE dst upper — must survive
            s.ymm_hi[3] = 0x0000_1234_5678_9ABC; // VEX dst upper — must clear
        },
        &[],
    );
}

/// MOVMSKPS / MOVMSKPD: JIT == interpreter for the sign-mask extraction,
/// including the reported `movmskpd %xmm0,%esi` encoding and mixed sign patterns.
#[test]
fn movmsk_ps_pd_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, 0xBFF0_0000_0000_0000u64).unwrap(); // f64 [-1,-1]
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.movdqu(xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.movmskpd(esi, xmm0).unwrap();

            a.mov(rax, 0x4000_0000_0000_0000u64).unwrap(); // +2.0
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rax, 0xC008_0000_0000_0000u64).unwrap(); // -3.0
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.movdqu(xmm1, xmmword_ptr(SCRATCH)).unwrap();
            a.movmskpd(edi, xmm1).unwrap();

            a.mov(rax, 0x4000_0000_BF80_0000u64).unwrap(); // f32 -1,+2
            a.mov(qword_ptr(SCRATCH), rax).unwrap();
            a.mov(rax, 0x4080_0000_C040_0000u64).unwrap(); // -3,+4
            a.mov(qword_ptr(SCRATCH + 8), rax).unwrap();
            a.movdqu(xmm2, xmmword_ptr(SCRATCH)).unwrap();
            a.movmskps(eax, xmm2).unwrap();
            a.hlt().unwrap();
        },
        |_| {},
        &[],
    );
}

/// Integer unpack/pack with a 128-bit memory source 2 — the JIT `_m` emit paths
/// (`emit_v_unpack_low_m` inline shuffle, `emit_v_pack_wide_m` via the `vpack_mem` helper)
/// must match the interpreter. Covers the legacy in-place forms and the VEX.128 forms
/// (with upper-zeroing) including the reported blocker `vpunpckldq [mem], xmm0, xmm0`.
#[test]
fn unpack_pack_mem_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "packssdw/vpackssdw",
            helpers: &[("vpack_mem_helper", 2)],
            oracle: "native.rs::native_pack_signed_upper_half_preserve_vs_clear_match_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm2).unwrap(); // stage src2 in memory
            a.punpckldq(xmm0, xmmword_ptr(rax)).unwrap();
            a.punpckhbw(xmm1, xmmword_ptr(rax)).unwrap();
            a.packssdw(xmm3, xmmword_ptr(rax)).unwrap();
            a.vpunpckldq(xmm4, xmm4, xmmword_ptr(rax)).unwrap(); // blocker shape
            a.vpunpckhwd(xmm5, xmm6, xmmword_ptr(rax)).unwrap(); // non-destructive
            a.vpackssdw(xmm7, xmm6, xmmword_ptr(rax)).unwrap();
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
            s.xmm[1] = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
            s.xmm[2] = 0x1F1E_1D1C_1B1A_1918_1716_1514_1312_1110; // the memory operand
            s.xmm[3] = 0x0001_0002_FFFF_FFFE_7FFF_FFFF_8000_0000;
            s.xmm[4] = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
            s.xmm[6] = 0x0001_0002_FFFF_FFFE_7FFF_FFFF_8000_0000;
        },
        &[],
    );
}

/// SSE3 lane-combining packed float `h{add,sub}p`/`addsubp` — the JIT paths
/// (`emit_v_h_float` via the `vhfloat` helper, `emit_v_h_float_m` via `vhfloat_mem`) must
/// match the interpreter, register and 128-bit memory source, both precisions and the
/// VEX.128 forms (with upper-zeroing) including the blocker `vhaddpd xmm0, xmm0, xmm0`.
#[test]
fn hadd_addsub_mem_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "haddpd/hsubps/vaddsubpd/vaddsubps/vhaddpd",
            helpers: &[("vhfloat_helper", 2), ("vhfloat_mem_helper", 3)],
            oracle: "native.rs::native_hadd_addsub_ymm_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap(); // f64 src2 in memory
            a.movdqa(xmm4, xmm0).unwrap();
            a.haddpd(xmm4, xmmword_ptr(rax)).unwrap();
            a.vaddsubpd(xmm5, xmm0, xmmword_ptr(rax)).unwrap(); // VEX mem form

            a.movdqu(xmmword_ptr(rax), xmm3).unwrap(); // f32 src2 in memory
            a.movdqa(xmm6, xmm2).unwrap();
            a.hsubps(xmm6, xmmword_ptr(rax)).unwrap();

            a.vhaddpd(xmm7, xmm0, xmm0).unwrap(); // the blocker (register)
            a.vaddsubps(xmm8, xmm3, xmm2).unwrap(); // VEX register form
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x4004_0000_0000_0000_3FF8_0000_0000_0000; // [1.5, 2.5]
            s.xmm[1] = 0x4034_0000_0000_0000_4024_0000_0000_0000; // [10.0, 20.0]
            s.xmm[2] = 0x4080_0000_4040_0000_4000_0000_3F80_0000; // [1,2,3,4]
            s.xmm[3] = 0x4220_0000_41F0_0000_41A0_0000_4120_0000; // [10,20,30,40]
        },
        &[],
    );
}

/// Non-temporal moves lower like the aligned movdqa/movaps path — the JIT must
/// match the interpreter for the VEX store (`vmovntdq [mem], xmm`, the blocker) and load
/// (`vmovntdqa`, with upper-zeroing) and the legacy `movntdqa` load.
#[test]
fn movnt_moves_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovntdq(xmmword_ptr(rax), xmm1).unwrap(); // the blocker
            a.vmovntps(xmmword_ptr(rax + 16), xmm2).unwrap();
            a.vmovntdqa(xmm4, xmmword_ptr(rax)).unwrap(); // VEX load (upper-zero)
            a.movntdqa(xmm5, xmmword_ptr(rax + 16)).unwrap(); // legacy load
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[1] = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
            s.xmm[2] = 0xF0F1_F2F3_F4F5_F6F7_F8F9_FAFB_FCFD_FEFF;
        },
        &[],
    );
}

/// SSSE3 packed-integer horizontal `ph{add,sub}{w,d,sw}` — the JIT paths
/// (`emit_v_h_int` via the `vhint` helper, `emit_v_h_int_m` via `vhint_mem`) must match
/// the interpreter, register and 128-bit memory source, including the saturating `sw`
/// variants and the VEX.128 forms (upper-zeroing) with the blocker `vphaddd xmm0,xmm0,xmm0`.
#[test]
fn phadd_phsub_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "phaddsw/phsubd/vphaddd/vphaddw/vphsubsw",
            helpers: &[("vhint_helper", 2), ("vhint_mem_helper", 3)],
            oracle: "differential.rs::phadd_phsub_matches_unicorn and phadd_phsub_memory_source_matches_unicorn (legacy SSE; AVX width gap)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap(); // word src2 in memory
            a.movdqa(xmm4, xmm0).unwrap();
            a.phaddsw(xmm4, xmmword_ptr(rax)).unwrap(); // legacy mem, saturating
            a.vphaddw(xmm5, xmm0, xmmword_ptr(rax)).unwrap(); // VEX mem form

            a.movdqu(xmmword_ptr(rax), xmm3).unwrap(); // dword src2 in memory
            a.movdqa(xmm6, xmm2).unwrap();
            a.phsubd(xmm6, xmmword_ptr(rax)).unwrap();

            a.vphaddd(xmm7, xmm0, xmm0).unwrap(); // the blocker (register)
            a.vphsubsw(xmm8, xmm1, xmm0).unwrap(); // VEX register, saturating
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x4000_4000_FFFF_0001_8000_8000_7FFF_7FFF;
            s.xmm[1] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
            s.xmm[2] = 0x7FFF_FFFF_7FFF_FFFF_0000_0002_0000_0003;
            s.xmm[3] = 0x8000_0000_8000_0000_FFFF_FFFF_0000_0005;
        },
        &[],
    );
}

/// One VEX.128 form from each of the round / unpack / addsub / non-temporal / horizontal
/// families, with the destination's upper 128 bits (`ymm_hi`) pre-dirtied so `VZeroUpper` is
/// actively validated: if a JIT emit path forgot to clear bits[255:128], `jit != interp`
/// (the interpreter zeroes them). The op-specific `*_zeroes_ymm_upper` differential tests
/// run the interpreter only; this exercises the JIT side of the same invariant.
#[test]
fn vex128_new_ops_zero_ymm_upper_jit_eq_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vaddsubpd/vphaddw",
            helpers: &[("vhfloat_helper", 1), ("vhint_helper", 1)],
            oracle: "differential.rs::{hadd_hsub_addsub_matches_unicorn,phadd_phsub_matches_unicorn} (legacy SSE; AVX upper-clear oracle gap)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.vroundpd(xmm4, xmm0, 1u32).unwrap(); // floor
            a.vpunpckldq(xmm5, xmm0, xmmword_ptr(rax)).unwrap(); // mem source
            a.vaddsubpd(xmm6, xmm0, xmm1).unwrap();
            a.vmovntdqa(xmm7, xmmword_ptr(rax)).unwrap();
            a.vphaddw(xmm8, xmm0, xmm1).unwrap();
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x4004_0000_0000_0000_3FF8_0000_0000_0000; // [1.5, 2.5]
            s.xmm[1] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
            // Dirty every VEX destination's upper 128 bits so the zeroing is observable.
            for r in 4..=8 {
                s.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// SSE3 duplicating moves + their VEX.128 forms — JIT must match interp across
/// register and memory sources (incl. movddup's m64), with the VEX dsts' ymm_hi dirtied so
/// the upper-zeroing is observable.
#[test]
fn movdup_family_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm0).unwrap();
            a.movddup(xmm1, xmm0).unwrap();
            a.movsldup(xmm2, xmm0).unwrap();
            a.movshdup(xmm3, xmm0).unwrap();
            a.movddup(xmm4, qword_ptr(rax)).unwrap(); // m64
            a.vmovddup(xmm5, xmm0).unwrap(); // VEX reg
            a.vmovsldup(xmm6, xmmword_ptr(rax)).unwrap(); // VEX m128
            a.vmovshdup(xmm7, xmm0).unwrap();
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x3333_3333_2222_2222_1111_1111_0000_0000;
            for r in [5usize, 6, 7] {
                s.ymm_hi[r] = u128::MAX; // VEX dsts must be zeroed
            }
        },
        &[],
    );
}

/// VEX.128 `vmovlhps`/`vmovhlps` — JIT must match interp, including the wild
/// `dst == src2` alias and VEX upper-zeroing (dirty ymm_hi so the zeroing is observable).
#[test]
fn vmovlhps_vmovhlps_match_interp() {
    jit_eq_interp(
        |a| {
            a.vmovlhps(xmm5, xmm0, xmm1).unwrap();
            a.vmovhlps(xmm6, xmm0, xmm1).unwrap();
            a.vmovlhps(xmm0, xmm1, xmm0).unwrap(); // wild shape: dst aliases src2
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x1111_1111_2222_2222_3333_3333_4444_4444;
            s.xmm[1] = 0xAAAA_AAAA_BBBB_BBBB_CCCC_CCCC_DDDD_DDDD;
            for r in [0usize, 5, 6] {
                s.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// VEX.128 `vinsertps` (3-operand) — JIT must match interp, including the m32
/// form, the wild `dst == src2` alias (both sources read before dst is written), and VEX
/// upper-zeroing (dirty ymm_hi so the zeroing is observable). Distinct dwords so the src/dst
/// lane selects and zmask are observable.
#[test]
fn vinsertps_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    jit_eq_interp(
        |a| {
            a.vinsertps(xmm5, xmm0, xmm1, 0x40).unwrap(); // src lane1 → dst lane0, no zero
            a.vinsertps(xmm6, xmm0, xmm1, 0xAA).unwrap(); // src lane2 → dst lane2, zero 1&3
            a.vinsertps(xmm7, xmm2, xmm3, 0x3F).unwrap(); // src lane0 → dst lane3, zero ALL
            a.vinsertps(xmm0, xmm1, xmm0, 0x10).unwrap(); // wild: dst aliases src2
            a.movd(dword_ptr(SCRATCH), xmm4).unwrap(); // stage a dword for the m32 form
            a.vinsertps(xmm8, xmm2, dword_ptr(SCRATCH), 0x18).unwrap(); // m32 → dst lane1
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = f32x4(1.0, 2.0, 3.0, 4.0);
            s.xmm[1] = f32x4(10.0, 20.0, 30.0, 40.0);
            s.xmm[2] = f32x4(5.0, 6.0, 7.0, 8.0);
            s.xmm[3] = f32x4(50.0, 60.0, 70.0, 80.0);
            s.xmm[4] = f32x4(123.0, 0.0, 0.0, 0.0); // dword0 = 123.0 for the m32 load
                                                    // Dirty the upper halves of every dst so VEX.128 zeroing is observable.
            for r in [0usize, 5, 6, 7, 8] {
                s.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// VEX variable blend `vblendvps/pd`/`vpblendvb` with an m128 src2 (a real-guest wall)
/// — JIT must match interp, including the `dst == mask` and `dst == src1` aliases (both
/// read before dst is written) and VEX upper-zeroing (dirty ymm_hi so the zeroing shows).
#[test]
fn vblendv_memory_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(xmmword_ptr(rax), xmm1).unwrap(); // stage src2 in memory
            a.vblendvps(xmm3, xmm0, xmmword_ptr(rax), xmm2).unwrap();
            a.vblendvpd(xmm4, xmm0, xmmword_ptr(rax), xmm2).unwrap();
            a.vpblendvb(xmm5, xmm0, xmmword_ptr(rax), xmm2).unwrap();
            a.vblendvps(xmm2, xmm0, xmmword_ptr(rax), xmm2).unwrap(); // dst == mask alias
            a.vblendvps(xmm0, xmm0, xmmword_ptr(rax), xmm6).unwrap(); // dst == src1 alias
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x4080_0000_4040_0000_4000_0000_3f80_0000; // src1
            s.xmm[1] = 0x4220_0000_41f0_0000_41a0_0000_4120_0000; // src2 (staged to mem)
            s.xmm[2] = 0x8000_0000_0000_0000_ffff_ffff_ffff_ffff; // blend-control mask
            s.xmm[6] = 0x0000_0000_ffff_ffff_8000_0000_0000_0000; // mask for the dst==src1 case
            for r in [0usize, 2, 3, 4, 5] {
                s.ymm_hi[r] = u128::MAX; // observe VEX.128 upper-zeroing
            }
        },
        &[],
    );
}

/// imm8 static blends `blendps`/`blendpd` (SSE, dst==src1) and `vblendps`/
/// `vblendpd` (VEX 3-operand, distinct merge base + upper-zero) — JIT == interp. Includes
/// the m128 src2 form and the wild `dst == src2` VEX alias.
#[test]
fn blend_imm8_match_interp() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.blendps(xmm2, xmm1, 0b1010).unwrap(); // SSE, dwords 1,3 from src2
            a.blendpd(xmm3, xmm1, 0b10).unwrap(); // SSE qword
            a.vblendps(xmm4, xmm0, xmm1, 0b0110).unwrap(); // VEX
            a.vblendpd(xmm5, xmm0, xmm1, 0b01).unwrap();
            a.vblendps(xmm6, xmm0, xmmword_ptr(rax), 0b1001).unwrap(); // VEX m128
            a.vblendps(xmm1, xmm0, xmm1, 0b0011).unwrap(); // wild: dst aliases src2
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = 0x1111_1111_2222_2222_3333_3333_4444_4444;
            s.xmm[1] = 0xAAAA_AAAA_BBBB_BBBB_CCCC_CCCC_DDDD_DDDD;
            s.xmm[2] = s.xmm[0];
            s.xmm[3] = s.xmm[0];
            for r in [4usize, 5, 6] {
                s.ymm_hi[r] = u128::MAX; // observe VEX.128 upper-zeroing
            }
        },
        &[],
    );
}

/// Dot products `dppd` (SSE) and `vdpps`/`vdppd` (VEX 3-operand) — JIT == interp,
/// including m128 src2, the wild `dst == src2` VEX alias, and VEX upper-zeroing.
#[test]
fn dp_match_interp() {
    let f64x2 = |a: f64, b: f64| (a.to_bits() as u128) | ((b.to_bits() as u128) << 64);
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.dppd(xmm2, xmm1, 0x31).unwrap(); // SSE double dot
            a.dppd(xmm3, xmmword_ptr(rax), 0x13).unwrap(); // SSE m128
            a.vdpps(xmm4, xmm0, xmm1, 0x71).unwrap(); // VEX single dot
            a.vdppd(xmm5, xmm0, xmm1, 0x33).unwrap(); // VEX double dot
            a.vdpps(xmm6, xmm0, xmmword_ptr(rax), 0xF1).unwrap(); // VEX m128
            a.vdppd(xmm1, xmm0, xmm1, 0x31).unwrap(); // wild: dst aliases src2
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = f32x4(1.0, 2.0, 3.0, 4.0);
            s.xmm[1] = f64x2(5.0, 7.0);
            s.xmm[2] = f64x2(2.0, 3.0);
            s.xmm[3] = f64x2(2.0, 3.0);
            for r in [4usize, 5, 6] {
                s.ymm_hi[r] = u128::MAX; // observe VEX.128 upper-zeroing
            }
        },
        &[],
    );
}

/// VEX packed sqrt `vsqrtps`/`vsqrtpd` (2-operand) + m128 source — JIT must match
/// interp, incl. `dst == src` aliasing and VEX upper-zeroing (dirty ymm_hi so it's observable).
#[test]
fn vsqrt_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    let f64x2 = |a: f64, b: f64| (a.to_bits() as u128) | ((b.to_bits() as u128) << 64);
    jit_eq_interp(
        |a| {
            a.vsqrtps(xmm5, xmm0).unwrap();
            a.vsqrtpd(xmm6, xmm1).unwrap();
            a.vsqrtps(xmm0, xmm0).unwrap(); // dst == src alias
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm2).unwrap();
            a.vsqrtps(xmm7, xmmword_ptr(rax)).unwrap(); // m128 source
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = f32x4(4.0, 9.0, 16.0, 25.0);
            s.xmm[1] = f64x2(4.0, 9.0);
            s.xmm[2] = f32x4(1.0, 4.0, 9.0, 16.0);
            for r in [0usize, 5, 6, 7] {
                s.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// VEX 3-operand shuffles `vshufps`/`vshufpd` — JIT must match interp, incl. the m128
/// src2 form, the wild `dst == src2` alias (both sources read before dst is written), and VEX
/// upper-zeroing.
#[test]
fn vshuf_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    jit_eq_interp(
        |a| {
            a.vshufps(xmm5, xmm0, xmm1, 0x1Bi32).unwrap();
            a.vshufpd(xmm6, xmm0, xmm1, 0x01i32).unwrap();
            a.vshufps(xmm0, xmm1, xmm0, 0x4Ei32).unwrap(); // wild: dst aliases src2
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.vshufps(xmm7, xmm2, xmmword_ptr(rax), 0xE4i32).unwrap(); // m128 src2
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = f32x4(1.0, 2.0, 3.0, 4.0);
            s.xmm[1] = f32x4(10.0, 20.0, 30.0, 40.0);
            s.xmm[2] = f32x4(5.0, 6.0, 7.0, 8.0);
            for r in [0usize, 5, 6, 7] {
                s.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// Legacy SSE `shufps`/`shufpd xmm, m128, imm8` (`0f c6 08 1b` / `66 0f c6 10 01`,
/// llvm-mc + objdump witnesses) — the memory-source form used to lift to `unsupported_insn`.
/// Both engines are checked against an independently computed reference rather than only
/// against each other, because an unlifted opcode traps identically in interp and JIT and so
/// would slip through a pure parity check: the `ExitKind::Hlt` assertion is what proves the
/// instruction lifted at all.
///
/// Three things it pins:
/// * the imm8 is honoured — four `shufps` selectors (reverse / rotate / identity / broadcast)
///   and all four `shufpd` selectors, over lane values that are distinct per lane AND per
///   register, so a mis-shifted or ignored control byte cannot coincidentally match;
/// * `dst` doubles as the merge base in the legacy 2-operand form, so `a == dst` aliasing is
///   exercised on every instruction here;
/// * legacy SSE PRESERVES ymm bits 255:128 — every destination's `ymm_hi` is pre-dirtied with
///   a per-register sentinel that must survive, which is what a stray `VZeroUpper` on this
///   shared-with-VEX IR op would destroy.
#[test]
fn shuf_mem_src_lifts_and_preserves_ymm_upper() {
    // Reference shuffles, written straight from the SDM rather than reusing the lift's
    // dword-expansion trick, so `shufpd`'s imm expansion is independently validated.
    let shufps_ref = |a: u128, b: u128, imm: u8| -> u128 {
        let mut r = 0u128;
        for i in 0..4u32 {
            let sel = ((imm >> (2 * i)) & 3) as u32;
            let src = if i < 2 { a } else { b };
            r |= ((src >> (sel * 32)) & 0xffff_ffff) << (i * 32);
        }
        r
    };
    let shufpd_ref = |a: u128, b: u128, imm: u8| -> u128 {
        let lo = (a >> (((imm & 1) as u32) * 64)) & (u64::MAX as u128);
        let hi = (b >> ((((imm >> 1) & 1) as u32) * 64)) & (u64::MAX as u128);
        lo | (hi << 64)
    };
    // Distinct dword in every lane of every register: lane `i` of xmm`r` is 0xA0A0_rr0i.
    let seed = |r: u32| -> u128 {
        let lane = |i: u32| (0xA0A0_0000u32 | (r << 8) | i) as u128;
        lane(0) | (lane(1) << 32) | (lane(2) << 64) | (lane(3) << 96)
    };
    let dirty = |r: u32| 0xDEAD_BEEF_0000_0000_0000_0000_0000_0001u128 ^ (r as u128);

    let mut asm = CodeAssembler::new(64).unwrap();
    let a = &mut asm;
    a.mov(rax, SCRATCH).unwrap();
    a.movdqu(xmmword_ptr(rax), xmm1).unwrap(); // [SCRATCH]    = xmm1
    a.movdqu(xmmword_ptr(rax + 16), xmm2).unwrap(); // [SCRATCH+16] = xmm2
                                                    // --- shufps, m128 source, four selectors ---
    a.shufps(xmm3, xmmword_ptr(rax), 0x1Bi32).unwrap(); // reverse
    a.shufps(xmm4, xmmword_ptr(rax + 16), 0xC9i32).unwrap(); // rotate-ish
    a.shufps(xmm5, xmmword_ptr(rax), 0xE4i32).unwrap(); // identity
    a.shufps(xmm6, xmmword_ptr(rax), 0x00i32).unwrap(); // broadcast lane 0
                                                        // --- shufpd, m128 source, all four selectors ---
    a.shufpd(xmm7, xmmword_ptr(rax), 0x1i32).unwrap();
    a.shufpd(xmm8, xmmword_ptr(rax + 16), 0x2i32).unwrap();
    a.shufpd(xmm9, xmmword_ptr(rax), 0x3i32).unwrap();
    a.shufpd(xmm10, xmmword_ptr(rax), 0x0i32).unwrap();
    // --- register form (regression: must still lift and still preserve the upper) ---
    a.shufps(xmm11, xmm1, 0x1Bi32).unwrap();
    a.shufpd(xmm12, xmm2, 0x2i32).unwrap();
    a.hlt().unwrap();
    let code = asm.assemble(CODE).unwrap();

    let mut cpu = CpuSnapshot {
        rip: CODE,
        ..Default::default()
    };
    for r in 1u32..=12 {
        cpu.xmm[r as usize] = seed(r);
        cpu.ymm_hi[r as usize] = dirty(r);
    }
    let input = VectorInput {
        cpu_init: cpu,
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: SCRATCH,
                bytes: vec![0u8; SCRATCH_LEN],
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    };
    // (dst, expected) — `[SCRATCH]` holds xmm1, `[SCRATCH+16]` holds xmm2.
    let want: [(usize, u128); 10] = [
        (3, shufps_ref(seed(3), seed(1), 0x1B)),
        (4, shufps_ref(seed(4), seed(2), 0xC9)),
        (5, shufps_ref(seed(5), seed(1), 0xE4)),
        (6, shufps_ref(seed(6), seed(1), 0x00)),
        (7, shufpd_ref(seed(7), seed(1), 0x1)),
        (8, shufpd_ref(seed(8), seed(2), 0x2)),
        (9, shufpd_ref(seed(9), seed(1), 0x3)),
        (10, shufpd_ref(seed(10), seed(1), 0x0)),
        (11, shufps_ref(seed(11), seed(1), 0x1B)), // register form
        (12, shufpd_ref(seed(12), seed(2), 0x2)),  // register form
    ];
    for (engine, backend) in [
        (
            "interp",
            Box::new(InterpreterBackend) as Box<dyn x86jit_core::Backend>,
        ),
        (
            "jit",
            Box::new(JitBackend::new()) as Box<dyn x86jit_core::Backend>,
        ),
    ] {
        let out = run_with_backend(&input, backend);
        // If `shufps xmm, m128, imm8` were still unlifted this would be UnknownInstruction —
        // and it would be so in BOTH engines, which is why parity alone proves nothing here.
        assert_eq!(
            out.exit,
            ExitKind::Hlt,
            "{engine}: legacy shuf{{ps,pd}} with an m128 source must lift"
        );
        for (r, w) in want {
            assert_eq!(out.cpu.xmm[r], w, "{engine}: xmm{r} shuffle result");
        }
        for r in 1u32..=12 {
            assert_eq!(
                out.cpu.ymm_hi[r as usize],
                dirty(r),
                "{engine}: legacy SSE must PRESERVE ymm{r} bits 255:128"
            );
        }
    }
}

/// SSE + VEX float unpacks (`unpck*ps/pd`, `vunpck*`) — JIT must match interp, incl.
/// the VEX m128 src2 form, the wild `dst == src2` alias, and VEX upper-zeroing.
#[test]
fn vunpck_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    jit_eq_interp(
        |a| {
            a.vunpcklps(xmm5, xmm0, xmm1).unwrap();
            a.vunpckhps(xmm6, xmm0, xmm1).unwrap();
            a.vunpcklpd(xmm7, xmm0, xmm1).unwrap();
            a.vunpckhpd(xmm8, xmm0, xmm1).unwrap();
            a.vunpcklps(xmm0, xmm1, xmm0).unwrap(); // wild: dst aliases src2
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.vunpckhps(xmm9, xmm2, xmmword_ptr(rax)).unwrap(); // m128 src2
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = f32x4(1.0, 2.0, 3.0, 4.0);
            s.xmm[1] = f32x4(10.0, 20.0, 30.0, 40.0);
            s.xmm[2] = f32x4(5.0, 6.0, 7.0, 8.0);
            for r in [0usize, 5, 6, 7, 8, 9] {
                s.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// Reciprocal / reciprocal-sqrt `vrcpss`/`vrsqrtss` (scalar, m32) + `vrcpps`/
/// `vrsqrtps` (packed) — JIT must match interp bit-for-bit on the exact-IEEE lowering
/// (`1.0/x`, `1.0/sqrt(x)`), incl. the m32 memory source, `dst == src` aliasing, and VEX
/// upper-zeroing. (The tolerance-vs-hardware check lives in native.rs; here it's jit==interp.)
#[test]
fn vrcp_rsqrt_match_interp() {
    let f32x4 = |a: f32, b: f32, c: f32, d: f32| {
        (a.to_bits() as u128)
            | ((b.to_bits() as u128) << 32)
            | ((c.to_bits() as u128) << 64)
            | ((d.to_bits() as u128) << 96)
    };
    jit_eq_interp(
        |a| {
            a.vrsqrtss(xmm5, xmm0, xmm1).unwrap(); // scalar, distinct merge base
            a.vrcpss(xmm6, xmm0, xmm1).unwrap();
            a.vrsqrtps(xmm7, xmm2).unwrap(); // packed
            a.vrcpps(xmm8, xmm2).unwrap();
            a.vrcpps(xmm2, xmm2).unwrap(); // dst == src alias
            a.mov(rax, SCRATCH).unwrap();
            a.movd(dword_ptr(rax), xmm3).unwrap(); // stage m32
            a.vrsqrtss(xmm9, xmm0, dword_ptr(rax)).unwrap(); // m32 source
            a.hlt().unwrap();
        },
        |s| {
            s.xmm[0] = f32x4(100.0, 200.0, 300.0, 400.0); // merge base (upper lanes)
            s.xmm[1] = f32x4(4.0, 9.0, 16.0, 25.0); // low = 4.0 → rsqrt 0.5, rcp 0.25
            s.xmm[2] = f32x4(1.0, 4.0, 16.0, 64.0);
            s.xmm[3] = f32x4(9.0, 0.0, 0.0, 0.0); // dword0 = 9.0 for the m32 load
            for r in [2usize, 5, 6, 7, 8, 9] {
                s.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

// ---- Register-survival regression ----
//
// The SIMD lifts below (round, unpack/pack, horizontal float/int, addsub, psadbw,
// non-temporal moves) were only covered by hand-written jit.rs cases that set a
// handful of registers, so a lowering that clobbered an *unrelated* live register
// would leave both the interp and the JIT at the default 0 for that register and
// slip through `compare`. These tests pre-load a FULL sentinel register file — every
// GPR (bar the two the snippet needs for addressing/stack), all 16 XMMs, and every
// ymm_hi — before each op, so any register the JIT writes but the interpreter
// doesn't shows up as a divergence.

/// Pre-load a full sentinel register file (GPRs except RAX/RSP which the snippet
/// needs, all 16 XMMs, all ymm_hi), so any register a JIT lowering clobbers but
/// the interpreter doesn't shows up in `compare` as a divergence.
fn survival_init(s: &mut CpuSnapshot) {
    // Distinct GPR sentinels. Leave RAX (idx 0) for the scratch base and RSP (idx 4)
    // for the stack; the snippet sets RAX itself.
    for i in 0..16 {
        if i == 0 || i == 4 {
            continue;
        }
        s.gpr[i] = 0xC0DE_0000_0000_0000 | (i as u64 * 0x0101_0101_0101);
    }
    // Distinct XMM sentinels + dirty ymm upper.
    for i in 0..16 {
        s.xmm[i] = (0xA5A5_0000_0000_0000_0000_0000_0000_0000u128) | (i as u128);
        s.ymm_hi[i] = 0x5A5A_0000_0000_0000_0000_0000_0000_0000u128 | (i as u128);
    }
    // Put some meaningful-ish packed data in the operand XMMs.
    s.xmm[0] = 0x4004_0000_0000_0000_3FF8_0000_0000_0000;
    s.xmm[1] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
    s.xmm[2] = 0x7FFF_FFFF_7FFF_FFFF_0000_0002_0000_0003;
    s.xmm[3] = 0x8000_0000_8000_0000_FFFF_FFFF_0000_0005;
}

#[test]
fn survival_vround() {
    jit_eq_interp(
        |a| {
            a.vroundpd(xmm5, xmm0, 1u32).unwrap();
            a.vroundss(xmm6, xmm2, xmm3, 0u32).unwrap();
            a.vroundsd(xmm7, xmm2, xmm3, 2u32).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_unpack_pack_mem() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "packssdw/vpackssdw",
            helpers: &[("vpack_mem_helper", 2)],
            oracle: "native.rs::native_pack_signed_upper_half_preserve_vs_clear_match_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.punpckldq(xmm5, xmmword_ptr(rax)).unwrap();
            a.packssdw(xmm6, xmmword_ptr(rax)).unwrap();
            a.vpunpckldq(xmm7, xmm7, xmmword_ptr(rax)).unwrap();
            a.vpackssdw(xmm8, xmm2, xmmword_ptr(rax)).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_hfloat() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "haddpd/vaddsubpd/vhaddpd",
            helpers: &[("vhfloat_helper", 2), ("vhfloat_mem_helper", 1)],
            oracle: "differential.rs::hadd_hsub_addsub_matches_unicorn (legacy SSE); native.rs::native_hadd_addsub_ymm_matches_interp",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.haddpd(xmm5, xmmword_ptr(rax)).unwrap();
            a.vaddsubpd(xmm6, xmm0, xmm1).unwrap();
            a.vhaddpd(xmm7, xmm0, xmm0).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_hint() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "phaddw/vphaddd/vphsubsw",
            helpers: &[("vhint_helper", 2), ("vhint_mem_helper", 1)],
            oracle: "differential.rs::phadd_phsub_matches_unicorn (legacy SSE; AVX width gap)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.phaddw(xmm5, xmmword_ptr(rax)).unwrap();
            a.vphaddd(xmm6, xmm0, xmm0).unwrap();
            a.vphsubsw(xmm7, xmm1, xmm0).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_psadbw() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "psadbw/vpsadbw",
            helpers: &[("vhint_helper", 1), ("vhint_mem_helper", 1)],
            oracle: "differential.rs::psadbw_matches_unicorn and psadbw_memory_source_matches_unicorn (legacy SSE; AVX width gap)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.psadbw(xmm5, xmmword_ptr(rax)).unwrap();
            a.vpsadbw(xmm6, xmm0, xmm1).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_cmpss() {
    // `cmpss` register- and memory-operand forms with a full sentinel register
    // file: a scalar compare must write only the dest's low dword and preserve
    // every unrelated register. Covers an ordered (LT=1) and an unordered/negated
    // (NEQ=4) predicate against both a register and a memory comparand.
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(rax), xmm1).unwrap();
            a.movdqa(xmm5, xmm0).unwrap();
            a.cmpss(xmm5, xmm2, 1u32).unwrap(); // reg, LT
            a.movdqa(xmm6, xmm0).unwrap();
            a.cmpss(xmm6, xmm3, 4u32).unwrap(); // reg, NEQ
            a.movdqa(xmm7, xmm0).unwrap();
            a.cmpss(xmm7, dword_ptr(rax), 1u32).unwrap(); // mem, LT
            a.movdqa(xmm8, xmm0).unwrap();
            a.cmpss(xmm8, dword_ptr(rax), 4u32).unwrap(); // mem, NEQ
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_vcmp() {
    // VEX `vcmp{ss,sd,ps,pd}` (VEX.128 + VEX.256) register- and memory-source forms
    // against a full sentinel register file: the 3-operand compare must write only its
    // destination (zeroing 255:128 for VEX.128, filling it for VEX.256) and preserve
    // every unrelated register. src1 (xmm0/ymm0) and src2 (xmm1/ymm1) are distinct so a
    // dropped `vvvv` shows as a divergence.
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(ymmword_ptr(rax), ymm1).unwrap(); // 32-byte memory src2
                                                        // VEX.128 scalar + packed, register src2.
            a.vcmpss(xmm5, xmm0, xmm1, 1u32).unwrap();
            a.vcmpsd(xmm6, xmm0, xmm1, 4u32).unwrap();
            a.vcmpps(xmm7, xmm0, xmm1, 2u32).unwrap();
            a.vcmppd(xmm8, xmm0, xmm1, 6u32).unwrap();
            // VEX.128, memory src2.
            a.vcmpss(xmm9, xmm0, dword_ptr(rax), 1u32).unwrap();
            a.vcmppd(xmm10, xmm0, xmmword_ptr(rax), 3u32).unwrap();
            // VEX.256, register + 32-byte memory src2.
            a.vcmpps(ymm11, ymm0, ymm1, 0u32).unwrap();
            a.vcmppd(ymm12, ymm0, ymmword_ptr(rax), 5u32).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_addr_reg_variants() {
    // Memory-source forms with the address in a NON-RAX GPR (R11 here), and high
    // XMM/GPR indices, to catch a lowering that trashes the address-holding GPR or a
    // REX-encoded register only under specific operand combos.
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "haddpd/phaddw/psadbw/vaddsubpd/vpackssdw",
            helpers: &[("vhfloat_mem_helper", 2), ("vhint_mem_helper", 2), ("vpack_mem_helper", 1)],
            oracle: "differential.rs::{hadd_addsub_memory_source_matches_unicorn,phadd_phsub_memory_source_matches_unicorn,unpack_pack_memory_source_matches_unicorn} (legacy SSE; AVX width gap)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(r11, SCRATCH).unwrap();
            a.movdqu(xmmword_ptr(r11), xmm9).unwrap();
            a.vpunpckldq(xmm10, xmm11, xmmword_ptr(r11)).unwrap();
            a.vpackssdw(xmm12, xmm13, xmmword_ptr(r11)).unwrap();
            a.haddpd(xmm14, xmmword_ptr(r11)).unwrap();
            a.vaddsubpd(xmm15, xmm9, xmmword_ptr(r11)).unwrap();
            a.phaddw(xmm8, xmmword_ptr(r11)).unwrap();
            a.psadbw(xmm7, xmmword_ptr(r11)).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

#[test]
fn survival_movnt() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovntdq(xmmword_ptr(rax), xmm1).unwrap();
            a.vmovntdqa(xmm5, xmmword_ptr(rax)).unwrap();
            a.movntdqa(xmm6, xmmword_ptr(rax)).unwrap();
            a.hlt().unwrap();
        },
        survival_init,
        &[],
    );
}

/// VEX packed-int sweep: saturating add/sub, rounding average, byte/word
/// min/max, `vpmulhrsw`, and the `vpmaddwd`/`vpmaddubsw` multiply-adds. Every new form is
/// exercised at both widths (VEX.128 xmm — upper 128 must zero — and VEX.256 ymm) with a
/// register src2 and a memory src2, over saturation-edge operands. The upper halves of the
/// xmm-form destinations are dirtied so the VEX.128 255:128 clear is observed.
#[test]
fn avx2_packed_int_sweep_match_interp() {
    // Operands with saturation edges: 0x80/0x7f bytes, 0x8000/0x7fff words.
    const A_LO: u128 = 0x8000_7FFF_0001_FFFF_8080_7F7F_0101_FEFEu128;
    const A_HI: u128 = 0x7FFF_8000_FFFF_0001_00FF_FF00_8001_017Fu128;
    const B_LO: u128 = 0x7FFF_8000_FFFF_0002_017F_8001_00FF_FF01u128;
    const B_HI: u128 = 0x8000_7FFF_0002_FFFE_8080_7F7F_FEFE_0202u128;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vpmaddwd/vpmaddubsw",
            helpers: &[("vpmadd_helper", 5), ("vpmadd_mem_helper", 6)],
            oracle: "native.rs::native_packed_int_sweep_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            // Seed a 32-byte src2 in scratch (ymm1 mirrors it) for the memory forms.
            a.vmovdqu(ymmword_ptr(SCRATCH), ymm1).unwrap();

            // --- saturating add/sub, xmm (reg + mem), dirtied upper ---
            a.vpaddsb(xmm3, xmm0, xmm1).unwrap();
            a.vpaddsw(xmm4, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vpaddusb(xmm5, xmm0, xmm1).unwrap();
            a.vpaddusw(xmm6, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vpsubsb(xmm7, xmm0, xmm1).unwrap();
            a.vpsubsw(xmm8, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vpsubusb(xmm9, xmm0, xmm1).unwrap();
            a.vpsubusw(xmm10, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            // --- avg + min/max, xmm ---
            a.vpavgb(xmm11, xmm0, xmm1).unwrap();
            a.vpavgw(xmm12, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vpmaxsb(xmm13, xmm0, xmm1).unwrap();
            a.vpmaxsw(xmm14, xmm0, xmm1).unwrap();
            a.vpmaxuw(xmm15, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vpminsb(xmm3, xmm0, xmm1).unwrap();
            a.vpminsw(xmm4, xmm0, xmm1).unwrap();
            a.vpminuw(xmm5, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            // --- mulhrsw + multiply-adds, xmm (reg + mem) ---
            a.vpmulhrsw(xmm6, xmm0, xmm1).unwrap();
            a.vpmulhrsw(xmm7, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vpmaddwd(xmm8, xmm0, xmm1).unwrap();
            a.vpmaddwd(xmm9, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            a.vpmaddubsw(xmm10, xmm0, xmm1).unwrap();
            a.vpmaddubsw(xmm11, xmm0, xmmword_ptr(SCRATCH)).unwrap();
            // SSE legacy forms too (pmulhrsw / pmaddubsw share the primitive).
            a.movdqa(xmm12, xmm0).unwrap();
            a.pmulhrsw(xmm12, xmm1).unwrap();
            a.movdqa(xmm13, xmm0).unwrap();
            a.pmaddubsw(xmm13, xmm1).unwrap();

            // --- VEX.256 forms (reg + mem) writing the full ymm ---
            a.vpaddsb(ymm3, ymm0, ymm1).unwrap();
            a.vpaddusw(ymm4, ymm0, ymmword_ptr(SCRATCH)).unwrap();
            a.vpsubsw(ymm5, ymm0, ymm1).unwrap();
            a.vpavgb(ymm6, ymm0, ymmword_ptr(SCRATCH)).unwrap();
            a.vpmaxsb(ymm7, ymm0, ymm1).unwrap();
            a.vpminuw(ymm8, ymm0, ymm1).unwrap();
            a.vpmulhrsw(ymm9, ymm0, ymm1).unwrap();
            a.vpmulhrsw(ymm10, ymm0, ymmword_ptr(SCRATCH)).unwrap();
            a.vpmaddwd(ymm11, ymm0, ymm1).unwrap();
            a.vpmaddwd(ymm12, ymm0, ymmword_ptr(SCRATCH)).unwrap();
            a.vpmaddubsw(ymm13, ymm0, ymm1).unwrap();
            a.vpmaddubsw(ymm14, ymm0, ymmword_ptr(SCRATCH)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = A_LO;
            c.ymm_hi[0] = A_HI;
            c.xmm[1] = B_LO;
            c.ymm_hi[1] = B_HI;
            // Dirty every destination's upper 128 so the VEX.128 255:128 clear is observable.
            for r in 3..16 {
                c.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

// --- VEX blends + permute/shuffle/byte-shift/movdup widened to ymm. ---
// Distinct per-128-bit-lane payloads so a wrong two-half split or a wrong in-lane-vs-
// cross-lane behavior visibly diverges. jit == interp is the check; the correct semantics
// are pinned by the native-oracle tests in native.rs.

const LANE_ASC_LO: u128 = 0x0F0E0D0C_0B0A0908_07060504_03020100;
const LANE_ASC_HI: u128 = 0x1F1E1D1C_1B1A1918_17161514_13121110;
const LANE_PAT_A: u128 = 0xA0A1A2A3_A4A5A6A7_A8A9AAAB_ACADAEAF;
const LANE_PAT_B: u128 = 0xB0B1B2B3_B4B5B6B7_B8B9BABB_BCBDBEBF;

/// imm8 static blends `vblendps`/`vblendpd` on ymm (reg + m256), with dirtied ymm_hi to
/// prove the high 128-bit lane uses the shifted imm bits, not the low lane's.
#[test]
fn avx2_vblend_imm_ymm_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqu(xmmword_ptr(SCRATCH), xmm2).unwrap();
            a.movdqu(xmmword_ptr(SCRATCH + 16), xmm3).unwrap();
            a.vblendps(ymm4, ymm0, ymm1, 0x96).unwrap(); // 8 dword lanes, mixed per half
            a.vblendpd(ymm5, ymm0, ymm1, 0x0B).unwrap(); // 4 qword lanes across halves
            a.vblendps(ymm6, ymm0, ymmword_ptr(SCRATCH), 0x5A).unwrap(); // m256 src2
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            c.xmm[1] = LANE_PAT_A;
            c.ymm_hi[1] = LANE_PAT_B;
            c.xmm[2] = LANE_PAT_A;
            c.xmm[3] = LANE_PAT_B;
            for r in [4, 5, 6] {
                c.ymm_hi[r] = u128::MAX; // prove upper is overwritten, not stale
            }
        },
        &[],
    );
}

/// Variable-mask blends `vblendvps`/`vblendvpd`/`vpblendvb` on ymm (reg + m256): each
/// 128-bit lane blends under its own mask lane.
#[test]
fn avx2_vblendv_ymm_match_interp() {
    // Mask MSBs set in a lane pattern that differs between the low and high 128-bit halves.
    const MASK0: u128 = 0x80008000_00800080_80800000_00808080;
    const MASK1: u128 = 0x00808000_80008000_00008080_80800080;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.movdqu(xmmword_ptr(SCRATCH), xmm2).unwrap();
            a.movdqu(xmmword_ptr(SCRATCH + 16), xmm3).unwrap();
            a.vblendvps(ymm4, ymm0, ymm1, ymm7).unwrap();
            a.vblendvpd(ymm5, ymm0, ymm1, ymm7).unwrap();
            a.vpblendvb(ymm6, ymm0, ymm1, ymm7).unwrap();
            a.vblendvps(ymm8, ymm0, ymmword_ptr(SCRATCH), ymm7).unwrap(); // m256 src2
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            c.xmm[1] = LANE_PAT_A;
            c.ymm_hi[1] = LANE_PAT_B;
            c.xmm[2] = LANE_PAT_A;
            c.xmm[3] = LANE_PAT_B;
            c.xmm[7] = MASK0;
            c.ymm_hi[7] = MASK1;
            for r in [4, 5, 6, 8] {
                c.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// `vpblendw` on ymm: the imm8 applies to each 128-bit lane independently (same 8 bits per
/// lane) — NOT a 16-word global blend.
#[test]
fn avx2_vpblendw_ymm_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpblendw(ymm4, ymm0, ymm1, 0x5A).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            c.xmm[1] = LANE_PAT_A;
            c.ymm_hi[1] = LANE_PAT_B;
            c.ymm_hi[4] = u128::MAX;
        },
        &[],
    );
}

/// `vpshufhw`/`vpshuflw` on ymm: the imm8 word-shuffle applies to the low/high 4 words of
/// EACH 128-bit lane independently (in-lane), copying the other 64-bit half unchanged.
#[test]
fn avx2_vpshufhwlw_ymm_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpshuflw(ymm4, ymm0, 0x1B).unwrap(); // reverse low 4 words per lane
            a.vpshufhw(ymm5, ymm0, 0x1B).unwrap(); // reverse high 4 words per lane
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            for r in [4, 5] {
                c.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// `vpslldq`/`vpsrldq` on ymm: the byte shift is applied PER 128-bit lane independently,
/// NOT a full 256-bit shift (bytes never cross the 128-bit boundary).
#[test]
fn avx2_vbyteshift_ymm_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpslldq(ymm4, ymm0, 3).unwrap();
            a.vpsrldq(ymm5, ymm0, 5).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            for r in [4, 5] {
                c.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// `vpermilps` imm + variable, and `vpermilpd` variable, on ymm: an IN-LANE permute — the
/// control selects within the SAME 128-bit lane, each lane independent.
#[test]
fn avx2_vpermil_ymm_match_interp() {
    // Control vectors: ps dwords use bits[1:0]; pd qwords use bit[1].
    const CTRL_PS0: u128 = 0x00000003_00000002_00000001_00000000;
    const CTRL_PS1: u128 = 0x00000000_00000001_00000002_00000003;
    const CTRL_PD0: u128 = 0x00000000_00000002_00000000_00000000; // low qword bit[1]s
    const CTRL_PD1: u128 = 0x00000002_00000000_00000000_00000002;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpermilps(ymm4, ymm0, 0x1B).unwrap(); // imm reverse dwords per lane
            a.vpermilps(ymm5, ymm0, ymm2).unwrap(); // variable control
            a.vpermilpd(ymm6, ymm0, ymm3).unwrap(); // variable control (pd)
                                                    // imm form (pd): per-128-lane control differs — low = imm[1:0], high = imm[3:2].
            a.vpermilpd(ymm7, ymm0, 0x9).unwrap(); // low lane [01], high lane [10]
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            c.xmm[2] = CTRL_PS0;
            c.ymm_hi[2] = CTRL_PS1;
            c.xmm[3] = CTRL_PD0;
            c.ymm_hi[3] = CTRL_PD1;
            for r in [4, 5, 6, 7] {
                c.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

/// `vpermps` on ymm: a CROSS-LANE gather of 8 dwords by a full index vector — indices reach
/// across the 128-bit boundary (reuses the vpermd primitive).
#[test]
fn avx2_vpermps_ymm_match_interp() {
    // Indices that pull from the opposite 128-bit lane to prove cross-lane behavior.
    const IDX0: u128 = 0x00000004_00000005_00000006_00000007;
    const IDX1: u128 = 0x00000000_00000001_00000002_00000003;
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vpermps(ymm4, ymm2, ymm0).unwrap(); // ymm2 = index, ymm0 = source
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            c.xmm[2] = IDX0;
            c.ymm_hi[2] = IDX1;
            c.ymm_hi[4] = u128::MAX;
        },
        &[],
    );
}

/// `vmovddup`/`vmovshdup`/`vmovsldup` on ymm (reg + mem): duplicate the dword pattern per
/// 128-bit lane.
#[test]
fn avx2_vmovdup_ymm_match_interp() {
    jit_eq_interp_features(
        GuestCpuFeatures::v4(),
        |a| {
            a.vmovddup(ymm4, ymm0).unwrap();
            a.vmovshdup(ymm5, ymm0).unwrap();
            a.vmovsldup(ymm6, ymm0).unwrap();
            a.movdqu(xmmword_ptr(SCRATCH), xmm0).unwrap();
            a.movdqu(xmmword_ptr(SCRATCH + 16), xmm1).unwrap();
            a.vmovddup(ymm7, ymmword_ptr(SCRATCH)).unwrap(); // m256 source
            a.vmovsldup(ymm8, ymmword_ptr(SCRATCH)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[0] = LANE_ASC_LO;
            c.ymm_hi[0] = LANE_ASC_HI;
            c.xmm[1] = LANE_PAT_B;
            for r in [4, 5, 6, 7, 8] {
                c.ymm_hi[r] = u128::MAX;
            }
        },
        &[],
    );
}

// ---- VEX v3 converts + movmsk/test/round/dpps ymm + horizontal/sign ymm ----

const VEX256_A_LO: u128 = 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100;
const VEX256_A_HI: u128 = 0xFF00_FF00_1234_5678_9ABC_DEF0_0011_2233;
const VEX256_B_LO: u128 = 0x8081_8283_8485_8687_0102_0304_0506_0708;
const VEX256_B_HI: u128 = 0x1112_1314_1516_1718_8898_A8B8_C8D8_E8F8;

fn vex256_init(c: &mut CpuSnapshot) {
    c.xmm[0] = VEX256_A_LO;
    c.ymm_hi[0] = VEX256_A_HI;
    c.xmm[1] = VEX256_B_LO;
    c.ymm_hi[1] = VEX256_B_HI;
    c.xmm[2] = VEX256_A_HI;
    c.ymm_hi[2] = VEX256_A_LO;
}

/// VEX.256 horizontal integer + sign ops widened per 128-bit lane.
#[test]
fn vex256_horizontal_sign_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vphaddd/vphaddsw/vphaddw/vphsubd/vphsubsw/vphsubw/vpsadbw",
            helpers: &[("vhint_helper", 7)],
            oracle: "GAP: no independent oracle for 256-bit horizontal integer ops/SAD; native_psign_matches_interp covers VPSIGN only",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.vphaddw(ymm3, ymm0, ymm1).unwrap();
            a.vphaddd(ymm4, ymm0, ymm1).unwrap();
            a.vphaddsw(ymm5, ymm0, ymm1).unwrap();
            a.vphsubw(ymm6, ymm0, ymm1).unwrap();
            a.vphsubd(ymm7, ymm0, ymm1).unwrap();
            a.vphsubsw(ymm8, ymm0, ymm1).unwrap();
            a.vpsadbw(ymm9, ymm0, ymm1).unwrap();
            a.vpsignb(ymm10, ymm0, ymm1).unwrap();
            a.vpsignw(ymm11, ymm0, ymm1).unwrap();
            a.vpsignd(ymm12, ymm0, ymm1).unwrap();
            a.hlt().unwrap();
        },
        vex256_init,
        &[],
    );
}

/// VEX.256 horizontal/sign with a 256-bit memory source (in-place pre-copy path).
#[test]
fn vex256_horizontal_mem_src_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vphaddd",
            helpers: &[("vhint_mem_helper", 1)],
            oracle: "GAP: no independent oracle for VPHADDD ymm memory source; native_psign_matches_interp covers VPSIGN only",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.vmovdqu(ymmword_ptr(SCRATCH), ymm1).unwrap();
            a.mov(rax, SCRATCH).unwrap();
            a.vphaddd(ymm3, ymm0, ymmword_ptr(rax)).unwrap();
            a.vpsignb(ymm4, ymm0, ymmword_ptr(rax)).unwrap();
            a.hlt().unwrap();
        },
        vex256_init,
        &[],
    );
}

/// VEX.256 vmovmskps/pd (8/4-bit mask) + vtestps/pd flags (xmm and ymm).
/// The mask GPRs and flags are part of the compared CPU state.
#[test]
fn vex256_movmsk_and_test_match_interp() {
    jit_eq_interp(
        |a| {
            a.vmovmskps(eax, ymm0).unwrap(); // 8-bit mask
            a.vmovmskpd(ebx, ymm0).unwrap(); // 4-bit mask
            a.vmovmskps(ecx, xmm2).unwrap(); // 4-bit mask (xmm)
            a.vtestps(ymm0, ymm2).unwrap(); // sets ZF/CF from sign bits
            a.setz(dl).unwrap();
            a.setc(sil).unwrap();
            a.vtestpd(xmm0, xmm2).unwrap();
            a.setz(dil).unwrap();
            a.setc(bpl).unwrap();
            a.hlt().unwrap();
        },
        vex256_init,
        &[],
    );
}

/// VEX.256 vroundps/pd and vdpps (xmm + ymm), per-128-bit lane.
#[test]
fn vex256_round_and_dpps_match_interp() {
    // Float lanes: a mix of fractional values so rounding modes are observable.
    let flo = 0x40490FDB_C0490FDB_3FC00000_BF800000u128; // 3.14, -3.14, 1.5, -1.0 (f32)
    let fhi = 0x41200000_C1200000_40A00000_C0A00000u128;
    jit_eq_interp(
        move |a| {
            a.vroundps(ymm3, ymm0, 0).unwrap(); // round to nearest
            a.vroundps(ymm4, ymm0, 1).unwrap(); // floor
            a.vroundpd(ymm5, ymm0, 2).unwrap(); // ceil
            a.vroundps(xmm6, xmm0, 3).unwrap(); // truncate (xmm)
            a.vdpps(ymm7, ymm0, ymm1, 0xFF).unwrap(); // full dot product, both lanes
            a.vdpps(xmm8, xmm0, xmm1, 0x71).unwrap(); // partial mask (xmm)
            a.hlt().unwrap();
        },
        move |c| {
            c.xmm[0] = flo;
            c.ymm_hi[0] = fhi;
            c.xmm[1] = fhi;
            c.ymm_hi[1] = flo;
        },
        &[],
    );
}

/// VEX.256 width-changing float converts.
#[test]
fn vex256_width_converts_match_interp() {
    let ints = 0x0000_0005_FFFF_FFFE_0000_0002_FFFF_FFFFu128; // i32 lanes
    let f32s = 0x40490FDB_C0490FDB_3FC00000_BF800000u128;
    let f64lo = 0x400921FB54442D18_3FF0000000000000u128; // pi, 1.0
    let f64hi = 0xC00921FB54442D18_4000000000000000u128; // -pi, 2.0
    jit_eq_interp(
        move |a| {
            a.vcvtdq2pd(ymm3, xmm0).unwrap(); // i32x4 (128) -> f64x4 (256)
            a.vcvtps2pd(ymm4, xmm1).unwrap(); // f32x4 (128) -> f64x4 (256)
            a.vcvtpd2ps(xmm5, ymm2).unwrap(); // f64x4 (256) -> f32x4 (128)
            a.vcvtpd2dq(xmm6, ymm2).unwrap(); // f64x4 (256) -> i32x4 (128)
            a.vcvttpd2dq(xmm7, ymm2).unwrap();
            a.hlt().unwrap();
        },
        move |c| {
            c.xmm[0] = ints;
            c.xmm[1] = f32s;
            c.xmm[2] = f64lo;
            c.ymm_hi[2] = f64hi;
        },
        &[],
    );
}

/// VEX.256 width-changing converts with memory sources (widening m128, narrowing m256).
#[test]
fn vex256_width_converts_mem_match_interp() {
    let ints = 0x0000_0005_FFFF_FFFE_0000_0002_FFFF_FFFFu128;
    let f64lo = 0x400921FB54442D18_3FF0000000000000u128;
    let f64hi = 0xC00921FB54442D18_4000000000000000u128;
    jit_eq_interp(
        move |a| {
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(xmmword_ptr(rax), xmm0).unwrap(); // 128-bit int source
            a.vcvtdq2pd(ymm3, xmmword_ptr(rax)).unwrap();
            a.vmovdqu(ymmword_ptr(rax + 32), ymm2).unwrap(); // 256-bit f64 source
            a.vcvtpd2ps(xmm4, ymmword_ptr(rax + 32)).unwrap();
            a.hlt().unwrap();
        },
        move |c| {
            c.xmm[0] = ints;
            c.xmm[2] = f64lo;
            c.ymm_hi[2] = f64hi;
        },
        &[],
    );
}

/// F16C half<->single converts.
#[test]
fn f16c_converts_match_interp() {
    // Packed binary16 values: 1.0 (0x3C00), 2.0 (0x4000), -1.5 (0xBE00), 0.5 (0x3800),
    // inf (0x7C00), a subnormal (0x0001), max normal (0x7BFF), 0 (0x0000).
    let halves = 0x0000_7BFF_0001_7C00_3800_BE00_4000_3C00u128;
    let f32s = 0x40490FDB_C0490FDB_3FC00000_BF800000u128;
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "vcvtph2ps/vcvtps2ph",
            helpers: &[("cvtph2ps_helper", 2), ("cvtps2ph_helper", 3)],
            oracle: "native.rs::native_f16c_converts_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        move |a| {
            a.vcvtph2ps(xmm3, xmm0).unwrap(); // 4 halves (low 64) -> f32x4 (xmm)
            a.vcvtph2ps(ymm4, xmm0).unwrap(); // 8 halves (128) -> f32x8 (ymm)
            a.vcvtps2ph(xmm5, xmm1, 0).unwrap(); // f32x4 -> 4 halves, round nearest
            a.vcvtps2ph(xmm6, ymm2, 0).unwrap(); // f32x8 (ymm) -> 8 halves
            a.vcvtps2ph(xmm7, xmm1, 3).unwrap(); // round toward zero
            a.hlt().unwrap();
        },
        move |c| {
            c.xmm[0] = halves;
            c.xmm[1] = f32s;
            c.xmm[2] = f32s;
            c.ymm_hi[2] = f32s;
        },
        &[],
    );
}

/// SSE4.1/VEX specialists: phminposuw, mpsadbw (xmm + ymm).
#[test]
fn sse41_avx_specialists_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "mpsadbw/phminposuw/vmpsadbw/vphminposuw",
            helpers: &[("mpsadbw_helper", 7), ("phminposuw_helper", 2)],
            oracle: "native.rs::native_specialists_and_test_matches_interp (x86-64 Linux, CPUID-gated; related forms, not exhaustive)",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.phminposuw(xmm3, xmm0).unwrap();
            a.vphminposuw(xmm4, xmm0).unwrap();
            a.mpsadbw(xmm5, xmm1, 5).unwrap(); // in-place SSE (dst=src1)
            a.vmpsadbw(xmm6, xmm0, xmm1, 3).unwrap();
            a.vmpsadbw(ymm7, ymm0, ymm1, 0b101_010).unwrap(); // per-lane imm
                                                              // Memory src2 (staged in scratch; dst != src1, so it loads into dst first).
            a.mov(rax, SCRATCH).unwrap();
            a.vmovdqu(ymmword_ptr(rax), ymm1).unwrap();
            a.vmpsadbw(xmm8, xmm0, xmmword_ptr(rax), 3).unwrap();
            a.vmpsadbw(ymm9, ymm0, ymmword_ptr(rax), 0b101_010).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            vex256_init(c);
            c.ymm_hi[8] = u128::MAX; // observe VEX.128 upper-clear on the xmm mem form
        },
        &[],
    );
}

/// REX.W (64-bit) explicit-length string compares pcmpestri64/pcmpestrm64.
#[test]
fn pcmpestr64_match_interp() {
    jit_shared_helpers_eq_interp(
        SharedSemantics {
            ops: "pcmpestri64/pcmpestrm64",
            helpers: &[("pcmpstr_helper", 1), ("pcmpstrm_helper", 1)],
            oracle: "GAP: native_pcmpstr_fuzz_matches_interp covers 32-bit lengths; no independent 64-bit-length witness",
        },
        GuestCpuFeatures::default(),
        |a| {
            a.mov(rax, 6u64).unwrap(); // src1 length
            a.mov(rdx, 5u64).unwrap(); // src2 length
            a.pcmpestri64(xmm0, xmm1, 0x0C).unwrap(); // equal-ordered, index -> ecx
            a.mov(r8d, ecx).unwrap();
            a.pcmpestrm64(xmm0, xmm1, 0x0C).unwrap(); // -> xmm0 mask
            a.hlt().unwrap();
        },
        vex256_init,
        &[],
    );
}

/// VEX `vextract{f,i}128 [mem], ymm, imm8` — the memory-destination
/// form. A real guest's AVX float-fill loop stores 32 bytes as a `vmovups` low half
/// plus `vextractf128 $1, %ymm1, -0x50(%rdx)` high half, and that encoding used to lift to
/// `unsupported_insn`. Covers imm8 0 and 1 for both mnemonics, memory and register dst, and
/// asserts the extracted halves absolutely (not just JIT == interp).
#[test]
fn vextract128_mem_dst_match_interp() {
    // Encoding witness (llvm-mc --assemble -show-encoding --triple=x86_64):
    //   vextractf128 $1, %ymm1, -0x50(%rdx) -> c4 e3 7d 19 4a b0 01   <- the faulting bytes
    //   vextractf128 $0, %ymm1, -0x50(%rdx) -> c4 e3 7d 19 4a b0 00
    //   vextracti128 $1, %ymm1, -0x50(%rdx) -> c4 e3 7d 39 4a b0 01
    //   vextracti128 $0, %ymm1, -0x50(%rdx) -> c4 e3 7d 39 4a b0 00
    let mut witness = CodeAssembler::new(64).unwrap();
    witness
        .vextractf128(xmmword_ptr(rdx - 0x50), ymm1, 1)
        .unwrap();
    witness
        .vextractf128(xmmword_ptr(rdx - 0x50), ymm1, 0)
        .unwrap();
    witness
        .vextracti128(xmmword_ptr(rdx - 0x50), ymm1, 1)
        .unwrap();
    witness
        .vextracti128(xmmword_ptr(rdx - 0x50), ymm1, 0)
        .unwrap();
    assert_eq!(
        witness.assemble(CODE).unwrap(),
        vec![
            0xc4, 0xe3, 0x7d, 0x19, 0x4a, 0xb0, 0x01, //
            0xc4, 0xe3, 0x7d, 0x19, 0x4a, 0xb0, 0x00, //
            0xc4, 0xe3, 0x7d, 0x39, 0x4a, 0xb0, 0x01, //
            0xc4, 0xe3, 0x7d, 0x39, 0x4a, 0xb0, 0x00,
        ],
        "encoding drifted from the llvm-mc witness"
    );

    let build = |a: &mut CodeAssembler| {
        // Seed 32 distinct bytes at SCRATCH and load them into ymm1.
        for i in 0..4u64 {
            a.mov(rax, 0x0807_0605_0403_0201u64.wrapping_mul(i + 1))
                .unwrap();
            a.mov(qword_ptr(SCRATCH + i * 8), rax).unwrap();
        }
        a.vmovdqu(ymm1, ymmword_ptr(SCRATCH)).unwrap();
        // Memory destination, both mnemonics, both imm8 values. `rdx`-relative with a
        // negative displacement mirrors the real guest's shape (`-0x50(%rdx)`).
        a.mov(rdx, SCRATCH + 0x100).unwrap();
        a.vextractf128(xmmword_ptr(rdx - 0x50), ymm1, 0).unwrap(); // SCRATCH+0xB0
        a.vextractf128(xmmword_ptr(rdx - 0x40), ymm1, 1).unwrap(); // SCRATCH+0xC0
        a.vextracti128(xmmword_ptr(rdx - 0x30), ymm1, 0).unwrap(); // SCRATCH+0xD0
        a.vextracti128(xmmword_ptr(rdx - 0x20), ymm1, 1).unwrap(); // SCRATCH+0xE0

        // Register destination still works (VEX.128 clears bits 255:128 of the dst).
        a.vextractf128(xmm2, ymm1, 1).unwrap();
        a.vextracti128(xmm3, ymm1, 0).unwrap();
        a.hlt().unwrap();
    };
    jit_eq_interp(
        build,
        |c| {
            c.ymm_hi[2] = u128::MAX; // observe the VEX upper-clear on the register form
            c.ymm_hi[3] = u128::MAX;
        },
        &[],
    );

    // Absolute correctness: the stored halves must be ymm1's low/high 128 bits.
    let mut asm = CodeAssembler::new(64).unwrap();
    build(&mut asm);
    let code = asm.assemble(CODE).unwrap();
    let input = VectorInput {
        cpu_init: CpuSnapshot {
            rip: CODE,
            ..Default::default()
        },
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: SCRATCH,
                bytes: vec![0u8; SCRATCH_LEN],
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    };
    let out = run_with_backend(&input, Box::new(InterpreterBackend));
    let s = out.mem.iter().find(|c| c.addr == SCRATCH).unwrap();
    let qw = |off: usize| u64::from_le_bytes(s.bytes[off..off + 8].try_into().unwrap());
    let lo = [qw(0), qw(8)];
    let hi = [qw(16), qw(24)];
    assert_eq!(
        [qw(0xB0), qw(0xB8)],
        lo,
        "vextractf128 imm8=0 stored lane 0"
    );
    assert_eq!(
        [qw(0xC0), qw(0xC8)],
        hi,
        "vextractf128 imm8=1 stored lane 1"
    );
    assert_eq!(
        [qw(0xD0), qw(0xD8)],
        lo,
        "vextracti128 imm8=0 stored lane 0"
    );
    assert_eq!(
        [qw(0xE0), qw(0xE8)],
        hi,
        "vextracti128 imm8=1 stored lane 1"
    );
}

/// Two forms that used to be lifted as something they are not.
///
/// A wrong lift is worse than a missing one. The guest keeps running with corrupted
/// state instead of stopping somewhere a person can look at, and no differential test
/// catches it, because both tiers share the lift and therefore share the mistake.
/// Until each is representable, both must trap.
#[test]
fn wrong_lifts_trap_rather_than_computing_something_else() {
    let trapped = |build: &dyn Fn(&mut CodeAssembler), what: &str| {
        let mut asm = CodeAssembler::new(64).unwrap();
        build(&mut asm);
        asm.hlt().unwrap();
        let code = asm.assemble(CODE).unwrap();
        let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(InterpreterBackend));
        vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &code).unwrap();
        // A block now ends before an unliftable instruction and runs its valid prefix
        // (xj-obx.6), so follow the blocks to the instruction itself: lifting there
        // must report Unsupported rather than produce IR.
        let mut at = CODE;
        loop {
            match lift_block(vm.memory(), FetchAddr::flat(at), CpuMode::Long64) {
                Err(LiftError::Unsupported { .. }) => break,
                Ok(block) if block.guest_len > 0 && at < CODE + code.len() as u64 => {
                    at += block.guest_len as u64;
                }
                other => panic!("{what} must trap, got {other:?}"),
            }
        }
    };

    // `lock adc [mem], reg` — carry-dependent, so there is no single-op atomic form and
    // the IR cannot express the CAS loop yet. It used to fall through to a plain
    // load/compute/store: a guest using this encoding to make a multi-word counter
    // atomic silently lost updates under contention.
    trapped(
        &|a| {
            a.mov(rax, 0x1000u64).unwrap();
            a.lock().adc(qword_ptr(rax), rbx).unwrap();
        },
        "lock adc",
    );
    trapped(
        &|a| {
            a.mov(rax, 0x1000u64).unwrap();
            a.lock().sbb(qword_ptr(rax), rbx).unwrap();
        },
        "lock sbb",
    );

    // Masked EVEX `vmovss`/`vmovsd`: the lift consulted neither the writemask nor the
    // zeroing bit, so it wrote elements the mask excludes and could fault on an address
    // hardware would never touch.
    //
    // Raw bytes, not the assembler: `a.vmovss(xmm0.k1(), ..)` silently encodes VEX and
    // drops the mask, so an assembler-built "masked" test would have exercised the
    // unmasked path and passed against the unfixed lifter. Written out, the EVEX is
    // unmistakable — 62 is the EVEX escape, and aaa=001 in P2 is k1.
    let raw = |bytes: &[u8], what: &str| {
        let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(InterpreterBackend));
        vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, bytes).unwrap();
        match lift_block(vm.memory(), FetchAddr::flat(CODE), CpuMode::Long64) {
            Err(LiftError::Unsupported { .. }) => {}
            other => panic!("{what} must trap, got {other:?}"),
        }
    };
    // EVEX.LLIG.F3.0F.W0 10 /r — vmovss xmm0{k1}, dword [rax]
    raw(
        &[0x62, 0xf1, 0x7e, 0x09, 0x10, 0x00, 0xf4],
        "masked vmovss load",
    );
    // EVEX.LLIG.F2.0F.W1 10 /r — vmovsd xmm0{k1}, qword [rax]
    raw(
        &[0x62, 0xf1, 0xff, 0x09, 0x10, 0x00, 0xf4],
        "masked vmovsd load",
    );

    // `vpblendw dst, dst, [mem], imm8` used to load the operand through `dst` and so had
    // to be rejected when `dst` aliased `src1` (`cargo xfuzz --mem --seed 3130` once
    // produced a wrong result with no trap). Since xj-6vd.6 the memory operand is loaded
    // first and passed by value, so the aliased form lifts and computes correctly; its
    // correctness witness is `aliased_vpblendw_vmpsadbw_memory_match_register_and_interpreter`
    // in sse_memory_forms.rs. The non-aliased form must of course still lift.
    {
        let mut asm = CodeAssembler::new(64).unwrap();
        asm.mov(rax, 0x1000u64).unwrap();
        asm.vpblendw(xmm0, xmm2, xmmword_ptr(rax), 0xd9).unwrap();
        asm.hlt().unwrap();
        let code = asm.assemble(CODE).unwrap();
        let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(InterpreterBackend));
        vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &code).unwrap();
        assert!(
            lift_block(vm.memory(), FetchAddr::flat(CODE), CpuMode::Long64).is_ok(),
            "vpblendw with a distinct dst must still lift"
        );
    }
}

/// `lddqu` is an unaligned 128-bit load whose only difference from `movdqu` is a
/// microarchitectural hint about how the halves may be fetched — architecturally it
/// loads the same 16 bytes (SDM Vol 2A, LDDQU). It went unlifted because the coverage
/// probe could not encode a pure-memory operand and filed it as unencodable rather
/// than missing, so CPUID advertised SSE3 while a guest reaching `lddqu` would trap.
///
/// Loads from an unaligned address on purpose: aligned would pass even if the lowering
/// silently required alignment.
#[test]
fn lddqu_loads_like_movdqu() {
    jit_eq_interp(
        |a| {
            a.mov(rax, SCRATCH + 3).unwrap();
            a.lddqu(xmm1, xmmword_ptr(rax)).unwrap();
            a.movdqu(xmm2, xmmword_ptr(rax)).unwrap();
            a.hlt().unwrap();
        },
        |c| {
            c.xmm[1] = 0xdead_beef_dead_beef_dead_beef_dead_beef;
            c.xmm[2] = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        },
        &[],
    );
}

/// The exit's Debug text with the metadata's execution-path witness removed: the
/// witness names the tier that raised the fault, so it differs by design between
/// the interpreter and compiled code, while every other field must agree.
fn without_fault_path(exit: &Exit) -> String {
    let text = format!("{exit:?}");
    let Some(start) = text.find("path: ") else {
        return text;
    };
    let mut depth = 0i32;
    let mut end = text.len();
    for (i, c) in text[start..].char_indices() {
        match c {
            '{' | '(' => depth += 1,
            '}' | ')' if depth == 0 => {
                end = start + i;
                break;
            }
            '}' | ')' => depth -= 1,
            ',' if depth == 0 => {
                end = start + i + 1;
                break;
            }
            _ => {}
        }
    }
    format!("{}{}", &text[..start], text[end..].trim_start())
}
