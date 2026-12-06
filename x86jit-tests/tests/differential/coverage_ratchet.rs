//! Coverage ratchet: the compat map tracks *presence* (does an op lift), but nothing
//! forces a newly-lifted op to have a *correctness* test. This ratchet closes that
//! gap. It asserts:
//!
//! ```text
//! lifted − fuzzer_covered − allowlist == ∅
//! ```
//!
//! i.e. every mnemonic the lifter handles is either exercised by the differential
//! fuzzer menu (`x86jit-tests/src/fuzz.rs`, oracled against Unicorn/native) or
//! explicitly waived in [`ALLOWLIST`] below (covered by a hand-written differential/
//! jit snippet, or intentionally trivial). A brand-new lift that is neither fuzzed
//! nor listed fails this test — the author must add real coverage.
//!
//! The "lifted" set comes from the same probe the compat map uses
//! (`x86jit_tests::compat::lifted_mnemonics`) — it's pure lift, no Unicorn needed —
//! so this test runs unconditionally (no `unicorn` feature gate).

use std::collections::BTreeSet;

use x86jit_tests::compat::lifted_mnemonics;

/// Mnemonics the differential fuzzer menu (`fuzz.rs`) actually emits, as iced
/// `Mnemonic` debug names (`Add`, `Paddb`, …). This is the union of what
/// `gen`/`gen32` assemble across their `emit` arms — hard-coded here because the menu
/// is small and stable, and pinning it makes the ratchet independent of the RNG.
///
/// MUST TRACK `fuzz.rs`: when you add a `FuzzInsn` generator (or a new `emit` arm),
/// add its mnemonic here so the ratchet credits it as fuzzer-covered (and drop the
/// matching [`ALLOWLIST`] entry — that's how coverage ratchets *up*).
const FUZZER_COVERED: &[&str] = &[
    // BinReg / BinImm: add/sub/adc/sbb/and/or/xor/cmp/test.
    "Add",
    "Sub",
    "Adc",
    "Sbb",
    "And",
    "Or",
    "Xor",
    "Cmp",
    "Test",
    // UnReg: inc/dec/neg/not.
    "Inc",
    "Dec",
    "Neg",
    "Not",
    // Mov family (MovImm/MovReg/Load/Store) + Movzx/Movsx.
    "Mov",
    "Movzx",
    "Movsx",
    // Setcc (all 16 condition codes).
    "Sete",
    "Setne",
    "Setb",
    "Setae",
    "Setbe",
    "Seta",
    "Setl",
    "Setge",
    "Setle",
    "Setg",
    "Sets",
    "Setns",
    "Seto",
    "Setno",
    "Setp",
    "Setnp",
    // Cmovcc (all 16 condition codes).
    "Cmove",
    "Cmovne",
    "Cmovb",
    "Cmovae",
    "Cmovbe",
    "Cmova",
    "Cmovl",
    "Cmovge",
    "Cmovle",
    "Cmovg",
    "Cmovs",
    "Cmovns",
    "Cmovo",
    "Cmovno",
    "Cmovp",
    "Cmovnp",
    // Shift/rotate: shl/shr/sar/rol/ror/rcl/rcr + double-shift shld/shrd.
    "Shl",
    "Shr",
    "Sar",
    "Rol",
    "Ror",
    "Rcl",
    "Rcr",
    "Shld",
    "Shrd",
    // Multiply/divide-ish: mul/imul (1-op + 2/3-op) + mulx.
    "Mul",
    "Imul",
    "Mulx",
    // Bit ops: bt/bts/btr/btc + tzcnt/lzcnt + popcnt + bswap.
    "Bt",
    "Bts",
    "Btr",
    "Btc",
    "Tzcnt",
    "Lzcnt",
    "Popcnt",
    "Bswap",
    // BMI1: andn/blsi/blsr/blsmsk + BMI2 shifts shlx/shrx/sarx/rorx.
    "Andn",
    "Blsi",
    "Blsr",
    "Blsmsk",
    "Shlx",
    "Shrx",
    "Sarx",
    "Rorx",
    // SSE2 packed-integer (VBin): padd*/psub*/pand/por/pxor/pandn/pcmp*/punpck*/
    // packuswb/pminub/pmaxub.
    "Paddb",
    "Paddw",
    "Paddd",
    "Paddq",
    "Psubb",
    "Psubw",
    "Psubd",
    "Psubq",
    "Pand",
    "Por",
    "Pxor",
    "Pandn",
    "Pcmpeqb",
    "Pcmpeqw",
    "Pcmpeqd",
    "Pcmpgtb",
    "Pcmpgtw",
    "Pcmpgtd",
    "Punpcklbw",
    "Punpcklwd",
    "Punpckldq",
    "Punpcklqdq",
    "Punpckhbw",
    "Punpckhwd",
    "Punpckhdq",
    "Punpckhqdq",
    "Packuswb",
    "Pminub",
    "Pmaxub",
    // SSE2 saturating add/sub, rounding average, signed packs, pmaddwd (VBin).
    "Paddsb",
    "Paddsw",
    "Paddusb",
    "Paddusw",
    "Psubsb",
    "Psubsw",
    "Psubusb",
    "Psubusw",
    "Pavgb",
    "Pavgw",
    "Packsswb",
    "Packssdw",
    "Pmaddwd",
    // SSE2 packed shifts by imm (VShiftImm): psll/psrl/psra {w,d,q}.
    "Psllw",
    "Pslld",
    "Psllq",
    "Psrlw",
    "Psrld",
    "Psrlq",
    "Psraw",
    "Psrad",
    // Shuffle/mask: pshufd + pmovmskb.
    "Pshufd",
    "Pmovmskb",
    // Legacy SSE memory pairs, aliased VEX blends/SAD and conditional integer
    // moves: fuzz V_VEX emit_mem plus sse_memory_forms differential/boundary tests.
    "Pshufhw",
    "Pshuflw",
    "Sqrtpd",
    "Sqrtps",
    "Sqrtsd",
    "Sqrtss",
    "Mpsadbw",
    // Fuzzer SSE memory pairs plus codegen/jit.rs::pblendw_match_interp (direct
    // compiled lowering). Independent oracle: isa/sse_memory_forms.rs
    // ::sse_memory_forms_match_unicorn (Unicorn, legacy SSE forms).
    "Pblendw",
    "Pmaddubsw",
    "Ptest",
    "Vlddqu",
    "Vpmaskmovd",
    "Vpmaskmovq",
    "Vpblendw",
    "Vmpsadbw",
];

/// Mnemonics that are LIFTED but lack a fuzzer-menu entry. Each entry is covered by a
/// hand-written differential/jit snippet, or needs no fuzzer input (NOPs and hints,
/// `endbr`, explicit traps, pseudo-`Db`/`Dd`/… data directives, …). This waives only
/// fuzzer-menu coverage; codegen::lift_effects audits successful lifts for effects.
///
/// Adding a fuzzer generator for one of these and removing it here is the way to
/// ratchet coverage *up*. A NEW lifted op that is neither fuzzed nor listed here fails
/// this test — add real coverage or, as a last resort, an explicit entry with a
/// reason. Seeded with exactly the current `lifted − fuzzer_covered` set, so the test
/// passes today.
const ALLOWLIST: &[&str] = &[
    // gathers.rs: all VEX widths and element/index sizes, interpreter/block/region,
    // signed VSIB addresses, exact-width faults, progressive masks and restart.
    "Vpgatherdd",
    "Vpgatherqd",
    "Vpgatherdq",
    "Vpgatherqq",
    "Vgatherdps",
    "Vgatherqps",
    "Vgatherdpd",
    "Vgatherqpd",
    // xsave.rs: component layouts, selective/initial state, exact faults, native
    // comparison and all interpreter/block/region save/restore forms.
    "Xgetbv",
    "Xsave",
    "Xsave64",
    "Xrstor",
    "Xrstor64",
    "Xsaveopt",
    "Xsaveopt64",
    "Xsavec",
    "Xsavec64",
    // SSE4A uses manual-derived controls/edge/alias/undefined-policy witnesses in
    // sse4a_adx.rs (sse4a_bitfields_controls_edges_and_undefined_policy and
    // sse4a_streaming_scalar_store_width_and_fault), across both modes and all tiers.
    "Extrq",
    "Insertq",
    "Movntsd",
    "Movntss",
    // Independent unsigned carry chains, partial flags and precise faults:
    // sse4a_adx.rs, adx_single_partial_flags_and_interleaved_chains and
    // adx_memory_fault_recovers_both_carries; native comparison is CPUID-gated.
    "Adcx",
    "Adox",
    // flag_stack.rs: interpreter/block/region flag images, privilege masks,
    // carry-only effects, fault state, same-selector returns and native witnesses.
    "Clc",
    "Stc",
    "Cmc",
    "Pushf",
    "Pushfq",
    "Popf",
    "Popfq",
    "Iret",
    "Iretd",
    "Iretq",
    // X64 scope also exposes these existing forms: jit.rs::extend_and_convert,
    // differential.rs::{cbw_cwde_cdqe_match_unicorn,movsxd_and_cdqe,cqo_sign_fills_rdx}.
    "Cdqe",
    "Cqo",
    "Movsxd",
    // cmpxchg_pair.rs: both tiers, conditional pair writes, preserved flags,
    // fault precision, write notifications, oracle comparisons and mixed-tier contention.
    // Register-only fuzzing cannot validate double-width memory CAS atomicity.
    "Cmpxchg8b",
    "Cmpxchg16b",
    // cmpxchg_pair.rs cmpxchg_accumulator_{memory,register}_* run every operand
    // width, success and failure, accumulator aliases and AH-class destinations on the
    // interpreter, block JIT and a compiled region; cmpxchg_matches_interp compares
    // full state. The register form became liftable with the accumulator fix.
    "Cmpxchg",
    // cpu_source.rs checks both backends: paired TSC/AUX samples, entropy
    // availability, destination widths, flags and exactly-once source calls.
    "Rdtscp",
    "Rdrand",
    "Rdseed",
    "Addpd",
    "Addps",
    "Addsd",
    "Addss",
    // SSE3 lane-combining packed float — hand-written differential
    // (hadd_hsub_addsub_matches_unicorn / vex128_hadd_hsub_addsub / *_mem_*).
    "Addsubpd",
    "Addsubps",
    "Andnpd",
    "Andnps",
    "Andpd",
    "Andps",
    "Bextr",
    // SSE4.1 imm8 static blends — differential blendi_sse_matches_unicorn (SSE ==
    // hardware) + jit blend_imm8_match_interp (jit == interp incl. m128, dst==src2 alias).
    "Blendpd",
    "Blendps",
    "Blendvpd",
    "Blendvps",
    // --- Ops the ratchet could not see until the coverage probe learned to encode a
    // memory operand. None of them is newly lifted; the probe filed every pure-memory
    // and memory-alternative form as `unencodable`, so the whole class was invisible to
    // this test. Each line below says where its coverage actually is, or that it has none.

    // x87 memory-operand arithmetic and the environment/control ops — hand-written
    // differential: x87_body, x87_fldenv_body (x86jit-tests/src/snippets.rs) and the
    // x87 integer-arithmetic tests. `Fstcw`/`Fstenv` are the waiting aliases of the
    // `Fn*` forms and lift through the same path those tests drive.
    "Fiadd",
    // `ficom`/`ficomp` report ONLY through the status-word condition codes
    // C0/C2/C3, and the differential snapshot does not carry the status word — so a
    // fuzzer entry would compare two engines on a value neither of them exposes and
    // report agreement no matter what. Covered instead where the effect is visible:
    // `x87_exception_flags::ficom_sets_the_condition_codes` runs all four relations plus
    // the NaN case against the REAL CPU, reading the codes back through `fnstsw`.
    "Ficom",
    "Ficomp",
    "Fidiv",
    "Fidivr",
    "Fild",
    "Fimul",
    "Fistp",
    "Fisttp",
    "Fisub",
    "Fisubr",
    "Fldcw",
    "Fldenv",
    "Fnstcw",
    "Fnstenv",
    "Fstcw",
    "Fstenv",
    "Fxrstor",
    "Fxrstor64",
    "Fxsave",
    "Fxsave64",
    // lddqu_loads_like_movdqu checks direct compiled lowering on an unaligned source.
    // GAP: no independent semantic oracle; this is a codegen-only waiver.
    "Lddqu",
    // Address arithmetic and byte-swapping loads: covered many times over by the
    // addressing vectors and the movbe tests.
    "Lea",
    "Movbe",
    // 64-bit-half moves. The SSE forms are driven by sse_half_body; the VEX forms share
    // the same lift and are not separately named by a test.
    "Movhpd",
    "Movhps",
    "Movlpd",
    "Movlps",
    "Vmovhpd",
    "Vmovhps",
    "Vmovlpd",
    "Vmovlps",
    // Non-temporal stores/loads — the streaming hint is a no-op in a
    // coherent model, so these lower like their ordinary counterparts, with tests.
    "Movntdq",
    "Movntdqa",
    "Movnti",
    "Movntpd",
    "Movntps",
    "Vmovntdq",
    "Vmovntdqa",
    "Vmovntpd",
    "Vmovntps",
    // Prefetch hints: architecturally no-ops, nothing to compare.
    "Prefetchnta",
    "Prefetcht0",
    "Prefetcht1",
    "Prefetcht2",
    // VEX 128-bit broadcasts. The EVEX family has tests; these VEX forms go
    // through the same lowering but no test names them. A real gap, small.
    "Vbroadcastf128",
    "Vbroadcastf32x4",
    "Vbroadcastf64x2",
    "Vbroadcasti128",
    "Vbroadcasti32x4",
    "Vbroadcasti64x2",
    // Masked vector moves — differential vmaskmovps_wild_bytes and the native leg.
    "Vmaskmovpd",
    "Vmaskmovps",
    // MXCSR storage: tests/isa/mxcsr.rs witnesses legacy/VEX round trips, reserved-bit
    // faults and the fenv round trip on both backends. isa/mxcsr_modes.rs covers
    // RC/FTZ/DAZ arithmetic; sticky flags and #XM delivery remain deferred.
    "Ldmxcsr",
    "Stmxcsr",
    "Vldmxcsr",
    "Vstmxcsr",
    "Bsf",
    "Bsr",
    "Bzhi",
    "Call",
    "Cbw",
    "Cdq",
    "Cld",
    "Cmppd",
    "Cmpps",
    "Cmpsd",
    "Cmpss",
    "Comisd",
    "Comiss",
    "Cpuid",
    "Crc32",
    // packed float↔int converts — hand-written differential
    // cvt_packed_int_float_match_unicorn (interp vs CPU, in-range) + jit
    // cvt_packed_match_interp (jit == interp on NaN/±inf/overflow, where the
    // saturating result is deferred vs x86 integer-indefinite, like scalar cvt).
    "Cvtdq2pd",
    "Cvtdq2ps",
    "Cvtpd2dq",
    "Cvtpd2ps",
    "Cvtps2dq",
    "Cvtps2pd",
    "Cvtsd2si",
    "Cvtsd2ss",
    "Cvtsi2sd",
    "Cvtsi2ss",
    "Cvtss2sd",
    "Cvtss2si",
    "Cvttpd2dq", // packed truncating convert
    "Cvttps2dq", // packed truncating convert
    "Cvttsd2si",
    "Cvttss2si",
    "Cwd",
    "Cwde",
    "Db",
    "Dd",
    // SSE4.1 double-precision dot product — differential dppd_sse_matches_unicorn
    // (SSE == hardware) + jit dp_match_interp (jit == interp via shared dppd helper).
    "Dppd",
    // SSE4.1 single-precision dot product — jit test sse41_dpps_match_interp (jit
    // == interp via shared dpps helper) + native_dpps_matches_interp (bit-exact vs CPU, NaN).
    "Dpps",
    "Div",
    "Divpd",
    "Divps",
    "Divsd",
    "Divss",
    "Dq",
    "Dw",
    "Emms",  // MMX↔x87 bridge; isa/mmx.rs checks that EMMS empties all tags
    "F2xm1", // x87 transcendental
    "Fabs",
    "Fadd",
    "Faddp",
    "Fchs",
    // x87 unit management (fninit/fnclex + the waiting forms finit/fclex): reset the
    // control/status/tag words / clear exception flags — hand-written interpreter test
    // (x86jit-tests/tests/codegen/interpreter.rs), no data operands to fuzz.
    "Fclex",
    "Fcos", // x87 transcendental
    "Fcomi",
    "Fcomip",
    // The fuzz.rs menu has no x87 generators or stack/control setup. Dedicated
    // tests in x87_forms.rs run both backends and, on x86-64 Linux, the native
    // oracle, comparing live ST registers and saved status/tag words.
    // fcmov_all_conditions_and_classes and fcmov_empty_sources_and_destination
    // cover every condition, operand class and stack underflow.
    "Fcmovb",
    "Fcmovbe",
    "Fcmove",
    "Fcmovnb",
    "Fcmovnbe",
    "Fcmovne",
    "Fcmovnu",
    "Fcmovu",
    // fcom_fucom_ftst_and_fxam_classes covers register/memory comparisons,
    // NaN signaling, classification, condition codes, tags and pop counts.
    "Fcom",
    "Fcomp",
    "Fcompp",
    "Fucom",
    "Fucomp",
    "Fucompp",
    "Ftst",
    "Fxam",
    // fsqrt_precision_rounding_and_exceptions,
    // fprem1_nearest_even_quotient_and_exact_remainder and
    // fscale_truncates_and_preserves_extended_precision cover rounding, range
    // exceptions and reduction. new_x87_unmasked_exceptions_commit_per_class_and_defer_mf
    // checks retained/committed results and deferred exceptions for these forms.
    "Fsqrt",
    "Fprem1",
    "Fscale",
    // x87_rest.rs: frndint_exact_rounding_classes_and_precision_independence,
    // fxtract_exact_components_and_special_values, new_x87_stack_faults_and_constant_overflow,
    // and frndint_fxtract_unmasked_exceptions_and_deferred_wait cover exact
    // results, exceptions, stack faults and deferred #MF on every tier/native.
    "Frndint",
    "Fxtract",
    // fld_constants_every_rc_and_pc_without_precision_exception covers all RC/PC
    // combinations; new_x87_stack_faults_and_constant_overflow covers overflow.
    "Fldpi",
    "Fldl2e",
    "Fldl2t",
    "Fldlg2",
    "Fldln2",
    // fist_nonpop_widths_rounding_invalid_and_empty: both widths, RC, IE, C1,
    // empty stack, unmasked suppression and unchanged TOP on every tier/native.
    "Fist",
    // fnop_ffree_and_stack_pointer_rotations: every register and TOP, physical
    // tags/data, wraparound and empty stack. fwait_reports_pending_mf_at_its_own_rip
    // also covers FNOP's implicit wait. FFREEP/FSTPNCE remain deliberately unlifted
    // (the primary-source provenance gap is recorded in deferred.md).
    "Fnop",
    "Ffree",
    "Fincstp",
    "Fdecstp",
    "Fdiv",
    "Fdivp",
    "Fdivr",
    "Fdivrp",
    "Finit", // x87 unit reset — see Fclex/Fnclex/Fninit
    "Fld",
    "Fld1",
    "Fldz",
    "Fmul",
    "Fmulp",
    "Fnclex", // x87 clear exception flags — see Fclex
    "Fninit", // x87 reinit — see Fclex
    "Fnstsw",
    "Fpatan", // x87 transcendental
    "Fprem",
    "Fptan",   // x87 transcendental
    "Fsin",    // x87 transcendental
    "Fsincos", // x87 transcendental
    "Fst",
    "Fstp",
    "Fstsw",
    "Fsub",
    "Fsubp",
    "Fsubr",
    "Fsubrp",
    "Fucomi",
    "Fucomip",
    "Fxch",
    "Fyl2x",   // x87 transcendental
    "Fyl2xp1", // x87 transcendental
    // SSE3 horizontal add/sub — hand-written differential.
    "Haddpd",
    "Haddps",
    "Hlt",
    "Hsubpd",
    "Hsubps",
    "Idiv",
    "In",
    "Int",
    "Int1",
    "Int3",
    // SSE4.1 lane insert + zero mask — jit test sse41_insertps_match_interp (jit ==
    // interp, inline codegen shuffle) + native_insertps_matches_interp (bit-exact vs CPU).
    "Insertps",
    "Jmp",
    // LAHF/SAHF (see "Sahf"). Kept OUT of the fuzzer menu on purpose — the
    // menu builds multi-instruction sequences, so a `lahf` following a shift or a
    // multiply would materialize our arbitrary choice for an ARCHITECTURALLY UNDEFINED
    // AF/PF into AH, turning a waived flag difference into a register difference that
    // no `dont_care` mask can cover. `lockstep.rs` excludes the pair for the same
    // reason. Covered instead by hand-written snippets: differential
    // sahf_lahf_round_trip_matches_unicorn / sahf_leaves_overflow_untouched_vs_unicorn
    // / lahf_captures_computed_flags_vs_unicorn (interp == hardware), plus jit
    // lahf_sahf_round_trip / sahf_preserves_overflow / lahf_captures_computed_flags
    // (jit == interp).
    "Lahf",
    "Leave",
    // fences.rs pins lifted kinds and SB+MFENCE; codegen::fence_tests checks
    // optimized bytes and load placement; interp::fence_tests checks host Ordering.
    "Lfence",
    "Maxpd",
    "Maxps",
    "Maxsd",
    "Maxss",
    // See the LFENCE coverage note above.
    "Mfence",
    "Minpd",
    "Minps",
    "Minsd",
    "Minss",
    "Movapd",
    "Movaps",
    "Movd",
    "Movdq2q", // MMX↔XMM bridge
    "Movdqa",
    "Movdqu",
    "Movhlps",
    "Movlhps",
    // VEX.128 3-operand move-packed-half — vex_eq_sse (vmov_lhps_hlps_vex_eq_sse)
    // + dst==src2 alias oracle (vmovlhps_dst_aliases_src2) + jit vmovlhps_vmovhlps_match_interp.
    "Vmovhlps",
    "Vmovlhps",
    // SSE3 lane-duplicating moves (fixed dword shuffles) + VEX.128 — differential
    // movdup_family_match_unicorn + vmovdup_family_vex_eq_sse + jit movdup_family_match_interp.
    "Movddup",
    "Movshdup",
    "Movsldup",
    "Vmovddup",
    "Vmovshdup",
    "Vmovsldup",
    // packed-float sign-mask extract — differential movmsk_ps_pd_match_unicorn
    // (interp vs CPU: all-neg/all-pos/mixed) + jit movmsk_ps_pd_match_interp.
    "Movmskpd",
    "Movmskps",
    "Movq",
    "Movq2dq", // MMX↔XMM bridge
    "Movsd",
    "Movss",
    "Movupd",
    "Movups",
    "Mulpd",
    "Mulps",
    "Mulsd",
    "Mulss",
    "Nop",
    "Orpd",
    "Orps",
    "Out",
    "Palignr",
    "Pause",
    "Pblendvb",
    "Pcmpeqq",
    "Pcmpestri",
    // SSE4.2 string compare → mask in XMM0 — jit test sse42_pcmpstrm_match_interp
    // (jit == interp via shared helper) + native_pcmpistrm_matches_interp (bit-exact vs CPU).
    "Pcmpestrm",
    "Pcmpistrm",
    "Vpcmpestrm",
    "Vpcmpistrm",
    "Pcmpgtq",
    "Pcmpistri",
    "Pdep",
    "Pext",
    "Pextrb",
    "Pextrd",
    "Pextrq",
    "Pextrw",
    // SSSE3 packed-integer horizontal add/sub — hand-written differential
    // (phadd_phsub_matches_unicorn / phadd_phsub_memory_source_* / vex128_phadd_phsub).
    "Phaddd",
    "Phaddsw",
    "Phaddw",
    "Phsubd",
    "Phsubsw",
    "Phsubw",
    // VEX v3 converts + movmsk/test/round/dpps ymm + horizontal/sign ymm and
    // SSE4.1 specialists. Covered by dedicated jit==interp tests in jit.rs
    // (vex256_* / f16c_converts_match_interp / sse41_avx_specialists_match_interp /
    // pcmpestr64_match_interp) and bit-exact native-oracle tests in native.rs
    // (native_vex256_width_converts_ / native_f16c_converts_ / native_specialists_and_test_).
    "Phminposuw",
    "Vphminposuw",
    "Vdpps",
    "Vtestps", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vtestpd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vcvtph2ps",
    "Vcvtps2ph", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Pcmpestri64",
    "Pcmpestrm64",
    "Vpcmpestri64",
    "Vpcmpestrm64",
    // SSE2 psadbw — hand-written differential (psadbw_matches_unicorn /
    // psadbw_memory_source_matches_unicorn).
    "Psadbw",
    "Pinsrb",
    "Pinsrd",
    "Pinsrq",
    "Pinsrw",
    "Pmaxsd",
    "Pmaxsw",
    "Pmaxud",
    "Pminsd",
    "Pminsw",
    "Pminud",
    "Pmovsxbd",
    "Pmovsxbq",
    "Pmovsxbw",
    "Pmovsxdq",
    "Pmovsxwd",
    "Pmovsxwq",
    "Pmovzxbd",
    "Pmovzxbq",
    "Pmovzxbw",
    "Pmovzxdq",
    "Pmovzxwd",
    "Pmovzxwq",
    "Pmulld",
    "Pmuludq", // native+jit tests (native_vpmuludq/vpmuludq_match_interp)
    // packed_muls_match_interp checks direct compiled lowering (no semantic helpers).
    // GAP: no independent hardware/constant-result oracle for these multiply forms;
    // the interpreter comparison witnesses codegen only, not the shared lift.
    "Pmuldq",
    "Pmulhuw",
    "Pmulhw",
    "Pmullw",
    "Pop",
    "Pshufb",
    // SSSE3 psign — pure element-wise codegen, covered by the dedicated
    // `native_psign_matches_interp` (bit-exact vs real CPU) + `psign_all_variants_match_interp`.
    "Psignb",
    "Psignd",
    "Psignw",
    "Pslldq",
    "Psrldq",
    "Push",
    "Ret",
    "Roundpd",
    "Roundps",
    "Roundsd",
    "Roundss",
    // SAL is the /6 encoding alias of SHL (identical semantics, same lift
    // path). sal_alias_matches_interp checks direct compiled lowering; the fuzzer
    // emits /4 SHL only. GAP: no independent oracle for this particular /6 encoding.
    "Sal",
    // See the "Lahf" entry above — same pair, same reason.
    "Sahf",
    // See the LFENCE coverage note above.
    "Sfence",
    "Shufpd",
    "Shufps",
    "Std",
    "Subpd",
    "Subps",
    "Subsd",
    "Subss",
    "Syscall",
    "Ucomisd",
    "Ucomiss",
    "Ud2",
    // SSE float unpacks — reuse the integer interleave helper at the matching lane
    // width; differential vunpck_vex_eq_sse + jit vunpck_match_interp + native bit-exact sweep.
    "Unpckhpd",
    "Unpckhps",
    "Unpcklpd",
    "Unpcklps",
    "Vaddpd",
    "Vaddps",
    "Vaddsd",
    "Vaddss",
    // VEX.128 addsub — hand-written differential (vex_eq_sse).
    "Vaddsubpd",
    "Vaddsubps",
    // Shared valign helper: native.rs::native_lane_ops_matches_interp checks VALIGND
    // on x86-64 Linux with AVX-512F. GAP: VALIGNQ has no independent oracle.
    "Valignd",
    "Valignq",
    "Vandnpd",
    "Vandnps",
    "Vandpd",
    "Vandps",
    // broadcast family — covered by native_broadcast_lane_matches_interp +
    // broadcast_lane_variants_match_interp (lane forms) and the scalar-broadcast lift.
    "Vbroadcastf32x2",
    "Vbroadcasti32x2",
    "Vbroadcastsd",
    "Vbroadcastss",
    // VEX `vcmp{ss,sd,ps,pd}` (VEX.128 + VEX.256) — the 3-operand
    // float-compare-with-predicate family. QEMU mis-decodes VEX 3-operand ops, so the
    // JIT==interp tests (vcmp_vex_match_interp / survival_vcmp / vcmpltss_exact_bytes_lifts)
    // are the oracle, with vcmp_vex128_eq_sse asserting the VEX.128 lowering equals the
    // unicorn-validated legacy SSE compare.
    "Vcmppd",
    "Vcmpps",
    "Vcmpsd",
    "Vcmpss",
    "Vcomisd",
    "Vcomiss",
    // VEX.128 packed converts — cvt_packed_vex128_matches_sse (VEX == the
    // unicorn-validated SSE lowering; QEMU mis-decodes VEX so it can't be the AVX oracle).
    "Vcvtdq2pd",
    "Vcvtdq2ps",
    "Vcvtpd2dq",
    "Vcvtpd2ps",
    "Vcvtps2dq",
    "Vcvtps2pd",
    "Vcvtsd2si",
    "Vcvtsd2ss",
    "Vcvtsd2usi",
    "Vcvtsi2sd",
    "Vcvtsi2ss",
    "Vcvtss2sd",
    "Vcvtss2si",
    "Vcvtss2usi",
    "Vcvttpd2dq", // packed truncating convert
    "Vcvttps2dq", // packed truncating convert
    "Vcvttsd2si",
    "Vcvttsd2usi",
    "Vcvttss2si",
    "Vcvttss2usi",
    "Vcvtusi2sd",
    "Vcvtusi2ss",
    "Vdivpd",
    "Vdivps",
    "Vdivsd",
    "Vdivss",
    "Vextractf128",
    "Vextractf32x4",
    "Vextractf64x2",
    "Vextracti128",
    "Vextracti32x4",
    "Vextracti64x2",
    // `vextractps r/m32, xmm, imm8` — hand-written differential
    // (vextractps_{reg,mem}_dst_all_lanes_match_unicorn, interp vs CPU across all
    // four lanes + both dst forms) + jit (vextractps_match_interp, jit == interp).
    "Vextractps",
    // Packed EVEX FMA broadcasts/masks and all operand orders: independent
    // accumulator/sign/width witnesses in evex_modifiers.rs on all three tiers,
    // plus its modifier sweep and CPUID-gated native samples.
    "Vfmadd132pd",
    "Vfmadd132ps",
    "Vfmadd132sd",
    "Vfmadd132ss",
    "Vfmadd213pd",
    "Vfmadd213ps",
    "Vfmadd213sd",
    "Vfmadd213ss",
    "Vfmadd231pd",
    "Vfmadd231ps",
    "Vfmadd231sd",
    "Vfmadd231ss",
    // FMA alternating-sign family: covered by jit `fma_addsub_subadd_match_interp`
    // (jit == interp, xmm+ymm, reg+mem, NaN lane) + native `native_fma_addsub_matches_interp`
    // (bit-exact vs real CPU, fused rounding + per-lane even/odd sign).
    "Vfmaddsub132pd",
    "Vfmaddsub132ps",
    "Vfmaddsub213pd",
    "Vfmaddsub213ps",
    "Vfmaddsub231pd",
    "Vfmaddsub231ps",
    "Vfmsub132pd",
    "Vfmsub132ps",
    "Vfmsub132sd",
    "Vfmsub132ss",
    "Vfmsub213pd",
    "Vfmsub213ps",
    "Vfmsub213sd",
    "Vfmsub213ss",
    "Vfmsub231pd",
    "Vfmsub231ps",
    "Vfmsub231sd",
    "Vfmsub231ss",
    // FMA alternating-sign family: see the vfmaddsub note above.
    "Vfmsubadd132pd",
    "Vfmsubadd132ps",
    "Vfmsubadd213pd",
    "Vfmsubadd213ps",
    "Vfmsubadd231pd",
    "Vfmsubadd231ps",
    "Vfnmadd132pd",
    "Vfnmadd132ps",
    "Vfnmadd132sd",
    "Vfnmadd132ss",
    "Vfnmadd213pd",
    "Vfnmadd213ps",
    "Vfnmadd213sd",
    "Vfnmadd213ss",
    "Vfnmadd231pd",
    "Vfnmadd231ps",
    "Vfnmadd231sd",
    "Vfnmadd231ss",
    "Vfnmsub132pd",
    "Vfnmsub132ps",
    "Vfnmsub132sd",
    "Vfnmsub132ss",
    "Vfnmsub213pd",
    "Vfnmsub213ps",
    "Vfnmsub213sd",
    "Vfnmsub213ss",
    "Vfnmsub231pd",
    "Vfnmsub231ps",
    "Vfnmsub231sd",
    "Vfnmsub231ss",
    // VEX.128 horizontal add/sub — hand-written differential (vex_eq_sse).
    "Vhaddpd",
    "Vhaddps",
    "Vhsubpd",
    "Vhsubps",
    "Vinsertf128",
    "Vinsertf32x4",
    "Vinsertf64x2",
    "Vinserti128",
    "Vinserti32x4",
    "Vinserti64x2",
    // VEX.128 3-operand `vinsertps` — differential vinsertps_reg/mem_vex_eq_sse
    // (VEX == trusted SSE insertps) + vinsertps_wild_bytes (exact c4 e3 79 21 d1 10)
    // + jit vinsertps_match_interp (jit == interp incl. m32, dst==src2 alias, upper-zeroing).
    "Vinsertps",
    "Vmaxpd",
    "Vmaxps",
    "Vmaxsd",
    "Vmaxss",
    "Vminpd",
    "Vminps",
    "Vminsd",
    "Vminss",
    "Vmovapd",
    "Vmovaps",
    "Vmovd",
    "Vmovdqa",
    "Vmovdqa32",
    "Vmovdqa64",
    "Vmovdqu",
    "Vmovdqu16",
    "Vmovdqu32",
    "Vmovdqu64",
    "Vmovdqu8",
    "Vmovmskpd", // VEX.128 sign-mask; shares the movmsk lowering
    "Vmovmskps", // same
    "Vmovq",
    "Vmovsd",
    "Vmovss",
    "Vmovupd",
    "Vmovups",
    "Vmulpd",
    "Vmulps",
    "Vmulsd",
    "Vmulss",
    "Vorpd",
    "Vorps",
    "Vpabsb", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpabsd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpabsq",
    "Vpabsw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpackssdw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpacksswb", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpackusdw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpackuswb", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpaddb",
    "Vpaddd",
    "Vpaddq",
    "Vpaddw",
    "Vpalignr", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpand",
    "Vpandd",
    "Vpandn",
    "Vpandnd",
    "Vpandnq",
    "Vpandq",
    // AVX-512 masked EVEX ops: jit==interp + native bit-exact in native.rs/jit.rs.
    "Vpblendmd",
    "Vpblendmq",
    "Vpblendd", // native+jit tests (native_vpblendd/vpblendd_match_interp) // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpbroadcastb",
    "Vpbroadcastd",
    "Vpbroadcastq",
    "Vpbroadcastw",
    "Vpcmpeqb",
    "Vpcmpeqd",
    "Vpcmpeqw",
    "Vpcmpestri",
    "Vpcmpgtb",
    "Vpcmpgtd",
    "Vpcmpgtw",
    "Vpcmpistri",
    // Shared vp_unary_lane helper: native.rs::native_vp_unary_lane_matches_interp
    // is the semantic oracle (x86-64 Linux, AVX-512CD/F gated; no AArch64 oracle).
    "Vpconflictd",
    "Vpconflictq",
    "Vperm2f128", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vperm2i128", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpermd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpermi2d",
    "Vpermi2q",
    "Vpermi2w",
    // vpermq_mem_imm_match_interp checks direct compiled imm8 lowering.
    // GAP: no independent semantic oracle for VPERMPD's imm8 form.
    "Vpermpd",
    "Vpermq",
    // Shared vpermt2 helper: native.rs::{native_vpopcnt_vpermt2_matches_interp,
    // native_permute_family_matches_interp} check VPERMT2D on x86-64 Linux.
    // GAP: VPERMT2Q/W have no independent oracle; shared lift/compute alone is insufficient.
    "Vpermt2d",
    "Vpermt2q",
    "Vpermt2w",
    "Vpextrb",
    "Vpextrd",
    "Vpextrq",
    "Vpextrw",
    // VEX.128 packed-integer horizontal add/sub — hand-written differential
    // (vex128_phadd_phsub via vex_eq_sse; incl the blocker vphaddd xmm0,xmm0,xmm0).
    "Vphaddd",
    "Vphaddsw",
    "Vphaddw",
    "Vphsubd",
    "Vphsubsw",
    "Vphsubw",
    // VEX.128 vpsadbw — hand-written differential (vex128_psadbw via vex_eq_sse;
    // incl. the dst==src1 shape vpsadbw xmm4,xmm4,xmm0).
    "Vpsadbw",
    "Vpinsrb",
    "Vpinsrd",
    "Vpinsrq",
    "Vpinsrw",
    "Vpmaxsd",
    "Vpmaxsq",
    "Vpmaxub",
    "Vpmaxud",
    "Vpmaxuq",
    "Vpminsd",
    "Vpminsq",
    "Vpminub",
    "Vpminud",
    "Vpminuq",
    "Vpmovdb",
    "Vpmovdw",
    // Shared vp_unary_lane helper: native.rs::native_vp_unary_lane_matches_interp
    // is the semantic oracle (x86-64 Linux, AVX-512CD/F gated; no AArch64 oracle).
    "Vplzcntd",
    "Vplzcntq",
    "Vpmovmskb",
    "Vpmovqb",
    "Vpmovqd",
    "Vpmovqw",
    "Vpmovsxbd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovsxbq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovsxbw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovsxdq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovsxwd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovsxwq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovwb",
    "Vpmovzxbd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovzxbq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovzxbw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovzxdq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovzxwd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmovzxwq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpmullq",
    "Vpmuludq", // native+jit tests (native_vpmuludq/vpmuludq_match_interp)
    // packed_muls_match_interp checks direct compiled lowering (no semantic helpers).
    // GAP: no independent hardware/constant-result oracle for these multiply forms;
    // the interpreter comparison witnesses codegen only, not the shared lift.
    "Vpmuldq",
    "Vpmulhuw",
    "Vpmulhw",
    "Vpmulld",
    "Vpmullw",
    // TLS: VEX 4-operand variable blends — jit test blend_and_cmpq_match_interp.
    // (m128 src2 form: jit vblendv_memory_match_interp + differential
    // vblendv_memory_source_vex_eq_sse + vblendvps_wild_bytes.)
    "Vblendvpd",
    "Vblendvps",
    "Vpblendvb",
    // VEX 3-operand imm8 static blends — differential vblendi_vex_eq_sse (VEX ==
    // trusted SSE) + jit blend_imm8_match_interp (jit == interp incl. m128, dst==src2 alias).
    "Vblendpd",
    "Vblendps",
    // VEX 3-operand dot products — differential vdp_vex_eq_sse (VEX == trusted SSE
    // dpps/dppd) + jit dp_match_interp (jit == interp; native_vex_float_cluster bit-exact).
    "Vdppd",
    "Vdpps",
    // blend_and_cmpq_match_interp checks direct compiled lowering (no semantic helpers).
    // GAP: no independent semantic oracle for these EVEX qword comparisons;
    // native_evex_vpcmpeqb_matches_interp covers byte equality only.
    "Vpcmpeqq",
    "Vpcmpgtq",
    // variable_shifts_match_interp explicitly pins var_shift/shift_reg helper calls.
    // Independent oracle: isa/v3_memory_forms.rs::v3_memory_forms_match_native
    // (x86-64 Linux, VEX D/Q forms; CPUID-gated). GAP: EVEX W forms and VPSRAVQ
    // have no independent oracle; native_avx2_shift_all_counts covers uniform counts.
    "Vpsllvd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsllvq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsllvw",
    "Vpsravd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsravq",
    "Vpsravw",
    "Vpsrlvd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsrlvq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsrlvw",
    "Vpor",
    "Vpord",
    "Vporq",
    "Vpermilpd", // native+jit tests (native_vpermil/vpermil_imm_match_interp) // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpermilps", // native+jit tests (native_vpermil/vpermil_imm_match_interp) // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpermps", // native+jit tests (native_avx2_lane_shuffles/avx2_vpermps_ymm) // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpshufb",
    "Vpshufd", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpshufhw", // native+jit tests (native_avx2_lane_shuffles/avx2_vpshufhwlw_ymm) // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpshuflw", // native+jit tests (native_avx2_lane_shuffles/avx2_vpshufhwlw_ymm) // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    // VEX.128 vpsign — see the psign* coverage note above.
    "Vpsignb",
    "Vpsignd",
    "Vpsignw",
    // Shared vp_unary_lane helper: native.rs::native_vp_unary_lane_matches_interp
    // is the semantic oracle (x86-64 Linux, AVX-512CD/F gated; no AArch64 oracle).
    "Vprold",
    "Vprolq",
    "Vpslld", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpslldq",
    "Vpsllq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsllw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsrad", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsraq", // native+jit tests (native_masked_shift/masked_shift_512_match_interp)
    "Vpsraw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsrld", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsrldq",
    "Vpsrlq", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsrlw", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpsubb",
    "Vpsubd",
    "Vpsubq",
    "Vpsubw",
    // Direct compiled lowering: native.rs::native_evex_logic_ternlog_matches_interp
    // checks VPTERNLOGD on x86-64 Linux with AVX-512VL. GAP: no Q-form oracle.
    "Vpternlogd",
    "Vpternlogq",
    "Vptest", // Memory: v3_memory_forms_match_register_and_jit; exact-width/fault/region and native cases in the same test module.
    "Vpunpckhbw",
    "Vpunpckhdq",
    "Vpunpckhqdq",
    "Vpunpckhwd",
    "Vpunpcklbw",
    "Vpunpckldq",
    "Vpunpcklqdq",
    "Vpunpcklwd",
    "Vpxor",
    "Vpxord",
    "Vpxorq",
    // reciprocal (exact-IEEE 1.0/x) — differential/jit reuse the interp lowering;
    // native_vex_rcp_rsqrt_within_tolerance validates the SDM 1.5*2^-12 rel-error bound.
    "Vrcpps",
    "Vrcpss",
    "Vrndscalesd",
    "Vrndscaless",
    // VEX.128 ROUND family — hand-written differential (vex_eq_sse against the
    // corpus-trusted SSE round lowering; Unicorn's QEMU drops VEX.vvvv so it can't decode
    // the 3-operand scalar forms). The reported blocker `vroundsd $0x9` is covered too.
    "Vroundpd",
    "Vroundps",
    "Vroundsd",
    "Vroundss",
    // reciprocal-sqrt (exact-IEEE 1.0/sqrt(x)) — the concrete reported blocker
    // (vrsqrtss_wild_bytes: c5 fa 52 d0); native tolerance test validates the bound.
    "Vrsqrtps",
    "Vrsqrtss",
    // Shared vshuf_lane helper: native.rs::native_vshuf_lane_matches_interp
    // checks semantics on x86-64 Linux with AVX-512F (no AArch64 oracle).
    "Vshuff32x4",
    "Vshuff64x2",
    // VEX 3-operand shuffles — differential vshuf_vex_eq_sse + jit vshuf_match_interp
    // + native bit-exact sweep. Register + m128 src2 + dst==src2 alias + VEX upper-zero.
    "Vshufpd",
    "Vshufps",
    // VEX packed sqrt (2-operand) — differential vsqrt_vex_eq_sse + native sweep.
    "Vsqrtpd",
    "Vsqrtps",
    "Vsqrtsd",
    "Vsqrtss",
    "Vsubpd",
    "Vsubps",
    "Vsubsd",
    "Vsubss",
    "Vucomisd",
    "Vucomiss",
    // VEX float unpacks — reuse lift_vunpack_avx (reg/m128 + VZeroUpper); differential
    // vunpck_vex_eq_sse + jit vunpck_match_interp + native bit-exact sweep.
    "Vunpckhpd",
    "Vunpckhps",
    "Vunpcklpd",
    "Vunpcklps",
    "Vxorpd",
    "Vxorps",
    "Vzeroall",
    "Vzeroupper",
    "Wait", // x87_rest::fwait_reports_pending_mf_at_its_own_rip, every tier
    "Xadd",
    "Xchg",
    "Xorpd",
    "Xorps",
    // legacy_sse_integer.rs: literal witnesses, interpreter/JIT block/region,
    // Unicorn/native differential cases, upper preservation and precise memory faults.
    "Packusdw",
    "Pminsb",
    "Pminuw",
    "Pmaxsb",
    "Pmaxuw",
    "Extractps",
    // Pabsb/Pabsw/Pabsd also have legacy XMM coverage in that module; the
    // mnemonic-level ratchet already credits their MMX fuzzer entries.
    // VEX packed-int sweep + SSSE3 pmulhrsw/pmaddubsw — covered by the
    // hand-written jit==interp test avx2_packed_int_sweep_match_interp (jit.rs) and the
    // native-oracle native_packed_int_sweep_matches_interp (native.rs), which exercise
    // every form at xmm+ymm, reg+mem, over saturation/rounding edges.
    "Pmulhrsw",
    "Vpaddsb",
    "Vpaddsw",
    "Vpaddusb",
    "Vpaddusw",
    "Vpavgb",
    "Vpavgw",
    "Vpmaddubsw",
    "Vpmaddwd",
    "Vpmaxsb",
    "Vpmaxsw",
    "Vpmaxuw",
    "Vpminsb",
    "Vpminsw",
    "Vpminuw",
    "Vpmulhrsw",
    "Vpsubsb",
    "Vpsubsw",
    "Vpsubusb",
    "Vpsubusw",
];

/// Every lifted mnemonic must be fuzzed or allowlisted. A new lift with
/// neither trips this — the offenders are named, with the fix.
#[test]
fn every_lifted_op_has_correctness_coverage() {
    let lifted = lifted_mnemonics();
    let fuzzed: BTreeSet<String> = FUZZER_COVERED
        .iter()
        .map(|s| s.to_string())
        .chain(
            x86jit_tests::fuzz::mmx::CODES
                .iter()
                .map(|c| format!("{:?}", c.mnemonic())),
        )
        .chain(
            x86jit_tests::fuzz::v4::CODES
                .iter()
                .map(|c| format!("{:?}", c.mnemonic())),
        )
        // Every lifted modifier template is executed by evex_modifiers.rs with
        // random masks, register contents and broadcast values, on both tiers.
        .chain(x86jit_tests::compat::evex_lifted_modifier_mnemonics())
        .collect();
    let allowed: BTreeSet<String> = ALLOWLIST.iter().map(|s| s.to_string()).collect();

    let uncovered: Vec<String> = lifted
        .iter()
        .filter(|m| !fuzzed.contains(*m) && !allowed.contains(*m))
        .cloned()
        .collect();

    assert!(
        uncovered.is_empty(),
        "coverage ratchet: {} newly-lifted mnemonic(s) have NO correctness \
         coverage — neither a fuzzer-menu entry (fuzz.rs) nor an ALLOWLIST entry:\n  {}\n\n\
         Fix: add a `FuzzInsn` generator (and its mnemonic to FUZZER_COVERED), OR — as a \
         last resort — add an explicit ALLOWLIST entry with a reason in \
         x86jit-tests/tests/differential/coverage_ratchet.rs.",
        uncovered.len(),
        uncovered.join("\n  "),
    );
}

/// Guard: neither list may name a mnemonic that isn't actually lifted (a stale entry
/// left behind after a lift was removed, or a typo). Keeps the lists honest.
#[test]
fn coverage_lists_have_no_stale_entries() {
    let lifted = lifted_mnemonics();
    let stale: Vec<&str> = FUZZER_COVERED
        .iter()
        .chain(ALLOWLIST.iter())
        .copied()
        .filter(|m| !lifted.contains(*m))
        .collect();
    assert!(
        stale.is_empty(),
        "stale coverage-list entries (not lifted — remove them):\n  {}",
        stale.join("\n  "),
    );
}

/// Encoding-level MMX coverage cannot be supplied by an SSE test of the same mnemonic.
#[test]
fn every_lifted_mmx_form_has_correctness_coverage() {
    let lifted = x86jit_tests::compat::lifted_mmx_codes();
    let fuzzed: BTreeSet<String> = x86jit_tests::fuzz::mmx::CODES
        .iter()
        .map(|c| format!("{c:?}"))
        .collect();
    let missing: Vec<_> = lifted.difference(&fuzzed).collect();
    assert!(
        missing.is_empty(),
        "MMX forms without differential coverage: {missing:?}"
    );
    assert_eq!(fuzzed.len(), 102);
}

/// The v4 menu covers encodings, so a narrower vector width cannot hide a gap.
#[test]
fn every_lifted_v4_menu_encoding_is_exercised() {
    use iced_x86::Code;
    use x86jit_tests::compat::{probe_code, Probe};
    let codes: BTreeSet<_> = x86jit_tests::fuzz::v4::CODES.iter().copied().collect();
    let mnemonics: BTreeSet<_> = codes.iter().map(|c| c.mnemonic()).collect();
    assert_eq!(codes.len(), x86jit_tests::fuzz::v4::CODES.len());
    assert_eq!(mnemonics.len(), 71);
    for &code in &codes {
        assert!(
            matches!(probe_code(code), Some(Probe::Lifted | Probe::LiftedRegOnly)),
            "unprobed menu entry: {code:?}"
        );
    }
    for code in Code::values().filter(|c| mnemonics.contains(&c.mnemonic())) {
        if matches!(probe_code(code), Some(Probe::Lifted | Probe::LiftedRegOnly)) {
            assert!(
                codes.contains(&code),
                "v4 encoding without differential coverage: {code:?}"
            );
        }
    }
}
