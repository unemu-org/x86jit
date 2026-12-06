//! Encoding-level differential menu for opmasks and 256-bit lane movement.
use super::*;
use iced_x86::{Code, Encoder, Instruction, OpKind, Register};

pub const CODES: &[Code] = &[
    Code::VEX_Kandw_kr_kr_kr,
    Code::VEX_Kandq_kr_kr_kr,
    Code::VEX_Kandb_kr_kr_kr,
    Code::VEX_Kandd_kr_kr_kr,
    Code::VEX_Kandnw_kr_kr_kr,
    Code::VEX_Kandnq_kr_kr_kr,
    Code::VEX_Kandnb_kr_kr_kr,
    Code::VEX_Kandnd_kr_kr_kr,
    Code::VEX_Knotw_kr_kr,
    Code::VEX_Knotq_kr_kr,
    Code::VEX_Knotb_kr_kr,
    Code::VEX_Knotd_kr_kr,
    Code::VEX_Korw_kr_kr_kr,
    Code::VEX_Korq_kr_kr_kr,
    Code::VEX_Korb_kr_kr_kr,
    Code::VEX_Kord_kr_kr_kr,
    Code::VEX_Kxnorw_kr_kr_kr,
    Code::VEX_Kxnorq_kr_kr_kr,
    Code::VEX_Kxnorb_kr_kr_kr,
    Code::VEX_Kxnord_kr_kr_kr,
    Code::VEX_Kxorw_kr_kr_kr,
    Code::VEX_Kxorq_kr_kr_kr,
    Code::VEX_Kxorb_kr_kr_kr,
    Code::VEX_Kxord_kr_kr_kr,
    Code::VEX_Kunpckwd_kr_kr_kr,
    Code::VEX_Kunpckdq_kr_kr_kr,
    Code::VEX_Kunpckbw_kr_kr_kr,
    Code::VEX_Kmovw_kr_km16,
    Code::VEX_Kmovq_kr_km64,
    Code::VEX_Kmovb_kr_km8,
    Code::VEX_Kmovd_kr_km32,
    Code::VEX_Kmovw_m16_kr,
    Code::VEX_Kmovq_m64_kr,
    Code::VEX_Kmovb_m8_kr,
    Code::VEX_Kmovd_m32_kr,
    Code::VEX_Kmovw_kr_r32,
    Code::VEX_Kmovb_kr_r32,
    Code::VEX_Kmovd_kr_r32,
    Code::VEX_Kmovq_kr_r64,
    Code::VEX_Kmovw_r32_kr,
    Code::VEX_Kmovb_r32_kr,
    Code::VEX_Kmovd_r32_kr,
    Code::VEX_Kmovq_r64_kr,
    Code::VEX_Kortestw_kr_kr,
    Code::VEX_Kortestq_kr_kr,
    Code::VEX_Kortestb_kr_kr,
    Code::VEX_Kortestd_kr_kr,
    Code::EVEX_Vbroadcastf32x8_zmm_k1z_m256,
    Code::EVEX_Vbroadcastf64x4_zmm_k1z_m256,
    Code::EVEX_Vptestmb_kr_k1_xmm_xmmm128,
    Code::EVEX_Vptestmb_kr_k1_ymm_ymmm256,
    Code::EVEX_Vptestmb_kr_k1_zmm_zmmm512,
    Code::EVEX_Vptestmw_kr_k1_xmm_xmmm128,
    Code::EVEX_Vptestmw_kr_k1_ymm_ymmm256,
    Code::EVEX_Vptestmw_kr_k1_zmm_zmmm512,
    Code::EVEX_Vptestnmb_kr_k1_xmm_xmmm128,
    Code::EVEX_Vptestnmb_kr_k1_ymm_ymmm256,
    Code::EVEX_Vptestnmb_kr_k1_zmm_zmmm512,
    Code::EVEX_Vptestnmw_kr_k1_xmm_xmmm128,
    Code::EVEX_Vptestnmw_kr_k1_ymm_ymmm256,
    Code::EVEX_Vptestnmw_kr_k1_zmm_zmmm512,
    Code::EVEX_Vptestmd_kr_k1_xmm_xmmm128b32,
    Code::EVEX_Vptestmd_kr_k1_ymm_ymmm256b32,
    Code::EVEX_Vptestmd_kr_k1_zmm_zmmm512b32,
    Code::EVEX_Vptestmq_kr_k1_xmm_xmmm128b64,
    Code::EVEX_Vptestmq_kr_k1_ymm_ymmm256b64,
    Code::EVEX_Vptestmq_kr_k1_zmm_zmmm512b64,
    Code::EVEX_Vptestnmd_kr_k1_xmm_xmmm128b32,
    Code::EVEX_Vptestnmd_kr_k1_ymm_ymmm256b32,
    Code::EVEX_Vptestnmd_kr_k1_zmm_zmmm512b32,
    Code::EVEX_Vptestnmq_kr_k1_xmm_xmmm128b64,
    Code::EVEX_Vptestnmq_kr_k1_ymm_ymmm256b64,
    Code::EVEX_Vptestnmq_kr_k1_zmm_zmmm512b64,
    Code::EVEX_Vbroadcasti32x8_zmm_k1z_m256,
    Code::EVEX_Vbroadcasti64x4_zmm_k1z_m256,
    Code::EVEX_Vinsertf32x8_zmm_k1z_zmm_ymmm256_imm8,
    Code::EVEX_Vinsertf64x4_zmm_k1z_zmm_ymmm256_imm8,
    Code::EVEX_Vextractf32x8_ymmm256_k1z_zmm_imm8,
    Code::EVEX_Vextractf64x4_ymmm256_k1z_zmm_imm8,
    Code::EVEX_Vpcmpud_kr_k1_xmm_xmmm128b32_imm8,
    Code::EVEX_Vpcmpud_kr_k1_ymm_ymmm256b32_imm8,
    Code::EVEX_Vpcmpud_kr_k1_zmm_zmmm512b32_imm8,
    Code::EVEX_Vpcmpuq_kr_k1_xmm_xmmm128b64_imm8,
    Code::EVEX_Vpcmpuq_kr_k1_ymm_ymmm256b64_imm8,
    Code::EVEX_Vpcmpuq_kr_k1_zmm_zmmm512b64_imm8,
    Code::EVEX_Vpcmpd_kr_k1_xmm_xmmm128b32_imm8,
    Code::EVEX_Vpcmpd_kr_k1_ymm_ymmm256b32_imm8,
    Code::EVEX_Vpcmpd_kr_k1_zmm_zmmm512b32_imm8,
    Code::EVEX_Vpcmpq_kr_k1_xmm_xmmm128b64_imm8,
    Code::EVEX_Vpcmpq_kr_k1_ymm_ymmm256b64_imm8,
    Code::EVEX_Vpcmpq_kr_k1_zmm_zmmm512b64_imm8,
    Code::VEX_Kshiftrb_kr_kr_imm8,
    Code::VEX_Kshiftrw_kr_kr_imm8,
    Code::VEX_Kshiftrd_kr_kr_imm8,
    Code::VEX_Kshiftrq_kr_kr_imm8,
    Code::VEX_Kshiftlb_kr_kr_imm8,
    Code::VEX_Kshiftlw_kr_kr_imm8,
    Code::VEX_Kshiftld_kr_kr_imm8,
    Code::VEX_Kshiftlq_kr_kr_imm8,
    Code::EVEX_Vinserti32x8_zmm_k1z_zmm_ymmm256_imm8,
    Code::EVEX_Vinserti64x4_zmm_k1z_zmm_ymmm256_imm8,
    Code::EVEX_Vextracti32x8_ymmm256_k1z_zmm_imm8,
    Code::EVEX_Vextracti64x4_ymmm256_k1z_zmm_imm8,
    Code::EVEX_Vpcmpub_kr_k1_xmm_xmmm128_imm8,
    Code::EVEX_Vpcmpub_kr_k1_ymm_ymmm256_imm8,
    Code::EVEX_Vpcmpub_kr_k1_zmm_zmmm512_imm8,
    Code::EVEX_Vpcmpuw_kr_k1_xmm_xmmm128_imm8,
    Code::EVEX_Vpcmpuw_kr_k1_ymm_ymmm256_imm8,
    Code::EVEX_Vpcmpuw_kr_k1_zmm_zmmm512_imm8,
    Code::EVEX_Vpcmpb_kr_k1_xmm_xmmm128_imm8,
    Code::EVEX_Vpcmpb_kr_k1_ymm_ymmm256_imm8,
    Code::EVEX_Vpcmpb_kr_k1_zmm_zmmm512_imm8,
    Code::EVEX_Vpcmpw_kr_k1_xmm_xmmm128_imm8,
    Code::EVEX_Vpcmpw_kr_k1_ymm_ymmm256_imm8,
    Code::EVEX_Vpcmpw_kr_k1_zmm_zmmm512_imm8,
];

/// Random registers include aliases and k0 as data; immediates include width boundaries.
pub fn input(codes: &[Code], seed: u64) -> VectorInput {
    let mut rng = Rng::new(seed);
    let mut data = vscratch_bytes();
    let mut setup = CodeAssembler::new(64).unwrap();
    // SDM Vol 2B §4.3 VMOVDQU64; Vol 2A §3.3 KMOVQ: establish full vector/mask
    // state in guest code because the native stub cannot seed ZMM high halves or k.
    for r in 0..8 {
        let z = [zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7][r];
        setup
            .vmovdqu64(z, zmmword_ptr(SCRATCH + 0x800 + r as u64 * 64))
            .unwrap();
        for lane in 0..4 {
            let start = 0x800 + r * 64 + lane * 16;
            data[start..start + 16].copy_from_slice(&rng.vec128().to_le_bytes());
        }
        let k = [k0, k1, k2, k3, k4, k5, k6, k7][r];
        setup
            .kmovq(k, qword_ptr(SCRATCH + 0xa00 + r as u64 * 8))
            .unwrap();
        data[0xa00 + r * 8..0xa08 + r * 8].copy_from_slice(&rng.imm64().to_le_bytes());
    }
    let mut bytes = setup.assemble(CODE).unwrap();
    for &code in codes {
        let mut i = Instruction::default();
        i.set_code(code);
        let info = code.op_code();
        for n in 0..info.op_count() {
            crate::compat::template_operand(&mut i, n, info.op_kind(n), CpuMode::Long64, false)
                .unwrap();
            if i.op_kind(n) == OpKind::Memory {
                i.set_memory_base(Register::None);
                i.set_memory_displ_size(4);
                i.set_memory_displacement64(SCRATCH + rng.below(0x700) as u64);
            } else if i.op_kind(n) == OpKind::Immediate8 {
                i.set_immediate8(if rng.below(2) == 0 {
                    rng.imm8()
                } else {
                    [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 255][rng.below(12)]
                });
            } else if i.op_kind(n) == OpKind::Register {
                let reg = i.op_register(n);
                let base = if reg.is_k() {
                    Some(Register::K0)
                } else if reg.is_xmm() {
                    Some(Register::XMM0)
                } else if reg.is_ymm() {
                    Some(Register::YMM0)
                } else if reg.is_zmm() {
                    Some(Register::ZMM0)
                } else {
                    None
                };
                if let Some(base) = base {
                    i.set_op_register(n, base + rng.below(8) as u32);
                }
            }
        }
        let mut enc = Encoder::new(64);
        enc.encode(&i, CODE + bytes.len() as u64).unwrap();
        bytes.extend(enc.take_buffer());
    }
    bytes.push(0xf4);
    let mut init = CpuSnapshot {
        rip: CODE,
        ..Default::default()
    };
    for &r in &GPR_IDX {
        init.gpr[r] = rng.imm64();
    }
    init.flags = crate::vector::SnapFlags::from_rflags(rng.next());
    VectorInput {
        cpu_init: init,
        entry: CODE,
        run: RunSpec::UntilExit,
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: SCRATCH,
                bytes: data,
                kind: MemKind::Ram,
            },
        ],
    }
}

/// Unicorn cannot decode these opmask/EVEX forms. Native requires AVX-512F/BW/DQ/VL.
pub fn native_available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

pub fn check(input: &VectorInput) -> Result<(), String> {
    let interp = run_with_backend_mode(
        input,
        Box::new(InterpreterBackend),
        GuestCpuFeatures::v4(),
        CpuMode::Long64,
    );
    if interp.exit != crate::vector::ExitKind::Hlt {
        return Err(format!("interpreter did not complete: {:?}", interp.exit));
    }
    let jit = run_with_backend_mode(
        input,
        Box::new(JitBackend::new()),
        GuestCpuFeatures::v4(),
        CpuMode::Long64,
    );
    if let Some(diff) = crate::compare::compare(&interp, &jit, &[]) {
        return Err(format!("JIT: {diff}"));
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if native_available() {
        let native = crate::native::run_native(input).ok_or("native capture unavailable")?;
        if let Some(diff) = crate::compare::compare(&native, &interp, &[]) {
            return Err(format!("native: {diff}"));
        }
    }
    Ok(())
}
