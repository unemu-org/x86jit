//! Canonical instruction operands shared by compatibility and compilation probes.
use iced_x86::{Code, Encoder, Instruction, OpCodeOperandKind, OpKind, Register};
use x86jit_core::CpuMode;

const SCRATCH_BASE: u64 = 0x1000;

/// Re-decoded EVEX modifier probes, including extensions outside the coverage map.
/// Every successful encoding is checked for the requested mask/broadcast bits.
pub fn evex_modifier_forms() -> Vec<Instruction> {
    use iced_x86::{Decoder, DecoderOptions, EncodingKind};
    let mut forms = Vec::new();
    for code in Code::values() {
        let info = code.op_code();
        if info.encoding() != EncodingKind::EVEX || !info.mode64() {
            continue;
        }
        for memory in [false, true] {
            for broadcast in [false, true] {
                for masked in [false, true] {
                    for zero in [false, true] {
                        if (!broadcast && !masked)
                            || (broadcast && (!memory || !info.can_broadcast()))
                            || (masked && !info.can_use_op_mask_register())
                            || (zero && (!masked || !info.can_use_zeroing_masking()))
                        {
                            continue;
                        }
                        let mut i = Instruction::default();
                        i.set_code(code);
                        let mut valid = true;
                        let mut has_memory = false;
                        for op in 0..info.op_count() {
                            let kind = info.op_kind(op);
                            use OpCodeOperandKind::*;
                            if memory && matches!(kind, xmm_or_mem | ymm_or_mem | zmm_or_mem) {
                                i.set_op_kind(op, OpKind::Memory);
                                i.set_memory_base(Register::RAX);
                                has_memory = true;
                            } else if memory
                                && matches!(
                                    kind,
                                    mem_vsib32x
                                        | mem_vsib32y
                                        | mem_vsib32z
                                        | mem_vsib64x
                                        | mem_vsib64y
                                        | mem_vsib64z
                                )
                            {
                                i.set_op_kind(op, OpKind::Memory);
                                i.set_memory_base(Register::RAX);
                                i.set_memory_index(match kind {
                                    mem_vsib32x | mem_vsib64x => Register::XMM4,
                                    mem_vsib32y | mem_vsib64y => Register::YMM4,
                                    _ => Register::ZMM4,
                                });
                                has_memory = true;
                            } else if kind == zmmp3_vvvv {
                                i.set_op_register(op, Register::ZMM4);
                            } else if matches!(kind, zmm_reg | zmm_rm | zmm_vvvv | zmm_or_mem) {
                                i.set_op_register(
                                    op,
                                    Register::try_from(Register::ZMM0 as usize + op as usize)
                                        .unwrap(),
                                );
                            } else if matches!(kind, k_reg | kp1_reg | k_rm | k_vvvv | k_or_mem) {
                                i.set_op_register(
                                    op,
                                    Register::try_from(Register::K2 as usize + op as usize)
                                        .unwrap(),
                                );
                            } else if template_operand(&mut i, op, kind, CpuMode::Long64, false)
                                .is_err()
                            {
                                valid = false;
                            }
                        }
                        has_memory |=
                            (0..info.op_count()).any(|op| i.op_kind(op) == OpKind::Memory);
                        if !valid || memory != has_memory {
                            continue;
                        }
                        i.set_is_broadcast(broadcast);
                        i.set_op_mask(if masked { Register::K1 } else { Register::None });
                        i.set_zeroing_masking(zero);
                        let mut encoder = Encoder::new(64);
                        if encoder.encode(&i, SCRATCH_BASE).is_err() {
                            continue;
                        }
                        let bytes = encoder.take_buffer();
                        let decoded =
                            Decoder::with_ip(64, &bytes, SCRATCH_BASE, DecoderOptions::NONE)
                                .decode();
                        if decoded.is_invalid() {
                            continue;
                        }
                        assert_eq!(decoded.code(), code);
                        assert_eq!(decoded.is_broadcast(), broadcast);
                        assert_eq!(decoded.op_mask(), i.op_mask());
                        assert_eq!(decoded.zeroing_masking(), zero);
                        forms.push(decoded);
                    }
                }
            }
        }
    }
    forms
}

/// Pick registers by operand index so a 2-operand form gets distinct registers.
fn nth<const N: usize>(regs: [Register; N], i: u32) -> Register {
    regs[(i as usize) % N]
}

/// Set operand `i` of `instr` to a canonical value for `kind`. `Err(())` means the
/// operand kind is exotic/unsupported by this templater (⇒ Unencodable). `mode`
/// picks the memory base register width (RAX in long mode, EAX at bitness 32).
pub(crate) fn template_operand(
    instr: &mut Instruction,
    i: u32,
    kind: OpCodeOperandKind,
    mode: CpuMode,
    as_memory: bool,
) -> Result<(), ()> {
    use OpCodeOperandKind::*;
    let as_mem = |instr: &mut Instruction| {
        instr.set_op_kind(i, OpKind::Memory);
        instr.set_memory_base(match mode {
            CpuMode::Long64 => Register::RAX,
            CpuMode::Compat32 => Register::EAX,
            CpuMode::Real16 => Register::BX,
        });
        instr.set_memory_displacement64(0x40);
        // The encoder rejects a displacement with displ_size 0 — "Displacement must be
        // 0 if displ_size == 0". Without this every memory form comes back Unencodable,
        // which the probe reads as "this Code has no memory form" and reports the
        // register result as full coverage.
        instr.set_memory_displ_size(1);
    };
    // The register-or-memory kinds, taken as memory when the caller asks. Only one
    // operand is ever asked: x86 encodes at most one memory operand.
    if as_memory {
        return match kind {
            r8_or_mem | r16_or_mem | r16_reg_mem | r16_rm | r32_or_mem | r32_or_mem_mpx
            | r32_reg_mem | r32_rm | r64_or_mem | r64_or_mem_mpx | r64_reg_mem | r64_rm
            | xmm_rm | xmm_or_mem | ymm_rm | ymm_or_mem | zmm_or_mem | k_or_mem | mm_rm
            | mm_or_mem => {
                as_mem(instr);
                Ok(())
            }
            _ => Err(()),
        };
    }
    // Register-form operands (including the register alternative of `*_or_mem`).
    let reg = |instr: &mut Instruction, r: Register| {
        instr.set_op_kind(i, OpKind::Register);
        instr.set_op_register(i, r);
    };
    match kind {
        seg_reg => reg(instr, Register::DS),
        r8_reg | r8_opcode | r8_or_mem => reg(
            instr,
            nth([Register::AL, Register::CL, Register::DL, Register::BL], i),
        ),
        r16_reg | r16_reg_mem | r16_rm | r16_opcode | r16_or_mem => reg(
            instr,
            nth([Register::AX, Register::CX, Register::DX, Register::BX], i),
        ),
        r32_reg | r32_reg_mem | r32_rm | r32_opcode | r32_vvvv | r32_or_mem | r32_or_mem_mpx => {
            reg(
                instr,
                nth(
                    [Register::EAX, Register::ECX, Register::EDX, Register::EBX],
                    i,
                ),
            )
        }
        r64_reg | r64_reg_mem | r64_rm | r64_opcode | r64_vvvv | r64_or_mem | r64_or_mem_mpx => {
            reg(
                instr,
                nth(
                    [Register::RAX, Register::RCX, Register::RDX, Register::RBX],
                    i,
                ),
            )
        }
        xmm_reg | xmm_rm | xmm_vvvv | xmm_is4 | xmm_is5 | xmmp3_vvvv | xmm_or_mem => reg(
            instr,
            nth(
                [
                    Register::XMM0,
                    Register::XMM1,
                    Register::XMM2,
                    Register::XMM3,
                ],
                i,
            ),
        ),
        ymm_reg | ymm_rm | ymm_vvvv | ymm_is4 | ymm_is5 | ymm_or_mem => reg(
            instr,
            nth(
                [
                    Register::YMM0,
                    Register::YMM1,
                    Register::YMM2,
                    Register::YMM3,
                ],
                i,
            ),
        ),
        zmm_reg | zmm_rm | zmm_vvvv | zmm_or_mem => reg(
            instr,
            nth(
                [
                    Register::ZMM0,
                    Register::ZMM1,
                    Register::ZMM2,
                    Register::ZMM3,
                ],
                i,
            ),
        ),
        k_reg | k_rm | k_vvvv | k_or_mem => reg(
            instr,
            nth([Register::K1, Register::K2, Register::K3, Register::K4], i),
        ),
        mm_reg | mm_rm | mm_or_mem => reg(
            instr,
            nth(
                [Register::MM0, Register::MM1, Register::MM2, Register::MM3],
                i,
            ),
        ),
        // Fixed implicit registers.
        al => reg(instr, Register::AL),
        cl => reg(instr, Register::CL),
        ax => reg(instr, Register::AX),
        dx => reg(instr, Register::DX),
        eax => reg(instr, Register::EAX),
        rax => reg(instr, Register::RAX),
        st0 => reg(instr, Register::ST0),
        sti_opcode => reg(instr, Register::ST1),
        // VSIB operands have a vector index distinct from destination 0 and mask 2.
        mem_vsib32x | mem_vsib64x | mem_vsib32y | mem_vsib64y => {
            if mode == CpuMode::Real16 {
                return Err(());
            }
            as_mem(instr);
            instr.set_memory_index(if matches!(kind, mem_vsib32y | mem_vsib64y) {
                Register::YMM1
            } else {
                Register::XMM1
            });
            instr.set_memory_index_scale(4);
        }
        // Pure memory operands.
        mem | mem_offs => {
            instr.set_op_kind(i, OpKind::Memory);
            instr.set_memory_base(match mode {
                CpuMode::Long64 => Register::RAX,
                CpuMode::Compat32 => Register::EAX,
                CpuMode::Real16 => Register::BX,
            });
            instr.set_memory_displacement64(0x40);
            // Non-zero displ_size or the encoder rejects the displacement; see the note
            // in `as_mem` above.
            instr.set_memory_displ_size(1);
        }
        // Immediates.
        imm8 | imm8_const_1 | imm8sex16 | imm8sex32 | imm8sex64 | imm4_m2z => {
            // EXTRQ/INSERTQ carry two consecutive immediate bytes. iced stores
            // the second separately and requires Immediate8_2nd for its operand.
            if i > 0 && instr.op_kind(i - 1) == OpKind::Immediate8 {
                instr.set_op_kind(i, OpKind::Immediate8_2nd);
                instr.set_immediate8_2nd(1);
            } else {
                instr.set_op_kind(i, OpKind::Immediate8);
                instr.set_immediate8(1);
            }
        }
        // Remaining operand shapes are not synthesized by this probe.
        _ => return Err(()),
    }
    Ok(())
}
