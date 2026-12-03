//! `CodeShape` projections (xj-zw2.9): each key keeps the layout it had
//! before the shape (frozen copies below), and names exactly its fields.
use super::*;
use crate::SegmentClass::{Checked, Direct, Flat32, Segmented};

// The functions the projections replaced, as they were (78dfa938).
fn frozen_key_flags(context: MachineContext, cpu: &CpuState) -> u32 {
    let wide = |bits: u8| u32::from(bits == 32);
    (context.regime as u32)
        | wide(context.default_operand_bits) << 2
        | wide(context.default_address_bits) << 3
        | wide(context.stack_address_bits) << 4
        | (context.segment_class as u32) << 5
        | u32::from(context.cpl) << 9
        | u32::from(context.paging_enabled) << 11
        | u32::from(cpu.legacy.a20_enabled != 0) << 12
        | u32::from(cpu.legacy.cr0 & (1 << 18) != 0) << 13
}

fn frozen_edge_key(flags: u32, linear: u64, bus: u64) -> u64 {
    let paged = u64::from((flags >> 11) & 1);
    let page = (((linear >> 12) & 0xf_ffff) << 14) | (((bus >> 12) & 0xf_ffff) << 34);
    u64::from(flags) | (paged * page)
}

fn frozen_machine_key(
    ir: &IrBlock,
    physical: u64,
    context: MachineContext,
    cpu: &CpuState,
    model: u64,
) -> crate::cache::MachineBlockKey {
    crate::cache::MachineBlockKey {
        physical_pc: physical,
        decode_ip: ir.guest_start as u32,
        model_semantics_id: model,
        flags: frozen_key_flags(context, cpu),
        mxcsr_mode: cpu.mxcsr & crate::jit_abi::fp::MODE_MASK,
        guest_len: ir.guest_len,
        icount: ir.icount,
        code_segment: if context.segment_class == Flat32 {
            (0, 0, 0)
        } else {
            let cs = &cpu.legacy.segments[SegmentId::Cs as usize];
            (cs.base, cs.limit, cs.attributes)
        },
    }
}

fn frozen_decode_key(
    owner_id: u64,
    context_id: u64,
    model: LegacyCpuModel,
    context: MachineContext,
    cpu: &CpuState,
    linear_fetch: u32,
) -> LegacyBlockKey {
    LegacyBlockKey {
        owner_id,
        context_id,
        model_semantics_id: model.model_semantics_id,
        decode_bits: context.default_operand_bits,
        stack_bits: context.stack_address_bits,
        regime: context.regime,
        decode_ip: cpu.rip as u32,
        linear_fetch,
        mxcsr_mode: cpu.mxcsr & crate::jit_abi::fp::MODE_MASK,
    }
}

/// Every `MachineContext` the flags word can see (each field's values),
/// under each A20 and CR0 and noisy inputs no flag names.
fn sweep(mut each: impl FnMut(MachineContext, &CpuState)) {
    use MachineRegime::{Protected, Real, Virtual8086};
    let mut noise = 0x9e37_79b9u32;
    for regime in [Real, Protected, Virtual8086] {
        for class in [Direct, Checked, Flat32, Segmented] {
            for widths in 0..8u8 {
                for cpl in 0..4 {
                    for paging in [false, true] {
                        let bits = |bit: u8| if widths >> bit & 1 != 0 { 32 } else { 16 };
                        let context = MachineContext {
                            segment_class: class,
                            generation: CpuGeneration::I386,
                            regime,
                            default_operand_bits: bits(0),
                            default_address_bits: bits(1),
                            stack_address_bits: bits(2),
                            cpl,
                            paging_enabled: paging,
                        };
                        for state in 0..4u32 {
                            noise ^= noise << 13;
                            noise ^= noise >> 17;
                            noise ^= noise << 5;
                            let mut cpu = CpuState::legacy_real_entry([0; 6]);
                            cpu.legacy.a20_enabled = (state & 1) as u8;
                            cpu.legacy.cr0 = (noise & !(1 << 18)) | (state >> 1) << 18;
                            cpu.mxcsr = noise.rotate_left(7);
                            cpu.rip = u64::from(noise.rotate_left(3));
                            let cs = &mut cpu.legacy.segments[0];
                            (cs.base, cs.limit) = (noise.rotate_left(11), noise.rotate_left(19));
                            cs.attributes = noise as u16 & 0xf0ff;
                            each(context, &cpu);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn unit_flags_and_edge_keep_their_layout() {
    // Generated code compares these words: the shape reproduces them bit
    // for bit, for every context field value and noise in the rest.
    let places = [
        (0, 0),
        (0x1234_5678, 0x9abc_d000),
        (0xffff_ffff, 0xff_ffff_ffff),
        (0x8000_0fff, 0x10_0000),
    ];
    let mut count = 0;
    sweep(|context, cpu| {
        let shape = CodeShape::new(context, cpu, 0x17);
        let flags = frozen_key_flags(context, cpu);
        assert_eq!(shape.unit_flags(), flags, "{context:?}");
        for (linear, bus) in places {
            assert_eq!(shape.edge(linear, bus), frozen_edge_key(flags, linear, bus));
        }
        count += 1;
    });
    assert_eq!(count, 3 * 4 * 8 * 4 * 2 * 4);
    // And by value: protected, CS.D, address, SS.B 32, Flat32, CPL 3, PG,
    // A20, AM; then that state's edge at a linear and a bus page.
    let mut cpu = CpuState::legacy_real_entry([0; 6]);
    cpu.legacy.a20_enabled = 1;
    cpu.legacy.cr0 = 1 | 1 << 18 | 1 << 31;
    let context = MachineContext {
        segment_class: Flat32,
        generation: CpuGeneration::I386,
        regime: MachineRegime::Protected,
        default_operand_bits: 32,
        default_address_bits: 32,
        stack_address_bits: 32,
        cpl: 3,
        paging_enabled: true,
    };
    let shape = CodeShape::new(context, &cpu, 0);
    assert_eq!(shape.unit_flags(), 0x3e5d);
    assert_eq!(shape.edge(0x1234_5678, 0x9abc_d000), 0x26_af34_48d1_7e5d);
    let unpaged = CodeShape {
        paging: false,
        ..shape
    };
    assert_eq!(unpaged.edge(0x1234_5678, 0x9abc_d000), 0x365d);
}

#[test]
fn private_direct_and_unit_keys_keep_their_values() {
    let model = LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 0x114,
    };
    let mut n = 0u64;
    sweep(|context, cpu| {
        n += 1;
        let shape = CodeShape::new(context, cpu, model.model_semantics_id);
        assert_eq!(shape, CodeShape::live(context, cpu, Some(model)));
        let linear = (cpu.rip as u32).rotate_left(5);
        assert_eq!(
            shape.private_key(n, !n, cpu.rip as u32, linear),
            frozen_decode_key(n, !n, model, context, cpu, linear)
        );
        let bus = n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20;
        let a20 = cpu.legacy.a20_enabled != 0;
        assert_eq!(
            shape.direct_key(bus),
            crate::cache::BlockKey::machine_direct(bus, cpu.mxcsr, a20)
        );
        let ir = IrBlock {
            ops: Vec::new(),
            guest_start: cpu.rip,
            temp_count: 0,
            guest_len: (n % 61) as u32,
            icount: (n % 7) as u32,
            mode: crate::CpuMode::Real16,
            legacy_context: Some(context),
            link_exit: false,
        };
        let id = compiled::machine_model_id(Some(model), context.generation);
        assert_eq!(
            compiled::machine_key(&ir, bus, context, cpu, id),
            frozen_machine_key(&ir, bus, context, cpu, model.model_semantics_id)
        );
    });
}

type Edit = fn(&mut CodeShape);
/// Each edit changes one field; the letters name the projections that read
/// it: f `unit_flags`, e `edge`, p `private_key`, d `direct_key`, u
/// `unit_key`. An omitted field is named elsewhere in the same key or does
/// not change the lift; each projection's test says which.
const FIELDS: [(&str, &str, Edit); 14] = [
    ("model", "pu", |s| s.model ^= 1),
    ("regime", "fepu", |s| s.regime = MachineRegime::Virtual8086),
    ("cs.d operand", "fepu", |s| s.operand_bits ^= 48),
    ("cs.d address", "feu", |s| s.address_bits ^= 48),
    ("ss.b", "fepu", |s| s.stack_bits ^= 48),
    ("class", "feu", |s| s.class = Checked),
    ("cpl", "feu", |s| s.cpl ^= 3),
    ("cr0.pg", "feu", |s| s.paging ^= true),
    ("a20", "fedu", |s| s.a20 ^= true),
    ("cr0.am", "feu", |s| s.alignment_mask ^= true),
    ("fp mode", "pdu", |s| s.fp_mode ^= 0x6000),
    ("cs.base", "u", |s| s.code_segment.0 ^= 0x10),
    ("cs.limit", "u", |s| s.code_segment.1 ^= 1),
    ("cs.attributes", "u", |s| s.code_segment.2 ^= 0x4000),
];

/// A paged protected Segmented shape: every projection reads a field here.
const BASE: CodeShape = CodeShape {
    model: 0x17,
    regime: MachineRegime::Protected,
    operand_bits: 16,
    address_bits: 16,
    stack_bits: 32,
    class: Segmented,
    cpl: 0,
    paging: true,
    a20: true,
    alignment_mask: false,
    fp_mode: 0,
    code_segment: (0x1000, 0xffff, 0x9b),
};

fn names_exactly(letter: char, base: CodeShape, project: impl Fn(&CodeShape) -> String) {
    let before = project(&base);
    for (field, readers, edit) in FIELDS {
        let mut changed = base;
        edit(&mut changed);
        assert_ne!(changed, base, "{field}");
        let names = readers.contains(letter) && !(letter == 'u' && unit_flat_cs(&base, field));
        assert_eq!(project(&changed) != before, names, "{letter} {field}");
    }
}

/// A Flat32 unit key names no CS cache: the class implies it.
fn unit_flat_cs(base: &CodeShape, field: &str) -> bool {
    base.class == Flat32 && field.starts_with("cs.") && !field.starts_with("cs.d")
}

// Omits the model (the unit key names it, and a VM's model is fixed before
// any vCPU), the FP mode (no Machine lift reads it: `fp_mode_and_am_leave_
// the_lift_byte_equal`) and the CS cache (the unit key and every chain edge's
// descriptor, `MachineEdge::code_segment`, name it).
#[test]
fn unit_flags_names_exactly_its_fields() {
    names_exactly('f', BASE, |s| format!("{:x}", s.unit_flags()));
}

// As `unit_flags`, and the place's linear page and bus frame when paged.
#[test]
fn edge_names_exactly_its_fields() {
    let at = |s: &CodeShape, linear, bus| s.edge(linear, bus);
    names_exactly('e', BASE, |s| {
        format!("{:x}", at(s, 0x1234_5678, 0x9abc_d000))
    });
    let unpaged = CodeShape {
        paging: false,
        ..BASE
    };
    assert_ne!(at(&BASE, 0x1000, 0x1000), at(&BASE, 0x2000, 0x1000));
    assert_ne!(at(&BASE, 0x1000, 0x1000), at(&BASE, 0x1000, 0x2000));
    assert_eq!(at(&unpaged, 0x1000, 0x1000), at(&unpaged, 0x2000, 0x3000));
}

// Omits CS.D's address width, the class, CPL, PG, A20, AM and the CS cache:
// the key's context identity names each (`LegacyContextStamp`, pinned field
// by field by `identity_comparisons_name_exactly_their_projection`), and the
// paged proof key adds the class itself (`paging::Key`).
#[test]
fn private_key_names_exactly_its_fields() {
    names_exactly('p', BASE, |s| format!("{:?}", s.private_key(1, 2, 3, 4)));
}

// Omits the model (one per VM, fixed before any vCPU), what a shared hit
// guards (`resolve_direct`: the decode IP and the `MachineContext`, which
// holds the regime, CS.D, SS.B, the class, CPL and PG), the CS cache (the
// Direct class, the bus address, IP and A20 determine it) and AM (real mode
// is CPL 0, so no lift reads it: `fp_mode_and_am_leave_the_lift_byte_equal`).
#[test]
fn direct_key_names_exactly_its_fields() {
    names_exactly('d', BASE, |s| format!("{:?}", s.direct_key(0x1000)));
}

// Names every field, but a Flat32 unit's CS cache, which the class implies
// (`flat32_cs_cache_leaves_the_lift_byte_equal`).
#[test]
fn unit_key_names_exactly_its_fields() {
    let place = CodePlace {
        decode_ip: 0x10,
        linear: 0x1010,
        bus: 0x1010,
        extent: (5, 2),
    };
    let project = |s: &CodeShape| format!("{:?}", s.unit_key(&place));
    names_exactly('u', BASE, project);
    let flat = CodeShape {
        class: Flat32,
        operand_bits: 32,
        address_bits: 32,
        code_segment: (0, u32::MAX, 0x409b),
        ..BASE
    };
    names_exactly('u', flat, project);
    let key = BASE.unit_key(&place);
    for (field, other) in [
        (
            "decode ip",
            CodePlace {
                decode_ip: 0x11,
                ..place
            },
        ),
        (
            "bus",
            CodePlace {
                bus: 0x2010,
                ..place
            },
        ),
        (
            "length",
            CodePlace {
                extent: (6, 2),
                ..place
            },
        ),
        (
            "icount",
            CodePlace {
                extent: (5, 3),
                ..place
            },
        ),
    ] {
        assert_ne!(BASE.unit_key(&other), key, "{field}");
    }
    // The linear address is the edge's; the unit names the bus address.
    assert_eq!(BASE.unit_key(&CodePlace { linear: 0, ..place }), key);
}

/// A small corpus: integer and stack ops, a memory operand, x87 arithmetic
/// and a string op, each ending in a jump.
const CORPUS: [&[u8]; 3] = [
    b"\xb8\x01\x00\x03\x06\x20\x00\x50\x58\xeb\xfe",
    b"\xd9\xe8\xd8\xc0\xdd\xd8\xeb\xfe",
    b"\xf3\xa4\xeb\xfe",
];

/// The IR a fresh VM of `model` lifts at 1000h for `state`, by the
/// dispatcher's own resolvers (Direct, Flat32 and Segmented).
fn lifted(model: crate::CpuModel, code: &[u8], state: &CpuState) -> String {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(model);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu = state.clone();
    cpu.legacy_execution = Some(Box::new(Execution::new()));
    let legacy = cpu.legacy_model.unwrap();
    let context = derive_legacy_context(legacy, &cpu.cpu).unwrap();
    let exit_word = cpu.exit_request.word.clone();
    let ir = if context.segment_class == Direct {
        let physical = u64::from(cpu.cpu.legacy.segments[0].base) + cpu.cpu.rip;
        resolve_direct(&vm, &mut cpu, context, &exit_word, physical)
            .unwrap()
            .0
    } else {
        let execution = cpu.legacy_execution.as_mut().unwrap();
        (execution.resolve_flat32(&vm, &cpu.cpu, legacy, context, &exit_word))
            .unwrap()
            .0
    };
    assert!(ir.icount > 0, "{ir:?}");
    format!("{:?}/{ir:?}", context.segment_class)
}

/// Real-mode Direct, protected Segmented (16-bit CS) and Flat32 at CPL 0.
fn states() -> [CpuState; 3] {
    let real = CpuState {
        rip: 0x1000,
        ..CpuState::legacy_real_entry([0; 6])
    };
    let mut flat = real.clone();
    flat.legacy.cr0 = 1;
    flat.legacy.a20_enabled = 1;
    for (i, cache) in flat.legacy.segments.iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    let mut segmented = flat.clone();
    segmented.legacy.segments[0].attributes = 0x9b;
    [real, segmented, flat]
}

#[test]
fn fp_mode_and_am_leave_the_lift_byte_equal() {
    // The FP mode no unit flag or edge names; AM no Direct key names.
    for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
        for code in CORPUS {
            for (i, state) in states().into_iter().enumerate() {
                let before = lifted(model, code, &state);
                assert!(before.starts_with(["Direct", "Segmented", "Flat32"][i]));
                for mxcsr in [0x1f80 | 0x6000, 0x1f80 | 0x8040, 0xffff] {
                    let fp = CpuState {
                        mxcsr,
                        ..state.clone()
                    };
                    assert_eq!(
                        lifted(model, code, &fp),
                        before,
                        "{model:?} mxcsr {mxcsr:x}"
                    );
                }
                if i == 0 {
                    let mut am = state.clone();
                    am.legacy.cr0 |= 1 << 18;
                    assert_eq!(lifted(model, code, &am), before, "{model:?} AM");
                }
            }
        }
    }
}

#[test]
fn flat32_cs_cache_leaves_the_lift_byte_equal() {
    // What a Flat32 CS cache can still vary in: the accessed and the
    // granularity bits (`legacy::flat32_cache` at CPL 0).
    for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
        for code in CORPUS {
            let flat = states()[2].clone();
            let before = lifted(model, code, &flat);
            for bits in [1, 0x8000, 0x8001] {
                let mut changed = flat.clone();
                changed.legacy.segments[0].attributes ^= bits;
                assert_eq!(lifted(model, code, &changed), before, "{model:?} {bits:x}");
            }
        }
    }
}

#[test]
fn the_lift_reads_am_at_cpl_3() {
    // The control for the byte-equal witnesses: where a key names AM, the
    // lift reads it (the 486 alignment gate at CPL 3, `lift::legacy`).
    let mut flat = states()[2].clone();
    flat.legacy.cpl = 3;
    for (i, cache) in flat.legacy.segments.iter_mut().enumerate() {
        cache.attributes = if i == 0 { 0x40fb } else { 0x40f3 };
    }
    let mut am = flat.clone();
    am.legacy.cr0 |= 1 << 18;
    for code in CORPUS {
        let model = crate::CpuModel::I80486Dx;
        assert!(lifted(model, code, &flat).starts_with("Flat32"));
        assert_ne!(lifted(model, code, &am), lifted(model, code, &flat));
    }
}
