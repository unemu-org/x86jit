use super::*;

#[test]
fn published_tables_end_at_the_last_instruction_marker() {
    let mut ir = IrBlock {
        ops: vec![IrOp::InsnStart { guest_addr: 0x1000 }],
        guest_start: 0x1000,
        temp_count: 0,
        guest_len: 1,
        icount: 1,
        mode: crate::CpuMode::Compat32,
        legacy_context: None,
        link_exit: false,
    };
    for count in 1..=32 {
        ir.ops
            .extend((0..12).map(|_| IrOp::SetCf { value: Some(false) }));
        let mut reference = Vec::new();
        lanes_into(&ir, &mut reference);
        let published = lanes(&ir);
        assert_eq!(published.len(), ir.ops.len() - 12);
        for (at, op) in ir.ops.iter().enumerate() {
            if matches!(op, IrOp::InsnStart { .. }) {
                assert_eq!(
                    format!("{:?}", published[at]),
                    format!("{:?}", reference[at])
                );
            }
        }
        assert_eq!(published[published.len() - 1].end as usize, ir.ops.len());
        ir.ops.push(IrOp::InsnStart {
            guest_addr: 0x1000 + count,
        });
        ir.guest_len += 1;
        ir.icount += 1;
    }
}

/// Each field an instruction writes is in the group named here: an
/// image of that group (and the core) reverts an edit of it, an image of
/// every other group does not. With every group the images revert every
/// field but the excluded ones. The capture names every `CpuState`
/// field, so a new one must be placed.
#[test]
fn instruction_images_restore_every_field_an_instruction_writes() {
    let base = CpuState::default();
    let rolled_back = |changed: &CpuState, groups| {
        let mut changed = changed.clone();
        Destinations::of(&base, groups).restore(&mut changed);
        Ledger::of(&base, groups).restore(&mut changed);
        format!("{changed:?}") == format!("{base:?}")
    };
    const GROUPS: [Groups; 6] = [
        Groups::IO,
        Groups::SEGMENTS,
        Groups::TABLES,
        Groups::CONTROL,
        Groups::X87,
        Groups::LEDGER,
    ];
    macro_rules! restored {
        ($($group:ident: $edit:expr),* $(,)?) => {$({
            let mut changed = base.clone();
            let edit: fn(&mut CpuState) = $edit;
            edit(&mut changed);
            let what = stringify!($edit);
            assert_ne!(format!("{changed:?}"), format!("{base:?}"), "{what}");
            assert!(rolled_back(&changed, Groups::ALL), "{what}");
            assert!(rolled_back(&changed, Groups::$group), "{what}");
            for other in GROUPS.into_iter().filter(|&g| g != Groups::$group) {
                let rest = Groups(Groups::ALL.0 & !other.0);
                assert_eq!(
                    rolled_back(&changed, rest),
                    Groups::$group != other,
                    "{what} without {other:?}"
                );
            }
        })*};
    }
    restored!(
        CORE: |c| c.gpr[15] = 1,
        CORE: |c| c.rip = 1,
        CORE: |c| c.flags.cf = !c.flags.cf,
        CORE: |c| c.flags.set_pf(!c.flags.pf()),
        CORE: |c| c.flags.set_af(!c.flags.af()),
        CORE: |c| c.flags.if_ = !c.flags.if_,
        CORE: |c| c.rflags_system ^= 0x10000,
        CORE: |c| c.legacy.cr2 ^= 1,
        IO: |c| c.pending_port_in = Some(1),
        IO: |c| {
            c.port_string_in = Some(crate::state::PortStringIn {
                rip: 1,
                next_ip: 2,
                instruction_end: 2,
                base: 0,
                offset: 0,
                next_index: 0,
                next_count: 0,
                addr_bits: 32,
                elem: 1,
                rep: false,
                value: None,
            })
        },
        SEGMENTS: |c| c.cs ^= 1,
        SEGMENTS: |c| c.ds ^= 1,
        SEGMENTS: |c| c.es ^= 1,
        SEGMENTS: |c| c.ss ^= 1,
        SEGMENTS: |c| c.fs ^= 1,
        SEGMENTS: |c| c.gs ^= 1,
        SEGMENTS: |c| c.fs_base = 1,
        SEGMENTS: |c| c.gs_base = 1,
        SEGMENTS: |c| c.legacy.segments[5].base ^= 1,
        SEGMENTS: |c| c.legacy.cpl ^= 3,
        SEGMENTS: |c| c.legacy.reset_fetch ^= 1,
        TABLES: |c| c.legacy.gdtr.limit ^= 1,
        TABLES: |c| c.legacy.idtr.base ^= 1,
        TABLES: |c| c.legacy.ldtr.selector ^= 4,
        TABLES: |c| c.legacy.tr.cache.limit ^= 1,
        TABLES: |c| c.task_io_map_base ^= 1,
        TABLES: |c| c.task_debug_trap ^= 1,
        CONTROL: |c| c.legacy.cr0 ^= 8,
        CONTROL: |c| c.legacy.cr3 ^= 0x1000,
        CONTROL: |c| c.legacy.a20_enabled ^= 1,
        CONTROL: |c| c.legacy.reserved ^= 1,
        CONTROL: |c| c.debug_test_registers[7] ^= 1,
        CONTROL: |c| c.fpu_emulation = !c.fpu_emulation,
        CONTROL: |c| c.features = crate::features::GuestCpuFeatures::empty(),
        CONTROL: |c| c.machine_flags_mask ^= 1,
        CONTROL: |c| c.source_id ^= 1,
        CONTROL: |c| c.random_state ^= 1,
        X87: |c| c.fpr[7][9] = 1,
        X87: |c| c.fpu_top ^= 1,
        X87: |c| c.fpu_cw ^= 1,
        X87: |c| c.fpu_pad ^= 1,
        X87: |c| c.fpu_empty ^= 1,
        X87: |c| c.fpu_sw ^= 1,
        X87: |c| c.fpu_fip ^= 1,
        X87: |c| c.fpu_fdp ^= 1,
        X87: |c| c.fpu_fop ^= 1,
        X87: |c| c.fpu_fcs ^= 1,
        X87: |c| c.fpu_fds ^= 1,
        X87: |c| c.x87_precision = crate::state::X87Precision::Extended,
        X87: |c| c.x87_pointer_model = crate::state::X87PointerModel::Amd,
        X87: |c| c.fpu_model = crate::state::FpuModel::None,
        X87: |c| c.mxcsr ^= 1,
        X87: |c| c.numeric_error_route = crate::state::NumericErrorRoute::External,
        X87: |c| c.external_numeric_error.held = !c.external_numeric_error.held,
        // The ledger's head is in every image, beside the core.
        CORE: |c| c.pending_mmio = Some(1),
        CORE: |c| c.pending_mmio_write = true,
        CORE: |c| c.mmio_parts_len = 1,
        CORE: |c| c.mmio_parts_rip = 1,
        CORE: |c| c.mmio_retry_active = true,
        CORE: |c| c.mmio_retry_cs = 1,
        LEDGER: |c| c.mmio_parts[63] = (1, 2),
    );
    // The destinations alone keep the ledger: a consumed device answer
    // stays consumed (`restore_destinations`).
    let mut changed = base.clone();
    changed.gpr[0] = 1;
    changed.mmio_parts_len = 1;
    changed.pending_mmio = Some(2);
    Destinations::of(&base, Groups::ALL).restore(&mut changed);
    assert_eq!(changed.gpr[0], 0);
    assert_eq!((changed.mmio_parts_len, changed.pending_mmio), (1, Some(2)));
}

/// `Groups::written` of real lifts: the transaction lane's common
/// instructions copy the core only; a segment load, a table or control
/// register load and an x87 operand add their group; a far transfer
/// through a descriptor, an event, a task switch and port input take
/// every group. The ledger's entries join wherever a completion is
/// pending, the port handoff wherever one is in flight.
#[test]
fn written_names_the_groups_of_each_instruction() {
    let mut cpu = CpuState::default();
    cpu.legacy.cr0 = 0x8000_0011;
    cpu.legacy.a20_enabled = 1;
    for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x9b } else { 0x93 } | 0x4000 | 0x8000;
    }
    let model = crate::CpuModel::I80386.legacy_model();
    let context = legacy::derive_legacy_context(model, &cpu).unwrap();
    let tasks = tasks::SwitchState::default();
    let written = |bytes: &[u8], cpu: &CpuState| {
        let ir = crate::lift::legacy::instruction(bytes, 0x1000, context)
            .unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}"));
        Groups::written(Groups::of_ops(&ir.ops), cpu, &tasks)
    };
    let seg = Groups::SEGMENTS.with(Groups::LEDGER);
    let cases: &[(&str, &[u8], Groups)] = &[
        ("push m", &[0xff, 0x36], Groups::CORE),
        ("pop m", &[0x8f, 0x07], Groups::CORE),
        ("call rel", &[0xe8, 0, 1, 0, 0], Groups::CORE),
        ("ret", &[0xc3], Groups::CORE),
        ("ret imm", &[0xc2, 8, 0], Groups::CORE),
        ("pushad", &[0x60], Groups::CORE),
        ("popad", &[0x61], Groups::CORE),
        ("pushfd", &[0x9c], Groups::CORE),
        ("popfd", &[0x9d], Groups::CORE),
        ("movsd", &[0xa5], Groups::CORE),
        ("rep movsb", &[0xf3, 0xa4], Groups::CORE),
        ("cmpsd", &[0xa7], Groups::CORE),
        ("leave", &[0xc9], Groups::CORE),
        ("add m", &[0x01, 0x07], Groups::CORE),
        ("xchg m", &[0x87, 0x06], Groups::CORE),
        ("bound", &[0x62, 0x06], Groups::ALL),
        ("enter", &[0xc8, 0x10, 0, 2], Groups::LEDGER),
        ("sgdt", &[0x0f, 0x01, 0x06], Groups::CORE),
        ("mov fs m", &[0x8e, 0x26], seg),
        ("pop ds", &[0x1f], seg),
        ("lgs", &[0x0f, 0xb5, 0x06], seg),
        ("retf", &[0xcb], seg),
        ("lgdt", &[0x0f, 0x01, 0x16], Groups::TABLES),
        ("lidt", &[0x0f, 0x01, 0x1e], Groups::TABLES),
        (
            "lldt m",
            &[0x0f, 0x00, 0x16],
            Groups::TABLES.with(Groups::LEDGER),
        ),
        (
            "ltr m",
            &[0x0f, 0x00, 0x1e],
            Groups::TABLES.with(Groups::LEDGER),
        ),
        (
            "lmsw m",
            &[0x0f, 0x01, 0x36],
            Groups::CONTROL.with(Groups::SEGMENTS),
        ),
        ("fld m64", &[0xdd, 0x06], Groups::X87),
        ("fnstenv", &[0xd9, 0x36], Groups::X87),
        ("fldcw", &[0xd9, 0x2e], Groups::X87),
        ("call far m", &[0xff, 0x1e], Groups::ALL),
        ("jmp tss", &[0xea, 0, 0, 0, 0, 0x20, 0], Groups::ALL),
        ("iretd", &[0xcf], seg),
        ("int", &[0xcd, 0x30], Groups::ALL),
        ("in", &[0xec], Groups::IO),
        ("out", &[0xee], Groups::IO),
        ("hlt", &[0xf4], Groups::CORE),
        ("mov r cr0", &[0x0f, 0x20, 0xc0], Groups::CORE),
        (
            "mov cr0 r",
            &[0x0f, 0x22, 0xc0],
            Groups::CONTROL.with(Groups::SEGMENTS),
        ),
        (
            "mov cr3 r",
            &[0x0f, 0x22, 0xd8],
            Groups::CONTROL.with(Groups::SEGMENTS),
        ),
        (
            "clts",
            &[0x0f, 0x06],
            Groups::CONTROL.with(Groups::SEGMENTS),
        ),
        ("mov r dr7", &[0x0f, 0x21, 0xf8], Groups::CORE),
        ("mov dr0 r", &[0x0f, 0x23, 0xc0], Groups::CONTROL),
        ("insb", &[0x6c], Groups::ALL),
    ];
    let mut answered = cpu.clone();
    answered.pending_mmio = Some(1);
    let mut acknowledged = cpu.clone();
    acknowledged.pending_mmio_write = true;
    let mut retrying = cpu.clone();
    retrying.begin_mmio_retry(0x1000);
    let mut port = cpu.clone();
    port.pending_port_in = Some(1);
    // NT set: an IRET is a task return.
    let mut nested = cpu.clone();
    nested.rflags_system |= 0x4000;
    assert_eq!(written(&[0xcf], &nested), Groups::ALL);
    assert_eq!(written(&[0xcb], &nested), seg);
    for &(name, bytes, groups) in cases {
        assert_eq!(written(bytes, &cpu), groups, "{name}");
        for live in [&answered, &acknowledged, &retrying] {
            assert_eq!(written(bytes, live), groups.with(Groups::LEDGER), "{name}");
        }
        assert_eq!(written(bytes, &port), groups.with(Groups::IO), "{name}");
    }
}

/// `supported` admits no op that writes the vector register file, which
/// `Destinations` leaves out. Every op of the scalar and x87 lifts below
/// writes none; each vector-writing instruction below lifts to at least
/// one op of another kind, and `supported` must refuse every such op.
#[test]
fn supported_admits_no_vector_op() {
    use crate::lift::{lift_one, CpuMode, FetchAddr};
    use crate::{Memory, MemoryModel, Prot, RegionKind};
    const AT: u64 = 0x1000;
    let lift = |bytes: &[u8]| {
        let mut mem = Memory::new(MemoryModel::Flat { size: 0x4000 });
        mem.map(0, 0x4000, Prot::RWX, RegionKind::Ram).unwrap();
        mem.write_bytes(AT, bytes).unwrap();
        lift_one(&mem, FetchAddr::flat(AT), CpuMode::Long64).map(|ir| ir.ops)
    };
    let scalar: &[&[u8]] = &[
        &[0x01, 0xc8],             // add eax, ecx
        &[0x01, 0x08],             // add [rax], ecx
        &[0x13, 0x08],             // adc ecx, [rax]
        &[0x2b, 0xc8],             // sub ecx, eax
        &[0x1b, 0xc8],             // sbb ecx, eax
        &[0x21, 0xc8],             // and eax, ecx
        &[0x09, 0xc8],             // or eax, ecx
        &[0x31, 0xc8],             // xor eax, ecx
        &[0x8b, 0x08],             // mov ecx, [rax]
        &[0x89, 0x08],             // mov [rax], ecx
        &[0x0f, 0xb6, 0xc8],       // movzx ecx, al
        &[0x0f, 0xbe, 0xc8],       // movsx ecx, al
        &[0xd3, 0xe0],             // shl eax, cl
        &[0xd3, 0xe8],             // shr eax, cl
        &[0xd3, 0xf8],             // sar eax, cl
        &[0xd3, 0xc0],             // rol eax, cl
        &[0xd3, 0xc8],             // ror eax, cl
        &[0xd3, 0xd0],             // rcl eax, cl
        &[0xd3, 0xd8],             // rcr eax, cl
        &[0x0f, 0xa5, 0xc8],       // shld eax, ecx, cl
        &[0xf7, 0xe1],             // mul ecx
        &[0xf7, 0xf1],             // div ecx
        &[0x0f, 0xaf, 0xc1],       // imul eax, ecx
        &[0x0f, 0xbc, 0xc1],       // bsf eax, ecx
        &[0x0f, 0xa3, 0xc8],       // bt eax, ecx
        &[0x0f, 0xab, 0x08],       // bts [rax], ecx
        &[0x0f, 0x94, 0xc0],       // sete al
        &[0x74, 0x00],             // je
        &[0x50],                   // push rax
        &[0x58],                   // pop rax
        &[0xe8, 0, 0, 0, 0],       // call
        &[0xc3],                   // ret
        &[0xf3, 0xa4],             // rep movsb
        &[0xab],                   // stosd
        &[0xf0, 0x0f, 0xc1, 0x08], // lock xadd [rax], ecx
        &[0x0f, 0xb1, 0x08],       // cmpxchg [rax], ecx
        &[0x0f, 0xc8],             // bswap eax
        &[0x9f],                   // lahf
        &[0x9e],                   // sahf
        &[0xf8],                   // clc
        &[0xfc],                   // cld
        &[0x98],                   // cwde
        &[0xdd, 0x00],             // fld qword [rax]
        &[0xdd, 0x18],             // fstp qword [rax]
        &[0xd8, 0xc1],             // fadd st0, st1
        &[0xd9, 0x30],             // fnstenv [rax]
    ];
    let known: std::collections::HashSet<_> = scalar
        .iter()
        .flat_map(|bytes| lift(bytes).unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}")))
        .map(|op| std::mem::discriminant(&op))
        .collect();
    let vector: &[&[u8]] = &[
        &[0x0f, 0x28, 0xc1],                   // movaps xmm0, xmm1
        &[0x0f, 0x28, 0x00],                   // movaps xmm0, [rax]
        &[0x0f, 0x58, 0xc1],                   // addps xmm0, xmm1
        &[0x66, 0x0f, 0xef, 0xc1],             // pxor xmm0, xmm1
        &[0x66, 0x0f, 0x6e, 0xc0],             // movd xmm0, eax
        &[0x66, 0x0f, 0xc4, 0xc0, 0x01],       // pinsrw xmm0, eax, 1
        &[0x66, 0x0f, 0x70, 0xc1, 0x1b],       // pshufd xmm0, xmm1, 1bh
        &[0xf2, 0x0f, 0x2a, 0xc0],             // cvtsi2sd xmm0, eax
        &[0x66, 0x0f, 0x38, 0xdc, 0xc1],       // aesenc xmm0, xmm1
        &[0x0f, 0xae, 0x08],                   // fxrstor [rax]
        &[0x0f, 0xae, 0x28],                   // xrstor [rax]
        &[0xc5, 0xf0, 0x58, 0xc2],             // vaddps xmm0, xmm1, xmm2
        &[0xc5, 0xf4, 0x58, 0xc2],             // vaddps ymm0, ymm1, ymm2
        &[0xc5, 0xfe, 0x6f, 0x00],             // vmovdqu ymm0, [rax]
        &[0xc5, 0xf8, 0x77],                   // vzeroupper
        &[0xc4, 0xe2, 0x7d, 0x58, 0xc1],       // vpbroadcastd ymm0, xmm1
        &[0xc5, 0xf8, 0x92, 0xc8],             // kmovw k1, eax
        &[0x62, 0xf1, 0x75, 0x48, 0xef, 0xc2], // vpxord zmm0, zmm1, zmm2
    ];
    for bytes in vector {
        let ops = lift(bytes).unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}"));
        let own: Vec<_> = ops
            .iter()
            .filter(|op| !known.contains(&std::mem::discriminant(*op)))
            .collect();
        assert!(
            !own.is_empty(),
            "{bytes:02x?} lifts to scalar ops only: {ops:?}"
        );
        for op in own {
            assert!(!supported(op), "{bytes:02x?}: Machine admits {op:?}");
        }
    }
}

/// The lane classes of one instruction's ops (`classify`), for the
/// shapes the lifter gives register, load, store, read-modify-write,
/// near RET and MOV Sreg instructions.
#[test]
fn classify_names_each_lane_shape() {
    use crate::ir::{MemOrder, MemoryAccess, Temp};
    use crate::state::Reg;
    let start = || IrOp::InsnStart { guest_addr: 0 };
    let read = |dst: Temp, reg| IrOp::ReadReg { dst, reg };
    let address = |dst: Temp, offset, segment, bytes, access| {
        IrOp::Legacy(L::Flat32Address {
            dst,
            segment,
            offset,
            bytes,
            access,
        })
    };
    let load = |dst: Temp, addr| IrOp::Load {
        fault: MemoryAccess::new(4, false, false),
        dst,
        addr,
        size: 4,
    };
    let store = |addr, src, size| IrOp::Store {
        fault: MemoryAccess::new(4, false, false),
        addr,
        src,
        size,
        order: MemOrder::None,
    };
    let add = |dst: Temp, a, b, set_flags| IrOp::Add {
        dst,
        a,
        b,
        size: 4,
        set_flags,
    };
    let write = |src| IrOp::WriteReg {
        reg: Reg::Rax,
        src,
        size: 4,
    };
    let (t0, t1, t2) = (Val::Temp(0), Val::Temp(1), Val::Temp(2));
    let ds = |access| address(1, t0, SegmentId::Ds, 4, access);
    // ADD EAX, ECX
    assert_eq!(
        classify(&[
            start(),
            read(0, Reg::Rax),
            read(1, Reg::Rcx),
            add(2, t0, t1, FlagMask::ALL),
            write(t2),
        ]),
        Class::Registers
    );
    // MOV EAX, [ECX]
    let ops = [
        start(),
        read(0, Reg::Rcx),
        ds(AccessKind::Read),
        load(2, t1),
        write(t2),
    ];
    assert_eq!(
        classify(&ops),
        Class::Fast {
            write: false,
            rmw: false
        }
    );
    // MOV [ECX], EAX
    let ops = [
        start(),
        read(0, Reg::Rcx),
        ds(AccessKind::Write),
        read(2, Reg::Rax),
        store(t1, t2, 4),
    ];
    assert_eq!(
        classify(&ops),
        Class::Fast {
            write: true,
            rmw: false
        }
    );
    // ADD [ECX], EAX: one Store to the operand the Load read.
    let rmw = |addr, size| {
        [
            start(),
            read(0, Reg::Rcx),
            ds(AccessKind::Write),
            load(2, t1),
            IrOp::ReadReg {
                dst: 3,
                reg: Reg::Rax,
            },
            add(4, t2, Val::Temp(3), FlagMask::ALL),
            store(addr, Val::Temp(4), size),
        ]
    };
    assert_eq!(
        classify(&rmw(t1, 4)),
        Class::Fast {
            write: true,
            rmw: true
        }
    );
    // A Store elsewhere, or of another width, is a second operand: the
    // TLB lane proves both, the read before the write.
    assert_eq!(classify(&rmw(t0, 4)), Class::Tlb);
    assert_eq!(classify(&rmw(t1, 2)), Class::Tlb);
    // A flag-setting op before the operand changes more than temporaries.
    assert_eq!(
        classify(&[
            start(),
            read(0, Reg::Rcx),
            add(1, t0, t0, FlagMask::ALL),
            load(2, t1),
            write(t2),
        ]),
        Class::Tlb
    );
    // Two loads.
    assert_eq!(
        classify(&[
            start(),
            read(0, Reg::Rcx),
            load(1, t0),
            load(2, t0),
            write(t2),
        ]),
        Class::Tlb
    );
    // An access after a store could miss after a write: the transaction.
    assert_eq!(
        classify(&[
            start(),
            read(0, Reg::Rcx),
            store(t0, t0, 4),
            load(1, t0),
            write(t1),
        ]),
        Class::Transaction
    );
    assert_eq!(
        classify(&[
            start(),
            read(0, Reg::Rcx),
            store(t0, t0, 4),
            store(t0, t0, 2)
        ]),
        Class::Transaction
    );
    // After the write, only an op that cannot exit: the lane cannot
    // undo RAM. A store then a target check is `Fast`, not a TLB shape.
    assert!(tlb_shape(&[
        start(),
        read(0, Reg::Rcx),
        store(t0, t0, 4),
        write(t0)
    ]));
    assert!(!tlb_shape(&[
        start(),
        read(0, Reg::Rcx),
        store(t0, t0, 4),
        IrOp::Jump { target: t0 },
    ]));
    assert_eq!(
        classify(&[
            start(),
            read(0, Reg::Rcx),
            store(t0, t0, 4),
            address(1, t0, SegmentId::Ds, 4, AccessKind::Read),
        ]),
        Class::Transaction
    );
    // An op of another helper (ENTER) has no TLB lane.
    assert_eq!(
        classify(&[
            start(),
            IrOp::Legacy(L::Enter {
                size: 2,
                alloc: 4,
                level: 0
            }),
        ]),
        Class::Transaction
    );
    // A near RET: the CS check of the loaded target follows the load.
    let ret = |target| {
        [
            start(),
            read(0, Reg::Rsp),
            address(1, t0, SegmentId::Ss, 4, AccessKind::Read),
            load(2, t1),
            address(3, target, SegmentId::Cs, 1, AccessKind::Execute),
            IrOp::Jump { target: t2 },
        ]
    };
    assert_eq!(
        classify(&ret(t2)),
        Class::Fast {
            write: false,
            rmw: false
        }
    );
    // A CS check of another value after the load is not the RET's.
    assert_eq!(classify(&ret(t0)), Class::Tlb);
    // MOV DS, AX, and MOV SS, AX, which ends an ordinary block.
    let mov = |segment, inhibit| {
        [
            start(),
            read(0, Reg::Rax),
            IrOp::Legacy(L::LoadSegment {
                segment,
                value: t0,
                inhibit,
            }),
        ]
    };
    assert_eq!(classify(&mov(SegmentId::Ds, false)), Class::Segment);
    assert_eq!(classify(&mov(SegmentId::Ss, true)), Class::Tlb);
}

#[test]
fn enter_and_leave_keep_blocks_off_the_ordinary_walk() {
    // The `Fast` class has no ENTER/LEAVE lane: their frames are
    // SS-relative, so they must stay out of ordinary blocks.
    for op in [
        L::Enter {
            size: 4,
            alloc: 8,
            level: 0,
        },
        L::Leave { size: 4 },
    ] {
        let ir = IrBlock {
            ops: vec![IrOp::InsnStart { guest_addr: 0 }, IrOp::Legacy(op)],
            guest_start: 0,
            temp_count: 0,
            guest_len: 1,
            icount: 1,
            mode: crate::CpuMode::Compat32,
            legacy_context: None,
            link_exit: false,
        };
        assert!(!super::super::flat32_ordinary(&ir), "{ir:?}");
    }
}

#[test]
fn a_strict_lane_miss_restores_the_instruction_inputs() {
    // A system lane stops at an access outside its proved windows and
    // replays on the transaction path from the original inputs.
    let vm = crate::Vm::new(crate::VmConfig::flat(0x1000));
    let mut cpu = vm.new_vcpu().cpu;
    cpu.rip = 0x10;
    let before = cpu.clone();
    let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
    mem.paging.fast_operand = Some(FastOperand {
        windows: [None, None],
        strict: true,
        tlb: false,
        view: false,
    });
    let mut tasks = tasks::SwitchState::default();
    let result = strict_lane(&mut cpu, &mem, &mut tasks, Groups::ALL, |cpu, _| {
        cpu.gpr[0] = 7;
        cpu.ds = 0x20;
        cpu.legacy.segments[1].base = 0x1234;
        cpu.record_mmio_part(cpu.rip, 1, 2);
        cpu.rip = 0x20;
        read(cpu, &mem, 0x100, 2, AccessKind::Read).map(|_| Outcome::default())
    });
    assert!(result.is_none());
    assert_eq!(
        (cpu.gpr, cpu.ds, cpu.legacy, cpu.rip),
        (before.gpr, before.ds, before.legacy, before.rip)
    );
    assert!(!cpu.mmio_retry_active && cpu.mmio_parts_len == 0);
    // A lane without a miss keeps its result.
    let result = strict_lane(&mut cpu, &mem, &mut tasks, Groups::ALL, |cpu, _| {
        cpu.gpr[0] = 7;
        Ok(Outcome::default())
    });
    assert!(result.is_some_and(|r| r.is_ok()));
    assert_eq!(cpu.gpr[0], 7);
}

#[test]
fn fast_data_requires_dirty_permitted_ram_hits_and_preserves_cached_ad() {
    // 80386 PRM §§5.2.4.3, 5.2.5, 6.4.1–6.4.2; SDM Vol 3A
    // §§5.6.1, 5.8: cached rights/D, supervisor WP and no repeated A update.
    for model in [
        crate::CpuModel::I80386,
        crate::CpuModel::I80486Dx,
        crate::CpuModel::I80486DxCpuid,
    ] {
        for cpl in [0, 3] {
            for wp in [false, true] {
                for rights in [1, 3, 5, 7] {
                    let mut vm = crate::Vm::new(crate::VmConfig::flat(0x8000));
                    vm.set_cpu_model(model);
                    vm.map(0, 0x6000, crate::Prot::RWX, crate::RegionKind::Ram)
                        .unwrap();
                    vm.map(0x6000, 0x1000, crate::Prot::RW, crate::RegionKind::Trap)
                        .unwrap();
                    vm.map(0x7000, 0x1000, crate::Prot::RX, crate::RegionKind::Rom)
                        .unwrap();
                    vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                    vm.write_bytes(0x3004, &(0x4000u32 | rights).to_le_bytes())
                        .unwrap();
                    let mut cpu = vm.new_vcpu().cpu;
                    cpu.legacy.cr0 = 0x80000001 | if wp { 1 << 16 } else { 0 };
                    cpu.legacy.cr3 = 0x2000;
                    cpu.legacy.cpl = cpl;
                    cpu.legacy.a20_enabled = 1;
                    let tlb = std::cell::RefCell::new(Tlb::default());
                    let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
                    mem.paging.tlb = Some(&tlb);
                    assert!(fast_operand(
                        &cpu,
                        &vm.mem,
                        &tlb.borrow(),
                        0x1000,
                        4,
                        AccessKind::Read
                    )
                    .is_none());
                    // An implicit supervisor read fills even supervisor-only pages.
                    translate_linear(
                        &mut cpu,
                        &mem,
                        0x1000,
                        4,
                        AccessKind::Read,
                        Privilege::Supervisor,
                        true,
                    )
                    .unwrap();
                    let user_allowed = cpl == 0 || rights & 4 != 0;
                    assert_eq!(
                        fast_operand(&cpu, &vm.mem, &tlb.borrow(), 0x1000, 4, AccessKind::Read)
                            .is_some(),
                        user_allowed
                    );
                    assert!(
                        fast_operand(&cpu, &vm.mem, &tlb.borrow(), 0x1000, 4, AccessKind::Write)
                            .is_none(),
                        "clean read fill"
                    );
                    let write_allowed = user_allowed
                        && (rights & 2 != 0
                            || (cpl == 0 && (model == crate::CpuModel::I80386 || !wp)));
                    let result = write(&mut cpu, &mem, 0x1000, 4, 41);
                    assert_eq!(result.is_ok(), write_allowed);
                    if !write_allowed {
                        continue;
                    }
                    // Clear stored A/D without invalidating the dirty cached entry.
                    vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                    vm.write_bytes(0x3004, &(0x4000u32 | rights).to_le_bytes())
                        .unwrap();
                    mem.paging.fast_operand =
                        fast_operand(&cpu, &vm.mem, &tlb.borrow(), 0x1000, 4, AccessKind::Write);
                    assert!(mem.paging.fast_operand.is_some());
                    write(&mut cpu, &mem, 0x1000, 4, 42).unwrap();
                    assert_eq!(
                        read(&mut cpu, &mem, 0x1000, 4, AccessKind::Read).unwrap(),
                        42
                    );
                    let mut bytes = [0; 4];
                    for at in [0x2000, 0x3004] {
                        vm.read_bytes(at, &mut bytes).unwrap();
                        assert_eq!(u32::from_le_bytes(bytes) & 0x60, 0);
                    }
                    mem.paging.fast_operand = None;
                    assert!(fast_operand(
                        &cpu,
                        &vm.mem,
                        &tlb.borrow(),
                        0x1fff,
                        4,
                        AccessKind::Read
                    )
                    .is_none());
                    // A store into a code page takes the window too, and
                    // its write is noted as the transaction's commit notes
                    // it (xj-to9.48).
                    vm.mem.mark_code(0x4000, 1);
                    mem.paging.fast_operand =
                        fast_operand(&cpu, &vm.mem, &tlb.borrow(), 0x1000, 4, AccessKind::Write);
                    assert!(mem.paging.fast_operand.is_some());
                    assert!(!vm.mem.has_dirty_code());
                    write(&mut cpu, &mem, 0x1000, 4, 43).unwrap();
                    assert!(vm.mem.has_dirty_code());
                    mem.paging.fast_operand = None;
                    assert!(fast_operand(
                        &cpu,
                        &vm.mem,
                        &tlb.borrow(),
                        0x1000,
                        4,
                        AccessKind::Read
                    )
                    .is_some());
                    for physical in [0x6000, 0x7000, 0x8000] {
                        tlb.borrow_mut().entries[1]
                            .as_mut()
                            .unwrap()
                            .translation
                            .physical = physical;
                        for access in [AccessKind::Read, AccessKind::Write] {
                            assert!(
                                fast_operand(&cpu, &vm.mem, &tlb.borrow(), 0x1000, 4, access)
                                    .is_none()
                            );
                        }
                    }
                    tlb.borrow_mut().on(Event::Restore);
                    assert!(fast_operand(
                        &cpu,
                        &vm.mem,
                        &tlb.borrow(),
                        0x1000,
                        4,
                        AccessKind::Read
                    )
                    .is_none());
                }
            }
        }
    }
}

// SDM Vol 3A §§2.5, 5.6.1, 5.8, 5.10.4.1: paging controls,
// privilege rights, cached A/D and explicit translation invalidation.
#[test]
fn operand_view_tracks_tlb_mutations_and_rights() {
    use crate::jit_abi::machine::OperandView;
    use crate::{Prot, RegionKind, Vm, VmConfig};
    let mut vm = Vm::new(VmConfig::flat(0x120000));
    vm.map(0, 0x120000, Prot::RWX, RegionKind::Ram).unwrap();
    let mut cpu = CpuState::default();
    cpu.legacy.a20_enabled = 1;
    cpu.legacy.cr0 = 0x8000_0001;
    cpu.machine_flags_mask = crate::CpuModel::I80486Dx.machine_flags_mask();
    let cell = std::cell::RefCell::new(Tlb::default());
    cell.borrow_mut().reconcile(&cpu);
    let view = OperandView::default();
    let put = |frame, rights, dirty| {
        cell.borrow_mut().insert(
            0x8000,
            Translation {
                physical: frame,
                bytes: 8,
                pte_address: 0x2000,
                pte: frame | PRESENT | ACCESSED | if dirty { DIRTY } else { 0 },
            },
            rights,
            false,
        );
    };
    let load = |cpu: &CpuState| {
        view.read::<false, 0>(
            cpu,
            &vm.mem,
            Some(&cell),
            u32::MAX,
            0x8000,
            4,
            cpu.legacy.cpl != 3,
            false,
        )
    };
    vm.write_bytes(0x5000, &0x11223344u32.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x6000, &0x55667788u32.to_le_bytes())
        .unwrap();
    put(0x5000, PRESENT | WRITE | USER, true);
    assert_eq!(load(&cpu), Some(0x11223344));
    // Physical adapters inside compiled paged helpers cannot replace
    // the linear view that the next descriptor helper still needs.
    view.prepare_unpaged(&cpu, u32::MAX);
    assert_eq!(
        view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 4, true, false),
        None
    );
    // A warmed hit must not borrow the interpreter TLB at all.
    {
        let _borrow = cell.borrow_mut();
        assert_eq!(load(&cpu), Some(0x11223344));
    }
    put(0x6000, PRESENT | WRITE | USER, true);
    assert_eq!(load(&cpu), Some(0x55667788));
    cell.borrow_mut().on(Event::Invlpg { linear: 0x8000 });
    assert_eq!(load(&cpu), None);
    put(0x5000, PRESENT | WRITE, true);
    assert_eq!(load(&cpu), Some(0x11223344));
    cpu.legacy.cpl = 3;
    assert_eq!(load(&cpu), None, "CPL tag must reject a supervisor fill");
    cpu.legacy.cpl = 0;
    put(0x5000, PRESENT, true);
    assert!(view
        .write::<false, 0>(
            &cpu,
            &vm.mem,
            Some(&cell),
            u32::MAX,
            0x8000,
            4,
            17,
            true,
            false
        )
        .is_some());
    cpu.legacy.cr0 |= 1 << 16;
    cell.borrow_mut().begin_lane(&cpu);
    assert!(view
        .write::<false, 0>(
            &cpu,
            &vm.mem,
            Some(&cell),
            u32::MAX,
            0x8000,
            4,
            18,
            true,
            true
        )
        .is_none());
    let prepared = |cpu: &CpuState| {
        view.read::<false, 0>(cpu, &vm.mem, Some(&cell), u32::MAX, 0x8000, 4, true, true)
    };
    vm.write_bytes(0x105000, &0xabcdef01u32.to_le_bytes())
        .unwrap();
    cell.borrow_mut().begin_lane(&cpu);
    put(0x105000, PRESENT | WRITE | USER, true);
    assert_eq!(prepared(&cpu), Some(0xabcdef01));
    cpu.legacy.a20_enabled = 0;
    cell.borrow_mut().begin_lane(&cpu);
    put(0x105000, PRESENT | WRITE | USER, true);
    assert_eq!(
        prepared(&cpu),
        Some(17),
        "a prepared lane must synchronize an A20 change"
    );
    cpu.legacy.a20_enabled = 1;
    cell.borrow_mut().begin_lane(&cpu);
    put(0x5000, PRESENT | WRITE | USER, false);
    assert!(
        view.write::<false, 0>(
            &cpu,
            &vm.mem,
            Some(&cell),
            u32::MAX,
            0x8000,
            4,
            19,
            true,
            false
        )
        .is_none(),
        "D must already be set"
    );
    put(0x5000, PRESENT | WRITE | USER, true);
    assert!(load(&cpu).is_some());
    cell.borrow_mut().on(Event::Cr3Load);
    assert_eq!(load(&cpu), None, "equal CR3 loads flush too");
    put(0x5000, PRESENT | WRITE | USER, true);
    assert!(load(&cpu).is_some());
    cpu.legacy.cr3 = 0x3000;
    assert_eq!(load(&cpu), None);
    put(0x5000, PRESENT | WRITE | USER, true);
    assert!(load(&cpu).is_some());
    let before_rollback = load(&cpu);
    cell.borrow_mut().begin_lane(&cpu);
    {
        let mut tlb = cell.borrow_mut();
        let index = Tlb::index(0x8000);
        tlb.lane.saved[0] = Some((index, tlb.entries[index]));
    }
    put(0x6000, PRESENT | WRITE | USER, true);
    assert_eq!(load(&cpu), Some(0x55667788));
    cell.borrow_mut().undo_lane();
    assert_eq!(
        load(&cpu),
        before_rollback,
        "a restored TLB entry replaces its lane fill"
    );
}

#[test]
fn operand_refusals_follow_tlb_remaps_and_rollback() {
    use crate::jit_abi::machine::OperandView;
    use crate::{Prot, RegionKind, Vm, VmConfig};
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.map(0x5000, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
    vm.map(0x6000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.write_bytes(0x5000, &[31]).unwrap();
    let mut cpu = CpuState::default();
    cpu.legacy.a20_enabled = 1;
    cpu.legacy.cr0 = 0x8000_0001;
    let cell = std::cell::RefCell::new(Tlb::default());
    cell.borrow_mut().reconcile(&cpu);
    let put = |frame| {
        cell.borrow_mut().insert(
            0x8000,
            Translation {
                physical: frame,
                bytes: 4,
                pte_address: 0x2000,
                pte: frame | PRESENT | WRITE | USER | ACCESSED | DIRTY,
            },
            PRESENT | WRITE | USER,
            false,
        )
    };
    let view = OperandView::default();
    let read =
        || view.read::<false, 0>(&cpu, &vm.mem, Some(&cell), u32::MAX, 0x8000, 1, true, false);
    put(0x6000);
    assert_eq!(read(), None);
    assert!(view.refused(0x8000));
    cell.borrow_mut().begin_lane(&cpu);
    {
        let mut tlb = cell.borrow_mut();
        let index = Tlb::index(0x8000);
        tlb.lane.saved[0] = Some((index, tlb.entries[index]));
    }
    cell.borrow_mut().undo_lane();
    assert!(
        cell.borrow().view_log_empty(),
        "an unchanged slot must retain its refusal"
    );
    put(0x5000);
    assert_eq!(read(), Some(31));
    cell.borrow_mut().begin_lane(&cpu);
    {
        let mut tlb = cell.borrow_mut();
        let index = Tlb::index(0x8000);
        tlb.lane.saved[0] = Some((index, tlb.entries[index]));
    }
    put(0x6000);
    assert_eq!(read(), None);
    assert!(view.refused(0x8000));
    cell.borrow_mut().undo_lane();
    assert_eq!(read(), Some(31));
    put(0x6000);
    assert_eq!(read(), None);
    cell.borrow_mut().on(Event::Cr3Load);
    assert_eq!(read(), None);
    assert!(view.refused(0x8000));
    put(0x5000);
    assert_eq!(read(), Some(31));
}

#[test]
fn operand_view_bus_wrap_code_watch_mapping_and_widths() {
    use crate::jit_abi::machine::OperandView;
    use crate::{Prot, RegionKind, Vm, VmConfig};
    let mut vm = Vm::new(VmConfig::flat(0x120000));
    for page in [0x5000, 0x6000, 0x105000] {
        vm.map(page, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
    }
    let mut view = OperandView::default();
    view.begin_memory(&vm.mem);
    let mut cpu = CpuState::default();
    cpu.legacy.a20_enabled = 1;
    for size in [1, 2, 4, 8] {
        assert!(view
            .write::<false, 0>(
                &cpu,
                &vm.mem,
                None,
                u32::MAX,
                0x5001,
                size,
                u64::MAX,
                true,
                false
            )
            .is_some());
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5001, size, true, false),
            Some(mask(size))
        );
        if size > 1 {
            assert!(view
                .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5fff, size, true, false)
                .is_none());
        }
    }
    assert!(view
        .read::<true, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 4, true, false)
        .is_none());
    vm.write_bytes(0x5000, &[1]).unwrap();
    vm.write_bytes(0x105000, &[2]).unwrap();
    assert_eq!(
        view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
        Some(2)
    );
    cpu.legacy.a20_enabled = 0;
    view.prepare_unpaged(&cpu, u32::MAX);
    assert_eq!(
        view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
        Some(1)
    );
    // A bus-coordinate miss cannot discard this gated linear entry.
    assert_eq!(view.read_bus::<false>(&vm.mem, 0x105000, 1), None);
    assert_eq!(
        view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
        Some(1)
    );
    view.prepare_unpaged(&cpu, u32::MAX);
    vm.mem.mark_code(0x5000, 1);
    assert!(
        view.write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 3, true, false)
            .is_none(),
        "code store must use the barrier path"
    );
    vm.mem.clear_code_page(5);
    vm.watch_range(0x5000, 0x1000);
    assert!(view
        .write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 4, true, false)
        .is_some());
    assert!(!vm.take_dirty_ranges().is_empty());
    vm.unmap(0x5000, 0x1000).unwrap();
    view.begin_memory(&vm.mem);
    assert!(view
        .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
        .is_none());
    vm.map(0x5000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    view.begin_memory(&vm.mem);
    assert!(view
        .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
        .is_none());
    assert!(view
        .write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 5, true, false)
        .is_none());
    vm.unmap(0x5000, 0x1000).unwrap();
    vm.map(0x5000, 0x1000, Prot::RX, RegionKind::Rom).unwrap();
    view.begin_memory(&vm.mem);
    assert!(view
        .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
        .is_some());
    assert!(view
        .write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 6, true, false)
        .is_none());
    vm.mem = crate::Memory::new(crate::MemoryModel::SoftMmu);
    view.begin_memory(&vm.mem);
    assert!(
        view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
            .is_none(),
        "a backing policy change must discard old host addresses"
    );
}

#[test]
fn adjacent_pages_never_share_a_tlb_slot() {
    // A block straddling two pages keeps both fetch entries (xj-to9.70),
    // and every page-number bit reaches the slot: pages that differ in
    // one bit never share it.
    for page in 0..0xf_ffffu32 {
        assert_ne!(
            Tlb::index(page << 12),
            Tlb::index((page + 1) << 12),
            "{page:#x}"
        );
    }
    for bit in 0..20 {
        for page in (0..0x10_0000u32).step_by(0x101) {
            assert_ne!(
                Tlb::index(page << 12),
                Tlb::index((page ^ (1 << bit)) << 12),
                "{page:#x} bit {bit}"
            );
        }
    }
}

#[test]
fn only_fetched_entries_expire_source_proofs_on_replacement() {
    // Paging design §3.2: replacing a data or stack translation leaves
    // every fetch translation, and so every retained source proof, intact.
    // Pages 6 and 104h share a set (`Tlb::index`); 104h maps frame 47h.
    assert_eq!(Tlb::index(0x6000), Tlb::index(0x104000));
    let mut vm = crate::Vm::new(crate::VmConfig::flat(0x50000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    vm.map(0, 0x50000, crate::Prot::RWX, crate::RegionKind::Ram)
        .unwrap();
    vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
    for page in 0..0x50u32 {
        vm.write_bytes(
            0x2000 + u64::from(page * 4),
            &(page << 12 | 7).to_le_bytes(),
        )
        .unwrap();
    }
    vm.write_bytes(0x2000 + 0x104 * 4, &0x47007u32.to_le_bytes())
        .unwrap();
    let mut cpu = vm.new_vcpu().cpu;
    cpu.legacy.cr0 = 0x80000001;
    cpu.legacy.cr3 = 0x1000;
    let tlb = std::cell::RefCell::new(Tlb::default());
    let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
    mem.paging.tlb = Some(&tlb);
    let mut translate = |linear, access| {
        translate_linear(
            &mut cpu,
            &mem,
            linear,
            1,
            access,
            Privilege::Supervisor,
            true,
        )
        .unwrap()
    };
    translate(0x6000, AccessKind::Write);
    let token = tlb.borrow().generation;
    for _ in 0..3 {
        translate(0x104000, AccessKind::Read);
        translate(0x6000, AccessKind::Write);
    }
    assert_eq!(tlb.borrow().generation, token);
    // A fetch through the set makes its replacement expire the token,
    // also when the fetch only hit an entry a data access filled.
    for fill in [AccessKind::Execute, AccessKind::Read] {
        let phys = translate(0x104000, fill).physical;
        if fill == AccessKind::Read {
            assert_eq!(translate(0x104000, AccessKind::Execute).physical, phys);
        }
        let token = tlb.borrow().generation;
        translate(0x6000, AccessKind::Read);
        assert_ne!(tlb.borrow().generation, token);
        let token = tlb.borrow().generation;
        translate(0x104000, AccessKind::Read);
        assert_eq!(tlb.borrow().generation, token);
    }
}

#[test]
fn a_data_collision_changes_the_next_fetch_after_an_unflushed_remap() {
    // This pins the engine's existing replacement policy. SDM Vol 3A
    // §5.10.2.2 permits cached translations to survive table edits;
    // replacing that policy can change the bytes a later fetch observes.
    assert_eq!(Tlb::index(0x6000), Tlb::index(0x104000));
    let mut vm = crate::Vm::new(crate::VmConfig::flat(0x50000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    vm.map(0, 0x50000, crate::Prot::RWX, crate::RegionKind::Ram)
        .unwrap();
    vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x2018, &0x6007u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x2410, &0x47007u32.to_le_bytes()).unwrap();
    let mut cpu = vm.new_vcpu().cpu;
    cpu.legacy.cr0 = 0x80000001;
    cpu.legacy.cr3 = 0x1000;
    let tlb = std::cell::RefCell::new(Tlb::default());
    let wrote = Cell::new(false);
    assert_eq!(
        translate_fetch(&mut cpu, &vm.mem, 0x6000, &wrote, Some(&tlb)).unwrap(),
        0x6000
    );
    vm.write_bytes(0x2018, &0x7007u32.to_le_bytes()).unwrap();
    assert_eq!(tlb.borrow_mut().fetch_hit(&cpu, 0x6000), Some(0x6000));
    let generation = tlb.borrow().generation;
    let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
    mem.paging.tlb = Some(&tlb);
    translate_linear(
        &mut cpu,
        &mem,
        0x104000,
        1,
        AccessKind::Read,
        Privilege::Supervisor,
        true,
    )
    .unwrap();
    assert_ne!(tlb.borrow().generation, generation);
    assert_eq!(tlb.borrow_mut().fetch_hit(&cpu, 0x6000), None);
    assert_eq!(
        translate_fetch(&mut cpu, &vm.mem, 0x6000, &wrote, Some(&tlb)).unwrap(),
        0x7000
    );
}

#[test]
fn tlb_keeps_256_distinct_pages_and_the_257th_replaces_one() {
    // Decision-32 Q3; SDM Vol 3A §5.10.2.2 p. 5-43 fixes no TLB size.
    // Linear pages 100h-1FFh fold to the 256 distinct sets, all mapping
    // frame 3; the PTEs then move to frame 4 without a flush, so a hit
    // still returns frame 3 and only a walk sees frame 4. Page 200h
    // shares page 106h's set.
    assert_eq!(Tlb::index(0x200000), Tlb::index(0x106000));
    let mut vm = crate::Vm::new(crate::VmConfig::flat(0x5000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    vm.map(0, 0x5000, crate::Prot::RWX, crate::RegionKind::Ram)
        .unwrap();
    vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
    let set_frames = |vm: &crate::Vm, frame: u32| {
        for page in 0x100..=0x200u64 {
            vm.write_bytes(0x2000 + page * 4, &(frame << 12 | 7).to_le_bytes())
                .unwrap();
        }
    };
    set_frames(&vm, 3);
    let mut cpu = vm.new_vcpu().cpu;
    cpu.legacy.cr0 = 0x80000001;
    cpu.legacy.cr3 = 0x1000;
    let tlb = std::cell::RefCell::new(Tlb::default());
    let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
    mem.paging.tlb = Some(&tlb);
    let mut frame = |page: u32| {
        translate_linear(
            &mut cpu,
            &mem,
            page << 12,
            1,
            AccessKind::Read,
            Privilege::Supervisor,
            true,
        )
        .unwrap()
        .physical
            >> 12
    };
    for page in 0x100..0x200 {
        assert_eq!(frame(page), 3);
    }
    let resident = |tlb: &Tlb| tlb.entries.iter().flatten().count();
    assert_eq!(resident(&tlb.borrow()), TLB_ENTRIES);
    set_frames(&vm, 4);
    for page in 0x100..0x200 {
        assert_eq!(frame(page), 3, "page {page:#x} was walked again");
    }
    assert_eq!(frame(0x200), 4);
    assert_eq!(resident(&tlb.borrow()), TLB_ENTRIES);
    for page in 0x100..0x200 {
        assert_eq!(frame(page), if page == 0x106 { 4 } else { 3 });
    }
}

#[test]
fn user_access_rechecks_supervisor_tlb_fills_and_model_fault_ad() {
    // SDM Vol 3A §5.6.1; paging design §3.3: implicit supervisor
    // translations never grant user access, including on a warm hit.
    for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
        for access in [AccessKind::Read, AccessKind::Write, AccessKind::Execute] {
            for warm in [false, true] {
                let mut vm = crate::Vm::new(crate::VmConfig::flat(0x8000));
                vm.set_cpu_model(model);
                vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
                    .unwrap();
                vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                vm.write_bytes(0x3004, &0x4003u32.to_le_bytes()).unwrap();
                let mut cpu = vm.new_vcpu().cpu;
                cpu.legacy.cr0 = 0x80000001;
                cpu.legacy.cr3 = 0x2000;
                cpu.legacy.cpl = 3;
                let tlb = std::cell::RefCell::new(Tlb::default());
                let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
                mem.paging.tlb = Some(&tlb);
                if warm {
                    // A supervisor fetch fill, which can back a source proof.
                    assert!(translate_linear(
                        &mut cpu,
                        &mem,
                        0x1000,
                        1,
                        AccessKind::Execute,
                        Privilege::Supervisor,
                        true
                    )
                    .is_ok());
                    assert!(tlb.borrow().entries[1].is_some_and(|e| e.fetched));
                    // Leave A clear in RAM while retaining the supervisor fill.
                    // A 486 denial must rewalk to perform its A updates.
                    vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                    vm.write_bytes(0x3004, &0x4003u32.to_le_bytes()).unwrap();
                }
                let generation = tlb.borrow().generation;
                let exit = match translate_linear(
                    &mut cpu,
                    &mem,
                    0x1000,
                    1,
                    access,
                    Privilege::User,
                    true,
                ) {
                    Err(exit) => exit,
                    Ok(_) => panic!("supervisor fill authorized a user access"),
                };
                if warm {
                    assert!(tlb.borrow().entries[1].is_none());
                    assert_ne!(tlb.borrow().generation, generation);
                }
                assert_eq!(
                    exit.fault_metadata().unwrap().error_code(),
                    ErrorCode::bits(if access == AccessKind::Write { 7 } else { 5 }, 7)
                );
                let mut bytes = [0; 4];
                let ad = if model == crate::CpuModel::I80386 {
                    0
                } else {
                    ACCESSED
                };
                for addr in [0x2000, 0x3004] {
                    vm.read_bytes(addr, &mut bytes).unwrap();
                    assert_eq!(u32::from_le_bytes(bytes) & (ACCESSED | DIRTY), ad);
                }
            }
        }
    }
}

/// xj-to9.96: a Flat32 stack header is invisible to every reader but the
/// block walk. Each stack form lifts to its unfused ops with one header
/// in front of each exact sequence, and the lane class, the rollback
/// groups, the TLB-lane shape, the ordinary-walk and compiled-admission
/// tests read the fused lift as they read the unfused one, paged and
/// unpaged, at CPL 0 and 3, on the 80386 and the Intel486.
#[test]
fn stack_headers_change_no_lane_or_admission() {
    use crate::lift::fused::set_stack_fusion_for_test as fusion;
    let forms: &[(&[u8], usize)] = &[
        (&[0x50], 1),                         // push eax
        (&[0x5b], 1),                         // pop ebx
        (&[0x54], 1),                         // push esp
        (&[0x5c], 1),                         // pop esp
        (&[0x68, 0x78, 0x56, 0x34, 0x12], 1), // push imm32
        (&[0x6a, 0x80], 1),                   // push imm8
        (&[0x66, 0x50], 1),                   // push ax
        (&[0x66, 0x5b], 1),                   // pop bx
        (&[0x66, 0x68, 0x34, 0x12], 1),       // push imm16
        (&[0x1e], 1),                         // push ds
        (&[0xff, 0x33], 1),                   // push [ebx]
        (&[0xe8, 0x10, 0, 0, 0], 1),          // call rel32
        (&[0xff, 0xd0], 1),                   // call eax
        (&[0xff, 0x13], 1),                   // call [ebx]
        (&[0xc3], 1),                         // ret
        (&[0xc2, 0x08, 0x00], 1),             // ret 8
        (&[0x66, 0xc3], 1),                   // ret (16-bit)
        (&[0x8f, 0x03], 0),                   // pop [ebx]: its own shape
        (&[0x1f], 0),                         // pop ds: a segment load
        (&[0x9c], 0),                         // pushfd: a helper
        (&[0xc9], 0),                         // leave: a helper
        (&[0x01, 0x07], 0),                   // add [edi], eax
    ];
    for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
        for cpl in [0u8, 3] {
            for paged in [false, true] {
                let mut cpu = CpuState::default();
                cpu.legacy.cr0 = if paged { 0x8004_0011 } else { 0x0004_0011 };
                cpu.legacy.cpl = cpl;
                cpu.legacy.a20_enabled = 1;
                for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
                    cache.base = 0;
                    cache.limit = u32::MAX;
                    cache.attributes =
                        if i == 0 { 0x9b } else { 0x93 } | 0x4000 | 0x8000 | (u16::from(cpl) << 5);
                }
                let context = legacy::derive_legacy_context(model.legacy_model(), &cpu).unwrap();
                assert_eq!(context.segment_class, crate::SegmentClass::Flat32);
                for &(bytes, count) in forms {
                    let lift = |fused| {
                        fusion(fused);
                        let ir = crate::lift::legacy::instruction(bytes, 0x1000, context);
                        fusion(true);
                        ir.unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}"))
                    };
                    let (fused, unfused) = (lift(true), lift(false));
                    let at = format!("{model:?} CPL {cpl} paged {paged} {bytes:02x?}");
                    let header = |op: &IrOp| {
                        matches!(
                            op,
                            IrOp::Legacy(L::FusedPush32 { .. } | L::FusedPop32 { .. })
                        )
                    };
                    let headers: Vec<_> = (0..fused.ops.len())
                        .filter(|&i| header(&fused.ops[i]))
                        .collect();
                    assert_eq!(headers.len(), count, "{at}: {:?}", fused.ops);
                    let stripped: Vec<_> =
                        fused.ops.iter().filter(|op| !header(op)).cloned().collect();
                    assert_eq!(
                        format!("{stripped:?}"),
                        format!("{:?}", unfused.ops),
                        "{at}"
                    );
                    assert_eq!(fused.temp_count, unfused.temp_count, "{at}");
                    // The header names the sequence after it.
                    for &i in &headers {
                        let after = &fused.ops[i + 1..];
                        let again = crate::lift::fused::push32_header(after)
                            .or_else(|| crate::lift::fused::pop32_header(after).map(|h| h.0));
                        assert_eq!(
                            format!("{again:?}"),
                            format!("{:?}", Some(&fused.ops[i])),
                            "{at}"
                        );
                    }
                    let (f, u) = (&fused.ops, &unfused.ops);
                    assert_eq!(classify(f), classify(u), "{at}");
                    assert_eq!(Groups::of_ops(f), Groups::of_ops(u), "{at}");
                    assert_eq!(tlb_shape(f), tlb_shape(u), "{at}");
                    assert_eq!(f.iter().all(supported), u.iter().all(supported), "{at}");
                    assert_eq!(flat32_ordinary(&fused), flat32_ordinary(&unfused), "{at}");
                    assert_eq!(checked_ordinary(&fused), checked_ordinary(&unfused), "{at}");
                    assert_eq!(
                        machine_jit::lowered_instruction(&f[1..]),
                        machine_jit::lowered_instruction(&u[1..]),
                        "{at}"
                    );
                    let checkpoint =
                        |ops: &[IrOp]| matches!(ops.get(1), Some(IrOp::Legacy(L::Checkpoint)));
                    assert_eq!(
                        checkpoint(f),
                        checkpoint(u),
                        "{at}: the checkpoint stays first"
                    );
                }
            }
        }
    }
}
