use super::*;

#[test]
fn v86_boundary_restores_reuse_retained_checked_contexts() {
    // V86 design §4.1/Q3: completed run boundaries retain IR, while edits
    // of what the identity names isolate it. The one-instruction Checked
    // walk (`Vm::set_checked_blocks_for_test`), whose blocks this reads;
    // the identity is the reduced unpaged Checked one (xj-to9.103), so a
    // data-segment edit shares it and an A20 edit does not.
    for model in [
        crate::CpuModel::I80386,
        crate::CpuModel::I80486Dx,
        crate::CpuModel::I80486DxCpuid,
    ] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(model);
        vm.set_checked_blocks_for_test(false);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, &[0xeb, 0xfe]).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu = CpuState::legacy_real_entry([0; 6]);
        cpu.cpu.rip = 0x1000;
        cpu.cpu.legacy.cr0 = 1;
        cpu.cpu.legacy.cpl = 3;
        cpu.cpu.rflags_system = (1 << 17) | 0x3000;
        let checkpoint = cpu.cpu.clone();
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1, "{:?}", run.stop());
        let execution = cpu.legacy_execution.as_ref().unwrap();
        assert_eq!(execution.blocks.len(), 1);
        let (key, ir) = execution
            .blocks
            .iter()
            .next()
            .map(|(key, block)| (*key, block.ir.clone()))
            .unwrap();
        for budget in [1, 2, 17] {
            let run = cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), budget, "{:?}", run.stop());
            assert_eq!(cpu.legacy_execution.as_ref().unwrap().lifts, 1);
        }
        cpu.cpu.ds = 0x100;
        cpu.cpu.legacy.segments[SegmentId::Ds as usize].base = 0x1000;
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1, "{:?}", run.stop());
        assert_eq!(cpu.legacy_execution.as_ref().unwrap().lifts, 1);
        cpu.cpu.legacy.a20_enabled = 0;
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1, "{:?}", run.stop());
        assert_eq!(cpu.legacy_execution.as_ref().unwrap().lifts, 2);
        cpu.cpu = checkpoint;
        cpu.invalidate_paging();
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1, "{:?}", run.stop());
        let execution = cpu.legacy_execution.as_ref().unwrap();
        assert_eq!(execution.lifts, 2);
        assert!(Arc::ptr_eq(&ir, &execution.blocks[&key].ir));
    }
}

#[test]
fn raw_direct_depends_on_a20_and_every_selector() {
    for enabled in [false, true] {
        for segment in 0..6 {
            for selector in [0xf000, 0xf001, 0xffff] {
                let mut selectors = [0; 6];
                selectors[segment] = selector;
                let mut cpu = CpuState::legacy_real_entry(selectors);
                cpu.legacy.a20_enabled = u8::from(enabled);
                assert_eq!(
                    super::raw_direct(&cpu),
                    enabled || selector <= 0xf000,
                    "A20={enabled} segment={segment} selector={selector:04x}"
                );
            }
        }
    }
}

#[test]
fn cached_direct_bus_revalidates_selectors_and_a20() {
    // SDM Vol 3A §11.7.13.4; decision-22 §3: the board gate masks bit 20;
    // entry edits must invalidate both context and bus-derived metadata.
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        let mut vm = Vm::new(VmConfig::flat(0x120000));
        vm.set_cpu_model(model);
        vm.map(0, 0x120000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, b"\xa1\x20\x00\xeb\xfb").unwrap();
        vm.mem.write(0x20, 0x1111, 2).unwrap();
        vm.mem.write(0x10, 0x2222, 2).unwrap();
        vm.mem.write(0x100010, 0x3333, 2).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu = CpuState::legacy_real_entry([0; 6]);
        for (selector, enabled, direct, value) in [
            (0, true, true, 0x1111),
            (0xffff, false, false, 0x2222),
            (0xffff, true, true, 0x3333),
            (0, false, true, 0x1111),
        ] {
            cpu.cpu.ds = selector;
            cpu.cpu.legacy.segments[SegmentId::Ds as usize].base = u32::from(selector) << 4;
            cpu.set_a20_enabled(enabled);
            cpu.cpu.rip = 0x1000;
            let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 1, "{run:?}");
            assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
            assert_eq!(cpu.cpu.gpr[0], value);
            assert_eq!(
                cpu.legacy_execution.as_ref().unwrap().validated_direct_bus,
                direct
            );
        }
    }
}

#[test]
// SDM Vol 2A §3.3 INC: CF is preserved; decision-16 §3:
// a completed input retires once before the next budget boundary.
fn partial_shared_budget_completion_keeps_mmio_cleanup() {
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(model);
        vm.map(0, 0x2000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.map(0x3000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        vm.write_bytes(0x1000, b"\xa1\x00\x30\x40\xeb\xfa").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu = CpuState::legacy_real_entry([0; 6]);
        cpu.cpu.rip = 0x1000;
        cpu.cpu.flags.cf = true;
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 0);
        assert!(matches!(
            run.stop(),
            StepStop::Exit(Exit::MmioRead {
                addr: 0x3000,
                size: 2,
                ..
            })
        ));
        cpu.complete_mmio_read(0x1234);
        // Select the authoritative multi-instruction block for completion,
        // exercising its budget boundary instead of a narrowed retry slice.
        cpu.legacy_execution.as_mut().unwrap().instruction_retry = None;
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
        assert_eq!(cpu.cpu.gpr[0], 0x1234);
        assert_eq!(cpu.cpu.rip, 0x1003);
        assert!(!cpu.cpu.mmio_retry_active);
        assert_eq!(cpu.cpu.mmio_parts_len, 0);
        assert_eq!(cpu.retired_instructions(), 1);
        assert_eq!(
            cpu.run_steps(&vm, 1, StepOptions::default())
                .unwrap()
                .steps(),
            1
        );
        assert_eq!(cpu.cpu.gpr[0], 0x1235);
        assert!(cpu.cpu.flags.cf);
        assert_eq!(cpu.retired_instructions(), 2);
    }
}

#[test]
fn replaced_direct_arc_revalidates_its_context_before_reusing_a_walk() {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, b"\xb8\x01\x00\xeb\xfb").unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    assert_eq!(
        cpu.run_steps(&vm, 2, StepOptions::default())
            .unwrap()
            .steps(),
        2
    );
    let key = BlockKey::machine_direct(0x1000, 0, true);
    let CachedBlock::Interpreted(valid) = vm.cache.get(key).unwrap() else {
        unreachable!()
    };
    assert!(cpu
        .legacy_execution
        .as_ref()
        .unwrap()
        .direct_proofs
        .get(&valid, 0x1000)
        .is_some());
    let mut wrong = (*valid).clone();
    wrong.legacy_context.as_mut().unwrap().generation = CpuGeneration::I286;
    let mut changed = false;
    for op in &mut wrong.ops {
        if let IrOp::WriteReg { src, .. } = op {
            *src = crate::ir::Val::Imm(0xbad);
            changed = true;
        }
    }
    assert!(changed);
    let len = wrong.guest_len;
    vm.cache.insert(
        key,
        CachedBlock::Interpreted(Arc::new(wrong)),
        vec![(0x1000, len)],
        |_| vm.mem.mark_code_sources(0x1000, len),
    );
    cpu.cpu.rip = 0x1000;
    let exit_word = cpu.exit_request.word.clone();
    let (resolved, _) = resolve_direct(
        &vm,
        &mut cpu,
        valid.legacy_context.unwrap(),
        &exit_word,
        0x1000,
    )
    .unwrap();
    assert_eq!(
        resolved.legacy_context.unwrap().generation,
        CpuGeneration::I386
    );
    assert_eq!(
        cpu.run_steps(&vm, 2, StepOptions::default())
            .unwrap()
            .steps(),
        2
    );
    assert_eq!(cpu.cpu.gpr[0], 1);
    let CachedBlock::Interpreted(revalidated) = vm.cache.get(key).unwrap() else {
        unreachable!()
    };
    assert_eq!(
        revalidated.legacy_context.unwrap().generation,
        CpuGeneration::I386
    );
}

#[test]
fn warm_stamp_preserves_all_cache_fields_and_output_exclusions() {
    let cpu = CpuState::legacy_real_entry([1, 2, 3, 4, 5, 6]);
    let model = LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 17,
    };
    let stamp = LegacyContextStamp::new(&cpu, model);
    assert!(stamp.matches(&cpu, model));
    for segment in 0..8 {
        for field in 0..5 {
            for bit in 0..32 {
                let mut changed = cpu.clone();
                let cache = match segment {
                    0..=5 => &mut changed.legacy.segments[segment],
                    6 => &mut changed.legacy.ldtr.cache,
                    _ => &mut changed.legacy.tr.cache,
                };
                match field {
                    0 => cache.base ^= 1 << bit,
                    1 => cache.limit ^= 1 << bit,
                    2 => cache.attributes ^= (1u32 << bit) as u16,
                    3 => cache.unusable ^= (1u32 << bit) as u8,
                    _ => cache.reserved ^= (1u32 << bit) as u8,
                }
                assert_eq!(
                    stamp.matches(&changed, model),
                    stamp == LegacyContextStamp::new(&changed, model),
                    "segment {segment} field {field} bit {bit}"
                );
            }
        }
    }
    let mut changed = cpu.clone();
    changed.legacy.cr2 = u32::MAX;
    changed.rflags_system ^= !0x27000;
    assert!(stamp.matches(&changed, model));
    for edit in [
        |c: &mut CpuState| c.legacy.cr0 ^= 1,
        |c: &mut CpuState| c.legacy.cr3 ^= 1,
        |c: &mut CpuState| c.legacy.gdtr.reserved ^= 1,
        |c: &mut CpuState| c.legacy.idtr.reserved ^= 1,
        |c: &mut CpuState| c.legacy.ldtr.selector ^= 1,
        |c: &mut CpuState| c.legacy.tr.selector ^= 1,
        |c: &mut CpuState| c.legacy.cpl ^= 1,
        |c: &mut CpuState| c.legacy.a20_enabled ^= 1,
        |c: &mut CpuState| c.legacy.reset_fetch ^= 1,
        |c: &mut CpuState| c.legacy.reserved ^= 1,
        |c: &mut CpuState| c.cs ^= 1,
        |c: &mut CpuState| c.gs ^= 1,
        |c: &mut CpuState| c.rflags_system ^= 0x20000,
    ] {
        let mut changed = cpu.clone();
        edit(&mut changed);
        assert!(!stamp.matches(&changed, model));
    }
}

/// The projection test of the recent-entry comparisons: each identity's
/// read-without-building comparison agrees with its constructor, a field
/// the identity names changes both, and a field it omits changes
/// neither. The complete and paged identities' `quick` words agree too.
#[test]
fn identity_comparisons_name_exactly_their_projection() {
    use crate::SegmentClass::{Checked, Flat32, Segmented};
    type Edit = fn(&mut CpuState);
    // Each edit flips one input; the letters name the projections that
    // read it: c complete, p paged, f Flat32, s Segmented, k Checked,
    // S live Segmented, K live Checked (`LegacyContextStamp::live_identity`).
    let edits: [(&str, &str, Edit); 26] = [
        ("cr0.pe", "cpfskSK", |c| c.legacy.cr0 ^= 1),
        ("cr0.mp", "c", |c| c.legacy.cr0 ^= 2),
        ("cr0.wp", "cp", |c| c.legacy.cr0 ^= 1 << 16),
        ("cr0.am", "cpfskSK", |c| c.legacy.cr0 ^= 1 << 18),
        ("cr0.pg", "cpfskSK", |c| c.legacy.cr0 ^= 1 << 31),
        ("cr2", "", |c| c.legacy.cr2 ^= 1),
        ("cr3", "cp", |c| c.legacy.cr3 ^= 0x1000),
        ("gdtr", "cp", |c| c.legacy.gdtr.base ^= 8),
        ("idtr", "cp", |c| c.legacy.idtr.limit ^= 8),
        ("ldtr", "cp", |c| c.legacy.ldtr.selector ^= 8),
        ("tr", "cp", |c| c.legacy.tr.cache.base ^= 8),
        ("cpl", "cpfskSK", |c| c.legacy.cpl ^= 3),
        ("a20", "cpfskSK", |c| c.legacy.a20_enabled ^= 1),
        ("reset_fetch", "cpfskSK", |c| c.legacy.reset_fetch ^= 1),
        ("reserved", "cpfskSK", |c| c.legacy.reserved ^= 1),
        ("cs.base", "cpskSK", |c| c.legacy.segments[0].base ^= 16),
        ("cs.d", "cpfskSK", |c| {
            c.legacy.segments[0].attributes ^= 0x4000
        }),
        ("ds.limit", "cps", |c| c.legacy.segments[1].limit ^= 1),
        ("ds.b", "cpfs", |c| {
            c.legacy.segments[1].attributes ^= 0x4000
        }),
        ("ss.base", "cpsS", |c| c.legacy.segments[3].base ^= 16),
        ("ss.b", "cpfskSK", |c| {
            c.legacy.segments[3].attributes ^= 0x4000
        }),
        ("fs.base", "cps", |c| c.legacy.segments[4].base ^= 16),
        ("ds", "cp", |c| c.ds ^= 8),
        ("eflags.iopl", "cp", |c| c.rflags_system ^= 0x3000),
        ("eflags.vm", "cpkSK", |c| c.rflags_system ^= 1 << 17),
        ("eflags.if", "", |c| c.rflags_system ^= 1 << 9),
    ];
    let model = LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 17,
    };
    let mut cpu = CpuState::legacy_real_entry([0x10, 0x18, 0x18, 0x20, 0, 0]);
    cpu.legacy.cr0 = 1 | (1 << 31);
    cpu.legacy.cr3 = 0x8000;
    type Build = fn(&CpuState, LegacyCpuModel) -> LegacyContextStamp;
    type Compare = fn(&LegacyContextStamp, &CpuState, LegacyCpuModel) -> bool;
    let projections: [(char, Build, Compare); 7] = [
        ('c', LegacyContextStamp::new, |s, c, m| {
            s.is_identity_of(c, m)
        }),
        ('p', LegacyContextStamp::new_paged, |s, c, m| {
            s.matches_paged(c, m)
        }),
        (
            'f',
            |c, m| LegacyContextStamp::reduced_identity(c, m, Flat32),
            |s, c, m| s.is_reduced_identity(c, m, Flat32),
        ),
        (
            's',
            |c, m| LegacyContextStamp::reduced_identity(c, m, Segmented),
            |s, c, m| s.is_reduced_identity(c, m, Segmented),
        ),
        (
            'k',
            |c, m| LegacyContextStamp::reduced_identity(c, m, Checked),
            |s, c, m| s.is_reduced_identity(c, m, Checked),
        ),
        (
            'S',
            |c, m| LegacyContextStamp::live_identity(c, m, Segmented),
            |s, c, m| s.is_live_identity(c, m, Segmented),
        ),
        (
            'K',
            |c, m| LegacyContextStamp::live_identity(c, m, Checked),
            |s, c, m| s.is_live_identity(c, m, Checked),
        ),
    ];
    for (letter, build, compare) in projections {
        let stamp = build(&cpu, model);
        assert!(compare(&stamp, &cpu, model), "{letter}");
        let other = LegacyCpuModel {
            model_semantics_id: 18,
            ..model
        };
        assert!(!compare(&stamp, &cpu, other), "{letter} model");
        for (name, readers, edit) in edits {
            let mut changed = cpu.clone();
            edit(&mut changed);
            let names = readers.contains(letter);
            let rebuilt = build(&changed, model);
            assert_eq!(rebuilt != stamp, names, "{letter} {name}: constructor");
            assert_eq!(!compare(&stamp, &changed, model), names, "{letter} {name}");
            let quick = match letter {
                'c' => Some(LegacyContextStamp::quick as fn(&CpuState) -> u64),
                'p' => Some(LegacyContextStamp::quick_paged as fn(&CpuState) -> u64),
                _ => None,
            };
            if let (Some(quick), false) = (quick, names) {
                assert_eq!(quick(&changed), quick(&cpu), "{letter} {name}: quick");
            }
        }
    }
}

#[test]
fn redirected_event_discards_every_private_boundary_before_fetch() {
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(model);
        vm.map(0, 0x2000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu = CpuState::legacy_real_entry([0; 6]);
        cpu.cpu.rip = 0x3000;
        cpu.cpu.flags.if_ = true;
        cpu.sti_shadow = true;
        cpu.ss_shadow = SS_HOLD | NMI_HOLD;
        let execution = cpu.legacy_execution.as_mut().unwrap();
        execution.handoff_service |= HANDOFF_DEBUG;
        execution.event_retry = Some(PendingEvent {
            irq_consumed: false,
            software: false,
            after_nmi: false,
            source: EventSource::SingleStep,
            ip: 0x1000,
            cs: 0,
            origin: Origin::default(),
        });
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 0, "{:?}", run.stop());
        assert!(
            matches!(
                run.stop(),
                StepStop::Exit(Exit::UnmappedMemory { addr: 0x3000, .. })
            ),
            "{:?}",
            run.stop()
        );
        assert!(!cpu.sti_shadow);
        assert_eq!(cpu.ss_shadow, 0);
        let execution = cpu.legacy_execution.as_ref().unwrap();
        assert_eq!(execution.handoff_service & HANDOFF_DEBUG, 0);
        assert!(execution.event_retry.is_none());
        assert!(cpu.irq_ready());
    }
}

#[test]
fn shared_direct_fault_does_not_inherit_a_completed_task_commit() {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    vm.set_exception_delivery(crate::ExceptionDelivery::InGuest);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, b"\xa3\xff\xff").unwrap();
    vm.write_bytes(13 * 4, &[0x00, 0x20, 0, 0]).unwrap();
    vm.write_bytes(0x2000, &[0xf4]).unwrap();
    let mut cpu = vm.new_vcpu();
    // An embedder may return to ordinary real mode after a completed switch.
    cpu.cpu = CpuState::legacy_real_entry([0; 6]);
    cpu.cpu.rip = 0x1000;
    cpu.cpu.gpr[4] = 0x9000;
    let task = &mut cpu.legacy_execution.as_mut().unwrap().task_switch;
    task.committed = true;
    task.completed = true;
    let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
    assert!(matches!(run.stop(), StepStop::Exit(Exit::Hlt)), "{run:?}");
    assert_eq!(run.steps(), 1);
    assert_eq!(cpu.cpu.rip, 0x2001);
    assert_eq!(vm.mem.read(0x8ffa, 2).unwrap(), 0x1000);
}

#[test]
fn direct_publication_rejects_a_source_write_before_registration() {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, b"\xb8\x01\x00\xf4").unwrap();
    *vm.source_read_hook.lock().unwrap() = Some(|vm| {
        vm.write_bytes(0x1001, b"\x02").unwrap();
    });
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
    assert_eq!(run.steps(), 1);
    assert_eq!(cpu.cpu.gpr[0], 2, "a source write must cancel publication");
}

#[test]
fn smc_retains_instruction_contexts_but_nearby_data_keeps_shared_blocks() {
    for (code, smc) in [
        (&b"\xc6\x06\x06\x10\x2a\xb0\x00\xeb\xf7"[..], true),
        (&b"\xa3\x80\x10\xeb\xfb"[..], false),
    ] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(crate::CpuModel::I80386);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x1000;
        for _ in 0..2 {
            assert_eq!(
                cpu.run_steps(&vm, 60, StepOptions::default())
                    .unwrap()
                    .steps(),
                60
            );
            let execution = cpu.legacy_execution.as_ref().unwrap();
            assert_eq!(execution.smc_pages.is_empty(), !smc);
            assert_eq!(execution.lifts, if smc { 3 } else { 0 });
            assert_eq!(execution.blocks.len(), if smc { 3 } else { 0 });
            if smc {
                assert_eq!(cpu.cpu.gpr[0] & 0xff, 42);
            }
        }
        cpu.reset_execution_state(crate::ResetOptions::default());
        assert!(cpu.legacy_execution.as_ref().unwrap().smc_pages.is_empty());
    }
}

#[test]
fn twenty_bit_smc_pages_retain_blocks_outside_the_shared_cache() {
    // A store into the next instruction (MOV byte [1006h],2Ah; MOV AL,0;
    // JMP back): once a store has dropped a block of the page, its blocks
    // stay with the vCPU, the page loses its code tag, and the store
    // leaves no invalidation work; the stored immediate is still fetched.
    for model in [crate::CpuModel::I8088, crate::CpuModel::NecV30] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(model);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, b"\xc6\x06\x06\x10\x2a\xb0\x00\xeb\xf7")
            .unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x1000;
        for _ in 0..2 {
            let run = cpu.run_steps(&vm, 60, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 60);
            assert_eq!(cpu.cpu.gpr[0] & 0xff, 42);
            let execution = cpu.legacy_execution.as_ref().unwrap();
            assert!(!execution.smc_pages.is_empty());
            assert_eq!(execution.retained20.len(), 2);
            assert!(!vm.mem.is_code_page(1));
        }
        let dropped = vm.cache.invalidated_blocks();
        cpu.run_steps(&vm, 60, StepOptions::default()).unwrap();
        assert_eq!(vm.cache.invalidated_blocks(), dropped);
        cpu.reset_execution_state(crate::ResetOptions::default());
        assert_eq!(cpu.legacy_execution.as_ref().unwrap().retained20.len(), 0);
    }
}

#[test]
fn a_twenty_bit_page_returned_to_the_shared_cache_still_notices_a_store() {
    // MOV [BX],CL; INC AX; JMP back. A store of the same byte over INC AX
    // marks the page; stores elsewhere leave its block unchanged until
    // the page returns to the shared cache; a store of INC DX over INC AX
    // is then noticed, the page is marked again and the new instruction
    // runs.
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I8086);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, b"\x88\x0f\x40\xeb\xfb").unwrap();
    let mut cpu = vm.new_vcpu();
    let phase = |cpu: &mut Vcpu, bx: u64, cl: u64, steps: u64| {
        cpu.cpu.rip = 0x1000;
        cpu.cpu.gpr[3] = bx;
        cpu.cpu.gpr[1] = cl;
        let run = cpu.run_steps(&vm, steps, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), steps);
    };
    phase(&mut cpu, 0x1002, 0x40, 30);
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert!(execution.smc_pages.contains(&1));
    assert_ne!(execution.retained20.len(), 0);
    let entries = u64::from(super::super::i8086::RETAINED_MATCHES) + 16;
    phase(&mut cpu, 0x2000, 0x40, 3 * entries);
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert!(!execution.smc_pages.contains(&1));
    assert_eq!(execution.retained20.len(), 0);
    assert!(vm.mem.is_code_page(1));
    let ax = cpu.cpu.gpr[0];
    phase(&mut cpu, 0x1002, 0x42, 30);
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert!(execution.smc_pages.contains(&1));
    assert_eq!(cpu.cpu.gpr[0], ax);
    assert_eq!(cpu.cpu.gpr[2], 10);
}

#[test]
fn twenty_bit_blocks_after_a_delivery_with_a20_off_stay_shared() {
    // An IRQ delivered with A20 off and a selector above F000h: the
    // delivery re-derives the bus lowering, which the twenty-bit bus
    // does not use; without self-modifying code no block is retained.
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I8086);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.mem.write(0x20 * 4, 0x0600, 4).unwrap();
    vm.write_bytes(0x600, b"\x40\x40\xeb\xfc").unwrap();
    vm.write_bytes(0x1000, b"\x90\xeb\xfd").unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    cpu.cpu.gpr[4] = 0x8000;
    cpu.cpu.es = 0xf800;
    cpu.cpu.flags.if_ = true;
    cpu.cpu.legacy.a20_enabled = 0;
    cpu.inject_irq(0x20);
    let run = cpu.run_steps(&vm, 40, StepOptions::default()).unwrap();
    assert_eq!(run.steps(), 40);
    assert_eq!(cpu.legacy_execution.as_ref().unwrap().retained20.len(), 0);
    assert!(vm.mem.is_code_page(0));
}

#[test]
fn smc_direct_scalar_fault_is_restartable_without_a_checkpoint() {
    // SDM Vol 3A §7.5: a fault restores the instruction's input state.
    // Decision-16 §3 retains the completed device read as fault evidence.
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(model);
        vm.set_exception_delivery(crate::ExceptionDelivery::Outward);
        vm.map(0, 0x2000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.map(0x3000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        // Replace the decoded NOP with HLT before ADC [3000h],AX.
        vm.write_bytes(0x1000, b"\xc6\x06\x09\x10\xf4\x11\x06\x00\x30\x90")
            .unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x1000;
        cpu.cpu.gpr[0] = 0x7fff;
        cpu.cpu.flags.cf = true;
        cpu.cpu.flags.of = false;
        let before = cpu.cpu.flags;
        assert_eq!(
            cpu.run_steps(&vm, 1, StepOptions::default())
                .unwrap()
                .steps(),
            1
        );
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 0);
        assert!(
            matches!(
                run.stop(),
                StepStop::Exit(Exit::MmioRead {
                    addr: 0x3000,
                    size: 2,
                    ..
                })
            ),
            "{run:?}"
        );
        assert_eq!(
            crate::legacy::derive_legacy_context(cpu.legacy_model.unwrap(), &cpu.cpu)
                .unwrap()
                .segment_class,
            crate::SegmentClass::Direct
        );
        let execution = cpu.legacy_execution.as_ref().unwrap();
        assert!(!execution.smc_pages.is_empty());
        let ir = &execution
            .blocks
            .values()
            .find(|b| b.ir.guest_start == 0x1005)
            .unwrap()
            .ir;
        assert_eq!(
            ir.legacy_context.unwrap().segment_class,
            crate::SegmentClass::Checked
        );
        assert!(!ir
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::Legacy(crate::legacy::LegacyOp::Checkpoint))));
        cpu.complete_mmio_read(0);
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 0);
        assert!(
            matches!(
                run.stop(),
                StepStop::Exit(Exit::MmioWrite {
                    addr: 0x3000,
                    size: 2,
                    value: 0x8000,
                    ..
                })
            ),
            "{run:?}"
        );
        assert_eq!(cpu.cpu.flags, before);
        vm.unmap(0x3000, 0x1000).unwrap();
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 0);
        let StepStop::Exit(
            exit @ Exit::UnmappedMemory {
                addr: 0x3000,
                access: crate::AccessKind::Write,
                ..
            },
        ) = run.stop()
        else {
            panic!("{run:?}")
        };
        assert_eq!(
            exit.fault_metadata()
                .unwrap()
                .progress()
                .acknowledged_transfers(),
            &[(0x3000, 0)]
        );
        assert_eq!(cpu.cpu.flags, before);
        assert_eq!(
            (cpu.cpu.rip, cpu.cpu.gpr[0], cpu.retired_instructions()),
            (0x1005, 0x7fff, 1)
        );
    }
}

#[test]
fn double_fault_classes_follow_each_generation() {
    // I286 PRM §9.6.2 p. 9-10; I386 PRM §9.8.8 Tables 9-3/9-4 p. 9-13.
    let exception = |vector| EventSource::Exception {
        vector,
        error_code: None,
    };
    let benign = [1, 3, 4, 5, 6, 7, 16];
    for first in benign {
        for second in [0, 9, 10, 11, 12, 13, 14] {
            for generation in [CpuGeneration::I286, CpuGeneration::I386] {
                assert!(!double_fault(
                    generation,
                    exception(first),
                    exception(second)
                ));
            }
        }
    }
    for first in [0, 10, 11, 12, 13] {
        for second in [0, 10, 11, 12, 13] {
            for generation in [CpuGeneration::I286, CpuGeneration::I386] {
                assert!(double_fault(
                    generation,
                    exception(first),
                    exception(second)
                ));
            }
        }
    }
    assert!(!double_fault(
        CpuGeneration::I286,
        exception(9),
        exception(13)
    ));
    assert!(double_fault(
        CpuGeneration::I386,
        exception(9),
        exception(13)
    ));
    assert!(!double_fault(
        CpuGeneration::I386,
        exception(13),
        exception(14)
    ));
    for second in [0, 9, 10, 11, 12, 13, 14] {
        assert!(double_fault(
            CpuGeneration::I386,
            exception(14),
            exception(second)
        ));
    }
    for first in [EventSource::SingleStep, EventSource::Irq(0)] {
        assert!(!double_fault(CpuGeneration::I386, first, exception(13)));
    }
}

#[test]
fn a20_toggles_reuse_shared_and_retained_physical_blocks() {
    let (vm, mut cpu) = a20_loop();
    let mut originals = Vec::new();
    for enabled in [true, false, true, false] {
        cpu.set_a20_enabled(enabled);
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        let block = if enabled {
            let CachedBlock::Interpreted(ir) = vm
                .cache
                .get(BlockKey::machine_direct(0x100000, 0, true))
                .unwrap()
            else {
                unreachable!()
            };
            ir
        } else {
            cpu.legacy_execution
                .as_ref()
                .unwrap()
                .blocks
                .values()
                .next()
                .unwrap()
                .ir
                .clone()
        };
        if originals.len() < 2 {
            originals.push(block);
        } else {
            assert!(Arc::ptr_eq(&block, &originals[usize::from(!enabled)]));
        }
    }
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert_eq!(execution.blocks.len(), 1);
    assert_eq!(execution.lifts, 1);
}

#[test]
fn checked_a20_toggles_reuse_only_the_matching_retained_blocks() {
    let (mut vm, mut cpu) = a20_loop();
    // The one-instruction Checked walk, whose blocks this reads.
    vm.set_checked_blocks_for_test(false);
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].limit = 0xfffe;
    let mut originals = Vec::new();
    for enabled in [true, false, true, false] {
        cpu.set_a20_enabled(enabled);
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        let execution = cpu.legacy_execution.as_ref().unwrap();
        let block = execution
            .blocks
            .iter()
            .find(|(key, _)| key.context_id == execution.context_id)
            .unwrap()
            .1
            .ir
            .clone();
        if originals.len() < 2 {
            originals.push(block);
        } else {
            assert!(Arc::ptr_eq(&block, &originals[usize::from(!enabled)]));
        }
    }
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert_eq!(execution.contexts.len(), 2);
    assert_eq!(execution.blocks.len(), 2);
    assert_eq!(execution.lifts, 2);
}

// spec.md §17.10: NMI blocking forces no one-step dispatch. A handler that
// never executes IRET (it far-jumps back) keeps NMI blocked, and the
// following loop of 10^6 instructions walks exactly the blocks of the same
// loop entered without an NMI.
#[test]
fn a_blocked_nmi_handler_that_never_irets_keeps_ordinary_dispatch() {
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        let walk = |nmi: bool| {
            let mut vm = Vm::new(VmConfig::flat(0x40000));
            vm.set_cpu_model(model);
            vm.map(0, 0x40000, Prot::RWX, RegionKind::Ram).unwrap();
            // INC AX; INC BX; JMP $-2 at 0:1000; JMP FAR 0:1000 at 0:1800.
            vm.write_bytes(0x1000, b"\x40\x43\xeb\xfc").unwrap();
            vm.write_bytes(0x1800, b"\xea\x00\x10\x00\x00").unwrap();
            vm.mem.write(8, 0x1800, 4).unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu.rip = 0x1800;
            cpu.cpu.gpr[4] = 0x8000;
            cpu.interp_scratch.fill_before_block = Some(0);
            if nmi {
                cpu.cpu.rip = 0x1000;
                cpu.raise_nmi().unwrap();
            }
            let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 1);
            assert_eq!((cpu.cpu.cs, cpu.cpu.rip), (0, 0x1000));
            assert_eq!(cpu.nmi_state & NMI_BLOCKED != 0, nmi);
            if nmi {
                cpu.raise_nmi().unwrap();
            }
            let entries = cpu.interp_scratch.block_entries;
            let run = cpu.run_steps(&vm, 999_999, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 999_999);
            assert_eq!(cpu.nmi_state & NMI_BLOCKED != 0, nmi, "never unblocked");
            (
                cpu.interp_scratch.block_entries - entries,
                cpu.cpu.gpr[0],
                cpu.cpu.gpr[3],
                cpu.cpu.rip,
            )
        };
        let (blocked, plain) = (walk(true), walk(false));
        assert!(plain.0 > 1000, "{plain:?}");
        assert_eq!(blocked, plain, "{model:?}");
    }
}

// A Machine at 0:1000 (real mode, SP 8000h) with `code` there, the NMI
// handler `handler` at 0:1800 and the IRQ 20h handler HLT at 0:1900.
fn blocked_nmi_machine(model: crate::CpuModel, code: &[u8], handler: &[u8]) -> (Vm, Vcpu) {
    let mut vm = Vm::new(VmConfig::flat(0x40000));
    vm.set_cpu_model(model);
    vm.map(0, 0x40000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, code).unwrap();
    vm.write_bytes(0x1800, handler).unwrap();
    vm.write_bytes(0x1900, b"\xf4").unwrap();
    vm.mem.write(8, 0x1800, 4).unwrap();
    vm.mem.write(0x80, 0x1900, 4).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    cpu.cpu.gpr[4] = 0x8000;
    (vm, cpu)
}

// spec.md §17.10: while NMI is blocked (I80286, I80386) the walk applies
// the dispatcher's predicate. An edge raised after the dispatcher's word
// test and before the walk's first boundary (here by the scratch hook, at
// every block entry) neither stops the walk nor ends the STI shadow the
// walk carries in. The handler, entered with IF = 0 and never left, is
// STI; CLI; JMP $-4: its only IF = 1 boundary is the one STI shadows, so a
// queued IRQ is never taken. The edge storm walks exactly the blocks of
// the same run with no edges, with or without the IRQ.
#[test]
fn a_blocked_edge_inside_a_walk_neither_stops_it_nor_ends_the_sti_shadow() {
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        for irq in [false, true] {
            let walk = |storm: bool| {
                let (vm, mut cpu) = blocked_nmi_machine(model, b"\x90", b"\xfb\xfa\xeb\xfc");
                cpu.interp_scratch.fill_before_block = Some(0);
                cpu.raise_nmi().unwrap();
                let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
                assert_eq!((run.steps(), cpu.cpu.rip), (1, 0x1801)); // STI
                assert!(cpu.cpu.flags.if_ && cpu.sti_shadow);
                assert_ne!(cpu.nmi_state & NMI_BLOCKED, 0);
                if irq {
                    cpu.inject_irq(0x20);
                }
                if storm {
                    cpu.interp_scratch.nmi_before_block = Some((cpu.nmi_line().unwrap(), 200_000));
                }
                let entries = cpu.interp_scratch.block_entries;
                let run = cpu.run_steps(&vm, 30_000, StepOptions::default()).unwrap();
                assert!(
                    matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)),
                    "{model:?} irq {irq} storm {storm}: {:?} at {:#x}",
                    run.stop(),
                    cpu.cpu.rip
                );
                assert_eq!(run.steps(), 30_000);
                assert_eq!(cpu.has_pending_irq(), irq, "never taken in the shadow");
                assert_ne!(cpu.nmi_state & NMI_BLOCKED, 0);
                if storm {
                    let left = cpu.interp_scratch.nmi_before_block.as_ref().unwrap().1;
                    assert_ne!(left, 0, "an edge at every walk");
                }
                (
                    cpu.interp_scratch.block_entries - entries,
                    format!("{:?}", cpu.cpu),
                )
            };
            let (calm, storm) = (walk(false), walk(true));
            assert!(calm.0 >= 10_000, "{calm:?}");
            assert_eq!(storm, calm, "{model:?} irq {irq}");
        }
    }
}

// spec.md §17.10: an edge raised while blocked that no word test has seen
// yet (here raised at the entry of the IRET's own walk) is still in the
// word when that IRET ends blocking. The I80386 ignores it as it ignores
// the others (80386 PRM §9.2.1 p. 9-3); on the I80286 it stays latched,
// as a remembered edge would be, and is serviced after that IRET (I286
// PRM §9.2 p. 9-3).
#[test]
fn an_edge_raised_in_the_irets_own_walk_follows_the_blocked_rule() {
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        let (vm, mut cpu) = blocked_nmi_machine(model, b"\x90\x90", b"\xcf");
        let line = cpu.nmi_line().unwrap();
        cpu.raise_nmi().unwrap();
        // Delivery costs no step; the hook raises at the IRET's walk.
        cpu.interp_scratch.nmi_before_block = Some((line.clone(), 1));
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        assert_eq!((cpu.cpu.rip, cpu.cpu.gpr[4]), (0x1000, 0x8000));
        assert_eq!(cpu.interp_scratch.nmi_before_block.as_ref().unwrap().1, 0);
        assert_eq!(cpu.nmi_state, 0, "the IRET ended blocking");
        let remember = model == crate::CpuModel::I80286;
        assert_eq!(
            (line.is_raised(), cpu.has_pending_nmi()),
            (remember, remember)
        );
        // The 80286 takes it before the next NOP (the handler's IRET is
        // its one step); the 80386 executes the NOP.
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        assert_eq!(cpu.cpu.rip, if remember { 0x1000 } else { 0x1001 });
        assert_eq!(cpu.retired_instructions(), 2);
        assert!(!line.is_raised() && cpu.nmi_state == 0);
    }
}

fn a20_loop() -> (Vm, Vcpu) {
    let mut vm = Vm::new(VmConfig::flat(0x200000));
    vm.set_legacy_cpu_model(LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 1,
    });
    vm.map(0, 0x200000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0, b"\xeb\xfe").unwrap();
    vm.write_bytes(0x100000, b"\xeb\xfe").unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu = CpuState::legacy_real_entry([0xffff, 0, 0, 0, 0, 0]);
    cpu.cpu.rip = 0x10;
    (vm, cpu)
}

#[test]
#[ignore = "explicit interpreter A20 toggle throughput measurement"]
fn a20_toggle_throughput() {
    let (vm, mut cpu) = a20_loop();
    for enabled in [false, true] {
        cpu.set_a20_enabled(enabled);
        assert_eq!(
            cpu.run_steps(&vm, 1, StepOptions::default())
                .unwrap()
                .steps(),
            1
        );
    }
    for sample in 0..3 {
        let start = std::time::Instant::now();
        for i in 0..200_000 {
            cpu.set_a20_enabled(i & 1 != 0);
            let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 1);
            assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
        }
        let elapsed = start.elapsed().as_secs_f64();
        let execution = cpu.legacy_execution.as_ref().unwrap();
        assert_eq!(cpu.cpu.rip, 0x10);
        assert_eq!(execution.lifts, 1);
        assert_eq!(execution.blocks.len(), 1);
        println!("sample={sample} toggles=200000 elapsed_seconds={elapsed:.6} toggles_per_second={:.0} ns_per_toggle_and_instruction={:.1} lifts=1 cached_blocks=2", 200_000.0 / elapsed, elapsed * 1e9 / 200_000.0);
    }
    assert_eq!(vm.backend.compile_ns(), 0);
}

fn cache_context(
    execution: &mut Execution,
    vm: &Vm,
    cpu: &mut CpuState,
    model: LegacyCpuModel,
    tag: u32,
) -> Vec<Arc<IrBlock>> {
    cpu.legacy.segments[SegmentId::Ds as usize].base = tag;
    execution.sync(cpu, model, false);
    let context = derive_legacy_context(model, cpu).unwrap();
    [0x1000, 0x1006]
        .into_iter()
        .map(|ip| {
            cpu.rip = ip;
            execution
                .resolve::<MACHINE_DISPATCH>(vm, cpu, model, context, &AtomicU64::new(0))
                .unwrap()
                .0
        })
        .collect()
}

#[test]
fn a_paged_event_invalidates_the_validated_run_entry_before_restoring_state() {
    // SDM Vol 3A §§3.4.5, 4.3, 6.12.1.1: cached descriptors, two-level
    // paging, and a same-level interrupt gate to a 16-bit code segment.
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
    for page in 0..16u32 {
        vm.write_bytes(
            0x3000 + 4 * u64::from(page),
            &((page << 12) | 7).to_le_bytes(),
        )
        .unwrap();
    }
    vm.write_bytes(0x1000, &[0x43, 0xeb, 0xfd]).unwrap();
    vm.write_bytes(0x4000, &[0x43, 0xeb, 0xfd]).unwrap();
    for (at, image) in [
        (0x5008, 0x00cf_9b00_0000_ffffu64),
        (0x5010, 0x00cf_9300_0000_ffff),
        (0x5018, 0x0000_9b00_4000_ffff),
    ] {
        vm.write_bytes(at, &image.to_le_bytes()).unwrap();
    }
    vm.write_bytes(
        0x6000 + 0x40 * 8,
        &((0x8e00u64 << 32) | (0x18 << 16)).to_le_bytes(),
    )
    .unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 0x80000001;
    cpu.cpu.legacy.cr3 = 0x2000;
    cpu.cpu.legacy.a20_enabled = 1;
    cpu.cpu.legacy.gdtr.base = 0x5000;
    cpu.cpu.legacy.gdtr.limit = 0x1f;
    cpu.cpu.legacy.idtr.base = 0x6000;
    cpu.cpu.legacy.idtr.limit = 0x207;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    cpu.cpu.cs = 8;
    cpu.cpu.ss = 16;
    cpu.cpu.ds = 16;
    cpu.cpu.es = 16;
    cpu.cpu.rip = 0x1000;
    cpu.cpu.gpr[4] = 0xf000;
    cpu.cpu.gpr[3] = 0x1_fffe;
    cpu.cpu.flags.if_ = true;
    cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
    let mut saved = cpu.cpu.clone();
    saved.rip = 0x1000;
    let epoch = cpu.legacy_execution.as_ref().unwrap().context_epoch;
    cpu.inject_irq(0x40);
    cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
    assert_eq!(cpu.cpu.cs, 0x18);
    assert_eq!(cpu.cpu.legacy.segments[0].base, 0x4000);
    assert!(cpu.legacy_execution.as_ref().unwrap().context_epoch > epoch);
    cpu.cpu = saved.clone();
    assert!(cpu
        .legacy_execution
        .as_ref()
        .unwrap()
        .validated_context(&cpu.cpu, cpu.legacy_model.unwrap())
        .is_none());
    let mut reference = vm.new_vcpu();
    reference.cpu = saved;
    let a = cpu.run_steps(&vm, 1, StepOptions::default());
    let b = reference.run_steps(&vm, 1, StepOptions::default());
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
    assert_eq!(format!("{:?}", cpu.cpu), format!("{:?}", reference.cpu));
    assert_eq!(cpu.cpu.gpr[3], 0x2_0000);
}

#[test]
fn paged_selection_rederives_class_and_keeps_live_data_identity() {
    fn reselect(cpu: &mut Vcpu) -> Result<MachineContext, Exit> {
        let execution = cpu.legacy_execution.as_mut().unwrap();
        paging::paging_state(&mut execution.paging)
            .tlb
            .get_mut()
            .segments
            .refresh(&cpu.cpu);
        cpu.reselect_paged_context()
    }
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 0x80000001;
    cpu.cpu.legacy.a20_enabled = 1;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    cpu.legacy_execution = Some(Box::new(Execution::new()));
    let context = reselect(&mut cpu).unwrap();
    assert_eq!(context.segment_class, crate::SegmentClass::Flat32);
    let initial = cpu.cpu.clone();
    let mut random = 0x2468ace1u32;
    // B, expand-down, limit, unusable and presence change admission or
    // live access checks (SDM Vol 3A §§3.4.3, 3.4.5.1, 6.3).
    for register in [1, 2, 4, 5] {
        cpu.cpu = initial.clone();
        cpu.cpu.legacy.segments[0].attributes &= !0x4000;
        let context = reselect(&mut cpu).unwrap();
        assert_eq!(context.segment_class, crate::SegmentClass::Segmented);
        let id = cpu.legacy_execution.as_ref().unwrap().context_id;
        for i in 0..1024 {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            let c = &mut cpu.cpu.legacy.segments[register];
            c.base = random;
            c.limit = random.rotate_left(11);
            c.attributes = 0x93 | ((random as u16) & 0x4004);
            c.unusable = u8::from(i % 7 == 0);
            let before = cpu.legacy_execution.as_ref().unwrap();
            let (epoch, serial) = (before.context_epoch, before.recent.selection);
            let context = reselect(&mut cpu).unwrap();
            assert_eq!(context.segment_class, crate::SegmentClass::Segmented);
            let after = cpu.legacy_execution.as_ref().unwrap();
            assert_eq!(after.context_id, id);
            assert_eq!(after.context_epoch, epoch + 1);
            assert_ne!(after.recent.selection, serial);
            assert!(after.contexts.len() <= 2);
            assert_eq!(after.links.cleared, 0);
        }
    }
    for edit in 0..7 {
        cpu.cpu = initial.clone();
        reselect(&mut cpu).unwrap();
        match edit {
            0 => cpu.cpu.legacy.segments[1].limit = 0xffff,
            1 => cpu.cpu.legacy.segments[2].attributes |= 4,
            2 => cpu.cpu.legacy.segments[3].attributes &= !0x4000,
            3 => cpu.cpu.legacy.segments[0].attributes &= !0x4000,
            4 => cpu.cpu.legacy.segments[5].attributes &= !0x80,
            5 => {
                cpu.cpu.legacy.segments[1].limit = 0xffff;
                cpu.cpu.legacy.segments[5].attributes &= !0x80;
            }
            _ => {
                cpu.cpu.rflags_system |= 1 << 17;
                cpu.cpu.legacy.cpl = 3;
                for (i, c) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                    *c = crate::legacy::virtual8086_cache(0, i == 0);
                }
            }
        }
        let expected = derive_legacy_context(cpu.legacy_model.unwrap(), &cpu.cpu).unwrap();
        assert_eq!(reselect(&mut cpu).unwrap(), expected, "edit {edit}");
        cpu.cpu = initial.clone();
        assert_eq!(reselect(&mut cpu).unwrap(), context);
    }
}

#[test]
fn a_pending_task_context_is_not_cached_as_the_live_paged_context() {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 0x80000001;
    cpu.cpu.legacy.a20_enabled = 1;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    let model = cpu.legacy_model.unwrap();
    let outgoing = derive_legacy_context(model, &cpu.cpu).unwrap();
    cpu.cpu.legacy.segments[0].attributes &= !0x4000;
    let incoming = derive_legacy_context(model, &cpu.cpu).unwrap();
    assert_ne!(outgoing, incoming);
    let mut execution = Execution::new();
    // A retained continuation may supply its outgoing decode context
    // while the CPU already contains the incoming caches.
    execution.task_switch =
        crate::interp::legacy::tasks::SwitchState::with_pending_context_for_test(
            &cpu.cpu, outgoing,
        );
    cpu.legacy_execution = Some(Box::new(execution));
    assert_eq!(cpu.reselect_paged_context().unwrap(), outgoing);
    cpu.legacy_execution.as_mut().unwrap().task_switch.reset();
    assert_eq!(cpu.reselect_paged_context().unwrap(), incoming);
}

#[test]
fn context_churn_bounds_retained_contexts_and_their_blocks() {
    let (vm, mut cpu) = pe_transition_loop();
    let model = cpu.legacy_model.unwrap();
    let mut execution = Execution::new();
    for tag in 0..(MAX_RETAINED_CONTEXTS * 8) {
        cache_context(&mut execution, &vm, &mut cpu.cpu, model, tag as u32);
        let retained = (tag + 1).min(MAX_RETAINED_CONTEXTS);
        assert_eq!(execution.contexts.len(), retained);
        assert_eq!(execution.blocks.len(), retained * 2);
        assert!(execution.blocks.keys().all(|key| execution
            .contexts
            .values()
            .any(|context| context.id == key.context_id)));
    }
    assert!(execution.contexts.keys().all(|stamp| {
        stamp.state.segments[SegmentId::Ds as usize].base >= (MAX_RETAINED_CONTEXTS * 7) as u32
    }));
}

// Decision O13: a ring-3 loop that enters ring 0 through INT 40h and
// returns with IRET, or through a call gate and returns with RETF,
// retains two contexts, ring 3 and ring 0, and relifts nothing after its
// first round trip.
fn ring_trip_loop(generation: CpuGeneration, call_gate: bool) -> (Vm, Vcpu) {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_legacy_cpu_model(LegacyCpuModel {
        generation,
        model_semantics_id: 1,
    });
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    if call_gate {
        // call far 0033h:0; jmp $-5; at 5000h retf. GDT 30h is a DPL-3
        // 286 call gate to 0008h:5000h with no parameters.
        vm.write_bytes(0x1000, b"\x9a\x00\x00\x33\x00\xeb\xf9")
            .unwrap();
        vm.write_bytes(0x5000, b"\xcb").unwrap();
        vm.write_bytes(0x2030, &[0, 0x50, 8, 0, 0, 0xe4, 0, 0])
            .unwrap();
    } else {
        vm.write_bytes(0x1000, b"\xcd\x40\xeb\xfc").unwrap(); // int 40h; jmp $-2
        vm.write_bytes(0x5000, b"\xcf").unwrap(); // iret
    }
    for (selector, attr) in [(8u64, 0x9bu8), (16, 0x93), (24, 0xfb), (32, 0xf3)] {
        vm.write_bytes(0x2000 + selector, &[0xff, 0xff, 0, 0, 0, attr, 0, 0])
            .unwrap();
    }
    vm.write_bytes(0x2028, &[0x2b, 0, 0, 0x30, 0, 0x83, 0, 0])
        .unwrap();
    vm.write_bytes(0x3002, &[0x00, 0x90, 0x10, 0x00]).unwrap(); // SP0, SS0
    vm.write_bytes(0x3200, &[0, 0x50, 8, 0, 0, 0xe6, 0, 0])
        .unwrap(); // vector 40h
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    cpu.cpu.gpr[4] = 0x8000;
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.cpl = 3;
    [cpu.cpu.cs, cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss] = [0x1b, 0x23, 0x23, 0x23];
    for (i, attr) in [0xfb, 0xf3, 0xf3, 0xf3].into_iter().enumerate() {
        cpu.cpu.legacy.segments[i].attributes = attr;
    }
    // Null FS and GS, as an outward return leaves them (SDM Vol 2A IRET
    // p. 3-495); usable null caches would be one more context each time.
    for segment in [SegmentId::Fs, SegmentId::Gs] {
        cpu.cpu.legacy.segments[segment as usize] = crate::legacy::SegmentCache {
            unusable: 1,
            ..Default::default()
        };
    }
    cpu.cpu.legacy.gdtr.base = 0x2000;
    cpu.cpu.legacy.gdtr.limit = 0x37;
    cpu.cpu.legacy.idtr.base = 0x3000;
    cpu.cpu.legacy.idtr.limit = 0x7ff;
    cpu.cpu.legacy.tr = crate::legacy::SystemSegment {
        selector: 0x28,
        cache: crate::legacy::SegmentCache {
            base: 0x3000,
            limit: 0x2b,
            attributes: 0x83,
            ..Default::default()
        },
        ..Default::default()
    };
    (vm, cpu)
}

#[test]
fn ring_trips_retain_two_contexts_and_relift_nothing() {
    for (generation, call_gate) in [
        (CpuGeneration::I286, false),
        (CpuGeneration::I386, false),
        (CpuGeneration::I286, true),
        (CpuGeneration::I386, true),
    ] {
        let (vm, mut cpu) = ring_trip_loop(generation, call_gate);
        let warm = cpu.run_steps(&vm, 3, StepOptions::default()).unwrap();
        assert_eq!(warm.steps(), 3);
        let warm = cpu.legacy_execution.as_ref().unwrap();
        let (lifts, blocks) = (warm.lifts, warm.blocks.len());
        let run = cpu.run_steps(&vm, 3000, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 3000, "{:?}", run.stop());
        assert_eq!(
            (cpu.cpu.cs, cpu.cpu.rip, cpu.cpu.gpr[4]),
            (0x1b, 0x1000, 0x8000)
        );
        let execution = cpu.legacy_execution.as_ref().unwrap();
        assert_eq!(execution.lifts, lifts);
        assert_eq!(execution.contexts.len(), 2);
        assert_eq!(execution.blocks.len(), blocks);
    }
}

#[test]
#[ignore = "explicit interpreter ring-trip throughput measurement"]
fn ring_trip_throughput() {
    for generation in [CpuGeneration::I286, CpuGeneration::I386] {
        let (vm, mut cpu) = ring_trip_loop(generation, false);
        cpu.run_steps(&vm, 3, StepOptions::default()).unwrap();
        for sample in 0..3 {
            let lifts = cpu.legacy_execution.as_ref().unwrap().lifts;
            let begin = std::time::Instant::now();
            let run = cpu.run_steps(&vm, 300_000, StepOptions::default()).unwrap();
            let elapsed = begin.elapsed().as_secs_f64();
            assert_eq!(run.steps(), 300_000);
            let execution = cpu.legacy_execution.as_ref().unwrap();
            println!("generation={generation:?} sample={sample} trips=100000 elapsed_seconds={elapsed:.6} ns_per_trip={:.1} contexts={} lifts={} cached_blocks={}",
                elapsed * 1e9 / 100_000.0, execution.contexts.len(), execution.lifts - lifts, execution.blocks.len());
        }
    }
}

#[test]
fn context_lru_keeps_hot_contexts_and_their_blocks() {
    let (vm, mut cpu) = pe_transition_loop();
    let model = cpu.legacy_model.unwrap();
    let mut execution = Execution::new();
    let hot: Vec<_> = (0..2)
        .map(|tag| cache_context(&mut execution, &vm, &mut cpu.cpu, model, tag))
        .collect();
    for tag in 2..(MAX_RETAINED_CONTEXTS * 8) {
        cache_context(&mut execution, &vm, &mut cpu.cpu, model, tag as u32);
        let lifts = execution.lifts;
        for (tag, original) in hot.iter().enumerate() {
            let blocks = cache_context(&mut execution, &vm, &mut cpu.cpu, model, tag as u32);
            for (ir, original) in blocks.iter().zip(original) {
                assert!(Arc::ptr_eq(ir, original));
            }
        }
        assert_eq!(execution.lifts, lifts);
        assert!(execution.contexts.len() <= MAX_RETAINED_CONTEXTS);
        assert!(execution.blocks.len() <= MAX_RETAINED_CONTEXTS * 2);
    }
}

#[test]
fn task_register_and_ldtr_separate_retained_context_namespaces() {
    let (vm, mut cpu) = pe_transition_loop();
    let model = cpu.legacy_model.unwrap();
    let mut execution = Execution::new();
    let original = cache_context(&mut execution, &vm, &mut cpu.cpu, model, 0);
    let original_id = execution.context_id;
    let before = cpu.cpu.legacy;
    cpu.cpu.legacy.tr.selector = 24;
    cpu.cpu.legacy.tr.cache.base = 0x4000;
    let task = cache_context(&mut execution, &vm, &mut cpu.cpu, model, 0);
    assert_ne!(execution.context_id, original_id);
    assert!(!Arc::ptr_eq(&original[0], &task[0]));
    let task_id = execution.context_id;
    cpu.cpu.legacy.ldtr.selector = 32;
    cpu.cpu.legacy.ldtr.cache.base = 0x5000;
    let ldt = cache_context(&mut execution, &vm, &mut cpu.cpu, model, 0);
    assert_ne!(execution.context_id, task_id);
    assert!(!Arc::ptr_eq(&task[0], &ldt[0]));
    cpu.cpu.legacy = before;
    let returned = cache_context(&mut execution, &vm, &mut cpu.cpu, model, 0);
    assert_eq!(execution.context_id, original_id);
    assert!(Arc::ptr_eq(&original[0], &returned[0]));
}

fn pe_transition_loop() -> (Vm, Vcpu) {
    // SDM Vol 3A §§12.9.1–12.9.2; 80386 PRM §§14.4–14.5:
    // each round enters USE16 with a far JMP and returns with a real far JMP.
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_legacy_cpu_model(LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 1,
    });
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(
        0x1000,
        b"\x66\xb8\x01\x00\x00\x00\x0f\x22\xc0\xea\x00\x11\x08\x00",
    )
    .unwrap();
    vm.write_bytes(0x1100, b"\x31\xc0\x0f\x22\xc0\xea\x00\x10\x00\x00")
        .unwrap();
    vm.write_bytes(0x2008, b"\xff\xff\x00\x00\x00\x9b\x00\x00")
        .unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].attributes = 0x92;
    cpu.cpu.rip = 0x1000;
    cpu.cpu.legacy.gdtr.base = 0x2000;
    cpu.cpu.legacy.gdtr.limit = 15;
    (vm, cpu)
}

#[test]
#[ignore = "explicit interpreter transition throughput measurement"]
fn pe_transition_throughput() {
    let (vm, mut cpu) = pe_transition_loop();
    let warm = cpu.run_steps(&vm, 600, StepOptions::default()).unwrap();
    assert_eq!(warm.steps(), 600);
    for sample in 0..3 {
        let lifts = cpu.legacy_execution.as_ref().unwrap().lifts;
        let begin = std::time::Instant::now();
        let run = cpu.run_steps(&vm, 600_000, StepOptions::default()).unwrap();
        let elapsed = begin.elapsed().as_secs_f64();
        assert_eq!(run.steps(), 600_000, "{:?}", run.stop());
        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
        assert_eq!(
            (cpu.cpu.rip, cpu.cpu.cs, cpu.cpu.legacy.cr0),
            (0x1000, 0, 0)
        );
        let execution = cpu.legacy_execution.as_ref().unwrap();
        println!("sample={sample} transitions=200000 elapsed_seconds={elapsed:.6} transitions_per_second={:.0} lifts={} cached_blocks={}",
            200_000.0 / elapsed, execution.lifts - lifts, execution.blocks.len());
    }
    assert_eq!(cpu.retired_instructions(), 1_800_600);
    assert_eq!(vm.backend.compile_ns(), 0);
}
#[test]
fn real_delivery_advances_epoch_before_the_handler_can_execute() {
    for irq in [false, true] {
        let model = LegacyCpuModel {
            generation: CpuGeneration::I386,
            model_semantics_id: 1,
        };
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_legacy_cpu_model(model);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, b"\xcd\x20\x43").unwrap();
        vm.write_bytes(0x2080, b"\x00\x02\x00\x01").unwrap();
        vm.write_bytes(0x1200, b"\xf4").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x1000;
        cpu.cpu.gpr[4] = 0x8000;
        cpu.cpu.legacy.idtr.base = 0x2000;
        cpu.cpu.flags.if_ = true;
        if irq {
            cpu.inject_irq(0x20);
        }
        cpu.legacy_execution
            .as_mut()
            .unwrap()
            .sync(&cpu.cpu, model, false);
        let before = cpu.legacy_execution.as_ref().unwrap().context_epoch;
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        assert_eq!(
            cpu.legacy_execution.as_ref().unwrap().context_epoch,
            before + 1
        );
        assert_eq!(cpu.cpu.cs, 0x100);
        assert_eq!(cpu.cpu.rip, if irq { 0x201 } else { 0x200 });
        assert_eq!(cpu.cpu.gpr[3], 0);
    }
}

#[test]
fn system_writes_end_the_block_and_advance_only_the_required_epochs() {
    let model = LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 1,
    };
    for (code, cr0, eax, advances) in [
        (&b"\x0f\x22\xd8"[..], 0, 0, true), // equal CR3 still invalidates
        (&b"\x0f\x22\xd0"[..], 0, 0x1234, false), // live CR2
        (&b"\x0f\x22\xc0"[..], 0, 0x10, true),
        (&b"\x0f\x22\xc0"[..], 0, 0, false),
        (&b"\x0f\x01\xf0"[..], 0x10, 0xe, true),
        (&b"\x0f\x06"[..], 0x18, 0, true),
        (&b"\x0f\x01\x16\x00\x20"[..], 0, 0, true),
        (&b"\x0f\x01\x1e\x00\x20"[..], 0, 0, true),
    ] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_legacy_cpu_model(model);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, code).unwrap();
        vm.write_bytes(0x1000 + code.len() as u64, b"\x43").unwrap();
        vm.write_bytes(0x2000, b"\xff\x03\x00\x30\x00\x00").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.legacy.segments[SegmentId::Ds as usize].attributes = 0x92;
        cpu.cpu.rip = 0x1000;
        cpu.cpu.legacy.cr0 = cr0;
        cpu.cpu.gpr[0] = eax;
        vm.set_checked_blocks_for_test(false);
        // The identity the dispatcher selects for the state's class.
        let class = derive_legacy_context(model, &cpu.cpu)
            .unwrap()
            .segment_class;
        cpu.legacy_execution
            .as_mut()
            .unwrap()
            .sync_class(&cpu.cpu, model, false, class);
        let before = cpu.legacy_execution.as_ref().unwrap().context_epoch;
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1, "{code:02x?}: {:?}", run.stop());
        assert_eq!(cpu.cpu.gpr[3], 0);
        assert_eq!(cpu.cpu.rip, 0x1000 + code.len() as u64);
        assert_eq!(
            cpu.legacy_execution.as_ref().unwrap().context_epoch,
            before + u64::from(advances)
        );
        if code == b"\x0f\x22\xd8" {
            assert!(cpu.legacy_execution.as_ref().unwrap().blocks.is_empty());
        } else {
            assert_eq!(cpu.legacy_execution.as_ref().unwrap().blocks.len(), 1);
        }
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        assert_eq!(cpu.cpu.gpr[3], 1);
    }
}

#[test]
fn epoch_stamp_guards_context_but_not_live_outputs() {
    let model = LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 1,
    };
    let cpu = CpuState::legacy_real_entry([0; 6]);
    let mut e = Execution::new();
    e.sync(&cpu, model, false);
    let epoch = e.context_epoch;
    let mut live = cpu.clone();
    live.legacy.cr2 = 0x1234;
    live.flags.if_ = true;
    e.sync(&live, model, false);
    assert_eq!(e.context_epoch, epoch);
    let edits: [fn(&mut CpuState); 12] = [
        |c| c.legacy.cr0 = 1,
        |c| c.legacy.cr3 = 0x1000,
        |c| c.legacy.cpl = 1,
        |c| c.ds = 3,
        |c| c.legacy.segments[4].base = 0x1000,
        |c| c.legacy.gdtr.limit = 0xff,
        |c| c.legacy.idtr.base = 0x2000,
        |c| c.legacy.ldtr.selector = 8,
        |c| c.legacy.tr.selector = 16,
        |c| c.rflags_system = 0x7000,
        |c| c.legacy.a20_enabled = 0,
        |c| c.legacy.reset_fetch = 1,
    ];
    for edit in edits {
        let mut changed = cpu.clone();
        edit(&mut changed);
        let before = e.context_epoch;
        e.sync(&changed, model, false);
        assert_ne!(e.context_epoch, before);
    }
    let before = e.context_epoch;
    e.sync(
        &cpu,
        LegacyCpuModel {
            model_semantics_id: 2,
            ..model
        },
        false,
    );
    assert_ne!(e.context_epoch, before);
    assert_ne!(e.owner_id, Execution::new().owner_id);
}

// xj-to9.56: Checked blocks have their own bound. A run through more
// distinct instructions than it, in one context, keeps at most the
// bound, and every instruction still executes.
#[test]
fn checked_blocks_stay_within_their_bound() {
    let count = MAX_CHECKED_BLOCKS + MAX_CHECKED_BLOCKS / 2;
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    // The one-instruction Checked walk, which retries, task
    // continuations and SMC-retained Direct pages keep (xj-to9.103).
    vm.set_checked_blocks_for_test(false);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    // INC AX, `count` times, then JMP $.
    let mut code = vec![0x40; count];
    code.extend([0xeb, 0xfe]);
    vm.write_bytes(0x1000, &code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.segments[SegmentId::Es as usize].attributes &= !0x80;
    let context = derive_legacy_context(cpu.legacy_model.unwrap(), &cpu.cpu).unwrap();
    assert_eq!(context.segment_class, crate::SegmentClass::Checked);
    let run = cpu
        .run_steps(&vm, count as u64, StepOptions::default())
        .unwrap();
    assert_eq!(run.steps(), count as u64);
    assert_eq!(cpu.cpu.gpr[0] & 0xffff, count as u64);
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert!(execution.blocks.len() <= MAX_CHECKED_BLOCKS);
    assert!(execution.lifts >= count as u64);
}

#[test]
fn ldtr_and_tr_hidden_changes_share_unpaged_checked_instruction_blocks() {
    // Decisions 18 §3 and 20 named the full system-register caches in a
    // Checked identity; the unpaged Checked identity is reduced
    // (xj-to9.103): no lift reads LDTR or TR, which the helpers that use
    // them read live, so each edit keeps the identity and its IR. The
    // one-instruction Checked walk, whose blocks this reads.
    for model in [crate::CpuModel::I80286, crate::CpuModel::I80386] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(model);
        vm.set_checked_blocks_for_test(false);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, b"\xeb\xfe").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x1000;
        cpu.cpu.legacy.cr0 = 1;
        // Keep this a Checked-cache identity witness on both models: the
        // 80286 admission reads no GS cache, so clear P on ES, unused here.
        cpu.cpu.legacy.segments[SegmentId::Es as usize].attributes &= !0x80;
        let initial = cpu.cpu.legacy;
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        let execution = cpu.legacy_execution.as_ref().unwrap();
        let id = execution.context_id;
        let original = execution.blocks.values().next().unwrap().ir.clone();
        let edits: [fn(&mut LegacyCpuState); 8] = [
            |s| s.ldtr.cache.base = 0x2000,
            |s| s.ldtr.cache.limit = 0xff,
            |s| s.ldtr.cache.attributes = 0x82,
            |s| s.ldtr.cache.unusable = 1,
            |s| s.tr.cache.base = 0x3000,
            |s| s.tr.cache.limit = 0x67,
            |s| s.tr.cache.attributes = 0x83,
            |s| s.tr.cache.unusable = 1,
        ];
        for edit in edits {
            cpu.cpu.legacy = initial;
            edit(&mut cpu.cpu.legacy);
            let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 1);
            let execution = cpu.legacy_execution.as_ref().unwrap();
            assert_eq!(execution.context_id, id);
            let block = execution
                .blocks
                .iter()
                .find(|(key, _)| key.context_id == execution.context_id)
                .unwrap()
                .1;
            assert!(Arc::ptr_eq(&original, &block.ir));
            cpu.cpu.legacy = initial;
            let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 1);
            let execution = cpu.legacy_execution.as_ref().unwrap();
            assert_eq!(execution.context_id, id);
            let block = execution
                .blocks
                .iter()
                .find(|(key, _)| key.context_id == id)
                .unwrap()
                .1;
            assert!(Arc::ptr_eq(&original, &block.ir));
        }
        assert_eq!(cpu.legacy_execution.as_ref().unwrap().lifts, 1);
    }
}

#[test]
fn epoch_rollover_drops_populated_contexts_before_reusing_ids() {
    let (vm, mut cpu) = pe_transition_loop();
    let model = cpu.legacy_model.unwrap();
    let mut execution = Execution::new();
    let mut original = Vec::new();
    for tag in 0..3 {
        original.push(cache_context(&mut execution, &vm, &mut cpu.cpu, model, tag));
        assert_eq!(execution.context_id, u64::from(tag));
    }
    assert_eq!(execution.contexts.len(), 3);
    assert_eq!(execution.blocks.len(), 6);
    execution.context_epoch = u64::MAX;
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].base = 0;
    execution.sync(&cpu.cpu, model, true);
    assert_eq!(execution.context_epoch, 0);
    assert_eq!(execution.context_id, 0);
    assert_eq!(execution.contexts.len(), 1);
    assert!(execution.blocks.is_empty());
    for (tag, old_blocks) in original.iter().enumerate() {
        let blocks = cache_context(&mut execution, &vm, &mut cpu.cpu, model, tag as u32);
        assert_eq!(execution.context_id, tag as u64);
        for (ir, old) in blocks.iter().zip(old_blocks) {
            assert!(!Arc::ptr_eq(ir, old));
        }
    }
    assert_eq!(execution.blocks.len(), 6);
    assert_eq!(execution.lifts, 12);
}

#[test]
fn pe_transitions_reuse_both_regimes_without_relifting_or_flushing_other_contexts() {
    let (mut vm, mut cpu) = pe_transition_loop();
    // The one-instruction Checked walk, whose blocks this reads.
    vm.set_checked_blocks_for_test(false);
    // Exercise the retained Checked cache, independently of Segmented admission.
    cpu.cpu.legacy.segments[SegmentId::Gs as usize].attributes &= !0x80;
    let warm = cpu.run_steps(&vm, 6, StepOptions::default()).unwrap();
    assert_eq!(warm.steps(), 6, "{:?}", warm.stop());
    let execution = cpu.legacy_execution.as_ref().unwrap();
    // The reduced unpaged Checked identity (xj-to9.103) names CR0.PE and
    // the CS cache, which the GDT's code descriptor leaves as the real
    // one, and not the CS selector: two identities, not four.
    assert_eq!(execution.contexts.len(), 2);
    assert_eq!(execution.blocks.len(), 6);
    assert_eq!(execution.lifts, 6);
    let blocks: Vec<_> = execution
        .blocks
        .iter()
        .map(|(key, block)| (*key, block.ir.clone()))
        .collect();
    let before_epoch = execution.context_epoch;
    for count in [1, 2, 3, 6, 600] {
        let run = cpu.run_steps(&vm, count, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), count, "{:?}", run.stop());
    }
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert!(execution.context_epoch > before_epoch);
    assert_eq!(execution.contexts.len(), 2);
    assert_eq!(execution.blocks.len(), 6);
    assert_eq!(execution.lifts, 6);
    for (key, ir) in blocks {
        assert!(Arc::ptr_eq(&ir, &execution.blocks[&key].ir));
    }
}

#[test]
fn direct_protected_round_trips_reuse_both_cache_namespaces() {
    let (mut vm, mut cpu) = pe_transition_loop();
    // The one-instruction Checked walk, whose blocks this reads.
    vm.set_checked_blocks_for_test(false);
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].attributes = 0x93;
    let warm = cpu.run_steps(&vm, 6, StepOptions::default()).unwrap();
    assert_eq!(warm.steps(), 6, "{:?}", warm.stop());
    let key = BlockKey::machine_direct(0x1000, 0, true);
    let CachedBlock::Interpreted(direct) = vm.cache.get(key).unwrap() else {
        unreachable!()
    };
    assert_eq!(direct.icount, 1);
    assert_eq!(
        direct.legacy_context.unwrap().segment_class,
        crate::SegmentClass::Direct
    );
    let blocks: Vec<_> = cpu
        .legacy_execution
        .as_ref()
        .unwrap()
        .blocks
        .iter()
        .map(|(key, block)| (*key, block.ir.clone()))
        .collect();
    assert!(!blocks.is_empty());
    let lifts = cpu.legacy_execution.as_ref().unwrap().lifts;
    let run = cpu.run_steps(&vm, 600, StepOptions::default()).unwrap();
    assert_eq!(run.steps(), 600, "{:?}", run.stop());
    let CachedBlock::Interpreted(reused) = vm.cache.get(key).unwrap() else {
        unreachable!()
    };
    assert!(Arc::ptr_eq(&direct, &reused));
    let execution = cpu.legacy_execution.as_ref().unwrap();
    assert_eq!(execution.lifts, lifts);
    for (key, ir) in blocks {
        assert!(Arc::ptr_eq(&ir, &execution.blocks[&key].ir));
    }
}

#[test]
fn reused_contexts_revalidate_code_bytes_and_between_run_cache_edits() {
    let (vm, mut cpu) = pe_transition_loop();
    // Exercise the retained Checked cache, independently of Segmented admission.
    cpu.cpu.legacy.segments[SegmentId::Gs as usize].attributes &= !0x80;
    let model = cpu.legacy_model.unwrap();
    let mut execution = Execution::new();
    let mut original = Vec::new();
    for pe in [0, 1] {
        cpu.cpu.legacy.cr0 = pe;
        let context = derive_legacy_context(model, &cpu.cpu).unwrap();
        execution.sync(&cpu.cpu, model, false);
        original.push(
            execution
                .resolve::<MACHINE_DISPATCH>(&vm, &cpu.cpu, model, context, &AtomicU64::new(0))
                .unwrap()
                .0,
        );
    }
    for pe in [0, 1] {
        cpu.cpu.legacy.cr0 = pe;
        let context = derive_legacy_context(model, &cpu.cpu).unwrap();
        execution.sync(&cpu.cpu, model, false);
        let ir = execution
            .resolve::<MACHINE_DISPATCH>(&vm, &cpu.cpu, model, context, &AtomicU64::new(0))
            .unwrap()
            .0;
        assert!(Arc::ptr_eq(&ir, &original[pe as usize]));
    }
    vm.write_bytes(0x1002, &2u32.to_le_bytes()).unwrap();
    for pe in [0, 1] {
        cpu.cpu.legacy.cr0 = pe;
        let context = derive_legacy_context(model, &cpu.cpu).unwrap();
        execution.sync(&cpu.cpu, model, false);
        let ir = execution
            .resolve::<MACHINE_DISPATCH>(&vm, &cpu.cpu, model, context, &AtomicU64::new(0))
            .unwrap()
            .0;
        assert!(!Arc::ptr_eq(&ir, &original[pe as usize]));
    }
    let before_id = execution.context_id;
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].limit = 0x12345;
    execution.sync(&cpu.cpu, model, false);
    assert_ne!(execution.context_id, before_id);
    let context = derive_legacy_context(model, &cpu.cpu).unwrap();
    execution
        .resolve::<MACHINE_DISPATCH>(&vm, &cpu.cpu, model, context, &AtomicU64::new(0))
        .unwrap();
    assert_eq!(execution.blocks.len(), 3);
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].limit = 0xffff;
    execution.sync(&cpu.cpu, model, false);
    assert_eq!(execution.context_id, before_id);
    assert_eq!(execution.lifts, 5);
}

#[test]
fn backend_callbacks_allow_a_second_vcpu_to_register_on_another_thread() {
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Weak};
    use std::time::Duration;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Callback {
        Admission,
        Capture,
        Materialize,
        Invalidate,
        Completion,
        Lifetime,
    }
    struct WaitingBackend {
        vm: Arc<Mutex<Weak<Vm>>>,
        armed: Arc<AtomicBool>,
        callback: Callback,
    }
    impl WaitingBackend {
        fn wait(&self, callback: Callback) {
            if self.callback != callback || !self.armed.swap(false, Ordering::Relaxed) {
                return;
            }
            let vm = self.vm.lock().unwrap().upgrade().unwrap();
            let (done, completed) = mpsc::channel();
            let thread = std::thread::spawn(move || {
                drop(vm.new_vcpu());
                let _ = done.send(());
            });
            completed
                .recv_timeout(Duration::from_secs(2))
                .unwrap_or_else(|_| panic!("{callback:?} blocked second-vCPU admission"));
            thread.join().unwrap();
        }
    }
    impl Backend for WaitingBackend {
        fn compiles_machine(&self) -> bool {
            self.wait(Callback::Admission);
            self.wait(Callback::Capture);
            true
        }
        fn materialize(
            &self,
            ir: &IrBlock,
            _: MemConsistency,
            _: Option<(u64, u64)>,
            _: u64,
        ) -> CachedBlock {
            CachedBlock::Interpreted(Arc::new(ir.clone()))
        }
        fn materialize_machine(
            &self,
            _: &IrBlock,
            _: MemConsistency,
            _: u64,
            _: crate::GuestUnit,
        ) -> Option<crate::CompiledPtr> {
            self.wait(Callback::Materialize);
            None
        }
        fn invalidate_links(&self) {
            self.wait(Callback::Invalidate);
        }
        fn tier_up_finished(&self) -> Vec<TierUpFinished> {
            self.wait(Callback::Completion);
            Vec::new()
        }
        fn code_lifetime(&self) -> Option<Arc<crate::code_lifetime::CodeLifetime>> {
            self.wait(Callback::Lifetime);
            None
        }
    }

    for callback in [
        Callback::Admission,
        Callback::Capture,
        Callback::Materialize,
        Callback::Invalidate,
        Callback::Completion,
        Callback::Lifetime,
    ] {
        let weak = Arc::new(Mutex::new(Weak::new()));
        let armed = Arc::new(AtomicBool::new(false));
        let mut vm = crate::with_barrier_unavailable(|| {
            Vm::with_backend(
                VmConfig::flat(0x10000),
                Box::new(WaitingBackend {
                    vm: weak.clone(),
                    armed: armed.clone(),
                    callback,
                }),
            )
        });
        vm.set_cpu_model(crate::CpuModel::I80386);
        vm.set_tier_up_after(Some(1));
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, &[0x43, 0xeb, 0xfd]).unwrap();
        let vm = Arc::new(vm);
        *weak.lock().unwrap() = Arc::downgrade(&vm);
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x1000;
        if matches!(callback, Callback::Admission | Callback::Materialize) {
            armed.store(true, Ordering::Relaxed);
            cpu.run_steps(&vm, 4, StepOptions::default()).unwrap();
        } else {
            // Populate a source-tagged interpreted unit before the SMC case.
            cpu.run_steps(&vm, 4, StepOptions::default()).unwrap();
            armed.store(true, Ordering::Relaxed);
            let _execution = vm.mem.enter_execution(&cpu.fault_entry.admission);
            match callback {
                Callback::Capture => {
                    assert!(compiled::captures(&vm));
                }
                Callback::Invalidate => {
                    vm.write_bytes(0x1000, &[0x4b]).unwrap();
                    vm.handle_smc(&cpu.exit_request.word);
                }
                Callback::Completion => {
                    compiled::drain(&vm, &cpu.exit_request.word, &cpu.engine_sections);
                }
                Callback::Lifetime => {
                    super::super::discard_materialized(
                        &vm,
                        &CachedBlock::Interpreted(Arc::new(
                            crate::lift::lift_block(
                                &vm.mem,
                                crate::lift::FetchAddr::flat(0x1000),
                                CpuMode::Real16,
                            )
                            .unwrap(),
                        )),
                    );
                }
                _ => unreachable!(),
            }
        }
        assert!(
            !armed.load(Ordering::Relaxed),
            "{callback:?} was not called"
        );
        assert!(vm.mem.machine_stores_need_fence(), "{callback:?}");
    }
}
