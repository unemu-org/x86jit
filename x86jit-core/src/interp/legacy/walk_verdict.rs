use super::*;

#[test]
fn an_op_outside_the_walk_is_refused_at_its_instruction() {
    // The `supported` verdict is taken when a block is built: only a
    // `flat32_ordinary` block gets the Direct walk, whose instructions skip
    // the run-time scan. An instruction carrying any other op (no 80386
    // or 80486 encoding lifts to one; this IR is hand-built) ends the
    // block before it and runs alone on the Protected walk, which refuses
    // it before it changes anything, the earlier instruction retired.
    let mut vm = crate::Vm::new(crate::VmConfig::flat(0x4000));
    vm.map(0, 0x4000, crate::Prot::RWX, crate::RegionKind::Ram)
        .unwrap();
    let mut cpu = CpuState {
        rip: 0x1000,
        ..CpuState::default()
    };
    cpu.legacy.cr0 = 1;
    cpu.legacy.a20_enabled = 1;
    for (i, cache) in cpu.legacy.segments[..4].iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x9b } else { 0x93 } | 0x4000;
    }
    let model = crate::CpuModel::I80386.legacy_model();
    let context = legacy::derive_legacy_context(model, &cpu).unwrap();
    assert_eq!(context.segment_class, crate::SegmentClass::Flat32);
    let lift = |bytes: &[u8], ip| crate::lift::legacy::instruction(bytes, ip, context).unwrap();
    let first = lift(b"\x40", 0x1000); // INC EAX
    let mut second = lift(b"\x43", 0x1001); // INC EBX, then the foreign op
    second.ops.push(IrOp::Cpuid);
    assert!(!supported(&IrOp::Cpuid));
    let mut joined = first.clone();
    joined.ops.extend(second.ops.iter().cloned());
    joined.guest_len += second.guest_len;
    joined.icount += 1;

    // Build-time verdicts: the ordinary prefix is proven, the rest is not.
    assert!(matches!(BlockWalk::for_flat32(&first), BlockWalk::Direct));
    assert!(matches!(
        BlockWalk::for_flat32(&second),
        BlockWalk::Protected
    ));
    assert!(matches!(
        BlockWalk::for_flat32(&joined),
        BlockWalk::Protected
    ));

    let refused = |progress: &Progress| {
        matches!(
            progress.outcome,
            Some(Err(Exit::UnsupportedSystemContext {
                operation: crate::UnsupportedSystemOperation::LegacyInstruction,
                ..
            }))
        )
    };
    let exit_word = std::sync::atomic::AtomicU64::new(0);
    let mut scratch = Vec::new();
    let mut tasks = tasks::SwitchState::default();
    let mut run = |ir: &IrBlock, cpu: &mut CpuState| {
        execute_block::<false, 0, false, false>(
            BlockWalk::for_flat32(ir),
            ir,
            cpu,
            &vm.mem,
            &mut scratch,
            u64::MAX,
            &exit_word,
            &mut tasks,
            false,
            0,
            false,
            false,
        )
    };
    let start = cpu.clone();
    // The block the lifter builds stops before the foreign instruction.
    let progress = run(&first, &mut cpu);
    assert_eq!((progress.retired, cpu.rip, cpu.gpr[0]), (1, 0x1001, 1));
    let after_first = cpu.gpr;
    let progress = run(&second, &mut cpu);
    assert!(refused(&progress));
    assert_eq!((progress.steps, progress.retired), (0, 0));
    assert_eq!((cpu.rip, cpu.gpr), (0x1001, after_first));
    // A block holding it whole is refused at its start, as before.
    cpu = start.clone();
    let progress = run(&joined, &mut cpu);
    assert!(refused(&progress));
    assert_eq!((progress.steps, progress.retired), (0, 0));
    assert_eq!((cpu.rip, cpu.gpr), (0x1000, start.gpr));
}
