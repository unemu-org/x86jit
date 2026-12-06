//! SDM Vol 3A §14.6: refetch modified later instructions after completing
//! the store, including its register and flag updates (spec.md §10).
//! SDM Vol 2A §3.2 INC, Flags Affected; Vol 2B §4.3 PUSH and STOS,
//! Operation: the storing instruction completes flags, SP and DI respectively.
use x86jit_core::{
    Backend, CpuMode, CpuModel, Exit, InterpreterBackend, MachineJitMode, Prot, Reg, RegionCaps,
    RegionKind, StepOptions, StepStop, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const START: u64 = 0x4000;

fn application(mode: CpuMode, jit: bool, region: bool, length: bool, looping: bool) {
    let compiled = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let caps = RegionCaps {
        max_blocks: 8,
        max_icount: 128,
    };
    let backend = if region {
        JitBackend::with_superblocks(caps)
    } else {
        JitBackend::new()
    };
    backend.enable_icount();
    backend.set_unit_digest_observer({
        let compiled = compiled.clone();
        move |_| {
            compiled.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    });
    let backend: Box<dyn Backend> = if jit {
        Box::new(backend)
    } else {
        Box::new(InterpreterBackend)
    };
    let mut vm = Vm::with_backend(VmConfig::flat(0x10000), backend);
    vm.set_cpu_mode(mode);
    vm.set_tier_up_after(None);
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    let (code, target, expected, count): (&[u8], u64, u64, u64) = if looping {
        // MOV ECX,3; JMP body; INC byte [RBX]; MOV AL,0; DEC ECX; JNZ body; HLT.
        (
            &[
                0xb9, 3, 0, 0, 0, 0xeb, 0, 0xfe, 3, 0xb0, 0, 0xff, 0xc9, 0x75, 0xf8, 0xf4,
            ],
            START + 10,
            3,
            15,
        )
    } else if length {
        // Two NOPs become the single, two-byte MOV AL,90h.
        (&[0xc6, 3, 0xb0, 0x90, 0x90, 0xf4], START + 3, 0x90, 3)
    } else {
        (&[0xc6, 3, 0x42, 0xb0, 0, 0xf4], START + 4, 0x42, 3)
    };
    vm.write_bytes(START, code).unwrap();
    if jit && region {
        vm.test_support_force_region(START, caps, 0x1f80).unwrap();
        assert!(vm.cache_stats().regions > 0);
    }
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, START);
    cpu.set_reg(Reg::Rbx, target);
    assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
    assert_eq!(cpu.reg(Reg::Rax), expected);
    assert_eq!(cpu.executed_instructions(), count);
    if jit {
        assert!(compiled.load(std::sync::atomic::Ordering::Relaxed) > 0);
    }
}

macro_rules! application_witness {
    ($name:ident, $jit:expr, $region:expr, $length:expr, $looping:expr) => {
        #[test]
        fn $name() {
            for mode in [CpuMode::Long64, CpuMode::Compat32] {
                application(mode, $jit, $region, $length, $looping);
            }
        }
    };
}
application_witness!(interp_forward, false, false, false, false);
application_witness!(interp_length, false, false, true, false);
application_witness!(interp_loop, false, false, false, true);
application_witness!(block_forward, true, false, false, false);
application_witness!(block_length, true, false, true, false);
application_witness!(block_loop, true, false, false, true);
application_witness!(region_forward, true, true, false, false);
application_witness!(region_length, true, true, true, false);
application_witness!(region_loop, true, true, false, true);

#[test]
fn storing_instruction_commits_registers_and_flags() {
    for jit in [false, true] {
        for region in [false, true] {
            for kind in 0..3 {
                let backend = if region {
                    JitBackend::with_superblocks(RegionCaps {
                        max_blocks: 8,
                        max_icount: 128,
                    })
                } else {
                    JitBackend::new()
                };
                backend.enable_icount();
                let backend: Box<dyn Backend> = if jit {
                    Box::new(backend)
                } else {
                    Box::new(InterpreterBackend)
                };
                let mut vm = Vm::with_backend(VmConfig::flat(0x10000), backend);
                vm.set_tier_up_after(None);
                vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
                let code: &[u8] = match kind {
                    0 => &[0xfe, 3, 0xb0, 0xff, 0xf4], // INC byte [RBX]; MOV AL,ffh; HLT.
                    1 => &[0xaa, 0xb0, 0, 0xf4],       // STOSB; MOV AL,0; HLT.
                    _ => &[0x50, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xf4],
                };
                vm.write_bytes(START, code).unwrap();
                if jit && region {
                    vm.test_support_force_region(
                        START,
                        RegionCaps {
                            max_blocks: 8,
                            max_icount: 128,
                        },
                        0x1f80,
                    )
                    .unwrap();
                }
                let mut cpu = vm.new_vcpu();
                cpu.set_reg(Reg::Rip, START);
                cpu.set_reg(Reg::Rbx, START + 3);
                cpu.set_reg(Reg::Rdi, START + 2);
                cpu.set_reg(Reg::Rsp, START + 9);
                cpu.set_reg(
                    Reg::Rax,
                    if kind == 2 {
                        0x9090_9090_9090_42b0
                    } else {
                        0x42
                    },
                );
                assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
                match kind {
                    0 => {
                        assert_eq!(cpu.reg(Reg::Rax), 0);
                        assert!(cpu.cpu.flags.zf);
                    }
                    1 => {
                        assert_eq!(cpu.reg(Reg::Rax), 0x42);
                        assert_eq!(cpu.reg(Reg::Rdi), START + 3);
                    }
                    _ => {
                        assert_eq!(cpu.reg(Reg::Rax), 0x9090_9090_9090_4242);
                        assert_eq!(cpu.reg(Reg::Rsp), START + 1);
                    }
                }
                assert_eq!(cpu.executed_instructions(), if kind == 2 { 9 } else { 3 });
            }
        }
    }
}

#[test]
fn push_flags_commits_sp_before_refetch() {
    for jit in [false, true] {
        let backend = JitBackend::new();
        backend.enable_icount();
        let backend: Box<dyn Backend> = if jit {
            Box::new(backend)
        } else {
            Box::new(InterpreterBackend)
        };
        let mut vm = Vm::with_backend(VmConfig::flat(0x10000), backend);
        vm.set_tier_up_after(None);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        // SDM Vol 1 §3.4.3 Fig. 3-8; Vol 2B §4.3 PUSHF/PUSHFD/PUSHFQ:
        // PUSHFQ changes the following NOP to RET (the pushed image is C3h).
        vm.write_bytes(
            START,
            &[0x9c, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xf4],
        )
        .unwrap();
        vm.write_bytes(0xc3, &[0xf4]).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, START);
        cpu.set_reg(Reg::Rsp, START + 9);
        cpu.cpu.flags.cf = true;
        cpu.cpu.flags.zf = true;
        cpu.cpu.flags.sf = true;
        cpu.cpu.flags.pf_src = 1;
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rsp), START + 9);
        assert_eq!(cpu.reg(Reg::Rip), 0xc4);
        assert_eq!(cpu.executed_instructions(), 3);
    }
}

#[test]
fn completed_prefix_consumes_one_block_budget() {
    for region in [false, true] {
        let caps = RegionCaps {
            max_blocks: 8,
            max_icount: 128,
        };
        let backend = if region {
            JitBackend::with_superblocks(caps)
        } else {
            JitBackend::new()
        };
        backend.enable_icount();
        let mut vm = Vm::with_backend(VmConfig::flat(0x10000), Box::new(backend));
        vm.set_tier_up_after(None);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(START, &[0x90, 0xfe, 3, 0xb0, 0xff, 0xf4])
            .unwrap();
        if region {
            vm.test_support_force_region(START, caps, 0x1f80).unwrap();
        }
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, START);
        cpu.set_reg(Reg::Rbx, START + 4);
        assert!(matches!(cpu.run(&vm, Some(1)), Exit::BudgetExhausted));
        assert_eq!(cpu.reg(Reg::Rip), START + 3);
        assert_eq!(cpu.executed_instructions(), 2);
        assert!(cpu.cpu.flags.zf);
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        assert_eq!(cpu.executed_instructions(), 4);
        assert_eq!(cpu.reg(Reg::Rax), 0);
    }
}

#[test]
fn region_late_patch_preserves_prior_iterations_and_fuel() {
    for jit in [false, true] {
        let caps = RegionCaps {
            max_blocks: 8,
            max_icount: 128,
        };
        let backend = JitBackend::with_superblocks(caps);
        backend.enable_icount();
        let backend: Box<dyn Backend> = if jit {
            Box::new(backend)
        } else {
            Box::new(InterpreterBackend)
        };
        let mut vm = Vm::with_backend(VmConfig::flat(0x10000), backend);
        vm.set_tier_up_after(None);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        // The first two iterations store data; the third changes MOV AL's immediate.
        vm.write_bytes(
            START,
            &[
                0xb9, 3, 0, 0, 0, 0xeb, 0, 0xfe, 3, 0xb0, 0, 0x81, 0xc3, 0, 0x10, 0, 0, 0xff, 0xc9,
                0x75, 0xf2, 0xf4,
            ],
        )
        .unwrap();
        if jit {
            vm.test_support_force_region(START, caps, 0x1f80).unwrap();
        }
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, START);
        cpu.set_reg(Reg::Rbx, START + 10 - 0x2000);
        assert!(matches!(cpu.run(&vm, Some(3)), Exit::BudgetExhausted));
        assert_eq!(cpu.reg(Reg::Rip), START + 7);
        assert_eq!(cpu.executed_instructions(), 12);
        assert!(matches!(cpu.run(&vm, Some(1)), Exit::BudgetExhausted));
        assert_eq!(cpu.reg(Reg::Rip), START + 9);
        assert_eq!(cpu.executed_instructions(), 13);
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        assert_eq!(cpu.executed_instructions(), 18);
        assert_eq!(cpu.reg(Reg::Rax), 1);
        assert_eq!(cpu.reg(Reg::Rbx), START + 10 + 0x1000);
        assert_eq!(cpu.reg(Reg::Rcx), 0);
    }
}

#[test]
fn machine_instruction_boundary() {
    for mode in [MachineJitMode::Off, MachineJitMode::Forced] {
        for case in 0..3 {
            let mut vm = Vm::with_backend(VmConfig::flat(0x10000), Box::new(JitBackend::new()));
            vm.set_cpu_model(CpuModel::I80386);
            vm.set_machine_jit_for_test(mode);
            vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
            let code: &[u8] = if case == 2 {
                &[
                    0xb9, 3, 0, 0, 0, 0xeb, 0, 0xfe, 3, 0xb0, 0, 0xff, 0xc9, 0x75, 0xf8, 0xf4,
                ]
            } else if case == 1 {
                &[0xc6, 3, 0xb0, 0x90, 0x90, 0xf4]
            } else {
                &[0xfe, 3, 0xb0, 0xff, 0xf4]
            };
            vm.write_bytes(START, code).unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu.legacy = x86jit_core::CpuState::legacy_real_entry([0; 6]).legacy;
            cpu.cpu.legacy.cr0 = 1;
            for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                cache.base = 0;
                cache.limit = u32::MAX;
                cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
            }
            cpu.cpu.cs = 8;
            cpu.cpu.ds = 16;
            cpu.cpu.es = 16;
            cpu.cpu.ss = 16;
            cpu.cpu.fs = 16;
            cpu.cpu.gs = 16;
            cpu.set_a20_enabled(true);
            cpu.set_reg(Reg::Rip, START);
            cpu.set_reg(Reg::Rbx, START + if case == 2 { 10 } else { 3 });
            let result = cpu.run_steps(&vm, 64, StepOptions::default()).unwrap();
            assert!(matches!(result.stop(), StepStop::Exit(Exit::Hlt)));
            assert_eq!(result.steps(), if case == 2 { 15 } else { 3 });
            assert_eq!(
                cpu.reg(Reg::Rax),
                match case {
                    0 => 0,
                    1 => 0x90,
                    _ => 3,
                }
            );
            assert_eq!(cpu.retired_instructions(), if case == 2 { 15 } else { 3 });
            if case == 0 {
                assert!(cpu.cpu.flags.zf);
            }
            if mode == MachineJitMode::Forced {
                assert!(
                    cpu.machine_jit_counters_for_test().entries > 0,
                    "{:?}",
                    cpu.machine_jit_counters_for_test()
                );
                assert_eq!(cpu.machine_jit_counters_for_test().helper_defers, 0);
                if case == 1 {
                    assert!(
                        cpu.machine_jit_counters_for_test().stops > 0,
                        "a length-changing store must stop at the instruction boundary"
                    );
                }
            }
        }
    }
}
