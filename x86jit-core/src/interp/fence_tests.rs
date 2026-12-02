use super::FENCE_ORDERS;
use crate::{Exit, Prot, Reg, RegionKind, Vm, VmConfig};
use std::sync::atomic::Ordering;

#[test]
fn iret_completion_fence_follows_successful_stack_reads() {
    use super::{control::exec_iret_real, Access, CpuState, InterpResult};
    use crate::{Memory, MemoryModel};

    fn check<const ROUTED: bool>() {
        // SDM Vol 3A §11.3: IRET must complete its stack reads before
        // following guest instructions execute. Failed reads do not retire it.
        for words in 0..=3 {
            let mut mem = Memory::new(MemoryModel::Flat { size: 0x10000 });
            if words != 0 {
                mem.map(0x8000, words * 2, Prot::RW, RegionKind::Ram)
                    .unwrap();
                for (index, value) in [0x2000, 0x0010, 0x0202].into_iter().take(words).enumerate() {
                    mem.write(0x8000 + index as u64 * 2, value, 2).unwrap();
                }
            }
            let mut cpu = CpuState::default();
            cpu.gpr[4] = 0x8000;
            FENCE_ORDERS.with(|orders| orders.set([None; 4]));
            let result = exec_iret_real(&mut cpu, Access::<ROUTED>::new(&mem), 0x1000);
            if words == 3 {
                assert!(matches!(result, InterpResult::Continue));
                assert_eq!(cpu.rip, 0x2000);
                assert_eq!(cpu.cs, 0x10);
                assert_eq!(cpu.gpr[4], 0x8006);
                assert!(cpu.flags.if_);
            } else {
                assert!(matches!(result, InterpResult::Exit(_)));
            }
            FENCE_ORDERS.with(|orders| {
                assert_eq!(
                    orders.get(),
                    [
                        None,
                        None,
                        None,
                        if words == 3 {
                            Some(Ordering::SeqCst)
                        } else {
                            None
                        },
                    ]
                )
            });
        }
    }
    check::<false>();
    check::<true>();
}

#[test]
fn fence_kinds_execute_expected_host_ordering() {
    // SDM Vol 2B §4.3 MFENCE/SFENCE; Vol 2A §3.3 LFENCE.
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(
        0x1000,
        &[0x0f, 0xae, 0xf0, 0x0f, 0xae, 0xe8, 0x0f, 0xae, 0xf8, 0xf4],
    )
    .unwrap();
    for routed in [false, true] {
        vm.mem.set_host_fault_recovery(routed);
        FENCE_ORDERS.with(|c| c.set([None; 4]));
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, 0x1000);
        cpu.set_reg(Reg::Rax, 42);
        assert!(matches!(cpu.run(&vm, Some(1)), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rax), 42);
        FENCE_ORDERS.with(|c| {
            assert_eq!(
                c.get(),
                [
                    Some(Ordering::SeqCst),
                    Some(Ordering::Acquire),
                    Some(Ordering::Release),
                    None,
                ]
            )
        });
    }
}
