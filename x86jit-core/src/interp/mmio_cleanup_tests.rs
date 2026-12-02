use super::*;

#[test]
fn no_mmio_block_does_not_clear_retry_fields() {
    let mut vm = crate::Vm::new(crate::VmConfig::flat(0x10000));
    vm.map(0x1000, 0x1000, crate::Prot::RWX, crate::RegionKind::Ram)
        .unwrap();
    // The instruction count varies while the retry-cleanup cost stays zero.
    for instructions in [1, 32] {
        let mut code = vec![0x90; instructions];
        code.push(0xf4);
        vm.write_bytes(0x1000, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, 0x1000);
        crate::state::MMIO_CLEAR_CALLS.with(|calls| calls.set(0));
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        crate::state::MMIO_CLEAR_CALLS.with(|calls| {
            assert_eq!(
                calls.get(),
                0,
                "inactive retry fields were cleared for {instructions} instructions"
            );
        });
    }
}
