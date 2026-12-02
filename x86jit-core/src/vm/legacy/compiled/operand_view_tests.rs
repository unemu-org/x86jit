use super::*;

#[test]
fn preallocated_compiling_state_shares_the_operand_view() {
    let mut vm = Vm::new(crate::VmConfig::flat(0x10000));
    vm.map(0, 0x10000, crate::Prot::RWX, crate::RegionKind::Ram)
        .unwrap();
    vm.write_bytes(0x5000, &[17]).unwrap();
    let mut state = State {
        compiling: Some(Box::default()),
        ..State::default()
    };
    for _ in 0..2 {
        state.begin_run(vm.cache.code_lifetime(), vm.mem.mapping_identity());
        assert_eq!(state.view.read_bus::<false>(&vm.mem, 0x5000, 1), Some(17));
        let cell = &state.compiling.as_deref().unwrap().tlb;
        // SAFETY: this test is the sole accessor of the retained cell.
        assert_eq!(unsafe { &*cell.get() }.entries[5].bus_read_tag, 6);
    }
}
