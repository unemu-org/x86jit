//! xj-zw2.5: the invalidation matrix of the paging TLB's dependents, one
//! test per (event, dependent) of `x86jit_core::vm::invalidation`.
//!
//! Each cell runs a paged Intel486 program twice over its loop on two
//! machines: the subject with every cache on (compiled with
//! `MachineJitMode::Forced` for the compiled view, interpreted otherwise),
//! the reference with every interpreter cache off
//! (`Vm::set_reference_mode_for_test`). The first pass fills the dependent:
//! the paged proof of a block that crosses into page 10000h, the view entry
//! of the data page 60000h. At the pass boundary (a port read) both
//! machines' page tables map those two pages to other frames, which only a
//! translation made after the change reads, and the cell fires its event:
//! from the guest (the instructions after the port read), from the embedder,
//! or, where this witness has no real source for it, at the converted owners
//! (`Vcpu::deliver_event_for_test`). The second pass reads both pages again.
//!
//! The machines must agree on registers, retired count, TLB and memory at
//! both boundaries. Where the event's clocks meet the dependent's `ASSUMES`
//! (`invalidation::clocks`, `Dependent::assumes`), the subject must have
//! refused at least one entry of the dependent during the second pass;
//! elsewhere it must have refused none and used at least one as kept.
use super::machine_j1_lockstep::{asm, machine, same, same_memory, Subject, PAGE_TABLE, ROM};
use super::machine_j34_paged::PAGED;
use iced_x86::code_asm::*;
use x86jit_core::vm::invalidation::{clocks, reached_for_test, Dependent, Event, EVENTS};
use x86jit_core::{
    CpuModel, Exit, MachineJitMode, Prot, RegionKind, StepOptions, StepStop, Vcpu, Vm,
};
use x86jit_cranelift::JitBackend;

/// The data page and the frame its entry names after the pass boundary.
const DATA: u32 = 0x6_0000;
const DATA_MOVED: u64 = 0x6_1000;
/// The callee crosses from page F000h into page 10000h; the second page's
/// entry names `CODE_MOVED` after the boundary, whose bytes differ.
const CALLEE: u64 = 0xfffa;
const CODE_PAGE: u32 = 0x1_0000;
const CODE_MOVED: u64 = 0x1_3000;
/// A one-instruction block (RET) in its own page, whose PTE has A and D set,
/// so a store into it rewalks nothing: the code-store events' target.
const STORE_TARGET: u64 = 0xc000;
const RESULT: u32 = 0x6000;
/// Unmapped at setup, mapped by `Event::Map`; mapped at setup, unmapped by
/// `Event::Unmap`. Above them nothing is mapped.
const SPARE: u64 = 0x11e000;
const GAP: u64 = 0x11f000;
const MARKER: u8 = 0xe0;
const SPANS: [(u64, u64); 2] = [(0, 0x9000), (ROM + 0x1000, SPARE)];

/// Two passes of six iterations of `body`, with the port read and `stub`
/// between them.
fn program(stub: &dyn Fn(&mut CodeAssembler)) -> Vec<u8> {
    asm(|a| {
        let mut again = a.create_label();
        let mut body = a.create_label();
        let mut done = a.create_label();
        a.mov(edi, 2u32).unwrap();
        a.set_label(&mut again).unwrap();
        a.mov(ecx, 6u32).unwrap();
        a.set_label(&mut body).unwrap();
        a.mov(eax, dword_ptr(DATA)).unwrap();
        a.add(dword_ptr(RESULT), eax).unwrap();
        a.call(CALLEE).unwrap();
        a.call(STORE_TARGET).unwrap();
        a.dec(ecx).unwrap();
        a.jne(body).unwrap();
        a.dec(edi).unwrap();
        a.je(done).unwrap();
        a.in_(al, i32::from(MARKER)).unwrap();
        stub(a);
        a.jmp(again).unwrap();
        a.set_label(&mut done).unwrap();
        a.hlt().unwrap();
    })
}

/// The guest instructions of `event`, run right after the pass boundary.
fn stub(event: Event, dependent: Dependent) -> Box<dyn Fn(&mut CodeAssembler)> {
    match event {
        Event::CodeStore => Box::new(|a| {
            a.mov(byte_ptr(STORE_TARGET as u32), 0xc3u32).unwrap();
        }),
        Event::Cr3Load => Box::new(|a| {
            a.mov(eax, cr3).unwrap();
            a.mov(cr3, eax).unwrap();
        }),
        Event::Invlpg { .. } => {
            let page = if dependent == Dependent::ProofPages {
                CODE_PAGE
            } else {
                DATA
            };
            Box::new(move |a| a.invlpg(dword_ptr(page)).unwrap())
        }
        // CR0.CD, a walk input on the Intel486 (Intel486 PRM §4.1.3), set
        // and cleared: the paged proofs' identity names CR0, so the second
        // pass reaches the proofs of the first under the same identity.
        Event::PagingControl => Box::new(|a| {
            for _ in 0..2 {
                a.mov(eax, cr0).unwrap();
                a.xor(eax, 1 << 30).unwrap();
                a.mov(cr0, eax).unwrap();
            }
        }),
        Event::Selection => Box::new(|a| {
            a.mov(ax, ds).unwrap();
            a.mov(ds, ax).unwrap();
        }),
        _ => Box::new(|_| {}),
    }
}

/// The embedder's part of `event` at the pass boundary.
fn fire(event: Event, vm: &mut Vm, cpu: &mut Vcpu) {
    match event {
        Event::HostWrite => vm.write_bytes(STORE_TARGET, &[0xc3]).unwrap(),
        Event::Map => vm.map(GAP, 0x1000, Prot::RW, RegionKind::Ram).unwrap(),
        Event::Unmap => vm.unmap(SPARE, 0x1000).unwrap(),
        // Off for one step, which observes it, and on again: as CR0.CD
        // above, the proofs' identity names the line.
        Event::A20 => {
            cpu.set_a20_enabled(false);
            cpu.run_steps(vm, 1, StepOptions::default()).unwrap();
            cpu.set_a20_enabled(true);
        }
        Event::Restore => cpu.invalidate_paging(),
        // No real source in this witness: the converted owners alone.
        Event::LivePatch
        | Event::Promotion
        | Event::Demotion
        | Event::UnitPublish
        | Event::UnitSuspend
        | Event::UnitRevive
        | Event::UnitRetire
        | Event::ProofEviction => cpu.deliver_event_for_test(event),
        // The guest's (`stub`), or the pass boundary's own run boundary.
        Event::CodeStore
        | Event::Cr3Load
        | Event::Invlpg { .. }
        | Event::PagingControl
        | Event::Selection
        | Event::RunBoundary => {}
    }
}

fn pte(page: u32) -> u64 {
    PAGE_TABLE + 4 * u64::from(page >> 12)
}

/// One machine of the pair: the regions above ROM split so that one page can
/// be mapped and one unmapped, the callee, the code-store target and both
/// frames of each moved page.
fn build(code: &[u8], mode: MachineJitMode) -> (Vm, Vcpu) {
    let (mut vm, mut cpu) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        code,
        Subject::Mode(mode),
        PAGED,
        1,
    );
    // The Intel486 keeps CR0.ET set (Intel486 PRM §4.1.3 p. 4-6), as every
    // MOV to CR0 leaves it: a CR0 round trip then restores the same value.
    cpu.cpu.legacy.cr0 |= 0x10;
    let ram = ROM + 0x1000;
    vm.unmap(ram, (0x120000 - ram) as usize).unwrap();
    vm.map(ram, (SPARE - ram) as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(SPARE, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
    let mut callee = vec![0x43; 8]; // inc ebx
    callee.push(0xc3);
    vm.write_bytes(CALLEE, &callee).unwrap();
    vm.write_bytes(CODE_MOVED, &[0x46, 0x46, 0xc3]).unwrap(); // inc esi
    vm.write_bytes(STORE_TARGET, &[0xc3]).unwrap();
    vm.write_bytes(
        pte(STORE_TARGET as u32),
        &(STORE_TARGET as u32 | 0x67).to_le_bytes(),
    )
    .unwrap();
    vm.write_bytes(u64::from(DATA), &0x1111_1111u32.to_le_bytes())
        .unwrap();
    vm.write_bytes(DATA_MOVED, &0x2222_2222u32.to_le_bytes())
        .unwrap();
    (vm, cpu)
}

/// Run until the pass boundary (true) or the end.
fn run(vm: &Vm, cpu: &mut Vcpu, what: &str) -> bool {
    let run = cpu.run_steps(vm, 100_000, StepOptions::default()).unwrap();
    match run.stop() {
        StepStop::Exit(Exit::PortIo { port, .. }) if u64::from(*port) == u64::from(MARKER) => {
            cpu.complete_port_in(0);
            true
        }
        StepStop::Exit(Exit::Hlt) => false,
        stop => panic!("{what}: {stop:?}"),
    }
}

fn cell(event: Event, dependent: Dependent) {
    let what = format!("{event:?} x {dependent:?}");
    let code = program(&*stub(event, dependent));
    let mode = if dependent == Dependent::CompiledView {
        MachineJitMode::Forced
    } else {
        MachineJitMode::Off
    };
    let (mut avm, mut a) = build(&code, mode);
    let (mut bvm, mut b) = build(&code, MachineJitMode::Off);
    bvm.set_reference_mode_for_test(true);
    b.set_complete_paged_identity_for_test(true);
    // The operand view records the mapping it was filled under at its second
    // run (`OperandView::begin_memory`): a first pass of two runs leaves it
    // steady.
    for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
        cpu.run_steps(vm, 8, StepOptions::default()).unwrap();
    }
    assert!(run(&avm, &mut a, &what));
    assert!(run(&bvm, &mut b, &what));
    same(&a, &b, &what);
    same_memory(&avm, &bvm, &SPANS, &what);
    for vm in [&avm, &bvm] {
        vm.write_bytes(pte(DATA), &(DATA_MOVED as u32 | 7).to_le_bytes())
            .unwrap();
        vm.write_bytes(pte(CODE_PAGE), &(CODE_MOVED as u32 | 7).to_le_bytes())
            .unwrap();
    }
    let before = reached_for_test(dependent);
    let entries = a.machine_jit_counters_for_test().paged_entries;
    fire(event, &mut avm, &mut a);
    assert!(!run(&avm, &mut a, &what));
    let after = reached_for_test(dependent);
    if dependent == Dependent::CompiledView {
        let entries = a.machine_jit_counters_for_test().paged_entries - entries;
        assert!(entries > 0, "{what}: no compiled paged entry");
    }
    fire(event, &mut bvm, &mut b);
    assert!(!run(&bvm, &mut b, &what));
    same(&a, &b, &what);
    same_memory(&avm, &bvm, &SPANS, &what);
    let (refused, kept) = (after.refused - before.refused, after.kept - before.kept);
    if clocks(event).intersects(dependent.assumes()) {
        assert!(refused > 0, "{what}: no stale entry refused");
    } else {
        assert_eq!(refused, 0, "{what}: an entry refused");
        assert!(kept > 0, "{what}: no entry used");
    }
}

/// Calls `$cells!($dependent; name event, ...)` with one row per event, in
/// `EVENTS` order.
macro_rules! for_each_event {
    ($cells:ident!($($prefix:tt)*)) => {
        $cells!($($prefix)*;
            code_store Event::CodeStore,
            host_write Event::HostWrite,
            live_patch Event::LivePatch,
            promotion Event::Promotion,
            demotion Event::Demotion,
            map Event::Map,
            unmap Event::Unmap,
            cr3_load Event::Cr3Load,
            invlpg Event::Invlpg { linear: 0 },
            paging_control Event::PagingControl,
            selection Event::Selection,
            a20 Event::A20,
            unit_publish Event::UnitPublish,
            unit_suspend Event::UnitSuspend,
            unit_revive Event::UnitRevive,
            unit_retire Event::UnitRetire,
            proof_eviction Event::ProofEviction,
            run_boundary Event::RunBoundary,
            restore Event::Restore,
        );
    };
}

macro_rules! cells {
    ($dependent:expr; $($name:ident $event:expr,)*) => {
        $(
            #[test]
            fn $name() {
                super::cell($event, $dependent);
            }
        )*
    };
}

macro_rules! rows {
    (; $($name:ident $event:expr,)*) => {
        #[test]
        fn the_rows_are_every_event() {
            assert_eq!([$($event),*], EVENTS);
        }
    };
}

for_each_event!(rows!());

mod proof_pages {
    use x86jit_core::vm::invalidation::{Dependent, Event};
    for_each_event!(cells!(Dependent::ProofPages));
}

mod compiled_view {
    use x86jit_core::vm::invalidation::{Dependent, Event};
    for_each_event!(cells!(Dependent::CompiledView));
}

mod operand_view {
    use x86jit_core::vm::invalidation::{Dependent, Event};
    for_each_event!(cells!(Dependent::OperandView));
}

#[test]
fn every_dependent_has_a_column() {
    assert_eq!(
        Dependent::ALL,
        [
            Dependent::ProofPages,
            Dependent::CompiledView,
            Dependent::OperandView
        ]
    );
}
