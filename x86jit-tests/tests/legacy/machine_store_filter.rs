//! xj-to9.116: a store into a code page that changes no code byte queues no
//! notice (`CodeCover`). Every writer and reader runs in lockstep on three
//! machines: the subject with the filter, the same subject with the filter
//! off (a notice for every store into a code page), and the interpreter with
//! the filter off. Results, registers, RAM and TLB must agree at each call.
use super::machine_j1_lockstep::{
    answer, asm, machine, programs, same, same_memory, Setup, Subject, CODE_ALIAS, MODELS, SPANS,
};
use super::machine_j34_paged::{PAGED, PAGED_USER};
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, Exit, MachineJitMode, Prot, RegionKind, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const SUBJECTS: [Subject; 4] = [
    Subject::Mode(MachineJitMode::Off),
    Subject::Mode(MachineJitMode::Forced),
    Subject::Mode(MachineJitMode::Delayed(2)),
    Subject::Background(1),
];

struct Trio {
    machines: Vec<(Vm, Vec<Vcpu>)>,
}

/// What happens before call `n` on every machine.
type Event<'a> = &'a dyn Fn(usize, &Vm);

impl Trio {
    fn new(model: CpuModel, code: &[u8], subject: Subject, setup: Setup, cpus: usize) -> Self {
        let off = Subject::Mode(MachineJitMode::Off);
        let machines = [(subject, false), (subject, true), (off, true)]
            .into_iter()
            .map(|(subject, filter_off)| {
                let (vm, cpu) = machine(JitBackend::new(), model, code, subject, setup, 7);
                vm.memory().set_code_filter_off_for_test(filter_off);
                for page in 0..128 {
                    unsafe {
                        // SAFETY: the witness controls publications and invalidation before executing cached code.
                        vm.test_support_cache()
                    }
                    .remember_machine_rewrite_for_test(page * 4096);
                }
                let mut all = vec![cpu];
                for _ in 1..cpus {
                    let mut next = vm.new_vcpu();
                    next.cpu = all[0].cpu.clone();
                    all.push(next);
                }
                (vm, all)
            })
            .collect();
        Trio { machines }
    }

    fn event(&self, apply: impl Fn(&Vm)) {
        for (vm, _) in &self.machines {
            apply(vm);
        }
    }

    /// One call of vCPU `index` on every machine; false when it ended.
    fn step(&mut self, index: usize, budget: u64, at: &str) -> bool {
        let mut go = true;
        let mut first: Option<String> = None;
        for (vm, cpus) in &mut self.machines {
            let run = cpus[index]
                .run_steps(vm, budget, StepOptions::default())
                .unwrap();
            let text = format!("{run:?}");
            assert_eq!(*first.get_or_insert(text.clone()), text, "{at}");
            go = answer(&mut cpus[index], run.stop());
        }
        let (vm, cpus) = &self.machines[0];
        for (other, others) in &self.machines[1..] {
            same(&cpus[index], &others[index], at);
            same_memory(vm, other, &[(0, 0x9000), (0x10000, 0x14000)], at);
        }
        go
    }

    fn run(&mut self, event: Event, what: &str) {
        assert!(self.run_calls(event, what, 20_000), "{what}: did not end");
    }

    /// At most `calls` calls; whether the program ended.
    fn run_calls(&mut self, event: Event, what: &str, calls: usize) -> bool {
        for call in 0..calls {
            self.event(|vm| event(call, vm));
            let budget = [1, 3, 64, 2, 1000][call % 5];
            if !self.step(0, budget, &format!("{what} call {call}")) {
                for (vm, _) in &self.machines[1..] {
                    same_memory(&self.machines[0].0, vm, &SPANS, what);
                }
                return true;
            }
        }
        false
    }

    /// Stores that queued no notice, filter on and off.
    fn filtered(&self) -> (u64, u64) {
        (
            self.machines[0].0.memory().filtered_code_stores_for_test(),
            self.machines[1].0.memory().filtered_code_stores_for_test(),
        )
    }
}

fn setups() -> [(&'static str, Setup); 3] {
    [
        ("flat", Setup::default()),
        ("paged", PAGED),
        ("paged-cpl3", PAGED_USER),
    ]
}

/// Every model, setup and subject.
fn all(what: &str, code: &[u8], event: Event) {
    for model in MODELS {
        for (name, setup) in setups() {
            for subject in SUBJECTS {
                let what = format!("{what} {model:?} {name} {subject:?}");
                let mut trio = Trio::new(model, code, subject, setup, 1);
                trio.run(event, &what);
                let (on, off) = trio.filtered();
                assert!(on > 0, "{what}: the filter skipped nothing");
                assert_eq!(off, 0, "{what}");
            }
        }
    }
}

fn nothing(_: usize, _: &Vm) {}

/// `MOV EAX, imm32; RET` (SDM Vol 2B §4.3 MOV B8+rd id) at `at`.
fn routine(imm: u32) -> Vec<u8> {
    let mut bytes = vec![0xb8];
    bytes.extend(imm.to_le_bytes());
    bytes.push(0xc3);
    bytes
}

/// The program at 1000h with `routine(imm)` at `at`.
fn with_routine(at: u32, main: impl Fn(&mut CodeAssembler)) -> Vec<u8> {
    let mut code = asm(main);
    assert!(0x1000 + code.len() < at as usize);
    code.resize(at as usize - 0x1000, 0x90);
    code.extend(routine(0x1020_3040));
    code.resize(code.len() + 16, 0);
    code
}

#[test]
fn the_j1_programs_with_the_filter_on_and_off() {
    {
        let model = CpuModel::I80486Dx;
        for (name, code, extra) in programs(model) {
            for (class, setup) in setups() {
                for subject in SUBJECTS {
                    let what = format!("{name} {model:?} {class} {subject:?}");
                    let setup = Setup {
                        a20_off: extra.a20_off,
                        ..setup
                    };
                    // Some loop on a seeded count: a bounded prefix.
                    Trio::new(model, &code, subject, setup, 1).run_calls(&nothing, &what, 30);
                }
            }
        }
    }
}

/// A table beside the code, rewritten by word stores: none needs a notice.
#[test]
fn a_table_on_the_code_page_is_rewritten() {
    let code = asm(|a| {
        let (mut top, mut next) = (a.create_label(), a.create_label());
        a.mov(edi, 12u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(esi, 0x1800u32).unwrap();
        a.mov(ecx, 64u32).unwrap();
        a.set_label(&mut next).unwrap();
        a.add(eax, 0x1235).unwrap();
        a.mov(word_ptr(esi), ax).unwrap();
        a.add(esi, 2).unwrap();
        a.dec(ecx).unwrap();
        a.jne(next).unwrap();
        a.add(ebx, dword_ptr(0x1810)).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    all("table", &code, &nothing);
    // Not one notice: the skipped stores are all of them.
    for subject in SUBJECTS {
        let mut trio = Trio::new(CpuModel::I80486Dx, &code, subject, PAGED_USER, 1);
        trio.event(|vm| {
            unsafe {
                // SAFETY: this bookkeeping witness invalidates affected code before resuming execution.
                vm.memory().test_support_take_dirty_code()
            };
        });
        trio.run(&nothing, "table count");
        assert!(trio.filtered().0 >= 64 * 11, "{:?}", trio.filtered());
    }
}

/// Stores one byte before a routine, over its opcode and first immediate
/// byte, inside the immediate, over its last byte and the RET, and one byte
/// after, at every width, with the immediate across a granule and a page.
#[test]
fn stores_at_every_edge_of_a_code_byte_range() {
    for at in [0x183du32, 0x17fc, 0x1ffd, 0x2001] {
        let code = with_routine(at, |a| {
            let mut top = a.create_label();
            a.mov(edi, 9u32).unwrap();
            a.set_label(&mut top).unwrap();
            for (address, value, width) in [
                (at - 1, 1, 1),
                (at - 2, 0x101, 2),
                (at, 0x100, 2),
                (at + 1, 1, 1),
                (at + 2, 1, 4),
                (at + 4, 1, 1),
                (at - 4, 0x0101_0101, 4),
                (at + 1, 0x0001_0001, 4),
                (at + 6, 1, 1),
                (at + 6, 0x0101, 2),
                (at + 7, 0x0101_0101, 4),
                (at + 3, 1, 2),
            ] {
                match width {
                    1 => a.add(byte_ptr(address), value).unwrap(),
                    2 => a.add(word_ptr(address), value).unwrap(),
                    _ => a.add(dword_ptr(address), value).unwrap(),
                }
                a.call(u64::from(at)).unwrap();
                a.add(ebx, eax).unwrap();
                a.rol(ebx, 1).unwrap();
            }
            a.dec(edi).unwrap();
            a.jne(top).unwrap();
            a.hlt().unwrap();
        });
        all(&format!("edges {at:#x}"), &code, &nothing);
    }
}

/// REP strings, forward and backward, beside code and over it, and PUSHes
/// beside and into it.
#[test]
fn strings_and_pushes_beside_and_into_code() {
    for at in [0x1800u32, 0x183d, 0x1ffd] {
        let code = with_routine(at, |a| {
            let mut top = a.create_label();
            a.mov(ebp, 6u32).unwrap();
            a.set_label(&mut top).unwrap();
            // A run beside the routine, up to its first byte.
            a.mov(edi, at - 64).unwrap();
            a.mov(ecx, 64u32).unwrap();
            a.rep().stosb().unwrap();
            a.call(u64::from(at)).unwrap();
            a.add(ebx, eax).unwrap();
            // The routine copied out, changed, and copied back.
            a.mov(esi, at).unwrap();
            a.mov(edi, 0x6000u32).unwrap();
            a.mov(ecx, 6u32).unwrap();
            a.rep().movsb().unwrap();
            a.add(dword_ptr(0x6001), 0x11).unwrap();
            a.std().unwrap();
            a.mov(esi, 0x6005u32).unwrap();
            a.mov(edi, at + 5).unwrap();
            a.mov(ecx, 6u32).unwrap();
            a.rep().movsb().unwrap();
            a.cld().unwrap();
            a.call(u64::from(at)).unwrap();
            a.add(ebx, eax).unwrap();
            // The immediate by STOSD, from the byte after the opcode.
            a.lea(eax, dword_ptr(ebx + 5)).unwrap();
            a.mov(edi, at + 1).unwrap();
            a.mov(ecx, 1u32).unwrap();
            a.rep().stosd().unwrap();
            a.call(u64::from(at)).unwrap();
            a.add(ebx, eax).unwrap();
            // Pushes: above the routine, then its immediate.
            a.mov(edx, esp).unwrap();
            a.mov(esp, at + 16).unwrap();
            a.push(ebx).unwrap();
            a.push(ebx).unwrap();
            a.mov(esp, at + 5).unwrap();
            a.push(ebx).unwrap();
            a.mov(esp, edx).unwrap();
            a.call(u64::from(at)).unwrap();
            a.add(ebx, eax).unwrap();
            a.dec(ebp).unwrap();
            a.jne(top).unwrap();
            a.hlt().unwrap();
        });
        all(&format!("strings {at:#x}"), &code, &nothing);
    }
}

/// Stores through a second linear mapping of the code page, and, with A20
/// off, from above 1 MiB: the filter names bus bytes.
#[test]
fn stores_through_aliases_of_the_code_page() {
    let at = 0x1800u32;
    let body = |base: u32| {
        with_routine(at, move |a| {
            let mut top = a.create_label();
            a.mov(edi, 24u32).unwrap();
            a.set_label(&mut top).unwrap();
            a.add(dword_ptr(base + (at & 0xfff) + 1), 0x31).unwrap();
            a.call(u64::from(at)).unwrap();
            a.add(ebx, eax).unwrap();
            a.add(dword_ptr(base + (at & 0xfff) + 8), 0x31).unwrap();
            a.add(dword_ptr(at + 12), 0x31).unwrap();
            a.dec(edi).unwrap();
            a.jne(top).unwrap();
            a.hlt().unwrap();
        })
    };
    for model in MODELS {
        for subject in SUBJECTS {
            for (setup, base) in [
                (PAGED, CODE_ALIAS as u32),
                (PAGED_USER, CODE_ALIAS as u32),
                (
                    Setup {
                        a20_off: true,
                        ..Setup::default()
                    },
                    0x10_1000,
                ),
            ] {
                let what = format!("alias {model:?} {subject:?} {base:#x}");
                let mut trio = Trio::new(model, &body(base), subject, setup, 1);
                trio.run(&nothing, &what);
                assert!(trio.filtered().0 > 0, "{what}");
            }
        }
    }
}

/// The embedder, and a device that answers an MMIO exit, write beside the
/// routine and into its immediate between calls.
#[test]
fn embedder_and_device_writes_beside_and_into_code() {
    let at = 0x1800u32;
    let code = with_routine(at, |a| {
        let mut top = a.create_label();
        a.mov(edi, 200u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(u64::from(at)).unwrap();
        a.add(ebx, eax).unwrap();
        a.mov(dword_ptr(0x9000), ebx).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    all("host writes", &code, &|call, vm| {
        let call = call as u32;
        vm.write_bytes(u64::from(at + 6), &call.to_le_bytes())
            .unwrap();
        vm.write_bytes(u64::from(at - 4), &call.to_le_bytes())
            .unwrap();
        if call % 7 == 3 {
            vm.write_bytes(u64::from(at + 1), &call.to_le_bytes())
                .unwrap();
        }
        if call % 11 == 5 {
            // DMA that wrote the host bytes itself and reports them.
            let imm = (call * 3).to_le_bytes();
            // SAFETY: the page is mapped RAM and no vCPU runs.
            unsafe {
                let host = vm.memory().host_base() as *mut u8;
                std::ptr::copy_nonoverlapping(imm.as_ptr(), host.add(at as usize + 1), 4);
            }
            vm.memory().note_write(u64::from(at + 1), 4);
        }
    });
}

/// A second vCPU rewrites the table beside, and the immediate inside, the
/// code the first one runs.
#[test]
fn a_second_vcpu_stores_beside_and_into_the_firsts_code() {
    let at = 0x1800u32;
    let mut code = with_routine(at, |a| {
        let mut top = a.create_label();
        a.mov(edi, 400u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(u64::from(at)).unwrap();
        a.add(ebx, eax).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    // The writer, on its own page.
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(edi, 4000u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.add(dword_ptr(at + 6), 3).unwrap();
    a.add(dword_ptr(at - 4), 5).unwrap();
    a.add(dword_ptr(at + 1), 0x11).unwrap();
    a.add(word_ptr(at + 0x40), 7).unwrap();
    a.dec(edi).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    code.resize(0x4000, 0x90);
    code.extend(a.assemble(0x5000).unwrap());
    for model in MODELS {
        for subject in SUBJECTS {
            let what = format!("two vcpus {model:?} {subject:?}");
            let mut trio = Trio::new(model, &code, subject, Setup::default(), 2);
            for (_, cpus) in &mut trio.machines {
                cpus[1].cpu.rip = 0x5000;
                cpus[1].cpu.gpr[4] = 0x7000;
            }
            let mut call = 0;
            while trio.step(0, [5, 1, 40][call % 3], &what) {
                trio.step(1, [3, 8, 1, 2][call % 4], &what);
                call += 1;
            }
            assert!(trio.filtered().0 > 0, "{what}");
        }
    }
}

/// The routine dropped, its page clean again, and code later run where the
/// table was: the old bytes stop counting and the new ones count.
#[test]
fn coverage_follows_code_that_moves_on_its_page() {
    let code = asm(|a| {
        let mut top = a.create_label();
        a.mov(edi, 20u32).unwrap();
        a.set_label(&mut top).unwrap();
        for at in [0x7800u32, 0x7a00] {
            // Emit MOV EAX, imm32; RET at `at`, run it, patch it, run it.
            a.mov(byte_ptr(at), 0xb8).unwrap();
            a.mov(dword_ptr(at + 1), ebx).unwrap();
            a.mov(byte_ptr(at + 5), 0xc3).unwrap();
            a.call(u64::from(at)).unwrap();
            a.add(ebx, eax).unwrap();
            a.add(dword_ptr(at + 1), 0x10).unwrap();
            a.call(u64::from(at)).unwrap();
            a.add(ebx, eax).unwrap();
            a.add(dword_ptr(at + 0x20), 0x10).unwrap();
            // The routine becomes data: the page loses its only code.
            a.mov(dword_ptr(at), ebx).unwrap();
            a.add(dword_ptr(at), 0x10).unwrap();
        }
        a.inc(ebx).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    for model in MODELS {
        for (name, setup) in setups() {
            for subject in SUBJECTS {
                let what = format!("moves {model:?} {name} {subject:?}");
                Trio::new(model, &code, subject, setup, 1).run(&nothing, &what);
            }
        }
    }
}

/// A write into the bytes a paged lift fetched, before their registration,
/// repeats the lift.
#[test]
fn a_write_into_a_paged_lift_in_flight_repeats_it() {
    for offset in [1u64, 5, 0x40] {
        let code = [0xb8u8, 1, 0, 0, 0, 0x05, 2, 0, 0, 0, 0xf4];
        let (vm, mut cpu) = machine(
            JitBackend::new(),
            CpuModel::I80486Dx,
            &code,
            Subject::Mode(MachineJitMode::Off),
            PAGED,
            7,
        );
        // Code elsewhere on the page keeps its tag set throughout.
        vm.write_bytes(0x1800, &[0x90, 0xf4]).unwrap();
        cpu.cpu.rip = 0x1800;
        cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert!(vm.memory().is_code_page(1));
        cpu.cpu.rip = 0x1000;
        cpu.paging_publication_hook_for_test(match offset {
            1 => |vm: &Vm| vm.write_bytes(0x1001, &[0x40]).unwrap(),
            5 => |vm: &Vm| vm.write_bytes(0x1005, &[0x2d]).unwrap(),
            _ => |vm: &Vm| vm.write_bytes(0x1040, &[0x40]).unwrap(),
        });
        cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
        let expected = match offset {
            1 => 0x42,
            5 => 0xffff_ffff,
            _ => 3,
        };
        assert_eq!(cpu.cpu.gpr[0], expected, "offset {offset:#x}");
    }
}

/// A request's sources stay covered after the vCPU whose proof made it is
/// gone, and a unit's after it: the next vCPU sees the patched byte whether
/// the compile finished before the patch, after it, or was cancelled.
#[test]
fn a_patch_reaches_a_request_or_unit_whose_vcpu_is_gone() {
    for round in 0..200u32 {
        let code = asm(|a| {
            let mut top = a.create_label();
            a.set_label(&mut top).unwrap();
            a.mov(eax, 0x1111u32).unwrap();
            a.dec(edi).unwrap();
            a.jne(top).unwrap();
            a.hlt().unwrap();
        });
        let (vm, mut cpu) = machine(
            JitBackend::new(),
            CpuModel::I80486Dx,
            &code,
            Subject::Background(1),
            PAGED,
            7,
        );
        cpu.cpu.gpr[7] = 1000;
        let state = cpu.cpu.clone();
        let steps = 6 + u64::from(round % 20);
        cpu.run_steps(&vm, steps, StepOptions::default()).unwrap();
        drop(cpu);
        if round % 3 != 0 {
            for _ in 0..round * 400 {
                std::hint::spin_loop();
            }
        }
        // Beside, then inside, the instruction.
        vm.write_bytes(0x1200, &[1]).unwrap();
        vm.write_bytes(0x1001, &(0x2222 + round).to_le_bytes())
            .unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu = state;
        loop {
            let run = cpu.run_steps(&vm, 50, StepOptions::default()).unwrap();
            assert_eq!(cpu.cpu.gpr[0], u64::from(0x2222 + round), "round {round}");
            if matches!(run.stop(), StepStop::Exit(Exit::Hlt)) {
                break;
            }
        }
    }
}

/// Two threads: one runs, lifts, compiles and drops the routine while the
/// other rewrites its immediate and the bytes around it. Once the writer is
/// done, the running vCPU must use the last value.
#[test]
fn units_are_lifted_and_retired_while_stores_race() {
    let at = 0x1800u32;
    let code = with_routine(at, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(u64::from(at)).unwrap();
        a.mov(dword_ptr(0x6000), eax).unwrap();
        a.add(dword_ptr(at + 0x20), eax).unwrap();
        a.jmp(top).unwrap();
    });
    for (name, setup) in setups() {
        for subject in SUBJECTS {
            let (vm, mut cpu) = machine(
                JitBackend::new(),
                CpuModel::I80486Dx,
                &code,
                subject,
                setup,
                7,
            );
            let imm = u64::from(at + 1);
            let what = format!("{name} {subject:?}");
            let mut last = 0u32;
            vm.write_bytes(imm, &1u32.to_le_bytes()).unwrap();
            for round in 1..=60u32 {
                let done = std::sync::atomic::AtomicBool::new(false);
                let first = round * 1000;
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        for i in 0..200u32 {
                            vm.write_bytes(imm, &[(first + i) as u8]).unwrap();
                            vm.write_bytes(imm + 8, &[i as u8]).unwrap();
                            vm.write_bytes(imm - 2, &[i as u8]).unwrap();
                        }
                        vm.write_bytes(imm - 1, &[0xb8]).unwrap();
                        done.store(true, std::sync::atomic::Ordering::Release);
                    });
                    while !done.load(std::sync::atomic::Ordering::Acquire) {
                        cpu.run_steps(&vm, 37, StepOptions::default()).unwrap();
                    }
                });
                // Quiescent: the next calls return the last value written.
                let value = u32::from((first + 199) as u8);
                cpu.run_steps(&vm, 40, StepOptions::default()).unwrap();
                let mut seen = [0; 4];
                vm.read_bytes(0x6000, &mut seen).unwrap();
                let seen = u32::from_le_bytes(seen);
                assert_eq!(seen, value, "{what} round {round} after {last:#x}");
                last = seen;
                if round.is_multiple_of(5) {
                    // Drop every proof and registration with the vCPU.
                    let state = cpu.cpu.clone();
                    drop(cpu);
                    cpu = vm.new_vcpu();
                    cpu.cpu = state;
                }
            }
        }
    }
}

/// A REP string that stopped at a device: the host rewrites its bytes, and
/// the run that completes the interrupted iteration fetches the next one
/// (decision-16; SDM Vol 3A §14.6), whatever page the string writes.
#[test]
fn a_device_retry_of_a_paged_string_owns_one_iteration() {
    for model in MODELS {
        for (name, setup) in setups() {
            if setup.user {
                continue;
            }
            for subject in SUBJECTS {
                for (destination, off) in [
                    (0x10e0u64, false),
                    (0x10e0, true),
                    (0x6000, false),
                    (0x6000, true),
                ] {
                    for budget in [1, 2, 1000] {
                        let what =
                            format!("{model:?} {name} {subject:?} {destination:#x} {off} {budget}");
                        // REP MOVSB; HLT (SDM Vol 2B MOVS, REP).
                        let (vm, mut cpu) = machine(
                            JitBackend::new(),
                            model,
                            &[0xf3, 0xa4, 0xf4],
                            subject,
                            setup,
                            7,
                        );
                        vm.memory().set_code_filter_off_for_test(off);
                        cpu.cpu.flags.df = false;
                        cpu.cpu.gpr[1] = 6;
                        cpu.cpu.gpr[3] = 0;
                        cpu.cpu.gpr[6] = 0x9000;
                        cpu.cpu.gpr[7] = destination;
                        let mut reads = 0;
                        loop {
                            let run = cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
                            match run.stop() {
                                StepStop::Exit(Exit::MmioRead { .. }) => {
                                    reads += 1;
                                    if reads == 2 {
                                        // INC EBX; MOVSB; HLT.
                                        vm.write_bytes(0x1000, &[0x43]).unwrap();
                                    }
                                    cpu.complete_mmio_read(0x5a);
                                }
                                StepStop::Exit(Exit::BudgetExhausted) => {}
                                StepStop::Exit(Exit::Hlt) => break,
                                stop => panic!("{what}: {stop:?}"),
                            }
                        }
                        assert_eq!((cpu.cpu.gpr[1], cpu.cpu.gpr[3], reads), (4, 1, 3), "{what}");
                    }
                }
            }
        }
    }
}

/// The real-mode form of the test above, on the unpaged block walks: the
/// string's bytes are rewritten while its iteration waits for a device, and
/// the run that completes that iteration fetches the next one, whether the
/// string writes beside the code or on a data page. A suspended REP resumes
/// at the string instruction (SDM Vol 2B REP p. 4-564); which bytes another
/// writer's unsynchronized rewrite executes is model-specific (SDM Vol 3A
/// §11.1.3 pp. 11-5–11-6), and decision-16 fixes it to the fetched ones.
/// The twenty-bit models start a new operation instead (`rep_restart20`).
#[test]
fn a_device_retry_of_a_real_mode_string_owns_one_iteration() {
    for model in [CpuModel::I80286, CpuModel::I80386, CpuModel::I80486Dx] {
        for subject in SUBJECTS {
            for (destination, off) in [
                (0x10e0u64, false),
                (0x10e0, true),
                (0x6000, false),
                (0x6000, true),
            ] {
                for budget in [1, 2, 1000] {
                    let what = format!("{model:?} {subject:?} {destination:#x} {off} {budget}");
                    let backend = Box::new(JitBackend::new());
                    let mut vm = Vm::with_backend(VmConfig::flat(0x20000), backend);
                    vm.map(0, 0x9000, Prot::RWX, RegionKind::Ram).unwrap();
                    vm.map(0x9000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
                    vm.set_cpu_model(model);
                    match subject {
                        Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
                        Subject::Background(t1) => {
                            vm.set_machine_jit_for_test(MachineJitMode::Off);
                            vm.set_tier_up_after(Some(t1));
                            vm.set_tier_up_background(true);
                        }
                    }
                    vm.memory().set_code_filter_off_for_test(off);
                    // REP MOVSB; HLT.
                    vm.write_bytes(0x1000, &[0xf3, 0xa4, 0xf4]).unwrap();
                    let mut cpu = vm.new_vcpu();
                    cpu.cpu = x86jit_core::CpuState::legacy_real_entry([0; 6]);
                    cpu.cpu.rip = 0x1000;
                    cpu.cpu.flags.df = false;
                    cpu.cpu.gpr[1] = 6;
                    cpu.cpu.gpr[3] = 0;
                    cpu.cpu.gpr[4] = 0x8000;
                    cpu.cpu.gpr[6] = 0x9000;
                    cpu.cpu.gpr[7] = destination;
                    let mut reads = 0;
                    loop {
                        let run = cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
                        match run.stop() {
                            StepStop::Exit(Exit::MmioRead { .. }) => {
                                reads += 1;
                                if reads == 2 {
                                    // INC BX; MOVSB; HLT.
                                    vm.write_bytes(0x1000, &[0x43]).unwrap();
                                }
                                cpu.complete_mmio_read(0x5a);
                            }
                            StepStop::Exit(Exit::BudgetExhausted) => {}
                            StepStop::Exit(Exit::Hlt) => break,
                            stop => panic!("{what}: {stop:?}"),
                        }
                    }
                    let (count, inc) = (cpu.cpu.gpr[1] & 0xffff, cpu.cpu.gpr[3] & 0xffff);
                    assert_eq!((count, inc, reads), (4, 1, 3), "{what}");
                }
            }
        }
    }
}

/// The TLB lane's probes decide before its first store: lifts of another
/// vCPU open and close their window on the stack's page between a lane's
/// stores (PUSHA, SDM Vol 2B §4.3), and no store may be refused for it.
#[test]
fn lane_stores_beside_code_race_another_vcpus_lifts() {
    for setup in [PAGED, PAGED_USER] {
        for subject in [
            Subject::Mode(MachineJitMode::Off),
            Subject::Mode(MachineJitMode::Forced),
        ] {
            let mut a = CodeAssembler::new(32).unwrap();
            let mut top = a.create_label();
            a.set_label(&mut top).unwrap();
            for _ in 0..4 {
                a.pushad().unwrap();
                a.popad().unwrap();
            }
            a.inc(eax).unwrap();
            a.jmp(top).unwrap();
            let mut code = a.assemble(0x1000).unwrap();
            code.resize(0x800, 0x90);
            code.extend(routine(0x1111));
            let (vm, mut cpu) = machine(
                JitBackend::new(),
                CpuModel::I80486Dx,
                &code,
                subject,
                setup,
                7,
            );
            let mut other = vm.new_vcpu();
            other.cpu = cpu.cpu.clone();
            other.cpu.gpr[4] = 0x7000;
            const PASSES: u64 = 400;
            // The frame lies beside the routine, on its page.
            cpu.cpu.gpr[4] = 0x1f00;
            cpu.cpu.gpr[0] = 0;
            let expected: Vec<u64> = cpu.cpu.gpr[1..8].to_vec();
            let done = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|scope| {
                let lifter = scope.spawn(|| {
                    let mut value = 0u32;
                    while !done.load(std::sync::atomic::Ordering::Relaxed) {
                        value = (value + 1) & 0xff;
                        vm.write_bytes(0x1801, &[value as u8]).unwrap();
                        other.cpu.rip = 0x1800;
                        other.run_steps(&vm, 1, StepOptions::default()).unwrap();
                        assert_eq!(other.cpu.gpr[0] as u32 & 0xff, value);
                    }
                });
                // Nine instructions a pass.
                for pass in 0..PASSES {
                    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        cpu.run_steps(&vm, 9 * 20 + 1, StepOptions::default())
                            .map(|_| ())
                    }));
                    if run.is_err() || lifter.is_finished() || pass == PASSES - 1 {
                        done.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    run.expect("a lane refused a store").unwrap();
                    if lifter.is_finished() {
                        break;
                    }
                }
                done.store(true, std::sync::atomic::Ordering::Relaxed);
                lifter.join().unwrap();
            });
            // POPA restores all but ESP, which it leaves where PUSHA began;
            // the runs stop at instruction boundaries inside a pair.
            while cpu.cpu.rip != 0x1000 {
                cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            }
            assert_eq!(cpu.cpu.gpr[1..8].to_vec(), expected);
        }
    }
}

/// Real mode, where code and data share pages: the shared blocks of every
/// model family, with a store beside and into them.
#[test]
fn real_mode_shared_blocks_with_the_filter_on_and_off() {
    for model in [
        CpuModel::I8086,
        CpuModel::I80286,
        CpuModel::I80386,
        CpuModel::I80486Dx,
    ] {
        let mut a = CodeAssembler::new(16).unwrap();
        let mut top = a.create_label();
        a.mov(di, 60u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(word_ptr(0x180u32), 3).unwrap();
        a.add(word_ptr(0x106u32 + 0x21), 0).unwrap();
        a.add(word_ptr(0x141u32), 0x11).unwrap();
        a.call(0x140).unwrap();
        a.add(bx, ax).unwrap();
        a.dec(di).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
        let mut code = a.assemble(0x100).unwrap();
        assert!(code.len() < 0x40);
        code.resize(0x40, 0);
        code.extend([0xb8, 0x34, 0x12, 0xc3]); // MOV AX, 1234h; RET.
        let mut runs = Vec::new();
        for off in [false, true] {
            let mut vm = Vm::new(VmConfig::flat(0x40000));
            vm.set_cpu_model(model);
            vm.map(0, 0x40000, Prot::RWX, RegionKind::Ram).unwrap();
            vm.memory().set_code_filter_off_for_test(off);
            vm.write_bytes(0x10100, &code).unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu = x86jit_core::CpuState::legacy_real_entry([0x1000; 6]);
            cpu.cpu.rip = 0x100;
            cpu.cpu.gpr[4] = 0x8000;
            let mut trace = Vec::new();
            for call in 0..4000usize {
                let run = cpu
                    .run_steps(&vm, [1, 7, 100][call % 3], StepOptions::default())
                    .unwrap();
                trace.push(format!("{run:?} {:?}", cpu.cpu.gpr));
                if matches!(run.stop(), StepStop::Exit(Exit::Hlt)) {
                    break;
                }
            }
            // ADD 11h per iteration before the call.
            let expected = (1..=60u64).fold(0, |s, i| (s + 0x1234 + 0x11 * i) & 0xffff);
            assert_eq!(cpu.cpu.gpr[3] & 0xffff, expected, "{model:?}");
            assert_eq!(
                vm.memory().filtered_code_stores_for_test() > 0,
                !off,
                "{model:?}"
            );
            runs.push(trace);
        }
        assert_eq!(runs[0], runs[1], "{model:?}");
    }
}
