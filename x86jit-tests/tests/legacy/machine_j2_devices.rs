//! Decision-30 §4, §10: compiled Flat32 blocks reach devices served in
//! process through the decision-28 in-block contract. Each program runs on two
//! machines with the same recording handler: the reference interprets, the
//! subject compiles (forced, or the production background configuration).
//! After every call the state, the RAM, the step result, the retired count and
//! the device transcript (every request, with its position) must agree; a
//! Fallback is answered identically on both, and the handler is called once
//! per transfer.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use fixture::descriptor;
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, DeviceContext, DeviceError, DeviceIo, DeviceRange, DeviceRequest, DeviceResult,
    DeviceStop, ExceptionDelivery, Exit, MachineJitMode, Prot, RegionKind, StepOptions, StepStop,
    Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const SIZE: u64 = 0x20000;
const MMIO: u64 = 0x9000;

/// Answers reads from the address and the request's position, accepts
/// writes, and falls back at `MMIO + 0xf0`, recording every request.
///
/// With `effects`, the handler also acts on the vCPU and RAM through its
/// context: a read at `MMIO + 0x20` raises INTR every fifth time, a write at
/// `MMIO + 0x30` writes RAM at `DATA` (and every seventh time the code bytes
/// at `effects`), and a read at `MMIO + 0x40` returns DeviceFault every
/// fourth time.
///
/// With `same_intr`, every callback sets INTR to the level it already has
/// (deasserted: no program here raises it otherwise), an effect request
/// that changes nothing.
#[derive(Default)]
struct Recorder {
    requests: Vec<DeviceRequest>,
    effects: Option<u64>,
    same_intr: bool,
}

/// The RAM a handler with effects writes.
const DATA: u64 = 0x6000;

impl Recorder {
    fn with_effects(code_patch: u64) -> Self {
        Recorder {
            effects: Some(code_patch),
            ..Recorder::default()
        }
    }
}

impl DeviceIo for Recorder {
    fn access(&mut self, request: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.requests.push(request.clone());
        if request.address == MMIO + 0xf0 {
            return DeviceResult::Fallback;
        }
        if self.same_intr {
            context.set_intr(false);
        }
        let value = request.address ^ request.position.retired_instructions;
        let Some(patch) = self.effects else {
            return DeviceResult::Handled(value);
        };
        let n = self
            .requests
            .iter()
            .filter(|r| r.address == request.address)
            .count() as u64;
        match request.address - MMIO {
            0x20 if n % 5 == 2 => context.set_intr(true),
            0x30 => {
                let word = (request.value ^ request.position.retired_instructions) as u32;
                context
                    .write_ram(DATA + (n % 4) * 4, &word.to_le_bytes())
                    .unwrap();
                if n % 7 == 3 {
                    context.write_ram(patch, &(n as u32).to_le_bytes()).unwrap();
                }
            }
            0x40 if n % 4 == 1 => return DeviceResult::DeviceFault(DeviceError::new(5)),
            _ => {}
        }
        DeviceResult::Handled(value)
    }
}

#[derive(Clone, Copy, Debug)]
enum Subject {
    Interpreted,
    Forced,
    /// Forced, with the test-only chain-off switch (decision-31 §8).
    ForcedChainOff,
    Background,
}

thread_local! {
    /// Decision-32 §9: [`machine`] builds paged machines.
    static PAGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `run` with paged machines: every page identity-mapped through the
/// directory at 3000h and the table at 4000h, but for linear 1A000h, a
/// second mapping of the device page (80386 PRM §5.2 Figs. 5-8-10).
fn paged(run: impl FnOnce()) {
    PAGED.with(|p| p.set(true));
    run();
    PAGED.with(|p| p.set(false));
}

thread_local! {
    /// [`machine`] also registers [`MMIO`] + 100h..200h, adjacent to the
    /// first registration.
    static ADJACENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `run` with machines that register two adjacent MMIO ranges.
fn adjacent(run: impl FnOnce()) {
    ADJACENT.with(|p| p.set(true));
    run();
    ADJACENT.with(|p| p.set(false));
}

/// The linear page that [`paged`] machines map to the device frame.
const ALIAS: u64 = 0x1a000;

fn machine(code: &[u8], subject: Subject) -> (Vm, Vcpu) {
    let mut vm = Vm::with_backend(VmConfig::flat(SIZE), Box::new(JitBackend::new()));
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(
        MMIO + 0x1000,
        (SIZE - MMIO - 0x1000) as usize,
        Prot::RWX,
        RegionKind::Ram,
    )
    .unwrap();
    vm.set_cpu_model(CpuModel::I80386);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.register_device_range(DeviceRange::Mmio(MMIO..MMIO + 0x100))
        .unwrap();
    if ADJACENT.with(std::cell::Cell::get) {
        vm.register_device_range(DeviceRange::Mmio(MMIO + 0x100..MMIO + 0x200))
            .unwrap();
    }
    match subject {
        Subject::Interpreted => vm.set_machine_jit_for_test(MachineJitMode::Off),
        Subject::Forced => vm.set_machine_jit_for_test(MachineJitMode::Forced),
        Subject::ForcedChainOff => {
            vm.set_machine_jit_for_test(MachineJitMode::Forced);
            vm.set_machine_chains_for_test(false);
        }
        Subject::Background => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(2));
            vm.set_tier_up_background(true);
        }
    }
    vm.write_bytes(0x1000, code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.gdtr.base = 0x2000;
    cpu.cpu.legacy.gdtr.limit = 0x7f;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    cpu.cpu.cs = 8;
    cpu.cpu.ds = 16;
    cpu.cpu.es = 16;
    cpu.cpu.ss = 16;
    cpu.cpu.gpr[4] = 0x8000;
    descriptor(&vm, 0x2008, 0, u32::MAX, 0xc09b);
    descriptor(&vm, 0x2010, 0, u32::MAX, 0xc093);
    if PAGED.with(std::cell::Cell::get) {
        vm.write_bytes(0x3000, &0x4007u32.to_le_bytes()).unwrap();
        for page in 0..SIZE >> 12 {
            let frame = if page << 12 == ALIAS {
                MMIO
            } else {
                page << 12
            };
            vm.write_bytes(0x4000 + 4 * page, &(frame as u32 | 7).to_le_bytes())
                .unwrap();
        }
        cpu.cpu.legacy.cr0 = 0x8000_0001;
        cpu.cpu.legacy.cr3 = 0x3000;
    }
    (vm, cpu)
}

/// The registers without the retry ledger's dead entries.
fn live(cpu: &x86jit_core::CpuState) -> String {
    let mut cpu = cpu.clone();
    cpu.mmio_parts[usize::from(cpu.mmio_parts_len)..].fill((0, 0));
    format!("{cpu:?}")
}

/// Run reference and subject in lockstep with this budget until HLT.
fn lockstep(code: &[u8], subject: Subject, budget: u64) {
    lockstep_with(code, subject, budget, Recorder::default);
}

/// [`lockstep`] with handlers made by `handler`. An INTR the handler raised
/// is lowered on both when a run stops for it, and a DeviceFault is
/// completed on both with the same value.
fn lockstep_with(code: &[u8], subject: Subject, budget: u64, handler: impl Fn() -> Recorder) {
    let (bvm, mut b) = machine(code, Subject::Interpreted);
    let (avm, mut a) = machine(code, subject);
    let (mut subject_handler, mut reference_handler) = (handler(), handler());
    for call in 0..100_000 {
        let what = format!("{subject:?} budget {budget} call {call}");
        let ar = a
            .run_steps_with_devices(
                &avm,
                budget,
                StepOptions::default(),
                Some(&mut subject_handler),
            )
            .unwrap();
        let br = b
            .run_steps_with_devices(
                &bvm,
                budget,
                StepOptions::default(),
                Some(&mut reference_handler),
            )
            .unwrap();
        assert_eq!(
            format!("{:?}", ar.stop()),
            format!("{:?}", br.stop()),
            "{what}"
        );
        assert_eq!(ar.steps(), br.steps(), "{what}");
        assert_eq!(live(&a.cpu), live(&b.cpu), "{what}");
        assert_eq!(a.retired_instructions(), b.retired_instructions(), "{what}");
        assert_eq!(
            subject_handler.requests, reference_handler.requests,
            "{what}: device transcripts differ"
        );
        let mut am = vec![0; MMIO as usize];
        let mut bm = vec![0; MMIO as usize];
        avm.read_bytes(0, &mut am).unwrap();
        bvm.read_bytes(0, &mut bm).unwrap();
        assert!(am == bm, "{what}: RAM differs");
        match ar.into_stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::Exit(Exit::MmioRead { addr, .. }) => {
                a.complete_mmio_read(addr ^ 0x77);
                b.complete_mmio_read(addr ^ 0x77);
            }
            StepStop::Exit(Exit::MmioWrite { .. }) => {
                a.complete_mmio_write();
                b.complete_mmio_write();
            }
            StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
                a.set_intr(false);
                b.set_intr(false);
            }
            StepStop::Exit(Exit::Device(DeviceStop::Fault { .. })) => {
                let value = a.retired_instructions() ^ 0x5a5a;
                assert!(a.complete_device_fault(value), "{what}");
                assert!(b.complete_device_fault(value), "{what}");
            }
            StepStop::Exit(Exit::Hlt) => {
                // A budget below the block length keeps it interpreted (E4).
                if matches!(subject, Subject::Forced | Subject::ForcedChainOff) && budget >= 64 {
                    let c = a.machine_jit_counters_for_test();
                    assert!(c.compiled_retired > 0, "{what}: {c:?}");
                }
                return;
            }
            other => panic!("{what}: {other:?}"),
        }
    }
    panic!("{subject:?} budget {budget}: the program did not end");
}

/// `mov ebp, N; L: mov eax, [9000h]; add ebx, eax; mov [9004h], ebx;
/// inc ecx; mov [90F0h], ecx (Fallback); movzx edx, byte [9008h]; dec ebp;
/// jnz L; hlt`.
fn program(iterations: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(ebp, iterations).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(eax, dword_ptr(0x9000)).unwrap();
    a.add(ebx, eax).unwrap();
    a.mov(dword_ptr(0x9004), ebx).unwrap();
    a.inc(ecx).unwrap();
    a.mov(dword_ptr(0x90f0), ecx).unwrap();
    a.movzx(edx, byte_ptr(0x9008)).unwrap();
    a.add(esi, edx).unwrap();
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

#[test]
fn compiled_device_accesses_equal_the_interpreter() {
    for subject in [Subject::Forced, Subject::Background] {
        for budget in [1, 3, 7, 64, 100_000] {
            lockstep(&program(200), subject, budget);
        }
    }
}

/// A handled access inside a compiled block continues the block: the
/// program's reads and writes complete without leaving compiled code.
#[test]
fn handled_device_accesses_stay_in_compiled_code() {
    let (vm, mut cpu) = machine(&program(50), Subject::Forced);
    let mut handler = Recorder::default();
    loop {
        let run = cpu
            .run_steps_with_devices(&vm, 100_000, StepOptions::default(), Some(&mut handler))
            .unwrap();
        match run.into_stop() {
            StepStop::Exit(Exit::MmioWrite { .. }) => cpu.complete_mmio_write(),
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{other:?}"),
        }
    }
    let c = cpu.machine_jit_counters_for_test();
    // The Fallback write defers once per iteration; the handled ones do not.
    assert!(c.compiled_retired >= 50 * 3, "{c:?}");
    assert_eq!(handler.requests.len(), 50 * 4, "one call per transfer");
}

/// `mov ebp, 100; L: inc eax; add ebx, eax; shld si, di, 3; mov eax, [9000h];
/// add ecx, eax; dec ebp; jnz L; hlt`. The 16-bit SHLD stays interpreted, so a
/// compiled unit of the loop block defers at ordinal 2, and the interpreted
/// rest of the block serves the handled read in its pass (`in_pass_access`).
fn deferred_then_device() -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(ebp, 100u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.inc(eax).unwrap();
    a.add(ebx, eax).unwrap();
    a.shld(si, di, 3).unwrap();
    a.mov(eax, dword_ptr(0x9000)).unwrap();
    a.add(ecx, eax).unwrap();
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// Decision-30 §4: after a compiled block defers at ordinal c, a device
/// transfer its interpreted rest serves in place reports the position of the
/// interpreted walk of the whole block (`device::advance_armed`): transcripts
/// equal the interpreter's in every compile mode and budget.
#[test]
fn a_transfer_after_a_compiled_defer_reports_the_whole_block_position() {
    let code = deferred_then_device();
    for subject in [Subject::Forced, Subject::Background] {
        for budget in [1, 2, 7, 64] {
            lockstep(&code, subject, budget);
        }
    }
    // The compiled unit ran and deferred inside its block.
    let (vm, mut cpu) = machine(&code, Subject::Forced);
    let mut handler = Recorder::default();
    let run = cpu
        .run_steps_with_devices(&vm, 100_000, StepOptions::default(), Some(&mut handler))
        .unwrap();
    assert!(matches!(run.into_stop(), StepStop::Exit(Exit::Hlt)));
    let c = cpu.machine_jit_counters_for_test();
    assert!(
        c.unconditional_defers > 0 && c.compiled_retired > 0,
        "{c:?}"
    );
    assert!(c.defers_at_zero < c.unconditional_defers, "{c:?}");
    assert_eq!(handler.requests.len(), 100, "one call per transfer");
}

/// Twelve blocks per iteration, chained (decision-31): handled reads and
/// writes in the first, second and twelfth block, and a Fallback write in
/// the twelfth.
fn chained_devices(iterations: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(ebp, iterations).unwrap();
    a.set_label(&mut top).unwrap();
    for block in 0..11u32 {
        let mut next = a.create_label();
        match block {
            0 => {
                a.mov(eax, dword_ptr(0x9000)).unwrap();
                a.add(ebx, eax).unwrap();
            }
            1 => a.mov(dword_ptr(0x9004), ebx).unwrap(),
            _ => a.add(ecx, block).unwrap(),
        }
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
    }
    a.movzx(edx, byte_ptr(0x9008)).unwrap();
    a.add(esi, edx).unwrap();
    a.mov(dword_ptr(0x90f0), ecx).unwrap();
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// Decision-31 §4.4, §8 Devices: handled transfers in the first, second and
/// twelfth block of a chain report the interpreter's positions, the handler
/// is called once per transfer, and the blocks chained.
#[test]
fn device_accesses_in_chained_blocks_equal_the_interpreter() {
    let code = chained_devices(60);
    for subject in [Subject::Forced, Subject::Background] {
        for budget in [1, 2, 7, 13, 64, 100_000] {
            lockstep(&code, subject, budget);
        }
    }
    let (vm, mut cpu) = machine(&code, Subject::Forced);
    let mut handler = Recorder::default();
    loop {
        let run = cpu
            .run_steps_with_devices(&vm, 100_000, StepOptions::default(), Some(&mut handler))
            .unwrap();
        match run.into_stop() {
            StepStop::Exit(Exit::MmioWrite { .. }) => cpu.complete_mmio_write(),
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{other:?}"),
        }
    }
    let c = cpu.machine_jit_counters_for_test();
    assert!(c.chained > 0, "{c:?}");
    assert_eq!(handler.requests.len(), 60 * 4, "one call per transfer");
}

/// The imm32 of `add ecx, imm32` in [`chained_effects`]' sixth block, which a
/// handler with effects rewrites.
const PATCH_IMM: u32 = 0x1234_5678;

/// Twelve blocks per iteration, chained (decision-31), with the device
/// accesses past the chain's first block: block 2 reads `MMIO + 0x20` (INTR),
/// block 3 reads the RAM the handler writes, block 4 writes `MMIO + 0x30`
/// (RAM, and the code of block 5), block 5 adds the rewritten immediate, and
/// block 6 reads `MMIO + 0x40` (DeviceFault). Instructions follow each access
/// in its block. IF is set, so a raised INTR stops the run at a boundary.
fn chained_effects(iterations: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.sti().unwrap();
    a.mov(ebp, iterations).unwrap();
    a.set_label(&mut top).unwrap();
    for block in 0..11u32 {
        let mut next = a.create_label();
        match block {
            2 => {
                a.mov(eax, dword_ptr(MMIO + 0x20)).unwrap();
                a.add(ebx, eax).unwrap();
                a.inc(edi).unwrap();
            }
            3 => {
                a.add(edx, dword_ptr(DATA + 4)).unwrap();
                a.xor(edx, dword_ptr(DATA + 8)).unwrap();
            }
            4 => {
                a.mov(dword_ptr(MMIO + 0x30), ebx).unwrap();
                a.add(ebx, edx).unwrap();
            }
            5 => a.add(ecx, PATCH_IMM).unwrap(),
            6 => {
                a.mov(eax, dword_ptr(MMIO + 0x40)).unwrap();
                a.add(esi, eax).unwrap();
                a.rol(esi, 3).unwrap();
            }
            _ => a.add(ecx, block).unwrap(),
        }
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
    }
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// Where [`PATCH_IMM`] sits in `code`, assembled at 1000h.
fn patch_address(code: &[u8]) -> u64 {
    let imm = PATCH_IMM.to_le_bytes();
    0x1000 + code.windows(4).position(|w| w == imm).unwrap() as u64
}

/// Decision-31 §4.4, §8 Devices: a handler that raises INTR, writes RAM
/// (data, and code the chain runs through) or returns DeviceFault from
/// block 2 to 6 of a chain leaves the same transcript, retired count,
/// registers, RAM and exit as the interpreter, with chains on and off.
#[test]
fn device_effects_in_chained_blocks_equal_the_interpreter() {
    let code = chained_effects(60);
    let patch = patch_address(&code);
    for subject in [
        Subject::Forced,
        Subject::ForcedChainOff,
        Subject::Background,
    ] {
        for budget in [1, 2, 7, 13, 64, 100_000] {
            lockstep_with(&code, subject, budget, || Recorder::with_effects(patch));
        }
    }
    // The chain ran through the accesses, and every effect happened.
    let (vm, mut cpu) = machine(&code, Subject::Forced);
    let mut handler = Recorder::with_effects(patch);
    let (mut intr, mut faults) = (0, 0);
    loop {
        let run = cpu
            .run_steps_with_devices(&vm, 100_000, StepOptions::default(), Some(&mut handler))
            .unwrap();
        match run.into_stop() {
            StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
                intr += 1;
                cpu.set_intr(false);
            }
            StepStop::Exit(Exit::Device(DeviceStop::Fault { .. })) => {
                faults += 1;
                assert!(cpu.complete_device_fault(0));
            }
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{other:?}"),
        }
    }
    let c = cpu.machine_jit_counters_for_test();
    assert!(c.chained > 0, "{c:?}");
    assert_eq!(intr, 12, "every fifth of 60 INTR reads");
    assert_eq!(faults, 15, "every fourth of 60 fault reads");
    let mut imm = [0; 4];
    vm.read_bytes(patch, &mut imm).unwrap();
    assert_ne!(u32::from_le_bytes(imm), PATCH_IMM, "the code was rewritten");
}

/// `mov ebp, N; L: mov eax, [ALIAS]; add ebx, eax; mov [ALIAS + 4], ebx;
/// movzx edx, byte [9008h]; add esi, edx; dec ebp; jnz L; hlt`: the device
/// page through its second linear mapping and its own.
fn alias_program(iterations: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(ebp, iterations).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(eax, dword_ptr(ALIAS)).unwrap();
    a.add(ebx, eax).unwrap();
    a.mov(dword_ptr(ALIAS + 4), ebx).unwrap();
    a.movzx(edx, byte_ptr(0x9008)).unwrap();
    a.add(esi, edx).unwrap();
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// Decision-32 Q9, §9: paged compiled code reaches in-process devices
/// through the in-block contract with the access's linear address, which
/// is what the paged exit path reports: transcripts (positions and linear
/// addresses included), state and RAM equal the interpreter's, with chains
/// on and off and in the background configuration, and a handled transfer
/// keeps its block compiled.
#[test]
fn paged_device_accesses_equal_the_interpreter() {
    paged(|| {
        let effects = chained_effects(30);
        let patch = patch_address(&effects);
        for subject in [
            Subject::Forced,
            Subject::ForcedChainOff,
            Subject::Background,
        ] {
            for budget in [1, 3, 7, 13, 64, 100_000] {
                lockstep(&program(60), subject, budget);
                lockstep(&chained_devices(20), subject, budget);
                lockstep(&alias_program(60), subject, budget);
                lockstep(&deferred_then_device(), subject, budget);
                lockstep_with(&effects, subject, budget, || Recorder::with_effects(patch));
            }
        }
        let (vm, mut cpu) = machine(&alias_program(50), Subject::Forced);
        let mut handler = Recorder::default();
        let run = cpu
            .run_steps_with_devices(&vm, 100_000, StepOptions::default(), Some(&mut handler))
            .unwrap();
        assert!(matches!(run.into_stop(), StepStop::Exit(Exit::Hlt)));
        let c = cpu.machine_jit_counters_for_test();
        assert!(c.paged_entries > 0 && c.compiled_retired >= 50 * 5, "{c:?}");
        assert_eq!(handler.requests.len(), 50 * 3, "one call per transfer");
        for request in &handler.requests {
            let linear = request.linear_address.expect("a paged linear address");
            let expected = if request.address == MMIO + 8 {
                MMIO + 8
            } else {
                ALIAS + (request.address - MMIO)
            };
            assert_eq!(u64::from(linear), expected, "{request:?}");
        }
    });
}

/// The forced subject run to HLT with `handler`, completing every MMIO
/// exit: its counters and the exits it took.
fn forced_run(code: &[u8], handler: &mut Recorder) -> (x86jit_core::MachineJitCounters, u64) {
    let (vm, mut cpu) = machine(code, Subject::Forced);
    let mut exits = 0;
    loop {
        let run = cpu
            .run_steps_with_devices(&vm, 100_000, StepOptions::default(), Some(&mut *handler))
            .unwrap();
        match run.into_stop() {
            StepStop::Exit(Exit::MmioRead { addr, .. }) => {
                exits += 1;
                cpu.complete_mmio_read(addr ^ 0x77);
            }
            StepStop::Exit(Exit::MmioWrite { .. }) => {
                exits += 1;
                cpu.complete_mmio_write();
            }
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{other:?}"),
        }
    }
    (cpu.machine_jit_counters_for_test(), exits)
}

/// `mov ebp, N; L:` six handled stores to `[9000h + 4k]` from six
/// instructions of one block, with register work between them, then
/// `dec ebp; jnz L; hlt`.
fn six_stores(iterations: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(ebp, iterations).unwrap();
    a.set_label(&mut top).unwrap();
    for (k, reg) in [eax, ebx, ecx, edx, esi, edi].into_iter().enumerate() {
        a.inc(reg).unwrap();
        a.mov(dword_ptr(MMIO + 4 * k as u64), reg).unwrap();
    }
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// More served instructions in one block than the in-block hook keeps
/// verdicts for (`vm::device::InBlock::sole_access`): the kept verdicts are
/// replaced in turn, and every transfer still reports the interpreter's
/// position, once, without leaving compiled code.
#[test]
fn more_served_instructions_in_a_block_than_kept_verdicts() {
    let code = six_stores(40);
    for subject in [Subject::Forced, Subject::Background] {
        for budget in [1, 5, 13, 64, 100_000] {
            lockstep(&code, subject, budget);
        }
    }
    paged(|| {
        for budget in [7, 100_000] {
            lockstep(&code, Subject::Forced, budget);
        }
    });
    let mut handler = Recorder::default();
    let (c, exits) = forced_run(&code, &mut handler);
    assert_eq!(exits, 0);
    assert_eq!(c.helper_defers, 0, "{c:?}");
    assert!(c.compiled_retired >= 40 * 12, "{c:?}");
    assert_eq!(handler.requests.len(), 40 * 6, "one call per transfer");
}

/// `mov ebp, N; L: mov [9004h], ebx; mov [90FEh], ecx; mov ax, [90FFh];
/// mov [9104h], edx; mov [9008h], esi;` register work, `dec ebp; jnz L;
/// hlt`, with 9000h..9100h and 9100h..9200h registered: the second and
/// third transfers straddle the two registrations.
fn straddling(iterations: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(ebp, iterations).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(dword_ptr(MMIO + 4), ebx).unwrap();
    a.mov(dword_ptr(MMIO + 0xfe), ecx).unwrap();
    a.mov(ax, word_ptr(MMIO + 0xff)).unwrap();
    a.add(ebx, eax).unwrap();
    a.mov(dword_ptr(MMIO + 0x104), edx).unwrap();
    a.mov(dword_ptr(MMIO + 8), esi).unwrap();
    a.inc(ecx).unwrap();
    a.add(edx, ecx).unwrap();
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// A transfer that straddles two adjacent registrations, met right after a
/// transfer that the first one served (whose range the hook keeps), is
/// served by neither: it takes its ordinary exits exactly as interpreted,
/// and the transfers inside either registration are still served.
#[test]
fn a_transfer_straddling_two_registrations_takes_its_exit() {
    adjacent(|| {
        let code = straddling(30);
        for subject in [Subject::Forced, Subject::Background] {
            for budget in [1, 3, 7, 64, 100_000] {
                lockstep(&code, subject, budget);
            }
        }
        paged(|| {
            for budget in [7, 100_000] {
                lockstep(&code, Subject::Forced, budget);
            }
        });
        let mut handler = Recorder::default();
        let (_, exits) = forced_run(&code, &mut handler);
        assert!(exits >= 30 * 2, "{exits}");
        assert!(
            handler.requests.iter().all(|r| {
                let end = r.address + u64::from(r.size);
                end <= MMIO + 0x100 || r.address >= MMIO + 0x100
            }),
            "a straddling transfer reached the handler"
        );
        assert_eq!(
            handler.requests.len(),
            30 * 3,
            "one call per served transfer"
        );
    });
}

/// A callback that sets INTR to the level it already has asks for an
/// effect that changes nothing (`Effects::none`): every block continues past
/// its transfers as with no request at all, and the transcript, state and
/// RAM equal the interpreter's.
#[test]
fn setting_intr_to_its_level_keeps_the_block() {
    let same = || Recorder {
        same_intr: true,
        ..Recorder::default()
    };
    let code = six_stores(40);
    for subject in [Subject::Forced, Subject::Background] {
        for budget in [1, 5, 13, 64, 100_000] {
            lockstep_with(&code, subject, budget, same);
            lockstep_with(&program(40), subject, budget, same);
        }
    }
    let mut handler = same();
    let (c, exits) = forced_run(&code, &mut handler);
    assert_eq!(exits, 0);
    assert_eq!(c.helper_defers, 0, "{c:?}");
    assert_eq!(handler.requests.len(), 40 * 6, "one call per transfer");
}

#[test]
fn budget_one_masked_intr_observes_paged_and_protected_boundaries() {
    // SDM Vol 3A §§7.8.1, 7.8.3: STI's following instruction completes
    // before INTR becomes ready. The device stop precedes the spent budget.
    for paging in [false, true] {
        PAGED.with(|p| p.set(paging));
        for subject in [Subject::Interpreted, Subject::Forced] {
            let (vm, mut cpu) = machine(&[0xfb, 0x43, 0x90, 0xf4], subject);
            cpu.cpu.flags.if_ = false;
            cpu.set_intr(true);
            let mut handler = Recorder::default();
            let first = cpu
                .run_steps_with_devices(&vm, 1, StepOptions::default(), Some(&mut handler))
                .unwrap();
            assert_eq!(first.steps(), 1);
            assert!(matches!(
                first.stop(),
                StepStop::Exit(Exit::BudgetExhausted)
            ));
            let before = cpu.retired_instructions();
            let second = cpu
                .run_steps_with_devices(&vm, 1, StepOptions::default(), Some(&mut handler))
                .unwrap();
            assert_eq!(second.steps(), 1);
            assert_eq!(cpu.retired_instructions(), before + 1);
            assert!(
                matches!(
                    second.stop(),
                    StepStop::Exit(Exit::Device(DeviceStop::IntrReady))
                ),
                "paged={paging} {subject:?}: {second:?}"
            );
            assert_eq!(cpu.cpu.gpr[3], 1);
        }
    }
    PAGED.with(|p| p.set(false));
}

#[test]
fn real_mode_budget_one_keeps_its_existing_intr_stop_order() {
    let (vm, mut cpu) = machine(&[0xfb, 0x43, 0x90, 0xf4], Subject::Interpreted);
    cpu.cpu.legacy.cr0 = 0;
    cpu.cpu.cs = 0;
    cpu.cpu.ds = 0;
    cpu.cpu.es = 0;
    cpu.cpu.ss = 0;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.limit = 0xffff;
        cache.attributes = if i == 0 { 0x9b } else { 0x93 };
    }
    cpu.cpu.flags.if_ = false;
    cpu.set_intr(true);
    let mut handler = Recorder::default();
    for _ in 0..2 {
        let result = cpu
            .run_steps_with_devices(&vm, 1, StepOptions::default(), Some(&mut handler))
            .unwrap();
        assert_eq!(result.steps(), 1);
        assert!(matches!(
            result.stop(),
            StepStop::Exit(Exit::BudgetExhausted)
        ));
    }
    let result = cpu
        .run_steps_with_devices(&vm, 1, StepOptions::default(), Some(&mut handler))
        .unwrap();
    assert_eq!(result.steps(), 0);
    assert!(matches!(
        result.stop(),
        StepStop::Exit(Exit::Device(DeviceStop::IntrReady))
    ));
}

struct BudgetBoundary {
    deadline: bool,
    calls: usize,
}

impl DeviceIo for BudgetBoundary {
    fn access(&mut self, _: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.calls += 1;
        if self.deadline {
            context
                .set_deadline(x86jit_core::DeviceDeadline::Steps(1))
                .unwrap();
        } else {
            context.set_intr(true);
        }
        DeviceResult::Handled(0x55)
    }
}

fn budget_one_mmio_boundary(deadline: bool) {
    paged(|| {
        let mut code = CodeAssembler::new(32).unwrap();
        code.mov(eax, dword_ptr(MMIO)).unwrap();
        code.inc(ebx).unwrap();
        code.hlt().unwrap();
        let code = code.assemble(0x1000).unwrap();
        for subject in [Subject::Interpreted, Subject::Forced] {
            let (vm, mut cpu) = machine(&code, subject);
            cpu.cpu.flags.if_ = true;
            let before = cpu.retired_instructions();
            let mut handler = BudgetBoundary { deadline, calls: 0 };
            let result = cpu
                .run_steps_with_devices(&vm, 1, StepOptions::default(), Some(&mut handler))
                .unwrap();
            assert_eq!(result.steps(), 1);
            assert_eq!(cpu.retired_instructions(), before + 1);
            assert_eq!(cpu.cpu.rip, 0x1005);
            assert_eq!(cpu.cpu.gpr[0], 0x55);
            assert_eq!(handler.calls, 1);
            match result.stop() {
                StepStop::Exit(Exit::Device(DeviceStop::Deadline { position })) if deadline => {
                    assert_eq!(position.steps, 1);
                    assert_eq!(position.retired_instructions, before + 1);
                }
                StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) if !deadline => {}
                other => panic!("{subject:?} deadline={deadline}: {other:?}"),
            }
        }
    });
}

#[test]
fn budget_one_paged_mmio_observes_a_device_stop() {
    budget_one_mmio_boundary(false);
}

#[test]
fn budget_one_paged_mmio_observes_a_handler_deadline() {
    budget_one_mmio_boundary(true);
}

/// What [`edge_run`] does to the device page before the run, its
/// registration kept: remap it as ROM, unmap it, or watch it and the RAM
/// page at [`DATA`] (`Vm::watch_range`).
#[derive(Clone, Copy, Debug)]
enum Edge {
    Rom,
    Unmapped,
    Watched,
}

/// `mov ebp, N; L: inc ecx; mov [9004h], ecx; mov [90F0h], ecx (Fallback);
/// mov [6000h], ecx; dec ebp; jnz L; hlt`.
fn edge_program(iterations: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.mov(ebp, iterations).unwrap();
    a.set_label(&mut top).unwrap();
    a.inc(ecx).unwrap();
    a.mov(dword_ptr(MMIO + 4), ecx).unwrap();
    a.mov(dword_ptr(MMIO + 0xf0), ecx).unwrap();
    a.mov(dword_ptr(DATA), ecx).unwrap();
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// The stop that ended `subject`'s run of [`edge_program`] with `edge`
/// applied, every MMIO exit completed on the way, its registers, the device
/// transcript, the watched ranges written and the compiled-unit counters.
fn edge_run(
    subject: Subject,
    edge: Edge,
) -> (
    String,
    String,
    Vec<DeviceRequest>,
    Vec<(u64, u64)>,
    x86jit_core::MachineJitCounters,
) {
    let (mut vm, mut cpu) = machine(&edge_program(50), subject);
    match edge {
        Edge::Rom => {
            vm.unmap(MMIO, 0x1000).unwrap();
            vm.map(MMIO, 0x1000, Prot::RX, RegionKind::Rom).unwrap();
            vm.write_bytes(MMIO, &[0xa5; 0x1000]).unwrap();
        }
        Edge::Unmapped => vm.unmap(MMIO, 0x1000).unwrap(),
        Edge::Watched => {
            vm.watch_range(MMIO, 0x1000);
            vm.watch_range(DATA, 0x1000);
        }
    }
    let mut handler = Recorder::default();
    let stop = loop {
        let run = cpu
            .run_steps_with_devices(&vm, 100_000, StepOptions::default(), Some(&mut handler))
            .unwrap();
        match run.into_stop() {
            StepStop::Exit(Exit::MmioWrite { .. }) => cpu.complete_mmio_write(),
            other => break format!("{other:?}"),
        }
    };
    if matches!(edge, Edge::Rom) {
        let mut rom = vec![0; 0x1000];
        vm.read_bytes(MMIO, &mut rom).unwrap();
        assert!(rom.iter().all(|&b| b == 0xa5), "{subject:?}: ROM written");
    }
    (
        stop,
        live(&cpu.cpu),
        handler.requests,
        vm.take_dirty_ranges(),
        cpu.machine_jit_counters_for_test(),
    )
}

/// A store to a page that is no longer a device region, though its
/// registration stays, follows the region kind: ROM discards it
/// (`RegionKind::Rom`) and an unmapped page reports it, without a handler
/// call. Decision-28 serves Trap-region transfers alone.
#[test]
fn a_registered_range_off_a_trap_page_calls_no_handler() {
    let check = || {
        for edge in [Edge::Rom, Edge::Unmapped] {
            let (stop, cpu, requests, _, _) = edge_run(Subject::Interpreted, edge);
            assert!(requests.is_empty(), "{edge:?}: {requests:?}");
            for subject in [Subject::Forced, Subject::Background] {
                let (s, c, r, _, counters) = edge_run(subject, edge);
                assert_eq!(s, stop, "{subject:?} {edge:?}");
                assert_eq!(c, cpu, "{subject:?} {edge:?}");
                assert_eq!(r, requests, "{subject:?} {edge:?}");
                if matches!((subject, edge), (Subject::Forced, Edge::Rom)) {
                    assert!(counters.compiled_retired > 0, "{counters:?}");
                }
            }
        }
    };
    check();
    paged(check);
}

/// Decision-28: `watch_range` observes RAM writes, not device dispatch. A
/// served or completed store to a watched device page leaves it clean on
/// every tier, unpaged and paged; the watched RAM page the loop writes is
/// reported.
#[test]
fn a_device_store_to_a_watched_page_is_not_dirty() {
    let check = || {
        let (stop, cpu, requests, dirty, _) = edge_run(Subject::Interpreted, Edge::Watched);
        assert_eq!(requests.len(), 100, "{requests:?}");
        assert_eq!(dirty, [(DATA, 0x1000)]);
        for subject in [Subject::Forced, Subject::Background] {
            let (s, c, r, d, counters) = edge_run(subject, Edge::Watched);
            assert_eq!(s, stop, "{subject:?}");
            assert_eq!(c, cpu, "{subject:?}");
            assert_eq!(r, requests, "{subject:?}");
            assert_eq!(d, dirty, "{subject:?}");
            if matches!(subject, Subject::Forced) {
                assert!(counters.compiled_retired > 0, "{counters:?}");
            }
        }
    };
    check();
    paged(check);
}
