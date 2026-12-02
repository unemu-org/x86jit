//! The port I/O census (`Vcpu::enable_port_census_for_test`, bead
//! xj-eio.4): a REP INSW of 256 words and a loop of single IN AL, DX reads
//! from ports a test device serves, then an IN and a REP INSB of four bytes
//! from a port no device serves, which leave the run for the embedder. The
//! loop runs compiled under Forced mode, where the device serves its IN
//! from the compiled block.
use super::machine_j1_lockstep::{machine, Setup, Subject};
use x86jit_core::{
    CpuModel, DeviceContext, DeviceIo, DeviceRange, DeviceRequest, DeviceResult, Exit,
    MachineJitMode, PortDir, PortStats, StepOptions, StepStop,
};
use x86jit_cranelift::JitBackend;

/// IN AL, DX iterations of the loop.
const LOOP: u64 = 100;

struct Device;

impl DeviceIo for Device {
    fn access(&mut self, r: &DeviceRequest, _: &mut DeviceContext<'_>) -> DeviceResult {
        DeviceResult::Handled(r.address)
    }
}

/// From 1000h, flat 32-bit code:
///   mov edx,1F0h; mov edi,6000h; mov ecx,256; cld; rep insw
///   mov edx,60h; mov ebp,LOOP
///   l: in al,dx; dec ebp; jnz l
///   mov edx,61h; in al,dx; mov ecx,4; rep insb; hlt
fn program() -> Vec<u8> {
    let mut c = vec![0xba, 0xf0, 0x01, 0, 0, 0xbf, 0, 0x60, 0, 0];
    c.extend([0xb9, 0, 1, 0, 0, 0xfc, 0xf3, 0x66, 0x6d]);
    c.extend([0xba, 0x60, 0, 0, 0, 0xbd, LOOP as u8, 0, 0, 0]);
    c.extend([0xec, 0x4d, 0x75, 0xfc]);
    c.extend([0xba, 0x61, 0, 0, 0, 0xec]);
    c.extend([0xb9, 4, 0, 0, 0, 0xf3, 0x6c, 0xf4]);
    c
}

#[test]
fn string_and_single_port_reads_are_counted_by_port_and_outcome() {
    let (mut vm, mut cpu) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &program(),
        Subject::Mode(MachineJitMode::Forced),
        Setup::default(),
        1,
    );
    cpu.cpu.gpr[4] = 0x8000;
    vm.register_device_range(DeviceRange::Ports(0x1f0..0x1f8))
        .unwrap();
    vm.register_device_range(DeviceRange::Ports(0x60..0x61))
        .unwrap();
    assert!(cpu.port_census_for_test().is_none(), "off by default");
    cpu.enable_port_census_for_test();
    let mut device = Device;
    let mut exits = 0;
    for _ in 0..1000 {
        // A budget that stops the REP INSW between its elements.
        let run = cpu
            .run_steps_with_devices(&vm, 64, StepOptions::default(), Some(&mut device))
            .unwrap();
        match run.stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::Exit(Exit::PortIo {
                port: 0x61,
                dir: PortDir::In,
                ..
            }) => {
                exits += 1;
                cpu.complete_port_in(0x5a);
            }
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(exits, 5);
    let mut words = [0u8; 512];
    vm.read_bytes(0x6000, &mut words).unwrap();
    assert!(words.chunks(2).all(|w| w == [0xf0, 0x01]));
    let census = cpu.port_census_for_test().unwrap();
    let report = census.report(8);
    assert_eq!(census.ports.len(), 3, "{report}");
    let ide = &census.ports[&0x1f0];
    assert_eq!(
        *ide,
        PortStats {
            reads: [0, 256, 0],
            string: 256,
            transfers: [0, 0, 1, 0],
            served: 256,
            ..PortStats::default()
        },
        "{report}"
    );
    let single = &census.ports[&0x60];
    assert_eq!(single.reads, [LOOP, 0, 0], "{report}");
    assert_eq!(
        (single.string, single.served, single.exited),
        (0, LOOP, 0),
        "{report}"
    );
    assert!(
        single.compiled > 0,
        "compiled IN served in its block\n{report}"
    );
    let embedder = &census.ports[&0x61];
    assert_eq!(
        *embedder,
        PortStats {
            reads: [5, 0, 0],
            string: 4,
            transfers: [0, 1, 0, 0],
            exited: 5,
            ..PortStats::default()
        },
        "{report}"
    );
    assert!(report.contains("0x01f0"), "{report}");
    // Taking an interval restarts the counts.
    assert_eq!(cpu.take_port_census_for_test().unwrap(), census);
    assert!(cpu.port_census_for_test().unwrap().ports.is_empty());
}
