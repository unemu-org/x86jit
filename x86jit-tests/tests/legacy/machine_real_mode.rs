//! Decision-34 §10 (J5d): compiled real-mode Direct blocks against the
//! interpreter, in lockstep at every `run_steps` call. Each program runs on
//! two real-mode machines (the 80386 and the Intel486) with the Cranelift
//! backend: the reference interprets, the subject compiles every eligible
//! block at its first execution (Forced), enters it a few turns later
//! (Delayed) or tiers up in the background. After every call the full state
//! (selectors and segment caches included), the written RAM, the step result
//! and the retired count must agree, and all RAM at the end of a run; MMIO
//! and port exits are answered identically on both.
//!
//! The programs cover the Direct lowering: the data gate and the stack gate
//! with their 16-bit wrap at FFFFh (a word at FFFFh faults; SP wraps through
//! zero), A20 on and off at the 1 MiB wrap, DS/ES/FS/GS loads (whose
//! blocks take the ordinary Direct walk; the loads lower inline, J5b),
//! LOOP/LOOPE/JCXZ with CX and ECX, near CALL and RET (direct, indirect,
//! RET imm16), string instructions, IN and OUT, INT n and IRET
//! round trips through the IVT, faults delivered through the IVT, stores
//! into the running block and into another block, a near RET under another
//! code segment than the CALL that pushed its frame, a routine on another
//! page rewritten between calls, one IP in two code segments, a loader's
//! mix that rewrites its own page once (xj-to9.106), and budget stops at
//! every boundary.
use super::machine_j1_lockstep::{add, answer, live, same_memory, Subject};
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, CpuState, ExceptionDelivery, Exit, MachineJitCounters, MachineJitMode, Prot,
    RegionKind, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const MODELS: [CpuModel; 2] = [CpuModel::I80386, CpuModel::I80486Dx];
const SIZE: u64 = 0x120000;
const MMIO: u64 = 0x9000;
const ROM: u64 = 0xa000;
/// All RAM and ROM: everything but the MMIO page.
const SPANS: [(u64, u64); 3] = [(0, MMIO), (ROM, ROM + 0x1000), (ROM + 0x1000, SIZE)];
/// The code segment: linear 1000h.
const CS: u16 = 0x100;
/// A second code segment, linear 1100h (`ring`).
const CS2: u16 = 0x110;
/// The data segment: linear 6000h.
const DS: u16 = 0x600;
/// The stack segment: linear 7000h; SP starts at 8000h unless a program
/// names it.
const SS: u16 = 0x700;
/// The interrupt handlers' offset in `CS`, and the vectors `setup` points
/// at them: INT 20h's handler and the #GP/#SS handler of `wrap_data`.
const HANDLER: u16 = 0x0c00;
const FAULT_HANDLER: u16 = 0x0c10;

#[derive(Clone, Copy)]
struct Program {
    a20_off: bool,
    chain_off: bool,
    in_guest: bool,
    sp: u16,
    ds: u16,
}

const PLAIN: Program = Program {
    a20_off: false,
    chain_off: false,
    in_guest: false,
    sp: 0x8000,
    ds: DS,
};

fn machine(
    model: CpuModel,
    code: &[u8],
    subject: Subject,
    setup: Program,
    seed: u64,
) -> (Vm, Vcpu) {
    machine_backend(JitBackend::new(), model, code, subject, setup, seed)
}

/// [`machine`] on this backend.
fn machine_backend(
    backend: JitBackend,
    model: CpuModel,
    code: &[u8],
    subject: Subject,
    setup: Program,
    seed: u64,
) -> (Vm, Vcpu) {
    let mut vm = Vm::with_backend(VmConfig::flat(SIZE), Box::new(backend));
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(ROM, 0x1000, Prot::RX, RegionKind::Rom).unwrap();
    vm.map(
        ROM + 0x1000,
        (SIZE - ROM - 0x1000) as usize,
        Prot::RWX,
        RegionKind::Ram,
    )
    .unwrap();
    vm.set_cpu_model(model);
    vm.set_exception_delivery(if setup.in_guest {
        ExceptionDelivery::InGuest
    } else {
        ExceptionDelivery::Outward
    });
    match subject {
        Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
        Subject::Background(t1) => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(t1));
            vm.set_tier_up_background(true);
        }
    }
    if setup.chain_off {
        vm.set_machine_chains_for_test(false);
    }
    let rom: Vec<u8> = (0..0x1000u32).map(|i| (i * 7 + 3) as u8).collect();
    vm.write_bytes(ROM, &rom).unwrap();
    vm.write_bytes(u64::from(CS) << 4, code).unwrap();
    // INT 20h: INC DX; IRET. #GP and #SS (13, 12): MOV SI, FFF0h; MOV DI,
    // FFF0h; IRET.
    let base = (u64::from(CS) << 4) + u64::from(HANDLER);
    vm.write_bytes(base, &[0x42, 0xcf]).unwrap();
    let base = (u64::from(CS) << 4) + u64::from(FAULT_HANDLER);
    vm.write_bytes(base, &[0xbe, 0xf0, 0xff, 0xbf, 0xf0, 0xff, 0xcf])
        .unwrap();
    for (vector, offset) in [(0x20u64, HANDLER), (13, FAULT_HANDLER), (12, FAULT_HANDLER)] {
        vm.write_bytes(vector * 4, &offset.to_le_bytes()).unwrap();
        vm.write_bytes(vector * 4 + 2, &CS.to_le_bytes()).unwrap();
    }
    let mut cpu = vm.new_vcpu();
    cpu.cpu = CpuState::legacy_real_entry([CS, setup.ds, setup.ds, SS, setup.ds, setup.ds]);
    cpu.cpu.rip = 0;
    cpu.set_a20_enabled(!setup.a20_off);
    let mut z = seed;
    let mut next = || {
        z = z
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        z >> 32
    };
    for i in [0, 1, 2, 3, 6, 7] {
        cpu.cpu.gpr[i] = next() & 0xffff_ffff;
    }
    cpu.cpu.gpr[4] = u64::from(setup.sp);
    let flags = next();
    cpu.cpu.flags.cf = flags & 1 != 0;
    cpu.cpu.flags.zf = flags & 2 != 0;
    cpu.cpu.flags.of = flags & 4 != 0;
    let data: Vec<u8> = (0..0x100).map(|_| next() as u8).collect();
    vm.write_bytes(u64::from(DS) << 4, &data).unwrap();
    vm.write_bytes(0x10_0000, &data).unwrap();
    (vm, cpu)
}

fn same(a: &Vcpu, b: &Vcpu, what: &str) {
    assert_eq!(live(&a.cpu), live(&b.cpu), "{what}");
    assert_eq!(a.retired_instructions(), b.retired_instructions(), "{what}");
}

fn asm(build: impl Fn(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    build(&mut a);
    a.assemble(0).unwrap()
}

/// `mov bp, n; L: body; dec bp; jnz L; hlt`.
fn looped(n: u16, body: impl Fn(&mut CodeAssembler)) -> Vec<u8> {
    asm(|a| {
        let mut top = a.create_label();
        a.mov(bp, n as u32).unwrap();
        a.set_label(&mut top).unwrap();
        body(a);
        a.dec(bp).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    })
}

/// A near CALL in one code segment, then a far JMP to another whose code
/// does a near RET to the same offset: the shadow return ring's frame names
/// that IP in the first segment, which must not predict the second's code.
fn ring() -> Vec<u8> {
    let mut code = vec![0x90; 0x140];
    // 0000: mov bp, 6
    // 0003: L: call 0020h
    // 0006: inc ax
    // 0007: dec bp; jnz L; hlt
    let head = [
        0xbd, 0x06, 0x00, 0xe8, 0x1a, 0x00, 0x40, 0x4d, 0x75, 0xf9, 0xf4,
    ];
    code[..head.len()].copy_from_slice(&head);
    // 0020: test bp, 1; jz +1; ret; jmp far CS2:0020h
    let callee = [0xf7, 0xc5, 0x01, 0x00, 0x74, 0x01, 0xc3, 0xea, 0x20, 0x00];
    code[0x20..0x20 + callee.len()].copy_from_slice(&callee);
    code[0x2a..0x2c].copy_from_slice(&CS2.to_le_bytes());
    // CS2:0020h (offset 120h here): ret. CS2:0006h (offset 106h): add bx,
    // 55h; jmp far CS:0007h.
    code[0x120] = 0xc3;
    let back = [0x83, 0xc3, 0x55, 0xea, 0x07, 0x00];
    code[0x106..0x106 + back.len()].copy_from_slice(&back);
    code[0x10c..0x10e].copy_from_slice(&CS.to_le_bytes());
    code
}

/// The same IP, 0020h, in two code segments (CS 100h and 200h) holding
/// different blocks of the same extent: their units differ by bus address.
/// `mov bp, 6; L: call far 100h:20h; call far 200h:20h; dec bp; jnz L;
/// hlt`; at 100h:20h `mov ax, 1; add bx, ax; jmp $+2; retf`, at 200h:20h
/// the same with `mov ax, 7`. The JMP ends the compiled block; RETF, a far
/// transfer, is a block of its own.
fn two_bases() -> Vec<u8> {
    let mut code = vec![
        0xbd, 0x06, 0x00, 0x9a, 0x20, 0x00, 0x00, 0x01, 0x9a, 0x20, 0x00, 0x00, 0x02, 0x4d, 0x75,
        0xf3, 0xf4,
    ];
    code.resize(0x20, 0x90);
    code.extend([0xb8, 0x01, 0x00, 0x01, 0xc3, 0xeb, 0x00, 0xcb]);
    code.resize(0x1020, 0x90);
    code.extend([0xb8, 0x07, 0x00, 0x01, 0xc3, 0xeb, 0x00, 0xcb]);
    code
}

/// xj-to9.106: a real-mode loader's mix, `n` iterations: DS and ES loads,
/// REP MOVSB and REP STOSW, memory operands, PUSH and POP, INT 20h through
/// the IVT and back by IRET, a far CALL to `CS2:0C00h` (`CS:0D00h`: XOR
/// DX,AX; RETF) and ordinary ops. In its second iteration the loop rewrites
/// the immediate of its first instruction with its own value, once, as a
/// loader patching its code: the drop retains the loop's page
/// (`smc_pages`) for the one-instruction lowering, which it leaves once
/// the rewrite is a window of retired instructions old.
fn loader(n: u16) -> Vec<u8> {
    loader_with(n, false)
}

/// [`loader`]; with `every`, each iteration also rewrites the immediate of
/// a routine it then calls on the same page (`CS:0D10h`: MOV CX,imm16;
/// RET) with BP, so the page's own code keeps rewriting it.
fn loader_with(n: u16, every: bool) -> Vec<u8> {
    let mut code = asm(|a| {
        let mut top = a.create_label();
        let mut skip = a.create_label();
        a.mov(bp, u32::from(n)).unwrap();
        a.set_label(&mut top).unwrap();
        // At 0003h: BB imm16, its immediate at 0004h.
        a.mov(bx, u32::from(DS)).unwrap();
        a.mov(ds, bx).unwrap();
        a.mov(es, bx).unwrap();
        a.mov(si, 0x10u32).unwrap();
        a.mov(di, 0x40u32).unwrap();
        a.mov(cx, 8u32).unwrap();
        a.rep().movsb().unwrap();
        a.mov(di, 0x80u32).unwrap();
        a.mov(cx, 4u32).unwrap();
        a.mov(ax, bp).unwrap();
        a.rep().stosw().unwrap();
        a.mov(ax, word_ptr(0x10)).unwrap();
        a.add(ax, 3).unwrap();
        a.mov(word_ptr(0x10), ax).unwrap();
        a.push(ax).unwrap();
        a.xor(ax, 0x55aa).unwrap();
        a.pop(ax).unwrap();
        a.int(0x20).unwrap();
        let [lo, hi] = CS2.to_le_bytes();
        a.db(&[0x9a, 0x00, 0x0c, lo, hi]).unwrap();
        a.inc(si).unwrap();
        a.add(dx, ax).unwrap();
        a.rol(dx, 1).unwrap();
        a.add(bx, 7).unwrap();
        a.xor(bx, 0x1234).unwrap();
        a.ror(bx, 1).unwrap();
        a.cmp(bp, u32::from(n - 1)).unwrap();
        a.jne(skip).unwrap();
        a.mov(word_ptr(4).cs(), u32::from(DS)).unwrap();
        a.set_label(&mut skip).unwrap();
        if every {
            a.mov(word_ptr(0x0d11).cs(), bp).unwrap();
            a.call(0x0d10).unwrap();
        }
        a.dec(bp).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    code.resize(0xd00, 0x90);
    code.extend([0x31, 0xc2, 0xcb]);
    code.resize(0xd10, 0x90);
    code.extend([0xb9, 0x00, 0x00, 0xc3]);
    code
}

fn programs() -> Vec<(&'static str, Vec<u8>, Program)> {
    vec![
        ("loader", loader(12), PLAIN),
        (
            "register",
            looped(40, |a| {
                a.inc(ax).unwrap();
                a.add(bx, ax).unwrap();
                a.xor(dx, bx).unwrap();
                a.add(ecx, eax).unwrap();
                a.sub(cl, dh).unwrap();
            }),
            PLAIN,
        ),
        (
            "memory",
            asm(|a| {
                let mut top = a.create_label();
                a.mov(si, 0x10u32).unwrap();
                a.mov(bp, 20u32).unwrap();
                a.set_label(&mut top).unwrap();
                a.mov(ax, word_ptr(si)).unwrap();
                a.add(ax, 1).unwrap();
                a.mov(word_ptr(si), ax).unwrap();
                a.mov(byte_ptr(si + 3), al).unwrap();
                a.movzx(cx, byte_ptr(si + 5)).unwrap();
                a.mov(word_ptr(si + 0x20), cx).unwrap();
                a.add(dword_ptr(si + 0x30), edx).unwrap();
                a.mov(bx, 0x40u32).unwrap();
                a.mov(dl, byte_ptr(bx + si)).unwrap();
                a.mov(word_ptr(bx + 2), dx).unwrap();
                a.add(si, 2).unwrap();
                a.dec(bp).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
            }),
            PLAIN,
        ),
        // Near CALL and RET: direct, through memory and a register, RET
        // imm16; PUSH imm16 and register pushes and pops. The indirect
        // target at 0200h is INC AX; RET.
        (
            "call-ret",
            {
                let mut code = asm(|a| {
                    let mut top = a.create_label();
                    let mut sub = a.create_label();
                    let mut sub2 = a.create_label();
                    a.mov(bp, 8u32).unwrap();
                    a.set_label(&mut top).unwrap();
                    a.call(sub).unwrap();
                    a.push(ax).unwrap();
                    a.pop(cx).unwrap();
                    a.push(0x1234).unwrap();
                    a.call(sub2).unwrap();
                    a.mov(bx, 0x20u32).unwrap();
                    a.mov(word_ptr(bx), 0x200u32).unwrap();
                    a.call(word_ptr(bx)).unwrap();
                    a.mov(di, 0x200u32).unwrap();
                    a.call(di).unwrap();
                    a.dec(bp).unwrap();
                    a.jne(top).unwrap();
                    a.hlt().unwrap();
                    a.set_label(&mut sub).unwrap();
                    a.inc(ax).unwrap();
                    a.ret().unwrap();
                    a.set_label(&mut sub2).unwrap();
                    a.add(dx, ax).unwrap();
                    a.ret_1(2).unwrap();
                });
                code.resize(0x200, 0x90);
                code.extend([0x40, 0xc3]);
                code
            },
            PLAIN,
        ),
        (
            "loops",
            looped(4, |a| {
                let mut inner = a.create_label();
                let mut equal = a.create_label();
                let mut zero = a.create_label();
                let mut wide = a.create_label();
                a.mov(cx, 5u32).unwrap();
                a.set_label(&mut inner).unwrap();
                a.inc(ax).unwrap();
                a.loop_(inner).unwrap();
                a.mov(cx, 3u32).unwrap();
                a.set_label(&mut equal).unwrap();
                a.add(bx, 1).unwrap();
                a.cmp(bx, bx).unwrap();
                a.loope(equal).unwrap();
                a.jcxz(zero).unwrap();
                a.inc(dx).unwrap();
                a.set_label(&mut zero).unwrap();
                a.mov(ecx, 3u32).unwrap();
                a.set_label(&mut wide).unwrap();
                a.add(si, 3).unwrap();
                a.db(&[0x67]).unwrap();
                a.loop_(wide).unwrap();
            }),
            PLAIN,
        ),
        (
            "segments",
            looped(6, |a| {
                a.mov(ax, DS as u32).unwrap();
                a.add(ax, bp).unwrap();
                a.mov(ds, ax).unwrap();
                a.mov(word_ptr(0x10), bx).unwrap();
                a.mov(es, ax).unwrap();
                a.mov(cx, word_ptr(0x10).es()).unwrap();
                a.push(ds).unwrap();
                a.pop(fs).unwrap();
                a.mov(dx, word_ptr(0x10).fs()).unwrap();
                a.mov(gs, dx).unwrap();
                a.mov(word_ptr(0x40), 0x22u32).unwrap();
                a.mov(word_ptr(0x42), (DS + 0x50) as u32).unwrap();
                a.lds(si, ptr(0x40)).unwrap();
                a.mov(al, byte_ptr(si)).unwrap();
                a.les(di, ptr(si + 4)).unwrap();
                a.mov(ax, DS as u32).unwrap();
                a.mov(ds, ax).unwrap();
                a.add(bx, word_ptr(0x10).cs()).unwrap();
                // XCHG with memory is locked (SDM Vol 2B XCHG): interpreted.
                a.xchg(word_ptr(0x12), dx).unwrap();
            }),
            PLAIN,
        ),
        // Decision-34 §5 (J5b): DS, ES, FS and GS loads by MOV, POP, LDS,
        // LES, LFS and LGS, each followed by operands through the segment.
        (
            "loads",
            looped(40, |a| {
                a.mov(ax, DS as u32).unwrap();
                a.add(ax, bp).unwrap();
                a.mov(ds, ax).unwrap();
                a.mov(word_ptr(0x10), bx).unwrap();
                a.mov(es, ax).unwrap();
                a.add(cx, word_ptr(0x10).es()).unwrap();
                a.push(ds).unwrap();
                a.pop(fs).unwrap();
                a.add(dx, word_ptr(0x12).fs()).unwrap();
                a.mov(gs, ax).unwrap();
                a.mov(word_ptr(0x14).gs(), cx).unwrap();
                a.mov(word_ptr(0x40), 0x22u32).unwrap();
                a.mov(word_ptr(0x42), DS as u32).unwrap();
                a.lds(si, ptr(0x40)).unwrap();
                a.add(al, byte_ptr(si)).unwrap();
                a.les(di, ptr(0x40)).unwrap();
                a.lfs(di, ptr(0x40)).unwrap();
                a.lgs(di, ptr(0x40)).unwrap();
                a.add(bx, word_ptr(di).es()).unwrap();
                a.add(bx, word_ptr(di + 2).fs()).unwrap();
                a.add(bx, word_ptr(di + 4).gs()).unwrap();
            }),
            PLAIN,
        ),
        // A word at FFFFh faults through the IVT; the handler moves SI back.
        (
            "wrap-data",
            asm(|a| {
                let mut top = a.create_label();
                a.mov(si, 0xfff8u32).unwrap();
                a.mov(bp, 30u32).unwrap();
                a.set_label(&mut top).unwrap();
                a.mov(al, byte_ptr(si)).unwrap();
                a.mov(bx, word_ptr(si)).unwrap();
                a.inc(si).unwrap();
                a.dec(bp).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
            }),
            Program {
                in_guest: true,
                ..PLAIN
            },
        ),
        (
            "wrap-store",
            asm(|a| {
                let mut top = a.create_label();
                a.mov(di, 0xfff9u32).unwrap();
                a.mov(bp, 30u32).unwrap();
                a.set_label(&mut top).unwrap();
                a.mov(word_ptr(di), bx).unwrap();
                a.add(byte_ptr(di), 3).unwrap();
                a.inc(di).unwrap();
                a.inc(bx).unwrap();
                a.dec(bp).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
            }),
            Program {
                in_guest: true,
                ..PLAIN
            },
        ),
        (
            "a20",
            looped(5, |a| {
                a.mov(al, byte_ptr(0x10)).unwrap();
                a.inc(byte_ptr(0x20)).unwrap();
                a.mov(bx, word_ptr(0x18)).unwrap();
                a.add(word_ptr(0x1e), bx).unwrap();
            }),
            Program {
                ds: 0xffff,
                ..PLAIN
            },
        ),
        (
            "a20-load",
            looped(5, |a| {
                a.mov(ax, 0xffffu32).unwrap();
                a.mov(ds, ax).unwrap();
                a.mov(al, byte_ptr(0x10)).unwrap();
                a.inc(byte_ptr(0x21)).unwrap();
                a.mov(ax, DS as u32).unwrap();
                a.mov(ds, ax).unwrap();
                a.add(byte_ptr(0x22), al).unwrap();
            }),
            PLAIN,
        ),
        (
            "strings",
            looped(4, |a| {
                a.cld().unwrap();
                a.mov(si, 0u32).unwrap();
                a.mov(di, 0x80u32).unwrap();
                a.mov(cx, 8u32).unwrap();
                a.rep().movsb().unwrap();
                a.inc(ax).unwrap();
                a.mov(cx, 4u32).unwrap();
                a.rep().stosw().unwrap();
                a.lodsb().unwrap();
                a.add(bx, ax).unwrap();
            }),
            PLAIN,
        ),
        (
            "ports",
            looped(4, |a| {
                a.in_(al, 0x60).unwrap();
                a.out(0x61, al).unwrap();
                a.mov(dx, 0x3f8u32).unwrap();
                a.in_(ax, dx).unwrap();
                a.inc(bx).unwrap();
                a.out(dx, al).unwrap();
                a.add(cx, bx).unwrap();
            }),
            PLAIN,
        ),
        (
            "int",
            looped(5, |a| {
                a.int(0x20).unwrap();
                a.inc(ax).unwrap();
                a.cli().unwrap();
                a.inc(cx).unwrap();
                a.sti().unwrap();
                a.inc(cx).unwrap();
                a.pushf().unwrap();
                a.pop(bx).unwrap();
                a.push(bx).unwrap();
                a.popf().unwrap();
                a.add(si, cx).unwrap();
            }),
            PLAIN,
        ),
        // mov bp, 8; L: inc ax; add byte [cs:000Ch], 1; mov bx, imm16 (at
        // 000Bh, its immediate at 000Ch); add cx, bx; dec bp; jnz L; hlt.
        // The store patches the running block's next instruction.
        (
            "smc-next",
            vec![
                0xbd, 0x08, 0x00, 0x40, 0x2e, 0x80, 0x06, 0x0c, 0x00, 0x01, 0x90, 0xbb, 0x34, 0x12,
                0x01, 0xd9, 0x4d, 0x75, 0xef, 0xf4,
            ],
            PLAIN,
        ),
        // mov bp, 9; L: add byte [cs:0041h], 3; jmp T; back: dec bp; jnz L;
        // hlt; ... T (0040h): mov ax, imm16; add bx, ax; jmp back.
        (
            "smc-other",
            {
                let mut code = vec![
                    0xbd, 0x09, 0x00, 0x2e, 0x80, 0x06, 0x41, 0x00, 0x03, 0xeb, 0x35, 0x4d, 0x75,
                    0xf5, 0xf4,
                ];
                code.resize(0x40, 0x90);
                code.extend([0xb8, 0x02, 0x01, 0x01, 0xc3, 0xeb, 0xc4]);
                code
            },
            PLAIN,
        ),
        ("ring", ring(), PLAIN),
        // A routine on another page (linear 2000h) whose immediate the loop
        // rewrites after each call: the unit's sources are its bytes at
        // CS << 4 + IP, so the store drops it and the next call runs the
        // patched routine.
        (
            "smc-far",
            {
                let mut code = asm(|a| {
                    let mut top = a.create_label();
                    a.mov(bp, 6u32).unwrap();
                    a.set_label(&mut top).unwrap();
                    a.call(0x1000u64).unwrap();
                    a.add(byte_ptr(0x1001).cs(), 2).unwrap();
                    a.dec(bp).unwrap();
                    a.jne(top).unwrap();
                    a.hlt().unwrap();
                });
                code.resize(0x1000, 0x90);
                // mov ax, 1; add bx, ax; ret
                code.extend([0xb8, 0x01, 0x00, 0x01, 0xc3, 0xc3]);
                code
            },
            PLAIN,
        ),
        ("two-bases", two_bases(), PLAIN),
        (
            "mmio-rom",
            looped(4, |a| {
                a.mov(ax, word_ptr(0x10).gs()).unwrap();
                a.mov(word_ptr(0x20).gs(), bx).unwrap();
                a.add(cx, word_ptr(0x30).fs()).unwrap();
                a.mov(word_ptr(0x40).fs(), dx).unwrap();
                a.inc(bx).unwrap();
            }),
            Program { ds: DS, ..PLAIN },
        ),
    ]
}

/// `mmio-rom` reads and writes the MMIO page through GS and the ROM page
/// through FS.
fn program_setup(name: &str, cpu: &mut Vcpu) {
    if name == "mmio-rom" {
        cpu.cpu.gs = (MMIO >> 4) as u16;
        cpu.cpu.legacy.segments[5].base = MMIO as u32;
        cpu.cpu.fs = (ROM >> 4) as u16;
        cpu.cpu.legacy.segments[4].base = ROM as u32;
    }
}

const MODES: [Subject; 4] = [
    Subject::Mode(MachineJitMode::Forced),
    Subject::Mode(MachineJitMode::Delayed(1)),
    Subject::Mode(MachineJitMode::Delayed(3)),
    Subject::Background(1),
];

#[allow(clippy::too_many_arguments)]
fn run(
    model: CpuModel,
    name: &str,
    code: &[u8],
    subject: Subject,
    setup: Program,
    seed: u64,
    budgets: &mut dyn FnMut(usize) -> u64,
    what: &str,
) -> MachineJitCounters {
    run_backend(
        JitBackend::new(),
        model,
        name,
        code,
        subject,
        setup,
        seed,
        budgets,
        what,
    )
}

/// [`run`] with the subject machine's backend given.
#[allow(clippy::too_many_arguments)]
fn run_backend(
    backend: JitBackend,
    model: CpuModel,
    name: &str,
    code: &[u8],
    subject: Subject,
    setup: Program,
    seed: u64,
    budgets: &mut dyn FnMut(usize) -> u64,
    what: &str,
) -> MachineJitCounters {
    let (bvm, mut b) = machine(model, code, Subject::Mode(MachineJitMode::Off), setup, seed);
    let (avm, mut a) = machine_backend(backend, model, code, subject, setup, seed);
    program_setup(name, &mut a);
    program_setup(name, &mut b);
    for call in 0..4000 {
        let budget = budgets(call);
        let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
        let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
        let at = format!("{what} call {call} budget {budget}");
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{at}");
        same(&a, &b, &at);
        same_memory(&avm, &bvm, &[(0, MMIO), (0x10_0000, 0x10_1000)], &at);
        let go = answer(&mut a, ar.stop());
        answer(&mut b, br.stop());
        same(&a, &b, &at);
        if !go {
            break;
        }
    }
    same_memory(&avm, &bvm, &SPANS, what);
    a.machine_jit_counters_for_test()
}

fn sweep(model: CpuModel) -> MachineJitCounters {
    let mut forced = MachineJitCounters::default();
    for (index, (name, code, setup)) in programs().into_iter().enumerate() {
        for a20_off in [false, true] {
            let setup = Program { a20_off, ..setup };
            for subject in MODES {
                for constant in [1u64, 2, 7, 64, 1000] {
                    let seed = index as u64 * 31 + constant;
                    let what =
                        format!("{name} {model:?} {subject:?} a20_off={a20_off} budget={constant}");
                    let c = run(
                        model,
                        name,
                        &code,
                        subject,
                        setup,
                        seed,
                        &mut |_| constant,
                        &what,
                    );
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        add(&mut forced, c);
                    }
                }
                // Every first budget around the first blocks, then 7.
                for first in 0..=9u64 {
                    let what =
                        format!("{name} {model:?} {subject:?} a20_off={a20_off} first={first}");
                    let c = run(
                        model,
                        name,
                        &code,
                        subject,
                        setup,
                        5,
                        &mut |call| if call == 0 { first } else { 7 },
                        &what,
                    );
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        add(&mut forced, c);
                    }
                }
            }
            // Chains off: every block returns to the turn.
            let what = format!("{name} {model:?} chains off a20_off={a20_off}");
            run(
                model,
                name,
                &code,
                Subject::Mode(MachineJitMode::Forced),
                Program {
                    chain_off: true,
                    ..setup
                },
                9,
                &mut |_| 1000,
                &what,
            );
        }
    }
    forced
}

fn check(forced: MachineJitCounters) {
    // Compiled code ran, chained, completed, stopped after a code store and
    // deferred both unconditionally and at run time.
    assert!(forced.compiled > 0, "{forced:?}");
    assert!(forced.compiled_retired > 20_000, "{forced:?}");
    assert!(forced.chained > 0, "{forced:?}");
    assert!(forced.continues > 0, "{forced:?}");
    assert!(forced.stops > 0, "{forced:?}");
    assert!(forced.unconditional_defers > 0, "{forced:?}");
    assert!(forced.helper_defers > 0, "{forced:?}");
    // Suffixes that completed, exited (HLT, ports, MMIO) and faulted.
    for kind in [0, 1, 2] {
        assert!(forced.suffix[kind] > 0, "suffix kind {kind}: {forced:?}");
    }
}

#[test]
fn compiled_real_mode_blocks_equal_the_interpreter_at_every_call_386() {
    check(sweep(CpuModel::I80386));
}

#[test]
fn compiled_real_mode_blocks_equal_the_interpreter_at_every_call_486() {
    check(sweep(CpuModel::I80486Dx));
}

/// A push or pop whose word ends past FFFFh raises #SS (80386 PRM §14.6
/// Table 14-1), at every SP around the wrap; SP = 0 and FFFEh wrap through
/// zero without a fault.
#[test]
fn real_mode_stack_wrap_faults_at_every_ordinal() {
    let code = looped(4, |a| {
        let mut sub = a.create_label();
        let mut over = a.create_label();
        a.push(ax).unwrap();
        a.push(bx).unwrap();
        a.pop(cx).unwrap();
        a.pop(dx).unwrap();
        a.call(sub).unwrap();
        a.jmp(over).unwrap();
        a.set_label(&mut sub).unwrap();
        a.inc(si).unwrap();
        a.ret().unwrap();
        a.set_label(&mut over).unwrap();
        a.pushf().unwrap();
        a.inc(di).unwrap();
        a.popf().unwrap();
    });
    let mut forced = MachineJitCounters::default();
    for model in MODELS {
        for start in [0u16, 1, 2, 3, 4, 5, 0xfffe, 0xffff, 0xfffd, 0x8000] {
            for subject in MODES {
                for constant in [1u64, 2, 5, 1000] {
                    let what =
                        format!("stack {model:?} {subject:?} sp={start:#x} budget={constant}");
                    let c = run(
                        model,
                        "stack",
                        &code,
                        subject,
                        Program { sp: start, ..PLAIN },
                        u64::from(start),
                        &mut |_| constant,
                        &what,
                    );
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        add(&mut forced, c);
                    }
                }
            }
        }
    }
    assert!(forced.compiled_retired > 1_000, "{forced:?}");
    assert!(forced.helper_defers > 0, "{forced:?}");
    // A suffix that faulted.
    assert!(forced.suffix[3] > 0, "{forced:?}");
}

/// The real-mode lowering completes every instruction of an ordinary loop:
/// only the final HLT stays interpreted, and no block defers.
#[test]
fn ordinary_real_mode_loops_run_compiled() {
    for model in MODELS {
        for (name, code, setup) in programs() {
            if !matches!(name, "register" | "memory" | "loops") {
                continue;
            }
            let c = run(
                model,
                name,
                &code,
                Subject::Mode(MachineJitMode::Forced),
                setup,
                3,
                &mut |_| 1000,
                name,
            );
            assert_eq!(c.unconditional_defers, 0, "{name} {model:?}: {c:?}");
            assert_eq!(c.helper_defers, 0, "{name} {model:?}: {c:?}");
            assert!(c.compiled_retired >= 50, "{name} {model:?}: {c:?}");
        }
    }
}

/// Decision-34 §5 (J5b): a real-mode block holding DS, ES, FS and GS loads
/// takes the ordinary Direct walk, and its compiled unit lowers the loads
/// inline (`reload_real` on the 80386: base = selector << 4, the limit and
/// attributes kept; SDM Vol 3B §23.1.1): only the final HLT stays
/// interpreted, nothing defers, and the far-pointer forms retain their
/// context boundary (decision-34 §7).
#[test]
fn real_mode_segment_loads_run_compiled() {
    let boundary = MachineJitCounters::CHAIN_END_NAMES
        .iter()
        .position(|n| *n == "boundary")
        .unwrap();
    for model in MODELS {
        for (name, code, setup) in programs() {
            if name != "loads" {
                continue;
            }
            for a20_off in [false, true] {
                let setup = Program { a20_off, ..setup };
                let what = format!("{name} {model:?} a20_off={a20_off}");
                let c = run(
                    model,
                    name,
                    &code,
                    Subject::Mode(MachineJitMode::Forced),
                    setup,
                    3,
                    &mut |_| 1000,
                    &what,
                );
                assert_eq!(c.unconditional_defers, 0, "{what}: {c:?}");
                assert_eq!(c.helper_defers, 0, "{what}: {c:?}");
                assert!(c.chain_ends[boundary] >= 39, "{what}: {c:?}");
                assert!(c.compiled_retired >= 39 * 21, "{what}: {c:?}");
            }
        }
    }
}

/// The 80286 and the twenty-bit models run real-mode code interpreted.
#[test]
fn real_mode_on_the_80286_stays_interpreted() {
    let code = looped(40, |a| {
        a.inc(ax).unwrap();
        a.add(bx, ax).unwrap();
    });
    for model in [CpuModel::I80286, CpuModel::I8086] {
        let what = format!("{model:?}");
        let c = run(
            model,
            "register",
            &code,
            Subject::Mode(MachineJitMode::Forced),
            PLAIN,
            1,
            &mut |_| 1000,
            &what,
        );
        assert_eq!(c.compiled_retired, 0, "{what}: {c:?}");
        assert_eq!(c.entries, 0, "{what}: {c:?}");
    }
}

/// A store into the running block's next instruction stops the compiled
/// block after the store, so the patched instruction runs as patched; a
/// store into another block drops that block's unit.
#[test]
fn real_mode_stores_into_code_stop_the_block() {
    for model in MODELS {
        for (name, code, setup) in programs() {
            if !name.starts_with("smc") {
                continue;
            }
            let c = run(
                model,
                name,
                &code,
                Subject::Mode(MachineJitMode::Forced),
                setup,
                3,
                &mut |_| 1000,
                name,
            );
            assert!(c.compiled_retired > 0, "{name} {model:?}: {c:?}");
            if name == "smc-next" {
                assert!(c.stops > 0, "{name} {model:?}: {c:?}");
            }
        }
    }
}

/// Decision-34 §4: a real-mode unit is keyed and tagged at its bus address,
/// CS << 4 + IP. A store from another page that rewrites a compiled routine
/// (CS != 0) drops its unit, and two code segments that hold different
/// routines at the same IP get two units.
#[test]
fn real_mode_units_are_keyed_at_their_linear_address() {
    for model in MODELS {
        for chain_off in [false, true] {
            for (name, code, setup) in programs() {
                if !matches!(name, "smc-far" | "two-bases") {
                    continue;
                }
                let what = format!("{name} {model:?} chain_off={chain_off}");
                let c = run(
                    model,
                    name,
                    &code,
                    Subject::Mode(MachineJitMode::Forced),
                    Program { chain_off, ..setup },
                    3,
                    &mut |_| 1000,
                    &what,
                );
                assert!(c.compiled_retired > 0, "{what}: {c:?}");
                assert!(c.compiled >= 2, "{what}: {c:?}");
            }
        }
    }
}

/// xj-to9.106: once the loader's one rewrite of its page is a window of
/// retired instructions old, the page leaves the one-instruction lowering,
/// and the compiled blocks of its code equal the interpreter in lockstep:
/// Forced, Delayed and background tier-up, chains on and off, and with the
/// page rewriting itself every iteration.
#[test]
fn real_mode_loader_rewrite_expires_in_lockstep() {
    for model in MODELS {
        for subject in [
            Subject::Mode(MachineJitMode::Forced),
            Subject::Mode(MachineJitMode::Delayed(3)),
            Subject::Background(1),
        ] {
            for (chain_off, every) in [(false, false), (true, false), (false, true)] {
                if every && subject != Subject::Mode(MachineJitMode::Forced) {
                    continue;
                }
                let what =
                    format!("loader {model:?} {subject:?} chain_off={chain_off} every={every}");
                // A background worker is drained every eighth call, so its
                // requests are published within the program whatever the
                // host's compile latency; between, they land when they do.
                let backend = JitBackend::new();
                let idle = backend.tier_up_handle();
                let background = matches!(subject, Subject::Background(_));
                let c = run_backend(
                    backend,
                    model,
                    "loader",
                    &loader_with(3000, every),
                    subject,
                    Program { chain_off, ..PLAIN },
                    7,
                    &mut |call| {
                        if background && call % 8 == 1 {
                            idle.wait_idle();
                        }
                        if call % 2 == 0 {
                            1000
                        } else {
                            997
                        }
                    },
                    &what,
                );
                // Past the window, the loop's blocks compile again; a page
                // that keeps rewriting itself stays retained.
                if !every {
                    assert!(c.compiled_retired > 5_000, "{what}: {c:?}");
                }
            }
        }
    }
}

/// xj-to9.106: the loader's code that compiled blocks leave interpreted
/// (strings, INT, IRET, far transfers; since J5b its segment loads compile,
/// decision-34 §5) keeps its multi-instruction walks: past the window of
/// its one rewrite, no turn of the Direct state is a one-instruction
/// Checked block, and the interpreted turns retire more than one
/// instruction each. Background tier-up, as in production.
#[test]
fn real_mode_loader_mix_keeps_multi_instruction_turns() {
    for model in MODELS {
        let backend = JitBackend::new();
        let idle = backend.tier_up_handle();
        let (vm, mut cpu) = machine_backend(
            backend,
            model,
            &loader(6000),
            Subject::Background(50),
            PLAIN,
            3,
        );
        // The rewrite, then a window: 1 << 16 retired.
        let warm = cpu.run_steps(&vm, 120_000, StepOptions::default()).unwrap();
        assert!(answer(&mut cpu, warm.stop()), "{model:?}: {warm:?}");
        let compiled_before = cpu.machine_jit_counters_for_test().compiled_retired;
        cpu.enable_segment_census_for_test();
        let mut calls = 0;
        loop {
            // The worker is drained before each call: the share compiled
            // below is the publications', not the host's compile latency.
            idle.wait_idle();
            let run = cpu.run_steps(&vm, 20_000, StepOptions::default()).unwrap();
            if !answer(&mut cpu, run.stop()) {
                assert!(
                    matches!(run.stop(), StepStop::Exit(Exit::Hlt)),
                    "{model:?}: {run:?}"
                );
                break;
            }
            calls += 1;
            assert!(calls < 1000, "{model:?}");
        }
        let census = cpu.segment_census_for_test().expect("a compiling run");
        let (mut turns, mut retired) = (0, 0);
        for (row, &(t, r)) in &census.rows {
            assert!(
                !(row.regime == "real" && row.walk.contains("checked")),
                "{model:?}: {row:?} {t} turns"
            );
            // A one-instruction interpreted turn is a singleton the
            // compiled blocks leave interpreted (INT, IRET, a far transfer,
            // HLT), never a block of the one-instruction lowering.
            assert!(
                row.icount != "1" || row.walk.starts_with("singleton"),
                "{model:?}: {row:?} {t} turns"
            );
            turns += t;
            retired += r;
        }
        assert!(turns > 5_000, "{model:?}: {turns} turns");
        // The multi-instruction blocks between them, segment loads
        // included since J5b, run compiled: with the page stuck in the
        // one-instruction lowering, every instruction would be a turn of
        // its own.
        let compiled = cpu.machine_jit_counters_for_test().compiled_retired - compiled_before;
        assert!(
            compiled > 4 * retired,
            "{model:?}: {compiled} compiled, {retired} retired in {turns} turns"
        );
    }
}

/// xj-to9.106: the segment census counts the self-modified page hint. The
/// loader's one rewrite retains its page once, from a drop the dispatcher
/// counts, and a window releases it; a page whose own code rewrites an
/// instruction it runs every iteration keeps refreshing its stamp and is
/// never released. Each run is checked against the interpreter in lockstep
/// by `real_mode_loader_rewrite_expires_in_lockstep` and the sweep.
#[test]
fn real_mode_rewrites_are_counted_by_the_census() {
    for model in MODELS {
        for every in [false, true] {
            let what = format!("{model:?} every={every}");
            let code = loader_with(3000, every);
            let (vm, mut cpu) = machine(model, &code, Subject::Background(50), PLAIN, 3);
            cpu.enable_segment_census_for_test();
            let mut calls = 0;
            loop {
                let run = cpu.run_steps(&vm, 20_000, StepOptions::default()).unwrap();
                if !answer(&mut cpu, run.stop()) {
                    assert!(
                        matches!(run.stop(), StepStop::Exit(Exit::Hlt)),
                        "{what}: {run:?}"
                    );
                    break;
                }
                calls += 1;
                assert!(calls < 1000, "{what}");
            }
            let smc = cpu.segment_census_for_test().expect("a compiling run").smc;
            assert!(smc.inserted >= 1, "{what}: {smc:?}");
            assert_eq!(smc.evicted, 0, "{what}: {smc:?}");
            assert!(
                smc.drops_dispatched + smc.drops_published >= 1,
                "{what}: {smc:?}"
            );
            if every {
                assert!(smc.refreshed > 1000, "{what}: {smc:?}");
                assert_eq!(smc.released, 0, "{what}: {smc:?}");
            } else {
                assert_eq!(smc.released, 1, "{what}: {smc:?}");
                assert_eq!(smc.reretained, 0, "{what}: {smc:?}");
            }
        }
    }
}

#[test]
fn leave_retires_compiled_on_the_ordinary_direct_walk() {
    let code = looped(16, |a| {
        a.push(bp).unwrap();
        a.mov(bp, sp).unwrap();
        a.leave().unwrap();
    });
    for model in MODELS {
        for budget in 1..=12 {
            let c = run(
                model,
                "leave",
                &code,
                Subject::Mode(MachineJitMode::Forced),
                PLAIN,
                3,
                &mut |_| budget,
                "leave",
            );
            if budget >= 6 {
                assert!(c.compiled_retired >= 40, "{model:?} budget={budget}: {c:?}");
            }
        }
    }
}

/// One device transfer the guest made, as the device saw it, or an MMIO
/// exit the embedder answered.
#[derive(Debug, PartialEq, Eq)]
enum Seen {
    Device { address: u64, size: u8, write: bool },
    Exit { address: u64, size: u8, write: bool },
}

/// Serves every third read and every write; the others fall back to an
/// exit the embedder answers (`answer`). A read's value depends on its
/// address alone, so equal addresses compare equal.
#[derive(Default)]
struct Bus(Vec<Seen>);

impl x86jit_core::DeviceIo for Bus {
    fn access(
        &mut self,
        q: &x86jit_core::DeviceRequest,
        _: &mut x86jit_core::DeviceContext<'_>,
    ) -> x86jit_core::DeviceResult {
        let write = q.direction == x86jit_core::DeviceDirection::Write;
        self.0.push(Seen::Device {
            address: q.address,
            size: q.size,
            write,
        });
        if write || self.0.len().is_multiple_of(3) {
            x86jit_core::DeviceResult::Handled(q.address ^ 0x5a5a_a5a5)
        } else {
            x86jit_core::DeviceResult::Fallback
        }
    }
}

/// A string instruction of [`a_deferred_string_keeps_its_device_ledger_on_either_walk`]:
/// its bytes (prefixes and opcode), its first SI and DI (offsets into the
/// device page from `DS`), its element size and whether it writes.
struct Case {
    name: &'static str,
    bytes: &'static [u8],
    si: u16,
    di: u16,
    size: u8,
    writes: bool,
}

/// xj-to9.146: a string whose two operands are device transfers, on a page
/// the interpreter keeps on its one-instruction walk (a store into it, the
/// Checked singleton) while compiled code, once the store is a window of
/// retired instructions old (`SMC_PAGE_WINDOW`), defers the string from a
/// chained block into the Shared walk. Both walks keep the transfer the
/// embedder answered first in the retry ledger while the second one exits
/// (decision-16 §3), under the same key, and neither repeats or reorders a
/// transfer: per element the source (DS:SI) and then the destination
/// (ES:DI), each once (SDM Vol 2A §3.2 CMPS Operation, temp := SRC1 - SRC2;
/// Vol 2B §4.3 MOVS Operation; Vol 2B REP pp. 4-563–4-564: an interrupted
/// repeat resumes at the current element). Budgets from one step, with and
/// without a device that serves some transfers in process, chains on and
/// off, against the reference interpreter.
#[test]
fn a_deferred_string_keeps_its_device_ledger_on_either_walk() {
    let cases = [
        Case {
            name: "repe cmpsb",
            bytes: &[0xf3, 0xa6],
            si: 0x3010,
            di: 0x3010,
            size: 1,
            writes: false,
        },
        Case {
            name: "repne a32 cmpsw",
            bytes: &[0xf2, 0x67, 0xa7],
            si: 0x3800,
            di: 0x3004,
            size: 2,
            writes: false,
        },
        Case {
            name: "rep movsb",
            bytes: &[0xf3, 0xa4],
            si: 0x3100,
            di: 0x3200,
            size: 1,
            writes: true,
        },
    ];
    const PASSES: u16 = 4;
    const COUNT: u16 = 3;
    for Case {
        name,
        bytes: string,
        si: si_start,
        di: di_start,
        size,
        writes,
    } in cases
    {
        let mut code = asm(|a| {
            let mut outer = a.create_label();
            let mut inner = a.create_label();
            // At 0000h: BA imm16. Rewriting its immediate with the same
            // value is a store into code: the interpreter keeps the page.
            a.mov(dx, 2u32).unwrap();
            a.mov(word_ptr(1).cs(), 2u32).unwrap();
            // Retire past the window, so compiled code takes the page again.
            a.set_label(&mut outer).unwrap();
            a.mov(cx, 0x8010u32).unwrap();
            a.set_label(&mut inner).unwrap();
            a.loop_(inner).unwrap();
            a.dec(dx).unwrap();
            a.jne(outer).unwrap();
            a.mov(bp, u32::from(PASSES)).unwrap();
            a.jmp(0x100).unwrap();
        });
        code.resize(0x100, 0x90);
        // At 0100h: the indices and count; the string; DEC BP; JNZ 0100h; HLT.
        // MOV ESI, MOV EDI and MOV ECX: an A32 string takes all 32 bits.
        code.extend([0x66, 0xbe]);
        code.extend(u32::from(si_start).to_le_bytes());
        code.extend([0x66, 0xbf]);
        code.extend(u32::from(di_start).to_le_bytes());
        code.extend([0x66, 0xb9]);
        code.extend(u32::from(COUNT).to_le_bytes());
        code.extend(string);
        let back = 0x100i32 - (code.len() as i32 + 3);
        code.extend([0x4d, 0x75, back as u8, 0xf4]);
        // The transfers the program makes, in order: per element the source,
        // then the destination.
        let mut expected = Vec::new();
        for _ in 0..PASSES {
            for e in 0..u64::from(COUNT) {
                let step = e * u64::from(size);
                let source = (u64::from(DS) << 4) + u64::from(si_start) + step;
                let destination = (u64::from(DS) << 4) + u64::from(di_start) + step;
                expected.push((source, false));
                expected.push((destination, writes));
            }
        }
        for model in MODELS {
            for device in [false, true] {
                for chain_off in [false, true] {
                    for budget in [1, 2, 3, 5, 8] {
                        let what = format!(
                            "{name} {model:?} device={device} chain_off={chain_off} \
                             budget={budget}"
                        );
                        let setup = Program { chain_off, ..PLAIN };
                        let (mut bvm, mut b) =
                            machine(model, &code, Subject::Mode(MachineJitMode::Off), setup, 1);
                        bvm.set_reference_mode_for_test(true);
                        let (mut avm, mut a) = machine(
                            model,
                            &code,
                            Subject::Mode(MachineJitMode::Forced),
                            setup,
                            1,
                        );
                        b.cpu.flags.df = false;
                        a.cpu.flags.df = false;
                        if device {
                            let range = x86jit_core::DeviceRange::Mmio(MMIO..MMIO + 0x1000);
                            avm.register_device_range(range.clone()).unwrap();
                            bvm.register_device_range(range).unwrap();
                        }
                        let (mut ad, mut bd) = (Bus::default(), Bus::default());
                        let mut ended = false;
                        for call in 0..2000 {
                            let slice = if call == 0 { 70_000 } else { budget };
                            let options = StepOptions::default();
                            let (ar, br) = if device {
                                (
                                    a.run_steps_with_devices(&avm, slice, options, Some(&mut ad))
                                        .unwrap()
                                        .into_run(),
                                    b.run_steps_with_devices(&bvm, slice, options, Some(&mut bd))
                                        .unwrap()
                                        .into_run(),
                                )
                            } else {
                                (
                                    a.run_steps(&avm, slice, options).unwrap(),
                                    b.run_steps(&bvm, slice, options).unwrap(),
                                )
                            };
                            let at = format!("{what} call {call}");
                            assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{at}");
                            same(&a, &b, &at);
                            for (stop, seen) in [(ar.stop(), &mut ad.0), (br.stop(), &mut bd.0)] {
                                if let StepStop::Exit(
                                    Exit::MmioRead { addr, size, .. }
                                    | Exit::MmioWrite { addr, size, .. },
                                ) = stop
                                {
                                    seen.push(Seen::Exit {
                                        address: *addr,
                                        size: *size,
                                        write: matches!(
                                            stop,
                                            StepStop::Exit(Exit::MmioWrite { .. })
                                        ),
                                    });
                                }
                            }
                            assert_eq!(ad.0, bd.0, "{at}: transfers");
                            let go = answer(&mut a, ar.stop());
                            answer(&mut b, br.stop());
                            same(&a, &b, &at);
                            if !go {
                                assert!(matches!(br.stop(), StepStop::Exit(Exit::Hlt)), "{at}");
                                ended = true;
                                break;
                            }
                        }
                        assert!(ended, "{what}: the program ends");
                        // Each transfer reaches the device or the embedder once:
                        // a fallback's exit follows its device call directly.
                        let mut made = Vec::new();
                        for seen in &bd.0 {
                            match *seen {
                                Seen::Device {
                                    address,
                                    size: s,
                                    write,
                                } => {
                                    assert_eq!(s, size, "{what}");
                                    made.push((address, write));
                                }
                                Seen::Exit {
                                    address,
                                    size: s,
                                    write,
                                } => {
                                    assert_eq!(s, size, "{what}");
                                    if !device {
                                        made.push((address, write));
                                    } else {
                                        assert_eq!(made.last(), Some(&(address, write)), "{what}");
                                    }
                                }
                            }
                        }
                        assert_eq!(made, expected, "{what}: transfer order");
                        if !chain_off && budget >= 4 {
                            let c = a.machine_jit_counters_for_test();
                            assert!(c.compiled_retired > 0, "{what}: {c:?}");
                        }
                    }
                }
            }
        }
    }
}
