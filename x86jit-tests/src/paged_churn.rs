//! A paged ring-0 loop that turns the functional TLB over (xj-to9.70), shared by
//! the relift witness (`tests/legacy/legacy_relift_diag.rs`) and the
//! `machine32_paged_churn` measurement. It reproduces the shape of a
//! protected-mode operating system's paged kernel phases: about two dozen
//! block entries per iteration that read 20 data pages of a 4 MiB sweep, more
//! pages than the 256-entry TLB holds, so fills keep replacing the entries the
//! loop's own code was fetched through; an INVLPG of a data page; an
//! equal-value CR3 reload, which flushes the TLB; CR0.TS set
//! before a V86 entry and cleared by CLTS after the exit (FPU ownership); an
//! IRETD into a short V86 body whose IN traps to a ring-0 #GP monitor; and a
//! second flat data selector, so the loop runs under several context stamps.
//!
//! The rotating variants (`setup_with(.., ROTATE)` and `ROTATE_MANY`,
//! xj-to9.75) also model the data-segment reloads of an operating system's
//! 16-bit and V86 transitions: each iteration first loads DS, ES, FS and GS
//! from a table of 32 or 128 entries, DS with one of four flat aliases, ES
//! with a flat alias or a byte-granular data segment, FS and GS with the
//! null selector, a flat alias or a non-flat data segment. The same kernel
//! code then runs under that many data segment sets, Flat32 while ES is flat
//! and Segmented while it is not. `ROTATE` keeps under 64 distinct Segmented
//! stamps; `ROTATE_MANY` (five non-flat ES of eight) cycles through about
//! 240, more than the 64 paged identities retained, so they are evicted.
//!
//! Layout (identity-mapped, every page user/writable): GDT at 500h, IDT at
//! 800h, ring-0 stack below 9000h, TSS at 5000h, kernel code at 10000h, V86
//! code at 20000h (CS 2000h), the #GP monitor at 30000h, V86 data and stack at
//! 40000h (DS = SS = 4000h), page directory 1000h, tables 2000h-3fffh, the
//! selector table at 7100h, and the sweep at 100000h-4fffffh.
use x86jit_core::legacy::{SegmentCache, SystemSegment};
use x86jit_core::{CpuModel, CpuState, Prot, RegionKind, Vcpu, Vm, VmConfig};

/// Guest memory: 8 MiB of RAM, all mapped through two page tables.
pub const MEMORY: u64 = 0x80_0000;
/// The kernel loop's entry point.
pub const KERNEL: u32 = 0x10000;
const V86_CS: u16 = 0x2000;
const MONITOR: u32 = 0x30000;
const V86_DS: u16 = 0x4000;
/// The V86 body's counter word (DS:100h), 3 per iteration.
pub const V86_COUNTER: u64 = 0x40100;
/// The monitor's exit count, one per iteration.
pub const MONITOR_COUNTER: u64 = 0x6000;
const SWEEP: u32 = 0x10_0000;
const SWEEP_END: u32 = 0x50_0000;
/// Data pages each iteration reads, one block each.
pub const READS: u32 = 20;
const STACK: u32 = 0x9000;
/// The rotating variants' selector table: entries of DS, ES, FS and GS, one
/// word each.
const TABLE: u32 = 0x7100;
/// `setup_with` without rotation.
pub const FIXED: u32 = 0;
/// `setup_with` rotating through 32 data segment sets.
pub const ROTATE: u32 = 32;
/// `setup_with` rotating through 128 data segment sets.
pub const ROTATE_MANY: u32 = 128;

/// Entry `i` of a table of `rotations`: DS, ES, FS, GS. 10h, 18h, 28h and
/// 30h are flat data; 38h, 48h, 50h, 58h and 60h byte-granular 32-bit data
/// segments at 7800h, 7900h, 7A00h, 7B00h and 7C00h, 40h a 16-bit one at
/// 7C00h; 0 is the null selector, which FS and GS may hold.
fn rotation(i: u32, rotations: u32) -> [u16; 4] {
    const DS: [u16; 4] = [0x10, 0x18, 0x28, 0x30];
    const ES: [u16; 8] = [0x10, 0x18, 0x28, 0x38, 0x48, 0x50, 0x58, 0x60];
    const FS_GS: [u16; 4] = [0, 0x10, 0x38, 0x40];
    let i = i as usize;
    if rotations == ROTATE_MANY {
        return [
            DS[i % 4],
            ES[(i / 4) % 8],
            FS_GS[(i / 32) % 4],
            FS_GS[(i / 2) % 4],
        ];
    }
    [
        DS[i % 4],
        ES[(i / 4) % 4],
        FS_GS[(i / 16) % 2 + 2 * (i % 2)],
        FS_GS[(i / 2) % 4],
    ]
}

/// The kernel loop: `iterations` in EDI; HLT at ring 0 when done.
fn kernel(rotations: u32) -> Vec<u8> {
    use iced_x86::code_asm::*;
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    let mut swept = a.create_label();
    a.set_label(&mut top).unwrap();
    if rotations != FIXED {
        // This iteration's data segments, DS last: the table is read
        // through the flat DS the monitor loaded.
        a.mov(eax, edi).unwrap();
        a.and(eax, (rotations - 1) as i32).unwrap();
        for (k, segment) in [(1, es), (2, fs), (3, gs)] {
            a.movzx(ecx, word_ptr(eax * 8 + (TABLE + 2 * k) as i32))
                .unwrap();
            a.mov(segment, ecx).unwrap();
        }
        a.movzx(ecx, word_ptr(eax * 8 + TABLE as i32)).unwrap();
        a.mov(ds, ecx).unwrap();
    }
    for k in 0..READS {
        // One block per data page: read it, fold it in, end the block.
        let mut next = a.create_label();
        a.add(ebp, dword_ptr(esi + (k * 0x1000) as i32)).unwrap();
        a.inc(ebx).unwrap();
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
    }
    // INVLPG the first page this iteration read (Intel486 PRM §26 INVLPG).
    a.invlpg(dword_ptr(esi)).unwrap();
    a.add(esi, (READS * 0x1000) as i32).unwrap();
    a.cmp(esi, SWEEP_END as i32).unwrap();
    a.jb(swept).unwrap();
    a.mov(esi, SWEEP).unwrap();
    a.set_label(&mut swept).unwrap();
    // Two blocks under a second flat data selector (another context stamp).
    let mut alias = a.create_label();
    a.mov(eax, 0x18u32).unwrap();
    a.mov(ds, eax).unwrap();
    a.add(ebp, dword_ptr(0x7000)).unwrap();
    a.jmp(alias).unwrap();
    a.set_label(&mut alias).unwrap();
    a.mov(eax, 0x10u32).unwrap();
    a.mov(ds, eax).unwrap();
    // CR0.TS before the V86 entry (SDM Vol 3A §2.5: TS gates ESC and WAIT).
    a.mov(eax, cr0).unwrap();
    a.or(eax, 8).unwrap();
    a.mov(cr0, eax).unwrap();
    // IRETD at CPL 0 with EFLAGS.VM set returns to V86 and pops ES, DS, FS
    // and GS as well (SDM Vol 2A IRET p. 3-490,
    // RETURN-TO-VIRTUAL-8086-MODE).
    a.push(0).unwrap(); // GS
    a.push(0).unwrap(); // FS
    a.push(u32::from(V86_DS)).unwrap(); // DS
    a.push(u32::from(V86_DS)).unwrap(); // ES
    a.push(u32::from(V86_DS)).unwrap(); // SS
    a.push(0xfffe).unwrap(); // SP
    a.push(0x2_0002).unwrap(); // EFLAGS: VM, IOPL 0, IF clear
    a.push(u32::from(V86_CS)).unwrap(); // CS
    a.push(0).unwrap(); // IP
    a.iretd().unwrap();
    // The monitor returns here at CPL 0 with DS = ES = 10h.
    a.clts().unwrap();
    // Reload CR3 with its own value, the classic way to flush the TLB
    // (80386 PRM §5.2.5 p. 5-11: a load flushes even when equal).
    a.mov(eax, cr3).unwrap();
    a.mov(cr3, eax).unwrap();
    a.dec(edi).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(u64::from(KERNEL)).unwrap()
}

/// The return point after the V86 round trip: the CLTS after the IRETD.
fn kernel_back(code: &[u8]) -> u32 {
    // CLTS (0F 06) is the only one in the loop.
    let at = code
        .windows(2)
        .position(|w| w == [0x0f, 0x06])
        .expect("CLTS");
    KERNEL + at as u32
}

fn v86() -> Vec<u8> {
    use iced_x86::code_asm::*;
    let mut a = CodeAssembler::new(16).unwrap();
    a.mov(ax, word_ptr(0x100)).unwrap();
    a.add(ax, 3).unwrap();
    a.mov(word_ptr(0x100), ax).unwrap();
    a.inc(dx).unwrap();
    // IN is not IOPL-sensitive in V86; the TSS's I/O map base lies past its
    // limit, so every port faults with #GP(0) (SDM Vol 3B §§23.2.7, 23.2.8.1).
    a.in_(al, 0x80).unwrap();
    a.hlt().unwrap();
    a.assemble(0).unwrap()
}

/// The #GP monitor: count the exit, drop the error code and the V86 frame
/// (SDM Vol 3B §23.3.1.1, Figure 23-4: EIP, CS, EFLAGS, ESP, SS, ES, DS, FS
/// and GS), load the kernel's data segments, which the exit cleared, and
/// continue the kernel loop.
fn monitor(back: u32) -> Vec<u8> {
    use iced_x86::code_asm::*;
    let mut a = CodeAssembler::new(32).unwrap();
    a.mov(eax, 0x10u32).unwrap();
    a.mov(ds, eax).unwrap();
    a.mov(es, eax).unwrap();
    a.inc(dword_ptr(MONITOR_COUNTER as u32)).unwrap();
    a.add(esp, 40).unwrap();
    a.mov(eax, back).unwrap();
    a.jmp(eax).unwrap();
    a.assemble(u64::from(MONITOR)).unwrap()
}

/// A VM and a vCPU at the kernel loop's entry, ring 0, paged, for `model`.
pub fn setup(model: CpuModel, iterations: u32) -> (Vm, Vcpu) {
    setup_with(model, iterations, FIXED)
}

/// `setup` (`FIXED`), or a rotating variant (`ROTATE`, `ROTATE_MANY`), which
/// loads DS, ES, FS and GS from the selector table at the top of each
/// iteration.
pub fn setup_with(model: CpuModel, iterations: u32, rotations: u32) -> (Vm, Vcpu) {
    assert!(matches!(rotations, FIXED | ROTATE | ROTATE_MANY));
    let mut vm = Vm::new(VmConfig::flat(MEMORY));
    vm.set_cpu_model(model);
    vm.map(0, MEMORY as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    let code = kernel(rotations);
    vm.write_bytes(u64::from(KERNEL), &code).unwrap();
    vm.write_bytes(u64::from(V86_CS) << 4, &v86()).unwrap();
    vm.write_bytes(u64::from(MONITOR), &monitor(kernel_back(&code)))
        .unwrap();
    // GDT (SDM Vol 3A §3.4.5): 8 flat ring-0 code, 10h, 18h, 28h and 30h
    // flat data, 20h the busy 32-bit TSS at 5000h, 38h data at 7800h (limit
    // 7FFh, B set, G clear), 40h data at 7C00h (limit 3FFh, B clear), 48h,
    // 50h, 58h and 60h data at 7900h, 7A00h, 7B00h and 7C00h (B set).
    vm.write_bytes(0x508, &0x00cf_9b00_0000_ffffu64.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x510, &0x00cf_9300_0000_ffffu64.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x518, &0x00cf_9300_0000_ffffu64.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x520, &0x0000_8b00_5000_0067u64.to_le_bytes())
        .unwrap();
    for (at, descriptor) in [
        (0x528, 0x00cf_9300_0000_ffffu64),
        (0x530, 0x00cf_9300_0000_ffff),
        (0x538, 0x0040_9300_7800_07ff),
        (0x540, 0x0000_9300_7c00_03ff),
        (0x548, 0x0040_9300_7900_06ff),
        (0x550, 0x0040_9300_7a00_05ff),
        (0x558, 0x0040_9300_7b00_04ff),
        (0x560, 0x0040_9300_7c00_03ff),
    ] {
        vm.write_bytes(at, &descriptor.to_le_bytes()).unwrap();
    }
    let table: Vec<u8> = (0..rotations)
        .flat_map(|i| rotation(i, rotations))
        .flat_map(u16::to_le_bytes)
        .collect();
    vm.write_bytes(u64::from(TABLE), &table).unwrap();
    // IDT vector 13: 32-bit interrupt gate, DPL 0, to 8:MONITOR.
    let gate =
        u64::from(MONITOR & 0xffff) | (8 << 16) | (0x8e00 << 32) | (u64::from(MONITOR >> 16) << 48);
    vm.write_bytes(0x800 + 13 * 8, &gate.to_le_bytes()).unwrap();
    // TSS: ESP0, SS0 = 10h, I/O map base past the limit.
    vm.write_bytes(0x5004, &STACK.to_le_bytes()).unwrap();
    vm.write_bytes(0x5008, &0x10u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x5066, &0x68u16.to_le_bytes()).unwrap();
    // 80386 PRM §5.2 pp. 5-7-11: two tables identity-map 8 MiB, present,
    // writable, user.
    for table in 0..2u32 {
        vm.write_bytes(
            0x1000 + 4 * u64::from(table),
            &((0x2000 + 0x1000 * table) | 7).to_le_bytes(),
        )
        .unwrap();
    }
    let mut entries = Vec::with_capacity(8 * 1024);
    for page in 0..(MEMORY >> 12) as u32 {
        entries.extend(((page << 12) | 7).to_le_bytes());
    }
    vm.write_bytes(0x2000, &entries).unwrap();
    // Distinct sweep values, so the sum checks every read.
    let mut sweep = Vec::with_capacity((SWEEP_END - SWEEP) as usize / 0x1000 * 4);
    for page in 0..(SWEEP_END - SWEEP) / 0x1000 {
        sweep.extend(page.to_le_bytes());
    }
    for (i, word) in sweep.chunks(4).enumerate() {
        vm.write_bytes(u64::from(SWEEP) + 0x1000 * i as u64, word)
            .unwrap();
    }
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 0x8000_0011;
    cpu.cpu.legacy.cr3 = 0x1000;
    cpu.cpu.legacy.cpl = 0;
    cpu.cpu.cs = 8;
    cpu.cpu.ds = 0x10;
    cpu.cpu.es = 0x10;
    cpu.cpu.ss = 0x10;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        *cache = SegmentCache {
            base: 0,
            limit: u32::MAX,
            attributes: (if i == 0 { 0x9b } else { 0x93 }) | 0x4000 | 0x8000,
            ..Default::default()
        };
    }
    // FS and GS hold the null selector, as the monitor leaves them.
    for i in [4, 5] {
        cpu.cpu.legacy.segments[i] = SegmentCache {
            unusable: 1,
            ..Default::default()
        };
    }
    cpu.cpu.legacy.gdtr.base = 0x500;
    cpu.cpu.legacy.gdtr.limit = 0x67;
    cpu.cpu.legacy.idtr.base = 0x800;
    cpu.cpu.legacy.idtr.limit = 0x7ff;
    cpu.cpu.legacy.tr = SystemSegment {
        selector: 0x20,
        cache: SegmentCache {
            base: 0x5000,
            limit: 0x67,
            attributes: 0x8b,
            ..Default::default()
        },
        ..Default::default()
    };
    cpu.set_a20_enabled(true);
    let state: &mut CpuState = &mut cpu.cpu;
    state.rip = u64::from(KERNEL);
    state.gpr[4] = u64::from(STACK);
    state.gpr[6] = u64::from(SWEEP);
    state.gpr[7] = u64::from(iterations);
    (vm, cpu)
}

/// Guest instructions retired by `iterations` and the final HLT: per
/// iteration 3 per read block, then INVLPG, ADD, CMP, Jcc (and MOV at the
/// wrap), 4 + 2 under the alias selector, 3 for TS, 9 PUSH and the IRETD, 4
/// in V86 (the faulting IN retires none), 7 in the monitor, CLTS, 2 for the
/// CR3 reload, DEC, JNZ.
pub fn expected_retired(iterations: u32) -> u64 {
    expected_retired_with(iterations, FIXED)
}

/// `expected_retired` of `setup_with`: a rotating variant adds 10 per
/// iteration (MOV, AND, then a MOVZX and a segment load for each of ES, FS,
/// GS and DS).
pub fn expected_retired_with(iterations: u32, rotations: u32) -> u64 {
    let rotate = if rotations == FIXED { 0 } else { 10 };
    let per = 3 * u64::from(READS) + 4 + 6 + 3 + 10 + 4 + 7 + 5 + rotate;
    let pages = (SWEEP_END - SWEEP) / 0x1000;
    let mut start = 0;
    let mut wraps = 0;
    for _ in 0..iterations {
        start += READS;
        if start >= pages {
            start = 0;
            wraps += 1;
        }
    }
    per * u64::from(iterations) + wraps + 1
}

/// The EBP sum after `iterations`: every read adds its page's index.
pub fn expected_sum(iterations: u32) -> u32 {
    let pages = (SWEEP_END - SWEEP) / 0x1000;
    let mut start = 0;
    let mut sum = 0u32;
    for _ in 0..iterations {
        for k in 0..READS {
            // Pages past the sweep hold zero.
            if start + k < pages {
                sum = sum.wrapping_add(start + k);
            }
        }
        start += READS;
        if start >= pages {
            start = 0;
        }
    }
    sum
}

/// The wide variant (xj-to9.75): a flat ring-0 loop of `blocks` blocks
/// (ADD EBP,EBX; INC EBX; JMP to the next), then a CR3 load from a table of
/// `directories` page directories that all map the same identity tables,
/// as a kernel entered from many processes runs the same code under each
/// address space. Its working set is `blocks` code blocks under
/// `directories` CR3 values. Directories at 8000h + 1000h k, the CR3 table
/// at 7000h, the stack below 80000h, the code at 100000h.
pub fn setup_wide(model: CpuModel, iterations: u32, blocks: u32, directories: u32) -> (Vm, Vcpu) {
    setup_blocks(model, iterations, blocks, 3, directories)
}

/// Cyclic paged blocks of `instructions` alternating ADD/INC operations,
/// ending in a jump. The iteration ends with the wide variant's six steps.
pub fn setup_blocks(
    model: CpuModel,
    iterations: u32,
    blocks: u32,
    instructions: u32,
    directories: u32,
) -> (Vm, Vcpu) {
    setup_block_loop(model, iterations, blocks, instructions, directories, true)
}

/// The unpaged version of `setup_blocks`.
pub fn setup_unpaged_blocks(
    model: CpuModel,
    iterations: u32,
    blocks: u32,
    instructions: u32,
) -> (Vm, Vcpu) {
    setup_block_loop(model, iterations, blocks, instructions, 1, false)
}

fn setup_block_loop(
    model: CpuModel,
    iterations: u32,
    blocks: u32,
    instructions: u32,
    directories: u32,
    paged: bool,
) -> (Vm, Vcpu) {
    assert!((3..=32).contains(&instructions));
    use iced_x86::code_asm::*;
    assert!(directories.is_power_of_two() && directories <= 32);
    let (vm, mut cpu) = flat_ring0(model, directories);
    if !paged {
        cpu.cpu.legacy.cr0 &= 0x7fff_ffff;
    }
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    for _ in 0..blocks {
        let mut next = a.create_label();
        for i in 0..instructions - 1 {
            if i % 2 == 0 {
                a.add(ebp, ebx).unwrap();
            } else {
                a.inc(ebx).unwrap();
            }
        }
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
    }
    if paged {
        // 80386 PRM §5.2.5 p. 5-11: the load flushes the TLB.
        a.mov(eax, edi).unwrap();
        a.and(eax, (directories - 1) as i32).unwrap();
        a.mov(eax, dword_ptr(eax * 4 + 0x7000)).unwrap();
        a.mov(cr3, eax).unwrap();
    } else {
        for _ in 0..4 {
            a.nop().unwrap();
        }
    }
    a.dec(edi).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    let code = a.assemble(0x10_0000).unwrap();
    vm.write_bytes(0x10_0000, &code).unwrap();
    cpu.cpu.rip = 0x10_0000;
    cpu.cpu.gpr[7] = u64::from(iterations);
    (vm, cpu)
}

// A VM of `MEMORY` bytes of RAM, `directories` page directories at 8000h +
// 1000h k that all name the same two tables, which identity-map 8 MiB,
// present, writable, user, and their CR3 values at 7000h; and a vCPU at
// ring 0 under the first, flat CS, DS, ES and SS, the stack below 80000h.
fn flat_ring0(model: CpuModel, directories: u32) -> (Vm, Vcpu) {
    let mut vm = Vm::new(VmConfig::flat(MEMORY));
    vm.set_cpu_model(model);
    vm.map(0, MEMORY as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    // 80386 PRM §5.2 pp. 5-7-11: each directory names the same two tables,
    // which identity-map 8 MiB, present, writable, user.
    let mut entries = Vec::with_capacity(8 * 1024);
    for page in 0..(MEMORY >> 12) as u32 {
        entries.extend(((page << 12) | 7).to_le_bytes());
    }
    vm.write_bytes(0x2000, &entries).unwrap();
    for k in 0..directories {
        let directory = 0x8000 + 0x1000 * k;
        for table in 0..2u32 {
            vm.write_bytes(
                u64::from(directory + 4 * table),
                &((0x2000 + 0x1000 * table) | 7).to_le_bytes(),
            )
            .unwrap();
        }
        vm.write_bytes(u64::from(0x7000 + 4 * k), &directory.to_le_bytes())
            .unwrap();
    }
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 0x8000_0011;
    cpu.cpu.legacy.cr3 = 0x8000;
    cpu.cpu.legacy.cpl = 0;
    cpu.cpu.cs = 8;
    cpu.cpu.ds = 0x10;
    cpu.cpu.es = 0x10;
    cpu.cpu.ss = 0x10;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        *cache = SegmentCache {
            base: 0,
            limit: u32::MAX,
            attributes: (if i == 0 { 0x9b } else { 0x93 }) | 0x4000 | 0x8000,
            ..Default::default()
        };
    }
    cpu.set_a20_enabled(true);
    cpu.cpu.gpr[4] = 0x8_0000;
    (vm, cpu)
}

// Bytes of each code page the store and context variants fill with blocks
// before the JMP to the next page; the store variant's data words follow.
const PAGE_CODE: usize = 0xf00;
// A code page's data words: 8 dwords, past every byte its blocks fetch.
const PAGE_DATA: u32 = 0xf80;
// The non-code data page the store variant's `Stores::Data` writes.
const DATA_PAGE: u32 = 0x30_0000;
const CODE: u32 = 0x10_0000;

/// Where `setup_stores` writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stores {
    /// A data word on the store's own code page, past its code: every store
    /// is a code-page write, drained and reconciled against the proofs.
    CodePage,
    /// A word of a page no code is fetched from.
    Data,
}

// `blocks` blocks (ADD EBP,EBX; INC EBX; JMP to the next), each `stride`th
// one led by `MOV [target],EBX` (`store(page, i)` names the target), filled
// page by page from `CODE` (`PAGE_CODE` bytes each), the last JMP to `tail`.
fn block_pages(
    blocks: u32,
    stride: u32,
    tail: u32,
    store: impl Fn(u32, u32) -> Option<u32>,
) -> Vec<(u32, Vec<u8>)> {
    use iced_x86::code_asm::*;
    let mut pages = Vec::new();
    let mut i = 0;
    let mut page = CODE;
    while i < blocks {
        let mut a = CodeAssembler::new(32).unwrap();
        let mut size = 0;
        // Each block is at most 11 bytes; the page's last JMP rel32 is 5.
        loop {
            if stride != 0 && i % stride == 0 {
                if let Some(target) = store(page, i) {
                    a.mov(dword_ptr(target), ebx).unwrap();
                    size += 6;
                }
            }
            a.add(ebp, ebx).unwrap();
            a.inc(ebx).unwrap();
            size += 3;
            i += 1;
            if i == blocks || size + 2 + 11 + 5 > PAGE_CODE {
                break;
            }
            let mut next = a.create_label();
            a.jmp(next).unwrap();
            a.set_label(&mut next).unwrap();
            size += 2;
        }
        let next = if i < blocks { page + 0x1000 } else { tail };
        a.jmp(u64::from(next)).unwrap();
        pages.push((page, a.assemble(u64::from(page)).unwrap()));
        page += 0x1000;
    }
    pages
}

/// The store variant (xj-to9.85): a flat ring-0 loop of `blocks` blocks
/// over consecutive code pages (up to 768 a page), each `stride`th of which
/// first stores EBX to a data word: on its own code page past the code
/// (`Stores::CodePage`), as an operating system's data sits beside its
/// code, or on a page without code (`Stores::Data`). A code-page store
/// overlaps no block, so no proof drops; each is drained and reconciled
/// against every proof held. One CR3, no TLB churn.
pub fn setup_stores(
    model: CpuModel,
    iterations: u32,
    blocks: u32,
    stride: u32,
    stores: Stores,
) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    let (vm, mut cpu) = flat_ring0(model, 1);
    let tail = CODE + 0x1000 * blocks.div_ceil(250);
    let pages = block_pages(blocks, stride, tail, |page, i| {
        Some(match stores {
            Stores::CodePage => page + PAGE_DATA + 4 * ((i / stride) % 8),
            Stores::Data => DATA_PAGE + 4 * ((i / stride) % 1024),
        })
    });
    assert!(pages.last().unwrap().0 < tail);
    for (page, code) in &pages {
        assert!(code.len() <= PAGE_CODE);
        vm.write_bytes(u64::from(*page), code).unwrap();
    }
    let mut a = CodeAssembler::new(32).unwrap();
    a.dec(edi).unwrap();
    a.jne(u64::from(CODE)).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(u64::from(tail), &a.assemble(u64::from(tail)).unwrap())
        .unwrap();
    cpu.cpu.rip = u64::from(CODE);
    cpu.cpu.gpr[7] = u64::from(iterations);
    (vm, cpu)
}

/// Guest instructions `setup_stores` retires: 3 per block (the page's last
/// JMP counts as its block's), 1 per store, 2 per iteration, and the HLT.
pub fn expected_retired_stores(iterations: u32, blocks: u32, stride: u32) -> u64 {
    let stores = if stride == 0 {
        0
    } else {
        blocks.div_ceil(stride)
    };
    (3 * u64::from(blocks) + u64::from(stores) + 2) * u64::from(iterations) + 1
}

/// The context variant (xj-to9.85): `blocks` flat ring-0 blocks run once
/// (resident proofs), then a loop that loads ES with the next of `stamps`
/// byte-granular data segments at distinct bases (selector 18h + 8 k),
/// runs two blocks in that Segmented state and reloads the flat ES. Before
/// xj-to9.104 each iteration's paged identity was a complete stamp that
/// named ES, so more stamps than the 64 retained and 4,096 retired ones
/// evicted a retained identity and forgot a retired one, with its proofs,
/// every iteration; the live-segment identity of the Segmented state does
/// not name ES, and the loop runs under one. GDT at 400000h.
pub fn setup_contexts(model: CpuModel, iterations: u32, blocks: u32, stamps: u32) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    assert!((1..=8189).contains(&stamps));
    let (vm, mut cpu) = flat_ring0(model, 1);
    let tail = CODE + 0x1000 * blocks.div_ceil(250).max(1);
    for (page, code) in block_pages(blocks, 0, tail, |_, _| None) {
        vm.write_bytes(u64::from(page), &code).unwrap();
    }
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    a.xor(edx, edx).unwrap();
    a.mov(eax, edi).unwrap();
    a.mov(ecx, stamps).unwrap();
    a.div(ecx).unwrap();
    a.lea(eax, dword_ptr(edx * 8 + 0x18)).unwrap();
    a.mov(es, eax).unwrap();
    for _ in 0..2 {
        let mut next = a.create_label();
        a.add(ebp, ebx).unwrap();
        a.inc(ebx).unwrap();
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
    }
    a.mov(eax, 0x10u32).unwrap();
    a.mov(es, eax).unwrap();
    a.dec(edi).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(u64::from(tail), &a.assemble(u64::from(tail)).unwrap())
        .unwrap();
    // GDT (SDM Vol 3A §3.4.5): 8 flat ring-0 code, 10h flat data, 18h + 8 k
    // data at 10h k (limit FFFFh, B set, G clear).
    const GDT: u32 = 0x40_0000;
    let mut gdt = Vec::with_capacity(8 * (3 + stamps as usize));
    gdt.extend(0u64.to_le_bytes());
    gdt.extend(0x00cf_9b00_0000_ffffu64.to_le_bytes());
    gdt.extend(0x00cf_9300_0000_ffffu64.to_le_bytes());
    for k in 0..u64::from(stamps) {
        let base = 0x10 * k;
        let descriptor = 0x0040_9300_0000_ffff | ((base & 0xff_ffff) << 16) | ((base >> 24) << 56);
        gdt.extend(descriptor.to_le_bytes());
    }
    vm.write_bytes(u64::from(GDT), &gdt).unwrap();
    cpu.cpu.legacy.gdtr.base = GDT;
    cpu.cpu.legacy.gdtr.limit = (gdt.len() - 1) as u16;
    cpu.cpu.rip = u64::from(CODE);
    cpu.cpu.gpr[7] = u64::from(iterations);
    (vm, cpu)
}

/// Guest instructions `setup_contexts` retires: 3 per warm block, then 16
/// per iteration (6 to select and load ES, 6 in two blocks, 2 to reload ES,
/// DEC, JNZ), and the HLT.
pub fn expected_retired_contexts(iterations: u32, blocks: u32) -> u64 {
    3 * u64::from(blocks) + 16 * u64::from(iterations) + 1
}

/// Guest instructions `setup_wide` retires: 3 per block and 6 per
/// iteration, and the final HLT.
pub fn expected_retired_wide(iterations: u32, blocks: u32) -> u64 {
    (3 * u64::from(blocks) + 6) * u64::from(iterations) + 1
}

/// The mixed-mode variant (xj-to9.91): a paged ring-0 loop whose iterations
/// cross the three regimes of a protected-mode operating system's
/// V86-to-ring-3 phase. Ring 0 (Flat32) enters V86 by IRETD at IOPL 3; the
/// V86 body does stack, flags, string, near-call and segment-arithmetic work and
/// leaves by INT 21h through a DPL-3 interrupt gate (SDM Vol 3B §20.3.1.1);
/// the ring-0 handler drops the V86 frame and IRETDs to 16-bit protected
/// code at CPL 3 (Segmented), which runs stack (PUSHA, PUSHF, LEAVE, PUSH and
/// POP of memory), CLI/STI, DIV, far CALL/RETF, string, LES,
/// segment-reload and memory operations, an OUT and an IN (IOPL 3, so the
/// ports reach the embedder as `Exit::PortIo`), and returns to ring 0 by INT
/// 30h. Every page is user/writable; the loop's code and data fit the TLB.
///
/// Layout beyond `setup_with`'s: ring-0 code at 12000h, the V86 body at
/// 21000h (CS 2100h, DS = ES = SS = 4000h), the handlers at 31000h (INT 21h)
/// and 31800h (INT 30h), the 16-bit code segments 6Bh at 60000h and 73h at
/// 68000h, data 7Bh at 70000h and 83h at 90000h, stack 8Bh at A0000h (all
/// DPL 3, limit FFFFh, 16-bit).
pub fn setup_os16(model: CpuModel, iterations: u32) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    const RING0: u32 = 0x12000;
    const V86_CODE: u16 = 0x2100;
    const FROM_V86: u32 = 0x31000;
    const FROM_RING3: u32 = 0x31800;
    const CODE16: u16 = 0x6b;
    const FAR16: u16 = 0x73;
    const DATA16: u16 = 0x7b;
    const EXTRA16: u16 = 0x83;
    const STACK16: u16 = 0x8b;
    let (vm, mut cpu) = setup_with(model, iterations, FIXED);

    // Ring 0: a little Flat32 work, then IRETD into V86 at IOPL 3.
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    a.push(ebx).unwrap();
    a.add(ebp, dword_ptr(0x7000)).unwrap();
    a.inc(dword_ptr(0x7004)).unwrap();
    a.pop(ebx).unwrap();
    a.pushfd().unwrap();
    a.pushad().unwrap();
    a.mov(eax, dword_ptr(0x7004)).unwrap();
    a.xor(edx, edx).unwrap();
    a.mov(ecx, 7u32).unwrap();
    a.div(ecx).unwrap();
    a.mov(dword_ptr(0x700c), edx).unwrap();
    a.popad().unwrap();
    a.popfd().unwrap();
    a.push(0).unwrap(); // GS
    a.push(0).unwrap(); // FS
    a.push(u32::from(V86_DS)).unwrap(); // DS
    a.push(u32::from(V86_DS)).unwrap(); // ES
    a.push(u32::from(V86_DS)).unwrap(); // SS
    a.push(0xfffe).unwrap(); // SP
    a.push(0x2_3002).unwrap(); // EFLAGS: VM, IOPL 3, IF clear
    a.push(u32::from(V86_CODE)).unwrap(); // CS
    a.push(0).unwrap(); // IP
    a.iretd().unwrap();
    let ring0 = a.assemble(u64::from(RING0)).unwrap();
    // INT 30h returns to the loop's tail: the iteration count is in RAM
    // (7008h), as the 16-bit code uses every register.
    let mut a = CodeAssembler::new(32).unwrap();
    a.dec(dword_ptr(0x7008)).unwrap();
    a.jne(u64::from(RING0)).unwrap();
    a.hlt().unwrap();
    let tail = RING0 + 0x800;
    let tail_code = a.assemble(u64::from(tail)).unwrap();

    // V86: memory, stack, a near call, segment arithmetic, string moves.
    let mut a = CodeAssembler::new(16).unwrap();
    let mut sub = a.create_label();
    a.mov(ax, word_ptr(0x100)).unwrap();
    a.add(ax, 3).unwrap();
    a.mov(word_ptr(0x100), ax).unwrap();
    a.push(ax).unwrap();
    a.push(bx).unwrap();
    a.pop(bx).unwrap();
    a.pop(ax).unwrap();
    a.call(sub).unwrap();
    a.pushf().unwrap();
    a.cli().unwrap();
    a.sti().unwrap();
    a.popf().unwrap();
    a.mov(ax, ds).unwrap();
    a.add(ax, 0x20).unwrap();
    a.mov(es, ax).unwrap();
    a.mov(si, 0x200).unwrap();
    a.mov(di, 0x100).unwrap();
    a.mov(cx, 4).unwrap();
    a.cld().unwrap();
    a.rep().movsw().unwrap();
    a.lodsw().unwrap();
    a.stosw().unwrap();
    a.add(word_ptr(0x102), ax).unwrap();
    a.int(0x21).unwrap();
    a.set_label(&mut sub).unwrap();
    a.inc(dx).unwrap();
    a.mov(word_ptr(bp + 0x110), dx).unwrap();
    a.ret().unwrap();
    let v86 = a.assemble(0).unwrap();

    // From V86: drop its frame (EIP, CS, EFLAGS, ESP, SS, ES, DS, FS, GS:
    // SDM Vol 3B §20.3.1.1, Figure 20-4) and IRETD to CPL 3, 16-bit code.
    let mut a = CodeAssembler::new(32).unwrap();
    a.mov(eax, 0x10u32).unwrap();
    a.mov(ds, eax).unwrap();
    a.mov(es, eax).unwrap();
    a.inc(dword_ptr(MONITOR_COUNTER as u32)).unwrap();
    a.add(esp, 36).unwrap();
    a.push(u32::from(STACK16)).unwrap(); // SS
    a.push(0xfff0).unwrap(); // SP
    a.push(0x3002).unwrap(); // EFLAGS: IOPL 3, IF clear
    a.push(u32::from(CODE16)).unwrap(); // CS
    a.push(0).unwrap(); // IP
    a.iretd().unwrap();
    let from_v86 = a.assemble(u64::from(FROM_V86)).unwrap();
    // From CPL 3: drop EIP, CS, EFLAGS, ESP, SS and take the loop's tail.
    let mut a = CodeAssembler::new(32).unwrap();
    a.mov(eax, 0x10u32).unwrap();
    a.mov(ds, eax).unwrap();
    a.mov(es, eax).unwrap();
    a.add(esp, 20).unwrap();
    a.jmp(u64::from(tail)).unwrap();
    let from_ring3 = a.assemble(u64::from(FROM_RING3)).unwrap();

    // CPL 3, 16-bit protected (Segmented): the body of a 16-bit
    // application or driver.
    let mut a = CodeAssembler::new(16).unwrap();
    let mut near = a.create_label();
    a.mov(ax, DATA16 as u32).unwrap();
    a.mov(ds, ax).unwrap();
    a.mov(ax, EXTRA16 as u32).unwrap();
    a.mov(es, ax).unwrap();
    a.mov(ax, word_ptr(0x10)).unwrap();
    a.add(ax, bx).unwrap();
    a.mov(word_ptr(0x12), ax).unwrap();
    a.inc(word_ptr(0x14)).unwrap();
    a.push(ax).unwrap();
    a.push(si).unwrap();
    a.push(di).unwrap();
    a.mov(bp, sp).unwrap();
    a.mov(ax, word_ptr(bp + 2)).unwrap();
    a.mov(word_ptr(bp + 4), ax).unwrap();
    a.call(near).unwrap();
    a.pushf().unwrap();
    a.cli().unwrap();
    a.sti().unwrap();
    a.popf().unwrap();
    a.pusha().unwrap();
    a.mov(ax, word_ptr(0x14)).unwrap();
    a.xor(dx, dx).unwrap();
    a.mov(cx, 5).unwrap();
    a.div(cx).unwrap();
    a.mov(word_ptr(0x1c), dx).unwrap();
    a.popa().unwrap();
    a.push(word_ptr(0x10)).unwrap();
    a.pop(word_ptr(0x1e)).unwrap();
    // CALL FAR 73h:0 (9A iw iw).
    a.db(&[0x9a, 0, 0, FAR16 as u8, 0]).unwrap();
    a.pop(di).unwrap();
    a.pop(si).unwrap();
    a.pop(ax).unwrap();
    a.mov(si, 0x100).unwrap();
    a.mov(di, 0x200).unwrap();
    a.mov(cx, 8).unwrap();
    a.cld().unwrap();
    a.rep().movsw().unwrap();
    a.lodsw().unwrap();
    a.stosw().unwrap();
    a.mov(cx, 4).unwrap();
    a.rep().stosw().unwrap();
    a.push(ds).unwrap();
    a.push(es).unwrap();
    a.pop(ds).unwrap();
    a.pop(es).unwrap();
    a.les(di, dword_ptr(0x40)).unwrap();
    a.out(0x80, al).unwrap();
    a.in_(al, 0x81).unwrap();
    a.add(word_ptr(di + 0x20).es(), ax).unwrap();
    a.mov(ax, word_ptr(0x30).es()).unwrap();
    a.xor(word_ptr(si), ax).unwrap();
    a.int(0x30).unwrap();
    a.set_label(&mut near).unwrap();
    a.push(bp).unwrap();
    a.mov(bp, sp).unwrap();
    a.add(word_ptr(0x16), 1).unwrap();
    a.mov(bx, word_ptr(0x18)).unwrap();
    a.leave().unwrap();
    a.ret().unwrap();
    let code16 = a.assemble(0).unwrap();
    // The far callee: a frame, a parameter read, RETF.
    let mut a = CodeAssembler::new(16).unwrap();
    a.push(bp).unwrap();
    a.mov(bp, sp).unwrap();
    a.mov(ax, word_ptr(bp + 6)).unwrap();
    a.add(word_ptr(0x1a), ax).unwrap();
    a.pop(bp).unwrap();
    a.retf().unwrap();
    let far16 = a.assemble(0).unwrap();

    for (at, code) in [
        (RING0, &ring0),
        (tail, &tail_code),
        (u32::from(V86_CODE) << 4, &v86),
        (FROM_V86, &from_v86),
        (FROM_RING3, &from_ring3),
        (0x6_0000, &code16),
        (0x6_8000, &far16),
    ] {
        vm.write_bytes(u64::from(at), code).unwrap();
    }
    // LES DI,[40h] loads 83h:0 (the extra segment, offset 0) under either
    // data segment: DS and ES swap through the stack before it.
    for base in [0x7_0040, 0x9_0040] {
        vm.write_bytes(base, &[0, 0, EXTRA16 as u8, 0]).unwrap();
    }
    // GDT entries 13-17 (SDM Vol 3A §3.4.5): DPL-3 16-bit code at 60000h
    // and 68000h, data at 70000h, 90000h and A0000h, limit FFFFh.
    for (index, descriptor) in [
        (13u64, 0x0000_fa06_0000_ffffu64),
        (14, 0x0000_fa06_8000_ffff),
        (15, 0x0000_f207_0000_ffff),
        (16, 0x0000_f209_0000_ffff),
        (17, 0x0000_f20a_0000_ffff),
    ] {
        vm.write_bytes(0x500 + 8 * index, &descriptor.to_le_bytes())
            .unwrap();
    }
    cpu.cpu.legacy.gdtr.limit = 0x8f;
    // IDT vectors 21h and 30h: 32-bit interrupt gates, DPL 3, to 8:handler.
    for (vector, handler) in [(0x21u64, FROM_V86), (0x30, FROM_RING3)] {
        let gate = u64::from(handler & 0xffff)
            | (8 << 16)
            | (0xee00 << 32)
            | (u64::from(handler >> 16) << 48);
        vm.write_bytes(0x800 + vector * 8, &gate.to_le_bytes())
            .unwrap();
    }
    vm.write_bytes(0x7008, &iterations.to_le_bytes()).unwrap();
    cpu.cpu.rip = u64::from(RING0);
    (vm, cpu)
}

/// A short V86 body refused by its CPL check, delivered to a ring-0 monitor on
/// every iteration. The counter records exactly one completed delivery.
pub fn setup_denied(model: CpuModel, iterations: u32) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    let (vm, cpu) = setup_with(model, iterations, FIXED);
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    for value in [
        0,
        0,
        u32::from(V86_DS),
        u32::from(V86_DS),
        u32::from(V86_DS),
        0xfffe,
        0x20002,
        u32::from(V86_CS),
        0,
    ] {
        a.push(value as i32).unwrap();
    }
    a.iretd().unwrap();
    a.clts().unwrap();
    a.dec(edi).unwrap();
    a.jnz(top).unwrap();
    a.hlt().unwrap();
    let code = a.assemble(u64::from(KERNEL)).unwrap();
    vm.write_bytes(u64::from(KERNEL), &code).unwrap();
    vm.write_bytes(u64::from(MONITOR), &monitor(kernel_back(&code)))
        .unwrap();
    // SDM Vol 2A §3.3 CLTS: the instruction requires CPL 0.
    vm.write_bytes(u64::from(V86_CS) << 4, &[0x0f, 0x06])
        .unwrap();
    (vm, cpu)
}

/// A memory-pointer call through a 32-bit gate from 16-bit CPL 3 code,
/// followed by an outward RETF. The mixed loop's other phases are retained.
pub fn setup_far_gate(model: CpuModel, iterations: u32) -> (Vm, Vcpu) {
    let (vm, mut cpu) = setup_os16(model, iterations);
    // SDM Vol 3A §6.8.3: call-gate selector 93h, target 8:14000h,
    // DPL 3, present, 32-bit, no copied parameters.
    let gate = 0x0001_ec00_0008_4000u64;
    vm.write_bytes(0x500 + 18 * 8, &gate.to_le_bytes()).unwrap();
    cpu.cpu.legacy.gdtr.limit = 0x97;
    vm.write_bytes(0x70040, &[0, 0, 0x93, 0]).unwrap();
    vm.write_bytes(
        0x60000,
        &[
            0xb8, 0x7b, 0, 0x8e, 0xd8, // MOV AX,7Bh; MOV DS,AX
            0xff, 0x1e, 0x40, 0, // CALL FAR [40h]
            0xcd, 0x30, // INT 30h
        ],
    )
    .unwrap();
    vm.write_bytes(0x14000, &[0x40, 0xcb]).unwrap(); // INC EAX; RETF
    (vm, cpu)
}

/// The mixed loop with a longer protected-mode REP MOVSW run.
pub fn setup_string_run(model: CpuModel, iterations: u32) -> (Vm, Vcpu) {
    let (vm, cpu) = setup_os16(model, iterations);
    let mut code = [0; 512];
    vm.read_bytes(0x60000, &mut code).unwrap();
    let at = code
        .windows(3)
        .position(|bytes| bytes == [0xb9, 8, 0])
        .unwrap();
    vm.write_bytes(0x60000 + at as u64 + 1, &512u16.to_le_bytes())
        .unwrap();
    (vm, cpu)
}

// The layout `setup_segments` and `setup_segment_faults` share, beyond
// `setup_with`'s: ring-0 entry at 12000h, the INT 30h handler (HLT) at
// 31800h, the #GP and #SS handlers at 32000h and 32800h, the GDT at 200000h,
// the code segments at 60000h and 68000h, the pair table at 70000h, the
// stack segment at A0000h, and the data segments at 300000h + 100h k
// (protected) or paragraph 8000h + 10h k (V86).
const SEG_RING0: u32 = 0x12000;
const SEG_HALT: u32 = 0x31800;
const SEG_GP: u32 = 0x32000;
const SEG_SS: u32 = 0x32800;
const SEG_GDT: u32 = 0x20_0000;
const SEG_CODE: u32 = 0x6_0000;
const SEG_FAR: u32 = 0x6_8000;
const SEG_TABLE: u32 = 0x7_0000;
const SEG_STACK: u32 = 0xa_0000;
const SEG_DATA: u32 = 0x30_0000;
/// The #GP and #SS counts of `setup_segment_faults`, a dword each.
pub const FAULT_COUNTERS: u64 = 0x6008;

/// The code and far selectors, the stack and table selectors, and data
/// selector `k`, protected (CPL 3, GDT entries 5-8 and 16 + k) or V86
/// (paragraphs).
fn segment_selectors(v86: bool) -> (u32, u32, u32, u32) {
    if v86 {
        (SEG_CODE >> 4, SEG_FAR >> 4, SEG_STACK >> 4, SEG_TABLE >> 4)
    } else {
        (0x2b, 0x33, 0x3b, 0x43)
    }
}

fn segment_data(k: u32, v86: bool) -> u32 {
    if v86 {
        0x8000 + 0x10 * k
    } else {
        ((16 + k) << 3) | 3
    }
}

/// A DPL-3 16-bit data descriptor at `base` with byte-granular `limit` and
/// access byte `access` (SDM Vol 3A §3.4.5), and B from `big`.
fn data_descriptor(base: u32, limit: u32, access: u8, big: bool) -> u64 {
    let base = u64::from(base);
    u64::from(limit & 0xffff)
        | ((base & 0xff_ffff) << 16)
        | (u64::from(access) << 40)
        | (u64::from((limit >> 16) & 0xf) << 48)
        | (u64::from(big) << 54)
        | ((base >> 24) << 56)
}

/// The machine of the segment programs: `setup_with`'s, with the shared
/// GDT and its data descriptors `data` (entries 16 + k), the pair `table`,
/// the 16-bit `code` and `far` segments, the INT 30h gate and, with
/// `faults`, the #GP and #SS handlers, which skip the faulting instruction
/// by the length its code put in DL. The ring-0 entry IRETs to the code
/// segment at offset 0 with `eflags`, in V86 with DS and ES the first pair.
#[allow(clippy::too_many_arguments)]
fn segment_machine(
    model: CpuModel,
    v86: bool,
    eflags: u32,
    data: &[u64],
    table: &[u8],
    code: &[u8],
    far: &[u8],
    faults: bool,
) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    let (vm, mut cpu) = setup_with(model, 1, FIXED);
    let (code_selector, _, stack, table_selector) = segment_selectors(v86);
    // Ring 0: IRETD to the 16-bit code (SDM Vol 2A IRET, Operation).
    let mut a = CodeAssembler::new(32).unwrap();
    if v86 {
        let first = |at: usize| u32::from(u16::from_le_bytes([table[at], table[at + 1]]));
        a.push(0).unwrap(); // GS
        a.push(table_selector).unwrap(); // FS
        a.push(first(0)).unwrap(); // DS
        a.push(first(2)).unwrap(); // ES
    }
    a.push(stack).unwrap(); // SS
    a.push(0xfff0).unwrap(); // SP
    a.push(eflags).unwrap();
    a.push(code_selector).unwrap(); // CS
    a.push(0).unwrap(); // IP
    a.iretd().unwrap();
    let ring0 = a.assemble(u64::from(SEG_RING0)).unwrap();
    let mut a = CodeAssembler::new(32).unwrap();
    a.hlt().unwrap();
    let halt = a.assemble(u64::from(SEG_HALT)).unwrap();
    for (at, bytes) in [
        (SEG_RING0, &ring0),
        (SEG_HALT, &halt),
        (SEG_CODE, &code.to_vec()),
        (SEG_FAR, &far.to_vec()),
    ] {
        vm.write_bytes(u64::from(at), bytes).unwrap();
    }
    vm.write_bytes(u64::from(SEG_TABLE), table).unwrap();
    let gate = |vector: u64, handler: u32, dpl3: bool| {
        let gate = u64::from(handler & 0xffff)
            | (8 << 16)
            | (if dpl3 { 0xee00 } else { 0x8e00 } << 32)
            | (u64::from(handler >> 16) << 48);
        vm.write_bytes(0x800 + vector * 8, &gate.to_le_bytes())
            .unwrap();
    };
    // IDT vector 30h: a 32-bit interrupt gate, DPL 3, to 8:HLT.
    gate(0x30, SEG_HALT, true);
    if faults {
        // The error code, then EIP (SDM Vol 3A §7.12.1, Figure 7-4; Vol 3B
        // §20.3.1.1, Figure 20-4 from V86): add DL to the saved EIP, count
        // the fault through the ring-0 SS, drop the error code and return.
        for (k, (vector, handler)) in [(13u64, SEG_GP), (12, SEG_SS)].into_iter().enumerate() {
            let mut a = CodeAssembler::new(32).unwrap();
            a.push(eax).unwrap();
            a.movzx(eax, dl).unwrap();
            a.add(dword_ptr(esp + 8), eax).unwrap();
            a.inc(dword_ptr(FAULT_COUNTERS as u32 + 4 * k as u32).ss())
                .unwrap();
            a.pop(eax).unwrap();
            a.add(esp, 4).unwrap();
            a.iretd().unwrap();
            let bytes = a.assemble(u64::from(handler)).unwrap();
            vm.write_bytes(u64::from(handler), &bytes).unwrap();
            gate(vector, handler, false);
        }
    }
    // GDT (SDM Vol 3A §3.4.5): 8 flat ring-0 code, 10h flat data, 20h the
    // busy TSS at 5000h, 2Bh and 33h DPL-3 16-bit code at 60000h and
    // 68000h, 3Bh and 43h DPL-3 16-bit data at A0000h and 70000h (limit
    // FFFFh), and `data` from entry 16.
    let mut gdt = vec![0u8; 8 * (16 + data.len())];
    let mut put = |index: usize, descriptor: u64| {
        gdt[8 * index..8 * index + 8].copy_from_slice(&descriptor.to_le_bytes());
    };
    put(1, 0x00cf_9b00_0000_ffff);
    put(2, 0x00cf_9300_0000_ffff);
    put(4, 0x0000_8b00_5000_0067);
    put(5, 0x0000_fa06_0000_ffff);
    put(6, 0x0000_fa06_8000_ffff);
    put(7, data_descriptor(SEG_STACK, 0xffff, 0xf2, false));
    put(8, data_descriptor(SEG_TABLE, 0xffff, 0xf2, false));
    for (k, &descriptor) in data.iter().enumerate() {
        put(16 + k, descriptor);
    }
    vm.write_bytes(u64::from(SEG_GDT), &gdt).unwrap();
    cpu.cpu.legacy.gdtr.base = SEG_GDT;
    cpu.cpu.legacy.gdtr.limit = (gdt.len() - 1) as u16;
    cpu.cpu.rip = u64::from(SEG_RING0);
    (vm, cpu)
}

/// The segment-reload variant (xj-to9.104): a paged loop of 16-bit code that
/// loads DS and ES from a table of `tuples` pairs at the top of every
/// iteration, as 16-bit protected-mode applications with many selectors
/// (`v86` false: CPL 3, IOPL 0, a GDT of data segments at distinct bases)
/// and V86 programs (`v86` true: IOPL 3, paragraphs at distinct bases) do.
/// DS takes one of 64 values and ES one of `tuples / 64`, so the loop's code
/// runs under `tuples` data segment pairs. Each iteration reads and writes
/// through DS, ES and SS, calls a near routine with a BP frame and a far
/// routine in a second code segment, and returns. INT 30h through a DPL-3
/// gate ends the run at a ring-0 HLT.
pub fn setup_segments(model: CpuModel, iterations: u32, tuples: u32, v86: bool) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    assert!(tuples.is_power_of_two() && (64..=16384).contains(&tuples));
    let (_, far, _, table) = segment_selectors(v86);
    let mut a = CodeAssembler::new(16).unwrap();
    let mut top = a.create_label();
    let mut near = a.create_label();
    if !v86 {
        a.mov(ax, table).unwrap();
        a.mov(fs, ax).unwrap();
    }
    a.set_label(&mut top).unwrap();
    a.mov(bx, di).unwrap();
    a.and(bx, (tuples - 1) as i32).unwrap();
    a.shl(bx, 2).unwrap();
    a.mov(ax, word_ptr(bx).fs()).unwrap();
    a.mov(ds, ax).unwrap();
    a.mov(ax, word_ptr(bx + 2).fs()).unwrap();
    a.mov(es, ax).unwrap();
    a.mov(ax, word_ptr(0x10)).unwrap();
    a.add(word_ptr(0x20).es(), ax).unwrap();
    a.push(ax).unwrap();
    a.call(near).unwrap();
    // CALL FAR far:0 (9A iw iw).
    a.db(&[0x9a, 0, 0, far as u8, (far >> 8) as u8]).unwrap();
    a.add(sp, 2).unwrap();
    a.dec(edi).unwrap();
    a.jne(top).unwrap();
    a.int(0x30).unwrap();
    a.set_label(&mut near).unwrap();
    a.push(bp).unwrap();
    a.mov(bp, sp).unwrap();
    a.mov(ax, word_ptr(bp + 4)).unwrap();
    a.add(word_ptr(0x12), ax).unwrap();
    a.mov(cx, word_ptr(0x22).es()).unwrap();
    a.inc(word_ptr(0x14)).unwrap();
    a.pop(bp).unwrap();
    a.ret().unwrap();
    let code = a.assemble(0).unwrap();
    let far16 = far_routine();
    // Entry i: DS data(i % 64), ES data(64 + i / 64).
    let pairs: Vec<u8> = (0..tuples)
        .flat_map(|i| [segment_data(i % 64, v86), segment_data(64 + i / 64, v86)])
        .flat_map(|selector| (selector as u16).to_le_bytes())
        .collect();
    let data: Vec<u64> = if v86 {
        Vec::new()
    } else {
        (0..64 + tuples / 64)
            .map(|k| data_descriptor(SEG_DATA + 0x100 * k, 0xfff, 0xf2, false))
            .collect()
    };
    // EFLAGS: VM and IOPL 3 for V86, else IOPL 0; IF clear.
    let eflags = if v86 { 0x2_3002 } else { 0x2 };
    let (vm, mut cpu) = segment_machine(model, v86, eflags, &data, &pairs, &code, &far16, false);
    cpu.cpu.gpr[7] = u64::from(iterations);
    (vm, cpu)
}

// The far routine of the segment programs: a BP frame, a parameter read,
// an ES operand, a DS store, RETF.
fn far_routine() -> Vec<u8> {
    use iced_x86::code_asm::*;
    let mut a = CodeAssembler::new(16).unwrap();
    a.push(bp).unwrap();
    a.mov(bp, sp).unwrap();
    a.mov(ax, word_ptr(bp + 6)).unwrap();
    a.add(ax, word_ptr(0x24).es()).unwrap();
    a.mov(word_ptr(0x16), ax).unwrap();
    a.pop(bp).unwrap();
    a.retf().unwrap();
    a.assemble(0).unwrap()
}

/// Guest instructions `setup_segments` retires: the entry (6 protected,
/// with 2 more to load FS at CPL 3; 10 for V86), 30 per iteration (11 to
/// load the pair and call, 8 in the near routine, the far CALL and 7 in its
/// callee, ADD, DEC, JNZ), INT 30h and the HLT.
pub fn expected_retired_segments(iterations: u32, v86: bool) -> u64 {
    let entry = if v86 { 10 } else { 8 };
    entry + 30 * u64::from(iterations) + 2
}

/// The fault variant of `setup_segments` (xj-to9.104), for the lockstep
/// witnesses of the live-segment identity: an endless loop that loads DS,
/// ES and, at CPL 3, SS from a table of 64 sets, then runs operands that
/// fault under some of them, among them a word at offset FFFFh through DS
/// and ES and a 32-bit (67h) offset of 12340h. At CPL 3 and IOPL 0 (`v86`
/// false), DS limits of FFFh, 7Fh, FFFFFh and 1FFFFh, expand-down limits 1Fh
/// and 8Fh with B clear and 1Fh with B set, and the null selector; ES
/// limits of FFFh and 20h, expand-down 1Fh and 20h (B clear and set), and
/// read-only segments under a read-modify-write; SS limits FFFFh and 7FFFh
/// and expand-down FFFh and FFF0h, with B clear and set, under PUSH, POP and
/// CALL at SP FFF0h (SDM Vol 3A §§3.4.2, 3.4.5.1, 6.3-6.4: #GP(0) and
/// #SS(0)); and CLI (Vol 2A CLI: #GP(0) at CPL 3 above IOPL). In V86 at
/// IOPL 0: an offset past FFFFh (SDM Vol 3B §20.1.1), CLI, PUSHF and INT 21h
/// (§20.2.7), each #GP(0). The ring-0 handlers count each fault (`FAULT_COUNTERS`) and skip
/// the instruction.
pub fn setup_segment_faults(model: CpuModel, v86: bool) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    let (_, far, _, table) = segment_selectors(v86);
    let mut a = CodeAssembler::new(16).unwrap();
    // The instruction `bytes`, its length in DL for the handlers first.
    let fault = |a: &mut CodeAssembler, bytes: &[u8]| {
        a.mov(dl, bytes.len() as u32).unwrap();
        a.db(bytes).unwrap();
    };
    let mut top = a.create_label();
    let mut near = a.create_label();
    if !v86 {
        a.mov(ax, table).unwrap();
        a.mov(fs, ax).unwrap();
    }
    a.set_label(&mut top).unwrap();
    a.mov(bx, di).unwrap();
    a.and(bx, 63).unwrap();
    a.shl(bx, 3).unwrap();
    a.mov(ax, word_ptr(bx).fs()).unwrap();
    a.mov(ds, ax).unwrap();
    a.mov(ax, word_ptr(bx + 2).fs()).unwrap();
    a.mov(es, ax).unwrap();
    if !v86 {
        a.mov(ax, word_ptr(bx + 4).fs()).unwrap();
        a.mov(ss, ax).unwrap();
        a.mov(sp, 0xfff0u32).unwrap();
    }
    fault(&mut a, &[0xa1, 0x80, 0x00]); // MOV AX,[80h]
    fault(&mut a, &[0x8b, 0x0e, 0x10, 0x00]); // MOV CX,[10h]
    fault(&mut a, &[0x26, 0x01, 0x06, 0x20, 0x00]); // ADD ES:[20h],AX
    fault(&mut a, &[0xfa]); // CLI
                            // A word at offset FFFFh through DS and ES: past a 64 KiB bound, an
                            // expand-down segment's with B clear among them, within one with B set
                            // (SDM Vol 3A §3.4.5.1).
    fault(&mut a, &[0xa1, 0xff, 0xff]); // MOV AX,[FFFFh]
    fault(&mut a, &[0x26, 0xa1, 0xff, 0xff]); // MOV AX,ES:[FFFFh]
                                              // A 32-bit offset (67h) above FFFFh in 16-bit code.
    a.mov(ebx, 0x1_2340u32).unwrap();
    fault(&mut a, &[0x67, 0x8b, 0x03]); // MOV AX,[EBX]
    if v86 {
        fault(&mut a, &[0x9c]); // PUSHF
        fault(&mut a, &[0xcd, 0x21]); // INT 21h
    }
    fault(&mut a, &[0x50]); // PUSH AX
    fault(&mut a, &[0x59]); // POP CX
                            // CALL rel16 (E8 cw) and CALL FAR far:0 (9A iw iw).
    a.mov(dl, 3u32).unwrap();
    a.call(near).unwrap();
    fault(&mut a, &[0x9a, 0, 0, far as u8, (far >> 8) as u8]);
    a.dec(edi).unwrap();
    a.jmp(top).unwrap();
    a.set_label(&mut near).unwrap();
    fault(&mut a, &[0xff, 0x06, 0x14, 0x00]); // INC WORD [14h]
    a.ret().unwrap();
    let code = a.assemble(0).unwrap();
    assert_eq!(&code[code.len() - 7..code.len() - 4], &[0xb2, 0x04, 0xff]);
    // The far routine's operands fault as the loop's do; its frame pushes
    // fault on the stacks that refuse them, which skips the routine.
    let mut a = CodeAssembler::new(16).unwrap();
    fault(&mut a, &[0x55]); // PUSH BP
    a.mov(bp, sp).unwrap();
    fault(&mut a, &[0x26, 0x03, 0x06, 0x24, 0x00]); // ADD AX,ES:[24h]
    fault(&mut a, &[0xa3, 0x16, 0x00]); // MOV [16h],AX
    fault(&mut a, &[0x5d]); // POP BP
    a.retf().unwrap();
    let far16 = a.assemble(0).unwrap();
    // Entry i (8 bytes): DS data(i), ES data(64 + (5i + 3) % 64), and at
    // CPL 3 SS data(128 + i / 8).
    let sets: Vec<u8> = (0..64)
        .flat_map(|i| {
            [
                // A null DS at CPL 3 (SDM Vol 3A §3.4.2): a use is #GP(0).
                if !v86 && i % 8 == 4 {
                    0
                } else {
                    segment_data(i, v86)
                },
                segment_data(64 + (5 * i + 3) % 64, v86),
                if v86 {
                    0
                } else {
                    segment_data(128 + i / 8, v86)
                },
                0,
            ]
        })
        .flat_map(|selector| (selector as u16).to_le_bytes())
        .collect();
    let data: Vec<u64> = if v86 {
        Vec::new()
    } else {
        let at = |k: u32| SEG_DATA + 0x100 * k;
        // Kind 4's entry is never loaded: its sets load the null selector.
        let data_sets = (0..64).map(|k| match k % 8 {
            0 | 4 => data_descriptor(at(k), 0xfff, 0xf2, false),
            1 => data_descriptor(at(k), 0x7f, 0xf2, false),
            2 => data_descriptor(at(k), 0x1f, 0xf6, false),
            3 => data_descriptor(at(k), 0x8f, 0xf6, false),
            5 => data_descriptor(at(k), 0x1f, 0xf6, true),
            6 => data_descriptor(at(k), 0xf_ffff, 0xf2, false),
            _ => data_descriptor(at(k), 0x1_ffff, 0xf2, true),
        });
        let extra_sets = (64..128).map(|k| match k % 8 {
            0 | 7 => data_descriptor(at(k), 0xfff, 0xf2, false),
            1 => data_descriptor(at(k), 0x20, 0xf2, false),
            2 => data_descriptor(at(k), 0x1f, 0xf6, false),
            3 => data_descriptor(at(k), 0x20, 0xf6, false),
            4 => data_descriptor(at(k), 0xfff, 0xf0, false),
            5 => data_descriptor(at(k), 0x1f, 0xf4, false),
            _ => data_descriptor(at(k), 0x1f, 0xf6, true),
        });
        let stack_sets = (0..8).map(|k| {
            let (limit, access) = [
                (0xffff, 0xf2),
                (0x7fff, 0xf2),
                (0xfff, 0xf6),
                (0xfff0, 0xf6),
            ][k % 4];
            data_descriptor(SEG_STACK, limit, access, k >= 4)
        });
        data_sets.chain(extra_sets).chain(stack_sets).collect()
    };
    // EFLAGS: VM for V86; IOPL 0; IF clear.
    let eflags = if v86 { 0x2_0002 } else { 0x2 };
    let (vm, mut cpu) = segment_machine(model, v86, eflags, &data, &sets, &code, &far16, true);
    cpu.cpu.gpr[7] = 0x1_0000;
    (vm, cpu)
}
