//! Deterministic instruction and descriptor generator. The paired runner is the
//! oracle; no expected instruction result is inferred here.
//! Descriptor/table layouts: SDM Vol 3A §§3.4.5, 6.11, 7.2, 4.3.
//! Locked memory operands: SDM Vol 3A §8.1.2.
use std::fmt::Write as _;
use x86jit_core::*;
pub(super) struct R(pub(super) u64);
impl R {
    pub(super) fn n(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub(super) fn b(&mut self, k: u64) -> u64 {
        self.n() % k
    }
    pub(super) fn c(&mut self, p: u64) -> bool {
        self.b(100) < p
    }
    pub(super) fn pick<T: Copy>(&mut self, s: &[T]) -> T {
        s[self.b(s.len() as u64) as usize]
    }
}
pub(super) const DEV: u64 = 0xc000;
pub(super) struct Dev {
    pub(super) r: R,
    pub(super) log: String,
    pub(super) n: u64,
    pub(super) wild: bool,
    pub(super) intr: bool,
}
impl DeviceIo for Dev {
    fn access(&mut self, q: &DeviceRequest, c: &mut DeviceContext<'_>) -> DeviceResult {
        self.n += 1;
        let _ = writeln!(self.log, "{q:?}");
        if self.wild {
            match self.r.b(24) {
                0 => {
                    self.intr = !self.intr;
                    c.set_intr(self.intr)
                }
                1 => c.assert_nmi(),
                2 => c.request_host_stop(),
                3 => c.set_a20_enabled(self.n & 1 == 0),
                4 => c.invalidate_paging(),
                5 => {
                    let k = self.r.b(6);
                    let _ = c.set_deadline(DeviceDeadline::Steps(q.position.steps + k));
                }
                6 => {
                    let k = self.r.b(4);
                    let _ = c.set_deadline(DeviceDeadline::RetiredInstructions(
                        q.position.retired_instructions + k,
                    ));
                }
                7 => {
                    let a = 0x8000 + self.r.b(0x2000);
                    let _ = c.write_ram(a, &[self.n as u8]);
                }
                8 => return DeviceResult::Fallback,
                9 => {
                    c.set_intr(true);
                    self.intr = true
                }
                _ => {}
            }
        }
        DeviceResult::Handled(self.n.wrapping_mul(0x01234567) ^ q.address)
    }
}
fn desc(base: u32, limit: u32, attr: u16) -> u64 {
    let (l, g) = if limit > 0xfffff {
        (limit >> 12, 0x8000u64)
    } else {
        (limit, 0)
    };
    let a = (attr as u64) | g;
    (l as u64 & 0xffff)
        | ((base as u64 & 0xffffff) << 16)
        | ((a & 0xff) << 40)
        | (((l as u64 >> 16) & 0xf) << 48)
        | ((a >> 12 & 0xf) << 52)
        | ((base as u64 >> 24) << 56)
}
fn gate(sel: u16, off: u32, attr: u16, count: u8) -> u64 {
    (off as u64 & 0xffff)
        | ((sel as u64) << 16)
        | ((count as u64) << 32)
        | ((attr as u64 & 0xff) << 40)
        | ((off as u64 >> 16) << 48)
}
fn gdt(r: &mut R) -> Vec<u64> {
    let nc = |r: &mut R| -> u16 {
        if r.c(15) {
            0
        } else {
            1
        }
    };
    let mut g = vec![0; 64];
    g[1] = desc(0, u32::MAX, 0x409a | nc(r));
    g[2] = desc(0, u32::MAX, 0x4092 | nc(r));
    g[3] = desc(0, 0xffff, 0x9a | nc(r));
    g[4] = desc(0, 0xffff, 0x92 | nc(r));
    g[5] = desc(0, u32::MAX, 0x40fa | nc(r));
    g[6] = desc(0, u32::MAX, 0x40f2 | nc(r));
    g[7] = desc(0, 0xffff, 0xfa | nc(r));
    g[8] = desc(0, 0xffff, 0xf2 | nc(r));
    g[9] = desc(0, u32::MAX, 0x409e | nc(r)); // conforming ring0
    g[10] = desc(0, u32::MAX, 0x401a); // np code
    g[11] = desc(0, u32::MAX, 0x4012); // np data
    g[12] = desc(0, 0x8fff, 0x40f2 | nc(r)); // small
    g[13] = desc(0, 0x7fff, 0x4096 | nc(r)); // expand down ring0
    g[14] = desc(0, 0x7fff, 0x40f6 | nc(r)); // expand down ring3
    g[15] = desc(0x100, 0x6fff, 0x40f3);
    g[16] = desc(0x3c00, 0x67, 0x89);
    g[17] = desc(0x3800, 0x400, 0x8b); // TR
    g[18] = desc(0x500, 0x1ff, 0x82); // ldt
    let offs = [0x6800u32, 0x6804, 0x6808, 0x680c];
    for slot in g.iter_mut().take(52).skip(20) {
        let t = r.pick(&[1u16, 1, 1, 1, 1, 9, 10, 3, 5, 7, 3]);
        let o = r.pick(&offs);
        let o = if r.c(4) { 0x12345678 } else { o };
        let a = r.pick(&[0xecu16, 0xec, 0xec, 0xe4, 0xe4, 0x8c, 0x6c, 0xec]);
        let cnt = if r.c(50) { 0 } else { r.b(6) as u8 };
        let t = if r.c(4) { 0 } else { t };
        *slot = gate(t * 8 + (r.b(4) as u16 * (r.b(2) as u16)), o, a, cnt);
    }
    g[52] = gate(0x80, 0, 0xe5, 0); // task gate
    g
}
fn le(v: &mut Vec<u8>, x: u32, n: usize) {
    v.extend_from_slice(&x.to_le_bytes()[..n]);
}
fn addr(r: &mut R) -> u32 {
    let p = r.pick(&[8u32, 8, 9, 9, 0xa, 0xb, 0xc, 0xd, 0xe, 4, 0xf]);
    let o = r.pick(&[
        0u32, 1, 2, 4, 0x10, 0x7fe, 0x800, 0xff0, 0xff8, 0xffc, 0xffd, 0xffe, 0xfff,
    ]);
    (p << 12) + o
}
/// `real`: CS selectors are paragraphs (real mode, V86). `patch` is the linear
/// address of the program's first immediate.
fn insn(r: &mut R, bits: u8, real: bool, patch: u32) -> Vec<Vec<u8>> {
    let w = (bits / 8) as usize;
    let mut o = Vec::new();
    let pfx = |r: &mut R, p: u64| -> Vec<u8> {
        let mut v = vec![];
        if r.c(p) {
            v.push(0x66)
        }
        if r.c(6) {
            v.push(0x67)
        }
        v
    };
    let mem = |op: &[u8], reg: u8, a: u32| {
        let mut v = op.to_vec();
        if bits == 32 {
            v.push(reg << 3 | 5);
            le(&mut v, a, 4);
        } else {
            v.push(reg << 3 | 6);
            le(&mut v, a, 2);
        }
        v
    };
    let imm = |op: u8, x: u32| {
        let mut v = vec![op];
        le(&mut v, x, w);
        v
    };
    let k = if r.c(45) { 100 } else { r.b(43) };
    match k {
        0 | 1 => {
            let mut v = pfx(r, 25);
            v.push(0xc9);
            if r.c(60) {
                o.push(imm(0xbd, addr(r)));
            }
            o.push(v);
        }
        2 => {
            let mut v = pfx(r, 25);
            v.push(0x9c);
            o.push(v);
        }
        3..=5 => {
            let f = [
                0x2u32, 0x202, 0x3202, 0x1002, 0x2002, 0x4002, 0x40002, 0x102, 0x10002, 0x20002,
                0x200002, 0x8d5, 0xcd5, 0x602,
            ];
            let mut x = r.pick(&f);
            if r.c(40) {
                x |= r.pick(&f);
            }
            if x & 0x100 != 0 && r.c(60) {
                x &= !0x100
            }
            o.push(imm(0x68, x));
            let mut v = pfx(r, 10);
            v.push(0x9d);
            o.push(v);
        }
        6 => {
            let mut v = pfx(r, 20);
            v.push(0x9d);
            o.push(v);
        }
        7 | 8 => {
            let mut v = pfx(r, 25);
            v.push(0x60);
            o.push(v);
        }
        9 | 10 => {
            let mut v = pfx(r, 25);
            v.push(0x61);
            o.push(v);
        }
        11 => o.push(vec![0x50 + r.b(8) as u8]),
        12 => o.push(vec![0x58 + r.pick(&[0u8, 1, 2, 3, 6, 7, 5])]),
        13 => {
            let a = addr(r);
            o.push(imm(0xbc, a));
        }
        14 => {
            let a = addr(r);
            o.push(imm(0xbd, a));
        }
        15..=17 => {
            let a = 0xf000 + 8 * r.b(48) as u32;
            let mut v = vec![];
            if r.c(15) {
                v.push(0x66)
            }
            v.extend(mem(&[0xff], if r.c(80) { 3 } else { 5 }, a));
            o.push(v);
        }
        18 => {
            let s = r.pick(&[0x08u32, 0x0b, 0x18, 0x2b, 0x3b, 0x48, 0x50, 0x80, 0x1a0]);
            let t = 0x6800 + 4 * r.b(4) as u32;
            if real {
                let (off, sel) = r.pick(&FAR_REAL);
                let mut v = vec![r.pick(&[0x9au8, 0xea])];
                le(&mut v, off.into(), w);
                le(&mut v, sel.into(), 2);
                return vec![v];
            }
            let mut v = vec![r.pick(&[0x9au8, 0xea])];
            le(&mut v, t, w);
            let s = if r.c(50) {
                (20 + r.b(33) as u32) * 8 + 3
            } else {
                s
            };
            le(&mut v, s, 2);
            o.push(v);
        }
        19 => {
            // build retf frame
            let ss = r.pick(&[0x33u32, 0x43, 0x13, 0x10, 0x73, 0x5b, 0x63, 0]);
            let cs = r.pick(&[0x2bu32, 0x3b, 0x08, 0x18, 0x4b, 0x48, 0x53, 0]);
            if r.c(80) {
                o.push(imm(0x68, ss));
                let a = addr(r);
                o.push(imm(0x68, a));
            }
            o.push(imm(0x68, cs));
            o.push(imm(0x68, r.pick(&[0x4000u32, 0x6800, 0x4040, 0xffff0000])));
            if r.c(80) {
                o.push(vec![0xcb]);
            } else {
                o.push(vec![0xca, r.pick(&[0u8, 4, 8, 0xfe]), 0]);
            }
        }
        20 => {
            let mut v = pfx(r, 15);
            v.push(0xcb);
            o.push(v);
        }
        21 => {
            let mut v = pfx(r, 15);
            v.push(0xcf);
            o.push(v);
        }
        22 => o.push(vec![
            0xcd,
            r.pick(&[0x30u8, 0x31, 0x32, 0x33, 0x34, 0x80, 3]),
        ]),
        23 | 24 => {
            let a = addr(r);
            o.push(mem(&[0x89], r.b(8) as u8, a));
        }
        25 | 26 => {
            let a = addr(r);
            o.push(mem(&[0x8b], r.pick(&[0u8, 1, 2, 3, 6, 7]), a));
        }
        27 => {
            let a = addr(r);
            o.push(mem(&[0x01], r.b(8) as u8, a));
        }
        28 => {
            let s = r.pick(&[0x33u32, 0x43, 0x10, 0x63, 0x7b, 0x13, 0x5b, 0x800]);
            o.push(imm(0xb8, s));
            o.push(vec![0x8e, 0xc0 | r.pick(&[0u8, 3, 3, 0, 2, 4]) << 3]);
        }
        29 => {
            let s = r.pick(&[0x33u32, 0x43, 0x10, 0x63, 0x73, 0]);
            o.push(imm(0x68, s));
            o.push(vec![r.pick(&[0x07u8, 0x1f, 0x17])]);
        }
        30 => o.push(vec![r.pick(&[0xfbu8, 0xfa, 0xfb])]),
        31 => o.push(match r.b(6) {
            0 => vec![0x0f, 0x06],
            1 => vec![0x0f, 0x20, 0xc0],
            2 => vec![0x0f, 0x22, 0xd8],
            3 => vec![0x0f, 0x01, 0x38],
            4 => vec![0xf4],
            _ => vec![0x0f, 0x08],
        }),
        32 => o.push(match r.b(6) {
            0 => vec![0xec],
            1 => vec![0xee],
            2 => vec![0xe4, r.b(64) as u8],
            3 => vec![0xe7, r.b(64) as u8],
            4 => vec![0xed],
            _ => vec![0xef],
        }),
        33 => {
            let a = patch - 1 + r.b(0x80) as u32;
            let mut v = mem(&[0xc6], 0, a);
            v.push(r.pick(&[0x90u8, 0x40, 0x9c, 0xc9]));
            o.push(v);
        }
        34 => {
            let a = 0x2000 + 4 * r.b(16) as u32;
            let fl = r.pick(&[7u32, 0x67, 5, 6, 3, 0x27]);
            let pg = (a - 0x2000) / 4;
            let mut v = mem(&[0xc7], 0, a);
            le(&mut v, (pg << 12) | fl, w);
            o.push(v);
            if r.c(40) {
                o.push(vec![0x0f, 0x20, 0xd8]);
                o.push(vec![0x0f, 0x22, 0xd8]);
            }
        }
        35 => o.push(vec![0x05 + 8 * r.b(8) as u8, 1, 0, 0, 0][..1 + w].to_vec()),
        36 => o.push(vec![
            r.pick(&[0x72u8, 0x74, 0x75, 0xe2, 0xeb]),
            r.b(4) as u8,
        ]),
        37 => {
            let mut v = vec![0xc8];
            le(&mut v, r.b(32) as u32, 2);
            v.push(r.pick(&[0u8, 0, 1, 2, 3]));
            o.push(v);
        }
        38 => o.push(vec![0xf7, 0xf0 | r.b(4) as u8]),
        39 => o.push(vec![0x40 + r.pick(&[0u8, 1, 2, 3, 6, 7, 8 + 3])]),
        40 => {
            let mut v = mem(&[0xf0, 0x01], 0, 0x8000);
            if r.c(50) {
                v = mem(&[0xf0, 0xff], 0, 0x8000);
            }
            o.push(v);
        }
        41 => {
            let mut v = mem(&[0xc6], 0, patch);
            v.push(r.n() as u8);
            o.push(v);
        }
        42 => {
            // The same byte through the alias of page 4.
            let mut v = mem(&[0xc6], 0, 0xe000 + (patch & 0xfff));
            v.push(r.n() as u8);
            o.push(v);
        }
        _ => {
            // strings
            if r.c(70) {
                let c = r.pick(&[0u32, 1, 2, 3, 5, 9, 40, 100, 700]);
                o.push(imm(0xb9, c));
            }
            if r.c(75) {
                let a = addr(r);
                o.push(imm(0xbe, a));
            }
            if r.c(75) {
                let a = if r.c(8) {
                    patch - 1 + r.b(0x100) as u32
                } else {
                    addr(r)
                };
                o.push(imm(0xbf, a));
            }
            if r.c(25) {
                o.push(vec![r.pick(&[0xfcu8, 0xfd])]);
            }
            if r.c(10) {
                o.push(vec![0xfb]);
            }
            let mut v = vec![];
            if r.c(88) {
                v.push(r.pick(&[0xf3u8, 0xf3, 0xf2]));
            }
            if r.c(15) {
                v.push(0x66)
            }
            if r.c(12) {
                v.push(0x67)
            }
            if r.c(15) {
                v.push(r.pick(&[0x26u8, 0x2e, 0x36, 0x3e]));
            }
            v.push(r.pick(&[
                0xa4u8, 0xa5, 0xa5, 0xa4, 0xaa, 0xab, 0xab, 0xac, 0xad, 0xa6, 0xa7, 0xae, 0xaf,
                0x6c, 0x6d, 0x6e, 0x6f,
            ]));
            o.push(v);
        }
    }
    o
}

/// The far return at 6800h as a real-mode pointer (offset, selector).
const FAR_REAL: [(u16, u16); 4] = [(0x6800, 0), (0, 0x680), (0x804, 0x600), (0x6808, 0)];
pub(super) const SPANS: [(u64, usize); 3] = [(0, 0xc000), (0xd000, 0x3000), (0x100000, 0x10000)];
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Subject {
    /// What `X86JIT_TEST_MACHINE_JIT` names.
    Environment,
    Mode(MachineJitMode),
    /// Production tier-up on the background worker.
    Background,
}
pub(super) struct Guest {
    pub(super) vm: Vm,
    pub(super) handle: x86jit_cranelift::TierUpHandle,
    pub(super) cpus: [Vcpu; 2],
    pub(super) initial: CpuState,
    pub(super) starts: Vec<u64>,
    pub(super) code: Vec<u8>,
    pub(super) base: u64,
    pub(super) model: CpuModel,
    /// Instructions of the program, for the minimizer.
    pub(super) instructions: u32,
}

impl Guest {
    pub(super) fn virtual8086(cpu: &CpuState) -> bool {
        cpu.legacy.cr0 & 1 != 0 && cpu.rflags_system & (1 << 17) != 0
    }
    /// V86 caches hold base = selector << 4, limit FFFFh and the fixed
    /// attributes (SDM Vol 3B §20.1.1); the fixture must not enter V86 without.
    pub(super) fn assert_v86_caches(cpu: &CpuState) {
        if !Self::virtual8086(cpu) {
            return;
        }
        // In the order of the caches (`SegmentId`).
        let selectors = [cpu.cs, cpu.ds, cpu.es, cpu.ss, cpu.fs, cpu.gs];
        for (i, selector) in selectors.into_iter().enumerate() {
            let cache = &cpu.legacy.segments[i];
            let attributes = if i == 0 { 0x9b } else { 0x93 };
            assert_eq!(
                (cache.base, cache.limit, cache.attributes, cache.unusable),
                (u32::from(selector) << 4, 0xffff, attributes, 0),
                "V86 cache {i}"
            );
        }
    }
}

/// Instructions whose bit is set in `drop` become NOPs; the layout stays.
pub(super) fn make(seed: u64, class: u8, subject: Subject, drop: u32) -> Guest {
    make_with_backend(
        seed,
        class,
        subject,
        drop,
        x86jit_cranelift::JitBackend::new(),
    )
}

/// [`make`] on the given backend.
pub(super) fn make_with_backend(
    seed: u64,
    class: u8,
    subject: Subject,
    drop: u32,
    jit: x86jit_cranelift::JitBackend,
) -> Guest {
    let mut r = R(seed ^ 0x1234);
    // Independent of the seed's own bits: each option occurs with each class.
    let mut o = R(seed ^ 0x4321);
    let v86 = class == 2 && seed & 1 == 0;
    let bits = if class == 0 || v86 || r.c(50) { 16 } else { 32 };
    let cpl = if v86 || (class != 0 && r.c(50)) { 3 } else { 0 };
    let model = if class == 0 && seed.is_multiple_of(4) {
        CpuModel::I8086
    } else {
        r.pick(&[CpuModel::I80386, CpuModel::I80486Dx])
    };
    let handle = jit.tier_up_handle();
    let mut vm = Vm::with_backend(VmConfig::flat(0x120000), Box::new(jit));
    for (a, n) in SPANS {
        for offset in (0..n).step_by(0x1000) {
            vm.map(a + offset as u64, 0x1000, Prot::RWX, RegionKind::Ram)
                .unwrap();
        }
    }
    vm.map(DEV, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.set_cpu_model(model);
    vm.set_exception_delivery(if o.c(if class == 2 { 85 } else { 50 }) {
        ExceptionDelivery::InGuest
    } else {
        ExceptionDelivery::Outward
    });
    match subject {
        Subject::Environment => {}
        Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
        Subject::Background => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(2));
            vm.set_tier_up_background(true);
        }
    }
    vm.set_machine_chains_for_test(o.c(75));
    if o.c(50) {
        vm.register_device_range(DeviceRange::Mmio(DEV..DEV + 0x1000))
            .unwrap();
        vm.register_device_range(DeviceRange::Ports(0..0x10000))
            .unwrap();
    }
    for (i, d) in gdt(&mut r).iter().enumerate() {
        vm.write_bytes(0x500 + 8 * i as u64, &d.to_le_bytes())
            .unwrap();
    }
    vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
    for p in 0..16u32 {
        let access = if (8..0xc).contains(&p) {
            o.pick(&[7u32, 7, 7, 7, 5, 3, 6])
        } else {
            7
        };
        vm.write_bytes(0x2000 + 4 * u64::from(p), &(p << 12 | access).to_le_bytes())
            .unwrap();
    }
    // Second directory and a code alias; SDM Vol 3A §4.3.
    vm.write_bytes(0x9000, &0x2007u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x2038, &0x4007u32.to_le_bytes()).unwrap();
    // A small ring-0 monitor. A vector either stops after its delivery, leaving
    // the frame observable, or returns: past its error code and one byte further
    // where it pushed one. SDM Vol 3A §6.12, §6.13 and Vol 3B §20.3.
    let returns = o.n();
    let real = class == 0;
    for v in 0..256u32 {
        let stop = returns >> (v & 63) & 3 == 0;
        let error_code = matches!(v, 8 | 10..=14 | 17);
        let handler = match (stop, real, error_code) {
            (true, ..) => 0x6000u32,
            (false, true, _) => 0x6300,
            (false, false, true) => 0x6200,
            (false, false, false) => 0x6100,
        };
        if real {
            // Real-mode vectors: offset and selector (SDM Vol 3B §20.1.4).
            vm.write_bytes(0x3000 + 4 * u64::from(v), &handler.to_le_bytes())
                .unwrap();
        } else {
            let entry = gate(8, handler, if v & 1 == 0 { 0xee } else { 0xef }, 0);
            vm.write_bytes(0x3000 + 8 * u64::from(v), &entry.to_le_bytes())
                .unwrap();
        }
    }
    vm.write_bytes(0x6000, &[0x40, 0xf4]).unwrap();
    vm.write_bytes(0x6100, &[0x40, 0xcf]).unwrap();
    vm.write_bytes(0x6200, &[0x83, 0xc4, 4, 0xff, 0x04, 0x24, 0xcf])
        .unwrap();
    vm.write_bytes(0x6300, &[0x40, 0xcf]).unwrap();
    vm.write_bytes(0x3804, &0x7ff0u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x3808, &0x10u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x3866, &0x68u16.to_le_bytes()).unwrap();
    vm.write_bytes(0x6800, &[0x40, 0xcb, 0x90, 0xf4]).unwrap();
    let mut data = [0; 0x3000];
    for b in &mut data {
        *b = r.n() as u8;
    }
    for (i, page) in data.chunks(0x1000).enumerate() {
        vm.write_bytes(0x8000 + i as u64 * 0x1000, page).unwrap();
    }
    // Far pointers for the indirect transfers.
    for i in 0..48u64 {
        let (off, sel) = if real || v86 {
            o.pick(&FAR_REAL)
        } else {
            let gate = 8 * (20 + o.b(33) as u16) + 3;
            (
                0x6800 + 4 * o.b(4) as u16,
                o.pick(&[8, 0x18, 0x2b, 0x3b, 0x4b, gate]),
            )
        };
        let mut pointer = u64::from(off) | u64::from(sel) << if bits == 32 { 32 } else { 16 };
        if o.c(5) {
            pointer ^= 0x7fff;
        }
        vm.write_bytes(0xf000 + 8 * i, &pointer.to_le_bytes())
            .unwrap();
    }
    // Restore the second directory after filling data.
    vm.write_bytes(0x9000, &0x2007u32.to_le_bytes()).unwrap();
    let base = if class == 1 { r.pick(&[0, 0x100]) } else { 0 };
    let origin = if o.c(65) { 0x4000 } else { 0x4ff8 };
    let mut code = vec![0x05];
    le(&mut code, r.n() as u32, bits / 8);
    code.extend([0xeb, 0, 0x40, 0xeb, 0]);
    let mut starts = vec![origin];
    let patch = (origin + base) as u32 + 1;
    let mut instructions = 0;
    for _ in 0..8 {
        for instruction in insn(&mut r, bits as u8, real || v86, patch) {
            starts.push(origin + code.len() as u64);
            if drop >> (instructions & 31) & 1 == 0 {
                code.extend(instruction);
            } else {
                code.resize(code.len() + instruction.len(), 0x90);
            }
            instructions += 1;
        }
    }
    starts.push(origin + code.len() as u64);
    if o.c(50) {
        code.extend([0xeb, 0xfe]);
    } else {
        // The whole program is a loop.
        code.push(0xe9);
        let next = code.len() + bits / 8;
        le(&mut code, (next as u32).wrapping_neg(), bits / 8);
    }
    write_code(&vm, origin + base, &code);
    // Another program behind page 4, for a remap of the code page (Edit 17).
    let mut other = [0; 0x1000];
    vm.read_bytes(0x4000, &mut other).unwrap();
    let at = patch as usize - 0x4000;
    for byte in other.iter_mut().skip(at).take(2) {
        *byte = byte.wrapping_add(1);
    }
    vm.write_bytes(0x100000, &other).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu = CpuState::legacy_real_entry([0; 6]);
    let s = &mut cpu.cpu;
    s.rip = origin;
    s.legacy.cr0 = if class == 0 {
        0x10
    } else {
        0x11 | if class == 2 && v86 && o.c(50) {
            0
        } else if class == 2 {
            1 << 31
        } else {
            0
        }
    };
    s.legacy.cr3 = 0x1000;
    s.legacy.cpl = cpl;
    s.rflags_system = if v86 { 1 << 17 } else { 0 } | if o.c(50) { 3 << 12 } else { 0 };
    let (cs, ds) = if class == 0 || v86 {
        (0, 0)
    } else {
        match (bits, cpl) {
            (32, 0) => (8, 0x10),
            (32, _) => (0x2b, 0x33),
            (_, 0) => (0x18, 0x20),
            _ => (0x3b, 0x43),
        }
    };
    s.cs = cs;
    s.ds = ds;
    s.es = ds;
    s.ss = ds;
    for (i, x) in s.legacy.segments.iter_mut().enumerate() {
        x.base = if i == 0 { base as u32 } else { 0 };
        x.limit = if bits == 32 || (class == 0 && seed % 4 == 1) {
            u32::MAX
        } else {
            0xffff
        };
        x.attributes = if i == 0 { 0x9b } else { 0x93 }
            | if bits == 32 { 0xc000 } else { 0 }
            | if class != 0 { u16::from(cpl) << 5 } else { 0 };
        x.unusable = 0;
        // V86 caches: SDM Vol 3B §20.1.1. Selectors are zero here.
        if v86 {
            x.base = 0;
            x.limit = 0xffff;
            x.attributes = if i == 0 { 0x9b } else { 0x93 };
        }
    }
    s.legacy.gdtr = TableRegister {
        base: 0x500,
        limit: 0x1ff,
        ..Default::default()
    };
    s.legacy.idtr = TableRegister {
        base: 0x3000,
        limit: 0x7ff,
        ..Default::default()
    };
    s.legacy.ldtr = SystemSegment {
        selector: 0x90,
        cache: SegmentCache {
            base: 0x500,
            limit: 0x1ff,
            attributes: 0x82,
            ..Default::default()
        },
        ..Default::default()
    };
    s.legacy.tr = SystemSegment {
        selector: 0x88,
        cache: SegmentCache {
            base: 0x3800,
            limit: 0x400,
            attributes: 0x8b,
            ..Default::default()
        },
        ..Default::default()
    };
    for i in 0..8 {
        s.gpr[i] = u64::from(addr(&mut r));
    }
    s.gpr[1] = r.b(12);
    // E800h is an alias of the code page under paging, D800h is not.
    s.gpr[4] = o.pick(&[0xd800, 0xd800, 0xe800]);
    s.gpr[2] = 0x60;
    s.flags.df = r.c(50);
    let initial = cpu.cpu.clone();
    let mut second = vm.new_vcpu();
    second.cpu = initial.clone();
    Guest {
        vm,
        handle,
        cpus: [cpu, second],
        initial,
        starts,
        code,
        base,
        model,
        instructions,
    }
}

pub(super) fn write_code(vm: &Vm, mut at: u64, mut bytes: &[u8]) {
    while !bytes.is_empty() {
        let n = bytes.len().min(0x1000 - (at as usize & 0xfff));
        vm.write_bytes(at, &bytes[..n]).unwrap();
        bytes = &bytes[n..];
        at += n as u64;
    }
}
