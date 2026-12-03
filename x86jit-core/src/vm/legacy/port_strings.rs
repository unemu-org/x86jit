//! Decision-36: a served REP INS or OUTS element of the legacy walk (every
//! Machine regime from the 80286 up, real mode and V86 included) or of the
//! shared walk (the twenty-bit models' INM and OUTM, `IrOp::PortString`)
//! starts a chunk in one page of plain RAM that the device moves in one call
//! (`device::Run::chunk`). SDM Vol 2A §3.3 INS (pp. 3-464–465) and Vol 2B
//! §4.3 OUTS: an element moves the index by its size, down with DF=1, under
//! the address size. SDM Vol 2B §4.3 REP (p. 4-564): a REP stops between
//! iterations with the index naming the next element and the count after
//! the last completed one, the state a chunk leaves.
use super::*;
use crate::ir::StrOp;
use crate::vm::device::{DeviceDeadline, StringSite};

const RCX: usize = 1;
const RDX: usize = 2;
const RSI: usize = 6;
const RDI: usize = 7;

/// `elements` from element 0 at `offset` under a count of `count` before
/// it, each `delta` on; `bus` is the lowest byte the chunk moves.
pub(in crate::vm) struct Chunk {
    pub elements: u32,
    pub count: u64,
    offset: u64,
    delta: u64,
    mask: u64,
    bus: u64,
}

/// The REP INS or OUTS at `ip` in `ir`, which a walk just issued.
pub(super) fn site(
    ir: &IrBlock,
    ip: u64,
    context: MachineContext,
    room: u64,
) -> Option<StringSite> {
    let at = ir
        .ops
        .iter()
        .position(|op| matches!(op, IrOp::InsnStart { guest_addr } if *guest_addr == ip))?;
    let ops = &ir.ops[at + 1..];
    let next = ops
        .iter()
        .find_map(|op| match op {
            IrOp::InsnStart { guest_addr } => Some(*guest_addr),
            _ => None,
        })
        .unwrap_or(ir.guest_start + u64::from(ir.guest_len));
    let instruction = ops
        .iter()
        .take_while(|op| !matches!(op, IrOp::InsnStart { .. }));
    // The shared walk's port string (`IrOp::PortString`: the twenty-bit
    // models' INM and OUTM) forms its base from the one selector it reads.
    let selector = || {
        instruction.clone().find_map(|op| match op {
            IrOp::ReadReg { reg, .. } => match reg {
                crate::state::Reg::Cs => Some(SegmentId::Cs),
                crate::state::Reg::Ds => Some(SegmentId::Ds),
                crate::state::Reg::Es => Some(SegmentId::Es),
                crate::state::Reg::Ss => Some(SegmentId::Ss),
                _ => None,
            },
            _ => None,
        })
    };
    let (out, size, address_bits, source) = instruction.clone().find_map(|op| match op {
        IrOp::Legacy(crate::legacy::LegacyOp::String {
            kind: kind @ (StrOp::Ins | StrOp::Outs),
            elem,
            rep,
            address_bits,
            source,
        }) if !matches!(rep, crate::ir::RepKind::None) => {
            Some((matches!(kind, StrOp::Outs), *elem, *address_bits, *source))
        }
        IrOp::PortString {
            elem,
            rep: true,
            addr_bits,
            dir_out,
            ..
        } => Some((*dir_out, *elem, *addr_bits, selector()?)),
        _ => None,
    })?;
    // A twenty-bit IP wraps at 64 KiB, as the dispatcher's `direct20` does.
    let ip_mask = if context.generation == CpuGeneration::I8086 {
        0xffff
    } else {
        0xffff_ffff
    };
    Some(StringSite {
        out,
        size,
        address_bits,
        source,
        context,
        ip,
        next: next & ip_mask,
        room,
    })
}

/// Element order to address order and back, for DF=1.
fn reverse_elements(bytes: &mut [u8], size: usize) {
    bytes.reverse();
    bytes.chunks_exact_mut(size).for_each(<[u8]>::reverse);
}

impl Vcpu {
    /// The chunk the element the walk issued at `site` starts, at `steps`
    /// (that element's step included): two elements or more, each of whose
    /// accesses the walk would make without a fault. OUTS reads its source
    /// elements into `buf`, in element order.
    pub(in crate::vm) fn plan_string_chunk(
        &self,
        vm: &Vm,
        site: &StringSite,
        deadline: Option<DeviceDeadline>,
        steps: u64,
        buf: &mut [u8; 0x1000],
    ) -> Option<Chunk> {
        let cpu = &self.cpu;
        let size = u64::from(site.size);
        let mask = u64::MAX >> (64 - site.address_bits);
        let df = cpu.flags.df;
        let delta = if df { size.wrapping_neg() } else { size };
        // The walk left element 0's state: INS its pending input, OUTS the
        // index and count already past it.
        let (offset, count) = if site.out {
            let count = (cpu.gpr[RCX] & mask).wrapping_add(1) & mask;
            cpu.port_string_in.is_none().then_some(())?;
            (cpu.gpr[RSI].wrapping_sub(delta) & mask, count)
        } else {
            let p = cpu.port_string_in.filter(|p| {
                p.value.is_none() && p.rip == site.ip && p.elem == site.size && p.rep
            })?;
            (p.offset, cpu.gpr[RCX] & mask)
        };
        let mut n = count.min(site.room).min(0x1000 / size);
        match deadline {
            Some(DeviceDeadline::Steps(d)) => n = n.min(d.saturating_sub(steps) + 1),
            Some(DeviceDeadline::RetiredInstructions(d)) if self.retired >= d => n = 1,
            _ => {}
        }
        // No element wraps the address size; the page holds every one.
        let write = !site.out;
        let (segment, access) = if write {
            (crate::legacy::SegmentId::Es, crate::AccessKind::Write)
        } else {
            (site.source, crate::AccessKind::Read)
        };
        let address = |offset| {
            use crate::interp::legacy::segment_access;
            segment_access(cpu, site.context, segment, offset, site.size, access).ok()
        };
        let linear = address(offset)?;
        let in_page = linear & 0xfff;
        n = n.min(if df {
            (offset / size + 1).min(in_page / size + 1)
        } else {
            ((mask - offset + 1) / size).min((0x1000 - in_page) / size)
        });
        if n < 2 || in_page + size > 0x1000 {
            return None;
        }
        // Segment limits are intervals: the two ends hold for the chunk.
        address(offset.wrapping_add((n - 1).wrapping_mul(delta)) & mask)?;
        let low = if df { linear - (n - 1) * size } else { linear };
        let len = n * size;
        // An INS store into the current TSS could change the I/O bitmap the
        // next element is checked against (decision-36 rule 8).
        let tss = cpu.legacy.tr.cache;
        let tss_end = u64::from(tss.base) + u64::from(tss.limit);
        if write && cpu.legacy.cr0 & 1 != 0 && u64::from(tss.base) < low + len && low <= tss_end {
            return None;
        }
        let bus = if site.context.paging_enabled {
            // Element 0's translation, at its rights, holds for the page.
            let state = self.legacy_execution.as_ref()?.paging.as_ref()?;
            let tlb = state.tlb.borrow();
            let physical =
                crate::interp::legacy::paging::compiled_translation(cpu, &tlb, low, 1, write)?;
            let bus = crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0;
            if write && state.port_input.as_ref()?.single_bus()? != bus + (linear - low) {
                return None;
            }
            bus
        } else {
            let physical_mask = crate::legacy::physical_mask(site.context.generation);
            crate::legacy::physical_span(cpu, physical_mask, low, 1).0
        };
        if write && self.io_map_reached(vm, site, bus, len) {
            return None;
        }
        let source = &mut buf[..len as usize];
        if !vm.mem.plain_ram(bus, len)
            || (site.out && vm.mem.read_ram_checked(bus, source).is_err())
        {
            return None;
        }
        if site.out && df {
            reverse_elements(source, size as usize);
        }
        Some(Chunk {
            elements: n as u32,
            count,
            offset,
            delta,
            mask,
            bus,
        })
    }

    /// Whether stores to `bus..bus + len` could change the I/O bitmap test
    /// of the next element through another linear address than the TSS's
    /// (a paging or A20 alias): the bytes `privilege::check` reads, TSS+66h
    /// and the two bitmap bytes of the port (SDM Vol 1 §20.5.2 pp. 20-4–5;
    /// 80386 PRM §17.2.2.5 p. 17-15). A byte whose bus address is unknown
    /// (a TLB miss) counts as reached. No test reads them at CPL <= IOPL
    /// outside V86 (SDM Vol 3B §23.2.8.1 p. 23-11).
    fn io_map_reached(&self, vm: &Vm, site: &StringSite, bus: u64, len: u64) -> bool {
        let cpu = &self.cpu;
        let iopl = ((cpu.rflags_system >> 12) & 3) as u8;
        if site.context.regime != MachineRegime::Virtual8086 && cpu.legacy.cpl <= iopl {
            return false;
        }
        let paging = self
            .legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref());
        let to_bus = |linear: u32| {
            if !site.context.paging_enabled {
                let mask = crate::legacy::physical_mask(site.context.generation);
                return Some(crate::legacy::physical_span(cpu, mask, linear.into(), 1).0);
            }
            let tlb = paging?.tlb.borrow();
            let physical =
                crate::interp::legacy::paging::compiled_system_translation(cpu, &tlb, linear, 1)?;
            Some(crate::legacy::physical_span(cpu, u32::MAX, physical.into(), 1).0)
        };
        // The two bytes at `linear`, or None where one is reached or unknown.
        let read = |linear: u32| {
            let mut word = [0u8; 2];
            for (i, byte) in word.iter_mut().enumerate() {
                let at = to_bus(linear.wrapping_add(i as u32))?;
                let mut one = [0u8];
                (!(bus..bus + len).contains(&at) && vm.mem.read_ram_checked(at, &mut one).is_ok())
                    .then_some(())?;
                *byte = one[0];
            }
            Some(u16::from_le_bytes(word))
        };
        let tss = cpu.legacy.tr.cache.base;
        let Some(map) = read(tss.wrapping_add(0x66)) else {
            return true;
        };
        let port = cpu.gpr[RDX] as u16;
        read(tss.wrapping_add(u32::from(map) + u32::from(port >> 3))).is_none()
    }

    /// Complete elements `0..k-1` of a Handled chunk and leave element
    /// `k - 1`'s handoff as the per-element path issues it; its INS value
    /// is settled as an answered element's. None when a store fails, which
    /// the planned RAM leaves to a host fault.
    pub(in crate::vm) fn commit_string_chunk(
        &mut self,
        vm: &Vm,
        site: &StringSite,
        chunk: &Chunk,
        k: u32,
        buf: &mut [u8],
    ) -> Option<u64> {
        let size = usize::from(site.size);
        let width = site.address_bits / 8;
        let k = u64::from(k);
        let left = chunk.count - k;
        let index = |i: u64| chunk.offset.wrapping_add(i.wrapping_mul(chunk.delta)) & chunk.mask;
        if site.out {
            self.retired += u64::from(left == 0);
            self.executed += u64::from(left == 0);
            self.cpu.write_gpr(RSI, index(k), width);
            self.cpu.write_gpr(RCX, left, width);
            self.cpu.rip = if left == 0 { site.next } else { site.ip };
            return Some(0);
        }
        let last = (k as usize - 1) * size;
        let mut value = [0u8; 8];
        value[..size].copy_from_slice(&buf[last..last + size]);
        let stored = &mut buf[..last];
        let at = if self.cpu.flags.df {
            reverse_elements(stored, size);
            chunk.bus + (chunk.elements as usize * size - last) as u64
        } else {
            chunk.bus
        };
        if !stored.is_empty() {
            vm.mem.write_ram_checked(at, stored).ok()?;
        }
        self.retired += u64::from(left == 0);
        self.executed += u64::from(left == 0);
        let p = self.cpu.port_string_in.as_mut().unwrap();
        (p.offset, p.next_index, p.next_count) = (index(k - 1), index(k), left);
        p.next_ip = if left == 0 { p.instruction_end } else { p.rip };
        self.cpu.write_gpr(RDI, index(k - 1), width);
        self.cpu.write_gpr(RCX, left + 1, width);
        if site.context.paging_enabled {
            let state = self.legacy_execution.as_mut()?.paging.as_mut()?;
            let plan = state.port_input.as_mut()?;
            plan.advance(&self.cpu, (k - 1).wrapping_mul(chunk.delta));
        }
        Some(u64::from_le_bytes(value))
    }
}
