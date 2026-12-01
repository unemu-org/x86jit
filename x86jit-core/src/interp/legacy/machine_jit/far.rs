//! Same-level far-transfer preflight and commit for compiled Machine units.
use super::*;

/// No-effect preflight and commit for a compiled same-level far transfer.
/// SDM Vol 3A §§6.3, 6.8; Vol 2A §3.3 CALL; Vol 2B §4.3 RET.
/// Faulting, conforming and system descriptors stay on the interpreted path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn far_transfer(
    cpu: &mut CpuState,
    memory: &Memory,
    tlb: Option<&std::cell::RefCell<paging::Tlb>>,
    physical_mask: u32,
    routed: bool,
    order: u8,
    meta: u64,
    ip: u64,
    selector: u16,
) -> bool {
    if routed || memory.host_fault_recovery() || cpu.mmio_retry_active || cpu.mmio_parts_len != 0 {
        return false;
    }
    let size = meta as u8;
    let returning = meta & (1 << 8) != 0;
    let context = MachineContext {
        segment_class: crate::SegmentClass::Segmented,
        generation: crate::CpuGeneration::I386,
        regime: crate::MachineRegime::Protected,
        default_operand_bits: if cpu.legacy.segments[0].attributes & 0x4000 != 0 {
            32
        } else {
            16
        },
        default_address_bits: if cpu.legacy.segments[0].attributes & 0x4000 != 0 {
            32
        } else {
            16
        },
        stack_address_bits: if cpu.legacy.segments[3].attributes & 0x4000 != 0 {
            32
        } else {
            16
        },
        cpl: cpu.legacy.cpl,
        paging_enabled: tlb.is_some(),
    };
    let bus = |cpu: &CpuState, linear: u64, bytes: u8, write: bool, system: bool| {
        let address = match tlb {
            Some(tlb) if system && write => u64::from(paging::compiled_system_write(
                cpu,
                &tlb.borrow(),
                linear as u32,
            )?),
            Some(tlb) if system => u64::from(paging::compiled_system_translation(
                cpu,
                &tlb.borrow(),
                linear as u32,
                bytes,
            )?),
            Some(tlb) => u64::from(paging::compiled_translation(
                cpu,
                &tlb.borrow(),
                linear,
                bytes,
                write,
            )?),
            None => linear,
        };
        let (physical, span) = legacy::physical_span(
            cpu,
            if tlb.is_some() {
                u32::MAX
            } else {
                physical_mask
            },
            address,
            bytes,
        );
        if span != bytes
            || !matches!(
                memory.region_kind(physical, bytes).ok()?,
                crate::RegionKind::Ram | crate::RegionKind::Rom
            )
        {
            return None;
        }
        if write && !system && memory.region_kind(physical, bytes).ok()? != crate::RegionKind::Ram {
            return None;
        }
        Some(physical)
    };
    let read = |at, bytes| match order {
        0 => crate::memory::Access::<false, 0>::new(memory).read(at, bytes),
        1 => crate::memory::Access::<false, 1>::new(memory).read(at, bytes),
        _ => crate::memory::Access::<false, 2>::new(memory).read(at, bytes),
    };
    let old = sp(cpu, context);
    let frame = 2 * size;
    let stack_start = if returning {
        old
    } else {
        old.wrapping_sub(u64::from(frame)) & mask(context.stack_address_bits / 8)
    };
    let access_kind = if returning {
        AccessKind::Read
    } else {
        AccessKind::Write
    };
    let stack = || {
        legacy::access(
            cpu,
            context.generation,
            SegmentId::Ss,
            stack_start,
            frame,
            access_kind,
        )
        .ok()?;
        let mut slots = [0; 2];
        for (i, slot) in slots.iter_mut().enumerate() {
            let offset = if returning {
                old.wrapping_add(i as u64 * u64::from(size))
            } else {
                old.wrapping_sub((i as u64 + 1) * u64::from(size))
            } & mask(context.stack_address_bits / 8);
            let linear = legacy::access(
                cpu,
                context.generation,
                SegmentId::Ss,
                offset,
                size,
                access_kind,
            )
            .ok()?;
            *slot = bus(cpu, linear, size, !returning, false)?;
        }
        Some(slots)
    };
    let Some(slots) = stack() else { return false };
    let (ip, selector) = if returning {
        let (Ok(ip), Ok(selector)) = (read(slots[0], size), read(slots[1], size)) else {
            return false;
        };
        (ip & mask(size), selector as u16)
    } else {
        (ip & mask(size), selector)
    };
    if returning && (selector & 3) as u8 != context.cpl {
        return false;
    }
    let Some(address) = descriptor_address(cpu, selector, context.generation) else {
        return false;
    };
    let (Some(low), Some(high)) = (
        bus(cpu, u64::from(address), 4, false, true),
        bus(cpu, u64::from(address.wrapping_add(4)), 4, false, true),
    ) else {
        return false;
    };
    let (Ok(low), Ok(high)) = (read(low, 4), read(high, 4)) else {
        return false;
    };
    let cache = descriptor_cache(low as u32, high as u32, context.generation);
    // SDM Vol 3A §6.3: conforming transfers keep the full interpreter checks.
    if cache.attributes & 4 != 0 {
        return false;
    }
    let loaded = checked_far_descriptor(cpu, selector, returning, context.generation, |_| {
        Ok(Descriptor {
            cache,
            access_address: None,
        })
    });
    let Ok((mut descriptor, false)) = loaded else {
        return false;
    };
    if code_limit(cpu, descriptor.cache, ip).is_err() {
        return false;
    }
    // The helper preserves the Segmented family; a Flat32 target reselects.
    if cpu
        .legacy
        .segments
        .iter()
        .enumerate()
        .all(|(i, old)| legacy::flat32_cache(if i == 0 { &cache } else { old }, i, context.cpl))
    {
        return false;
    }
    let accessed_bus = if descriptor.cache.attributes & 1 == 0 {
        let Some(at) = bus(cpu, u64::from(address.wrapping_add(5)), 1, true, true) else {
            return false;
        };
        Some(at)
    } else {
        None
    };
    // All reads and permissions are proved. No path below defers.
    if let Some(at) = accessed_bus {
        // SDM Vol 3A §§3.4.5.1, 11.1.2.1: the interpreter's byte CAS
        // preserves competing descriptor edits, including on an unaligned table.
        while descriptor.cache.attributes & 1 == 0 {
            let expected = u64::from(descriptor.cache.attributes as u8);
            let observed = memory
                .atomic_cas(at, expected, expected | 1, 1)
                .expect("proved descriptor byte");
            if observed == expected {
                descriptor.cache.attributes |= 1;
            } else {
                descriptor.cache.attributes =
                    (descriptor.cache.attributes & !0xff) | observed as u16;
            }
        }
    }
    if !returning {
        for (at, value) in slots.into_iter().zip([u64::from(cpu.cs), meta >> 32]) {
            let done = self::access(
                cpu,
                memory,
                u32::MAX,
                false,
                order,
                at,
                size,
                Some(value),
                cpu.rip,
                None,
                false,
            );
            debug_assert!(matches!(done, Access::Done(_)), "proved far frame");
        }
    }
    cpu.write_gpr(
        RSP,
        if returning {
            old.wrapping_add(u64::from(frame) + ((meta >> 16) & 0xffff))
        } else {
            stack_start
        },
        context.stack_address_bits / 8,
    );
    install(
        cpu,
        SegmentId::Cs,
        if returning {
            selector
        } else {
            (selector & !3) | u16::from(context.cpl)
        },
        descriptor.cache,
    );
    cpu.rip = ip;
    if let Some(tlb) = tlb {
        tlb.borrow_mut().segments.refresh_code(cpu);
    }
    true
}

#[cfg(test)]
mod far_witnesses {
    use super::*;
    use crate::{Prot, RegionKind, Vm, VmConfig};

    fn fixture(attr: u16, limit: u32) -> (Vm, CpuState) {
        let mut vm = Vm::new(VmConfig::flat(0x20000));
        vm.map(0, 0x20000, Prot::RWX, RegionKind::Ram).unwrap();
        let mut cpu = CpuState::default();
        cpu.legacy.cr0 = 1;
        cpu.legacy.a20_enabled = 1;
        cpu.legacy.cpl = 3;
        cpu.legacy.gdtr.base = 0x2000;
        cpu.legacy.gdtr.limit = 0xff;
        for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
            *cache = legacy::SegmentCache {
                base: 0x4000,
                limit: 0xffff,
                attributes: if i == 0 { 0xfb } else { 0xf3 },
                ..Default::default()
            };
        }
        cpu.cs = 0x1b;
        cpu.ss = 0x2b;
        cpu.rip = 0x100;
        cpu.gpr[RSP] = 0xbeef_0800;
        // SDM Vol 3A §3.4.5 Fig. 3-8: byte-granular descriptor image.
        vm.mem
            .write(0x2020, u64::from((limit & 0xffff) | (0x6000 << 16)), 4)
            .unwrap();
        vm.mem
            .write(
                0x2024,
                u64::from(u32::from(attr) << 8 | (limit & 0xf0000)),
                4,
            )
            .unwrap();
        (vm, cpu)
    }

    fn call(cpu: &mut CpuState, vm: &Vm) -> bool {
        far_transfer(
            cpu,
            &vm.mem,
            None,
            u32::MAX,
            false,
            0,
            2 | (0x105 << 32),
            0x100,
            0x23,
        )
    }

    #[test]
    fn far_preflight_preserves_state_for_each_refusal() {
        // Kills omitted DPL, present, target-limit and type checks.
        for (attr, limit) in [
            (0x9b, 0xffff),
            (0x7b, 0xffff),
            (0xfb, 0),
            (0xf3, 0xffff),
            (0xff, 0xffff),
        ] {
            let (vm, mut cpu) = fixture(attr, limit);
            let before = format!("{cpu:?}");
            let descriptor = vm.mem.read(0x2020, 8).unwrap();
            assert!(!call(&mut cpu, &vm));
            assert_eq!(format!("{cpu:?}"), before);
            assert_eq!(vm.mem.read(0x2020, 8).unwrap(), descriptor);
            assert_eq!(vm.mem.read(0x47fc, 4).unwrap(), 0);
        }
    }

    #[test]
    fn far_frame_and_accessed_image_are_exact() {
        // SDM Vol 2A §3.3 CALL, Vol 2B §4.3 RET; Vol 3A §3.4.5.1.
        // Kills reversed push order, omitted accessed write, wrong SS.B,
        // selector padding, return-IP and RETF-immediate adjustment.
        for size in [2u8, 4] {
            let (vm, mut cpu) = fixture(0xfa, 0xffff);
            let flags = cpu.flags;
            let system = cpu.rflags_system;
            let meta = u64::from(size) | (0x105 << 32);
            assert!(far_transfer(
                &mut cpu,
                &vm.mem,
                None,
                u32::MAX,
                false,
                0,
                meta,
                0x100,
                0x23
            ));
            assert_eq!(cpu.cs, 0x23);
            assert_eq!(cpu.rip, 0x100);
            assert_eq!(cpu.gpr[RSP], 0xbeef_0800 - 2 * u64::from(size));
            assert_eq!(vm.mem.read(0x4800 - u64::from(size), size).unwrap(), 0x1b);
            assert_eq!(
                vm.mem.read(0x4800 - 2 * u64::from(size), size).unwrap(),
                0x105
            );
            assert_eq!(vm.mem.read(0x2025, 1).unwrap(), 0xfb);
            // Return through the same tested descriptor; RETF reads the stack's CS.
            vm.mem.write(0x4800 - u64::from(size), 0x23, size).unwrap();
            let ret = u64::from(size) | (1 << 8) | (6 << 16);
            assert!(far_transfer(
                &mut cpu,
                &vm.mem,
                None,
                u32::MAX,
                false,
                0,
                ret,
                0,
                0
            ));
            assert_eq!(cpu.rip, 0x105);
            assert_eq!(cpu.gpr[RSP], 0xbeef_0806);
            assert_eq!(cpu.flags, flags);
            assert_eq!(cpu.rflags_system, system);
        }
    }

    #[test]
    fn far_return_reads_keep_the_configured_memory_ordering() {
        // SDM Vol 3A §11.2.2: frame and descriptor reads retain the
        // interpreter's load ordering before execution continues at new CS:IP.
        for order in 0..=2 {
            let (vm, mut cpu) = fixture(0xfb, 0xffff);
            vm.mem.write(0x4800, 0x100, 2).unwrap();
            vm.mem.write(0x4802, 0x23, 2).unwrap();
            crate::interp::ordering::EVENTS.with(|events| events.borrow_mut().clear());
            assert!(far_transfer(
                &mut cpu,
                &vm.mem,
                None,
                u32::MAX,
                false,
                order,
                2 | (1 << 8),
                0,
                0
            ));
            let events = crate::interp::ordering::EVENTS
                .with(|events| std::mem::take(&mut *events.borrow_mut()));
            let expected = if order == 0 {
                vec!["read"; 4]
            } else {
                ["read", "fence"].repeat(4)
            };
            assert_eq!(events, expected, "tier {order}");
        }
    }
}
