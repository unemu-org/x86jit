//! External MMIO request ownership (spec.md §5.2). Internal DeviceIo never enters here.
use super::*;
use std::cell::Cell;
use std::ptr::NonNull;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Transfer {
    addr: u64,
    size: u8,
    write: bool,
}
#[derive(Default)]
pub(super) struct Binding {
    generation: u64,
    request: Option<Request>,
    answer: Option<(u64, u64)>,
    checked: bool,
    parts: Vec<(u64, Transfer)>,
}
struct Request {
    generation: u64,
    transfer: Transfer,
    rip: u64,
    cs: u16,
    mode: CpuMode,
    bytes: Option<([u8; 15], usize)>,
}
thread_local! {
    static ACTIVE: Cell<Option<NonNull<Binding>>> = const { Cell::new(None) };
}

/// The pointee is in the vCPU's stable cold allocation. Each operation borrows
/// it only until its closure returns; none calls guest code or an embedder.
/// Nested execution on another vCPU installs its own scope and restores this one.
#[inline(always)]
fn with_binding<T>(f: impl FnOnce(Option<&mut Binding>) -> T) -> T {
    ACTIVE.with(|active| {
        // SAFETY: Scope installs a live, exclusively running vCPU's binding.
        // No reference escapes this function or overlaps an engine callback.
        f(active.get().map(|mut binding| unsafe { binding.as_mut() }))
    })
}
struct Scope {
    cell: NonNull<Cell<Option<NonNull<Binding>>>>,
    previous: Option<NonNull<Binding>>,
}
impl Scope {
    #[inline(always)]
    fn enter(binding: &mut Binding) -> Self {
        ACTIVE.with(|active| Self {
            cell: NonNull::from(active),
            previous: active.replace(Some(NonNull::from(binding))),
        })
    }
}
impl Drop for Scope {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: this private non-Send scope ends on the entering thread before
        // its TLS storage is destroyed. Nested scopes restore the previous cell.
        unsafe {
            self.cell.as_ref().set(self.previous);
        }
    }
}
#[inline(always)]
pub(crate) fn matches_bus(addr: u64, size: u8, write: bool) -> bool {
    with_binding(|binding| {
        let Some(binding) = binding else {
            return false;
        };
        // A later pending value can only come from an in-process handler.
        // Frame previews restore their raw slot for the same pinned access.
        if binding.checked {
            return true;
        }
        binding.checked = true;
        let Some(request) = binding.request.as_ref() else {
            return false;
        };
        binding
            .answer
            .take()
            .is_some_and(|(generation, _)| generation == request.generation)
            && request.transfer == Transfer { addr, size, write }
    })
}
#[inline(always)]
pub(crate) fn matches(cpu: &mut CpuState, addr: u64, size: u8, write: bool) -> bool {
    let matches = matches_bus(addr, size, write);
    if !matches {
        cpu.pending_mmio = None;
        cpu.pending_mmio_write = false;
    }
    matches
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn part(
    cpu: &CpuState,
    rip: u64,
    key: u64,
    addr: u64,
    size: u8,
    write: bool,
    bound: bool,
) -> Option<u64> {
    if !bound {
        return cpu.mmio_part(rip, key);
    }
    let value = cpu.mmio_part(rip, key)?;
    with_binding(|binding| {
        binding?
            .parts
            .iter()
            .any(|&(k, t)| k == key && t == Transfer { addr, size, write })
            .then_some(value)
    })
}
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn record(
    cpu: &mut CpuState,
    rip: u64,
    key: u64,
    addr: u64,
    size: u8,
    write: bool,
    value: u64,
    bound: bool,
) {
    if !bound {
        cpu.record_mmio_part(rip, key, value);
        return;
    }
    cpu.record_mmio_part(rip, key, value);
    if let Some((_, recorded)) = cpu.mmio_parts[..usize::from(cpu.mmio_parts_len)]
        .iter_mut()
        .find(|p| p.0 == key)
    {
        *recorded = value;
    }
    with_binding(|binding| {
        if let Some(binding) = binding {
            let transfer = Transfer { addr, size, write };
            if let Some((_, t)) = binding.parts.iter_mut().find(|p| p.0 == key) {
                *t = transfer;
            } else {
                binding.parts.push((key, transfer));
            }
        }
    });
}
impl Vcpu {
    fn mmio_mode(&self) -> CpuMode {
        if self.profile != ExecutionProfile::Machine {
            return self.mode;
        }
        self.machine_mmio_mode()
    }
    fn machine_mmio_mode(&self) -> CpuMode {
        if self.cpu.legacy.segments[crate::SegmentId::Cs as usize].attributes & (1 << 14) != 0 {
            CpuMode::Compat32
        } else {
            CpuMode::Real16
        }
    }
    #[cold]
    #[inline(never)]
    pub(super) fn offer_external_mmio<const MACHINE: bool>(
        &mut self,
        vm: Option<&Vm>,
        exit: &Exit,
    ) {
        let transfer = match exit {
            Exit::MmioRead { addr, size, .. } => Transfer {
                addr: *addr,
                size: *size,
                write: false,
            },
            Exit::MmioWrite { addr, size, .. } => Transfer {
                addr: *addr,
                size: *size,
                write: true,
            },
            _ => return,
        };
        let mode = if MACHINE {
            self.machine_mmio_mode()
        } else {
            self.mode
        };
        let bytes = if !MACHINE {
            let mut bytes = [0; 15];
            let at = crate::lift::FetchAddr::for_mode(mode, self.cpu.rip, self.cpu.cs);
            vm.expect("Application memory")
                .mem
                .fetch_code(at.pa, &mut bytes)
                .ok()
                .map(|count| {
                    let mut decoder = iced_x86::Decoder::with_ip(
                        match mode {
                            CpuMode::Long64 => 64,
                            CpuMode::Compat32 => 32,
                            CpuMode::Real16 => 16,
                        },
                        &bytes[..count],
                        self.cpu.rip,
                        iced_x86::DecoderOptions::NONE,
                    );
                    let len = decoder.decode().len();
                    (bytes, len.min(count))
                })
        } else {
            None
        };
        let (rip, cs) = (self.cpu.rip, self.cpu.cs);
        let binding = &mut self.fault_entry.external;
        binding.generation = binding
            .generation
            .checked_add(1)
            .expect("MMIO generation exhausted");
        if !binding.parts.is_empty()
            && binding.request.as_ref().is_some_and(|request| {
                request.rip != rip || request.cs != cs || request.mode != mode
            })
        {
            binding.parts.clear();
        }
        binding.request = Some(Request {
            generation: binding.generation,
            transfer,
            rip,
            cs,
            mode,
            bytes,
        });
        binding.answer = None;
        binding.checked = false;
        self.cpu.pending_mmio = None;
        self.cpu.pending_mmio_write = false;
        self.device_cpu_mut().mmio = true;
        if MACHINE {
            self.device_cpu().state.external_mmio(true);
        }
    }
    /// Accept only the outstanding request; the actual resumed access checks the transfer.
    #[cold]
    #[inline(always)]
    pub(super) fn accept_external_mmio(&mut self, value: u64, write: bool) {
        if !self.cpu.mmio_retry_active || !self.cpu.owns_mmio_retry(self.cpu.rip) {
            return;
        }
        let mode = self.mmio_mode();
        let (rip, cs) = (self.cpu.rip, self.cpu.cs);
        let binding = &mut self.fault_entry.external;
        let Some(request) = binding.request.as_ref() else {
            return;
        };
        if request.rip != rip
            || request.cs != cs
            || request.mode != mode
            || request.transfer.write != write
            || binding.answer.is_some()
            || binding.checked
        {
            return;
        }
        binding.answer = Some((request.generation, value));
        let marker = marker_key(request.transfer, mode);
        let generation = request.generation;

        self.cpu.pending_mmio = (!write).then_some(value);
        self.cpu.pending_mmio_write = write;
        if self.profile != ExecutionProfile::Machine {
            self.cpu.record_mmio_part(self.cpu.rip, marker, generation);
        }

        self.device_cpu_mut().fault = None;
        self.device_cpu_mut().request = None;
        self.device_cpu_mut().mmio = false;
        self.refresh_device_pending();
    }
    #[cold]
    #[inline(never)]
    pub(super) fn run_owned_external_mmio<
        const KIND: u8,
        const STEPPED: bool,
        const DEVICES: bool,
        const OBSERVED: bool,
    >(
        &mut self,
        vm: &Vm,
        budget: Option<u64>,
        options: StepOptions,
    ) -> Result<StepRun, StepRunError> {
        self.run_external_mmio::<KIND, STEPPED, DEVICES, OBSERVED>(
            vm,
            budget,
            options,
            &mut device::Run::unhandled(),
        )
    }
    #[cold]
    #[inline(always)]
    pub(super) fn run_external_mmio<
        const KIND: u8,
        const STEPPED: bool,
        const DEVICES: bool,
        const OBSERVED: bool,
    >(
        &mut self,
        vm: &Vm,
        budget: Option<u64>,
        options: StepOptions,
        devices: &mut device::Run<'_>,
    ) -> Result<StepRun, StepRunError> {
        if self.fault_entry.external.request.is_none() {
            return self.run_engine_devices_body::<KIND, STEPPED, DEVICES, OBSERVED, false>(
                vm, budget, options, devices,
            );
        }
        let scope = if KIND >= MACHINE_DISPATCH {
            self.prepare_external_mmio::<true>(vm)
        } else {
            self.prepare_external_mmio::<false>(vm)
        };
        let result = self.run_engine_devices::<KIND, STEPPED, DEVICES, OBSERVED, true>(
            vm, budget, options, devices,
        );
        drop(scope);
        let soft_stop = result.as_ref().is_ok_and(|run| {
            matches!(
                run.stop,
                StepStop::Exit(Exit::BudgetExhausted | Exit::Interrupted)
            )
        });
        let pending = soft_stop && !self.fault_entry.external.checked;
        if pending {
            let binding = &self.fault_entry.external;
            if binding
                .request
                .as_ref()
                .is_some_and(|request| request.rip == self.cpu.rip && request.cs == self.cpu.cs)
            {
                self.cpu.begin_mmio_retry(self.cpu.rip);
                self.restore_application_marker();
            }
        } else if !self.cpu.mmio_retry_active {
            let binding = &mut self.fault_entry.external;
            binding.request = None;
            binding.answer = None;
            binding.parts.clear();
            if KIND >= MACHINE_DISPATCH {
                self.device_cpu().state.external_mmio(false);
            }
        }
        if KIND == ALIAS_DISPATCH && !self.cpu.mmio_retry_active {
            self.clear_alias_retry();
        }
        result
    }
    #[cold]
    fn prepare_external_mmio<const MACHINE: bool>(&mut self, vm: &Vm) -> Scope {
        let marker = if MACHINE {
            None
        } else {
            peek_marker(&self.cpu)
        };
        if !MACHINE && marker.is_none() && self.fault_entry.external.answer.is_some() {
            let binding = &mut self.fault_entry.external;
            binding.answer = None;
            binding.checked = true;
        }
        if !MACHINE {
            take_marker(&mut self.cpu);
        }
        let mode = if MACHINE {
            self.machine_mmio_mode()
        } else {
            self.mode
        };
        let binding = &self.fault_entry.external;
        let valid = binding.request.as_ref().is_some_and(|request| {
            request.rip == self.cpu.rip
                && request.cs == self.cpu.cs
                && request.mode == mode
                && (MACHINE
                    || request.bytes.is_none_or(|(bytes, len)| {
                        let mut current = [0; 15];
                        let at = crate::lift::FetchAddr::for_mode(mode, self.cpu.rip, self.cpu.cs);
                        vm.mem.fetch_code(at.pa, &mut current[..len]) == Ok(len)
                            && current[..len] == bytes[..len]
                    }))
        });
        if !valid {
            self.cpu.clear_mmio_parts();
            let binding = &mut self.fault_entry.external;
            binding.answer = None;
            binding.parts.clear();
        } else {
            let binding = &self.fault_entry.external;
            if !binding.parts.is_empty() {
                let mut kept = 0;
                for i in 0..usize::from(self.cpu.mmio_parts_len) {
                    let entry = self.cpu.mmio_parts[i];
                    if binding
                        .parts
                        .iter()
                        .find(|p| p.0 == entry.0)
                        .is_none_or(|(_, t)| {
                            vm.mem.region_kind(t.addr, t.size) == Ok(crate::RegionKind::Trap)
                        })
                    {
                        self.cpu.mmio_parts[kept] = entry;
                        kept += 1;
                    }
                }
                self.cpu.mmio_parts_len = kept as u8;
            }
            let answer = binding
                .answer
                .zip(binding.request.as_ref())
                .map(|((_, value), request)| (value, request.transfer.write));
            if let Some((value, write)) = answer {
                if !self.cpu.mmio_retry_active {
                    self.cpu.begin_mmio_retry(self.cpu.rip);
                }
                self.cpu.pending_mmio_write = write;
                self.cpu.pending_mmio = (!write).then_some(value);
            }
        }
        Scope::enter(&mut self.fault_entry.external)
    }
    #[cold]
    pub(super) fn step_external_mmio(&mut self, vm: &Vm) -> StepResult {
        let scope = self.prepare_external_mmio::<false>(vm);
        let result = self.step_instruction_inner::<true>(vm);
        drop(scope);
        if matches!(result, StepResult::Continue) {
            self.device_cpu_mut().mmio = false;
            let binding = &mut self.fault_entry.external;
            binding.answer = None;
            binding.checked = true;
            binding.request = None;
            binding.parts.clear();
        }
        result
    }
    #[cold]
    fn restore_application_marker(&mut self) {
        if self.profile == ExecutionProfile::Machine {
            return;
        }
        let binding = &self.fault_entry.external;
        if let Some(((generation, value), request)) = binding.answer.zip(binding.request.as_ref()) {
            let marker = marker_key(request.transfer, request.mode);
            let write = request.transfer.write;
            self.cpu.pending_mmio_write = write;
            self.cpu.pending_mmio = (!write).then_some(value);
            self.cpu.record_mmio_part(self.cpu.rip, marker, generation);
        }
    }
    #[cold]
    pub(super) fn abandon_external_mmio(&mut self) {
        if self.profile == ExecutionProfile::Application(CpuMode::Real16) {
            self.clear_alias_retry();
        }
        let binding = &mut self.fault_entry.external;
        binding.answer = None;
        binding.request = None;
        binding.parts.clear();
        self.device_cpu_mut().mmio = false;
        self.device_cpu().state.external_mmio(false);
        self.refresh_device_pending();
    }
}

#[inline(always)]
pub(crate) fn read(cpu: &mut CpuState, addr: u64, size: u8, bound: bool) -> Option<u64> {
    if !bound {
        return cpu.pending_mmio.take();
    }
    if cpu.pending_mmio.is_some() && matches(cpu, addr, size, false) {
        cpu.pending_mmio.take()
    } else {
        None
    }
}
#[inline(always)]
pub(crate) fn matching(cpu: &mut CpuState, addr: u64, size: u8, write: bool, bound: bool) -> bool {
    !bound || matches(cpu, addr, size, write)
}

fn marker_key(transfer: Transfer, mode: CpuMode) -> u64 {
    let mode = match mode {
        CpuMode::Long64 => 0,
        CpuMode::Compat32 => 1,
        CpuMode::Real16 => 2,
    };
    (1 << 62)
        | ((2 + mode * 2 + ((transfer.addr >> 56) & 1)) << 59)
        | (u64::from(transfer.size.trailing_zeros() & 3) << 57)
        | (u64::from(transfer.write) << 56)
        | (transfer.addr & ((1 << 56) - 1))
}
fn peek_marker(cpu: &CpuState) -> Option<(Transfer, CpuMode, u64)> {
    let n = usize::from(cpu.mmio_parts_len);
    let &(key, generation) = cpu.mmio_parts.get(n.checked_sub(1)?)?;
    let mode_sign = (key >> 59) & 7;
    if key >> 62 != 1 || mode_sign < 2 {
        return None;
    }
    let addr = (key & ((1 << 56) - 1))
        | if mode_sign & 1 != 0 {
            u64::MAX << 56
        } else {
            0
        };
    let mode = match (mode_sign - 2) / 2 {
        0 => CpuMode::Long64,
        1 => CpuMode::Compat32,
        _ => CpuMode::Real16,
    };
    Some((
        Transfer {
            addr,
            size: 1 << ((key >> 57) & 3),
            write: key & (1 << 56) != 0,
        },
        mode,
        generation,
    ))
}
#[cold]
pub(crate) fn standalone<const ROUTED: bool>(
    mem: &Memory,
    cpu: &mut CpuState,
    mode: CpuMode,
    scratch: &mut impl crate::interp::ScratchBuffer,
    info: &mut crate::interp::RetireInfo,
) -> Option<StepResult> {
    let (transfer, owner_mode, generation) = take_marker(cpu)?;
    if mode != owner_mode || !cpu.owns_mmio_retry(cpu.rip) {
        cpu.clear_mmio_parts();
        return None;
    }
    let mut binding = Binding {
        generation,
        request: Some(Request {
            generation,
            transfer,
            rip: cpu.rip,
            cs: cpu.cs,
            mode,
            bytes: None,
        }),
        answer: Some((generation, 0)),
        ..Default::default()
    };
    let scope = Scope::enter(&mut binding);
    let result = crate::interp::step_one_mode::<ROUTED, true>(mem, cpu, mode, scratch, info);
    drop(scope);
    Some(result)
}

impl Binding {
    pub(super) fn has_request(&self) -> bool {
        self.request.is_some()
    }
}

fn take_marker(cpu: &mut CpuState) -> Option<(Transfer, CpuMode, u64)> {
    let marker = peek_marker(cpu)?;
    cpu.mmio_parts_len -= 1;
    Some(marker)
}
