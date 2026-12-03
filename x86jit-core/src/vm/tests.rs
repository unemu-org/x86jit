use crate::AccessKind;

#[test]
fn real16_slices_ignore_previous_scratch_values() {
    fn setup() -> (Vm, Vcpu) {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_mode(CpuMode::Real16);
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        let mut code = vec![
            0xb8, 0x34, 0x12, // mov ax,0x1234
            0xb4, 0xab, // mov ah,0xab
            0x01, 0xd8, // add ax,bx
            0xd1, 0xe0, // shl ax,1
            0xa3, 0, 0x30, // mov [0x3000],ax
            0x50, 0x5b, // push ax; pop bx
            0xbe, 0, 0x30, // mov si,0x3000
            0xbf, 0, 0x40, // mov di,0x4000
            0xb9, 4, 0, // mov cx,4
            0xf3, 0xa5, // rep movsw
        ];
        let back = (-(code.len() as i16 + 3)).to_le_bytes();
        code.extend_from_slice(&[0xe9, back[0], back[1]]);
        vm.write_bytes(0x1000, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Cs, 0x100);
        cpu.set_reg(Reg::Rsp, 0x8000);
        cpu.set_reg(Reg::Rax, 0xdead_beef_0000_0000);
        cpu.set_reg(Reg::Rbx, 0xcafe_babe_0000_0000);
        cpu.interp_scratch.grow(4096);
        (vm, cpu)
    }
    let (zero_vm, mut zero) = setup();
    let (dirty_vm, mut dirty) = setup();
    zero.interp_scratch.fill_before_block = Some(0);
    dirty.interp_scratch.fill_before_block = Some(0xa5a5_5a5a_dead_beef);
    for budget in [0, 1, 7, 64, 256].into_iter().cycle().take(100) {
        let a = zero
            .run_steps(&zero_vm, budget, StepOptions::default())
            .unwrap();
        let b = dirty
            .run_steps(&dirty_vm, budget, StepOptions::default())
            .unwrap();
        assert_eq!(a.steps(), budget);
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert_eq!(format!("{:?}", zero.cpu), format!("{:?}", dirty.cpu));
        assert_eq!(zero.retired_instructions(), dirty.retired_instructions());
        let mut a = [0; 0x6000];
        let mut b = [0; 0x6000];
        zero_vm.read_bytes(0x2000, &mut a).unwrap();
        dirty_vm.read_bytes(0x2000, &mut b).unwrap();
        assert_eq!(a, b);
    }
    assert!(dirty.interp_scratch.block_entries > 100);
    assert_eq!(
        zero.interp_scratch.block_entries,
        dirty.interp_scratch.block_entries
    );
}

fn scratch_pair(code: &[u8]) -> [(Vm, Vcpu); 2] {
    [0, 0xa5a5_5a5a_dead_beef].map(|pattern| {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_mode(CpuMode::Real16);
        for page in (0..0x10000).step_by(4096) {
            vm.map(page, 4096, Prot::RWX, RegionKind::Ram).unwrap();
        }
        vm.write_bytes(0x1000, code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Cs, 0x100);
        cpu.set_reg(Reg::Ss, 0x200);
        cpu.set_reg(Reg::Rsp, 0x800);
        cpu.interp_scratch.fill_before_block = Some(pattern);
        (vm, cpu)
    })
}

fn compare_scratch_steps(pair: &mut [(Vm, Vcpu); 2], budget: u64) -> StepRun {
    let [(a_vm, a), (b_vm, b)] = pair;
    let left = a.run_steps(a_vm, budget, StepOptions::default()).unwrap();
    let right = b.run_steps(b_vm, budget, StepOptions::default()).unwrap();
    assert_eq!(format!("{left:?}"), format!("{right:?}"));
    assert_eq!(format!("{:?}", a.cpu), format!("{:?}", b.cpu));
    assert_eq!(a.retired_instructions(), b.retired_instructions());
    assert_eq!((a.sti_shadow, a.ss_shadow), (b.sti_shadow, b.ss_shadow));
    assert_eq!(
        a.interp_scratch.block_entries,
        b.interp_scratch.block_entries
    );
    left
}

fn compare_scratch_memory(pair: &[(Vm, Vcpu); 2], addr: u64, len: usize) {
    let mut left = vec![0; len];
    let mut right = vec![0; len];
    pair[0].0.read_bytes(addr, &mut left).unwrap();
    pair[1].0.read_bytes(addr, &mut right).unwrap();
    assert_eq!(left, right);
}

#[test]
fn poisoned_scratch_fault_retry_and_x87() {
    // Fault atomicity/restart: SDM Vol 3A §7.5; x87 memory and pointer
    // state: Vol 1 §§8.1.8, 8.6. Compare zeroed and poisoned block entries.
    for (code, ip, access) in [
        (
            &[0xb8, 0x34, 0x12, 0xa3, 0, 0x70, 0x43, 0xf4][..],
            3,
            AccessKind::Write,
        ),
        // fld1; fadd dword [0x7000]; fstp dword [0x6000]; hlt
        (
            &[0xd9, 0xe8, 0xd8, 6, 0, 0x70, 0xd9, 0x1e, 0, 0x60, 0xf4],
            2,
            AccessKind::Read,
        ),
        // fld1; fstp dword [0x7000]; hlt
        (
            &[0xd9, 0xe8, 0xd9, 0x1e, 0, 0x70, 0xf4],
            2,
            AccessKind::Write,
        ),
        // fld1; o32 fnstenv [0x7000]; hlt
        (
            &[0xd9, 0xe8, 0x66, 0xd9, 0x36, 0, 0x70, 0xf4],
            2,
            AccessKind::Write,
        ),
    ] {
        let mut pair = scratch_pair(code);
        for (vm, _) in &mut pair {
            vm.unmap(0x7000, 4096).unwrap();
        }
        for attempt in 0..2 {
            let result = compare_scratch_steps(&mut pair, 16);
            assert_eq!(result.steps(), u64::from(attempt == 0));
            assert!(
                matches!(result.stop(), StepStop::Exit(Exit::UnmappedMemory {
                addr: 0x7000, access: actual, ..
            }) if *actual == access),
                "{result:?}"
            );
            assert_eq!(pair[0].1.reg(Reg::Rip), ip);
        }
        for (vm, _) in &mut pair {
            vm.map(0x7000, 4096, Prot::RW, RegionKind::Ram).unwrap();
            vm.write_bytes(0x7000, &2.0_f32.to_le_bytes()).unwrap();
        }
        let result = compare_scratch_steps(&mut pair, 16);
        assert!(matches!(result.stop(), StepStop::Exit(Exit::Hlt)));
        compare_scratch_memory(&pair, 0x6000, 0x1000);
        compare_scratch_memory(&pair, 0x7000, 0x1000);
        if access == AccessKind::Read {
            let mut value = [0; 4];
            pair[0].0.read_bytes(0x6000, &mut value).unwrap();
            assert_eq!(f32::from_le_bytes(value), 3.0);
        }
        assert!(pair[1].1.interp_scratch.block_entries >= 3);
    }
}

#[test]
fn poisoned_scratch_mmio_read_write_retries() {
    // mov ax,[0x7000]; add ax,1; mov [0x7002],ax; hlt
    let mut pair = scratch_pair(&[0xa1, 0, 0x70, 0x83, 0xc0, 1, 0xa3, 2, 0x70, 0xf4]);
    for (vm, _) in &mut pair {
        vm.unmap(0x7000, 4096).unwrap();
        vm.map(0x7000, 4096, Prot::RW, RegionKind::Trap).unwrap();
    }
    let result = compare_scratch_steps(&mut pair, 16);
    assert_eq!(result.steps(), 0);
    assert!(matches!(
        result.stop(),
        StepStop::Exit(Exit::MmioRead {
            addr: 0x7000,
            size: 2,
            ..
        })
    ));
    for (_, cpu) in &mut pair {
        cpu.complete_mmio_read(0x1234);
    }
    compare_scratch_steps(&mut pair, 0);
    let result = compare_scratch_steps(&mut pair, 16);
    assert_eq!(result.steps(), 2);
    assert!(matches!(
        result.stop(),
        StepStop::Exit(Exit::MmioWrite {
            addr: 0x7002,
            size: 2,
            value: 0x1235,
            ..
        })
    ));
    for (_, cpu) in &mut pair {
        cpu.complete_mmio_write();
    }
    compare_scratch_steps(&mut pair, 0);
    let result = compare_scratch_steps(&mut pair, 16);
    assert_eq!(result.steps(), 2);
    assert!(matches!(result.stop(), StepStop::Exit(Exit::Hlt)));
    assert_eq!(pair[0].1.reg(Reg::Rax), 0x1235);
    assert!(pair[1].1.interp_scratch.block_entries >= 3);
}

#[test]
fn poisoned_scratch_delivered_divide_and_x87_faults() {
    // SDM Vol 3A §7.5; Vol 1 §8.6: #DE and pending #MF delivery.
    for (code, vector) in [(&[0xf6, 0xf3][..], 0), (&[0x9b][..], 16)] {
        let mut pair = scratch_pair(code);
        for (vm, cpu) in &mut pair {
            vm.write_bytes(vector * 4, &[0, 0, 0, 3]).unwrap();
            vm.write_bytes(0x3000, &[0x43, 0xf4]).unwrap(); // inc bx; hlt
            if vector == 16 {
                cpu.cpu.fpu_cw &= !1;
                cpu.cpu.fpu_sw = 0x81;
            }
        }
        let result = compare_scratch_steps(&mut pair, 16);
        assert!(matches!(result.stop(), StepStop::Exit(Exit::Hlt)));
        assert_eq!(result.steps(), 2);
        assert_eq!(pair[0].1.reg(Reg::Rbx), 1);
        compare_scratch_memory(&pair, 0x2000, 0x1000);
        assert!(pair[1].1.interp_scratch.block_entries >= 2);
    }
}

#[test]
fn private_strides_spread_across_sets() {
    for base in [0x10000_u64, 0xffff_8000_0001_0000] {
        for stride in [16, 4096, 65536, 1 << 20, 4 << 20, 16 << 20] {
            let spread: std::collections::HashSet<_> = (0..64)
                .map(|i| Vcpu::fast_index(base + i * stride))
                .collect();
            assert!(
                spread.len() >= 48,
                "base={base:x} stride={stride} spread={}",
                spread.len()
            );
        }
    }
}

#[test]
fn invalidation_before_private_probe_or_publication_never_resurrects_ibtc() {
    struct IndirectBackend;
    unsafe extern "C" fn indirect(cpu: *mut u8, mem: *mut u8) -> u64 {
        // SAFETY: the dispatcher supplies live CpuState/MemCtx pointers.
        unsafe {
            let cpu = &mut *(cpu as *mut CpuState);
            let mem = &mut *(mem as *mut MemCtx);
            mem.link_slot = cpu.gpr[1];
            cpu.rip = 0x2000;
        }
        RET_IBTC_MISS
    }
    // SAFETY: returned code and lifetime operations obey the Backend contract; interpreter-only paths return no code.
    unsafe impl Backend for IndirectBackend {
        fn materialize(
            &self,
            ir: &IrBlock,
            _: MemConsistency,
            _: Option<(u64, u64)>,
            _: u64,
        ) -> CachedBlock {
            CachedBlock::Compiled {
                entry: unsafe {
                    // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
                    CompiledPtr::new(if ir.guest_start == 0x1000 {
                        indirect as *const u8
                    } else {
                        source_two as *const u8
                    })
                },
            }
        }
    }
    for after_probe in [false, true] {
        let mut vm = Vm::with_backend(VmConfig::flat(0x4000), Box::new(IndirectBackend));
        vm.map(0x1000, 0x2000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, &[0xf4]).unwrap();
        vm.write_bytes(0x2000, &[0xf4]).unwrap();
        let key = BlockKey::new(0x2000, CpuMode::Long64);
        let old = unsafe {
            // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
            CompiledPtr::new(source_one as *const u8)
        };
        vm.cache.insert(
            key,
            CachedBlock::Compiled { entry: old },
            vec![(0x2000, 1)],
            |_| {},
        );
        let vm = Arc::new(vm);
        let slot = Arc::new(AtomicU64::new(0));
        let mut cpu = vm.new_vcpu();
        cpu.fast_put(0x2000, old);
        cpu.set_reg(Reg::Rcx, Arc::as_ptr(&slot) as u64);
        cpu.set_reg(Reg::Rip, 0x1000);
        cpu.ibtc_test_hook = Some(Box::new({
            let vm = vm.clone();
            let slot = slot.clone();
            move |probed| {
                if probed == after_probe {
                    assert_eq!(
                        vm.cache.invalidate_overlapping(0x2000, 0x2001, || {}),
                        vec![key]
                    );
                    slot.store(0, Ordering::Relaxed);
                }
            }
        }));
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rax), 2, "stale target executed");
        assert_eq!(
            slot.load(Ordering::Acquire),
            0,
            "stale descriptor republished"
        );
        cpu.fast_clear();
        assert_eq!(slot.load(Ordering::Acquire), 0);
    }
}

#[test]
fn private_two_way_replacement_promotes_hits_and_flushes_both_ways() {
    let vm = Vm::new(VmConfig::flat(4096));
    let mut cpu = vm.new_vcpu();
    let keys: Vec<_> = (0..0x10000)
        .filter(|&rip| Vcpu::fast_index(rip) == Vcpu::fast_index(0))
        .take(3)
        .collect();
    assert_eq!(keys.len(), 3);
    let entry = unsafe {
        // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
        CompiledPtr::new(std::ptr::dangling())
    };
    assert!(cpu.fast_get(0).is_none());
    cpu.fast_put(keys[0], entry);
    cpu.fast_put(keys[1], entry);
    cpu.fast_put(keys[1], entry); // Reinstalling must not consume a second way.
    assert!(cpu.fast_get(keys[1]).is_some());
    cpu.fast_put(keys[2], entry);
    assert!(cpu.fast_get(keys[0]).is_none());
    for _ in 0..1000 {
        assert!(cpu.fast_get(keys[1]).is_some());
        assert!(cpu.fast_get(keys[2]).is_some());
    }
    cpu.fast_put(keys[1], entry); // Reinstalling MRU preserves the other way.
    assert!(cpu.fast_get(keys[2]).is_some());
    cpu.fast_clear();
    for key in keys {
        assert!(cpu.fast_get(key).is_none());
    }
    assert!(cpu.fast.iter().all(|e| e.entry.address().is_null()));
    assert_eq!(std::mem::size_of_val(&*cpu.fast), 48 * 1024);
}

#[test]
fn legacy_ir_is_rejected_before_application_backend_and_region_formation() {
    use crate::legacy::{CpuGeneration, LegacyCpuModel};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    struct Probe(AtomicU64);
    // SAFETY: returned code and lifetime operations obey the Backend contract; interpreter-only paths return no code.
    unsafe impl Backend for Probe {
        fn materialize(
            &self,
            _: &IrBlock,
            _: MemConsistency,
            _: Option<(u64, u64)>,
            _: u64,
        ) -> CachedBlock {
            self.0.fetch_add(1, Ordering::Relaxed);
            panic!("legacy IR entered backend");
        }
    }
    let context = crate::derive_legacy_context(
        LegacyCpuModel {
            generation: CpuGeneration::I386,
            model_semantics_id: 1,
        },
        &CpuState::legacy_real_entry([0; 6]),
    )
    .unwrap();
    let ir = IrBlock {
        mode: CpuMode::Compat32,
        guest_start: 0,
        ops: Vec::new(),
        temp_count: 0,
        guest_len: 0,
        icount: 0,
        legacy_context: Some(context),
        link_exit: false,
    };
    let region = IrRegion {
        entry: 0,
        blocks: vec![ir.clone()],
        has_loop: true,
    };
    let backend = Probe(AtomicU64::new(0));
    assert!(
        catch_unwind(AssertUnwindSafe(|| backend.materialize_with_mxcsr(
            &ir,
            MemConsistency::Fast,
            None,
            0,
            0
        )))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| backend.materialize_with_split_stores(
            &ir,
            MemConsistency::Fast,
            None,
            0,
            0,
            true
        )))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| backend.materialize_region_with_mxcsr(
            &region,
            MemConsistency::Fast,
            None,
            0,
            0
        )))
        .is_err()
    );
    assert!(catch_unwind(AssertUnwindSafe(|| backend
        .materialize_region_with_split_stores(
            &region,
            MemConsistency::Fast,
            None,
            0,
            0,
            true
        )))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| crate::lift::static_succs(&ir))).is_err());
    assert_eq!(backend.0.load(Ordering::Relaxed), 0);
}

#[test]
fn unsupported_irq_preserves_the_exact_queued_vector() {
    for mode in [CpuMode::Compat32, CpuMode::Long64] {
        let mut vm = Vm::new(VmConfig::flat(4096));
        vm.set_cpu_mode(mode);
        let mut cpu = vm.new_vcpu();
        cpu.inject_irq(0x41);
        cpu.inject_irq(0x82);
        for budget in [Some(1), None] {
            assert!(matches!(
                cpu.run(&vm, budget),
                Exit::UnsupportedSystemContext {
                    operation: UnsupportedSystemOperation::ApplicationIrqDelivery,
                    ..
                }
            ));
            assert_eq!(cpu.pending_irq, Some(0x82));
        }
    }
}

#[test]
fn irq_refusal_clears_evidence_from_the_previous_run() {
    for mode in [CpuMode::Compat32, CpuMode::Long64] {
        for interrupted in [false, true] {
            let mut vm = Vm::new(VmConfig::flat(0x2000));
            vm.set_cpu_mode(mode);
            vm.map(0, 0x2000, Prot::RWX, RegionKind::Ram).unwrap();
            vm.write_bytes(0x1000, &[0x0f, 0x05, 0xf4]).unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu.rip = 0x1000;
            if interrupted {
                cpu.exit_request().request_exit();
                assert!(matches!(cpu.run(&vm, None), Exit::Interrupted));
                assert!(cpu.interruption_evidence().is_some());
            } else {
                assert!(matches!(cpu.run(&vm, None), Exit::Syscall));
                assert!(cpu.syscall_evidence().is_some());
            }
            cpu.cpu.pending_mmio = Some(42);
            cpu.cpu.pending_port_in = Some(1);
            cpu.cpu.mmio_retry_active = true;
            cpu.inject_irq(0x82);
            let state = format!("{:?}", cpu.cpu);
            let retired = cpu.retired_instructions();
            let executed = cpu.executed_instructions();
            let mut bytes = vec![0; 0x2000];
            vm.read_bytes(0, &mut bytes).unwrap();
            assert!(matches!(
                cpu.run(&vm, None),
                Exit::UnsupportedSystemContext {
                    operation: UnsupportedSystemOperation::ApplicationIrqDelivery,
                    ..
                }
            ));
            assert!(cpu.syscall_evidence().is_none());
            assert!(cpu.interruption_evidence().is_none());
            assert_eq!(cpu.pending_irq, Some(0x82));
            assert_eq!(format!("{:?}", cpu.cpu), state);
            assert_eq!(cpu.retired_instructions(), retired);
            assert_eq!(cpu.executed_instructions(), executed);
            let mut after = vec![0; 0x2000];
            vm.read_bytes(0, &mut after).unwrap();
            assert_eq!(after, bytes);
        }
    }
}

use super::*;

const SOURCE_ENTRY: u64 = 0x1000;
const SOURCE_SUCCESSOR: u64 = 0x3000;

// A deterministic compiler for the fixture's result. Executing a stale
// publication returns 1, while a fresh publication returns 2.
unsafe extern "C" fn source_one(cpu: *mut u8, _: *mut u8) -> u64 {
    // SAFETY: the dispatcher supplies a live CpuState per the compiled ABI.
    unsafe { (*(cpu as *mut CpuState)).gpr[0] = 1 };
    RET_HLT
}

unsafe extern "C" fn source_two(cpu: *mut u8, _: *mut u8) -> u64 {
    // SAFETY: the dispatcher supplies a live CpuState per the compiled ABI.
    unsafe { (*(cpu as *mut CpuState)).gpr[0] = 2 };
    RET_HLT
}

struct SourceBackend {
    regions: bool,
    values: Arc<Mutex<Vec<u64>>>,
    ready: Mutex<Vec<TierUpFinished>>,
}

impl SourceBackend {
    fn compile<'a>(&self, blocks: impl Iterator<Item = &'a IrBlock>) -> CachedBlock {
        let value = blocks
            .flat_map(|b| &b.ops)
            .find_map(|op| match op {
                crate::IrOp::WriteReg {
                    reg: Reg::Rax,
                    src: crate::Val::Imm(v),
                    ..
                } => Some(*v),
                _ => None,
            })
            .expect("fixture writes a constant result");
        self.values.lock().unwrap().push(value);
        CachedBlock::Compiled {
            entry: unsafe {
                // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
                CompiledPtr::new(match value {
                    1 => source_one as *const u8,
                    2 => source_two as *const u8,
                    _ => panic!("unexpected fixture result"),
                })
            },
        }
    }
}

// SAFETY: returned code and lifetime operations obey the Backend contract; interpreter-only paths return no code.

unsafe impl Backend for SourceBackend {
    fn region_caps(&self) -> Option<RegionCaps> {
        self.regions.then_some(RegionCaps {
            max_blocks: 8,
            max_icount: 128,
        })
    }

    fn materialize(
        &self,
        ir: &IrBlock,
        _: MemConsistency,
        _: Option<(u64, u64)>,
        _: u64,
    ) -> CachedBlock {
        self.compile(std::iter::once(ir))
    }

    fn materialize_region(
        &self,
        region: &IrRegion,
        _: MemConsistency,
        _: Option<(u64, u64)>,
        _: u64,
    ) -> CachedBlock {
        self.compile(region.blocks.iter())
    }

    fn tier_up_async(&self, req: TierUpRequest) -> TierUpSubmit {
        let block = match &req.unit {
            TierUpUnit::Block(ir) => self.compile(std::iter::once(ir.as_ref())),
            TierUpUnit::Region(region) => {
                assert!(region
                    .blocks
                    .iter()
                    .any(|b| b.guest_start == SOURCE_SUCCESSOR));
                self.compile(region.blocks.iter())
            }
        };
        self.ready.lock().unwrap().push(TierUpFinished {
            pc: req.pc,
            mxcsr_mode: req.mxcsr_mode,
            block,
            compile_failure: None,
            spans: req.spans,
            epoch: req.epoch,
        });
        TierUpSubmit::Queued
    }

    fn tier_up_finished(&self) -> Vec<TierUpFinished> {
        std::mem::take(&mut *self.ready.lock().unwrap())
    }
}

#[test]
fn persistent_barrier_failure_runs_uncached_and_refetches() {
    for regions in [false, true] {
        let values = Arc::new(Mutex::new(Vec::new()));
        // Model a successful construction probe on every host, followed by
        // a thread-local EPERM (e.g. a filter installed on the lifting thread).
        let mut vm = crate::with_barrier_success(|| {
            Vm::with_backend(
                VmConfig::flat(0x5000),
                Box::new(SourceBackend {
                    regions,
                    values: values.clone(),
                    ready: Mutex::new(Vec::new()),
                }),
            )
        });
        vm.map(0, 0x5000, Prot::RWX, RegionKind::Ram).unwrap();
        let mut cpu = vm.new_vcpu();
        let before = vm.memory_stats().source_barrier_failures;
        crate::with_barrier_flush_failure(|| {
            for value in 1..=3 {
                vm.write_bytes(SOURCE_ENTRY, &[0xb8, value, 0, 0, 0, 0xf4])
                    .unwrap();
                cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
                assert!(matches!(cpu.run(&vm, Some(16)), Exit::Hlt));
                assert_eq!(cpu.reg(Reg::Rax), u64::from(value));
                let stats = vm.memory_stats();
                assert_eq!(stats.source_barrier_mode, crate::SourceBarrierMode::Process);
                assert_eq!(stats.source_barrier_failures - before, u64::from(value) * 3);
                assert_eq!(stats.source_barrier_last_errno, Some(1));
                assert_eq!(stats.source_barrier_uncached_executions, u64::from(value));
                assert_eq!(stats.cache.interpreted_entries, 0);
                assert_eq!(stats.cache.compiled_entries, 0);
                assert_eq!(stats.cache.region_entries, 0);
                assert!(!vm.mem.is_code_page(1));
            }
        });
        assert!(values.lock().unwrap().is_empty(), "fallback never compiles");
    }
}

#[test]
fn failed_region_barrier_neither_compiles_nor_submits_successors() {
    for background in [false, true] {
        let values = Arc::new(Mutex::new(Vec::new()));
        let mut vm = crate::with_barrier_success(|| {
            Vm::with_backend(
                VmConfig::flat(0x5000),
                Box::new(SourceBackend {
                    regions: true,
                    values: values.clone(),
                    ready: Mutex::new(Vec::new()),
                }),
            )
        });
        vm.map(0, 0x5000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(SOURCE_ENTRY, &[0xe9, 0xfb, 0x1f, 0, 0])
            .unwrap();
        vm.write_bytes(
            SOURCE_SUCCESSOR,
            &[
                0xb8, 2, 0, 0, 0, 0xff, 0xc9, 0x0f, 0x85, 0xf3, 0xdf, 0xff, 0xff, 0xf4,
            ],
        )
        .unwrap();
        if background {
            vm.set_tier_up_after(Some(1));
            vm.set_tier_up_background(true);
            crate::with_barrier_success(|| {
                let ir = crate::lift::lift_block(
                    &vm.mem,
                    FetchAddr::flat(SOURCE_ENTRY),
                    CpuMode::Long64,
                )
                .unwrap();
                let span = (SOURCE_ENTRY, ir.guest_len);
                vm.cache.insert(
                    BlockKey::new(SOURCE_ENTRY, CpuMode::Long64),
                    CachedBlock::Interpreted(Arc::new(ir)),
                    vec![span],
                    |_| vm.mem.mark_code(span.0, span.1),
                );
            });
        }
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
        cpu.set_reg(Reg::Rcx, 2);
        crate::with_barrier_flush_failure(|| {
            assert!(matches!(cpu.run(&vm, Some(32)), Exit::Hlt));
        });
        assert_eq!(cpu.reg(Reg::Rax), 2);
        let stats = vm.memory_stats();
        assert_eq!(stats.source_barrier_mode, crate::SourceBarrierMode::Process);
        assert!(stats.source_barrier_uncached_executions > 0);
        assert_eq!(stats.cache.interpreted_entries, u64::from(background));
        assert_eq!(stats.cache.compiled_entries + stats.cache.region_entries, 0);
        assert_eq!(stats.cache.tier_bg_submitted, 0);
        assert!(!vm.mem.is_code_page(SOURCE_SUCCESSOR >> 12));
        assert!(values.lock().unwrap().is_empty());
    }
}

#[test]
fn buffered_store_missed_tag_is_validated_before_execution() {
    buffered_store_missed_tag(false);
}

#[test]
fn degraded_buffered_store_missed_tag_is_validated_before_execution() {
    crate::with_barrier_unavailable(|| buffered_store_missed_tag(true));
}

fn buffered_store_missed_tag(degraded: bool) {
    let mut vm = Vm::new(VmConfig::flat(0x5000));
    if degraded {
        let stats = vm.memory_stats();
        assert_eq!(
            stats.source_barrier_mode,
            crate::SourceBarrierMode::Degraded
        );
        assert_eq!(stats.source_barrier_failures, 1);
        assert_eq!(stats.source_barrier_last_errno, Some(1));
    }
    vm.map(0, 0x5000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(SOURCE_ENTRY, &[0xb8, 1, 0, 0, 0, 0xf4])
        .unwrap();
    // Rust synchronization cannot keep a real store buffered across a
    // deterministic handshake. Model that visibility separately: the writer's
    // post-store check runs while untagged, while its byte becomes visible
    // only when the process barrier drains the modeled store buffer.
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert!(!vm.mem.is_code_page(1));
                vm.mem.note_write(SOURCE_ENTRY + 1, 1);
                assert!(!vm.mem.has_dirty_code());
                *vm.mem.source_barrier_hook.lock().unwrap() = Some(|mem| {
                    assert!(mem.is_code_page(1));
                    // SAFETY: one mapped byte, no concurrent access during this hook.
                    unsafe {
                        crate::memory::atomic_store_le(
                            mem.host_base().add(SOURCE_ENTRY as usize + 1).cast_mut(),
                            2,
                            1,
                        );
                    }
                });
            })
            .join()
            .unwrap();
    });
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
    assert!(matches!(cpu.run(&vm, Some(100)), Exit::Hlt));
    assert_eq!(cpu.reg(Reg::Rax), 2);
    assert_eq!(vm.mem.source_barriers.load(Ordering::Relaxed), 1);
    cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
    assert!(matches!(cpu.run(&vm, Some(100)), Exit::Hlt));
    assert_eq!(cpu.reg(Reg::Rax), 2);
}

#[test]
fn source_publication_races_repeated_writes() {
    source_publication_writes();
}

#[test]
fn degraded_source_publication_races_repeated_writes() {
    crate::with_barrier_unavailable(source_publication_writes);
}

fn source_publication_writes() {
    let mut vm = Vm::new(VmConfig::flat(0x5000));
    vm.map(0, 0x5000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(SOURCE_ENTRY, &[0xb8, 1, 0, 0, 0, 0xf4])
        .unwrap();
    let mut cpu = vm.new_vcpu();
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            for i in 0..10_000 {
                vm.write_bytes(SOURCE_ENTRY + 1, &[1 + (i & 1) as u8])
                    .unwrap();
                if i % 16 == 0 {
                    std::thread::yield_now();
                }
            }
        });
        for _ in 0..1_000 {
            cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
            assert!(matches!(cpu.run(&vm, Some(100)), Exit::Hlt));
            assert!((1..=2).contains(&cpu.reg(Reg::Rax)));
        }
        writer.join().unwrap();
    });
    for _ in 0..3 {
        cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
        assert!(matches!(cpu.run(&vm, Some(100)), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rax), 2);
    }
}

#[test]
fn discarded_region_successors_and_lookahead_release_tags() {
    let mut vm = Vm::new(VmConfig::flat(0x5000));
    vm.map(0, 0x5000, Prot::RWX, RegionKind::Ram).unwrap();
    // A conditional entry has a valid successor and an unsupported WBINVD.
    vm.write_bytes(SOURCE_ENTRY, &[0x0f, 0x84, 0xfa, 0x1f, 0, 0])
        .unwrap();
    vm.write_bytes(SOURCE_ENTRY + 6, &[0xf4]).unwrap();
    vm.write_bytes(SOURCE_SUCCESSOR, &[0x0f, 0x09]).unwrap();
    {
        let source = crate::memory::LiftSource::new(&vm.mem);
        let region = lift_region_watched(
            &vm.mem,
            SOURCE_ENTRY,
            RegionCaps {
                max_blocks: 8,
                max_icount: 100,
            },
            CpuMode::Long64,
            &mut None,
            &source,
        )
        .unwrap();
        assert!(vm.mem.is_code_page(3));
        assert!(!region
            .blocks
            .iter()
            .any(|b| b.guest_start == SOURCE_SUCCESSOR));
        for (start, len) in region.spans() {
            vm.mem.mark_code(start, len);
        }
        // A multi-page lift batches all new tags behind one barrier.
        assert_eq!(vm.mem.source_barriers.load(Ordering::Relaxed), 1);
    }
    assert!(vm.mem.is_code_page(1));
    assert!(!vm.mem.is_code_page(3));
    vm.write_bytes(SOURCE_SUCCESSOR, &[0x90]).unwrap();
    assert!(!vm.mem.has_dirty_code());
    // Candidacy probes have no persistent owner, even on success.
    let mut fresh = Memory::new(MemoryModel::Flat { size: 0x5000 });
    fresh.map(0, 0x5000, Prot::RWX, RegionKind::Ram).unwrap();
    fresh.write_bytes(0x1fff, &[0xf4, 0x90]).unwrap();
    crate::lift::lift_block(&fresh, FetchAddr::flat(0x1fff), CpuMode::Long64).unwrap();
    assert!(!fresh.is_code_page(1));
    assert!(!fresh.is_code_page(2));
}

#[test]
fn overlapping_lifts_keep_tags_until_last_owner() {
    let mem = Memory::new(MemoryModel::Flat { size: 0x5000 });
    let first = crate::memory::LiftSource::new(&mem);
    let second = crate::memory::LiftSource::new(&mem);
    first.watch(SOURCE_SUCCESSOR, 1);
    second.watch(SOURCE_SUCCESSOR, 1);
    drop(first);
    assert!(mem.is_code_page(3));
    mem.clear_code_page(3);
    assert!(mem.is_code_page(3));
    drop(second);
    assert!(!mem.is_code_page(3));
}

fn source_race(background: bool, regions: bool, drain: bool) {
    let values = Arc::new(Mutex::new(Vec::new()));
    let mut vm = Vm::with_backend(
        VmConfig::flat(0x5000),
        Box::new(SourceBackend {
            regions,
            values: values.clone(),
            ready: Mutex::new(Vec::new()),
        }),
    );
    vm.map(0, 0x5000, Prot::RWX, RegionKind::Ram).unwrap();
    if background {
        vm.set_tier_up_after(Some(1));
        vm.set_tier_up_background(true);
    }
    if regions {
        // Entry jumps to a different, initially untagged page. The successor
        // sets the result, decrements ECX and loops to the entry, then halts.
        vm.write_bytes(SOURCE_ENTRY, &[0xe9, 0xfb, 0x1f, 0, 0])
            .unwrap();
        vm.write_bytes(
            SOURCE_SUCCESSOR,
            &[
                0xb8, 1, 0, 0, 0, 0xff, 0xc9, 0x0f, 0x85, 0xf3, 0xdf, 0xff, 0xff, 0xf4,
            ],
        )
        .unwrap();
    } else {
        vm.write_bytes(SOURCE_ENTRY, &[0xb8, 1, 0, 0, 0, 0xf4])
            .unwrap();
    }
    let source = if regions {
        SOURCE_SUCCESSOR
    } else {
        SOURCE_ENTRY
    };
    if background {
        let ir = crate::lift::lift_block(&vm.mem, FetchAddr::flat(SOURCE_ENTRY), CpuMode::Long64)
            .unwrap();
        let span = (SOURCE_ENTRY, ir.guest_len);
        vm.cache.insert(
            BlockKey::new(SOURCE_ENTRY, CpuMode::Long64),
            CachedBlock::Interpreted(Arc::new(ir)),
            vec![span],
            |_| vm.mem.mark_code(span.0, span.1),
        );
    }
    if regions || !background {
        assert!(!vm.mem.is_code_page(source >> crate::memory::CODE_PAGE_BITS));
    }
    fn write_source(vm: &Vm) {
        let source = if vm.backend.region_caps().is_some() {
            SOURCE_SUCCESSOR
        } else {
            SOURCE_ENTRY
        };
        std::thread::scope(|scope| {
            scope
                .spawn(|| vm.write_bytes(source + 1, &[2]).unwrap())
                .join()
                .unwrap();
        });
    }
    *vm.source_read_hook.lock().unwrap() = Some(if drain {
        |vm| {
            let generation = vm.cache.publication_generation();
            write_source(vm);
            vm.handle_smc(&AtomicU64::new(0));
            assert!(vm.cache.publication_generation() > generation);
        }
    } else {
        write_source
    });
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
    cpu.set_reg(Reg::Rcx, 2);
    assert!(matches!(cpu.run(&vm, Some(100)), Exit::Hlt));
    assert_eq!(cpu.reg(Reg::Rax), 2, "stale source must never execute");
    // Background registration rejects the old source before submitting it.
    // Foreground compilation may finish, but publication must retry it.
    assert_eq!(
        *values.lock().unwrap(),
        match (background, regions) {
            (true, true) => vec![2],
            (true, false) => vec![],
            (false, _) => vec![1, 2],
        }
    );
    for _ in 0..2 {
        cpu.set_reg(Reg::Rip, SOURCE_ENTRY);
        cpu.set_reg(Reg::Rcx, 2);
        assert!(matches!(cpu.run(&vm, Some(100)), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rax), 2);
    }
    if background {
        assert_eq!(vm.cache.tier_bg_published(), 1);
    }
}

#[test]
fn background_region_watches_successor_before_registration() {
    source_race(true, true, false);
}

#[test]
fn background_region_rejects_successor_write_drained_before_registration() {
    source_race(true, true, true);
}

#[test]
fn foreground_region_watches_successor_before_publication() {
    source_race(false, true, false);
}

#[test]
fn foreground_region_rejects_coverage_miss_drained_before_publication() {
    source_race(false, true, true);
}

#[test]
fn foreground_block_rejects_coverage_miss_drained_before_publication() {
    source_race(false, false, true);
}

#[test]
fn foreground_block_watches_source_before_publication() {
    source_race(false, false, false);
}

#[test]
fn background_block_rejects_source_write_before_registration() {
    source_race(true, false, false);
}

#[test]
fn closed_domain_without_a_replacement_interprets_with_budget_and_exit() {
    struct ClosedBackend(Arc<crate::code_lifetime::CodeLifetime>);
    // SAFETY: returned code and lifetime operations obey the Backend contract; interpreter-only paths return no code.
    unsafe impl Backend for ClosedBackend {
        fn code_lifetime(&self) -> Option<Arc<crate::code_lifetime::CodeLifetime>> {
            Some(self.0.clone())
        }
        fn materialize(
            &self,
            _: &IrBlock,
            _: MemConsistency,
            _: Option<(u64, u64)>,
            _: u64,
        ) -> CachedBlock {
            panic!("closed domain must not compile");
        }
    }
    for tiered in [false, true] {
        let domain = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let mut vm = Vm::with_backend(
            VmConfig::flat(0x2000),
            Box::new(ClosedBackend(domain.clone())),
        );
        vm.map(0, 0x2000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, &[0x48, 0xff, 0xc0, 0xeb, 0xfb])
            .unwrap();
        if tiered {
            vm.set_tier_up_after(Some(1));
        }
        // SAFETY: no compilation or executable allocation has occurred.
        unsafe { domain.retire_all() };
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, 0x1000);
        assert!(matches!(cpu.run(&vm, Some(0)), Exit::BudgetExhausted));
        assert_eq!(cpu.reg(Reg::Rax), 0);
        for expected in 1..=2 {
            assert!(matches!(cpu.run(&vm, Some(1)), Exit::BudgetExhausted));
            assert_eq!(cpu.reg(Reg::Rax), expected);
        }
        cpu.exit_request().request_exit();
        assert!(matches!(cpu.run(&vm, None), Exit::Interrupted));
        assert_eq!(cpu.reg(Reg::Rax), 2);
    }
}

#[test]
fn indirect_miss_after_retirement_does_not_probe_or_refill() {
    struct Fixture<'a> {
        cache: &'a TranslationCache,
        slot: Arc<AtomicU64>,
    }
    unsafe extern "C" fn source(cpu: *mut u8, mem: *mut u8) -> u64 {
        // SAFETY: this test retains Fixture and the VM throughout the ABI call.
        unsafe {
            let cpu = &mut *(cpu as *mut CpuState);
            let fixture = &*(cpu.gpr[15] as *const Fixture<'_>);
            fixture.cache.invalidate_overlapping(0x2000, 0x2001, || {});
            cpu.rip = 0x2000;
            (*(mem as *mut MemCtx)).link_slot = Arc::as_ptr(&fixture.slot) as u64;
        }
        RET_IBTC_MISS
    }
    unsafe extern "C" fn target(_: *mut u8, _: *mut u8) -> u64 {
        RET_HLT
    }
    let mut vm = Vm::new(VmConfig::flat(0x4000));
    vm.map(0, 0x4000, Prot::RWX, RegionKind::Ram).unwrap();
    let domain = vm.cache.code_lifetime();
    let source = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        domain.register(CompiledPtr::new(source as *const u8), 1)
    }
    .entry();
    let target = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        domain.register(CompiledPtr::new(target as *const u8), 1)
    }
    .entry();
    for (rip, entry) in [(0x1000, source), (0x2000, target)] {
        vm.cache.insert(
            BlockKey::new(rip, CpuMode::Long64),
            CachedBlock::Compiled { entry },
            vec![(rip, 1)],
            |_| {},
        );
    }
    let fixture = Fixture {
        cache: &vm.cache,
        slot: Arc::new(AtomicU64::new(0)),
    };
    domain.register_slot(&fixture.slot);
    let mut cpu = vm.new_vcpu();
    cpu.cpu.gpr[15] = &fixture as *const Fixture<'_> as u64;
    cpu.cpu.rip = 0x1000;
    cpu.fast_put(0x2000, target);
    let hits = cpu.fast_hits;
    assert!(matches!(cpu.run(&vm, Some(1)), Exit::BudgetExhausted));
    assert_eq!(cpu.fast_hits, hits);
    assert!(cpu.ibtc_refills.is_empty());
    assert_eq!(vm.cache.ibtc_filled(), 0);
    assert_eq!(fixture.slot.load(Ordering::Acquire), 0);
}

#[test]
fn compiled_chain_does_not_probe_exhaustion_per_edge() {
    struct ChainBackend(Arc<AtomicU64>);
    unsafe extern "C" fn chain(cpu: *mut u8, mem: *mut u8) -> u64 {
        // SAFETY: the dispatcher supplies live CpuState/MemCtx pointers per ABI.
        unsafe {
            (*(cpu as *mut CpuState)).gpr[0] += 1;
            (*(mem as *mut MemCtx)).next_entry = chain as *const () as u64;
        }
        RET_CHAIN
    }
    // SAFETY: returned code and lifetime operations obey the Backend contract; interpreter-only paths return no code.
    unsafe impl Backend for ChainBackend {
        fn code_space_exhausted(&self) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed);
            false
        }

        fn materialize(
            &self,
            _: &IrBlock,
            _: MemConsistency,
            _: Option<(u64, u64)>,
            _: u64,
        ) -> CachedBlock {
            CachedBlock::Compiled {
                entry: unsafe {
                    // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
                    CompiledPtr::new(chain as *const u8)
                },
            }
        }
    }
    let probes = Arc::new(AtomicU64::new(0));
    let mut vm = Vm::with_backend(
        VmConfig::flat(0x2000),
        Box::new(ChainBackend(probes.clone())),
    );
    vm.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, &[0xeb, 0xfe]).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(cpu.run(&vm, Some(1)), Exit::BudgetExhausted));
    let before = probes.load(Ordering::Relaxed);
    assert!(matches!(cpu.run(&vm, Some(64)), Exit::BudgetExhausted));
    assert_eq!(cpu.reg(Reg::Rax), 65);
    assert!(
        probes.load(Ordering::Relaxed) - before <= 2,
        "exhaustion probes must not scale with compiled chain length"
    );
}

fn vcpu() -> Vcpu {
    let vm = Vm::new(VmConfig {
        memory_model: MemoryModel::Flat { size: 0x1000 },
        consistency: MemConsistency::Fast,
    });
    vm.new_vcpu()
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
#[test]
fn backing_policy_switch_cancels_publications_links_and_predictions() {
    struct LinkBackend(Arc<AtomicU64>);
    // SAFETY: returned code and lifetime operations obey the Backend contract; interpreter-only paths return no code.
    unsafe impl Backend for LinkBackend {
        fn materialize(
            &self,
            ir: &IrBlock,
            _: MemConsistency,
            _: Option<(u64, u64)>,
            _: u64,
        ) -> CachedBlock {
            CachedBlock::Interpreted(Arc::new(ir.clone()))
        }
        fn invalidate_links(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let links = Arc::new(AtomicU64::new(0));
    let mut vm = Vm::with_backend(
        VmConfig::flat(0x10000),
        Box::new(LinkBackend(links.clone())),
    );
    vm.map(0x1000, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, b"\xf4").unwrap();
    let mut cpus: Vec<_> = (0..4).map(|_| vm.new_vcpu()).collect();
    let key = BlockKey::new(0x1000, CpuMode::Long64);
    for sparse in [true, false] {
        for cpu in &mut cpus {
            cpu.cpu.rip = 0x1000;
            assert!(matches!(cpu.run(&vm, Some(4)), Exit::Hlt));
            cpu.fast_put(0x1000, unsafe {
                // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
                CompiledPtr::new(std::ptr::dangling())
            });
            cpu.ibtc_refills.insert(0x1000, IBTC_MEGAMORPHIC_CAP);
            cpu.ret_stack.sp = 1;
            cpu.ret_stack.entries[0] = [0x1000, 0x2000];
        }
        let old = vm.cache.get_for_dispatch(key, false).unwrap();
        let generation = vm.cache.publication_generation();
        assert!(vm.cache.try_begin_tier_up(key));
        let request = vm
            .cache
            .prepare_tier_up(key, vec![(0x1000, 1)], generation, |_| {})
            .unwrap();
        let mut next = if sparse {
            Memory::sparse(MemoryModel::Flat { size: 0x10000 }).unwrap()
        } else {
            Memory::new(MemoryModel::Flat { size: 0x10000 })
        };
        next.map(0x1000, 0x1000, Prot::RWX, RegionKind::Ram)
            .unwrap();
        next.write_bytes(0x1000, b"\xf4").unwrap();
        vm.mem = next;
        let links_before = links.load(Ordering::Relaxed);
        let start = std::sync::Barrier::new(cpus.len());
        std::thread::scope(|scope| {
            for cpu in &mut cpus {
                scope.spawn(|| {
                    cpu.cpu.rip = 0x1000;
                    start.wait();
                    assert!(matches!(cpu.run(&vm, Some(4)), Exit::Hlt));
                    assert!(cpu.fast.iter().all(|e| e.entry.address().is_null()));
                    assert!(cpu.ibtc_refills.is_empty());
                    assert_eq!(cpu.ret_stack.sp, 0);
                });
            }
        });
        assert!(vm.cache.publication_generation() > generation);
        assert_eq!(links.load(Ordering::Relaxed), links_before + 1);
        assert!(!vm
            .cache
            .publish_tier_up(key, old, None, request, |_| panic!("stale publication")));
        assert_eq!(vm.cache.tier_pending_len(), 0);
    }
}

#[test]
fn reset_drops_private_predictors_and_deferrals_but_keeps_lifetime_state() {
    let mut cpu = vcpu();
    cpu.fast_put(0x1234, unsafe {
        // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
        CompiledPtr::new(std::ptr::dangling())
    });
    cpu.ibtc_refills.insert(0x5678, IBTC_MEGAMORPHIC_CAP);
    cpu.ret_stack.sp = 1;
    cpu.ret_stack.entries[0] = [0x1234, 0x5678];
    cpu.fast_epoch = 42;
    cpu.fast_mxcsr_mode = 0x2000;
    cpu.fast_hits = 13;
    cpu.retired = 17;
    cpu.executed = 19;
    cpu.chained = 23;
    cpu.time_dispatch.lookups = 29;
    cpu.code_space_reported = true;
    let handle = cpu.fault_handle().as_usize();
    cpu.fault_entry.seed_reset_witness();
    cpu.exit_request
        .word
        .store(1 | CODE_SPACE_EXHAUSTED, Ordering::Relaxed);
    let section = EngineSection::enter(
        &cpu.exit_request.word,
        &cpu.engine_sections,
        CriticalSectionKind::Lift,
    );
    cpu.exit_request.request_exit();
    drop(section);
    assert_ne!(cpu.engine_sections.load(Ordering::Relaxed), 0);
    // Public state may contain completions without an active retry owner.
    cpu.cpu.pending_mmio = Some(0x55);
    cpu.cpu.pending_mmio_write = true;
    assert!(!cpu.cpu.mmio_retry_active);
    cpu.reset_execution_state(ResetOptions::default());
    assert!(cpu.fast.iter().all(|e| e.entry.address().is_null()));
    assert!(cpu.ibtc_refills.is_empty());
    assert_eq!(cpu.ret_stack.sp, 0);
    assert_eq!(cpu.engine_sections.load(Ordering::Relaxed), 0);
    assert_eq!(
        cpu.exit_request.word.load(Ordering::Relaxed),
        1 | CODE_SPACE_EXHAUSTED
    );
    assert!(cpu.cpu.pending_mmio.is_none());
    assert!(!cpu.cpu.pending_mmio_write);
    assert_eq!(cpu.fault_handle().as_usize(), handle);
    cpu.fault_entry.assert_reset_witness_cleared();
    assert_eq!(cpu.fast_epoch, 42);
    assert_eq!(cpu.fast_mxcsr_mode, 0x2000);
    assert_eq!(cpu.fast_hits, 13);
    assert_eq!(cpu.retired, 17);
    assert_eq!(cpu.executed, 19);
    assert_eq!(cpu.chained, 23);
    assert_eq!(cpu.time_dispatch.lookups, 29);
    assert!(cpu.code_space_reported);
}

/// A fresh Vm defaults to long mode; vcpus inherit it (§17.3).
#[test]
fn vm_defaults_to_long_mode() {
    let vm = Vm::new(VmConfig {
        memory_model: MemoryModel::Flat { size: 0x1000 },
        consistency: MemConsistency::Fast,
    });
    assert_eq!(vm.cpu_mode(), CpuMode::Long64);
    assert_eq!(vm.new_vcpu().mode, CpuMode::Long64);
}

#[test]
fn set_cpu_mode_accepts_compat32() {
    let mut vm = Vm::new(VmConfig {
        memory_model: MemoryModel::Flat { size: 0x1000 },
        consistency: MemConsistency::Fast,
    });
    vm.set_cpu_mode(CpuMode::Compat32);
    assert_eq!(vm.cpu_mode(), CpuMode::Compat32);
    assert_eq!(vm.new_vcpu().mode, CpuMode::Compat32);
}

#[test]
fn fork_gives_the_child_independent_memory() {
    let mut vm = Vm::new(VmConfig {
        memory_model: MemoryModel::Flat { size: 0x2000 },
        consistency: MemConsistency::Fast,
    });
    vm.map(0, 0x2000, Prot::RW, RegionKind::Ram).unwrap();
    vm.mem.write_bytes(0x100, &[1, 2, 3, 4]).unwrap();

    // Child inherits the snapshot...
    let child = vm
        .fork_with_backend(Box::new(InterpreterBackend))
        .expect("Flat memory is deep-copyable");
    let mut buf = [0u8; 4];
    child.mem.read_bytes(0x100, &mut buf).unwrap();
    assert_eq!(buf, [1, 2, 3, 4], "child sees the forked contents");

    // ...but writes don't cross over.
    child.mem.write_bytes(0x100, &[9, 9, 9, 9]).unwrap();
    let mut pbuf = [0u8; 4];
    vm.mem.read_bytes(0x100, &mut pbuf).unwrap();
    assert_eq!(pbuf, [1, 2, 3, 4], "parent memory unchanged by child write");
    let mut cbuf = [0u8; 4];
    child.mem.read_bytes(0x100, &mut cbuf).unwrap();
    assert_eq!(cbuf, [9, 9, 9, 9], "child memory changed");
}

#[test]
fn gpr_roundtrip_through_index_map() {
    let mut c = vcpu();
    c.set_reg(Reg::Rax, 0xAA);
    c.set_reg(Reg::Rbx, 0xBB);
    c.set_reg(Reg::Rsp, 0x5050);
    c.set_reg(Reg::R15, 0xF15);
    assert_eq!(c.reg(Reg::Rax), 0xAA);
    assert_eq!(c.reg(Reg::Rbx), 0xBB);
    assert_eq!(c.reg(Reg::Rsp), 0x5050);
    assert_eq!(c.reg(Reg::R15), 0xF15);
}

#[test]
fn gpr_writes_land_at_encoding_order_indices() {
    let mut c = vcpu();
    c.set_reg(Reg::Rbx, 0xB); // encoding index 3, not enum position 1
    assert_eq!(c.cpu.gpr[3], 0xB);
    assert_eq!(c.cpu.gpr[1], 0); // Rcx's slot untouched
}

#[test]
fn rip_and_segment_bases_use_own_fields() {
    let mut c = vcpu();
    c.set_reg(Reg::Rip, 0x400000);
    c.set_reg(Reg::FsBase, 0x7fff_0000);
    c.set_reg(Reg::GsBase, 0x7fff_1000);
    assert_eq!(c.reg(Reg::Rip), 0x400000);
    assert_eq!(c.reg(Reg::FsBase), 0x7fff_0000);
    assert_eq!(c.reg(Reg::GsBase), 0x7fff_1000);
    assert_eq!(c.cpu.rip, 0x400000);
    assert_eq!(c.cpu.fs_base, 0x7fff_0000);
    assert_eq!(c.cpu.gs_base, 0x7fff_1000);
}
#[test]
fn operand_view_run_guard_clears_on_return_and_unwind() {
    for unwind in [false, true] {
        let vm = Vm::new(VmConfig::flat(0x1000));
        let mut cpu = vm.new_vcpu();
        let view = crate::jit_abi::machine::OperandView::default();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cpu.time_run
                .enter(&cpu.time_record, false, &mut cpu.time_outside);
            let guard = DispatchGuard::new(&mut cpu, &vm);
            // SAFETY: both locals stay fixed and live until the guard clears
            // this handle, including the deliberate unwind below.
            unsafe {
                guard.cpu.cpu.machine_operand_view.publish(&view);
            }
            if unwind {
                panic!("run guard witness");
            }
            guard.finish(None);
        }));
        assert_eq!(result.is_err(), unwind);
        assert!(!cpu.cpu.machine_operand_view.is_active());
    }
}
