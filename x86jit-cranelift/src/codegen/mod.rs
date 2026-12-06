//! Translate an `IrBlock` to Cranelift IR (§8.2.3). One `match` on `IrOp`, but
//! describing operations to a `FunctionBuilder` instead of executing them. Flag
//! computation mirrors the interpreter (`interp.rs`) exactly so the two backends
//! agree bit-for-bit (the M4 acceptance oracle).

mod control;
mod gpr_sync;
mod integer;
mod memory;
mod mmx;
mod smc;
mod vector;

#[cfg(test)]
mod fence_tests;
#[cfg(test)]
mod trap_tests;

use std::collections::{HashMap, HashSet};

mod machine;
pub use machine::translate_machine_block;

use cranelift::prelude::*;

use cranelift::codegen::ir::{self, ConstantData, StackSlotData, StackSlotKind};

use x86jit_core::jit_abi::{
    CpuOffsets, MEMCTX_BASE, MEMCTX_CODE_RANGE_PTR, MEMCTX_DISPATCH_WORD_PTR,
    MEMCTX_EXCEPTION_VECTOR, MEMCTX_FAULT_ACCESS, MEMCTX_FAULT_ADDR, MEMCTX_FAULT_SIZE,
    MEMCTX_FUEL, MEMCTX_ICOUNT_PTR, MEMCTX_LINK_SLOT, MEMCTX_MEM_SELF, MEMCTX_NEXT_ENTRY,
    MEMCTX_RET_STACK, MEMCTX_SIZE, MEMCTX_WATCH_BITS_PTR, MEMCTX_WATCH_COUNT_PTR, RETSTACK_ENTRIES,
    RETSTACK_SP, RETSTACK_STRIDE, RET_CHAIN, RET_CONTINUE, RET_EXCEPTION, RET_EXCEPTION_DETAIL,
    RET_HLT, RET_IBTC_MISS, RET_LINK, RET_MMIO_DEFER, RET_MXCSR_CHANGED, RET_PORTIO_DEFER,
    RET_RETURN_MISS, RET_STACK_LEN, RET_SYSCALL, RET_UNMAPPED, RET_UNMAPPED_DETAIL,
};
use x86jit_core::memory::{CODE_PAGE_BITS, CODE_RANGE_BITS};
use x86jit_core::GuestAccessKind;
use x86jit_core::{
    AesOp, BitScanOp, BtOp, Cond, FPrec, FenceKind, FlagMask, FloatBinOp, FloatUnOp, GfniOp,
    HFloatOp, HIntOp, IrBlock, IrOp, IrRegion, MemConsistency, PackedBinOp, PackedCvtKind, Reg,
    RepKind, RmwOp, ShaOp, StrOp, VKLogicOp, VLogicOp, Val, VpUnaryOp, PF_SRC_ONE, PF_SRC_ZERO,
};

// Cranelift 0.135.8 src/ir/memflags.rs: trusted() promises both notrap and
// aligned; with_trap_code(Some(..)) retains a trapping, unaligned access.
// src/ir/trapcode.rs allows user codes 1..=250. Encode direction and transfer
// width during translation; prepare_guest_traps replaces these with owner codes.
pub(crate) fn guest_mem_flags(access: GuestAccessKind, width: u8) -> MemFlagsData {
    let direction = match access {
        GuestAccessKind::Read => 0,
        GuestAccessKind::Write => 1,
        GuestAccessKind::ReadWrite => 2,
    };
    let size = match width {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        _ => unreachable!("guest transfer must be split to at most sixteen bytes"),
    };
    MemFlagsData::new().with_trap_code(ir::TrapCode::user(1 + direction * 5 + size))
}

pub(crate) fn guest_trap_access(code: ir::TrapCode) -> Option<(GuestAccessKind, u8)> {
    let code = code.as_raw().get().checked_sub(1)?;
    let access = match code / 5 {
        0 => GuestAccessKind::Read,
        1 => GuestAccessKind::Write,
        2 => GuestAccessKind::ReadWrite,
        _ => return None,
    };
    Some((access, 1 << (code % 5)))
}

const RAX: usize = 0;
const RCX: usize = 1;
const RSP: usize = 4;
const R11: usize = 11;

/// Guest page size for the inlined watch-bit test, mirroring
/// `Memory::CODE_PAGE_BITS`.
const PAGE_BYTES: i64 = 1 << CODE_PAGE_BITS;
const PAGE_MASK: i64 = PAGE_BYTES - 1;

/// Arm ARM DDI0487J.a §C5.2.7: FPCR controls floating-point arithmetic,
/// not integer/NEON integer operations, loads, stores or byte copies. Guest
/// control masks all traps. Callbacks and host FP arithmetic need Rust's default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HelperFp {
    #[default]
    Unclassified,
    /// Engine-owned integer work; cold embedder paths must normalize locally.
    IntegerOnly,
    /// Host FP arithmetic, allocation, or an embedder-owned callback.
    NeedsDefault,
}

pub type Helper = (ir::SigRef, u64, u64, HelperFp);

/// Imported Rust helpers callable from compiled blocks (§14, §10).
///
/// Each helper is `(signature, absolute fn address, call-counter address, FP class)`: compiled
/// blocks reach them via `call_indirect` through a baked address rather than a
/// linker-relocated direct call, so the emitted machine code carries **no
/// relocations** (the prerequisite for a persistable AOT code cache — see
/// backlog/docs/design/aot-plan.md).
#[derive(Copy, Clone)]
pub struct Helpers {
    pub precise_split_stores: bool,
    pub mxcsr_mode: u32,
    pub afp: bool,
    pub fp_control: u64,
    pub switch_fp: (ir::SigRef, u64),
    pub switch_fp_changed: u64,
    pub fp_boundary: Helper,
    pub flag_elision: bool,
    pub div: Helper,
    pub string: Helper,
    pub cas_pair: Helper,
    /// Decision-29: the Machine load and store helpers (`jit_abi::machine`).
    pub machine_load: Helper,
    pub machine_store: Helper,
    /// Decision-30 §4: the Machine store barrier (`jit_abi::machine::machine_note`).
    pub machine_note: Helper,
    /// xj-to9.79: a Machine IN or OUT, PUSHF image and POPF load
    /// (`jit_abi::machine::machine_port`, `machine_pushf`, `machine_popf`).
    pub machine_port: Helper,
    pub machine_pushf: Helper,
    pub machine_popf: Helper,
    /// xj-to9.76: a Machine MOVS, STOS or LODS singleton
    /// (`jit_abi::machine::machine_string`).
    pub machine_string: Helper,
    /// Decision-34 §5 (J5b): a Machine DS, ES, FS or GS load in protected
    /// mode (`jit_abi::machine::machine_segment`).
    pub machine_segment: Helper,
    pub cpuid: Helper,
    pub tsc: Helper,
    pub random: Helper,
    pub xgetbv: Helper,
    pub vmaskmov: Helper,
    pub vmaskmov_mem: Helper,
    pub gather: Helper,
    pub vec_maskmov_mem: Helper,
    pub vmasked_logic: Helper,
    pub valign: Helper,
    pub vpermt2: Helper,
    pub vpermt2_mem: Helper,
    pub vperm1: Helper,
    pub vperm1_mem: Helper,
    pub vpmov_narrow: Helper,
    pub vpmov_narrow_mem: Helper,
    pub vpmov_extend_wide: Helper,
    pub vpabs: Helper,
    pub vp_unary_lane: Helper,
    pub vp_blendm: Helper,
    pub vshuf_lane: Helper,
    pub vp_multishift: Helper,
    pub vpshufb_wide: Helper,
    pub vshuffle32_wide: Helper,
    pub vpack: Helper,
    pub var_shift_mem: Helper,
    pub vstore_preflight: Helper,
    pub cvtps2ph_value: Helper,
    pub vpack_mem: Helper,
    pub vhfloat: Helper,
    pub vhfloat_mem: Helper,
    pub vhint: Helper,
    pub vhint_mem: Helper,
    pub cvtph2ps: Helper,
    pub cvtps2ph: Helper,
    pub phminposuw: Helper,
    pub mpsadbw: Helper,
    pub pmaddwd: Helper,
    pub vpmadd: Helper,
    pub vpmadd_mem: Helper,
    pub fma: Helper,
    pub fma_mem: Helper,
    pub broadcast_lane: Helper,
    pub broadcast_lane_mem: Helper,
    pub aes: Helper,
    pub aes_mem: Helper,
    pub sha: Helper,
    pub sha_mem: Helper,
    pub gfni: Helper,
    pub gfni_mem: Helper,
    pub pclmul: Helper,
    pub pclmul_mem: Helper,
    pub vmasked_packed: Helper,
    pub vmasked_shift: Helper,
    pub var_shift: Helper,
    pub shift_reg: Helper,
    pub gf2p8: Helper,
    pub gf2p8_mem: Helper,
    pub pcmpstr_mem: Helper,
    pub pcmpstr: Helper,
    pub pcmpstrm: Helper,
    pub pcmpstrm_mem: Helper,
    pub bmi: Helper,
    pub x87: Helper,
    pub x87_mem: Helper,
    pub fxstate: Helper,
    pub xstate: Helper,
    pub crc32: Helper,
    pub note_watch: Helper,
    pub machine_segment_paged: Helper,
    pub machine_far: Helper,
    /// A separately specialized protected SS load.
    pub machine_stack_segment: Helper,
}

impl Helpers {
    /// Build a table whose every entry is `mk()` — for tests that compile a block
    /// which never reaches a helper, so only the signatures need to exist.
    ///
    /// Deliberately in one host-agnostic place: a copy inside a
    /// `cfg(target_arch = "aarch64")` test module is never compiled on an x86 host, so
    /// adding a field to `Helpers` would break aarch64 CI alone. Here a missing field
    /// fails on any host.
    ///
    /// `note_watch` is the one entry that cannot use the shared shape: every guest
    /// store emits a (gated) call to it, so it is reached by almost any block and
    /// Cranelift asserts on the argument count. The caller supplies its real
    /// 4-parameter, no-return signature via `note_watch`. Any OTHER helper the block
    /// actually calls needs the same treatment — `mk()` is only sound for entries that
    /// are never invoked.
    #[cfg(test)]
    pub(crate) fn all_dummy(
        mk: &mut dyn FnMut() -> (ir::SigRef, u64, u64),
        note_watch: (ir::SigRef, u64, u64),
    ) -> Self {
        let mut mk = || {
            let (sig, addr, counter) = mk();
            (sig, addr, counter, HelperFp::Unclassified)
        };
        let note_watch = (
            note_watch.0,
            note_watch.1,
            note_watch.2,
            HelperFp::Unclassified,
        );
        Helpers {
            precise_split_stores: false,
            mxcsr_mode: 0,
            afp: false,
            fp_control: 0,
            switch_fp: (note_watch.0, 0),
            switch_fp_changed: 0,
            fp_boundary: mk(),
            flag_elision: true,
            div: mk(),
            string: mk(),
            cas_pair: mk(),
            machine_load: mk(),
            machine_store: mk(),
            machine_note: mk(),
            machine_port: mk(),
            machine_pushf: mk(),
            machine_popf: mk(),
            machine_string: mk(),
            machine_segment: mk(),
            cpuid: mk(),
            tsc: mk(),
            random: mk(),
            xgetbv: mk(),
            vmaskmov: mk(),
            vmaskmov_mem: mk(),
            gather: mk(),
            vec_maskmov_mem: mk(),
            vmasked_logic: mk(),
            valign: mk(),
            vpermt2: mk(),
            vpermt2_mem: mk(),
            vperm1: mk(),
            vperm1_mem: mk(),
            vpmov_narrow: mk(),
            vpmov_narrow_mem: mk(),
            vpmov_extend_wide: mk(),
            vpabs: mk(),
            vp_unary_lane: mk(),
            vp_blendm: mk(),
            vshuf_lane: mk(),
            vp_multishift: mk(),
            vpshufb_wide: mk(),
            vshuffle32_wide: mk(),
            vpack: mk(),
            var_shift_mem: mk(),
            vstore_preflight: mk(),
            cvtps2ph_value: mk(),
            vpack_mem: mk(),
            vhfloat: mk(),
            vhfloat_mem: mk(),
            vhint: mk(),
            vhint_mem: mk(),
            cvtph2ps: mk(),
            cvtps2ph: mk(),
            phminposuw: mk(),
            mpsadbw: mk(),
            pmaddwd: mk(),
            vpmadd: mk(),
            vpmadd_mem: mk(),
            fma: mk(),
            fma_mem: mk(),
            broadcast_lane: mk(),
            broadcast_lane_mem: mk(),
            aes: mk(),
            aes_mem: mk(),
            sha: mk(),
            sha_mem: mk(),
            gfni: mk(),
            gfni_mem: mk(),
            pclmul: mk(),
            pclmul_mem: mk(),
            vmasked_packed: mk(),
            vmasked_shift: mk(),
            var_shift: mk(),
            shift_reg: mk(),
            gf2p8: mk(),
            gf2p8_mem: mk(),
            pcmpstr_mem: mk(),
            pcmpstr: mk(),
            pcmpstrm: mk(),
            pcmpstrm_mem: mk(),
            bmi: mk(),
            x87: mk(),
            x87_mem: mk(),
            fxstate: mk(),
            xstate: mk(),
            crc32: mk(),
            note_watch,
            machine_segment_paged: mk(),
            machine_far: mk(),
            machine_stack_segment: mk(),
        }
    }
}

/// Translate one `IrBlock` into the function `builder` is building.
/// Returns the full-width guest RIP array indexed by the emitted SourceLocs.
///
/// `alloc_slot` hands out a stable heap address for a link slot (a `*const u8`
/// initialized to null); the block bakes it as a constant and the dispatcher fills it
/// when the edge is first taken (§12 M5).
#[allow(clippy::too_many_arguments)]
pub fn translate_block(
    builder: &mut FunctionBuilder,
    ir: &IrBlock,
    offsets: &CpuOffsets,
    alloc_slot: &mut dyn FnMut() -> u64,
    helpers: Helpers,
    consistency: MemConsistency,
    mmio: Option<(u64, u64)>,
    guest_base: u64,
    icount_on: bool,
) -> Box<[u64]> {
    translate_block_for_target(
        builder,
        ir,
        offsets,
        alloc_slot,
        helpers,
        consistency,
        mmio,
        guest_base,
        icount_on,
        cfg!(target_arch = "aarch64"),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn translate_block_for_target(
    builder: &mut FunctionBuilder,
    ir: &IrBlock,
    offsets: &CpuOffsets,
    alloc_slot: &mut dyn FnMut() -> u64,
    helpers: Helpers,
    consistency: MemConsistency,
    mmio: Option<(u64, u64)>,
    guest_base: u64,
    icount_on: bool,
    aarch64: bool,
    machine: Option<u64>,
) -> Box<[u64]> {
    let entry = builder.create_block();
    builder.append_block_params_for_function_params(entry);
    builder.switch_to_block(entry);
    builder.seal_block(entry);
    let cpu = builder.block_params(entry)[0];
    let mem = builder.block_params(entry)[1];

    let mut t = Translator {
        builder,
        offsets,
        cpu,
        mem,
        temps: vec![None; ir.temp_count as usize],
        cur_addr: ir.guest_start,
        stack_access: false,
        access_bytes: 0,
        exception_cause: x86jit_core::FaultCause::Unknown,
        guest_end: ir.guest_start + ir.guest_len as u64,
        alloc_slot,
        helpers,
        consistency,
        aarch64,
        gpr_cache: [None; 16],
        gpr_vars: None,
        gpr_sync: gpr_sync::GprSync::default(),
        fuel_var: None,
        dispatch_word: None,
        mmio,
        guest_base,
        icount: icount_on,
        checked_ea: Vec::new(),
        guest_rips: Vec::new(),
        full_flag_mask: FlagMask::NONE,
        pending_flags: [None; 6],
        instruction_flags: None,
        recovering_flags: false,
        flag_recipe: None,
        exit_tails: Vec::new(),
        aligned_store_addrs: Vec::new(),
        preflighted_stores: Vec::new(),
        alignment_tail: None,
        alignment_recoveries: Vec::new(),
        machine: None,
        flag_values: None,
        flag_seeds: Vec::new(),
        smc: None,
    };
    if let Some(config) = machine {
        t.machine = Some(machine::MachineLowering::new(&mut *t.builder, config, ir));
        t.seed_flag_values();
    }

    if helpers.mxcsr_mode != 0
        && cfg!(target_arch = "aarch64")
        && x86jit_core::jit_abi::fp::has_afp()
        && !helpers.afp
    {
        t.switch_fp(helpers.fp_control);
    }

    if !matches!(ir.ops.first(), Some(IrOp::InsnStart { .. })) {
        t.emit_insn_start(&ir.guest_start);
    }
    t.charge_icount(ir.icount);

    let mut terminated = false;
    let mut narrowed = ir.ops.clone();
    let masks =
        x86jit_core::lift::elide_dead_flags_with_options(&mut narrowed, helpers.flag_elision);
    for (index, (original, op)) in masks.iter().copied().zip(&narrowed).enumerate() {
        // Decision-29 §4: a Machine block stops at an instruction start after a
        // store that set the dispatch word, and defers an instruction it does
        // not lower.
        if t.machine.is_some() && t.machine_instruction(&ir.ops, index) {
            terminated = true;
            break;
        }
        t.smc_position(&narrowed, &masks, index);
        t.prepare_instruction_flags(&narrowed[index..], index == 0);
        if t.op_with_flags(original, op) {
            terminated = true;
            break;
        }
        t.finish_instruction_access(op);
        t.smc_helper_exit();
    }
    if !terminated {
        // Straight-line block with no control-flow terminator: flow on past it.
        let end = t.iconst(t.guest_end);
        t.store_cpu(offsets.rip, end);
        if t.machine.is_some() {
            // Decision-31 §3: a Machine fall-through chains to its static
            // target; loads requiring reselection end the turn (decision-34 §7).
            t.machine_fallthrough();
        } else {
            t.ret(RET_CONTINUE);
        }
    }
    t.emit_alignment_tail();
    t.emit_exit_tails();
    t.builder.seal_all_blocks();
    t.gpr_sync.remove_clean_stores(t.builder.func);
    remove_unused_flag_seeds(t.builder.func, &t.flag_seeds);
    t.guest_rips.into_boxed_slice()
}

/// Remove the `flag_values` entry loads whose value nothing reads, instruction
/// or branch argument: a load stays in the code even when unused, and most
/// blocks read few of the six flags from their entry.
fn remove_unused_flag_seeds(func: &mut ir::Function, seeds: &[ir::Inst]) {
    if seeds.is_empty() {
        return;
    }
    let mut used = HashSet::new();
    for block in func.layout.blocks() {
        for inst in func.layout.block_insts(block) {
            used.extend(
                func.dfg
                    .inst_values(inst)
                    .map(|value| func.dfg.resolve_aliases(value)),
            );
        }
    }
    for &seed in seeds {
        if !used.contains(&func.dfg.first_result(seed)) {
            func.layout.remove_inst(seed);
        }
    }
}

/// Translate a **superblock region** (§12 M5-T3) into one function: its sub-blocks
/// each become one Cranelift block, wired by the guest control flow. Static
/// edges, including loop back-edges, become internal Cranelift `jump`/`brif`;
/// edges leaving the region become chain/link exits. Each block starts with a
/// fuel gate that charges one guest block and
/// exits when the budget is spent, keeping the block count exact for §9.2 / the
/// `Blocks(n)` oracle. GPRs are carried in SSA Variables and dirty values are
/// synchronized before guest accesses, helper calls and exits.
#[allow(clippy::too_many_arguments)]
pub fn translate_region(
    builder: &mut FunctionBuilder,
    region: &IrRegion,
    offsets: &CpuOffsets,
    alloc_slot: &mut dyn FnMut() -> u64,
    helpers: Helpers,
    consistency: MemConsistency,
    mmio: Option<(u64, u64)>,
    guest_base: u64,
    icount_on: bool,
) -> Box<[u64]> {
    let fentry = builder.create_block();
    builder.append_block_params_for_function_params(fentry);
    builder.switch_to_block(fentry);
    let cpu = builder.block_params(fentry)[0];
    let mem = builder.block_params(fentry)[1];

    // One Cranelift block per sub-block, keyed by guest address. Any edge whose
    // target is in this map is internal (incl. back-edges → loops, T3d).
    let mut clif: HashMap<u64, Block> = HashMap::new();
    for b in &region.blocks {
        clif.insert(b.guest_start, builder.create_block());
    }

    let mut t = Translator {
        builder,
        offsets,
        cpu,
        mem,
        temps: Vec::new(),
        cur_addr: region.entry,
        stack_access: false,
        access_bytes: 0,
        exception_cause: x86jit_core::FaultCause::Unknown,
        guest_end: region.entry,
        alloc_slot,
        helpers,
        consistency,
        aarch64: cfg!(target_arch = "aarch64"),
        gpr_cache: [None; 16],
        gpr_vars: None,
        gpr_sync: gpr_sync::GprSync::default(),
        fuel_var: None,
        dispatch_word: None,
        mmio,
        guest_base,
        icount: icount_on,
        checked_ea: Vec::new(),
        guest_rips: Vec::new(),
        full_flag_mask: FlagMask::NONE,
        pending_flags: [None; 6],
        instruction_flags: None,
        recovering_flags: false,
        flag_recipe: None,
        exit_tails: Vec::new(),
        aligned_store_addrs: Vec::new(),
        preflighted_stores: Vec::new(),
        alignment_tail: None,
        alignment_recoveries: Vec::new(),
        machine: None,
        flag_values: None,
        flag_seeds: Vec::new(),
        smc: None,
    };

    if helpers.mxcsr_mode != 0
        && cfg!(target_arch = "aarch64")
        && x86jit_core::jit_abi::fp::has_afp()
        && !helpers.afp
    {
        t.switch_fp(helpers.fp_control);
    }

    // Carry the 16 GPRs as SSA Variables (§12 M5-T3e): declare them, seed each from
    // `CpuState` in the entry block (which dominates everything), and switch to
    // Variable mode. `ret` flushes them back at every exit.
    let mut gpr_vars = [Variable::new(0); 16];
    for slot in &mut gpr_vars {
        let var = t.builder.declare_var(types::I64);
        *slot = var;
    }
    for (i, &var) in gpr_vars.iter().enumerate() {
        let v = t.load_cpu(t.offsets.gpr(i));
        t.builder.def_var(var, v);
    }
    t.gpr_vars = Some(gpr_vars);

    // Fuel is likewise a carried Variable (seeded from MemCtx), so the per-block
    // gate is a register decrement, not a load+store.
    let fuel_var = t.builder.declare_var(types::I64);
    let init_fuel = t.load_mem(MEMCTX_FUEL);
    t.builder.def_var(fuel_var, init_fuel);
    t.fuel_var = Some(fuel_var);
    t.dispatch_word = Some(t.load_mem(MEMCTX_DISPATCH_WORD_PTR));

    // The entry block flows into the first sub-block.
    let first = clif[&region.entry];
    t.builder.ins().jump(first, &[]);

    for block in &region.blocks {
        t.builder.switch_to_block(clif[&block.guest_start]);
        t.pending_flags = [None; 6];
        // Charge on entry; exit if the budget is spent.
        t.emit_fuel_gate(block.guest_start);
        // A region charges each guest block it actually enters, so the executed-
        // instruction count stays exact for a multi-block unit and matches what the
        // interpreter would have counted.
        t.charge_icount(block.icount);
        t.temps = vec![None; block.temp_count as usize];
        t.gpr_cache = [None; 16];
        t.checked_ea.clear(); // a checked pointer only dominates its own block
        t.preflighted_stores.clear();
        t.aligned_store_addrs.clear();
        t.cur_addr = block.guest_start;
        t.guest_end = block.guest_start + block.guest_len as u64;
        if !matches!(block.ops.first(), Some(IrOp::InsnStart { .. })) {
            t.emit_insn_start(&block.guest_start);
        }
        t.emit_region_block(block, &clif);
    }

    t.emit_alignment_tail();
    t.emit_exit_tails();
    t.builder.seal_all_blocks();
    t.gpr_sync.remove_clean_stores(t.builder.func);
    t.guest_rips.into_boxed_slice()
}

/// Inputs needed to recompute flags on a cold exit, rather than keeping all six
/// flag computations alive in the hot block. Conditional writers are barriers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagRecipe {
    Adox {
        carry: Value,
    },
    AddSub {
        a: Value,
        b: Value,
        cin: Value,
        size: u8,
        sub: bool,
    },
    Logic {
        result: Value,
        size: u8,
    },
    Shift {
        a: Value,
        b: Value,
        size: u8,
        kind: ShiftKind,
    },
    DoubleShift {
        a: Value,
        b: Value,
        count: Value,
        size: u8,
        left: bool,
    },
    CarryRotate {
        result: Value,
        cf: Value,
        size: u8,
        left: bool,
    },
    Mul {
        a: Value,
        b: Value,
        size: u8,
        signed: bool,
    },
}

struct ExitTail {
    block: Block,
    pending: [Option<FlagRecipe>; 6],
    flush_entry: Option<Block>,
}

#[derive(Clone)]
struct InstructionFlags {
    vars: [Variable; 6],
    stores_left: usize,
    written: u8,
    stored: u8,
    pending: [Option<FlagRecipe>; 6],
}

struct Translator<'a, 'b> {
    builder: &'a mut FunctionBuilder<'b>,
    offsets: &'a CpuOffsets,
    cpu: Value,
    mem: Value,
    temps: Vec<Option<Value>>,
    cur_addr: u64,
    stack_access: bool,
    access_bytes: u16,
    exception_cause: x86jit_core::FaultCause,
    guest_end: u64,
    /// Full-width guest RIPs indexed by this function's SourceLocs.
    guest_rips: Vec<u64>,
    alloc_slot: &'a mut dyn FnMut() -> u64,
    helpers: Helpers,
    /// Memory-consistency tier for ordinary guest loads/stores (§8.2.3). Only
    /// affects an ARM host; on x86 every tier emits identical (plain) code.
    consistency: MemConsistency,
    aarch64: bool,
    /// Block-local cache of each GPR's current Cranelift value (`None` = not yet
    /// loaded). Writes are write-through (they still store to `CpuState`, so guest
    /// state is current at every trap/exit — no flush needed) *and* update the
    /// cache, so a reload of a just-written or just-read register reuses the SSA
    /// value instead of round-tripping through memory Cranelift can't prove is
    /// non-aliasing with guest RAM. Invalidated after any helper that mutates GPRs.
    /// Used only in single-block mode (`gpr_vars` is `None`).
    gpr_cache: [Option<Value>; 16],
    /// Region mode (§12 M5-T3e): the 16 GPRs are carried as Cranelift `Variable`s,
    /// so reads/writes stay in host registers across the whole region (loop bodies
    /// especially) instead of round-tripping through `CpuState`. Loaded once at
    /// region entry and flushed before guest accesses, helpers and exits, so
    /// host faults also expose exact GPRs. `None` in single-block mode,
    /// where writes are write-through instead.
    /// Cranelift 0.115.1, cranelift-frontend/src/frontend.rs: def_var/use_var
    /// define/read the current SSA value at the builder position.
    gpr_vars: Option<[Variable; 16]>,
    gpr_sync: gpr_sync::GprSync,
    /// Region mode: `MemCtx.fuel` carried as a Variable so the per-block gate is a
    /// register decrement, not a load+store. Loaded at entry, flushed at every exit
    /// (in `ret`, next to the GPRs). `None` in single-block mode.
    fuel_var: Option<Variable>,
    /// Region entry dominates all sub-blocks; keep the notification pointer in SSA.
    dispatch_word: Option<Value>,
    /// The guest's `Trap`-region window `[lo, hi)` baked as a constant (§5.2,
    /// M4-T10), or `None` when the VM has no MMIO regions. When `Some`, every
    /// inlined load/store gets a range check that defers a Trap-region access to the
    /// interpreter (`RET_MMIO_DEFER`); `None` emits no check — the common, zero-cost
    /// case.
    mmio: Option<(u64, u64)>,
    /// Guest base (host addr of the RAM buffer's first byte, §4.1) baked as a
    /// compile-time constant. `0` — the common zero-based layout — emits a plain
    /// `host = base + guest_addr` with no rebase and no lower-bound check. A non-zero
    /// base (identity mapping) rebases every inlined access to
    /// `host = base + (guest_addr - guest_base)` and rejects a below-base address.
    guest_base: u64,
    /// Emit executed-instruction accounting. Off by default; see
    /// `JitBackend::enable_icount`.
    icount: bool,
    /// Bounds checks already emitted in the current basic block: `(addr, size) →
    /// host pointer`. A read-modify-write instruction (`add [mem], rax`)
    /// lifts to `Load`+`Store` on the *same* effective-address value; the second
    /// access reuses the first's checked host pointer instead of re-emitting the
    /// bound check + branch. Cleared at every basic-block boundary — the cached
    /// pointer only dominates uses in its own straight-line block.
    checked_ea: Vec<(Value, u8, Value)>,
    /// Architectural mask of the op currently being translated, before narrowing.
    full_flag_mask: FlagMask,
    /// Latest omitted writer per flag (CF, PF, AF, ZF, SF, OF). Its SSA inputs
    /// dominate every subsequent cold exit in this guest block.
    pending_flags: [Option<FlagRecipe>; 6],
    /// SDM Vol 3A §5.6 permits reads from write-protected pages; §7.5
    /// restores pre-instruction state on faults. Commit RMW flags after its store.
    /// SSA Variables also carry unchanged flags through conditional shift paths.
    instruction_flags: Option<InstructionFlags>,
    recovering_flags: bool,
    flag_recipe: Option<FlagRecipe>,
    /// One cold recovery tail per pending recipe epoch. Helpers enter after the
    /// optional region-register flush, preserving their authoritative CpuState.
    exit_tails: Vec<ExitTail>,
    aligned_store_addrs: Vec<(Value, u8)>,
    /// Dominating probes, valid within one guest block while protections stay stable.
    preflighted_stores: Vec<(Value, u8)>,
    alignment_tail: Option<Block>,
    alignment_recoveries: Vec<(Block, [Option<FlagRecipe>; 6])>,
    /// Decision-29: the Machine lowering of a compiled Machine block, `None`
    /// for Application code.
    machine: Option<machine::MachineLowering>,
    /// xj-to9.97, Machine blocks only: the current value of each of the six
    /// status-flag bytes in `CpuState` (CF, PF source, AF source, ZF, SF, OF)
    /// as an SSA Variable, so a condition (Jcc, SETcc, CMOVcc, LOOPE, the
    /// ADC/SBB carry-in) reuses the value its block computed instead of
    /// reloading the byte. Defined from `CpuState` at function entry and by
    /// every inline store of a flag byte. It mirrors the bytes exactly, so a
    /// pending (omitted) flag reads the same stale byte the load did. A helper
    /// that may write the bytes ends the mirror (`None`): every later read
    /// loads `CpuState` again.
    flag_values: Option<[Variable; 6]>,
    /// The entry loads that define `flag_values`; the unused ones are removed
    /// once the function is complete (`remove_unused_flag_seeds`).
    flag_seeds: Vec<ir::Inst>,
    /// Compile-time continuation only; no per-vCPU state or hot store poll.
    smc: Option<smc::Position>,
}

impl Translator<'_, '_> {
    fn prepare_instruction_flags(&mut self, ops: &[IrOp], first: bool) {
        let boundary = matches!(ops.first(), Some(IrOp::InsnStart { .. }));
        if !first && !boundary {
            return;
        }
        let body = &ops[usize::from(boundary)..];
        let end = body
            .iter()
            .position(|op| matches!(op, IrOp::InsnStart { .. }))
            .unwrap_or(body.len());
        let instruction = &body[..end];
        let stores_left = instruction
            .iter()
            .filter(|op| matches!(op, IrOp::Store { .. }))
            .count();
        if stores_left == 0 {
            return;
        }
        let conditional = instruction.iter().any(|op| {
            matches!(
                op,
                IrOp::Shl { set_flags, .. }
                    | IrOp::Shr { set_flags, .. }
                    | IrOp::Sar { set_flags, .. }
                    | IrOp::Rol { set_flags, .. }
                    | IrOp::Ror { set_flags, .. }
                    | IrOp::Rcl { set_flags, .. }
                    | IrOp::Rcr { set_flags, .. }
                    | IrOp::DoubleShift { set_flags, .. } if !set_flags.is_none()
            )
        });
        // A conditional writer seeds its Variables from `CpuState` below. An
        // Application store may host-fault, which exposes `CpuState`; a
        // Machine store cannot (`host_fault_sync`), and its exits recover.
        if conditional || self.machine.is_none() {
            self.recover_flags();
        }
        let mut vars = [Variable::new(0); 6];
        for (i, off) in self.flag_offsets().into_iter().enumerate() {
            let var = self.builder.declare_var(types::I8);
            if conditional {
                let old = self.load_flag(off);
                self.builder.def_var(var, old);
            }
            vars[i] = var;
        }
        self.instruction_flags = Some(InstructionFlags {
            vars,
            stores_left,
            written: 0,
            stored: 0,
            pending: [None; 6],
        });
    }

    fn finish_instruction_access(&mut self, op: &IrOp) {
        if matches!(op, IrOp::Store { .. }) {
            if let Some(flags) = &mut self.instruction_flags {
                flags.stores_left -= 1;
                if flags.stores_left == 0 {
                    self.commit_instruction_flags();
                }
            }
        }
    }

    fn commit_instruction_flags(&mut self) {
        let Some(flags) = self.instruction_flags.take() else {
            return;
        };
        for (i, off) in self.flag_offsets().into_iter().enumerate() {
            if flags.written & (1 << i) == 0 {
                continue;
            }
            if flags.stored & (1 << i) != 0 {
                let value = self.builder.use_var(flags.vars[i]);
                self.store_flag(off, value);
            } else {
                self.pending_flags[i] = flags.pending[i];
                self.gpr_sync
                    .write(self.builder.current_block().unwrap(), 16 + i);
            }
        }
    }

    fn op_with_flags(&mut self, original: FlagMask, narrowed: &IrOp) -> bool {
        self.exception_cause = match narrowed {
            IrOp::Div { .. } => x86jit_core::FaultCause::Divide,
            IrOp::X87 { .. } => x86jit_core::FaultCause::PendingX87,
            IrOp::FxState { .. } | IrOp::SetMxcsr { .. } => x86jit_core::FaultCause::InvalidMxcsr,
            IrOp::AtomicCasPair { .. } => x86jit_core::FaultCause::RequiredAlignment,
            IrOp::Trap {
                vector: 6,
                advance: 0,
            } => x86jit_core::FaultCause::InvalidOpcode,
            IrOp::Trap { vector: 3, advance } if *advance != 0 => {
                x86jit_core::FaultCause::Breakpoint
            }
            IrOp::Trap { vector: 1, advance } if *advance != 0 => {
                x86jit_core::FaultCause::DebugTrap
            }
            IrOp::CheckIretNt => x86jit_core::FaultCause::IretNt,
            IrOp::CheckIret { .. } => x86jit_core::FaultCause::IretSelector,
            _ => x86jit_core::FaultCause::Unknown,
        };

        self.full_flag_mask = original;
        self.op(narrowed)
    }

    fn flag_offsets(&self) -> [i32; 6] {
        [
            self.offsets.cf,
            self.offsets.pf_src,
            self.offsets.af_src,
            self.offsets.zf,
            self.offsets.sf,
            self.offsets.of,
        ]
    }

    /// SDM Vol 3A §7.5: a fault restores the state preceding the faulting
    /// instruction (also AMD APM Vol 2 §8.1.3). Keep the recipe epoch for cold
    /// exits; CFG dirty analysis removes repeated stores on materialized paths.
    fn recover_flags(&mut self) {
        if self.pending_flags.iter().all(Option::is_none) {
            return;
        }
        let pending = self.pending_flags;
        let full_mask = self.full_flag_mask;
        let recipe = self.flag_recipe;
        self.recovering_flags = true;
        self.full_flag_mask = FlagMask::NONE;
        let scratch = self.temps.len() as u32;
        self.temps.extend([None; 2]);
        let mut remaining = pending;
        for i in 0..6 {
            let Some(writer) = remaining[i] else { continue };
            let mut mask = FlagMask::NONE;
            for (j, entry) in remaining.iter_mut().enumerate() {
                if *entry == Some(writer) {
                    mask.0 |= 1 << j;
                    *entry = None;
                }
            }
            match writer {
                FlagRecipe::Adox { carry } => self.store_flag(self.offsets.of, carry),
                FlagRecipe::AddSub {
                    a,
                    b,
                    cin,
                    size,
                    sub,
                } => {
                    self.add_sub(scratch, a, b, cin, size, mask, sub);
                }
                FlagRecipe::Logic { result, size } => self.logic(scratch, result, size, mask),
                FlagRecipe::Shift { a, b, size, kind } => {
                    self.emit_shift(scratch, kind, a, b, size, mask);
                }
                FlagRecipe::DoubleShift {
                    a,
                    b,
                    count,
                    size,
                    left,
                } => {
                    self.emit_double_shift(scratch, a, b, count, size, left, mask);
                }
                FlagRecipe::CarryRotate {
                    result,
                    cf,
                    size,
                    left,
                } => {
                    self.carry_rotate_flags(result, cf, size, left, mask);
                }
                FlagRecipe::Mul { a, b, size, signed } => {
                    self.emit_mul(scratch, scratch + 1, a, b, size, signed, mask);
                }
            }
        }
        self.temps.truncate(scratch as usize);
        self.full_flag_mask = full_mask;
        self.pending_flags = pending;
        self.flag_recipe = recipe;
        self.recovering_flags = false;
    }

    /// Translate one op; return `true` if it terminated the block.
    fn op(&mut self, op: &IrOp) -> bool {
        self.stack_access = op.memory_access().stack();
        self.access_bytes = op.memory_access().bytes();
        if self.machine.is_some() {
            if let Some(terminated) = self.machine_op(op) {
                return terminated;
            }
        }
        match op {
            IrOp::InsnStart { guest_addr, .. } => self.emit_insn_start(guest_addr),
            IrOp::CheckAlign { addr, bytes } => {
                let addr = self.val(*addr);
                let low = self.builder.ins().band_imm_s(addr, i64::from(*bytes) - 1);
                self.check_alignment(low);
                self.aligned_store_addrs.push((addr, *bytes));
                false
            }
            IrOp::PushFlags { size, wrap_sp, .. } => self.emit_push_flags(*size, *wrap_sp),
            IrOp::RestoreFlags { src, size, iret } => self.emit_restore_flags(*src, *size, *iret),
            IrOp::ReadSelector { dst, segment } => self.emit_read_selector(*dst, *segment),
            IrOp::CheckIretNt => self.emit_check_iret_nt(),
            IrOp::CheckIret { cs, ss, ip } => self.emit_check_iret(*cs, *ss, *ip),
            IrOp::Unsupported { .. } => {
                // Use the precise single-instruction interpreter path, also used
                // for MMIO, to return the original descriptor-dependent encoding.
                let rip = self.iconst(self.cur_addr);
                self.store_cpu(self.offsets.rip, rip);
                self.ret(RET_MMIO_DEFER);
                true
            }
            IrOp::SetCf { value } => self.emit_set_cf(*value),
            IrOp::ReadReg { dst, reg, .. } => self.emit_read_reg(dst, reg),
            IrOp::WriteReg { reg, src, size, .. } => self.emit_write_reg(reg, src, size),
            IrOp::Add {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_add(dst, a, b, size, set_flags),
            IrOp::Adc {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_adc(dst, a, b, size, set_flags),
            IrOp::Adox {
                dst,
                a,
                b,
                size,
                set_flags,
            } => self.emit_adox(*dst, *a, *b, *size, *set_flags),
            IrOp::Sub {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_sub(dst, a, b, size, set_flags),
            IrOp::Sbb {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_sbb(dst, a, b, size, set_flags),
            IrOp::And {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_and(dst, a, b, size, set_flags),
            IrOp::Or {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_or(dst, a, b, size, set_flags),
            IrOp::Xor {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_xor(dst, a, b, size, set_flags),
            IrOp::Shl {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_shl(dst, a, b, size, set_flags),
            IrOp::Shr {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_shr(dst, a, b, size, set_flags),
            IrOp::Sar {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_sar(dst, a, b, size, set_flags),
            IrOp::Rol {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_rol(dst, a, b, size, set_flags),
            IrOp::Ror {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_ror(dst, a, b, size, set_flags),
            IrOp::Rcl {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_rcl(dst, a, b, size, set_flags),
            IrOp::Rcr {
                dst,
                a,
                b,
                size,
                set_flags,
                ..
            } => self.emit_rcr(dst, a, b, size, set_flags),
            IrOp::DoubleShift {
                dst,
                a,
                b,
                count,
                size,
                left,
                set_flags,
                ..
            } => self.emit_double_shift_arm(dst, a, b, count, size, left, set_flags),
            IrOp::Sext { dst, a, from, .. } => self.emit_sext(dst, a, from),
            IrOp::Bswap { dst, a, size, .. } => self.emit_bswap(dst, a, size),
            IrOp::Mul {
                lo,
                hi,
                a,
                b,
                size,
                signed,
                set_flags,
                ..
            } => self.emit_mul_arm(lo, hi, a, b, size, signed, set_flags),
            IrOp::Div {
                quot,
                rem,
                hi,
                lo,
                divisor,
                size,
                signed,
                ..
            } => self.emit_div_arm(quot, rem, hi, lo, divisor, size, signed),
            IrOp::GetCond { dst, cond, .. } => self.emit_get_cond(dst, cond),
            IrOp::Fence { kind } => {
                if *kind == FenceKind::Full || self.aarch64 {
                    self.builder.ins().fence();
                }
                false
            }
            IrOp::Load {
                dst, addr, size, ..
            } => self.emit_load(dst, addr, size),
            IrOp::Store {
                addr, src, size, ..
            } => self.emit_store(addr, src, size),
            IrOp::AtomicRmw {
                old,
                addr,
                src,
                size,
                op,
                ..
            } => self.emit_atomic_rmw(old, addr, src, size, op),
            IrOp::AtomicCas {
                old,
                addr,
                expected,
                src,
                size,
                ..
            } => self.emit_atomic_cas(old, addr, expected, src, size),
            IrOp::AtomicCasPair {
                addr, size, len, ..
            } => self.emit_atomic_cas_pair(addr, *size, *len),
            IrOp::Bt {
                result,
                a,
                bit,
                size,
                op,
                ..
            } => self.emit_bt(result, a, bit, size, op),
            IrOp::Lahf => self.emit_lahf(),
            IrOp::Sahf => self.emit_sahf(),
            IrOp::Cpuid => self.emit_cpuid(),
            IrOp::ReadTsc { aux } => self.emit_tsc(*aux),
            IrOp::Random {
                dst,
                kind,
                size,
                set_flags,
            } => self.emit_random(*dst, *kind, *size, *set_flags),
            IrOp::Xgetbv => self.emit_xgetbv(),
            IrOp::X87 {
                kind,
                addr,
                sti,
                instruction,
                operand_offset,
                ..
            } => self.emit_x87(kind, addr, sti, instruction, operand_offset),
            IrOp::GetMxcsr { dst } => {
                let value = self.builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.cpu,
                    self.offsets.mxcsr,
                );
                let value = self.builder.ins().uextend(types::I64, value);
                self.set(*dst, value);
                false
            }
            IrOp::SetMxcsr { src } => {
                let value = self.val(*src);
                let reserved = self
                    .builder
                    .ins()
                    .band_imm_s(value, !i64::from(x86jit_core::state::MXCSR_MASK));
                let invalid = self.builder.ins().icmp_imm_s(IntCC::NotEqual, reserved, 0);
                let ok = self.begin_trap_fork(invalid);
                self.emit_trap(&13, &0);
                self.builder.switch_to_block(ok);
                let value = self.builder.ins().ireduce(types::I32, value);
                self.builder.ins().store(
                    MemFlagsData::trusted(),
                    value,
                    self.cpu,
                    self.offsets.mxcsr,
                );
                let end = self.iconst(self.guest_end);
                self.store_cpu(self.offsets.rip, end);
                self.ret(RET_MXCSR_CHANGED);
                true
            }
            IrOp::XState {
                addr,
                kind,
                wide,
                fault,
            } => {
                let restore = *kind == x86jit_core::x87::xstate::XStateKind::Restore;
                self.emit_x_state(addr, *kind, *wide, *fault);
                if restore {
                    let end = self.iconst(self.guest_end);
                    self.store_cpu(self.offsets.rip, end);
                    self.ret(RET_MXCSR_CHANGED);
                }
                restore
            }
            IrOp::FxState {
                addr,
                restore,
                wide,
                ..
            } => {
                let terminated = self.emit_fx_state(addr, restore, wide);
                if *restore && !terminated {
                    let end = self.iconst(self.guest_end);
                    self.store_cpu(self.offsets.rip, end);
                    self.ret(RET_MXCSR_CHANGED);
                    true
                } else {
                    terminated
                }
            }
            IrOp::Popcnt { dst, src, size, .. } => self.emit_popcnt(dst, src, size),
            IrOp::Crc32 {
                dst,
                crc,
                src,
                bytes,
                ..
            } => self.emit_crc32(dst, crc, src, bytes),
            IrOp::BitScan {
                dst,
                src,
                old,
                size,
                op,
                ..
            } => self.emit_bit_scan(dst, src, old, size, op),
            IrOp::Bmi {
                dst,
                a,
                b,
                size,
                op,
                ..
            } => self.emit_bmi(dst, a, b, size, op),
            IrOp::VLoad {
                dst, addr, size, ..
            } => self.emit_v_load(dst, addr, size),
            IrOp::VStore {
                addr, src, size, ..
            } => self.emit_v_store(addr, src, size),
            IrOp::VMov { dst, src, .. } => self.emit_v_mov(dst, src),
            IrOp::VMov256 { dst, src } => self.emit_v_mov256(dst, src),
            IrOp::VLoadWide {
                dst, addr, bytes, ..
            } => self.emit_v_load_wide(dst, addr, bytes),
            IrOp::VStoreWide {
                addr, src, bytes, ..
            } => self.emit_v_store_wide(addr, src, bytes),
            IrOp::VMovWide {
                dst, src, bytes, ..
            } => self.emit_v_mov_wide(dst, src, bytes),
            IrOp::VMaskMov {
                dst,
                src,
                k,
                elem,
                zeroing,
                bytes,
                ..
            } => self.emit_v_mask_mov(dst, src, k, elem, zeroing, bytes),
            IrOp::VMaskLoadMem {
                broadcast,
                dst,
                addr,
                k,
                elem,
                zeroing,
                bytes,
                ..
            } => self.emit_v_mask_load_mem(dst, addr, k, elem, zeroing, bytes, broadcast),
            IrOp::VMaskStoreMem {
                src,
                addr,
                k,
                elem,
                bytes,
                ..
            } => self.emit_v_mask_store_mem(src, addr, k, elem, bytes),
            IrOp::VGather {
                dst,
                mask,
                index,
                base,
                segment,
                elem,
                index_elem,
                bytes,
                scale,
                addr32,
                ..
            } => self.emit_gather(
                *dst,
                *mask,
                *index,
                base,
                segment,
                *elem,
                *index_elem,
                *bytes,
                *scale,
                *addr32,
            ),
            IrOp::VVecMaskLoadMem {
                dst,
                addr,
                mask,
                elem,
                bytes,
                ..
            } => self.emit_v_vecmask_load_mem(dst, addr, mask, elem, bytes),
            IrOp::VVecMaskStoreMem {
                src,
                addr,
                mask,
                elem,
                bytes,
                ..
            } => self.emit_v_vecmask_store_mem(src, addr, mask, elem, bytes),
            IrOp::VInsertLaneWide {
                dst,
                src,
                ins,
                idx,
                num_lanes,
                bytes,
                ..
            } => self.emit_v_insert_lane_wide(dst, src, ins, idx, num_lanes, bytes),
            IrOp::VExtractLaneWide {
                dst,
                src,
                idx,
                num_lanes,
                ..
            } => self.emit_v_extract_lane_wide(dst, src, idx, num_lanes),
            IrOp::VExtractLaneWideM {
                src,
                addr,
                idx,
                num_lanes,
                ..
            } => self.emit_v_extract_lane_wide_m(src, addr, idx, num_lanes),
            IrOp::VPcmpStr {
                a,
                b,
                imm,
                explicit,
                ..
            } => self.emit_v_pcmp_str(a, b, imm, explicit),
            IrOp::VPcmpStrM {
                a,
                addr,
                imm,
                explicit,
                ..
            } => self.emit_v_pcmp_str_m(a, addr, imm, explicit),
            IrOp::VPcmpStrMask {
                a,
                b,
                imm,
                explicit,
                ..
            } => self.emit_v_pcmp_str_mask(a, b, imm, explicit),
            IrOp::VPcmpStrMaskM {
                a,
                addr,
                imm,
                explicit,
                ..
            } => self.emit_v_pcmp_str_mask_m(a, addr, imm, explicit),
            IrOp::VInsertPs { dst, src, imm, .. } => self.emit_v_insert_ps(dst, src, imm),
            IrOp::VInsertPsM { dst, addr, imm, .. } => self.emit_v_insert_ps_m(dst, addr, imm),
            IrOp::VInsertPs3 {
                dst, a, src, imm, ..
            } => self.emit_v_insert_ps3(dst, a, src, imm),
            IrOp::VInsertPsM3 {
                dst, a, addr, imm, ..
            } => self.emit_v_insert_ps_m3(dst, a, addr, imm),
            IrOp::VDpps {
                dst,
                a,
                b,
                imm,
                bytes,
            } => self.emit_v_dpps(dst, a, b, imm, bytes),
            IrOp::VDppsM {
                dst,
                a,
                addr,
                imm,
                bytes,
                ..
            } => self.emit_v_dpps_m(dst, a, addr, imm, bytes),
            IrOp::VDppd { dst, b, imm, .. } => self.emit_v_dppd(dst, b, imm),
            IrOp::VDppdM { dst, addr, imm, .. } => self.emit_v_dppd_m(dst, addr, imm),
            IrOp::VDp3 {
                dst,
                a,
                b,
                imm,
                prec,
            } => self.emit_v_dp3(dst, a, b, imm, prec),
            IrOp::VDp3M {
                dst,
                a,
                addr,
                imm,
                prec,
                ..
            } => self.emit_v_dp3_m(dst, a, addr, imm, prec),
            IrOp::VAlign {
                dst,
                a,
                b,
                shift,
                elem,
                bytes,
                ..
            } => self.emit_v_align(dst, a, b, shift, elem, bytes),
            IrOp::VPermT2 {
                dst,
                idx,
                tbl,
                elem,
                writemask,
                zeroing,
                bytes,
                imode,
                ..
            } => self.emit_v_perm_t2(dst, idx, tbl, elem, writemask, zeroing, bytes, imode),
            IrOp::VPermT2M {
                dst,
                idx,
                addr,
                elem,
                writemask,
                zeroing,
                bytes,
                imode,
                ..
            } => self.emit_v_perm_t2_m(dst, idx, addr, elem, writemask, zeroing, bytes, imode),
            IrOp::VPerm1 {
                dst,
                idx,
                src,
                elem,
                bytes,
                writemask,
                zeroing,
                ..
            } => self.emit_v_perm1(dst, idx, src, elem, bytes, writemask, zeroing),
            IrOp::VPerm1M {
                dst,
                idx,
                addr,
                elem,
                bytes,
                writemask,
                zeroing,
                ..
            } => self.emit_v_perm1_m(dst, idx, addr, elem, bytes, writemask, zeroing),
            IrOp::VMaskedLogic {
                dst,
                a,
                b,
                op,
                k,
                elem,
                zeroing,
                bytes,
                ..
            } => self.emit_v_masked_logic(dst, a, b, op, k, elem, zeroing, bytes),
            IrOp::VMaskedPacked {
                dst,
                a,
                b,
                op,
                k,
                elem,
                zeroing,
                bytes,
                ..
            } => self.emit_v_masked_packed(dst, a, b, op, k, elem, zeroing, bytes),
            IrOp::VMaskedShift {
                dst,
                a,
                imm,
                elem,
                right,
                arith,
                k,
                zeroing,
                bytes,
            } => self.emit_v_masked_shift(dst, a, imm, elem, right, arith, k, zeroing, bytes),
            IrOp::VShiftVar {
                dst,
                a,
                count,
                elem,
                right,
                arith,
                k,
                zeroing,
                bytes,
            } => self.emit_v_shift_var(dst, a, count, elem, right, arith, k, zeroing, bytes),
            IrOp::VShiftReg {
                dst,
                a,
                count,
                elem,
                right,
                arith,
                k,
                zeroing,
                bytes,
            } => self.emit_v_shift_reg(dst, a, count, elem, right, arith, k, zeroing, bytes),
            IrOp::VGf2p8 {
                dst,
                a,
                b,
                imm,
                mode,
                k,
                zeroing,
                bytes,
            } => self.emit_v_gf2p8(dst, a, b, imm, mode, k, zeroing, bytes),
            IrOp::VGf2p8M {
                dst,
                a,
                addr,
                imm,
                mode,
                k,
                zeroing,
                bytes,
                ..
            } => self.emit_v_gf2p8_m(dst, a, addr, imm, mode, k, zeroing, bytes),
            IrOp::VLogic256 { dst, a, b, op, .. } => self.emit_v_logic256(dst, a, b, op),
            IrOp::VLogicWide {
                dst,
                a,
                b,
                op,
                bytes,
                ..
            } => self.emit_v_logic_wide(dst, a, b, op, bytes),
            IrOp::VLogicWideM {
                dst,
                a,
                addr,
                op,
                bytes,
                ..
            } => self.emit_v_logic_wide_m(dst, a, addr, op, bytes),
            IrOp::VPopcnt {
                dst,
                a,
                lane,
                bytes,
                ..
            } => self.emit_v_popcnt(dst, a, lane, bytes),
            IrOp::VPopcntM {
                dst,
                addr,
                lane,
                bytes,
                ..
            } => self.emit_v_popcnt_m(dst, addr, lane, bytes),
            IrOp::VPMovExtend {
                dst,
                src,
                from,
                to,
                signed,
                ..
            } => self.emit_v_p_mov_extend(dst, src, from, to, signed),
            IrOp::VPMovExtendM {
                dst,
                addr,
                from,
                to,
                signed,
                ..
            } => self.emit_v_p_mov_extend_m(dst, addr, from, to, signed),
            IrOp::VPMovExtendWide {
                dst,
                src,
                from,
                to,
                signed,
                dst_width,
                writemask,
                zeroing,
                ..
            } => self.emit_v_p_mov_extend_wide(
                dst, src, from, to, signed, dst_width, writemask, zeroing,
            ),
            IrOp::VPAbs {
                dst,
                src,
                elem,
                dst_width,
                writemask,
                zeroing,
                ..
            } => self.emit_v_p_abs(dst, src, elem, dst_width, writemask, zeroing),
            IrOp::VpUnaryLane {
                dst,
                src,
                op,
                imm,
                elem,
                dst_width,
                writemask,
                zeroing,
            } => self.emit_v_p_unary_lane(dst, src, op, imm, elem, dst_width, writemask, zeroing),
            IrOp::VpBlendm {
                dst,
                a,
                b,
                k,
                elem,
                dst_width,
                zeroing,
            } => self.emit_v_p_blendm(dst, a, b, k, elem, dst_width, zeroing),
            IrOp::VShuffLane {
                dst,
                a,
                b,
                imm,
                elem,
                dst_width,
                writemask,
                zeroing,
            } => self.emit_v_shuf_lane(dst, a, b, imm, elem, dst_width, writemask, zeroing),
            IrOp::VpMultishift {
                dst,
                ctrl,
                data,
                dst_width,
                writemask,
                zeroing,
            } => self.emit_v_p_multishift(dst, ctrl, data, dst_width, writemask, zeroing),
            IrOp::VPBlendV { dst, src, lane, .. } => self.emit_v_p_blend_v(dst, src, lane),
            IrOp::VPBlendVM {
                dst, addr, lane, ..
            } => self.emit_v_p_blend_v_m(dst, addr, lane),
            IrOp::VPBlendVX {
                dst,
                a,
                b,
                mask,
                lane,
                bytes,
            } => self.emit_v_p_blend_v_x(dst, a, b, mask, lane, bytes),
            IrOp::VPBlendVXM {
                dst,
                a,
                addr,
                mask,
                lane,
                bytes,
                ..
            } => self.emit_v_p_blend_v_xm(dst, a, addr, mask, lane, bytes),
            IrOp::VBlendI {
                dst,
                a,
                b,
                imm,
                lane,
                bytes,
            } => self.emit_v_blend_i(dst, a, b, imm, lane, bytes),
            IrOp::VBlendIM {
                dst,
                a,
                addr,
                imm,
                lane,
                bytes,
                ..
            } => self.emit_v_blend_i_m(dst, a, addr, imm, lane, bytes),
            IrOp::VPRound {
                dst,
                a,
                src,
                prec,
                mode,
                scalar,
                bytes,
            } => self.emit_v_p_round(dst, a, src, prec, mode, scalar, bytes),
            IrOp::VPRoundM {
                dst,
                a,
                addr,
                prec,
                mode,
                scalar,
                bytes,
                ..
            } => self.emit_v_p_round_m(dst, a, addr, prec, mode, scalar, bytes),
            IrOp::VPTernlog {
                dst,
                b,
                c,
                imm,
                bytes,
                ..
            } => self.emit_v_p_ternlog(dst, b, c, imm, bytes),
            IrOp::VPTernlogM {
                dst,
                b,
                addr,
                imm,
                bytes,
                ..
            } => self.emit_v_p_ternlog_m(dst, b, addr, imm, bytes),
            IrOp::VLogic256M {
                dst, a, addr, op, ..
            } => self.emit_v_logic256_m(dst, a, addr, op),
            IrOp::VPackedBin256 {
                dst,
                a,
                b,
                lane,
                op,
                ..
            } => self.emit_v_packed_bin256(dst, a, b, lane, op),
            IrOp::VPackedBin256M {
                dst,
                a,
                addr,
                lane,
                op,
                ..
            } => self.emit_v_packed_bin256_m(dst, a, addr, lane, op),
            IrOp::VPackedWide {
                dst,
                a,
                b,
                lane,
                op,
                bytes,
                ..
            } => self.emit_v_packed_wide(dst, a, b, lane, op, bytes),
            IrOp::VPackedWideM {
                dst,
                a,
                addr,
                lane,
                op,
                bytes,
                ..
            } => self.emit_v_packed_wide_m(dst, a, addr, lane, op, bytes),
            IrOp::VMoveMaskB256 { dst, src, .. } => self.emit_v_move_mask_b256(dst, src),
            IrOp::VBroadcastGpr {
                dst,
                src,
                elem,
                width,
                ..
            } => self.emit_v_broadcast_gpr(dst, src, elem, width),
            IrOp::VBroadcastLane {
                dst,
                src,
                chunk,
                elem,
                dst_width,
                writemask,
                zeroing,
            } => self.emit_v_broadcast_lane(dst, src, chunk, elem, dst_width, writemask, zeroing),
            IrOp::VBroadcastLaneM {
                dst,
                addr,
                chunk,
                elem,
                dst_width,
                writemask,
                zeroing,
                ..
            } => {
                self.emit_v_broadcast_lane_m(dst, addr, chunk, elem, dst_width, writemask, zeroing)
            }
            IrOp::VPCmpToMask {
                k,
                a,
                b,
                elem,
                width,
                pred,
                signed,
                writemask,
                ..
            } => self.emit_v_p_cmp_to_mask(k, a, b, elem, width, pred, signed, writemask),
            IrOp::VPCmpToMaskM {
                k,
                a,
                addr,
                elem,
                width,
                pred,
                signed,
                writemask,
                ..
            } => self.emit_v_p_cmp_to_mask_m(k, a, addr, elem, width, pred, signed, writemask),
            IrOp::VPTestToMask {
                k,
                a,
                b,
                elem,
                width,
                neg,
                writemask,
                ..
            } => self.emit_v_p_test_to_mask(k, a, b, elem, width, neg, writemask),
            IrOp::VPTestToMaskM {
                k,
                a,
                addr,
                elem,
                width,
                neg,
                writemask,
                ..
            } => self.emit_v_p_test_to_mask_m(k, a, addr, elem, width, neg, writemask),
            IrOp::VKOrTest { a, b, width, .. } => self.emit_v_k_or_test(a, b, width),
            IrOp::VKFromGpr { k, src, width, .. } => self.emit_v_k_from_gpr(k, src, width),
            IrOp::VKToGpr { dst, k, width, .. } => self.emit_v_k_to_gpr(dst, k, width),
            IrOp::VKMovKK {
                dst, src, width, ..
            } => self.emit_v_k_mov_k_k(dst, src, width),
            IrOp::VKUnpack {
                dst, a, b, half, ..
            } => self.emit_v_k_unpack(dst, a, b, half),
            IrOp::VKBinOp {
                dst,
                a,
                b,
                op,
                width,
                ..
            } => self.emit_v_k_bin_op(dst, a, b, op, width),
            IrOp::VKNot { dst, a, width, .. } => self.emit_v_k_not(dst, a, width),
            IrOp::VKShift {
                dst,
                a,
                amount,
                width,
                left,
                ..
            } => self.emit_v_k_shift(dst, a, amount, width, left),
            IrOp::VPmovNarrow {
                dst,
                src,
                from,
                to,
                src_width,
                writemask,
                zeroing,
                ..
            } => self.emit_v_pmov_narrow(dst, src, from, to, src_width, writemask, zeroing),
            IrOp::VPmovNarrowMem {
                src,
                addr,
                from,
                to,
                src_width,
                ..
            } => self.emit_v_pmov_narrow_mem(src, addr, from, to, src_width),
            IrOp::VBroadcast {
                dst,
                src,
                elem,
                w256,
                ..
            } => self.emit_v_broadcast(dst, src, elem, w256),
            IrOp::VBroadcastM {
                dst,
                addr,
                elem,
                w256,
                ..
            } => self.emit_v_broadcast_m(dst, addr, elem, w256),
            IrOp::VInsert128 {
                dst, src, ins, hi, ..
            } => self.emit_v_insert128(dst, src, ins, hi),
            IrOp::VInsert128M {
                dst, src, addr, hi, ..
            } => self.emit_v_insert128_m(dst, src, addr, hi),
            IrOp::VExtract128 { dst, src, hi, .. } => self.emit_v_extract128(dst, src, hi),
            IrOp::VFromGpr { dst, src, size, .. } => self.emit_v_from_gpr(dst, src, size),
            IrOp::VReadChunk { dst, src, chunk } => {
                let off = self.vector_chunk_offset(*src, *chunk);
                let v = self
                    .builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), self.cpu, off);
                self.set(*dst, v);
                false
            }
            IrOp::VWriteChunk { dst, src, chunk } => {
                let v = self.val(*src);
                let off = self.vector_chunk_offset(*dst, *chunk);
                self.builder
                    .ins()
                    .store(MemFlagsData::trusted(), v, self.cpu, off);
                false
            }
            IrOp::VToGpr { dst, src, size, .. } => self.emit_v_to_gpr(dst, src, size),
            IrOp::VLogic { dst, a, b, op, .. } => self.emit_v_logic(dst, a, b, op),
            IrOp::VPackedBin {
                dst,
                a,
                b,
                lane,
                op,
                ..
            } => self.emit_v_packed_bin(dst, a, b, lane, op),
            IrOp::VPackedBinM {
                dst,
                a,
                addr,
                lane,
                op,
                ..
            } => self.emit_v_packed_bin_m(dst, a, addr, lane, op),
            IrOp::VLogicM {
                dst, a, addr, op, ..
            } => self.emit_v_logic_m(dst, a, addr, op),
            IrOp::VPackedShift {
                dst,
                a,
                imm,
                lane,
                right,
                arith,
                ..
            } => self.emit_v_packed_shift(dst, a, imm, lane, right, arith),
            IrOp::VPackedShift256 {
                dst,
                a,
                imm,
                lane,
                right,
                arith,
                ..
            } => self.emit_v_packed_shift256(dst, a, imm, lane, right, arith),
            IrOp::VPermq { dst, src, imm, .. } => self.emit_v_permq(dst, src, imm),
            IrOp::VPermd { dst, ctrl, src, .. } => self.emit_v_permd(dst, ctrl, src),
            IrOp::VPermilVar {
                dst,
                src,
                ctrl,
                elem,
                bytes,
            } => self.emit_v_permil_var(dst, src, ctrl, elem, bytes),
            IrOp::VPerm2i128 { dst, a, b, imm, .. } => self.emit_v_perm2i128(dst, a, b, imm),
            IrOp::VPalignr256 { dst, a, b, imm, .. } => self.emit_v_palignr256(dst, a, b, imm),
            IrOp::VPtest { a, b, w256, .. } => self.emit_v_ptest(a, b, w256),
            IrOp::VTestFp { a, b, elem, bytes } => self.emit_v_test_fp(a, b, elem, bytes),
            IrOp::VPshufb256 { dst, a, idx, .. } => self.emit_v_pshufb256(dst, a, idx),
            IrOp::VPshufbWide {
                dst,
                a,
                idx,
                bytes,
                writemask,
                zeroing,
                ..
            } => self.emit_v_pshufb_wide(dst, a, idx, bytes, writemask, zeroing),
            IrOp::VPshufb256M { dst, a, addr, .. } => self.emit_v_pshufb256_m(dst, a, addr),
            IrOp::VByteShift {
                dst,
                a,
                shift,
                right,
                width,
            } => self.emit_v_byte_shift(dst, a, shift, right, width),
            IrOp::VShuffle32 { dst, a, imm, bytes } => self.emit_v_shuffle32(dst, a, imm, bytes),
            IrOp::VShuffle16M {
                dst,
                addr,
                imm,
                high,
                ..
            } => self.emit_v_shuffle16_m(dst, addr, imm, high),
            IrOp::VShiftRegM {
                dst,
                a,
                bytes,
                addr,
                elem,
                right,
                arith,
                ..
            } => self.emit_v_shift_reg_m(dst, a, addr, elem, right, arith, bytes),
            IrOp::VPtestM {
                a,
                addr,
                bytes,
                elem,
                ..
            } => self.emit_v_ptest_m(a, addr, bytes, elem),
            IrOp::VBlendWM {
                dst,
                a,
                addr,
                imm,
                bytes,
                ..
            } => self.emit_v_blend_w_m(dst, a, addr, imm, bytes),
            IrOp::VMpsadbwM {
                dst,
                a,
                addr,
                imm,
                bytes,
                ..
            } => self.emit_v_mpsadbw_m(dst, a, addr, imm, bytes),
            IrOp::VBlendW {
                dst,
                a,
                b,
                imm,
                bytes,
            } => self.emit_v_blend_w(dst, a, b, imm, bytes),
            IrOp::VBlendD {
                dst,
                a,
                b,
                imm,
                bytes,
            } => self.emit_v_blend_d(dst, a, b, imm, bytes),
            IrOp::VFma {
                dst,
                x,
                y,
                z,
                prec,
                scalar,
                neg_prod,
                neg_add,
                bytes,
                alt_sign,
                writemask,
                zeroing,
            } => self.emit_v_fma(
                dst, x, y, z, prec, scalar, neg_prod, neg_add, bytes, alt_sign, writemask, zeroing,
            ),
            IrOp::VFmaM {
                dst,
                x,
                y,
                z,
                addr,
                mem_role,
                prec,
                scalar,
                neg_prod,
                neg_add,
                bytes,
                alt_sign,
                writemask,
                zeroing,
                ..
            } => self.emit_v_fma_m(
                dst, x, y, z, addr, mem_role, prec, scalar, neg_prod, neg_add, bytes, alt_sign,
                writemask, zeroing,
            ),
            IrOp::VPackWide {
                dst,
                a,
                b,
                from_elem,
                signed,
                bytes,
                ..
            } => self.emit_v_pack_wide(dst, a, b, from_elem, signed, bytes),
            IrOp::VPackWideM {
                dst,
                a,
                addr,
                from_elem,
                signed,
                bytes,
                ..
            } => self.emit_v_pack_wide_m(dst, a, addr, from_elem, signed, bytes),
            IrOp::VShuffle32Wide {
                dst,
                a,
                imm,
                bytes,
                writemask,
                zeroing,
                ..
            } => self.emit_v_shuffle32_wide(dst, a, imm, bytes, writemask, zeroing),
            IrOp::VMoveHalf {
                dst,
                src,
                dst_high,
                src_high,
                ..
            } => self.emit_v_move_half(dst, src, dst_high, src_high),
            IrOp::VLoadHalf {
                dst, a, addr, high, ..
            } => self.emit_v_load_half(dst, a, addr, high),
            IrOp::VStoreHalf {
                addr, src, high, ..
            } => self.emit_v_store_half(addr, src, high),
            IrOp::VExtractW {
                dst, src, index, ..
            } => self.emit_v_extract_w(dst, src, index),
            IrOp::VExtractLane {
                dst,
                src,
                index,
                size,
                ..
            } => self.emit_v_extract_lane(dst, src, index, size),
            IrOp::VMoveMaskB { dst, src, .. } => self.emit_v_move_mask_b(dst, src),
            IrOp::VMoveMaskFp {
                dst,
                src,
                elem,
                bytes,
            } => self.emit_v_move_mask_fp(dst, src, elem, bytes),
            IrOp::VZeroUpper { reg, .. } => self.emit_v_zero_upper(reg),
            IrOp::VZeroUpperAll { clear_low } => self.emit_v_zero_upper_all(*clear_low),
            IrOp::VPshufb { dst, a, idx, .. } => self.emit_v_pshufb(dst, a, idx),
            IrOp::VPshufbM { dst, a, addr, .. } => self.emit_v_pshufb_m(dst, a, addr),
            IrOp::VAlignr {
                dst, a, src, imm, ..
            } => self.emit_v_alignr(dst, a, src, imm),
            IrOp::VAlignrM {
                dst,
                a,
                addr,
                imm,
                bytes,
                ..
            } => self.emit_v_alignr_m(dst, a, addr, imm, bytes),
            IrOp::VAes { dst, a, b, op } => self.emit_v_aes(dst, a, b, op),
            IrOp::VAesM {
                dst, a, addr, op, ..
            } => self.emit_v_aes_m(dst, a, addr, op),
            IrOp::VAesImc { dst, src } => self.emit_v_aes_imc(dst, src),
            IrOp::VAesImcM { dst, addr, .. } => self.emit_v_aes_imc_m(dst, addr),
            IrOp::VAesKeygen { dst, src, imm } => self.emit_v_aes_keygen(dst, src, imm),
            IrOp::VAesKeygenM { dst, addr, imm, .. } => self.emit_v_aes_keygen_m(dst, addr, imm),
            IrOp::VSha { dst, a, b, imm, op } => self.emit_v_sha(dst, a, b, imm, op),
            IrOp::VShaM {
                dst,
                a,
                addr,
                imm,
                op,
                ..
            } => self.emit_v_sha_m(dst, a, addr, imm, op),
            IrOp::MmxConvert {
                dst,
                lo,
                hi,
                kind,
                to_mmx,
            } => {
                let lo = self.val(*lo);
                let hi = self.val(*hi);
                let lo = self.builder.ins().uextend(types::I128, lo);
                let hi = self.builder.ins().uextend(types::I128, hi);
                let hi = self.builder.ins().ishl_imm_s(hi, 64);
                let v = self.builder.ins().bor(lo, hi);
                let r = self.packed_cvt_value(v, kind);
                if *to_mmx {
                    let lo = self.builder.ins().ireduce(types::I64, r);
                    self.mmx_write(*dst, lo);
                } else if matches!(kind, PackedCvtKind::Dq2Ps) {
                    let old = self.load_xmm(*dst);
                    let old = self.builder.ins().ushr_imm_s(old, 64);
                    let old = self.builder.ins().ishl_imm_s(old, 64);
                    let r = self.builder.ins().bor(old, r);
                    self.store_xmm(*dst, r);
                } else {
                    self.store_xmm(*dst, r);
                }
                false
            }
            IrOp::MmxRead { dst, reg } => {
                let v = self.mmx_read(*reg);
                self.set(*dst, v);
                false
            }
            IrOp::MmxWrite { reg, src } => {
                let v = self.val(*src);
                self.mmx_write(*reg, v);
                false
            }
            IrOp::MmxState { empty } => {
                self.mmx_state(*empty);
                false
            }
            IrOp::MmxCompute { dst, a, b, op } => {
                let a = self.val(*a);
                let b = self.val(*b);
                let r = self.mmx_compute(a, b, *op);
                self.set(*dst, r);
                false
            }
            IrOp::Movq2dq { dst, src_mm } => self.emit_movq2dq(dst, src_mm),
            IrOp::Movdq2q { dst_mm, src_xmm } => self.emit_movdq2q(dst_mm, src_xmm),
            IrOp::VPclmul { dst, a, b, imm } => self.emit_v_pclmul(dst, a, b, imm),
            IrOp::VPclmulM {
                dst, a, addr, imm, ..
            } => self.emit_v_pclmul_m(dst, a, addr, imm),
            IrOp::VGfni { dst, a, b, imm, op } => self.emit_v_gfni(dst, a, b, imm, op),
            IrOp::VGfniM {
                dst,
                a,
                addr,
                imm,
                op,
                ..
            } => self.emit_v_gfni_m(dst, a, addr, imm, op),
            IrOp::VPsign {
                dst,
                a,
                b,
                lane,
                bytes,
            } => self.emit_v_psign(dst, a, b, lane, bytes),
            IrOp::VPsignM {
                dst,
                a,
                addr,
                lane,
                bytes,
                ..
            } => self.emit_v_psign_m(dst, a, addr, lane, bytes),
            IrOp::VShufps { dst, a, b, imm, .. } => self.emit_v_shufps(dst, a, b, imm),
            IrOp::VShufpsM {
                dst, a, addr, imm, ..
            } => self.emit_v_shufps_m(dst, a, addr, imm),
            IrOp::VShuffle16 {
                dst,
                a,
                imm,
                high,
                bytes,
            } => self.emit_v_shuffle16(dst, a, imm, high, bytes),
            IrOp::VUnpackLow {
                dst,
                a,
                b,
                lane,
                high,
                ..
            } => self.emit_v_unpack_low(dst, a, b, lane, high),
            IrOp::VUnpackLowM {
                dst,
                a,
                addr,
                lane,
                high,
                ..
            } => self.emit_v_unpack_low_m(dst, a, addr, lane, high),
            IrOp::VPackUsWB { dst, a, b, .. } => self.emit_v_pack_us_w_b(dst, a, b),
            IrOp::VPMAddWd { dst, a, b, .. } => self.emit_v_pmaddwd(dst, a, b),
            IrOp::VPMadd {
                dst,
                a,
                b,
                ubsw,
                bytes,
            } => self.emit_v_pmadd(dst, a, b, ubsw, bytes),
            IrOp::VPMaddM {
                dst,
                a,
                addr,
                ubsw,
                bytes,
                ..
            } => self.emit_v_pmadd_m(dst, a, addr, ubsw, bytes),
            IrOp::VInsertW {
                dst, src, index, ..
            } => self.emit_v_insert_w(dst, src, index),
            IrOp::VInsertLane {
                dst,
                base,
                src,
                index,
                size,
                ..
            } => self.emit_v_insert_lane(dst, base, src, index, size),
            IrOp::VFloatMov {
                dst, a, src, prec, ..
            } => self.emit_v_float_mov(dst, a, src, prec),
            IrOp::VFloatBin {
                dst,
                a,
                b,
                op,
                prec,
                scalar,
                ..
            } => self.emit_v_float_bin(dst, a, b, op, prec, scalar),
            IrOp::VFloatBinM {
                dst,
                a,
                addr,
                op,
                prec,
                scalar,
                ..
            } => self.emit_v_float_bin_m(dst, a, addr, op, prec, scalar),
            IrOp::VHFloat {
                dst,
                a,
                b,
                op,
                prec,
                bytes,
            } => self.emit_v_h_float(dst, a, b, op, prec, bytes),
            IrOp::VHFloatM {
                dst,
                a,
                addr,
                op,
                prec,
                bytes,
                ..
            } => self.emit_v_h_float_m(dst, a, addr, op, prec, bytes),
            IrOp::VHInt {
                dst,
                a,
                b,
                op,
                bytes,
            } => self.emit_v_h_int(dst, a, b, op, bytes),
            IrOp::VHIntM {
                dst,
                a,
                addr,
                op,
                bytes,
                ..
            } => self.emit_v_h_int_m(dst, a, addr, op, bytes),
            IrOp::VFloatCmp { a, b, prec, .. } => self.emit_v_float_cmp(a, b, prec),
            IrOp::VFloatCmpMask {
                dst,
                a,
                b,
                prec,
                scalar,
                pred,
                ..
            } => self.emit_v_float_cmp_mask(dst, a, b, prec, scalar, pred),
            IrOp::VFloatCmpMaskM {
                dst,
                a,
                addr,
                prec,
                scalar,
                pred,
                ..
            } => self.emit_v_float_cmp_mask_m(dst, a, addr, prec, scalar, pred),
            IrOp::VFloatCmpMask256 {
                dst,
                a,
                b,
                prec,
                pred,
                ..
            } => self.emit_v_float_cmp_mask256(dst, a, b, prec, pred),
            IrOp::VFloatCmpMask256M {
                dst,
                a,
                addr,
                prec,
                pred,
                ..
            } => self.emit_v_float_cmp_mask256_m(dst, a, addr, prec, pred),
            IrOp::VCvtFromInt {
                dst,
                src,
                int_size,
                prec,
                signed,
                ..
            } => self.emit_v_cvt_from_int(dst, src, int_size, prec, signed),
            IrOp::VCvtToInt {
                dst,
                src,
                int_size,
                prec,
                trunc,
                signed,
                ..
            } => self.emit_v_cvt_to_int(dst, src, int_size, prec, trunc, signed),
            IrOp::VCvtFloat {
                dst, src, from, to, ..
            } => self.emit_v_cvt_float(dst, src, from, to),
            IrOp::VPackedCvt { dst, src, kind } => self.emit_v_packed_cvt(dst, src, kind),
            IrOp::VFloatBin256 {
                dst,
                a,
                b,
                op,
                prec,
            } => self.emit_v_float_bin256(dst, a, b, op, prec),
            IrOp::VFloatBin256M {
                dst,
                a,
                addr,
                op,
                prec,
                ..
            } => self.emit_v_float_bin256_m(dst, a, addr, op, prec),
            IrOp::VFloatUnary256 { dst, src, op, prec } => {
                self.emit_v_float_unary256(dst, src, op, prec)
            }
            IrOp::VFloatUnary256M {
                dst,
                addr,
                op,
                prec,
                ..
            } => self.emit_v_float_unary256_m(dst, addr, op, prec),
            IrOp::VPackedCvt256 { dst, src, kind } => self.emit_v_packed_cvt256(dst, src, kind),
            IrOp::VPackedCvt256M {
                dst, addr, kind, ..
            } => self.emit_v_packed_cvt256_m(dst, addr, kind),
            IrOp::VPackedCvtWide256 { dst, src, kind } => {
                self.emit_v_packed_cvt_wide256(dst, src, kind)
            }
            IrOp::VShufps256 {
                dst,
                a,
                b,
                imm_lo,
                imm_hi,
            } => self.emit_v_shufps256(dst, a, b, imm_lo, imm_hi),
            IrOp::VShufps256M {
                dst,
                a,
                addr,
                imm_lo,
                imm_hi,
                ..
            } => self.emit_v_shufps256_m(dst, a, addr, imm_lo, imm_hi),
            IrOp::VUnpack256 {
                dst,
                a,
                b,
                lane,
                high,
            } => self.emit_v_unpack256(dst, a, b, lane, high),
            IrOp::VUnpack256M {
                dst,
                a,
                addr,
                lane,
                high,
                ..
            } => self.emit_v_unpack256_m(dst, a, addr, lane, high),
            IrOp::VCvtPh2Ps { dst, src, lanes } => self.emit_v_cvt_ph2ps(dst, src, lanes),
            IrOp::VPermilVarM {
                dst,
                src,
                addr,
                elem,
                bytes,
                ..
            } => self.emit_v_permil_var_m(dst, src, addr, elem, bytes),
            IrOp::VPerm2i128M {
                dst, a, addr, imm, ..
            } => self.emit_v_perm2i128_m(dst, a, addr, imm),
            IrOp::VShiftVarM {
                dst,
                a,
                addr,
                elem,
                right,
                arith,
                bytes,
                ..
            } => self.emit_v_shift_var_m(dst, a, addr, elem, right, arith, bytes),
            IrOp::VCvtPs2PhM {
                addr,
                src,
                lanes,
                rc,
                ..
            } => self.emit_v_cvtps2ph_m(addr, src, lanes, rc),
            IrOp::VCvtPs2Ph {
                dst,
                src,
                lanes,
                rc,
            } => self.emit_v_cvt_ps2ph(dst, src, lanes, rc),
            IrOp::VPhMinPosUw { dst, src } => self.emit_v_phminposuw(dst, src),
            IrOp::VMpsadbw {
                dst,
                a,
                b,
                imm,
                bytes,
            } => self.emit_v_mpsadbw(dst, a, b, imm, bytes),
            IrOp::VFloatUnary {
                dst,
                a,
                src,
                op,
                prec,
                scalar,
                ..
            } => self.emit_v_float_unary(dst, a, src, op, prec, scalar),
            IrOp::VFloatUnaryM {
                dst,
                a,
                src_addr,
                op,
                prec,
                scalar,
                ..
            } => self.emit_v_float_unary_m(dst, a, src_addr, op, prec, scalar),
            IrOp::SetDf { value, .. } => self.emit_set_df(value),
            IrOp::RepString {
                op,
                elem,
                rep,
                addr_bits,
                seg_base,
                ..
            } => self.emit_rep_string(op, elem, rep, addr_bits, seg_base),
            IrOp::Jump { target, .. } => self.emit_jump(target),
            IrOp::Branch {
                cond,
                taken,
                fallthrough,
                ..
            } => self.emit_branch(cond, taken, fallthrough),
            IrOp::Call {
                target,
                return_addr,
                slot,
                wrap_sp,
                ..
            } => self.emit_call(target, return_addr, slot, wrap_sp),
            IrOp::Ret {
                slot,
                pop_extra,
                wrap_sp,
                ..
            } => self.emit_ret(slot, pop_extra, wrap_sp),
            IrOp::Syscall { is_amd64 } => self.emit_syscall(*is_amd64),
            IrOp::Hlt => self.emit_hlt(),
            IrOp::Trap {
                vector, advance, ..
            } => self.emit_trap(vector, advance),
            IrOp::PortIo { .. } | IrOp::PortString { .. } => self.emit_port_io(),
            // Real-mode (§17.6, sub-seam b) interrupt-flag + IVT-delivery ops. These are
            // emitted only when lifting under `CpuMode::Real16`, which stays entirely on
            // the interpreter (the JIT/region tier is never reached in real mode), so no
            // compiled block ever contains them. Reject loudly rather than emit wrong code.
            IrOp::SetIf { .. }
            | IrOp::SetSsShadow
            | IrOp::PushfReal
            | IrOp::PopfReal
            | IrOp::IntGate { .. }
            | IrOp::IntoGate { .. }
            | IrOp::BoundGate { .. }
            | IrOp::SegLimitCheck { .. }
            | IrOp::IretReal
            | IrOp::Bcd { .. }
            | IrOp::LoopCx { .. }
            | IrOp::FarJump { .. }
            | IrOp::FarCall { .. }
            | IrOp::FarRet { .. }
            | IrOp::RepStringReal { .. }
            | IrOp::PushaReal
            | IrOp::PopaReal
            | IrOp::EnterReal { .. }
            | IrOp::Legacy(_) => {
                unreachable!("real-mode (Real16) IR ops never reach the JIT (§17.6)")
            }
        }
    }

    // --- ALU + flags (mirrors interp::alu_add / alu_sub / alu_logic) ---

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_sub(
        &mut self,
        dst: u32,
        a: Value,
        b: Value,
        cin: Value,
        size: u8,
        mask: FlagMask,
        sub: bool,
    ) {
        let am = self.mask(a, size);
        let bm = self.mask(b, size);

        let (res, cf) = if sub {
            let d = self.builder.ins().isub(am, bm);
            let bor1 = self.builder.ins().icmp(IntCC::UnsignedLessThan, am, bm);
            let res = self.builder.ins().isub(d, cin);
            let bor2 = self.builder.ins().icmp(IntCC::UnsignedLessThan, d, cin);
            let cf = self.builder.ins().bor(bor1, bor2);
            let res = self.mask(res, size);
            (res, cf)
        } else if size >= 8 {
            let s1 = self.builder.ins().iadd(am, bm);
            let c1 = self.builder.ins().icmp(IntCC::UnsignedLessThan, s1, am);
            let res = self.builder.ins().iadd(s1, cin);
            let c2 = self.builder.ins().icmp(IntCC::UnsignedLessThan, res, s1);
            let cf = self.builder.ins().bor(c1, c2);
            (res, cf)
        } else {
            let s0 = self.builder.ins().iadd(am, bm);
            let s = self.builder.ins().iadd(s0, cin);
            let shifted = self.builder.ins().ushr_imm_s(s, (size * 8) as i64);
            let cf_bit = self.builder.ins().band_imm_s(shifted, 1);
            let cf = self.builder.ins().ireduce(types::I8, cf_bit);
            let res = self.mask(s, size);
            (res, cf)
        };
        let zf = self.builder.ins().icmp_imm_s(IntCC::Equal, res, 0);
        let sf = self.msb(res, size);
        let pf_src = self.pf_src(res);

        // OF: add = ~(a^b) & (a^res); sub = (a^b) & (a^res); sign bit set.
        let axb = self.builder.ins().bxor(am, bm);
        let axr = self.builder.ins().bxor(am, res);
        let of_and = if sub {
            self.builder.ins().band(axb, axr)
        } else {
            let n = self.builder.ins().bnot(axb);
            self.builder.ins().band(n, axr)
        };
        let of = self.msb(of_and, size);

        // AF source: `a ^ b ^ res`, whose bit 4 is the carry out of bit 3 (add) or
        // the borrow into it (sub). `cin` is already folded into `res`.
        let af_src = self.af_src(am, bm, res);

        self.set(dst, res);
        self.flag_recipe = Some(FlagRecipe::AddSub {
            a,
            b,
            cin,
            size,
            sub,
        });
        self.store_flags(mask, cf, pf_src, af_src, zf, sf, of);
    }

    /// Shift with count-conditional flags (§16): compute the result always, but
    /// only update flags when the masked count != 0 — mirrors the interpreter.
    pub(crate) fn emit_shift(
        &mut self,
        dst: u32,
        kind: ShiftKind,
        a: Value,
        b: Value,
        size: u8,
        mask: FlagMask,
    ) {
        let vm = self.mask(a, size);
        let cnt = self.shift_count(b, size);
        let res = match kind {
            ShiftKind::Shl => {
                let s = self.builder.ins().ishl(vm, cnt);
                self.mask(s, size)
            }
            ShiftKind::Shr => self.builder.ins().ushr(vm, cnt),
            ShiftKind::Sar => {
                let se = self.sign_extend(vm, size);
                let s = self.builder.ins().sshr(se, cnt);
                self.mask(s, size)
            }
            ShiftKind::Rol => self.rotate(vm, cnt, size, true),
            ShiftKind::Ror => self.rotate(vm, cnt, size, false),
        };
        self.set(dst, res);
        self.flag_recipe = Some(FlagRecipe::Shift { a, b, size, kind });
        self.record_omitted_flags(mask);
        if mask.is_none() {
            return;
        }

        // lift::shift_flags_may_skip permits recipes only for an immediate
        // count that masks to nonzero. Recovery therefore always writes flags.
        let cont = if self.recovering_flags {
            None
        } else {
            let cont = self.builder.create_block();
            let doflags = self.builder.create_block();
            let iszero = self.builder.ins().icmp_imm_s(IntCC::Equal, cnt, 0);
            self.builder.ins().brif(iszero, cont, &[], doflags, &[]);
            self.builder.seal_block(doflags);
            self.builder.switch_to_block(doflags);
            Some(cont)
        };
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        let (cf, of) = match kind {
            ShiftKind::Shl => {
                // CF = (cnt <= n) ? bit(n-cnt) : 0; OF = msb(res) ^ CF.
                let n = (size * 8) as i64;
                let le = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, cnt, n);
                let cnt_ty = self.builder.func.dfg.value_type(cnt);
                let nval = self.builder.ins().iconst(cnt_ty, n);
                let nsub = self.builder.ins().isub(nval, cnt);
                let bit = self.builder.ins().ushr(vm, nsub);
                let bit = self.builder.ins().band_imm_s(bit, 1);
                let bit = self.builder.ins().ireduce(types::I8, bit);
                let cf = self.builder.ins().select(le, bit, zero8);
                let msb = self.msb(res, size);
                let of = self.builder.ins().bxor(msb, cf);
                (cf, of)
            }
            ShiftKind::Shr => {
                // CF = bit(cnt-1) of the original; OF = original MSB.
                let cm1 = self.builder.ins().iadd_imm_s(cnt, -1);
                let bit = self.builder.ins().ushr(vm, cm1);
                let bit = self.builder.ins().band_imm_s(bit, 1);
                let cf = self.builder.ins().ireduce(types::I8, bit);
                let of = self.msb(vm, size);
                (cf, of)
            }
            ShiftKind::Sar => {
                // CF = last bit shifted out; once cnt reaches the width it is the sign bit, so
                // read it from the sign-extended value (not the masked `vm`, which is 0 past its
                // top bit). Mirrors exec_sar in the interpreter.
                let se = self.sign_extend(vm, size);
                let cm1 = self.builder.ins().iadd_imm_s(cnt, -1);
                let bit = self.builder.ins().ushr(se, cm1);
                let bit = self.builder.ins().band_imm_s(bit, 1);
                let cf = self.builder.ins().ireduce(types::I8, bit);
                (cf, zero8)
            }
            ShiftKind::Rol => {
                // CF = LSB(res); OF = MSB(res) ^ CF.
                let lsb = self.builder.ins().band_imm_s(res, 1);
                let cf = self.builder.ins().ireduce(types::I8, lsb);
                let msb = self.msb(res, size);
                let of = self.builder.ins().bxor(msb, cf);
                (cf, of)
            }
            ShiftKind::Ror => {
                // CF = MSB(res); OF = MSB(res) ^ bit(n-2).
                let cf = self.msb(res, size);
                let n = (size * 8) as i64;
                let below = self.builder.ins().ushr_imm_s(res, n - 2);
                let below = self.builder.ins().band_imm_s(below, 1);
                let below = self.builder.ins().ireduce(types::I8, below);
                let of = self.builder.ins().bxor(cf, below);
                (cf, of)
            }
        };
        let zf = self.builder.ins().icmp_imm_s(IntCC::Equal, res, 0);
        let sf = self.msb(res, size);
        let pf_src = self.pf_src(res);
        self.store_flags(mask, cf, pf_src, zero8, zf, sf, of);

        if let Some(cont) = cont {
            self.builder.ins().jump(cont, &[]);
            self.builder.seal_block(cont);
            self.builder.switch_to_block(cont);
        }
    }

    /// `RCL`/`RCR` — rotate-through-carry (mirrors interp `rcl`/`rcr`). A bit-serial
    /// loop over the effective count `n = (b & countmask) % (size*8 + 1)`, carrying the
    /// value and CF through each step. RCR/RCL are rare (Go's div-by-constant carry
    /// fold), so a bounded loop over ≤64 iterations is the simplest form that
    /// exactly matches the interpreter and the Unicorn oracle. CF-in comes from the flag
    /// state (like Adc). Flags (CF/OF, count-conditional) set only when `n != 0`.
    pub(crate) fn emit_rcx(
        &mut self,
        dst: u32,
        a: Value,
        b: Value,
        size: u8,
        mask: FlagMask,
        left: bool,
    ) {
        let w = (size as i64) * 8;
        let x = self.mask(a, size);
        let cf_in = self.load_flag_u64(self.offsets.cf); // I64, 0 or 1
        let countmask = if size == 8 { 0x3f } else { 0x1f };
        let nmasked = self.builder.ins().band_imm_s(b, countmask);
        // SDM Vol 2B §4.3, RCL/RCR/ROL/ROR, Operation: only byte/word
        // counts need reduction modulo 9/17 after masking to five bits.
        // Bounded subtraction avoids x64's division trap records even at opt=None;
        // those records cannot describe a recoverable guest memory access.
        let reductions: &[i64] = match size {
            1 => &[18, 9],
            2 => &[17],
            _ => &[],
        };
        let mut n = nmasked;
        for &divisor in reductions {
            let reduce =
                self.builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, n, divisor);
            let reduced = self.builder.ins().iadd_imm_s(n, -divisor);
            n = self.builder.ins().select(reduce, reduced, n);
        }

        // Loop header carries (v, cf, i); it has two preds (entry + body back-edge), so
        // seal it only after the back-edge is emitted.
        let header = self.builder.create_block();
        let body = self.builder.create_block();
        let exit = self.builder.create_block();
        self.builder.append_block_param(header, types::I64); // v
        self.builder.append_block_param(header, types::I64); // cf (0/1)
        self.builder.append_block_param(header, types::I64); // i
        self.builder.append_block_param(exit, types::I64); // final v
        self.builder.append_block_param(exit, types::I64); // final cf

        let zero = self.iconst(0);
        self.builder
            .ins()
            .jump(header, &[x.into(), cf_in.into(), zero.into()]);
        self.builder.switch_to_block(header);
        let hp = self.builder.block_params(header).to_vec();
        let (v, cf, i) = (hp[0], hp[1], hp[2]);
        let more = self.builder.ins().icmp(IntCC::UnsignedLessThan, i, n);
        self.builder
            .ins()
            .brif(more, body, &[], exit, &[v.into(), cf.into()]);

        self.builder.switch_to_block(body);
        self.builder.seal_block(body);
        let (nv, ncf) = if left {
            // msb out to CF; shift left, bring old CF into bit 0.
            let top = self.builder.ins().ushr_imm_s(v, w - 1);
            let msb = self.builder.ins().band_imm_s(top, 1);
            let sh = self.builder.ins().ishl_imm_s(v, 1);
            let orr = self.builder.ins().bor(sh, cf);
            (self.mask(orr, size), msb)
        } else {
            // lsb out to CF; shift right, bring old CF into the top bit.
            let lsb = self.builder.ins().band_imm_s(v, 1);
            let sh = self.builder.ins().ushr_imm_s(v, 1);
            let cfhi = self.builder.ins().ishl_imm_s(cf, w - 1);
            (self.builder.ins().bor(sh, cfhi), lsb)
        };
        let ni = self.builder.ins().iadd_imm_s(i, 1);
        self.builder
            .ins()
            .jump(header, &[nv.into(), ncf.into(), ni.into()]);
        self.builder.seal_block(header);

        self.builder.switch_to_block(exit);
        self.builder.seal_block(exit);
        let ep = self.builder.block_params(exit).to_vec();
        let (res, cf_out) = (ep[0], ep[1]);
        self.set(dst, res);
        self.flag_recipe = Some(FlagRecipe::CarryRotate {
            result: res,
            cf: cf_out,
            size,
            left,
        });
        self.record_omitted_flags(mask);
        if mask.is_none() {
            return;
        }

        // Flags only when the effective count is non-zero.
        let cont = self.builder.create_block();
        let doflags = self.builder.create_block();
        let iszero = self.builder.ins().icmp_imm_s(IntCC::Equal, n, 0);
        self.builder.ins().brif(iszero, cont, &[], doflags, &[]);
        self.builder.seal_block(doflags);
        self.builder.switch_to_block(doflags);
        self.carry_rotate_flags(res, cf_out, size, left, mask);

        self.builder.ins().jump(cont, &[]);
        self.builder.seal_block(cont);
        self.builder.switch_to_block(cont);
    }

    fn carry_rotate_flags(
        &mut self,
        res: Value,
        cf_out: Value,
        size: u8,
        left: bool,
        mask: FlagMask,
    ) {
        let w = (size as i64) * 8;
        let cf8 = self.builder.ins().ireduce(types::I8, cf_out);
        let msb = self.msb(res, size);
        let of = if left {
            // OF = CF-out XOR MSB(result) (defined for count 1).
            self.builder.ins().bxor(msb, cf8)
        } else {
            // OF = XOR of the top two result bits (defined for count 1).
            let below = self.builder.ins().ushr_imm_s(res, w - 2);
            let below = self.builder.ins().band_imm_s(below, 1);
            let below = self.builder.ins().ireduce(types::I8, below);
            self.builder.ins().bxor(msb, below)
        };
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        let zf = self.builder.ins().icmp_imm_s(IntCC::Equal, res, 0);
        let sf = self.msb(res, size);
        let pf_src = self.pf_src(res);
        self.store_flags(mask, cf8, pf_src, zero8, zf, sf, of);
    }

    /// `SHLD`/`SHRD` (mirrors interp `DoubleShift`): shift `a` by `count`, filling
    /// the vacated bits from `b`. Masked-count 0 leaves the value and flags unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_double_shift(
        &mut self,
        dst: u32,
        a: Value,
        b: Value,
        count: Value,
        size: u8,
        left: bool,
        mask: FlagMask,
    ) {
        let va = self.mask(a, size);
        let vb = self.mask(b, size);
        let cnt = self.shift_count(count, size);
        let n = (size * 8) as i64;
        let cnt_ty = self.builder.func.dfg.value_type(cnt);
        let nval = self.builder.ins().iconst(cnt_ty, n);
        let nsub = self.builder.ins().isub(nval, cnt); // n - cnt
        let shifted = if left {
            let lo = self.builder.ins().ishl(va, cnt);
            let hi = self.builder.ins().ushr(vb, nsub);
            self.builder.ins().bor(lo, hi)
        } else {
            let lo = self.builder.ins().ushr(va, cnt);
            let hi = self.builder.ins().ishl(vb, nsub);
            self.builder.ins().bor(lo, hi)
        };
        let shifted = self.mask(shifted, size);
        // A masked count of 0 is a no-op (and `n - 0` would wrap the shift); keep `a`.
        let iszero = self.builder.ins().icmp_imm_s(IntCC::Equal, cnt, 0);
        let res = self.builder.ins().select(iszero, va, shifted);
        self.set(dst, res);
        self.flag_recipe = Some(FlagRecipe::DoubleShift {
            a,
            b,
            count,
            size,
            left,
        });
        self.record_omitted_flags(mask);
        if mask.is_none() {
            return;
        }

        // As with emit_shift, a recovery recipe has a nonzero immediate count.
        let cont = if self.recovering_flags {
            None
        } else {
            let cont = self.builder.create_block();
            let doflags = self.builder.create_block();
            self.builder.ins().brif(iszero, cont, &[], doflags, &[]);
            self.builder.seal_block(doflags);
            self.builder.switch_to_block(doflags);
            Some(cont)
        };
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        // CF = last bit shifted out of `a`: bit(n-cnt) for SHLD, bit(cnt-1) for SHRD.
        let cf = if left {
            let bit = self.builder.ins().ushr(va, nsub);
            let bit = self.builder.ins().band_imm_s(bit, 1);
            self.builder.ins().ireduce(types::I8, bit)
        } else {
            let cm1 = self.builder.ins().iadd_imm_s(cnt, -1);
            let bit = self.builder.ins().ushr(va, cm1);
            let bit = self.builder.ins().band_imm_s(bit, 1);
            self.builder.ins().ireduce(types::I8, bit)
        };
        // OF (count==1): the result's sign bit flipped vs the source's.
        let rmsb = self.msb(res, size);
        let amsb = self.msb(va, size);
        let of = self.builder.ins().bxor(rmsb, amsb);
        let zf = self.builder.ins().icmp_imm_s(IntCC::Equal, res, 0);
        let sf = self.msb(res, size);
        let pf_src = self.pf_src(res);
        self.store_flags(mask, cf, pf_src, zero8, zf, sf, of);

        if let Some(cont) = cont {
            self.builder.ins().jump(cont, &[]);
            self.builder.seal_block(cont);
            self.builder.switch_to_block(cont);
        }
    }

    /// Widening multiply (mirrors interp `Mul`). CF=OF set iff the product spills
    /// the low half. For size ≤ 4 the product fits in I64; size 8 uses umulhi/smulhi.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_mul(
        &mut self,
        lo_t: u32,
        hi_t: u32,
        a: Value,
        b: Value,
        size: u8,
        signed: bool,
        mask: FlagMask,
    ) {
        let m = self.mask_imm(size);
        let (lo, hi, overflow) = if size < 8 {
            let n = (size * 8) as i64;
            let (va, vb) = if signed {
                (self.sign_extend(a, size), self.sign_extend(b, size))
            } else {
                (
                    self.builder.ins().band_imm_s(a, m),
                    self.builder.ins().band_imm_s(b, m),
                )
            };
            let prod = self.builder.ins().imul(va, vb);
            let lo = self.builder.ins().band_imm_s(prod, m);
            let hi_sh = self.builder.ins().ushr_imm_s(prod, n);
            let hi = self.builder.ins().band_imm_s(hi_sh, m);
            let of = if signed {
                let sl = self.sign_extend(lo, size);
                self.builder.ins().icmp(IntCC::NotEqual, prod, sl)
            } else {
                self.builder.ins().icmp_imm_s(IntCC::NotEqual, hi, 0)
            };
            (lo, hi, of)
        } else {
            let lo = self.builder.ins().imul(a, b);
            let hi = if signed {
                self.builder.ins().smulhi(a, b)
            } else {
                self.builder.ins().umulhi(a, b)
            };
            let of = if signed {
                let sl = self.builder.ins().sshr_imm_s(lo, 63);
                self.builder.ins().icmp(IntCC::NotEqual, hi, sl)
            } else {
                self.builder.ins().icmp_imm_s(IntCC::NotEqual, hi, 0)
            };
            (lo, hi, of)
        };
        self.set(lo_t, lo);
        self.set(hi_t, hi);
        if !mask.is_none() || !self.full_flag_mask.is_none() {
            self.flag_recipe = Some(FlagRecipe::Mul { a, b, size, signed });
            let zero8 = self.builder.ins().iconst(types::I8, 0);
            // CF_OF stores only cf and of, so pass `overflow` for both — but with a PF
            // source that means PF=0; a raw zero byte has even parity and means PF=1.
            let pf0 = self.pf_src_const(false);
            self.store_flags(mask, overflow, pf0, zero8, zero8, zero8, overflow);
        }
    }

    /// Divide via the imported helper (§14 #DE). Writes quotient/remainder to a
    /// stack slot; on `#DE` (helper returns nonzero) store RIP and trap out.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_div(
        &mut self,
        quot_t: u32,
        rem_t: u32,
        hi: Value,
        lo: Value,
        divisor: Value,
        size: u8,
        signed: bool,
    ) {
        let sz = self.iconst(size as u64);
        let sg = self.iconst(signed as u64);
        let (ss, inst) = self.call_with_out_slot(self.helpers.div, &[hi, lo, divisor, sz, sg]);
        let de = self.builder.inst_results(inst)[0];

        let ok = self.begin_trap_fork(de);
        let rip = self.iconst(self.cur_addr);
        self.store_cpu(self.offsets.rip, rip);
        // `#DE` is vector 0; publish it so the dispatcher reads a defined vector.
        let vec0 = self.iconst(0);
        self.store_mem(MEMCTX_EXCEPTION_VECTOR, vec0);
        self.ret(RET_EXCEPTION);

        self.builder.switch_to_block(ok);
        let q = self.builder.ins().stack_load(types::I64, types::I64, ss, 0);
        let r = self.builder.ins().stack_load(types::I64, types::I64, ss, 8);
        self.set(quot_t, q);
        self.set(rem_t, r);
    }

    pub(crate) fn mask_imm(&self, size: u8) -> i64 {
        if size >= 8 {
            -1
        } else {
            (1i64 << (size * 8)) - 1
        }
    }

    /// Rotate `vm` (masked to `size`) by `cnt`, within the operand width.
    pub(crate) fn rotate(&mut self, vm: Value, cnt: Value, size: u8, left: bool) -> Value {
        if size >= 8 {
            if left {
                self.builder.ins().rotl(vm, cnt)
            } else {
                self.builder.ins().rotr(vm, cnt)
            }
        } else {
            let sv = self.builder.ins().ireduce(int_ty(size), vm);
            let r = if left {
                self.builder.ins().rotl(sv, cnt)
            } else {
                self.builder.ins().rotr(sv, cnt)
            };
            self.builder.ins().uextend(types::I64, r)
        }
    }

    pub(crate) fn logic(&mut self, dst: u32, r: Value, size: u8, mask: FlagMask) {
        let res = self.mask(r, size);
        let zero8 = self.builder.ins().iconst(types::I8, 0);
        let zf = self.builder.ins().icmp_imm_s(IntCC::Equal, res, 0);
        let sf = self.msb(res, size);
        let pf_src = self.pf_src(res);
        self.set(dst, res);
        self.flag_recipe = Some(FlagRecipe::Logic { result: res, size });
        self.store_flags(mask, zero8, pf_src, zero8, zf, sf, zero8);
    }

    /// The `pf_src` byte for a computed result — just its low byte, since PF is the
    /// even parity of that byte. Emitting the parity here instead cost a `popcnt`
    /// sequence per block for a flag nothing hot reads.
    pub(crate) fn pf_src(&mut self, res: Value) -> Value {
        self.builder.ins().ireduce(types::I8, res)
    }

    /// The `af_src` byte for an arithmetic result: `a ^ b ^ res`, whose bit 4 is the
    /// carry out of bit 3 for addition and the borrow into it for subtraction. A
    /// carry-in is already folded into `res`, so `adc`/`sbb` need no special case.
    pub(crate) fn af_src(&mut self, a: Value, b: Value, res: Value) -> Value {
        let x = self.builder.ins().bxor(a, b);
        let x = self.builder.ins().bxor(x, res);
        self.builder.ins().ireduce(types::I8, x)
    }

    /// A `pf_src` byte encoding a constant PF. Note that clearing PF needs an
    /// ODD-parity byte, so a plain zero would set it.
    pub(crate) fn pf_src_const(&mut self, v: bool) -> Value {
        let b = if v { PF_SRC_ONE } else { PF_SRC_ZERO };
        self.builder.ins().iconst(types::I8, b as i64)
    }

    /// A `pf_src` byte encoding PF equal to the 0/1 value `v`: the byte's parity is
    /// even exactly when `v` is 1.
    pub(crate) fn pf_src_from_bool(&mut self, v: Value) -> Value {
        self.builder.ins().bxor_imm_s(v, 1)
    }

    /// Architectural PF, derived from the stored source byte. Only `jp`/`setp`,
    /// `pushf` and `lahf` reach this.
    pub(crate) fn load_pf(&mut self) -> Value {
        let s = self.load_flag_u64(self.offsets.pf_src);
        self.parity(s)
    }

    /// Architectural AF (bit 4 of the source byte). Reachable only through `pushf`
    /// and `lahf` — x86 has no conditional branch on AF.
    pub(crate) fn load_af(&mut self) -> Value {
        let s = self.load_flag_u64(self.offsets.af_src);
        let b = self.builder.ins().ushr_imm_s(s, 4);
        let b = self.builder.ins().band_imm_s(b, 1);
        self.builder.ins().ireduce(types::I8, b)
    }

    pub(crate) fn parity(&mut self, res: Value) -> Value {
        let low = self.builder.ins().band_imm_s(res, 0xff);
        let pc = self.builder.ins().popcnt(low);
        let lsb = self.builder.ins().band_imm_s(pc, 1);
        // Even parity → PF set.
        self.builder.ins().icmp_imm_s(IntCC::Equal, lsb, 0)
    }

    /// Store the flags `mask` selects.
    ///
    /// `pf_src` and `af_src` are SOURCE bytes, not flag values: build them
    /// with [`Self::pf_src`] / [`Self::af_src`] / [`Self::pf_src_const`] /
    /// [`Self::pf_src_from_bool`]. A raw zero means AF=0 but PF=**1**, because PF is
    /// the even parity of its source byte.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store_flags(
        &mut self,
        mask: FlagMask,
        cf: Value,
        pf_src: Value,
        af_src: Value,
        zf: Value,
        sf: Value,
        of: Value,
    ) {
        let m = mask.0;
        self.record_omitted_flags(mask);
        if m & 0b00_0001 != 0 {
            self.store_flag(self.offsets.cf, cf);
        }
        if m & 0b00_0010 != 0 {
            self.store_flag(self.offsets.pf_src, pf_src);
        }
        if m & 0b00_0100 != 0 {
            self.store_flag(self.offsets.af_src, af_src);
        }
        if m & 0b00_1000 != 0 {
            self.store_flag(self.offsets.zf, zf);
        }
        if m & 0b01_0000 != 0 {
            self.store_flag(self.offsets.sf, sf);
        }
        if m & 0b10_0000 != 0 {
            self.store_flag(self.offsets.of, of);
        }
    }

    fn record_omitted_flags(&mut self, mask: FlagMask) {
        let m = mask.0;
        for i in 0..6 {
            if self.full_flag_mask.0 & !m & (1 << i) != 0 {
                let recipe = Some(self.flag_recipe.expect("unconditional ALU recipe"));
                if let Some(flags) = &mut self.instruction_flags {
                    flags.pending[i] = recipe;
                    flags.written |= 1 << i;
                    flags.stored &= !(1 << i);
                } else {
                    self.pending_flags[i] = recipe;
                    self.gpr_sync
                        .write(self.builder.current_block().unwrap(), 16 + i);
                }
            }
        }
    }

    /// `cond` as a value and whether it must be inverted: a branch takes the
    /// other edge instead of computing the negation (xj-to9.97).
    pub(crate) fn eval_cond_polarity(&mut self, cond: Cond) -> (Value, bool) {
        let positive = match cond {
            Cond::Ne => Cond::Eq,
            Cond::AboveEq => Cond::Below,
            Cond::Above => Cond::BelowEq,
            Cond::NoSign => Cond::Sign,
            Cond::NoOverflow => Cond::Overflow,
            Cond::NoParity => Cond::Parity,
            // ZF = 0 and SF = OF is the negation of LessEq, one op shorter.
            Cond::Greater => Cond::LessEq,
            _ => return (self.eval_cond(cond), false),
        };
        (self.eval_cond(positive), true)
    }

    pub(crate) fn eval_cond(&mut self, cond: Cond) -> Value {
        let f = |t: &mut Self, off: i32| t.load_flag(off);
        match cond {
            Cond::Eq => f(self, self.offsets.zf),
            Cond::Ne => {
                let z = f(self, self.offsets.zf);
                self.not(z)
            }
            Cond::Below => f(self, self.offsets.cf),
            Cond::AboveEq => {
                let c = f(self, self.offsets.cf);
                self.not(c)
            }
            Cond::BelowEq => {
                let c = f(self, self.offsets.cf);
                let z = f(self, self.offsets.zf);
                self.builder.ins().bor(c, z)
            }
            Cond::Above => {
                let c = f(self, self.offsets.cf);
                let z = f(self, self.offsets.zf);
                let o = self.builder.ins().bor(c, z);
                self.not(o)
            }
            Cond::Less => {
                let s = f(self, self.offsets.sf);
                let o = f(self, self.offsets.of);
                self.builder.ins().icmp(IntCC::NotEqual, s, o)
            }
            Cond::GreaterEq => {
                let s = f(self, self.offsets.sf);
                let o = f(self, self.offsets.of);
                self.builder.ins().icmp(IntCC::Equal, s, o)
            }
            Cond::LessEq => {
                let s = f(self, self.offsets.sf);
                let o = f(self, self.offsets.of);
                let ne = self.builder.ins().icmp(IntCC::NotEqual, s, o);
                let z = f(self, self.offsets.zf);
                self.builder.ins().bor(ne, z)
            }
            Cond::Greater => {
                let s = f(self, self.offsets.sf);
                let o = f(self, self.offsets.of);
                let eq = self.builder.ins().icmp(IntCC::Equal, s, o);
                let z = f(self, self.offsets.zf);
                let nz = self.not(z);
                self.builder.ins().band(eq, nz)
            }
            Cond::Sign => f(self, self.offsets.sf),
            Cond::NoSign => {
                let s = f(self, self.offsets.sf);
                self.not(s)
            }
            Cond::Overflow => f(self, self.offsets.of),
            Cond::NoOverflow => {
                let o = f(self, self.offsets.of);
                self.not(o)
            }
            // PF is stored as a source byte, so `jp`/`setp` pay the parity here — the
            // cold side of the trade that keeps it off every flag-setting op.
            Cond::Parity => self.load_pf(),
            Cond::NoParity => {
                let p = self.load_pf();
                self.not(p)
            }
        }
    }

    pub(crate) fn not(&mut self, b: Value) -> Value {
        self.builder.ins().bxor_imm_s(b, 1)
    }

    /// Defer before any access overlapping the Trap window (§5.2). Masked operands
    /// use their full span here; the interpreter applies instruction-specific memory
    /// masking rules.
    fn defer_mmio(&mut self, addr: Value, size: u8) {
        if let Some((lo, hi)) = self.mmio {
            // An access can start before the window and still overlap it.
            let first = self.iconst(lo.saturating_sub(u64::from(size) - 1));
            let end = self.iconst(hi);
            let ge = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, addr, first);
            let lt = self.builder.ins().icmp(IntCC::UnsignedLessThan, addr, end);
            let overlaps = self.builder.ins().band(ge, lt);
            // Sparse helpers form element addresses with wrapping_add. Any wrapped
            // span can reach the Trap window even when its base is above the window.
            let last_base = self.iconst(u64::MAX - (u64::from(size) - 1));
            let wraps = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, addr, last_base);
            let defer = self.builder.ins().bor(overlaps, wraps);
            let ok = self.begin_trap_fork(defer);
            let rip = self.iconst(self.cur_addr);
            self.store_cpu(self.offsets.rip, rip);
            self.ret(RET_MMIO_DEFER);
            self.builder.switch_to_block(ok);
        }
    }

    // --- memory ---

    /// Bounds-check `[addr, addr+size)` against the guest buffer; on failure store
    /// the fault info + RIP and return `RET_UNMAPPED`. Leaves the builder in the
    /// success block and returns the host address `base + addr`.
    pub(crate) fn checked_addr(&mut self, addr: Value, size: u8, access: u64) -> Value {
        // Reuse a bound check already emitted for this exact `(addr, size)` in this
        // block — the RMW `Load`+`Store` pair on one effective address. The load's
        // read-fault is what x86 raises first, so skipping the store's check is
        // faithful; the cached host pointer dominates (same straight-line block).
        if let Some(&(_, _, host)) = self
            .checked_ea
            .iter()
            .find(|&&(a, s, _)| a == addr && s == size)
        {
            if access == 1 {
                return self.preflight_crossing_store(addr, host, size);
            }
            return host;
        }
        let memsize = self.load_mem(MEMCTX_SIZE);
        let szc = self.iconst(size as u64);
        let end = self.builder.ins().iadd(addr, szc);
        let gt = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, end, memsize);
        let ov = self.builder.ins().icmp(IntCC::UnsignedLessThan, end, addr);
        let mut oob = self.builder.ins().bor(gt, ov);
        // Identity mapping (§4.1): the guest space is `[guest_base, size)`, so an
        // address below the base has no backing and must trap. Emitted only for a
        // non-zero base — a zero base leaves the check (and the host computation
        // below) byte-identical to the zero-based path.
        let mut below_base = None;
        if self.guest_base != 0 {
            let gb = self.iconst(self.guest_base);
            let below = self.builder.ins().icmp(IntCC::UnsignedLessThan, addr, gb);
            oob = self.builder.ins().bor(oob, below);
            below_base = Some(below);
        }

        let fault = self.builder.create_block();
        if self.helpers.precise_split_stores && access == 1 {
            self.builder.set_cold_block(fault);
        }
        let ok = self.builder.create_block();
        if self.helpers.precise_split_stores && access == 1 && self.guest_base == 0 {
            // Subtracting the width checks address wrap without materializing
            // two boolean comparisons on the ordinary precise-store path.
            let short =
                self.builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, memsize, i64::from(size));
            let limit = self.builder.ins().iadd_imm_s(memsize, -i64::from(size));
            let compare = self.builder.create_block();
            self.builder.ins().brif(short, fault, &[], compare, &[]);
            self.builder.seal_block(compare);
            self.builder.switch_to_block(compare);
            let beyond = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, addr, limit);
            self.builder.ins().brif(beyond, fault, &[], ok, &[]);
        } else {
            self.builder.ins().brif(oob, fault, &[], ok, &[]);
        }
        self.builder.seal_block(fault);
        self.builder.seal_block(ok);

        self.builder.switch_to_block(fault);
        // Report the first byte that is actually unbacked, not the operand base. One
        // bounds check covers the whole `[addr, addr+size)`, so naming the base for a
        // 32-byte vector operand whose tail crosses the end names an address the
        // embedder has already mapped: it would map it again, retry, fault identically,
        // and loop, with no way to work around it — the information was gone before the
        // `Exit` was built. The interpreter splits vectors into eight-byte transfers
        // and refines an unmapped transfer to its first unavailable byte (§5.2),
        // so both tiers name the span top even when it falls inside a transfer.
        //
        // All of it is emitted INSIDE the fault block, which every value here dominates,
        // so the hot path is unchanged.
        let past_end = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, addr, memsize);
        let start = self.builder.ins().select(past_end, addr, memsize);
        // Two cases have no meaningful sub-address and report the operand as given:
        // an address below `guest_base` (nothing about it is backed) and a
        // wrapping `addr + size` (there is no coherent tail to name).
        let whole = match below_base {
            Some(below) => self.builder.ins().bor(ov, below),
            None => ov,
        };
        let start = self.builder.ins().select(whole, addr, start);
        self.store_mem(MEMCTX_FAULT_ADDR, start);
        // ...and the width of the part that is unbacked, so address and size stay
        // consistent with each other.
        let szc2 = self.iconst(size as u64);
        let tail = self.builder.ins().isub(end, start);
        let szc2 = self.builder.ins().select(whole, szc2, tail);
        self.store_mem(MEMCTX_FAULT_SIZE, szc2);
        // SDM Vol 1 §3.3.7.1: SS classification is an immediate bit, with
        // no added generated instructions. Spans exclude the non-canonical hole,
        // so host-fault trap records and landing pads cannot observe such pointers.
        // SDM Vol 2A §2.7.7: embedded broadcast's decoded operand is one
        // element. xj-au4.2 owns the existing full-transfer/value bug; classify
        // this miss by the decoded carrier without changing that transfer here.
        // Encode only when the transfer exceeds the carrier. Inline code never
        // writes helper fields; the access immediate has no hot-path cost.
        let carrier = if self.access_bytes != 0 && self.access_bytes < u16::from(size) {
            u64::from(self.access_bytes) << 8
        } else {
            0
        };
        let acc = self.iconst(
            access | (u64::from(self.stack_access) << 1) | carrier | (u64::from(size) << 24),
        );
        self.store_mem(MEMCTX_FAULT_ACCESS, acc);
        let rip = self.iconst(self.cur_addr);
        self.store_cpu(self.offsets.rip, rip);
        let base = addr;
        self.store_mem(MEMCTX_LINK_SLOT, base);
        self.store_mem(MEMCTX_NEXT_ENTRY, rip);
        self.ret(RET_UNMAPPED_DETAIL);

        self.builder.switch_to_block(ok);
        self.defer_mmio(addr, size);
        let base = self.load_mem(MEMCTX_BASE);
        // `base` is the host address of guest `guest_base`. Rebase the guest address to a
        // backing offset before adding — but only when the base is non-zero, so the zero
        // case emits exactly one `iadd(base, addr)`.
        let host = if self.guest_base == 0 {
            self.builder.ins().iadd(base, addr)
        } else {
            let gb = self.iconst(self.guest_base);
            let off = self.builder.ins().isub(addr, gb);
            self.builder.ins().iadd(base, off)
        };
        let host = if access == 1 {
            self.preflight_crossing_store(addr, host, size)
        } else {
            host
        };
        self.checked_ea.push((addr, size, host));
        #[cfg(test)]
        trap_tests::record_checked_addr(host);
        host
    }

    fn store_addr_aligned(&self, addr: Value, size: u8, depth: u8) -> bool {
        let addr = self.builder.func.dfg.resolve_aliases(addr);
        if self
            .aligned_store_addrs
            .iter()
            .any(|&(a, n)| self.builder.func.dfg.resolve_aliases(a) == addr && n >= size)
        {
            return true;
        }
        if depth == 0 {
            return false;
        }
        let mask = i64::from(size) - 1;
        let Some(inst) = self.builder.func.dfg.value_def(addr).inst() else {
            return false;
        };
        use ir::{InstructionData, Opcode};
        match self.builder.func.dfg.insts[inst] {
            InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                imm,
            } => imm.bits() & mask == 0,
            InstructionData::Binary { opcode, args } => {
                let aligned = |v| self.store_addr_aligned(v, size, depth - 1);
                match opcode {
                    Opcode::Iadd | Opcode::Isub => aligned(args[0]) && aligned(args[1]),
                    Opcode::Band | Opcode::Imul => aligned(args[0]) || aligned(args[1]),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// SDM Vol 3A §§7.5–7.6: a faulting store must be restartable without
    /// committed destination bytes. Probe before any of its host transfers.
    fn preflight_crossing_store(&mut self, addr: Value, host: Value, size: u8) -> Value {
        if !self.helpers.precise_split_stores {
            return host;
        }
        self.preflight_split_store(addr, host, size)
    }

    fn preflight_split_store(&mut self, addr: Value, host: Value, size: u8) -> Value {
        if size == 1 || (!self.aarch64 && size < 16) {
            return host;
        }
        // HostRam requires equal host/guest offsets modulo 16. An architectural
        // alignment check proves that an operand up to 16 bytes cannot cross.
        if size <= 16 && self.store_addr_aligned(addr, size, 16) {
            return host;
        }
        if self
            .preflighted_stores
            .iter()
            .any(|&(a, n)| a == addr && n >= size)
        {
            return host;
        }
        self.preflighted_stores.push((addr, size));
        // Use host addresses: externally supplied backing need not have the
        // guest address's page offset.
        let page = x86jit_core::memory::host_page_size() as i64;
        // A negative biased offset fits every supported host page size. The
        // sign test avoids materializing a large page-size-minus-width constant.
        let offset = self.builder.ins().bor_imm_s(host, -page);
        let end = self.builder.ins().iadd_imm_s(offset, i64::from(size) - 1);
        let sign = self.builder.ins().band_imm_s(end, i64::MIN);
        let crosses = self.builder.ins().icmp_imm_s(IntCC::Equal, sign, 0);
        let probe = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I64);
        self.builder.set_cold_block(probe);
        self.builder
            .ins()
            .brif(crosses, probe, &[], done, &[host.into()]);
        self.builder.seal_block(probe);
        self.builder.switch_to_block(probe);
        self.sync_guest_fault_state();
        let proofs = std::mem::take(&mut self.preflighted_stores);
        let bytes = self.iconst(u64::from(size));
        let cur = self.iconst(self.cur_addr);
        self.flush_gprs();
        self.store_cpu(self.offsets.rip, cur);
        // Actual-access preflight; read-denied pages use the cold permission fallback.
        // This integer-only check commits no guest bytes. Keep access ordering
        // at the actual store, and avoid turning a probe into a counted operation.
        let (sig, helper, _, _) = self.helpers.vstore_preflight;
        let helper = self.iconst(helper);
        let enabled =
            self.load_mem(std::mem::offset_of!(x86jit_core::jit_abi::MemCtx, time_enabled) as i32);
        let inst = self
            .builder
            .ins()
            .call_indirect(sig, helper, &[self.mem, bytes, addr, enabled]);
        self.trap_if_unmapped(inst);
        self.preflighted_stores = proofs;
        let host = self.builder.inst_results(inst)[0];
        self.builder.ins().jump(done, &[host.into()]);
        self.builder.seal_block(done);
        self.builder.switch_to_block(done);
        let host = self.builder.block_params(done)[0];
        #[cfg(test)]
        trap_tests::record_checked_addr(host);
        host
    }

    // One architectural #GP tail per function; recipe epochs share recovery
    // entries, while Cranelift SSA merges region GPRs at the common cold tail.
    fn check_alignment(&mut self, low: Value) {
        let tail = if let Some(tail) = self.alignment_tail {
            tail
        } else {
            let tail = self.builder.create_block();
            self.builder.set_cold_block(tail);
            self.builder.append_block_param(tail, types::I64);
            self.alignment_tail = Some(tail);
            tail
        };
        let target = if self.pending_flags.iter().all(Option::is_none) {
            tail
        } else {
            if let Some((block, _)) = self
                .alignment_recoveries
                .iter()
                .find(|(_, pending)| *pending == self.pending_flags)
            {
                *block
            } else {
                let block = self.builder.create_block();
                self.builder.set_cold_block(block);
                self.builder.append_block_param(block, types::I64);
                self.alignment_recoveries.push((block, self.pending_flags));
                block
            }
        };
        let ok = self.builder.create_block();
        let edge = self.builder.create_block();
        self.builder.set_cold_block(edge);
        self.builder.ins().brif(low, edge, &[], ok, &[]);
        self.builder.seal_block(edge);
        self.builder.switch_to_block(edge);
        // Keep RIP materialisation on the fault edge: hot code is and + cbnz.
        let rip = self.iconst(self.cur_addr);
        self.builder.ins().jump(target, &[rip.into()]);
        self.builder.seal_block(ok);
        self.builder.switch_to_block(ok);
    }

    fn emit_alignment_tail(&mut self) {
        let Some(tail) = self.alignment_tail else {
            return;
        };
        for (block, pending) in std::mem::take(&mut self.alignment_recoveries) {
            self.builder.switch_to_block(block);
            self.pending_flags = pending;
            self.recover_flags();
            let rip = self.builder.block_params(block)[0];
            self.builder.ins().jump(tail, &[rip.into()]);
        }
        self.builder.switch_to_block(tail);
        self.pending_flags = [None; 6];
        let rip = self.builder.block_params(tail)[0];
        self.store_cpu(self.offsets.rip, rip);
        let vector = self.iconst(13);
        self.store_mem(MEMCTX_EXCEPTION_VECTOR, vector);
        self.store_mem(MEMCTX_NEXT_ENTRY, rip);
        let cause = self.iconst(x86jit_core::fault::cause_to_wire(
            x86jit_core::FaultCause::RequiredAlignment,
        ));
        self.store_mem(MEMCTX_FAULT_ACCESS, cause);
        self.ret(RET_EXCEPTION_DETAIL);
    }

    // The helper's low 16 bits retain its transfer width. A smaller decoded
    // carrier is only consumed on a miss (embedded broadcast, xj-au4.2).
    pub(crate) fn memory_helper_bytes(&mut self, bytes: u16) -> Value {
        let carrier = if self.access_bytes != 0 && self.access_bytes < bytes {
            u64::from(self.access_bytes) << 16
        } else {
            0
        };
        self.iconst(u64::from(bytes) | carrier)
    }

    pub(crate) fn tag_stack_fault(&mut self) {
        if self.stack_access {
            let access = self.load_mem(MEMCTX_FAULT_ACCESS);
            let access = self.builder.ins().bor_imm_s(access, 2);
            self.store_mem(MEMCTX_FAULT_ACCESS, access);
        }
    }

    /// Inline guest-RAM load at `host`, applying the JIT tier (§8.2.3).
    /// On aarch64 AcqRel/FullTso emit LDR followed by a full DMB ISH;
    /// Fast and x86 hosts use a plain load.
    pub(crate) fn gload(&mut self, ty: Type, host: Value, off: i32) -> Value {
        self.host_fault_sync();
        let v = if ty == types::I128 && cfg!(target_arch = "x86_64") {
            let flags = guest_mem_flags(GuestAccessKind::Read, 8);
            let lo = self.builder.ins().load(types::I64, flags, host, off);
            let hi = self.builder.ins().load(types::I64, flags, host, off + 8);
            self.builder.ins().iconcat(lo, hi)
        } else {
            let flags = guest_mem_flags(GuestAccessKind::Read, ty.bytes() as u8);
            self.builder.ins().load(ty, flags, host, off)
        };
        if self.aarch64 && self.consistency != MemConsistency::Fast {
            self.builder.ins().fence();
        }
        v
    }

    /// Inline guest-RAM store of `val` at `host`, applying the JIT tier.
    /// On aarch64 AcqRel emits DMB ISH then STR; FullTso emits STR then
    /// DMB ISH, with no leading fence. Fast and x86 hosts use a plain store.
    pub(crate) fn gstore(&mut self, val: Value, host: Value, off: i32) {
        self.host_fault_sync();
        let ty = self.builder.func.dfg.value_type(val);
        let arm = self.aarch64;
        if arm && self.consistency == MemConsistency::AcqRel {
            self.builder.ins().fence();
        }
        if ty == types::I128 && cfg!(target_arch = "x86_64") {
            let flags = guest_mem_flags(GuestAccessKind::Write, 8);
            let (lo, hi) = self.builder.ins().isplit(val);
            self.builder.ins().store(flags, lo, host, off);
            self.builder.ins().store(flags, hi, host, off + 8);
        } else {
            let flags = guest_mem_flags(GuestAccessKind::Write, ty.bytes() as u8);
            self.builder.ins().store(flags, val, host, off);
        }
        if arm && self.consistency == MemConsistency::FullTso {
            self.builder.ins().fence();
        }
    }

    pub(crate) fn load_guest(&mut self, host: Value, size: u8) -> Value {
        let ty = int_ty(size);
        let v = self.gload(ty, host, 0);
        if size < 8 {
            self.builder.ins().uextend(types::I64, v)
        } else {
            v
        }
    }

    pub(crate) fn store_guest(&mut self, host: Value, val: Value, size: u8) {
        let v = if size < 8 {
            self.builder.ins().ireduce(int_ty(size), val)
        } else {
            val
        };
        self.gstore(v, host, 0);
    }

    /// The write barrier for an inlined guest store: report it to the SMC code-page
    /// table and to the embedder's watched data ranges.
    ///
    /// The interpreter gets both from `Memory::note_write`; the JIT inlines stores as raw
    /// host writes, so without this neither facility sees them. Skipping the SMC half is
    /// a live defect: a guest that patches another block and calls it runs the STALE
    /// translation under the JIT while the interpreter observes the patch — and the test
    /// suite cannot see it, because every JIT-backed SMC test writes from the *embedder*
    /// side.
    ///
    /// Two independent gates decide whether to call out, and neither is precise — the
    /// helper is:
    ///
    /// - **watch**: a LIVE relaxed load of `Memory::watch_count` through
    ///   `MemCtx.watch_count_ptr`, then an acquire fence and bit probe on the
    ///   nonzero path. Observing registration's count increment also observes its
    ///   bitmap bit. Unwatched
    ///   — the normal case — costs a pointer load, a
    ///   dependent load of a shared-clean atomic, and a never-taken branch.
    /// - **code**: the `Memory::code_range` watermark, one shift/subtract/unsigned
    ///   compare. No zero-gate exists for it, so this one is always evaluated.
    ///
    /// `guest_addr` is the pre-rebase guest address; `size` the store width.
    pub(crate) fn note_store(&mut self, guest_addr: Value, size: u8) {
        let probe = self.builder.create_block();
        let doit = self.builder.create_block();
        let cont = self.builder.create_block();
        // The two gates branch SEPARATELY rather than being `bor`ed into one condition.
        // Combining them made the backend materialize both predicates into registers
        // (`setnz` / `setb` / `orl` / `testb`) before branching once; two branches let
        // each `icmp` fuse with its own jump. Both are overwhelmingly not-taken.
        //
        // Code first, and straight to the helper. Testing watch first and reaching the
        // helper through `probe` would be wrong as well as slower: `probe` returns to
        // `cont` when the watch bit is clear, so a store that is both watched-page-adjacent
        // and inside the code range could leave without reporting. It also keeps
        // `maybe_code` out of `probe`, which it does not dominate.
        let watch_gate = self.builder.create_block();

        // The SMC watermark. Unlike the watch count there is no usually-zero gate to hide
        // behind — code pages exist as soon as anything has run — so the cheap test IS the
        // range test: a shift, a subtract and an unsigned compare against a
        // `(lo << 32) | len` word of 64 KiB granule indices, loaded whole. Stack and heap stores
        // sit outside any real image's code extent and fall through it. `len == 0`
        // (nothing marked yet) makes the compare false for every address, so "no code"
        // needs no separate branch. `Memory::widen_code_range` keeps `lo` one granule low,
        // which is what lets this test the store's FIRST byte only and still catch one
        // that spills into the range's first page.
        let crp = self.load_mem(MEMCTX_CODE_RANGE_PTR); // -> &AtomicU64 code_range
        let cr = self
            .builder
            .ins()
            // Acquire the precise tags published before widening the watermark.
            .atomic_load(types::I64, MemFlagsData::trusted(), crp);
        let store_granule = self
            .builder
            .ins()
            .ushr_imm_s(guest_addr, CODE_RANGE_BITS as i64);
        let code_lo = self.builder.ins().ushr_imm_s(cr, 32);
        // `ireduce`+`uextend` is a plain 32-bit move (zero-extending); `band_imm` with
        // 0xffff_ffff put the mask in the CONSTANT POOL and made this a memory operand.
        let code_len = self.builder.ins().ireduce(types::I32, cr);
        let code_len = self.builder.ins().uextend(types::I64, code_len);
        let rel = self.builder.ins().isub(store_granule, code_lo);
        let maybe_code = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, rel, code_len);
        self.builder
            .ins()
            .brif(maybe_code, doit, &[], watch_gate, &[]);
        self.builder.seal_block(watch_gate);
        self.builder.switch_to_block(watch_gate);
        let wcp = self.load_mem(MEMCTX_WATCH_COUNT_PTR); // -> &AtomicUsize watch_count
        let wc = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), wcp, 0);
        let watched = self.builder.ins().icmp_imm_s(IntCC::NotEqual, wc, 0);
        self.builder.ins().brif(watched, probe, &[], cont, &[]);
        self.builder.seal_block(probe);
        // Both the inline page test and the helper call are laid out cold, sunk past the
        // epilogue, leaving the HOT store path a count load and a branch. That layout is a
        // requirement, not an accident: putting the page test in the hot stream doubled a
        // store's emitted code and regressed a frontend-bound workload that watches nothing
        // (`watched` is false, so neither cold block is entered or pulled into the hot
        // cache lines). The win goes to a workload that DOES watch (one measured workload spent
        // 7.7% of cycles in this barrier): its stores hit `probe`, and the ones to
        // UNWATCHED pages — the vast majority, since the embedder watches a few small
        // textures/index buffers scattered across a 41 GiB heap — return without the
        // C-ABI call at all.
        self.builder.set_cold_block(probe);
        self.builder.set_cold_block(doit);

        // Something is watched somewhere -> test THIS store's page inline. Stopping at
        // the count and calling the helper instead makes one watched page anywhere turn
        // every store in the process into a call into Rust, which then walks the store's
        // pages only to find, almost always, that they are not watched.
        self.builder.switch_to_block(probe);
        // Pair the relaxed count load with WatchPages::watch's release increment
        // before any bitmap read. Cranelift's full fence supplies acquire ordering
        // on both hosts while keeping the zero-count path barrier-free.
        self.builder.ins().fence();
        let page = self
            .builder
            .ins()
            .ushr_imm_s(guest_addr, CODE_PAGE_BITS as i64);
        let page = if self.guest_base >> CODE_PAGE_BITS == 0 {
            page
        } else {
            let base_page = self.iconst(self.guest_base >> CODE_PAGE_BITS);
            self.builder.ins().isub(page, base_page)
        };
        let word_idx = self.builder.ins().ushr_imm_s(page, 6);
        let byte_off = self.builder.ins().imul_imm_s(word_idx, 8);
        let bits = self.load_mem(MEMCTX_WATCH_BITS_PTR);
        let wptr = self.builder.ins().iadd(bits, byte_off);
        // No bounds check: the store was bounds-checked against `MemCtx.size` above and
        // the table covers that span (`Memory::watch_bits_cover_size`, asserted at run
        // start). Plain load, matching `WatchPages::is_watched`'s Relaxed read.
        let word = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), wptr, 0);
        let shift = self.builder.ins().band_imm_s(page, 63);
        let bit = self.builder.ins().ushr(word, shift);
        let hit = self.builder.ins().band_imm_s(bit, 1);

        // A store can straddle two pages, and the watched one may be the SECOND — the
        // page of the first byte alone would silently lose it, which is the shape of the
        // two under-reporting bugs this facility has already shipped. Rather than test
        // both pages inline, fall back to the helper whenever the store crosses a
        // boundary; it walks every page the store touches. Crossing is rare, and the
        // inline path stays a single test.
        let off_in_page = self.builder.ins().band_imm_s(guest_addr, PAGE_MASK);
        let end = self.builder.ins().iadd_imm_s(off_in_page, size as i64);
        let crosses = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThan, end, PAGE_BYTES);
        let crosses = self.builder.ins().uextend(types::I64, crosses);
        let need = self.builder.ins().bor(hit, crosses);
        self.builder.ins().brif(need, doit, &[], cont, &[]);
        self.builder.seal_block(doit);

        self.builder.switch_to_block(doit);
        let mem_self = self.load_mem(MEMCTX_MEM_SELF);
        let len = self.iconst(size as u64);
        // note_write only records dirty pages; it cannot change protections.
        let preflighted = std::mem::take(&mut self.preflighted_stores);
        let next = self.iconst(self.smc.as_ref().map_or(0, |p| p.next));
        let end = self.iconst(self.smc.as_ref().map_or(0, |_| self.guest_end));
        let mut helper = self.helpers.note_watch;
        if self.builder.func.dfg.signatures[helper.0].params.len() == 4 {
            // Application alone calls this barrier. Import its extension lazily
            // so unused declarations do not change Machine unit digests.
            let mut signature = self.builder.func.dfg.signatures[helper.0].clone();
            signature.params.extend([AbiParam::new(types::I64); 2]);
            signature.returns = vec![AbiParam::new(types::I64)];
            helper.0 = self.builder.import_signature(signature);
            self.helpers.note_watch = helper;
        }
        let call = self.call_helper(helper, &[mem_self, guest_addr, len, next, end]);
        self.preflighted_stores = preflighted;
        if self.smc.is_some() {
            let code = self.builder.inst_results(call)[0];
            self.smc_store_exit(code);
        }
        self.builder.ins().jump(cont, &[]);

        self.builder.seal_block(cont);
        self.builder.switch_to_block(cont);
    }

    // --- registers ---

    pub(crate) fn read_reg(&mut self, reg: Reg) -> Value {
        match reg.gpr_index() {
            Some(i) => self.read_gpr(i),
            None => self.load_cpu(self.reg_off(reg)),
        }
    }

    pub(crate) fn read_gpr(&mut self, index: usize) -> Value {
        if let Some(vars) = self.gpr_vars {
            return self.builder.use_var(vars[index]); // region: SSA Variable
        }
        if let Some(v) = self.gpr_cache[index] {
            return v;
        }
        let v = self.load_cpu(self.offsets.gpr(index));
        self.gpr_cache[index] = Some(v);
        v
    }

    pub(crate) fn write_reg(&mut self, reg: Reg, val: Value, size: u8) {
        match reg.gpr_index() {
            Some(i) => self.write_gpr(i, val, size),
            None => self.store_cpu(self.reg_off(reg), val),
        }
    }

    pub(crate) fn write_gpr(&mut self, index: usize, val: Value, size: u8) {
        let off = self.offsets.gpr(index);
        let new = match size {
            8 => val,
            4 => self.builder.ins().band_imm_s(val, 0xffff_ffff),
            2 => {
                let cur = self.read_gpr(index); // cached current value (no reload)
                let hi = self.builder.ins().band_imm_s(cur, !0xffffi64);
                let lo = self.builder.ins().band_imm_s(val, 0xffff);
                self.builder.ins().bor(hi, lo)
            }
            1 => {
                let cur = self.read_gpr(index);
                let hi = self.builder.ins().band_imm_s(cur, !0xffi64);
                let lo = self.builder.ins().band_imm_s(val, 0xff);
                self.builder.ins().bor(hi, lo)
            }
            _ => unreachable!("gpr write size 1/2/4/8"),
        };
        if let Some(vars) = self.gpr_vars {
            self.builder.def_var(vars[index], new); // region: stays in a Variable
            self.gpr_sync
                .write(self.builder.current_block().unwrap(), index);
        } else {
            // Write-through so CpuState is always current, and cache the new value.
            self.store_cpu(off, new);
            self.gpr_cache[index] = Some(new);
        }
    }

    /// Stores are candidates until the complete CFG (including loop back-edges)
    /// is known; GprSync removes those proved clean on every incoming path.
    fn sync_gprs(&mut self) {
        if let Some(vars) = self.gpr_vars {
            for (i, &var) in vars.iter().enumerate() {
                let v = self.builder.use_var(var);
                let inst = self.builder.ins().store(
                    MemFlagsData::trusted(),
                    v,
                    self.cpu,
                    self.offsets.gpr(i),
                );
                self.gpr_sync
                    .store(self.builder.current_block().unwrap(), i, inst);
            }
        }
    }

    /// Region mode: synchronize guest registers for helpers and dispatcher exits.
    pub(crate) fn flush_gprs(&mut self) {
        self.sync_gprs();
        if let Some(fv) = self.fuel_var {
            let v = self.builder.use_var(fv);
            self.store_mem(MEMCTX_FUEL, v); // the dispatcher reads this after the call
        }
    }

    /// SDM Vol 3A §7.5: expose pre-instruction state at a host guard fault.
    /// Without a landing pad or flag-location metadata, a signal handler cannot
    /// execute the cold recovery tail, so deferred flags must be stored eagerly.
    pub(crate) fn sync_guest_fault_state(&mut self) {
        if self.gpr_vars.is_some() {
            self.sync_gprs();
        }
        self.recover_flags();
    }

    /// `sync_guest_fault_state` before an inline guest access, which only an
    /// Application access needs. A compiled Machine access never host-faults
    /// (decision-33: a unit is admitted only on memory that does not recover
    /// host faults, and every inline host byte lies in a mapped, committed
    /// region, `compiled::admits`), so it leaves its omitted flags to the
    /// exits, each of which recovers them (`exit`, xj-to9.93).
    fn host_fault_sync(&mut self) {
        if self.machine.is_none() {
            self.sync_guest_fault_state();
        }
    }

    /// Reload the GPRs from `CpuState` after a helper that wrote them (cpuid, x87,
    /// rep-string). Region mode redefines the Variables; single-block mode drops the
    /// value cache so the next read reloads.
    pub(crate) fn reload_gprs(&mut self) {
        if let Some(vars) = self.gpr_vars {
            for (i, &var) in vars.iter().enumerate() {
                let v = self.load_cpu(self.offsets.gpr(i));
                self.builder.def_var(var, v);
            }
            self.gpr_sync.reload(self.builder.current_block().unwrap());
        } else {
            self.gpr_cache = [None; 16];
        }
    }

    pub(crate) fn reg_off(&self, reg: Reg) -> i32 {
        match reg {
            Reg::Rip => self.offsets.rip,
            Reg::FsBase => self.offsets.fs_base,
            Reg::GsBase => self.offsets.gs_base,
            _ => unreachable!("non-gpr reg expected"),
        }
    }

    // --- primitives ---

    pub(crate) fn val(&mut self, v: Val) -> Value {
        match v {
            Val::Temp(t) => self.temps[t as usize].expect("temp defined before use"),
            Val::Imm(i) => self.iconst(i),
        }
    }

    pub(crate) fn set(&mut self, dst: u32, v: Value) {
        self.temps[dst as usize] = Some(v);
    }

    pub(crate) fn iconst(&mut self, v: u64) -> Value {
        self.builder.ins().iconst(types::I64, v as i64)
    }

    /// Order guest accesses performed inside a helper against compiled accesses.
    /// The emitter supplies the access direction from its IR operation; helpers
    /// receiving already-loaded operands use `call_helper` instead.
    pub(crate) fn call_memory_helper(
        &mut self,
        helper: Helper,
        args: &[Value],
        access: Option<GuestAccessKind>,
    ) -> ir::Inst {
        let loads = matches!(
            access,
            Some(GuestAccessKind::Read | GuestAccessKind::ReadWrite)
        );
        let stores = matches!(
            access,
            Some(GuestAccessKind::Write | GuestAccessKind::ReadWrite)
        );
        if stores {
            if let Some(position) = &mut self.smc {
                position.helper_store = true;
            }
        }
        let (before, after) = match self.consistency {
            MemConsistency::Fast => (false, false),
            MemConsistency::AcqRel => (stores, loads),
            MemConsistency::FullTso => (loads, loads || stores),
        };
        // SDM Vol 3A §11.2.2, §11.2.4.1: ordinary accesses, including
        // string stores, obey the guest's ordering across this call boundary.
        if self.aarch64 && before {
            self.builder.ins().fence();
        }
        let call = self.call_helper(helper, args);
        // Place this before the caller's trap fork: a helper can commit partial
        // progress before reporting a fault or an interrupted string operation.
        if self.aarch64 && after {
            self.builder.ins().fence();
        }
        call
    }

    /// Call an imported Rust helper indirectly through its baked absolute address,
    /// so the compiled block emits no relocation for the call (AOT prerequisite).
    pub(crate) fn call_helper(&mut self, helper: Helper, args: &[Value]) -> ir::Inst {
        self.preflighted_stores.clear();
        let (sig, addr, counter, fp) = helper;
        let bracket = self.helpers.mxcsr_mode != 0
            && self.helpers.fp_control != x86jit_core::jit_abi::fp::default_control()
            && fp != HelperFp::IntegerOnly;
        // Count the call. Unlike the per-block instruction accounting this needs no
        // opt-in: a helper call is a C-ABI exit from compiled code running a whole
        // interpreter op, tens to hundreds of cycles, so the increment beside it is
        // noise.
        //
        // ATOMIC, not a plain load/add/store: several vcpus writing one `u64`
        // non-atomically is a host DATA RACE — undefined behaviour, not merely an
        // approximate counter — and the Rust side reads the same location. Nor is the
        // plain form cheaper: the cache line is shared and written either way, so it
        // ping-pongs between vcpus identically and going atomic adds the lock prefix,
        // not the sharing. `Relaxed` because nothing is ordered against this — it is a
        // counter, not a flag.
        let cptr = self.iconst(counter);
        let one = self.iconst(1);
        self.builder.ins().atomic_rmw(
            types::I64,
            MemFlagsData::trusted(),
            ir::AtomicRmwOp::Add,
            cptr,
            one,
        );

        if bracket {
            self.switch_fp_changed(x86jit_core::jit_abi::fp::default_control());
        }
        let callee = self.iconst(addr);
        let enabled = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.mem,
            std::mem::offset_of!(x86jit_core::jit_abi::MemCtx, time_enabled) as i32,
        );
        let mut args = args.to_vec();
        args.push(enabled);
        let call = self.builder.ins().call_indirect(sig, callee, &args);
        if !self.helper_keeps_flags(addr) {
            self.flag_values = None;
        }
        if bracket {
            self.switch_fp_changed(self.helpers.fp_control);
        }
        call
    }

    fn switch_fp_changed(&mut self, control: u64) {
        let sig = self.helpers.switch_fp.0;
        let f = self.iconst(self.helpers.switch_fp_changed);
        let value = self.iconst(control);
        self.builder.ins().call_indirect(sig, f, &[value]);
    }

    fn switch_fp(&mut self, control: u64) {
        let (sig, addr) = self.helpers.switch_fp;
        let f = self.iconst(addr);
        let value = self.iconst(control);
        self.builder.ins().call_indirect(sig, f, &[value]);
    }

    // Arm ARM DDI0487J.a §C5.2.7, FPCR.FZ/AH/FIZ: without AFP keep FZ clear and
    // flush with integer operations. Output classification is after rounding,
    // including a carry from the largest subnormal into the smallest normal.
    pub(crate) fn ftz_conversion(&mut self, source: Value, result: Value) -> Value {
        let r = self.ftz(result);
        if self.aarch64 && !self.helpers.afp && self.helpers.mxcsr_mode & 0x8000 != 0 {
            let zero = self.iconst(0);
            // fp_words expects a floating-point operand; the unused second
            // operand has the source's type so scalar/vector ABIs stay uniform.
            let zero = if self.builder.func.dfg.value_type(source).is_vector() {
                let z = self.builder.ins().splat(types::I64X2, zero);
                self.bitcast_v(z, types::F64X2)
            } else {
                self.bitcast_scalar(types::F64, zero)
            };
            self.fix_fp_boundary(source, zero, r, 4)
        } else {
            r
        }
    }

    pub(crate) fn fix_fp_boundary(&mut self, a: Value, b: Value, result: Value, op: u64) -> Value {
        let ty = self.builder.func.dfg.value_type(result);
        let double = ty.lane_type() == types::F64;
        let ity = match ty {
            types::F32 => types::I32,
            types::F64 => types::I64,
            types::F32X4 => types::I32X4,
            types::F64X2 => types::I64X2,
            _ => unreachable!(),
        };
        let bits = self.bitcast_v(result, ity);
        let mut abs_mask = self.builder.ins().iconst(
            ity.lane_type(),
            if double { i64::MAX } else { i32::MAX as i64 },
        );
        let mut minimum = self
            .builder
            .ins()
            .iconst(ity.lane_type(), if double { 1i64 << 52 } else { 1 << 23 });
        if ty.is_vector() {
            abs_mask = self.builder.ins().splat(ity, abs_mask);
            minimum = self.builder.ins().splat(ity, minimum);
        }
        let magnitude = self.builder.ins().band(bits, abs_mask);
        let mut boundary = self.builder.ins().icmp(IntCC::Equal, magnitude, minimum);
        if ty.is_vector() {
            boundary = self.builder.ins().vany_true(boundary);
        }
        let slow = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, ty);
        self.builder
            .ins()
            .brif(boundary, slow, &[], done, &[result.into()]);
        self.builder.switch_to_block(slow);
        let (alo, ahi) = self.fp_words(a);
        let (blo, bhi) = self.fp_words(b);
        let code = self.iconst(op);
        let format = self.iconst(u64::from(double));
        let mode = self.iconst(u64::from(self.helpers.mxcsr_mode));
        let (slot, _) = self.call_with_out_slot(
            self.helpers.fp_boundary,
            &[alo, ahi, blo, bhi, code, format, mode],
        );
        let r = self
            .builder
            .ins()
            .stack_load(types::I64, types::I128, slot, 0);
        let r = if ty.is_vector() {
            self.bitcast_v(r, ty)
        } else {
            let r = self.builder.ins().ireduce(ity, r);
            self.bitcast_scalar(ty, r)
        };
        self.builder.ins().jump(done, &[r.into()]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    fn fp_words(&mut self, f: Value) -> (Value, Value) {
        let ty = self.builder.func.dfg.value_type(f);
        if ty.is_vector() {
            let v = self.bitcast_v(f, types::I64X2);
            (
                self.builder.ins().extractlane(v, 0),
                self.builder.ins().extractlane(v, 1),
            )
        } else {
            let ity = if ty == types::F64 {
                types::I64
            } else {
                types::I32
            };
            let lo = self.bitcast_scalar(ity, f);
            let lo = if ity == types::I32 {
                self.builder.ins().uextend(types::I64, lo)
            } else {
                lo
            };
            let hi = self.iconst(0);
            (lo, hi)
        }
    }

    pub(crate) fn daz(&mut self, v: Value) -> Value {
        if self.helpers.mxcsr_mode & 0x40 == 0 {
            return v;
        }
        self.flush_subnormal(v)
    }

    pub(crate) fn ftz(&mut self, v: Value) -> Value {
        if self.helpers.mxcsr_mode & 0x8000 == 0 || !self.aarch64 || self.helpers.afp {
            return v;
        }
        self.flush_subnormal(v)
    }

    fn flush_subnormal(&mut self, v: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(v);
        let double = ty.lane_type() == types::F64;
        let ity = match ty {
            types::F32 => types::I32,
            types::F64 => types::I64,
            types::F32X4 => types::I32X4,
            types::F64X2 => types::I64X2,
            _ => unreachable!("SIMD float type"),
        };
        let exp = if double {
            0x7ff0_0000_0000_0000u64
        } else {
            0x7f80_0000
        };
        let sign = if double { 1u64 << 63 } else { 1u64 << 31 };
        let i = self.bitcast_v(v, ity);
        let mut e = self.builder.ins().iconst(ity.lane_type(), exp as i64);
        let mut s = self.builder.ins().iconst(ity.lane_type(), sign as i64);
        let mut zero = self.builder.ins().iconst(ity.lane_type(), 0);
        if ity.is_vector() {
            e = self.builder.ins().splat(ity, e);
            s = self.builder.ins().splat(ity, s);
            zero = self.builder.ins().splat(ity, zero);
        }
        let exponent = self.builder.ins().band(i, e);
        let tiny = self.builder.ins().icmp(IntCC::Equal, exponent, zero);
        let signed_zero = self.builder.ins().band(i, s);
        let r = if ity.is_vector() {
            self.builder.ins().bitselect(tiny, signed_zero, i)
        } else {
            self.builder.ins().select(tiny, signed_zero, i)
        };
        self.bitcast_v(r, ty)
    }

    pub(crate) fn round_mxcsr(&mut self, f: Value) -> Value {
        match (self.helpers.mxcsr_mode >> 13) & 3 {
            1 => self.builder.ins().floor(f),
            2 => self.builder.ins().ceil(f),
            3 => self.builder.ins().trunc(f),
            _ => self.builder.ins().nearest(f),
        }
    }

    /// Call a helper that writes two i64 results through a trailing out-pointer (div,
    /// bmi): allocate a 16-byte slot, append its address to `args`, and call. Returns
    /// `(slot, call_inst)`; the caller `stack_load`s offsets 0 and 8 where it needs them
    /// (div loads only after its trap fork, so the loads stay caller-placed).
    pub(crate) fn call_with_out_slot(
        &mut self,
        helper: Helper,
        args: &[Value],
    ) -> (ir::StackSlot, ir::Inst) {
        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            16,
            3,
        ));
        let out = self.builder.ins().stack_addr(types::I64, ss, 0);
        let mut full: Vec<Value> = args.to_vec();
        full.push(out);
        let inst = self.call_helper(helper, &full);
        (ss, inst)
    }

    pub(crate) fn mask(&mut self, v: Value, size: u8) -> Value {
        match size {
            s if s >= 8 => v,
            // 0xffff_ffff does not fit a sign-extended imm32, so `band_imm` would
            // materialize it from the constant pool — an extra load on the hottest
            // path in the lifter. Truncate-and-zero-extend lowers to a single
            // `movl`/`uxtw` instead.
            4 => {
                let n = self.builder.ins().ireduce(types::I32, v);
                self.builder.ins().uextend(types::I64, n)
            }
            _ => {
                let m = (1i64 << (size * 8)) - 1;
                self.builder.ins().band_imm_s(v, m)
            }
        }
    }

    /// Bit `size*8-1` of `v` as an I8 0/1 — the operand's sign bit.
    ///
    /// The obvious `band_imm(v, 1 << (size*8-1))` + `icmp` needs a 64-bit mask that
    /// fits no immediate form for size 4 or 8, so it costs a constant-pool load plus
    /// a `test`/`setcc` pair. A shift isolates the same bit with no constant at all.
    /// `v` need not be masked to `size`: the trailing `band` drops whatever sits
    /// above the sign bit.
    pub(crate) fn msb(&mut self, v: Value, size: u8) -> Value {
        let sh = self.builder.ins().ushr_imm_s(v, (size * 8 - 1) as i64);
        let bit = if size >= 8 {
            sh // shifting by 63 already leaves 0 or 1
        } else {
            self.builder.ins().band_imm_s(sh, 1)
        };
        self.builder.ins().ireduce(types::I8, bit)
    }

    pub(crate) fn sign_extend(&mut self, v: Value, from: u8) -> Value {
        if from >= 8 {
            return v;
        }
        let shift = (64 - from * 8) as i64;
        let up = self.builder.ins().ishl_imm_s(v, shift);
        self.builder.ins().sshr_imm_s(up, shift)
    }

    pub(crate) fn shift_count(&mut self, b: Value, size: u8) -> Value {
        let m = if size == 8 { 63 } else { 31 };
        self.builder.ins().band_imm_s(b, m)
    }

    pub(crate) fn load_cpu(&mut self, off: i32) -> Value {
        self.builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.cpu, off)
    }

    pub(crate) fn store_cpu(&mut self, off: i32, v: Value) {
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), v, self.cpu, off);
    }

    /// Reinterpret an I128 as a vector type (same bits). Cranelift requires an
    /// endianness for a lane-count-changing bitcast; the guest is little-endian.
    pub(crate) fn bitcast_v(&mut self, v: Value, ty: Type) -> Value {
        let flags = MemFlagsData::new().with_endianness(ir::Endianness::Little);
        self.builder.ins().bitcast(ty, flags, v)
    }

    pub(crate) fn bitcast_i128(&mut self, v: Value) -> Value {
        let flags = MemFlagsData::new().with_endianness(ir::Endianness::Little);
        self.builder.ins().bitcast(types::I128, flags, v)
    }

    /// Reinterpret a scalar of the same bit width (int<->float). No lane count
    /// changes, so no endianness specifier is needed.
    pub(crate) fn bitcast_scalar(&mut self, ty: Type, v: Value) -> Value {
        self.builder.ins().bitcast(ty, MemFlagsData::new(), v)
    }

    /// Keep the low `width` bits of an I64 opmask value (`width` ∈ {8,16,32,64}).
    pub(crate) fn mask_kwidth(&mut self, v: Value, width: u8) -> Value {
        if width >= 64 {
            v
        } else {
            self.builder
                .ins()
                .band_imm_s(v, ((1u64 << width) - 1) as i64)
        }
    }

    /// Reduce a 64-bit value to the `size`-byte integer type (no-op at size 8).
    pub(crate) fn narrow(&mut self, v: Value, size: u8) -> Value {
        if size >= 8 {
            v
        } else {
            self.builder.ins().ireduce(int_ty(size), v)
        }
    }

    /// Zero-extend a `size`-byte integer back to I64 (no-op at size 8).
    pub(crate) fn widen(&mut self, v: Value, size: u8) -> Value {
        if size >= 8 {
            v
        } else {
            self.builder.ins().uextend(types::I64, v)
        }
    }

    /// Emit `pshufb`: mask the index bytes to `0x8F` (keep the zero-select bit and
    /// the low nibble) so a set top bit maps to an out-of-range lane, then use
    /// Cranelift's `swizzle` (out-of-range → 0). `data`/`idx` are raw I128.
    pub(crate) fn emit_pshufb(&mut self, data: Value, idx: Value) -> Value {
        let dv = self.bitcast_v(data, types::I8X16);
        let iv = self.bitcast_v(idx, types::I8X16);
        let m = self.builder.ins().iconst(types::I8, 0x8f);
        let mvec = self.builder.ins().splat(types::I8X16, m);
        let masked = self.builder.ins().band(iv, mvec);
        let r = self.builder.ins().swizzle(dv, masked);
        self.bitcast_i128(r)
    }

    /// `palignr`: concatenate `dst` (high 16 bytes) with `src` (low 16), shift the
    /// 32-byte value right by `imm` bytes, keep the low 16. `imm` is a compile-time
    /// constant, so this lowers to at most two i128 shifts + an or (no shift-by-128).
    pub(crate) fn emit_palignr(&mut self, dst: Value, src: Value, imm: u8) -> Value {
        let shift = imm as i64 * 8; // bit shift over the 256-bit concatenation
        if imm >= 32 {
            let z = self.builder.ins().iconst(types::I64, 0);
            self.builder.ins().uextend(types::I128, z)
        } else if shift == 0 {
            src
        } else if shift < 128 {
            let lo = self.builder.ins().ushr_imm_s(src, shift);
            let hi = self.builder.ins().ishl_imm_s(dst, 128 - shift);
            self.builder.ins().bor(lo, hi)
        } else if shift == 128 {
            dst
        } else {
            self.builder.ins().ushr_imm_s(dst, shift - 128)
        }
    }

    /// EVEX `vptestm`/`vptestnm` → opmask: per lane, `(a & b) != 0` (or `== 0` for
    /// `neg`). Mirrors `emit_vpcmp_to_mask` but tests the AND against zero.
    ///
    /// `b_host`: when `Some`, the second operand is a memory vector at that (already
    /// bounds-checked) host base — chunk `c` is loaded from `[base + c*16]`; when `None`
    /// it is the register `b`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_vptest_to_mask(
        &mut self,
        k: u8,
        a: u8,
        b: u8,
        b_host: Option<Value>,
        elem: u8,
        width: u16,
        neg: bool,
        writemask: Option<u8>,
    ) {
        let vty = match elem {
            1 => types::I8X16,
            2 => types::I16X8,
            4 => types::I32X4,
            _ => types::I64X2,
        };
        let lanes_per_128 = 16u32 / elem as u32;
        let chunks = width as usize / 16;
        let cc = if neg { IntCC::Equal } else { IntCC::NotEqual };
        let mut acc = self.iconst(0);
        for c in 0..chunks {
            let av = match c {
                0 => self.load_xmm(a),
                1 => self.load_ymm_hi(a),
                n => self.load_zmm_hi(a, n - 2),
            };
            let bv = match b_host {
                Some(host) => self.gload(types::I128, host, (c * 16) as i32),
                None => match c {
                    0 => self.load_xmm(b),
                    1 => self.load_ymm_hi(b),
                    n => self.load_zmm_hi(b, n - 2),
                },
            };
            let va = self.bitcast_v(av, vty);
            let vb = self.bitcast_v(bv, vty);
            let anded = self.builder.ins().band(va, vb);
            let lane_ty = vty.lane_type();
            let zero = self.builder.ins().iconst(lane_ty, 0);
            let zerov = self.builder.ins().splat(vty, zero);
            let cmp = self.builder.ins().icmp(cc, anded, zerov);
            let lane_bits = self.builder.ins().vhigh_bits(types::I32, cmp);
            let wide = self.builder.ins().uextend(types::I64, lane_bits);
            let shifted = self
                .builder
                .ins()
                .ishl_imm_s(wide, (c as u32 * lanes_per_128) as i64);
            acc = self.builder.ins().bor(acc, shifted);
        }
        if let Some(wk) = writemask {
            let m = self.load_cpu(self.offsets.kmask(wk as usize));
            acc = self.builder.ins().band(acc, m);
        }
        let off = self.offsets.kmask(k as usize);
        self.store_cpu(off, acc);
    }

    /// EVEX `vpcmp{,u}` → opmask. Per 128-bit chunk: vector-compare the `elem`-lanes,
    /// extract one bit per lane with `vhigh_bits`, shift into position, OR into the k
    /// accumulator. FALSE/TRUE predicates skip the compare.
    ///
    /// `b_host`: when `Some`, the second operand is a memory vector at that (already
    /// bounds-checked) host base — chunk `c` is loaded from `[base + c*16]`; when `None`
    /// it is the register `b`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_vpcmp_to_mask(
        &mut self,
        k: u8,
        a: u8,
        b: u8,
        b_host: Option<Value>,
        elem: u8,
        width: u16,
        pred: u8,
        signed: bool,
        writemask: Option<u8>,
    ) {
        let vty = match elem {
            1 => types::I8X16,
            2 => types::I16X8,
            4 => types::I32X4,
            _ => types::I64X2,
        };
        let lanes_per_128 = 16u32 / elem as u32;
        let chunks = width as usize / 16;
        let cc = match pred & 7 {
            0 => Some(IntCC::Equal),
            4 => Some(IntCC::NotEqual),
            1 => Some(if signed {
                IntCC::SignedLessThan
            } else {
                IntCC::UnsignedLessThan
            }),
            2 => Some(if signed {
                IntCC::SignedLessThanOrEqual
            } else {
                IntCC::UnsignedLessThanOrEqual
            }),
            5 => Some(if signed {
                IntCC::SignedGreaterThanOrEqual
            } else {
                IntCC::UnsignedGreaterThanOrEqual
            }),
            6 => Some(if signed {
                IntCC::SignedGreaterThan
            } else {
                IntCC::UnsignedGreaterThan
            }),
            _ => None, // 3 = FALSE, 7 = TRUE
        };
        let all_true = pred & 7 == 7;
        let mut acc = self.iconst(0);
        for c in 0..chunks {
            let av = match c {
                0 => self.load_xmm(a),
                1 => self.load_ymm_hi(a),
                n => self.load_zmm_hi(a, n - 2),
            };
            let bv = match b_host {
                Some(host) => self.gload(types::I128, host, (c * 16) as i32),
                None => match c {
                    0 => self.load_xmm(b),
                    1 => self.load_ymm_hi(b),
                    n => self.load_zmm_hi(b, n - 2),
                },
            };
            let lane_bits = match cc {
                Some(cc) => {
                    let va = self.bitcast_v(av, vty);
                    let vb = self.bitcast_v(bv, vty);
                    let cmp = self.builder.ins().icmp(cc, va, vb);
                    self.builder.ins().vhigh_bits(types::I32, cmp)
                }
                None if all_true => self
                    .builder
                    .ins()
                    .iconst(types::I32, ((1u64 << lanes_per_128) - 1) as i64),
                None => self.builder.ins().iconst(types::I32, 0),
            };
            let wide = self.builder.ins().uextend(types::I64, lane_bits);
            let shifted = self
                .builder
                .ins()
                .ishl_imm_s(wide, (c as u32 * lanes_per_128) as i64);
            acc = self.builder.ins().bor(acc, shifted);
        }
        if let Some(wk) = writemask {
            let m = self.load_cpu(self.offsets.kmask(wk as usize));
            acc = self.builder.ins().band(acc, m);
        }
        let off = self.offsets.kmask(k as usize);
        self.store_cpu(off, acc);
    }

    /// `vpermd`: cross-lane 32-bit gather. Spill the 8-dword source to a stack
    /// slot, then load each output dword from `base + (ctrl_lane & 7) * 4`. The
    /// dynamic index rules out `stack_load` (const offset), so compute the address.
    pub(crate) fn emit_vpermd(&mut self, dst: u8, ctrl: u8, src: u8) {
        let ss = self.builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            32,
            4,
        ));
        let slo = self.load_xmm(src);
        let shi = self.load_ymm_hi(src);
        self.builder.ins().stack_store(types::I64, slo, ss, 0);
        self.builder.ins().stack_store(types::I64, shi, ss, 16);
        let base = self.builder.ins().stack_addr(types::I64, ss, 0);
        let xclo = self.load_xmm(ctrl);
        let xchi = self.load_ymm_hi(ctrl);
        let clo = self.bitcast_v(xclo, types::I32X4);
        let chi = self.bitcast_v(xchi, types::I32X4);
        let zero = self.builder.ins().iconst(types::I32, 0);
        let mut lo = self.builder.ins().splat(types::I32X4, zero);
        let mut hi = self.builder.ins().splat(types::I32X4, zero);
        let flags = MemFlagsData::trusted();
        for i in 0..8u8 {
            let cvec = if i < 4 { clo } else { chi };
            let c = self.builder.ins().extractlane(cvec, i % 4);
            let idx = self.builder.ins().band_imm_s(c, 7);
            let idx64 = self.builder.ins().uextend(types::I64, idx);
            let off = self.builder.ins().imul_imm_s(idx64, 4);
            let addr = self.builder.ins().iadd(base, off);
            let v = self.builder.ins().load(types::I32, flags, addr, 0);
            if i < 4 {
                lo = self.builder.ins().insertlane(lo, v, i);
            } else {
                hi = self.builder.ins().insertlane(hi, v, i - 4);
            }
        }
        let rlo = self.bitcast_i128(lo);
        let rhi = self.bitcast_i128(hi);
        self.store_xmm(dst, rlo);
        self.store_ymm_hi(dst, rhi);
    }

    /// Packed shift-by-immediate on one 128-bit lane (shared by 128- and 256-bit).
    pub(crate) fn emit_packed_shift_imm(
        &mut self,
        xa: Value,
        imm: u8,
        lane: u8,
        right: bool,
        arith: bool,
    ) -> Value {
        let vty = vec_ty(lane);
        let bits = lane as u32 * 8;
        let over = imm as u32 >= bits; // x86: count >= width is defined
        let va = self.bitcast_v(xa, vty);
        let zero128 = {
            let z = self.iconst(0);
            self.builder.ins().uextend(types::I128, z)
        };
        if !right {
            if over {
                zero128
            } else {
                let amt = self.builder.ins().iconst(types::I32, imm as i64);
                let v = self.builder.ins().ishl(va, amt);
                self.bitcast_i128(v)
            }
        } else if !arith {
            if over {
                zero128
            } else {
                let amt = self.builder.ins().iconst(types::I32, imm as i64);
                let v = self.builder.ins().ushr(va, amt);
                self.bitcast_i128(v)
            }
        } else {
            let n = if over { bits - 1 } else { imm as u32 };
            let amt = self.builder.ins().iconst(types::I32, n as i64);
            let v = self.builder.ins().sshr(va, amt);
            self.bitcast_i128(v)
        }
    }

    /// Zero vector-register lanes `n..4` — the `set_vec` rule that a load/move narrower
    /// than the full ZMM clears the bytes above it.
    pub(crate) fn store_lanes_zeroed_above(&mut self, dst: u8, n: usize) {
        for i in n..4 {
            let z = self.zero_i128();
            self.store_lane(dst, i, z);
        }
    }

    /// Bitwise vector logic on two I128 values (shared by the 128- and 256-bit paths).
    pub(crate) fn emit_vlogic(&mut self, a: Value, b: Value, op: VLogicOp) -> Value {
        match op {
            VLogicOp::Xor => self.builder.ins().bxor(a, b),
            VLogicOp::And => self.builder.ins().band(a, b),
            VLogicOp::Or => self.builder.ins().bor(a, b),
            VLogicOp::Andn => {
                let na = self.builder.ins().bnot(a);
                self.builder.ins().band(na, b)
            }
        }
    }

    /// `pmovzx`/`pmovsx`: bitcast the source to a `from`-byte lane vector, then widen the
    /// low half (`uwiden_low`/`swiden_low`) repeatedly until the lanes are `to` bytes,
    /// zero- or sign-extending. Result bitcast back to an i128.
    pub(crate) fn emit_pmov_extend(&mut self, src: Value, from: u8, to: u8, signed: bool) -> Value {
        let start = match from {
            1 => types::I8X16,
            2 => types::I16X8,
            _ => types::I32X4, // from == 4
        };
        let mut v = self.bitcast_v(src, start);
        let mut w = from;
        while w < to {
            v = if signed {
                self.builder.ins().swiden_low(v)
            } else {
                self.builder.ins().uwiden_low(v)
            };
            w *= 2;
        }
        self.bitcast_i128(v)
    }

    /// SSE4.1 variable blend: build a per-lane all-ones/zero mask from the `lane`-byte
    /// lanes' top bits (arithmetic shift by `bits-1`), then `bitselect` `s`/`d`.
    pub(crate) fn emit_blendv(&mut self, d: Value, s: Value, mask: Value, lane: u8) -> Value {
        let vty = vec_ty(lane);
        let (dv, sv, mv) = (
            self.bitcast_v(d, vty),
            self.bitcast_v(s, vty),
            self.bitcast_v(mask, vty),
        );
        let lanemask = self.builder.ins().sshr_imm_s(mv, (lane as i64 * 8) - 1);
        let r = self.builder.ins().bitselect(lanemask, sv, dv);
        self.bitcast_i128(r)
    }

    /// `vpopcnt{d,q}` over one 128-bit lane: replace each `lane`-byte element with its
    /// population count. Per-element scalar `popcnt` (universally supported) keeps this off
    /// any AVX512-BITALG legalization path — the op is cold.
    pub(crate) fn emit_vpopcnt(&mut self, v128: Value, lane: u8) -> Value {
        let vty = vec_ty(lane);
        let vec = self.bitcast_v(v128, vty);
        let mut out = vec;
        for i in 0..(16 / lane) {
            let e = self.builder.ins().extractlane(vec, i);
            let p = self.builder.ins().popcnt(e);
            out = self.builder.ins().insertlane(out, p, i);
        }
        self.bitcast_i128(out)
    }

    /// SSE4.1 `round`: round the float lanes of `s` with the imm8 `mode`'s Cranelift
    /// equivalent. For a scalar op only lane 0 is replaced, keeping `d`'s other lanes.
    pub(crate) fn emit_round(
        &mut self,
        d: Value,
        s: Value,
        prec: FPrec,
        mode: u8,
        scalar: bool,
    ) -> Value {
        let fty = float_vec_ty(prec);
        let sv = self.bitcast_v(s, fty);
        let sv = self.daz(sv);
        let m = if mode & 4 != 0 {
            ((self.helpers.mxcsr_mode >> 13) & 3) as u8
        } else {
            mode & 3
        };
        let rounded = match m {
            1 => self.builder.ins().floor(sv),
            2 => self.builder.ins().ceil(sv),
            3 => self.builder.ins().trunc(sv),
            _ => self.builder.ins().nearest(sv),
        };
        if scalar {
            // Keep d's lanes, overwrite lane 0 with the rounded value.
            let dv = self.bitcast_v(d, fty);
            let r0 = self.builder.ins().extractlane(rounded, 0);
            let out = self.builder.ins().insertlane(dv, r0, 0);
            self.bitcast_i128(out)
        } else {
            self.bitcast_i128(rounded)
        }
    }

    /// `vpternlog` over one 128-bit lane: for each of the 8 index combinations whose
    /// `imm` bit is set, OR in `pa & pb & pc` where each polarity is the source (index
    /// bit 1) or its complement (index bit 0). Mirrors the interpreter's `ternlog`.
    pub(crate) fn emit_ternlog(&mut self, a: Value, b: Value, c: Value, imm: u8) -> Value {
        let na = self.builder.ins().bnot(a);
        let nb = self.builder.ins().bnot(b);
        let nc = self.builder.ins().bnot(c);
        let mut acc: Option<Value> = None;
        for j in 0..8u8 {
            if imm & (1 << j) == 0 {
                continue;
            }
            let pa = if j & 4 != 0 { a } else { na };
            let pb = if j & 2 != 0 { b } else { nb };
            let pc = if j & 1 != 0 { c } else { nc };
            let ab = self.builder.ins().band(pa, pb);
            let term = self.builder.ins().band(ab, pc);
            acc = Some(match acc {
                None => term,
                Some(prev) => self.builder.ins().bor(prev, term),
            });
        }
        acc.unwrap_or_else(|| self.zero_i128())
    }

    /// Emit a packed integer op on two same-typed vectors.
    pub(crate) fn emit_packed_bin(&mut self, a: Value, b: Value, op: PackedBinOp) -> Value {
        match op {
            PackedBinOp::Add => self.builder.ins().iadd(a, b),
            PackedBinOp::Sub => self.builder.ins().isub(a, b),
            PackedBinOp::CmpEq => self.builder.ins().icmp(IntCC::Equal, a, b),
            PackedBinOp::CmpGt => self.builder.ins().icmp(IntCC::SignedGreaterThan, a, b),
            PackedBinOp::MinU => self.builder.ins().umin(a, b),
            PackedBinOp::MaxU => self.builder.ins().umax(a, b),
            PackedBinOp::MinS => self.builder.ins().smin(a, b),
            PackedBinOp::MaxS => self.builder.ins().smax(a, b),
            PackedBinOp::MulLo16 | PackedBinOp::MulLo32 | PackedBinOp::MulLo64 => {
                self.builder.ins().imul(a, b)
            }
            // vpmulhuw/vpmulhw: high 16 bits of each 16×16 product. Cranelift has no vector
            // high-multiply/narrow lowering here, so widen each 16-bit lane to 32, multiply,
            // shift the product right 16 (scalar amount), then gather the low 16 bits of each
            // I32 lane back into an I16x8 with a byte shuffle (low 2 bytes of lanes 0,2,4,6).
            PackedBinOp::MulHiU16 | PackedBinOp::MulHiS16 => {
                let signed = matches!(op, PackedBinOp::MulHiS16);
                let (alo, ahi, blo, bhi) = if signed {
                    (
                        self.builder.ins().swiden_low(a),
                        self.builder.ins().swiden_high(a),
                        self.builder.ins().swiden_low(b),
                        self.builder.ins().swiden_high(b),
                    )
                } else {
                    (
                        self.builder.ins().uwiden_low(a),
                        self.builder.ins().uwiden_high(a),
                        self.builder.ins().uwiden_low(b),
                        self.builder.ins().uwiden_high(b),
                    )
                };
                let plo = self.builder.ins().imul(alo, blo);
                let phi = self.builder.ins().imul(ahi, bhi);
                let sh = self.builder.ins().iconst(types::I32, 16);
                let (plo, phi) = if signed {
                    (
                        self.builder.ins().sshr(plo, sh),
                        self.builder.ins().sshr(phi, sh),
                    )
                } else {
                    (
                        self.builder.ins().ushr(plo, sh),
                        self.builder.ins().ushr(phi, sh),
                    )
                };
                // plo/phi are I32x4 with the result in the low 16 bits of each lane; gather
                // those (bytes 0,1 of lanes 0,2,4,6 = plo, then phi) into one I16x8.
                let plo = self.bitcast_v(plo, types::I8X16);
                let phi = self.bitcast_v(phi, types::I8X16);
                let mask = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
                self.shuffle(plo, phi, mask)
            }
            // vpmuludq: mask each 64-bit lane to its low dword, then multiply — both
            // operands < 2^32 so the 64-bit product is exact (matches the interpreter).
            PackedBinOp::MulU32 => {
                let ty = self.builder.func.dfg.value_type(a);
                let lo = self.builder.ins().iconst(ty.lane_type(), 0xffff_ffff);
                let mask = self.builder.ins().splat(ty, lo);
                let am = self.builder.ins().band(a, mask);
                let bm = self.builder.ins().band(b, mask);
                self.builder.ins().imul(am, bm)
            }
            // vpmuldq: sign-extend each 64-bit lane's low dword (shift left 32, arithmetic
            // shift right 32) so the 64-bit product matches the interpreter's signed mul.
            PackedBinOp::MulS32 => {
                // SIMD shifts take a *scalar* shift amount (not a splatted vector).
                let sh = self.builder.ins().iconst(types::I32, 32);
                let al = self.builder.ins().ishl(a, sh);
                let asx = self.builder.ins().sshr(al, sh);
                let bl = self.builder.ins().ishl(b, sh);
                let bsx = self.builder.ins().sshr(bl, sh);
                self.builder.ins().imul(asx, bsx)
            }
            // paddsb/paddsw/paddusb/paddusw/psubsb/psubsw/psubusb/psubusw:
            // the vector is already lane-typed (I8X16 / I16X8), so the native
            // saturating-arithmetic ops match the interpreter per lane.
            PackedBinOp::AddSatS => self.builder.ins().sadd_sat(a, b),
            PackedBinOp::AddSatU => self.builder.ins().uadd_sat(a, b),
            PackedBinOp::SubSatS => self.builder.ins().ssub_sat(a, b),
            PackedBinOp::SubSatU => self.builder.ins().usub_sat(a, b),
            // pavgb/pavgw: unsigned rounding average (a + b + 1) >> 1.
            PackedBinOp::AvgU => self.builder.ins().avg_round(a, b),
            // pmulhrsw: signed 16×16 product, rounded high word
            // `(((a*b) >> 14) + 1) >> 1`. Same widen/multiply/narrow shape as MulHiS16, but
            // shift right 14, add 1, shift right 1 (all arithmetic) before gathering the low
            // 16 bits of each I32 lane back into an I16x8.
            PackedBinOp::MulHiRoundedS16 => {
                let (alo, ahi, blo, bhi) = (
                    self.builder.ins().swiden_low(a),
                    self.builder.ins().swiden_high(a),
                    self.builder.ins().swiden_low(b),
                    self.builder.ins().swiden_high(b),
                );
                let plo = self.builder.ins().imul(alo, blo);
                let phi = self.builder.ins().imul(ahi, bhi);
                let sh14 = self.builder.ins().iconst(types::I32, 14);
                let sh1 = self.builder.ins().iconst(types::I32, 1);
                let one = {
                    let c = self.builder.ins().iconst(types::I32, 1);
                    self.builder.ins().splat(types::I32X4, c)
                };
                let round = |cg: &mut Self, p: Value| -> Value {
                    let s = cg.builder.ins().sshr(p, sh14);
                    let s = cg.builder.ins().iadd(s, one);
                    cg.builder.ins().sshr(s, sh1)
                };
                let plo = round(self, plo);
                let phi = round(self, phi);
                let plo = self.bitcast_v(plo, types::I8X16);
                let phi = self.bitcast_v(phi, types::I8X16);
                let mask = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
                self.shuffle(plo, phi, mask)
            }
        }
    }

    /// Emit a scalar or vector float unary op. `x` may be a scalar `F32`/`F64` (scalar form,
    /// low lane extracted by the caller) or a packed vector (`F32X4`/`F64X2`). `Rcp`/`Rsqrt`
    /// are single-precision only and compute the EXACT IEEE reciprocal `1.0/x` / `1.0/sqrt(x)`
    /// (real hardware returns a ~12-bit approximation; see `FloatUnOp` docs) — the `1.0`
    /// numerator is built to match `x`'s type (scalar `f32const`, or a splat for the vector).
    pub(crate) fn emit_funary(&mut self, x: Value, op: FloatUnOp) -> Value {
        if self.helpers.mxcsr_mode != 0 && matches!(op, FloatUnOp::Rcp | FloatUnOp::Rsqrt) {
            let (lo, hi) = self.fp_words(x);
            let zero = self.iconst(0);
            let code = self.iconst(if matches!(op, FloatUnOp::Rcp) { 5 } else { 6 });
            let format = self.iconst(0);
            let mode = self.iconst(u64::from(self.helpers.mxcsr_mode));
            let (slot, _) = self.call_with_out_slot(
                self.helpers.fp_boundary,
                &[lo, hi, zero, zero, code, format, mode],
            );
            let r = self
                .builder
                .ins()
                .stack_load(types::I64, types::I128, slot, 0);
            let ty = self.builder.func.dfg.value_type(x);
            return if ty.is_vector() {
                self.bitcast_v(r, ty)
            } else {
                let i = self.builder.ins().ireduce(types::I32, r);
                self.bitcast_scalar(types::F32, i)
            };
        }

        // SDM Vol 2B §4.3 RCPPS/RSQRTPS: estimates always treat input
        // denormals as signed zero, independently of MXCSR.DAZ.
        let x = if matches!(op, FloatUnOp::Rcp | FloatUnOp::Rsqrt) {
            self.flush_subnormal(x)
        } else if self.aarch64 && !self.helpers.afp {
            self.daz(x)
        } else {
            x
        };
        let r = match op {
            FloatUnOp::Sqrt => self.builder.ins().sqrt(x),
            FloatUnOp::Rcp => {
                let one = self.f32_one_like(x);
                self.builder.ins().fdiv(one, x)
            }
            FloatUnOp::Rsqrt => {
                let s = self.builder.ins().sqrt(x);
                let one = self.f32_one_like(x);
                self.builder.ins().fdiv(one, s)
            }
        };
        let r = self.x86_nan_result(x, None, r);
        if matches!(op, FloatUnOp::Rcp) {
            // SDM Vol 2B §4.3 RCPPS: tiny results are always flushed.
            self.flush_subnormal(r)
        } else {
            self.ftz(r)
        }
    }

    /// SDM Vol 1 §§4.8.3.5 (Table 4-8), 4.8.3.7: preserve source NaNs
    /// in operand order, otherwise deliver the negative QNaN indefinite.
    /// Only the result test runs on the ordinary arithmetic path.
    fn x86_nan_result(&mut self, a: Value, b: Option<Value>, r: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(r);
        let nan = self.builder.ins().fcmp(FloatCC::NotEqual, r, r);
        let any_nan = if ty.is_vector() && self.aarch64 {
            // Branch on the mask directly: vany_true materializes an I8 boolean
            // before the branch on this target.
            let mask = self.bitcast_v(nan, types::I64X2);
            let lo = self.builder.ins().extractlane(mask, 0);
            let hi = self.builder.ins().extractlane(mask, 1);
            self.builder.ins().bor(lo, hi)
        } else if ty.is_vector() {
            self.builder.ins().vany_true(nan)
        } else {
            nan
        };
        let slow = self.builder.create_block();
        self.builder.set_cold_block(slow);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, ty);
        self.builder
            .ins()
            .brif(any_nan, slow, &[], done, &[r.into()]);
        self.builder.switch_to_block(slow);
        let indefinite = if ty.lane_type() == types::F64 {
            self.builder
                .ins()
                .f64const(f64::from_bits(0xfff8000000000000))
        } else {
            self.builder.ins().f32const(f32::from_bits(0xffc00000))
        };
        let mut fixed = if ty.is_vector() {
            let indefinite = self.builder.ins().splat(ty, indefinite);
            let mask = self.bitcast_v(nan, ty);
            self.builder.ins().bitselect(mask, indefinite, r)
        } else {
            indefinite
        };
        if let Some(b) = b {
            fixed = self.x86_nan_from_src1(b, fixed);
        }
        fixed = self.x86_nan_from_src1(a, fixed);
        self.builder.ins().jump(done, &[fixed.into()]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    /// Build a `1.0f32` constant matching `x`'s value type: a scalar `f32const` for the scalar
    /// form, or a splat of it across the vector for the packed form (rcp/rsqrt are F32-only).
    fn f32_one_like(&mut self, x: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(x);
        let one = self.builder.ins().f32const(1.0);
        if ty.is_vector() {
            self.builder.ins().splat(ty, one)
        } else {
            one
        }
    }

    /// Emit a scalar or vector float arithmetic op. x86 min/max return the *second*
    /// operand on a NaN or equality, so they lower to an explicit compare+select
    /// (`(a<b)?a:b` / `(a>b)?a:b`) that matches the interpreter bit-for-bit, rather
    /// than an IEEE `fmin`/`fmax` (which differ on NaN).
    pub(crate) fn emit_fbin(&mut self, a: Value, b: Value, op: FloatBinOp) -> Value {
        let manual_daz =
            matches!(op, FloatBinOp::Min | FloatBinOp::Max) || (self.aarch64 && !self.helpers.afp);
        let a = if manual_daz { self.daz(a) } else { a };
        let b = if manual_daz { self.daz(b) } else { b };
        let r = match op {
            FloatBinOp::Add => self.builder.ins().fadd(a, b),
            FloatBinOp::Sub => self.builder.ins().fsub(a, b),
            FloatBinOp::Mul => self.builder.ins().fmul(a, b),
            FloatBinOp::Div => self.builder.ins().fdiv(a, b),
            FloatBinOp::Min | FloatBinOp::Max => {
                let cc = if matches!(op, FloatBinOp::Min) {
                    FloatCC::LessThan
                } else {
                    FloatCC::GreaterThan
                };
                let cmp = self.builder.ins().fcmp(cc, a, b);
                let ty = self.builder.func.dfg.value_type(a);
                if ty.is_vector() {
                    // fcmp yields an integer lane mask; reinterpret to the float
                    // vector type and bit-select lane-wise.
                    let mask = self.bitcast_v(cmp, ty);
                    self.builder.ins().bitselect(mask, a, b)
                } else {
                    self.builder.ins().select(cmp, a, b)
                }
            }
        };
        let r = if matches!(op, FloatBinOp::Min | FloatBinOp::Max) {
            r
        } else {
            self.x86_nan_result(a, Some(b), r)
        };
        let r = if matches!(op, FloatBinOp::Min | FloatBinOp::Max) {
            r
        } else {
            self.ftz(r)
        };
        if self.aarch64
            && !self.helpers.afp
            && self.helpers.mxcsr_mode & 0x8000 != 0
            && !matches!(op, FloatBinOp::Min | FloatBinOp::Max)
        {
            let code = match op {
                FloatBinOp::Add => 0,
                FloatBinOp::Sub => 1,
                FloatBinOp::Mul => 2,
                FloatBinOp::Div => 3,
                _ => unreachable!(),
            };
            self.fix_fp_boundary(a, b, r, code)
        } else {
            r
        }
    }

    /// Select the source's quiet NaN on the cold NaN-result path.
    fn x86_nan_from_src1(&mut self, src1: Value, r: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(src1);
        // Quiet bit: the significand MSB, per element width. `as_truthy()` is the lane
        // mask type for a vector but the 8-bit boolean for a scalar, so the scalar case
        // names its integer type outright.
        let is_f32 = ty.lane_type() == types::F32;
        let quiet_bit: i64 = if is_f32 {
            0x0040_0000
        } else {
            0x0008_0000_0000_0000
        };
        let int_ty = if ty.is_vector() {
            ty.as_truthy()
        } else if is_f32 {
            types::I32
        } else {
            types::I64
        };
        let bits = if ty.is_vector() {
            self.bitcast_v(src1, int_ty)
        } else {
            self.bitcast_scalar(int_ty, src1)
        };
        let q = if int_ty.is_vector() {
            let c = self.builder.ins().iconst(int_ty.lane_type(), quiet_bit);
            self.builder.ins().splat(int_ty, c)
        } else {
            self.builder.ins().iconst(int_ty, quiet_bit)
        };
        let set = self.builder.ins().bor(bits, q);
        let quieted = if ty.is_vector() {
            self.bitcast_v(set, ty)
        } else {
            self.bitcast_scalar(ty, set)
        };
        // A NaN is the only value that compares unequal to itself.
        let is_nan = self.builder.ins().fcmp(FloatCC::NotEqual, src1, src1);
        if ty.is_vector() {
            let mask = self.bitcast_v(is_nan, ty);
            self.builder.ins().bitselect(mask, quieted, r)
        } else {
            self.builder.ins().select(is_nan, quieted, r)
        }
    }

    /// Byte-permute shuffle of two I8X16 vectors by a compile-time mask (0–15
    /// select from `a`, 16–31 from `b`).
    pub(crate) fn shuffle(&mut self, a: Value, b: Value, mask: [u8; 16]) -> Value {
        let imm = self
            .builder
            .func
            .dfg
            .immediates
            .push(ConstantData::from(mask.as_slice()));
        self.builder.ins().shuffle(a, b, imm)
    }

    pub(crate) fn load_xmm(&mut self, index: u8) -> Value {
        let off = self.offsets.xmm(index as usize);
        self.builder
            .ins()
            .load(types::I128, MemFlagsData::trusted(), self.cpu, off)
    }

    pub(crate) fn store_xmm(&mut self, index: u8, v: Value) {
        let off = self.offsets.xmm(index as usize);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), v, self.cpu, off);
    }

    /// Load / store the upper 128 bits of YMM `index`.
    pub(crate) fn load_ymm_hi(&mut self, index: u8) -> Value {
        let off = self.offsets.ymm_hi(index as usize);
        self.builder
            .ins()
            .load(types::I128, MemFlagsData::trusted(), self.cpu, off)
    }

    pub(crate) fn store_ymm_hi(&mut self, index: u8, v: Value) {
        let off = self.offsets.ymm_hi(index as usize);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), v, self.cpu, off);
    }

    /// Bits 511:256 of ZMM `index`; `half` 0 = 383:256, 1 = 511:384.
    pub(crate) fn load_zmm_hi(&mut self, index: u8, half: usize) -> Value {
        let off = self.offsets.zmm_hi(index as usize, half);
        self.builder
            .ins()
            .load(types::I128, MemFlagsData::trusted(), self.cpu, off)
    }

    pub(crate) fn store_zmm_hi(&mut self, index: u8, half: usize, v: Value) {
        let off = self.offsets.zmm_hi(index as usize, half);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), v, self.cpu, off);
    }

    /// 128-bit lane `i` (0=xmm, 1=ymm_hi, 2/3=zmm_hi.0/.1) of vector `reg` — the
    /// width-generic accessor for the wide data-mov ops.
    pub(crate) fn load_lane(&mut self, reg: u8, i: usize) -> Value {
        match i {
            0 => self.load_xmm(reg),
            1 => self.load_ymm_hi(reg),
            n => self.load_zmm_hi(reg, n - 2),
        }
    }

    pub(crate) fn store_lane(&mut self, reg: u8, i: usize, v: Value) {
        match i {
            0 => self.store_xmm(reg, v),
            1 => self.store_ymm_hi(reg, v),
            n => self.store_zmm_hi(reg, n - 2, v),
        }
    }

    pub(crate) fn zero_i128(&mut self) -> Value {
        let z = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().uextend(types::I128, z)
    }

    /// The block ceremony after a fallible helper call: branch on `trapped` to a fresh
    /// exception block vs an OK block, seal both, and leave the builder positioned in
    /// the **exception** block. Returns the OK block — the caller
    /// emits the exception body (varies: `ret_no_flush` vs store-rip + `ret`), then
    /// `switch_to_block(ok)` and emits the continue path. Keeps both bodies inline (no
    /// closures) while removing the create/brif/seal/switch boilerplate from each site.
    pub(crate) fn begin_trap_fork(&mut self, trapped: Value) -> ir::Block {
        let exc = self.builder.create_block();
        let ok = self.builder.create_block();
        self.builder.ins().brif(trapped, exc, &[], ok, &[]);
        self.builder.seal_block(exc);
        self.builder.seal_block(ok);
        self.builder.switch_to_block(exc);
        ok
    }

    /// Zero the upper 128 bits of YMM `index` via two 8-byte stores.
    pub(crate) fn store_ymm_hi_zero(&mut self, index: u8) {
        let off = self.offsets.ymm_hi(index as usize);
        let z = self.builder.ins().iconst(types::I64, 0);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), z, self.cpu, off);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), z, self.cpu, off + 8);
    }

    pub(crate) fn load_mem(&mut self, off: i32) -> Value {
        self.builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.mem, off)
    }

    pub(crate) fn store_mem(&mut self, off: i32, v: Value) {
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), v, self.mem, off);
    }

    pub(crate) fn load_flag(&mut self, off: i32) -> Value {
        if let Some(vars) = self.flag_values {
            if let Some(i) = self.flag_offsets().iter().position(|&offset| offset == off) {
                return self.builder.use_var(vars[i]);
            }
        }
        self.load_flag_byte(off)
    }

    fn load_flag_byte(&mut self, off: i32) -> Value {
        self.builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), self.cpu, off)
    }

    /// The Machine helpers that write none of the six status-flag bytes:
    /// the checked load, store and store notice, port I/O, the PUSHF image
    /// and the segment load (`jit_abi::machine`). Any other helper, POPF's among them, may
    /// write them and ends `flag_values`.
    fn helper_keeps_flags(&self, addr: u64) -> bool {
        let h = &self.helpers;
        [
            h.machine_load.1,
            h.machine_store.1,
            h.machine_note.1,
            h.machine_port.1,
            h.machine_pushf.1,
            h.machine_segment.1,
            h.machine_stack_segment.1,
        ]
        .contains(&addr)
    }

    /// Start `flag_values` at a Machine function's entry with plain loads of
    /// the six bytes, recorded so that the unused ones can be removed when the
    /// function is complete.
    fn seed_flag_values(&mut self) {
        let vars = [(); 6].map(|()| self.builder.declare_var(types::I8));
        for (var, off) in vars.into_iter().zip(self.flag_offsets()) {
            let byte = self.load_flag_byte(off);
            let load = self.builder.func.dfg.value_def(byte).unwrap_inst();
            self.flag_seeds.push(load);
            self.builder.def_var(var, byte);
        }
        self.flag_values = Some(vars);
    }

    pub(crate) fn load_flag_u64(&mut self, off: i32) -> Value {
        let b = self.load_flag(off);
        self.builder.ins().uextend(types::I64, b)
    }

    pub(crate) fn store_flag(&mut self, off: i32, v: Value) {
        if let Some(i) = self.flag_offsets().iter().position(|&offset| offset == off) {
            if !self.recovering_flags {
                if let Some(flags) = &mut self.instruction_flags {
                    self.builder.def_var(flags.vars[i], v);
                    flags.written |= 1 << i;
                    flags.stored |= 1 << i;
                    flags.pending[i] = None;
                    return;
                }
                self.gpr_sync
                    .write(self.builder.current_block().unwrap(), 16 + i);
            }
            self.pending_flags[i] = None;
            let inst = self
                .builder
                .ins()
                .store(MemFlagsData::trusted(), v, self.cpu, off);
            if let Some(vars) = self.flag_values {
                let byte = if self.builder.func.dfg.value_type(v) == types::I8 {
                    v
                } else {
                    self.load_flag_byte(off)
                };
                self.builder.def_var(vars[i], byte);
            }
            self.gpr_sync
                .store(self.builder.current_block().unwrap(), 16 + i, inst);
            return;
        }
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), v, self.cpu, off);
    }

    /// Return to the dispatcher, flushing region GPRs first so `CpuState` is current
    /// (a no-op in single-block mode). Every exit and trap flows through here (incl.
    /// `chain_or_link`), so this one flush covers them all.
    pub(crate) fn ret(&mut self, code: u64) {
        self.exit(code, true);
    }

    /// Helpers have already written authoritative state on their trap path.
    pub(crate) fn ret_no_flush(&mut self, code: u64) {
        self.exit(code, false);
    }

    fn exit(&mut self, code: u64, flush: bool) {
        let code = if code == RET_EXCEPTION {
            let reporting = self.iconst(self.cur_addr);
            self.store_mem(MEMCTX_NEXT_ENTRY, reporting);
            let cause = self.iconst(x86jit_core::fault::cause_to_wire(self.exception_cause));
            self.store_mem(MEMCTX_FAULT_ACCESS, cause);
            RET_EXCEPTION_DETAIL
        } else if code == RET_UNMAPPED {
            let reporting = self.iconst(self.cur_addr);
            self.store_mem(MEMCTX_NEXT_ENTRY, reporting);
            // Helper records retain the request width; zero means no inline base.
            let no_base = self.iconst(0);
            self.store_mem(MEMCTX_LINK_SLOT, no_base);
            RET_UNMAPPED_DETAIL
        } else {
            code
        };

        if self.pending_flags.iter().all(Option::is_none) {
            if flush {
                self.flush_gprs();
            }
            let v = self.iconst(code);
            self.builder.ins().return_(&[v]);
            return;
        }
        let index = if let Some(index) = self
            .exit_tails
            .iter()
            .position(|tail| tail.pending == self.pending_flags)
        {
            index
        } else {
            let block = self.builder.create_block();
            self.builder.set_cold_block(block);
            self.builder.append_block_param(block, types::I64);
            self.exit_tails.push(ExitTail {
                block,
                pending: self.pending_flags,
                flush_entry: None,
            });
            self.exit_tails.len() - 1
        };
        let block = if flush && self.gpr_vars.is_some() {
            if let Some(entry) = self.exit_tails[index].flush_entry {
                entry
            } else {
                let entry = self.builder.create_block();
                self.builder.set_cold_block(entry);
                self.builder.append_block_param(entry, types::I64);
                self.exit_tails[index].flush_entry = Some(entry);
                entry
            }
        } else {
            self.exit_tails[index].block
        };
        let v = self.iconst(code);
        self.builder.ins().jump(block, &[v.into()]);
    }

    fn emit_exit_tails(&mut self) {
        for tail in std::mem::take(&mut self.exit_tails) {
            if let Some(entry) = tail.flush_entry {
                self.builder.switch_to_block(entry);
                self.flush_gprs();
                let code = self.builder.block_params(entry)[0];
                self.builder.ins().jump(tail.block, &[code.into()]);
            }
            self.builder.switch_to_block(tail.block);
            self.pending_flags = tail.pending;
            self.recover_flags();
            let code = self.builder.block_params(tail.block)[0];
            self.builder.ins().return_(&[code]);
        }
    }

    // Only called in an existing helper-failure block. Dynamic helper statuses
    // keep Interrupted/MMIO intact and tag initialized aliases for memory/exception.
    pub(crate) fn return_helper_status(&mut self, code: Value) {
        let reporting = self.iconst(self.cur_addr);
        self.store_mem(MEMCTX_NEXT_ENTRY, reporting);
        let zero = self.iconst(0);
        self.store_mem(MEMCTX_LINK_SLOT, zero);
        let exception = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, code, RET_EXCEPTION as i64);
        let previous = self.load_mem(MEMCTX_FAULT_ACCESS);
        let cause = self.iconst(x86jit_core::fault::cause_to_wire(self.exception_cause));
        let access = self.builder.ins().select(exception, cause, previous);
        self.store_mem(MEMCTX_FAULT_ACCESS, access);
        let unmapped = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, code, RET_UNMAPPED as i64);
        let mapped_tag = self.iconst(RET_UNMAPPED_DETAIL);
        let exception_tag = self.iconst(RET_EXCEPTION_DETAIL);
        let tagged = self.builder.ins().select(unmapped, mapped_tag, code);
        let tagged = self.builder.ins().select(exception, exception_tag, tagged);
        self.builder.ins().return_(&[tagged]);
    }

    /// Tail shared by the fault-capable helpers (x87 / fxstate / rep-string): `inst`'s
    /// first result is a status code; if it is `RET_UNMAPPED` the helper already wrote
    /// the authoritative `CpuState` (RIP + fault fields), so fork to the trap path and
    /// return WITHOUT re-flushing. Continues in the ok block otherwise.
    pub(crate) fn trap_if_unmapped(&mut self, inst: ir::Inst) {
        let code = self.builder.inst_results(inst)[0];
        let trapped = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, code, RET_UNMAPPED as i64);
        let ok = self.begin_trap_fork(trapped);
        self.tag_stack_fault();
        self.ret_no_flush(RET_UNMAPPED);
        self.builder.switch_to_block(ok);
    }

    /// As [`Self::trap_if_unmapped`], but also forwards exception statuses — a helper that
    /// raises a guest CPU exception rather than a memory fault (the x87 helper reports a
    /// pending unmasked FP exception as `#MF`).
    ///
    /// A helper's return code is only acted on if the generated code TESTS for it: a code
    /// nothing looks at lets the block run on to `hlt` with the trap silently gone.
    pub(crate) fn trap_if_unmapped_or_exception(&mut self, inst: ir::Inst) {
        let code = self.builder.inst_results(inst)[0];
        let unmapped = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, code, RET_UNMAPPED as i64);
        let ok = self.begin_trap_fork(unmapped);
        self.tag_stack_fault();
        self.ret_no_flush(RET_UNMAPPED);
        self.builder.switch_to_block(ok);

        let exc = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, code, RET_EXCEPTION as i64);
        let ok = self.begin_trap_fork(exc);
        // The helper already stored RIP and `MemCtx.exception_vector`.
        self.ret_no_flush(RET_EXCEPTION);
        self.builder.switch_to_block(ok);

        let detailed =
            self.builder
                .ins()
                .icmp_imm_s(IntCC::Equal, code, RET_EXCEPTION_DETAIL as i64);
        let ok = self.begin_trap_fork(detailed);
        // The helper supplied the dynamic cause and reporting RIP; preserve both.
        self.ret_no_flush(RET_EXCEPTION_DETAIL);
        self.builder.switch_to_block(ok);
    }

    /// Charge `n` guest instructions to `MemCtx.icount`: the embedder's count of guest
    /// work actually executed in compiled code.
    ///
    /// One load/add/store per guest BLOCK, using the count the lifter already
    /// recorded in `IrBlock::icount` — never per instruction, which is the accounting
    /// this codegen deliberately avoids. `n == 0` emits nothing.
    pub(crate) fn charge_icount(&mut self, n: u32) {
        if !self.icount || n == 0 {
            return;
        }
        // Read-modify-write THROUGH the pointer the dispatcher planted: the counter
        // lives on the vcpu, so `MemCtx` stays a local in `run_inner` (passing it by
        // `&mut` instead cost +5.4% on the dispatch-micro bench).
        let ptr = self.load_mem(MEMCTX_ICOUNT_PTR);
        let cur = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), ptr, 0);
        let next = self.builder.ins().iadd_imm_s(cur, n as i64);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), next, ptr, 0);
    }

    /// Terminate a direct edge: load the link slot; if filled, hand the next entry back
    /// for a chained transfer, else ask the dispatcher to fill it. RIP is already stored
    /// by the caller.
    pub(crate) fn chain_or_link(&mut self, slot_addr: u64) {
        let slot = self.iconst(slot_addr);
        let entry = self.load_slot(slot);
        let chain = self.builder.create_block();
        let link = self.builder.create_block();
        self.builder.ins().brif(entry, chain, &[], link, &[]);
        self.builder.seal_block(chain);
        self.builder.seal_block(link);

        self.builder.switch_to_block(chain);
        self.store_mem(MEMCTX_NEXT_ENTRY, entry);
        self.ret(RET_CHAIN);

        self.builder.switch_to_block(link);
        self.store_mem(MEMCTX_LINK_SLOT, slot);
        self.ret(RET_LINK);
    }

    /// Terminate an indirect edge (indirect `jmp`/`call`) with an IBTC probe (R4).
    /// `target` is the computed guest target (already stored to RIP by the caller).
    /// The per-site slot holds either 0 (empty) or a pointer to an immutable
    /// `{cached_target, entry}` descriptor. On a target match, chain straight to the
    /// cached entry (`RET_CHAIN`); otherwise return `RET_IBTC_MISS` with the slot
    /// address so the dispatcher resolves RIP and (re)fills the slot.
    pub(crate) fn ibtc_or_miss(&mut self, slot_addr: u64, target: Value) {
        let slot = self.iconst(slot_addr);
        let desc = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), slot, 0);
        let hit = self.builder.create_block();
        let miss = self.builder.create_block();
        // Empty slot (desc == 0) -> miss; else check the cached target.
        self.builder.ins().brif(desc, hit, &[], miss, &[]);
        self.builder.seal_block(hit);

        self.builder.switch_to_block(hit);
        let cached = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), desc, 0);
        let entry = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), desc, 8);
        let same = self.builder.ins().icmp(IntCC::Equal, cached, target);
        let chain = self.builder.create_block();
        // Target mismatch falls into the same `miss` block (second predecessor).
        self.builder.ins().brif(same, chain, &[], miss, &[]);
        self.builder.seal_block(chain);
        self.builder.seal_block(miss);

        self.builder.switch_to_block(chain);
        self.store_mem(MEMCTX_NEXT_ENTRY, entry);
        self.ret(RET_CHAIN);

        self.builder.switch_to_block(miss);
        self.store_mem(MEMCTX_LINK_SLOT, slot);
        self.ret(RET_IBTC_MISS);
    }

    /// A link slot's value. A Machine slot holds a target descriptor that the
    /// dispatcher reads after the return (decision-31 §2.1), so its load is an
    /// acquire, pairing with the publisher's Release store.
    fn load_slot(&mut self, slot: Value) -> Value {
        if self.machine.is_some() {
            self.builder
                .ins()
                .atomic_load(types::I64, MemFlagsData::trusted(), slot)
        } else {
            self.builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot, 0)
        }
    }

    /// Load this vcpu's shadow return stack pointer from `MemCtx` (R5). A
    /// Machine block's ring is inside its compiled TLB view (decision-31 §2.1).
    pub(crate) fn ret_stack_ptr(&mut self) -> Value {
        let rs = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.mem,
            MEMCTX_RET_STACK,
        );
        if self.machine.is_some() {
            self.builder
                .ins()
                .iadd_imm_s(rs, x86jit_core::jit_abi::machine::RING_OFFSET)
        } else {
            rs
        }
    }

    /// Byte address of ring frame `sp & (LEN-1)` given the ring base and a `sp`.
    pub(crate) fn ret_frame_addr(&mut self, rs: Value, sp: Value) -> Value {
        let idx = self
            .builder
            .ins()
            .band_imm_s(sp, (RET_STACK_LEN - 1) as i64);
        let stride = self.builder.ins().imul_imm_s(idx, RETSTACK_STRIDE as i64);
        let off = self
            .builder
            .ins()
            .iadd_imm_s(stride, RETSTACK_ENTRIES as i64);
        self.builder.ins().iadd(rs, off)
    }

    /// Push a predicted return frame `(return_addr, cont_slot_addr)` onto the shadow
    /// ring (R5). Wrap-and-overwrite on overflow — a lost frame only costs a later
    /// misprediction, never a wrong transfer.
    pub(crate) fn emit_ret_push(&mut self, return_addr: u64, cont_slot_addr: u64) {
        let rs = self.ret_stack_ptr();
        let sp = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), rs, RETSTACK_SP);
        let addr = self.ret_frame_addr(rs, sp);
        let ra = self.iconst(return_addr);
        let cs = self.iconst(cont_slot_addr);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), ra, addr, 0);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), cs, addr, RETSTACK_STRIDE / 2);
        let sp1 = self.builder.ins().iadd_imm_s(sp, 1);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), sp1, rs, RETSTACK_SP);
    }

    /// Terminate a `ret` with return-address prediction (R5). `actual` is the real
    /// guest return target (already popped off the guest stack and stored to RIP).
    /// Pop the shadow ring; if the frame's predicted address equals `actual`, chain
    /// to the caller's continuation via its slot (filled → `RET_CHAIN`, empty →
    /// `RET_LINK`); on underflow or a mismatch, request `RET_RETURN_MISS`.
    /// Correctness never depends on the ring — only the addr compare gates a hit.
    pub(crate) fn emit_ret_predict(&mut self, actual: Value) {
        let rs = self.ret_stack_ptr();
        let sp = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), rs, RETSTACK_SP);
        let empty = self.builder.ins().icmp_imm_s(IntCC::Equal, sp, 0);
        let has = self.builder.create_block();
        let underflow = self.builder.create_block();
        self.builder.ins().brif(empty, underflow, &[], has, &[]);
        self.builder.seal_block(has);
        self.builder.seal_block(underflow);

        // Non-empty: pop and compare.
        self.builder.switch_to_block(has);
        let spdec = self.builder.ins().iadd_imm_s(sp, -1);
        self.builder
            .ins()
            .store(MemFlagsData::trusted(), spdec, rs, RETSTACK_SP);
        let addr = self.ret_frame_addr(rs, spdec);
        let pred = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), addr, 0);
        let cont_slot = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            addr,
            RETSTACK_STRIDE / 2,
        );
        let same = self.builder.ins().icmp(IntCC::Equal, pred, actual);
        let hit = self.builder.create_block();
        let miss = self.builder.create_block();
        self.builder.ins().brif(same, hit, &[], miss, &[]);
        self.builder.seal_block(hit);
        self.builder.seal_block(miss);

        // Prediction matched: chain through the continuation slot (fill it if cold).
        self.builder.switch_to_block(hit);
        let slotval = self.load_slot(cont_slot);
        let chain = self.builder.create_block();
        let link = self.builder.create_block();
        self.builder.ins().brif(slotval, chain, &[], link, &[]);
        self.builder.seal_block(chain);
        self.builder.seal_block(link);
        self.builder.switch_to_block(chain);
        self.store_mem(MEMCTX_NEXT_ENTRY, slotval);
        self.ret(RET_CHAIN);
        self.builder.switch_to_block(link);
        self.store_mem(MEMCTX_LINK_SLOT, cont_slot);
        self.ret(RET_LINK);

        // Mispredict or underflow: the plain dispatch path.
        self.builder.switch_to_block(miss);
        self.ret(RET_RETURN_MISS);
        self.builder.switch_to_block(underflow);
        self.ret(RET_RETURN_MISS);
    }

    /// Gate before a region sub-block (§12 M5-T3): spent fuel or a dispatch notice
    /// saves RIP = `block_addr` and returns to the dispatcher. Otherwise charge one
    /// block and fall through, so `quantum - fuel` counts guest blocks entered.
    pub(crate) fn emit_fuel_gate(&mut self, block_addr: u64) {
        let fv = self.fuel_var.expect("fuel Variable in region mode");
        let fuel = self.builder.use_var(fv);
        let spent = self.builder.ins().icmp_imm_s(IntCC::Equal, fuel, 0);
        let exit = self.builder.create_block();
        let poll = self.builder.create_block();
        let cont = self.builder.create_block();
        self.builder.ins().brif(spent, exit, &[], poll, &[]);
        self.builder.switch_to_block(poll);
        let ptr = self.dispatch_word.expect("dispatch pointer in region mode");
        // Honour SMC as well as exit requests: cross-modifying code must leave
        // a region within one sub-block, even when its internal edges loop.
        // Cranelift atomic_load is sequentially consistent (at least acquire on
        // AArch64). Stronger than the relaxed Rust notification polls; crucially
        // this is atomic and cannot be hoisted out of a region's host loop.
        let word = self
            .builder
            .ins()
            .atomic_load(types::I64, MemFlagsData::trusted(), ptr);
        self.builder.ins().brif(word, exit, &[], cont, &[]);
        // Blocks are sealed en masse by `translate_region` after the whole CFG is
        // built (a DAG/loop may add predecessors as later blocks are emitted).

        self.builder.switch_to_block(exit);
        let rip = self.iconst(block_addr);
        self.store_cpu(self.offsets.rip, rip);
        self.ret(RET_CONTINUE); // flushes the fuel Variable back to MemCtx

        self.builder.switch_to_block(cont);
        let dec = self.builder.ins().iadd_imm_s(fuel, -1);
        self.builder.def_var(fv, dec); // stays in a register across the loop
    }

    /// Translate one region sub-block's body and its (region-aware) terminator.
    /// `clif` maps guest addresses to their Cranelift block. A branch/jump to any
    /// in-region block becomes an internal edge — including a **back-edge**, which
    /// makes a guest loop a real host loop (M5-T3d); the fuel gate at each block
    /// entry keeps it preemptible (§9.2). Edges leaving the region take the normal
    /// chain/link exit.
    pub(crate) fn emit_region_block(&mut self, block: &IrBlock, clif: &HashMap<u64, Block>) {
        let internal_term = matches!(
            block.ops.last(),
            Some(IrOp::Branch { .. })
                | Some(IrOp::Jump {
                    target: Val::Imm(_)
                })
        );
        // Body = every op but a branch/jump we handle ourselves; a non-static
        // terminator (call/ret/syscall/hlt/indirect) is translated normally and
        // ends the block via its own exit.
        let body = if internal_term {
            &block.ops[..block.ops.len() - 1]
        } else {
            &block.ops[..]
        };
        let mut narrowed = body.to_vec();
        let masks = x86jit_core::lift::elide_dead_flags_with_options(
            &mut narrowed,
            self.helpers.flag_elision,
        );
        for (index, (original, op)) in masks.iter().copied().zip(&narrowed).enumerate() {
            self.smc_position(&narrowed, &masks, index);
            self.prepare_instruction_flags(&narrowed[index..], index == 0);
            if self.op_with_flags(original, op) {
                return; // a normal terminator handled the exit
            }
            self.finish_instruction_access(op);
            self.smc_helper_exit();
        }
        match block.ops.last() {
            Some(IrOp::Branch {
                cond,
                taken,
                fallthrough,
            }) => {
                let c = self.eval_cond(*cond);
                let (tk, tk_exit) = self.region_edge(*taken, clif);
                let (fl, fl_exit) = self.region_edge(*fallthrough, clif);
                self.builder.ins().brif(c, tk, &[], fl, &[]);
                if let Some(a) = tk_exit {
                    self.fill_region_exit(tk, a);
                }
                if let Some(a) = fl_exit {
                    self.fill_region_exit(fl, a);
                }
            }
            Some(IrOp::Jump {
                target: Val::Imm(target),
            }) => {
                let (dst, exit) = self.region_edge(*target, clif);
                self.builder.ins().jump(dst, &[]);
                if let Some(a) = exit {
                    self.fill_region_exit(dst, a);
                }
            }
            // No internal-capable terminator ran and the body didn't exit: flow past.
            _ => {
                let end = self.iconst(self.guest_end);
                self.store_cpu(self.offsets.rip, end);
                self.ret(RET_CONTINUE);
            }
        }
    }

    /// Resolve a static edge target to a Cranelift block: the in-region block for an
    /// internal edge (any forward/merge/back edge; returns `None` — no fill needed),
    /// or a fresh exit stub for an out-of-region target (returns `Some(target)`).
    pub(crate) fn region_edge(
        &mut self,
        target: u64,
        clif: &HashMap<u64, Block>,
    ) -> (Block, Option<u64>) {
        match clif.get(&target) {
            Some(&b) => (b, None),                               // internal edge
            None => (self.builder.create_block(), Some(target)), // exit stub, filled by the caller
        }
    }

    /// Fill an exit stub: store RIP and chain/link out to `target_addr`.
    pub(crate) fn fill_region_exit(&mut self, stub: Block, target_addr: u64) {
        self.builder.switch_to_block(stub);
        let rip = self.iconst(target_addr);
        self.store_cpu(self.offsets.rip, rip);
        let slot = (self.alloc_slot)();
        self.chain_or_link(slot);
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ShiftKind {
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}

/// Stable integer encoding of [`HFloatOp`] passed to the `hfloat` JIT helper.
fn hfloat_op_code(op: HFloatOp) -> u64 {
    match op {
        HFloatOp::HAdd => 0,
        HFloatOp::HSub => 1,
        HFloatOp::AddSub => 2,
    }
}

/// Stable integer encoding of [`HIntOp`] passed to the `hint` JIT helper.
/// Must match `hint_op_from_code` in the interpreter.
fn hint_op_code(op: HIntOp) -> u64 {
    match op {
        HIntOp::AddW => 0,
        HIntOp::AddD => 1,
        HIntOp::AddSw => 2,
        HIntOp::SubW => 3,
        HIntOp::SubD => 4,
        HIntOp::SubSw => 5,
        HIntOp::Sad => 6, // psadbw / vpsadbw
    }
}

/// Byte-permute mask for punpckl* at `lane`-byte element granularity: interleave
/// the low 8 bytes of `a` (0–15) and `b` (16–31).
fn unpack_low_mask(lane: u8, high: bool) -> [u8; 16] {
    let mut mask = [0u8; 16];
    let n = 8 / lane; // elements per half
    let base = if high { n * lane } else { 0 }; // byte offset of the source half
    let mut out = 0usize;
    for k in 0..n {
        for j in 0..lane {
            mask[out] = base + k * lane + j; // a element k, byte j
            out += 1;
        }
        for j in 0..lane {
            mask[out] = 16 + base + k * lane + j; // b element k
            out += 1;
        }
    }
    mask
}

/// 128-bit vector type for a packed op with `lane`-byte elements.
fn vec_ty(lane: u8) -> Type {
    match lane {
        1 => types::I8X16,
        2 => types::I16X8,
        4 => types::I32X4,
        _ => types::I64X2,
    }
}

/// (scalar element type, 128-bit vector type) for a `vpbroadcast` element size.
fn broadcast_types(elem: u8) -> (Type, Type) {
    match elem {
        1 => (types::I8, types::I8X16),
        2 => (types::I16, types::I16X8),
        4 => (types::I32, types::I32X4),
        _ => (types::I64, types::I64X2),
    }
}

/// 128-bit float vector type (`F32X4`/`F64X2`) for a given precision.
fn float_vec_ty(prec: FPrec) -> Type {
    match prec {
        FPrec::F32 => types::F32X4,
        FPrec::F64 => types::F64X2,
    }
}

/// Scalar float type for a given precision.
fn scalar_fty(prec: FPrec) -> Type {
    match prec {
        FPrec::F32 => types::F32,
        FPrec::F64 => types::F64,
    }
}

/// Integer vector type matching a float precision's lanes (for lane-preserving
/// integer inserts of float bits).
fn lane_int_vec_ty(prec: FPrec) -> Type {
    match prec {
        FPrec::F32 => types::I32X4,
        FPrec::F64 => types::I64X2,
    }
}

/// Map an IR `RmwOp` to Cranelift's atomic RMW opcode.
fn rmw_op(op: RmwOp) -> ir::AtomicRmwOp {
    match op {
        RmwOp::Add => ir::AtomicRmwOp::Add,
        RmwOp::Sub => ir::AtomicRmwOp::Sub,
        RmwOp::And => ir::AtomicRmwOp::And,
        RmwOp::Or => ir::AtomicRmwOp::Or,
        RmwOp::Xor => ir::AtomicRmwOp::Xor,
        RmwOp::Xchg => ir::AtomicRmwOp::Xchg,
        // Rsub has no native atomic; the AtomicRmw arm emits a CAS loop for it.
        RmwOp::Rsub => unreachable!("Rsub is lowered as a CAS loop, not a native rmw"),
    }
}

/// Scalar integer type holding one lane's float bits.
fn lane_int_ty(prec: FPrec) -> Type {
    match prec {
        FPrec::F32 => types::I32,
        FPrec::F64 => types::I64,
    }
}

/// Encodings shared with the string helper's decode arrays.
fn str_op_code(op: StrOp) -> u64 {
    match op {
        StrOp::Ins | StrOp::Outs => unreachable!("port strings use PortString"),
        StrOp::Movs => 0,
        StrOp::Stos => 1,
        StrOp::Scas => 2,
        StrOp::Cmps => 3,
        StrOp::Lods => 4,
    }
}

fn rep_code(rep: RepKind) -> u64 {
    match rep {
        RepKind::None => 0,
        RepKind::Rep => 1,
        RepKind::Repe => 2,
        RepKind::Repne => 3,
    }
}

fn int_ty(size: u8) -> Type {
    match size {
        1 => types::I8,
        2 => types::I16,
        4 => types::I32,
        8 => types::I64,
        _ => unreachable!("access size 1/2/4/8"),
    }
}

// Cranelift 0.115's cprop rules evaluate floating-point constants in the
// compiler's default environment. Bit reinterpretations are opaque to that pass
// and lower to register copies; wrapping just these operands leaves integer
// optimization and the default translation unchanged. The constant-conversion
// witness must also pass when upgrading Cranelift.
pub(crate) fn preserve_float_environment(func: &mut ir::Function) {
    use cranelift::codegen::cursor::{Cursor, FuncCursor};
    use cranelift::codegen::ir::Opcode;
    let mut cursor = FuncCursor::new(func);
    while let Some(_block) = cursor.next_block() {
        while let Some(inst) = cursor.next_inst() {
            if !matches!(
                cursor.func.dfg.insts[inst].opcode(),
                Opcode::Fadd
                    | Opcode::Fsub
                    | Opcode::Fmul
                    | Opcode::Fdiv
                    | Opcode::Sqrt
                    | Opcode::FcvtFromSint
                    | Opcode::FcvtFromUint
            ) {
                continue;
            }
            let value = cursor.func.dfg.inst_args(inst)[0];
            let ty = cursor.func.dfg.value_type(value);
            let via = match ty {
                types::F32 => types::I32,
                types::F64 => types::I64,
                types::I32 => types::F32,
                types::I64 => types::F64,
                types::F32X4 => types::I32X4,
                types::F64X2 => types::I64X2,
                types::I32X4 => types::F32X4,
                types::I64X2 => types::F64X2,
                _ => continue,
            };
            cursor.use_srcloc(inst);
            let bits = cursor.ins().bitcast(via, MemFlagsData::new(), value);
            let opaque = cursor.ins().bitcast(ty, MemFlagsData::new(), bits);
            cursor.func.dfg.inst_args_mut(inst)[0] = opaque;
        }
    }
}

// Native aarch64 tier regressions. The fence witnesses in `fence_tests` also
// compile for both ISAs on every host using the dev-only cross-ISA features.
#[cfg(all(test, target_arch = "aarch64"))]
mod barrier_tests {
    //! Deterministic proof that the `MemConsistency` tiers actually emit the
    //! x86-TSO barriers on an ARM host (§8.2.3): compile a guest store+load under
    //! each tier and inspect the emitted machine code — no probabilistic race
    //! needed. `fence()` lowers to `DMB ISH` (`0xD5033BBF`) on aarch64; count them.
    use super::{translate_block, Helpers};
    use crate::OptLevel;
    use cranelift::codegen::ir::{self, Signature};
    use cranelift::codegen::{isa, settings, Context};
    use cranelift::prelude::*;
    use x86jit_core::jit_abi::cpu_offsets;
    use x86jit_core::{IrBlock, IrOp, MemConsistency, MemOrder, Val};

    /// `DMB ISH`, little-endian — what Cranelift `fence()` emits on aarch64.
    const DMB_ISH: [u8; 4] = [0xBF, 0x3B, 0x03, 0xD5];

    /// Compile two stores and one load; count DMBs outside cold watch probes.
    fn dmb_count(tier: MemConsistency) -> usize {
        let mut fb = settings::builder();
        fb.set("is_pic", "false").unwrap();
        // Match the production `opt_level` rather than inheriting
        // Cranelift's `none`: this test exists to pin what real codegen emits, so
        // compiling it unoptimized would stop it from covering the shipped path —
        // and a mid-end pass that dropped a barrier is exactly what it must catch.
        fb.set("opt_level", OptLevel::default().flag()).unwrap();
        let isa = isa::lookup("aarch64-unknown-linux-gnu".parse().unwrap())
            .unwrap()
            .finish(settings::Flags::new(fb))
            .unwrap();

        let mut ctx = Context::new();
        ctx.func.signature.params.push(AbiParam::new(types::I64)); // cpu
        ctx.func.signature.params.push(AbiParam::new(types::I64)); // mem
        ctx.func.signature.returns.push(AbiParam::new(types::I64));

        // Distinct addresses so the load isn't store-forwarded away, and the
        // loaded value is stored back so it isn't dead-code-eliminated — either
        // would drop a fence and make the count wrong. Two stores + one load.
        let ir = IrBlock {
            legacy_context: None,
            mode: x86jit_core::CpuMode::Long64,
            ops: vec![
                IrOp::Store {
                    fault: Default::default(),
                    addr: Val::Imm(0x2000),
                    src: Val::Imm(42),
                    size: 8,
                    order: MemOrder::None,
                },
                IrOp::Load {
                    fault: Default::default(),
                    dst: 0,
                    addr: Val::Imm(0x3000),
                    size: 8,
                },
                IrOp::Store {
                    fault: Default::default(),
                    addr: Val::Imm(0x4000),
                    src: Val::Temp(0),
                    size: 8,
                    order: MemOrder::None,
                },
            ],
            temp_count: 1,
            guest_start: 0,
            guest_len: 1,
            icount: 1,
            link_exit: false,
        };
        let offsets = cpu_offsets();

        let mut fbctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fbctx);

        // `note_store` emits a real call to `note_watch` for EVERY store, so unlike the
        // never-called dummies below its signature must match the actual helper:
        // note_watch(mem_self, addr, len, time_enabled) -> ().
        let note_watch = {
            let mut sig = Signature::new(isa.default_call_conv());
            for _ in 0..4 {
                sig.params.push(AbiParam::new(types::I64));
            }
            (
                builder.import_signature(sig),
                0u64,
                &DUMMY_HELPER_COUNTER as *const u64 as u64,
            )
        };

        // Dummy helper signatures — unused by a plain load/store block, but the
        // signature of `translate_block` requires them. Address 0: never called.
        // The call-counter address points at a real static rather than 0:
        // `call_helper` emits the increment beside every call site it lowers, and this
        // block is compiled (never executed), so a null there would be a store to
        // address 0 sitting in the emitted code.
        static DUMMY_HELPER_COUNTER: u64 = 0;
        let mut mk = || {
            let mut sig = Signature::new(isa.default_call_conv());
            for _ in 0..6 {
                sig.params.push(AbiParam::new(types::I64));
            }
            sig.returns.push(AbiParam::new(types::I64));
            (
                builder.import_signature(sig),
                0u64,
                &DUMMY_HELPER_COUNTER as *const u64 as u64,
            )
        };
        // `all_dummy` exists precisely so this list is written once, host-agnostic. Do
        // NOT inline the field list here: this module is `cfg(target_arch = "aarch64")`,
        // so an x86 build never compiles it and a new `Helpers` field would break
        // aarch64 CI alone.
        let helpers = Helpers::all_dummy(&mut mk, note_watch);

        let mut slot = 0u64;
        let mut alloc = || {
            slot += 1;
            slot
        };
        translate_block(
            &mut builder,
            &ir,
            &offsets,
            &mut alloc,
            helpers,
            tier,
            None,
            0,
            false, // no icount accounting: this test counts barriers, not instructions
        );
        builder.finalize(isa.frontend_config());

        // Carry block temperature through lowering, so the watch-publication
        // barriers do not count as guest-memory tier barriers on the hot path.
        let cold = ir::SourceLoc::new(1);
        for block in ctx.func.layout.blocks().collect::<Vec<_>>() {
            let loc = if ctx.func.layout.is_cold(block) {
                cold
            } else {
                ir::SourceLoc::new(0)
            };
            for inst in ctx.func.layout.block_insts(block).collect::<Vec<_>>() {
                ctx.func.set_srcloc(inst, loc);
            }
        }
        let code = ctx.compile(&*isa, &mut Default::default()).unwrap();
        let mut hot_count = 0;
        let mut cold_count = 0;
        for (index, bytes) in code.code_buffer().as_chunks::<4>().0.iter().enumerate() {
            if *bytes == DMB_ISH {
                let offset = (index * 4) as u32;
                let loc = code
                    .buffer
                    .get_srclocs_sorted()
                    .iter()
                    .find(|loc| loc.start <= offset && offset < loc.end)
                    .expect("DMB must retain its block's source location");
                if loc.loc == cold {
                    cold_count += 1;
                } else {
                    hot_count += 1;
                }
            }
        }
        assert_eq!(
            cold_count, 2,
            "one publication barrier per cold store probe"
        );
        hot_count
    }

    #[test]
    fn region_dispatch_poll_loads_pointer_once() {
        use cranelift::codegen::ir::{InstructionData, Opcode};
        use x86jit_core::jit_abi::MEMCTX_DISPATCH_WORD_PTR;
        use x86jit_core::IrRegion;

        let mut settings = settings::builder();
        settings
            .set("opt_level", OptLevel::default().flag())
            .unwrap();
        let isa = isa::lookup("aarch64-unknown-linux-gnu".parse().unwrap())
            .unwrap()
            .finish(settings::Flags::new(settings))
            .unwrap();
        let mut ctx = Context::new();
        ctx.set_disasm(true);
        ctx.func
            .signature
            .params
            .extend([AbiParam::new(types::I64); 2]);
        ctx.func.signature.returns.push(AbiParam::new(types::I64));
        let region = IrRegion {
            entry: 0,
            has_loop: true,
            blocks: (0..2)
                .map(|addr| IrBlock {
                    legacy_context: None,
                    mode: x86jit_core::CpuMode::Long64,
                    guest_start: addr,
                    guest_len: 1,
                    icount: 1,
                    temp_count: 0,
                    ops: vec![IrOp::Jump {
                        target: Val::Imm(1 - addr),
                    }],
                    link_exit: false,
                })
                .collect(),
        };
        let mut fbctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fbctx);
        let sig = builder.import_signature(Signature::new(isa.default_call_conv()));
        let mut dummy = || (sig, 0, 0);
        let helpers = Helpers::all_dummy(&mut dummy, (sig, 0, 0));
        super::translate_region(
            &mut builder,
            &region,
            &cpu_offsets(),
            &mut || 0,
            helpers,
            x86jit_core::MemConsistency::Fast,
            None,
            0,
            false,
        );
        builder.finalize(isa.frontend_config());
        let entry = ctx.func.layout.entry_block().unwrap();
        let mem = ctx.func.dfg.block_params(entry)[1];
        let mut pointer_loads = 0;
        let mut polls = 0;
        for block in ctx.func.layout.blocks() {
            for inst in ctx.func.layout.block_insts(block) {
                match ctx.func.dfg.insts[inst] {
                    InstructionData::Load { arg, offset, .. }
                        if arg == mem && i32::from(offset) == MEMCTX_DISPATCH_WORD_PTR =>
                    {
                        pointer_loads += 1;
                        assert_eq!(block, entry, "pointer load must dominate every gate");
                    }
                    data if data.opcode() == Opcode::AtomicLoad => {
                        polls += 1;
                        let word = ctx.func.dfg.first_result(inst);
                        // The poll branches on the loaded value itself, with no
                        // intervening compare or null-pointer branch.
                        let next = ctx.func.layout.next_inst(inst).unwrap();
                        assert_eq!(ctx.func.dfg.insts[next].opcode(), Opcode::Brif);
                        assert_eq!(ctx.func.dfg.inst_args(next)[0], word);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(pointer_loads, 1);
        assert_eq!(polls, region.blocks.len());
        ctx.compile(&*isa, &mut Default::default()).unwrap();
        let disasm = ctx.compiled_code().unwrap().vcode.as_ref().unwrap();
        assert_eq!(disasm.matches("ldar").count(), 2, "{disasm}");
        assert_eq!(disasm.matches("cbnz").count(), 2, "{disasm}");
    }

    #[test]
    fn tiers_emit_the_right_aarch64_barriers() {
        // Two stores + one load. Fast: bare LDR/STR, no barriers.
        assert_eq!(
            dmb_count(MemConsistency::Fast),
            0,
            "Fast must emit no DMB on the hot path"
        );
        // AcqRel: release before each store + acquire after the load = 3.
        assert_eq!(
            dmb_count(MemConsistency::AcqRel),
            3,
            "AcqRel: a release DMB per store and an acquire DMB after the load"
        );
        // FullTso: a DMB after each store + after the load = 3.
        assert_eq!(
            dmb_count(MemConsistency::FullTso),
            3,
            "FullTso: a DMB per store and after the load"
        );
    }
}

/// How many HOST instructions does the lift emit per guest instruction?
///
/// The embedder's `perf stat` on a real guest settled what limits it: 51% of cycles are
/// frontend stalls, IPC 1.02, iTLB misses 0.94 per thousand host instructions, and the
/// profile is flat (58,599 blocks, hottest 0.37%). Data is fine — 8 L1d misses per
/// thousand instructions. So it is neither a hot loop nor memory: ~30 host instructions
/// are emitted per guest instruction and the resulting footprint does not fit the
/// frontend.
///
/// That makes emitted-code density the lever, and unlike every earlier perf attempt
/// this one transfers: density is a STATIC property of the lift, so a percentage
/// removed applies to all 58k blocks whatever the core is doing. The earlier attempts
/// measured an operation's latency in isolation, which does not compose into a stalled
/// workload.
///
/// Lives here rather than in `tests/` because `codegen` is private and measurement is
/// not a reason to widen the API.
///
/// ```text
/// cargo test -p x86jit-cranelift --release --lib -- density --ignored --nocapture
/// ```
#[cfg(test)]
mod density_tests {
    use super::{translate_block_for_target, Helpers};
    use cranelift::codegen::ir::Signature;
    use cranelift::codegen::{isa, settings, Context};
    use cranelift::prelude::*;
    use x86jit_core::jit_abi::cpu_offsets;
    use x86jit_core::lift::{lift_block, FetchAddr};
    use x86jit_core::{CpuMode, MemConsistency, Memory, MemoryModel, Prot, RegionKind};

    const BASE: u64 = 0x1000;

    /// Body shapes, repeated N times and then terminated with `hlt`. Repeating one
    /// shape lets the FIXED per-block cost be separated from the MARGINAL per-guest-
    /// instruction cost, which is the distinction that decides where the lever is:
    /// the embedder's blocks average 2.9 guest instructions, so a large fixed cost
    /// divided by three would produce its ~30x expansion on its own, and the answer
    /// would be block length (regions) rather than per-instruction density.
    const SHAPES: &[(&str, &[u8])] = &[
        // Scalar ALU + flags — the bread and butter, and where flag handling shows.
        ("alu reg,reg", &[0x01, 0xD8]),
        // Load and store — memory-access lowering (bound check + rebase + watch gate).
        ("load", &[0x8B, 0x07]),
        ("store", &[0x89, 0x07]),
        // Scalar float, as a managed runtime's arithmetic looks after its own JIT.
        ("sse scalar mul", &[0xF3, 0x0F, 0x59, 0xC1]),
        // Packed float — managed-runtime vector math.
        ("sse packed mul", &[0x0F, 0x59, 0xC1]),
    ];

    /// Lift `code`, compile it, return (guest instructions, host instructions total,
    /// bytes, host instructions in the HOT stream up to the first `ret`).
    fn measure(code: &[u8]) -> (u32, usize, usize, usize) {
        measure_for_target(code, None)
    }

    fn measure_for_target(code: &[u8], target: Option<&str>) -> (u32, usize, usize, usize) {
        let mut mem = Memory::new(MemoryModel::Flat { size: 0x10000 });
        mem.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        mem.write_bytes(BASE, code).unwrap();
        let ir = lift_block(&mem, FetchAddr::flat(BASE), CpuMode::Long64).expect("lift");

        let mut fb = settings::builder();
        fb.set("is_pic", "false").unwrap();
        fb.set("opt_level", "speed").unwrap();
        fb.set("enable_verifier", "false").unwrap();
        let isa = match target {
            Some(target) => isa::lookup(target.parse().unwrap()).expect("target isa"),
            None => cranelift_native::builder().expect("host isa"),
        }
        .finish(settings::Flags::new(fb))
        .expect("isa");

        let mut ctx = Context::new();
        ctx.set_disasm(true);
        let ptr = types::I64;
        ctx.func.signature.params.push(AbiParam::new(ptr));
        ctx.func.signature.params.push(AbiParam::new(ptr));
        ctx.func.signature.returns.push(AbiParam::new(types::I64));

        let mut fbctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fbctx);
        // These sequences never reach a helper; one dummy signature covers the table.
        // Atomic, and not `const`: generated code does an atomic add into whatever
        // this points at. An immutable static would be written through.
        static DUMMY_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let counter = &DUMMY_COUNTER as *const std::sync::atomic::AtomicU64 as u64;
        let cc = isa.default_call_conv();
        // Import every signature up front so `builder` is borrowed once.
        let sig_n = |n: usize, ret: bool| {
            let mut sig = Signature::new(cc);
            for _ in 0..n {
                sig.params.push(AbiParam::new(types::I64));
            }
            if ret {
                sig.returns.push(AbiParam::new(types::I64));
            }
            sig
        };
        let dummy_sig = builder.import_signature(sig_n(6, true));
        // Every store emits a gated call to `note_watch`, so it needs its real
        // signature — `(mem_self, addr, len, time_enabled) -> ()` — or Cranelift asserts on the
        // argument count. Any other helper a case actually calls needs the same.
        let nw_sig = builder.import_signature(sig_n(4, false));
        let mut mk = || (dummy_sig, 0u64, counter);
        let helpers = Helpers::all_dummy(&mut mk, (nw_sig, 0u64, counter));
        let mut slot = 0u64;
        let mut alloc = || {
            slot += 1;
            slot
        };
        translate_block_for_target(
            &mut builder,
            &ir,
            &cpu_offsets(),
            &mut alloc,
            helpers,
            MemConsistency::Fast,
            None,
            0,
            false,
            isa.name() == "aarch64",
            None,
        );
        builder.finalize(isa.frontend_config());

        let out = ctx
            .compile(&*isa, &mut Default::default())
            .expect("compile");
        let bytes = out.code_buffer().len();
        let dis = ctx
            .compiled_code()
            .unwrap()
            .vcode
            .clone()
            .expect("disasm requested");
        *LAST_DISASM.lock().unwrap() = dis.clone();
        let insts = dis
            .lines()
            .filter(|l| {
                let t = l.trim();
                // One instruction per line: skip labels, blanks, comments and the
                // `unwind ...` pseudo-ops the disassembly interleaves.
                !t.is_empty()
                    && !t.ends_with(':')
                    && !t.starts_with(';')
                    && !t.starts_with("unwind ")
            })
            .count();

        // Frontend pressure is set by the HOT stream, not the total: Cranelift sinks
        // blocks marked cold past the epilogue, so everything up to and including the
        // first `ret` is what a normal execution walks through. Cold code left inline
        // still occupies the cache lines and iTLB entries the hot path pulls in.
        let hot = dis
            .lines()
            .map(|l| l.trim())
            .filter(|t| {
                !t.is_empty()
                    && !t.ends_with(':')
                    && !t.starts_with(';')
                    && !t.starts_with("unwind ")
            })
            .take_while(|t| !t.starts_with("ret"))
            .count()
            + 1; // the `ret` itself
        (ir.icount, insts, bytes, hot)
    }

    static LAST_DISASM: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

    fn last_disasm() -> String {
        LAST_DISASM.lock().unwrap().clone()
    }

    #[test]
    #[ignore = "conversion instruction measurement"]
    fn dump_integer_conversions() {
        for (name, body) in [
            ("cvttsd2si r32", &[0xf2, 0x0f, 0x2c, 0xc1][..]),
            ("cvttps2dq", &[0xf3, 0x0f, 0x5b, 0xc1][..]),
        ] {
            println!(
                "{name}: {:?}\n{}",
                measure(&block_of(body, 1)),
                last_disasm()
            );
        }
    }

    /// Build a block of `n` copies of `body` plus a terminator.
    ///
    /// `hlt` exits straight to the dispatcher, which is NOT how a real block ends — a
    /// real one falls out through `chain_or_link`, whose link half is taken only until
    /// the slot fills and is then dead. At 2.9 guest instructions per block that exit
    /// is a large share of what gets emitted, so it has to be in the measurement.
    fn block_of_term(body: &[u8], n: usize, chain_exit: bool) -> Vec<u8> {
        let mut v = Vec::new();
        for _ in 0..n {
            v.extend_from_slice(body);
        }
        if chain_exit {
            v.extend_from_slice(&[0x75, 0x02]); // jnz +2 — a real two-way chained exit
        }
        v.push(0xF4); // hlt
        v
    }

    fn block_of(body: &[u8], n: usize) -> Vec<u8> {
        block_of_term(body, n, false)
    }

    /// A store's write barrier must stay a small, fixed prologue with everything else
    /// sunk cold. This measures the marginal HOT instructions one store adds, which is
    /// what a frontend-bound guest actually pays.
    ///
    /// The number moved once, deliberately, and the history is the point:
    ///
    /// | barrier shape | marginal hot |
    /// |---|---|
    /// | watch-count gate only | ~8.3 |
    /// | + watch-bit TABLE PROBE in the hot stream | ~19 |
    /// | + watch-bit probe sunk into a cold block | ~10.3 |
    /// | + the SMC code-range test, which has no cold home | ~19.5 |
    ///
    /// The hot-stream probe was **reverted**: it regressed a frontend-bound title.
    ///
    /// The SMC addition looks like the thing that revert was for and is not. The watch
    /// probe could be sunk because it is reached only when the guest watches something,
    /// which almost none do; the SMC range test has no such gate — code pages exist as
    /// soon as anything has run — so it is evaluated on every store by necessity. It
    /// buys the JIT its FIRST correct handling of a guest that modifies its own code:
    /// without it a compiled store consults the SMC table through nothing at all and the
    /// stale translation runs. The measured wall-clock cost was ~10% on the store-heavy
    /// `memcpy` workload and inside the noise band on every other one.
    ///
    /// So this test no longer guards "is the barrier cheap" — that was traded away
    /// deliberately. It guards "has the barrier grown AGAIN", and in particular that the
    /// watch probe has not leaked back out of its cold block on top of it.
    /// NOT ignored — it is a cheap layout invariant, not a timing measurement.
    #[test]
    fn store_write_barrier_stays_within_its_measured_budget() {
        let store = &[0x89u8, 0x07]; // mov [rdi], eax
        for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let (_, _, _, h1) = measure_for_target(&block_of(store, 1), Some(target));
            let (_, _, _, hn) = measure_for_target(&block_of(store, 16), Some(target));
            let marginal_hot = (hn - h1) as f64 / 15.0;
            // 21 is ~19.5 plus headroom for allocator noise. Raising it again wants the
            // same treatment this one got: a measurement, and a reason in the table above.
            assert!(
                marginal_hot < 21.0,
                "{target}: hot instructions per store rose to {marginal_hot:.1}, past the recorded \
                 budget; either the SMC code-range test grew or the watch-bit probe leaked \
                 out of its cold block"
            );
        }
    }

    /// Keep packed arithmetic guards small and their repairs past the return.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn packed_float_nan_guard_instruction_budget() {
        let (_, _, _, hot) = measure(&block_of(&[0x0f, 0x59, 0xc1], 2));
        // VCode includes two fallthrough jumps removed during branch relaxation.
        assert!(
            hot <= 43,
            "two MULPS plus HLT use {hot} ordinary-path instructions; budget is 43"
        );
    }

    /// Dump the emitted assembly for one shape, to inspect layout.
    #[test]
    #[ignore = "diagnostic dump — run explicitly"]
    fn dump_one_shape() {
        let want = std::env::var("SHAPE").unwrap_or_else(|_| "store".into());
        for (name, body) in SHAPES {
            if *name != want {
                continue;
            }
            let code = block_of_term(body, 2, std::env::var("CHAIN").is_ok());
            let mut mem = Memory::new(MemoryModel::Flat { size: 0x10000 });
            mem.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
            mem.write_bytes(BASE, &code).unwrap();
            let _ = measure(&code);
            println!("--- {name} ---\n{}", last_disasm());
        }
    }

    #[test]
    #[ignore = "measurement, not a correctness gate — run explicitly"]
    fn host_instructions_per_guest_instruction() {
        const N: usize = 16;
        println!(
            "\n{:<18}{:>10}{:>10}{:>12}{:>12}{:>10}{:>13}",
            "shape", "total@16", "hot@16", "marg total", "marg hot", "cold %", "chain fixed"
        );
        for (name, body) in SHAPES {
            let (_, t1, _, h1) = measure(&block_of(body, 1));
            let (_, tn, _, hn) = measure(&block_of(body, N));
            let (_, ct1, _, ch1) = measure(&block_of_term(body, 1, true));
            let (_, ctn, _, chn) = measure(&block_of_term(body, N, true));
            let _ = (ct1, ctn);
            let mt = (tn - t1) as f64 / (N - 1) as f64;
            let mh = (hn - h1) as f64 / (N - 1) as f64;
            let cold = (tn - hn) as f64 / tn as f64 * 100.0;
            // Fixed cost of a block that exits by chaining, which is what real blocks
            // do — measured as the hot instructions of a 1-body chained block.
            let chain_fixed = ch1 as f64 - (chn - ch1) as f64 / (N - 1) as f64;
            println!(
                "{name:<18}{tn:>10}{hn:>10}{mt:>12.1}{mh:>12.1}{cold:>9.0}%{chain_fixed:>13.1}"
            );
        }
        println!(
            "\nhot = instructions up to the first `ret`: what a normal execution walks \
             through. Cold code left INLINE still occupies the cache lines and iTLB \
             entries the hot path pulls in, which is what a frontend-bound workload \
             pays for. Approximate for a block with TWO exits, where both arms end in \
             `ret` and the count stops at whichever Cranelift laid out first — read it \
             for the single-exit shapes.\n\
             chain fixed = hot instructions of a one-body block that exits by CHAINING \
             rather than `hlt`, which is how a real block ends.\n"
        );
    }
}

#[cfg(test)]
mod float_environment_tests {
    use super::*;
    use cranelift::codegen::{
        settings::{self, Configurable},
        Context,
    };

    #[test]
    fn vector_conversion_retains_float_environment() {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").unwrap();
        let isa = cranelift_native::builder()
            .unwrap()
            .finish(settings::Flags::new(flags))
            .unwrap();
        for unsigned in [false, true] {
            let mut ctx = Context::new();
            ctx.func.signature.call_conv = isa.default_call_conv();
            ctx.func.signature.returns.push(AbiParam::new(types::F32X4));
            let mut fb = FunctionBuilderContext::new();
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb);
            let block = b.create_block();
            b.switch_to_block(block);
            b.seal_block(block);
            // SDM Vol 2A §3.3 CVTDQ2PS: 2^24 + 1 requires RC-sensitive rounding.
            let i = b.ins().iconst(types::I32, 16_777_217);
            let v = b.ins().splat(types::I32X4, i);
            let r = if unsigned {
                b.ins().fcvt_from_uint(types::F32X4, v)
            } else {
                b.ins().fcvt_from_sint(types::F32X4, v)
            };
            b.ins().return_(&[r]);
            b.finalize(isa.frontend_config());
            preserve_float_environment(&mut ctx.func);
            ctx.optimize(&*isa, &mut Default::default()).unwrap();
            let text = ctx.func.display().to_string();
            let opcode = if unsigned {
                "fcvt_from_uint"
            } else {
                "fcvt_from_sint"
            };
            assert!(
                text.contains(opcode),
                "RC-sensitive vector conversion folded:\n{text}"
            );
        }
    }
}
