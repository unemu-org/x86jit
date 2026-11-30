//! Test-only: the E2 segment-class census of decision-34 §10 (J5-0, bead
//! xj-to9.98). Every turn the compiled-Machine entry refuses for its segment
//! class (`REFUSE_SEGMENT_CLASS`) is tallied by regime, class, CS.D, PG, CPL,
//! walk, instruction-count bucket and one-step, with the instructions its
//! interpreted walk retired; ordinary blocks also by the segments they
//! address and which of those have a nonzero base; and each block start by
//! the distinct CS caches and data-cache tuples it ran under. Recorded only
//! while `Vcpu::enable_segment_census_for_test` is on; compiled only with
//! test-hooks.
use super::*;
use crate::legacy::{SegmentCache, SegmentClass};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

/// One row of [`SegmentCensus::rows`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SegmentRow {
    /// "real", "big real" (real mode outside the Direct class), "v86",
    /// "protected 16" or "protected 32" (by CS.D).
    pub regime: &'static str,
    /// The segment class (`SegmentClass`), named.
    pub class: &'static str,
    /// CS.D: the context's default operand size is 32 bits.
    pub cs_d: bool,
    /// CR0.PG.
    pub paged: bool,
    pub cpl: u8,
    /// "ordinary <walk>" for a block on an ordinary walk (direct, paged,
    /// shared, or a checked one-instruction block of ordinary ops);
    /// "singleton <class>" for a one-instruction block whose instruction
    /// is outside the ordinary walk, named as the class census names it
    /// (`walk_class`); "protected <class>" for a longer such block.
    pub walk: &'static str,
    /// The block's instruction count: "1", "2-4", "5-15" or "16+".
    pub icount: &'static str,
    /// The turn's boundary forced one step (`MachineBoundary::one_step`).
    pub one_step: bool,
}

/// Bound on the block starts [`SegmentCensus`] tracks, and on the distinct
/// tuples it keeps per start.
const STARTS: usize = 1 << 16;
const TUPLES: usize = 1024;

/// The data-segment caches in a tuple: DS, ES, SS, FS, GS.
const DATA: [crate::legacy::SegmentId; 5] = [
    crate::legacy::SegmentId::Ds,
    crate::legacy::SegmentId::Es,
    crate::legacy::SegmentId::Ss,
    crate::legacy::SegmentId::Fs,
    crate::legacy::SegmentId::Gs,
];

/// One block start's caches in [`SegmentCensus::starts`].
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct SegmentStart {
    pub turns: u64,
    /// Distinct CS (selector, cache) pairs.
    pub cs: HashSet<(u16, SegmentCache)>,
    /// Distinct DS, ES, SS, FS, GS (selector, cache) tuples.
    pub data: HashSet<[(u16, SegmentCache); 5]>,
    /// Distinct DS, ES, SS, FS, GS base tuples.
    pub bases: HashSet<[u32; 5]>,
}

/// The E2 segment-class census (decision-34 §10, J5-0).
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct SegmentCensus {
    /// E2 segment-class turns and the instructions their walks retired.
    pub rows: BTreeMap<SegmentRow, (u64, u64)>,
    /// The ordinary blocks of `rows`, by the segments their ops address and
    /// which of those had a nonzero base at the block's start:
    /// ("CS DS SS", "DS SS"), "-" for none. Turns and retired.
    pub bases: BTreeMap<(&'static str, &'static str), (u64, u64)>,
    /// Each block start (CS base + EIP, linear) of an E2 segment-class turn;
    /// at most 65,536 starts, then new ones are not tracked.
    pub starts: HashMap<u64, SegmentStart>,
    /// The dispatcher's self-modified Direct page hint (`smc_pages`).
    pub smc: SmcCensus,
    pending: Option<(SegmentRow, Option<(&'static str, &'static str)>)>,
}

/// Bound on the pages [`SmcCensus`] remembers as released.
const RELEASED: usize = 4096;

/// xj-to9.106: what happened to the dispatcher's self-modified Direct page
/// hint (`smc_pages`, a 16-page list whose pages take one-instruction
/// Checked blocks) while the census was on.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct SmcCensus {
    /// Pages that entered the list.
    pub inserted: u64,
    /// Pages pushed out by the 16-page bound.
    pub evicted: u64,
    /// Pages released a window after their latest code drop.
    pub released: u64,
    /// Insertions of a page a window had released.
    pub reretained: u64,
    /// Stamp refreshes of a page already on the list: a drop while it was
    /// the last or next fetch, or a rewrite of an instruction it ran.
    pub refreshed: u64,
    /// Drains that dropped translations: the dispatcher's own, at the top of
    /// a turn, and those the publication of finished background compiles
    /// made before it (`compiled::drain`), which the hint now counts too.
    pub drops_dispatched: u64,
    pub drops_published: u64,
    released_pages: HashSet<u64>,
}

impl SmcCensus {
    pub(in crate::vm::legacy) fn insert(&mut self, page: u64, evicted: bool) {
        self.inserted += 1;
        self.evicted += u64::from(evicted);
        self.reretained += u64::from(self.released_pages.remove(&page));
    }

    pub(in crate::vm::legacy) fn release(&mut self, page: u64) {
        self.released += 1;
        if self.released_pages.len() < RELEASED {
            self.released_pages.insert(page);
        }
    }
}

/// The segments `ir`'s ops address, as a bit per `SegmentId`.
fn addressed(ir: &IrBlock) -> u8 {
    use crate::ir::IrOp;
    use crate::legacy::{LegacyOp as L, SegmentId};
    let mut set = 0u8;
    for op in &ir.ops {
        let segment = match op {
            IrOp::Legacy(
                L::Address { segment, .. }
                | L::Flat32Address { segment, .. }
                | L::SegmentedAddress { segment, .. },
            ) => *segment,
            IrOp::Legacy(
                L::DirectStackAddress { .. }
                | L::FusedPush { .. }
                | L::FusedPop { .. }
                | L::FusedPush20 { .. }
                | L::FusedPop20 { .. }
                | L::FusedPush32 { .. }
                | L::FusedPop32 { .. }
                | L::Push { .. }
                | L::Pop { .. }
                | L::Enter { .. }
                | L::Leave { .. },
            ) => SegmentId::Ss,
            _ => continue,
        };
        set |= 1 << segment as u8;
    }
    set
}

fn segment_names(set: u8) -> &'static str {
    const NAMES: [&str; 6] = ["CS", "DS", "ES", "SS", "FS", "GS"];
    if set == 0 {
        return "-";
    }
    let names: Vec<&str> = (0..6)
        .filter(|bit| set & (1 << bit) != 0)
        .map(|bit| NAMES[bit])
        .collect();
    intern(names.join(" "))
}

fn bucket(icount: u32) -> &'static str {
    match icount {
        0 | 1 => "1",
        2..=4 => "2-4",
        5..=15 => "5-15",
        _ => "16+",
    }
}

/// Tally an E2 segment-class refusal of `ir` in the segment census, when it
/// is on, for the walk's retired count to follow (`Vcpu::census_retired`).
#[cold]
#[inline(never)]
pub(in crate::vm::legacy) fn tally_segment(
    state: &mut Compiling,
    cpu: &CpuState,
    ir: &IrBlock,
    walk: BlockWalk,
    context: MachineContext,
    one_step: bool,
) {
    let Some(census) = state.segments.as_deref_mut() else {
        return;
    };
    let cs_d = context.default_operand_bits == 32;
    let regime = match context.regime {
        MachineRegime::Real if context.segment_class == SegmentClass::Direct => "real",
        MachineRegime::Real => "big real",
        MachineRegime::Virtual8086 => "v86",
        MachineRegime::Protected if cs_d => "protected 32",
        MachineRegime::Protected => "protected 16",
    };
    let class = match context.segment_class {
        SegmentClass::Direct => "Direct",
        SegmentClass::Checked => "Checked",
        SegmentClass::Flat32 => "Flat32",
        SegmentClass::Segmented => "Segmented",
    };
    let outside = ir.ops.iter().any(machine_jit::outside_ordinary_walk);
    let walk_name = match walk {
        BlockWalk::Shared => "shared",
        BlockWalk::Direct => "direct",
        BlockWalk::Checked => "checked",
        BlockWalk::Protected => "protected",
        BlockWalk::Paged => "paged",
    };
    let ordinary = !matches!(walk, BlockWalk::Protected) && !outside;
    let walk = if ordinary {
        intern(format!("ordinary {walk_name}"))
    } else {
        let class = walk_class(ir, false);
        intern(if ir.icount <= 1 {
            format!("singleton {class}")
        } else {
            format!("{walk_name} {class}")
        })
    };
    let row = SegmentRow {
        regime,
        class,
        cs_d,
        paged: context.paging_enabled,
        cpl: cpu.legacy.cpl,
        walk,
        icount: bucket(ir.icount),
        one_step,
    };
    census.rows.entry(row).or_default().0 += 1;
    let bases = ordinary.then(|| {
        let set = addressed(ir);
        let nonzero = (0..6u8)
            .filter(|&s| set & (1 << s) != 0 && cpu.legacy.segments[usize::from(s)].base != 0)
            .fold(0u8, |m, s| m | (1 << s));
        (segment_names(set), segment_names(nonzero))
    });
    if let Some(key) = bases {
        census.bases.entry(key).or_default().0 += 1;
    }
    census.pending = Some((row, bases));
    let segments = &cpu.legacy.segments;
    let cs = segments[crate::legacy::SegmentId::Cs as usize];
    let start = u64::from(cs.base.wrapping_add(ir.guest_start as u32));
    if census.starts.len() < STARTS || census.starts.contains_key(&start) {
        let entry = census.starts.entry(start).or_default();
        entry.turns += 1;
        let selector = |s| {
            use crate::legacy::SegmentId as S;
            match s {
                S::Cs => cpu.cs,
                S::Ds => cpu.ds,
                S::Es => cpu.es,
                S::Ss => cpu.ss,
                S::Fs => cpu.fs,
                S::Gs => cpu.gs,
            }
        };
        if entry.cs.len() < TUPLES {
            entry
                .cs
                .insert((selector(crate::legacy::SegmentId::Cs), cs));
        }
        if entry.data.len() < TUPLES {
            entry
                .data
                .insert(DATA.map(|s| (selector(s), segments[s as usize])));
        }
        if entry.bases.len() < TUPLES {
            entry.bases.insert(DATA.map(|s| segments[s as usize].base));
        }
    }
}

impl SegmentCensus {
    /// Charge an interpreted walk's `retired` instructions to the pending row.
    pub(in crate::vm::legacy) fn retired(&mut self, retired: u64) {
        if let Some((row, bases)) = self.pending.take() {
            self.rows.entry(row).or_default().1 += retired;
            if let Some(key) = bases {
                self.bases.entry(key).or_default().1 += retired;
            }
        }
    }

    /// E2 segment-class turns and retired instructions in all.
    pub fn totals(&self) -> (u64, u64) {
        self.rows
            .values()
            .fold((0, 0), |(t, r), &(turns, retired)| (t + turns, r + retired))
    }

    /// The census as text: the rows (largest retired first), the ordinary
    /// blocks' addressed and nonzero-base segments, the block starts' cache
    /// fan-out, and the proof lifts per million retired by class.
    /// `retired` is the vCPU's retired instructions over the same span
    /// (`Vcpu::retired_instructions`); `lifts` the VM's lifts by class and
    /// paging (`ReliftDiagnostics::segment_lifts`).
    pub fn report(&self, retired: u64, lifts: &[(SegmentClass, bool, u64)]) -> String {
        let mut out = String::new();
        let (turns, e2_retired) = self.totals();
        let share = |n: u64| 100.0 * n as f64 / retired.max(1) as f64;
        let per_turn = |r: u64, t: u64| r as f64 / t.max(1) as f64;
        let _ = writeln!(
            out,
            "segment census: E2 segment class {turns} turns, {e2_retired} retired \
             ({:.1} % of {retired}), {:.2} per turn",
            share(e2_retired),
            per_turn(e2_retired, turns),
        );
        let smc = &self.smc;
        let _ = writeln!(
            out,
            "  smc pages: {} inserted, {} evicted, {} released, {} retained again, {} refreshed; \
             drops drained {} at the turn, {} at publication",
            smc.inserted,
            smc.evicted,
            smc.released,
            smc.reretained,
            smc.refreshed,
            smc.drops_dispatched,
            smc.drops_published,
        );
        let mut rows: Vec<_> = self.rows.iter().collect();
        rows.sort_by_key(|(row, &(t, r))| (std::cmp::Reverse(r), std::cmp::Reverse(t), **row));
        let _ = writeln!(
            out,
            "  regime        | class     | CS.D | PG | CPL | walk                          | insns | 1-step |      turns |    retired | % E2"
        );
        for (row, &(t, r)) in rows {
            let _ = writeln!(
                out,
                "  {:<13} | {:<9} | {:<4} | {:<2} | {:<3} | {:<29} | {:<5} | {:<6} | {:>10} | {:>10} | {:>5.1}",
                row.regime,
                row.class,
                u8::from(row.cs_d),
                u8::from(row.paged),
                row.cpl,
                row.walk,
                row.icount,
                if row.one_step { "yes" } else { "" },
                t,
                r,
                100.0 * r as f64 / e2_retired.max(1) as f64,
            );
        }
        // The same turns by single axes.
        let mut axis = |name: &str, key: &dyn Fn(&SegmentRow) -> String| {
            let mut by: BTreeMap<String, (u64, u64)> = BTreeMap::new();
            for (row, &(t, r)) in &self.rows {
                let e = by.entry(key(row)).or_default();
                e.0 += t;
                e.1 += r;
            }
            let cells: Vec<String> = by
                .iter()
                .map(|(k, &(t, r))| {
                    format!(
                        "{k} {t} turns / {r} retired ({:.1} %)",
                        100.0 * r as f64 / e2_retired.max(1) as f64
                    )
                })
                .collect();
            let _ = writeln!(out, "  by {name}: {}", cells.join("; "));
        };
        axis("regime", &|r| r.regime.to_owned());
        axis("class", &|r| r.class.to_owned());
        axis("PG", &|r| u8::from(r.paged).to_string());
        axis("CPL", &|r| r.cpl.to_string());
        axis("walk kind", &|r| {
            r.walk.split(' ').next().unwrap_or("").to_owned()
        });
        axis("insns", &|r| r.icount.to_owned());
        axis("one-step", &|r| u8::from(r.one_step).to_string());
        let mut bases: Vec<_> = self.bases.iter().collect();
        bases.sort_by_key(|(key, &(t, r))| (std::cmp::Reverse(r), std::cmp::Reverse(t), **key));
        for ((all, nonzero), &(t, r)) in bases {
            let _ = writeln!(
                out,
                "  ordinary: addresses {all}, nonzero base {nonzero}: {t} turns, {r} retired"
            );
        }
        let starts = self.starts.len();
        let max =
            |f: &dyn Fn(&SegmentStart) -> usize| self.starts.values().map(f).max().unwrap_or(0);
        let many =
            |f: &dyn Fn(&SegmentStart) -> usize| self.starts.values().filter(|s| f(s) > 1).count();
        let _ = writeln!(
            out,
            "  block starts {starts}: CS caches max {} ({} starts > 1), data-cache tuples max {} \
             ({} starts > 1), data base tuples max {} ({} starts > 1)",
            max(&|s| s.cs.len()),
            many(&|s| s.cs.len()),
            max(&|s| s.data.len()),
            many(&|s| s.data.len()),
            max(&|s| s.bases.len()),
            many(&|s| s.bases.len()),
        );
        let mut fan: Vec<_> = self
            .starts
            .iter()
            .filter(|(_, s)| s.data.len() > 1 || s.cs.len() > 1)
            .collect();
        fan.sort_by_key(|(at, s)| (std::cmp::Reverse(s.data.len()), **at));
        for (at, s) in fan.iter().take(8) {
            let _ = writeln!(
                out,
                "    start {at:#x}: {} turns, {} CS caches, {} data tuples, {} base tuples",
                s.turns,
                s.cs.len(),
                s.data.len(),
                s.bases.len()
            );
        }
        {
            let mut cells: Vec<String> = lifts
                .iter()
                .map(|(class, paged, n)| {
                    format!(
                        "{class:?}{} {n} ({:.1} per M steps)",
                        if *paged { " paged" } else { "" },
                        *n as f64 * 1e6 / retired.max(1) as f64
                    )
                })
                .collect();
            if cells.is_empty() {
                cells.push("none".to_owned());
            }
            let _ = writeln!(out, "  lifts by class: {}", cells.join("; "));
        }
        out
    }
}
