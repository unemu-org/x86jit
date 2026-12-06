//! Structural effect audit (§7, §13), independent of execution-tier agreement.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic};
use serde::Deserialize;
use x86jit_core::ir::{FlagMask, IrOp, Val};
use x86jit_core::lift::CpuMode;
use x86jit_tests::compat::visit_lifted_forms_in;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Effect {
    Empty,
    ConstantOnly,
    Effectful,
}

fn classify(ops: &[IrOp]) -> Effect {
    let mut constant_write = false;
    for op in ops {
        match op {
            // Address calculation alone is not an architectural effect. In
            // particular, it must not hide a constant STMXCSR store.
            IrOp::ReadReg { .. }
            | IrOp::Add {
                set_flags: FlagMask::NONE,
                ..
            }
            | IrOp::Sub {
                set_flags: FlagMask::NONE,
                ..
            }
            | IrOp::And {
                set_flags: FlagMask::NONE,
                ..
            }
            | IrOp::Or {
                set_flags: FlagMask::NONE,
                ..
            }
            | IrOp::Xor {
                set_flags: FlagMask::NONE,
                ..
            }
            | IrOp::Shl {
                set_flags: FlagMask::NONE,
                ..
            }
            | IrOp::Shr {
                set_flags: FlagMask::NONE,
                ..
            } => {}
            IrOp::WriteReg {
                src: Val::Imm(_), ..
            }
            | IrOp::Store {
                src: Val::Imm(_), ..
            } => constant_write = true,
            // Loads can fault even when their result is discarded. Typed state,
            // FP, fence and control-flow operations all count as real work.
            _ => return Effect::Effectful,
        }
    }
    if constant_write {
        Effect::ConstantOnly
    } else {
        Effect::Empty
    }
}

// Each allowance applies to one class, never to every form of its mnemonic.
// CET is disabled in this probe's execution model. Prefetch cache state and
// PAUSE timing are not architectural state represented by the IR.
const ALLOWLIST: &[(Effect, Mnemonic, &str)] = &[
    (
        Effect::Empty,
        Mnemonic::Nop,
        "SDM Vol 2B, NOP, Description and Operation (4-160)",
    ),
    (
        Effect::Empty,
        Mnemonic::Pause,
        "SDM Vol 2B, PAUSE, Description (4-226)",
    ),
    (
        Effect::Empty,
        Mnemonic::Endbr32,
        "SDM Vol 2A, ENDBR32, Description (3-287): IBT disabled",
    ),
    (
        Effect::Empty,
        Mnemonic::Endbr64,
        "SDM Vol 2A, ENDBR64, Description (3-288): IBT disabled",
    ),
    (
        Effect::Empty,
        Mnemonic::Rdsspd,
        "SDM Vol 2B, RDSSPD/RDSSPQ, Description (4-558): shadow stacks disabled",
    ),
    (
        Effect::Empty,
        Mnemonic::Rdsspq,
        "SDM Vol 2B, RDSSPD/RDSSPQ, Description (4-558): shadow stacks disabled",
    ),
    (
        Effect::Empty,
        Mnemonic::Prefetchnta,
        "SDM Vol 2B, PREFETCHh, Description (4-414)",
    ),
    (
        Effect::Empty,
        Mnemonic::Prefetcht0,
        "SDM Vol 2B, PREFETCHh, Description (4-414)",
    ),
    (
        Effect::Empty,
        Mnemonic::Prefetcht1,
        "SDM Vol 2B, PREFETCHh, Description (4-414)",
    ),
    (
        Effect::Empty,
        Mnemonic::Prefetcht2,
        "SDM Vol 2B, PREFETCHh, Description (4-414)",
    ),
    (
        Effect::Empty,
        Mnemonic::Prefetchw,
        "SDM Vol 2B, PREFETCHW, Description (4-416)",
    ),
    (
        Effect::Empty,
        Mnemonic::Prefetchwt1,
        "SDM Vol 2D, PREFETCHWT1, Description (8-2)",
    ),
    // A literal instruction operand is a legitimate constant write, not a
    // hard-coded substitute for a runtime input. This permits only immediate MOV
    // forms with IR values matching the actual operand; an empty MOV still fails.
    // SDM Vol 2B, MOV, Description and Operation (4-28–4-30): DEST := SRC.
    (
        Effect::ConstantOnly,
        Mnemonic::Mov,
        "SDM Vol 2B, MOV, Description and Operation (4-28–4-30): immediate source",
    ),
];

fn allowed(effect: Effect, insn: &Instruction, ops: &[IrOp]) -> bool {
    if !ALLOWLIST
        .iter()
        .any(|&(class, m, _)| class == effect && m == insn.mnemonic())
    {
        return effect == Effect::Effectful;
    }
    match effect {
        Effect::Empty => true,
        Effect::ConstantOnly => {
            insn.op_count() == 2
                && matches!(
                    insn.op_kind(1),
                    iced_x86::OpKind::Immediate8
                        | iced_x86::OpKind::Immediate16
                        | iced_x86::OpKind::Immediate32
                        | iced_x86::OpKind::Immediate64
                        | iced_x86::OpKind::Immediate32to64
                )
                && ops
                    .iter()
                    .filter_map(|op| match op {
                        IrOp::WriteReg {
                            src: Val::Imm(value),
                            size,
                            ..
                        }
                        | IrOp::Store {
                            src: Val::Imm(value),
                            size,
                            ..
                        } => Some((*value, *size)),
                        _ => None,
                    })
                    .all(|(value, size)| {
                        let mask = u64::MAX >> (64 - u32::from(size) * 8);
                        value & mask == insn.immediate(1) & mask
                    })
        }
        Effect::Effectful => true,
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Defect {
    mnemonic: String,
    bead: String,
}

#[test]
fn every_lifted_form_has_an_explained_effect() {
    // CI validates structure and effects. The pre-push guard queries bead status
    // locally; CI has no bead database (scripts/check-lift-effect-defects.py).
    let defects: Vec<Defect> =
        serde_json::from_str(include_str!("../../compat/lift-effect-defects.json"))
            .expect("parse lift-effect defect list");
    let mut defect_mnemonics = BTreeSet::new();
    for defect in &defects {
        assert!(
            defect.bead.starts_with("xj-"),
            "use a bead id: {}",
            defect.bead
        );
        assert!(
            defect_mnemonics.insert(defect.mnemonic.as_str()),
            "duplicate defect: {}",
            defect.mnemonic
        );
        assert!(
            !ALLOWLIST
                .iter()
                .any(|(_, m, _)| format!("{m:?}") == defect.mnemonic),
            "allowance and defect overlap: {}",
            defect.mnemonic
        );
    }
    let mut classes: BTreeMap<Effect, usize> = BTreeMap::new();
    let mut silent = BTreeSet::new();
    let mut failures = BTreeSet::new();
    for mode in [CpuMode::Long64, CpuMode::Compat32, CpuMode::Real16] {
        let mut forms = 0;
        visit_lifted_forms_in(mode, |code, mem_at, bytes, block| {
            forms += 1;
            let starts: Vec<_> = block
                .ops
                .iter()
                .enumerate()
                .filter_map(|(i, op)| {
                    if let IrOp::InsnStart { guest_addr } = op {
                        Some((i, *guest_addr))
                    } else {
                        None
                    }
                })
                .collect();
            assert!(!starts.is_empty(), "{mode:?}/{code:?}: no InsnStart");
            // Decode aliases too: template XCHG AX,AX can encode as NOP. FWAIT
            // prefixes produce two decoded instructions; audit both. Bytes omit
            // the probe's appended RET so it can never mask an empty lift.
            let decoded: Vec<_> =
                Decoder::with_ip(mode.bits(), bytes, starts[0].1, DecoderOptions::NONE)
                    .into_iter()
                    .collect();
            for insn in decoded {
                let (n, &(start, _)) = starts
                    .iter()
                    .enumerate()
                    .find(|(_, (_, addr))| *addr == insn.ip())
                    .expect("lifted instruction has a boundary");
                let end = starts.get(n + 1).map_or(block.ops.len(), |s| s.0);
                let ops = &block.ops[start + 1..end];
                let effect = classify(ops);
                *classes.entry(effect).or_default() += 1;
                if effect != Effect::Effectful {
                    let mnemonic = format!("{:?}", insn.mnemonic());
                    silent.insert(mnemonic.clone());
                    if !allowed(effect, &insn, ops) && !defect_mnemonics.contains(mnemonic.as_str())
                    {
                        failures.insert(format!("{mode:?}/{code:?}/{mnemonic} memory_operand={mem_at:?}: {effect:?}, IR={ops:?}"));
                    }
                }
            }
        });
        assert!(
            forms > 100,
            "{mode:?}: probe unexpectedly empty ({forms} forms)"
        );
    }
    for defect in &defects {
        assert!(
            silent.contains(&defect.mnemonic),
            "stale defect waiver: {} ({}) is no longer silent",
            defect.mnemonic,
            defect.bead
        );
    }
    eprintln!("lift effect classes (instruction spans): {classes:?}; silent mnemonics: {silent:?}");
    assert!(
        failures.is_empty(),
        "unexplained silent lifts:\n{}",
        failures.into_iter().collect::<Vec<_>>().join("\n")
    );
}
