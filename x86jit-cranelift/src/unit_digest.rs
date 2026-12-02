//! A generated unit in a form that does not depend on where the process put
//! anything, for the generated-unit digest (`x86jit-tests`, legacy
//! `machine_unit_digest`): a refactor of the Machine JIT shows either the
//! same code for every unit of a fixed corpus or a named diff.
//!
//! Compiled code reaches the Rust helpers, their call counters and the link
//! slots through absolute addresses baked as `iconst` immediates (the code
//! carries no relocations), so the CLIF and the machine code of a unit differ
//! between processes. The normalized form replaces each of those addresses
//! with a placeholder named by its role (helper `i`, counter `i`, slot `j`),
//! and compiles that function again for a fixed target of the host
//! architecture: Cranelift's default ISA flags rather than the detected host
//! features, and the Linux default calling convention, so a macOS and a Linux
//! host of one architecture agree. The units the backend publishes are not
//! affected.
use cranelift::codegen::ir::{self, InstructionData, Opcode};
use cranelift::codegen::isa::TargetIsa;
use cranelift::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// One generated unit, normalized (see the module documentation).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct UnitDigest {
    /// The unit's guest identity, as the compile request carried it.
    pub guest: x86jit_core::GuestUnit,
    /// The CLIF of the unit as compiled, with placeholder addresses.
    pub clif: String,
    /// The machine code of that CLIF for the fixed target.
    pub code: Vec<u8>,
}

pub(crate) type DigestObserver = Arc<dyn Fn(UnitDigest) + Send + Sync>;

/// Placeholder bases: far from any guest constant a Machine unit bakes, and
/// each role in its own range so a swapped helper shows in the digest.
const HELPER: u64 = 0x7e00_0000_0000;
const COUNTER: u64 = 0x7e40_0000_0000;
const SLOT: u64 = 0x7d00_0000_0000;
const STRIDE: u64 = 0x100;

/// The host addresses a unit may bake, each with its placeholder.
#[derive(Default)]
pub(crate) struct Known(HashMap<u64, u64>);

impl Known {
    /// Helper `index` of the backend's helper table and its call counter.
    pub(crate) fn helper(&mut self, index: usize, function: u64, counter: u64) {
        let index = index as u64;
        self.0.entry(function).or_insert(HELPER + index * STRIDE);
        self.0.entry(counter).or_insert(COUNTER + index * STRIDE);
    }

    /// A function the translation calls outside the helper table, at a fixed
    /// position after it.
    pub(crate) fn function(&mut self, position: u64, function: u64) {
        self.0
            .entry(function)
            .or_insert(HELPER + (0x1000 + position) * STRIDE);
    }

    /// The link slots, in allocation order.
    pub(crate) fn slots(&mut self, slots: impl IntoIterator<Item = u64>) {
        for (index, slot) in slots.into_iter().enumerate() {
            self.0.insert(slot, SLOT + index as u64 * STRIDE);
        }
    }
}

/// The fixed target of the host architecture.
fn fixed_isa(flags: &settings::Flags) -> Option<Arc<dyn TargetIsa>> {
    let triple = if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64-unknown-linux-gnu"
    } else {
        return None;
    };
    cranelift::codegen::isa::lookup_by_name(triple)
        .ok()?
        .finish(flags.clone())
        .ok()
}

/// Normalize `func`, compiled by `host` for `guest`.
pub(crate) fn digest(
    func: &ir::Function,
    known: &Known,
    host: &dyn TargetIsa,
    guest: x86jit_core::GuestUnit,
) -> UnitDigest {
    let mut func = func.clone();
    let blocks: Vec<_> = func.layout.blocks().collect();
    for block in blocks {
        let insts: Vec<_> = func.layout.block_insts(block).collect();
        for inst in insts {
            if let InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                imm,
            } = func.dfg.insts[inst]
            {
                if let Some(&placeholder) = known.0.get(&(imm.bits() as u64)) {
                    func.dfg.insts[inst] = InstructionData::UnaryImm {
                        opcode: Opcode::Iconst,
                        imm: ir::immediates::Imm64::new(placeholder as i64),
                    };
                }
            }
        }
    }
    let Some(isa) = fixed_isa(host.flags()) else {
        return UnitDigest {
            guest,
            clif: func.display().to_string(),
            code: Vec::new(),
        };
    };
    let host_conv = host.default_call_conv();
    let fixed_conv = isa.default_call_conv();
    if func.signature.call_conv == host_conv {
        func.signature.call_conv = fixed_conv;
    }
    for signature in func.dfg.signatures.values_mut() {
        if signature.call_conv == host_conv {
            signature.call_conv = fixed_conv;
        }
    }
    let mut clif = func.display().to_string();
    let mut ctx = cranelift::codegen::Context::for_function(func);
    let code = match ctx.compile(
        &*isa,
        &mut cranelift::codegen::control::ControlPlane::default(),
    ) {
        Ok(compiled) => {
            for reloc in compiled.buffer.relocs() {
                // The bytes at a relocation are the unrelocated addend; its
                // target is named, not addressed.
                clif.push_str(&format!(
                    "; relocation {:#x} {:?} {:?}\n",
                    reloc.offset, reloc.kind, reloc.addend
                ));
            }
            compiled.code_buffer().to_vec()
        }
        Err(error) => {
            clif.push_str(&format!(
                "; fixed-target compile failed: {:?}\n",
                error.inner
            ));
            Vec::new()
        }
    };
    UnitDigest { guest, clif, code }
}
