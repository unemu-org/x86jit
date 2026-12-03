//! The reference mode of a lockstep pair (`Vm::set_reference_mode_for_test`):
//! the interpreter with every cache that memoizes across instructions or
//! blocks turned off, each falling back to the path it already has for a miss.
//! A lockstep subject runs with everything on, so a stale entry in one of
//! these caches shows as a divergence instead of agreeing on both sides.
//!
//! Off in a reference run:
//! - the operand view (`jit_abi::machine`, the interpreter's TLB view): every
//!   access takes the checked path (`without_operand_view_for_test`);
//! - the CodeCover store filter (`Memory::set_code_filter_off_for_test`, set
//!   on the VM's memory): every store into a code page queues its notice;
//! - successor links of every path (`links::off`, the link witnesses'
//!   reference): every turn resolves its block;
//! - the paged instruction-table slots (`paging::METADATA`): every paged
//!   walk builds its table from the IR;
//! - the paged selection reuse and the live-segment identity
//!   (`Vcpu::set_complete_paged_identity_for_test`): complete stamps select
//!   and key every paged context, and a completed load reselects;
//! - the selection-serial skip of the paged identity (`paging::State::
//!   reconcile`): the stamp is compared at every resolve;
//! - proof hits of the paged and the unpaged Flat32/Segmented/Checked proof
//!   maps (`paging::State::resolve`, `flat32::State::resolve`): a found
//!   proof is dropped and the block lifted again, as a proof whose pages
//!   moved is;
//! - bulk port strings (`device::Run::chunk`, decision-36): every REP INS
//!   and OUTS element is served by `DeviceIo::access` alone.
//!
//! Kept, with no uncached path to fall back to: the shared translation
//! cache of real-mode and twenty-bit blocks, the retry slices and retained
//! sources of an instruction retry (they are the retry's semantics), the
//! paging TLB (an architectural structure the lockstep compares), and the
//! recent dispatcher identities of unpaged contexts (an identity lookup that
//! a miss repeats by hashing the stamp).
use super::*;
use std::cell::Cell;

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

/// Whether the run on this thread is a reference run.
#[inline(always)]
pub(super) fn on() -> bool {
    ON.with(Cell::get)
}

/// The thread's settings before a reference run, restored when it ends.
pub(crate) struct Scope {
    on: bool,
    view_off: bool,
    links_off: bool,
    disabled: u8,
}

impl Drop for Scope {
    fn drop(&mut self) {
        ON.with(|on| on.set(self.on));
        crate::jit_abi::machine::replace_operand_view_off(self.view_off);
        links::OFF.with(|off| off.set(self.links_off));
        crate::interp::legacy::paging::replace_disabled_optimizations(self.disabled);
    }
}

impl Vcpu {
    /// Enter a reference run of this vCPU on this thread.
    pub(crate) fn enter_reference_run(&mut self) -> Scope {
        let execution = self
            .legacy_execution
            .get_or_insert_with(|| Box::new(Execution::new()));
        execution.recent.complete_paged_selection = true;
        paging::paging_state(&mut execution.paging).test_complete = true;
        let disabled = crate::interp::legacy::paging::replace_disabled_optimizations(0);
        crate::interp::legacy::paging::replace_disabled_optimizations(
            disabled | crate::interp::legacy::paging::METADATA,
        );
        Scope {
            on: ON.with(|on| on.replace(true)),
            view_off: crate::jit_abi::machine::replace_operand_view_off(true),
            links_off: links::OFF.with(|off| off.replace(true)),
            disabled,
        }
    }
}
