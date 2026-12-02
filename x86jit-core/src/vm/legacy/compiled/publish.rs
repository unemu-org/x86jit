//! Publication of the Machine units the background worker finished.
use super::*;

/// Publish the Machine compiles the worker finished (decision-30 §2), at the
/// top of a turn, as `drain_tier_up` does for Application.
#[cold]
#[inline(never)]
pub(in crate::vm::legacy) fn drain(vm: &Vm, exit_word: &AtomicU64, sections: &AtomicU64) -> u64 {
    use crate::interruption::{CriticalSectionKind, EngineSection};
    let _section = EngineSection::enter(exit_word, sections, CriticalSectionKind::TierUpWait);
    let mut count = 0;
    let finished = vm.backend.tier_up_finished();
    #[cfg(feature = "test-hooks")]
    let _scope = crate::churn::Scope::enter(if finished.len() > 1 {
        "background/batch"
    } else {
        "background/per-unit"
    });
    for fin in finished {
        vm.handle_smc(exit_word);
        vm.cache.record_tier_bg_completed();
        let Some(key) = vm.cache.machine_request(fin.epoch) else {
            super::super::discard_materialized(vm, &fin.block);
            continue;
        };
        let _publish = EngineSection::enter(exit_word, sections, CriticalSectionKind::Publish);
        let published = vm.cache.publish_machine(
            key,
            fin.block.clone(),
            fin.compile_failure,
            fin.epoch,
            |sp| {
                for &(start, len) in sp {
                    vm.mem.mark_code_sources(start, len);
                }
            },
        );
        if published {
            count += 1;
        } else {
            vm.cache.release_source_tags(&vm.mem, &fin.spans);
            super::super::discard_materialized(vm, &fin.block);
        }
    }
    count
}
