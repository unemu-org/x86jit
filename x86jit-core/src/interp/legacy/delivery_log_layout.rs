use super::*;
use std::mem::size_of;

// Outcome and Progress as they were before the delivery log (spec.md
// §17.10, Delivery log): the same fields, without its markers.
#[allow(dead_code)]
struct OutcomeBefore {
    exit: Option<Exit>,
    retired: bool,
    context_changed: bool,
    translations_invalidated: bool,
    arm_sti: bool,
    arm_ss: u8,
    suppress_debug: bool,
    preserve_rf: bool,
}
#[allow(dead_code)]
struct ProgressBefore {
    sti_shadow: bool,
    ss_shadow: u8,
    steps: u64,
    retired: u64,
    outcome: Option<Result<OutcomeBefore, Exit>>,
}

// Each instruction returns an Outcome and each unit a Progress. The log's
// one flag fills padding in Outcome, and Progress carries nothing for it,
// so neither return grows while the log is off.
#[test]
fn the_delivery_log_markers_fit_the_existing_layout() {
    assert_eq!(size_of::<Outcome>(), size_of::<OutcomeBefore>());
    assert_eq!(
        size_of::<Result<Outcome, Exit>>(),
        size_of::<Result<OutcomeBefore, Exit>>()
    );
    assert_eq!(size_of::<Progress>(), size_of::<ProgressBefore>());
}
