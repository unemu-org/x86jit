//! Degraded second-writer quiescence (spec.md §10).
use super::{Memory, FENCED_STORES};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Weak};

const OUTSIDE: u8 = 0;
const INSIDE: u8 = 1;
const REQUESTED: u8 = 2;
const OBSERVE: u8 = 3;
const DISABLED: u8 = 4;

pub(crate) struct State {
    phase: AtomicU8,
    word: Arc<std::sync::atomic::AtomicU64>,
}

impl State {
    pub(crate) fn new(word: &Arc<std::sync::atomic::AtomicU64>) -> Arc<Self> {
        Arc::new(Self {
            phase: AtomicU8::new(DISABLED),
            word: word.clone(),
        })
    }

    #[inline(always)]
    pub(crate) fn tracking(&self) -> bool {
        self.phase.load(Ordering::Relaxed) != DISABLED
    }

    #[inline(always)]
    fn inside(&self, memory: &Memory) {
        // A switcher may mark an idle vCPU OBSERVE concurrently with this store.
        // Overwriting it is safe: the subsequent SC bit read precedes all stores.
        self.phase.store(INSIDE, Ordering::SeqCst);
        if memory.watch.count.load(Ordering::SeqCst) & FENCED_STORES != 0 {
            self.phase.store(DISABLED, Ordering::Release);
        }
    }

    #[inline(always)]
    fn outside(&self) -> bool {
        if self.phase.load(Ordering::Relaxed) == DISABLED {
            return false;
        }
        // spec.md §10: the switcher acquires this Release publication, or a
        // later phase publication (including INSIDE on callback reentry), so
        // it acquires all preceding stores. A separate fence is redundant. Entry
        // publishes INSIDE SC before re-reading the bit SC: it cannot both miss
        // the switch and escape its SC scan. DISABLED is also published Release.
        self.phase.store(OUTSIDE, Ordering::SeqCst);
        true
    }
}

impl Memory {
    pub(crate) fn register_execution(&self, state: &Arc<State>) {
        if self.source_barrier.mode != crate::SourceBarrierMode::Degraded {
            return;
        }
        let _outside = outside();
        let mut states = self.writer_admission.lock().unwrap();
        states.retain(|state| state.strong_count() != 0);
        if !states.is_empty() {
            self.force_machine_store_fences_locked(&states);
        }
        state.phase.store(
            if self.machine_stores_need_fence() {
                OBSERVE
            } else {
                OUTSIDE
            },
            Ordering::Relaxed,
        );
        states.push(Arc::downgrade(state));
    }

    pub(super) fn force_machine_store_fences(&self) {
        if self.source_barrier.mode == crate::SourceBarrierMode::Degraded {
            let _outside = outside();
            let states = self.writer_admission.lock().unwrap();
            self.force_machine_store_fences_locked(&states);
        }
    }

    fn force_machine_store_fences_locked(&self, states: &[Weak<State>]) {
        if self.watch.count.fetch_or(FENCED_STORES, Ordering::SeqCst) & FENCED_STORES != 0 {
            return;
        }
        let states: Vec<_> = states.iter().filter_map(Weak::upgrade).collect();
        for state in &states {
            loop {
                match state.phase.compare_exchange(
                    OUTSIDE,
                    OBSERVE,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) | Err(DISABLED | OBSERVE) => break,
                    Err(INSIDE) => {
                        if state
                            .phase
                            .compare_exchange(INSIDE, REQUESTED, Ordering::SeqCst, Ordering::SeqCst)
                            .is_ok()
                        {
                            // One atomic wakeup, separate from the explicit-request bit.
                            state.word.fetch_or(
                                crate::vm::EXIT_REQUESTED | crate::vm::WRITER_ADMISSION_EXIT,
                                Ordering::Release,
                            );
                            break;
                        }
                    }
                    Err(other) => unreachable!("invalid admission phase: {other}"),
                }
            }
        }
        // Wake every active vCPU before waiting for any acknowledgement.
        for state in states {
            while state.phase.load(Ordering::Acquire) == REQUESTED {
                std::thread::yield_now();
            }
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn enter_execution<'a>(&'a self, state: &'a State) -> Option<Execution<'a>> {
        // Non-Degraded memories and acknowledged switches cost one relaxed load.
        if state.phase.load(Ordering::Relaxed) == DISABLED {
            return None;
        }
        Some(self.enter_tracked_execution(state))
    }

    #[inline(always)]
    pub(crate) fn enter_tracked_execution<'a>(&'a self, state: &'a State) -> Execution<'a> {
        state.inside(self);
        let current = Current {
            state,
            memory: self,
        };
        let slot = CURRENT.with(|slot| {
            // Every user callback leaves admission before a nested run. Keeping
            // a parent here would hide an unguarded callback and its deadlock.
            debug_assert!(
                slot.get().is_none(),
                "nested execution must publish outside"
            );
            slot.set(Some(current));
            slot as *const Cell<Option<Current>>
        });
        Execution {
            current,
            slot,
            lifetime: std::marker::PhantomData,
        }
    }
}

#[derive(Clone, Copy)]
struct Current {
    state: *const State,
    memory: *const Memory,
}
thread_local! {
    static CURRENT: Cell<Option<Current>> = const { Cell::new(None) };
}

pub(crate) struct Execution<'a> {
    current: Current,
    slot: *const Cell<Option<Current>>,
    lifetime: std::marker::PhantomData<(&'a State, &'a Memory)>,
}
impl Drop for Execution<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: the execution guard borrows both objects; callbacks have returned.
        unsafe { (&*self.current.state).outside() };
        // SAFETY: this non-Send guard stays on the thread that owns the TLS
        // cell, which has no destructor and remains allocated through guard drop.
        unsafe { (&*self.slot).set(None) };
    }
}

pub(crate) struct Outside(Option<Current>);
/// Call before invoking embedder code, including callbacks made inside a block.
/// Clearing the TLS slot makes nested runs and nested callbacks independent.
#[inline(always)]
pub(crate) fn outside() -> Outside {
    let current = CURRENT.with(|slot| slot.take());
    if let Some(current) = current {
        // SAFETY: CURRENT is installed only for the lifetime of Execution.
        if unsafe { (&*current.state).outside() } {
            return Outside(Some(current));
        }
    }
    Outside(None)
}
impl Drop for Outside {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(current) = self.0 {
            // SAFETY: this callback's Execution remains live until it returns.
            unsafe {
                if (&*current.state).phase.load(Ordering::Relaxed) != DISABLED {
                    (&*current.state).inside(&*current.memory);
                }
            };
            CURRENT.with(|slot| slot.set(Some(current)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_barrier_never_tracks_execution_or_forces_stores() {
        let vm = crate::with_barrier_success(|| crate::Vm::new(crate::VmConfig::flat(0x6000)));
        let word = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let state = State::new(&word);
        vm.mem.register_execution(&state);
        vm.mem.force_machine_store_fences();
        assert!(vm.mem.enter_execution(&state).is_none());
        assert!(!vm.mem.machine_stores_need_fence());
        assert_eq!(word.load(Ordering::Relaxed), 0);
        assert!(vm.mem.writer_admission.lock().unwrap().is_empty());
    }
}
