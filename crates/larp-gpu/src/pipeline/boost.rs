//! The pipeline workers' priority while a draw waits for a pipeline.
//!
//! The workers run below normal (lowest for the rest after a `drawn` hold)
//! so that the title's own threads (loading, recording) are never made to
//! wait for a compile. A draw or dispatch whose pipeline is not made waits
//! for a worker, though, and with the CPU full of the title's threads a
//! worker below them gets little of it. `raise_maker` (`super::make`) raises
//! the one worker that took the asked pipeline at the lowest priority; this
//! raises every worker to normal while any draw waits ([`waiting_for_pipeline`]):
//! the pipeline waited for may be in a below-normal worker's hands, or queued
//! behind what the workers make now. Each worker goes back to its own
//! priority before the first pipeline it takes once no draw waits. The
//! pipelines made are the same ones, so is the picture: only when they are
//! done differs. `LARP_COMPILE_BOOST=0` turns it off.
//!
//! Ported from ByBogdy/victory-bogdy 58b24c9 (GPL-3.0; `BOGDY_COMPILE_BOOST`,
//! `crates/bogdy-gpu/src/pipeline/boost.rs`, Bogdy's own idea: in one of its
//! sessions 10 pipelines took 2.5-9.0 s each in the driver and a draw waited
//! 0.25-2.7 s for eleven of them). Here the workers' handles are the ones
//! `super::make` already keeps for `raise_maker`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::System::Threading::{
    THREAD_PRIORITY, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL,
};

/// Whether waiting draws raise the workers (on unless `LARP_COMPILE_BOOST=0`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_COMPILE_BOOST").map_or(true, |v| !matches!(v.trim(), "0" | "off")))
}

/// The priority a worker runs at: normal while a draw waits (`boosted`),
/// else lowest for the rest after a `drawn` hold (`low`), else below normal.
pub(super) fn priority(boosted: bool, low: bool) -> THREAD_PRIORITY {
    if boosted {
        THREAD_PRIORITY_NORMAL
    } else if low {
        THREAD_PRIORITY_LOWEST
    } else {
        THREAD_PRIORITY_BELOW_NORMAL
    }
}

/// Draws waiting for a pipeline now.
static WAITING: AtomicU32 = AtomicU32::new(0);

/// Whether a draw waits for a pipeline now and boosting is on.
pub(super) fn boosted() -> bool {
    on() && WAITING.load(Ordering::Relaxed) > 0
}

/// While it lives, its thread is a draw waiting for a pipeline: the workers
/// are at normal priority ([`boosted`]).
pub(super) struct Waiting(bool);

/// A draw starts waiting for a pipeline a worker makes; the workers are
/// raised if it is the first.
pub(super) fn waiting_for_pipeline() -> Waiting {
    if !on() {
        return Waiting(false);
    }
    if WAITING.fetch_add(1, Ordering::AcqRel) == 0 {
        super::make::raise_workers();
    }
    Waiting(true)
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if self.0 {
            WAITING.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_choose_normal_only_when_boosted() {
        assert_eq!(priority(false, true), THREAD_PRIORITY_LOWEST);
        assert_eq!(priority(false, false), THREAD_PRIORITY_BELOW_NORMAL);
        assert_eq!(priority(true, true), THREAD_PRIORITY_NORMAL);
        assert_eq!(priority(true, false), THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn should_count_the_waiting_draws() {
        if !on() {
            return;
        }
        let was = WAITING.load(Ordering::Relaxed);
        let a = waiting_for_pipeline();
        let b = waiting_for_pipeline();
        assert!(boosted());
        drop(a);
        assert!(boosted());
        drop(b);
        assert_eq!(WAITING.load(Ordering::Relaxed), was);
    }
}
