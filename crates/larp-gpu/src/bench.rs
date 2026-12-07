// SPDX-License-Identifier: GPL-3.0-or-later
//! The benchmark's measurement (`larp_hle::bench`, `LARP_BENCH`): while a
//! measured step runs, the time between each presented title frame and the
//! one before it (taken where the frame line counts a frame, `host`'s
//! `Meter::frame`), the time submissions waited for the GPU (the frame
//! line's "ms on the GPU"), and with `LARP_CARD_TIMES` the card's own time
//! on its two queues (`cardzones::report`, once a second). Off, each place
//! costs one relaxed load.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

static ON: AtomicBool = AtomicBool::new(false);
/// Microseconds between presents while on.
static TIMES: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// Microseconds submissions waited for the GPU while on.
static WAITED_US: AtomicU64 = AtomicU64::new(0);
/// With `LARP_CARD_TIMES`: the card's graphics queue and compute queue
/// milliseconds, and the frames they were over, from the reports while on.
static CARD: Mutex<[f64; 3]> = Mutex::new([0.0; 3]);
static STARTED: Mutex<Option<Instant>> = Mutex::new(None);
/// With `LARP_CARD_PASSES`: the card's milliseconds by the title's PIX
/// events (times frames) from the reports while on, of all measured
/// stretches of the run, and their frames.
static PASSES: Mutex<(Vec<(String, f64)>, f64)> = Mutex::new((Vec::new(), 0.0));

/// What one measured stretch gave.
#[derive(Clone, Debug, Default)]
pub struct Measured {
    pub elapsed: Duration,
    /// Microseconds between presents, sorted.
    pub times_us: Vec<u32>,
    /// Milliseconds waited for the GPU, all frames together.
    pub waited_ms: f64,
    /// The card's milliseconds (graphics queue, compute queue) and the
    /// frames of the reports they come from (`LARP_CARD_TIMES`).
    pub card: Option<(f64, f64, f64)>,
}

impl Measured {
    pub fn frames(&self) -> usize {
        self.times_us.len()
    }

    /// Title frames a second.
    pub fn fps(&self) -> f64 {
        let s = self.elapsed.as_secs_f64();
        if s > 0.0 { self.frames() as f64 / s } else { 0.0 }
    }

    /// The mean time between presents, ms.
    pub fn mean_ms(&self) -> f64 {
        let n = self.frames();
        if n == 0 { 0.0 } else { self.times_us.iter().map(|&t| u64::from(t)).sum::<u64>() as f64 / n as f64 / 1e3 }
    }

    /// The time between presents at `share` (0 to 1) of the sorted times, ms.
    pub fn at_ms(&self, share: f64) -> f64 {
        let t = &self.times_us;
        if t.is_empty() {
            return 0.0;
        }
        f64::from(t[((t.len() - 1) as f64 * share.clamp(0.0, 1.0)).round() as usize]) / 1e3
    }

    /// Milliseconds a frame waited for the GPU.
    pub fn gpu_ms(&self) -> f64 {
        let n = self.frames();
        if n == 0 { 0.0 } else { self.waited_ms / n as f64 }
    }
}

/// Starts a measured stretch (the one before, if any, is dropped).
pub fn start() {
    lock(&TIMES).clear();
    *lock(&CARD) = [0.0; 3];
    WAITED_US.store(0, Relaxed);
    *lock(&STARTED) = Some(Instant::now());
    ON.store(true, Relaxed);
}

/// Ends the measured stretch and gives what it measured.
pub fn stop() -> Measured {
    ON.store(false, Relaxed);
    let elapsed = lock(&STARTED).take().map(|s| s.elapsed()).unwrap_or_default();
    let mut times_us = std::mem::take(&mut *lock(&TIMES));
    times_us.sort_unstable();
    let card = *lock(&CARD);
    Measured {
        elapsed,
        times_us,
        waited_ms: WAITED_US.swap(0, Relaxed) as f64 / 1e3,
        card: (card[2] > 0.0).then_some((card[0], card[1], card[2])),
    }
}

/// A presented title frame, `us` after the one before.
#[inline]
pub(crate) fn frame(us: u32) {
    if ON.load(Relaxed) {
        lock(&TIMES).push(us);
    }
}

/// A report of the card's time by the title's PIX events
/// (`LARP_CARD_PASSES`): ms a frame by event path, over `frames` frames.
pub(crate) fn passes(by_event: &[(String, f64)], frames: f64) {
    if ON.load(Relaxed) {
        let mut p = lock(&PASSES);
        p.1 += frames;
        for (name, ms) in by_event {
            match p.0.iter_mut().find(|(n, _)| n == name) {
                Some(sum) => sum.1 += ms * frames,
                None => p.0.push((name.clone(), ms * frames)),
            }
        }
    }
}

/// The heaviest `count` events of all measured stretches so far, as
/// "path ms" a frame with what is nested in them, and the frames they are
/// over; `None` without `LARP_CARD_PASSES` or a report while measuring.
pub fn passes_summary(count: usize) -> Option<(String, f64)> {
    let p = lock(&PASSES);
    if p.1 <= 0.0 {
        return None;
    }
    let mut all: Vec<(&str, f64)> = p.0.iter().map(|(n, ms)| (n.as_str(), ms / p.1)).collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    let text: Vec<String> = all.iter().take(count).map(|(n, ms)| format!("{n} {ms:.2}")).collect();
    Some((text.join("; "), p.1))
}

/// Submissions waited `us` for the GPU.
#[inline]
pub(crate) fn gpu_waited(us: u64) {
    if ON.load(Relaxed) {
        WAITED_US.fetch_add(us, Relaxed);
    }
}

/// A report of the card's time (`LARP_CARD_TIMES`): ms a frame on the
/// graphics and compute queues, over `frames` frames.
pub(crate) fn card(graphics_ms: f64, compute_ms: f64, frames: f64) {
    if ON.load(Relaxed) {
        let mut c = lock(&CARD);
        c[0] += graphics_ms * frames;
        c[1] += compute_ms * frames;
        c[2] += frames;
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
