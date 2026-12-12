//! `LARP_BOGDY_STATS=1` (off by default): every 5 s an info line on what the
//! ports from victory-bogdy V1.5 (b2558ce, GPL-3.0) act on, to measure them in
//! a release build: the card's memory against its target (`crate::mips`'
//! trim), the kept mip textures dropped for the budget, and the heaps of
//! placed buffers made and released (`crate::heaps`' hold). Counting only.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Kept textures dropped by the budget's trim, and their bytes.
pub(crate) const BUDGET_DROPS: usize = 0;
pub(crate) const BUDGET_DROPPED_BYTES: usize = 1;
/// Every kept texture dropped (the budget's trim and the kept ceiling).
pub(crate) const ALL_DROPS: usize = 2;
/// Smooth trims ended by the per-frame cap, and by a recently kept texture.
pub(crate) const TRIM_CAPPED: usize = 3;
pub(crate) const TRIM_YOUNG: usize = 4;
/// Looks at the card's memory, those of them with the trim on.
const LOOKS: usize = 5;
const LOOKS_TRIMMING: usize = 6;
/// Changes of a mip handle answered from a kept texture, from a shown one, and not found (made anew).
pub(crate) const FOUND_KEPT: usize = 7;
pub(crate) const FOUND_SHOWN: usize = 8;
pub(crate) const NOT_FOUND: usize = 9;
const COUNTS: usize = 10;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// The last look's use, target and reserve, in MB; the most use seen in the window.
static LAST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_BOGDY_STATS").is_ok_and(|v| matches!(v.trim(), "1" | "on")))
}

pub(crate) fn count(what: usize, n: u64) {
    if on() {
        COUNT[what].fetch_add(n, Relaxed);
    }
}

/// A look of `crate::mips`' trim at the card's memory.
pub(crate) fn trim_look(used: u64, target: u64, reserve: u64, trimming: bool) {
    if !on() {
        return;
    }
    COUNT[LOOKS].fetch_add(1, Relaxed);
    if trimming {
        COUNT[LOOKS_TRIMMING].fetch_add(1, Relaxed);
    }
    LAST[0].store(used >> 20, Relaxed);
    LAST[1].store(target >> 20, Relaxed);
    LAST[2].store(reserve >> 20, Relaxed);
    LAST[3].fetch_max(used >> 20, Relaxed);
}

/// Called about once a second (`crate::host`); a line every 5.
pub(crate) fn second() {
    if !on() {
        return;
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if CALLS.fetch_add(1, Relaxed) % 5 != 4 {
        return;
    }
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let [placed, given, _lost, live, released] = crate::heaps::counts();
    static HEAPS_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let made = live + released;
    let made_now = made - HEAPS_SEEN[0].swap(made, Relaxed);
    let released_now = released - HEAPS_SEEN[1].swap(released, Relaxed);
    let tex = crate::texheap::bytes().map_or(String::from("none"), |[heaps, taken]| {
        format!("{} MB, {} MB free", heaps >> 20, heaps.saturating_sub(taken) >> 20)
    });
    tracing::info!(
        "bogdy stats (5 s): card use {} MB (most {}), target {} MB, reserve {} MB, trim on in {} of {} looks; kept mip \
         textures {} MB, dropped {} ({} for the budget, {} MB), changes answered from a kept one {}, a shown one {}, not found {}, smooth trim stopped by the frame cap {} and by a recent \
         keep {}; textures' heaps {tex}; placed-buffer heaps live {live}, made {made_now}, released {released_now} \
         (buffers placed {placed}, given back {given})",
        LAST[0].load(Relaxed),
        LAST[3].swap(0, Relaxed),
        LAST[1].load(Relaxed),
        LAST[2].load(Relaxed),
        c[LOOKS_TRIMMING],
        c[LOOKS],
        crate::mips::kept_bytes() >> 20,
        c[ALL_DROPS],
        c[BUDGET_DROPS],
        c[BUDGET_DROPPED_BYTES] >> 20,
        c[FOUND_KEPT],
        c[FOUND_SHOWN],
        c[NOT_FOUND],
        c[TRIM_CAPPED],
        c[TRIM_YOUNG],
    );
}
