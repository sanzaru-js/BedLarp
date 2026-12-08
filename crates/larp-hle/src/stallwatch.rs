//! `LARP_STALL_WATCH`: what has been waiting for long while the title still
//! makes frames.
//!
//! The GPU side's watcher (`larp_gpu::stall`) speaks when frames stop. A
//! title whose frames go on while a script waits for something that never
//! comes (an asset whose read never completes, a voice that never ends, a
//! thread that is never woken) says nothing there. With
//! `LARP_STALL_WATCH=1` (or a number of seconds from 2 to 600 in place of
//! the default 5) a thread of ours looks every period (the threshold, 5 s
//! at most) and says, at WARN:
//!
//! * the title's threads inside `WaitForSingleObject(Ex)`,
//!   `WaitForMultipleObjects` or `ReadFile` for longer than the threshold:
//!   the thread, the object, the timeout and the place in the title the
//!   call came from. A wait that times out and is made again at once from
//!   the same place for the same object counts as one wait. A place where
//!   threads often wait long (an idle worker's) is said its first eight
//!   times, then at powers of two; every 60 s all long waits are said
//!   grouped by place;
//! * the storage requests (`modules::dstorage`) queued or running for
//!   longer than the threshold (file, offset, sizes), the status entries
//!   still pending, the commands the title enqueued and never submitted,
//!   the queues closed with status entries pending, and every failed
//!   request;
//! * the XMA voices (`modules::audio`) that are enabled and stand still;
//! * the async calls (`modules::xasync`) begun and not completed.
//!
//! Something that stays is said again when it is 2, 4, 8.. periods older,
//! and a wait that was said is said once more when it ends.
//!
//! Off (the default), the title's waits are not hooked at all, and the
//! other places pay one atomic load.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// 0: not asked yet; 1: off; 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);
/// The threshold in milliseconds.
static AFTER_MS: AtomicU64 = AtomicU64::new(5000);

/// The longest period between two looks.
const PERIOD_MS: u64 = 5000;
/// All long waits are said, grouped by place, this often.
const SUMMARY_MS: u64 = 60_000;
/// A wait made again within this of one that timed out is the same wait.
const CHAIN_MS: u64 = 300;
/// A place's long waits said each time at first, then at powers of two.
const SAID_AT_FIRST: u32 = 8;

/// The threshold in seconds `LARP_STALL_WATCH` asks for; `None`: off.
fn parse(raw: Option<&str>) -> Option<u64> {
    let raw = raw?.trim().to_ascii_lowercase();
    match raw.as_str() {
        "" | "0" | "off" | "false" | "no" => None,
        "1" | "on" | "true" | "yes" => Some(5),
        n => n.parse::<u64>().ok().map(|s| s.clamp(2, 600)),
    }
}

/// Whether the watch is on. The first call reads the setting and, when on,
/// starts the thread that looks.
#[inline]
pub(crate) fn enabled() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let after = parse(std::env::var("LARP_STALL_WATCH").ok().as_deref());
        let Some(after) = after else {
            STATE.store(1, Relaxed);
            return;
        };
        AFTER_MS.store(after * 1000, Relaxed);
        now_ms();
        STATE.store(2, Relaxed);
        tracing::warn!(
            after_s = after,
            "stall watch: on (LARP_STALL_WATCH): the title's waits and file reads, storage requests, XMA voices \
             and async calls that last longer are said"
        );
        if let Err(e) = std::thread::Builder::new().name("larp stall watch".into()).spawn(watch) {
            tracing::warn!(error = %e, "stall watch: no thread to look; only failures are said");
        }
    });
    STATE.load(Relaxed) == 2
}

/// Milliseconds since the watch's clock began, never 0.
pub(crate) fn now_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// [`now_ms`] while the watch is on, else 0 (one atomic load).
#[inline]
pub(crate) fn stamp() -> u64 {
    if enabled() { now_ms() } else { 0 }
}

/// Whether something `age_ms` old is said at this look: when it has just
/// passed the threshold, and when it is 2, 4, 8.. periods past it.
pub(crate) fn due(age_ms: u64, after_ms: u64, period_ms: u64) -> bool {
    if age_ms < after_ms {
        return false;
    }
    ((age_ms - after_ms) / period_ms.max(1) + 1).is_power_of_two()
}

/// `ms` as seconds with one decimal.
pub(crate) fn secs(ms: u64) -> String {
    format!("{}.{} s", ms / 1000, ms % 1000 / 100)
}

/// What a thread of the title is inside.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Kind {
    Wait = 1,
    WaitEx = 2,
    WaitMultiple = 3,
    ReadFile = 4,
}

impl Kind {
    fn name(n: u32) -> &'static str {
        match n {
            1 => "WaitForSingleObject",
            2 => "WaitForSingleObjectEx",
            3 => "WaitForMultipleObjects",
            4 => "ReadFile",
            _ => "?",
        }
    }
}

const SLOTS: usize = 512;

/// A thread's own line: only the thread writes it (the watcher writes
/// `said` alone).
#[repr(align(64))]
struct Slot {
    thread: AtomicU32,
    kind: AtomicU32,
    object: AtomicUsize,
    /// The timeout in ms (a multiple wait: the handle count above it), or
    /// the read's length.
    arg: AtomicU64,
    caller: AtomicUsize,
    /// When the wait began ([`now_ms`]); a chain of timed-out waits keeps
    /// its first.
    since: AtomicU64,
    inside: AtomicU32,
    /// When the last call ended, and whether it timed out.
    ended: AtomicU64,
    timed_out: AtomicU32,
    /// The age in ms at which the watcher last said this wait (0: not).
    said: AtomicU64,
}

static SLOT: [Slot; SLOTS] = [const {
    Slot {
        thread: AtomicU32::new(0),
        kind: AtomicU32::new(0),
        object: AtomicUsize::new(0),
        arg: AtomicU64::new(0),
        caller: AtomicUsize::new(0),
        since: AtomicU64::new(0),
        inside: AtomicU32::new(0),
        ended: AtomicU64::new(0),
        timed_out: AtomicU32::new(0),
        said: AtomicU64::new(0),
    }
}; SLOTS];

static TAKEN: AtomicU32 = AtomicU32::new(0);
/// Calls noted, by [`Kind`].
static CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

thread_local! {
    /// This thread's slot (`u32::MAX`: none yet; `SLOTS`: none left).
    static MINE: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

fn slot() -> Option<&'static Slot> {
    let i = MINE
        .try_with(|m| {
            if m.get() == u32::MAX {
                let i = TAKEN.fetch_add(1, Relaxed).min(SLOTS as u32);
                if (i as usize) < SLOTS {
                    // SAFETY: a plain query.
                    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                    SLOT[i as usize].thread.store(id, Relaxed);
                } else if i as usize == SLOTS {
                    tracing::warn!(threads = SLOTS, "stall watch: more threads than lines; later threads are not watched");
                }
                m.set(i);
            }
            m.get()
        })
        .ok()?;
    SLOT.get(i as usize)
}

/// A call noted by [`enter`], until [`Entered::leave`].
pub(crate) struct Entered(&'static Slot);

/// Notes that this thread enters a call of `kind` on `object`, made from
/// `caller` (an address; 0: not known). Only called while the watch is on.
pub(crate) fn enter(kind: Kind, object: usize, arg: u64, caller: usize) -> Option<Entered> {
    let s = slot()?;
    let now = now_ms();
    CALLS[kind as usize].fetch_add(1, Relaxed);
    let again = s.timed_out.load(Relaxed) != 0
        && s.kind.load(Relaxed) == kind as u32
        && s.object.load(Relaxed) == object
        && s.caller.load(Relaxed) == caller
        && now.saturating_sub(s.ended.load(Relaxed)) <= CHAIN_MS;
    if !again {
        // A chain that was said and ended with a timeout ends here.
        ended(s, now, "it was not made again");
        s.since.store(0, Relaxed);
        s.kind.store(kind as u32, Relaxed);
        s.object.store(object, Relaxed);
        s.caller.store(caller, Relaxed);
        s.since.store(now, Relaxed);
    }
    s.arg.store(arg, Relaxed);
    s.inside.store(1, Relaxed);
    Some(Entered(s))
}

impl Entered {
    /// The call returned; `again`: with a result after which the title
    /// may make the same wait again (a timeout, an APC).
    pub(crate) fn leave(self, again: bool, result: u32) {
        let s = self.0;
        let now = now_ms();
        s.ended.store(now, Relaxed);
        s.timed_out.store(u32::from(again), Relaxed);
        s.inside.store(0, Relaxed);
        if !again {
            ended(s, now, &format!("result {result:#x}"));
        }
    }
}

/// Says that a wait the watcher had said is over (once: whoever takes
/// `said` says it).
fn ended(s: &Slot, now: u64, how: &str) {
    if s.said.load(Relaxed) == 0 {
        return;
    }
    if s.said.swap(0, Relaxed) == 0 {
        return;
    }
    let since = s.since.load(Relaxed);
    tracing::warn!(
        "stall watch: a long wait ended after {} ({how}): thread {} {}",
        secs(now.saturating_sub(since)),
        s.thread.load(Relaxed),
        describe(s.kind.load(Relaxed), s.object.load(Relaxed), s.arg.load(Relaxed), s.caller.load(Relaxed)),
    );
}

/// `address` as a place: an offset into the title's image where it lies
/// in it.
pub(crate) fn place(address: usize) -> String {
    if address == 0 {
        return "?".into();
    }
    match crate::runtime::main_image().and_then(|base| address.checked_sub(base)) {
        Some(offset) if offset < 0x1000_0000 => format!("title+{offset:#x}"),
        _ => format!("{address:#x}"),
    }
}

fn describe(kind: u32, object: usize, arg: u64, caller: usize) -> String {
    let from = place(caller);
    match kind {
        4 => format!("ReadFile file={object:#x} ({}) len={arg} from {from}", file_name(object)),
        3 => format!(
            "WaitForMultipleObjects first={object:#x} count={} timeout={} from {from}",
            arg >> 32,
            timeout(arg as u32)
        ),
        k => format!("{} handle={object:#x} timeout={} from {from}", Kind::name(k), timeout(arg as u32)),
    }
}

fn timeout(ms: u32) -> String {
    if ms == u32::MAX { "INFINITE".into() } else { format!("{ms} ms") }
}

/// The name of thread `id`, if it has one.
fn thread_name(id: u32) -> String {
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
    use windows_sys::Win32::System::Threading::{GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    // SAFETY: plain queries; the text is freed as documented.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id);
        if handle.is_null() {
            return String::new();
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        let ok = GetThreadDescription(handle, &mut text) >= 0 && !text.is_null();
        let name = if ok {
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
            LocalFree(text.cast());
            name
        } else {
            String::new()
        };
        CloseHandle(handle);
        name
    }
}

// The files the title opened, by handle, for the reads' lines.

const FILES_KEPT: usize = 8192;
static FILES: Mutex<Option<HashMap<usize, Box<str>>>> = Mutex::new(None);

/// Notes the path `handle` was opened with (while the watch is on).
pub(crate) fn note_file(handle: usize, path: impl FnOnce() -> String) {
    if !enabled() || handle == 0 || handle == usize::MAX {
        return;
    }
    let mut files = FILES.lock().unwrap_or_else(|e| e.into_inner());
    let files = files.get_or_insert_with(HashMap::new);
    if files.len() >= FILES_KEPT {
        files.clear();
    }
    files.insert(handle, path().into_boxed_str());
}

/// The path `handle` was opened with, if noted.
pub(crate) fn file_name(handle: usize) -> String {
    FILES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|f| f.get(&handle))
        .map_or_else(|| "?".into(), |n| n.to_string())
}

/// What the watcher keeps between looks.
struct Watcher {
    /// Per slot: the `since` of the wait already counted for its place.
    seen: Vec<u64>,
    /// Long waits counted per place.
    places: HashMap<(u32, usize), u32>,
}

fn watch() {
    let after = AFTER_MS.load(Relaxed);
    let period = after.min(PERIOD_MS);
    let mut watcher = Watcher { seen: vec![0; SLOTS], places: HashMap::new() };
    let start = Instant::now();
    let mut look = 0u64;
    loop {
        look += 1;
        let next = Duration::from_millis(look * period);
        std::thread::sleep(next.saturating_sub(start.elapsed()));
        let now = now_ms();
        let mut lines = Vec::new();
        waits(&mut watcher, now, after, period, &mut lines);
        crate::modules::dstorage::stall_report(now, after, period, &mut lines);
        crate::modules::audio::stall_report(now, after, period, &mut lines);
        crate::modules::xasync::stall_report(after, period, &mut lines);
        if (look * period) % SUMMARY_MS < period {
            summary(now, after, &mut lines);
        }
        for line in lines {
            tracing::warn!("stall watch: {line}");
        }
    }
}

/// A slot's wait as the watcher reads it: `None` if the thread is not
/// waiting or its line changed while it was read.
fn waiting(s: &Slot, now: u64) -> Option<(u64, u32, usize, u64, usize)> {
    let since = s.since.load(Relaxed);
    if since == 0 {
        return None;
    }
    let inside = s.inside.load(Relaxed) != 0;
    let chained = s.timed_out.load(Relaxed) != 0 && now.saturating_sub(s.ended.load(Relaxed)) <= CHAIN_MS;
    if !inside && !chained {
        return None;
    }
    let line = (
        since,
        s.kind.load(Relaxed),
        s.object.load(Relaxed),
        s.arg.load(Relaxed),
        s.caller.load(Relaxed),
    );
    (s.since.load(Relaxed) == since).then_some(line)
}

fn waits(w: &mut Watcher, now: u64, after: u64, period: u64, lines: &mut Vec<String>) {
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    for (i, s) in SLOT[..taken].iter().enumerate() {
        let Some((since, kind, object, arg, caller)) = waiting(s, now) else {
            // A chain that was said and whose thread went elsewhere.
            if s.said.load(Relaxed) != 0 && s.inside.load(Relaxed) == 0 {
                ended(s, now, "it was not made again");
            }
            continue;
        };
        let age = now.saturating_sub(since);
        if age < after {
            continue;
        }
        let first = w.seen[i] != since;
        if first {
            w.seen[i] = since;
            let n = w.places.entry((kind, caller)).or_insert(0);
            *n += 1;
            if *n > SAID_AT_FIRST && !n.is_power_of_two() {
                continue;
            }
        } else if s.said.load(Relaxed) == 0 || !due(age, after, period) {
            continue;
        }
        s.said.store(age.max(1), Relaxed);
        let id = s.thread.load(Relaxed);
        lines.push(format!(
            "thread {id} ({}) waits for {}: {}{}",
            thread_name(id),
            secs(age),
            describe(kind, object, arg, caller),
            match w.places.get(&(kind, caller)) {
                Some(&n) if first && n > 1 => format!(" (long wait {n} at this place)"),
                _ => String::new(),
            }
        ));
    }
}

/// Every long wait, grouped by place.
fn summary(now: u64, after: u64, lines: &mut Vec<String>) {
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    // Per place: threads, the oldest's age, its thread and object.
    let mut groups: HashMap<(u32, usize), (u32, u64, u32, usize)> = HashMap::new();
    for s in &SLOT[..taken] {
        let Some((since, kind, object, _, caller)) = waiting(s, now) else {
            continue;
        };
        let age = now.saturating_sub(since);
        if age < after {
            continue;
        }
        let g = groups.entry((kind, caller)).or_insert((0, 0, 0, 0));
        g.0 += 1;
        if age >= g.1 {
            (g.1, g.2, g.3) = (age, s.thread.load(Relaxed), object);
        }
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|&((kind, caller), _)| (kind, caller));
    let calls: Vec<String> =
        (1..CALLS.len()).map(|k| format!("{} {}", Kind::name(k as u32), CALLS[k].load(Relaxed))).collect();
    lines.push(format!(
        "summary: {} threads watched, {} places with waits over {} (calls so far: {})",
        taken,
        groups.len(),
        secs(after),
        calls.join(", ")
    ));
    for ((kind, caller), (threads, oldest, thread, object)) in groups {
        lines.push(format!(
            "summary: {} from {}: {threads} thread(s), the oldest for {} (thread {thread} ({}), object {object:#x})",
            Kind::name(kind),
            place(caller),
            secs(oldest),
            thread_name(thread),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_is_off_unless_asked_and_bounded() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("1")), Some(5));
        assert_eq!(parse(Some(" on ")), Some(5));
        assert_eq!(parse(Some("2")), Some(2));
        assert_eq!(parse(Some("30")), Some(30));
        assert_eq!(parse(Some("100000")), Some(600));
        assert_eq!(parse(Some("soon")), None);
    }

    #[test]
    fn something_that_stays_is_said_when_it_passes_the_threshold_and_at_doubling_ages() {
        let said: Vec<u64> = (0..200).map(|look| look * 5000 + 100).filter(|&age| due(age, 5000, 5000)).collect();
        assert_eq!(said, [5100, 10100, 20100, 40100, 80100, 160100, 320100, 640100]);
        assert!(!due(4999, 5000, 5000));
        assert!(due(5000, 5000, 0));
    }

    #[test]
    fn a_wait_made_again_after_a_timeout_keeps_its_beginning() {
        // No setting is read here: `enter` is only called while the watch is on.
        let first = enter(Kind::Wait, 0x1234, 16, 0x4000).expect("a line for this thread");
        let s = first.0;
        let since = s.since.load(Relaxed);
        first.leave(true, 0x102);
        let again = enter(Kind::Wait, 0x1234, 16, 0x4000).unwrap();
        assert_eq!(s.since.load(Relaxed), since);
        assert!(waiting(s, now_ms()).is_some());
        again.leave(false, 0);
        assert!(waiting(s, now_ms()).is_none());
        // Another object is another wait.
        let other = enter(Kind::Wait, 0x5678, 16, 0x4000).unwrap();
        assert_eq!(s.object.load(Relaxed), 0x5678);
        assert_eq!(waiting(s, now_ms()).map(|w| w.2), Some(0x5678));
        other.leave(false, 0);
    }

    #[test]
    fn a_long_wait_is_said_once_then_at_doubling_ages_and_when_it_ends() {
        let handle = std::thread::spawn(|| {
            let entered = enter(Kind::WaitEx, 0x42, u64::from(u32::MAX), 0).unwrap();
            let s = entered.0;
            let began = s.since.load(Relaxed);
            let i = SLOT.iter().position(|x| std::ptr::eq(x, s)).unwrap();
            let mut w = Watcher { seen: vec![0; SLOTS], places: HashMap::new() };
            let mut lines = Vec::new();
            let only = |lines: &Vec<String>| lines.iter().filter(|l| l.contains("handle=0x42 ")).count();
            // Not yet long.
            waits(&mut w, began + 4000, 5000, 5000, &mut lines);
            assert_eq!(only(&lines), 0, "{lines:?}");
            // Past the threshold: said.
            waits(&mut w, began + 6000, 5000, 5000, &mut lines);
            assert_eq!(only(&lines), 1, "{lines:?}");
            assert_ne!(s.said.load(Relaxed), 0);
            assert_eq!(w.seen[i], began);
            // The next look, 5 s later: due again (two periods).
            waits(&mut w, began + 11000, 5000, 5000, &mut lines);
            assert_eq!(only(&lines), 2, "{lines:?}");
            // And not the look after that.
            waits(&mut w, began + 16000, 5000, 5000, &mut lines);
            assert_eq!(only(&lines), 2, "{lines:?}");
            entered.leave(false, 0);
            assert_eq!(s.said.load(Relaxed), 0);
        });
        handle.join().unwrap();
    }

    #[test]
    fn places_in_the_title_are_named_by_offset() {
        assert_eq!(place(0), "?");
        assert_eq!(secs(12_345), "12.3 s");
        assert_eq!(timeout(u32::MAX), "INFINITE");
    }
}
