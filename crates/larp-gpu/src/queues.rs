//! The host's two queues. The title has one graphics queue and four
//! compute queues, ordered against each other only by its own fences (its
//! value waits and bottom-of-pipe writes, and its queue fences). Its
//! graphics queue's submissions run on host queue [`GRAPHICS`], those of
//! its compute queues on [`COMPUTE`], one host queue for the four, in the
//! order they are submitted.
//!
//! The copies into buffers in the card's memory that a title event says
//! are final and that no list still to run depends on as they were (the
//! fed graphics heap, buffer objects, taken buffers, the pieces' bytes)
//! go to the copy queue (`crate::host::Host::copy_send`, `pieces_send`);
//! every submission's
//! queue goes behind its fence, and neither host queue waits for the other
//! on their account. Everything else of the layer's own that goes to the
//! card ahead of a submission's lists (the readback objects' bytes,
//! textures, the sends to copies in the card's memory, the card copies
//! between host copies) goes to [`GRAPHICS`],
//! whichever queue the lists run on: those sends are numbered and ordered
//! on one queue (`crate::shadow`'s notes on the relay, `QUEUE_ORDER` in `crate::host`),
//! and the relay's fetch of card copies' pieces is ordered among them
//! there. A submission's lists run on its own host queue with their
//! preludes (the fills on the card), the copies behind them and the compare
//! of copies in the card's memory.
//!
//! The two queues are ordered against each other by host fence waits
//! (`ID3D12CommandQueue::Wait` on the other queue's fence, at a value
//! already signalled), each placed by `crate::host::Host::order`, only
//! where something asks ([`WHY_TITLE`] to [`WHY_FETCH`]), the same way
//! round for both queues where the reason is what both lists touch:
//! - a value wait of the title's that a flight's bottom-of-pipe write
//!   meets;
//! - a title list with a wait for earlier work: behind everything sent to
//!   the other queue before it;
//! - a texture or a range of a host copy both touch, one writing it, or
//!   what the layer's copies on the card, its compare or its fills read
//!   and the other writes, or two compares;
//! - a texture a submission does not write that the layer's copy of a
//!   texture read back takes to the copy layout and back: behind a flight
//!   of the other queue that names it, and, as a flight may read it
//!   through a view picked from a heap (not tracked), behind every flight
//!   of the other queue unless the newest names it (`crate::host`
//!   `untold`);
//! - the other way round, a flight of the other queue whose copy back
//!   takes a texture to the copy layout and back, which the submission
//!   does not name and may reach through a view picked from a heap: behind
//!   the whole flight, where the title's waits put the submission behind a
//!   mark inside it (the copy back follows the flight's marks) or the
//!   flight does not write the texture (`crate::host` `bracketed`). The
//!   layout changes the title's barriers state order nothing here: they
//!   stand where they stand on the console (`crate::barriers`), and the
//!   title orders them by its fences;
//! - the layer's sends to the graphics queue: one goes behind every
//!   compute flight the card may still run (what their shaders read
//!   through views picked from a heap is not tracked); compute lists go
//!   behind every send before them (the graphics queue's fence is
//!   signalled behind a submission's sends), so a compute submission with
//!   sends of its own goes behind everything sent to the graphics queue
//!   before it;
//! - the relay's fetch of card copies' pieces (on the graphics queue,
//!   behind every compute flight sent before it): compute lists sent after
//!   it go behind it, so that it never reads a piece a later flight is
//!   writing.
//!
//! Settles and the title's fence waits order the queues on the CPU: what
//! they wait for has run.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_STATES, ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12Resource,
};

/// The host queue of the title's graphics queue, of the layer's own sends,
/// presents and synchronous submissions.
pub(crate) const GRAPHICS: usize = 0;
/// The host queue of the title's compute queues.
pub(crate) const COMPUTE: usize = 1;

/// The type of host queue [`COMPUTE`]. By default a second direct queue,
/// which takes the host lists as they are made (all direct) and every
/// resource state the layer moves textures to; AMD runs it on the same 3D
/// engine as the graphics queue. With [`async_compute`] a compute queue
/// (`D3D12_COMMAND_LIST_TYPE_COMPUTE`), which the card runs beside the 3D
/// engine: the title's compute lists are then recorded into host lists of
/// that type ([`compute_lists_now`]), with their preludes, lists behind and
/// the compare of card copies of that type too, and nothing graphics-only
/// recorded into them (each place checks [`on_compute`]; what cannot be
/// left out is [`refused`], which sends the title's compute lists back to
/// direct lists on the graphics queue from there on). The waits between the
/// queues are fence waits, which a compute queue takes as they are.
pub(crate) fn compute_type() -> D3D12_COMMAND_LIST_TYPE {
    if async_compute() { D3D12_COMMAND_LIST_TYPE_COMPUTE } else { D3D12_COMMAND_LIST_TYPE_DIRECT }
}

/// `LARP_ASYNC_COMPUTE=1`: host queue [`COMPUTE`] is a compute queue
/// ([`compute_type`]). Only with flights sent ahead (`crate::host::late`:
/// without them every submission runs on the graphics queue) and two host
/// queues (not [`one`]).
pub(crate) fn async_compute() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("LARP_ASYNC_COMPUTE").is_some_and(|v| v == "1");
        let on = asked && !one() && crate::host::late();
        if on {
            tracing::info!(
                "async compute: on (LARP_ASYNC_COMPUTE=1): the title's compute queues' submissions run on a D3D12 \
                 compute queue beside the graphics queue"
            );
        } else if asked {
            tracing::info!(
                "async compute: asked (LARP_ASYNC_COMPUTE=1) but off: it needs two host queues (no LARP_ONE_QUEUE) \
                 and flights sent ahead (no LARP_GPU_TIMING)"
            );
        }
        on
    })
}

/// `LARP_FEWER_LISTS=1`: a submission sent ahead (`crate::host::late`)
/// leaves out the title's host lists that hold nothing for the card
/// (`crate::host::HostList::card_empty`: no command of the title's that may
/// record work for it, only state set and bottom-of-pipe writes). The
/// title's lists are cut into host lists at their value waits and at their
/// writes a value wait has named (`crate::list`), and the part after the
/// title's last such write, or a part that holds the write alone, is often
/// one of them. Each list the card runs costs it the time from one list to
/// the next (LARP_CARD_TIMES: "between lists: lists of one submission");
/// a group a list ends at a write still gets its signal, with no
/// `ExecuteCommandLists` if all its lists were left out. Off by default.
pub(crate) fn fewer_lists() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = fewer_lists_on(GRAPHICS) || fewer_lists_on(COMPUTE);
        tracing::info!(
            on,
            graphics = fewer_lists_on(GRAPHICS),
            compute = fewer_lists_on(COMPUTE),
            "host lists: the title's host lists with nothing for the card are left out (LARP_FEWER_LISTS)"
        );
        on
    })
}

/// [`fewer_lists`] for the submissions of host queue `queue`:
/// `LARP_FEWER_LISTS=1` is both queues, `graphics` and `compute` one of
/// them. (To find by eye which queue's lists a picture that changes with
/// the switch needs: the player's clothes were seen black with it on.)
pub(crate) fn fewer_lists_on(queue: usize) -> bool {
    static ON: std::sync::OnceLock<[bool; 2]> = std::sync::OnceLock::new();
    ON.get_or_init(|| match std::env::var("LARP_FEWER_LISTS").as_deref() {
        Ok("1") => [true, true],
        Ok("graphics") => [true, false],
        Ok("compute") => [false, true],
        _ => [false, false],
    })[queue]
}

/// Whether the title's host lists are looked at for [`title_list`]: with
/// [`fewer_lists`], or to count them (`LARP_CARD_TIMES`).
pub(crate) fn count_lists() -> bool {
    fewer_lists() || crate::cardzones::times()
}

/// Since the last report ([`lists_report`]): the title's host lists a
/// submission sent ahead took; of them, those with nothing for the card
/// (left out with [`fewer_lists`]); per host queue, groups of a submission
/// ended at a bottom-of-pipe write before its last (each an
/// `ExecuteCommandLists` and a signal), and of them those with no list of
/// their own (a signal alone).
static LISTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission sent ahead took a title host list; `empty`: one with
/// nothing for the card. Counted where [`count_lists`].
pub(crate) fn title_list(empty: bool) {
    if count_lists() {
        LISTS[0].fetch_add(1, Relaxed);
        if empty {
            LISTS[1].fetch_add(1, Relaxed);
        }
    }
}

/// A submission sent ahead to host queue `queue` closed a group at a
/// bottom-of-pipe write before its last; `sent`: with lists of its own (an
/// `ExecuteCommandLists`), else a signal alone.
pub(crate) fn group(queue: usize, sent: bool) {
    if count_lists() {
        LISTS[2 + queue].fetch_add(1, Relaxed);
        if !sent {
            LISTS[4 + queue].fetch_add(1, Relaxed);
        }
    }
}

/// With `LARP_CARD_TIMES`, behind the card's time by what ran: the title's
/// host lists per frame and what [`fewer_lists`] does or would leave out.
pub(crate) fn lists_report(frames: f64) {
    let n = LISTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "host lists (LARP_CARD_TIMES), per frame over {frames:.0} frames: the title's host lists in submissions sent \
         ahead {:.1}, of them with nothing for the card {:.1} ({} with LARP_FEWER_LISTS=1); groups ended at a \
         bottom-of-pipe write before a submission's last (an ExecuteCommandLists and a signal each), graphics \
         queue {:.1}, compute queue {:.1}, of them with no list of their own (a signal alone) {:.1} and {:.1}",
        n[0],
        n[1],
        if fewer_lists() { "left out" } else { "would be left out" },
        n[2],
        n[3],
        n[4],
        n[5],
    );
}

/// Async compute was turned off for the lists made from here on: a list on
/// the compute queue needed a graphics-only command ([`refused`]).
static OFF: AtomicBool = AtomicBool::new(false);

/// Whether a title compute list's host list made now is of the compute
/// queue's type ([`async_compute`], not turned off by [`refused`]).
pub(crate) fn compute_lists_now() -> bool {
    async_compute() && !OFF.load(Relaxed)
}

/// Whether host list `list` is a compute list (one for the real compute
/// queue, [`async_compute`]): nothing graphics-only may be recorded into
/// it. Always false without async compute (no call into D3D12 then).
pub(crate) fn on_compute(list: &ID3D12CommandList) -> bool {
    // SAFETY: a plain query of a live list.
    async_compute() && unsafe { list.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE
}

/// What [`refused`] left out, by kind (said once each).
static REFUSED_KINDS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

/// A command the layer would record into a compute list (`what`) is
/// graphics-only (or not known to be valid on a compute queue): the caller
/// leaves it out, which keeps the list valid. As the list may then not do
/// all it should, async compute is off for the title's lists made from
/// here on: they are direct lists again and their submissions run on the
/// graphics queue ([`execute_title`]). Said once per kind; counted.
pub(crate) fn refused(what: &'static str) {
    COUNTS_ASYNC[REFUSED].fetch_add(1, Relaxed);
    let first = {
        let mut kinds = REFUSED_KINDS.lock().unwrap_or_else(|e| e.into_inner());
        let first = !kinds.contains(&what);
        if first {
            kinds.push(what);
        }
        first
    };
    if first {
        tracing::warn!(
            what,
            "async compute: a list on the compute queue needed a graphics-only command, left out (said once per kind)"
        );
    }
    if !OFF.swap(true, Relaxed) {
        tracing::warn!(
            what,
            "async compute: turned off from here on; the title's compute lists are direct lists on the graphics \
             queue again (the lists already recorded run where they were made for)"
        );
    }
}

/// [`on_compute`], and if so the command `what` is [`refused`]: `true`
/// tells the caller to leave the command out.
pub(crate) fn refuse_on(list: &ID3D12CommandList, what: &'static str) -> bool {
    let compute = on_compute(list);
    if compute {
        refused(what);
    }
    compute
}

/// [`refuse_on`] for a host list of the title's lists, by its type.
pub(crate) fn refuse_host(list: &crate::host::HostList, what: &'static str) -> bool {
    let compute = list.compute();
    if compute {
        refused(what);
    }
    compute
}

/// Whether `resource` may be copied on a compute list: not a depth-stencil
/// texture nor a multisampled one (D3D12 copies those on direct lists).
pub(crate) fn copies_on_compute(resource: &ID3D12Resource) -> bool {
    // SAFETY: a plain query of a live resource.
    let desc = unsafe { resource.GetDesc() };
    desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        || (desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 == 0 && desc.SampleDesc.Count <= 1)
}

/// A copy between `resources` (texture or buffer) about to be recorded
/// into `list`: `true` if it must be left out, as `list` is a compute list
/// and one of them is not copied there ([`copies_on_compute`], [`refused`]).
pub(crate) fn refuse_copy(list: &ID3D12CommandList, resources: &[Option<&ID3D12Resource>]) -> bool {
    if !on_compute(list) {
        return false;
    }
    if resources.iter().flatten().all(|r| copies_on_compute(r)) {
        return false;
    }
    refused("a copy of a depth-stencil or multisampled texture");
    true
}

/// The legacy resource states a compute list may name (D3D12's compute
/// queue): constant buffers, unordered access, non-pixel shader reads,
/// indirect arguments (and predication), copies, acceleration structures.
const COMPUTE_STATES: i32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;
/// Pixel shader reads, on a compute list the non-pixel shader reads.
const PIXEL_READ: i32 = 0x80;
/// Index buffer reads: a buffer's, dropped on a compute list.
const INDEX_READ: i32 = 0x2;

/// A legacy state `state` as a compute list may name it: graphics-only
/// reads go (pixel shader reads become non-pixel ones, index reads go);
/// `None` for a state no compute list holds (targets, depth, resolves,
/// stream output, shading rate, video).
fn compute_state(state: i32) -> Option<i32> {
    let mut s = state;
    if s & PIXEL_READ != 0 {
        s = (s & !PIXEL_READ) | 0x40;
    }
    s &= !INDEX_READ;
    (s & !COMPUTE_STATES == 0).then_some(s)
}

/// Whether a compute list names a transition between legacy states
/// `before` and `after` ([`compute_state`]).
pub(crate) fn compute_states(before: i32, after: i32) -> bool {
    compute_state(before).is_some() && compute_state(after).is_some()
}

/// What made title lists go on in direct lists (`crate::list::direct_for`),
/// by kind (said once each).
static SWITCHED_KINDS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

/// A title list recording into a compute list went on in a direct list
/// before a command of kind `what` (`crate::list::direct_for`): counted,
/// said once per kind.
pub(crate) fn switched(what: &'static str) {
    COUNTS_ASYNC[SWITCHED].fetch_add(1, Relaxed);
    let mut kinds = SWITCHED_KINDS.lock().unwrap_or_else(|e| e.into_inner());
    if !kinds.contains(&what) {
        kinds.push(what);
        tracing::info!(
            what,
            "async compute: a title compute list goes on in a direct list on the graphics queue from this command \
             (said once per kind)"
        );
    }
}

/// Records the legacy barriers `barriers` into `list`: as they are on a
/// direct list. On a compute list ([`on_compute`]) each transition's states
/// are those a compute list names ([`compute_state`]; one left with the
/// same state on both sides goes), and a transition between states no
/// compute list holds is left out ([`refused`]). (Buffers decay to the
/// common state at the end of every submission and are promoted from it,
/// so a buffer's states only need to agree inside the list, which the one
/// mapping gives; a texture's are the same layout either way.)
pub(crate) fn resource_barrier(list: &ID3D12GraphicsCommandList, barriers: &[D3D12_RESOURCE_BARRIER]) {
    if barriers.is_empty() {
        return;
    }
    if !on_compute(list) {
        // SAFETY: the caller's barriers on live resources, an open list.
        unsafe { list.ResourceBarrier(barriers) };
        return;
    }
    let mut kept: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(barriers.len());
    for b in barriers {
        // (Bitwise copies: the structures borrow the caller's resources
        // through `ManuallyDrop`, so copies neither add nor drop references.)
        if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            // SAFETY: a plain bitwise copy of a borrowing structure.
            kept.push(unsafe { std::ptr::read(b) });
            continue;
        }
        // SAFETY: a transition barrier's union member.
        let t = unsafe { &b.Anonymous.Transition };
        let (before, after) = (t.StateBefore.0, t.StateAfter.0);
        match (compute_state(before), compute_state(after)) {
            (Some(b2), Some(a2)) if b2 == a2 => {}
            (Some(b2), Some(a2)) => {
                // SAFETY: as above.
                let mut copy = unsafe { std::ptr::read(b) };
                // SAFETY: a transition barrier's union member, of the copy.
                unsafe {
                    let t = &mut *copy.Anonymous.Transition;
                    t.StateBefore = D3D12_RESOURCE_STATES(b2);
                    t.StateAfter = D3D12_RESOURCE_STATES(a2);
                }
                kept.push(copy);
            }
            _ => refused("a legacy transition to or from a graphics-only state"),
        }
    }
    if !kept.is_empty() {
        // SAFETY: as above.
        unsafe { list.ResourceBarrier(&kept) };
    }
}

/// The title's compute queues' submissions, counted ([`execute_title`]):
/// sent to the compute queue (async), to the graphics queue as their lists
/// are direct (fallback), split between the two; graphics-only commands
/// refused ([`refused`]).
const ASYNC: usize = 0;
const FALLBACK: usize = 1;
const SPLIT: usize = 2;
const REFUSED: usize = 3;
const SWITCHED: usize = 4;
static COUNTS_ASYNC: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The graphics queue's fence value behind the last fallback submission of
/// the title's compute queues: their later submissions on the compute queue
/// go behind it, as the title's compute queues run in order.
static FALLEN: AtomicU64 = AtomicU64::new(0);
/// When the last window line was said (ms since the first submission).
static LINE_AT: AtomicU64 = AtomicU64::new(0);
/// Totals for the window line.
static TOTALS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The count line of async compute, at most every 5 s, and the first time
/// each kind of submission is seen.
fn count_submission(what: usize) {
    if COUNTS_ASYNC[what].fetch_add(1, Relaxed) == 0 && TOTALS[what].load(Relaxed) == 0 {
        match what {
            ASYNC => tracing::info!("async compute: the first title compute submission runs on the compute queue"),
            FALLBACK => tracing::info!("async compute: a title compute submission runs on the graphics queue (its lists are direct)"),
            _ => tracing::info!("async compute: a title compute submission is split between the two queues (direct and compute lists in it)"),
        }
    }
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let at = LINE_AT.load(Relaxed);
    if now >= at + 5000 && LINE_AT.compare_exchange(at, now, Relaxed, Relaxed).is_ok() {
        let window = COUNTS_ASYNC.each_ref().map(|c| c.swap(0, Relaxed));
        let totals: Vec<u64> = TOTALS.iter().zip(window).map(|(t, w)| t.fetch_add(w, Relaxed) + w).collect();
        tracing::info!(
            "async compute, last {:.1} s: title compute submissions {} on the compute queue, {} on the graphics queue \
             (direct lists), {} split between the two; title compute lists gone on in direct lists {}; graphics-only \
             commands left out {} (totals: {}, {}, {}, {}, {}){}",
            (now - at) as f64 / 1000.0,
            window[ASYNC],
            window[FALLBACK],
            window[SPLIT],
            window[SWITCHED],
            window[REFUSED],
            totals[ASYNC],
            totals[FALLBACK],
            totals[SPLIT],
            totals[SWITCHED],
            totals[REFUSED],
            if OFF.load(Relaxed) { "; async compute turned off for new lists" } else { "" },
        );
    }
}

/// A submission of a title queue of kind `kind` (`D3D12_COMMAND_LIST_TYPE`):
/// [`crate::host::Host::execute_late`] on its host queue ([`for_kind`]).
/// With [`async_compute`], a compute queue's submission goes to the compute
/// queue if all its host lists are compute lists, to the graphics queue if
/// all are direct (made so after [`refused`]), and is split into runs of
/// one type each, in order, otherwise. A run on the other queue than the
/// run (or fallback submission) before it goes behind it there: the title's
/// compute queues run their submissions in order.
pub(crate) fn execute_title(
    host: &crate::host::Host,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    kind: u32,
    after: [u64; 2],
) {
    let queue = for_kind(kind);
    if queue != COMPUTE || !async_compute() {
        host.execute_late(lists, order, queue, after);
        return;
    }
    let types: Vec<bool> = order.iter().map(|&i| lists[i].host().compute()).collect();
    let fallen = FALLEN.load(Relaxed);
    if types.iter().all(|&c| c) {
        count_submission(ASYNC);
        let mut after = after;
        after[GRAPHICS] = after[GRAPHICS].max(fallen);
        host.execute_late(lists, order, COMPUTE, after);
        return;
    }
    count_submission(if types.iter().all(|&c| !c) { FALLBACK } else { SPLIT });
    // Runs of one type, in order; the lists not run go with the first.
    let mut lists: Vec<Option<crate::list::Detached>> = lists.into_iter().map(Some).collect();
    let mut runs: Vec<(bool, Vec<usize>)> = Vec::new();
    for (&i, &c) in order.iter().zip(&types) {
        match runs.last_mut() {
            Some((t, run)) if *t == c => run.push(i),
            _ => runs.push((c, vec![i])),
        }
    }
    let mut after = after;
    // Behind the compute queue's work so far (the title's compute queues'
    // earlier submissions), or the fallback before.
    after[COMPUTE] = after[COMPUTE].max(host.signalled_now(COMPUTE));
    after[GRAPHICS] = after[GRAPHICS].max(fallen);
    let last = runs.len() - 1;
    // Where each list went: its run and its place there.
    let mut went: Vec<Option<(usize, usize)>> = vec![None; lists.len()];
    for (n, (compute, run)) in runs.into_iter().enumerate() {
        let mut taken: Vec<crate::list::Detached> = Vec::with_capacity(run.len());
        let mut places: Vec<usize> = Vec::with_capacity(run.len());
        for i in run {
            match went[i] {
                // Named again in the same run: run again, as `order` says.
                Some((m, place)) if m == n => places.push(place),
                // Named again after a run on the other queue: that run
                // holds it (a host list is in one flight at a time).
                Some(_) => {}
                None => {
                    if let Some(d) = lists[i].take() {
                        went[i] = Some((n, taken.len()));
                        places.push(taken.len());
                        taken.push(d);
                    }
                }
            }
        }
        if n == last {
            // The lists not run (not in `order`) are given back with the
            // last run's.
            taken.extend(lists.iter_mut().filter_map(Option::take));
        }
        let to = if compute { COMPUTE } else { GRAPHICS };
        host.execute_late(taken, places, to, after);
        // The next run goes behind this one.
        after[to] = after[to].max(host.signalled_now(to));
        if to == GRAPHICS {
            FALLEN.fetch_max(after[GRAPHICS], Relaxed);
        }
    }
}

/// The title's queue kind (`D3D12_COMMAND_LIST_TYPE`: 2 compute) as the
/// host queue its submissions run on.
pub(crate) fn for_kind(kind: u32) -> usize {
    if kind == 2 && !one() { COMPUTE } else { GRAPHICS }
}

/// `LARP_ONE_QUEUE=1`: the title's compute queues' submissions run on
/// the graphics host queue too, in the order they are submitted, to tell
/// whether a fault needs the two queues.
fn one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_ONE_QUEUE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("host queues: one (LARP_ONE_QUEUE=1); the title's compute queues' submissions run on the graphics host queue");
        }
        on
    })
}

/// The other host queue.
pub(crate) const fn other(queue: usize) -> usize {
    1 - queue
}

/// A host queue's name for the log.
pub(crate) fn name(queue: usize) -> &'static str {
    if queue == COMPUTE { "compute" } else { "graphics" }
}

/// Why a host queue was told to wait for the other ([`waited`]): a value
/// wait of the title's met by a flight's bottom-of-pipe write.
pub(crate) const WHY_TITLE: usize = 0;
/// Its lists, or the layer's work in them (copies on the card, the
/// compare of copies in the card's memory, fills on the card), touch a
/// texture or a range of a host copy that a flight of the other queue
/// touches, one of the two writing it (a texture: or taking it to a copy
/// layout and back for a copy back).
pub(crate) const WHY_SHARED: usize = 1;
/// The layer's sends to the graphics queue: there, a send ahead of its
/// lists (readback objects' bytes and textures up, card copies, the
/// relay's fetch, tile mappings) touching what a compute
/// flight names; on
/// the compute queue, the lists behind the sends before them. (The copy
/// queue's are not waits for the other queue.)
pub(crate) const WHY_SEND: usize = 2;
/// A send on the graphics queue, or a texture a submission does not write
/// that the layer takes to a copy layout and back, where the layer cannot
/// tell whether a flight of the other queue
/// reads it (views picked from a heap by a computed index are not
/// tracked): behind every flight of the other queue. Or a texture a flight
/// of the other queue takes to a copy layout and back that the
/// submission may reach so: behind that flight.
pub(crate) const WHY_UNTOLD: usize = 3;
/// A title list with a wait for earlier work (its setup lists, run before
/// a list that reuses a transient page another queue released): behind
/// everything submitted before it on the other host queue.
pub(crate) const WHY_SETUP: usize = 4;
/// On the compute queue: behind the relay's fetch of card copies' pieces
/// on the graphics queue (a wait on the relay's own fence).
pub(crate) const WHY_FETCH: usize = 5;
/// The reasons counted.
#[cfg(feature = "diagnostics")]
const WHYS: usize = 6;

/// Diagnostics, since the last report, per host queue: the title's
/// submissions prepared for it, the `ExecuteCommandLists` of their lists,
/// of them those sent with work of the other queue the card may still run
/// that the queue was not told to wait for, the waits for the other queue
/// it was told by reason.
#[cfg(feature = "diagnostics")]
static COUNTS: [[std::sync::atomic::AtomicU64; 3 + WHYS]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3 + WHYS] }; 2];
/// Diagnostics, since the last report, per host queue: of the submissions
/// that were told to wait for [`WHY_UNTOLD`] by them, the textures
/// `crate::host`'s `untold` found in the submissions, and those its
/// `bracketed` found in the other queue's flights.
#[cfg(feature = "diagnostics")]
static UNTOLD: [[std::sync::atomic::AtomicU64; 2]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2];
/// Diagnostics, since the last report: the graphics queue's waits for
/// [`WHY_UNTOLD`] asked by a send of the layer's, by the send's kind (the
/// `SEND_` places).
#[cfg(feature = "diagnostics")]
static UNTOLD_SENDS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The kinds of the layer's sends to the graphics queue that go behind the
/// compute flights (`crate::host::Host::graphics_send`): the readback
/// objects' bytes, the texture events' uploads, the mip handles' copies,
/// the uploads into title texture objects, the sends to copies in the
/// card's memory with the card copies between host copies, and the tile
/// mappings of reserved buffers taken out (`crate::sparse`).
pub(crate) const SEND_READBACK: usize = 0;
pub(crate) const SEND_EVENT_TEXTURES: usize = 1;
pub(crate) const SEND_MIP_HANDLES: usize = 2;
pub(crate) const SEND_OBJECT_TEXTURES: usize = 3;
pub(crate) const SEND_COPIES: usize = 4;
pub(crate) const SEND_TILES: usize = 5;

/// Diagnostics, since the last report, per host queue: of its
/// submissions against the flights of the other queue the card may still
/// run that the title's waits leave unordered, the pairs where one writes
/// a texture the other touches, a range of a host copy the other touches,
/// and the pairs that both name a copy of memory the GPU owns or a buffer
/// object.
#[cfg(feature = "diagnostics")]
static UNORDERED: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];
/// Diagnostics, since the last report: settles that waited for compute
/// flights.
#[cfg(feature = "diagnostics")]
static SETTLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Diagnostics, since the last report, per host queue: title lists
/// submitted again with no reset since their last submission; of them,
/// those with a wait for earlier work; and those whose first submission
/// did work besides (not run again).
#[cfg(feature = "diagnostics")]
static REPEATS: [[std::sync::atomic::AtomicU64; 3]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 2];

/// A title list is submitted to host queue `queue` again with no reset
/// since; whether it holds a wait for earlier work, and whether its first
/// submission did other work (diagnostics).
pub(crate) fn repeated(queue: usize, syncs: bool, worked: bool) {
    #[cfg(feature = "diagnostics")]
    for (i, on) in [true, syncs, worked].into_iter().enumerate() {
        if on {
            REPEATS[queue][i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, syncs, worked);
}

#[cfg(feature = "diagnostics")]
fn count(queue: usize, at: usize) {
    COUNTS[queue][at].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A submission is prepared for host queue `queue` (diagnostics).
pub(crate) fn submitted(queue: usize) {
    #[cfg(feature = "diagnostics")]
    count(queue, 0);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
}

/// A submission's lists went to host queue `queue`; `beside`: the other
/// queue had work the card may still run that this one was not told to
/// wait for (diagnostics).
pub(crate) fn sent(queue: usize, beside: bool) {
    #[cfg(feature = "diagnostics")]
    {
        count(queue, 1);
        if beside {
            count(queue, 2);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, beside);
}

/// Host queue `queue` was told to wait for the other, for `why`
/// (diagnostics).
pub(crate) fn waited(queue: usize, why: usize) {
    #[cfg(feature = "diagnostics")]
    count(queue, 3 + why);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, why);
}

/// The textures `crate::host`'s `untold` and `bracketed` found for a
/// submission to host queue `queue`; `waited`: the queue was told to wait
/// for [`WHY_UNTOLD`] by them (diagnostics).
pub(crate) fn untold_textures(queue: usize, found: [u32; 2], waited: bool) {
    #[cfg(feature = "diagnostics")]
    if waited {
        for (c, n) in UNTOLD[queue].iter().zip(found) {
            c.fetch_add(u64::from(n), std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, found, waited);
}

/// The graphics queue was told to wait for [`WHY_UNTOLD`] by a send of the
/// layer's of `kind` (a `SEND_` place; diagnostics).
pub(crate) fn untold_send(kind: usize) {
    #[cfg(feature = "diagnostics")]
    UNTOLD_SENDS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = kind;
}

/// A settle waited while compute flights were in the air (diagnostics).
pub(crate) fn settled() {
    #[cfg(feature = "diagnostics")]
    SETTLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Pairs of a submission to host queue `queue` and flights of the other
/// queue that the title's waits leave unordered: one writing a texture the
/// other touches, one writing a range of a host copy the other touches,
/// both naming a copy of memory the GPU owns or a buffer object
/// (diagnostics).
pub(crate) fn unordered(queue: usize, pairs: [u64; 3]) {
    #[cfg(feature = "diagnostics")]
    for (c, n) in UNORDERED[queue].iter().zip(pairs) {
        c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (queue, pairs);
}

/// Kinds of the title's bottom-of-pipe writes ([`write`]): a value of 32
/// or 64 bits, the GPU clock, the system clock.
pub(crate) const WRITE_VALUE32: usize = 0;
pub(crate) const WRITE_VALUE64: usize = 1;
pub(crate) const WRITE_GPU_CLOCK: usize = 2;
pub(crate) const WRITE_SYSTEM_CLOCK: usize = 3;
/// What became of a value write ([`write`]): at memory a value wait has
/// named; of those, the host list ended at it, the write joined to the
/// host list before (nothing recorded between), left to its flight's end
/// for want of a host list.
pub(crate) const WRITE_WAITED: usize = 4;
pub(crate) const WRITE_ENDED: usize = 5;
pub(crate) const WRITE_JOINED: usize = 6;
pub(crate) const WRITE_NO_LIST: usize = 7;

/// Diagnostics, since the last report: the title's bottom-of-pipe writes by
/// kind and what became of them (the `WRITE_` places); per host queue, the
/// groups its submissions were sent in beyond one each (each an
/// `ExecuteCommandLists` and a fence signal: a list ending at a value
/// write); waits for memory values met by a flight's write at a mark
/// before the flight's end, and at its end.
#[cfg(feature = "diagnostics")]
static WRITES: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// A bottom-of-pipe write of the title's, or what became of one (a
/// `WRITE_` place; diagnostics).
pub(crate) fn write(what: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = what;
}

/// A submission to host queue `queue` was sent in one more group
/// (diagnostics).
pub(crate) fn marked(queue: usize) {
    #[cfg(feature = "diagnostics")]
    WRITES[8 + queue].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
}

/// A wait for a memory value was met by the write of a flight in the air;
/// `early`: from a mark before the flight's end (diagnostics).
pub(crate) fn met_at(early: bool) {
    #[cfg(feature = "diagnostics")]
    WRITES[if early { 10 } else { 11 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = early;
}

/// The diagnostics report's line of the bottom-of-pipe writes, per frame.
#[cfg(feature = "diagnostics")]
fn writes_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let w = WRITES.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  bottom-of-pipe writes of the title per frame: values of 32 bits {:.1}, of 64 bits {:.1}, the GPU clock \
         {:.1}, the system clock {:.1}; of the values, {:.1} at memory a value wait has named: their host list \
         ended there {:.1}, joined to the host list before with nothing between {:.1}, left to their flight's end \
         for want of a host list {:.1}; groups the submissions were sent in beyond one each (an \
         ExecuteCommandLists and a fence signal each): graphics {:.1}, compute {:.1}; waits for memory values met \
         by a flight's write: from a mark before the flight's end {:.1}, from its end {:.1}",
        w[WRITE_VALUE32],
        w[WRITE_VALUE64],
        w[WRITE_GPU_CLOCK],
        w[WRITE_SYSTEM_CLOCK],
        w[WRITE_WAITED],
        w[WRITE_ENDED],
        w[WRITE_JOINED],
        w[WRITE_NO_LIST],
        w[8 + GRAPHICS],
        w[8 + COMPUTE],
        w[10],
        w[11],
    );
}

/// The diagnostics report's line, per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    writes_line(frames);
    use std::sync::atomic::Ordering::Relaxed;
    let c = COUNTS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let u = UNORDERED.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let settled = SETTLED.swap(0, Relaxed) as f64 / frames;
    let r = REPEATS.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let (g, k) = (&c[GRAPHICS], &c[COMPUTE]);
    let why = |q: &[f64; 3 + WHYS], why: usize| q[3 + why];
    let t = UNTOLD.each_ref().map(|q| q.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames));
    let sends = UNTOLD_SENDS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let untold = |q: usize| {
        format!(
            "{:.1} textures of the submissions told to wait by theirs, taken to a copy layout for a copy back and not \
             written, {:.1} of the flights they were told to wait for, taken to a copy layout for a copy back behind \
             the flight and not named by the submission",
            t[q][0], t[q][1]
        )
    };
    let (untold_g, untold_k) = (untold(GRAPHICS), untold(COMPUTE));
    tracing::debug!(
        "  host queues per frame: graphics {:.1} submissions prepared, {:.1} sent with their lists, {:.1} of them \
         with compute work on the card they were not told to wait for; {:.1} waits for compute flights (the title's \
         value waits {:.1}, a texture or range both touch {:.1}, a send touching what a flight names {:.1}, could \
         not tell {:.1} ({untold_g}; of the waits, asked by the layer's sends: {:.1} readback objects' bytes, {:.1} \
         the texture events' uploads, {:.1} the mip handles' copies, {:.1} uploads into texture objects, {:.1} sends \
         to copies in the card's memory and card copies, {:.1} tile mappings taken out), a title list's wait for \
         earlier work {:.1}); {settled:.1} settles with compute flights in the air; compute {:.1} prepared, {:.1} \
         sent, {:.1} of them with graphics work on the card they were not told to wait for; {:.1} waits for the \
         graphics queue, each by what asked the furthest (the title's value waits {:.1}, the sends ahead of them \
         {:.1}, a texture or range both touch {:.1}, could not tell {:.1} ({untold_k}), a title list's wait for earlier work {:.1}, the relay's fetch of card \
         copies' pieces {:.1}); title lists submitted again with no reset since: graphics {:.1} ({:.1} with a wait \
         for earlier work, {:.1} whose first submission did other work, not run again), compute {:.1} ({:.1}, \
         {:.1}); pairs the title's waits leave unordered, one writing what the other touches (0 if the title's \
         fences order all it shares between its queues; the layer orders those it sees): a graphics submission \
         against compute flights {:.1} by textures, {:.1} by ranges of host copies, a compute submission against \
         graphics flights {:.1}, {:.1}; such pairs that both name a copy of memory the GPU owns or a buffer object \
         (reads and writes not told apart; the layer does nothing to those in a list and leaves them to the \
         title's fences): {:.1}, {:.1}",
        g[0],
        g[1],
        g[2],
        g[3..].iter().sum::<f64>(),
        why(g, WHY_TITLE),
        why(g, WHY_SHARED),
        why(g, WHY_SEND),
        why(g, WHY_UNTOLD),
        sends[SEND_READBACK],
        sends[SEND_EVENT_TEXTURES],
        sends[SEND_MIP_HANDLES],
        sends[SEND_OBJECT_TEXTURES],
        sends[SEND_COPIES],
        sends[SEND_TILES],
        why(g, WHY_SETUP),
        k[0],
        k[1],
        k[2],
        k[3..].iter().sum::<f64>(),
        why(k, WHY_TITLE),
        why(k, WHY_SEND),
        why(k, WHY_SHARED),
        why(k, WHY_UNTOLD),
        why(k, WHY_SETUP),
        why(k, WHY_FETCH),
        r[GRAPHICS][0],
        r[GRAPHICS][1],
        r[GRAPHICS][2],
        r[COMPUTE][0],
        r[COMPUTE][1],
        r[COMPUTE][2],
        u[GRAPHICS][0],
        u[GRAPHICS][1],
        u[COMPUTE][0],
        u[COMPUTE][1],
        u[GRAPHICS][2],
        u[COMPUTE][2],
    );
}
