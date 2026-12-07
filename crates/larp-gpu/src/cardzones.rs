//! Where the card's time goes: as zones in the profiler (builds that are
//! its client, `larp_tracy::ON`), and in any build with
//! `LARP_CARD_TIMES` set as sums by what ran, printed with the frame
//! line ([`report`]). Nothing otherwise.
//!
//! A host list recorded while a profiler is connected, or with the sums
//! on, takes a timestamp
//! of the card's clock at its start ([`START`]) and wherever the work
//! recorded into it becomes another kind ([`mark`]): draws into another set of targets, dispatches of
//! another program, work of the layer's own, the title's next render
//! phase ([`title_records`]). Each of these places ends the host's render
//! pass anyway, or follows a call that did. The list's close takes the last
//! one and copies them all into a buffer of the list's that stays mapped.
//!
//! Nothing waits for them. When the list's flight lands
//! ([`landed`], the thread that lands flights) the values are there, and
//! each stretch between two of them goes to the profiler as a zone on the
//! row of the host queue that ran the list, inside a zone for the title's
//! phase where one was named.
//!
//! What a zone's length is: the time between two timestamps on one queue.
//! The card runs both queues at once, so a zone holds whatever the other
//! queue's work took from it.
//! A list holds at most [`limit`] marks; what it records past them is in
//! the last zone.
//!
//! The layer's own lists, those no title list is recorded into, take
//! timestamps the same way ([`layer`]): each is one kind of work under a
//! name of its own, its first timestamp at its start, the last at its
//! close ([`layer_close`]). They are the sends ahead of a submission's
//! lists on the graphics queue (uploads into texture objects, the texture
//! events' uploads, readback objects' bytes,
//! card copies brought up to date, copies between card copies), and among
//! its lists on its queue the title's waits recorded again, the state
//! preludes, the copies back behind the lists, the compare of card copies,
//! and the present's copy. Their marks are kept on the thread that
//! prepares the submission ([`LAYERS`]) and go with its flight
//! ([`layers_sent`]), whose landing lands them in the order the queues ran
//! them ([`layers_landed`]). The time between two lists' zones on a queue
//! is the card idle, or lists that take no timestamps: the copy queue's
//! (below), those of the layer's that are no flight's (the relay's fetch of card
//! copies' pieces, frame generation's), and every list of a submission
//! that was waited for at once, which lands nothing.
//!
//! The copy queue's lists take none. Its timestamps are a query heap of
//! their own kind, and under vkd3d-proton the copy queue is the card's
//! transfer-only queue family where it has one (`device.c`,
//! `VKD3D_QUEUE_FAMILY_TRANSFER`), while the runtime resets and reads a
//! timestamp heap with `vkCmdResetQueryPool` and
//! `vkCmdCopyQueryPoolResults` in the list's own command buffer
//! (`command.c`, `d3d12_command_list_EndQuery`, `_ResolveQueryData`),
//! commands Vulkan allows on graphics and compute queues only. With them
//! on the copy queue's lists the card stopped at the third frame on the
//! NVIDIA driver. What the copy queue costs the host queues is in the time
//! their submissions stand behind a wait for it ([`behind`]).
//!
//! The sums (`LARP_CARD_TIMES`, [`times`]): each stretch between two
//! timestamps is added to its mark's name when the list lands, by queue, and
//! the frame line is followed by the heaviest forty. Dispatches go under
//! their program, and with the sums on so do draws, under their pipeline's
//! programs (not their set of targets, the profiler's coarser zones): a
//! timestamp wherever the draws change pipeline. Under vkd3d-proton that
//! does not end its render pass: a timestamp whose index the list has not
//! used yet is written inside the open pass, its reset moved to the list's
//! start (`d3d12_command_list_EndQuery`). A stretch runs to the
//! next mark, so it holds what the title recorded after the work it is
//! named for (clears, copies, barriers) and the layer's own work there.
//! Marks a full list could not take are counted ([`FULL`]): their work is
//! in the stretch of the list's last mark. With the sums on, the time
//! between the end of one list and the start of the next on a queue goes
//! there too ([`BETWEEN`], [`between`]): what no timestamp accounts for.
//! It is told apart by how the next list came to the queue ([`sending`]):
//! between two lists of one submission, which the queue had together;
//! before a submission's first list, the part before the submission was
//! sent, where the queue had nothing to run, and the part after, where it
//! had the list and did not begin it, by the waits the queue was told to
//! make ahead of the submission ([`behind`]: for the copy queue's fence,
//! the other queue's, the relay's fetch), with how long the submission
//! had been sent when the list ahead of it ended: one sent long before
//! did not stand for work that was sent just ahead of it. What else stands where the queue
//! had the list: lists that take no timestamps, the host's own step from
//! one list to the next, and the read-back of the list before, which is
//! behind its last timestamp. That last is measured: one
//! close in [`PROBE_EVERY`] reads its timestamps back twice with a
//! timestamp between, and the report scales what the first took.

use crate::host::HostList;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12GraphicsCommandList, ID3D12QueryHeap,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// The mark at the start of a list ([`own`]): what the title records before
/// its first draw or dispatch there (clears, copies, barriers).
pub(crate) const START: &str = "list start, before a draw or dispatch";

/// Whether the card's time is summed by what ran (`LARP_CARD_TIMES`
/// set and not 0).
pub(crate) fn times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_CARD_TIMES").is_ok_and(|value| !value.is_empty() && value != "0"))
}

/// Whether the sums are also kept by the title's PIX events and by set of
/// targets (`LARP_CARD_PASSES` set and not 0, with `LARP_CARD_TIMES`):
/// the section "By the title's PIX events" below.
pub(crate) fn passes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        times() && std::env::var("LARP_CARD_PASSES").is_ok_and(|value| !value.is_empty() && value != "0")
    })
}

/// Whether lists take timestamps at all in this run.
#[inline(always)]
fn on() -> bool {
    larp_tracy::ON || times()
}

/// Whether a draw is marked by its pipeline and not by its targets.
#[inline(always)]
pub(crate) fn draws_by_pipeline() -> bool {
    times()
}

/// Marks a list keeps: one timestamp each and one at the close. By
/// pipeline a list marks far more often than for the profiler's zones.
fn limit() -> usize {
    if passes() {
        8191
    } else if times() {
        4095
    } else {
        255
    }
}

/// Marks not taken since the last report because their list was full.
static FULL: AtomicU64 = AtomicU64::new(0);

/// Frames presented since the last report: what the sums are divided by.
/// (The frame line's own count is of its last second only, and the line
/// and the report come every five.)
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// At each frame presented.
#[inline(always)]
pub(crate) fn frame() {
    if times() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// What the title is recording on this thread ([`title_records`]).
    static SCOPE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Says what the title records on this thread from here on (`None`:
/// nothing named), and what was said before: the name of a zone around
/// the work recorded meanwhile. For a hook around a stretch of the
/// title's recording, which puts back what it got.
pub fn title_records(what: Option<&'static str>) -> Option<&'static str> {
    SCOPE.replace(what)
}

/// The timestamps of a list and where they are read.
struct Stamps {
    heap: ID3D12QueryHeap,
    /// Room for the heap's timestamps twice: a close reads them back into
    /// the first half, and a close that measures the read-back
    /// ([`PROBE_EVERY`]) into the second half first.
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives.
    at: *const u64,
    /// The heap's timestamps: the bytes of half of `back`, over 8.
    count: u32,
}

/// A place in a list where its work became another kind.
struct Mark {
    scope: Option<&'static str>,
    name: Cow<'static, str>,
    /// With [`passes`]: the title's PIX event open on the list here (a
    /// path of [`TREE`], 0: none), and the set of targets ([`TARGETS`]).
    pass: u32,
    targets: u32,
}

#[derive(Default)]
struct Marks {
    stamps: Option<Stamps>,
    /// Mark `i` is at timestamp `i`.
    marks: Vec<Mark>,
    /// Whether this recording takes timestamps: a profiler was connected
    /// at its first mark.
    on: bool,
    /// Timestamps the close copied out (0: none): one for each mark and
    /// the close's.
    closed: usize,
    /// The close measured its read-back ([`PROBE_EVERY`]): one more
    /// timestamp is behind those, taken after a read-back.
    probed: bool,
}

// SAFETY: the pointer is into a mapped buffer the struct owns.
unsafe impl Send for Marks {}

/// A host list's marks.
#[derive(Default)]
pub(crate) struct OnList {
    /// What the last mark was for (0: none since the reset).
    key: AtomicU64,
    marks: Mutex<Marks>,
    /// With [`passes`]: the title's PIX event open on the list now (a path
    /// of [`TREE`], 0: none), [`pass_edge`].
    pass: AtomicU32,
    /// The event open on the title's queue when it was given the list
    /// ([`under`]).
    base: AtomicU32,
    /// Whether the last edge was an event's end.
    edge_end: AtomicBool,
    /// The set of targets of the last draw ([`targets`]) and what it was
    /// found by.
    targets: AtomicU32,
    targets_key: AtomicU64,
}

impl OnList {
    fn marks(&self) -> std::sync::MutexGuard<'_, Marks> {
        self.marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// For a list taken into use again.
    pub(crate) fn reset(&self) {
        if !on() {
            return;
        }
        self.key.store(0, Ordering::Relaxed);
        self.pass.store(0, Ordering::Relaxed);
        self.base.store(0, Ordering::Relaxed);
        self.edge_end.store(false, Ordering::Relaxed);
        self.targets.store(0, Ordering::Relaxed);
        self.targets_key.store(0, Ordering::Relaxed);
        let mut m = self.marks();
        m.marks.clear();
        (m.on, m.closed, m.probed) = (false, 0, false);
    }
}

/// A heap of `count` timestamps for a list and its read-back buffer: one
/// for each mark the list may take, the close's, and the one a close that
/// measures its read-back takes.
fn stamps(count: u32) -> Option<Stamps> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8 * 2,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; a read-back buffer may stay mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some(Stamps { heap: heap?, back: back?, at: at.cast(), count })
}

/// Before work of kind `what` (not 0) is recorded into `list`: a mark
/// named by `name` if the last one was for another kind or under another
/// phase of the title's.
#[inline(always)]
pub(crate) fn mark(list: &HostList, what: u64, name: impl FnOnce() -> Cow<'static, str>) {
    if !on() {
        return;
    }
    let scope = SCOPE.get();
    let key = (what ^ scope.map_or(0, |s| (s.as_ptr() as u64).rotate_left(32))) | 1;
    if list.zones.key.load(Ordering::Relaxed) != key {
        marked(&list.list, &list.zones, key, scope, name());
    }
}

/// [`mark`] for work of the layer's own, by its name.
#[inline(always)]
pub(crate) fn own(list: &HostList, name: &'static str) {
    mark(list, name.as_ptr() as u64, || Cow::Borrowed(name));
}

/// A mark of `zones`, the marks of `list`, open.
fn marked(
    list: &ID3D12GraphicsCommandList,
    zones: &OnList,
    key: u64,
    scope: Option<&'static str>,
    name: Cow<'static, str>,
) {
    zones.key.store(key, Ordering::Relaxed);
    let mut m = zones.marks();
    if m.marks.is_empty() {
        m.on = times() || larp_tracy::connected();
        if m.on && m.stamps.is_none() {
            m.stamps = stamps(limit() as u32 + 2);
            m.on = m.stamps.is_some();
        }
    }
    if !m.on {
        return;
    }
    if m.marks.len() == limit() {
        FULL.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let at = m.marks.len() as u32;
    if let Some(stamps) = &m.stamps {
        // SAFETY: an open list and its own heap.
        unsafe { list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
    }
    let (pass, targets) = (zones.pass.load(Ordering::Relaxed), zones.targets.load(Ordering::Relaxed));
    m.marks.push(Mark { scope, name, pass, targets });
}

/// At the close of `list`, behind everything recorded into it: the last
/// timestamp, and all of them into the list's buffer.
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    close_on(&list.list, &list.zones);
}

/// [`close`] of `list`, whose marks are `zones`.
fn close_on(list: &ID3D12GraphicsCommandList, zones: &OnList) {
    let mut m = zones.marks();
    let count = m.marks.len() as u32;
    if !m.on || count == 0 {
        return;
    }
    let Some(stamps) = &m.stamps else {
        return;
    };
    // One close in so many measures what the read-back takes: the same
    // read-back first, into the buffer's second half, and a timestamp
    // behind it. The read-back that counts then takes that timestamp too.
    let probed = times() && PROBES.fetch_add(1, Ordering::Relaxed) % PROBE_EVERY == 0;
    // SAFETY: an open list, its own heap and read-back buffer.
    unsafe {
        list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
        if probed {
            let half = u64::from(stamps.count) * 8;
            list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, &stamps.back, half);
            list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, count + 1);
        }
        list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1 + u32::from(probed), &stamps.back, 0);
    }
    (m.closed, m.probed) = (count as usize + 1, probed);
}

/// A list's read-back of its timestamps is on the card behind its last
/// timestamp, in the time before the next list ([`between`]). One close in
/// this many measures it, on lists as they come.
const PROBE_EVERY: u64 = 8;

/// The closes since the start, for [`PROBE_EVERY`].
static PROBES: AtomicU64 = AtomicU64::new(0);

/// What the measured read-backs took since the last report, per host queue.
static READ_BACKS: [Mutex<Sum>; 2] = [const { Mutex::new(Sum { stretches: 0, ticks: 0, longest: 0 }) }; 2];

/// A list of the layer's own ([`layer`]), one recording of it: its one
/// mark, the host queue that runs it, and where among its submission's
/// lists it runs.
pub(crate) struct Layer {
    /// The list, for [`layer_close`] to find it by.
    list: usize,
    zones: OnList,
    queue: usize,
    /// Sent to the graphics queue at once, ahead of its submission's
    /// lists; else among them, on the submission's queue.
    ahead: bool,
    /// Among them: before the submission's title list of this place in
    /// the order they run (their number: behind all of them). Set by
    /// [`layers_before`].
    at: Option<usize>,
    /// Sent ahead: how it was sent, a submission of its own. Among the
    /// submission's lists, it is sent as they are.
    sent: Sending,
}

thread_local! {
    /// The layer's own lists recorded on this thread for the submission
    /// it prepares, in the order they were closed ([`layers_sent`] takes
    /// them).
    static LAYERS: RefCell<Vec<Layer>> = const { RefCell::new(Vec::new()) };
}

/// Layers whose runs were read, or will not be: their timestamps are
/// used again by the next [`layer`].
static SPARE: Mutex<Vec<Layer>> = Mutex::new(Vec::new());

/// At the start of `list`, a list of the layer's own, open and recorded
/// while a submission is prepared on this thread (or, the present's copy,
/// right before it): its first timestamp, under `name`. `ahead`: the list
/// goes to the graphics queue at once, ahead of the submission's lists;
/// else it runs among them. [`layer_close`] takes its last.
pub(crate) fn layer(list: &ID3D12GraphicsCommandList, ahead: bool, name: &'static str) {
    if !on() || !(times() || larp_tracy::connected()) {
        return;
    }
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let mut layer = match spare {
        Some(layer) => layer,
        None => {
            // One mark, the close's, and a measured read-back's.
            let Some(stamps) = stamps(3) else {
                return;
            };
            let zones = OnList::default();
            zones.marks().stamps = Some(stamps);
            Layer { list: 0, zones, queue: 0, ahead: false, at: None, sent: Sending::default() }
        }
    };
    layer.zones.reset();
    (layer.list, layer.queue, layer.ahead, layer.at) = (list.as_raw() as usize, crate::queues::GRAPHICS, ahead, None);
    layer.sent = Sending::default();
    marked(list, &layer.zones, name.as_ptr() as u64 | 1, None, Cow::Borrowed(name));
    LAYERS.with(|l| l.borrow_mut().push(layer));
}

/// Before `list`, a list of the layer's own that [`layer`] began, is
/// closed: [`close`] for it.
pub(crate) fn layer_close(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    let at = list.as_raw() as usize;
    LAYERS.with(|layers| {
        if let Some(layer) = layers.borrow_mut().iter_mut().rev().find(|x| x.list == at && x.zones.marks().closed == 0) {
            close_on(list, &layer.zones);
            // (A send ahead goes to its queue right after its close.)
            if layer.ahead
                && times()
                && let Some(host) = crate::host::host()
            {
                layer.sent = Sending::now(host, crate::queues::GRAPHICS);
            }
        }
    });
}

/// Lists of the layer's own that no flight lands (frame generation's:
/// the generation and each picture's copy into the swap chain's buffer),
/// sent to the graphics queue with a fence of their sender's signalled
/// behind them: read at the next report once the fence has reached the
/// value ([`foreign_landed`]). Without them their time on the card stood
/// in the time between lists as if the card were idle.
static FOREIGN: Mutex<Vec<(Layer, windows::Win32::Graphics::Direct3D12::ID3D12Fence, u64)>> = Mutex::new(Vec::new());

/// At the start of `list`, an open list of the layer's own that is sent to
/// the graphics queue by itself and that no flight lands: its first
/// timestamp, under `name`. With the sums on only. [`foreign_close`] takes
/// its last, [`foreign_sent`] keeps it until it has run.
pub(crate) fn foreign(list: &ID3D12GraphicsCommandList, name: &'static str) -> Option<Layer> {
    foreign_on(list, name, crate::queues::GRAPHICS)
}

/// As [`foreign`], for a list that is sent to host queue `queue` (frame
/// generation's own on the compute queue, `LARP_FG_ASYNC=1`).
pub(crate) fn foreign_on(list: &ID3D12GraphicsCommandList, name: &'static str, queue: usize) -> Option<Layer> {
    if !times() {
        return None;
    }
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let mut layer = match spare {
        Some(layer) => layer,
        None => {
            let stamps = stamps(3)?;
            let zones = OnList::default();
            zones.marks().stamps = Some(stamps);
            Layer { list: 0, zones, queue: 0, ahead: false, at: None, sent: Sending::default() }
        }
    };
    layer.zones.reset();
    (layer.list, layer.queue, layer.ahead, layer.at) = (list.as_raw() as usize, queue, true, None);
    layer.sent = Sending::default();
    marked(list, &layer.zones, name.as_ptr() as u64 | 1, None, Cow::Borrowed(name));
    Some(layer)
}

/// Before `list`, begun with [`foreign`], is closed: its last timestamp
/// and the read-back; how it is sent is noted (it goes to the graphics
/// queue right after its close).
pub(crate) fn foreign_close(list: &ID3D12GraphicsCommandList, layer: &mut Layer) {
    close_on(list, &layer.zones);
    if let Some(host) = crate::host::host() {
        layer.sent = Sending::now(host, layer.queue);
    }
}

/// `layer`'s list was sent with `fence` signalled at `value` behind it.
pub(crate) fn foreign_sent(layer: Layer, fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence, value: u64) {
    FOREIGN.lock().unwrap_or_else(|e| e.into_inner()).push((layer, fence.clone(), value));
}

/// `layer`'s list did not run: its timestamps are used again.
pub(crate) fn foreign_dropped(layer: Layer) {
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).push(layer);
}

/// Before a report: the lists of [`FOREIGN`] the card has run are landed.
fn foreign_landed() {
    let mut waiting = FOREIGN.lock().unwrap_or_else(|e| e.into_inner());
    let mut done = Vec::new();
    let mut i = 0;
    while i < waiting.len() {
        // SAFETY: a plain query of a fence.
        if unsafe { waiting[i].1.GetCompletedValue() } >= waiting[i].2 {
            done.push(waiting.remove(i).0);
        } else {
            i += 1;
        }
    }
    drop(waiting);
    for layer in &done {
        landed_on(layer.queue, &layer.zones, layer.sent);
    }
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(done);
}

/// A wait a host queue was told to make before it runs what is sent to it
/// from then on ([`behind`]): for the copy queue's fence.
pub(crate) const WAIT_COPY: u8 = 1;
/// For the other host queue's fence.
pub(crate) const WAIT_OTHER: u8 = 2;
/// The compute queue's, for the relay's fetch of card copies.
pub(crate) const WAIT_FETCH: u8 = 4;

/// The waits (`WAIT_`) put on each host queue since a submission's first
/// lists were last sent to it.
static WAITS: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];

/// Host queue `queue` was told to make the wait `what` (a `WAIT_`): the
/// next submission sent to it stands behind it. With the sums on only.
pub(crate) fn behind(queue: usize, what: u8) {
    if times() {
        WAITS[queue].fetch_or(what, Ordering::Relaxed);
    }
}

/// What a submission stood behind, for the report: the waits `behind`
/// (`WAIT_` bits) put on its queue ahead of it.
fn behind_name(behind: u8) -> &'static str {
    match behind {
        0 => "no wait put on the queue",
        WAIT_COPY => "behind a wait for the copy queue",
        WAIT_OTHER => "behind a wait for the other queue",
        WAIT_FETCH => "behind a wait for the relay's fetch",
        _ => "behind waits of several kinds",
    }
}

/// How lists came to their queue: the submission they were sent as, by a
/// number of its own (0: none taken); what the queue's clock read before
/// the call that sent its first lists (0: not read); and the waits put on
/// the queue ahead of them (`WAIT_` bits).
#[derive(Clone, Copy, Default)]
pub(crate) struct Sending {
    submission: u64,
    clock: u64,
    behind: u8,
}

impl Sending {
    /// A submission about to go to host queue `queue`.
    fn now(host: &crate::host::Host, queue: usize) -> Self {
        static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
        Sending {
            submission: SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1,
            clock: host.queue_clock(queue).map_or(0, |(now, _)| now),
            behind: WAITS[queue].swap(0, Ordering::Relaxed),
        }
    }
}

thread_local! {
    /// How the submission this thread prepares was sent, from its first
    /// lists' send on.
    static SENT: Cell<Sending> = const { Cell::new(Sending { submission: 0, clock: 0, behind: 0 }) };
}

/// Before lists of the submission this thread prepares go to host queue
/// `queue`: noted at the first of them, for the time between lists
/// ([`between`]). With the sums on only.
pub(crate) fn sending(host: &crate::host::Host, queue: usize) {
    if !times() {
        return;
    }
    if SENT.get().submission == 0 {
        SENT.set(Sending::now(host, queue));
    } else {
        // A wait put between a submission's sends holds lists inside it,
        // not the next submission.
        WAITS[queue].store(0, Ordering::Relaxed);
    }
}

/// What [`sending`] noted for the submission this thread prepared, for its
/// flight, which lands its lists with it ([`landed`]).
pub(crate) fn sent_at() -> Sending {
    SENT.take()
}

/// In a submission's preparing on host queue `queue`, once the lists of
/// the layer's own that run before its title list of place `run` (in the
/// order they run) are recorded: those not placed yet are placed there.
pub(crate) fn layers_before(run: usize, queue: usize) {
    if !on() {
        return;
    }
    LAYERS.with(|layers| {
        for layer in layers.borrow_mut().iter_mut().filter(|x| !x.ahead && x.at.is_none()) {
            (layer.at, layer.queue) = (Some(run), queue);
        }
    });
}

/// At the end of a submission's preparing on host queue `queue`, with
/// `runs` title lists: the lists of the layer's own it recorded, those not
/// placed yet behind every title list, in the order the queues run them
/// (the sends ahead first). For its flight, which lands them
/// ([`layers_landed`]).
pub(crate) fn layers_sent(runs: usize, queue: usize) -> Vec<Layer> {
    if !on() {
        return Vec::new();
    }
    layers_before(runs, queue);
    let mut layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    layers.sort_by_key(|l| (l.at.unwrap_or(0), !l.ahead));
    layers
}

/// At the end of a submission waited for at once, once it has run: the
/// lists of the layer's own it recorded are not read, as its title lists
/// are not.
pub(crate) fn layers_unread() {
    if !on() {
        return;
    }
    SENT.take();
    let layers = LAYERS.with(|l| std::mem::take(&mut *l.borrow_mut()));
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(layers);
}

/// As a flight lands, before its title list of place `run` in the order
/// they ran (`usize::MAX`: behind the last): its lists of the layer's own
/// that ran before it ([`layers_sent`]), each as [`landed`] lands a list.
/// `sent`: the flight's [`sent_at`].
pub(crate) fn layers_landed(layers: &mut Vec<Layer>, run: usize, sent: Sending) {
    if layers.is_empty() {
        return;
    }
    let n = layers.iter().take_while(|l| l.at.unwrap_or(0) <= run).count();
    let done: Vec<Layer> = layers.drain(..n).collect();
    for layer in &done {
        landed_on(layer.queue, &layer.zones, if layer.ahead { layer.sent } else { sent });
    }
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).extend(done);
}

/// A host queue's row in the profiler, and when the profiler was last told
/// what the queue's clock reads.
struct Row {
    row: larp_tracy::CardRow,
    synced: Mutex<std::time::Instant>,
}

/// Host queue `queue`'s row, made at its first use; the profiler is told
/// the clock's reading again every second.
fn row(queue: usize) -> Option<&'static larp_tracy::CardRow> {
    static ROWS: [OnceLock<Option<Row>>; 2] = [const { OnceLock::new() }; 2];
    let host = crate::host::host()?;
    let row = ROWS[queue]
        .get_or_init(|| {
            let made = host.queue_clock(queue).and_then(|(now, hz)| {
                let name = ["card: graphics queue", "card: compute queue"][queue];
                larp_tracy::CardRow::new(name, now as i64, (1e9 / hz.max(1) as f64) as f32)
            });
            if made.is_none() {
                tracing::warn!(queue, "card time zones: none for this queue; its clock could not be read against ours");
            }
            made.map(|row| Row { row, synced: Mutex::new(std::time::Instant::now()) })
        })
        .as_ref()?;
    let mut synced = row.synced.lock().unwrap_or_else(|e| e.into_inner());
    if synced.elapsed().as_secs() >= 1
        && let Some((now, _)) = host.queue_clock(queue)
    {
        row.row.sync(now as i64);
        *synced = std::time::Instant::now();
    }
    Some(&row.row)
}

/// After the card ran `list` on host queue `queue`, lists in the order it
/// ran them: the list's zones, to the profiler. `sent`: how the list's
/// submission was sent ([`sent_at`]).
pub(crate) fn landed(queue: usize, list: &HostList, sent: Sending) {
    // A list its submission left out did not run: its timestamps were not
    // taken (`crate::queues::fewer_lists`).
    if !on() || list.left_out() {
        return;
    }
    landed_on(queue, &list.zones, sent);
}

/// [`landed`] for a list whose marks are `zones`.
fn landed_on(queue: usize, zones: &OnList, sent: Sending) {
    let m = zones.marks();
    let Some(stamps) = m.stamps.as_ref().filter(|_| m.closed == m.marks.len() + 1) else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied `closed` timestamps
    // into; the run is over.
    let t = unsafe { std::slice::from_raw_parts(stamps.at, m.closed + usize::from(m.probed)) };
    if times() {
        sum(queue, &m.marks, t);
        if passes() {
            pass_sum(queue, zones.base.load(Ordering::Relaxed), &m.marks, t);
        }
        // The list's end: its close, or behind the read-back a close that
        // measured it took first, so that the time to the next list holds
        // one read-back as any list's does.
        let mut end = t[m.closed - 1];
        if m.probed {
            READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()).add(t[m.closed].saturating_sub(end));
            end = end.max(t[m.closed]);
        }
        SPANS[queue].lock().unwrap_or_else(|e| e.into_inner()).spans.push(Span {
            start: t[0],
            end,
            sent,
            last: m.marks[m.marks.len() - 1].name.clone(),
            first: if trace().is_some() { m.marks[0].name.clone() } else { Cow::Borrowed("") },
            marks: m.marks.len(),
        });
    }
    if !larp_tracy::ON || !larp_tracy::connected() {
        return;
    }
    let Some(row) = row(queue) else {
        return;
    };
    let same = |a: Option<&str>, b: Option<&str>| a.map(str::as_ptr) == b.map(str::as_ptr);
    let mut i = 0;
    while i < m.marks.len() {
        let scope = m.marks[i].scope;
        let end = (i + 1..m.marks.len()).find(|&j| !same(m.marks[j].scope, scope)).unwrap_or(m.marks.len());
        if let Some(scope) = scope {
            row.begin(scope, t[i] as i64);
        }
        for k in i..end {
            row.begin(&m.marks[k].name, t[k] as i64);
            row.end(t[k + 1] as i64);
        }
        if scope.is_some() {
            row.end(t[end] as i64);
        }
        i = end;
    }
}

/// What the card's time by what ran holds of one kind of work on one queue
/// since the last report: its stretches, their ticks, the longest one's.
#[derive(Default, Clone, Copy)]
struct Sum {
    stretches: u64,
    ticks: u64,
    longest: u64,
}

/// [`Sum`]s by mark name, per host queue.
static SUMS: [Mutex<Option<std::collections::HashMap<String, Sum>>>; 2] = [const { Mutex::new(None) }; 2];

/// Adds a landed list's stretches to the sums of `queue`.
fn sum(queue: usize, marks: &[Mark], t: &[u64]) {
    let mut sums = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(Default::default);
    for (k, mark) in marks.iter().enumerate() {
        let ticks = t[k + 1].saturating_sub(t[k]);
        let s = match sums.get_mut(mark.name.as_ref()) {
            Some(s) => s,
            None => sums.entry(mark.name.as_ref().to_owned()).or_default(),
        };
        s.stretches += 1;
        s.ticks += ticks;
        s.longest = s.longest.max(ticks);
    }
}

/// The name of the time on a queue between its lists ([`between`]).
const BETWEEN: &str = "between lists";

/// A list landed on a host queue: its first and last timestamp, how it was
/// sent, and the name of its last mark.
struct Span {
    start: u64,
    end: u64,
    sent: Sending,
    last: Cow<'static, str>,
    /// For the trace ([`trace`]): its first mark and how many it has.
    first: Cow<'static, str>,
    marks: usize,
}

/// `LARP_CARD_TRACE=<file>` (with `LARP_CARD_TIMES`): three of the reports
/// (the 6th, 9th and 12th) also write 80 ms of both queues' lists and of
/// what was sent to the queues ([`event`]) to the file, in the card's
/// time: what stands in each stretch between two lists.
fn trace() -> Option<&'static std::path::Path> {
    static FILE: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    FILE.get_or_init(|| std::env::var_os("LARP_CARD_TRACE").filter(|v| !v.is_empty() && times()).map(Into::into)).as_deref()
}

/// What was sent to the queues since the last report, for the trace: the
/// queue's clock at the call, the queue, the thread and what.
static EVENTS_LOG: Mutex<Vec<(u64, usize, u64, String)>> = Mutex::new(Vec::new());

/// Something is sent to host queue `queue` now (a wait, a signal, lists,
/// tile mappings, a present): noted for the trace.
#[inline]
pub(crate) fn event(queue: usize, what: impl FnOnce() -> String) {
    if trace().is_none() {
        return;
    }
    let Some((clock, _)) = crate::host::host().and_then(|h| h.queue_clock(queue)) else { return };
    // SAFETY: a plain query.
    let thread = u64::from(unsafe { windows::Win32::System::Threading::GetCurrentThreadId() });
    EVENTS_LOG.lock().unwrap_or_else(|e| e.into_inner()).push((clock, queue, thread, what()));
}

/// The trace of one report, before the spans are summed.
fn trace_write() {
    static REPORTS: AtomicU64 = AtomicU64::new(0);
    let Some(file) = trace() else { return };
    let events = std::mem::take(&mut *EVENTS_LOG.lock().unwrap_or_else(|e| e.into_inner()));
    let n = REPORTS.fetch_add(1, Ordering::Relaxed) + 1;
    if ![6, 9, 12].contains(&n) {
        return;
    }
    let Some(hz) = crate::host::host().and_then(|h| h.queue_clock(0)).map(|(_, hz)| hz).filter(|&hz| hz != 0) else { return };
    let mut rows: Vec<(u64, String)> = Vec::new();
    let mut from = u64::MAX;
    for queue in 0..2 {
        let spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(lo), Some(hi)) = (spans.spans.iter().map(|s| s.start).min(), spans.spans.iter().map(|s| s.end).max()) {
            from = from.min(lo + (hi - lo) / 3);
        }
    }
    if from == u64::MAX {
        return;
    }
    let to = from + hz * 80 / 1000;
    let ms = |t: u64| (t as f64 - from as f64) * 1e3 / hz as f64;
    for queue in 0..2 {
        let spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
        let mut sorted: Vec<&Span> = spans.spans.iter().collect();
        sorted.sort_unstable_by_key(|s| s.start);
        let mut reach = 0;
        for s in sorted {
            if s.start >= from && s.start < to {
                let gap = if reach != 0 && s.start > reach { ms(s.start) - ms(reach) } else { 0.0 };
                rows.push((
                    s.start,
                    format!(
                        "{:9.3} {} LIST  took {:7.3} gap-before {:6.3} sub {} sent-at {:9.3} behind {} marks {} [{} .. {}]",
                        ms(s.start),
                        ["G", "C"][queue],
                        ms(s.end) - ms(s.start),
                        gap,
                        s.sent.submission,
                        if s.sent.clock == 0 { f64::NAN } else { ms(s.sent.clock) },
                        s.sent.behind,
                        s.marks,
                        s.first,
                        s.last
                    ),
                ));
            }
            reach = reach.max(s.end);
        }
    }
    // (Events up to 40 ms before the window: what the lists were sent with.)
    for (clock, queue, thread, what) in events {
        if clock + hz * 40 / 1000 >= from && clock < to {
            rows.push((clock, format!("{:9.3} {} event thread {thread} {what}", ms(clock), ["G", "C"][queue])));
        }
    }
    rows.sort_by_key(|r| r.0);
    let mut text = format!("=== report {n}: 80 ms of the card's time, ms from the window's start ===\n");
    for (_, row) in rows {
        text.push_str(&row);
        text.push('\n');
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(file) {
        let _ = f.write_all(text.as_bytes());
    }
}

/// A host queue's lists landed since the last report, and of those before
/// the one that reached furthest: its last timestamp, its last mark and
/// its submission.
struct Spans {
    spans: Vec<Span>,
    reach: u64,
    last: Cow<'static, str>,
    submission: u64,
}

/// [`Spans`] per host queue.
static SPANS: [Mutex<Spans>; 2] =
    [const { Mutex::new(Spans { spans: Vec::new(), reach: 0, last: Cow::Borrowed(""), submission: 0 }) }; 2];

/// The time on a host queue that no landed list's timestamps cover
/// ([`between`]).
#[derive(Default)]
struct Gaps {
    all: Sum,
    /// Between two lists of one submission.
    inside: Sum,
    /// Before a submission's first list, until the submission was sent:
    /// the queue had nothing to run.
    unsent: Sum,
    /// Before a submission's first list, from when it was sent; and by the
    /// waits put on the queue ahead of the submission (`WAIT_` bits).
    sent: Sum,
    sent_behind: [Sum; 8],
    /// Of `sent_behind`, the stretches before a submission sent less than
    /// [`SENT_LATE_MS`] before the list ahead of it ended, or after: what
    /// the queue was told to wait for may still have been running.
    sent_late: [Sum; 8],
    /// By the same waits: how long a submission had been sent when the
    /// list ahead of it ended, of those sent before that.
    sent_lead: [Sum; 8],
    /// Before a submission's first list, when it was sent not read.
    unknown: Sum,
    /// `inside` and `sent`, by the last kind of work before the stretch.
    after: std::collections::HashMap<String, Sum>,
    /// `inside` (0) and `sent` by the waits ahead (1 + `WAIT_` bits), by
    /// the stretch's length: under 20 us, 100 us, 500 us, and longer.
    sizes: [[Sum; 4]; 9],
}

impl Sum {
    fn add(&mut self, ticks: u64) {
        if ticks > 0 {
            self.stretches += 1;
            self.ticks += ticks;
            self.longest = self.longest.max(ticks);
        }
    }
}

/// A submission sent less than this before the list ahead of it ended is
/// counted apart ([`Gaps`]): the copies and the other queue's work it was
/// put behind are sent just ahead of it, and take about this long or less.
const SENT_LATE_MS: u64 = 1;

/// The time on host queue `queue` since the last report that no landed
/// list's timestamps cover: each stretch from the end of one list to the
/// start of the next, in the order of their timestamps, by how the next
/// came to the queue ([`Gaps`]). The clock at a send is read on the
/// sending thread before the call that sends, so what the host's own
/// queueing of the call takes counts as time the queue had the list.
/// `late`: [`SENT_LATE_MS`] in the queue's ticks.
fn between(queue: usize, late: u64) -> Gaps {
    let mut spans = SPANS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let mut landed = std::mem::take(&mut spans.spans);
    landed.sort_unstable_by_key(|s| s.start);
    let mut gaps = Gaps::default();
    for s in landed {
        if spans.reach != 0 && s.start > spans.reach {
            let gap = s.start - spans.reach;
            gaps.all.add(gap);
            let size = |ticks: u64| match ticks {
                t if t < late / 50 => 0,
                t if t < late / 10 => 1,
                t if t < late / 2 => 2,
                _ => 3,
            };
            let had = if s.sent.submission != 0 && s.sent.submission == spans.submission {
                gaps.inside.add(gap);
                gaps.sizes[0][size(gap)].add(gap);
                gap
            } else if s.sent.clock == 0 {
                gaps.unknown.add(gap);
                0
            } else {
                let cut = s.sent.clock.clamp(spans.reach, s.start);
                gaps.unsent.add(cut - spans.reach);
                gaps.sent.add(s.start - cut);
                let behind = usize::from(s.sent.behind & 7);
                gaps.sent_behind[behind].add(s.start - cut);
                gaps.sizes[1 + behind][size(s.start - cut)].add(s.start - cut);
                let lead = spans.reach.saturating_sub(s.sent.clock);
                gaps.sent_lead[behind].add(lead);
                if lead < late {
                    gaps.sent_late[behind].add(s.start - cut);
                }
                s.start - cut
            };
            if had > 0 {
                match gaps.after.get_mut(spans.last.as_ref()) {
                    Some(sum) => sum.add(had),
                    None => gaps.after.entry(spans.last.as_ref().to_owned()).or_default().add(had),
                }
            }
        }
        if s.end >= spans.reach {
            (spans.reach, spans.last, spans.submission) = (s.end, s.last, s.sent.submission);
        }
    }
    gaps
}

/// With `LARP_CARD_TIMES`, behind the frame line: the card's time since
/// the last report by what ran, over the frames presented since. Per queue the sum of all
/// stretches a frame and the marks full lists did not take; then the
/// heaviest forty kinds of both queues with their milliseconds a frame,
/// stretches a frame and longest stretch, the time between lists
/// ([`between`]) among them but not in the queue's sum (all of it, its
/// parts, what the lists' read-backs took by those measured, and on the
/// graphics queue the three heaviest kinds of work that the time a list
/// was the queue's and not begun followed); then the draws
/// summed over all pipelines by the program of their last stage, the
/// heaviest thirty.
pub(crate) fn report() {
    if !times() {
        return;
    }
    foreign_landed();
    trace_write();
    let frames = FRAMES.swap(0, Ordering::Relaxed).max(1) as f64;
    let mut all: Vec<(f64, f64, f64, String)> = Vec::new();
    let mut queues = [(0.0, 0); 2];
    // The draws again by the program of their last stage: one pixel
    // program is in many pipelines, each too light for the forty.
    let mut last_stage: std::collections::HashMap<String, f64> = Default::default();
    // Per queue, by the waits put on it: how its submissions stood.
    let mut stood: Vec<String> = Vec::new();
    // On the graphics queue, the time a list was the queue's and not begun,
    // by the last kind of work before it: all of them.
    let mut afters: Vec<String> = Vec::new();
    // The time between lists by the stretches' lengths.
    let mut sized: Vec<String> = Vec::new();
    // With `passes`: per queue its sums by event, in ms.
    let mut by_pass: Vec<PassMs> = Vec::new();
    for queue in 0..2 {
        let hz = crate::host::host().and_then(|h| h.queue_clock(queue)).map(|(_, hz)| hz).filter(|&hz| hz != 0);
        let gaps = between(queue, hz.map_or(0, |hz| hz * SENT_LATE_MS / 1000));
        let Some(sums) = SUMS[queue].lock().unwrap_or_else(|e| e.into_inner()).take() else {
            continue;
        };
        let Some(hz) = hz else {
            continue;
        };
        let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64;
        if passes() {
            let sums = std::mem::take(&mut *PASS_SUMS[queue].lock().unwrap_or_else(|e| e.into_inner()));
            by_pass.push(PassMs::new(queue, sums, &ms, frames, ms(gaps.all.ticks) / frames));
        }
        queues[queue] = (sums.values().map(|s| ms(s.ticks)).sum::<f64>() / frames, sums.len());
        let tag = ["", " (compute queue)"][queue];
        for (name, s) in &sums {
            if let Some(programs) = name.strip_prefix(DRAWS) {
                let last = programs.rsplit(" + ").next().unwrap_or(programs);
                *last_stage.entry(last.to_owned()).or_default() += ms(s.ticks) / frames;
            }
        }
        all.extend(
            sums.into_iter()
                .map(|(name, s)| (ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), format!("{name}{tag}"))),
        );
        let mut gap = |s: Sum, name: String| {
            if s.stretches > 0 {
                all.push((ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), name));
            }
        };
        for (class, sizes) in gaps.sizes.iter().enumerate() {
            if sizes.iter().any(|s| s.stretches > 0) {
                let name = if class == 0 { "lists of one submission" } else { behind_name(class as u8 - 1) };
                let parts: Vec<String> = sizes
                    .iter()
                    .zip(["under 20 us", "under 100 us", "under 500 us", "longer"])
                    .map(|(s, size)| format!("{size} {:.3} ms in {:.1}", ms(s.ticks) / frames, s.stretches as f64 / frames))
                    .collect();
                sized.push(format!("{name}{tag}: {}", parts.join(", ")));
            }
        }
        gap(gaps.all, format!("{BETWEEN}{tag}"));
        gap(gaps.inside, format!("{BETWEEN}: lists of one submission{tag}"));
        gap(gaps.unsent, format!("{BETWEEN}: a submission not yet sent{tag}"));
        gap(gaps.sent, format!("{BETWEEN}: a submission sent and not begun{tag}"));
        for (behind, s) in gaps.sent_behind.into_iter().enumerate() {
            if s.stretches > 0 {
                let (late, lead) = (gaps.sent_late[behind], gaps.sent_lead[behind]);
                stood.push(format!(
                    "{}{tag} {:.3} ms in {:.1} stretches, of them {:.3} ms in {:.1} before a submission sent under \
                     {SENT_LATE_MS} ms before the list ahead of it ended or after; {:.1} were sent before that, by {:.2} \
                     ms on average and {:.2} at most",
                    behind_name(behind as u8),
                    ms(s.ticks) / frames,
                    s.stretches as f64 / frames,
                    ms(late.ticks) / frames,
                    late.stretches as f64 / frames,
                    lead.stretches as f64 / frames,
                    ms(lead.ticks) / lead.stretches.max(1) as f64,
                    ms(lead.longest),
                ));
            }
            gap(s, format!("{BETWEEN}: a submission sent and not begun, {}{tag}", behind_name(behind as u8)));
        }
        gap(gaps.unknown, format!("{BETWEEN}: when a submission was sent not read{tag}"));
        // What the read-backs of all the lists took, by those measured.
        let mut read = std::mem::take(&mut *READ_BACKS[queue].lock().unwrap_or_else(|e| e.into_inner()));
        (read.ticks, read.stretches) = (read.ticks * PROBE_EVERY, read.stretches * PROBE_EVERY);
        gap(read, format!("{BETWEEN}: the lists' read-backs of their timestamps, by one in {PROBE_EVERY} measured{tag}"));
        if queue == crate::queues::GRAPHICS {
            let mut after: Vec<(String, Sum)> = gaps.after.into_iter().collect();
            after.sort_by_key(|(_, s)| std::cmp::Reverse(s.ticks));
            // All of them on a line of their own, the three heaviest among
            // the forty too.
            afters.extend(after.iter().filter(|(_, s)| s.stretches > 0).map(|(name, s)| {
                format!("{name} {:.3} ({:.1}, {:.3})", ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest))
            }));
            for (name, s) in after.into_iter().take(3) {
                gap(s, format!("{BETWEEN}: a list the queue had and not begun, after {name}"));
            }
        }
    }
    crate::bench::card(queues[0].0, queues[1].0, frames);
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let heaviest: Vec<String> =
        all.iter().take(40).map(|(ms, n, longest, name)| format!("{name} {ms:.3} ({n:.1}, {longest:.3})")).collect();
    let mut last_stage: Vec<(String, f64)> = last_stage.into_iter().collect();
    last_stage.sort_by(|a, b| b.1.total_cmp(&a.1));
    let draws: Vec<String> = last_stage.iter().take(30).map(|(name, ms)| format!("{name} {ms:.3}")).collect();
    tracing::info!(
        "the card's time by what ran (LARP_CARD_TIMES), per frame over {frames:.0} frames: graphics queue {:.2} ms in {} kinds, compute \
         queue {:.2} ms in {} kinds, {:.1} marks not taken (list full); the heaviest as ms a frame (stretches a \
         frame, the longest stretch in ms): {}; the draws of all pipelines by their last stage's program (the pixel \
         program where there is one), the heaviest thirty of {} as ms a frame: {}",
        queues[0].0,
        queues[0].1,
        queues[1].0,
        queues[1].1,
        FULL.swap(0, Ordering::Relaxed) as f64 / frames,
        heaviest.join("; "),
        last_stage.len(),
        draws.join("; ")
    );
    // The layer's own lists, every kind (most are too light for the forty):
    // how often they run says how many lists and sends of the layer's a
    // frame has.
    let layers: Vec<String> = all
        .iter()
        .filter(|(_, _, _, name)| name.starts_with("layer: "))
        .map(|(ms, n, longest, name)| format!("{name} {ms:.3} ({n:.1}, {longest:.3})"))
        .collect();
    tracing::info!(
        "the layer's own work by kind (LARP_CARD_TIMES), as ms a frame (stretches a frame, the longest stretch in \
         ms): {}; the time a list was the graphics queue's and not begun, by the last kind of work before it: {}",
        layers.join("; "),
        afters.join("; ")
    );
    if passes() {
        passes_report(by_pass, frames);
    }
    crate::framewaits::report(frames);
    crate::queues::lists_report(frames);
    crate::tablefill::report(frames);
    crate::descriptor::stage::ways::report(frames);
    if !sized.is_empty() {
        tracing::info!(
            "the time between lists by the stretch's length (LARP_CARD_TIMES), per frame over {frames:.0} frames: {}",
            sized.join("; ")
        );
    }
    if !stood.is_empty() {
        tracing::info!(
            "the time submissions stood sent and not begun (LARP_CARD_TIMES), per frame over {frames:.0} frames, by the \
             waits put on their queue ahead of them: {}",
            stood.join("; ")
        );
    }
}

/// What the name of a graphics pipeline's work starts with ([`pipeline`];
/// [`report`] finds the draws by it).
const DRAWS: &str = "draws: ";

/// What a pipeline's work goes under: its programs, each by [`program`]
/// and joined by " + ". Made once per pipeline and kept.
pub(crate) fn pipeline(p: &crate::pipeline::host::HostPipeline) -> Cow<'static, str> {
    Cow::Borrowed(p.card_name.get_or_init(|| {
        let programs: Vec<Cow<'static, str>> = p.stages.iter().map(|s| program(s.shader.stage, &s.shader.hash)).collect();
        let text = match (p.compute, programs.is_empty()) {
            (true, true) => "dispatches".to_owned(),
            (true, false) => programs.join(" + "),
            (false, true) => "draws".to_owned(),
            (false, false) => format!("{DRAWS}{}", programs.join(" + ")),
        };
        Box::leak(text.into_boxed_str())
    }))
}

/// A program's name in a mark: the name the names file gives its hash
/// (`LARP_SHADER_NAMES`: a file of lines `hash<TAB>name`, read once),
/// else its stage and hash. With the sums on, the stage and hash follow a
/// name: the sums are read to find a program by.
pub(crate) fn program(stage: &str, hash: &str) -> Cow<'static, str> {
    static NAMES: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let text = std::env::var_os("LARP_SHADER_NAMES").and_then(|path| std::fs::read_to_string(path).ok());
        text.iter()
            .flat_map(|t| t.lines())
            .filter_map(|line| {
                let mut columns = line.split('\t');
                let (hash, name) = (columns.next()?, columns.next()?);
                (!name.is_empty()).then(|| (hash.to_owned(), name.to_owned()))
            })
            .collect()
    });
    match names.get(hash) {
        Some(name) if times() => Cow::Owned(format!("{name} [{stage} {hash}]")),
        Some(name) => Cow::Owned(name.clone()),
        None => Cow::Owned(format!("{stage} {hash}")),
    }
}

// By the title's PIX events (`LARP_CARD_PASSES`, [`passes`]).
//
// The title names its render passes with PIX events on its lists
// (`BeginEvent`/`EndEvent`, decoded by `crate::pix`) and, some titles, on
// its queues around its submissions. With the switch on, each event open
// on a list is a path of [`TREE`] ("Frame/Shadows/Cascade0"), every mark
// carries the path open where it was taken, and a landed list's stretches
// are also summed by path ([`pass_sum`]), under the path open on the
// title's queue when it was given the list ([`under`]).
//
// An event's begin and end take a mark of their own ([`pass_edge`]), so a
// stretch never spans an event's edge: the clears, copies and barriers the
// title records in an event before its first draw are the event's. An
// edge with no draw or dispatch since the edge before takes no second
// timestamp unless the two are one event's begin and end (an event of
// copies or clears alone is timed).
//
// Marks also carry the set of targets of their draws ([`targets`]): the
// grouping that is left when a title names no events.

/// A path of events: its last name under its parent path.
struct Node {
    parent: u32,
    name: Box<str>,
    children: std::collections::HashMap<Box<str>, u32>,
}

/// The paths of events seen, by number; 0 is no event.
static TREE: RwLock<Vec<Node>> = RwLock::new(Vec::new());

/// Paths kept at most: an event past them goes under its parent.
const PATHS: usize = 8192;

/// The path of an event named `name` begun under the path `parent`.
pub(crate) fn pass_under(parent: u32, name: &str) -> u32 {
    let name = name.trim();
    let name = if name.is_empty() { "(unnamed)" } else { name };
    let name = match name.char_indices().nth(80) {
        Some((at, _)) => &name[..at],
        None => name,
    };
    {
        let tree = TREE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(&id) = tree.get(parent as usize).and_then(|n| n.children.get(name)) {
            return id;
        }
    }
    let mut tree = TREE.write().unwrap_or_else(|e| e.into_inner());
    if tree.is_empty() {
        tree.push(Node { parent: 0, name: "".into(), children: Default::default() });
    }
    if let Some(&id) = tree[parent as usize].children.get(name) {
        return id;
    }
    if tree.len() >= PATHS {
        return parent;
    }
    let id = tree.len() as u32;
    tree.push(Node { parent, name: name.into(), children: Default::default() });
    tree[parent as usize].children.insert(name.into(), id);
    id
}

/// The names of path `id`, outermost first.
fn pass_names(tree: &[Node], mut id: u32) -> Vec<&str> {
    let mut names = Vec::new();
    while id != 0 && (id as usize) < tree.len() {
        names.push(&*tree[id as usize].name);
        id = tree[id as usize].parent;
    }
    names.reverse();
    names
}

/// Path `pass` of a list under path `base` of its queue.
fn pass_join(base: u32, pass: u32) -> u32 {
    if base == 0 || pass == 0 {
        return base | pass;
    }
    let names: Vec<String> = {
        let tree = TREE.read().unwrap_or_else(|e| e.into_inner());
        pass_names(&tree, pass).into_iter().map(str::to_owned).collect()
    };
    names.iter().fold(base, |under, name| pass_under(under, name))
}

/// Events begun on lists and on queues, and markers set, since the last
/// report; the deepest nesting seen.
static EVENTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DEEPEST: AtomicU32 = AtomicU32::new(0);

/// The title's calls of a PIX method on a list or queue that hold a name
/// or a timing marker (set marker, begin event, GPU marker, timing
/// marker), decoded or not: since the last report, and since the start.
static CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title called one.
#[inline]
pub(crate) fn pix_called() {
    if passes() {
        CALLS[0].fetch_add(1, Ordering::Relaxed);
        CALLS[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// What dispatches go under by set of targets until their program is
/// known to write a texture ([`writes`]).
pub(crate) const DISPATCHES: &str = "dispatches";

/// By program (a mark's name): the first texture it was seen to write
/// with unordered access, as "dispatches writing 2224x1248 RGBA16F".
static WRITES: RwLock<Option<std::collections::HashMap<String, String>>> = RwLock::new(None);

/// The work last marked on `list` binds a texture for unordered access,
/// described by `texture`: a dispatch's program is noted with the first
/// such texture, and its time by set of targets goes under it.
pub(crate) fn writes(list: &HostList, texture: impl FnOnce() -> String) {
    let marks = list.zones.marks();
    let Some(mark) = marks.marks.last().filter(|m| !m.name.starts_with(DRAWS) && !m.name.starts_with("layer: ")) else {
        return;
    };
    if WRITES.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains_key(mark.name.as_ref())) {
        return;
    }
    let group = format!("{DISPATCHES} writing {}", texture());
    WRITES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .entry(mark.name.as_ref().to_owned())
        .or_insert(group);
}

/// The title set a PIX marker (no event) on a list or queue.
pub(crate) fn pass_marker() {
    EVENTS[2].fetch_add(1, Ordering::Relaxed);
}

/// What an edge's mark is named: its stretch is what the title recorded
/// from an event's begin or end to the next draw or dispatch.
const EDGE: &str = "PIX event begin or end, before a draw or dispatch";

/// The title began (`begin`, `depth` deep) or ended an event on `list`:
/// `pass` is the path open from here on. Also for the events still open
/// where a list goes on in a new host list. With [`passes`] only.
pub(crate) fn pass_edge(list: &HostList, pass: u32, begin: Option<u32>) {
    let zones = &list.zones;
    if let Some(depth) = begin {
        EVENTS[0].fetch_add(1, Ordering::Relaxed);
        DEEPEST.fetch_max(depth, Ordering::Relaxed);
    }
    zones.pass.store(pass, Ordering::Relaxed);
    let key = EDGE.as_ptr() as u64 | 1;
    let ended = zones.edge_end.swap(begin.is_none(), Ordering::Relaxed);
    if zones.key.load(Ordering::Relaxed) == key && (ended || begin.is_some()) {
        // Nothing drawn since the last edge: its mark is this path's.
        if let Some(last) = zones.marks().marks.last_mut() {
            last.pass = pass;
            return;
        }
    }
    marked(&list.list, zones, key, SCOPE.get(), Cow::Borrowed(EDGE));
}

/// A list goes on in the new host list `list` with the event of path
/// `pass` open: what the list took so far (its start) is the event's.
pub(crate) fn pass_resume(list: &HostList, pass: u32) {
    list.zones.pass.store(pass, Ordering::Relaxed);
    if let Some(last) = list.zones.marks().marks.last_mut() {
        last.pass = pass;
    }
}

/// The events open on the title's queues, by queue.
static QUEUE_EVENTS: Mutex<Vec<(usize, Vec<u32>)>> = Mutex::new(Vec::new());
/// Whether any queue ever had one.
static QUEUE_EVENTS_SEEN: AtomicBool = AtomicBool::new(false);

/// The title began an event named `name` on its queue `queue`, or ended
/// one (`None`).
pub(crate) fn queue_event(queue: usize, name: Option<&str>) {
    QUEUE_EVENTS_SEEN.store(true, Ordering::Relaxed);
    let mut queues = QUEUE_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    let at = match queues.iter().position(|(q, _)| *q == queue) {
        Some(at) => at,
        None => {
            queues.push((queue, Vec::new()));
            queues.len() - 1
        }
    };
    let open = &mut queues[at].1;
    match name {
        Some(name) => {
            EVENTS[1].fetch_add(1, Ordering::Relaxed);
            if open.len() < 64 {
                open.push(pass_under(open.last().copied().unwrap_or(0), name));
            }
        }
        None => {
            open.pop();
        }
    }
}

/// The title's queue `queue` is given `list`: its events are under the
/// one open on the queue.
pub(crate) fn under<'a>(queue: usize, lists: impl FnOnce() -> Vec<&'a HostList>) {
    if !QUEUE_EVENTS_SEEN.load(Ordering::Relaxed) {
        return;
    }
    let base = {
        let queues = QUEUE_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        queues.iter().find(|(q, _)| *q == queue).and_then(|(_, open)| open.last().copied()).unwrap_or(0)
    };
    if base != 0 {
        for list in lists() {
            list.zones.base.store(base, Ordering::Relaxed);
        }
    }
}

/// The sets of targets seen: their names by number (0: none), and the
/// number by name and by key.
#[derive(Default)]
struct TargetSets {
    names: Vec<String>,
    by_name: std::collections::HashMap<String, u32>,
    by_key: std::collections::HashMap<u64, u32>,
}
static TARGETS: Mutex<Option<TargetSets>> = Mutex::new(None);

/// Before a draw into the set of targets `key` (not 0), or a dispatch
/// (one key for all), is marked on `list`: a new mark if the set is
/// another, named by `name`. With [`passes`] only.
#[inline(always)]
pub(crate) fn targets(list: &HostList, key: u64, name: impl FnOnce() -> String) {
    let zones = &list.zones;
    if zones.targets_key.load(Ordering::Relaxed) == key {
        return;
    }
    zones.targets_key.store(key, Ordering::Relaxed);
    let mut sets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let sets = sets.get_or_insert_with(|| TargetSets { names: vec![String::new()], ..Default::default() });
    let id = match sets.by_key.get(&key) {
        Some(&id) => id,
        None => {
            let name = name();
            let id = match sets.by_name.get(&name) {
                Some(&id) => id,
                None => {
                    let id = sets.names.len() as u32;
                    sets.names.push(name.clone());
                    sets.by_name.insert(name, id);
                    id
                }
            };
            // (Keys are of the targets' addresses: transient ones add up.)
            if sets.by_key.len() >= 16384 {
                sets.by_key.clear();
            }
            sets.by_key.insert(key, id);
            id
        }
    };
    zones.targets.store(id, Ordering::Relaxed);
    zones.key.store(0, Ordering::Relaxed);
}

/// The path that stands for the lists of the layer's own.
const LAYER_PASS: u32 = u32::MAX;

/// The sums by event of one host queue since the last report.
#[derive(Default)]
struct PassSums {
    /// By path: the stretches taken with it innermost.
    own: std::collections::HashMap<u32, Sum>,
    /// By path, the same by the marks' names (ticks).
    kinds: std::collections::HashMap<u32, std::collections::HashMap<String, u64>>,
    /// By set of targets (dispatches by the texture their program
    /// writes, [`writes`]), with the same by the marks' names (ticks).
    targets: std::collections::HashMap<String, (Sum, std::collections::HashMap<String, u64>)>,
}

static PASS_SUMS: [Mutex<Option<PassSums>>; 2] = [const { Mutex::new(None) }; 2];

/// Adds a landed list's stretches to the sums by event of `queue`; `base`
/// is the path its queue had open.
fn pass_sum(queue: usize, base: u32, marks: &[Mark], t: &[u64]) {
    let mut sums = PASS_SUMS[queue].lock().unwrap_or_else(|e| e.into_inner());
    let sums = sums.get_or_insert_with(Default::default);
    let mut joined = (0, base);
    let names = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    let writes = WRITES.read().unwrap_or_else(|e| e.into_inner());
    for (k, mark) in marks.iter().enumerate() {
        let ticks = t[k + 1].saturating_sub(t[k]);
        // (Work of the layer's own inside an event of the title's stays the event's.)
        let layer = mark.pass == 0 && base == 0 && mark.name.starts_with("layer: ");
        let pass = if layer {
            LAYER_PASS
        } else {
            if joined.0 != mark.pass {
                joined = (mark.pass, pass_join(base, mark.pass));
            }
            joined.1
        };
        let s = sums.own.entry(pass).or_default();
        s.stretches += 1;
        s.ticks += ticks;
        s.longest = s.longest.max(ticks);
        let kinds = sums.kinds.entry(pass).or_default();
        match kinds.get_mut(mark.name.as_ref()) {
            Some(k) => *k += ticks,
            None => {
                kinds.insert(mark.name.as_ref().to_owned(), ticks);
            }
        }
        if !layer {
            let set = match names.as_ref().and_then(|t| t.names.get(mark.targets as usize)).filter(|_| mark.targets != 0) {
                Some(name) if name == DISPATCHES => {
                    writes.as_ref().and_then(|w| w.get(mark.name.as_ref())).map_or(DISPATCHES, String::as_str)
                }
                Some(name) => name.as_str(),
                None => "(before a draw or dispatch)",
            };
            if !sums.targets.contains_key(set) {
                sums.targets.insert(set.to_owned(), Default::default());
            }
            let (s, kinds) = sums.targets.get_mut(set).expect("just put there");
            s.stretches += 1;
            s.ticks += ticks;
            s.longest = s.longest.max(ticks);
            match kinds.get_mut(mark.name.as_ref()) {
                Some(k) => *k += ticks,
                None => {
                    kinds.insert(mark.name.as_ref().to_owned(), ticks);
                }
            }
        }
    }
}

/// One queue's sums by event for a report, in ms a frame.
struct PassMs {
    queue: usize,
    /// By path: ms, stretches a frame, longest stretch in ms.
    own: Vec<(u32, f64, f64, f64)>,
    kinds: std::collections::HashMap<u32, Vec<(String, f64)>>,
    /// By set of targets: the same figures, and its heaviest kinds.
    targets: Vec<(String, f64, f64, f64, Vec<(String, f64)>)>,
    between: f64,
}

impl PassMs {
    fn new(queue: usize, sums: Option<PassSums>, ms: &dyn Fn(u64) -> f64, frames: f64, between: f64) -> Self {
        let sums = sums.unwrap_or_default();
        let figures = |(id, s): (u32, Sum)| (id, ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest));
        let heaviest = |kinds: std::collections::HashMap<String, u64>, count: usize| {
            let mut kinds: Vec<(String, f64)> = kinds.into_iter().map(|(n, t)| (n, ms(t) / frames)).collect();
            kinds.sort_by(|a, b| b.1.total_cmp(&a.1));
            kinds.truncate(count);
            kinds
        };
        PassMs {
            queue,
            own: sums.own.into_iter().map(figures).collect(),
            kinds: sums.kinds.into_iter().map(|(id, kinds)| (id, heaviest(kinds, 3))).collect(),
            targets: sums
                .targets
                .into_iter()
                .map(|(name, (s, kinds))| {
                    (name, ms(s.ticks) / frames, s.stretches as f64 / frames, ms(s.longest), heaviest(kinds, 4))
                })
                .collect(),
            between,
        }
    }
}

/// With [`passes`], behind the card's time by what ran: the same time by
/// the title's PIX events, per queue. First how many events the title
/// began a frame and each queue's time in events, in none, in the layer's
/// own lists and between lists; then the heaviest thirty events with what
/// is nested in them; then the heaviest thirty by the innermost event
/// alone, each with its three heaviest kinds of work; then the heaviest
/// twenty sets of targets.
fn passes_report(queues: Vec<PassMs>, frames: f64) {
    let tree = TREE.read().unwrap_or_else(|e| e.into_inner());
    let path = |id: u32| match id {
        0 => "(no event)".to_owned(),
        LAYER_PASS => "(the layer's own lists)".to_owned(),
        id => pass_names(&tree, id).join("/"),
    };
    let events: Vec<f64> = EVENTS.iter().map(|e| e.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let mut totals: Vec<String> = Vec::new();
    // Path, ms with what is nested, own ms, stretches a frame, longest.
    let mut nested: Vec<(String, f64, f64, f64, f64)> = Vec::new();
    let mut innermost: Vec<(f64, String)> = Vec::new();
    let mut sets: Vec<(f64, String)> = Vec::new();
    let mut bench: Vec<(String, f64)> = Vec::new();
    for q in &queues {
        let tag = ["", " (compute queue)"][q.queue];
        let of = |id: u32| q.own.iter().find(|o| o.0 == id).map_or(0.0, |o| o.1);
        let (none, layer) = (of(0), of(LAYER_PASS));
        let all: f64 = q.own.iter().map(|o| o.1).sum();
        totals.push(format!(
            "{} queue {:.2} ms in events, {none:.2} in no event, {layer:.2} in the layer's own lists, {:.2} between lists (the card idle, or lists that take no timestamps)",
            ["graphics", "compute"][q.queue],
            all - none - layer,
            q.between
        ));
        bench.push((format!("(no event){tag}"), none));
        bench.push((format!("(the layer's own lists){tag}"), layer));
        bench.push((format!("(between lists){tag}"), q.between));
        // With what is nested: each path's own figures go to its parents.
        let mut with: std::collections::HashMap<u32, (f64, f64, f64, f64)> = Default::default();
        for &(id, ms, n, longest) in &q.own {
            if id == 0 || id == LAYER_PASS {
                continue;
            }
            with.entry(id).or_default().1 = ms;
            let mut at = id;
            while at != 0 && (at as usize) < tree.len() {
                let w = with.entry(at).or_default();
                (w.0, w.2, w.3) = (w.0 + ms, w.2 + n, w.3.max(longest));
                at = tree[at as usize].parent;
            }
        }
        for (id, (ms, own, n, longest)) in with {
            nested.push((format!("{}{tag}", path(id)), ms, own, n, longest));
        }
        for &(id, ms, n, longest) in &q.own {
            let kinds: Vec<String> =
                q.kinds.get(&id).into_iter().flatten().map(|(name, ms)| format!("{name} {ms:.3}")).collect();
            innermost.push((ms, format!("{}{tag} {ms:.3} ({n:.1}, {longest:.3}) [{}]", path(id), kinds.join(", "))));
        }
        for (name, ms, n, longest, kinds) in &q.targets {
            let kinds: Vec<String> = kinds.iter().map(|(name, ms)| format!("{name} {ms:.3}")).collect();
            sets.push((*ms, format!("{name}{tag} {ms:.3} ({n:.1}, {longest:.3}) [{}]", kinds.join(", "))));
        }
    }
    nested.sort_by(|a, b| b.1.total_cmp(&a.1));
    innermost.sort_by(|a, b| b.0.total_cmp(&a.0));
    sets.sort_by(|a, b| b.0.total_cmp(&a.0));
    bench.extend(nested.iter().take(60).map(|n| (n.0.clone(), n.1)));
    // (No event at all: the sets of targets stand for the passes.)
    if nested.is_empty() {
        for q in &queues {
            let tag = ["", " (compute queue)"][q.queue];
            bench.extend(q.targets.iter().map(|t| (format!("{}{tag}", t.0), t.1)));
        }
    }
    crate::bench::passes(&bench, frames);
    let paths = tree.len().saturating_sub(1);
    let calls = (CALLS[0].swap(0, Ordering::Relaxed) as f64 / frames, CALLS[1].load(Ordering::Relaxed));
    let said = if events[0] + events[1] == 0.0 && nested.is_empty() {
        "the title began NO PIX event on a list or queue in these frames (see the sets of targets); "
    } else {
        ""
    };
    tracing::info!(
        "the card's time by the title's PIX events (LARP_CARD_PASSES), per frame over {frames:.0} frames: {said}{:.1} calls of the title's with a PIX name or timing marker ({} since the start), {:.1} events begun on lists, {:.1} on queues, {:.1} markers set, nested {} deep at most, {paths} event paths so far; {}; the heaviest thirty events with what is nested in them, as ms a frame (of it the event's own, nothing nested; stretches a frame; the longest stretch in ms): {}",
        calls.0,
        calls.1,
        events[0],
        events[1],
        events[2],
        DEEPEST.load(Ordering::Relaxed),
        totals.join("; "),
        nested
            .iter()
            .take(30)
            .map(|(name, ms, own, n, longest)| format!("{name} {ms:.3} (own {own:.3}; {n:.1}; {longest:.3})"))
            .collect::<Vec<_>>()
            .join("; ")
    );
    tracing::info!(
        "the card's time by innermost PIX event (LARP_CARD_PASSES), the heaviest thirty of {} as ms a frame (stretches a frame, the longest stretch in ms) [its three heaviest kinds of work]: {}",
        innermost.len(),
        innermost.iter().take(30).map(|i| i.1.as_str()).collect::<Vec<_>>().join("; ")
    );
    tracing::info!(
        "the card's time by set of targets (LARP_CARD_PASSES; dispatches by the first texture their program was seen to write), the heaviest thirty of {} as ms a frame (stretches a frame, the longest stretch in ms) [its four heaviest kinds of work]: {}",
        sets.len(),
        sets.iter().take(30).map(|i| i.1.as_str()).collect::<Vec<_>>().join("; ")
    );
}

#[cfg(test)]
mod pass_tests {
    use super::*;

    #[test]
    fn event_paths_nest_are_found_again_and_join_under_a_queues_path() {
        let frame = pass_under(0, "test: Frame");
        let shadows = pass_under(frame, " Shadows ");
        assert_ne!(frame, 0);
        assert_ne!(shadows, frame);
        assert_eq!(pass_under(frame, "Shadows"), shadows);
        assert_eq!(pass_under(0, ""), pass_under(0, "(unnamed)"));
        {
            let tree = TREE.read().unwrap();
            assert_eq!(pass_names(&tree, shadows), ["test: Frame", "Shadows"]);
            assert!(pass_names(&tree, 0).is_empty());
        }
        let queue = pass_under(0, "test: Queue");
        let joined = pass_join(queue, shadows);
        assert_eq!(pass_names(&TREE.read().unwrap(), joined), ["test: Queue", "test: Frame", "Shadows"]);
        assert_eq!(pass_join(queue, shadows), joined);
        assert_eq!(pass_join(0, shadows), shadows);
        assert_eq!(pass_join(queue, 0), queue);
    }

    #[test]
    fn a_queues_events_nest_and_end() {
        let queue = 0x7e57_0001;
        queue_event(queue, Some("test: Outer"));
        queue_event(queue, Some("Inner"));
        let open = |q: usize| QUEUE_EVENTS.lock().unwrap().iter().find(|(x, _)| *x == q).map(|(_, o)| o.clone()).unwrap();
        let both = open(queue);
        assert_eq!(pass_names(&TREE.read().unwrap(), both[1]), ["test: Outer", "Inner"]);
        queue_event(queue, None);
        assert_eq!(open(queue), [both[0]]);
        queue_event(queue, None);
        queue_event(queue, None);
        assert!(open(queue).is_empty());
    }
}
