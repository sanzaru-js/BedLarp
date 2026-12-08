//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one, two or three: 2x to 4x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to three, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the feature, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12QueryHeap,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use crate::dlss::{Map, Params, succeeded};
use crate::host::{Host, HostList, transition};

/// A compute queue of frame generation's own and the fence signalled
/// behind its lists ([`fg_async`]).
fn compute_queue(host: &Host) -> Option<(ID3D12CommandQueue, ID3D12Fence)> {
    // SAFETY: plain object creation.
    unsafe {
        let queue: ID3D12CommandQueue = host
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
            .inspect_err(|e| tracing::warn!(error = %e, "frame generation: no compute queue of its own; it stays on the graphics queue"))
            .ok()?;
        let fence = host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()?;
        Some((queue, fence))
    }
}
use crate::object::This;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// The most frames generated to one of the title's (a 4x rate).
const MOST_GENERATED: u32 = 3;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
}

impl Generator {
    const BOTH: [Generator; 2] = [Generator::Dlss, Generator::Fsr];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 0 the
/// default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the most frames it generates to one
/// of the title's, or why it is not there.
static OFFERED: [OnceLock<Result<u32, String>>; 2] = [OnceLock::new(), OnceLock::new()];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 2] = [OnceLock::new(), OnceLock::new()];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    OFFERED[generator.index()].get().cloned().unwrap_or_else(|| Err(NO_UPSCALER.to_owned()))
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR; `None`: the default, DLSS where it
/// can generate, else FSR), from any thread at any time; taken at the
/// title's next present.
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1 | 2)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    // Intel's swap chain generates in this run (`crate::xefg`, chosen in the launcher at the start): the F10 entries
    // for frame generation wait until a run without it.
    if crate::xefg::presents() {
        return match crate::xefg::status() {
            Some((version, shown)) => {
                format!("Intel XeSS {version} {shown}x generates (chosen in the launcher); these entries count in a run without it.")
            }
            None => "Intel XeSS frame generation is on (chosen in the launcher), waiting for the upscaler's frames; these entries count in a run without it.".to_owned(),
        };
    }
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// For the performance panel: the version AMD's runtime named for the last
/// FSR frame generation context made, if one was.
pub(crate) fn fsr_version_made() -> Option<String> {
    held(&FSR_RUNS).clone()
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    match OFFERED[generator.index()].get() {
        Some(Ok(most)) if can(generator) => (generator, asked().min(*most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`], under the lock of [`PRESENTING`], which holds a presenting
/// side exactly while they are not 0.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::BOTH.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::BOTH {
        let found = OFFERED[generator.index()]
            .get_or_init(|| match generator {
                Generator::Dlss => available_dlss(),
                Generator::Fsr => available_fsr(),
            })
            .clone();
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!("NGX gave no capability parameters ({result:#x})"));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {init_result:?}; the model nvngx_dlssg.dll is looked for in the model folder LARP_DLSS_PATH)"
        ));
    }
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
fn available_fsr() -> Result<u32, String> {
    crate::ffx::prepare().map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> = crate::ffx::versions(crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

/// Two sets with [`fg_async`], taken in turn by the dispatches: the
/// generation of a frame reads its set on the compute queue while the next
/// frame's dispatch, on the title's lists, copies into the other. The set
/// is written again by the dispatch after that, whose list the title
/// submits after the next present, which waits for the generation
/// ([`Presenting::catch_up`]).
static COPIES: Mutex<[Option<Arc<InputCopies>>; 2]> = Mutex::new([None, None]);

/// With [`fg_async`]: the set of [`COPIES`] (its address; 0: none) the generation of the frame
/// presented last reads on the compute queue, from that present until the next one, which waits
/// for it ([`Presenting::catch_up`]): no dispatch recorded meanwhile copies into it.
static COPIES_READ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the last line ([`line`]), in microseconds: the swap chain's
/// `Present` calls of ours (total, longest), and the title's present
/// waiting for the presenting side's lock (total, longest).
static WAITS_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Adds `took` to the total at `at` of [`WAITS_US`] and the longest after it.
fn note_wait(at: usize, took: Duration) {
    let us = took.as_micros().min(u128::from(u64::MAX)) as u64;
    WAITS_US[at].fetch_add(us, Relaxed);
    WAITS_US[at + 1].fetch_max(us, Relaxed);
}
/// Since the start; by generator.
static FEATURES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t)),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let mut sets = held(&COPIES);
    let mut index = if fg_async() { (COPIED.load(Relaxed) & 1) as usize } else { 0 };
    // Never the set the generation under way reads ([`COPIES_READ`]): a second dispatch of the
    // title's between two presents would take it in its turn, and its list may run beside that
    // generation (nothing makes the graphics queue wait for it before the next present).
    let read = COPIES_READ.load(Relaxed);
    if read != 0 && sets[index].as_ref().is_some_and(|c| Arc::as_ptr(c) as usize == read) {
        index ^= 1;
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                "frame generation: the title dispatched its upscaler again before its next present; the copies of                  the frame's depth and motion vectors go to the set the generation under way does not read (said once)"
            );
        }
    }
    let slot = &mut sets[index];
    if let Some(copies) = slot.as_ref().filter(|c| c.made_for == [depth_key, vectors_key]) {
        return Some(copies.clone());
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for: [depth_key, vectors_key],
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    *slot = Some(made.clone());
    Some(made)
}

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    if generated_each() == 0 && !crate::xefg::on() {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return;
    };
    let Some(copies) = input_copies(depth, vectors) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    // SAFETY: an open host list; the title's two textures in the layouts
    // it hands them to its upscaler in, which shaders read and so a copy
    // may (`crate::barriers`); our two, which every list leaves in their
    // state of rest.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    let key = title_list as usize;
    let mut pending = held(&PENDING);
    // A list recorded again without having been submitted, and lists the
    // title threw away.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    for &list in lists {
        if let Some(i) = pending.iter().position(|(k, _)| *k == list as usize) {
            let (_, mut inputs) = pending.remove(i);
            let mut submitted = held(&SUBMITTED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
            *submitted = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// What XeSS frame generation ([`crate::xefg`]) takes of the frame the title presents next: our copies of its depth
/// and motion vectors (kept by the layer until the next dispatch), the part of the motion vectors used, their scale, the
/// jitter, a reset, the flags, and the camera as world-to-view and view-to-clip matrices (row vectors, row-major), if
/// the title's record is its camera. From MrEikka/jaxe.
pub(crate) struct XefgInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) vectors: ID3D12Resource,
    pub(crate) vectors_size: [u32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) reset: bool,
    pub(crate) depth_inverted: bool,
    pub(crate) vectors_jittered: bool,
    pub(crate) vectors_at_output: bool,
    pub(crate) camera: Option<([[f32; 4]; 4], [[f32; 4]; 4])>,
}

/// The inputs of the last frame submitted, taken. Our copies rest in [`INPUT_REST`] between lists.
pub(crate) fn take_for_xefg() -> Option<XefgInputs> {
    let i = held(&SUBMITTED).take()?;
    let camera = i.camera.as_ref().and_then(|c| View::of(c, &i)).map(|v| (single(&v.from_world), single(&v.to_clip)));
    Some(XefgInputs {
        depth: i.copies.depth.clone(),
        vectors: i.copies.vectors.clone(),
        vectors_size: i.vectors_size,
        vectors_scale: i.vectors_scale,
        jitter: i.jitter,
        reset: i.reset,
        depth_inverted: i.depth_inverted,
        vectors_jittered: i.vectors_jittered,
        vectors_at_output: i.vectors_at_output,
        camera,
    })
}

/// The state our input copies rest in between lists.
pub(crate) const XEFG_INPUT_STATE: D3D12_RESOURCE_STATES = INPUT_REST;

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(inputs.planes[0].min(inputs.planes[1])), f64::from(inputs.planes[0].max(inputs.planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(inputs.fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if inputs.depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, and our fence's value behind its
/// last run.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    /// The kind of work its last run was ([`STAMPED`]), if it took
    /// timestamps (lists past [`STAMPED_LISTS`] take none).
    stamped: Option<usize>,
}

/// Our lists whose time on the card is measured: the first so many.
const STAMPED_LISTS: usize = 16;

/// A timestamp at the start and at the end of each of our first
/// [`STAMPED_LISTS`] lists, read back into a buffer that stays mapped and
/// read when the list is used again (its run has finished).
struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    at: *const u64,
    /// The card's clock's ticks a second.
    ticks: u64,
}

impl Stamps {
    fn new(host: &Host) -> Option<Stamps> {
        let count = STAMPED_LISTS as u32 * 2;
        let ticks = host.queue_clock(crate::queues::GRAPHICS)?.1.max(1);
        let mut heap: Option<ID3D12QueryHeap> = None;
        let mut back: Option<ID3D12Resource> = None;
        let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(count) * 8,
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
            host.device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap)
                .ok()?;
            host.device
                .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
                .ok()?;
            back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
        }
        Some(Stamps { heap: heap?, back: back?, at: at.cast_const().cast(), ticks })
    }

    /// The time list `index`'s last run took on the card, once it has run.
    fn took_us(&self, index: usize) -> Option<u64> {
        // SAFETY: two values of the mapped buffer, written by a run that
        // has finished.
        let (start, end) = unsafe { (self.at.add(2 * index).read_volatile(), self.at.add(2 * index + 1).read_volatile()) };
        (start != 0 && end >= start).then(|| ((end - start) as u128 * 1_000_000 / u128::from(self.ticks)) as u64)
    }
}

/// What a generation on the compute queue left for the next list of ours
/// on the graphics queue to do first (a compute list takes no barrier to
/// or from a state of the pixel stage): our pictures and the colour
/// without the interface back to their states of rest.
struct After {
    pictures: Arc<Pictures>,
    hudless: Option<ID3D12Resource>,
}

/// A frame's generation on a compute queue (`LARP_FG_ASYNC=1`,
/// [`fg_async`]), from the title's present until its pictures are shown.
struct Batch {
    /// Our compute fence's value behind it.
    value: u64,
    /// The title's present, and when its pictures are sent at the latest.
    at: Instant,
    due: Instant,
    /// Presented held for this many refreshes ([`presents_held`]); none:
    /// the generated picture then, the title's own this long after it.
    held: Option<u32>,
    step: Duration,
    each: u32,
    after: After,
    /// What the list names, until it has run.
    keep: Box<dyn std::any::Any + Send>,
}

/// Kinds of our lists whose time is measured: frame generation (and the
/// copy of the title's picture), and putting a picture into the swap
/// chain's buffer.
const STAMP_GENERATE: usize = 0;
const STAMP_SHOW: usize = 1;
/// Since the last line: by kind, lists measured and their microseconds on
/// the card (total, longest).
static STAMPED: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = format_args!("{result:#x}"), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// A late pacer cannot display pictures at deadlines already passed.
/// Keep the newest one due, but never skip the title's own picture.
fn take_due(waiting: &mut VecDeque<(Instant, Shown)>, now: Instant) -> Option<(Shown, u64)> {
    let mut skipped = 0;
    while let Some(&(at, shown)) = waiting.front() {
        if at > now { break; }
        waiting.pop_front();
        if shown == Shown::Kept || waiting.front().is_none_or(|&(next, _)| next > now) {
            return Some((shown, skipped));
        }
        skipped += 1;
    }
    None
}

#[cfg(test)]
#[test]
fn late_pacer_skips_only_superseded_generated_pictures() {
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let batch = || VecDeque::from([(at(8), Shown::Generated(1)), (at(16), Shown::Generated(2)), (at(24), Shown::Kept)]);
    let mut q = batch();
    assert!(take_due(&mut q, at(7)).is_none());
    for (ms, want) in [(8, Shown::Generated(1)), (16, Shown::Generated(2)), (24, Shown::Kept)] {
        assert!(take_due(&mut q, at(ms)) == Some((want, 0)));
    }
    let mut q = batch();
    assert!(take_due(&mut q, at(17)) == Some((Shown::Generated(2), 1)));
    assert!(take_due(&mut q, at(24)) == Some((Shown::Kept, 0)));
    let mut q = batch();
    assert!(take_due(&mut q, at(40)) == Some((Shown::Kept, 2)));
    assert!(q.is_empty());
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    lists: Vec<OwnList>,
    stamps: Option<Stamps>,
    pictures: Option<Arc<Pictures>>,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// The pictures still to show of the title's last frame, with their times.
    waiting: VecDeque<(Instant, Shown)>,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    interval: Duration,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents.
    step: Duration,
    failures: u32,
    /// The sync interval of the next present (0: at once).
    hold: u32,
    /// The display's refresh rate and when it was read ([`refresh_hz`]).
    refresh: Option<(Instant, f64)>,
    /// The refreshes each picture is held for under `auto` (0: not yet).
    held: u32,
    /// Time spent in our presents since the title's last present: the
    /// display holding them back, not the title's own frame.
    blocked: Duration,
    /// The title's own frame time: between its presents, less `blocked`
    /// (averaged as `interval`).
    own: Duration,
    /// Title frames in a row that wanted fewer refreshes each.
    fewer: u32,
    /// With [`fg_async`]: a compute queue of our own (the host's carries
    /// the title's compute lists, which wait for its graphics lists: a
    /// list of ours there ran most of a frame late), the fence signalled
    /// behind our lists on it, its last value, those lists, the generation
    /// whose pictures are not sent yet and what the last one left to do
    /// ([`After`]).
    compute_queue: Option<(ID3D12CommandQueue, ID3D12Fence)>,
    compute_sent: u64,
    compute_lists: Vec<OwnList>,
    batch: Option<Batch>,
    after: Option<After>,
    /// The refreshes all held presents so far were held for, and the last
    /// held `Present` the swap chain held back (its queue was full): that
    /// count before it and when it returned, which was at a refresh
    /// ([`Presenting::latch`]).
    held_refreshes: u64,
    held_back: Option<(u64, Instant)>,
}

/// `LARP_FG_ASYNC=1`: AMD's frame generation (not under its own swap
/// chain) is recorded into a compute list and runs on a compute queue of
/// our own, beside the graphics queue's lists of the title's next frame,
/// instead of ahead of them on the graphics queue. At the title's present
/// a list on the graphics queue copies the title's picture and takes our
/// textures to the states the generation reads and writes them in; the
/// compute queue waits for it and runs the generation. Its pictures go to
/// the graphics queue later, behind a wait of that queue for the
/// generation ([`pacer`] sends them): once the generation has run (the
/// card was not behind the title: nothing is held back), or once the
/// title has sent [`async_lists`] lists of its next frame to the graphics
/// queue, which the card runs beside the generation, or [`async_delay`]
/// after the present at the latest. Sent at once they would stand ahead
/// of the next frame's lists and the graphics queue would wait for the
/// generation as it runs it without the switch. Needs the host's compute
/// queue to be one (`LARP_ASYNC_COMPUTE=1`: the card runs compute queues
/// beside the 3D engine). Off by default.
///
/// With held presents ([`presents_held`]) the display is the title's
/// clock: its present returns from the last held `Present` of the frame,
/// which the swap chain lets go at a refresh, every frame's worth of
/// refreshes, however unevenly the title came to it (measured at 30 a
/// second: it comes with a spread of 2 to 8 ms, and leaves with 0.1).
/// With the pictures presented later by [`pacer`] the title's present
/// returned at once and its frame times were as uneven as it came (95th
/// percentile 33.4 ms to 41). So there the title's present waits for the
/// refresh its own held presents would have returned at
/// ([`Presenting::latch`]): one frame's refreshes after the pacer's last
/// held `Present` of the frame before returned, if the swap chain held
/// that one back. If it did not, the title is behind the display (the
/// card is at its limit): nothing waits, as without the switch, and the
/// generation runs beside the title's next frame.
pub(crate) fn fg_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_FG_ASYNC").is_ok_and(|v| v.trim() == "1");
        // With held presents ([`presents_held`]) too, unless `LARP_FG_ASYNC_HELD=0`: there the title's
        // present waits as it did in its own held presents ([`Presenting::latch`]).
        let held_too = !std::env::var("LARP_FG_ASYNC_HELD").is_ok_and(|v| v.trim() == "0");
        let on = asked && crate::queues::async_compute() && !crate::fsrfg::proxy_asked() && (!presents_held() || held_too);
        if on {
            tracing::info!(
                lists = async_lists(),
                delay_us = async_delay().as_micros() as u64,
                "frame generation: FSR's generation runs on a compute queue of its own, beside the title's next \
                 frame; its pictures are sent once it has run, or behind this many lists of the title's next \
                 frame, or this long after the title's present (LARP_FG_ASYNC=1, LARP_FG_ASYNC_LISTS, \
                 LARP_FG_ASYNC_DELAY_US)"
            );
        } else if asked {
            tracing::info!(
                "frame generation: LARP_FG_ASYNC=1 asked but off: it needs the compute queue (LARP_ASYNC_COMPUTE=1) \
                 and no swap chain of AMD's (LARP_FSR_FG_PROXY); with held presents (LARP_FG_SYNC_INTERVAL) it is \
                 off with LARP_FG_ASYNC_HELD=0"
            );
        }
        on
    })
}

/// `LARP_FG_ASYNC_DELAY_US` (14000 unless set; 20000 at most): how long
/// after the title's present the pictures of a generation on the compute
/// queue go to the graphics queue at the latest.
fn async_delay() -> Duration {
    static DELAY: OnceLock<Duration> = OnceLock::new();
    *DELAY.get_or_init(|| {
        let us = std::env::var("LARP_FG_ASYNC_DELAY_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(14_000);
        Duration::from_micros(us.min(20_000))
    })
}

/// `LARP_FG_ASYNC_LISTS` (80 unless set): the lists of its next frame the
/// title sends to the graphics queue before the pictures of a generation
/// on the compute queue go there. They are what the card runs beside the
/// generation: the title's first lists of a frame are light (measured:
/// some 45 lists in the first 8 ms after its present take the card 1.5 ms;
/// the heavy ones come 14 ms after it; sent behind 40 lists or 10 ms
/// after the present, the graphics queue still waited 2.7 ms a frame for
/// the generation while the title drove, 1.8 with 80 and 14).
fn async_lists() -> u32 {
    static LISTS: OnceLock<u32> = OnceLock::new();
    *LISTS.get_or_init(|| std::env::var("LARP_FG_ASYNC_LISTS").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(80).max(1))
}

/// `LARP_FG_TRACE=1`: the times of the presenting side's steps (the title's
/// present, the pacer's sends, each `Present`), the last 160 written out
/// every 5 s.
fn trace(what: &'static str, n: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("LARP_FG_TRACE").is_ok_and(|v| v.trim() == "1")) {
        return;
    }
    static EVENTS: Mutex<(Vec<(Instant, &'static str, u32)>, Option<Instant>)> = Mutex::new((Vec::new(), None));
    let now = Instant::now();
    let mut held = held(&EVENTS);
    held.0.push((now, what, n));
    let since = *held.1.get_or_insert(now);
    if now.duration_since(since) < Duration::from_secs(5) || what != "T>" {
        return;
    }
    held.1 = Some(now);
    let events = std::mem::take(&mut held.0);
    drop(held);
    let from = events.len().saturating_sub(160);
    let start = events[from].0;
    let mut line = String::new();
    for (at, what, n) in &events[from..] {
        use std::fmt::Write;
        let _ = write!(line, "{:.1}{what}{n} ", at.duration_since(start).as_secs_f64() * 1e3);
    }
    tracing::info!("frame generation trace: {line}");
}

/// The lists the title has sent to the graphics queue since its last
/// present with a generation on the compute queue; how many send that
/// generation's pictures (0: none waits for them); whether they were
/// reached; and the pacer's event (a handle; 0: none), set when they are
/// and when the generation has run.
static ASYNC_SENT: AtomicU32 = AtomicU32::new(0);
static ASYNC_WANT: AtomicU32 = AtomicU32::new(0);
static ASYNC_REACHED: AtomicBool = AtomicBool::new(false);
static ASYNC_EVENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title's `lists` lists go to the graphics queue (`crate::host`).
#[inline]
pub(crate) fn title_lists(lists: usize) {
    let want = ASYNC_WANT.load(Relaxed);
    if want == 0 {
        return;
    }
    if ASYNC_SENT.fetch_add(lists as u32, Relaxed) + lists as u32 >= want {
        ASYNC_WANT.store(0, Relaxed);
        ASYNC_REACHED.store(true, Relaxed);
        let event = ASYNC_EVENT.load(Relaxed);
        if event != 0 {
            // SAFETY: the pacer's event, never closed.
            let _ = unsafe { windows::Win32::System::Threading::SetEvent(windows::Win32::Foundation::HANDLE(event as *mut c_void)) };
        }
    }
}

// With [`fg_async`], since the last line about it: generations; those
// whose pictures were sent by the title's next present, because the
// generation had run, behind the title's lists, and at the latest time;
// and microseconds from the title's present until they were sent (and the
// most).
static ASYNC_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const ASYNC_BY_PRESENT: usize = 1;
const ASYNC_BY_RUN: usize = 2;
const ASYNC_BY_LISTS: usize = 3;
const ASYNC_BY_TIME: usize = 4;

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: as above; the mapped pointer is read under the lock.
unsafe impl Send for Stamps {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Held by whoever puts a picture into the swap chain's current buffer and
/// presents it, from the recording to the end of its Present: the pacer,
/// which alone presents our pictures, and (for a moment) the title's present
/// before the caller presents a frame itself, so that no picture of ours is
/// between that frame's recording and its Present. Taken before
/// [`PRESENTING`], whose lock is never held across a Present: a Present can
/// block while the swap chain's queue is full, and the title's present
/// takes that lock.
static SHOWING: Mutex<()> = Mutex::new(());

/// Told when [`Presenting::waiting`] gains a picture.
static WAITING: Condvar = Condvar::new();

impl Presenting {
    fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(Presenting {
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            lists: Vec::new(),
            stamps: Stamps::new(host),
            pictures: None,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            waiting: VecDeque::new(),
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            hold: 0,
            refresh: None,
            held: 0,
            blocked: Duration::ZERO,
            held_refreshes: 0,
            held_back: None,
            own: Duration::from_micros(33_333),
            fewer: 0,
            compute_queue: if fg_async() { compute_queue(host) } else { None },
            compute_sent: 0,
            compute_lists: Vec::new(),
            batch: None,
            after: None,
        })
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run.
    fn run(&mut self, host: &Host, kind: usize, name: &'static str, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        self.retiring.retain(|(value, _)| *value > finished);
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList { allocator, list, sent: 0, stamped: None })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        // What a generation on the compute queue left to do, first.
        let after = self.after.take();
        let own = &mut self.lists[index];
        // The list's last run has finished: its time on the card.
        let stamps = self.stamps.as_ref().filter(|_| index < STAMPED_LISTS);
        if let (Some(stamps), Some(was)) = (stamps, own.stamped.take())
            && let Some(us) = stamps.took_us(index)
        {
            STAMPED[was][0].fetch_add(1, Relaxed);
            STAMPED[was][1].fetch_add(us, Relaxed);
            STAMPED[was][2].fetch_max(us, Relaxed);
        }
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs; our heap and
        // read-back buffer, at this list's own places.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                let at = 2 * index as u32;
                if let Some(stamps) = stamps {
                    own.list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
                }
                // With LARP_CARD_TIMES: the list's time on the card, which
                // is otherwise in the time between the queue's lists.
                let mut timed = crate::cardzones::foreign(&own.list, name);
                if let Some(after) = &after {
                    let mut back: Vec<_> = after
                        .pictures
                        .generated
                        .iter()
                        .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST))
                        .collect();
                    back.push(transition(&after.pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, PICTURE_REST));
                    if let Some(hudless) = &after.hudless {
                        back.push(transition(
                            hudless,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        ));
                    }
                    own.list.ResourceBarrier(&back);
                }
                record(&own.list);
                if let Some(stamps) = stamps {
                    own.list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at + 1);
                    own.list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 2, &stamps.back, u64::from(at) * 8);
                    own.stamped = Some(kind);
                }
                if let Some(timed) = &mut timed {
                    crate::cardzones::foreign_close(&own.list, timed);
                }
                let closed = own.list.Close();
                let ran = closed.and_then(|()| host.run_own(&own.list, &self.fence, self.sent + 1));
                match (timed, &ran) {
                    (Some(timed), Ok(())) => crate::cardzones::foreign_sent(timed, &self.fence, self.sent + 1),
                    (Some(timed), Err(_)) => crate::cardzones::foreign_dropped(timed),
                    (None, _) => {}
                }
                ran
            })()
        };
        match ran {
            Ok(()) => {
                self.sent += 1;
                own.sent = self.sent;
                if let Some(after) = after {
                    self.retire(Box::new((after.pictures, after.hudless)));
                }
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                // Still to do.
                self.after = after;
                false
            }
        }
    }

    /// With [`fg_async`]: records with `record` into a compute list of
    /// ours whose last run has finished and sends it to our compute queue,
    /// behind a wait of that queue for our graphics fence at `inputs`.
    /// Ok: our compute fence's value behind it. Err: no list, or `record`
    /// failed (its reason); nothing was sent.
    fn run_compute(
        &mut self,
        host: &Host,
        name: &'static str,
        inputs: u64,
        record: impl FnOnce(&ID3D12GraphicsCommandList) -> Result<(), String>,
    ) -> Result<u64, String> {
        let (queue, fence) = self.compute_queue.as_ref().ok_or("no compute queue")?;
        // SAFETY: our fence.
        let finished = unsafe { fence.GetCompletedValue() };
        let index = match self.compute_lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList { allocator, list, sent: 0, stamped: None })
                    })()
                };
                self.compute_lists.push(made.map_err(|e| format!("no compute list ({e})"))?);
                self.compute_lists.len() - 1
            }
        };
        let own = &mut self.compute_lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs, on our queue,
        // behind the graphics queue's list that leaves its textures as it
        // reads and writes them.
        unsafe {
            own.allocator.Reset().and_then(|()| own.list.Reset(&own.allocator, None)).map_err(|e| format!("a compute list's reset ({e})"))?;
            let mut timed = crate::cardzones::foreign_on(&own.list, name, crate::queues::COMPUTE);
            let recorded = record(&own.list);
            if let Some(timed) = &mut timed {
                crate::cardzones::foreign_close(&own.list, timed);
            }
            let value = self.compute_sent + 1;
            let sent = recorded.and_then(|()| {
                (|| -> windows::core::Result<()> {
                    own.list.Close()?;
                    let list = own.list.cast()?;
                    queue.Wait(&self.fence, inputs)?;
                    queue.ExecuteCommandLists(&[Some(list)]);
                    queue.Signal(fence, value)
                })()
                .map_err(|e| format!("a compute list of ours did not run ({e})"))
            });
            match (timed, &sent) {
                (Some(timed), Ok(())) => crate::cardzones::foreign_sent(timed, fence, value),
                (Some(timed), Err(_)) => crate::cardzones::foreign_dropped(timed),
                (None, _) => {}
            }
            sent?;
            self.compute_sent = value;
            own.sent = value;
            Ok(value)
        }
    }

    /// With [`fg_async`]: whether the pictures of the generation under way
    /// are sent now, and why (an `ASYNC_BY_`).
    fn async_due(&self, now: Instant) -> Option<usize> {
        let b = self.batch.as_ref()?;
        let (_, fence) = self.compute_queue.as_ref()?;
        // SAFETY: our fence.
        if unsafe { fence.GetCompletedValue() } >= b.value {
            Some(ASYNC_BY_RUN)
        } else if ASYNC_REACHED.load(Relaxed) {
            Some(ASYNC_BY_LISTS)
        } else if now >= b.due {
            Some(ASYNC_BY_TIME)
        } else {
            None
        }
    }

    /// With [`fg_async`]: the pictures of the generation under way go to
    /// the graphics queue (shown if `show`), behind a wait of that queue
    /// for the generation: what the title sends from here on stands behind
    /// it too, so the next list that writes what the generation reads (our
    /// copy of the title's next picture, a later frame's inputs) runs
    /// after it.
    fn send_async(&mut self, host: &Host, show: bool, why: usize) {
        let Some(b) = self.batch.take() else { return };
        trace("A", why as u32);
        ASYNC_WANT.store(0, Relaxed);
        let Some((_, fence)) = self.compute_queue.as_ref() else { return };
        ASYNC_COUNTS[0].fetch_add(1, Relaxed);
        ASYNC_COUNTS[why].fetch_add(1, Relaxed);
        host.wait_own(fence, b.value);
        self.after = Some(b.after);
        if show {
            match b.held {
                Some(n) => {
                    let blocked = self.blocked;
                    for k in 0..b.each {
                        self.show_held(host, Shown::Generated(k as usize), n);
                    }
                    self.show_held(host, Shown::Kept, n);
                    if why != ASYNC_BY_PRESENT {
                        // The pacer's presents hold back the pacer, not the title.
                        self.blocked = blocked;
                    }
                }
                None => {
                    self.show_now(host, Shown::Generated(0));
                    // The title's own a step after it, but ahead of the
                    // title's next present (two steps after this one).
                    let at = (Instant::now() + b.step).min(b.at + b.step * 2 - Duration::from_millis(3).min(b.step));
                    self.waiting.push_back((at, Shown::Kept));
                }
            }
        }
        if self.after.is_some() {
            // Nothing was shown: the wait and what the generation left to
            // do, in a list by themselves.
            self.run(host, STAMP_GENERATE, "layer: frame generation, after the generation", |_| {});
        }
        // Until the list behind the wait has run.
        self.retire(b.keep);
        let shown = b.at.elapsed().as_micros() as u64;
        ASYNC_COUNTS[5].fetch_add(shown, Relaxed);
        ASYNC_COUNTS[6].fetch_max(shown, Relaxed);
        async_report();
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// Puts one of our pictures into the swap chain's buffer on a list of
    /// ours, with the planes over it; the swap chain to present it on, if the
    /// list ran. Under [`SHOWING`], held until that Present has returned.
    fn show(&mut self, host: &Host, shown: Shown) -> Option<IDXGISwapChain3> {
        let pictures = self.pictures.clone()?;
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return None };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = copied_whole([pictures.made_for.0, pictures.made_for.1], size);
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let ran = self.run(host, STAMP_SHOW, "layer: frame generation, a picture into the swap chain's buffer", |list| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                // (Under AMD's swap chain its present callback sees every picture.)
                if crate::fgdump::on() && !crate::fsrfg::proxy() {
                    crate::fgdump::shown(&host.device, list, source, if matches!(shown, Shown::Generated(_)) { "gen" } else { "real" });
                }
                // Under AMD's swap chain the planes over the picture (the
                // interface) are drawn by its present callback over every
                // picture it shows (`crate::fsrfg::set_interface`), so they
                // go through no generation: here only the picture.
                let amd_ui = crate::fsrfg::proxy() && running() == Some(Generator::Fsr);
                if amd_ui {
                    crate::fsrfg::set_interface(Some(crate::fsrfg::UiPlanes {
                        planes: pictures.over.clone(),
                        size,
                        format,
                    }));
                }
                if !whole || (!amd_ui && !pictures.over.is_empty()) {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    if !amd_ui {
                        for (plane, viewed) in &pictures.over {
                            crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                        }
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        });
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        ran.then(|| self.swap_chain.clone())
    }

    /// Shows one of our pictures at once: put into the swap chain's buffer
    /// ([`Presenting::show`]) and presented here, under [`PRESENTING`]. For
    /// held presents ([`presents_held`]), where the display holding a
    /// `Present` back is the title's clock, and for the pictures of a
    /// generation on the compute queue ([`fg_async`]). The caller holds
    /// [`SHOWING`] (the title's present where [`shows_at_once`], the pacer).
    fn show_now(&mut self, host: &Host, shown: Shown) {
        if self.show(host, shown).is_some() {
            self.present();
        }
    }

    fn present(&mut self) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        // `LARP_FG_SYNC_INTERVAL=<n>` (0, the default: at once): each picture
        // held for n of the display's refreshes, so the pictures reach the
        // screen on its refreshes at even steps (5 on a 300 Hz display, 2 on a 120 Hz one, with
        // the title at 30 and one generated: 60 even pictures a second)
        // instead of at the pacer's times, which land between refreshes.
        let sync = self.hold;
        // Tearing is not allowed with a sync interval.
        let flags = if sync > 0 { windows::Win32::Graphics::Dxgi::DXGI_PRESENT(0) } else { crate::host::present_flags() };
        // SAFETY: our swap chain, whose current buffer a list on the queue writes.
        let started = Instant::now();
        crate::cardzones::event(crate::queues::GRAPHICS, || format!("frame generation: Present({sync}) begins"));
        trace("S>", sync);
        crate::host::presented(unsafe { self.swap_chain.Present(sync, flags) });
        trace("S<", sync);
        crate::cardzones::event(crate::queues::GRAPHICS, || "frame generation: Present returned".to_owned());
        let took = started.elapsed();
        note_wait(0, took);
        self.blocked += took;
        if sync > 0 {
            if took >= HELD_BACK {
                self.held_back = Some((self.held_refreshes, Instant::now()));
            }
            self.held_refreshes += u64::from(sync);
        }
        PRESENTED.fetch_add(1, Relaxed);
        shown_pacing();
    }

    /// How long the pictures stay on the screen, from the swap chain's
    /// statistics: of two presents displayed one after the other, the
    /// display's refreshes between them; logged every 5 s.
    fn on_screen(&self) {
        struct Seen {
            last: Option<(u32, u32)>,
            counts: [u32; 9],
            logged: Instant,
        }
        static SEEN: Mutex<Option<Seen>> = Mutex::new(None);
        let mut stats = windows::Win32::Graphics::Dxgi::DXGI_FRAME_STATISTICS::default();
        // SAFETY: our swap chain; it writes the statistics.
        if unsafe { self.swap_chain.GetFrameStatistics(&mut stats) }.is_err() {
            return;
        }
        let now = Instant::now();
        let mut held = held(&SEEN);
        let s = held.get_or_insert_with(|| Seen { last: None, counts: [0; 9], logged: now });
        // The refresh the last present displayed came on at (`SyncRefreshCount` is the refresh the
        // statistics were taken at: of two presents it told how far apart they were read).
        let here = (stats.PresentCount, stats.PresentRefreshCount);
        if let Some((count, refresh)) = s.last
            && here.0 == count.wrapping_add(1)
        {
            let refreshes = here.1.wrapping_sub(refresh).min(8) as usize;
            s.counts[refreshes] += 1;
        }
        if s.last.is_none_or(|l| l.0 != here.0) {
            s.last = Some(here);
        }
        if now.duration_since(s.logged) >= Duration::from_secs(5) {
            s.logged = now;
            let counts = std::mem::take(&mut s.counts);
            if counts.iter().sum::<u32>() > 0 {
                tracing::info!(
                    "frame generation: on the screen, refreshes each picture stayed (0..8+): {:?}",
                    counts
                );
            }
        }
    }

    /// The refreshes each picture of a frame of `each` generated ones is
    /// held for on the screen ([`sync_interval`]). Under `auto`: the
    /// title's own frame time (less the time our presents held it back,
    /// else the hold would measure itself) in refreshes, shared out and
    /// rounded up: raised at once, lowered only after 90 frames in a row
    /// want it (30 at 300 Hz: 5 each).
    fn held_for(&mut self, each: u32) -> u32 {
        let setting = sync_interval();
        if setting != AUTO {
            return setting;
        }
        let hz = self.hz();
        let wanted = hz * self.own.as_secs_f64() / f64::from(each + 1);
        let n = (wanted - 0.15).ceil().clamp(1.0, 8.0) as u32;
        self.fewer = if n < self.held { self.fewer + 1 } else { 0 };
        if self.held == 0 || n > self.held || self.fewer >= 90 {
            if n != self.held {
                tracing::info!(
                    hz,
                    title_ms = self.own.as_secs_f64() * 1e3,
                    refreshes_each = n,
                    "frame generation: each picture held on the screen for this many refreshes"
                );
            }
            self.held = n;
            self.fewer = 0;
        }
        self.held
    }

    /// The display's refresh rate, read every 2 s.
    fn hz(&mut self) -> f64 {
        let now = Instant::now();
        if self.refresh.is_none_or(|(at, _)| now.duration_since(at) > Duration::from_secs(2)) {
            let hz = refresh_hz(&self.swap_chain).unwrap_or(60.0);
            if self.refresh.is_none_or(|(_, was)| was != hz) {
                tracing::info!(hz, "frame generation: the display's refresh rate");
            }
            self.refresh = Some((now, hz));
        }
        self.refresh.map_or(60.0, |(_, hz)| hz)
    }

    /// With [`fg_async`] and held presents: until when the title's present
    /// of a frame of `each` generated pictures, each held for `refreshes`,
    /// waits: when the swap chain would let the last held `Present` of
    /// this frame go, were it made now, as without the switch. A `Present`
    /// it holds back (its queue is full) it lets go at a refresh, and each
    /// one after it as many refreshes later as those between them are held
    /// for, while its queue does not run empty: so from the last one held
    /// back (`held_back`; of the pacer's, which are made later but are let
    /// go at the same refreshes), the time of this frame's last by the
    /// refreshes between them. None if that has passed (the title is
    /// behind the display: the card or a processor is at its limit, and
    /// nothing waits, as without the switch), or if none was held back in
    /// the last second (the display's rate is known to a thousandth only).
    fn latch(&mut self, each: u32, refreshes: u32) -> Option<Instant> {
        let (before, at) = self.held_back?;
        let now = Instant::now();
        if now.duration_since(at) > Duration::from_secs(1) {
            return None;
        }
        let refreshes = refreshes.max(1);
        // The frame's presents are held for this in all; the last one
        // ([`Presenting::show_held`]) for what four at a time leave.
        let last = (refreshes - 1) % 4 + 1;
        let frame = u64::from((each + 1) * refreshes);
        let between = (self.held_refreshes + frame - u64::from(last)).saturating_sub(before);
        let hz = self.hz();
        let until = at + Duration::from_secs_f64(between as f64 / hz);
        // Never longer than a frame's refreshes and one: a count gone wrong holds nothing up.
        (until > now && until < now + Duration::from_secs_f64((frame + 1) as f64 / hz)).then_some(until)
    }

    /// Shows `shown` held on the screen for `refreshes` of the display's
    /// refreshes: presented again for what is over 4.
    fn show_held(&mut self, host: &Host, shown: Shown, refreshes: u32) {
        let mut left = refreshes.max(1);
        while left > 0 {
            self.hold = left.min(4);
            left -= self.hold;
            self.show_now(host, shown);
        }
        self.hold = 0;
    }

    /// The title's next frame is here: of what still waits, the generated
    /// pictures are let go and the title's own picture stays, to be shown
    /// first by the pacer (it is due). `at_once` (the caller holds
    /// [`SHOWING`]: [`shows_at_once`]): the pictures of a generation on the
    /// compute queue the pacer has not sent yet are sent now, first, and
    /// the title's own picture is shown now, before the next frame's copy
    /// takes its place.
    fn catch_up(&mut self, host: &Host, at_once: bool) {
        if at_once {
            self.send_async(host, true, ASYNC_BY_PRESENT);
            // The graphics queue waits for that generation from here on: its set may be copied into.
            COPIES_READ.store(0, Relaxed);
            let waiting = std::mem::take(&mut self.waiting);
            for (_, shown) in waiting {
                match shown {
                    Shown::Generated(_) => {
                        DROPPED.fetch_add(1, Relaxed);
                    }
                    Shown::Kept => {
                        LATE.fetch_add(1, Relaxed);
                        self.show_now(host, Shown::Kept);
                    }
                }
            }
            return;
        }
        self.waiting.retain(|(_, shown)| match shown {
            Shown::Generated(_) => {
                DROPPED.fetch_add(1, Relaxed);
                false
            }
            Shown::Kept => {
                LATE.fetch_add(1, Relaxed);
                true
            }
        });
    }

    /// Lets go of everything that waits to be shown.
    fn drop_waiting(&mut self) {
        DROPPED.fetch_add(self.waiting.len() as u64, Relaxed);
        self.waiting.clear();
    }

    /// Waits until every list of ours has run (bounded: a removed device
    /// never signals).
    fn wait(&mut self) {
        if let Some(host) = crate::host::host() {
            self.send_async(host, false, ASYNC_BY_PRESENT);
        }
        let until = Instant::now() + Duration::from_secs(2);
        // SAFETY: our fence.
        while unsafe { self.fence.GetCompletedValue() } < self.sent && Instant::now() < until {
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, and our copies for the planes `over` it.
    fn pictures_for(&mut self, size: [u32; 2], format: DXGI_FORMAT, count: usize, over: &[Over]) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        if let Some(p) =
            self.pictures.as_ref().filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let kept = texture(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        Generator::Fsr => match crate::fsrfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render, made.flags) {
            Ok(context) => Some(Of::Fsr(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    flags = format_args!("{:#x}", made.flags),
                    "FSR frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(context) => {
            *held(&FSR_RUNS) = Some(context.provider.clone());
            tracing::info!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                version = %context.provider,
                card_memory_mb = context.memory / (1 << 20),
                "FSR frame generation: context made"
            );
        }
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = format_args!("{result:#x}"), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = format_args!("{result:#x}"),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let (width, height) = (inputs.render[0].max(1) as f32, inputs.render[1].max(1) as f32);
    let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // The upscaler's jitter is in render pixels; in clip space as the title
    // gives it to its shaders: twice it, with y down, over the size.
    map.set_f32(c"DLSSG.JitterOffsetX", 2.0 * inputs.jitter[0] / width);
    map.set_f32(c"DLSSG.JitterOffsetY", -2.0 * inputs.jitter[1] / height);
    map.set_f32(c"DLSSG.MvecScaleX", scale(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSG.MvecScaleY", scale(inputs.vectors_scale[1]));
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
fn give_up(generator: Generator, why: std::fmt::Arguments) {
    if GAVE_UP[generator.index()].set(why.to_string()).is_ok() {
        let after = if ASKED_GENERATOR.load(Relaxed) == 0 {
            "the other generator takes over where it can"
        } else {
            "the title's frames are presented as they are"
        };
        tracing::error!("{} frame generation is off for the rest of the run: {why}; {after}", generator.name());
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    held(&PENDING).clear();
    PENDING_ANY.store(false, Relaxed);
    *held(&SUBMITTED) = None;
    *held(&COPIES) = [None, None];
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
fn switch(
    presenting: &mut Option<Presenting>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> u32 {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return current;
    }
    if wanted == 0 {
        if let Some(mut p) = presenting.take() {
            // The caller presents this frame; nothing of ours runs when all
            // of it is released (and [`present`] waits for a Present of ours
            // still under way).
            p.drop_waiting();
            p.wait();
        }
        forget_inputs();
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return 0;
    }
    match presenting {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            let Some(made) = Presenting::new(host, swap_chain, window) else {
                give_up(generator, format_args!("no fence"));
                return 0;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                PACING.store(true, Relaxed);
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    wanted
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
///
/// Pictures of ours are only queued here, for the pacer to show: the
/// title's present never waits for a Present of ours, except where it
/// returns false and a Present of ours is still under way.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    if queue_shown(host, swap_chain, shown, over, size, window, format, plain) {
        return true;
    }
    // The caller presents this frame: nothing of ours waits to be shown,
    // so once a Present of ours under way has returned, none comes before
    // the caller's.
    if generated_each() != 0 || PACING.load(Relaxed) {
        let waited = Instant::now();
        drop(held(&SHOWING));
        note_wait(2, waited.elapsed());
    }
    false
}

/// Whether the pacer was started (and may still be showing a picture).
static PACING: AtomicBool = AtomicBool::new(false);

#[allow(clippy::too_many_arguments)]
fn queue_shown(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    // The frame's colour without the interface: this present's texture joins the
    // ring of textures the title presents, and the first copy submitted for it
    // since its last present, if any, is it (`crate::hudless`). Consumed
    // here whether or not this frame is generated: a copy of an earlier
    // frame's composite is never taken for a later one's.
    let hudless = crate::hudless::presented(&shown.texture);
    if crate::xefg::presents() {
        // Intel's swap chain generates (`crate::xefg`): one generator at a time.
        return false;
    }
    let target = wanted();
    if target.1 == 0 && generated_each() == 0 {
        // Off, and nothing of ours is left.
        return false;
    }
    trace("T>", 0);
    let waited = Instant::now();
    // Where the title's present shows pictures itself ([`shows_at_once`]):
    // no picture of the pacer's between them. Taken first, as everywhere.
    //
    // Under AMD's swap chain ([`proxy_in_order`]) it is taken too, though the pacer goes on
    // presenting: its Present of the frame before, which records that frame's generation from
    // inside AMD's swap chain, has returned before this frame's inputs are given.
    let at_once = shows_at_once();
    let showing = (at_once || proxy_in_order()).then(|| held(&SHOWING));
    let mut presenting = held(&PRESENTING);
    trace("T+", 0);
    note_wait(2, waited.elapsed());
    let _zone = larp_tracy::zone!("frame generation: present");
    let each = switch(&mut presenting, host, swap_chain, (window, format), target);
    if each == 0 {
        return false;
    }
    let generator = target.0;
    let Some(p) = presenting.as_mut() else { return false };
    if p.swap_chain != *swap_chain {
        p.swap_chain = swap_chain.clone();
    }
    // What still waits is shown in the window as it was when it was made.
    p.catch_up(host, showing.is_some());
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        // Half the last step and half the one before: one long frame does
        // not double the next frame's steps.
        let step = p.step.clamp(Duration::from_millis(4), Duration::from_millis(100));
        p.interval = (p.interval + step) / 2;
        let own = p.step.saturating_sub(p.blocked).clamp(Duration::from_millis(4), Duration::from_millis(100));
        p.own = (p.own + own) / 2;
    }
    p.blocked = Duration::ZERO;
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        counter.fetch_add(1, Relaxed);
        p.anew = true;
        p.earlier = None;
        // The caller presents this frame, after nothing of ours.
        p.drop_waiting();
        false
    };
    if plain {
        return aside(p, &STEPPED_ASIDE);
    }
    // AMD's swap chain generates at its buffers' size, the window's: a picture of another
    // size (a plane over it larger than it, with no output size asked for) is drawn scaled
    // into the buffer, and a generation made for the picture's size removed the device
    // ("invalid call", 2026-12-08 with LARP_RESOLUTION=1920x1080 under a 3840x2160 swap chain).
    if generator == Generator::Fsr && crate::fsrfg::proxy() && size != window {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                picture = format_args!("{}x{}", size[0], size[1]),
                window = format_args!("{}x{}", window[0], window[1]),
                "frame generation: under AMD's swap chain the picture has not the swap chain's size; such frames                  are presented as they are (said once; counted)"
            );
        }
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else { return aside(p, &NO_INPUTS) };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: inputs.render,
        flags: match generator {
            Generator::Dlss => 0,
            Generator::Fsr => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    let Some(pictures) = p.pictures_for(size, format, each as usize, over) else {
        give_up(generator, format_args!("no textures for the generated frames"));
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let earlier = p.earlier.unwrap_or(view);
    let mut feature = p.feature.clone().filter(|f| f.made_for == wanted);
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = p.step.as_secs_f32() * 1000.0;
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() { hudless } else { None };
    // Under AMD's swap chain the generation takes the swap chain's buffer for the frame's
    // picture and what differs from the colour without the interface for the interface, which it
    // lays over the generated frame from this frame: so only where the buffer is the picture
    // copied whole. Drawn stretched or into bars (a window of another shape), every pixel
    // differed, and each generated frame was this frame over again.
    let hudless = hudless.filter(|_| !crate::fsrfg::proxy() || copied_whole(size, window));
    // What AMD's generation is given.
    let [right, up, forward, position] = view.axes();
    let fsr_frame = || crate::fsrfg::Frame {
        swap_chain,
        depth: &inputs.copies.depth,
        vectors: &inputs.copies.vectors,
        picture: &pictures.kept,
        output: &pictures.generated[0],
        size,
        format,
        render: inputs.render,
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        planes: inputs.planes,
        fov: inputs.fov,
        frame_ms,
        reset,
        position,
        up,
        right,
        forward,
        hudless: hudless.as_ref(),
    };
    // The generation on the compute queue ([`fg_async`]): this list only
    // copies its inputs and takes our textures to its states.
    let asynced = fg_async() && generator == Generator::Fsr && !crate::fsrfg::proxy() && each == 1 && p.compute_queue.is_some();
    let name = if asynced { "layer: frame generation, the generation's inputs" } else { "layer: frame generation, the generation" };
    let ran = p.run(host, STAMP_GENERATE, name, |list| {
        if feature.is_none() {
            made = Some(make_feature(list, wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        // SAFETY: an open list of ours; the title's textures, read where
        // the layouts they have hold a copy's read or bracketed to where
        // one does (`crate::barriers::bracket`); our pictures and copies in
        // their states of rest, which they are left in.
        unsafe {
            let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            for plane in over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(&pictures.kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(&pictures.kept, &shown.texture);
            for ((ours, _), plane) in pictures.over.iter().zip(over) {
                list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyResource(ours, &plane.0.texture);
                list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
            }
            crate::barriers::record_textures(list, &unread);
            list.ResourceBarrier(&[transition(
                &pictures.kept,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
            if let Some(feature) = &feature {
                let to_write: Vec<_> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                    .collect();
                list.ResourceBarrier(&to_write);
                // The colour without the interface, read by the evaluation
                // (ours, a copy's destination at rest).
                if let Some(hudless) = &hudless {
                    if crate::fgdump::on() {
                        list.ResourceBarrier(&[transition(hudless, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        crate::fgdump::input(&host.device, list, hudless, "hud");
                        list.ResourceBarrier(&[transition(hudless, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    }
                    list.ResourceBarrier(&[transition(
                        hudless,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }
                match &feature.of {
                    Of::Fsr(_) if asynced => {}
                    Of::Ngx(ngx) => {
                        let evaluation = Evaluation {
                            feature: ngx,
                            pictures: &pictures,
                            inputs: &inputs,
                            view: &view,
                            clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                            earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                            reset,
                            count: each,
                            hudless: hudless.as_ref(),
                        };
                        for index in 1..=each {
                            let result = evaluate(list, &evaluation, index);
                            if !succeeded(result) {
                                failure = Some(format!("an evaluation returned {result:#x}"));
                                break;
                            }
                        }
                    }
                    Of::Fsr(context) => {
                        failure = context.generate(list, &fsr_frame()).err();
                    }
                }
                if !asynced {
                    let to_show: Vec<_> = pictures
                        .generated
                        .iter()
                        .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST))
                        .collect();
                    list.ResourceBarrier(&to_show);
                    if let Some(hudless) = &hudless {
                        list.ResourceBarrier(&[transition(
                            hudless,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                    }
                }
            }
            if !(asynced && feature.is_some()) {
                list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, PICTURE_REST)]);
            }
        }
    });
    // The generation itself, recorded into a compute list and sent to our
    // compute queue behind a wait for the list above ([`Presenting::run_compute`]).
    let mut batch = None;
    if asynced
        && ran
        && let Some(feature) = &feature
        && let Of::Fsr(context) = &feature.of
    {
        let after = After { pictures: pictures.clone(), hudless: hudless.clone() };
        let inputs_value = p.sent;
        match p.run_compute(host, "layer: frame generation, the generation (its own queue)", inputs_value, |list| {
            context.generate(list, &fsr_frame())
        }) {
            Ok(value) => {
                batch = Some(Batch {
                    value,
                    at: now,
                    due: now + async_delay(),
                    held: None,
                    step: p.interval / (each + 1) * each,
                    each,
                    after,
                    keep: Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone())),
                });
            }
            Err(why) => {
                // The list above left our textures in the generation's states.
                p.after = Some(after);
                failure = Some(why);
            }
        }
    }
    // What the list names, until it has run.
    p.retire(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone())));
    match made {
        Some(Some(new)) => {
            if let Some(old) = p.feature.replace(new) {
                p.retire(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(generator, format_args!("a list of ours did not run"));
        return aside(p, failed);
    }
    if feature.is_none() || failure.is_some() {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if p.failures >= FAILURES_TO_GIVE_UP {
                give_up(generator, format_args!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}"));
            }
        }
        // The title's picture is in ours: shown from there, once.
        p.anew = true;
        p.earlier = None;
        if showing.is_some() {
            // ([`shows_at_once`]: the pacer may show nothing that waits.)
            p.show_now(host, Shown::Kept);
            return true;
        }
        p.waiting.push_back((Instant::now(), Shown::Kept));
        drop(presenting);
        WAITING.notify_one();
        return true;
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    // Under AMD's swap chain (`crate::fsrfg::proxy`) FSR's frame is
    // generated and shown by it, paced by its own thread: the title's own
    // picture is presented at once (by the pacer, which alone presents) and
    // nothing else waits for it.
    if generator == Generator::Fsr && crate::fsrfg::proxy() {
        // (Where this present shows pictures itself it is in order by itself.)
        if at_once {
            p.show_now(host, Shown::Kept);
            return true;
        }
        p.waiting.push_back((Instant::now(), Shown::Kept));
        drop(presenting);
        WAITING.notify_one();
        return true;
    }
    // The first generated frame now; the others and the title's own at
    // even steps of its frame time.
    if let Some(mut batch) = batch {
        // The pictures later ([`fg_async`]), behind a wait for the
        // generation: the pacer's. Held: all then, in order; else the
        // generated one then and the title's own a step after it.
        let mut until = None;
        if presents_held() {
            let refreshes = p.held_for(each);
            batch.held = Some(refreshes);
            until = p.latch(each, refreshes);
        }
        ASYNC_SENT.store(0, Relaxed);
        ASYNC_REACHED.store(false, Relaxed);
        ASYNC_WANT.store(async_lists(), Relaxed);
        let event = ASYNC_EVENT.load(Relaxed);
        if event != 0 && let Some((_, fence)) = p.compute_queue.as_ref() {
            // SAFETY: our fence and the pacer's event, never closed.
            let _ = unsafe { fence.SetEventOnCompletion(batch.value, windows::Win32::Foundation::HANDLE(event as *mut c_void)) };
        }
        // A colour without the interface it reads is not copied into again
        // until the next present.
        crate::hudless::held_by_generation(hudless.as_ref());
        COPIES_READ.store(Arc::as_ptr(&inputs.copies) as usize, Relaxed);
        p.batch = Some(batch);
        if let Some(until) = until {
            // As a held present's time: not the title's own frame.
            p.blocked += until.saturating_duration_since(Instant::now());
        }
        drop(presenting);
        drop(showing);
        WAITING.notify_one();
        if let Some(until) = until {
            // Not under the locks: the pacer presents meanwhile.
            let _zone = larp_tracy::zone!("frame generation: the title's present waits for the display");
            let started = Instant::now();
            // Slept to 300 us short of it (a sleep ends a little late), the rest polled.
            std::thread::sleep(until.saturating_duration_since(started).saturating_sub(Duration::from_micros(300)));
            while Instant::now() < until {
                std::hint::spin_loop();
            }
            trace("T<", 2);
        } else {
            trace("T<", 0);
        }
        return true;
    }
    if presents_held() {
        // The display spaces them: all now, in order.
        let n = p.held_for(each);
        for k in 0..each {
            p.show_held(host, Shown::Generated(k as usize), n);
        }
        p.show_held(host, Shown::Kept, n);
        trace("T<", 1);
        return true;
    }
    p.waiting.push_back((now, Shown::Generated(0)));
    let step = p.interval / (each + 1);
    for k in 1..each {
        p.waiting.push_back((now + step * k, Shown::Generated(k as usize)));
    }
    p.waiting.push_back((now + step * each, Shown::Kept));
    drop(presenting);
    WAITING.notify_one();
    true
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
pub(crate) fn before_resize() {
    let _showing = held(&SHOWING);
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else { return };
    p.drop_waiting();
    p.anew = true;
    p.earlier = None;
    p.wait();
}

/// The times between the pictures frame generation puts on the screen
/// (generated and the title's own, each where its Present returned), logged
/// every 5 s while it runs: how evenly they reach the screen, which the
/// title's own present times do not say. With them, of the title's frames
/// its own picture shown late (the next one was there) and the generated
/// pictures let go.
fn shown_pacing() {
    struct Shown {
        last: Option<Instant>,
        logged: Instant,
        intervals: Vec<u32>,
    }
    static SHOWN: Mutex<Option<Shown>> = Mutex::new(None);
    static LATE_LOGGED: AtomicU64 = AtomicU64::new(0);
    static DROPPED_LOGGED: AtomicU64 = AtomicU64::new(0);
    let now = Instant::now();
    let mut held = held(&SHOWN);
    let s = held.get_or_insert_with(|| Shown { last: None, logged: now, intervals: Vec::new() });
    if let Some(last) = s.last.replace(now) {
        let us = now.duration_since(last).as_micros().min(u128::from(u32::MAX)) as u32;
        // A pause (a menu, a loading screen): not a step between pictures.
        if us < 250_000 {
            s.intervals.push(us);
        }
    }
    if now.duration_since(s.logged) < Duration::from_secs(5) {
        return;
    }
    let seconds = now.duration_since(s.logged).as_secs_f64();
    s.logged = now;
    let mut times = std::mem::take(&mut s.intervals);
    drop(held);
    if times.len() < 2 {
        return;
    }
    times.sort_unstable();
    let at = |share: f64| f64::from(times[((times.len() - 1) as f64 * share).round() as usize]) / 1e3;
    let under = |ms: u32| times.iter().filter(|&&t| t < ms * 1000).count();
    let over = |ms: u32| times.iter().filter(|&&t| t > ms * 1000).count();
    let late = LATE.load(Relaxed);
    let dropped = DROPPED.load(Relaxed);
    tracing::info!(
        "frame generation: pictures shown {:.1} a second; between them shortest {:.1} ms, median {:.1}, 95th \
         percentile {:.1}, longest {:.1}; {} of {} under 8 ms, {} over 25 ms; {} of the title's own shown late, {} \
         generated let go",
        times.len() as f64 / seconds,
        at(0.0),
        at(0.5),
        at(0.95),
        at(1.0),
        under(8),
        times.len(),
        over(25),
        late.wrapping_sub(LATE_LOGGED.swap(late, Relaxed)),
        dropped.wrapping_sub(DROPPED_LOGGED.swap(dropped, Relaxed)),
    );
}

/// With [`fg_async`], every 5 s: how the generations on the compute queue went.
fn async_report() {
    static LOGGED: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let mut logged = held(&LOGGED);
    let since = *logged.get_or_insert(now);
    if now.duration_since(since) < Duration::from_secs(5) {
        return;
    }
    *logged = Some(now);
    drop(logged);
    let [n, by_present, by_run, by_lists, by_time, shown, most] = std::array::from_fn(|i| ASYNC_COUNTS[i].swap(0, Relaxed));
    if n == 0 {
        return;
    }
    tracing::info!(
        "frame generation on its own compute queue: {n} generations; their pictures sent {by_run} once the \
         generation had run, {by_lists} behind the title's first lists, {by_time} at the latest time, {by_present} by \
         the title's next present; {:.2} ms after the title's present (most {:.1})",
        shown as f64 / n as f64 / 1e3,
        most as f64 / 1e3,
    );
}

/// A held `Present` that took this long was held back by the swap chain
/// (its queue was full) and returned at a refresh; one that found room
/// returns in some 0.1 ms.
const HELD_BACK: Duration = Duration::from_micros(500);

/// [`sync_interval`]'s value for `auto`.
const AUTO: u32 = u32::MAX;

/// `LARP_FG_SYNC_INTERVAL`: `auto`, or `<n>` (1 to 8); unset or 0: off.
/// Every picture is held on the screen for n of the display's refreshes,
/// and all of a title frame's pictures are presented at once, at the
/// title's present, so the display spaces them, not the pacer: a present
/// the pacer makes later goes onto the graphics queue behind the title's
/// next frame and reaches the screen late. A picture held for more than 4
/// refreshes (DXGI's most for one present) is presented again for the rest.
/// `auto`: n from the refresh rate of the display the window is on and the
/// title's frame time ([`Presenting::held_for`]): with the title at 30 and
/// one generated, 5 at 300 Hz, 4 at 240 Hz, 2 at 120 Hz.
fn sync_interval() -> u32 {
    static SYNC: OnceLock<u32> = OnceLock::new();
    *SYNC.get_or_init(|| {
        let v = std::env::var("LARP_FG_SYNC_INTERVAL").unwrap_or_default();
        let n = if v.trim().eq_ignore_ascii_case("auto") { AUTO } else { v.trim().parse::<u32>().unwrap_or(0).min(8) };
        if n > 0 {
            tracing::info!(
                setting = v.trim(),
                "frame generation: a frame's pictures presented together, spaced by the display (LARP_FG_SYNC_INTERVAL)"
            );
        }
        n
    })
}

/// Whether frame generation presents a frame's pictures together, held by
/// the display ([`sync_interval`]).
pub(crate) fn presents_held() -> bool {
    sync_interval() != 0
}

/// The refresh rate of the display `swap_chain`'s window is on, in Hz.
fn refresh_hz(swap_chain: &IDXGISwapChain3) -> Option<f64> {
    use windows::Win32::Graphics::Gdi::{
        DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO,
        MONITORINFOEXW, MonitorFromWindow,
    };
    // SAFETY: our swap chain; plain queries that write the structures given.
    unsafe {
        let hwnd = swap_chain.GetHwnd().ok()?;
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if !GetMonitorInfoW(monitor, std::ptr::from_mut(&mut info).cast::<MONITORINFO>()).as_bool() {
            return None;
        }
        let mut mode = DEVMODEW { dmSize: size_of::<DEVMODEW>() as u16, ..Default::default() };
        if !EnumDisplaySettingsW(windows::core::PCWSTR(info.szDevice.as_ptr()), ENUM_CURRENT_SETTINGS, &mut mode).as_bool() {
            return None;
        }
        (mode.dmDisplayFrequency > 1).then(|| f64::from(mode.dmDisplayFrequency))
    }
}

/// Whether the title's present shows pictures of ours itself
/// ([`Presenting::show_now`]), under [`SHOWING`], which it then holds from
/// its start: with held presents ([`presents_held`]), where the display
/// holding its presents back is its clock, and with a generation on the
/// compute queue ([`fg_async`]), whose pictures it sends if the pacer has
/// not by its next present. Elsewhere only the pacer presents.
fn shows_at_once() -> bool {
    presents_held() || fg_async()
}

/// Whether a picture of size `picture` goes into the swap chain's buffer, of size `window`,
/// as a copy ([`Presenting::show`]): where not, it is drawn stretched.
fn copied_whole(picture: [u32; 2], window: [u32; 2]) -> bool {
    picture == window && !crate::planes::exposure_active() && crate::planes::aspect_viewport(window).is_none()
}

/// Under AMD's swap chain (`crate::fsrfg::proxy`): whether a frame's inputs are given to
/// AMD's context only once the Present of the frame before has returned. AMD's swap chain
/// records a frame's generation from inside that frame's Present, after waiting for the
/// pictures of the frame before to be composed, which on a busy card takes up to a whole
/// frame; and the context keeps one frame's inputs, the last given (its colour without
/// the interface, its motion vectors and depth). The pacer presents, so without this the
/// title's next present could give the next frame's inputs meanwhile, and the frame was
/// generated from the next frame's motion and colour: doubled edges on what moves. On
/// unless `LARP_FG_PROXY_ORDER=0`.
fn proxy_in_order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::fsrfg::proxy()
        && *ON.get_or_init(|| {
            let on = !std::env::var("LARP_FG_PROXY_ORDER").is_ok_and(|v| matches!(v.trim(), "0" | "off"));
            tracing::info!(on, "frame generation: under AMD's swap chain a frame's inputs wait for the Present of the frame before (LARP_FG_PROXY_ORDER)");
            on
        })
}

/// Presents a picture of ours on `swap_chain`, under [`SHOWING`] and not
/// under [`PRESENTING`].
fn present_on(swap_chain: &IDXGISwapChain3) {
    let _zone = larp_tracy::zone!("frame generation: swap chain Present");
    let started = Instant::now();
    crate::cardzones::event(crate::queues::GRAPHICS, || "frame generation: Present(0) begins".to_owned());
    trace("S>", 0);
    // SAFETY: our swap chain, whose current buffer a list on the queue writes.
    crate::host::presented(unsafe { swap_chain.Present(0, crate::host::present_flags()) });
    trace("S<", 0);
    crate::cardzones::event(crate::queues::GRAPHICS, || "frame generation: Present returned".to_owned());
    note_wait(0, started.elapsed());
    PRESENTED.fetch_add(1, Relaxed);
    shown_pacing();
}

/// The thread that shows the pictures that wait, each at its time.
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    let asynced = fg_async();
    // SAFETY: plain object creation; an auto-reset event, kept for the run.
    let event = unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.unwrap_or_default();
    if asynced {
        ASYNC_EVENT.store(event.0 as usize, Relaxed);
    }
    if presents_held() && !asynced {
        // Nothing waits for it: it reads what reaches the screen.
        loop {
            if let Some(p) = held(&PRESENTING).as_ref() {
                p.on_screen();
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mut presenting = held(&PRESENTING);
    loop {
        if asynced {
            // A generation on the compute queue: its pictures once it has
            // run, or the title has sent enough of its next frame, or at
            // the latest time; waited for without the lock.
            let held_mode = presents_held();
            if held_mode && let Some(p) = presenting.as_ref() {
                p.on_screen();
            }
            let now = Instant::now();
            let batch = presenting.as_ref().and_then(|p| p.batch.as_ref().map(|b| (b.due, p.async_due(now))));
            match batch {
                Some((_, Some(_))) => {
                    // [`SHOWING`] first, as below; the title's present may
                    // have sent them meanwhile.
                    drop(presenting);
                    let showing = held(&SHOWING);
                    presenting = held(&PRESENTING);
                    if let Some(p) = presenting.as_mut()
                        && let Some(why) = p.async_due(Instant::now())
                    {
                        p.send_async(host, true, why);
                    }
                    drop(showing);
                    continue;
                }
                Some((due, None)) => {
                    drop(presenting);
                    let most = due.saturating_duration_since(now).min(Duration::from_millis(if held_mode { 1 } else { 20 }));
                    // SAFETY: our event.
                    unsafe { windows::Win32::System::Threading::WaitForSingleObject(event, most.as_millis().max(1) as u32) };
                    presenting = held(&PRESENTING);
                    continue;
                }
                None if held_mode => {
                    presenting = WAITING.wait_timeout(presenting, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
                    continue;
                }
                None => {}
            }
        }
        let due = presenting.as_ref().and_then(|p| p.waiting.front().map(|(at, _)| *at));
        presenting = match due {
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            Some(at) => {
                let now = Instant::now();
                if at > now {
                    WAITING.wait_timeout(presenting, at - now).unwrap_or_else(|e| e.into_inner()).0
                } else {
                    // [`SHOWING`] first; what waits may have been let go
                    // meanwhile.
                    drop(presenting);
                    let showing = held(&SHOWING);
                    let mut presenting = held(&PRESENTING);
                    let chain = presenting.as_mut().and_then(|p| {
                        // (A late pacer skips the generated pictures a later one that is due supersedes.)
                        let (shown, skipped) = take_due(&mut p.waiting, Instant::now())?;
                        if skipped != 0 {
                            DROPPED.fetch_add(skipped, Relaxed);
                        }
                        let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                        p.show(host, shown)
                    });
                    drop(presenting);
                    if let Some(chain) = chain {
                        present_on(&chain);
                    }
                    drop(showing);
                    held(&PRESENTING)
                }
            }
        };
    }
}

/// The release builds' line, every five seconds while frame generation is on
/// or was in the stretch: the title's frames and the pictures of ours
/// presented, generated, let go and shown late, per second, and how long the
/// presents of ours and the title's wait for the presenting side took.
/// (Diagnostics builds have [`report`], which takes the same counters.)
pub(crate) fn line() {
    #[cfg(not(feature = "diagnostics"))]
    {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let mut last = held(&LAST);
        let now = Instant::now();
        let Some(since) = *last else {
            *last = Some(now);
            return;
        };
        let seconds = now.duration_since(since).as_secs_f64();
        if seconds < 5.0 {
            return;
        }
        *last = Some(now);
        drop(last);
        let take = |v: &AtomicU64| v.swap(0, Relaxed);
        let title = take(&TITLE_FRAMES);
        let presented = take(&PRESENTED);
        let generated: u64 = GENERATED.iter().map(take).sum();
        // (Not taken: `shown_pacing` reads the two as running sums.)
        static SAID: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
        let since = |v: &AtomicU64, said: &AtomicU64| {
            let now = v.load(Relaxed);
            now.wrapping_sub(said.swap(now, Relaxed))
        };
        let (dropped, late) = (since(&DROPPED, &SAID[0]), since(&LATE, &SAID[1]));
        let aside = take(&NO_INPUTS) + take(&NO_CAMERA) + take(&STEPPED_ASIDE) + FAILED.iter().map(take).sum::<u64>();
        let waits: [u64; 4] = std::array::from_fn(|i| take(&WAITS_US[i]));
        let stamped: [[u64; 3]; 2] = std::array::from_fn(|k| std::array::from_fn(|i| take(&STAMPED[k][i])));
        if generated_each() == 0 && title == 0 {
            return;
        }
        let per_second = |v: u64| v as f64 / seconds;
        let mean_ms = |total: u64, n: u64| if n == 0 { 0.0 } else { total as f64 / n as f64 / 1000.0 };
        tracing::info!(
            "frame generation {}: per second {:.1} of the title's frames, {:.1} presented by it ({:.1} generated), {:.1} generated let go, {:.1} title frames shown late, {:.1} presented as they are; our Present {:.2} ms mean, {:.1} ms longest; the title's present waited for ours {:.2} ms mean, {:.1} ms longest",
            match (running(), generated_each()) {
                (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
                _ => "off".to_owned(),
            },
            per_second(title),
            per_second(presented),
            per_second(generated),
            per_second(dropped),
            per_second(late),
            per_second(aside),
            mean_ms(waits[0], presented),
            waits[1] as f64 / 1000.0,
            mean_ms(waits[2], title),
            waits[3] as f64 / 1000.0,
        );
        tracing::info!(
            "frame generation on the card: our generating lists {:.2} ms mean, {:.1} ms longest ({} measured); our lists putting a picture into the swap chain's buffer {:.2} ms mean, {:.1} ms longest ({} measured)",
            mean_ms(stamped[0][1], stamped[0][0]),
            stamped[0][2] as f64 / 1000.0,
            stamped[0][0],
            mean_ms(stamped[1][1], stamped[1][0]),
            stamped[1][2] as f64 / 1000.0,
            stamped[1][0],
        );
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr] = [Generator::Dlss, Generator::Fsr].map(|g| g.index());
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}
