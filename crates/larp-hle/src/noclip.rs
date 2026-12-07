//! Noclip: the player flies through walls, along a route of points
//! (`LARP_NOCLIP_ROUTE`, for benchmarks that cross the map the same way
//! every run) or by hand (F5, with `LARP_NOCLIP=1`).
//!
//! Ported from EZvictory (`title_noclip.rs`, GPL-3.0-or-later). The offsets
//! (`larp_game::hooks::Player`) were measured on this build: the player's
//! ped and the title's own set position. The ped's matrix cannot be written:
//! the physics rewrites it before the next update. So the title's set
//! position is called, with warp, at the start of every in-game tick on the
//! update thread (`apps/larp` `hooks.rs` `ingame_ticking`), before the
//! tick's job graph runs and while nothing else moves the ped. Our own world
//! position moves by the speed times the time since the last tick (at most
//! 0.1 s) and is set each tick, so gravity never builds up.
//!
//! The route starts once the player's ped has been the same one for 2 s of
//! in-game ticks, from where it stands, and goes in straight lines to each
//! point in turn at `LARP_NOCLIP_SPEED` m/s (45 by default). From its last
//! point on the player is held there (set there every tick) until the title
//! ends or F5 takes over. Nothing moves while the title is paused or the
//! player is in a vehicle, and a ped whose set position is not the expected
//! function is left alone.
//!
//! By hand: F5 turns it on and off. W/A/S/D or the left stick move along the
//! camera (the ped's own axes when there is none), Space or C and the right
//! trigger up, Z and the left trigger down, Shift or A faster; while it is on
//! the title sees none of these (`modules::gameinput`). Turned off with no
//! route, the player is let go.
//!
//! The benchmark (`crate::bench`, `LARP_BENCH`) readies the noclip too and
//! gives it routes of its own as it runs ([`fly`], [`progress`],
//! [`release`]), and reads the player's pose on the update thread
//! ([`pose`]).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_game::hooks::Player;

use crate::mousehook::{self, VehicleSeat};

/// A position sector's size, metres.
const SECTOR: f32 = 32.0;
/// How long the player's ped stays the same before the route starts.
const SETTLE: Duration = Duration::from_secs(2);
/// The longest step a tick takes, seconds (a hitch does not throw the
/// player far).
const LONGEST_STEP: f32 = 0.1;
/// The route's speed without `LARP_NOCLIP_SPEED`, and by hand, slow and
/// fast, m/s.
const ROUTE_SPEED: f32 = 45.0;
const HAND_SPEED: f32 = 10.0;
const HAND_FAST: f32 = 45.0;
/// The entity type byte of a ped.
const ENTITY_PED: u8 = 3;

struct Config {
    base: usize,
    player: Player,
    by_hand: bool,
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// Flying by hand (F5).
static ON: AtomicBool = AtomicBool::new(false);
static F5_DOWN: AtomicBool = AtomicBool::new(false);
/// The input by hand: right, forward, up (-1 to 1), fast (0 or 1), as f32
/// bits.
static INPUT: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];

struct Fly {
    /// Our world position, set every tick.
    at: [f32; 3],
    last: Instant,
    /// When the position was last logged.
    said: Instant,
}

struct State {
    /// The player's ped and since when it is that one.
    seen: Option<(usize, Instant)>,
    fly: Option<Fly>,
    /// The route's next point, and when the route started.
    next: usize,
    started: Option<Instant>,
    /// Why the title is paused, while it is.
    paused: Option<&'static str>,
    /// Why the player is not moved, while that holds.
    refused: Option<String>,
    /// The route (`LARP_NOCLIP_ROUTE`, or the benchmark's) and its speed.
    route: Vec<[f32; 3]>,
    speed: f32,
}

static STATE: Mutex<State> = Mutex::new(State {
    seen: None,
    fly: None,
    next: 0,
    started: None,
    paused: None,
    refused: None,
    route: Vec::new(),
    speed: ROUTE_SPEED,
});

/// `x,y,z/x,y,z/...`, world metres.
fn parse_route(text: &str) -> Result<Vec<[f32; 3]>, String> {
    text.split('/')
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            let v: Vec<f32> = p
                .split(',')
                .map(|n| n.trim().parse::<f32>())
                .collect::<Result<_, _>>()
                .map_err(|e| format!("{p:?}: {e}"))?;
            match v[..] {
                [x, y, z] if v.iter().all(|n| n.is_finite()) => Ok([x, y, z]),
                _ => Err(format!("{p:?}: not three numbers x,y,z")),
            }
        })
        .collect()
}

/// Reads the noclip's switches and, if one asks for it, readies the noclip
/// for the image at `base` with this build's `player` table. Call before
/// the title runs.
pub fn install(player: Option<&Player>, base: usize) {
    let route_text = std::env::var("LARP_NOCLIP_ROUTE")
        .ok()
        .filter(|v| !v.trim().is_empty());
    let by_hand = std::env::var("LARP_NOCLIP").is_ok_and(|v| v.trim() == "1");
    let bench = crate::bench::wanted();
    if route_text.is_none() && !by_hand && !bench {
        return;
    }
    let Some(player) = player else {
        tracing::warn!(
            "noclip: no player table for this build: LARP_NOCLIP and LARP_NOCLIP_ROUTE do nothing"
        );
        return;
    };
    let f = &player.set_position;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`;
    // the function's first bytes lie in its code.
    if unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry
    {
        tracing::warn!(
            "noclip: the set position at title+{:#x} is not the code the table names: LARP_NOCLIP and LARP_NOCLIP_ROUTE do nothing",
            f.rva
        );
        return;
    }
    let route = match route_text.as_deref().map(parse_route) {
        None => Vec::new(),
        Some(Ok(route)) => route,
        Some(Err(e)) => {
            tracing::warn!("noclip: LARP_NOCLIP_ROUTE not read ({e}): no route");
            Vec::new()
        }
    };
    let speed = match std::env::var("LARP_NOCLIP_SPEED")
        .ok()
        .map(|v| v.trim().parse::<f32>())
    {
        None => ROUTE_SPEED,
        Some(Ok(v)) if v.is_finite() && v > 0.0 => v,
        Some(_) => {
            tracing::warn!(
                "noclip: LARP_NOCLIP_SPEED is not a speed above 0 m/s: {ROUTE_SPEED} m/s"
            );
            ROUTE_SPEED
        }
    };
    if !route.is_empty() {
        tracing::info!(
            points = route.len(),
            speed_m_per_s = speed,
            "noclip: route set; it starts 2 s after the player's ped is in the world, and holds the player at its last point"
        );
    }
    if by_hand {
        tracing::info!("noclip: F5 flies the player by hand (LARP_NOCLIP=1)");
    }
    if route.is_empty() && !by_hand && !bench {
        return;
    }
    {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        s.route = route;
        s.speed = speed;
    }
    let _ = CONFIG.set(Config {
        base,
        player: *player,
        by_hand,
    });
}

/// Whether F5 is taken for the noclip by hand.
pub(crate) fn by_hand_allowed() -> bool {
    CONFIG.get().is_some_and(|c| c.by_hand)
}

/// The input poll's state (`modules::gameinput`): F5 turns the noclip by
/// hand on or off; while it is on, the movement is kept for [`tick`], and
/// `true` says the title is not to see it.
pub(crate) fn input(f5: bool, right: f32, forward: f32, up: f32, fast: bool) -> bool {
    if f5 && !F5_DOWN.swap(true, Relaxed) {
        let on = !ON.fetch_xor(true, Relaxed);
        tracing::info!(on, "noclip: F5");
    } else if !f5 {
        F5_DOWN.store(false, Relaxed);
    }
    let on = ON.load(Relaxed);
    let values = if on {
        [right, forward, up, if fast { 1.0 } else { 0.0 }]
    } else {
        [0.0; 4]
    };
    for (slot, v) in INPUT.iter().zip(values) {
        slot.store(v.to_bits(), Relaxed);
    }
    on
}

fn ptr_ok(at: usize) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// # Safety
/// `at` must be readable for 12 bytes.
unsafe fn vec3(at: usize) -> [f32; 3] {
    // SAFETY: the caller's.
    unsafe { std::array::from_fn(|k| ((at + 4 * k) as *const f32).read_volatile()) }
}

/// The ped's world position: its place in its sector plus the sector.
///
/// # Safety
/// `ped` must be a live ped.
unsafe fn world(c: &Config, ped: usize) -> [f32; 3] {
    let at = ped + c.player.position_at;
    // SAFETY: the ped's matrix (the caller's).
    let ([x, y, z], sector) = unsafe { (vec3(at), ((at + 12) as *const u32).read_volatile()) };
    let (sx, sy) = (sector as u16 as i16, (sector >> 16) as u16 as i16);
    [x + SECTOR * f32::from(sx), y + SECTOR * f32::from(sy), z]
}

/// The ped's set position, if the ped is one the noclip may move: a ped,
/// whose vtable has the expected set position (the player's), on foot.
///
/// # Safety
/// `ped` must be the title's local player pointer, read on the update thread.
unsafe fn set_position(c: &Config, ped: usize) -> Result<usize, String> {
    // SAFETY: the ped's type byte and vtable, then the vtable's entry, each
    // pointer checked before it is read through.
    unsafe {
        let kind = ((ped + c.player.type_at) as *const u8).read_volatile();
        if kind != ENTITY_PED {
            return Err(format!("the player is not a ped (entity type {kind})"));
        }
        let vtable = (ped as *const usize).read_volatile();
        if !ptr_ok(vtable) {
            return Err(format!("the ped's vtable {vtable:#x} is not a pointer"));
        }
        let set = ((vtable + 8 * c.player.set_position_slot) as *const usize).read_volatile();
        if set != c.base + c.player.set_position.rva {
            return Err(format!(
                "the ped's set position is at title+{:#x}, not +{:#x}: another build, or not the player",
                set.wrapping_sub(c.base),
                c.player.set_position.rva
            ));
        }
        let seat = mousehook::vehicle_seat_for_player(c.base, ped as u64);
        if seat != VehicleSeat::None {
            return Err(format!(
                "the player is in a vehicle ({seat:?}): only moved on foot"
            ));
        }
        Ok(set)
    }
}

/// One noclip step, at the start of an in-game tick on the title's update
/// thread (`apps/larp` `hooks.rs` `ingame_ticking`). `camera` gives the
/// camera's right and forward, for the noclip by hand.
pub fn tick(camera: impl FnOnce() -> Option<([f32; 3], [f32; 3])>) {
    let Some(c) = CONFIG.get() else { return };
    let by_hand = ON.load(Relaxed);
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = &mut *guard;
    if !by_hand && s.route.is_empty() {
        s.fly = None;
        return;
    }
    // SAFETY: the player pointer, a qword in the build's `.data`.
    let ped = unsafe { ((c.base + c.player.ped) as *const usize).read_volatile() };
    let now = Instant::now();
    if !ptr_ok(ped) {
        if s.seen.take().is_some() {
            tracing::info!("noclip: the player's ped is gone");
        }
        s.fly = None;
        return;
    }
    let since = match s.seen {
        Some((p, since)) if p == ped => since,
        _ => {
            tracing::info!(
                ped = format_args!("{ped:#x}"),
                "noclip: the player's ped is there; moving it once it stays 2 s"
            );
            s.seen = Some((ped, now));
            s.fly = None;
            now
        }
    };
    if now.duration_since(since) < SETTLE {
        return;
    }
    // SAFETY: the image of this build (the table's hash).
    if let Some(cause) = unsafe { mousehook::paused_at(c.base) } {
        if s.paused.replace(cause).is_none() {
            tracing::info!(
                cause,
                "noclip: the title is paused; the player is not moved"
            );
        }
        if let Some(f) = s.fly.as_mut() {
            f.last = now;
        }
        return;
    }
    if let Some(cause) = s.paused.take() {
        tracing::info!(was = cause, "noclip: the title runs again");
    }
    // SAFETY: the player pointer, just read on the update thread.
    let set = match unsafe { set_position(c, ped) } {
        Ok(set) => set,
        Err(why) => {
            if s.refused.as_deref() != Some(why.as_str()) {
                tracing::info!(why = why.as_str(), "noclip: the player is not moved");
                s.refused = Some(why);
            }
            s.fly = None;
            return;
        }
    };
    if s.refused.take().is_some() {
        tracing::info!("noclip: the player can be moved again");
    }
    let State {
        fly,
        next,
        started,
        route,
        speed,
        ..
    } = s;
    let f = fly.get_or_insert_with(|| {
        // SAFETY: the ped, checked above.
        let here = unsafe { world(c, ped) };
        tracing::info!(
            x = format_args!("{:.1}", here[0]),
            y = format_args!("{:.1}", here[1]),
            z = format_args!("{:.1}", here[2]),
            "noclip: flying from here"
        );
        Fly {
            at: here,
            last: now,
            said: now,
        }
    });
    let dt = now.duration_since(f.last).as_secs_f32().min(LONGEST_STEP);
    f.last = now;
    if by_hand {
        let input: [f32; 4] = std::array::from_fn(|i| f32::from_bits(INPUT[i].load(Relaxed)));
        // SAFETY: the ped's matrix (the ped checked above).
        let (right, forward) = camera().unwrap_or_else(|| unsafe {
            (
                vec3(ped + c.player.right_at),
                vec3(ped + c.player.forward_at),
            )
        });
        let step = if input[3] > 0.5 {
            HAND_FAST
        } else {
            HAND_SPEED
        } * dt;
        for k in 0..3 {
            f.at[k] += (forward[k] * input[1] + right[k] * input[0]) * step;
        }
        f.at[2] += input[2] * step;
    } else if *next < route.len() {
        let begun = *started.get_or_insert_with(|| {
            tracing::info!(
                points = route.len(),
                speed_m_per_s = *speed,
                "noclip: route start"
            );
            now
        });
        // A step may pass a point: what is left of it goes on to the next.
        let mut step = *speed * dt;
        while step > 0.0 && *next < route.len() {
            let to = route[*next];
            let d = [to[0] - f.at[0], to[1] - f.at[1], to[2] - f.at[2]];
            let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if distance > step {
                for k in 0..3 {
                    f.at[k] += d[k] / distance * step;
                }
                break;
            }
            f.at = to;
            step -= distance;
            *next += 1;
            let seconds = now.duration_since(begun).as_secs_f32();
            tracing::info!(
                point = *next,
                x = to[0],
                y = to[1],
                z = to[2],
                seconds = format_args!("{seconds:.1}"),
                "noclip: route point reached"
            );
            if *next == route.len() {
                tracing::info!(
                    seconds = format_args!("{seconds:.1}"),
                    "noclip: route done; the player is held at its last point"
                );
            }
        }
    }
    #[repr(C, align(16))]
    struct Position([f32; 4]);
    let to = Position([f.at[0], f.at[1], f.at[2], 0.0]);
    type SetPosition = unsafe extern "system" fn(usize, *const Position, u8, u8, u8);
    // SAFETY: the title's set position (the ped's own vtable entry, at the
    // offset expected), on its update thread before the tick's jobs, with a
    // 16-byte aligned world position, as the title's own callers call it:
    // update the world, update the physics, warp.
    unsafe { std::mem::transmute::<usize, SetPosition>(set)(ped, &to, 1, 1, 1) };
    if now.duration_since(f.said) >= Duration::from_secs(1) {
        f.said = now;
        // SAFETY: the ped, checked above.
        let back = unsafe { world(c, ped) };
        tracing::info!(
            x = format_args!("{:.1}", f.at[0]),
            y = format_args!("{:.1}", f.at[1]),
            z = format_args!("{:.1}", f.at[2]),
            read_back = format_args!("{:.1}, {:.1}, {:.1}", back[0], back[1], back[2]),
            points_reached = *next,
            by_hand,
            "noclip: where the player is (each second)"
        );
    }
}

/// Whether the noclip is readied (it can move the player).
pub(crate) fn ready() -> bool {
    CONFIG.get().is_some()
}

/// Flies the player along `route` at `speed` m/s from where he is held (or
/// stands), in place of any route before; from its last point on he is
/// held there. False if the noclip is not readied.
pub(crate) fn fly(route: Vec<[f32; 3]>, speed: f32) -> bool {
    if CONFIG.get().is_none() {
        return false;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.route = route;
    s.speed = speed.max(0.1);
    s.next = 0;
    s.started = None;
    true
}

/// The route's points reached, and its points.
pub(crate) fn progress() -> (usize, usize) {
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    (s.next, s.route.len())
}

/// Lets the player go: no route, nothing held.
pub(crate) fn release() {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.route.clear();
    s.next = 0;
    s.started = None;
    s.fly = None;
}

/// The local player as the update thread sees him.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pose {
    /// World position, metres.
    pub at: [f32; 3],
    /// The ped's forward axis in the world.
    pub forward: [f32; 3],
    pub in_vehicle: bool,
    /// Why the title is paused (its own pause bytes), if it is.
    pub paused: Option<&'static str>,
}

/// The local player's pose, if there is a ped. Call on the title's update
/// thread (the in-game tick), where the ped does not change under us.
pub(crate) fn pose() -> Option<Pose> {
    let c = CONFIG.get()?;
    // SAFETY: the player pointer, a qword in the build's `.data`.
    let ped = unsafe { ((c.base + c.player.ped) as *const usize).read_volatile() };
    if !ptr_ok(ped) {
        return None;
    }
    // SAFETY: the live player ped (its pointer checked) on the update
    // thread: its type byte, its matrix; the image's pause bytes.
    unsafe {
        if ((ped + c.player.type_at) as *const u8).read_volatile() != ENTITY_PED {
            return None;
        }
        let at = world(c, ped);
        let forward = vec3(ped + c.player.forward_at);
        if !at.iter().chain(&forward).all(|v| v.is_finite()) {
            return None;
        }
        Some(Pose {
            at,
            forward,
            in_vehicle: mousehook::vehicle_seat_for_player(c.base, ped as u64) != VehicleSeat::None,
            paused: mousehook::paused_at(c.base),
        })
    }
}
