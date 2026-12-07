// SPDX-License-Identifier: GPL-3.0-or-later
//! The in-game benchmark, unattended (`LARP_BENCH`): from the start, with
//! nobody at the pad, it presses through the title's start screens to the
//! world, sets the clock and the weather, measures, writes one line per
//! measured step to the log and ends the title as a closed window does.
//!
//! Ported from ReVIctory (`crates/victory-hle/src/bench.rs`, a VIctory fork,
//! GPL-3.0-or-later): the steps and their TOML form, the built-in `smoke`
//! and `cruise` runs, the scripted pad, the clock and weather functions of
//! the same build. What differs here: the title's functions are called and
//! the player is read on the update thread at the start of each in-game
//! tick ([`tick`], from `apps/larp` `hooks.rs` `ingame_ticking`) instead of
//! the title's task queue; the player is moved by the layer's noclip
//! (`crate::noclip`: the title's own set position, every tick) instead of
//! writing his matrix; the frames are measured where the layer presents
//! them (`larp_gpu::bench`), with each frame's time, not a count alone.
//!
//! `LARP_BENCH` is one of:
//! - `builtin:smoke [key=value ...]`: wait for the world, clock and weather,
//!   measure `measure_s` seconds standing at the spawn, end.
//! - `builtin:cruise [key=value ...]`: the same, then the player flies
//!   through walls `cruise_s` seconds forward at `cruise_speed` m/s,
//!   `cruise_z_offset` m up, measured, and the same way back, measured.
//! - a path to a TOML file of ReVIctory's form: global keys, `[[step]]`
//!   tables (`type` = `wait_world`, `free_player`, `wait`, `press`, `hold`,
//!   `env`, `teleport`, `glide`, `measure`, `release`, `exit`) and/or
//!   `[[spot]]` tables (a place to teleport to, measure, and cruise from).
//!
//! The global keys after `builtin:<name>`, or at the top of the file:
//! `world_timeout_s` (300), `world_settle_s` (16), `settle_s` (6),
//! `measure_s` (15; cruise's idle measure 10), `cruise_s` (15),
//! `cruise_speed` (30), `cruise_z_offset` (8), `hour` (12), `minute` (0),
//! `weather` (0; an index in the title's weather table), `freeze_clock`
//! (true), `lock_env` (true: false leaves clock and weather alone),
//! `exit_vehicle` (true), `free_move_s` (1), `auto_exit` (true),
//! `timeout_s` (900: past it the run is ended as failed), `glide_between`.
//!
//! The log lines, each on one line, from the target `larp_hle::bench`:
//! `BENCH_START`, `BENCH_WAIT` (every 10 s while waiting for the world),
//! `BENCH_WORLD_READY`, `BENCH_ENV`, `BENCH_STEP name=... seconds=...
//! frames=... fps=... ms_mean=... ms_median=... ms_p95=... ms_p99=...
//! ms_max=... gpu_ms=... card_gfx_ms=... card_compute_ms=...` per measured
//! step, `BENCH_ERROR`, then `BENCH_DONE status=ok|failed|timeout`. A
//! failed run ends with exit code 3.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_game::hooks::Environment;

use crate::noclip;

// ---------------------------------------------------------------------------
// The scripted pad, on host slot 0 (`modules::gameinput`, `benchpad`)
// ---------------------------------------------------------------------------

pub(crate) const BTN_MENU: u32 = 0x1;
pub(crate) const BTN_VIEW: u32 = 0x2;
pub(crate) const BTN_A: u32 = 0x4;
pub(crate) const BTN_B: u32 = 0x8;
pub(crate) const BTN_X: u32 = 0x10;
pub(crate) const BTN_Y: u32 = 0x20;
pub(crate) const BTN_UP: u32 = 0x40;
pub(crate) const BTN_DOWN: u32 = 0x80;
pub(crate) const BTN_LEFT: u32 = 0x100;
pub(crate) const BTN_RIGHT: u32 = 0x200;
pub(crate) const BTN_LEFT_SHOULDER: u32 = 0x400;
pub(crate) const BTN_RIGHT_SHOULDER: u32 = 0x800;
pub(crate) const BTN_LEFT_STICK: u32 = 0x1000;
pub(crate) const BTN_RIGHT_STICK: u32 = 0x2000;

/// The benchmark's pad: buttons (GameInput's bits), triggers 0 to 1,
/// sticks -1 to 1 (up positive).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

impl Pad {
    pub fn is_active(&self) -> bool {
        self.buttons != 0
            || [self.left_trigger, self.right_trigger, self.left_x, self.left_y, self.right_x, self.right_y]
                .iter()
                .any(|v| *v != 0.0)
    }
}

static PAD_ACTIVE: AtomicBool = AtomicBool::new(false);
static PAD: Mutex<Pad> =
    Mutex::new(Pad { buttons: 0, left_trigger: 0.0, right_trigger: 0.0, left_x: 0.0, left_y: 0.0, right_x: 0.0, right_y: 0.0 });

/// The benchmark's pad now, `None` at rest (one relaxed load then).
#[inline]
pub(crate) fn pad() -> Option<Pad> {
    if !PAD_ACTIVE.load(Relaxed) {
        return None;
    }
    let pad = *lock(&PAD);
    pad.is_active().then_some(pad)
}

fn set_pad(pad: Pad) {
    *lock(&PAD) = pad;
    PAD_ACTIVE.store(pad.is_active(), Relaxed);
}

fn clear_pad() {
    set_pad(Pad::default());
}

/// Presses `buttons` for `hold`, then lets go.
fn press(buttons: u32, hold: Duration) {
    set_pad(Pad { buttons, ..Pad::default() });
    std::thread::sleep(hold);
    clear_pad();
}

/// A button's name (any case) as GameInput's bit.
pub fn parse_button(name: &str) -> Option<u32> {
    match name.trim().to_ascii_uppercase().as_str() {
        "MENU" | "START" => Some(BTN_MENU),
        "VIEW" | "BACK" | "SELECT" => Some(BTN_VIEW),
        "A" => Some(BTN_A),
        "B" => Some(BTN_B),
        "X" => Some(BTN_X),
        "Y" => Some(BTN_Y),
        "UP" | "DPAD_UP" => Some(BTN_UP),
        "DOWN" | "DPAD_DOWN" => Some(BTN_DOWN),
        "LEFT" | "DPAD_LEFT" => Some(BTN_LEFT),
        "RIGHT" | "DPAD_RIGHT" => Some(BTN_RIGHT),
        "LB" | "L1" | "LEFT_SHOULDER" => Some(BTN_LEFT_SHOULDER),
        "RB" | "R1" | "RIGHT_SHOULDER" => Some(BTN_RIGHT_SHOULDER),
        "LS" | "L3" | "LEFT_STICK" => Some(BTN_LEFT_STICK),
        "RS" | "R3" | "RIGHT_STICK" => Some(BTN_RIGHT_STICK),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Steps and their TOML form (ReVIctory's)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct BenchConfig {
    pub world_timeout_s: f64,
    /// After the player is in the world: time for the title's camera and
    /// intro to hand over.
    pub world_settle_s: f64,
    pub settle_s: f64,
    pub measure_s: f64,
    pub cruise_s: f64,
    pub cruise_speed: f32,
    pub cruise_z_offset: f32,
    pub glide_between: bool,
    pub hour: Option<u32>,
    pub minute: Option<u32>,
    pub weather: Option<u32>,
    pub freeze_clock: bool,
    pub lock_env: bool,
    pub exit_vehicle: bool,
    pub free_move_s: f64,
    pub auto_exit: bool,
    /// The whole run's limit, seconds (0: none).
    pub timeout_s: f64,
    pub steps: Vec<Step>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            world_timeout_s: 300.0,
            world_settle_s: 16.0,
            settle_s: 6.0,
            measure_s: 15.0,
            cruise_s: 15.0,
            cruise_speed: 30.0,
            cruise_z_offset: 8.0,
            glide_between: false,
            hour: Some(12),
            minute: Some(0),
            weather: Some(0),
            freeze_clock: true,
            lock_env: true,
            exit_vehicle: true,
            free_move_s: 1.0,
            auto_exit: true,
            timeout_s: 900.0,
            steps: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Presses A every 1.6 s (from 4 s on) until the player stands in the
    /// world, unpaused, for 3 s; then waits `settle_s`.
    WaitWorld { press_a: bool, timeout_s: f64, settle_s: f64 },
    /// Out of a vehicle (Y), and the left stick forward `nudge_s`.
    FreePlayer { exit_vehicle: bool, nudge_s: f64 },
    Wait { seconds: f64 },
    Press { buttons: u32, hold_ms: u64, after_ms: u64, repeat: u32 },
    Hold { name: String, pad: Pad, seconds: f64 },
    Env { hour: Option<u32>, minute: u32, weather: Option<u32>, freeze: bool },
    /// The player put at a place and held there (noclip).
    Teleport { name: String, x: f32, y: f32, z: f32, exit_vehicle: bool },
    /// The player flown through walls in a straight line at `speed` m/s
    /// (noclip): from `start` (or where he is) plus `z_offset`, to `end`
    /// plus `z_offset`, or along `heading` (or his own) plus
    /// `heading_offset` for `seconds`; measured unless `measure` is false.
    Glide {
        name: String,
        start: Option<(f32, f32, f32)>,
        end: Option<(f32, f32, f32)>,
        heading: Option<f32>,
        heading_offset: f32,
        z_offset: f32,
        speed: f32,
        seconds: Option<f64>,
        settle_s: f64,
        measure: bool,
        exit_vehicle: bool,
    },
    Measure { name: String, settle_s: f64, seconds: f64 },
    /// Lets the player go (no noclip route, nothing held).
    Release,
    Exit,
}

fn env_step(cfg: &BenchConfig) -> Option<Step> {
    (cfg.lock_env && (cfg.hour.is_some() || cfg.weather.is_some())).then(|| Step::Env {
        hour: cfg.hour,
        minute: cfg.minute.unwrap_or(0),
        weather: cfg.weather,
        freeze: cfg.freeze_clock,
    })
}

/// `builtin:smoke`: the world, clock and weather, `measure_s` at the spawn.
fn builtin_smoke(cfg: &mut BenchConfig) {
    cfg.steps.push(Step::WaitWorld { press_a: true, timeout_s: cfg.world_timeout_s, settle_s: cfg.world_settle_s });
    let env = env_step(cfg);
    cfg.steps.extend(env);
    cfg.steps.push(Step::Measure { name: "spawn".to_owned(), settle_s: cfg.settle_s, seconds: cfg.measure_s });
    cfg.steps.push(Step::Exit);
}

/// `builtin:cruise`: the smoke's idle measure, then a noclip flight
/// forward and back (world streaming).
fn builtin_cruise(cfg: &mut BenchConfig, measure_given: bool) {
    cfg.steps.push(Step::WaitWorld { press_a: true, timeout_s: cfg.world_timeout_s, settle_s: cfg.world_settle_s });
    let env = env_step(cfg);
    cfg.steps.extend(env);
    cfg.steps.push(Step::FreePlayer { exit_vehicle: cfg.exit_vehicle, nudge_s: cfg.free_move_s });
    let idle = if measure_given { cfg.measure_s } else { 10.0 };
    cfg.steps.push(Step::Measure { name: "spawn_idle".to_owned(), settle_s: cfg.settle_s.min(4.0), seconds: idle });
    for (name, offset, z) in [("cruise_out", 0.0, cfg.cruise_z_offset), ("cruise_back", 180.0, 0.0)] {
        cfg.steps.push(Step::Glide {
            name: name.to_owned(),
            start: None,
            end: None,
            heading: None,
            heading_offset: offset,
            z_offset: z,
            speed: cfg.cruise_speed,
            seconds: Some(cfg.cruise_s),
            settle_s: 0.5,
            measure: true,
            exit_vehicle: cfg.exit_vehicle,
        });
    }
    cfg.steps.push(Step::Exit);
}

#[derive(Default)]
struct RawSection {
    kind: SectionKind,
    fields: Vec<(String, String)>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum SectionKind {
    #[default]
    Global,
    Step,
    Spot,
}

impl RawSection {
    fn get(&self, key: &str) -> Option<&str> {
        self.fields.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    fn get_str(&self, key: &str) -> Option<String> {
        Some(unquote(self.get(key)?))
    }
    fn get_f64(&self, key: &str) -> Option<f64> {
        unquote(self.get(key)?).parse::<f64>().ok().filter(|v| v.is_finite())
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        unquote(self.get(key)?).parse::<f32>().ok().filter(|v| v.is_finite())
    }
    fn get_u32(&self, key: &str) -> Option<u32> {
        unquote(self.get(key)?).parse::<u32>().ok()
    }
    fn get_u64(&self, key: &str) -> Option<u64> {
        unquote(self.get(key)?).parse::<u64>().ok()
    }
    fn get_bool(&self, key: &str) -> Option<bool> {
        match unquote(self.get(key)?).to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Some(true),
            "false" | "0" | "no" | "off" => Some(false),
            _ => None,
        }
    }
    fn get_buttons(&self, key: &str) -> Result<u32, String> {
        let Some(raw) = self.get(key) else { return Ok(0) };
        let inner = raw.trim().trim_start_matches('[').trim_end_matches(']');
        let mut mask = 0;
        for tok in inner.split(',') {
            let name = unquote(tok);
            if name.is_empty() {
                continue;
            }
            mask |= parse_button(&name).ok_or_else(|| format!("unknown gamepad button '{name}'"))?;
        }
        Ok(mask)
    }
}

fn unquote(s: &str) -> String {
    let s = s.trim();
    let quoted = s.len() >= 2 && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')));
    if quoted { s[1..s.len() - 1].to_owned() } else { s.to_owned() }
}

fn strip_comment(line: &str) -> &str {
    let (mut double, mut single) = (false, false);
    for (i, ch) in line.char_indices() {
        match ch {
            '"' if !single => double = !double,
            '\'' if !double => single = !single,
            '#' if !double && !single => return &line[..i],
            _ => {}
        }
    }
    line
}

/// The global keys (see the module's doc) onto `cfg`; whether `measure_s`
/// was among them.
fn apply_globals(cfg: &mut BenchConfig, g: &RawSection) -> bool {
    if let Some(v) = g.get_f64("world_timeout_s") {
        cfg.world_timeout_s = v.max(1.0);
    }
    if let Some(v) = g.get_f64("world_settle_s") {
        cfg.world_settle_s = v.max(0.0);
    }
    if let Some(v) = g.get_f64("settle_s") {
        cfg.settle_s = v.max(0.0);
    }
    let measure_given = g.get_f64("measure_s").or_else(|| g.get_f64("seconds"));
    if let Some(v) = measure_given {
        cfg.measure_s = v.max(0.1);
    }
    if let Some(v) = g.get_f64("cruise_s") {
        cfg.cruise_s = v.max(0.0);
    }
    if g.get_bool("cruise") == Some(false) {
        cfg.cruise_s = 0.0;
    }
    if let Some(v) = g.get_f32("cruise_speed") {
        cfg.cruise_speed = v.max(0.5);
    }
    if let Some(v) = g.get_f32("cruise_z_offset") {
        cfg.cruise_z_offset = v;
    }
    if let Some(v) = g.get_bool("glide_between") {
        cfg.glide_between = v;
    }
    if let Some(v) = g.get_u32("hour") {
        cfg.hour = Some(v);
    }
    if let Some(v) = g.get_u32("minute") {
        cfg.minute = Some(v);
    }
    if let Some(v) = g.get_u32("weather") {
        cfg.weather = Some(v);
    }
    if let Some(v) = g.get_bool("freeze_clock") {
        cfg.freeze_clock = v;
    }
    if let Some(v) = g.get_bool("lock_env") {
        cfg.lock_env = v;
    }
    if let Some(v) = g.get_bool("exit_vehicle") {
        cfg.exit_vehicle = v;
    }
    if let Some(v) = g.get_f64("free_move_s") {
        cfg.free_move_s = v.max(0.0);
    }
    if let Some(v) = g.get_bool("auto_exit") {
        cfg.auto_exit = v;
    }
    if let Some(v) = g.get_f64("timeout_s") {
        cfg.timeout_s = v.max(0.0);
    }
    measure_given.is_some()
}

/// A `LARP_BENCH` TOML text: global keys, `[[step]]` and/or `[[spot]]`.
pub fn parse_config(text: &str) -> Result<BenchConfig, String> {
    let mut sections = vec![RawSection::default()];
    for (lineno, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("[[") && line.ends_with("]]") {
            let kind = match line[2..line.len() - 2].trim() {
                "step" => SectionKind::Step,
                "spot" => SectionKind::Spot,
                other => return Err(format!("line {}: unsupported table [[{other}]] (expected [[step]] or [[spot]])", lineno + 1)),
            };
            sections.push(RawSection { kind, fields: Vec::new() });
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!("line {}: expected key = value", lineno + 1));
        };
        sections.last_mut().expect("global section").fields.push((k.trim().to_ascii_lowercase(), v.trim().to_owned()));
    }
    let mut cfg = BenchConfig::default();
    apply_globals(&mut cfg, &sections[0]);

    struct Spot {
        name: String,
        at: (f32, f32, f32),
        heading: Option<f32>,
        settle_s: f64,
        measure_s: f64,
        cruise_s: f64,
        cruise_speed: f32,
        cruise_z_offset: f32,
        env: Option<Step>,
        exit_vehicle: bool,
    }
    let mut explicit = Vec::new();
    let mut spots: Vec<Spot> = Vec::new();
    for (idx, sec) in sections.iter().enumerate().skip(1) {
        match sec.kind {
            SectionKind::Global => {}
            SectionKind::Spot => {
                let name = sec.get_str("name").unwrap_or_else(|| format!("spot_{}", spots.len() + 1));
                let coord = |k: &str| sec.get_f32(k).ok_or_else(|| format!("spot '{name}': missing float '{k}'"));
                let at = (coord("x")?, coord("y")?, coord("z")?);
                let (hour, weather) = (sec.get_u32("hour"), sec.get_u32("weather"));
                spots.push(Spot {
                    at,
                    heading: sec.get_f32("heading"),
                    settle_s: sec.get_f64("settle_s").unwrap_or(cfg.settle_s),
                    measure_s: sec.get_f64("measure_s").or_else(|| sec.get_f64("seconds")).unwrap_or(cfg.measure_s),
                    cruise_s: if sec.get_bool("cruise") == Some(false) { 0.0 } else { sec.get_f64("cruise_s").unwrap_or(cfg.cruise_s).max(0.0) },
                    cruise_speed: sec.get_f32("cruise_speed").unwrap_or(cfg.cruise_speed).max(0.5),
                    cruise_z_offset: sec.get_f32("cruise_z_offset").unwrap_or(cfg.cruise_z_offset),
                    env: (hour.is_some() || weather.is_some()).then(|| Step::Env {
                        hour,
                        minute: sec.get_u32("minute").unwrap_or(0),
                        weather,
                        freeze: cfg.freeze_clock,
                    }),
                    exit_vehicle: sec.get_bool("exit_vehicle").unwrap_or(cfg.exit_vehicle),
                    name,
                });
            }
            SectionKind::Step => {
                let ty = sec.get_str("type").ok_or_else(|| format!("step #{idx}: missing 'type'"))?;
                let step = match ty.to_ascii_lowercase().as_str() {
                    "wait_world" => Step::WaitWorld {
                        press_a: sec.get_bool("press_a").unwrap_or(true),
                        timeout_s: sec.get_f64("timeout_s").unwrap_or(cfg.world_timeout_s),
                        settle_s: sec.get_f64("settle_s").unwrap_or(cfg.world_settle_s).max(0.0),
                    },
                    "free_player" => Step::FreePlayer {
                        exit_vehicle: sec.get_bool("exit_vehicle").unwrap_or(cfg.exit_vehicle),
                        nudge_s: sec.get_f64("nudge_s").or_else(|| sec.get_f64("free_move_s")).unwrap_or(cfg.free_move_s).max(0.0),
                    },
                    "wait" => Step::Wait { seconds: sec.get_f64("seconds").unwrap_or(1.0) },
                    "press" => Step::Press {
                        buttons: sec.get_buttons("buttons")?,
                        hold_ms: sec.get_u64("hold_ms").unwrap_or(150),
                        after_ms: sec.get_u64("after_ms").unwrap_or(500),
                        repeat: sec.get_u32("repeat").unwrap_or(1),
                    },
                    "hold" => Step::Hold {
                        name: sec.get_str("name").unwrap_or_else(|| "hold".to_owned()),
                        pad: Pad {
                            buttons: sec.get_buttons("buttons")?,
                            left_trigger: sec.get_f32("lt").unwrap_or(0.0).clamp(0.0, 1.0),
                            right_trigger: sec.get_f32("rt").unwrap_or(0.0).clamp(0.0, 1.0),
                            left_x: sec.get_f32("lx").unwrap_or(0.0).clamp(-1.0, 1.0),
                            left_y: sec.get_f32("ly").unwrap_or(0.0).clamp(-1.0, 1.0),
                            right_x: sec.get_f32("rx").unwrap_or(0.0).clamp(-1.0, 1.0),
                            right_y: sec.get_f32("ry").unwrap_or(0.0).clamp(-1.0, 1.0),
                        },
                        seconds: sec.get_f64("seconds").unwrap_or(1.0),
                    },
                    "env" => Step::Env {
                        hour: sec.get_u32("hour"),
                        minute: sec.get_u32("minute").unwrap_or(0),
                        weather: sec.get_u32("weather"),
                        freeze: sec.get_bool("freeze_clock").unwrap_or(cfg.freeze_clock),
                    },
                    "teleport" => {
                        let name = sec.get_str("name").unwrap_or_else(|| format!("teleport_{idx}"));
                        let coord = |k: &str| sec.get_f32(k).ok_or_else(|| format!("teleport '{name}': missing float '{k}'"));
                        let (x, y, z) = (coord("x")?, coord("y")?, coord("z")?);
                        Step::Teleport { x, y, z, exit_vehicle: sec.get_bool("exit_vehicle").unwrap_or(cfg.exit_vehicle), name }
                    }
                    "glide" | "fly" | "noclip" => {
                        let name = sec.get_str("name").unwrap_or_else(|| format!("glide_{idx}"));
                        let start = match (sec.get_f32("x"), sec.get_f32("y"), sec.get_f32("z")) {
                            (Some(x), Some(y), Some(z)) => Some((x, y, z)),
                            (None, None, None) => None,
                            _ => return Err(format!("glide '{name}': provide all of x, y, z or none")),
                        };
                        let end = match (sec.get_f32("to_x"), sec.get_f32("to_y"), sec.get_f32("to_z")) {
                            (Some(x), Some(y), Some(z)) => Some((x, y, z)),
                            (Some(x), Some(y), None) => Some((x, y, f32::NAN)),
                            (None, None, None) => None,
                            _ => return Err(format!("glide '{name}': provide to_x and to_y (and optional to_z)")),
                        };
                        let speed = sec.get_f32("speed").unwrap_or(30.0).max(0.5);
                        Step::Glide {
                            start,
                            end,
                            heading: sec.get_f32("heading"),
                            heading_offset: if sec.get_bool("reverse") == Some(true) { 180.0 } else { sec.get_f32("heading_offset").unwrap_or(0.0) },
                            z_offset: sec.get_f32("z_offset").unwrap_or(0.0),
                            speed,
                            seconds: sec.get_f64("seconds").or_else(|| sec.get_f32("distance").map(|d| f64::from(d.abs() / speed))),
                            settle_s: sec.get_f64("settle_s").unwrap_or(0.5).max(0.0),
                            measure: sec.get_bool("measure").unwrap_or(true),
                            exit_vehicle: sec.get_bool("exit_vehicle").unwrap_or(cfg.exit_vehicle),
                            name,
                        }
                    }
                    "measure" => Step::Measure {
                        name: sec.get_str("name").unwrap_or_else(|| format!("spot_{idx}")),
                        settle_s: sec.get_f64("settle_s").unwrap_or(cfg.settle_s),
                        seconds: sec.get_f64("seconds").unwrap_or(cfg.measure_s),
                    },
                    "release" => Step::Release,
                    "exit" => Step::Exit,
                    other => return Err(format!("step #{idx}: unknown type '{other}'")),
                };
                explicit.push(step);
            }
        }
    }

    // `[[spot]]` bookmarks expand to a whole run.
    if !spots.is_empty() {
        if !explicit.iter().any(|s| matches!(s, Step::WaitWorld { .. })) {
            cfg.steps.push(Step::WaitWorld { press_a: true, timeout_s: cfg.world_timeout_s, settle_s: cfg.world_settle_s });
        }
        let env = env_step(&cfg);
        cfg.steps.extend(env);
        for (i, spot) in spots.iter().enumerate() {
            cfg.steps.extend(spot.env.clone());
            if !cfg.glide_between || i == 0 {
                cfg.steps.push(Step::Teleport {
                    name: spot.name.clone(),
                    x: spot.at.0,
                    y: spot.at.1,
                    z: spot.at.2,
                    exit_vehicle: spot.exit_vehicle,
                });
            }
            let idle = if spot.cruise_s > 0.0 || cfg.glide_between { format!("{}_idle", spot.name) } else { spot.name.clone() };
            cfg.steps.push(Step::Measure { name: idle, settle_s: spot.settle_s, seconds: spot.measure_s });
            let glide = |name: String, end: Option<(f32, f32, f32)>, seconds: Option<f64>| Step::Glide {
                name,
                start: Some(spot.at),
                end,
                heading: spot.heading,
                heading_offset: 0.0,
                z_offset: spot.cruise_z_offset,
                speed: spot.cruise_speed,
                seconds,
                settle_s: 0.5,
                measure: true,
                exit_vehicle: spot.exit_vehicle,
            };
            if cfg.glide_between {
                if let Some(next) = spots.get(i + 1) {
                    cfg.steps.push(glide(format!("{}_to_{}", spot.name, next.name), Some(next.at), None));
                }
            } else if spot.cruise_s > 0.0 {
                cfg.steps.push(glide(format!("{}_cruise", spot.name), None, Some(spot.cruise_s)));
            }
        }
    }
    cfg.steps.extend(explicit);
    if cfg.auto_exit && !cfg.steps.is_empty() && !matches!(cfg.steps.last(), Some(Step::Exit)) {
        cfg.steps.push(Step::Exit);
    }
    Ok(cfg)
}

/// `LARP_BENCH`'s value as a run: `builtin:smoke` / `builtin:cruise` with
/// optional `key=value` words after, or a TOML file's path.
pub fn load_spec(spec: &str) -> Result<BenchConfig, String> {
    let spec = spec.trim();
    let mut words = spec.split_whitespace();
    let first = words.next().unwrap_or_default().to_ascii_lowercase();
    let builtin = match first.as_str() {
        "builtin:smoke" | "smoke" | "1" | "on" => Some(false),
        "builtin:cruise" | "cruise" => Some(true),
        _ => None,
    };
    let Some(cruise) = builtin else {
        let text = std::fs::read_to_string(spec).map_err(|e| format!("reading benchmark config '{spec}': {e}"))?;
        return parse_config(&text);
    };
    let mut g = RawSection::default();
    for word in words {
        let (k, v) = word.split_once('=').ok_or_else(|| format!("'{word}': expected key=value after the built-in's name"))?;
        g.fields.push((k.trim().to_ascii_lowercase(), v.trim().to_owned()));
    }
    let mut cfg = BenchConfig::default();
    let measure_given = apply_globals(&mut cfg, &g);
    if cruise {
        builtin_cruise(&mut cfg, measure_given);
    } else {
        builtin_smoke(&mut cfg);
    }
    if !cfg.auto_exit {
        cfg.steps.retain(|s| !matches!(s, Step::Exit));
    }
    Ok(cfg)
}

// ---------------------------------------------------------------------------
// Directions (ReVIctory's heading convention: 0 = +Y, 90 = -X)
// ---------------------------------------------------------------------------

/// Heading in `[0, 360)` degrees from a forward vector.
pub fn heading_from_forward(fx: f32, fy: f32) -> f32 {
    if fx == 0.0 && fy == 0.0 {
        return 0.0;
    }
    (-fx).atan2(fy).to_degrees().rem_euclid(360.0)
}

/// `(x, y)` moved `distance` metres along `heading_deg`.
pub fn forward_endpoint(x: f32, y: f32, heading_deg: f32, distance: f32) -> (f32, f32) {
    let (s, c) = heading_deg.to_radians().sin_cos();
    (x - s * distance, y + c * distance)
}

// ---------------------------------------------------------------------------
// The update thread's share ([`tick`])
// ---------------------------------------------------------------------------

/// Whether `LARP_BENCH` asks for a run.
pub fn wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| std::env::var("LARP_BENCH").is_ok_and(|v| !v.trim().is_empty()))
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static TICKS: AtomicU64 = AtomicU64::new(0);
/// The player's pose at the last in-game tick, and when.
static POSE: Mutex<Option<(Option<noclip::Pose>, Instant)>> = Mutex::new(None);

struct Env {
    base: usize,
    table: Environment,
}
static ENV: OnceLock<Env> = OnceLock::new();

struct EnvOp {
    hour: Option<u32>,
    minute: u32,
    weather: Option<u32>,
    freeze: bool,
    done: std::sync::mpsc::SyncSender<Result<String, String>>,
}
static PENDING: AtomicBool = AtomicBool::new(false);
static OP: Mutex<Option<EnvOp>> = Mutex::new(None);

/// At the start of each in-game tick, on the title's update thread, before
/// the tick's jobs (`apps/larp` `hooks.rs` `ingame_ticking`): notes the
/// player's pose and runs a waiting clock and weather change. One relaxed
/// load without `LARP_BENCH`.
pub fn tick() {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    TICKS.fetch_add(1, Relaxed);
    *lock(&POSE) = Some((noclip::pose(), Instant::now()));
    if PENDING.swap(false, Relaxed)
        && let Some(op) = lock(&OP).take()
    {
        let result = std::panic::catch_unwind(|| apply_env(op.hour, op.minute, op.weather, op.freeze))
            .unwrap_or_else(|_| Err("panicked".to_owned()));
        let _ = op.done.send(result);
    }
}

fn apply_env(hour: Option<u32>, minute: u32, weather: Option<u32>, freeze: bool) -> Result<String, String> {
    let env = ENV.get().ok_or("no clock and weather functions for this build (or their code differs)")?;
    let (base, t) = (env.base, &env.table);
    let read_u32 = |rva: usize| -> u32 {
        // SAFETY: a u32 global in the build's `.data` (the table's hash).
        unsafe { ((base + rva) as *const u32).read_volatile() }
    };
    let mut parts = Vec::new();
    if let Some(h) = hour {
        let before = (read_u32(t.clock_time), read_u32(t.clock_time + 4));
        type SetClock = unsafe extern "system" fn(u32, u32, u32);
        // SAFETY: the title's own clock setter (its entry compared at
        // install), on its update thread, with an hour, a minute, a second.
        unsafe { std::mem::transmute::<usize, SetClock>(base + t.set_clock.rva)(h % 24, minute % 60, 0) };
        let after = (read_u32(t.clock_time), read_u32(t.clock_time + 4));
        parts.push(format!("clock {:02}:{:02} -> {:02}:{:02}", before.0, before.1, after.0, after.1));
    }
    if hour.is_some() || freeze {
        // SAFETY: the clock's pause byte in the build's `.data`, which the
        // clock's update reads; written on the update thread.
        unsafe { ((base + t.clock_paused) as *mut u8).write_volatile(u8::from(freeze)) };
        parts.push(format!("clock_frozen={freeze}"));
    }
    if let Some(w) = weather {
        let count = read_u32(t.weather_count);
        if w >= count {
            return Err(format!("weather {w} is not in the title's table ({count} weathers); {}", parts.join(", ")));
        }
        type SetWeather = unsafe extern "system" fn(u32, u32);
        // SAFETY: the title's own weather setter (its entry compared), on
        // its update thread; flags 1 locks the weather.
        unsafe { std::mem::transmute::<usize, SetWeather>(base + t.set_weather.rva)(w, 1) };
        parts.push(format!("weather {w} of {count}, locked"));
    }
    Ok(parts.join(", "))
}

/// The player's pose from an in-game tick in the last second, if any.
fn pose() -> Option<noclip::Pose> {
    match *lock(&POSE) {
        Some((pose, at)) if at.elapsed() < Duration::from_secs(1) => pose,
        _ => None,
    }
}

/// The time since the last in-game tick.
fn since_tick() -> Option<Duration> {
    lock(&POSE).map(|(_, at)| at.elapsed())
}

fn env_on_game_thread(hour: Option<u32>, minute: u32, weather: Option<u32>, freeze: bool) -> Result<String, String> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    *lock(&OP) = Some(EnvOp { hour, minute, weather, freeze, done: tx });
    PENDING.store(true, Relaxed);
    rx.recv_timeout(Duration::from_secs(10)).unwrap_or_else(|_| {
        PENDING.store(false, Relaxed);
        lock(&OP).take();
        Err("no in-game tick ran it within 10 s".to_owned())
    })
}

// ---------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------

fn fmt_pose(p: Option<noclip::Pose>) -> String {
    match p {
        Some(p) => format!(
            "x={:.1} y={:.1} z={:.1} heading={:.0} in_vehicle={} paused={}",
            p.at[0],
            p.at[1],
            p.at[2],
            heading_from_forward(p.forward[0], p.forward[1]),
            p.in_vehicle,
            p.paused.unwrap_or("no")
        ),
        None => "no_player".to_owned(),
    }
}

/// One measured step's line.
fn step_line(name: &str, m: &larp_gpu::bench::Measured, extra: &str) -> String {
    let (gfx, compute) = match m.card {
        Some((g, c, f)) if f > 0.0 => (format!("{:.2}", g / f), format!("{:.2}", c / f)),
        _ => ("na".to_owned(), "na".to_owned()),
    };
    format!(
        "BENCH_STEP name={name} seconds={:.1} frames={} fps={:.1} ms_mean={:.2} ms_median={:.2} ms_p95={:.2} ms_p99={:.2} \
         ms_max={:.1} gpu_ms={:.2} card_gfx_ms={gfx} card_compute_ms={compute}{extra}",
        m.elapsed.as_secs_f64(),
        m.frames(),
        m.fps(),
        m.mean_ms(),
        m.at_ms(0.5),
        m.at_ms(0.95),
        m.at_ms(0.99),
        m.at_ms(1.0),
        m.gpu_ms(),
    )
}

/// Ends the title, as its window's close does (it suspends, the layer saves
/// its pipeline cache); a failed run with exit code 3.
fn finish(status: &str, run_start: Instant, lines: &[String], spec: &str) -> ! {
    clear_pad();
    tracing::info!(
        "BENCH_DONE status={status} measured={} total_s={:.1} spec=\"{spec}\"",
        lines.len(),
        run_start.elapsed().as_secs_f64()
    );
    for l in lines {
        tracing::info!("BENCH_SUMMARY {l}");
    }
    if let Some((passes, frames)) = larp_gpu::bench::passes_summary(25) {
        tracing::info!("BENCH_PASSES frames={frames:.0} card_ms_by_pix_event_or_target_set: {passes}");
    }
    if status != "ok" {
        crate::modules::lifecycle::set_exit_code(3);
    }
    crate::modules::lifecycle::end_title("benchmark done", Box::new(|| {}));
    loop {
        std::thread::sleep(Duration::from_secs(60));
    }
}

/// Out of a vehicle (Y, twice at most) and the left stick forward.
fn free_player(exit_vehicle: bool, nudge_s: f64) {
    if exit_vehicle && pose().is_some_and(|p| p.in_vehicle) {
        for attempt in 1..=2 {
            tracing::info!(attempt, "BENCH_PREP: in a vehicle; Y to get out");
            press(BTN_Y, Duration::from_millis(160));
            let t = Instant::now();
            while t.elapsed() < Duration::from_millis(3000) && pose().is_some_and(|p| p.in_vehicle) {
                std::thread::sleep(Duration::from_millis(200));
            }
            if !pose().is_some_and(|p| p.in_vehicle) {
                std::thread::sleep(Duration::from_millis(800));
                break;
            }
        }
    }
    if nudge_s > 0.0 {
        set_pad(Pad { left_y: 1.0, ..Pad::default() });
        std::thread::sleep(Duration::from_secs_f64(nudge_s));
        clear_pad();
        std::thread::sleep(Duration::from_millis(350));
    }
}

/// Waits for the noclip's route to reach `points` points, at most `limit`.
fn wait_route(points: usize, limit: Duration) -> bool {
    let t = Instant::now();
    while t.elapsed() < limit {
        if noclip::progress().0 >= points {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn run(spec: String, cfg: BenchConfig) {
    let run_start = Instant::now();
    tracing::info!(
        "BENCH_START spec=\"{spec}\" steps={} clock_weather={} noclip={}",
        cfg.steps.len(),
        ENV.get().is_some(),
        noclip::ready()
    );
    if cfg.timeout_s > 0.0 {
        let limit = Duration::from_secs_f64(cfg.timeout_s);
        let spec = spec.clone();
        let _ = std::thread::Builder::new().name("larp: bench watchdog".into()).spawn(move || {
            std::thread::sleep(limit);
            tracing::error!("BENCH_ERROR the run took more than timeout_s={:.0}", limit.as_secs_f64());
            finish("timeout", run_start, &[], &spec);
        });
    }
    let mut lines: Vec<String> = Vec::new();
    for (idx, step) in cfg.steps.iter().enumerate() {
        let n = idx + 1;
        match step {
            Step::WaitWorld { press_a, timeout_s, settle_s } => {
                tracing::info!("BENCH_WAIT step={n} waiting for the player in the world (press_a={press_a}, timeout_s={timeout_s:.0})");
                let start = Instant::now();
                let limit = Duration::from_secs_f64(timeout_s.max(1.0));
                let mut last_press = start;
                let mut last_said = start;
                let mut presses = 0u32;
                let mut ready_since: Option<Instant> = None;
                let mut ready = false;
                while start.elapsed() < limit {
                    let p = pose();
                    let here = p.filter(|p| p.paused.is_none() && p.at[0].hypot(p.at[1]) >= 1.0);
                    if here.is_some() {
                        let since = *ready_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= Duration::from_secs(3) {
                            ready = true;
                            break;
                        }
                    } else {
                        ready_since = None;
                    }
                    if last_said.elapsed() >= Duration::from_secs(10) {
                        last_said = Instant::now();
                        tracing::info!(
                            "BENCH_WAIT elapsed_s={:.0} presses={presses} ticks={} since_tick_ms={} {}",
                            start.elapsed().as_secs_f64(),
                            TICKS.load(Relaxed),
                            since_tick().map_or("none".to_owned(), |d| d.as_millis().to_string()),
                            fmt_pose(p)
                        );
                    }
                    if *press_a
                        && ready_since.is_none()
                        && start.elapsed() >= Duration::from_secs(4)
                        && last_press.elapsed() >= Duration::from_millis(1600)
                    {
                        press(BTN_A, Duration::from_millis(140));
                        presses += 1;
                        last_press = Instant::now();
                    } else {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
                clear_pad();
                if !ready {
                    tracing::error!("BENCH_ERROR step={n} no player in the world after {timeout_s:.0} s ({})", fmt_pose(pose()));
                    finish("failed", run_start, &lines, &spec);
                }
                tracing::info!(
                    "BENCH_WORLD_READY elapsed_s={:.1} presses={presses} {}",
                    start.elapsed().as_secs_f64(),
                    fmt_pose(pose())
                );
                if *settle_s > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(*settle_s));
                }
            }
            Step::FreePlayer { exit_vehicle, nudge_s } => {
                tracing::info!("BENCH_PREP step={n} free the player (exit_vehicle={exit_vehicle}, nudge_s={nudge_s})");
                free_player(*exit_vehicle, *nudge_s);
            }
            Step::Wait { seconds } => std::thread::sleep(Duration::from_secs_f64(seconds.max(0.0))),
            Step::Press { buttons, hold_ms, after_ms, repeat } => {
                for _ in 0..(*repeat).max(1) {
                    press(*buttons, Duration::from_millis(*hold_ms));
                    std::thread::sleep(Duration::from_millis(*after_ms));
                }
            }
            Step::Hold { name, pad, seconds } => {
                tracing::info!("BENCH_PREP step={n} hold '{name}' {seconds} s");
                set_pad(*pad);
                std::thread::sleep(Duration::from_secs_f64(seconds.max(0.0)));
                clear_pad();
            }
            Step::Env { hour, minute, weather, freeze } => match env_on_game_thread(*hour, *minute, *weather, *freeze) {
                Ok(msg) => tracing::info!("BENCH_ENV step={n} ok: {msg}"),
                Err(why) => tracing::warn!("BENCH_ENV step={n} failed: {why}"),
            },
            Step::Teleport { name, x, y, z, exit_vehicle } => {
                free_player(*exit_vehicle, 0.0);
                if !noclip::fly(vec![[*x, *y, *z]], 1.0e5) {
                    tracing::warn!("BENCH_ERROR step={n} teleport '{name}': no noclip for this build");
                    continue;
                }
                let ok = wait_route(1, Duration::from_secs(10));
                tracing::info!("BENCH_TELEPORT step={n} name={name} reached={ok} {}", fmt_pose(pose()));
            }
            Step::Glide { name, start, end, heading, heading_offset, z_offset, speed, seconds, settle_s, measure, exit_vehicle } => {
                free_player(*exit_vehicle, 0.0);
                let Some(cur) = pose() else {
                    tracing::warn!("BENCH_ERROR step={n} glide '{name}': no player");
                    continue;
                };
                let from = start.map_or(cur.at, |s| [s.0, s.1, s.2]);
                let from = [from[0], from[1], from[2] + z_offset];
                let to = match *end {
                    Some((ex, ey, ez)) => [ex, ey, if ez.is_nan() { from[2] } else { ez + z_offset }],
                    None => {
                        let h = (heading.unwrap_or_else(|| heading_from_forward(cur.forward[0], cur.forward[1])) + heading_offset)
                            .rem_euclid(360.0);
                        let d = speed * seconds.unwrap_or(15.0) as f32;
                        let (ex, ey) = forward_endpoint(from[0], from[1], h, d);
                        [ex, ey, from[2]]
                    }
                };
                tracing::info!(
                    "BENCH_GLIDE step={n} name={name} from=({:.1}, {:.1}, {:.1}) to=({:.1}, {:.1}, {:.1}) speed={speed} distance_m={:.0}",
                    from[0],
                    from[1],
                    from[2],
                    to[0],
                    to[1],
                    to[2],
                    distance(from, to)
                );
                if !noclip::fly(vec![from, to], *speed) {
                    tracing::warn!("BENCH_ERROR step={n} glide '{name}': no noclip for this build");
                    continue;
                }
                let lift_s = f64::from(distance(cur.at, from) / speed) + 5.0;
                if !wait_route(1, Duration::from_secs_f64(lift_s + 5.0)) {
                    tracing::warn!("BENCH_ERROR step={n} glide '{name}': the player did not reach the start ({})", fmt_pose(pose()));
                    continue;
                }
                std::thread::sleep(Duration::from_secs_f64(*settle_s));
                if *measure {
                    larp_gpu::bench::start();
                }
                let expected = f64::from(distance(from, to) / speed);
                let reached = wait_route(2, Duration::from_secs_f64(expected * 2.0 + 10.0));
                if *measure {
                    let m = larp_gpu::bench::stop();
                    let end_pose = pose();
                    let extra = format!(
                        " kind=glide reached={reached} moved_m={:.0} {}",
                        end_pose.map_or(0.0, |p| distance(from, p.at)),
                        fmt_pose(end_pose)
                    );
                    let line = step_line(name, &m, &extra);
                    tracing::info!("{line}");
                    lines.push(line);
                }
            }
            Step::Measure { name, settle_s, seconds } => {
                if *settle_s > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(*settle_s));
                }
                let before = pose();
                larp_gpu::bench::start();
                std::thread::sleep(Duration::from_secs_f64(seconds.max(0.1)));
                let m = larp_gpu::bench::stop();
                let line = step_line(name, &m, &format!(" kind=idle {}", fmt_pose(before)));
                tracing::info!("{line}");
                lines.push(line);
            }
            Step::Release => noclip::release(),
            Step::Exit => finish("ok", run_start, &lines, &spec),
        }
    }
    clear_pad();
    tracing::info!("BENCH_DONE status=ok measured={} total_s={:.1} (no exit step: the title runs on)", lines.len(), run_start.elapsed().as_secs_f64());
}

/// Readies the benchmark if `LARP_BENCH` asks for one: the clock and
/// weather functions of this build (`environment`, their entries compared
/// in the image at `base`), and the thread that runs it. Call before the
/// title runs, after the noclip's install (`noclip::install`).
pub fn install(environment: Option<&Environment>, base: usize) {
    if !wanted() {
        return;
    }
    let spec = std::env::var("LARP_BENCH").unwrap_or_default().trim().to_owned();
    let cfg = match load_spec(&spec) {
        Ok(cfg) => cfg,
        Err(why) => {
            tracing::error!("BENCH_ERROR LARP_BENCH=\"{spec}\" not read: {why}; no benchmark");
            return;
        }
    };
    match environment {
        None => tracing::warn!("bench: no clock and weather functions for this build: env steps fail"),
        Some(t) => {
            let same = |f: &larp_game::hooks::Function| {
                // SAFETY: the table is for this exact image (its hash),
                // mapped at `base`; the functions' first bytes lie in its code.
                unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) == f.entry }
            };
            if same(&t.set_clock) && same(&t.set_weather) {
                let _ = ENV.set(Env { base, table: *t });
            } else {
                tracing::warn!("bench: the clock or weather function's code is not the table's: env steps fail");
            }
        }
    }
    ACTIVE.store(true, Relaxed);
    let _ = std::thread::Builder::new().name("larp: bench".into()).spawn(move || run(spec, cfg));
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_with_overrides() {
        let smoke = load_spec("builtin:smoke measure_s=30 hour=18 weather=3").unwrap();
        assert_eq!(smoke.steps.len(), 4);
        assert!(matches!(smoke.steps[1], Step::Env { hour: Some(18), weather: Some(3), freeze: true, .. }));
        assert!(matches!(&smoke.steps[2], Step::Measure { seconds, .. } if *seconds == 30.0));
        assert!(matches!(smoke.steps[3], Step::Exit));
        let cruise = load_spec("builtin:cruise").unwrap();
        assert_eq!(cruise.steps.iter().filter(|s| matches!(s, Step::Glide { .. })).count(), 2);
        assert!(matches!(&cruise.steps[3], Step::Measure { seconds, .. } if *seconds == 10.0));
        let quiet = load_spec("builtin:smoke lock_env=false auto_exit=false").unwrap();
        assert_eq!(quiet.steps.len(), 2);
        assert!(load_spec("builtin:smoke nonsense").is_err());
    }

    #[test]
    fn toml_steps_and_spots() {
        let cfg = parse_config(
            r#"
            measure_s = 9 # global
            [[step]]
            type = "wait_world"
            settle_s = 2
            [[step]]
            type = "press"
            buttons = ["A", "dpad_down"]
            [[step]]
            type = "glide"
            to_x = 10
            to_y = 20
            "#,
        )
        .unwrap();
        assert!(matches!(cfg.steps[0], Step::WaitWorld { settle_s, .. } if settle_s == 2.0));
        assert!(matches!(cfg.steps[1], Step::Press { buttons, .. } if buttons == BTN_A | BTN_DOWN));
        assert!(matches!(&cfg.steps[2], Step::Glide { end: Some((x, y, z)), .. } if *x == 10.0 && *y == 20.0 && z.is_nan()));
        assert!(matches!(cfg.steps[3], Step::Exit));
        let spots = parse_config("[[spot]]\nname = \"a\"\nx = 1\ny = 2\nz = 3\n").unwrap();
        assert!(matches!(spots.steps[0], Step::WaitWorld { .. }));
        assert!(spots.steps.iter().any(|s| matches!(s, Step::Teleport { name, .. } if name == "a")));
        assert!(spots.steps.iter().any(|s| matches!(s, Step::Glide { name, .. } if name == "a_cruise")));
    }

    #[test]
    fn heading_round_trip() {
        let (x, y) = forward_endpoint(0.0, 0.0, 90.0, 10.0);
        assert!((x + 10.0).abs() < 1e-3 && y.abs() < 1e-3);
        assert!((heading_from_forward(-1.0, 0.0) - 90.0).abs() < 1e-3);
    }
}
