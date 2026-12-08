// SPDX-License-Identifier: GPL-3.0-or-later
//! The pictures frame generation shows, saved to look at them
//! (`LARP_FG_DUMP=<folder>`): every eight seconds a run of eight pictures
//! in the order they are shown, real and generated, each as
//! `<time>-<n>-<real|gen|genlate>.png` at half size and `...-crop.png`, the middle
//! of the lower part at full size (where the player or his car is). The
//! time is the wall clock's (UTC, as the log's), so a run is found by the
//! benchmark's step lines. Off without the switch: one load.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
};

/// Pictures a run, seconds between runs' starts and the most runs:
/// `LARP_FG_DUMP_RUN` (8), `LARP_FG_DUMP_EVERY` (8), `LARP_FG_DUMP_RUNS` (12).
fn knobs() -> (u32, Duration, u32) {
    static KNOBS: OnceLock<(u32, Duration, u32)> = OnceLock::new();
    *KNOBS.get_or_init(|| {
        let of = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v > 0.0).unwrap_or(default);
        (of("LARP_FG_DUMP_RUN", 8.0) as u32, Duration::from_secs_f64(of("LARP_FG_DUMP_EVERY", 8.0)), of("LARP_FG_DUMP_RUNS", 12.0) as u32)
    })
}

fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            let folder = std::env::var_os("LARP_FG_DUMP").map(PathBuf::from)?;
            let _ = std::fs::create_dir_all(&folder);
            tracing::info!(folder = %folder.display(), "frame generation: pictures shown are saved in runs (LARP_FG_DUMP)");
            Some(folder)
        })
        .as_ref()
}

pub(crate) fn on() -> bool {
    folder().is_some()
}

struct Read {
    at: Instant,
    name: String,
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

// SAFETY: a readback buffer, mapped by whichever thread saves it.
unsafe impl Send for Read {}

struct State {
    n: u64,
    left: u32,
    runs: u32,
    next: Instant,
    read: Vec<Read>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A picture is shown: `texture`, in a copy's source state in `list`, an
/// open list that runs before anything writes the texture again.
pub(crate) fn shown(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, what: &str) {
    record(device, list, texture, what, true);
}

/// An input of the generation (`what`), saved while a run of pictures is: as [`shown`],
/// and not counted as a picture.
pub(crate) fn input(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, what: &str) {
    record(device, list, texture, what, false);
}

fn record(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, what: &str, picture: bool) {
    let Some(folder) = folder() else { return };
    let now = Instant::now();
    let mut held = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (run, every, most_runs) = knobs();
    let s = held.get_or_insert_with(|| State { n: 0, left: 0, runs: 0, next: now + every, read: Vec::new() });
    if picture {
        s.n += 1;
        if s.left == 0 && now >= s.next && s.runs < most_runs {
            s.left = run;
            s.runs += 1;
            s.next = now + every;
        }
    }
    if s.left != 0 {
        if picture {
            s.left -= 1;
        }
        if let Some((buffer, footprint)) = crate::capture::read_back(device, list, texture) {
            let wall = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
            let (secs, ms) = (wall.as_secs() % 86400, wall.subsec_millis());
            let name = format!(
                "{:02}{:02}{:02}-{:03}-{:06}-{}",
                secs / 3600,
                secs / 60 % 60,
                secs % 60,
                ms,
                s.n,
                what
            );
            s.read.push(Read { at: now, name, buffer, footprint });
        }
    }
    // Those whose list has long run.
    let due: Vec<Read> = {
        let (due, later): (Vec<Read>, Vec<Read>) =
            std::mem::take(&mut s.read).into_iter().partition(|r| now.duration_since(r.at) >= Duration::from_secs(2));
        s.read = later;
        due
    };
    drop(held);
    for r in due {
        save(folder, &r);
    }
}

fn save(folder: &std::path::Path, r: &Read) {
    let f = r.footprint.Footprint;
    let bgra = match f.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
        other => {
            tracing::warn!(format = other.0, "frame generation dump: picture not saved; not 8-bit colour");
            return;
        }
    };
    let (width, height, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy ran two seconds ago at the least; the mapping spans the footprint's rows.
    let rows = unsafe {
        if r.buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        std::slice::from_raw_parts(data.cast::<u8>(), pitch * height).to_vec()
    };
    // SAFETY: mapped above.
    unsafe { r.buffer.Unmap(0, None) };
    let take = move |x0: usize, y0: usize, w: usize, h: usize, step: usize| {
        let mut raw = Vec::with_capacity((w * 3 + 1) * h);
        for y in 0..h {
            raw.push(0);
            let row = &rows[(y0 + y * step).min(height - 1) * pitch..];
            for x in 0..w {
                let p = &row[(x0 + x * step).min(width - 1) * 4..][..3];
                if bgra { raw.extend([p[2], p[1], p[0]]) } else { raw.extend_from_slice(p) }
            }
        }
        raw
    };
    let whole = folder.join(format!("{}.png", r.name));
    let crop = folder.join(format!("{}-crop.png", r.name));
    let _ = std::thread::Builder::new().name("fg dump".into()).spawn(move || {
        let (w, h) = (width / 2, height / 2);
        crate::capture::write_png(&whole, w as u32, h as u32, &take(0, 0, w, h, 2));
        let (cw, ch) = (width / 2, height * 2 / 3);
        crate::capture::write_png(&crop, cw as u32, ch as u32, &take(width / 4, height - ch, cw, ch, 1));
    });
}
