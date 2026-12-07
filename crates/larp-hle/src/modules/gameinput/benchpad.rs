// SPDX-License-Identifier: GPL-3.0-or-later
//! The benchmark's pad (`crate::bench`, `LARP_BENCH`) on host slot 0, as
//! ReVIctory's bench injects its pad into the title's input (GPL-3.0-or-later).
//! With `LARP_BENCH` set, slot 0 is connected from the start (as with an
//! input script, `script`): the host pad there with the benchmark's buttons
//! added and its sticks and triggers taking their values while it holds them,
//! or the benchmark's pad alone with none there.

use super::{KeyState, PadState, Rumbler, Source};

struct Benched {
    host: Box<dyn Source>,
}

impl Source for Benched {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let host = self.host.pad(slot);
        if slot != 0 {
            return host;
        }
        let pad = host.unwrap_or_default();
        let Some(b) = crate::bench::pad() else {
            return Some(pad);
        };
        let or = |pad: f32, bench: f32| if bench != 0.0 { bench } else { pad };
        Some(PadState {
            buttons: pad.buttons | b.buttons,
            left_trigger: or(pad.left_trigger, b.left_trigger),
            right_trigger: or(pad.right_trigger, b.right_trigger),
            left_x: or(pad.left_x, b.left_x),
            left_y: or(pad.left_y, b.left_y),
            right_x: or(pad.right_x, b.right_x),
            right_y: or(pad.right_y, b.right_y),
        })
    }
    fn keys(&mut self) -> Vec<KeyState> {
        self.host.keys()
    }
    fn rumbler(&self) -> Rumbler {
        self.host.rumbler()
    }
}

/// The host's input with the benchmark's pad on slot 0 when `LARP_BENCH`
/// is set; the host's alone otherwise.
pub(super) fn wrap(host: Box<dyn Source>) -> Box<dyn Source> {
    if !crate::bench::wanted() {
        return host;
    }
    tracing::info!("bench: its pad is on pad slot 0, which is connected from now on");
    Box::new(Benched { host })
}
