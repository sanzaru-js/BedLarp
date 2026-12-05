# Changelog

Changes of this fork (`iceboerg00/larp-amd`) on top of [gamingwithhomie/larp](https://github.com/gamingwithhomie/larp).
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2026.12.05-amd-4.1] – 2026-12-05

### Fixed
- **RX 6000: characters drawn as their hair alone** with amd-4: the live-quad test in pixel programs
  is on again everywhere (`LARP_QUAD_LIVE=0` keeps the amd-4 behaviour, as a test switch).
- **Games that stopped right at the start** (exit -2147483645) with amd-4 on some PCs: the hooks
  amd-4 placed in the game's code for everyone (the world map's mouse, the mouse camera) are placed
  again only with mouse and keyboard on at the start (`darner_mouse = on`), as before amd-4. Cause
  not confirmed.

### Changed
- F10 "Mouse and keyboard (Darner)" switched on in the game turns the camera with the right stick;
  the 1:1 mouse camera needs `darner_mouse = on` at the start.

## [2026.12.05-amd-4] – 2026-12-05

Based on gamingwithhomie/larp **v1.1.0**.

### Fixed
- **AMD Radeon RX 6000 (RDNA 2) crash** ("device removed", exit -2005270523) a few seconds after
  entering the world. AMD's Windows driver for RDNA 2 makes a wrong address from a descriptor heap
  handle whose index is loaded per lane inside a pixel program's divergent code; such indices are
  now read as one value for the wave first (`heap_first_lane`, `LARP_HEAP_FIRST_LANE`). Found and
  measured on an RX 6750 XT by a tester. On by default on **every AMD card**: some RX 7000/9000 crashes
  while playing (a few mesh programs, the gun shop) look the same. Off elsewhere.
- **RX 6000 (RDNA 2), the second fault** some seconds into the world (seen on an RX 6800 XT with the
  first fix): pixel programs no longer make their live-quad test on RX 6000 (`LARP_QUAD_LIVE`, off by
  default there, unchanged elsewhere). Not yet confirmed on RDNA 2.
- **Crash logs after a lost device**: a texture stop no longer ends the process before the
  device-removed data (`gpu_debug = on`) is written to `logs\play.log`. Found by a tester.

### Added
- **Launcher** (`launcher.cmd`): a window to choose the console (Series X or S), frame rate, the AMD
  crash fix, mouse and keyboard, shader wave width, FSR frame generation version, sound options and
  GPU crash data, then start the game. Everything is kept in `options.ini`.
- **F10 menu: "Mouse and keyboard (Darner)"** on and off while the game runs. `darner_mouse = off` in
  `options.ini` now means "switch in the menu"; `on` keeps it always on.
- **`audio_gain` and `audio_reverb`** in `options.ini` (and the launcher), against crackling sound: the
  reverb and the speakers in the world (TVs, phone calls) quieter, or off. Ideas from the Gimzzy build.

### Changed
- Upstream **v1.1.0** merged: boat mission fix (the view finish job that spun after the binoculars
  scene), the interface kept out of frame generation (no HUD ghosting), MVFG frame generation,
  first-person view (F7), mouse on the world map, key prompts for mouse and keyboard, and more.
  Upstream's direct mouse camera stays off here; the Darner mouse and keyboard takes the mouse.
- `mesh_counts` (test build 2) is no longer in `options.ini`: it did not fix the crash.

## [2026.12.05-amd-3] – 2026-12-05

Same `larp.exe` as 2026.12.05-amd-2; the package changes.

### Added
- **`gpu_debug = on`** in `options.ini` (`LARP_D3D12_DRED=1`): for each list of commands the runtime
  keeps how far the card came and the shader programs it ran, so a crash ("device removed",
  "device hung") names them in `logs\play.log` instead of "no breadcrumbs". Costs some speed;
  turn it on only to send a log of a crash. Off by default.

## [2026.12.05-amd-2] – 2026-12-05

Based on gamingwithhomie/larp up to **v1.0.10**.

### Added
- **Darner mouse and keyboard** as an option (`darner_mouse = on` in `options.ini`, or `LARP_MNK=1`):
  the mouse turns the camera 1:1 instead of emulating the right stick; mouse buttons follow the seat
  (on foot, driving, flying). Click into the window to capture the mouse, **F6** lets it go and takes it
  back, **[** and **]** change the sensitivity. Off by default; when on, the built-in mouse and keyboard
  is not used. Port by IndianStalker of Darner's code (GPL-3.0).
- **`bindings.ini`** beside `series-x.cmd` is read for the Darner keys without a switch
  (`LARP_MNK_BINDINGS` still wins). The package ships one with Darner's defaults.
- **Borderless fullscreen** in the F10 menu (on/off, takes effect at once, `LARP_BORDERLESS`).
  Alt+Enter still switches.
- **FSR frame generation version** can be pinned: `fsr_fg_version = 3.1 | 4.0` in `options.ini`
  (`LARP_FSR_FG_VERSION`). A pin the runtime refuses falls back to its own pick.
- **`LARP_FSR_VERSION=3`** pins the FSR upscaler to 3.1.6 (from gamingwithhomie's `amd-test`).
- `options.ini`: `wave_lanes`, `darner_mouse`, `fsr_fg_version`.
- The pipeline progress panel says that you can continue once the pipelines are compiled.

### Changed
- **English is the default language.** The OS language only when asked for (`LARP_LANGUAGE=auto`);
  any language can still be picked in F10.
- Merged gamingwithhomie/larp v1.0.7 to v1.0.10: water surface mosaic fix, letterbox/pillarbox on
  16:10, 21:9 and 32:9 monitors, faster pipeline prewarm, indexed DirectStorage checks, phone call
  audio, custom resolution fix, 7 UI languages, smoother built-in mouse look, stable shader cache keys
  across line endings.

### Fixed (AMD Radeon)
- **Faces and water:** compute programs that a card with 64-lane waves refused to translate (they were
  dropped, 14 dispatches per frame) are now tried without their early-outs and skips, and, if still
  refused, translated with the forms for 32-lane waves that are tested on NVIDIA. Every program that
  translated before stays as it was.
- Four replacement shaders made for 32-lane waves declare `WaveSize(32)`, so an AMD card runs them as
  NVIDIA does.
- **BVH builder atomic UAV fences** on AMD (`LARP_BVH_FENCES=0|1` overrides; from gamingwithhomie's
  `amd-test`, a port of VIctory-Belobug-AMD / Darner).

### Notes
- Use the **complete ZIP**: `bin\larp.exe` belongs to the `bin\shader-replace` of the same package.
- The first start translates every shader once (20 to 30 minutes).
- Known: with frame generation on as a Series X, the HUD wobbles (it goes through the interpolation);
  as a Series S it does not.
- Tested on an AMD Radeon RX 7800 XT (RDNA 3) with ray tracing on.

## [2026.12.05-amd-fix] – 2026-12-05

Based on gamingwithhomie/larp `1c2a608` with its changes up to `d5656ef3`.

### Fixed (AMD Radeon)
- **Black picture:** the descriptor heap is 1,000,000 views on every card, as on NVIDIA. On AMD it was
  2,097,152, while the replacement shaders have the slots of a 1,000,000-view heap built in (the null
  slots 606,782 and 999,999 and the heap view at 606,783): lighting and ray-traced shadows read other
  views and the picture came out black. `LARP_VIEW_HEAP=uncapped` keeps the larger heap.

### Added
- `LARP_HOST_MAX_WAVE` (32 or 64): the wave width the shader translator assumes; the card's widest by
  default.

### Notes
- The first start translates every shader once.
- Tested on an AMD Radeon RX 7800 XT (RDNA 3) with ray tracing on.
