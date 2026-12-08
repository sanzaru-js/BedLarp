# BedLarp

**BedLarp** is a performance build of [larp-amd](https://github.com/iceboerg00/larp-amd) 4.6, tuned for **AMD Radeon RX 9000 / RDNA4** (developed on an RX 9070 XT). It also takes fixes and ideas from [larpcity/larp](https://github.com/larpcity/larp), [ReVIctory](https://github.com/ReTerryDavis/ReVIctory) and [victory-bogdy](https://github.com/ByBogdy/victory-bogdy). Everything is GPL-3.0-or-later, like larp.

**This repository contains no game files, code or assets.** You supply your own. Not affiliated with or endorsed by any game developer or publisher.

*Français plus bas.*

## What BedLarp adds on top of larp-amd 4.6

Most additions are behind a switch, so that the default stays upstream behaviour.

| Area | What | Switch |
|---|---|---|
| Shader translator | Raw-buffer address checks dropped when provable (AMD) | `LARP_ADDR_FOLD=1` |
| Shader translator | Guarded-select narrowing (idea from ReVIctory) | `LARP_SHADER_OPT` bit 128 |
| Shader translator | RDNA float forms: max/min, legacy, med3, fract | `LARP_RDNA_FLOAT=15` |
| Shader translator | Native half-float forms (bits 1/2/4 are bit-exact; 8 = host FMA) | `LARP_F16_HOST` (off; experimental) |
| Shader translator | Hoisting pure work to always-run blocks (never into loops) | `LARP_SHADER_OPT` bit 256 (off) |
| Frame generation | FSR FG generation on its own compute queue, also with held presents | `LARP_FG_ASYNC=1` |
| Frame generation | Held presents locked to the display grid | `LARP_FG_SYNC_INTERVAL` = refresh / 60 for a locked 30 fps |
| GPU | Async compute, fewer empty lists, heap feed coalescing, copy fence early | `LARP_ASYNC_COMPUTE`, `LARP_FEWER_LISTS` |
| CPU | Fixed-function state dedupe, mimalloc, BCPack AVX2, compile boost (from victory-bogdy) | `LARP_FF_DEDUPE`, `LARP_MIMALLOC`, `LARP_BCPACK_SCALAR=1` (off) |
| Fixes | Readback seqlock race, ordered sparse unmaps, streaming refusals logged (larpcity #1774, #2378, #631) | — |
| Tools | GPU time per queue and per pass, card trace, built-in bench (`LARP_BENCH=builtin:cruise`) | `LARP_CARD_TIMES`, `LARP_CARD_PASSES`, `LARP_CARD_TRACE` |

Measured on an RX 9070 XT at 4K with FSR balanced: the shader switches give DXIL −9.7 % and about +6 % fps. `LARP_F16_HOST` and HOIST are off by default: HOIST had a loop bug (fixed) and the f16 gain was not reproduced on every run.

Build: `cargo build --release -p larp`, then use `larp.exe` in place of the one in a larp-amd package.

## Credits

larp (VIctory, Marvisak and contributors), larp-amd (iceboerg00 and contributors), larpcity/larp, ReVIctory, victory-bogdy. Each ported change names its source in its commit.

---

## Français

**BedLarp** est un build de larp-amd 4.6 optimisé pour les cartes **AMD RX 9000 (RDNA4)**. Il ajoute :
- un meilleur traducteur de shaders ;
- la génération d'images FSR sur sa propre file ;
- un verrou 30 fps calé sur l'écran ;
- des correctifs repris de larpcity, ReVIctory et victory-bogdy.

La plupart des ajouts sont derrière un interrupteur, éteint par défaut. Licence GPL-3.0-or-later. Aucun fichier du jeu ici.


---

*The original larp-amd README follows.*

# larp-amd

larp is a compatibility layer that runs Xbox Series titles natively on Windows, from files you supply. **larp-amd** is a fork of it that runs well on **AMD Radeon** cards (RX 6000, RX 7000, RX 9000), and it works on NVIDIA and Intel too.

**This repository contains no game files, code or assets.** You supply your own. larp-amd is not affiliated with or endorsed by any game developer or publisher.

**[⬇ Download the latest release](https://github.com/iceboerg00/larp-amd/releases/latest)** — one zip, ready to run.

---

## Quick start

1. **Unpack** the zip into a new, empty folder. Updating? Use a new folder too and copy your old `data\` folder into it (your saves and settings).
2. **Open `launcher.cmd`.**
3. On the **Start** tab: **Browse...** to the folder with your files, then press **"Use the recommended settings for this PC"**.
4. Press **Start game**.

The first start builds the shaders for your card once. That takes 10–30 minutes, and the panel at the top counts it; nothing is frozen. Later starts take seconds.

While running: **F10** opens the graphics settings (the same as the launcher's Graphics tab), **F9** shows the frame rate and memory use.

| Your card | Console the launcher picks |
|---|---|
| 12 GB or more | Xbox Series X: the full picture |
| 8–10 GB | Xbox Series S: lower detail, textures one level down |

Laptops and PCs with a CPU's built-in graphics: in **Windows Settings → System → Display → Graphics**, set `bin\larp.exe` to **High performance**.

---

## The launcher

| Tab | What is there |
|---|---|
| **Start** | Folder with your files, recommended settings for your PC, console, language |
| **Graphics** | Resolution (ultrawide included), display, frame-rate cap, upscaler, frame generation, low latency, detail |
| **Controls** | Mouse and keyboard, button prompts (key caps, PlayStation, Xbox), your keys |
| **Problems** | One fix per symptom, expert settings apart, one button back to the defaults |

Every setting says what it does under it. Options that do nothing on your card are hidden.

**Frame generation:** Intel XeSS 2x by default, on every card. FSR 2x is one pick away and is then paced by AMD's own swap chain.

---

## Something goes wrong?

| Symptom | What to do |
|---|---|
| Crash while the shaders are built (RX 9000, `amdxc64.dll`) | Fixed in 4.6. Using an older build? Set **Problems → Shader wave width → 32**. |
| Crash right after the shaders, or later: `exit -2005270523` (the graphics card lost) | Keep **Problems → GPU crash data** on: larp learns from the crash and the next start avoids it. Still happening? Send the logs. |
| Short stutters while driving | **Problems → Pipeline wait → 8 ms** |
| Map or pause menu stays blue (8 GB cards) | Fixed in 4.6; else set `stream_budget = default` in `options.ini` |
| FSR frame generation stutters, flickers or shows black frames | **Problems → Frame generation pacing → larp**, and turn off AMD Adrenalin's global Anti-Lag for larp |
| "memory allocation of ... bytes failed" | Set Windows' page file to "System managed" (larp needs about 11 GB) |
| RX 5000, Vega or GTX 10 cards | Not supported: mesh shaders are needed (RX 6000 / RTX 2000 or newer) |

**Reporting a bug:** in the launcher press **"Zip logs for a report"** (your Windows user name is taken out) and attach the zip to an [issue](https://github.com/iceboerg00/larp-amd/issues), with your card, driver version, CPU, RAM and the console you play as.

> ⚠️ **Never run commands or scripts posted in issue comments**, especially lines with `iex`, `irm` or `powershell`. Bot accounts post malware here disguised as fixes. Real fixes come in a release.

---

## Building from source

Windows 10/11 x64, Rust (`rust-toolchain.toml` picks the version), Visual Studio 2022 C++ build tools and the Windows SDK (`dxc.exe`).

```powershell
cargo build --release -p larp
```

Copy `target\release\larp.exe` into the `bin\` folder of a release package. Every `LARP_*` switch is listed in [docs/environment-variables.md](docs/environment-variables.md).

---

## Credits and license

- **[larp](https://github.com/larpcity/larp)** and the **[gamingwithhomie/larp](https://github.com/gamingwithhomie/larp)** fork this one builds on, with their contributors.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors, the base of larp.
- **[Darner](https://github.com/tyr0nsur/Darner)** (DualSense, button prompts, mouse camera) and **MrEikka/jaxe** (RX 6000 fixes).
- Everyone whose pull requests are in larp-amd: see the [contributors](https://github.com/iceboerg00/larp-amd/graphs/contributors) and each release's notes.

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).
