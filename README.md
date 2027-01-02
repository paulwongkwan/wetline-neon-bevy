<div align="center">

# WETLINE — SS4 Kestrel Forest

**1:1 Rust + Bevy `0.20.1` migration of both the interactive rally game *and* the 45-second 4K breakdown film**

[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-dea584?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Bevy 0.20.1](https://img.shields.io/badge/Bevy-0.20.1-232326?logo=bevy&logoColor=white)](https://bevyengine.org/)
[![Vulkan / WGSL](https://img.shields.io/badge/Renderer-Vulkan%20%2F%20Pure%20WGSL-ac162c?logo=vulkan&logoColor=white)](assets/shaders/)
[![Tests 22/22](https://img.shields.io/badge/Tests-22%2F22%20Passing-2ea44f)](src/)
[![Visual Parity 96.09%](https://img.shields.io/badge/Game%20Parity-96.09%25%20Mean-ffc547?labelColor=0c1215)](tools/error_budget.json)
[![4K 30fps Film](https://img.shields.io/badge/Film-4K%2030fps%2045s-0ea5e9)](https://youtu.be/1WuZ1G5E6G0)

![WETLINE Title Screen — Rust + Bevy 0.20.1 (Vulkan)](docs/images/title.jpg)

</div>

A complete, standalone Rust / Bevy `0.20.1` port of [`RemakeBench/wetline-gpt-6.3-astra`](https://github.com/RemakeBench/wetline-gpt-6.3-astra) — faithfully reproducing the wet-forest **SS4 Kestrel Forest** rally game (Three.js WebGPU → Bevy Vulkan / WGSL) **and** the **45-second 4K (`3840×2160`) rendering-breakdown film** (C++20 / CUDA / OptiX → Bevy real-time GPU compositor + offscreen 4K MP4 export).

---

## 4K Breakdown Film (`45.000 s` · `1,350` Frames · `30 fps`)

[![Watch the 4K Bevy Film on YouTube](docs/images/youtube_thumb.jpg)](https://youtu.be/1WuZ1G5E6G0)

- **Watch on YouTube:** [https://youtu.be/1WuZ1G5E6G0](https://youtu.be/1WuZ1G5E6G0)
- **Play / Download 1080p MP4 in repo (`22.8 MiB`):** [`docs/media/wetline_1080p.mp4`](docs/media/wetline_1080p.mp4) — H.264 `1920×1080`, `30 fps`, `yuv420p`, `48 kHz` stereo AAC (`128 kbps`), `45.000 s` exact (also attached to [Release `v1.0.0`](https://github.com/paulwongkwan/wetline-neon-bevy/releases/tag/v1.0.0)).
- **True 4K (`3840×2160`) export:** Run `--film --frames 1-1350 --resolution 3840x2160 --shutter-samples 4 --crf 14 --export-wav wetline_4k.wav --export-mp4 wetline_4k.mp4 --exit-after` to reproduce the `606.1 MiB` (`112.98 Mbps`) BT.709 H.264 High master featuring the 4-stage HDR GPU film pipeline, dual-plate Beats 2–6b, and 4-subframe shutter motion blur (or watch online on YouTube above).

| Beat | Frames | Time | Shot / Breakdown Pass |
| :---: | :---: | :---: | :--- |
| **1** | `1–390` | `00:00–00:13` | Onboard run past `KM 7`, gate, junction & hairpin exit with dense windscreen rain & wiper |
| **2** | `391–480` | `00:13–00:16` | Pull-back inside studio wireframe chassis + projective 3D card with 5-band breakdown sweep |
| **3** | `481–690` | `00:16–00:23` | Moving frustum card projection with gold sight-lines & corner brackets |
| **4** | `691–870` | `00:23–00:29` | Macro binnacle (`WATER 91°C \| OIL 104°C`) & gloved hands + diagonal clay-to-beauty wipe |
| **5** | `871–1050` | `00:29–00:35` | Exposed studio chassis orbit on moving bump platen (amber front / teal rear coil springs) |
| **6** | `1051–1230` | `00:35–00:41` | Wireframe rebuild handover, clay Kestrel Forest, cyan droplet mask & road water-film pass |
| **7** | `1231–1350` | `00:41–00:45` | Airborne crest jump, `FLYING FINISH` gantry, and Keel-stroke `WETLINE` / `rendered in Rust` title |

| Beat 1 — Onboard KM 7 (`t=2.8s`) | Beat 2 — 3D Breakdown Card (`t=14.7s`) |
| :---: | :---: |
| ![Film Beat 1 — Onboard KM 7, motion-blurred wiper & rain](docs/images/film_beat1_km7.jpg) | ![Film Beat 2 — Spotless studio wireframe & HDR 5-band card](docs/images/film_beat2_card.jpg) |
| **Beat 5 — Selective Clay Chassis (`t=32.0s`)** | **Beat 6b — Cyan Droplets Pass (`t=38.0s`)** |
| ![Film Beat 5 — Exposed studio chassis with amber/teal coils & orange harness](docs/images/film_beat5_chassis.jpg) | ![Film Beat 6b — Real GPU cyan droplet inspection fade](docs/images/film_beat6_droplets.jpg) |

<div align="center">

**Beat 7 — Keel-Stroke Title Card (`t=44.0s`, `"rendered in Rust"`)**

![Film Beat 7 — WETLINE rendered in Rust title card](docs/images/film_beat7_title.jpg)

</div>

---

## 1:1 Visual Parity vs Three.js WebGPU Reference

Measured quantitatively with [`tools/compare_screenshots.py`](tools/compare_screenshots.py) and [`tools/error_budget.py`](tools/error_budget.py) across all 16 deterministic `1280×720` game shots and all 23 film proof stills (`0` real errors across all 20 logs, `22/22` tests passing):

- **Game Suite Mean (16 shots):** **`96.09%`** pixel similarity (`pass_normals` **`97.97%`**, `pause` **`97.95%`**, `pass_clay` **`97.92%`**, `racing_chase` **`97.82%`**, `pass_wireframe` **`93.08%`**)
- **Film Suite Mean (all 23 proof stills vs 4K OptiX):** **`87.31%`** pixel similarity (`f1321` title card **`97.31%`**, `f0481` **`90.01%`**, `f0901` **`89.49%`**, `f0961` **`89.28%`**, `f1021` **`89.28%`**)
- **Core 6 Film Screens:** `f1321` **`97.31%`** · `f0442` **`89.93%`** · `f1089` **`88.96%`** · `f0085` **`86.61%`** · `f1260` **`86.59%`**

### Side-by-Side: Three.js WebGPU Reference vs Rust + Bevy `0.20.1` (Vulkan)

![Side-by-side Onboard Replay Comparison — 96.02% Pixel Sim](docs/images/compare_onboard.jpg)

![Side-by-side Chase Camera Comparison — 97.82% Pixel Sim](docs/images/compare_chase.jpg)

| Shot | Pixel Sim | Shot | Pixel Sim |
| :--- | :---: | :--- | :---: |
| `pass_normals` | **97.97%** | `pass_road` | **96.02%** |
| `pause` | **97.95%** | `pass_droplets` | **95.54%** |
| `pass_clay` | **97.92%** | `controls` | **95.51%** |
| `racing_chase` | **97.82%** | `pass_orbit` | **95.35%** |
| `results` | **96.77%** | `title` | **95.35%** |
| `racing_bonnet` | **96.45%** | `countdown` | **94.94%** |
| `settings` | **96.41%** | `racing_onboard` | **94.27%** |
| `pass_regular` | **96.02%** | `pass_wireframe` | **93.08%** |

---

## Interactive Game & Breakdown Passes Gallery

| Onboard Cockpit (`racing_onboard`) | Chase Camera (`racing_chase`) |
| :---: | :---: |
| ![Onboard cockpit with live droplets, wiper & CPU-skinned arms](docs/images/racing_onboard.jpg) | ![Chase camera with tinted rear spruce reflections & wet ruts](docs/images/racing_chase.jpg) |
| **Stage Complete & Timing Card (`results`)** | **Replay — Final (`pass_regular`)** |
| ![Stage complete results with Alder Valley MC timing card](docs/images/results.jpg) | ![Breakdown replay final pass](docs/images/pass_regular.jpg) |
| **Replay — Clay (`pass_clay`)** | **Replay — Normals (`pass_normals`)** |
| ![Breakdown replay clay pass](docs/images/pass_clay.jpg) | ![Breakdown replay world normals pass](docs/images/pass_normals.jpg) |
| **Replay — Droplets Mask (`pass_droplets`)** | **Replay — Studio Chassis Orbit (`pass_orbit`)** |
| ![Breakdown replay GPU droplet mask pass](docs/images/pass_droplets.jpg) | ![Breakdown replay exposed studio chassis orbit](docs/images/pass_orbit.jpg) |

---

## Technical Architecture

### 17 Rust Modules (`src/`)

| Module | Responsibility |
| :--- | :--- |
| `main.rs`, `types.rs` | CLI flags (`--film`, `--frames`, `--resolution`, `--export-mp4`, `--export-wav`, `--snapshot`), auto `assets/` root resolution, shared ECS states/resources |
| `stage.rs` | Exact 1:1 SS4 Kestrel Forest heightfield (`3.78 km` + `90 m` stop control), 17 water pools, 32 pace notes, 2,183 deterministic props |
| `baked_light.rs` | `ss4.bin` (`SS4B` v1) parser — `2× 103×8021` sky/ground irradiance grids, `1024×512` RGBE HDR env probe, 9-part per-vertex car AO |
| `physics.rs` | Fixed `240 Hz` rally simulation (Ackermann steering, implicit tyre slip w/ combined `tanh` saturation, puddle yaw drag, capsule gate collider, penalties, wiper cycle, `30 Hz` replay ring) |
| `car.rs` | Car 27 bodywork, cabin, digital cluster + 12 shift LEDs, live parallel-transport 2-bone IK `DriverSkin` + `GloveCuffSkin`, contoured rear lenses & hatch glass, exposed studio chassis & load bed |
| `forest.rs`, `control_props.rs` | Instanced conifer/birch/fern/grass LOD batches, folded canopy sheets, sky dome, control arches, gantry repeater lights, `KM 7`, arrows, forestry gate, animated tape, 303 breakable posts |
| `pavement.rs` | Road/verge ribbon meshes, wet asphalt PBR material, 6-level GPU mipmapped planar `PavementMirror` reflection pre-pass, tyre spray |
| `windscreen.rs` | Live GPU droplet/mud/wiper compute solver (`128×360` `Rgba32Float` ping-pong), Snell-refraction lens stamps, rain streaks, wiper arm, windscreen crack |
| `post_and_passes.rs` | `WetOptics` HDR bloom/grade/vignette/AgX, `forestMist` height fog, `ss4.bin` IBL cubemap, camera rig, `StudioWireframeOverlay`, all 7 replay pass overrides |
| `film.rs` | 1,350-frame 7-beat film timeline, projective `Warp` card, Keel stroke alphabet, live GPU compositor (`Core3d`), deterministic 48 kHz soundtrack, offscreen 4K `RenderTarget::Image` + `ffmpeg` pipe |
| `audio.rs` | Real-time `cpal` 4-cylinder combustion/waveguide/modal engine synthesizer + 18 WAV loops & one-shots, plus offline 45 s stereo WAV renderer |
| `hud.rs`, `input.rs`, `settings.rs` | All 10 UI screens (`Rgba16Float` scrims, system fonts, WinGet `ffmpeg` `launch.mp4` intro player), keyboard/gamepad bindings, JSON prefs & best-time persistence |
| `capture.rs` | Deterministic `--snapshot` loader & `Screenshot::primary_window()` capture harness gated on `RenderReadiness` |

### 9 Pure-WGSL Shaders (`assets/shaders/`)

`pavement.wgsl` · `mirror_mip.wgsl` · `droplet_compute.wgsl` · `droplet_lens.wgsl` · `wet_optics.wgsl` · `inspection.wgsl` · `foliage_mist.wgsl` · `studio_wire.wgsl` · `film_compositor.wgsl`

*(Zero `naga_oil` / `#import` magic — pure WGSL written directly for Bevy `0.20.1` / `wgpu 30`.)*

---

## Quick Start

Requires Rust `1.97.1+` (edition `2024`) and a Vulkan/DX12-capable GPU. `ffmpeg` is optional (used for the `launch.mp4` intro cutaway and `--export-mp4`).

```sh
# Build standalone executable (default = static linking, 0 errors / 0 warnings)
cargo build --bin wetline

# Launch the interactive game
cargo run --bin wetline

# Launch directly in interactive 45-second Film playback mode
cargo run --bin wetline -- --film

# Export the 45s 4K (3840x2160, 30 fps) film MP4 + 48 kHz stereo WAV
cargo run --bin wetline -- --film --frames 1-1350 --resolution 3840x2160 \
  --shutter-samples 4 --crf 14 --export-wav wetline_4k.wav --export-mp4 wetline_4k.mp4 --exit-after

# Optional faster dev link (must be launched via Cargo)
cargo run --features dev_dynamic --bin wetline

# Run all 22 unit tests (including exact stage & 240 Hz physics math-oracle parity)
cargo test --bins
```

### Controls

| Action | Keyboard | Gamepad |
| --- | --- | --- |
| Accelerate | `W` / `↑` | RT |
| Brake / hold at rest to reverse | `S` / `↓` | LT |
| Steer | `A` / `D` or `←` / `→` | Left stick |
| Handbrake | `Space` | A |
| Downshift / upshift | `Q` / `E` | LB / RB |
| Auto / manual transmission | `M` | Settings |
| Wipers (intermittent → fast → off) | `F` | X |
| Camera (onboard → bonnet → chase) | `C` | Y |
| Reset to road (`+5 s`) | `R` | B |
| Pause / back | `Esc` / `P` | Start |
| Replay passes (`1`–`7`) | `1`–`7` / `Q` / `E` | LB / RB |
| Film jump to beat (`1`–`7`) / play-pause | `1`–`7` / `Space` | — |

---

## Credits & References

- **Original RemakeBench run (game + C++/CUDA/OptiX film):** [`RemakeBench/wetline-gpt-6.3-astra`](https://github.com/RemakeBench/wetline-gpt-6.3-astra)
- **Original reference film (YouTube):** [https://www.youtube.com/watch?v=lU97ReXfSLo](https://www.youtube.com/watch?v=lU97ReXfSLo)
- **Rust / Bevy 4K Film (YouTube):** [https://youtu.be/1WuZ1G5E6G0](https://youtu.be/1WuZ1G5E6G0)
- **Engine & Tooling:** Built with [Bevy `0.20.1`](https://bevyengine.org/), `wgpu 30`, `cpal`, `rodio`, and `ffmpeg`.
- **GLB Preprocessing:** All 26 runtime models in `assets/models/` were dequantized from `KHR_mesh_quantization` to `FLOAT` with embedded `EXT_texture_webp` transcoded to PNG via [`tools/convert_glbs.py`](tools/convert_glbs.py) (preserving exact vertex counts for `ss4.bin` per-vertex AO).
