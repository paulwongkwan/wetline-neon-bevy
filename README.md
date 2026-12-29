# WETLINE — SS4 Kestrel Forest (Rust / Bevy 0.20.1)

A 1:1 Rust / Bevy `0.20.1` migration of **both** the interactive browser rally game and the 45-second 4K breakdown film from [`RemakeBench/wetline-gpt-6.3-astra`](https://github.com/RemakeBench/wetline-gpt-6.3-astra).

## Highlights

- **Interactive Game (SS4 Kestrel Forest):** 3.78 km timed wet-forest rally stage + 90 m stop control, fixed `240 Hz` physics (Ackermann steering, implicit tyre slip with combined saturation, puddle drag/yaw, capsule gate & tree collisions, breakable posts, penalties, 30 Hz replay ring), 10 UI screens, `launch.mp4` intro (via `ffmpeg`), 3 cameras (`Onboard`, `Bonnet`, `Chase`), 7 live breakdown replay passes (`Final`, `Clay`, `Wireframe`, `Normals`, `Droplets`, `Water film`, `Chassis`), live GPU windscreen droplet/mud/wiper compute solver with Snell refraction, wet PBR asphalt shader + planar reflection mirror, `ss4.bin` baked overcast lighting & HDR env probe, live CPU-skinned driver arms (parallel-transport 2-bone IK + live glove cuff aiming), and real-time 4-cylinder physical engine synthesis (`cpal`/`rodio`) + 18 WAV loops/one-shots.
- **45-Second Breakdown Film (`1350` frames @ `30 fps`):** All 7 beats matching the C++ film trajectory (`drive.hpp`), cameras/lenses (`film_lenses.hpp`, `film_survey.hpp`), live GPU compositor (`assets/shaders/film_compositor.wgsl` — projective 3D breakdown card, 5-band sweep, studio wireframe, diagonal clay→beauty wipes, cyan droplet/road overlays, Keel-stroke `WETLINE` / `rendered in C++` title card, halation, Emulsion tone curve, grain), exact deterministic `48 kHz` stereo PCM16 soundtrack, and fast offscreen `3840×2160` MP4 export via `ffmpeg`.
- **Self-contained Standalone Binary:** Defaults to static linking (`default = []`; opt-in `--features dev_dynamic` for faster incremental dev links) and automatically locates `assets/` from `current_exe()` so `target/debug/wetline.exe` or `target/release/wetline.exe` launches directly on Windows.

## Build & Run

Requires Rust (`1.97.1+`, edition `2024`) and a Vulkan/DX12-capable GPU. `ffmpeg` is optional (used for the `launch.mp4` intro cutaway and `--export-mp4`).

```sh
# Build standalone executable (0 errors, 0 warnings)
cargo build --bin wetline

# Optional faster dev link (requires running through Cargo)
cargo run --features dev_dynamic --bin wetline

# Launch the interactive game
cargo run --bin wetline

# Launch directly in interactive 45-second Film playback mode
cargo run --bin wetline -- --film

# Export the 45s 4K (3840x2160, 30 fps) film MP4 + 48 kHz stereo WAV
cargo run --bin wetline -- --film --frames 1-1350 --resolution 3840x2160 --export-wav wetline_4k.wav --export-mp4 wetline_4k.mp4 --exit-after

# Run all 20 unit tests (including exact stage & 240 Hz physics math-oracle parity)
cargo test --bins
```

## Controls

| Action | Keyboard | Gamepad |
| --- | --- | --- |
| Accelerate | `W` / `↑` | RT |
| Brake / hold to reverse | `S` / `↓` | LT |
| Steer | `A` / `D` or `←` / `→` | Left stick |
| Handbrake | `Space` | A |
| Downshift / upshift | `Q` / `E` | LB / RB |
| Auto / manual gears | `M` | Settings |
| Wipers (intermittent → fast → off) | `F` | X |
| Camera (onboard → bonnet → chase) | `C` | Y |
| Reset to road (`+5 s`) | `R` | B |
| Pause / back | `Esc` / `P` | Start |
| Replay passes (`1`–`7`) | `1`–`7` / `Q` / `E` | LB / RB |
| Film jump to beat (`1`–`7`) / play-pause | `1`–`7` / `Space` | — |

## Project Layout

- `src/` — 17 Rust modules (`main`, `types`, `stage`, `baked_light`, `physics`, `settings`, `input`, `hud`, `audio`, `car`, `forest`, `control_props`, `pavement`, `windscreen`, `post_and_passes`, `film`, `capture`).
- `assets/` — Converted glTF 2.0 models (dequantized `FLOAT` + PNG textures preserving exact vertex counts for `ss4.bin` AO via `tools/convert_glbs.py`), WebP PBR tiles/forest/signs/prints/UI, baked `ss4.bin` lightfield, audio clips, `launch.mp4`, and 9 pure-WGSL shaders (`assets/shaders/`).
- `docs/` — Exact technical specifications (`rendering_spec.md`, `film_spec.md`).
- `tools/` — GLB converter (`convert_glbs.py`), math/physics oracle exporter (`export_math_oracle.mjs`, `math_oracle.json`), reference screenshot capture (`capture_ref.mjs`), SSIM/pixel comparison (`compare_screenshots.py`), and quantitative error budget tool (`error_budget.py`, `error_budget.json`).

## Verification & Parity Summary

- **Unit tests:** `20/20` passing (`stage`, `baked_light`, `physics` 240 Hz 10 s oracle, `settings`, `input`, `car` seated-arm IK, `audio`, `film`, `capture`).
- **Build & runtime:** `0` errors / `0` warnings; standalone bare-`PATH` Windows launch, interactive `Loading → Title → Settings/Controls/Film → Intro → Countdown → Racing` playtest, and live `--film` GPU compositor verified with `0` real WGSL/validation/asset errors.
- **Visual parity (vs reference Three.js WebGPU game, 16 shots @ `1280×720`):** **`95.78%`** mean pixel similarity (`0.00%` global color/exposure bias vs `95.73%` affine ceiling), led by `pause` (`97.89%`), `pass_clay` (`97.73%` / `95.08%` SSIM), `pass_normals` (`97.36%` / `94.82%` SSIM), and `racing_chase` (`97.05%` / `22.98 dB`).
- **Film parity (vs 2.5K/4K OptiX path-traced stills, 6 beats):** **`88.94%`** mean pixel similarity (`f1321` title card **`97.11%`**, `f0442` 5-band breakdown card **`89.03%`**, `f1089` clay forest **`88.12%`**).
- **4K film export:** Verified `3840×2160`, `30 fps`, `1,350` frames, exact `45.000 s`, H.264 High BT.709 `yuv420p` + `48 kHz` stereo AAC (`619.7 MiB`, excluded from git via `.gitignore`).
