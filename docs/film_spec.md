# WETLINE — 1:1 Film Engine Specification (`src/film.rs`)

> **Source of truth:** `reference/src/{main.cpp, production.hpp, production.cpp, film.cpp, drive.hpp, course_cache.hpp, film_lenses.hpp, film_card.hpp, film_print.hpp, film_survey.hpp, rain.cpp, audio.cpp, font.cpp, media.cpp, car.cpp, car_cabin.inc, car_chassis.inc, car_driver.inc, path.cu, renderer.cpp}` + `reference/docs/production.md` + `reference/game/screens/manifest.json`.
>
> **Target:** Rust / Bevy `0.20.1` (`src/film.rs` and optional sub-modules under `src/film/`). Supports both **deterministic offline rendering/export** (PNG proof stills, WAV soundtrack, FFmpeg MP4 video) and **interactive 45-second Film Playback Mode** accessible from the game UI.

---

## 1. Global Timing, Resolution & Coordinate System Bridge

### 1.1 Timing & Frame Indexing
- **Frame rate:** `30 fps` exact (`dt = 1.0 / 30.0`).
- **Frame count:** `1350` frames (`45.000 s` exact).
- **1-based frame index:** Frame `f ∈ [1, 1350]` opens at:
  ```rust
  pub fn seconds(frame: u32) -> f32 {
      (frame - 1) as f32 * (1.0 / 30.0)
  }
  ```
- **Shutter intervals:**
  - Road views (`ONBOARD`, `REBUILD`): `ROAD_SHUTTER = 1.0 / 115.0` s (`≈ 8.69565 ms`).
  - Studio views (`RIG`, `MACRO`, `CHASSIS`): `STUDIO_SHUTTER = 1.0 / 75.0` s (`≈ 13.33333 ms`).
  - Frozen car during Beat 2 (`f ∈ 391..=480`): car shutter `= 0.0` (dolly camera still advances with `1.0 / 75.0` and mid-shutter `t + 1.0/150.0` for card projection).
  - Survey views (`--test survey`): `shutter = 0.0` (chassis instantaneous plates sample at shutter midpoint).
- **Default aspect ratio:** `16:9` (`h = w * 9 / 16`). Standard presets: `1920x1080`, `3840x2160` (plus arbitrary `w ∈ [32, 3840]` divisible by 32).

### 1.2 Coordinate Bijection (C++ Film Z-up ↔ Bevy/Game Y-up)
The C++ film uses right-handed **Z-up** car-local coordinates (`+X` right, `+Y` forward, `+Z` up).
Bevy (and Three.js in `reference/game/`) uses right-handed **Y-up** (`+X` right, `+Y` up, `-Z` forward).

| Axis Meaning | C++ Film `(x_f, y_f, z_f)` | Bevy / Game `(x_g, y_g, z_g)` |
| :--- | :---: | :---: |
| Car Right | `+X` | `+X` (`x_g = x_f`) |
| Car Up | `+Z` | `+Y` (`y_g = z_f`) |
| Car Forward | `+Y` | `-Z` (`z_g = -y_f`) |
| Front Axle | `y_f = +1.22` | `z_g = -1.22` |
| Rear Axle | `y_f = -1.22` | `z_g = +1.22` |
| Track Half-Width | `x_f = ±0.74` | `x_g = ±0.74` |
| Onboard Lens Mount | `(+0.010, -0.530, 1.239)` | `(+0.010, 1.239, +0.530)` |

Exact conversion helpers:
```rust
#[inline]
pub fn film_to_bevy_vec(v: Vec3) -> Vec3 {
    // Film (x=right, y=fwd, z=up) -> Bevy (x=right, y=up, z=-fwd)
    Vec3::new(v.x, v.z, -v.y)
}

#[inline]
pub fn film_to_bevy_camera(pos_f: Vec3, target_f: Vec3, up_f: Vec3, roll: f32) -> Transform {
    let pos = film_to_bevy_vec(pos_f);
    let target = film_to_bevy_vec(target_f);
    let up = film_to_bevy_vec(up_f);
    let mut tf = Transform::from_translation(pos).looking_at(target, up);
    // Film Project / CUDA camera() roll convention:
    //   right' = right * cos(roll) + up * sin(roll)
    //   up'    = up * cos(roll)    - right * sin(roll)
    // In Bevy (camera looks down -Z), rotating local +X toward +Y is CCW around +Z (roll > 0 -> +Z rotation? Wait:
    // right' = (cos r, sin r, 0), up' = (-sin r, cos r, 0) => R_z(+roll) in Bevy local camera space!).
    // Verify: R_z(r) * (1,0,0) = (cos r, sin r, 0); R_z(r) * (0,1,0) = (-sin r, cos r, 0). Exact match!
    tf.rotate_local_z(roll);
    tf
}
```

### 1.3 Game Stage ↔ Film Course Correspondence (`FILM = 2500.0 m`)
In `reference/game/src/stage.ts`, the 3780 m SS4 Kestrel Forest stage embeds the entire 1280 m film spline starting at `FILM = 2500.0 m`:
- **Station mapping:** `s_game = 2500.0 + s_film`
- **Landmarks:**
  - `KM 7` board: `s_film = 98.4 m` → `s_game = 2598.4 m` (`d = +3.28 m`)
  - Forest gate / junction: `s_film = 109.6 m` → `s_game = 2609.6 m` (`arrow` at `+4.4 m, d = -3.15 m`; `gate` at `d = -6.8 m`)
  - Hairpin right apex: `s_film = 244.436874 m` → `s_game = 2744.436874 m` (`t = 10.25 s`, `arrow` at `HAIRPIN - 21.3 m, d = -3.35 m`)
  - Crest summit: `s_film = 1122.367622 m` → `s_game = 3622.367622 m` (`lift = 41.74 s`, `touchdown = 42.21 s`)
- **World normal alignment for Normals AOV (`band == 2` in Beat 2 & `pass == normals`):**
  Because the game's 2500 m approach rotates world yaw prior to `FILM`, the hairpin bearing in the game differs from the film's `1.19 rad` by:
  ```rust
  let bearing = stage.point(stage.hairpin, 0.0).yaw - 1.19;
  let (s, c) = bearing.sin_cos();
  // Film world normal (Z-up) from Bevy world normal w (Y-up):
  // n_film = Vec3::new(w.x * c + w.z * s, w.x * s - w.z * c, w.y)
  // rgb    = n_film * 0.5 + 0.5
  ```
  (Directly matches `reference/game/src/view/inspection.ts` lines 10–15.)

---

## 2. Exact Beat Table & Proof Frame Map

### 2.1 The 7 Film Beats (Frames `1..=1350`)

Beat boundaries from `main.cpp::beat(f)`: `{390, 480, 690, 870, 1050, 1230, 1350}`.

| Beat | Frames (1-based) | Time `t` (s) | `View` | Camera Rig | `pass` | `studio` | `overcast` | Default `spp` | Action & Visual Pipeline |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `1..=390` | `0.000..=12.967` | `ONBOARD` | `aboard(t)` | `0` (beauty) | `0.0` | `1.0` | `56` | Live onboard rally drive: KM 7 (`2.8s`), junction (`3.33s`), heavy braking + downshifts 5→4→3 (`6.32s, 7.55s`), hairpin gravel cut (`10.25s`), mud splash onto windscreen (`10.35–10.59s`), exit to F390 (`12.967s`). Post: `onboardStock` + `rain(cyan=0)`. |
| **2** | `391..=480` | `13.000..=15.967` | `RIG` (+ frozen F390 `ONBOARD` plate) | `rig(t)` | `2` (selective clay + wire) | `1.0` | `1 - ease(13.0, 15.33, t)` | `72` | **Breakdown Peel & 5-Pass Sweep:** Car & negative frozen at F390 (`shutter=0`). Plate peels off fullscreen (`peel = ease(13.09, 14.49, t)`) onto a 3D perspective card in `rig` space with gold corner brackets/frame. Five diagonal bands sweep across the card (`t = 13.89–15.17s` center crossings): Final → First-Bounce → Albedo → World Normals → Clay → Final. Background: studio selective clay + wireframe (`studioWire`). |
| **3** | `481..=690` | `16.000..=22.967` | `RIG` (+ live `f-90` `ONBOARD` plate) | `rig(t)` | `2` (selective clay + wire) | `1.0` | `0.0` | `40` | **Studio Pull-Back & Live Projected Card:** Negative unfreezes (`plate_frame = f - 90`, `scene.time = seconds(f - 90)`). Camera dollies out & orbits beneath the roll cage header (`rig(t)`), revealing the amber-pivoted onboard camera recorder on the main hoop with 4 gold projection sight-lines from `camera(mount)` to the 4 floating/yawing card corners (`pull`, `swing`). |
| **4a** | `691..=780` | `23.000..=25.967` | `MACRO` | `binnacle(t)` | `3` (clay→beauty wipe) | `1.0` | `0.0` | `112` | **Instrument Display Macro:** Studio close-up of digital LCD cluster (`4`/`5`, `WATER 91°C`, `OIL 104°C`, 12 shift LEDs climbing through `25.80s` upshift). Diagonal wipe (`wipe = ease(23.14, 24.31, t)`) with gold edge reveals full painted/emissive materials over selective clay. |
| **4b** | `781..=870` | `26.000..=28.967` | `MACRO` | `hand(t)` | `3` (clay→beauty wipe) | `1.0` | `0.0` | `112` | **Hands & Suede Rim Macro:** Camera tracks right-hand knuckle on steering wheel rim (`49°` HFOV). Diagonal wipe (`wipe = ease(26.18, 27.64, t)`) with gold edge reveals suede, cross-stitching, and glove fabric over selective clay. |
| **5** | `871..=1050` | `29.000..=34.967` | `CHASSIS` | `chassis(t)` | `2` (selective clay) | `1.0` | `0.0` | `144` | **Exposed Chassis & Rolling Load Bed:** Wide sweeping studio orbit (`54°→63.5°→56°` HFOV) around stripped tube frame, driver, and suspension on two synchronized translating platens moving at `2.46 m/s` over 7 transverse bumps. Selective clay keeps amber front coils, teal rear coils, orange harness, LEDs, and glowing orange/teal tyre pressure patches in full color. |
| **6a** | `1051..=1110` | `35.000..=36.967` | `REBUILD` → `ONBOARD` | `returnToMount(t)` | `2` → `3` | `1 - ease(35.22, 36.095, t)` | `ease(35.32, 36.63, t)` | `56` | **Stage Rebuild & Return to Mount:** Camera swoops from passenger shoulder back onto `aboard(t)` (`u = ease(35.0, 36.86, t)`). Dual-plate handover (`cover = ease(35.92, 36.21, t)`): first plate (`REBUILD`, open rig on road) sweeps forest/road from black void → cyan wireframe lattice (`make`) → clay (`clay`); second plate (`ONBOARD`, full shell) wipes from clay → full painted/wet beauty + masked rain (`paint = ease(36.215, 36.987, t)`) with gold divider. |
| **6b** | `1111..=1230` | `37.000..=40.967` | `ONBOARD` | `aboard(t)` | `0` (beauty + overlays) | `0.0` | `1.0` | `56` | **Onboard Water Inspections:** Full onboard driving with two cyan diagnostic pulses: (1) **Windscreen droplet mask** `glass = pulse(37.0, 37.3, 38.7, 39.1, t)` (F1111–1174, peak F1141) with hyperfocal pull; (2) **Road water-film meter** `ground = pulse(38.993, 39.36, 40.51, 40.964, t)` (F1171–1230, peak F1201). |
| **7** | `1231..=1350` | `41.000..=44.967` | `ONBOARD` | `aboard(t)` | `0` (beauty + title + fade) | `0.0` | `1.0` | `56` | **Crest Jump, Mist Straight, Title Card & Fade:** Car launches over crest (`lift = 41.74s`, `touchdown = 42.21s`, F1253–1267), settles into mist straight (F1278), background dims (`42.62–43.30s`), Keel-stroke title `"WETLINE"` + `"rendered in Rust"` fades in (`42.87–43.43s`) with expanding tracking, and entire frame fades to black (`fade = 1 - ease(1335, 1350, f)`). |

> **Note on Beat 6 split:** In `main.cpp`, Beat 6 is frames `1051..=1230` (`spp = 56`), while `film.cpp::picture()` switches from `rebuild()` to the `ONBOARD` branch at `f >= 1111` (`t = 37.000 s`). Both `1051..=1110` and `1111..=1230` belong to Beat 6 for SPP/beat accounting.

### 2.2 Reference Proof Stills & Manifest Correspondence
- **23 proof stills (`reference/film/stills/frame_XXXX.jpg`):** Every 60 frames (2.0 s):
  `0001, 0061, 0121, 0181, 0241, 0301, 0361` (Beat 1), `0421, 0481` (Beat 2), `0541, 0601, 0661` (Beat 3), `0721, 0781, 0841` (Beat 4), `0901, 0961, 1021` (Beat 5), `1081, 1141, 1201` (Beat 6), `1261, 1321` (Beat 7).
- **14 game↔film comparison stills (`reference/game/screens/film/fXXXX.jpg`, `manifest.json`):**
  - Onboard (7): `f0085` (2584.05 m, KM 7), `f0101` (2600.97 m, Junction), `f0210` (2706.05 m, Hairpin braking), `f0309` (2744.61 m, Gravel cut), `f0345` (2757.34 m, Hairpin exit), `f1260` (3622.08 m, Over crest), `f1278` (3642.74 m, Mist straight).
  - Replay/Breakdown (7): `f0390` (2775.91 m, Final colour), `f0442` (2775.91 m, Normals band on frozen F390), `f0956` (3320.46 m, Chassis orbit), `f1063` (3430.38 m, Rebuild wireframe), `f1089` (3452.35 m, Rebuild clay→paint wipe start), `f1141` (3497.17 m, Droplet mask), `f1201` (3556.28 m, Road water film).

---

## 3. Exact Car Drive Trajectory & Vehicle Kinematics (`drive.hpp`, `car_chassis.inc`)

### 3.1 Scalar Helpers
```rust
pub const PI: f32 = std::f32::consts::PI;
pub const TAU: f32 = std::f32::consts::TAU;
pub const APEX_TIME: f32 = 10.25;
pub const LIFT_TIME: f32 = 41.74;
pub const TOUCHDOWN_TIME: f32 = 42.21;

#[inline] pub fn sq(x: f32) -> f32 { x * x }
#[inline] pub fn falloff(x: f32) -> f32 { (-x * x).exp() }
#[inline] pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
#[inline] pub fn ease(a: f32, b: f32, x: f32) -> f32 { smooth(a, b, x) }
#[inline] pub fn pulse(a: f32, b: f32, c: f32, d: f32, x: f32) -> f32 {
    ease(a, b, x) * ease(d, c, x)
}
```

### 3.2 Longitudinal Speed & Odometry (`pace[]`)
Base speed `v0 = 26.8 m/s`. Eleven `C²` rounded acceleration ramps:

| # | `start` (s) | `end` (s) | `dv` (m/s) | `corner` (s) |
| :-: | :-: | :-: | :-: | :-: |
| 0 | `-2.0` | `4.57` | `+6.2` | `0.52` |
| 1 | `4.72` | `8.48` | `-23.1` | `0.45` |
| 2 | `9.81` | `12.02` | `+1.5` | `0.36` |
| 3 | `11.74` | `16.82` | `+15.0` | `0.56` |
| 4 | `17.30` | `22.50` | `+5.6` | `0.46` |
| 5 | `21.95` | `23.00` | `-5.6` | `0.16` |
| 6 | `23.20` | `25.74` | `+6.1` | `0.20` |
| 7 | `25.98` | `29.32` | `+2.0` | `0.24` |
| 8 | `32.00` | `36.10` | `-9.5` | `0.47` |
| 9 | `36.60` | `41.54` | `+9.4` | `0.42` |
| 10 | `42.25` | `45.50` | `+3.8` | `0.40` |

Exact antiderivatives:
- `speed_at(t)`: start at `26.8`. For each ramp `(start, end, dv, w)`:
  - if `t <= start`: skip
  - if `t >= end`: `v += dv`
  - else with `a = t - start`, `b = end - t`, `h = end - start`:
    - `v += dv / (h - w) * if a < w { a*a / (2.0*w) } else if b < w { h - w - b*b / (2.0*w) } else { a - 0.5*w }`
- `station_raw(t)`: start at `26.8 * t`. For each ramp:
  - if `t <= start`: skip
  - if `t >= end`: `s += dv * (t - 0.5 * (start + end))`
  - else:
    - `s += dv / (h - w) * if a < w { a*a*a / (6.0*w) } else if b < w { (a - 0.5*h)*(h - w) + b*b*b / (6.0*w) } else { 0.5*sq(a - 0.5*w) + w*w / 24.0 }`
- `station(t) = station_raw(t) - station_raw(0.0)`
- Derived constants:
  - `APEX_S = station(10.25)` (`≈ 244.436874 m`)
  - `CREST_S = 0.5 * (station(41.74) + station(42.21))` (`≈ 1122.367622 m`)

### 3.3 Planar Spline, Elevation & Racing Line Offset
- **`heading(s)`:**
  ```rust
  let q = s - apex_s;
  let d = q.abs();
  let f = s - crest_s;
  let angle = if d < 14.0 { d } else if d < 21.0 { 17.5 - sq(21.0 - d) / 14.0 } else { 17.5 };
  let h = 1.190 + (angle * 0.068).copysign(q);
  let k = smooth(20.0, 69.0, d)
      * smooth(0.0, 55.0, -f)
      * (1.0 - 0.3 * smooth(500.0, 570.0, s) * smooth(960.0, 900.0, s));
  h + k * (0.188 * (s * 0.035 - 0.65).sin() + 0.042 * (s * 0.057 + 0.34).sin() + 0.072 * (s * 0.018).sin())
  ```
- **`elevation(s)`:**
  ```rust
  let d = s - crest_s;
  let z = 0.23 * (s * 0.034).sin() + 0.39 * (s * 0.017 + 1.1).sin() + 0.086 * (0.073 * s).sin();
  let r = d.abs();
  let a = 0.5 * (station(TOUCHDOWN_TIME) - station(LIFT_TIME));
  let slope = 0.5 * 9.81 * (TOUCHDOWN_TIME - LIFT_TIME) / speed_at(LIFT_TIME);
  let mut hill = slope * (24.0 + a / 3.0);
  if r <= a {
      hill -= slope * r * r * r / (3.0 * a * a);
  } else if r <= a + 12.0 {
      hill -= slope * (a / 3.0 + r - a);
  } else {
      hill = slope * sq((a + 36.0 - r).max(0.0)) / 48.0;
  }
  z + hill
  ```
- **`offset(s)` (lateral offset in metres, `+` = right):**
  ```rust
  let q = s - apex_s;
  2.06 * falloff(q / 11.5)
      - 0.68 * falloff((q.abs() - 26.0) / 13.0)
      + 0.31 * (0.041 * s - 1.07).sin() * smooth(34.0, 54.0, q.abs())
  ```
- **Spline LUT (`Course`):** `lo = -65`, `hi = 1440`, `rate = 4` (`6022` points). Step `p += (sin(a)/4, cos(a)/4, 0)` with `a = heading(lo + (i + 0.5) / 4)`.
- **`path(s)`:** `track(s) * (offset(s), 0, 0)`.
- **`path_yaw(s)`:** `atan2(diff.x, diff.y)` where `diff = path(s + 0.62) - path(s - 0.62)`.
- **`curvature(s)`:** `(path_yaw(s + 1.2) - path_yaw(s - 1.2)) / 2.4`.

### 3.4 Drivetrain, Telemetry & Body Dynamics (`motion(t)`)
- **Acceleration:** `a = (speed_at(t + 0.043) - speed_at(t - 0.043)) / 0.086`.
- **Gearbox & Shifts:** Starting gear `5`, `RPM_PER_MS = [0.0, 535.0, 421.0, 315.0, 231.0, 180.0]`.
  Eight exact shift events:

| `t` (s) | Target Gear | From Gear | Direction |
| :-: | :-: | :-: | :-: |
| `6.32` | `4` | `5` | Downshift |
| `7.55` | `3` | `4` | Downshift |
| `15.48` | `4` | `3` | Upshift |
| `18.95` | `5` | `4` | Upshift |
| `22.72` | `4` | `5` | Downshift |
| `25.80` | `5` | `4` | Upshift |
| `35.23` | `4` | `5` | Downshift |
| `40.12` | `5` | `4` | Upshift |

  For each shift `e` with `q = t - e.t`:
  - If `q >= 0.0`: `gear = e.gear`.
  - If `q.abs() < 0.26`:
    - `clutch = falloff(q / 0.085)`
    - `blip = (if from > e.gear { 492.0 } else { -138.0 }) * falloff((q - 0.052) / 0.066)`
    - `rx0 = mix(RPM_PER_MS[from], RPM_PER_MS[e.gear], smooth(-0.055, 0.097, q)) / RPM_PER_MS[gear]`
- **RPM:** `rpm = (RPM_PER_MS[gear] * v * rx0 + blip + 16.0 * (46.0 * t).sin() + 31.0 * (14.0 * t).sin()).min(7950.0)`
- **Cluster Display:** Fixed temperatures `WATER = 91°C`, `OIL = 104°C`. 12 shift LEDs: lamp `i ∈ 0..12` is lit iff `rpm >= 6110.0 + 112.0 * i` (0..5 green, 6..8 amber, 9..11 red).
- **Pedals & Surface:**
  - `brake = (-a / 6.9).clamp(0.0, 1.0)`
  - `throttle = (0.37 + a * 0.204 + 0.1 * (5.1 * t).sin() + 0.027 * (19.0 * t).sin()).clamp(0.0, 1.0) * (1.0 - clutch)`
  - `gravel = smooth(7.0, 3.0, (s - apex_s).abs())`
- **Wiper:**
  - `wiper = -0.025 + 1.275 * (TAU * t / 1.30 + 0.45).cos()` (range `[-1.30, +1.25]` rad, 1.30 s full cycle, first reversal at `t = 0.557 s`).
  - Pivots at car-local `(+0.075, +0.880, +0.895)` (film Z-up) around glass outward normal `norm(0, 0.545, 0.63)`.
- **Steering, Body Roll, Pitch, Heave, Load:**
  - `k = curvature(s + 0.74)`, `ay = v * v * curvature(s - 1.09)`
  - `steer = 11.7 * (2.44 * k).atan() + 0.038 * (10.2 * t).sin() + 0.014 * (19.0 * t).sin()` (steering wheel rotation in radians; road wheel angle `≈ steer / 11.7`; steering column tilt `wheelTilt = -0.23208 rad`, hub at `(-0.344, +0.294, +0.842)` film Z-up).
  - `roll = -0.0066 * ay + 0.0031 * (1.07 * s).sin() + 0.0018 * (1.87 * s).sin()`
  - `pitch = 0.0061 * a + 0.003 * (1.08 * s + 0.27).sin() + 0.0016 * (1.81 * s + 1.37).sin()`
  - `heave = (0.0027 * (1.38 * s).sin() + 0.0025 * (2.11 * s).sin() + 0.0041 * (0.52 * s).cos()) * (1.0 + 2.02 * gravel)`
  - `load = 1.0 + 0.05 * (1.9 * s).sin() + 0.12 * gravel * (3.6 * s).sin()`
  - `grade = ((elevation(s + 1.22) - elevation(s - 1.22)) / 2.44).atan()`
- **Crest Airborne Parabola (`t ∈ (41.67, 42.28)`):**
  - `u = ((t - 41.74) / (42.21 - 41.74)).clamp(0.0, 1.0)`
  - `h = mix(elevation(station(41.74)), elevation(station(42.21)), u) + 0.5 * 9.81 * sq(0.47) * u * (1.0 - u)`
  - If `41.74 <= t <= 42.21`: `heave += (h - elevation(s)).max(0.0)`
  - `weight = smooth(41.67, 41.76, t) * smooth(42.28, 42.18, t)`
  - `grade = mix(grade, 0.063 - 0.133 * smooth(0.02, 1.08, u), weight)`
  - `load *= 1.0 - weight`
- **Landing Bounce (`t > 42.21`):**
  - `q = t - 42.21`, `r = (-6.7 * q).exp() * (16.0 * q).sin()`
  - `pitch -= 0.058 * r`, `heave -= 0.108 * r`
  - `load += 2.35 * (-7.5 * q).exp() * (17.8 * q).sin()`
- **World Transform (`basis`):**
  - Film Z-up: `rz(-path_yaw(s)) * rx(grade + pitch) * ry(roll)` at `path(s) + (0, 0, heave - 0.013 * sq(offset(s)))`.
  - When driving on the shared Bevy stage (`s_game = 2500.0 + s`): query `stage.point(s_game, offset(s))` for `(x, y_road, z)` and road yaw, then apply `y = y_road + heave` (the game stage `height(s, d)` already includes crown `-0.0105 * d^2`) and Bevy rotation `Euler(YXZ): (grade + pitch, -road_yaw_path, roll)` (matching `view.ts` line 154: `body.rotation.set(s.pitch, -s.yaw, s.roll, 'YXZ')`, where `s.pitch` in the game includes road grade!).
- **Wheel Spin Angle:** On road: `spin = s / 0.314` (`TIRE_R = 0.314 m`).

### 3.5 Beat 5 Studio Chassis Test-Bed Rig (`car_chassis.inc::RigState`)
During Beat 5 (`f ∈ 871..=1050`, `t_rig = (f - 871) / 30.0`, `rig_speed = 2.46 m/s`):
- **Platen translation:** `travel = t_rig * 2.46` toward `-Y` (film) / `+Z` (Bevy).
- **7 transverse cosine bumps** at `BUMPS = [2.85, 3.42, 4.03, 8.14, 8.70, 9.31, 11.80] m`:
  - `cam_half = 0.197 m`, `cam_scale(i) = 0.023 - 0.004 * (i % 2) as f32` (`0.023 m` even, `0.019 m` odd).
  - `ridge(y, i)`: if `|u| > 1` return `0` else `cam_scale(i) * (1 + cos(PI * u))`, where `u = (y - BUMPS[i]) / 0.197`.
  - `height_at(y) = sum_i ridge(y, i)`.
- **Damped Sprung Chassis Heave & Pitch:**
  ```rust
  let rise = |axle_y: f32| -> f32 {
      let mut z = 0.0;
      for &q in &BUMPS {
          let delay = (travel + axle_y - q) / 2.46 + 0.052;
          if delay > 0.0 {
              z += 0.030 * (-delay * 6.1).exp() * (delay * 14.2).sin();
          }
      }
      z
  };
  let front = rise(1.22);
  let rear = rise(-1.22);
  let body_heave = 0.5 * (front + rear);
  let body_pitch = ((front - rear) / 2.44).atan();
  ```
- **Per-Axle Hub Height & Load (`tire(axle_y)`):**
  - Search `j in -36..=36`, `d = 0.004 * j`, `top = height_at(axle_y + travel + d) + sqrt(0.314^2 - d^2)`; take max `peak`.
  - `body_z = body_heave + axle_y * body_pitch.sin()` (from `frame * (0, y, 0)`).
  - `strength = (0.18 + 21.0 * (peak - 0.314 - body_z)).clamp(0.0, 1.0)`.
  - `hub_z = peak - 0.008 - 0.007 * strength`.
  - Wheel spin angle: `-travel / 0.314` rad around car X.
- **Emissive Tyre Contact Pressure Patches (`pressurePatch`):**
  - Front axle tint: amber-orange `rgb(1.0, 0.38, 0.066)`.
  - Rear axle tint: cyan-teal `rgb(0.05, 0.744, 0.691)`.
  - Emission intensity `2.12`, attenuated laterally by `exp(-(1.65*u)^2) * smooth(1.0, 0.75, |u|)` and longitudinally by Gaussian-filtered contact compression (`sigma = 0.056 m`).

---

## 4. Exact Camera & Lens Rigs (`film_lenses.hpp` & `film_survey.hpp`)

### 4.1 Camera Model & FOV Conversion
All lens functions return `{ pos, target, up = (0,0,1), vfov, focus, aperture, roll }` in **car-local film Z-up coordinates**.
- **HFOV to VFOV (16:9):**
  ```rust
  pub fn vfov_from_hfov(hfov_deg: f32) -> f32 {
      (360.0 / PI) * ((hfov_deg * PI / 360.0).tan() * (9.0 / 16.0)).atan()
  }
  ```
- **Quadratic Midpoint Interpolator `two(u, a, b, c)`:**
  - Passes through `a` at `u=0`, `b` at `u=0.5`, `c` at `u=1`:
  ```rust
  pub fn two_vec(u: f32, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
      a.lerp(c, u) + (b - (a + c) * 0.5) * (4.0 * u * (1.0 - u))
  }
  ```
- **Mount Constants (film Z-up):**
  - `MOUNT = Vec3(0.010, -0.530, 1.239)`
  - `SIGHT = Vec3(-0.155, 1.0, -0.174)`

### 4.2 Production Lens Rigs (All 7 Beats)

1. **`aboard(t)` — Beats 1 (F1–390), 7 (F1111–1350), and Projected Negative (Beats 2–3):**
   ```rust
   let body = drive(t);
   let d = body.distance;
   let q = (0.49 + 0.51 * body.load) * (1.0 + 1.9 * body.gravel);
   let flex = 0.00165 * q * ((1.27 * d).sin() + 0.36 * (1.88 * d + 1.42).sin());
   let sway = 0.00117 * q * ((0.89 * d + 1.0).cos() + 0.61 * (1.66 * d).sin());
   let pos = MOUNT + Vec3::new(sway * 0.44, 0.00038 * (54.0 * t).sin(), flex * 0.45);
   let target = pos + SIGHT + Vec3::new(sway * 0.7, 0.0, flex * 0.96);
   let near = pulse(10.2, 10.57, 10.89, 11.64, t) + pulse(36.6, 37.4, 38.6, 39.3, t);
   // hfov = 74.0° (vfov = 46.397°), aperture = 0.00053 m, focus = 2.22 - 0.92 * near, roll = 0.34 * sway
   ```

2. **`rig(t)` — Beats 2 & 3 (F391–690, `t ∈ [13.0, 23.0)`):**
   ```rust
   let u = ((t - 13.0) / 3.0).clamp(0.0, 1.0);
   let dolly = t + 0.86 * pulse(16.5, 19.68, 19.68, 21.7, t);
   let v = ((dolly - 16.0) / 7.0).clamp(0.0, 1.0);
   let a = ease(16.05, 19.33, dolly);
   let b = ease(17.24, 21.48, dolly);
   let pos = Vec3::new(
       0.124 + 0.406 * u + 0.946 * v + 1.044 * a - 0.771 * v * v,
      -1.272 - 0.118 * u - 0.265 * v + 0.651 * b + 1.093 * v * v,
       1.315 + 0.115 * u + 0.258 * v - 0.204 * a - 0.261 * v * v,
   );
   let target = Vec3::new(
      -0.067 + 0.047 * u + 0.055 * a,
      -0.043 - 0.100 * u + 0.233 * b,
       1.146 - 0.044 * u - 0.010 * v,
   );
   let hfov = 57.0 - 2.0 * u - 3.0 * (PI * v).sin();
   let aperture = 0.00124;
   let focus = (pos - MOUNT).length() + 0.23;
   let roll = -0.012 * (PI * u).sin() + 0.019 * (PI * v).sin();
   ```

3. **`binnacle(t)` — Beat 4a (F691–780, `t ∈ [23.0, 26.0)`):**
   ```rust
   let u = ((t - 23.0) / 3.0).clamp(0.0, 1.0);
   let v = 0.35 * u + 0.65 * ease(0.0, 1.0, u);
   let pos = Vec3::new(-0.383, 0.174, 0.947).lerp(Vec3::new(-0.420, 0.217, 0.955), v);
   let target = Vec3::new(-0.419, 0.508, 0.875);
   // hfov = 43.5°, aperture = 0.0019, focus = (pos - target).length(), roll = 0.018 * (1.0 - v)
   ```

4. **`hand(t)` — Beat 4b (F781–870, `t ∈ [26.0, 29.0)`):**
   ```rust
   let u = ((t - 26.0) / 3.0).clamp(0.0, 1.0);
   let rim = translate(Vec3::new(-0.344, 0.294, 0.842)) * rx(-0.23208) * ry(drive(t).steer);
   let center = rim * Vec3::new(0.174, 0.0, 0.021);
   let pos = two_vec(u, Vec3::new(0.107, 0.006, 1.014), Vec3::new(0.146, 0.093, 0.969), Vec3::new(0.123, 0.274, 0.953));
   let target = center + Vec3::new(-0.048, mix(-0.018, 0.003, u), 0.021);
   let focus_pt = rim * Vec3::new(0.197, mix(-0.031, 0.007, u), 0.018);
   let focus = (focus_pt - pos).dot((target - pos).normalize()) + 0.023;
   // hfov = 49.0°, aperture = 0.00137, roll = 0.017 - 0.032 * u
   ```

5. **`chassis(t)` — Beat 5 (F871–1050, `t ∈ [29.0, 35.0)`):**
   ```rust
   let u = ((t - 29.0) / 6.0).clamp(0.0, 1.0);
   let pos = two_vec(u, Vec3::new(-3.35, 2.35, 0.24), Vec3::new(-3.46, 0.012, 0.241), Vec3::new(-2.22, -2.22, 0.255));
   let target = two_vec(u, Vec3::new(-0.21, 0.08, 0.60), Vec3::new(-0.26, -0.01, 0.635), Vec3::new(-0.36, -0.86, 0.438));
   let hfov = two_f32(u, 54.0, 63.5, 56.0);
   // aperture = 0.0026, focus = (pos - target).length() - 0.26, roll = 0.0
   ```

6. **`return_to_mount(t)` — Beat 6a (F1051–1110, `t ∈ [35.0, 37.0)`):**
   ```rust
   let end = aboard(t);
   let u = ease(35.0, 36.86, t);
   let pos = two_vec(u, Vec3::new(0.747, -2.216, 1.635), Vec3::new(0.379, -1.113, 1.323), end.pos);
   let aim = two_vec(u, Vec3::new(-0.046, 0.05, 1.061), Vec3::new(0.023, 0.201, 1.087), end.target);
   let hfov = mix(57.0, 74.0, u);
   let aperture = mix(0.0014, end.aperture, u);
   let focus = mix(1.85, end.focus, u);
   let roll = mix(-0.021, end.roll, u);
   ```

7. **`treeline(_)` — Diagnostic `--test forest|wet`:**
   - `pos = (0.05, 0.0, 1.32)`, `target = (0.041, 1.0, 1.263)`, `hfov = 68.0°`, `aperture = 0.001`, `focus = 15.0`, `roll = 0.0`.

### 4.3 Diagnostic Survey Rigs (`film_survey.hpp`)
`--test survey --frames 1-297`:
- 297 static diagnostic cameras `(view, time, eye, aim, vfov, instantaneous, bracketOf, materialGain)` with `aperture = 0.0`, `roll = 0.0`, `shutter = 0.0`, `studio = 0.0` if `FOREST|ONBOARD` else `1.0`.
- Frames `35` and `44` apply `exposure *= 2.15` in beauty mode (`!clay`).
- Exposure-bracket entries (`bracketOf > 0`) reuse the source plate's grain key and multiply beauty exposure by `materialGain` (`8x`–`128x`).
- `CHASSIS` survey frames remap `r.frame = round(time * 30.0) + 1` so `RigState` matches the exact platen pose.

---

## 5. Breakdown Passes, 3D Projected Card, Diagonal Wipes & Compositing

### 5.1 Gold Accent & Line Drawing (`film_print.hpp`)
- **Gold ink (scene-linear):** `GOLD = Vec3(2.45, 1.04, 0.182)`.
- **`Canvas::stroke(a, b, width, ink, opacity)`:** Normalized `[0,1]` coordinates mapped to pixel centers `(x*w - 0.5, y*h - 0.5)`, capsule distance `dist`, half-radius `rad = 0.5 * width * h`, coverage `clamp(rad + 0.5 - dist) - clamp(0.5 - rad - dist)`, alpha-blend `mix(c, ink, coverage * opacity)`.

### 5.2 Beat 2 & Beat 3 — 3D Projected Card & 5-Pass Sweep (`film_card.hpp`)
- **Negative plate:**
  - Beat 2 (`f ∈ 391..=480`): **Frozen** at `plate_frame = 390` (`t_plate = 12.96667 s`). Holds `rgb` (beauty + `onboardStock` + `rain(0)`), `first` (1-spp/raw direct pass), `albedo`, `normal` (world normals), and `clay` (`pass = 1` neutral clay).
  - Beat 3 (`f ∈ 481..=690`): **Live** at `plate_frame = f - 90` (`t_plate = seconds(f - 90)`). Studio car also steps at `scene.time = seconds(f - 90)`!
- **Studio Background Wireframe (`studioWire`):**
  - `reveal = ease(15.42, 17.81, t)`
  - `strength = 0.085 + 0.114 * reveal`
  - `shade = mix(0.247, 0.92, reveal)`
  - Per-pixel: `bg.rgb = bg.rgb * shade + Vec3(0.127, 0.194, 0.21) * (bg.wire * strength)`.
- **3D Perspective Card Corners (`projectCard`):**
  - Evaluated with `outside = rig(t + 1.0/150.0)` and `inside = aboard(scene.time + 0.5 * ROAD_SHUTTER)`:
  - `peel = ease(13.09, 14.49, t)`
  - `pull = ease(15.68, 18.92, t)`
  - `depth = mix(0.713, 0.86, pull)`
  - `swing = ease(18.23, 23.49, t)`
  - `turn = 0.401 * swing`
  - `offset = (recorder.right * 0.27 + recorder.up * (0.158 - 0.056 * swing)) * pull`
  - `swivel = recorder.right * (turn.cos() - 1.0) + recorder.front * turn.sin()`
  - For each clockwise corner `corners[i] ∈ {(0,0), (1,0), (1,1), (0,1)}`:
    ```rust
    let q = corners[i].lerp(Vec2::splat(0.5), 0.30 * pull);
    let panel = recorder.plane(q, depth) + offset + swivel * ((q.x - 0.5) * depth / recorder.scale_x);
    plane[i] = corners[i].lerp(camera.project(panel), peel);
    ```
- **Four Gold Sight-Lines (drawn BEFORE card so card occludes interior):**
  - `origin = camera.project(MOUNT)`, `alpha = ease(15.82, 16.76, t)`.
  - For each corner `c` in `plane`:
    - Glow stroke: `width = 0.0037`, `GOLD`, `opacity = alpha * 0.026`
    - Core stroke: `width = 0.00083`, `GOLD`, `opacity = alpha * 0.47`
- **Projective Homography (`Warp`) & 4-Tap Supersampled Card Composite:**
  - Exact inverse projective map from screen UV `(x+0.5)/w, (y+0.5)/h` to card UV `q = (q.x, q.y)` via adjugate matrix `Warp(plane)`.
  - Anti-aliased edge: `margin = min(min(q.x, 1-q.x)*sizeX, min(q.y, 1-q.y)*sizeY)`, blend alpha `clamp(0.5 + margin)`.
  - **5-Pass Diagonal Sweep (active when `!clay && t < 16.0`):**
    - `scan = 0.5 + 0.78 * (t - 13.89)`
    - `offset = scan - q.x - 0.17 * (q.y - 0.5)`
    - `band = floor(offset * 4.0) as i32`:
      - `band == 0`: **First-bounce / direct pass** (`pic.first` — in Bevy: un-denoised / high-contrast raw path or direct lighting pass with subtle grain to match `frame_0421.jpg` middle strip)
      - `band == 1`: **Albedo pass** (`pic.albedo` — unlit base color)
      - `band == 2`: **World Normals pass** (`dot(n,n) < 0.001 ? (0.015,0.022,0.024) : 0.5 + 0.5 * n_film`)
      - `band == 3`: **Neutral Clay pass** (`src.clay`)
      - `default` (`< 0` or `>= 4`): **Final beauty** (`pic.rgb`)
    - Five divider center-crossing timestamps: `13.890, 14.211, 14.531, 14.852, 15.172 s`.
    - Gold band divider hairline: `edge = clamp(round(offset * 4.0), 0.0, 4.0) * 0.25`, `width_px = |offset - edge| * sizeX`, `c = mix(c, GOLD, 0.66 * clamp(0.5 + 0.00051 * h - width_px))`.
- **Card Frame & Corner L-Brackets (drawn AFTER card):**
  - 4 edges: glow (`w=0.0034`, `0.044*peel`) + core (`w=0.00113`, `0.52*peel`).
  - 8 corner L-ticks (length `0.0205` in 16:9 normalized units, `w=0.00304`, `0.97*peel`).

### 5.3 Beat 4 — Diagonal Material Reveal Wipes (`switchMaterials`, `revealEdge`, `path.cu`)
- **Pass `3` wipe mask:** A pixel `(x, y)` renders **selective clay** (`pass == 2` material rules) where:
  ```rust
  (x as f32 + 0.5) / w as f32 + 0.105 * (y as f32 + 0.5) / h as f32 > 1.105 * wipe
  ```
  and **full beauty** to the left of that diagonal front.
- **Timing:**
  - `f <= 780` (`binnacle`): `wipe = ease(23.14, 24.31, t)`
  - `f > 780` (`hand`): `wipe = ease(26.18, 27.64, t)`
- **Gold Divider (`revealEdge`):** When `0.0 < wipe < 1.0`, let `x = 1.105 * wipe`:
  - Stroke from `(x, 0)` to `(x - 0.105, 1)`: glow (`w=0.0034`, `0.026`) + core (`w=0.00085`, `0.58`).

### 5.4 Beat 6a — Dual-Plate Stage Rebuild (`rebuild`, F1051–1110)
- `cover = ease(35.92, 36.21, t)` (crossfade from open-rig `REBUILD` plate to shelled `ONBOARD` plate)
- `studio = 1.0 - ease(35.22, 36.095, t)` (environment blend from studio to overcast forest)
- `paint = ease(36.215, 36.987, t)` (clay→beauty diagonal wipe on the shelled `ONBOARD` plate)
- **Plate 1 (`cover < 1`, `REBUILD` open rig on road, `pass = 2`):**
  - `range = (cam.pos - Vec3(0.0, 0.92, 0.72)).length()`
  - `key = drive(t).world.dir(Vec3(0.44, -0.35, 0.82)).normalize()`
  - `lift = 1.0 - ease(35.18, 35.81, t)`
  - Per-pixel:
    - `far = ease(range + 0.43, range + 1.24, depth)` (separates exterior forest/road from returning car cage)
    - `edge = 0.17 * x / w - 0.055 * y / h`
    - `make = ease(34.821, 35.35, t - edge)` (sweeps cyan wireframe lattice into existence)
    - `clay = ease(35.47, 36.085, t - edge)` (solidifies lattice into clay)
    - `near = 1.0 - ease(4.0, 24.0, depth)`
    - `density = (0.14 + 0.35 * near) * make`
    - `lattice = Vec3(0.004, 0.009, 0.013) + (c * 0.091 + Vec3(0.092, 0.168, 0.203) * wire) * density`
    - `key_light = 0.21 + 0.79 * dot(key, normal).clamp(0.0, 1.0)`
    - `cell = c + Vec3(0.026, 0.047, 0.052) * (wire * (1.0 - clay) * (1.0 + 2.0 * lift)) + Vec3(0.071, 0.096, 0.11) * (key_light * lift)`
    - `c = mix(cell, lattice, far * (1.0 - clay))`
- **Plate 2 (`cover > 0`, `ONBOARD` shelled car, `pass = 3`, `wipe = paint`):**
  - Applies `onboardStock`, then `rain(cyan=0)` masked strictly to pixels left of the diagonal front `front = 1.105 * paint - 0.105 * (y + 0.5) / h`, then `revealEdge`.
  - Blends `mix(plate1, plate2, cover)`.

### 5.5 Beat 6b — Cyan Water Inspections (`rain` & `filmMeter`)
- **Windscreen Droplet Mask (`f ∈ 1111..=1174`):**
  - `glass = pulse(37.0, 37.3, 38.7, 39.1, t)` passed as `cyan` to `rain()`.
  - Under-glass background darkens to `base * (0.009, 0.017, 0.022) + (0.0035, 0.0071, 0.0096) + (0.004, 0.023, 0.029) * sq(cell.liquid)`, while droplets/trails/wiper bead glow bright cyan `Vec3(0.079, 1.043, 1.24) * trace + Vec3(0.72, 0.61, 0.46) * (glint * 0.87) + Vec3(0.85, 0.91, 0.96) * (sq(flow) * (0.24 + 0.62 * rim))`.
- **Road Water-Film Meter (`f ∈ 1171..=1230`):**
  - `ground = pulse(38.993, 39.36, 40.51, 40.964, t)` passed to `filmMeter()`.
  - For pixels where road water film `film > 0.0001`:
    ```rust
    let mirror = (luminance(rgb) * 1.31).clamp(0.0, 1.0);
    let puddle = ease(0.49, 0.985, film);
    let tint = Vec3::new(0.005, 0.032, 0.054).lerp(Vec3::new(0.117, 0.887, 1.16), puddle * puddle);
    let mapped = tint * (0.54 + 0.87 * mirror) + Vec3::new(0.031, 0.184, 0.227) * (mirror * film);
    rgb = rgb.lerp(mapped, amount * ease(0.0, 0.28, film) * 0.972);
    ```

### 5.6 Beat 7 — Title Card, Keel Stroke Alphabet & Final Fade (`film_print.hpp`, `font.cpp`)
- Active for `f > 1230` (`t > 41.0 s`):
  - `dim = ease(42.62, 43.30, t)`
  - Background dim (when `dim > 0`):
    ```rust
    let factor = 1.0 - dim * (0.939 + 0.037 * ease(43.30, 44.66, t));
    c *= factor / (1.0 + 0.84 * dim * luminance(c));
    ```
  - **Line 1:** `"WETLINE"`
    - `centerY = 0.466`, `height = 0.081`, `advance = 1.367 + 0.15 * ease(42.8, 45.0, t)`, `scale = 1.19`, `width = 0.00261`, `ink = (2.42, 2.47, 2.43)`, `strength = ease(42.87, 43.32, t)`.
  - **Line 2:** `"rendered in Rust"` (Keel stencil strokes extended with lowercase `'u'`, `'s'`, `'t'` matching the 6×10 chamfered racing stencil)
    - `centerY = 0.568`, `height = 0.021`, `advance = 1.016`, `scale = 0.985`, `width = 0.00162`, `ink = (1.5, 1.64, 1.64)`, `strength = ease(43.07, 43.43, t)`.
  - **Line layout math (`Canvas::line`):**
    - `em = height * scale * (9.0 / 16.0)`
    - `x0 = 0.5 - em * (advance * (text.len() - 1) as f32 + 0.65) * 0.5`
    - Baseline anchor `(x0, centerY + 0.5 * height)`, glyph unit `(u, v)` maps to `anchor + (u * em, -v * height)`, stepping `anchor.x += advance * em`.
  - **Keel Stroke Table (`font.cpp`):** Hex coordinate pairs `(x ∈ 0..6 → u = x * 0.65/6, y ∈ 0..A → v = y * 0.1)`, `/` lifts pen:
    - `W`: `"0A00103650606A"`, `E`: `"6A0A0060/0555"`, `T`: `"0A6A/3A30"`, `L`: `"0A0060"`, `I`: `"1A5A/3A30/1050"`, `N`: `"000A606A"`, `C`: `"685A1A0802105062"`, `+`: `"0565/3832"`, `r`: `"1017/142747"`, `e`: `"04646557170501105061"`, `n`: `"0007/0517576560"`, `d`: `"6A60/6557170501105062"`, `i`: `"3730/3A39"` (plus full `A-Z`, `0-9`, `-/#.:°` table from `font.cpp`).
  - **Final Fade to Black:** `fade = 1.0 - ease(1335.0, 1350.0, f as f32)` (frames 1335→1350 fade smoothly to pure black `(0, 0, 0)`).

### 5.7 Photographic Stock, Halation, Emulsion Curve & Film Grain (`film_print.hpp`)
1. **`onboardStock(image)`** (applied to `ONBOARD` plates before `rain()`):
   - Separates cabin (`depth < 1.54 m`) vs exterior (`depth > 2.18 m`, `exterior = ease(1.54, 2.18, depth)`):
     - `cabin = 1.0 + mix(0.649, 0.405, ease(0.012, 0.066, l)) * ease(0.0002, 0.006, l) * ease(0.55, 0.09, l)`
     - `road = (1.28 + 0.365 * ease(0.052, 0.49, l)) / (1.0 + 0.145 * glare * glare / (0.26 + glare))` where `glare = max(0, l - 0.52)`
     - `foliage = ease(0.025, 0.29, (c.y - c.z) / (l + 0.013))`, `shadow = 1.0 - ease(0.027, 0.46, l)`
     - Desaturate: `c = mix(c, l, 0.034 + (0.142 + exterior * 0.073) * foliage + 0.038 * shadow)`
     - Quarter-stop pull + cool tint: `c *= Vec3(0.981, 0.998, 1.024) * (0.8408964 * (1.0 - 0.066 * shadow) * mix(cabin, road, exterior))`.
2. **`Diffusion` (2-radius halation glow):**
   - Downsample by `step = max(2, h / 270)` accumulating highlights `v > 0.36` weighted by `clamp((v - 0.36) * 1.73)`.
   - Two separable 9-tap Gaussian passes (`weights = [0.015, 0.048, 0.112, 0.2, 0.25, 0.2, 0.112, 0.048, 0.015]`): round 0 stride `1` (`glow`), round 1 stride `4` combined as `wide = g * Vec3(0.024, 0.02, 0.019) + glow * 0.033`.
3. **`finish(plate, overcast, fade, clay)`:**
   - `exposure = r.exposure * mix(0.99, 1.08, overcast)`
   - `lift = if clay { (1,1,1) } else { mix((0.992, 1.004, 1.019), (0.982, 1.012, 0.994), overcast) }`
   - Vignette: `edge = u*u + 0.69 * v*v`, `iris = 1.0 - (0.28 + 0.18 * overcast) * edge - 0.52 * edge * edge`
   - Combine: `c = (p[k] * 0.986 + sample(wide)) * lift * (exposure * iris)`
   - Chroma tweak: `c = mix(c, luminance(c), 0.025 - 0.067 * overcast)`
   - **Emulsion tone curve + sRGB OETF:**
     ```rust
     let f = x * (x + 0.127) / (x * (x + 0.616) + 0.121);
     let srgb = 255.0 * if f <= 0.0031308 { 12.92 * f } else { 1.055 * f.powf(1.0 / 2.4) - 0.055 };
     ```
   - **Deterministic Film Grain:** Fixed pattern `v0 = hash(k + 11571)` (`amp = 1.22`) + frame-varying `v1 = hash(k + frame * 0x9e3779b9)` (`amp = 1.76`), triangular distribution, applied before `fade` and clamped to `u8 [0, 255]`.

### 5.8 Deterministic Windscreen & Airborne Rain (`rain.cpp`)
- **Windscreen plane (film Z-up):** `pivot = (0.075, 0.88, 0.895)`, `across = (1,0,0)`, `climb = norm(0, -0.63, 0.545)`, `outside = norm(0, 0.545, 0.63)`, `height = sqrt(0.545^2 + 0.63^2) = 0.83308 m`, `halfWidth(y) = 0.745 - 0.075 * y / height`, blade radii `heel = 0.095 m`, `toe = 0.701 m`.
- **90 Hz deterministic solver (`Screen`):** Starts at `tick = -180` (`-2.0 s` pre-roll), advances to `round((shot.time + 0.5 * shot.shutter) * 90.0)`:
  - Spawns raindrops (`flux = (1250 + 54*speed) * (1 + 0.13*cos(4t) + 0.085*sin(8.1t))`), plus **mud slurry splash** in two bursts at `t ∈ [10.35, 10.59)` s.
  - Advects beads under aero slipstream, gravity, roll, jolt, pinning trails, spatial-hash merging (`132×74` grid), wiper blade capture into `152` radial bins, centrifugal overflow shedding, and `456×416` polar residue film.
- **Optical Compositing (`shade` + `air`):**
  - `air()` integrates falling raindrop streaks across `shot.shutter` on a `15×15` world lattice (`263` drops/cell, depth-tested against scene `depth`).
  - `shade()` stamps beads/trails/wiper bead into 36-row bands, applies residue smearing, Snell refraction (`ior = 1.333`) against a downsampled `384×216` exterior radiance map (`depth > 2.1 m`), mud tinting, and optional cyan inspection shading (`cyan ∈ [0, 1]`), masked behind interior silhouettes (`beyond = depth - t*len(ray) > 0.052 m`).
  - **Hybrid Bevy Integration:** In real-time interactive Film Playback mode, the shared Bevy GPU windscreen (`src/windscreen.rs`) drives live droplets/mud/wiper synced to `drive(t)` (with `pass = droplets` during `glass > 0`); in offline/high-parity film export mode, `src/film.rs` can run the exact CPU `rain.cpp` 90 Hz post-pass over the captured linear HDR + depth buffers for frame-order-independent 1:1 visual parity with `frame_0001.jpg`, `frame_1141.jpg`, and `frame_1261.jpg`!

---

## 6. Exact 45-Second Deterministic Audio Timeline (`src/audio.cpp`)

- **Format:** `48,000 Hz`, 2 channels (stereo), `16-bit signed LE PCM`, `2,160,000` stereo frames (`45.000 s` exact).
- **Deterministic PRNG:** Xorshift32 (`v ^= v<<13; v ^= v>>17; v ^= v<<5; unit = (v>>8) / 16777216.0`), exact seeds preserved per generator so waveforms match 1:1:
  - `Engine`: `random = 0x4d2b78b3`, `combustion = 0x1764328f`
  - `Outside`: `left = 0x2ed5739d`, `right = 0x4ca2f707`
  - `Room`: `sideA = 0xda326709`, `sideB = 0x02fae133`
  - `Foley`: `road = 0x1407cc2b`, `studio = 0x5bb921d1`
  - PCM16 triangular dither: `0xe1713147`
- **Block Interpolation:** `drive(t)` evaluated every `48` samples (`1.0 ms`), linearly interpolated sample-by-sample across the block.
- **Continuous Sources:**
  1. **`Engine`:** Firing order `[0, 2, 3, 1]` (1-3-4-2), unequal cylinder gains `[1.0, 0.903, 1.052, 0.953]` & lags `[0.03, 0.26, 0.41, 0.12] ms`, cycle-to-cycle burn/flame variation, waveguides `header<139>` (`3900 Hz, -0.49`), `tail<286>` (`1900 Hz, +0.58`), `inlet<74>` (`2830 Hz, -0.45`), modal filters (`collector 104 Hz`, `block 286 Hz`, `box 798 Hz`, `rasp 1490 Hz`, `airbox 168 Hz`, `port 393 Hz`, `snarl 2430 Hz`, `bracket 470 Hz`, `bulkhead 131 Hz`, `gearcase 1720 Hz`), crankshaft/piston harmonics, straight-cut dog-box gear whine (`teeth = [0, 13, 16, 18, 21, 23]`).
  2. **`Outside` (L/R stereo pair):** Wet tyre wash/tread/scrub/spray, gravel blast, roof & glass raindrop bed, wind hiss (`rise^2`), wiper bristle sweep panned by blade angle `pan = (wiper + 0.025) / 1.275`.
  3. **`Room` (L/R studio air):** Low-level studio room tone (`floor 78 Hz`, `duct 208 Hz`, `fan 388 Hz`, `air 2930 Hz`), active whenever `1 - car > 0`.
- **Event Foley Timeline:**
  - **Road (`Foley::road`):**
    - 69 wiper reversals at `t = (0.5*n - 0.45/TAU) * 1.30` (`n = 1..69`)
    - 8 gear shift clunks + swishes at `kestrel::shifts[]`
    - 12 anti-lag exhaust pops: `4.93, 5.074, 5.149, 5.453, 5.677, 5.716, 6.496, 6.63, 7.69, 7.762, 8.17, 40.205 s`
    - 356 apex gravel hits around `10.25 s`, mud impact + 52 wet splatter knocks at `10.35 s`
    - Crest landing strut thump + cage rattle + splash at `42.21 s`
    - Stochastic raindrop hits on metal roof & glass across `[0..13.3] ∪ [35.3..45.0] s`
  - **Studio (`Foley::studio`):**
    - Peel & card pull-back swishes (`13.02, 13.18, 13.95, 16.16, 18.82 s`) + 5 pass-band pings (`13.89 + j*0.25/0.78 s`, `j = 0..4`)
    - Macro cut & wipe swishes (`22.97, 23.73, 25.80, 26.00, 26.91 s`) + rising shift-LED pings (frames `690..774` as lit lamp count increments)
    - Chassis orbit swishes (`29.00, 31.96 s`) + 14 bump-contact suspension thumps at `29.0 + (bump_y - axle_y) / 2.46` (`7 bumps × 2 axles`)
    - Rebuild return swishes (`35.02, 36.15 s`) + 8 inspection transition pings (`15.93, 23.73, 26.91, 35.79, 36.63, 37.04, 39.05, 40.94 s` + `39.054 s` overtone)
- **Cabin/Studio Mix, Ducking & Mastering (`Mix`):**
  - Inspection focus: `glass = envelope(t, 37.0, 37.3, 38.7, 39.1)`, `puddle = envelope(t, 38.993, 39.36, 40.51, 40.964)`.
  - `motorGain = (1 - 0.35*glass - 0.18*puddle) * (1 - 0.19*air)`, `surfaceGain = 1 + 0.31*puddle`.
  - Car/Studio crossfade: `car = step(13.115, 12.975, t) + step(35.75, 36.85, t)`, `fader = step(13.59, 12.89, t) + step(35.47, 36.78, t)`.
  - Cabin early reflections (`doorL<134>`, `doorR<163>`, `hatch<311>`, `dash<457>`); studio reflections (`ceiling<3163>`, `roomL<1777>`, `roomR<2347>`).
  - 26 Hz DC/rumble high-pass (`L - rumbleL(L)`), master gain `1.27 * step(0.0, 0.026, t) * step(44.999, 44.47, t)`, soft-knee peak limiter (`knee = 0.53`, `headroom = 0.297`: `v < 0.53 ? x : sign(x) * (0.53 + 0.297 * tanh((v - 0.53) / 0.297))`).

---

## 7. CLI Interface & Interactive Film Playback Mode

### 7.1 CLI Flags (Parsed in `src/main.rs` → `FilmConfig` in `src/types.rs`)

| Flag | Example | Behaviour |
| :--- | :--- | :--- |
| `--film` | `wetline --film` | Launch directly into Film Mode (interactive playback if no export flags, or headless export if `--frames` / `--film-stills` / `--export-mp4` / `--wav` is set). |
| `--frames <spec>` | `--frames 1-1350`, `--frames 1,85,421,1321` | 1-based comma-separated frame indices and inclusive `a-b` ranges (`1..=1350`). Triggers deterministic offline render. |
| `--film-stills` | `--film --film-stills` | Shorthand for the 23 proof frames (`1,61,121,...,1321`). |
| `--film-screens` | `--film --film-screens` | Shorthand for the 14 comparison frames (`85,101,210,309,345,390,442,956,1063,1089,1141,1201,1260,1278`). |
| `--resolution <WxH>` | `--resolution 1920x1080` or `3840x2160` | Sets output width & height (also supports `--width <W>` computing `H = W * 9 / 16`). Default `1920x1080` (or `3840x2160` for 4K delivery). |
| `--out <dir>` | `--out out/film` | Output directory for PNG proof frames (`%04d.png`, atomic write via `.tmp` rename). Default `out`. |
| `--proof <N>` | `--proof 30` | When exporting MP4, also save every Nth frame (`(frame - 1) % N == 0`) as lossless PNG. Default `1` when no MP4, `0` when exporting MP4. |
| `--wav <path>` | `--wav out/mix.wav` | Synthesize the exact 45.000 s 48 kHz stereo PCM16 WAV soundtrack. If passed without `--frames`/`--export-mp4`, writes WAV and exits immediately (`0`). |
| `--export-mp4 <path>` / `--movie <path>` | `--export-mp4 out/wetline.mp4` | Pipe packed top-down `rgb24` frames @ 30 fps into `ffmpeg` (muxing `--wav` if provided, or synthesizing a temporary WAV automatically when `--export-mp4` is passed for a full film). |
| `--crf <N>` | `--crf 11` | H.264 High CRF (`1..=24`, default `11`). |
| `--clay` | `--clay` | Force neutral clay pass across all frames (matches C++ `--clay`). |
| `--test <mode>` | `--test survey\|forest\|wet` | Run diagnostic survey (`1..=297`), forest treeline, or wet test shots. |

#### FFmpeg Command (Windows-safe `std::process::Command`, matching `media.cpp`)
```
ffmpeg -hide_banner -nostdin -loglevel error -xerror -y
  -f rawvideo -pixel_format rgb24 -video_size <W>x<H> -framerate 30 -i pipe:0
  [-i <wav_path>]
  -map 0:v:0 -filter_threads 2
  -vf scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709
  -c:v libx264 -threads:v 4 -profile:v high -preset veryfast -crf <crf> -g 60 -pix_fmt yuv420p
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -video_track_timescale 90000
  [-an | -map 1:a:0 -c:a aac -ar 48000 -ac 2 -b:a 256k]
  -movflags +faststart -f mp4 <temp_mp4_path>
```
Writes to `<output>.writing-<pid>.mp4`, closes stdin, waits for exit status `0`, verifies non-empty file, and atomically renames to `<output>`.

### 7.2 Interactive Film Playback Mode (In-Game UI)
- **Entry points:**
  - Title screen button: **`WATCH FILM`** (transitions `GameMode::Title` → `GameMode::Film`).
  - CLI: `wetline --film` (opens directly in `GameMode::Film` with window + real-time playback).
- **Real-time Playback Behaviour:**
  - Generates (or loads cached) 45 s PCM16 soundtrack buffer in memory (`compose(0.0, 48000 * 45)`) and plays it via `rodio`/`cpal` synchronized to the film playback clock `t ∈ [0.0, 45.0]`.
  - Evaluates the exact beat, `drive(t)`, camera rig, studio/road lighting, chassis `RigState`, breakdown passes/wipes, 3D projected card (via offscreen Bevy `RenderTarget::Image` + textured quad / post-composite), droplet & road-water cyan overlays, and Keel title card in real time!
  - **Controls:**
    - `Space`: Play / Pause
    - `Left` / `Right`: Seek `-1.0 s` / `+1.0 s` (`Shift` for `±5.0 s`)
    - `1`..`7`: Jump immediately to start of Beat 1..7 (`0, 13, 16, 23, 29, 35, 41 s`)
    - `H`: Toggle minimal film transport HUD (beat name, frame `XXXX / 1350`, time `MM:SS.f / 00:45.0`, progress scrubber)
    - `Esc`: Exit Film Mode back to `GameMode::Title`

---

## 8. Rust Bevy `0.20.1` Implementation Architecture (`src/film.rs`)

### 8.1 Sub-Components Inside `src/film.rs` (or `src/film/` module tree)
1. **`drive`:** Pure deterministic math port of `drive.hpp` + `RigState` from `car_chassis.inc` (unit-tested against reference timestamps: `station(10.25) ≈ 244.437`, `station(41.74..42.21) ≈ 1122.368`, `manifest.json` stations at F85/F101/F210/F309/F345/F390/F1260/F1278).
2. **`lenses`:** Pure math port of `film_lenses.hpp` + `film_survey.hpp` (297 survey plates) + `film_to_bevy_camera()` + `Project` homography math.
3. **`font`:** Complete Keel single-stroke alphabet (`font.cpp`) + `Canvas` anti-aliased capsule rasterizer (`stroke`, `line`, `title`).
4. **`card` & `print`:** 3D projective `Warp`, 5-band breakdown compositor, gold sight-lines & corner brackets, diagonal clay↔beauty wipe compositor (`revealEdge`), Beat 6a wireframe lattice handover, `filmMeter`, `onboardStock`, 2-radius `Diffusion` halation, `Emulsion` tone curve, and `finish` grain/vignette/fade.
5. **`rain_cpu`:** Exact 90 Hz deterministic windscreen droplet/mud/wiper + airborne rainstreak post-pass (`rain.cpp`) for offline parity export (while interactive mode can use the live GPU windscreen or CPU parity overlay).
6. **`soundtrack`:** Exact 48 kHz stereo PCM16 synthesizer (`audio.cpp`) + WAV writer + in-memory `rodio::Source` for interactive playback.
7. **`exporter`:** Offscreen Bevy `RenderTarget::Image` + `Screenshot::image` (or GPU readback) multi-pass capture loop driving the shared Bevy scene (`Stage`, `Car`, `Forest`, `Pavement`, `Windscreen`, `PostAndPasses`) per requested frame, running `card`/`print`/`rain_cpu`, writing PNGs and piping `rgb24` to `ffmpeg`.
8. **`FilmPlugin`:** Bevy plugin registering `FilmPlaybackState`, `FilmExporterState`, scene-drive override systems when `GameMode::Film` is active, interactive transport controls/HUD, and headless export state machine.

### 8.2 Verification Plan for Phase 2
- **Unit tests (deterministic math):**
  - Verify `station(seconds(f)) + 2500.0` matches `manifest.json` within `< 0.02 m` for all 14 frames (`f0085..f1278`).
  - Verify `soundtrack` peak/RMS dBFS across all 4 segments (`overall`, `onboard`, `studio`, `return`) has zero NaN/Inf and matches `audio.cpp` dynamics.
  - Verify `keel` glyph rendering & `Emulsion` LUT monotonicity.
- **Visual proof capture:**
  - Export all 23 proof frames (`--film --film-stills`) + 14 comparison frames (`--film --film-screens`) and visually inspect side-by-side against `reference/film/stills/` and `reference/game/screens/film/` across all 7 beats!
  - Export a test MP4 + WAV with `--export-mp4` and verify stream metadata (`30 fps`, `bt709`, `48000 Hz stereo AAC`, `45.000 s` / frame count) via `ffprobe`.
