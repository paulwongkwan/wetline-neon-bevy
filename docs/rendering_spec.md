# Wetline Rendering & WGSL Shader Specification (Bevy 0.20.1 / wgpu 30)

This specification defines the exact 1:1 visual parity contract between the Three.js `0.188.0` WebGPU/TSL reference (`reference/game/src/view*`) and the Rust Bevy `0.20.1` (`wgpu 30`) implementation across `assets/shaders/*.wgsl`, `src/pavement.rs`, `src/windscreen.rs`, `src/post_and_passes.rs`, `src/forest.rs`, `src/car.rs`, and `src/control_props.rs`.

---

## 1. Bevy 0.20.1 / wgpu 30 Shader & Pipeline Rules

Verified directly against `bevy_shader-0.20.1`, `bevy_render-0.20.1`, `bevy_pbr-0.20.1`, and `bevy_core_pipeline-0.20.1`:

1. **Pure WGSL vs WESL (`bevy_shader-0.20.1/src/shader.rs` & `shader_cache.rs`):**
   - Bevy `0.20.1` removed `naga_oil` (`#import` / `#ifdef`).
   - `.wgsl` files load as `Source::Wgsl` and are passed **verbatim** to `wgpu`/`naga` with zero preprocessing.
   - `.wesl` files load as `Source::Wesl` and use WESL `import` / `@if(...)`.
   - All shaders in `assets/shaders/` (`pavement.wgsl`, `droplet_compute.wgsl`, `droplet_lens.wgsl`, `wet_optics.wgsl`, `inspection.wgsl`, `foliage_mist.wgsl`) are authored as **100% pure, self-contained WGSL** so they compile directly via `asset_server.load("shaders/<name>.wgsl")` with zero preprocessor fragility.

2. **Bind Group Indices (`bevy_pbr-0.20.1/src/material.rs` & `render/mesh_view_bindings.wesl`):**
   - `@group(0)` — View bindings (`@binding(0) var<uniform> view: View;`, plus `@binding(24) var view_transmission_texture: texture_2d<f32>;` and `@binding(25) var view_transmission_sampler: sampler;` when `Material::reads_view_transmission_texture() == true`).
   - `@group(1)` — Environment maps, irradiance volumes, clustered decals.
   - `@group(2)` — Mesh instance buffer (`@binding(0) var<storage, read> mesh: array<Mesh>;`, `@binding(9)` metadata).
   - `@group(3)` — Custom `Material` (`MATERIAL_BIND_GROUP_INDEX = 3`), populated via `#[derive(AsBindGroup)]`.
   - Standalone compute (`droplet_compute.wgsl`) and fullscreen post-process (`wet_optics.wgsl`) pipelines use `@group(0)`.

3. **Exact `View` & `Mesh` Uniform Layouts (Bevy 0.20.1):**
   - `View` (`bevy_render-0.20.1/src/view.wesl`): `clip_from_world`, `unjittered_clip_from_world`, `world_from_clip`, `world_from_view`, `view_from_world`, `clip_from_view`, `view_from_clip` (7 × `mat4x4<f32>`), `world_position: vec3<f32>`, `exposure: f32`, `viewport: vec4<f32>`, `main_pass_viewport: vec4<f32>`, `frustum: array<vec4<f32>, 6>`, `lod_view_world_position: vec3<f32>`, `color_grading: ColorGrading`, `mip_bias: f32`, `frame_count: u32`.
   - `Mesh` (`bevy_pbr-0.20.1/src/render/mesh_types.wesl`): `world_from_local: mat3x4<f32>`, `previous_world_from_local: mat3x4<f32>`, `local_from_world_transpose_a: mat2x4<f32>`, `local_from_world_transpose_b: f32`, `flags: u32`, `lightmap_uv_rect: vec2<u32>`, `first_vertex_index: u32`, `current_skin_index: u32`, `material_and_lightmap_bind_group_slot: u32`, `tag: u32`, `morph_descriptor_index: u32`, `metadata_index: u32`.
   - Unpacking: `world_from_local = transpose(mat4x4(m[0], m[1], m[2], vec4(0,0,0,1)))`; normal matrix is `mat3x3(a[0].xyz, vec3(a[0].w, a[1].xy), vec3(a[1].zw, b))`.

4. **Render Schedule Architecture (Bevy 0.20.1):**
   - Bevy `0.20.1` uses the `Core3d` ECS schedule (`Core3dSystems::MainPass`, `Core3dSystems::PostProcess`, etc.) instead of the legacy `RenderGraph`.
   - **Pass execution order per frame:**
     1. Compute pass: `droplet_compute.wgsl::advance_droplets` (workgroups `16 x 15 x 1` over `128 x 120` slots) + periodic `count_droplets` (`16 x 1 x 1` -> 1024 compact `vec4` sums).
     2. Planar reflection pass (`PavementMirror` secondary camera, `RenderLayers::layer(29)`): renders sky dome, trees/canopy, control arches/signs/posts into mipmapped `Rgba16Float` target (`208`/`320`/`480` px wide by quality), then generates mipmaps.
     3. Main camera `Opaque3d` + `AlphaMask3d` pass into HDR `Rgba16Float` `ViewTarget` (with `Msaa::Sample4` where supported, resolved for transmission/post).
     4. Bevy `main_transmissive_pass_3d` copies resolved opaque+alphamask scene to `ViewTransmissionTexture`, then draws `droplet_lens.wgsl` (`reads_view_transmission_texture() == true`) so droplets refract the linear pre-bloom scene without refracting their own bloom glow.
     5. `Transparent3d` pass: rain streaks, tyre spray, root contacts, windscreen crack lines, and `maskPlate` (`pass == Droplets`, depth-tested behind droplet stamps).
     6. `Core3dSystems::PostProcess` (`wet_optics.wgsl`): `fs_extract` -> `fs_spread` -> `fs_combine` -> `fs_display` (with Bevy built-in `Tonemapping::None` on the main camera so `wet_optics.wgsl` owns the exact Three.js `AgXToneMapping` and `normals` bypass).

---

## 2. Coordinate, UV, and Texture Conventions

| Domain | Three.js `0.188.0` WebGPU | Bevy `0.20.1` / wgpu 30 | Parity Rule |
|---|---|---|---|
| World space | Right-handed, `+X` right, `+Y` up, `-Z` forward | Identical | Direct 1:1 |
| View space | `+X` right, `+Y` up, `-Z` forward | Identical | Direct 1:1 |
| Clip / NDC XY | `[-1, 1]` left→right, bottom→top | Identical | `uv = ndc * (0.5, -0.5) + 0.5` |
| Screen UV | `(0, 0)` top-left, `(1, 1)` bottom-right | Identical | Direct 1:1 |
| `DataTexture` (`mist`, `lattice`, `ss4.bin` env) | `flipY = false` (row 0 at `v = 0`) | Row 0 at `v = 0` | Direct 1:1 |
| `GLTFLoader` textures (`models/*.glb`) | `flipY = false` (glTF 2.0 spec) | Row 0 at `v = 0` | Direct 1:1 |
| `TextureLoader` `.webp` (`tiles/`, `forest/`) | `flipY = true` (row 0 at `v = 1`) | Row 0 at `v = 0` | Sample at `(u, 1.0 - v)` in shader (preserves `+v` upward normal map green channel with no sign flip) |
| Three.js TSL `hash(seed)` | PCG32 (`747796405u`, `2891336453u`, `277803737u`) / `4294967295.0` | `tsl_hash()` in WGSL | Exact bit-level match |
| Three.js TSL `y.atan(x)` | `atan2(y, x)` | `atan2(y, x)` | Direct 1:1 |
| Three.js TSL `a.mod(b)` | Euclidean `a - b * floor(a / b)` | `glsl_mod(a, b)` | Never use WGSL `%` for signed inputs |
| Three.js TSL `cond.select(t, f)` | `(true, false)` order | WGSL `select(f, t, cond)` | **Reversed argument order** — verified in every shader |

---

## 3. Color Spaces, Exposure, Lighting, and AgX Tone Mapping

### 3.1 Linear Background & Scene Colors (`view.ts`)
Three.js runs with `ColorManagement.enabled = true`, converting sRGB hex literals to linear sRGB:

| Name | Hex (sRGB) | Linear sRGB `(r, g, b)` | Usage |
|---|---|---|---|
| `sky` | `0xb2c0c2` | `(0.4452012, 0.5271151, 0.5394795)` | Main background (`regular`, `clay`, `droplets`, `road`), `forestMist` base tint, horizon sky uniform |
| `studio` | `0x121a22` | `(0.0060488, 0.0103298, 0.0159963)` | Background for `orbit`, `wireframe`, `normals` (also `dark = vec3(0.006, 0.01, 0.016)` in `inspection.ts`) |
| `softbox.sky` | `0xf0f4ff` | `(0.8713671, 0.9046612, 1.0000000)` | Hemisphere light upper color |
| `softbox.ground` | `0xa1aca7` | `(0.3564001, 0.4125426, 0.3864294)` | Hemisphere light lower color |
| `key.sun` | `0xfff7ed` | `(1.0000000, 0.9301109, 0.8468732)` | Directional light color at position `(-4, 8, -2)` looking at origin |
| `underside` | `0x20271c` | `(0.0144438, 0.0202886, 0.0116122)` | Hairpin ground closure skirt (`closeGround`) |
| `rootContact` | `0x080d0d` | `(0.0024282, 0.0040247, 0.0040247)` | Tree/bush radial contact shadow decal |
| `maskPlate` | `0x0c171b` | `(0.0036765, 0.0085681, 0.0116122)` | Windscreen droplets pass backing plate (`opacity = 0.981`, `fog = false`) |

### 3.2 Dynamic `ss4.bin` Baked Lighting (`baked-light.ts`)
- **Survey footprint sampling** at `(s, d)` using 5 weighted taps on the `elevated` RGBA grid (`scale = 4 / (255*255)`, linear RGB `= scale * c^2`):
  - `(s, d)` weight `0.46`
  - `(s - 1.7, d)` weight `0.18`, `(s + 1.7, d)` weight `0.18`
  - `(s, d - 0.74)` weight `0.09`, `(s, d + 0.74)` weight `0.09`
- `energy = 0.2126*r + 0.7152*g + 0.0722*b`
- `gain = clamp(0.56 + 0.44 * sqrt(energy / reference), 0.69, 1.24)`
- `tint = clamp(irradiance / max(0.01, energy), 0.86, 1.14)` per channel
- **Non-orbit (`pass != Orbit`):**
  - `softbox.color = sky * tint`, `softbox.intensity = 1.58 * gain`
  - `key.color = sun * tint`, `key.intensity = 1.51 * gain`
  - `environment_intensity = 0.34 * gain` (1024×512 equirectangular RGBE probe from `ss4.bin` converted to cubemap PMREM)
- **Orbit (`pass == Orbit`):**
  - `softbox.color = sky`, `softbox.intensity = 1.70`
  - `key.color = sun`, `key.intensity = 2.42`
  - `environment_intensity = 0.0`
- **Per-vertex Car AO (`ss4AO`):** `ao = 0.28 + 0.72 * (byte / 255.0)` for all 9 named mesh receivers in `ss4.bin`.
- **Pavement vertex irradiance (`soil.a`):** `road(s, d) = min(1.86, (0.29 + 0.71 * sqrt(ground / centre)) * (0.8 + 0.2 * ao))`, encoded in vertex attribute `soil.a = clamp(road * 0.5, 0, 1)` and unpacked in `pavement.wgsl` as `soil.a * 2.0`.
- **Foliage instance irradiance (`p.light`):** `leaves(s, d) = min(1.0, (0.62 + 0.42 * sqrt(upper / reference)) * (0.91 + 0.09 * open))`, applied per plant as `p.light = h > 4 ? 0.24 + 0.76 * light : light`.

### 3.3 Exposure & Exact Three.js `0.188.0` `AgXToneMapping` (`wet_optics.wgsl`)
- `toneMappingExposure = 1.36` (applied before AgX, **not** applied when `pass == Normals`).
- Exact column-major matrices & 6th-order polynomial contrast curve:
  - `LINEAR_SRGB_TO_LINEAR_REC2020`:
    - col 0 `(0.6274039, 0.0690973, 0.0163914)`
    - col 1 `(0.3292830, 0.9195404, 0.0880133)`
    - col 2 `(0.0433131, 0.0113623, 0.8955953)`
  - `AGX_INSET_MATRIX`:
    - col 0 `(0.856627153315983, 0.137318972929847, 0.11189821299995)`
    - col 1 `(0.0951212405381588, 0.761241990602591, 0.0767994186031903)`
    - col 2 `(0.0482516061458583, 0.101439036467562, 0.811302368396859)`
  - Log2 range: `AGX_MIN_EV = -12.47393`, `AGX_MAX_EV = 4.026069`.
  - Contrast polynomial: `15.5*x^6 - 40.14*x^5 + 31.96*x^4 - 6.868*x^3 + 0.4298*x^2 + 0.1191*x - 0.00232`.
  - `AGX_OUTSET_MATRIX`:
    - col 0 `(1.1271005818144368, -0.1413297634984383, -0.14132976349843826)`
    - col 1 `(-0.11060664309660323, 1.157823702216272, -0.11060664309660294)`
    - col 2 `(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405)`
  - `pow(max(0, color), 2.2)` -> `LINEAR_REC2020_TO_LINEAR_SRGB`:
    - col 0 `(1.6604910, -0.1245505, -0.0181508)`
    - col 1 `(-0.5876411, 1.1328999, -0.1005789)`
    - col 2 `(-0.0728499, -0.0083494, 1.1187297)`
  - Output clamped to `[0, 1]`. When writing to Bevy's `*Srgb` target (`Bgra8UnormSrgb`/`Rgba8UnormSrgb`), `encode_srgb = 0u` lets hardware perform exact sRGB OETF; when writing to a linear target (`Rgba8Unorm`), set `encode_srgb = 1u`.

---

## 4. Camera Projection, FOV, and Mount Transforms (`view.ts`)

### 4.1 Horizontal-to-Vertical FOV Conversion
`ViewOptions.fov` is specified in **horizontal degrees** (default `74°`, range `64°..92°`; overridden to `64°` on `title`, `61°` on `orbit`):
```rust
let aspect = width as f32 / height as f32;
let effective_aspect = aspect.min(16.0 / 9.0);
let fov_y_rad = 2.0 * ((fov_h_deg.to_radians() * 0.5).tan() / effective_aspect).atan();
```
Bevy `PerspectiveProjection { fov: fov_y_rad, aspect_ratio: aspect, near, far }` matches Three.js `PerspectiveCamera` identically, **except** for the `title` camera's horizontal frustum shift:
- Three.js: `camera.setViewOffset(w, h, -w * 0.173, 0, w, h)` shifts NDC `x` right by `+2 * 0.173 = +0.346`, i.e., `projection_matrix.col(2).x = -2.0 * (-0.173) = +0.346` (or `PerspectiveProjection` sub-camera / custom `CameraProjection` with `x_offset = -0.173 * w`).
  Verify sign: in Three.js `PerspectiveCamera.updateProjectionMatrix()`, `left = -width/2 + x_offset`, `right = left + width`, so `(right + left) / (right - left) = 2 * x_offset / width = -0.346`, stored in `m[8]` (`col2.x` in column-major), which shifts the car to the right of the frame leaving room on the left for the Title menu!

### 4.2 Camera Mounts & Clip Planes
Vehicle `body` world transform:
- `position = orbit ? (0, 0, 0) : (s.x, s.y, s.z)`
- `rotation = Euler(YXZ): (pitch = s.pitch, yaw = orbit ? 0 : -s.yaw, roll = s.roll)`

| Shot | Parent | Near | Far | Local/World Position | Rotation / Orientation |
|---|---|---|---|---|---|
| `onboard` | `body` | `0.04` | `216.0` | `(0.010 + sway*0.44, 1.239 + flex*0.45, 0.530 - 0.00038*sin(54*s.time))` | Euler `YXZ`: `(-0.1696 + flex*0.96, 0.1538 - sway*0.7, 0.34*sway)` where `q=(0.49+0.51*s.load)*(1+1.9*s.gravel)`, `flex=0.00165*q*(sin(1.27*s.s)+0.36*sin(1.88*s.s+1.42))`, `sway=0.00117*q*(cos(0.89*s.s+1)+0.61*sin(1.66*s.s))` |
| `bonnet` | `body` | `0.075` | `216.0` | `(-0.17, 1.086, -0.942)` | Euler `XYZ`: `(-0.101, 0, 0)` |
| `title` | `body` | `0.10` | `205.0` | `a = time*0.186`, `bearing = 0.785 + 0.094*sin(a)`, `r = 5.69 + 0.075*cos(a+0.65)`: `(r*sin(bearing), 1.415 + 0.051*cos(a), -0.153 - r*cos(bearing))` | Local `lookAt((0, 1.276, -0.153), +Y)`, `fov_h = 64°`, `viewOffset.x = -0.173 * w` |
| `chase` | world | `0.10` | `229.0` | `(s.x - 5.69*sin(s.yaw), s.y + 2.325, s.z + 5.69*cos(s.yaw))` | Euler `YXZ`: `(-0.229 + s.pitch*0.63, -s.yaw, s.roll*0.21)` |
| `orbit` | world | `0.05` | `50.0` | `a = orbitTime*0.358 + 0.32`: `(-4.66*cos(a), 0.79 + 0.35*sin(a+0.5), 4.66*sin(a))` | World `lookAt((0, 0.48, 0), +Y)`, `fov_h = 61°` |

### 4.3 Planar Reflection Camera (`pavement-reflection.ts`)
- Active on passes: `Regular`, `Road`, `Droplets`.
- Target resolution: `width = {Low: 208, Medium: 320, High: 480}`, `height = clamp(round(width / aspect), 1, 480)`, format `Rgba16Float`, `mip_level_count = floor(log2(max(w,h))) + 1`, `blurBias = log2(width / 480.0)`.
- Cadence: every frame on `High`, every 2nd frame on `Medium`, every 3rd frame on `Low` (unless camera changed, size changed, or `|time - lastTime| >= 0.047`).
- Tangent reflection plane:
  - `station = stage.project(cam_world.x, cam_world.z, s.s).s`
  - `road = stage.point(station)`
  - `origin = (road.x, road.y - 0.036, road.z)`
  - `slope = (stage.height(station + 4, 0) - stage.height(station - 4, 0)) / 8.0`
  - `normal = normalize(-sin(road.yaw) * slope, 1.0, cos(road.yaw) * slope)`
- Reflected camera pose:
  - `eye.pos = reflect(cam_world - origin, normal) + origin`
  - `eye.aim = reflect(cam_forward, normal) + eye.pos`
  - `eye.up = -reflect(cam_up, normal)`
  - `eye.fov_y = 2.0 * atan(1.18 * tan(cam_fov_y * 0.5))`, `near = 0.14`, `far = 133.0`
  - Off-centre shift preservation: `eye.proj[2][0] = cam.proj[2][0] / 1.18`, `eye.proj[2][1] = -cam.proj[2][1] / 1.18`
  - `projector = eye.clip_from_world` (note: **reverse-Z or standard-Z does not affect `q.xy / q.w`**, only X/Y/W of the projection matrix matter!).

---

## 5. `forestMist` Height-Based Fog Field (`mist.ts`)

Generated once at startup as an `RGBA8Unorm` `DataTexture` (`step = 4.0 m`, `margin = 108.0 m`, `LinearFilter`, `ClampToEdge`):
- Bounds `(x0, z0)` to `(x1, z1)` enclosing `stage.point(s)` for `s = stage.min..=stage.max` step `4.0 m` padded by `±108.0 m`.
- Grid dimensions `w = ceil((x1 - x0) / 4)`, `h = ceil((z1 - z0) / 4)`.
- For each sampled route point `p`, splatter to cells within radius `margin / step = 27` keeping nearest `d²`:
  - `R = clamp(round(p.y * 10 + 128), 0, 255)` -> unpacked in shader as `level = r * 25.5 - 12.8`
  - `G = clamp(round(138 + 52*cos(0.046*p.s) + 25*sin(0.12*p.s) - 6*p.y), 0, 255)`
  - `B = clamp(round(108 + 66*sin(0.023*p.s) + 35*sin(0.058*p.s)), 0, 255)`
  - `A = 255`
- Shader evaluation (shared by `pavement.wgsl`, `foliage_mist.wgsl`, `inspection.wgsl`, and `StandardMaterial` extension):
  ```wgsl
  let uv = (world_pos.xz - mist_bounds.xy) * mist_bounds.zw; // zw = (1/(w*4), 1/(h*4))
  let profile = textureSampleLevel(mist_tex, clamp_sampler, uv, 0.0);
  let height = world_pos.y - (profile.r * 25.5 - 12.8);
  let low = (1.0 - smoothstep(-0.8, 3.4, height)) * (profile.g * 0.0045 + 0.0013);
  let high = (1.0 - smoothstep(1.2, 13.0, height)) * (profile.b * 0.0022 + 0.00145);
  let dist = length(view_pos);
  let density = low + high + 0.0123;
  let optical_depth = pow(max(dist - 1.8, 0.0) * density, 2.0);
  let veil = 1.0 - exp(-optical_depth) * (1.0 - smoothstep(89.0, 114.0, dist));
  let tint = sky_linear * (smoothstep(1.0, 18.0, height) * 0.14 + 0.96);
  color = mix(color, tint, clamp(veil * mist_enabled, 0.0, 1.0));
  ```
- `mist_enabled = 1.0` for `Regular`, `Clay`, `Droplets`, `Road`; `0.0` for `Orbit`, `Normals`, `Wireframe`.

---

## 6. Shader Uniform & Bind Group Reference

### 6.1 `assets/shaders/pavement.wgsl`
- **Vertex attributes (`MeshVertexAttribute`):**
  - `@location(0) POSITION: Float32x3`
  - `@location(1) NORMAL: Float32x3`
  - `@location(2) ATTRIBUTE_SURVEY: Float32x4` (`d, s, |d| - edge, yaw`)
  - `@location(3) ATTRIBUTE_CONTACT: Unorm8x4` (`water, puddle, gravel, mud`)
  - `@location(4) ATTRIBUTE_SOIL: Unorm8x4` (`rut, cut, apron, groundLight * 0.5`)
- **Material bind group `@group(3)`:**
  - `@binding(0)` `PavementUniform` (`144 bytes`, 16-byte aligned):
    - `car: Vec4` (`x, z, cos(yaw), sin(yaw)`)
    - `projector: Mat4`
    - `mist_bounds: Vec4` (`x0, z0, 1/(w*4), 1/(h*4)`)
    - `sky_color: Vec4` (`sky_r, sky_g, sky_b, mist_enabled`)
    - `params: Vec4` (`time, diagnostic, shadow_strength, blur_bias`)
    - `stage_info: Vec4` (`hairpin, left_hairpin, junction, is_road`)
  - `@binding(1..3)` `gravel_{base, normal, orm}` (`base` sRGB, `normal`/`orm` Linear)
  - `@binding(4..6)` `primary_{base, normal, orm}` (`asphalt` for `is_road=1`, `mud` for `is_road=0`)
  - `@binding(7..9)` `verge_{base, normal, orm}` (`verge` for `is_road=0`, fallback for `is_road=1`)
  - `@binding(10)` `rand_tex` (128×128 RGBA8 Linear LCG hash, seed `0xb57a`, `k = k * 1664525 + 1013904223`, byte `k >> 24`, mipmapped)
  - `@binding(11)` `mirror_tex` (planar reflection HDR mipmapped target)
  - `@binding(12)` `mist_tex` (4 m referenceLevel RGBA8 Linear)
  - `@binding(13)` `tile_sampler` (`Repeat`, `LinearMipmapLinear`, `anisotropy_clamp = 4`)
  - `@binding(14)` `clamp_sampler` (`ClampToEdge`, `LinearMipmapLinear`)

### 6.2 `assets/shaders/droplet_compute.wgsl`
- **Ping-pong storage textures:** Two `128 x 360` `Rgba32Float` textures (`TEXTURE_BINDING | STORAGE_BINDING`), `Nearest` filtering, no mipmaps.
- **Entry points:**
  - `advance_droplets` (`@workgroup_size(8, 8, 1)`, dispatch `(16, 15, 1)`)
  - `count_droplets` (`@workgroup_size(8, 8, 1)`, dispatch `(16, 1, 1)` -> `128 x 8 = 1024` `vec4<f32>` sums in `stats_out`)
- **Bind group `@group(0)`:**
  - `@binding(0)` `source_tex: texture_2d<f32>`
  - `@binding(1)` `dest_tex: texture_storage_2d<rgba32float, write>`
  - `@binding(2)` `DropFieldParams` (`80 bytes`): `spawn: Vec4`, `blade: Vec4`, `car: Vec4`, `event: Vec4`, `budget: Vec4` (`rain_slots = Low: 8192, Medium: 12288, High: 14336`)
  - `@binding(3)` `stats_out: storage<read_write> array<vec4<f32>>` (length 1024)

### 6.3 `assets/shaders/droplet_lens.wgsl`
- **Windscreen transform (child of vehicle `body`):** `position = (0.075, 0.895, -0.88)`, `rotation_x = atan2(0.63, 0.545)`.
- **Material settings:** `AlphaMode::Blend`, `depth_write = false`, `reads_view_transmission_texture() = true`, `cull_mode = None`, `NoFrustumCulling`.
- **Vertex attributes:**
  - `@location(0) POSITION: Float32x3` (placeholder quad vertices)
  - `@location(1) UV_0: Float32x2` (`[0, 1]^2` per quad)
  - `@location(2) ATTRIBUTE_STAMP_INDEX: Uint32` (`0 .. 2*(rain_slots + 1024) - 1`; prebuilt static mesh of `30,720` quads with dynamic index range `0 .. (rain_slots + 1024) * 2 * 6` so Bevy's `@builtin(instance_index)` stays free for entity `mesh[]` lookup!)
- **Material bind group `@group(3)`:**
  - `@binding(0)` `DropletLensUniform` (`16 bytes`): `params: Vec4` (`mask [0|1], low [0|1], rain_slots, 0.0`)
  - `@binding(1)` `state_tex: texture_2d<f32>` (active `128 x 360` `Rgba32Float` ping-pong page; sampled with `textureLoad` — no sampler required!)

### 6.4 `assets/shaders/wet_optics.wgsl`
- **Fullscreen 4-pass HDR post-process** (`vs_fullscreen` + `fs_extract`, `fs_spread`, `fs_combine`, `fs_display`):
  - `tight`: `ceil(W/4) x ceil(H/4)` `Rgba16Float`
  - `wide`: `ceil(W/12) x ceil(H/12)` `Rgba16Float`
  - `veil`: `ceil(W/4) x ceil(H/4)` `Rgba16Float`
- **Bind group `@group(0)`:**
  - `@binding(0)` `tex_a: texture_2d<f32>`
  - `@binding(1)` `tex_b: texture_2d<f32>`
  - `@binding(2)` `linear_sampler: sampler` (`ClampToEdge`, `Linear`)
  - `@binding(3)` `WetOpticsParams` (`32 bytes`): `pixel_size: Vec2`, `effects: f32`, `normals: f32`, `exposure: f32` (`1.36`), `encode_srgb: u32`, `_pad0: u32`, `_pad1: u32`.
- **Execution guard:** When `effects == 0.0` (`Clay`, `Wireframe`, `Normals`, `Droplets`, `Road`), skip `extract`/`spread`/`combine` and run `fs_display` directly (matching `wet-optics.ts`).

### 6.5 `assets/shaders/inspection.wgsl`
- **Two-pass wireframe (`pass == Wireframe`):**
  1. Fill pass (`mode = 2.0`): `PolygonMode::Fill`, `DepthBiasState { constant: 2, slope_scale: 1.0, clamp: 0.0 }` (exact match to Three.js `polygonOffsetFactor = 1, polygonOffsetUnits = 2`), clears color to `studio` (`0x121a22`) and depth.
  2. Edges pass (`mode = 3.0`): `PolygonMode::Line`, `cull_mode = None`, `LoadOp::Load` on color & depth (no clear, `depth_compare = GreaterEqual` under Bevy reverse-Z), draws cyan-teal edges over the depth-biased dark fill.
- **Film-survey normal rotation:** `bearing = stage.point(stage.hairpin).yaw - 1.19` (`≈ -1.51 rad`), passed via `bearing_mode.xy = (cos(bearing), sin(bearing))`.
- **Material bind group `@group(3)`:**
  - `@binding(0)` `InspectionUniform` (`128 bytes`): `inv_body: Mat4`, `mist_bounds: Vec4`, `sky_color: Vec4`, `bearing_mode: Vec4` (`cos, sin, alpha_cutoff, mode`), `flags: Vec4` (`is_cutout, clip_cabin, cutout_kind, species_col`).
  - `@binding(1)` `cutout_tex: texture_2d<f32>`
  - `@binding(2)` `mist_tex: texture_2d<f32>`
  - `@binding(3)` `linear_sampler: sampler`

### 6.6 `assets/shaders/foliage_mist.wgsl`
- Covers all 12 foliage/horizon/ground-closure modes (`0..=11`) with double-sided rendering, cabin clip (`outsideCabin`), projected needle trim (`crowns.webp`), procedural tiled spruce bark (`bark-{base,normal,orm}.webp`), folded crown/verge sheets (`plantUV`, `-0.48` mip bias), root contact decals, horizon sky dome (exact Three.js `SphereGeometry` UV mapping from local sphere direction), and `forestMist`.
- **Material bind group `@group(3)`:**
  - `@binding(0)` `FoliageUniform` (`128 bytes`): `inv_body: Mat4`, `mist_bounds: Vec4`, `sky_color: Vec4`, `mode_params: Vec4` (`mode, alpha_cutoff, clip_cabin, 0.0`), `tint: Vec4`.
  - `@binding(1)` `albedo_tex`, `@binding(2)` `crowns_tex`, `@binding(3..5)` `bark_{base,normal,orm}`, `@binding(6)` `mist_tex`.
  - `@binding(7)` `clamp_sampler`, `@binding(8)` `repeat_sampler`, `@binding(9)` `mirror_sampler` (`AddressMode::MirrorRepeat` on U, `ClampToEdge` on V).

---

## 7. Integration Notes for Downstream Modules
- **`src/car.rs` & `src/control_props.rs`:** Standard PBR meshes (`StandardMaterial`) should be wrapped with `ExtendedMaterial<StandardMaterial, ForestMistExtension>` (or equivalent mist hook) so car bodywork, arches, signs, and reflector posts blend identically into `forestMist` at distance, and swapped to `InspectionMaterial` during `Clay` / `Normals` / `Wireframe` passes.
- **`src/forest.rs`:** Use `FoliageMaterial` (`foliage_mist.wgsl`) with `RenderLayers::default().with(29)` enabled on `canopy` sheets and `horizon` sky dome (matching `forest.ts` `layers.enable(29)` for the planar pavement mirror).
- **`src/windscreen.rs`:** Hide transparent optical children (`droplet_lens`, `crack`, `maskPlate`) on `Clay`, `Normals`, and `Wireframe` passes while keeping the opaque articulated wiper blade and linkage visible (`inspection.ts::hideWeather`).
