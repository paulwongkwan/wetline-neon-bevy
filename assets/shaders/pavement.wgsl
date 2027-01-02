// Wetline — Wet PBR Asphalt & Bank Pavement Shader (Bevy 0.20.1 / wgpu 30 pure WGSL)
// 1:1 port of reference/game/src/view/pavement-material.ts + reference/game/src/view/mist.ts.
//
// Bind groups (Bevy 0.20.1 MeshPipeline):
//   @group(0) @binding(0)  View (uniform)
//   @group(2) @binding(0)  mesh: array<Mesh> (storage, read)
//   @group(3) @binding(0)  PavementUniform (uniform)
//   @group(3) @binding(1..3)  gravel_{base, normal, orm}
//   @group(3) @binding(4..6)  primary_{base, normal, orm}  (asphalt when is_road==1, mud when is_road==0)
//   @group(3) @binding(7..9)  verge_{base, normal, orm}    (verge when is_road==0, fallback when is_road==1)
//   @group(3) @binding(10) rand_tex (128x128 RGBA8 tiling LCG hash)
//   @group(3) @binding(11) mirror_tex (planar reflection HDR mipmapped render target)
//   @group(3) @binding(12) mist_tex (4 m world-space elevation & mist profile RGBA8)
//   @group(3) @binding(13) tile_sampler (Repeat, LinearMipmapLinear, anisotropy=4)
//   @group(3) @binding(14) clamp_sampler (ClampToEdge, LinearMipmapLinear)

struct ColorGrading {
    balance: mat3x3<f32>,
    saturation: vec3<f32>,
    contrast: vec3<f32>,
    gamma: vec3<f32>,
    gain: vec3<f32>,
    lift: vec3<f32>,
    midtone_range: vec2<f32>,
    exposure: f32,
    hue: f32,
    post_saturation: f32,
};

struct View {
    clip_from_world: mat4x4<f32>,
    unjittered_clip_from_world: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    world_from_view: mat4x4<f32>,
    view_from_world: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
    world_position: vec3<f32>,
    exposure: f32,
    viewport: vec4<f32>,
    main_pass_viewport: vec4<f32>,
    frustum: array<vec4<f32>, 6>,
    lod_view_world_position: vec3<f32>,
    color_grading: ColorGrading,
    mip_bias: f32,
    frame_count: u32,
};

struct Mesh {
    world_from_local: mat3x4<f32>,
    previous_world_from_local: mat3x4<f32>,
    local_from_world_transpose_a: mat2x4<f32>,
    local_from_world_transpose_b: f32,
    flags: u32,
    lightmap_uv_rect: vec2<u32>,
    first_vertex_index: u32,
    current_skin_index: u32,
    material_and_lightmap_bind_group_slot: u32,
    tag: u32,
    morph_descriptor_index: u32,
    metadata_index: u32,
};

struct PavementUniform {
    // (state.x, state.z, cos(state.yaw), sin(state.yaw))
    car: vec4<f32>,
    // Planar mirror eye.projectionMatrix * eye.matrixWorldInverse
    projector: mat4x4<f32>,
    // (x0, z0, 1.0 / (w * step), 1.0 / (h * step)) for forestMist referenceLevel
    mist_bounds: vec4<f32>,
    // (sky_linear.r, sky_linear.g, sky_linear.b, mist_enabled)
    sky_color: vec4<f32>,
    // (time, diagnostic [0|1], shadow_strength, blur_bias)
    params: vec4<f32>,
    // (stage.hairpin, stage.leftHairpin, stage.junction, is_road [1.0 road | 0.0 bank])
    stage_info: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var<storage, read> mesh: array<Mesh>;

@group(3) @binding(0) var<uniform> u: PavementUniform;
@group(3) @binding(1) var gravel_base: texture_2d<f32>;
@group(3) @binding(2) var gravel_normal: texture_2d<f32>;
@group(3) @binding(3) var gravel_orm: texture_2d<f32>;
@group(3) @binding(4) var primary_base: texture_2d<f32>;
@group(3) @binding(5) var primary_normal: texture_2d<f32>;
@group(3) @binding(6) var primary_orm: texture_2d<f32>;
@group(3) @binding(7) var verge_base: texture_2d<f32>;
@group(3) @binding(8) var verge_normal: texture_2d<f32>;
@group(3) @binding(9) var verge_orm: texture_2d<f32>;
@group(3) @binding(10) var rand_tex: texture_2d<f32>;
@group(3) @binding(11) var mirror_tex: texture_2d<f32>;
@group(3) @binding(12) var mist_tex: texture_2d<f32>;
@group(3) @binding(13) var tile_sampler: sampler;
@group(3) @binding(14) var clamp_sampler: sampler;

struct VertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Custom attributes matching pavement-ribbon.ts:
    // survey:  (d, s, |d| - edge, yaw)
    // contact: (water, puddle, gravel, mud) normalized [0, 1]
    // soil:    (rut, cut, apron, groundLight * 0.5) normalized [0, 1]
    @location(2) survey: vec4<f32>,
    @location(3) contact: vec4<f32>,
    @location(4) soil: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) survey: vec4<f32>,
    @location(3) contact: vec4<f32>,
    @location(4) soil: vec4<f32>,
};

struct Layer {
    base: vec3<f32>,
    slope: vec2<f32>,
    orm: vec2<f32>,
};

struct RepairResult {
    patch_val: f32,
    seal_val: f32,
};

fn affine3_to_square(affine: mat3x4<f32>) -> mat4x4<f32> {
    return transpose(mat4x4<f32>(
        affine[0],
        affine[1],
        affine[2],
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    ));
}

fn mat2x4_f32_to_mat3x3_unpack(a: mat2x4<f32>, b: f32) -> mat3x3<f32> {
    return mat3x3<f32>(
        a[0].xyz,
        vec3<f32>(a[0].w, a[1].xy),
        vec3<f32>(a[1].zw, b),
    );
}

fn fall(low: f32, high: f32, x: f32) -> f32 {
    return 1.0 - smoothstep(low, high, x);
}

fn sample_noise(coord: vec2<f32>) -> vec4<f32> {
    return textureSample(rand_tex, tile_sampler, coord / 128.0);
}

// Match Three.js TextureLoader (flipY = true) on unflipped Bevy WebP images:
// sampling at (u, 1.0 - v) reads the exact same texel and preserves +v upward gradient.
fn read_layer(
    base_tex: texture_2d<f32>,
    norm_tex: texture_2d<f32>,
    orm_tex: texture_2d<f32>,
    uv: vec2<f32>,
    strength: f32,
) -> Layer {
    let tuv = vec2<f32>(uv.x, 1.0 - uv.y);
    let n = textureSample(norm_tex, tile_sampler, tuv).xyz * 2.0 - 1.0;
    let base = textureSample(base_tex, tile_sampler, tuv).rgb;
    let orm = textureSample(orm_tex, tile_sampler, tuv).rg;
    return Layer(
        base,
        (n.xy / max(n.z, 0.42)) * strength,
        orm,
    );
}

fn blend_layer(first: Layer, second: Layer, weight: f32) -> Layer {
    return Layer(
        mix(first.base, second.base, weight),
        mix(first.slope, second.slope, weight),
        mix(first.orm, second.orm, weight),
    );
}

fn sd_box(p: f32, q: f32, w: f32, h: f32) -> f32 {
    return max(abs(p) - w, abs(q) - h);
}

// Square-cut, tar-sealed repairs + the two film excavations (forestry gate & crest).
fn repairs(d: f32, s: f32, warp: vec4<f32>, grain: vec4<f32>) -> RepairResult {
    let v = s - 2500.0;
    let row = floor(v / 12.53);
    let a = textureSampleLevel(rand_tex, tile_sampler, vec2<f32>(row + 0.5, 7.5) / 128.0, 0.0);
    let b = textureSampleLevel(rand_tex, tile_sampler, vec2<f32>(row + 0.5, 83.5) / 128.0, 0.0);
    let y = v - row * 12.53 - 3.0 - a.x * 6.24;
    let x = d - (a.y - 0.5) * 3.1 + y * (a.z - 0.5) * 0.097;
    let random_box = sd_box(x, y, b.r * 0.62 + 0.32, b.g * 1.98 + 0.48);

    let uu = d + 1.06 - (v - 93.0) * 0.069;
    let ff = v - 93.24 + d * 0.086;
    let gate = min(sd_box(uu, ff, 0.704, 1.42), sd_box(uu + 0.49, ff - 0.89, 0.451, 0.838));

    let ww = d - 0.96 + (v - 1149.0) * 0.084;
    let zz = v - 1148.82 - d * 0.122;
    let trench = min(sd_box(ww, zz, 0.55, 1.99), sd_box(ww - 0.602, zz + 0.45, 0.406, 0.89));

    let mask = max(fall(3.5, 4.0, abs(v - 93.0)), fall(3.5, 4.0, abs(v - 1149.0)));
    let delta = (warp.r - 0.5) * 0.083 + (grain.x - 0.5) * 0.068;
    let sd = mix(random_box, min(gate, trench), mask) + delta;
    let coverage = mix(smoothstep(0.33, 0.49, b.b), 0.96, mask);
    let wear = fall(0.43, 0.8, grain.z) * 0.57 + 0.43;

    let patch_val = fall(-0.022, 0.023, sd) * coverage * mix(1.0, wear, fall(0.0, 0.22, abs(sd)));
    let seal_val = fall(0.007, 0.071, abs(sd)) * coverage * wear;
    return RepairResult(patch_val, seal_val);
}

// Small concentric rain impact ripples on standing water.
fn ripples(p: vec2<f32>, t: f32) -> vec2<f32> {
    let cell = p * 4.1;
    let seed = textureSampleLevel(rand_tex, tile_sampler, (floor(cell) + 0.5) / 128.0, 0.0);
    let age = fract(t * (seed.a + 1.54) + seed.z);
    let rel = fract(cell) - 0.5 + (seed.xy - 0.5) * 0.23;
    let radius = length(rel);
    let ring = radius - age * 0.365;
    let pulse = fall(0.015, 0.13, abs(ring)) * sin(ring * 55.0);
    return rel * pulse * (1.0 - age) * 0.26;
}

// Trough cut by earlier competitors across either unbound hairpin shoulder.
fn loose_track(d_abs: f32, s: f32, noise_val: f32) -> f32 {
    let ds = min(abs(s - u.stage_info.x), abs(s - u.stage_info.y));
    let t1 = ds / 11.5;
    let t2 = (ds - 26.0) / 13.0;
    let centre = exp(-(t1 * t1)) * 2.06 - exp(-(t2 * t2)) * 0.68;
    let offset = d_abs + noise_val * 0.105 - centre;
    return fall(0.051, 0.265, abs(abs(offset) - 0.757));
}

// Exact forestMist height-based valley fog from reference/game/src/view/mist.ts.
fn apply_forest_mist(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let mist_uv = (world_pos.xz - u.mist_bounds.xy) * u.mist_bounds.zw;
    let profile = textureSampleLevel(mist_tex, clamp_sampler, mist_uv, 0.0);
    let level = profile.r * 25.5 - 12.8;
    let height = world_pos.y - level;
    let low = (1.0 - smoothstep(-0.8, 3.4, height)) * (profile.g * 0.0045 + 0.0013);
    let high = (1.0 - smoothstep(1.2, 13.0, height)) * (profile.b * 0.0022 + 0.00145);
    let view_pos = (view.view_from_world * vec4<f32>(world_pos, 1.0)).xyz;
    let dist = length(view_pos);
    let density = low + high + 0.0123;
    let opt = max(dist - 1.8, 0.0) * density;
    let optical_depth = opt * opt;
    let veil = 1.0 - exp(-optical_depth) * (1.0 - smoothstep(89.0, 114.0, dist));
    let tint = u.sky_color.rgb * (smoothstep(1.0, 18.0, height) * 0.14 + 0.96);
    return mix(color, tint, clamp(veil * u.sky_color.a, 0.0, 1.0));
}

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    let world_from_local = affine3_to_square(mesh[in.instance_index].world_from_local);
    let world_pos4 = world_from_local * vec4<f32>(in.position, 1.0);
    let normal_mat = mat2x4_f32_to_mat3x3_unpack(
        mesh[in.instance_index].local_from_world_transpose_a,
        mesh[in.instance_index].local_from_world_transpose_b,
    );
    var out: VertexOutput;
    out.clip_position = view.clip_from_world * world_pos4;
    out.world_position = world_pos4.xyz;
    out.world_normal = normalize(normal_mat * in.normal);
    out.survey = in.survey;
    out.contact = in.contact;
    out.soil = in.soil;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let is_road = u.stage_info.w > 0.5;
    let d = in.survey.x;
    let s = in.survey.y;
    let z = in.survey.z;
    let yaw = in.survey.w;
    let a = abs(d);
    let field = in.contact;
    let soil = in.soil;
    let rut = soil.x;
    let cut = soil.y;
    let apron = soil.z;
    let p = in.survey.xy;

    let macro_n = sample_noise(p * vec2<f32>(0.53, 0.157));
    let warp = sample_noise(p * vec2<f32>(1.76, 1.31));
    let grain = sample_noise(p * vec2<f32>(10.8, 11.4));
    let micro = sample_noise(p * vec2<f32>(38.6, 42.1));

    let grit = (grain.y - 0.5) * 0.163 + (micro.r - 0.5) * 0.083;
    let debris = (warp.x - 0.5) * 0.186 + grit;

    // Domain distortion breaks up the 2 m tile without swimming or rotating normals.
    let uv = p * 0.5 + macro_n.gb * 0.34 + warp.gb * 0.038;
    let stone = read_layer(gravel_base, gravel_normal, gravel_orm, uv, 0.52);

    var gravel: f32 = 1.0;
    if (is_road) {
        gravel = max(
            smoothstep(-0.073, 0.091, z + debris + (field.b - 0.5) * 0.075),
            smoothstep(0.55, 0.93, grain.w + micro.x * 0.29) * smoothstep(-0.39, -0.05, z) * 0.58,
        );
    }
    let paved = 1.0 - gravel;
    let wash = max(cut * fall(3.56, 4.86, a), apron);

    // Closed logging spur diagonal tyre lines.
    let spur = d + 6.58 + (s - u.stage_info.z) * 0.39 + debris;
    let track = fall(0.06, 0.292, abs(abs(spur) - 0.755)) * apron;
    let loose = max(loose_track(a, s, warp.b - 0.5) * cut, track) * gravel;
    let silt = wash * gravel * smoothstep(0.19, 0.76, (macro_n.r + warp.g) * 0.57);
    let ditch = fall(0.083, 0.34, abs(a - 4.13 + debris * 0.63))
        * (1.0 - wash) * smoothstep(3.2, 3.45, a);
    let rill = fall(0.046, 0.19, abs(z - 0.235 + debris * 0.48)) * (1.0 - wash);
    let run_drain = fall(0.075, 0.34, abs(warp.r - 0.5 + grit))
        * smoothstep(0.63, 0.84, macro_n.b)
        * smoothstep(0.14, 0.31, z)
        * fall(4.03, 4.19, a);
    let drain = max(max(ditch, rill), run_drain * (1.0 - wash));

    var moss: f32 = 0.0;
    if (!is_road) {
        moss = smoothstep(3.25, 3.72, a + debris + (warp.a - 0.5) * 0.29)
            * smoothstep(3.2, 3.45, a)
            * (1.0 - wash)
            * (1.0 - drain);
    }

    // Both branches execute under uniform control flow (u.stage_info.w is uniform).
    var layer: Layer;
    if (is_road) {
        let asphalt = read_layer(primary_base, primary_normal, primary_orm, uv, 0.25);
        layer = blend_layer(asphalt, stone, gravel);
    } else {
        let mud_mask = smoothstep(0.04, 0.9, field.w + grit * 0.8) * smoothstep(3.2, 3.51, a);
        let mud_layer = read_layer(primary_base, primary_normal, primary_orm, uv, 0.48);
        let verge_layer = read_layer(verge_base, verge_normal, verge_orm, uv, 0.44);
        layer = blend_layer(blend_layer(stone, mud_layer, mud_mask), verge_layer, moss);
    }

    var patch_val: f32 = 0.0;
    var seal_val: f32 = 0.0;
    if (is_road) {
        let rep = repairs(d, s, warp, grain);
        patch_val = rep.patch_val;
        seal_val = rep.seal_val;
    }

    // Faded thermal fractures in the oldest aggregate (compute fwidth unconditionally).
    let ridge = (warp.g - 0.5) + (grain.a - 0.5) * 0.088 + grit * 0.13;
    let aa = max(fwidth(ridge), 0.017);
    var crack: f32 = 0.0;
    if (is_road) {
        crack = max(1.0 - abs(ridge) / aa, 0.0) * (0.017 / aa)
            * smoothstep(0.38, 0.70, warp.a) * (1.0 - patch_val) * paved;
    }

    let scab = fall(0.012, 0.14, abs(z + debris));
    let repair = patch_val * paved;
    let tar = seal_val * paved;
    let wear = repair * 0.48 + tar * 0.25 + crack * 0.62 + scab * 0.32;
    let gutter = drain * smoothstep(0.4, 0.74, warp.w + macro_n.y * 0.35);

    // Water film shared between beauty pass and road diagnostic pass.
    let channels = sample_noise(vec2<f32>(d * 9.7 + warp.x * 0.86, s * 0.91));
    let trough = field.r
        + (macro_n.r - 0.5) * 0.29
        + (warp.g - 0.5) * 0.21
        + (channels.x - 0.5) * 0.16
        + grit * 0.52
        - repair * 0.17
        + crack * 0.11
        + rut * 0.096
        + loose * 0.27;
    let puddle = smoothstep(0.08, 0.84, field.g + grit + (warp.b - 0.5) * 0.16);
    let fines = warp.b * 0.42 + grain.a * 0.34 + macro_n.b * 0.31 + track * 0.19;
    let sheen = smoothstep(0.32, 0.78, fines) * apron * gravel;
    let pooled = max(max(max(smoothstep(0.55, 0.735, trough) * paved, puddle), gutter * 0.68), sheen);
    let water = clamp(max(trough * 0.78 + 0.11 + pooled * 0.29, puddle), 0.0, 1.0);

    let rough = layer.orm.g * 0.24 + 0.146
        - water * 0.162
        + repair * 0.168
        - tar * 0.071
        + gravel * 0.255
        + moss * 0.18
        + grit * 0.245
        - loose * 0.18;
    let roughness = clamp(mix(rough, 0.058, pooled), 0.041, 0.79);

    // Perturbed world normal (tangent frame from road yaw & surface normal).
    let road_n = normalize(in.world_normal);
    let right = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    let forward = normalize(cross(road_n, right));
    let lateral = cross(forward, road_n);
    let fine = layer.slope * mix(0.81, 0.084, pooled) + (grain.zw - 0.5) * 0.009;
    var ripple = vec2<f32>(0.0);
    if (is_road) {
        ripple = ripples(p, u.params.x) * pooled;
    }
    let tilt = fine + ripple + (channels.yz - 0.5) * vec2<f32>(0.012, 0.006);
    let n = normalize(road_n + lateral * tilt.x + forward * tilt.y);

    // Overcast dielectric BRDF with planar reflection reprojection.
    let eye = view.world_position - in.world_position;
    let v_dir = normalize(eye);
    let cosine = clamp(dot(v_dir, n), 0.0, 1.0);
    let omc = 1.0 - cosine;
    let grazing = omc * omc * omc * omc * omc;
    let fresnel = mix(0.021, 1.0 - roughness * 0.82, grazing);
    let glossy = (1.0 - roughness * 0.94) * max(1.0 - gravel * 0.65, pooled);

    let ray = reflect(-v_dir, n);
    let q = u.projector * vec4<f32>(in.world_position + ray * 19.0, 1.0);
    let projected = (q.xy / max(q.w, 0.01)) * vec2<f32>(0.5, -0.5) + 0.5;
    let blur = clamp(roughness * 10.6 + u.params.w + 0.06, 0.0, 5.8);
    let reflected = textureSampleLevel(
        mirror_tex,
        clamp_sampler,
        clamp(projected, vec2<f32>(0.005), vec2<f32>(0.995)),
        blur,
    ).rgb;

    let rim = clamp(dot(road_n, right) * sign(d) * 7.6, -0.52, 0.52) * rut;
    let polish = pooled * 0.23 + rim * 0.69 + 1.0;
    let radiance = smoothstep(0.031, 0.514, reflected.g) * 2.08 + 0.34;
    let reflection = reflected * radiance * (fresnel * glossy) * polish;

    let diffuse = layer.base * vec3<f32>(0.92, 0.946, 0.967)
        * mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.856, 0.74), gravel * (1.0 - moss));
    let stones = diffuse * mix(vec3<f32>(1.0), vec3<f32>(0.79, 0.595, 0.46), silt);
    let albedo = stones
        * max(1.0 - wear, 0.23)
        * (1.0 - water * 0.44)
        * (1.0 - drain * 0.59)
        * (1.0 - rut * 0.28)
        * (1.0 - loose * 0.52);

    let tonality = (macro_n.y - 0.5) * 0.61 + (warp.x - 0.5) * 0.56 + grit * 1.4 + 1.0;
    let irradiance = (dot(n, vec3<f32>(-0.436, 0.873, -0.218)) * 0.38 + 0.61)
        * (layer.orm.r * 0.5 + 0.5)
        * (soil.a * 2.0);
    let shaded = albedo * tonality * irradiance * (1.0 - fresnel * 0.63);

    // Dynamic chassis & four-tyre contact shadow.
    let delta = in.world_position.xz - u.car.xy;
    let dx = abs(dot(delta, u.car.zw));
    let dz = abs(dot(delta, vec2<f32>(u.car.w, -u.car.z)));
    let chassis = fall(0.48, 1.37, dx) * fall(1.13, 2.48, dz);
    let tyre = fall(0.06, 0.245, abs(dx - 0.74)) * fall(0.09, 0.39, abs(dz - 1.22));
    let shadow = 1.0 - min((chassis * 0.73 + tyre * 0.38) * u.params.z, 0.95);
    let beauty = (shaded + reflection) * shadow;

    // Road water-film diagnostic pass:
    //   u.params.y == 1.0 -> Game `pass == 'road'` (pavement-material.ts:252-255)
    //   u.params.y >= 1.5 -> Film Beat 6b `filmMeter` (reference/src/film.cpp:17-21)
    let level_mask = water * water * 1.48 + pooled * 0.29;
    let cyan = vec3<f32>(0.002, 0.018, 0.026) + vec3<f32>(0.002, 0.83, 1.51) * level_mask;
    let debug_weight = max(max(max(paved, puddle), drain * 0.75), sheen);
    let game_debug = mix(beauty * 0.22, cyan + beauty * 0.14, debug_weight);

    let luma_b = dot(beauty, vec3<f32>(0.2126, 0.7152, 0.0722));
    let mirror_m = clamp(luma_b * 1.31, 0.0, 1.0);
    let film_val = clamp(water * 1.05 + pooled * 0.35 + drain * 0.25, 0.0, 1.0);
    let puddle_m = smoothstep(0.49, 0.985, film_val);
    let tint_m = mix(
        vec3<f32>(0.005, 0.032, 0.054),
        vec3<f32>(0.117, 0.887, 1.16),
        puddle_m * puddle_m,
    );
    let mapped_m = tint_m * (0.54 + 0.87 * mirror_m)
        + vec3<f32>(0.031, 0.184, 0.227) * (mirror_m * film_val);
    let film_meter_debug = mix(beauty, mapped_m, smoothstep(0.0, 0.28, film_val) * 0.972);

    var un_fogged = beauty;
    if (u.params.y > 1.5) {
        un_fogged = mix(beauty, film_meter_debug, clamp(u.params.y - 1.0, 0.0, 1.0));
    } else if (u.params.y > 0.001) {
        un_fogged = mix(beauty, game_debug, clamp(u.params.y, 0.0, 1.0));
    }

    let final_rgb = apply_forest_mist(un_fogged, in.world_position);
    return vec4<f32>(final_rgb, 1.0);
}
