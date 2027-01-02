// Wetline — Wet Optics Post-Processing, StandardMaterial forestMist & AgX Tone Mapping Shader
// (Bevy 0.20.1 / wgpu 30 pure WGSL)
// 1:1 port of reference/game/src/view/{wet-optics,mist}.ts + Three.js r188 AgXToneMapping.
//
// Pipeline passes (all using vs_fullscreen + 6 fragment entry points):
//   0. fs_std_mist_msaa / fs_std_mist_single: exact forestMist on opaque/alpha-mask StandardMaterial pixels
//   1. fs_extract: sceneTarget (W x H)        -> tight (ceil(W/4) x ceil(H/4))
//   2. fs_spread:  tight (ceil(W/4))          -> wide  (ceil(W/12) x ceil(H/12))
//   3. fs_combine: tight + wide               -> veil  (ceil(W/4) x ceil(H/4))
//   4. fs_display: sceneTarget + veil         -> output target (AgX, raw normals, or linear HDR bypass)

struct WetOpticsParams {
    // (1.0 / budget_width, 1.0 / budget_height)
    pixel_size: vec2<f32>,
    // 1.0 for 'regular' and 'orbit', 0.0 for diagnostic passes
    effects: f32,
    // 1.0 for 'normals' pass (bypasses AgX + exposure), 0.0 otherwise
    normals: f32,
    // Three.js renderer.toneMappingExposure = 1.36
    exposure: f32,
    // 0u when rendering into an *Srgb target (hardware sRGB encode); 1u for linear Unorm target
    encode_srgb: u32,
    // 1u when FilmRenderOverride::bypass_wet_optics_tonemap is active (raw scene-linear HDR passthrough)
    bypass_tonemap: u32,
    _pad1: u32,
};

struct StandardMistParams {
    world_from_clip: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
    // (x0, z0, 1.0 / (w * step), 1.0 / (h * step))
    mist_bounds: vec4<f32>,
    // (sky_linear.r, sky_linear.g, sky_linear.b, mist_enabled)
    sky_color: vec4<f32>,
    // (msaa_samples, 0, 0, 0)
    optics_meta: vec4<u32>,
};

@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> u: WetOpticsParams;

// Optional bindings referenced ONLY by fs_std_mist_msaa / fs_std_mist_single:
@group(0) @binding(4) var scene_depth_msaa: texture_multisampled_2d<f32>;
@group(0) @binding(5) var prepass_depth_msaa: texture_multisampled_2d<f32>;
@group(0) @binding(6) var mist_lut_tex: texture_2d<f32>;
@group(0) @binding(7) var<uniform> mist_u: StandardMistParams;
@group(0) @binding(8) var scene_depth_single: texture_2d<f32>;
@group(0) @binding(9) var prepass_depth_single: texture_2d<f32>;

struct FullscreenVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_index: u32) -> FullscreenVertexOutput {
    let uv = vec2<f32>(
        f32(vertex_index & 2u),
        f32((vertex_index << 1u) & 2u),
    );
    var out: FullscreenVertexOutput;
    out.position = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    out.uv = uv;
    return out;
}

fn luma(v: vec3<f32>) -> f32 {
    return dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn threshold_sample(v: vec3<f32>) -> vec3<f32> {
    let peak = max(v.r, max(v.g, v.b)) * 0.66;
    let light = max(luma(v), peak);
    return v * smoothstep(0.274, 0.64, light) / (light * 0.46 + 1.0);
}

fn gather_raw(tex: texture_2d<f32>, uv: vec2<f32>, delta: vec2<f32>) -> vec3<f32> {
    let t0 = textureSample(tex, linear_sampler, uv + delta * vec2<f32>(-1.0, -1.0)).rgb;
    let t1 = textureSample(tex, linear_sampler, uv + delta * vec2<f32>(-1.0,  1.0)).rgb;
    let t2 = textureSample(tex, linear_sampler, uv + delta * vec2<f32>( 1.0, -1.0)).rgb;
    let t3 = textureSample(tex, linear_sampler, uv + delta * vec2<f32>( 1.0,  1.0)).rgb;
    return (t0 + t1 + t2 + t3) * 0.25;
}

// Pass 1: Soft-threshold highlight extraction (inside 4-tap bilinear gather).
@fragment
fn fs_extract(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let delta = u.pixel_size;
    let t0 = threshold_sample(textureSample(tex_a, linear_sampler, in.uv + delta * vec2<f32>(-1.0, -1.0)).rgb);
    let t1 = threshold_sample(textureSample(tex_a, linear_sampler, in.uv + delta * vec2<f32>(-1.0,  1.0)).rgb);
    let t2 = threshold_sample(textureSample(tex_a, linear_sampler, in.uv + delta * vec2<f32>( 1.0, -1.0)).rgb);
    let t3 = threshold_sample(textureSample(tex_a, linear_sampler, in.uv + delta * vec2<f32>( 1.0,  1.0)).rgb);
    return vec4<f32>((t0 + t1 + t2 + t3) * 0.25, 1.0);
}

// Pass 2: Wide scatter (inner = pixel * 4.0, delta = inner * 1.25 = pixel * 5.0).
@fragment
fn fs_spread(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let delta = u.pixel_size * 5.0;
    return vec4<f32>(gather_raw(tex_a, in.uv, delta), 1.0);
}

// Pass 3: Diffusion veil combine (tight inner * 0.875 + tight centre + wide * 11.5).
@fragment
fn fs_combine(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let c0 = gather_raw(tex_a, in.uv, u.pixel_size * 3.5) * 0.55;
    let c1 = textureSample(tex_a, linear_sampler, in.uv).rgb * 0.12;
    let c2 = gather_raw(tex_b, in.uv, u.pixel_size * 11.5) * 0.33;
    return vec4<f32>(c0 + c1 + c2, 1.0);
}

// Exact Three.js r188 AgXToneMapping (column-major WGSL matrices).
const LINEAR_SRGB_TO_LINEAR_REC2020 = mat3x3<f32>(
    vec3<f32>(0.6274039, 0.0690973, 0.0163914),
    vec3<f32>(0.3292830, 0.9195404, 0.0880133),
    vec3<f32>(0.0433131, 0.0113623, 0.8955953),
);

const LINEAR_REC2020_TO_LINEAR_SRGB = mat3x3<f32>(
    vec3<f32>( 1.6604910, -0.1245505, -0.0181508),
    vec3<f32>(-0.5876411,  1.1328999, -0.1005789),
    vec3<f32>(-0.0728499, -0.0083494,  1.1187297),
);

const AGX_INSET_MATRIX = mat3x3<f32>(
    vec3<f32>(0.856627153315983,   0.137318972929847,  0.11189821299995),
    vec3<f32>(0.0951212405381588,  0.761241990602591,  0.0767994186031903),
    vec3<f32>(0.0482516061458583,  0.101439036467562,  0.811302368396859),
);

const AGX_OUTSET_MATRIX = mat3x3<f32>(
    vec3<f32>( 1.1271005818144368,  -0.1413297634984383,  -0.14132976349843826),
    vec3<f32>(-0.11060664309660323,  1.157823702216272,   -0.11060664309660294),
    vec3<f32>(-0.016493938717834573,-0.016493938717834257, 1.2519364065950405),
);

const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agx_tone_mapping(color_in: vec3<f32>, exposure: f32) -> vec3<f32> {
    var color = color_in * exposure;
    color = LINEAR_SRGB_TO_LINEAR_REC2020 * color;
    color = AGX_INSET_MATRIX * color;
    color = max(color, vec3<f32>(1e-10));
    color = log2(color);
    color = (color - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
    color = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    color = agx_default_contrast_approx(color);
    color = AGX_OUTSET_MATRIX * color;
    color = pow(max(vec3<f32>(0.0), color), vec3<f32>(2.2));
    color = LINEAR_REC2020_TO_LINEAR_SRGB * color;
    return clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b),
    );
}

// Pass 0 (MSAA / Single-sample): Apply exact `forestMist` to opaque/alpha-mask `StandardMaterial`
// pixels only (identified where `prepass_depth > 0` matches `scene_depth`), without double-fogging
// PavementMaterial or FoliageMistMaterial.
fn eval_std_mist(uv: vec2<f32>, d_scene: f32) -> vec4<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, d_scene, 1.0);
    let wh = mist_u.world_from_clip * ndc;
    let vh = mist_u.view_from_clip * ndc;
    let world_pos = wh.xyz / max(abs(wh.w), 1e-6) * select(-1.0, 1.0, wh.w >= 0.0);
    let view_pos = vh.xyz / max(abs(vh.w), 1e-6) * select(-1.0, 1.0, vh.w >= 0.0);
    let mist_uv = (world_pos.xz - mist_u.mist_bounds.xy) * mist_u.mist_bounds.zw;
    let profile = textureSampleLevel(mist_lut_tex, linear_sampler, mist_uv, 0.0);
    let level = profile.r * 25.5 - 12.8;
    let height = world_pos.y - level;
    let low = (1.0 - smoothstep(-0.8, 3.4, height)) * (profile.g * 0.0045 + 0.0013);
    let high = (1.0 - smoothstep(1.2, 13.0, height)) * (profile.b * 0.0022 + 0.00145);
    let dist = length(view_pos);
    let density = low + high + 0.0123;
    let opt = max(dist - 1.8, 0.0) * density;
    let optical_depth = opt * opt;
    let veil = 1.0 - exp(-optical_depth) * (1.0 - smoothstep(89.0, 114.0, dist));
    let tint = mist_u.sky_color.rgb * (smoothstep(1.0, 18.0, height) * 0.14 + 0.96);
    return vec4<f32>(tint, clamp(veil * mist_u.sky_color.a, 0.0, 1.0));
}

@fragment
fn fs_std_mist_msaa(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let base = textureSample(tex_a, linear_sampler, in.uv);
    if (mist_u.sky_color.a < 0.001) {
        return base;
    }
    let coord = vec2<i32>(in.position.xy);
    let n_samples = i32(clamp(mist_u.optics_meta.x, 1u, 8u));
    var accum_veil = 0.0;
    var accum_tint = vec3<f32>(0.0);
    var hits = 0.0;
    for (var s: i32 = 0; s < n_samples; s = s + 1) {
        let d_scene = textureLoad(scene_depth_msaa, coord, s).r;
        let d_std = textureLoad(prepass_depth_msaa, coord, s).r;
        if (d_std > 1e-6 && abs(d_scene - d_std) <= 2e-5) {
            let res = eval_std_mist(in.uv, d_scene);
            accum_tint += res.rgb;
            accum_veil += res.a;
            hits += 1.0;
        }
    }
    if (hits <= 0.0) {
        return base;
    }
    let avg_tint = accum_tint / hits;
    let eff_veil = accum_veil / f32(n_samples);
    return vec4<f32>(mix(base.rgb, avg_tint, eff_veil), base.a);
}

@fragment
fn fs_std_mist_single(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let base = textureSample(tex_a, linear_sampler, in.uv);
    if (mist_u.sky_color.a < 0.001) {
        return base;
    }
    let coord = vec2<i32>(in.position.xy);
    let d_scene = textureLoad(scene_depth_single, coord, 0).r;
    let d_std = textureLoad(prepass_depth_single, coord, 0).r;
    if (d_std > 1e-6 && abs(d_scene - d_std) <= 2e-5) {
        let res = eval_std_mist(in.uv, d_scene);
        return vec4<f32>(mix(base.rgb, res.rgb, res.a), base.a);
    }
    return base;
}

// Pass 4: Final grade, bloom veil composite, vignette, AgX tone mapping
// (bypassed for normals OR FilmRenderOverride::bypass_wet_optics_tonemap).
@fragment
fn fs_display(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let base = textureSample(tex_a, linear_sampler, in.uv).rgb;
    if (u.bypass_tonemap != 0u) {
        return vec4<f32>(base, 1.0);
    }
    let bloom = textureSample(tex_b, linear_sampler, in.uv).rgb;
    let y = luma(base);

    // Toe contrast, cool-to-warm luminance tint, bloom veil, and radial lens vignette.
    let toe = smoothstep(0.0, 0.082, y) * 0.29 + 0.71;
    let tint = mix(
        vec3<f32>(0.968, 1.013, 1.046),
        vec3<f32>(1.018, 1.015, 0.998),
        smoothstep(0.015, 0.47, y),
    );
    let edge = in.uv - vec2<f32>(0.5);
    let lens = 1.0 - dot(edge, edge) * 0.23;
    let grade = (base * toe * tint + bloom * 0.157) * lens;
    let image = mix(base, grade, u.effects);

    // Normals pass encodes linear RGB data directly without AgX or exposure scaling.
    let colour = agx_tone_mapping(image, u.exposure);
    let vector = clamp(image, vec3<f32>(0.0), vec3<f32>(1.0));
    var out_rgb = mix(colour, vector, u.normals);

    if (u.encode_srgb != 0u) {
        out_rgb = linear_to_srgb(out_rgb);
    }
    return vec4<f32>(out_rgb, 1.0);
}
