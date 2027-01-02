// Wetline — Windscreen Droplet Lens Refraction, Trails, Arcs & Mask Shader (Bevy 0.20.1 / wgpu 30 pure WGSL)
// 1:1 port of reference/game/src/view/drop-lenses.ts.
//
// Rendered in Bevy's Transmissive3d pass (Material::reads_view_transmission_texture() == true),
// so Bevy binds the resolved opaque+alphamask linear HDR scene at @group(0) @binding(24..25)
// BEFORE WetOptics bloom/AgX, ensuring droplets never refract their own bloom glow.
//
// Instanced mesh: 2x2 unit quad (uv in [0,1]^2) drawn with (rainSlots + SILT) * 2 instances
// (instance_id passed via vertex_index / 4u or Bevy custom instancing — here we support
//  a single mesh with 4 * SLOTS * 2 vertices or GPU instanced draw using @builtin(instance_index)
//  with mesh_instance_index passed in uniform, because Bevy's @builtin(instance_index) indexes
//  mesh[] for the entity transform; see docs/rendering_spec.md for exact draw setup!).
//
// Bind groups:
//   @group(0) @binding(0)  View (uniform)
//   @group(0) @binding(24) view_transmission_texture (texture_2d<f32>)
//   @group(0) @binding(25) view_transmission_sampler (sampler)
//   @group(2) @binding(0)  mesh: array<Mesh> (storage, read)
//   @group(3) @binding(0)  DropletLensUniform (uniform)
//   @group(3) @binding(1)  state_tex: texture_2d<f32> (128 x 360 Rgba32Float active ping-pong page)

const WIDTH: i32 = 128;
const ROWS: i32 = 120;
const SILT: f32 = 1024.0;
const RAIN: f32 = 14336.0;
const PI_2: f32 = 6.283185307179586;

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

struct DropletLensUniform {
    // (mask [0|1], low_quality [0|1], rain_slots [8192|12288|14336], film_mode [0|1])
    params: vec4<f32>,
    // (wiper_angle_rad, blade_side [-1|1], blade_speed_norm [0..1], mud_silt [0..1])
    blade_info: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(24) var view_transmission_texture: texture_2d<f32>;
@group(0) @binding(25) var view_transmission_sampler: sampler;
@group(2) @binding(0) var<storage, read> mesh: array<Mesh>;

@group(3) @binding(0) var<uniform> u: DropletLensUniform;
@group(3) @binding(1) var state_tex: texture_2d<f32>;

struct VertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    // uv: quad coordinates in [0, 1]^2 (matches PlaneGeometry(2,2) uv)
    @location(1) uv: vec2<f32>,
    // stamp_index: 0 .. (rainSlots + SILT) * 2 - 1 packed per quad in vertex buffer
    // (avoids clashing with Bevy's entity @builtin(instance_index) used to index mesh[])
    @location(2) stamp_index: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    // View-space position on the windscreen plane
    @location(0) view_position: vec3<f32>,
    // (local_x, local_y, leg_or_sagitta, kind: 0=free cap, 1=trail, 2=swept arc, 3=blade cap)
    @location(1) stamp: vec4<f32>,
    // (axis.x, axis.y, opacity, soil)
    @location(2) surface: vec4<f32>,
    // (seed, phase)
    @location(3) variation: vec2<f32>,
    // Basis columns of modelViewMatrix needed for Snell refraction in fragment stage
    @location(4) mv_col0: vec3<f32>,
    @location(5) mv_col1: vec3<f32>,
    @location(6) mv_col2: vec3<f32>,
};

fn affine3_to_square(affine: mat3x4<f32>) -> mat4x4<f32> {
    return transpose(mat4x4<f32>(
        affine[0],
        affine[1],
        affine[2],
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    ));
}

fn tsl_hash(seed: f32) -> f32 {
    let state: u32 = u32(max(seed, 0.0)) * 747796405u + 2891336453u;
    let word: u32 = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32((word >> 22u) ^ word) * (1.0 / 4294967295.0);
}

fn glsl_mod(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

fn tangent_vec(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.y, -v.x);
}

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    let rain_slots = u.params.z;
    let low = u.params.y;
    let count = rain_slots + SILT;

    var axis = vec2<f32>(1.0, 0.0);
    var centre = vec2<f32>(0.0);
    var offset = vec2<f32>(0.0);
    var opacity: f32 = 0.0;
    var stamp = vec4<f32>(0.0);
    var soil: f32 = 0.0;
    var seed: f32 = 0.5;
    var phase: f32 = 0.0;
    var p_local = vec2<f32>(0.0);

    if (in.stamp_index == 0xFFFFFFFEu) {
        // Dedicated full-windscreen polar wiper blade smear & lip wave quad (kind = 4.0).
        let pane_h: f32 = 0.8330216;
        let py = in.uv.y * (pane_h - 0.024) + 0.012;
        let half_w = 0.745 - 0.075 * (py / pane_h) - 0.012;
        let px = (in.uv.x * 2.0 - 1.0) * half_w - 0.075;
        p_local = vec2<f32>(px, py);
        opacity = 1.0;
        soil = u.blade_info.w;
        stamp = vec4<f32>(px, py, 0.0, 4.0);
    } else {
        let index = f32(in.stamp_index);
        let slot = glsl_mod(index, count);
        let id_f = select(slot + RAIN - rain_slots, slot, slot < rain_slots);
        let id = i32(id_f);
        let ribbon = index < count;

        let texel = vec2<i32>(id % WIDTH, id / WIDTH);
        let a = textureLoad(state_tex, texel, 0);
        let b = textureLoad(state_tex, texel + vec2<i32>(0, ROWS), 0);
        let c = textureLoad(state_tex, texel + vec2<i32>(0, ROWS * 2), 0);

        let attached = a.z < 0.0;
        soil = a.w;
        let dirty = soil > 0.1;
        seed = c.w;
        phase = tsl_hash(id_f + 5531.0) * PI_2;
        let spread = in.uv * 2.0 - 1.0;
        opacity = smoothstep(0.0, 0.31, b.z);

        if (b.z > 0.0 && index < count * 2.0) {
            if (ribbon) {
                if (attached) {
                    // Swept arc parameterised by chord and sagitta in moving tangent frame.
                    let amt = c.y - c.x;
                    let half_a = abs(amt) * 0.5;
                    let mid = c.x + amt * 0.5;
                    let wear = sin(b.x * 345.0) * 0.19 + seed * 0.44 + 0.46;
                    let width = abs(a.z) * wear * select(0.49, 0.69, dirty) + 0.00082;
                    let sag = b.x * (1.0 - cos(half_a));
                    let y = spread.y * (width * 1.5 + sag * 0.5) + sag * 0.5;
                    axis = vec2<f32>(cos(mid), -sin(mid));
                    centre = vec2<f32>(sin(mid), cos(mid)) * (b.x * cos(half_a));
                    offset = vec2<f32>(spread.x * b.x * sin(half_a), y);
                    stamp = vec4<f32>(spread.x, y / width, sag / width, 2.0);
                    opacity *= select(0.028, 0.62, dirty) * wear * exp(c.z * -0.32);
                    if (!dirty && (seed < 0.81 || low > 0.5)) {
                        opacity = 0.0;
                    }
                } else {
                    // Pinned runnel trail behind moving free bead.
                    let delta = a.xy - c.xy;
                    let len = max(length(delta), 0.00001);
                    axis = delta / len;
                    centre = mix(a.xy, c.xy, 0.5);
                    let width = a.z * (seed * 0.48 + select(0.26, 0.44, dirty)) + 0.00078;
                    offset = vec2<f32>(spread.x * len * 0.5, spread.y * 2.1 * width);
                    stamp = vec4<f32>(in.uv.x, spread.y * 2.1, len * 68.0, 1.0);
                    opacity *= smoothstep(0.005, 0.026, len) * smoothstep(0.00047, 0.00148, a.z) * 0.84;
                }
            } else {
                // Refracting lens cap (either free bead or riding the wiper lip).
                let r = abs(a.z);
                var radius = r * (seed * 0.64 + 1.47) * select(1.0, 0.53, dirty);
                var smear = vec2<f32>(cos(phase), sin(phase)) * radius * (seed * 0.56 + 0.31);
                if (attached) {
                    let norm = vec2<f32>(sin(a.y), cos(a.y));
                    let leading = sin(b.x * 194.0 + a.y) * 0.0035 + 0.010 + seed * 0.0065
                        + sin(b.x * 52.0 - a.y * 0.65) * 0.0034;
                    centre = norm * b.x + tangent_vec(norm) * b.y * leading;
                    radius = r * 1.19 + 0.00082;
                    smear = tangent_vec(norm) * (seed * 0.008 + 0.002);
                    opacity *= select(0.53, 0.0, b.y == 0.0);
                } else {
                    centre = a.xy;
                    let swept_zone = 1.0 - smoothstep(0.54, 0.71, length(a.xy));
                    let spread_wet = smoothstep(1.2, 3.6, c.z) * select(0.79, 0.0, dirty) + 0.21;
                    radius *= swept_zone * spread_wet + 1.03;
                    smear += b.xy * 0.013;
                    opacity *= smoothstep(0.0, 0.042, c.z);
                }
                axis = smear / max(length(smear), 0.000001);
                let blur = low * 0.00076 + 0.00111;
                let size = sqrt(radius * radius + blur * blur);
                let leg = length(smear) * 0.5 / size;
                let ratio = radius / size;
                opacity *= ratio * ratio;
                offset = spread * vec2<f32>(leg + 1.56, 1.56) * size;
                stamp = vec4<f32>(offset / size, leg, select(0.0, 3.0, attached));
            }
        } else {
            opacity = 0.0;
        }
        p_local = centre + axis * offset.x + vec2<f32>(-axis.y, axis.x) * offset.y;
    }

    let final_xy = select(vec2<f32>(0.0), p_local, opacity > 0.002);
    let local_pos = vec4<f32>(final_xy, 0.0, 1.0);

    let world_from_local = affine3_to_square(mesh[in.instance_index].world_from_local);
    let model_view = view.view_from_world * world_from_local;
    let view_pos = (model_view * local_pos).xyz;

    var out: VertexOutput;
    out.clip_position = view.clip_from_view * vec4<f32>(view_pos, 1.0);
    out.view_position = view_pos;
    out.stamp = stamp;
    out.surface = vec4<f32>(axis, opacity, soil);
    out.variation = vec2<f32>(seed, phase);
    out.mv_col0 = model_view[0].xyz;
    out.mv_col1 = model_view[1].xyz;
    out.mv_col2 = model_view[2].xyz;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let mask = u.params.x;
    let film_mode = u.params.w;
    let kind = in.stamp.w;
    let screen_uv = (in.clip_position.xy - view.viewport.xy) / view.viewport.zw;

    let seed = in.variation.x;
    let phase = in.variation.y;
    let x = in.stamp.x;
    let y = in.stamp.y;
    let leg = in.stamp.z;
    let axis = in.surface.xy;
    let soil = in.surface.w;

    let dirt = smoothstep(0.015, 0.61, soil);
    var coverage = in.surface.z;
    var local = vec2<f32>(x - clamp(x, -leg, leg), y);
    var slope = seed * 0.31 + 0.595;
    var flow = select(0.0, 0.47, abs(kind - 3.0) < 0.5);
    var boundary: f32 = 1.0;

    if (abs(kind - 1.0) < 0.5) {
        // Pinned runnel trail with pinching reservoirs.
        let uu = x * leg + phase;
        local = vec2<f32>(0.0, y + sin(uu * 3.65) * 0.24 + sin(uu * 11.7) * 0.089);
        boundary = sin(uu * 5.1) * 0.23 + sin(uu * 1.35) * 0.21 + 0.82;
        coverage *= smoothstep(0.0, 0.48, x);
        flow = 0.82;
    } else if (abs(kind - 2.0) < 0.5) {
        // Swept wiper arc / slurry streak.
        let normal_y = y - leg * (1.0 - x * x);
        let ripple = sin(x * 13.0 + phase) * 0.075;
        local = vec2<f32>(0.0, normal_y + ripple);
        let grain = sin(normal_y * 14.0 + phase) * 0.21 + 0.72;
        coverage *= (1.0 - smoothstep(0.83, 1.0, abs(x))) * grain;
        slope = 0.22;
    } else {
        // Free or blade-lip droplet cap with organic contour perturbation.
        let grain = sin(local.x * 11.0 + local.y * 6.0 + phase)
            + sin(local.x * 19.0 - local.y * 17.0);
        let bend = sin(phase) * 0.172;
        local.y += bend * (local.x * local.x);
        boundary = clamp(
            local.y * (local.x * local.x * 3.0 - local.y * local.y) * cos(phase) * 0.122
                + grain * dirt * 0.121
                + 1.0,
            0.57,
            1.33,
        );
    }

    // Evaluate fwidth(q) strictly in uniform control flow before any non-uniform early return.
    let q = length(local);
    let softness = clamp(fwidth(q) * 0.53 + 0.12, 0.15, 0.85);

    // Polar wiper blade residue/smear wave & leading rubber lip meniscus (rain.cpp:193-253, 801-815).
    if (abs(kind - 4.0) < 0.5) {
        let px = in.stamp.x;
        let py = in.stamp.y;
        let r = length(vec2<f32>(px, py));
        if (r < 0.095 || r > 0.701) {
            discard;
        }
        let ang = atan2(px, py);
        if (ang < -1.30 || ang > 1.25) {
            discard;
        }
        let blade_ang = u.blade_info.x;
        let blade_side = select(-1.0, 1.0, u.blade_info.y >= 0.0);
        let blade_spd = clamp(u.blade_info.z, 0.0, 1.0);
        let silt = clamp(u.blade_info.w, 0.0, 1.0);

        let cell = (r - 0.095) / ((0.701 - 0.095) / 152.0);
        let lift = 0.5 + 0.5 * sin(cell * 0.42 + 1.3) * cos(cell * 0.19 - 0.7);
        let nick = 0.5 + 0.5 * sin(cell * 1.95 + 0.4) * sin(cell * 0.83 + 2.1);
        let gap_val = clamp(0.13 + 0.64 * lift + 0.61 * nick * nick - 0.21, 0.0, 1.0);
        let wear = 0.17 + 0.23 * (0.5 + 0.5 * sin(cell * 7.13 + 1.9)) + 0.74 * gap_val;

        let behind = (ang - blade_ang) * (-blade_side);
        let ahead = (ang - blade_ang) * blade_side;
        let in_wake = smoothstep(-0.006, 0.024, behind) * exp(-max(behind, 0.0) * 1.15);
        let slow = 0.5 + 0.5 * sin(cell * 0.24 + ang * 3.1);
        let fast = 0.5 + 0.5 * sin(cell * 0.82 + ang * 8.4 + 1.7 * slow);
        let streak = wear * (0.28 + 0.72 * smoothstep(0.22, 0.78, 0.55 * slow + 0.45 * fast));
        let press = clamp(in_wake * streak * (0.35 + 0.65 * blade_spd), 0.0, 1.0);
        let silt_film = clamp(press * silt * 1.25, 0.0, 0.85);

        let lip_w = 0.011 + 0.014 * blade_spd + 0.006 * gap_val;
        let lip_d = (ahead - lip_w * 0.65) / max(lip_w * 0.55, 0.004);
        let lip_wave = exp(-(lip_d * lip_d))
            * (0.45 + 0.55 * (1.0 - gap_val))
            * smoothstep(0.02, 0.25, blade_spd);
        let lip_ripple = 0.65 + 0.35 * sin(cell * 1.65 + blade_ang * 7.0);
        let lip = clamp(lip_wave * lip_ripple, 0.0, 1.0);

        let film_gain = mix(0.22, 1.0, film_mode);
        let alpha_beauty = clamp((0.18 * press + 0.42 * silt_film + 0.62 * lip) * film_gain, 0.0, 0.92);
        let alpha_mask = clamp((0.28 * press + 0.82 * lip) * max(film_gain, 0.45), 0.0, 0.92);
        let out_a = mix(alpha_beauty, alpha_mask, mask);
        if (out_a <= 0.002) {
            discard;
        }

        let radial_dir = normalize(vec2<f32>(px, py));
        let tang_dir = vec2<f32>(radial_dir.y, -radial_dir.x) * blade_side;
        let blur_off = tang_dir * (0.0032 * lip + 0.0014 * press) + radial_dir * (0.0012 * press);
        let bg_s = textureSampleLevel(
            view_transmission_texture,
            view_transmission_sampler,
            clamp(screen_uv + blur_off, vec2<f32>(0.002), vec2<f32>(0.998)),
            0.0,
        ).rgb;
        let bg_blur = textureSampleLevel(
            view_transmission_texture,
            view_transmission_sampler,
            clamp(screen_uv - blur_off * 1.35, vec2<f32>(0.002), vec2<f32>(0.998)),
            0.0,
        ).rgb;

        var beauty_c = mix(bg_s, bg_blur, clamp(0.35 * press + 0.55 * lip, 0.0, 0.85));
        beauty_c = mix(beauty_c, vec3<f32>(0.46, 0.54, 0.58), clamp(0.06 * press + 0.08 * lip, 0.0, 0.25));
        let stain = beauty_c * vec3<f32>(0.426, 0.289, 0.178) + vec3<f32>(0.109, 0.065, 0.039);
        beauty_c = mix(beauty_c, stain, clamp(silt_film * 1.18, 0.0, 0.88));
        beauty_c += vec3<f32>(0.78, 0.88, 0.94) * (lip * 0.34);

        let cyan_c = vec3<f32>(0.004, 0.023, 0.029) * (press * press * 3.5)
            + vec3<f32>(0.079, 1.043, 1.24) * (lip * 0.85 + press * 0.16)
            + vec3<f32>(0.72, 0.61, 0.46) * (lip * 0.22);

        return vec4<f32>(mix(beauty_c, cyan_c, mask), out_a);
    }

    coverage *= 1.0 - smoothstep(boundary - softness, boundary + softness, q);

    let k = slope / (sqrt(max(1.0 - q * q, 0.03)) + 0.56);
    let gradient = (axis * local.x + vec2<f32>(-axis.y, axis.x) * local.y) * k;

    // Two-surface Snell refraction (planar entrance into water, curved spherical-cap exit).
    let ray = normalize(in.view_position);
    let outward = -in.mv_col2;
    let normal = normalize(in.mv_col0 * gradient.x + in.mv_col1 * gradient.y - in.mv_col2);
    let cosine = clamp(dot(ray, outward), 0.0, 1.0);
    let eta: f32 = 1.0 / 1.333;
    let inside = ray * eta + outward * (sqrt(max(1.0 - (1.0 - cosine * cosine) * (eta * eta), 0.0)) - cosine * eta);
    let mu = clamp(dot(inside, normal), 0.0, 1.0);
    let escape = 1.0 - (1.0 - mu * mu) * (1.333 * 1.333);
    let out_cos = sqrt(max(escape, 0.0));
    let refracted = inside * 1.333 - normal * (mu * 1.333 - out_cos);

    // Project refracted view-space direction into screen UV (top-left origin).
    let clip = view.clip_from_view * vec4<f32>(refracted, 0.0);
    let hit = (clip.xy / max(clip.w, 0.03)) * vec2<f32>(0.5, -0.5) + 0.5;
    let sky = smoothstep(0.05, 0.44, refracted.y);
    let outside = mix(vec3<f32>(0.049, 0.066, 0.063), vec3<f32>(0.88, 0.96, 1.04), sky);

    // Limit incident lookup to the windscreen aperture so the lens never refracts the dashboard.
    let hit_off = abs(hit - 0.5);
    let border = max(
        smoothstep(0.406, 0.499, max(hit_off.x, hit_off.y)),
        smoothstep(0.43, 0.55, hit.y),
    );
    let sample_uv = clamp(mix(hit, screen_uv, 0.13), vec2<f32>(0.002), vec2<f32>(0.998));
    let incident = textureSampleLevel(view_transmission_texture, view_transmission_sampler, sample_uv, 0.0).rgb;
    let background = mix(incident, outside, border);

    let rim = smoothstep(0.49, 0.95, q);
    let glint = smoothstep(0.033, 0.396, -gradient.y + gradient.x * 0.25) * smoothstep(0.27, 0.81, q);
    let pearl = vec3<f32>(0.78, 0.88, 0.94)
        * (glint * (seed * 0.42 + 0.41 + flow * 0.39) + 0.018);

    let omc = 1.0 - out_cos;
    let fresnel = (omc * omc * omc * omc * omc) * 0.9796 + 0.0204;
    let water = mix(
        vec3<f32>(0.009, 0.013, 0.016),
        background * (fresnel * -0.44 + 0.91) + pearl,
        smoothstep(-0.035, 0.065, escape),
    ) + vec3<f32>(0.19, 0.24, 0.27) * (flow * flow) * (rim * 0.72 + 0.28);

    let mud = vec3<f32>(0.089, 0.051, 0.029) * (rim * 0.19 + seed * 0.23 + 0.73) + pearl * 0.029;
    let normal_color = mix(water * select(1.0, 0.63, abs(kind - 3.0) < 0.5), mud, dirt);

    // Droplets diagnostic pass ('droplets' mask mode).
    let trace = rim * 0.62
        + clamp(length(gradient), 0.0, 1.0) * 0.41
        + glint * 1.36
        + normal_color.y * 0.39
        + flow * 0.64
        + 0.074;
    let measured = vec3<f32>(0.079, 1.043, 1.24) * trace + vec3<f32>(0.72, 0.61, 0.46) * (glint * 0.87);

    let alpha = mix(
        coverage * mix(0.78, 0.99, dirt),
        sqrt(max(coverage, 0.0)) * 0.89,
        mask,
    );

    let out_rgb = mix(normal_color, measured, mask);
    let out_alpha = clamp(alpha, 0.0, 1.0);
    if (out_alpha <= 0.0005) {
        discard;
    }
    return vec4<f32>(out_rgb, out_alpha);
}
