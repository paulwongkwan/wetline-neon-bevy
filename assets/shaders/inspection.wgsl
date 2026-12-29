// Wetline — Inspection Pass Shader: Clay, Film-Survey Normals, Two-Pass Wireframe (Fill + Edges)
// (Bevy 0.20.1 / wgpu 30 pure WGSL)
// 1:1 port of reference/game/src/view/inspection.ts + cabin clip + forestMist.
//
// Modes (u.bearing_mode.w):
//   0.0 = clay           (soft studio top+key clay lighting, forestMist enabled)
//   1.0 = normals        (film-survey rotated world normals mapped to [0,1], mist off, AgX bypassed)
//   2.0 = wireframe_fill (dark depth-pre-fill pass with polygonOffset(1,2), mist off)
//   3.0 = wireframe_edge (cyan-teal wireframe edges pass with PolygonMode::Line, mist off)
//
// Cutout modes (u.flags.z) preserve exact foliage silhouettes & cabin clip during inspection:
//   0.0 = opaque regular mesh
//   1.0 = projected crown tree (spruce/spruce-dense/birch, crowns.webp, alphaTest 0.525)
//   2.0 = folded tree sheet    (canopy, crowns.webp + plantUV + trunk cutout, alphaTest 0.44)
//   3.0 = folded verge sheet   (ferns/grass, verge.webp + plantUV, alphaTest 0.46)
//   4.0 = cabin-clipped solid foliage (shrub/bracken, alphaTest 0.5)
//
// Bind groups (Bevy 0.20.1 MeshPipeline):
//   @group(0) @binding(0) View (uniform)
//   @group(2) @binding(0) mesh: array<Mesh> (storage, read)
//   @group(3) @binding(0) InspectionUniform (uniform)
//   @group(3) @binding(1) cutout_tex (crowns.webp / verge.webp / 1x1 white)
//   @group(3) @binding(2) mist_tex (4 m referenceLevel RGBA8)
//   @group(3) @binding(3) linear_sampler (ClampToEdge, LinearMipmapLinear)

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

struct InspectionUniform {
    // Inverse of vehicle body world matrix (for outsideCabin clip plane)
    inv_body: mat4x4<f32>,
    // (x0, z0, 1.0 / (w * step), 1.0 / (h * step)) for forestMist
    mist_bounds: vec4<f32>,
    // (sky_linear.r, sky_linear.g, sky_linear.b, mist_enabled)
    sky_color: vec4<f32>,
    // (cos(bearing), sin(bearing), alpha_cutoff, mode [0=clay,1=normals,2=fill,3=edge])
    bearing_mode: vec4<f32>,
    // (is_cutout [0|1], clip_cabin [0|1], cutout_kind [0..4], species_col [0|1|2])
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var<storage, read> mesh: array<Mesh>;

@group(3) @binding(0) var<uniform> u: InspectionUniform;
@group(3) @binding(1) var cutout_tex: texture_2d<f32>;
@group(3) @binding(2) var mist_tex: texture_2d<f32>;
@group(3) @binding(3) var linear_sampler: sampler;

struct VertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) plant_uv: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) view_position: vec3<f32>,
    @location(3) view_normal: vec3<f32>,
    @location(4) local_position: vec3<f32>,
    @location(5) local_normal: vec3<f32>,
    @location(6) uv: vec2<f32>,
    @location(7) plant_uv: vec4<f32>,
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

fn outside_cabin(world_pos: vec3<f32>) -> f32 {
    let p = (u.inv_body * vec4<f32>(world_pos, 1.0)).xyz;
    let rake = clamp((p.y - 0.895) / 0.545, 0.0, 1.0);
    let side = abs(p.x) - 0.816 + rake * 0.075;
    let glass = rake * 0.63 - 0.962 - p.z;
    let bounds = max(max(max(max(side, glass), p.z - 1.51), p.y - 1.51), -p.y + 0.14);
    return smoothstep(-0.01, 0.01, bounds);
}

fn apply_forest_mist(color: vec3<f32>, world_pos: vec3<f32>, view_pos: vec3<f32>) -> vec3<f32> {
    let mist_uv = (world_pos.xz - u.mist_bounds.xy) * u.mist_bounds.zw;
    let profile = textureSampleLevel(mist_tex, linear_sampler, mist_uv, 0.0);
    let level = profile.r * 25.5 - 12.8;
    let height = world_pos.y - level;
    let low = (1.0 - smoothstep(-0.8, 3.4, height)) * (profile.g * 0.0045 + 0.0013);
    let high = (1.0 - smoothstep(1.2, 13.0, height)) * (profile.b * 0.0022 + 0.00145);
    let dist = length(view_pos);
    let density = low + high + 0.0123;
    let opt = max(dist - 1.8, 0.0) * density;
    let optical_depth = opt * opt;
    let veil = 1.0 - exp(-optical_depth) * (1.0 - smoothstep(89.0, 114.0, dist));
    let tint = u.sky_color.rgb * (smoothstep(1.0, 18.0, height) * 0.14 + 0.96);
    return mix(color, tint, clamp(veil * u.sky_color.a, 0.0, 1.0));
}

struct VertexInputPosOnly {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct VertexInputBasic {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexInputUv {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

fn build_vertex_output(
    instance_index: u32,
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    plant_uv: vec4<f32>,
) -> VertexOutput {
    let world_from_local = affine3_to_square(mesh[instance_index].world_from_local);
    let world_pos4 = world_from_local * vec4<f32>(position, 1.0);
    let normal_mat = mat2x4_f32_to_mat3x3_unpack(
        mesh[instance_index].local_from_world_transpose_a,
        mesh[instance_index].local_from_world_transpose_b,
    );
    let world_n = normalize(normal_mat * normal);
    let view_pos = (view.view_from_world * world_pos4).xyz;
    let view_n = normalize((view.view_from_world * vec4<f32>(world_n, 0.0)).xyz);

    var out: VertexOutput;
    out.clip_position = view.clip_from_world * world_pos4;
    out.world_position = world_pos4.xyz;
    out.world_normal = world_n;
    out.view_position = view_pos;
    out.view_normal = view_n;
    out.local_position = position;
    out.local_normal = normal;
    out.uv = uv;
    out.plant_uv = plant_uv;
    return out;
}

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    return build_vertex_output(in.instance_index, in.position, in.normal, in.uv, in.plant_uv);
}

@vertex
fn vertex_uv(in: VertexInputUv) -> VertexOutput {
    return build_vertex_output(
        in.instance_index,
        in.position,
        in.normal,
        in.uv,
        vec4<f32>(0.0, 0.0, 1.0, 1.0),
    );
}

@vertex
fn vertex_basic(in: VertexInputBasic) -> VertexOutput {
    return build_vertex_output(
        in.instance_index,
        in.position,
        in.normal,
        vec2<f32>(0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 1.0),
    );
}

@vertex
fn vertex_pos_only(in: VertexInputPosOnly) -> VertexOutput {
    return build_vertex_output(
        in.instance_index,
        in.position,
        vec3<f32>(0.0, 1.0, 0.0),
        vec2<f32>(0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 1.0),
    );
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // Evaluate alpha cutout & cabin clip under uniform control flow (u.flags is uniform).
    let cutout_kind = u.flags.z;
    var alpha: f32 = 1.0;

    if (abs(cutout_kind - 1.0) < 0.5) {
        // Projected crown shoots on 3D tree models (spruce/spruce-dense/birch).
        let local = in.local_position;
        let col = u.flags.w;
        let r = length(local.xz);
        let outer = smoothstep(0.061, 0.13, r);
        let uu = (clamp(local.x * 1.32 + local.z * 0.14, -0.495, 0.495) + 0.5 + col) / 3.0;
        let vv = (clamp(local.z * 1.32 - local.x * 0.14, -0.495, 0.495) + 0.5 + col) / 3.0;
        let va = 1.0 - clamp(local.y + local.z * 0.103, 0.005, 0.995);
        let vb = 1.0 - clamp(local.y - local.x * 0.071, 0.005, 0.995);
        let sa = textureSample(cutout_tex, linear_sampler, vec2<f32>(uu, va)).a;
        let sb = textureSample(cutout_tex, linear_sampler, vec2<f32>(vv, vb)).a;
        let edge_blend = smoothstep(-0.21, 0.21, abs(in.local_normal.x) - abs(in.local_normal.z));
        let spray_a = mix(sa, sb, edge_blend);
        let leaf_band = smoothstep(0.029, 0.114, local.y);
        alpha = mix(1.0, spray_a * leaf_band, outer);
    } else if (abs(cutout_kind - 2.0) < 0.5) {
        // Folded crown sheet (canopy).
        let coord = in.uv * in.plant_uv.zw + vec2<f32>(in.plant_uv.x, 0.0);
        let ca = textureSampleBias(cutout_tex, linear_sampler, vec2<f32>(coord.x, 1.0 - coord.y), -0.48).a;
        let trunk_hole = max(
            smoothstep(0.049, 0.124, abs(in.uv.x - 0.5)),
            smoothstep(0.0, 0.023, in.uv.y - in.plant_uv.y),
        );
        alpha = ca * trunk_hole;
    } else if (abs(cutout_kind - 3.0) < 0.5) {
        // Folded verge/bracken/grass sheet.
        let coord = in.uv * in.plant_uv.zw + in.plant_uv.xy;
        alpha = textureSampleBias(cutout_tex, linear_sampler, vec2<f32>(coord.x, 1.0 - coord.y), -0.48).a;
    }

    if (u.flags.y > 0.5) {
        alpha *= outside_cabin(in.world_position);
    }

    if (u.flags.x > 0.5 && alpha < u.bearing_mode.z) {
        discard;
    }

    // Guard against degenerate/zero/NaN vertex normals (e.g. reshaped glove meshes)
    // by falling back to the geometric screen-space derivative face normal.
    let wn_len2 = dot(in.world_normal, in.world_normal);
    let wn_valid = wn_len2 > 1e-8 && wn_len2 < 1e12;
    let geo_w = cross(dpdx(in.world_position), dpdy(in.world_position));
    let geo_w_len2 = dot(geo_w, geo_w);
    let safe_w = select(
        select(vec3<f32>(0.0, 1.0, 0.0), geo_w * inverseSqrt(max(geo_w_len2, 1e-12)), geo_w_len2 > 1e-12),
        in.world_normal * inverseSqrt(max(wn_len2, 1e-12)),
        wn_valid,
    );
    let vn_raw = (view.view_from_world * vec4<f32>(safe_w, 0.0)).xyz;
    let vn_len2 = dot(vn_raw, vn_raw);
    let safe_v = select(vec3<f32>(0.0, 0.0, 1.0), vn_raw * inverseSqrt(max(vn_len2, 1e-12)), vn_len2 > 1e-8);

    let c = u.bearing_mode.x;
    let s = u.bearing_mode.y;
    let mode = u.bearing_mode.w;
    let is_cutout = u.flags.x > 0.5;

    // Match Three.js WebGPU `normalWorldGeometry` (inspection.ts:14), which does NOT negate
    // back-facing DoubleSide normals by `front_facing` on ANY mesh in `normals` mode.
    let face_sign = select(-1.0, 1.0, is_front);
    let w_sign = select(face_sign, 1.0, abs(mode - 1.0) < 0.5);
    let w = safe_w * w_sign;
    let n = safe_v * face_sign;

    // 1. Film-survey normals
    let survey_normal = vec3<f32>(w.x * c + w.z * s, w.x * s - w.z * c, w.y);
    let normals_rgb = survey_normal * 0.5 + 0.5;

    // 2. Clay shading
    let top = pow(max(w.y * 0.56 + 0.44, 0.0), 2.45);
    let k_dot = max(dot(w, vec3<f32>(-0.38, 0.92, -0.083)), 0.0);
    let key = k_dot * k_dot;
    let soft = top * 0.494 + key * 0.193 + 0.025;
    let shade = smoothstep(0.23, 1.1, length(in.view_position)) * 0.66 + 0.34;
    let clay_rgb = vec3<f32>(1.0, 0.986, 0.959) * select(soft, soft * 0.47 + 0.085, is_cutout) * shade;

    // 3. Wireframe fill + edges
    let vz = in.view_position.z * 0.052;
    let fade = exp(-(vz * vz));
    let edge_fade = select(fade, exp(-(vz * vz * 1.65)), is_cutout);
    let edge_gain = select(1.0, 0.72, is_cutout);
    let dark = vec3<f32>(0.006, 0.01, 0.016);
    let fill_rgb = mix(dark, vec3<f32>(0.008, 0.017, 0.023) * (n.y * 0.5 + 1.0), fade);
    let edge_rgb = mix(dark, vec3<f32>(0.136, 0.51, 0.62) * (abs(n.z) * 0.77 + 0.21) * edge_gain, edge_fade);

    var color = clay_rgb;
    if (abs(mode - 1.0) < 0.5) {
        color = normals_rgb;
    } else if (abs(mode - 2.0) < 0.5) {
        color = fill_rgb;
    } else if (abs(mode - 3.0) < 0.5) {
        color = edge_rgb;
    }

    // Only solid passes with mist enabled receive forestMist (clay; edges/normals have fog disabled).
    if (mode < 2.5) {
        color = apply_forest_mist(color, in.world_position, in.view_position);
    }

    return vec4<f32>(color, 1.0);
}
