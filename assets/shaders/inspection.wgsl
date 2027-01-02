// Wetline — Inspection & Film AOV Pass Shader (Bevy 0.20.1 / wgpu 30 pure WGSL)
// 1:1 port of reference/game/src/view/inspection.ts + reference/src/{path.cu,film.cpp,film_card.hpp}.
//
// Modes (u.bearing_mode.w):
//   0.0  = clay                 (Game soft studio top+key clay lighting, forestMist enabled)
//   1.0  = normals              (Game film-survey rotated world normals mapped to [0,1], mist off, AgX bypassed)
//   2.0  = wireframe_fill       (Game dark depth-pre-fill pass with polygonOffset, mist off)
//   3.0  = wireframe_edge       (Game cyan-teal wireframe edges pass with PolygonMode::Line, mist off)
//   4.0  = film_albedo          (Film Beat 2-3 Band 1: unfogged diffuse albedo, mist off)
//   5.0  = film_normals         (Film Beat 2-3 Band 2: C++ path.cu Z-up normals, sky=(0.015,0.022,0.024))
//   6.0  = selective_clay_beat4 (Film Beat 4 / 6a r.pass=3: uniform neutral 0.35 clay)
//   7.0  = selective_clay_beat5 (Film Beat 5 r.pass=2: selective studio clay w/ softbox reflections)
//   8.0  = first_bounce         (Film Beat 2-3 Band 0: raw direct first-bounce lighting)
//   9.0  = wire_lattice_fill    (Film Beat 6a REBUILD dark cage-lit fill)
//   10.0 = wire_lattice_edge    (Film Beat 6a REBUILD cyan-teal wireframe lattice)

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
    // (cos(bearing), sin(bearing), alpha_cutoff, mode [0..10])
    bearing_mode: vec4<f32>,
    // (is_cutout [0|1], clip_cabin [0|1], cutout_kind [0..4], species_col [0|1|2])
    flags: vec4<f32>,
    // (base_albedo_linear.rgb, has_albedo_tex [0|1])
    albedo_color: vec4<f32>,
    // (roughness, metallic, emissive_boost, material_class [0=generic,1=rubber,2=metal,3=visor,4=paint,5=floor,6=accent,7=road])
    surface_params: vec4<f32>,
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
    // Evaluate alpha cutout, optional albedo texture, and cabin clip under uniform control flow.
    let cutout_kind = u.flags.z;
    var alpha: f32 = 1.0;
    var tex_rgb = vec3<f32>(1.0);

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
        let sa = textureSample(cutout_tex, linear_sampler, vec2<f32>(uu, va));
        let sb = textureSample(cutout_tex, linear_sampler, vec2<f32>(vv, vb));
        let edge_blend = smoothstep(-0.21, 0.21, abs(in.local_normal.x) - abs(in.local_normal.z));
        let spray = mix(sa, sb, edge_blend);
        let leaf_band = smoothstep(0.029, 0.114, local.y);
        alpha = mix(1.0, spray.a * leaf_band, outer);
        tex_rgb = mix(vec3<f32>(0.08, 0.065, 0.05), spray.rgb, outer);
    } else if (abs(cutout_kind - 2.0) < 0.5) {
        // Folded crown sheet (canopy).
        let coord = in.uv * in.plant_uv.zw + vec2<f32>(in.plant_uv.x, 0.0);
        let c_samp = textureSampleBias(cutout_tex, linear_sampler, vec2<f32>(coord.x, 1.0 - coord.y), -0.48);
        let trunk_hole = max(
            smoothstep(0.049, 0.124, abs(in.uv.x - 0.5)),
            smoothstep(0.0, 0.023, in.uv.y - in.plant_uv.y),
        );
        alpha = c_samp.a * trunk_hole;
        tex_rgb = c_samp.rgb;
    } else if (abs(cutout_kind - 3.0) < 0.5) {
        // Folded verge/bracken/grass sheet.
        let coord = in.uv * in.plant_uv.zw + in.plant_uv.xy;
        let v_samp = textureSampleBias(cutout_tex, linear_sampler, vec2<f32>(coord.x, 1.0 - coord.y), -0.48);
        alpha = v_samp.a;
        tex_rgb = v_samp.rgb;
    } else if (u.albedo_color.a > 0.5) {
        tex_rgb = textureSample(cutout_tex, linear_sampler, in.uv).rgb;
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
    // back-facing DoubleSide normals by `front_facing` on ANY mesh in Game `normals` mode (1.0).
    let face_sign = select(-1.0, 1.0, is_front);
    let w_sign = select(face_sign, 1.0, abs(mode - 1.0) < 0.5);
    let w = safe_w * w_sign;
    let n = safe_v * face_sign;
    let base_albedo = clamp(u.albedo_color.rgb * tex_rgb, vec3<f32>(0.0), vec3<f32>(4.0));
    let base_luma = dot(base_albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let view_dist = length(in.view_position);
    let view_dir = normalize(view.world_position - in.world_position);

    // 1. Game Film-survey normals (mode == 1.0)
    let survey_normal = vec3<f32>(w.x * c + w.z * s, w.x * s - w.z * c, w.y);
    let normals_rgb = survey_normal * 0.5 + 0.5;

    // 2. Game Clay shading (mode == 0.0)
    let top = pow(max(w.y * 0.56 + 0.44, 0.0), 2.45);
    let k_dot = max(dot(w, vec3<f32>(-0.38, 0.92, -0.083)), 0.0);
    let key = k_dot * k_dot;
    let soft = top * 0.494 + key * 0.193 + 0.025;
    let shade = smoothstep(0.23, 1.1, view_dist) * 0.66 + 0.34;
    let clay_rgb = vec3<f32>(1.0, 0.986, 0.959) * select(soft, soft * 0.47 + 0.085, is_cutout) * shade;

    // 3. Game Wireframe fill + edges (mode == 2.0 / 3.0)
    let vz = in.view_position.z * 0.052;
    let fade = exp(-(vz * vz));
    let edge_fade = select(fade, exp(-(vz * vz * 1.65)), is_cutout);
    let edge_gain = select(1.0, 0.72, is_cutout);
    let dark = vec3<f32>(0.006, 0.01, 0.016);
    let fill_rgb = mix(dark, vec3<f32>(0.008, 0.017, 0.023) * (n.y * 0.5 + 1.0), fade);
    let edge_rgb = mix(dark, vec3<f32>(0.136, 0.51, 0.62) * (abs(n.z) * 0.77 + 0.21) * edge_gain, edge_fade);

    var color = clay_rgb;
    var apply_mist = false;

    if (abs(mode - 0.0) < 0.5) {
        color = clay_rgb;
        apply_mist = true;
    } else if (abs(mode - 1.0) < 0.5) {
        color = normals_rgb;
    } else if (abs(mode - 2.0) < 0.5) {
        color = fill_rgb;
    } else if (abs(mode - 3.0) < 0.5) {
        color = edge_rgb;
    } else if (abs(mode - 4.0) < 0.5) {
        // FilmAovMode::Albedo (Beat 2-3 Band 1): unfogged diffuse albedo.
        color = clamp(base_albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (abs(mode - 5.0) < 0.5) {
        // FilmAovMode::FilmNormals (Beat 2-3 Band 2): C++ path.cu Z-up world normal (x, -z, y)*0.5+0.5.
        let zup_n = vec3<f32>(w.x, -w.z, w.y);
        color = clamp(zup_n * 0.5 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (abs(mode - 6.0) < 0.5) {
        // FilmAovMode::SelectiveClayBeat4 (r.pass == 3, path.cu:1911-1932 clay(m, false)):
        // Uniform neutral 0.35 clay under overcast/studio lighting.
        let hemi = max(w.y * 0.5 + 0.5, 0.0);
        let key_d = max(dot(w, normalize(vec3<f32>(-0.35, 0.86, -0.36))), 0.0);
        let rim_d = max(dot(w, normalize(vec3<f32>(0.55, 0.45, 0.70))), 0.0);
        let fres = pow(1.0 - max(dot(w, view_dir), 0.0), 4.0);
        let lit = 0.35 * (0.28 + 0.52 * hemi + 0.46 * key_d + 0.14 * rim_d) + 0.035 * fres;
        color = vec3<f32>(0.97, 0.99, 1.0) * select(lit, lit * 0.58 + 0.04, is_cutout);
        apply_mist = true;
    } else if (abs(mode - 7.0) < 0.5) {
        // FilmAovMode::SelectiveClayBeat5 (r.pass == 2, path.cu:1911-1932 clay(m, true)):
        // Selective studio clay preserving floor darkening, metallic sheen, rubber, paint, and studio softboxes.
        let mat_class = u.surface_params.w;
        let z = sqrt(max(base_luma, 0.0));
        var c_clay = vec3<f32>(0.29, 0.363, 0.395) * (0.41 + 1.08 * z);
        var rough = 0.59;
        var metal = 0.0;
        if (abs(mat_class - 5.0) < 0.5) {
            // FLOOR / Studio load-bed rails & rollers (`path.cu:1917-1920`)
            c_clay = base_albedo * 0.54;
            rough = 0.52;
            metal = 0.22;
        } else if (abs(mat_class - 1.0) < 0.5) {
            // RUBBER
            c_clay *= 0.37;
        } else if (abs(mat_class - 2.0) < 0.5) {
            // METAL
            metal = 0.49;
            rough = 0.35;
            c_clay *= 1.21;
        } else if (abs(mat_class - 3.0) < 0.5) {
            // VISOR
            c_clay *= 0.29;
            rough = 0.155;
            metal = 0.45;
        } else if (abs(mat_class - 4.0) < 0.5) {
            // PAINT
            rough = 0.40;
            if (z > 0.75) {
                c_clay = vec3<f32>(0.71, 0.78, 0.79);
            }
        }
        // Studio softbox lighting matching path.cu:2009-2020 (key, rim silk, fill, overhead strip).
        let refl = reflect(-view_dir, w);
        let key_axis = normalize(vec3<f32>(-0.46, 0.78, -0.42));
        let rim_axis = normalize(vec3<f32>(0.58, 0.52, 0.63));
        let fill_axis = normalize(vec3<f32>(0.42, 0.45, -0.78));
        let ndl_k = max(dot(w, key_axis), 0.0);
        let ndl_r = max(dot(w, rim_axis), 0.0);
        let ndl_f = max(dot(w, fill_axis), 0.0);
        let diff_irrad = vec3<f32>(0.06, 0.075, 0.088)
            + vec3<f32>(0.72, 0.75, 0.79) * ndl_k
            + vec3<f32>(0.42, 0.56, 0.64) * ndl_r
            + vec3<f32>(0.24, 0.32, 0.39) * ndl_f;
        let spec_exp = mix(42.0, 4.5, rough);
        let spec_k = pow(max(dot(refl, key_axis), 0.0), spec_exp) * vec3<f32>(1.15, 1.20, 1.26);
        let spec_r = pow(max(dot(refl, rim_axis), 0.0), spec_exp * 1.4) * vec3<f32>(1.45, 1.92, 2.18);
        let silk = smoothstep(0.74, 0.94, refl.y) * vec3<f32>(0.48, 0.65, 0.80);
        let f0 = mix(vec3<f32>(0.04), c_clay, metal);
        let fres = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - max(dot(w, view_dir), 0.0), 5.0);
        color = c_clay * (1.0 - metal * 0.65) * diff_irrad + (spec_k + spec_r + silk) * fres * (1.15 - rough * 0.75);
    } else if (abs(mode - 8.0) < 0.5) {
        // FilmAovMode::FirstBounce (Beat 2-3 Band 0): crisp raw direct lighting / 1st-bounce look.
        let sun_dir = normalize(vec3<f32>(-0.34, 0.84, -0.42));
        let ndl = max(dot(w, sun_dir), 0.0);
        let sky_up = max(w.y, 0.0);
        let h_vec = normalize(sun_dir + view_dir);
        let rough = clamp(u.surface_params.x, 0.12, 0.95);
        let spec = pow(max(dot(w, h_vec), 0.0), mix(48.0, 5.0, rough)) * (0.35 * (1.0 - rough * 0.65));
        let direct = vec3<f32>(0.95, 0.98, 1.02) * (0.14 + 0.68 * sky_up + 0.92 * ndl);
        color = base_albedo * direct + vec3<f32>(0.92, 0.96, 1.0) * spec;
        apply_mist = true;
    } else if (abs(mode - 9.0) < 0.5) {
        // FilmAovMode::WireframeLattice fill (Beat 6a REBUILD, film.cpp:62-75).
        let near_cage = 1.0 - smoothstep(1.2, 3.0, view_dist);
        let key_dir = normalize(vec3<f32>(0.44, 0.82, -0.35));
        let key_light = 0.21 + 0.79 * clamp(dot(key_dir, w), 0.0, 1.0);
        let far_base = vec3<f32>(0.004, 0.009, 0.013);
        let cage_fill = vec3<f32>(0.018, 0.025, 0.030) + vec3<f32>(0.071, 0.096, 0.11) * key_light;
        color = mix(far_base, cage_fill, near_cage);
    } else if (abs(mode - 10.0) < 0.5) {
        // FilmAovMode::WireframeLattice edges (Beat 6a REBUILD, film.cpp:62-75).
        let near = 1.0 - smoothstep(4.0, 24.0, view_dist);
        let near_cage = 1.0 - smoothstep(1.2, 3.0, view_dist);
        let density = (0.14 + 0.35 * near) * select(1.0, 0.62, is_cutout);
        let far_wire = vec3<f32>(0.004, 0.009, 0.013) + vec3<f32>(0.092, 0.168, 0.203) * (density * 1.45);
        let cage_wire = vec3<f32>(0.078, 0.141, 0.156) * (abs(n.z) * 0.65 + 0.35);
        color = mix(far_wire, cage_wire, near_cage);
    }

    if (apply_mist) {
        color = apply_forest_mist(color, in.world_position, in.view_position);
    }

    return vec4<f32>(color, 1.0);
}
