// Wetline — Foliage, Understorey Sheets, Root Contact & Horizon Dome Shader (Bevy 0.20.1 / wgpu 30 pure WGSL)
// 1:1 port of reference/game/src/view/foliage-surfaces.ts + reference/game/src/view/mist.ts + outsideCabin clip.
//
// Modes (u.mode_params.x):
//   0u  = spruce close       (glTF map + bark-base/orm/normal on lower bole + crowns col 0 + alphaTest 0.525)
//   1u  = spruce-dense close (glTF map + bark-base/orm/normal on lower bole + crowns col 1 + alphaTest 0.525)
//   2u  = spruce far / log   (glTF map + green tint + crowns col 0 + alphaTest 0.525)
//   3u  = spruce-dense far   (glTF map + green tint + crowns col 1 + alphaTest 0.525)
//   4u  = birch (close/far)  (glTF map * (0.40, 0.44, 0.59) + crowns col 2 + alphaTest 0.525)
//   5u  = shrub              (glTF map * (0.61, 0.61, 0.83) + 0.004, cabin clip alphaTest 0.5)
//   6u  = bracken            (glTF map * (0.54, 0.57, 0.76) + 0.004, cabin clip alphaTest 0.5)
//   7u  = tree_sheet         (canopy folded sheets: crowns.webp bias -0.48, plantUV, trunk cutout, alphaTest 0.44)
//   8u  = verge_sheet        (ferns/grass folded sheets: verge.webp bias -0.48, plantUV, alphaTest 0.46)
//   9u  = root_contact       (radial contact occlusion decal, transparent, no depth write)
//   10u = horizon_skyline    (distant wooded ridges sky dome, mirrored repeat S, no fog, no cabin clip)
//   11u = underside_skirt    (flat linear 0x20271c ground closure skirt with forestMist)
//
// Bind groups (Bevy 0.20.1 MeshPipeline):
//   @group(0) @binding(0) View (uniform)
//   @group(2) @binding(0) mesh: array<Mesh> (storage, read)
//   @group(3) @binding(0) FoliageUniform (uniform)
//   @group(3) @binding(1) albedo_tex  (glTF baseColor / crowns.webp / verge.webp / horizon.webp)
//   @group(3) @binding(2) crowns_tex  (crowns.webp for projected needle trim on 3D trees)
//   @group(3) @binding(3) bark_base   (tiles/bark-base.webp)
//   @group(3) @binding(4) bark_normal (tiles/bark-normal.webp)
//   @group(3) @binding(5) bark_orm    (tiles/bark-orm.webp)
//   @group(3) @binding(6) mist_tex    (4 m referenceLevel RGBA8)
//   @group(3) @binding(7) clamp_sampler  (ClampToEdge, LinearMipmapLinear)
//   @group(3) @binding(8) repeat_sampler (Repeat, LinearMipmapLinear — bark)
//   @group(3) @binding(9) mirror_sampler (MirrorRepeat U, ClampToEdge V — horizon)

const PI: f32 = 3.141592653589793;
const INV_PI: f32 = 0.3183098861837907;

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

struct FoliageUniform {
    // Inverse of vehicle body world matrix (for outsideCabin clip plane)
    inv_body: mat4x4<f32>,
    // (x0, z0, 1.0 / (w * step), 1.0 / (h * step)) for forestMist
    mist_bounds: vec4<f32>,
    // (sky_linear.r, sky_linear.g, sky_linear.b, mist_enabled)
    sky_color: vec4<f32>,
    // (mode [0..11], alpha_cutoff, clip_cabin [0|1], pad)
    mode_params: vec4<f32>,
    // Optional per-entity tint * ss4.bin plantLight multiplier (defaults to 1,1,1,1 when per-vertex/instance color carries it)
    tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var<storage, read> mesh: array<Mesh>;

@group(3) @binding(0) var<uniform> u: FoliageUniform;
@group(3) @binding(1) var albedo_tex: texture_2d<f32>;
@group(3) @binding(2) var crowns_tex: texture_2d<f32>;
@group(3) @binding(3) var bark_base: texture_2d<f32>;
@group(3) @binding(4) var bark_normal: texture_2d<f32>;
@group(3) @binding(5) var bark_orm: texture_2d<f32>;
@group(3) @binding(6) var mist_tex: texture_2d<f32>;
@group(3) @binding(7) var clamp_sampler: sampler;
@group(3) @binding(8) var repeat_sampler: sampler;
@group(3) @binding(9) var mirror_sampler: sampler;

struct VertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // Per-vertex crown/understorey brightness * baked ss4.bin plantLight * plant RGB tint
    @location(3) color: vec4<f32>,
    // Atlas UV window for folded sheets (x, y, w, h); (0, 0, 1, 1) otherwise
    @location(4) plant_uv: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) local_position: vec3<f32>,
    @location(2) local_normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) plant_uv: vec4<f32>,
};

fn affine3_to_square(affine: mat3x4<f32>) -> mat4x4<f32> {
    return transpose(mat4x4<f32>(
        affine[0],
        affine[1],
        affine[2],
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    ));
}

fn outside_cabin(world_pos: vec3<f32>) -> f32 {
    let p = (u.inv_body * vec4<f32>(world_pos, 1.0)).xyz;
    let rake = clamp((p.y - 0.895) / 0.545, 0.0, 1.0);
    let side = abs(p.x) - 0.816 + rake * 0.075;
    let glass = rake * 0.63 - 0.962 - p.z;
    let bounds = max(max(max(max(side, glass), p.z - 1.51), p.y - 1.51), -p.y + 0.14);
    return smoothstep(-0.01, 0.01, bounds);
}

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

struct VertexInputSimple {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexInputColored {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
};

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    let world_from_local = affine3_to_square(mesh[in.instance_index].world_from_local);
    let world_pos4 = world_from_local * vec4<f32>(in.position, 1.0);

    var out: VertexOutput;
    out.clip_position = view.clip_from_world * world_pos4;
    out.world_position = world_pos4.xyz;
    out.local_position = in.position;
    out.local_normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.plant_uv = in.plant_uv;
    return out;
}

@vertex
fn vertex_colored(in: VertexInputColored) -> VertexOutput {
    let world_from_local = affine3_to_square(mesh[in.instance_index].world_from_local);
    let world_pos4 = world_from_local * vec4<f32>(in.position, 1.0);

    var out: VertexOutput;
    out.clip_position = view.clip_from_world * world_pos4;
    out.world_position = world_pos4.xyz;
    out.local_position = in.position;
    out.local_normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.plant_uv = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    return out;
}

@vertex
fn vertex_simple(in: VertexInputSimple) -> VertexOutput {
    let world_from_local = affine3_to_square(mesh[in.instance_index].world_from_local);
    let world_pos4 = world_from_local * vec4<f32>(in.position, 1.0);

    var out: VertexOutput;
    out.clip_position = view.clip_from_world * world_pos4;
    out.world_position = world_pos4.xyz;
    out.local_position = in.position;
    out.local_normal = in.normal;
    out.uv = in.uv;
    out.color = vec4<f32>(1.0);
    out.plant_uv = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let mode = u32(u.mode_params.x + 0.5);
    let alpha_cutoff = u.mode_params.y;
    let clip_cabin = u.mode_params.z > 0.5;

    // Mode 10: Distant wooded ridges sky dome (no fog, no cabin clip, exact Three.js SphereGeometry UV).
    if (mode == 10u) {
        let dir = normalize(in.local_position);
        // Match Three.js SphereGeometry(121, 96, 40) UV mapping:
        // x = -r*cos(phi)*sin(theta), z = r*sin(phi)*sin(theta), y = r*cos(theta)
        var phi = atan2(dir.z, -dir.x);
        if (phi < 0.0) {
            phi += 2.0 * PI;
        }
        let su = phi / (2.0 * PI);
        let sv = 1.0 - acos(clamp(dir.y, -1.0, 1.0)) * INV_PI;
        let v = (sv - 0.5) * 5.6 + 0.46;
        // horizon.webp was loaded with Three.js TextureLoader (flipY=true) -> sample at (su*4, 1-v).
        let img = textureSample(albedo_tex, mirror_sampler, vec2<f32>(su * 4.0, 1.0 - clamp(v, 0.0, 1.0))).rgb;
        let haze = img * vec3<f32>(0.89, 0.83, 0.76) + 0.99;
        let grade = mix(vec3<f32>(0.56), haze, smoothstep(0.12, 0.414, v));
        let top = smoothstep(0.82, 0.998, v);
        let sky_rgb = u.sky_color.rgb * mix(grade, vec3<f32>(1.0), top);
        return vec4<f32>(sky_rgb, 1.0);
    }

    // Mode 11: Ground closure skirt beyond tight hairpin cut edges (0x20271c sRGB -> linear).
    if (mode == 11u) {
        let base_skirt = vec3<f32>(0.0144438, 0.0202886, 0.0116122);
        return vec4<f32>(apply_forest_mist(base_skirt, in.world_position), 1.0);
    }

    // Mode 9: Diffuse root contact occlusion decal.
    if (mode == 9u) {
        let d = in.uv - vec2<f32>(0.5);
        let falloff = max(1.0 - dot(d, d) * 4.0, 0.0);
        let op = falloff * falloff * 0.48;
        // 0x080d0d sRGB -> linear
        let contact_col = vec3<f32>(0.0024282, 0.0040247, 0.0040247);
        let fogged = apply_forest_mist(contact_col, in.world_position);
        return vec4<f32>(fogged, op);
    }

    var rgb = vec3<f32>(0.0);
    var alpha: f32 = 1.0;

    if (mode == 7u) {
        // Folded tree crown sheets (canopy).
        let coord = in.uv * in.plant_uv.zw + vec2<f32>(in.plant_uv.x, 0.0);
        let texel = textureSampleBias(albedo_tex, clamp_sampler, vec2<f32>(coord.x, 1.0 - coord.y), -0.48);
        rgb = texel.rgb * vec3<f32>(0.75, 0.78, 1.01) + vec3<f32>(0.006, 0.009, 0.012);
        let trunk_cutout = max(
            smoothstep(0.049, 0.124, abs(in.uv.x - 0.5)),
            smoothstep(0.0, 0.023, in.uv.y - in.plant_uv.y),
        );
        alpha = texel.a * trunk_cutout;
    } else if (mode == 8u) {
        // Folded verge / bracken / grass sheets (ferns).
        let coord = in.uv * in.plant_uv.zw + in.plant_uv.xy;
        let texel = textureSampleBias(albedo_tex, clamp_sampler, vec2<f32>(coord.x, 1.0 - coord.y), -0.48);
        rgb = texel.rgb * vec3<f32>(0.49, 0.52, 0.54) + vec3<f32>(0.002, 0.003, 0.003);
        alpha = texel.a;
    } else {
        // 3D glTF plant meshes (modes 0..6): glTF UV has flipY=false -> sample directly at in.uv.
        let src_rgb = textureSample(albedo_tex, clamp_sampler, in.uv).rgb;
        let green = src_rgb * vec3<f32>(0.52, 0.54, 0.78) + vec3<f32>(0.003, 0.004, 0.008);

        if (mode == 4u) {
            // birch
            rgb = src_rgb * vec3<f32>(0.40, 0.44, 0.59);
        } else if (mode == 5u) {
            // shrub
            rgb = src_rgb * vec3<f32>(0.61, 0.61, 0.83) + vec3<f32>(0.004);
        } else if (mode == 6u) {
            // bracken
            rgb = src_rgb * vec3<f32>(0.54, 0.57, 0.76) + vec3<f32>(0.004);
        } else if (mode == 2u || mode == 3u) {
            // spruce far / spruce-dense far / fallen log
            rgb = green;
        } else {
            // Close spruce (mode 0) & spruce-dense (mode 1): procedural tiled bark on lower trunk.
            let local = in.local_position;
            let mask = (1.0 - smoothstep(0.054, 0.10, length(local.xz)))
                * (1.0 - smoothstep(0.16, 0.46, local.y));
            let angle = atan2(local.z, local.x) * INV_PI;
            let bcoord = vec2<f32>(angle, 1.0 - in.world_position.y);
            let au = textureSample(bark_orm, repeat_sampler, bcoord);
            let bn = textureSample(bark_normal, repeat_sampler, bcoord).xyz * 2.0 - 1.0;
            let relief = bn.y * 0.36 + bn.x * 0.12 + 0.96;
            let body = textureSample(bark_base, repeat_sampler, bcoord).rgb
                * relief
                * (au.r * 0.64 + 0.36);
            let sheen = (1.0 - au.g) * (bn.y * 0.5 + 0.5) * 0.067;
            let surface = body * vec3<f32>(0.61, 0.68, 0.80) + vec3<f32>(sheen);
            rgb = mix(green, surface, mask * 0.84);
        }

        // Trim solid 3D tree cores with real projected needle silhouettes (modes 0..4).
        if (mode <= 4u) {
            let local = in.local_position;
            var col: f32 = 0.0;
            if (mode == 1u || mode == 3u) {
                col = 1.0;
            } else if (mode == 4u) {
                col = 2.0;
            }
            let r = length(local.xz);
            let outer = smoothstep(0.061, 0.13, r);
            let uu = (clamp(local.x * 1.32 + local.z * 0.14, -0.495, 0.495) + 0.5 + col) / 3.0;
            let vv = (clamp(local.z * 1.32 - local.x * 0.14, -0.495, 0.495) + 0.5 + col) / 3.0;
            let va = 1.0 - clamp(local.y + local.z * 0.103, 0.005, 0.995);
            let vb = 1.0 - clamp(local.y - local.x * 0.071, 0.005, 0.995);
            let sa = textureSample(crowns_tex, clamp_sampler, vec2<f32>(uu, va));
            let sb = textureSample(crowns_tex, clamp_sampler, vec2<f32>(vv, vb));
            let edge_blend = smoothstep(-0.21, 0.21, abs(in.local_normal.x) - abs(in.local_normal.z));
            let spray = mix(sa, sb, edge_blend);
            let leaf_band = smoothstep(0.029, 0.114, local.y);
            let branch_gain = select(0.67, 0.40, mode == 4u);
            let branch = spray.rgb * branch_gain + vec3<f32>(0.006, 0.009, 0.012);
            rgb = mix(rgb, branch, outer * 0.82);
            alpha = mix(1.0, spray.a * leaf_band, outer);
        }
    }

    if (clip_cabin) {
        alpha *= outside_cabin(in.world_position);
    }

    if (alpha < alpha_cutoff) {
        discard;
    }

    // Apply per-vertex crown/understorey gradient and per-plant baked ss4.bin light * tint.
    let lit = rgb * in.color.rgb * u.tint.rgb;
    let final_rgb = apply_forest_mist(lit, in.world_position);
    return vec4<f32>(final_rgb, 1.0);
}
