// WETLINE — 1:1 4-Stage Film Compositor, Diffusion Halation & Photographic Print Shader
// (Bevy 0.20.1 / wgpu 30 pure WGSL)
//
// Faithful WGSL port of:
//   - reference/src/film.cpp       (filmMeter, revealEdge, switchMaterials, rebuild)
//   - reference/src/film_card.hpp  (Warp homography, studioWire, projectCard, 5-band sweep, gold brackets)
//   - reference/src/film_print.hpp (onboardStock, Canvas::stroke, title dim, Diffusion halation, Emulsion, finish)
//   - reference/src/rain.cpp       (Beat 6b droplet / water plate blending)
//
// Entry points:
//   - vs_main                  : Fullscreen triangle vertex shader
//   - fs_blit_copy_single/msaa : Direct Rgba16Float GPU slot capture (optional onboardStock bake via flag bit 5)
//   - fs_compose_single/msaa   : Stage 1 scene-linear HDR beat compositor (Beats 1..7, 5-band AOV card, dual-plate wipes, HDR title)
//   - fs_accum_add             : Multi-subframe temporal shutter accumulation (additive blend into Rgba16Float accum target)
//   - fs_halation_extract      : Stage 2 Diffusion highlight threshold downsample (luma > 0.36)
//   - fs_halation_blur         : Stage 3 9-tap separable Gaussian blur (narrow stride=1 & wide stride=4 combine)
//   - fs_finish                : Stage 4 Halation add, vignette, overcast lift/chroma, Emulsion curve, sRGB OETF, hash grain, fade

struct FullscreenVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FilmCompositorUniforms {
    // x: width (f32), y: height (f32), z: time_s (f32), w: exposure (or accum weight in fs_accum_add)
    res_time_exp: vec4<f32>,
    // x: mode (0=onboard, 1=card, 2=wipe, 3=chassis, 4=rebuild)
    // y: frame (1..=1350)
    // z: flags bitmask:
    //      bit 0 (1u)  = clay
    //      bit 1 (2u)  = card_passes (Beat 2 5-band sweep active)
    //      bit 2 (4u)  = output_linear (1 = decode sRGB->linear for Rgba16Float ViewTarget; 0 = raw sRGB)
    //      bit 3 (8u)  = has_title (Beat 7 HDR Keel title card active)
    //      bit 4 (16u) = has_dual_plate (secondary/clay/droplet/road plates captured & valid)
    //      bit 5 (32u) = bake_onboard_stock (for fs_blit_copy when capturing F390Beauty / LiveCard)
    // w: blur_pass (0=extract, 1=blur_h, 2=blur_v_narrow, 3=blur_v_wide_combine)
    film_meta: vec4<u32>,
    // x: overcast (0..1), y: fade (0..1), z: wipe (0..1), w: blur_stride (1.0 or 4.0)
    grade: vec4<f32>,
    // Beat 2-3 card parameters:
    // x: peel, y: scan, z: sight_alpha, w: reveal
    card_params: vec4<f32>,
    // Beat 2-3 card pixel footprint:
    // x: size_x, y: size_y, z: dx (in src pixels), w: dy (in src pixels)
    card_size: vec4<f32>,
    // Beat 2-3 projective Warp homography rows (xyz used; warp_u.w = src_width, warp_v.w = src_height)
    warp_u: vec4<f32>,
    warp_v: vec4<f32>,
    warp_w: vec4<f32>,
    // Beat 2-3 projected card corners in normalized [0,1] screen space (clockwise from TL)
    plane01: vec4<f32>,
    plane23: vec4<f32>,
    // x: mount_uv.x, y: mount_uv.y, z: glass_cyan (Beat 6b), w: ground_water (Beat 6b)
    origin_water: vec4<f32>,
    // Beat 6a rebuild handover:
    // x: cover, y: paint, z: range, w: lift
    rebuild_params: vec4<f32>,
    // Beat 6a directional key light (xyz, world-space normalized) + Beat 7 title dim amount (w)
    rebuild_key_dim: vec4<f32>,
    // Beat 7 title card & DepthPrepass near plane:
    // x: dim_factor (1 - dim*(0.939 + 0.037*ease(43.30, 44.66, t)))
    // y: dim_luma_scale (0.84 * dim)
    // z: title_opacity
    // w: cam_near (>0.0 when DepthPrepass depth_tex is valid; 0.0 to use fallback depth)
    title_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FilmCompositorUniforms;
@group(0) @binding(1) var samp: sampler;
// Primary scene-linear HDR plate (or blur input A / composed plate for fs_finish)
@group(0) @binding(2) var plate_primary: texture_2d<f32>;
// Secondary HDR plate:
//   mode 1: F390 onboard negative (Beat 2) or live f-90 onboard negative (Beat 3)
//   mode 2: Beat 4 aligned SelectiveClayBeat4 plate
//   mode 4: Beat 6a aligned ONBOARD shelled beauty plate
//   mode 0 (Beat 6b): aligned ReplayPass::Road (filmMeter) plate
//   blur_v_wide_combine: narrow glow texture
@group(0) @binding(3) var plate_secondary: texture_2d<f32>;
// Beat 2 FilmAovMode::Albedo plate OR Beat 6b aligned ReplayPass::Droplets plate
@group(0) @binding(4) var aov_albedo: texture_2d<f32>;
// Beat 2 FilmAovMode::FilmNormals plate (already [0..1] encoded w/ exact sky miss 0.015,0.022,0.024)
@group(0) @binding(5) var aov_normal: texture_2d<f32>;
// Beat 2 FilmAovMode::SelectiveClayBeat4 plate OR Beat 6a aligned ONBOARD SelectiveClayBeat4 plate
@group(0) @binding(6) var aov_clay: texture_2d<f32>;
// Auxiliary plate (unused / reserved for wire/water masks)
@group(0) @binding(7) var aov_aux: texture_2d<f32>;
// Precomputed Diffusion wide glow (for fs_finish)
@group(0) @binding(8) var glow_tex: texture_2d<f32>;
// Beat 2 FilmAovMode::FirstBounce plate (mode == 1u) OR Beat 7 HDR Keel-stroke title plate (mode == 0u)
@group(0) @binding(9) var aux_plate_or_title: texture_2d<f32>;
// Hardware scene depth textures (infinite reverse-Z: depth_m = cam_near / z_raw)
// Referenced exclusively by *_single (binding 10) vs *_msaa (binding 11) entry points.
@group(0) @binding(10) var depth_tex: texture_2d<f32>;
@group(0) @binding(11) var depth_tex_msaa: texture_multisampled_2d<f32>;

const GOLD: vec3<f32> = vec3<f32>(2.45, 1.04, 0.182);

// ============================================================================
// Vertex Shader
// ============================================================================

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> FullscreenVertexOutput {
    let uv = vec2<f32>(f32(vertex_index >> 1u), f32(vertex_index & 1u)) * 2.0;
    let clip_position = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    return FullscreenVertexOutput(clip_position, uv);
}

// ============================================================================
// Math & Utility Helpers (1:1 with film_lenses.hpp & film_print.hpp)
// ============================================================================

fn luminance(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn flag_set(bit: u32) -> bool {
    return (u.film_meta.z & bit) != 0u;
}

// Reconstruct linear metric depth from hardware scene depth (infinite reverse-Z).
fn sample_depth_m_single(px_f: vec2<f32>, uv: vec2<f32>) -> f32 {
    let cam_near = u.title_params.w;
    if (cam_near > 0.0) {
        let d_dims = textureDimensions(depth_tex, 0);
        if (d_dims.x > 1u && d_dims.y > 1u) {
            let scaled = px_f * (vec2<f32>(d_dims) / max(u.res_time_exp.xy, vec2<f32>(1.0)));
            let coord = clamp(vec2<i32>(scaled), vec2<i32>(0), vec2<i32>(d_dims) - vec2<i32>(1));
            let z_raw = textureLoad(depth_tex, coord, 0).r;
            if (z_raw > 1.0e-5) {
                return cam_near / z_raw;
            }
            return 200.0;
        }
    }
    // Graceful fallback if scene depth is temporarily unavailable
    return mix(1.0, 20.0, 1.0 - ease(0.48, 0.66, uv.y));
}

fn sample_depth_m_msaa(px_f: vec2<f32>, uv: vec2<f32>) -> f32 {
    let cam_near = u.title_params.w;
    if (cam_near > 0.0) {
        let d_dims = textureDimensions(depth_tex_msaa);
        if (d_dims.x > 1u && d_dims.y > 1u) {
            let scaled = px_f * (vec2<f32>(d_dims) / max(u.res_time_exp.xy, vec2<f32>(1.0)));
            let coord = clamp(vec2<i32>(scaled), vec2<i32>(0), vec2<i32>(d_dims) - vec2<i32>(1));
            let z_raw = textureLoad(depth_tex_msaa, coord, 0).r;
            if (z_raw > 1.0e-5) {
                return cam_near / z_raw;
            }
            return 200.0;
        }
    }
    return mix(1.0, 20.0, 1.0 - ease(0.48, 0.66, uv.y));
}

// Exact Canvas::stroke capsule distance & coverage in pixel space (film_print.hpp)
fn stroke_coverage(px: vec2<f32>, a_uv: vec2<f32>, b_uv: vec2<f32>, width_norm: f32) -> f32 {
    let res = u.res_time_exp.xy;
    let a = a_uv * res - vec2<f32>(0.5, 0.5);
    let b = b_uv * res - vec2<f32>(0.5, 0.5);
    let d = b - a;
    let rr = 1.0 / max(1.0e-8, dot(d, d));
    let rad = 0.5 * width_norm * res.y;
    let p = px - a;
    let dist = length(p - d * clamp(dot(p, d) * rr, 0.0, 1.0));
    return clamp(rad + 0.5 - dist, 0.0, 1.0) - clamp(0.5 - rad - dist, 0.0, 1.0);
}

fn apply_stroke(color: vec3<f32>, px: vec2<f32>, a_uv: vec2<f32>, b_uv: vec2<f32>, width_norm: f32, ink: vec3<f32>, opacity: f32) -> vec3<f32> {
    if (opacity <= 0.0) {
        return color;
    }
    let cov = stroke_coverage(px, a_uv, b_uv, width_norm);
    return mix(color, ink, cov * opacity);
}

// Exact revealEdge() double-stroke HDR gold wipe divider (film.cpp)
fn apply_reveal_edge(color: vec3<f32>, px: vec2<f32>, wipe: f32) -> vec3<f32> {
    if (wipe <= 0.0 || wipe >= 1.0) {
        return color;
    }
    let x = 1.105 * wipe;
    let a = vec2<f32>(x, 0.0);
    let b = vec2<f32>(x - 0.105, 1.0);
    var c = apply_stroke(color, px, a, b, 0.0034, GOLD, 0.026);
    c = apply_stroke(c, px, a, b, 0.00085, GOLD, 0.58);
    return c;
}

// Exact onboardStock() exposure, glare shoulder & foliage desaturation (film_print.hpp)
fn onboard_stock(color: vec3<f32>, depth_m: f32) -> vec3<f32> {
    var c = max(color, vec3<f32>(0.0));
    let l = luminance(c);
    let cabin = 1.0
        + mix(0.649, 0.405, ease(0.012, 0.066, l))
            * ease(0.0002, 0.006, l)
            * ease(0.55, 0.09, l);
    var road = 1.28 + 0.365 * ease(0.052, 0.49, l);
    let exterior = ease(1.54, 2.18, depth_m);
    let glare = max(0.0, l - 0.52);
    road = road / (1.0 + 0.145 * glare * glare / (0.26 + glare));
    let foliage = ease(0.025, 0.29, (c.y - c.z) / (l + 0.013));
    let shadow = 1.0 - ease(0.027, 0.46, l);
    c = mix(c, vec3<f32>(l), 0.034 + (0.142 + exterior * 0.073) * foliage + 0.038 * shadow);
    c = c * vec3<f32>(0.981, 0.998, 1.024)
        * (0.8408964 * (1.0 - 0.066 * shadow) * mix(cabin, road, exterior));
    return max(c, vec3<f32>(0.0));
}

// Calibrate analytical unshadowed SelectiveClayBeat4 (inspection.wgsl mode 6) to match
// path-traced roof-shadowed cabin / overcast exterior clay (f1089.jpg, f0442.jpg).
fn sculpt_clay_onboard(color: vec3<f32>, depth_m: f32) -> vec3<f32> {
    let c = max(color, vec3<f32>(0.0));
    let exterior = ease(1.54, 2.18, depth_m);
    let gain = mix(0.64, 0.94, exterior);
    return pow(c, vec3<f32>(1.45)) * gain;
}

// Calibrate studio macro SelectiveClayBeat4 (Beat 4 binnacle / hand clay, frame_0781.jpg).
fn sculpt_clay_studio(color: vec3<f32>) -> vec3<f32> {
    return max(color, vec3<f32>(0.0)) * vec3<f32>(0.42, 0.46, 0.49);
}

// 4-tap supersampled texture fetch inside the projected card (film_card.hpp)
fn fetch_card_4tap(tex: texture_2d<f32>, q: vec2<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(tex, 0));
    let src_size = max(dims, vec2<f32>(1.0));
    let d_uv = u.card_size.zw / src_size;
    let c00 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>(-d_uv.x, -d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let c10 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>( d_uv.x, -d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let c01 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>(-d_uv.x,  d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let c11 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>( d_uv.x,  d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    return 0.25 * (c00 + c10 + c01 + c11);
}

// ============================================================================
// Helper: Direct GPU Slot Copy (Rgba16Float HDR plate caching, optional onboardStock)
// ============================================================================

@fragment
fn fs_blit_copy_single(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let res = u.res_time_exp.xy;
    let px_f = floor(in.uv * res);
    let uv = (px_f + vec2<f32>(0.5, 0.5)) / res;
    var c = textureSampleLevel(plate_primary, samp, uv, 0.0).rgb;
    if (flag_set(32u)) {
        let depth_m = sample_depth_m_single(px_f, uv);
        c = onboard_stock(c, depth_m);
    }
    return vec4<f32>(max(c, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_blit_copy_msaa(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let res = u.res_time_exp.xy;
    let px_f = floor(in.uv * res);
    let uv = (px_f + vec2<f32>(0.5, 0.5)) / res;
    var c = textureSampleLevel(plate_primary, samp, uv, 0.0).rgb;
    if (flag_set(32u)) {
        let depth_m = sample_depth_m_msaa(px_f, uv);
        c = onboard_stock(c, depth_m);
    }
    return vec4<f32>(max(c, vec3<f32>(0.0)), 1.0);
}

// ============================================================================
// Helper: Temporal Shutter Subframe Accumulation (hardware additive blend)
// ============================================================================

@fragment
fn fs_accum_add(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(plate_primary, samp, in.uv, 0.0).rgb;
    let weight = u.res_time_exp.w;
    return vec4<f32>(max(c, vec3<f32>(0.0)) * weight, 1.0);
}

// ============================================================================
// Stage 1: Scene-Linear HDR Beat Compositor (fs_compose_single / fs_compose_msaa)
// ============================================================================

fn compose_impl(in: FullscreenVertexOutput, depth_m: f32) -> vec4<f32> {
    let res = u.res_time_exp.xy;
    let mode = u.film_meta.x;
    let is_clay = flag_set(1u);
    let px = in.uv * res - vec2<f32>(0.5, 0.5);
    let px_f = floor(in.uv * res);
    let uv = (px_f + vec2<f32>(0.5, 0.5)) / res;

    let primary = textureSampleLevel(plate_primary, samp, uv, 0.0).rgb;

    var out_rgb = primary;

    if (mode == 0u) {
        // --------------------------------------------------------------------
        // Beats 1, 6b, 7: Onboard Beauty + exact onboardStock + Real Road/Droplets + HDR Title
        // --------------------------------------------------------------------
        if (!is_clay) {
            out_rgb = onboard_stock(out_rgb, depth_m);

            // Beat 6b: blend REAL captured ReplayPass::Road (filmMeter) plate by exact pulse()
            let ground_water = u.origin_water.w;
            if (ground_water > 0.0005) {
                let road_dims = textureDimensions(plate_secondary, 0);
                if (road_dims.x > 1u) {
                    let road_plate = textureSampleLevel(plate_secondary, samp, uv, 0.0).rgb;
                    out_rgb = mix(out_rgb, road_plate, ground_water);
                }
            }

            // Beat 6b: blend REAL captured ReplayPass::Droplets plate by exact pulse()
            let glass_cyan = u.origin_water.z;
            if (glass_cyan > 0.0005) {
                let drop_dims = textureDimensions(aov_albedo, 0);
                if (drop_dims.x > 1u) {
                    let drop_plate = textureSampleLevel(aov_albedo, samp, uv, 0.0).rgb;
                    out_rgb = mix(out_rgb, drop_plate, glass_cyan);
                }
            }

            // Beat 7 Title Card dim & HDR Keel-stroke overlay (F1231..=1350, blooms through Diffusion!)
            if (flag_set(8u)) {
                let dim_amount = u.rebuild_key_dim.w;
                if (dim_amount > 0.0) {
                    out_rgb = out_rgb * (u.title_params.x / (1.0 + u.title_params.y * luminance(out_rgb)));
                }
                let title_sample = textureSampleLevel(aux_plate_or_title, samp, uv, 0.0);
                out_rgb = mix(out_rgb, title_sample.rgb, clamp(title_sample.a * u.title_params.z, 0.0, 1.0));
            }
        }
    } else if (mode == 1u) {
        // --------------------------------------------------------------------
        // Beats 2 & 3: Studio + StudioWire + HDR Gold Sight-Lines + 3D Projective 5-Band Card
        // --------------------------------------------------------------------
        let peel = u.card_params.x;
        let scan = u.card_params.y;
        let sight_alpha = u.card_params.z;
        let reveal = u.card_params.w;

        let p0 = u.plane01.xy;
        let p1 = u.plane01.zw;
        let p2 = u.plane23.xy;
        let p3 = u.plane23.zw;

        if (!is_clay) {
            // Exact film_card.hpp::studioWire background shade (StudioWireframeOverlay renders the 3D wire mesh)
            let shade = mix(0.247, 0.92, reveal);
            out_rgb = out_rgb * shade;

            // Four HDR gold sight-lines from camera(mount) to card corners (occluded by card)
            if (sight_alpha > 0.0) {
                let origin = u.origin_water.xy;
                out_rgb = apply_stroke(out_rgb, px, origin, p0, 0.0037, GOLD, sight_alpha * 0.026);
                out_rgb = apply_stroke(out_rgb, px, origin, p0, 0.00083, GOLD, sight_alpha * 0.47);
                out_rgb = apply_stroke(out_rgb, px, origin, p1, 0.0037, GOLD, sight_alpha * 0.026);
                out_rgb = apply_stroke(out_rgb, px, origin, p1, 0.00083, GOLD, sight_alpha * 0.47);
                out_rgb = apply_stroke(out_rgb, px, origin, p2, 0.0037, GOLD, sight_alpha * 0.026);
                out_rgb = apply_stroke(out_rgb, px, origin, p2, 0.00083, GOLD, sight_alpha * 0.47);
                out_rgb = apply_stroke(out_rgb, px, origin, p3, 0.0037, GOLD, sight_alpha * 0.026);
                out_rgb = apply_stroke(out_rgb, px, origin, p3, 0.00083, GOLD, sight_alpha * 0.47);
            }
        }

        // Projective homography Warp::uv({uv.x, uv.y, 1.0})
        let pt = vec3<f32>(uv.x, uv.y, 1.0);
        let w_inv = 1.0 / dot(pt, u.warp_w.xyz);
        let q = vec2<f32>(dot(pt, u.warp_u.xyz) * w_inv, dot(pt, u.warp_v.xyz) * w_inv);

        let size_x = u.card_size.x;
        let size_y = u.card_size.y;
        let margin = min(min(q.x, 1.0 - q.x) * size_x, min(q.y, 1.0 - q.y) * size_y);

        let card_dims = textureDimensions(plate_secondary, 0);
        if (margin > -0.5 && card_dims.x > 1u) {
            var card_c: vec3<f32>;
            if (flag_set(2u) && !is_clay) {
                // Beat 2: Exact 5-band diagonal breakdown sweep (film_card.hpp:116-135)
                let offset = scan - q.x - 0.17 * (q.y - 0.5);
                let band = i32(floor(offset * 4.0));
                if (band == 0) {
                    // Band 0: REAL FirstBounce plate
                    let d0 = textureDimensions(aux_plate_or_title, 0);
                    card_c = select(fetch_card_4tap(plate_secondary, q), fetch_card_4tap(aux_plate_or_title, q), d0.x > 1u);
                } else if (band == 1) {
                    // Band 1: REAL unfogged Albedo plate
                    let d1 = textureDimensions(aov_albedo, 0);
                    card_c = select(fetch_card_4tap(plate_secondary, q), fetch_card_4tap(aov_albedo, q), d1.x > 1u);
                } else if (band == 2) {
                    // Band 2: REAL FilmNormals plate (already [0..1] w/ exact sky miss 0.015,0.022,0.024)
                    let d2 = textureDimensions(aov_normal, 0);
                    card_c = select(vec3<f32>(0.015, 0.022, 0.024), fetch_card_4tap(aov_normal, q), d2.x > 1u);
                } else if (band == 3) {
                    // Band 3: REAL SelectiveClayBeat4 plate (sculpted to match path-traced clay)
                    let d3 = textureDimensions(aov_clay, 0);
                    card_c = select(
                        fetch_card_4tap(plate_secondary, q),
                        sculpt_clay_onboard(fetch_card_4tap(aov_clay, q), 1.85),
                        d3.x > 1u,
                    );
                } else {
                    // Band 4 (default): REAL F390 onboard negative (onboardStock already baked)
                    card_c = fetch_card_4tap(plate_secondary, q);
                }
                let edge_band = clamp(round(offset * 4.0), 0.0, 4.0) * 0.25;
                let width_px = abs(offset - edge_band) * size_x;
                card_c = mix(card_c, GOLD, 0.66 * clamp(0.5 + 0.00051 * res.y - width_px, 0.0, 1.0));
            } else {
                // Beat 3: Live moving f-90 onboard negative
                card_c = fetch_card_4tap(plate_secondary, q);
            }
            out_rgb = mix(out_rgb, card_c, clamp(0.5 + margin, 0.0, 1.0));
        }

        // HDR gold card frame & 8 corner L-brackets (drawn over card)
        if (!is_clay && peel > 0.0) {
            var corners = array<vec2<f32>, 4>(p0, p1, p2, p3);
            for (var i: i32 = 0; i < 4; i = i + 1) {
                let a = corners[i];
                let b = corners[(i + 1) % 4];
                out_rgb = apply_stroke(out_rgb, px, a, b, 0.0034, GOLD, 0.044 * peel);
                out_rgb = apply_stroke(out_rgb, px, a, b, 0.00113, GOLD, 0.52 * peel);

                let d1 = corners[(i + 1) % 4] - a;
                let span1 = length(d1 * vec2<f32>(16.0 / 9.0, 1.0));
                out_rgb = apply_stroke(out_rgb, px, a, a + d1 * (0.0205 / max(1.0e-5, span1)), 0.00304, GOLD, 0.97 * peel);

                let d3 = corners[(i + 3) % 4] - a;
                let span3 = length(d3 * vec2<f32>(16.0 / 9.0, 1.0));
                out_rgb = apply_stroke(out_rgb, px, a, a + d3 * (0.0205 / max(1.0e-5, span3)), 0.00304, GOLD, 0.97 * peel);
            }
        }
    } else if (mode == 2u) {
        // --------------------------------------------------------------------
        // Beat 4: TRUE Dual-Plate Diagonal SelectiveClayBeat4 -> Beauty Wipe (binnacle & hand)
        // --------------------------------------------------------------------
        let wipe = u.grade.z;
        if (!is_clay) {
            if (wipe <= 0.001) {
                out_rgb = sculpt_clay_studio(primary);
            } else {
                let clay_dims = textureDimensions(plate_secondary, 0);
                if (flag_set(16u) && clay_dims.x > 1u) {
                    let clay_rgb = sculpt_clay_studio(textureSampleLevel(plate_secondary, samp, uv, 0.0).rgb);
                    let is_grey_side = (uv.x + 0.105 * uv.y) > (1.105 * wipe);
                    out_rgb = select(primary, clay_rgb, is_grey_side);
                }
                out_rgb = apply_reveal_edge(out_rgb, px, wipe);
            }
        }
    } else if (mode == 3u) {
        // --------------------------------------------------------------------
        // Beat 5: Studio Chassis Orbit (SelectiveClayBeat5 pass-through)
        // --------------------------------------------------------------------
        out_rgb = primary;
    } else if (mode == 4u) {
        // --------------------------------------------------------------------
        // Beat 6a: TRUE Dual-Plate Stage Rebuild Handover (F1051..=1110, film.cpp:39-101)
        //   plate_primary   = REBUILD open-rig WireframeLattice / SelectiveClayBeat5 plate
        //   plate_secondary = ONBOARD shelled beauty plate (onboardStock baked when captured)
        //   aov_clay        = ONBOARD shelled SelectiveClayBeat4 plate (raw clay, depth-sculpted here)
        // --------------------------------------------------------------------
        let cover = u.rebuild_params.x;
        let paint = u.rebuild_params.y;

        var plate1 = primary;
        if (cover > 0.0) {
            let b_dims = textureDimensions(plate_secondary, 0);
            let c_dims = textureDimensions(aov_clay, 0);
            var plate2 = plate1;
            if (c_dims.x > 1u) {
                plate2 = sculpt_clay_onboard(textureSampleLevel(aov_clay, samp, uv, 0.0).rgb, depth_m);
            }
            if (!is_clay && paint > 0.0 && b_dims.x > 1u) {
                let onboard_beauty = textureSampleLevel(plate_secondary, samp, uv, 0.0).rgb;
                let front = 1.105 * paint - 0.105 * uv.y;
                let on_paint_side = uv.x <= front;
                plate2 = select(plate2, onboard_beauty, on_paint_side);
                plate2 = apply_reveal_edge(plate2, px, paint);
            }
            out_rgb = mix(plate1, plate2, cover);
        } else {
            out_rgb = plate1;
        }
    }

    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_compose_single(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let res = u.res_time_exp.xy;
    let px_f = floor(in.uv * res);
    let uv = (px_f + vec2<f32>(0.5, 0.5)) / res;
    let depth_m = sample_depth_m_single(px_f, uv);
    return compose_impl(in, depth_m);
}

@fragment
fn fs_compose_msaa(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let res = u.res_time_exp.xy;
    let px_f = floor(in.uv * res);
    let uv = (px_f + vec2<f32>(0.5, 0.5)) / res;
    let depth_m = sample_depth_m_msaa(px_f, uv);
    return compose_impl(in, depth_m);
}

// ============================================================================
// Stage 2: Exact Diffusion Halation Filter (film_print.hpp::Diffusion)
// ============================================================================

@fragment
fn fs_halation_extract(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let texel = 1.0 / max(u.res_time_exp.xy, vec2<f32>(1.0));
    let step_px = max(2.0, floor(u.res_time_exp.y / 270.0));
    let half_off = 0.25 * step_px * texel;

    var sum = vec3<f32>(0.0);
    var offsets = array<vec2<f32>, 4>(
        vec2<f32>(-half_off.x, -half_off.y),
        vec2<f32>( half_off.x, -half_off.y),
        vec2<f32>(-half_off.x,  half_off.y),
        vec2<f32>( half_off.x,  half_off.y),
    );
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let c = textureSampleLevel(plate_primary, samp, clamp(in.uv + offsets[i], vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
        let v = luminance(c);
        if (v > 0.36) {
            sum = sum + c * clamp((v - 0.36) * 1.73, 0.0, 1.0);
        }
    }
    return vec4<f32>(sum * 0.25, 1.0);
}

@fragment
fn fs_halation_blur(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    var weights = array<f32, 9>(0.015, 0.048, 0.112, 0.2, 0.25, 0.2, 0.112, 0.048, 0.015);
    let dims = vec2<f32>(textureDimensions(plate_primary, 0));
    let inv_dims = 1.0 / max(dims, vec2<f32>(1.0));
    let pass_kind = u.film_meta.w;
    let stride = u.grade.w;

    let axis = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), pass_kind == 1u);
    var g = vec3<f32>(0.0);
    for (var i: i32 = -4; i <= 4; i = i + 1) {
        let sample_uv = clamp(in.uv + axis * (f32(i) * stride) * inv_dims, vec2<f32>(0.0), vec2<f32>(1.0));
        g = g + textureSampleLevel(plate_primary, samp, sample_uv, 0.0).rgb * weights[i + 4];
    }

    if (pass_kind == 3u) {
        // Round 1 vertical combine: wide = g * (0.024, 0.020, 0.019) + narrow_glow * 0.033
        let narrow = textureSampleLevel(plate_secondary, samp, in.uv, 0.0).rgb;
        g = g * vec3<f32>(0.024, 0.02, 0.019) + narrow * 0.033;
    }

    return vec4<f32>(g, 1.0);
}

// ============================================================================
// Stage 4: Exact Photographic Print Finish (film_print.hpp::finish)
// ============================================================================

fn hash_bits(v_in: u32) -> u32 {
    var v = v_in;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    return v ^ (v >> 16u);
}

fn emulsion_srgb_channel(x: f32) -> f32 {
    // Analytic filmic shoulder & toe from film_print.hpp::Emulsion (domain [0, 8])
    let xc = clamp(x, 0.0, 8.0);
    let f = xc * (xc + 0.127) / (xc * (xc + 0.616) + 0.121);
    if (f <= 0.0031308) {
        return 12.92 * f;
    }
    return 1.055 * pow(f, 1.0 / 2.4) - 0.055;
}

fn srgb_to_linear_channel(s: f32) -> f32 {
    if (s <= 0.04045) {
        return s / 12.92;
    }
    return pow((s + 0.055) / 1.055, 2.4);
}

@fragment
fn fs_finish(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let res = u.res_time_exp.xy;
    let w_u = max(1u, u32(res.x));
    let frame = u.film_meta.y;
    let is_clay = flag_set(1u);
    let output_linear = flag_set(4u);

    let physical = u.grade.x; // overcast [0..1]
    let fade = u.grade.y;
    let exposure = u.res_time_exp.w * mix(0.99, 1.08, physical);
    let lift = select(
        mix(vec3<f32>(0.992, 1.004, 1.019), vec3<f32>(0.982, 1.012, 0.994), physical),
        vec3<f32>(1.0, 1.0, 1.0),
        is_clay,
    );

    let px_f = floor(in.uv * res);
    let uv = (px_f + vec2<f32>(0.5, 0.5)) / res;
    let u_off = uv.x - 0.5;
    let v_off = uv.y - 0.5;
    let edge = u_off * u_off + 0.69 * v_off * v_off;
    let iris = 1.0 - (0.28 + 0.18 * physical) * edge - 0.52 * edge * edge;

    let base = textureSampleLevel(plate_primary, samp, uv, 0.0).rgb;
    let wide = textureSampleLevel(glow_tex, samp, uv, 0.0).rgb;

    var c = (base * 0.986 + wide) * lift * (exposure * iris);
    let l = luminance(c);
    c = mix(c, vec3<f32>(l), 0.025 - 0.067 * physical);

    // Deterministic sensor pattern + frame-varying triangular film grain (in 0..255 sRGB scale)
    let k = u32(px_f.x) + u32(px_f.y) * w_u;
    let v0 = hash_bits(k + 11571u);
    let v1 = hash_bits(k + frame * 0x9e3779b9u);
    let grain_255 = (f32((v0 & 65535u) + (v0 >> 16u)) - 65535.0) * (1.22 / 65535.0)
                  + (f32((v1 & 65535u) + (v1 >> 16u)) - 65535.0) * (1.76 / 65535.0);
    let grain = grain_255 / 255.0;

    var srgb = vec3<f32>(
        emulsion_srgb_channel(c.x),
        emulsion_srgb_channel(c.y),
        emulsion_srgb_channel(c.z),
    );
    srgb = clamp((srgb + vec3<f32>(grain)) * fade, vec3<f32>(0.0), vec3<f32>(1.0));

    if (output_linear) {
        let lin = vec3<f32>(
            srgb_to_linear_channel(srgb.x),
            srgb_to_linear_channel(srgb.y),
            srgb_to_linear_channel(srgb.z),
        );
        return vec4<f32>(lin, 1.0);
    }
    return vec4<f32>(srgb, 1.0);
}
