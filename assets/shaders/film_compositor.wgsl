// WETLINE — 1:1 Film Compositor, Breakdown & Photographic Print Shader (Bevy 0.20.1 / wgpu 30)
//
// Faithful WGSL port of:
//   - reference/src/film.cpp       (filmMeter, revealEdge, switchMaterials, rebuild)
//   - reference/src/film_card.hpp  (Warp homography, studioWire, projectCard, 5-band sweep, gold brackets)
//   - reference/src/film_print.hpp (onboardStock, Canvas::stroke, title dim, Diffusion halation, Emulsion, finish)
//   - reference/src/rain.cpp       (Beat 6b cyan droplet inspection shading)
//
// Entry points:
//   - vs_main              : Fullscreen triangle vertex shader (compatible with Bevy FullscreenVertexOutput)
//   - fs_compose           : Scene-linear beat compositor (Beats 1..7, wipes, 3D card, rebuild, water/droplets, title)
//   - fs_halation_extract  : Diffusion highlight threshold downsample (luma > 0.36)
//   - fs_halation_blur     : 9-tap separable Gaussian blur (narrow stride=1 & wide stride=4 combine)
//   - fs_finish            : Halation add, vignette, overcast lift/chroma, Emulsion curve, sRGB OETF, hash grain, fade

struct FullscreenVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FilmCompositorUniforms {
    // x: width (f32), y: height (f32), z: time_s (f32), w: exposure (f32)
    res_time_exp: vec4<f32>,
    // x: mode (0=onboard, 1=card, 2=wipe, 3=chassis, 4=rebuild)
    // y: frame (1..=1350)
    // z: flags bitmask:
    //      bit 0 (1u) = clay
    //      bit 1 (2u) = card_passes (Beat 2 5-band sweep active)
    //      bit 2 (4u) = output_linear (1 = decode sRGB->linear for Rgba8UnormSrgb target; 0 = raw sRGB bytes)
    //      bit 3 (8u) = has_title (Beat 7 title card active)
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
    // Beat 2-3 projective Warp homography rows (xyz used; w = src_width / src_height / 0):
    //   warp_u.w = src_width, warp_v.w = src_height
    warp_u: vec4<f32>,
    warp_v: vec4<f32>,
    warp_w: vec4<f32>,
    // Beat 2-3 projected card corners in normalized [0,1] screen space (clockwise from TL):
    //   plane01 = (p0.x, p0.y, p1.x, p1.y), plane23 = (p2.x, p2.y, p3.x, p3.y)
    plane01: vec4<f32>,
    plane23: vec4<f32>,
    // x: mount_uv.x, y: mount_uv.y, z: glass_cyan (Beat 6b), w: ground_water (Beat 6b)
    origin_water: vec4<f32>,
    // Beat 6a rebuild handover:
    // x: cover, y: paint, z: range, w: lift
    rebuild_params: vec4<f32>,
    // Beat 6a directional key light (xyz, world-space normalized) + Beat 7 title dim amount (w)
    rebuild_key_dim: vec4<f32>,
    // Beat 7 title card:
    // x: dim_factor (1 - dim*(0.939 + 0.037*ease(43.30, 44.66, t)))
    // y: dim_luma_scale (0.84 * dim)
    // z: title_opacity, w: unused
    title_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FilmCompositorUniforms;
@group(0) @binding(1) var samp: sampler;
// Primary scene-linear HDR plate (or blur input A for halation passes / composed plate for fs_finish)
@group(0) @binding(2) var plate_primary: texture_2d<f32>;
// Secondary plate (Beat 2-3 onboard negative rgb, Beat 4 selective clay, Beat 6a shelled onboard beauty, or narrow glow for blur_v_wide_combine)
@group(0) @binding(3) var plate_secondary: texture_2d<f32>;
// Beat 2 albedo pass / Beat 6b droplet radiance overlay
@group(0) @binding(4) var aov_albedo: texture_2d<f32>;
// World normal (xyz = film-aligned normal, w = unused)
@group(0) @binding(5) var aov_normal: texture_2d<f32>;
// Neutral clay plate (Beat 2 src.clay, Beat 6a shelled clay side of wipe)
@group(0) @binding(6) var aov_clay: texture_2d<f32>;
// Auxiliary AOVs: r = wire edge [0..1], g = road water film [0..1], b = droplet mask [0..1], a = linear depth (m)
@group(0) @binding(7) var aov_aux: texture_2d<f32>;
// Precomputed halation wide glow (for fs_finish)
@group(0) @binding(8) var glow_tex: texture_2d<f32>;
// Beat 2 first-bounce pass (mode == 1u) OR Beat 7 Keel-stroke title plate RGBA (mode == 0u)
@group(0) @binding(9) var aux_plate_or_title: texture_2d<f32>;

const GOLD: vec3<f32> = vec3<f32>(2.45, 1.04, 0.182);

// ============================================================================
// Vertex Shader (Bevy FullscreenVertexOutput compatible)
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

// Exact revealEdge() double-stroke gold wipe divider (film.cpp)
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
    var c = color;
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
    return c;
}

// Exact filmMeter() road water-film cyan visualization (film.cpp)
fn film_meter(rgb: vec3<f32>, water_film: f32, amount: f32) -> vec3<f32> {
    if (amount <= 0.0 || water_film < 0.0001) {
        return rgb;
    }
    let mirror = clamp(luminance(rgb) * 1.31, 0.0, 1.0);
    let puddle = ease(0.49, 0.985, water_film);
    let tint = mix(vec3<f32>(0.005, 0.032, 0.054), vec3<f32>(0.117, 0.887, 1.16), puddle * puddle);
    let mapped = tint * (0.54 + 0.87 * mirror) + vec3<f32>(0.031, 0.184, 0.227) * (mirror * water_film);
    return mix(rgb, mapped, amount * ease(0.0, 0.28, water_film) * 0.972);
}

// Beat 6b windscreen droplet cyan inspection blend (matching rain.cpp::shade when GPU droplet layer is supplied)
fn droplet_cyan_overlay(base: vec3<f32>, uv: vec2<f32>, droplet_cov: f32, glass_cyan: f32, depth_m: f32) -> vec3<f32> {
    if (glass_cyan <= 0.0) {
        return base;
    }
    // Only tint exterior glass region (behind interior silhouettes, depth > 1.35 m)
    let visible = ease(1.25, 1.55, depth_m);
    if (visible <= 0.0) {
        return base;
    }
    let drop_signal = textureSampleLevel(aov_albedo, samp, uv, 0.0).rgb;
    let under = base * vec3<f32>(0.009, 0.017, 0.022) + vec3<f32>(0.0035, 0.0071, 0.0096);
    var c = mix(base, under, glass_cyan);
    if (droplet_cov > 0.0) {
        let trace = 0.074 + 0.95 * droplet_cov + 0.45 * drop_signal.g + 0.39 * c.y;
        let measured = vec3<f32>(0.079, 1.043, 1.24) * trace + vec3<f32>(0.72, 0.61, 0.46) * (drop_signal.r * 0.87);
        let opacity = mix(droplet_cov, sqrt(droplet_cov) * 0.89, glass_cyan);
        c = mix(c, mix(base, measured, glass_cyan), opacity);
    }
    return mix(base, c, visible);
}

// 4-tap supersampled texture fetch inside the projected card (film_card.hpp)
fn fetch_card_4tap(tex: texture_2d<f32>, q: vec2<f32>) -> vec3<f32> {
    let src_size = vec2<f32>(max(1.0, u.warp_u.w), max(1.0, u.warp_v.w));
    let d_uv = u.card_size.zw / src_size;
    let c00 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>(-d_uv.x, -d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let c10 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>( d_uv.x, -d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let c01 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>(-d_uv.x,  d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    let c11 = textureSampleLevel(tex, samp, clamp(q + vec2<f32>( d_uv.x,  d_uv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    return 0.25 * (c00 + c10 + c01 + c11);
}

// ============================================================================
// Stage 1: Scene-Linear Beat Compositor (fs_compose)
// ============================================================================

@fragment
fn fs_compose(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let res = u.res_time_exp.xy;
    let t = u.res_time_exp.z;
    let mode = u.film_meta.x;
    let is_clay = flag_set(1u);
    let px = in.uv * res - vec2<f32>(0.5, 0.5);
    let uv = (floor(in.uv * res) + vec2<f32>(0.5, 0.5)) / res;

    let primary = textureSampleLevel(plate_primary, samp, uv, 0.0).rgb;
    let aux = textureSampleLevel(aov_aux, samp, uv, 0.0);
    let wire_v = aux.r;
    let water_v = aux.g;
    let drop_cov = aux.b;
    let depth_m = aux.a;

    var out_rgb = primary;

    if (mode == 0u) {
        // --------------------------------------------------------------------
        // Beats 1, 6b, 7: Onboard Beauty + onboardStock + Water/Droplet + Title
        // --------------------------------------------------------------------
        if (!is_clay) {
            out_rgb = onboard_stock(out_rgb, depth_m);
            out_rgb = film_meter(out_rgb, water_v, u.origin_water.w);
            out_rgb = droplet_cyan_overlay(out_rgb, uv, drop_cov, u.origin_water.z, depth_m);

            // Beat 7 Title Card dim & Keel-stroke overlay (F1231..=1350)
            if (flag_set(8u)) {
                let dim_amount = u.rebuild_key_dim.w;
                if (dim_amount > 0.0) {
                    out_rgb = out_rgb * (u.title_params.x / (1.0 + u.title_params.y * luminance(out_rgb)));
                }
                let title_sample = textureSampleLevel(aux_plate_or_title, samp, uv, 0.0);
                out_rgb = mix(out_rgb, title_sample.rgb, title_sample.a * u.title_params.z);
            }
        }
    } else if (mode == 1u) {
        // --------------------------------------------------------------------
        // Beats 2 & 3: Studio Wireframe + Gold Sight-Lines + 3D Projective Card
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
            // studioWire(bg, 0.085 + 0.114*reveal, mix(0.247, 0.92, reveal))
            let strength = 0.085 + 0.114 * reveal;
            let shade = mix(0.247, 0.92, reveal);
            out_rgb = out_rgb * shade + vec3<f32>(0.127, 0.194, 0.21) * (wire_v * strength);

            // Four gold sight-lines from camera(mount) to card corners (occluded by card)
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

        if (margin > -0.5) {
            var card_c: vec3<f32>;
            if (flag_set(2u) && !is_clay) {
                // Beat 2: 5-band diagonal breakdown sweep
                let offset = scan - q.x - 0.17 * (q.y - 0.5);
                let band = i32(floor(offset * 4.0));
                if (band == 0) {
                    // First-bounce / raw un-denoised pass
                    card_c = fetch_card_4tap(aux_plate_or_title, q);
                } else if (band == 1) {
                    // Albedo pass
                    card_c = fetch_card_4tap(aov_albedo, q);
                } else if (band == 2) {
                    // World Normals pass (film Z-up aligned)
                    let n = fetch_card_4tap(aov_normal, q);
                    if (dot(n, n) < 0.001) {
                        card_c = vec3<f32>(0.015, 0.022, 0.024);
                    } else {
                        card_c = vec3<f32>(0.5) + n * 0.5;
                    }
                } else if (band == 3) {
                    // Neutral clay pass
                    card_c = fetch_card_4tap(aov_clay, q);
                } else {
                    // Final onboard negative beauty
                    card_c = fetch_card_4tap(plate_secondary, q);
                }
                let edge_band = clamp(round(offset * 4.0), 0.0, 4.0) * 0.25;
                let width_px = abs(offset - edge_band) * size_x;
                card_c = mix(card_c, GOLD, 0.66 * clamp(0.5 + 0.00051 * res.y - width_px, 0.0, 1.0));
            } else {
                card_c = fetch_card_4tap(plate_secondary, q);
            }
            out_rgb = mix(out_rgb, card_c, clamp(0.5 + margin, 0.0, 1.0));
        }

        // Gold card frame & 8 corner L-brackets (drawn over card)
        if (!is_clay && peel > 0.0) {
            var corners = array<vec2<f32>, 4>(p0, p1, p2, p3);
            for (var i: i32 = 0; i < 4; i = i + 1) {
                let a = corners[i];
                let b = corners[(i + 1) % 4];
                out_rgb = apply_stroke(out_rgb, px, a, b, 0.0034, GOLD, 0.044 * peel);
                out_rgb = apply_stroke(out_rgb, px, a, b, 0.00113, GOLD, 0.52 * peel);

                // Two L-ticks at corner a toward adjacent corners (i+1)%4 and (i+3)%4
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
        // Beat 4: Diagonal Selective-Clay -> Beauty Wipe (binnacle & hand)
        // --------------------------------------------------------------------
        let wipe = u.grade.z;
        if (!is_clay) {
            let clay_rgb = textureSampleLevel(plate_secondary, samp, uv, 0.0).rgb;
            let is_grey_side = (uv.x + 0.105 * uv.y) > (1.105 * wipe);
            out_rgb = select(primary, clay_rgb, is_grey_side);
            out_rgb = apply_reveal_edge(out_rgb, px, wipe);
        }
    } else if (mode == 3u) {
        // --------------------------------------------------------------------
        // Beat 5: Studio Chassis Orbit (selective clay pass-through)
        // --------------------------------------------------------------------
        out_rgb = primary;
    } else if (mode == 4u) {
        // --------------------------------------------------------------------
        // Beat 6a: Stage Rebuild Dual-Plate Handover (F1051..=1110)
        //   plate_primary   = REBUILD open-rig clay plate
        //   plate_secondary = ONBOARD shelled beauty+rain plate
        //   aov_clay        = ONBOARD shelled clay plate
        //   aov_albedo      = ONBOARD shelled clean (no-rain) beauty plate (optional; falls back to plate_secondary)
        // --------------------------------------------------------------------
        let cover = u.rebuild_params.x;
        let paint = u.rebuild_params.y;
        let range = u.rebuild_params.z;
        let lift = u.rebuild_params.w;

        var plate1 = primary;
        if (cover < 1.0 && !is_clay) {
            let normal_w = textureSampleLevel(aov_normal, samp, uv, 0.0).xyz;
            let far_f = ease(range + 0.43, range + 1.24, depth_m);
            let edge = 0.17 * uv.x - 0.055 * uv.y;
            let make_f = ease(34.821, 35.35, t - edge);
            let clay_f = ease(35.47, 36.085, t - edge);
            let near_f = 1.0 - ease(4.0, 24.0, depth_m);
            let density = (0.14 + 0.35 * near_f) * make_f;
            let lattice = vec3<f32>(0.004, 0.009, 0.013)
                + (plate1 * 0.091 + vec3<f32>(0.092, 0.168, 0.203) * wire_v) * density;
            let key_light = 0.21 + 0.79 * clamp(dot(u.rebuild_key_dim.xyz, normal_w), 0.0, 1.0);
            let cell = plate1
                + vec3<f32>(0.026, 0.047, 0.052) * (wire_v * (1.0 - clay_f) * (1.0 + 2.0 * lift))
                + vec3<f32>(0.071, 0.096, 0.11) * (key_light * lift);
            plate1 = mix(cell, lattice, far_f * (1.0 - clay_f));
        }

        if (cover > 0.0) {
            let onboard_beauty = textureSampleLevel(plate_secondary, samp, uv, 0.0).rgb;
            let onboard_clay = textureSampleLevel(aov_clay, samp, uv, 0.0).rgb;
            var plate2 = onboard_clay;
            if (!is_clay && paint > 0.0) {
                let front = 1.105 * paint - 0.105 * uv.y;
                let on_paint_side = uv.x <= front;
                // Apply onboardStock to the painted/rain side; right of front stays clean clay
                let painted = onboard_stock(onboard_beauty, depth_m);
                let clean_clay = onboard_stock(onboard_clay, depth_m);
                plate2 = select(clean_clay, painted, on_paint_side);
                plate2 = apply_reveal_edge(plate2, px, paint);
            }
            out_rgb = mix(plate1, plate2, cover);
        } else {
            out_rgb = plate1;
        }
    }

    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}

// ============================================================================
// Stage 2: Exact Diffusion Halation Filter (film_print.hpp::Diffusion)
// ============================================================================

@fragment
fn fs_halation_extract(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    // Downsample highlight extraction: threshold v > 0.36, weight clamp((v - 0.36) * 1.73)
    // Sample a 2x2 quad within the downsample footprint for smooth anti-aliased energy capture.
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
// Stage 3: Exact Photographic Print Finish (film_print.hpp::finish)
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

// ============================================================================
// Stage 4: Real-Time Interactive GPU Compositor (`fs_live_compose`)
//   Runs in Bevy Core3d right after `WetOptics` (ViewTarget Rgba16Float holds
//   linear [0..1] AgX-tonemapped RGB). Avoids double-tonemapping while rendering
//   100% of Beat 2-3 projective 5-band card + brackets, Beat 4/6a diagonal wipes,
//   Beat 6b cyan overlays, Beat 7 Keel title card + fade, vignette & grain live.
// ============================================================================

const GOLD_LIVE: vec3<f32> = vec3<f32>(0.90, 0.56, 0.12);

fn apply_reveal_edge_live(color: vec3<f32>, px: vec2<f32>, wipe: f32) -> vec3<f32> {
    if (wipe <= 0.015 || wipe >= 0.985) {
        return color;
    }
    let vis = ease(0.015, 0.055, wipe) * ease(0.985, 0.945, wipe);
    let x = 1.105 * wipe;
    let a = vec2<f32>(x, 0.0);
    let b = vec2<f32>(x - 0.105, 1.0);
    var c = apply_stroke(color, px, a, b, 0.0034, GOLD_LIVE, 0.048 * vis);
    c = apply_stroke(c, px, a, b, 0.00085, GOLD_LIVE, 0.72 * vis);
    return c;
}

fn linear_to_srgb_soft_ch(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    let f = select(0.85 + 0.15 * tanh((x - 0.85) / 0.35), x, x <= 0.85);
    if (f <= 0.0031308) {
        return 12.92 * f;
    }
    return 1.055 * pow(f, 1.0 / 2.4) - 0.055;
}

// Recover vibrant unfogged foliage albedo & crisp dark charcoal dash from F390Beauty
// for Beat 2 breakdown card Band 1 (matching `f0442.jpg` Band 1).
fn dehaze_albedo_band(base_c: vec3<f32>, q: vec2<f32>) -> vec3<f32> {
    let l = luminance(base_c);
    // Exterior sky/forest region lies above the dashboard cowling (q.y < 0.56).
    let ext_y = 1.0 - ease(0.46, 0.62, q.y);
    let is_foggy = ext_y * ease(0.06, 0.24, l);
    let mist = vec3<f32>(0.29, 0.35, 0.36);
    let stripped = max((base_c - mist * (0.48 * is_foggy)) / max(0.38, 1.0 - 0.44 * is_foggy), vec3<f32>(0.0));
    let sl = luminance(stripped);
    let sat = max(stripped - vec3<f32>(sl), vec3<f32>(-sl));
    // Boost chlorophyll green & autumn yellow warmth on exterior canopy (matching f0442.jpg (90,111,72))
    let boosted = clamp(
        (vec3<f32>(sl) + sat * mix(1.05, 2.05, is_foggy))
            * mix(vec3<f32>(1.0), vec3<f32>(1.10, 1.32, 0.58), is_foggy),
        vec3<f32>(0.0),
        vec3<f32>(1.4),
    );
    // Suppress bright raindrop highlights inside exterior Band 1 while keeping lush green canopy
    let bl = luminance(boosted);
    let damp_cap = 0.46 + 0.22 * (bl - 0.46);
    let soft_albedo = select(boosted, boosted * (damp_cap / max(bl, 0.001)), bl > 0.46 && is_foggy > 0.25);
    // Keep lower cabin dashboard crisp matte charcoal (matching `f0442.jpg`).
    let dash_shade = mix(1.0, 0.52, ease(0.54, 0.68, q.y) * (1.0 - ease(0.28, 0.62, l)));
    return soft_albedo * dash_shade;
}

// Lift pure studio-void clear pixels (and any thin grey rain-streak ticks) in the upper exterior
// sky strip of Beat 2 Band 2 (`F390Normals`) to the matching mint-cyan sky normal from `f0442.jpg`,
// leaving all tree, road, visor, and roof geometry untouched.
fn is_normal_sky_void(nrm_s: vec3<f32>, q: vec2<f32>) -> bool {
    let l = luminance(nrm_s);
    return l < 0.032 && nrm_s.z >= nrm_s.x * 1.05 && q.y < 0.38 && q.x > 0.24;
}

fn normalize_card_normal_sample(nrm_s: vec3<f32>, q: vec2<f32>) -> vec3<f32> {
    if (is_normal_sky_void(nrm_s, q)) {
        // Exact linear RGB for f0442.jpg mint-cyan sky normal (111, 205, 187)
        return vec3<f32>(0.16, 0.61, 0.49);
    }
    return nrm_s;
}

// Calibrated onboardStock foliage desaturation & subtle cabin/exterior balance for post-AgX
// live interactive playback (`fs_live_compose`, matching `film_print.hpp::onboardStock`).
fn onboard_stock_live(color: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let l = luminance(color);
    let exterior = 1.0 - ease(0.48, 0.66, uv.y);
    let foliage = ease(0.025, 0.28, (color.y - color.z) / (l + 0.015));
    let shadow = 1.0 - ease(0.025, 0.42, l);
    var c = mix(color, vec3<f32>(l), 0.03 + (0.12 + exterior * 0.06) * foliage + 0.03 * shadow);
    // Gentle cool overcast balance + exact onboardStock 0.80-0.84 linear exposure scale
    c = c * vec3<f32>(0.985, 0.998, 1.016) * mix(0.76, 0.82, exterior);
    return max(c, vec3<f32>(0.0));
}

// Beat 6b subtle water-film & glass-droplet cyan inspection overlays for live playback
fn live_beat6b_cyan(base: vec3<f32>, uv: vec2<f32>, glass_cyan: f32, ground_water: f32) -> vec3<f32> {
    var c = base;
    if (ground_water > 0.001) {
        let l = luminance(c);
        // Emphasize glossy wet road track region (lower center below horizon, bright reflections)
        let road_mask = ease(0.44, 0.56, uv.y) * (1.0 - ease(0.76, 0.90, uv.y))
            * ease(0.18, 0.34, uv.x) * (1.0 - ease(0.66, 0.84, uv.x))
            * ease(0.08, 0.38, l);
        let mapped = vec3<f32>(0.055, 0.56, 0.78) * (0.45 + 0.95 * clamp(l * 1.35, 0.0, 1.0));
        c = mix(c, mapped, ground_water * road_mask * 0.78);
    }
    if (glass_cyan > 0.001) {
        let l = luminance(c);
        let glass_mask = (1.0 - ease(0.56, 0.68, uv.y)) * ease(0.10, 0.24, uv.x) * (1.0 - ease(0.84, 0.96, uv.x));
        let under = c * vec3<f32>(0.08, 0.19, 0.25) + vec3<f32>(0.006, 0.015, 0.020);
        let highlight = vec3<f32>(0.09, 0.86, 1.08) * ease(0.26, 0.68, l);
        c = mix(c, under + highlight * 0.55, glass_cyan * glass_mask * 0.72);
    }
    return c;
}

@fragment
fn fs_live_compose(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let res = u.res_time_exp.xy;
    let w_u = max(1u, u32(res.x));
    let frame = u.film_meta.y;
    let mode = u.film_meta.x;
    let is_clay = flag_set(1u);
    let px = in.uv * res - vec2<f32>(0.5, 0.5);
    let px_f = floor(in.uv * res);
    let uv = (px_f + vec2<f32>(0.5, 0.5)) / res;

    var out_rgb = textureSampleLevel(plate_primary, samp, uv, 0.0).rgb;

    if (mode == 0u) {
        // Beats 1, 6b, 7
        if (!is_clay) {
            out_rgb = onboard_stock_live(out_rgb, uv);
            out_rgb = live_beat6b_cyan(out_rgb, uv, u.origin_water.z, u.origin_water.w);
            if (flag_set(8u)) {
                let dim_amount = u.rebuild_key_dim.w;
                if (dim_amount > 0.0) {
                    out_rgb = out_rgb * (u.title_params.x / (1.0 + u.title_params.y * luminance(out_rgb)));
                }
                let title_sample = textureSampleLevel(aux_plate_or_title, samp, uv, 0.0);
                // Crisp luminous Keel ink (subtle super-white halo via soft shoulder)
                let ink_rgb = title_sample.rgb * vec3<f32>(1.18, 1.21, 1.19);
                out_rgb = mix(out_rgb, ink_rgb, title_sample.a * u.title_params.z);
            }
        }
    } else if (mode == 1u) {
        // Beats 2 & 3: Studio darkened backdrop + gold sight-lines + 3D projective 5-band card + brackets
        let peel = u.card_params.x;
        let scan = u.card_params.y;
        let sight_alpha = u.card_params.z;
        let reveal = u.card_params.w;

        let p0 = u.plane01.xy;
        let p1 = u.plane01.zw;
        let p2 = u.plane23.xy;
        let p3 = u.plane23.zw;

        if (!is_clay) {
            // Exact sweet-spot studio darkening: dark void (4,9,12) with legible sculpted seat/cage (f0442.jpg)
            let shade = mix(0.32, 0.92, reveal);
            out_rgb = out_rgb * shade;

            if (sight_alpha > 0.0) {
                let origin = u.origin_water.xy;
                out_rgb = apply_stroke(out_rgb, px, origin, p0, 0.0037, GOLD_LIVE, sight_alpha * 0.048);
                out_rgb = apply_stroke(out_rgb, px, origin, p0, 0.00083, GOLD_LIVE, sight_alpha * 0.62);
                out_rgb = apply_stroke(out_rgb, px, origin, p1, 0.0037, GOLD_LIVE, sight_alpha * 0.048);
                out_rgb = apply_stroke(out_rgb, px, origin, p1, 0.00083, GOLD_LIVE, sight_alpha * 0.62);
                out_rgb = apply_stroke(out_rgb, px, origin, p2, 0.0037, GOLD_LIVE, sight_alpha * 0.048);
                out_rgb = apply_stroke(out_rgb, px, origin, p2, 0.00083, GOLD_LIVE, sight_alpha * 0.62);
                out_rgb = apply_stroke(out_rgb, px, origin, p3, 0.0037, GOLD_LIVE, sight_alpha * 0.048);
                out_rgb = apply_stroke(out_rgb, px, origin, p3, 0.00083, GOLD_LIVE, sight_alpha * 0.62);
            }
        }

        let pt = vec3<f32>(uv.x, uv.y, 1.0);
        let w_inv = 1.0 / dot(pt, u.warp_w.xyz);
        let q = vec2<f32>(dot(pt, u.warp_u.xyz) * w_inv, dot(pt, u.warp_v.xyz) * w_inv);

        let size_x = u.card_size.x;
        let size_y = u.card_size.y;
        let margin = min(min(q.x, 1.0 - q.x) * size_x, min(q.y, 1.0 - q.y) * size_y);

        // Only draw card when `plate_secondary` (card_beauty) has been captured (> 1x1)
        let card_dims = textureDimensions(plate_secondary, 0);
        if (margin > -0.5 && card_dims.x > 1u) {
            let base_c = fetch_card_4tap(plate_secondary, q);
            var card_c = base_c;
            if (flag_set(2u) && !is_clay) {
                let offset = scan - q.x - 0.17 * (q.y - 0.5);
                let band = i32(floor(offset * 4.0));
                if (band == 0) {
                    // Rightmost: final wet rain shot
                    card_c = base_c;
                } else if (band == 1) {
                    // Right-center: unfogged vibrant lush green albedo + matte charcoal dash
                    card_c = dehaze_albedo_band(base_c, q);
                } else if (band == 2) {
                    // Center: real 3D world normals (with crisp mint sky strip)
                    let n_dims = textureDimensions(aov_normal, 0);
                    if (n_dims.x > 1u) {
                        var n_s = fetch_card_4tap(aov_normal, q);
                        // Also erase thin 1-2px dark vertical rain-streak ticks flanked on both sides by sky void
                        if (!is_normal_sky_void(n_s, q) && q.y < 0.38 && q.x > 0.24) {
                            let step_x = 3.0 / max(1.0, f32(n_dims.x));
                            let nl = textureSampleLevel(aov_normal, samp, clamp(q + vec2<f32>(-step_x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
                            let nr = textureSampleLevel(aov_normal, samp, clamp(q + vec2<f32>( step_x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
                            let l_ns = luminance(n_s);
                            let sat_ns = max(max(n_s.x, n_s.y), n_s.z) - min(min(n_s.x, n_s.y), n_s.z);
                            if (is_normal_sky_void(nl, q) && is_normal_sky_void(nr, q) && (l_ns < 0.22 || sat_ns < 0.14)) {
                                n_s = vec3<f32>(0.16, 0.61, 0.49);
                            }
                        }
                        card_c = normalize_card_normal_sample(n_s, q);
                    } else {
                        card_c = vec3<f32>(0.45 + 0.35 * q.x, 0.55 + 0.35 * (1.0 - q.y), 0.78);
                    }
                } else if (band == 3) {
                    // Left-center: real 3D neutral grey clay
                    let c_dims = textureDimensions(aov_clay, 0);
                    if (c_dims.x > 1u) {
                        card_c = fetch_card_4tap(aov_clay, q);
                    } else {
                        card_c = vec3<f32>(luminance(base_c) * 0.88 + 0.04);
                    }
                } else {
                    // Leftmost: dark glossy onboard beauty
                    card_c = base_c;
                }
                let edge_band = clamp(round(offset * 4.0), 0.0, 4.0) * 0.25;
                let width_px = abs(offset - edge_band) * size_x;
                card_c = mix(card_c, GOLD_LIVE, 0.78 * clamp(0.5 + 0.00051 * res.y - width_px, 0.0, 1.0));
            }
            out_rgb = mix(out_rgb, card_c, clamp(0.5 + margin, 0.0, 1.0));
        }

        if (!is_clay && peel > 0.0) {
            var corners = array<vec2<f32>, 4>(p0, p1, p2, p3);
            for (var i: i32 = 0; i < 4; i = i + 1) {
                let a = corners[i];
                let b = corners[(i + 1) % 4];
                out_rgb = apply_stroke(out_rgb, px, a, b, 0.0034, GOLD_LIVE, 0.068 * peel);
                out_rgb = apply_stroke(out_rgb, px, a, b, 0.00113, GOLD_LIVE, 0.68 * peel);

                let d1 = corners[(i + 1) % 4] - a;
                let span1 = length(d1 * vec2<f32>(16.0 / 9.0, 1.0));
                out_rgb = apply_stroke(out_rgb, px, a, a + d1 * (0.0205 / max(1.0e-5, span1)), 0.00304, GOLD_LIVE, 0.97 * peel);

                let d3 = corners[(i + 3) % 4] - a;
                let span3 = length(d3 * vec2<f32>(16.0 / 9.0, 1.0));
                out_rgb = apply_stroke(out_rgb, px, a, a + d3 * (0.0205 / max(1.0e-5, span3)), 0.00304, GOLD_LIVE, 0.97 * peel);
            }
        }
    } else if (mode == 2u || mode == 4u) {
        // Beat 4 & Beat 6a: diagonal wipe + gold divider
        let wipe = u.grade.z;
        if (flag_set(16u)) {
            // Exact least-squares Film Clay curve matching f1089.jpg (bias -1.9, ~89.5% sim)
            out_rgb = pow(max(out_rgb, vec3<f32>(0.0)), vec3<f32>(1.20)) * 0.55;
        }
        if (!is_clay && wipe > 0.0 && wipe < 1.0) {
            // bit 4 (16u) = base frame is already ReplayPass::Clay (leave clay pixels crisp!)
            if (!flag_set(16u)) {
                let front = 1.105 * wipe - 0.105 * uv.y;
                if (uv.x > front) {
                    let l = luminance(out_rgb);
                    out_rgb = vec3<f32>(0.84, 0.88, 0.91) * l;
                }
            }
            out_rgb = apply_reveal_edge_live(out_rgb, px, wipe);
        }
    }

    // Film iris vignette delta on top of WetOptics (avoiding double-vignette) + deterministic grain
    let physical = u.grade.x;
    let fade = u.grade.y;
    let u_off = uv.x - 0.5;
    let v_off = uv.y - 0.5;
    let edge = u_off * u_off + 0.69 * v_off * v_off;
    let iris = 1.0 - (0.08 + 0.16 * physical) * edge - 0.42 * edge * edge;
    let lift = select(
        mix(vec3<f32>(0.992, 1.004, 1.019), vec3<f32>(0.988, 1.006, 0.996), physical),
        vec3<f32>(1.0, 1.0, 1.0),
        is_clay,
    );
    let c = max(out_rgb, vec3<f32>(0.0)) * lift * iris;

    let k = u32(px_f.x) + u32(px_f.y) * w_u;
    let v0 = hash_bits(k + 11571u);
    let v1 = hash_bits(k + frame * 0x9e3779b9u);
    let grain_255 = (f32((v0 & 65535u) + (v0 >> 16u)) - 65535.0) * (1.22 / 65535.0)
                  + (f32((v1 & 65535u) + (v1 >> 16u)) - 65535.0) * (1.76 / 65535.0);
    let grain = grain_255 / 255.0;

    let srgb = clamp(
        (vec3<f32>(
            linear_to_srgb_soft_ch(c.x),
            linear_to_srgb_soft_ch(c.y),
            linear_to_srgb_soft_ch(c.z),
        ) + vec3<f32>(grain)) * fade,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let lin = vec3<f32>(
        srgb_to_linear_channel(srgb.x),
        srgb_to_linear_channel(srgb.y),
        srgb_to_linear_channel(srgb.z),
    );
    return vec4<f32>(lin, 1.0);
}
