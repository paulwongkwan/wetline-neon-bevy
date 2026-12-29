// Wetline — Windscreen Droplet / Mud / Wiper GPU Compute Solver (Bevy 0.20.1 / wgpu 30 pure WGSL)
// 1:1 port of reference/game/src/view/drop-field.ts.
//
// Texture layout: 128 x (3 * 120) = 128 x 360 RGBA32Float ping-pong textures.
// Total slots: SLOTS = 128 * 120 = 15,360 (SILT = 8 * 128 = 1,024, RAIN = 14,336).
//   Row band 0 (y in 0..120):   a = Free bead (x, y, r, soil) | Blade parcel (a, b, -r, soil)
//   Row band 1 (y in 120..240): b = Free bead (u, v, ttl, captures) | Blade parcel (radius, side, ttl, captures)
//   Row band 2 (y in 240..360): c = Free bead (wakeX, wakeY, age, seed) | Blade parcel (start, end, age, seed)
//
// Bind group @group(0):
//   @binding(0) source_tex: texture_2d<f32>                (previous ping-pong state, Rgba32Float)
//   @binding(1) dest_tex: texture_storage_2d<rgba32float, write> (next ping-pong state)
//   @binding(2) params: DropFieldParams (uniform)
//   @binding(3) stats_out: array<vec4<f32>> (storage, read_write; length 128 * 8 = 1024 for count_droplets)

const WIDTH: u32 = 128u;
const ROWS: u32 = 120u;
const SLOTS: u32 = 15360u;
const SILT: f32 = 1024.0;
const RAIN: f32 = 14336.0;

// Slanted-pane coordinates in metres (HEIGHT = hypot(0.545, 0.63)).
const HEIGHT: f32 = 0.8330216083631925;
const HEEL: f32 = 0.095;
const TOE: f32 = 0.701;

struct DropFieldParams {
    // (rainHead, rainCount, soilHead, mudCount)
    spawn: vec4<f32>,
    // (oldAngle, newAngle, sign(delta), abs(delta))
    blade: vec4<f32>,
    // (dt, (speed/30)^2, roll * 1.9, max(0, load - 1) * 0.041)
    car: vec4<f32>,
    // (clear [0|1], seed = round(time*1000)*17, spray_side [-1|1], puddle)
    event: vec4<f32>,
    // (rainSlots, 0, 0, 0)
    budget: vec4<f32>,
};

@group(0) @binding(0) var source_tex: texture_2d<f32>;
@group(0) @binding(1) var dest_tex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(2) var<uniform> p: DropFieldParams;
@group(0) @binding(3) var<storage, read_write> stats_out: array<vec4<f32>>;

// Exact Three.js TSL PCG hash (src/nodes/math/Hash.js).
fn tsl_hash(seed: f32) -> f32 {
    let state: u32 = u32(max(seed, 0.0)) * 747796405u + 2891336453u;
    let word: u32 = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32((word >> 22u) ^ word) * (1.0 / 4294967295.0);
}

fn glsl_mod(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

fn direction(angle: f32) -> vec2<f32> {
    return vec2<f32>(sin(angle), cos(angle));
}

fn tangent_vec(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.y, -v.x);
}

fn inside_pane(pt: vec2<f32>) -> bool {
    return pt.y > 0.006
        && pt.y < (HEIGHT - 0.008)
        && abs(pt.x + 0.075) < (0.737 - pt.y * (0.075 / HEIGHT));
}

// Dispatch with workgroups (16, 15, 1) -> 128 x 120 invocations = 15,360 slots.
@compute @workgroup_size(8, 8, 1)
fn advance_droplets(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= WIDTH || gid.y >= ROWS) {
        return;
    }

    let cell = vec2<i32>(i32(gid.x), i32(gid.y));
    let id = f32(gid.y * WIDTH + gid.x);
    let rain_slots = p.budget.x;

    var a = textureLoad(source_tex, cell, 0);
    var b = textureLoad(source_tex, cell + vec2<i32>(0, i32(ROWS)), 0);
    var c = textureLoad(source_tex, cell + vec2<i32>(0, i32(ROWS * 2u)), 0);

    let dt = p.car.x;
    let wash = p.car.y;
    let init = p.event.x > 0.5;
    let muddy = id >= RAIN;
    let rain_born = (id < rain_slots)
        && (glsl_mod(id - p.spawn.x + rain_slots, rain_slots) < p.spawn.y);
    let mud_born = glsl_mod(id - RAIN - p.spawn.z + SILT, SILT) < p.spawn.w;
    let seed = id + p.event.y;

    if (init) {
        a = vec4<f32>(0.0);
        b = vec4<f32>(0.0);
        c = vec4<f32>(0.0);
    }

    let born = select(rain_born, mud_born, muddy);
    if (born) {
        let h = tsl_hash(seed);
        if (muddy) {
            // 16 related particles per mud splatter impact.
            let k = glsl_mod(id - RAIN, 16.0);
            let group = seed - k;
            let x = (tsl_hash(group + 795.0) - 0.5) * 0.73 + p.event.z * 0.086 - 0.063;
            let y = tsl_hash(group + 1557.0) * 0.329 + 0.146;
            let c73 = tsl_hash(group + 73.0);
            let core = c73 * c73 * 0.0132 + 0.0033;
            let scatter = select(
                select(tsl_hash(seed + 161.0) * 0.127, core * 0.99, k < 7.0),
                0.0,
                k < 1.0,
            );
            let jet = direction(tsl_hash(seed + 353.0) * 6.283);
            let offset = (jet * vec2<f32>(0.82, 1.14) + vec2<f32>(p.event.z * -0.46, 0.49)) * scatter;
            let radius = core * select(
                select(0.05, 0.23, k < 7.0) + h * 0.31,
                1.0,
                k < 1.0,
            );
            a = vec4<f32>(vec2<f32>(x, y) + offset, radius, tsl_hash(seed + 7.0) * 0.4 + 0.57);
            b = vec4<f32>(
                vec2<f32>(p.event.z * -0.27, 0.35) + jet * 0.23,
                tsl_hash(seed + 541.0) * 5.0 + 4.0,
                b.w,
            );
        } else {
            let y = h * (HEIGHT - 0.02) + 0.01;
            let x = (tsl_hash(seed + 85.0) * 2.0 - 1.0) * (0.734 - y * (0.075 / HEIGHT)) - 0.075;
            let r33 = tsl_hash(seed + 33.0);
            let extra = select(0.0, tsl_hash(seed + 81.0) * 0.00206, tsl_hash(seed + 97.0) < 0.079);
            let size = (r33 * r33 * 0.00132 + 0.00031 + extra) * (p.event.w * 0.74 + 1.0);
            a = vec4<f32>(x, y, size, 0.0);
            let vel = vec2<f32>((x + 0.05) * 0.15, sqrt(max(wash, 0.0)) * 0.06)
                + (vec2<f32>(tsl_hash(seed + 7.0), tsl_hash(seed + 277.0)) - 0.5) * 0.094;
            let ttl_mult = select(1.0, tsl_hash(seed + 512.0), init);
            b = vec4<f32>(vel, (tsl_hash(seed + 115.0) * 3.7 + 2.1) * ttl_mult, b.w);
        }
        c = vec4<f32>(a.xy, select(0.0, 0.15, init), tsl_hash(seed + 171.0));
    }

    let old_ang = p.blade.x;
    let now_ang = p.blade.y;
    let side = p.blade.z;
    let moving = p.blade.w > 0.00001;

    if (b.z > 0.0) {
        b.z -= dt;
        c.z += dt;
        if (a.z > 0.0) {
            // Free bead dynamics (aerodynamic shear + gravity + lateral roll + jolt).
            let size = a.z * 1000.0;
            let dirt = a.w > 0.1;
            let x = a.x + 0.072;
            let y = a.y;
            let drag = c.w * 1.02 + 0.31;
            let release = smoothstep(0.88, 2.45, size * drag * (wash * 0.43 + 0.65));
            let runner = smoothstep(0.61, 0.92, tsl_hash(id + 18273.0))
                * smoothstep(0.15, 0.71, wash)
                * smoothstep(0.75, 1.56, size)
                * select(1.0, 0.0, dirt);
            let free_mob = select(mix(release, 1.0, runner * 0.84), 0.095, dirt);
            let slip = runner * wash;
            let aero_x = (x * 0.38 + sin(y * 18.0 + x * 13.0) * 0.042) * wash
                + slip * (x * 0.48 + sin(y * 79.0 + c.w * 57.0) * 0.034);
            let aero_y = (y * 0.23 + 0.135 - x * x * 0.28) * wash
                + slip * (y * 0.107 + 0.156);
            let gravity = select(min(size * 0.031, 0.29) + 0.076, 0.43, dirt);
            let target_vel = vec2<f32>(aero_x + p.car.z, aero_y - gravity - p.car.w) * free_mob;

            // Convert 90 Hz drag response to the actual frame interval.
            let damping = 1.0 - exp(dt * select(-44.45, -11.2, free_mob > 0.13));
            let new_vel = mix(b.xy, target_vel, damping);
            b.x = new_vel.x;
            b.y = new_vel.y;

            a.x += b.x * dt;
            a.y += b.y * dt;

            let speed = length(b.xy);
            let lag = mix(0.146, 0.535, runner) + select(0.0, 0.19, dirt);
            let new_wake = mix(c.xy, a.xy, min(dt / lag, 1.0));
            c.x = new_wake.x;
            c.y = new_wake.y;

            if (speed > 0.038 && a.z > 0.00085) {
                a.z *= exp(dt * -0.342);
            }

            let dist = length(a.xy);
            let swept = moving
                && dist > HEEL
                && dist < TOE
                && (dot(a.xy, tangent_vec(direction(old_ang))) * side >= -0.0047)
                && (dot(a.xy, tangent_vec(direction(now_ang))) * side <= 0.0047);

            if (!inside_pane(a.xy)) {
                b.z = 0.0;
            } else if (swept) {
                let hit = atan2(a.x, a.y);
                b = vec4<f32>(dist, side, select(1.57, 5.6, dirt), b.w + 1.0);
                c = vec4<f32>(hit, now_ang, 0.0, c.w);
                a = vec4<f32>(hit, now_ang, -a.z, a.w);
            }
        } else {
            // Swept blade parcel or detached slurry arc.
            let attached = b.y != 0.0;
            if (attached && moving && side == b.y) {
                a.y = now_ang;
                b.x += p.blade.w * (c.w * 0.031 + 0.006);
                c.y = a.x + clamp(now_ang - a.x, -0.46, 0.46);
            } else if (attached) {
                let release_lip = (a.w < 0.1) && (c.w > 0.835);
                if (release_lip || b.x > TOE) {
                    let v = direction(a.y);
                    let xy = v * b.x + tangent_vec(v) * b.y * (c.w * 0.014 + 0.008);
                    a = vec4<f32>(xy, abs(a.z) * 0.78, a.w * 0.44);
                    b = vec4<f32>(v * 0.245 - vec2<f32>(0.0, 0.096), 0.76, b.w);
                    c = vec4<f32>(a.xy, 0.12, c.w);
                } else {
                    b.y = 0.0;
                }
            } else if (moving) {
                let t = (old_ang - c.x) * side;
                let end_t = (now_ang - c.x) * side;
                if (t <= 0.0 && end_t >= 0.0) {
                    b.z = 0.0;
                } else if ((now_ang - c.y) * (now_ang - c.x) < 0.0) {
                    c.y = now_ang;
                }
            }
        }
    }

    textureStore(dest_tex, cell, a);
    textureStore(dest_tex, cell + vec2<i32>(0, i32(ROWS)), b);
    textureStore(dest_tex, cell + vec2<i32>(0, i32(ROWS * 2u)), c);
}

// Compact counter reduction matching drop-field.ts counter():
// Dispatch with workgroups (16, 1, 1) -> 128 x 8 = 1024 compact vec4 sums.
// Each thread sums 16 rows in its column:
//   x = free drops
//   y = cumulative captures (b.w)
//   z = free_silt + 32 * swept_silt
//   w = banked_on_blade + 32 * trails
@compute @workgroup_size(8, 8, 1)
fn count_droplets(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blocks_y: u32 = (ROWS + 15u) / 16u; // 8
    if (gid.x >= WIDTH || gid.y >= blocks_y) {
        return;
    }

    var total = vec4<f32>(0.0);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let row = gid.y * 16u + i;
        if (row < ROWS) {
            let cell = vec2<i32>(i32(gid.x), i32(row));
            let a = textureLoad(source_tex, cell, 0);
            let b = textureLoad(source_tex, cell + vec2<i32>(0, i32(ROWS)), 0);
            let c = textureLoad(source_tex, cell + vec2<i32>(0, i32(ROWS * 2u)), 0);
            let live = b.z > 0.0;
            let free_drop = live && (a.z > 0.0);
            let swept = live && (a.z < 0.0);
            let silt = a.w > 0.1;
            let track = free_drop && (length(a.xy - c.xy) > 0.009);
            total += vec4<f32>(
                select(0.0, 1.0, free_drop),
                b.w,
                select(0.0, 1.0, free_drop && silt) + select(0.0, 32.0, swept && silt),
                select(0.0, 1.0, swept && (b.y != 0.0)) + select(0.0, 32.0, track),
            );
        }
    }
    stats_out[gid.y * WIDTH + gid.x] = total;
}
