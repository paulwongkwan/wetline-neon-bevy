//! Fixed 240 Hz rally vehicle physics, Ackermann steering, implicit tyre slip, puddle drag,
//! collisions, penalties, wiper cycle, and 30 Hz replay ring buffer.
//! Reference: `reference/game/src/physics.ts`

use bevy::prelude::*;
use std::cmp::Ordering;
use std::f64::consts::PI;

use crate::stage::Stage;
use crate::types::{
    BestTime, CameraView, CaptureConfig, CarState, GameMode, InputState, LAUNCH_DELAY_SECS,
    ReplayPass, ReplaySnapshotInfo, RoadPoint, SessionState, Settings, SnapshotData,
    SurfaceSample, ViewStatsSnapshot, WheelState, PHYSICS_DT, REPLAY_CAPTURE_TICKS,
};

const DT: f64 = PHYSICS_DT; // 1.0 / 240.0
const CAPTURE: u64 = REPLAY_CAPTURE_TICKS; // 8 -> 30 Hz
const GRAVITY: f64 = 9.81;
const MASS: f64 = 1075.0;
const QUARTER: f64 = MASS * GRAVITY / 4.0;
const AXLE: f64 = 1.22;
const TRACK: f64 = 0.74;
const RADIUS: f64 = 0.314;
const INERTIA: f64 = 1370.0;
const SPRING: f64 = 32500.0;
const DROOP: f64 = QUARTER / SPRING;
const GEAR_RPM: [f64; 6] = [0.0, 535.0, 421.0, 315.0, 231.0, 180.0];
const LAT: [f64; 4] = [-TRACK, TRACK, -TRACK, TRACK];
const LONG: [f64; 4] = [AXLE, AXLE, -AXLE, -AXLE];
const HALF_LENGTH: f64 = 1.89;
const HALF_WIDTH: f64 = 0.858;

#[inline]
fn clamp(n: f64, lo: f64, hi: f64) -> f64 {
    hi.min(lo.max(n))
}

#[inline]
fn sq(v: f64) -> f64 {
    v * v
}

#[inline]
fn mix(a: f64, b: f64, k: f64) -> f64 {
    a + (b - a) * k
}

#[inline]
fn decay(a: f64, b: f64, tau: f64) -> f64 {
    mix(a, b, 1.0 - (-DT / tau).exp())
}

#[inline]
fn js_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn reduce(n: f64, amount: f64) -> f64 {
    js_sign(n) * (n.abs() - amount).max(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ObstacleKind {
    Tree,
    Post,
    Km,
    Arrow,
    Gate,
    Mast,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obstacle {
    pub point: RoadPoint,
    pub kind: ObstacleKind,
    pub id: usize,
    pub radius: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateHit {
    pub x: f64,
    pub z: f64,
    pub radius: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LookaheadPoint {
    #[serde(flatten)]
    pub point: RoadPoint,
    pub recommended: f64,
}

/// Build the 11 timing arch support masts matching `physics.ts::timingSupports`.
pub fn timing_supports(stage: &Stage) -> Vec<Obstacle> {
    let mut masts = Vec::new();
    let mut push_mast = |s: f64, d: f64| {
        masts.push(Obstacle {
            point: stage.point(s, d),
            kind: ObstacleKind::Mast,
            id: usize::MAX,
            radius: 0.125,
        });
    };
    for prop in stage.props.iter().filter(|p| p.radius == 0.0) {
        push_mast(prop.point.s, -3.42);
        push_mast(prop.point.s, 3.42);
    }
    push_mast(11.0, 4.45);
    masts
}

fn build_obstacles(stage: &Stage) -> Vec<Obstacle> {
    let mut list: Vec<Obstacle> = stage
        .props
        .iter()
        .filter(|p| p.radius > 0.0)
        .map(|p| {
            let kind = match p.kind {
                crate::types::PropKind::Tree => ObstacleKind::Tree,
                crate::types::PropKind::Post => ObstacleKind::Post,
                crate::types::PropKind::Km => ObstacleKind::Km,
                crate::types::PropKind::Arrow => ObstacleKind::Arrow,
                crate::types::PropKind::Gate => ObstacleKind::Gate,
                _ => ObstacleKind::Mast,
            };
            Obstacle {
                point: p.point,
                kind,
                id: p.id,
                radius: p.radius,
            }
        })
        .collect();
    list.extend(timing_supports(stage));
    list.sort_by(|a, b| a.point.s.partial_cmp(&b.point.s).unwrap_or(Ordering::Equal));
    list
}

/// Capsule contact test against the timber junction gate (`physics.ts::gateContact`).
pub fn gate_contact(gate: &RoadPoint, x: f64, z: f64, yaw: f64) -> Option<GateHit> {
    let angle = gate.yaw - 0.378;
    let half = 0.47412 * 5.16;
    let u = (gate.x - x) * yaw.sin() - (gate.z - z) * yaw.cos();
    let v = (gate.x - x) * yaw.cos() + (gate.z - z) * yaw.sin();
    let du = (yaw - angle).sin();
    let dv = (yaw - angle).cos();
    let mut distance2 = f64::INFINITY;
    let mut at = 0.0;
    let mut test = |t: f64| {
        let d2 = sq(((u + du * t).abs() - HALF_LENGTH).max(0.0))
            + sq(((v + dv * t).abs() - HALF_WIDTH).max(0.0));
        if d2 < distance2 {
            distance2 = d2;
            at = t;
        }
    };
    test(clamp(-u * du - v * dv, -half, half));
    test(-half);
    test(half);
    for i in 0..4 {
        let a = if i & 1 != 0 { HALF_LENGTH } else { -HALF_LENGTH };
        let b = if i & 2 != 0 { HALF_WIDTH } else { -HALF_WIDTH };
        test(clamp((a - u) * du + (b - v) * dv, -half, half));
    }
    let radius = 0.15;
    if distance2 >= sq(radius) {
        return None;
    }
    Some(GateHit {
        x: gate.x + at * angle.cos(),
        z: gate.z + at * angle.sin(),
        radius,
    })
}

/// Tyre rolling resistance + puddle / mud hydrodynamic drag (`physics.ts::rollingDrag`).
#[inline]
pub fn rolling_drag(rolling: f64, load: f64, surf: &SurfaceSample) -> f64 {
    (rolling * 1.55).tanh()
        * (load * (0.014 + 0.018 * surf.gravel + 0.18 * surf.mud)
            + (load * 0.68).min((surf.puddle * 1.72 + surf.mud * 1.4) * sq(rolling)))
}

fn lerp_state(a: &CarState, b: &CarState, q: f64) -> CarState {
    let mut out = a.clone();
    out.x = mix(a.x, b.x, q);
    out.y = mix(a.y, b.y, q);
    out.z = mix(a.z, b.z, q);
    out.s = mix(a.s, b.s, q);
    out.d = mix(a.d, b.d, q);
    out.yaw = mix(a.yaw, b.yaw, q);
    out.pitch = mix(a.pitch, b.pitch, q);
    out.roll = mix(a.roll, b.roll, q);
    out.yaw_rate = mix(a.yaw_rate, b.yaw_rate, q);
    out.vx = mix(a.vx, b.vx, q);
    out.vy = mix(a.vy, b.vy, q);
    out.vz = mix(a.vz, b.vz, q);
    out.speed = mix(a.speed, b.speed, q);
    out.steer = mix(a.steer, b.steer, q);
    out.throttle = mix(a.throttle, b.throttle, q);
    out.brake = mix(a.brake, b.brake, q);
    out.rpm = mix(a.rpm, b.rpm, q);
    out.water_temp = mix(a.water_temp, b.water_temp, q);
    out.oil_temp = mix(a.oil_temp, b.oil_temp, q);
    out.load = mix(a.load, b.load, q);
    out.gravel = mix(a.gravel, b.gravel, q);
    out.mud = mix(a.mud, b.mud, q);
    out.puddle = mix(a.puddle, b.puddle, q);
    out.slip = mix(a.slip, b.slip, q);
    out.air = mix(a.air, b.air, q);
    out.wiper_angle = mix(a.wiper_angle, b.wiper_angle, q);
    out.time = mix(a.time, b.time, q);
    out.clock = mix(a.clock, b.clock, q);
    out.offroad = mix(a.offroad, b.offroad, q);
    out.hit = mix(a.hit, b.hit, q);
    for i in 0..4 {
        let wa = &a.wheels[i];
        let wb = &b.wheels[i];
        out.wheels[i] = WheelState {
            spring: mix(wa.spring, wb.spring, q),
            load: mix(wa.load, wb.load, q),
            spin: mix(wa.spin, wb.spin, q),
            slip: mix(wa.slip, wb.slip, q),
            steer: mix(wa.steer, wb.steer, q),
            gravel: mix(wa.gravel, wb.gravel, q),
            puddle: mix(wa.puddle, wb.puddle, q),
            rim_speed: mix(wa.rim_speed, wb.rim_speed, q),
        };
    }
    out
}

/// Core 240 Hz rally simulation matching `physics.ts::Simulation`.
#[derive(Resource, Debug, Clone)]
pub struct Simulation {
    pub state: CarState,
    frames: Vec<CarState>,
    obstacles: Vec<Obstacle>,
    block_road: bool,
    previous_road: [f64; 4],
    road_rate: [f64; 4],
    loads: [f64; 4],
    road_s: [f64; 4],
    road_d: [f64; 4],
    pitch_rate: f64,
    roll_rate: f64,
    remainder: f64,
    ticks: u64,
    shifting: f64,
    auto_delay: f64,
    reverse_hold: f64,
    last_hit: f64,
    last_safe: f64,
    manual_reset_tick: u64,
    next_excursion: f64,
    wipe: f64,
    dwell: f64,
}

impl Simulation {
    pub fn new(stage: &Stage, block_road: bool) -> Self {
        let obstacles = build_obstacles(stage);
        let mut sim = Self {
            state: CarState::default(),
            frames: Vec::new(),
            obstacles,
            block_road,
            previous_road: [0.0; 4],
            road_rate: [0.0; 4],
            loads: [0.0; 4],
            road_s: [0.0; 4],
            road_d: [0.0; 4],
            pitch_rate: 0.0,
            roll_rate: 0.0,
            remainder: 0.0,
            ticks: 0,
            shifting: 0.0,
            auto_delay: 0.0,
            reverse_hold: 0.0,
            last_hit: -10.0,
            last_safe: 0.0,
            manual_reset_tick: 0,
            next_excursion: 0.5,
            wipe: 0.0,
            dwell: 0.0,
        };
        sim.place(stage, 0.0);
        sim.frames.push(sim.state.clone());
        sim
    }

    pub fn reset(&mut self, stage: &Stage) {
        self.state = CarState::default();
        self.frames.clear();
        self.previous_road = [0.0; 4];
        self.road_rate = [0.0; 4];
        self.loads = [0.0; 4];
        self.road_s = [0.0; 4];
        self.road_d = [0.0; 4];
        self.pitch_rate = 0.0;
        self.roll_rate = 0.0;
        self.remainder = 0.0;
        self.ticks = 0;
        self.shifting = 0.0;
        self.auto_delay = 0.0;
        self.reverse_hold = 0.0;
        self.last_hit = -10.0;
        self.last_safe = 0.0;
        self.manual_reset_tick = 0;
        self.next_excursion = 0.5;
        self.wipe = 0.0;
        self.dwell = 0.0;
        self.place(stage, 0.0);
        self.frames.push(self.state.clone());
    }

    pub fn load_state(&mut self, state: CarState) {
        self.state = state;
        self.frames.clear();
        self.frames.push(self.state.clone());
    }

    #[inline]
    pub fn duration(&self) -> f64 {
        self.state.time
    }

    pub fn replay_frames(&self) -> &[CarState] {
        &self.frames
    }

    /// Interpolated 30 Hz replay sample matching `physics.ts::replayAt`.
    pub fn replay_at(&self, seconds: f64) -> CarState {
        let t = clamp(seconds, 0.0, self.duration());
        if t >= self.duration() || self.frames.is_empty() {
            return self.state.clone();
        }
        let idx = ((t / (CAPTURE as f64 * DT)).floor() as usize).min(self.frames.len() - 1);
        let a = &self.frames[idx];
        let b = self.frames.get(idx + 1).unwrap_or(&self.state);
        if b.time <= a.time || b.resets != a.resets {
            return a.clone();
        }
        let q = clamp((t - a.time) / (b.time - a.time), 0.0, 1.0);
        lerp_state(a, b, q)
    }

    pub fn advance(&mut self, seconds: f64, input: &InputState, countdown: bool, stage: &Stage) -> &CarState {
        if self.state.stopped {
            return &self.state;
        }
        if input.reset && !countdown && self.ticks >= self.manual_reset_tick {
            self.recover(stage);
        }
        if input.shift != 0 && !countdown {
            let target = self.state.gear + js_sign(input.shift as f64) as i32;
            self.shift(target, true);
        }
        self.state.wiper = input.wiper;
        self.remainder += seconds.max(0.0);
        while self.remainder + 1e-10 >= DT && !self.state.stopped {
            self.remainder -= DT;
            self.ticks += 1;
            self.state.time = (self.ticks as f64) * DT;
            self.update_wiper();
            self.state.hit *= (-DT * 6.0).exp();
            if countdown {
                self.state.throttle = decay(self.state.throttle, input.throttle, 0.075);
                self.state.rpm = decay(self.state.rpm, 1130.0 + self.state.throttle * 5350.0, 0.115);
            } else {
                self.step(input, stage);
            }
            if self.ticks % CAPTURE == 0 {
                self.frames.push(self.state.clone());
            }
        }
        &self.state
    }

    fn update_wiper(&mut self) {
        self.dwell = (self.dwell - DT).max(0.0);
        if self.wipe == 0.0 && (self.state.wiper == 0 || (self.state.wiper == 1 && self.dwell > 0.0)) {
            return;
        }
        self.wipe += DT / 1.30;
        if self.wipe >= 1.0 {
            self.wipe = 0.0;
            self.dwell = 2.5;
        }
        self.state.wiper_angle = -0.025 - 1.275 * (2.0 * PI * self.wipe).cos();
    }

    fn place(&mut self, stage: &Stage, s: f64) {
        let p = stage.point(s, 0.0);
        let c = &mut self.state;
        c.s = s;
        c.d = 0.0;
        c.x = p.x;
        c.z = p.z;
        c.yaw = p.yaw;
        c.vx = 0.0;
        c.vy = 0.0;
        c.vz = 0.0;
        c.speed = 0.0;
        c.yaw_rate = 0.0;
        c.steer = 0.0;
        c.pitch = 0.0;
        c.roll = 0.0;
        c.y = 0.0;
        c.gear = 1;
        c.rpm = 1130.0;
        c.gravel = 0.0;
        c.puddle = 0.0;
        c.air = 0.0;
        c.slip = 0.0;
        c.offroad = 0.0;
        c.load = 1.0;
        self.next_excursion = 0.5;
        self.roll_rate = 0.0;
        self.pitch_rate = 0.0;
        self.shifting = 0.0;
        self.reverse_hold = 0.0;
        self.auto_delay = 0.0;
        self.road_rate = [0.0; 4];

        for i in 0..4 {
            let x = c.x + c.yaw.cos() * LAT[i] + c.yaw.sin() * LONG[i];
            let z = c.z + c.yaw.sin() * LAT[i] - c.yaw.cos() * LONG[i];
            let (ps, pd) = stage.project(x, z, s);
            let h = stage.height(ps, pd);
            self.previous_road[i] = h;
            c.y += h * 0.25;
            c.pitch += h * LONG[i] / (4.0 * AXLE * AXLE);
            c.roll += h * LAT[i] / (4.0 * TRACK * TRACK);
            c.wheels[i] = WheelState::default();
        }
    }

    fn penalise(&mut self, seconds: f64, reason: &str) {
        if self.state.finished {
            return;
        }
        self.state.penalty += seconds;
        self.state.penalty_at = self.state.clock;
        self.state.reason = reason.to_string();
    }

    fn recover(&mut self, stage: &Stage) {
        self.penalise(5.0, "RESET");
        self.state.resets += 1;
        let target = if self.state.finished {
            clamp(self.state.s, stage.length, stage.stop)
        } else {
            self.last_safe.min(self.state.s).max(0.0)
        };
        self.place(stage, target);
    }

    fn shift(&mut self, gear: i32, manual: bool) {
        if gear < 1 || gear > 5 || gear == self.state.gear {
            return;
        }
        if GEAR_RPM[gear as usize] * self.state.speed.abs() > 8030.0 {
            return;
        }
        self.shifting = if gear < self.state.gear { 0.16 } else { 0.135 };
        self.auto_delay = if manual { 1.2 } else { 0.42 };
        self.state.gear = gear;
    }

    fn drivetrain(&mut self, input: &InputState, forward: f64, stage: &Stage) -> (f64, f64) {
        self.shifting = (self.shifting - DT).max(0.0);
        self.auto_delay = (self.auto_delay - DT).max(0.0);
        let v = forward.abs();
        if !self.state.finished
            && self.state.gear > 0
            && v < 0.48
            && input.brake > 0.3
            && input.throttle < 0.1
        {
            self.reverse_hold += DT;
            if self.reverse_hold >= 0.48 {
                self.state.gear = -1;
            }
        } else {
            self.reverse_hold = 0.0;
        }
        if self.state.gear < 0 && input.throttle > 0.1 && forward > -0.5 {
            self.state.gear = 1;
        }
        if input.auto && self.auto_delay == 0.0 && self.state.gear > 0 && !input.handbrake {
            let g = self.state.gear as usize;
            if v * GEAR_RPM[g] > 7100.0 {
                self.shift(self.state.gear + 1, false);
            } else if g > 1 && v * GEAR_RPM[g - 1] < 5650.0 {
                self.shift(self.state.gear - 1, false);
            }
        }
        let reverse = self.state.gear < 0;
        let overrun = self.state.finished
            && (self.state.s >= stage.stop
                || self.state.s + sq(forward.max(0.0)) / 13.0 > stage.max - 9.0);
        let pedal = if overrun {
            0.0
        } else if reverse {
            input.brake * 0.55
        } else {
            input.throttle
        };
        let c = &mut self.state;
        c.brake = if overrun {
            1.0
        } else if reverse {
            input.throttle
        } else {
            input.brake
        };
        c.handbrake = input.handbrake;
        c.throttle = decay(
            c.throttle,
            clamp(pedal, 0.0, 1.0) * if self.shifting > 0.0 { 0.12 } else { 1.0 },
            0.054,
        );
        let factor = if reverse {
            765.0
        } else {
            GEAR_RPM[c.gear as usize]
        };
        let w = &c.wheels;
        let mean = (w[0].rim_speed + w[1].rim_speed + w[2].rim_speed + w[3].rim_speed) * 0.25;
        let idle = 1130.0 + 18.0 * (41.0 * c.time).sin();
        let clutch = clamp(1.0 - v / 7.0, 0.0, 1.0);
        let revs = (idle + 3640.0 * c.throttle * clutch).max(factor * mean.abs());
        c.rpm = decay(
            c.rpm,
            revs.min(7980.0),
            if self.shifting > 0.0 { 0.084 } else { 0.043 },
        );
        c.water_temp = decay(c.water_temp, 87.0 + 9.0 * c.throttle + c.rpm / 2000.0 - 0.085 * v, 16.0);
        c.oil_temp = decay(c.oil_temp, 97.0 + 10.0 * c.throttle + c.rpm / 850.0 - 0.09 * v, 27.0);

        let torque = 133.0 + 31.0 * (-sq((c.rpm - 4470.0) / 2420.0)).exp();
        let limiter = clamp((7890.0 - c.rpm) / 340.0, 0.0, 1.0);
        let drive = torque * c.throttle * limiter * (1.0 + 0.29 * clutch);
        let overrun_torque = (1.0 - c.throttle) * (9.0 + c.rpm * 0.0022) * clamp(v / 4.0, 0.0, 1.0);
        let shaft = if self.shifting > 0.0 || input.handbrake {
            0.0
        } else {
            (drive - overrun_torque) * factor * (PI / 30.0)
        };
        (if reverse { -shaft } else { shaft }, mean)
    }

    fn suspension(&mut self, cos_yaw: f64, sin_yaw: f64, stage: &Stage) -> (f64, f64) {
        let mut vertical = 0.0;
        let mut pitch = 0.0;
        let mut roll = 0.0;
        let c = &mut self.state;
        for i in 0..4 {
            let a = LONG[i];
            let d = LAT[i];
            let x = c.x + d * cos_yaw + a * sin_yaw;
            let z = c.z + d * sin_yaw - a * cos_yaw;
            let (ps, pd) = stage.project(x, z, c.s);
            self.road_s[i] = ps;
            self.road_d[i] = pd;
            let road = stage.height(ps, pd);
            let mount_height = c.y + a * c.pitch.sin() + d * c.roll.sin();
            let travel = road - mount_height;
            self.road_rate[i] = decay(self.road_rate[i], (road - self.previous_road[i]) / DT, 0.013);
            self.previous_road[i] = road;
            let travel_rate = self.road_rate[i] - c.vy - self.pitch_rate * a - self.roll_rate * d;
            let elastic = QUARTER + SPRING * travel + 340_000.0 * sq((travel - 0.073).max(0.0));
            let damping = (if travel_rate > 0.0 { 2940.0 } else { 3450.0 }) * travel_rate;
            let normal = if travel < -DROOP {
                0.0
            } else {
                clamp(elastic + damping, 0.0, 7.0 * QUARTER)
            };
            self.loads[i] = normal;
            c.wheels[i].spring = clamp(travel, -DROOP, 0.155);
            c.wheels[i].load = normal / QUARTER;
            vertical += normal;
            pitch += normal * a;
            roll += normal * d;
        }
        c.load = vertical / (MASS * GRAVITY);
        c.air = if c.load < 0.08 { c.air + DT } else { 0.0 };
        c.vy += DT * (vertical / MASS - GRAVITY);
        c.y += DT * c.vy;
        (pitch, roll)
    }

    fn step(&mut self, input: &InputState, stage: &Stage) {
        let co = self.state.yaw.cos();
        let sn = self.state.yaw.sin();
        let u = self.state.vx * sn - self.state.vz * co;
        let v = self.state.vx * co + self.state.vz * sn;
        let (drive_force, mean_rim) = self.drivetrain(input, u, stage);
        let (susp_pitch, susp_roll) = self.suspension(co, sn, stage);

        let lock = 0.535 / (1.0 + sq(self.state.speed / 11.45));
        let steer_in = clamp(input.steer * input.sensitivity, -1.32, 1.32);
        self.state.steer = decay(self.state.steer, clamp(lock * steer_in, -0.56, 0.56), 0.082);

        let mut forward = 0.0;
        let mut right = 0.0;
        let mut moment = 0.0;
        let mut max_slip = 0.0_f64;
        self.state.gravel = 0.0;
        self.state.puddle = 0.0;

        for i in 0..4 {
            let front = i < 2;
            let a = LONG[i];
            let d = LAT[i];
            let load = self.loads[i];
            let surf = stage.surface(self.road_s[i], self.road_d[i], 1.0);
            let c = &mut self.state;
            let w = &mut c.wheels[i];
            w.gravel = surf.gravel;
            w.puddle = surf.puddle;
            if load > 0.0 {
                c.gravel += 0.25 * surf.gravel;
                c.puddle += 0.25 * surf.puddle;
                let spray = surf.gravel + surf.mud * 0.65;
                c.mud += DT * spray * c.speed.min(28.0) * clamp((c.speed - 2.0) / 7.0, 0.0, 1.0) / 40.0;
            }

            w.steer = if front {
                (c.steer.tan() / (1.0 - d * c.steer.tan() / (AXLE * 2.0))).atan()
            } else {
                0.0
            };
            let t = w.steer.sin();
            let r = w.steer.cos();
            let vf = u - c.yaw_rate * d;
            let vr = v + c.yaw_rate * a;
            let rolling = vf * r + vr * t;
            let side = vr * r - vf * t;
            let locked = c.handbrake && !front;
            let limited_slip = clamp((mean_rim - w.rim_speed) * 88.0, -520.0, 520.0);
            let torque = drive_force * (if front { 0.265 } else { 0.235 })
                + if locked { 0.0 } else { limited_slip };
            let brake = if locked {
                7600.0
            } else {
                c.brake * if front { 3120.0 } else { 2080.0 }
            };
            let inertia = 19.0;
            let free = reduce(w.rim_speed + torque * DT / inertia, brake * DT / inertia);
            let grip = load * surf.grip * if front { 1.0 } else { 1.055 };
            let reference = (sq(rolling) + sq(2.8)).sqrt();
            let sx = 13.0 * (free - rolling) / (reference + 13.0 * grip * DT / inertia);
            let sy = -(if front { 13.0 } else { 16.0 }) * side / reference * if locked { 0.16 } else { 1.0 };
            let magnitude = sx.hypot(sy);
            let force = grip * magnitude.tanh() / magnitude.max(0.00001);
            let traction = force * sx;
            let corner = force * sy;
            w.rim_speed = reduce(
                w.rim_speed + (torque - traction) * DT / inertia,
                brake * DT / inertia,
            );
            w.spin += DT * w.rim_speed / RADIUS;
            w.slip = (w.rim_speed - rolling).hypot(side) / reference;
            max_slip = max_slip.max(w.slip);

            let drag = rolling_drag(rolling, load, &surf);
            let fx = (traction - drag) * r - corner * t;
            let fy = (traction - drag) * t + corner * r;
            forward += fx;
            right += fy;
            moment += a * fy - d * fx;
        }
        self.state.slip = decay(self.state.slip, max_slip.min(4.0), 0.032);

        self.pitch_rate += DT * (susp_pitch + 0.48 * forward - 830.0 * self.pitch_rate) / 1300.0;
        self.roll_rate += DT * (susp_roll + 0.48 * right - 420.0 * self.roll_rate) / 535.0;
        self.state.pitch += DT * self.pitch_rate;
        self.state.roll += DT * self.roll_rate;
        self.state.yaw_rate += DT * (moment - 230.0 * self.state.yaw_rate) / INERTIA;
        self.state.yaw += DT * self.state.yaw_rate;

        let road = stage.point(self.state.s, self.state.d);
        let gravity = GRAVITY * road.grade.sin() * self.state.load.min(1.0);
        let aero = 0.53 * self.state.speed / MASS;
        self.state.vx += DT * ((forward * sn + right * co) / MASS - aero * self.state.vx - gravity * road.yaw.sin());
        self.state.vz += DT * ((-forward * co + right * sn) / MASS - aero * self.state.vz + gravity * road.yaw.cos());
        self.state.x += self.state.vx * DT;
        self.state.z += self.state.vz * DT;
        self.collisions(stage);
        let prev = self.state.s;
        let (ps, pd) = stage.project(self.state.x, self.state.z, prev);
        self.state.s = ps;
        self.state.d = pd;
        self.state.speed = self.state.vx.hypot(self.state.vz);
        self.timing(prev, stage);
    }

    fn collisions(&mut self, stage: &Stage) {
        let s = self.state.s;
        let mut lo = 0usize;
        let mut hi = self.obstacles.len();
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if self.obstacles[mid].point.s < s - 12.0 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut i = lo;
        while i < self.obstacles.len() && self.obstacles[i].point.s < s + 12.0 {
            let p = self.obstacles[i];
            match p.kind {
                ObstacleKind::Gate => {
                    if let Some(rail) = gate_contact(&p.point, self.state.x, self.state.z, self.state.yaw) {
                        self.contact(rail.x, rail.z, rail.radius, None);
                    }
                }
                ObstacleKind::Post => {
                    if !self.state.bent.contains(&p.id) {
                        self.contact(p.point.x, p.point.z, p.radius, Some(p.id));
                    }
                }
                _ => {
                    self.contact(p.point.x, p.point.z, p.radius, None);
                }
            }
            i += 1;
        }
        if self.block_road && (self.state.s - 38.0).abs() < 5.0 {
            let p = stage.point(38.0, self.state.d);
            self.contact(p.x, p.z, 0.63, None);
        }
    }

    fn contact(&mut self, x: f64, z: f64, radius: f64, post: Option<usize>) {
        if (self.state.x - x).abs() > 3.3 || (self.state.z - z).abs() > 3.3 {
            return;
        }
        let sn = self.state.yaw.sin();
        let co = self.state.yaw.cos();
        let u = (x - self.state.x) * sn - (z - self.state.z) * co;
        let v = (x - self.state.x) * co + (z - self.state.z) * sn;
        let a = clamp(u, -HALF_LENGTH, HALF_LENGTH);
        let b = clamp(v, -HALF_WIDTH, HALF_WIDTH);
        let distance = (a - u).hypot(b - v);
        if distance >= radius {
            return;
        }
        if let Some(post_id) = post {
            self.state.bent.push(post_id);
            self.state.hit = self.state.hit.max(0.15);
            return;
        }
        let f = if distance > 0.0001 {
            (a - u) / distance
        } else {
            -js_sign(u)
        };
        let r = if distance > 0.0001 {
            (b - v) / distance
        } else {
            0.0
        };
        let nx = f * sn + r * co;
        let nz = -f * co + r * sn;
        let arm = a * r - b * f;
        let impact = -(nx * self.state.vx + nz * self.state.vz + self.state.yaw_rate * arm);
        self.state.x += nx * (radius - distance);
        self.state.z += nz * (radius - distance);
        if impact <= 0.0 {
            return;
        }
        let impulse = 1.09 * impact / (1.0 / MASS + arm * arm / INERTIA);
        self.state.vx += nx * impulse / MASS;
        self.state.vz += nz * impulse / MASS;
        self.state.yaw_rate += arm * impulse / INERTIA;
        self.state.hit = self.state.hit.max(clamp(impact / 12.0, 0.0, 1.0));
        if impact > 3.0 && self.state.time - self.last_hit > 0.65 {
            self.last_hit = self.state.time;
            self.state.damage = (self.state.damage + impact / 28.0).min(1.0);
            self.penalise(2.0, "IMPACT");
        }
    }

    fn timing(&mut self, prev: f64, stage: &Stage) {
        let margin = 3.37 + 0.79 * stage.cut(self.state.s, self.state.d);
        if self.state.d.abs() > margin {
            self.state.offroad += DT;
            if self.state.offroad >= self.next_excursion {
                self.penalise(1.0, "OFF ROAD");
                self.next_excursion += 2.0;
            }
        } else {
            self.state.offroad = 0.0;
            self.next_excursion = 0.5;
            if self.state.d.abs() < 2.42 {
                self.last_safe = self.state.s;
            }
        }
        if self.state.d.abs() > 10.5 || self.state.s < -24.0 || self.state.s > stage.max - 4.0 {
            self.recover(stage);
            self.manual_reset_tick = self.ticks + (0.75 / DT).round() as u64;
            return;
        }
        if !self.state.finished {
            let cross = |s: f64| prev < s && self.state.s >= s;
            let at = |s: f64| self.state.clock + DT * (s - prev) / (self.state.s - prev);
            if let Some(&split) = stage.splits.get(self.state.splits.len())
                && cross(split)
            {
                let t = at(split) + self.state.penalty;
                self.state.splits.push(t);
            }
            if cross(stage.length) && self.state.splits.len() == stage.splits.len() {
                let t = at(stage.length);
                self.state.clock = t;
                self.state.finish = t + self.state.penalty;
                self.state.finished = true;
            } else {
                self.state.clock += DT;
            }
        }
        if self.state.finished && self.state.s >= stage.stop - 10.0 && self.state.speed <= 1.0 {
            self.state.stopped = true;
        }
    }

    /// Build a full diagnostic snapshot matching `window.wetline.snapshot()`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_snapshot(
        &self,
        stage: &Stage,
        mode: GameMode,
        camera: CameraView,
        pass: ReplayPass,
        session: &SessionState,
        best: &BestTime,
        input: &InputState,
        settings: &Settings,
        view: ViewStatsSnapshot,
    ) -> SnapshotData {
        let gates = [
            stage.splits[0],
            stage.splits[1],
            stage.length,
            stage.stop,
        ]
        .into_iter()
        .map(|s| stage.point(s, 0.0))
        .collect();
        SnapshotData {
            mode: mode.as_str().to_string(),
            camera: camera.as_str().to_string(),
            pass: pass.as_str().to_string(),
            countdown: session.countdown,
            best: best.seconds,
            fps: session.fps,
            state: self.state.clone(),
            input: input.clone(),
            settings: settings.clone(),
            stage: stage.metrics(),
            gates,
            road: stage.point(self.state.s, self.state.d),
            view,
            replay: ReplaySnapshotInfo {
                time: session.replay_cursor,
                duration: self.duration(),
                playing: session.replay_playing,
            },
            gamepad: input.gamepad_connected,
            fault: session.fault.clone(),
        }
    }

    /// 81-point lookahead curve matching `main.ts:348-353`.
    pub fn lookahead(&self, stage: &Stage) -> Vec<LookaheadPoint> {
        let s = self.state.s;
        (0..81)
            .map(|i| {
                let ahead = (s + 2.0 * i as f64).min(stage.max);
                LookaheadPoint {
                    point: stage.point(ahead, 0.0),
                    recommended: stage.speed(ahead),
                }
            })
            .collect()
    }

    pub fn snapshot_json(
        &self,
        stage: &Stage,
        mode: GameMode,
        camera: CameraView,
        pass: ReplayPass,
        session: &SessionState,
        best: &BestTime,
        input: &InputState,
        settings: &Settings,
        view: ViewStatsSnapshot,
    ) -> Result<String, serde_json::Error> {
        let mut value = serde_json::to_value(self.build_snapshot(
            stage, mode, camera, pass, session, best, input, settings, view,
        ))?;
        if let serde_json::Value::Object(ref mut map) = value {
            map.insert(
                "lookahead".to_string(),
                serde_json::to_value(self.lookahead(stage))?,
            );
        }
        serde_json::to_string_pretty(&value)
    }
}

fn init_physics(
    mut commands: Commands,
    stage: Res<Stage>,
    session: Res<SessionState>,
    capture: Res<CaptureConfig>,
    mut car_state: ResMut<CarState>,
) {
    let block_road = session.fault.as_deref() == Some("road");
    let mut sim = Simulation::new(&stage, block_road);
    if capture.load_snapshot.is_some() {
        // CapturePlugin owns CarState when reproducing a snapshot JSON; never clobber it.
        sim.load_state(car_state.clone());
    } else {
        *car_state = sim.state.clone();
    }
    commands.insert_resource(sim);
}

#[allow(clippy::too_many_arguments)]
fn step_physics(
    time: Res<Time>,
    mode: Res<State<GameMode>>,
    mut next_mode: ResMut<NextState<GameMode>>,
    stage: Res<Stage>,
    mut sim: ResMut<Simulation>,
    mut input: ResMut<InputState>,
    mut car_state: ResMut<CarState>,
    mut session: ResMut<SessionState>,
    capture: Res<CaptureConfig>,
    ui: Option<Res<crate::input::UiControlState>>,
    mut last_reset_epoch: Local<u64>,
    mut last_mode: Local<Option<GameMode>>,
) {
    // When inspecting a loaded snapshot pose, keep CarState frozen.
    if capture.load_snapshot.is_some() {
        return;
    }

    let current_mode = *mode.get();
    let prev_mode = *last_mode;
    *last_mode = Some(current_mode);

    // Handle stage restart / main-menu reset signal from `input.rs`.
    if let Some(ui_state) = ui.as_deref()
        && ui_state.stage_reset_epoch != *last_reset_epoch
    {
        *last_reset_epoch = ui_state.stage_reset_epoch;
        sim.reset(&stage);
        *car_state = sim.state.clone();
        session.replay_cursor = 0.0;
        session.replay_playing = false;
        session.replay_duration = 0.0;
        if session.countdown > 0.0 {
            session.countdown = LAUNCH_DELAY_SECS;
            session.lights = 1;
        } else {
            session.lights = 0;
        }
        return;
    }

    // Leaving Replay back to Results must restore the real finished CarState,
    // not whatever mid-stage frame the user scrubbed to.
    if prev_mode == Some(GameMode::Replay) && current_mode == GameMode::Results {
        *car_state = sim.state.clone();
        return;
    }

    let dt = time.delta_secs_f64().clamp(0.0, 0.1);
    match current_mode {
        GameMode::Countdown => {
            let held = dt.min(session.countdown.max(0.0));
            sim.advance(held, &input, true, &stage);
            session.countdown -= held;
            session.lights = if session.countdown > 0.0 {
                (1.0 + ((LAUNCH_DELAY_SECS - session.countdown) * 5.0 / LAUNCH_DELAY_SECS).floor())
                    .clamp(1.0, 5.0) as u8
            } else {
                6
            };
            if session.countdown <= 0.0 {
                session.countdown = 0.0;
                next_mode.set(GameMode::Racing);
                if dt > held {
                    let mut cont = input.clone();
                    cont.shift = 0;
                    cont.reset = false;
                    sim.advance(dt - held, &cont, false, &stage);
                }
            }
            input.shift = 0;
            input.reset = false;
            *car_state = sim.state.clone();
            session.replay_duration = sim.duration();
        }
        GameMode::Racing => {
            sim.advance(dt, &input, false, &stage);
            input.shift = 0;
            input.reset = false;
            *car_state = sim.state.clone();
            session.replay_duration = sim.duration();
            session.lights = if sim.state.clock < 1.0 { 6 } else { 0 };
            if sim.state.stopped {
                next_mode.set(GameMode::Results);
            }
        }
        GameMode::Replay => {
            let dur = sim.duration();
            session.replay_duration = dur;
            if session.replay_playing {
                session.replay_cursor = (session.replay_cursor + dt).clamp(0.0, dur);
                if session.replay_cursor >= dur {
                    session.replay_playing = false;
                }
            }
            *car_state = sim.replay_at(session.replay_cursor);
            let to_launch = LAUNCH_DELAY_SECS - car_state.time;
            session.lights = if to_launch > 0.0 {
                (1.0 + ((LAUNCH_DELAY_SECS - to_launch) * 5.0 / LAUNCH_DELAY_SECS).floor())
                    .clamp(1.0, 5.0) as u8
            } else if car_state.clock < 1.0 {
                6
            } else {
                0
            };
        }
        _ => {}
    }
}

pub struct PhysicsPlugin;

impl Plugin for PhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, init_physics)
            .add_systems(Update, step_physics);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn load_oracle() -> Value {
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/math_oracle.json"))
            .expect("tools/math_oracle.json must exist");
        serde_json::from_str(&raw).expect("valid math_oracle.json")
    }

    fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{ctx}: actual={actual:.12} expected={expected:.12} diff={diff:.3e} > tol={tol:.3e}"
        );
    }

    fn scripted_input(step: usize) -> InputState {
        let mut input = InputState {
            steer: 0.0,
            throttle: 0.0,
            brake: 0.0,
            handbrake: false,
            sensitivity: 1.0,
            auto: true,
            wiper: 1,
            shift: 0,
            reset: false,
            uses_pad: false,
            gamepad_connected: false,
        };
        if step == 0 {
            return input;
        }
        if step <= 528 {
            input.throttle = 1.0;
            input.steer = 0.0;
            input.wiper = 1;
        } else if step <= 864 {
            input.throttle = 1.0;
            input.steer = 0.35;
            input.wiper = 2;
        } else if step <= 1008 {
            input.auto = false;
            input.throttle = 0.8;
            input.steer = 0.2;
            input.wiper = 2;
            if step == 865 {
                input.shift = 1;
            }
        } else if step <= 1392 {
            input.auto = false;
            input.throttle = 1.0;
            input.steer = -0.5;
            input.wiper = 2;
        } else if step <= 1536 {
            input.auto = false;
            input.throttle = 0.0;
            input.brake = 0.9;
            input.steer = -0.15;
            input.wiper = 2;
            if step == 1393 {
                input.shift = -1;
            }
        } else if step <= 1824 {
            input.auto = false;
            input.throttle = 0.0;
            input.brake = 0.6;
            input.handbrake = step <= 1656;
            input.steer = 0.45;
            input.wiper = 0;
        } else if step <= 2160 {
            input.auto = true;
            input.throttle = 1.0;
            input.brake = 0.0;
            input.handbrake = false;
            input.steer = -0.1;
            input.wiper = 1;
        } else {
            input.auto = true;
            input.throttle = 0.5;
            input.brake = 0.0;
            input.steer = 0.0;
            input.wiper = 1;
        }
        input
    }

    #[test]
    fn rolling_drag_and_gate_contact_match_oracle() {
        let oracle = load_oracle();
        let stage = Stage::new();

        for item in oracle["stage"]["rollingDragSamples"].as_array().unwrap() {
            let s = &item["surf"];
            let surf = SurfaceSample {
                water: s["water"].as_f64().unwrap(),
                gravel: s["gravel"].as_f64().unwrap(),
                mud: s["mud"].as_f64().unwrap(),
                grip: s["grip"].as_f64().unwrap(),
                puddle: s["puddle"].as_f64().unwrap(),
            };
            let drag = rolling_drag(
                item["rolling"].as_f64().unwrap(),
                item["load"].as_f64().unwrap(),
                &surf,
            );
            assert_close(drag, item["drag"].as_f64().unwrap(), 1e-10, "rolling_drag");
        }

        let gate = stage
            .props
            .iter()
            .find(|p| p.kind == crate::types::PropKind::Gate)
            .unwrap();
        for item in oracle["stage"]["gateSamples"].as_array().unwrap() {
            let hit = gate_contact(
                &gate.point,
                item["x"].as_f64().unwrap(),
                item["z"].as_f64().unwrap(),
                item["yaw"].as_f64().unwrap(),
            );
            if item["hit"].is_null() {
                assert!(hit.is_none(), "expected no gate hit");
            } else {
                let h = hit.expect("expected gate hit");
                assert_close(h.x, item["hit"]["x"].as_f64().unwrap(), 1e-10, "gate.x");
                assert_close(h.z, item["hit"]["z"].as_f64().unwrap(), 1e-10, "gate.z");
                assert_close(h.radius, item["hit"]["radius"].as_f64().unwrap(), 1e-12, "gate.r");
            }
        }

        let supports = timing_supports(&stage);
        let expected_supports = oracle["stage"]["furniture"]["timingSupportsCount"]
            .as_u64()
            .unwrap() as usize;
        assert_eq!(supports.len(), expected_supports);
    }

    #[test]
    fn physics_240hz_matches_oracle_over_10_seconds() {
        let oracle = load_oracle();
        let stage = Stage::new();
        let mut sim = Simulation::new(&stage, false);
        let samples = oracle["physics"]["samples"].as_array().unwrap();
        let total_steps = oracle["physics"]["totalSteps"].as_u64().unwrap() as usize;
        let record_every = oracle["physics"]["recordEvery"].as_u64().unwrap() as usize;

        let mut sample_idx = 0usize;
        let check_sample = |sim: &Simulation, idx: usize| {
            let sample = &samples[idx];
            let step = sample["step"].as_u64().unwrap();
            let es = &sample["state"];
            let c = &sim.state;
            let ctx = format!("step={step}");
            assert_close(c.x, es["x"].as_f64().unwrap(), 1e-4, &format!("{ctx}.x"));
            assert_close(c.y, es["y"].as_f64().unwrap(), 1e-4, &format!("{ctx}.y"));
            assert_close(c.z, es["z"].as_f64().unwrap(), 1e-4, &format!("{ctx}.z"));
            assert_close(c.s, es["s"].as_f64().unwrap(), 1e-4, &format!("{ctx}.s"));
            assert_close(c.d, es["d"].as_f64().unwrap(), 1e-4, &format!("{ctx}.d"));
            assert_close(c.yaw, es["yaw"].as_f64().unwrap(), 1e-4, &format!("{ctx}.yaw"));
            assert_close(c.pitch, es["pitch"].as_f64().unwrap(), 1e-4, &format!("{ctx}.pitch"));
            assert_close(c.roll, es["roll"].as_f64().unwrap(), 1e-4, &format!("{ctx}.roll"));
            assert_close(c.yaw_rate, es["yawRate"].as_f64().unwrap(), 1e-4, &format!("{ctx}.yawRate"));
            assert_close(c.speed, es["speed"].as_f64().unwrap(), 1e-4, &format!("{ctx}.speed"));
            assert_eq!(c.gear, es["gear"].as_i64().unwrap() as i32, "{ctx}.gear");
            assert_close(c.rpm, es["rpm"].as_f64().unwrap(), 1e-2, &format!("{ctx}.rpm"));
            assert_close(c.wiper_angle, es["wiperAngle"].as_f64().unwrap(), 1e-6, &format!("{ctx}.wiperAngle"));
            assert_close(c.time, es["time"].as_f64().unwrap(), 1e-10, &format!("{ctx}.time"));
            assert_close(c.clock, es["clock"].as_f64().unwrap(), 1e-10, &format!("{ctx}.clock"));
            assert_close(c.penalty, es["penalty"].as_f64().unwrap(), 1e-9, &format!("{ctx}.penalty"));
            assert_eq!(c.resets, es["resets"].as_u64().unwrap() as u32, "{ctx}.resets");
            assert_eq!(c.bent.len(), es["bent"].as_array().unwrap().len(), "{ctx}.bent.len");
            for i in 0..4 {
                let ew = &es["wheels"][i];
                let aw = &c.wheels[i];
                assert_close(aw.spring, ew["spring"].as_f64().unwrap(), 1e-4, &format!("{ctx}.w{i}.spring"));
                assert_close(aw.load, ew["load"].as_f64().unwrap(), 1e-4, &format!("{ctx}.w{i}.load"));
                assert_close(aw.spin, ew["spin"].as_f64().unwrap(), 1e-3, &format!("{ctx}.w{i}.spin"));
                assert_close(aw.steer, ew["steer"].as_f64().unwrap(), 1e-5, &format!("{ctx}.w{i}.steer"));
            }
        };

        check_sample(&sim, sample_idx);
        sample_idx += 1;

        for step in 1..=total_steps {
            let input = scripted_input(step);
            sim.advance(DT, &input, false, &stage);
            if step % record_every == 0 {
                check_sample(&sim, sample_idx);
                sample_idx += 1;
            }
        }
        assert_eq!(sample_idx, samples.len());
    }

    #[test]
    fn recovery_preserves_wiper_and_snapshot_matches_main_ts() {
        let stage = Stage::new();
        let mut sim = Simulation::new(&stage, false);
        let mut input = InputState::default();
        input.throttle = 1.0;
        input.wiper = 2;
        for _ in 0..120 {
            sim.advance(DT, &input, false, &stage);
        }
        let wiper_before = sim.state.wiper_angle;
        assert!(
            (wiper_before - crate::types::WIPER_PARK_ANGLE).abs() > 0.05,
            "wiper should be mid-sweep before reset"
        );
        input.reset = true;
        sim.advance(DT, &input, false, &stage);
        assert_eq!(sim.state.resets, 1);
        assert!(
            (sim.state.wiper_angle - wiper_before).abs() < 0.02,
            "place() recovery must not snap wiper_angle to park"
        );

        let snap = sim.build_snapshot(
            &stage,
            GameMode::Racing,
            CameraView::Onboard,
            ReplayPass::Regular,
            &SessionState::default(),
            &BestTime::default(),
            &InputState::default(),
            &Settings::default(),
            ViewStatsSnapshot::default(),
        );
        let gate_s: Vec<f64> = snap.gates.iter().map(|g| g.s).collect();
        assert_eq!(gate_s, vec![1310.0, 2530.0, 3780.0, 3870.0]);

        let json_val: Value = serde_json::from_str(
            &sim.snapshot_json(
                &stage,
                GameMode::Racing,
                CameraView::Onboard,
                ReplayPass::Regular,
                &SessionState::default(),
                &BestTime::default(),
                &InputState::default(),
                &Settings::default(),
                ViewStatsSnapshot::default(),
            )
            .expect("snapshot_json serializes"),
        )
        .expect("valid JSON");
        let la = json_val["lookahead"].as_array().expect("lookahead array");
        assert_eq!(la.len(), 81);
        assert_close(la[0]["s"].as_f64().unwrap(), sim.state.s, 1e-9, "lookahead[0].s");
        assert_close(
            la[80]["s"].as_f64().unwrap(),
            (sim.state.s + 160.0).min(stage.max),
            1e-9,
            "lookahead[80].s",
        );

        sim.reset(&stage);
        assert_eq!(sim.state.time, 0.0);
        assert_eq!(sim.state.clock, 0.0);
        assert_eq!(sim.state.resets, 0);
        assert_eq!(sim.replay_frames().len(), 1);
    }
}
