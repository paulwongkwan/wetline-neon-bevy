//! Physical 4-cylinder engine synthesis (cpal) + 18 WAV ambient loops and one-shot cues,
//! plus deterministic offline 45-second stereo 48 kHz WAV film soundtrack renderer.
//! Reference: `reference/game/src/audio.ts`, `reference/game/src/audio-graph.ts`,
//! `reference/game/public/audio/motor.js`, `reference/src/audio.cpp`, `reference/src/drive.hpp`

use bevy::prelude::*;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};
use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::types::{
    CameraView, CaptureConfig, CarState, GameMode, ReplayPass, SessionState, Settings,
};

const FILM_SAMPLE_RATE: usize = 48_000;
const FILM_LENGTH: usize = FILM_SAMPLE_RATE * 45;
const FILM_DT: f32 = 1.0 / FILM_SAMPLE_RATE as f32;

const LOOP_NAMES: [&str; 6] = ["rain", "tyres", "slide", "wind", "gravel", "studio"];
const CUE_NAMES: [&str; 12] = [
    "wiper", "shift", "overrun", "mud", "wash", "landing", "pass", "unbake", "switch", "impact",
    "rattle", "splash",
];

// ---------------------------------------------------------------------------
// Shared DSP primitives (1:1 port of reference/src/audio.cpp & motor.js)
// ---------------------------------------------------------------------------

#[inline]
fn sin_cycles(cycles: f32) -> f32 {
    (TAU * cycles).sin()
}

#[inline]
fn clampf(v: f32, lo: f32, hi: f32) -> f32 {
    v.clamp(lo, hi)
}

#[inline]
fn smoothf(a: f32, b: f32, x: f32) -> f32 {
    let t = clampf((x - a) / (b - a), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smoothf64(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn envelope(t: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    smoothf(a, b, t) * smoothf(d, c, t)
}

#[inline]
fn mixf(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn soft_limit(v: f32) -> f32 {
    let a = v.abs();
    if a < 0.53 {
        v
    } else {
        (0.53 + 0.297 * ((a - 0.53) / 0.297).tanh()).copysign(v)
    }
}

#[inline]
fn ease(value: f32, target: f32, k: f32) -> f32 {
    if (target - value).abs() < 1e-10 {
        target
    } else {
        value + k * (target - value)
    }
}

#[derive(Clone)]
struct XorRandom {
    v: u32,
}

impl XorRandom {
    const fn new(seed: u32) -> Self {
        Self { v: seed }
    }

    #[inline]
    fn unit(&mut self) -> f32 {
        let mut v = self.v;
        v ^= v << 13;
        v ^= v >> 17;
        v ^= v << 5;
        self.v = v;
        (v >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn bipolar(&mut self) -> f32 {
        2.0 * self.unit() - 1.0
    }
}

#[derive(Clone, Copy, Default)]
struct Stereo {
    l: f32,
    r: f32,
}

impl Stereo {
    #[inline]
    fn add(&mut self, x: f32, pan: f32) {
        self.l += x * (1.0 - pan);
        self.r += x * (1.0 + pan);
    }
}

#[derive(Clone)]
struct ModeFilter {
    a: f32,
    b: f32,
    c: f32,
    x: f32,
    y: f32,
}

impl ModeFilter {
    fn new(rate: f32, hz: f32, q: f32) -> Self {
        let k = TAU * hz / rate;
        let g = k.sin() / (2.0 * q);
        Self {
            a: 2.0 * k.cos() / (1.0 + g),
            b: (g - 1.0) / (1.0 + g),
            c: g / (1.0 + g),
            x: 0.0,
            y: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, v: f32) -> f32 {
        let out = self.c * v + self.x;
        self.x = self.a * out + self.y;
        self.y = self.b * out - self.c * v;
        out
    }
}

#[derive(Clone)]
struct LowPass {
    k: f32,
    z: f32,
}

impl LowPass {
    fn new(rate: f32, hz: f32) -> Self {
        Self {
            k: 1.0 - (-TAU * hz / rate).exp(),
            z: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, v: f32) -> f32 {
        self.z += self.k * (v - self.z);
        if self.z.abs() < 1e-24 {
            self.z = 0.0;
        }
        self.z
    }
}

#[derive(Clone)]
struct Rotor {
    phase: f32,
}

impl Rotor {
    const fn new() -> Self {
        Self { phase: 0.0 }
    }

    #[inline]
    fn turn(&mut self, hz: f32, dt: f32) -> f32 {
        self.phase += hz * dt;
        self.phase -= self.phase.floor();
        self.phase
    }
}

#[derive(Clone)]
struct Duct {
    data: Vec<f32>,
    at: usize,
    loss: LowPass,
    feedback: f32,
}

impl Duct {
    fn new(rate: f32, length_48k: usize, hz: f32, feedback: f32) -> Self {
        let n = ((length_48k as f32 * rate / 48_000.0).round() as usize).max(1);
        Self {
            data: vec![0.0; n],
            at: 0,
            loss: LowPass::new(rate, hz),
            feedback,
        }
    }

    #[inline]
    fn tick(&mut self, pressure: f32) -> f32 {
        let reflected = self.loss.tick(self.data[self.at]);
        self.data[self.at] = pressure + self.feedback * reflected;
        self.at += 1;
        if self.at == self.data.len() {
            self.at = 0;
        }
        reflected
    }
}

const FIRING_ORDER: [usize; 4] = [0, 2, 3, 1];
const CYL_GAIN: [f32; 4] = [1.0, 0.903, 1.052, 0.953];
const CYL_LAG: [f32; 4] = [0.00003, 0.00026, 0.00041, 0.00012];
const GEAR_TEETH: [f32; 6] = [0.0, 13.0, 16.0, 18.0, 21.0, 23.0];

struct EngineSynth {
    dt: f32,
    random: XorRandom,
    combustion: XorRandom,
    cycle: Rotor,
    mesh: Rotor,
    wheel: Rotor,
    burn: [f32; 4],
    flame_delay: [f32; 4],
    previous: i32,
    flutter: LowPass,
    roughness: LowPass,
    hot: LowPass,
    wall: LowPass,
    boost: LowPass,
    charge: LowPass,
    bracket: ModeFilter,
    bulkhead: ModeFilter,
    block: ModeFilter,
    box_mode: ModeFilter,
    port: ModeFilter,
    airbox: ModeFilter,
    collector: ModeFilter,
    rasp: ModeFilter,
    snarl: ModeFilter,
    gearcase: ModeFilter,
    header: Duct,
    tail: Duct,
    inlet: Duct,
    left: f32,
    right: f32,
    rear: f32,
}

impl EngineSynth {
    fn new(rate: f32) -> Self {
        Self {
            dt: 1.0 / rate,
            random: XorRandom::new(0x4d2b78b3),
            combustion: XorRandom::new(0x1764328f),
            cycle: Rotor::new(),
            mesh: Rotor::new(),
            wheel: Rotor::new(),
            burn: [1.0; 4],
            flame_delay: [0.0; 4],
            previous: -1,
            flutter: LowPass::new(rate, 25.0),
            roughness: LowPass::new(rate, 180.0),
            hot: LowPass::new(rate, 1750.0),
            wall: LowPass::new(rate, 3700.0),
            boost: LowPass::new(rate, 3.4),
            charge: LowPass::new(rate, 13.0),
            bracket: ModeFilter::new(rate, 470.0, 5.4),
            bulkhead: ModeFilter::new(rate, 131.0, 3.8),
            block: ModeFilter::new(rate, 286.0, 2.4),
            box_mode: ModeFilter::new(rate, 798.0, 2.9),
            port: ModeFilter::new(rate, 393.0, 2.1),
            airbox: ModeFilter::new(rate, 168.0, 1.6),
            collector: ModeFilter::new(rate, 104.0, 1.45),
            rasp: ModeFilter::new(rate, 1490.0, 2.9),
            snarl: ModeFilter::new(rate, 2430.0, 3.8),
            gearcase: ModeFilter::new(rate, 1720.0, 5.7),
            header: Duct::new(rate, 139, 3900.0, -0.49),
            tail: Duct::new(rate, 286, 1900.0, 0.58),
            inlet: Duct::new(rate, 74, 2830.0, -0.45),
            left: 0.0,
            right: 0.0,
            rear: 0.0,
        }
    }

    /// Real-time tick matching `motor.js::Engine.tick`.
    fn tick_live(&mut self, rpm: f32, throttle: f32, brake: f32, speed: f32, gear: i32, load: f32) {
        let turbulence = self.random.bipolar();
        let wandering = self.flutter.tick(self.random.bipolar());
        let hz = (rpm / 60.0 * (1.0 + 0.052 * wandering)).max(1.0);
        let cam = self.cycle.turn(hz * 0.5, self.dt);
        let crank = cam * 2.0;
        let ignition = cam * 4.0;
        let index = (ignition.floor() as i32) & 3;
        if index != self.previous {
            let cyl = FIRING_ORDER[index as usize];
            self.burn[cyl] = 1.0 + self.random.bipolar() * (0.157 + 0.142 * (1.0 - throttle));
            self.flame_delay[cyl] =
                0.000108 * (1.0 + self.combustion.bipolar()) - 0.00018 * (self.burn[cyl] - 1.0);
            self.previous = index;
        }
        let pull = self
            .boost
            .tick(throttle * clampf(0.89 + 0.11 * load, 0.89, 1.08));
        let mut fire = 0.0f32;
        let mut air = 0.0f32;
        for i in 0..4 {
            let j = FIRING_ORDER[i];
            let mut age = ignition - i as f32;
            if age < 0.0 {
                age += 4.0;
            }
            let secs = age * (0.5 / hz);
            let elapsed = secs - (CYL_LAG[j] + self.flame_delay[j]).max(0.0);
            if elapsed > 0.0 {
                let p = elapsed * (1020.0 + 230.0 * pull);
                fire += self.burn[j] * CYL_GAIN[j] * (1.0 - (-17.0 * p).exp()) * (-p).exp()
                    * (1.0 - 0.84 * p);
            }
            let a = secs * hz;
            air += CYL_GAIN[j] * self.burn[j] * a * (-7.3 * a).exp() * 19.0;
        }
        let filling = clampf(6.5 * self.charge.tick(self.combustion.bipolar()), -0.26, 0.26);
        fire *= 1.0 + 0.64 * self.roughness.tick(turbulence) + 0.33 * self.hot.tick(turbulence) + filling;
        let split = self.header.tick(fire);
        let boom = self.tail.tick(0.82 * fire + 0.48 * split);
        let pipe = fire + 0.59 * split + 0.57 * boom;
        let exhaust = 1.11 * self.collector.tick(pipe)
            + 0.63 * self.block.tick(pipe)
            + 0.61 * self.wall.tick(pipe)
            + 0.43 * self.box_mode.tick(pipe)
            + 0.26 * self.rasp.tick(pipe);
        let flow = (0.49 + air) * turbulence;
        let induction = air + 0.42 * self.inlet.tick(air) + 0.53 * flow;
        let intake_note =
            self.airbox.tick(induction) * 0.41 + self.port.tick(induction) * 0.59 + self.snarl.tick(flow) * 0.38;
        let torque = (0.38 + 0.62 * pull) * (1.0 - 0.21 * brake);
        let pressure = ((exhaust * 1.56 + intake_note * 0.65) * torque).tanh();
        let piston = (0.115 * sin_cycles(crank + 0.11)
            + 0.175 * sin_cycles(ignition - 0.084)
            + 0.045 * sin_cycles(ignition * 2.0 + 0.26)
            + 0.037 * sin_cycles(ignition * 3.0 + 0.08)
            + 0.034 * sin_cycles(cam + 0.23))
            * (0.39 + 0.61 * pull);
        let output = self.wheel.turn(speed / (TAU * 0.314), self.dt);
        let teeth = if gear < 0 {
            11.0
        } else {
            GEAR_TEETH[(gear as usize).min(5)]
        };
        let shaft = self.mesh.turn(hz * teeth, self.dt);
        let pitch = shaft + 0.037 * sin_cycles(crank) + 0.025 * sin_cycles(output * 4.0) + 0.052 * wandering;
        let dogs = 0.77 * sin_cycles(pitch)
            + 0.23 * sin_cycles(2.0 * pitch + 0.09)
            + 0.29 * sin_cycles(output * 67.0 + 0.035 * sin_cycles(output * 2.0));
        let whine = (dogs + 0.54 * self.gearcase.tick(dogs))
            * (0.014 + 0.018 * pull + 0.018 * brake)
            * (speed * 0.7).min(1.0);
        let contact = (pipe - 0.375).max(0.0);
        let chatter = (self.bracket.tick(contact) * 0.44 + self.bulkhead.tick(contact) * 0.68)
            * (0.59 + 0.41 * pull);
        let voice = 0.39 * pressure + 0.44 * piston;
        let breathe = intake_note * (0.035 + 0.064 * throttle);
        self.left = 1.033 * voice + 0.84 * chatter + 0.81 * breathe + 1.15 * whine;
        self.right = 0.967 * voice + 1.16 * chatter + 1.19 * breathe + 0.85 * whine;
        self.rear = 0.49 * (exhaust * 1.7 * torque).tanh() + 0.39 * piston + 0.12 * boom;
    }

    /// Exact film tick matching `reference/src/audio.cpp::Engine::tick`.
    fn tick_film(&mut self, rpm: f32, throttle: f32, brake: f32, speed: f32, gear: usize) -> Stereo {
        let turbulence = self.random.bipolar();
        let wandering = self.flutter.tick(self.random.bipolar());
        let hz = rpm / 60.0 * (1.0 + 0.052 * wandering);
        let cam = self.cycle.turn(hz * 0.5, self.dt);
        let crank = cam * 2.0;
        let ignition = cam * 4.0;
        let index = (ignition as i32) & 3;
        if index != self.previous {
            let cyl = FIRING_ORDER[index as usize];
            self.burn[cyl] = 1.0 + self.random.bipolar() * (0.157 + 0.142 * (1.0 - throttle));
            self.flame_delay[cyl] =
                0.000108 * (1.0 + self.combustion.bipolar()) - 0.00018 * (self.burn[cyl] - 1.0);
            self.previous = index;
        }
        let pull = self.boost.tick(throttle);
        let mut fire = 0.0f32;
        let mut air = 0.0f32;
        for i in 0..4 {
            let j = FIRING_ORDER[i];
            let mut age = ignition - i as f32;
            if age < 0.0 {
                age += 4.0;
            }
            let secs = age * (0.5 / hz);
            let exhaust = secs - (CYL_LAG[j] + self.flame_delay[j]).max(0.0);
            if exhaust > 0.0 {
                let p = exhaust * (1020.0 + 230.0 * pull);
                fire += self.burn[j] * CYL_GAIN[j] * (1.0 - (-17.0 * p).exp()) * (-p).exp()
                    * (1.0 - 0.84 * p);
            }
            let a = secs * hz;
            air += CYL_GAIN[j] * self.burn[j] * a * (-7.3 * a).exp() * 19.0;
        }
        let filling = clampf(6.5 * self.charge.tick(self.combustion.bipolar()), -0.26, 0.26);
        fire *= 1.0 + 0.64 * self.roughness.tick(turbulence) + 0.33 * self.hot.tick(turbulence) + filling;
        let split = self.header.tick(fire);
        let boom = self.tail.tick(0.82 * fire + 0.48 * split);
        let pipe = fire + 0.59 * split + 0.57 * boom;
        let exhaust = 1.11 * self.collector.tick(pipe)
            + 0.63 * self.block.tick(pipe)
            + 0.61 * self.wall.tick(pipe)
            + 0.43 * self.box_mode.tick(pipe)
            + 0.26 * self.rasp.tick(pipe);
        let flow = (0.49 + air) * turbulence;
        let induction = air + 0.42 * self.inlet.tick(air) + 0.53 * flow;
        let intake_note =
            self.airbox.tick(induction) * 0.41 + self.port.tick(induction) * 0.59 + self.snarl.tick(flow) * 0.38;
        let torque = (0.38 + 0.62 * pull) * (1.0 - 0.21 * brake);
        let pressure = ((exhaust * 1.56 + intake_note * 0.65) * torque).tanh();
        let piston = (0.115 * sin_cycles(crank + 0.11)
            + 0.175 * sin_cycles(ignition - 0.084)
            + 0.045 * sin_cycles(ignition * 2.0 + 0.26)
            + 0.037 * sin_cycles(ignition * 3.0 + 0.08)
            + 0.034 * sin_cycles(cam + 0.23))
            * (0.39 + 0.61 * pull);
        let output = self.wheel.turn(speed / (TAU * 0.314), self.dt);
        let shaft = self.mesh.turn(hz * GEAR_TEETH[gear.min(5)], self.dt);
        let pitch = shaft + 0.037 * sin_cycles(crank) + 0.025 * sin_cycles(output * 4.0) + 0.052 * wandering;
        let dogs = 0.77 * sin_cycles(pitch)
            + 0.23 * sin_cycles(2.0 * pitch + 0.09)
            + 0.29 * sin_cycles(output * 67.0 + 0.035 * sin_cycles(output * 2.0));
        let whine = (dogs + 0.54 * self.gearcase.tick(dogs))
            * (0.014 + 0.018 * pull + 0.018 * brake);
        let contact = (pipe - 0.375).max(0.0);
        let chatter = self.bracket.tick(contact) * 0.44 + self.bulkhead.tick(contact) * 0.68;
        let mut result = Stereo::default();
        result.add(0.39 * pressure + 0.44 * piston, -0.033);
        result.add(chatter * (0.59 + 0.41 * pull), 0.16);
        result.add(intake_note * (0.035 + 0.064 * throttle), 0.19);
        result.add(whine, -0.15);
        result
    }
}

// ---------------------------------------------------------------------------
// Offline 45s deterministic film soundtrack (`reference/src/audio.cpp` + `drive.hpp`)
// ---------------------------------------------------------------------------

const FILM_APEX_TIME: f32 = 10.25;
const FILM_TOUCHDOWN: f32 = 42.21;
const FILM_LIFT: f32 = 41.74;
const FILM_PACE: [(f32, f32, f32, f32); 11] = [
    (-2.0, 4.57, 6.2, 0.52),
    (4.72, 8.48, -23.1, 0.45),
    (9.81, 12.02, 1.5, 0.36),
    (11.74, 16.82, 15.0, 0.56),
    (17.3, 22.5, 5.6, 0.46),
    (21.95, 23.0, -5.6, 0.16),
    (23.2, 25.74, 6.1, 0.2),
    (25.98, 29.32, 2.0, 0.24),
    (32.0, 36.1, -9.5, 0.47),
    (36.6, 41.54, 9.4, 0.42),
    (42.25, 45.5, 3.8, 0.4),
];
const FILM_SHIFTS: [(f32, i32); 8] = [
    (6.32, 4),
    (7.55, 3),
    (15.48, 4),
    (18.95, 5),
    (22.72, 4),
    (25.80, 5),
    (35.23, 4),
    (40.12, 5),
];

#[inline]
fn film_falloff(x: f32) -> f32 {
    (-x * x).exp()
}

fn film_speed_at(t: f32) -> f32 {
    let mut v = 26.8f32;
    for &(start, end, dv, w) in &FILM_PACE {
        if t <= start {
            continue;
        }
        if t >= end {
            v += dv;
            continue;
        }
        let a = t - start;
        let b = end - t;
        let h = end - start;
        let shape = if a < w {
            a * a / (2.0 * w)
        } else if b < w {
            h - w - b * b / (2.0 * w)
        } else {
            a - 0.5 * w
        };
        v += dv / (h - w) * shape;
    }
    v
}

fn film_station_raw(t: f32) -> f32 {
    let mut s = 26.8 * t;
    for &(start, end, dv, w) in &FILM_PACE {
        if t <= start {
            continue;
        }
        if t >= end {
            s += dv * (t - 0.5 * (start + end));
            continue;
        }
        let a = t - start;
        let b = end - t;
        let h = end - start;
        let shape = if a < w {
            a * a * a / (6.0 * w)
        } else if b < w {
            (a - 0.5 * h) * (h - w) + b * b * b / (6.0 * w)
        } else {
            0.5 * (a - 0.5 * w) * (a - 0.5 * w) + w * w / 24.0
        };
        s += dv / (h - w) * shape;
    }
    s
}

#[inline]
fn film_station(t: f32) -> f32 {
    film_station_raw(t) - film_station_raw(0.0)
}

#[inline]
fn film_apex_s() -> f32 {
    film_station(FILM_APEX_TIME)
}

#[inline]
fn film_crest_s() -> f32 {
    0.5 * (film_station(FILM_LIFT) + film_station(FILM_TOUCHDOWN))
}

fn film_offset(s: f32, apex_s: f32) -> f32 {
    let q = s - apex_s;
    2.06 * film_falloff(q / 11.5) - 0.68 * film_falloff((q.abs() - 26.0) / 13.0)
        + 0.31 * (0.041 * s - 1.07).sin() * smoothf(34.0, 54.0, q.abs())
}

fn film_heading(s: f32, apex_s: f32, crest_s: f32) -> f32 {
    let q = s - apex_s;
    let d = q.abs();
    let f = s - crest_s;
    let angle = if d < 14.0 {
        d
    } else if d < 21.0 {
        17.5 - (21.0 - d) * (21.0 - d) / 14.0
    } else {
        17.5
    };
    let h = 1.190 + (angle * 0.068).copysign(q);
    let k = smoothf(20.0, 69.0, d)
        * smoothf(0.0, 55.0, -f)
        * (1.0 - 0.3 * smoothf(500.0, 570.0, s) * smoothf(960.0, 900.0, s));
    h + k
        * (0.188 * (s * 0.035 - 0.65).sin()
            + 0.042 * (s * 0.057 + 0.34).sin()
            + 0.072 * (s * 0.018).sin())
}

struct FilmCourse {
    pts: Vec<(f32, f32)>,
    apex_s: f32,
    crest_s: f32,
}

impl FilmCourse {
    const LO: f32 = -65.0;
    const HI: f32 = 1440.0;
    const RATE: f32 = 4.0;

    fn build() -> Self {
        let apex_s = film_apex_s();
        let crest_s = film_crest_s();
        let count = ((Self::HI - Self::LO) * Self::RATE) as usize + 2;
        let mut pts = Vec::with_capacity(count);
        let mut px = 0.0f32;
        let mut py = 0.0f32;
        for i in 0..count {
            pts.push((px, py));
            let a = film_heading(Self::LO + (i as f32 + 0.5) / Self::RATE, apex_s, crest_s);
            px += a.sin() / Self::RATE;
            py += a.cos() / Self::RATE;
        }
        Self { pts, apex_s, crest_s }
    }

    fn path_xy(&self, s: f32) -> (f32, f32) {
        let d = clampf((s - Self::LO) * Self::RATE, 0.0, (Self::HI - Self::LO) * Self::RATE);
        let i = d as usize;
        let t = d - i as f32;
        let (ax, ay) = self.pts[i];
        let (bx, by) = self.pts[i + 1];
        let h = film_heading(s, self.apex_s, self.crest_s);
        let off = film_offset(s, self.apex_s);
        let rx = h.cos();
        let ry = -h.sin();
        (ax + (bx - ax) * t + rx * off, ay + (by - ay) * t + ry * off)
    }

    fn path_yaw(&self, s: f32) -> f32 {
        let (ax, ay) = self.path_xy(s - 0.62);
        let (bx, by) = self.path_xy(s + 0.62);
        (bx - ax).atan2(by - ay)
    }

    fn curvature(&self, s: f32) -> f32 {
        (self.path_yaw(s + 1.2) - self.path_yaw(s - 1.2)) / 2.4
    }
}

#[derive(Clone, Copy)]
struct FilmDrive {
    speed: f32,
    rpm: f32,
    throttle: f32,
    brake: f32,
    load: f32,
    gravel: f32,
    steer: f32,
    wiper: f32,
    gear: usize,
}

fn film_motion(course: &FilmCourse, t: f32) -> FilmDrive {
    let s = film_station(t);
    let v = film_speed_at(t);
    let a = (film_speed_at(t + 0.043) - film_speed_at(t - 0.043)) / 0.086;
    let mut gear = 5i32;
    let mut clutch = 0.0f32;
    let mut blip = 0.0f32;
    let mut rx0 = 1.0f32;
    const RPM_PER_MS: [f32; 6] = [0.0, 535.0, 421.0, 315.0, 231.0, 180.0];
    for &(et, target_gear) in &FILM_SHIFTS {
        let q = t - et;
        let down = et == 6.32 || et == 7.55 || et == 22.72 || et == 35.23;
        let from = target_gear + if down { 1 } else { -1 };
        if q >= 0.0 {
            gear = target_gear;
        }
        if q.abs() < 0.26 {
            clutch = film_falloff(q / 0.085);
            blip = (if from > target_gear { 492.0 } else { -138.0 })
                * film_falloff((q - 0.052) / 0.066);
            rx0 = mixf(
                RPM_PER_MS[from as usize],
                RPM_PER_MS[target_gear as usize],
                smoothf(-0.055, 0.097, q),
            ) / RPM_PER_MS[gear as usize];
        }
    }
    let rpm = (RPM_PER_MS[gear as usize] * v * rx0 + blip + 16.0 * (46.0 * t).sin() + 31.0 * (14.0 * t).sin())
        .min(7950.0);
    let brake = clampf(-a / 6.9, 0.0, 1.0);
    let throttle =
        clampf(0.37 + a * 0.204 + 0.1 * (5.1 * t).sin() + 0.027 * (19.0 * t).sin(), 0.0, 1.0)
            * (1.0 - clutch);
    let gravel = smoothf(7.0, 3.0, (s - course.apex_s).abs());
    let wiper = -0.025 + 1.275 * (TAU * t / 1.30 + 0.45).cos();
    let k = course.curvature(s + 0.74);
    let steer = 11.7 * (2.44 * k).atan() + 0.038 * (t * 10.2).sin() + 0.014 * (19.0 * t).sin();
    let mut load = 1.0 + 0.05 * (s * 1.9).sin() + 0.12 * gravel * (s * 3.6).sin();
    if t > FILM_LIFT - 0.07 && t < FILM_TOUCHDOWN + 0.07 {
        let weight =
            smoothf(FILM_LIFT - 0.07, FILM_LIFT + 0.02, t) * smoothf(FILM_TOUCHDOWN + 0.07, FILM_TOUCHDOWN - 0.03, t);
        load *= 1.0 - weight;
    }
    if t > FILM_TOUCHDOWN {
        let q = t - FILM_TOUCHDOWN;
        load += 2.35 * (-7.5 * q).exp() * (17.8 * q).sin();
    }
    FilmDrive {
        speed: v,
        rpm,
        throttle,
        brake,
        load,
        gravel,
        steer,
        wiper,
        gear: gear as usize,
    }
}

struct OutsideSynth {
    random: XorRandom,
    wash: LowPass,
    hiss: LowPass,
    panels: LowPass,
    flow: LowPass,
    wind: LowPass,
    variation: LowPass,
    flood: LowPass,
    tread: ModeFilter,
    scrub: ModeFilter,
    spray: ModeFilter,
    body: ModeFilter,
    bristle: ModeFilter,
    sand: ModeFilter,
    water: ModeFilter,
    roof: ModeFilter,
}

impl OutsideSynth {
    fn new(seed: u32) -> Self {
        let fs = FILM_SAMPLE_RATE as f32;
        Self {
            random: XorRandom::new(seed),
            wash: LowPass::new(fs, 3.0),
            hiss: LowPass::new(fs, 6350.0),
            panels: LowPass::new(fs, 160.0),
            flow: LowPass::new(fs, 450.0),
            wind: LowPass::new(fs, 173.0),
            variation: LowPass::new(fs, 9.0),
            flood: LowPass::new(fs, 1850.0),
            tread: ModeFilter::new(fs, 109.0, 1.2),
            scrub: ModeFilter::new(fs, 713.0, 1.1),
            spray: ModeFilter::new(fs, 3560.0, 1.03),
            body: ModeFilter::new(fs, 54.0, 2.0),
            bristle: ModeFilter::new(fs, 1065.0, 2.0),
            sand: ModeFilter::new(fs, 382.0, 1.4),
            water: ModeFilter::new(fs, 5370.0, 0.77),
            roof: ModeFilter::new(fs, 1487.0, 1.8),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tick(
        &mut self,
        speed: f32,
        load: f32,
        gravel: f32,
        steer: f32,
        brake: f32,
        arm: f32,
        pan: f32,
        side: f32,
    ) -> f32 {
        let rise = clampf(speed / 32.0, 0.0, 1.3);
        let rub = clampf(steer.abs() * 0.51 + brake * 0.6, 0.0, 1.0);
        let r0 = self.random.bipolar();
        let r1 = self.random.bipolar();
        let gust = 1.0 + clampf(8.0 * self.wash.tick(r0) + 4.0 * self.variation.tick(r1), -0.53, 0.65);
        let n = self.random.bipolar();
        let v = self.random.bipolar();
        let roll = self.panels.tick(n) * 0.22
            + 0.31 * self.tread.tick(n)
            + 0.53 * self.body.tick(n)
            + 0.09 * self.flow.tick(v);
        let road = roll
            + self.scrub.tick(v) * (0.044 + 0.129 * rub)
            + (0.068 * self.spray.tick(n) + 0.027 * self.hiss.tick(v)) * gust;
        let tyres = road * clampf(load, 0.0, 2.18).sqrt() * (0.46 + 0.69 * rise);
        let gravel_blast =
            (0.37 * self.sand.tick(n) + 0.13 * self.flood.tick(v) + 0.037 * self.water.tick(v)) * gravel;
        let r_roof = self.random.bipolar();
        let r_water = self.random.bipolar();
        let drops = 0.017 * self.roof.tick(r_roof) + 0.016 * self.water.tick(r_water);
        let r_wind = self.random.bipolar();
        let breeze = self.wind.tick(r_wind) * 0.254 * rise * rise * gust;
        let wipe = self.bristle.tick(v) * arm * (1.0 + side * pan * 0.66) * 0.049;
        tyres + gravel_blast + drops + breeze + wipe
    }
}

struct RoomSynth {
    random: XorRandom,
    duct: LowPass,
    air: LowPass,
    slow: LowPass,
    floor: ModeFilter,
    fan: ModeFilter,
}

impl RoomSynth {
    fn new(seed: u32) -> Self {
        let fs = FILM_SAMPLE_RATE as f32;
        Self {
            random: XorRandom::new(seed),
            duct: LowPass::new(fs, 208.0),
            air: LowPass::new(fs, 2930.0),
            slow: LowPass::new(fs, 1.3),
            floor: ModeFilter::new(fs, 78.0, 1.3),
            fan: ModeFilter::new(fs, 388.0, 1.1),
        }
    }

    fn tick(&mut self) -> f32 {
        let a = self.random.bipolar();
        let b = self.random.bipolar();
        let room = 0.098 * self.floor.tick(a)
            + 0.073 * self.duct.tick(b)
            + 0.026 * self.fan.tick(a)
            + 0.0048 * self.air.tick(b);
        let s = self.random.bipolar();
        room * (1.0 + 4.0 * self.slow.tick(s))
    }
}

struct Foley<'a> {
    rng: XorRandom,
    out: &'a mut [Stereo],
    origin: f32,
}

impl<'a> Foley<'a> {
    #[allow(clippy::too_many_arguments)]
    fn knock(&mut self, t: f32, level: f32, pan: f32, hz: f32, decay: f32, grit: f32, fall: f32) {
        let fs = FILM_SAMPLE_RATE as f32;
        let head = ((t - self.origin) * fs).round() as i32;
        let n = self.out.len() as i32;
        if head >= n || head as f32 + decay * fs * 7.0 < 0.0 {
            return;
        }
        let k = (-FILM_DT / decay).exp();
        let mut gain = level;
        let mut osc = 0.0f32;
        let mut q = 0.0f32;
        let count = (7.0 * fs * decay) as i32;
        for j in 0..count {
            let idx = head + j;
            if idx >= n {
                break;
            }
            let angle = hz * FILM_DT * (1.0 + fall * gain / level);
            osc += angle;
            let tone = 0.71 * sin_cycles(osc) + 0.21 * sin_cycles(osc * 1.84) + 0.08 * sin_cycles(osc * 3.91);
            q += 0.58 * (self.rng.bipolar() - q);
            let hit = gain * (tone + grit * q);
            if idx >= 0 {
                self.out[idx as usize].add(hit, pan);
            }
            gain *= k;
        }
    }

    fn swish(&mut self, t: f32, duration: f32, gain: f32, pan: f32, freq: f32) {
        let fs = FILM_SAMPLE_RATE as f32;
        let mut airy = ModeFilter::new(fs, freq, 0.82);
        let mut breath = ModeFilter::new(fs, freq * 2.85, 1.5);
        let mut lo = ModeFilter::new(fs, 110.0, 1.11);
        let head = ((t - self.origin - 0.5 * duration) * fs).round() as i32;
        let count = (duration * fs) as i32;
        let n = self.out.len() as i32;
        if head >= n || head + count < 0 {
            return;
        }
        for j in 0..count {
            let idx = head + j;
            if idx >= n {
                break;
            }
            let r = j as f32 / count as f32;
            let a = self.rng.bipolar();
            let b = self.rng.bipolar();
            let val = airy.tick(a) + 0.294 * breath.tick(b) + 0.95 * lo.tick(b);
            let bell = sin_cycles(0.5 * r);
            if idx >= 0 {
                self.out[idx as usize].add(gain * val * bell * bell, pan * (2.0 * r - 1.0));
            }
        }
    }

    fn road(&mut self) {
        for n in 1..70 {
            let t = (0.5 * n as f32 - 0.45 / TAU) * 1.30;
            let pan = if n % 2 != 0 { -0.29 } else { 0.31 };
            let a = 0.93 + 0.13 * self.rng.bipolar();
            self.knock(t - 0.004, 0.186 * a, pan, 98.0, 0.017, 0.33, 0.16);
            self.knock(t + 0.006, 0.081 * a, pan, 491.0, 0.009, 0.69, 0.16);
            self.knock(t + 0.018, 0.053 * a, pan, 146.0, 0.015, 0.16, 0.16);
            self.swish(t - 0.124, 0.24, 0.081, pan, 937.0);
        }
        for &(t, _) in &FILM_SHIFTS {
            self.knock(t - 0.014, 0.22, -0.12, 161.0, 0.012, 1.12, 0.16);
            self.knock(t, 0.32, 0.065, 86.0, 0.039, 0.56, 0.16);
            self.knock(t + 0.006, 0.119, 0.21, 642.0, 0.012, 0.75, 0.16);
            self.knock(t + 0.051, 0.119, -0.04, 189.0, 0.013, 0.48, 0.16);
            self.swish(t + 0.059, 0.24, 0.144, 0.17, 2104.0);
        }
        for t in [
            4.93f32, 5.074, 5.149, 5.453, 5.677, 5.716, 6.496, 6.63, 7.69, 7.762, 8.17, 40.205,
        ] {
            let level = 0.144 + 0.088 * self.rng.bipolar();
            let hz = 102.0 + 22.0 * self.rng.bipolar();
            self.knock(t, level, -0.21, hz, 0.024, 0.73, 0.64);
            self.knock(t + 0.004, level * 0.61, 0.08, 226.0, 0.009, 1.19, 0.16);
        }
        for _ in 0..356 {
            let t = FILM_APEX_TIME + 0.067 + 0.72 * self.rng.bipolar();
            let attack = smoothf(0.7, 0.34, (t - FILM_APEX_TIME).abs());
            let size = self.rng.unit();
            let pan = self.rng.bipolar() * 0.57;
            let level = attack * (0.012 + 0.142 * size * size * size);
            if level > 0.0 {
                let hz = 570.0 + 1730.0 * self.rng.unit();
                self.knock(t, level, pan, hz, 0.002 + 0.009 * size, 0.88, 0.16);
                if size > 0.82 {
                    let dt2 = 0.012 * self.rng.unit();
                    self.knock(t + dt2, 0.54 * level, pan, 301.0, 0.013, 0.29, 0.16);
                }
            }
        }
        let hit = FILM_APEX_TIME + 0.10;
        self.knock(hit, 0.197, 0.18, 116.0, 0.028, 0.51, 0.16);
        self.swish(hit + 0.052, 0.137, 0.51, -0.24, 1470.0);
        for _ in 0..52 {
            let u0 = self.rng.unit();
            let u1 = self.rng.unit();
            let u2 = self.rng.bipolar();
            let u3 = self.rng.unit();
            self.knock(
                hit + 0.111 * u0,
                0.018 + 0.033 * u1,
                0.41 * u2,
                243.0 + u3 * 423.0,
                0.0049,
                0.98,
                0.16,
            );
        }
        let land = FILM_TOUCHDOWN;
        self.knock(land, 0.572, 0.01, 51.0, 0.089, 0.32, 0.49);
        self.knock(land + 0.006, 0.263, 0.11, 136.0, 0.047, 0.48, 0.32);
        self.knock(land + 0.077, 0.295, -0.085, 68.0, 0.057, 0.24, 0.16);
        self.swish(land + 0.071, 0.167, 0.33, 0.21, 1140.0);
        for _ in 0..21 {
            let u0 = self.rng.unit();
            let u1 = self.rng.bipolar();
            let u2 = self.rng.unit();
            self.knock(land + 0.18 * u0, 0.039, 0.4 * u1, 412.0 + u2 * 1180.0, 0.008, 0.52, 0.16);
        }
        let mut t = 0.0f32;
        while t < 45.0 {
            if !(t > 13.3 && t < 35.3) {
                let size = self.rng.unit();
                let metal = self.rng.unit() > 0.43;
                let canopy = 0.88 + 0.19 * sin_cycles(0.91 * t) + 0.15 * sin_cycles(1.78 * t + 0.46);
                let gain = 0.0043 + canopy * (if metal { 0.118 } else { 0.075 }) * size.powi(4);
                let hz = if metal {
                    411.0 + 1475.0 * self.rng.unit()
                } else {
                    1810.0 + 2177.0 * self.rng.unit()
                };
                let pan = self.rng.bipolar() * 0.75;
                self.knock(t, gain, pan, hz, if metal { 0.0058 } else { 0.0029 }, 0.71, 0.16);
            }
            t += 0.0011 + 0.0079 * self.rng.unit();
        }
    }

    fn studio(&mut self, course: &FilmCourse) {
        self.swish(13.18, 0.85, 0.249, -0.36, 315.0);
        self.knock(13.02, 0.188, -0.02, 57.0, 0.107, 0.12, 0.34);
        self.swish(13.95, 1.63, 0.092, 0.51, 780.0);
        for j in 0..5 {
            let t = 13.89 + j as f32 * 0.25 / 0.78;
            let pan = -0.28 + 0.14 * j as f32;
            self.knock(t, 0.081, pan, 1330.0 + 0.17 * j as f32 * 137.0, 0.011, 0.41, 0.16);
            self.knock(t + 0.003, 0.039, pan, 438.0, 0.022, 0.35, 0.16);
        }
        self.swish(16.16, 1.43, 0.158, 0.53, 344.0);
        self.swish(18.82, 4.45, 0.079, 0.47, 220.0);
        self.swish(22.97, 0.72, 0.151, -0.42, 371.0);
        self.swish(23.73, 1.39, 0.075, 0.59, 1123.0);
        let mut high = 0i32;
        for frame in 690..774 {
            let t = frame as f32 / 30.0;
            let rpm = film_motion(course, t).rpm;
            let mut lit = 0i32;
            for i in 0..12 {
                if rpm >= 6110.0 + 112.0 * i as f32 {
                    lit += 1;
                }
            }
            if lit > high {
                self.knock(t, 0.037, 0.031 * lit as f32 - 0.19, 1562.0, 0.0042, 0.72, 0.16);
            }
            high = high.max(lit);
        }
        self.knock(25.8, 0.129, -0.09, 327.0, 0.014, 0.45, 0.16);
        self.swish(26.0, 0.64, 0.112, 0.29, 499.0);
        self.swish(26.91, 1.63, 0.062, 0.55, 1226.0);
        self.swish(29.0, 1.32, 0.206, -0.41, 224.0);
        self.swish(31.96, 5.1, 0.105, -0.52, 177.0);
        for y in [2.85f32, 3.42, 4.03, 8.14, 8.70, 9.31, 11.8] {
            for axle in [1.22f32, -1.22] {
                let t = 29.0 + (y - axle) / 2.46;
                let pan = clampf((t - 32.0) * 0.11 + axle * 0.26, -0.55, 0.55);
                self.knock(t - 0.021, 0.076, pan, 74.0, 0.049, 0.14, 0.25);
                self.knock(t + 0.053, 0.021, pan, 292.0, 0.019, 0.39, 0.16);
                self.swish(t, 0.19, 0.042, pan, 771.0);
            }
        }
        self.swish(35.02, 1.28, 0.17, 0.61, 457.0);
        self.swish(36.15, 1.61, 0.197, -0.41, 309.0);
        for t in [15.93f32, 23.73, 26.91, 35.79, 36.63, 37.04, 39.05, 40.94] {
            let level = if (t - 39.05).abs() < 1e-6 {
                0.237
            } else if t > 37.0 {
                0.129
            } else {
                0.069
            };
            self.knock(t, level, 0.21, 913.0, 0.013, 0.48, 0.16);
        }
        self.knock(39.054, 0.123, -0.14, 2260.0, 0.0059, 0.67, 0.16);
    }
}

struct FilmMix {
    motor: EngineSynth,
    left: OutsideSynth,
    right: OutsideSynth,
    side_a: RoomSynth,
    side_b: RoomSynth,
    door_l: Duct,
    door_r: Duct,
    hatch: Duct,
    dash: Duct,
    room_l: Duct,
    room_r: Duct,
    ceiling: Duct,
    rumble_l: LowPass,
    rumble_r: LowPass,
}

impl FilmMix {
    fn new() -> Self {
        let fs = FILM_SAMPLE_RATE as f32;
        Self {
            motor: EngineSynth::new(fs),
            left: OutsideSynth::new(0x2ed5739d),
            right: OutsideSynth::new(0x4ca2f707),
            side_a: RoomSynth::new(0xda326709),
            side_b: RoomSynth::new(0x02fae133),
            door_l: Duct::new(fs, 134, 5042.0, 0.33),
            door_r: Duct::new(fs, 163, 4311.0, 0.32),
            hatch: Duct::new(fs, 311, 2670.0, -0.43),
            dash: Duct::new(fs, 457, 3171.0, 0.37),
            room_l: Duct::new(fs, 1777, 3971.0, 0.54),
            room_r: Duct::new(fs, 2347, 4511.0, -0.48),
            ceiling: Duct::new(fs, 3163, 2802.0, 0.43),
            rumble_l: LowPass::new(fs, 26.0),
            rumble_r: LowPass::new(fs, 26.0),
        }
    }

    fn tick(&mut self, t: f32, a: &FilmDrive, b: &FilmDrive, u: f32, mut direct: Stereo, studio: Stereo) -> Stereo {
        let speed = mixf(a.speed, b.speed, u);
        let rpm = mixf(a.rpm, b.rpm, u);
        let throttle = mixf(a.throttle, b.throttle, u);
        let brake = mixf(a.brake, b.brake, u);
        let load = mixf(a.load, b.load, u);
        let gravel = mixf(a.gravel, b.gravel, u);
        let steer = mixf(a.steer, b.steer, u);
        let pan = (mixf(a.wiper, b.wiper, u) + 0.025) / 1.275;
        let arm = (1.0 - pan * pan).max(0.0).sqrt();
        let air = 1.0 - clampf(load * 3.0, 0.0, 1.0);
        let engine = self.motor.tick_film(rpm, throttle, brake, speed, a.gear);
        let l = self.left.tick(speed, load, gravel, steer, brake, arm, pan, -1.0);
        let r = self.right.tick(speed, load, gravel, steer, brake, arm, pan, 1.0);
        let glass = envelope(t, 37.0, 37.3, 38.7, 39.1);
        let puddle = envelope(t, 38.993, 39.36, 40.51, 40.964);
        let motor_gain = (1.0 - 0.35 * glass - 0.18 * puddle) * (1.0 - 0.19 * air);
        let surface_gain = 1.0 + 0.31 * puddle;
        direct.l = direct.l * (1.0 + 0.37 * glass) + motor_gain * engine.l + surface_gain * (l + 0.21 * r);
        direct.r = direct.r * (1.0 + 0.37 * glass) + motor_gain * engine.r + surface_gain * (r + 0.21 * l);
        let car = smoothf(13.115, 12.975, t) + smoothf(35.75, 36.85, t);
        let fader = smoothf(13.59, 12.89, t) + smoothf(35.47, 36.78, t);
        direct.l *= car;
        direct.r *= car;
        let mono = (direct.l + direct.r) * 0.5;
        let rear = self.hatch.tick(mono);
        let front = self.dash.tick(mono);
        let lh = self.door_l.tick(direct.l);
        let rh = self.door_r.tick(direct.r);
        let cab_l = direct.l + 0.29 * lh - 0.083 * rh + 0.24 * rear + 0.097 * front;
        let cab_r = direct.r + 0.23 * rh - 0.104 * lh + 0.19 * rear - 0.145 * front;
        let roof = self.ceiling.tick((studio.l + studio.r) * 0.5);
        let a1 = self.room_l.tick(studio.l + roof * 0.56);
        let a2 = self.room_r.tick(studio.r + roof * 0.45);
        let studio_l = studio.l + 0.34 * a1 + 0.19 * a2 + 0.21 * roof;
        let studio_r = studio.r + 0.35 * a2 + 0.15 * a1 + 0.19 * roof;
        let x = self.side_a.tick();
        let y = self.side_b.tick();
        let out_l = fader * cab_l + studio_l + (1.0 - car) * (x + 0.51 * y);
        let out_r = fader * cab_r + studio_r + (1.0 - car) * (y + 0.51 * x);
        Stereo {
            l: out_l - self.rumble_l.tick(out_l),
            r: out_r - self.rumble_r.tick(out_r),
        }
    }
}

fn compose_film(origin: f32, count: usize) -> Vec<Stereo> {
    let course = FilmCourse::build();
    let mut onboard = vec![Stereo::default(); count];
    let mut studio = vec![Stereo::default(); count];
    {
        let mut road = Foley {
            rng: XorRandom::new(0x1407cc2b),
            out: &mut onboard,
            origin,
        };
        road.road();
    }
    {
        let mut room = Foley {
            rng: XorRandom::new(0x5bb921d1),
            out: &mut studio,
            origin,
        };
        room.studio(&course);
    }
    let mut mix = FilmMix::new();
    const BLOCK: usize = 48;
    for i in (0..count).step_by(BLOCK) {
        let start = origin + i as f32 / FILM_SAMPLE_RATE as f32;
        let a = film_motion(&course, start);
        let b = film_motion(&course, start + BLOCK as f32 * FILM_DT);
        let end = (i + BLOCK).min(count);
        for (j, k) in (i..end).enumerate() {
            let t = origin + k as f32 / FILM_SAMPLE_RATE as f32;
            let result = mix.tick(t, &a, &b, j as f32 / BLOCK as f32, onboard[k], studio[k]);
            let gain = 1.27 * smoothf(0.0, 0.026, t) * smoothf(44.999, 44.47, t);
            onboard[k] = Stereo {
                l: soft_limit(result.l * gain),
                r: soft_limit(result.r * gain),
            };
        }
    }
    onboard
}

/// Deterministic offline 45-second stereo 48 kHz PCM16 WAV renderer ported 1:1 from `reference/src/audio.cpp`.
pub fn render_film_wav(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create WAV parent dir {}: {e}", parent.display()))?;
    }
    let mixdown = compose_film(0.0, FILM_LENGTH);
    let file = File::create(path)
        .map_err(|e| format!("Cannot open soundtrack destination {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);
    let data_bytes = (FILM_LENGTH * 4) as u32;
    w.write_all(b"RIFF").map_err(|e| e.to_string())?;
    w.write_all(&(36 + data_bytes).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(b"WAVEfmt ").map_err(|e| e.to_string())?;
    w.write_all(&16u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&2u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(FILM_SAMPLE_RATE as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&((FILM_SAMPLE_RATE * 4) as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&4u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&16u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(b"data").map_err(|e| e.to_string())?;
    w.write_all(&data_bytes.to_le_bytes()).map_err(|e| e.to_string())?;

    let mut dither = XorRandom::new(0xe1713147);
    for pair in mixdown {
        for v in [pair.l, pair.r] {
            if !v.is_finite() {
                return Err("Non-finite signal in film audio mix".to_string());
            }
            let a = dither.unit();
            let b = dither.unit();
            let s = if v == 0.0 {
                0i16
            } else {
                (32767.0 * v + a - b).round().clamp(-32768.0, 32767.0) as i16
            };
            w.write_all(&s.to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    info!(
        "AUDIO rate={} channels=2 frames={} seconds=45.000 PCM16 -> {}",
        FILM_SAMPLE_RATE,
        FILM_LENGTH,
        path.display()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Real-time game audio engine (1:1 port of audio.ts + audio-graph.ts + motor.js)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct WavClip {
    samples: Arc<Vec<[f32; 2]>>,
    sample_rate: u32,
}

impl WavClip {
    fn load(path: &Path) -> Result<Self, String> {
        let mut reader = hound::WavReader::open(path)
            .map_err(|e| format!("Failed opening {}: {e}", path.display()))?;
        let spec = reader.spec();
        let ch = spec.channels as usize;
        if ch == 0 {
            return Err(format!("Zero channels in {}", path.display()));
        }
        let mono_or_interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
            (SampleFormat_Hound::Float, 32) => reader
                .samples::<f32>()
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?,
            (SampleFormat_Hound::Int, 16) => reader
                .samples::<i16>()
                .map(|r| r.map(|s| s as f32 / 32768.0))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?,
            (SampleFormat_Hound::Int, 24) => reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f32 / 8_388_608.0))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?,
            (SampleFormat_Hound::Int, 32) => reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f32 / 2_147_483_648.0))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?,
            (SampleFormat_Hound::Int, 8) => reader
                .samples::<i8>()
                .map(|r| r.map(|s| s as f32 / 128.0))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| e.to_string())?,
            (fmt, bits) => return Err(format!("Unsupported WAV format {:?}/{} in {}", fmt, bits, path.display())),
        };
        let frames = mono_or_interleaved.len() / ch;
        let mut samples = Vec::with_capacity(frames);
        if ch == 1 {
            for &s in &mono_or_interleaved {
                samples.push([s, s]);
            }
        } else {
            for f in 0..frames {
                samples.push([mono_or_interleaved[f * ch], mono_or_interleaved[f * ch + 1]]);
            }
        }
        Ok(Self {
            samples: Arc::new(samples),
            sample_rate: spec.sample_rate,
        })
    }

    #[inline]
    fn sample_linear(&self, pos: f64, loop_wrap: bool) -> [f32; 2] {
        let len = self.samples.len();
        if len == 0 {
            return [0.0, 0.0];
        }
        let i0 = if loop_wrap {
            (pos.floor() as isize).rem_euclid(len as isize) as usize
        } else {
            if pos < 0.0 || pos >= len as f64 {
                return [0.0, 0.0];
            }
            pos.floor() as usize
        };
        let i1 = if loop_wrap {
            (i0 + 1) % len
        } else {
            (i0 + 1).min(len - 1)
        };
        let frac = (pos - pos.floor()) as f32;
        let a = self.samples[i0];
        let b = self.samples[i1];
        [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]
    }
}

use hound::SampleFormat as SampleFormat_Hound;

#[derive(Clone, Copy)]
struct MotorCommand {
    rpm: f32,
    speed: f32,
    throttle: f32,
    brake: f32,
    gear: i32,
    load: f32,
    voice: f32,
    rear: f32,
    cabin: f32,
    pan: f32,
}

impl Default for MotorCommand {
    fn default() -> Self {
        Self {
            rpm: 1130.0,
            speed: 0.0,
            throttle: 0.0,
            brake: 0.0,
            gear: 1,
            load: 1.0,
            voice: 0.0,
            rear: 0.0,
            cabin: 0.0,
            pan: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct BedTarget {
    gain: f32,
    rate: f32,
    pan: f32,
}

impl Default for BedTarget {
    fn default() -> Self {
        Self {
            gain: 0.0,
            rate: 1.0,
            pan: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
enum AudioEvent {
    Cue {
        idx: usize,
        gain: f32,
        rate: f32,
        pan: f32,
        offset_secs: f32,
    },
    ReleaseAll,
    ReleaseCue(usize),
}

#[derive(Default)]
struct SharedAudioInput {
    master_gain: f32,
    motor: MotorCommand,
    beds: [BedTarget; 6],
    events: VecDeque<AudioEvent>,
    loaded_loops: [Option<WavClip>; 6],
    loaded_cues: [Option<WavClip>; 12],
    clips_dirty: bool,
}

struct LiveBed {
    clip: Option<WavClip>,
    pos: f64,
    gain: f32,
    rate: f32,
    pan: f32,
    k_gain: f32,
    k_rate: f32,
    k_pan: f32,
    is_studio: bool,
}

struct ActiveShot {
    cue_idx: usize,
    clip: WavClip,
    pos: f64,
    rate: f32,
    pan: f32,
    gain: f32,
    target_gain: f32,
    fading_out: bool,
    is_studio: bool,
}

struct LiveRecorder {
    rate: f32,
    engine: EngineSynth,
    door_l: Duct,
    door_r: Duct,
    hatch: Duct,
    dash: Duct,
    room_l: Duct,
    room_r: Duct,
    ceiling: Duct,
    rumble_l: LowPass,
    rumble_r: LowPass,
    rpm: f32,
    load: f32,
    throttle: f32,
    brake: f32,
    speed: f32,
    voice: f32,
    pan: f32,
    cabin: f32,
    rear: f32,
    master_gain: f32,
    tracking: f32,
    fade: f32,
    k_master: f32,
    k_shot_in: f32,
    k_shot_out: f32,
    cmd: MotorCommand,
    bed_targets: [BedTarget; 6],
    beds: [LiveBed; 6],
    cues: [Option<WavClip>; 12],
    shots: Vec<ActiveShot>,
    sample_cursor: u64,
}

impl LiveRecorder {
    fn new(rate: f32) -> Self {
        let k_for = |tau: f32| 1.0 - (-1.0 / (tau * rate)).exp();
        let make_bed = |i: usize| {
            let is_long = i == 0 || i == 5;
            LiveBed {
                clip: None,
                pos: 0.0,
                gain: 0.0,
                rate: 1.0,
                pan: 0.0,
                k_gain: k_for(if is_long { 0.056 } else { 0.019 }),
                k_rate: k_for(0.053),
                k_pan: k_for(0.034),
                is_studio: i == 5,
            }
        };
        Self {
            rate,
            engine: EngineSynth::new(rate),
            door_l: Duct::new(rate, 134, 5042.0, 0.33),
            door_r: Duct::new(rate, 163, 4311.0, 0.32),
            hatch: Duct::new(rate, 311, 2670.0, -0.43),
            dash: Duct::new(rate, 457, 3171.0, 0.37),
            room_l: Duct::new(rate, 1777, 3971.0, 0.54),
            room_r: Duct::new(rate, 2347, 4511.0, -0.48),
            ceiling: Duct::new(rate, 3163, 2802.0, 0.43),
            rumble_l: LowPass::new(rate, 26.0),
            rumble_r: LowPass::new(rate, 26.0),
            rpm: 1130.0,
            load: 1.0,
            throttle: 0.0,
            brake: 0.0,
            speed: 0.0,
            voice: 0.0,
            pan: 0.0,
            cabin: 0.0,
            rear: 0.0,
            master_gain: 0.0,
            tracking: k_for(0.011),
            fade: k_for(0.035),
            k_master: k_for(0.012),
            k_shot_in: k_for(0.002),
            k_shot_out: k_for(0.009),
            cmd: MotorCommand::default(),
            bed_targets: [BedTarget::default(); 6],
            beds: [
                make_bed(0),
                make_bed(1),
                make_bed(2),
                make_bed(3),
                make_bed(4),
                make_bed(5),
            ],
            cues: std::array::from_fn(|_| None),
            shots: Vec::with_capacity(32),
            sample_cursor: 0,
        }
    }

    fn pull_shared(&mut self, shared: &Arc<Mutex<SharedAudioInput>>, target_master: &mut f32) {
        if let Ok(mut guard) = shared.try_lock() {
            *target_master = guard.master_gain;
            self.cmd = guard.motor;
            self.bed_targets = guard.beds;
            if guard.clips_dirty {
                for i in 0..6 {
                    if self.beds[i].clip.is_none()
                        && let Some(c) = guard.loaded_loops[i].clone()
                    {
                        self.beds[i].clip = Some(c);
                    }
                }
                for i in 0..12 {
                    if self.cues[i].is_none()
                        && let Some(c) = guard.loaded_cues[i].clone()
                    {
                        self.cues[i] = Some(c);
                    }
                }
                guard.clips_dirty = false;
            }
            while let Some(ev) = guard.events.pop_front() {
                match ev {
                    AudioEvent::ReleaseAll => {
                        for shot in &mut self.shots {
                            shot.fading_out = true;
                            shot.target_gain = 0.0;
                        }
                    }
                    AudioEvent::ReleaseCue(idx) => {
                        for shot in &mut self.shots {
                            if shot.cue_idx == idx {
                                shot.fading_out = true;
                                shot.target_gain = 0.0;
                            }
                        }
                    }
                    AudioEvent::Cue {
                        idx,
                        gain,
                        rate,
                        pan,
                        offset_secs,
                    } => {
                        if gain < 0.001 || *target_master <= 0.0001 {
                            continue;
                        }
                        if let Some(clip) = self.cues.get(idx).and_then(|c| c.clone()) {
                            let start_pos = (offset_secs as f64) * clip.sample_rate as f64;
                            if start_pos < clip.samples.len() as f64 {
                                let is_studio = matches!(idx, 6 | 7 | 8); // pass, unbake, switch
                                self.shots.push(ActiveShot {
                                    cue_idx: idx,
                                    clip,
                                    pos: start_pos,
                                    rate,
                                    pan: pan.clamp(-1.0, 1.0),
                                    gain: if offset_secs > 0.0 { 0.0 } else { gain },
                                    target_gain: gain,
                                    fading_out: false,
                                    is_studio,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    fn next_stereo(&mut self, target_master: f32) -> [f32; 2] {
        self.master_gain = ease(self.master_gain, target_master, self.k_master);
        self.rpm = ease(self.rpm, self.cmd.rpm, self.tracking);
        self.throttle = ease(self.throttle, self.cmd.throttle, self.tracking);
        self.brake = ease(self.brake, self.cmd.brake, self.tracking);
        self.speed = ease(self.speed, self.cmd.speed, self.tracking);
        self.load = ease(self.load, self.cmd.load, self.tracking);
        self.voice = ease(self.voice, self.cmd.voice, self.fade);
        self.cabin = ease(self.cabin, self.cmd.cabin, self.fade);
        self.pan = ease(self.pan, self.cmd.pan, self.fade);
        self.rear = ease(self.rear, self.cmd.rear, self.fade);

        let mut dl = 0.0f32;
        let mut dr = 0.0f32;
        let mut sl = 0.0f32;
        let mut sr = 0.0f32;

        // Mix 6 looping beds.
        for (i, bed) in self.beds.iter_mut().enumerate() {
            let tgt = self.bed_targets[i];
            bed.gain = ease(bed.gain, tgt.gain, bed.k_gain);
            bed.rate = ease(bed.rate, tgt.rate, bed.k_rate);
            bed.pan = ease(bed.pan, tgt.pan, bed.k_pan);
            if let Some(clip) = &bed.clip {
                if bed.gain > 1e-5 {
                    let frame = clip.sample_linear(bed.pos, true);
                    let angle = (bed.pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
                    let pan_l = angle.cos() * std::f32::consts::SQRT_2;
                    let pan_r = angle.sin() * std::f32::consts::SQRT_2;
                    if bed.is_studio {
                        sl += frame[0] * bed.gain * pan_l;
                        sr += frame[1] * bed.gain * pan_r;
                    } else {
                        dl += frame[0] * bed.gain * pan_l;
                        dr += frame[1] * bed.gain * pan_r;
                    }
                }
                let step = (clip.sample_rate as f64 / self.rate as f64) * bed.rate as f64;
                bed.pos += step;
                let len = clip.samples.len() as f64;
                if len > 0.0 && bed.pos >= len {
                    bed.pos %= len;
                }
            }
        }

        // Mix active one-shot cues.
        let mut i = 0;
        while i < self.shots.len() {
            let shot = &mut self.shots[i];
            let k = if shot.fading_out {
                self.k_shot_out
            } else {
                self.k_shot_in
            };
            shot.gain = ease(shot.gain, shot.target_gain, k);
            let done = shot.pos >= shot.clip.samples.len() as f64
                || (shot.fading_out && shot.gain < 1e-4);
            if done {
                self.shots.swap_remove(i);
                continue;
            }
            let frame = shot.clip.sample_linear(shot.pos, false);
            let angle = (shot.pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
            let pan_l = angle.cos() * std::f32::consts::SQRT_2;
            let pan_r = angle.sin() * std::f32::consts::SQRT_2;
            if shot.is_studio {
                sl += frame[0] * shot.gain * pan_l;
                sr += frame[1] * shot.gain * pan_r;
            } else {
                dl += frame[0] * shot.gain * pan_l;
                dr += frame[1] * shot.gain * pan_r;
            }
            shot.pos += (shot.clip.sample_rate as f64 / self.rate as f64) * shot.rate as f64;
            i += 1;
        }

        // Mix physical engine synthesizer (exact motor.js Recorder graph).
        let mut a = dl;
        let mut b = dr;
        if self.voice > 1e-5 {
            self.engine.tick_live(
                self.rpm,
                self.throttle,
                self.brake,
                self.speed,
                self.cmd.gear,
                self.load,
            );
            let gain = self.voice * (1.0 - 0.19 * (1.0 - (3.0 * self.load).min(1.0)));
            a += gain * (self.engine.left + self.rear * (self.engine.rear - self.engine.left));
            b += gain * (self.engine.right + self.rear * (self.engine.rear - self.engine.right));
        }
        a *= 1.0 - self.pan;
        b *= 1.0 + self.pan;
        let mono = 0.5 * (a + b);
        let hatch = self.hatch.tick(mono);
        let dash = self.dash.tick(mono);
        let lh = self.door_l.tick(a);
        let rh = self.door_r.tick(b);
        let cab_l = a + self.cabin * (0.29 * lh - 0.083 * rh + 0.24 * hatch + 0.097 * dash);
        let cab_r = b + self.cabin * (0.23 * rh - 0.104 * lh + 0.19 * hatch - 0.145 * dash);
        let roof = self.ceiling.tick((sl + sr) * 0.5);
        let room_a = self.room_l.tick(sl + roof * 0.56);
        let room_b = self.room_r.tick(sr + roof * 0.45);
        let l = cab_l + sl + 0.34 * room_a + 0.19 * room_b + 0.21 * roof;
        let r = cab_r + sr + 0.35 * room_b + 0.15 * room_a + 0.19 * roof;
        self.sample_cursor += 1;
        let out_l = soft_limit(1.27 * (l - self.rumble_l.tick(l))) * self.master_gain;
        let out_r = soft_limit(1.27 * (r - self.rumble_r.tick(r))) * self.master_gain;
        [out_l, out_r]
    }
}

struct AudioStreamHandle {
    _stream: cpal::Stream,
    sample_rate: u32,
}

#[derive(Clone)]
struct Mark {
    mode: GameMode,
    pass: ReplayPass,
    playing: bool,
    camera: CameraView,
    auto: bool,
    lights: u8,
    volume: f32,
    time: f64,
    gear: i32,
    throttle: f64,
    handbrake: bool,
    wiper: u8,
    angle: f64,
    hit: f64,
    damage: f64,
    bent: usize,
    resets: u32,
    load: f64,
    air: f64,
    puddle: f64,
    #[allow(dead_code)]
    gravel: f64,
    mud: f64,
}

#[derive(Resource)]
struct AudioEngineState {
    shared: Arc<Mutex<SharedAudioInput>>,
    sample_rate: u32,
    last: Option<Mark>,
    wipe_start: Option<f64>,
    intro_elapsed: f64,
    intro_gear: i32,
    shift_time: f64,
    overrun_time: f64,
    bump_time: f64,
    cut_time: f64,
    contact_time: f64,
    water_time: f64,
    volume_tick: f64,
    clock: f64,
}

impl AudioEngineState {
    fn queue_event(&self, ev: AudioEvent) {
        if let Ok(mut g) = self.shared.lock() {
            if g.events.len() < 128 {
                g.events.push_back(ev);
            }
        }
    }

    fn cue(&self, idx: usize, gain: f64, rate: f64, pan: f64, offset_secs: f64) {
        self.queue_event(AudioEvent::Cue {
            idx,
            gain: gain as f32,
            rate: rate as f32,
            pan: pan as f32,
            offset_secs: offset_secs as f32,
        });
    }
}

fn spawn_wav_loader(shared: Arc<Mutex<SharedAudioInput>>) {
    thread::Builder::new()
        .name("wetline-audio-loader".to_string())
        .spawn(move || {
            let base = PathBuf::from("assets/audio");
            for (i, name) in LOOP_NAMES.iter().enumerate() {
                let p = base.join(format!("{name}.wav"));
                match WavClip::load(&p) {
                    Ok(clip) => {
                        if let Ok(mut g) = shared.lock() {
                            g.loaded_loops[i] = Some(clip);
                            g.clips_dirty = true;
                        }
                    }
                    Err(e) => warn!("Audio loop load skipped: {e}"),
                }
            }
            for (i, name) in CUE_NAMES.iter().enumerate() {
                let p = base.join(format!("{name}.wav"));
                match WavClip::load(&p) {
                    Ok(clip) => {
                        if let Ok(mut g) = shared.lock() {
                            g.loaded_cues[i] = Some(clip);
                            g.clips_dirty = true;
                        }
                    }
                    Err(e) => warn!("Audio cue load skipped: {e}"),
                }
            }
        })
        .ok();
}

fn init_cpal_stream(shared: Arc<Mutex<SharedAudioInput>>) -> Option<AudioStreamHandle> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let supported = device.default_output_config().ok()?;
    let config: StreamConfig = supported.config();
    let sample_rate = config.sample_rate;
    let channels = config.channels as usize;
    let err_fn = |err| warn!("cpal audio stream error: {err}");

    let stream = match supported.sample_format() {
        SampleFormat::F32 => {
            let mut rec = LiveRecorder::new(sample_rate as f32);
            let mut target_master = 0.0f32;
            let shared_cb = shared.clone();
            device.build_output_stream(
                &config,
                move |out: &mut [f32], _| {
                    rec.pull_shared(&shared_cb, &mut target_master);
                    for frame in out.chunks_mut(channels) {
                        let s = rec.next_stereo(target_master);
                        if channels == 1 {
                            frame[0] = 0.5 * (s[0] + s[1]);
                        } else {
                            frame[0] = s[0];
                            frame[1] = s[1];
                            for ch in frame.iter_mut().skip(2) {
                                *ch = 0.0;
                            }
                        }
                    }
                },
                err_fn,
                None,
            )
        }
        SampleFormat::I16 => {
            let mut rec = LiveRecorder::new(sample_rate as f32);
            let mut target_master = 0.0f32;
            let shared_cb = shared.clone();
            device.build_output_stream(
                &config,
                move |out: &mut [i16], _| {
                    rec.pull_shared(&shared_cb, &mut target_master);
                    for frame in out.chunks_mut(channels) {
                        let s = rec.next_stereo(target_master);
                        let to_i16 = |x: f32| (x.clamp(-1.0, 1.0) * 32767.0) as i16;
                        if channels == 1 {
                            frame[0] = to_i16(0.5 * (s[0] + s[1]));
                        } else {
                            frame[0] = to_i16(s[0]);
                            frame[1] = to_i16(s[1]);
                            for ch in frame.iter_mut().skip(2) {
                                *ch = 0;
                            }
                        }
                    }
                },
                err_fn,
                None,
            )
        }
        SampleFormat::U16 => {
            let mut rec = LiveRecorder::new(sample_rate as f32);
            let mut target_master = 0.0f32;
            let shared_cb = shared.clone();
            device.build_output_stream(
                &config,
                move |out: &mut [u16], _| {
                    rec.pull_shared(&shared_cb, &mut target_master);
                    for frame in out.chunks_mut(channels) {
                        let s = rec.next_stereo(target_master);
                        let to_u16 = |x: f32| ((x.clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16;
                        if channels == 1 {
                            frame[0] = to_u16(0.5 * (s[0] + s[1]));
                        } else {
                            frame[0] = to_u16(s[0]);
                            frame[1] = to_u16(s[1]);
                            for ch in frame.iter_mut().skip(2) {
                                *ch = 32768;
                            }
                        }
                    }
                },
                err_fn,
                None,
            )
        }
        other => {
            warn!("Unsupported cpal output format: {other:?}");
            return None;
        }
    }
    .ok()?;
    stream.play().ok()?;
    Some(AudioStreamHandle {
        _stream: stream,
        sample_rate,
    })
}

fn setup_audio(world: &mut World) {
    let capture = world.resource::<CaptureConfig>();
    let shared = Arc::new(Mutex::new(SharedAudioInput::default()));
    let mut sample_rate = 48_000u32;
    if !capture.exit_after_capture {
        if let Some(handle) = init_cpal_stream(shared.clone()) {
            sample_rate = handle.sample_rate;
            world.insert_non_send(handle);
            spawn_wav_loader(shared.clone());
        } else {
            warn!("No audio output device available; running silent.");
        }
    }
    world.insert_resource(AudioEngineState {
        shared,
        sample_rate,
        last: None,
        wipe_start: None,
        intro_elapsed: 0.0,
        intro_gear: 0,
        shift_time: -1.0,
        overrun_time: -1.0,
        bump_time: -1.0,
        cut_time: -1.0,
        contact_time: -1.0,
        water_time: -1.0,
        volume_tick: -1.0,
        clock: 0.0,
    });
}

#[allow(clippy::too_many_arguments)]
fn update_audio_system(
    time: Res<Time>,
    mode: Res<State<GameMode>>,
    camera: Res<CameraView>,
    pass: Res<ReplayPass>,
    settings: Res<Settings>,
    session: Res<SessionState>,
    state: Res<CarState>,
    intro_clock: Option<Res<crate::hud::IntroVideoClock>>,
    window_focus: Option<Res<crate::input::WindowFocusState>>,
    mut engine: ResMut<AudioEngineState>,
) {
    let dt = time.delta_secs_f64();
    engine.clock += dt;
    let cur_mode = *mode.get();
    let cur_pass = if cur_mode == GameMode::Replay {
        *pass
    } else {
        ReplayPass::Regular
    };
    let focused = window_focus.as_ref().is_none_or(|f| f.0);
    // Zero ALL live cpal voices/beds in GameMode::Film (rodio owns the 48kHz film soundtrack) or unfocused window.
    if cur_mode == GameMode::Film || !focused {
        engine.queue_event(AudioEvent::ReleaseAll);
        if let Ok(mut g) = engine.shared.lock() {
            g.master_gain = 0.0;
            g.motor.voice = 0.0;
            for b in &mut g.beds {
                *b = BedTarget::default();
            }
        }
        engine.last = None;
        return;
    }
    let playing = matches!(cur_mode, GameMode::Countdown | GameMode::Racing)
        || (cur_mode == GameMode::Replay && session.replay_playing);

    let next = Mark {
        mode: cur_mode,
        pass: cur_pass,
        playing,
        camera: *camera,
        auto: settings.auto,
        lights: session.lights,
        volume: settings.volume,
        time: state.time,
        gear: state.gear,
        throttle: state.throttle,
        handbrake: state.handbrake,
        wiper: state.wiper,
        angle: state.wiper_angle,
        hit: state.hit,
        damage: state.damage,
        bent: state.bent.len(),
        resets: state.resets,
        load: state.load,
        air: state.air,
        puddle: state.puddle,
        gravel: state.gravel,
        mud: state.mud,
    };

    let prev = engine.last.clone();
    engine.last = Some(next.clone());

    let intro = cur_mode == GameMode::Intro;
    let orbit = cur_pass == ReplayPass::Orbit;
    let demo = matches!(
        cur_pass,
        ReplayPass::Wireframe | ReplayPass::Clay | ReplayPass::Normals
    );
    let live = playing && !orbit && !intro;
    let gain = settings.volume.clamp(0.0, 1.0);
    let new_scene = match &prev {
        None => true,
        Some(p) => {
            p.playing != playing
                || orbit != (p.pass == ReplayPass::Orbit)
                || (p.mode == GameMode::Intro) != intro
                || p.resets != state.resets
                || state.time < p.time
                || state.time - p.time > 0.17
        }
    };

    if new_scene || gain <= 0.0001 {
        engine.queue_event(AudioEvent::ReleaseAll);
        engine.wipe_start = None;
        engine.shift_time = -1.0;
        engine.overrun_time = -1.0;
        engine.bump_time = -1.0;
        engine.cut_time = -1.0;
        engine.contact_time = -1.0;
        engine.water_time = -1.0;
    }

    if intro {
        if let Some(ic) = intro_clock {
            engine.intro_elapsed = (ic.0 as f64).max(0.0);
            if new_scene {
                engine.intro_gear = 0;
            }
        } else if new_scene {
            engine.intro_elapsed = 0.0;
            engine.intro_gear = 0;
        } else {
            engine.intro_elapsed += dt;
        }
        let t = engine.intro_elapsed;
        let past = smoothf64(1.42, 2.24, t);
        let close = (-(((t - 1.73) / 1.12).powi(2))).exp();
        let fade = smoothf64(0.0, 0.12, t) * smoothf64(5.02, 4.44, t);
        let speed = 4.6 + 4.7 * t;
        let gear = if t < 1.88 {
            1
        } else if t < 2.67 {
            2
        } else if t < 3.92 {
            3
        } else {
            4
        };
        let cut = (t - 1.88).abs().min((t - 2.67).abs()).min((t - 3.92).abs());
        let rpm_scale = [0.0, 535.0, 421.0, 315.0, 231.0][gear as usize];
        let cmd = MotorCommand {
            rpm: (speed * rpm_scale * (1.04 - 0.098 * past)) as f32,
            throttle: ((0.47 + 0.51 * smoothf64(0.18, 0.88, t)) * (0.17 + 0.83 * smoothf64(0.0, 0.1, cut))) as f32,
            gear,
            speed: speed as f32,
            load: 1.0,
            brake: 0.0,
            cabin: 0.0,
            rear: (0.94 * past) as f32,
            pan: (0.08 - 0.52 * past + 0.16 * smoothf64(2.46, 4.87, t)) as f32,
            voice: ((0.15 + 0.85 * close) * fade) as f32,
        };
        let spray = close * smoothf64(0.28, 0.94, t) * fade;
        if let Ok(mut g) = engine.shared.lock() {
            g.master_gain = gain;
            g.motor = cmd;
            g.beds[0] = BedTarget { gain: (0.65 + 0.39 * spray) as f32, rate: 1.0, pan: 0.0 }; // rain
            g.beds[1] = BedTarget { gain: (2.95 * spray) as f32, rate: (0.68 + speed * 0.018) as f32, pan: 0.0 }; // tyres
            g.beds[2] = BedTarget { gain: (2.78 * spray) as f32, rate: (0.76 + speed * 0.011) as f32, pan: 0.0 }; // slide
            g.beds[3] = BedTarget { gain: (1.46 * spray) as f32, rate: 1.13, pan: 0.0 }; // wind
            g.beds[4] = BedTarget::default(); // gravel
            g.beds[5] = BedTarget::default(); // studio
        }
        if engine.intro_gear != 0 && engine.intro_gear != gear {
            engine.cue(1, 0.55 * close, 1.0, 0.0, 0.0); // shift
            if gear == 2 {
                engine.cue(4, 0.63, 0.90, 0.0, 0.0); // wash
            }
        }
        engine.intro_gear = gear;
        return;
    }

    let windscreen = cur_pass == ReplayPass::Droplets;
    let puddles = cur_pass == ReplayPass::Road;
    let inside = *camera == CameraView::Onboard;
    let title = matches!(cur_mode, GameMode::Title | GameMode::Results | GameMode::Loading);
    let body = if inside {
        1.0
    } else if *camera == CameraView::Bonnet {
        0.81
    } else {
        0.70
    };
    let voice_scale = if demo {
        0.24
    } else if windscreen {
        0.65
    } else if puddles {
        0.82
    } else {
        1.0
    };
    let motor = MotorCommand {
        rpm: if title { 1130.0 } else { state.rpm as f32 },
        throttle: if title { 0.0 } else { state.throttle as f32 },
        speed: state.speed as f32,
        gear: state.gear,
        load: state.load as f32,
        brake: state.brake as f32,
        cabin: if title || *camera == CameraView::Chase {
            0.0
        } else if inside {
            1.0
        } else {
            0.18
        },
        rear: if title || *camera == CameraView::Chase {
            0.83
        } else {
            0.0
        },
        pan: 0.0,
        voice: if live {
            (voice_scale * body) as f32
        } else if title {
            0.35
        } else {
            0.0
        },
    };
    let weather = if live {
        (if windscreen { 1.7 } else if inside { 1.0 } else { 0.68 }) * (if demo { 0.34 } else { 1.0 })
    } else if orbit {
        0.0
    } else if title {
        0.88
    } else {
        0.28
    };
    let studio_bed = if orbit {
        1.0
    } else if demo {
        0.72
    } else {
        0.0
    };
    let surface = (if demo { 0.36 } else if puddles { 1.31 } else { 1.0 })
        * (if inside { 1.0 } else { 1.13 });

    // Compute road beds (tyres, slide, gravel, wind) exactly per audio.ts::road.
    let [fl, fr, rl, rr] = state.wheels;
    let rolling = 0.25
        * (fl.rim_speed.abs() + fr.rim_speed.abs() + rl.rim_speed.abs() + rr.rim_speed.abs());
    let movement = state.speed.max(rolling * 0.58);
    let rise = (movement / 32.0).clamp(0.0, 1.3);
    let contact = state.load.clamp(0.0, 2.18).sqrt() * smoothf64(0.02, 3.4, movement);
    let side = ((fr.load + rr.load - fl.load - rl.load) * 0.11).clamp(-0.39, 0.39);
    let cut = ((fr.gravel + rr.gravel - fl.gravel - rl.gravel) * 0.29).clamp(-0.52, 0.52);
    let rub = (state.steer.abs() * 5.97
        + state.brake * 0.6
        + 0.72 * state.slip
        + if state.handbrake { 1.0 } else { 0.0 })
    .clamp(0.0, 1.0);
    let slip = smoothf64(0.10, 0.49, state.slip);
    let gravel = (state.gravel + 0.16 * smoothf64(0.0, 0.14, state.offroad)).clamp(0.0, 1.0);
    let road_level = if live { surface } else { 0.0 };
    let road = road_level * contact * (0.46 + 0.69 * rise) / 0.46;
    let wet = 1.0 + 0.67 * state.puddle;

    if let Ok(mut g) = engine.shared.lock() {
        g.master_gain = gain;
        g.motor = motor;
        g.beds[0] = BedTarget {
            gain: weather as f32,
            rate: (1.0 + (state.speed * 0.0014).min(0.06)) as f32,
            pan: 0.0,
        };
        g.beds[1] = BedTarget {
            gain: (road * wet * (1.0 - 0.41 * gravel)) as f32,
            rate: (0.69 + 0.31 * rise) as f32,
            pan: side as f32,
        };
        g.beds[2] = BedTarget {
            gain: (road * rub * (1.0 + 2.1 * slip) * (1.0 - 0.55 * gravel)) as f32,
            rate: (0.76 + 0.24 * rise) as f32,
            pan: side as f32,
        };
        g.beds[3] = BedTarget {
            gain: (road_level * (state.speed / 32.0).clamp(0.0, 1.3).powi(2)) as f32,
            rate: (0.83 + 0.17 * rise) as f32,
            pan: 0.0,
        };
        g.beds[4] = BedTarget {
            gain: (road_level * contact * gravel.sqrt() * (0.81 + 0.24 * rise)) as f32,
            rate: (0.78 + 0.34 * rise) as f32,
            pan: cut as f32,
        };
        g.beds[5] = BedTarget {
            gain: studio_bed as f32,
            rate: 1.0,
            pan: 0.0,
        };
    }

    if let Some(p) = prev
        && gain > 0.0001
    {
        // UI / mode / pass switch cues (audio.ts::switches)
        if p.pass != next.pass {
            engine.cue(6, 0.94, 1.0, 0.0, 0.0); // pass
            if p.pass == ReplayPass::Orbit || next.pass == ReplayPass::Orbit {
                engine.cue(
                    7,
                    1.0,
                    if next.pass == ReplayPass::Orbit { 1.0 } else { 1.16 },
                    0.0,
                    0.0,
                ); // unbake
            }
        } else if p.mode != next.mode
            && !(p.mode == GameMode::Countdown && next.mode == GameMode::Racing)
        {
            engine.cue(8, 0.21, if next.playing { 1.09 } else { 0.96 }, 0.0, 0.0); // switch
        } else if p.wiper != next.wiper
            || p.camera != next.camera
            || p.auto != next.auto
            || p.handbrake != next.handbrake
            || p.resets != next.resets
            || p.playing != next.playing
        {
            engine.cue(
                8,
                0.32,
                if p.handbrake != next.handbrake { 0.72 } else { 1.0 },
                0.09,
                0.0,
            );
        } else if (next.volume - p.volume).abs() > 1e-4 && engine.clock - engine.volume_tick > 0.08 {
            engine.cue(8, 0.21, 0.83 + next.volume as f64 * 0.35, 0.0, 0.0);
            engine.volume_tick = engine.clock;
        }
        if next.playing && next.lights != 0 && next.lights != p.lights {
            engine.cue(
                8,
                if next.lights == 6 { 0.32 } else { 0.16 },
                if next.lights == 6 { 1.08 } else { 0.76 },
                0.0,
                0.0,
            );
        }

        if live && !new_scene {
            // Driving events (audio.ts::events)
            let t = state.time;
            if p.gear != state.gear {
                engine.cue(
                    1,
                    0.99 * surface,
                    if p.gear > state.gear { 0.91 } else { 1.025 },
                    0.0,
                    0.0,
                ); // shift
                engine.shift_time = t;
            }
            if p.throttle > 0.38
                && state.throttle <= 0.38
                && state.rpm > 2950.0
                && t - engine.shift_time > 0.23
                && t - engine.overrun_time > 0.45
            {
                engine.cue(
                    2,
                    (0.38 + state.rpm / 9700.0) * surface,
                    0.87 + state.rpm / 43000.0,
                    -0.09,
                    0.0,
                ); // overrun
                engine.overrun_time = t;
            }
            let hard = state.damage > p.damage || state.hit > 0.41;
            let hit = state.hit > p.hit + 0.047
                || state.damage > p.damage
                || state.bent.len() > p.bent;
            if hit && t - engine.contact_time > 0.26 {
                let pan = state.d.signum() * 0.38;
                engine.cue(
                    9,
                    surface * (0.37 + 0.59 * state.hit),
                    if hard { 0.91 } else { 1.19 },
                    pan,
                    0.0,
                ); // impact
                engine.cue(
                    10,
                    surface * (0.11 + 0.63 * state.hit),
                    if hard { 0.86 } else { 1.23 },
                    pan,
                    0.0,
                ); // rattle
                if hard {
                    engine.cue(5, surface * (0.29 + 0.53 * state.hit), 0.89, pan * 0.5, 0.0); // landing
                }
                engine.contact_time = t;
            }
            let land = p.air > 0.036 && state.air < p.air;
            let rough = state.speed > 5.0
                && state.load > 1.62
                && (state.offroad > 0.0 || state.gravel > 0.13);
            if (land || rough || (state.load > 2.25 && p.load < 2.25))
                && t - engine.bump_time > 0.43
                && t - engine.contact_time > 0.28
            {
                let force = if land {
                    (0.56 + 1.67 * p.air).clamp(0.0, 1.0)
                } else {
                    (0.17 * (state.load - 1.0)).clamp(0.09, 0.57)
                };
                engine.cue(5, surface * force, if land { 1.0 } else { 1.22 }, 0.0, 0.0);
                engine.cue(10, surface * force * 0.39, 1.18, 0.0, 0.0);
                engine.bump_time = t;
            }
            if state.speed > 3.0
                && state.puddle > 0.088
                && p.puddle <= 0.088
                && t - engine.water_time > 0.57
            {
                let pan = ((state.wheels[1].puddle - state.wheels[0].puddle) * 0.37).clamp(-0.37, 0.37);
                engine.cue(4, surface * (state.speed / 27.0).clamp(0.19, 0.87), 1.08, pan, 0.0); // wash
                engine.water_time = t;
            }
            if state.speed > 3.0 && state.puddle > 0.55 && p.puddle <= 0.55 {
                engine.cue(11, surface * (state.speed / 26.0).clamp(0.29, 1.27), 1.0, 0.0, 0.0); // splash
                engine.cue(4, surface * (state.speed / 22.0).clamp(0.32, 1.08), 0.86, 0.0, 0.0); // wash
            }
            if state.speed > 3.0
                && state.gravel > 0.12
                && state.mud > p.mud
                && t - engine.cut_time > 0.62
            {
                engine.cue(
                    3,
                    surface * (0.41 + 0.75 * state.gravel),
                    0.87 + (state.speed / 75.0).clamp(0.0, 0.32),
                    state.d.signum() * 0.28,
                    0.0,
                ); // mud
                engine.cut_time = t;
            }

            // Wiper blade phase-locked stroke cue (audio.ts::wiper)
            let w_level = (if inside { 1.0 } else { 0.35 })
                * (if windscreen { 1.37 } else if demo { 0.4 } else { 1.0 });
            let delta = state.wiper_angle - p.angle;
            if delta.abs() < 1e-6 {
                if state.wiper_angle < -1.299 && state.time > p.time {
                    engine.wipe_start = None;
                }
            } else {
                let outward = ((-state.wiper_angle - 0.025) / 1.275).clamp(-1.0, 1.0).acos()
                    * 1.30
                    / std::f64::consts::TAU;
                let phase = if delta > 0.0 { outward } else { 1.30 - outward };
                let elapsed = engine
                    .wipe_start
                    .map(|ws| engine.clock - ws)
                    .unwrap_or(f64::INFINITY);
                if (elapsed - phase).abs() > 0.13 {
                    if elapsed < 1.22 {
                        engine.queue_event(AudioEvent::ReleaseCue(0)); // wiper
                    }
                    engine.cue(0, w_level, 1.0, 0.0, phase);
                    engine.wipe_start = Some(engine.clock - phase);
                }
            }
        }
    }
    let _ = engine.sample_rate;
}

pub struct AudioPlugin;

impl Plugin for AudioPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_audio)
            .add_systems(Update, update_audio_system);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn film_audio_smoke_and_bounds() {
        // Render first 0.2s and confirm finite samples, non-silence, and exact soft limit.
        let seg = compose_film(0.0, FILM_SAMPLE_RATE / 5);
        assert_eq!(seg.len(), FILM_SAMPLE_RATE / 5);
        let mut peak = 0.0f32;
        for s in &seg {
            assert!(s.l.is_finite() && s.r.is_finite());
            peak = peak.max(s.l.abs()).max(s.r.abs());
        }
        assert!(peak > 0.05 && peak <= 0.85, "unexpected peak: {peak}");
    }
}
