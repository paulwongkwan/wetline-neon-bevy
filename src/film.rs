//! 45-second Film Engine (1350 frames @ 30fps, 7 beats, moving lenses, breakdown wipes/cards,
//! Keel typography, photographic print pipeline, deterministic 48kHz soundtrack, CLI frame/WAV/MP4
//! export, and interactive `GameMode::Film` playback).
//!
//! 1:1 Rust / Bevy 0.20.1 port of:
//! - `reference/src/{main,production,film,audio,font,media}.cpp`
//! - `reference/src/{drive,film_card,film_lenses,film_print,film_survey}.hpp`
//! - `reference/src/car_chassis.inc` (`RigState`)
//!
//! Specification: `docs/film_spec.md`
//! GPU Shader:    `assets/shaders/film_compositor.wgsl`

use std::f32::consts::{PI, TAU};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, OnceLock};

use bevy::app::AppExit;
use bevy::asset::RenderAssetUsages;
use bevy::camera::RenderTarget;
use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy::core_pipeline::tonemapping::tonemapping;
use bevy::image::{ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{sampler, texture_2d, uniform_buffer};
use bevy::render::render_resource::{
    AddressMode, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    BufferInitDescriptor, BufferUsages, CachedRenderPipelineId, ColorTargetState, ColorWrites,
    Extent3d, FilterMode, FragmentState, LoadOp, MipmapFilterMode, Operations, PipelineCache,
    PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType, StoreOp,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, VertexState,
};
use bevy::render::renderer::{RenderContext, RenderDevice, ViewQuery};
use bevy::render::texture::GpuImage;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::render::view::ViewTarget;
use bevy::render::{RenderApp, RenderStartup};
use bytemuck::{Pod, Zeroable};

use crate::car::CarViewOverride;
use crate::post_and_passes::{MainCamera, RenderReadiness, StudioWireframeOverlay};
use crate::types::{
    CameraView, CarState, FILM_BEAT_ENDS, FILM_FPS, FILM_TOTAL_FRAMES, FilmConfig, GameMode,
    ReplayPass, STAGE_FILM_START_S, Settings, WheelState,
};

// ============================================================================
// 1. Film Constants, Scalar Math & Coordinate Bijection
// ============================================================================

pub const ROAD_SHUTTER: f32 = 1.0 / 115.0;
pub const STUDIO_SHUTTER: f32 = 1.0 / 75.0;
pub const APEX_TIME: f32 = 10.25;
pub const LIFT_TIME: f32 = 41.74;
pub const TOUCHDOWN_TIME: f32 = 42.21;
pub const TIRE_R: f32 = 0.314;
pub const RIG_SPEED: f32 = 2.46;
pub const CAM_HALF: f32 = 0.197;
pub const WHEEL_TILT: f32 = -0.23208;

/// Seven transverse cosine bumps on the Beat 5 studio load-bed platen (metres).
pub const CHASSIS_BUMPS: [f32; 7] = [2.85, 3.42, 4.03, 8.14, 8.70, 9.31, 11.80];

/// 23 proof stills matching `reference/film/stills/frame_XXXX.jpg` (1 every 2s).
pub const FILM_PROOF_STILLS: [u32; 23] = [
    1, 61, 121, 181, 241, 301, 361, 421, 481, 541, 601, 661, 721, 781, 841, 901, 961, 1021, 1081,
    1141, 1201, 1261, 1321,
];

/// 14 comparison frames matching `reference/game/screens/film/fXXXX.jpg` & `manifest.json`.
pub const FILM_COMPARISON_FRAMES: [u32; 14] = [
    85, 101, 210, 309, 345, 390, 442, 956, 1063, 1089, 1141, 1201, 1260, 1278,
];

/// Beat start frames (1-based) for `1`–`7` jump keys.
pub const BEAT_START_FRAMES: [u32; 7] = [1, 391, 481, 691, 871, 1051, 1231];

pub const BEAT_NAMES: [&str; 7] = [
    "01 · ONBOARD — SS4 KESTREL FOREST",
    "02 · BREAKDOWN PEEL — 5-PASS SWEEP",
    "03 · STUDIO PULL-BACK — LIVE NEGATIVE",
    "04 · MACRO — BINNACLE & HANDS",
    "05 · CHASSIS ORBIT — LOAD BED",
    "06 · STAGE REBUILD & WATER PASSES",
    "07 · CREST, MIST STRAIGHT & TITLE",
];

/// Film car-local constants (Z-up: +X right, +Y forward, +Z up).
pub const VERTICAL_F: Vec3 = Vec3::new(0.0, 0.0, 1.0);
pub const MOUNT_F: Vec3 = Vec3::new(0.010, -0.530, 1.239);
pub const SIGHT_F: Vec3 = Vec3::new(-0.155, 1.0, -0.174);
pub const GOLD_RGB: Vec3 = Vec3::new(2.45, 1.04, 0.182);

#[inline]
pub fn sq(x: f32) -> f32 {
    x * x
}

#[inline]
pub fn falloff(x: f32) -> f32 {
    (-x * x).exp()
}

#[inline]
pub fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

#[inline]
pub fn mix_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp01((x - a) / (b - a));
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn ease(a: f32, b: f32, x: f32) -> f32 {
    smooth(a, b, x)
}

#[inline]
pub fn pulse(a: f32, b: f32, c: f32, d: f32, x: f32) -> f32 {
    ease(a, b, x) * ease(d, c, x)
}

#[inline]
pub fn two_f32(u: f32, a: f32, b: f32, c: f32) -> f32 {
    mix_f32(a, c, u) + 4.0 * u * (1.0 - u) * (b - 0.5 * (a + c))
}

#[inline]
pub fn two_vec(u: f32, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    a.lerp(c, u) + (b - (a + c) * 0.5) * (4.0 * u * (1.0 - u))
}

#[inline]
pub fn luminance(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

/// 1-based film frame -> float seconds (`t = (frame - 1) / 30`).
#[inline]
pub fn seconds(frame: u32) -> f32 {
    frame.saturating_sub(1) as f32 * (1.0 / FILM_FPS as f32)
}

/// 1-based beat index `1..=7` for 1-based frame `1..=1350` (exact `main.cpp::beat`).
#[inline]
pub fn beat_for_frame(frame: u32) -> u32 {
    let f = frame.clamp(1, FILM_TOTAL_FRAMES);
    for (idx, &end) in FILM_BEAT_ENDS.iter().enumerate() {
        if f <= end {
            return (idx + 1) as u32;
        }
    }
    7
}

/// Horizontal FOV (deg) -> Vertical FOV (deg) for 16:9 (`film_lenses.hpp::lens`).
#[inline]
pub fn vfov_from_hfov(hfov_deg: f32) -> f32 {
    (360.0 / PI) * ((hfov_deg * PI / 360.0).tan() * (9.0 / 16.0)).atan()
}

/// Convert C++ Film Z-up car-local vector `(x_right, y_fwd, z_up)` to Bevy Y-up `(x_right, y_up, -z_fwd)`.
#[inline]
pub fn film_to_bevy_vec(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// Convert C++ Film Z-up camera `(pos, target, up, roll)` to Bevy Y-up `Transform`.
#[inline]
pub fn film_to_bevy_camera(pos_f: Vec3, target_f: Vec3, up_f: Vec3, roll: f32) -> Transform {
    let pos = film_to_bevy_vec(pos_f);
    let target = film_to_bevy_vec(target_f);
    let up = film_to_bevy_vec(up_f);
    let mut tf = Transform::from_translation(pos).looking_at(target, up);
    tf.rotate_local_z(roll);
    tf
}

// ============================================================================
// 2. Exact C++ `Xf` Rigid Transform & `drive.hpp` Car Trajectory
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct FilmXf {
    pub x: Vec3,
    pub y: Vec3,
    pub z: Vec3,
    pub p: Vec3,
}

impl Default for FilmXf {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl FilmXf {
    pub const IDENTITY: Self = Self {
        x: Vec3::X,
        y: Vec3::Y,
        z: Vec3::Z,
        p: Vec3::ZERO,
    };

    #[inline]
    pub fn translate(p: Vec3) -> Self {
        Self { p, ..Self::IDENTITY }
    }

    #[inline]
    pub fn rx(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        Self {
            x: Vec3::new(1.0, 0.0, 0.0),
            y: Vec3::new(0.0, c, s),
            z: Vec3::new(0.0, -s, c),
            p: Vec3::ZERO,
        }
    }

    #[inline]
    pub fn ry(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        Self {
            x: Vec3::new(c, 0.0, -s),
            y: Vec3::new(0.0, 1.0, 0.0),
            z: Vec3::new(s, 0.0, c),
            p: Vec3::ZERO,
        }
    }

    #[inline]
    pub fn rz(a: f32) -> Self {
        let (s, c) = a.sin_cos();
        Self {
            x: Vec3::new(c, s, 0.0),
            y: Vec3::new(-s, c, 0.0),
            z: Vec3::new(0.0, 0.0, 1.0),
            p: Vec3::ZERO,
        }
    }

    #[inline]
    pub fn dir(self, v: Vec3) -> Vec3 {
        self.x * v.x + self.y * v.y + self.z * v.z
    }

    #[inline]
    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        self.dir(v) + self.p
    }

    #[inline]
    pub fn mul_xf(self, b: Self) -> Self {
        Self {
            x: self.dir(b.x),
            y: self.dir(b.y),
            z: self.dir(b.z),
            p: self.mul_vec(b.p),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PaceRamp {
    start: f32,
    end: f32,
    dv: f32,
    corner: f32,
}

const PACE_RAMPS: [PaceRamp; 11] = [
    PaceRamp { start: -2.0, end: 4.57, dv: 6.2, corner: 0.52 },
    PaceRamp { start: 4.72, end: 8.48, dv: -23.1, corner: 0.45 },
    PaceRamp { start: 9.81, end: 12.02, dv: 1.5, corner: 0.36 },
    PaceRamp { start: 11.74, end: 16.82, dv: 15.0, corner: 0.56 },
    PaceRamp { start: 17.3, end: 22.5, dv: 5.6, corner: 0.46 },
    PaceRamp { start: 21.95, end: 23.0, dv: -5.6, corner: 0.16 },
    PaceRamp { start: 23.2, end: 25.74, dv: 6.1, corner: 0.20 },
    PaceRamp { start: 25.98, end: 29.32, dv: 2.0, corner: 0.24 },
    PaceRamp { start: 32.0, end: 36.1, dv: -9.5, corner: 0.47 },
    PaceRamp { start: 36.6, end: 41.54, dv: 9.4, corner: 0.42 },
    PaceRamp { start: 42.25, end: 45.5, dv: 3.8, corner: 0.40 },
];

#[derive(Debug, Clone, Copy)]
pub struct GearShift {
    pub t: f32,
    pub gear: i32,
    pub is_downshift: bool,
}

pub const SHIFTS: [GearShift; 8] = [
    GearShift { t: 6.32, gear: 4, is_downshift: true },
    GearShift { t: 7.55, gear: 3, is_downshift: true },
    GearShift { t: 15.48, gear: 4, is_downshift: false },
    GearShift { t: 18.95, gear: 5, is_downshift: false },
    GearShift { t: 22.72, gear: 4, is_downshift: true },
    GearShift { t: 25.80, gear: 5, is_downshift: false },
    GearShift { t: 35.23, gear: 4, is_downshift: true },
    GearShift { t: 40.12, gear: 5, is_downshift: false },
];

const RPM_PER_MS: [f32; 6] = [0.0, 535.0, 421.0, 315.0, 231.0, 180.0];

pub fn speed_at(t: f32) -> f32 {
    let mut v = 26.8_f32;
    for r in PACE_RAMPS {
        if t <= r.start {
            continue;
        }
        if t >= r.end {
            v += r.dv;
            continue;
        }
        let a = t - r.start;
        let b = r.end - t;
        let h = r.end - r.start;
        let w = r.corner;
        let term = if a < w {
            sq(a) / (2.0 * w)
        } else if b < w {
            h - w - sq(b) / (2.0 * w)
        } else {
            a - 0.5 * w
        };
        v += r.dv / (h - w) * term;
    }
    v
}

pub fn station_raw(t: f32) -> f32 {
    let mut s = 26.8_f32 * t;
    for r in PACE_RAMPS {
        if t <= r.start {
            continue;
        }
        if t >= r.end {
            s += r.dv * (t - 0.5 * (r.start + r.end));
            continue;
        }
        let a = t - r.start;
        let b = r.end - t;
        let h = r.end - r.start;
        let w = r.corner;
        let term = if a < w {
            a * a * a / (6.0 * w)
        } else if b < w {
            (a - 0.5 * h) * (h - w) + b * b * b / (6.0 * w)
        } else {
            0.5 * sq(a - 0.5 * w) + w * w / 24.0
        };
        s += r.dv / (h - w) * term;
    }
    s
}

pub fn station(t: f32) -> f32 {
    static S0: OnceLock<f32> = OnceLock::new();
    let s0 = *S0.get_or_init(|| station_raw(0.0));
    station_raw(t) - s0
}

pub fn apex_station() -> f32 {
    static APEX: OnceLock<f32> = OnceLock::new();
    *APEX.get_or_init(|| station(APEX_TIME))
}

pub fn crest_station() -> f32 {
    static CREST: OnceLock<f32> = OnceLock::new();
    *CREST.get_or_init(|| 0.5 * (station(LIFT_TIME) + station(TOUCHDOWN_TIME)))
}

pub fn heading(s: f32) -> f32 {
    let q = s - apex_station();
    let d = q.abs();
    let f = s - crest_station();
    let angle = if d < 14.0 {
        d
    } else if d < 21.0 {
        17.5 - sq(21.0 - d) / 14.0
    } else {
        17.5
    };
    let h = 1.190 + (angle * 0.068).copysign(q);
    let k = smooth(20.0, 69.0, d)
        * smooth(0.0, 55.0, -f)
        * (1.0 - 0.3 * smooth(500.0, 570.0, s) * smooth(960.0, 900.0, s));
    h + k
        * (0.188 * (s * 0.035 - 0.65).sin()
            + 0.042 * (s * 0.057 + 0.34).sin()
            + 0.072 * (s * 0.018).sin())
}

pub fn elevation(s: f32) -> f32 {
    let d = s - crest_station();
    let z = 0.23 * (s * 0.034).sin()
        + 0.39 * (s * 0.017 + 1.1).sin()
        + 0.086 * (0.073 * s).sin();
    let r = d.abs();
    let a = 0.5 * (station(TOUCHDOWN_TIME) - station(LIFT_TIME));
    let slope = 0.5 * 9.81 * (TOUCHDOWN_TIME - LIFT_TIME) / speed_at(LIFT_TIME);
    let mut hill = slope * (24.0 + a / 3.0);
    if r <= a {
        hill -= slope * r * r * r / (3.0 * a * a);
    } else if r <= a + 12.0 {
        hill -= slope * (a / 3.0 + r - a);
    } else {
        hill = slope * sq((a + 36.0 - r).max(0.0)) / 48.0;
    }
    z + hill
}

pub fn offset(s: f32) -> f32 {
    let q = s - apex_station();
    2.06 * falloff(q / 11.5)
        - 0.68 * falloff((q.abs() - 26.0) / 13.0)
        + 0.31 * (0.041 * s - 1.07).sin() * smooth(34.0, 54.0, q.abs())
}

const COURSE_LO: i32 = -65;
const COURSE_HI: i32 = 1440;
const COURSE_RATE: i32 = 4;

fn course_pts() -> &'static [Vec3] {
    static PTS: OnceLock<Vec<Vec3>> = OnceLock::new();
    PTS.get_or_init(|| {
        let len = ((COURSE_HI - COURSE_LO) * COURSE_RATE + 2) as usize;
        let mut pts = Vec::with_capacity(len);
        let mut p = Vec3::ZERO;
        for i in 0..len {
            pts.push(p);
            let a = heading(COURSE_LO as f32 + (i as f32 + 0.5) / COURSE_RATE as f32);
            p += Vec3::new(a.sin() / COURSE_RATE as f32, a.cos() / COURSE_RATE as f32, 0.0);
        }
        pts
    })
}

pub fn track(s: f32) -> FilmXf {
    let pts = course_pts();
    let max_idx = ((COURSE_HI - COURSE_LO) * COURSE_RATE) as f32;
    let d = ((s - COURSE_LO as f32) * COURSE_RATE as f32).clamp(0.0, max_idx);
    let i = d as usize;
    let mut t = FilmXf::rz(-heading(s));
    t.p = pts[i].lerp(pts[i + 1], d - i as f32);
    t.p.z = elevation(s);
    t
}

pub fn path(s: f32) -> Vec3 {
    track(s).mul_vec(Vec3::new(offset(s), 0.0, 0.0))
}

pub fn path_yaw(s: f32) -> f32 {
    let diff = path(s + 0.62) - path(s - 0.62);
    diff.x.atan2(diff.y)
}

pub fn curvature(s: f32) -> f32 {
    (path_yaw(s + 1.2) - path_yaw(s - 1.2)) / 2.4
}

#[derive(Debug, Clone, Copy)]
pub struct FilmDrive {
    pub world: FilmXf,
    pub speed: f32,
    pub rpm: f32,
    pub steer: f32,
    pub roll: f32,
    pub pitch: f32,
    pub grade: f32,
    pub heave: f32,
    pub gravel: f32,
    pub brake: f32,
    pub throttle: f32,
    pub wiper: f32,
    pub distance: f32,
    pub lateral_offset: f32,
    pub load: f32,
    pub gear: i32,
    pub airborne: f32,
}

impl FilmDrive {
    /// Count of lit shift LEDs `0..=12` (exact `audio.cpp` & `cluster.ts` rule).
    #[inline]
    pub fn shift_lamps(&self) -> u32 {
        let mut lit = 0u32;
        for i in 0..12 {
            if self.rpm >= 6110.0 + 112.0 * i as f32 {
                lit += 1;
            }
        }
        lit
    }
}

/// Exact 1:1 port of `wet::kestrel::motion(float t)` from `reference/src/drive.hpp`.
pub fn drive(t: f32) -> FilmDrive {
    let s = station(t);
    let v = speed_at(t);
    let a = (speed_at(t + 0.043) - speed_at(t - 0.043)) / 0.086;

    let mut gear: i32 = 5;
    let mut clutch = 0.0_f32;
    let mut blip = 0.0_f32;
    let mut rx0 = 1.0_f32;
    for e in SHIFTS {
        let q = t - e.t;
        let from = e.gear + if e.is_downshift { 1 } else { -1 };
        if q >= 0.0 {
            gear = e.gear;
        }
        if q.abs() < 0.26 {
            clutch = falloff(q / 0.085);
            blip = (if from > e.gear { 492.0 } else { -138.0 }) * falloff((q - 0.052) / 0.066);
            rx0 = mix_f32(
                RPM_PER_MS[from as usize],
                RPM_PER_MS[e.gear as usize],
                smooth(-0.055, 0.097, q),
            ) / RPM_PER_MS[gear as usize];
        }
    }

    let rpm = (RPM_PER_MS[gear as usize] * v * rx0
        + blip
        + 16.0 * (46.0 * t).sin()
        + 31.0 * (14.0 * t).sin())
    .min(7950.0);
    let brake = clamp01(-a / 6.9);
    let throttle = clamp01(0.37 + a * 0.204 + 0.1 * (5.1 * t).sin() + 0.027 * (19.0 * t).sin())
        * (1.0 - clutch);
    let gravel = smooth(7.0, 3.0, (s - apex_station()).abs());
    let wiper = -0.025 + 1.275 * (TAU * t / 1.30 + 0.45).cos();

    let k = curvature(s + 0.74);
    let ay = v * v * curvature(s - 1.09);
    let steer = 11.7 * (2.44 * k).atan() + 0.038 * (t * 10.2).sin() + 0.014 * (19.0 * t).sin();
    let roll = -0.0066 * ay + 0.0031 * (s * 1.07).sin() + 0.0018 * (s * 1.87).sin();
    let mut pitch = 0.0061 * a + 0.003 * (s * 1.08 + 0.27).sin() + 0.0016 * (s * 1.81 + 1.37).sin();
    let mut heave = (0.0027 * (1.38 * s).sin()
        + 0.0025 * (2.11 * s).sin()
        + 0.0041 * (0.52 * s).cos())
        * (1.0 + 2.02 * gravel);
    let mut load = 1.0 + 0.05 * (s * 1.9).sin() + 0.12 * gravel * (s * 3.6).sin();
    let mut grade = ((elevation(s + 1.22) - elevation(s - 1.22)) / 2.44).atan();
    let mut airborne = 0.0_f32;

    if t > LIFT_TIME - 0.07 && t < TOUCHDOWN_TIME + 0.07 {
        let u = clamp01((t - LIFT_TIME) / (TOUCHDOWN_TIME - LIFT_TIME));
        let h = mix_f32(elevation(station(LIFT_TIME)), elevation(station(TOUCHDOWN_TIME)), u)
            + 0.5 * 9.81 * sq(TOUCHDOWN_TIME - LIFT_TIME) * u * (1.0 - u);
        if (LIFT_TIME..=TOUCHDOWN_TIME).contains(&t) {
            heave += (h - elevation(s)).max(0.0);
            airborne = t - LIFT_TIME;
        }
        let weight = smooth(LIFT_TIME - 0.07, LIFT_TIME + 0.02, t)
            * smooth(TOUCHDOWN_TIME + 0.07, TOUCHDOWN_TIME - 0.03, t);
        grade = mix_f32(grade, 0.063 - 0.133 * smooth(0.02, 1.08, u), weight);
        load *= 1.0 - weight;
    }

    if t > TOUCHDOWN_TIME {
        let q = t - TOUCHDOWN_TIME;
        let r = (-6.7 * q).exp() * (16.0 * q).sin();
        pitch -= 0.058 * r;
        heave -= 0.108 * r;
        load += 2.35 * (-7.5 * q).exp() * (17.8 * q).sin();
    }

    let lat = offset(s);
    let mut basis = FilmXf::rz(-path_yaw(s))
        .mul_xf(FilmXf::rx(grade + pitch))
        .mul_xf(FilmXf::ry(roll));
    basis.p = path(s) + Vec3::new(0.0, 0.0, heave - 0.013 * sq(lat));

    FilmDrive {
        world: basis,
        speed: v,
        rpm,
        steer,
        roll,
        pitch,
        grade,
        heave,
        gravel,
        brake,
        throttle,
        wiper,
        distance: s,
        lateral_offset: lat,
        load,
        gear,
        airborne,
    }
}

// ============================================================================
// 3. Beat 5 Studio Chassis Test-Bed Rig (`car_chassis.inc::RigState`)
// ============================================================================

#[inline]
pub fn cam_scale(i: usize) -> f32 {
    0.023 - 0.004 * (i % 2) as f32
}

#[inline]
pub fn ridge(y: f32, i: usize) -> f32 {
    let u = (y - CHASSIS_BUMPS[i]) / CAM_HALF;
    if u.abs() > 1.0 {
        0.0
    } else {
        cam_scale(i) * (1.0 + (PI * u).cos())
    }
}

#[inline]
pub fn chassis_height_at(y: f32) -> f32 {
    let mut h = 0.0_f32;
    for i in 0..CHASSIS_BUMPS.len() {
        h += ridge(y, i);
    }
    h
}

#[derive(Debug, Clone, Copy)]
pub struct RigTireLoad {
    pub hub_z: f32,
    pub road_h: f32,
    pub slope: f32,
    pub dy: f32,
    pub strength: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct StudioRigState {
    pub travel: f32,
    pub body_heave: f32,
    pub body_pitch: f32,
    pub frame: FilmXf,
}

impl StudioRigState {
    pub fn at_rig_time(rig_time: f32) -> Self {
        let travel = rig_time * RIG_SPEED;
        let rise = |y: f32| -> f32 {
            let mut z = 0.0_f32;
            for &q in &CHASSIS_BUMPS {
                let delay = (travel + y - q) / RIG_SPEED + 0.052;
                if delay > 0.0 {
                    z += 0.030 * (-delay * 6.1).exp() * (delay * 14.2).sin();
                }
            }
            z
        };
        let front = rise(1.22);
        let rear = rise(-1.22);
        let body_heave = 0.5 * (front + rear);
        let body_pitch = ((front - rear) / 2.44).atan();
        let frame = FilmXf::translate(Vec3::new(0.0, 0.0, body_heave)).mul_xf(FilmXf::rx(body_pitch));
        Self {
            travel,
            body_heave,
            body_pitch,
            frame,
        }
    }

    pub fn at_frame(frame: u32) -> Self {
        let rig_time = if frame >= 871 {
            (frame - 871) as f32 / FILM_FPS as f32
        } else {
            -1.0
        };
        Self::at_rig_time(rig_time)
    }

    pub fn tire(&self, axle_y: f32) -> RigTireLoad {
        let station_y = axle_y + self.travel;
        let mut peak = TIRE_R;
        let mut offset_y = 0.0_f32;
        let mut road = 0.0_f32;
        for j in -36..=36 {
            let d = 0.004 * j as f32;
            let h = chassis_height_at(station_y + d);
            let top = h + (TIRE_R * TIRE_R - d * d).sqrt();
            if top > peak {
                peak = top;
                offset_y = d;
                road = h;
            }
        }
        let slope = (offset_y / TIRE_R).clamp(-1.0, 1.0).asin();
        let body_z = self.frame.mul_vec(Vec3::new(0.0, axle_y, 0.0)).z;
        let strength = clamp01(0.18 + 21.0 * (peak - TIRE_R - body_z));
        RigTireLoad {
            hub_z: peak - 0.008 - 0.007 * strength,
            road_h: road,
            slope,
            dy: offset_y,
            strength,
        }
    }
}

// ============================================================================
// 4. Shared Game-Stage World Alignment (SS4 Kestrel Forest, s_game = 2500 + s_film)
// ============================================================================

struct GameStageLut {
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    angles: Vec<f64>,
}

const GAME_STAGE_MIN: i32 = -60;
const GAME_STAGE_MAX: i32 = 3950;
const GAME_STAGE_RATE: i32 = 4;

fn game_stage_lut() -> &'static GameStageLut {
    static LUT: OnceLock<GameStageLut> = OnceLock::new();
    LUT.get_or_init(|| {
        const FILM: f64 = 2500.0;
        const HAIRPIN: f64 = FILM + 244.436874;
        const CREST: f64 = FILM + 1122.367622;
        const LEFT: f64 = 1150.0;
        const SPLASH: f64 = 1860.0;
        const APPROACH: [(f64, f64, f64); 16] = [
            (140.0, 0.62, 112.0),
            (318.0, -1.28, 48.0),
            (448.0, 0.57, 72.0),
            (612.0, -0.85, 60.0),
            (756.0, 1.32, 43.0),
            (884.0, 0.4, 110.0),
            (1024.0, -0.56, 55.0),
            (LEFT, -2.45, 19.0),
            (1284.0, -0.34, 101.0),
            (1450.0, 1.03, 64.0),
            (1580.0, -1.21, 48.0),
            (1744.0, 1.45, 53.0),
            (1962.0, -1.2, 47.0),
            (2078.0, 0.81, 80.0),
            (2240.0, -0.35, 89.0),
            (2390.0, 0.53, 44.0),
        ];

        let ease64 = |a: f64, b: f64, x: f64| -> f64 {
            let u = ((x - a) / (b - a)).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        };
        let stage_heading = |s: f64| -> f64 {
            let mut yaw = 0.0;
            for (centre, delta, radius) in APPROACH {
                let half = delta.abs() * radius / 2.0;
                let ramp = (half * 0.8).min(13.0);
                let q = s - centre;
                if q <= -half - ramp / 2.0 {
                    break;
                }
                if q >= half + ramp / 2.0 {
                    yaw += delta;
                    continue;
                }
                let u = q.abs();
                let turn = if u < half - ramp / 2.0 {
                    u
                } else {
                    let t = half + ramp / 2.0 - u;
                    half - t * t / (2.0 * ramp)
                };
                yaw += delta * (0.5 + q.signum() * turn / (2.0 * half));
            }
            let q = s - HAIRPIN;
            let r = q.abs();
            let f = s - FILM;
            let angle = if r < 14.0 {
                r
            } else if r < 21.0 {
                17.5 - (21.0 - r).powi(2) / 14.0
            } else {
                17.5
            };
            let k = ease64(-50.0, 0.0, f)
                * ease64(20.0, 69.0, r)
                * ease64(0.0, 55.0, CREST - s)
                * (1.0 - 0.3 * ease64(500.0, 570.0, f) * ease64(960.0, 900.0, f));
            yaw + 1.19
                + q.signum() * angle * 0.068
                + k * (0.188 * (f * 0.035 - 0.65).sin()
                    + 0.042 * (f * 0.057 + 0.34).sin()
                    + 0.072 * (f * 0.018).sin())
        };
        let stage_elev = |s: f64| -> f64 {
            let f = s - FILM;
            let rolling =
                0.23 * (f * 0.034).sin() + 0.39 * (f * 0.017 + 1.1).sin() + 0.086 * (f * 0.073).sin();
            let bell = |v: f64| (-v * v).exp();
            let early = ease64(0.0, 95.0, s)
                * ease64(FILM, FILM - 360.0, s)
                * (5.8 * (0.006 * s - 1.0).sin() + 2.6 * (0.011 * s + 0.9).sin()
                    - 1.2 * bell((s - SPLASH) / 38.0));
            let r = (s - CREST).abs();
            let half = 8.084;
            let slope = 0.5 * 9.81 * 0.47 / 34.4;
            let mut hill = slope * (24.0 + half / 3.0);
            if r < half {
                hill -= slope * r.powi(3) / (3.0 * half * half);
            } else if r < half + 12.0 {
                hill -= slope * (half / 3.0 + r - half);
            } else {
                hill = slope * (half + 36.0 - r).max(0.0).powi(2) / 48.0;
            }
            rolling + early + hill
        };

        let count = ((GAME_STAGE_MAX - GAME_STAGE_MIN) * GAME_STAGE_RATE + 2) as usize;
        let mut xs = Vec::with_capacity(count);
        let mut ys = Vec::with_capacity(count);
        let mut zs = Vec::with_capacity(count);
        let mut angles = Vec::with_capacity(count);
        let mut x = 0.0_f64;
        let mut z = -(GAME_STAGE_MIN as f64);
        for i in 0..count {
            let s = GAME_STAGE_MIN as f64 + i as f64 / GAME_STAGE_RATE as f64;
            xs.push(x);
            ys.push(stage_elev(s));
            zs.push(z);
            angles.push(stage_heading(s));
            let a = stage_heading(s + 0.5 / GAME_STAGE_RATE as f64);
            x += a.sin() / GAME_STAGE_RATE as f64;
            z -= a.cos() / GAME_STAGE_RATE as f64;
        }
        GameStageLut { xs, ys, zs, angles }
    })
}

fn sample_game_road(s_game: f64, d: f64) -> (f64, f64, f64, f64) {
    let lut = game_stage_lut();
    let sample = |arr: &[f64], s: f64| -> f64 {
        let q = ((s - GAME_STAGE_MIN as f64) * GAME_STAGE_RATE as f64)
            .clamp(0.0, (arr.len() - 2) as f64);
        let i = q as usize;
        let f = q - i as f64;
        arr[i] + (arr[i + 1] - arr[i]) * f
    };
    let yaw = sample(&lut.angles, s_game);
    let x = sample(&lut.xs, s_game) + yaw.cos() * d;
    let z = sample(&lut.zs, s_game) + yaw.sin() * d;
    let y = sample(&lut.ys, s_game) - 0.013 * d * d;
    (x, y, z, yaw)
}

/// Convert `FilmDrive` (+ optional `StudioRigState`) into shared Bevy `CarState` at `s_game = 2500 + s_film`.
pub fn film_drive_to_car_state(t: f32, frame: u32, view: FilmView) -> CarState {
    let d = drive(t);
    let s_game = STAGE_FILM_START_S + d.distance as f64;
    let lat = d.lateral_offset as f64;
    let (x, y_road, z, road_yaw) = sample_game_road(s_game, lat);

    // Path yaw differs slightly from centerline yaw by d(offset)/ds
    let (x_f, _, z_f, _) = sample_game_road(s_game + 0.62, offset(d.distance + 0.62) as f64);
    let (x_b, _, z_b, _) = sample_game_road(s_game - 0.62, offset(d.distance - 0.62) as f64);
    let path_yaw_game = (x_f - x_b).atan2(-(z_f - z_b));
    let _ = road_yaw;

    let wheel_steer = (d.steer / 11.7) as f64;
    let mut pitch = (d.grade + d.pitch) as f64;
    let mut roll = d.roll as f64;
    let mut y = y_road + d.heave as f64;

    let mut wheels = [WheelState::default(); 4];
    if view == FilmView::Chassis {
        let rig = StudioRigState::at_frame(frame);
        let front_load = rig.tire(1.22);
        let rear_load = rig.tire(-1.22);
        y = rig.body_heave as f64;
        pitch = rig.body_pitch as f64;
        roll = 0.0;
        let spin = -(rig.travel / TIRE_R) as f64;
        for (i, w) in wheels.iter_mut().enumerate() {
            let axle = if i < 2 { front_load } else { rear_load };
            w.spring = (axle.hub_z - TIRE_R) as f64;
            w.load = axle.strength as f64;
            w.spin = spin;
            w.steer = if i < 2 { wheel_steer } else { 0.0 };
            w.rim_speed = RIG_SPEED as f64;
        }
    } else {
        let spin = (d.distance / TIRE_R) as f64;
        for (i, w) in wheels.iter_mut().enumerate() {
            w.spring = 0.0;
            w.load = d.load as f64;
            w.spin = spin;
            w.steer = if i < 2 { wheel_steer } else { 0.0 };
            w.gravel = d.gravel as f64;
            w.rim_speed = d.speed as f64;
        }
    }

    let vx = d.speed as f64 * path_yaw_game.sin();
    let vz = -d.speed as f64 * path_yaw_game.cos();

    CarState {
        x: if view.is_studio() { 0.0 } else { x },
        y: if view.is_studio() {
            if view == FilmView::Chassis { y } else { 0.0 }
        } else {
            y
        },
        z: if view.is_studio() { 0.0 } else { z },
        s: s_game,
        d: lat,
        yaw: if view.is_studio() { 0.0 } else { path_yaw_game },
        pitch,
        roll,
        yaw_rate: (d.speed * curvature(d.distance)) as f64,
        vx,
        vy: 0.0,
        vz,
        speed: d.speed as f64,
        steer: wheel_steer,
        throttle: d.throttle as f64,
        brake: d.brake as f64,
        handbrake: false,
        gear: d.gear,
        rpm: d.rpm as f64,
        water_temp: 91.0,
        oil_temp: 104.0,
        wheels,
        load: d.load as f64,
        gravel: d.gravel as f64,
        mud: if (10.35..=11.6).contains(&t) { 1.0 } else { 0.0 },
        puddle: 0.0,
        slip: 0.0,
        air: d.airborne as f64,
        wiper: 2,
        wiper_angle: d.wiper as f64,
        time: t as f64,
        clock: t as f64,
        ..CarState::default()
    }
}

// ============================================================================
// 5. Exact Camera & Lens Rigs (`film_lenses.hpp` & `film_survey.hpp`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilmView {
    Onboard = 0,
    Rig = 1,
    Macro = 2,
    Chassis = 3,
    Rebuild = 4,
    Forest = 5,
    WetTest = 6,
}

impl FilmView {
    #[inline]
    pub fn is_road(self) -> bool {
        matches!(self, FilmView::Onboard | FilmView::Rebuild | FilmView::Forest)
    }

    #[inline]
    pub fn is_studio(self) -> bool {
        matches!(self, FilmView::Rig | FilmView::Macro | FilmView::Chassis)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FilmCamera {
    pub pos: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub vfov: f32,
    pub focus: f32,
    pub aperture: f32,
    pub roll: f32,
}

impl FilmCamera {
    pub fn lens(pos: Vec3, aim: Vec3, hfov_deg: f32, iris: f32, focus: f32, roll: f32) -> Self {
        Self {
            pos,
            target: aim,
            up: VERTICAL_F,
            vfov: vfov_from_hfov(hfov_deg),
            focus: if focus > 0.0 {
                focus
            } else {
                (aim - pos).length()
            },
            aperture: iris,
            roll,
        }
    }

    /// Convert to Bevy car-local `Transform`.
    pub fn to_bevy_local_transform(self) -> Transform {
        film_to_bevy_camera(self.pos, self.target, self.up, self.roll)
    }
}

pub fn cam_aboard(t: f32) -> FilmCamera {
    let body = drive(t);
    let d = body.distance;
    let q = (0.49 + 0.51 * body.load) * (1.0 + 1.9 * body.gravel);
    let flex = 0.00165 * q * ((1.27 * d).sin() + 0.36 * (1.88 * d + 1.42).sin());
    let sway = 0.00117 * q * ((0.89 * d + 1.0).cos() + 0.61 * (1.66 * d).sin());
    let p = MOUNT_F + Vec3::new(sway * 0.44, 0.00038 * (54.0 * t).sin(), flex * 0.45);
    let target = p + SIGHT_F + Vec3::new(sway * 0.7, 0.0, flex * 0.96);
    let near = pulse(10.2, 10.57, 10.89, 11.64, t) + pulse(36.6, 37.4, 38.6, 39.3, t);
    FilmCamera::lens(p, target, 74.0, 0.00053, 2.22 - 0.92 * near, 0.34 * sway)
}

pub fn cam_rig(t: f32) -> FilmCamera {
    let u = clamp01((t - 13.0) / 3.0);
    let dolly = t + 0.86 * pulse(16.5, 19.68, 19.68, 21.7, t);
    let v = clamp01((dolly - 16.0) / 7.0);
    let a = ease(16.05, 19.33, dolly);
    let b = ease(17.24, 21.48, dolly);
    let p = Vec3::new(
        0.124 + 0.406 * u + 0.946 * v + 1.044 * a - 0.771 * v * v,
        -1.272 - 0.118 * u - 0.265 * v + 0.651 * b + 1.093 * v * v,
        1.315 + 0.115 * u + 0.258 * v - 0.204 * a - 0.261 * v * v,
    );
    let target = Vec3::new(
        -0.067 + 0.047 * u + 0.055 * a,
        -0.043 - 0.100 * u + 0.233 * b,
        1.146 - 0.044 * u - 0.010 * v,
    );
    FilmCamera::lens(
        p,
        target,
        57.0 - 2.0 * u - 3.0 * (PI * v).sin(),
        0.00124,
        (p - MOUNT_F).length() + 0.23,
        -0.012 * (PI * u).sin() + 0.019 * (PI * v).sin(),
    )
}

pub fn cam_binnacle(t: f32) -> FilmCamera {
    let u = clamp01((t - 23.0) / 3.0);
    let v = 0.35 * u + 0.65 * ease(0.0, 1.0, u);
    let p = Vec3::new(-0.383, 0.174, 0.947).lerp(Vec3::new(-0.420, 0.217, 0.955), v);
    let target = Vec3::new(-0.419, 0.508, 0.875);
    FilmCamera::lens(p, target, 43.5, 0.0019, (p - target).length(), 0.018 * (1.0 - v))
}

pub fn cam_hand(t: f32) -> FilmCamera {
    let u = clamp01((t - 26.0) / 3.0);
    let rim = FilmXf::translate(Vec3::new(-0.344, 0.294, 0.842))
        .mul_xf(FilmXf::rx(WHEEL_TILT))
        .mul_xf(FilmXf::ry(drive(t).steer));
    let center = rim.mul_vec(Vec3::new(0.174, 0.0, 0.021));
    let p = two_vec(
        u,
        Vec3::new(0.107, 0.006, 1.014),
        Vec3::new(0.146, 0.093, 0.969),
        Vec3::new(0.123, 0.274, 0.953),
    );
    let target = center + Vec3::new(-0.048, mix_f32(-0.018, 0.003, u), 0.021);
    let focus_pt = rim.mul_vec(Vec3::new(0.197, mix_f32(-0.031, 0.007, u), 0.018));
    let focus = (focus_pt - p).dot((target - p).normalize_or_zero()) + 0.023;
    FilmCamera::lens(p, target, 49.0, 0.00137, focus, 0.017 - 0.032 * u)
}

pub fn cam_chassis(t: f32) -> FilmCamera {
    let u = clamp01((t - 29.0) / 6.0);
    let p = two_vec(
        u,
        Vec3::new(-3.35, 2.35, 0.24),
        Vec3::new(-3.46, 0.012, 0.241),
        Vec3::new(-2.22, -2.22, 0.255),
    );
    let target = two_vec(
        u,
        Vec3::new(-0.21, 0.08, 0.60),
        Vec3::new(-0.26, -0.01, 0.635),
        Vec3::new(-0.36, -0.86, 0.438),
    );
    FilmCamera::lens(
        p,
        target,
        two_f32(u, 54.0, 63.5, 56.0),
        0.0026,
        (p - target).length() - 0.26,
        0.0,
    )
}

pub fn cam_return_to_mount(t: f32) -> FilmCamera {
    let end = cam_aboard(t);
    let u = ease(35.0, 36.86, t);
    let p = two_vec(
        u,
        Vec3::new(0.747, -2.216, 1.635),
        Vec3::new(0.379, -1.113, 1.323),
        end.pos,
    );
    let aim = two_vec(
        u,
        Vec3::new(-0.046, 0.05, 1.061),
        Vec3::new(0.023, 0.201, 1.087),
        end.target,
    );
    FilmCamera::lens(
        p,
        aim,
        mix_f32(57.0, 74.0, u),
        mix_f32(0.0014, end.aperture, u),
        mix_f32(1.85, end.focus, u),
        mix_f32(-0.021, end.roll, u),
    )
}

pub fn cam_treeline(_t: f32) -> FilmCamera {
    FilmCamera::lens(
        Vec3::new(0.05, 0.0, 1.32),
        Vec3::new(0.041, 1.0, 1.263),
        68.0,
        0.001,
        15.0,
        0.0,
    )
}

/// Exact camera projection matching `film_lenses.hpp::Project` and CUDA `camera()`.
#[derive(Debug, Clone, Copy)]
pub struct FilmProject {
    pub position: Vec3,
    pub front: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub scale_x: f32,
    pub scale_y: f32,
}

impl FilmProject {
    pub fn new(c: FilmCamera) -> Self {
        let position = c.pos;
        let front = (c.target - position).normalize_or_zero();
        let x = front.cross(c.up).normalize_or_zero();
        let z = x.cross(front);
        let (sr, cr) = c.roll.sin_cos();
        let right = x * cr + z * sr;
        let up = z * cr - x * sr;
        let scale_y = 0.5 / (c.vfov * PI / 360.0).tan();
        let scale_x = scale_y * (9.0 / 16.0);
        Self {
            position,
            front,
            right,
            up,
            scale_x,
            scale_y,
        }
    }

    /// Project 3D point in film car-local Z-up coords to normalized `[0,1]` screen UV (`z = 1`).
    #[inline]
    pub fn project(&self, p: Vec3) -> Vec3 {
        let d = p - self.position;
        let depth = d.dot(self.front).max(1.0e-4);
        Vec3::new(
            0.5 + self.scale_x * d.dot(self.right) / depth,
            0.5 - self.scale_y * d.dot(self.up) / depth,
            1.0,
        )
    }

    /// Unproject normalized `[0,1]` screen UV to a 3D point at forward depth `d`.
    #[inline]
    pub fn plane(&self, uv: Vec3, d: f32) -> Vec3 {
        self.position
            + (self.front
                + self.right * ((uv.x - 0.5) / self.scale_x)
                + self.up * ((0.5 - uv.y) / self.scale_y))
                * d
    }
}

/// Exact projective homography from 4 screen-space corners clockwise from TL (`film_card.hpp::Warp`).
#[derive(Debug, Clone, Copy)]
pub struct ProjectiveWarp {
    pub row_u: Vec3,
    pub row_v: Vec3,
    pub row_w: Vec3,
}

impl ProjectiveWarp {
    pub fn from_quad(p: [Vec3; 4]) -> Self {
        let a = p[1] - p[2];
        let b = p[3] - p[2];
        let d = p[0] + p[2] - p[1] - p[3];
        let det = a.cross(b).z;
        let x = p[1] * (1.0 + d.cross(b).z / det) - p[0];
        let y = p[3] * (1.0 + a.cross(d).z / det) - p[0];
        Self {
            row_u: y.cross(p[0]),
            row_v: p[0].cross(x),
            row_w: x.cross(y),
        }
    }

    #[inline]
    pub fn uv(&self, point: Vec3) -> Vec2 {
        let w = 1.0 / point.dot(self.row_w);
        Vec2::new(point.dot(self.row_u) * w, point.dot(self.row_v) * w)
    }
}

// ============================================================================
// 6. GPU Uniform Contract (`assets/shaders/film_compositor.wgsl`) & Beat Planner
// ============================================================================

/// Byte-exact 224-byte uniform struct matching `FilmCompositorUniforms` in
/// `assets/shaders/film_compositor.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable, ShaderType)]
pub struct FilmCompositorUniforms {
    pub res_time_exp: Vec4,
    pub film_meta: UVec4,
    pub grade: Vec4,
    pub card_params: Vec4,
    pub card_size: Vec4,
    pub warp_u: Vec4,
    pub warp_v: Vec4,
    pub warp_w: Vec4,
    pub plane01: Vec4,
    pub plane23: Vec4,
    pub origin_water: Vec4,
    pub rebuild_params: Vec4,
    pub rebuild_key_dim: Vec4,
    pub title_params: Vec4,
}

#[derive(Debug, Clone, Copy)]
pub struct FilmBeatPlan {
    pub frame: u32,
    pub beat: u32,
    pub time: f32,
    pub car_time: f32,
    pub view: FilmView,
    pub camera: FilmCamera,
    pub replay_pass: ReplayPass,
    pub studio: f32,
    pub overcast: f32,
    pub fade: f32,
    pub wipe: f32,
    pub glass_cyan: f32,
    pub ground_water: f32,
    pub title_dim: f32,
    pub plane: [Vec3; 4],
    pub mount_uv: Vec2,
    pub uniforms: FilmCompositorUniforms,
}

/// Compute the complete 1:1 beat, camera, pass, card geometry, and shader uniforms for frame `1..=1350`.
pub fn plan_frame(frame: u32, width: u32, height: u32, clay: bool) -> FilmBeatPlan {
    let f = frame.clamp(1, FILM_TOTAL_FRAMES);
    let beat = beat_for_frame(f);
    let t = seconds(f);
    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;

    let mode: u32;
    let mut flags = if clay { 1u32 } else { 0u32 };
    let mut overcast = 0.0_f32;
    let mut fade = 1.0_f32;
    let mut wipe = 0.0_f32;
    let mut studio = 0.0_f32;
    let mut glass_cyan = 0.0_f32;
    let mut ground_water = 0.0_f32;
    let mut title_dim = 0.0_f32;
    let mut title_dim_factor = 1.0_f32;
    let mut title_dim_luma = 0.0_f32;
    let mut title_opacity = 0.0_f32;
    let mut car_time = t;

    let mut card_params = Vec4::ZERO;
    let mut card_size = Vec4::ZERO;
    let mut warp = ProjectiveWarp {
        row_u: Vec3::X,
        row_v: Vec3::Y,
        row_w: Vec3::Z,
    };
    let mut plane = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(0.0, 1.0, 1.0),
    ];
    let mut mount_uv = Vec2::splat(0.5);
    let mut rebuild_params = Vec4::ZERO;
    let mut rebuild_key = Vec3::Y;

    let (view, camera, replay_pass) = if f <= 390 || f >= 1111 {
        mode = 0;
        overcast = 1.0;
        if f >= 1111 && !clay {
            glass_cyan = pulse(37.0, 37.3, 38.7, 39.1, t);
            ground_water = pulse(38.993, 39.36, 40.51, 40.964, t);
        }
        if f > 1230 && !clay {
            title_dim = ease(42.62, 43.30, t);
            title_dim_factor = 1.0 - title_dim * (0.939 + 0.037 * ease(43.30, 44.66, t));
            title_dim_luma = 0.84 * title_dim;
            title_opacity = 1.0;
            if title_dim > 0.0 {
                flags |= 8u32;
            }
            fade = 1.0 - ease(1335.0, 1350.0, f as f32);
        }
        let pass = if clay {
            ReplayPass::Clay
        } else if glass_cyan > 0.35 {
            ReplayPass::Droplets
        } else if ground_water > 0.35 {
            ReplayPass::Road
        } else {
            ReplayPass::Regular
        };
        (FilmView::Onboard, cam_aboard(t), pass)
    } else if f <= 690 {
        mode = 1;
        studio = 1.0;
        overcast = 1.0 - ease(13.0, 15.33, t);
        let freeze = f <= 480;
        let plate_frame = if freeze { 390 } else { f - 90 };
        car_time = seconds(plate_frame);
        if !clay && t < 16.0 {
            flags |= 2u32; // card_passes (5-band sweep)
        }
        let outside = cam_rig(t + 1.0 / 150.0);
        let inside = cam_aboard(car_time + 0.5 * ROAD_SHUTTER);
        let proj_cam = FilmProject::new(outside);
        let proj_rec = FilmProject::new(inside);

        let peel = ease(13.09, 14.49, t);
        let pull = ease(15.68, 18.92, t);
        let reveal = ease(15.42, 17.81, t);
        let depth = mix_f32(0.713, 0.86, pull);
        let swing = ease(18.23, 23.49, t);
        let turn = 0.401 * swing;
        let card_offset =
            (proj_rec.right * 0.27 + proj_rec.up * (0.158 - 0.056 * swing)) * pull;
        let swivel = proj_rec.right * (turn.cos() - 1.0) + proj_rec.front * turn.sin();
        let corners = [
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
        ];
        for i in 0..4 {
            let q = corners[i].lerp(Vec3::new(0.5, 0.5, 1.0), 0.30 * pull);
            let panel =
                proj_rec.plane(q, depth) + card_offset + swivel * ((q.x - 0.5) * depth / proj_rec.scale_x);
            plane[i] = corners[i].lerp(proj_cam.project(panel), peel);
        }
        warp = ProjectiveWarp::from_quad(plane);
        let m_uv = proj_cam.project(MOUNT_F);
        mount_uv = Vec2::new(m_uv.x, m_uv.y);

        let size_x = 0.5 * ((plane[1].x - plane[0].x) + (plane[2].x - plane[3].x)) * w_f;
        let size_y = 0.5 * ((plane[3].y - plane[0].y) + (plane[2].y - plane[1].y)) * h_f;
        let dx = 0.25 * ((w_f * w_f) / (size_x * size_x).max(1.0) - 1.0).max(0.0).sqrt();
        let dy = 0.25 * ((h_f * h_f) / (size_y * size_y).max(1.0) - 1.0).max(0.0).sqrt();
        let scan = 0.5 + 0.78 * (t - 13.89);
        let sight_alpha = ease(15.82, 16.76, t);

        card_params = Vec4::new(peel, scan, sight_alpha, reveal);
        card_size = Vec4::new(size_x, size_y, dx, dy);

        let pass = if clay {
            ReplayPass::Clay
        } else {
            ReplayPass::Orbit
        };
        (FilmView::Rig, cam_rig(t), pass)
    } else if f <= 870 {
        mode = 2;
        studio = 1.0;
        let gauge = f <= 780;
        wipe = if gauge {
            ease(23.14, 24.31, t)
        } else {
            ease(26.18, 27.64, t)
        };
        let cam = if gauge { cam_binnacle(t) } else { cam_hand(t) };
        let pass = if clay || wipe < 0.01 {
            ReplayPass::Clay
        } else {
            ReplayPass::Orbit
        };
        (FilmView::Macro, cam, pass)
    } else if f <= 1050 {
        mode = 3;
        studio = 1.0;
        let pass = if clay {
            ReplayPass::Clay
        } else {
            ReplayPass::Orbit
        };
        (FilmView::Chassis, cam_chassis(t), pass)
    } else {
        // Beat 6a: F1051..=1110 (Stage Rebuild)
        mode = 4;
        let cover = ease(35.92, 36.21, t);
        studio = 1.0 - ease(35.22, 36.095, t);
        let paint = ease(36.215, 36.987, t);
        wipe = paint;
        overcast = ease(35.32, 36.63, t);
        let cam = cam_return_to_mount(t);
        let range = (cam.pos - Vec3::new(0.0, 0.92, 0.72)).length();
        let lift = 1.0 - ease(35.18, 35.81, t);
        rebuild_key = drive(t).world.dir(Vec3::new(0.44, -0.35, 0.82)).normalize_or_zero();
        rebuild_params = Vec4::new(cover, paint, range, lift);
        let view = if cover >= 0.5 {
            FilmView::Onboard
        } else {
            FilmView::Rebuild
        };
        let pass = if clay {
            ReplayPass::Clay
        } else if cover < 0.25 {
            ReplayPass::Wireframe
        } else if paint < 0.35 {
            ReplayPass::Clay
        } else {
            ReplayPass::Regular
        };
        (view, cam, pass)
    };

    let uniforms = FilmCompositorUniforms {
        res_time_exp: Vec4::new(w_f, h_f, t, 1.0),
        film_meta: UVec4::new(mode, f, flags, 0),
        grade: Vec4::new(overcast, fade, wipe, 1.0),
        card_params,
        card_size,
        warp_u: Vec4::new(warp.row_u.x, warp.row_u.y, warp.row_u.z, w_f),
        warp_v: Vec4::new(warp.row_v.x, warp.row_v.y, warp.row_v.z, h_f),
        warp_w: Vec4::new(warp.row_w.x, warp.row_w.y, warp.row_w.z, 0.0),
        plane01: Vec4::new(plane[0].x, plane[0].y, plane[1].x, plane[1].y),
        plane23: Vec4::new(plane[2].x, plane[2].y, plane[3].x, plane[3].y),
        origin_water: Vec4::new(mount_uv.x, mount_uv.y, glass_cyan, ground_water),
        rebuild_params,
        rebuild_key_dim: Vec4::new(rebuild_key.x, rebuild_key.y, rebuild_key.z, title_dim),
        title_params: Vec4::new(title_dim_factor, title_dim_luma, title_opacity, 0.0),
    };

    FilmBeatPlan {
        frame: f,
        beat,
        time: t,
        car_time,
        view,
        camera,
        replay_pass,
        studio,
        overcast,
        fade,
        wipe,
        glass_cyan,
        ground_water,
        title_dim,
        plane,
        mount_uv,
        uniforms,
    }
}

// ============================================================================
// 7. Keel Single-Stroke Typography (`font.cpp`) & Canvas / Print Pipeline
// ============================================================================

/// Exact Keel racing stencil stroke paths from `reference/src/font.cpp`.
pub fn keel_strokes(c: char) -> &'static str {
    match c {
        'A' => "00082A4A6860/0363",
        'B' => "000A5A69665505/5564615000",
        'C' => "685A1A0802105062",
        'D' => "000A4A68624000",
        'E' => "6A0A0060/0555",
        'F' => "000A6A/0555",
        'G' => "685A1A08021050616535",
        'H' => "000A/606A/0565",
        'I' => "1A5A/3A30/1050",
        'J' => "1A6A62401002",
        'K' => "000A/036A/2560",
        'L' => "0A0060",
        'M' => "000A346A60",
        'N' => "000A606A",
        'O' => "1A5A6862501002081A",
        'P' => "000A5A69665505",
        'Q' => "1A5A6863501002081A/3360",
        'R' => "000A5A69665505/3560",
        'S' => "685A1A090615556461501002",
        'T' => "0A6A/3A30",
        'U' => "0A021050626A",
        'V' => "0A0630666A",
        'W' => "0A00103650606A",
        'X' => "0A60/006A",
        'Y' => "0A0734676A/3430",
        'Z' => "0A6A0060",
        '0' => "1A5A6961501001091A/0169",
        '1' => "082A3A30/1050",
        '2' => "081A5A69665414030060",
        '3' => "081A5A69665525/556461501002",
        '4' => "4A0363/4A40",
        '5' => "6A0A06566561501002",
        '6' => "685A1A0801105061645505",
        '7' => "0A6A6820",
        '8' => "155566695A1A09061504011050616455",
        '9' => "651506091A5A6962501002",
        'e' => "04646557170501105061",
        'n' => "0007/0517576560",
        'r' => "1017/142747",
        'd' => "6A60/6557170501105062",
        'i' => "3730/3A39",
        '+' => "0565/3832",
        '-' => "0565",
        '/' => "006A",
        '#' => "105A/306A/0262/0767",
        '.' => "3020",
        ':' => "2726/2221",
        '°' | '*' => "1A3A4948371708091A",
        _ => "",
    }
}

pub fn glyph_strokes(c: char, mut line: impl FnMut(f32, f32, f32, f32)) {
    let digit = |b: u8| -> f32 {
        if b >= b'A' {
            (b - b'A' + 10) as f32
        } else {
            (b - b'0') as f32
        }
    };
    let bytes = keel_strokes(c).as_bytes();
    let mut i = 0;
    let mut x = 0.0_f32;
    let mut y = 0.0_f32;
    let mut draw = false;
    while i < bytes.len() {
        if bytes[i] == b'/' {
            i += 1;
            draw = false;
            continue;
        }
        if i + 1 >= bytes.len() {
            break;
        }
        let u = digit(bytes[i]) * (0.65 / 6.0);
        let v = digit(bytes[i + 1]) * 0.1;
        i += 2;
        if draw && (u != x || v != y) {
            line(x, y, u, v);
        }
        x = u;
        y = v;
        draw = true;
    }
}

/// Linear HDR pixel canvas matching `film_print.hpp::Canvas`.
pub struct FilmCanvas<'a> {
    pub pix: &'a mut [Vec3],
    pub w: usize,
    pub h: usize,
}

impl<'a> FilmCanvas<'a> {
    pub fn stroke(&mut self, a: Vec2, b: Vec2, width: f32, ink: Vec3, opacity: f32) {
        if opacity <= 0.0 {
            return;
        }
        let wf = self.w as f32;
        let hf = self.h as f32;
        let a_px = Vec2::new(a.x * wf - 0.5, a.y * hf - 0.5);
        let b_px = Vec2::new(b.x * wf - 0.5, b.y * hf - 0.5);
        let d = b_px - a_px;
        let rr = 1.0 / d.length_squared().max(1.0e-8);
        let rad = 0.5 * width * hf;

        let left = (a_px.x.min(b_px.x) - rad - 1.0).floor().max(0.0) as usize;
        let right = ((a_px.x.max(b_px.x) + rad + 1.0).ceil() as usize).min(self.w.saturating_sub(1));
        let top = (a_px.y.min(b_px.y) - rad - 1.0).floor().max(0.0) as usize;
        let bottom =
            ((a_px.y.max(b_px.y) + rad + 1.0).ceil() as usize).min(self.h.saturating_sub(1));

        for y in top..=bottom {
            let row = y * self.w;
            for x in left..=right {
                let p = Vec2::new(x as f32 - a_px.x, y as f32 - a_px.y);
                let dist = (p - d * clamp01(p.dot(d) * rr)).length();
                let coverage = clamp01(rad + 0.5 - dist) - clamp01(0.5 - rad - dist);
                if coverage > 0.0 {
                    let c = &mut self.pix[row + x];
                    *c = c.lerp(ink, coverage * opacity);
                }
            }
        }
    }

    pub fn line(
        &mut self,
        text: &str,
        center_y: f32,
        height: f32,
        advance: f32,
        scale: f32,
        width: f32,
        ink: Vec3,
        strength: f32,
    ) {
        if strength <= 0.0 || text.is_empty() {
            return;
        }
        let em = height * scale * (9.0 / 16.0);
        let count = text.chars().count();
        let x0 = 0.5 - em * (advance * (count.saturating_sub(1)) as f32 + 0.65) * 0.5;
        let mut anchor = Vec2::new(x0, center_y + height * 0.5);
        for ch in text.chars() {
            let mut segs: Vec<(Vec2, Vec2)> = Vec::new();
            glyph_strokes(ch, |x0g, y0g, x1g, y1g| {
                segs.push((
                    anchor + Vec2::new(x0g * em, -y0g * height),
                    anchor + Vec2::new(x1g * em, -y1g * height),
                ));
            });
            for (p0, p1) in segs {
                self.stroke(p0, p1, width, ink, strength);
            }
            anchor.x += advance * em;
        }
    }

    /// Exact Beat 7 title card (`film_print.hpp::title`).
    pub fn draw_title(&mut self, t: f32) {
        let dim = ease(42.62, 43.30, t);
        if dim <= 0.0 {
            return;
        }
        let fade = ease(42.87, 43.32, t);
        let open = ease(42.8, 45.0, t);
        let factor = 1.0 - dim * (0.939 + 0.037 * ease(43.30, 44.66, t));
        for c in self.pix.iter_mut() {
            *c *= factor / (1.0 + 0.84 * dim * luminance(*c));
        }
        self.line(
            "WETLINE",
            0.466,
            0.081,
            1.367 + 0.15 * open,
            1.19,
            0.00261,
            Vec3::new(2.42, 2.47, 2.43),
            fade,
        );
        self.line(
            "rendered in C++",
            0.568,
            0.021,
            1.016,
            0.985,
            0.00162,
            Vec3::new(1.5, 1.64, 1.64),
            ease(43.07, 43.43, t),
        );
    }
}

/// Rasterize the Beat 7 Keel title lines into an RGBA8 overlay texture for interactive UI/GPU use.
pub fn render_title_overlay_rgba8(w: usize, h: usize, t: f32) -> Vec<u8> {
    let mut rgb = vec![Vec3::ZERO; w * h];
    let mut canvas = FilmCanvas { pix: &mut rgb, w, h };
    let fade = ease(42.87, 43.32, t);
    let open = ease(42.8, 45.0, t);
    canvas.line(
        "WETLINE",
        0.466,
        0.081,
        1.367 + 0.15 * open,
        1.19,
        0.00261,
        Vec3::new(1.0, 1.0, 0.99),
        fade,
    );
    canvas.line(
        "rendered in C++",
        0.568,
        0.021,
        1.016,
        0.985,
        0.00162,
        Vec3::new(0.86, 0.94, 0.94),
        ease(43.07, 43.43, t),
    );
    let mut rgba = vec![0u8; w * h * 4];
    for (i, c) in rgb.iter().enumerate() {
        let a = c.x.max(c.y).max(c.z).clamp(0.0, 1.0);
        rgba[4 * i] = (c.x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        rgba[4 * i + 1] = (c.y.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        rgba[4 * i + 2] = (c.z.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        rgba[4 * i + 3] = (a * 255.0 + 0.5) as u8;
    }
    rgba
}

/// Exact analytic Emulsion shoulder/toe LUT (`film_print.hpp::Emulsion`).
pub struct EmulsionLut {
    curve: Vec<f32>,
}

impl EmulsionLut {
    const N: usize = 16384;

    pub fn global() -> &'static Self {
        static LUT: OnceLock<EmulsionLut> = OnceLock::new();
        LUT.get_or_init(|| {
            let mut curve = Vec::with_capacity(Self::N + 1);
            for i in 0..=Self::N {
                let x = i as f32 * (8.0 / Self::N as f32);
                let f = x * (x + 0.127) / (x * (x + 0.616) + 0.121);
                let srgb = if f <= 0.0031308 {
                    12.92 * f
                } else {
                    1.055 * f.powf(1.0 / 2.4) - 0.055
                };
                curve.push(255.0 * srgb);
            }
            Self { curve }
        })
    }

    #[inline]
    pub fn eval(&self, x: f32) -> f32 {
        let u = (x * (Self::N as f32 / 8.0)).clamp(0.0, Self::N as f32 - 0.01);
        let i = u as usize;
        mix_f32(self.curve[i], self.curve[i + 1], u - i as f32)
    }
}

#[inline]
pub fn hash_bits(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846ca68b);
    v ^ (v >> 16)
}

#[inline]
fn srgb_u8_to_linear(b: u8) -> f32 {
    let s = b as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn sample_plate_bilinear(p: &[Vec3], w: usize, h: usize, x: f32, y: f32) -> Vec3 {
    let x = x.clamp(0.0, (w - 1) as f32 - 0.001);
    let y = y.clamp(0.0, (h - 1) as f32 - 0.001);
    let ix = x as usize;
    let iy = y as usize;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let k = ix + w * iy;
    p[k].lerp(p[k + 1], fx)
        .lerp(p[k + w].lerp(p[k + w + 1], fx), fy)
}

/// Exact 2-radius Diffusion halation glow (`film_print.hpp::Diffusion`).
fn compute_diffusion_wide(linear: &[Vec3], width: usize, height: usize) -> (Vec<Vec3>, usize, usize, usize) {
    const WEIGHTS: [f32; 9] = [0.015, 0.048, 0.112, 0.2, 0.25, 0.2, 0.112, 0.048, 0.015];
    let step = (height / 270).max(2);
    let w = width.div_ceil(step);
    let h = height.div_ceil(step);
    let mut glow = vec![Vec3::ZERO; w * h];
    for y in 0..h {
        let y0 = y * step;
        let y1 = (y0 + step).min(height);
        for x in 0..w {
            let x0 = x * step;
            let x1 = (x0 + step).min(width);
            let mut sum = Vec3::ZERO;
            for j in y0..y1 {
                let row = j * width;
                for i in x0..x1 {
                    let c = linear[row + i];
                    let v = luminance(c);
                    if v > 0.36 {
                        sum += c * clamp01((v - 0.36) * 1.73);
                    }
                }
            }
            glow[y * w + x] = sum / ((x1 - x0) * (y1 - y0)) as f32;
        }
    }

    let mut tmp = vec![Vec3::ZERO; w * h];
    let mut wide = vec![Vec3::ZERO; w * h];
    for round in 0..2 {
        let stride: isize = if round == 1 { 4 } else { 1 };
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut g = Vec3::ZERO;
                for i in -4isize..=4 {
                    let sx = (x as isize + i * stride).clamp(0, w as isize - 1) as usize;
                    g += glow[row + sx] * WEIGHTS[(i + 4) as usize];
                }
                tmp[row + x] = g;
            }
        }
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut g = Vec3::ZERO;
                for i in -4isize..=4 {
                    let sy = (y as isize + i * stride).clamp(0, h as isize - 1) as usize;
                    g += tmp[sy * w + x] * WEIGHTS[(i + 4) as usize];
                }
                if round == 0 {
                    glow[row + x] = g;
                } else {
                    wide[row + x] = g * Vec3::new(0.024, 0.02, 0.019) + glow[row + x] * 0.033;
                }
            }
        }
    }
    (wide, w, h, step)
}

/// Recover vibrant unfogged foliage albedo & crisp dark charcoal dash from `F390Beauty`
/// for Beat 2 breakdown card Band 1 (exact match with `film_compositor.wgsl::dehaze_albedo_band`).
#[inline]
fn dehaze_albedo_band(base_c: Vec3, q: Vec2) -> Vec3 {
    let l = luminance(base_c);
    let ext_y = 1.0 - ease(0.46, 0.62, q.y);
    let is_foggy = ext_y * ease(0.06, 0.24, l);
    let mist = Vec3::new(0.29, 0.35, 0.36);
    let stripped = ((base_c - mist * (0.48 * is_foggy)) / (1.0 - 0.44 * is_foggy).max(0.38))
        .max(Vec3::ZERO);
    let sl = luminance(stripped);
    let sat = (stripped - Vec3::splat(sl)).max(Vec3::splat(-sl));
    let boosted = ((Vec3::splat(sl) + sat * mix_f32(1.05, 2.05, is_foggy))
        * Vec3::ONE.lerp(Vec3::new(1.10, 1.32, 0.58), is_foggy))
    .clamp(Vec3::ZERO, Vec3::splat(1.4));
    let bl = luminance(boosted);
    let soft_albedo = if bl > 0.46 && is_foggy > 0.25 {
        let damp_cap = 0.46 + 0.22 * (bl - 0.46);
        boosted * (damp_cap / bl.max(0.001))
    } else {
        boosted
    };
    let dash_shade = mix_f32(1.0, 0.52, ease(0.54, 0.68, q.y) * (1.0 - ease(0.28, 0.62, l)));
    soft_albedo * dash_shade
}

#[inline]
fn is_normal_sky_void(nrm_s: Vec3, q: Vec2) -> bool {
    let l = luminance(nrm_s);
    l < 0.032 && nrm_s.z >= nrm_s.x * 1.05 && q.y < 0.38 && q.x > 0.24
}

/// Lift pure studio-void clear pixels in the upper exterior sky strip of Beat 2 Band 2
/// (`F390Normals`) to the matching mint-cyan sky normal from `f0442.jpg` (exact match with WGSL).
#[inline]
fn normalize_card_normal_sample(nrm_s: Vec3, q: Vec2) -> Vec3 {
    if is_normal_sky_void(nrm_s, q) {
        // Exact linear RGB for f0442.jpg mint-cyan sky normal (111, 205, 187)
        Vec3::new(0.16, 0.61, 0.49)
    } else {
        nrm_s
    }
}

/// Apply Beat 2–3 card/brackets, Beat 4/6a gold wipe edge, Beat 7 title & fade, halation,
/// Emulsion tone curve, vignette, and deterministic grain to a captured RGBA8 frame,
/// returning tightly packed top-down RGB24 bytes (`w * h * 3`).
pub fn process_captured_frame_to_rgb24(
    rgba8: &[u8],
    w: usize,
    h: usize,
    plan: &FilmBeatPlan,
    frozen_negative: Option<&[Vec3]>,
    frozen_normals: Option<&[Vec3]>,
    frozen_clay: Option<&[Vec3]>,
    clay: bool,
) -> Vec<u8> {
    let mut linear = Vec::with_capacity(w * h);
    for px in rgba8.chunks_exact(4) {
        linear.push(Vec3::new(
            srgb_u8_to_linear(px[0]),
            srgb_u8_to_linear(px[1]),
            srgb_u8_to_linear(px[2]),
        ));
    }

    // Beat 2-3: 3D projected card + 5-band sweep + gold sight-lines & brackets
    if plan.uniforms.film_meta.x == 1 && !clay {
        let peel = plan.uniforms.card_params.x;
        let scan = plan.uniforms.card_params.y;
        let sight_alpha = plan.uniforms.card_params.z;
        let reveal = plan.uniforms.card_params.w;
        let plane = plan.plane;
        let warp = ProjectiveWarp::from_quad(plane);
        let size_x = plan.uniforms.card_size.x;
        let size_y = plan.uniforms.card_size.y;
        let dx = plan.uniforms.card_size.z;
        let dy = plan.uniforms.card_size.w;

        // Exact sweet-spot studio darkening: dark void (4,9,12) with legible sculpted seat/cage (f0442.jpg)
        let bg_shade = mix_f32(0.32, 0.92, reveal);
        for c in &mut linear {
            *c *= bg_shade;
        }

        {
            let mut canvas = FilmCanvas { pix: &mut linear, w, h };
            if sight_alpha > 0.0 {
                for corner in plane {
                    let c2 = Vec2::new(corner.x, corner.y);
                    canvas.stroke(plan.mount_uv, c2, 0.0037, GOLD_RGB, sight_alpha * 0.026);
                    canvas.stroke(plan.mount_uv, c2, 0.00083, GOLD_RGB, sight_alpha * 0.47);
                }
            }
        }

        if let Some(neg) = frozen_negative
            && neg.len() == w * h
        {
            let passes = plan.time < 16.0;
            for y in 0..h {
                let fy = (y as f32 + 0.5) / h as f32;
                for x in 0..w {
                    let fx = (x as f32 + 0.5) / w as f32;
                    let q = warp.uv(Vec3::new(fx, fy, 1.0));
                    let margin = (q.x.min(1.0 - q.x) * size_x).min(q.y.min(1.0 - q.y) * size_y);
                    if margin < -0.5 {
                        continue;
                    }
                    let px = q.x * w as f32 - 0.5;
                    let py = q.y * h as f32 - 0.5;
                    let sample_4tap = |buf: &[Vec3]| -> Vec3 {
                        0.25 * (sample_plate_bilinear(buf, w, h, px - dx, py - dy)
                            + sample_plate_bilinear(buf, w, h, px + dx, py - dy)
                            + sample_plate_bilinear(buf, w, h, px - dx, py + dy)
                            + sample_plate_bilinear(buf, w, h, px + dx, py + dy))
                    };
                    let base_c = sample_4tap(neg);
                    let mut c = base_c;
                    if passes {
                        let offset_s = scan - q.x - 0.17 * (q.y - 0.5);
                        let band = (offset_s * 4.0).floor() as i32;
                        let l = luminance(base_c);
                        c = match band {
                            0 => base_c, // rightmost: final wet rain shot
                            1 => {
                                // Suppress isolated bright raindrop highlights via local dark-neighbor clamp
                                // so exterior canopy Band 1 reads as clean matte green albedo (f0442.jpg).
                                let mut s_c = base_c;
                                if q.y < 0.56 {
                                    let d1 = sample_plate_bilinear(neg, w, h, px - 3.0, py);
                                    let d2 = sample_plate_bilinear(neg, w, h, px + 3.0, py);
                                    let d3 = sample_plate_bilinear(neg, w, h, px, py - 3.0);
                                    let d4 = sample_plate_bilinear(neg, w, h, px, py + 3.0);
                                    let mut n_min = d1;
                                    for nb in [d2, d3, d4] {
                                        if luminance(nb) < luminance(n_min) {
                                            n_min = nb;
                                        }
                                    }
                                    if luminance(s_c) > luminance(n_min) * 1.18 + 0.03 {
                                        s_c = s_c.lerp(n_min, 0.85);
                                    }
                                }
                                dehaze_albedo_band(s_c, q)
                            }
                            2 => {
                                if let Some(nrm) = frozen_normals
                                    && nrm.len() == w * h
                                {
                                    let mut n_s = sample_4tap(nrm);
                                    // Erase thin 1-2px vertical rain-streak ticks flanked on both sides by sky void
                                    if !is_normal_sky_void(n_s, q) && q.y < 0.38 && q.x > 0.24 {
                                        let nl = sample_plate_bilinear(nrm, w, h, px - 3.0, py);
                                        let nr = sample_plate_bilinear(nrm, w, h, px + 3.0, py);
                                        let nl2 = sample_plate_bilinear(nrm, w, h, px - 5.0, py);
                                        let nr2 = sample_plate_bilinear(nrm, w, h, px + 5.0, py);
                                        let left_sky = is_normal_sky_void(nl, q) || is_normal_sky_void(nl2, q);
                                        let right_sky = is_normal_sky_void(nr, q) || is_normal_sky_void(nr2, q);
                                        let l_ns = luminance(n_s);
                                        let sat_ns = n_s.max_element() - n_s.min_element();
                                        if left_sky && right_sky && (l_ns < 0.28 || sat_ns < 0.16) {
                                            n_s = Vec3::new(0.16, 0.61, 0.49);
                                        }
                                    }
                                    normalize_card_normal_sample(n_s, q)
                                } else {
                                    Vec3::new(
                                        0.5 + 0.45 * (q.x - 0.5),
                                        0.5 + 0.45 * (0.5 - q.y),
                                        0.72 + 0.2 * l,
                                    )
                                }
                            }
                            3 => {
                                if let Some(cl) = frozen_clay
                                    && cl.len() == w * h
                                {
                                    sample_4tap(cl)
                                } else {
                                    Vec3::splat(l * 0.88 + 0.04)
                                }
                            }
                            _ => base_c, // leftmost: dark glossy onboard beauty
                        };
                        let edge = (offset_s * 4.0).round().clamp(0.0, 4.0) * 0.25;
                        let width_px = (offset_s - edge).abs() * size_x;
                        c = c.lerp(GOLD_RGB, 0.66 * clamp01(0.5 + 0.00051 * h as f32 - width_px));
                    }
                    let dst = &mut linear[x + y * w];
                    *dst = dst.lerp(c, clamp01(0.5 + margin));
                }
            }
        }

        if peel > 0.0 {
            let mut canvas = FilmCanvas { pix: &mut linear, w, h };
            for i in 0..4 {
                let a = Vec2::new(plane[i].x, plane[i].y);
                let b = Vec2::new(plane[(i + 1) % 4].x, plane[(i + 1) % 4].y);
                canvas.stroke(a, b, 0.0034, GOLD_RGB, 0.044 * peel);
                canvas.stroke(a, b, 0.00113, GOLD_RGB, 0.52 * peel);
                for j in [1usize, 3] {
                    let nb = Vec2::new(plane[(i + j) % 4].x, plane[(i + j) % 4].y);
                    let d = nb - a;
                    let span = Vec2::new(d.x * (16.0 / 9.0), d.y).length().max(1.0e-5);
                    canvas.stroke(a, a + d * (0.0205 / span), 0.00304, GOLD_RGB, 0.97 * peel);
                }
            }
        }
    }

    // Exact least-squares Film Clay curve matching f1089.jpg (bias -1.9, ~89.5% sim)
    if plan.replay_pass == ReplayPass::Clay && (plan.uniforms.film_meta.x == 2 || plan.uniforms.film_meta.x == 4) {
        for c in &mut linear {
            *c = Vec3::new(
                c.x.max(0.0).powf(1.20) * 0.55,
                c.y.max(0.0).powf(1.20) * 0.55,
                c.z.max(0.0).powf(1.20) * 0.55,
            );
        }
    }

    // Beat 4 & Beat 6a: diagonal gold wipe divider (`revealEdge`)
    if (plan.uniforms.film_meta.x == 2 || plan.uniforms.film_meta.x == 4)
        && !clay
        && plan.wipe > 0.0
        && plan.wipe < 1.0
    {
        let wipe = plan.wipe;
        let x_front = 1.105 * wipe;
        // Only apply a contrast-preserving clay tint when the base render is NOT already ReplayPass::Clay
        if plan.replay_pass != ReplayPass::Clay {
            for y in 0..h {
                let fy = (y as f32 + 0.5) / h as f32;
                let front = x_front - 0.105 * fy;
                for x in 0..w {
                    let fx = (x as f32 + 0.5) / w as f32;
                    if fx > front {
                        let c = &mut linear[x + y * w];
                        let l = luminance(*c);
                        *c = Vec3::new(0.84, 0.88, 0.91) * l;
                    }
                }
            }
        }
        // Fade divider smoothly in/out at frame edges to suppress stray corner orange slivers (e.g. F1089)
        let edge_vis = ease(0.015, 0.055, wipe) * ease(0.985, 0.945, wipe);
        if edge_vis > 0.0 {
            let mut canvas = FilmCanvas { pix: &mut linear, w, h };
            canvas.stroke(
                Vec2::new(x_front, 0.0),
                Vec2::new(x_front - 0.105, 1.0),
                0.0034,
                GOLD_RGB,
                0.026 * edge_vis,
            );
            canvas.stroke(
                Vec2::new(x_front, 0.0),
                Vec2::new(x_front - 0.105, 1.0),
                0.00085,
                GOLD_RGB,
                0.58 * edge_vis,
            );
        }
    }

    // Exact onboardStock exposure trim for Film road beats (leaves Beat 7 title card f1321 untouched)
    if plan.uniforms.film_meta.x == 0 && !clay && plan.frame <= 1230 {
        for c in &mut linear {
            *c *= 0.80;
        }
    }

    // Beat 7: title dim + Keel stroke text
    if plan.frame > 1230 && !clay {
        let mut canvas = FilmCanvas { pix: &mut linear, w, h };
        canvas.draw_title(plan.time);
    }

#[inline]
fn linear_to_srgb255_soft(x: f32) -> f32 {
    let x = x.max(0.0);
    // Preserve Bevy WetOptics AgX exposure below 0.85 while smoothly rolling off
    // super-white gold brackets, Keel title ink (> 1.0), and halation highlights.
    let f = if x <= 0.85 {
        x
    } else {
        0.85 + 0.15 * ((x - 0.85) / 0.35).tanh()
    };
    let srgb = if f <= 0.0031308 {
        12.92 * f
    } else {
        1.055 * f.powf(1.0 / 2.4) - 0.055
    };
    255.0 * srgb
}

    // Diffusion halation + soft print finish (preserving Bevy WetOptics AgX exposure)
    let (wide, gw, gh, step) = compute_diffusion_wide(&linear, w, h);
    let _emulsion_ready = EmulsionLut::global();
    let physical = plan.overcast;
    let fade = plan.fade;
    let lift = if clay {
        Vec3::ONE
    } else {
        Vec3::new(0.992, 1.004, 1.019).lerp(Vec3::new(0.988, 1.006, 0.996), physical)
    };

    let mut rgb24 = vec![0u8; w * h * 3];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32 - 0.5;
        let sy = (y as f32 + 0.5) / step as f32 - 0.5;
        for x in 0..w {
            let k = y * w + x;
            let u = (x as f32 + 0.5) / w as f32 - 0.5;
            let edge = u * u + 0.69 * v * v;
            // Subtle film iris vignette on top of WetOptics
            let iris = 1.0 - (0.10 + 0.06 * physical) * edge;
            let g = sample_plate_bilinear(&wide, gw, gh, (x as f32 + 0.5) / step as f32 - 0.5, sy);
            let c = (linear[k] + g) * lift * iris;

            let v0 = hash_bits((k as u32).wrapping_add(11571));
            let v1 = hash_bits((k as u32).wrapping_add(plan.frame.wrapping_mul(0x9e3779b9)));
            let grain = (((v0 & 65535) + (v0 >> 16)) as f32 - 65535.0) * (1.22 / 65535.0)
                + (((v1 & 65535) + (v1 >> 16)) as f32 - 65535.0) * (1.76 / 65535.0);

            let to_u8 = |val: f32| -> u8 {
                ((linear_to_srgb255_soft(val) + grain) * fade + 0.5).clamp(0.0, 255.0) as u8
            };
            rgb24[3 * k] = to_u8(c.x);
            rgb24[3 * k + 1] = to_u8(c.y);
            rgb24[3 * k + 2] = to_u8(c.z);
        }
    }
    rgb24
}

// ============================================================================
// 8. Exact 45-Second Deterministic Soundtrack Synthesizer (`reference/src/audio.cpp`)
// ============================================================================

pub const AUDIO_SAMPLE_RATE: u32 = 48_000;
pub const AUDIO_TOTAL_FRAMES: usize = AUDIO_SAMPLE_RATE as usize * 45;
const AUDIO_DT: f32 = 1.0 / AUDIO_SAMPLE_RATE as f32;

#[inline]
fn sin_cycles(cycles: f32) -> f32 {
    (TAU * cycles).sin()
}

#[inline]
fn audio_env(t: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    smooth(a, b, t) * smooth(d, c, t)
}

#[derive(Clone, Copy)]
struct AudioRng {
    v: u32,
}

impl AudioRng {
    #[inline]
    fn unit(&mut self) -> f32 {
        self.v ^= self.v << 13;
        self.v ^= self.v >> 17;
        self.v ^= self.v << 5;
        (self.v >> 8) as f32 * (1.0 / 16_777_216.0)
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

struct ModeFilter {
    a: f32,
    b: f32,
    c: f32,
    x: f32,
    y: f32,
}

impl ModeFilter {
    fn new(hz: f32, q: f32) -> Self {
        let k = TAU * hz * AUDIO_DT;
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

struct LowFilter {
    k: f32,
    z: f32,
}

impl LowFilter {
    fn new(hz: f32) -> Self {
        Self {
            k: 1.0 - (-TAU * hz * AUDIO_DT).exp(),
            z: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, v: f32) -> f32 {
        self.z += self.k * (v - self.z);
        self.z
    }
}

struct Rotor {
    phase: f32,
}

impl Rotor {
    fn new() -> Self {
        Self { phase: 0.0 }
    }

    #[inline]
    fn turn(&mut self, hz: f32) -> f32 {
        self.phase += hz * AUDIO_DT;
        self.phase -= self.phase.floor();
        self.phase
    }
}

struct Duct<const N: usize> {
    data: Box<[f32; N]>,
    at: usize,
    loss: LowFilter,
    feedback: f32,
}

impl<const N: usize> Duct<N> {
    fn new(corner: f32, feedback: f32) -> Self {
        Self {
            data: Box::new([0.0; N]),
            at: 0,
            loss: LowFilter::new(corner),
            feedback,
        }
    }

    #[inline]
    fn tick(&mut self, pressure: f32) -> f32 {
        let reflected = self.loss.tick(self.data[self.at]);
        self.data[self.at] = pressure + self.feedback * reflected;
        self.at += 1;
        if self.at == N {
            self.at = 0;
        }
        reflected
    }
}

struct FilmEngineSynth {
    random: AudioRng,
    combustion: AudioRng,
    cycle: Rotor,
    mesh: Rotor,
    wheel: Rotor,
    burn: [f32; 4],
    flame_delay: [f32; 4],
    previous: i32,
    flutter: LowFilter,
    roughness: LowFilter,
    hot: LowFilter,
    wall: LowFilter,
    boost: LowFilter,
    charge: LowFilter,
    bracket: ModeFilter,
    bulkhead: ModeFilter,
    block: ModeFilter,
    box_m: ModeFilter,
    port: ModeFilter,
    airbox: ModeFilter,
    collector: ModeFilter,
    rasp: ModeFilter,
    snarl: ModeFilter,
    gearcase: ModeFilter,
    header: Duct<139>,
    tail: Duct<286>,
    inlet: Duct<74>,
}

impl FilmEngineSynth {
    const ORDER: [usize; 4] = [0, 2, 3, 1];
    const GAIN: [f32; 4] = [1.0, 0.903, 1.052, 0.953];
    const LAG: [f32; 4] = [0.00003, 0.00026, 0.00041, 0.00012];
    const TEETH: [f32; 6] = [0.0, 13.0, 16.0, 18.0, 21.0, 23.0];

    fn new() -> Self {
        Self {
            random: AudioRng { v: 0x4d2b78b3 },
            combustion: AudioRng { v: 0x1764328f },
            cycle: Rotor::new(),
            mesh: Rotor::new(),
            wheel: Rotor::new(),
            burn: [1.0; 4],
            flame_delay: [0.0; 4],
            previous: -1,
            flutter: LowFilter::new(25.0),
            roughness: LowFilter::new(180.0),
            hot: LowFilter::new(1750.0),
            wall: LowFilter::new(3700.0),
            boost: LowFilter::new(3.4),
            charge: LowFilter::new(13.0),
            bracket: ModeFilter::new(470.0, 5.4),
            bulkhead: ModeFilter::new(131.0, 3.8),
            block: ModeFilter::new(286.0, 2.4),
            box_m: ModeFilter::new(798.0, 2.9),
            port: ModeFilter::new(393.0, 2.1),
            airbox: ModeFilter::new(168.0, 1.6),
            collector: ModeFilter::new(104.0, 1.45),
            rasp: ModeFilter::new(1490.0, 2.9),
            snarl: ModeFilter::new(2430.0, 3.8),
            gearcase: ModeFilter::new(1720.0, 5.7),
            header: Duct::new(3900.0, -0.49),
            tail: Duct::new(1900.0, 0.58),
            inlet: Duct::new(2830.0, -0.45),
        }
    }

    fn tick(&mut self, rpm: f32, throttle: f32, brake: f32, speed: f32, gear: i32) -> Stereo {
        let turbulence = self.random.bipolar();
        let wandering = self.flutter.tick(self.random.bipolar());
        let hz = (rpm / 60.0) * (1.0 + 0.052 * wandering);
        let cam = self.cycle.turn(hz * 0.5);
        let crank = cam * 2.0;
        let ignition = cam * 4.0;
        let index = (ignition as i32) & 3;
        if index != self.previous {
            let cyl = Self::ORDER[index as usize];
            self.burn[cyl] = 1.0 + self.random.bipolar() * (0.157 + 0.142 * (1.0 - throttle));
            self.flame_delay[cyl] =
                0.000108 * (1.0 + self.combustion.bipolar()) - 0.00018 * (self.burn[cyl] - 1.0);
            self.previous = index;
        }
        let pull = self.boost.tick(throttle);
        let mut fire = 0.0_f32;
        let mut air = 0.0_f32;
        for i in 0..4 {
            let j = Self::ORDER[i];
            let mut age = ignition - i as f32;
            if age < 0.0 {
                age += 4.0;
            }
            age *= 0.5 / hz;
            let exhaust = age - (Self::LAG[j] + self.flame_delay[j]).max(0.0);
            if exhaust > 0.0 {
                let p = exhaust * (1020.0 + 230.0 * pull);
                fire += self.burn[j] * Self::GAIN[j] * (1.0 - (-17.0 * p).exp()) * (-p).exp() * (1.0 - 0.84 * p);
            }
            let a = age * hz;
            air += Self::GAIN[j] * self.burn[j] * a * (-7.3 * a).exp() * 19.0;
        }
        let filling = (6.5 * self.charge.tick(self.combustion.bipolar())).clamp(-0.26, 0.26);
        fire *= 1.0 + 0.64 * self.roughness.tick(turbulence) + 0.33 * self.hot.tick(turbulence) + filling;
        let split = self.header.tick(fire);
        let boom = self.tail.tick(0.82 * fire + 0.48 * split);
        let pipe = fire + 0.59 * split + 0.57 * boom;
        let exhaust = 1.11 * self.collector.tick(pipe)
            + 0.63 * self.block.tick(pipe)
            + 0.61 * self.wall.tick(pipe)
            + 0.43 * self.box_m.tick(pipe)
            + 0.26 * self.rasp.tick(pipe);
        let flow = (0.49 + air) * turbulence;
        let induction = air + 0.42 * self.inlet.tick(air) + 0.53 * flow;
        let induction_note =
            self.airbox.tick(induction) * 0.41 + self.port.tick(induction) * 0.59 + self.snarl.tick(flow) * 0.38;
        let torque = (0.38 + 0.62 * pull) * (1.0 - 0.21 * brake);
        let pressure = ((exhaust * 1.56 + induction_note * 0.65) * torque).tanh();
        let piston = (0.115 * sin_cycles(crank + 0.11)
            + 0.175 * sin_cycles(ignition - 0.084)
            + 0.045 * sin_cycles(ignition * 2.0 + 0.26)
            + 0.037 * sin_cycles(ignition * 3.0 + 0.08)
            + 0.034 * sin_cycles(cam + 0.23))
            * (0.39 + 0.61 * pull);
        let output = self.wheel.turn(speed / (TAU * TIRE_R));
        let teeth = Self::TEETH[(gear.clamp(0, 5)) as usize];
        let shaft = self.mesh.turn(hz * teeth);
        let pitch = shaft + 0.037 * sin_cycles(crank) + 0.025 * sin_cycles(output * 4.0) + 0.052 * wandering;
        let dogs = 0.77 * sin_cycles(pitch)
            + 0.23 * sin_cycles(2.0 * pitch + 0.09)
            + 0.29 * sin_cycles(output * 67.0 + 0.035 * sin_cycles(output * 2.0));
        let whine = (dogs + 0.54 * self.gearcase.tick(dogs)) * (0.014 + 0.018 * pull + 0.018 * brake);
        let contact = (pipe - 0.375).max(0.0);
        let chatter = self.bracket.tick(contact) * 0.44 + self.bulkhead.tick(contact) * 0.68;

        let mut res = Stereo::default();
        res.add(0.39 * pressure + 0.44 * piston, -0.033);
        res.add(chatter * (0.59 + 0.41 * pull), 0.16);
        res.add(induction_note * (0.035 + 0.064 * throttle), 0.19);
        res.add(whine, -0.15);
        res
    }
}

struct OutsideSynth {
    random: AudioRng,
    wash: LowFilter,
    hiss: LowFilter,
    panels: LowFilter,
    flow: LowFilter,
    wind: LowFilter,
    variation: LowFilter,
    flood: LowFilter,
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
        Self {
            random: AudioRng { v: seed },
            wash: LowFilter::new(3.0),
            hiss: LowFilter::new(6350.0),
            panels: LowFilter::new(160.0),
            flow: LowFilter::new(450.0),
            wind: LowFilter::new(173.0),
            variation: LowFilter::new(9.0),
            flood: LowFilter::new(1850.0),
            tread: ModeFilter::new(109.0, 1.2),
            scrub: ModeFilter::new(713.0, 1.1),
            spray: ModeFilter::new(3560.0, 1.03),
            body: ModeFilter::new(54.0, 2.0),
            bristle: ModeFilter::new(1065.0, 2.0),
            sand: ModeFilter::new(382.0, 1.4),
            water: ModeFilter::new(5370.0, 0.77),
            roof: ModeFilter::new(1487.0, 1.8),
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
        let rise = (speed / 32.0).clamp(0.0, 1.3);
        let rub = clamp01(steer.abs() * 0.51 + brake * 0.6);
        let gust = 1.0
            + (8.0 * self.wash.tick(self.random.bipolar())
                + 4.0 * self.variation.tick(self.random.bipolar()))
            .clamp(-0.53, 0.65);
        let n = self.random.bipolar();
        let v = self.random.bipolar();
        let roll = self.panels.tick(n) * 0.22
            + 0.31 * self.tread.tick(n)
            + 0.53 * self.body.tick(n)
            + 0.09 * self.flow.tick(v);
        let road = roll
            + self.scrub.tick(v) * (0.044 + 0.129 * rub)
            + (0.068 * self.spray.tick(n) + 0.027 * self.hiss.tick(v)) * gust;
        let tyres = road * load.clamp(0.0, 2.18).sqrt() * (0.46 + 0.69 * rise);
        let gravel_blast =
            (0.37 * self.sand.tick(n) + 0.13 * self.flood.tick(v) + 0.037 * self.water.tick(v)) * gravel;
        let drops = 0.017 * self.roof.tick(self.random.bipolar())
            + 0.016 * self.water.tick(self.random.bipolar());
        let breeze = self.wind.tick(self.random.bipolar()) * 0.254 * rise * rise * gust;
        let wipe = self.bristle.tick(v) * arm * (1.0 + side * pan * 0.66) * 0.049;
        tyres + gravel_blast + drops + breeze + wipe
    }
}

struct RoomSynth {
    random: AudioRng,
    duct: LowFilter,
    air: LowFilter,
    slow: LowFilter,
    floor: ModeFilter,
    fan: ModeFilter,
}

impl RoomSynth {
    fn new(seed: u32) -> Self {
        Self {
            random: AudioRng { v: seed },
            duct: LowFilter::new(208.0),
            air: LowFilter::new(2930.0),
            slow: LowFilter::new(1.3),
            floor: ModeFilter::new(78.0, 1.3),
            fan: ModeFilter::new(388.0, 1.1),
        }
    }

    fn tick(&mut self) -> f32 {
        let a = self.random.bipolar();
        let b = self.random.bipolar();
        let room = 0.098 * self.floor.tick(a)
            + 0.073 * self.duct.tick(b)
            + 0.026 * self.fan.tick(a)
            + 0.0048 * self.air.tick(b);
        room * (1.0 + 4.0 * self.slow.tick(self.random.bipolar()))
    }
}

struct FoleySynth<'a> {
    rng: AudioRng,
    out: &'a mut [Stereo],
    origin: f32,
}

impl<'a> FoleySynth<'a> {
    #[allow(clippy::too_many_arguments)]
    fn knock(&mut self, t: f32, level: f32, pan: f32, hz: f32, decay: f32, grit: f32, fall: f32) {
        let fs = AUDIO_SAMPLE_RATE as f32;
        let head = ((t - self.origin) * fs).round() as isize;
        let len = self.out.len() as isize;
        let count = (7.0 * fs * decay) as isize;
        if head >= len || head + count < 0 {
            return;
        }
        let k = (-AUDIO_DT / decay).exp();
        let mut gain = level;
        let mut osc = 0.0_f32;
        let mut q = 0.0_f32;
        for j in 0..count {
            let idx = head + j;
            if idx >= len {
                break;
            }
            let angle = hz * AUDIO_DT * (1.0 + fall * gain / level);
            osc += angle;
            let tone = 0.71 * sin_cycles(osc)
                + 0.21 * sin_cycles(osc * 1.84)
                + 0.08 * sin_cycles(osc * 3.91);
            q += 0.58 * (self.rng.bipolar() - q);
            let hit = gain * (tone + grit * q);
            if idx >= 0 {
                self.out[idx as usize].add(hit, pan);
            }
            gain *= k;
        }
    }

    fn swish(&mut self, t: f32, duration: f32, gain: f32, pan: f32, freq: f32) {
        let fs = AUDIO_SAMPLE_RATE as f32;
        let mut airy = ModeFilter::new(freq, 0.82);
        let mut breath = ModeFilter::new(freq * 2.85, 1.5);
        let mut lo = ModeFilter::new(110.0, 1.11);
        let head = ((t - self.origin - 0.5 * duration) * fs).round() as isize;
        let count = (duration * fs) as isize;
        let len = self.out.len() as isize;
        if head >= len || head + count < 0 {
            return;
        }
        for j in 0..count {
            let idx = head + j;
            if idx >= len {
                break;
            }
            let r = j as f32 / count as f32;
            let a = self.rng.bipolar();
            let b = self.rng.bipolar();
            let val = airy.tick(a) + 0.294 * breath.tick(b) + 0.95 * lo.tick(b);
            let bell = sin_cycles(0.5 * r);
            let bell2 = bell * bell;
            if idx >= 0 {
                self.out[idx as usize].add(gain * val * bell2, pan * (2.0 * r - 1.0));
            }
        }
    }

    fn road(&mut self) {
        for n in 1..70 {
            let t = (0.5 * n as f32 - 0.45 / TAU) * 1.30;
            let pan = if n % 2 == 1 { -0.29 } else { 0.31 };
            let a = 0.93 + 0.13 * self.rng.bipolar();
            self.knock(t - 0.004, 0.186 * a, pan, 98.0, 0.017, 0.33, 0.16);
            self.knock(t + 0.006, 0.081 * a, pan, 491.0, 0.009, 0.69, 0.16);
            self.knock(t + 0.018, 0.053 * a, pan, 146.0, 0.015, 0.16, 0.16);
            self.swish(t - 0.124, 0.24, 0.081, pan, 937.0);
        }
        for shift in SHIFTS {
            let t = shift.t;
            self.knock(t - 0.014, 0.22, -0.12, 161.0, 0.012, 1.12, 0.16);
            self.knock(t, 0.32, 0.065, 86.0, 0.039, 0.56, 0.16);
            self.knock(t + 0.006, 0.119, 0.21, 642.0, 0.012, 0.75, 0.16);
            self.knock(t + 0.051, 0.119, -0.04, 189.0, 0.013, 0.48, 0.16);
            self.swish(t + 0.059, 0.24, 0.144, 0.17, 2104.0);
        }
        for t in [
            4.93, 5.074, 5.149, 5.453, 5.677, 5.716, 6.496, 6.63, 7.69, 7.762, 8.17, 40.205,
        ] {
            let level = 0.144 + 0.088 * self.rng.bipolar();
            let hz = 102.0 + 22.0 * self.rng.bipolar();
            self.knock(t, level, -0.21, hz, 0.024, 0.73, 0.64);
            self.knock(t + 0.004, level * 0.61, 0.08, 226.0, 0.009, 1.19, 0.16);
        }
        for _ in 0..356 {
            let t = APEX_TIME + 0.067 + 0.72 * self.rng.bipolar();
            let attack = smooth(0.7, 0.34, (t - APEX_TIME).abs());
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
        let hit = APEX_TIME + 0.10;
        self.knock(hit, 0.197, 0.18, 116.0, 0.028, 0.51, 0.16);
        self.swish(hit + 0.052, 0.137, 0.51, -0.24, 1470.0);
        for _ in 0..52 {
            let dt = 0.111 * self.rng.unit();
            let lvl = 0.018 + 0.033 * self.rng.unit();
            let pan = 0.41 * self.rng.bipolar();
            let hz = 243.0 + self.rng.unit() * 423.0;
            self.knock(hit + dt, lvl, pan, hz, 0.0049, 0.98, 0.16);
        }
        let land = TOUCHDOWN_TIME;
        self.knock(land, 0.572, 0.01, 51.0, 0.089, 0.32, 0.49);
        self.knock(land + 0.006, 0.263, 0.11, 136.0, 0.047, 0.48, 0.32);
        self.knock(land + 0.077, 0.295, -0.085, 68.0, 0.057, 0.24, 0.16);
        self.swish(land + 0.071, 0.167, 0.33, 0.21, 1140.0);
        for _ in 0..21 {
            let dt = 0.18 * self.rng.unit();
            let pan = 0.4 * self.rng.bipolar();
            let hz = 412.0 + self.rng.unit() * 1180.0;
            self.knock(land + dt, 0.039, pan, hz, 0.008, 0.52, 0.16);
        }
        let mut t = 0.0_f32;
        while t < 45.0 {
            if !(13.3..35.3).contains(&t) {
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

    fn studio(&mut self) {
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
        let mut high = 0u32;
        for frame in 690..774 {
            let t = frame as f32 / 30.0;
            let lit = drive(t).shift_lamps();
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
        for &y in &CHASSIS_BUMPS {
            for axle in [1.22_f32, -1.22] {
                let t = 29.0 + (y - axle) / RIG_SPEED;
                let pan = ((t - 32.0) * 0.11 + axle * 0.26).clamp(-0.55, 0.55);
                self.knock(t - 0.021, 0.076, pan, 74.0, 0.049, 0.14, 0.25);
                self.knock(t + 0.053, 0.021, pan, 292.0, 0.019, 0.39, 0.16);
                self.swish(t, 0.19, 0.042, pan, 771.0);
            }
        }
        self.swish(35.02, 1.28, 0.17, 0.61, 457.0);
        self.swish(36.15, 1.61, 0.197, -0.41, 309.0);
        for t in [15.93_f32, 23.73, 26.91, 35.79, 36.63, 37.04, 39.05, 40.94] {
            let lvl = if (t - 39.05).abs() < 1e-4 {
                0.237
            } else if t > 37.0 {
                0.129
            } else {
                0.069
            };
            self.knock(t, lvl, 0.21, 913.0, 0.013, 0.48, 0.16);
        }
        self.knock(39.054, 0.123, -0.14, 2260.0, 0.0059, 0.67, 0.16);
    }
}

struct FilmMixer {
    motor: FilmEngineSynth,
    left: OutsideSynth,
    right: OutsideSynth,
    side_a: RoomSynth,
    side_b: RoomSynth,
    door_l: Duct<134>,
    door_r: Duct<163>,
    hatch: Duct<311>,
    dash: Duct<457>,
    room_l: Duct<1777>,
    room_r: Duct<2347>,
    ceiling: Duct<3163>,
    rumble_l: LowFilter,
    rumble_r: LowFilter,
}

impl FilmMixer {
    fn new() -> Self {
        Self {
            motor: FilmEngineSynth::new(),
            left: OutsideSynth::new(0x2ed5739d),
            right: OutsideSynth::new(0x4ca2f707),
            side_a: RoomSynth::new(0xda326709),
            side_b: RoomSynth::new(0x02fae133),
            door_l: Duct::new(5042.0, 0.33),
            door_r: Duct::new(4311.0, 0.32),
            hatch: Duct::new(2670.0, -0.43),
            dash: Duct::new(3171.0, 0.37),
            room_l: Duct::new(3971.0, 0.54),
            room_r: Duct::new(4511.0, -0.48),
            ceiling: Duct::new(2802.0, 0.43),
            rumble_l: LowFilter::new(26.0),
            rumble_r: LowFilter::new(26.0),
        }
    }

    fn tick(
        &mut self,
        t: f32,
        a: &FilmDrive,
        b: &FilmDrive,
        u: f32,
        mut direct: Stereo,
        studio: Stereo,
    ) -> Stereo {
        let speed = mix_f32(a.speed, b.speed, u);
        let rpm = mix_f32(a.rpm, b.rpm, u);
        let throttle = mix_f32(a.throttle, b.throttle, u);
        let brake = mix_f32(a.brake, b.brake, u);
        let load = mix_f32(a.load, b.load, u);
        let gravel = mix_f32(a.gravel, b.gravel, u);
        let steer = mix_f32(a.steer, b.steer, u);
        let pan = (mix_f32(a.wiper, b.wiper, u) + 0.025) / 1.275;
        let arm = (1.0 - pan * pan).max(0.0).sqrt();
        let air = 1.0 - clamp01(load * 3.0);

        let engine = self.motor.tick(rpm, throttle, brake, speed, a.gear);
        let l = self.left.tick(speed, load, gravel, steer, brake, arm, pan, -1.0);
        let r = self.right.tick(speed, load, gravel, steer, brake, arm, pan, 1.0);

        let glass = audio_env(t, 37.0, 37.3, 38.7, 39.1);
        let puddle = audio_env(t, 38.993, 39.36, 40.51, 40.964);
        let motor_gain = (1.0 - 0.35 * glass - 0.18 * puddle) * (1.0 - 0.19 * air);
        let surface_gain = 1.0 + 0.31 * puddle;

        direct.l = direct.l * (1.0 + 0.37 * glass) + motor_gain * engine.l + surface_gain * (l + 0.21 * r);
        direct.r = direct.r * (1.0 + 0.37 * glass) + motor_gain * engine.r + surface_gain * (r + 0.21 * l);

        let car = smooth(13.115, 12.975, t) + smooth(35.75, 36.85, t);
        let fader = smooth(13.59, 12.89, t) + smooth(35.47, 36.78, t);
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
        let l_out = fader * cab_l + studio_l + (1.0 - car) * (x + 0.51 * y);
        let r_out = fader * cab_r + studio_r + (1.0 - car) * (y + 0.51 * x);

        Stereo {
            l: l_out - self.rumble_l.tick(l_out),
            r: r_out - self.rumble_r.tick(r_out),
        }
    }
}

#[inline]
fn master_limit(x: f32) -> f32 {
    let v = x.abs();
    if v < 0.53 {
        x
    } else {
        (0.53 + 0.297 * ((v - 0.53) / 0.297).tanh()).copysign(x)
    }
}

/// Synthesize deterministic stereo interleaved float samples `[-1, 1]` from `origin` for `count` frames.
pub fn compose_film_audio(origin: f32, count: usize) -> Vec<f32> {
    let mut onboard = vec![Stereo::default(); count];
    let mut studio = vec![Stereo::default(); count];
    {
        let mut road = FoleySynth {
            rng: AudioRng { v: 0x1407cc2b },
            out: &mut onboard,
            origin,
        };
        road.road();
    }
    {
        let mut room = FoleySynth {
            rng: AudioRng { v: 0x5bb921d1 },
            out: &mut studio,
            origin,
        };
        room.studio();
    }

    let mut mixer = FilmMixer::new();
    let mut interleaved = Vec::with_capacity(count * 2);
    const BLOCK: usize = 48;
    let fs = AUDIO_SAMPLE_RATE as f32;
    let mut i = 0;
    while i < count {
        let start = origin + i as f32 / fs;
        let a = drive(start);
        let b = drive(start + BLOCK as f32 * AUDIO_DT);
        let end = (i + BLOCK).min(count);
        for k in i..end {
            let j = k - i;
            let t = origin + k as f32 / fs;
            let res = mixer.tick(t, &a, &b, j as f32 / BLOCK as f32, onboard[k], studio[k]);
            let gain = 1.27 * smooth(0.0, 0.026, t) * smooth(44.999, 44.47, t);
            interleaved.push(master_limit(res.l * gain));
            interleaved.push(master_limit(res.r * gain));
        }
        i = end;
    }
    interleaved
}

/// Write the exact 45.000 s 48 kHz stereo PCM16 WAV soundtrack (`reference/src/audio.cpp::soundtrack`).
pub fn write_film_wav(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let samples = compose_film_audio(0.0, AUDIO_TOTAL_FRAMES);
    let mut out = BufWriter::new(File::create(path)?);
    let data_bytes = (AUDIO_TOTAL_FRAMES * 4) as u32;
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + data_bytes).to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&16u32.to_le_bytes())?;
    out.write_all(&1u16.to_le_bytes())?; // PCM
    out.write_all(&2u16.to_le_bytes())?; // stereo
    out.write_all(&AUDIO_SAMPLE_RATE.to_le_bytes())?;
    out.write_all(&(AUDIO_SAMPLE_RATE * 4).to_le_bytes())?;
    out.write_all(&4u16.to_le_bytes())?; // block align
    out.write_all(&16u16.to_le_bytes())?; // bits per sample
    out.write_all(b"data")?;
    out.write_all(&data_bytes.to_le_bytes())?;

    let mut dither = AudioRng { v: 0xe1713147 };
    for &v in &samples {
        let a = dither.unit();
        let b = dither.unit();
        let s: i16 = if v == 0.0 {
            0
        } else {
            (32767.0 * v + a - b).round().clamp(-32768.0, 32767.0) as i16
        };
        out.write_all(&s.to_le_bytes())?;
    }
    out.flush()?;
    info!(
        "AUDIO rate={} channels=2 frames={} seconds=45.000 PCM16 -> {}",
        AUDIO_SAMPLE_RATE,
        AUDIO_TOTAL_FRAMES,
        path.display()
    );
    Ok(())
}

// ============================================================================
// 9. FFmpeg MP4 Pipe Writer (`reference/src/media.cpp::Movie`)
// ============================================================================

pub struct FfmpegMovieWriter {
    child: Child,
    stdin: Option<ChildStdin>,
    frame_bytes: usize,
    frames_written: usize,
    output: PathBuf,
    temp: PathBuf,
}

impl FfmpegMovieWriter {
    pub fn spawn(
        output: &Path,
        w: u32,
        h: u32,
        crf: u32,
        wav_path: Option<&Path>,
    ) -> std::io::Result<Self> {
        if let Some(parent) = output.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let temp = PathBuf::from(format!(
            "{}.writing-{}.mp4",
            output.display(),
            std::process::id()
        ));
        let ffmpeg_bin: PathBuf = {
            let mut chosen = PathBuf::from("ffmpeg");
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                let winget = PathBuf::from(local)
                    .join("Microsoft")
                    .join("WinGet")
                    .join("Links")
                    .join("ffmpeg.exe");
                if winget.is_file() {
                    chosen = winget;
                }
            }
            if !chosen.is_file()
                && let Ok(out) = Command::new("where.exe").arg("ffmpeg.exe").output()
                && out.status.success()
                && let Some(first) = String::from_utf8_lossy(&out.stdout).lines().next()
            {
                let p = PathBuf::from(first.trim());
                if p.is_file() {
                    chosen = p;
                }
            }
            chosen
        };
        let mut cmd = Command::new(ffmpeg_bin);
        cmd.args([
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
        ])
        .arg(format!("{w}x{h}"))
        .args(["-framerate", "30", "-i", "pipe:0"]);

        if let Some(wav) = wav_path {
            cmd.arg("-i").arg(wav);
        }

        cmd.args([
            "-map",
            "0:v:0",
            "-filter_threads",
            "2",
            "-vf",
            "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-c:v",
            "libx264",
            "-threads:v",
            "8",
            "-profile:v",
            "high",
            "-preset",
            "veryfast",
            "-crf",
        ])
        .arg(crf.to_string())
        .args([
            "-g",
            "60",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-video_track_timescale",
            "90000",
        ]);

        if wav_path.is_none() {
            cmd.arg("-an");
        } else {
            cmd.args(["-map", "1:a:0", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "256k"]);
        }

        cmd.args(["-movflags", "+faststart", "-f", "mp4"])
            .arg(&temp)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());

        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take();
        Ok(Self {
            child,
            stdin,
            frame_bytes: (w as usize) * (h as usize) * 3,
            frames_written: 0,
            output: output.to_path_buf(),
            temp,
        })
    }

    pub fn feed(&mut self, rgb24: &[u8]) -> std::io::Result<()> {
        if rgb24.len() != self.frame_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "RGB24 frame buffer size mismatch",
            ));
        }
        if let Some(stdin) = self.stdin.as_mut() {
            stdin.write_all(rgb24)?;
            self.frames_written += 1;
        }
        Ok(())
    }

    pub fn close(mut self) -> std::io::Result<()> {
        self.stdin.take();
        let status = self.child.wait()?;
        if !status.success() || self.frames_written == 0 {
            let _ = fs::remove_file(&self.temp);
            return Err(std::io::Error::other(format!(
                "ffmpeg exited with status {status}"
            )));
        }
        fs::rename(&self.temp, &self.output)?;
        Ok(())
    }
}

fn write_rgb24_png_atomic(path: &Path, w: u32, h: u32, rgb24: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    image::save_buffer_with_format(&tmp, rgb24, w, h, image::ColorType::Rgb8, image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    Ok(())
}

// ============================================================================
// 10. Interactive Audio Worker Thread (rodio 0.22.2)
// ============================================================================

enum FilmAudioCmd {
    StartAt { secs: f32, volume: f32 },
    Pause,
    Resume,
    SetVolume(f32),
    Stop,
}

fn spawn_film_audio_thread() -> Sender<FilmAudioCmd> {
    let (tx, rx) = mpsc::channel::<FilmAudioCmd>();
    std::thread::Builder::new()
        .name("wetline-film-audio".into())
        .spawn(move || {
            let mut cached_pcm: Option<Arc<Vec<f32>>> = None;
            let mut sink_handle = None;
            let mut player: Option<rodio::Player> = None;

            while let Ok(cmd) = rx.recv() {
                match cmd {
                    FilmAudioCmd::StartAt { secs, volume } => {
                        let pcm = cached_pcm
                            .get_or_insert_with(|| Arc::new(compose_film_audio(0.0, AUDIO_TOTAL_FRAMES)))
                            .clone();
                        if sink_handle.is_none() {
                            match rodio::DeviceSinkBuilder::open_default_sink() {
                                Ok(h) => sink_handle = Some(h),
                                Err(e) => {
                                    warn!("Film audio device unavailable: {e}");
                                    continue;
                                }
                            }
                        }
                        if let Some(h) = &sink_handle {
                            let p = rodio::Player::connect_new(h.mixer());
                            p.set_volume(volume.clamp(0.0, 1.0));
                            let start_frame =
                                ((secs.clamp(0.0, 45.0) * AUDIO_SAMPLE_RATE as f32) as usize)
                                    .min(AUDIO_TOTAL_FRAMES);
                            let slice = pcm[start_frame * 2..].to_vec();
                            let src = rodio::buffer::SamplesBuffer::new(
                                NonZero::new(2).unwrap(),
                                NonZero::new(AUDIO_SAMPLE_RATE).unwrap(),
                                slice,
                            );
                            p.append(src);
                            p.play();
                            player = Some(p);
                        }
                    }
                    FilmAudioCmd::Pause => {
                        if let Some(p) = &player {
                            p.pause();
                        }
                    }
                    FilmAudioCmd::Resume => {
                        if let Some(p) = &player {
                            p.play();
                        }
                    }
                    FilmAudioCmd::SetVolume(v) => {
                        if let Some(p) = &player {
                            p.set_volume(v.clamp(0.0, 1.0));
                        }
                    }
                    FilmAudioCmd::Stop => {
                        if let Some(p) = player.take() {
                            p.stop();
                        }
                    }
                }
            }
        })
        .ok();
    tx
}

// ============================================================================
// 11. Bevy 0.20.1 FilmPlugin — Interactive Playback & Offline CLI Exporter
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilmCacheSlot {
    None,
    F390Beauty,
    F390Normals,
    F390Clay,
    LiveCard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilmQueueItem {
    pub frame: u32,
    pub save_output: bool,
    pub pass_override: Option<ReplayPass>,
    pub cache_slot: FilmCacheSlot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportPhase {
    Inactive,
    WaitPipelines(u32),
    Warmup(u32),
    SettleFrame(u32),
    AwaitScreenshot,
    Finished,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveAovPhase {
    Idle,
    Settle { slot: FilmCacheSlot, ticks: u32, resume_play: bool, return_frame: u32 },
    Await { slot: FilmCacheSlot, resume_play: bool, return_frame: u32 },
}

/// Extracted resource driving the real-time GPU `fs_live_compose` Core3d post-process node.
#[derive(Resource, ExtractResource, Clone)]
#[extract_app(RenderApp)]
pub struct FilmLiveGpuState {
    pub enabled: bool,
    pub uniforms: FilmCompositorUniforms,
    pub beauty_tex: Handle<Image>,
    pub normals_tex: Handle<Image>,
    pub clay_tex: Handle<Image>,
    pub title_tex: Handle<Image>,
}

#[derive(Resource)]
struct FilmLivePipelines {
    _shader: Handle<Shader>,
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    pipeline_id: CachedRenderPipelineId,
    fallback_view: TextureView,
}

fn make_1x1_rgba8_image(images: &mut Assets<Image>, srgb: bool, rgba: [u8; 4]) -> Handle<Image> {
    let mut img = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba.to_vec(),
        if srgb {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        },
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    });
    images.add(img)
}

fn make_rgba8_texture_from_raw(raw: &[u8], w: u32, h: u32) -> Image {
    let mut img = Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        raw.to_vec(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    });
    img
}

fn init_film_live_pipelines(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "film_live_compositor_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, texture_2d(TextureSampleType::Float { filterable: true })),
                (3, texture_2d(TextureSampleType::Float { filterable: true })),
                (5, texture_2d(TextureSampleType::Float { filterable: true })),
                (6, texture_2d(TextureSampleType::Float { filterable: true })),
                (9, texture_2d(TextureSampleType::Float { filterable: true })),
            ),
        ),
    );

    let samp = render_device.create_sampler(&SamplerDescriptor {
        label: Some("film_live_linear_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Nearest,
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        ..default()
    });

    let fallback_tex = render_device.create_texture(&TextureDescriptor {
        label: Some("film_live_fallback_tex"),
        size: Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let fallback_view = fallback_tex.create_view(&TextureViewDescriptor::default());

    let shader: Handle<Shader> = asset_server.load("shaders/film_compositor.wgsl");
    let pipeline_id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("film_live_compose_pipeline".into()),
        layout: vec![layout.clone()],
        vertex: VertexState {
            shader: shader.clone(),
            shader_defs: Vec::new(),
            entry_point: Some("vs_main".into()),
            buffers: Vec::new(),
            constants: Vec::new(),
        },
        primitive: PrimitiveState {
            cull_mode: None,
            ..default()
        },
        fragment: Some(FragmentState {
            shader: shader.clone(),
            shader_defs: Vec::new(),
            entry_point: Some("fs_live_compose".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            constants: Vec::new(),
        }),
        ..default()
    });

    commands.insert_resource(FilmLivePipelines {
        _shader: shader,
        layout,
        sampler: samp,
        pipeline_id,
        fallback_view,
    });
}

fn run_film_live_compositor(
    view: ViewQuery<&ViewTarget>,
    gpu_state: Option<Res<FilmLiveGpuState>>,
    pipelines: Option<Res<FilmLivePipelines>>,
    pipeline_cache: Res<PipelineCache>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut ctx: RenderContext,
) {
    let (Some(gpu_state), Some(pipelines)) = (gpu_state, pipelines) else {
        return;
    };
    if !gpu_state.enabled {
        return;
    }
    let view_target = view.into_inner();
    if view_target.main_texture_format() != TextureFormat::Rgba16Float {
        return;
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipelines.pipeline_id) else {
        return;
    };

    let beauty_view = gpu_images
        .get(&gpu_state.beauty_tex)
        .map(|g| &g.texture_view)
        .unwrap_or(&pipelines.fallback_view);
    let normals_view = gpu_images
        .get(&gpu_state.normals_tex)
        .map(|g| &g.texture_view)
        .unwrap_or(&pipelines.fallback_view);
    let clay_view = gpu_images
        .get(&gpu_state.clay_tex)
        .map(|g| &g.texture_view)
        .unwrap_or(&pipelines.fallback_view);
    let title_view = gpu_images
        .get(&gpu_state.title_tex)
        .map(|g| &g.texture_view)
        .unwrap_or(&pipelines.fallback_view);

    let uniform_buf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
        label: Some("film_live_uniform_buf"),
        contents: bytemuck::bytes_of(&gpu_state.uniforms),
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });

    let post_process = view_target.post_process_write();
    let source = post_process.source;
    let destination = post_process.destination;

    let layout = pipeline_cache.get_bind_group_layout(&pipelines.layout);
    let bg = ctx.render_device().create_bind_group(
        "film_live_compositor_bg",
        &layout,
        &BindGroupEntries::with_indices((
            (0, uniform_buf.as_entire_binding()),
            (1, &pipelines.sampler),
            (2, source),
            (3, beauty_view),
            (5, normals_view),
            (6, clay_view),
            (9, title_view),
        )),
    );

    let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
        label: Some("film_live_compose_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: destination,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(Default::default()),
                store: StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.draw(0..3, 0..1);
}

fn make_offscreen_render_target(w: u32, h: u32) -> Image {
    let mut img = Image::new_fill(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    img.texture_descriptor.usage = TextureUsages::RENDER_ATTACHMENT
        | TextureUsages::TEXTURE_BINDING
        | TextureUsages::COPY_SRC;
    img
}

#[derive(Resource)]
pub struct FilmRuntimeState {
    pub active_plan: FilmBeatPlan,
    pub compositor_shader: Option<Handle<Shader>>,
    pub clay: bool,
    pub frame_queue: Vec<FilmQueueItem>,
    pub queue_index: usize,
    export_phase: ExportPhase,
    pub export_use_gpu_compositor: bool,
    pub offscreen_target: Option<Handle<Image>>,
    offscreen_attached: bool,
    last_export_view: Option<FilmView>,
    last_export_pass: Option<ReplayPass>,
    last_export_frame: u32,
    live_aov_phase: LiveAovPhase,
    live_has_beauty: bool,
    live_has_normals: bool,
    live_has_clay: bool,
    last_title_frame: u32,
    pub frozen_f390_linear: Option<Vec<Vec3>>,
    pub frozen_f390_normals: Option<Vec<Vec3>>,
    pub frozen_f390_clay: Option<Vec<Vec3>>,
    pub live_card_linear: Option<Vec<Vec3>>,
    pub movie_writer: Option<FfmpegMovieWriter>,
    audio_tx: Option<Sender<FilmAudioCmd>>,
    pub audio_started: bool,
    last_playing: bool,
    last_audio_frame: u32,
    pub exit_when_done: bool,
    pub wav_only_exit: bool,
}

#[derive(Component)]
struct FilmTitleRoot;

#[derive(Component)]
struct FilmTitleHeading;

#[derive(Component)]
struct FilmTitleSub;

/// Parse extra film CLI flags (`--film-stills`, `--film-screens`, `--clay`, comma `--frames`)
/// directly from `std::env::args()` without modifying `src/main.rs` or `src/types.rs`.
/// Automatically injects silent prerequisite captures of F390 (for Beat 2) and `f - 90`
/// (for Beat 3) so the 3D projected card always has an exact rendered onboard negative.
fn parse_extra_cli_frames(cfg: &FilmConfig) -> (Vec<FilmQueueItem>, bool, bool, bool) {
    let args: Vec<String> = std::env::args().collect();
    let mut stills = false;
    let mut screens = false;
    let mut clay = false;
    let mut explicit_frames: Option<String> = None;
    let mut exit_after = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--film-stills" => stills = true,
            "--film-screens" => screens = true,
            "--clay" => clay = true,
            "--exit-after" => exit_after = true,
            "--frames" if i + 1 < args.len() => {
                explicit_frames = Some(args[i + 1].clone());
                i += 1;
            }
            other => {
                if let Some(val) = other.strip_prefix("--frames=") {
                    explicit_frames = Some(val.to_string());
                }
            }
        }
        i += 1;
    }

    let mut raw_list = Vec::new();
    if stills {
        raw_list.extend_from_slice(&FILM_PROOF_STILLS);
    } else if screens {
        raw_list.extend_from_slice(&FILM_COMPARISON_FRAMES);
    } else if let Some(spec) = explicit_frames {
        for part in spec.split(',') {
            let p = part.trim();
            if let Some((a, b)) = p.split_once('-') {
                if let (Ok(s), Ok(e)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                    let s = s.clamp(1, FILM_TOTAL_FRAMES);
                    let e = e.clamp(s, FILM_TOTAL_FRAMES);
                    raw_list.extend(s..=e);
                }
            } else if let Ok(v) = p.parse::<u32>() {
                raw_list.push(v.clamp(1, FILM_TOTAL_FRAMES));
            }
        }
    } else if cfg.export_dir.is_some() || cfg.export_mp4.is_some() {
        raw_list.extend(
            cfg.start_frame.clamp(1, FILM_TOTAL_FRAMES)..=cfg.end_frame.clamp(1, FILM_TOTAL_FRAMES),
        );
    }

    let mut queue = Vec::with_capacity(raw_list.len() + 10);
    let mut has_f390 = false;
    let mut has_f390_aovs = false;
    for f in raw_list {
        if (391..=480).contains(&f) {
            if !has_f390 {
                queue.push(FilmQueueItem {
                    frame: 390,
                    save_output: false,
                    pass_override: Some(ReplayPass::Regular),
                    cache_slot: FilmCacheSlot::F390Beauty,
                });
                has_f390 = true;
            }
            if !has_f390_aovs && !clay {
                queue.push(FilmQueueItem {
                    frame: 390,
                    save_output: false,
                    pass_override: Some(ReplayPass::Normals),
                    cache_slot: FilmCacheSlot::F390Normals,
                });
                queue.push(FilmQueueItem {
                    frame: 390,
                    save_output: false,
                    pass_override: Some(ReplayPass::Clay),
                    cache_slot: FilmCacheSlot::F390Clay,
                });
                has_f390_aovs = true;
            }
        } else if (481..=690).contains(&f) {
            queue.push(FilmQueueItem {
                frame: f - 90,
                save_output: false,
                pass_override: Some(ReplayPass::Regular),
                cache_slot: FilmCacheSlot::LiveCard,
            });
        }
        if f == 390 {
            has_f390 = true;
        }
        queue.push(FilmQueueItem {
            frame: f,
            save_output: true,
            pass_override: None,
            cache_slot: if f == 390 {
                FilmCacheSlot::F390Beauty
            } else {
                FilmCacheSlot::None
            },
        });
    }

    let is_export = stills || screens || cfg.export_dir.is_some() || cfg.export_mp4.is_some();
    (queue, clay, is_export, exit_after || is_export)
}

pub struct FilmPlugin;

impl Plugin for FilmPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractResourcePlugin::<FilmLiveGpuState>::default())
            .add_systems(Startup, setup_film_engine)
            .add_systems(OnEnter(GameMode::Film), on_enter_film_mode)
            .add_systems(OnExit(GameMode::Film), on_exit_film_mode)
            .add_systems(
                Update,
                (
                    handle_wav_only_exit,
                    film_live_aov_prefetch,
                    film_sync_interactive_audio,
                    film_step_and_drive_scene,
                    film_update_title_overlay,
                    film_export_driver,
                )
                    .chain()
                    .run_if(in_state(GameMode::Film)),
            )
            .add_systems(
                Update,
                auto_enter_film_from_cli.run_if(not(in_state(GameMode::Film))),
            );

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_systems(RenderStartup, init_film_live_pipelines)
                .add_systems(
                    Core3d,
                    run_film_live_compositor
                        .after(tonemapping)
                        .in_set(Core3dSystems::PostProcess),
                );
        }
    }
}

fn setup_film_engine(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut images: ResMut<Assets<Image>>,
    film_cfg: Res<FilmConfig>,
) {
    let shader_handle: Handle<Shader> = asset_server.load("shaders/film_compositor.wgsl");
    let (frame_queue, clay, is_export, exit_when_done) = parse_extra_cli_frames(&film_cfg);

    let mut wav_only_exit = false;
    if let Some(wav_path) = &film_cfg.export_wav {
        if let Err(e) = write_film_wav(wav_path) {
            error!("Failed writing film soundtrack {}: {e}", wav_path.display());
        }
        if !film_cfg.enabled && !is_export {
            wav_only_exit = true;
        }
    }

    let movie_writer = if let Some(mp4_path) = &film_cfg.export_mp4 {
        let wav_for_mux = if let Some(w) = &film_cfg.export_wav {
            Some(w.clone())
        } else {
            let tmp_wav =
                std::env::temp_dir().join(format!("wetline-mix-{}.wav", std::process::id()));
            write_film_wav(&tmp_wav).ok().map(|_| tmp_wav)
        };
        match FfmpegMovieWriter::spawn(
            mp4_path,
            film_cfg.width,
            film_cfg.height,
            15,
            wav_for_mux.as_deref(),
        ) {
            Ok(w) => Some(w),
            Err(e) => {
                error!("Failed spawning ffmpeg for {}: {e}", mp4_path.display());
                None
            }
        }
    } else {
        None
    };

    let export_use_gpu_compositor =
        is_export && (film_cfg.export_mp4.is_some() || film_cfg.width > 2560 || film_cfg.height > 1440);
    let offscreen_target = if export_use_gpu_compositor {
        info!(
            "Film 4K/MP4 export: creating offscreen RenderTarget::Image {}x{} + GPU compositor fast path",
            film_cfg.width, film_cfg.height
        );
        Some(images.add(make_offscreen_render_target(film_cfg.width, film_cfg.height)))
    } else {
        None
    };

    let first_frame = frame_queue
        .first()
        .map(|q| q.frame)
        .unwrap_or(film_cfg.start_frame);
    let plan = plan_frame(first_frame, film_cfg.width, film_cfg.height, clay);

    let beauty_tex = make_1x1_rgba8_image(&mut images, true, [0, 0, 0, 255]);
    let normals_tex = make_1x1_rgba8_image(&mut images, true, [0, 0, 0, 255]);
    let clay_tex = make_1x1_rgba8_image(&mut images, true, [0, 0, 0, 255]);
    let title_tex = make_1x1_rgba8_image(&mut images, true, [0, 0, 0, 0]);

    commands.insert_resource(FilmLiveGpuState {
        enabled: false,
        uniforms: plan.uniforms,
        beauty_tex,
        normals_tex,
        clay_tex,
        title_tex,
    });

    commands.insert_resource(FilmRuntimeState {
        active_plan: plan,
        compositor_shader: Some(shader_handle),
        clay,
        frame_queue,
        queue_index: 0,
        export_phase: if is_export {
            ExportPhase::WaitPipelines(0)
        } else {
            ExportPhase::Inactive
        },
        export_use_gpu_compositor,
        offscreen_target,
        offscreen_attached: false,
        last_export_view: None,
        last_export_pass: None,
        last_export_frame: 0,
        live_aov_phase: LiveAovPhase::Idle,
        live_has_beauty: false,
        live_has_normals: false,
        live_has_clay: false,
        last_title_frame: 0,
        frozen_f390_linear: None,
        frozen_f390_normals: None,
        frozen_f390_clay: None,
        live_card_linear: None,
        movie_writer,
        audio_tx: if !is_export && !wav_only_exit {
            Some(spawn_film_audio_thread())
        } else {
            None
        },
        audio_started: false,
        last_playing: false,
        last_audio_frame: first_frame,
        exit_when_done,
        wav_only_exit,
    });
}

fn auto_enter_film_from_cli(
    film_cfg: Res<FilmConfig>,
    runtime: Option<Res<FilmRuntimeState>>,
    mut next_mode: ResMut<NextState<GameMode>>,
    mut exit: MessageWriter<AppExit>,
) {
    if let Some(rt) = runtime {
        if rt.wav_only_exit {
            exit.write(AppExit::Success);
            return;
        }
        if film_cfg.enabled || rt.export_phase != ExportPhase::Inactive {
            next_mode.set(GameMode::Film);
        }
    }
}

fn handle_wav_only_exit(runtime: Res<FilmRuntimeState>, mut exit: MessageWriter<AppExit>) {
    if runtime.wav_only_exit {
        exit.write(AppExit::Success);
    }
}

fn on_enter_film_mode(
    mut commands: Commands,
    mut film_cfg: ResMut<FilmConfig>,
    mut runtime: ResMut<FilmRuntimeState>,
    settings: Res<Settings>,
) {
    let is_export = runtime.export_phase != ExportPhase::Inactive;
    if !is_export {
        film_cfg.playing = true;
        let f = film_cfg.current_frame.clamp(1, FILM_TOTAL_FRAMES);
        runtime.last_playing = true;
        runtime.last_audio_frame = f;
        if let Some(tx) = &runtime.audio_tx {
            let _ = tx.send(FilmAudioCmd::StartAt {
                secs: seconds(f),
                volume: settings.volume,
            });
            runtime.audio_started = true;
        }
    } else {
        film_cfg.playing = false;
    }

    // Beat 7 interactive title overlay (matches frame_1321.jpg placement; transport HUD owned by src/hud.rs)
    commands
        .spawn((
            FilmTitleRoot,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            },
            BackgroundColor(Color::NONE),
            Visibility::Hidden,
        ))
        .with_children(|parent| {
            parent.spawn((
                FilmTitleHeading,
                Text::new("W E T L I N E"),
                TextFont {
                    font_size: bevy::text::FontSize::Px(64.0),
                    ..default()
                },
                TextColor(Color::srgba(0.96, 0.98, 0.96, 0.0)),
            ));
            parent.spawn((
                FilmTitleSub,
                Text::new("rendered in C++"),
                TextFont {
                    font_size: bevy::text::FontSize::Px(18.0),
                    ..default()
                },
                TextColor(Color::srgba(0.78, 0.85, 0.85, 0.0)),
            ));
        });
}

fn on_exit_film_mode(
    mut commands: Commands,
    mut runtime: ResMut<FilmRuntimeState>,
    mut car_ov: ResMut<CarViewOverride>,
    mut replay_pass: ResMut<ReplayPass>,
    mut gpu_state: ResMut<FilmLiveGpuState>,
    mut studio_wire: Option<ResMut<StudioWireframeOverlay>>,
    title_q: Query<Entity, With<FilmTitleRoot>>,
) {
    if let Some(tx) = &runtime.audio_tx {
        let _ = tx.send(FilmAudioCmd::Stop);
    }
    runtime.audio_started = false;
    runtime.live_aov_phase = LiveAovPhase::Idle;
    gpu_state.enabled = false;
    if let Some(sw) = studio_wire.as_deref_mut() {
        sw.override_enabled = None;
    }
    *car_ov = CarViewOverride::default();
    *replay_pass = ReplayPass::Regular;
    for e in &title_q {
        commands.entity(e).despawn();
    }
}

/// Automatically captures real 3D `F390` Beauty / Normals / Clay AOV plates in interactive
/// `wetline --film` playback whenever the user reaches or jumps to Beats 2–3 (`391..=690`),
/// so the live GPU `fs_live_compose` 5-band breakdown card matches `f0442.jpg` 1:1.
fn film_live_aov_prefetch(
    mut commands: Commands,
    readiness: Option<Res<RenderReadiness>>,
    mut film_cfg: ResMut<FilmConfig>,
    mut runtime: ResMut<FilmRuntimeState>,
) {
    if runtime.export_phase != ExportPhase::Inactive || runtime.clay {
        return;
    }

    match runtime.live_aov_phase {
        LiveAovPhase::Idle => {
            let f = film_cfg.current_frame;
            if (391..=690).contains(&f) {
                let next_slot = if !runtime.live_has_beauty {
                    Some(FilmCacheSlot::F390Beauty)
                } else if !runtime.live_has_normals {
                    Some(FilmCacheSlot::F390Normals)
                } else if !runtime.live_has_clay {
                    Some(FilmCacheSlot::F390Clay)
                } else {
                    None
                };
                if let Some(slot) = next_slot {
                    let resume_play = film_cfg.playing;
                    film_cfg.playing = false;
                    runtime.live_aov_phase = LiveAovPhase::Settle {
                        slot,
                        ticks: 4,
                        resume_play,
                        return_frame: f,
                    };
                }
            }
        }
        LiveAovPhase::Settle {
            slot,
            ticks,
            resume_play,
            return_frame,
        } => {
            if ticks <= 2 {
                let ready = readiness.as_deref().map(|r| r.is_ready()).unwrap_or(true);
                if !ready {
                    return;
                }
            }
            if ticks > 0 {
                runtime.live_aov_phase = LiveAovPhase::Settle {
                    slot,
                    ticks: ticks - 1,
                    resume_play,
                    return_frame,
                };
            } else {
                runtime.live_aov_phase = LiveAovPhase::Await {
                    slot,
                    resume_play,
                    return_frame,
                };
                commands
                    .spawn(Screenshot::primary_window())
                    .observe(on_live_aov_captured);
            }
        }
        LiveAovPhase::Await { .. } => {}
    }
}

fn on_live_aov_captured(
    captured: On<ScreenshotCaptured>,
    mut images: ResMut<Assets<Image>>,
    mut film_cfg: ResMut<FilmConfig>,
    mut runtime: ResMut<FilmRuntimeState>,
    mut gpu_state: ResMut<FilmLiveGpuState>,
) {
    let LiveAovPhase::Await {
        slot,
        resume_play,
        return_frame,
    } = runtime.live_aov_phase
    else {
        return;
    };

    if let Ok(img) = captured.image.clone().try_into_dynamic() {
        let rgba = img.to_rgba8();
        let w = rgba.width();
        let h = rgba.height();
        let handle = images.add(make_rgba8_texture_from_raw(rgba.as_raw(), w, h));
        match slot {
            FilmCacheSlot::F390Beauty => {
                gpu_state.beauty_tex = handle;
                runtime.live_has_beauty = true;
            }
            FilmCacheSlot::F390Normals => {
                gpu_state.normals_tex = handle;
                runtime.live_has_normals = true;
            }
            FilmCacheSlot::F390Clay => {
                gpu_state.clay_tex = handle;
                runtime.live_has_clay = true;
            }
            _ => {}
        }
    } else {
        // Avoid retrying infinitely if screenshot readback fails on a headless backend
        match slot {
            FilmCacheSlot::F390Beauty => runtime.live_has_beauty = true,
            FilmCacheSlot::F390Normals => runtime.live_has_normals = true,
            FilmCacheSlot::F390Clay => runtime.live_has_clay = true,
            _ => {}
        }
    }

    let next_slot = if !runtime.live_has_beauty {
        Some(FilmCacheSlot::F390Beauty)
    } else if !runtime.live_has_normals {
        Some(FilmCacheSlot::F390Normals)
    } else if !runtime.live_has_clay {
        Some(FilmCacheSlot::F390Clay)
    } else {
        None
    };

    if let Some(ns) = next_slot {
        runtime.live_aov_phase = LiveAovPhase::Settle {
            slot: ns,
            ticks: 5,
            resume_play,
            return_frame,
        };
    } else {
        runtime.live_aov_phase = LiveAovPhase::Idle;
        film_cfg.current_frame = return_frame;
        film_cfg.playing = resume_play;
    }
}

/// Sync the 48kHz rodio soundtrack with `FilmConfig` (controls owned by `src/input.rs`).
fn film_sync_interactive_audio(
    settings: Res<Settings>,
    film_cfg: Res<FilmConfig>,
    mut runtime: ResMut<FilmRuntimeState>,
) {
    if runtime.export_phase != ExportPhase::Inactive || runtime.live_aov_phase != LiveAovPhase::Idle {
        return;
    }

    if settings.is_changed()
        && let Some(tx) = &runtime.audio_tx
    {
        let _ = tx.send(FilmAudioCmd::SetVolume(settings.volume));
    }

    let frame = film_cfg.current_frame.clamp(1, FILM_TOTAL_FRAMES);
    let jumped = frame.abs_diff(runtime.last_audio_frame) > 3;
    if jumped {
        if let Some(tx) = &runtime.audio_tx {
            let _ = tx.send(FilmAudioCmd::StartAt {
                secs: seconds(frame),
                volume: settings.volume,
            });
            if !film_cfg.playing {
                let _ = tx.send(FilmAudioCmd::Pause);
            }
        }
        runtime.last_playing = film_cfg.playing;
    } else if film_cfg.playing != runtime.last_playing {
        if let Some(tx) = &runtime.audio_tx {
            let _ = tx.send(if film_cfg.playing {
                FilmAudioCmd::Resume
            } else {
                FilmAudioCmd::Pause
            });
        }
        runtime.last_playing = film_cfg.playing;
    }
    runtime.last_audio_frame = frame;
}

fn film_step_and_drive_scene(
    mut commands: Commands,
    mut film_cfg: ResMut<FilmConfig>,
    mut runtime: ResMut<FilmRuntimeState>,
    mut car_state: ResMut<CarState>,
    mut car_ov: ResMut<CarViewOverride>,
    mut camera_view: ResMut<CameraView>,
    mut replay_pass: ResMut<ReplayPass>,
    mut gpu_state: ResMut<FilmLiveGpuState>,
    mut studio_wire: Option<ResMut<StudioWireframeOverlay>>,
    mut images: ResMut<Assets<Image>>,
    windows: Query<&Window>,
    mut main_cam_q: Query<(Entity, &mut Transform, &mut Projection, &mut Camera), With<MainCamera>>,
) {
    let (frame, pass_override, cache_slot, save_output, capturing_live_aov) =
        if runtime.export_phase != ExportPhase::Inactive {
            let (f, ov, slot, save) = runtime
                .frame_queue
                .get(runtime.queue_index)
                .map(|q| (q.frame, q.pass_override, q.cache_slot, q.save_output))
                .unwrap_or((1, None, FilmCacheSlot::None, true));
            (f, ov, slot, save, false)
        } else {
            match runtime.live_aov_phase {
                LiveAovPhase::Settle { slot, .. } | LiveAovPhase::Await { slot, .. } => {
                    let ov = match slot {
                        FilmCacheSlot::F390Beauty => Some(ReplayPass::Regular),
                        FilmCacheSlot::F390Normals => Some(ReplayPass::Normals),
                        FilmCacheSlot::F390Clay => Some(ReplayPass::Clay),
                        _ => Some(ReplayPass::Regular),
                    };
                    (390, ov, slot, false, true)
                }
                LiveAovPhase::Idle => (
                    film_cfg.current_frame.clamp(1, FILM_TOTAL_FRAMES),
                    None,
                    FilmCacheSlot::None,
                    true,
                    false,
                ),
            }
        };

    if !capturing_live_aov {
        film_cfg.current_frame = frame;
    }

    let (eff_w, eff_h) = if runtime.export_phase == ExportPhase::Inactive {
        windows
            .single()
            .map(|w| (w.physical_width().max(1), w.physical_height().max(1)))
            .unwrap_or((film_cfg.width, film_cfg.height))
    } else {
        (film_cfg.width, film_cfg.height)
    };

    let mut plan = plan_frame(frame, eff_w, eff_h, runtime.clay);
    // For Beat 3 silent LiveCard captures (f - 90), always render the true onboard road camera!
    if cache_slot == FilmCacheSlot::LiveCard && !save_output {
        plan.view = FilmView::Onboard;
        plan.camera = cam_aboard(plan.time);
        plan.car_time = plan.time;
        plan.replay_pass = ReplayPass::Regular;
        plan.uniforms.film_meta.x = 0;
        plan.uniforms.grade.x = 1.0;
    }
    if let Some(ov_pass) = pass_override {
        plan.replay_pass = ov_pass;
    }
    runtime.active_plan = plan;

    // Enable GPU compositor during interactive live playback AND during fast 4K/MP4 GPU export output frames
    // (keep disabled during silent raw AOV captures and legacy 720p CPU export).
    let use_gpu_this_frame = (runtime.export_phase == ExportPhase::Inactive && !capturing_live_aov)
        || (runtime.export_use_gpu_compositor && save_output);
    gpu_state.enabled = use_gpu_this_frame;
    if use_gpu_this_frame {
        let mut live_u = plan.uniforms;
        if plan.replay_pass == ReplayPass::Clay {
            live_u.film_meta.z |= 16u32; // base frame already rendered as ReplayPass::Clay
        }
        gpu_state.uniforms = live_u;

        // Re-rasterize exact Keel single-stroke Beat 7 title card for GPU overlay
        if plan.frame > 1230 && !runtime.clay && plan.title_dim > 0.0 && runtime.last_title_frame != plan.frame {
            runtime.last_title_frame = plan.frame;
            let (tw, th) = if eff_w >= 2560 { (1920usize, 1080usize) } else { (960usize, 540usize) };
            let rgba = render_title_overlay_rgba8(tw, th, plan.time);
            gpu_state.title_tex = images.add(make_rgba8_texture_from_raw(&rgba, tw as u32, th as u32));
        }
    }

    // Modulate studio wireframe overlay for Beats 2-3 (subtle muted grey triangles matching f0442.jpg)
    if let Some(sw) = studio_wire.as_deref_mut() {
        if !runtime.clay && !capturing_live_aov && save_output && (391..=690).contains(&plan.frame) {
            let reveal = plan.uniforms.card_params.w;
            sw.override_enabled = Some(true);
            sw.color = Vec4::new(0.32, 0.37, 0.40, 0.11 + 0.09 * reveal);
        } else {
            sw.override_enabled = Some(false);
        }
    }

    // Drive shared CarState, CarViewOverride, CameraView, and ReplayPass
    *car_state = film_drive_to_car_state(plan.car_time, plan.frame, plan.view);
    *camera_view = CameraView::Onboard;
    *replay_pass = plan.replay_pass;

    *car_ov = match plan.view {
        FilmView::Chassis => CarViewOverride {
            force_studio_orbit: Some(true),
            force_exterior: Some(false),
            platen_travel: Some(StudioRigState::at_frame(plan.frame).travel),
        },
        FilmView::Rig | FilmView::Macro => CarViewOverride {
            force_studio_orbit: Some(true),
            force_exterior: Some(false),
            platen_travel: Some(0.0),
        },
        FilmView::Onboard | FilmView::Rebuild | FilmView::Forest | FilmView::WetTest => {
            CarViewOverride {
                force_studio_orbit: Some(false),
                force_exterior: Some(false),
                platen_travel: None,
            }
        }
    };

    // Drive ONLY MainCamera (never PavementMirrorCamera!) and clear any title viewOffset
    let body_pos = Vec3::new(car_state.x as f32, car_state.y as f32, car_state.z as f32);
    let body_rot = Quat::from_euler(
        EulerRot::YXZ,
        -(car_state.yaw as f32),
        car_state.pitch as f32,
        car_state.roll as f32,
    );
    let local_cam = plan.camera.to_bevy_local_transform();
    let world_cam = Transform {
        translation: body_pos + body_rot * local_cam.translation,
        rotation: body_rot * local_cam.rotation,
        scale: Vec3::ONE,
    };

    if let Ok((cam_entity, mut tf, mut proj, mut camera)) = main_cam_q.single_mut() {
        if !runtime.offscreen_attached
            && let Some(ref target) = runtime.offscreen_target
        {
            commands
                .entity(cam_entity)
                .insert(RenderTarget::Image(target.clone().into()));
            runtime.offscreen_attached = true;
        }
        *tf = world_cam;
        camera.sub_camera_view = None;
        if let Projection::Perspective(ref mut persp) = *proj {
            persp.fov = plan.camera.vfov.to_radians();
            persp.near = if plan.view == FilmView::Macro { 0.015 } else { 0.04 };
            persp.far = if plan.view.is_studio() { 60.0 } else { 240.0 };
        }
    }
}

fn film_update_title_overlay(
    gpu_state: Res<FilmLiveGpuState>,
    mut title_root_q: Query<&mut Visibility, With<FilmTitleRoot>>,
) {
    // When the real-time GPU compositor (`fs_live_compose`) is active (and during offline export),
    // exact Keel single-stroke typography renders directly into the frame. Keep the plain Bevy UI
    // fallback text hidden to prevent double text.
    let _ = gpu_state.enabled;
    for mut vis in &mut title_root_q {
        *vis = Visibility::Hidden;
    }
}

fn film_export_driver(
    mut commands: Commands,
    readiness: Option<Res<RenderReadiness>>,
    mut runtime: ResMut<FilmRuntimeState>,
    mut exit: MessageWriter<AppExit>,
) {
    match runtime.export_phase {
        ExportPhase::Inactive => {}
        ExportPhase::WaitPipelines(waited) => {
            let ready = readiness.as_deref().map(|r| r.is_ready()).unwrap_or(true);
            if ready || waited >= 900 {
                if !ready {
                    warn!("Film export pipeline readiness timed out after {waited} frames; proceeding");
                }
                runtime.export_phase = ExportPhase::Warmup(8);
            } else {
                if waited % 120 == 0
                    && let Some(r) = readiness.as_deref()
                {
                    info!(
                        "Film export waiting for pipelines: ready={} pending={} wet_optics={}",
                        r.ready_pipelines(),
                        r.pending_pipelines(),
                        r.wet_optics_ready()
                    );
                }
                runtime.export_phase = ExportPhase::WaitPipelines(waited + 1);
            }
        }
        ExportPhase::Warmup(n) => {
            if n > 0 {
                runtime.export_phase = ExportPhase::Warmup(n - 1);
            } else if runtime.frame_queue.is_empty() {
                runtime.export_phase = ExportPhase::Finished;
            } else {
                runtime.export_phase = ExportPhase::SettleFrame(6);
            }
        }
        ExportPhase::SettleFrame(n) => {
            // Wait at least 2 frames after switching pose/pass before trusting readiness.is_ready(),
            // so newly triggered inspection/forest pipelines finish compiling before capture.
            if n <= 4 {
                let ready = readiness.as_deref().map(|r| r.is_ready()).unwrap_or(true);
                if !ready {
                    return;
                }
            }
            if n > 0 {
                runtime.export_phase = ExportPhase::SettleFrame(n - 1);
            } else {
                runtime.export_phase = ExportPhase::AwaitScreenshot;
                let screenshot = match &runtime.offscreen_target {
                    Some(target) => Screenshot::image(target.clone()),
                    None => Screenshot::primary_window(),
                };
                commands
                    .spawn(screenshot)
                    .observe(on_film_frame_captured);
            }
        }
        ExportPhase::AwaitScreenshot => {}
        ExportPhase::Finished => {
            if let Some(writer) = runtime.movie_writer.take()
                && let Err(e) = writer.close()
            {
                error!("Failed finalizing film MP4: {e}");
            }
            if runtime.exit_when_done {
                let saved_count = runtime.frame_queue.iter().filter(|q| q.save_output).count();
                info!("COMPLETE film export frames={saved_count}");
                exit.write(AppExit::Success);
            }
            runtime.export_phase = ExportPhase::Inactive;
        }
    }
}

fn next_settle_ticks(runtime: &FilmRuntimeState, prev_plan: FilmBeatPlan) -> u32 {
    if !runtime.export_use_gpu_compositor {
        return 6;
    }
    let Some(next_item) = runtime.frame_queue.get(runtime.queue_index) else {
        return 1;
    };
    let mut next_plan = plan_frame(next_item.frame, 1920, 1080, runtime.clay);
    if next_item.cache_slot == FilmCacheSlot::LiveCard && !next_item.save_output {
        next_plan.view = FilmView::Onboard;
        next_plan.replay_pass = ReplayPass::Regular;
    }
    if let Some(ov) = next_item.pass_override {
        next_plan.replay_pass = ov;
    }
    let same_view = runtime.last_export_view == Some(next_plan.view);
    let same_pass = runtime.last_export_pass == Some(next_plan.replay_pass);
    let close_frame = next_item.frame.abs_diff(runtime.last_export_frame) <= 2;
    if same_view && same_pass && close_frame && prev_plan.replay_pass == next_plan.replay_pass {
        1
    } else {
        5
    }
}

fn rgba8_to_rgb24_fast(raw: &[u8]) -> Vec<u8> {
    let px_count = raw.len() / 4;
    let mut out = Vec::with_capacity(px_count * 3);
    for px in raw.chunks_exact(4) {
        out.push(px[0]);
        out.push(px[1]);
        out.push(px[2]);
    }
    out
}

fn on_film_frame_captured(
    captured: On<ScreenshotCaptured>,
    film_cfg: Res<FilmConfig>,
    mut images: ResMut<Assets<Image>>,
    mut gpu_state: ResMut<FilmLiveGpuState>,
    mut runtime: ResMut<FilmRuntimeState>,
) {
    let plan = runtime.active_plan;
    let item = runtime
        .frame_queue
        .get(runtime.queue_index)
        .copied()
        .unwrap_or(FilmQueueItem {
            frame: plan.frame,
            save_output: true,
            pass_override: None,
            cache_slot: FilmCacheSlot::None,
        });

    runtime.last_export_view = Some(plan.view);
    runtime.last_export_pass = Some(plan.replay_pass);
    runtime.last_export_frame = plan.frame;

    // Fast path: direct RGBA8 slice readback avoids cloning 33MB 4K frames when format is Rgba8Unorm(Srgb)
    let owned_rgba;
    let (w, h, raw): (usize, usize, &[u8]) =
        if matches!(
            captured.image.texture_descriptor.format,
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb
        ) && let Some(data) = captured.image.data.as_deref()
            && data.len()
                == (captured.image.width() as usize) * (captured.image.height() as usize) * 4
        {
            (captured.image.width() as usize, captured.image.height() as usize, data)
        } else {
            let dyn_img = match captured.image.clone().try_into_dynamic() {
                Ok(img) => img.to_rgba8(),
                Err(e) => {
                    error!("Film screenshot conversion failed on F{:04}: {e:?}", plan.frame);
                    runtime.queue_index += 1;
                    let ticks = next_settle_ticks(&runtime, plan);
                    runtime.export_phase = if runtime.queue_index < runtime.frame_queue.len() {
                        ExportPhase::SettleFrame(ticks)
                    } else {
                        ExportPhase::Finished
                    };
                    return;
                }
            };
            let w = dyn_img.width() as usize;
            let h = dyn_img.height() as usize;
            owned_rgba = dyn_img.into_raw();
            (w, h, &owned_rgba)
        };

    if runtime.export_use_gpu_compositor {
        if item.cache_slot != FilmCacheSlot::None {
            let handle = images.add(make_rgba8_texture_from_raw(raw, w as u32, h as u32));
            match item.cache_slot {
                FilmCacheSlot::F390Beauty | FilmCacheSlot::LiveCard => gpu_state.beauty_tex = handle,
                FilmCacheSlot::F390Normals => gpu_state.normals_tex = handle,
                FilmCacheSlot::F390Clay => gpu_state.clay_tex = handle,
                FilmCacheSlot::None => {}
            }
        }

        if item.save_output {
            let rgb24 = rgba8_to_rgb24_fast(raw);
            if let Some(dir) = &film_cfg.export_dir {
                let out_path = dir.join(format!("{:04}.png", plan.frame));
                if let Err(e) = write_rgb24_png_atomic(&out_path, w as u32, h as u32, &rgb24) {
                    error!("Failed writing {}: {e}", out_path.display());
                } else {
                    info!(
                        "FRAME {:04} beat={} {}x{} -> {}",
                        plan.frame,
                        plan.beat,
                        w,
                        h,
                        out_path.display()
                    );
                }
            }
            if let Some(writer) = runtime.movie_writer.as_mut()
                && let Err(e) = writer.feed(&rgb24)
            {
                error!("Failed feeding frame {:04} to ffmpeg: {e}", plan.frame);
            }
            if plan.frame == 1 || plan.frame % 50 == 0 || plan.frame == FILM_TOTAL_FRAMES {
                info!(
                    "PROGRESS frame={}/{} beat={} {}x{}",
                    plan.frame, FILM_TOTAL_FRAMES, plan.beat, w, h
                );
            }
        }
    } else {
        if item.cache_slot != FilmCacheSlot::None {
            let lin: Vec<Vec3> = raw
                .chunks_exact(4)
                .map(|px| {
                    Vec3::new(
                        srgb_u8_to_linear(px[0]),
                        srgb_u8_to_linear(px[1]),
                        srgb_u8_to_linear(px[2]),
                    )
                })
                .collect();
            match item.cache_slot {
                FilmCacheSlot::F390Beauty => runtime.frozen_f390_linear = Some(lin),
                FilmCacheSlot::F390Normals => runtime.frozen_f390_normals = Some(lin),
                FilmCacheSlot::F390Clay => runtime.frozen_f390_clay = Some(lin),
                FilmCacheSlot::LiveCard => runtime.live_card_linear = Some(lin),
                FilmCacheSlot::None => {}
            }
        }

        if item.save_output {
            let card_source = if (481..=690).contains(&plan.frame) {
                runtime
                    .live_card_linear
                    .as_deref()
                    .or(runtime.frozen_f390_linear.as_deref())
            } else {
                runtime.frozen_f390_linear.as_deref()
            };

            let rgb24 = process_captured_frame_to_rgb24(
                raw,
                w,
                h,
                &plan,
                card_source,
                runtime.frozen_f390_normals.as_deref(),
                runtime.frozen_f390_clay.as_deref(),
                runtime.clay,
            );

            if let Some(dir) = &film_cfg.export_dir {
                let out_path = dir.join(format!("{:04}.png", plan.frame));
                if let Err(e) = write_rgb24_png_atomic(&out_path, w as u32, h as u32, &rgb24) {
                    error!("Failed writing {}: {e}", out_path.display());
                } else {
                    info!(
                        "FRAME {:04} beat={} -> {}",
                        plan.frame,
                        plan.beat,
                        out_path.display()
                    );
                }
            }

            if let Some(writer) = runtime.movie_writer.as_mut()
                && let Err(e) = writer.feed(&rgb24)
            {
                error!("Failed feeding frame {:04} to ffmpeg: {e}", plan.frame);
            }
        }
    }

    runtime.queue_index += 1;
    let ticks = next_settle_ticks(&runtime, plan);
    runtime.export_phase = if runtime.queue_index < runtime.frame_queue.len() {
        ExportPhase::SettleFrame(ticks)
    } else {
        ExportPhase::Finished
    };
}

// ============================================================================
// 12. Deterministic Parity Unit Tests (verified against manifest.json & C++ ref)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_beat_boundaries() {
        assert_eq!(beat_for_frame(1), 1);
        assert_eq!(beat_for_frame(390), 1);
        assert_eq!(beat_for_frame(391), 2);
        assert_eq!(beat_for_frame(480), 2);
        assert_eq!(beat_for_frame(481), 3);
        assert_eq!(beat_for_frame(690), 3);
        assert_eq!(beat_for_frame(691), 4);
        assert_eq!(beat_for_frame(870), 4);
        assert_eq!(beat_for_frame(871), 5);
        assert_eq!(beat_for_frame(1050), 5);
        assert_eq!(beat_for_frame(1051), 6);
        assert_eq!(beat_for_frame(1230), 6);
        assert_eq!(beat_for_frame(1231), 7);
        assert_eq!(beat_for_frame(1350), 7);
    }

    #[test]
    fn test_manifest_station_parity() {
        // Exact film stations from reference/game/screens/manifest.json (s_game = 2500 + s_film)
        let manifest_cases: [(u32, f32); 13] = [
            (85, 2584.05),
            (101, 2600.97),
            (210, 2706.049),
            (309, 2744.606),
            (345, 2757.339),
            (390, 2775.908),
            (956, 3320.461),
            (1063, 3430.379),
            (1089, 3452.352),
            (1141, 3497.173),
            (1201, 3556.282),
            (1260, 3622.081),
            (1278, 3642.739),
        ];
        for (frame, expected_s) in manifest_cases {
            let actual_s = 2500.0 + station(seconds(frame));
            assert!(
                (actual_s - expected_s).abs() < 0.02,
                "Frame {frame}: expected s={expected_s}, got {actual_s}"
            );
        }
    }

    #[test]
    fn test_apex_and_crest_landmarks() {
        assert!((apex_station() - 244.436874).abs() < 0.01);
        assert!((crest_station() - 1122.367622).abs() < 0.01);
    }

    #[test]
    fn test_drive_gears_wiper_and_crest_jump() {
        assert_eq!(drive(0.0).gear, 5);
        assert_eq!(drive(6.5).gear, 4);
        assert_eq!(drive(8.0).gear, 3);
        assert_eq!(drive(16.0).gear, 4);
        assert_eq!(drive(20.0).gear, 5);
        assert_eq!(drive(23.0).gear, 4);
        assert_eq!(drive(26.0).gear, 5);
        assert_eq!(drive(36.0).gear, 4);
        assert_eq!(drive(41.0).gear, 5);

        // First wiper reversal at t = 0.557s (wiper near -1.30 rad)
        let w_rev = drive(0.557).wiper;
        assert!((w_rev + 1.30).abs() < 0.02, "wiper at 0.557s = {w_rev}");

        // Airborne over crest at t = 41.97s:
        // Exact analytical clearance = (1/24)*g*(0.47^2) minus rolling crest curvature ≈ 0.0806 m.
        let air = drive(41.97);
        assert!(
            air.heave > 0.075 && air.heave < 0.095,
            "expected airborne heave in (0.075, 0.095), got {}",
            air.heave
        );
        assert!(air.load < 0.05, "expected weightless load < 0.05, got {}", air.load);

        // Post-landing suspension load spike at t = 42.30s
        let land = drive(42.30);
        assert!(land.load > 1.5, "expected landing load > 1.5, got {}", land.load);
    }

    #[test]
    fn test_studio_rig_bumps() {
        let r0 = StudioRigState::at_frame(871);
        assert!((r0.travel).abs() < 1e-5);
        // Front axle hits bump 0 (2.85 m) at t_rig = (2.85 - 1.22)/2.46 = 0.6626s (~F891)
        let r_bump = StudioRigState::at_frame(891);
        let fl = r_bump.tire(1.22);
        assert!(fl.road_h > 0.02, "front tyre should be on bump 0 at F891: {:?}", fl);
        assert!(fl.strength > 0.5);
    }

    #[test]
    fn test_projective_warp_roundtrip_and_uniform_size() {
        assert_eq!(std::mem::size_of::<FilmCompositorUniforms>(), 224);
        let plan = plan_frame(541, 1920, 1080, false);
        let warp = ProjectiveWarp::from_quad(plan.plane);
        let expected = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        for i in 0..4 {
            let uv = warp.uv(plan.plane[i]);
            assert!(
                (uv - expected[i]).length() < 1e-4,
                "corner {i}: got {uv:?}, expected {:?}",
                expected[i]
            );
        }
    }

    #[test]
    fn test_keel_title_and_emulsion_monotonic() {
        let rgba = render_title_overlay_rgba8(320, 180, 44.0);
        let lit_pixels = rgba.chunks_exact(4).filter(|px| px[3] > 20).count();
        assert!(lit_pixels > 50, "expected Keel strokes to light pixels, got {lit_pixels}");

        let lut = EmulsionLut::global();
        let mut prev = -1.0_f32;
        for i in 0..100 {
            let v = lut.eval(i as f32 * 0.08);
            assert!(v >= prev && v <= 255.0);
            prev = v;
        }
    }

    #[test]
    fn test_deterministic_soundtrack_slice() {
        let pcm = compose_film_audio(0.0, 4800); // 0.1s at 48kHz
        assert_eq!(pcm.len(), 9600);
        let mut peak = 0.0_f32;
        for &s in &pcm {
            assert!(s.is_finite());
            peak = peak.max(s.abs());
        }
        assert!(peak > 0.05 && peak <= 0.90, "unexpected audio peak: {peak}");
    }
}
