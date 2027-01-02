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
use bevy::core_pipeline::prepass::ViewPrepassTextures;
use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy::core_pipeline::tonemapping::tonemapping;
use bevy::image::{ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{
    sampler, texture_2d, texture_2d_multisampled, uniform_buffer,
};
use bevy::render::render_resource::{
    AddressMode, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    BlendComponent, BlendFactor, BlendOperation, BlendState, BufferInitDescriptor, BufferUsages,
    CachedRenderPipelineId, ColorTargetState, ColorWrites, Extent3d, FilterMode, FragmentState,
    LoadOp, MipmapFilterMode, Operations, PipelineCache, PrimitiveState,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType, StoreOp, Texture,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, VertexState,
};
use bevy::render::renderer::{RenderContext, RenderDevice, ViewQuery};
use bevy::render::texture::GpuImage;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::render::view::{Msaa, ViewDepthStencilTexture, ViewTarget};
use bevy::render::{RenderApp, RenderStartup};
use bytemuck::{Pod, Zeroable};
use half::f16;

use crate::car::CarViewOverride;
use crate::post_and_passes::{
    FilmAovMode, FilmRenderOverride, MainCamera, RenderReadiness, StudioWireframeOverlay,
    WetOpticsSettings,
};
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
pub fn film_drive_to_car_state(t: f32, rig_time: f32, view: FilmView) -> CarState {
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
        let rig = StudioRigState::at_rig_time(rig_time);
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
    pub rig_time: f32,
    pub view: FilmView,
    pub camera: FilmCamera,
    pub replay_pass: ReplayPass,
    pub aov_mode: FilmAovMode,
    pub studio: f32,
    pub overcast: f32,
    pub exposure: f32,
    pub fade: f32,
    pub wipe: f32,
    pub glass_cyan: f32,
    pub ground_water: f32,
    pub title_dim: f32,
    pub instantaneous: bool,
    pub plane: [Vec3; 4],
    pub mount_uv: Vec2,
    pub uniforms: FilmCompositorUniforms,
}

/// Compute the complete 1:1 beat, camera, pass, card geometry, and shader uniforms for frame `1..=1350`.
pub fn plan_frame(frame: u32, width: u32, height: u32, clay: bool) -> FilmBeatPlan {
    let f = frame.clamp(1, FILM_TOTAL_FRAMES);
    plan_frame_at_time(f, seconds(f), width, height, clay)
}

/// Compute `FilmBeatPlan` for frame `1..=1350` evaluated at shutter-subframe timestamp `t_eval`.
pub fn plan_frame_at_time(
    frame: u32,
    t_eval: f32,
    width: u32,
    height: u32,
    clay: bool,
) -> FilmBeatPlan {
    let f = frame.clamp(1, FILM_TOTAL_FRAMES);
    let beat = beat_for_frame(f);
    let t = t_eval;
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
    let rig_time = if f >= 871 { (t - 29.0).max(-1.0) } else { -1.0 };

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

    let (view, camera, replay_pass, aov_mode) = if f <= 390 || f >= 1111 {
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
        } else {
            ReplayPass::Regular
        };
        let aov = if clay {
            FilmAovMode::SelectiveClayBeat4
        } else {
            FilmAovMode::None
        };
        (FilmView::Onboard, cam_aboard(t), pass, aov)
    } else if f <= 690 {
        mode = 1;
        studio = 1.0;
        overcast = 1.0 - ease(13.0, 15.33, t);
        let freeze = f <= 480;
        let plate_frame = if freeze { 390 } else { f - 90 };
        car_time = if freeze {
            seconds(390)
        } else {
            (t - 3.0).max(0.0)
        };
        if !clay && t < 16.0 {
            flags |= 2u32; // card_passes (5-band sweep)
        }
        let outside = cam_rig(t + 1.0 / 150.0);
        let inside = cam_aboard(seconds(plate_frame) + 0.5 * ROAD_SHUTTER);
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
        let aov = if clay {
            FilmAovMode::SelectiveClayBeat4
        } else {
            FilmAovMode::None
        };
        (FilmView::Rig, cam_rig(t), pass, aov)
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
        let (pass, aov) = if clay || wipe <= 0.001 {
            (ReplayPass::Orbit, FilmAovMode::SelectiveClayBeat4)
        } else {
            (ReplayPass::Orbit, FilmAovMode::None)
        };
        (FilmView::Macro, cam, pass, aov)
    } else if f <= 1050 {
        mode = 3;
        studio = 1.0;
        let aov = if clay {
            FilmAovMode::SelectiveClayBeat4
        } else {
            FilmAovMode::SelectiveClayBeat5
        };
        (FilmView::Chassis, cam_chassis(t), ReplayPass::Orbit, aov)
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
        let view = if cover >= 0.999 {
            FilmView::Onboard
        } else {
            FilmView::Rebuild
        };
        let (pass, aov) = if clay {
            (ReplayPass::Regular, FilmAovMode::SelectiveClayBeat4)
        } else if t < 35.75 {
            (ReplayPass::Regular, FilmAovMode::WireframeLattice)
        } else if cover < 0.999 {
            (ReplayPass::Regular, FilmAovMode::SelectiveClayBeat5)
        } else if paint <= 0.001 {
            (ReplayPass::Regular, FilmAovMode::SelectiveClayBeat4)
        } else {
            (ReplayPass::Regular, FilmAovMode::None)
        };
        (view, cam, pass, aov)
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
        rig_time,
        view,
        camera,
        replay_pass,
        aov_mode,
        studio,
        overcast,
        exposure: 1.0,
        fade,
        wipe,
        glass_cyan,
        ground_water,
        title_dim,
        instantaneous: false,
        plane,
        mount_uv,
        uniforms,
    }
}

// ============================================================================
// 6b. Exact 297 Survey Inspection Plates (`reference/src/film_survey.hpp`)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct SurveyPlate {
    pub view: FilmView,
    pub time: f32,
    pub eye: [f32; 3],
    pub aim: [f32; 3],
    pub vfov: f32,
    pub instantaneous: bool,
    pub bracket_of: u16,
    pub material_gain: f32,
}

pub const SURVEY_PLATES: [SurveyPlate; 297] = [
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-3.6, 3.7, 1.4], aim: [-6.71, 9.49, 0.5], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-8.1, 6.95, 1.28], aim: [-9.12, 8.49, 0.93], vfov: 36.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [0.65, 2.35, 1.24], aim: [4.80, 6.88, 2.08], vfov: 56.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [1.72, 2.61, 0.77], aim: [3.55, 4.26, 0.09], vfov: 32.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [1.52, 11.68, 1.24], aim: [2.61, 14.49, 1.07], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 9.06667, eye: [-0.78, 0.43, 1.85], aim: [1.52, 6.07, -0.09], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 1159.0 / 30.0, eye: [-0.309, -0.101, 1.105], aim: [-0.344, 0.276, 0.847], vfov: 54.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 340.0 / 30.0, eye: [-0.309, -0.101, 1.105], aim: [-0.344, 0.276, 0.847], vfov: 54.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 251.0 / 30.0, eye: [-0.309, -0.101, 1.105], aim: [-0.344, 0.276, 0.847], vfov: 54.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.12, 0.168, 1.225], aim: [-0.342, -0.295, 1.192], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.344, 0.206, 0.84], aim: [-0.344, -0.052, 0.648], vfov: 53.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.188, 0.018, 0.637], aim: [0.532, 0.073, 0.298], vfov: 42.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.425, -0.083, 0.546], aim: [0.013, 0.081, 0.49], vfov: 52.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.31, -0.240, 1.185], aim: [0.078, -0.589, 1.315], vfov: 38.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.435, 1.915, 0.251], aim: [-0.537, 1.218, 0.382], vfov: 50.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.108, 0.093, 0.965], aim: [-0.188, 0.275, 0.89], vfov: 32.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.102, -0.229, 0.864], aim: [0.23, 0.488, 0.733], vfov: 36.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.025, -2.08, 0.31], aim: [0.514, -1.22, 0.42], vfov: 45.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.344, 0.377, 0.588], aim: [-0.356, 0.595, 0.33], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.28, 0.052, 1.184], aim: [-0.627, 0.221, 1.38], vfov: 36.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [1.51, 2.08, 1.38], aim: [5.71, 2.45, 2.62], vfov: 56.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [1.86, 7.56, 2.14], aim: [-4.39, 8.43, 2.31], vfov: 54.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [-2.43, 5.96, 1.12], aim: [-4.69, 4.33, 0.33], vfov: 41.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [2.05, 3.18, 0.86], aim: [2.67, 4.60, 0.57], vfov: 52.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-3.58, 15.89, 1.05], aim: [-3.25, 13.93, 0.65], vfov: 37.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.38, -1.07, 1.21], aim: [3.74, 0.55, -0.33], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.61, 3.46, 0.81], aim: [4.48, 3.98, 0.21], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.54, 3.42, 0.69], aim: [3.32, 3.81, 0.184], vfov: 41.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-2.54, 7.42, 0.75], aim: [-2.93, 8.11, 0.605], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.33, 2.12, 0.41], aim: [-0.508, 1.204, 0.49], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.205, -2.098, 0.393], aim: [0.49, -1.19, 0.468], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-1.31, 1.068, 0.345], aim: [-0.748, 1.194, 0.313], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.548, 1.086, 0.442], aim: [-0.716, 1.132, 0.352], vfov: 43.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-0.968, 1.81, 0.154], aim: [-0.747, 1.252, 0.226], vfov: 55.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.655, 1.298, 0.475], aim: [-0.7185, 1.249, 0.454], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.635, 0.126, 0.714], aim: [-0.412, -0.086, 0.606], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.912, -0.21, 0.297], aim: [-0.592, -0.218, 0.307], vfov: 44.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.324, 0.167, 1.064], aim: [-0.356, -0.148, 0.916], vfov: 55.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.555, 0.046, 1.073], aim: [-0.45, -0.152, 0.944], vfov: 54.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.905, 0.35, 1.053], aim: [-0.62, -0.235, 0.89], vfov: 43.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.279, 0.041, 1.074], aim: [0.341, 0.754, 0.84], vfov: 22.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.301, 0.385, 0.435], aim: [-0.358, 0.685, 0.363], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.296, 0.147, 0.505], aim: [0.52, 0.30, 0.345], vfov: 33.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 2.8, eye: [0.012, -0.075, 0.881], aim: [0.713, 0.13, 0.528], vfov: 51.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 9.06667, eye: [1.87, 0.47, 0.195], aim: [1.23, 0.94, -0.135], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-3.94808, 9.9046, 1.17362], aim: [-4.40368, 10.5175, 0.73378], vfov: 27.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [-3.849, 1.857, 0.081], aim: [-4.55, 1.653, -0.268], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [2.277646, 4.262975, 0.706820], aim: [2.524533, 4.560387, 0.659268], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [2.228813, 4.283024, 0.055061], aim: [2.523605, 4.594439, -0.182444], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [1.655, 16.69, 1.552], aim: [2.65, 14.55, 0.666], vfov: 42.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-2.237251, 12.273773, 1.013998], aim: [-3.199884, 13.916186, 0.658596], vfov: 27.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 7.666667, eye: [-1.233381, 3.824237, 1.427198], aim: [-2.362323, 5.503326, 1.104206], vfov: 27.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 7.666667, eye: [-1.989530, 7.365610, 1.593520], aim: [-2.380888, 5.590264, 1.108289], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [3.34, 2.22, 2.27], aim: [5.71, 2.45, 3.13], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [24.61, 4.62, 2.17], aim: [27.22, 4.13, 2.83], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-2.56, 7.67, 2.62], aim: [-4.19, 8.47, 2.59], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.45, 5.63, 1.42], aim: [4.77, 6.82, 1.30], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [5.42, 6.89, 1.18], aim: [5.54, 7.35, 1.135], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-33.5455, 10.1336, 1.393], aim: [-34.02, 8.988, 1.236], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.66, 8.38, 2.56], aim: [3.258, 8.535, 1.846], vfov: 33.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.2, 6.66, 0.145], aim: [2.613, 6.52, 0.003], vfov: 27.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.835, 3.580, 0.955], aim: [3.798, 3.873, 0.582], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.880, 3.630, 0.818], aim: [3.076, 3.448, 0.429], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.998, 3.635, 0.495], aim: [4.331, 3.859, 0.262], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.062, 3.731, 0.488], aim: [4.413, 3.87, 0.303], vfov: 32.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.12, 4.32, 0.393], aim: [4.348, 4.45, 0.086], vfov: 32.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.85183, 3.59514, 0.26622], aim: [3.678, 3.582, 0.014], vfov: 23.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.67983, 3.76714, 0.26622], aim: [3.660, 3.584, 0.014], vfov: 16.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.604, 0.367, 0.698], aim: [-0.482, 0.527, 0.82], vfov: 36.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.135, 0.234, 0.445], aim: [0.062, 0.459, 0.614], vfov: 38.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.269, 0.480, 0.945], aim: [-0.174, 0.306, 0.867], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-1.037, 0.124, 0.808], aim: [-0.58, -0.067, 0.822], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.850, -0.016, 1.148], aim: [-0.490, -0.236, 1.047], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.398, 0.001, 1.034], aim: [-0.442, -0.122, 0.98], vfov: 42.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.623, 0.288, 0.48], aim: [-0.593, 0.549, 0.55], vfov: 30.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.641, -0.601, 0.299], aim: [-0.563, -0.407, 0.243], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.344, 0.188, 0.871], aim: [-0.344, -0.090, 0.754], vfov: 62.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.689, -0.142, 0.451], aim: [-0.594, -0.227, 0.374], vfov: 45.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.324, 0.127, 0.258], aim: [-0.344, 0.001, 0.247], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 2.8, eye: [0.11, 0.096, 0.893], aim: [0.743, -0.016, 0.549], vfov: 54.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [0.30, 1.16, 0.942], aim: [0.075, 0.891, 0.898], vfov: 23.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.417, eye: [-0.416, 1.30, 1.485], aim: [-0.248, 0.742, 1.021], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [0.837, 1.783, 1.078], aim: [0.619, 1.52, 0.815], vfov: 33.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.451, 0.84, 0.448], aim: [-0.464, 1.068, 0.27], vfov: 56.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.7185, -1.371, 0.413], aim: [0.7185, -1.353, 0.362], vfov: 69.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 870.0 / 30.0, eye: [-1.348, -2.704, 0.431], aim: [-0.797, -1.819, -0.004], vfov: 45.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 886.0 / 30.0, eye: [-1.62, 1.525, 0.355], aim: [-0.872, 1.22, 0.098], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-1.62, 1.525, 0.355], aim: [-0.872, 1.22, 0.098], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 894.0 / 30.0, eye: [-1.62, 1.525, 0.355], aim: [-0.872, 1.22, 0.098], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.6178751, 10.0724945, 0.4895698], aim: [3.1327200, 9.3186646, -0.3690388], vfov: 56.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.5581007, 0.2362061, 0.4351336], aim: [3.1932430, 0.9402771, -0.2782049], vfov: 60.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-2.670469, 7.933936, 0.7481336], aim: [-2.915569, 8.073955, 0.5673097], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.010, 0.500, 0.535], aim: [0.061, 0.431, 0.731], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.021, -0.116, 1.034], aim: [-0.226, -0.231, 1.111], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.672, -0.380, 0.227], aim: [-0.568, -0.410, 0.235], vfov: 59.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.926, 0.174, 0.566], aim: [0.694, 0.130, 0.518], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 2.8, eye: [0.0, -0.742, 0.835], aim: [0.0, -1.508, 0.8], vfov: 77.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.113, -0.244, 1.259], aim: [0.027, -0.554, 1.267], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.564, 0.968, 0.263], aim: [-0.548, 1.117, 0.286], vfov: 44.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.998, 1.298, 0.443], aim: [-0.80357, 1.37710, 0.36624], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.705750, -1.361, 0.420740], aim: [0.705750, -1.356, 0.353740], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.731250, -1.361, 0.420740], aim: [0.731250, -1.356, 0.353740], vfov: 47.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.624500, -1.369, 0.205740], aim: [0.687500, -1.365, 0.262740], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.548, 0.975, -0.013], aim: [2.274, 0.894, -0.034], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.859, 10.012, 0.902], aim: [2.878, 9.02, -0.316], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.72165656, 0.34594989, -0.37753892], aim: [3.65764213, 9.26350975, -0.47576708], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 9.06667, eye: [1.682, 0.856, -0.038], aim: [1.462, 1.032, -0.204], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 9.06667, eye: [1.617, 0.224, -0.077], aim: [1.461, 0.505, -0.191], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-4.1151695, 10.3697624, 1.1506478], aim: [-4.4605465, 10.5615263, 1.0193876], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-2.9560394, 7.9146957, 0.6972467], aim: [-2.9079881, 8.0850601, 0.5939029], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [-4.326, 4.693, 0.980], aim: [-4.700, 4.817, 0.839], vfov: 40.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [-5.117, 5.209, 1.179], aim: [-4.775, 4.910, 0.804], vfov: 36.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [-4.41386, 4.74991, 1.18525], aim: [-4.73325, 4.85475, 0.93270], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [4.3290, 1.3635, 2.4565], aim: [4.7426, 1.8267, 3.1100], vfov: 19.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [25.2163, 3.4468, 2.5563], aim: [25.8635, 3.0844, 2.6340], vfov: 24.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-3.7076, 8.9025, 1.9601], aim: [-4.0014, 8.7380, 2.2362], vfov: 17.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-10.657936, 6.7954974, -0.40451491], aim: [-11.135139, 6.4518819, -0.58310968], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.36912, 6.68, 0.0616912], aim: [2.59368, 6.61421, -0.0573088], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.40276, 6.12670, 0.00591], aim: [2.59977, 6.00043, -0.11309], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.50315, 6.43055, 0.0695556], aim: [2.70016, 6.30428, -0.0494444], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.409, 6.687, -0.063], aim: [2.594, 6.621, -0.145], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.025, 3.338, 0.560], aim: [3.160, 3.420, 0.420], vfov: 25.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.236, 3.513, 0.461], aim: [3.151, 3.414, 0.430], vfov: 21.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.171, 3.662, 0.278], aim: [4.321, 3.748, 0.264], vfov: 32.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.16, 2.496, 0.32], aim: [4.311, 2.568, 0.201], vfov: 46.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.169, 2.439, 0.450], aim: [4.288, 2.572, 0.246], vfov: 37.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.255, 4.131, 0.275], aim: [4.412, 4.028, 0.25], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.33643, 4.11542, 0.371894], aim: [4.47176, 4.07495, 0.290556], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.04755, 4.60497, 0.0205432], aim: [4.10027, 4.45508, -0.0158144], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.0585, 4.611, 0.027], aim: [4.128, 4.464, -0.01], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.584, 3.688, 0.145], aim: [3.641, 3.609, 0.043], vfov: 22.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.061, 0.064, 0.841], aim: [0.061, 0.394, 0.755], vfov: 37.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.354, 0.138, 0.960], aim: [-0.494, 0.277, 0.867], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.331, 0.154, 0.951], aim: [-0.196, 0.268, 0.871], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.429, 0.444, 0.942], aim: [-0.501, 0.310, 0.860], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.015, 0.356, 0.563], aim: [-0.226, 0.177, 0.532], vfov: 45.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.268, 0.115, 1.110], aim: [-0.335, -0.140, 1.118], vfov: 22.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.480, 0.669, 0.495], aim: [-0.612, 0.639, 0.545], vfov: 30.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.557, 0.693, 0.452], aim: [-0.635, 0.704, 0.545], vfov: 57.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.139, 0.396, 0.550], aim: [-0.035, 0.488, 0.620], vfov: 36.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.775, -0.459, 0.917], aim: [-0.658, -0.600, 0.894], vfov: 44.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.644, -0.015, 0.654], aim: [-0.491, -0.120, 0.569], vfov: 46.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.048, 0.030, 0.656], aim: [-0.199, -0.120, 0.570], vfov: 42.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 2.8, eye: [0.53, 0.334, 0.807], aim: [0.757, 0.407, 0.699], vfov: 38.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 2.8, eye: [0.494, 0.403, 0.321], aim: [0.744, 0.402, 0.269], vfov: 46.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 2.8, eye: [0.474, -0.307, 0.542], aim: [0.727, -0.468, 0.578], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.088, 0.087, 0.444], aim: [0.425, 0.451, 0.484], vfov: 65.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.332, 0.343, 0.390], aim: [0.538, 0.324, 0.345], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.344, 0.793, 0.342], aim: [0.541, 0.470, 0.414], vfov: 63.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.461, 0.473, 0.458], aim: [0.607, 0.603, 0.523], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [0.876, 1.673, 0.622], aim: [0.725, 1.538, 0.768], vfov: 24.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [-0.583138, 0.617551, 1.156418], aim: [-0.547459, 0.754545, 1.014107], vfov: 17.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-0.820, 1.866, 0.229], aim: [-0.740, 1.515, 0.269], vfov: 32.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 886.0 / 30.0, eye: [-1.120, 1.311, 0.093], aim: [-0.823, 1.220, 0.055], vfov: 24.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-1.120, 1.311, 0.093], aim: [-0.823, 1.220, 0.055], vfov: 24.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 894.0 / 30.0, eye: [-1.120, 1.311, 0.093], aim: [-0.823, 1.220, 0.055], vfov: 24.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 870.0 / 30.0, eye: [-0.809, -2.397, 0.007], aim: [-0.740, -1.957, -0.062], vfov: 40.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 1049.0 / 30.0, eye: [-0.809, 2.397, 0.007], aim: [-0.740, 1.957, -0.062], vfov: 40.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-1.303, 1.347, -0.061], aim: [-0.980, 1.220, -0.089], vfov: 33.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-0.322, 1.242, 0.011], aim: [-0.409, 1.239, -0.110], vfov: 54.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 870.0 / 30.0, eye: [-0.994, -2.559, 0.205], aim: [-0.740, -2.16, -0.109], vfov: 38.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 870.0 / 30.0, eye: [-2.331, -2.263, 0.619], aim: [-0.772, -2.307, -0.058], vfov: 38.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 878.0 / 30.0, eye: [-2.331, -2.263, 0.619], aim: [-0.772, -2.307, -0.058], vfov: 38.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 870.0 / 30.0, eye: [-15.8, 0.0, 10.6], aim: [0.0, 0.0, 0.0], vfov: 57.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 960.0 / 30.0, eye: [-15.8, 0.0, 10.6], aim: [0.0, 0.0, 0.0], vfov: 57.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 1049.0 / 30.0, eye: [-15.8, 0.0, 10.6], aim: [0.0, 0.0, 0.0], vfov: 57.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.594, 0.624, 0.899], aim: [-0.6613, 0.7544, 0.8293], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.223, 0.675, 0.455], aim: [-0.223, 0.617, 0.566], vfov: 57.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.43, -0.08, 0.54], aim: [3.115, 0.93, -0.17], vfov: 48., instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.480, 0.669, 0.495], aim: [-0.612, 0.639, 0.545], vfov: 30.0, instantaneous: false, bracket_of: 138, material_gain: 128. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.557, 0.693, 0.452], aim: [-0.635, 0.704, 0.545], vfov: 57.0, instantaneous: false, bracket_of: 139, material_gain: 64. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.223, 0.675, 0.455], aim: [-0.223, 0.617, 0.566], vfov: 57.0, instantaneous: false, bracket_of: 168, material_gain: 96. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.135, 0.234, 0.445], aim: [0.062, 0.459, 0.614], vfov: 38.0, instantaneous: false, bracket_of: 70, material_gain: 32. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.010, 0.500, 0.535], aim: [0.061, 0.431, 0.731], vfov: 49.0, instantaneous: false, bracket_of: 93, material_gain: 64. },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [4.3290, 1.3635, 2.4565], aim: [4.7426, 1.8267, 3.1100], vfov: 19.0, instantaneous: false, bracket_of: 114, material_gain: 16. },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.61, 1.16, 0.107], aim: [2.274, 0.894, -0.034], vfov: 29., instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.766, 0.616, -0.176], aim: [3.72, 0.96, -0.378], vfov: 58., instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 9.06667, eye: [1.530, 0.883, -0.128], aim: [1.562, 1.051, -0.217], vfov: 25., instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-2.8064532, 8.0443726, 0.63436347], aim: [-2.9072528, 8.0817699, 0.58001995], vfov: 19., instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-2.9282651, 7.9709692, 0.52984852], aim: [-2.9062591, 8.0822086, 0.57910854], vfov: 20., instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [1.8273641, 13.258838, 1.2312868], aim: [2.6467378, 14.454772, 1.0419719], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [2.8214631, 13.717211, 1.1339495], aim: [2.7107378, 14.454772, 1.0419719], vfov: 46.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [4.817, 2.481, 0.711], aim: [5.708, 2.452, 0.219], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [25.98, 4.39, 1.38], aim: [27.155, 4.122, 0.942], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [23.5, 7.44, 8.2], aim: [26.88, 8.947, 9.75], vfov: 45.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-3.70, 13.67, 3.15], aim: [-5.984, 13.663, 3.48], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-10.40, 10.06, -0.165], aim: [-11.52, 10.85, -0.61], vfov: 40.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-33.12, 9.94, 0.433], aim: [-33.72, 8.85, -0.046], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.642, 7.778, 1.410], aim: [4.840, 6.910, 1.290], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-33.988, 7.972, 1.130], aim: [-33.790, 8.840, 1.015], vfov: 33.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.57, 9.18, 1.64], aim: [3.25, 8.57, 2.04], vfov: 18.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-10.842527, 6.9734726, -0.56839997], aim: [-11.155882, 6.4714036, -0.5836525], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.48, 6.590, 0.024], aim: [2.597, 6.618, -0.074], vfov: 24.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.078, 3.407, 0.474], aim: [3.143, 3.437, 0.420], vfov: 25.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.295, 2.259, 0.360], aim: [4.312, 2.566, 0.230], vfov: 37.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.141, 3.696, 0.324], aim: [4.330, 3.741, 0.254], vfov: 23.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.133, 4.482, 0.134], aim: [4.246, 4.398, 0.014], vfov: 25.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.240, 3.790, 0.415], aim: [4.410, 3.864, 0.328], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.607, 3.582, 0.062], aim: [3.622, 3.616, 0.047], vfov: 24.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.621, 3.674, 0.083], aim: [3.654, 3.607, 0.036], vfov: 36.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.035, 0.217, 0.714], aim: [0.044, 0.380, 0.709], vfov: 40.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.122, 0.215, 0.831], aim: [0.066, 0.398, 0.797], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 251.0 / 30.0, eye: [-0.222, 0.208, 1.112], aim: [-0.156, 0.233, 0.916], vfov: 41.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.178, 0.460, 1.024], aim: [-0.180, 0.282, 0.890], vfov: 42.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.701, 0.349, 0.295], aim: [-0.492, 0.465, 0.306], vfov: 63.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.678, 0.095, 0.394], aim: [-0.463, 0.183, 0.506], vfov: 52.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.575, 0.414, 0.536], aim: [-0.595, 0.534, 0.543], vfov: 32.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.667, -0.160, 0.569], aim: [-0.552, -0.224, 0.462], vfov: 55.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.021, -0.160, 0.569], aim: [-0.136, -0.224, 0.462], vfov: 55.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.967, -0.648, 0.302], aim: [0.680, -0.620, 0.223], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.966, 0.677, 0.312], aim: [0.685, 0.755, 0.222], vfov: 30.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.418, 0.828, 1.003], aim: [0.463, 0.762, 0.839], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.25, 0.810, 1.06], aim: [0.336, 0.758, 0.843], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.356, 0.424, 0.322], aim: [-0.387, 0.531, 0.21], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.09, 0.551, 0.407], aim: [-0.222, 0.704, 0.416], vfov: 50.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.117, 0.660, 0.369], aim: [-0.202, 0.697, 0.361], vfov: 43.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.268, 0.665, 0.317], aim: [-0.366, 0.75, 0.368], vfov: 48.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.403, 0.661, 0.303], aim: [-0.492, 0.75, 0.368], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.469, -0.065, 0.824], aim: [0.027, 0.048, 0.507], vfov: 46.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.216, 0.020, 0.542], aim: [0.022, 0.086, 0.397], vfov: 31.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.219, -0.313, 0.561], aim: [0.040, -0.144, 0.382], vfov: 56.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.401, -0.319, 0.600], aim: [0.040, -0.508, 0.299], vfov: 58.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.270, -1.376, 0.769], aim: [0.331, -1.214, 0.354], vfov: 64.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.629, 0.255, 0.698], aim: [0.121, 0.281, 0.312], vfov: 57.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.465, 0.902, 0.421], aim: [0.035, 0.762, 0.293], vfov: 30.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.251, 0.641, 0.255], aim: [-0.289, 0.792, 0.327], vfov: 38.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [0.245, 1.584, 0.765], aim: [0.245, 1.65495, 0.82411], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [-0.645851, 0.724861, 1.043752], aim: [-0.600454, 0.741456, 1.021463], vfov: 23.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [-0.595036, 0.811535, 0.978029], aim: [-0.574438, 0.746918, 1.016738], vfov: 19.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.157, -1.202, 0.051], aim: [0.392, -1.22, 0.224], vfov: 61.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 987.0 / 30.0, eye: [0.387, -1.708, 0.434], aim: [0.478, -1.363, 0.376], vfov: 46.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 991.0 / 30.0, eye: [0.387, -1.708, 0.434], aim: [0.478, -1.363, 0.376], vfov: 46.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.450, -1.355, 0.301], aim: [0.642, -1.295, 0.305], vfov: 45.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.715500, -1.077078, 0.417422], aim: [0.718500, -1.100636, 0.398848], vfov: 69.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.541, -1.449, 0.400], aim: [0.659, -1.352, 0.337], vfov: 45.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-0.447, 0.999, -0.041], aim: [-0.450, 1.221, -0.122], vfov: 40.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-0.190, 1.950, 0.130], aim: [-0.270, 1.290, -0.083], vfov: 39.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 870.0 / 30.0, eye: [-1.624, -2.820, 0.387], aim: [-1.137, -2.299, -0.144], vfov: 42.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [3.34, 2.22, 2.27], aim: [5.71, 2.45, 3.13], vfov: 35.0, instantaneous: false, bracket_of: 54, material_gain: 16. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.324, 0.127, 0.258], aim: [-0.344, 0.001, 0.247], vfov: 39.0, instantaneous: false, bracket_of: 79, material_gain: 24. },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.451, 0.84, 0.448], aim: [-0.464, 1.068, 0.27], vfov: 56.0, instantaneous: false, bracket_of: 84, material_gain: 16. },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [-0.564, 0.968, 0.263], aim: [-0.548, 1.117, 0.286], vfov: 44.0, instantaneous: false, bracket_of: 99, material_gain: 16. },
    SurveyPlate { view: FilmView::Onboard, time: 2.8, eye: [0.494, 0.403, 0.321], aim: [0.744, 0.402, 0.269], vfov: 46.0, instantaneous: false, bracket_of: 145, material_gain: 48. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.461, 0.473, 0.458], aim: [0.607, 0.603, 0.523], vfov: 35.0, instantaneous: false, bracket_of: 150, material_gain: 48. },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [0.245, 1.584, 0.765], aim: [0.245, 1.65495, 0.82411], vfov: 28.0, instantaneous: false, bracket_of: 227, material_gain: 16. },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.715500, -1.077078, 0.417422], aim: [0.718500, -1.100636, 0.398848], vfov: 69.0, instantaneous: false, bracket_of: 234, material_gain: 16. },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [22.27, 7.06, 11.70], aim: [25.72, 8.64, 12.38], vfov: 44.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-3.97, 13.95, 3.34], aim: [-6.02, 13.49, 3.99], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-5.68, 13.65, 4.56], aim: [-6.08, 13.42, 4.32], vfov: 38.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.711, 0.555, -0.140], aim: [3.72, 1.03, -0.291], vfov: 60.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.705, 9.735, -0.141], aim: [3.654, 9.245, -0.381], vfov: 58.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.504, 6.591, 0.012], aim: [2.597, 6.578, -0.060], vfov: 37.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.334, 0.352, 0.451], aim: [-0.435, 0.508, 0.26], vfov: 53.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.506, 0.257, 0.688], aim: [0.023, 0.071, 0.514], vfov: 50.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Rig, time: 2.8, eye: [0.206, 0.341, 0.698], aim: [0.026, 0.205, 0.617], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [0.446, 1.539, 0.761], aim: [0.608, 1.544, 0.819], vfov: 49.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [4.817, 2.481, 0.711], aim: [5.708, 2.452, 0.219], vfov: 39.0, instantaneous: false, bracket_of: 183, material_gain: 24. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.701, 0.349, 0.295], aim: [-0.492, 0.465, 0.306], vfov: 63.0, instantaneous: false, bracket_of: 205, material_gain: 16. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.356, 0.424, 0.322], aim: [-0.387, 0.531, 0.21], vfov: 34.0, instantaneous: false, bracket_of: 214, material_gain: 32. },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [-0.645851, 0.724861, 1.043752], aim: [-0.600454, 0.741456, 1.021463], vfov: 23.0, instantaneous: false, bracket_of: 228, material_gain: 16. },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [-0.595036, 0.811535, 0.978029], aim: [-0.574438, 0.746918, 1.016738], vfov: 19.0, instantaneous: false, bracket_of: 229, material_gain: 32. },
    SurveyPlate { view: FilmView::Chassis, time: 890.0 / 30.0, eye: [-0.447, 0.999, -0.041], aim: [-0.450, 1.221, -0.122], vfov: 40.0, instantaneous: true, bracket_of: 236, material_gain: 32. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.334, 0.352, 0.451], aim: [-0.435, 0.508, 0.26], vfov: 53.0, instantaneous: false, bracket_of: 253, material_gain: 16. },
    SurveyPlate { view: FilmView::Onboard, time: 0.557, eye: [0.446, 1.539, 0.761], aim: [0.608, 1.544, 0.819], vfov: 49.0, instantaneous: false, bracket_of: 256, material_gain: 32. },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [4.823246, 3.296639, 2.680617], aim: [6.594487, 2.757820, 1.873757], vfov: 35.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [6.367307, 2.752427, 1.706976], aim: [6.606176, 2.718012, 1.670051], vfov: 25.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 2.8, eye: [6.676673, 2.809175, 1.720326], aim: [6.605877, 2.718017, 1.681343], vfov: 21.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.393511, 3.803579, 0.327374], aim: [3.456623, 3.770970, 0.364167], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.185988, 3.599734, 0.405218], aim: [3.238038, 3.539915, 0.377288], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.609689, 6.817931, -0.068798], aim: [2.637949, 6.694115, -0.137378], vfov: 23.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.631620, 7.192481, -0.204125], aim: [2.603360, 7.068665, -0.214285], vfov: 23.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.602, 3.599, 0.060], aim: [3.625, 3.615, 0.045], vfov: 22.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.669170, 3.649604, 0.052520], aim: [3.650, 3.610, 0.038], vfov: 22.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.357558, 3.937962, 0.322974], aim: [4.433593, 3.896142, 0.284915], vfov: 23.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [4.10, 2.09, 1.53], aim: [5.61, 2.455, 0.118], vfov: 39.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [25.757401, 3.226404, 2.624034], aim: [26.014990, 3.121485, 2.656279], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-34.005894, 8.438724, 0.987543], aim: [-34.016960, 8.727374, 0.899439], vfov: 28.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [-10.681, 7.033, -0.333], aim: [-11.061, 6.709, -0.736], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 9.06667, eye: [1.509425, 1.128791, -0.172720], aim: [1.536, 1.047, -0.232060], vfov: 26.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [0.486, 0.195, 0.845], aim: [0.406, 0.495, 0.767], vfov: 30.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.174, -0.044, 0.893], aim: [-0.2906, -0.1918, 1.0594], vfov: 18.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.456, 0.041, 0.693], aim: [-0.373, -0.028, 0.658], vfov: 37.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.357, 0.462, 0.244], aim: [-0.384, 0.527, 0.214], vfov: 30.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Chassis, time: 1029.0 / 30.0, eye: [1.086, -1.01, 0.138], aim: [0.835, -1.228, 0.075], vfov: 29.0, instantaneous: true, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 0., eye: [4.10, 2.09, 1.53], aim: [5.61, 2.455, 0.118], vfov: 39.0, instantaneous: false, bracket_of: 275, material_gain: 16. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.174, -0.044, 0.893], aim: [-0.2906, -0.1918, 1.0594], vfov: 18.0, instantaneous: false, bracket_of: 281, material_gain: 8. },
    SurveyPlate { view: FilmView::Macro, time: 2.8, eye: [-0.357, 0.462, 0.244], aim: [-0.384, 0.527, 0.214], vfov: 30.0, instantaneous: false, bracket_of: 283, material_gain: 24. },
    SurveyPlate { view: FilmView::Chassis, time: 1029.0 / 30.0, eye: [1.086, -1.01, 0.138], aim: [0.835, -1.228, 0.075], vfov: 29.0, instantaneous: true, bracket_of: 284, material_gain: 8. },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [1.924, 6.711, 0.275], aim: [2.728, 6.545, -0.025], vfov: 29.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.481, 6.630, -0.056], aim: [2.652, 6.572, -0.088], vfov: 25.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.558, 6.526, -0.103], aim: [2.657, 6.570, -0.118], vfov: 20.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.465, 6.655, -0.085], aim: [2.665, 6.598, -0.130], vfov: 20.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [2.601, 6.627, -0.133], aim: [2.654, 6.569, -0.130], vfov: 18.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.484607, 4.158819, 0.517985], aim: [3.506001, 4.144238, 0.455105], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [3.546661, 4.090675, 0.465164], aim: [3.506001, 4.144238, 0.455105], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 4.3, eye: [-34.31, 8.16, 1.113], aim: [-33.977, 8.75, 0.939], vfov: 34.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
    SurveyPlate { view: FilmView::Forest, time: 3.3, eye: [4.3221350, 3.8416562, 0.3271062], aim: [4.4251676, 3.8597248, 0.3539854], vfov: 19.0, instantaneous: false, bracket_of: 0, material_gain: 1.0 },
];

/// Build an exact `FilmBeatPlan` for survey plate `1..=297` (`reference/src/film_survey.hpp`).
pub fn plan_survey_frame(plate_idx: u32, width: u32, height: u32, clay: bool) -> FilmBeatPlan {
    let idx = plate_idx.clamp(1, SURVEY_PLATES.len() as u32);
    let a = SURVEY_PLATES[(idx - 1) as usize];
    let eye = Vec3::from_array(a.eye);
    let aim = Vec3::from_array(a.aim);
    let cam = FilmCamera {
        pos: eye,
        target: aim,
        up: VERTICAL_F,
        vfov: a.vfov,
        focus: (aim - eye).length(),
        aperture: 0.0,
        roll: 0.0,
    };
    let studio = if matches!(a.view, FilmView::Forest | FilmView::Onboard) {
        0.0
    } else {
        1.0
    };
    let overcast = 1.0 - studio;
    let mut exposure = 1.0_f32;
    if !clay && (idx == 35 || idx == 44) {
        exposure *= 2.15;
    }
    let mut grain_frame = idx;
    if a.bracket_of != 0 {
        grain_frame = a.bracket_of as u32;
        if !clay {
            exposure *= a.material_gain;
        }
    }
    if a.view == FilmView::Chassis {
        grain_frame = (a.time * 30.0 + 0.5) as u32 + 1;
    }
    let rig_time = if a.view == FilmView::Chassis {
        (a.time - 29.0).max(-1.0)
    } else {
        -1.0
    };
    let replay_pass = if studio > 0.5 {
        ReplayPass::Orbit
    } else {
        ReplayPass::Regular
    };
    let aov_mode = if clay {
        FilmAovMode::SelectiveClayBeat4
    } else if a.view == FilmView::Chassis {
        FilmAovMode::SelectiveClayBeat5
    } else {
        FilmAovMode::None
    };
    let flags = if clay { 1u32 } else { 0u32 };
    let mode = if a.view == FilmView::Chassis { 3u32 } else { 0u32 };
    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;
    let uniforms = FilmCompositorUniforms {
        res_time_exp: Vec4::new(w_f, h_f, a.time, exposure),
        film_meta: UVec4::new(mode, grain_frame, flags, 0),
        grade: Vec4::new(overcast, 1.0, 0.0, 1.0),
        ..FilmCompositorUniforms::default()
    };

    FilmBeatPlan {
        frame: grain_frame,
        beat: 0,
        time: a.time,
        car_time: a.time,
        rig_time,
        view: a.view,
        camera: cam,
        replay_pass,
        aov_mode,
        studio,
        overcast,
        exposure,
        fade: 1.0,
        wipe: 0.0,
        glass_cyan: 0.0,
        ground_water: 0.0,
        title_dim: 0.0,
        instantaneous: a.view == FilmView::Chassis && a.instantaneous,
        plane: [
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
        ],
        mount_uv: Vec2::splat(0.5),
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
        'u' => "0702105062/6760",
        's' => "665717060514546361501001",
        't' => "29213050/0757",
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
            "rendered in Rust",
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

/// Rasterize exact HDR Beat 7 Keel title lines into an `Rgba16Float` Bevy `Image`
/// (`"WETLINE"` at HDR `(2.42, 2.47, 2.43)`, `"rendered in Rust"` at `(1.50, 1.64, 1.64)`)
/// so the letters bloom naturally through Stage 2-3 `Diffusion` halation (`film_print.hpp::title`).
pub fn render_title_overlay_rgba16f(w: usize, h: usize, t: f32) -> Image {
    let mut rgb = vec![Vec3::ZERO; w * h];
    let mut cov_pix = vec![Vec3::ZERO; w * h];
    let fade = ease(42.87, 43.32, t);
    let sub_fade = ease(43.07, 43.43, t);
    let open = ease(42.8, 45.0, t);
    {
        let mut c_rgb = FilmCanvas { pix: &mut rgb, w, h };
        c_rgb.line(
            "WETLINE",
            0.466,
            0.081,
            1.367 + 0.15 * open,
            1.19,
            0.00261,
            Vec3::new(2.42, 2.47, 2.43),
            fade,
        );
        c_rgb.line(
            "rendered in Rust",
            0.568,
            0.021,
            1.016,
            0.985,
            0.00162,
            Vec3::new(1.5, 1.64, 1.64),
            sub_fade,
        );
    }
    {
        let mut c_cov = FilmCanvas { pix: &mut cov_pix, w, h };
        c_cov.line(
            "WETLINE",
            0.466,
            0.081,
            1.367 + 0.15 * open,
            1.19,
            0.00261,
            Vec3::ONE,
            fade,
        );
        c_cov.line(
            "rendered in Rust",
            0.568,
            0.021,
            1.016,
            0.985,
            0.00162,
            Vec3::ONE,
            sub_fade,
        );
    }

    let mut data = Vec::with_capacity(w * h * 8);
    for i in 0..(w * h) {
        let a = cov_pix[i].x.clamp(0.0, 1.0);
        // Unpremultiply so `mix(bg, title.rgb, title.a)` produces exact HDR stroke radiance
        let ink = if a > 1.0e-4 { rgb[i] / a } else { Vec3::ZERO };
        data.extend_from_slice(&f16::from_f32(ink.x).to_le_bytes());
        data.extend_from_slice(&f16::from_f32(ink.y).to_le_bytes());
        data.extend_from_slice(&f16::from_f32(ink.z).to_le_bytes());
        data.extend_from_slice(&f16::from_f32(a).to_le_bytes());
    }

    let mut img = Image::new(
        Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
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

/// Rasterize the Beat 7 Keel title lines into an RGBA8 overlay buffer (kept for parity unit tests).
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
        "rendered in Rust",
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
            "4",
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
// 11. Bevy 0.20.1 FilmPlugin — 4-Stage HDR GPU Pipeline, Dual-Plate & 4-Subframe Export
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilmGpuSlot {
    F390Beauty,
    F390First,
    F390Albedo,
    F390Normals,
    F390Clay,
    LiveCard,
    AuxSecondary,
    AuxTertiary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilmGpuAction {
    #[default]
    None,
    CaptureSlot {
        slot: FilmGpuSlot,
        bake_onboard_stock: bool,
        present_last_finished: bool,
    },
    Compose {
        subframe_idx: u32,
        total_subframes: u32,
        finalize: bool,
        use_live_card: bool,
        save_last_finished: bool,
    },
}

/// Extracted resource driving the 4-stage HDR `Core3d` Film compositor pipeline.
#[derive(Resource, ExtractResource, Clone)]
#[extract_app(RenderApp)]
pub struct FilmGpuState {
    pub action: FilmGpuAction,
    pub uniforms: FilmCompositorUniforms,
    pub cam_near: f32,
    pub title_tex: Handle<Image>,
}

#[derive(Resource)]
struct FilmGpuPipelines {
    _shader: Handle<Shader>,
    sampler: Sampler,
    blit_single_layout: BindGroupLayoutDescriptor,
    blit_single_id: CachedRenderPipelineId,
    blit_msaa_layout: BindGroupLayoutDescriptor,
    blit_msaa_id: CachedRenderPipelineId,
    compose_single_layout: BindGroupLayoutDescriptor,
    compose_single_id: CachedRenderPipelineId,
    compose_msaa_layout: BindGroupLayoutDescriptor,
    compose_msaa_id: CachedRenderPipelineId,
    accum_layout: BindGroupLayoutDescriptor,
    accum_id: CachedRenderPipelineId,
    extract_layout: BindGroupLayoutDescriptor,
    extract_id: CachedRenderPipelineId,
    blur_layout: BindGroupLayoutDescriptor,
    blur_id: CachedRenderPipelineId,
    finish_layout: BindGroupLayoutDescriptor,
    finish_id: CachedRenderPipelineId,
}

struct CachedGpuTex {
    _tex: Texture,
    view: TextureView,
}

impl CachedGpuTex {
    fn new_hdr(device: &RenderDevice, label: &'static str, w: u32, h: u32) -> Self {
        let tex = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&TextureViewDescriptor::default());
        Self { _tex: tex, view }
    }

    fn new_depth_fallback(device: &RenderDevice) -> Self {
        let tex = device.create_texture(&TextureDescriptor {
            label: Some("film_depth_fallback"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&TextureViewDescriptor::default());
        Self { _tex: tex, view }
    }
}

#[derive(Resource)]
struct FilmPersistentGpuCache {
    w: u32,
    h: u32,
    f390_beauty: CachedGpuTex,
    f390_first: CachedGpuTex,
    f390_albedo: CachedGpuTex,
    f390_normals: CachedGpuTex,
    f390_clay: CachedGpuTex,
    live_card: CachedGpuTex,
    aux_secondary: CachedGpuTex,
    aux_tertiary: CachedGpuTex,
    composed: CachedGpuTex,
    accum: CachedGpuTex,
    last_finished: CachedGpuTex,
    glow_a: CachedGpuTex,
    glow_b: CachedGpuTex,
    glow_narrow: CachedGpuTex,
    glow_wide: CachedGpuTex,
    fallback_color: CachedGpuTex,
    fallback_depth: CachedGpuTex,
    has_last_finished: bool,
    slot_ready: [bool; 8],
}

impl FilmPersistentGpuCache {
    fn slot_index(slot: FilmGpuSlot) -> usize {
        match slot {
            FilmGpuSlot::F390Beauty => 0,
            FilmGpuSlot::F390First => 1,
            FilmGpuSlot::F390Albedo => 2,
            FilmGpuSlot::F390Normals => 3,
            FilmGpuSlot::F390Clay => 4,
            FilmGpuSlot::LiveCard => 5,
            FilmGpuSlot::AuxSecondary => 6,
            FilmGpuSlot::AuxTertiary => 7,
        }
    }

    fn new_initial(device: &RenderDevice) -> Self {
        Self::allocate(device, 1, 1)
    }

    fn allocate(device: &RenderDevice, w: u32, h: u32) -> Self {
        let step = (h / 270).max(2);
        let gw = w.div_ceil(step).max(1);
        let gh = h.div_ceil(step).max(1);
        Self {
            w,
            h,
            f390_beauty: CachedGpuTex::new_hdr(device, "film_f390_beauty", w, h),
            f390_first: CachedGpuTex::new_hdr(device, "film_f390_first", w, h),
            f390_albedo: CachedGpuTex::new_hdr(device, "film_f390_albedo", w, h),
            f390_normals: CachedGpuTex::new_hdr(device, "film_f390_normals", w, h),
            f390_clay: CachedGpuTex::new_hdr(device, "film_f390_clay", w, h),
            live_card: CachedGpuTex::new_hdr(device, "film_live_card", w, h),
            aux_secondary: CachedGpuTex::new_hdr(device, "film_aux_secondary", w, h),
            aux_tertiary: CachedGpuTex::new_hdr(device, "film_aux_tertiary", w, h),
            composed: CachedGpuTex::new_hdr(device, "film_composed", w, h),
            accum: CachedGpuTex::new_hdr(device, "film_accum", w, h),
            last_finished: CachedGpuTex::new_hdr(device, "film_last_finished", w, h),
            glow_a: CachedGpuTex::new_hdr(device, "film_glow_a", gw, gh),
            glow_b: CachedGpuTex::new_hdr(device, "film_glow_b", gw, gh),
            glow_narrow: CachedGpuTex::new_hdr(device, "film_glow_narrow", gw, gh),
            glow_wide: CachedGpuTex::new_hdr(device, "film_glow_wide", gw, gh),
            fallback_color: CachedGpuTex::new_hdr(device, "film_fallback_color", 1, 1),
            fallback_depth: CachedGpuTex::new_depth_fallback(device),
            has_last_finished: false,
            slot_ready: [false; 8],
        }
    }

    fn ensure_size(&mut self, device: &RenderDevice, w: u32, h: u32) {
        if self.w != w || self.h != h {
            *self = Self::allocate(device, w, h);
        }
    }

    fn slot_view_raw(&self, slot: FilmGpuSlot) -> &TextureView {
        match slot {
            FilmGpuSlot::F390Beauty => &self.f390_beauty.view,
            FilmGpuSlot::F390First => &self.f390_first.view,
            FilmGpuSlot::F390Albedo => &self.f390_albedo.view,
            FilmGpuSlot::F390Normals => &self.f390_normals.view,
            FilmGpuSlot::F390Clay => &self.f390_clay.view,
            FilmGpuSlot::LiveCard => &self.live_card.view,
            FilmGpuSlot::AuxSecondary => &self.aux_secondary.view,
            FilmGpuSlot::AuxTertiary => &self.aux_tertiary.view,
        }
    }

    fn slot_view_if_ready(&self, slot: FilmGpuSlot) -> &TextureView {
        if self.slot_ready[Self::slot_index(slot)] {
            self.slot_view_raw(slot)
        } else {
            &self.fallback_color.view
        }
    }
}

fn make_1x1_hdr_image(images: &mut Assets<Image>) -> Handle<Image> {
    let z = f16::from_f32(0.0).to_le_bytes();
    let mut data = Vec::with_capacity(8);
    for _ in 0..4 {
        data.extend_from_slice(&z);
    }
    let mut img = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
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

fn init_film_gpu_pipelines(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let tex_flt = texture_2d(TextureSampleType::Float { filterable: true });
    let depth_single = texture_2d(TextureSampleType::Float { filterable: false });
    let depth_msaa = texture_2d_multisampled(TextureSampleType::Float { filterable: false });

    let blit_single_layout = BindGroupLayoutDescriptor::new(
        "film_blit_single_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
                (10, depth_single),
            ),
        ),
    );

    let blit_msaa_layout = BindGroupLayoutDescriptor::new(
        "film_blit_msaa_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
                (11, depth_msaa),
            ),
        ),
    );

    let compose_single_layout = BindGroupLayoutDescriptor::new(
        "film_compose_single_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
                (3, tex_flt),
                (4, tex_flt),
                (5, tex_flt),
                (6, tex_flt),
                (7, tex_flt),
                (8, tex_flt),
                (9, tex_flt),
                (10, depth_single),
            ),
        ),
    );

    let compose_msaa_layout = BindGroupLayoutDescriptor::new(
        "film_compose_msaa_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
                (3, tex_flt),
                (4, tex_flt),
                (5, tex_flt),
                (6, tex_flt),
                (7, tex_flt),
                (8, tex_flt),
                (9, tex_flt),
                (11, depth_msaa),
            ),
        ),
    );

    let accum_layout = BindGroupLayoutDescriptor::new(
        "film_accum_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
            ),
        ),
    );

    let extract_layout = BindGroupLayoutDescriptor::new(
        "film_extract_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
            ),
        ),
    );

    let blur_layout = BindGroupLayoutDescriptor::new(
        "film_blur_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
                (3, tex_flt),
            ),
        ),
    );

    let finish_layout = BindGroupLayoutDescriptor::new(
        "film_finish_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<FilmCompositorUniforms>(false)),
                (1, sampler(SamplerBindingType::Filtering)),
                (2, tex_flt),
                (8, tex_flt),
            ),
        ),
    );

    let samp = render_device.create_sampler(&SamplerDescriptor {
        label: Some("film_linear_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Nearest,
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        ..default()
    });

    let shader: Handle<Shader> = asset_server.load("shaders/film_compositor.wgsl");

    let queue_pipe = |label: &'static str,
                      entry: &'static str,
                      layout: &BindGroupLayoutDescriptor,
                      blend: Option<BlendState>| {
        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some(label.into()),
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
                entry_point: Some(entry.into()),
                targets: vec![Some(ColorTargetState {
                    format: TextureFormat::Rgba16Float,
                    blend,
                    write_mask: ColorWrites::ALL,
                })],
                constants: Vec::new(),
            }),
            ..default()
        })
    };

    let additive = Some(BlendState {
        color: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        },
        alpha: BlendComponent::REPLACE,
    });

    let blit_single_id = queue_pipe(
        "film_blit_single_pipe",
        "fs_blit_copy_single",
        &blit_single_layout,
        None,
    );
    let blit_msaa_id = queue_pipe(
        "film_blit_msaa_pipe",
        "fs_blit_copy_msaa",
        &blit_msaa_layout,
        None,
    );
    let compose_single_id = queue_pipe(
        "film_compose_single_pipe",
        "fs_compose_single",
        &compose_single_layout,
        None,
    );
    let compose_msaa_id = queue_pipe(
        "film_compose_msaa_pipe",
        "fs_compose_msaa",
        &compose_msaa_layout,
        None,
    );
    let accum_id = queue_pipe("film_accum_pipe", "fs_accum_add", &accum_layout, additive);
    let extract_id = queue_pipe(
        "film_extract_pipe",
        "fs_halation_extract",
        &extract_layout,
        None,
    );
    let blur_id = queue_pipe("film_blur_pipe", "fs_halation_blur", &blur_layout, None);
    let finish_id = queue_pipe("film_finish_pipe", "fs_finish", &finish_layout, None);

    commands.insert_resource(FilmPersistentGpuCache::new_initial(&render_device));
    commands.insert_resource(FilmGpuPipelines {
        _shader: shader,
        sampler: samp,
        blit_single_layout,
        blit_single_id,
        blit_msaa_layout,
        blit_msaa_id,
        compose_single_layout,
        compose_single_id,
        compose_msaa_layout,
        compose_msaa_id,
        accum_layout,
        accum_id,
        extract_layout,
        extract_id,
        blur_layout,
        blur_id,
        finish_layout,
        finish_id,
    });
}

fn run_film_compositor(
    view: ViewQuery<(
        &ViewTarget,
        &Msaa,
        &WetOpticsSettings,
        Option<&ViewDepthStencilTexture>,
        Option<&ViewPrepassTextures>,
    )>,
    gpu_state: Option<Res<FilmGpuState>>,
    pipelines: Option<Res<FilmGpuPipelines>>,
    mut cache: Option<ResMut<FilmPersistentGpuCache>>,
    pipeline_cache: Res<PipelineCache>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut ctx: RenderContext,
) {
    let (Some(gpu_state), Some(pipelines), Some(cache)) =
        (gpu_state, pipelines, cache.as_deref_mut())
    else {
        return;
    };
    if matches!(gpu_state.action, FilmGpuAction::None) {
        return;
    }

    let (view_target, msaa, _wet_optics, view_depth, prepass) = view.into_inner();
    if view_target.main_texture_format() != TextureFormat::Rgba16Float {
        return;
    }

    let (
        Some(blit_single_pipe),
        Some(blit_msaa_pipe),
        Some(compose_single_pipe),
        Some(compose_msaa_pipe),
        Some(accum_pipe),
        Some(extract_pipe),
        Some(blur_pipe),
        Some(finish_pipe),
    ) = (
        pipeline_cache.get_render_pipeline(pipelines.blit_single_id),
        pipeline_cache.get_render_pipeline(pipelines.blit_msaa_id),
        pipeline_cache.get_render_pipeline(pipelines.compose_single_id),
        pipeline_cache.get_render_pipeline(pipelines.compose_msaa_id),
        pipeline_cache.get_render_pipeline(pipelines.accum_id),
        pipeline_cache.get_render_pipeline(pipelines.extract_id),
        pipeline_cache.get_render_pipeline(pipelines.blur_id),
        pipeline_cache.get_render_pipeline(pipelines.finish_id),
    )
    else {
        return;
    };

    let size = view_target.main_texture().size();
    cache.ensure_size(ctx.render_device(), size.width, size.height);

    // Prefer full-scene ViewDepthStencilTexture (includes cabin, road & foliage) and fall back
    // to ViewPrepassTextures if unavailable. Dispatch MSAA vs single-sample pipeline cleanly.
    let depth_view_opt = view_depth
        .and_then(|d| d.attachment.depth_stencil_views().depth_only_view())
        .or_else(|| prepass.and_then(|p| p.depth_only_view()));
    let has_depth = depth_view_opt.is_some();
    let use_msaa_depth = has_depth && msaa.samples() > 1;
    let cam_near = if has_depth { gpu_state.cam_near } else { 0.0 };

    let blit_single_bgl = pipeline_cache.get_bind_group_layout(&pipelines.blit_single_layout);
    let blit_msaa_bgl = pipeline_cache.get_bind_group_layout(&pipelines.blit_msaa_layout);

    match gpu_state.action {
        FilmGpuAction::None => {}
        FilmGpuAction::CaptureSlot {
            slot,
            bake_onboard_stock,
            present_last_finished,
        } => {
            let mut u = gpu_state.uniforms;
            u.res_time_exp.x = size.width as f32;
            u.res_time_exp.y = size.height as f32;
            u.film_meta.z = if bake_onboard_stock { 32u32 } else { 0u32 };
            u.title_params.w = cam_near;

            let ubuf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
                label: Some("film_capture_u"),
                contents: bytemuck::bytes_of(&u),
                usage: BufferUsages::UNIFORM,
            });
            let (cap_pipe, bg) = if use_msaa_depth {
                let bg = ctx.render_device().create_bind_group(
                    "film_capture_msaa_bg",
                    &blit_msaa_bgl,
                    &BindGroupEntries::with_indices((
                        (0, ubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, view_target.main_texture_view()),
                        (11, depth_view_opt.unwrap()),
                    )),
                );
                (blit_msaa_pipe, bg)
            } else {
                let bg = ctx.render_device().create_bind_group(
                    "film_capture_single_bg",
                    &blit_single_bgl,
                    &BindGroupEntries::with_indices((
                        (0, ubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, view_target.main_texture_view()),
                        (10, depth_view_opt.unwrap_or(&cache.fallback_depth.view)),
                    )),
                );
                (blit_single_pipe, bg)
            };
            let dst_view = cache.slot_view_raw(slot);
            {
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_capture_slot_pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: dst_view,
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
                pass.set_pipeline(cap_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.draw(0..3, 0..1);
            }
            cache.slot_ready[FilmPersistentGpuCache::slot_index(slot)] = true;

            if present_last_finished && cache.has_last_finished {
                let mut pres_u = u;
                pres_u.film_meta.z = 0;
                let pubuf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("film_present_last_u"),
                    contents: bytemuck::bytes_of(&pres_u),
                    usage: BufferUsages::UNIFORM,
                });
                let pbg = ctx.render_device().create_bind_group(
                    "film_present_last_bg",
                    &blit_single_bgl,
                    &BindGroupEntries::with_indices((
                        (0, pubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, &cache.last_finished.view),
                        (10, &cache.fallback_depth.view),
                    )),
                );
                let pp = view_target.post_process_write();
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_present_last_pass"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: pp.destination,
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
                pass.set_pipeline(blit_single_pipe);
                pass.set_bind_group(0, &pbg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        FilmGpuAction::Compose {
            subframe_idx,
            total_subframes,
            finalize,
            use_live_card,
            save_last_finished,
        } => {
            let mut u = gpu_state.uniforms;
            u.res_time_exp.x = size.width as f32;
            u.res_time_exp.y = size.height as f32;
            u.title_params.w = cam_near;
            let mode = u.film_meta.x;

            // Bind exact AOV plates per beat mode
            let secondary_view = match mode {
                1 => {
                    if use_live_card {
                        cache.slot_view_if_ready(FilmGpuSlot::LiveCard)
                    } else {
                        cache.slot_view_if_ready(FilmGpuSlot::F390Beauty)
                    }
                }
                _ => cache.slot_view_if_ready(FilmGpuSlot::AuxSecondary),
            };
            let albedo_view = match mode {
                0 => cache.slot_view_if_ready(FilmGpuSlot::AuxTertiary), // Beat 6b Droplets
                1 => cache.slot_view_if_ready(FilmGpuSlot::F390Albedo),
                _ => &cache.fallback_color.view,
            };
            let normal_view = if mode == 1 {
                cache.slot_view_if_ready(FilmGpuSlot::F390Normals)
            } else {
                &cache.fallback_color.view
            };
            let clay_view = match mode {
                1 => cache.slot_view_if_ready(FilmGpuSlot::F390Clay),
                4 => cache.slot_view_if_ready(FilmGpuSlot::AuxTertiary), // Beat 6a ONBOARD Clay
                _ => &cache.fallback_color.view,
            };
            let title_or_first_view = if mode == 1 {
                cache.slot_view_if_ready(FilmGpuSlot::F390First)
            } else {
                gpu_images
                    .get(&gpu_state.title_tex)
                    .map(|g| &g.texture_view)
                    .unwrap_or(&cache.fallback_color.view)
            };

            // Mark dual-plate validity flag for Beat 4 wipe
            if mode == 2 && cache.slot_ready[FilmPersistentGpuCache::slot_index(FilmGpuSlot::AuxSecondary)] {
                u.film_meta.z |= 16u32;
            }

            // Stage 1: fs_compose_msaa / fs_compose_single -> cache.composed
            let compose_ubuf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
                label: Some("film_compose_u"),
                contents: bytemuck::bytes_of(&u),
                usage: BufferUsages::UNIFORM,
            });
            let (comp_pipe, compose_bg) = if use_msaa_depth {
                let bgl = pipeline_cache.get_bind_group_layout(&pipelines.compose_msaa_layout);
                let bg = ctx.render_device().create_bind_group(
                    "film_compose_msaa_bg",
                    &bgl,
                    &BindGroupEntries::with_indices((
                        (0, compose_ubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, view_target.main_texture_view()),
                        (3, secondary_view),
                        (4, albedo_view),
                        (5, normal_view),
                        (6, clay_view),
                        (7, &cache.fallback_color.view),
                        (8, &cache.fallback_color.view),
                        (9, title_or_first_view),
                        (11, depth_view_opt.unwrap()),
                    )),
                );
                (compose_msaa_pipe, bg)
            } else {
                let bgl = pipeline_cache.get_bind_group_layout(&pipelines.compose_single_layout);
                let bg = ctx.render_device().create_bind_group(
                    "film_compose_single_bg",
                    &bgl,
                    &BindGroupEntries::with_indices((
                        (0, compose_ubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, view_target.main_texture_view()),
                        (3, secondary_view),
                        (4, albedo_view),
                        (5, normal_view),
                        (6, clay_view),
                        (7, &cache.fallback_color.view),
                        (8, &cache.fallback_color.view),
                        (9, title_or_first_view),
                        (10, depth_view_opt.unwrap_or(&cache.fallback_depth.view)),
                    )),
                );
                (compose_single_pipe, bg)
            };
            {
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_stage1_compose"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &cache.composed.view,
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
                pass.set_pipeline(comp_pipe);
                pass.set_bind_group(0, &compose_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // Optional Multi-Subframe Temporal Shutter Accumulation
            let use_accum = total_subframes > 1;
            if use_accum {
                let mut acc_u = u;
                acc_u.res_time_exp.w = 1.0 / (total_subframes as f32);
                let acc_bgl = pipeline_cache.get_bind_group_layout(&pipelines.accum_layout);
                let acc_ubuf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("film_accum_u"),
                    contents: bytemuck::bytes_of(&acc_u),
                    usage: BufferUsages::UNIFORM,
                });
                let acc_bg = ctx.render_device().create_bind_group(
                    "film_accum_bg",
                    &acc_bgl,
                    &BindGroupEntries::with_indices((
                        (0, acc_ubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, &cache.composed.view),
                    )),
                );
                let load_op = if subframe_idx == 0 {
                    LoadOp::Clear(Default::default())
                } else {
                    LoadOp::Load
                };
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_shutter_accum"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &cache.accum.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: load_op,
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(accum_pipe);
                pass.set_bind_group(0, &acc_bg, &[]);
                pass.draw(0..3, 0..1);

                if !finalize {
                    return;
                }
            }

            let halation_src = if use_accum {
                &cache.accum.view
            } else {
                &cache.composed.view
            };

            // Stage 2: Exact Diffusion Halation Extract -> glow_a
            let extract_bgl = pipeline_cache.get_bind_group_layout(&pipelines.extract_layout);
            let extract_bg = ctx.render_device().create_bind_group(
                "film_extract_bg",
                &extract_bgl,
                &BindGroupEntries::with_indices((
                    (0, compose_ubuf.as_entire_binding()),
                    (1, &pipelines.sampler),
                    (2, halation_src),
                )),
            );
            {
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_stage2_halation_extract"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &cache.glow_a.view,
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
                pass.set_pipeline(extract_pipe);
                pass.set_bind_group(0, &extract_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // Stage 3: 4-Pass Separable 2-Radius Diffusion Blur (stride=1 narrow, stride=4 wide+combine)
            let blur_bgl = pipeline_cache.get_bind_group_layout(&pipelines.blur_layout);
            let blur_steps: [(u32, f32, &TextureView, &TextureView, &TextureView); 4] = [
                (1, 1.0, &cache.glow_a.view, &cache.fallback_color.view, &cache.glow_b.view),
                (2, 1.0, &cache.glow_b.view, &cache.fallback_color.view, &cache.glow_narrow.view),
                (1, 4.0, &cache.glow_narrow.view, &cache.fallback_color.view, &cache.glow_b.view),
                (3, 4.0, &cache.glow_b.view, &cache.glow_narrow.view, &cache.glow_wide.view),
            ];
            for (pass_kind, stride, src_a, src_b, dst_v) in blur_steps {
                let mut bu = u;
                bu.film_meta.w = pass_kind;
                bu.grade.w = stride;
                let bubuf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("film_blur_u"),
                    contents: bytemuck::bytes_of(&bu),
                    usage: BufferUsages::UNIFORM,
                });
                let bbg = ctx.render_device().create_bind_group(
                    "film_blur_bg",
                    &blur_bgl,
                    &BindGroupEntries::with_indices((
                        (0, bubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, src_a),
                        (3, src_b),
                    )),
                );
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_stage3_halation_blur"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: dst_v,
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
                pass.set_pipeline(blur_pipe);
                pass.set_bind_group(0, &bbg, &[]);
                pass.draw(0..3, 0..1);
            }

            // Stage 4: Exact Emulsion + Vignette + Lift + Grain + Fade -> Rgba16Float linear output
            let mut fin_u = u;
            fin_u.film_meta.z |= 4u32; // output_linear = true for Rgba16Float ViewTarget
            let finish_bgl = pipeline_cache.get_bind_group_layout(&pipelines.finish_layout);
            let fin_ubuf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
                label: Some("film_finish_u"),
                contents: bytemuck::bytes_of(&fin_u),
                usage: BufferUsages::UNIFORM,
            });
            let fin_bg = ctx.render_device().create_bind_group(
                "film_finish_bg",
                &finish_bgl,
                &BindGroupEntries::with_indices((
                    (0, fin_ubuf.as_entire_binding()),
                    (1, &pipelines.sampler),
                    (2, halation_src),
                    (8, &cache.glow_wide.view),
                )),
            );

            if save_last_finished {
                {
                    let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                        label: Some("film_stage4_finish_cache"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: &cache.last_finished.view,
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
                    pass.set_pipeline(finish_pipe);
                    pass.set_bind_group(0, &fin_bg, &[]);
                    pass.draw(0..3, 0..1);
                }
                cache.has_last_finished = true;

                let mut copy_u = u;
                copy_u.film_meta.z = 0;
                let cubuf = ctx.render_device().create_buffer_with_data(&BufferInitDescriptor {
                    label: Some("film_present_u"),
                    contents: bytemuck::bytes_of(&copy_u),
                    usage: BufferUsages::UNIFORM,
                });
                let cbg = ctx.render_device().create_bind_group(
                    "film_present_bg",
                    &blit_single_bgl,
                    &BindGroupEntries::with_indices((
                        (0, cubuf.as_entire_binding()),
                        (1, &pipelines.sampler),
                        (2, &cache.last_finished.view),
                        (10, &cache.fallback_depth.view),
                    )),
                );
                let pp = view_target.post_process_write();
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_stage4_present"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: pp.destination,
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
                pass.set_pipeline(blit_single_pipe);
                pass.set_bind_group(0, &cbg, &[]);
                pass.draw(0..3, 0..1);
            } else {
                let pp = view_target.post_process_write();
                let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                    label: Some("film_stage4_finish"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: pp.destination,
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
                pass.set_pipeline(finish_pipe);
                pass.set_bind_group(0, &fin_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilmStepKind {
    CaptureSlot {
        slot: FilmGpuSlot,
        bake_onboard_stock: bool,
        force_onboard_cam: bool,
        force_studio_orbit: Option<bool>,
        aov_mode: FilmAovMode,
        replay_pass: ReplayPass,
    },
    Subframe {
        subframe_idx: u32,
        total_subframes: u32,
        finalize: bool,
        save_output: bool,
    },
}

#[derive(Debug, Clone, Copy)]
struct FilmExportStep {
    frame: u32,
    survey_plate: Option<u32>,
    shutter: f32,
    kind: FilmStepKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportPhase {
    Inactive,
    WaitPipelines(u32),
    Warmup(u32),
    SettleStep(u32),
    ExecuteGpuStep,
    AwaitScreenshot,
    Finished,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LiveCaptureJob {
    frame: u32,
    slot: FilmGpuSlot,
    bake_onboard_stock: bool,
    force_onboard_cam: bool,
    force_studio_orbit: Option<bool>,
    aov_mode: FilmAovMode,
    replay_pass: ReplayPass,
    settle_ticks: u32,
}

#[derive(Resource)]
pub struct FilmRuntimeState {
    pub active_plan: FilmBeatPlan,
    pub compositor_shader: Option<Handle<Shader>>,
    pub clay: bool,
    pub shutter_samples: u32,
    pub crf: u32,
    step_queue: Vec<FilmExportStep>,
    step_index: usize,
    export_phase: ExportPhase,
    pub offscreen_target: Option<Handle<Image>>,
    offscreen_attached: bool,
    last_step_view: Option<FilmView>,
    last_step_pass: Option<ReplayPass>,
    last_step_aov: Option<FilmAovMode>,
    last_step_frame: u32,
    live_f390_ready: bool,
    live_card_frame: u32,
    live_aux_frame: u32,
    live_jobs: Vec<LiveCaptureJob>,
    live_saved_playing: bool,
    last_title_frame: u32,
    pub movie_writer: Option<FfmpegMovieWriter>,
    audio_tx: Option<Sender<FilmAudioCmd>>,
    pub audio_started: bool,
    last_playing: bool,
    last_audio_frame: u32,
    pub exit_when_done: bool,
    pub wav_only_exit: bool,
}

fn parse_u32_list(spec: &str, max_v: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(s), Ok(e)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                let s = s.clamp(1, max_v);
                let e = e.clamp(s, max_v);
                out.extend(s..=e);
            }
        } else if let Ok(v) = p.parse::<u32>() {
            out.push(v.clamp(1, max_v));
        }
    }
    out
}

/// Parse extra film CLI flags (`--film-stills`, `--film-screens`, `--survey`, `--clay`,
/// `--shutter-samples N`, `--crf N`, comma `--frames`) and build the multi-pass GPU export queue.
fn parse_extra_cli_frames(cfg: &FilmConfig) -> (Vec<FilmExportStep>, bool, u32, u32, bool, bool) {
    let args: Vec<String> = std::env::args().collect();
    let mut stills = false;
    let mut screens = false;
    let mut clay = false;
    let mut explicit_frames: Option<String> = None;
    let mut survey_spec: Option<String> = None;
    let mut shutter_samples: u32 = 4;
    let mut crf: u32 = 14;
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
            "--survey" if i + 1 < args.len() => {
                survey_spec = Some(args[i + 1].clone());
                i += 1;
            }
            "--shutter-samples" if i + 1 < args.len() => {
                if let Ok(n) = args[i + 1].parse::<u32>() {
                    shutter_samples = n.clamp(1, 16);
                }
                i += 1;
            }
            "--crf" if i + 1 < args.len() => {
                if let Ok(c) = args[i + 1].parse::<u32>() {
                    crf = c.clamp(0, 32);
                }
                i += 1;
            }
            other => {
                if let Some(val) = other.strip_prefix("--frames=") {
                    explicit_frames = Some(val.to_string());
                } else if let Some(val) = other.strip_prefix("--survey=") {
                    survey_spec = Some(val.to_string());
                } else if let Some(val) = other.strip_prefix("--shutter-samples=") {
                    if let Ok(n) = val.parse::<u32>() {
                        shutter_samples = n.clamp(1, 16);
                    }
                } else if let Some(val) = other.strip_prefix("--crf=") {
                    if let Ok(c) = val.parse::<u32>() {
                        crf = c.clamp(0, 32);
                    }
                }
            }
        }
        i += 1;
    }

    let mut steps = Vec::new();

    if let Some(spec) = survey_spec {
        let plates = parse_u32_list(&spec, SURVEY_PLATES.len() as u32);
        for plate_idx in plates {
            let plan = plan_survey_frame(plate_idx, cfg.width, cfg.height, clay);
            let n = if plan.instantaneous { 1 } else { shutter_samples.min(2) };
            let sh = if plan.view.is_studio() { STUDIO_SHUTTER } else { ROAD_SHUTTER };
            for s in 0..n {
                steps.push(FilmExportStep {
                    frame: plate_idx,
                    survey_plate: Some(plate_idx),
                    shutter: if n > 1 { sh } else { 0.0 },
                    kind: FilmStepKind::Subframe {
                        subframe_idx: s,
                        total_subframes: n,
                        finalize: s + 1 == n,
                        save_output: s + 1 == n,
                    },
                });
            }
        }
        let is_export = !steps.is_empty();
        return (steps, clay, shutter_samples, crf, is_export, exit_after || is_export);
    }

    let mut raw_list = Vec::new();
    if stills {
        raw_list.extend_from_slice(&FILM_PROOF_STILLS);
    } else if screens {
        raw_list.extend_from_slice(&FILM_COMPARISON_FRAMES);
    } else if let Some(spec) = explicit_frames {
        raw_list.extend(parse_u32_list(&spec, FILM_TOTAL_FRAMES));
    } else if cfg.export_dir.is_some() || cfg.export_mp4.is_some() {
        raw_list.extend(
            cfg.start_frame.clamp(1, FILM_TOTAL_FRAMES)..=cfg.end_frame.clamp(1, FILM_TOTAL_FRAMES),
        );
    }

    let mut has_f390_aovs = false;
    for f in raw_list {
        let base_plan = plan_frame(f, cfg.width, cfg.height, clay);

        // Beat 2: ensure all 5 real F390 AOV plates are captured once into GPU slots
        if (391..=480).contains(&f) && !has_f390_aovs {
            steps.push(FilmExportStep {
                frame: 390,
                survey_plate: None,
                shutter: 0.0,
                kind: FilmStepKind::CaptureSlot {
                    slot: FilmGpuSlot::F390Beauty,
                    bake_onboard_stock: !clay,
                    force_onboard_cam: true,
                    force_studio_orbit: Some(false),
                    aov_mode: if clay { FilmAovMode::SelectiveClayBeat4 } else { FilmAovMode::None },
                    replay_pass: ReplayPass::Regular,
                },
            });
            if !clay {
                for (slot, aov) in [
                    (FilmGpuSlot::F390First, FilmAovMode::FirstBounce),
                    (FilmGpuSlot::F390Albedo, FilmAovMode::Albedo),
                    (FilmGpuSlot::F390Normals, FilmAovMode::FilmNormals),
                    (FilmGpuSlot::F390Clay, FilmAovMode::SelectiveClayBeat4),
                ] {
                    steps.push(FilmExportStep {
                        frame: 390,
                        survey_plate: None,
                        shutter: 0.0,
                        kind: FilmStepKind::CaptureSlot {
                            slot,
                            bake_onboard_stock: false,
                            force_onboard_cam: true,
                            force_studio_orbit: Some(false),
                            aov_mode: aov,
                            replay_pass: ReplayPass::Regular,
                        },
                    });
                }
            }
            has_f390_aovs = true;
        }

        // Beat 3: capture live moving f-90 onboard negative into dedicated LiveCard slot
        if (481..=690).contains(&f) {
            steps.push(FilmExportStep {
                frame: f - 90,
                survey_plate: None,
                shutter: 0.0,
                kind: FilmStepKind::CaptureSlot {
                    slot: FilmGpuSlot::LiveCard,
                    bake_onboard_stock: !clay,
                    force_onboard_cam: true,
                    force_studio_orbit: Some(false),
                    aov_mode: if clay { FilmAovMode::SelectiveClayBeat4 } else { FilmAovMode::None },
                    replay_pass: ReplayPass::Regular,
                },
            });
        }

        // Beat 4: capture aligned SelectiveClayBeat4 plate when diagonal wipe is active
        if (691..=870).contains(&f) && !clay && base_plan.wipe > 0.001 && base_plan.wipe < 0.999 {
            steps.push(FilmExportStep {
                frame: f,
                survey_plate: None,
                shutter: 0.0,
                kind: FilmStepKind::CaptureSlot {
                    slot: FilmGpuSlot::AuxSecondary,
                    bake_onboard_stock: false,
                    force_onboard_cam: false,
                    force_studio_orbit: Some(true),
                    aov_mode: FilmAovMode::SelectiveClayBeat4,
                    replay_pass: ReplayPass::Orbit,
                },
            });
        }

        // Beat 6a: capture aligned ONBOARD shelled Clay (+ Beauty when paint > 0) for dual-plate handover
        if (1051..=1110).contains(&f) && base_plan.uniforms.rebuild_params.x > 0.0 {
            steps.push(FilmExportStep {
                frame: f,
                survey_plate: None,
                shutter: 0.0,
                kind: FilmStepKind::CaptureSlot {
                    slot: FilmGpuSlot::AuxTertiary,
                    bake_onboard_stock: false,
                    force_onboard_cam: false,
                    force_studio_orbit: Some(false),
                    aov_mode: FilmAovMode::SelectiveClayBeat4,
                    replay_pass: ReplayPass::Regular,
                },
            });
            if !clay && base_plan.uniforms.rebuild_params.y > 0.0 {
                steps.push(FilmExportStep {
                    frame: f,
                    survey_plate: None,
                    shutter: 0.0,
                    kind: FilmStepKind::CaptureSlot {
                        slot: FilmGpuSlot::AuxSecondary,
                        bake_onboard_stock: true,
                        force_onboard_cam: false,
                        force_studio_orbit: Some(false),
                        aov_mode: FilmAovMode::None,
                        replay_pass: ReplayPass::Regular,
                    },
                });
            }
        }

        // Beat 6b: capture REAL ReplayPass::Droplets & ReplayPass::Road plates when pulses active
        if (1111..=1230).contains(&f) && !clay {
            if base_plan.glass_cyan > 0.001 {
                steps.push(FilmExportStep {
                    frame: f,
                    survey_plate: None,
                    shutter: 0.0,
                    kind: FilmStepKind::CaptureSlot {
                        slot: FilmGpuSlot::AuxTertiary,
                        bake_onboard_stock: true,
                        force_onboard_cam: false,
                        force_studio_orbit: Some(false),
                        aov_mode: FilmAovMode::None,
                        replay_pass: ReplayPass::Droplets,
                    },
                });
            }
            if base_plan.ground_water > 0.001 {
                steps.push(FilmExportStep {
                    frame: f,
                    survey_plate: None,
                    shutter: 0.0,
                    kind: FilmStepKind::CaptureSlot {
                        slot: FilmGpuSlot::AuxSecondary,
                        bake_onboard_stock: true,
                        force_onboard_cam: false,
                        force_studio_orbit: Some(false),
                        aov_mode: FilmAovMode::None,
                        replay_pass: ReplayPass::Road,
                    },
                });
            }
        }

        // Emit temporal shutter subframes for the primary output frame
        let dual_locked = ((691..=870).contains(&f) && base_plan.wipe > 0.001 && base_plan.wipe < 0.999)
            || ((1051..=1110).contains(&f) && base_plan.uniforms.rebuild_params.x > 0.0)
            || ((1111..=1230).contains(&f) && (base_plan.glass_cyan > 0.001 || base_plan.ground_water > 0.001));
        let n_sub = if dual_locked { 1 } else { shutter_samples };
        let sh = if base_plan.view.is_studio() {
            if f <= 480 { 0.0 } else { STUDIO_SHUTTER }
        } else {
            ROAD_SHUTTER
        };
        let eff_sub = if sh <= 0.0 { 1 } else { n_sub };
        for s in 0..eff_sub {
            steps.push(FilmExportStep {
                frame: f,
                survey_plate: None,
                shutter: if eff_sub > 1 { sh } else { 0.0 },
                kind: FilmStepKind::Subframe {
                    subframe_idx: s,
                    total_subframes: eff_sub,
                    finalize: s + 1 == eff_sub,
                    save_output: s + 1 == eff_sub,
                },
            });
        }
    }

    let is_export = stills || screens || cfg.export_dir.is_some() || cfg.export_mp4.is_some();
    (steps, clay, shutter_samples, crf, is_export, exit_after || is_export)
}

pub struct FilmPlugin;

impl Plugin for FilmPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractResourcePlugin::<FilmGpuState>::default())
            .add_systems(Startup, setup_film_engine)
            .add_systems(OnEnter(GameMode::Film), on_enter_film_mode)
            .add_systems(OnExit(GameMode::Film), on_exit_film_mode)
            .add_systems(
                Update,
                (
                    handle_wav_only_exit,
                    film_sync_interactive_audio,
                    film_step_and_drive_scene,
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
                .add_systems(RenderStartup, init_film_gpu_pipelines)
                .add_systems(
                    Core3d,
                    run_film_compositor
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
    let (step_queue, clay, shutter_samples, crf, is_export, exit_when_done) =
        parse_extra_cli_frames(&film_cfg);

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
            crf,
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

    let need_offscreen =
        is_export && (film_cfg.export_mp4.is_some() || film_cfg.width > 2560 || film_cfg.height > 1440);
    let offscreen_target = if need_offscreen {
        info!(
            "Film 4K/MP4 export: creating offscreen RenderTarget::Image {}x{} (shutter_samples={shutter_samples}, crf={crf})",
            film_cfg.width, film_cfg.height
        );
        Some(images.add(make_offscreen_render_target(film_cfg.width, film_cfg.height)))
    } else {
        None
    };

    let first_frame = step_queue
        .first()
        .map(|s| s.frame)
        .unwrap_or(film_cfg.start_frame);
    let plan = plan_frame(first_frame, film_cfg.width, film_cfg.height, clay);
    let title_tex = make_1x1_hdr_image(&mut images);

    commands.insert_resource(FilmGpuState {
        action: FilmGpuAction::None,
        uniforms: plan.uniforms,
        cam_near: 0.04,
        title_tex,
    });

    commands.insert_resource(FilmRuntimeState {
        active_plan: plan,
        compositor_shader: Some(shader_handle),
        clay,
        shutter_samples,
        crf,
        step_queue,
        step_index: 0,
        export_phase: if is_export {
            ExportPhase::WaitPipelines(0)
        } else {
            ExportPhase::Inactive
        },
        offscreen_target,
        offscreen_attached: false,
        last_step_view: None,
        last_step_pass: None,
        last_step_aov: None,
        last_step_frame: 0,
        live_f390_ready: false,
        live_card_frame: 0,
        live_aux_frame: 0,
        live_jobs: Vec::new(),
        live_saved_playing: true,
        last_title_frame: 0,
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
}

fn on_exit_film_mode(
    mut runtime: ResMut<FilmRuntimeState>,
    mut car_ov: ResMut<CarViewOverride>,
    mut replay_pass: ResMut<ReplayPass>,
    mut gpu_state: ResMut<FilmGpuState>,
    mut studio_wire: Option<ResMut<StudioWireframeOverlay>>,
    mut film_override: Option<ResMut<FilmRenderOverride>>,
) {
    if let Some(tx) = &runtime.audio_tx {
        let _ = tx.send(FilmAudioCmd::Stop);
    }
    runtime.audio_started = false;
    runtime.live_jobs.clear();
    gpu_state.action = FilmGpuAction::None;
    if let Some(sw) = studio_wire.as_deref_mut() {
        sw.override_enabled = None;
    }
    if let Some(fo) = film_override.as_deref_mut() {
        *fo = FilmRenderOverride::default();
    }
    *car_ov = CarViewOverride::default();
    *replay_pass = ReplayPass::Regular;
}

/// Sync the 48kHz rodio soundtrack with `FilmConfig` (controls owned by `src/input.rs`).
fn film_sync_interactive_audio(
    settings: Res<Settings>,
    film_cfg: Res<FilmConfig>,
    mut runtime: ResMut<FilmRuntimeState>,
) {
    if runtime.export_phase != ExportPhase::Inactive || !runtime.live_jobs.is_empty() {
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

fn queue_live_jobs_for_frame(
    f: u32,
    plan: &FilmBeatPlan,
    clay: bool,
    runtime: &mut FilmRuntimeState,
    film_cfg: &mut FilmConfig,
) {
    if !runtime.live_jobs.is_empty() {
        return;
    }
    let mut jobs = Vec::new();
    if (391..=480).contains(&f) && !runtime.live_f390_ready {
        jobs.push(LiveCaptureJob {
            frame: 390,
            slot: FilmGpuSlot::F390Beauty,
            bake_onboard_stock: !clay,
            force_onboard_cam: true,
            force_studio_orbit: Some(false),
            aov_mode: if clay { FilmAovMode::SelectiveClayBeat4 } else { FilmAovMode::None },
            replay_pass: ReplayPass::Regular,
            settle_ticks: 3,
        });
        if !clay {
            for (slot, aov) in [
                (FilmGpuSlot::F390First, FilmAovMode::FirstBounce),
                (FilmGpuSlot::F390Albedo, FilmAovMode::Albedo),
                (FilmGpuSlot::F390Normals, FilmAovMode::FilmNormals),
                (FilmGpuSlot::F390Clay, FilmAovMode::SelectiveClayBeat4),
            ] {
                jobs.push(LiveCaptureJob {
                    frame: 390,
                    slot,
                    bake_onboard_stock: false,
                    force_onboard_cam: true,
                    force_studio_orbit: Some(false),
                    aov_mode: aov,
                    replay_pass: ReplayPass::Regular,
                    settle_ticks: 3,
                });
            }
        }
        runtime.live_f390_ready = true;
    } else if (481..=690).contains(&f) && runtime.live_card_frame != f {
        jobs.push(LiveCaptureJob {
            frame: f - 90,
            slot: FilmGpuSlot::LiveCard,
            bake_onboard_stock: !clay,
            force_onboard_cam: true,
            force_studio_orbit: Some(false),
            aov_mode: if clay { FilmAovMode::SelectiveClayBeat4 } else { FilmAovMode::None },
            replay_pass: ReplayPass::Regular,
            settle_ticks: 2,
        });
        runtime.live_card_frame = f;
    } else if (691..=870).contains(&f)
        && !clay
        && plan.wipe > 0.001
        && plan.wipe < 0.999
        && runtime.live_aux_frame != f
    {
        jobs.push(LiveCaptureJob {
            frame: f,
            slot: FilmGpuSlot::AuxSecondary,
            bake_onboard_stock: false,
            force_onboard_cam: false,
            force_studio_orbit: Some(true),
            aov_mode: FilmAovMode::SelectiveClayBeat4,
            replay_pass: ReplayPass::Orbit,
            settle_ticks: 1,
        });
        runtime.live_aux_frame = f;
    } else if (1051..=1110).contains(&f)
        && plan.uniforms.rebuild_params.x > 0.0
        && runtime.live_aux_frame != f
    {
        jobs.push(LiveCaptureJob {
            frame: f,
            slot: FilmGpuSlot::AuxTertiary,
            bake_onboard_stock: false,
            force_onboard_cam: false,
            force_studio_orbit: Some(false),
            aov_mode: FilmAovMode::SelectiveClayBeat4,
            replay_pass: ReplayPass::Regular,
            settle_ticks: 2,
        });
        if !clay && plan.uniforms.rebuild_params.y > 0.0 {
            jobs.push(LiveCaptureJob {
                frame: f,
                slot: FilmGpuSlot::AuxSecondary,
                bake_onboard_stock: true,
                force_onboard_cam: false,
                force_studio_orbit: Some(false),
                aov_mode: FilmAovMode::None,
                replay_pass: ReplayPass::Regular,
                settle_ticks: 2,
            });
        }
        runtime.live_aux_frame = f;
    } else if (1111..=1230).contains(&f)
        && !clay
        && (plan.glass_cyan > 0.001 || plan.ground_water > 0.001)
        && runtime.live_aux_frame != f
    {
        if plan.glass_cyan > 0.001 {
            jobs.push(LiveCaptureJob {
                frame: f,
                slot: FilmGpuSlot::AuxTertiary,
                bake_onboard_stock: true,
                force_onboard_cam: false,
                force_studio_orbit: Some(false),
                aov_mode: FilmAovMode::None,
                replay_pass: ReplayPass::Droplets,
                settle_ticks: 1,
            });
        }
        if plan.ground_water > 0.001 {
            jobs.push(LiveCaptureJob {
                frame: f,
                slot: FilmGpuSlot::AuxSecondary,
                bake_onboard_stock: true,
                force_onboard_cam: false,
                force_studio_orbit: Some(false),
                aov_mode: FilmAovMode::None,
                replay_pass: ReplayPass::Road,
                settle_ticks: 1,
            });
        }
        runtime.live_aux_frame = f;
    }

    if !jobs.is_empty() {
        runtime.live_saved_playing = film_cfg.playing;
        film_cfg.playing = false;
        runtime.live_jobs = jobs;
    }
}

#[allow(clippy::too_many_arguments)]
fn film_step_and_drive_scene(
    mut commands: Commands,
    mut film_cfg: ResMut<FilmConfig>,
    mut runtime: ResMut<FilmRuntimeState>,
    mut car_state: ResMut<CarState>,
    mut car_ov: ResMut<CarViewOverride>,
    mut camera_view: ResMut<CameraView>,
    mut replay_pass: ResMut<ReplayPass>,
    mut gpu_state: ResMut<FilmGpuState>,
    mut studio_wire: Option<ResMut<StudioWireframeOverlay>>,
    mut film_override: Option<ResMut<FilmRenderOverride>>,
    mut images: ResMut<Assets<Image>>,
    windows: Query<&Window>,
    mut main_cam_q: Query<(Entity, &mut Transform, &mut Projection, &mut Camera), With<MainCamera>>,
) {
    let is_export = runtime.export_phase != ExportPhase::Inactive;
    let (eff_w, eff_h) = if !is_export {
        windows
            .single()
            .map(|w| (w.physical_width().max(1), w.physical_height().max(1)))
            .unwrap_or((film_cfg.width, film_cfg.height))
    } else {
        (film_cfg.width, film_cfg.height)
    };

    // Determine active plan, studio override, AOV mode, and GPU action
    let (mut plan, force_studio_orbit, gpu_action, is_capture_pass) = if is_export {
        let step = runtime.step_queue.get(runtime.step_index).copied();
        if let Some(step) = step {
            let mut p = if let Some(sp) = step.survey_plate {
                plan_survey_frame(sp, eff_w, eff_h, runtime.clay)
            } else if let FilmStepKind::Subframe {
                subframe_idx,
                total_subframes,
                ..
            } = step.kind
            {
                let base_t = seconds(step.frame);
                let dt_off = if total_subframes > 1 && step.shutter > 0.0 {
                    ((subframe_idx as f32 + 0.5) / (total_subframes as f32) - 0.5) * step.shutter
                } else {
                    0.0
                };
                plan_frame_at_time(step.frame, (base_t + dt_off).max(0.0), eff_w, eff_h, runtime.clay)
            } else {
                plan_frame(step.frame, eff_w, eff_h, runtime.clay)
            };

            let mut studio_ov = None;
            let mut capture_pass = false;
            match step.kind {
                FilmStepKind::CaptureSlot {
                    force_onboard_cam,
                    force_studio_orbit,
                    aov_mode,
                    replay_pass: rp,
                    ..
                } => {
                    capture_pass = true;
                    if force_onboard_cam {
                        p.view = FilmView::Onboard;
                        p.camera = cam_aboard(p.time);
                        p.car_time = p.time;
                        p.uniforms.film_meta.x = 0;
                        p.uniforms.grade.x = 1.0;
                    }
                    p.aov_mode = aov_mode;
                    p.replay_pass = rp;
                    studio_ov = force_studio_orbit;
                }
                FilmStepKind::Subframe { .. } => {}
            }

            let action = if runtime.export_phase == ExportPhase::ExecuteGpuStep {
                match step.kind {
                    FilmStepKind::CaptureSlot {
                        slot,
                        bake_onboard_stock,
                        ..
                    } => FilmGpuAction::CaptureSlot {
                        slot,
                        bake_onboard_stock,
                        present_last_finished: false,
                    },
                    FilmStepKind::Subframe {
                        subframe_idx,
                        total_subframes,
                        finalize,
                        ..
                    } => FilmGpuAction::Compose {
                        subframe_idx,
                        total_subframes,
                        finalize,
                        use_live_card: (481..=690).contains(&p.frame),
                        save_last_finished: false,
                    },
                }
            } else {
                FilmGpuAction::None
            };
            film_cfg.current_frame = p.frame;
            (p, studio_ov, action, capture_pass)
        } else {
            (
                runtime.active_plan,
                None,
                FilmGpuAction::None,
                false,
            )
        }
    } else {
        // Live interactive playback
        let f = film_cfg.current_frame.clamp(1, FILM_TOTAL_FRAMES);
        let clay = runtime.clay;
        let main_plan = plan_frame(f, eff_w, eff_h, clay);
        queue_live_jobs_for_frame(f, &main_plan, clay, &mut runtime, &mut film_cfg);

        if let Some(job) = runtime.live_jobs.first_mut() {
            let mut p = plan_frame(job.frame, eff_w, eff_h, clay);
            if job.force_onboard_cam {
                p.view = FilmView::Onboard;
                p.camera = cam_aboard(p.time);
                p.car_time = p.time;
                p.uniforms.film_meta.x = 0;
                p.uniforms.grade.x = 1.0;
            }
            p.aov_mode = job.aov_mode;
            p.replay_pass = job.replay_pass;
            let studio_ov = job.force_studio_orbit;
            let slot = job.slot;
            let bake = job.bake_onboard_stock;
            let action = if job.settle_ticks > 0 {
                job.settle_ticks -= 1;
                FilmGpuAction::CaptureSlot {
                    slot,
                    bake_onboard_stock: bake,
                    present_last_finished: true,
                }
            } else {
                runtime.live_jobs.remove(0);
                if runtime.live_jobs.is_empty() {
                    film_cfg.playing = runtime.live_saved_playing;
                }
                FilmGpuAction::CaptureSlot {
                    slot,
                    bake_onboard_stock: bake,
                    present_last_finished: true,
                }
            };
            (p, studio_ov, action, true)
        } else {
            let action = FilmGpuAction::Compose {
                subframe_idx: 0,
                total_subframes: 1,
                finalize: true,
                use_live_card: (481..=690).contains(&f),
                save_last_finished: true,
            };
            (main_plan, None, action, false)
        }
    };

    plan.uniforms.res_time_exp.w = plan.exposure;
    runtime.active_plan = plan;

    // Rasterize exact HDR Rgba16Float Keel title card for Beat 7 (blooms naturally through Diffusion!)
    if !is_capture_pass
        && plan.frame > 1230
        && !runtime.clay
        && plan.title_dim > 0.0
        && runtime.last_title_frame != plan.frame
    {
        runtime.last_title_frame = plan.frame;
        let (tw, th) = if eff_w >= 2560 {
            (1920usize, 1080usize)
        } else {
            (1280usize, 720usize)
        };
        gpu_state.title_tex = images.add(render_title_overlay_rgba16f(tw, th, plan.time));
    }

    let cam_near = if plan.view == FilmView::Macro { 0.015 } else { 0.04 };
    gpu_state.action = gpu_action;
    gpu_state.uniforms = plan.uniforms;
    gpu_state.cam_near = cam_near;

    // Drive @render-shaders's FilmRenderOverride (true linear HDR pass-through + real AOV modes + MotionBlur!)
    if let Some(fo) = film_override.as_deref_mut() {
        fo.aov_mode = plan.aov_mode;
        fo.bypass_wet_optics_tonemap = true;
        fo.hide_windscreen_and_wiper = plan.view != FilmView::Onboard;
        fo.hide_rain_volume = !plan.view.is_road();
        fo.live_motion_blur_shutter = if !is_export && !is_capture_pass {
            if plan.view.is_studio() {
                if plan.frame <= 480 { 0.0 } else { STUDIO_SHUTTER }
            } else {
                ROAD_SHUTTER
            }
        } else {
            0.0
        };
    }

    // Studio wireframe overlay for Beats 2-3 (matching f0442.jpg seat/cage/dash triangles)
    if let Some(sw) = studio_wire.as_deref_mut() {
        if !runtime.clay && !is_capture_pass && (391..=690).contains(&plan.frame) {
            let reveal = plan.uniforms.card_params.w;
            sw.override_enabled = Some(true);
            sw.color = Vec4::new(0.28, 0.36, 0.40, 0.14 + 0.14 * reveal);
        } else {
            sw.override_enabled = Some(false);
        }
    }

    // Drive shared CarState, CarViewOverride, CameraView, and ReplayPass
    *car_state = film_drive_to_car_state(plan.car_time, plan.rig_time, plan.view);
    *camera_view = CameraView::Onboard;
    *replay_pass = plan.replay_pass;

    *car_ov = match plan.view {
        FilmView::Chassis => CarViewOverride {
            force_studio_orbit: force_studio_orbit.or(Some(true)),
            force_exterior: Some(false),
            platen_travel: Some(StudioRigState::at_rig_time(plan.rig_time).travel),
        },
        FilmView::Rig | FilmView::Macro => CarViewOverride {
            force_studio_orbit: force_studio_orbit.or(Some(true)),
            force_exterior: Some(false),
            platen_travel: Some(0.0),
        },
        FilmView::Rebuild => CarViewOverride {
            // Rebuild stays on the Kestrel Forest road at body_pos (never teleporting the car
            // to Vec3::ZERO or hiding ForestRoot/PavementRoot on frame_1081!).
            force_studio_orbit: force_studio_orbit.or(Some(false)),
            force_exterior: Some(false),
            platen_travel: None,
        },
        FilmView::Onboard | FilmView::Forest | FilmView::WetTest => CarViewOverride {
            force_studio_orbit: force_studio_orbit.or(Some(false)),
            force_exterior: Some(false),
            platen_travel: None,
        },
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
            persp.near = cam_near;
            persp.far = if plan.view.is_studio() { 60.0 } else { 240.0 };
        }
    }
}

fn next_step_settle_ticks(runtime: &FilmRuntimeState) -> u32 {
    let Some(next) = runtime.step_queue.get(runtime.step_index) else {
        return 1;
    };
    let mut next_plan = if let Some(sp) = next.survey_plate {
        plan_survey_frame(sp, 1280, 720, runtime.clay)
    } else {
        plan_frame(next.frame, 1280, 720, runtime.clay)
    };
    match next.kind {
        FilmStepKind::CaptureSlot {
            force_onboard_cam,
            aov_mode,
            replay_pass,
            ..
        } => {
            if force_onboard_cam {
                next_plan.view = FilmView::Onboard;
            }
            next_plan.aov_mode = aov_mode;
            next_plan.replay_pass = replay_pass;
        }
        FilmStepKind::Subframe { subframe_idx, .. } if subframe_idx > 0 => {
            // Subsequent temporal shutter subframes share exact view/pass/AOV: 1 settle tick is plenty
            return 1;
        }
        FilmStepKind::Subframe { .. } => {}
    }

    let same_view = runtime.last_step_view == Some(next_plan.view);
    let same_pass = runtime.last_step_pass == Some(next_plan.replay_pass);
    let same_aov = runtime.last_step_aov == Some(next_plan.aov_mode);
    let close_frame = next.frame.abs_diff(runtime.last_step_frame) <= 2;
    if same_view && same_pass && same_aov && close_frame {
        1
    } else {
        5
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
                runtime.export_phase = ExportPhase::Warmup(6);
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
            } else if runtime.step_queue.is_empty() {
                runtime.export_phase = ExportPhase::Finished;
            } else {
                runtime.export_phase = ExportPhase::SettleStep(5);
            }
        }
        ExportPhase::SettleStep(n) => {
            if n <= 3 {
                let ready = readiness.as_deref().map(|r| r.is_ready()).unwrap_or(true);
                if !ready {
                    return;
                }
            }
            if n > 0 {
                runtime.export_phase = ExportPhase::SettleStep(n - 1);
            } else {
                runtime.export_phase = ExportPhase::ExecuteGpuStep;
            }
        }
        ExportPhase::ExecuteGpuStep => {
            let plan = runtime.active_plan;
            runtime.last_step_view = Some(plan.view);
            runtime.last_step_pass = Some(plan.replay_pass);
            runtime.last_step_aov = Some(plan.aov_mode);
            runtime.last_step_frame = plan.frame;

            let step = runtime.step_queue.get(runtime.step_index).copied();
            let needs_screenshot = matches!(
                step.map(|s| s.kind),
                Some(FilmStepKind::Subframe {
                    finalize: true,
                    save_output: true,
                    ..
                })
            );

            if needs_screenshot {
                runtime.export_phase = ExportPhase::AwaitScreenshot;
                let screenshot = match &runtime.offscreen_target {
                    Some(target) => Screenshot::image(target.clone()),
                    None => Screenshot::primary_window(),
                };
                commands
                    .spawn(screenshot)
                    .observe(on_film_frame_captured);
            } else {
                // Pure GPU slot capture or intermediate shutter accumulation subframe — zero Screenshot!
                runtime.step_index += 1;
                if runtime.step_index < runtime.step_queue.len() {
                    let ticks = next_step_settle_ticks(&runtime);
                    runtime.export_phase = ExportPhase::SettleStep(ticks);
                } else {
                    runtime.export_phase = ExportPhase::Finished;
                }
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
                let saved_count = runtime
                    .step_queue
                    .iter()
                    .filter(|s| {
                        matches!(
                            s.kind,
                            FilmStepKind::Subframe {
                                finalize: true,
                                save_output: true,
                                ..
                            }
                        )
                    })
                    .count();
                info!("COMPLETE film export frames={saved_count}");
                exit.write(AppExit::Success);
            }
            runtime.export_phase = ExportPhase::Inactive;
        }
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
    mut runtime: ResMut<FilmRuntimeState>,
) {
    let plan = runtime.active_plan;
    let step = runtime.step_queue.get(runtime.step_index).copied();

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
                    runtime.step_index += 1;
                    if runtime.step_index < runtime.step_queue.len() {
                        let ticks = next_step_settle_ticks(&runtime);
                        runtime.export_phase = ExportPhase::SettleStep(ticks);
                    } else {
                        runtime.export_phase = ExportPhase::Finished;
                    }
                    return;
                }
            };
            let w = dyn_img.width() as usize;
            let h = dyn_img.height() as usize;
            owned_rgba = dyn_img.into_raw();
            (w, h, &owned_rgba)
        };

    let rgb24 = rgba8_to_rgb24_fast(raw);

    if let Some(dir) = &film_cfg.export_dir {
        let filename = if let Some(sp) = step.and_then(|s| s.survey_plate) {
            format!("survey_{sp:03}.png")
        } else {
            format!("{:04}.png", plan.frame)
        };
        let out_path = dir.join(filename);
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

    runtime.step_index += 1;
    if runtime.step_index < runtime.step_queue.len() {
        let ticks = next_step_settle_ticks(&runtime);
        runtime.export_phase = ExportPhase::SettleStep(ticks);
    } else {
        runtime.export_phase = ExportPhase::Finished;
    }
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
        for ch in "WETLINErendered in Rust".chars().filter(|c| !c.is_whitespace()) {
            let mut seg_count = 0usize;
            glyph_strokes(ch, |_, _, _, _| seg_count += 1);
            assert!(seg_count > 0, "Keel glyph '{ch}' must have stroke segments");
        }
        let rgba = render_title_overlay_rgba8(320, 180, 44.0);
        let lit_pixels = rgba.chunks_exact(4).filter(|px| px[3] > 20).count();
        assert!(lit_pixels > 50, "expected Keel strokes to light pixels, got {lit_pixels}");
        let hdr = render_title_overlay_rgba16f(320, 180, 44.0);
        assert_eq!(hdr.texture_descriptor.format, TextureFormat::Rgba16Float);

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

    #[test]
    fn test_survey_plates_297() {
        assert_eq!(SURVEY_PLATES.len(), 297);
        let p1 = plan_survey_frame(1, 1920, 1080, false);
        assert_eq!(p1.view, FilmView::Forest);
        assert!((p1.exposure - 1.0).abs() < 1e-5);
        // Plate 35 gets 2.15x material exposure boost
        let p35 = plan_survey_frame(35, 1920, 1080, false);
        assert!((p35.exposure - 2.15).abs() < 1e-5);
        // Plate 170 is a 128x exposure bracket of plate 138
        let p170 = plan_survey_frame(170, 1920, 1080, false);
        assert_eq!(p170.frame, 138);
        assert!((p170.exposure - 128.0).abs() < 1e-4);
        // Plate 153 is instantaneous CHASSIS at F891
        let p153 = plan_survey_frame(153, 1920, 1080, false);
        assert_eq!(p153.view, FilmView::Chassis);
        assert!(p153.instantaneous);
        assert_eq!(p153.frame, 891);
    }
}
