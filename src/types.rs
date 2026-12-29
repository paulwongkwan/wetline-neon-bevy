//! Shared domain types, enums, Bevy States, and Resources for WETLINE (SS4 Kestrel Forest).
//!
//! Coordinates follow Bevy / Three.js Y-up right-handed conventions:
//! - `+s` forward along the stage centreline from `-Z`
//! - `+d` to driver's right
//! - Positive `yaw` turns right (around `+Y`, so forward = `(sin(yaw), 0, -cos(yaw))`)
//!
//! Wheel order everywhere: `[FL, FR, RL, RR]`.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Stage / vehicle constants shared across modules (mirrors stage.ts / physics.ts)
// ---------------------------------------------------------------------------

pub const STAGE_MIN_S: f64 = -60.0;
pub const STAGE_MAX_S: f64 = 3950.0;
pub const STAGE_LENGTH_FINISH_S: f64 = 3780.0;
pub const STAGE_STOP_S: f64 = 3870.0;
pub const STAGE_HALF_WIDTH: f64 = 2.65;
pub const STAGE_FILM_START_S: f64 = 2500.0;
pub const STAGE_KM7_S: f64 = STAGE_FILM_START_S + 98.4;
pub const STAGE_JUNCTION_S: f64 = STAGE_FILM_START_S + 109.6;
pub const STAGE_HAIRPIN_RIGHT_S: f64 = STAGE_FILM_START_S + 244.436874;
pub const STAGE_HAIRPIN_LEFT_S: f64 = 1150.0;
pub const STAGE_SPLASH_S: f64 = 1860.0;
pub const STAGE_CREST_S: f64 = STAGE_FILM_START_S + 1122.367622;
pub const STAGE_SPLITS_S: [f64; 2] = [1310.0, 2530.0];

pub const LAUNCH_DELAY_SECS: f64 = 3.0;
pub const PHYSICS_DT: f64 = 1.0 / 240.0;
pub const REPLAY_CAPTURE_TICKS: u64 = 8; // 30 Hz snapshots
pub const WIPER_PARK_ANGLE: f64 = -1.3;

pub const FILM_TOTAL_FRAMES: u32 = 1350;
pub const FILM_FPS: u32 = 30;
pub const FILM_DURATION_SECS: f64 = FILM_TOTAL_FRAMES as f64 / FILM_FPS as f64;
pub const FILM_BEAT_ENDS: [u32; 7] = [390, 480, 690, 870, 1050, 1230, 1350];

// ---------------------------------------------------------------------------
// Game mode state machine (mirrors main.ts `Mode`)
// ---------------------------------------------------------------------------

#[derive(States, Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GameMode {
    #[default]
    Loading,
    Title,
    Intro,
    Countdown,
    Racing,
    Pause,
    Settings,
    Controls,
    Results,
    Replay,
    Film,
}

impl GameMode {
    pub fn as_str(self) -> &'static str {
        match self {
            GameMode::Loading => "loading",
            GameMode::Title => "title",
            GameMode::Intro => "intro",
            GameMode::Countdown => "countdown",
            GameMode::Racing => "racing",
            GameMode::Pause => "pause",
            GameMode::Settings => "settings",
            GameMode::Controls => "controls",
            GameMode::Results => "results",
            GameMode::Replay => "replay",
            GameMode::Film => "film",
        }
    }
}

/// Which menu opened Settings / Controls so Back returns to the right place.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParentMenu {
    #[default]
    Title,
    Pause,
}

/// Active driving phase suspended while paused.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SuspendedMode {
    #[default]
    Countdown,
    Racing,
}

// ---------------------------------------------------------------------------
// Camera, replay pass, and quality enums (mirrors view.ts)
// ---------------------------------------------------------------------------

#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CameraView {
    #[default]
    Onboard,
    Bonnet,
    Chase,
}

impl CameraView {
    pub const ALL: [CameraView; 3] = [CameraView::Onboard, CameraView::Bonnet, CameraView::Chase];

    pub fn next(self) -> Self {
        match self {
            CameraView::Onboard => CameraView::Bonnet,
            CameraView::Bonnet => CameraView::Chase,
            CameraView::Chase => CameraView::Onboard,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CameraView::Onboard => "onboard",
            CameraView::Bonnet => "bonnet",
            CameraView::Chase => "chase",
        }
    }
}

#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReplayPass {
    #[default]
    Regular,
    Clay,
    Wireframe,
    Normals,
    Droplets,
    Road,
    Orbit,
}

impl ReplayPass {
    pub const ALL: [ReplayPass; 7] = [
        ReplayPass::Regular,
        ReplayPass::Clay,
        ReplayPass::Wireframe,
        ReplayPass::Normals,
        ReplayPass::Droplets,
        ReplayPass::Road,
        ReplayPass::Orbit,
    ];

    pub fn index(self) -> usize {
        match self {
            ReplayPass::Regular => 0,
            ReplayPass::Clay => 1,
            ReplayPass::Wireframe => 2,
            ReplayPass::Normals => 3,
            ReplayPass::Droplets => 4,
            ReplayPass::Road => 5,
            ReplayPass::Orbit => 6,
        }
    }

    pub fn from_index(i: usize) -> Self {
        Self::ALL[i % Self::ALL.len()]
    }

    pub fn next(self) -> Self {
        Self::from_index(self.index() + 1)
    }

    pub fn prev(self) -> Self {
        Self::from_index(self.index() + Self::ALL.len() - 1)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ReplayPass::Regular => "regular",
            ReplayPass::Clay => "clay",
            ReplayPass::Wireframe => "wireframe",
            ReplayPass::Normals => "normals",
            ReplayPass::Droplets => "droplets",
            ReplayPass::Road => "road",
            ReplayPass::Orbit => "orbit",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ReplayPass::Regular => "Final",
            ReplayPass::Clay => "Clay",
            ReplayPass::Wireframe => "Wireframe",
            ReplayPass::Normals => "Normals",
            ReplayPass::Droplets => "Droplets",
            ReplayPass::Road => "Water film",
            ReplayPass::Orbit => "Chassis",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quality {
    Low,
    #[default]
    Medium,
    High,
}

impl Quality {
    pub fn pixel_budget(self) -> u32 {
        match self {
            Quality::Low => 960,
            Quality::Medium => 1440,
            Quality::High => 1920,
        }
    }

    pub fn detail_scale(self) -> f32 {
        match self {
            Quality::Low => 0.72,
            Quality::Medium => 0.90,
            Quality::High => 1.0,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Quality::Low => "low",
            Quality::Medium => "medium",
            Quality::High => "high",
        }
    }
}

// ---------------------------------------------------------------------------
// Persisted user settings (mirrors settings.ts)
// ---------------------------------------------------------------------------

#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    pub quality: Quality,
    /// 0.0..=1.0
    pub volume: f32,
    /// 0.4..=1.6
    pub sensitivity: f32,
    /// Horizontal FOV in degrees, 64.0..=92.0
    pub fov: f32,
    /// Automatic gearbox when true, manual when false
    pub auto: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            quality: Quality::Medium,
            volume: 0.75,
            sensitivity: 1.0,
            fov: 74.0,
            auto: true,
        }
    }
}

#[derive(Resource, Debug, Clone, Default, Serialize, Deserialize)]
pub struct BestTime {
    pub seconds: Option<f64>,
}

// ---------------------------------------------------------------------------
// Input & controls (mirrors input.ts / physics.ts `DriveInput`)
// ---------------------------------------------------------------------------

#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputState {
    /// Positive turns right, [-1.0, 1.0]
    pub steer: f64,
    /// [0.0, 1.0]
    pub throttle: f64,
    /// [0.0, 1.0]
    pub brake: f64,
    pub handbrake: bool,
    pub sensitivity: f64,
    pub auto: bool,
    /// 0 = off, 1 = intermittent, 2 = fast
    pub wiper: u8,
    /// -1 downshift, 0 none, +1 upshift (consumed per tick)
    pub shift: i8,
    /// Reset request (consumed per tick)
    pub reset: bool,
    /// True when the last control input came from a gamepad
    #[serde(default)]
    pub uses_pad: bool,
    #[serde(default)]
    pub gamepad_connected: bool,
}

impl Default for InputState {
    fn default() -> Self {
        Self {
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
        }
    }
}

// ---------------------------------------------------------------------------
// Vehicle simulation state (mirrors physics.ts `Wheel` and `DriveState`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WheelState {
    pub spring: f64,
    pub load: f64,
    pub spin: f64,
    pub slip: f64,
    pub steer: f64,
    pub gravel: f64,
    pub puddle: f64,
    #[serde(rename = "rimSpeed")]
    pub rim_speed: f64,
}

impl Default for WheelState {
    fn default() -> Self {
        Self {
            spring: 0.0,
            load: 1.0,
            spin: 0.0,
            slip: 0.0,
            steer: 0.0,
            gravel: 0.0,
            puddle: 0.0,
            rim_speed: 0.0,
        }
    }
}

#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarState {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub s: f64,
    pub d: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub roll: f64,
    #[serde(rename = "yawRate")]
    pub yaw_rate: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub speed: f64,
    pub steer: f64,
    pub throttle: f64,
    pub brake: f64,
    pub handbrake: bool,
    /// -1 reverse, 1..=5 forward gears
    pub gear: i32,
    pub rpm: f64,
    #[serde(rename = "waterTemp")]
    pub water_temp: f64,
    #[serde(rename = "oilTemp")]
    pub oil_temp: f64,
    pub wheels: [WheelState; 4],
    pub load: f64,
    pub gravel: f64,
    pub mud: f64,
    pub puddle: f64,
    pub slip: f64,
    pub air: f64,
    pub wiper: u8,
    #[serde(rename = "wiperAngle")]
    pub wiper_angle: f64,
    pub time: f64,
    pub clock: f64,
    pub splits: Vec<f64>,
    pub penalty: f64,
    #[serde(rename = "penaltyAt")]
    pub penalty_at: f64,
    pub reason: String,
    pub bent: Vec<usize>,
    pub resets: u32,
    pub damage: f64,
    pub offroad: f64,
    pub hit: f64,
    pub finished: bool,
    pub finish: f64,
    pub stopped: bool,
}

impl Default for CarState {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            s: 0.0,
            d: 0.0,
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            yaw_rate: 0.0,
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            speed: 0.0,
            steer: 0.0,
            throttle: 0.0,
            brake: 0.0,
            handbrake: false,
            gear: 1,
            rpm: 1130.0,
            water_temp: 91.0,
            oil_temp: 104.0,
            wheels: [WheelState::default(); 4],
            load: 1.0,
            gravel: 0.0,
            mud: 0.0,
            puddle: 0.0,
            slip: 0.0,
            air: 0.0,
            wiper: 1,
            wiper_angle: WIPER_PARK_ANGLE,
            time: 0.0,
            clock: 0.0,
            splits: Vec::new(),
            penalty: 0.0,
            penalty_at: -100.0,
            reason: String::new(),
            bent: Vec::new(),
            resets: 0,
            damage: 0.0,
            offroad: 0.0,
            hit: 0.0,
            finished: false,
            finish: 0.0,
            stopped: false,
        }
    }
}

/// Snapshot stored in the 30 Hz replay ring buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayFrame {
    pub time: f64,
    pub state: CarState,
}

/// Live countdown / start-lamp / replay cursor timing state.
#[derive(Resource, Debug, Clone, Default)]
pub struct SessionState {
    /// Seconds remaining on the 3s start countdown
    pub countdown: f64,
    /// 0 = hidden, 1..=5 = red lamps lit, 6 = GO green
    pub lights: u8,
    /// Current playback cursor inside replay buffer (seconds)
    pub replay_cursor: f64,
    pub replay_duration: f64,
    pub replay_playing: bool,
    /// Elapsed visual clock for title camera orbit
    pub title_time: f64,
    /// Elapsed visual clock for studio chassis orbit
    pub orbit_time: f64,
    /// Whether the 5s Seedance intro has already played in this session
    pub intro_played: bool,
    /// Active fault injection query mode ("input", "road", "camera")
    pub fault: Option<String>,
    /// Loading progress 0.0..=1.0
    pub load_progress: f32,
    pub load_label: String,
    /// Latest measured FPS
    pub fps: f32,
}

// ---------------------------------------------------------------------------
// Stage data structures (mirrors stage.ts)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RoadPoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f64,
    pub s: f64,
    pub d: f64,
    pub grade: f64,
    pub curve: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PropKind {
    Tree,
    Post,
    Km,
    Arrow,
    Gate,
    Start,
    Finish,
    Stop,
    Split,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageProp {
    pub point: RoadPoint,
    pub kind: PropKind,
    pub id: usize,
    pub radius: f64,
    pub scale: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaceNote {
    pub s: f64,
    pub text: String,
    pub speed: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceSample {
    pub water: f64,
    pub gravel: f64,
    pub mud: f64,
    pub grip: f64,
    pub puddle: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaterPool {
    pub s: f64,
    pub d: f64,
    pub rx: f64,
    pub rz: f64,
}

#[derive(Resource, Debug, Clone, Serialize, Deserialize)]
pub struct StageMetrics {
    pub length: f64,
    pub stop: f64,
    #[serde(rename = "halfWidth")]
    pub half_width: f64,
    pub splits: Vec<f64>,
    pub notes: Vec<PaceNote>,
    pub km: f64,
    pub junction: f64,
    pub hairpin: f64,
    #[serde(rename = "leftHairpin")]
    pub left_hairpin: f64,
    pub splash: f64,
    pub crest: f64,
}

impl Default for StageMetrics {
    fn default() -> Self {
        Self {
            length: STAGE_LENGTH_FINISH_S,
            stop: STAGE_STOP_S,
            half_width: STAGE_HALF_WIDTH,
            splits: STAGE_SPLITS_S.to_vec(),
            notes: Vec::new(),
            km: STAGE_KM7_S,
            junction: STAGE_JUNCTION_S,
            hairpin: STAGE_HAIRPIN_RIGHT_S,
            left_hairpin: STAGE_HAIRPIN_LEFT_S,
            splash: STAGE_SPLASH_S,
            crest: STAGE_CREST_S,
        }
    }
}

// ---------------------------------------------------------------------------
// Film mode & deterministic capture configuration
// ---------------------------------------------------------------------------

#[derive(Resource, Debug, Clone, Serialize, Deserialize)]
pub struct FilmConfig {
    /// Start in film playback mode instead of title screen
    pub enabled: bool,
    /// First 1-indexed frame to play/export (1..=1350)
    pub start_frame: u32,
    /// Last 1-indexed frame inclusive (1..=1350)
    pub end_frame: u32,
    /// Current 1-indexed film frame
    pub current_frame: u32,
    /// Playback framerate (default 30)
    pub fps: u32,
    pub playing: bool,
    /// Optional output directory for PNG frames / stills
    pub export_dir: Option<PathBuf>,
    /// Optional output MP4 path encoded via ffmpeg
    pub export_mp4: Option<PathBuf>,
    /// Optional output WAV path for the 45s soundtrack
    pub export_wav: Option<PathBuf>,
    /// Output width/height (e.g. 1280x720, 1920x1080, 3840x2160)
    pub width: u32,
    pub height: u32,
}

impl Default for FilmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            start_frame: 1,
            end_frame: FILM_TOTAL_FRAMES,
            current_frame: 1,
            fps: FILM_FPS,
            playing: false,
            export_dir: None,
            export_mp4: None,
            export_wav: None,
            width: 1280,
            height: 720,
        }
    }
}

#[derive(Resource, Debug, Clone, Serialize, Deserialize)]
pub struct CaptureConfig {
    /// Optional directory to save deterministic verification screenshots
    pub output_dir: Option<PathBuf>,
    /// Optional mode to jump straight into for screenshot capture
    pub target_mode: Option<GameMode>,
    /// Optional camera view to force for screenshot capture
    pub target_camera: Option<CameraView>,
    /// Optional replay pass to force for screenshot capture
    pub target_pass: Option<ReplayPass>,
    /// Optional snapshot JSON file (from `tools/capture_ref.mjs`) to reproduce exact pose
    pub load_snapshot: Option<PathBuf>,
    /// Exit after saving requested captures
    pub exit_after_capture: bool,
    /// Requested window width/height
    pub width: u32,
    pub height: u32,
    /// Number of warm-up frames before taking screenshot
    pub warmup_frames: u32,
    /// Active screenshot filename stem
    pub shot_name: Option<String>,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            output_dir: None,
            target_mode: None,
            target_camera: None,
            target_pass: None,
            load_snapshot: None,
            exit_after_capture: false,
            width: 1280,
            height: 720,
            warmup_frames: 6,
            shot_name: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Diagnostic snapshot (mirrors `window.wetline.snapshot()`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewStatsSnapshot {
    pub backend: String,
    pub camera: String,
    pub mismatches: u64,
    pub frames: u64,
    pub pass: String,
    pub drops: u32,
    pub cleared: u32,
    pub mud: u32,
    pub gear: i32,
    pub width: u32,
    pub height: u32,
    pub fov: f32,
}

impl Default for ViewStatsSnapshot {
    fn default() -> Self {
        Self {
            backend: "wgpu".to_string(),
            camera: "title".to_string(),
            mismatches: 0,
            frames: 0,
            pass: "regular".to_string(),
            drops: 0,
            cleared: 0,
            mud: 0,
            gear: 1,
            width: 1280,
            height: 720,
            fov: 74.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplaySnapshotInfo {
    pub time: f64,
    pub duration: f64,
    pub playing: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotData {
    pub mode: String,
    pub camera: String,
    pub pass: String,
    pub countdown: f64,
    pub best: Option<f64>,
    pub fps: f32,
    pub state: CarState,
    pub input: InputState,
    pub settings: Settings,
    pub stage: StageMetrics,
    pub gates: Vec<RoadPoint>,
    pub road: RoadPoint,
    pub view: ViewStatsSnapshot,
    pub replay: ReplaySnapshotInfo,
    pub gamepad: bool,
    pub fault: Option<String>,
}
