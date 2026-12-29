//! Deterministic screenshot capture & snapshot loader for >=99% visual parity verification.
//!
//! Loads JSON snapshots written by `tools/capture_ref.mjs` (both the `{ "snapshot": { ... } }`
//! envelope and bare snapshot objects) and saves PNG screenshots via Bevy 0.20.1's
//! `Screenshot::primary_window()` + `save_to_disk`.

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::physics::Simulation;
use crate::post_and_passes::RenderReadiness;
use crate::types::{
    BestTime, CameraView, CaptureConfig, CarState, FilmConfig, GameMode, InputState,
    LAUNCH_DELAY_SECS, Quality, ReplayPass, SessionState, Settings,
};

pub struct CapturePlugin;

impl Plugin for CapturePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CaptureRuntime>()
            .add_systems(Startup, apply_snapshot_on_startup)
            .add_systems(PostStartup, enforce_snapshot_post_startup)
            .add_systems(PreUpdate, pin_snapshot_state)
            .add_systems(Update, drive_capture_lifecycle);
    }
}

#[derive(Resource, Default)]
struct CaptureRuntime {
    snapshot_applied: bool,
    expected_mode: Option<GameMode>,
    frozen_car: Option<CarState>,
    frozen_countdown: Option<f64>,
    frozen_lights: Option<u8>,
    frozen_replay_cursor: Option<f64>,
    frozen_replay_duration: Option<f64>,
    wait_frames: u32,
    warmup_remaining: u32,
    requested: bool,
    saved: Arc<AtomicBool>,
    post_save_frames: u32,
    output_path: Option<PathBuf>,
}

// Flexible partial deserializers matching `tools/capture_ref.mjs` output verbatim.
#[derive(Debug, Deserialize)]
struct RefEnvelope {
    shot: Option<String>,
    #[serde(rename = "lockedReplayTime")]
    locked_replay_time: Option<f64>,
    snapshot: Option<RefSnapshot>,
}

#[derive(Debug, Deserialize)]
struct RefSnapshot {
    mode: Option<String>,
    camera: Option<String>,
    pass: Option<String>,
    countdown: Option<f64>,
    best: Option<f64>,
    state: Option<CarState>,
    input: Option<RefInput>,
    settings: Option<RefSettings>,
    replay: Option<RefReplay>,
}

#[derive(Debug, Deserialize)]
struct RefInput {
    steer: Option<f64>,
    throttle: Option<f64>,
    brake: Option<f64>,
    handbrake: Option<bool>,
    sensitivity: Option<f64>,
    auto: Option<bool>,
    wiper: Option<u8>,
    shift: Option<i8>,
    reset: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RefSettings {
    quality: Option<String>,
    volume: Option<f32>,
    sensitivity: Option<f32>,
    fov: Option<f32>,
    auto: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct RefReplay {
    time: Option<f64>,
    duration: Option<f64>,
    playing: Option<bool>,
}

fn parse_mode(raw: &str) -> Option<GameMode> {
    match raw.to_ascii_lowercase().as_str() {
        "loading" => Some(GameMode::Loading),
        "title" => Some(GameMode::Title),
        "intro" => Some(GameMode::Intro),
        "countdown" => Some(GameMode::Countdown),
        "racing" => Some(GameMode::Racing),
        "pause" => Some(GameMode::Pause),
        "settings" => Some(GameMode::Settings),
        "controls" => Some(GameMode::Controls),
        "results" => Some(GameMode::Results),
        "replay" => Some(GameMode::Replay),
        "film" => Some(GameMode::Film),
        _ => None,
    }
}

fn parse_camera(raw: &str) -> Option<CameraView> {
    match raw.to_ascii_lowercase().as_str() {
        "onboard" => Some(CameraView::Onboard),
        "bonnet" => Some(CameraView::Bonnet),
        "chase" => Some(CameraView::Chase),
        _ => None,
    }
}

fn parse_pass(raw: &str) -> Option<ReplayPass> {
    match raw.to_ascii_lowercase().as_str() {
        "regular" => Some(ReplayPass::Regular),
        "clay" => Some(ReplayPass::Clay),
        "wireframe" => Some(ReplayPass::Wireframe),
        "normals" => Some(ReplayPass::Normals),
        "droplets" => Some(ReplayPass::Droplets),
        "road" => Some(ReplayPass::Road),
        "orbit" => Some(ReplayPass::Orbit),
        _ => None,
    }
}

fn parse_quality(raw: &str) -> Option<Quality> {
    match raw.to_ascii_lowercase().as_str() {
        "low" => Some(Quality::Low),
        "medium" => Some(Quality::Medium),
        "high" => Some(Quality::High),
        _ => None,
    }
}

fn load_snapshot_json(path: &Path) -> Result<(Option<String>, Option<f64>, RefSnapshot), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let val: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;

    if val.get("snapshot").is_some() {
        let env: RefEnvelope =
            serde_json::from_value(val).map_err(|e| format!("envelope {}: {e}", path.display()))?;
        let snap = env
            .snapshot
            .ok_or_else(|| format!("missing snapshot object in {}", path.display()))?;
        Ok((env.shot, env.locked_replay_time, snap))
    } else {
        let snap: RefSnapshot =
            serde_json::from_value(val).map_err(|e| format!("snapshot {}: {e}", path.display()))?;
        Ok((None, None, snap))
    }
}

fn compute_lights(mode: GameMode, countdown: f64, car_time: f64, car_clock: f64) -> u8 {
    let to_launch = if mode == GameMode::Replay {
        LAUNCH_DELAY_SECS - car_time
    } else {
        countdown
    };
    if to_launch > 0.0 {
        (1.0 + ((LAUNCH_DELAY_SECS - to_launch) * 5.0 / LAUNCH_DELAY_SECS).floor())
            .clamp(1.0, 5.0) as u8
    } else if mode != GameMode::Title && mode != GameMode::Settings && mode != GameMode::Controls && car_clock < 1.0 {
        6
    } else {
        0
    }
}

fn resolve_output_path(cfg: &CaptureConfig, inferred_shot: Option<&str>) -> Option<PathBuf> {
    let base = cfg.output_dir.as_ref()?;
    let stem = cfg
        .shot_name
        .as_deref()
        .or(inferred_shot)
        .or_else(|| cfg.target_pass.map(ReplayPass::as_str))
        .or_else(|| cfg.target_mode.map(GameMode::as_str))
        .unwrap_or("capture");
    let filename = if stem.to_ascii_lowercase().ends_with(".png") {
        stem.to_string()
    } else {
        format!("{stem}.png")
    };
    if base
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
    {
        Some(base.clone())
    } else {
        Some(base.join(filename))
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_snapshot_on_startup(
    cfg: Res<CaptureConfig>,
    film_cfg: Res<FilmConfig>,
    mut runtime: ResMut<CaptureRuntime>,
    mut car: ResMut<CarState>,
    mut input: ResMut<InputState>,
    mut settings: ResMut<Settings>,
    mut best: ResMut<BestTime>,
    mut camera: ResMut<CameraView>,
    mut pass: ResMut<ReplayPass>,
    mut session: ResMut<SessionState>,
    mut next_mode: ResMut<NextState<GameMode>>,
) {
    if film_cfg.enabled {
        return;
    }
    let mut inferred_shot: Option<String> = None;
    let mut resolved_mode = cfg.target_mode;

    if let Some(ref snap_path) = cfg.load_snapshot {
        match load_snapshot_json(snap_path) {
            Ok((shot, locked_replay_time, snap)) => {
                inferred_shot = shot.or_else(|| {
                    snap_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .map(str::to_string)
                });
                if let Some(s) = snap.state {
                    runtime.frozen_car = Some(s.clone());
                    *car = s;
                }
                if let Some(inp) = snap.input {
                    if let Some(v) = inp.steer {
                        input.steer = v;
                    }
                    if let Some(v) = inp.throttle {
                        input.throttle = v;
                    }
                    if let Some(v) = inp.brake {
                        input.brake = v;
                    }
                    if let Some(v) = inp.handbrake {
                        input.handbrake = v;
                    }
                    if let Some(v) = inp.sensitivity {
                        input.sensitivity = v;
                    }
                    if let Some(v) = inp.auto {
                        input.auto = v;
                    }
                    if let Some(v) = inp.wiper {
                        input.wiper = v;
                    }
                    if let Some(v) = inp.shift {
                        input.shift = v;
                    }
                    if let Some(v) = inp.reset {
                        input.reset = v;
                    }
                }
                if let Some(st) = snap.settings {
                    if let Some(q) = st.quality.as_deref().and_then(parse_quality) {
                        settings.quality = q;
                    }
                    if let Some(v) = st.volume {
                        settings.volume = v.clamp(0.0, 1.0);
                    }
                    if let Some(v) = st.sensitivity {
                        settings.sensitivity = v.clamp(0.4, 1.6);
                    }
                    if let Some(v) = st.fov {
                        settings.fov = v.clamp(64.0, 92.0);
                    }
                    if let Some(v) = st.auto {
                        settings.auto = v;
                    }
                }
                if snap.best.is_some() {
                    best.seconds = snap.best;
                }
                if let Some(c) = snap.camera.as_deref().and_then(parse_camera) {
                    *camera = c;
                }
                if let Some(p) = snap.pass.as_deref().and_then(parse_pass) {
                    *pass = p;
                }
                if let Some(cd) = snap.countdown {
                    session.countdown = cd;
                    runtime.frozen_countdown = Some(cd);
                }
                if let Some(rep) = snap.replay {
                    let cur = rep.time.or(locked_replay_time).unwrap_or(0.0);
                    let dur = rep.duration.unwrap_or(car.time);
                    session.replay_cursor = cur;
                    session.replay_duration = dur;
                    session.replay_playing = rep.playing.unwrap_or(false);
                    runtime.frozen_replay_cursor = Some(cur);
                    runtime.frozen_replay_duration = Some(dur);
                } else if let Some(lt) = locked_replay_time {
                    let dur = car.time.max(lt);
                    session.replay_cursor = lt;
                    session.replay_duration = dur;
                    session.replay_playing = false;
                    runtime.frozen_replay_cursor = Some(lt);
                    runtime.frozen_replay_duration = Some(dur);
                }
                if resolved_mode.is_none() {
                    resolved_mode = snap.mode.as_deref().and_then(parse_mode);
                }
                let active_mode = resolved_mode.unwrap_or(GameMode::Title);
                // NOTE: `snap.view.lamps` is the steering-wheel RPM shift-LED count (0..12),
                // NOT the 5-lamp start gantry lights — always compute gantry lights per `main.ts:288`.
                let lights = compute_lights(active_mode, session.countdown, car.time, car.clock);
                session.lights = lights;
                runtime.frozen_lights = Some(lights);
                info!(
                    "Loaded capture snapshot {} (mode={}, cam={}, pass={}, s={:.2})",
                    snap_path.display(),
                    active_mode.as_str(),
                    camera.as_str(),
                    pass.as_str(),
                    car.s
                );
            }
            Err(err) => {
                error!("Failed to load snapshot: {err}");
            }
        }
    }

    // Explicit CLI flags override snapshot values.
    if let Some(c) = cfg.target_camera {
        *camera = c;
    }
    if let Some(p) = cfg.target_pass {
        *pass = p;
    }
    if let Some(m) = resolved_mode {
        next_mode.set(m);
    }

    runtime.expected_mode = resolved_mode;
    runtime.output_path = resolve_output_path(&cfg, inferred_shot.as_deref());
    // Count these warmup frames AFTER RenderReadiness::is_ready() so all async
    // pipelines (pbr, pavement, foliage_mist, wet_optics) finish compiling first.
    runtime.warmup_remaining = cfg.warmup_frames.max(8);
    runtime.wait_frames = 0;
    runtime.snapshot_applied = true;
}

fn enforce_snapshot_post_startup(
    cfg: Res<CaptureConfig>,
    runtime: Res<CaptureRuntime>,
    mut car: ResMut<CarState>,
    mut sim: Option<ResMut<Simulation>>,
    mut session: ResMut<SessionState>,
) {
    if cfg.load_snapshot.is_none() {
        return;
    }
    // `physics::init_physics` also runs in `Startup` and overwrites `CarState` to s=0.
    // Re-apply the loaded snapshot in `PostStartup` to both `CarState` and `Simulation`.
    if let Some(ref frozen) = runtime.frozen_car {
        *car = frozen.clone();
        if let Some(ref mut s) = sim {
            s.state = frozen.clone();
        }
    }
    if let Some(cd) = runtime.frozen_countdown {
        session.countdown = cd;
    }
    if let Some(l) = runtime.frozen_lights {
        session.lights = l;
    }
    if let Some(cur) = runtime.frozen_replay_cursor {
        session.replay_cursor = cur;
    }
    if let Some(dur) = runtime.frozen_replay_duration {
        session.replay_duration = dur;
    }
}

fn pin_snapshot_state(
    cfg: Res<CaptureConfig>,
    runtime: Res<CaptureRuntime>,
    mut car: ResMut<CarState>,
    mut sim: Option<ResMut<Simulation>>,
    mut session: ResMut<SessionState>,
) {
    if cfg.load_snapshot.is_none() {
        return;
    }
    // Keep camera orbit clocks deterministic while waiting for async pipelines to compile.
    session.title_time = 0.0;
    session.orbit_time = 0.0;
    session.replay_playing = false;
    if let Some(ref frozen) = runtime.frozen_car {
        *car = frozen.clone();
        if let Some(ref mut s) = sim {
            s.state = frozen.clone();
        }
    }
    if let Some(cd) = runtime.frozen_countdown {
        session.countdown = cd;
    }
    if let Some(l) = runtime.frozen_lights {
        session.lights = l;
    }
    if let Some(cur) = runtime.frozen_replay_cursor {
        session.replay_cursor = cur;
    }
    if let Some(dur) = runtime.frozen_replay_duration {
        session.replay_duration = dur;
    }
}

fn drive_capture_lifecycle(
    mut commands: Commands,
    cfg: Res<CaptureConfig>,
    film_cfg: Res<FilmConfig>,
    mode: Res<State<GameMode>>,
    readiness: Option<Res<RenderReadiness>>,
    mut runtime: ResMut<CaptureRuntime>,
    mut exit: MessageWriter<AppExit>,
) {
    if film_cfg.enabled || *mode.get() == GameMode::Film || !runtime.snapshot_applied {
        return;
    }
    let Some(out_path) = runtime.output_path.clone() else {
        return;
    };

    if runtime.requested {
        if runtime.saved.load(Ordering::Acquire) {
            runtime.post_save_frames += 1;
            if cfg.exit_after_capture && runtime.post_save_frames >= 2 {
                info!("Screenshot saved to {}; exiting.", out_path.display());
                exit.write(AppExit::Success);
            }
        }
        return;
    }

    // Wait until the requested or snapshot-derived state transition completes.
    if let Some(target) = runtime.expected_mode
        && *mode.get() != target
    {
        return;
    }

    // Wait for async shader/pipeline compilation (including WetOptics) to finish.
    if let Some(ref r) = readiness
        && !r.is_ready()
    {
        runtime.wait_frames += 1;
        if runtime.wait_frames.is_multiple_of(120) {
            info!(
                "Waiting for render pipelines (frame {}, ready={}, pending={}, wet_optics={})",
                runtime.wait_frames,
                r.ready_pipelines(),
                r.pending_pipelines(),
                r.wet_optics_ready()
            );
        }
        if runtime.wait_frames < 900 {
            return;
        }
        warn!(
            "Proceeding with capture after {} frames (ready={}, pending={}, wet_optics={})",
            runtime.wait_frames,
            r.ready_pipelines(),
            r.pending_pipelines(),
            r.wet_optics_ready()
        );
    }

    if runtime.warmup_remaining > 0 {
        runtime.warmup_remaining -= 1;
        return;
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }

    runtime.requested = true;
    let saved_flag = runtime.saved.clone();
    let mut save_cb = save_to_disk(out_path.clone());
    let path_for_log = out_path.clone();

    info!("Capturing screenshot to {}", path_for_log.display());
    commands
        .spawn(Screenshot::primary_window())
        .observe(move |event: On<ScreenshotCaptured>| {
            save_cb(event);
            saved_flag.store(true, Ordering::Release);
            info!("Capture observer wrote {}", path_for_log.display());
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_reference_snapshot_envelope_if_present() {
        let p = Path::new("ref_captures/pass_regular.json");
        if !p.exists() {
            return;
        }
        let (shot, locked, snap) = load_snapshot_json(p).expect("valid ref snapshot");
        assert_eq!(shot.as_deref(), Some("pass_regular"));
        assert!(locked.unwrap_or(0.0) > 100.0);
        let st = snap.state.expect("CarState present");
        assert!((st.s - 2729.9579).abs() < 0.01);
        assert_eq!(st.wheels.len(), 4);
        assert_eq!(snap.pass.as_deref(), Some("regular"));
        assert_eq!(snap.camera.as_deref(), Some("onboard"));
    }
}
