//! WETLINE — SS4 Kestrel Forest (Rust / Bevy 0.20.1 port of both the game and the 45s film).

use bevy::asset::AssetPlugin;
use bevy::prelude::*;
use bevy::window::{Window, WindowPlugin, WindowResolution};
use clap::Parser;
use std::path::{Path, PathBuf};

pub mod audio;
pub mod baked_light;
pub mod capture;
pub mod car;
pub mod control_props;
pub mod film;
pub mod forest;
pub mod hud;
pub mod input;
pub mod pavement;
pub mod physics;
pub mod post_and_passes;
pub mod settings;
pub mod stage;
pub mod types;
pub mod windscreen;

use types::{
    BestTime, CameraView, CaptureConfig, CarState, FilmConfig, GameMode, InputState, ParentMenu,
    ReplayPass, SessionState, Settings, StageMetrics, SuspendedMode,
};

#[derive(Parser, Debug)]
#[command(name = "wetline", about = "WETLINE — SS4 Kestrel Forest (game & 45s film)")]
struct Cli {
    /// Launch directly in the 45-second Film playback / export mode
    #[arg(long)]
    film: bool,

    /// Film frame range (e.g. "1-1350", "85", or "1,85,130")
    #[arg(long)]
    frames: Option<String>,

    /// Export the 23 proof stills matching reference/film/stills/
    #[arg(long)]
    film_stills: bool,

    /// Export directory for film frames or capture screenshots
    #[arg(long)]
    out: Option<PathBuf>,

    /// Optional MP4 export path (requires ffmpeg on PATH)
    #[arg(long)]
    export_mp4: Option<PathBuf>,

    /// Optional WAV export path for the 45s film soundtrack
    #[arg(long)]
    export_wav: Option<PathBuf>,

    /// Window / render resolution, e.g. 1280x720, 1920x1080, 3840x2160
    #[arg(long, default_value = "1280x720")]
    resolution: String,

    /// Deterministic capture mode: load a JSON snapshot from tools/capture_ref.mjs
    #[arg(long)]
    snapshot: Option<PathBuf>,

    /// Output PNG path/directory for screenshot capture mode
    #[arg(long)]
    capture_dir: Option<PathBuf>,

    /// Screenshot name stem (used with --capture-dir)
    #[arg(long)]
    shot_name: Option<String>,

    /// Force starting mode (title, settings, controls, countdown, racing, pause, results, replay, film)
    #[arg(long)]
    mode: Option<String>,

    /// Force camera (onboard, bonnet, chase)
    #[arg(long)]
    camera: Option<String>,

    /// Force replay pass (regular, clay, wireframe, normals, droplets, road, orbit)
    #[arg(long)]
    pass: Option<String>,

    /// Exit automatically after saving captures or exporting film
    #[arg(long)]
    exit_after: bool,

    /// Optional fault injection flag (input, road, camera)
    #[arg(long)]
    fault: Option<String>,
}

fn parse_resolution(raw: &str) -> (u32, u32) {
    if let Some((w, h)) = raw.split_once('x').or_else(|| raw.split_once('X'))
        && let (Ok(w), Ok(h)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>())
        && w >= 64
        && h >= 64
    {
        return (w, h);
    }
    (1280, 720)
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

fn parse_frame_range(raw: &str) -> (u32, u32) {
    let mut min_f = u32::MAX;
    let mut max_f = 0u32;
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-')
            && let (Ok(start), Ok(end)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
        {
            let start = start.clamp(1, types::FILM_TOTAL_FRAMES);
            let end = end.clamp(start, types::FILM_TOTAL_FRAMES);
            min_f = min_f.min(start);
            max_f = max_f.max(end);
        } else if let Ok(single) = part.parse::<u32>() {
            let f = single.clamp(1, types::FILM_TOTAL_FRAMES);
            min_f = min_f.min(f);
            max_f = max_f.max(f);
        }
    }
    if min_f <= max_f {
        (min_f, max_f)
    } else {
        (1, types::FILM_TOTAL_FRAMES)
    }
}

/// When `wetline.exe` is launched directly (e.g. double-clicked inside `target/debug/` or
/// `target/release/`), locate the parent folder containing `assets/`, make it the CWD for
/// direct `std::fs::read("assets/...")` calls, and return the absolute `assets` path for
/// Bevy's `AssetPlugin` (which otherwise resolves relative to `current_exe().parent()`).
fn ensure_asset_working_dir() -> PathBuf {
    if Path::new("assets").is_dir() {
        return std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("assets");
    }
    if let Ok(exe_path) = std::env::current_exe() {
        for ancestor in exe_path.ancestors().skip(1) {
            let candidate = ancestor.join("assets");
            if candidate.is_dir() {
                let _ = std::env::set_current_dir(ancestor);
                return candidate;
            }
        }
    }
    PathBuf::from("assets")
}

fn main() {
    let assets_dir = ensure_asset_working_dir();
    let cli = Cli::parse();
    let (width, height) = parse_resolution(&cli.resolution);

    let (start_frame, end_frame) = cli
        .frames
        .as_deref()
        .map(parse_frame_range)
        .unwrap_or((1, types::FILM_TOTAL_FRAMES));

    let film_enabled = cli.film || cli.film_stills;
    let film_cfg = FilmConfig {
        enabled: film_enabled,
        start_frame,
        end_frame,
        current_frame: start_frame,
        export_dir: cli.out.clone(),
        export_mp4: cli.export_mp4.clone(),
        export_wav: cli.export_wav.clone(),
        width,
        height,
        ..FilmConfig::default()
    };

    let capture_cfg = CaptureConfig {
        // Never let `--out` in `--film` mode activate CapturePlugin's early-exit screenshotter.
        output_dir: if film_enabled {
            cli.capture_dir.clone()
        } else {
            cli.capture_dir.clone().or_else(|| cli.out.clone())
        },
        target_mode: cli.mode.as_deref().and_then(parse_mode),
        target_camera: cli.camera.as_deref().and_then(parse_camera),
        target_pass: cli.pass.as_deref().and_then(parse_pass),
        load_snapshot: cli.snapshot.clone(),
        exit_after_capture: cli.exit_after,
        width,
        height,
        shot_name: cli.shot_name.clone(),
        ..CaptureConfig::default()
    };

    let session = SessionState {
        fault: cli.fault.clone(),
        ..SessionState::default()
    };

    let mut app = App::new();

    app.add_plugins(
        DefaultPlugins
            .set(AssetPlugin {
                file_path: assets_dir.to_string_lossy().into_owned(),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "WETLINE — SS4 Kestrel Forest".to_string(),
                    resolution: WindowResolution::new(width, height).with_scale_factor_override(1.0),
                    resizable: true,
                    ..default()
                }),
                ..default()
            }),
    )
    .init_state::<GameMode>()
    .init_resource::<ParentMenu>()
    .init_resource::<SuspendedMode>()
    .init_resource::<CameraView>()
    .init_resource::<ReplayPass>()
    .init_resource::<Settings>()
    .init_resource::<BestTime>()
    .init_resource::<InputState>()
    .init_resource::<CarState>()
    .init_resource::<StageMetrics>()
    .insert_resource(session)
    .insert_resource(film_cfg)
    .insert_resource(capture_cfg)
    .add_plugins((
        stage::StagePlugin,
        baked_light::BakedLightPlugin,
        physics::PhysicsPlugin,
        settings::SettingsPlugin,
        input::InputPlugin,
        hud::HudPlugin,
        audio::AudioPlugin,
        car::CarPlugin,
    ))
    .add_plugins((
        forest::ForestPlugin,
        control_props::ControlPropsPlugin,
        pavement::PavementPlugin,
        windscreen::WindscreenPlugin,
        post_and_passes::PostAndPassesPlugin,
        film::FilmPlugin,
        capture::CapturePlugin,
    ));

    app.run();
}
