//! Bevy UI for all screens: loading, title, intro, racing HUD, pause, settings, controls, results,
//! breakdown replay panel, and interactive film transport overlay.
//! Reference: `reference/game/src/hud.ts`, `reference/game/src/styles.css`, `reference/game/index.html`

use crate::input::{UiAction, UiControlState};
use crate::settings::{format_time, format_time_short, format_time_tenths, SettingsStore};
use crate::types::{
    BestTime, CameraView, CaptureConfig, CarState, FILM_BEAT_ENDS, FILM_DURATION_SECS,
    FILM_TOTAL_FRAMES, FilmConfig, GameMode, InputState, LAUNCH_DELAY_SECS, ParentMenu, Quality,
    ReplayPass, SessionState, Settings, STAGE_HALF_WIDTH, STAGE_LENGTH_FINISH_S, STAGE_SPLITS_S,
    STAGE_STOP_S, StageMetrics,
};
use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::text::{
    FontSize, FontSource, FontWeight, Justify, LetterSpacing, LineBreak, LineHeight,
};
use bevy::ui::{FocusPolicy, RelativeCursorPosition, UiScale, UiTransform};
use std::collections::HashSet;
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// Palette constants matching `reference/game/src/styles.css`
// ---------------------------------------------------------------------------

const COL_INK: Color = Color::srgb(12.0 / 255.0, 18.0 / 255.0, 21.0 / 255.0); // #0c1215
const COL_PAPER: Color = Color::srgb(244.0 / 255.0, 244.0 / 255.0, 237.0 / 255.0); // #f4f4ed
const COL_AMBER: Color = Color::srgb(1.0, 197.0 / 255.0, 71.0 / 255.0); // #ffc547
const COL_AMBER_HOVER: Color = Color::srgb(1.0, 216.0 / 255.0, 128.0 / 255.0); // #ffd880
const COL_QUIET: Color = Color::srgb(186.0 / 255.0, 195.0 / 255.0, 195.0 / 255.0); // #bac3c3
const COL_MINT: Color = Color::srgb(138.0 / 255.0, 226.0 / 255.0, 201.0 / 255.0); // #8ae2c9
const COL_SLOW: Color = Color::srgb(1.0, 204.0 / 255.0, 97.0 / 255.0); // #ffcc61
const COL_DANGER: Color = Color::srgb(1.0, 128.0 / 255.0, 89.0 / 255.0); // #ff8059
const COL_LINE: Color = Color::srgba(243.0 / 255.0, 251.0 / 255.0, 252.0 / 255.0, 0x40 as f32 / 255.0);
const COL_MAT: Color = Color::srgba(9.0 / 255.0, 16.0 / 255.0, 19.0 / 255.0, 0.985);
const COL_BTN_BG: Color = Color::srgba(19.0 / 255.0, 29.0 / 255.0, 32.0 / 255.0, 0.975);
const COL_BTN_HOVER: Color = Color::srgb(55.0 / 255.0, 70.0 / 255.0, 75.0 / 255.0); // #37464b
const COL_CARD_BG: Color = Color::srgba(8.0 / 255.0, 16.0 / 255.0, 19.0 / 255.0, 0.996);
const COL_LOAD_TRACK: Color = Color::srgb(51.0 / 255.0, 64.0 / 255.0, 70.0 / 255.0); // #334046
const COL_METER_TRACK: Color = Color::srgb(70.0 / 255.0, 80.0 / 255.0, 87.0 / 255.0); // #465057

const WIPE_MODES: [&str; 3] = ["OFF", "INTERMITTENT", "FAST"];
const FILM_BEAT_LABELS: [&str; 7] = [
    "Onboard", "Peel", "Pull-back", "Macro", "Chassis", "Rebuild", "Crest",
];
const INTRO_W: u32 = 1280;
const INTRO_H: u32 = 720;

// ---------------------------------------------------------------------------
// Resources & Marker Components
// ---------------------------------------------------------------------------

#[derive(Resource, Clone)]
struct HudAssets {
    sans: Option<Handle<Font>>,
    sans_bold: Option<Handle<Font>>,
    sans_bold_italic: Option<Handle<Font>>,
    mono: Option<Handle<Font>>,
    mono_bold: Option<Handle<Font>>,
    wordmark: Handle<Image>,
    chevron: Handle<Image>,
    sliders: Handle<Image>,
    keyboard: Handle<Image>,
    rain: Handle<Image>,
    wiper: Handle<Image>,
    film_icon: Handle<Image>,
    replay_skew: Handle<Image>,
    club: Handle<Image>,
    timing_print: Handle<Image>,
    stop_icon: Handle<Image>,
    note_gentle: Handle<Image>,
    note_turn: Handle<Image>,
    note_hairpin: Handle<Image>,
    note_crest: Handle<Image>,
    note_water: Handle<Image>,
    note_finish: Handle<Image>,
    lamps_tex: Handle<Image>,
    intro_tex: Handle<Image>,
    title_scrim: Handle<Image>,
    menu_scrim: Handle<Image>,
    hud_scrim: Handle<Image>,
    replay_scrim: Handle<Image>,
}

impl HudAssets {
    fn font_or_default(&self, h: &Option<Handle<Font>>) -> FontSource {
        h.clone().map(FontSource::Handle).unwrap_or_default()
    }

    fn text_sans(&self, size: f32) -> TextFont {
        TextFont {
            font: self.font_or_default(&self.sans),
            font_size: FontSize::Px(size),
            weight: FontWeight::NORMAL,
            ..default()
        }
    }

    fn text_sans_bold(&self, size: f32) -> TextFont {
        TextFont {
            font: self.font_or_default(&self.sans_bold),
            font_size: FontSize::Px(size),
            weight: FontWeight::BOLD,
            ..default()
        }
    }

    fn text_heading(&self, size: f32) -> TextFont {
        TextFont {
            font: self.font_or_default(&self.sans_bold_italic),
            font_size: FontSize::Px(size),
            weight: FontWeight::BOLD,
            ..default()
        }
    }

    fn text_mono(&self, size: f32) -> TextFont {
        TextFont {
            font: self.font_or_default(&self.mono),
            font_size: FontSize::Px(size),
            weight: FontWeight::NORMAL,
            ..default()
        }
    }

    fn text_mono_bold(&self, size: f32) -> TextFont {
        TextFont {
            font: self.font_or_default(&self.mono_bold),
            font_size: FontSize::Px(size),
            weight: FontWeight::BOLD,
            ..default()
        }
    }
}

/// Live runtime state for pace-note hints, split banners, and callouts (`hud.ts` fields).
/// Exact playback clock (seconds) of the currently displayed `assets/media/launch.mp4` frame.
/// Read by `audio.rs` so procedural intro sound locks 1:1 to decoded video frames.
#[derive(Resource, Debug, Clone, Copy, Default)]
pub struct IntroVideoClock(pub f32);

#[derive(Resource, Default)]
struct HudRuntime {
    last_note: String,
    splits_seen: usize,
    split_until: f64,
    last_penalty: f64,
    callout_until: f64,
    callout_text: String,
    taught: HashSet<&'static str>,
    hint_until: f64,
    lesson: &'static str,
    last_epoch: u64,
    last_lights: u8,
    active_slider: Option<SliderKind>,
}

/// Background ffmpeg decoder pipe for `GameMode::Intro` (`assets/media/launch.mp4`).
#[derive(Resource, Default)]
struct IntroPlayer {
    active: bool,
    child: Option<Mutex<Child>>,
    rx: Option<Mutex<Receiver<Vec<u8>>>>,
    elapsed: f64,
    last_frame_at: f64,
    got_frame: bool,
    frame_accum: f64,
    frames_decoded: u32,
}

impl IntroPlayer {
    fn stop(&mut self) {
        self.active = false;
        self.rx = None;
        if let Some(child_mutex) = self.child.take()
            && let Ok(mut child) = child_mutex.into_inner()
        {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[derive(Component, Clone, Copy)]
struct ScreenRoot(GameMode);

#[derive(Component, Clone, Copy)]
struct HudButton {
    action: UiAction,
    primary: bool,
    group_active: bool,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum SliderKind {
    Volume,
    Sensitivity,
    Fov,
    ReplayTimeline,
    FilmTimeline,
}

#[derive(Component)]
struct SliderFill(SliderKind);

#[derive(Component)]
struct SliderThumb(SliderKind);

#[derive(Component)]
struct SliderValueText(SliderKind);

#[derive(Component, Clone, Copy)]
struct SettingsFocusRow(usize);

#[derive(Component)]
struct QualityBtn(Quality);

#[derive(Component)]
struct AutoBtn(bool);

#[derive(Component)]
struct PassBtn(ReplayPass);

#[derive(Component)]
struct FilmBeatBtn(usize);

// Dynamic text/layout markers
#[derive(Component)]
struct LoadProgressFill;
#[derive(Component)]
struct LoadLabelText;
#[derive(Component)]
struct TitleDistanceText;
#[derive(Component)]
struct TitleBestText;
#[derive(Component)]
struct IntroSkipKeyText;
#[derive(Component)]
struct HudClockText;
#[derive(Component)]
struct HudRemainingText;
#[derive(Component)]
struct HudPenaltyText;
#[derive(Component)]
struct HudStageFill;
#[derive(Component)]
struct HudSplitBanner;
#[derive(Component)]
struct HudSplitNoText;
#[derive(Component)]
struct HudSplitValText;
#[derive(Component)]
struct HudNoteBox;
#[derive(Component)]
struct HudNoteSymbolBg;
#[derive(Component)]
struct HudNoteArrowImg;
#[derive(Component)]
struct HudNoteInstructionText;
#[derive(Component)]
struct HudNoteDistanceText;
#[derive(Component)]
struct HudFollowingNoteBox;
#[derive(Component)]
struct HudFollowingNoteText;
#[derive(Component)]
struct HudStartLights;
#[derive(Component)]
struct HudCountText;
#[derive(Component)]
struct HudCalloutBox;
#[derive(Component)]
struct HudCalloutText;
#[derive(Component)]
struct HudHintBox;
#[derive(Component)]
struct HudHintKeyText;
#[derive(Component)]
struct HudHintCopyText;
#[derive(Component)]
struct HudWiperText;
#[derive(Component)]
struct HudCameraText;
#[derive(Component)]
struct HudPauseHintText;
#[derive(Component)]
struct HudGearText;
#[derive(Component)]
struct HudSpeedText;
#[derive(Component)]
struct HudRpmFill;
#[derive(Component)]
struct HudRpmValueText;
#[derive(Component)]
struct TimeCardProgress;
#[derive(Component)]
struct TimeCardSplitText(usize);
#[derive(Component)]
struct TimeCardPosLabel;
#[derive(Component)]
struct TimeCardPosTime;
#[derive(Component)]
struct ResultsFinishTime;
#[derive(Component)]
struct ResultsRecordBadge;
#[derive(Component)]
struct ResultsAvgSpeed;
#[derive(Component)]
struct ResultsRawRow;
#[derive(Component)]
struct ResultsRawTime;
#[derive(Component)]
struct ResultsPenalty;
#[derive(Component)]
struct ResultsBest;
#[derive(Component)]
struct ReplayCamText;
#[derive(Component)]
struct ReplayKeysText;
#[derive(Component)]
struct ReplayToggleText;
#[derive(Component)]
struct ReplayElapsedText;
#[derive(Component)]
struct ReplayDurationText;
#[derive(Component)]
struct FilmHudOverlay;
#[derive(Component)]
struct FilmBeatHeaderText;
#[derive(Component)]
struct FilmFrameCounterText;
#[derive(Component)]
struct FilmToggleText;
#[derive(Component)]
struct FilmElapsedText;

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

pub struct HudPlugin;

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HudRuntime>()
            .init_resource::<IntroPlayer>()
            .init_resource::<IntroVideoClock>()
            .add_systems(Startup, (load_hud_assets_system, spawn_all_screens_system).chain())
            .add_systems(
                Update,
                (
                    sync_screen_visibility_system,
                    handle_hud_buttons_system,
                    handle_sliders_system,
                    update_loading_and_title_system,
                    update_intro_video_system,
                    update_racing_hud_clock_system,
                    update_racing_hud_lights_and_callout_system,
                    update_racing_hud_notes_system,
                ),
            )
            .add_systems(
                Update,
                (
                    update_racing_hud_status_and_speed_system,
                    update_racing_hud_hints_system,
                    update_settings_controls_system,
                    update_time_card_system,
                    update_results_system,
                    update_replay_hud_system,
                    update_film_hud_system,
                ),
            );
    }
}

// ---------------------------------------------------------------------------
// Asset Loading & Procedural Crisp Icon / Wordmark Rasterization
// ---------------------------------------------------------------------------

fn load_system_font(assets: &mut Assets<Font>, path: &str) -> Option<Handle<Font>> {
    let bytes = std::fs::read(path).ok()?;
    Some(assets.add(Font::from_bytes(bytes)))
}

fn rgba_image(w: u32, h: u32, data: Vec<u8>) -> Image {
    Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

/// Point-in-polygon (even-odd) test for crisp supersampled SVG shape rasterization.
fn point_in_poly(px: f32, py: f32, poly: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let intersect = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_to_segment_dist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-8 {
        return ((px - ax).powi(2) + (py - ay).powi(2)).sqrt();
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0);
    let qx = ax + t * dx;
    let qy = ay + t * dy;
    ((px - qx).powi(2) + (py - qy).powi(2)).sqrt()
}

fn rasterize_polys(w: u32, h: u32, vw: f32, vh: f32, polys: &[Vec<(f32, f32)>], rgb: [u8; 3]) -> Image {
    let mut data = vec![0u8; (w * h * 4) as usize];
    let ss = 4usize;
    let inv = 1.0 / (ss * ss) as f32;
    for y in 0..h {
        for x in 0..w {
            let mut hits = 0.0_f32;
            for sy in 0..ss {
                for sx in 0..ss {
                    let fx = (x as f32 + (sx as f32 + 0.5) / ss as f32) * (vw / w as f32);
                    let fy = (y as f32 + (sy as f32 + 0.5) / ss as f32) * (vh / h as f32);
                    if polys.iter().any(|p| point_in_poly(fx, fy, p)) {
                        hits += 1.0;
                    }
                }
            }
            let a = (hits * inv * 255.0).round().clamp(0.0, 255.0) as u8;
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = rgb[0];
            data[idx + 1] = rgb[1];
            data[idx + 2] = rgb[2];
            data[idx + 3] = a;
        }
    }
    rgba_image(w, h, data)
}

fn rasterize_strokes(
    w: u32,
    h: u32,
    vw: f32,
    vh: f32,
    segs: &[(f32, f32, f32, f32, f32)],
    filled: &[Vec<(f32, f32)>],
    rgb: [u8; 3],
) -> Image {
    let mut data = vec![0u8; (w * h * 4) as usize];
    let ss = 4usize;
    let inv = 1.0 / (ss * ss) as f32;
    for y in 0..h {
        for x in 0..w {
            let mut hits = 0.0_f32;
            for sy in 0..ss {
                for sx in 0..ss {
                    let fx = (x as f32 + (sx as f32 + 0.5) / ss as f32) * (vw / w as f32);
                    let fy = (y as f32 + (sy as f32 + 0.5) / ss as f32) * (vh / h as f32);
                    let on_fill = filled.iter().any(|p| point_in_poly(fx, fy, p));
                    let on_stroke = segs
                        .iter()
                        .any(|&(ax, ay, bx, by, r)| point_to_segment_dist(fx, fy, ax, ay, bx, by) <= r);
                    if on_fill || on_stroke {
                        hits += 1.0;
                    }
                }
            }
            let a = (hits * inv * 255.0).round().clamp(0.0, 255.0) as u8;
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = rgb[0];
            data[idx + 1] = rgb[1];
            data[idx + 2] = rgb[2];
            data[idx + 3] = a;
        }
    }
    rgba_image(w, h, data)
}

/// Exact SVG wordmark from `reference/game/index.html` (`viewBox="0 0 506 84"`).
fn build_wordmark_image() -> Image {
    let skew = (-11.0_f32).to_radians().tan();
    let xform = |pts: &[(f32, f32)]| -> Vec<(f32, f32)> {
        pts.iter()
            .map(|&(x, y)| (16.0 + x + y * skew, 2.0 + y))
            .collect()
    };
    let polys = vec![
        // W
        xform(&[
            (0.0, 0.0), (23.0, 0.0), (27.0, 53.0), (43.0, 0.0), (65.0, 0.0),
            (70.0, 53.0), (85.0, 0.0), (108.0, 0.0), (80.0, 80.0), (54.0, 80.0),
            (50.0, 35.0), (35.0, 80.0), (8.0, 80.0),
        ]),
        // E
        xform(&[
            (112.0, 0.0), (174.0, 0.0), (174.0, 18.0), (135.0, 18.0), (135.0, 31.0),
            (170.0, 31.0), (170.0, 48.0), (135.0, 48.0), (135.0, 62.0), (174.0, 62.0),
            (174.0, 80.0), (112.0, 80.0),
        ]),
        // T
        xform(&[
            (179.0, 0.0), (246.0, 0.0), (246.0, 20.0), (224.0, 20.0), (224.0, 80.0),
            (201.0, 80.0), (201.0, 20.0), (179.0, 20.0),
        ]),
        // L
        xform(&[
            (252.0, 0.0), (275.0, 0.0), (275.0, 60.0), (310.0, 60.0), (310.0, 80.0),
            (252.0, 80.0),
        ]),
        // I
        xform(&[(317.0, 0.0), (340.0, 0.0), (340.0, 80.0), (317.0, 80.0)]),
        // N
        xform(&[
            (349.0, 0.0), (373.0, 0.0), (396.0, 42.0), (396.0, 0.0), (418.0, 0.0),
            (418.0, 80.0), (395.0, 80.0), (371.0, 37.0), (371.0, 80.0), (349.0, 80.0),
        ]),
        // E
        xform(&[
            (426.0, 0.0), (488.0, 0.0), (488.0, 18.0), (449.0, 18.0), (449.0, 31.0),
            (484.0, 31.0), (484.0, 48.0), (449.0, 48.0), (449.0, 62.0), (488.0, 62.0),
            (488.0, 80.0), (426.0, 80.0),
        ]),
    ];
    rasterize_polys(1012, 168, 506.0, 84.0, &polys, [244, 244, 237])
}

fn build_chevron_image() -> Image {
    let polys = vec![
        vec![(3.0, 4.0), (8.0, 4.0), (15.0, 12.0), (8.0, 20.0), (3.0, 20.0), (10.0, 12.0)],
        vec![(12.0, 4.0), (17.0, 4.0), (24.0, 12.0), (17.0, 20.0), (12.0, 20.0), (19.0, 12.0)],
    ];
    rasterize_polys(64, 64, 24.0, 24.0, &polys, [255, 255, 255])
}

fn build_sliders_image() -> Image {
    let segs = [
        (2.0, 7.0, 7.0, 7.0, 1.0),
        (12.0, 7.0, 22.0, 7.0, 1.0),
        (2.0, 17.0, 12.0, 17.0, 1.0),
        (17.0, 17.0, 22.0, 17.0, 1.0),
    ];
    let filled = vec![
        vec![(6.0, 4.0), (12.0, 4.0), (12.0, 10.0), (6.0, 10.0)],
        vec![(12.0, 14.0), (18.0, 14.0), (18.0, 20.0), (12.0, 20.0)],
    ];
    rasterize_strokes(64, 64, 24.0, 24.0, &segs, &filled, [255, 255, 255])
}

fn build_keyboard_image() -> Image {
    let mut segs = vec![
        (1.5, 5.0, 22.5, 5.0, 0.9),
        (22.5, 5.0, 22.5, 19.0, 0.9),
        (22.5, 19.0, 1.5, 19.0, 0.9),
        (1.5, 19.0, 1.5, 5.0, 0.9),
        (7.0, 15.5, 17.0, 15.5, 0.9),
    ];
    for row_y in [8.5_f32, 12.0_f32] {
        for i in 0..5 {
            let x = 4.5 + i as f32 * 4.0;
            segs.push((x, row_y, x + 2.0, row_y, 0.9));
        }
    }
    rasterize_strokes(64, 64, 24.0, 24.0, &segs, &[], [255, 255, 255])
}

fn build_rain_image() -> Image {
    let segs = [
        (5.0, 14.0, 19.0, 14.0, 0.9),
        (5.0, 14.0, 3.0, 11.0, 0.9),
        (3.0, 11.0, 4.5, 7.5, 0.9),
        (4.5, 7.5, 7.5, 6.2, 0.9),
        (7.5, 6.2, 11.0, 3.5, 0.9),
        (11.0, 3.5, 15.0, 4.5, 0.9),
        (15.0, 4.5, 17.0, 7.2, 0.9),
        (17.0, 7.2, 20.0, 9.0, 0.9),
        (20.0, 9.0, 20.5, 12.0, 0.9),
        (20.5, 12.0, 19.0, 14.0, 0.9),
        (9.0, 12.0, 5.0, 20.0, 0.9),
        (14.0, 12.0, 10.0, 20.0, 0.9),
        (19.0, 12.0, 15.0, 20.0, 0.9),
    ];
    rasterize_strokes(64, 64, 24.0, 24.0, &segs, &[], [255, 255, 255])
}

fn build_wiper_image() -> Image {
    let segs = [
        (2.0, 7.0, 8.0, 3.5, 1.0),
        (8.0, 3.5, 16.0, 3.5, 1.0),
        (16.0, 3.5, 22.0, 7.0, 1.0),
        (22.0, 7.0, 19.0, 17.0, 1.0),
        (19.0, 17.0, 12.0, 15.2, 1.0),
        (12.0, 15.2, 5.0, 17.0, 1.0),
        (5.0, 17.0, 2.0, 7.0, 1.0),
        (12.0, 19.0, 8.0, 10.0, 1.0),
    ];
    rasterize_strokes(64, 64, 24.0, 24.0, &segs, &[], [255, 255, 255])
}

fn build_film_icon_image() -> Image {
    let segs = [
        (2.0, 5.0, 22.0, 5.0, 0.9),
        (22.0, 5.0, 22.0, 19.0, 0.9),
        (22.0, 19.0, 2.0, 19.0, 0.9),
        (2.0, 19.0, 2.0, 5.0, 0.9),
    ];
    let filled = vec![vec![(9.5, 8.2), (16.5, 12.0), (9.5, 15.8)]];
    rasterize_strokes(64, 64, 24.0, 24.0, &segs, &filled, [255, 255, 255])
}

fn build_replay_skew_image() -> Image {
    let skew = (-12.0_f32).to_radians().tan();
    let p = vec![
        (4.0 + 0.0 * skew, 0.0),
        (14.4 + 0.0 * skew, 0.0),
        (14.4 + 12.8 * skew, 12.8),
        (4.0 + 12.8 * skew, 12.8),
    ];
    rasterize_polys(24, 26, 16.0, 13.0, &[p], [255, 197, 71])
}

fn build_stop_icon_image() -> Image {
    let oct = vec![
        (0.30, 0.0), (0.70, 0.0), (1.0, 0.30), (1.0, 0.70),
        (0.70, 1.0), (0.30, 1.0), (0.0, 0.70), (0.0, 0.30),
    ];
    let mut img = rasterize_polys(96, 96, 1.0, 1.0, &[oct], [12, 18, 21]);
    if let Some(ref mut data) = img.data {
        for y in 0..96u32 {
            let fy = (y as f32 + 0.5) / 96.0;
            for x in 0..96u32 {
                let fx = (x as f32 + 0.5) / 96.0;
                if (0.20..=0.80).contains(&fx) && (0.425..=0.575).contains(&fy) {
                    let i = ((y * 96 + x) * 4) as usize;
                    data[i] = 255;
                    data[i + 1] = 128;
                    data[i + 2] = 89;
                    data[i + 3] = 255;
                }
            }
        }
    }
    img
}

/// Renders the exact skewed (`-9deg`) 5-lamp start light bar (`lights`: 0..=6).
fn paint_start_lamps(img: &mut Image, lights: u8) {
    let w = 360u32;
    let h = 54u32;
    let mut data = vec![0u8; (w * h * 4) as usize];
    let skew = (-9.0_f32).to_radians().tan();
    let pad_x = 14.4_f32;
    let pad_y = 11.2_f32;
    let gap = 8.0_f32;
    let lamp_w = 36.0_f32;
    let lamp_h = 24.8_f32;
    let box_w = pad_x * 2.0 + 5.0 * lamp_w + 4.0 * gap;
    let box_h = pad_y * 2.0 + lamp_h;
    let ox = (w as f32 - box_w) * 0.5;
    let oy = (h as f32 - box_h) * 0.5;

    for y in 0..h {
        let fy = y as f32 + 0.5 - (oy + box_h * 0.5);
        for x in 0..w {
            let ux = x as f32 + 0.5 - fy * skew - ox;
            let uy = y as f32 + 0.5 - oy;
            if ux < 0.0 || ux > box_w || uy < 0.0 || uy > box_h {
                continue;
            }
            let mut r = 9.0_f32;
            let mut g = 16.0_f32;
            let mut b = 19.0_f32;
            let mut a = 0.90_f32;

            for i in 0..5u8 {
                let lx0 = pad_x + i as f32 * (lamp_w + gap);
                let lx1 = lx0 + lamp_w;
                let ly0 = pad_y;
                let ly1 = pad_y + lamp_h;
                let lit = lights == 6 || i < lights;
                let (lr, lg, lb) = if lights == 6 {
                    (116.0_f32, 237.0_f32, 190.0_f32)
                } else if lit {
                    (255.0_f32, 86.0_f32, 58.0_f32)
                } else {
                    (74.0_f32, 53.0_f32, 52.0_f32)
                };
                if ux >= lx0 && ux <= lx1 && uy >= ly0 && uy <= ly1 {
                    r = lr;
                    g = lg;
                    b = lb;
                    a = 1.0;
                } else if lit {
                    let dx = (lx0 - ux).max(0.0).max(ux - lx1);
                    let dy = (ly0 - uy).max(0.0).max(uy - ly1);
                    let d = (dx * dx + dy * dy).sqrt();
                    if d < 16.0 {
                        let glow = ((1.0 - d / 16.0).powi(2)) * 0.42;
                        r = r * (1.0 - glow) + lr * glow;
                        g = g * (1.0 - glow) + lg * glow;
                        b = b * (1.0 - glow) + lb * glow;
                        a = a.max(0.90);
                    }
                }
            }
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = r.round().clamp(0.0, 255.0) as u8;
            data[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            data[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
            data[idx + 3] = (a * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    *img = rgba_image(w, h, data);
}

/// Loads `assets/ui/timing-print.webp` and pre-applies exact CSS `mix-blend-mode: screen`
/// against `#081013` so the car illustration integrates cleanly with `#time-card`.
fn load_timing_print_screen_blended(asset_server: &AssetServer, images: &mut Assets<Image>) -> Handle<Image> {
    let path = "assets/ui/timing-print.webp";
    if let Ok(dyn_img) = image::open(path) {
        let rgb = dyn_img.to_rgb8();
        let (w, h) = rgb.dimensions();
        let bg = [8.0_f32 / 255.0, 16.0_f32 / 255.0, 19.0_f32 / 255.0];
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for px in rgb.pixels() {
            for c in 0..3 {
                let s = px[c] as f32 / 255.0;
                // Screen blend: 1 - (1 - bg) * (1 - s)
                let out = 1.0 - (1.0 - bg[c]) * (1.0 - s);
                rgba.push((out * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            rgba.push(255);
        }
        return images.add(rgba_image(w, h, rgba));
    }
    asset_server.load("ui/timing-print.webp")
}

fn lerp_stops(stops: &[(f32, [f32; 4])], t: f32) -> [f32; 4] {
    let t = t.clamp(0.0, 1.0);
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let u = if (t1 - t0).abs() > 1e-6 {
                (t - t0) / (t1 - t0)
            } else {
                0.0
            };
            return [
                c0[0] + (c1[0] - c0[0]) * u,
                c0[1] + (c1[1] - c0[1]) * u,
                c0[2] + (c1[2] - c0[2]) * u,
                c0[3] + (c1[3] - c0[3]) * u,
            ];
        }
    }
    stops[stops.len() - 1].1
}

/// CSS source-over blend (straight alpha sRGB stops matching Chromium).
fn src_over(dst: [f32; 4], src: [f32; 4]) -> [f32; 4] {
    let sa = src[3];
    let da = dst[3];
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return [0.0; 4];
    }
    [
        (src[0] * sa + dst[0] * da * (1.0 - sa)) / out_a,
        (src[1] * sa + dst[1] * da * (1.0 - sa)) / out_a,
        (src[2] * sa + dst[2] * da * (1.0 - sa)) / out_a,
        out_a,
    ]
}

/// Convert CSS sRGB straight-alpha pixels into a high-precision `Rgba16Float` image
/// whose linear alpha matches Chromium sRGB compositing (`a_lin = 1 - (1 - a_srgb)^2.2`)
/// without 8-bit `255 -> 254` quantization cliffs near `a_lin = 1.0`.
fn srgb_to_linear_channel(s: f32) -> f32 {
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn rgba16f_scrim_image(w: u32, h: u32, pixels: &[[f32; 4]]) -> Image {
    let mut data = Vec::with_capacity(pixels.len() * 8);
    // Match Chromium sRGB dark-scrim compositing exactly around typical mid-tone backgrounds (s=0.50).
    let s_bg = 0.50_f32;
    let l_bg = srgb_to_linear_channel(s_bg);
    for c in pixels {
        let sr = c[0].clamp(0.0, 1.0);
        let sg = c[1].clamp(0.0, 1.0);
        let sb = c[2].clamp(0.0, 1.0);
        let a_srgb = c[3].clamp(0.0, 1.0);
        let lr = srgb_to_linear_channel(sr);
        let lg = srgb_to_linear_channel(sg);
        let lb = srgb_to_linear_channel(sb);
        let s_fg = (sr + sg + sb) / 3.0;
        let l_fg = srgb_to_linear_channel(s_fg);
        let target_l = srgb_to_linear_channel(a_srgb * s_fg + (1.0 - a_srgb) * s_bg);
        let denom = l_bg - l_fg;
        let a_lin = if denom.abs() > 1e-5 {
            ((l_bg - target_l) / denom).clamp(0.0, 1.0)
        } else {
            a_srgb
        };
        for v in [lr, lg, lb, a_lin] {
            data.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
    }
    Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::default(),
    )
}

fn build_title_scrim() -> Image {
    let w = 256u32;
    let h = 144u32;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    let horiz = [
        (0.00_f32, [3.0 / 255.0, 10.0 / 255.0, 12.0 / 255.0, 0.90]),
        (0.28_f32, [4.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.62]),
        (0.68_f32, [4.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.04]),
        (1.00_f32, [4.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.00]),
    ];
    let vert = [
        (0.00_f32, [4.0 / 255.0, 11.0 / 255.0, 14.0 / 255.0, 0.80]),
        (0.24_f32, [4.0 / 255.0, 11.0 / 255.0, 14.0 / 255.0, 0.00]),
        (0.72_f32, [4.0 / 255.0, 11.0 / 255.0, 14.0 / 255.0, 0.00]),
        (1.00_f32, [4.0 / 255.0, 11.0 / 255.0, 14.0 / 255.0, 0.23]),
    ];
    for y in 0..h {
        let ty = 1.0 - (y as f32 + 0.5) / h as f32;
        let cv = lerp_stops(&vert, ty);
        for x in 0..w {
            let tx = (x as f32 + 0.5) / w as f32;
            let ch = lerp_stops(&horiz, tx);
            pixels.push(src_over(cv, ch));
        }
    }
    rgba16f_scrim_image(w, h, &pixels)
}

fn build_menu_scrim() -> Image {
    let w = 256u32;
    let h = 4u32;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    let horiz = [
        (0.00_f32, [5.0 / 255.0, 12.0 / 255.0, 16.0 / 255.0, 0.97]),
        (0.34_f32, [5.0 / 255.0, 12.0 / 255.0, 16.0 / 255.0, 0.90]),
        (0.70_f32, [5.0 / 255.0, 12.0 / 255.0, 16.0 / 255.0, 0.45]),
        (1.00_f32, [5.0 / 255.0, 12.0 / 255.0, 16.0 / 255.0, 0.30]),
    ];
    for _y in 0..h {
        for x in 0..w {
            let tx = (x as f32 + 0.5) / w as f32;
            pixels.push(lerp_stops(&horiz, tx));
        }
    }
    rgba16f_scrim_image(w, h, &pixels)
}

fn build_vertical_scrim(stops: &[(f32, [f32; 4])]) -> Image {
    let w = 4u32;
    let h = 144u32;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        let ty = 1.0 - (y as f32 + 0.5) / h as f32;
        let c = lerp_stops(stops, ty);
        for _x in 0..w {
            pixels.push(c);
        }
    }
    rgba16f_scrim_image(w, h, &pixels)
}

fn spawn_scrim(parent: &mut ChildSpawnerCommands, handle: Handle<Image>) {
    parent.spawn((
        ImageNode {
            image: handle,
            image_mode: NodeImageMode::Stretch,
            ..default()
        },
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(0.0),
            top: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            ..default()
        },
        FocusPolicy::Pass,
    ));
}

fn load_hud_assets_system(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut fonts: ResMut<Assets<Font>>,
    mut images: ResMut<Assets<Image>>,
) {
    let mut lamps_img = rgba_image(360, 54, vec![0; 360 * 54 * 4]);
    paint_start_lamps(&mut lamps_img, 0);
    let intro_img = rgba_image(INTRO_W, INTRO_H, {
        let mut buf = vec![0u8; (INTRO_W * INTRO_H * 4) as usize];
        for px in buf.chunks_exact_mut(4) {
            px[0] = 12;
            px[1] = 18;
            px[2] = 21;
            px[3] = 255;
        }
        buf
    });
    let hud_scrim = build_vertical_scrim(&[
        (0.00, [5.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.52]),
        (0.20, [5.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.00]),
        (0.80, [5.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.00]),
        (1.00, [5.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.21]),
    ]);
    let replay_scrim = build_vertical_scrim(&[
        (0.00, [4.0 / 255.0, 11.0 / 255.0, 15.0 / 255.0, 0.88]),
        (0.24, [4.0 / 255.0, 11.0 / 255.0, 15.0 / 255.0, 0.00]),
        (0.85, [4.0 / 255.0, 11.0 / 255.0, 15.0 / 255.0, 0.00]),
        (1.00, [4.0 / 255.0, 11.0 / 255.0, 15.0 / 255.0, 0.60]),
    ]);

    let assets = HudAssets {
        sans: load_system_font(&mut fonts, r"C:\Windows\Fonts\arial.ttf"),
        sans_bold: load_system_font(&mut fonts, r"C:\Windows\Fonts\arialbd.ttf"),
        sans_bold_italic: load_system_font(&mut fonts, r"C:\Windows\Fonts\arialbi.ttf"),
        mono: load_system_font(&mut fonts, r"C:\Windows\Fonts\consola.ttf"),
        mono_bold: load_system_font(&mut fonts, r"C:\Windows\Fonts\consolab.ttf"),
        wordmark: images.add(build_wordmark_image()),
        chevron: images.add(build_chevron_image()),
        sliders: images.add(build_sliders_image()),
        keyboard: images.add(build_keyboard_image()),
        rain: images.add(build_rain_image()),
        wiper: images.add(build_wiper_image()),
        film_icon: images.add(build_film_icon_image()),
        replay_skew: images.add(build_replay_skew_image()),
        club: asset_server.load("ui/club.png"),
        timing_print: load_timing_print_screen_blended(&asset_server, &mut images),
        stop_icon: images.add(build_stop_icon_image()),
        note_gentle: asset_server.load("ui/gentle.png"),
        note_turn: asset_server.load("ui/turn.png"),
        note_hairpin: asset_server.load("ui/hairpin.png"),
        note_crest: asset_server.load("ui/crest.png"),
        note_water: asset_server.load("ui/water.png"),
        note_finish: asset_server.load("ui/finish.png"),
        lamps_tex: images.add(lamps_img),
        intro_tex: images.add(intro_img),
        title_scrim: images.add(build_title_scrim()),
        menu_scrim: images.add(build_menu_scrim()),
        hud_scrim: images.add(hud_scrim),
        replay_scrim: images.add(replay_scrim),
    };
    commands.insert_resource(assets);
}

// ---------------------------------------------------------------------------
// UI Helper Builders
// ---------------------------------------------------------------------------

#[allow(deprecated)]
fn btn_bundle(action: UiAction, primary: bool, node: Node) -> impl Bundle {
    (
        FocusPolicy::Block,
        Interaction::default(),
        HudButton {
            action,
            primary,
            group_active: false,
        },
        node,
        BackgroundColor(if primary { COL_AMBER } else { COL_BTN_BG }),
        BorderColor::all(if primary { Color::NONE } else { COL_LINE }),
    )
}

fn spawn_ss4_badge(parent: &mut ChildSpawnerCommands, a: &HudAssets, font_px: f32) {
    parent
        .spawn((
            Node {
                padding: UiRect::axes(Val::Px(font_px * 0.36), Val::Px(font_px * 0.17)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(COL_AMBER),
        ))
        .with_child((
            Text::new("SS4"),
            a.text_sans_bold(font_px),
            TextColor(COL_INK),
        ));
}

fn spawn_time_card(parent: &mut ChildSpawnerCommands, a: &HudAssets) {
    parent
        .spawn((
            Node {
                width: Val::Px(432.0), // min(41vw, 27rem) at 1280x720
                flex_direction: FlexDirection::Column,
                flex_shrink: 0.0,
                ..default()
            },
            BackgroundColor(COL_CARD_BG),
            BoxShadow(vec![ShadowStyle {
                color: Color::srgba(0.0, 0.0, 0.0, 0.27),
                x_offset: Val::Px(0.0),
                y_offset: Val::Px(13.0),
                spread_radius: Val::Px(0.0),
                blur_radius: Val::Px(48.0),
            }]),
        ))
        .with_children(|card| {
            // Header
            card.spawn(Node {
                padding: UiRect::new(Val::Px(23.0), Val::Px(23.0), Val::Px(20.0), Val::Px(0.0)),
                align_items: AlignItems::Center,
                column_gap: Val::Px(16.0),
                ..default()
            })
            .with_children(|hdr| {
                hdr.spawn((
                    ImageNode::new(a.club.clone()),
                    Node {
                        width: Val::Px(46.4),
                        height: Val::Px(23.2),
                        flex_shrink: 0.0,
                        ..default()
                    },
                ));
                hdr.spawn((
                    Text::new("ALDER VALLEY MC"),
                    a.text_sans_bold(14.0),
                    LetterSpacing::Px(1.54),
                    TextColor(COL_PAPER),
                ));
                hdr.spawn((
                    Text::new("NO. 27"),
                    a.text_mono_bold(12.8),
                    TextColor(COL_QUIET),
                    Node {
                        margin: UiRect::left(Val::Auto),
                        ..default()
                    },
                ));
            });

            // Car side profile (screen-blended over #081013)
            card.spawn((
                ImageNode::new(a.timing_print.clone()),
                Node {
                    width: Val::Percent(100.0),
                    aspect_ratio: Some(1120.0 / 543.0),
                    margin: UiRect::bottom(Val::Px(-1.0)),
                    ..default()
                },
            ));

            // Card meter
            card.spawn((
                Node {
                    margin: UiRect::axes(Val::Px(24.0), Val::Px(0.0)),
                    height: Val::Px(3.5),
                    position_type: PositionType::Relative,
                    ..default()
                },
                BackgroundColor(COL_METER_TRACK),
            ))
            .with_children(|m| {
                m.spawn((
                    TimeCardProgress,
                    Node {
                        width: Val::Percent(0.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(COL_AMBER),
                ));
                for &split_s in &STAGE_SPLITS_S {
                    m.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Percent((split_s / STAGE_LENGTH_FINISH_S * 100.0) as f32),
                            top: Val::Px(-2.2),
                            width: Val::Px(2.0),
                            height: Val::Px(8.0),
                            ..default()
                        },
                        BackgroundColor(COL_PAPER),
                    ));
                }
            });

            // Splits + position rows
            card.spawn(Node {
                margin: UiRect::new(Val::Px(24.0), Val::Px(24.0), Val::Px(11.0), Val::Px(10.0)),
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|dl| {
                for (i, &split_s) in STAGE_SPLITS_S.iter().enumerate() {
                    dl.spawn((
                        Node {
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Center,
                            padding: UiRect::axes(Val::Px(0.0), Val::Px(11.5)),
                            border: if i == 0 {
                                UiRect::ZERO
                            } else {
                                UiRect::top(Val::Px(1.0))
                            },
                            ..default()
                        },
                        BorderColor::all(COL_LINE),
                    ))
                    .with_children(|row| {
                        row.spawn(Node {
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(16.0),
                            ..default()
                        })
                        .with_children(|left| {
                            left.spawn((
                                Text::new(format!("Split 0{}", i + 1)),
                                a.text_sans(16.0),
                                TextColor(COL_QUIET),
                            ));
                            left.spawn((
                                Text::new(format!("{:.2} KM", split_s / 1000.0)),
                                a.text_mono_bold(11.5),
                                TextColor(COL_QUIET.with_alpha(0.75)),
                            ));
                        });
                        row.spawn((
                            TimeCardSplitText(i),
                            Text::new("—"),
                            a.text_mono_bold(16.0),
                            TextColor(COL_PAPER),
                        ));
                    });
                }

                dl.spawn((
                    Node {
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        padding: UiRect::axes(Val::Px(0.0), Val::Px(11.5)),
                        border: UiRect::top(Val::Px(1.0)),
                        ..default()
                    },
                    BorderColor::all(COL_LINE),
                ))
                .with_children(|row| {
                    row.spawn((
                        TimeCardPosLabel,
                        Text::new("0.00 km covered"),
                        a.text_sans(16.0),
                        TextColor(COL_QUIET),
                    ));
                    row.spawn((
                        TimeCardPosTime,
                        Text::new("00:00.000"),
                        a.text_mono_bold(16.0),
                        TextColor(COL_AMBER),
                    ));
                });
            });
        });
}

#[allow(deprecated)]
fn spawn_slider_row(
    parent: &mut ChildSpawnerCommands,
    a: &HudAssets,
    label: &str,
    kind: SliderKind,
    init_text: &str,
    focus_idx: usize,
) {
    parent
        .spawn((
            SettingsFocusRow(focus_idx),
            Outline::new(Val::Px(2.0), Val::Px(2.0), Color::NONE),
            Node {
                min_height: Val::Px(64.0),
                align_items: AlignItems::Center,
                column_gap: Val::Px(16.0),
                border: UiRect::top(Val::Px(1.0)),
                ..default()
            },
            BorderColor::all(COL_LINE),
        ))
        .with_children(|row| {
            row.spawn((
                Text::new(label),
                a.text_sans(16.0),
                TextColor(COL_PAPER),
                Node {
                    width: Val::Percent(36.0),
                    flex_shrink: 0.0,
                    ..default()
                },
            ));
            row.spawn((
                kind,
                RelativeCursorPosition::default(),
                Interaction::default(),
                Node {
                    flex_grow: 1.0,
                    height: Val::Px(24.0),
                    align_items: AlignItems::Center,
                    position_type: PositionType::Relative,
                    ..default()
                },
            ))
            .with_children(|track_hit| {
                // Track
                track_hit
                    .spawn((
                        Node {
                            width: Val::Percent(100.0),
                            height: Val::Px(6.0),
                            border_radius: BorderRadius::all(Val::Px(3.0)),
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        BackgroundColor(COL_METER_TRACK),
                    ))
                    .with_child((
                        SliderFill(kind),
                        Node {
                            width: Val::Percent(50.0),
                            height: Val::Percent(100.0),
                            ..default()
                        },
                        BackgroundColor(COL_AMBER),
                    ));
                // Thumb
                track_hit.spawn((
                    SliderThumb(kind),
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Percent(50.0),
                        width: Val::Px(16.0),
                        height: Val::Px(16.0),
                        margin: UiRect::left(Val::Px(-8.0)),
                        border_radius: BorderRadius::all(Val::Px(8.0)),
                        ..default()
                    },
                    BackgroundColor(COL_AMBER),
                ));
            });
            row.spawn((
                SliderValueText(kind),
                Text::new(init_text),
                a.text_mono_bold(16.0),
                TextColor(COL_PAPER),
                TextLayout::new(Justify::Right, LineBreak::NoWrap),
                Node {
                    min_width: Val::Px(48.0),
                    flex_shrink: 0.0,
                    ..default()
                },
            ));
        });
}

// ---------------------------------------------------------------------------
// Spawn all 10 screens once at startup
// ---------------------------------------------------------------------------

fn spawn_all_screens_system(mut commands: Commands, a: Res<HudAssets>) {
    spawn_loading_screen(&mut commands, &a);
    spawn_title_screen(&mut commands, &a);
    spawn_intro_screen(&mut commands, &a);
    spawn_racing_hud(&mut commands, &a);
    spawn_pause_screen(&mut commands, &a);
    spawn_settings_screen(&mut commands, &a);
    spawn_controls_screen(&mut commands, &a);
    spawn_results_screen(&mut commands, &a);
    spawn_replay_screen(&mut commands, &a);
    spawn_film_overlay(&mut commands, &a);
}

fn spawn_loading_screen(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Loading),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                display: Display::Flex,
                ..default()
            },
            BackgroundColor(COL_INK),
            GlobalZIndex(20),
        ))
        .with_children(|root| {
            root.spawn((
                ImageNode::new(a.wordmark.clone()),
                Node {
                    width: Val::Px(352.0),
                    aspect_ratio: Some(506.0 / 84.0),
                    ..default()
                },
            ));
            root.spawn((
                Node {
                    width: Val::Px(352.0),
                    height: Val::Px(3.0),
                    margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(32.0), Val::Px(16.0)),
                    ..default()
                },
                BackgroundColor(COL_LOAD_TRACK),
            ))
            .with_child((
                LoadProgressFill,
                Node {
                    width: Val::Percent(0.0),
                    height: Val::Percent(100.0),
                    ..default()
                },
                BackgroundColor(COL_AMBER),
            ));
            root.spawn((
                LoadLabelText,
                Text::new("LOADING STAGE DATA"),
                a.text_mono_bold(12.8),
                TextColor(COL_QUIET),
            ));
        });
}

fn spawn_title_screen(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Title),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Vw(6.4), Val::Px(32.0)),
                ..default()
            },
            GlobalZIndex(10),
        ))
        .with_children(|root| {
            spawn_scrim(root, a.title_scrim.clone());
            // Mast (top-left)
            root.spawn(Node {
                position_type: PositionType::Absolute,
                left: Val::Vw(6.4),
                top: Val::Percent(7.1),
                align_items: AlignItems::Center,
                column_gap: Val::Px(16.0),
                ..default()
            })
            .with_children(|mast| {
                mast.spawn((
                    ImageNode::new(a.club.clone()),
                    Node {
                        width: Val::Px(46.4),
                        height: Val::Px(23.2),
                        flex_shrink: 0.0,
                        ..default()
                    },
                ));
                mast.spawn((
                    Text::new("ALDER VALLEY MC"),
                    a.text_sans_bold(14.1),
                    LetterSpacing::Px(1.55),
                    TextColor(COL_PAPER),
                ));
                mast.spawn((
                    Node {
                        width: Val::Px(1.0),
                        height: Val::Px(18.4),
                        ..default()
                    },
                    BackgroundColor(COL_LINE),
                ));
                mast.spawn((
                    Text::new("NO. 27"),
                    a.text_mono_bold(12.8),
                    TextColor(COL_QUIET),
                ));
            });

            // Hero block
            root.spawn(Node {
                flex_direction: FlexDirection::Column,
                padding: UiRect::top(Val::Px(22.4)),
                ..default()
            })
            .with_children(|hero| {
                hero.spawn((
                    ImageNode::new(a.wordmark.clone()),
                    Node {
                        width: Val::Px(592.0), // 37rem at 1280x720
                        aspect_ratio: Some(506.0 / 84.0),
                        ..default()
                    },
                ));
                hero.spawn(Node {
                    margin: UiRect::top(Val::Px(20.0)),
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(13.6),
                    ..default()
                })
                .with_children(|stage_row| {
                    spawn_ss4_badge(stage_row, a, 17.9);
                    stage_row.spawn((
                        Text::new("Kestrel Forest"),
                        a.text_sans(26.4),
                        TextColor(COL_PAPER),
                    ));
                });

                // Hero nav (21rem = 336px)
                hero.spawn(Node {
                    width: Val::Px(336.0),
                    margin: UiRect::top(Val::Px(51.2)),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|nav| {
                    nav.spawn(btn_bundle(
                        UiAction::Start,
                        true,
                        Node {
                            width: Val::Percent(100.0),
                            min_height: Val::Px(57.6),
                            padding: UiRect::axes(Val::Px(20.0), Val::Px(8.0)),
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Center,
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                    ))
                    .with_children(|b| {
                        b.spawn((Text::new("START"), a.text_sans_bold(19.5), TextColor(COL_INK)));
                        b.spawn((
                            ImageNode::new(a.chevron.clone()).with_color(COL_INK),
                            Node {
                                width: Val::Px(23.0),
                                height: Val::Px(23.0),
                                ..default()
                            },
                        ));
                    });

                    nav.spawn(Node {
                        width: Val::Percent(100.0),
                        column_gap: Val::Px(8.0),
                        ..default()
                    })
                    .with_children(|row| {
                        row.spawn(btn_bundle(
                            UiAction::OpenSettings(ParentMenu::Title),
                            false,
                            Node {
                                flex_grow: 1.0,
                                flex_basis: Val::Px(0.0),
                                min_height: Val::Px(48.0),
                                padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                column_gap: Val::Px(9.6),
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                        ))
                        .with_children(|b| {
                            b.spawn((
                                ImageNode::new(a.sliders.clone()).with_color(COL_PAPER),
                                Node {
                                    width: Val::Px(18.0),
                                    height: Val::Px(18.0),
                                    ..default()
                                },
                            ));
                            b.spawn((Text::new("Settings"), a.text_sans_bold(14.9), TextColor(COL_PAPER)));
                        });

                        row.spawn(btn_bundle(
                            UiAction::OpenControls(ParentMenu::Title),
                            false,
                            Node {
                                flex_grow: 1.0,
                                flex_basis: Val::Px(0.0),
                                min_height: Val::Px(48.0),
                                padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                column_gap: Val::Px(9.6),
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                        ))
                        .with_children(|b| {
                            b.spawn((
                                ImageNode::new(a.keyboard.clone()).with_color(COL_PAPER),
                                Node {
                                    width: Val::Px(18.0),
                                    height: Val::Px(18.0),
                                    ..default()
                                },
                            ));
                            b.spawn((Text::new("Controls"), a.text_sans_bold(14.9), TextColor(COL_PAPER)));
                        });
                    });
                });
            });

            // Footer stats (bottom-left)
            root.spawn(Node {
                position_type: PositionType::Absolute,
                left: Val::Vw(6.4),
                bottom: Val::Percent(7.1),
                align_items: AlignItems::Center,
                ..default()
            })
            .with_children(|foot| {
                foot.spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.8),
                    ..default()
                })
                .with_children(|s| {
                    s.spawn((
                        TitleDistanceText,
                        Text::new("3.78"),
                        a.text_mono_bold(14.6),
                        TextColor(COL_PAPER),
                    ));
                    s.spawn((Text::new("KM"), a.text_mono_bold(13.1), TextColor(COL_QUIET)));
                });

                foot.spawn((
                    Node {
                        margin: UiRect::left(Val::Px(24.8)),
                        padding: UiRect::left(Val::Px(24.8)),
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.8),
                        border: UiRect::left(Val::Px(1.0)),
                        ..default()
                    },
                    BorderColor::all(COL_LINE),
                ))
                .with_children(|s| {
                    s.spawn((
                        ImageNode::new(a.rain.clone()).with_color(COL_QUIET),
                        Node {
                            width: Val::Px(20.8),
                            height: Val::Px(20.8),
                            ..default()
                        },
                    ));
                    s.spawn((Text::new("WET ASPHALT"), a.text_mono_bold(13.1), TextColor(COL_QUIET)));
                });

                foot.spawn((
                    Node {
                        margin: UiRect::left(Val::Px(24.8)),
                        padding: UiRect::left(Val::Px(24.8)),
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.8),
                        border: UiRect::left(Val::Px(1.0)),
                        ..default()
                    },
                    BorderColor::all(COL_LINE),
                ))
                .with_children(|s| {
                    s.spawn((Text::new("BEST"), a.text_mono_bold(13.1), TextColor(COL_QUIET)));
                    s.spawn((
                        TitleBestText,
                        Text::new("—"),
                        a.text_mono_bold(14.6),
                        TextColor(COL_PAPER),
                    ));
                });
            });

            // Subtle Watch Film trigger (bottom-right, clear of hero/car/left footer)
            root.spawn(btn_bundle(
                UiAction::WatchFilm,
                false,
                Node {
                    position_type: PositionType::Absolute,
                    right: Val::Vw(6.4),
                    bottom: Val::Percent(6.0),
                    min_height: Val::Px(38.0),
                    padding: UiRect::axes(Val::Px(14.0), Val::Px(6.0)),
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
            ))
            .with_children(|b| {
                b.spawn((
                    ImageNode::new(a.film_icon.clone()).with_color(COL_AMBER),
                    Node {
                        width: Val::Px(16.0),
                        height: Val::Px(16.0),
                        ..default()
                    },
                ));
                b.spawn((Text::new("WATCH FILM"), a.text_mono_bold(12.0), TextColor(COL_PAPER)));
            });
        });
}

fn spawn_intro_screen(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Intro),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(COL_INK),
            GlobalZIndex(18),
        ))
        .with_children(|root| {
            root.spawn((
                ImageNode::new(a.intro_tex.clone()),
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    ..default()
                },
            ));
            root.spawn(btn_bundle(
                UiAction::SkipIntro,
                false,
                Node {
                    position_type: PositionType::Absolute,
                    right: Val::Px(32.0),
                    bottom: Val::Px(32.0),
                    min_height: Val::Px(40.0),
                    padding: UiRect::axes(Val::Px(13.6), Val::Px(8.0)),
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(9.6),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
            ))
            .with_children(|b| {
                b.spawn((
                    Node {
                        padding: UiRect::axes(Val::Px(5.6), Val::Px(2.0)),
                        border_radius: BorderRadius::all(Val::Px(2.6)),
                        ..default()
                    },
                    BackgroundColor(COL_PAPER),
                ))
                .with_child((
                    IntroSkipKeyText,
                    Text::new("Enter"),
                    a.text_mono_bold(13.6),
                    TextColor(COL_INK),
                ));
                b.spawn((Text::new("Skip"), a.text_sans_bold(14.9), TextColor(COL_PAPER)));
                b.spawn((
                    ImageNode::new(a.chevron.clone()).with_color(COL_AMBER),
                    Node {
                        width: Val::Px(15.0),
                        height: Val::Px(15.0),
                        ..default()
                    },
                ));
            });
        });
}

fn spawn_racing_hud(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Racing),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                ..default()
            },
            GlobalZIndex(8),
        ))
        .with_children(|root| {
            spawn_scrim(root, a.hud_scrim.clone());
            // Top-left timebox
            root.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(32.0),
                    top: Val::Px(32.0),
                    width: Val::Px(201.6), // 12.6rem
                    padding: UiRect::new(Val::Px(13.6), Val::Px(13.6), Val::Px(10.4), Val::Px(9.6)),
                    flex_direction: FlexDirection::Column,
                    ..default()
                },
                BackgroundColor(COL_MAT),
            ))
            .with_children(|tb| {
                tb.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|top| {
                    spawn_ss4_badge(top, a, 14.7);
                    top.spawn((
                        HudClockText,
                        Text::new("00:00.000"),
                        a.text_mono_bold(21.8),
                        LetterSpacing::Px(-1.20),
                        TextColor(COL_PAPER),
                    ));
                });

                // Stage meter
                tb.spawn((
                    Node {
                        margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(10.9), Val::Px(8.5)),
                        height: Val::Px(3.5),
                        position_type: PositionType::Relative,
                        ..default()
                    },
                    BackgroundColor(COL_METER_TRACK),
                ))
                .with_children(|m| {
                    m.spawn((
                        HudStageFill,
                        Node {
                            width: Val::Percent(0.0),
                            height: Val::Percent(100.0),
                            ..default()
                        },
                        BackgroundColor(COL_AMBER),
                    ));
                    for &split_s in &STAGE_SPLITS_S {
                        m.spawn((
                            Node {
                                position_type: PositionType::Absolute,
                                left: Val::Percent((split_s / STAGE_LENGTH_FINISH_S * 100.0) as f32),
                                top: Val::Px(-2.2),
                                width: Val::Px(2.0),
                                height: Val::Px(8.0),
                                ..default()
                            },
                            BackgroundColor(COL_PAPER),
                        ));
                    }
                });

                // Stage readout
                tb.spawn(Node {
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|ro| {
                    ro.spawn((
                        HudRemainingText,
                        Text::new("3.78 KM TO GO"),
                        a.text_mono_bold(10.9),
                        TextColor(COL_QUIET),
                    ));
                    ro.spawn((
                        HudPenaltyText,
                        Text::new(""),
                        a.text_mono_bold(10.9),
                        TextColor(COL_AMBER),
                    ));
                });

                // Split pop-down banner
                tb.spawn((
                    HudSplitBanner,
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Px(0.0),
                        top: Val::Percent(100.0),
                        margin: UiRect::top(Val::Px(3.5)),
                        width: Val::Percent(100.0),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(9.0)),
                        justify_content: JustifyContent::SpaceBetween,
                        display: Display::None,
                        ..default()
                    },
                    BackgroundColor(COL_MINT),
                ))
                .with_children(|sb| {
                    sb.spawn((
                        HudSplitNoText,
                        Text::new("SPLIT 01"),
                        a.text_mono_bold(12.5),
                        TextColor(COL_INK),
                    ));
                    sb.spawn((
                        HudSplitValText,
                        Text::new("00:00.000"),
                        a.text_mono_bold(12.5),
                        TextColor(COL_INK),
                    ));
                });
            });

            // Top-right pace note
            root.spawn((
                HudNoteBox,
                Node {
                    position_type: PositionType::Absolute,
                    right: Val::Px(32.0),
                    top: Val::Px(32.0),
                    min_height: Val::Px(72.0),
                    align_items: AlignItems::Stretch,
                    display: Display::None,
                    ..default()
                },
                BackgroundColor(COL_MAT),
            ))
            .with_children(|note| {
                note.spawn((
                    HudNoteSymbolBg,
                    Node {
                        width: Val::Px(72.0),
                        height: Val::Px(72.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        flex_shrink: 0.0,
                        ..default()
                    },
                    BackgroundColor(COL_MINT),
                ))
                .with_child((
                    HudNoteArrowImg,
                    ImageNode::new(a.note_gentle.clone()),
                    Node {
                        width: Val::Px(47.5),
                        height: Val::Px(47.5),
                        ..default()
                    },
                ));

                note.spawn(Node {
                    flex_direction: FlexDirection::Column,
                    justify_content: JustifyContent::Center,
                    min_width: Val::Px(128.0),
                    padding: UiRect::axes(Val::Px(16.0), Val::Px(6.4)),
                    ..default()
                })
                .with_children(|cue| {
                    cue.spawn((
                        HudNoteInstructionText,
                        Text::new("5 RIGHT"),
                        a.text_sans_bold(19.8),
                        TextColor(COL_PAPER),
                    ));
                    cue.spawn((
                        HudNoteDistanceText,
                        Text::new("140 M"),
                        a.text_mono_bold(13.8),
                        TextColor(COL_MINT),
                        Node {
                            margin: UiRect::top(Val::Px(4.3)),
                            ..default()
                        },
                    ));
                });

                note.spawn((
                    HudFollowingNoteBox,
                    Node {
                        position_type: PositionType::Absolute,
                        right: Val::Px(0.0),
                        top: Val::Percent(100.0),
                        margin: UiRect::top(Val::Px(3.5)),
                        min_width: Val::Percent(100.0),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(9.0)),
                        justify_content: JustifyContent::FlexEnd,
                        display: Display::None,
                        ..default()
                    },
                    BackgroundColor(COL_MAT),
                ))
                .with_child((
                    HudFollowingNoteText,
                    Text::new(""),
                    a.text_mono_bold(12.2),
                    TextColor(COL_PAPER),
                ));
            });

            // Start lights (top-center, 14%)
            root.spawn((
                HudStartLights,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Percent(50.0),
                    top: Val::Percent(14.0),
                    width: Val::Px(360.0),
                    margin: UiRect::left(Val::Px(-180.0)),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    display: Display::None,
                    ..default()
                },
            ))
            .with_children(|sl| {
                sl.spawn((
                    ImageNode::new(a.lamps_tex.clone()),
                    Node {
                        width: Val::Px(360.0),
                        height: Val::Px(54.0),
                        ..default()
                    },
                ));
                sl.spawn((
                    HudCountText,
                    Text::new("3"),
                    a.text_sans_bold(48.0),
                    TextColor(COL_PAPER),
                    TextShadow {
                        offset: Vec2::new(0.0, 2.0),
                        color: Color::srgba(4.0 / 255.0, 10.0 / 255.0, 13.0 / 255.0, 0.9),
                    },
                    Node {
                        margin: UiRect::top(Val::Px(4.0)),
                        ..default()
                    },
                ));
            });

            // Callout banner (top-center, edge)
            root.spawn((
                HudCalloutBox,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Percent(50.0),
                    top: Val::Px(32.0),
                    padding: UiRect::axes(Val::Px(16.0), Val::Px(10.9)),
                    border: UiRect::left(Val::Px(4.3)),
                    display: Display::None,
                    ..default()
                },
                BackgroundColor(COL_MAT),
                BorderColor::all(COL_AMBER),
                UiTransform::from_translation(Val2::new(Val::Percent(-50.0), Val::Px(0.0))),
            ))
            .with_child((
                HudCalloutText,
                Text::new(""),
                a.text_mono_bold(15.5),
                TextColor(COL_PAPER),
            ));

            // Bottom-left hint + status row
            root.spawn(Node {
                position_type: PositionType::Absolute,
                left: Val::Px(32.0),
                bottom: Val::Px(32.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::FlexStart,
                row_gap: Val::Px(10.0),
                ..default()
            })
            .with_children(|bl| {
                bl.spawn((
                    HudHintBox,
                    Node {
                        padding: UiRect::axes(Val::Px(16.0), Val::Px(11.7)),
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(8.0),
                        display: Display::None,
                        ..default()
                    },
                    BackgroundColor(COL_MAT),
                ))
                .with_children(|hint| {
                    hint.spawn((
                        Node {
                            padding: UiRect::axes(Val::Px(5.6), Val::Px(2.0)),
                            border_radius: BorderRadius::all(Val::Px(2.6)),
                            ..default()
                        },
                        BackgroundColor(COL_PAPER),
                    ))
                    .with_child((
                        HudHintKeyText,
                        Text::new("W / ↑"),
                        a.text_mono_bold(13.6),
                        TextColor(COL_INK),
                    ));
                    hint.spawn((
                        HudHintCopyText,
                        Text::new("Hold to launch on green"),
                        a.text_sans(14.9),
                        TextColor(COL_PAPER),
                    ));
                });

                bl.spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(16.0),
                    ..default()
                })
                .with_children(|st| {
                    st.spawn(Node {
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(6.7),
                        ..default()
                    })
                    .with_children(|w| {
                        w.spawn((
                            ImageNode::new(a.wiper.clone()).with_color(COL_AMBER),
                            Node {
                                width: Val::Px(19.2),
                                height: Val::Px(19.2),
                                ..default()
                            },
                        ));
                        w.spawn((
                            HudWiperText,
                            Text::new("INTERMITTENT"),
                            a.text_mono_bold(12.2),
                            TextColor(COL_PAPER),
                            TextShadow {
                                offset: Vec2::new(0.0, 1.0),
                                color: Color::BLACK,
                            },
                        ));
                    });

                    st.spawn((
                        Node {
                            padding: UiRect::left(Val::Px(16.0)),
                            border: UiRect::left(Val::Px(1.0)),
                            ..default()
                        },
                        BorderColor::all(COL_LINE),
                    ))
                    .with_child((
                        HudCameraText,
                        Text::new("ONBOARD"),
                        a.text_mono_bold(12.2),
                        TextColor(COL_PAPER),
                        TextShadow {
                            offset: Vec2::new(0.0, 1.0),
                            color: Color::BLACK,
                        },
                    ));

                    st.spawn((
                        Node {
                            padding: UiRect::left(Val::Px(16.0)),
                            border: UiRect::left(Val::Px(1.0)),
                            ..default()
                        },
                        BorderColor::all(COL_LINE),
                    ))
                    .with_child((
                        HudPauseHintText,
                        Text::new("ESC · PAUSE"),
                        a.text_mono_bold(12.2),
                        TextColor(COL_PAPER),
                        TextShadow {
                            offset: Vec2::new(0.0, 1.0),
                            color: Color::BLACK,
                        },
                    ));
                });
            });

            // Bottom-right speedbox
            root.spawn(Node {
                position_type: PositionType::Absolute,
                right: Val::Px(32.0),
                bottom: Val::Px(32.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::FlexEnd,
                ..default()
            })
            .with_children(|sb| {
                sb.spawn(Node {
                    width: Val::Px(152.0), // 9.5rem
                    align_items: AlignItems::Baseline,
                    justify_content: JustifyContent::FlexEnd,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        HudGearText,
                        Text::new("A 1"),
                        a.text_mono_bold(18.4),
                        TextColor(COL_AMBER),
                        TextShadow {
                            offset: Vec2::new(0.0, 1.0),
                            color: Color::srgb_u8(3, 6, 8),
                        },
                        Node {
                            margin: UiRect::right(Val::Auto),
                            ..default()
                        },
                    ));
                    row.spawn((
                        HudSpeedText,
                        Text::new("0"),
                        a.text_sans_bold(32.0),
                        TextColor(COL_PAPER),
                        TextShadow {
                            offset: Vec2::new(0.0, 1.0),
                            color: Color::srgb_u8(3, 6, 8),
                        },
                    ));
                    row.spawn((
                        Text::new("KM/H"),
                        a.text_mono_bold(12.0),
                        TextColor(COL_PAPER),
                        TextShadow {
                            offset: Vec2::new(0.0, 1.0),
                            color: Color::srgb_u8(3, 6, 8),
                        },
                    ));
                });

                sb.spawn((
                    Node {
                        width: Val::Px(152.0),
                        height: Val::Px(3.5),
                        margin: UiRect::top(Val::Px(3.0)),
                        ..default()
                    },
                    BackgroundColor(COL_METER_TRACK),
                ))
                .with_child((
                    HudRpmFill,
                    Node {
                        width: Val::Percent(14.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(COL_AMBER),
                ));

                sb.spawn((
                    HudRpmValueText,
                    Text::new("1130 RPM"),
                    a.text_mono_bold(11.5),
                    TextColor(COL_PAPER),
                    Node {
                        margin: UiRect::top(Val::Px(5.1)),
                        display: Display::None,
                        ..default()
                    },
                ));
            });
        });
}

fn spawn_pause_screen(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Pause),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Vw(6.4), Val::Px(32.0)),
                column_gap: Val::Px(32.0),
                ..default()
            },
            GlobalZIndex(12),
        ))
        .with_children(|root| {
            spawn_scrim(root, a.menu_scrim.clone());
            root.spawn(Node {
                width: Val::Px(336.0), // 21rem
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|panel| {
                panel.spawn((
                    Text::new("SS4  /  KESTREL FOREST"),
                    a.text_mono_bold(12.8),
                    LetterSpacing::Px(0.96),
                    TextColor(COL_AMBER),
                ));
                panel.spawn((
                    Text::new("PAUSED"),
                    a.text_heading(49.6),
                    LineHeight::Px(49.6),
                    TextLayout::new(Justify::Left, LineBreak::NoWrap),
                    TextColor(COL_PAPER),
                    Node {
                        margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(13.0), Val::Px(25.0)),
                        ..default()
                    },
                ));

                panel
                    .spawn(Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(8.0),
                        ..default()
                    })
                    .with_children(|st| {
                        // Resume primary
                        st.spawn(btn_bundle(
                            UiAction::Resume,
                            true,
                            Node {
                                width: Val::Percent(100.0),
                                min_height: Val::Px(57.6),
                                padding: UiRect::axes(Val::Px(20.0), Val::Px(8.0)),
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                        ))
                        .with_children(|b| {
                            b.spawn((Text::new("RESUME"), a.text_sans_bold(19.5), TextColor(COL_INK)));
                            b.spawn((
                                ImageNode::new(a.chevron.clone()).with_color(COL_INK),
                                Node {
                                    width: Val::Px(23.0),
                                    height: Val::Px(23.0),
                                    ..default()
                                },
                            ));
                        });

                        let items: [(&str, UiAction, Option<Handle<Image>>); 4] = [
                            ("Restart stage", UiAction::Restart, None),
                            ("Settings", UiAction::OpenSettings(ParentMenu::Pause), Some(a.sliders.clone())),
                            ("Controls", UiAction::OpenControls(ParentMenu::Pause), Some(a.keyboard.clone())),
                            ("Main menu", UiAction::MainMenu, None),
                        ];
                        for (label, act, icon) in items {
                            st.spawn(btn_bundle(
                                act,
                                false,
                                Node {
                                    width: Val::Percent(100.0),
                                    min_height: Val::Px(48.0),
                                    padding: UiRect::axes(Val::Px(20.0), Val::Px(8.0)),
                                    justify_content: JustifyContent::SpaceBetween,
                                    align_items: AlignItems::Center,
                                    border: UiRect::all(Val::Px(1.0)),
                                    ..default()
                                },
                            ))
                            .with_children(|b| {
                                b.spawn((Text::new(label), a.text_sans_bold(14.9), TextColor(COL_PAPER)));
                                if let Some(ico) = icon {
                                    b.spawn((
                                        ImageNode::new(ico).with_color(COL_QUIET),
                                        Node {
                                            width: Val::Px(18.0),
                                            height: Val::Px(18.0),
                                            ..default()
                                        },
                                    ));
                                }
                            });
                        }
                    });
            });

            spawn_time_card(root, a);
        });
}

fn spawn_settings_screen(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Settings),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Vw(6.4), Val::Px(32.0)),
                ..default()
            },
            GlobalZIndex(14),
        ))
        .with_children(|root| {
            spawn_scrim(root, a.menu_scrim.clone());
            root.spawn(Node {
                width: Val::Px(496.0), // 31rem
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|panel| {
                panel.spawn((
                    Text::new("SS4  /  SETUP"),
                    a.text_mono_bold(12.8),
                    LetterSpacing::Px(0.96),
                    TextColor(COL_AMBER),
                ));
                panel.spawn((
                    Text::new("SETTINGS"),
                    a.text_heading(49.6),
                    LineHeight::Px(49.6),
                    TextLayout::new(Justify::Left, LineBreak::NoWrap),
                    TextColor(COL_PAPER),
                    Node {
                        margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(12.4), Val::Px(26.8)),
                        ..default()
                    },
                ));

                panel
                    .spawn(Node {
                        flex_direction: FlexDirection::Column,
                        ..default()
                    })
                    .with_children(|opts| {
                        // Quality group
                        opts.spawn((
                            SettingsFocusRow(0),
                            Outline::new(Val::Px(2.0), Val::Px(2.0), Color::NONE),
                            Node {
                                min_height: Val::Px(64.0),
                                align_items: AlignItems::Center,
                                column_gap: Val::Px(16.0),
                                border: UiRect::top(Val::Px(1.0)),
                                ..default()
                            },
                            BorderColor::all(COL_LINE),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                Text::new("Quality"),
                                a.text_sans(16.0),
                                TextColor(COL_PAPER),
                                Node {
                                    width: Val::Percent(36.0),
                                    flex_shrink: 0.0,
                                    ..default()
                                },
                            ));
                            row.spawn(Node {
                                flex_grow: 1.0,
                                column_gap: Val::Px(3.2),
                                ..default()
                            })
                            .with_children(|grp| {
                                for (q, label) in [
                                    (Quality::Low, "Low"),
                                    (Quality::Medium, "Medium"),
                                    (Quality::High, "High"),
                                ] {
                                    grp.spawn((
                                        QualityBtn(q),
                                        btn_bundle(
                                            UiAction::SetQuality(q),
                                            false,
                                            Node {
                                                flex_grow: 1.0,
                                                flex_basis: Val::Px(0.0),
                                                min_height: Val::Px(36.8),
                                                justify_content: JustifyContent::Center,
                                                align_items: AlignItems::Center,
                                                border: UiRect::all(Val::Px(1.0)),
                                                ..default()
                                            },
                                        ),
                                    ))
                                    .with_child((
                                        Text::new(label),
                                        a.text_sans_bold(14.9),
                                        TextColor(COL_PAPER),
                                    ));
                                }
                            });
                        });

                        spawn_slider_row(opts, a, "Volume", SliderKind::Volume, "75%", 1);
                        spawn_slider_row(opts, a, "Steering sensitivity", SliderKind::Sensitivity, "100%", 2);
                        spawn_slider_row(opts, a, "Field of view", SliderKind::Fov, "74°", 3);

                        // Transmission group
                        opts.spawn((
                            SettingsFocusRow(4),
                            Outline::new(Val::Px(2.0), Val::Px(2.0), Color::NONE),
                            Node {
                                min_height: Val::Px(64.0),
                                align_items: AlignItems::Center,
                                column_gap: Val::Px(16.0),
                                border: UiRect::axes(Val::Px(0.0), Val::Px(1.0)),
                                ..default()
                            },
                            BorderColor::all(COL_LINE),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                Text::new("Transmission"),
                                a.text_sans(16.0),
                                TextColor(COL_PAPER),
                                Node {
                                    width: Val::Percent(36.0),
                                    flex_shrink: 0.0,
                                    ..default()
                                },
                            ));
                            row.spawn(Node {
                                flex_grow: 1.0,
                                column_gap: Val::Px(3.2),
                                ..default()
                            })
                            .with_children(|grp| {
                                for (auto, label) in [(true, "Automatic"), (false, "Manual")] {
                                    grp.spawn((
                                        AutoBtn(auto),
                                        btn_bundle(
                                            UiAction::SetAuto(auto),
                                            false,
                                            Node {
                                                flex_grow: 1.0,
                                                flex_basis: Val::Px(0.0),
                                                min_height: Val::Px(36.8),
                                                justify_content: JustifyContent::Center,
                                                align_items: AlignItems::Center,
                                                border: UiRect::all(Val::Px(1.0)),
                                                ..default()
                                            },
                                        ),
                                    ))
                                    .with_child((
                                        Text::new(label),
                                        a.text_sans_bold(14.9),
                                        TextColor(COL_PAPER),
                                    ));
                                }
                            });
                        });
                    });

                panel
                    .spawn((
                        SettingsFocusRow(5),
                        Outline::new(Val::Px(2.0), Val::Px(2.0), Color::NONE),
                        btn_bundle(
                            UiAction::BackFromSubmenu,
                            false,
                            Node {
                                margin: UiRect::top(Val::Px(28.8)),
                                min_width: Val::Px(144.0),
                                min_height: Val::Px(48.0),
                                align_self: AlignSelf::FlexStart,
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                padding: UiRect::axes(Val::Px(20.0), Val::Px(8.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                        ),
                    ))
                    .with_child((Text::new("←  Back"), a.text_sans_bold(14.9), TextColor(COL_PAPER)));
            });
        });
}

fn spawn_controls_screen(commands: &mut Commands, a: &HudAssets) {
    let rows: [(&str, &str, &str); 10] = [
        ("Accelerate", "W  /  ↑", "RT"),
        ("Brake · hold to reverse", "S  /  ↓", "LT"),
        ("Steer", "A D  /  ← →", "Left stick"),
        ("Handbrake", "Space", "A"),
        ("Shift down / up", "Q / E", "LB / RB"),
        ("Auto / manual", "M", "Settings"),
        ("Wiper speed", "F", "X"),
        ("Camera", "C", "Y"),
        ("Reset  +5 s", "R", "B"),
        ("Pause", "Esc  /  P", "Start"),
    ];

    commands
        .spawn((
            ScreenRoot(GameMode::Controls),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Vw(6.4), Val::Px(32.0)),
                ..default()
            },
            GlobalZIndex(14),
        ))
        .with_children(|root| {
            spawn_scrim(root, a.menu_scrim.clone());
            root.spawn(Node {
                width: Val::Px(496.0),
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|panel| {
                panel.spawn((
                    Text::new("SS4  /  DRIVER BRIEFING"),
                    a.text_mono_bold(12.8),
                    LetterSpacing::Px(0.96),
                    TextColor(COL_AMBER),
                ));
                panel.spawn((
                    Text::new("CONTROLS"),
                    a.text_heading(49.6),
                    LineHeight::Px(49.6),
                    TextLayout::new(Justify::Left, LineBreak::NoWrap),
                    TextColor(COL_PAPER),
                    Node {
                        margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(13.4), Val::Px(24.0)),
                        ..default()
                    },
                ));

                // Header row
                panel
                    .spawn(Node {
                        padding: UiRect::bottom(Val::Px(12.8)),
                        ..default()
                    })
                    .with_children(|hdr| {
                        hdr.spawn((
                            Text::new("ACTION"),
                            a.text_mono_bold(12.8),
                            TextColor(COL_QUIET),
                            Node {
                                width: Val::Percent(45.0),
                                ..default()
                            },
                        ));
                        hdr.spawn((
                            Text::new("KEYBOARD"),
                            a.text_mono_bold(12.8),
                            TextColor(COL_QUIET),
                            Node {
                                width: Val::Percent(31.0),
                                ..default()
                            },
                        ));
                        hdr.spawn((
                            Text::new("GAMEPAD"),
                            a.text_mono_bold(12.8),
                            TextColor(COL_QUIET),
                            Node {
                                width: Val::Percent(24.0),
                                ..default()
                            },
                        ));
                    });

                for (act, kb, pad) in rows {
                    panel
                        .spawn((
                            Node {
                                padding: UiRect::axes(Val::Px(0.0), Val::Px(6.8)),
                                border: UiRect::top(Val::Px(1.0)),
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BorderColor::all(COL_LINE),
                        ))
                        .with_children(|r| {
                            r.spawn((
                                Text::new(act),
                                a.text_sans(15.4),
                                TextColor(COL_PAPER),
                                Node {
                                    width: Val::Percent(45.0),
                                    ..default()
                                },
                            ));
                            r.spawn((
                                Text::new(kb),
                                a.text_mono_bold(14.4),
                                TextColor(COL_PAPER),
                                Node {
                                    width: Val::Percent(31.0),
                                    ..default()
                                },
                            ));
                            r.spawn((
                                Text::new(pad),
                                a.text_mono_bold(14.4),
                                TextColor(COL_QUIET),
                                Node {
                                    width: Val::Percent(24.0),
                                    ..default()
                                },
                            ));
                        });
                }

                panel.spawn((
                    Text::new("Lower numbers mean tighter turns. Cross the flying finish at speed, then brake to a stop at the control."),
                    a.text_sans(14.7),
                    TextColor(COL_QUIET),
                    Node {
                        margin: UiRect::top(Val::Px(13.6)),
                        ..default()
                    },
                ));

                panel
                    .spawn(btn_bundle(
                        UiAction::BackFromSubmenu,
                        false,
                        Node {
                            margin: UiRect::top(Val::Px(20.8)),
                            min_width: Val::Px(144.0),
                            min_height: Val::Px(48.0),
                            align_self: AlignSelf::FlexStart,
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            padding: UiRect::axes(Val::Px(20.0), Val::Px(8.0)),
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                    ))
                    .with_child((Text::new("←  Back"), a.text_sans_bold(14.9), TextColor(COL_PAPER)));
            });
        });
}

fn spawn_results_screen(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Results),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Vw(6.4), Val::Px(32.0)),
                column_gap: Val::Px(32.0),
                ..default()
            },
            GlobalZIndex(12),
        ))
        .with_children(|root| {
            spawn_scrim(root, a.menu_scrim.clone());
            root.spawn(Node {
                width: Val::Px(496.0),
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|panel| {
                panel.spawn((
                    Text::new("SS4  /  KESTREL FOREST"),
                    a.text_mono_bold(12.8),
                    LetterSpacing::Px(0.96),
                    TextColor(COL_AMBER),
                ));
                panel.spawn((
                    Text::new("STAGE COMPLETE"),
                    a.text_heading(49.6),
                    LineHeight::Px(49.6),
                    TextLayout::new(Justify::Left, LineBreak::NoWrap),
                    TextColor(COL_PAPER),
                    Node {
                        margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(13.0), Val::Px(13.0)),
                        ..default()
                    },
                ));

                panel
                    .spawn(Node {
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|rl| {
                        rl.spawn((
                            ResultsFinishTime,
                            Text::new("00:00.000"),
                            a.text_mono_bold(48.0),
                            LetterSpacing::Px(-3.60),
                            TextColor(COL_PAPER),
                        ));
                        rl.spawn((
                            ResultsRecordBadge,
                            Node {
                                padding: UiRect::axes(Val::Px(8.8), Val::Px(5.6)),
                                display: Display::None,
                                ..default()
                            },
                            BackgroundColor(COL_MINT),
                        ))
                        .with_child((
                            Text::new("NEW BEST"),
                            a.text_mono_bold(12.8),
                            TextColor(COL_INK),
                        ));
                    });

                panel
                    .spawn(Node {
                        margin: UiRect::new(Val::Px(0.0), Val::Px(0.0), Val::Px(9.0), Val::Px(20.0)),
                        flex_direction: FlexDirection::Column,
                        ..default()
                    })
                    .with_children(|dl| {
                        let spawn_dl = |dl: &mut ChildSpawnerCommands,
                                        dt: &str,
                                        row_marker: bool,
                                        val_kind: u8| {
                            let mut ec = dl.spawn((
                                Node {
                                    justify_content: JustifyContent::SpaceBetween,
                                    align_items: AlignItems::Center,
                                    padding: UiRect::axes(Val::Px(0.0), Val::Px(11.5)),
                                    border: UiRect::top(Val::Px(1.0)),
                                    display: if row_marker {
                                        Display::None
                                    } else {
                                        Display::Flex
                                    },
                                    ..default()
                                },
                                BorderColor::all(COL_LINE),
                            ));
                            if row_marker {
                                ec.insert(ResultsRawRow);
                            }
                            ec.with_children(|row| {
                                row.spawn((Text::new(dt), a.text_sans(16.0), TextColor(COL_QUIET)));
                                let mut vc = row.spawn((
                                    Text::new("—"),
                                    a.text_mono_bold(16.0),
                                    TextColor(COL_PAPER),
                                ));
                                match val_kind {
                                    0 => {
                                        vc.insert(ResultsAvgSpeed);
                                    }
                                    1 => {
                                        vc.insert(ResultsRawTime);
                                    }
                                    2 => {
                                        vc.insert(ResultsPenalty);
                                    }
                                    _ => {
                                        vc.insert(ResultsBest);
                                    }
                                }
                            });
                        };
                        spawn_dl(dl, "Average speed", false, 0);
                        spawn_dl(dl, "Driving time", true, 1);
                        spawn_dl(dl, "Penalties", false, 2);
                        spawn_dl(dl, "Personal best", false, 3);
                    });

                panel
                    .spawn(Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(8.0),
                        ..default()
                    })
                    .with_children(|nav| {
                        nav.spawn(btn_bundle(
                            UiAction::OpenReplay,
                            true,
                            Node {
                                width: Val::Percent(100.0),
                                min_height: Val::Px(57.6),
                                padding: UiRect::axes(Val::Px(20.0), Val::Px(8.0)),
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                        ))
                        .with_children(|b| {
                            b.spawn((
                                Text::new("BREAKDOWN REPLAY"),
                                a.text_sans_bold(19.5),
                                TextColor(COL_INK),
                            ));
                            b.spawn((
                                ImageNode::new(a.chevron.clone()).with_color(COL_INK),
                                Node {
                                    width: Val::Px(23.0),
                                    height: Val::Px(23.0),
                                    ..default()
                                },
                            ));
                        });
                        nav.spawn(Node {
                            column_gap: Val::Px(8.0),
                            ..default()
                        })
                        .with_children(|row| {
                            for (label, act) in [
                                ("Restart stage", UiAction::Restart),
                                ("Main menu", UiAction::MainMenu),
                            ] {
                                row.spawn(btn_bundle(
                                    act,
                                    false,
                                    Node {
                                        flex_grow: 1.0,
                                        flex_basis: Val::Px(0.0),
                                        min_height: Val::Px(48.0),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        border: UiRect::all(Val::Px(1.0)),
                                        ..default()
                                    },
                                ))
                                .with_child((
                                    Text::new(label),
                                    a.text_sans_bold(14.9),
                                    TextColor(COL_PAPER),
                                ));
                            }
                        });
                    });
            });

            spawn_time_card(root, a);
        });
}

#[allow(deprecated)]
fn spawn_replay_screen(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Replay),
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::axes(Val::Px(32.0), Val::Px(24.8)),
                ..default()
            },
            GlobalZIndex(10),
        ))
        .with_children(|root| {
            spawn_scrim(root, a.replay_scrim.clone());
            // Header
            root.spawn(Node {
                width: Val::Percent(100.0),
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                ..default()
            })
            .with_children(|hdr| {
                hdr.spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|left| {
                    left.spawn((
                        ImageNode::new(a.replay_skew.clone()),
                        Node {
                            width: Val::Px(12.0),
                            height: Val::Px(13.0),
                            ..default()
                        },
                    ));
                    left.spawn((
                        ReplayCamText,
                        Text::new("BREAKDOWN  /  ONBOARD"),
                        a.text_mono_bold(12.8),
                        TextColor(COL_PAPER),
                    ));
                });

                hdr.spawn((
                    ReplayKeysText,
                    Text::new("Q / E  PASS     ← / →  5 S     C  CAMERA"),
                    a.text_mono_bold(11.5),
                    TextColor(COL_PAPER),
                    TextShadow {
                        offset: Vec2::new(0.0, 1.0),
                        color: Color::srgb_u8(3, 6, 8),
                    },
                ));

                hdr.spawn(btn_bundle(
                    UiAction::ReturnResults,
                    false,
                    Node {
                        min_height: Val::Px(43.2),
                        padding: UiRect::axes(Val::Px(12.8), Val::Px(8.0)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                ))
                .with_child((Text::new("←  Results"), a.text_sans_bold(14.9), TextColor(COL_PAPER)));
            });

            // Bottom transport
            root.spawn(Node {
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(11.2),
                ..default()
            })
            .with_children(|tr| {
                tr.spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(16.0),
                    ..default()
                })
                .with_children(|scrub| {
                    scrub
                        .spawn(btn_bundle(
                            UiAction::ToggleReplayPlay,
                            false,
                            Node {
                                min_width: Val::Px(80.0),
                                min_height: Val::Px(43.2),
                                padding: UiRect::axes(Val::Px(12.8), Val::Px(8.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                        ))
                        .with_child((
                            ReplayToggleText,
                            Text::new("Pause"),
                            a.text_sans_bold(14.9),
                            TextColor(COL_PAPER),
                        ));
                    scrub.spawn((
                        ReplayElapsedText,
                        Text::new("00:00"),
                        a.text_mono_bold(12.8),
                        TextColor(COL_PAPER),
                    ));
                    scrub
                        .spawn((
                            SliderKind::ReplayTimeline,
                            RelativeCursorPosition::default(),
                            Interaction::default(),
                            Node {
                                flex_grow: 1.0,
                                height: Val::Px(24.0),
                                align_items: AlignItems::Center,
                                position_type: PositionType::Relative,
                                ..default()
                            },
                        ))
                        .with_children(|bar| {
                            bar.spawn((
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Px(6.0),
                                    border_radius: BorderRadius::all(Val::Px(3.0)),
                                    overflow: Overflow::clip(),
                                    ..default()
                                },
                                BackgroundColor(COL_METER_TRACK),
                            ))
                            .with_child((
                                SliderFill(SliderKind::ReplayTimeline),
                                Node {
                                    width: Val::Percent(0.0),
                                    height: Val::Percent(100.0),
                                    ..default()
                                },
                                BackgroundColor(COL_AMBER),
                            ));
                            bar.spawn((
                                SliderThumb(SliderKind::ReplayTimeline),
                                Node {
                                    position_type: PositionType::Absolute,
                                    left: Val::Percent(0.0),
                                    width: Val::Px(16.0),
                                    height: Val::Px(16.0),
                                    margin: UiRect::left(Val::Px(-8.0)),
                                    border_radius: BorderRadius::all(Val::Px(8.0)),
                                    ..default()
                                },
                                BackgroundColor(COL_AMBER),
                            ));
                        });
                    scrub.spawn((
                        ReplayDurationText,
                        Text::new("00:00"),
                        a.text_mono_bold(12.8),
                        TextColor(COL_PAPER),
                    ));
                });

                // 7 pass buttons
                tr.spawn(Node {
                    width: Val::Percent(100.0),
                    column_gap: Val::Px(5.6),
                    ..default()
                })
                .with_children(|nav| {
                    for (i, pass) in ReplayPass::ALL.iter().enumerate() {
                        nav.spawn((
                            PassBtn(*pass),
                            btn_bundle(
                                UiAction::SetPass(*pass),
                                false,
                                Node {
                                    flex_grow: 1.0,
                                    flex_basis: Val::Px(0.0),
                                    min_height: Val::Px(43.2),
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    column_gap: Val::Px(8.0),
                                    border: UiRect::all(Val::Px(1.0)),
                                    ..default()
                                },
                            ),
                        ))
                        .with_children(|b| {
                            b.spawn((
                                Text::new(format!("{}", i + 1)),
                                a.text_mono(12.5),
                                TextColor(COL_QUIET),
                            ));
                            b.spawn((
                                Text::new(pass.label()),
                                a.text_sans_bold(14.9),
                                TextColor(COL_PAPER),
                            ));
                        });
                    }
                });
            });
        });
}

#[allow(deprecated)]
fn spawn_film_overlay(commands: &mut Commands, a: &HudAssets) {
    commands
        .spawn((
            ScreenRoot(GameMode::Film),
            FilmHudOverlay,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                display: Display::None,
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::axes(Val::Px(32.0), Val::Px(24.0)),
                ..default()
            },
            GlobalZIndex(10),
        ))
        .with_children(|root| {
            // Top bar
            root.spawn(Node {
                width: Val::Percent(100.0),
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                ..default()
            })
            .with_children(|hdr| {
                hdr.spawn((
                    Node {
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(10.0),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                        ..default()
                    },
                    BackgroundColor(COL_MAT),
                ))
                .with_children(|l| {
                    l.spawn((
                        ImageNode::new(a.replay_skew.clone()),
                        Node {
                            width: Val::Px(11.0),
                            height: Val::Px(12.0),
                            ..default()
                        },
                    ));
                    l.spawn((
                        FilmBeatHeaderText,
                        Text::new("FILM  /  BEAT 1 — ONBOARD"),
                        a.text_mono_bold(12.5),
                        TextColor(COL_PAPER),
                    ));
                    l.spawn((
                        FilmFrameCounterText,
                        Text::new("0001 / 1350"),
                        a.text_mono(12.0),
                        TextColor(COL_AMBER),
                    ));
                });

                hdr.spawn(btn_bundle(
                    UiAction::MainMenu,
                    false,
                    Node {
                        min_height: Val::Px(38.0),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                ))
                .with_child((Text::new("←  Title"), a.text_sans_bold(13.8), TextColor(COL_PAPER)));
            });

            // Bottom transport
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    padding: UiRect::all(Val::Px(12.0)),
                    ..default()
                },
                BackgroundColor(COL_MAT.with_alpha(0.75)),
            ))
            .with_children(|tr| {
                tr.spawn(Node {
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(14.0),
                    ..default()
                })
                .with_children(|scrub| {
                    scrub
                        .spawn(btn_bundle(
                            UiAction::ToggleFilmPlay,
                            false,
                            Node {
                                min_width: Val::Px(76.0),
                                min_height: Val::Px(36.0),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                        ))
                        .with_child((
                            FilmToggleText,
                            Text::new("Pause"),
                            a.text_sans_bold(13.8),
                            TextColor(COL_PAPER),
                        ));
                    scrub.spawn((
                        FilmElapsedText,
                        Text::new("00:00.0"),
                        a.text_mono_bold(12.5),
                        TextColor(COL_PAPER),
                    ));
                    scrub
                        .spawn((
                            SliderKind::FilmTimeline,
                            RelativeCursorPosition::default(),
                            Interaction::default(),
                            Node {
                                flex_grow: 1.0,
                                height: Val::Px(22.0),
                                align_items: AlignItems::Center,
                                position_type: PositionType::Relative,
                                ..default()
                            },
                        ))
                        .with_children(|bar| {
                            bar.spawn((
                                Node {
                                    width: Val::Percent(100.0),
                                    height: Val::Px(5.0),
                                    border_radius: BorderRadius::all(Val::Px(2.5)),
                                    overflow: Overflow::clip(),
                                    ..default()
                                },
                                BackgroundColor(COL_METER_TRACK),
                            ))
                            .with_child((
                                SliderFill(SliderKind::FilmTimeline),
                                Node {
                                    width: Val::Percent(0.0),
                                    height: Val::Percent(100.0),
                                    ..default()
                                },
                                BackgroundColor(COL_AMBER),
                            ));
                            bar.spawn((
                                SliderThumb(SliderKind::FilmTimeline),
                                Node {
                                    position_type: PositionType::Absolute,
                                    left: Val::Percent(0.0),
                                    width: Val::Px(14.0),
                                    height: Val::Px(14.0),
                                    margin: UiRect::left(Val::Px(-7.0)),
                                    border_radius: BorderRadius::all(Val::Px(7.0)),
                                    ..default()
                                },
                                BackgroundColor(COL_AMBER),
                            ));
                        });
                    scrub.spawn((
                        Text::new("00:45.0"),
                        a.text_mono_bold(12.5),
                        TextColor(COL_QUIET),
                    ));
                });

                tr.spawn(Node {
                    width: Val::Percent(100.0),
                    column_gap: Val::Px(5.0),
                    ..default()
                })
                .with_children(|nav| {
                    for (i, label) in FILM_BEAT_LABELS.iter().enumerate() {
                        nav.spawn((
                            FilmBeatBtn(i),
                            btn_bundle(
                                UiAction::JumpFilmBeat(i),
                                false,
                                Node {
                                    flex_grow: 1.0,
                                    flex_basis: Val::Px(0.0),
                                    min_height: Val::Px(32.0),
                                    justify_content: JustifyContent::Center,
                                    align_items: AlignItems::Center,
                                    column_gap: Val::Px(6.0),
                                    border: UiRect::all(Val::Px(1.0)),
                                    ..default()
                                },
                            ),
                        ))
                        .with_children(|b| {
                            b.spawn((Text::new(format!("{}", i + 1)), a.text_mono(11.0), TextColor(COL_QUIET)));
                            b.spawn((Text::new(*label), a.text_sans_bold(12.5), TextColor(COL_PAPER)));
                        });
                    }
                });
            });
        });
}

// ---------------------------------------------------------------------------
// Update Systems
// ---------------------------------------------------------------------------

fn sync_screen_visibility_system(
    mode: Res<State<GameMode>>,
    windows: Query<&Window>,
    mut ui_scale: ResMut<UiScale>,
    film_cfg: Res<FilmConfig>,
    ui: Res<UiControlState>,
    mut roots: Query<(&ScreenRoot, &mut Node)>,
) {
    // Keep CSS root `font-size: clamp(13px, min(1.25vw, 2.22vh), 22px)` scaling relative to 16px @ 1280x720.
    if let Ok(win) = windows.single() {
        let w = win.resolution.width();
        let h = win.resolution.height();
        let rem = (0.0125 * w).min(0.0222 * h).clamp(13.0, 22.0);
        let scale = (rem / 16.0).clamp(0.5, 2.5);
        if (ui_scale.0 - scale).abs() > 0.005 {
            ui_scale.0 = scale;
        }
    }

    let current = *mode.get();
    let offline_film = film_cfg.export_dir.is_some() || film_cfg.export_mp4.is_some();

    for (root, mut node) in &mut roots {
        let visible = match root.0 {
            GameMode::Racing => current == GameMode::Racing || current == GameMode::Countdown,
            GameMode::Film => current == GameMode::Film && ui.film_hud_visible && !offline_film,
            other => current == other,
        };
        node.display = if visible { Display::Flex } else { Display::None };
    }
}

#[allow(deprecated)]
fn handle_hud_buttons_system(
    mut ui: ResMut<UiControlState>,
    mut btns: Query<(&Interaction, &HudButton, &mut BackgroundColor), Changed<Interaction>>,
) {
    for (interaction, btn, mut bg) in &mut btns {
        match interaction {
            Interaction::Pressed => {
                ui.push(btn.action);
                bg.0 = if btn.primary || btn.group_active {
                    COL_AMBER_HOVER
                } else {
                    COL_BTN_HOVER
                };
            }
            Interaction::Hovered => {
                bg.0 = if btn.primary || btn.group_active {
                    COL_AMBER_HOVER
                } else {
                    COL_BTN_HOVER
                };
            }
            Interaction::None => {
                bg.0 = if btn.primary || btn.group_active {
                    COL_AMBER
                } else {
                    COL_BTN_BG
                };
            }
        }
    }
}

#[allow(deprecated)]
fn handle_sliders_system(
    mouse: Res<ButtonInput<MouseButton>>,
    mut rt: ResMut<HudRuntime>,
    mut ui: ResMut<UiControlState>,
    sliders: Query<(&SliderKind, &Interaction, &RelativeCursorPosition)>,
) {
    if !mouse.pressed(MouseButton::Left) {
        rt.active_slider = None;
        return;
    }
    if rt.active_slider.is_none() && mouse.just_pressed(MouseButton::Left) {
        for (kind, interaction, _) in &sliders {
            if *interaction == Interaction::Pressed || *interaction == Interaction::Hovered {
                rt.active_slider = Some(*kind);
                break;
            }
        }
    }
    let Some(active) = rt.active_slider else {
        return;
    };
    for (kind, _, rel) in &sliders {
        if *kind != active {
            continue;
        }
        let Some(pos) = rel.normalized else { continue };
        let t = (pos.x + 0.5).clamp(0.0, 1.0);
        match kind {
            SliderKind::Volume => ui.push(UiAction::SetVolume(t)),
            SliderKind::Sensitivity => ui.push(UiAction::SetSensitivity(0.4 + t * 1.2)),
            SliderKind::Fov => ui.push(UiAction::SetFov(64.0 + t * 28.0)),
            SliderKind::ReplayTimeline => ui.push(UiAction::SeekReplayFraction(t as f64)),
            SliderKind::FilmTimeline => ui.push(UiAction::SeekFilmFraction(t as f64)),
        }
    }
}

fn update_loading_and_title_system(
    mode: Res<State<GameMode>>,
    session: Res<SessionState>,
    stage: Res<StageMetrics>,
    best: Res<BestTime>,
    mut load_fill: Query<&mut Node, With<LoadProgressFill>>,
    mut load_text: Query<&mut Text, (With<LoadLabelText>, Without<TitleDistanceText>, Without<TitleBestText>)>,
    mut dist_text: Query<&mut Text, (With<TitleDistanceText>, Without<TitleBestText>)>,
    mut best_text: Query<&mut Text, With<TitleBestText>>,
) {
    if *mode.get() == GameMode::Loading {
        let pct = (session.load_progress.clamp(0.0, 1.0) * 100.0).round();
        for mut node in &mut load_fill {
            node.width = Val::Percent(pct);
        }
        let label = if session.load_label.is_empty() {
            "LOADING STAGE DATA".to_string()
        } else {
            format!("{}  /  {:.0}%", session.load_label.to_uppercase(), pct)
        };
        for mut t in &mut load_text {
            if t.0 != label {
                t.0 = label.clone();
            }
        }
    }
    if *mode.get() == GameMode::Title {
        let dist = format!("{:.2}", stage.length / 1000.0);
        for mut t in &mut dist_text {
            if t.0 != dist {
                t.0 = dist.clone();
            }
        }
        let best_s = best
            .seconds
            .map(format_time)
            .unwrap_or_else(|| "—".to_string());
        for mut t in &mut best_text {
            if t.0 != best_s {
                t.0 = best_s.clone();
            }
        }
    }
}

fn resolve_ffmpeg_bin() -> std::path::PathBuf {
    #[cfg(windows)]
    use std::os::windows::process::CommandExt;

    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let winget_links = std::path::PathBuf::from(&local)
            .join("Microsoft")
            .join("WinGet")
            .join("Links")
            .join("ffmpeg.exe");
        if winget_links.is_file() {
            return winget_links;
        }
        let pkgs = std::path::PathBuf::from(&local)
            .join("Microsoft")
            .join("WinGet")
            .join("Packages");
        if let Ok(entries) = std::fs::read_dir(pkgs) {
            for entry in entries.flatten() {
                if entry.file_name().to_string_lossy().contains("FFmpeg")
                    && let Ok(sub) = std::fs::read_dir(entry.path())
                {
                    for s in sub.flatten() {
                        let candidate = s.path().join("bin").join("ffmpeg.exe");
                        if candidate.is_file() {
                            return candidate;
                        }
                    }
                }
            }
        }
    }
    let mut where_cmd = Command::new("where.exe");
    where_cmd.arg("ffmpeg.exe");
    #[cfg(windows)]
    where_cmd.creation_flags(0x0800_0000);
    if let Ok(out) = where_cmd.output()
        && out.status.success()
        && let Some(first) = String::from_utf8_lossy(&out.stdout).lines().next()
    {
        let p = std::path::PathBuf::from(first.trim());
        if p.is_file() {
            return p;
        }
    }
    std::path::PathBuf::from("ffmpeg")
}

fn update_intro_video_system(
    mode: Res<State<GameMode>>,
    time: Res<Time>,
    input: Res<InputState>,
    assets: Res<HudAssets>,
    mut images: ResMut<Assets<Image>>,
    mut player: ResMut<IntroPlayer>,
    mut intro_clock: ResMut<IntroVideoClock>,
    mut ui: ResMut<UiControlState>,
    mut skip_key: Query<&mut Text, With<IntroSkipKeyText>>,
) {
    if *mode.get() != GameMode::Intro {
        if player.active {
            player.stop();
        }
        intro_clock.0 = 0.0;
        return;
    }

    for mut t in &mut skip_key {
        let k = if input.uses_pad { "A" } else { "Enter" };
        if t.0 != k {
            t.0 = k.to_string();
        }
    }

    if !player.active {
        player.active = true;
        player.elapsed = 0.0;
        player.last_frame_at = 0.0;
        player.got_frame = false;
        player.frame_accum = 0.0;
        player.frames_decoded = 0;
        intro_clock.0 = 0.0;

        let vf = format!(
            "scale={INTRO_W}:{INTRO_H}:force_original_aspect_ratio=decrease,pad={INTRO_W}:{INTRO_H}:(ow-iw)/2:(oh-ih)/2:color=#0c1215"
        );
        let mut cmd = Command::new(resolve_ffmpeg_bin());
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "assets/media/launch.mp4",
            "-vf",
            &vf,
            "-r",
            "24",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let spawned = cmd.spawn();

        match spawned {
            Ok(mut child) => {
                if let Some(mut stdout) = child.stdout.take() {
                    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(2);
                    std::thread::spawn(move || {
                        let frame_bytes = (INTRO_W * INTRO_H * 4) as usize;
                        loop {
                            let mut buf = vec![0u8; frame_bytes];
                            if stdout.read_exact(&mut buf).is_err() {
                                break;
                            }
                            if tx.send(buf).is_err() {
                                break;
                            }
                        }
                    });
                    player.child = Some(Mutex::new(child));
                    player.rx = Some(Mutex::new(rx));
                } else {
                    player.stop();
                    ui.intro_finished = true;
                }
            }
            Err(_) => {
                player.stop();
                ui.intro_finished = true;
            }
        }
        return;
    }

    let dt = time.delta_secs_f64().clamp(0.0, 0.1);
    player.elapsed += dt;
    player.frame_accum += dt;

    let mut disconnected = false;
    let mut new_frame: Option<Vec<u8>> = None;
    if player.frame_accum >= 1.0 / 24.0
        && let Some(rx_mutex) = player.rx.as_ref()
        && let Ok(rx) = rx_mutex.lock()
    {
        match rx.try_recv() {
            Ok(bytes) => {
                new_frame = Some(bytes);
            }
            Err(mpsc::TryRecvError::Disconnected) => disconnected = true,
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }
    if let Some(bytes) = new_frame {
        player.frame_accum = (player.frame_accum - 1.0 / 24.0).clamp(0.0, 2.0 / 24.0);
        player.got_frame = true;
        player.last_frame_at = player.elapsed;
        player.frames_decoded += 1;
        intro_clock.0 = player.frames_decoded as f32 / 24.0;
        if let Some(mut img) = images.get_mut(&assets.intro_tex) {
            img.data = Some(bytes);
        }
    }

    // End cleanly when ffmpeg finishes or stalls >3.5s (matches `main.ts` line 86)
    if disconnected || (player.elapsed - player.last_frame_at) > 3.5 {
        player.stop();
        ui.intro_finished = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn update_racing_hud_clock_system(
    mode: Res<State<GameMode>>,
    car: Res<CarState>,
    stage: Res<StageMetrics>,
    mut rt: ResMut<HudRuntime>,
    ui: Res<UiControlState>,
    mut q_clock: Query<&mut Text, (With<HudClockText>, Without<HudRemainingText>, Without<HudPenaltyText>, Without<HudSplitNoText>, Without<HudSplitValText>)>,
    mut q_rem: Query<&mut Text, (With<HudRemainingText>, Without<HudClockText>, Without<HudPenaltyText>, Without<HudSplitNoText>, Without<HudSplitValText>)>,
    mut q_pen: Query<&mut Text, (With<HudPenaltyText>, Without<HudClockText>, Without<HudRemainingText>, Without<HudSplitNoText>, Without<HudSplitValText>)>,
    mut q_stage_fill: Query<&mut Node, (With<HudStageFill>, Without<HudSplitBanner>)>,
    mut q_split_banner: Query<&mut Node, (With<HudSplitBanner>, Without<HudStageFill>)>,
    mut q_split_no: Query<&mut Text, (With<HudSplitNoText>, Without<HudClockText>, Without<HudRemainingText>, Without<HudPenaltyText>, Without<HudSplitValText>)>,
    mut q_split_val: Query<&mut Text, (With<HudSplitValText>, Without<HudClockText>, Without<HudRemainingText>, Without<HudPenaltyText>, Without<HudSplitNoText>)>,
) {
    if rt.last_epoch != ui.stage_reset_epoch {
        rt.last_epoch = ui.stage_reset_epoch;
        rt.splits_seen = 0;
        rt.split_until = -1.0;
        rt.last_penalty = 0.0;
        rt.hint_until = -1.0;
        rt.lesson = "";
        rt.callout_until = -1.0;
        rt.callout_text.clear();
        rt.last_note.clear();
    }

    let current = *mode.get();
    if current != GameMode::Countdown && current != GameMode::Racing {
        return;
    }

    let disp_time = if car.finish > 0.0 {
        car.finish
    } else {
        car.clock + car.penalty
    };
    let clock_s = format_time(disp_time);
    for mut t in &mut q_clock {
        if t.0 != clock_s {
            t.0 = clock_s.clone();
        }
    }
    let rem_s = if car.finished {
        "FINISH".to_string()
    } else {
        format!("{:.2} KM TO GO", (stage.length - car.s).max(0.0) / 1000.0)
    };
    for mut t in &mut q_rem {
        if t.0 != rem_s {
            t.0 = rem_s.clone();
        }
    }
    let pen_s = if car.penalty > 0.0 {
        format!("+{:.0} S", car.penalty)
    } else {
        String::new()
    };
    for mut t in &mut q_pen {
        if t.0 != pen_s {
            t.0 = pen_s.clone();
        }
    }
    let frac = (car.s / stage.length).clamp(0.0, 1.0) as f32 * 100.0;
    for mut node in &mut q_stage_fill {
        node.width = Val::Percent(frac);
    }

    if car.splits.len() > rt.splits_seen {
        rt.splits_seen = car.splits.len();
        rt.split_until = car.time + 4.0;
        let idx = rt.splits_seen - 1;
        let s_no = format!("SPLIT 0{}", rt.splits_seen);
        let s_val = format_time(car.splits[idx]);
        for mut t in &mut q_split_no {
            t.0 = s_no.clone();
        }
        for mut t in &mut q_split_val {
            t.0 = s_val.clone();
        }
    }
    for mut node in &mut q_split_banner {
        node.display = if car.time <= rt.split_until && rt.splits_seen > 0 {
            Display::Flex
        } else {
            Display::None
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn update_racing_hud_lights_and_callout_system(
    mode: Res<State<GameMode>>,
    car: Res<CarState>,
    session: Res<SessionState>,
    assets: Res<HudAssets>,
    mut images: ResMut<Assets<Image>>,
    mut rt: ResMut<HudRuntime>,
    mut ui: ResMut<UiControlState>,
    mut q_lights: Query<&mut Node, (With<HudStartLights>, Without<HudCalloutBox>)>,
    mut q_count: Query<&mut Text, (With<HudCountText>, Without<HudCalloutText>)>,
    mut q_callout_box: Query<&mut Node, (With<HudCalloutBox>, Without<HudStartLights>)>,
    mut q_callout_text: Query<&mut Text, (With<HudCalloutText>, Without<HudCountText>)>,
) {
    let current = *mode.get();
    if current != GameMode::Countdown && current != GameMode::Racing {
        return;
    }

    if let Some((until, text)) = ui.callout.take() {
        rt.callout_until = until;
        rt.callout_text = text;
    }

    let counting = session.countdown > 0.0;
    // Also derive start lamps from countdown directly when a snapshot carries a stale `lamps: 0`.
    let lights = if session.lights > 0 {
        session.lights
    } else if current == GameMode::Countdown && session.countdown > 0.0 {
        (1.0 + ((LAUNCH_DELAY_SECS - session.countdown) * 5.0 / LAUNCH_DELAY_SECS).floor())
            .clamp(1.0, 5.0) as u8
    } else {
        0
    };
    if lights != rt.last_lights {
        rt.last_lights = lights;
        if let Some(mut img) = images.get_mut(&assets.lamps_tex) {
            paint_start_lamps(&mut img, lights);
        }
    }
    for mut node in &mut q_lights {
        node.display = if lights > 0 { Display::Flex } else { Display::None };
    }
    if lights > 0 {
        let count_s = if counting {
            format!("{}", session.countdown.ceil() as i32)
        } else {
            "GO".to_string()
        };
        for mut t in &mut q_count {
            if t.0 != count_s {
                t.0 = count_s.clone();
            }
        }
    }

    if car.penalty > rt.last_penalty {
        let delta = car.penalty - rt.last_penalty;
        rt.callout_text = format!("{}  +{:.0} S", car.reason.to_uppercase(), delta);
        rt.callout_until = car.time + 2.5;
        rt.last_penalty = car.penalty;
    }
    let show_callout = car.time <= rt.callout_until && !rt.callout_text.is_empty();
    for mut node in &mut q_callout_box {
        node.display = if show_callout { Display::Flex } else { Display::None };
    }
    if show_callout {
        for mut t in &mut q_callout_text {
            if t.0 != rt.callout_text {
                t.0 = rt.callout_text.clone();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_racing_hud_notes_system(
    mode: Res<State<GameMode>>,
    car: Res<CarState>,
    stage: Res<StageMetrics>,
    assets: Res<HudAssets>,
    mut rt: ResMut<HudRuntime>,
    mut q_note_box: Query<&mut Node, (With<HudNoteBox>, Without<HudFollowingNoteBox>)>,
    mut q_note_bg: Query<&mut BackgroundColor, With<HudNoteSymbolBg>>,
    mut q_note_img: Query<&mut ImageNode, With<HudNoteArrowImg>>,
    mut q_note_inst: Query<&mut Text, (With<HudNoteInstructionText>, Without<HudNoteDistanceText>, Without<HudFollowingNoteText>)>,
    mut q_note_dist: Query<(&mut Text, &mut TextColor), (With<HudNoteDistanceText>, Without<HudNoteInstructionText>, Without<HudFollowingNoteText>)>,
    mut q_follow_box: Query<&mut Node, (With<HudFollowingNoteBox>, Without<HudNoteBox>)>,
    mut q_follow_text: Query<&mut Text, (With<HudFollowingNoteText>, Without<HudNoteInstructionText>, Without<HudNoteDistanceText>)>,
) {
    let current = *mode.get();
    if current != GameMode::Countdown && current != GameMode::Racing {
        return;
    }

    let note_idx = stage.notes.iter().position(|n| n.s >= car.s);
    let note = note_idx.map(|i| &stage.notes[i]);
    let distance = if car.finished {
        STAGE_STOP_S - car.s
    } else {
        note.map(|n| n.s - car.s).unwrap_or(999.0)
    };
    let show_note = car.finished || (note.is_some() && distance <= 155.0);
    for mut node in &mut q_note_box {
        node.display = if show_note { Display::Flex } else { Display::None };
    }
    if show_note {
        let text = if car.finished {
            "STOP CONTROL"
        } else {
            note.unwrap().text.as_str()
        };
        let hairpin = text.contains("HAIRPIN");
        let slow = text.starts_with('3') || text.starts_with('4');
        let is_stop = text.contains("STOP");
        let danger = hairpin || is_stop || text.contains("DON'T");
        let note_col = if danger {
            COL_DANGER
        } else if slow {
            COL_SLOW
        } else {
            COL_MINT
        };
        if rt.last_note != text {
            rt.last_note = text.to_string();
            let img_handle = if is_stop {
                assets.stop_icon.clone()
            } else if text.contains("FINISH") {
                assets.note_finish.clone()
            } else if text.contains("CREST") {
                assets.note_crest.clone()
            } else if text.contains("WATER") {
                assets.note_water.clone()
            } else if hairpin {
                assets.note_hairpin.clone()
            } else if slow {
                assets.note_turn.clone()
            } else {
                assets.note_gentle.clone()
            };
            for mut bg in &mut q_note_bg {
                bg.0 = note_col;
            }
            for mut img in &mut q_note_img {
                img.image = img_handle.clone();
                img.flip_x = text.contains("LEFT");
            }
            let up = text.to_uppercase();
            for mut t in &mut q_note_inst {
                t.0 = up.clone();
            }
        }
        let dist_s = if car.finished && distance <= 10.0 {
            "BRAKE NOW".to_string()
        } else {
            format!("{} M", distance.max(0.0).round() as i32)
        };
        for (mut t, mut col) in &mut q_note_dist {
            if t.0 != dist_s {
                t.0 = dist_s.clone();
            }
            col.0 = note_col;
        }
        let following = if let (Some(i), true) = (note_idx, distance <= 55.0 && !car.finished) {
            stage
                .notes
                .get(i + 1)
                .filter(|f| f.s - stage.notes[i].s <= 120.0)
        } else {
            None
        };
        for mut node in &mut q_follow_box {
            node.display = if following.is_some() {
                Display::Flex
            } else {
                Display::None
            };
        }
        if let Some(f) = following {
            let s = format!("THEN  {}", f.text.to_uppercase());
            for mut t in &mut q_follow_text {
                if t.0 != s {
                    t.0 = s.clone();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_racing_hud_status_and_speed_system(
    mode: Res<State<GameMode>>,
    car: Res<CarState>,
    camera: Res<CameraView>,
    input: Res<InputState>,
    settings: Res<Settings>,
    mut q_wiper: Query<&mut Text, (With<HudWiperText>, Without<HudCameraText>, Without<HudPauseHintText>, Without<HudGearText>, Without<HudSpeedText>, Without<HudRpmValueText>)>,
    mut q_cam: Query<&mut Text, (With<HudCameraText>, Without<HudWiperText>, Without<HudPauseHintText>, Without<HudGearText>, Without<HudSpeedText>, Without<HudRpmValueText>)>,
    mut q_pause_hint: Query<&mut Text, (With<HudPauseHintText>, Without<HudWiperText>, Without<HudCameraText>, Without<HudGearText>, Without<HudSpeedText>, Without<HudRpmValueText>)>,
    mut q_gear: Query<(&mut Text, &mut TextColor), (With<HudGearText>, Without<HudWiperText>, Without<HudCameraText>, Without<HudPauseHintText>, Without<HudSpeedText>, Without<HudRpmValueText>)>,
    mut q_speed: Query<&mut Text, (With<HudSpeedText>, Without<HudWiperText>, Without<HudCameraText>, Without<HudPauseHintText>, Without<HudGearText>, Without<HudRpmValueText>)>,
    mut q_rpm_fill: Query<(&mut Node, &mut BackgroundColor), (With<HudRpmFill>, Without<HudRpmValueText>)>,
    mut q_rpm_val: Query<(&mut Node, &mut Text), (With<HudRpmValueText>, Without<HudRpmFill>, Without<HudWiperText>, Without<HudCameraText>, Without<HudPauseHintText>, Without<HudGearText>, Without<HudSpeedText>)>,
) {
    let current = *mode.get();
    if current != GameMode::Countdown && current != GameMode::Racing {
        return;
    }

    let wiper_s = WIPE_MODES[car.wiper.min(2) as usize];
    for mut t in &mut q_wiper {
        if t.0 != wiper_s {
            t.0 = wiper_s.to_string();
        }
    }
    let cam_s = camera.as_str().to_uppercase();
    for mut t in &mut q_cam {
        if t.0 != cam_s {
            t.0 = cam_s.clone();
        }
    }
    let ph_s = if input.uses_pad {
        "START · PAUSE"
    } else {
        "ESC · PAUSE"
    };
    for mut t in &mut q_pause_hint {
        if t.0 != ph_s {
            t.0 = ph_s.to_string();
        }
    }

    let shift_light = car.rpm >= 7100.0 && car.gear > 0 && car.gear < 5;
    let accent = if shift_light { COL_DANGER } else { COL_AMBER };
    let gear_label = format!(
        "{} {}",
        if settings.auto { "A" } else { "M" },
        if car.gear < 0 {
            "R".to_string()
        } else if car.gear == 0 {
            "N".to_string()
        } else {
            car.gear.to_string()
        }
    );
    for (mut t, mut col) in &mut q_gear {
        if t.0 != gear_label {
            t.0 = gear_label.clone();
        }
        col.0 = accent;
    }
    let speed_s = format!("{}", (car.speed.abs() * 3.6).round() as i32);
    for mut t in &mut q_speed {
        if t.0 != speed_s {
            t.0 = speed_s.clone();
        }
    }
    let rpm_pct = (car.rpm / 7900.0).clamp(0.0, 1.0) as f32 * 100.0;
    for (mut node, mut bg) in &mut q_rpm_fill {
        node.width = Val::Percent(rpm_pct);
        bg.0 = accent;
    }
    for (mut node, mut t) in &mut q_rpm_val {
        node.display = if settings.auto {
            Display::None
        } else {
            Display::Flex
        };
        if !settings.auto {
            let s = format!("{} RPM", car.rpm.round() as i32);
            if t.0 != s {
                t.0 = s;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_racing_hud_hints_system(
    mode: Res<State<GameMode>>,
    car: Res<CarState>,
    input: Res<InputState>,
    settings: Res<Settings>,
    session: Res<SessionState>,
    stage: Res<StageMetrics>,
    mut rt: ResMut<HudRuntime>,
    mut q_hint_box: Query<&mut Node, With<HudHintBox>>,
    mut q_hint_key: Query<&mut Text, (With<HudHintKeyText>, Without<HudHintCopyText>)>,
    mut q_hint_copy: Query<&mut Text, (With<HudHintCopyText>, Without<HudHintKeyText>)>,
) {
    let current = *mode.get();
    if current != GameMode::Countdown && current != GameMode::Racing {
        return;
    }

    let counting = session.countdown > 0.0;

    let pad = input.uses_pad;
    let pick = |id: &'static str, kb: &'static str, gp: &'static str, copy: &'static str| {
        (id, if pad { gp } else { kb }, copy)
    };
    let cue: Option<(&'static str, &'static str, &'static str)> = if car.finished {
        if STAGE_STOP_S - car.s <= 10.0 {
            Some(pick("stop", "S / ↓", "LT", "Hold the brake to finish"))
        } else if car.speed < 3.0 {
            Some(pick("approach", "W / ↑", "RT", "Roll forward to the stop board"))
        } else {
            Some(pick("slow", "S / ↓", "LT", "Slow down and stop at the board"))
        }
    } else if counting || (car.s < 2.0 && car.speed < 1.0 && car.gear > 0) {
        Some(pick(
            "launch",
            "W / ↑",
            "RT",
            if counting {
                "Hold to launch on green"
            } else {
                "Accelerate"
            },
        ))
    } else if car.d.abs() > STAGE_HALF_WIDTH + 0.35 || car.hit > 0.5 {
        Some(pick("reset", "R", "B", "Return to the road  +5 s"))
    } else if car.gear < 0 && !rt.taught.contains("reverse") {
        Some(pick("reverse", "W / ↑", "RT", "Brake, then drive forward"))
    } else if !settings.auto && !rt.taught.contains("shift") && car.s > 6.0 && car.rpm > 4900.0 {
        Some(pick("shift", "E / Q", "RB / LB", "Shift up or down"))
    } else if !rt.taught.contains("handbrake") && stage.left_hairpin - car.s < 100.0 && car.s < stage.left_hairpin {
        Some(pick("handbrake", "Space", "A", "Tap the handbrake to rotate"))
    } else if car.time < rt.hint_until && rt.lesson != "launch" && rt.lesson != "reset" {
        return;
    } else if !rt.taught.contains("steer") && car.s >= 2.0 {
        Some(pick("steer", "A D / ← →", "Left stick", "Steer with small inputs"))
    } else if !rt.taught.contains("brake") && car.s > 48.0 {
        Some(pick("brake", "S / ↓", "LT", "Brake before turning"))
    } else if !rt.taught.contains("wiper") && car.clock > 7.0 {
        Some(pick("wiper", "F", "X", "Change wiper speed"))
    } else if !rt.taught.contains("camera") && car.clock > 14.0 {
        Some(pick("camera", "C", "Y", "Switch camera"))
    } else if !pad && !rt.taught.contains("transmission") && car.clock > 22.0 {
        Some(pick("transmission", "M", "", "Switch manual / automatic"))
    } else {
        None
    };

    if let Some((id, keycap, copy)) = cue {
        if rt.lesson != id {
            rt.taught.insert(id);
            rt.hint_until = car.time + 3.35;
            rt.lesson = id;
        }
        for mut node in &mut q_hint_box {
            node.display = Display::Flex;
        }
        for mut t in &mut q_hint_key {
            if t.0 != keycap {
                t.0 = keycap.to_string();
            }
        }
        for mut t in &mut q_hint_copy {
            if t.0 != copy {
                t.0 = copy.to_string();
            }
        }
    } else {
        rt.lesson = "";
        for mut node in &mut q_hint_box {
            node.display = Display::None;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_settings_controls_system(
    mode: Res<State<GameMode>>,
    settings: Res<Settings>,
    ui: Res<UiControlState>,
    mut q_quality: Query<(&QualityBtn, &mut HudButton, &mut BackgroundColor, &Children)>,
    mut q_auto: Query<(&AutoBtn, &mut HudButton, &mut BackgroundColor, &Children), Without<QualityBtn>>,
    mut q_text_col: Query<&mut TextColor>,
    mut q_sfill: Query<(&SliderFill, &mut Node)>,
    mut q_sthumb: Query<(&SliderThumb, &mut Node), Without<SliderFill>>,
    mut q_sval: Query<(&SliderValueText, &mut Text)>,
    mut q_focus: Query<(&SettingsFocusRow, &mut Outline)>,
) {
    if *mode.get() == GameMode::Settings {
        for (row, mut outline) in &mut q_focus {
            outline.color = if ui.focus_index == Some(row.0) {
                COL_AMBER
            } else {
                Color::NONE
            };
        }
        for (qb, mut btn, mut bg, children) in &mut q_quality {
            let active = qb.0 == settings.quality;
            btn.group_active = active;
            bg.0 = if active { COL_AMBER } else { COL_BTN_BG };
            for c in children.iter() {
                if let Ok(mut tc) = q_text_col.get_mut(c) {
                    tc.0 = if active { COL_INK } else { COL_PAPER };
                }
            }
        }
        for (ab, mut btn, mut bg, children) in &mut q_auto {
            let active = ab.0 == settings.auto;
            btn.group_active = active;
            bg.0 = if active { COL_AMBER } else { COL_BTN_BG };
            for c in children.iter() {
                if let Ok(mut tc) = q_text_col.get_mut(c) {
                    tc.0 = if active { COL_INK } else { COL_PAPER };
                }
            }
        }
        for (sf, mut node) in &mut q_sfill {
            let pct = match sf.0 {
                SliderKind::Volume => settings.volume.clamp(0.0, 1.0) * 100.0,
                SliderKind::Sensitivity => ((settings.sensitivity - 0.4) / 1.2).clamp(0.0, 1.0) * 100.0,
                SliderKind::Fov => ((settings.fov - 64.0) / 28.0).clamp(0.0, 1.0) * 100.0,
                _ => continue,
            };
            node.width = Val::Percent(pct);
        }
        for (st, mut node) in &mut q_sthumb {
            let pct = match st.0 {
                SliderKind::Volume => settings.volume.clamp(0.0, 1.0) * 100.0,
                SliderKind::Sensitivity => ((settings.sensitivity - 0.4) / 1.2).clamp(0.0, 1.0) * 100.0,
                SliderKind::Fov => ((settings.fov - 64.0) / 28.0).clamp(0.0, 1.0) * 100.0,
                _ => continue,
            };
            node.left = Val::Percent(pct);
        }
        for (sv, mut t) in &mut q_sval {
            let s = match sv.0 {
                SliderKind::Volume => format!("{}%", (settings.volume * 100.0).round() as i32),
                SliderKind::Sensitivity => format!("{}%", (settings.sensitivity * 100.0).round() as i32),
                SliderKind::Fov => format!("{}°", settings.fov.round() as i32),
                _ => continue,
            };
            if t.0 != s {
                t.0 = s;
            }
        }
    }
}

fn update_time_card_system(
    mode: Res<State<GameMode>>,
    car: Res<CarState>,
    stage: Res<StageMetrics>,
    mut q_card_prog: Query<&mut Node, With<TimeCardProgress>>,
    mut q_card_split: Query<(&TimeCardSplitText, &mut Text)>,
    mut q_card_plabel: Query<&mut Text, (With<TimeCardPosLabel>, Without<TimeCardSplitText>, Without<TimeCardPosTime>)>,
    mut q_card_ptime: Query<&mut Text, (With<TimeCardPosTime>, Without<TimeCardSplitText>, Without<TimeCardPosLabel>)>,
) {
    let current = *mode.get();
    if current == GameMode::Pause || current == GameMode::Results {
        let frac = (car.s / stage.length).clamp(0.0, 1.0) as f32 * 100.0;
        for mut node in &mut q_card_prog {
            node.width = Val::Percent(frac);
        }
        for (st, mut t) in &mut q_card_split {
            let s = car
                .splits
                .get(st.0)
                .map(|&v| format_time(v))
                .unwrap_or_else(|| "—".to_string());
            if t.0 != s {
                t.0 = s;
            }
        }
        let pl = if car.finished {
            "Flying finish".to_string()
        } else {
            format!("{:.2} km covered", car.s.max(0.0) / 1000.0)
        };
        for mut t in &mut q_card_plabel {
            if t.0 != pl {
                t.0 = pl.clone();
            }
        }
        let pt = format_time(if car.finish > 0.0 {
            car.finish
        } else {
            car.clock + car.penalty
        });
        for mut t in &mut q_card_ptime {
            if t.0 != pt {
                t.0 = pt.clone();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_results_system(
    mode: Res<State<GameMode>>,
    car: Res<CarState>,
    best: Res<BestTime>,
    store: Res<SettingsStore>,
    capture_cfg: Res<CaptureConfig>,
    stage: Res<StageMetrics>,
    mut q_res_fin: Query<&mut Text, (With<ResultsFinishTime>, Without<ResultsAvgSpeed>, Without<ResultsRawTime>, Without<ResultsPenalty>, Without<ResultsBest>)>,
    mut q_res_badge: Query<&mut Node, (With<ResultsRecordBadge>, Without<ResultsRawRow>)>,
    mut q_res_avg: Query<&mut Text, (With<ResultsAvgSpeed>, Without<ResultsFinishTime>, Without<ResultsRawTime>, Without<ResultsPenalty>, Without<ResultsBest>)>,
    mut q_res_raw_row: Query<&mut Node, (With<ResultsRawRow>, Without<ResultsRecordBadge>)>,
    mut q_res_raw: Query<&mut Text, (With<ResultsRawTime>, Without<ResultsFinishTime>, Without<ResultsAvgSpeed>, Without<ResultsPenalty>, Without<ResultsBest>)>,
    mut q_res_pen: Query<&mut Text, (With<ResultsPenalty>, Without<ResultsFinishTime>, Without<ResultsAvgSpeed>, Without<ResultsRawTime>, Without<ResultsBest>)>,
    mut q_res_best: Query<&mut Text, (With<ResultsBest>, Without<ResultsFinishTime>, Without<ResultsAvgSpeed>, Without<ResultsRawTime>, Without<ResultsPenalty>)>,
) {
    if *mode.get() == GameMode::Results {
        let fin_s = format_time(if car.finish > 0.0 {
            car.finish
        } else {
            car.clock + car.penalty
        });
        for mut t in &mut q_res_fin {
            if t.0 != fin_s {
                t.0 = fin_s.clone();
            }
        }
        let show_best = store.last_run_is_best
            || (capture_cfg.load_snapshot.is_some()
                && best
                    .seconds
                    .is_some_and(|b| car.finish > 0.0 && (car.finish - b).abs() < 0.002));
        for mut node in &mut q_res_badge {
            node.display = if show_best {
                Display::Flex
            } else {
                Display::None
            };
        }
        let avg = if car.clock > 0.01 {
            format!("{:.1} km/h", stage.length * 3.6 / car.clock)
        } else {
            "0.0 km/h".to_string()
        };
        for mut t in &mut q_res_avg {
            if t.0 != avg {
                t.0 = avg.clone();
            }
        }
        for mut node in &mut q_res_raw_row {
            node.display = if car.penalty > 0.0 {
                Display::Flex
            } else {
                Display::None
            };
        }
        let raw_s = format_time(car.clock);
        for mut t in &mut q_res_raw {
            if t.0 != raw_s {
                t.0 = raw_s.clone();
            }
        }
        let pen_s = format!("+{:.0} s", car.penalty);
        for mut t in &mut q_res_pen {
            if t.0 != pen_s {
                t.0 = pen_s.clone();
            }
        }
        let best_s = best
            .seconds
            .map(format_time)
            .unwrap_or_else(|| "—".to_string());
        for mut t in &mut q_res_best {
            if t.0 != best_s {
                t.0 = best_s.clone();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_replay_hud_system(
    mode: Res<State<GameMode>>,
    session: Res<SessionState>,
    camera: Res<CameraView>,
    pass: Res<ReplayPass>,
    input: Res<InputState>,
    mut q_pass: Query<(&PassBtn, &mut HudButton, &mut BackgroundColor, &Children)>,
    mut q_text_col: Query<&mut TextColor>,
    mut q_sfill: Query<(&SliderFill, &mut Node)>,
    mut q_sthumb: Query<(&SliderThumb, &mut Node), Without<SliderFill>>,
    mut q_rcam: Query<&mut Text, (With<ReplayCamText>, Without<ReplayKeysText>, Without<ReplayToggleText>, Without<ReplayElapsedText>, Without<ReplayDurationText>)>,
    mut q_rkeys: Query<&mut Text, (With<ReplayKeysText>, Without<ReplayCamText>, Without<ReplayToggleText>, Without<ReplayElapsedText>, Without<ReplayDurationText>)>,
    mut q_rtog: Query<&mut Text, (With<ReplayToggleText>, Without<ReplayCamText>, Without<ReplayKeysText>, Without<ReplayElapsedText>, Without<ReplayDurationText>)>,
    mut q_rel: Query<&mut Text, (With<ReplayElapsedText>, Without<ReplayCamText>, Without<ReplayKeysText>, Without<ReplayToggleText>, Without<ReplayDurationText>)>,
    mut q_rdur: Query<&mut Text, (With<ReplayDurationText>, Without<ReplayCamText>, Without<ReplayKeysText>, Without<ReplayToggleText>, Without<ReplayElapsedText>)>,
) {
    if *mode.get() == GameMode::Replay {
        let cam_label = if *pass == ReplayPass::Orbit {
            "STUDIO"
        } else {
            match *camera {
                CameraView::Onboard => "ONBOARD",
                CameraView::Bonnet => "BONNET",
                CameraView::Chase => "CHASE",
            }
        };
        let hdr = format!("BREAKDOWN  /  {cam_label}");
        for mut t in &mut q_rcam {
            if t.0 != hdr {
                t.0 = hdr.clone();
            }
        }
        let fixed = *pass == ReplayPass::Orbit || *pass == ReplayPass::Droplets;
        let keys_s = format!(
            "{}     ← / →  5 S{}",
            if input.uses_pad {
                "LB / RB  PASS"
            } else {
                "Q / E  PASS"
            },
            if fixed {
                ""
            } else if input.uses_pad {
                "     Y  CAMERA"
            } else {
                "     C  CAMERA"
            }
        );
        for mut t in &mut q_rkeys {
            if t.0 != keys_s {
                t.0 = keys_s.clone();
            }
        }
        let tog = if session.replay_playing {
            "Pause"
        } else if session.replay_duration > 0.0 && session.replay_cursor >= session.replay_duration
        {
            "Restart"
        } else {
            "Play"
        };
        for mut t in &mut q_rtog {
            if t.0 != tog {
                t.0 = tog.to_string();
            }
        }
        let el = format_time_short(session.replay_cursor);
        for mut t in &mut q_rel {
            if t.0 != el {
                t.0 = el.clone();
            }
        }
        let dur = format_time_short(session.replay_duration);
        for mut t in &mut q_rdur {
            if t.0 != dur {
                t.0 = dur.clone();
            }
        }
        let pct = if session.replay_duration > 0.0 {
            (session.replay_cursor / session.replay_duration).clamp(0.0, 1.0) as f32 * 100.0
        } else {
            0.0
        };
        for (sf, mut node) in &mut q_sfill {
            if matches!(sf.0, SliderKind::ReplayTimeline) {
                node.width = Val::Percent(pct);
            }
        }
        for (st, mut node) in &mut q_sthumb {
            if matches!(st.0, SliderKind::ReplayTimeline) {
                node.left = Val::Percent(pct);
            }
        }
        for (pb, mut btn, mut bg, children) in &mut q_pass {
            let active = pb.0 == *pass;
            btn.group_active = active;
            bg.0 = if active { COL_AMBER } else { COL_BTN_BG };
            for (idx, c) in children.iter().enumerate() {
                if let Ok(mut tc) = q_text_col.get_mut(c) {
                    tc.0 = if active {
                        COL_INK
                    } else if idx == 0 {
                        COL_QUIET
                    } else {
                        COL_PAPER
                    };
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_film_hud_system(
    mode: Res<State<GameMode>>,
    film_cfg: Res<FilmConfig>,
    ui: Res<UiControlState>,
    mut q_beat: Query<(&FilmBeatBtn, &mut HudButton, &mut BackgroundColor, &Children)>,
    mut q_text_col: Query<&mut TextColor>,
    mut q_sfill: Query<(&SliderFill, &mut Node)>,
    mut q_sthumb: Query<(&SliderThumb, &mut Node), Without<SliderFill>>,
    mut q_fhdr: Query<&mut Text, (With<FilmBeatHeaderText>, Without<FilmFrameCounterText>, Without<FilmToggleText>, Without<FilmElapsedText>)>,
    mut q_fframe: Query<&mut Text, (With<FilmFrameCounterText>, Without<FilmBeatHeaderText>, Without<FilmToggleText>, Without<FilmElapsedText>)>,
    mut q_ftog: Query<&mut Text, (With<FilmToggleText>, Without<FilmBeatHeaderText>, Without<FilmFrameCounterText>, Without<FilmElapsedText>)>,
    mut q_fel: Query<&mut Text, (With<FilmElapsedText>, Without<FilmBeatHeaderText>, Without<FilmFrameCounterText>, Without<FilmToggleText>)>,
) {
    if *mode.get() == GameMode::Film {
        let frame = film_cfg.current_frame.clamp(1, FILM_TOTAL_FRAMES);
        let beat_idx = FILM_BEAT_ENDS
            .iter()
            .position(|&end| frame <= end)
            .unwrap_or(6);
        let hdr = format!(
            "FILM  /  BEAT {} — {}",
            beat_idx + 1,
            FILM_BEAT_LABELS[beat_idx].to_uppercase()
        );
        for mut t in &mut q_fhdr {
            if t.0 != hdr {
                t.0 = hdr.clone();
            }
        }
        let fc = format!("{frame:04} / {FILM_TOTAL_FRAMES}");
        for mut t in &mut q_fframe {
            if t.0 != fc {
                t.0 = fc.clone();
            }
        }
        let tog = if film_cfg.playing { "Pause" } else { "Play" };
        for mut t in &mut q_ftog {
            if t.0 != tog {
                t.0 = tog.to_string();
            }
        }
        let el = format_time_tenths(ui.film_clock);
        for mut t in &mut q_fel {
            if t.0 != el {
                t.0 = el.clone();
            }
        }
        let pct = (ui.film_clock / FILM_DURATION_SECS).clamp(0.0, 1.0) as f32 * 100.0;
        for (sf, mut node) in &mut q_sfill {
            if matches!(sf.0, SliderKind::FilmTimeline) {
                node.width = Val::Percent(pct);
            }
        }
        for (st, mut node) in &mut q_sthumb {
            if matches!(st.0, SliderKind::FilmTimeline) {
                node.left = Val::Percent(pct);
            }
        }
        for (bb, mut btn, mut bg, children) in &mut q_beat {
            let active = bb.0 == beat_idx;
            btn.group_active = active;
            bg.0 = if active { COL_AMBER } else { COL_BTN_BG };
            for (idx, c) in children.iter().enumerate() {
                if let Ok(mut tc) = q_text_col.get_mut(c) {
                    tc.0 = if active {
                        COL_INK
                    } else if idx == 0 {
                        COL_QUIET
                    } else {
                        COL_PAPER
                    };
                }
            }
        }
    }
}
