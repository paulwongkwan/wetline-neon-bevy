//! Keyboard and gamepad input handling, menu navigation, and action dispatch.
//! Reference: `reference/game/src/input.ts` and `reference/game/src/main.ts`

use crate::post_and_passes::RenderReadiness;
use crate::settings::{record_best, toggle_transmission, SettingsStore};
use crate::types::{
    BestTime, CameraView, CaptureConfig, CarState, FILM_BEAT_ENDS, FILM_DURATION_SECS, FILM_FPS,
    FILM_TOTAL_FRAMES, FilmConfig, GameMode, InputState, LAUNCH_DELAY_SECS, ParentMenu, Quality,
    ReplayPass, SessionState, Settings, SuspendedMode,
};
use bevy::input::gamepad::{GamepadAxis, GamepadButton};
use bevy::input::keyboard::KeyCode;
use bevy::input::mouse::MouseButton;
use bevy::prelude::*;
use bevy::window::WindowFocused;

/// Tracks whether the primary game window currently has OS focus.
/// Read by `audio.rs` to mute on blur and written by `handle_window_focus_system`.
#[derive(Resource, Debug, Clone, Copy)]
pub struct WindowFocusState(pub bool);

impl Default for WindowFocusState {
    fn default() -> Self {
        Self(true)
    }
}

/// Discrete UI / menu actions shared between keyboard, gamepad, and HUD buttons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UiAction {
    Start,
    SkipIntro,
    BeginCountdown,
    WatchFilm,
    OpenSettings(ParentMenu),
    OpenControls(ParentMenu),
    BackFromSubmenu,
    Pause,
    Resume,
    Restart,
    MainMenu,
    OpenReplay,
    ReturnResults,
    ToggleReplayPlay,
    SeekReplayDelta(f64),
    SeekReplayFraction(f64),
    SetPass(ReplayPass),
    SetQuality(Quality),
    SetAuto(bool),
    SetVolume(f32),
    SetSensitivity(f32),
    SetFov(f32),
    CycleCamera,
    CycleWiper,
    ToggleTransmission,
    ToggleFilmPlay,
    SeekFilmFraction(f64),
    JumpFilmBeat(usize),
    ToggleFilmHud,
}

/// Shared UI navigation, callout, and action-dispatch state owned by `input.rs` / read by `hud.rs`.
#[derive(Resource, Debug, Clone)]
pub struct UiControlState {
    pub pending_actions: Vec<UiAction>,
    /// Currently focused interactive element index inside the active menu (for gamepad/keyboard nav).
    pub focus_index: Option<usize>,
    /// Whether the minimal transport overlay is shown in `GameMode::Film`.
    pub film_hud_visible: bool,
    /// Temporary HUD callout message (`(expires_at_car_time, text)`).
    pub callout: Option<(f64, String)>,
    /// Incremented whenever the stage is restarted so physics/HUD reset cleanly.
    pub stage_reset_epoch: u64,
    /// Set by `hud.rs` when intro playback completes, skips, or fails.
    pub intro_finished: bool,
    /// Accumulated fractional time for film playback frame stepping (seconds, `0..=45`).
    pub film_clock: f64,
    /// Tracks whether `results` screen has already recorded personal best for the current run.
    pub results_recorded: bool,
    pub last_shift: i8,
    pub last_reset: bool,
    pub last_wiper: u8,
    /// Internal key/pad guard so exiting Settings/Controls returns cleanly.
    last_mode: Option<GameMode>,
    /// Whether the window lost focus while intro was playing.
    pub intro_blurred: bool,
}

impl Default for UiControlState {
    fn default() -> Self {
        Self {
            pending_actions: Vec::new(),
            focus_index: None,
            film_hud_visible: true,
            callout: None,
            stage_reset_epoch: 0,
            intro_finished: false,
            film_clock: 0.0,
            results_recorded: false,
            last_shift: 0,
            last_reset: false,
            last_wiper: 1,
            last_mode: None,
            intro_blurred: false,
        }
    }
}

impl UiControlState {
    pub fn push(&mut self, action: UiAction) {
        self.pending_actions.push(action);
    }

    pub fn callout(&mut self, car_time: f64, msg: impl Into<String>) {
        self.callout = Some((car_time + 2.5, msg.into()));
    }
}

pub struct InputPlugin;

impl Plugin for InputPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiControlState>()
            .init_resource::<WindowFocusState>()
            .add_systems(
                Update,
                (
                    handle_window_focus_system,
                    update_startup_mode_system,
                    poll_input_and_actions_system,
                    apply_ui_actions_system,
                    advance_mode_timers_system,
                )
                    .chain(),
            );
    }
}

fn handle_window_focus_system(
    mut events: MessageReader<WindowFocused>,
    mut focus: ResMut<WindowFocusState>,
    mode: Res<State<GameMode>>,
    mut next_mode: ResMut<NextState<GameMode>>,
    mut suspended: ResMut<SuspendedMode>,
    mut input: ResMut<InputState>,
    mut ui: ResMut<UiControlState>,
) {
    for ev in events.read() {
        focus.0 = ev.focused;
        if !ev.focused {
            flush_input(&mut input, &mut ui);
            match *mode.get() {
                GameMode::Racing => {
                    *suspended = SuspendedMode::Racing;
                    next_mode.set(GameMode::Pause);
                }
                GameMode::Countdown => {
                    *suspended = SuspendedMode::Countdown;
                    next_mode.set(GameMode::Pause);
                }
                GameMode::Intro => {
                    ui.intro_blurred = true;
                }
                _ => {}
            }
        }
    }
}

/// Exact analog steering deadzone + curve from `reference/game/src/input.ts`.
pub fn shape_stick_axis(axis: f32) -> f64 {
    let abs = axis.abs();
    let amount = ((abs - 0.09) / 0.91).clamp(0.0, 1.0) as f64;
    let sign = if axis >= 0.0 { 1.0 } else { -1.0 };
    sign * (0.55 * amount + 0.45 * amount * amount)
}

/// Returns the 1-indexed start frame for film beat `beat_idx` (0..7).
pub fn film_beat_start_frame(beat_idx: usize) -> u32 {
    if beat_idx == 0 {
        1
    } else {
        FILM_BEAT_ENDS[(beat_idx - 1).min(FILM_BEAT_ENDS.len() - 1)] + 1
    }
}

fn modifier_held(keys: &ButtonInput<KeyCode>) -> bool {
    keys.pressed(KeyCode::ControlLeft)
        || keys.pressed(KeyCode::ControlRight)
        || keys.pressed(KeyCode::AltLeft)
        || keys.pressed(KeyCode::AltRight)
        || keys.pressed(KeyCode::SuperLeft)
        || keys.pressed(KeyCode::SuperRight)
}

fn update_startup_mode_system(
    time: Res<Time>,
    mode: Res<State<GameMode>>,
    mut next_mode: ResMut<NextState<GameMode>>,
    film_cfg: Res<FilmConfig>,
    capture_cfg: Res<CaptureConfig>,
    readiness: Option<Res<RenderReadiness>>,
    mut session: ResMut<SessionState>,
    mut ui: ResMut<UiControlState>,
    mut elapsed: Local<f32>,
) {
    if *mode.get() != GameMode::Loading {
        return;
    }
    if film_cfg.enabled {
        ui.film_clock = (film_cfg.current_frame.saturating_sub(1)) as f64 / FILM_FPS as f64;
        next_mode.set(GameMode::Film);
        return;
    }
    if let Some(target) = capture_cfg.target_mode {
        if target == GameMode::Countdown && capture_cfg.load_snapshot.is_none() {
            session.countdown = LAUNCH_DELAY_SECS;
            session.lights = 1;
        }
        next_mode.set(target);
        return;
    }

    *elapsed += time.delta_secs().clamp(0.0, 0.1);
    let ready_to_enter = if let Some(r) = readiness.as_deref() {
        let pending = r.pending_pipelines();
        let ready = r.ready_pipelines();
        let wet = r.wet_optics_ready();
        if r.is_ready() || *elapsed >= 15.0 {
            true
        } else if pending > 0 || !wet {
            let total = (ready + pending).max(1) as f32;
            let frac = (ready as f32 / total).clamp(0.0, 1.0);
            session.load_progress = session.load_progress.max((0.12 + 0.78 * frac).min(0.90));
            session.load_label = if ready == 0 {
                "Compiling shaders".to_string()
            } else {
                format!("Compiling pipelines ({ready}/{})", ready + pending)
            };
            false
        } else {
            session.load_progress = session.load_progress.max(0.95);
            session.load_label = "Warming up stage".to_string();
            false
        }
    } else {
        session.load_progress = (*elapsed / 0.5).clamp(0.1, 1.0);
        *elapsed >= 0.5
    };

    if ready_to_enter {
        session.load_progress = 1.0;
        session.load_label = "Ready".to_string();
        next_mode.set(GameMode::Title);
    }
}

#[allow(clippy::too_many_arguments)]
fn poll_input_and_actions_system(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    gamepads: Query<&Gamepad>,
    mode: Res<State<GameMode>>,
    mut input: ResMut<InputState>,
    settings: Res<Settings>,
    session: Res<SessionState>,
    mut film_cfg: ResMut<FilmConfig>,
    pass: Res<ReplayPass>,
    mut ui: ResMut<UiControlState>,
    mut next_mode: ResMut<NextState<GameMode>>,
) {
    let current = *mode.get();
    if ui.last_mode != Some(current) {
        ui.last_mode = Some(current);
        ui.focus_index = None;
    }

    let pad = gamepads.iter().next();
    input.gamepad_connected = pad.is_some();

    let ctrl = modifier_held(&keys);
    if !ctrl && keys.get_just_pressed().next().is_some() {
        input.uses_pad = false;
    }
    if mouse.get_just_pressed().next().is_some() {
        input.uses_pad = false;
    }

    let mut pad_axis = 0.0_f32;
    let mut pad_rt = 0.0_f32;
    let mut pad_lt = 0.0_f32;
    let mut pad_hb = false;
    let mut pad_accept = false;
    let mut pad_back = false;
    let mut pad_wiper = false;
    let mut pad_camera = false;
    let mut pad_lb = false;
    let mut pad_rb = false;
    let mut pad_start = false;
    let mut pad_up = false;
    let mut pad_down = false;
    let mut pad_left = false;
    let mut pad_right = false;

    if let Some(gp) = pad {
        pad_axis = gp.get(GamepadAxis::LeftStickX).unwrap_or(0.0);
        pad_lt = gp.get(GamepadButton::LeftTrigger2).unwrap_or(0.0);
        pad_rt = gp.get(GamepadButton::RightTrigger2).unwrap_or(0.0);
        pad_hb = gp.pressed(GamepadButton::South);
        if pad_axis.abs() > 0.14 || pad_lt > 0.05 || pad_rt > 0.05 {
            input.uses_pad = true;
        }
        pad_accept = gp.just_pressed(GamepadButton::South);
        pad_back = gp.just_pressed(GamepadButton::East);
        pad_wiper = gp.just_pressed(GamepadButton::West);
        pad_camera = gp.just_pressed(GamepadButton::North);
        pad_lb = gp.just_pressed(GamepadButton::LeftTrigger);
        pad_rb = gp.just_pressed(GamepadButton::RightTrigger);
        pad_start = gp.just_pressed(GamepadButton::Start);
        pad_up = gp.just_pressed(GamepadButton::DPadUp);
        pad_down = gp.just_pressed(GamepadButton::DPadDown);
        pad_left = gp.just_pressed(GamepadButton::DPadLeft);
        pad_right = gp.just_pressed(GamepadButton::DPadRight);
        if pad_accept
            || pad_back
            || pad_wiper
            || pad_camera
            || pad_lb
            || pad_rb
            || pad_start
            || pad_up
            || pad_down
            || pad_left
            || pad_right
        {
            input.uses_pad = true;
        }
    } else {
        input.uses_pad = false;
    }

    let j = |code: KeyCode| !ctrl && keys.just_pressed(code);
    let p = |code: KeyCode| !ctrl && keys.pressed(code);

    let act_accept = j(KeyCode::Enter) || j(KeyCode::NumpadEnter) || pad_accept;
    let act_back = j(KeyCode::Escape) || pad_back;
    let act_back_kb = j(KeyCode::Escape);
    let act_pause = j(KeyCode::KeyP) || pad_start;
    let act_handbrake = j(KeyCode::Space);
    let act_camera = j(KeyCode::KeyC) || pad_camera;
    let act_wiper = j(KeyCode::KeyF) || pad_wiper;
    let act_reset = j(KeyCode::KeyR);
    let act_shift_up = j(KeyCode::KeyE) || pad_rb;
    let act_shift_down = j(KeyCode::KeyQ) || pad_lb;
    let act_trans = j(KeyCode::KeyM);
    let act_left = j(KeyCode::ArrowLeft) || j(KeyCode::KeyA) || pad_left;
    let act_right = j(KeyCode::ArrowRight) || j(KeyCode::KeyD) || pad_right;
    let act_up = j(KeyCode::ArrowUp) || j(KeyCode::KeyW) || pad_up;
    let act_down = j(KeyCode::ArrowDown) || j(KeyCode::KeyS) || pad_down;

    let digit_keys = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
    ];

    match current {
        GameMode::Loading => {}
        GameMode::Intro => {
            if act_accept || act_back || act_handbrake || ui.intro_finished {
                ui.intro_finished = false;
                ui.push(UiAction::SkipIntro);
            }
        }
        GameMode::Countdown | GameMode::Racing => {
            if act_pause || act_back_kb {
                ui.push(UiAction::Pause);
            }
            if act_camera {
                ui.push(UiAction::CycleCamera);
            }
            if act_wiper {
                ui.push(UiAction::CycleWiper);
            }
            if (act_reset || pad_back) && current == GameMode::Racing {
                ui.last_reset = true;
            }
            if act_shift_up {
                ui.last_shift = 1;
            }
            if act_shift_down {
                ui.last_shift = -1;
            }
            if act_trans {
                ui.push(UiAction::ToggleTransmission);
            }
        }
        GameMode::Replay => {
            if act_back {
                ui.push(UiAction::ReturnResults);
            } else if act_handbrake || act_pause || (pad_accept && input.uses_pad) {
                ui.push(UiAction::ToggleReplayPlay);
            } else if act_camera && *pass != ReplayPass::Orbit && *pass != ReplayPass::Droplets {
                ui.push(UiAction::CycleCamera);
            } else if act_shift_up {
                ui.push(UiAction::SetPass(pass.next()));
            } else if act_shift_down {
                ui.push(UiAction::SetPass(pass.prev()));
            } else if act_left {
                ui.push(UiAction::SeekReplayDelta(-5.0));
            } else if act_right {
                ui.push(UiAction::SeekReplayDelta(5.0));
            } else {
                for (i, code) in digit_keys.iter().enumerate() {
                    if j(*code) {
                        ui.push(UiAction::SetPass(ReplayPass::from_index(i)));
                    }
                }
            }
        }
        GameMode::Film => {
            if act_back_kb || pad_back {
                film_cfg.playing = false;
                film_cfg.enabled = false;
                next_mode.set(GameMode::Title);
            } else if act_handbrake || act_pause {
                ui.push(UiAction::ToggleFilmPlay);
            } else if j(KeyCode::KeyH) {
                ui.push(UiAction::ToggleFilmHud);
            } else if act_left || act_right {
                let shift = p(KeyCode::ShiftLeft) || p(KeyCode::ShiftRight);
                let delta = if shift { 5.0 } else { 1.0 };
                let dir = if act_left { -1.0 } else { 1.0 };
                ui.film_clock = (ui.film_clock + dir * delta).clamp(0.0, FILM_DURATION_SECS);
                let frame = ((ui.film_clock * FILM_FPS as f64).round() as u32 + 1)
                    .clamp(1, FILM_TOTAL_FRAMES);
                film_cfg.current_frame = frame;
            } else {
                for (i, code) in digit_keys.iter().enumerate() {
                    if j(*code) {
                        ui.push(UiAction::JumpFilmBeat(i));
                    }
                }
            }
        }
        GameMode::Pause => {
            if act_back || act_pause {
                ui.push(UiAction::Resume);
            } else if act_accept || act_handbrake {
                match ui.focus_index.unwrap_or(0) {
                    0 => ui.push(UiAction::Resume),
                    1 => ui.push(UiAction::Restart),
                    2 => ui.push(UiAction::OpenSettings(ParentMenu::Pause)),
                    3 => ui.push(UiAction::OpenControls(ParentMenu::Pause)),
                    _ => ui.push(UiAction::MainMenu),
                }
            } else if act_up || act_left {
                let cur = ui.focus_index.unwrap_or(0);
                ui.focus_index = Some((cur + 4) % 5);
            } else if act_down || act_right {
                let cur = ui.focus_index.unwrap_or(0);
                ui.focus_index = Some((cur + 1) % 5);
            }
        }
        GameMode::Settings | GameMode::Controls => {
            if act_back || (act_accept && current == GameMode::Controls) {
                ui.push(UiAction::BackFromSubmenu);
            } else if current == GameMode::Settings && (act_accept || act_handbrake) {
                match ui.focus_index.unwrap_or(0) {
                    0 => {
                        let next_q = match settings.quality {
                            Quality::Low => Quality::Medium,
                            Quality::Medium => Quality::High,
                            Quality::High => Quality::Low,
                        };
                        ui.push(UiAction::SetQuality(next_q));
                    }
                    4 => ui.push(UiAction::SetAuto(!settings.auto)),
                    5 => ui.push(UiAction::BackFromSubmenu),
                    _ => {}
                }
            } else if current == GameMode::Settings && (act_up || act_down) {
                let cur = ui.focus_index.unwrap_or(0);
                ui.focus_index = Some(if act_up {
                    (cur + 5) % 6
                } else {
                    (cur + 1) % 6
                });
            } else if current == GameMode::Settings && (act_left || act_right) {
                let dir = if act_left { -1.0_f32 } else { 1.0_f32 };
                let vol_step = if input.uses_pad { 0.05 } else { 0.01 };
                match ui.focus_index.unwrap_or(0) {
                    0 => {
                        let q = match (settings.quality, dir < 0.0) {
                            (Quality::Low, false) | (Quality::High, true) => Quality::Medium,
                            (Quality::Medium, false) | (Quality::High, false) => Quality::High,
                            (Quality::Medium, true) | (Quality::Low, true) => Quality::Low,
                        };
                        ui.push(UiAction::SetQuality(q));
                    }
                    1 => ui.push(UiAction::SetVolume(
                        (settings.volume + dir * vol_step).clamp(0.0, 1.0),
                    )),
                    2 => ui.push(UiAction::SetSensitivity(
                        (settings.sensitivity + dir * 0.05).clamp(0.4, 1.6),
                    )),
                    3 => ui.push(UiAction::SetFov(
                        (settings.fov + dir * 1.0).clamp(64.0, 92.0),
                    )),
                    4 => ui.push(UiAction::SetAuto(dir < 0.0)),
                    _ => {}
                }
            }
        }
        GameMode::Results => {
            if act_back {
                ui.push(UiAction::MainMenu);
            } else if act_accept || act_handbrake {
                match ui.focus_index.unwrap_or(0) {
                    0 => ui.push(UiAction::OpenReplay),
                    1 => ui.push(UiAction::Restart),
                    _ => ui.push(UiAction::MainMenu),
                }
            } else if act_up || act_left {
                let cur = ui.focus_index.unwrap_or(0);
                ui.focus_index = Some((cur + 2) % 3);
            } else if act_down || act_right {
                let cur = ui.focus_index.unwrap_or(0);
                ui.focus_index = Some((cur + 1) % 3);
            }
        }
        GameMode::Title => {
            if act_accept || act_handbrake {
                match ui.focus_index.unwrap_or(0) {
                    0 => ui.push(UiAction::Start),
                    1 => ui.push(UiAction::OpenSettings(ParentMenu::Title)),
                    2 => ui.push(UiAction::OpenControls(ParentMenu::Title)),
                    _ => ui.push(UiAction::WatchFilm),
                }
            } else if j(KeyCode::KeyF) {
                ui.push(UiAction::WatchFilm);
            } else if act_up || act_left {
                let cur = ui.focus_index.unwrap_or(0);
                ui.focus_index = Some((cur + 3) % 4);
            } else if act_down || act_right {
                let cur = ui.focus_index.unwrap_or(0);
                ui.focus_index = Some((cur + 1) % 4);
            }
        }
    }

    // Continuous driving input sampling (matches `Controller.sample()` in `input.ts`).
    let driving = current == GameMode::Countdown || current == GameMode::Racing;
    let disabled = !driving || session.fault.as_deref() == Some("input");

    let key_right = f64::from(p(KeyCode::ArrowRight) || p(KeyCode::KeyD));
    let key_left = f64::from(p(KeyCode::ArrowLeft) || p(KeyCode::KeyA));
    let key_dir = key_right - key_left;
    let analog = shape_stick_axis(pad_axis);

    let key_up = f64::from(p(KeyCode::ArrowUp) || p(KeyCode::KeyW));
    let key_down = f64::from(p(KeyCode::ArrowDown) || p(KeyCode::KeyS));

    input.auto = settings.auto;
    input.sensitivity = settings.sensitivity as f64;
    input.wiper = ui.last_wiper;

    if disabled {
        input.steer = 0.0;
        input.throttle = 0.0;
        input.brake = 0.0;
        input.handbrake = false;
        input.shift = 0;
        input.reset = false;
    } else {
        input.steer = if key_dir != 0.0 { key_dir } else { analog };
        input.throttle = key_up.max(pad_rt as f64).clamp(0.0, 1.0);
        input.brake = key_down.max(pad_lt as f64).clamp(0.0, 1.0);
        input.handbrake = p(KeyCode::Space) || pad_hb;
        if ui.last_shift != 0 {
            input.shift = ui.last_shift;
            ui.last_shift = 0;
        }
        if ui.last_reset {
            input.reset = true;
            ui.last_reset = false;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_ui_actions_system(
    mode: Res<State<GameMode>>,
    mut next_mode: ResMut<NextState<GameMode>>,
    mut parent: ResMut<ParentMenu>,
    mut suspended: ResMut<SuspendedMode>,
    mut camera: ResMut<CameraView>,
    mut pass: ResMut<ReplayPass>,
    mut settings: ResMut<Settings>,
    mut session: ResMut<SessionState>,
    mut car: ResMut<CarState>,
    mut input: ResMut<InputState>,
    mut film_cfg: ResMut<FilmConfig>,
    mut ui: ResMut<UiControlState>,
) {
    if ui.pending_actions.is_empty() {
        return;
    }
    let actions = std::mem::take(&mut ui.pending_actions);
    let current = *mode.get();

    for action in actions {
        match action {
            UiAction::Start => {
                if current == GameMode::Title && !session.intro_played {
                    session.intro_played = true;
                    ui.intro_finished = false;
                    ui.intro_blurred = false;
                    next_mode.set(GameMode::Intro);
                } else {
                    begin_countdown(&mut session, &mut car, &mut input, &mut camera, &mut pass, &mut ui, &mut next_mode);
                }
            }
            UiAction::SkipIntro | UiAction::BeginCountdown => {
                begin_countdown(&mut session, &mut car, &mut input, &mut camera, &mut pass, &mut ui, &mut next_mode);
                if ui.intro_blurred {
                    *suspended = SuspendedMode::Countdown;
                    next_mode.set(GameMode::Pause);
                    ui.intro_blurred = false;
                }
            }
            UiAction::WatchFilm => {
                film_cfg.enabled = true;
                film_cfg.playing = true;
                film_cfg.current_frame = 1;
                ui.film_clock = 0.0;
                ui.film_hud_visible = true;
                next_mode.set(GameMode::Film);
            }
            UiAction::OpenSettings(p) => {
                *parent = p;
                next_mode.set(GameMode::Settings);
            }
            UiAction::OpenControls(p) => {
                *parent = p;
                next_mode.set(GameMode::Controls);
            }
            UiAction::BackFromSubmenu => {
                next_mode.set(match *parent {
                    ParentMenu::Title => GameMode::Title,
                    ParentMenu::Pause => GameMode::Pause,
                });
            }
            UiAction::Pause => {
                if current == GameMode::Countdown || current == GameMode::Racing {
                    *suspended = if current == GameMode::Countdown {
                        SuspendedMode::Countdown
                    } else {
                        SuspendedMode::Racing
                    };
                    flush_input(&mut input, &mut ui);
                    next_mode.set(GameMode::Pause);
                }
            }
            UiAction::Resume => {
                if current == GameMode::Pause {
                    flush_input(&mut input, &mut ui);
                    next_mode.set(match *suspended {
                        SuspendedMode::Countdown => GameMode::Countdown,
                        SuspendedMode::Racing => GameMode::Racing,
                    });
                }
            }
            UiAction::Restart => {
                begin_countdown(&mut session, &mut car, &mut input, &mut camera, &mut pass, &mut ui, &mut next_mode);
            }
            UiAction::MainMenu => {
                flush_input(&mut input, &mut ui);
                film_cfg.playing = false;
                film_cfg.enabled = false;
                session.countdown = 0.0;
                session.lights = 0;
                session.replay_playing = false;
                *pass = ReplayPass::Regular;
                *camera = CameraView::Onboard;
                *car = CarState::default();
                ui.stage_reset_epoch = ui.stage_reset_epoch.wrapping_add(1);
                ui.results_recorded = false;
                next_mode.set(GameMode::Title);
            }
            UiAction::OpenReplay => {
                *pass = ReplayPass::Regular;
                *camera = CameraView::Onboard;
                session.replay_cursor = 0.0;
                session.replay_playing = true;
                next_mode.set(GameMode::Replay);
            }
            UiAction::ReturnResults => {
                session.replay_playing = false;
                *pass = ReplayPass::Regular;
                next_mode.set(GameMode::Results);
            }
            UiAction::ToggleReplayPlay => {
                if session.replay_cursor >= session.replay_duration && session.replay_duration > 0.0
                {
                    session.replay_cursor = 0.0;
                }
                session.replay_playing = !session.replay_playing;
            }
            UiAction::SeekReplayDelta(delta) => {
                session.replay_cursor =
                    (session.replay_cursor + delta).clamp(0.0, session.replay_duration);
                if session.replay_cursor >= session.replay_duration {
                    session.replay_playing = false;
                }
            }
            UiAction::SeekReplayFraction(frac) => {
                let f = frac.clamp(0.0, 1.0);
                session.replay_cursor = f * session.replay_duration;
                if session.replay_cursor >= session.replay_duration {
                    session.replay_playing = false;
                }
            }
            UiAction::SetPass(p) => {
                *pass = p;
                if p == ReplayPass::Droplets {
                    *camera = CameraView::Onboard;
                }
            }
            UiAction::SetQuality(q) => settings.quality = q,
            UiAction::SetAuto(auto) => settings.auto = auto,
            UiAction::SetVolume(v) => settings.volume = v.clamp(0.0, 1.0),
            UiAction::SetSensitivity(s) => {
                settings.sensitivity = ((s * 20.0).round() / 20.0).clamp(0.4, 1.6);
            }
            UiAction::SetFov(fov) => settings.fov = fov.round().clamp(64.0, 92.0),
            UiAction::CycleCamera => *camera = camera.next(),
            UiAction::CycleWiper => {
                ui.last_wiper = (ui.last_wiper + 1) % 3;
                input.wiper = ui.last_wiper;
            }
            UiAction::ToggleTransmission => {
                let auto = toggle_transmission(&mut settings);
                ui.callout(
                    car.time,
                    if auto {
                        "Automatic gears"
                    } else {
                        "Manual gears"
                    },
                );
            }
            UiAction::ToggleFilmPlay => {
                if ui.film_clock >= FILM_DURATION_SECS {
                    ui.film_clock = 0.0;
                    film_cfg.current_frame = 1;
                }
                film_cfg.playing = !film_cfg.playing;
            }
            UiAction::SeekFilmFraction(frac) => {
                let f = frac.clamp(0.0, 1.0);
                ui.film_clock = f * FILM_DURATION_SECS;
                film_cfg.current_frame = ((ui.film_clock * FILM_FPS as f64).round() as u32 + 1)
                    .clamp(1, FILM_TOTAL_FRAMES);
            }
            UiAction::JumpFilmBeat(idx) => {
                let start = film_beat_start_frame(idx);
                film_cfg.current_frame = start;
                ui.film_clock = (start.saturating_sub(1)) as f64 / FILM_FPS as f64;
            }
            UiAction::ToggleFilmHud => {
                ui.film_hud_visible = !ui.film_hud_visible;
            }
        }
    }
}

fn flush_input(input: &mut InputState, ui: &mut UiControlState) {
    input.steer = 0.0;
    input.throttle = 0.0;
    input.brake = 0.0;
    input.handbrake = false;
    input.shift = 0;
    input.reset = false;
    ui.last_shift = 0;
    ui.last_reset = false;
}

fn begin_countdown(
    session: &mut SessionState,
    car: &mut CarState,
    input: &mut InputState,
    camera: &mut CameraView,
    pass: &mut ReplayPass,
    ui: &mut UiControlState,
    next_mode: &mut NextState<GameMode>,
) {
    ui.last_wiper = 1;
    input.wiper = 1;
    ui.last_shift = 0;
    ui.last_reset = false;
    input.shift = 0;
    input.reset = false;
    *camera = CameraView::Onboard;
    *pass = ReplayPass::Regular;
    session.countdown = LAUNCH_DELAY_SECS;
    session.lights = 1;
    session.replay_playing = false;
    session.replay_cursor = 0.0;
    *car = CarState::default();
    ui.stage_reset_epoch = ui.stage_reset_epoch.wrapping_add(1);
    ui.results_recorded = false;
    ui.callout = None;
    next_mode.set(GameMode::Countdown);
}

#[allow(clippy::too_many_arguments)]
fn advance_mode_timers_system(
    time: Res<Time>,
    mode: Res<State<GameMode>>,
    mut next_mode: ResMut<NextState<GameMode>>,
    mut session: ResMut<SessionState>,
    car: Res<CarState>,
    mut film_cfg: ResMut<FilmConfig>,
    capture_cfg: Res<CaptureConfig>,
    mut best: ResMut<BestTime>,
    mut store: ResMut<SettingsStore>,
    mut ui: ResMut<UiControlState>,
) {
    let dt = (time.delta_secs_f64()).clamp(0.0, 0.1);
    let current = *mode.get();

    // Update FPS readout (matches 1-second sampling window in `main.ts`)
    if dt > 0.0 {
        let inst = (1.0 / dt) as f32;
        session.fps = if session.fps <= 0.0 {
            inst
        } else {
            session.fps * 0.9 + inst * 0.1
        };
    }

    // Never auto-advance timers when locked to a deterministic capture snapshot,
    // but still derive start-light state purely from the loaded countdown/clock.
    if capture_cfg.load_snapshot.is_some() {
        let to_launch = match current {
            GameMode::Replay => LAUNCH_DELAY_SECS - car.time,
            GameMode::Countdown => session.countdown,
            _ => 0.0,
        };
        let in_title = matches!(
            current,
            GameMode::Title | GameMode::Settings | GameMode::Controls
        );
        session.lights = if to_launch > 0.0 {
            (1.0 + ((LAUNCH_DELAY_SECS - to_launch) * 5.0 / LAUNCH_DELAY_SECS).floor())
                .clamp(1.0, 5.0) as u8
        } else if !in_title && car.clock < 1.0 && matches!(current, GameMode::Racing | GameMode::Replay) {
            6
        } else {
            0
        };
        return;
    }

    match current {
        GameMode::Title | GameMode::Settings | GameMode::Controls => {
            session.title_time += dt;
        }
        GameMode::Racing => {
            // `physics.rs` owns `countdown`, `lights`, and `replay_cursor` (single authoritative clock).
            // Record personal best once here on finish so `NEW BEST` and `best_splits` never race.
            if car.stopped && !ui.results_recorded {
                record_best(car.finish, &car.splits, &mut best, &mut store);
                ui.results_recorded = true;
                next_mode.set(GameMode::Results);
            }
        }
        GameMode::Results => {
            // Also catch transitions into Results driven directly by `physics.rs`.
            if !ui.results_recorded && car.finish > 0.0 {
                record_best(car.finish, &car.splits, &mut best, &mut store);
                ui.results_recorded = true;
            }
        }
        GameMode::Film => {
            if film_cfg.playing && film_cfg.export_dir.is_none() && film_cfg.export_mp4.is_none() {
                ui.film_clock = (ui.film_clock + dt).clamp(0.0, FILM_DURATION_SECS);
                let frame = ((ui.film_clock * FILM_FPS as f64).floor() as u32 + 1)
                    .clamp(1, FILM_TOTAL_FRAMES);
                film_cfg.current_frame = frame;
                if ui.film_clock >= FILM_DURATION_SECS {
                    film_cfg.playing = false;
                }
            }
        }
        GameMode::Loading | GameMode::Intro | GameMode::Countdown | GameMode::Pause | GameMode::Replay => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stick_curve_matches_input_ts() {
        assert_eq!(shape_stick_axis(0.0), 0.0);
        assert_eq!(shape_stick_axis(0.08), 0.0);
        assert!((shape_stick_axis(1.0) - 1.0).abs() < 1e-6);
        assert!((shape_stick_axis(-1.0) + 1.0).abs() < 1e-6);
        let mid = shape_stick_axis(0.545); // amount = 0.5
        assert!((mid - (0.55 * 0.5 + 0.45 * 0.25)).abs() < 1e-5);
    }

    #[test]
    fn film_beat_starts_match_spec() {
        assert_eq!(film_beat_start_frame(0), 1);
        assert_eq!(film_beat_start_frame(1), 391);
        assert_eq!(film_beat_start_frame(2), 481);
        assert_eq!(film_beat_start_frame(3), 691);
        assert_eq!(film_beat_start_frame(4), 871);
        assert_eq!(film_beat_start_frame(5), 1051);
        assert_eq!(film_beat_start_frame(6), 1231);
    }
}
