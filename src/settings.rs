//! Settings & personal best-time local persistence (quality, volume, sensitivity, FOV, transmission).
//! Reference: `reference/game/src/settings.ts`

use crate::types::{BestTime, CaptureConfig, Quality, Settings};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const SETTINGS_FILENAME: &str = "wetline_settings.json";

/// On-disk JSON payload storing user preferences and stage personal best + splits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedSettings {
    pub quality: Quality,
    pub volume: f32,
    pub sensitivity: f32,
    pub fov: f32,
    pub auto: bool,
    pub best: Option<f64>,
    #[serde(default)]
    pub best_splits: Vec<f64>,
}

impl Default for PersistedSettings {
    fn default() -> Self {
        let s = Settings::default();
        Self {
            quality: s.quality,
            volume: s.volume,
            sensitivity: s.sensitivity,
            fov: s.fov,
            auto: s.auto,
            best: None,
            best_splits: Vec::new(),
        }
    }
}

/// Tracks persistence path, personal best splits, and last-run record flag.
#[derive(Resource, Debug, Clone)]
pub struct SettingsStore {
    pub path: PathBuf,
    pub best_splits: Vec<f64>,
    pub last_run_is_best: bool,
    /// Suppress disk writes while running deterministic snapshot captures.
    pub read_only: bool,
    last_saved: Option<PersistedSettings>,
    initialized: bool,
}

impl Default for SettingsStore {
    fn default() -> Self {
        Self {
            path: resolve_settings_path(),
            best_splits: Vec::new(),
            last_run_is_best: false,
            read_only: false,
            last_saved: None,
            initialized: false,
        }
    }
}

pub struct SettingsPlugin;

impl Plugin for SettingsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SettingsStore>()
            .add_systems(Startup, load_settings_system)
            .add_systems(PostUpdate, persist_settings_system);
    }
}

/// Locate `wetline_settings.json`: prefer an existing local file, else `%APPDATA%\wetline\`,
/// falling back to `./wetline_settings.json`.
pub fn resolve_settings_path() -> PathBuf {
    let local = PathBuf::from(SETTINGS_FILENAME);
    if local.exists() {
        return local;
    }
    if let Ok(appdata) = std::env::var("APPDATA")
        && !appdata.trim().is_empty()
    {
        return PathBuf::from(appdata).join("wetline").join(SETTINGS_FILENAME);
    }
    local
}

fn clamp_f32(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() && value >= min && value <= max {
        value
    } else {
        fallback
    }
}

fn clamp_best(value: Option<f64>) -> Option<f64> {
    value.filter(|&v| v.is_finite() && (1.0..=86_400.0).contains(&v))
}

/// Parse and sanitize JSON preferences matching `settings.ts` bounds.
pub fn parse_persisted_json(raw: &str) -> PersistedSettings {
    let Ok(loaded) = serde_json::from_str::<serde_json::Value>(raw) else {
        return PersistedSettings::default();
    };
    let defaults = PersistedSettings::default();
    let quality = match loaded.get("quality").and_then(|v| v.as_str()) {
        Some("low") => Quality::Low,
        Some("high") => Quality::High,
        Some("medium") => Quality::Medium,
        _ => defaults.quality,
    };
    let volume = loaded
        .get("volume")
        .and_then(|v| v.as_f64())
        .map(|v| clamp_f32(v as f32, 0.0, 1.0, defaults.volume))
        .unwrap_or(defaults.volume);
    let sensitivity = loaded
        .get("sensitivity")
        .and_then(|v| v.as_f64())
        .map(|v| clamp_f32(v as f32, 0.4, 1.6, defaults.sensitivity))
        .unwrap_or(defaults.sensitivity);
    let fov = loaded
        .get("fov")
        .and_then(|v| v.as_f64())
        .map(|v| clamp_f32(v as f32, 64.0, 92.0, defaults.fov))
        .unwrap_or(defaults.fov);
    let auto = loaded.get("auto").and_then(|v| v.as_bool()).unwrap_or(true);
    let best = clamp_best(loaded.get("best").and_then(|v| v.as_f64()));
    let best_splits = loaded
        .get("best_splits")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.as_f64().filter(|x| x.is_finite() && *x >= 0.0))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    PersistedSettings {
        quality,
        volume,
        sensitivity,
        fov,
        auto,
        best,
        best_splits,
    }
}

pub fn load_persisted(path: &Path) -> PersistedSettings {
    std::fs::read_to_string(path)
        .map(|s| parse_persisted_json(&s))
        .unwrap_or_default()
}

pub fn save_persisted(path: &Path, data: &PersistedSettings) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(data)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

/// Update personal best time and splits if `seconds` beats the stored record.
pub fn record_best(
    seconds: f64,
    splits: &[f64],
    best: &mut BestTime,
    store: &mut SettingsStore,
) -> bool {
    if !seconds.is_finite() || seconds <= 0.0 {
        store.last_run_is_best = false;
        return false;
    }
    if let Some(prev) = best.seconds
        && seconds >= prev
    {
        store.last_run_is_best = false;
        return false;
    }
    best.seconds = Some(seconds);
    store.best_splits = splits.to_vec();
    store.last_run_is_best = true;
    true
}

/// Toggle automatic / manual gearbox.
pub fn toggle_transmission(settings: &mut Settings) -> bool {
    settings.auto = !settings.auto;
    settings.auto
}

/// Format seconds as exact `MM:SS.mmm` (matches `hud.ts` `formatTime`).
pub fn format_time(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let millis = (clamped * 1000.0).round() as u64;
    let mins = millis / 60_000;
    let secs = (millis / 1_000) % 60;
    let ms = millis % 1_000;
    format!("{mins:02}:{secs:02}.{ms:03}")
}

/// Format seconds as `MM:SS` (matches `formatTime(x).slice(0, 5)`).
pub fn format_time_short(seconds: f64) -> String {
    let full = format_time(seconds);
    full[..5].to_string()
}

/// Format seconds as `MM:SS.f` for film transport display.
pub fn format_time_tenths(seconds: f64) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let tenths = (clamped * 10.0).round() as u64;
    let mins = tenths / 600;
    let secs = (tenths / 10) % 60;
    let t = tenths % 10;
    format!("{mins:02}:{secs:02}.{t}")
}

fn load_settings_system(
    mut settings: ResMut<Settings>,
    mut best: ResMut<BestTime>,
    mut store: ResMut<SettingsStore>,
    capture_cfg: Res<CaptureConfig>,
) {
    if capture_cfg.load_snapshot.is_some() {
        store.read_only = true;
        store.initialized = true;
        return;
    }
    let loaded = load_persisted(&store.path);
    settings.quality = loaded.quality;
    settings.volume = loaded.volume;
    settings.sensitivity = loaded.sensitivity;
    settings.fov = loaded.fov;
    settings.auto = loaded.auto;
    best.seconds = loaded.best;
    store.best_splits = loaded.best_splits.clone();
    store.last_saved = Some(loaded);
    store.initialized = true;
}

fn persist_settings_system(
    settings: Res<Settings>,
    best: Res<BestTime>,
    mut store: ResMut<SettingsStore>,
) {
    if !store.initialized || store.read_only {
        return;
    }
    let data = PersistedSettings {
        quality: settings.quality,
        volume: settings.volume.clamp(0.0, 1.0),
        sensitivity: settings.sensitivity.clamp(0.4, 1.6),
        fov: settings.fov.clamp(64.0, 92.0),
        auto: settings.auto,
        best: best.seconds,
        best_splits: store.best_splits.clone(),
    };
    if store.last_saved.as_ref() == Some(&data) {
        return;
    }
    match save_persisted(&store.path, &data) {
        Ok(()) => store.last_saved = Some(data),
        Err(err) => warn!("Failed to persist settings to {:?}: {}", store.path, err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_clamps_out_of_range_values() {
        let raw = r#"{
            "quality": "high",
            "volume": 2.5,
            "sensitivity": 0.1,
            "fov": 120,
            "auto": false,
            "best": -5,
            "best_splits": [76.5, -1.0, 142.2]
        }"#;
        let parsed = parse_persisted_json(raw);
        assert_eq!(parsed.quality, Quality::High);
        assert_eq!(parsed.volume, 0.75);
        assert_eq!(parsed.sensitivity, 1.0);
        assert_eq!(parsed.fov, 74.0);
        assert!(!parsed.auto);
        assert_eq!(parsed.best, None);
        assert_eq!(parsed.best_splits, vec![76.5, 142.2]);
    }

    #[test]
    fn record_best_updates_only_when_faster() {
        let mut best = BestTime::default();
        let mut store = SettingsStore {
            read_only: true,
            ..default()
        };
        assert!(record_best(211.076, &[76.778, 142.603], &mut best, &mut store));
        assert_eq!(best.seconds, Some(211.076));
        assert_eq!(store.best_splits, vec![76.778, 142.603]);
        assert!(!record_best(215.0, &[78.0, 145.0], &mut best, &mut store));
        assert_eq!(best.seconds, Some(211.076));
        assert!(record_best(198.25, &[71.0, 134.0], &mut best, &mut store));
        assert_eq!(best.seconds, Some(198.25));
    }

    #[test]
    fn format_time_matches_hud_ts() {
        assert_eq!(format_time(0.0), "00:00.000");
        assert_eq!(format_time(211.076), "03:31.076");
        assert_eq!(format_time_short(160.34), "02:40");
        assert_eq!(format_time_tenths(12.34), "00:12.3");
    }
}
