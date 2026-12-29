//! `ss4.bin` (SS4B v1) baked overcast sky lightfield, HDR RGBE env probe, and per-vertex AO loader.
//! Reference: `reference/game/src/view/baked-light.ts`

use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use half::f16;
use std::collections::HashMap;
use std::path::Path;

use crate::types::{STAGE_MAX_S, STAGE_MIN_S};

const SCALE: f64 = 4.0 / (255.0 * 255.0);

fn check(ok: bool, reason: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(format!("Kestrel light data • {reason}"))
    }
}

struct SurveyReader<'a> {
    data: &'a [u8],
    cursor: usize,
}

impl<'a> SurveyReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, cursor: 0 }
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        check(n > 0 && n <= self.data.len() - self.cursor, "truncated field")?;
        let slice = &self.data[self.cursor..self.cursor + n];
        self.cursor += n;
        Ok(slice)
    }

    fn u32_le(&mut self) -> Result<u32, String> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32_le(&mut self) -> Result<f32, String> {
        let b = self.bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn signature(&mut self, tag: &[u8; 4]) -> Result<(), String> {
        check(self.bytes(4)? == tag, "wrong format")
    }

    fn finish(&mut self) -> Result<(), String> {
        self.signature(b"SS4E")?;
        check(self.cursor == self.data.len(), "trailing data")
    }
}

#[inline]
fn luminance(data: &[u8], i: usize) -> f64 {
    let r = data[i] as f64;
    let g = data[i + 1] as f64;
    let b = data[i + 2] as f64;
    (0.2126 * r * r + 0.7152 * g * g + 0.0722 * b * b) * SCALE
}

/// Result of the 5-tap car diffuse probe matching `baked-light.ts::update()`.
#[derive(Debug, Clone, Copy)]
pub struct CarLightProbe {
    pub sky_color: Color,
    pub sun_color: Color,
    pub softbox_intensity: f32,
    pub key_intensity: f32,
    pub environment_intensity: f32,
    pub gain: f32,
}

#[derive(Resource, Debug, Clone)]
pub struct BakedLight {
    pub samples: [u32; 4],
    pub columns: usize,
    pub rows: usize,
    pub env_width: u32,
    pub env_height: u32,
    pub offsets: Vec<f32>,
    /// Raw RGBA ground irradiance grid (`columns * rows * 4`).
    pub floor_rgba: Vec<u8>,
    /// Raw RGBA sky/elevated irradiance grid (`columns * rows * 4`).
    pub elevated_rgba: Vec<u8>,
    /// Raw RGBE HDR equirectangular probe bytes (`4 * env_width * env_height`).
    pub env_rgbe: Vec<u8>,
    /// Normalised wet-road multiplier (`columns * rows`).
    road: Vec<f32>,
    /// Normalised chest-height foliage multiplier (`columns * rows`).
    leaves: Vec<f32>,
    /// Per-vertex AO bytes keyed by mesh/material name (9 parts in `ss4.bin`).
    receivers: HashMap<String, Vec<u8>>,
    reference: f64,
    /// Decoded `Rgba16Float` equirectangular HDR environment texture.
    pub environment_image: Option<Handle<Image>>,
    /// Raw `columns x rows` `Rgba8Unorm` ground irradiance GPU texture.
    pub ground_image: Option<Handle<Image>>,
    /// Raw `columns x rows` `Rgba8Unorm` sky/elevated irradiance GPU texture.
    pub sky_image: Option<Handle<Image>>,
}

impl BakedLight {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| format!("Kestrel light data • failed to read {}: {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut r = SurveyReader::new(data);
        r.signature(b"SS4B")?;
        check(r.u32_le()? == 1, "unsupported version")?;
        let cols = r.u32_le()? as usize;
        let rows = r.u32_le()? as usize;
        let start = r.f32_le()?;
        let step = r.f32_le()?;
        let expected_rows = 1 + ((STAGE_MAX_S - STAGE_MIN_S) * 2.0) as usize;
        check(
            (3..=512).contains(&cols)
                && cols % 2 == 1
                && start == STAGE_MIN_S as f32
                && step == 0.5
                && rows == expected_rows,
            "different road survey",
        )?;
        let width = r.u32_le()?;
        let height = r.u32_le()?;
        let meshes = r.u32_le()? as usize;
        check(
            width == 1024 && height == 512 && meshes > 0 && meshes < 128,
            "unexpected probe size",
        )?;
        let samples = [r.u32_le()?, r.u32_le()?, r.u32_le()?, r.u32_le()?];
        check(
            samples.iter().all(|&v| v >= 32 && v % 32 == 0),
            "invalid sampling rate",
        )?;
        let mut offsets = Vec::with_capacity(cols);
        for i in 0..cols {
            let d = r.f32_le()?;
            check(
                d.is_finite() && (i == 0 || d > offsets[i - 1]),
                "non-monotone lateral survey",
            )?;
            offsets.push(d);
        }
        check(offsets[cols >> 1] == 0.0, "anchor missing")?;

        let count = cols * rows;
        let floor_rgba = r.bytes(count * 4)?.to_vec();
        let elevated_rgba = r.bytes(count * 4)?.to_vec();
        let env_rgbe = r.bytes(4 * (width as usize) * (height as usize))?.to_vec();

        // Validate RGBE exponents early (matches panorama() check).
        for px in env_rgbe.chunks_exact(4) {
            let gain = if px[3] != 0 {
                2.0_f64.powi(px[3] as i32 - 136)
            } else {
                0.0
            };
            check(gain <= 0.03125, "invalid HDR exponent")?;
        }

        let mut receivers = HashMap::with_capacity(meshes);
        for _ in 0..meshes {
            let name_raw = r.bytes(96)?;
            let end = name_raw.iter().position(|&b| b == 0).unwrap_or(96);
            let name = std::str::from_utf8(&name_raw[..end])
                .map_err(|_| "Kestrel light data • invalid UTF-8 mesh name".to_string())?
                .to_string();
            let n = r.u32_le()? as usize;
            check(
                !name.is_empty() && !receivers.contains_key(&name) && n > 0 && n <= 1_000_000,
                "invalid mesh field",
            )?;
            receivers.insert(name, r.bytes(n)?.to_vec());
        }
        r.finish()?;

        // Normalise against centre-line irradiance.
        let mid = cols >> 1;
        let mut centre = 0.0_f64;
        let mut canopy = 0.0_f64;
        for j in 0..rows {
            let k = 4 * (j * cols + mid);
            centre += luminance(&floor_rgba, k);
            canopy += luminance(&elevated_rgba, k);
        }
        centre /= rows as f64;
        let reference = canopy / (rows as f64);
        check(centre > 0.03 && reference > 0.03, "unlit stage")?;

        let mut road = vec![0.0_f32; count];
        let mut leaves = vec![0.0_f32; count];
        for j in 0..count {
            let k = j * 4;
            let ground = luminance(&floor_rgba, k) / centre;
            let upper = luminance(&elevated_rgba, k) / reference;
            let ao = floor_rgba[k + 3] as f64 / 255.0;
            let open = elevated_rgba[k + 3] as f64 / 255.0;
            road[j] = ((0.29 + 0.71 * ground.sqrt()) * (0.8 + 0.2 * ao)).min(1.86) as f32;
            leaves[j] = ((0.62 + 0.42 * upper.sqrt()) * (0.91 + 0.09 * open)).min(1.0) as f32;
        }

        Ok(Self {
            samples,
            columns: cols,
            rows,
            env_width: width,
            env_height: height,
            offsets,
            floor_rgba,
            elevated_rgba,
            env_rgbe,
            road,
            leaves,
            receivers,
            reference,
            environment_image: None,
            ground_image: None,
            sky_image: None,
        })
    }

    /// Build the decoded `Rgba16Float` equirectangular HDR environment probe texture.
    pub fn build_environment_image(&self) -> Image {
        let mut out = Vec::with_capacity(self.env_rgbe.len() * 2);
        let one_f16 = f16::from_f32(1.0).to_le_bytes();
        for px in self.env_rgbe.chunks_exact(4) {
            let gain = if px[3] != 0 {
                2.0_f32.powi(px[3] as i32 - 136)
            } else {
                0.0
            };
            let r = f16::from_f32(px[0] as f32 * gain).to_le_bytes();
            let g = f16::from_f32(px[1] as f32 * gain).to_le_bytes();
            let b = f16::from_f32(px[2] as f32 * gain).to_le_bytes();
            out.extend_from_slice(&r);
            out.extend_from_slice(&g);
            out.extend_from_slice(&b);
            out.extend_from_slice(&one_f16);
        }
        let mut img = Image::new(
            Extent3d {
                width: self.env_width,
                height: self.env_height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            out,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::default(),
        );
        img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::ClampToEdge,
            mag_filter: ImageFilterMode::Linear,
            min_filter: ImageFilterMode::Linear,
            mipmap_filter: ImageFilterMode::Linear,
            ..default()
        });
        img
    }

    /// Build a raw `Rgba8Unorm` GPU texture for either the ground (`floor`) or sky (`elevated`) grid.
    pub fn build_grid_image(&self, data: &[u8]) -> Image {
        let mut img = Image::new(
            Extent3d {
                width: self.columns as u32,
                height: self.rows as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data.to_vec(),
            TextureFormat::Rgba8Unorm,
            RenderAssetUsages::default(),
        );
        img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::ClampToEdge,
            address_mode_v: ImageAddressMode::ClampToEdge,
            mag_filter: ImageFilterMode::Linear,
            min_filter: ImageFilterMode::Linear,
            ..default()
        });
        img
    }

    /// Upload the environment probe, ground grid, and sky grid to Bevy's `Assets<Image>`.
    pub fn create_gpu_textures(&mut self, images: &mut Assets<Image>) {
        self.environment_image = Some(images.add(self.build_environment_image()));
        self.ground_image = Some(images.add(self.build_grid_image(&self.floor_rgba)));
        self.sky_image = Some(images.add(self.build_grid_image(&self.elevated_rgba)));
    }

    #[inline]
    fn column(&self, d: f32) -> usize {
        let mut l = 0usize;
        let mut h = self.columns - 1;
        while h - l > 1 {
            let m = (l + h) >> 1;
            if self.offsets[m] <= d {
                l = m;
            } else {
                h = m;
            }
        }
        l
    }

    #[inline]
    fn survey(&self, data: &[f32], s: f64, d: f64) -> f32 {
        let z = ((s - STAGE_MIN_S) * 2.0).clamp(0.0, (self.rows - 1) as f64);
        let row = (z.floor() as usize).min(self.rows - 2);
        let df = d as f32;
        let c = self.column(df);
        let denom = (self.offsets[c + 1] - self.offsets[c]).max(1e-6);
        let u = ((df - self.offsets[c]) / denom).clamp(0.0, 1.0);
        let i = row * self.columns + c;
        let j = i + self.columns;
        let a = data[i] + u * (data[i + 1] - data[i]);
        let b = data[j] + u * (data[j + 1] - data[j]);
        a + (z as f32 - row as f32) * (b - a)
    }

    /// Normalised wet-road multiplier matching `BakedLight.groundLight(s, d)`.
    #[inline]
    pub fn ground_light(&self, s: f64, d: f64) -> f32 {
        self.survey(&self.road, s, d)
    }

    /// Alias for `ground_light` requested by downstream shader modules.
    #[inline]
    pub fn sample_ground(&self, s: f64, d: f64) -> f32 {
        self.ground_light(s, d)
    }

    /// Normalised chest-height foliage multiplier matching `BakedLight.plantLight(s, d)`.
    #[inline]
    pub fn plant_light(&self, s: f64, d: f64) -> f32 {
        self.survey(&self.leaves, s, d)
    }

    /// Alias for `plant_light` requested by downstream shader modules.
    #[inline]
    pub fn sample_sky(&self, s: f64, d: f64) -> f32 {
        self.plant_light(s, d)
    }

    fn sample_rgba(&self, data: &[u8], s: f64, d: f64) -> [f32; 4] {
        let z = ((s - STAGE_MIN_S) * 2.0).clamp(0.0, (self.rows - 1) as f64);
        let row = (z.floor() as usize).min(self.rows - 2);
        let df = d as f32;
        let c = self.column(df);
        let denom = (self.offsets[c + 1] - self.offsets[c]).max(1e-6);
        let u = ((df - self.offsets[c]) / denom).clamp(0.0, 1.0);
        let v = (z - row as f64) as f32;
        let mut out = [0.0_f32; 4];
        for j in 0..2 {
            for i in 0..2 {
                let k = 4 * ((row + j) * self.columns + c + i);
                let w = if j == 1 { v } else { 1.0 - v } * if i == 1 { u } else { 1.0 - u };
                for ch in 0..4 {
                    out[ch] += w * (data[k + ch] as f32 / 255.0);
                }
            }
        }
        out
    }

    pub fn sample_ground_rgba(&self, s: f64, d: f64) -> [f32; 4] {
        self.sample_rgba(&self.floor_rgba, s, d)
    }

    pub fn sample_sky_rgba(&self, s: f64, d: f64) -> [f32; 4] {
        self.sample_rgba(&self.elevated_rgba, s, d)
    }

    /// Raw packed AO bytes for one of the 9 car/cabin meshes in `ss4.bin`.
    pub fn car_ao_raw(&self, part_name: &str) -> Option<&[u8]> {
        self.receivers.get(part_name).map(Vec::as_slice)
    }

    /// Expanded float AO attribute (`0.28 + 0.72 * v / 255.0`) matching `baked-light.ts`.
    pub fn car_ao(&self, part_name: &str) -> Option<Vec<f32>> {
        self.receivers
            .get(part_name)
            .map(|bytes| bytes.iter().map(|&v| 0.28 + 0.72 * (v as f32) / 255.0).collect())
    }

    pub fn car_ao_names(&self) -> impl Iterator<Item = &str> {
        self.receivers.keys().map(String::as_str)
    }

    fn probe_tap(&self, s: f64, d: f64, weight: f64, acc: &mut [f64; 3]) {
        let z = ((s - STAGE_MIN_S) * 2.0).clamp(0.0, (self.rows - 1) as f64);
        let row = (z.floor() as usize).min(self.rows - 2);
        let df = d as f32;
        let c = self.column(df);
        let denom = (self.offsets[c + 1] - self.offsets[c]).max(1e-6);
        let u = ((df - self.offsets[c]) / denom).clamp(0.0, 1.0) as f64;
        let v = z - row as f64;
        for j in 0..2 {
            for i in 0..2 {
                let k = 4 * ((row + j) * self.columns + c + i);
                let w = SCALE
                    * weight
                    * (if j == 1 { v } else { 1.0 - v })
                    * (if i == 1 { u } else { 1.0 - u });
                acc[0] += w * (self.elevated_rgba[k] as f64).powi(2);
                acc[1] += w * (self.elevated_rgba[k + 1] as f64).powi(2);
                acc[2] += w * (self.elevated_rgba[k + 2] as f64).powi(2);
            }
        }
    }

    /// 5-tap linear diffuse probe matching `baked-light.ts::update()`.
    pub fn sample_car_probe(&self, s: f64, d: f64, orbit: bool) -> CarLightProbe {
        let base_sky = Color::srgb_u8(0xf0, 0xf4, 0xff).to_linear();
        let base_sun = Color::srgb_u8(0xff, 0xf7, 0xed).to_linear();
        if orbit {
            return CarLightProbe {
                sky_color: Color::LinearRgba(base_sky),
                sun_color: Color::LinearRgba(base_sun),
                softbox_intensity: 1.7,
                key_intensity: 2.42,
                environment_intensity: 0.0,
                gain: 1.0,
            };
        }
        let mut irrad = [0.0_f64; 3];
        self.probe_tap(s, d, 0.46, &mut irrad);
        self.probe_tap(s - 1.7, d, 0.18, &mut irrad);
        self.probe_tap(s + 1.7, d, 0.18, &mut irrad);
        self.probe_tap(s, d - 0.74, 0.09, &mut irrad);
        self.probe_tap(s, d + 0.74, 0.09, &mut irrad);
        let energy = 0.2126 * irrad[0] + 0.7152 * irrad[1] + 0.0722 * irrad[2];
        let gain = (0.56 + 0.44 * (energy / self.reference).sqrt()).clamp(0.69, 1.24) as f32;
        let inv = 1.0 / energy.max(0.01);
        let tr = (irrad[0] * inv).clamp(0.86, 1.14) as f32;
        let tg = (irrad[1] * inv).clamp(0.86, 1.14) as f32;
        let tb = (irrad[2] * inv).clamp(0.86, 1.14) as f32;
        let sky_color = Color::linear_rgb(base_sky.red * tr, base_sky.green * tg, base_sky.blue * tb);
        let sun_color = Color::linear_rgb(base_sun.red * tr, base_sun.green * tg, base_sun.blue * tb);
        CarLightProbe {
            sky_color,
            sun_color,
            softbox_intensity: 1.58 * gain,
            key_intensity: 1.51 * gain,
            environment_intensity: 0.34 * gain,
            gain,
        }
    }
}

fn load_baked_light_startup(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let candidates = [
        "assets/light/ss4.bin",
        "reference/game/public/light/ss4.bin",
    ];
    for path in candidates {
        if Path::new(path).exists() {
            match BakedLight::from_file(path) {
                Ok(mut light) => {
                    light.create_gpu_textures(&mut images);
                    info!(
                        "Loaded baked light {} ({}x{}, {} car AO parts, env {}x{})",
                        path,
                        light.columns,
                        light.rows,
                        light.receivers.len(),
                        light.env_width,
                        light.env_height
                    );
                    commands.insert_resource(light);
                    return;
                }
                Err(err) => {
                    warn!("Failed to parse {}: {}", path, err);
                }
            }
        }
    }
    warn!("ss4.bin not found; BakedLight resource unavailable");
}

pub struct BakedLightPlugin;

impl Plugin for BakedLightPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PreStartup, load_baked_light_startup);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ss4_bin_and_decodes_env_and_ao() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/light/ss4.bin");
        let light = BakedLight::from_file(path).expect("ss4.bin parses cleanly");
        assert_eq!(light.columns, 103);
        assert_eq!(light.rows, 8021);
        assert_eq!(light.env_width, 1024);
        assert_eq!(light.env_height, 512);
        assert_eq!(light.samples, [256, 128, 32, 128]);
        assert_eq!(light.receivers.len(), 9);

        let expected_parts = [
            ("Windscreen aperture, seals and roof lining", 13188usize),
            ("45 mm safety cell, mounts, cable and steering column", 39132),
            ("steering-wheel", 17913),
            ("bucket-seat", 9490),
            ("fire-bottle", 6147),
            ("dashboard", 33205),
            ("display-housing", 10342),
            ("27 • rally hatch shell", 53703),
            ("27 • onboard bonnet", 12157),
        ];
        for (name, count) in expected_parts {
            let ao = light.car_ao(name).expect("AO part present");
            assert_eq!(ao.len(), count, "AO count mismatch for {name}");
            assert!(ao.iter().all(|&v| (0.28..=1.0).contains(&v)));
        }

        // Verify samplers return finite values in expected range
        let g = light.sample_ground(2500.0, 0.0);
        let sk = light.sample_sky(2500.0, 0.0);
        assert!(g.is_finite() && (0.29..=1.86).contains(&g), "ground={g}");
        assert!(sk.is_finite() && (0.62..=1.0).contains(&sk), "sky={sk}");

        // Verify HDR environment image byte size (1024 * 512 * 4 * sizeof(f16))
        let env_img = light.build_environment_image();
        assert_eq!(env_img.data.as_ref().unwrap().len(), 1024 * 512 * 8);

        // Verify car probe
        let p_road = light.sample_car_probe(2500.0, 0.0, false);
        assert!((0.69..=1.24).contains(&p_road.gain));
        let p_orbit = light.sample_car_probe(2500.0, 0.0, true);
        assert_eq!(p_orbit.environment_intensity, 0.0);
        assert_eq!(p_orbit.key_intensity, 2.42);
    }
}
