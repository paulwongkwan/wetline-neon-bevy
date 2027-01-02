//! Instanced SS4 forest vegetation, LODs, crossed crown/verge cutouts, fallen logs, and horizon ring.
//! Uses `assets/shaders/foliage_mist.wgsl` and `assets/shaders/inspection.wgsl` for exact 1:1 shading,
//! tiled bark, projected needle crowns, `outsideCabin` clipping, `forestMist`, and inspection passes.
//! Reference: `reference/game/src/view/{forest,foliage-layout,foliage-surfaces,scenery,mist,inspection}.ts`

use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::{NoFrustumCulling, RenderLayers};
use bevy::camera::CameraProjection;
use bevy::gltf::{Gltf, GltfMaterial, GltfMesh};
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::light::NotShadowCaster;
use bevy::mesh::{Indices, MeshVertexAttribute, MeshVertexBufferLayoutRef, PrimitiveTopology, VertexAttributeValues};
use bevy::pbr::{MaterialPipeline, MaterialPipelineKey, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, DepthBiasState, PolygonMode, RenderPipelineDescriptor, ShaderType,
    SpecializedMeshPipelineError, TextureFormat, VertexFormat,
};
use bevy::shader::ShaderRef;

use crate::baked_light::BakedLight;
use crate::car::CarViewOverride;
use crate::post_and_passes::{CameraRigState, FilmAovMode, MainCamera};
use crate::types::{CarState, PropKind, Quality, ReplayPass, RoadPoint, Settings};

const STAGE_LEFT_HAIRPIN: f64 = 1150.0;

// Exact Three.js sky colour (0xb2c0c2 sRGB -> linear sRGB).
const SKY_LINEAR: Vec3 = Vec3::new(0.4452012, 0.5271151, 0.5394795);

// Custom vertex attribute carrying per-instance atlas UV sub-rect (x, y, w, h).
pub const ATTRIBUTE_PLANT_UV: MeshVertexAttribute =
    MeshVertexAttribute::new("PlantUV", 988540917, VertexFormat::Float32x4);

// ---------------------------------------------------------------------------
// Custom Materials (`foliage_mist.wgsl` and `inspection.wgsl`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, ShaderType)]
pub struct FoliageUniform {
    pub inv_body: Mat4,
    pub mist_bounds: Vec4,
    pub sky_color: Vec4,
    pub mode_params: Vec4,
    pub tint: Vec4,
}

#[derive(Resource, Clone)]
pub struct ForestMistData {
    pub tex: Handle<Image>,
    pub bounds: Vec4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FoliageMaterialKey {
    pub depth_write: bool,
}

impl From<&FoliageMaterial> for FoliageMaterialKey {
    fn from(m: &FoliageMaterial) -> Self {
        Self {
            depth_write: m.depth_write,
        }
    }
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
#[bind_group_data(FoliageMaterialKey)]
pub struct FoliageMaterial {
    #[uniform(0)]
    pub uniforms: FoliageUniform,
    #[texture(1)]
    #[sampler(9)]
    pub albedo_tex: Handle<Image>,
    #[texture(2)]
    #[sampler(7)]
    pub crowns_tex: Handle<Image>,
    #[texture(3)]
    #[sampler(8)]
    pub bark_base: Handle<Image>,
    #[texture(4)]
    pub bark_normal: Handle<Image>,
    #[texture(5)]
    pub bark_orm: Handle<Image>,
    #[texture(6)]
    pub mist_tex: Handle<Image>,
    pub is_transparent: bool,
    pub depth_write: bool,
}

impl Material for FoliageMaterial {
    fn vertex_shader() -> ShaderRef {
        ShaderRef::Path("shaders/foliage_mist.wgsl".into())
    }

    fn fragment_shader() -> ShaderRef {
        ShaderRef::Path("shaders/foliage_mist.wgsl".into())
    }

    fn alpha_mode(&self) -> AlphaMode {
        if self.is_transparent {
            AlphaMode::Blend
        } else {
            AlphaMode::Opaque
        }
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
            Mesh::ATTRIBUTE_COLOR.at_shader_location(3),
            ATTRIBUTE_PLANT_UV.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.vertex.entry_point = Some("vertex".into());
        descriptor.primitive.cull_mode = None;
        if !key.bind_group_data.depth_write
            && let Some(ref mut ds) = descriptor.depth_stencil
        {
            ds.depth_write_enabled = Some(false);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ForestInspectionKey {
    pub wireframe: bool,
    pub fill_bias: bool,
}

impl From<&ForestInspectionMaterial> for ForestInspectionKey {
    fn from(m: &ForestInspectionMaterial) -> Self {
        Self {
            wireframe: m.wireframe,
            fill_bias: m.fill_bias,
        }
    }
}

#[derive(Clone, Copy, Debug, ShaderType)]
pub struct ForestInspectionUniform {
    pub inv_body: Mat4,
    pub mist_bounds: Vec4,
    pub sky_color: Vec4,
    pub bearing_mode: Vec4,
    pub flags: Vec4,
    /// Trailing 2 Vec4s matching the 160-byte `InspectionUniform` in `assets/shaders/inspection.wgsl`.
    pub albedo_color: Vec4,
    pub surface_params: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
#[bind_group_data(ForestInspectionKey)]
pub struct ForestInspectionMaterial {
    #[uniform(0)]
    pub uniforms: ForestInspectionUniform,
    #[texture(1)]
    #[sampler(3)]
    pub cutout_tex: Handle<Image>,
    #[texture(2)]
    pub mist_tex: Handle<Image>,
    pub wireframe: bool,
    pub fill_bias: bool,
}

impl Material for ForestInspectionMaterial {
    fn vertex_shader() -> ShaderRef {
        ShaderRef::Path("shaders/inspection.wgsl".into())
    }

    fn fragment_shader() -> ShaderRef {
        ShaderRef::Path("shaders/inspection.wgsl".into())
    }

    fn enable_prepass() -> bool {
        false
    }

    fn enable_shadows() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
            ATTRIBUTE_PLANT_UV.at_shader_location(3),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.vertex.entry_point = Some("vertex".into());
        descriptor.primitive.cull_mode = None;
        if key.bind_group_data.wireframe {
            descriptor.primitive.polygon_mode = PolygonMode::Line;
            if let Some(ref mut ds) = descriptor.depth_stencil {
                // Reverse-Z positive slope bias pulls cyan wire edges slightly ahead of the dark fill.
                ds.bias = DepthBiasState {
                    constant: 2,
                    slope_scale: 1.0,
                    clamp: 0.0,
                };
            }
        } else if key.bind_group_data.fill_bias {
            if let Some(ref mut ds) = descriptor.depth_stencil {
                // Match post_and_passes.rs:649 / inspection.ts:43-45 polygonOffset behind wire edges.
                ds.bias = DepthBiasState {
                    constant: -4,
                    slope_scale: -1.5,
                    clamp: 0.0,
                };
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Exact 1:1 pure-math port of `reference/game/src/stage.ts` (shared with control_props.rs)
// ---------------------------------------------------------------------------

pub(crate) mod stage_math {
    use bevy::asset::RenderAssetUsages;
    use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
    use bevy::prelude::*;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

    use crate::types::{
        PropKind, RoadPoint, StageProp, STAGE_CREST_S, STAGE_FILM_START_S, STAGE_HAIRPIN_RIGHT_S,
        STAGE_HALF_WIDTH, STAGE_JUNCTION_S, STAGE_KM7_S, STAGE_LENGTH_FINISH_S, STAGE_MAX_S,
        STAGE_MIN_S, STAGE_SPLASH_S, STAGE_SPLITS_S, STAGE_STOP_S,
    };

    pub const MIN: f64 = STAGE_MIN_S;
    pub const MAX: f64 = STAGE_MAX_S;
    pub const FINISH: f64 = STAGE_LENGTH_FINISH_S;
    pub const STOP: f64 = STAGE_STOP_S;
    pub const HALF_WIDTH: f64 = STAGE_HALF_WIDTH;
    pub const FILM: f64 = STAGE_FILM_START_S;
    pub const KM: f64 = STAGE_KM7_S;
    pub const JUNCTION: f64 = STAGE_JUNCTION_S;
    pub const HAIRPIN: f64 = STAGE_HAIRPIN_RIGHT_S;
    pub const LEFT_HAIRPIN: f64 = super::STAGE_LEFT_HAIRPIN;
    pub const SPLASH: f64 = STAGE_SPLASH_S;
    pub const CREST: f64 = STAGE_CREST_S;
    pub const SPLITS: [f64; 2] = STAGE_SPLITS_S;
    pub const RATE: usize = 4;

    pub const BANK_OFFSETS: [f64; 27] = [
        3.2, 3.37, 3.57, 3.78, 3.96, 4.13, 4.31, 4.54, 4.76, 5.04, 5.43, 5.92, 6.4, 7.1, 7.95, 8.9,
        10.0, 11.5, 13.0, 15.0, 18.0, 22.0, 28.0, 35.0, 44.0, 54.0, 65.0,
    ];

    const APPROACH: [(f64, f64, f64); 16] = [
        (140.0, 0.62, 112.0),
        (318.0, -1.28, 48.0),
        (448.0, 0.57, 72.0),
        (612.0, -0.85, 60.0),
        (756.0, 1.32, 43.0),
        (884.0, 0.4, 110.0),
        (1024.0, -0.56, 55.0),
        (LEFT_HAIRPIN, -2.45, 19.0),
        (1284.0, -0.34, 101.0),
        (1450.0, 1.03, 64.0),
        (1580.0, -1.21, 48.0),
        (1744.0, 1.45, 53.0),
        (1962.0, -1.2, 47.0),
        (2078.0, 0.81, 80.0),
        (2240.0, -0.35, 89.0),
        (2390.0, 0.53, 44.0),
    ];

    #[inline]
    pub fn sq(v: f64) -> f64 {
        v * v
    }

    #[inline]
    pub fn bell(v: f64) -> f64 {
        (-v * v).exp()
    }

    #[inline]
    pub fn mix(a: f64, b: f64, f: f64) -> f64 {
        a + (b - a) * f
    }

    #[inline]
    pub fn clamp01(x: f64) -> f64 {
        x.clamp(0.0, 1.0)
    }

    #[inline]
    pub fn ease(a: f64, b: f64, x: f64) -> f64 {
        let u = clamp01((x - a) / (b - a));
        u * u * (3.0 - 2.0 * u)
    }

    #[inline]
    fn js_to_i32(x: f64) -> i32 {
        if !x.is_finite() {
            return 0;
        }
        let t = x.trunc();
        if t >= i32::MIN as f64 && t <= i32::MAX as f64 {
            t as i32
        } else {
            (t.rem_euclid(4294967296.0) as u32) as i32
        }
    }

    #[inline]
    pub fn hash(x: f64, y: f64) -> f64 {
        let ix = js_to_i32(x);
        let iy = js_to_i32(y);
        let mut q = ix
            .wrapping_mul(0x9e3779b9u32 as i32)
            .wrapping_add(iy.wrapping_mul(0x85ebca6bu32 as i32));
        q = (q ^ ((q as u32) >> 16) as i32).wrapping_mul(0x7feb352du32 as i32);
        q ^= ((q as u32) >> 16) as i32;
        ((q as u32) >> 8) as f64 / 16777216.0
    }

    #[inline]
    pub fn noise(x: f64, y: f64) -> f64 {
        let i = x.floor();
        let j = y.floor();
        let u = ease(0.0, 1.0, x - i);
        let v = ease(0.0, 1.0, y - j);
        mix(
            mix(hash(i, j), hash(i + 1.0, j), u),
            mix(hash(i, j + 1.0), hash(i + 1.0, j + 1.0), u),
            v,
        )
    }

    #[inline]
    fn rut(s: f64, d: f64) -> f64 {
        let side = if d < 0.0 { -1.0 } else { 1.0 };
        let drift = 0.063 * (0.27 * s).sin()
            + 0.106 * (0.084 * s).sin()
            + 0.127 * (noise(27.0, 0.36 * s) - 0.5);
        let lane = 0.757 + drift * side + 0.112 * (noise(52.4 * side, s * 0.342) - 0.5);
        let width = noise(5.73 * side, 0.287 * s);
        ease(0.172 + 0.116 * width, 0.033 + 0.034 * width, (d.abs() - lane).abs())
            * (0.67 + 0.33 * ease(0.14, 0.74, width))
    }

    fn heading(s: f64) -> f64 {
        let mut yaw = 0.0;
        for &(centre, delta, radius) in &APPROACH {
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
                half - sq(half + ramp / 2.0 - u) / (2.0 * ramp)
            };
            let sign_q = if q > 0.0 {
                1.0
            } else if q < 0.0 {
                -1.0
            } else {
                0.0
            };
            yaw += delta * (0.5 + sign_q * turn / (2.0 * half));
        }

        let q = s - HAIRPIN;
        let r = q.abs();
        let f = s - FILM;
        let angle = if r < 14.0 {
            r
        } else if r < 21.0 {
            17.5 - sq(21.0 - r) / 14.0
        } else {
            17.5
        };
        let k = ease(-50.0, 0.0, f)
            * ease(20.0, 69.0, r)
            * ease(0.0, 55.0, CREST - s)
            * (1.0 - 0.3 * ease(500.0, 570.0, f) * ease(960.0, 900.0, f));
        let sign_q = if q > 0.0 {
            1.0
        } else if q < 0.0 {
            -1.0
        } else {
            0.0
        };
        yaw + 1.19
            + sign_q * angle * 0.068
            + k * (0.188 * (f * 0.035 - 0.65).sin()
                + 0.042 * (f * 0.057 + 0.34).sin()
                + 0.072 * (f * 0.018).sin())
    }

    fn elevation(s: f64) -> f64 {
        let f = s - FILM;
        let rolling =
            0.23 * (f * 0.034).sin() + 0.39 * (f * 0.017 + 1.1).sin() + 0.086 * (f * 0.073).sin();
        let early = ease(0.0, 95.0, s)
            * ease(FILM, FILM - 360.0, s)
            * (5.8 * (0.006 * s - 1.0).sin() + 2.6 * (0.011 * s + 0.9).sin()
                - 1.2 * bell((s - SPLASH) / 38.0));
        let r = (s - CREST).abs();
        let half = 8.084;
        let slope = 0.5 * 9.81 * 0.47 / 34.4;
        let mut hill = slope * (24.0 + half / 3.0);
        if r < half {
            hill -= slope * r * r * r / (3.0 * half * half);
        } else if r < half + 12.0 {
            hill -= slope * (half / 3.0 + r - half);
        } else {
            hill = slope * sq((half + 36.0 - r).max(0.0)) / 48.0;
        }
        rolling + early + hill
    }

    pub struct StageSurvey {
        xs: Vec<f64>,
        ys: Vec<f64>,
        zs: Vec<f64>,
        angles: Vec<f64>,
        pub props: Vec<StageProp>,
    }

    impl StageSurvey {
        pub fn build() -> Self {
            let count = ((MAX - MIN) as usize) * RATE + 2;
            let mut xs = vec![0.0; count];
            let mut ys = vec![0.0; count];
            let mut zs = vec![0.0; count];
            let mut angles = vec![0.0; count];
            let mut x = 0.0;
            let mut z = -MIN;
            for i in 0..count {
                let s = MIN + i as f64 / RATE as f64;
                xs[i] = x;
                ys[i] = elevation(s);
                zs[i] = z;
                angles[i] = heading(s);
                let a = heading(s + 0.5 / RATE as f64);
                x += a.sin() / RATE as f64;
                z -= a.cos() / RATE as f64;
            }
            let mut survey = Self {
                xs,
                ys,
                zs,
                angles,
                props: Vec::new(),
            };
            survey.build_props();
            survey
        }

        #[inline]
        fn sample(&self, values: &[f64], s: f64) -> f64 {
            let max_q = (values.len() - 2) as f64;
            let q = ((s - MIN) * RATE as f64).clamp(0.0, max_q);
            let i = q.floor() as usize;
            mix(values[i], values[i + 1], q - i as f64)
        }

        #[inline]
        pub fn curve(&self, s: f64) -> f64 {
            self.sample(&self.angles, s + 0.5) - self.sample(&self.angles, s - 0.5)
        }

        #[inline]
        pub fn point(&self, s: f64, d: f64) -> RoadPoint {
            let yaw = self.sample(&self.angles, s);
            let x = self.sample(&self.xs, s) + yaw.cos() * d;
            let z = self.sample(&self.zs, s) + yaw.sin() * d;
            let y = self.height(s, d);
            let grade = (self.sample(&self.ys, s + 0.5) - self.sample(&self.ys, s - 0.5)).atan();
            RoadPoint {
                x,
                y,
                z,
                yaw,
                s,
                d,
                grade,
                curve: self.curve(s),
            }
        }

        #[inline]
        pub fn project(&self, x: f64, z: f64, hint: f64) -> (f64, f64) {
            let mut s = hint;
            for i in 0..4 {
                let yaw = self.sample(&self.angles, s);
                let dx = x - self.sample(&self.xs, s);
                let dz = z - self.sample(&self.zs, s);
                let c = yaw.cos();
                let t = yaw.sin();
                let along = dx * t - dz * c;
                let d = dx * c + dz * t;
                if i == 3 || along.abs() < 0.0001 {
                    return (s, d);
                }
                let step = (along / (1.0 - self.curve(s) * d).max(0.32)).clamp(-5.0, 5.0);
                s = (s + step).clamp(MIN, MAX);
            }
            (s, 0.0)
        }

        #[inline]
        pub fn extent(&self, s: f64, side: f64) -> f64 {
            let a = if side > 0.0 { HAIRPIN } else { LEFT_HAIRPIN };
            let mut limit =
                (if side > 0.0 { 13.0 } else { 16.0 }) + 0.38 * ((s - a).abs() - 22.0).max(0.0);
            for &(apex, angle, radius) in &APPROACH {
                if side * angle <= 0.0 || radius > 70.0 || apex == LEFT_HAIRPIN {
                    continue;
                }
                limit = limit.min(
                    radius - 4.0
                        + 0.45 * ((s - apex).abs() - radius * angle.abs() * 0.5 - 7.0).max(0.0),
                );
            }
            limit.min(65.0)
        }

        #[inline]
        pub fn cut(&self, s: f64, side: f64) -> f64 {
            ease(
                16.0,
                6.0,
                (s - if side < 0.0 { LEFT_HAIRPIN } else { HAIRPIN }).abs(),
            )
        }

        #[inline]
        pub fn edge(&self, s: f64, side: f64) -> f64 {
            let f = s - FILM;
            let q = if side > 0.0 { 13.56 } else { -9.41 };
            let ragged = 0.06 * (2.0 * noise(q, f * 1.3) - 1.0)
                + 0.17 * (2.0 * noise(q, f * 0.13) - 1.0)
                + 0.07 * (2.0 * noise(q, f * 0.043) - 1.0);
            let spall = ease(0.61, 0.96, noise(q + 19.5, 1.49 * f));
            let cut = self.cut(s, side);
            HALF_WIDTH + ragged - 1.46 * cut - 0.12 * spall * (1.0 - cut)
        }

        #[inline]
        pub fn apron(&self, s: f64, d: f64) -> f64 {
            if d >= 0.0 {
                return 0.0;
            }
            let f = s - JUNCTION;
            let branch = ease(5.7, 2.75, (-d - 6.58 - 0.39 * f).abs());
            let flare = ease(12.0, 7.5, (f + 1.1).abs()) * ease(13.0, 8.7, -d);
            (branch * ease(-12.0, -3.0, f) * ease(43.0, 33.0, f)).max(flare)
        }

        #[inline]
        pub fn height(&self, s: f64, d: f64) -> f64 {
            let a = d.abs();
            let f = s - FILM;
            let side = if d < 0.0 { -1.0 } else { 1.0 };
            let level = self.sample(&self.ys, s);
            let bank = 0.008 * (0.045 * f).sin()
                + 0.004 * (0.12 * f).sin()
                + 0.024 * (bell((s - HAIRPIN) / 22.0) - bell((s - LEFT_HAIRPIN) / 22.0));
            let rough = noise(1.3 * d + 0.4, f * 0.76) - 0.5;
            let lane = if a < 1.5 { rut(f, d) } else { 0.0 };
            let crown = -0.0105 * (d * d).min(7.84) - 0.34 * bank * d;
            let bed = crown
                - lane * (0.009 + 0.009 * noise(1.21 * d + 97.0, f * 0.392))
                + 0.003 * lane * (1.0 - lane)
                + 0.009 * rough;
            if a < 2.4 {
                return level + bed;
            }
            let open = self.cut(s, side).max(self.apron(s, d));
            let ditch = -0.32 * bell((a - 4.13) / 0.65);
            let rise = ease(4.3, 10.0, a)
                * (0.66
                    + 1.54 * (noise(side * 101.0 + 0.104 * a, 0.029 * f) - 0.5)
                    + 0.54 * (0.013 * f + 1.42 * side).sin());
            let hill = (1.0 - open) * (ditch + rise + 0.28 * (noise(0.54 * d, 0.56 * f) - 0.5));
            let verge = -0.082 + 0.036 * rough + hill;
            level + mix(bed, verge, ease(2.4, 3.55, a))
        }

        fn build_props(&mut self) {
            let mut props = Vec::with_capacity(2200);
            let mut push = |kind: PropKind, s: f64, d: f64, radius: f64, scale: f64| {
                let id = props.len();
                props.push(StageProp {
                    point: self.point(s, d),
                    kind,
                    id,
                    radius,
                    scale,
                });
            };
            push(PropKind::Start, 0.0, 0.0, 0.0, 1.0);
            push(PropKind::Finish, FINISH, 0.0, 0.0, 1.0);
            push(PropKind::Stop, STOP, 0.0, 0.0, 1.0);
            for s in SPLITS {
                push(PropKind::Split, s, 0.0, 0.0, 1.0);
            }
            push(PropKind::Km, KM, 3.28, 0.16, 1.0);
            push(PropKind::Arrow, JUNCTION + 4.4, -3.15, 0.18, 1.0);
            push(PropKind::Arrow, HAIRPIN - 21.3, -3.35, 0.18, 1.0);
            push(PropKind::Gate, JUNCTION, -6.8, 0.7, 1.0);

            for side in [-1.0_f64, 1.0_f64] {
                let mut s = 18.0;
                while s < STOP + 20.0 {
                    if (s - JUNCTION).abs() >= 10.0
                        && (s - KM).abs() >= 5.0
                        && (s - HAIRPIN).abs() >= 30.0
                        && (s - LEFT_HAIRPIN).abs() >= 30.0
                    {
                        let d = side * (self.edge(s, side) + 0.42 + hash(s.floor(), 33.0) * 0.22);
                        push(PropKind::Post, s, d, 0.074, 1.0);
                    }
                    s += 18.0 + 15.0 * hash(s.floor(), side);
                }
                let mut s = MIN;
                while s < MAX {
                    let d = side * (5.55 + 4.8 * hash(s.floor(), side * 37.0));
                    if self.apron(s, d) <= 0.01 && s.abs() >= 12.0 && (s - STOP).abs() >= 10.0 {
                        let scale = 0.72 + 0.58 * hash(s.floor(), side * 11.0);
                        push(PropKind::Tree, s, d, 0.245 * scale, scale);
                    }
                    s += 2.25 + hash(s.floor(), side * 19.0) * 4.05;
                }
                let apex = if side < 0.0 { HAIRPIN } else { LEFT_HAIRPIN };
                for j in -3..=3 {
                    if side < 0.0 && j == -3 {
                        continue;
                    }
                    push(PropKind::Post, apex + j as f64 * 7.6, side * 3.12, 0.074, 1.0);
                }
            }
            props.sort_by(|a, b| a.point.s.partial_cmp(&b.point.s).unwrap());
            for (i, p) in props.iter_mut().enumerate() {
                p.id = i;
            }
            self.props = props;
        }
    }

    pub fn build_mist_texture(survey: &StageSurvey) -> (Image, Vec4) {
        let step = 4.0_f64;
        let margin = 108.0_f64;
        let mut route = Vec::new();
        let mut x0 = f64::INFINITY;
        let mut z0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut z1 = f64::NEG_INFINITY;
        let mut s = MIN;
        while s <= MAX {
            let p = survey.point(s, 0.0);
            x0 = x0.min(p.x - margin);
            z0 = z0.min(p.z - margin);
            x1 = x1.max(p.x + margin);
            z1 = z1.max(p.z + margin);
            route.push(p);
            s += step;
        }
        let w = ((x1 - x0) / step).ceil() as usize;
        let h = ((z1 - z0) / step).ceil() as usize;
        let mut nearest = vec![f32::INFINITY; w * h];
        let mut field = vec![0u8; w * h * 4];
        let r = (margin / step) as f32;
        for p in &route {
            let level = (p.y * 10.0 + 128.0).round().clamp(0.0, 255.0) as u8;
            let bank = (138.0 + 52.0 * (0.046 * p.s).cos() + 25.0 * (0.12 * p.s).sin() - 6.0 * p.y)
                .round()
                .clamp(0.0, 255.0) as u8;
            let cloud = (108.0 + 66.0 * (0.023 * p.s).sin() + 35.0 * (0.058 * p.s).sin())
                .round()
                .clamp(0.0, 255.0) as u8;
            let cx = ((p.x - x0) / step - 0.5) as f32;
            let cz = ((p.z - z0) / step - 0.5) as f32;
            let j_lo = (cz - r).ceil().max(0.0) as usize;
            let j_hi = ((cz + r).floor() as usize).min(h - 1);
            let i_lo = (cx - r).ceil().max(0.0) as usize;
            let i_hi = ((cx + r).floor() as usize).min(w - 1);
            for j in j_lo..=j_hi {
                let dz = j as f32 - cz;
                let zz = dz * dz;
                for i in i_lo..=i_hi {
                    let dx = i as f32 - cx;
                    let d2 = dx * dx + zz;
                    let k = i + w * j;
                    if d2 >= nearest[k] {
                        continue;
                    }
                    nearest[k] = d2;
                    let b = k * 4;
                    field[b] = level;
                    field[b + 1] = bank;
                    field[b + 2] = cloud;
                    field[b + 3] = 255;
                }
            }
        }
        let mut img = Image::new(
            Extent3d {
                width: w as u32,
                height: h as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            field,
            TextureFormat::Rgba8Unorm,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::ClampToEdge,
            address_mode_v: ImageAddressMode::ClampToEdge,
            mag_filter: ImageFilterMode::Linear,
            min_filter: ImageFilterMode::Linear,
            mipmap_filter: ImageFilterMode::Linear,
            ..default()
        });
        let bounds = Vec4::new(
            x0 as f32,
            z0 as f32,
            1.0 / (w as f32 * step as f32),
            1.0 / (h as f32 * step as f32),
        );
        (img, bounds)
    }

    pub fn body_inverse(car: &crate::types::CarState) -> Mat4 {
        let rot = Quat::from_euler(
            EulerRot::YXZ,
            -(car.yaw as f32),
            car.pitch as f32,
            car.roll as f32,
        );
        let pos = Vec3::new(car.x as f32, car.y as f32, car.z as f32);
        Mat4::from_rotation_translation(rot, pos).inverse()
    }
}

// ---------------------------------------------------------------------------
// Foliage layout (exact 1:1 port of `foliage-layout.ts`)
// ---------------------------------------------------------------------------

pub const SPECIES_NAMES: [&str; 5] = ["spruce", "spruce-dense", "birch", "shrub", "bracken"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Species {
    Spruce = 0,
    SpruceDense = 1,
    Birch = 2,
    Shrub = 3,
    Bracken = 4,
}

impl Species {
    pub const ALL: [Species; 5] = [
        Species::Spruce,
        Species::SpruceDense,
        Species::Birch,
        Species::Shrub,
        Species::Bracken,
    ];

    pub fn name(self) -> &'static str {
        SPECIES_NAMES[self as usize]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlantKind {
    Species(Species),
    Grass,
    Fern,
    Limb,
}

#[derive(Debug, Clone, Copy)]
struct Plant {
    kind: PlantKind,
    x: f32,
    y: f32,
    z: f32,
    s: f32,
    d: f32,
    w: f32,
    h: f32,
    cs: f32,
    sn: f32,
    gx: f32,
    gz: f32,
    red: f32,
    green: f32,
    blue: f32,
    light: f32,
    variation: f32,
}

struct Plot {
    x: f32,
    z: f32,
    range_sq: f32,
    trees: Vec<Plant>,
    cover: Vec<Plant>,
    grass: Vec<Plant>,
}

struct Rng(i32);

impl Rng {
    #[inline]
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 as u32) as f64 / 4294967296.0
    }
}

#[inline]
fn bank(s: f64, centre: f64, radius: f64) -> f64 {
    let u = (1.0 - (s - centre).abs() / radius).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn unit(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

#[inline]
fn step_fn(x: f64) -> f64 {
    x * x * (3.0 - 2.0 * x)
}

fn gap(s: f64, side: f64) -> f64 {
    let meadow =
        0.38 + 0.32 * (0.042 * s + side * 2.33).sin() + 0.24 * (0.12 * s - side * 0.81).sin();
    (0.8 * unit(meadow))
        .max(bank(
            s,
            stage_math::JUNCTION,
            if side < 0.0 { 52.0 } else { 28.0 },
        ))
        .max(bank(s, stage_math::CREST + 44.0, 91.0))
        .max(0.82 * bank(s, stage_math::SPLASH, 58.0))
        .max(0.78 * bank(s, 0.0, 24.0))
        .max(0.64 * bank(s, stage_math::STOP, 32.0))
        .max(0.88 * step_fn(unit((s - stage_math::CREST - 28.0) / 45.0)))
}

fn gold(s: f64, d: f64) -> f64 {
    let side = if d > 0.0 { 1.0 } else { -1.0 };
    let thicket = unit(
        0.35 + 0.32 * (0.055 * s + 0.083 * d + 1.8 * side).sin()
            + 0.23 * (0.139 * s - 0.72 * side).sin(),
    );
    (0.037 + 0.45 * thicket * thicket * thicket)
        .max(0.92 * bank(s, stage_math::JUNCTION, 24.0))
        .max(
            0.82 * bank(
                s,
                if d > 0.0 {
                    stage_math::LEFT_HAIRPIN
                } else {
                    stage_math::HAIRPIN
                },
                25.0,
            ),
        )
        .max(0.77 * bank(s, stage_math::CREST + 19.0, 43.0))
        .max(0.60 * bank(s, stage_math::CREST - 49.0, 22.0))
        .max(0.54 * bank(s, 49.0 + side * 23.0, 23.0))
        .max(0.58 * bank(s, stage_math::SPLASH, 36.0))
}

fn near_sign(s: f64) -> bool {
    s.abs() < 8.0
        || (s - stage_math::STOP).abs() < 8.0
        || (s - stage_math::FINISH).abs() < 8.0
        || (s - stage_math::SPLITS[0]).abs() < 4.0
        || (s - stage_math::SPLITS[1]).abs() < 4.0
        || (s - stage_math::KM).abs() < 3.4
        || (s - stage_math::JUNCTION - 4.4).abs() < 3.0
        || (s - stage_math::HAIRPIN + 21.3).abs() < 3.0
}

struct BankHeights {
    grid: Vec<f64>,
    rows: usize,
    half: usize,
    values: Vec<f32>,
}

impl BankHeights {
    fn build(stage: &stage_math::StageSurvey) -> Self {
        let mut grid = vec![2.64, 2.76, 2.88, 3.02];
        for &v in &stage_math::BANK_OFFSETS {
            if v <= 15.0 {
                grid.push(v);
            }
        }
        let cols = grid.len();
        let rows = ((stage_math::MAX - stage_math::MIN) as usize) * 2 + 1;
        let half = cols * rows;
        let mut values = vec![0.0_f32; 2 * half];
        for row in 0..rows {
            let s = stage_math::MIN + row as f64 * 0.5;
            for (col, &g) in grid.iter().enumerate() {
                let i = row * cols + col;
                values[i] = stage.height(s, g) as f32;
                values[i + half] = stage.height(s, -g) as f32;
            }
        }
        Self {
            grid,
            rows,
            half,
            values,
        }
    }

    #[inline]
    fn sample(&self, stage: &stage_math::StageSurvey, s: f64, d: f64) -> f64 {
        let a = d.abs();
        if a < self.grid[0] || a > 15.0 {
            return stage.height(s, d);
        }
        let cols = self.grid.len();
        let y = ((s - stage_math::MIN) * 2.0).clamp(0.0, (self.rows - 1) as f64);
        let row = (y.floor() as usize).min(self.rows - 2);
        let mut col = 0;
        while col + 1 < cols && self.grid[col + 1] < a {
            col += 1;
        }
        let i = col + row * cols + if d < 0.0 { self.half } else { 0 };
        let (left, right) = if d < 0.0 { (i + 1, i) } else { (i, i + 1) };
        let t = (a - self.grid[col]) / (self.grid[col + 1] - self.grid[col]);
        let u = if d < 0.0 { 1.0 - t } else { t };
        let v = y - row as f64;
        let edge = if u > v {
            self.values[right] as f64
        } else {
            self.values[left + cols] as f64
        };
        self.values[left] as f64 * (1.0 - u.max(v))
            + self.values[right + cols] as f64 * u.min(v)
            + edge * (u - v).abs()
    }
}

fn place_plant(
    stage: &stage_math::StageSurvey,
    ground: &BankHeights,
    plots: &mut HashMap<i64, Plot>,
    kind: PlantKind,
    p: RoadPoint,
    w: f64,
    h: f64,
    angle: f64,
    exposure: f64,
    tone: f64,
    v: f64,
) {
    let mut y = if p.d.abs() <= 13.0 {
        ground.sample(stage, p.s, p.d)
    } else {
        p.y
    };
    let col = (p.x / 16.0).floor() as i64;
    let row = (p.z / 16.0).floor() as i64;
    let key = row * 16384 + col;
    let plot = plots.entry(key).or_insert_with(|| Plot {
        x: (16 * col + 8) as f32,
        z: (16 * row + 8) as f32,
        range_sq: 0.0,
        trees: Vec::new(),
        cover: Vec::new(),
        grass: Vec::new(),
    });

    let mut gx = 0.0;
    let mut gz = 0.0;
    if p.d.abs() < 10.7 {
        let r = (w * 0.32).min(0.41);
        let across =
            (ground.sample(stage, p.s, p.d + r) - ground.sample(stage, p.s, p.d - r)) / (r * 2.0);
        let along = (ground.sample(stage, p.s + r, p.d) - ground.sample(stage, p.s - r, p.d))
            / (r * 2.0 * (1.0 - p.d * p.curve).max(0.5));
        let c = p.yaw.cos();
        let t = p.yaw.sin();
        gx = across * c + along * t;
        gz = across * t - along * c;
    }
    if kind == PlantKind::Limb {
        let dx = -angle.sin();
        let dz = -angle.cos();
        let at = |k: f64| {
            let (qs, qd) = stage.project(p.x + dx * k, p.z + dz * k, p.s);
            ground.sample(stage, qs, qd)
        };
        let slope = (at(0.5 * h) - at(-0.5 * h)) / h;
        gx = dx * slope;
        gz = dz * slope;
        for k in [-0.5, -0.25, 0.25, 0.5] {
            y = y.min(at(k * h) - slope * k * h);
        }
    }
    let item = Plant {
        kind,
        x: p.x as f32,
        y: y as f32,
        z: p.z as f32,
        s: p.s as f32,
        d: p.d as f32,
        w: w as f32,
        h: h as f32,
        cs: angle.cos() as f32,
        sn: angle.sin() as f32,
        gx: gx as f32,
        gz: gz as f32,
        red: (exposure * (1.0 + 0.39 * tone)) as f32,
        green: (exposure * (1.0 - 0.08 * tone)) as f32,
        blue: (exposure * (1.0 - 0.33 * tone)) as f32,
        light: 1.0,
        variation: v as f32,
    };
    match kind {
        PlantKind::Species(Species::Spruce | Species::SpruceDense | Species::Birch) => {
            plot.trees.push(item)
        }
        PlantKind::Grass => plot.grass.push(item),
        _ => plot.cover.push(item),
    }
}

fn place_canopy(
    stage: &stage_math::StageSurvey,
    ground: &BankHeights,
    plots: &mut HashMap<i64, Plot>,
    rng: &mut Rng,
    p: RoadPoint,
    size: f64,
    physical: bool,
) {
    let a = p.d.abs();
    let side = if p.d > 0.0 { 1.0 } else { -1.0 };
    let glen = gap(p.s, side);
    let warmth = gold(p.s, p.d);
    let birch = rng.next() < warmth * if physical { 1.18 } else { 0.73 };
    let closed = !birch && rng.next() < 0.73 - 0.37 * glen;
    let gateside = physical
        && if p.d > 0.0 {
            (p.s - stage_math::JUNCTION + 4.0).abs() < 11.0
        } else {
            (p.s - stage_math::JUNCTION).abs() < 20.0
        };
    let sp = if birch || gateside {
        Species::Birch
    } else if closed {
        Species::SpruceDense
    } else {
        Species::Spruce
    };
    let young = if physical {
        1.0 - 0.35 * glen
    } else {
        1.0 - 0.18 * glen + 0.12 * (0.11 * p.s - 0.08 * p.d).sin()
    };
    let base_h = if sp == Species::Birch {
        9.2
    } else if closed {
        13.8
    } else {
        15.7
    };
    let height = base_h * size * (0.81 + 0.37 * rng.next()) * young;
    let base_w = if sp == Species::Birch {
        4.45
    } else if closed {
        4.88
    } else {
        4.34
    };
    let width = base_w * size;
    let spread =
        ((a - 2.9) * 1.84).min(width * if physical { 1.0 } else { 0.90 + 0.34 * rng.next() });
    let light = (0.63 + 0.28 * rng.next() + 0.26 * glen) * if a < 12.0 { 1.0 } else { 0.84 };
    let angle = if a <= 19.0 {
        2.0 * std::f64::consts::PI * rng.next()
    } else {
        -p.yaw - side * (0.22 + 0.99 * rng.next())
    };
    let tone = (rng.next() - 0.54) * if birch { 1.36 } else { 1.0 };
    let v = rng.next();
    let f = p.s - stage_math::JUNCTION;
    if !physical && p.d < 0.0 && f > -15.0 && f < 62.0 && a < 46.0 - (f - 22.0).abs() * 0.46 {
        if a > 16.0 || f < 20.0 || v > 0.28 {
            return;
        }
        place_plant(
            stage,
            ground,
            plots,
            PlantKind::Species(sp),
            p,
            spread * 0.47,
            height * 0.29,
            angle,
            light,
            tone,
            v,
        );
        return;
    }
    place_plant(
        stage,
        ground,
        plots,
        PlantKind::Species(sp),
        p,
        spread,
        height,
        angle,
        light,
        if gateside { 0.24 } else { tone },
        v,
    );
}

fn plant_forest(stage: &stage_math::StageSurvey) -> Vec<Plot> {
    let ground = BankHeights::build(stage);
    let mut plots: HashMap<i64, Plot> = HashMap::new();
    let mut trees = Rng(0x5bfc494);
    let mut interior = Rng(0x3a28034);
    let mut floor_plants = Rng(0x899c3);
    let mut small = Rng(0x8420cb8);
    let mut tufts = Rng(0x8dd31b);
    let mut ferns = Rng(0xcf312e);

    for prop in &stage.props {
        if prop.kind == PropKind::Tree {
            place_canopy(stage, &ground, &mut plots, &mut trees, prop.point, prop.scale, true);
        }
    }

    for side in [-1.0_f64, 1.0_f64] {
        for band in 0..12 {
            let radius = 12.96 + band as f64 * 3.36;
            let mut s = stage_math::MIN + interior.next() * 3.0;
            while s < stage_math::MAX {
                let step_s = (2.06 + 2.42 * interior.next())
                    / (1.0 - stage.curve(s) * radius * side).max(0.48);
                s += step_s;
                let a = radius + 2.48 * (interior.next() - 0.5);
                let d = side * a;
                if s > stage_math::MAX
                    || a > stage.extent(s, side) - 0.54
                    || stage.apron(s, d) > 0.04
                {
                    continue;
                }
                let glen = gap(s, side);
                if a < 13.0 + glen * 16.0 - 4.0 * interior.next() && glen > 0.62 {
                    continue;
                }
                if interior.next() > 0.90 - 0.33 * glen {
                    continue;
                }
                let size = 0.68 + 0.61 * interior.next();
                place_canopy(stage, &ground, &mut plots, &mut interior, stage.point(s, d), size, false);
            }
        }

        let mut s = stage_math::MIN + 1.0;
        while s < stage_math::MAX - 1.0 {
            let a = 4.69 + 4.98 * small.next();
            let d = side * a;
            if !near_sign(s) && stage.apron(s, d) <= 0.025 && stage.cut(s, d) <= 0.32 {
                let light = gap(s, side);
                let p = stage.point(s, d);
                let tone = (0.105 * s + 0.08 * d).sin() * 0.66 + small.next() - 0.42;
                let v = small.next();
                let w = 0.75 + 1.42 * small.next();
                if v < 0.16 && a > 5.2 {
                    let h = 1.04 + small.next() * 1.72;
                    place_plant(
                        stage,
                        &ground,
                        &mut plots,
                        PlantKind::Species(Species::SpruceDense),
                        p,
                        (2.0 * (a - 3.88)).min(h * 0.54),
                        h,
                        2.0 * std::f64::consts::PI * small.next(),
                        0.78 + 0.42 * light,
                        tone,
                        small.next(),
                    );
                } else if v < 0.79 {
                    place_plant(
                        stage,
                        &ground,
                        &mut plots,
                        PlantKind::Species(Species::Shrub),
                        p,
                        w,
                        w * (0.58 + 0.45 * small.next()),
                        2.0 * std::f64::consts::PI * small.next(),
                        0.53 + 0.33 * light,
                        tone,
                        small.next(),
                    );
                } else if a > 5.5 {
                    place_plant(
                        stage,
                        &ground,
                        &mut plots,
                        PlantKind::Limb,
                        p,
                        0.16 + 0.13 * small.next(),
                        1.35 + 1.54 * small.next(),
                        -p.yaw - 0.61 + 1.22 * small.next(),
                        0.55,
                        tone,
                        small.next(),
                    );
                }
            }
            s += 0.42 + 1.26 * small.next();
        }

        let mut s = stage_math::MIN + 0.2;
        while s < stage_math::MAX - 0.2 {
            let a = 7.1 + 7.85 * floor_plants.next();
            let d = side * a;
            if a <= stage.extent(s, side) - 1.0 && stage.apron(s, d) <= 0.01 {
                let w = 1.47 + 1.81 * floor_plants.next();
                place_plant(
                    stage,
                    &ground,
                    &mut plots,
                    PlantKind::Fern,
                    stage.point(s, d),
                    w,
                    w * (0.22 + 0.19 * floor_plants.next()),
                    std::f64::consts::PI * floor_plants.next(),
                    0.32 + 0.21 * floor_plants.next(),
                    -0.69 + floor_plants.next() * 0.57,
                    floor_plants.next(),
                );
            }
            s += 0.35 + 0.73 * floor_plants.next();
        }

        let spacings = [0.155, 0.21, 0.25, 0.47];
        let base_offs = [0.0, 0.36, 0.86, 1.49];
        let spreads = [0.51, 0.84, 1.02, 2.54];
        for strip in 0..4 {
            let mut s = stage_math::MIN + 0.25;
            while s < stage_math::MAX - 0.25 {
                let cut = stage.cut(s, side);
                let shoulder = 3.10_f64.max(stage.edge(s, side) + 0.38) + 1.27 * cut;
                let a = shoulder + base_offs[strip] + tufts.next() * spreads[strip];
                let d = side * a;
                if stage.apron(s, d) <= 0.02
                    && ((s - stage_math::SPLASH).abs() >= 6.0 || a >= 3.82)
                {
                    let field = 0.66
                        + 0.28 * (0.22 * s + 0.79 * d).sin()
                        + 0.24 * (0.88 * s - 1.7 * side).sin();
                    let v = tufts.next();
                    let height = (if strip == 0 { 0.205 } else { 0.41 })
                        * (0.62 + 0.69 * tufts.next())
                        * (0.51 + 0.67 * field);
                    if field >= 0.14 || tufts.next() >= 0.65 {
                        let width = (if strip == 0 {
                            0.41
                        } else if strip == 3 {
                            1.1
                        } else {
                            0.73
                        }) * (0.58 + 0.81 * tufts.next());
                        let tone = (0.055 * s + side).sin() * 0.34 + tufts.next() - 0.55;
                        place_plant(
                            stage,
                            &ground,
                            &mut plots,
                            PlantKind::Grass,
                            stage.point(s, d),
                            width,
                            if near_sign(s) {
                                height.min(0.22)
                            } else {
                                height
                            },
                            std::f64::consts::PI * tufts.next(),
                            (0.47 + 0.46 * tufts.next()) * (1.0 - 0.1 * strip as f64),
                            tone,
                            v,
                        );
                    }
                }
                s += spacings[strip] * (0.46 + tufts.next() * 1.07);
            }
        }

        let mut s = stage_math::MIN + 0.3;
        while s < stage_math::MAX - 0.3 {
            let a = 4.2 + ferns.next() * 3.6;
            let d = side * a;
            if stage.apron(s, d) <= 0.02
                && (stage.cut(s, d) <= 0.16 || a >= 5.81)
                && (!near_sign(s) || a >= 4.94)
            {
                let field = 0.5
                    + 0.29 * (0.091 * s + 1.67 * side).sin()
                    + 0.21 * (0.36 * s + 1.7 * d).sin();
                if ferns.next() <= 0.41 + 0.59 * field {
                    let w = (0.9 + 0.95 * ferns.next()) * (0.74 + 0.67 * field);
                    let model = ferns.next() < 0.14;
                    let h = w * if model { 0.58 } else { 0.34 + 0.15 * ferns.next() };
                    place_plant(
                        stage,
                        &ground,
                        &mut plots,
                        if model {
                            PlantKind::Species(Species::Bracken)
                        } else {
                            PlantKind::Fern
                        },
                        stage.point(s, d),
                        if model { w * 0.71 } else { w },
                        h,
                        2.0 * std::f64::consts::PI * ferns.next(),
                        0.57 + 0.41 * ferns.next(),
                        (field - 0.67) * 1.45 + ferns.next() - 0.5,
                        ferns.next(),
                    );
                }
            }
            s += 0.115 + 0.32 * ferns.next();
        }
    }

    for side in [-1.0_f64, 1.0_f64] {
        let centre = if side < 0.0 {
            stage_math::HAIRPIN
        } else {
            stage_math::LEFT_HAIRPIN
        };
        let mut s = centre - 34.0;
        while s < centre + 34.0 {
            let d = side * (4.6 + floor_plants.next() * 6.8);
            let w = 0.67 + 1.46 * floor_plants.next();
            let pattern = floor_plants.next();
            let kind = if pattern < 0.052 {
                PlantKind::Species(Species::Shrub)
            } else if pattern < 0.51 {
                PlantKind::Fern
            } else {
                PlantKind::Grass
            };
            let h = w * if kind == PlantKind::Species(Species::Shrub) {
                0.74
            } else {
                0.28 + 0.149 * floor_plants.next()
            };
            place_plant(
                stage,
                &ground,
                &mut plots,
                kind,
                stage.point(s, d),
                w,
                h,
                std::f64::consts::PI * floor_plants.next(),
                0.5 + floor_plants.next() * 0.36,
                floor_plants.next() - 0.73,
                floor_plants.next(),
            );
            s += 0.063 + 0.126 * floor_plants.next();
        }
    }

    let j = stage_math::JUNCTION;
    place_plant(
        stage,
        &ground,
        &mut plots,
        PlantKind::Species(Species::Birch),
        stage.point(j + 0.36, -13.25),
        5.24,
        7.92,
        0.47,
        1.33,
        0.38,
        0.17,
    );
    place_plant(
        stage,
        &ground,
        &mut plots,
        PlantKind::Species(Species::Birch),
        stage.point(j + 6.06, -15.66),
        3.73,
        6.19,
        3.8,
        1.12,
        0.44,
        0.79,
    );
    place_plant(
        stage,
        &ground,
        &mut plots,
        PlantKind::Species(Species::Shrub),
        stage.point(j - 3.11, -13.21),
        2.23,
        1.4,
        0.83,
        1.18,
        -0.22,
        0.2,
    );
    for _ in 0..30 {
        let p = stage.point(
            j - 5.8 + floor_plants.next() * 13.0,
            -12.9 - 4.14 * floor_plants.next(),
        );
        if stage.apron(p.s, p.d) < 0.04 {
            place_plant(
                stage,
                &ground,
                &mut plots,
                PlantKind::Fern,
                p,
                1.3 + floor_plants.next() * 1.73,
                0.49 + 0.55 * floor_plants.next(),
                std::f64::consts::PI * floor_plants.next(),
                0.68 + floor_plants.next() * 0.28,
                0.13 - floor_plants.next(),
                floor_plants.next(),
            );
        }
    }

    plots.into_values().collect()
}

#[derive(Clone, Copy)]
struct DrawLimits {
    trees: f32,
    close: f32,
    model: f32,
    brush: f32,
    fern: f32,
    grass: f32,
    shade: f32,
}

fn draw_limits(q: Quality) -> DrawLimits {
    match q {
        Quality::High => DrawLimits {
            trees: 150.0,
            close: 18.0,
            model: 48.0,
            brush: 44.0,
            fern: 64.0,
            grass: 45.0,
            shade: 25.0,
        },
        Quality::Medium => DrawLimits {
            trees: 133.0,
            close: 13.0,
            model: 36.0,
            brush: 32.0,
            fern: 52.0,
            grass: 33.0,
            shade: 17.0,
        },
        Quality::Low => DrawLimits {
            trees: 116.0,
            close: 9.0,
            model: 25.0,
            brush: 21.0,
            fern: 39.0,
            grass: 24.0,
            shade: 10.0,
        },
    }
}

const CAP_NEAR: usize = 128;
const CAP_MID: usize = 600;
const CAP_FALLEN: usize = 96;
const CAP_CANOPY: usize = 2304;
const CAP_FERNS: usize = 5120;
const CAP_SHADE: usize = 640;

#[inline]
fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// Geometry builders (mirrors `foliage-surfaces.ts`)
// ---------------------------------------------------------------------------

fn fit_geometry(mesh: &mut Mesh, species: Species, far: bool) {
    let axes = match (species, far) {
        (Species::Spruce, false) => (0.0016_f32, -0.0037_f32, 0.0196_f32),
        (Species::Spruce, true) => (0.0006, -0.0024, 0.0212),
        (Species::SpruceDense, false) => (-0.0011, -0.0014, 0.0216),
        (Species::SpruceDense, true) => (-0.0067, -0.0022, 0.0275),
        (Species::Birch, false) => (-0.009, 0.0242, 0.0216),
        (Species::Birch, true) => (-0.0119, 0.0219, 0.0216),
        (Species::Shrub, _) => (0.096, 0.004, 0.0),
        (Species::Bracken, _) => (-0.044, -0.002, 0.0),
    };
    let span = match species {
        Species::Spruce => 0.405_f32,
        Species::SpruceDense => 0.674,
        Species::Birch => 0.603,
        Species::Bracken | Species::Shrub => 1.0,
    };
    let diameter = match species {
        Species::Spruce => 4.34_f32,
        Species::SpruceDense => 4.88,
        Species::Birch => 4.45,
        Species::Shrub | Species::Bracken => 1.0,
    };

    let Some(VertexAttributeValues::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    let normals: Vec<[f32; 3]> = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => n.clone(),
        _ => vec![[0.0, 1.0, 0.0]; positions.len()],
    };
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for p in positions {
        lo = lo.min(p[1]);
        hi = hi.max(p[1]);
    }
    let dy = (hi - lo).max(1e-5);
    let (cx, cz, rad) = axes;

    let mut new_pos = Vec::with_capacity(positions.len());
    let mut colors = Vec::with_capacity(positions.len());
    let plant_uvs = vec![[0.0_f32, 0.0, 1.0, 1.0]; positions.len()];
    for (i, p) in positions.iter().enumerate() {
        let y = (p[1] - lo) / dy;
        let root = 1.0 - smoothstep_f32(0.12, 0.45, y);
        let x = p[0] - cx * root;
        let z = p[2] - cz * root;
        let r = x.hypot(z);
        let wood = if rad > 0.0 {
            root * (1.0 - smoothstep_f32(0.03, 0.135, r))
        } else {
            0.0
        };
        let scale = if rad > 0.0 {
            let a = 0.68 / span;
            let b = 0.245 / (diameter * rad);
            a + (b - a) * wood
        } else {
            1.0
        };
        let h = if rad > 0.0 {
            y * (1.0 - 0.033 * smoothstep_f32(0.26, 1.0, y))
        } else {
            y
        };
        new_pos.push([x * scale, h, z * scale]);
        let up = normals[i][1];
        let base_l = if rad > 0.0 {
            0.54 + 0.46 * y
        } else {
            0.34 + 0.67 * y
        };
        let v = base_l * (0.94 + 0.22 * up);
        colors.push([v, v, v, 1.0]);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, new_pos);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    if mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_none() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0_f32, 0.0]; colors.len()]);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(ATTRIBUTE_PLANT_UV, plant_uvs);
}

fn build_windthrow_mesh(spruce: &Mesh) -> Mesh {
    let mut mesh = spruce.clone();
    let Some(VertexAttributeValues::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return mesh;
    };
    let pos_clone = positions.clone();
    let raw_idx: Vec<u32> = match mesh.indices() {
        Some(Indices::U32(v)) => v.clone(),
        Some(Indices::U16(v)) => v.iter().map(|&i| i as u32).collect(),
        None => (0..pos_clone.len() as u32).collect(),
    };
    let mut keep = Vec::with_capacity(raw_idx.len() / 4);
    for tri in raw_idx.chunks_exact(3) {
        let a = tri[0] as usize;
        let b = tri[1] as usize;
        let c = tri[2] as usize;
        let y = (pos_clone[a][1] + pos_clone[b][1] + pos_clone[c][1]) / 3.0;
        if !(0.026..=0.289).contains(&y) {
            continue;
        }
        if [a, b, c]
            .iter()
            .any(|&idx| pos_clone[idx][0].hypot(pos_clone[idx][2]) > 0.144)
        {
            continue;
        }
        keep.extend_from_slice(tri);
    }
    let transformed: Vec<[f32; 3]> = pos_clone
        .into_iter()
        .map(|p| [p[0] * 7.3, (p[1] - 0.16) * 3.76, p[2] * 7.3])
        .collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, transformed);
    mesh.insert_indices(Indices::U32(keep));
    mesh
}

struct SheetTemplate {
    positions: Vec<[f32; 3]>,
    normals: Vec<Vec3>,
    uvs: Vec<[f32; 2]>,
    lights: Vec<f32>,
    indices: Vec<u32>,
}

fn sheet_template(tree: bool) -> SheetTemplate {
    let rows: &[(f32, f32)] = if tree {
        &[
            (0.0, 0.19),
            (0.042, 0.49),
            (0.125, 0.5),
            (0.52, 0.5),
            (0.76, 0.47),
            (0.90, 0.285),
            (1.0, 0.14),
        ]
    } else {
        &[(0.0, 0.48), (0.46, 0.50), (1.0, 0.5)]
    };
    let mut positions = Vec::with_capacity(rows.len() * 3);
    let mut uvs = Vec::with_capacity(rows.len() * 3);
    let mut lights = Vec::with_capacity(rows.len() * 3);
    let mut indices = Vec::with_capacity((rows.len() - 1) * 12);
    for &(v, width) in rows {
        for column in -1..=1 {
            let u = width * column as f32;
            let dz = u.abs() * (0.11 + 0.13 * (7.0 * v).sin())
                + if tree { 0.009 } else { 0.048 } * v * v;
            let light = if tree {
                0.63 + 0.42 * v
            } else {
                0.27 + 0.78 * v.sqrt()
            };
            positions.push([u, v, dz]);
            // Keep Three.js unflipped UVs; foliage_mist.wgsl & inspection.wgsl handle 1.0 - coord.y!
            uvs.push([0.5 + u, v]);
            lights.push(light);
            if v > 0.0 && column > -1 {
                let k = (uvs.len() - 1) as u32;
                indices.extend_from_slice(&[k - 4, k - 3, k, k - 4, k, k - 1]);
            }
        }
    }
    // Exact Three.js BufferGeometry.computeVertexNormals() (area-weighted smooth vertex normals).
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let a = tri[0] as usize;
        let b = tri[1] as usize;
        let c = tri[2] as usize;
        let pa = Vec3::from_array(positions[a]);
        let pb = Vec3::from_array(positions[b]);
        let pc = Vec3::from_array(positions[c]);
        let fn_vec = (pb - pa).cross(pc - pa);
        normals[a] += fn_vec;
        normals[b] += fn_vec;
        normals[c] += fn_vec;
    }
    for n in &mut normals {
        *n = n.normalize_or(Vec3::Z);
    }
    SheetTemplate {
        positions,
        normals,
        uvs,
        lights,
        indices,
    }
}

fn empty_dynamic_mesh() -> Mesh {
    let mut m = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    // Keep one zero-area degenerate triangle so Bevy never warns on 0-vertex mesh extraction.
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0_f32, 0.0, 0.0]; 3]);
    m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0_f32, 1.0, 0.0]; 3]);
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0_f32, 0.0]; 3]);
    m.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.0_f32, 1.0, 1.0, 1.0]; 3]);
    m.insert_attribute(ATTRIBUTE_PLANT_UV, vec![[0.0_f32, 0.0, 1.0, 1.0]; 3]);
    m.insert_indices(Indices::U32(vec![0, 0, 0]));
    m
}

struct DynamicBatchBuf {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    plant_uvs: Vec<[f32; 4]>,
    indices: Vec<u32>,
    count: usize,
    capacity: usize,
    dropped: usize,
}

impl DynamicBatchBuf {
    fn new(capacity: usize, verts_per: usize, idx_per: usize) -> Self {
        Self {
            positions: Vec::with_capacity(capacity * verts_per),
            normals: Vec::with_capacity(capacity * verts_per),
            uvs: Vec::with_capacity(capacity * verts_per),
            colors: Vec::with_capacity(capacity * verts_per),
            plant_uvs: Vec::with_capacity(capacity * verts_per),
            indices: Vec::with_capacity(capacity * idx_per),
            count: 0,
            capacity,
            dropped: 0,
        }
    }

    fn clear(&mut self) {
        self.positions.clear();
        self.normals.clear();
        self.uvs.clear();
        self.colors.clear();
        self.plant_uvs.clear();
        self.indices.clear();
        self.count = 0;
        self.dropped = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_sheet(
        &mut self,
        tmpl: &SheetTemplate,
        p: &Plant,
        w: f32,
        h: f32,
        dy: f32,
        brightness: f32,
        cs: f32,
        sn: f32,
        slope: bool,
        lean: f32,
        x_shift: f32,
        uv_window: [f32; 4],
        debug: bool,
    ) {
        if self.count >= self.capacity {
            self.dropped += 1;
            return;
        }
        self.count += 1;
        let base_v = self.positions.len() as u32;
        let mx = cs * w;
        let mz = sn * w;
        let m00 = mx;
        let m01 = if slope { mx * p.gx - mz * p.gz } else { 0.0 };
        let m02 = -mz;
        let m10 = lean * h;
        let m11 = h;
        let m12 = lean * h * 0.7;
        let m20 = mz;
        let m21 = if slope { mz * p.gx + mx * p.gz } else { 0.0 };
        let m22 = mx;
        let tx = p.x + mx * x_shift;
        let ty = p.y + dy;
        let tz = p.z - mz * x_shift;
        let m_lin = Mat3::from_cols(
            Vec3::new(m00, m01, m02),
            Vec3::new(m10, m11, m12),
            Vec3::new(m20, m21, m22),
        );
        let det = m_lin.determinant();
        let normal_mat = if det.abs() > 1e-8 {
            m_lin.inverse().transpose()
        } else {
            Mat3::IDENTITY
        };

        let shade = brightness * p.light;
        let pr = if debug { 1.0 } else { p.red * shade };
        let pg = if debug { 1.0 } else { p.green * shade };
        let pb = if debug { 1.0 } else { p.blue * shade };

        for i in 0..tmpl.positions.len() {
            let lp = tmpl.positions[i];
            self.positions.push([
                m00 * lp[0] + m10 * lp[1] + m20 * lp[2] + tx,
                m01 * lp[0] + m11 * lp[1] + m21 * lp[2] + ty,
                m02 * lp[0] + m12 * lp[1] + m22 * lp[2] + tz,
            ]);
            let wn = (normal_mat * tmpl.normals[i]).normalize_or(Vec3::Z);
            self.normals.push(wn.to_array());
            self.uvs.push(tmpl.uvs[i]);
            self.plant_uvs.push(uv_window);
            let vl = tmpl.lights[i];
            self.colors.push(if debug {
                [1.0, 1.0, 1.0, 1.0]
            } else {
                [pr * vl, pg * vl, pb * vl, 1.0]
            });
        }
        for &idx in &tmpl.indices {
            self.indices.push(base_v + idx);
        }
    }

    fn push_quad(&mut self, p: &Plant, w: f32, dy: f32, cs: f32, sn: f32) {
        if self.count >= self.capacity {
            self.dropped += 1;
            return;
        }
        self.count += 1;
        let base_v = self.positions.len() as u32;
        let mx = cs * w;
        let mz = sn * w;
        let m01 = mx * p.gx - mz * p.gz;
        let m21 = mz * p.gx + mx * p.gz;
        let corners = [(-0.5_f32, -0.5_f32), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)];
        let corner_uv = [[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for (i, &(lx, lz)) in corners.iter().enumerate() {
            self.positions.push([
                mx * lx + mz * lz + p.x,
                m01 * lx + m21 * lz + p.y + dy,
                -mz * lx + mx * lz + p.z,
            ]);
            self.normals.push([0.0, 1.0, 0.0]);
            self.uvs.push(corner_uv[i]);
            self.colors.push([1.0, 1.0, 1.0, 1.0]);
            self.plant_uvs.push([0.0, 0.0, 1.0, 1.0]);
        }
        self.indices
            .extend_from_slice(&[base_v, base_v + 2, base_v + 1, base_v, base_v + 3, base_v + 2]);
    }

    fn upload_into(&self, mesh: &mut Mesh) {
        if self.count == 0 || self.positions.is_empty() {
            return;
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors.clone());
        mesh.insert_attribute(ATTRIBUTE_PLANT_UV, self.plant_uvs.clone());
        mesh.insert_indices(Indices::U32(self.indices.clone()));
    }
}

fn build_horizon_sphere() -> Mesh {
    let radius = 121.0_f32;
    let segs_u = 96usize;
    let segs_v = 40usize;
    let mut positions = Vec::with_capacity((segs_u + 1) * (segs_v + 1));
    let mut normals = Vec::with_capacity((segs_u + 1) * (segs_v + 1));
    let mut uvs = Vec::with_capacity((segs_u + 1) * (segs_v + 1));
    let mut indices = Vec::with_capacity(segs_u * segs_v * 6);

    for iy in 0..=segs_v {
        let v = iy as f32 / segs_v as f32;
        let phi = v * PI;
        for ix in 0..=segs_u {
            let u = ix as f32 / segs_u as f32;
            let theta = u * 2.0 * PI;
            let nx = -theta.cos() * phi.sin();
            let ny = phi.cos();
            let nz = theta.sin() * phi.sin();
            positions.push([nx * radius, ny * radius, nz * radius]);
            normals.push([-nx, -ny, -nz]);
            uvs.push([u, 1.0 - v]);
        }
    }
    let stride = (segs_u + 1) as u32;
    for iy in 0..segs_v as u32 {
        for ix in 0..segs_u as u32 {
            let a = iy * stride + ix;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    let vcount = positions.len();
    let mut m = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    m.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.0_f32; 4]; vcount]);
    m.insert_attribute(ATTRIBUTE_PLANT_UV, vec![[0.0_f32, 0.0, 1.0, 1.0]; vcount]);
    m.insert_indices(Indices::U32(indices));
    m
}

struct FrustumPlanes {
    planes: [Vec4; 4],
}

impl FrustumPlanes {
    fn from_camera(tf: &GlobalTransform, proj: &Projection, cam: &Camera) -> Option<Self> {
        let proj_mat = match proj {
            Projection::Perspective(p) => {
                if let Some(sub) = cam.sub_camera_view.as_ref() {
                    p.get_clip_from_view_for_sub(sub)
                } else {
                    p.get_clip_from_view()
                }
            }
            _ => return None,
        };
        let vp = proj_mat * tf.to_matrix().inverse();
        let row = |r: usize| Vec4::new(vp.x_axis[r], vp.y_axis[r], vp.z_axis[r], vp.w_axis[r]);
        let r0 = row(0);
        let r1 = row(1);
        let r3 = row(3);
        let norm = |p: Vec4| p / p.xyz().length().max(1e-6);
        Some(Self {
            planes: [norm(r3 + r0), norm(r3 - r0), norm(r3 - r1), norm(r3 + r1)],
        })
    }

    #[inline]
    fn visible(&self, p: &Plant, eye: Vec3, max_dist: f32, canopy: bool) -> Option<f32> {
        let dx = p.x - eye.x;
        let dz = p.z - eye.z;
        let d2 = dx * dx + dz * dz;
        if d2 > max_dist * max_dist {
            return None;
        }
        let dist = d2.sqrt();
        let pad = if canopy { 0.13 * dist } else { 0.0 } + 0.80 * p.w + 0.27;
        let count = if canopy { 2 } else { 4 };
        for i in 0..count {
            let pl = self.planes[i];
            let y = if pl.y > 0.0 { p.y + p.h } else { p.y - 0.17 };
            if pl.x * p.x + pl.z * p.z + pl.y * y + pl.w < -pad {
                return None;
            }
        }
        Some(dist)
    }
}

// ---------------------------------------------------------------------------
// Components & Resources
// ---------------------------------------------------------------------------

#[derive(Component)]
pub struct ForestRoot;

#[derive(Resource, Default, Debug, Clone)]
pub struct ForestStats {
    pub trees: usize,
    pub ground: usize,
    pub draws: usize,
    pub triangles: usize,
    pub dropped: usize,
}

#[derive(Resource)]
struct PendingForestAssets {
    models: [(Species, bool, Handle<Gltf>); 10],
    crowns: Handle<Image>,
    verge: Handle<Image>,
    horizon: Handle<Image>,
    bark_base: Handle<Image>,
    bark_orm: Handle<Image>,
    bark_normal: Handle<Image>,
    initialized: bool,
    samplers_set: bool,
}

struct SpeciesPool {
    near_entities: Vec<Entity>,
    mid_entities: Vec<Entity>,
    near_used: usize,
    mid_used: usize,
    near_prev: usize,
    mid_prev: usize,
    near_tris: usize,
    mid_tris: usize,
    near_stock: Handle<FoliageMaterial>,
    mid_stock: Handle<FoliageMaterial>,
    inspect_clay: Handle<ForestInspectionMaterial>,
    inspect_normals: Handle<ForestInspectionMaterial>,
    inspect_wire: Handle<ForestInspectionMaterial>,
}

#[derive(Resource)]
struct ForestState {
    plots: Vec<Plot>,
    pools: Vec<SpeciesPool>,
    fallen_entities: Vec<Entity>,
    fallen_used: usize,
    fallen_prev: usize,
    fallen_tris: usize,
    canopy_entity: Entity,
    canopy_mesh: Handle<Mesh>,
    canopy_stock: Handle<FoliageMaterial>,
    canopy_clay: Handle<ForestInspectionMaterial>,
    canopy_normals: Handle<ForestInspectionMaterial>,
    canopy_wire: Handle<ForestInspectionMaterial>,
    canopy_buf: DynamicBatchBuf,
    canopy_tmpl: SheetTemplate,
    ferns_entity: Entity,
    ferns_mesh: Handle<Mesh>,
    ferns_stock: Handle<FoliageMaterial>,
    ferns_clay: Handle<ForestInspectionMaterial>,
    ferns_normals: Handle<ForestInspectionMaterial>,
    ferns_wire: Handle<ForestInspectionMaterial>,
    ferns_buf: DynamicBatchBuf,
    ferns_tmpl: SheetTemplate,
    shade_entity: Entity,
    shade_mesh: Handle<Mesh>,
    shade_buf: DynamicBatchBuf,
    horizon_entity: Entity,
    wire_fill_entities: Vec<Entity>,
    foliage_mat_handles: Vec<Handle<FoliageMaterial>>,
    inspect_mat_handles: Vec<Handle<ForestInspectionMaterial>>,
    light_applied: bool,
    last_eye: Vec3,
    last_fwd: Vec3,
    last_car_pos: Vec3,
    last_quality: Option<Quality>,
    last_pass: Option<(ReplayPass, FilmAovMode, bool)>,
}

fn spawn_foliage_pool(
    commands: &mut Commands,
    root: Entity,
    mesh: Handle<Mesh>,
    material: Handle<FoliageMaterial>,
    fill_material: Handle<ForestInspectionMaterial>,
    wire_fill_entities: &mut Vec<Entity>,
    capacity: usize,
) -> Vec<Entity> {
    let mut out = Vec::with_capacity(capacity);
    commands.entity(root).with_children(|parent| {
        for _ in 0..capacity {
            let mut fill_child = Entity::PLACEHOLDER;
            let e = parent
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    Transform::default(),
                    Visibility::Hidden,
                    NotShadowCaster,
                    NoFrustumCulling,
                ))
                .with_children(|p| {
                    fill_child = p
                        .spawn((
                            Mesh3d(mesh.clone()),
                            MeshMaterial3d(fill_material.clone()),
                            Transform::IDENTITY,
                            Visibility::Hidden,
                            NotShadowCaster,
                            NoFrustumCulling,
                        ))
                        .id();
                })
                .id();
            out.push(e);
            wire_fill_entities.push(fill_child);
        }
    });
    out
}

fn plant_transform(p: &Plant, w: f32, h: f32, dy: f32, cs: f32, sn: f32, lean: f32) -> Transform {
    // R_y(a) maps +X to (cos a, 0, -sin a) and +Z to (sin a, 0, cos a), matching forest.ts:49-51.
    // Apply lean in world space to match col1 = (lean*h, h, lean*h*0.7).
    let yaw = sn.atan2(cs);
    let rot_y = Quat::from_rotation_y(yaw);
    let rot = if lean.abs() > 1e-4 {
        Quat::from_rotation_x(lean * 0.7) * Quat::from_rotation_z(-lean) * rot_y
    } else {
        rot_y
    };
    Transform {
        translation: Vec3::new(p.x, p.y + dy, p.z),
        rotation: rot,
        scale: Vec3::new(w, h, w),
    }
}

fn fallen_transform(p: &Plant) -> Transform {
    let col_x = Vec3::new(p.cs * p.w, 0.0, -p.sn * p.w);
    let col_y = Vec3::new(
        -p.sn * p.h,
        -(p.gx * p.sn + p.gz * p.cs) * p.h,
        -p.cs * p.h,
    );
    let sx = col_x.length().max(1e-4);
    let sy = col_y.length().max(1e-4);
    let sz = p.w.max(1e-4);
    // Preserve col_y verbatim so bank-slope pitch -(gx*sn + gz*cs) is never wiped out.
    let uy = col_y / sy;
    let ux_raw = col_x / sx;
    let ux = (ux_raw - uy * ux_raw.dot(uy)).normalize_or(Vec3::X);
    let uz = ux.cross(uy).normalize_or(Vec3::Y);
    Transform {
        translation: Vec3::new(p.x, p.y - 0.002, p.z),
        rotation: Quat::from_mat3(&Mat3::from_cols(ux, uy, uz)),
        scale: Vec3::new(sx, sy, sz),
    }
}

fn species_mode(sp: Species, far: bool) -> (f32, f32, f32, f32) {
    // Returns (foliage_mode, alpha_cutoff, cutout_kind, species_col)
    match (sp, far) {
        (Species::Spruce, false) => (0.0, 0.525, 1.0, 0.0),
        (Species::SpruceDense, false) => (1.0, 0.525, 1.0, 1.0),
        (Species::Spruce, true) => (2.0, 0.525, 1.0, 0.0),
        (Species::SpruceDense, true) => (3.0, 0.525, 1.0, 1.0),
        (Species::Birch, _) => (4.0, 0.525, 1.0, 2.0),
        (Species::Shrub, _) => (5.0, 0.5, 4.0, 0.0),
        (Species::Bracken, _) => (6.0, 0.5, 4.0, 0.0),
    }
}

fn setup_forest(mut commands: Commands, asset_server: Res<AssetServer>) {
    let mut models_vec = Vec::with_capacity(10);
    for sp in Species::ALL {
        models_vec.push((sp, false, asset_server.load::<Gltf>(format!("models/{}.glb", sp.name()))));
        models_vec.push((sp, true, asset_server.load::<Gltf>(format!("models/{}-far.glb", sp.name()))));
    }
    let models: [(Species, bool, Handle<Gltf>); 10] = models_vec.try_into().unwrap();
    commands.insert_resource(PendingForestAssets {
        models,
        crowns: asset_server.load("forest/crowns.webp"),
        verge: asset_server.load("forest/verge.webp"),
        horizon: asset_server.load("forest/horizon.webp"),
        bark_base: asset_server.load("tiles/bark-base.webp"),
        bark_orm: asset_server.load("tiles/bark-orm.webp"),
        bark_normal: asset_server.load("tiles/bark-normal.webp"),
        initialized: false,
        samplers_set: false,
    });
}

fn srgb_to_linear_byte(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_byte(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Generates a full CPU box-filter mipmap chain (gamma-correct for sRGB formats) so
/// `textureSampleBias(..., -0.48)` filters cleanly on foliage/bark/horizon textures.
fn generate_mipmaps(img: &mut Image) {
    if img.texture_descriptor.mip_level_count > 1 {
        return;
    }
    let fmt = img.texture_descriptor.format;
    let is_srgb = matches!(fmt, TextureFormat::Rgba8UnormSrgb);
    if !matches!(fmt, TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgba8Unorm) {
        return;
    }
    let mut w = img.texture_descriptor.size.width;
    let mut h = img.texture_descriptor.size.height;
    if w <= 1 && h <= 1 {
        return;
    }
    let Some(base_data) = img.data.take() else {
        return;
    };
    let expected = (w as usize) * (h as usize) * 4;
    if base_data.len() != expected {
        img.data = Some(base_data);
        return;
    }

    let mut out = base_data;
    let mut prev_offset = 0usize;
    let mut levels = 1u32;

    while w > 1 || h > 1 {
        let nw = (w / 2).max(1);
        let nh = (h / 2).max(1);
        let mut next = vec![0u8; (nw as usize) * (nh as usize) * 4];
        let prev_slice = &out[prev_offset..prev_offset + (w as usize) * (h as usize) * 4];
        for y in 0..nh {
            let sy0 = (y * 2).min(h - 1);
            let sy1 = (y * 2 + 1).min(h - 1);
            for x in 0..nw {
                let sx0 = (x * 2).min(w - 1);
                let sx1 = (x * 2 + 1).min(w - 1);
                let idxs = [
                    ((sy0 * w + sx0) * 4) as usize,
                    ((sy0 * w + sx1) * 4) as usize,
                    ((sy1 * w + sx0) * 4) as usize,
                    ((sy1 * w + sx1) * 4) as usize,
                ];
                let dst = ((y * nw + x) * 4) as usize;
                let mut a_sum = 0.0_f32;
                let mut rgb_sum = [0.0_f32; 3];
                for &idx in &idxs {
                    let a = prev_slice[idx + 3] as f32 / 255.0;
                    a_sum += a;
                    for c in 0..3 {
                        let ch = if is_srgb {
                            srgb_to_linear_byte(prev_slice[idx + c])
                        } else {
                            prev_slice[idx + c] as f32 / 255.0
                        };
                        // Alpha-weight RGB to avoid dark fringes around transparent foliage edges.
                        rgb_sum[c] += ch * a;
                    }
                }
                let inv_w = if a_sum > 1e-4 { 1.0 / a_sum } else { 0.0 };
                let avg_a = a_sum * 0.25;
                for c in 0..3 {
                    let val = if a_sum > 1e-4 {
                        rgb_sum[c] * inv_w
                    } else {
                        0.0
                    };
                    next[dst + c] = if is_srgb {
                        linear_to_srgb_byte(val)
                    } else {
                        (val * 255.0).round().clamp(0.0, 255.0) as u8
                    };
                }
                next[dst + 3] = (avg_a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        prev_offset = out.len();
        out.extend_from_slice(&next);
        w = nw;
        h = nh;
        levels += 1;
    }

    img.texture_descriptor.mip_level_count = levels;
    img.data = Some(out);
}

fn configure_sampler(img: &mut Image, u: ImageAddressMode, v: ImageAddressMode) {
    generate_mipmaps(img);
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: u,
        address_mode_v: v,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
}

#[allow(clippy::too_many_arguments)]
fn finalize_forest(
    mut commands: Commands,
    mut pending: ResMut<PendingForestAssets>,
    gltfs: Res<Assets<Gltf>>,
    gltf_meshes: Res<Assets<GltfMesh>>,
    gltf_materials: Res<Assets<GltfMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut foliage_mats: ResMut<Assets<FoliageMaterial>>,
    mut inspect_mats: ResMut<Assets<ForestInspectionMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    if !pending.samplers_set
        && images.contains(&pending.horizon)
        && images.contains(&pending.crowns)
        && images.contains(&pending.verge)
        && images.contains(&pending.bark_base)
        && images.contains(&pending.bark_normal)
        && images.contains(&pending.bark_orm)
    {
        if let Some(mut img) = images.get_mut(&pending.horizon) {
            configure_sampler(&mut *img, ImageAddressMode::MirrorRepeat, ImageAddressMode::ClampToEdge);
        }
        if let Some(mut img) = images.get_mut(&pending.crowns) {
            configure_sampler(&mut *img, ImageAddressMode::ClampToEdge, ImageAddressMode::ClampToEdge);
        }
        if let Some(mut img) = images.get_mut(&pending.verge) {
            configure_sampler(&mut *img, ImageAddressMode::ClampToEdge, ImageAddressMode::ClampToEdge);
        }
        if let Some(mut img) = images.get_mut(&pending.bark_base) {
            configure_sampler(&mut *img, ImageAddressMode::Repeat, ImageAddressMode::Repeat);
        }
        if let Some(mut img) = images.get_mut(&pending.bark_normal) {
            configure_sampler(&mut *img, ImageAddressMode::Repeat, ImageAddressMode::Repeat);
        }
        if let Some(mut img) = images.get_mut(&pending.bark_orm) {
            configure_sampler(&mut *img, ImageAddressMode::Repeat, ImageAddressMode::Repeat);
        }
        pending.samplers_set = true;
    }

    if pending.initialized {
        return;
    }
    if !pending.models.iter().all(|(_, _, h)| gltfs.contains(h)) {
        return;
    }

    let survey = stage_math::StageSurvey::build();
    let (mist_img, mist_bounds) = stage_math::build_mist_texture(&survey);
    let mist_tex = images.add(mist_img);
    commands.insert_resource(ForestMistData {
        tex: mist_tex.clone(),
        bounds: mist_bounds,
    });
    let plots = plant_forest(&survey);

    let bearing = (survey.point(stage_math::HAIRPIN, 0.0).yaw - 1.19) as f32;
    let bearing_cs = Vec2::new(bearing.cos(), bearing.sin());

    let mut foliage_mat_handles = Vec::new();
    let mut inspect_mat_handles = Vec::new();

    let make_foliage = |mats: &mut Assets<FoliageMaterial>,
                        albedo: Handle<Image>,
                        mode: f32,
                        alpha_cutoff: f32,
                        clip_cabin: f32,
                        is_transparent: bool,
                        depth_write: bool,
                        tint: Vec4| {
        mats.add(FoliageMaterial {
            uniforms: FoliageUniform {
                inv_body: Mat4::IDENTITY,
                mist_bounds,
                sky_color: SKY_LINEAR.extend(1.0),
                mode_params: Vec4::new(mode, alpha_cutoff, clip_cabin, 0.0),
                tint,
            },
            albedo_tex: albedo,
            crowns_tex: pending.crowns.clone(),
            bark_base: pending.bark_base.clone(),
            bark_normal: pending.bark_normal.clone(),
            bark_orm: pending.bark_orm.clone(),
            mist_tex: mist_tex.clone(),
            is_transparent,
            depth_write,
        })
    };

    let make_inspect = |mats: &mut Assets<ForestInspectionMaterial>,
                        cutout_tex: Handle<Image>,
                        alpha_cutoff: f32,
                        mode: f32,
                        cutout_kind: f32,
                        species_col: f32,
                        wireframe: bool,
                        fill_bias: bool| {
        mats.add(ForestInspectionMaterial {
            uniforms: ForestInspectionUniform {
                inv_body: Mat4::IDENTITY,
                mist_bounds,
                sky_color: SKY_LINEAR.extend(if mode < 0.5 || fill_bias { 1.0 } else { 0.0 }),
                bearing_mode: Vec4::new(bearing_cs.x, bearing_cs.y, alpha_cutoff, mode),
                flags: Vec4::new(1.0, 1.0, cutout_kind, species_col),
                albedo_color: Vec4::new(1.0, 1.0, 1.0, 0.0),
                surface_params: Vec4::new(0.78, 0.0, 0.0, 0.0),
            },
            cutout_tex,
            mist_tex: mist_tex.clone(),
            wireframe,
            fill_bias,
        })
    };

    let root = commands
        .spawn((
            ForestRoot,
            Name::new("SS4 • Kestrel plantation"),
            Transform::default(),
            Visibility::Inherited,
        ))
        .id();

    let mut pools = Vec::with_capacity(5);
    let mut wire_fill_entities = Vec::new();
    let mut mipmapped_gltf_imgs: HashSet<AssetId<Image>> = HashSet::new();
    let mut spruce_near_mesh: Option<Mesh> = None;
    let mut spruce_mid_mat: Option<Handle<FoliageMaterial>> = None;
    let mut spruce_mid_fill: Option<Handle<ForestInspectionMaterial>> = None;

    for sp in Species::ALL {
        let near_h = &pending.models[sp as usize * 2].2;
        let far_h = &pending.models[sp as usize * 2 + 1].2;

        let mut extract = |gltf_h: &Handle<Gltf>, far: bool| -> (Mesh, Handle<Image>) {
            let gltf = gltfs.get(gltf_h).unwrap();
            let mut found_mesh = None;
            let mut found_tex = None;
            for gm_h in &gltf.meshes {
                if let Some(gm) = gltf_meshes.get(gm_h)
                    && let Some(prim) = gm.primitives.first()
                {
                    if let Some(m) = meshes.get(&prim.mesh) {
                        found_mesh = Some(m.clone());
                    }
                    if let Some(mat_h) = &prim.material
                        && let Some(mat) = gltf_materials.get(mat_h)
                    {
                        found_tex = mat.base_color_texture.clone();
                    }
                    break;
                }
            }
            let mut mesh = found_mesh.unwrap_or_else(empty_dynamic_mesh);
            fit_geometry(&mut mesh, sp, far);
            let vlen = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .map(|a| a.len())
                .unwrap_or(0);
            if mesh.attribute(Mesh::ATTRIBUTE_NORMAL).is_none() {
                mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0_f32, 1.0, 0.0]; vlen]);
            }
            if mesh.attribute(Mesh::ATTRIBUTE_UV_0).is_none() {
                mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0_f32, 0.0]; vlen]);
            }
            if mesh.attribute(Mesh::ATTRIBUTE_COLOR).is_none() {
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.0_f32, 1.0, 1.0, 1.0]; vlen]);
            }
            if mesh.attribute(ATTRIBUTE_PLANT_UV).is_none() {
                mesh.insert_attribute(ATTRIBUTE_PLANT_UV, vec![[0.0_f32, 0.0, 1.0, 1.0]; vlen]);
            }
            let tex = found_tex.unwrap_or_else(|| pending.crowns.clone());
            if mipmapped_gltf_imgs.insert(tex.id())
                && let Some(mut img) = images.get_mut(&tex)
            {
                configure_sampler(
                    &mut *img,
                    ImageAddressMode::ClampToEdge,
                    ImageAddressMode::ClampToEdge,
                );
            }
            (mesh, tex)
        };

        let (near_mesh, near_tex) = extract(near_h, false);
        let (mid_mesh, mid_tex) = extract(far_h, true);
        let near_tris = near_mesh.indices().map(|i| i.len() / 3).unwrap_or(0);
        let mid_tris = mid_mesh.indices().map(|i| i.len() / 3).unwrap_or(0);

        if sp == Species::Spruce {
            spruce_near_mesh = Some(near_mesh.clone());
        }

        let (nm, na, ck, sc) = species_mode(sp, false);
        let (mm, ma, _, _) = species_mode(sp, true);

        let (near_tint, mid_tint) = match sp {
            Species::Spruce | Species::SpruceDense => (
                Vec4::new(0.50, 0.56, 0.50, 1.0),
                Vec4::new(0.47, 0.53, 0.48, 1.0),
            ),
            Species::Birch => (
                Vec4::new(0.80, 0.72, 0.56, 1.0),
                Vec4::new(0.75, 0.67, 0.52, 1.0),
            ),
            Species::Shrub | Species::Bracken => (
                Vec4::new(0.58, 0.56, 0.44, 1.0),
                Vec4::new(0.54, 0.52, 0.40, 1.0),
            ),
        };
        let near_stock = make_foliage(&mut foliage_mats, near_tex, nm, na, 1.0, false, true, near_tint);
        let mid_stock = make_foliage(&mut foliage_mats, mid_tex, mm, ma, 1.0, false, true, mid_tint);
        foliage_mat_handles.push(near_stock.clone());
        foliage_mat_handles.push(mid_stock.clone());
        if sp == Species::Spruce {
            spruce_mid_mat = Some(mid_stock.clone());
        }

        let inspect_clay = make_inspect(&mut inspect_mats, pending.crowns.clone(), na, 0.0, ck, sc, false, false);
        let inspect_normals = make_inspect(&mut inspect_mats, pending.crowns.clone(), na, 1.0, ck, sc, false, false);
        let inspect_fill = make_inspect(&mut inspect_mats, pending.crowns.clone(), na, 2.0, ck, sc, false, true);
        let inspect_wire = make_inspect(&mut inspect_mats, pending.crowns.clone(), na, 3.0, ck, sc, true, false);
        inspect_mat_handles.extend([
            inspect_clay.clone(),
            inspect_normals.clone(),
            inspect_fill.clone(),
            inspect_wire.clone(),
        ]);
        if sp == Species::Spruce {
            spruce_mid_fill = Some(inspect_fill.clone());
        }

        let near_entities = spawn_foliage_pool(
            &mut commands,
            root,
            meshes.add(near_mesh),
            near_stock.clone(),
            inspect_fill.clone(),
            &mut wire_fill_entities,
            CAP_NEAR,
        );
        let mid_entities = spawn_foliage_pool(
            &mut commands,
            root,
            meshes.add(mid_mesh),
            mid_stock.clone(),
            inspect_fill.clone(),
            &mut wire_fill_entities,
            CAP_MID,
        );

        pools.push(SpeciesPool {
            near_entities,
            mid_entities,
            near_used: 0,
            mid_used: 0,
            near_prev: 0,
            mid_prev: 0,
            near_tris,
            mid_tris,
            near_stock,
            mid_stock,
            inspect_clay,
            inspect_normals,
            inspect_wire,
        });
    }

    let fallen_mesh_raw = spruce_near_mesh
        .as_ref()
        .map(build_windthrow_mesh)
        .unwrap_or_else(empty_dynamic_mesh);
    let fallen_tris = fallen_mesh_raw.indices().map(|i| i.len() / 3).unwrap_or(0);
    let fallen_entities = spawn_foliage_pool(
        &mut commands,
        root,
        meshes.add(fallen_mesh_raw),
        spruce_mid_mat.unwrap(),
        spruce_mid_fill.unwrap(),
        &mut wire_fill_entities,
        CAP_FALLEN,
    );

    let canopy_mesh = meshes.add(empty_dynamic_mesh());
    let canopy_stock = make_foliage(&mut foliage_mats, pending.crowns.clone(), 7.0, 0.44, 1.0, false, true, Vec4::ONE);
    let canopy_clay = make_inspect(&mut inspect_mats, pending.crowns.clone(), 0.44, 0.0, 2.0, 0.0, false, false);
    let canopy_normals = make_inspect(&mut inspect_mats, pending.crowns.clone(), 0.44, 1.0, 2.0, 0.0, false, false);
    let canopy_fill = make_inspect(&mut inspect_mats, pending.crowns.clone(), 0.44, 2.0, 2.0, 0.0, false, true);
    let canopy_wire = make_inspect(&mut inspect_mats, pending.crowns.clone(), 0.44, 3.0, 2.0, 0.0, true, false);
    foliage_mat_handles.push(canopy_stock.clone());
    inspect_mat_handles.extend([
        canopy_clay.clone(),
        canopy_normals.clone(),
        canopy_fill.clone(),
        canopy_wire.clone(),
    ]);

    let ferns_mesh = meshes.add(empty_dynamic_mesh());
    let ferns_stock = make_foliage(&mut foliage_mats, pending.verge.clone(), 8.0, 0.46, 1.0, false, true, Vec4::ONE);
    let ferns_clay = make_inspect(&mut inspect_mats, pending.verge.clone(), 0.46, 0.0, 3.0, 0.0, false, false);
    let ferns_normals = make_inspect(&mut inspect_mats, pending.verge.clone(), 0.46, 1.0, 3.0, 0.0, false, false);
    let ferns_fill = make_inspect(&mut inspect_mats, pending.verge.clone(), 0.46, 2.0, 3.0, 0.0, false, true);
    let ferns_wire = make_inspect(&mut inspect_mats, pending.verge.clone(), 0.46, 3.0, 3.0, 0.0, true, false);
    foliage_mat_handles.push(ferns_stock.clone());
    inspect_mat_handles.extend([
        ferns_clay.clone(),
        ferns_normals.clone(),
        ferns_fill.clone(),
        ferns_wire.clone(),
    ]);

    let shade_mesh = meshes.add(empty_dynamic_mesh());
    let shade_mat = make_foliage(&mut foliage_mats, pending.crowns.clone(), 9.0, 0.0, 0.0, true, false, Vec4::ONE);
    foliage_mat_handles.push(shade_mat.clone());

    let horizon_mesh = meshes.add(build_horizon_sphere());
    let horizon_mat = make_foliage(&mut foliage_mats, pending.horizon.clone(), 10.0, 0.0, 0.0, false, false, Vec4::ONE);
    foliage_mat_handles.push(horizon_mat.clone());

    let canopy_tmpl = sheet_template(true);
    let ferns_tmpl = sheet_template(false);

    let mut canopy_entity = Entity::PLACEHOLDER;
    let mut ferns_entity = Entity::PLACEHOLDER;
    let mut shade_entity = Entity::PLACEHOLDER;
    let mut horizon_entity = Entity::PLACEHOLDER;

    commands.entity(root).with_children(|parent| {
        let mut canopy_fill_child = Entity::PLACEHOLDER;
        canopy_entity = parent
            .spawn((
                Name::new("SS4 • spruce and birch sprays"),
                Mesh3d(canopy_mesh.clone()),
                MeshMaterial3d(canopy_stock.clone()),
                Transform::default(),
                Visibility::Hidden,
                NotShadowCaster,
                NoFrustumCulling,
                RenderLayers::layer(0).with(29),
            ))
            .with_children(|p| {
                canopy_fill_child = p
                    .spawn((
                        Mesh3d(canopy_mesh.clone()),
                        MeshMaterial3d(canopy_fill.clone()),
                        Transform::IDENTITY,
                        Visibility::Hidden,
                        NotShadowCaster,
                        NoFrustumCulling,
                    ))
                    .id();
            })
            .id();
        wire_fill_entities.push(canopy_fill_child);

        let mut ferns_fill_child = Entity::PLACEHOLDER;
        ferns_entity = parent
            .spawn((
                Name::new("SS4 • ground cover"),
                Mesh3d(ferns_mesh.clone()),
                MeshMaterial3d(ferns_stock.clone()),
                Transform::default(),
                Visibility::Hidden,
                NotShadowCaster,
                NoFrustumCulling,
            ))
            .with_children(|p| {
                ferns_fill_child = p
                    .spawn((
                        Mesh3d(ferns_mesh.clone()),
                        MeshMaterial3d(ferns_fill.clone()),
                        Transform::IDENTITY,
                        Visibility::Hidden,
                        NotShadowCaster,
                        NoFrustumCulling,
                    ))
                    .id();
            })
            .id();
        wire_fill_entities.push(ferns_fill_child);
        shade_entity = parent
            .spawn((
                Name::new("SS4 • diffuse root occlusion"),
                Mesh3d(shade_mesh.clone()),
                MeshMaterial3d(shade_mat),
                Transform::default(),
                Visibility::Hidden,
                NotShadowCaster,
                NoFrustumCulling,
            ))
            .id();
        horizon_entity = parent
            .spawn((
                Name::new("SS4 • distant wooded ridges"),
                Mesh3d(horizon_mesh),
                MeshMaterial3d(horizon_mat),
                Transform::default(),
                Visibility::Visible,
                NotShadowCaster,
                NoFrustumCulling,
                RenderLayers::layer(0).with(29),
            ))
            .id();
    });

    pending.initialized = true;

    commands.insert_resource(ForestState {
        plots,
        pools,
        fallen_entities,
        fallen_used: 0,
        fallen_prev: 0,
        fallen_tris,
        canopy_entity,
        canopy_mesh,
        canopy_stock,
        canopy_clay,
        canopy_normals,
        canopy_wire,
        canopy_buf: DynamicBatchBuf::new(CAP_CANOPY, canopy_tmpl.positions.len(), canopy_tmpl.indices.len()),
        canopy_tmpl,
        ferns_entity,
        ferns_mesh,
        ferns_stock,
        ferns_clay,
        ferns_normals,
        ferns_wire,
        ferns_buf: DynamicBatchBuf::new(CAP_FERNS, ferns_tmpl.positions.len(), ferns_tmpl.indices.len()),
        ferns_tmpl,
        shade_entity,
        shade_mesh,
        shade_buf: DynamicBatchBuf::new(CAP_SHADE, 4, 6),
        horizon_entity,
        wire_fill_entities,
        foliage_mat_handles,
        inspect_mat_handles,
        light_applied: false,
        last_eye: Vec3::splat(f32::INFINITY),
        last_fwd: Vec3::Z,
        last_car_pos: Vec3::splat(f32::INFINITY),
        last_quality: None,
        last_pass: None,
    });
}

#[allow(clippy::too_many_arguments)]
fn update_forest(
    mut commands: Commands,
    state: Option<ResMut<ForestState>>,
    baked_light: Option<Res<BakedLight>>,
    car_ov: Option<Res<CarViewOverride>>,
    settings: Res<Settings>,
    rig: Res<CameraRigState>,
    car: Res<CarState>,
    mut stats: ResMut<ForestStats>,
    cam_q: Query<(&GlobalTransform, &Projection, &Camera), With<MainCamera>>,
    mut root_q: Query<&mut Visibility, With<ForestRoot>>,
    mut entity_q: Query<(&mut Transform, &mut Visibility), Without<ForestRoot>>,
    mut foliage_mats: ResMut<Assets<FoliageMaterial>>,
    mut inspect_mats: ResMut<Assets<ForestInspectionMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let Some(mut state_res) = state else {
        return;
    };
    let state = &mut *state_res;

    // Apply baked ss4.bin irradiance to every plant once BakedLight is ready.
    let mut light_just_applied = false;
    if !state.light_applied
        && let Some(baked) = baked_light.as_deref()
    {
        for plot in &mut state.plots {
            for list in [&mut plot.trees, &mut plot.cover, &mut plot.grass] {
                for p in list {
                    let l = baked.plant_light(p.s as f64, p.d as f64).clamp(0.0, 1.0);
                    p.light = if p.h > 4.0 { 0.24 + 0.76 * l } else { l };
                }
            }
        }
        state.light_applied = true;
        light_just_applied = true;
    }

    let active_pass = rig.effective_pass;
    let active_aov = rig.active_film_aov;
    let orbit = active_pass == ReplayPass::Orbit
        || rig.is_orbit
        || car_ov.as_ref().and_then(|o| o.force_studio_orbit) == Some(true);
    let pass_key = (active_pass, active_aov, orbit);
    let was_orbit = state.last_pass.map(|(_, _, o)| o) == Some(true);
    for mut v in &mut root_q {
        *v = if orbit {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
    }
    if orbit {
        state.last_pass = Some(pass_key);
        return;
    }

    // Determine effective inspection mode (Film AOV overrides Game pass when != None).
    // Returns (solid_mode, edge_mode_opt, mist_enabled, use_wire_fill).
    let inspect_spec: Option<(f32, Option<f32>, f32, bool)> = match active_aov {
        FilmAovMode::Albedo => Some((4.0, None, 0.0, false)),
        FilmAovMode::FilmNormals => Some((5.0, None, 0.0, false)),
        FilmAovMode::SelectiveClayBeat4 => Some((6.0, None, 1.0, false)),
        FilmAovMode::SelectiveClayBeat5 => Some((7.0, None, 0.0, false)),
        FilmAovMode::FirstBounce => Some((8.0, None, 1.0, false)),
        FilmAovMode::WireframeLattice => Some((9.0, Some(10.0), 0.0, true)),
        FilmAovMode::None => match active_pass {
            ReplayPass::Clay => Some((0.0, None, 1.0, false)),
            ReplayPass::Normals => Some((1.0, None, 0.0, false)),
            ReplayPass::Wireframe => Some((2.0, Some(3.0), 0.0, true)),
            _ => None,
        },
    };
    let debug = inspect_spec.is_some();

    // Update outsideCabin clip matrix (and active mode / mist flags) on all materials every frame.
    let inv_body = stage_math::body_inverse(&car);
    for h in &state.foliage_mat_handles {
        if let Some(mut m) = foliage_mats.get_mut(h) {
            m.uniforms.inv_body = inv_body;
        }
    }
    for h in &state.inspect_mat_handles {
        if let Some(mut m) = inspect_mats.get_mut(h) {
            m.uniforms.inv_body = inv_body;
            if let Some((solid_mode, edge_mode_opt, mist_en, _)) = inspect_spec {
                m.uniforms.sky_color.w = mist_en;
                m.uniforms.bearing_mode.w = if m.wireframe {
                    edge_mode_opt.unwrap_or(3.0)
                } else {
                    solid_mode
                };
            }
        }
    }

    let car_pos = Vec3::new(car.x as f32, car.y as f32 + 1.24, car.z as f32);
    let car_fwd = Vec3::new(car.yaw.sin() as f32, 0.0, -(car.yaw.cos() as f32));
    let teleported = car_pos.distance_squared(state.last_car_pos) > 20.0 * 20.0;

    // Never cull from a stale studio Orbit camera or mirror camera after a Film/Replay beat cut.
    let (eye, fwd, frustum) = if let Some((tf, proj, cam)) = cam_q.iter().next() {
        let cam_eye = tf.translation();
        if cam_eye.distance_squared(car_pos) > 30.0 * 30.0 || was_orbit || teleported {
            (car_pos, car_fwd, None)
        } else {
            (
                cam_eye,
                tf.forward().as_vec3(),
                FrustumPlanes::from_camera(tf, proj, cam),
            )
        }
    } else {
        (car_pos, car_fwd, None)
    };

    if let Ok((mut htf, mut hv)) = entity_q.get_mut(state.horizon_entity) {
        htf.translation = eye;
        *hv = if debug {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
    }

    let quality = settings.quality;
    let pass_changed = state.last_pass != Some(pass_key);
    let quality_changed = state.last_quality != Some(quality);
    let moved = eye.distance_squared(state.last_eye) > 0.06
        || fwd.dot(state.last_fwd) < 0.9999
        || was_orbit
        || teleported;

    // Swap material component between FoliageMaterial and ForestInspectionMaterial on pass/AOV change.
    if pass_changed {
        let use_wire_fill = inspect_spec.is_some_and(|s| s.3);
        let swap_cutout = |cmds: &mut Commands,
                           e: Entity,
                           stock: &Handle<FoliageMaterial>,
                           clay: &Handle<ForestInspectionMaterial>,
                           normals: &Handle<ForestInspectionMaterial>,
                           wire: &Handle<ForestInspectionMaterial>| {
            match inspect_spec {
                Some((_, Some(_), _, _)) => {
                    cmds.entity(e)
                        .remove::<MeshMaterial3d<FoliageMaterial>>()
                        .insert(MeshMaterial3d(wire.clone()));
                }
                Some((mode, None, _, _)) if (mode - 1.0).abs() < 0.5 || (mode - 5.0).abs() < 0.5 => {
                    cmds.entity(e)
                        .remove::<MeshMaterial3d<FoliageMaterial>>()
                        .insert(MeshMaterial3d(normals.clone()));
                }
                Some(_) => {
                    cmds.entity(e)
                        .remove::<MeshMaterial3d<FoliageMaterial>>()
                        .insert(MeshMaterial3d(clay.clone()));
                }
                None => {
                    cmds.entity(e)
                        .remove::<MeshMaterial3d<ForestInspectionMaterial>>()
                        .insert(MeshMaterial3d(stock.clone()));
                }
            }
        };
        swap_cutout(
            &mut commands,
            state.canopy_entity,
            &state.canopy_stock,
            &state.canopy_clay,
            &state.canopy_normals,
            &state.canopy_wire,
        );
        swap_cutout(
            &mut commands,
            state.ferns_entity,
            &state.ferns_stock,
            &state.ferns_clay,
            &state.ferns_normals,
            &state.ferns_wire,
        );
        for pool in &state.pools {
            for &e in &pool.near_entities {
                swap_cutout(
                    &mut commands,
                    e,
                    &pool.near_stock,
                    &pool.inspect_clay,
                    &pool.inspect_normals,
                    &pool.inspect_wire,
                );
            }
            for &e in &pool.mid_entities {
                swap_cutout(
                    &mut commands,
                    e,
                    &pool.mid_stock,
                    &pool.inspect_clay,
                    &pool.inspect_normals,
                    &pool.inspect_wire,
                );
            }
        }
        let sp = &state.pools[Species::Spruce as usize];
        for &e in &state.fallen_entities {
            swap_cutout(
                &mut commands,
                e,
                &sp.mid_stock,
                &sp.inspect_clay,
                &sp.inspect_normals,
                &sp.inspect_wire,
            );
        }
        // Enable the solid dark depth-pre-fill child pass in Wireframe & WireframeLattice modes.
        let fill_vis = if use_wire_fill {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        for &fe in &state.wire_fill_entities {
            if let Ok((_, mut vis)) = entity_q.get_mut(fe) {
                *vis = fill_vis;
            }
        }
    }

    if !moved && !quality_changed && !pass_changed && !light_just_applied {
        return;
    }

    state.last_eye = eye;
    state.last_fwd = fwd;
    state.last_car_pos = car_pos;
    state.last_quality = Some(quality);
    state.last_pass = Some(pass_key);

    let limits = draw_limits(quality);
    let tree_pad_sq = (limits.trees + 12.0) * (limits.trees + 12.0);
    let fern_pad_sq = (limits.fern + 12.0) * (limits.fern + 12.0);
    let grass_pad_sq = (limits.grass + 12.0) * (limits.grass + 12.0);

    for pool in &mut state.pools {
        pool.near_used = 0;
        pool.mid_used = 0;
    }
    state.fallen_used = 0;
    state.canopy_buf.clear();
    state.ferns_buf.clear();
    state.shade_buf.clear();

    let mut visible_indices = Vec::with_capacity(128);
    for (idx, plot) in state.plots.iter_mut().enumerate() {
        let dx = plot.x - eye.x;
        let dz = plot.z - eye.z;
        plot.range_sq = dx * dx + dz * dz;
        if plot.range_sq < tree_pad_sq {
            visible_indices.push(idx);
        }
    }
    visible_indices.sort_by(|&a, &b| {
        state.plots[a]
            .range_sq
            .partial_cmp(&state.plots[b].range_sq)
            .unwrap()
    });

    let dist_check = |p: &Plant, max_dist: f32, canopy: bool| -> Option<f32> {
        if let Some(ref f) = frustum {
            f.visible(p, eye, max_dist, canopy)
        } else {
            let d2 = (p.x - eye.x).powi(2) + (p.z - eye.z).powi(2);
            if d2 <= max_dist * max_dist {
                Some(d2.sqrt())
            } else {
                None
            }
        }
    };

    let mut dropped_meshes = 0usize;

    let ForestState {
        ref plots,
        ref mut pools,
        ref fallen_entities,
        ref mut fallen_used,
        ref mut fallen_prev,
        fallen_tris,
        canopy_entity,
        ref canopy_mesh,
        ref mut canopy_buf,
        ref canopy_tmpl,
        ferns_entity,
        ref ferns_mesh,
        ref mut ferns_buf,
        ref ferns_tmpl,
        shade_entity,
        ref shade_mesh,
        ref mut shade_buf,
        ..
    } = *state;

    let mut emit_card = |p: &Plant, distance: f32, limit: f32, fern: bool| {
        let v = p.variation;
        let fade = 1.0 - smoothstep_f32(limit * (0.60 + 0.2 * v), limit, distance);
        let h = p.h * fade;
        let id = if (p.d.abs() - 4.13).abs() < 0.23 && v < 0.42 {
            1
        } else {
            (6.0 * v).floor() as usize
        };
        let (u, t, du, dv) = if fern {
            (0.0_f32, 0.0_f32, 1.0_f32, 0.50_f32)
        } else {
            (
                (id % 3) as f32 / 3.0,
                if id < 3 { 0.75 } else { 0.50 },
                1.0 / 3.0,
                0.25,
            )
        };
        let w = if fern {
            p.w
        } else if id == 1 {
            p.w * 0.67
        } else {
            p.w
        };
        let y = if fern {
            -0.075 - h * 0.25
        } else {
            -0.031 - (p.h * 0.13).min(0.066)
        };
        if h <= -y {
            return;
        }
        for i in 0..2 {
            let flip = if (i == 0) == (v > 0.5) { -1.0_f32 } else { 1.0 };
            let (cs, sn) = if i == 0 { (p.cs, p.sn) } else { (p.sn, -p.cs) };
            let uv_win = [u + if flip < 0.0 { du } else { 0.0 }, t, flip * du, dv];
            ferns_buf.push_sheet(
                ferns_tmpl,
                p,
                if i == 0 { w } else { w * 0.87 },
                if i == 0 { h } else { h * 0.84 },
                y,
                if fern { 0.83 } else { 1.0 },
                cs,
                sn,
                true,
                0.0,
                0.0,
                uv_win,
                debug,
            );
        }
    };

    for idx in visible_indices {
        let plot = &plots[idx];
        for p in &plot.trees {
            let Some(distance) = dist_check(p, limits.trees, true) else {
                continue;
            };
            let a = p.d.abs();
            let v = p.variation;
            let sapling = p.h < 4.12 && a < 10.6;
            if sapling && distance > limits.fern {
                continue;
            }
            let jitter = 0.88 + 0.22 * v;
            let lean = (v - 0.5) * 0.049;
            let sp = match p.kind {
                PlantKind::Species(s) => s,
                _ => continue,
            };
            let col = match sp {
                Species::Spruce => 0,
                Species::SpruceDense => 1,
                _ => 2,
            };
            let count = if a <= 19.0 { 2 } else { 1 };
            let end = limits.model * jitter * if sapling { 0.64 } else { 1.0 };
            let bare = match col {
                2 => 0.26,
                0 => 0.16,
                _ => 0.08,
            };
            let stem = if a <= 19.0 {
                bare * (1.0 - smoothstep_f32(end * 0.57, end * 0.88, distance))
            } else {
                0.0
            };
            let gain = match col {
                2 => 0.53,
                0 => 0.88,
                _ => 1.06,
            };
            for i in 0..count {
                let flip = if (i == 0) == (v > 0.5) { -1.0_f32 } else { 1.0 };
                let (cs, sn) = if i == 0 { (p.cs, p.sn) } else { (p.sn, -p.cs) };
                let uv_win = [
                    (col as f32 + if flip < 0.0 { 1.0 } else { 0.0 }) / 3.0,
                    stem,
                    flip / 3.0,
                    1.0,
                ];
                canopy_buf.push_sheet(
                    canopy_tmpl,
                    p,
                    if i == 0 { p.w } else { p.w * 0.9 },
                    if i == 0 { p.h } else { p.h * 0.94 },
                    -0.12,
                    gain,
                    cs,
                    sn,
                    false,
                    lean,
                    if col == 2 { 0.045 * flip } else { 0.0 },
                    uv_win,
                    debug,
                );
            }
            if a <= 19.0 {
                if distance < end {
                    let close = if sp == Species::Birch {
                        limits.close * 1.77
                    } else {
                        limits.close
                    };
                    let full = distance < close * jitter && (!sapling || distance < 11.0);
                    let taper = 1.0 - 0.49 * smoothstep_f32(0.73 * end, end, distance);
                    let pool = &mut pools[sp as usize];
                    let (list, used) = if full {
                        (&pool.near_entities, &mut pool.near_used)
                    } else {
                        (&pool.mid_entities, &mut pool.mid_used)
                    };
                    if *used < list.len() {
                        if let Ok((mut tf, mut vis)) = entity_q.get_mut(list[*used]) {
                            *tf = plant_transform(p, p.w * taper, p.h, -0.13, p.cs, p.sn, lean);
                            *vis = Visibility::Visible;
                        }
                        *used += 1;
                    } else {
                        dropped_meshes += 1;
                    }
                }
                if !debug && distance < limits.shade && a < 10.6 {
                    shade_buf.push_quad(
                        p,
                        if sapling { 0.76 } else { 1.45 + 0.63 * v },
                        0.029,
                        p.cs,
                        p.sn,
                    );
                }
            }
        }

        if plot.range_sq > fern_pad_sq {
            continue;
        }
        for p in &plot.cover {
            let is_fern = p.kind == PlantKind::Fern;
            let is_limb = p.kind == PlantKind::Limb;
            let max_d = if is_fern { limits.fern } else { limits.brush };
            let Some(dist) = dist_check(p, max_d, false) else {
                continue;
            };
            if is_fern {
                emit_card(p, dist, limits.fern, true);
            } else if is_limb {
                if *fallen_used < fallen_entities.len() {
                    if let Ok((mut tf, mut vis)) =
                        entity_q.get_mut(fallen_entities[*fallen_used])
                    {
                        *tf = fallen_transform(p);
                        *vis = Visibility::Visible;
                    }
                    *fallen_used += 1;
                } else {
                    dropped_meshes += 1;
                }
            } else if let PlantKind::Species(sp) = p.kind {
                let v = p.variation;
                let full = dist < limits.close * (0.52 + 0.21 * v);
                let shrink =
                    1.0 - smoothstep_f32(limits.brush * (0.69 + 0.18 * v), limits.brush, dist);
                let pool = &mut pools[sp as usize];
                let (list, used) = if full {
                    (&pool.near_entities, &mut pool.near_used)
                } else {
                    (&pool.mid_entities, &mut pool.mid_used)
                };
                if *used < list.len() {
                    if let Ok((mut tf, mut vis)) = entity_q.get_mut(list[*used]) {
                        *tf =
                            plant_transform(p, p.w, p.h * shrink.max(0.01), -0.105, p.cs, p.sn, 0.0);
                        *vis = Visibility::Visible;
                    }
                    *used += 1;
                } else {
                    dropped_meshes += 1;
                }
            }
            if !debug && dist < limits.shade && !is_limb {
                shade_buf.push_quad(p, p.w * 0.87, 0.019, p.cs, p.sn);
            }
        }

        if plot.range_sq > grass_pad_sq {
            continue;
        }
        for p in &plot.grass {
            if let Some(dist) = dist_check(p, limits.grass, false) {
                emit_card(p, dist, limits.grass, false);
            }
        }
    }

    let mut draws = 0usize;
    let mut triangles = 0usize;
    for pool in pools.iter_mut() {
        let near_end = pool.near_prev.min(pool.near_entities.len());
        if pool.near_used < near_end {
            for &e in &pool.near_entities[pool.near_used..near_end] {
                if let Ok((_, mut vis)) = entity_q.get_mut(e) {
                    *vis = Visibility::Hidden;
                }
            }
        }
        let mid_end = pool.mid_prev.min(pool.mid_entities.len());
        if pool.mid_used < mid_end {
            for &e in &pool.mid_entities[pool.mid_used..mid_end] {
                if let Ok((_, mut vis)) = entity_q.get_mut(e) {
                    *vis = Visibility::Hidden;
                }
            }
        }
        pool.near_prev = pool.near_used;
        pool.mid_prev = pool.mid_used;
        if pool.near_used > 0 {
            draws += 1;
            triangles += pool.near_tris * pool.near_used;
        }
        if pool.mid_used > 0 {
            draws += 1;
            triangles += pool.mid_tris * pool.mid_used;
        }
    }
    let fallen_end = (*fallen_prev).min(fallen_entities.len());
    if *fallen_used < fallen_end {
        for &e in &fallen_entities[*fallen_used..fallen_end] {
            if let Ok((_, mut vis)) = entity_q.get_mut(e) {
                *vis = Visibility::Hidden;
            }
        }
    }
    *fallen_prev = *fallen_used;
    if *fallen_used > 0 {
        draws += 1;
        triangles += fallen_tris * *fallen_used;
    }

    if let Some(mut m) = meshes.get_mut(canopy_mesh) {
        canopy_buf.upload_into(&mut *m);
    }
    if let Ok((_, mut vis)) = entity_q.get_mut(canopy_entity) {
        *vis = if canopy_buf.count > 0 {
            draws += 1;
            triangles += canopy_buf.indices.len() / 3;
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }

    if let Some(mut m) = meshes.get_mut(ferns_mesh) {
        ferns_buf.upload_into(&mut *m);
    }
    if let Ok((_, mut vis)) = entity_q.get_mut(ferns_entity) {
        *vis = if ferns_buf.count > 0 {
            draws += 1;
            triangles += ferns_buf.indices.len() / 3;
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }

    if let Some(mut m) = meshes.get_mut(shade_mesh) {
        shade_buf.upload_into(&mut *m);
    }
    if let Ok((_, mut vis)) = entity_q.get_mut(shade_entity) {
        *vis = if !debug && shade_buf.count > 0 {
            draws += 1;
            triangles += shade_buf.count * 2;
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }

    stats.trees = canopy_buf.count;
    stats.ground = ferns_buf.count;
    stats.draws = draws;
    stats.triangles = triangles;
    stats.dropped =
        dropped_meshes + canopy_buf.dropped + ferns_buf.dropped + shade_buf.dropped;
}

pub struct ForestPlugin;

impl Plugin for ForestPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            MaterialPlugin::<FoliageMaterial>::default(),
            MaterialPlugin::<ForestInspectionMaterial>::default(),
        ))
        .init_resource::<ForestStats>()
        .add_systems(Startup, setup_forest)
        .add_systems(Update, (finalize_forest, update_forest).chain());
    }
}
