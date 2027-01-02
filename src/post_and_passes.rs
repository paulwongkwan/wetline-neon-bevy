//! `WetOptics` 4-pass HDR post-process (bloom, scatter, veil, grade, vignette, AgX),
//! height-based `forestMist` fog, camera/lighting rig, `FoliageMistMaterial`,
//! and `clay` / `normals` / two-pass `wireframe` / `road` / `orbit` inspection pass overrides.
//! Reference: `reference/game/src/view/{wet-optics,mist,inspection,view}.ts`

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::{NoFrustumCulling, RenderLayers};
use bevy::camera::{
    Camera3dDepthTextureUsage, CameraProjection, CameraUpdateSystems, ClearColorConfig, Hdr,
    SubCameraView,
};
use bevy::core_pipeline::prepass::{DepthPrepass, ViewPrepassTextures};
use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy::core_pipeline::tonemapping::{tonemapping, DebandDither, Tonemapping};
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::light::{GeneratedEnvironmentMapLight, GlobalAmbientLight};
use bevy::material::AlphaMode;
use bevy::mesh::{MeshVertexAttribute, MeshVertexBufferLayoutRef};
use bevy::pbr::{
    Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin, ScreenSpaceTransmission,
    ScreenSpaceTransmissionQuality,
};
use bevy::post_process::motion_blur::{motion_blur, MotionBlur};
use bevy::prelude::*;
use bevy::render::extract_component::{
    ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
    UniformComponentPlugin,
};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{
    sampler, texture_2d, texture_2d_multisampled, uniform_buffer,
};
use bevy::render::render_resource::{
    AddressMode, AsBindGroup, BindGroupEntries, BindGroupLayoutDescriptor,
    BindGroupLayoutEntries, CachedPipelineState, CachedRenderPipelineId, ColorTargetState,
    ColorWrites, DepthBiasState, Extent3d, FilterMode, FragmentState, LoadOp, MipmapFilterMode,
    Operations, PipelineCache, PolygonMode, PrimitiveState, RenderPassColorAttachment,
    RenderPassDescriptor, RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor,
    ShaderStages, ShaderType, SpecializedMeshPipelineError, StoreOp, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureViewDescriptor,
    TextureViewDimension, UniformBuffer, VertexFormat, VertexState,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::texture::{CachedTexture, GpuImage, TextureCache};
use bevy::render::view::{ExtractedView, Msaa, ViewDepthStencilTexture, ViewTarget};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::{Shader, ShaderRef};
use bevy::transform::TransformSystems;
use half::f16;

use crate::baked_light::BakedLight;
use crate::stage::Stage;
use crate::types::{
    CameraView, CaptureConfig, CarState, FilmConfig, GameMode, ParentMenu, Quality, ReplayPass,
    SessionState, Settings, STAGE_MAX_S, STAGE_MIN_S,
};

// ---------------------------------------------------------------------------
// Linear color constants matching Three.js 0.188 (ColorManagement.enabled)
// ---------------------------------------------------------------------------

/// `new T.Color(0xb2c0c2)` in linear sRGB.
pub const SKY_LINEAR: Vec3 = Vec3::new(0.4452012, 0.5271151, 0.5394795);
/// `new T.Color(0x121a22)` in linear sRGB.
pub const STUDIO_LINEAR: Vec3 = Vec3::new(0.0060488, 0.0103298, 0.0159963);
/// C++ `film_card.hpp:123` sky-miss normal fill `{0.015, 0.022, 0.024}`.
pub const FILM_NORMALS_SKY_LINEAR: Vec3 = Vec3::new(0.015, 0.022, 0.024);
/// C++ `film.cpp:68` Beat 6a REBUILD dark lattice background `{0.004, 0.009, 0.013}`.
pub const FILM_LATTICE_BG_LINEAR: Vec3 = Vec3::new(0.004, 0.009, 0.013);
/// Three.js `renderer.toneMappingExposure = 1.36`.
pub const TONE_MAPPING_EXPOSURE: f32 = 1.36;

/// Multi-pass Film AOV mode driven by `src/film.rs` via [`FilmRenderOverride`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FilmAovMode {
    #[default]
    None,
    /// Unfogged diffuse albedo (Beat 2-3 Band 1).
    Albedo,
    /// Exact C++ `path.cu` pastel teal/periwinkle normals w/ sky `(0.015, 0.022, 0.024)` (Beat 2-3 Band 2).
    FilmNormals,
    /// Beat 4 / Beat 6a selective clay (`r.pass = 3`: uniform neutral 0.35 clay).
    SelectiveClayBeat4,
    /// Beat 5 selective clay (`r.pass = 2`: preserves ACCENT/LED/orange-teal contact patches & dark floor).
    SelectiveClayBeat5,
    /// Raw direct lighting / first-bounce look (Beat 2-3 Band 0).
    FirstBounce,
    /// Beat 6a `REBUILD` wireframe lattice.
    WireframeLattice,
}

/// Shared contract resource set by `src/film.rs` to control AOV overrides, linear HDR
/// pass-through to `film_compositor.wgsl`, weather/windscreen hiding, and GPU `MotionBlur`.
#[derive(Resource, Default, Clone, Debug)]
pub struct FilmRenderOverride {
    pub aov_mode: FilmAovMode,
    /// When true in `GameMode::Film`, `WetOptics` skips bloom & AgX and outputs raw scene-linear HDR.
    pub bypass_wet_optics_tonemap: bool,
    /// Hides the windscreen glass, droplets, cracks, and wiper blade on macro/exterior/studio Film shots.
    pub hide_windscreen_and_wiper: bool,
    /// Hides the 3D airborne `RainVolume` streaks on Film shots where precipitation is excluded.
    pub hide_rain_volume: bool,
    /// `> 0.0` enables Bevy GPU `MotionBlur` on `MainCamera` in live Film mode
    /// (accepts either shutter duration in seconds e.g. `1/115`, `1/75` or shutter angle `0.05..=1.0`).
    pub live_motion_blur_shutter: f32,
}

/// Compute exact Three.js `view.ts:35-36, 141-150` `pixelBudget` & `detailScale` render size.
pub fn compute_quality_render_size(
    logical_w: f32,
    logical_h: f32,
    scale_factor: f32,
    quality: Quality,
) -> UVec2 {
    let width = logical_w.max(1.0);
    let height = logical_h.max(1.0);
    let (budget, detail) = match quality {
        Quality::Low => (960.0_f32, 0.72_f32),
        Quality::Medium => (1440.0_f32, 0.90_f32),
        Quality::High => (1920.0_f32, 1.0_f32),
    };
    let ratio = (budget / width)
        .min(budget * 0.625 / height)
        .min(scale_factor.max(1.0) * detail);
    UVec2::new(
        (width * ratio).round().max(1.0) as u32,
        (height * ratio).round().max(1.0) as u32,
    )
}

/// Custom vertex attribute for folded foliage sheet atlas UV windows (`@location(4)` in `foliage_mist.wgsl`,
/// `@location(3)` in `inspection.wgsl`). Matches `forest.rs::ATTRIBUTE_PLANT_UV` ID `988540917`.
pub const ATTRIBUTE_PLANT_UV: MeshVertexAttribute =
    MeshVertexAttribute::new("PlantUV", 988540917, VertexFormat::Float32x4);

// ---------------------------------------------------------------------------
// Public markers & shared resources for downstream modules
// ---------------------------------------------------------------------------

/// SystemSet for startup initialization of `MistResources`, `MainCamera`, and `InspectionMaterial`.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct RenderingRigSetup;

/// SystemSet in `PostUpdate` for camera rig updates, guaranteed to run before
/// `TransformSystems::Propagate` and `CameraUpdateSystems`.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct CameraRigUpdate;

/// Shared main-world / render-world pipeline readiness tracker so deterministic capture
/// (`src/capture.rs`) and film export (`src/film.rs`) never snap before async WGSL/WESL
/// pipelines finish compiling.
#[derive(Resource, Clone, Default)]
pub struct RenderReadiness {
    pending_pipelines: Arc<AtomicUsize>,
    ready_pipelines: Arc<AtomicUsize>,
    wet_optics_ready: Arc<AtomicBool>,
    settled_render_frames: Arc<AtomicUsize>,
}

impl RenderReadiness {
    pub fn pending_pipelines(&self) -> usize {
        self.pending_pipelines.load(Ordering::Acquire)
    }

    pub fn ready_pipelines(&self) -> usize {
        self.ready_pipelines.load(Ordering::Acquire)
    }

    pub fn wet_optics_ready(&self) -> bool {
        self.wet_optics_ready.load(Ordering::Acquire)
    }

    /// True once all queued render/compute pipelines (including `WetOptics`) have compiled
    /// and at least 3 full GPU frames have rendered cleanly with zero pending pipelines.
    pub fn is_ready(&self) -> bool {
        self.wet_optics_ready()
            && self.pending_pipelines() == 0
            && self.ready_pipelines() > 0
            && self.settled_render_frames.load(Ordering::Acquire) >= 3
    }
}

/// Marker on the primary 3D camera entity.
#[derive(Component)]
pub struct MainCamera;

/// Marker on the primary directional key light (`[-4, 8, -2]`).
#[derive(Component)]
pub struct KeyLight;

/// Marker on the upward sky/ground bounce directional fill approximating Three.js HemisphereLight.
#[derive(Component)]
pub struct BounceLight;

/// Entities tagged with `WorldOnly` are hidden in `ReplayPass::Orbit` (studio chassis inspection).
#[derive(Component)]
pub struct WorldOnly;

/// Optical weather layers (droplet lens stamps, mask plate, cracks, rain streaks, tyre spray)
/// hidden during `Clay`, `Normals`, and `Wireframe` inspection passes (`inspection.ts::hideWeather`).
#[derive(Component)]
pub struct HideOnInspection;

/// Optional inspection metadata for foliage/cutout meshes so their alpha masks and cabin clip
/// survive `Clay`, `Normals`, and `Wireframe` passes.
#[derive(Component, Clone, Debug)]
pub struct InspectionTarget {
    /// 0=opaque, 1=crown-projected 3D tree, 2=tree sheet, 3=verge sheet, 4=cabin-clipped solid
    pub cutout_kind: f32,
    /// 0=spruce, 1=spruce-dense, 2=birch
    pub species_col: f32,
    pub clip_cabin: bool,
    pub alpha_cutoff: f32,
    pub cutout_tex: Option<Handle<Image>>,
}

impl Default for InspectionTarget {
    fn default() -> Self {
        Self {
            cutout_kind: 0.0,
            species_col: 0.0,
            clip_cabin: false,
            alpha_cutoff: 0.5,
            cutout_tex: None,
        }
    }
}

/// Shared 4 m world-space height & valley mist lookup table (`mist.ts::referenceLevel`).
#[derive(Resource, Clone)]
pub struct MistResources {
    pub image: Handle<Image>,
    /// `(x0, z0, 1.0 / (w * step), 1.0 / (h * step))`
    pub bounds: Vec4,
    pub sky_linear: Vec3,
    pub studio_linear: Vec3,
    pub enabled: f32,
    pub white_fallback: Handle<Image>,
}

/// Shared toggle/hook for delicate translucent wireframe edges drawn over shaded PBR studio
/// meshes during Film Beats 2–3 (`f0442.jpg`). `src/film.rs` may set `override_enabled` directly;
/// when `None`, it automatically activates during `GameMode::Film` frames `391..=690` in Orbit.
#[derive(Resource, Clone, Copy, Debug)]
pub struct StudioWireframeOverlay {
    pub override_enabled: Option<bool>,
    pub color: Vec4,
}

impl Default for StudioWireframeOverlay {
    fn default() -> Self {
        Self {
            override_enabled: None,
            // Subtle muted slate wireframe matching reference/game/screens/film/f0442.jpg.
            color: Vec4::new(0.32, 0.37, 0.41, 0.16),
        }
    }
}

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct StudioWireUniform {
    pub color: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct StudioWireMaterial {
    #[uniform(0)]
    pub uniforms: StudioWireUniform,
}

impl Material for StudioWireMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/studio_wire.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/studio_wire.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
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
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout
            .0
            .get_layout(&[Mesh::ATTRIBUTE_POSITION.at_shader_location(0)])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        descriptor.primitive.polygon_mode = PolygonMode::Line;
        if let Some(ds) = descriptor.depth_stencil.as_mut() {
            ds.depth_write_enabled = Some(false);
            ds.bias = DepthBiasState {
                constant: 2,
                slope_scale: 1.0,
                clamp: 0.0,
            };
        }
        Ok(())
    }
}

#[derive(Component)]
struct StudioWireClone;

#[derive(Resource, Default)]
struct StudioWireManager {
    active: bool,
    material: Option<Handle<StudioWireMaterial>>,
    attached_parents: HashMap<Entity, Entity>,
}

fn manage_studio_wireframe_overlay(
    mut commands: Commands,
    mode: Res<State<GameMode>>,
    film_cfg: Option<Res<FilmConfig>>,
    rig: Res<CameraRigState>,
    overlay: Res<StudioWireframeOverlay>,
    mut mgr: ResMut<StudioWireManager>,
    mut wire_mats: ResMut<Assets<StudioWireMaterial>>,
    candidates: Query<
        (Entity, &Mesh3d, Option<&Name>),
        (
            With<MeshMaterial3d<StandardMaterial>>,
            Without<StudioWireClone>,
            Without<WireframeEdgeClone>,
            Without<WorldOnly>,
            Without<HideOnInspection>,
        ),
    >,
) {
    let auto_on = *mode.get() == GameMode::Film
        && rig.is_orbit
        && film_cfg
            .as_deref()
            .is_some_and(|fc| (391..=690).contains(&fc.current_frame));
    let desired = overlay.override_enabled.unwrap_or(auto_on);

    if !desired {
        if mgr.active || !mgr.attached_parents.is_empty() {
            for (_, clone) in mgr.attached_parents.drain() {
                if let Ok(mut ec) = commands.get_entity(clone) {
                    ec.despawn();
                }
            }
            mgr.active = false;
        }
        return;
    }

    let mat_h = match &mgr.material {
        Some(h) => {
            if let Some(mut m) = wire_mats.get_mut(h) {
                m.uniforms.color = overlay.color;
            }
            h.clone()
        }
        None => {
            let h = wire_mats.add(StudioWireMaterial {
                uniforms: StudioWireUniform {
                    color: overlay.color,
                },
            });
            mgr.material = Some(h.clone());
            h
        }
    };

    mgr.active = true;
    for (entity, mesh, name) in &candidates {
        if mgr.attached_parents.contains_key(&entity) {
            continue;
        }
        if let Some(n) = name
            && matches!(n.as_str(), "Inspection floor" | "Studio cyclorama")
        {
            continue;
        }
        let clone = commands
            .spawn((
                StudioWireClone,
                Mesh3d(mesh.0.clone()),
                MeshMaterial3d(mat_h.clone()),
                Transform::IDENTITY,
                NoFrustumCulling,
            ))
            .id();
        commands.entity(entity).add_child(clone);
        mgr.attached_parents.insert(entity, clone);
    }
}

/// Live camera & vehicle body rig state shared with `pavement.rs`, `windscreen.rs`, `forest.rs`, `car.rs`.
#[derive(Resource, Clone)]
pub struct CameraRigState {
    pub active_shot: String,
    pub fov_h: f32,
    pub fov_y_rad: f32,
    pub aspect: f32,
    pub width: u32,
    pub height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub body_matrix: Mat4,
    pub inv_body_matrix: Mat4,
    pub active_camera_transform: Transform,
    pub active_camera_proj: Mat4,
    pub effective_pass: ReplayPass,
    pub active_film_aov: FilmAovMode,
    pub is_title_shot: bool,
    pub is_orbit: bool,
    pub is_diagnostics: bool,
    /// `stage.point(stage.hairpin).yaw - 1.19` for film-survey normal rotation.
    pub survey_bearing: f32,
}

impl Default for CameraRigState {
    fn default() -> Self {
        Self {
            active_shot: "title".to_string(),
            fov_h: 64.0,
            fov_y_rad: 0.7,
            aspect: 16.0 / 9.0,
            width: 1280,
            height: 720,
            render_width: 1152,
            render_height: 648,
            body_matrix: Mat4::IDENTITY,
            inv_body_matrix: Mat4::IDENTITY,
            active_camera_transform: Transform::IDENTITY,
            active_camera_proj: Mat4::IDENTITY,
            effective_pass: ReplayPass::Regular,
            active_film_aov: FilmAovMode::None,
            is_title_shot: true,
            is_orbit: false,
            is_diagnostics: false,
            survey_bearing: -1.51,
        }
    }
}

/// Compute horizontal-to-vertical FOV in radians matching `view.ts` line 183:
/// `2 * atan(tan(fov_h / 2) / min(aspect, 16/9))`
pub fn horizontal_to_vertical_fov_rad(fov_h_deg: f32, aspect: f32) -> f32 {
    let eff_aspect = aspect.max(0.1).min(16.0 / 9.0);
    2.0 * ((fov_h_deg.to_radians() * 0.5).tan() / eff_aspect).atan()
}

/// Compute the vehicle `body` world transform (`view.ts` lines 155-156):
/// `position = orbit ? (0,0,0) : (s.x, s.y, s.z)`, `rotation = Euler(YXZ: pitch, orbit ? 0 : -yaw, roll)`
pub fn car_body_transform(s: &CarState, orbit: bool) -> Transform {
    let pos = if orbit {
        Vec3::ZERO
    } else {
        Vec3::new(s.x as f32, s.y as f32, s.z as f32)
    };
    let yaw = if orbit { 0.0 } else { -s.yaw as f32 };
    let rot = Quat::from_euler(EulerRot::YXZ, yaw, s.pitch as f32, s.roll as f32);
    Transform::from_translation(pos).with_rotation(rot)
}

// ---------------------------------------------------------------------------
// FoliageMistMaterial (`assets/shaders/foliage_mist.wgsl`)
// ---------------------------------------------------------------------------

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct FoliageMistUniform {
    pub inv_body: Mat4,
    pub mist_bounds: Vec4,
    pub sky_color: Vec4,
    /// `(mode [0..11], alpha_cutoff, clip_cabin [0|1], 0.0)`
    pub mode_params: Vec4,
    pub tint: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct FoliageMistMaterial {
    #[uniform(0)]
    pub uniforms: FoliageMistUniform,
    #[texture(1)]
    #[sampler(9)]
    pub albedo_tex: Handle<Image>,
    #[texture(2)]
    pub crowns_tex: Handle<Image>,
    #[texture(3)]
    #[sampler(8)]
    pub bark_base: Handle<Image>,
    #[texture(4)]
    pub bark_normal: Handle<Image>,
    #[texture(5)]
    pub bark_orm: Handle<Image>,
    #[texture(6)]
    #[sampler(7)]
    pub mist_tex: Handle<Image>,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub depth_write: bool,
}

impl Material for FoliageMistMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/foliage_mist.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/foliage_mist.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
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
        _key: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let has_color = layout.0.contains(Mesh::ATTRIBUTE_COLOR);
        let has_plant_uv = layout.0.contains(ATTRIBUTE_PLANT_UV);
        let mut attrs = vec![
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        ];
        if has_color && has_plant_uv {
            attrs.push(Mesh::ATTRIBUTE_COLOR.at_shader_location(3));
            attrs.push(ATTRIBUTE_PLANT_UV.at_shader_location(4));
            descriptor.vertex.entry_point = Some("vertex".into());
        } else if has_color {
            attrs.push(Mesh::ATTRIBUTE_COLOR.at_shader_location(3));
            descriptor.vertex.entry_point = Some("vertex_colored".into());
        } else {
            descriptor.vertex.entry_point = Some("vertex_simple".into());
        }
        let vertex_layout = layout.0.get_layout(&attrs)?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// InspectionMaterial (`assets/shaders/inspection.wgsl`)
// ---------------------------------------------------------------------------

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct InspectionUniform {
    pub inv_body: Mat4,
    pub mist_bounds: Vec4,
    pub sky_color: Vec4,
    /// `(cos(bearing), sin(bearing), alpha_cutoff, mode [0..10])`
    pub bearing_mode: Vec4,
    /// `(is_cutout, clip_cabin, cutout_kind, species_col)`
    pub flags: Vec4,
    /// `(base_albedo_linear.rgb, has_albedo_tex [0|1])`
    pub albedo_color: Vec4,
    /// `(roughness, metallic, emissive_boost, material_class [0..7])`
    pub surface_params: Vec4,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct InspectionMaterialKey {
    pub wireframe_edges: bool,
    /// Bitmask of source mesh vertex attributes so distinct `MeshVertexBufferLayout`s
    /// never collide inside Bevy 0.20.1's `specialize_slow` debug assertion on frame 1.
    pub attr_mask: u8,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
#[bind_group_data(InspectionMaterialKey)]
pub struct InspectionMaterial {
    #[uniform(0)]
    pub uniforms: InspectionUniform,
    #[texture(1)]
    pub cutout_tex: Handle<Image>,
    #[texture(2)]
    #[sampler(3)]
    pub mist_tex: Handle<Image>,
    pub wireframe_edges: bool,
    pub attr_mask: u8,
}

impl From<&InspectionMaterial> for InspectionMaterialKey {
    fn from(m: &InspectionMaterial) -> Self {
        Self {
            wireframe_edges: m.wireframe_edges,
            attr_mask: m.attr_mask,
        }
    }
}

/// Compute a compact attribute-presence bitmask for a `Mesh` so `InspectionMaterialKey`
/// uniquely distinguishes every vertex layout that may be swapped into `InspectionMaterial`.
/// Uses `try_contains_attribute` so meshes whose CPU buffers were already extracted to
/// `RenderWorld` (e.g., during late Beat-4 film transitions) never panic.
pub fn mesh_inspection_attr_mask(mesh: Option<&Mesh>) -> u8 {
    let Some(m) = mesh else {
        return 0;
    };
    let has = |attr| m.try_contains_attribute(attr);
    let Ok(has_norm) = has(Mesh::ATTRIBUTE_NORMAL) else {
        // Mesh data already extracted to RenderWorld; assign dedicated fallback bucket.
        return 0x7f;
    };
    let mut mask = 0u8;
    if has_norm {
        mask |= 1 << 0;
    }
    if has(Mesh::ATTRIBUTE_UV_0).unwrap_or(false) {
        mask |= 1 << 1;
    }
    if has(Mesh::ATTRIBUTE_COLOR).unwrap_or(false) {
        mask |= 1 << 2;
    }
    if has(Mesh::ATTRIBUTE_TANGENT).unwrap_or(false) {
        mask |= 1 << 3;
    }
    if has(ATTRIBUTE_PLANT_UV).unwrap_or(false) {
        mask |= 1 << 4;
    }
    if has(Mesh::ATTRIBUTE_UV_1).unwrap_or(false) {
        mask |= 1 << 5;
    }
    if has(Mesh::ATTRIBUTE_JOINT_INDEX).unwrap_or(false) {
        mask |= 1 << 6;
    }
    mask
}

impl Material for InspectionMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/inspection.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/inspection.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        if self.wireframe_edges {
            // Draw wireframe edges in Transparent3d strictly AFTER all Opaque3d fill passes
            // so opaque fills can never overwrite wireframe lines regardless of pipeline sort order.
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
        let has_normal = layout.0.contains(Mesh::ATTRIBUTE_NORMAL);
        let has_uv = layout.0.contains(Mesh::ATTRIBUTE_UV_0);
        let has_plant_uv = layout.0.contains(ATTRIBUTE_PLANT_UV);
        let mut attrs = vec![Mesh::ATTRIBUTE_POSITION.at_shader_location(0)];
        if !has_normal {
            descriptor.vertex.entry_point = Some("vertex_pos_only".into());
        } else {
            attrs.push(Mesh::ATTRIBUTE_NORMAL.at_shader_location(1));
            if has_uv && has_plant_uv {
                attrs.push(Mesh::ATTRIBUTE_UV_0.at_shader_location(2));
                attrs.push(ATTRIBUTE_PLANT_UV.at_shader_location(3));
                descriptor.vertex.entry_point = Some("vertex".into());
            } else if has_uv {
                attrs.push(Mesh::ATTRIBUTE_UV_0.at_shader_location(2));
                descriptor.vertex.entry_point = Some("vertex_uv".into());
            } else {
                descriptor.vertex.entry_point = Some("vertex_basic".into());
            }
        }
        let vertex_layout = layout.0.get_layout(&attrs)?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        if key.bind_group_data.wireframe_edges {
            descriptor.primitive.polygon_mode = PolygonMode::Line;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                ds.depth_write_enabled = Some(false);
                // Reverse-Z positive slope bias pulls wireframe edges slightly toward camera
                // (matching bevy_pbr::wireframe).
                ds.bias = DepthBiasState {
                    constant: 2,
                    slope_scale: 1.0,
                    clamp: 0.0,
                };
            }
        } else {
            descriptor.primitive.polygon_mode = PolygonMode::Fill;
            if let Some(ds) = descriptor.depth_stencil.as_mut() {
                // Match Three.js polygonOffsetFactor = 1, polygonOffsetUnits = 2
                // (under reverse-Z, negative bias pushes solid fill slightly farther behind wire edges).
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
// WetOptics 4-pass HDR Post-Process (`assets/shaders/wet_optics.wgsl`)
// ---------------------------------------------------------------------------

#[derive(Component, ExtractComponent, Clone, Copy, ShaderType, Debug)]
#[extract_app(RenderApp)]
pub struct WetOpticsSettings {
    pub pixel_size: Vec2,
    pub effects: f32,
    pub normals: f32,
    pub exposure: f32,
    pub encode_srgb: u32,
    pub bypass_tonemap: u32,
    pub mist_enabled: u32,
}

impl Default for WetOpticsSettings {
    fn default() -> Self {
        Self {
            pixel_size: Vec2::new(1.0 / 1280.0, 1.0 / 720.0),
            effects: 1.0,
            normals: 0.0,
            exposure: TONE_MAPPING_EXPOSURE,
            encode_srgb: 0,
            bypass_tonemap: 0,
            mist_enabled: 1,
        }
    }
}

#[derive(ShaderType, Debug, Clone, Copy, Default)]
struct StandardMistParams {
    world_from_clip: Mat4,
    view_from_clip: Mat4,
    mist_bounds: Vec4,
    sky_color: Vec4,
    optics_meta: UVec4,
}

#[derive(Resource, ExtractResource, Clone)]
#[extract_app(RenderApp)]
struct StandardMistExtract {
    mist_image: Handle<Image>,
    mist_bounds: Vec4,
    sky_color: Vec4,
    budget_size: UVec2,
}

#[derive(Resource)]
struct WetOpticsPipelines {
    _shader: Handle<Shader>,
    layout: BindGroupLayoutDescriptor,
    std_mist_msaa_layout: BindGroupLayoutDescriptor,
    std_mist_single_layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    extract_id: CachedRenderPipelineId,
    spread_id: CachedRenderPipelineId,
    combine_id: CachedRenderPipelineId,
    display_id: CachedRenderPipelineId,
    std_mist_msaa_id: CachedRenderPipelineId,
    std_mist_single_id: CachedRenderPipelineId,
}

#[derive(Component)]
struct WetOpticsTextures {
    tight: CachedTexture,
    wide: CachedTexture,
    veil: CachedTexture,
}

fn init_wet_optics_pipelines(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "wet_optics_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<WetOpticsSettings>(true),
            ),
        ),
    );

    let std_mist_msaa_layout = BindGroupLayoutDescriptor::new(
        "wet_optics_std_mist_msaa_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, texture_2d(TextureSampleType::Float { filterable: true })),
                (2, sampler(SamplerBindingType::Filtering)),
                (
                    4,
                    texture_2d_multisampled(TextureSampleType::Float { filterable: false }),
                ),
                (
                    5,
                    texture_2d_multisampled(TextureSampleType::Float { filterable: false }),
                ),
                (6, texture_2d(TextureSampleType::Float { filterable: true })),
                (7, uniform_buffer::<StandardMistParams>(false)),
            ),
        ),
    );

    let std_mist_single_layout = BindGroupLayoutDescriptor::new(
        "wet_optics_std_mist_single_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, texture_2d(TextureSampleType::Float { filterable: true })),
                (2, sampler(SamplerBindingType::Filtering)),
                (6, texture_2d(TextureSampleType::Float { filterable: true })),
                (7, uniform_buffer::<StandardMistParams>(false)),
                (
                    8,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (
                    9,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
            ),
        ),
    );

    let sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("wet_optics_linear_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Nearest,
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        ..default()
    });

    let shader: Handle<Shader> = asset_server.load("shaders/wet_optics.wgsl");

    let make_pipeline = |label: &'static str,
                         entry: &'static str,
                         bgl: BindGroupLayoutDescriptor,
                         format: TextureFormat| {
        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some(label.into()),
            layout: vec![bgl],
            vertex: VertexState {
                shader: shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some("vs_fullscreen".into()),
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
                    format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                constants: Vec::new(),
            }),
            ..default()
        })
    };

    let hdr_format = TextureFormat::Rgba16Float;
    let extract_id = make_pipeline("wet_optics_extract", "fs_extract", layout.clone(), hdr_format);
    let spread_id = make_pipeline("wet_optics_spread", "fs_spread", layout.clone(), hdr_format);
    let combine_id = make_pipeline("wet_optics_combine", "fs_combine", layout.clone(), hdr_format);
    // ViewTarget::post_process_write() destination on an Hdr camera is Rgba16Float.
    let display_id = make_pipeline("wet_optics_display", "fs_display", layout.clone(), hdr_format);
    let std_mist_msaa_id = make_pipeline(
        "wet_optics_std_mist_msaa",
        "fs_std_mist_msaa",
        std_mist_msaa_layout.clone(),
        hdr_format,
    );
    let std_mist_single_id = make_pipeline(
        "wet_optics_std_mist_single",
        "fs_std_mist_single",
        std_mist_single_layout.clone(),
        hdr_format,
    );

    commands.insert_resource(WetOpticsPipelines {
        _shader: shader,
        layout,
        std_mist_msaa_layout,
        std_mist_single_layout,
        sampler,
        extract_id,
        spread_id,
        combine_id,
        display_id,
        std_mist_msaa_id,
        std_mist_single_id,
    });
}

fn track_render_readiness(
    readiness: Res<RenderReadiness>,
    pipeline_cache: Res<PipelineCache>,
    wet_optics: Option<Res<WetOpticsPipelines>>,
) {
    let mut pending = pipeline_cache.waiting_pipelines().count();
    let mut ready = 0usize;
    for p in pipeline_cache.pipelines() {
        match p.state {
            CachedPipelineState::Ok(_) => ready += 1,
            CachedPipelineState::Queued | CachedPipelineState::Creating(_) => pending += 1,
            CachedPipelineState::Err(_) => {}
        }
    }
    let wet_ok = wet_optics.is_some_and(|w| {
        pipeline_cache.get_render_pipeline(w.extract_id).is_some()
            && pipeline_cache.get_render_pipeline(w.spread_id).is_some()
            && pipeline_cache.get_render_pipeline(w.combine_id).is_some()
            && pipeline_cache.get_render_pipeline(w.display_id).is_some()
            && pipeline_cache.get_render_pipeline(w.std_mist_msaa_id).is_some()
            && pipeline_cache.get_render_pipeline(w.std_mist_single_id).is_some()
    });
    readiness.pending_pipelines.store(pending, Ordering::Release);
    readiness.ready_pipelines.store(ready, Ordering::Release);
    readiness.wet_optics_ready.store(wet_ok, Ordering::Release);
    if wet_ok && pending == 0 && ready > 0 {
        readiness
            .settled_render_frames
            .fetch_add(1, Ordering::AcqRel);
    } else {
        readiness.settled_render_frames.store(0, Ordering::Release);
    }
}

fn prepare_wet_optics_textures(
    mut commands: Commands,
    mut texture_cache: ResMut<TextureCache>,
    render_device: Res<RenderDevice>,
    std_mist: Option<Res<StandardMistExtract>>,
    views: Query<(Entity, &ExtractedView), With<WetOpticsSettings>>,
) {
    for (entity, view) in &views {
        let mut w = view.viewport.z.max(1);
        let mut h = view.viewport.w.max(1);
        if let Some(ref sm) = std_mist {
            if sm.budget_size.x > 0 && sm.budget_size.y > 0 {
                w = w.min(sm.budget_size.x);
                h = h.min(sm.budget_size.y);
            }
        }
        let tight_w = w.div_ceil(4).max(1);
        let tight_h = h.div_ceil(4).max(1);
        let wide_w = w.div_ceil(12).max(1);
        let wide_h = h.div_ceil(12).max(1);

        let desc = |label: &'static str, width: u32, height: u32| TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };

        let tight = texture_cache.get(&render_device, desc("wet_optics_tight", tight_w, tight_h));
        let wide = texture_cache.get(&render_device, desc("wet_optics_wide", wide_w, wide_h));
        let veil = texture_cache.get(&render_device, desc("wet_optics_veil", tight_w, tight_h));

        commands
            .entity(entity)
            .insert(WetOpticsTextures { tight, wide, veil });
    }
}

#[derive(Resource, Default)]
struct StandardMistUniformBuf(UniformBuffer<StandardMistParams>);

fn run_wet_optics_post_process(
    view: ViewQuery<(
        &ViewTarget,
        &ExtractedView,
        &WetOpticsSettings,
        &DynamicUniformIndex<WetOpticsSettings>,
        &WetOpticsTextures,
        &Msaa,
        Option<&ViewDepthStencilTexture>,
        Option<&ViewPrepassTextures>,
    )>,
    pipelines: Option<Res<WetOpticsPipelines>>,
    std_mist: Option<Res<StandardMistExtract>>,
    mut mist_ubuf: ResMut<StandardMistUniformBuf>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    pipeline_cache: Res<PipelineCache>,
    uniforms: Res<ComponentUniforms<WetOpticsSettings>>,
    render_queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let Some(pipelines) = pipelines else {
        return;
    };
    let Some(uniform_binding) = uniforms.binding() else {
        return;
    };

    let (
        view_target,
        extracted_view,
        settings,
        uniform_index,
        textures,
        msaa,
        view_depth,
        prepass_textures,
    ) = view.into_inner();
    if view_target.main_texture_format() != TextureFormat::Rgba16Float {
        return;
    }

    // Pass 0: Exact `forestMist` on opaque/alpha-mask StandardMaterial pixels (car, gantries,
    // signs, fences, posts, tape) identified via prepass depth == scene depth, without
    // double-fogging PavementMaterial or FoliageMistMaterial.
    if settings.mist_enabled != 0 && settings.normals < 0.5 {
        if let (Some(sm), Some(depth_tex), Some(prepass)) = (std_mist.as_deref(), view_depth, prepass_textures) {
            if let (Some(scene_d_view), Some(prepass_d_view), Some(mist_gpu)) = (
                depth_tex.attachment.depth_stencil_views().depth_only_view(),
                prepass.depth_only_view(),
                gpu_images.get(&sm.mist_image),
            ) {
                let is_msaa = msaa.samples() > 1;
                let mist_pipe_opt = if is_msaa {
                    pipeline_cache.get_render_pipeline(pipelines.std_mist_msaa_id)
                } else {
                    pipeline_cache.get_render_pipeline(pipelines.std_mist_single_id)
                };
                if let Some(mist_pipe) = mist_pipe_opt {
                    let clip_from_world =
                        extracted_view.clip_from_view * extracted_view.world_from_view.to_matrix().inverse();
                    let mist_params = StandardMistParams {
                        world_from_clip: clip_from_world.inverse(),
                        view_from_clip: extracted_view.clip_from_view.inverse(),
                        mist_bounds: sm.mist_bounds,
                        sky_color: sm.sky_color,
                        optics_meta: UVec4::new(msaa.samples(), 0, 0, 0),
                    };
                    mist_ubuf.0.set(mist_params);
                    mist_ubuf.0.write_buffer(ctx.render_device(), &render_queue);
                    if let Some(ub_binding) = mist_ubuf.0.binding() {
                        let pp = view_target.post_process_write();
                        let mist_bg = if is_msaa {
                            let bgl = pipeline_cache.get_bind_group_layout(&pipelines.std_mist_msaa_layout);
                            ctx.render_device().create_bind_group(
                                "wet_optics_std_mist_msaa_bg",
                                &bgl,
                                &BindGroupEntries::with_indices((
                                    (0, pp.source),
                                    (2, &pipelines.sampler),
                                    (4, scene_d_view),
                                    (5, prepass_d_view),
                                    (6, &mist_gpu.texture_view),
                                    (7, ub_binding),
                                )),
                            )
                        } else {
                            let bgl = pipeline_cache.get_bind_group_layout(&pipelines.std_mist_single_layout);
                            ctx.render_device().create_bind_group(
                                "wet_optics_std_mist_single_bg",
                                &bgl,
                                &BindGroupEntries::with_indices((
                                    (0, pp.source),
                                    (2, &pipelines.sampler),
                                    (6, &mist_gpu.texture_view),
                                    (7, ub_binding),
                                    (8, scene_d_view),
                                    (9, prepass_d_view),
                                )),
                            )
                        };
                        let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
                            label: Some("wet_optics_std_mist_pass"),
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
                        pass.set_pipeline(mist_pipe);
                        pass.set_bind_group(0, &mist_bg, &[]);
                        pass.draw(0..3, 0..1);
                    }
                }
            }
        }
    }

    // When `FilmRenderOverride::bypass_wet_optics_tonemap` is set, leave scene-linear HDR
    // untouched on `ViewTarget` for `film_compositor.wgsl` (zero double-tonemap, zero extra blit).
    if settings.bypass_tonemap != 0 {
        return;
    }

    let (
        Some(extract_pipe),
        Some(spread_pipe),
        Some(combine_pipe),
        Some(display_pipe),
    ) = (
        pipeline_cache.get_render_pipeline(pipelines.extract_id),
        pipeline_cache.get_render_pipeline(pipelines.spread_id),
        pipeline_cache.get_render_pipeline(pipelines.combine_id),
        pipeline_cache.get_render_pipeline(pipelines.display_id),
    )
    else {
        return;
    };

    let post_process = view_target.post_process_write();
    let source = post_process.source;
    let destination = post_process.destination;

    let layout = pipeline_cache.get_bind_group_layout(&pipelines.layout);
    let dyn_offset = uniform_index.index();

    let run_effects = settings.effects > 0.5;
    if run_effects {
        let bg_extract = ctx.render_device().create_bind_group(
            "wet_optics_extract_bg",
            &layout,
            &BindGroupEntries::sequential((
                source,
                source,
                &pipelines.sampler,
                uniform_binding.clone(),
            )),
        );
        let bg_spread = ctx.render_device().create_bind_group(
            "wet_optics_spread_bg",
            &layout,
            &BindGroupEntries::sequential((
                &textures.tight.default_view,
                &textures.tight.default_view,
                &pipelines.sampler,
                uniform_binding.clone(),
            )),
        );
        let bg_combine = ctx.render_device().create_bind_group(
            "wet_optics_combine_bg",
            &layout,
            &BindGroupEntries::sequential((
                &textures.tight.default_view,
                &textures.wide.default_view,
                &pipelines.sampler,
                uniform_binding.clone(),
            )),
        );

        let encoder = ctx.command_encoder();
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("wet_optics_extract_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &textures.tight.default_view,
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
            pass.set_bind_group(0, &bg_extract, &[dyn_offset]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("wet_optics_spread_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &textures.wide.default_view,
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
            pass.set_pipeline(spread_pipe);
            pass.set_bind_group(0, &bg_spread, &[dyn_offset]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("wet_optics_combine_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &textures.veil.default_view,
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
            pass.set_pipeline(combine_pipe);
            pass.set_bind_group(0, &bg_combine, &[dyn_offset]);
            pass.draw(0..3, 0..1);
        }
    }

    let bg_display = ctx.render_device().create_bind_group(
        "wet_optics_display_bg",
        &layout,
        &BindGroupEntries::sequential((
            source,
            &textures.veil.default_view,
            &pipelines.sampler,
            uniform_binding.clone(),
        )),
    );
    {
        let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
            label: Some("wet_optics_display_pass"),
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
        pass.set_pipeline(display_pipe);
        pass.set_bind_group(0, &bg_display, &[dyn_offset]);
        pass.draw(0..3, 0..1);
    }
}

// ---------------------------------------------------------------------------
// forestMist 4 m height & mist texture generation (`mist.ts::referenceLevel`)
// ---------------------------------------------------------------------------

fn build_mist_resources(stage: &Stage, images: &mut Assets<Image>) -> MistResources {
    let step = 4.0_f64;
    let margin = 108.0_f64;
    let mut route = Vec::new();
    let mut x0 = f64::INFINITY;
    let mut z0 = f64::INFINITY;
    let mut x1 = f64::NEG_INFINITY;
    let mut z1 = f64::NEG_INFINITY;

    let mut s = STAGE_MIN_S;
    while s <= STAGE_MAX_S + 1e-6 {
        let p = stage.point(s, 0.0);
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
    let r = margin / step;

    for p in &route {
        let level = (p.y * 10.0 + 128.0).round().clamp(0.0, 255.0) as u8;
        let bank = (138.0 + 52.0 * (0.046 * p.s).cos() + 25.0 * (0.12 * p.s).sin() - 6.0 * p.y)
            .round()
            .clamp(0.0, 255.0) as u8;
        let cloud = (108.0 + 66.0 * (0.023 * p.s).sin() + 35.0 * (0.058 * p.s).sin())
            .round()
            .clamp(0.0, 255.0) as u8;
        let cx = (p.x - x0) / step - 0.5;
        let cz = (p.z - z0) / step - 0.5;

        let j_min = ((cz - r).ceil() as isize).max(0) as usize;
        let j_max = ((cz + r).floor() as isize).min((h - 1) as isize) as usize;
        let i_min = ((cx - r).ceil() as isize).max(0) as usize;
        let i_max = ((cx + r).floor() as isize).min((w - 1) as isize) as usize;

        for j in j_min..=j_max {
            let dz = j as f64 - cz;
            let zz = dz * dz;
            for i in i_min..=i_max {
                let dx = i as f64 - cx;
                let d2 = (dx * dx + zz) as f32;
                let k = i + w * j;
                if d2 >= nearest[k] {
                    continue;
                }
                nearest[k] = d2;
                field[4 * k] = level;
                field[4 * k + 1] = bank;
                field[4 * k + 2] = cloud;
                field[4 * k + 3] = 255;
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
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    });
    let image = images.add(img);

    let mut white = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![255, 255, 255, 255],
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    white.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    let white_fallback = images.add(white);

    MistResources {
        image,
        bounds: Vec4::new(
            x0 as f32,
            z0 as f32,
            1.0 / ((w as f64 * step) as f32),
            1.0 / ((h as f64 * step) as f32),
        ),
        sky_linear: SKY_LINEAR,
        studio_linear: STUDIO_LINEAR,
        enabled: 1.0,
        white_fallback,
    }
}

// ---------------------------------------------------------------------------
// Inspection pass state & material override manager
// ---------------------------------------------------------------------------

/// Convert `ss4.bin`'s 1024x512 RGBE equirectangular HDR environment probe into a
/// `256x256x6` `Rgba16Float` cubemap for Bevy's GPU-filtered `GeneratedEnvironmentMapLight`.
fn build_ss4_env_cubemap(baked: &BakedLight, images: &mut Assets<Image>) -> Handle<Image> {
    let w = baked.env_width as usize;
    let h = baked.env_height as usize;
    let mut linear_equirect = vec![[0.0_f32; 3]; w * h];
    for (i, px) in baked.env_rgbe.chunks_exact(4).enumerate() {
        let gain = if px[3] != 0 {
            2.0_f32.powi(px[3] as i32 - 136)
        } else {
            0.0
        };
        linear_equirect[i] = [
            px[0] as f32 * gain,
            px[1] as f32 * gain,
            px[2] as f32 * gain,
        ];
    }

    let sample_equirect = |dir: Vec3| -> [f32; 3] {
        let d = dir.normalize();
        // Match Three.js EquirectangularReflectionMapping with `flipY = false` (`baked-light.ts:66`):
        // row 0 in `ss4.bin` is nadir (-Y), row height-1 is zenith (+Y).
        let u = (d.z.atan2(d.x) / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
        let v = (1.0 - d.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI).clamp(0.0, 1.0);
        let fx = u * (w as f32 - 1.0);
        let fy = v * (h as f32 - 1.0);
        let x0 = (fx.floor() as usize).min(w - 1);
        let y0 = (fy.floor() as usize).min(h - 1);
        let x1 = (x0 + 1) % w;
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let c00 = linear_equirect[y0 * w + x0];
        let c10 = linear_equirect[y0 * w + x1];
        let c01 = linear_equirect[y1 * w + x0];
        let c11 = linear_equirect[y1 * w + x1];
        let mut out = [0.0_f32; 3];
        for c in 0..3 {
            let a = c00[c] + (c10[c] - c00[c]) * tx;
            let b = c01[c] + (c11[c] - c01[c]) * tx;
            out[c] = a + (b - a) * ty;
        }
        out
    };

    let face_size: usize = 256;
    let mut data = Vec::with_capacity(6 * face_size * face_size * 8);
    let one_f16 = f16::from_f32(1.0).to_le_bytes();

    for face in 0..6 {
        for py in 0..face_size {
            let v = ((py as f32 + 0.5) / face_size as f32) * 2.0 - 1.0;
            for px in 0..face_size {
                let u = ((px as f32 + 0.5) / face_size as f32) * 2.0 - 1.0;
                // Standard WebGPU/Vulkan cubemap face directions (+X, -X, +Y, -Y, +Z, -Z).
                let dir = match face {
                    0 => Vec3::new(1.0, -v, -u),
                    1 => Vec3::new(-1.0, -v, u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, -v),
                    4 => Vec3::new(u, -v, 1.0),
                    _ => Vec3::new(-u, -v, -1.0),
                };
                let rgb = sample_equirect(dir);
                data.extend_from_slice(&f16::from_f32(rgb[0]).to_le_bytes());
                data.extend_from_slice(&f16::from_f32(rgb[1]).to_le_bytes());
                data.extend_from_slice(&f16::from_f32(rgb[2]).to_le_bytes());
                data.extend_from_slice(&one_f16);
            }
        }
    }

    let mut img = Image::new(
        Extent3d {
            width: face_size as u32,
            height: face_size as u32,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::default(),
    );
    img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    images.add(img)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ActiveInspectionKey {
    Game(ReplayPass),
    Film(FilmAovMode),
}

#[derive(Resource, Default)]
struct InspectionManager {
    active_mode: Option<ActiveInspectionKey>,
    regular_cache: HashMap<(u8, bool), Handle<InspectionMaterial>>,
    ephemeral_handles: Vec<Handle<InspectionMaterial>>,
    saved_standard: HashMap<Entity, Handle<StandardMaterial>>,
    saved_foliage: HashMap<Entity, Handle<FoliageMistMaterial>>,
    wireframe_clones: Vec<Entity>,
    hidden_weather: Vec<Entity>,
}

/// Classify a `StandardMaterial` + entity/ancestor `Name` hints into `path.cu:1916-1931` classes:
///   0=generic, 1=rubber, 2=metal, 3=visor, 4=paint, 5=floor, 6=accent_or_led
fn classify_standard_material(mat: &StandardMaterial, name_hint: &str) -> (f32, bool) {
    let em = mat.emissive;
    let em_peak = em.red.max(em.green).max(em.blue);
    let srgb = mat.base_color.to_srgba();
    let c_max = srgb.red.max(srgb.green).max(srgb.blue);
    let c_min = srgb.red.min(srgb.green).min(srgb.blue);
    let chroma = c_max - c_min;
    let sat = if c_max > 1e-4 { chroma / c_max } else { 0.0 };
    // High-chroma accents (orange front coils, teal rear coils, orange 6-point harness,
    // red buckle, bronze fittings) + emissive LEDs/contact glow patches stay native in Beat 5!
    let high_chroma_accent = chroma > 0.22 && sat > 0.42;

    if em_peak > 0.25
        || high_chroma_accent
        || name_hint.contains("led")
        || name_hint.contains("contact")
        || name_hint.contains("patch")
        || name_hint.contains("glow")
        || name_hint.contains("caliper")
        || name_hint.contains("display")
        || name_hint.contains("binnacle")
        || name_hint.contains("cluster")
        || name_hint.contains("spring")
        || name_hint.contains("coil")
    {
        return (6.0, true);
    }
    if name_hint.contains("floor")
        || name_hint.contains("cyclorama")
        || name_hint.contains("platen")
        || name_hint.contains("load")
        || name_hint.contains("bed")
        || name_hint.contains("roller")
        || name_hint.contains("drum")
    {
        return (5.0, false);
    }
    if name_hint.contains("visor") {
        return (3.0, false);
    }
    if name_hint.contains("tyre")
        || name_hint.contains("tire")
        || name_hint.contains("rubber")
        || name_hint.contains("bushing")
        || name_hint.contains("wiper")
        || (c_max < 0.16 && mat.metallic < 0.15 && mat.perceptual_roughness > 0.55)
    {
        return (1.0, false);
    }
    if mat.metallic > 0.45
        || name_hint.contains("metal")
        || name_hint.contains("steel")
        || name_hint.contains("strut")
        || name_hint.contains("disc")
        || name_hint.contains("hub")
        || name_hint.contains("subframe")
        || name_hint.contains("cage")
        || name_hint.contains("wishbone")
        || name_hint.contains("wheel")
    {
        return (2.0, false);
    }
    if mat.clearcoat > 0.2
        || mat.perceptual_roughness < 0.36
        || (c_max > 0.70 && sat < 0.18)
        || name_hint.contains("paint")
        || name_hint.contains("body")
        || name_hint.contains("shell")
        || name_hint.contains("helmet")
    {
        return (4.0, false);
    }
    (0.0, false)
}

#[derive(Component)]
struct WireframeEdgeClone;

fn setup_rendering_rig(
    mut commands: Commands,
    stage: Option<Res<Stage>>,
    baked_light: Option<Res<BakedLight>>,
    mut images: ResMut<Assets<Image>>,
    mut rig: ResMut<CameraRigState>,
) {
    let owned_stage;
    let stage_ref = match stage.as_deref() {
        Some(s) => s,
        None => {
            owned_stage = Stage::new();
            &owned_stage
        }
    };

    let mist = build_mist_resources(stage_ref, &mut images);
    let bearing = (stage_ref.point(stage_ref.hairpin, 0.0).yaw - 1.19) as f32;
    rig.survey_bearing = bearing;

    commands.insert_resource(StandardMistExtract {
        mist_image: mist.image.clone(),
        mist_bounds: mist.bounds,
        sky_color: Vec4::new(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z, 1.0),
        budget_size: UVec2::new(1280, 720),
    });
    commands.insert_resource(mist);

    // Spawn main 3D camera (`view.ts`: HDR linear scene -> Transmissive3d -> MotionBlur -> WetOptics AgX).
    let sky_color = Color::linear_rgb(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z);
    let mut cam_ec = commands.spawn((
        Name::new("MainCamera"),
        MainCamera,
        Camera3d {
            depth_texture_usages: Camera3dDepthTextureUsage(
                (TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING).bits(),
            ),
            ..default()
        },
        Hdr,
        DepthPrepass,
        MotionBlur {
            shutter_angle: 0.0,
            samples: 0,
        },
        Camera {
            order: 0,
            clear_color: ClearColorConfig::Custom(sky_color),
            ..default()
        },
        Projection::Perspective(PerspectiveProjection {
            fov: horizontal_to_vertical_fov_rad(64.0, 16.0 / 9.0),
            aspect_ratio: 16.0 / 9.0,
            near: 0.1,
            far: 205.0,
            ..default()
        }),
        Tonemapping::None,
        DebandDither::Disabled,
        Msaa::Sample4,
        ScreenSpaceTransmission {
            steps: 1,
            quality: ScreenSpaceTransmissionQuality::Medium,
        },
        WetOpticsSettings::default(),
        Transform::from_xyz(3.5, 1.5, -4.5).looking_at(Vec3::new(0.0, 1.276, -0.153), Vec3::Y),
    ));

    if let Some(bl) = baked_light.as_deref() {
        let env_cubemap = build_ss4_env_cubemap(bl, &mut images);
        cam_ec.insert(GeneratedEnvironmentMapLight {
            environment_map: env_cubemap,
            intensity: 1100.0,
            rotation: Quat::IDENTITY,
            affects_lightmapped_mesh_diffuse: true,
        });
    }

    // Primary directional key light matching `new T.DirectionalLight(0xfff7ed, 1.64)` at `[-4, 8, -2]`.
    commands.spawn((
        Name::new("KeyLight"),
        KeyLight,
        DirectionalLight {
            color: Color::srgb_u8(0xff, 0xf7, 0xed),
            illuminance: 2200.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(-4.0, 8.0, -2.0).looking_at(Vec3::ZERO, Vec3::Y),
        RenderLayers::default().with(29),
    ));

    // Soft sky-down / ground-bounce fill approximating Three.js `HemisphereLight(0xf0f4ff, 0xa1aca7, 2.1)`.
    commands.spawn((
        Name::new("BounceLight"),
        BounceLight,
        DirectionalLight {
            color: Color::srgb_u8(0xa1, 0xac, 0xa7),
            illuminance: 950.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, -4.0, 0.0).looking_at(Vec3::ZERO, Vec3::Z),
        RenderLayers::default().with(29),
    ));
}

// ---------------------------------------------------------------------------
// Per-frame camera, lighting, WetOptics, and inspection pass controller
// ---------------------------------------------------------------------------

fn update_camera_and_optics(
    time: Res<Time>,
    mode: Res<State<GameMode>>,
    parent_menu: Res<ParentMenu>,
    camera_view: Res<CameraView>,
    replay_pass: Res<ReplayPass>,
    settings: Res<Settings>,
    car_state: Res<CarState>,
    capture_cfg: Res<CaptureConfig>,
    readiness: Res<RenderReadiness>,
    overrides: (
        Res<FilmRenderOverride>,
        Option<Res<crate::car::CarViewOverride>>,
    ),
    mut session: ResMut<SessionState>,
    windows: Query<&Window>,
    mut mist: ResMut<MistResources>,
    mut std_mist_extract: ResMut<StandardMistExtract>,
    mut rig: ResMut<CameraRigState>,
    mut main_cam: Query<
        (
            &mut Transform,
            &mut Projection,
            &mut Camera,
            &mut WetOpticsSettings,
            &mut MotionBlur,
            &mut ScreenSpaceTransmission,
        ),
        With<MainCamera>,
    >,
) {
    let (film_override, car_ov) = overrides;
    let dt = time.delta_secs() as f64;
    let freeze_anim_clock = capture_cfg.load_snapshot.is_some() || !readiness.is_ready();
    if !freeze_anim_clock {
        session.title_time += dt;
    }

    let current_mode = *mode.get();
    let is_film = current_mode == GameMode::Film;
    let is_title = matches!(
        current_mode,
        GameMode::Loading | GameMode::Title | GameMode::Intro
    ) || (matches!(current_mode, GameMode::Settings | GameMode::Controls)
        && *parent_menu == ParentMenu::Title);

    let effective_pass = if matches!(current_mode, GameMode::Replay | GameMode::Film) {
        *replay_pass
    } else {
        ReplayPass::Regular
    };

    let active_film_aov = if is_film {
        film_override.aov_mode
    } else {
        FilmAovMode::None
    };

    // Align ALL Film studio beats (Beats 2, 3, 4 macro, 5 chassis) to studio mode
    // whenever `CarViewOverride::force_studio_orbit == Some(true)` so pavement, sky,
    // mist, and road lighting never leak into studio frames.
    let force_studio = is_film
        && car_ov
            .as_deref()
            .and_then(|o| o.force_studio_orbit)
            == Some(true);
    let orbit = effective_pass == ReplayPass::Orbit || force_studio;
    if orbit && !freeze_anim_clock {
        session.orbit_time += dt;
    }

    let diagnostics = matches!(
        effective_pass,
        ReplayPass::Clay | ReplayPass::Normals | ReplayPass::Wireframe
    ) || active_film_aov != FilmAovMode::None;

    let (win_w, win_h, log_w, log_h, scale_factor) = windows
        .single()
        .map(|w| {
            (
                w.physical_width().max(1),
                w.physical_height().max(1),
                w.width().max(1.0),
                w.height().max(1.0),
                w.scale_factor().max(1.0),
            )
        })
        .unwrap_or((1280, 720, 1280.0, 720.0, 1.0));
    let aspect = win_w as f32 / win_h as f32;
    let budget_size = if is_film {
        UVec2::new(win_w, win_h)
    } else {
        compute_quality_render_size(log_w, log_h, scale_factor, settings.quality)
    };

    let body_tf = car_body_transform(&car_state, orbit);
    let body_matrix = body_tf.to_matrix();
    let inv_body_matrix = body_matrix.inverse();

    rig.body_matrix = body_matrix;
    rig.inv_body_matrix = inv_body_matrix;
    rig.width = win_w;
    rig.height = win_h;
    rig.render_width = budget_size.x;
    rig.render_height = budget_size.y;
    rig.aspect = aspect;
    rig.effective_pass = effective_pass;
    rig.active_film_aov = active_film_aov;
    rig.is_title_shot = is_title;
    rig.is_orbit = orbit;
    rig.is_diagnostics = diagnostics;

    // Background & forestMist enablement matching `view.ts:283-284` + Film AOV rules.
    let bg_vec = match active_film_aov {
        FilmAovMode::FilmNormals => FILM_NORMALS_SKY_LINEAR,
        FilmAovMode::WireframeLattice => FILM_LATTICE_BG_LINEAR,
        FilmAovMode::Albedo => SKY_LINEAR,
        FilmAovMode::SelectiveClayBeat5 => STUDIO_LINEAR,
        _ => {
            let use_studio_bg = orbit
                || matches!(
                    effective_pass,
                    ReplayPass::Wireframe | ReplayPass::Normals
                );
            if use_studio_bg {
                STUDIO_LINEAR
            } else {
                SKY_LINEAR
            }
        }
    };
    let bg_color = Color::linear_rgb(bg_vec.x, bg_vec.y, bg_vec.z);
    mist.enabled = match active_film_aov {
        FilmAovMode::Albedo
        | FilmAovMode::FilmNormals
        | FilmAovMode::SelectiveClayBeat5
        | FilmAovMode::WireframeLattice => 0.0,
        FilmAovMode::SelectiveClayBeat4 | FilmAovMode::FirstBounce => {
            if orbit {
                0.0
            } else {
                1.0
            }
        }
        FilmAovMode::None => {
            if !orbit
                && !matches!(
                    effective_pass,
                    ReplayPass::Normals | ReplayPass::Wireframe
                )
            {
                1.0
            } else {
                0.0
            }
        }
    };

    std_mist_extract.mist_bounds = mist.bounds;
    std_mist_extract.sky_color = Vec4::new(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z, mist.enabled);
    std_mist_extract.budget_size = budget_size;

    // Update main camera unless Film mode owns the camera directly.
    if let Ok((mut cam_tf, mut projection, mut camera, mut optics, mut mb, mut sst)) =
        main_cam.single_mut()
    {
        camera.clear_color = ClearColorConfig::Custom(bg_color);

        sst.quality = match settings.quality {
            Quality::Low => ScreenSpaceTransmissionQuality::Low,
            Quality::Medium => ScreenSpaceTransmissionQuality::Medium,
            Quality::High => ScreenSpaceTransmissionQuality::High,
        };

        let bypass_tonemap = is_film && film_override.bypass_wet_optics_tonemap;
        let is_normals_mode = effective_pass == ReplayPass::Normals
            || active_film_aov == FilmAovMode::FilmNormals;
        let effects = if !bypass_tonemap
            && active_film_aov == FilmAovMode::None
            && matches!(effective_pass, ReplayPass::Regular | ReplayPass::Orbit)
        {
            1.0
        } else {
            0.0
        };
        let normals = if is_normals_mode { 1.0 } else { 0.0 };
        optics.pixel_size = Vec2::new(
            1.0 / budget_size.x.max(1) as f32,
            1.0 / budget_size.y.max(1) as f32,
        );
        optics.effects = effects;
        optics.normals = normals;
        optics.exposure = TONE_MAPPING_EXPOSURE;
        optics.encode_srgb = 0;
        optics.bypass_tonemap = if bypass_tonemap { 1 } else { 0 };
        optics.mist_enabled = if mist.enabled > 0.5 && !diagnostics {
            1
        } else {
            0
        };

        // Wire live Film GPU MotionBlur (`FilmRenderOverride::live_motion_blur_shutter`).
        if is_film && film_override.live_motion_blur_shutter > 0.0 {
            let s = film_override.live_motion_blur_shutter;
            let frame_dt = (dt as f32).clamp(1.0 / 120.0, 1.0 / 15.0);
            let angle = if s <= 0.05 {
                (s / frame_dt).clamp(0.05, 1.0)
            } else {
                s.clamp(0.0, 1.0)
            };
            mb.shutter_angle = angle;
            mb.samples = 3;
        } else {
            mb.shutter_angle = 0.0;
            mb.samples = 0;
        }

        if is_film {
            rig.active_shot = "film".to_string();
            rig.active_camera_transform = *cam_tf;
            if let Projection::Perspective(ref p) = *projection {
                rig.fov_y_rad = p.fov;
                rig.active_camera_proj = p.get_clip_from_view();
            }
            return;
        }

        let (shot_name, fov_h, near, far, world_tf, use_title_offset) = if is_title {
            let a = session.title_time as f32 * 0.186;
            let bearing = 0.785 + 0.094 * a.sin();
            let radius = 5.69 + 0.075 * (a + 0.65).cos();
            let local_pos = Vec3::new(
                radius * bearing.sin(),
                1.415 + 0.051 * a.cos(),
                -0.153 - radius * bearing.cos(),
            );
            let local_tf = Transform::from_translation(local_pos)
                .looking_at(Vec3::new(0.0, 1.276, -0.153), Vec3::Y);
            ("title", 64.0_f32, 0.1_f32, 205.0_f32, body_tf * local_tf, true)
        } else if orbit {
            let a = session.orbit_time as f32 * 0.358 + 0.32;
            let pos = Vec3::new(-4.66 * a.cos(), 0.79 + 0.35 * (a + 0.5).sin(), 4.66 * a.sin());
            let tf = Transform::from_translation(pos).looking_at(Vec3::new(0.0, 0.48, 0.0), Vec3::Y);
            ("orbit", 61.0_f32, 0.05_f32, 50.0_f32, tf, false)
        } else {
            let s = &car_state;
            let effective_cam = match session.fault.as_deref() {
                Some("camera") if current_mode != GameMode::Replay => {
                    if *camera_view == CameraView::Chase {
                        CameraView::Bonnet
                    } else {
                        CameraView::Chase
                    }
                }
                _ => *camera_view,
            };
            match effective_cam {
                CameraView::Onboard => {
                    let q = (0.49 + 0.51 * s.load) * (1.0 + 1.9 * s.gravel);
                    let flex = 0.00165
                        * q
                        * ((1.27 * s.s).sin() + 0.36 * (1.88 * s.s + 1.42).sin());
                    let sway = 0.00117
                        * q
                        * ((0.89 * s.s + 1.0).cos() + 0.61 * (1.66 * s.s).sin());
                    let local_pos = Vec3::new(
                        0.010 + (sway * 0.44) as f32,
                        1.239 + (flex * 0.45) as f32,
                        0.530 - (0.00038 * (54.0 * s.time).sin()) as f32,
                    );
                    let local_rot = Quat::from_euler(
                        EulerRot::YXZ,
                        (0.1538 - sway * 0.7) as f32,
                        (-0.1696 + flex * 0.96) as f32,
                        (0.34 * sway) as f32,
                    );
                    let local_tf = Transform::from_translation(local_pos).with_rotation(local_rot);
                    ("onboard", settings.fov, 0.04, 216.0, body_tf * local_tf, false)
                }
                CameraView::Bonnet => {
                    let local_tf = Transform::from_xyz(-0.17, 1.086, -0.942)
                        .with_rotation(Quat::from_rotation_x(-0.101));
                    ("bonnet", settings.fov, 0.075, 216.0, body_tf * local_tf, false)
                }
                CameraView::Chase => {
                    let pos = Vec3::new(
                        (s.x - 5.69 * s.yaw.sin()) as f32,
                        (s.y + 2.325) as f32,
                        (s.z + 5.69 * s.yaw.cos()) as f32,
                    );
                    let rot = Quat::from_euler(
                        EulerRot::YXZ,
                        -s.yaw as f32,
                        (-0.229 + s.pitch * 0.63) as f32,
                        (s.roll * 0.21) as f32,
                    );
                    (
                        "chase",
                        settings.fov,
                        0.1,
                        229.0,
                        Transform::from_translation(pos).with_rotation(rot),
                        false,
                    )
                }
            }
        };

        let fov_y_rad = horizontal_to_vertical_fov_rad(fov_h, aspect);
        *cam_tf = world_tf;
        let persp = PerspectiveProjection {
            fov: fov_y_rad,
            aspect_ratio: aspect,
            near,
            far,
            ..default()
        };
        let sub_view = if use_title_offset {
            Some(SubCameraView {
                full_size: UVec2::new(win_w, win_h),
                offset: Vec2::new(-(win_w as f32) * 0.173, 0.0),
                size: UVec2::new(win_w, win_h),
            })
        } else {
            None
        };
        camera.sub_camera_view = sub_view;
        let proj_mat = match sub_view {
            Some(ref sv) => persp.get_clip_from_view_for_sub(sv),
            None => persp.get_clip_from_view(),
        };
        *projection = Projection::Perspective(persp);

        rig.active_shot = shot_name.to_string();
        rig.fov_h = fov_h;
        rig.fov_y_rad = fov_y_rad;
        rig.active_camera_transform = world_tf;
        rig.active_camera_proj = proj_mat;
    }
}

/// Update dynamic ss4.bin probe lighting, IBL intensity, and WorldOnly visibility.
fn update_lighting_and_world_visibility(
    car_state: Res<CarState>,
    rig: Res<CameraRigState>,
    baked_light: Option<Res<BakedLight>>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut key_lights: Query<&mut DirectionalLight, (With<KeyLight>, Without<BounceLight>)>,
    mut bounce_lights: Query<&mut DirectionalLight, (With<BounceLight>, Without<KeyLight>)>,
    mut env_lights: Query<&mut GeneratedEnvironmentMapLight, With<MainCamera>>,
    mut world_only: Query<&mut Visibility, With<WorldOnly>>,
) {
    let orbit = rig.is_orbit;
    let world_vis = if orbit {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    };
    for mut vis in &mut world_only {
        *vis = world_vis;
    }

    let probe = baked_light
        .as_deref()
        .map(|bl| bl.sample_car_probe(car_state.s, car_state.d, orbit));
    let (sky_col, sun_col, softbox_i, key_i, env_i) = match probe {
        Some(p) => (
            p.sky_color,
            p.sun_color,
            p.softbox_intensity,
            p.key_intensity,
            p.environment_intensity,
        ),
        None => (
            Color::srgb_u8(0xf0, 0xf4, 0xff),
            Color::srgb_u8(0xff, 0xf7, 0xed),
            if orbit { 1.7 } else { 1.58 },
            if orbit { 2.42 } else { 1.51 },
            if orbit { 0.85 } else { 0.56 },
        ),
    };

    // Exact baked-light.ts sky tint + view.ts bounce (0xa1aca7).
    // Quantitative error_budget.py (#174) + pixel probes showed horizontal dash_top +10..+12
    // (slightly warm) while vertical gantry/dash_mid/title/settings/controls were -5..-32:
    // rebalance downward warm KeyLight down and soft overcast sky ambient/env/bounce up.
    ambient.color = sky_col;
    ambient.brightness = if orbit {
        155.0 * softbox_i
    } else {
        142.0 * softbox_i
    };
    for mut env in &mut env_lights {
        env.intensity = if orbit {
            1320.0 * env_i
        } else {
            780.0 * env_i
        };
    }
    for mut key in &mut key_lights {
        key.color = sun_col;
        key.illuminance = if orbit {
            1650.0 * key_i
        } else {
            1060.0 * key_i
        };
    }
    for mut bounce in &mut bounce_lights {
        bounce.color = Color::srgb_u8(0xa1, 0xac, 0xa7);
        bounce.illuminance = if orbit {
            290.0 * softbox_i
        } else {
            220.0 * softbox_i
        };
    }
}

/// Sync `FoliageMistMaterial` uniforms (cabin clip matrix + mist enable) every frame.
fn update_foliage_mist_uniforms(
    rig: Res<CameraRigState>,
    mist: Res<MistResources>,
    mut foliage_mats: ResMut<Assets<FoliageMistMaterial>>,
) {
    for (_, mat) in foliage_mats.iter_mut() {
        mat.uniforms.inv_body = rig.inv_body_matrix;
        mat.uniforms.mist_bounds = mist.bounds;
        mat.uniforms.sky_color = Vec4::new(
            mist.sky_linear.x,
            mist.sky_linear.y,
            mist.sky_linear.z,
            mist.enabled,
        );
    }
}

/// Apply/clear Game (`Clay`, `Normals`, `Wireframe`) and Film AOV (`Albedo`, `FilmNormals`,
/// `SelectiveClayBeat4`, `SelectiveClayBeat5`, `FirstBounce`, `WireframeLattice`) overrides cleanly,
/// with zero `InspectionMaterial` asset leaks across repeated toggles.
fn manage_inspection_overrides(
    mut commands: Commands,
    rig: Res<CameraRigState>,
    mist: Res<MistResources>,
    meshes: Res<Assets<Mesh>>,
    std_mats: Res<Assets<StandardMaterial>>,
    foliage_mats: Res<Assets<FoliageMistMaterial>>,
    mut mgr: ResMut<InspectionManager>,
    mut inspection_mats: ResMut<Assets<InspectionMaterial>>,
    standard_meshes: Query<
        (
            Entity,
            &Mesh3d,
            &MeshMaterial3d<StandardMaterial>,
            Option<&InspectionTarget>,
            Option<&Name>,
            Option<&ChildOf>,
        ),
        (Without<WireframeEdgeClone>, Without<HideOnInspection>),
    >,
    parents_q: Query<(Option<&Name>, Option<&ChildOf>)>,
    foliage_meshes: Query<
        (
            Entity,
            &Mesh3d,
            &MeshMaterial3d<FoliageMistMaterial>,
            Option<&InspectionTarget>,
        ),
        (Without<WireframeEdgeClone>, Without<HideOnInspection>),
    >,
    mut weather_vis: Query<(Entity, &mut Visibility), With<HideOnInspection>>,
) {
    let desired: Option<ActiveInspectionKey> = if rig.active_film_aov != FilmAovMode::None {
        Some(ActiveInspectionKey::Film(rig.active_film_aov))
    } else {
        match rig.effective_pass {
            ReplayPass::Clay | ReplayPass::Normals | ReplayPass::Wireframe => {
                Some(ActiveInspectionKey::Game(rig.effective_pass))
            }
            _ => None,
        }
    };

    let mode_spec = |key: ActiveInspectionKey| -> (f32, Option<f32>, bool, bool) {
        match key {
            ActiveInspectionKey::Game(ReplayPass::Clay) => (0.0, None, false, false),
            ActiveInspectionKey::Game(ReplayPass::Normals) => (1.0, None, false, false),
            ActiveInspectionKey::Game(ReplayPass::Wireframe) => (2.0, Some(3.0), false, false),
            ActiveInspectionKey::Film(FilmAovMode::Albedo) => (4.0, None, true, false),
            ActiveInspectionKey::Film(FilmAovMode::FilmNormals) => (5.0, None, false, false),
            ActiveInspectionKey::Film(FilmAovMode::SelectiveClayBeat4) => (6.0, None, false, false),
            ActiveInspectionKey::Film(FilmAovMode::SelectiveClayBeat5) => (7.0, None, true, true),
            ActiveInspectionKey::Film(FilmAovMode::FirstBounce) => (8.0, None, true, false),
            ActiveInspectionKey::Film(FilmAovMode::WireframeLattice) => {
                (9.0, Some(10.0), false, false)
            }
            _ => (0.0, None, false, false),
        }
    };

    // Update shared inspection material uniforms every frame while active.
    if let Some(key) = desired {
        let (solid_mode, edge_mode_opt, _, _) = mode_spec(key);
        let edge_mode = edge_mode_opt.unwrap_or(3.0);
        let c = rig.survey_bearing.cos();
        let s = rig.survey_bearing.sin();
        for (_, mat) in inspection_mats.iter_mut() {
            mat.uniforms.inv_body = rig.inv_body_matrix;
            mat.uniforms.mist_bounds = mist.bounds;
            mat.uniforms.sky_color = Vec4::new(
                mist.sky_linear.x,
                mist.sky_linear.y,
                mist.sky_linear.z,
                mist.enabled,
            );
            mat.uniforms.bearing_mode.x = c;
            mat.uniforms.bearing_mode.y = s;
            mat.uniforms.bearing_mode.w = if mat.wireframe_edges {
                edge_mode
            } else {
                solid_mode
            };
        }
    }

    let mode_changed = mgr.active_mode != desired;
    if !mode_changed {
        // While an inspection pass is active, still catch any late-spawned GLB meshes
        // (car/forest/props that finished async loading on a subsequent frame).
        if desired.is_none() || (standard_meshes.is_empty() && foliage_meshes.is_empty()) {
            return;
        }
    } else {
        // Mode changed: first clear previous inspection override and free ephemeral assets.
        for entity in mgr.wireframe_clones.drain(..) {
            if let Ok(mut ec) = commands.get_entity(entity) {
                ec.despawn();
            }
        }
        for (entity, handle) in mgr.saved_standard.drain() {
            if let Ok(mut ec) = commands.get_entity(entity) {
                ec.remove::<MeshMaterial3d<InspectionMaterial>>()
                    .insert(MeshMaterial3d(handle));
            }
        }
        for (entity, handle) in mgr.saved_foliage.drain() {
            if let Ok(mut ec) = commands.get_entity(entity) {
                ec.remove::<MeshMaterial3d<InspectionMaterial>>()
                    .insert(MeshMaterial3d(handle));
            }
        }
        for entity in mgr.hidden_weather.drain(..) {
            if let Ok((_, mut vis)) = weather_vis.get_mut(entity) {
                *vis = Visibility::Inherited;
            }
        }
        for h in mgr.ephemeral_handles.drain(..) {
            inspection_mats.remove(h.id());
        }
        mgr.active_mode = desired;
    }

    let Some(key) = desired else {
        return;
    };

    // Hide transparent weather layers (droplets, mask plate, crack, rain, spray).
    for (entity, mut vis) in &mut weather_vis {
        if *vis != Visibility::Hidden {
            *vis = Visibility::Hidden;
            mgr.hidden_weather.push(entity);
        }
    }

    let (mode_f, edge_mode_opt, needs_mat_props, is_selective_beat5) = mode_spec(key);
    let is_wireframe = edge_mode_opt.is_some();
    let edge_mode_f = edge_mode_opt.unwrap_or(3.0);
    let c = rig.survey_bearing.cos();
    let s = rig.survey_bearing.sin();

    fn get_or_create_regular(
        cache: &mut HashMap<(u8, bool), Handle<InspectionMaterial>>,
        inspection_mats: &mut Assets<InspectionMaterial>,
        rig: &CameraRigState,
        mist: &MistResources,
        c: f32,
        s: f32,
        mode_f: f32,
        edge_mode_f: f32,
        attr_mask: u8,
        wireframe_edges: bool,
    ) -> Handle<InspectionMaterial> {
        if let Some(h) = cache.get(&(attr_mask, wireframe_edges)) {
            return h.clone();
        }
        let h = inspection_mats.add(InspectionMaterial {
            uniforms: InspectionUniform {
                inv_body: rig.inv_body_matrix,
                mist_bounds: mist.bounds,
                sky_color: Vec4::new(
                    mist.sky_linear.x,
                    mist.sky_linear.y,
                    mist.sky_linear.z,
                    mist.enabled,
                ),
                bearing_mode: Vec4::new(
                    c,
                    s,
                    0.5,
                    if wireframe_edges { edge_mode_f } else { mode_f },
                ),
                flags: Vec4::ZERO,
                albedo_color: Vec4::new(0.5, 0.5, 0.5, 0.0),
                surface_params: Vec4::new(0.55, 0.0, 0.0, 0.0),
            },
            cutout_tex: mist.white_fallback.clone(),
            mist_tex: mist.image.clone(),
            wireframe_edges,
            attr_mask,
        });
        cache.insert((attr_mask, wireframe_edges), h.clone());
        h
    }

    // Swap StandardMaterial meshes.
    for (entity, mesh, mat_handle, target, name, child_of) in &standard_meshes {
        let mut name_hint = String::new();
        if let Some(n) = name {
            name_hint.push_str(&n.as_str().to_ascii_lowercase());
        }
        let mut cur_parent = child_of.map(|c| c.parent());
        for _ in 0..3 {
            if let Some(p_ent) = cur_parent {
                if let Ok((p_name, p_parent)) = parents_q.get(p_ent) {
                    if let Some(pn) = p_name {
                        name_hint.push(' ');
                        name_hint.push_str(&pn.as_str().to_ascii_lowercase());
                    }
                    cur_parent = p_parent.map(|c| c.parent());
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        let std_mat = std_mats.get(&mat_handle.0);
        let (mat_class, preserve_native) = std_mat
            .map(|m| classify_standard_material(m, &name_hint))
            .unwrap_or((0.0, false));
        if is_selective_beat5 && preserve_native {
            // Beat 5 selective clay (`path.cu:1916`): keep ACCENT / LED / coils / harness / contact strips native.
            continue;
        }

        let attr_mask = mesh_inspection_attr_mask(meshes.get(&mesh.0));
        mgr.saved_standard.insert(entity, mat_handle.0.clone());

        let (base_rgb, base_tex_opt, rough, metal) = if let Some(m) = std_mat {
            let lin = m.base_color.to_linear();
            (
                Vec3::new(lin.red, lin.green, lin.blue),
                m.base_color_texture.clone(),
                m.perceptual_roughness,
                m.metallic,
            )
        } else {
            (Vec3::splat(0.5), None, 0.55, 0.0)
        };

        let (solid_h, edge_h) = if let Some(t) = target {
            let cut_tex = t
                .cutout_tex
                .clone()
                .or(base_tex_opt)
                .unwrap_or_else(|| mist.white_fallback.clone());
            let base = InspectionUniform {
                inv_body: rig.inv_body_matrix,
                mist_bounds: mist.bounds,
                sky_color: Vec4::new(
                    mist.sky_linear.x,
                    mist.sky_linear.y,
                    mist.sky_linear.z,
                    mist.enabled,
                ),
                bearing_mode: Vec4::new(c, s, t.alpha_cutoff, mode_f),
                flags: Vec4::new(
                    if t.cutout_kind > 0.0 || t.clip_cabin {
                        1.0
                    } else {
                        0.0
                    },
                    if t.clip_cabin { 1.0 } else { 0.0 },
                    t.cutout_kind,
                    t.species_col,
                ),
                albedo_color: Vec4::new(base_rgb.x, base_rgb.y, base_rgb.z, 1.0),
                surface_params: Vec4::new(rough, metal, 0.0, mat_class),
            };
            let sh = inspection_mats.add(InspectionMaterial {
                uniforms: base,
                cutout_tex: cut_tex.clone(),
                mist_tex: mist.image.clone(),
                wireframe_edges: false,
                attr_mask,
            });
            mgr.ephemeral_handles.push(sh.clone());
            let eh = if is_wireframe {
                let h = inspection_mats.add(InspectionMaterial {
                    uniforms: InspectionUniform {
                        bearing_mode: Vec4::new(c, s, t.alpha_cutoff, edge_mode_f),
                        ..base
                    },
                    cutout_tex: cut_tex,
                    mist_tex: mist.image.clone(),
                    wireframe_edges: true,
                    attr_mask,
                });
                mgr.ephemeral_handles.push(h.clone());
                Some(h)
            } else {
                None
            };
            (sh, eh)
        } else if needs_mat_props {
            let has_tex = base_tex_opt.is_some();
            let tex = base_tex_opt.unwrap_or_else(|| mist.white_fallback.clone());
            let base = InspectionUniform {
                inv_body: rig.inv_body_matrix,
                mist_bounds: mist.bounds,
                sky_color: Vec4::new(
                    mist.sky_linear.x,
                    mist.sky_linear.y,
                    mist.sky_linear.z,
                    mist.enabled,
                ),
                bearing_mode: Vec4::new(c, s, 0.5, mode_f),
                flags: Vec4::ZERO,
                albedo_color: Vec4::new(
                    base_rgb.x,
                    base_rgb.y,
                    base_rgb.z,
                    if has_tex { 1.0 } else { 0.0 },
                ),
                surface_params: Vec4::new(rough, metal, 0.0, mat_class),
            };
            let sh = inspection_mats.add(InspectionMaterial {
                uniforms: base,
                cutout_tex: tex,
                mist_tex: mist.image.clone(),
                wireframe_edges: false,
                attr_mask,
            });
            mgr.ephemeral_handles.push(sh.clone());
            (sh, None)
        } else {
            let sh = get_or_create_regular(
                &mut mgr.regular_cache,
                &mut inspection_mats,
                &rig,
                &mist,
                c,
                s,
                mode_f,
                edge_mode_f,
                attr_mask,
                false,
            );
            let eh = if is_wireframe {
                Some(get_or_create_regular(
                    &mut mgr.regular_cache,
                    &mut inspection_mats,
                    &rig,
                    &mist,
                    c,
                    s,
                    mode_f,
                    edge_mode_f,
                    attr_mask,
                    true,
                ))
            } else {
                None
            };
            (sh, eh)
        };

        commands
            .entity(entity)
            .remove::<MeshMaterial3d<StandardMaterial>>()
            .insert(MeshMaterial3d(solid_h));

        if let Some(eh) = edge_h {
            let clone = commands
                .spawn((
                    WireframeEdgeClone,
                    Mesh3d(mesh.0.clone()),
                    MeshMaterial3d(eh),
                    Transform::IDENTITY,
                    NoFrustumCulling,
                ))
                .id();
            commands.entity(entity).add_child(clone);
            mgr.wireframe_clones.push(clone);
        }
    }

    // Swap FoliageMistMaterial meshes.
    for (entity, mesh, mat_handle, target) in &foliage_meshes {
        let attr_mask = mesh_inspection_attr_mask(meshes.get(&mesh.0));
        mgr.saved_foliage.insert(entity, mat_handle.0.clone());
        let fol_mat = foliage_mats.get(&mat_handle.0);
        let (fol_tint, fol_tex_opt) = match fol_mat {
            Some(fm) => (fm.uniforms.tint.truncate(), Some(fm.albedo_tex.clone())),
            None => (Vec3::new(0.18, 0.24, 0.14), None),
        };

        let (solid_h, edge_h) = if let Some(t) = target {
            let cut_tex = t
                .cutout_tex
                .clone()
                .or(fol_tex_opt)
                .unwrap_or_else(|| mist.white_fallback.clone());
            let base = InspectionUniform {
                inv_body: rig.inv_body_matrix,
                mist_bounds: mist.bounds,
                sky_color: Vec4::new(
                    mist.sky_linear.x,
                    mist.sky_linear.y,
                    mist.sky_linear.z,
                    mist.enabled,
                ),
                bearing_mode: Vec4::new(c, s, t.alpha_cutoff, mode_f),
                flags: Vec4::new(
                    if t.cutout_kind > 0.0 || t.clip_cabin {
                        1.0
                    } else {
                        0.0
                    },
                    if t.clip_cabin { 1.0 } else { 0.0 },
                    t.cutout_kind,
                    t.species_col,
                ),
                albedo_color: Vec4::new(fol_tint.x, fol_tint.y, fol_tint.z, 1.0),
                surface_params: Vec4::new(0.75, 0.0, 0.0, 0.0),
            };
            let sh = inspection_mats.add(InspectionMaterial {
                uniforms: base,
                cutout_tex: cut_tex.clone(),
                mist_tex: mist.image.clone(),
                wireframe_edges: false,
                attr_mask,
            });
            mgr.ephemeral_handles.push(sh.clone());
            let eh = if is_wireframe {
                let h = inspection_mats.add(InspectionMaterial {
                    uniforms: InspectionUniform {
                        bearing_mode: Vec4::new(c, s, t.alpha_cutoff, edge_mode_f),
                        ..base
                    },
                    cutout_tex: cut_tex,
                    mist_tex: mist.image.clone(),
                    wireframe_edges: true,
                    attr_mask,
                });
                mgr.ephemeral_handles.push(h.clone());
                Some(h)
            } else {
                None
            };
            (sh, eh)
        } else if needs_mat_props {
            let has_tex = fol_tex_opt.is_some();
            let tex = fol_tex_opt.unwrap_or_else(|| mist.white_fallback.clone());
            let base = InspectionUniform {
                inv_body: rig.inv_body_matrix,
                mist_bounds: mist.bounds,
                sky_color: Vec4::new(
                    mist.sky_linear.x,
                    mist.sky_linear.y,
                    mist.sky_linear.z,
                    mist.enabled,
                ),
                bearing_mode: Vec4::new(c, s, 0.5, mode_f),
                flags: Vec4::ZERO,
                albedo_color: Vec4::new(
                    fol_tint.x,
                    fol_tint.y,
                    fol_tint.z,
                    if has_tex { 1.0 } else { 0.0 },
                ),
                surface_params: Vec4::new(0.78, 0.0, 0.0, 0.0),
            };
            let sh = inspection_mats.add(InspectionMaterial {
                uniforms: base,
                cutout_tex: tex,
                mist_tex: mist.image.clone(),
                wireframe_edges: false,
                attr_mask,
            });
            mgr.ephemeral_handles.push(sh.clone());
            (sh, None)
        } else {
            let sh = get_or_create_regular(
                &mut mgr.regular_cache,
                &mut inspection_mats,
                &rig,
                &mist,
                c,
                s,
                mode_f,
                edge_mode_f,
                attr_mask,
                false,
            );
            let eh = if is_wireframe {
                Some(get_or_create_regular(
                    &mut mgr.regular_cache,
                    &mut inspection_mats,
                    &rig,
                    &mist,
                    c,
                    s,
                    mode_f,
                    edge_mode_f,
                    attr_mask,
                    true,
                ))
            } else {
                None
            };
            (sh, eh)
        };

        commands
            .entity(entity)
            .remove::<MeshMaterial3d<FoliageMistMaterial>>()
            .insert(MeshMaterial3d(solid_h));

        if let Some(eh) = edge_h {
            let clone = commands
                .spawn((
                    WireframeEdgeClone,
                    Mesh3d(mesh.0.clone()),
                    MeshMaterial3d(eh),
                    Transform::IDENTITY,
                    NoFrustumCulling,
                ))
                .id();
            commands.entity(entity).add_child(clone);
            mgr.wireframe_clones.push(clone);
        }
    }
}

/// Helper: create a flat 1x1 sampler-carrier image with Repeat or MirrorRepeat addressing.
pub fn make_sampler_image(
    images: &mut Assets<Image>,
    address_u: ImageAddressMode,
    address_v: ImageAddressMode,
    anisotropy: u16,
) -> Handle<Image> {
    let mut img = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![255, 255, 255, 255],
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address_u,
        address_mode_v: address_v,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: anisotropy,
        ..default()
    });
    images.add(img)
}

pub struct PostAndPassesPlugin;

impl Plugin for PostAndPassesPlugin {
    fn build(&self, app: &mut App) {
        let _ = FRAC_PI_2;
        let readiness = RenderReadiness::default();
        let render_readiness = readiness.clone();

        app.insert_resource(readiness)
            .init_resource::<CameraRigState>()
            .init_resource::<FilmRenderOverride>()
            .init_resource::<InspectionManager>()
            .init_resource::<StudioWireframeOverlay>()
            .init_resource::<StudioWireManager>()
            .add_plugins((
                MaterialPlugin::<FoliageMistMaterial>::default(),
                MaterialPlugin::<InspectionMaterial>::default(),
                MaterialPlugin::<StudioWireMaterial>::default(),
                ExtractComponentPlugin::<WetOpticsSettings>::default(),
                UniformComponentPlugin::<WetOpticsSettings>::default(),
                ExtractResourcePlugin::<StandardMistExtract>::default(),
            ))
            .configure_sets(
                PostUpdate,
                CameraRigUpdate
                    .before(TransformSystems::Propagate)
                    .before(CameraUpdateSystems),
            )
            .add_systems(Startup, setup_rendering_rig.in_set(RenderingRigSetup))
            .add_systems(
                PostUpdate,
                (
                    update_camera_and_optics.in_set(CameraRigUpdate),
                    update_lighting_and_world_visibility.after(CameraRigUpdate),
                    update_foliage_mist_uniforms.after(CameraRigUpdate),
                    manage_inspection_overrides.after(CameraRigUpdate),
                    manage_studio_wireframe_overlay.after(CameraRigUpdate),
                ),
            );

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .insert_resource(render_readiness)
                .init_resource::<StandardMistUniformBuf>()
                .add_systems(RenderStartup, init_wet_optics_pipelines)
                .add_systems(
                    Render,
                    (
                        prepare_wet_optics_textures.in_set(RenderSystems::PrepareResources),
                        track_render_readiness.in_set(RenderSystems::Cleanup),
                    ),
                )
                .add_systems(
                    Core3d,
                    run_wet_optics_post_process
                        .after(motion_blur)
                        .before(tonemapping)
                        .in_set(Core3dSystems::PostProcess),
                );
        }
    }
}
