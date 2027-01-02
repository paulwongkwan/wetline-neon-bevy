//! Road/verge ribbon mesh generation, wet asphalt PBR shader (`pavement.wgsl`),
//! planar reflection mirror pre-pass (`PavementMirror`), and ballistic tyre spray (`TyreSpray`).
//! Reference: `reference/game/src/view/{pavement,pavement-ribbon,pavement-material,pavement-reflection,pavement-spray,bank-offsets}.ts`

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::{NoFrustumCulling, RenderLayers};
use bevy::camera::{CameraProjection, CameraUpdateSystems, ClearColorConfig, Hdr, RenderTarget};
use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::material::AlphaMode;
use bevy::mesh::{Indices, MeshVertexAttribute, MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{sampler, texture_2d};
use bevy::render::render_resource::{
    AddressMode, AsBindGroup, BindGroupEntries, BindGroupLayoutDescriptor,
    BindGroupLayoutEntries, CachedRenderPipelineId, ColorTargetState, ColorWrites, Extent3d,
    FilterMode, FragmentState, LoadOp, MipmapFilterMode, Operations, PipelineCache,
    PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor, RenderPipelineDescriptor,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType,
    SpecializedMeshPipelineError, StoreOp, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureViewDescriptor, VertexFormat, VertexState,
};
use bevy::render::renderer::{RenderContext, RenderDevice, ViewQuery};
use bevy::render::texture::GpuImage;
use bevy::render::view::Msaa;
use bevy::render::{RenderApp, RenderStartup};
use bevy::shader::{Shader, ShaderRef};
use bevy::transform::TransformSystems;

use crate::baked_light::BakedLight;
use crate::post_and_passes::{
    mesh_inspection_attr_mask, CameraRigState, CameraRigUpdate, FilmAovMode, FoliageMistMaterial,
    FoliageMistUniform, HideOnInspection, InspectionMaterial, MistResources, WorldOnly,
    ATTRIBUTE_PLANT_UV, SKY_LINEAR,
};
use crate::stage::Stage;
use crate::types::{
    CarState, GameMode, Quality, ReplayPass, Settings, STAGE_HAIRPIN_LEFT_S, STAGE_HAIRPIN_RIGHT_S,
    STAGE_JUNCTION_S, STAGE_MAX_S, STAGE_MIN_S,
};

// ---------------------------------------------------------------------------
// Exact cross-section & ribbon constants (`bank-offsets.ts` + `pavement-ribbon.ts`)
// ---------------------------------------------------------------------------

pub const BANK_OFFSETS: [f64; 27] = [
    3.2, 3.37, 3.57, 3.78, 3.96, 4.13, 4.31, 4.54, 4.76, 5.04, 5.43, 5.92, 6.4, 7.1, 7.95, 8.9,
    10.0, 11.5, 13.0, 15.0, 18.0, 22.0, 28.0, 35.0, 44.0, 54.0, 65.0,
];

const TREAD_OFFSETS: [f64; 24] = [
    0.24, 0.38, 0.48, 0.56, 0.63, 0.7, 0.77, 0.84, 0.91, 0.98, 1.06, 1.16, 1.28, 1.43, 1.63, 1.89,
    2.10, 2.26, 2.4, 2.52, 2.64, 2.76, 2.88, 3.02,
];

const RIBBON_STEP: f64 = 0.5;
const SECTION_LENGTH: f64 = 40.0;
const MIRROR_LAYER: usize = 29;
const MIRROR_MIP_LEVELS: u32 = 6;

fn build_offsets() -> Vec<f64> {
    let mut half = Vec::with_capacity(TREAD_OFFSETS.len() + BANK_OFFSETS.len());
    half.extend_from_slice(&TREAD_OFFSETS);
    half.extend_from_slice(&BANK_OFFSETS);
    let mut offsets = Vec::with_capacity(half.len() * 2 + 1);
    for &d in half.iter().rev() {
        offsets.push(-d);
    }
    offsets.push(0.0);
    offsets.extend_from_slice(&half);
    offsets
}

// ---------------------------------------------------------------------------
// Custom vertex attributes matching `assets/shaders/pavement.wgsl`
// ---------------------------------------------------------------------------

pub const ATTRIBUTE_SURVEY: MeshVertexAttribute =
    MeshVertexAttribute::new("PavementSurvey", 988540901, VertexFormat::Float32x4);
pub const ATTRIBUTE_CONTACT: MeshVertexAttribute =
    MeshVertexAttribute::new("PavementContact", 988540902, VertexFormat::Float32x4);
pub const ATTRIBUTE_SOIL: MeshVertexAttribute =
    MeshVertexAttribute::new("PavementSoil", 988540903, VertexFormat::Float32x4);

// ---------------------------------------------------------------------------
// PavementMaterial (`assets/shaders/pavement.wgsl`)
// ---------------------------------------------------------------------------

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct PavementUniform {
    /// `(state.x, state.z, cos(state.yaw), sin(state.yaw))`
    pub car: Vec4,
    /// Planar reflection `eye.projection * eye.view`
    pub projector: Mat4,
    /// `(x0, z0, 1.0 / (w * step), 1.0 / (h * step))`
    pub mist_bounds: Vec4,
    /// `(sky_linear.r, sky_linear.g, sky_linear.b, mist_enabled)`
    pub sky_color: Vec4,
    /// `(time, diagnostic [0|1], shadow_strength, blur_bias)`
    pub params: Vec4,
    /// `(stage.hairpin, stage.leftHairpin, stage.junction, is_road [1.0|0.0])`
    pub stage_info: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct PavementMaterial {
    #[uniform(0)]
    pub uniforms: PavementUniform,
    #[texture(1)]
    pub gravel_base: Handle<Image>,
    #[texture(2)]
    pub gravel_normal: Handle<Image>,
    #[texture(3)]
    pub gravel_orm: Handle<Image>,
    #[texture(4)]
    pub primary_base: Handle<Image>,
    #[texture(5)]
    pub primary_normal: Handle<Image>,
    #[texture(6)]
    pub primary_orm: Handle<Image>,
    #[texture(7)]
    pub verge_base: Handle<Image>,
    #[texture(8)]
    pub verge_normal: Handle<Image>,
    #[texture(9)]
    pub verge_orm: Handle<Image>,
    #[texture(10)]
    #[sampler(13)]
    pub rand_tex: Handle<Image>,
    #[texture(11)]
    pub mirror_tex: Handle<Image>,
    #[texture(12)]
    #[sampler(14)]
    pub mist_tex: Handle<Image>,
}

impl Material for PavementMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/pavement.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/pavement.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Opaque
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
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            ATTRIBUTE_SURVEY.at_shader_location(2),
            ATTRIBUTE_CONTACT.at_shader_location(3),
            ATTRIBUTE_SOIL.at_shader_location(4),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Deterministic 128x128 RGBA8 tiling hash lattice (`pavement-material.ts::lattice`)
// ---------------------------------------------------------------------------

fn build_lattice_texture(images: &mut Assets<Image>) -> Handle<Image> {
    let mut cells = vec![0u8; 128 * 128 * 4];
    let mut k: u32 = 0xb57a;
    for byte in &mut cells {
        k = k.wrapping_mul(1664525).wrapping_add(1013904223);
        *byte = (k >> 24) as u8;
    }
    let mut img = Image::new(
        Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        cells,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    );
    generate_rgba8_mipmaps(&mut img, false, false);
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 4,
        ..default()
    });
    images.add(img)
}

/// Procedural 128x64 RGBA8 soft alpha atlas for ballistic `TyreSpray` (`pavement-spray.ts:25-33`):
/// - Left 64x64 (`u in [0.0, 0.5]`): smooth circular droplet `1 - smoothstep(0.15, 1.0, r^2)`
/// - Right 64x64 (`u in [0.5, 1.0]`): Gaussian turbulent eddy mist `exp(-4.5*r^2) * (1 + 0.34*eddy)`
fn build_spray_atlas_texture(images: &mut Assets<Image>) -> Handle<Image> {
    let w = 128usize;
    let h = 64usize;
    let mut data = vec![255u8; w * h * 4];
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    for y in 0..h {
        let ry = ((y as f32 + 0.5) / h as f32) * 2.0 - 1.0;
        for x in 0..64 {
            let rx = ((x as f32 + 0.5) / 64.0) * 2.0 - 1.0;
            let r2 = rx * rx + ry * ry;

            // Left tile: smooth radial water/gravel droplet.
            let drop_a = (1.0 - smoothstep(0.15, 1.0, r2)).clamp(0.0, 1.0);
            let i_drop = (y * w + x) * 4;
            data[i_drop] = 255;
            data[i_drop + 1] = 255;
            data[i_drop + 2] = 255;
            data[i_drop + 3] = (drop_a * 255.0).round() as u8;

            // Right tile: soft Gaussian turbulent eddy mist (`pavement-spray.ts:27-32`).
            let phase = 1.7_f32;
            let eddy = (rx * 6.7 + ry * 12.1 + phase).sin()
                + (rx * -11.9 + ry * 17.2 + phase * 2.1).sin() * 0.73
                + (rx * 22.7 - ry * 25.5 - phase).sin() * 0.45;
            let mist_a = ((-4.5 * r2).exp() * (1.0 + 0.34 * eddy) * (1.0 - smoothstep(0.75, 1.0, r2)))
                .clamp(0.0, 1.0);
            let i_mist = (y * w + (x + 64)) * 4;
            data[i_mist] = 255;
            data[i_mist + 1] = 255;
            data[i_mist + 2] = 255;
            data[i_mist + 3] = (mist_a * 255.0).round() as u8;
        }
    }
    let mut img = Image::new(
        Extent3d {
            width: w as u32,
            height: h as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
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
    images.add(img)
}

// ---------------------------------------------------------------------------
// Ribbon geometry builder (`pavement-ribbon.ts`)
// ---------------------------------------------------------------------------

struct SectionData {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    survey: Vec<[f32; 4]>,
    contact: Vec<[f32; 4]>,
    soil: Vec<[f32; 4]>,
    rows: usize,
    columns: usize,
}

#[inline]
fn quant8(x: f64) -> f32 {
    (x.clamp(0.0, 1.0) * 255.0).round() as f32 / 255.0
}

fn build_section_data(
    stage: &Stage,
    baked: Option<&BakedLight>,
    offsets: &[f64],
    start: f64,
    end: f64,
) -> SectionData {
    let rows = ((end - start) / RIBBON_STEP).round() as usize;
    let columns = offsets.len();
    let count = (rows + 1) * columns;

    let mut positions = vec![[0.0_f32; 3]; count];
    let mut normals = vec![[0.0_f32; 3]; count];
    let mut survey = vec![[0.0_f32; 4]; count];
    let mut contact = vec![[0.0_f32; 4]; count];
    let mut soil = vec![[0.0_f32; 4]; count];

    let mut row_heights = [vec![0.0_f64; columns], vec![0.0_f64; columns], vec![0.0_f64; columns]];
    let sample_row = |row: isize, buf: &mut [f64]| {
        let s = (start + (row as f64) * RIBBON_STEP).clamp(STAGE_MIN_S, STAGE_MAX_S);
        let l = stage.extent(s, -1.0);
        let r = stage.extent(s, 1.0);
        for (i, &off) in offsets.iter().enumerate() {
            buf[i] = stage.height(s, off.clamp(-l, r));
        }
    };

    sample_row(-1, &mut row_heights[2]);
    sample_row(0, &mut row_heights[0]);

    for row in 0..=rows {
        let next_idx = (row + 1) % 3;
        sample_row((row + 1) as isize, &mut row_heights[next_idx]);
        let cur_idx = row % 3;
        let prev_idx = (row + 2) % 3;

        let s = start + RIBBON_STEP * (row as f64);
        let p = stage.point(s, 0.0);
        let l = stage.extent(s, -1.0);
        let r = stage.extent(s, 1.0);
        let le = stage.edge(s, -1.0);
        let re = stage.edge(s, 1.0);
        let lc = stage.cut(s, -1.0);
        let rc = stage.cut(s, 1.0);
        let c = p.yaw.cos();
        let t = p.yaw.sin();
        let dry_centre = stage.surface(s, 0.0, 1.0).water;
        let dry_l = stage.surface(s, -1.45, 1.0).water;
        let dry_r = stage.surface(s, 1.45, 1.0).water;

        for i in 0..columns {
            let d = offsets[i].clamp(-l, r);
            let a = d.abs();
            let idx = row * columns + i;

            positions[idx] = [
                (p.x + c * d) as f32,
                row_heights[cur_idx][i] as f32,
                (p.z + t * d) as f32,
            ];

            let hi = (i + 1).min(columns - 1);
            let lo = i.saturating_sub(1);
            let across =
                (row_heights[cur_idx][hi] - row_heights[cur_idx][lo]) / (offsets[hi] - offsets[lo]);
            let along = (row_heights[next_idx][i] - row_heights[prev_idx][i])
                / ((1.0 - p.curve * d) * 2.0 * RIBBON_STEP).max(0.15);
            let norm = 1.0 / (1.0 + across * across + along * along).sqrt();
            normals[idx] = [
                ((-across * c - along * t) * norm) as f32,
                norm as f32,
                ((along * c - across * t) * norm) as f32,
            ];

            survey[idx] = [
                d as f32,
                s as f32,
                (a - if d < 0.0 { le } else { re }) as f32,
                p.yaw as f32,
            ];

            let apron = stage.apron(s, d);
            let cut = if d < 0.0 { lc } else { rc };
            let mut rut = 0.0_f64;
            if a <= 5.05 || apron > 0.0 {
                let field = stage.surface(s, d, 1.0);
                contact[idx] = [
                    quant8(field.water),
                    quant8(field.puddle),
                    quant8(field.gravel),
                    quant8(field.mud),
                ];
                if a > 0.25 && a < 1.32 {
                    let target = if d < 0.0 { dry_l } else { dry_r };
                    let local = dry_centre + (target - dry_centre) * (a / 1.45);
                    rut = (field.water - local) / 0.36;
                }
            } else {
                contact[idx] = [0.0, 0.0, 0.0, 1.0];
            }

            let ground_light = baked
                .map(|bl| bl.ground_light(s, d) as f64 * 0.5)
                .unwrap_or(0.5);
            soil[idx] = [quant8(rut), quant8(cut), quant8(apron), quant8(ground_light)];
        }
    }

    SectionData {
        positions,
        normals,
        survey,
        contact,
        soil,
        rows,
        columns,
    }
}

fn build_indices_for_group(
    rows: usize,
    columns: usize,
    left: usize,
    right: usize,
    stride: usize,
    is_road: bool,
) -> Vec<u32> {
    let ranges: &[(usize, usize)] = if is_road {
        &[(left, right)]
    } else {
        &[(0, left), (right, columns - 1)]
    };
    let mut ids = Vec::new();
    for &(from, to) in ranges {
        let mut row = 0;
        while row < rows {
            let dz = stride.min(rows - row) * columns;
            for col in from..to {
                let k = (row * columns + col) as u32;
                let dz_u = dz as u32;
                ids.push(k);
                ids.push(k + 1);
                ids.push(k + dz_u + 1);
                ids.push(k);
                ids.push(k + dz_u + 1);
                ids.push(k + dz_u);
            }
            row += stride;
        }
    }
    ids
}

fn build_mesh_from_section(data: &SectionData, indices: Vec<u32>) -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, data.positions.clone());
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, data.normals.clone());
    mesh.insert_attribute(ATTRIBUTE_SURVEY, data.survey.clone());
    mesh.insert_attribute(ATTRIBUTE_CONTACT, data.contact.clone());
    mesh.insert_attribute(ATTRIBUTE_SOIL, data.soil.clone());
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

// ---------------------------------------------------------------------------
// Ribbon LOD tracking, Planar Mirror, and Tyre Spray resources
// ---------------------------------------------------------------------------

#[derive(Component)]
struct RibbonChunk {
    start: f64,
    end: f64,
    lod_meshes: [Handle<Mesh>; 4],
    current_lod: i32,
}

#[derive(Component)]
struct PavementMeshTag;

#[derive(Component)]
struct PavementMirrorCamera;

#[derive(Component, ExtractComponent, Clone, Copy)]
#[extract_app(RenderApp)]
struct PavementMirrorView;

#[derive(Resource, ExtractResource, Clone)]
#[extract_app(RenderApp)]
struct PavementMirrorExtract {
    src_rt: Handle<Image>,
    dst_mip: Handle<Image>,
    active: bool,
}

#[derive(Resource)]
struct MirrorMipPipeline {
    _shader: Handle<Shader>,
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    pipeline_id: CachedRenderPipelineId,
}

fn init_mirror_mip_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "pavement_mirror_mip_bgl",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );
    let sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("pavement_mirror_mip_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Nearest,
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        ..default()
    });
    let shader: Handle<Shader> = asset_server.load("shaders/mirror_mip.wgsl");
    let pipeline_id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("pavement_mirror_mip_pipeline".into()),
        layout: vec![layout.clone()],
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
            entry_point: Some("fs_downsample".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            constants: Vec::new(),
        }),
        ..default()
    });

    commands.insert_resource(MirrorMipPipeline {
        _shader: shader,
        layout,
        sampler,
        pipeline_id,
    });
}

/// Blit mip 0 from `PavementMirrorCamera`'s single-mip render target into `mirror_mip_image`
/// and generate mips 1..5 via 4-tap bilinear downsampling so `pavement.wgsl` roughness blur
/// matches Three.js `generateMipmaps: true`.
fn downsample_pavement_mirror(
    _view: ViewQuery<&PavementMirrorView>,
    mirror: Option<Res<PavementMirrorExtract>>,
    pipe: Option<Res<MirrorMipPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut ctx: RenderContext,
) {
    let (Some(mirror), Some(pipe)) = (mirror, pipe) else {
        return;
    };
    if !mirror.active {
        return;
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipe.pipeline_id) else {
        return;
    };
    let (Some(src_gpu), Some(dst_gpu)) = (
        gpu_images.get(&mirror.src_rt),
        gpu_images.get(&mirror.dst_mip),
    ) else {
        return;
    };
    let mip_count = dst_gpu.texture_descriptor.mip_level_count;
    if mip_count < 2 {
        return;
    }

    let layout = pipeline_cache.get_bind_group_layout(&pipe.layout);
    let mut mip_views = Vec::with_capacity(mip_count as usize);
    for level in 0..mip_count {
        mip_views.push(dst_gpu.texture.create_view(&TextureViewDescriptor {
            label: Some("pavement_mirror_mip_view"),
            base_mip_level: level,
            mip_level_count: Some(1),
            ..default()
        }));
    }

    // Pass 0: copy src_rt -> dst_mip[0]; Passes 1..mip_count: dst_mip[l-1] -> dst_mip[l]
    for level in 0..mip_count as usize {
        let src_view = if level == 0 {
            &src_gpu.texture_view
        } else {
            &mip_views[level - 1]
        };
        let bg = ctx.render_device().create_bind_group(
            "pavement_mirror_mip_bg",
            &layout,
            &BindGroupEntries::sequential((src_view, &pipe.sampler)),
        );
        let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
            label: Some("pavement_mirror_mip_pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &mip_views[level],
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Generate a full box-filtered CPU mipmap chain for RGBA8 pavement tiles so grazing-angle
/// asphalt/gravel/mud/verge normals & albedos never alias into high-frequency sparkle noise.
fn generate_rgba8_mipmaps(img: &mut Image, is_srgb: bool, is_normal: bool) -> bool {
    if img.texture_descriptor.mip_level_count > 1 {
        return true;
    }
    let w0 = img.texture_descriptor.size.width;
    let h0 = img.texture_descriptor.size.height;
    if w0 < 2 || h0 < 2 {
        return true;
    }
    if !matches!(
        img.texture_descriptor.format,
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb
    ) {
        return true;
    }
    let Some(ref src0) = img.data else {
        return false;
    };
    let expected = (w0 as usize) * (h0 as usize) * 4;
    if src0.len() < expected {
        return false;
    }

    let srgb_to_lin = |c: u8| -> f32 {
        let s = c as f32 / 255.0;
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    let lin_to_srgb = |l: f32| -> u8 {
        let l = l.clamp(0.0, 1.0);
        let s = if l <= 0.0031308 {
            l * 12.92
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    };

    let mut all_bytes = src0[..expected].to_vec();
    let mut prev = all_bytes.clone();
    let mut pw = w0 as usize;
    let mut ph = h0 as usize;
    let mut mip_count = 1u32;

    while pw > 1 || ph > 1 {
        let nw = (pw / 2).max(1);
        let nh = (ph / 2).max(1);
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            let y0 = (y * 2).min(ph - 1);
            let y1 = (y * 2 + 1).min(ph - 1);
            for x in 0..nw {
                let x0 = (x * 2).min(pw - 1);
                let x1 = (x * 2 + 1).min(pw - 1);
                let idxs = [
                    (y0 * pw + x0) * 4,
                    (y0 * pw + x1) * 4,
                    (y1 * pw + x0) * 4,
                    (y1 * pw + x1) * 4,
                ];
                let dst = (y * nw + x) * 4;
                if is_normal {
                    let mut acc = Vec3::ZERO;
                    for &i in &idxs {
                        acc += Vec3::new(
                            prev[i] as f32 / 127.5 - 1.0,
                            prev[i + 1] as f32 / 127.5 - 1.0,
                            prev[i + 2] as f32 / 127.5 - 1.0,
                        );
                    }
                    let n = (acc * 0.25).normalize_or(Vec3::Z);
                    next[dst] = ((n.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    next[dst + 1] = ((n.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    next[dst + 2] = ((n.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    next[dst + 3] = 255;
                } else if is_srgb {
                    for c in 0..3 {
                        let avg = (srgb_to_lin(prev[idxs[0] + c])
                            + srgb_to_lin(prev[idxs[1] + c])
                            + srgb_to_lin(prev[idxs[2] + c])
                            + srgb_to_lin(prev[idxs[3] + c]))
                            * 0.25;
                        next[dst + c] = lin_to_srgb(avg);
                    }
                    let a = (prev[idxs[0] + 3] as u32
                        + prev[idxs[1] + 3] as u32
                        + prev[idxs[2] + 3] as u32
                        + prev[idxs[3] + 3] as u32
                        + 2)
                        / 4;
                    next[dst + 3] = a as u8;
                } else {
                    for c in 0..4 {
                        let sum = prev[idxs[0] + c] as u32
                            + prev[idxs[1] + c] as u32
                            + prev[idxs[2] + c] as u32
                            + prev[idxs[3] + c] as u32
                            + 2;
                        next[dst + c] = (sum / 4) as u8;
                    }
                }
            }
        }
        all_bytes.extend_from_slice(&next);
        prev = next;
        pw = nw;
        ph = nh;
        mip_count += 1;
    }

    img.data = Some(all_bytes);
    img.texture_descriptor.mip_level_count = mip_count;
    true
}

#[derive(Resource)]
struct PendingTileMipmaps {
    /// `(handle, is_srgb, is_normal)`
    tiles: Vec<(Handle<Image>, bool, bool)>,
}

fn generate_pending_tile_mipmaps(
    mut pending: ResMut<PendingTileMipmaps>,
    mut images: ResMut<Assets<Image>>,
) {
    if pending.tiles.is_empty() {
        return;
    }
    pending.tiles.retain(|(handle, is_srgb, is_normal)| {
        if let Some(mut img) = images.get_mut(handle) {
            !generate_rgba8_mipmaps(&mut img, *is_srgb, *is_normal)
        } else {
            true
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ActivePavementInspection {
    Game(ReplayPass),
    Film(FilmAovMode),
}

#[derive(Resource)]
struct PavementHandles {
    road_mat: Handle<PavementMaterial>,
    bank_mat: Handle<PavementMaterial>,
    mirror_rt: Handle<Image>,
    mirror_mip_image: Handle<Image>,
    mirror_width: u32,
    mirror_height: u32,
    mirror_projector: Mat4,
    mirror_blur_bias: f32,
    mirror_frame: u64,
    mirror_last_time: f64,
    mirror_prior_shot: String,
    active_inspection: Option<ActivePavementInspection>,
    saved_materials: Vec<(Entity, Handle<PavementMaterial>)>,
    ephemeral_inspection_handles: Vec<Handle<InspectionMaterial>>,
    wireframe_clones: Vec<Entity>,
}

// ---------------------------------------------------------------------------
// Ballistic Tyre Spray (`pavement-spray.ts`, 1800 particle slots, seed 9136)
// ---------------------------------------------------------------------------

const SPRAY_CAPACITY: usize = 1800;

#[derive(Clone, Copy, Default)]
struct SpraySlot {
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
    w: f64,
    base: f64,
    t: f64,
    life: f64,
    mist: f64,
    dirt: f64,
    alpha: f64,
    light: f64,
}

#[derive(Resource)]
struct TyreSprayState {
    seed: u32,
    slots: Vec<SpraySlot>,
    index: usize,
    stamp: f64,
    resets: u32,
    rem: [f64; 4],
    mesh: Handle<Mesh>,
    entity: Entity,
}

impl TyreSprayState {
    fn dice(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.seed as f64) / 4294967296.0
    }
}

// ---------------------------------------------------------------------------
// Startup: create ribbon meshes, closeGround skirts, mirror camera, spray mesh
// ---------------------------------------------------------------------------

fn setup_pavement(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    stage: Option<Res<Stage>>,
    baked: Option<Res<BakedLight>>,
    mist: Res<MistResources>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut pavement_mats: ResMut<Assets<PavementMaterial>>,
    mut foliage_mats: ResMut<Assets<FoliageMistMaterial>>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
) {
    let owned_stage;
    let stage_ref = match stage.as_deref() {
        Some(s) => s,
        None => {
            owned_stage = Stage::new();
            &owned_stage
        }
    };

    let rand_tex = build_lattice_texture(&mut images);

    // Single-mip planar reflection render target (`PavementMirrorCamera` renders here)
    // plus a 6-mip HDR pyramid (`mirror_mip_image`) populated via `downsample_pavement_mirror`.
    let make_mirror_tex = |mips: u32| {
        let mut img = Image::new_uninit(
            Extent3d {
                width: 320,
                height: 180,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::default(),
        );
        img.texture_descriptor.mip_level_count = mips;
        img.texture_descriptor.usage =
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
        img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::ClampToEdge,
            address_mode_v: ImageAddressMode::ClampToEdge,
            mag_filter: ImageFilterMode::Linear,
            min_filter: ImageFilterMode::Linear,
            mipmap_filter: ImageFilterMode::Linear,
            ..default()
        });
        img
    };
    let mirror_rt = images.add(make_mirror_tex(1));
    let mirror_mip_image = images.add(make_mirror_tex(MIRROR_MIP_LEVELS));

    // Load Higgsfield PBR pavement tiles and queue CPU mipmap generation once loaded.
    let load_srgb = |name: &str| asset_server.load::<Image>(format!("tiles/{name}"));
    let load_linear = |name: &str| {
        asset_server
            .load_builder()
            .with_settings::<bevy::image::ImageLoaderSettings>(|s| {
                s.is_srgb = false;
            })
            .load::<Image>(format!("tiles/{name}"))
    };

    let asphalt_base = load_srgb("asphalt-base.webp");
    let asphalt_normal = load_linear("asphalt-normal.webp");
    let asphalt_orm = load_linear("asphalt-orm.webp");

    let gravel_base = load_srgb("gravel-base.webp");
    let gravel_normal = load_linear("gravel-normal.webp");
    let gravel_orm = load_linear("gravel-orm.webp");

    let mud_base = load_srgb("mud-base.webp");
    let mud_normal = load_linear("mud-normal.webp");
    let mud_orm = load_linear("mud-orm.webp");

    let verge_base = load_srgb("verge-base.webp");
    let verge_normal = load_linear("verge-normal.webp");
    let verge_orm = load_linear("verge-orm.webp");

    commands.insert_resource(PendingTileMipmaps {
        tiles: vec![
            (asphalt_base.clone(), true, false),
            (asphalt_normal.clone(), false, true),
            (asphalt_orm.clone(), false, false),
            (gravel_base.clone(), true, false),
            (gravel_normal.clone(), false, true),
            (gravel_orm.clone(), false, false),
            (mud_base.clone(), true, false),
            (mud_normal.clone(), false, true),
            (mud_orm.clone(), false, false),
            (verge_base.clone(), true, false),
            (verge_normal.clone(), false, true),
            (verge_orm.clone(), false, false),
        ],
    });

    let base_uniform = PavementUniform {
        car: Vec4::new(0.0, 0.0, 1.0, 0.0),
        projector: Mat4::IDENTITY,
        mist_bounds: mist.bounds,
        sky_color: Vec4::new(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z, 1.0),
        params: Vec4::new(0.0, 0.0, 1.0, 0.0),
        stage_info: Vec4::new(
            STAGE_HAIRPIN_RIGHT_S as f32,
            STAGE_HAIRPIN_LEFT_S as f32,
            STAGE_JUNCTION_S as f32,
            1.0,
        ),
    };

    let road_mat = pavement_mats.add(PavementMaterial {
        uniforms: base_uniform,
        gravel_base: gravel_base.clone(),
        gravel_normal: gravel_normal.clone(),
        gravel_orm: gravel_orm.clone(),
        primary_base: asphalt_base,
        primary_normal: asphalt_normal,
        primary_orm: asphalt_orm,
        verge_base: gravel_base.clone(),
        verge_normal: gravel_normal.clone(),
        verge_orm: gravel_orm.clone(),
        rand_tex: rand_tex.clone(),
        mirror_tex: mirror_mip_image.clone(),
        mist_tex: mist.image.clone(),
    });

    let bank_mat = pavement_mats.add(PavementMaterial {
        uniforms: PavementUniform {
            stage_info: Vec4::new(
                STAGE_HAIRPIN_RIGHT_S as f32,
                STAGE_HAIRPIN_LEFT_S as f32,
                STAGE_JUNCTION_S as f32,
                0.0,
            ),
            ..base_uniform
        },
        gravel_base,
        gravel_normal,
        gravel_orm,
        primary_base: mud_base,
        primary_normal: mud_normal,
        primary_orm: mud_orm,
        verge_base,
        verge_normal,
        verge_orm,
        rand_tex,
        mirror_tex: mirror_mip_image.clone(),
        mist_tex: mist.image.clone(),
    });

    let offsets = build_offsets();
    let columns = offsets.len();
    let left = BANK_OFFSETS.len() - 1;
    let right = columns - 1 - left;
    let strides = [1usize, 2, 4, 8];

    // Spawn 40 m ribbon sections with 4 LOD meshes for road + bank.
    let mut start = STAGE_MIN_S;
    while start < STAGE_MAX_S {
        let end = (start + SECTION_LENGTH).min(STAGE_MAX_S);
        let data = build_section_data(stage_ref, baked.as_deref(), &offsets, start, end);

        let road_lods = strides.map(|st| {
            let ids = build_indices_for_group(data.rows, data.columns, left, right, st, true);
            meshes.add(build_mesh_from_section(&data, ids))
        });
        let bank_lods = strides.map(|st| {
            let ids = build_indices_for_group(data.rows, data.columns, left, right, st, false);
            meshes.add(build_mesh_from_section(&data, ids))
        });

        commands.spawn((
            Name::new(format!("SS4 road {start:.0}-{end:.0}m")),
            WorldOnly,
            PavementMeshTag,
            RibbonChunk {
                start,
                end,
                lod_meshes: road_lods.clone(),
                current_lod: 0,
            },
            Mesh3d(road_lods[0].clone()),
            MeshMaterial3d(road_mat.clone()),
            Transform::IDENTITY,
        ));
        commands.spawn((
            Name::new(format!("SS4 bank {start:.0}-{end:.0}m")),
            WorldOnly,
            PavementMeshTag,
            RibbonChunk {
                start,
                end,
                lod_meshes: bank_lods.clone(),
                current_lod: 0,
            },
            Mesh3d(bank_lods[0].clone()),
            MeshMaterial3d(bank_mat.clone()),
            Transform::IDENTITY,
        ));

        start += SECTION_LENGTH;
    }

    // Close ground: hairpin underside skirts (mode 11) + tangent-extrapolated start/end aprons.
    let skirt_mat = foliage_mats.add(FoliageMistMaterial {
        uniforms: FoliageMistUniform {
            inv_body: Mat4::IDENTITY,
            mist_bounds: mist.bounds,
            sky_color: Vec4::new(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z, 1.0),
            mode_params: Vec4::new(11.0, 0.0, 0.0, 0.0),
            tint: Vec4::ONE,
        },
        albedo_tex: mist.white_fallback.clone(),
        crowns_tex: mist.white_fallback.clone(),
        bark_base: mist.white_fallback.clone(),
        bark_normal: mist.white_fallback.clone(),
        bark_orm: mist.white_fallback.clone(),
        mist_tex: mist.image.clone(),
        alpha_mode: AlphaMode::Opaque,
        double_sided: true,
        depth_write: true,
    });

    for &(side, apex) in &[(-1.0_f64, STAGE_HAIRPIN_LEFT_S), (1.0_f64, STAGE_HAIRPIN_RIGHT_S)] {
        let mut pos = Vec::with_capacity(361 * 2);
        let mut nrm = Vec::with_capacity(361 * 2);
        let mut uvs = Vec::with_capacity(361 * 2);
        let mut idx = Vec::with_capacity(360 * 6);
        for i in 0..=360 {
            let s = apex - 90.0 + (i as f64) * 0.5;
            let d = side * stage_ref.extent(s, side);
            let p = stage_ref.point(s, d);
            pos.push([p.x as f32, (p.y + 0.016) as f32, p.z as f32]);
            pos.push([
                (p.x + side * p.yaw.cos() * 3.5) as f32,
                (p.y - 4.6) as f32,
                (p.z + side * p.yaw.sin() * 3.5) as f32,
            ]);
            nrm.push([0.0, 1.0, 0.0]);
            nrm.push([0.0, 1.0, 0.0]);
            uvs.push([0.0, 0.0]);
            uvs.push([1.0, 1.0]);
            if i > 0 {
                let k = (i * 2) as u32;
                idx.extend_from_slice(&[k - 2, k - 1, k, k, k - 1, k + 1]);
            }
        }
        let vcount = pos.len();
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, nrm);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.0_f32; 4]; vcount]);
        mesh.insert_attribute(ATTRIBUTE_PLANT_UV, vec![[0.0_f32, 0.0, 1.0, 1.0]; vcount]);
        mesh.insert_indices(Indices::U32(idx));
        mesh.compute_normals();
        commands.spawn((
            Name::new("SS4 hairpin underside skirt"),
            WorldOnly,
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(skirt_mat.clone()),
            Transform::IDENTITY,
        ));
    }

    // Extrapolated start/end aprons extending 96 m along end tangents into the fog.
    for before in [true, false] {
        let s_end = if before { STAGE_MIN_S } else { STAGE_MAX_S };
        let p = stage_ref.point(s_end, 0.0);
        let turns = 12usize;
        let (seg_start, seg_end) = if before {
            (s_end, s_end + (turns as f64) * RIBBON_STEP)
        } else {
            (s_end - (turns as f64) * RIBBON_STEP, s_end)
        };
        let mut data = build_section_data(stage_ref, baked.as_deref(), &offsets, seg_start, seg_end);
        let source_row = if before { 0 } else { turns };
        let src_pos = data.positions[source_row * columns..(source_row + 1) * columns].to_vec();
        let src_nrm = data.normals[source_row * columns..(source_row + 1) * columns].to_vec();
        let src_srv = data.survey[source_row * columns..(source_row + 1) * columns].to_vec();
        let src_cnt = data.contact[source_row * columns..(source_row + 1) * columns].to_vec();
        let src_sol = data.soil[source_row * columns..(source_row + 1) * columns].to_vec();

        for depth in 0..=turns {
            let row = if before { turns - depth } else { depth };
            let along = 8.0 * if before {
                row as f64 - turns as f64
            } else {
                row as f64
            };
            for col in 0..columns {
                let id = row * columns + col;
                data.positions[id] = [
                    src_pos[col][0] + (p.yaw.sin() * along) as f32,
                    src_pos[col][1],
                    src_pos[col][2] - (p.yaw.cos() * along) as f32,
                ];
                data.normals[id] = src_nrm[col];
                data.survey[id] = [
                    src_srv[col][0],
                    (s_end + along) as f32,
                    src_srv[col][2],
                    src_srv[col][3],
                ];
                data.contact[id] = src_cnt[col];
                data.soil[id] = src_sol[col];
            }
        }
        let road_ids = build_indices_for_group(data.rows, data.columns, left, right, 1, true);
        let bank_ids = build_indices_for_group(data.rows, data.columns, left, right, 1, false);
        commands.spawn((
            Name::new(if before { "SS4 start apron road" } else { "SS4 end apron road" }),
            WorldOnly,
            PavementMeshTag,
            Mesh3d(meshes.add(build_mesh_from_section(&data, road_ids))),
            MeshMaterial3d(road_mat.clone()),
            Transform::IDENTITY,
        ));
        commands.spawn((
            Name::new(if before { "SS4 start apron bank" } else { "SS4 end apron bank" }),
            WorldOnly,
            PavementMeshTag,
            Mesh3d(meshes.add(build_mesh_from_section(&data, bank_ids))),
            MeshMaterial3d(bank_mat.clone()),
            Transform::IDENTITY,
        ));
    }

    // Spawn secondary planar reflection camera (`PavementMirror`, RenderLayers::layer(29)).
    let sky_color = Color::linear_rgb(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z);
    commands.spawn((
        Name::new("PavementMirrorCamera"),
        PavementMirrorCamera,
        PavementMirrorView,
        Camera3d::default(),
        Hdr,
        Camera {
            order: -10,
            clear_color: ClearColorConfig::Custom(sky_color),
            ..default()
        },
        RenderTarget::Image(mirror_rt.clone().into()),
        Projection::Perspective(PerspectiveProjection {
            fov: 1.0,
            aspect_ratio: 16.0 / 9.0,
            near: 0.14,
            far: 133.0,
            ..default()
        }),
        Tonemapping::None,
        DebandDither::Disabled,
        Msaa::Off,
        RenderLayers::layer(MIRROR_LAYER),
        Transform::IDENTITY,
    ));

    // Spawn dynamic ballistic TyreSpray billboard mesh (1 degenerate triangle so MeshAllocator never warns)
    // backed by the soft Gaussian droplet + turbulent eddy mist alpha atlas (`pavement-spray.ts`).
    let spray_atlas = build_spray_atlas_texture(&mut images);
    let mut spray_mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    spray_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0_f32; 3]; 3]);
    spray_mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0_f32, 1.0, 0.0]; 3]);
    spray_mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0_f32, 0.0]; 3]);
    spray_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[0.0_f32; 4]; 3]);
    spray_mesh.insert_indices(Indices::U32(vec![0, 0, 0]));
    let spray_mesh_handle = meshes.add(spray_mesh);
    let spray_mat = std_mats.add(StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(spray_atlas),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        cull_mode: None,
        ..default()
    });
    let spray_entity = commands
        .spawn((
            Name::new("SS4 tyre mist and ejected water"),
            WorldOnly,
            HideOnInspection,
            Mesh3d(spray_mesh_handle.clone()),
            MeshMaterial3d(spray_mat),
            Transform::IDENTITY,
            Visibility::Hidden,
            NoFrustumCulling,
        ))
        .id();

    commands.insert_resource(TyreSprayState {
        seed: 9136,
        slots: vec![SpraySlot::default(); SPRAY_CAPACITY],
        index: 0,
        stamp: -1.0,
        resets: 0,
        rem: [0.0; 4],
        mesh: spray_mesh_handle,
        entity: spray_entity,
    });

    commands.insert_resource(PavementMirrorExtract {
        src_rt: mirror_rt.clone(),
        dst_mip: mirror_mip_image.clone(),
        active: true,
    });

    commands.insert_resource(PavementHandles {
        road_mat,
        bank_mat,
        mirror_rt,
        mirror_mip_image,
        mirror_width: 320,
        mirror_height: 180,
        mirror_projector: Mat4::IDENTITY,
        mirror_blur_bias: (320.0_f32 / 480.0).log2(),
        mirror_frame: 0,
        mirror_last_time: -10.0,
        mirror_prior_shot: String::new(),
        active_inspection: None,
        saved_materials: Vec::new(),
        ephemeral_inspection_handles: Vec::new(),
        wireframe_clones: Vec::new(),
    });
}

// ---------------------------------------------------------------------------
// Per-frame pavement update: uniforms, LODs, mirror reflection camera, inspection swap
// ---------------------------------------------------------------------------

fn update_pavement_and_mirror(
    time: Res<Time>,
    mode: Res<State<GameMode>>,
    car_state: Res<CarState>,
    settings: Res<Settings>,
    stage: Option<Res<Stage>>,
    rig: Res<CameraRigState>,
    car_ov: Option<Res<crate::car::CarViewOverride>>,
    mist: Res<MistResources>,
    mut handles: ResMut<PavementHandles>,
    mut mirror_extract: ResMut<PavementMirrorExtract>,
    mut images: ResMut<Assets<Image>>,
    mut pavement_mats: ResMut<Assets<PavementMaterial>>,
    mut mirror_cam: Query<(&mut Camera, &mut Transform, &mut Projection), With<PavementMirrorCamera>>,
    mut chunks: Query<(&mut RibbonChunk, &mut Mesh3d, &mut Visibility)>,
) {
    let in_studio = rig.is_orbit
        || (*mode.get() == GameMode::Film
            && car_ov
                .as_deref()
                .and_then(|o| o.force_studio_orbit)
                == Some(true));
    let reflective = matches!(
        rig.effective_pass,
        ReplayPass::Regular | ReplayPass::Road | ReplayPass::Droplets
    ) && rig.active_film_aov == FilmAovMode::None;
    let mut mirror_active = reflective && !in_studio;

    // Update planar reflection mirror camera (`pavement-reflection.ts`).
    if let Ok((mut cam, mut cam_tf, mut proj)) = mirror_cam.single_mut() {
        if mirror_active {
            let quality = settings.quality;
            let width: u32 = match quality {
                Quality::Low => 208,
                Quality::Medium => 320,
                Quality::High => 480,
            };
            let height = ((width as f32 / rig.aspect.max(0.1)).round() as u32).clamp(1, 480);
            handles.mirror_frame += 1;

            let cadence_skip = quality != Quality::High
                && handles.mirror_prior_shot == rig.active_shot
                && handles.mirror_width == width
                && handles.mirror_height == height
                && (car_state.time - handles.mirror_last_time).abs() < 0.047
                && handles.mirror_frame % (if quality == Quality::Low { 3 } else { 2 }) != 0;

            if cadence_skip {
                // Actually disable the mirror camera AND mip downsample pass on skipped cadence frames!
                mirror_active = false;
            } else {
                handles.mirror_prior_shot = rig.active_shot.clone();
                handles.mirror_last_time = car_state.time;
                if handles.mirror_width != width || handles.mirror_height != height {
                    handles.mirror_width = width;
                    handles.mirror_height = height;
                    let ext = Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    };
                    if let Some(mut img) = images.get_mut(&handles.mirror_rt) {
                        img.resize(ext);
                    }
                    if let Some(mut img) = images.get_mut(&handles.mirror_mip_image) {
                        img.resize(ext);
                        let max_mips = 1 + width.min(height).ilog2();
                        img.texture_descriptor.mip_level_count = MIRROR_MIP_LEVELS.min(max_mips);
                    }
                }
                handles.mirror_blur_bias = (width as f32 / 480.0).log2();

                let view_pos = rig.active_camera_transform.translation;
                let (origin, normal) = if let Some(stage) = stage.as_deref() {
                    let (station, _) =
                        stage.project(view_pos.x as f64, view_pos.z as f64, car_state.s);
                    let road = stage.point(station, 0.0);
                    let slope = (stage.height(station + 4.0, 0.0)
                        - stage.height(station - 4.0, 0.0))
                        / 8.0;
                    let n = Vec3::new(
                        (-road.yaw.sin() * slope) as f32,
                        1.0,
                        (road.yaw.cos() * slope) as f32,
                    )
                    .normalize();
                    (Vec3::new(road.x as f32, (road.y - 0.036) as f32, road.z as f32), n)
                } else {
                    (Vec3::new(car_state.x as f32, car_state.y as f32 - 0.036, car_state.z as f32), Vec3::Y)
                };

                let reflect_vec = |v: Vec3, n: Vec3| v - 2.0 * v.dot(n) * n;
                let eye_pos = reflect_vec(view_pos - origin, normal) + origin;
                let cam_fwd = (rig.active_camera_transform.rotation * Vec3::NEG_Z).normalize();
                let cam_up = (rig.active_camera_transform.rotation * Vec3::Y).normalize();
                let eye_aim = reflect_vec(cam_fwd, normal) + eye_pos;
                let eye_up = -reflect_vec(cam_up, normal);

                let eye_tf = Transform::from_translation(eye_pos).looking_at(eye_aim, eye_up);
                *cam_tf = eye_tf;

                let eye_fov_y = 2.0 * (1.18 * (rig.fov_y_rad * 0.5).tan()).atan();
                let persp = PerspectiveProjection {
                    fov: eye_fov_y,
                    aspect_ratio: rig.aspect,
                    near: 0.14,
                    far: 133.0,
                    ..default()
                };
                // Preserve Title camera off-centre shift scaled by 1/1.18 in both
                // `mirror_projector` and the mirror camera's actual projection matrix.
                let mut proj_mat = persp.get_clip_from_view();
                proj_mat.z_axis.x = rig.active_camera_proj.z_axis.x / 1.18;
                proj_mat.z_axis.y = -rig.active_camera_proj.z_axis.y / 1.18;
                let eye_w = handles.mirror_width.max(1);
                let eye_h = handles.mirror_height.max(1);
                // `get_clip_from_view_for_sub` produces `z_axis.x = 2 * offset_x / full_w`
                // and `z_axis.y = 2 * offset_y / full_h` when `size == full_size`.
                let sub_offset_x = (rig.active_camera_proj.z_axis.x / 1.18) * 0.5 * (eye_w as f32);
                let sub_offset_y = (-rig.active_camera_proj.z_axis.y / 1.18) * 0.5 * (eye_h as f32);
                cam.sub_camera_view = if sub_offset_x.abs() > 1e-3 || sub_offset_y.abs() > 1e-3 {
                    Some(bevy::camera::SubCameraView {
                        full_size: UVec2::new(eye_w, eye_h),
                        offset: Vec2::new(sub_offset_x, sub_offset_y),
                        size: UVec2::new(eye_w, eye_h),
                    })
                } else {
                    None
                };
                *proj = Projection::Perspective(persp);
                handles.mirror_projector = proj_mat * eye_tf.to_matrix().inverse();
            }
        }
        cam.is_active = mirror_active;
    }
    mirror_extract.active = mirror_active;

    // Update road & bank PavementMaterial uniforms (`pavement.ts::update` + `film.cpp:17-21`).
    let shadow_strength = (1.0 - 0.27 * (car_state.air * 3.3).min(1.0)) as f32;
    let diagnostic = if rig.effective_pass == ReplayPass::Road {
        if *mode.get() == GameMode::Film {
            2.0
        } else {
            1.0
        }
    } else {
        0.0
    };
    let anim_time = if rig.is_title_shot {
        time.elapsed_secs()
    } else {
        car_state.time as f32
    };
    let car_vec = Vec4::new(
        car_state.x as f32,
        car_state.z as f32,
        car_state.yaw.cos() as f32,
        car_state.yaw.sin() as f32,
    );
    let sky_vec = Vec4::new(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z, mist.enabled);

    for handle in [&handles.road_mat, &handles.bank_mat] {
        if let Some(mut mat) = pavement_mats.get_mut(handle) {
            mat.uniforms.car = car_vec;
            mat.uniforms.projector = handles.mirror_projector;
            mat.uniforms.mist_bounds = mist.bounds;
            mat.uniforms.sky_color = sky_vec;
            mat.uniforms.params = Vec4::new(
                anim_time,
                diagnostic,
                shadow_strength,
                handles.mirror_blur_bias,
            );
        }
    }

    // Select LOD per 40 m ribbon chunk (`pavement-ribbon.ts::Ribbon::select`).
    let density: f64 = match settings.quality {
        Quality::Low => 1.6,
        Quality::Medium => 1.25,
        Quality::High => 1.0,
    };
    for (mut chunk, mut mesh3d, mut vis) in &mut chunks {
        if in_studio {
            *vis = Visibility::Hidden;
            continue;
        }
        let dist = (chunk.start - car_state.s)
            .max(car_state.s - chunk.end)
            .max(0.0)
            * density;
        if dist >= 320.0 {
            *vis = Visibility::Hidden;
            continue;
        }
        *vis = Visibility::Inherited;
        let level: usize = if dist < 24.0 {
            0
        } else if dist < 51.0 {
            1
        } else if dist < 94.0 {
            2
        } else {
            3
        };
        if level as i32 != chunk.current_lod {
            chunk.current_lod = level as i32;
            mesh3d.0 = chunk.lod_meshes[level].clone();
        }
    }
}

/// Swap pavement meshes to `InspectionMaterial` on Game (`Clay`/`Normals`/`Wireframe`)
/// and Film AOV passes cleanly without leaking `InspectionMaterial` handles.
fn sync_pavement_inspection(
    mut commands: Commands,
    rig: Res<CameraRigState>,
    mist: Res<MistResources>,
    meshes: Res<Assets<Mesh>>,
    mut handles: ResMut<PavementHandles>,
    mut inspection_mats: ResMut<Assets<InspectionMaterial>>,
    pavement_entities: Query<(Entity, &Mesh3d, &MeshMaterial3d<PavementMaterial>), With<PavementMeshTag>>,
) {
    let desired: Option<ActivePavementInspection> = if rig.active_film_aov != FilmAovMode::None {
        Some(ActivePavementInspection::Film(rig.active_film_aov))
    } else {
        match rig.effective_pass {
            ReplayPass::Clay | ReplayPass::Normals | ReplayPass::Wireframe => {
                Some(ActivePavementInspection::Game(rig.effective_pass))
            }
            _ => None,
        }
    };
    if handles.active_inspection == desired {
        return;
    }

    for clone in handles.wireframe_clones.drain(..) {
        if let Ok(mut ec) = commands.get_entity(clone) {
            ec.despawn();
        }
    }
    for (entity, mat_h) in handles.saved_materials.drain(..) {
        if let Ok(mut ec) = commands.get_entity(entity) {
            ec.remove::<MeshMaterial3d<InspectionMaterial>>()
                .insert(MeshMaterial3d(mat_h));
        }
    }
    for h in handles.ephemeral_inspection_handles.drain(..) {
        inspection_mats.remove(h.id());
    }
    handles.active_inspection = desired;

    let Some(pass) = desired else {
        return;
    };
    let (mode_f, edge_mode_opt) = match pass {
        ActivePavementInspection::Game(ReplayPass::Clay) => (0.0, None),
        ActivePavementInspection::Game(ReplayPass::Normals) => (1.0, None),
        ActivePavementInspection::Game(ReplayPass::Wireframe) => (2.0, Some(3.0)),
        ActivePavementInspection::Film(FilmAovMode::Albedo) => (4.0, None),
        ActivePavementInspection::Film(FilmAovMode::FilmNormals) => (5.0, None),
        ActivePavementInspection::Film(FilmAovMode::SelectiveClayBeat4) => (6.0, None),
        ActivePavementInspection::Film(FilmAovMode::SelectiveClayBeat5) => (7.0, None),
        ActivePavementInspection::Film(FilmAovMode::FirstBounce) => (8.0, None),
        ActivePavementInspection::Film(FilmAovMode::WireframeLattice) => (9.0, Some(10.0)),
        _ => (0.0, None),
    };
    let c = rig.survey_bearing.cos();
    let s = rig.survey_bearing.sin();
    // Pavement ribbon meshes carry custom SURVEY/CONTACT/SOIL attributes — set high bit (0x80)
    // so they never collide with StandardMaterial/FoliageMistMaterial layouts in InspectionMaterial.
    let pavement_mask = pavement_entities
        .iter()
        .next()
        .map(|(_, m, _)| mesh_inspection_attr_mask(meshes.get(&m.0)) | 0x80)
        .unwrap_or(0x81);
    let base_u = crate::post_and_passes::InspectionUniform {
        inv_body: rig.inv_body_matrix,
        mist_bounds: mist.bounds,
        sky_color: Vec4::new(SKY_LINEAR.x, SKY_LINEAR.y, SKY_LINEAR.z, mist.enabled),
        bearing_mode: Vec4::new(c, s, 0.5, mode_f),
        flags: Vec4::ZERO,
        albedo_color: Vec4::new(0.068, 0.072, 0.074, 0.0),
        surface_params: Vec4::new(0.42, 0.0, 0.0, 7.0),
    };
    let solid = inspection_mats.add(InspectionMaterial {
        uniforms: base_u,
        cutout_tex: mist.white_fallback.clone(),
        mist_tex: mist.image.clone(),
        wireframe_edges: false,
        attr_mask: pavement_mask,
    });
    handles.ephemeral_inspection_handles.push(solid.clone());
    let edges = edge_mode_opt.map(|em| {
        let eh = inspection_mats.add(InspectionMaterial {
            uniforms: crate::post_and_passes::InspectionUniform {
                bearing_mode: Vec4::new(c, s, 0.5, em),
                ..base_u
            },
            cutout_tex: mist.white_fallback.clone(),
            mist_tex: mist.image.clone(),
            wireframe_edges: true,
            attr_mask: pavement_mask,
        });
        handles.ephemeral_inspection_handles.push(eh.clone());
        eh
    });

    for (entity, mesh, mat_h) in &pavement_entities {
        handles.saved_materials.push((entity, mat_h.0.clone()));
        commands
            .entity(entity)
            .remove::<MeshMaterial3d<PavementMaterial>>()
            .insert(MeshMaterial3d(solid.clone()));
        if let Some(ref edge_h) = edges {
            let clone = commands
                .spawn((
                    Mesh3d(mesh.0.clone()),
                    MeshMaterial3d(edge_h.clone()),
                    Transform::IDENTITY,
                    NoFrustumCulling,
                ))
                .id();
            commands.entity(entity).add_child(clone);
            handles.wireframe_clones.push(clone);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-frame TyreSpray ballistic particle simulation (`pavement-spray.ts`)
// ---------------------------------------------------------------------------

fn update_tyre_spray(
    car_state: Res<CarState>,
    settings: Res<Settings>,
    rig: Res<CameraRigState>,
    mut spray: ResMut<TyreSprayState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut vis_q: Query<&mut Visibility>,
) {
    let reflective = matches!(
        rig.effective_pass,
        ReplayPass::Regular | ReplayPass::Road | ReplayPass::Droplets
    ) && !rig.is_orbit;

    let elapsed = car_state.time - spray.stamp;
    if elapsed < 0.0 || elapsed > 0.16 || car_state.resets != spray.resets {
        for slot in &mut spray.slots {
            slot.life = 0.0;
        }
        spray.rem = [0.0; 4];
    }
    spray.resets = car_state.resets;
    spray.stamp = car_state.time;
    let dt = elapsed.clamp(0.0, 0.07);

    if dt > 0.0 {
        let cos = car_state.yaw.cos();
        let sin = car_state.yaw.sin();
        let amount = match settings.quality {
            Quality::Low => 0.44,
            Quality::Medium => 0.76,
            Quality::High => 1.0,
        };

        for i in 0..4 {
            let w = car_state.wheels[i];
            let speed = ((car_state.speed + 0.15 * w.rim_speed.abs()) / 26.0).min(1.25);
            if w.load <= 0.0 || speed < 0.08 {
                continue;
            }
            let side = if i % 2 == 0 { -1.0 } else { 1.0 };
            let axle = if i < 2 { 1.22 } else { -1.22 };
            let water = w.puddle;
            let x = car_state.x + cos * 0.74 * side + sin * axle;
            let z = car_state.z + sin * 0.74 * side - cos * axle;
            let y = car_state.y
                + car_state.pitch.sin() * axle
                + car_state.roll.sin() * 0.74 * side
                + w.spring;

            spray.rem[i] += dt * speed * amount * (194.0 + water * 1240.0 + w.gravel * 217.0);
            while spray.rem[i] >= 1.0 {
                spray.rem[i] -= 1.0;
                let bow = i < 2 && spray.dice() < 0.46 * water;
                let a = spray.dice();
                let mist = spray.dice() < 0.35;
                let r1 = spray.dice();
                let r2 = spray.dice();
                let r3 = spray.dice();
                let r4 = spray.dice();
                let r5 = spray.dice();
                let r6 = spray.dice();
                let r7 = spray.dice();
                let r8 = spray.dice();
                let r9 = spray.dice();
                let r10 = spray.dice();

                let lateral = side * (0.62 + r1 * (3.16 + water * 4.41)) * if bow { 0.46 } else { 1.0 };
                let forward = if bow {
                    2.7 + r2 * 7.1
                } else {
                    -car_state.speed * (0.51 + r2 * 0.67)
                };

                let idx = spray.index;
                spray.index = (spray.index + 1) % SPRAY_CAPACITY;
                let p = &mut spray.slots[idx];
                p.x = x + cos * side * (0.062 + 0.11 * r3) + sin * if bow { 0.22 } else { -0.12 };
                p.z = z + sin * side * (0.062 + 0.11 * r4) - cos * if bow { 0.22 } else { -0.12 };
                p.base = y;
                p.y = y + 0.024 + r5 * 0.083;
                p.vx = car_state.vx + sin * forward + cos * lateral;
                p.vz = car_state.vz - cos * forward + sin * lateral;
                p.vy = (0.7 + a * (1.36 + water * if bow { 7.3 } else { 4.1 }) + w.gravel * 1.05)
                    * speed.sqrt();
                p.t = -dt * r6;
                p.life = 0.29 + 0.25 * r7 + water * 0.18;
                p.mist = if mist { 1.0 } else { 0.0 };
                p.w = if mist {
                    0.051 + r8 * 0.083
                } else {
                    0.0013 + 0.0046 * r8
                };
                p.dirt = w.gravel * (0.62 + 0.38 * r9);
                p.alpha = (if mist {
                    0.049 + 0.094 * water
                } else {
                    0.53 + 0.24 * water
                }) * (speed * 1.95).min(1.0);
                p.light = 0.69 + r10 * 0.64;
            }
        }
    }

    // Integrate & rebuild billboard quads in world space oriented along screen-projected velocity.
    let cam_rot = rig.active_camera_transform.rotation;
    let cam_right = cam_rot * Vec3::X;
    let cam_up = cam_rot * Vec3::Y;
    let view_mat = rig.active_camera_transform.to_matrix().inverse();

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let cam_pos = rig.active_camera_transform.translation;

    for p in &mut spray.slots {
        if p.life <= 0.0 {
            continue;
        }
        if dt > 0.0 {
            let delta = dt + p.t.min(0.0);
            p.t += dt;
            p.x += p.vx * delta;
            p.z += p.vz * delta;
            p.y += p.vy * delta;
            p.vy -= delta * (9.81 - p.mist * 5.8);
            let drag = 1.0 - delta * (0.32 + p.mist * 1.61);
            p.vx *= drag;
            p.vz *= drag;
            if p.t >= p.life || p.y < p.base - 0.08 {
                p.life = 0.0;
                continue;
            }
        }

        let age = (p.t / p.life).clamp(0.0, 1.0);
        let radius = (p.w + p.mist * age * 0.44) as f32;
        let rel_vel = Vec3::new(
            (p.vx - car_state.vx) as f32,
            (p.vy - car_state.vy) as f32,
            (p.vz - car_state.vz) as f32,
        );
        let is_mist = p.mist > 0.5;
        let stretch_k = if is_mist { 0.013_f32 } else { 0.0042_f32 };
        let v_view = view_mat.transform_vector3(rel_vel);
        let dir2 = Vec2::new(v_view.x + 0.0001, v_view.y);
        let dir_len = dir2.length();
        let axis = dir2 / dir_len.max(1e-5);
        let perp = Vec2::new(-axis.y, axis.x);
        let rx = radius + stretch_k * dir_len;
        let ry = radius;

        let centre = Vec3::new(p.x as f32, p.y as f32, p.z as f32);
        let ax_w = cam_right * (axis.x * rx) + cam_up * (axis.y * rx);
        let pp_w = cam_right * (perp.x * ry) + cam_up * (perp.y * ry);

        let water_col = Vec3::new(0.704, 0.77, 0.782);
        let dirt_col = Vec3::new(0.104, 0.071, 0.045);
        let mut rgb = water_col.lerp(dirt_col, p.dirt as f32) * (p.light as f32);
        // Apply per-particle `forestMist` veil so distant spray fades seamlessly into Kestrel Forest fog.
        let dist = (centre - cam_pos).length();
        let opt = (dist - 1.8).max(0.0) * 0.0165;
        let veil = (1.0 - (-(opt * opt)).exp()).clamp(0.0, 1.0);
        rgb = rgb.lerp(SKY_LINEAR, veil);
        let alpha = (p.alpha * (1.0 - age)) as f32;

        let base_v = positions.len() as u32;
        let corners = [
            centre - ax_w - pp_w,
            centre + ax_w - pp_w,
            centre + ax_w + pp_w,
            centre - ax_w + pp_w,
        ];
        // Left half of 128x64 atlas = crisp circular droplet; right half = Gaussian eddy mist.
        let (u0, u1) = if is_mist { (0.5, 1.0) } else { (0.0, 0.5) };
        let quad_uvs = [[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]];
        for (c, q_uv) in corners.into_iter().zip(quad_uvs) {
            positions.push(c.to_array());
            normals.push([0.0, 1.0, 0.0]);
            uvs.push(q_uv);
            colors.push([rgb.x, rgb.y, rgb.z, alpha]);
        }
        indices.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 2,
            base_v,
            base_v + 2,
            base_v + 3,
        ]);
    }

    let has_particles = !indices.is_empty();
    if let Ok(mut vis) = vis_q.get_mut(spray.entity) {
        *vis = if reflective && has_particles {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }

    if has_particles && let Some(mut mesh) = meshes.get_mut(&spray.mesh) {
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        mesh.insert_indices(Indices::U32(indices));
    }
}

pub struct PavementPlugin;

impl Plugin for PavementPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            MaterialPlugin::<PavementMaterial>::default(),
            ExtractComponentPlugin::<PavementMirrorView>::default(),
            ExtractResourcePlugin::<PavementMirrorExtract>::default(),
        ))
        .add_systems(
            Startup,
            setup_pavement.after(crate::post_and_passes::RenderingRigSetup),
        )
        .add_systems(Update, generate_pending_tile_mipmaps)
        .add_systems(
            PostUpdate,
            (
                update_pavement_and_mirror
                    .after(CameraRigUpdate)
                    .before(TransformSystems::Propagate)
                    .before(CameraUpdateSystems),
                sync_pavement_inspection.after(CameraRigUpdate),
                update_tyre_spray.after(CameraRigUpdate),
            ),
        );

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_systems(RenderStartup, init_mirror_mip_pipeline)
                .add_systems(
                    Core3d,
                    downsample_pavement_mirror.in_set(Core3dSystems::PostProcess),
                );
        }
    }
}
