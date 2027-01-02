//! Live GPU windscreen droplet/mud/wiper compute pass (`droplet_compute.wgsl`),
//! Snell-refraction lens stamps (`droplet_lens.wgsl` via `Transmissive3d`),
//! droplet mask pass, rain streaks, wiper assembly, and cracked glass.
//! Reference: `reference/game/src/view/{weather,drop-field,drop-lenses}.ts`

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::NoFrustumCulling;
use bevy::image::{ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::material::AlphaMode;
use bevy::mesh::{Indices, MeshVertexAttribute, MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{
    storage_buffer, texture_2d, texture_storage_2d, uniform_buffer,
};
use bevy::render::render_resource::{
    AsBindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferDescriptor, BufferUsages, CachedComputePipelineId, CommandEncoderDescriptor,
    ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, PipelineCache,
    RenderPipelineDescriptor, ShaderStages, ShaderType, SpecializedMeshPipelineError,
    StorageTextureAccess, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    UniformBuffer, VertexFormat,
};
use bevy::render::renderer::{RenderDevice, RenderGraph, RenderGraphSystems, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::{Shader, ShaderRef};
use bevy::transform::TransformSystems;

use crate::post_and_passes::{
    CameraRigState, CameraRigUpdate, FilmRenderOverride, HideOnInspection, WorldOnly,
};
use crate::types::{CarState, GameMode, Quality, ReplayPass, Settings};

// ---------------------------------------------------------------------------
// Slanted-pane & GPU particle buffer constants (`drop-field.ts`)
// ---------------------------------------------------------------------------

pub const PANE_HEIGHT: f32 = 0.8330216; // hypot(0.545, 0.63)
pub const WIPER_HEEL: f32 = 0.095;
pub const WIPER_TOE: f32 = 0.701;

pub const FIELD_WIDTH: u32 = 128;
pub const FIELD_ROWS: u32 = 120;
pub const FIELD_SLOTS: u32 = FIELD_WIDTH * FIELD_ROWS; // 15,360
pub const FIELD_SILT: u32 = 8 * FIELD_WIDTH; // 1,024
pub const FIELD_RAIN: u32 = FIELD_SLOTS - FIELD_SILT; // 14,336

/// Custom per-quad stamp index attribute (`@location(2)` in `droplet_lens.wgsl`).
pub const ATTRIBUTE_STAMP_INDEX: MeshVertexAttribute =
    MeshVertexAttribute::new("DropletStampIndex", 988540911, VertexFormat::Uint32);

// ---------------------------------------------------------------------------
// Deterministic Mulberry32 / LCG helper matching `shapes.ts::seeded`
// ---------------------------------------------------------------------------

struct SeededRng(u32);

impl SeededRng {
    fn new(seed: u32) -> Self {
        Self(seed)
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 as f32) / 4294967296.0
    }
}

// ---------------------------------------------------------------------------
// GPU Compute Params & Ping-Pong Resource (`droplet_compute.wgsl`)
// ---------------------------------------------------------------------------

#[derive(ShaderType, Debug, Clone, Copy, Default)]
pub struct DropFieldUniforms {
    pub spawn: Vec4,
    pub blade: Vec4,
    pub car: Vec4,
    pub event: Vec4,
    pub budget: Vec4,
}

#[derive(Resource, ExtractResource, Clone)]
#[extract_app(RenderApp)]
pub struct DropFieldExtract {
    pub uniforms: DropFieldUniforms,
    pub source_image: Handle<Image>,
    pub dest_image: Handle<Image>,
    pub should_step: bool,
    pub compute_ready: Arc<AtomicBool>,
    pub dispatched_steps: Arc<AtomicU64>,
}

#[derive(Resource)]
struct DropFieldSimState {
    pages: [Handle<Image>; 2],
    page: usize,
    old_time: f64,
    old_angle: f64,
    old_mud: f64,
    rain_head: u32,
    soil_head: u32,
    rain_carry: f64,
    mud_carry: f64,
    rain_slots: u32,
    last_title: bool,
    last_replay: bool,
    steps: u64,
    seeded_on_gpu: bool,
    compute_ready: Arc<AtomicBool>,
    dispatched_steps: Arc<AtomicU64>,
    lens_material: Handle<DropletLensMaterial>,
    lens_mesh: Handle<Mesh>,
    last_index_count: usize,
}

// ---------------------------------------------------------------------------
// DropletLensMaterial (`assets/shaders/droplet_lens.wgsl`)
// ---------------------------------------------------------------------------

#[derive(ShaderType, Debug, Clone, Copy)]
pub struct DropletLensUniform {
    /// `(mask [0|1], low_quality [0|1], rain_slots, film_mode [0|1])`
    pub params: Vec4,
    /// `(wiper_angle_rad, blade_side [-1|1], blade_speed_norm [0..1], mud_silt [0..1])`
    pub blade_info: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct DropletLensMaterial {
    #[uniform(0)]
    pub uniforms: DropletLensUniform,
    #[texture(1, sample_type = "float", filterable = false)]
    pub state_tex: Handle<Image>,
}

impl Material for DropletLensMaterial {
    fn vertex_shader() -> ShaderRef {
        "shaders/droplet_lens.wgsl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "shaders/droplet_lens.wgsl".into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Blend
    }

    fn reads_view_transmission_texture(&self) -> bool {
        true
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
            Mesh::ATTRIBUTE_UV_0.at_shader_location(1),
            ATTRIBUTE_STAMP_INDEX.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = None;
        if let Some(ds) = descriptor.depth_stencil.as_mut() {
            ds.depth_write_enabled = Some(false);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RenderApp GPU Compute Pipeline for `droplet_compute.wgsl`
// ---------------------------------------------------------------------------

#[derive(Resource)]
struct DropFieldComputePipeline {
    _shader: Handle<Shader>,
    layout: BindGroupLayoutDescriptor,
    advance_id: CachedComputePipelineId,
    uniform_buf: UniformBuffer<DropFieldUniforms>,
    stats_buf: Buffer,
}

fn init_drop_field_compute(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "droplet_compute_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::WriteOnly),
                uniform_buffer::<DropFieldUniforms>(false),
                storage_buffer::<Vec<Vec4>>(false),
            ),
        ),
    );

    let shader: Handle<Shader> = asset_server.load("shaders/droplet_compute.wgsl");
    let advance_id = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("droplet_advance_compute".into()),
        layout: vec![layout.clone()],
        immediate_size: 0,
        shader: shader.clone(),
        shader_defs: Vec::new(),
        entry_point: Some("advance_droplets".into()),
        zero_initialize_workgroup_memory: false,
        constants: Vec::new(),
    });

    let stats_buf = render_device.create_buffer(&BufferDescriptor {
        label: Some("droplet_stats_buffer"),
        size: (FIELD_WIDTH as u64) * 8 * 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    commands.insert_resource(DropFieldComputePipeline {
        _shader: shader,
        layout,
        advance_id,
        uniform_buf: UniformBuffer::default(),
        stats_buf,
    });
}

fn prepare_drop_field_uniforms(
    extract: Option<Res<DropFieldExtract>>,
    mut pipe: Option<ResMut<DropFieldComputePipeline>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let (Some(extract), Some(ref mut pipe)) = (extract, pipe.as_mut()) else {
        return;
    };
    pipe.uniform_buf.set(extract.uniforms);
    pipe.uniform_buf.write_buffer(&render_device, &render_queue);
}

fn dispatch_drop_field_compute(
    extract: Option<Res<DropFieldExtract>>,
    pipe: Option<Res<DropFieldComputePipeline>>,
    pipeline_cache: Res<PipelineCache>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let (Some(extract), Some(pipe)) = (extract, pipe) else {
        return;
    };
    let Some(compute_pipeline) = pipeline_cache.get_compute_pipeline(pipe.advance_id) else {
        return;
    };
    let (Some(src_img), Some(dst_img), Some(u_binding)) = (
        gpu_images.get(&extract.source_image),
        gpu_images.get(&extract.dest_image),
        pipe.uniform_buf.binding(),
    ) else {
        return;
    };
    extract.compute_ready.store(true, Ordering::Release);
    if !extract.should_step {
        return;
    }

    let layout = pipeline_cache.get_bind_group_layout(&pipe.layout);
    let bind_group = render_device.create_bind_group(
        "droplet_compute_bg",
        &layout,
        &BindGroupEntries::sequential((
            &src_img.texture_view,
            &dst_img.texture_view,
            u_binding,
            pipe.stats_buf.as_entire_binding(),
        )),
    );

    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("droplet_compute_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("droplet_advance_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(compute_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(FIELD_WIDTH / 8, FIELD_ROWS / 8, 1);
    }
    render_queue.submit([encoder.finish()]);
    extract.dispatched_steps.fetch_add(1, Ordering::AcqRel);
}

// ---------------------------------------------------------------------------
// Windscreen scene components & geometry builders (`weather.ts`)
// ---------------------------------------------------------------------------

#[derive(Component)]
struct WindscreenRoot;

#[derive(Component)]
struct WiperBladePivot;

#[derive(Component)]
struct WindscreenCrack;

#[derive(Component)]
struct WindscreenMaskPlate;

#[derive(Component)]
struct RainVolume {
    heads: Vec<Vec3>,
    tails: Vec<Vec3>,
    mesh: Handle<Mesh>,
    t: f32,
    previous_cam: Vec3,
    initialized: bool,
}

fn build_ping_pong_image(images: &mut Assets<Image>) -> Handle<Image> {
    let pixel_count = (FIELD_WIDTH * FIELD_ROWS * 3) as usize;
    let mut img = Image::new(
        Extent3d {
            width: FIELD_WIDTH,
            height: FIELD_ROWS * 3,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0u8; pixel_count * 16],
        TextureFormat::Rgba32Float,
        RenderAssetUsages::default(),
    );
    img.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING | TextureUsages::COPY_DST;
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    });
    images.add(img)
}

fn build_lens_stamps_mesh(stamp_count: u32) -> Mesh {
    // Prepend 1 full-windscreen quad (`stamp_index = 0xFFFFFFFE`) for the polar wiper blade
    // residue/smear wave & leading meniscus (`rain.cpp:193-253, 801-815`) before droplet stamps.
    let total_quads = (stamp_count as usize) + 1;
    let mut positions = Vec::with_capacity(total_quads * 4);
    let mut uvs = Vec::with_capacity(total_quads * 4);
    let mut stamps = Vec::with_capacity(total_quads * 4);
    let mut indices = Vec::with_capacity(total_quads * 6);

    // Quad 0: polar wiper smear & blade lip wave.
    positions.extend_from_slice(&[
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ]);
    uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    stamps.extend_from_slice(&[0xFFFF_FFFEu32; 4]);
    indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);

    for i in 0..stamp_count {
        let base = (i + 1) * 4;
        positions.extend_from_slice(&[
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        stamps.extend_from_slice(&[i, i, i, i]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(ATTRIBUTE_STAMP_INDEX, stamps);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn build_mask_plate_mesh() -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_POSITION,
        vec![
            [-0.812, 0.006, -0.001],
            [0.662, 0.006, -0.001],
            [0.593, PANE_HEIGHT - 0.005, -0.001],
            [-0.743, PANE_HEIGHT - 0.005, -0.001],
        ],
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; 4]);
    mesh.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));
    mesh
}

fn build_fracture_mesh() -> Mesh {
    let mut rng = SeededRng::new(0x614482);
    let mut points: Vec<[f32; 3]> = Vec::new();
    let centre = Vec3::new(0.383, 0.237, 0.002);

    fn branch(
        rng: &mut SeededRng,
        points: &mut Vec<[f32; 3]>,
        start: Vec3,
        heading: f32,
        count: usize,
        scale: f32,
    ) {
        let mut p = start;
        for _ in 0..count {
            let a = heading + (rng.next_f32() - 0.5) * 0.69;
            let l = (0.004 + rng.next_f32() * 0.026) * scale;
            let q = p + Vec3::new(l * a.cos(), l * a.sin(), 0.0);
            points.push(p.to_array());
            points.push(q.to_array());
            if scale > 0.7 && rng.next_f32() < 0.25 {
                let da = if rng.next_f32() > 0.5 { 0.68 } else { -0.71 };
                branch(rng, points, q, a + da, 3, 0.47);
            }
            p = q;
        }
    }

    for i in 0..12 {
        let h = (i as f32) * 0.5236 + rng.next_f32() * 0.24;
        let cnt = 4 + (rng.next_f32() * 7.0).floor() as usize;
        branch(&mut rng, &mut points, centre, h, cnt, 1.0);
    }

    let mut mesh = Mesh::new(PrimitiveTopology::LineList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, points);
    mesh
}

fn spawn_bar(
    commands: &mut Commands,
    parent: Entity,
    meshes: &mut Assets<Mesh>,
    mat: Handle<StandardMaterial>,
    a: Vec3,
    b: Vec3,
    r: f32,
) {
    let axis = b - a;
    let len = axis.length().max(1e-5);
    let rot = Quat::from_rotation_arc(Vec3::Y, axis / len);
    let mid = (a + b) * 0.5;
    let child = commands
        .spawn((
            Mesh3d(meshes.add(Cylinder::new(r, len))),
            MeshMaterial3d(mat),
            Transform::from_translation(mid).with_rotation(rot),
        ))
        .id();
    commands.entity(parent).add_child(child);
}

fn setup_windscreen_and_rain(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut lens_mats: ResMut<Assets<DropletLensMaterial>>,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
) {
    let page0 = build_ping_pong_image(&mut images);
    let page1 = build_ping_pong_image(&mut images);

    let lens_material = lens_mats.add(DropletLensMaterial {
        uniforms: DropletLensUniform {
            params: Vec4::new(0.0, 0.0, FIELD_RAIN as f32, 0.0),
            blade_info: Vec4::new(0.0, 1.0, 0.0, 0.0),
        },
        state_tex: page0.clone(),
    });
    let lens_mesh = meshes.add(build_lens_stamps_mesh(FIELD_SLOTS * 2));

    let root = commands
        .spawn((
            Name::new("WindscreenGlass"),
            WindscreenRoot,
            Transform::from_xyz(0.075, 0.895, -0.88)
                .with_rotation(Quat::from_rotation_x(0.63_f32.atan2(0.545))),
            Visibility::Visible,
        ))
        .id();

    // Droplet refraction lens stamps (hidden on Clay/Normals/Wireframe).
    let stamps = commands
        .spawn((
            Name::new("WindscreenDropletLenses"),
            HideOnInspection,
            Mesh3d(lens_mesh.clone()),
            MeshMaterial3d(lens_material.clone()),
            Transform::IDENTITY,
            NoFrustumCulling,
        ))
        .id();
    commands.entity(root).add_child(stamps);

    // Droplet diagnostic backing plate (`0x0c171b`).
    // Drawn as `AlphaMode::Opaque` so it renders in `Opaque3d` strictly BEFORE `Transmissive3d`
    // (`DropletLensMaterial`) and occludes outside rain streaks behind the dark windscreen plate.
    let plate_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb_u8(0x0c, 0x17, 0x1b),
        unlit: true,
        alpha_mode: AlphaMode::Opaque,
        cull_mode: None,
        ..default()
    });
    let plate = commands
        .spawn((
            Name::new("WindscreenMaskPlate"),
            WindscreenMaskPlate,
            HideOnInspection,
            Mesh3d(meshes.add(build_mask_plate_mesh())),
            MeshMaterial3d(plate_mat),
            Transform::IDENTITY,
            Visibility::Hidden,
        ))
        .id();
    commands.entity(root).add_child(plate);

    // Impact fracture crack lines (visible when `damage > 0`).
    let crack_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgba_u8(0xe3, 0xec, 0xf1, 189),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    let crack = commands
        .spawn((
            Name::new("WindscreenFracture"),
            WindscreenCrack,
            HideOnInspection,
            Mesh3d(meshes.add(build_fracture_mesh())),
            MeshMaterial3d(crack_mat),
            Transform::IDENTITY,
            Visibility::Hidden,
        ))
        .id();
    commands.entity(root).add_child(crack);

    // Articulated wiper blade & linkage (`weather.ts::assembly` — remains visible during inspection!).
    let blade = commands
        .spawn((
            Name::new("WiperBladeAssembly"),
            WiperBladePivot,
            Transform::IDENTITY,
            Visibility::Inherited,
        ))
        .id();
    commands.entity(root).add_child(blade);

    // Exact Three.js `shapes.ts::gray()` (`MeshLambertNodeMaterial` — pure diffuse, zero metallic/specular).
    let rubber = std_mats.add(StandardMaterial {
        base_color: Color::srgb_u8(0x07, 0x10, 0x14),
        perceptual_roughness: 1.0,
        metallic: 0.0,
        reflectance: 0.0,
        ..default()
    });
    let steel = std_mats.add(StandardMaterial {
        base_color: Color::srgb_u8(0x17, 0x21, 0x28),
        perceptual_roughness: 1.0,
        metallic: 0.0,
        reflectance: 0.0,
        ..default()
    });
    let pin = std_mats.add(StandardMaterial {
        base_color: Color::srgb_u8(0x41, 0x4c, 0x53),
        perceptual_roughness: 1.0,
        metallic: 0.0,
        reflectance: 0.0,
        ..default()
    });

    let add_box = |cmds: &mut Commands,
                   meshes: &mut Assets<Mesh>,
                   mat: Handle<StandardMaterial>,
                   pos: Vec3,
                   size: Vec3| {
        let c = cmds
            .spawn((
                Mesh3d(meshes.add(Cuboid::new(size.x, size.y, size.z))),
                MeshMaterial3d(mat),
                Transform::from_translation(pos),
            ))
            .id();
        cmds.entity(blade).add_child(c);
    };

    add_box(
        &mut commands,
        &mut meshes,
        rubber.clone(),
        Vec3::new(0.0, (WIPER_HEEL + WIPER_TOE) * 0.5, -0.004),
        Vec3::new(0.011, WIPER_TOE - WIPER_HEEL, 0.009),
    );
    add_box(
        &mut commands,
        &mut meshes,
        steel.clone(),
        Vec3::new(0.0, 0.395, -0.012),
        Vec3::new(0.008, 0.51, 0.008),
    );
    for y in [0.236_f32, 0.556] {
        for s in [-1.0_f32, 1.0] {
            spawn_bar(
                &mut commands,
                blade,
                &mut meshes,
                steel.clone(),
                Vec3::new(0.0, y, -0.021),
                Vec3::new(0.0, y + s * 0.101, -0.013),
                0.004,
            );
        }
        spawn_bar(
            &mut commands,
            blade,
            &mut meshes,
            steel.clone(),
            Vec3::new(0.0, y, -0.021),
            Vec3::new(0.0, 0.394, -0.031),
            0.004,
        );
        spawn_bar(
            &mut commands,
            blade,
            &mut meshes,
            pin.clone(),
            Vec3::new(0.0, y, -0.019),
            Vec3::new(0.006, y, -0.019),
            0.003,
        );
    }
    let hub = commands
        .spawn((
            Mesh3d(meshes.add(Sphere::new(1.0))),
            MeshMaterial3d(rubber),
            Transform::from_xyz(0.0, 0.013, -0.007).with_scale(Vec3::new(0.014, 0.034, 0.021)),
        ))
        .id();
    commands.entity(blade).add_child(hub);

    spawn_bar(
        &mut commands,
        blade,
        &mut meshes,
        steel.clone(),
        Vec3::new(0.0, 0.017, -0.015),
        Vec3::new(0.039, 0.083, -0.032),
        0.008,
    );
    spawn_bar(
        &mut commands,
        blade,
        &mut meshes,
        steel.clone(),
        Vec3::new(0.039, 0.083, -0.032),
        Vec3::new(0.009, 0.39, -0.034),
        0.006,
    );
    add_box(
        &mut commands,
        &mut meshes,
        steel,
        Vec3::new(0.006, 0.39, -0.03),
        Vec3::new(0.018, 0.057, 0.017),
    );

    // Rain volume (`weather.ts::Rain`, 3800 seeded streaks wrapping in 36x18x36 m volume).
    let mut rng = SeededRng::new(546729);
    let mut heads = Vec::with_capacity(3800);
    let mut tails = Vec::with_capacity(3800);
    for _ in 0..3800 {
        let x = rng.next_f32() * 36.0;
        let y = rng.next_f32() * 18.0;
        let z = rng.next_f32() * 36.0;
        let h = 0.08 + rng.next_f32() * 0.153;
        heads.push(Vec3::new(x, y, z));
        tails.push(Vec3::new(-0.114 * h, h, 0.046 * h));
    }
    let mut rain_mesh = Mesh::new(PrimitiveTopology::LineList, RenderAssetUsages::default());
    rain_mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0_f32; 3]; 7600]);
    rain_mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.0_f32, 1.0, 1.0, 0.16]; 7600]);
    let rain_mesh_handle = meshes.add(rain_mesh);
    // Soft alpha 0.16 modulated per-vertex by `smoothstep(1.92, 3.75, dist)` (`weather.ts:29,35`).
    let rain_mat = std_mats.add(StandardMaterial {
        base_color: Color::srgb_u8(0xd9, 0xe3, 0xe4),
        unlit: true,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    commands.spawn((
        Name::new("SS4RainVolume"),
        WorldOnly,
        HideOnInspection,
        RainVolume {
            heads,
            tails,
            mesh: rain_mesh_handle.clone(),
            t: 0.0,
            previous_cam: Vec3::ZERO,
            initialized: false,
        },
        Mesh3d(rain_mesh_handle),
        MeshMaterial3d(rain_mat),
        Transform::IDENTITY,
        NoFrustumCulling,
    ));

    let compute_ready = Arc::new(AtomicBool::new(false));
    let dispatched_steps = Arc::new(AtomicU64::new(0));

    commands.insert_resource(DropFieldExtract {
        uniforms: DropFieldUniforms::default(),
        source_image: page0.clone(),
        dest_image: page1.clone(),
        should_step: false,
        compute_ready: compute_ready.clone(),
        dispatched_steps: dispatched_steps.clone(),
    });

    commands.insert_resource(DropFieldSimState {
        pages: [page0, page1],
        page: 0,
        old_time: -1.0,
        old_angle: 0.0,
        old_mud: 0.0,
        rain_head: 0,
        soil_head: 0,
        rain_carry: 0.0,
        mud_carry: 0.0,
        rain_slots: FIELD_RAIN,
        last_title: true,
        last_replay: false,
        steps: 0,
        seeded_on_gpu: false,
        compute_ready,
        dispatched_steps,
        lens_material,
        lens_mesh,
        last_index_count: ((FIELD_SLOTS as usize) * 2 + 1) * 6,
    });
}

// ---------------------------------------------------------------------------
// Per-frame windscreen & rain update (`drop-field.ts`, `drop-lenses.ts`, `weather.ts`)
// ---------------------------------------------------------------------------

#[inline]
fn smoothstep_f32(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn update_windscreen_and_rain(
    time: Res<Time>,
    mode: Res<State<GameMode>>,
    car_state: Res<CarState>,
    settings: Res<Settings>,
    rig: Res<CameraRigState>,
    film_override: Option<Res<FilmRenderOverride>>,
    mut sim: ResMut<DropFieldSimState>,
    mut extract: ResMut<DropFieldExtract>,
    mut lens_mats: ResMut<Assets<DropletLensMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut root_q: Query<(&mut Transform, &mut Visibility), With<WindscreenRoot>>,
    mut blade_q: Query<&mut Transform, (With<WiperBladePivot>, Without<WindscreenRoot>)>,
    mut crack_q: Query<&mut Visibility, (With<WindscreenCrack>, Without<WindscreenRoot>, Without<WindscreenMaskPlate>)>,
    mut plate_q: Query<&mut Visibility, (With<WindscreenMaskPlate>, Without<WindscreenRoot>, Without<WindscreenCrack>)>,
    mut rain_q: Query<(&mut RainVolume, &mut Transform, &mut Visibility), (Without<WindscreenRoot>, Without<WiperBladePivot>, Without<WindscreenCrack>, Without<WindscreenMaskPlate>)>,
) {
    let dt_wall = time.delta_secs();
    let is_film = *mode.get() == GameMode::Film;
    let is_replay = *mode.get() == GameMode::Replay;
    let is_title = rig.is_title_shot;
    let is_mask = rig.effective_pass == ReplayPass::Droplets;
    let hide_glass = is_film
        && film_override
            .as_deref()
            .is_some_and(|o| o.hide_windscreen_and_wiper);
    let hide_rain = is_film
        && film_override
            .as_deref()
            .is_some_and(|o| o.hide_rain_volume);
    // Enable live windscreen glass, droplets, and wiper on BOTH onboard gameplay/replay
    // AND onboard Film road beats (hidden on macro/exterior/studio views via FilmRenderOverride).
    let is_onboard = (rig.active_shot == "onboard" || (is_film && !rig.is_orbit)) && !hide_glass;

    // Sync windscreen root to vehicle body + local glass plane transform.
    let local_glass = Transform::from_xyz(0.075, 0.895, -0.88)
        .with_rotation(Quat::from_rotation_x(0.63_f32.atan2(0.545)));
    let body_tf = Transform::from_matrix(rig.body_matrix);
    if let Ok((mut root_tf, mut root_vis)) = root_q.single_mut() {
        *root_tf = body_tf * local_glass;
        *root_vis = if is_onboard {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }

    if let Ok(mut blade_tf) = blade_q.single_mut() {
        blade_tf.rotation = Quat::from_rotation_z(-car_state.wiper_angle as f32);
    }

    if !rig.is_diagnostics {
        if let Ok(mut vis) = crack_q.single_mut() {
            *vis = if car_state.damage > 0.0 {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
        if let Ok(mut vis) = plate_q.single_mut() {
            *vis = if is_mask {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
    }

    // Advance DropField GPU compute simulation parameters (`drop-field.ts::update`).
    let s = &car_state;
    let sim_time = s.time;
    let rain_slots = match settings.quality {
        Quality::Low => 64 * FIELD_WIDTH,
        Quality::Medium => 96 * FIELD_WIDTH,
        Quality::High => FIELD_RAIN,
    };

    // Wait until the compute shader pipeline & ping-pong GPU textures are ready before
    // consuming the initial 2520-drop seed frame (fixes frozen-time replay/capture snapshots).
    let gpu_ready = sim.compute_ready.load(Ordering::Acquire);
    let gpu_dispatched = sim.dispatched_steps.load(Ordering::Acquire);
    if gpu_dispatched > 0 {
        sim.seeded_on_gpu = true;
    }

    let reset = !sim.seeded_on_gpu
        || is_title != sim.last_title
        || is_replay != sim.last_replay
        || sim.old_time < 0.0
        || sim_time < sim.old_time
        || sim_time > sim.old_time + 0.3
        || rain_slots != sim.rain_slots;

    let mut blade_side_for_smear: f32 = 1.0;
    let mut blade_speed_for_smear: f32 = 0.0;

    if !gpu_ready {
        // Keep extract pointed at valid pages so RenderApp marks compute_ready=true once compiled.
        extract.should_step = false;
    } else {
        sim.last_title = is_title;
        sim.last_replay = is_replay;

        if reset {
            sim.rain_head = 0;
            sim.soil_head = 0;
            sim.mud_carry = 0.0;
            // Exact `drop-field.ts:288` initial droplet seed (2520 scaled by active budget).
            sim.rain_carry = 2520.0 * (rain_slots as f64) / (FIELD_RAIN as f64);
            sim.old_angle = s.wiper_angle;
            sim.old_time = sim_time;
            sim.old_mud = s.mud;
            sim.rain_slots = rain_slots;
        }

        let dt = sim_time - sim.old_time;
        if !reset && dt <= 0.0 {
            extract.should_step = false;
        } else {
            let eff_dt = if reset { dt.max(0.016) } else { dt };
            let flux = (1250.0 + 54.0 * s.speed)
                * (1.0 + 0.13 * (sim_time * 4.0).cos() + 0.085 * (sim_time * 8.1).sin());
            sim.rain_carry +=
                (flux + 5100.0 * s.puddle) * eff_dt * (rain_slots as f64) / (FIELD_RAIN as f64);
            sim.mud_carry += (s.mud - sim.old_mud).max(0.0) * 30.0;

            // Exact `rain.cpp:113-132` two-pulse slurry mud splash bursts during 10.35..10.59s.
            if is_film && (10.35..10.59).contains(&sim_time) {
                let q = (sim_time - 10.35) / 0.24;
                let p1 = (-((q - 0.11) * 8.0).powi(2)).exp();
                let p2 = 0.56 * (-((q - 0.64) * 10.0).powi(2)).exp();
                let bursts = (1.0 + 8.0 * (p1 + p2)) * (eff_dt * 90.0).clamp(0.5, 4.0);
                sim.mud_carry += bursts;
            }

            let rain = (sim.rain_carry.floor() as u32).min(rain_slots);
            let mud = ((sim.mud_carry.floor() as u32) * 16).min(FIELD_SILT);
            sim.rain_carry -= rain as f64;
            sim.mud_carry -= (mud as f64) / 16.0;

            let delta = s.wiper_angle - sim.old_angle;
            let side = if delta > 0.0 {
                1.0_f32
            } else if delta < 0.0 {
                -1.0_f32
            } else {
                0.0_f32
            };
            if delta.abs() > 1e-5 {
                blade_side_for_smear = side;
                blade_speed_for_smear = ((delta.abs() / eff_dt.max(1e-4)) / 6.16).clamp(0.0, 1.0) as f32;
            }

            let uniforms = DropFieldUniforms {
                spawn: Vec4::new(
                    sim.rain_head as f32,
                    rain as f32,
                    sim.soil_head as f32,
                    mud as f32,
                ),
                blade: Vec4::new(
                    sim.old_angle as f32,
                    s.wiper_angle as f32,
                    side,
                    delta.abs() as f32,
                ),
                car: Vec4::new(
                    eff_dt as f32,
                    ((s.speed / 30.0) * (s.speed / 30.0)) as f32,
                    (s.roll * 1.9) as f32,
                    ((s.load - 1.0).max(0.0) * 0.041) as f32,
                ),
                event: Vec4::new(
                    if reset { 1.0 } else { 0.0 },
                    ((sim_time * 1000.0).round() * 17.0) as f32,
                    if is_film && (10.35..10.59).contains(&sim_time) {
                        1.0
                    } else if s.d < 0.0 {
                        -1.0
                    } else {
                        1.0
                    },
                    s.puddle as f32,
                ),
                budget: Vec4::new(rain_slots as f32, 0.0, 0.0, 0.0),
            };

            sim.rain_head = (sim.rain_head + rain) % rain_slots;
            sim.soil_head = (sim.soil_head + mud) % FIELD_SILT;
            sim.old_angle = s.wiper_angle;
            sim.old_time = sim_time;
            sim.old_mud = s.mud;
            sim.steps += 1;

            let next = 1 - sim.page;
            extract.uniforms = uniforms;
            extract.source_image = sim.pages[sim.page].clone();
            extract.dest_image = sim.pages[next].clone();
            extract.should_step = true;
            sim.page = next;
        }
    }

    // Analytical `rain.cpp:98` wiper velocity fallback for single jumped Film frames (e.g. f0085/f1260)
    // so the polar blade residue/smear wave & meniscus always match the true sweep direction & speed.
    if blade_speed_for_smear <= 0.001 && is_film {
        let omega = std::f64::consts::TAU / 1.3;
        let d_ang = -1.275 * omega * (omega * sim_time + 0.45).sin();
        blade_side_for_smear = if d_ang >= 0.0 { 1.0 } else { -1.0 };
        blade_speed_for_smear = (d_ang.abs() / (1.275 * omega)).clamp(0.0, 1.0) as f32;
    }

    // Update DropletLensMaterial active ping-pong texture, polar smear blade info, and mask uniform.
    if let Some(mut mat) = lens_mats.get_mut(&sim.lens_material) {
        let mud_silt = if is_film && sim_time >= 10.35 && sim_time < 12.6 {
            ((12.6 - sim_time) / 2.25).clamp(0.0, 1.0) as f32 * 0.72 + (s.mud as f32).clamp(0.0, 1.0) * 0.28
        } else {
            (s.mud as f32).clamp(0.0, 1.0)
        };
        mat.uniforms.params = Vec4::new(
            if is_mask { 1.0 } else { 0.0 },
            if settings.quality == Quality::Low { 1.0 } else { 0.0 },
            sim.rain_slots as f32,
            if is_film { 1.0 } else { 0.0 },
        );
        mat.uniforms.blade_info = Vec4::new(
            s.wiper_angle as f32,
            blade_side_for_smear,
            blade_speed_for_smear,
            mud_silt,
        );
        mat.state_tex = sim.pages[sim.page].clone();
    }

    // Keep index buffer sized to `1 (polar smear quad) + (rain_slots + SILT) * 2` quads.
    let active_quads = (sim.rain_slots + FIELD_SILT) * 2 + 1;
    let active_indices = (active_quads as usize) * 6;
    if active_indices != sim.last_index_count {
        sim.last_index_count = active_indices;
        if let Some(mut mesh) = meshes.get_mut(&sim.lens_mesh) {
            let mut ids = Vec::with_capacity(active_indices);
            for i in 0..active_quads {
                let b = i * 4;
                ids.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
            }
            mesh.insert_indices(Indices::U32(ids));
        }
    }

    // Update falling Rain streaks volume around the camera (`weather.ts::Rain`).
    if let Ok((mut rain, mut rain_tf, mut rain_vis)) = rain_q.single_mut() {
        let visible = !rig.is_orbit && !rig.is_diagnostics && !hide_rain;
        *rain_vis = if visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if visible {
            rain.t += dt_wall;
            let cam_pos = rig.active_camera_transform.translation;
            rain_tf.translation = cam_pos;
            let movement = if rain.initialized && dt_wall > 0.0 {
                let rel = cam_pos - rain.previous_cam;
                if rel.length_squared() < dt_wall * dt_wall * 3600.0 {
                    rel * (0.67 / (8.44 * dt_wall))
                } else {
                    Vec3::ZERO
                }
            } else {
                Vec3::ZERO
            };
            rain.previous_cam = cam_pos;
            rain.initialized = true;

            let phase = Vec3::new(0.94 * rain.t, -8.44 * rain.t, -0.37 * rain.t) - cam_pos;
            let size = Vec3::new(36.0, 18.0, 36.0);
            let streak_count = if settings.quality == Quality::Low {
                1500
            } else {
                3800
            };

            let mut verts = Vec::with_capacity(streak_count * 2);
            let mut colors = Vec::with_capacity(streak_count * 2);
            for i in 0..streak_count {
                let raw = (rain.heads[i] + phase) / size;
                let wrapped = (raw - raw.floor() - Vec3::splat(0.5)) * size;
                let dist = wrapped.length();
                // Exact `weather.ts:35` smooth near clip (`smoothstep(1.92, 3.75, dist) * 0.16`).
                if dist < 1.92 {
                    continue;
                }
                let near_fade = smoothstep_f32(1.92, 3.75, dist);
                let far_fade = 1.0 - smoothstep_f32(16.0, 22.0, dist);
                let alpha = 0.16 * near_fade * far_fade;
                if alpha <= 0.002 {
                    continue;
                }
                let tail = rain.tails[i];
                let end = wrapped + tail + movement * tail.y;
                verts.push(wrapped.to_array());
                verts.push(end.to_array());
                let c = [1.0_f32, 1.0, 1.0, alpha];
                colors.push(c);
                colors.push(c);
            }
            if verts.is_empty() {
                verts.push([0.0, 0.0, 0.0]);
                verts.push([0.0, 0.0, 0.0]);
                colors.push([1.0, 1.0, 1.0, 0.0]);
                colors.push([1.0, 1.0, 1.0, 0.0]);
            }
            if let Some(mut mesh) = meshes.get_mut(&rain.mesh) {
                mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, verts);
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
            }
        }
    }

    let _ = reset;
}

pub struct WindscreenPlugin;

impl Plugin for WindscreenPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            MaterialPlugin::<DropletLensMaterial>::default(),
            ExtractResourcePlugin::<DropFieldExtract>::default(),
        ))
        .add_systems(Startup, setup_windscreen_and_rain)
        .add_systems(
            PostUpdate,
            update_windscreen_and_rain
                .after(CameraRigUpdate)
                .before(TransformSystems::Propagate),
        );

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_systems(RenderStartup, init_drop_field_compute)
                .add_systems(
                    Render,
                    prepare_drop_field_uniforms.in_set(RenderSystems::PrepareResources),
                )
                .add_systems(
                    RenderGraph,
                    dispatch_drop_field_compute.in_set(RenderGraphSystems::Begin),
                );
        }
    }
}
