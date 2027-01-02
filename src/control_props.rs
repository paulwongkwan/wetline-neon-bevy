//! Stage control arches (start/splits/finish/stop), KM 7 board, arrow boards, forestry gate,
//! breakable marker posts, stock wire fences, starter light repeater, and sign/decal overlays.
//! Reference: `reference/game/src/view/{control-points,control-junction,control-hardware,labels}.ts`

use std::f32::consts::FRAC_PI_2;

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::{NoFrustumCulling, RenderLayers};
use bevy::gltf::{Gltf, GltfMaterial, GltfMesh};
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::light::NotShadowCaster;
use bevy::mesh::{Indices, PrimitiveTopology, VertexAttributeValues};
use bevy::prelude::*;

use crate::car::CarViewOverride;
use crate::forest::stage_math::{self, StageSurvey};
use crate::post_and_passes::CameraRigState;
use crate::types::{CarState, GameMode, PropKind, Quality, ReplayPass, RoadPoint, SessionState, Settings, StageProp};

const SIGN_NAMES: [&str; 5] = [
    "start",
    "split-1",
    "split-2",
    "flying-finish",
    "stop-control",
];

const BULB_Z: [f32; 5] = [0.19922, 0.24951, 0.29639, 0.34424, 0.39502];

// ---------------------------------------------------------------------------
// Geometry slicing helpers (exact port of `control-hardware.ts` / `control-junction.ts`)
// ---------------------------------------------------------------------------

fn section(mesh: &Mesh, keep: impl Fn(f32, f32, f32) -> bool) -> Mesh {
    let mut out = mesh.clone();
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return out;
    };
    let raw_idx: Vec<u32> = match mesh.indices() {
        Some(Indices::U32(v)) => v.clone(),
        Some(Indices::U16(v)) => v.iter().map(|&i| i as u32).collect(),
        None => (0..pos.len() as u32).collect(),
    };
    let mut idx = Vec::with_capacity(raw_idx.len());
    for tri in raw_idx.chunks_exact(3) {
        let a = pos[tri[0] as usize];
        let b = pos[tri[1] as usize];
        let c = pos[tri[2] as usize];
        if keep(a[0], a[1], a[2]) && keep(b[0], b[1], b[2]) && keep(c[0], c[1], c[2]) {
            idx.extend_from_slice(tri);
        }
    }
    out.insert_indices(Indices::U32(idx));
    out
}

fn arch_mesh(g: &Mesh) -> Mesh {
    section(g, |_x, y, _z| {
        !(y > 0.203 && y < 0.277) && !(y > -0.13 && y < -0.025)
    })
}

fn starter_mesh(g: &Mesh) -> Mesh {
    let mut m = section(g, |x, y, z| {
        z < -0.14 && (y < 0.16 || (z < -0.44 && x.abs() < 0.021))
    });
    if let Some(VertexAttributeValues::Float32x3(pos)) = m.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in pos.iter_mut() {
            let y = p[1];
            p[1] = y.min(0.0) + 0.124 * ((y + 0.28) / 0.14).clamp(0.0, 1.0);
        }
    }
    m
}

fn gate_timber_mesh(g: &Mesh) -> Mesh {
    section(g, |x, y, _z| {
        !(x > 0.01 && y < 0.011 && (y > -0.045 || (x > 0.028 && y > -0.047)))
    })
}

fn strainer_mesh(g: &Mesh) -> Mesh {
    let mut m = section(g, |x, _y, z| z < -0.448 && x > -0.033 && x < 0.02);
    if let Some(VertexAttributeValues::Float32x3(pos)) = m.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in pos.iter_mut() {
            p[0] += 0.00659;
            p[2] += 0.47412;
        }
    }
    m
}

fn control_arch_mesh(survey: &StageSurvey, base: &Mesh, prop: &StageProp) -> Mesh {
    let sy = if prop.kind == PropKind::Split {
        6.55_f32
    } else {
        7.55_f32
    };
    let left = ((survey.height(prop.point.s, -3.42) - prop.point.y - 0.043) / sy as f64) as f32;
    let right = ((survey.height(prop.point.s, 3.42) - prop.point.y - 0.043) / sy as f64) as f32;
    let mut m = base.clone();
    if let Some(VertexAttributeValues::Float32x3(pos)) = m.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in pos.iter_mut() {
            if p[1] < -0.21 {
                p[1] += if p[2] < 0.0 { right } else { left };
            }
        }
    }
    m
}

fn orient_transform(p: RoadPoint, angle: f32) -> Transform {
    Transform {
        translation: Vec3::new(p.x as f32, p.y as f32, p.z as f32),
        rotation: Quat::from_rotation_y(-(p.yaw as f32) + angle),
        scale: Vec3::ONE,
    }
}

fn span_transform(a: Vec3, b: Vec3, width: f32, height: f32) -> Transform {
    let v = b - a;
    let len = v.length().max(1e-4);
    let rot = Quat::from_rotation_arc(Vec3::Y, v / len);
    Transform {
        translation: (a + b) * 0.5,
        rotation: rot,
        scale: Vec3::new(width, len / height, width),
    }
}

fn build_banner_quad(w: f32, h: f32, x_offset: f32, face_pos_x: bool) -> Mesh {
    let hw = w * 0.5;
    let hh = h * 0.5;
    let (positions, normal, uvs) = if face_pos_x {
        (
            vec![
                [x_offset, -hh, hw],
                [x_offset, -hh, -hw],
                [x_offset, hh, -hw],
                [x_offset, hh, hw],
            ],
            [1.0_f32, 0.0, 0.0],
            vec![[0.0_f32, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        )
    } else {
        (
            vec![
                [x_offset, -hh, -hw],
                [x_offset, -hh, hw],
                [x_offset, hh, hw],
                [x_offset, hh, -hw],
            ],
            [-1.0_f32, 0.0, 0.0],
            vec![[0.0_f32, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        )
    };
    let mut m = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![normal; 4]);
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    m.insert_indices(Indices::U32(vec![0, 1, 2, 0, 2, 3]));
    m
}

fn build_tape_mesh(ties: &[Vec3; 4], clock: f32) -> Mesh {
    let mut positions = Vec::with_capacity(97 * 2);
    let mut uvs = Vec::with_capacity(97 * 2);
    let mut indices = Vec::with_capacity(96 * 6);
    for i in 0..=96usize {
        let j = (i >> 5).min(2);
        let t = i as f32 / 32.0 - j as f32;
        let slack = 4.0 * t * (1.0 - t);
        let u = i as f32 / 32.0;
        let mut c = ties[j].lerp(ties[j + 1], t);
        c.y -= slack * (0.128 + 0.025 * j as f32 + 0.011 * (9.0 * t + j as f32).sin());
        c.z += 0.021 + slack * 0.041 * (7.0 * u).cos();
        let twist = slack * (0.49 * (8.0 * u).sin() + 0.27 * (19.0 * u).cos());
        let billow = (4.0 * u * std::f32::consts::PI / 4.0).sin().powi(2)
            * (4.0 * u * 2.1 + clock * 3.9).sin();
        c.y += billow * 0.014;
        c.z += billow * 0.031;
        for side in [-1.0_f32, 1.0_f32] {
            let w = side * (0.048 - 0.023 * (-8.0 * slack).exp());
            positions.push([
                c.x + w * twist.sin() * 0.36,
                c.y + w * twist.cos(),
                c.z + w * twist.sin(),
            ]);
            uvs.push([4.0 * u, side * 0.5 + 0.5]);
        }
        if i > 0 {
            let k = (2 * i) as u32;
            indices.extend_from_slice(&[k - 2, k, k - 1, k, k + 1, k - 1]);
        }
    }
    let mut m = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    m.insert_indices(Indices::U32(indices));
    m.compute_smooth_normals();
    m
}

fn build_wire_fence(survey: &StageSurvey, start: f64, end: f64, side: f64) -> (Vec<Transform>, Mesh) {
    let n = ((end - start) / 3.42).ceil() as usize;
    let mut stake_tfs = Vec::with_capacity(n + 3);
    let mut pins = Vec::with_capacity(n + 1);
    let mut verts: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    let mut add_wire = |a: Vec3, b: Vec3, r: f32| {
        let along = (b - a).normalize_or_zero();
        let ref_up = if along.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let h = along.cross(ref_up).normalize_or_zero();
        let v = along.cross(h);
        for axis in [h * r, v * r] {
            let k = verts.len() as u32;
            verts.push((a - axis).to_array());
            verts.push((a + axis).to_array());
            verts.push((b - axis).to_array());
            verts.push((b + axis).to_array());
            indices.extend_from_slice(&[k, k + 1, k + 2, k + 1, k + 3, k + 2]);
        }
    };

    let mut previous: Option<Vec3> = None;
    for j in 0..=n {
        let s = start + (end - start) * j as f64 / n as f64;
        let f = s - 2500.0;
        let q = survey.point(s, side * (4.48 + 0.102 * (0.5 * f).sin()));
        let a = Vec3::new(q.x as f32, q.y as f32 - 0.148, q.z as f32);
        let b = Vec3::new(
            q.x as f32,
            q.y as f32 + 1.27 + 0.047 * (0.78 * f).sin() as f32,
            q.z as f32 - 0.021 * f.cos() as f32,
        );
        stake_tfs.push(span_transform(a, b, 2.6, 0.32764));
        if let Some(prev) = previous
            && (j == 1 || j == n)
        {
            let mut low = if j == 1 { a } else { prev };
            let mut high = if j == 1 { prev } else { b };
            high.y -= 0.18;
            low.y += if j == 1 { 0.19 } else { -1.16 };
            stake_tfs.push(span_transform(low, high, 2.06, 0.32764));
        }
        previous = Some(b);
        pins.push(
            b + Vec3::new(
                (-side * 0.068 * q.yaw.cos()) as f32,
                -0.067,
                (-side * 0.068 * q.yaw.sin()) as f32,
            ),
        );
    }

    for j in 0..n {
        let row = |i: usize, k: usize| {
            let t = i as f32 / 8.0;
            let mut v = pins[j].lerp(pins[j + 1], t);
            v.y -= k as f32 * 0.213 + 4.0 * t * (1.0 - t) * (0.025 + 0.009 * k as f32);
            v
        };
        for i in 1..=8 {
            for k in 0..5 {
                add_wire(row(i - 1, k), row(i, k), 0.0043);
            }
            if i < 8 {
                add_wire(row(i, 0), row(i, 4), 0.0033);
            }
        }
    }

    let mut m = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    let vert_count = verts.len();
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, verts);
    m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0_f32, 1.0, 0.0]; vert_count]);
    m.insert_indices(Indices::U32(indices));
    m.compute_smooth_normals();
    (stake_tfs, m)
}

fn post_transform(p: &StageProp, bent: bool) -> Transform {
    let sign_d = if p.point.d > 0.0 {
        1.0_f32
    } else if p.point.d < 0.0 {
        -1.0
    } else {
        0.0
    };
    let root_rot = Quat::from_euler(
        EulerRot::YXZ,
        -(p.point.yaw as f32) + 0.118 * (43.0 * p.id as f32).sin() - sign_d * 0.077,
        if bent {
            -1.23
        } else {
            0.047 * (7.34 * p.id as f32).sin()
        },
        if bent {
            -0.37 * sign_d
        } else {
            0.049 * (3.41 * p.id as f32).sin()
        },
    );
    let h = 1.235 + 0.031 * (p.point.s as f32).sin();
    let local_pos = Vec3::new(0.0, 0.49976 * h - 0.098, 0.0);
    let local_rot = Quat::from_rotation_y(-FRAC_PI_2);
    Transform {
        translation: Vec3::new(p.point.x as f32, p.point.y as f32, p.point.z as f32)
            + root_rot * local_pos,
        rotation: root_rot * local_rot,
        scale: Vec3::new(1.01, h, 1.01),
    }
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact `control-hardware.ts:42-43` dirty-foot darkening baked into vertex colors.
fn bake_dirty_foot(mesh: &mut Mesh, foot: f32) {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    let colors: Vec<[f32; 4]> = pos
        .iter()
        .map(|p| {
            let clear = smoothstep_f32(0.0, foot * 0.66, p[1] + foot);
            let c = clear * 0.65 + 0.35;
            [c, c, c, 1.0]
        })
        .collect();
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}

/// Extract front white retro-reflective lens faces from marker/marker-far GLB (`x > 0.042`).
fn marker_lens_mesh(g: &Mesh) -> Mesh {
    let mut m = section(g, |x, _y, _z| x > 0.042);
    if let Some(VertexAttributeValues::Float32x3(pos)) = m.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in pos.iter_mut() {
            // Tiny +X bias avoids z-fighting against the base marker post mesh.
            p[0] += 0.0012;
        }
    }
    m
}

/// Exact `control-hardware.ts:44` roughness remap (`g * 0.69 + 0.088`) on glTF metallic-roughness map.
fn remap_wet_roughness(
    src_h: &Handle<Image>,
    images: &mut Assets<Image>,
) -> Option<Handle<Image>> {
    let src = images.get(src_h)?;
    if !matches!(
        src.texture_descriptor.format,
        bevy::render::render_resource::TextureFormat::Rgba8Unorm
            | bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb
    ) {
        return Some(src_h.clone());
    }
    let Some(mut data) = src.data.clone() else {
        return Some(src_h.clone());
    };
    for px in data.chunks_exact_mut(4) {
        let g = px[1] as f32 / 255.0;
        px[1] = ((g * 0.69 + 0.088).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    let mut out = src.clone();
    out.data = Some(data);
    Some(images.add(out))
}

/// Procedural circular core/rim starter lens texture matching `control-hardware.ts:103-107`.
fn build_starter_lens_texture() -> Image {
    let size = 64u32;
    let mut data = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        let ny = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
        for x in 0..size {
            let nx = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            // Normalized radius squared relative to the circular lens aperture.
            let r = (nx * nx + ny * ny) * 1.9;
            let hot = (1.0 - smoothstep_f32(0.02, 0.45, r)) * 0.78 + 1.0;
            let core = (1.0 - smoothstep_f32(0.72, 1.0, r)) * hot;
            let spill = (1.0 + r * 1.64).powf(-1.65) * 0.145;
            let edge_win = (1.0 - smoothstep_f32(1.4, 1.9, r)).max(0.0);
            let intensity = ((core + spill) * edge_win / 1.78).clamp(0.0, 1.0);
            let alpha = (intensity.powf(0.65) * 255.0).clamp(0.0, 255.0) as u8;
            let lum = (intensity * 255.0).clamp(0.0, 255.0) as u8;
            let k = ((y * size + x) * 4) as usize;
            data[k] = lum;
            data[k + 1] = lum;
            data[k + 2] = lum;
            data[k + 3] = alpha;
        }
    }
    Image::new(
        bevy::render::render_resource::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        data,
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
}

/// Per-bulb radial additive halo texture matching `control-hardware.ts:108` windowed to 0 at edges.
fn build_bulb_halo_texture() -> Image {
    let size = 64u32;
    let mut data = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        let ny = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
        let wy = (1.0 - ny * ny).max(0.0);
        for x in 0..size {
            let nx = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let wx = (1.0 - nx * nx).max(0.0);
            let window = wx * wx * wy * wy;
            let r = (nx * nx + ny * ny) * 8.5;
            let glow = (1.0 + r * 1.28).powf(-1.85) * window;
            let a = (glow * 255.0).clamp(0.0, 255.0) as u8;
            let k = ((y * size + x) * 4) as usize;
            data[k] = 255;
            data[k + 1] = 255;
            data[k + 2] = 255;
            data[k + 3] = a;
        }
    }
    Image::new(
        bevy::render::render_resource::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        bevy::render::render_resource::TextureDimension::D2,
        data,
        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
}

// ---------------------------------------------------------------------------
// Components & Resources
// ---------------------------------------------------------------------------

#[derive(Component)]
pub struct ControlPropsRoot;

struct CulledControl {
    entity: Entity,
    s: f64,
    range: f64,
    hide_in_film: bool,
}

struct MarkerItem {
    id: usize,
    x: f32,
    z: f32,
    straight: Transform,
    bent: Transform,
}

#[derive(Resource)]
struct PendingControlAssets {
    start_control: Handle<Gltf>,
    arrow: Handle<Gltf>,
    km7: Handle<Gltf>,
    gate: Handle<Gltf>,
    marker: Handle<Gltf>,
    marker_far: Handle<Gltf>,
    tape: Handle<Image>,
    signs: [Handle<Image>; 5],
    tape_sampler_set: bool,
    initialized: bool,
}

#[derive(Resource)]
struct ControlState {
    controls: Vec<CulledControl>,
    marker_items: Vec<MarkerItem>,
    close_entities: Vec<Entity>,
    far_entities: Vec<Entity>,
    close_prev: usize,
    far_prev: usize,
    last_quality: Option<Quality>,
    last_s: f64,
    last_bent: Vec<usize>,
    bulb_mats: [Handle<StandardMaterial>; 5],
    halo_entities: [Entity; 5],
    halo_mats: [Handle<StandardMaterial>; 5],
    tape_mesh: Handle<Mesh>,
    tape_ties: [Vec3; 4],
    tape_clock: f32,
    last_lights: u8,
    last_pass: Option<(ReplayPass, bool)>,
    ready: bool,
}

fn extract_gltf_prim(
    gltf_h: &Handle<Gltf>,
    gltfs: &Assets<Gltf>,
    gltf_meshes: &Assets<GltfMesh>,
    gltf_materials: &Assets<GltfMaterial>,
    meshes: &Assets<Mesh>,
) -> (Mesh, StandardMaterial) {
    let gltf = gltfs.get(gltf_h).unwrap();
    for gm_h in &gltf.meshes {
        if let Some(gm) = gltf_meshes.get(gm_h)
            && let Some(prim) = gm.primitives.first()
            && let Some(mesh) = meshes.get(&prim.mesh)
        {
            let mut std_mat = StandardMaterial {
                metallic: 0.42,
                perceptual_roughness: 0.48,
                ..default()
            };
            if let Some(mat_h) = &prim.material
                && let Some(gm_mat) = gltf_materials.get(mat_h)
            {
                std_mat.base_color_texture = gm_mat.base_color_texture.clone();
                std_mat.normal_map_texture = gm_mat.normal_map_texture.clone();
                std_mat.metallic_roughness_texture = gm_mat.metallic_roughness_texture.clone();
                std_mat.metallic = 0.42;
                std_mat.perceptual_roughness = 0.55;
            }
            return (mesh.clone(), std_mat);
        }
    }
    (
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        ),
        StandardMaterial::default(),
    )
}

fn setup_control_props(mut commands: Commands, asset_server: Res<AssetServer>) {
    let signs = [
        asset_server.load(format!("signs/{}.webp", SIGN_NAMES[0])),
        asset_server.load(format!("signs/{}.webp", SIGN_NAMES[1])),
        asset_server.load(format!("signs/{}.webp", SIGN_NAMES[2])),
        asset_server.load(format!("signs/{}.webp", SIGN_NAMES[3])),
        asset_server.load(format!("signs/{}.webp", SIGN_NAMES[4])),
    ];
    commands.insert_resource(PendingControlAssets {
        start_control: asset_server.load("models/start-control.glb"),
        arrow: asset_server.load("models/arrow.glb"),
        km7: asset_server.load("models/km-7.glb"),
        gate: asset_server.load("models/gate.glb"),
        marker: asset_server.load("models/marker.glb"),
        marker_far: asset_server.load("models/marker-far.glb"),
        tape: asset_server.load("signs/tape.webp"),
        signs,
        tape_sampler_set: false,
        initialized: false,
    });
}

#[allow(clippy::too_many_arguments)]
fn finalize_control_props(
    mut commands: Commands,
    mut pending: ResMut<PendingControlAssets>,
    gltfs: Res<Assets<Gltf>>,
    gltf_meshes: Res<Assets<GltfMesh>>,
    gltf_materials: Res<Assets<GltfMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    if !pending.tape_sampler_set
        && let Some(mut img) = images.get_mut(&pending.tape)
    {
        img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::ClampToEdge,
            mag_filter: ImageFilterMode::Linear,
            min_filter: ImageFilterMode::Linear,
            mipmap_filter: ImageFilterMode::Linear,
            ..default()
        });
        pending.tape_sampler_set = true;
    }

    if pending.initialized {
        return;
    }
    let ready = [
        &pending.start_control,
        &pending.arrow,
        &pending.km7,
        &pending.gate,
        &pending.marker,
        &pending.marker_far,
    ]
    .iter()
    .all(|h| gltfs.contains(*h));
    if !ready {
        return;
    }

    let survey = StageSurvey::build();
    let (mast_mesh, mut mast_mat) =
        extract_gltf_prim(&pending.start_control, &gltfs, &gltf_meshes, &gltf_materials, &meshes);
    let (mut arrow_mesh, mut arrow_mat) =
        extract_gltf_prim(&pending.arrow, &gltfs, &gltf_meshes, &gltf_materials, &meshes);
    let (mut km_mesh, mut km_mat) =
        extract_gltf_prim(&pending.km7, &gltfs, &gltf_meshes, &gltf_materials, &meshes);
    let (gate_mesh, mut gate_mat) =
        extract_gltf_prim(&pending.gate, &gltfs, &gltf_meshes, &gltf_materials, &meshes);
    let (mut marker_mesh, mut marker_mat) =
        extract_gltf_prim(&pending.marker, &gltfs, &gltf_meshes, &gltf_materials, &meshes);
    let (mut marker_far_mesh, mut marker_far_mat) =
        extract_gltf_prim(&pending.marker_far, &gltfs, &gltf_meshes, &gltf_materials, &meshes);

    // Exact `control-hardware.ts:35-52` wet() PBR: dirty-foot vertex darkening, roughness remap
    // `g * 0.69 + 0.088`, and thin wet clearcoat Fresnel sky sheen while keeping calibrated tones.
    let apply_wet = |m: &mut StandardMaterial, imgs: &mut Assets<Image>| {
        if let Some(ref mr) = m.metallic_roughness_texture.clone()
            && let Some(remapped) = remap_wet_roughness(mr, imgs)
        {
            m.metallic_roughness_texture = Some(remapped);
            m.perceptual_roughness = 1.0;
        }
        m.clearcoat = 0.35;
        m.clearcoat_perceptual_roughness = 0.22;
    };
    apply_wet(&mut mast_mat, &mut images);
    apply_wet(&mut arrow_mat, &mut images);
    apply_wet(&mut km_mat, &mut images);
    apply_wet(&mut gate_mat, &mut images);
    apply_wet(&mut marker_mat, &mut images);
    apply_wet(&mut marker_far_mat, &mut images);

    let marker_lens_near = marker_lens_mesh(&marker_mesh);
    let marker_lens_far = marker_lens_mesh(&marker_far_mesh);
    bake_dirty_foot(&mut arrow_mesh, 0.5);
    bake_dirty_foot(&mut km_mesh, 0.5);
    bake_dirty_foot(&mut marker_mesh, 0.49976);
    bake_dirty_foot(&mut marker_far_mesh, 0.49976);

    // Match ref_captures/{title,racing_bonnet,racing_chase}.png:
    // mid-light weathered steel gantry (~#858d90) and crisp vivid crimson/white marker posts.
    mast_mat.base_color = Color::srgb(0.76, 0.78, 0.80);
    mast_mat.metallic = 0.35;
    arrow_mat.base_color = Color::srgb(0.84, 0.82, 0.80);
    arrow_mat.emissive = LinearRgba::rgb(0.05, 0.05, 0.045);
    arrow_mat.emissive_texture = arrow_mat.base_color_texture.clone();
    km_mat.base_color = Color::srgb(0.84, 0.82, 0.80);
    km_mat.emissive = LinearRgba::rgb(0.05, 0.05, 0.045);
    km_mat.emissive_texture = km_mat.base_color_texture.clone();
    gate_mat.base_color = Color::srgb(0.46, 0.46, 0.46);
    marker_mat.base_color = Color::srgb(0.92, 0.90, 0.90);
    marker_mat.metallic = 0.12;
    marker_mat.emissive = LinearRgba::BLACK;
    marker_far_mat.base_color = Color::srgb(0.92, 0.90, 0.90);
    marker_far_mat.metallic = 0.12;
    marker_far_mat.emissive = LinearRgba::BLACK;

    let root = commands
        .spawn((
            ControlPropsRoot,
            Name::new("SS4 • control points"),
            Transform::default(),
            Visibility::Inherited,
        ))
        .id();

    let mut controls = Vec::new();
    let mut base_arch = arch_mesh(&mast_mesh);
    bake_dirty_foot(&mut base_arch, 0.31226);
    let mast_mat_h = materials.add(mast_mat.clone());
    let arrow_mat_h = materials.add(arrow_mat);
    let arrow_mesh_h = meshes.add(arrow_mesh);
    let km_mat_h = materials.add(km_mat);
    let km_mesh_h = meshes.add(km_mesh);
    let mut gate_timber = gate_timber_mesh(&gate_mesh);
    bake_dirty_foot(&mut gate_timber, 0.16382);
    let gate_timber_h = meshes.add(gate_timber);
    let gate_mat_h = materials.add(gate_mat);
    let marker_mesh_h = meshes.add(marker_mesh.clone());
    let marker_mat_h = materials.add(marker_mat);
    let marker_far_mesh_h = meshes.add(marker_far_mesh);
    let marker_far_mat_h = materials.add(marker_far_mat);
    // Exact `control-points.ts:76-77` retro-reflective white lens emissive on verge marker posts.
    let marker_lens_near_h = meshes.add(marker_lens_near);
    let marker_lens_far_h = meshes.add(marker_lens_far);
    let marker_lens_mat_h = materials.add(StandardMaterial {
        base_color: Color::srgb(0.92, 0.94, 0.95),
        emissive: LinearRgba::rgb(0.47, 0.51, 0.52),
        perceptual_roughness: 0.25,
        ..default()
    });

    let banner_front = meshes.add(build_banner_quad(0.956, 0.1367, 0.032, true));
    let banner_back = meshes.add(build_banner_quad(0.956, 0.1367, -0.032, false));
    let accent_front = meshes.add(build_banner_quad(0.956 * 0.91, 0.1367 * 0.105, 0.0326, true));
    let accent_back = meshes.add(build_banner_quad(0.956 * 0.91, 0.1367 * 0.105, -0.0326, false));

    let mut tape_mesh_opt: Option<Handle<Mesh>> = None;
    let mut tape_ties = [Vec3::ZERO; 4];

    for prop in &survey.props {
        match prop.kind {
            PropKind::Start | PropKind::Split | PropKind::Finish | PropKind::Stop => {
                let row = match prop.kind {
                    PropKind::Start => 0,
                    PropKind::Finish => 3,
                    PropKind::Stop => 4,
                    PropKind::Split => {
                        1 + stage_math::SPLITS
                            .iter()
                            .position(|&sp| (sp - prop.point.s).abs() < 0.5)
                            .unwrap_or(0)
                    }
                    _ => 0,
                };
                let sy = if prop.kind == PropKind::Split {
                    6.55_f32
                } else {
                    7.55_f32
                };
                let mesh_h = meshes.add(control_arch_mesh(&survey, &base_arch, prop));
                let sign_mat = materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    base_color_texture: Some(pending.signs[row].clone()),
                    emissive: LinearRgba::rgb(0.18, 0.18, 0.18),
                    emissive_texture: Some(pending.signs[row].clone()),
                    perceptual_roughness: 0.45,
                    double_sided: true,
                    cull_mode: None,
                    ..default()
                });
                let accent_color = match prop.kind {
                    PropKind::Split => Color::srgb(0.02, 0.42, 0.36),
                    PropKind::Stop => Color::srgb(0.84, 0.034, 0.012),
                    _ => Color::srgb(0.91, 0.36, 0.017),
                };
                let accent_mat = materials.add(StandardMaterial {
                    base_color: accent_color,
                    emissive: LinearRgba::from(accent_color) * 0.06,
                    perceptual_roughness: 0.45,
                    double_sided: true,
                    cull_mode: None,
                    ..default()
                });
                let mut e = Entity::PLACEHOLDER;
                commands.entity(root).with_children(|parent| {
                    e = parent
                        .spawn((
                            Name::new(format!("SS4 • {}", SIGN_NAMES[row])),
                            orient_transform(prop.point, 0.0),
                            Visibility::Inherited,
                        ))
                        .with_children(|g| {
                            g.spawn((
                                Mesh3d(mesh_h),
                                MeshMaterial3d(mast_mat_h.clone()),
                                Transform {
                                    translation: Vec3::new(0.0, 0.31226 * sy, 0.0),
                                    rotation: Quat::from_rotation_y(-FRAC_PI_2),
                                    scale: Vec3::new(7.1, sy, 3.42 / 0.4656),
                                },
                                RenderLayers::layer(0).with(29),
                            ))
                            .with_children(|board| {
                                let by = 0.1682 + 0.1367 * 0.5;
                                let ay = 0.1682 + 0.1367 * 0.0525;
                                board.spawn((
                                    Mesh3d(banner_front.clone()),
                                    MeshMaterial3d(sign_mat.clone()),
                                    Transform::from_xyz(0.0, by, 0.0),
                                    RenderLayers::layer(0).with(29),
                                ));
                                board.spawn((
                                    Mesh3d(banner_back.clone()),
                                    MeshMaterial3d(sign_mat.clone()),
                                    Transform::from_xyz(0.0, by, 0.0),
                                    RenderLayers::layer(0).with(29),
                                ));
                                board.spawn((
                                    Mesh3d(accent_front.clone()),
                                    MeshMaterial3d(accent_mat.clone()),
                                    Transform::from_xyz(0.0, ay, 0.0),
                                    RenderLayers::layer(0).with(29),
                                ));
                                board.spawn((
                                    Mesh3d(accent_back.clone()),
                                    MeshMaterial3d(accent_mat.clone()),
                                    Transform::from_xyz(0.0, ay, 0.0),
                                    RenderLayers::layer(0).with(29),
                                ));
                            });
                        })
                        .id();
                });
                controls.push(CulledControl {
                    entity: e,
                    s: prop.point.s,
                    range: 169.0,
                    hide_in_film: matches!(prop.kind, PropKind::Start | PropKind::Split),
                });
            }
            PropKind::Km | PropKind::Arrow => {
                let km = prop.kind == PropKind::Km;
                let mut tf = orient_transform(prop.point, if km { -0.21 } else { 0.21 });
                tf.rotate_local_z(if km { 0.019 } else { -0.019 });
                let sy = if km { 1.611 } else { 1.443 };
                let sz = if km { 1.60 } else { 1.606 };
                let m_h = if km { km_mesh_h.clone() } else { arrow_mesh_h.clone() };
                let mat_h = if km { km_mat_h.clone() } else { arrow_mat_h.clone() };
                let mut e = Entity::PLACEHOLDER;
                commands.entity(root).with_children(|parent| {
                    e = parent
                        .spawn((
                            Name::new(if km { "SS4 • KM 7" } else { "SS4 • right arrow" }),
                            tf,
                            Visibility::Inherited,
                        ))
                        .with_children(|g| {
                            g.spawn((
                                Mesh3d(m_h),
                                MeshMaterial3d(mat_h),
                                Transform {
                                    translation: Vec3::new(0.0, 0.49976 * sy - 0.05, 0.0),
                                    rotation: Quat::from_rotation_y(-FRAC_PI_2),
                                    scale: Vec3::new(sy, sy, sz),
                                },
                                RenderLayers::layer(0).with(29),
                            ));
                        })
                        .id();
                });
                controls.push(CulledControl {
                    entity: e,
                    s: prop.point.s,
                    range: 122.0,
                    hide_in_film: false,
                });
            }
            PropKind::Gate => {
                let p = prop.point;
                for i in 0..4 {
                    let q = survey.point(p.s - 4.23 + 0.89 * i as f64, -8.23 + 1.827 * i as f64);
                    let a = Vec3::new(q.x as f32, q.y as f32 - 0.083, q.z as f32);
                    let b = Vec3::new(
                        q.x as f32 - 0.081,
                        q.y as f32 + 1.026 + 0.06 * (4.0 * i as f32).sin(),
                        q.z as f32 - 0.051,
                    );
                    tape_ties[i] = a.lerp(b, 0.847);
                }
                let created_tape = meshes.add(build_tape_mesh(&tape_ties, 0.0));
                tape_mesh_opt = Some(created_tape.clone());
                let tape_mat = materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    base_color_texture: Some(pending.tape.clone()),
                    perceptual_roughness: 0.38,
                    double_sided: true,
                    cull_mode: None,
                    ..default()
                });
                let mut e = Entity::PLACEHOLDER;
                commands.entity(root).with_children(|parent| {
                    e = parent
                        .spawn((
                            Name::new("SS4 • forestry junction"),
                            Transform::default(),
                            Visibility::Inherited,
                        ))
                        .with_children(|g| {
                            g.spawn((
                                Mesh3d(gate_timber_h.clone()),
                                MeshMaterial3d(gate_mat_h.clone()),
                                Transform {
                                    translation: Vec3::new(
                                        p.x as f32,
                                        p.y as f32 + 0.16382 * 5.14 - 0.051,
                                        p.z as f32,
                                    ),
                                    rotation: Quat::from_rotation_y(-(p.yaw as f32) + 0.378 - FRAC_PI_2),
                                    scale: Vec3::new(5.36, 5.14, 5.16),
                                },
                                RenderLayers::layer(0).with(29),
                            ));
                            for i in 0..4 {
                                let q = survey.point(p.s - 4.23 + 0.89 * i as f64, -8.23 + 1.827 * i as f64);
                                let a = Vec3::new(q.x as f32, q.y as f32 - 0.083, q.z as f32);
                                let b = Vec3::new(
                                    q.x as f32 - 0.081,
                                    q.y as f32 + 1.026 + 0.06 * (4.0 * i as f32).sin(),
                                    q.z as f32 - 0.051,
                                );
                                g.spawn((
                                    Mesh3d(marker_mesh_h.clone()),
                                    MeshMaterial3d(marker_mat_h.clone()),
                                    span_transform(a, b, 0.48, 0.99951),
                                    RenderLayers::layer(0).with(29),
                                ));
                            }
                            g.spawn((
                                Mesh3d(created_tape),
                                MeshMaterial3d(tape_mat),
                                Transform::default(),
                                NoFrustumCulling,
                                RenderLayers::layer(0).with(29),
                            ));
                        })
                        .id();
                });
                controls.push(CulledControl {
                    entity: e,
                    s: p.s,
                    range: 125.0,
                    hide_in_film: false,
                });
            }
            _ => {}
        }
    }

    // Starter repeater lights at (s=11, d=4.45) — 5 procedural core/rim lenses (layer 0+29 for road
    // puddle reflections) + 5 per-bulb additive halos (layer 0 only per control-hardware.ts:118).
    let mut starter_m = starter_mesh(&mast_mesh);
    bake_dirty_foot(&mut starter_m, 0.31226);
    let starter_m_h = meshes.add(starter_m);
    let lens_tex = images.add(build_starter_lens_texture());
    let bulb_mesh_h = meshes.add(build_banner_quad(0.046, 0.046, 0.0, true));
    let bulb_mats = std::array::from_fn(|_| {
        materials.add(StandardMaterial {
            base_color: Color::linear_rgba(0.04, 0.03, 0.03, 0.0),
            base_color_texture: Some(lens_tex.clone()),
            emissive: LinearRgba::BLACK,
            unlit: true,
            fog_enabled: false,
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            cull_mode: None,
            ..default()
        })
    });
    let halo_tex = images.add(build_bulb_halo_texture());
    let halo_mesh_h = meshes.add(build_banner_quad(0.115, 0.115, 0.0, true));
    let halo_mats = std::array::from_fn(|_| {
        materials.add(StandardMaterial {
            base_color: Color::linear_rgba(0.0, 0.0, 0.0, 0.0),
            base_color_texture: Some(halo_tex.clone()),
            emissive: LinearRgba::BLACK,
            unlit: true,
            fog_enabled: false,
            alpha_mode: AlphaMode::Add,
            double_sided: true,
            cull_mode: None,
            ..default()
        })
    });
    let mut starter_entity = Entity::PLACEHOLDER;
    let mut halo_entities = [Entity::PLACEHOLDER; 5];
    let starter_pt = survey.point(11.0, 4.45);
    commands.entity(root).with_children(|parent| {
        starter_entity = parent
            .spawn((
                Name::new("SS4 • repeater"),
                orient_transform(starter_pt, -0.302),
                Visibility::Inherited,
            ))
            .with_children(|g| {
                g.spawn((
                    Mesh3d(starter_m_h),
                    MeshMaterial3d(mast_mat_h.clone()),
                    Transform {
                        translation: Vec3::new(-0.465 * 5.45, 0.31226 * 5.45 - 0.04, 0.0),
                        rotation: Quat::from_rotation_y(-FRAC_PI_2),
                        scale: Vec3::splat(5.45),
                    },
                    RenderLayers::layer(0).with(29),
                ))
                .with_children(|arm| {
                    for (i, &bz) in BULB_Z.iter().enumerate() {
                        arm.spawn((
                            Mesh3d(bulb_mesh_h.clone()),
                            MeshMaterial3d(bulb_mats[i].clone()),
                            Transform::from_xyz(0.0415, 0.04735, -bz),
                            NotShadowCaster,
                            RenderLayers::layer(0).with(29),
                        ));
                        halo_entities[i] = arm
                            .spawn((
                                Name::new("SS4 • rain scatter"),
                                Mesh3d(halo_mesh_h.clone()),
                                MeshMaterial3d(halo_mats[i].clone()),
                                Transform::from_xyz(0.070 + i as f32 * 0.0004, 0.04735, -bz),
                                Visibility::Hidden,
                                NotShadowCaster,
                            ))
                            .id();
                    }
                });
            })
            .id();
    });
    controls.push(CulledControl {
        entity: starter_entity,
        s: 11.0,
        range: 88.0,
        hide_in_film: false,
    });

    // Four stock wire fences matching `control-points.ts`
    let mut strainer = strainer_mesh(&gate_mesh);
    bake_dirty_foot(&mut strainer, 0.16382);
    let strainer_h = meshes.add(strainer);
    let wood_mat_h = materials.add(StandardMaterial {
        base_color: Color::srgb(0.26, 0.26, 0.26),
        base_color_texture: mast_mat.base_color_texture.clone(),
        perceptual_roughness: 0.72,
        ..default()
    });
    let wire_mat_h = materials.add(StandardMaterial {
        base_color: Color::srgb(0.494, 0.506, 0.49),
        metallic: 0.37,
        perceptual_roughness: 0.48,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    for &(start, end, side) in &[
        (2562.0, 2589.0, -1.0),
        (2619.0, 2663.0, -1.0),
        (2698.0, 2731.0, -1.0),
        (3508.0, 3566.0, 1.0),
    ] {
        let (stake_tfs, wire_mesh) = build_wire_fence(&survey, start, end, side);
        let wire_h = meshes.add(wire_mesh);
        let mut fe = Entity::PLACEHOLDER;
        commands.entity(root).with_children(|parent| {
            fe = parent
                .spawn((
                    Name::new("SS4 • stock fence"),
                    Transform::default(),
                    Visibility::Inherited,
                ))
                .with_children(|f| {
                    for tf in stake_tfs {
                        f.spawn((
                            Mesh3d(strainer_h.clone()),
                            MeshMaterial3d(wood_mat_h.clone()),
                            tf,
                        ));
                    }
                    f.spawn((Mesh3d(wire_h), MeshMaterial3d(wire_mat_h.clone())));
                })
                .id();
        });
        controls.push(CulledControl {
            entity: fe,
            s: (start + end) * 0.5,
            range: 115.0,
            hide_in_film: false,
        });
    }

    // Breakable verge marker post pools
    let marker_items: Vec<MarkerItem> = survey
        .props
        .iter()
        .filter(|p| p.kind == PropKind::Post)
        .map(|p| MarkerItem {
            id: p.id,
            x: p.point.x as f32,
            z: p.point.z as f32,
            straight: post_transform(p, false),
            bent: post_transform(p, true),
        })
        .collect();
    let max_posts = marker_items.len();
    let mut close_entities = Vec::with_capacity(max_posts);
    let mut far_entities = Vec::with_capacity(max_posts);
    commands.entity(root).with_children(|parent| {
        for _ in 0..max_posts {
            close_entities.push(
                parent
                    .spawn((
                        Mesh3d(marker_mesh_h.clone()),
                        MeshMaterial3d(marker_mat_h.clone()),
                        Transform::default(),
                        Visibility::Hidden,
                        RenderLayers::layer(0).with(29),
                    ))
                    .with_children(|p| {
                        p.spawn((
                            Mesh3d(marker_lens_near_h.clone()),
                            MeshMaterial3d(marker_lens_mat_h.clone()),
                            Transform::IDENTITY,
                            NotShadowCaster,
                            RenderLayers::layer(0).with(29),
                        ));
                    })
                    .id(),
            );
            far_entities.push(
                parent
                    .spawn((
                        Mesh3d(marker_far_mesh_h.clone()),
                        MeshMaterial3d(marker_far_mat_h.clone()),
                        Transform::default(),
                        Visibility::Hidden,
                        RenderLayers::layer(0).with(29),
                    ))
                    .with_children(|p| {
                        p.spawn((
                            Mesh3d(marker_lens_far_h.clone()),
                            MeshMaterial3d(marker_lens_mat_h.clone()),
                            Transform::IDENTITY,
                            NotShadowCaster,
                            RenderLayers::layer(0).with(29),
                        ));
                    })
                    .id(),
            );
        }
    });

    let tape_mesh_h = tape_mesh_opt.unwrap_or_else(|| meshes.add(build_tape_mesh(&tape_ties, 0.0)));
    pending.initialized = true;
    commands.insert_resource(ControlState {
        controls,
        marker_items,
        close_entities,
        far_entities,
        close_prev: 0,
        far_prev: 0,
        last_quality: None,
        last_s: f64::INFINITY,
        last_bent: Vec::new(),
        bulb_mats,
        halo_entities,
        halo_mats,
        tape_mesh: tape_mesh_h,
        tape_ties,
        tape_clock: -1.0,
        last_lights: 255,
        last_pass: None,
        ready: true,
    });
}

#[allow(clippy::too_many_arguments)]
fn update_control_props(
    state: Option<ResMut<ControlState>>,
    car_ov: Option<Res<CarViewOverride>>,
    mode: Option<Res<State<GameMode>>>,
    car: Res<CarState>,
    session: Res<SessionState>,
    settings: Res<Settings>,
    rig: Res<CameraRigState>,
    mut root_q: Query<&mut Visibility, With<ControlPropsRoot>>,
    mut tf_vis_q: Query<(&mut Transform, &mut Visibility), Without<ControlPropsRoot>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let Some(mut state) = state else {
        return;
    };
    if !state.ready {
        return;
    }

    let active_pass = rig.effective_pass;
    let orbit = active_pass == ReplayPass::Orbit
        || rig.is_orbit
        || car_ov.as_ref().and_then(|o| o.force_studio_orbit) == Some(true);
    let pass_key = (active_pass, orbit);
    let was_orbit = state.last_pass.map(|(_, o)| o) == Some(true);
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

    // Distance cull major control groups (hiding game-only start/split arches in Film mode).
    let in_film = mode.is_some_and(|m| *m.get() == GameMode::Film);
    for c in &state.controls {
        if let Ok((_, mut vis)) = tf_vis_q.get_mut(c.entity) {
            *vis = if (!in_film || !c.hide_in_film) && (car.s - c.s).abs() < c.range {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
    }

    // Update starter repeater lamps & rain scatter halo
    let lights = session.lights;
    if lights != state.last_lights || state.last_pass != Some(pass_key) {
        state.last_lights = lights;
        state.last_pass = Some(pass_key);
        let go = lights >= 6;
        let lit_color = if go {
            LinearRgba::rgb(0.012, 1.19, 0.085)
        } else {
            LinearRgba::rgb(2.07, 0.008, 0.003)
        };
        for i in 0..5 {
            let on = go || (lights as usize) > i;
            if let Some(mut m) = materials.get_mut(&state.bulb_mats[i]) {
                // `unlit: true` reads `base_color * base_color_texture` directly in HDR linear space.
                m.emissive = LinearRgba::BLACK;
                m.base_color = if on {
                    Color::linear_rgba(lit_color.red, lit_color.green, lit_color.blue, 1.0)
                } else {
                    Color::linear_rgba(0.04, 0.03, 0.03, 0.0)
                };
            }
            if let Some(mut hm) = materials.get_mut(&state.halo_mats[i]) {
                hm.emissive = LinearRgba::BLACK;
                hm.base_color = if on {
                    // AlphaMode::Add premultiplies RGB by alpha (0.175 matches control-hardware.ts:108).
                    Color::linear_rgba(lit_color.red, lit_color.green, lit_color.blue, 0.175)
                } else {
                    Color::linear_rgba(0.0, 0.0, 0.0, 0.0)
                };
            }
            if let Ok((_, mut vis)) = tf_vis_q.get_mut(state.halo_entities[i]) {
                *vis = if on && active_pass == ReplayPass::Regular {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };
            }
        }
    }

    // Animate junction caution tape billow only when near the junction
    let t = car.time as f32;
    if (car.s - stage_math::JUNCTION).abs() < 125.0
        && (t - state.tape_clock).abs() > 0.03
        && let Some(mut m) = meshes.get_mut(&state.tape_mesh)
    {
        *m = build_tape_mesh(&state.tape_ties, t);
        state.tape_clock = t;
    }

    // Update breakable verge marker posts
    let quality = settings.quality;
    let same_bent = car.bent == state.last_bent;
    if was_orbit || !same_bent || state.last_quality != Some(quality) || (car.s - state.last_s).abs() >= 1.5 {
        state.last_quality = Some(quality);
        state.last_s = car.s;
        if !same_bent {
            state.last_bent = car.bent.clone();
        }
        let detail: f32 = match quality {
            Quality::High => 38.0,
            Quality::Medium => 29.0,
            Quality::Low => 20.0,
        };
        let detail_sq = detail * detail;
        let max_sq = 125.0_f32 * 125.0;
        let cx = car.x as f32;
        let cz = car.z as f32;
        let mut close_used = 0usize;
        let mut far_used = 0usize;

        for item in &state.marker_items {
            let r2 = (cx - item.x) * (cx - item.x) + (cz - item.z) * (cz - item.z);
            if r2 > max_sq {
                continue;
            }
            let tf = if car.bent.contains(&item.id) {
                item.bent
            } else {
                item.straight
            };
            if r2 < detail_sq {
                if close_used < state.close_entities.len() {
                    if let Ok((mut t_dst, mut vis)) =
                        tf_vis_q.get_mut(state.close_entities[close_used])
                    {
                        *t_dst = tf;
                        *vis = Visibility::Visible;
                    }
                    close_used += 1;
                }
            } else if far_used < state.far_entities.len() {
                if let Ok((mut t_dst, mut vis)) = tf_vis_q.get_mut(state.far_entities[far_used]) {
                    *t_dst = tf;
                    *vis = Visibility::Visible;
                }
                far_used += 1;
            }
        }
        let close_end = state.close_prev.min(state.close_entities.len());
        if close_used < close_end {
            for &e in &state.close_entities[close_used..close_end] {
                if let Ok((_, mut vis)) = tf_vis_q.get_mut(e) {
                    *vis = Visibility::Hidden;
                }
            }
        }
        let far_end = state.far_prev.min(state.far_entities.len());
        if far_used < far_end {
            for &e in &state.far_entities[far_used..far_end] {
                if let Ok((_, mut vis)) = tf_vis_q.get_mut(e) {
                    *vis = Visibility::Hidden;
                }
            }
        }
        state.close_prev = close_used;
        state.far_prev = far_used;
    }
}

pub struct ControlPropsPlugin;

impl Plugin for ControlPropsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_control_props)
            .add_systems(Update, (finalize_control_props, update_control_props).chain());
    }
}
