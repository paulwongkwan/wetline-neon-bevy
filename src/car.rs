//! Car 27 bodywork, cockpit cabin, driver/helmet/gloves, live digital cluster,
//! exterior wiper arm, and exposed studio mechanical chassis with load bed.
//! Reference: `reference/game/src/view/{cabin,cabin-frame,dashboard,cluster,driver,driver-gear,driver-restraints,chassis,bodywork,strut,subframe,load-bed,shapes}.ts`

use bevy::asset::RenderAssetUsages;
use bevy::gltf::{Gltf, GltfMaterial, GltfMesh};
use bevy::material::AlphaMode;
use bevy::mesh::{Indices, MeshVertexBufferLayoutRef, PrimitiveTopology, VertexAttributeValues};
use bevy::pbr::{Material, MaterialPipeline, MaterialPipelineKey, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::{
    AsBindGroup, DepthBiasState, Extent3d, Face, RenderPipelineDescriptor, ShaderType,
    SpecializedMeshPipelineError, TextureDimension, TextureFormat,
};
use bevy::shader::ShaderRef;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use crate::types::{CameraView, CarState, GameMode, ParentMenu, ReplayPass, WheelState};

// ---------------------------------------------------------------------------
// Shared geometry constants matching bodywork.ts / cabin.ts / strut.ts
// ---------------------------------------------------------------------------

const BODY_SCALE: f32 = 3.575;
const BODY_PIVOT_Y: f32 = 0.2019043 * BODY_SCALE - 0.002;
const BODY_END_OFFSET: f32 = -0.042;
const WHEEL_TILT: f32 = -0.23208;
const LOWER_SEAT: f32 = 0.126;
const UPPER_SEAT: f32 = 0.068;
const SEAT_GAP: f32 = 0.0165;
const COIL_WIRE: f32 = 0.00935;
const STUDIO_PIT_Y: f32 = -0.205;
const DRIVER_AXIS_X: f32 = -0.344;
const HUB_POS: Vec3 = Vec3::new(-0.344, 0.842, -0.294);
const CLUSTER_LCD_W: u32 = 640;
const CLUSTER_LCD_H: u32 = 220;

const HELMET_VISOR_SHADER_HANDLE: Handle<Shader> =
    bevy::asset::uuid_handle!("9f6d4a2b-3c1e-4b7f-8a5d-2e9c1b4f7a03");

// Exact `reference/game/src/view/driver-gear.ts:86-98` visor sky/forest/mullion reflection
// (additive HDR emissive pass over the PBR helmet, pure Bevy 0.20.1 / wgpu 30 WGSL).
const HELMET_VISOR_WGSL: &str = r#"
struct ColorGrading {
    balance: mat3x3<f32>,
    saturation: vec3<f32>,
    contrast: vec3<f32>,
    gamma: vec3<f32>,
    gain: vec3<f32>,
    lift: vec3<f32>,
    midtone_range: vec2<f32>,
    exposure: f32,
    hue: f32,
    post_saturation: f32,
};

struct View {
    clip_from_world: mat4x4<f32>,
    unjittered_clip_from_world: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    world_from_view: mat4x4<f32>,
    view_from_world: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
    world_position: vec3<f32>,
    exposure: f32,
    viewport: vec4<f32>,
    main_pass_viewport: vec4<f32>,
    frustum: array<vec4<f32>, 6>,
    lod_view_world_position: vec3<f32>,
    color_grading: ColorGrading,
    mip_bias: f32,
    frame_count: u32,
};

struct MeshData {
    world_from_local: mat3x4<f32>,
    previous_world_from_local: mat3x4<f32>,
    local_from_world_transpose_a: mat2x4<f32>,
    local_from_world_transpose_b: f32,
    flags: u32,
    lightmap_uv_rect: vec2<u32>,
    first_vertex_index: u32,
    current_skin_index: u32,
    material_and_lightmap_bind_group_slot: u32,
    tag: u32,
    morph_descriptor_index: u32,
    metadata_index: u32,
};

struct HelmetVisorUniform {
    studio: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var<storage, read> mesh: array<MeshData>;
@group(3) @binding(0) var<uniform> u: HelmetVisorUniform;
@group(3) @binding(1) var paint_tex: texture_2d<f32>;
@group(3) @binding(2) var paint_smp: sampler;

struct VertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_pos: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) world_normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

fn affine3_to_square(affine: mat3x4<f32>) -> mat4x4<f32> {
    return transpose(mat4x4<f32>(
        affine[0],
        affine[1],
        affine[2],
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    ));
}

@vertex
fn vertex(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let m = mesh[in.instance_index];
    let world_mat = affine3_to_square(m.world_from_local);
    let w_pos = world_mat * vec4<f32>(in.position, 1.0);
    // Exact cofactor normal matrix (immune to non-uniform helmet scale & struct packing)
    let c0 = world_mat[0].xyz;
    let c1 = world_mat[1].xyz;
    let c2 = world_mat[2].xyz;
    let n_mat = mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    out.clip_position = view.clip_from_world * w_pos;
    out.local_pos = in.position;
    out.world_pos = w_pos.xyz;
    out.world_normal = normalize(n_mat * in.normal);
    out.uv = in.uv;
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    if (u.studio > 0.999) {
        discard;
    }
    let paint = textureSample(paint_tex, paint_smp, in.uv).rgb;
    let visor = smoothstep(0.036, 0.135, -in.local_pos.z)
        * smoothstep(-0.165, -0.146, in.local_pos.y)
        * (1.0 - smoothstep(0.265, 0.285, in.local_pos.y))
        * (1.0 - smoothstep(0.017, 0.036, paint.r));
    if (visor < 0.002) {
        discard;
    }
    let v_dir = normalize(view.world_position - in.world_pos);
    let n_w = normalize(in.world_normal);
    let r_world = reflect(-v_dir, n_w);
    let r_view = (view.view_from_world * vec4<f32>(r_world, 0.0)).xyz;
    let trees = sin(r_world.x * 37.0) * 0.026 + sin(r_world.z * 126.0) * 0.011;
    let edge = r_world.y + trees;
    let sky = smoothstep(0.009, 0.069, edge);
    let frame = r_view.x + r_view.y * 0.18;
    let mullion = smoothstep(0.024, 0.044, abs(frame + 0.49));
    let branches = sin(r_world.x * 46.0 + r_world.z * 55.0);
    let shade = smoothstep(-0.98, 0.16, branches) * 0.58 + 0.42;
    let win = smoothstep(-0.17, -0.13, r_view.y) * (1.0 - smoothstep(0.43, 0.49, r_view.y));
    let reflected = mix(vec3<f32>(0.047, 0.068, 0.038) * shade, vec3<f32>(0.202, 0.244, 0.252), sky);
    // Subtle dark-visor slate base sheen where win/mullion mask drops out (matches ref (52,59,62) vs black (2,7,9))
    let base_sheen = vec3<f32>(0.048, 0.056, 0.060) * (1.0 - win * mullion);
    let emissive = (reflected * win * mullion + base_sheen) * visor * (1.0 - u.studio);
    return vec4<f32>(emissive, 1.0);
}
"#;

#[derive(ShaderType, Debug, Clone, Copy)]
struct HelmetVisorUniform {
    studio: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct HelmetVisorMaterial {
    #[uniform(0)]
    uniforms: HelmetVisorUniform,
    #[texture(1)]
    #[sampler(2)]
    paint_tex: Option<Handle<Image>>,
}

impl Material for HelmetVisorMaterial {
    fn vertex_shader() -> ShaderRef {
        HELMET_VISOR_SHADER_HANDLE.into()
    }

    fn fragment_shader() -> ShaderRef {
        HELMET_VISOR_SHADER_HANDLE.into()
    }

    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Add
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
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        descriptor.primitive.cull_mode = Some(Face::Back);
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

/// Public hook so Film mode (`src/film.rs`) can switch Car 27 between exterior,
/// cockpit, and Beat 5 exposed chassis / platen rig cleanly.
#[derive(Resource, Default, Debug, Clone, Copy)]
pub struct CarViewOverride {
    /// When `Some(true)`, forces the exposed studio chassis + load bed (Beat 5).
    /// When `Some(false)`, forces normal road body/cabin mode.
    pub force_studio_orbit: Option<bool>,
    /// When `Some(true)`, shows full exterior body shell (even in onboard/film cuts).
    pub force_exterior: Option<bool>,
    /// Optional Beat 5 rolling platen travel (metres) for bump animation.
    pub platen_travel: Option<f32>,
}

/// Root entity carrying the vehicle's world transform `(x, y, z, yaw, pitch, roll)`.
#[derive(Resource, Debug, Clone, Copy)]
pub struct CarRootEntity(pub Entity);

/// Marker component for exterior meshes (allows post/inspection passes to identify car meshes).
#[derive(Component)]
pub struct CarBodyMesh;

#[derive(Component)]
pub struct CarChassisMesh;

// ---------------------------------------------------------------------------
// Palette definitions (cabin-frame.ts + subframe.ts + driver-restraints.ts)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum FinishId {
    Cage,
    Iron,
    Rubber,
    Pad,
    Steel,
    Trim,
    Sill,
    Socket,
    SubCage,
    SubIron,
    Enamel,
    SubSteel,
    Nickel,
    Bronze,
    SubRubber,
    Bore,
    HarnessWeb,
    HarnessHem,
    HarnessFoam,
    HarnessPlate,
    HarnessIron,
    BuckleRed,
    BuckleLever,
    Jack,
    Lead,
}

impl FinishId {
    fn spec(self) -> (u32, f32, f32) {
        match self {
            Self::Cage => (0x38424b, 0.43, 0.38),
            Self::Iron => (0x505861, 0.35, 0.55),
            Self::Rubber => (0x101418, 0.73, 0.045),
            Self::Pad => (0x1d2225, 0.61, 0.075),
            Self::Steel => (0x727f88, 0.32, 0.66),
            Self::Trim => (0x1b2229, 0.34, 0.40),
            Self::Sill => (0x262b2e, 0.48, 0.28),
            Self::Socket => (0x090b0d, 0.75, 0.04),
            Self::SubCage => (0x3d4851, 0.36, 0.24),
            Self::SubIron => (0x656f7a, 0.38, 0.54),
            Self::Enamel => (0x293039, 0.48, 0.18),
            Self::SubSteel => (0x455363, 0.33, 0.46),
            Self::Nickel => (0x9ba5ae, 0.31, 0.63),
            Self::Bronze => (0xc88534, 0.32, 0.52),
            Self::SubRubber => (0x181b20, 0.68, 0.03),
            Self::Bore => (0x080b0c, 0.67, 0.03),
            Self::HarnessWeb => (0xca581e, 0.81, 0.015),
            Self::HarnessHem => (0xdd7136, 0.72, 0.016),
            Self::HarnessFoam => (0x363b3e, 0.78, 0.018),
            Self::HarnessPlate => (0x6b7478, 0.31, 0.73),
            Self::HarnessIron => (0x363f42, 0.38, 0.61),
            Self::BuckleRed => (0x992320, 0.49, 0.24),
            Self::BuckleLever => (0xba3124, 0.44, 0.24),
            Self::Jack => (0x171c1f, 0.62, 0.09),
            Self::Lead => (0x101316, 0.63, 0.02),
        }
    }
}

#[derive(Default)]
struct GeoBucket {
    pos: Vec<[f32; 3]>,
    norm: Vec<[f32; 3]>,
    idx: Vec<u32>,
}

impl GeoBucket {
    fn push_tri(&mut self, a: Vec3, b: Vec3, c: Vec3, na: Vec3, nb: Vec3, nc: Vec3) {
        let base = self.pos.len() as u32;
        self.pos.extend_from_slice(&[a.to_array(), b.to_array(), c.to_array()]);
        self.norm.extend_from_slice(&[na.to_array(), nb.to_array(), nc.to_array()]);
        self.idx.extend_from_slice(&[base, base + 1, base + 2]);
    }

    fn push_quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3) {
        let n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        self.push_tri(a, b, c, n, n, n);
        self.push_tri(a, c, d, n, n, n);
    }

    fn to_mesh(&self) -> Mesh {
        let uvs = vec![[0.0f32, 0.0]; self.pos.len()];
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos.clone())
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.norm.clone())
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
            .with_inserted_indices(Indices::U32(self.idx.clone()))
    }
}

/// Procedural section builder mirroring `cabin-frame.ts::Sections`.
#[derive(Default)]
struct Sections {
    buckets: HashMap<FinishId, GeoBucket>,
}

impl Sections {
    fn bucket(&mut self, f: FinishId) -> &mut GeoBucket {
        self.buckets.entry(f).or_default()
    }

    fn plate(&mut self, f: FinishId, p: [f32; 3], size: [f32; 3]) {
        let b = self.bucket(f);
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let c = Vec3::from_array(p);
        let v = |sx: f32, sy: f32, sz: f32| c + Vec3::new(sx * hx, sy * hy, sz * hz);
        // 6 faces outward CCW
        b.push_quad(v(-1., -1., 1.), v(1., -1., 1.), v(1., 1., 1.), v(-1., 1., 1.)); // +Z
        b.push_quad(v(1., -1., -1.), v(-1., -1., -1.), v(-1., 1., -1.), v(1., 1., -1.)); // -Z
        b.push_quad(v(1., -1., 1.), v(1., -1., -1.), v(1., 1., -1.), v(1., 1., 1.)); // +X
        b.push_quad(v(-1., -1., -1.), v(-1., -1., 1.), v(-1., 1., 1.), v(-1., 1., -1.)); // -X
        b.push_quad(v(-1., 1., 1.), v(1., 1., 1.), v(1., 1., -1.), v(-1., 1., -1.)); // +Y
        b.push_quad(v(-1., -1., -1.), v(1., -1., -1.), v(1., -1., 1.), v(-1., -1., 1.)); // -Y
    }

    fn plate_rot(&mut self, f: FinishId, p: Vec3, size: [f32; 3], rot: Quat) {
        let b = self.bucket(f);
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let v = |sx: f32, sy: f32, sz: f32| p + rot * Vec3::new(sx * hx, sy * hy, sz * hz);
        b.push_quad(v(-1., -1., 1.), v(1., -1., 1.), v(1., 1., 1.), v(-1., 1., 1.));
        b.push_quad(v(1., -1., -1.), v(-1., -1., -1.), v(-1., 1., -1.), v(1., 1., -1.));
        b.push_quad(v(1., -1., 1.), v(1., -1., -1.), v(1., 1., -1.), v(1., 1., 1.));
        b.push_quad(v(-1., -1., -1.), v(-1., -1., 1.), v(-1., 1., 1.), v(-1., 1., -1.));
        b.push_quad(v(-1., 1., 1.), v(1., 1., 1.), v(1., 1., -1.), v(-1., 1., -1.));
        b.push_quad(v(-1., -1., -1.), v(1., -1., -1.), v(1., -1., 1.), v(-1., -1., 1.));
    }

    fn rod_taper(&mut self, f: FinishId, a: [f32; 3], b_pt: [f32; 3], r0: f32, r1: f32, n: usize, open: bool) {
        let start = Vec3::from_array(a);
        let end = Vec3::from_array(b_pt);
        let axis = end - start;
        let len = axis.length();
        if len < 1e-6 {
            return;
        }
        let dir = axis / len;
        let ref_v = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
        let u = ref_v.cross(dir).normalize();
        let w = dir.cross(u);
        let bkt = self.bucket(f);
        let base = bkt.pos.len() as u32;
        for i in 0..=n {
            let ang = TAU * (i as f32) / (n as f32);
            let radial = u * ang.cos() + w * ang.sin();
            bkt.pos.push((start + radial * r0).to_array());
            bkt.norm.push(radial.to_array());
            bkt.pos.push((end + radial * r1).to_array());
            bkt.norm.push(radial.to_array());
        }
        for i in 0..n as u32 {
            let k = base + i * 2;
            bkt.idx.extend_from_slice(&[k, k + 2, k + 3, k, k + 3, k + 1]);
        }
        if !open {
            let cs = bkt.pos.len() as u32;
            bkt.pos.push(start.to_array());
            bkt.norm.push((-dir).to_array());
            let ce = bkt.pos.len() as u32;
            bkt.pos.push(end.to_array());
            bkt.norm.push(dir.to_array());
            for i in 0..n {
                let a0 = TAU * i as f32 / n as f32;
                let a1 = TAU * (i + 1) as f32 / n as f32;
                let p0 = start + (u * a0.cos() + w * a0.sin()) * r0;
                let p1 = start + (u * a1.cos() + w * a1.sin()) * r0;
                bkt.push_tri(start, p1, p0, -dir, -dir, -dir);
                let q0 = end + (u * a0.cos() + w * a0.sin()) * r1;
                let q1 = end + (u * a1.cos() + w * a1.sin()) * r1;
                bkt.push_tri(end, q0, q1, dir, dir, dir);
            }
            let _ = (cs, ce);
        }
    }

    fn rod(&mut self, f: FinishId, a: [f32; 3], b: [f32; 3], r: f32, n: usize, open: bool) {
        self.rod_taper(f, a, b, r, r, n, open);
    }

    fn sphere(&mut self, f: FinishId, center: Vec3, radii: Vec3, segs: usize, rings: usize) {
        let bkt = self.bucket(f);
        let base = bkt.pos.len() as u32;
        for r in 0..=rings {
            let v = PI * r as f32 / rings as f32;
            let sv = v.sin();
            let cv = v.cos();
            for s in 0..=segs {
                let u = TAU * s as f32 / segs as f32;
                let n = Vec3::new(sv * u.cos(), cv, sv * u.sin());
                bkt.pos.push((center + n * radii).to_array());
                bkt.norm.push((n / radii).normalize_or(Vec3::Y).to_array());
            }
        }
        let stride = (segs + 1) as u32;
        for r in 0..rings as u32 {
            for s in 0..segs as u32 {
                let a = base + r * stride + s;
                let b = a + stride;
                bkt.idx.extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
            }
        }
    }

    fn path(&mut self, f: FinishId, pts: &[[f32; 3]], r: f32, steps: usize, n: usize) {
        if pts.len() < 2 {
            return;
        }
        let sampled = sample_catmull_rom(pts, steps);
        let bkt = self.bucket(f);
        let mut prev_u = Vec3::X;
        let base = bkt.pos.len() as u32;
        for (si, &p) in sampled.iter().enumerate() {
            let tangent = if si == 0 {
                (sampled[1] - sampled[0]).normalize_or(Vec3::Y)
            } else if si + 1 == sampled.len() {
                (sampled[si] - sampled[si - 1]).normalize_or(Vec3::Y)
            } else {
                (sampled[si + 1] - sampled[si - 1]).normalize_or(Vec3::Y)
            };
            let ref_v = if si == 0 {
                if tangent.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }
            } else {
                prev_u
            };
            let w = tangent.cross(ref_v).normalize_or(Vec3::Z);
            let u = w.cross(tangent).normalize_or(Vec3::X);
            prev_u = u;
            for j in 0..=n {
                let ang = TAU * j as f32 / n as f32;
                let radial = u * ang.cos() + w * ang.sin();
                bkt.pos.push((p + radial * r).to_array());
                bkt.norm.push(radial.to_array());
            }
        }
        let stride = (n + 1) as u32;
        for si in 0..sampled.len().saturating_sub(1) as u32 {
            for j in 0..n as u32 {
                let a = base + si * stride + j;
                let b = a + stride;
                bkt.idx.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
            }
        }
    }

    fn spawn(
        self,
        commands: &mut Commands,
        parent: Entity,
        meshes: &mut Assets<Mesh>,
        mat_cache: &HashMap<FinishId, Handle<StandardMaterial>>,
        name: &'static str,
        chassis_marker: bool,
    ) -> Entity {
        let group = commands
            .spawn((Name::new(name), Transform::default(), Visibility::default()))
            .id();
        commands.entity(parent).add_child(group);
        for (fid, bucket) in self.buckets {
            if bucket.idx.is_empty() {
                continue;
            }
            let mh = meshes.add(bucket.to_mesh());
            let mut ec = commands.spawn((
                Mesh3d(mh),
                MeshMaterial3d(mat_cache[&fid].clone()),
                Transform::default(),
            ));
            if chassis_marker {
                ec.insert(CarChassisMesh);
            } else {
                ec.insert(CarBodyMesh);
            }
            let child = ec.id();
            commands.entity(group).add_child(child);
        }
        group
    }
}

fn sample_catmull_rom(pts: &[[f32; 3]], steps: usize) -> Vec<Vec3> {
    let v: Vec<Vec3> = pts.iter().map(|&p| Vec3::from_array(p)).collect();
    let n = v.len();
    if n < 2 {
        return v;
    }
    let mut out = Vec::with_capacity(steps + 1);
    for s in 0..=steps {
        let t = (s as f32 / steps as f32) * (n - 1) as f32;
        let i = (t.floor() as usize).min(n - 2);
        let u = t - i as f32;
        let p0 = if i > 0 { v[i - 1] } else { v[0] * 2.0 - v[1] };
        let p1 = v[i];
        let p2 = v[i + 1];
        let p3 = if i + 2 < n { v[i + 2] } else { v[n - 1] * 2.0 - v[n - 2] };
        let u2 = u * u;
        let u3 = u2 * u;
        let p = 0.5
            * ((2.0 * p1)
                + (-p0 + p2) * u
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3);
        out.push(p);
    }
    out
}

fn make_finish_materials(materials: &mut Assets<StandardMaterial>, studio_boost: f32) -> HashMap<FinishId, Handle<StandardMaterial>> {
    let all = [
        FinishId::Cage,
        FinishId::Iron,
        FinishId::Rubber,
        FinishId::Pad,
        FinishId::Steel,
        FinishId::Trim,
        FinishId::Sill,
        FinishId::Socket,
        FinishId::SubCage,
        FinishId::SubIron,
        FinishId::Enamel,
        FinishId::SubSteel,
        FinishId::Nickel,
        FinishId::Bronze,
        FinishId::SubRubber,
        FinishId::Bore,
        FinishId::HarnessWeb,
        FinishId::HarnessHem,
        FinishId::HarnessFoam,
        FinishId::HarnessPlate,
        FinishId::HarnessIron,
        FinishId::BuckleRed,
        FinishId::BuckleLever,
        FinishId::Jack,
        FinishId::Lead,
    ];
    let mut map = HashMap::new();
    for id in all {
        let (hex, rough, metal) = id.spec();
        let r = ((hex >> 16) & 0xff) as f32 / 255.0;
        let g = ((hex >> 8) & 0xff) as f32 / 255.0;
        let b = (hex & 0xff) as f32 / 255.0;
        let col = Color::srgb(
            (r * studio_boost).min(1.0),
            (g * studio_boost).min(1.0),
            (b * studio_boost).min(1.0),
        );
        map.insert(
            id,
            materials.add(StandardMaterial {
                base_color: col,
                perceptual_roughness: rough,
                metallic: metal,
                double_sided: true,
                cull_mode: None,
                ..default()
            }),
        );
    }
    map
}

// ---------------------------------------------------------------------------
// Baked ss4.bin AO reader (reads only the 9 car per-vertex AO arrays directly)
// ---------------------------------------------------------------------------

fn load_ss4_car_ao() -> HashMap<String, Vec<u8>> {
    let mut out = HashMap::new();
    let Ok(buf) = std::fs::read("assets/light/ss4.bin") else {
        warn!("assets/light/ss4.bin not found; car AO skipped");
        return out;
    };
    if buf.len() < 40 || &buf[0..4] != b"SS4B" {
        return out;
    }
    let u32_at = |cur: &mut usize| -> Option<u32> {
        let end = (*cur).checked_add(4)?;
        let bytes: [u8; 4] = buf.get(*cur..end)?.try_into().ok()?;
        *cur = end;
        Some(u32::from_le_bytes(bytes))
    };
    let mut cur = 4usize;
    let ver = u32_at(&mut cur).unwrap_or(0);
    if ver != 1 {
        return out;
    }
    let cols = u32_at(&mut cur).unwrap_or(0) as usize;
    let rows = u32_at(&mut cur).unwrap_or(0) as usize;
    cur += 8; // start, step
    let width = u32_at(&mut cur).unwrap_or(0) as usize;
    let height = u32_at(&mut cur).unwrap_or(0) as usize;
    let meshes = u32_at(&mut cur).unwrap_or(0) as usize;
    cur += 16; // 4 sample counts
    cur += cols * 4; // offsets
    cur += cols * rows * 4 * 2; // floor + elevated
    cur += 4 * width * height; // RGBE env probe
    for _ in 0..meshes {
        if cur + 100 > buf.len() {
            break;
        }
        let name_bytes = &buf[cur..cur + 96];
        let nul = name_bytes.iter().position(|&b| b == 0).unwrap_or(96);
        let name = String::from_utf8_lossy(&name_bytes[..nul]).to_string();
        cur += 96;
        let Some(n) = u32_at(&mut cur) else { break };
        let n = n as usize;
        if cur + n > buf.len() {
            break;
        }
        out.insert(name, buf[cur..cur + n].to_vec());
        cur += n;
    }
    out
}

fn apply_ao_to_mesh(mesh: &mut Mesh, ao: Option<&[u8]>, tint: [f32; 3], top_range: Option<(f32, f32, f32, f32)>) {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        return;
    };
    let count = pos.len();
    let ao_ok = ao.filter(|a| a.len() == count);
    let mut colors = Vec::with_capacity(count);
    for (i, p) in pos.iter().enumerate() {
        let v_ao = ao_ok.map(|a| 0.28 + 0.72 * (a[i] as f32 / 255.0)).unwrap_or(1.0);
        let grad = if let Some((lo_y, hi_y, lo_g, hi_g)) = top_range {
            let t = ((p[1] - lo_y) / (hi_y - lo_y)).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            lo_g + (hi_g - lo_g) * s
        } else {
            1.0
        };
        let k = v_ao * grad;
        colors.push([tint[0] * k, tint[1] * k, tint[2] * k, 1.0]);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}

// ---------------------------------------------------------------------------
// Geometry surgeries ported 1:1 from bodywork.ts, dashboard.ts, strut.ts, driver-gear.ts
// ---------------------------------------------------------------------------

fn read_indices_u32(mesh: &Mesh) -> Option<Vec<u32>> {
    match mesh.indices()? {
        Indices::U16(v) => Some(v.iter().map(|&i| i as u32).collect()),
        Indices::U32(v) => Some(v.clone()),
    }
}

/// bodywork.ts::closePane — closes the single triangular gap in the near windscreen edge.
fn close_windscreen_pane(mesh: &mut Mesh) {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        return;
    };
    let find_near = |tx: f32, ty: f32, tz: f32| -> Option<u32> {
        let mut found = None;
        let mut least = 0.00025f32 * 0.00025f32;
        for (i, p) in pos.iter().enumerate() {
            let sq = (p[0] - tx).powi(2) + (p[1] - ty).powi(2) + (p[2] - tz).powi(2);
            if sq < least {
                least = sq;
                found = Some(i as u32);
            }
        }
        found
    };
    let Some(a) = find_near(-0.0447, 0.1287, 0.1135) else { return };
    let Some(b) = find_near(-0.0403, 0.0642, 0.2034) else { return };
    let Some(c) = find_near(-0.0007, 0.0652, 0.1985) else { return };
    if let Some(mut idx) = read_indices_u32(mesh) {
        idx.extend_from_slice(&[a, b, c]);
        mesh.insert_indices(Indices::U32(idx));
    }
}

/// bodywork.ts::cutBonnet — clips car shell at `z >= 0.236`, `y >= -0.037` with edge interpolation.
fn cut_bonnet(src: &Mesh) -> Option<Mesh> {
    let VertexAttributeValues::Float32x3(pos) = src.attribute(Mesh::ATTRIBUTE_POSITION)? else {
        return None;
    };
    let norm = match src.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => Some(n.as_slice()),
        _ => None,
    };
    let uv = match src.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(VertexAttributeValues::Float32x2(u)) => Some(u.as_slice()),
        _ => None,
    };
    let idx = read_indices_u32(src)?;
    let boundary = 0.236f32;

    let mut out_pos = Vec::<[f32; 3]>::new();
    let mut out_norm = Vec::<[f32; 3]>::new();
    let mut out_uv = Vec::<[f32; 2]>::new();
    let mut out_idx = Vec::<u32>::new();
    let mut reuse = HashMap::<u32, u32>::new();

    let mut push_vert = |i: u32, j: u32| -> u32 {
        if i == j
            && let Some(&k) = reuse.get(&i)
        {
            return k;
        }
        let pi = pos[i as usize];
        let pj = pos[j as usize];
        let t = if i == j {
            0.0
        } else {
            let dz = pj[2] - pi[2];
            if dz.abs() < 1e-8 { 0.0 } else { (boundary - pi[2]) / dz }
        };
        let k = out_pos.len() as u32;
        out_pos.push([
            pi[0] + (pj[0] - pi[0]) * t,
            pi[1] + (pj[1] - pi[1]) * t,
            pi[2] + (pj[2] - pi[2]) * t,
        ]);
        if let Some(ns) = norm {
            let ni = ns[i as usize];
            let nj = ns[j as usize];
            out_norm.push(
                Vec3::new(
                    ni[0] + (nj[0] - ni[0]) * t,
                    ni[1] + (nj[1] - ni[1]) * t,
                    ni[2] + (nj[2] - ni[2]) * t,
                )
                .normalize_or(Vec3::Y)
                .to_array(),
            );
        }
        if let Some(us) = uv {
            let ui = us[i as usize];
            let uj = us[j as usize];
            out_uv.push([ui[0] + (uj[0] - ui[0]) * t, ui[1] + (uj[1] - ui[1]) * t]);
        }
        if i == j {
            reuse.insert(i, k);
        }
        k
    };

    let mut poly = Vec::<u32>::with_capacity(4);
    for tri in idx.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        let max_z = pos[a as usize][2].max(pos[b as usize][2]).max(pos[c as usize][2]);
        if max_z < boundary {
            continue;
        }
        let max_y = pos[a as usize][1].max(pos[b as usize][1]).max(pos[c as usize][1]);
        if max_y < -0.037 {
            continue;
        }
        poly.clear();
        for j in 0..3 {
            let cur = tri[j];
            let next = tri[(j + 1) % 3];
            let inside = pos[cur as usize][2] >= boundary;
            if inside {
                poly.push(push_vert(cur, cur));
            }
            if inside != (pos[next as usize][2] >= boundary) {
                poly.push(push_vert(cur, next));
            }
        }
        for j in 2..poly.len() {
            out_idx.extend_from_slice(&[poly[0], poly[j - 1], poly[j]]);
        }
    }

    if out_pos.is_empty() || out_idx.is_empty() {
        return None;
    }
    let mut m = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, out_pos)
        .with_inserted_indices(Indices::U32(out_idx));
    if !out_norm.is_empty() {
        m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, out_norm);
    } else {
        m.compute_normals();
    }
    if !out_uv.is_empty() {
        m.insert_attribute(Mesh::ATTRIBUTE_UV_0, out_uv);
    }
    Some(m)
}

/// bodywork.ts::sideLights — polycarbonate side window glazing tucked inside rebates.
fn build_side_lights() -> Mesh {
    let mut pos = Vec::<[f32; 3]>::new();
    let mut idx = Vec::<u32>::new();
    for s in [-1.0f32, 1.0] {
        let base = pos.len() as u32;
        for j in 0..=10 {
            let u = j as f32 / 10.0;
            for i in 0..=18 {
                let t = i as f32 / 18.0;
                let y = 0.049 + u * 0.11;
                let z = (-0.383 + 0.063 * u) + ((0.156 - 0.12 * u) - (-0.383 + 0.063 * u)) * t;
                let x = (0.223 - 0.039 * u - 0.011 * t * t + 0.003 * (PI * u).sin()
                    - 0.006 * (1.0 - t).powi(4))
                    * s
                    + 0.0015;
                pos.push([x, y, z]);
                if i > 0 && j > 0 {
                    let k = base + (j * 19 + i) as u32;
                    idx.extend_from_slice(&[k - 20, k - 1, k, k, k - 19, k - 20]);
                }
            }
        }
    }
    let uvs = vec![[0.0f32, 0.0]; pos.len()];
    let mut m = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(idx));
    m.compute_normals();
    m
}

/// Builds flush door decal & rear numberplate meshes projected directly from car-27 shell.
fn build_door_and_plate_decals(shell: &Mesh) -> Option<Mesh> {
    let VertexAttributeValues::Float32x3(pos) = shell.attribute(Mesh::ATTRIBUTE_POSITION)? else {
        return None;
    };
    let norm = match shell.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => n.as_slice(),
        _ => return None,
    };
    let idx = read_indices_u32(shell)?;
    let mut out_pos = Vec::<[f32; 3]>::new();
    let mut out_norm = Vec::<[f32; 3]>::new();
    let mut out_uv = Vec::<[f32; 2]>::new();
    let mut out_idx = Vec::<u32>::new();

    for tri in idx.chunks_exact(3) {
        let pts = [pos[tri[0] as usize], pos[tri[1] as usize], pos[tri[2] as usize]];
        let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
        let cy = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
        let cz = (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0;

        // Door emblem regions
        if cx.abs() > 0.211 {
            let s = cx.signum();
            let u = (-(cz - 0.013) * s) / 0.137 + 0.5;
            let v = (cy + 0.098) / 0.129;
            if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                let base = out_pos.len() as u32;
                for &vi in tri {
                    let p = pos[vi as usize];
                    let n = Vec3::from_array(norm[vi as usize]).normalize_or(Vec3::X * s);
                    let vu = ((-(p[2] - 0.013) * s) / 0.137 + 0.5) * 0.782 + 0.109;
                    let vv = ((p[1] + 0.098) / 0.129) * 0.759 + 0.1205;
                    out_pos.push((Vec3::from_array(p) + n * 0.0007).to_array());
                    out_norm.push(n.to_array());
                    out_uv.push([vu, 1.0 - vv]);
                }
                out_idx.extend_from_slice(&[base, base + 1, base + 2]);
            }
        }
        // Rear registration plate region — clip each triangle along the pu = 0.27 seam
        // so the "27" badge and "ALDER VALLEY MC" strip never stretch across a single face.
        if cz < -0.456 {
            let pu = -cx / 0.119 + 0.5;
            let pv = (cy + 0.003) / 0.031;
            if (0.0..=1.0).contains(&pu) && (0.0..=1.0).contains(&pv) {
                let split_x = 0.119 * (0.5 - 0.27); // pu = 0.27 => x = +0.02737
                let v_raw: [(Vec3, Vec3); 3] = [
                    (Vec3::from_array(pos[tri[0] as usize]), Vec3::from_array(norm[tri[0] as usize]).normalize_or(-Vec3::Z)),
                    (Vec3::from_array(pos[tri[1] as usize]), Vec3::from_array(norm[tri[1] as usize]).normalize_or(-Vec3::Z)),
                    (Vec3::from_array(pos[tri[2] as usize]), Vec3::from_array(norm[tri[2] as usize]).normalize_or(-Vec3::Z)),
                ];
                let clip_side = |keep_club: bool, out_pos: &mut Vec<[f32; 3]>, out_norm: &mut Vec<[f32; 3]>, out_uv: &mut Vec<[f32; 2]>, out_idx: &mut Vec<u32>| {
                    let mut poly: Vec<(Vec3, Vec3)> = Vec::with_capacity(4);
                    for j in 0..3 {
                        let (pa, na) = v_raw[j];
                        let (pb, nb) = v_raw[(j + 1) % 3];
                        let in_a = if keep_club { pa.x <= split_x } else { pa.x >= split_x };
                        let in_b = if keep_club { pb.x <= split_x } else { pb.x >= split_x };
                        if in_a {
                            poly.push((pa, na));
                        }
                        if in_a != in_b {
                            let dx = pb.x - pa.x;
                            let t = if dx.abs() < 1e-8 { 0.0 } else { ((split_x - pa.x) / dx).clamp(0.0, 1.0) };
                            poly.push((pa.lerp(pb, t), na.lerp(nb, t).normalize_or(-Vec3::Z)));
                        }
                    }
                    if poly.len() < 3 {
                        return;
                    }
                    let base = out_pos.len() as u32;
                    for (p, n) in &poly {
                        let vpu = -p.x / 0.119 + 0.5;
                        let vpv = (p.y + 0.003) / 0.031;
                        let (tu, tv) = if keep_club {
                            ((vpu - 0.27) * 1.01 + 0.124, vpv * 0.147 + 0.73)
                        } else {
                            (vpu * 2.65 + 0.147, vpv * 0.576 + 0.15)
                        };
                        out_pos.push((*p + *n * 0.0009).to_array());
                        out_norm.push(n.to_array());
                        out_uv.push([tu.clamp(0.0, 1.0), 1.0 - tv.clamp(0.0, 1.0)]);
                    }
                    for j in 2..poly.len() as u32 {
                        out_idx.extend_from_slice(&[base, base + j - 1, base + j]);
                    }
                };
                clip_side(false, &mut out_pos, &mut out_norm, &mut out_uv, &mut out_idx);
                clip_side(true, &mut out_pos, &mut out_norm, &mut out_uv, &mut out_idx);
            }
        }
    }
    if out_idx.is_empty() {
        return None;
    }
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, out_pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, out_norm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, out_uv)
            .with_inserted_indices(Indices::U32(out_idx)),
    )
}

/// dashboard.ts::closeDemisterSeam — stitches the 15 repaired vertices (33190 -> 33205).
fn close_demister_seam(mesh: &mut Mesh) {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        return;
    };
    if pos.len() != 33190 || (pos[4711][2] - 0.056).abs() > 0.001 || (pos[3793][0] - 0.008).abs() > 0.001 {
        return;
    }
    let Some(mut idx) = read_indices_u32(mesh) else { return };
    let repair: [usize; 15] = [
        4711, 3793, 3746, 4711, 4689, 3793, 4722, 4224, 4223, 4722, 4223, 4711, 4711, 4223, 4208,
    ];
    let old_count = pos.len() as u32;
    let mut new_pos = pos.clone();
    for &id in &repair {
        new_pos.push(pos[id]);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, new_pos);

    if let Some(VertexAttributeValues::Float32x3(norm)) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        let mut nn = norm.clone();
        for &id in &repair {
            nn.push(norm[id]);
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, nn);
    }
    if let Some(VertexAttributeValues::Float32x2(uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
        let mut nuv = uv.clone();
        for &id in &repair {
            let u = uv[id][0];
            let v = uv[id][1];
            nuv.push([0.179 + 0.22 * (u - 0.158), 0.554 + 0.62 * (v - 0.532)]);
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, nuv);
    }
    if let Some(VertexAttributeValues::Float32x4(tan)) = mesh.attribute(Mesh::ATTRIBUTE_TANGENT) {
        let mut nt = tan.clone();
        for &id in &repair {
            nt.push(tan[id]);
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, nt);
    }
    for i in 0..repair.len() as u32 {
        idx.push(old_count + i);
    }
    mesh.insert_indices(Indices::U32(idx));
}

struct WiperLeverTip {
    i: usize,
    x: f32,
    y: f32,
    nx: f32,
    ny: f32,
    w: f32,
}

fn collect_wiper_lever_tips(mesh: &Mesh) -> Vec<WiperLeverTip> {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        return Vec::new();
    };
    let norm = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => n.as_slice(),
        _ => return Vec::new(),
    };
    let smooth = |x: f32, a: f32, b: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut out = Vec::new();
    for (i, p) in pos.iter().enumerate() {
        let (x, y, z) = (p[0], p[1], p[2]);
        if z.abs() > 0.009 || y >= 0.0 || y < -0.024 || x < 0.177 {
            continue;
        }
        let w = smooth(x, 0.177, 0.181) * smooth(y, -0.023, -0.012);
        out.push(WiperLeverTip {
            i,
            x: x - 0.177,
            y: y + 0.019,
            nx: norm[i][0],
            ny: norm[i][1],
            w,
        });
    }
    out
}

/// strut.ts::gravelWheel — removes the 5 co-planar triangles capping the outer rim.
fn strip_gravel_wheel_cap(mesh: &mut Mesh) {
    let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
        return;
    };
    let Some(idx) = read_indices_u32(mesh) else { return };
    let is_rim = |i: u32| {
        let p = pos[i as usize];
        (p[0] - 0.124756).abs() < 0.00005 && p[1].hypot(p[2]) > 0.302
    };
    let mut keep = Vec::with_capacity(idx.len());
    for t in idx.chunks_exact(3) {
        if !(is_rim(t[0]) && is_rim(t[1]) && is_rim(t[2])) {
            keep.extend_from_slice(t);
        }
    }
    mesh.insert_indices(Indices::U32(keep));
}

/// Extracts glowing curved headlight lenses directly from the car-27 shell so they never sit buried behind the bumper.
fn build_headlight_lenses(shell: &Mesh) -> Option<Mesh> {
    let VertexAttributeValues::Float32x3(pos) = shell.attribute(Mesh::ATTRIBUTE_POSITION)? else {
        return None;
    };
    let norm = match shell.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => n.as_slice(),
        _ => return None,
    };
    let idx = read_indices_u32(shell)?;
    let mut out_pos = Vec::<[f32; 3]>::new();
    let mut out_norm = Vec::<[f32; 3]>::new();
    let mut out_uv = Vec::<[f32; 2]>::new();
    let mut out_idx = Vec::<u32>::new();
    for tri in idx.chunks_exact(3) {
        let p0 = Vec3::from_array(pos[tri[0] as usize]);
        let p1 = Vec3::from_array(pos[tri[1] as usize]);
        let p2 = Vec3::from_array(pos[tri[2] as usize]);
        let c = (p0 + p1 + p2) / 3.0;
        if (0.126..=0.232).contains(&c.x.abs()) && (-0.035..=0.001).contains(&c.y) && c.z > 0.443 {
            let base = out_pos.len() as u32;
            for &vi in tri {
                let p = Vec3::from_array(pos[vi as usize]);
                let n = Vec3::from_array(norm[vi as usize]).normalize_or(Vec3::Z);
                out_pos.push((p + n * 0.0009).to_array());
                out_norm.push(n.to_array());
                out_uv.push([0.5, 0.5]);
            }
            out_idx.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    if out_idx.is_empty() {
        return None;
    }
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, out_pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, out_norm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, out_uv)
            .with_inserted_indices(Indices::U32(out_idx)),
    )
}

/// Extract rear hatchback glazing directly from `car-27.glb` (`bodywork.ts:163`, roughness < 0.09)
/// and map `horizon.webp` spruce silhouettes across the dark tinted glass panes.
fn build_rear_window_glass(shell: &Mesh, mr_img: Option<&Image>) -> Option<Mesh> {
    let VertexAttributeValues::Float32x3(pos) = shell.attribute(Mesh::ATTRIBUTE_POSITION)? else {
        return None;
    };
    let norm = match shell.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => n.as_slice(),
        _ => return None,
    };
    let uvs = match shell.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(VertexAttributeValues::Float32x2(u)) => u.as_slice(),
        _ => return None,
    };
    let idx = read_indices_u32(shell)?;
    let sample_rough = |u: f32, v: f32| -> f32 {
        let Some(img) = mr_img else { return 1.0; };
        let fmt = img.texture_descriptor.format;
        if fmt != TextureFormat::Rgba8Unorm && fmt != TextureFormat::Rgba8UnormSrgb {
            return 1.0;
        }
        let Some(data) = img.data.as_ref() else { return 1.0; };
        let w = img.texture_descriptor.size.width as usize;
        let h = img.texture_descriptor.size.height as usize;
        if w == 0 || h == 0 || data.len() < w * h * 4 {
            return 1.0;
        }
        let px = ((u.rem_euclid(1.0) * (w - 1) as f32).round() as usize).min(w - 1);
        let py = ((v.rem_euclid(1.0) * (h - 1) as f32).round() as usize).min(h - 1);
        data[(py * w + px) * 4 + 1] as f32 / 255.0
    };
    let mut out_pos = Vec::<[f32; 3]>::new();
    let mut out_norm = Vec::<[f32; 3]>::new();
    let mut out_uv = Vec::<[f32; 2]>::new();
    let mut out_idx = Vec::<u32>::new();
    for tri in idx.chunks_exact(3) {
        let p0 = Vec3::from_array(pos[tri[0] as usize]);
        let p1 = Vec3::from_array(pos[tri[1] as usize]);
        let p2 = Vec3::from_array(pos[tri[2] as usize]);
        let c = (p0 + p1 + p2) / 3.0;
        if c.z > -0.34 || c.y < 0.056 || c.y > 0.17 || c.x.abs() > 0.21 {
            continue;
        }
        let cu = (uvs[tri[0] as usize][0] + uvs[tri[1] as usize][0] + uvs[tri[2] as usize][0]) / 3.0;
        let cv = (uvs[tri[0] as usize][1] + uvs[tri[1] as usize][1] + uvs[tri[2] as usize][1]) / 3.0;
        if sample_rough(cu, cv) > 0.095 {
            continue;
        }
        let base = out_pos.len() as u32;
        for &vi in tri {
            let p = Vec3::from_array(pos[vi as usize]);
            let mut n = Vec3::from_array(norm[vi as usize]).normalize_or(Vec3::NEG_Z);
            if n.z > 0.0 {
                n = -n;
            }
            out_pos.push((p + n * 0.0008 + Vec3::new(0.0, 0.0, -0.0012)).to_array());
            out_norm.push(n.to_array());
            // Upright spruce silhouette reflection across the twin hatch panes
            let ru = (0.5 + p.x * 1.9).clamp(0.02, 0.98);
            let rv = (1.0 - (p.y - 0.048) * 6.8).clamp(0.05, 0.98);
            out_uv.push([ru, rv]);
        }
        out_idx.extend_from_slice(&[base, base + 1, base + 2]);
    }
    if out_idx.is_empty() {
        return None;
    }
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, out_pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, out_norm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, out_uv)
            .with_inserted_indices(Indices::U32(out_idx)),
    )
}

/// Extract contoured rear taillight/reverse lenses directly from `car-27.glb` (`bodywork.ts:183`).
/// Uses the base-color red-dominance mask (`r - g > 0.045`) and flips inverted rear normals so zero
/// trim triangles glow and zero right-lamp triangles z-fight behind the shell.
fn build_rear_lamp_lenses(shell: &Mesh, base_img: Option<&Image>, reverse_only: bool) -> Option<Mesh> {
    let VertexAttributeValues::Float32x3(pos) = shell.attribute(Mesh::ATTRIBUTE_POSITION)? else {
        return None;
    };
    let norm = match shell.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(n)) => n.as_slice(),
        _ => return None,
    };
    let uvs = match shell.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(VertexAttributeValues::Float32x2(u)) => Some(u.as_slice()),
        _ => None,
    };
    let idx = read_indices_u32(shell)?;
    let sample_rg = |u: f32, v: f32| -> f32 {
        let Some(img) = base_img else { return 1.0; };
        if img.texture_descriptor.format != TextureFormat::Rgba8UnormSrgb
            && img.texture_descriptor.format != TextureFormat::Rgba8Unorm
        {
            return 1.0;
        }
        let Some(data) = img.data.as_ref() else { return 1.0; };
        let w = img.texture_descriptor.size.width as usize;
        let h = img.texture_descriptor.size.height as usize;
        if w == 0 || h == 0 || data.len() < w * h * 4 {
            return 1.0;
        }
        let px = ((u.rem_euclid(1.0) * (w - 1) as f32).round() as usize).min(w - 1);
        let py = ((v.rem_euclid(1.0) * (h - 1) as f32).round() as usize).min(h - 1);
        let o = (py * w + px) * 4;
        (data[o] as f32 - data[o + 1] as f32) / 255.0
    };
    let mut out_pos = Vec::<[f32; 3]>::new();
    let mut out_norm = Vec::<[f32; 3]>::new();
    let mut out_uv = Vec::<[f32; 2]>::new();
    let mut out_idx = Vec::<u32>::new();
    for tri in idx.chunks_exact(3) {
        let p0 = Vec3::from_array(pos[tri[0] as usize]);
        let p1 = Vec3::from_array(pos[tri[1] as usize]);
        let p2 = Vec3::from_array(pos[tri[2] as usize]);
        let c = (p0 + p1 + p2) / 3.0;
        let ax = c.x.abs();
        let in_tail = (-0.009..=0.028).contains(&c.y) && c.z < -0.40 && (0.175..=0.236).contains(&ax);
        if !in_tail {
            continue;
        }
        let is_red = if let Some(uv) = uvs {
            let cu = (uv[tri[0] as usize][0] + uv[tri[1] as usize][0] + uv[tri[2] as usize][0]) / 3.0;
            let cv = (uv[tri[0] as usize][1] + uv[tri[1] as usize][1] + uv[tri[2] as usize][1]) / 3.0;
            sample_rg(cu, cv) > 0.045
        } else {
            true
        };
        let match_band = if reverse_only {
            is_red && (0.181..=0.194).contains(&ax) && (0.002..=0.017).contains(&c.y)
        } else {
            is_red
        };
        if match_band {
            let base = out_pos.len() as u32;
            for &vi in tri {
                let p = Vec3::from_array(pos[vi as usize]);
                let mut n = Vec3::from_array(norm[vi as usize]).normalize_or(Vec3::NEG_Z);
                // car-27.glb has inverted (+Z) normals on right taillight faces; force outward rearward (-Z).
                if n.z > 0.0 {
                    n = -n;
                }
                let off = if reverse_only { 0.0018 } else { 0.0014 };
                let z_bias = if reverse_only { -0.0024 } else { -0.0020 };
                out_pos.push((p + n * off + Vec3::new(0.0, 0.0, z_bias)).to_array());
                out_norm.push(n.to_array());
                out_uv.push([0.5, 0.5]);
            }
            out_idx.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    if out_idx.is_empty() {
        return None;
    }
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, out_pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, out_norm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, out_uv)
            .with_inserted_indices(Indices::U32(out_idx)),
    )
}

/// Inner closing upper semicircle wheel arch cap matching `bodywork.ts:253`.
fn build_wheel_arch_cap() -> Mesh {
    let segs = 20usize;
    let r = 0.107f32;
    let mut pos = Vec::with_capacity(segs + 2);
    let mut norm = Vec::with_capacity(segs + 2);
    let mut uvs = Vec::with_capacity(segs + 2);
    let mut idx = Vec::with_capacity(segs * 3);
    pos.push([0.0, 0.0, 0.0]);
    norm.push([1.0, 0.0, 0.0]);
    uvs.push([0.5, 0.5]);
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let a = PI * t;
        let y = r * a.sin();
        let z = r * a.cos();
        pos.push([0.0, y, z]);
        norm.push([1.0, 0.0, 0.0]);
        uvs.push([0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()]);
        if i < segs {
            idx.extend_from_slice(&[0, (i + 1) as u32, (i + 2) as u32]);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, norm)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(idx))
}

/// Open-ended upper half-cylinder wheel arch liner matching `bodywork.ts:251`.
/// Avoids solid bottom caps protruding beside the rear mudflaps in Chase view.
fn build_wheel_arch_liner() -> Mesh {
    let segs = 20usize;
    let r = 0.103f32;
    let half_w = 0.043f32;
    let mut pos = Vec::with_capacity((segs + 1) * 2);
    let mut norm = Vec::with_capacity((segs + 1) * 2);
    let mut uvs = Vec::with_capacity((segs + 1) * 2);
    let mut idx = Vec::with_capacity(segs * 6);
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let a = PI * t; // 0..PI upper arch only (y >= 0)
        let y = r * a.sin();
        let z = r * a.cos();
        let n = Vec3::new(0.0, -a.sin(), -a.cos()).to_array();
        pos.push([-half_w, y, z]);
        pos.push([half_w, y, z]);
        norm.push(n);
        norm.push(n);
        uvs.push([0.0, t]);
        uvs.push([1.0, t]);
        if i < segs {
            let b = (i * 2) as u32;
            idx.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, norm)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(idx))
}

/// Cached CPU Linear Blend Skinning state for `driver.glb` (parallel-transported 2-bone IK arms + seated legs).
struct DriverSkin {
    jc: usize,
    name_to_joint: HashMap<String, usize>,
    rest_pos: Vec<Vec3>,
    rest_rot: Vec<Quat>,
    rest_scale: Vec<Vec3>,
    inv_bind: Vec<Mat4>,
    suit_inv: Mat4,
    vcount: usize,
    base_pos: Vec<[f32; 3]>,
    base_norm: Vec<[f32; 3]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

impl DriverSkin {
    fn from_glb_and_tailored_mesh(mesh: &Mesh) -> Option<Self> {
        let bytes = std::fs::read("assets/models/driver.glb").ok()?;
        if bytes.len() < 28 || &bytes[0..4] != b"glTF" {
            return None;
        }
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let json_start = 20usize;
        let json_end = json_start + json_len;
        if json_end + 8 > bytes.len() {
            return None;
        }
        let gltf_json: serde_json::Value = serde_json::from_slice(&bytes[json_start..json_end]).ok()?;
        let bin_len = u32::from_le_bytes(bytes[json_end..json_end + 4].try_into().ok()?) as usize;
        let bin_start = json_end + 8;
        let bin_end = (bin_start + bin_len).min(bytes.len());
        let bin = &bytes[bin_start..bin_end];

        let read_acc_bytes = |acc_idx: usize| -> Option<(&serde_json::Value, &[u8])> {
            let acc = gltf_json.get("accessors")?.get(acc_idx)?;
            let bv_idx = acc.get("bufferView")?.as_u64()? as usize;
            let bv = gltf_json.get("bufferViews")?.get(bv_idx)?;
            let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
                + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let len = bv.get("byteLength")?.as_u64()? as usize;
            Some((acc, bin.get(off..off.saturating_add(len).min(bin.len()))?))
        };

        let skin = gltf_json.get("skins")?.get(0)?;
        let nodes = gltf_json.get("nodes")?.as_array()?;
        let joint_vals = skin.get("joints")?.as_array()?;
        let joint_nodes: Vec<usize> = joint_vals.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect();
        let jc = joint_nodes.len();
        if jc == 0 {
            return None;
        }

        let mut parent_of_node = HashMap::<usize, usize>::new();
        for (ni, node) in nodes.iter().enumerate() {
            if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
                for ch in children {
                    if let Some(ci) = ch.as_u64() {
                        parent_of_node.insert(ci as usize, ni);
                    }
                }
            }
        }
        let mut name_to_joint = HashMap::<String, usize>::new();
        for (ji, &ni) in joint_nodes.iter().enumerate() {
            if let Some(nm) = nodes[ni].get("name").and_then(|v| v.as_str()) {
                name_to_joint.insert(nm.to_string(), ji);
            }
        }

        let node_local_mat = |ni: usize| -> Mat4 {
            let n = &nodes[ni];
            let t = n
                .get("translation")
                .and_then(|v| v.as_array())
                .map(|a| Vec3::new(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32))
                .unwrap_or(Vec3::ZERO);
            let r = n
                .get("rotation")
                .and_then(|v| v.as_array())
                .map(|a| Quat::from_xyzw(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32, a[3].as_f64().unwrap_or(1.0) as f32).normalize())
                .unwrap_or(Quat::IDENTITY);
            let s = n
                .get("scale")
                .and_then(|v| v.as_array())
                .map(|a| Vec3::new(a[0].as_f64().unwrap_or(1.0) as f32, a[1].as_f64().unwrap_or(1.0) as f32, a[2].as_f64().unwrap_or(1.0) as f32))
                .unwrap_or(Vec3::ONE);
            Mat4::from_scale_rotation_translation(s, r, t)
        };

        fn eval_node(ni: usize, parent_of: &HashMap<usize, usize>, local: &dyn Fn(usize) -> Mat4, memo: &mut [Option<Mat4>]) -> Mat4 {
            if let Some(m) = memo[ni] {
                return m;
            }
            let m = if let Some(&p) = parent_of.get(&ni) {
                eval_node(p, parent_of, local, memo) * local(ni)
            } else {
                local(ni)
            };
            memo[ni] = Some(m);
            m
        }
        let mut memo = vec![None; nodes.len()];
        let mut node_world = vec![Mat4::IDENTITY; nodes.len()];
        for ni in 0..nodes.len() {
            node_world[ni] = eval_node(ni, &parent_of_node, &node_local_mat, &mut memo);
        }

        let ibm_idx = skin.get("inverseBindMatrices")?.as_u64()? as usize;
        let (_, ibm_bytes) = read_acc_bytes(ibm_idx)?;
        if ibm_bytes.len() < jc * 64 {
            return None;
        }
        let mut inv_bind = Vec::with_capacity(jc);
        for j in 0..jc {
            let mut f = [0.0f32; 16];
            for k in 0..16 {
                let o = j * 64 + k * 4;
                f[k] = f32::from_le_bytes(ibm_bytes[o..o + 4].try_into().ok()?);
            }
            inv_bind.push(Mat4::from_cols_array(&f));
        }

        let prim_attrs = gltf_json.get("meshes")?.get(0)?.get("primitives")?.get(0)?.get("attributes")?;
        let ji_idx = prim_attrs.get("JOINTS_0")?.as_u64()? as usize;
        let wi_idx = prim_attrs.get("WEIGHTS_0")?.as_u64()? as usize;
        let (ji_acc, ji_bytes) = read_acc_bytes(ji_idx)?;
        let (_, wi_bytes) = read_acc_bytes(wi_idx)?;
        let vcount = ji_acc.get("count")?.as_u64()? as usize;
        let ji_is_u8 = ji_acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(5121) == 5121;

        let base_pos = match mesh.attribute(Mesh::ATTRIBUTE_POSITION)? {
            VertexAttributeValues::Float32x3(p) if p.len() == vcount => p.clone(),
            _ => return None,
        };
        let base_norm = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(n)) if n.len() == vcount => n.clone(),
            _ => vec![[0.0, 1.0, 0.0]; vcount],
        };

        let mut joints = Vec::with_capacity(vcount);
        let mut weights = Vec::with_capacity(vcount);
        for v in 0..vcount {
            let mut j4 = [0u16; 4];
            let mut w4 = [0.0f32; 4];
            for c in 0..4 {
                let wo = v * 16 + c * 4;
                w4[c] = f32::from_le_bytes(wi_bytes[wo..wo + 4].try_into().ok()?);
                j4[c] = if ji_is_u8 {
                    ji_bytes[v * 4 + c] as u16
                } else {
                    u16::from_le_bytes(ji_bytes[v * 8 + c * 2..v * 8 + c * 2 + 2].try_into().ok()?)
                };
            }
            joints.push(j4);
            weights.push(w4);
        }

        let suit_world = Mat4::from_rotation_translation(
            Quat::from_rotation_y(PI * 0.5),
            Vec3::new(-0.344, -0.408, 0.191),
        );
        let suit_inv = suit_world.inverse();
        let mut rest_pos = vec![Vec3::ZERO; jc];
        let mut rest_rot = vec![Quat::IDENTITY; jc];
        let mut rest_scale = vec![Vec3::ONE; jc];
        for j in 0..jc {
            let m = suit_world * node_world[joint_nodes[j]];
            let (s, r, t) = m.to_scale_rotation_translation();
            rest_pos[j] = t;
            rest_rot[j] = r;
            rest_scale[j] = s;
        }

        Some(Self {
            jc,
            name_to_joint,
            rest_pos,
            rest_rot,
            rest_scale,
            inv_bind,
            suit_inv,
            vcount,
            base_pos,
            base_norm,
            joints,
            weights,
        })
    }

    /// Solve seated posture with parallel-transported 2-bone IK arms (zero elbow/wrist twist spikes)
    /// and write deformed POSITION/NORMAL into `mesh`. Returns `[left_elbow, right_elbow]`.
    fn apply_pose(
        &self,
        mesh: &mut Mesh,
        left_hand: Vec3,
        right_hand: Vec3,
        brake: f32,
        throttle: f32,
        look: f32,
        braking: f32,
        roll: f32,
    ) -> [Vec3; 2] {
        let mut posed_pos = self.rest_pos.clone();
        let mut posed_rot = self.rest_rot.clone();
        let smoothstep = |x: f32, a: f32, b: f32| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        // Exact driver.ts:189 Spine02 turn (tilts torso, shoulders & neck smoothly under braking/cornering)
        if let Some(&sp) = self.name_to_joint.get("Spine02") {
            let sp_pos = self.rest_pos[sp];
            let r_sp = Quat::from_euler(EulerRot::XYZ, -0.024 * braking, -0.032 * look, -0.28 * roll);
            posed_rot[sp] = r_sp * self.rest_rot[sp];
            for jname in [
                "Spine01",
                "Spine",
                "neck",
                "Head",
                "LeftShoulder",
                "RightShoulder",
                "LeftArm",
                "RightArm",
            ] {
                if let Some(&ji) = self.name_to_joint.get(jname) {
                    posed_pos[ji] = sp_pos + r_sp * (self.rest_pos[ji] - sp_pos);
                    posed_rot[ji] = r_sp * self.rest_rot[ji];
                }
            }
        }
        let mut elbows = [Vec3::ZERO; 2];

        for (idx, (prefix, side, hand)) in [
            ("Left", -1.0f32, left_hand),
            ("Right", 1.0f32, right_hand),
        ]
        .into_iter()
        .enumerate()
        {
            // Parallel-transported legs (seated thighs -> knees -> shins -> pedals)
            if let (Some(&thigh), Some(&shin), Some(&ankle)) = (
                self.name_to_joint.get(&format!("{prefix}UpLeg")),
                self.name_to_joint.get(&format!("{prefix}Leg")),
                self.name_to_joint.get(&format!("{prefix}Foot")),
            ) {
                let knee = Vec3::new(-0.344 + side * 0.121, 0.535, -0.187);
                let foot = Vec3::new(if side < 0.0 { -0.492 } else { -0.232 }, 0.324, -0.437);
                let thigh_rest_dir = (self.rest_pos[shin] - self.rest_pos[thigh]).normalize_or(Vec3::NEG_Y);
                let shin_rest_dir = (self.rest_pos[ankle] - self.rest_pos[shin]).normalize_or(Vec3::NEG_Y);
                let q_t = Quat::from_rotation_arc(thigh_rest_dir, (knee - posed_pos[thigh]).normalize_or(thigh_rest_dir));
                posed_rot[thigh] = q_t * self.rest_rot[thigh];
                posed_pos[shin] = knee;
                let shin_after_t = q_t * shin_rest_dir;
                let q_s = Quat::from_rotation_arc(shin_after_t, (foot - knee).normalize_or(shin_after_t)) * q_t;
                posed_rot[shin] = q_s * self.rest_rot[shin];
                posed_pos[ankle] = foot;
                let pedal = if side < 0.0 { brake } else { throttle };
                posed_rot[ankle] =
                    Quat::from_euler(EulerRot::YXZ, -0.03 * side, 0.27 - 0.185 * pedal, 0.0) * self.rest_rot[ankle];
                if let Some(&toe) = self.name_to_joint.get(&format!("{prefix}ToeBase")) {
                    let toe_off = posed_rot[ankle]
                        * (self.rest_rot[ankle].inverse() * (self.rest_pos[toe] - self.rest_pos[ankle]));
                    posed_pos[toe] = foot + toe_off;
                    posed_rot[toe] = posed_rot[ankle] * (self.rest_rot[ankle].inverse() * self.rest_rot[toe]);
                }
            }

            // Parallel-transported 2-bone IK arms (zero twist discontinuity across shoulder/elbow/wrist!)
            if let (Some(&upper), Some(&forearm), Some(&wrist)) = (
                self.name_to_joint.get(&format!("{prefix}Arm")),
                self.name_to_joint.get(&format!("{prefix}ForeArm")),
                self.name_to_joint.get(&format!("{prefix}Hand")),
            ) {
                posed_pos[upper] += Vec3::new(side * 0.016, -0.001, -0.025);
                let delta = hand - posed_pos[upper];
                let l1 = 0.302f32;
                let l2 = 0.277f32;
                let max_reach = (l1 + l2 - 0.008).max(0.1);
                let dist = delta.length().clamp(0.08, max_reach);
                let axis = delta / delta.length().max(1e-5);
                let high = smoothstep(hand.y, 0.91, 1.02);
                let mut pole = Vec3::new(side * (0.44 + 1.05 * high), -1.0, 0.15);
                pole = (pole - axis * pole.dot(axis)).normalize_or(Vec3::NEG_Y);
                let along = (dist * dist + l1 * l1 - l2 * l2) / (2.0 * dist);
                let depth = (l1 * l1 - along * along).max(0.0001).sqrt();
                let elbow = posed_pos[upper] + axis * along + pole * depth;
                elbows[idx] = elbow;

                let upper_rest_dir = (self.rest_pos[forearm] - self.rest_pos[upper]).normalize_or(Vec3::NEG_Y);
                let fore_rest_dir = (self.rest_pos[wrist] - self.rest_pos[forearm]).normalize_or(Vec3::NEG_Y);
                let q_u = Quat::from_rotation_arc(
                    upper_rest_dir,
                    (elbow - posed_pos[upper]).normalize_or(upper_rest_dir),
                );
                if let Some(&sh) = self.name_to_joint.get(&format!("{prefix}Shoulder")) {
                    posed_rot[sh] = Quat::IDENTITY.slerp(q_u, 0.22) * self.rest_rot[sh];
                }
                posed_rot[upper] = q_u * self.rest_rot[upper];
                posed_pos[forearm] = elbow;

                let fore_after_u = q_u * fore_rest_dir;
                let q_f = Quat::from_rotation_arc(
                    fore_after_u,
                    (hand - elbow).normalize_or(fore_after_u),
                ) * q_u;
                posed_rot[forearm] = q_f * self.rest_rot[forearm];
                posed_pos[wrist] = hand;
                // Keep wrist rotation continuous with forearm bone frame so sleeve ends stay full & round!
                posed_rot[wrist] = q_f * self.rest_rot[wrist];
            }
        }

        let mut skin_mats = Vec::with_capacity(self.jc);
        for j in 0..self.jc {
            let posed_local =
                self.suit_inv * Mat4::from_scale_rotation_translation(self.rest_scale[j], posed_rot[j], posed_pos[j]);
            skin_mats.push(posed_local * self.inv_bind[j]);
        }

        let mut new_pos = Vec::with_capacity(self.vcount);
        let mut new_norm = Vec::with_capacity(self.vcount);
        for v in 0..self.vcount {
            let p = Vec3::from_array(self.base_pos[v]);
            let n = Vec3::from_array(self.base_norm[v]);
            let j4 = self.joints[v];
            let w4 = self.weights[v];
            let mut sp = Vec3::ZERO;
            let mut sn = Vec3::ZERO;
            let mut wsum = 0.0f32;
            for c in 0..4 {
                let w = w4[c];
                if w <= 1e-6 {
                    continue;
                }
                let j = j4[c] as usize;
                if j >= self.jc {
                    continue;
                }
                let sm = skin_mats[j];
                sp += sm.transform_point3(p) * w;
                sn += sm.transform_vector3(n) * w;
                wsum += w;
            }
            if wsum > 1e-5 {
                new_pos.push((sp / wsum).to_array());
                new_norm.push(sn.normalize_or(n).to_array());
            } else {
                new_pos.push(p.to_array());
                new_norm.push(n.to_array());
            }
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, new_pos);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, new_norm);
        elbows
    }
}

fn driver_hand_targets(steering: f32, regrip: f32) -> ([Vec3; 2], [Quat; 2]) {
    let rake = Quat::from_rotation_x(WHEEL_TILT);
    let mut hands = [Vec3::ZERO; 2];
    let mut grips = [Quat::IDENTITY; 2];
    for (idx, side) in [-1.0f32, 1.0].into_iter().enumerate() {
        let down = steering * side < 0.0;
        let extent = steering.abs() - if down { 0.614 } else { 1.366 };
        let turns = (extent / 1.655).floor().max(0.0);
        let rem = extent - 1.655 * turns;
        let den = if down { 0.752 } else { 0.86 };
        let st = (rem / den).clamp(0.0, 1.0);
        let shift = st * st * (3.0 - 2.0 * st);
        let slip = regrip * (shift * PI).sin();
        let travel = steering - steering.signum() * 1.655 * (turns + shift);
        let grip = rake * Quat::from_rotation_z(travel);
        let outward = ((slip - 0.04) / 0.96).max(0.0);
        let lift = ((slip - 0.2) / 0.8).max(0.0);
        hands[idx] = grip
            * Vec3::new(
                side * (0.176 + outward * 0.042),
                -0.008 + 0.014 * slip,
                0.099 + 0.086 * lift,
            )
            + HUB_POS;
        grips[idx] = grip;
    }
    (hands, grips)
}

/// driver-gear.ts::attachHelmet — compresses the rear fairing against the padded stop.
fn shape_helmet_mesh(mesh: &mut Mesh) {
    if let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        for p in pos.iter_mut() {
            if p[2] > 0.0 {
                p[2] -= 0.59 * p[2] * p[2];
            }
        }
    }
}

/// driver-gear.ts::tailorSuit — removes old helmet and hands while keeping suit/neck seal.
fn tailor_suit_mesh(mesh: &mut Mesh) {
    let smooth = |x: f32, a: f32, b: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let direction = Vec3::new(0.104, -0.184, 0.125).normalize();
    let mut keep = Vec::<u8>::new();
    let mut colors = Vec::<[f32; 4]>::new();
    if let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        keep.resize(pos.len(), 0);
        colors.resize(pos.len(), [1.0, 1.0, 1.0, 1.0]);
        for (i, p) in pos.iter_mut().enumerate() {
            let x = p[0];
            let y = p[1];
            let s = p[2].abs();
            let wrist = (x - 0.036) * 0.424 + (0.948 - y) * 0.749 + (s - 0.472) * 0.509;
            if y < 1.56 && (s < 0.305 || wrist < -0.031) {
                keep[i] = 1;
            }
            if y > 1.397 {
                let t = smooth(y, 1.397, 1.455);
                let h = y - 1.397;
                let radius = 0.068 + 0.014 * (1.0 - smooth(h, 0.012, 0.087)) + 0.002 * (h * 215.0).sin();
                let r = radius / (x + 0.015).hypot(s).max(0.01);
                p[0] = x + ((x + 0.015) * r - 0.052 - x) * t;
                p[1] = y - 0.24 * h * t;
                p[2] *= 1.0 + (r - 1.0) * t;
                // Dark fabric neck seal tint (driver-gear.ts:57) — hides raw neckline edge inside helmet
                let seal = smooth(y, 1.402, 1.427);
                colors[i] = [
                    1.0 + (0.036 - 1.0) * seal,
                    1.0 + (0.045 - 1.0) * seal,
                    1.0 + (0.054 - 1.0) * seal,
                    1.0,
                ];
            }
            if s > 0.305 && wrist > -0.155 && wrist < 0.0 {
                let centre = Vec3::new(0.036, 0.948, 0.472) + direction * wrist;
                let mut arm = Vec3::new(x, y, s) - centre;
                // Keep sleeve wrist tucked concentrically inside the gauntlet cuff (0.044..0.057m) all the way past z=+0.097
                let limit = 0.017 + 0.019 * smooth(-wrist, 0.032, 0.095);
                let fit = (limit / arm.length().max(1e-6)).min(1.0);
                arm = arm * (1.0 + (fit - 1.0) * smooth(wrist, -0.155, -0.095)) + centre;
                p[0] = arm.x;
                p[1] = arm.y;
                p[2] = p[2].signum() * arm.z;
            }
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    }
    if let Some(idx) = read_indices_u32(mesh) {
        let mut tris = Vec::with_capacity(idx.len());
        for t in idx.chunks_exact(3) {
            if keep[t[0] as usize] + keep[t[1] as usize] + keep[t[2] as usize] > 1 {
                tris.extend_from_slice(t);
            }
        }
        mesh.insert_indices(Indices::U32(tris));
    }
}

/// Cached live cuff orientation state matching `driver-gear.ts`'s `cuff` bone.
struct GloveCuffSkin {
    base_pos: Vec<[f32; 3]>,
    base_norm: Vec<[f32; 3]>,
    cuff_w: Vec<f32>,
    side: f32,
}

impl GloveCuffSkin {
    fn apply_cuff(&self, mesh: &mut Mesh, grip: Quat, hand: Vec3, elbow: Vec3) {
        // Co-axial with driver-gear.ts cuff bone at hand origin (Vec3::ZERO) — zero radial offset/flare
        let _ = self.side;
        let local_elbow = (grip.inverse() * (elbow - hand)).normalize_or(Vec3::Z);
        let rot = Quat::from_rotation_arc(Vec3::Z, local_elbow);
        let mut out_p = Vec::with_capacity(self.base_pos.len());
        let mut out_n = Vec::with_capacity(self.base_norm.len());
        for (i, bp) in self.base_pos.iter().enumerate() {
            let p = Vec3::from_array(*bp);
            let n = Vec3::from_array(self.base_norm[i]);
            let w = self.cuff_w[i];
            if w > 0.001 {
                let bent = rot * p;
                out_p.push(p.lerp(bent, w).to_array());
                out_n.push(n.lerp(rot * n, w).normalize_or(n).to_array());
            } else {
                out_p.push(*bp);
                out_n.push(self.base_norm[i]);
            }
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, out_p);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, out_n);
    }
}

/// driver-gear.ts::attachGlove — reshapes glove mesh around the 34x23mm rim cross-section.
fn shape_glove_mesh(src: &Mesh, side: f32) -> (Mesh, GloveCuffSkin) {
    let smooth = |x: f32, a: f32, b: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let mut g = src.clone();
    let mut cuff_w = Vec::new();
    let mut base_pos = Vec::new();
    if let Some(VertexAttributeValues::Float32x3(pos)) = g.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
        cuff_w.reserve(pos.len());
        base_pos.reserve(pos.len());
        for p in pos.iter_mut() {
            let (gx, gy, gz) = (p[0], p[1], p[2]);
            let cuff = smooth(-gy, 0.038, 0.321);
            cuff_w.push(cuff);
            let x = 0.218 * (gx + 0.113);
            let z = 0.218 * (0.24 - gy);
            let y = 0.207 * (gz + 0.116);
            let radial = x * 0.948 - z * 0.318;
            let depth = x * 0.318 + z * 0.948;
            let arc = 0.171 - (0.171f32 * 0.171 - (0.075f32 * 0.075).min(y * y)).sqrt();
            let curl = smooth(-gx, 0.024, 0.26) * smooth(gy, 0.2, 0.36);
            let size = radial.hypot(depth);
            let angle = depth.atan2(radial) - 1.15 * curl;
            let (dz, dx) = angle.sin_cos();
            let pad = 1.0 / (dx / 0.0171).hypot(dz / 0.0122).max(1e-6);
            let close = size - (0.008 * smooth(y, -0.036, 0.018) + 0.024 * curl) * (1.0 - cuff);
            let dist = pad + 0.0004 + 0.5 * (close - pad + (close - pad).hypot(0.0038));
            let radius = dx * dist - arc * (1.0 - cuff);
            // Metres (scaled for Bevy entity hierarchy; cuff stays unbent in rest so GloveCuffSkin aims it live)
            p[0] = side * ((radius - 0.005) * (1.0 - cuff) + (gx - 0.101) * 0.315 * cuff);
            p[1] = (y + 0.008) * (1.0 - cuff) + (gz + 0.120) * 0.278 * cuff;
            p[2] = dz * dist - 0.099 + 0.023 * cuff;
            base_pos.push(*p);
        }
    }
    if side < 0.0
        && let Some(mut idx) = read_indices_u32(&g)
    {
        for t in idx.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
        g.insert_indices(Indices::U32(idx));
    }
    let mut base_norm = vec![[0.0f32, 1.0, 0.0]; base_pos.len()];
    // Smooth area-weighted vertex normals for clean clay & PBR shading (no flat-facet stippling)
    if let Some(VertexAttributeValues::Float32x3(pos)) = g.attribute(Mesh::ATTRIBUTE_POSITION)
        && let Some(idx) = read_indices_u32(&g)
    {
        let mut accum = vec![Vec3::ZERO; pos.len()];
        for t in idx.chunks_exact(3) {
            let a = Vec3::from_array(pos[t[0] as usize]);
            let b = Vec3::from_array(pos[t[1] as usize]);
            let c = Vec3::from_array(pos[t[2] as usize]);
            let n = (b - a).cross(c - a);
            accum[t[0] as usize] += n;
            accum[t[1] as usize] += n;
            accum[t[2] as usize] += n;
        }
        base_norm = accum
            .into_iter()
            .map(|n| n.normalize_or(Vec3::Y).to_array())
            .collect();
        g.insert_attribute(Mesh::ATTRIBUTE_NORMAL, base_norm.clone());
    }
    (g, GloveCuffSkin { base_pos, base_norm, cuff_w, side })
}

// ---------------------------------------------------------------------------
// Procedural cabin lining, roll cage, handbrake, harness, subframe, struts, load bed
// ---------------------------------------------------------------------------

fn build_cabin_lining() -> Sections {
    let mut g = Sections::default();
    let corners = [
        Vec3::new(-0.745, 0.895, -0.88),
        Vec3::new(0.745, 0.895, -0.88),
        Vec3::new(0.670, 1.44, -0.25),
        Vec3::new(-0.670, 1.44, -0.25),
    ];
    let n_vec = Vec3::new(0.0, -0.63, 0.545).normalize();
    let mut contour = Vec::<(Vec3, Vec3)>::with_capacity(44);
    for i in 0..4 {
        let q = corners[i];
        let prev = corners[(i + 3) % 4];
        let next = corners[(i + 1) % 4];
        let a = q + (prev - q).normalize() * 0.074;
        let b = q + (next - q).normalize() * 0.074;
        for j in 0..=10 {
            let t = j as f32 / 10.0;
            let p = a * ((1.0 - t) * (1.0 - t)) + q * (2.0 * (1.0 - t) * t) + b * (t * t);
            let tang = (q - a) * (2.0 * (1.0 - t)) + (b - q) * (2.0 * t);
            let out = tang.cross(n_vec).normalize_or(Vec3::X);
            contour.push((p, out));
        }
    }
    let mut strip = |fid: FinishId, sec: &[(f32, f32)]| {
        let bkt = g.bucket(fid);
        for i in 0..contour.len() {
            let (pa, oa) = contour[i];
            let (pb, ob) = contour[(i + 1) % contour.len()];
            for j in 1..sec.len() {
                let (e0, d0) = sec[j - 1];
                let (e1, d1) = sec[j];
                let p = pa + oa * e0 + n_vec * d0;
                let q = pb + ob * e0 + n_vec * d0;
                let r = pb + ob * e1 + n_vec * d1;
                let s = pa + oa * e1 + n_vec * d1;
                bkt.push_quad(p, s, r, q);
            }
        }
    };
    strip(FinishId::Rubber, &[(-0.022, 0.0), (-0.022, 0.005), (-0.020, 0.008), (0.024, 0.008), (0.03, 0.006)]);
    strip(FinishId::Trim, &[(-0.020, 0.006), (-0.018, 0.013), (-0.012, 0.018), (-0.004, 0.021), (0.008, 0.022), (0.028, 0.022), (0.036, 0.014)]);
    strip(FinishId::Pad, &[(-0.012, 0.018), (-0.010, 0.022), (-0.006, 0.024), (0.001, 0.024), (0.005, 0.021)]);
    strip(FinishId::Rubber, &[(0.004, 0.021), (0.005, 0.032), (0.013, 0.04), (0.024, 0.04), (0.041, 0.032), (0.05, 0.014)]);

    g.plate(FinishId::Rubber, [0.0, 1.461, 0.606], [1.425, 0.064, 1.78]);
    g.plate(FinishId::Pad, [0.0, 0.846, -0.869], [1.514, 0.07, 0.088]);
    g.plate(FinishId::Socket, [0.0, 0.552, -0.839], [1.535, 0.653, 0.061]);
    for s in [-1.0f32, 1.0] {
        let x = s * 0.757;
        g.path(
            FinishId::Rubber,
            &[[x, 0.791, -0.852], [x, 0.875, -0.852], [s * 0.689, 1.419, -0.233], [s * 0.683, 1.439, -0.16]],
            0.042,
            33,
            10,
        );
        g.plate(FinishId::Rubber, [x, 0.518, 0.0], [0.076, 0.58, 1.772]);
        g.plate(FinishId::Trim, [x, 0.794, 0.016], [0.065, 0.032, 1.724]);
        g.rod(FinishId::Pad, [x, 0.822, -0.83], [x, 0.822, 0.835], 0.011, 10, false);
        g.rod(FinishId::Iron, [x, 0.812, -0.83], [x, 0.812, 0.835], 0.005, 8, false);
        g.rod(FinishId::Trim, [x, 0.802, -0.384], [s * 0.714, 1.317, -0.384], 0.009, 10, false);
    }
    g
}

fn build_safety_cell() -> Sections {
    let mut g = Sections::default();
    g.plate(FinishId::Sill, [0.0, 0.174, 0.002], [1.418, 0.043, 1.672]);
    g.plate(FinishId::Trim, [0.0, 0.257, -0.053], [0.229, 0.159, 1.331]);
    g.plate(FinishId::Iron, [0.013, 0.342, -0.061], [0.104, 0.011, 0.354]);
    for x in [-0.03f32, 0.056] {
        for z in [-0.22f32, -0.061, 0.095] {
            g.rod(FinishId::Steel, [x, 0.345, z], [x, 0.353, z], 0.006, 6, false);
        }
    }
    g.rod(FinishId::Iron, [-0.022, 0.365, -0.15], [0.048, 0.365, -0.15], 0.019, 14, false);
    g.rod(FinishId::Steel, [-0.028, 0.365, -0.15], [0.054, 0.365, -0.15], 0.008, 6, false);
    g.rod(FinishId::Cage, [-0.692, 0.94, 0.64], [0.692, 0.94, 0.64], 0.018, 12, false);
    g.rod(FinishId::Cage, [-0.694, 0.278, 0.635], [0.692, 1.216, 0.648], 0.0165, 12, false);
    g.rod(FinishId::Cage, [-0.535, 1.415, 0.65], [0.53, 1.401, -0.23], 0.015, 12, false);
    g.rod(FinishId::Cage, [-0.64, 1.401, -0.23], [0.64, 1.401, -0.23], 0.0195, 14, false);
    g.rod(FinishId::Rubber, [-0.568, 1.401, -0.23], [0.568, 1.401, -0.23], 0.024, 14, false);
    g.rod(FinishId::Cage, [-0.566, 1.415, 0.65], [0.566, 1.415, 0.65], 0.0225, 14, false);
    for s in [-1.0f32, 1.0] {
        let x = 0.694 * s;
        g.path(
            FinishId::Cage,
            &[
                [x, 0.213, 0.634],
                [s * 0.692, 1.25, 0.648],
                [s * 0.688, 1.312, 0.65],
                [s * 0.67, 1.357, 0.65],
                [s * 0.643, 1.39, 0.65],
                [s * 0.608, 1.409, 0.65],
                [s * 0.566, 1.415, 0.65],
            ],
            0.0225,
            40,
            12,
        );
        g.path(
            FinishId::Cage,
            &[
                [x, 0.213, -0.806],
                [x, 0.775, -0.802],
                [s * 0.692, 0.822, -0.79],
                [s * 0.691, 0.864, -0.765],
                [s * 0.649, 1.361, -0.269],
                [s * 0.641, 1.39, -0.236],
                [s * 0.633, 1.407, -0.197],
                [s * 0.627, 1.416, -0.153],
                [s * 0.627, 1.416, 0.62],
                [s * 0.627, 1.397, 0.65],
            ],
            0.0225,
            64,
            12,
        );
        g.rod(FinishId::Cage, [x, 0.176, 0.86], [x, 0.176, -0.842], 0.027, 14, false);
        g.rod(FinishId::Cage, [x, 0.248, 0.635], [x, 0.755, -0.802], 0.0185, 12, false);
        g.rod(FinishId::Cage, [x, 0.808, 0.639], [x, 0.262, -0.806], 0.0175, 12, false);
        g.rod(FinishId::Cage, [s * 0.653, 1.378, 0.65], [s * 0.46, 0.842, 1.22], 0.019, 12, false);
        g.rod(FinishId::Cage, [x, 0.177, 0.849], [s * 0.46, 0.177, 1.026], 0.0225, 12, false);
        g.rod(FinishId::Cage, [x, 0.83, -0.779], [s * 0.46, 0.842, -1.22], 0.0185, 12, false);
        for z in [0.635f32, -0.806] {
            g.plate(FinishId::Iron, [x, 0.205, z], [0.084, 0.022, 0.098]);
            g.rod(FinishId::Iron, [x, 0.205, z], [x, 0.231, z], 0.031, 14, false);
            for j in [-1.0f32, 1.0] {
                g.rod(FinishId::Steel, [x, 0.214, z + j * 0.036], [x, 0.221, z + j * 0.036], 0.005, 6, false);
            }
        }
        let a_pt = Vec3::new(s * 0.691, 0.864, -0.765);
        let b_pt = Vec3::new(s * 0.649, 1.361, -0.269);
        let lerp_ab = |t: f32| a_pt.lerp(b_pt, t).to_array();
        g.rod(FinishId::Pad, lerp_ab(0.051), lerp_ab(0.926), 0.0285, 16, false);
        for t in [0.06f32, 0.093, 0.371, 0.703, 0.896, 0.918] {
            g.rod(FinishId::Trim, lerp_ab(t), lerp_ab(t + 0.012), 0.0305, 14, true);
        }
        let top = |t: f32| [s * 0.627, 1.416, t];
        g.rod(FinishId::Pad, top(-0.051), top(0.529), 0.031, 14, false);
        for t in [-0.05f32, 0.065, 0.26, 0.404, 0.482, 0.515] {
            g.rod(FinishId::Trim, top(t), top(t + 0.012), 0.033, 14, false);
        }
        for xx in [0.324f32, 0.51, 0.553] {
            g.rod(FinishId::Trim, [s * xx, 1.401, -0.23], [s * (xx + 0.011), 1.401, -0.23], 0.025, 12, true);
        }
        g.plate(FinishId::Iron, [-0.344 + s * 0.178, 0.217, 0.226], [0.046, 0.038, 0.491]);
    }
    // Display cable and grommet
    g.path(
        FinishId::Rubber,
        &[
            [-0.519, 0.868, -0.547],
            [-0.544, 0.868, -0.547],
            [-0.563, 0.869, -0.547],
            [-0.578, 0.864, -0.548],
            [-0.578, 0.827, -0.557],
            [-0.578, 0.795, -0.563],
        ],
        0.006,
        16,
        8,
    );
    g.rod(FinishId::Trim, [-0.55, 0.868, -0.547], [-0.518, 0.868, -0.547], 0.011, 10, false);
    for j in 0..5 {
        let x = -0.535 - j as f32 * 0.004;
        g.rod(FinishId::Pad, [x, 0.868, -0.547], [x - 0.002, 0.868, -0.547], 0.012, 10, false);
    }
    g.rod(FinishId::Trim, [-0.578, 0.842, -0.554], [-0.578, 0.818, -0.558], 0.012, 10, false);
    // Steering column & gaiter along -WHEEL_TILT axis
    let col = |d: f32| [-0.344, 0.842 - 0.23208f32.sin() * d, -0.294 - 0.23208f32.cos() * d];
    g.rod(FinishId::Trim, col(0.079), col(0.327), 0.041, 18, false);
    g.rod(FinishId::Pad, col(0.111), col(0.213), 0.045, 18, false);
    for j in 0..9 {
        let a = 0.111 + j as f32 * 0.0105;
        g.rod(FinishId::Trim, col(a), col(a + 0.005), 0.047, 18, false);
    }
    g
}

fn build_handbrake() -> Sections {
    let mut g = Sections::default();
    let a = |t: f32| [0.019 * t, 0.305 * t, -0.077 * t];
    g.rod(FinishId::Iron, a(0.015), a(0.65), 0.014, 12, false);
    g.rod(FinishId::Steel, a(0.615), a(0.636), 0.0165, 12, false);
    g.rod(FinishId::Pad, a(0.635), a(1.0), 0.019, 14, false);
    for i in 0..8 {
        let t = 0.64 + 0.044 * i as f32;
        g.rod(FinishId::Rubber, a(t), a(t + 0.012), 0.02, 14, false);
    }
    g.rod(FinishId::Steel, a(1.0), a(1.018), 0.017, 12, false);
    g.rod(FinishId::Trim, a(1.017), a(1.021), 0.007, 10, false);
    g
}

fn build_restraints() -> Sections {
    let mut g = Sections::default();
    let webbing = |g: &mut Sections, pts: &[[f32; 3]], width: f32, across: Vec3, cushion: bool| {
        let stations = pts.len() * 3;
        let sampled = sample_catmull_rom(pts, stations);
        let w = width * 0.5;
        let sec: [(f32, f32); 12] = [
            (w, 0.0), (w - 0.0006, 0.0013), (w - 0.002, 0.0016), (0.0, 0.0017),
            (-w + 0.002, 0.0016), (-w + 0.0006, 0.0013), (-w, 0.0), (-w + 0.0006, -0.0013),
            (-w + 0.002, -0.0016), (0.0, -0.0017), (w - 0.002, -0.0016), (w - 0.0006, -0.0013),
        ];
        let mut verts = Vec::<Vec3>::new();
        let mut foam = Vec::<Vec3>::new();
        let mut hem_l = Vec::<[f32; 3]>::new();
        let mut hem_r = Vec::<[f32; 3]>::new();
        let smooth = |j: f32, a: f32, b: f32| {
            let t = ((j - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        for (j, &p) in sampled.iter().enumerate() {
            let tang = if j == 0 {
                (sampled[1] - sampled[0]).normalize_or(Vec3::Y)
            } else if j + 1 == sampled.len() {
                (sampled[j] - sampled[j - 1]).normalize_or(Vec3::Y)
            } else {
                (sampled[j + 1] - sampled[j - 1]).normalize_or(Vec3::Y)
            };
            let normal = tang.cross(across).normalize_or(Vec3::Z);
            let wide = normal.cross(tang).normalize_or(Vec3::X);
            if cushion && (8..=36).contains(&j) {
                let thick = 0.007 + 0.039 * smooth(j as f32, 8.0, 18.0) * (1.0 - smooth(j as f32, 24.0, 36.0));
                for (ox, od) in [
                    (w + 0.01, -0.005), (w + 0.005, -0.0019), (-w - 0.005, -0.0019),
                    (-w - 0.01, -0.005), (-w - 0.01, -thick), (-w - 0.005, -thick - 0.003),
                    (w + 0.005, -thick - 0.003), (w + 0.01, -thick),
                ] {
                    foam.push(p + wide * ox + normal * od);
                }
            }
            for &(a, b) in &sec {
                verts.push(p + wide * a + normal * b);
            }
            hem_l.push((p - wide * (w - 0.0023) + normal * 0.00158).to_array());
            hem_r.push((p + wide * (w - 0.0023) + normal * 0.00158).to_array());
        }
        let bkt = g.bucket(FinishId::HarnessWeb);
        for j in 1..sampled.len() {
            let n = sec.len();
            let s0 = (j - 1) * n;
            let s1 = j * n;
            for k in 0..n {
                let kn = (k + 1) % n;
                bkt.push_quad(verts[s0 + k], verts[s0 + kn], verts[s1 + kn], verts[s1 + k]);
            }
        }
        if foam.len() >= 16 {
            let fb = g.bucket(FinishId::HarnessFoam);
            for i in (8..foam.len()).step_by(8) {
                for k in 0..8 {
                    let kn = (k + 1) % 8;
                    fb.push_quad(foam[i - 8 + k], foam[i - 8 + kn], foam[i + kn], foam[i + k]);
                }
            }
        }
        g.path(FinishId::HarnessHem, &hem_l, 0.00056, stations, 5);
        g.path(FinishId::HarnessHem, &hem_r, 0.00056, stations, 5);
    };

    for side in [-1.0f32, 1.0] {
        let x = |w: f32| DRIVER_AXIS_X + side * w;
        webbing(
            &mut g,
            &[
                [x(0.019), 0.638, 0.047], [x(0.041), 0.679, 0.061], [x(0.067), 0.751, 0.082],
                [x(0.088), 0.82, 0.099], [x(0.106), 0.911, 0.117], [x(0.109), 0.957, 0.137],
                [x(0.114), 0.989, 0.155], [x(0.12), 1.016, 0.184], [x(0.12), 1.032, 0.22],
                [x(0.117), 1.039, 0.263], [x(0.11), 1.036, 0.309], [x(0.093), 1.025, 0.432],
                [x(0.083), 1.016, 0.493], [x(0.083), 1.013, 0.523], [x(0.097), 0.964, 0.628],
                [x(0.097), 0.958, 0.65], [x(0.097), 0.94, 0.661], [x(0.097), 0.924, 0.653],
                [x(0.097), 0.919, 0.637], [x(0.097), 0.928, 0.621], [x(0.097), 0.947, 0.598],
                [x(0.097), 0.956, 0.58],
            ],
            0.048,
            Vec3::X,
            true,
        );
        webbing(
            &mut g,
            &[
                [x(0.018), 0.641, 0.043], [x(0.067), 0.626, 0.056], [x(0.137), 0.599, 0.087],
                [x(0.177), 0.557, 0.142], [x(0.197), 0.512, 0.198], [x(0.204), 0.425, 0.231],
                [x(0.192), 0.325, 0.253], [x(0.178), 0.224, 0.268],
            ],
            0.049,
            Vec3::Y,
            false,
        );
        webbing(
            &mut g,
            &[
                [x(0.015), 0.632, 0.043], [x(0.024), 0.588, 0.029], [x(0.022), 0.55, 0.02],
                [x(0.021), 0.502, 0.033], [x(0.018), 0.437, 0.065], [x(0.018), 0.37, 0.072],
            ],
            0.033,
            Vec3::X,
            false,
        );
        let p = x(0.083);
        for edge in [-1.0f32, 1.0] {
            g.plate(FinishId::HarnessPlate, [p + edge * 0.028, 0.803, 0.087], [0.005, 0.055, 0.013]);
        }
        for rise in [-0.022f32, 0.0, 0.022] {
            let f = if rise != 0.0 { FinishId::HarnessPlate } else { FinishId::HarnessIron };
            g.rod(f, [p - 0.029, 0.803 + rise, 0.087 + rise * 0.29], [p + 0.029, 0.803 + rise, 0.087 + rise * 0.29], 0.004, 10, false);
        }
        g.plate(FinishId::HarnessIron, [x(0.097), 0.954, 0.596], [0.055, 0.012, 0.018]);
        g.plate(FinishId::HarnessIron, [x(0.178), 0.23, 0.268], [0.054, 0.024, 0.051]);
    }
    // Buckle
    let piece = |g: &mut Sections, fid: FinishId, a: f32, b: f32, r: f32| {
        g.rod(fid, [DRIVER_AXIS_X, 0.641, 0.042 - a], [DRIVER_AXIS_X, 0.641, 0.042 - b], r, 24, false);
    };
    piece(&mut g, FinishId::HarnessPlate, -0.012, 0.003, 0.038);
    piece(&mut g, FinishId::HarnessIron, 0.002, 0.009, 0.036);
    piece(&mut g, FinishId::Jack, 0.009, 0.012, 0.032);
    piece(&mut g, FinishId::BuckleRed, 0.012, 0.019, 0.027);
    g.plate(FinishId::BuckleLever, [DRIVER_AXIS_X, 0.641, 0.019], [0.062, 0.012, 0.009]);
    piece(&mut g, FinishId::HarnessPlate, 0.022, 0.026, 0.006);
    piece(&mut g, FinishId::HarnessIron, 0.026, 0.027, 0.0037);

    // Intercom disconnect + coiled cord
    g.plate(FinishId::HarnessPlate, [-0.45, 0.907, 0.108], [0.039, 0.021, 0.022]);
    g.rod(FinishId::HarnessIron, [-0.45, 0.889, 0.094], [-0.45, 0.929, 0.094], 0.012, 12, false);
    g.rod(FinishId::HarnessPlate, [-0.45, 0.916, 0.094], [-0.45, 0.922, 0.094], 0.014, 12, false);
    g.rod(FinishId::Jack, [-0.45, 0.924, 0.094], [-0.45, 0.940, 0.094], 0.0125, 12, false);
    g.rod(FinishId::Lead, [-0.45, 0.940, 0.094], [-0.45, 0.951, 0.094], 0.008, 12, false);
    g.path(
        FinishId::Jack,
        &[
            [-0.45, 0.895, 0.094], [-0.484, 0.902, 0.093], [-0.49, 0.968, 0.102],
            [-0.54, 1.029, 0.162], [-0.595, 1.027, 0.269], [-0.63, 0.939, 0.41],
            [-0.654, 0.847, 0.549], [-0.659, 0.868, 0.611], [-0.661, 0.931, 0.643],
        ],
        0.0043,
        32,
        7,
    );
    g.rod(FinishId::HarnessIron, [-0.67, 0.923, 0.637], [-0.648, 0.923, 0.637], 0.0075, 10, false);
    let mut cord_pts = Vec::with_capacity(81);
    let p0 = Vec3::new(-0.477, 1.136, 0.244);
    let p1 = Vec3::new(-0.498, 1.107, 0.127);
    let p2 = Vec3::new(-0.45, 1.063, 0.094);
    let p3 = Vec3::new(-0.45, 0.948, 0.094);
    for j in 0..=80 {
        let t = j as f32 / 80.0;
        let it = 1.0 - t;
        let c = p0 * it.powi(3) + p1 * (3.0 * it * it * t) + p2 * (3.0 * it * t * t) + p3 * t.powi(3);
        let d = ((p1 - p0) * (3.0 * it * it) + (p2 - p1) * (6.0 * it * t) + (p3 - p2) * (3.0 * t * t))
            .normalize_or(Vec3::Y);
        let up = Vec3::X.cross(d).normalize_or(Vec3::Z);
        let phase = t * PI * 22.0;
        let r = 0.008 * (1.0f32).min(t * 10.0).min((1.0 - t) * 10.0);
        cord_pts.push((c + Vec3::X * (r * phase.cos()) + up * (r * phase.sin())).to_array());
    }
    g.path(FinishId::Lead, &cord_pts, 0.0028, 80, 6);
    g
}

fn tower_pos(s: f32, front: bool) -> [f32; 3] {
    [s * 0.406, if front { 0.873 } else { 0.812 }, if front { -1.161 } else { 1.165 }]
}

fn line_port_pos(s: f32, front: bool) -> [f32; 3] {
    [s * 0.3175, 0.391, if front { -1.01 } else { 1.037 }]
}

fn add_nut(g: &mut Sections, x: f32, y: f32, z: f32, r: f32) {
    g.rod(FinishId::SubSteel, [x, y, z], [x, y + 0.003, z], r * 1.34, 10, false);
    g.rod(FinishId::Nickel, [x, y + 0.003, z], [x, y + r, z], r, 6, false);
}

fn build_subframe() -> Sections {
    let mut g = Sections::default();
    for front in [true, false] {
        let z = if front { -1.22 } else { 1.22 };
        g.rod(FinishId::SubCage, tower_pos(-1.0, front), tower_pos(1.0, front), 0.021, 14, false);
        for sign in [-1.0f32, 1.0] {
            let u = z + sign * 0.204;
            g.rod(FinishId::SubCage, [-0.52, 0.177, u], [0.52, 0.177, u], 0.026, 14, false);
        }
        for s in [-1.0f32, 1.0] {
            let p = tower_pos(s, front);
            let [x, y, a] = p;
            g.rod(FinishId::SubSteel, [x, y - 0.021, a], [x, y + 0.019, a], 0.092, 24, false);
            g.rod(FinishId::SubIron, [x, y + 0.011, a], [x, y + 0.017, a], 0.095, 24, false);
            g.rod(FinishId::SubRubber, [x, y + 0.018, a], [x, y + 0.027, a], 0.049, 16, false);
            g.rod(FinishId::Nickel, [x, y + 0.026, a], [x, y + 0.033, a], 0.034, 16, false);
            add_nut(&mut g, x, y + 0.033, a, 0.015);
            for j in 0..3 {
                let ang = TAU * (j as f32 + 0.25) / 3.0;
                add_nut(&mut g, x + 0.068 * ang.cos(), y + 0.019, a + 0.068 * ang.sin(), 0.009);
            }
            g.plate(FinishId::SubIron, [x - 0.081 * s, y, a], [0.097, 0.037, 0.159]);
            g.rod(FinishId::SubCage, p, [0.46 * s, 0.842, z], 0.022, 12, false);
            for sign in [-1.0f32, 1.0] {
                let u = z + sign * 0.204;
                let foot = [0.322 * s, 0.177, u];
                let crown = [0.307 * s, y, a + sign * 0.051];
                g.rod(FinishId::SubCage, foot, crown, 0.0175, 12, false);
                g.rod(
                    FinishId::SubIron,
                    crown,
                    Vec3::from_array(crown).lerp(Vec3::from_array(foot), 0.044).to_array(),
                    0.020,
                    12,
                    false,
                );
                g.plate(FinishId::SubCage, [0.52 * s, 0.1585, u], [0.062, 0.098, 0.079]);
                g.plate(FinishId::SubSteel, [0.552 * s, 0.1585, u], [0.006, 0.078, 0.054]);
                for k in [-1.0f32, 1.0] {
                    let h = 0.1585 + 0.022 * k;
                    g.rod(FinishId::Nickel, [0.552 * s, h, u], [0.563 * s, h, u], 0.009, 6, false);
                    let f = u + k * 0.039;
                    g.plate(FinishId::SubIron, [s * 0.392, 0.207, f], [0.053, 0.084, 0.012]);
                    g.rod(FinishId::Nickel, [s * 0.392, 0.228, f], [s * 0.392, 0.228, f + k * 0.013], 0.011, 6, false);
                }
                g.rod(FinishId::SubSteel, [s * 0.392, 0.228, u - 0.029], [s * 0.392, 0.228, u + 0.029], 0.024, 12, false);
                g.rod(FinishId::SubRubber, [s * 0.392, 0.228, u - 0.034], [s * 0.392, 0.228, u + 0.034], 0.017, 12, false);
            }
            g.rod(FinishId::SubCage, [s * 0.52, 0.159, z - 0.204], [s * 0.52, 0.159, z + 0.204], 0.022, 12, false);
            let sgn = if front { -1.0f32 } else { 1.0 };
            g.rod(FinishId::SubCage, [s * 0.694, 0.176, sgn * 0.817], [s * 0.52, 0.159, sgn * 1.016], 0.024, 12, false);
            g.rod(FinishId::SubCage, [s * 0.302, 0.156, sgn * 0.74], [s * 0.336, 0.177, sgn * 1.016], 0.024, 12, false);
            let port = line_port_pos(s, front);
            g.rod(FinishId::SubIron, port, [s * 0.317, 0.391, sgn * 1.07], 0.009, 10, false);
            g.rod(FinishId::SubSteel, [port[0] - 0.018, 0.391, port[2]], [port[0] + 0.022, 0.391, port[2]], 0.012, 10, false);
            g.rod(FinishId::Bronze, port, [port[0] + s * 0.027, 0.391, port[2]], 0.01, 6, false);
            if front {
                g.path(
                    FinishId::Nickel,
                    &[[-0.362, 0.37, -0.824], [-0.362, 0.37, -0.862], [s * 0.267, 0.37, -0.882], [s * 0.272, 0.391, -0.983], port],
                    0.0036,
                    14,
                    6,
                );
            } else {
                g.path(
                    FinishId::Nickel,
                    &[[0.13, 0.238, 0.724], [s * 0.28, 0.23, 0.807], [s * 0.278, 0.391, 1.01], port],
                    0.0036,
                    12,
                    6,
                );
            }
        }
    }
    // Engine block, head, valve cover, headers, intake, radiator, rear diff, propshaft, exhaust
    g.plate(FinishId::SubIron, [0.0, 0.42, -1.24], [0.514, 0.41, 0.327]);
    g.plate(FinishId::SubSteel, [0.0, 0.588, -1.24], [0.533, 0.149, 0.348]);
    g.plate(FinishId::Enamel, [0.0, 0.69, -1.24], [0.533, 0.079, 0.224]);
    for s in [-1.0f32, 1.0] {
        g.plate(FinishId::SubIron, [0.0, 0.719, -1.239 + s * 0.057], [0.49, 0.045, 0.089]);
        for i in -3..=3 {
            add_nut(&mut g, i as f32 * 0.074, 0.741, -1.239 + s * 0.05, 0.005);
        }
        for i in 0..6 {
            g.plate(FinishId::SubSteel, [s * 0.256, 0.39 + i as f32 * 0.037, -1.24], [0.016, 0.011, 0.294]);
        }
    }
    for i in 0..4 {
        let x = (i as f32 - 1.5) * 0.115;
        g.rod(FinishId::SubRubber, [x, 0.701, -1.24], [x, 0.754, -1.24], 0.019, 10, false);
        g.path(
            FinishId::Bore,
            &[[x, 0.751, -1.24], [x, 0.771, -1.18], [0.27, 0.745, -1.124 - 0.033 * i as f32], [0.304, 0.638, -1.094 - 0.033 * i as f32]],
            0.006,
            12,
            6,
        );
        g.path(
            FinishId::Nickel,
            &[[x, 0.548, -1.37], [x, 0.505, -1.468], [x, 0.352, -1.45], [x * 0.62, 0.246, -1.368], [0.084, 0.096, -1.089]],
            0.025,
            16,
            10,
        );
        g.path(
            FinishId::SubSteel,
            &[[x, 0.619, -1.13], [x, 0.63, -1.027], [x, 0.547, -0.973]],
            0.04,
            10,
            8,
        );
    }
    g.plate(FinishId::SubIron, [0.0, 0.523, -0.966], [0.489, 0.117, 0.108]);
    g.plate(FinishId::SubSteel, [0.0, 0.47, -1.561], [0.776, 0.418, 0.055]);
    g.plate(FinishId::Enamel, [0.0, 0.47, -1.59], [0.754, 0.389, 0.005]);
    for i in (-24..=24).step_by(2) {
        g.plate(FinishId::SubIron, [i as f32 * 0.0148, 0.47, -1.596], [0.006, 0.378, 0.008]);
    }
    for y in [0.264f32, 0.675] {
        g.plate(FinishId::SubIron, [0.0, y, -1.587], [0.769, 0.016, 0.02]);
    }
    for s in [-1.0f32, 1.0] {
        g.rod(FinishId::SubCage, [s * 0.33, 0.61, -1.565], [s * 0.455, 0.177, -1.424], 0.015, 10, false);
        g.path(
            FinishId::SubRubber,
            &[[s * 0.29, 0.646, -1.56], [s * 0.317, 0.721, -1.43], [s * 0.291, 0.635, -1.31], [s * 0.219, 0.572, -1.29]],
            0.02,
            14,
            8,
        );
        g.rod(FinishId::Nickel, [s * 0.29, 0.662, -1.56], [s * 0.29, 0.67, -1.56], 0.023, 12, false);
    }
    g.plate(FinishId::SubIron, [0.0, 0.37, 1.177], [0.521, 0.258, 0.427]);
    g.plate(FinishId::SubSteel, [0.0, 0.498, 1.177], [0.49, 0.016, 0.392]);
    for s in [-1.0f32, 1.0] {
        g.plate(FinishId::SubSteel, [s * 0.18, 0.37, 1.178], [0.052, 0.273, 0.441]);
        g.rod(FinishId::SubSteel, [s * 0.242, 0.302, 1.22], [s * 0.267, 0.302, 1.22], 0.063, 18, false);
        for sgn in [-1.0f32, 1.0] {
            add_nut(&mut g, s * 0.18, 0.506, 1.178 + 0.172 * sgn, 0.009);
        }
    }
    g.rod(FinishId::SubIron, [0.0, 0.246, 1.03], [0.0, 0.246, -1.099], 0.031, 14, false);
    for z in [-1.07f32, 0.968] {
        g.rod(FinishId::SubSteel, [0.0, 0.246, z - 0.032], [0.0, 0.246, z + 0.032], 0.043, 14, false);
    }
    g.rod(FinishId::Nickel, [0.084, 0.092, 1.82], [0.084, 0.092, -1.121], 0.028, 14, false);
    g.rod(FinishId::SubIron, [0.084, 0.092, 1.82], [0.084, 0.092, 1.493], 0.049, 16, false);
    for z in [1.79f32, 1.526] {
        g.rod(FinishId::Nickel, [0.084, 0.092, z], [0.084, 0.092, z + 0.007], 0.051, 16, false);
    }
    g.rod(FinishId::SubSteel, [0.084, 0.092, 1.82], [0.084, 0.092, 1.931], 0.031, 16, false);
    g.rod(FinishId::Bore, [0.084, 0.092, 1.93], [0.084, 0.092, 1.932], 0.027, 16, false);
    g.rod(FinishId::Nickel, [0.084, 0.092, 1.926], [0.084, 0.092, 1.93], 0.033, 16, false);

    // Steering rack, intermediate shaft, universal joints, pedal box & sills
    let start = [-0.344, 0.771, -0.598];
    let bend = [-0.312, 0.602, -0.767];
    let pinion = [-0.232, 0.266, -0.961];
    g.rod(FinishId::SubSteel, [-0.289, 0.266, -0.961], [0.289, 0.266, -0.961], 0.022, 12, false);
    for s in [-1.0f32, 1.0] {
        let x = s * 0.176;
        g.rod(FinishId::SubIron, [x - 0.01, 0.266, -0.961], [x + 0.01, 0.266, -0.961], 0.027, 12, false);
        g.rod(FinishId::SubIron, [x, 0.266, -0.961], [x, 0.177, -1.016], 0.014, 10, false);
    }
    for [x, y, z] in [start, bend, pinion] {
        g.rod(FinishId::SubIron, [x - 0.018, y, z], [x + 0.018, y, z], 0.02, 12, false);
        g.rod(FinishId::Nickel, [x - 0.024, y, z], [x + 0.024, y, z], 0.009, 6, false);
    }
    g.rod(FinishId::Nickel, start, bend, 0.013, 10, false);
    g.rod(FinishId::Nickel, bend, pinion, 0.013, 10, false);

    g.plate(FinishId::Enamel, [-0.362, 0.1955, -0.513], [0.469, 0.0008, 0.423]);
    for i in -8..=8 {
        let x = -0.362 + i as f32 * 0.026;
        if (i as i32).abs().abs_diff(5) > 1 {
            g.rod(FinishId::SubRubber, [x, 0.196, -0.334], [x, 0.196, -0.608], 0.002, 6, false);
        }
    }
    for x in [-0.492f32, -0.232] {
        g.plate(FinishId::SubIron, [x, 0.1956, -0.437], [0.102, 0.0012, 0.183]);
    }
    g.plate(FinishId::SubSteel, [-0.362, 0.383, -0.82], [0.435, 0.359, 0.008]);
    g.plate(FinishId::SubIron, [-0.362, 0.201, -0.784], [0.434, 0.009, 0.076]);
    g.plate(FinishId::SubIron, [-0.362, 0.575, -0.788], [0.435, 0.025, 0.08]);
    g.rod(FinishId::Nickel, [-0.571, 0.418, -0.708], [-0.153, 0.418, -0.708], 0.01, 10, false);
    for s in [-1.0f32, 1.0] {
        let x = -0.362 + s * 0.199;
        g.rod(FinishId::SubIron, [x, 0.533, -0.818], [x, 0.418, -0.708], 0.014, 10, false);
        g.rod(FinishId::SubIron, [x, 0.312, -0.818], [x, 0.418, -0.708], 0.011, 10, false);
        g.rod(FinishId::SubSteel, [x - 0.012, 0.418, -0.708], [x + 0.012, 0.418, -0.708], 0.022, 12, false);
        add_nut(&mut g, x, 0.206, -0.764, 0.009);
    }
    for i in 0..3 {
        let x = -0.492 + i as f32 * 0.13;
        g.rod(FinishId::SubIron, [x, 0.37, -0.733], [x, 0.37, -0.829], if i == 2 { 0.009 } else { 0.018 }, 10, false);
        g.rod(FinishId::Bronze, [x, 0.37, -0.804], [x, 0.37, -0.818], if i == 2 { 0.013 } else { 0.021 }, 6, false);
        g.rod(FinishId::Nickel, [x, 0.37, -0.69], [x, 0.37, -0.756], 0.006, 8, false);
    }
    for s in [-1.0f32, 1.0] {
        g.plate(FinishId::SubCage, [s * 0.648, 0.219, -0.04], [0.067, 0.052, 1.313]);
        g.plate(FinishId::SubIron, [s * 0.648, 0.247, -0.04], [0.07, 0.006, 1.322]);
        for j in -2..=2 {
            add_nut(&mut g, s * 0.648, 0.25, -0.04 + j as f32 * 0.29, 0.006);
        }
        g.rod(FinishId::SubCage, [s * 0.332, 0.141, -0.825], [s * 0.332, 0.141, 0.817], 0.022, 12, false);
    }
    g
}

fn build_pedal(i: usize) -> Sections {
    let mut g = Sections::default();
    let throttle = i == 2;
    g.rod(FinishId::SubSteel, [-0.026, 0.0, 0.0], [0.026, 0.0, 0.0], 0.018, 12, false);
    for s in [-1.0f32, 1.0] {
        g.rod(FinishId::Bronze, [s * 0.026, 0.0, 0.0], [s * 0.032, 0.0, 0.0], 0.017, 10, false);
    }
    g.path(
        FinishId::SubIron,
        &[[0.0, 0.0, 0.0], [0.0, -0.048, 0.008], [0.0, -0.091, 0.038], [0.0, -0.136, 0.065]],
        0.011,
        10,
        8,
    );
    let rot = Quat::from_rotation_x(-0.38);
    let tread = |p: Vec3| rot * p + Vec3::new(0.0, -0.136, 0.088);
    let width = if throttle { 0.061 } else { 0.072 };
    let height = if throttle { 0.129 } else { 0.086 };
    g.plate_rot(FinishId::Nickel, tread(Vec3::new(0.0, 0.0, -0.01)), [width, height, 0.016], rot);
    for j in -3..=3 {
        let y = j as f32 * if throttle { 0.017 } else { 0.011 };
        g.rod(
            FinishId::SubRubber,
            tread(Vec3::new(-width * 0.4, y, -0.002)).to_array(),
            tread(Vec3::new(width * 0.4, y, -0.002)).to_array(),
            0.0028,
            6,
            false,
        );
    }
    g
}

fn build_damper_foot() -> Sections {
    let mut g = Sections::default();
    g.rod(FinishId::SubSteel, [0.0, -0.012, 0.0], [0.0, 0.232, 0.0], 0.028, 18, false);
    g.rod(FinishId::SubIron, [0.0, -0.008, 0.0], [0.0, 0.045, 0.0], 0.0325, 16, false);
    g.rod(FinishId::Nickel, [0.0, 0.041, 0.0], [0.0, 0.045, 0.0], 0.034, 16, false);
    g.rod(FinishId::Nickel, [0.0, -0.02, 0.0], [0.0, -0.009, 0.0], 0.012, 6, false);
    for i in 0..9 {
        let y = LOWER_SEAT - 0.026 - i as f32 * 0.0055;
        g.rod(FinishId::SubIron, [0.0, y - 0.0013, 0.0], [0.0, y + 0.0013, 0.0], 0.0296, 14, true);
    }
    g.rod(FinishId::SubIron, [0.0, LOWER_SEAT - 0.027, 0.0], [0.0, LOWER_SEAT, 0.0], 0.045, 18, false);
    g.rod(FinishId::Nickel, [0.0, LOWER_SEAT - 0.02, 0.0], [0.0, LOWER_SEAT - 0.015, 0.0], 0.047, 18, false);
    g.rod(FinishId::SubIron, [0.0, LOWER_SEAT - 0.008, 0.0], [0.0, LOWER_SEAT + 0.008, 0.0], 0.078, 22, false);
    g.rod(FinishId::SubRubber, [0.0, LOWER_SEAT - 0.004, 0.0], [0.0, LOWER_SEAT + 0.004, 0.0], 0.082, 22, true);
    g.rod_taper(FinishId::SubIron, [0.0, 0.228, 0.0], [0.0, 0.24, 0.0], 0.03, 0.021, 16, false);
    g
}

fn build_damper_head() -> Sections {
    let mut g = Sections::default();
    g.rod(FinishId::SubIron, [0.0, -0.008, 0.0], [0.0, 0.008, 0.0], 0.078, 22, false);
    g.rod(FinishId::SubRubber, [0.0, -0.004, 0.0], [0.0, 0.004, 0.0], 0.082, 22, true);
    g.sphere(FinishId::SubSteel, Vec3::new(0.0, 0.041, 0.0), Vec3::new(0.047, 0.04, 0.047), 14, 8);
    g.rod(FinishId::SubRubber, [0.0, -0.054, 0.0], [0.0, 0.0, 0.0], 0.023, 12, false);
    for y in [-0.018f32, -0.039] {
        g.rod(FinishId::Bore, [0.0, y - 0.004, 0.0], [0.0, y + 0.004, 0.0], 0.027, 14, false);
    }
    g
}

fn build_coil_mesh() -> (Mesh, Vec<[f32; 3]>, Vec<[f32; 2]>) {
    let n = 128usize;
    let around = 8usize;
    let mut pos = Vec::with_capacity((n + 1) * around);
    let mut norm = Vec::with_capacity((n + 1) * around);
    let mut rise = Vec::with_capacity((n + 1) * around);
    let mut idx = Vec::with_capacity(n * around * 6);
    for i in 0..=n {
        let u = i as f32 / n as f32;
        let angle = 6.25 * TAU * u;
        let (sa, ca) = angle.sin_cos();
        let slope = (0.24 - 0.1008 * (TAU * u).cos()) / (6.25 * TAU * 0.062);
        let inv_n = 1.0 / (1.0f32).hypot(slope);
        let r_coeff = [u, -(TAU * u).sin() / TAU];
        for j in 0..around {
            let a = TAU * j as f32 / around as f32;
            let (s, c) = a.sin_cos();
            let nx = ca * c + sa * inv_n * slope * s;
            let ny = inv_n * s;
            let nz = sa * c - ca * inv_n * slope * s;
            // Base vertical position has y_center = 0.0; `deform_coil_mesh` offsets y by h*u + taper*r_coeff[1]
            // keeping the circular 0.00935m wire diameter constant at all travel heights (strut.ts:79-113).
            pos.push([0.062 * ca + COIL_WIRE * nx, COIL_WIRE * ny, 0.062 * sa + COIL_WIRE * nz]);
            norm.push([nx, ny, nz]);
            rise.push(r_coeff);
            if i < n {
                let a0 = (i * around + j) as u32;
                let b0 = (i * around + (j + 1) % around) as u32;
                idx.extend_from_slice(&[a0, b0, a0 + around as u32, b0, b0 + around as u32, a0 + around as u32]);
            }
        }
    }
    let mut init_pos = pos.clone();
    let init_h = 0.24f32;
    let init_taper = (init_h * 0.42).min((init_h - COIL_WIRE * 2.0 * 6.25).max(0.0));
    for (p, r) in init_pos.iter_mut().zip(rise.iter()) {
        p[1] += init_h * r[0] + init_taper * r[1];
    }
    let uvs = vec![[0.0f32, 0.0]; pos.len()];
    let mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, init_pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, norm)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(idx));
    (mesh, pos, rise)
}

fn deform_coil_mesh(mesh: &mut Mesh, base_pos: &[[f32; 3]], rise: &[[f32; 2]], h: f32) {
    let taper = (h * 0.42).min((h - COIL_WIRE * 2.0 * 6.25).max(0.0));
    let mut out = Vec::with_capacity(base_pos.len());
    for (bp, r) in base_pos.iter().zip(rise.iter()) {
        out.push([bp[0], bp[1] + h * r[0] + taper * r[1], bp[2]]);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, out);
}

/// 7-ridge cosine platen bump profile for Beat 5 (`car_chassis.inc:1730-1873`).
fn platen_bump_height(z: f32, travel: f32) -> f32 {
    let u = z - travel;
    let mut h = 0.0f32;
    for k in 0..7 {
        let ctr = -1.6 + k as f32 * 0.62;
        let d = (u - ctr).abs();
        if d < 0.22 {
            let amp = if k % 2 == 0 { 0.022 } else { 0.016 };
            h = h.max(amp * 0.5 * (1.0 + (PI * d / 0.22).cos()));
        }
    }
    h
}

fn build_upright() -> Sections {
    let mut g = Sections::default();
    g.rod(FinishId::SubIron, [-0.142, 0.0, 0.0], [-0.047, 0.0, 0.0], 0.054, 18, false);
    g.rod(FinishId::SubSteel, [-0.054, 0.0, 0.0], [-0.029, 0.0, 0.0], 0.042, 18, false);
    g.rod(FinishId::Nickel, [-0.052, 0.0, 0.0], [-0.048, 0.0, 0.0], 0.055, 18, false);
    g.plate(FinishId::SubIron, [-0.119, 0.02, 0.0], [0.044, 0.202, 0.057]);
    for s in [-1.0f32, 1.0] {
        g.plate(FinishId::SubIron, [-0.141, 0.097, s * 0.025], [0.088, 0.079, 0.012]);
        for y in [0.078f32, 0.115] {
            g.rod(FinishId::Nickel, [-0.119, y, 0.0], [-0.119, y, s * 0.036], 0.0092, 8, false);
            g.rod(FinishId::Nickel, [-0.119, y, s * 0.031], [-0.119, y, s * 0.04], 0.012, 6, false);
        }
    }
    g.sphere(FinishId::SubIron, Vec3::new(-0.119, -0.096, 0.0), Vec3::new(0.029, 0.022, 0.029), 12, 6);
    g.rod(FinishId::SubRubber, [-0.119, -0.096, 0.0], [-0.119, -0.072, 0.0], 0.024, 12, false);
    g.rod(FinishId::Nickel, [-0.119, -0.122, 0.0], [-0.119, -0.11, 0.0], 0.011, 6, false);
    g.rod(FinishId::SubIron, [-0.119, -0.029, 0.0], [-0.157, -0.036, 0.101], 0.017, 10, false);
    g.rod(FinishId::SubRubber, [-0.157, -0.053, 0.101], [-0.157, -0.019, 0.101], 0.02, 12, false);
    g.rod(FinishId::Nickel, [-0.157, -0.06, 0.101], [-0.157, -0.05, 0.101], 0.013, 6, false);
    g.plate(FinishId::SubSteel, [-0.021, 0.006, 0.153], [0.103, 0.138, 0.052]);
    for s in [-1.0f32, 1.0] {
        g.rod(FinishId::SubIron, [-0.109, 0.013 * s, 0.022], [-0.061, 0.049 * s, 0.142], 0.014, 10, false);
        g.rod(FinishId::SubIron, [-0.083, 0.034 * s, 0.144], [0.034, 0.034 * s, 0.144], 0.029, 12, false);
        g.rod(FinishId::Nickel, [0.032, 0.034 * s, 0.144], [0.039, 0.034 * s, 0.144], 0.008, 6, false);
    }
    g.rod(FinishId::Bronze, [-0.099, 0.034, 0.148], [-0.078, 0.034, 0.148], 0.009, 6, false);
    g.rod(FinishId::Nickel, [-0.131, 0.034, 0.148], [-0.097, 0.034, 0.148], 0.006, 10, false);
    g
}

fn build_rotor() -> Sections {
    let mut g = Sections::default();
    g.rod(FinishId::SubSteel, [-0.049, 0.0, 0.0], [-0.014, 0.0, 0.0], 0.155, 28, false);
    for q in [-0.044f32, -0.019] {
        g.rod(FinishId::SubIron, [q - 0.005, 0.0, 0.0], [q + 0.005, 0.0, 0.0], 0.159, 28, false);
    }
    g.rod(FinishId::SubSteel, [-0.015, 0.0, 0.0], [0.043, 0.0, 0.0], 0.091, 20, false);
    g.rod(FinishId::Enamel, [0.04, 0.0, 0.0], [0.05, 0.0, 0.0], 0.063, 18, false);
    for j in 0..24 {
        let ang = j as f32 * TAU / 24.0;
        let (s, c) = ang.sin_cos();
        g.rod(FinishId::Bore, [-0.015, 0.132 * s, 0.132 * c], [-0.013, 0.132 * s, 0.132 * c], 0.004, 6, false);
    }
    g
}

fn build_half_shaft() -> Sections {
    let mut g = Sections::default();
    g.rod(FinishId::Nickel, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0165, 12, false);
    for sign in [-1.0f32, 1.0] {
        let a = |t: f32| if sign > 0.0 { t } else { 1.0 - t };
        g.rod(FinishId::SubIron, [0.0, a(-0.018), 0.0], [0.0, a(0.074), 0.0], 0.044, 14, false);
        g.rod(FinishId::Nickel, [0.0, a(0.065), 0.0], [0.0, a(0.083), 0.0], 0.045, 14, false);
        for i in 0..10 {
            let rad = |j: usize| 0.04 - 0.00186 * j as f32 + if j % 2 == 1 { -0.005 } else { 0.004 };
            let y0 = a(0.076 + 0.023 * i as f32);
            let y1 = a(0.076 + 0.023 * (i + 1) as f32);
            g.rod_taper(FinishId::SubRubber, [0.0, y0, 0.0], [0.0, y1, 0.0], rad(i), rad(i + 1), 12, true);
        }
        g.rod(FinishId::Nickel, [0.0, a(0.302), 0.0], [0.0, a(0.318), 0.0], 0.024, 12, false);
    }
    g
}

fn build_link(track: bool) -> Sections {
    let mut g = Sections::default();
    let r = if track { 0.009 } else { 0.0145 };
    let fid = if track { FinishId::Nickel } else { FinishId::SubIron };
    g.rod(fid, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], r, 10, false);
    for y in [0.071f32, 0.923] {
        g.rod(FinishId::Nickel, [0.0, y, 0.0], [0.0, y + 0.016, 0.0], r + 0.002, 10, false);
    }
    if track {
        g.rod(FinishId::SubSteel, [0.0, 0.82, 0.0], [0.0, 0.954, 0.0], 0.013, 6, false);
        g.rod(FinishId::Nickel, [0.0, 0.779, 0.0], [0.0, 0.829, 0.0], 0.014, 6, false);
        g.rod(FinishId::SubRubber, [0.0, 0.0, 0.0], [0.0, 0.244, 0.0], 0.018, 10, false);
        for i in 0..6 {
            let u = i as f32 * 0.039;
            g.rod(FinishId::SubRubber, [0.0, u, 0.0], [0.0, u + 0.018, 0.0], 0.024 - i as f32 * 0.0012, 12, false);
        }
    }
    g
}

fn build_brake_hose() -> Sections {
    let mut g = Sections::default();
    let pts: Vec<[f32; 3]> = (0..=16)
        .map(|i| {
            let t = i as f32 / 16.0;
            [0.0, t, 0.094 * (PI * t).sin().powi(2)]
        })
        .collect();
    g.path(FinishId::SubRubber, &pts, 0.005, 16, 6);
    for y in [0.0f32, 0.938] {
        g.rod(FinishId::Nickel, [0.0, y, 0.0], [0.0, y + 0.062, 0.0], 0.007, 8, false);
    }
    g
}

fn build_load_bed_drums() -> Sections {
    let mut g = Sections::default();
    for s in [-1.0f32, 1.0] {
        let x = 0.74 * s;
        g.plate(FinishId::Enamel, [x, -0.19, 0.0], [0.625, 0.03, 4.578]);
        for j in [-1.0f32, 1.0] {
            let a = x + 0.262 * j;
            g.plate(FinishId::SubSteel, [a, -0.17, 0.0], [0.078, 0.012, 4.534]);
            g.plate(FinishId::SubIron, [a + 0.049 * j, -0.19, 0.0], [0.009, 0.024, 4.524]);
        }
        for i in -5i32..=5 {
            let z = i as f32 * 1.22 / 3.0;
            g.rod(FinishId::SubCage, [x - 0.202, -0.11, z], [x + 0.202, -0.11, z], 0.048, 16, false);
            g.rod(FinishId::SubIron, [x - 0.271, -0.11, z], [x + 0.271, -0.11, z], 0.024, 12, false);
            for j in [-1.0f32, 1.0] {
                let a = x + 0.237 * j;
                let rf = if i.abs() == 3 { FinishId::SubRubber } else { FinishId::SubSteel };
                g.rod(rf, [x + j * 0.074, -0.11, z], [x + j * 0.188, -0.11, z], 0.054, 16, false);
                g.plate(FinishId::Enamel, [a, -0.158, z], [0.074, 0.015, 0.178]);
                g.plate(FinishId::SubCage, [a, -0.131, z], [0.054, 0.059, 0.094]);
                g.rod(FinishId::SubSteel, [a - j * 0.024, -0.11, z], [a + j * 0.026, -0.11, z], 0.043, 14, false);
                g.rod(FinishId::Bore, [a + j * 0.024, -0.11, z], [a + j * 0.032, -0.11, z], 0.03, 14, false);
                g.rod(FinishId::SubIron, [a + j * 0.031, -0.11, z], [a + j * 0.04, -0.11, z], 0.018, 10, false);
                g.rod(FinishId::Nickel, [a + j * 0.04, -0.11, z], [a + j * 0.044, -0.11, z], 0.008, 6, false);
                for d in [-1.0f32, 1.0] {
                    g.rod(FinishId::Nickel, [a, -0.154, z + 0.068 * d], [a, -0.141, z + 0.068 * d], 0.009, 6, false);
                }
            }
        }
    }
    g
}

fn build_load_bed_tracks() -> Sections {
    let mut g = Sections::default();
    for s in [-1.0f32, 1.0] {
        let x = s * 0.74;
        g.plate(FinishId::Enamel, [x, -0.028, 0.0], [0.50, 0.056, 4.24]);
        for edge in [-1.0f32, 1.0] {
            g.plate(FinishId::SubSteel, [x + edge * 0.215, -0.01, 0.0], [0.065, 0.016, 4.24]);
        }
    }
    g
}

/// Build the exterior windscreen wiper blade/arm assembly.
fn build_wiper_arm() -> Sections {
    let mut g = Sections::default();
    // Local +Y runs outward along the arm from the pivot
    g.rod(FinishId::Socket, [0.0, 0.0, 0.0], [0.0, 0.095, 0.012], 0.011, 10, false);
    g.rod(FinishId::Socket, [0.0, 0.095, 0.012], [0.0, 0.42, 0.012], 0.007, 8, false);
    g.plate(FinishId::Rubber, [0.0, 0.42, 0.004], [0.014, 0.56, 0.016]);
    g.rod(FinishId::Trim, [0.0, 0.0, -0.01], [0.0, 0.0, 0.018], 0.018, 12, false);
    g
}

// ---------------------------------------------------------------------------
// Keel stroke alphabet rasterizer for the live cockpit LCD (cluster.ts)
// ---------------------------------------------------------------------------

fn keel_glyph(ch: char) -> &'static str {
    match ch {
        '0' => "1A5A6961501001091A/0169",
        '1' => "082A3A30/1050",
        '2' => "081A5A69665414030060",
        '3' => "081A5A69665525/556461501002",
        '4' => "4A0363/4A40",
        '5' => "6A0A06566561501002",
        '6' => "685A1A0801105061645505",
        '7' => "0A6A6820",
        '8' => "155566695A1A09061504011050616455",
        '9' => "651506091A5A6962501002",
        'N' => "000A606A",
        'R' => "000A5A69665505/3560",
        'W' => "0A00103650606A",
        'A' => "00082A4A6860/0363",
        'T' => "0A6A/3A30",
        'E' => "6A0A0060/0555",
        'O' => "1A5A6862501002081A",
        'I' => "1A5A/3A30/1050",
        'L' => "0A0060",
        'C' => "685A1A0802105062",
        _ => "",
    }
}

fn fill_rect(buf: &mut [u8], w: u32, h: u32, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    let sx = x0.max(0) as u32;
    let sy = y0.max(0) as u32;
    let ex = x1.min(w as i32) as u32;
    let ey = y1.min(h as i32) as u32;
    for y in sy..ey {
        for x in sx..ex {
            let k = ((y * w + x) * 4) as usize;
            buf[k] = rgb[0];
            buf[k + 1] = rgb[1];
            buf[k + 2] = rgb[2];
            buf[k + 3] = 255;
        }
    }
}

fn draw_thick_line(buf: &mut [u8], w: u32, h: u32, ax: f32, ay: f32, bx: f32, by: f32, thickness: f32, rgb: [u8; 3]) {
    let rad = thickness * 0.5;
    let min_x = (ax.min(bx) - rad - 1.0).floor().max(0.0) as i32;
    let max_x = (ax.max(bx) + rad + 1.0).ceil().min(w as f32 - 1.0) as i32;
    let min_y = (ay.min(by) - rad - 1.0).floor().max(0.0) as i32;
    let max_y = (ay.max(by) + rad + 1.0).ceil().min(h as f32 - 1.0) as i32;
    let dx = bx - ax;
    let dy = by - ay;
    let len2 = dx * dx + dy * dy;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let t = if len2 > 1e-6 {
                (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d = (px - (ax + dx * t)).hypot(py - (ay + dy * t));
            if d <= rad + 0.5 {
                let cov = (rad + 0.5 - d).clamp(0.0, 1.0);
                let k = ((y as u32 * w + x as u32) * 4) as usize;
                for c in 0..3 {
                    let old = buf[k + c] as f32;
                    buf[k + c] = (old + (rgb[c] as f32 - old) * cov).round() as u8;
                }
                buf[k + 3] = 255;
            }
        }
    }
}

fn draw_keel_text(buf: &mut [u8], label: &str, mut x: f32, y: f32, h: f32, rgb: [u8; 3], stroke: f32) {
    let sc = 4.0;
    for ch in label.chars() {
        for path in keel_glyph(ch).split('/') {
            let bytes = path.as_bytes();
            let mut prev: Option<(f32, f32)> = None;
            for pair in bytes.chunks_exact(2) {
                let hx = (pair[0] as char).to_digit(16).unwrap_or(0) as f32;
                let hy = (pair[1] as char).to_digit(16).unwrap_or(0) as f32;
                let px = (x + hx * h * 0.65 / 6.0) * sc;
                let py = (y - hy * h * 0.1) * sc;
                if let Some((lx, ly)) = prev {
                    draw_thick_line(buf, CLUSTER_LCD_W, CLUSTER_LCD_H, lx, ly, px, py, stroke * sc, rgb);
                }
                prev = Some((px, py));
            }
        }
        x += 0.826 * h;
    }
}

fn rasterize_cluster_lcd(gear: i32, water: i32, oil: i32) -> Vec<u8> {
    let mut buf = vec![0u8; (CLUSTER_LCD_W * CLUSTER_LCD_H * 4) as usize];
    let bg = [0x09u8, 0x11, 0x1a];
    let line = [0x82u8, 0xb5, 0xbb];
    let white = [0xd9u8, 0xed, 0xf1];
    let amber = [0xe8u8, 0xad, 0x4b];
    fill_rect(&mut buf, CLUSTER_LCD_W, CLUSTER_LCD_H, 0, 0, CLUSTER_LCD_W as i32, CLUSTER_LCD_H as i32, bg);
    // Vertical & horizontal dividers scaled x4
    fill_rect(&mut buf, CLUSTER_LCD_W, CLUSTER_LCD_H, 216, 5, 222, 215, line);
    fill_rect(&mut buf, CLUSTER_LCD_W, CLUSTER_LCD_H, 244, 106, 628, 112, line);

    let g_str = if gear == 0 {
        "N".to_string()
    } else if gear < 0 {
        "R".to_string()
    } else {
        gear.to_string()
    };
    draw_keel_text(&mut buf, &g_str, 10.0, 50.0, 45.0, white, 5.1);

    for (index, val) in [water, oil].iter().enumerate() {
        let y = 21.5 + 27.0 * index as f32;
        let digits = val.to_string();
        draw_keel_text(&mut buf, if index == 0 { "WATER" } else { "OIL" }, 61.0, y - 3.0, 9.4, line, 1.35);
        draw_keel_text(&mut buf, &digits, 139.0 - digits.len() as f32 * 12.3, y, 14.8, white, 1.85);
        // Degree ring
        let cx = 142.0 * 4.0;
        let cy = (y - 12.65) * 4.0;
        let rad = 1.73 * 4.0;
        for seg in 0..16 {
            let a0 = TAU * seg as f32 / 16.0;
            let a1 = TAU * (seg + 1) as f32 / 16.0;
            draw_thick_line(
                &mut buf,
                CLUSTER_LCD_W,
                CLUSTER_LCD_H,
                cx + a0.cos() * rad,
                cy + a0.sin() * rad,
                cx + a1.cos() * rad,
                cy + a1.sin() * rad,
                1.25 * 4.0,
                amber,
            );
        }
        draw_keel_text(&mut buf, "C", 147.5, y - 1.0, 12.7, amber, 1.55);
    }
    buf
}

fn create_cluster_image() -> Image {
    let data = rasterize_cluster_lcd(1, 91, 104);
    Image::new(
        Extent3d {
            width: CLUSTER_LCD_W,
            height: CLUSTER_LCD_H,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

// ---------------------------------------------------------------------------
// Asset handles & runtime animation state
// ---------------------------------------------------------------------------

#[derive(Resource)]
struct CarAssetHandles {
    car27: Handle<Gltf>,
    dashboard: Handle<Gltf>,
    bucket_seat: Handle<Gltf>,
    display_housing: Handle<Gltf>,
    steering_wheel: Handle<Gltf>,
    fire_bottle: Handle<Gltf>,
    gravel_wheel: Handle<Gltf>,
    driver: Handle<Gltf>,
    helmet: Handle<Gltf>,
    glove: Handle<Gltf>,
    door_decal: Handle<Image>,
    switch_labels: Handle<Image>,
    horizon: Handle<Image>,
    built: bool,
}

struct StrutLink {
    entity: Entity,
    anchor: Vec3,
    eye: Vec3,
}

struct StrutCorner {
    hub: Entity,
    spin: Entity,
    shock: Entity,
    cap: Entity,
    rod: Entity,
    coil_mesh: Handle<Mesh>,
    last_coil_h: f32,
    foot: Vec3,
    top: Vec3,
    links: Vec<StrutLink>,
    side: f32,
    front: bool,
}

struct ExteriorWheel {
    entity: Entity,
    ride_y: f32,
}

#[allow(dead_code)]
struct DriverBones {
    spine: Option<Entity>,
    neck: Option<Entity>,
    head: Option<Entity>,
    left_arm: Option<Entity>,
    left_forearm: Option<Entity>,
    left_hand: Option<Entity>,
    right_arm: Option<Entity>,
    right_forearm: Option<Entity>,
    right_hand: Option<Entity>,
    left_foot: Option<Entity>,
    right_foot: Option<Entity>,
}

#[derive(Resource)]
struct CarRig {
    body_root: Entity,
    exterior_full: Option<Entity>,
    bonnet: Option<Entity>,
    cabin_root: Option<Entity>,
    cabin_lining: Option<Entity>,
    studio_root: Option<Entity>,
    load_bed: Option<Entity>,
    load_bed_floor: Option<Entity>,
    load_bed_rollers: Vec<Entity>,
    coil_base_pos: Vec<[f32; 3]>,
    coil_rise: Vec<[f32; 2]>,
    wiper_arm: Option<Entity>,
    handbrake: Option<Entity>,
    steering_rim: Option<Entity>,
    dash_mesh: Option<Handle<Mesh>>,
    dash_base_pos: Vec<[f32; 3]>,
    dash_base_norm: Vec<[f32; 3]>,
    wiper_tips: Vec<WiperLeverTip>,
    last_wiper_mode: i32,
    wiper_led_mat: Option<Handle<StandardMaterial>>,
    headlight_mat: Option<Handle<StandardMaterial>>,
    taillight_mat: Option<Handle<StandardMaterial>>,
    reverse_mat: Option<Handle<StandardMaterial>>,
    cluster_img: Option<Handle<Image>>,
    cluster_last_key: i32,
    shift_led_mats: Vec<Handle<StandardMaterial>>,
    ext_wheels: Vec<ExteriorWheel>,
    corners: Vec<StrutCorner>,
    pedals: [Option<Entity>; 3],
    pressure_patches: Vec<Entity>,
    pressure_mats: Vec<Handle<StandardMaterial>>,
    studio_finishes: HashMap<FinishId, Handle<StandardMaterial>>,
    driver_root: Option<Entity>,
    visor_overlay: Option<Entity>,
    visor_mat: Option<Handle<HelmetVisorMaterial>>,
    driver_skin: Option<DriverSkin>,
    driver_mesh: Option<Handle<Mesh>>,
    glove_skins: Vec<(Handle<Mesh>, GloveCuffSkin)>,
    last_skinned_state: [f32; 7],
    driver_bones: DriverBones,
    last_gear: i32,
    shift_changed_at: f64,
    last_sim_time: f64,
    last_steering: f32,
    regrip: f32,
}

fn spawn_car_root(mut commands: Commands) {
    let body_root = commands
        .spawn((
            Name::new("Car 27 root"),
            Transform::default(),
            Visibility::default(),
        ))
        .id();
    commands.insert_resource(CarRootEntity(body_root));
    commands.insert_resource(CarRig {
        body_root,
        exterior_full: None,
        bonnet: None,
        cabin_root: None,
        cabin_lining: None,
        studio_root: None,
        load_bed: None,
        load_bed_floor: None,
        load_bed_rollers: Vec::new(),
        coil_base_pos: Vec::new(),
        coil_rise: Vec::new(),
        wiper_arm: None,
        handbrake: None,
        steering_rim: None,
        dash_mesh: None,
        dash_base_pos: Vec::new(),
        dash_base_norm: Vec::new(),
        wiper_tips: Vec::new(),
        last_wiper_mode: -1,
        wiper_led_mat: None,
        headlight_mat: None,
        taillight_mat: None,
        reverse_mat: None,
        cluster_img: None,
        cluster_last_key: i32::MIN,
        shift_led_mats: Vec::new(),
        ext_wheels: Vec::new(),
        corners: Vec::new(),
        pedals: [None, None, None],
        pressure_patches: Vec::new(),
        pressure_mats: Vec::new(),
        studio_finishes: HashMap::new(),
        driver_root: None,
        visor_overlay: None,
        visor_mat: None,
        driver_skin: None,
        driver_mesh: None,
        glove_skins: Vec::new(),
        last_skinned_state: [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        driver_bones: DriverBones {
            spine: None,
            neck: None,
            head: None,
            left_arm: None,
            left_forearm: None,
            left_hand: None,
            right_arm: None,
            right_forearm: None,
            right_hand: None,
            left_foot: None,
            right_foot: None,
        },
        last_gear: 0,
        shift_changed_at: -10.0,
        last_sim_time: 0.0,
        last_steering: 0.0,
        regrip: 0.0,
    });
}

fn load_car_assets(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut shaders: ResMut<Assets<Shader>>,
) {
    let _ = shaders.insert(
        HELMET_VISOR_SHADER_HANDLE.id(),
        Shader::from_wgsl(HELMET_VISOR_WGSL, "embedded://helmet_visor.wgsl"),
    );
    commands.insert_resource(CarAssetHandles {
        car27: asset_server.load("models/car-27.glb"),
        dashboard: asset_server.load("models/dashboard.glb"),
        bucket_seat: asset_server.load("models/bucket-seat.glb"),
        display_housing: asset_server.load("models/display-housing.glb"),
        steering_wheel: asset_server.load("models/steering-wheel.glb"),
        fire_bottle: asset_server.load("models/fire-bottle.glb"),
        gravel_wheel: asset_server.load("models/gravel-wheel.glb"),
        driver: asset_server.load("models/driver.glb"),
        helmet: asset_server.load("models/helmet.glb"),
        glove: asset_server.load("models/glove.glb"),
        door_decal: asset_server.load("prints/door-decal.webp"),
        switch_labels: asset_server.load("prints/switch-labels.webp"),
        horizon: asset_server.load("forest/horizon.webp"),
        built: false,
    });
}

fn extract_first_prim(
    gltf: &Gltf,
    gltf_meshes: &Assets<GltfMesh>,
    gltf_mats: &Assets<GltfMaterial>,
    meshes: &Assets<Mesh>,
) -> Option<(Mesh, Option<GltfMaterial>)> {
    let gm_h = gltf.meshes.first()?;
    let gm = gltf_meshes.get(gm_h)?;
    let prim = gm.primitives.first()?;
    let mut mesh = meshes.get(&prim.mesh)?.clone();
    mesh.remove_attribute(Mesh::ATTRIBUTE_JOINT_INDEX);
    mesh.remove_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT);
    let mat = prim.material.as_ref().and_then(|h| gltf_mats.get(h).cloned());
    Some((mesh, mat))
}

/// Scale XY channels of an uncompressed RGBA8 normal map texture by `scale` (cached per image+scale).
fn scale_normal_texture(
    images: &mut Assets<Image>,
    cache: &mut HashMap<(bevy::asset::AssetId<Image>, u32), Handle<Image>>,
    src: &Handle<Image>,
    scale: f32,
) -> Handle<Image> {
    if (scale - 1.0).abs() < 0.01 {
        return src.clone();
    }
    let key = (src.id(), scale.to_bits());
    if let Some(hit) = cache.get(&key) {
        return hit.clone();
    }
    let Some(orig) = images.get(src) else {
        return src.clone();
    };
    if orig.texture_descriptor.format != TextureFormat::Rgba8Unorm {
        return src.clone();
    }
    let Some(src_data) = orig.data.as_ref() else {
        return src.clone();
    };
    let mut cloned = orig.clone();
    let mut data = src_data.clone();
    for px in data.chunks_exact_mut(4) {
        let nx = (px[0] as f32 / 127.5 - 1.0) * scale;
        let ny = (px[1] as f32 / 127.5 - 1.0) * scale;
        let nz = (px[2] as f32 / 127.5 - 1.0).max(0.05);
        let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
        px[0] = ((nx / len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = ((ny / len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = ((nz / len * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    cloned.data = Some(data);
    let h = images.add(cloned);
    cache.insert(key, h.clone());
    h
}

fn standard_from_gltf(
    g: Option<&GltfMaterial>,
    metal: f32,
    rough: f32,
    normal_scale: f32,
    double_sided: bool,
    images: &mut Assets<Image>,
    normal_cache: &mut HashMap<(bevy::asset::AssetId<Image>, u32), Handle<Image>>,
) -> StandardMaterial {
    let mut m = StandardMaterial {
        base_color: Color::WHITE,
        metallic: metal,
        perceptual_roughness: rough,
        double_sided,
        cull_mode: if double_sided { None } else { Some(bevy::render::render_resource::Face::Back) },
        ..default()
    };
    if let Some(src) = g {
        m.base_color_texture = src.base_color_texture.clone();
        m.normal_map_texture = src
            .normal_map_texture
            .as_ref()
            .map(|h| scale_normal_texture(images, normal_cache, h, normal_scale));
        m.metallic_roughness_texture = src.metallic_roughness_texture.clone();
    }
    m
}

#[allow(clippy::too_many_arguments)]
fn build_car_when_ready(
    mut commands: Commands,
    mut handles: ResMut<CarAssetHandles>,
    gltfs: Res<Assets<Gltf>>,
    gltf_meshes: Res<Assets<GltfMesh>>,
    gltf_mats: Res<Assets<GltfMaterial>>,
    gltf_nodes: Res<Assets<bevy::gltf::GltfNode>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut visor_mats: ResMut<Assets<HelmetVisorMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut rig: ResMut<CarRig>,
) {
    if handles.built {
        return;
    }
    let (Some(g_car), Some(g_dash), Some(g_seat), Some(g_pod), Some(g_wheel), Some(g_bottle), Some(g_gwheel), Some(g_driver), Some(g_helmet), Some(g_glove)) = (
        gltfs.get(&handles.car27),
        gltfs.get(&handles.dashboard),
        gltfs.get(&handles.bucket_seat),
        gltfs.get(&handles.display_housing),
        gltfs.get(&handles.steering_wheel),
        gltfs.get(&handles.fire_bottle),
        gltfs.get(&handles.gravel_wheel),
        gltfs.get(&handles.driver),
        gltfs.get(&handles.helmet),
        gltfs.get(&handles.glove),
    ) else {
        return;
    };
    handles.built = true;

    let ao_map = load_ss4_car_ao();
    let mut normal_cache = HashMap::new();
    let cabin_finishes = make_finish_materials(&mut materials, 0.20);
    let studio_finishes = make_finish_materials(&mut materials, 0.64);
    rig.studio_finishes = studio_finishes.clone();
    let body_root = rig.body_root;

    // -----------------------------------------------------------------------
    // 1. Exterior Bodywork + Clipped Bonnet + Decals + Lamps + Wheels
    // -----------------------------------------------------------------------
    let ext_root = commands
        .spawn((
            Name::new("Alder Valley MC 27"),
            Transform {
                translation: Vec3::new(0.0, BODY_PIVOT_Y, BODY_END_OFFSET),
                rotation: Quat::from_rotation_y(PI),
                scale: Vec3::splat(BODY_SCALE),
            },
            Visibility::default(),
        ))
        .id();
    commands.entity(body_root).add_child(ext_root);

    let full_group = commands
        .spawn((Name::new("27 • exterior shell"), Transform::default(), Visibility::default()))
        .id();
    commands.entity(ext_root).add_child(full_group);
    rig.exterior_full = Some(full_group);

    if let Some(shell_gm_h) = g_car.meshes.first()
        && let Some(shell_gm) = gltf_meshes.get(shell_gm_h)
        && let Some(prim) = shell_gm.primitives.first()
        && let Some(orig_shell) = meshes.get(&prim.mesh)
    {
        let mut shell = orig_shell.clone();
        close_windscreen_pane(&mut shell);
        let src_mat = prim.material.as_ref().and_then(|h| gltf_mats.get(h));
        let mut shell_std = standard_from_gltf(src_mat, 0.38, 0.56, 0.56, true, &mut images, &mut normal_cache);
        shell_std.base_color = Color::linear_rgb(0.74, 0.81, 0.83);
        let shell_mat_h = materials.add(shell_std);
        // Build bonnet before AO mutation so vertices stay exact
        if let Some(mut bonnet_mesh) = cut_bonnet(&shell) {
            apply_ao_to_mesh(&mut bonnet_mesh, ao_map.get("27 • onboard bonnet").map(|v| v.as_slice()), [0.80, 0.85, 0.87], None);
            let bonnet_ent = commands
                .spawn((
                    Name::new("27 • onboard bonnet"),
                    Mesh3d(meshes.add(bonnet_mesh)),
                    MeshMaterial3d(shell_mat_h.clone()),
                    Transform::from_xyz(0.0, -0.006, 0.0),
                    Visibility::Hidden,
                    CarBodyMesh,
                ))
                .id();
            commands.entity(ext_root).add_child(bonnet_ent);
            rig.bonnet = Some(bonnet_ent);
        }
        // Build projected door decals + rear registration plate
        if let Some(decal_mesh) = build_door_and_plate_decals(&shell) {
            let decal_mat = materials.add(StandardMaterial {
                base_color: Color::srgb(0.84, 0.84, 0.84),
                base_color_texture: Some(handles.door_decal.clone()),
                perceptual_roughness: 0.32,
                metallic: 0.12,
                double_sided: true,
                cull_mode: None,
                ..default()
            });
            let decal_ent = commands
                .spawn((
                    Name::new("27 • door emblems and plate"),
                    Mesh3d(meshes.add(decal_mesh)),
                    MeshMaterial3d(decal_mat),
                    Transform::default(),
                    CarBodyMesh,
                ))
                .id();
            commands.entity(full_group).add_child(decal_ent);
        }
        let hl_mesh_opt = build_headlight_lenses(&shell);
        let shell_base_img = src_mat
            .and_then(|m| m.base_color_texture.as_ref())
            .and_then(|h| images.get(h));
        let shell_mr_img = src_mat
            .and_then(|m| m.metallic_roughness_texture.as_ref())
            .and_then(|h| images.get(h));
        let tl_mesh_opt = build_rear_lamp_lenses(&shell, shell_base_img, false);
        let rl_mesh_opt = build_rear_lamp_lenses(&shell, shell_base_img, true);
        let rg_mesh_opt = build_rear_window_glass(&shell, shell_mr_img);
        apply_ao_to_mesh(&mut shell, ao_map.get("27 • rally hatch shell").map(|v| v.as_slice()), [0.78, 0.83, 0.85], None);
        let shell_ent = commands
            .spawn((
                Name::new("27 • rally hatch shell"),
                Mesh3d(meshes.add(shell)),
                MeshMaterial3d(shell_mat_h),
                Transform::default(),
                CarBodyMesh,
            ))
            .id();
        commands.entity(full_group).add_child(shell_ent);

        // Side lights glazing (darker slate tinted polycarbonate matching racing_chase.png)
        let glz_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.04, 0.06, 0.07),
            perceptual_roughness: 0.14,
            metallic: 0.08,
            emissive: LinearRgba::rgb(0.015, 0.022, 0.026),
            double_sided: true,
            cull_mode: None,
            ..default()
        });
        let glz_ent = commands
            .spawn((
                Name::new("27 • polycarbonate side lights"),
                Mesh3d(meshes.add(build_side_lights())),
                MeshMaterial3d(glz_mat),
                Transform::default(),
                CarBodyMesh,
            ))
            .id();
        commands.entity(full_group).add_child(glz_ent);
        if let Some(rg_mesh) = rg_mesh_opt {
            let rg_mat = materials.add(StandardMaterial {
                base_color: Color::srgb(0.05, 0.07, 0.08),
                perceptual_roughness: 0.12,
                metallic: 0.08,
                emissive: LinearRgba::rgb(0.11, 0.135, 0.145),
                emissive_texture: Some(handles.horizon.clone()),
                double_sided: true,
                cull_mode: None,
                ..default()
            });
            let rg_ent = commands
                .spawn((
                    Name::new("27 • rear hatch glass"),
                    Mesh3d(meshes.add(rg_mesh)),
                    MeshMaterial3d(rg_mat),
                    Transform::default(),
                    CarBodyMesh,
                ))
                .id();
            commands.entity(full_group).add_child(rg_ent);
        }

        // Headlights, brake/tail lights, reverse lights (GLB coordinates: +Z nose, -Z tail)
        // Use unlit: false so Bevy renders emissive glow directly (unlit ignores emissive).
        let head_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.96, 0.86),
            emissive: LinearRgba::rgb(4.6, 4.0, 3.0),
            perceptual_roughness: 0.15,
            unlit: false,
            ..default()
        });
        let tail_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.68, 0.06, 0.03),
            emissive: LinearRgba::rgb(0.40, 0.002, 0.001),
            perceptual_roughness: 0.24,
            unlit: false,
            double_sided: true,
            cull_mode: None,
            ..default()
        });
        let rev_mat = materials.add(StandardMaterial {
            // Transparent when reverse gear is off so the light-grey overlay never masks the right taillight
            base_color: Color::srgba(0.72, 0.70, 0.67, 0.0),
            alpha_mode: AlphaMode::Blend,
            emissive: LinearRgba::BLACK,
            perceptual_roughness: 0.25,
            unlit: false,
            double_sided: true,
            cull_mode: None,
            ..default()
        });
        rig.headlight_mat = Some(head_mat.clone());
        rig.taillight_mat = Some(tail_mat.clone());
        rig.reverse_mat = Some(rev_mat.clone());

        // Contoured headlight, rear taillight, and reverse lens overlays extracted directly from car-27.glb
        if let Some(hl_mesh) = hl_mesh_opt {
            let hl_ent = commands
                .spawn((
                    Name::new("27 • headlight lenses"),
                    Mesh3d(meshes.add(hl_mesh)),
                    MeshMaterial3d(head_mat.clone()),
                    Transform::default(),
                    CarBodyMesh,
                ))
                .id();
            commands.entity(full_group).add_child(hl_ent);
        }
        if let Some(tl_mesh) = tl_mesh_opt {
            let tl_ent = commands
                .spawn((
                    Name::new("27 • taillight lenses"),
                    Mesh3d(meshes.add(tl_mesh)),
                    MeshMaterial3d(tail_mat.clone()),
                    Transform::default(),
                    CarBodyMesh,
                ))
                .id();
            commands.entity(full_group).add_child(tl_ent);
        }
        if let Some(rl_mesh) = rl_mesh_opt {
            let rl_ent = commands
                .spawn((
                    Name::new("27 • reverse lenses"),
                    Mesh3d(meshes.add(rl_mesh)),
                    MeshMaterial3d(rev_mat.clone()),
                    Transform::default(),
                    CarBodyMesh,
                ))
                .id();
            commands.entity(full_group).add_child(rl_ent);
        }

        // Exterior WheelFL/FR/RL/RR + dark wheel arch linings + inner semicircle caps (bodywork.ts:251-254)
        let mut wheel_std = standard_from_gltf(src_mat, 0.38, 0.78, 0.56, true, &mut images, &mut normal_cache);
        wheel_std.base_color = Color::srgb(0.46, 0.48, 0.50);
        let wheel_mat_l = materials.add(wheel_std);
        let arch_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.03, 0.04, 0.05),
            perceptual_roughness: 0.9,
            double_sided: true,
            cull_mode: None,
            ..default()
        });
        let arch_mesh = meshes.add(build_wheel_arch_liner());
        let arch_cap_mesh = meshes.add(build_wheel_arch_cap());
        for id in ["WheelFL", "WheelFR", "WheelRL", "WheelRR"] {
            if let Some(nh) = g_car.named_nodes.get(id)
                && let Some(node) = gltf_nodes.get(nh)
                && let Some(gm_h) = &node.mesh
                && let Some(gm) = gltf_meshes.get(gm_h)
                && let Some(wp) = gm.primitives.first()
                && let Some(wm) = meshes.get(&wp.mesh)
            {
                let mut wc = wm.clone();
                let side_sign = if node.transform.translation.x < 0.0 { -1.0 } else { 1.0 };
                apply_ao_to_mesh(&mut wc, None, [0.76, 0.82, 0.88], None);
                let we = commands
                    .spawn((
                        Name::new(id),
                        Mesh3d(meshes.add(wc)),
                        MeshMaterial3d(wheel_mat_l.clone()),
                        node.transform,
                        CarBodyMesh,
                    ))
                    .id();
                commands.entity(full_group).add_child(we);
                rig.ext_wheels.push(ExteriorWheel {
                    entity: we,
                    ride_y: node.transform.translation.y,
                });
                let liner = commands
                    .spawn((
                        Mesh3d(arch_mesh.clone()),
                        MeshMaterial3d(arch_mat.clone()),
                        Transform::from_xyz(side_sign * 0.181, node.transform.translation.y, node.transform.translation.z),
                        CarBodyMesh,
                    ))
                    .id();
                let cap = commands
                    .spawn((
                        Mesh3d(arch_cap_mesh.clone()),
                        MeshMaterial3d(arch_mat.clone()),
                        Transform::from_xyz(side_sign * 0.14, node.transform.translation.y, node.transform.translation.z),
                        CarBodyMesh,
                    ))
                    .id();
                commands.entity(full_group).add_children(&[liner, cap]);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Exterior Windscreen Wiper Arm (film pivot (+0.075, +0.880, +0.895) -> Bevy Y-up)
    // -----------------------------------------------------------------------
    let glass_out = Vec3::new(0.0, 0.63, -0.545).normalize();
    let wiper_pivot = commands
        .spawn((
            Name::new("Exterior wiper arm"),
            Transform::from_translation(Vec3::new(0.075, 0.895, -0.880))
                .with_rotation(Quat::from_rotation_arc(Vec3::Z, glass_out)),
            Visibility::default(),
        ))
        .id();
    commands.entity(body_root).add_child(wiper_pivot);
    let arm_ent = build_wiper_arm().spawn(&mut commands, wiper_pivot, &mut meshes, &cabin_finishes, "Wiper blade", false);
    rig.wiper_arm = Some(arm_ent);

    // -----------------------------------------------------------------------
    // 3. Cockpit Cabin (lining, roll cage, handbrake, dash, seat, pod, wheel, bottle, switches, cluster)
    // -----------------------------------------------------------------------
    let cabin_root = commands
        .spawn((Name::new("Cabin"), Transform::default(), Visibility::default()))
        .id();
    commands.entity(body_root).add_child(cabin_root);
    rig.cabin_root = Some(cabin_root);

    let lining_ent = build_cabin_lining().spawn(
        &mut commands,
        cabin_root,
        &mut meshes,
        &cabin_finishes,
        "Windscreen aperture, seals and roof lining",
        false,
    );
    rig.cabin_lining = Some(lining_ent);

    let _cage_ent = build_safety_cell().spawn(
        &mut commands,
        cabin_root,
        &mut meshes,
        &cabin_finishes,
        "45 mm safety cell, mounts, cable and steering column",
        false,
    );

    let brake_pivot = commands
        .spawn((
            Name::new("Handbrake pivot"),
            Transform::from_xyz(0.013, 0.365, -0.15),
            Visibility::default(),
        ))
        .id();
    commands.entity(cabin_root).add_child(brake_pivot);
    build_handbrake().spawn(&mut commands, brake_pivot, &mut meshes, &cabin_finishes, "Handbrake", false);
    rig.handbrake = Some(brake_pivot);

    // Helper to mount a yawed cabin GLB asset with baked AO & vertical gradient
    #[allow(clippy::too_many_arguments)]
    fn mount_cabin_glb(
        commands: &mut Commands,
        gltf_meshes: &Assets<GltfMesh>,
        gltf_mats: &Assets<GltfMaterial>,
        meshes: &mut Assets<Mesh>,
        materials: &mut Assets<StandardMaterial>,
        images: &mut Assets<Image>,
        normal_cache: &mut HashMap<(bevy::asset::AssetId<Image>, u32), Handle<Image>>,
        ao_map: &HashMap<String, Vec<u8>>,
        parent: Entity,
        gltf: &Gltf,
        stem: &'static str,
        pos: Vec3,
        scale: Vec3,
        pitch: f32,
        yaw: f32,
        top_range: (f32, f32, f32, f32),
        is_dash: bool,
    ) -> Option<(Entity, Handle<Mesh>, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<WiperLeverTip>)> {
        let (mut m, gm) = extract_first_prim(gltf, gltf_meshes, gltf_mats, meshes)?;
        let mut base_pos = Vec::new();
        let mut base_norm = Vec::new();
        let mut tips = Vec::new();
        if is_dash {
            close_demister_seam(&mut m);
            if let Some(VertexAttributeValues::Float32x3(p)) = m.attribute(Mesh::ATTRIBUTE_POSITION) {
                base_pos = p.clone();
            }
            if let Some(VertexAttributeValues::Float32x3(n)) = m.attribute(Mesh::ATTRIBUTE_NORMAL) {
                base_norm = n.clone();
            }
            tips = collect_wiper_lever_tips(&m);
        }
        apply_ao_to_mesh(&mut m, ao_map.get(stem).map(|v| v.as_slice()), [0.96, 1.0, 1.02], Some(top_range));
        let mh = meshes.add(m);
        let mut mat_std = standard_from_gltf(
            gm.as_ref(),
            0.80,
            1.0,
            if is_dash { 0.64 } else { 0.83 },
            true,
            images,
            normal_cache,
        );
        if is_dash {
            // Preserve mottled charcoal leatherette micro-grain from dashboard.glb
            mat_std.base_color = Color::srgb(0.72, 0.74, 0.76);
        }
        let mat = materials.add(mat_std);
        let holder = commands
            .spawn((
                Name::new(stem),
                Transform {
                    translation: pos,
                    rotation: Quat::from_rotation_x(pitch),
                    scale,
                },
                Visibility::default(),
            ))
            .id();
        let child = commands
            .spawn((
                Mesh3d(mh.clone()),
                MeshMaterial3d(mat),
                Transform::from_rotation(Quat::from_rotation_y(yaw)),
                CarBodyMesh,
            ))
            .id();
        commands.entity(holder).add_child(child);
        commands.entity(parent).add_child(holder);
        Some((holder, mh, base_pos, base_norm, tips))
    }

    let _ = mount_cabin_glb(&mut commands, &gltf_meshes, &gltf_mats, &mut meshes, &mut materials, &mut images, &mut normal_cache, &ao_map, cabin_root, g_seat, "bucket-seat", Vec3::new(-0.344, 0.788, 0.224), Vec3::new(0.916, 1.118, 1.035), 0.0, PI * 0.5, (-0.31, 0.36, 0.49, 0.85), false);
    let _ = mount_cabin_glb(&mut commands, &gltf_meshes, &gltf_mats, &mut meshes, &mut materials, &mut images, &mut normal_cache, &ao_map, cabin_root, g_bottle, "fire-bottle", Vec3::new(0.538, 0.2865, -0.100), Vec3::splat(0.51), 0.0, 0.0, (-0.31, 0.36, 0.49, 0.85), false);

    if let Some((panel, dmh, bp, bn, tips)) = mount_cabin_glb(
        &mut commands,
        &gltf_meshes,
        &gltf_mats,
        &mut meshes,
        &mut materials,
        &mut images,
        &mut normal_cache,
        &ao_map,
        cabin_root,
        g_dash,
        "dashboard",
        Vec3::new(-0.019, 0.74, -0.651),
        Vec3::new(1.445, 1.10, 1.46),
        -0.092,
        -PI * 0.5,
        (0.008, 0.105, 0.20, 0.93),
        true,
    ) {
        rig.dash_mesh = Some(dmh);
        rig.dash_base_pos = bp;
        rig.dash_base_norm = bn;
        rig.wiper_tips = tips;

        // Switch legend atlas prints (dashboard.ts::prints)
        let mut p_pos = Vec::<[f32; 3]>::new();
        let mut p_norm = Vec::<[f32; 3]>::new();
        let mut p_uv = Vec::<[f32; 2]>::new();
        let mut p_idx = Vec::<u32>::new();
        let mut add_patch = |x: f32, y: f32, z: f32, w: f32, h: f32, u: f32, v: f32, uw: f32, vh: f32, slope: f32| {
            let rot = Quat::from_rotation_x(slope);
            let n = rot * Vec3::Z;
            let base = p_pos.len() as u32;
            let corners = [(-0.5f32, -0.5f32), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)];
            for &(cx, cy) in &corners {
                let p = rot * Vec3::new(cx * w, cy * h, 0.0) + Vec3::new(x, y, z);
                p_pos.push(p.to_array());
                p_norm.push(n.to_array());
                let uu = (u + cx * uw) / 512.0;
                let vv = (v - cy * vh) / 512.0;
                p_uv.push([uu, vv]);
            }
            p_idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        };
        for (row, y) in [0.0195f32, -0.0483].into_iter().enumerate() {
            let z = 0.1704 - 0.095 * y;
            for (col, x) in [0.001f32, 0.051, 0.099].into_iter().enumerate() {
                add_patch(
                    x,
                    y,
                    z,
                    if col == 1 { 0.052 } else { 0.045 },
                    0.021,
                    [104.0, 256.0, 408.0][col],
                    if row != 0 { 201.0 } else { 85.0 },
                    if col == 1 { 129.0 } else { 108.0 },
                    41.0,
                    -0.095,
                );
            }
        }
        add_patch(0.169, -0.003, 0.1315, 0.045, 0.018, 256.0, 311.0, 98.0, 41.0, 0.0);
        add_patch(0.279, 0.043, 0.1435, 0.164, 0.034, 254.0, 423.0, 365.0, 75.0, 0.0);
        let sw_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.52, 0.54, 0.55),
            base_color_texture: Some(handles.switch_labels.clone()),
            perceptual_roughness: 0.60,
            metallic: 0.12,
            ..default()
        });
        let sw_mesh = meshes.add(
            Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
                .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, p_pos)
                .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, p_norm)
                .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, p_uv)
                .with_inserted_indices(Indices::U32(p_idx)),
        );
        let sw_ent = commands
            .spawn((
                Name::new("Alder Valley MC and switch legends"),
                Mesh3d(sw_mesh),
                MeshMaterial3d(sw_mat),
                Transform::default(),
                CarBodyMesh,
            ))
            .id();
        commands.entity(panel).add_child(sw_ent);

        // Two switch LED dots (power & wiper state)
        let led_mesh = meshes.add(Sphere::new(0.0031).mesh().ico(1).unwrap());
        let power_led_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.25, 0.95, 0.20),
            emissive: LinearRgba::rgb(0.27, 2.28, 0.19),
            unlit: false,
            ..default()
        });
        let wiper_led_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.25, 0.95, 0.20),
            emissive: LinearRgba::rgb(0.27, 2.28, 0.19),
            unlit: false,
            ..default()
        });
        rig.wiper_led_mat = Some(wiper_led_mat.clone());
        let l1 = commands
            .spawn((Mesh3d(led_mesh.clone()), MeshMaterial3d(power_led_mat), Transform::from_xyz(0.016, 0.053, 0.165), CarBodyMesh))
            .id();
        let l2 = commands
            .spawn((Mesh3d(led_mesh), MeshMaterial3d(wiper_led_mat), Transform::from_xyz(0.0155, -0.0065, 0.171), CarBodyMesh))
            .id();
        commands.entity(panel).add_children(&[l1, l2]);
    }

    // Instrument cluster pod + live LCD + 12 shift LEDs
    if let Some((pod, _, _, _, _)) = mount_cabin_glb(
        &mut commands,
        &gltf_meshes,
        &gltf_mats,
        &mut meshes,
        &mut materials,
        &mut images,
        &mut normal_cache,
        &ao_map,
        cabin_root,
        g_pod,
        "display-housing",
        Vec3::new(-0.409, 0.861, -0.512),
        Vec3::new(0.226, 0.248, 0.18),
        WHEEL_TILT,
        -PI * 0.5,
        (-0.31, 0.36, 0.49, 0.85),
        false,
    ) {
        let lcd_handle = images.add(create_cluster_image());
        rig.cluster_img = Some(lcd_handle.clone());
        let lcd_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.02, 0.035, 0.05),
            emissive: LinearRgba::rgb(2.22, 2.22, 2.22),
            emissive_texture: Some(lcd_handle),
            perceptual_roughness: 0.24,
            metallic: 0.06,
            ..default()
        });
        let lcd_ent = commands
            .spawn((
                Name::new("Live instrument glass"),
                Mesh3d(meshes.add(Rectangle::new(0.795, 0.243))),
                MeshMaterial3d(lcd_mat),
                Transform::from_xyz(0.0, 0.0385, 0.158),
                CarBodyMesh,
            ))
            .id();
        commands.entity(pod).add_child(lcd_ent);

        // 12 discrete shift LEDs (6 green, 3 amber, 3 red)
        let led_quad = meshes.add(Circle::new(0.023));
        let strip_w = 0.766f32;
        for i in 0..12 {
            let mat = materials.add(StandardMaterial {
                base_color: Color::srgb(0.04, 0.05, 0.06),
                emissive: LinearRgba::BLACK,
                perceptual_roughness: 0.25,
                unlit: false,
                ..default()
            });
            rig.shift_led_mats.push(mat.clone());
            let lx = 0.002 + ((i as f32 + 0.5) / 12.0 - 0.5) * strip_w;
            let le = commands
                .spawn((
                    Mesh3d(led_quad.clone()),
                    MeshMaterial3d(mat),
                    Transform::from_xyz(lx, 0.207, 0.184),
                    CarBodyMesh,
                ))
                .id();
            commands.entity(pod).add_child(le);
        }
    }

    // Steering shaft & wheel rim pivot
    let shaft = commands
        .spawn((
            Name::new("Steering shaft"),
            Transform::from_translation(HUB_POS).with_rotation(Quat::from_rotation_x(WHEEL_TILT)),
            Visibility::default(),
        ))
        .id();
    commands.entity(cabin_root).add_child(shaft);
    let rim = commands
        .spawn((Name::new("Steering rim pivot"), Transform::default(), Visibility::default()))
        .id();
    commands.entity(shaft).add_child(rim);
    rig.steering_rim = Some(rim);
    let _ = mount_cabin_glb(
        &mut commands,
        &gltf_meshes,
        &gltf_mats,
        &mut meshes,
        &mut materials,
        &mut images,
        &mut normal_cache,
        &ao_map,
        rim,
        g_wheel,
        "steering-wheel",
        Vec3::new(0.0, 0.0, -0.215 * 0.242),
        Vec3::new(0.378, 0.378, 0.242),
        0.0,
        -PI * 0.5,
        (-0.31, 0.36, 0.28, 0.54),
        false,
    );

    // -----------------------------------------------------------------------
    // 4. Driver, Helmet, Gloves, and 6-point Harness
    // -----------------------------------------------------------------------
    let driver_root = commands
        .spawn((Name::new("Driver"), Transform::default(), Visibility::default()))
        .id();
    commands.entity(cabin_root).add_child(driver_root);
    rig.driver_root = Some(driver_root);

    build_restraints().spawn(
        &mut commands,
        driver_root,
        &mut meshes,
        &studio_finishes,
        "Six-point harness and headset lead",
        false,
    );

    let init_elbows = if let Some((mut suit_mesh, gm)) = extract_first_prim(g_driver, &gltf_meshes, &gltf_mats, &meshes) {
        tailor_suit_mesh(&mut suit_mesh);
        let elbows = if let Some(skin) = DriverSkin::from_glb_and_tailored_mesh(&suit_mesh) {
            let (hands, _) = driver_hand_targets(0.0, 0.0);
            let e = skin.apply_pose(&mut suit_mesh, hands[0], hands[1], 0.0, 0.0, 0.0, 0.0, 0.0);
            rig.driver_skin = Some(skin);
            e
        } else {
            [Vec3::new(-0.52, 0.72, 0.02), Vec3::new(-0.16, 0.72, 0.02)]
        };
        let mut suit_std = standard_from_gltf(gm.as_ref(), 0.33, 1.0, 0.70, true, &mut images, &mut normal_cache);
        suit_std.base_color = Color::srgb(0.76, 0.78, 0.80);
        let suit_mat = materials.add(suit_std);
        let suit_mh = meshes.add(suit_mesh);
        rig.driver_mesh = Some(suit_mh.clone());
        let suit_ent = commands
            .spawn((
                Name::new("Driver racing suit"),
                Mesh3d(suit_mh),
                MeshMaterial3d(suit_mat),
                Transform::from_xyz(-0.344, -0.408, 0.191).with_rotation(Quat::from_rotation_y(PI * 0.5)),
                CarBodyMesh,
            ))
            .id();
        commands.entity(driver_root).add_child(suit_ent);
        elbows
    } else {
        [Vec3::new(-0.52, 0.72, 0.02), Vec3::new(-0.16, 0.72, 0.02)]
    };

    // Exact seated head pivot from driver.ts:192 + helmet mount from driver-gear.ts:68
    let head_pivot = commands
        .spawn((
            Name::new("Driver head pivot"),
            Transform::from_xyz(-0.344, 1.077, 0.291),
            Visibility::default(),
        ))
        .id();
    commands.entity(driver_root).add_child(head_pivot);
    rig.driver_bones.head = Some(head_pivot);
    if let Some((mut h_mesh, gm)) = extract_first_prim(g_helmet, &gltf_meshes, &gltf_mats, &meshes) {
        shape_helmet_mesh(&mut h_mesh);
        apply_ao_to_mesh(&mut h_mesh, None, [0.95, 0.94, 0.91], Some((-0.24, 0.31, 0.44, 0.68)));
        // Exact driver-gear.ts:81 values so helmet.glb's ORM keeps visor dark/mirror-glossy and shell matte ivory
        let mut h_std = standard_from_gltf(gm.as_ref(), 0.59, 0.81, 0.51, false, &mut images, &mut normal_cache);
        h_std.base_color = Color::srgb_u8(0xe6, 0xe4, 0xdc);
        let paint_tex = h_std.base_color_texture.clone();
        let h_mat = materials.add(h_std);
        let h_mh = meshes.add(h_mesh);
        let he = commands
            .spawn((
                Name::new("Ivory helmet"),
                Mesh3d(h_mh.clone()),
                MeshMaterial3d(h_mat),
                Transform::from_xyz(-0.004, 0.134, 0.024)
                    .with_scale(Vec3::new(0.350, 0.334, 0.372)),
                CarBodyMesh,
            ))
            .id();
        // Additive visor reflection overlay (exact driver-gear.ts:86-98 sky/forest/mullion reflection).
        // Intentionally NOT tagged CarBodyMesh so pass overrides never swap it to clay/normal/wireframe.
        if let Some(tex) = paint_tex {
            let vm_h = visor_mats.add(HelmetVisorMaterial {
                uniforms: HelmetVisorUniform {
                    studio: 0.0,
                    _pad0: 0.0,
                    _pad1: 0.0,
                    _pad2: 0.0,
                },
                paint_tex: Some(tex),
            });
            let ve = commands
                .spawn((
                    Name::new("Helmet visor reflection"),
                    Mesh3d(h_mh),
                    MeshMaterial3d(vm_h.clone()),
                    Transform::default(),
                    Visibility::default(),
                ))
                .id();
            commands.entity(he).add_child(ve);
            rig.visor_overlay = Some(ve);
            rig.visor_mat = Some(vm_h);
        }
        // Dark ribbed Nomex neck gaiter bridging the suit collar cleanly up inside the helmet rim
        let gaiter_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(0.08, 0.10, 0.12),
            perceptual_roughness: 0.94,
            metallic: 0.04,
            ..default()
        });
        let gaiter = commands
            .spawn((
                Name::new("Nomex neck seal"),
                Mesh3d(meshes.add(Cylinder::new(0.064, 0.145))),
                MeshMaterial3d(gaiter_mat),
                Transform::from_xyz(-0.348, 1.052, 0.282)
                    .with_rotation(Quat::from_rotation_x(0.36)),
                CarBodyMesh,
            ))
            .id();
        commands.entity(driver_root).add_child(gaiter);
        commands.entity(head_pivot).add_child(he);
    }

    // Mounted reshaped left/right suede gloves with live cuff aim toward elbows (driver-gear.ts:166)
    if let Some((g_mesh_src, gm)) = extract_first_prim(g_glove, &gltf_meshes, &gltf_mats, &meshes) {
        let mut g_mat = standard_from_gltf(gm.as_ref(), 0.36, 0.92, 0.68, false, &mut images, &mut normal_cache);
        g_mat.base_color = Color::linear_rgb(1.42, 1.18, 0.90);
        let g_mat_h = materials.add(g_mat);
        let (init_hands, init_grips) = driver_hand_targets(0.0, 0.0);
        for (idx, (side, label)) in [(-1.0f32, "Left glove"), (1.0f32, "Right glove")].into_iter().enumerate() {
            let (mut gl_mesh, cuff_skin) = shape_glove_mesh(&g_mesh_src, side);
            cuff_skin.apply_cuff(&mut gl_mesh, init_grips[idx], init_hands[idx], init_elbows[idx]);
            let gl_mh = meshes.add(gl_mesh);
            rig.glove_skins.push((gl_mh.clone(), cuff_skin));
            let gp = commands
                .spawn((
                    Name::new(label),
                    Mesh3d(gl_mh),
                    MeshMaterial3d(g_mat_h.clone()),
                    Transform::from_translation(init_hands[idx]).with_rotation(init_grips[idx]),
                    CarBodyMesh,
                ))
                .id();
            commands.entity(driver_root).add_child(gp);
            if side < 0.0 {
                rig.driver_bones.left_hand = Some(gp);
            } else {
                rig.driver_bones.right_hand = Some(gp);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. Exposed Studio Mechanical Chassis + Struts + Load Bed (Orbit & Beat 5)
    // -----------------------------------------------------------------------
    let studio_root = commands
        .spawn((
            Name::new("27 • exposed mechanical assembly"),
            Transform::default(),
            Visibility::Hidden,
        ))
        .id();
    commands.entity(body_root).add_child(studio_root);
    rig.studio_root = Some(studio_root);

    build_subframe().spawn(
        &mut commands,
        studio_root,
        &mut meshes,
        &studio_finishes,
        "27 • front and rear cradles, engine, rack and running services",
        true,
    );

    for i in 0..3 {
        let x = -0.492 + 0.13 * i as f32;
        let pp = commands
            .spawn((
                Name::new(["Left foot pedal", "Centre pedal", "Throttle pedal"][i]),
                Transform::from_xyz(x, 0.418, -0.708),
                Visibility::default(),
            ))
            .id();
        commands.entity(studio_root).add_child(pp);
        build_pedal(i).spawn(&mut commands, pp, &mut meshes, &studio_finishes, "Pedal", true);
        rig.pedals[i] = Some(pp);
    }

    // Strut templates
    let foot_sec = build_damper_foot();
    let head_sec = build_damper_head();
    let leg_sec = build_upright();
    let disc_sec = build_rotor();
    let shaft_sec = build_half_shaft();
    let arm_sec = build_link(false);
    let tie_sec = build_link(true);
    let feed_sec = build_brake_hose();
    let (coil_template, coil_base_pos, coil_rise) = build_coil_mesh();
    rig.coil_base_pos = coil_base_pos;
    rig.coil_rise = coil_rise;
    let piston_mesh_h = meshes.add(Cylinder::new(0.016, 1.0));
    let front_coil_mat = materials.add(StandardMaterial {
        base_color: Color::srgb_u8(0xe8, 0xa8, 0x45),
        metallic: 0.18,
        perceptual_roughness: 0.30,
        emissive: LinearRgba::rgb(0.18, 0.11, 0.02),
        ..default()
    });
    let rear_coil_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.009, 0.556, 0.454),
        metallic: 0.15,
        perceptual_roughness: 0.321,
        emissive: LinearRgba::rgb(0.001, 0.08, 0.065),
        ..default()
    });

    let gwheel_pair = extract_first_prim(g_gwheel, &gltf_meshes, &gltf_mats, &meshes).map(|(mut m, gm)| {
        strip_gravel_wheel_cap(&mut m);
        let mh = meshes.add(m);
        let mat = materials.add(standard_from_gltf(gm.as_ref(), 0.54, 0.58, 0.8, true, &mut images, &mut normal_cache));
        (mh, mat)
    });

    for (s, front) in [(-1.0f32, true), (1.0, true), (-1.0, false), (1.0, false)] {
        let z = if front { -1.22 } else { 1.22 };
        let hub = commands
            .spawn((
                Name::new(format!("{} {}", if front { "Front" } else { "Rear" }, if s > 0.0 { "right" } else { "left" })),
                Transform::from_xyz(s * 0.74, 0.314, z),
                Visibility::default(),
            ))
            .id();
        commands.entity(studio_root).add_child(hub);

        let leg_holder = commands
            .spawn((Transform::from_scale(Vec3::new(s, 1.0, 1.0)), Visibility::default()))
            .id();
        commands.entity(hub).add_child(leg_holder);
        build_upright_copy(&leg_sec, &mut commands, leg_holder, &mut meshes, &studio_finishes);

        let spin = commands
            .spawn((Transform::default(), Visibility::default()))
            .id();
        commands.entity(hub).add_child(spin);
        let disc_holder = commands
            .spawn((Transform::from_scale(Vec3::new(s, 1.0, 1.0)), Visibility::default()))
            .id();
        commands.entity(spin).add_child(disc_holder);
        build_upright_copy(&disc_sec, &mut commands, disc_holder, &mut meshes, &studio_finishes);

        if let Some((ref mh, ref mat)) = gwheel_pair {
            let gw = commands
                .spawn((
                    Name::new("27 • gravel wheel and tread"),
                    Mesh3d(mh.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::from_rotation(Quat::from_rotation_y(if s < 0.0 { PI } else { 0.0 }))
                        .with_scale(Vec3::splat(0.628 / 0.99951)),
                    CarChassisMesh,
                ))
                .id();
            commands.entity(spin).add_child(gw);
        }

        let shock = commands
            .spawn((Transform::default(), Visibility::default()))
            .id();
        commands.entity(studio_root).add_child(shock);
        build_upright_copy(&foot_sec, &mut commands, shock, &mut meshes, &studio_finishes);
        let cap = commands
            .spawn((Transform::default(), Visibility::default()))
            .id();
        commands.entity(shock).add_child(cap);
        build_upright_copy(&head_sec, &mut commands, cap, &mut meshes, &studio_finishes);

        let rod = commands
            .spawn((
                Mesh3d(piston_mesh_h.clone()),
                MeshMaterial3d(studio_finishes[&FinishId::Nickel].clone()),
                Transform::default(),
                CarChassisMesh,
            ))
            .id();
        commands.entity(shock).add_child(rod);

        let corner_coil_mh = meshes.add(coil_template.clone());
        let _coil = commands
            .spawn((
                Mesh3d(corner_coil_mh.clone()),
                MeshMaterial3d(if front { front_coil_mat.clone() } else { rear_coil_mat.clone() }),
                Transform::from_xyz(0.0, LOWER_SEAT + SEAT_GAP, 0.0),
                CarChassisMesh,
            ))
            .id();
        commands.entity(shock).add_child(_coil);

        let mut links = Vec::new();
        let mut add_link = |sec: &Sections, anchor: Vec3, eye: Vec3| {
            let le = commands
                .spawn((Transform::from_translation(anchor), Visibility::default()))
                .id();
            commands.entity(studio_root).add_child(le);
            build_upright_copy(sec, &mut commands, le, &mut meshes, &studio_finishes);
            links.push(StrutLink { entity: le, anchor, eye });
        };
        add_link(&shaft_sec, Vec3::new(0.251 * s, 0.302, z), Vec3::new(-0.147 * s, 0.0, 0.0));
        for sign in [-1.0f32, 1.0] {
            add_link(&arm_sec, Vec3::new(0.392 * s, 0.228, z + sign * 0.204), Vec3::new(-0.119 * s, -0.096, 0.0));
        }
        if front {
            add_link(&tie_sec, Vec3::new(0.287 * s, 0.266, -0.961), Vec3::new(-0.157 * s, -0.039, 0.101));
        }
        add_link(&feed_sec, Vec3::from_array(line_port_pos(s, front)), Vec3::new(-0.129 * s, 0.034, 0.148));

        rig.corners.push(StrutCorner {
            hub,
            spin,
            shock,
            cap,
            rod,
            coil_mesh: corner_coil_mh,
            last_coil_h: 0.24,
            foot: Vec3::new(-s * 0.158, 0.076, 0.0),
            top: Vec3::from_array(tower_pos(s, front)),
            links,
            side: s,
            front,
        });
    }

    // Load bed (guide rollers, contact strips, pressure patches, floor, cyclorama)
    let bed = commands
        .spawn((Name::new("27 • studio load bed"), Transform::default(), Visibility::default()))
        .id();
    commands.entity(studio_root).add_child(bed);
    rig.load_bed = Some(bed);
    build_load_bed_drums().spawn(&mut commands, bed, &mut meshes, &studio_finishes, "Load bed rollers", true);
    // Spinning guide-roller sleeves (radius 0.054m, load-bed.ts:48) driven by platen_travel / state.s
    let roller_mesh = meshes.add(Cylinder::new(0.054, 0.114));
    let roller_mat_steel = studio_finishes[&FinishId::SubSteel].clone();
    let roller_mat_rubber = studio_finishes[&FinishId::SubRubber].clone();
    for s in [-1.0f32, 1.0] {
        let x = 0.74 * s;
        for i in -5i32..=5 {
            let z = i as f32 * 1.22 / 3.0;
            for j in [-1.0f32, 1.0] {
                let re = commands
                    .spawn((
                        Mesh3d(roller_mesh.clone()),
                        MeshMaterial3d(if i.abs() == 3 { roller_mat_rubber.clone() } else { roller_mat_steel.clone() }),
                        Transform::from_xyz(x + j * 0.131, -0.11, z)
                            .with_rotation(Quat::from_rotation_z(PI * 0.5)),
                        CarChassisMesh,
                    ))
                    .id();
                commands.entity(bed).add_child(re);
                rig.load_bed_rollers.push(re);
            }
        }
    }
    build_load_bed_tracks().spawn(&mut commands, bed, &mut meshes, &studio_finishes, "Load bed contact strips", true);

    // Soft radial glow texture for tyre contact pressure patches (matches load-bed.ts)
    let glow_size = 64usize;
    let mut glow_bytes = vec![0u8; glow_size * glow_size * 4];
    for y in 0..glow_size {
        for x in 0..glow_size {
            let ux = (x as f32 + 0.5) / glow_size as f32 * 2.0 - 1.0;
            let uy = (y as f32 + 0.5) / glow_size as f32 * 2.0 - 1.0;
            let d = (ux * ux * 1.35 + uy * uy).sqrt();
            let a = 1.0 - ((d - 0.15) / 0.85).clamp(0.0, 1.0);
            let alpha = (a * a * (3.0 - 2.0 * a) * 235.0).round() as u8;
            let k = (y * glow_size + x) * 4;
            glow_bytes[k] = 255;
            glow_bytes[k + 1] = 255;
            glow_bytes[k + 2] = 255;
            glow_bytes[k + 3] = alpha;
        }
    }
    let glow_tex = images.add(Image::new(
        Extent3d {
            width: glow_size as u32,
            height: glow_size as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        glow_bytes,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));

    let patch_mesh = meshes.add(Plane3d::default().mesh().size(0.32, 0.42));
    for (i, (sx, sz)) in [(-0.74f32, -1.22f32), (0.74, -1.22), (-0.74, 1.22), (0.74, 1.22)].into_iter().enumerate() {
        let front = i < 2;
        let col = if front {
            Color::srgb(1.0, 0.44, 0.08)
        } else {
            Color::srgb(0.06, 0.80, 0.72)
        };
        let pm = materials.add(StandardMaterial {
            base_color: col,
            base_color_texture: Some(glow_tex.clone()),
            emissive: if front {
                LinearRgba::rgb(2.4, 0.78, 0.04)
            } else {
                LinearRgba::rgb(0.04, 1.85, 1.65)
            },
            emissive_texture: Some(glow_tex.clone()),
            alpha_mode: AlphaMode::Blend,
            unlit: false,
            ..default()
        });
        let pe = commands
            .spawn((
                Mesh3d(patch_mesh.clone()),
                MeshMaterial3d(pm.clone()),
                Transform::from_xyz(sx, 0.004, sz),
                CarChassisMesh,
            ))
            .id();
        commands.entity(bed).add_child(pe);
        rig.pressure_patches.push(pe);
        rig.pressure_mats.push(pm);
    }

    // Exact `load-bed.ts:108-126` studio floor & rail shadows (linear sRGB: ambient=0x152029 + diffuse=(0.026,0.035,0.043))
    let fall = |a: f32, b: f32, v: f32| {
        let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    };
    let srgb_to_lin = |c: u8| {
        let s = c as f32 / 255.0;
        if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    let lin_to_srgb_u8 = |l: f32| {
        let l = l.clamp(0.0, 1.0);
        let s = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0).round() as u8
    };
    let amb = [srgb_to_lin(0x15), srgb_to_lin(0x20), srgb_to_lin(0x29)];
    let top_c = [srgb_to_lin(0x09), srgb_to_lin(0x12), srgb_to_lin(0x1b)];
    let fsize = 256usize;
    let mut fbytes = vec![0u8; fsize * fsize * 4];
    for y in 0..fsize {
        for x in 0..fsize {
            let ux = ((x as f32 + 0.5) / fsize as f32 * 2.0 - 1.0) * 30.0;
            let uz = ((y as f32 + 0.5) / fsize as f32 * 2.0 - 1.0) * 30.0;
            let ax = ux.abs();
            let az = uz.abs();
            let around = ux.hypot(uz);
            let frame = fall(0.4, 1.94, ax) * fall(1.14, 2.87, az);
            let rail = fall(0.254, 0.485, (ax - 0.74).abs()) * fall(2.17, 2.47, az);
            let diff = fall(1.7, 7.2, around);
            let dark = (1.0 - frame * 0.67) * (1.0 - rail * 0.84);
            let k = (y * fsize + x) * 4;
            fbytes[k] = lin_to_srgb_u8((amb[0] + 0.026 * diff) * dark);
            fbytes[k + 1] = lin_to_srgb_u8((amb[1] + 0.035 * diff) * dark);
            fbytes[k + 2] = lin_to_srgb_u8((amb[2] + 0.043 * diff) * dark);
            fbytes[k + 3] = 255;
        }
    }
    let floor_tex = images.add(Image::new(
        Extent3d { width: fsize as u32, height: fsize as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        fbytes,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));
    let floor_mat = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(floor_tex),
        unlit: true,
        ..default()
    });
    let floor_ent = commands
        .spawn((
            Name::new("Inspection floor"),
            Mesh3d(meshes.add(Plane3d::default().mesh().size(60.0, 60.0))),
            MeshMaterial3d(floor_mat),
            Transform::from_xyz(0.0, STUDIO_PIT_Y, 0.0),
            CarChassisMesh,
        ))
        .id();
    commands.entity(bed).add_child(floor_ent);
    rig.load_bed_floor = Some(floor_ent);

    // Exact `load-bed.ts:121-125` cyclorama (`mix(0x09121b, 0x152029, fall(-0.08, 4.65, world_y))`)
    let csize = 128usize;
    let mut cbytes = vec![0u8; csize * 4];
    for y in 0..csize {
        let v = y as f32 / (csize - 1) as f32; // 0 = top (y=+17.5), 1 = bottom (y=-1.5)
        let world_y = 17.5 - 19.0 * v;
        let low = fall(-0.08, 4.65, world_y);
        let k = y * 4;
        cbytes[k] = lin_to_srgb_u8(top_c[0] + (amb[0] - top_c[0]) * low);
        cbytes[k + 1] = lin_to_srgb_u8(top_c[1] + (amb[1] - top_c[1]) * low);
        cbytes[k + 2] = lin_to_srgb_u8(top_c[2] + (amb[2] - top_c[2]) * low);
        cbytes[k + 3] = 255;
    }
    let cyclo_tex = images.add(Image::new(
        Extent3d { width: 1, height: csize as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        cbytes,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));
    let cyclo_mat = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(cyclo_tex),
        unlit: true,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    let cyclo_ent = commands
        .spawn((
            Name::new("Studio cyclorama"),
            Mesh3d(meshes.add(Cylinder::new(17.0, 19.0))),
            MeshMaterial3d(cyclo_mat),
            Transform::from_xyz(0.0, 8.0, 0.0),
            CarChassisMesh,
        ))
        .id();
    commands.entity(bed).add_child(cyclo_ent);

    info!("Car 27 assets assembled (body + cabin + cluster + driver + studio chassis)");
    let _ = (handles.horizon.clone(), rig.driver_bones.left_arm, rig.driver_bones.right_arm);
}

/// Clones buckets from a template `Sections` onto a parent entity (avoids duplicating code).
fn build_upright_copy(
    src: &Sections,
    commands: &mut Commands,
    parent: Entity,
    meshes: &mut Assets<Mesh>,
    mats: &HashMap<FinishId, Handle<StandardMaterial>>,
) {
    for (&fid, bucket) in &src.buckets {
        if bucket.idx.is_empty() {
            continue;
        }
        let child = commands
            .spawn((
                Mesh3d(meshes.add(bucket.to_mesh())),
                MeshMaterial3d(mats[&fid].clone()),
                Transform::default(),
                CarChassisMesh,
            ))
            .id();
        commands.entity(parent).add_child(child);
    }
}

// ---------------------------------------------------------------------------
// Per-frame animation system driven by CarState, CameraView, ReplayPass
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn update_car_system(
    mode: Res<State<GameMode>>,
    parent_menu: Res<ParentMenu>,
    camera: Res<CameraView>,
    pass: Res<ReplayPass>,
    state: Res<CarState>,
    ov: Res<CarViewOverride>,
    film_ov: Option<Res<crate::post_and_passes::FilmRenderOverride>>,
    mut rig: ResMut<CarRig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut visor_mats: ResMut<Assets<HelmetVisorMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut transforms: Query<&mut Transform>,
    mut vis: Query<&mut Visibility>,
) {
    let orbit = ov
        .force_studio_orbit
        .unwrap_or(*mode.get() == GameMode::Replay && *pass == ReplayPass::Orbit);
    let in_title_menu = matches!(*mode.get(), GameMode::Title | GameMode::Loading)
        || (matches!(*mode.get(), GameMode::Settings | GameMode::Controls) && *parent_menu == ParentMenu::Title);
    let exterior_shot = ov.force_exterior.unwrap_or(in_title_menu || *camera == CameraView::Chase);
    // Per cabin.ts:95: hide cabin/cage/dash/driver in Bonnet AND exterior shots (Title/Settings/Controls/Chase)!
    let show_cabin = (!exterior_shot && *camera == CameraView::Onboard) || orbit;

    // 1. Vehicle world transform (exact view.ts::frame convention)
    if let Ok(mut tf) = transforms.get_mut(rig.body_root) {
        if orbit {
            tf.translation = Vec3::ZERO;
            tf.rotation = Quat::from_euler(EulerRot::YXZ, 0.0, state.pitch as f32, state.roll as f32);
        } else {
            tf.translation = Vec3::new(state.x as f32, state.y as f32, state.z as f32);
            tf.rotation = Quat::from_euler(
                EulerRot::YXZ,
                -state.yaw as f32,
                state.pitch as f32,
                state.roll as f32,
            );
        }
    }

    // 2. Visibility switching per CameraView & ReplayPass::Orbit
    let set_vis = |vis: &mut Query<&mut Visibility>, ent: Option<Entity>, show: bool| {
        if let Some(e) = ent
            && let Ok(mut v) = vis.get_mut(e)
        {
            *v = if show { Visibility::Inherited } else { Visibility::Hidden };
        }
    };
    set_vis(&mut vis, rig.studio_root, orbit);
    set_vis(&mut vis, rig.exterior_full, !orbit && exterior_shot);
    set_vis(&mut vis, rig.bonnet, !orbit && !exterior_shot);
    set_vis(&mut vis, rig.cabin_root, show_cabin);
    set_vis(&mut vis, rig.cabin_lining, show_cabin && !orbit);
    let in_film_aov = film_ov
        .as_ref()
        .is_some_and(|f| f.aov_mode != crate::post_and_passes::FilmAovMode::None);
    let show_visor = show_cabin
        && !orbit
        && !exterior_shot
        && !in_film_aov
        && !matches!(*pass, ReplayPass::Clay | ReplayPass::Wireframe | ReplayPass::Normals);
    set_vis(&mut vis, rig.visor_overlay, show_visor);
    if let Some(ref vm_h) = rig.visor_mat
        && let Some(mut vm) = visor_mats.get_mut(vm_h)
    {
        vm.uniforms.studio = if orbit { 1.0 } else { 0.0 };
    }
    // `src/windscreen.rs::WiperBladeAssembly` owns the live animated exterior wiper blade;
    // keep the duplicate procedural arm hidden so there is only one blade on screen.
    set_vis(&mut vis, rig.wiper_arm, false);

    // 3. Exterior wiper arm sweep (`state.wiper_angle`)
    if let Some(wa) = rig.wiper_arm
        && let Ok(mut tf) = transforms.get_mut(wa)
    {
        tf.rotation = Quat::from_rotation_z(-(state.wiper_angle as f32) + PI * 0.5);
    }

    // 4. Exterior wheel suspension / steer / spin + lamps
    if !orbit && exterior_shot {
        for (i, ew) in rig.ext_wheels.iter().enumerate() {
            if let Ok(mut tf) = transforms.get_mut(ew.entity) {
                let w = state.wheels[i];
                tf.translation.y = ew.ride_y + (w.spring as f32) / BODY_SCALE;
                tf.rotation = Quat::from_euler(
                    EulerRot::YXZ,
                    (-w.steer as f32).clamp(-0.40, 0.40),
                    w.spin as f32,
                    0.0,
                );
            }
        }
        let head_gain = 0.97 + 0.038 * ((state.rpm as f32 - 1050.0) / 660.0).clamp(0.0, 1.0);
        let tail_gain = 0.65 + (state.brake as f32).max(if state.handbrake { 1.0 } else { 0.0 }) * 1.45;
        let rev_gain = if state.gear < 0 { 2.2 } else { 0.0 };
        if let Some(h) = &rig.headlight_mat
            && let Some(mut m) = materials.get_mut(h)
        {
            m.emissive = LinearRgba::rgb(4.2 * head_gain, 3.6 * head_gain, 2.7 * head_gain);
        }
        if let Some(h) = &rig.taillight_mat
            && let Some(mut m) = materials.get_mut(h)
        {
            // Calibrated to ref_captures/racing_chase.png exact (171, 83, 79) red-orange without AgX salmon wash
            m.emissive = LinearRgba::rgb(0.62 * tail_gain, 0.003 * tail_gain, 0.001 * tail_gain);
        }
        if let Some(h) = &rig.reverse_mat
            && let Some(mut m) = materials.get_mut(h)
        {
            let rev_a = if rev_gain > 0.0 { 1.0 } else { 0.0 };
            m.base_color = Color::srgba(0.72, 0.70, 0.67, rev_a);
            m.emissive = LinearRgba::rgb(rev_gain, 0.93 * rev_gain, 0.87 * rev_gain);
        }
    }

    // 5. Live digital cluster LCD + 12 shift LEDs
    let lit = ((1.0 + ((state.rpm - 6110.0) / 112.0).floor()).clamp(0.0, 12.0)) as usize;
    for (i, mh) in rig.shift_led_mats.iter().enumerate() {
        if let Some(mut m) = materials.get_mut(mh) {
            if i < lit {
                if i < 6 {
                    m.base_color = Color::srgb(0.32, 0.95, 0.18);
                    m.emissive = LinearRgba::rgb(0.48, 2.6, 0.225);
                } else if i < 9 {
                    m.base_color = Color::srgb(1.0, 0.58, 0.08);
                    m.emissive = LinearRgba::rgb(3.7, 1.32, 0.062);
                } else {
                    m.base_color = Color::srgb(1.0, 0.12, 0.08);
                    m.emissive = LinearRgba::rgb(2.55, 0.046, 0.022);
                }
            } else {
                m.base_color = Color::srgb(0.04, 0.05, 0.06);
                m.emissive = LinearRgba::BLACK;
            }
        }
    }
    let water = state.water_temp.round() as i32;
    let oil = state.oil_temp.round() as i32;
    let lcd_key = water * 10000 + oil * 10 + state.gear;
    if lcd_key != rig.cluster_last_key
        && let Some(img_h) = &rig.cluster_img
        && let Some(mut img) = images.get_mut(img_h)
    {
        rig.cluster_last_key = lcd_key;
        img.data = Some(rasterize_cluster_lcd(state.gear, water, oil));
    }

    // 6. Cabin controls (steering wheel, handbrake, wiper stalk, wiper LED, driver head & hands)
    if show_cabin {
        let steering = -11.7 * state.steer as f32;
        if let Some(rim) = rig.steering_rim
            && let Ok(mut tf) = transforms.get_mut(rim)
        {
            tf.rotation = Quat::from_rotation_z(steering);
        }
        if let Some(hb) = rig.handbrake
            && let Ok(mut tf) = transforms.get_mut(hb)
        {
            tf.rotation = Quat::from_rotation_x(if state.handbrake { 0.37 } else { 0.0 });
        }
        let w_mode = state.wiper as i32;
        if w_mode != rig.last_wiper_mode {
            rig.last_wiper_mode = w_mode;
        if let Some(h) = &rig.wiper_led_mat
                && let Some(mut m) = materials.get_mut(h)
            {
                match w_mode {
                    0 => {
                        m.base_color = Color::srgb(0.02, 0.05, 0.02);
                        m.emissive = LinearRgba::rgb(0.003, 0.011, 0.005);
                    }
                    1 => {
                        m.base_color = Color::srgb(0.25, 0.95, 0.20);
                        m.emissive = LinearRgba::rgb(0.27, 2.28, 0.19);
                    }
                    _ => {
                        m.base_color = Color::srgb(0.25, 1.0, 0.65);
                        m.emissive = LinearRgba::rgb(0.26, 2.81, 1.56);
                    }
                }
            }
            if let Some(dmh) = &rig.dash_mesh
                && let Some(mut mesh) = meshes.get_mut(dmh)
                && !rig.wiper_tips.is_empty()
            {
                let angle = (w_mode - 2) as f32 * 0.718;
                if let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
                    for tip in &rig.wiper_tips {
                        let (s, c) = (angle * tip.w).sin_cos();
                        pos[tip.i][0] = 0.177 + tip.x * c - tip.y * s;
                        pos[tip.i][1] = -0.019 + tip.x * s + tip.y * c;
                    }
                }
                if let Some(VertexAttributeValues::Float32x3(norm)) = mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL) {
                    for tip in &rig.wiper_tips {
                        let (s, c) = (angle * tip.w).sin_cos();
                        norm[tip.i][0] = tip.nx * c - tip.ny * s;
                        norm[tip.i][1] = tip.nx * s + tip.ny * c;
                    }
                }
            }
        }

        // Driver shuffle regrip + head look & braking lean
        let dt = state.time - rig.last_sim_time;
        if dt < 0.0 || dt > 0.25 {
            rig.shift_changed_at = -10.0;
            rig.regrip = 0.0;
        } else if dt > 0.0 {
            if rig.last_gear != 0 && rig.last_gear != state.gear {
                rig.shift_changed_at = state.time;
            }
            let spd = ((steering - rig.last_steering).abs() as f64 / dt) as f32;
            let t = ((spd - 0.45) / (3.1 - 0.45)).clamp(0.0, 1.0);
            let release = t * t * (3.0 - 2.0 * t);
            let tau = if release > rig.regrip { 0.021 } else { 0.066 };
            rig.regrip += (release - rig.regrip) * (1.0 - (-(dt as f32) / tau).exp());
        }
        rig.last_steering = steering;
        rig.last_gear = state.gear;
        rig.last_sim_time = state.time;

        let kick = (-14.0 * (state.time - rig.shift_changed_at)).exp() as f32
            * (27.0 * (state.time - rig.shift_changed_at)).sin() as f32;
        let roll = (state.roll as f32).clamp(-0.12, 0.12);
        let load = (state.load as f32 - 1.0).clamp(-1.0, 1.4);
        let look = (state.steer as f32 * 1.2 + state.yaw_rate as f32 * 0.39).clamp(-1.0, 1.0);
        let braking = state.brake as f32 + 0.35 * kick;

        if let Some(he) = rig.driver_bones.head
            && let Ok(mut tf) = transforms.get_mut(he)
        {
            // Exact driver.ts:189-195 Spine02 turn -> neck.point -> head_pivot
            let spine_pos = Vec3::new(-0.344, 0.642, 0.218);
            let neck_off = Vec3::new(0.0, 0.350, 0.037);
            let r_spine = Quat::from_euler(EulerRot::XYZ, -0.024 * braking, -0.032 * look, -0.28 * roll);
            let neck_p = spine_pos + r_spine * neck_off;
            tf.translation = neck_p
                + Vec3::new(
                    0.005 * look + 0.14 * roll,
                    0.085 - load * 0.015,
                    0.036 - 0.006 * braking,
                );
            tf.rotation = Quat::from_euler(
                EulerRot::YXZ,
                -0.122 * look - 0.014 * (state.s as f32 * 0.31).sin(),
                -0.014 - 0.043 * braking + 0.008 * (0.57 * state.s as f32).sin(),
                -0.56 * roll,
            );
        }

        // Gloved hands & live parallel-transported CPU-skinned driver arms (1.655 rad film shuffle)
        let (hands, grips) = driver_hand_targets(steering, rig.regrip);
        for (idx, ent_opt) in [rig.driver_bones.left_hand, rig.driver_bones.right_hand]
            .into_iter()
            .enumerate()
        {
            if let Some(he) = ent_opt
                && let Ok(mut tf) = transforms.get_mut(he)
            {
                tf.translation = hands[idx];
                tf.rotation = grips[idx];
            }
        }
        let prev = rig.last_skinned_state;
        let need_reskin = prev[0].is_nan()
            || (steering - prev[0]).abs() > 0.012
            || (state.brake as f32 - prev[1]).abs() > 0.01
            || (state.throttle as f32 - prev[2]).abs() > 0.01
            || (rig.regrip - prev[3]).abs() > 0.01
            || (look - prev[4]).abs() > 0.01
            || (roll - prev[5]).abs() > 0.004
            || (kick - prev[6]).abs() > 0.01;
        if need_reskin
            && let Some(ref skin) = rig.driver_skin
            && let Some(ref mh) = rig.driver_mesh
        {
            let elbows = if let Some(mut mesh) = meshes.get_mut(mh) {
                Some(skin.apply_pose(
                    &mut mesh,
                    hands[0],
                    hands[1],
                    state.brake as f32,
                    state.throttle as f32,
                    look,
                    braking,
                    roll,
                ))
            } else {
                None
            };
            if let Some(elbows) = elbows {
                for (idx, (gl_mh, cuff_skin)) in rig.glove_skins.iter().enumerate() {
                    if let Some(mut gl_mesh) = meshes.get_mut(gl_mh) {
                        cuff_skin.apply_cuff(&mut gl_mesh, grips[idx], hands[idx], elbows[idx]);
                    }
                }
                rig.last_skinned_state = [steering, state.brake as f32, state.throttle as f32, rig.regrip, look, roll, kick];
            }
        }
    }

    // 7. Exposed Studio Chassis (4 articulated struts, coils, pedals, load bed)
    if orbit {
        if let Some(p0) = rig.pedals[0]
            && let Ok(mut tf) = transforms.get_mut(p0)
        {
            tf.rotation = Quat::from_rotation_x(state.brake as f32 * 0.185);
        }
        if let Some(p2) = rig.pedals[2]
            && let Ok(mut tf) = transforms.get_mut(p2)
        {
            tf.rotation = Quat::from_rotation_x(state.throttle as f32 * 0.185);
        }

        // Load bed counter-rotation & contact heights
        let pose = Quat::from_euler(EulerRot::YXZ, 0.0, state.pitch as f32, state.roll as f32);
        if let Some(bed) = rig.load_bed
            && let Ok(mut tf) = transforms.get_mut(bed)
        {
            tf.rotation = pose.inverse();
        }
        // Animate load bed guide rollers driven by Beat 5 `platen_travel` (or live `state.s`)
        let travel = ov.platen_travel.unwrap_or(state.s as f32);
        let roll_angle = -travel / 0.054;
        for &re in &rig.load_bed_rollers {
            if let Ok(mut tf) = transforms.get_mut(re) {
                tf.rotation = Quat::from_rotation_x(roll_angle) * Quat::from_rotation_z(PI * 0.5);
            }
        }
        let mut lowest = 0.0f32;
        for (i, w) in state.wheels.iter().enumerate() {
            let side = if i % 2 == 0 { -1.0f32 } else { 1.0 };
            let z = if i < 2 { -1.22f32 } else { 1.22 };
            let hub = pose * Vec3::new(0.74 * side, 0.314 + w.spring as f32, z);
            let axis = pose * Vec3::new(w.steer.cos() as f32, 0.0, w.steer.sin() as f32);
            let shoulder = 0.073 * axis.y.abs();
            let gap = if w.load == 0.0 { (state.air as f32 * 0.35).min(0.036) } else { 0.0 };
            let bump = if ov.platen_travel.is_some() { platen_bump_height(z, travel) } else { 0.0 };
            let h = hub.y - 0.313 - shoulder - gap + 0.002 * (w.load as f32).min(1.35) + bump;
            lowest = lowest.min(h);
            if let Some(pe) = rig.pressure_patches.get(i).copied()
                && let Ok(mut tf) = transforms.get_mut(pe)
            {
                tf.translation = Vec3::new(hub.x, h + 0.003, hub.z);
                let press = (w.load as f32).clamp(0.0, 1.5);
                tf.scale = Vec3::new(0.85 + 0.2 * press, 1.0, 0.85 + 0.25 * press);
            }
            if let Some(mh) = rig.pressure_mats.get(i)
                && let Some(mut m) = materials.get_mut(mh)
            {
                let press = (w.load as f32).clamp(0.0, 1.5);
                let alpha = (0.34 + 0.56 * press).clamp(0.0, 0.94);
                let glow = 0.75 + 1.65 * press;
                if i < 2 {
                    m.base_color = Color::srgba(1.0, 0.326, 0.018, alpha);
                    m.emissive = LinearRgba::rgb(2.4 * glow, 0.78 * glow, 0.04 * glow);
                } else {
                    m.base_color = Color::srgba(0.014, 0.75, 0.667, alpha);
                    m.emissive = LinearRgba::rgb(0.04 * glow, 1.85 * glow, 1.65 * glow);
                }
            }
        }
        if let Some(fl) = rig.load_bed_floor
            && let Ok(mut tf) = transforms.get_mut(fl)
        {
            tf.translation.y = STUDIO_PIT_Y + (lowest + 0.019).min(0.0);
        }

        // Articulated corner struts
        for i in 0..rig.corners.len() {
            let (side, front, hub_e, spin_e, shock_e, cap_e, rod_e, foot, top, last_coil_h, coil_mh) = {
                let c = &rig.corners[i];
                (
                    c.side,
                    c.front,
                    c.hub,
                    c.spin,
                    c.shock,
                    c.cap,
                    c.rod,
                    c.foot,
                    c.top,
                    c.last_coil_h,
                    c.coil_mesh.clone(),
                )
            };
            let w: WheelState = state.wheels[i];
            let hub_pos = Vec3::new(side * 0.74, 0.314 + w.spring as f32, if front { -1.22 } else { 1.22 });
            let hub_rot = Quat::from_rotation_y(-w.steer as f32);
            if let Ok(mut tf) = transforms.get_mut(hub_e) {
                tf.translation = hub_pos;
                tf.rotation = hub_rot;
            }
            if let Ok(mut tf) = transforms.get_mut(spin_e) {
                tf.rotation = Quat::from_rotation_x(-w.spin as f32);
            }
            for lk in &rig.corners[i].links {
                let end = hub_rot * lk.eye + hub_pos;
                let delta = end - lk.anchor;
                let len = delta.length().max(1e-4);
                if let Ok(mut tf) = transforms.get_mut(lk.entity) {
                    tf.translation = lk.anchor;
                    tf.rotation = Quat::from_rotation_arc(Vec3::Y, delta / len);
                    tf.scale = Vec3::new(1.0, len, 1.0);
                }
            }
            let shock_pos = hub_rot * foot + hub_pos;
            let delta = top - shock_pos;
            let len = delta.length().max(1e-4);
            if let Ok(mut tf) = transforms.get_mut(shock_e) {
                tf.translation = shock_pos;
                tf.rotation = Quat::from_rotation_arc(Vec3::Y, delta / len);
            }
            let upper = (LOWER_SEAT + SEAT_GAP * 2.0 + 0.118).max(len - UPPER_SEAT);
            if let Ok(mut tf) = transforms.get_mut(cap_e) {
                tf.translation.y = upper;
            }
            if let Ok(mut tf) = transforms.get_mut(rod_e) {
                tf.translation.y = (upper + LOWER_SEAT) * 0.5;
                tf.scale.y = (upper - LOWER_SEAT).max(0.05);
            }
            let h = (upper - LOWER_SEAT - 2.0 * SEAT_GAP).max(0.08);
            if (h - last_coil_h).abs() > 0.0008
                && let Some(mut cm) = meshes.get_mut(&coil_mh)
            {
                deform_coil_mesh(&mut cm, &rig.coil_base_pos, &rig.coil_rise, h);
                rig.corners[i].last_coil_h = h;
            }
        }
    }
}

pub struct CarPlugin;

impl Plugin for CarPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<HelmetVisorMaterial>::default())
            .init_resource::<CarViewOverride>()
            .add_systems(Startup, (spawn_car_root, load_car_assets))
            .add_systems(Update, build_car_when_ready)
            .add_systems(
                PostUpdate,
                update_car_system
                    .after(crate::post_and_passes::CameraRigUpdate)
                    .before(bevy::transform::TransformSystems::Propagate),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_arms_skin_cleanly_seated() {
        let bytes = std::fs::read("assets/models/driver.glb").expect("driver.glb");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let gltf_json: serde_json::Value = serde_json::from_slice(&bytes[20..20 + json_len]).unwrap();
        let bin_start = 20 + json_len + 8;
        let bin_len = u32::from_le_bytes(bytes[20 + json_len..20 + json_len + 4].try_into().unwrap()) as usize;
        let bin = &bytes[bin_start..bin_start + bin_len];

        let p_acc = gltf_json["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize;
        let acc = &gltf_json["accessors"][p_acc];
        let bv = &gltf_json["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
        let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
        let count = acc["count"].as_u64().unwrap() as usize;
        let mut pos = Vec::with_capacity(count);
        for i in 0..count {
            let o = off + i * 12;
            pos.push([
                f32::from_le_bytes(bin[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap()),
            ]);
        }
        let i_acc = gltf_json["meshes"][0]["primitives"][0]["indices"].as_u64().unwrap() as usize;
        let ia = &gltf_json["accessors"][i_acc];
        let ibv = &gltf_json["bufferViews"][ia["bufferView"].as_u64().unwrap() as usize];
        let ioff = ibv["byteOffset"].as_u64().unwrap_or(0) as usize + ia["byteOffset"].as_u64().unwrap_or(0) as usize;
        let icount = ia["count"].as_u64().unwrap() as usize;
        let ict = ia["componentType"].as_u64().unwrap();
        let mut idx = Vec::with_capacity(icount);
        for i in 0..icount {
            let v = if ict == 5123 {
                u16::from_le_bytes(bin[ioff + i * 2..ioff + i * 2 + 2].try_into().unwrap()) as u32
            } else {
                u32::from_le_bytes(bin[ioff + i * 4..ioff + i * 4 + 4].try_into().unwrap())
            };
            idx.push(v);
        }

        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0f32, 1.0, 0.0]; count])
            .with_inserted_indices(Indices::U32(idx));
        tailor_suit_mesh(&mut mesh);
        let skin = DriverSkin::from_glb_and_tailored_mesh(&mesh).expect("DriverSkin");

        let suit_world = Mat4::from_rotation_translation(
            Quat::from_rotation_y(PI * 0.5),
            Vec3::new(-0.344, -0.408, 0.191),
        );

        for steer in [0.0f32, -1.8, 1.8] {
            let (hands, _) = driver_hand_targets(steer, 0.0);
            let elbows = skin.apply_pose(&mut mesh, hands[0], hands[1], 0.0, 0.0, 0.0, 0.0, 0.0);
            let Some(VertexAttributeValues::Float32x3(deformed)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
                panic!("missing deformed positions");
            };
            for p in deformed {
                assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            }
            // Check both forearm sleeves have full cross-sectional thickness around elbow & mid-forearm
            for (side_i, j_name) in [(0usize, "LeftForeArm"), (1, "RightForeArm")] {
                let target_j = skin.name_to_joint[j_name] as u16;
                let mut pts = Vec::new();
                for v in 0..skin.vcount {
                    if skin.joints[v][0] == target_j && skin.weights[v][0] > 0.5 {
                        pts.push(suit_world.transform_point3(Vec3::from_array(deformed[v])));
                    }
                }
                assert!(pts.len() > 100, "{j_name} has too few vertices");
                let mean = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
                let mid = elbows[side_i].lerp(hands[side_i], 0.45);
                assert!(
                    mean.distance(mid) < 0.14,
                    "steer={steer} {j_name} centroid {mean:?} far from forearm mid {mid:?}"
                );
                let mut max_spread = 0.0f32;
                for &p in &pts {
                    max_spread = max_spread.max(p.distance(mean));
                }
                assert!(max_spread > 0.07, "{j_name} sleeve collapsed: spread={max_spread}");
            }
        }
    }
}
