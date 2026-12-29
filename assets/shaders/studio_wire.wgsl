// Wetline — Subtle Studio Wireframe Overlay Shader (Bevy 0.20.1 / wgpu 30 pure WGSL)
// Used by src/post_and_passes.rs for Film Beats 2-3 (f0442.jpg) delicate wireframe
// edges drawn over shaded PBR studio chassis / bucket seat / roll cage / dashboard.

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

struct Mesh {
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

struct StudioWireUniform {
    // Linear RGB + alpha (e.g. (0.34, 0.39, 0.43, 0.24))
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var<storage, read> mesh: array<Mesh>;
@group(3) @binding(0) var<uniform> u: StudioWireUniform;

struct VertexInput {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) view_dist: f32,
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
    let world_from_local = affine3_to_square(mesh[in.instance_index].world_from_local);
    let world_pos4 = world_from_local * vec4<f32>(in.position, 1.0);
    let view_pos = (view.view_from_world * world_pos4).xyz;
    var out: VertexOutput;
    out.clip_position = view.clip_from_world * world_pos4;
    out.view_dist = length(view_pos);
    return out;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let fade = exp(-in.view_dist * in.view_dist * 0.008);
    return vec4<f32>(u.color.rgb, u.color.a * fade);
}
