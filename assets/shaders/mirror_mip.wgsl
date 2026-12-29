// Wetline — Lightweight Fullscreen Bilinear Mipmap Downsample Shader (Bevy 0.20.1 / wgpu 30)
// Used by src/pavement.rs to build the 6-level HDR mipmap pyramid for PavementMirror.

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct FullscreenOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vertex_index: u32) -> FullscreenOut {
    let uv = vec2<f32>(
        f32(vertex_index & 2u),
        f32((vertex_index << 1u) & 2u),
    );
    var out: FullscreenOut;
    out.position = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let px = 0.5 / max(dims, vec2<f32>(1.0));
    let c0 = textureSampleLevel(src_tex, src_sampler, in.uv + vec2<f32>(-px.x, -px.y), 0.0).rgb;
    let c1 = textureSampleLevel(src_tex, src_sampler, in.uv + vec2<f32>( px.x, -px.y), 0.0).rgb;
    let c2 = textureSampleLevel(src_tex, src_sampler, in.uv + vec2<f32>(-px.x,  px.y), 0.0).rgb;
    let c3 = textureSampleLevel(src_tex, src_sampler, in.uv + vec2<f32>( px.x,  px.y), 0.0).rgb;
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}
