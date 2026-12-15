// NOTE: The `shader_filter_common.wgsl` source is prepended to this before compilation.

// Both passes of `blur.wgsl` (horizontal, then vertical) in one, for a
// single quality pass with a small kernel: each vertical tap samples midway
// between two rows via bilinear filtering, matching `blur.wgsl`'s 1D pairing
// along both axes.

// One direction's kernel, as `struct Filter` in `blur.wgsl` describes it.
struct Axis {
    full_size: f32,
    m2: f32,
    first_weight: f32,
    last_offset: f32,
    last_weight: f32,
    step: f32,
    _padding: vec2<f32>,
}

struct Filter {
    x: Axis,
    y: Axis,
    uv_scale: vec2<f32>,
    uv_offset: vec2<f32>,
    uv_bounds: vec4<f32>,
}

@group(0) @binding(0) var texture: texture_2d<f32>;
@group(0) @binding(1) var texture_sampler: sampler;

@group(1) @binding(0) var<uniform> filter_args: Filter;

@vertex
fn main_vertex(in: filter__VertexInput) -> filter__VertexOutput {
    return filter__main_vertex(in);
}

fn sample(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(
        texture,
        texture_sampler,
        clamp(uv, filter_args.uv_bounds.xy, filter_args.uv_bounds.zw),
        0.0,
    );
}

fn blur_row(uv: vec2<f32>) -> vec4<f32> {
    let a = filter_args.x;
    let step = vec2<f32>(a.step, 0.0);
    let origin = uv - step * (a.m2 * 0.5);
    var total = sample(origin - step) * a.first_weight;
    var center = vec4<f32>(0.0);
    for (var i = 0.5; i < a.m2; i += 2.0) {
        center += sample(origin + step * i);
    }
    total += center * 2.0;
    total += sample(origin + step * (a.m2 + a.last_offset)) * a.last_weight;
    return total;
}

@fragment
fn main_fragment(in: filter__VertexOutput) -> @location(0) vec4<f32> {
    let b = filter_args.y;
    let step = vec2<f32>(0.0, b.step);
    let uv = in.uv * filter_args.uv_scale + filter_args.uv_offset;
    let origin = uv - step * (b.m2 * 0.5);
    var total = blur_row(origin - step) * b.first_weight;
    var center = vec4<f32>(0.0);
    for (var k = 0.5; k < b.m2; k += 2.0) {
        center += blur_row(origin + step * k);
    }
    total += center * 2.0;
    total += blur_row(origin + step * (b.m2 + b.last_offset)) * b.last_weight;
    return floor(total / (filter_args.x.full_size * b.full_size) * 255.0) / 255.0;
}
