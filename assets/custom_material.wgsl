#import bevy_pbr::forward_io::VertexOutput

struct Material {
    color: vec4<f32>,
};

@group(3) @binding(0) var<uniform> material: Material;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    return material.color;
}

