use bevy::{prelude::*, render::render_resource::AsBindGroup, shader::ShaderRef};

// plugin

pub struct HighLevelMaterialPlugin;

impl Plugin for HighLevelMaterialPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<HighLevelMaterial>::default());
    }
}

// material

#[derive(AsBindGroup, Debug, Clone, Asset, TypePath)]
pub struct HighLevelMaterial {
    #[uniform(0)]
    pub color: LinearRgba,
}

impl Material for HighLevelMaterial {
    fn fragment_shader() -> ShaderRef {
        "custom_material.wgsl".into()
    }
}
