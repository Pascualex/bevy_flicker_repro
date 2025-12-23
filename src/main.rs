#![allow(clippy::type_complexity, clippy::too_many_arguments)]

mod high_level;
mod low_level;

use std::f32::consts::TAU;

use bevy::{
    core_pipeline::{prepass::DepthPrepass, tonemapping::Tonemapping},
    post_process::bloom::Bloom,
    prelude::*,
    render::view::Hdr,
};

use crate::{
    high_level::{HighLevelMaterial, HighLevelMaterialPlugin},
    low_level::{LowLevelMaterial, LowLevelMaterialPlugin},
};

// main

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins,
            HighLevelMaterialPlugin,
            LowLevelMaterialPlugin,
        ))
        .add_systems(Startup, spawn_scene)
        .run();
}

// startup systems

fn spawn_scene(asset_server: Res<AssetServer>, mut commands: Commands) {
    // camera

    commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 0.08 * TAU,
            ..default()
        }),
        Camera {
            order: 0,
            ..default()
        },
        Hdr,
        Tonemapping::None,
        Bloom::NATURAL,
        DepthPrepass,
        Msaa::Sample4,
        Transform::from_xyz(0.0, -50.0, 0.0).looking_to(Dir3::Y, Dir3::Z),
    ));

    // boxes

    let separation = 1.5;
    let column_count = 20;
    let offset = -((column_count - 1) as f32 * separation) / 2.0;

    let hue_separation = (8.0 / 25.0) * 360.0;

    let mut hue = 0.0;

    let box_mesh = asset_server.add(Cuboid::new(1.0, 1.0, 1.0).into());

    // high-level material boxes (shared mesh asset)

    for i in 0..column_count {
        hue = (hue + hue_separation) % 360.0;
        commands.spawn((
            Mesh3d(box_mesh.clone()),
            MeshMaterial3d(asset_server.add(HighLevelMaterial {
                color: Hsla::new(hue, 0.9, 0.5, 1.0).into(),
            })),
            Transform::from_xyz(offset + (i as f32 * separation), 0.0, 5.0),
        ));
    }

    // low-level material boxes (shared mesh asset)

    hue = 0.0;

    for i in 0..column_count {
        hue = (hue + hue_separation) % 360.0;
        commands.spawn((
            Mesh3d(box_mesh.clone()),
            LowLevelMaterial {
                color: Hsla::new(hue, 0.9, 0.5, 0.5).into(),
            },
            Transform::from_xyz(offset + (i as f32 * separation), 0.0, 0.0),
        ));
    }

    // low-level material boxes

    hue = 0.0;

    for i in 0..column_count {
        let box_mesh = asset_server.add(Cuboid::new(1.0, 1.0, 1.0).into());
        hue = (hue + hue_separation) % 360.0;
        commands.spawn((
            Mesh3d(box_mesh),
            LowLevelMaterial {
                color: Hsla::new(hue, 0.9, 0.5, 0.5).into(),
            },
            Transform::from_xyz(offset + (i as f32 * separation), 0.0, -5.0),
        ));
    }
}
