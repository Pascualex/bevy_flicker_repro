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
        .add_systems(Update, move_camera)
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
    let mut height = 0.0;

    // high-level material boxes

    let row_count = 1;

    for _ in 0..row_count {
        for j in 0..column_count {
            hue = (hue + hue_separation) % 360.0;
            commands.spawn((
                Mesh3d(asset_server.add(Cuboid::new(1.0, 1.0, 1.0).into())),
                MeshMaterial3d(asset_server.add(HighLevelMaterial {
                    color: Hsla::new(hue, 0.9, 0.5, 1.0).into(),
                })),
                Transform::from_xyz(offset + (j as f32 * separation), 0.0, height),
            ));
        }

        height -= separation;
    }

    // low-level material boxes

    let row_count = 100;

    hue = 0.0;
    height -= separation;

    for _ in 0..row_count {
        for j in 0..column_count {
            hue = (hue + hue_separation) % 360.0;
            commands.spawn((
                Mesh3d(asset_server.add(Cuboid::new(1.0, 1.0, 1.0).into())),
                LowLevelMaterial {
                    color: Hsla::new(hue, 0.9, 0.5, 1.0).into(),
                },
                Transform::from_xyz(offset + (j as f32 * separation), 0.0, height),
            ));
        }

        height -= separation;
    }
}

// update systems

fn move_camera(
    camera: Single<&mut Transform, With<Camera3d>>,
    input: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
) {
    let mut transform = camera.into_inner();

    let speed = 10.0;

    if input.pressed(KeyCode::KeyW) {
        transform.translation.z += speed * time.delta_secs();
    }

    if input.pressed(KeyCode::KeyS) {
        transform.translation.z -= speed * time.delta_secs();
    }

    if input.pressed(KeyCode::KeyD) {
        transform.translation.x += speed * time.delta_secs();
    }

    if input.pressed(KeyCode::KeyA) {
        transform.translation.x -= speed * time.delta_secs();
    }
}
