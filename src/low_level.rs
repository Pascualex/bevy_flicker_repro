use std::ops::Range;

use bevy::{
    core_pipeline::{
        core_3d::graph::{Core3d, Node3d},
        prepass::{DepthPrepass, NormalPrepass},
    },
    ecs::{
        query::QueryItem,
        system::{
            SystemParamItem,
            lifetimeless::{Read, SRes},
        },
    },
    math::FloatOrd,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{
        DrawMesh, MeshInputUniform, MeshPipeline, MeshPipelineKey, MeshUniform,
        RenderMeshInstances, SetMeshBindGroup, SetMeshViewBindGroup,
        SetMeshViewBindingArrayBindGroup,
    },
    platform::collections::HashSet,
    prelude::*,
    render::{
        Extract, Render, RenderApp, RenderDebugFlags, RenderSystems,
        batching::{
            GetBatchData, GetFullBatchData,
            gpu_preprocessing::{
                IndirectParametersCpuMetadata, UntypedPhaseIndirectParametersBuffers,
                batch_and_prepare_sorted_render_phase,
            },
        },
        camera::ExtractedCamera,
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
            UniformComponentPlugin,
        },
        mesh::{RenderMesh, allocator::MeshAllocator},
        render_asset::RenderAssets,
        render_graph::{
            NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
        },
        render_phase::{
            AddRenderCommand, CachedRenderPipelinePhaseItem, DrawFunctionId, DrawFunctions,
            PhaseItem, PhaseItemExtraIndex, RenderCommand, RenderCommandResult, SetItemPipeline,
            SortedPhaseItem, SortedRenderPhasePlugin, TrackedRenderPass, ViewSortedRenderPhases,
            sort_phase_system,
        },
        render_resource::{
            BindGroup, BindGroupEntries, BindGroupLayout, BindGroupLayoutEntries,
            CachedRenderPipelineId, ColorTargetState, ColorWrites, FragmentState, PipelineCache,
            RenderPassDescriptor, RenderPipelineDescriptor, ShaderStages, ShaderType,
            SpecializedMeshPipeline, SpecializedMeshPipelineError, SpecializedMeshPipelines,
            StoreOp, binding_types::uniform_buffer,
        },
        renderer::{RenderContext, RenderDevice},
        sync_world::MainEntity,
        view::{
            ExtractedView, RenderVisibleEntities, RetainedViewEntity, ViewDepthTexture, ViewTarget,
        },
    },
};
use nonmax::NonMaxU32;

// plugin

pub struct LowLevelMaterialPlugin;

impl Plugin for LowLevelMaterialPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            ExtractComponentPlugin::<LowLevelMaterial>::default(),
            UniformComponentPlugin::<LowLevelMaterial>::default(),
            SortedRenderPhasePlugin::<LowLevelMaterialPhase, MeshPipeline>::new(
                RenderDebugFlags::default(),
            ),
        ));

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            error!("no render app");
            return;
        };

        render_app
            .init_resource::<LowLevelMaterialBindGroup>()
            .init_resource::<SpecializedMeshPipelines<LowLevelMaterialPipeline>>()
            .init_resource::<DrawFunctions<LowLevelMaterialPhase>>()
            .add_render_command::<LowLevelMaterialPhase, DrawMesh3dLowLevel>()
            .init_resource::<ViewSortedRenderPhases<LowLevelMaterialPhase>>()
            .add_systems(ExtractSchedule, extract_camera_phases)
            .add_systems(
                Render,
                (
                    queue_low_level_material_meshes.in_set(RenderSystems::QueueMeshes),
                    sort_phase_system::<LowLevelMaterialPhase>.in_set(RenderSystems::PhaseSort),
                    batch_and_prepare_sorted_render_phase::<
                        LowLevelMaterialPhase,
                        LowLevelMaterialPipeline,
                    >
                        .in_set(RenderSystems::PrepareResources),
                    prepare_low_level_material_bind_group.in_set(RenderSystems::PrepareBindGroups),
                ),
            );

        render_app
            .add_render_graph_node::<ViewNodeRunner<LowLevelMaterialNode>>(
                Core3d,
                LowLevelMaterialLabel,
            )
            .add_render_graph_edges(
                Core3d,
                (
                    Node3d::StartMainPass,
                    LowLevelMaterialLabel,
                    Node3d::MainOpaquePass,
                ),
            );
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app.init_resource::<LowLevelMaterialPipeline>();
    }
}

// resources

#[derive(Resource)]
struct LowLevelMaterialPipeline {
    mesh_pipeline: MeshPipeline,
    shader: Handle<Shader>,
    layout: BindGroupLayout,
}

impl FromWorld for LowLevelMaterialPipeline {
    fn from_world(world: &mut World) -> Self {
        Self {
            mesh_pipeline: MeshPipeline::from_world(world),
            shader: world.load_asset("custom_material.wgsl"),
            layout: world.resource::<RenderDevice>().create_bind_group_layout(
                "low_level_material_bind_group_layout",
                &BindGroupLayoutEntries::single(
                    ShaderStages::FRAGMENT,
                    uniform_buffer::<LowLevelMaterial>(true),
                ),
            ),
        }
    }
}

impl SpecializedMeshPipeline for LowLevelMaterialPipeline {
    type Key = MeshPipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut descriptor = self.mesh_pipeline.specialize(key, layout)?;
        descriptor.label = Some("low_level_material_pipeline".into());
        descriptor.layout.push(self.layout.clone());
        descriptor.fragment = Some(FragmentState {
            shader: self.shader.clone(),
            shader_defs: vec![],
            entry_point: None,
            targets: vec![Some(ColorTargetState {
                format: ViewTarget::TEXTURE_FORMAT_HDR,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        });
        Ok(descriptor)
    }
}

impl GetBatchData for LowLevelMaterialPipeline {
    type Param = (
        SRes<RenderMeshInstances>,
        SRes<RenderAssets<RenderMesh>>,
        SRes<MeshAllocator>,
    );
    type CompareData = AssetId<Mesh>;
    type BufferData = MeshUniform;

    fn get_batch_data(
        (mesh_instances, _render_assets, mesh_allocator): &SystemParamItem<Self::Param>,
        (_entity, main_entity): (Entity, MainEntity),
    ) -> Option<(Self::BufferData, Option<Self::CompareData>)> {
        let RenderMeshInstances::CpuBuilding(ref mesh_instances) = **mesh_instances else {
            error!("should not be called in GPU mesh uniform building mode");
            return None;
        };
        let mesh_instance = mesh_instances.get(&main_entity)?;
        let first_vertex_index =
            match mesh_allocator.mesh_vertex_slice(&mesh_instance.mesh_asset_id) {
                Some(mesh_vertex_slice) => mesh_vertex_slice.range.start,
                None => 0,
            };
        let mesh_uniform = {
            let mesh_transforms = &mesh_instance.transforms;
            let (local_from_world_transpose_a, local_from_world_transpose_b) =
                mesh_transforms.world_from_local.inverse_transpose_3x3();
            MeshUniform {
                world_from_local: mesh_transforms.world_from_local.to_transpose(),
                previous_world_from_local: mesh_transforms.previous_world_from_local.to_transpose(),
                lightmap_uv_rect: UVec2::ZERO,
                local_from_world_transpose_a,
                local_from_world_transpose_b,
                flags: mesh_transforms.flags,
                first_vertex_index,
                current_skin_index: u32::MAX,
                material_and_lightmap_bind_group_slot: 0,
                tag: 0,
                pad: 0,
            }
        };
        Some((mesh_uniform, None))
    }
}

impl GetFullBatchData for LowLevelMaterialPipeline {
    type BufferInputData = MeshInputUniform;

    fn get_index_and_compare_data(
        (mesh_instances, _, _): &SystemParamItem<Self::Param>,
        main_entity: MainEntity,
    ) -> Option<(NonMaxU32, Option<Self::CompareData>)> {
        let RenderMeshInstances::GpuBuilding(ref mesh_instances) = **mesh_instances else {
            error!("should not be called in CPU mesh uniform building mode");
            return None;
        };
        let mesh_instance = mesh_instances.get(&main_entity)?;
        Some((
            mesh_instance.current_uniform_index,
            mesh_instance
                .should_batch()
                .then_some(mesh_instance.mesh_asset_id),
        ))
    }

    fn get_binned_batch_data(
        (mesh_instances, _render_assets, mesh_allocator): &SystemParamItem<Self::Param>,
        main_entity: MainEntity,
    ) -> Option<Self::BufferData> {
        let RenderMeshInstances::CpuBuilding(ref mesh_instances) = **mesh_instances else {
            error!("should not be called in GPU mesh uniform building mode");
            return None;
        };
        let mesh_instance = mesh_instances.get(&main_entity)?;
        let first_vertex_index =
            match mesh_allocator.mesh_vertex_slice(&mesh_instance.mesh_asset_id) {
                Some(mesh_vertex_slice) => mesh_vertex_slice.range.start,
                None => 0,
            };

        Some(MeshUniform::new(
            &mesh_instance.transforms,
            first_vertex_index,
            mesh_instance.material_bindings_index.slot,
            None,
            None,
            None,
        ))
    }

    fn write_batch_indirect_parameters_metadata(
        indexed: bool,
        base_output_index: u32,
        batch_set_index: Option<NonMaxU32>,
        indirect_parameters_buffers: &mut UntypedPhaseIndirectParametersBuffers,
        indirect_parameters_offset: u32,
    ) {
        let indirect_parameters = IndirectParametersCpuMetadata {
            base_output_index,
            batch_set_index: match batch_set_index {
                None => !0,
                Some(batch_set_index) => u32::from(batch_set_index),
            },
        };

        if indexed {
            indirect_parameters_buffers
                .indexed
                .set(indirect_parameters_offset, indirect_parameters);
        } else {
            indirect_parameters_buffers
                .non_indexed
                .set(indirect_parameters_offset, indirect_parameters);
        }
    }

    fn get_binned_index(
        _param: &SystemParamItem<Self::Param>,
        _query_item: MainEntity,
    ) -> Option<NonMaxU32> {
        None
    }
}

#[derive(Resource, Default)]
pub struct LowLevelMaterialBindGroup(Option<BindGroup>);

// components

#[derive(Component, Clone, ExtractComponent, ShaderType, Reflect)]
pub struct LowLevelMaterial {
    pub color: LinearRgba,
}

// render commands

type DrawMesh3dLowLevel = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    SetMeshBindGroup<2>,
    SetLowLevelMaterialBindGroup<3>,
    DrawMesh,
);

pub struct SetLowLevelMaterialBindGroup<const I: usize>;

impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetLowLevelMaterialBindGroup<I> {
    type Param = SRes<LowLevelMaterialBindGroup>;
    type ViewQuery = ();
    type ItemQuery = Read<DynamicUniformIndex<LowLevelMaterial>>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        item_query: Option<&DynamicUniformIndex<LowLevelMaterial>>,
        bind_groups: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let bind_groups = bind_groups.into_inner();

        pass.set_bind_group(
            I,
            bind_groups.0.as_ref().unwrap(),
            &[item_query.unwrap().index()],
        );

        RenderCommandResult::Success
    }
}

// phase items

pub struct LowLevelMaterialPhase {
    pub sort_key: FloatOrd,
    pub entity: (Entity, MainEntity),
    pub pipeline: CachedRenderPipelineId,
    pub draw_function: DrawFunctionId,
    pub batch_range: Range<u32>,
    pub extra_index: PhaseItemExtraIndex,
    pub indexed: bool,
}

impl PhaseItem for LowLevelMaterialPhase {
    #[inline]
    fn entity(&self) -> Entity {
        self.entity.0
    }

    #[inline]
    fn main_entity(&self) -> MainEntity {
        self.entity.1
    }

    #[inline]
    fn draw_function(&self) -> DrawFunctionId {
        self.draw_function
    }

    #[inline]
    fn batch_range(&self) -> &Range<u32> {
        &self.batch_range
    }

    #[inline]
    fn batch_range_mut(&mut self) -> &mut Range<u32> {
        &mut self.batch_range
    }

    #[inline]
    fn extra_index(&self) -> PhaseItemExtraIndex {
        self.extra_index.clone()
    }

    #[inline]
    fn batch_range_and_extra_index_mut(&mut self) -> (&mut Range<u32>, &mut PhaseItemExtraIndex) {
        (&mut self.batch_range, &mut self.extra_index)
    }
}

impl SortedPhaseItem for LowLevelMaterialPhase {
    type SortKey = FloatOrd;

    #[inline]
    fn sort_key(&self) -> Self::SortKey {
        self.sort_key
    }

    #[inline]
    fn sort(items: &mut [Self]) {
        items.sort_by_key(SortedPhaseItem::sort_key);
    }

    #[inline]
    fn indexed(&self) -> bool {
        self.indexed
    }
}

impl CachedRenderPipelinePhaseItem for LowLevelMaterialPhase {
    #[inline]
    fn cached_pipeline(&self) -> CachedRenderPipelineId {
        self.pipeline
    }
}

// nodes

#[derive(Default)]
struct LowLevelMaterialNode;

#[derive(RenderLabel, Debug, Clone, Hash, PartialEq, Eq)]
pub struct LowLevelMaterialLabel;

impl ViewNode for LowLevelMaterialNode {
    type ViewQuery = (
        Read<ViewTarget>,
        Read<ViewDepthTexture>,
        Read<ExtractedCamera>,
        Read<ExtractedView>,
    );

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        (target, depth_texture, camera, view): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let Some(low_level_phases) =
            world.get_resource::<ViewSortedRenderPhases<LowLevelMaterialPhase>>()
        else {
            return Ok(());
        };

        let view_entity = graph.view_entity();
        let Some(low_level_phase) = low_level_phases.get(&view.retained_view_entity) else {
            return Ok(());
        };

        let mut render_pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("low_level_material_pass"),
            color_attachments: &[Some(target.get_color_attachment())],
            depth_stencil_attachment: Some(depth_texture.get_attachment(StoreOp::Store)),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if let Some(viewport) = camera.viewport.as_ref() {
            render_pass.set_camera_viewport(viewport);
        }

        if let Err(error) = low_level_phase.render(&mut render_pass, world, view_entity) {
            error!(?error, "error encountered");
        }

        Ok(())
    }
}

// extract systems

fn extract_camera_phases(
    mut phases: ResMut<ViewSortedRenderPhases<LowLevelMaterialPhase>>,
    cameras: Extract<Query<(Entity, &Camera), With<Camera3d>>>,
    mut live_entities: Local<HashSet<RetainedViewEntity>>,
) {
    live_entities.clear();
    for (main_entity, camera) in &cameras {
        if !camera.is_active {
            continue;
        }
        let retained_view_entity = RetainedViewEntity::new(main_entity.into(), None, 0);

        phases.insert_or_clear(retained_view_entity);
        live_entities.insert(retained_view_entity);
    }

    phases.retain(|camera_entity, _| live_entities.contains(camera_entity));
}

// render systems

fn prepare_low_level_material_bind_group(
    render_device: Res<RenderDevice>,
    pipeline: Res<LowLevelMaterialPipeline>,
    uniforms: Res<ComponentUniforms<LowLevelMaterial>>,
    mut commands: Commands,
) {
    let Some(binding) = uniforms.uniforms().binding() else {
        return;
    };
    let bind_group = render_device.create_bind_group(
        "low_level_material_bind_group",
        &pipeline.layout,
        &BindGroupEntries::single(binding),
    );
    commands.insert_resource(LowLevelMaterialBindGroup(Some(bind_group)));
}

fn queue_low_level_material_meshes(
    draw_functions: Res<DrawFunctions<LowLevelMaterialPhase>>,
    mut pipelines: ResMut<SpecializedMeshPipelines<LowLevelMaterialPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<LowLevelMaterialPipeline>,
    render_meshes: Res<RenderAssets<RenderMesh>>,
    render_mesh_instances: Res<RenderMeshInstances>,
    mut render_phases: ResMut<ViewSortedRenderPhases<LowLevelMaterialPhase>>,
    mut views: Query<(
        &ExtractedView,
        &RenderVisibleEntities,
        &Msaa,
        Has<DepthPrepass>,
        Has<NormalPrepass>,
    )>,
    meshes: Query<(), With<LowLevelMaterial>>,
) {
    for (view, visible_entities, msaa, has_depth_prepass, has_normal_prepass) in &mut views {
        let Some(phase) = render_phases.get_mut(&view.retained_view_entity) else {
            continue;
        };
        let draw_function = draw_functions.read().id::<DrawMesh3dLowLevel>();

        let mut view_key = MeshPipelineKey::empty();

        view_key |= MeshPipelineKey::from_msaa_samples(msaa.samples());
        view_key |= MeshPipelineKey::from_hdr(view.hdr);

        if has_depth_prepass {
            view_key |= MeshPipelineKey::DEPTH_PREPASS;
        }

        if has_normal_prepass {
            view_key |= MeshPipelineKey::NORMAL_PREPASS;
        }

        let rangefinder = view.rangefinder3d();
        for (render_entity, visible_entity) in visible_entities.iter::<Mesh3d>() {
            let Ok(()) = meshes.get(*render_entity) else {
                continue;
            };
            let Some(mesh_instance) = render_mesh_instances.render_mesh_queue_data(*visible_entity)
            else {
                continue;
            };
            let Some(mesh) = render_meshes.get(mesh_instance.mesh_asset_id) else {
                continue;
            };

            let mut mesh_key = view_key;
            mesh_key |= MeshPipelineKey::from_primitive_topology(mesh.primitive_topology());

            let pipeline_id =
                pipelines.specialize(&pipeline_cache, &pipeline, mesh_key, &mesh.layout);
            let pipeline_id = match pipeline_id {
                Ok(id) => id,
                Err(err) => {
                    error!("{}", err);
                    continue;
                }
            };
            let distance = rangefinder.distance_translation(&mesh_instance.translation);
            phase.add(LowLevelMaterialPhase {
                sort_key: FloatOrd(distance),
                entity: (*render_entity, *visible_entity),
                pipeline: pipeline_id,
                draw_function,
                batch_range: 0..1,
                extra_index: PhaseItemExtraIndex::None,
                indexed: mesh.indexed(),
            });
        }
    }
}
