use super::target::PoolOrArcTexture;
use crate::backend::RenderTargetMode;
use crate::blend::{BlendType, ComplexBlend, DirectBlend};
use crate::buffer_pool::TexturePool;
use crate::dynamic_transforms::DynamicTransforms;
use crate::mesh::{DrawType, Mesh, as_mesh};
use crate::pipelines::{MultiplyPipelines, ShapePipeline};
use crate::surface::Surface;
use crate::surface::target::CommandTarget;
use crate::{
    Descriptors, MaskState, Pipelines, PosColorVertex, PosUvVertex, PosVertex, Transforms,
    as_texture,
};
use ruffle_render::backend::ShapeHandle;
use ruffle_render::bitmap::{BitmapHandle, PixelRegion, PixelSnapping};
use ruffle_render::commands::{Command, CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::lines::{emulate_line, emulate_line_rect};
use ruffle_render::matrix::Matrix;
use ruffle_render::pixel_bender::PixelBenderShaderHandle;
use ruffle_render::quality::StageQuality;
use ruffle_render::transform::Transform;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::mem;
use std::ops::Range;
use std::sync::Arc;
use swf::{BlendMode, Color, ColorTransform, Twips};
use wgpu::Backend;
use wgpu_profiler::Scope;

pub struct CommandRenderer<'encoder> {
    pipelines: &'encoder Pipelines,
    descriptors: &'encoder Descriptors,
    num_masks: u32,
    mask_state: MaskState,
    needs_stencil: bool,
    opaque_target: bool,
    dynamic_vertex_buffer: &'encoder wgpu::Buffer,
    parent_copy: Option<&'encoder wgpu::BindGroup>,
    pipeline: Option<&'encoder wgpu::RenderPipeline>,
    bind_group: Option<&'encoder wgpu::BindGroup>,
    vertex_buffer: Option<wgpu::BufferSlice<'encoder>>,
    index_buffer: Option<(&'encoder wgpu::Buffer, wgpu::IndexFormat)>,
    stencil_reference: Option<u32>,
}

impl<'encoder> CommandRenderer<'encoder> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pipelines: &'encoder Pipelines,
        descriptors: &'encoder Descriptors,
        dynamic_vertex_buffer: &'encoder wgpu::Buffer,
        num_masks: u32,
        mask_state: MaskState,
        needs_stencil: bool,
        opaque_target: bool,
        parent_copy: Option<&'encoder wgpu::BindGroup>,
    ) -> Self {
        Self {
            pipelines,
            num_masks,
            mask_state,
            descriptors,
            needs_stencil,
            opaque_target,
            dynamic_vertex_buffer,
            parent_copy,
            pipeline: None,
            bind_group: None,
            vertex_buffer: None,
            index_buffer: None,
            stencil_reference: None,
        }
    }

    fn set_pipeline(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        pipeline: &'encoder wgpu::RenderPipeline,
    ) {
        if self.pipeline != Some(pipeline) {
            render_pass.set_pipeline(pipeline);
            self.pipeline = Some(pipeline);
        }
    }

    fn set_bind_group(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
    ) {
        if self.bind_group != Some(bind_group) {
            render_pass.set_bind_group(2, bind_group, &[]);
            self.bind_group = Some(bind_group);
        }
    }

    fn set_stencil_reference(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        reference: u32,
    ) {
        if self.stencil_reference != Some(reference) {
            render_pass.set_stencil_reference(reference);
            self.stencil_reference = Some(reference);
        }
    }

    fn second_step(&self, blend: DirectBlend) -> Option<&'encoder MultiplyPipelines> {
        self.pipelines
            .second_step(blend)
            .filter(|_| !self.opaque_target)
    }

    fn bind_parent_copy(&self, render_pass: &mut wgpu::RenderPass<'encoder>, blend: DirectBlend) {
        if let DirectBlend::Complex(mode) = blend {
            let offset = DirectBlend::complex_direct_mode(mode)
                * self.descriptors.complex_direct_mode_stride;
            let binds = match &self.descriptors.fetch_blend {
                Some(binds) => binds,
                None => self
                    .parent_copy
                    .expect("A complex blend draw must follow a parent copy"),
            };
            render_pass.set_bind_group(3, binds, &[offset]);
        }
    }

    pub fn execute(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        command: &'encoder DrawCommand,
    ) {
        if self.needs_stencil {
            match self.mask_state {
                MaskState::NoMask => {}
                MaskState::DrawMaskStencil => {
                    self.set_stencil_reference(render_pass, self.num_masks - 1);
                }
                MaskState::DrawMaskedContent | MaskState::ClearMaskStencil => {
                    self.set_stencil_reference(render_pass, self.num_masks);
                }
            }
        }

        match command {
            DrawCommand::RenderBitmap {
                bitmap,
                instance_index,
                vertex_offset,
                smoothing,
                blend_mode,
                render_stage3d,
            } => self.render_bitmap(
                render_pass,
                bitmap,
                *instance_index,
                *smoothing,
                *blend_mode,
                *render_stage3d,
                *vertex_offset,
            ),
            DrawCommand::RenderTexture {
                _texture,
                binds,
                instance_index,
                vertex_offset,
                blend_mode,
            } => self.render_texture(
                render_pass,
                *instance_index,
                *vertex_offset,
                binds,
                *blend_mode,
            ),
            DrawCommand::RenderShape {
                shape,
                instance_index,
                blend,
            } => self.render_shape(render_pass, shape, *instance_index, *blend),
            DrawCommand::DrawRect { instance_index } => {
                self.draw_rect(render_pass, *instance_index)
            }
            DrawCommand::DrawLine { instance_index } => {
                self.draw_lines::<false>(render_pass, *instance_index)
            }
            DrawCommand::DrawLineRect { instance_index } => {
                self.draw_lines::<true>(render_pass, *instance_index)
            }
            DrawCommand::PushMask => self.push_mask(render_pass),
            DrawCommand::ActivateMask => self.activate_mask(render_pass),
            DrawCommand::DeactivateMask => self.deactivate_mask(render_pass),
            DrawCommand::PopMask => self.pop_mask(render_pass),
            DrawCommand::RenderAlphaMask {
                maskee,
                mask,
                binds,
                instance_index,
            } => self.render_alpha_mask(render_pass, maskee, mask, binds, *instance_index),
            DrawCommand::Scissor(region) => render_pass.set_scissor_rect(
                region.x_min,
                region.y_min,
                region.width(),
                region.height(),
            ),
        }
    }

    fn set_shape_pipeline(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        pipeline: &'encoder ShapePipeline,
    ) {
        if self.needs_stencil {
            self.set_pipeline(render_pass, pipeline.pipeline_for(self.mask_state));
        } else {
            self.set_pipeline(render_pass, pipeline.stencilless_pipeline());
        }
    }

    pub fn prep_color(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>, blend: DirectBlend) {
        self.set_shape_pipeline(render_pass, self.pipelines.color(blend));
        self.bind_parent_copy(render_pass, blend);
    }

    pub fn prep_lines(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.lines.pipeline_for(self.mask_state),
            );
        } else {
            self.set_pipeline(render_pass, self.pipelines.lines.stencilless_pipeline());
        }
    }

    pub fn prep_gradient(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
        blend: DirectBlend,
    ) {
        self.set_shape_pipeline(render_pass, self.pipelines.gradient(blend));
        self.set_bind_group(render_pass, bind_group);
        self.bind_parent_copy(render_pass, blend);
    }

    pub fn prep_bitmap(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
        blend: DirectBlend,
        render_stage3d: bool,
    ) {
        let pipeline = match (self.needs_stencil, render_stage3d) {
            (true, true) => &self.pipelines.bitmap_opaque_dummy_stencil,
            (true, false) => self.pipelines.bitmap(blend).pipeline_for(self.mask_state),
            (false, true) => &self.pipelines.bitmap_opaque,
            (false, false) => self.pipelines.bitmap(blend).stencilless_pipeline(),
        };
        self.set_pipeline(render_pass, pipeline);

        self.set_bind_group(render_pass, bind_group);
        self.bind_parent_copy(render_pass, blend);
    }

    pub fn prep_alpha_mask(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
    ) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.alpha_mask.pipeline_for(self.mask_state),
            );
        } else {
            self.set_pipeline(
                render_pass,
                self.pipelines.alpha_mask.stencilless_pipeline(),
            );
        }

        self.set_bind_group(render_pass, bind_group);
    }

    /// `vertex_offset` is in bytes and a whole number of `V`s; `indices` count
    /// indices from the start of `index_buffer`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw<V>(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        vertex_buffer: &'encoder wgpu::Buffer,
        vertex_offset: wgpu::BufferAddress,
        index_buffer: &'encoder wgpu::Buffer,
        index_format: wgpu::IndexFormat,
        indices: std::ops::Range<u32>,
        instance_index: u32,
    ) {
        let (vertices, base_vertex) = if self.descriptors.base_vertex {
            let base_vertex = vertex_offset / size_of::<V>() as wgpu::BufferAddress;
            (vertex_buffer.slice(..), base_vertex as i32)
        } else {
            (vertex_buffer.slice(vertex_offset..), 0)
        };
        if self.vertex_buffer != Some(vertices) {
            render_pass.set_vertex_buffer(0, vertices);
            self.vertex_buffer = Some(vertices);
        }
        if self.index_buffer != Some((index_buffer, index_format)) {
            render_pass.set_index_buffer(index_buffer.slice(..), index_format);
            self.index_buffer = Some((index_buffer, index_format));
        }

        render_pass.draw_indexed(indices, base_vertex, instance_index..(instance_index + 1));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_bitmap(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bitmap: &'encoder BitmapHandle,
        instance_index: u32,
        smoothing: bool,
        blend_mode: DirectBlend,
        render_stage3d: bool,
        vertex_offset: Option<wgpu::BufferAddress>,
    ) {
        let texture = as_texture(bitmap);

        let descriptors = self.descriptors;
        let bind = texture.bind_group(
            false,
            smoothing,
            &descriptors.device,
            &descriptors.bind_layouts.bitmap,
            bitmap.clone(),
            &descriptors.bitmap_samplers,
        );
        self.prep_bitmap(render_pass, &bind.bind_group, blend_mode, render_stage3d);

        let (vertex_buffer, vertex_offset) = match vertex_offset {
            Some(vertex_offset) => (self.dynamic_vertex_buffer, vertex_offset),
            None => (&descriptors.quad.vertices_pos_uv, 0),
        };

        let second = self.second_step(blend_mode).map(|second| &second.bitmap);
        for pipeline in std::iter::once(None).chain(second.map(Some)) {
            if let Some(pipeline) = pipeline {
                self.set_shape_pipeline(render_pass, pipeline);
            }
            self.draw::<PosUvVertex>(
                render_pass,
                vertex_buffer,
                vertex_offset,
                &descriptors.quad.indices,
                wgpu::IndexFormat::Uint32,
                0..6,
                instance_index,
            );
        }
    }

    pub fn render_texture(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        instance_index: u32,
        vertex_offset: Option<wgpu::BufferAddress>,
        bind_group: &'encoder wgpu::BindGroup,
        blend_mode: DirectBlend,
    ) {
        self.prep_bitmap(render_pass, bind_group, blend_mode, false);

        let (vertex_buffer, vertex_offset) = match vertex_offset {
            Some(vertex_offset) => (self.dynamic_vertex_buffer, vertex_offset),
            None => (&self.descriptors.quad.vertices_pos_uv, 0),
        };

        let second = self.second_step(blend_mode).map(|second| &second.bitmap);
        for pipeline in std::iter::once(None).chain(second.map(Some)) {
            if let Some(pipeline) = pipeline {
                self.set_shape_pipeline(render_pass, pipeline);
            }
            self.draw::<PosUvVertex>(
                render_pass,
                vertex_buffer,
                vertex_offset,
                &self.descriptors.quad.indices,
                wgpu::IndexFormat::Uint32,
                0..6,
                instance_index,
            );
        }
    }

    pub fn render_shape(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        shape: &'encoder ShapeHandle,
        instance_index: u32,
        blend: DirectBlend,
    ) {
        let mesh = as_mesh(shape);
        for draw in &mesh.draws {
            let num_indices = if self.mask_state != MaskState::DrawMaskStencil
                && self.mask_state != MaskState::ClearMaskStencil
            {
                draw.num_indices
            } else {
                // Omit strokes when drawing a mask stencil.
                draw.num_mask_indices
            };
            if num_indices == 0 {
                continue;
            }

            match &draw.draw_type {
                DrawType::Color => {
                    self.prep_color(render_pass, blend);
                }
                DrawType::Gradient { bind_group, .. } => {
                    self.prep_gradient(render_pass, bind_group, blend);
                }
                DrawType::Bitmap { binds, .. } => {
                    self.prep_bitmap(render_pass, &binds.bind_group, blend, false);
                }
            }

            let first_index = (draw.indices.start
                / wgpu::BufferAddress::from(mesh.index_format.byte_size()))
                as u32;
            let indices = first_index..first_index + num_indices;
            let vertex_offset = if self.descriptors.base_vertex {
                draw.vertices.start
            } else {
                0
            };
            let second = self.second_step(blend).map(|second| match &draw.draw_type {
                DrawType::Color => &second.color,
                DrawType::Gradient { .. } => &second.gradient,
                DrawType::Bitmap { .. } => &second.bitmap,
            });
            for pipeline in std::iter::once(None).chain(second.map(Some)) {
                if let Some(pipeline) = pipeline {
                    self.set_shape_pipeline(render_pass, pipeline);
                }
                if let DrawType::Color = draw.draw_type {
                    self.draw::<PosColorVertex>(
                        render_pass,
                        &mesh.vertex_buffer,
                        vertex_offset,
                        &mesh.index_buffer,
                        mesh.index_format,
                        indices.clone(),
                        instance_index,
                    );
                } else {
                    self.draw::<PosUvVertex>(
                        render_pass,
                        &mesh.vertex_buffer,
                        vertex_offset,
                        &mesh.index_buffer,
                        mesh.index_format,
                        indices.clone(),
                        instance_index,
                    );
                }
            }
        }
    }

    pub fn render_alpha_mask(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        _maskee: &PoolOrArcTexture,
        _mask: &PoolOrArcTexture,
        bind_group: &'encoder wgpu::BindGroup,
        instance_index: u32,
    ) {
        if cfg!(feature = "render_debug_labels") {
            render_pass.push_debug_group("render_alpha_mask");
        }

        self.prep_alpha_mask(render_pass, bind_group);

        self.draw::<PosVertex>(
            render_pass,
            &self.descriptors.quad.vertices_pos,
            0,
            &self.descriptors.quad.indices,
            wgpu::IndexFormat::Uint32,
            0..6,
            instance_index,
        );

        if cfg!(feature = "render_debug_labels") {
            render_pass.pop_debug_group();
        }
    }

    pub fn draw_rect(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>, instance_index: u32) {
        self.prep_color(render_pass, DirectBlend::NORMAL);

        self.draw::<PosColorVertex>(
            render_pass,
            &self.descriptors.quad.vertices_pos_color,
            0,
            &self.descriptors.quad.indices,
            wgpu::IndexFormat::Uint32,
            0..6,
            instance_index,
        );
    }

    pub fn draw_lines<const RECT: bool>(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        instance_index: u32,
    ) {
        self.prep_lines(render_pass);

        self.draw::<PosColorVertex>(
            render_pass,
            &self.descriptors.quad.vertices_pos_color,
            0,
            if RECT {
                &self.descriptors.quad.indices_line_rect
            } else {
                &self.descriptors.quad.indices_line
            },
            wgpu::IndexFormat::Uint32,
            if RECT { 0..5 } else { 0..2 },
            instance_index,
        );
    }

    pub fn push_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(
            self.mask_state == MaskState::NoMask || self.mask_state == MaskState::DrawMaskedContent
        );
        self.num_masks += 1;
        self.mask_state = MaskState::DrawMaskStencil;
        self.set_stencil_reference(render_pass, self.num_masks - 1);
    }

    pub fn activate_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(self.num_masks > 0 && self.mask_state == MaskState::DrawMaskStencil);
        self.mask_state = MaskState::DrawMaskedContent;
        self.set_stencil_reference(render_pass, self.num_masks);
    }

    pub fn deactivate_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(self.num_masks > 0 && self.mask_state == MaskState::DrawMaskedContent);
        self.mask_state = MaskState::ClearMaskStencil;
        self.set_stencil_reference(render_pass, self.num_masks);
    }

    pub fn pop_mask(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        debug_assert!(self.num_masks > 0 && self.mask_state == MaskState::ClearMaskStencil);
        self.num_masks -= 1;
        self.set_stencil_reference(render_pass, self.num_masks);
        if self.num_masks == 0 {
            self.mask_state = MaskState::NoMask;
        } else {
            self.mask_state = MaskState::DrawMaskedContent;
        };
    }

    pub fn num_masks(&self) -> u32 {
        self.num_masks
    }

    pub fn mask_state(&self) -> MaskState {
        self.mask_state
    }
}

pub enum Chunk {
    Draw {
        commands: Range<usize>,
        needs_stencil: bool,
        transforms: Range<usize>,
        quads: Range<usize>,
    },
    Blend {
        texture: PoolOrArcTexture,
        blend_mode: ChunkBlendMode,
        needs_stencil: bool,
        region: Option<LayerRect>,
    },
    CopyParent {
        regions: Vec<PixelRegion>,
    },
}

#[derive(Default)]
pub struct ChunkLists {
    pub chunks: Vec<Chunk>,
    pub commands: Vec<DrawCommand>,
    pub transforms: Vec<Transforms>,
    pub quads: Vec<[PosUvVertex; 4]>,
}

impl ChunkLists {
    fn lengths(&self) -> ListLengths {
        ListLengths {
            commands: self.commands.len(),
            transforms: self.transforms.len(),
            quads: self.quads.len(),
        }
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
        self.commands.clear();
        self.transforms.clear();
        self.quads.clear();
    }
}

#[derive(Clone, Copy, Default)]
struct ListLengths {
    commands: usize,
    transforms: usize,
    quads: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct LayerRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug)]
pub enum ChunkBlendMode {
    Complex(ComplexBlend),
    Shader(PixelBenderShaderHandle),
}

#[derive(Debug)]
pub enum DrawCommand {
    RenderBitmap {
        bitmap: BitmapHandle,
        instance_index: u32,
        vertex_offset: Option<wgpu::BufferAddress>,
        smoothing: bool,
        blend_mode: DirectBlend,
        render_stage3d: bool,
    },
    RenderTexture {
        _texture: Arc<PoolOrArcTexture>,
        binds: wgpu::BindGroup,
        instance_index: u32,
        vertex_offset: Option<wgpu::BufferAddress>,
        blend_mode: DirectBlend,
    },
    RenderAlphaMask {
        maskee: Box<PoolOrArcTexture>,
        mask: Box<PoolOrArcTexture>,
        binds: wgpu::BindGroup,
        instance_index: u32,
    },
    RenderShape {
        shape: ShapeHandle,
        instance_index: u32,
        blend: DirectBlend,
    },
    DrawRect {
        instance_index: u32,
    },
    DrawLine {
        instance_index: u32,
    },
    DrawLineRect {
        instance_index: u32,
    },
    PushMask,
    ActivateMask,
    DeactivateMask,
    PopMask,
    Scissor(PixelRegion),
}

impl DrawCommand {
    /// A copy for drawing part of the same thing, if it holds nothing that can't be shared.
    fn copy_for_part(&self) -> Option<DrawCommand> {
        Some(match self {
            DrawCommand::RenderBitmap {
                bitmap,
                instance_index,
                vertex_offset,
                smoothing,
                blend_mode,
                render_stage3d,
            } => DrawCommand::RenderBitmap {
                bitmap: bitmap.clone(),
                instance_index: *instance_index,
                vertex_offset: *vertex_offset,
                smoothing: *smoothing,
                blend_mode: *blend_mode,
                render_stage3d: *render_stage3d,
            },
            DrawCommand::RenderTexture {
                _texture,
                binds,
                instance_index,
                vertex_offset,
                blend_mode,
            } => DrawCommand::RenderTexture {
                _texture: _texture.clone(),
                binds: binds.clone(),
                instance_index: *instance_index,
                vertex_offset: *vertex_offset,
                blend_mode: *blend_mode,
            },
            DrawCommand::RenderShape {
                shape,
                instance_index,
                blend,
            } => DrawCommand::RenderShape {
                shape: shape.clone(),
                instance_index: *instance_index,
                blend: *blend,
            },
            DrawCommand::DrawRect { instance_index } => DrawCommand::DrawRect {
                instance_index: *instance_index,
            },
            DrawCommand::DrawLine { instance_index } => DrawCommand::DrawLine {
                instance_index: *instance_index,
            },
            DrawCommand::DrawLineRect { instance_index } => DrawCommand::DrawLineRect {
                instance_index: *instance_index,
            },
            _ => return None,
        })
    }

    fn set_indices(&mut self, index: u32, offset: Option<wgpu::BufferAddress>) {
        match self {
            DrawCommand::RenderBitmap {
                instance_index,
                vertex_offset,
                ..
            }
            | DrawCommand::RenderTexture {
                instance_index,
                vertex_offset,
                ..
            } => {
                *instance_index = index;
                *vertex_offset = offset;
            }
            DrawCommand::RenderAlphaMask { instance_index, .. }
            | DrawCommand::RenderShape { instance_index, .. }
            | DrawCommand::DrawRect { instance_index }
            | DrawCommand::DrawLine { instance_index }
            | DrawCommand::DrawLineRect { instance_index } => *instance_index = index,
            DrawCommand::PushMask
            | DrawCommand::ActivateMask
            | DrawCommand::DeactivateMask
            | DrawCommand::PopMask
            | DrawCommand::Scissor(_) => {}
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            DrawCommand::RenderBitmap { .. } => "render bitmap",
            DrawCommand::RenderShape { .. } => "render shape",
            DrawCommand::RenderTexture { .. } => "render texture",
            DrawCommand::DrawRect { .. } => "draw rect",
            DrawCommand::DrawLine { .. } => "draw line",
            DrawCommand::DrawLineRect { .. } => "draw line rect",
            DrawCommand::PushMask => "push mask",
            DrawCommand::ActivateMask => "activate mask",
            DrawCommand::DeactivateMask => "deactivate mask",
            DrawCommand::PopMask => "pop mask",
            DrawCommand::RenderAlphaMask { .. } => "render alpha mask",
            DrawCommand::Scissor(_) => "scissor",
        }
    }
}

#[derive(Copy, Clone)]
pub enum LayerRef<'a> {
    None,
    Current,
    Parent(&'a CommandTarget),
}

#[derive(Clone, Copy)]
struct Footprint {
    region: PixelRegion,
    reads_below: bool,
}

struct PendingDraw {
    transform: Transforms,
    vertices: Option<[PosUvVertex; 4]>,
    command: DrawCommand,
    scissor: Option<PixelRegion>,
}

const LAYER_SIZE_STEP: u32 = 64;

const LAYER_ATLAS_SIZE: u32 = 1024;

struct AtlasCandidate<'a> {
    index: usize,
    rect: LayerRect,
    footprint: PixelRegion,
    blend: DirectBlend,
    content: &'a mut CommandList,
}

struct PlacedLayer {
    index: usize,
    rect: LayerRect,
    footprint: PixelRegion,
    blend: DirectBlend,
    content: CommandList,
    slot: (u32, u32),
}

struct AtlasLayer {
    texture: Arc<PoolOrArcTexture>,
    binds: wgpu::BindGroup,
    size: (u32, u32),
    slot: (u32, u32),
    rect: LayerRect,
    footprint: PixelRegion,
    blend: DirectBlend,
}

fn reads_other_layers(commands: &CommandList) -> bool {
    commands.commands.iter().any(|command| match command {
        Command::Blend(inner, mode) => {
            matches!(
                mode,
                RenderBlendMode::Builtin(BlendMode::Alpha | BlendMode::Erase)
            ) || reads_other_layers(inner)
        }
        Command::RenderAlphaMask {
            maskee_commands,
            mask_commands,
        } => reads_other_layers(maskee_commands) || reads_other_layers(mask_commands),
        _ => false,
    })
}

fn translate_commands(commands: &mut CommandList, dx: Twips, dy: Twips) {
    for command in &mut commands.commands {
        match command {
            Command::RenderBitmap { transform, .. }
            | Command::RenderShape { transform, .. }
            | Command::RenderStage3D { transform, .. } => {
                transform.matrix.tx += dx;
                transform.matrix.ty += dy;
            }
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => {
                matrix.tx += dx;
                matrix.ty += dy;
            }
            Command::Blend(inner, _) => translate_commands(inner, dx, dy),
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                translate_commands(maskee_commands, dx, dy);
                translate_commands(mask_commands, dx, dy);
            }
            Command::PushMask
            | Command::ActivateMask
            | Command::DeactivateMask
            | Command::PopMask => {}
        }
    }
}

const BATCH_TILE_SIZE: u32 = 16;

/// A part costs a draw and scissor changes. Splits that lower a part by fewer levels than this
/// were half of all splits in AQW and saved no passes measurably.
const MIN_SPLIT_GAIN: u16 = 8;

fn shrink_to_last_use<T>(vec: &mut Vec<T>, used: usize) {
    if vec.capacity() > 2 * used {
        vec.shrink_to(used);
    }
}

/// A draw goes one level above every earlier draw it overlaps if it reads
/// what's below, and at the highest of their levels otherwise. Emitting the
/// draws level by level then renders the same image as drawing them in order.
#[derive(Default)]
pub struct DrawBatch {
    tiles: Vec<u16>,
    columns: u32,
    tiles_size: (u32, u32),
    /// Levels past `used` are empty, kept with their vectors for later batches.
    levels: Vec<BatchLevel>,
    used: usize,
    spare_masked: Vec<Vec<MaskedItem>>,
    tile_levels: Vec<u16>,
    /// The highest level and the sum of levels of each tile column, then each tile row, of a draw.
    lines: Vec<(u16, u32)>,
    /// The highest level of each tile line and every line after it.
    lines_after: Vec<u16>,
    /// Until a draw reads below, every draw goes in level 0 in order, and only its regions are
    /// kept, to raise the tiles if one does.
    tracking: bool,
    in_order: Vec<PixelRegion>,
}

#[derive(Default)]
struct BatchLevel {
    copies: Vec<PixelRegion>,
    items: Vec<BatchItem>,
}

enum BatchItem {
    Draw(PendingDraw),
    Blend(Chunk),
    /// Everything from a `push_mask` with no mask active to its `pop_mask`.
    /// It stays together and in order, and leaves the stencil buffer as it
    /// found it, so it can move like a single draw.
    Masked(Vec<MaskedItem>),
}

enum MaskedItem {
    Draw(PendingDraw),
    Mask(DrawCommand),
    Copy(PixelRegion),
    Blend(Chunk),
}

#[derive(Default)]
struct MaskedBlock {
    items: Vec<MaskedItem>,
    regions: Vec<PixelRegion>,
    reads_below: bool,
}

impl DrawBatch {
    fn add(
        &mut self,
        width: u32,
        height: u32,
        regions: &[PixelRegion],
        reads_below: bool,
        copy: Option<PixelRegion>,
        item: BatchItem,
    ) {
        if !self.tracking {
            if !reads_below {
                self.in_order
                    .extend(regions.iter().filter(|region| !region.is_empty()));
                self.use_levels(1);
                self.levels[0].items.push(item);
                return;
            }
            self.start_tracking(width, height);
        }
        let columns = self.columns as usize;
        let rows = |region: &PixelRegion| {
            let first = (region.x_min / BATCH_TILE_SIZE) as usize;
            let last = ((region.x_max - 1) / BATCH_TILE_SIZE) as usize;
            ((region.y_min / BATCH_TILE_SIZE) as usize
                ..=((region.y_max - 1) / BATCH_TILE_SIZE) as usize)
                .map(move |row| row * columns + first..=row * columns + last)
        };
        if let ([region], BatchItem::Draw(draw)) = (regions, &item)
            && !region.is_empty()
            && !matches!(draw.command, DrawCommand::RenderAlphaMask { .. })
        {
            return self.add_draw_by_tiles(*region, reads_below, item);
        }
        let touched = || regions.iter().filter(|region| !region.is_empty());
        let mut top = None;
        for region in touched() {
            for row in rows(region) {
                let row_top = self.tiles[row].iter().fold(0, |top, &tile| top.max(tile));
                top = top.max(Some(row_top));
            }
        }
        let level = match top {
            None => 0,
            Some(top) if reads_below => top,
            Some(top) => top.saturating_sub(1),
        };
        for region in touched() {
            for row in rows(region) {
                for tile in &mut self.tiles[row] {
                    *tile = (*tile).max(level + 1);
                }
            }
        }
        let level = usize::from(level);
        self.use_levels(level + 1);
        let entry = &mut self.levels[level];
        entry
            .copies
            .extend(copy.filter(|region| !region.is_empty()));
        entry.items.push(item);
    }

    fn use_levels(&mut self, count: usize) {
        if self.levels.len() < count {
            self.levels.resize_with(count, Default::default);
        }
        self.used = self.used.max(count);
    }

    fn start_tracking(&mut self, width: u32, height: u32) {
        if self.tiles_size != (width, height) || self.tiles.is_empty() {
            self.columns = width.div_ceil(BATCH_TILE_SIZE).max(1);
            let rows = height.div_ceil(BATCH_TILE_SIZE).max(1);
            self.tiles.clear();
            self.tiles.resize((self.columns * rows) as usize, 0);
            self.tiles_size = (width, height);
        }
        let columns = self.columns as usize;
        for region in self.in_order.drain(..) {
            let (x0, x1) = (
                region.x_min / BATCH_TILE_SIZE,
                (region.x_max - 1) / BATCH_TILE_SIZE,
            );
            for row in region.y_min / BATCH_TILE_SIZE..=(region.y_max - 1) / BATCH_TILE_SIZE {
                let row = row as usize * columns;
                self.tiles[row + x0 as usize..=row + x1 as usize].fill(1);
            }
        }
        self.tracking = true;
    }

    /// A draw only has to follow the earlier draws in the tiles it shares with them. Where those
    /// tiles sit higher on one side of it, the draw goes in as two parts split between its tile
    /// columns or rows, each at the level its own tiles need, drawn with a scissor.
    fn add_draw_by_tiles(&mut self, region: PixelRegion, reads_below: bool, item: BatchItem) {
        let columns = self.columns as usize;
        let tile = |n: u32| (n / BATCH_TILE_SIZE) as usize;
        let (x0, x1) = (tile(region.x_min), tile(region.x_max - 1));
        let (y0, y1) = (tile(region.y_min), tile(region.y_max - 1));
        let (width, height) = (x1 - x0 + 1, y1 - y0 + 1);
        let rows = || (y0..=y1).map(|row| row * columns + x0..=row * columns + x1);
        let (mut lowest, mut highest) = (u16::MAX, 0);
        for row in rows() {
            for &top in &self.tiles[row] {
                lowest = lowest.min(top);
                highest = highest.max(top);
            }
        }
        let level = |top: u16| {
            if reads_below {
                top
            } else {
                top.saturating_sub(1)
            }
        };
        let (low, high) = (level(lowest), level(highest));

        let mut best = None;
        if high - low >= MIN_SPLIT_GAIN {
            let mut tile_levels = mem::take(&mut self.tile_levels);
            tile_levels.clear();
            for row in rows() {
                tile_levels.extend(self.tiles[row].iter().map(|&top| level(top)));
            }
            let (lines, after_max) = (&mut self.lines, &mut self.lines_after);
            lines.clear();
            lines.resize(width + height, (0, 0));
            for (i, &level) in tile_levels.iter().enumerate() {
                for line in [i % width, width + i / width] {
                    let (max, sum) = &mut lines[line];
                    *max = (*max).max(level);
                    *sum += u32::from(level);
                }
            }
            let total = tile_levels
                .iter()
                .map(|&level| u32::from(level))
                .sum::<u32>();
            let mut best_excess = u32::from(high) * tile_levels.len() as u32 - total;
            for (vertical, lines, per_line) in [
                (true, &lines[..width], height as u32),
                (false, &lines[width..], width as u32),
            ] {
                after_max.clear();
                after_max.resize(lines.len() + 1, 0);
                for i in (0..lines.len()).rev() {
                    after_max[i] = after_max[i + 1].max(lines[i].0);
                }
                let (mut before_max, mut before_sum) = (0, 0);
                for cut in 1..lines.len() {
                    before_max = before_max.max(lines[cut - 1].0);
                    before_sum += lines[cut - 1].1;
                    let excess = u32::from(before_max) * per_line * cut as u32 - before_sum
                        + u32::from(after_max[cut]) * per_line * (lines.len() - cut) as u32
                        - (total - before_sum);
                    let gain = high - before_max.min(after_max[cut]);
                    if excess < best_excess && gain >= MIN_SPLIT_GAIN {
                        best_excess = excess;
                        best = Some((vertical, cut, before_max, after_max[cut]));
                    }
                }
            }
            self.tile_levels = tile_levels;
        }

        let raise = |tiles: &mut [u16], level: u16| {
            for tile in tiles {
                *tile = (*tile).max(level + 1);
            }
        };
        for (row_index, row) in rows().enumerate() {
            let tiles = &mut self.tiles[row];
            match best {
                None => raise(tiles, high),
                Some((true, cut, before, after)) => {
                    let (first, second) = tiles.split_at_mut(cut);
                    raise(first, before);
                    raise(second, after);
                }
                Some((false, cut, before, after)) => {
                    raise(tiles, if row_index < cut { before } else { after });
                }
            }
        }

        self.use_levels(usize::from(high) + 1);
        let (Some((vertical, cut, before, after)), BatchItem::Draw(draw)) = (best, &item) else {
            let entry = &mut self.levels[usize::from(high)];
            entry.copies.extend(reads_below.then_some(region));
            entry.items.push(item);
            return;
        };
        let size = BATCH_TILE_SIZE;
        let split = if vertical {
            ((x0 + cut) as u32 * size).clamp(region.x_min, region.x_max)
        } else {
            ((y0 + cut) as u32 * size).clamp(region.y_min, region.y_max)
        };
        let (first, second) = if vertical {
            (
                PixelRegion {
                    x_max: split,
                    ..region
                },
                PixelRegion {
                    x_min: split,
                    ..region
                },
            )
        } else {
            (
                PixelRegion {
                    y_max: split,
                    ..region
                },
                PixelRegion {
                    y_min: split,
                    ..region
                },
            )
        };
        for (part, level) in [(first, before), (second, after)] {
            let entry = &mut self.levels[usize::from(level)];
            entry.copies.extend(reads_below.then_some(part));
            entry.items.push(BatchItem::Draw(PendingDraw {
                transform: draw.transform,
                vertices: draw.vertices,
                command: draw
                    .command
                    .copy_for_part()
                    .expect("only parts of commands that can be copied"),
                scissor: Some(part),
            }));
        }
    }

    /// The batch's levels and how many are in use. The levels go back with `return_levels` once
    /// emptied, so their vectors serve the next batch.
    fn take_levels(&mut self) -> (Vec<BatchLevel>, usize) {
        if mem::take(&mut self.tracking) {
            self.tiles.fill(0);
        }
        self.in_order.clear();
        (mem::take(&mut self.levels), mem::take(&mut self.used))
    }

    fn return_levels(&mut self, levels: Vec<BatchLevel>) {
        self.levels = levels;
    }

    fn masked_block(&mut self) -> MaskedBlock {
        MaskedBlock {
            items: self.spare_masked.pop().unwrap_or_default(),
            ..Default::default()
        }
    }
}

/// Replaces every blend with a RenderBitmap, with the subcommands rendered out to a temporary texture
/// Every complex blend will be its own item, but every other draw will be chunked together
#[expect(clippy::too_many_arguments)]
pub fn chunk_blends<'encoder, 'global: 'encoder>(
    commands: CommandList,
    descriptors: &'encoder Descriptors,
    staging_belt: &'encoder mut wgpu::util::StagingBelt,
    dynamic_transforms: &'encoder DynamicTransforms,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    meshes: &'encoder Vec<Mesh>,
    quality: StageQuality,
    width: u32,
    height: u32,
    nearest_layer: LayerRef,
    texture_pool: &'encoder mut TexturePool,
) -> ChunkLists {
    WgpuCommandHandler::new(
        descriptors,
        staging_belt,
        dynamic_transforms,
        draw_encoder,
        meshes,
        quality,
        width,
        height,
        nearest_layer,
        texture_pool,
    )
    .chunk_blends(commands)
}

struct WgpuCommandHandler<'encoder, 'global: 'encoder> {
    descriptors: &'encoder Descriptors,
    quality: StageQuality,
    width: u32,
    height: u32,
    nearest_layer: LayerRef<'encoder>,
    meshes: &'encoder Vec<Mesh>,
    staging_belt: &'encoder mut wgpu::util::StagingBelt,
    dynamic_transforms: &'encoder DynamicTransforms,
    draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
    texture_pool: &'encoder mut TexturePool,
    emulate_lines: bool,

    lists: ChunkLists,
    chunk_start: ListLengths,
    /// The scissor the chunk being built leaves set, if it isn't the whole target.
    scissor: Option<PixelRegion>,
    needs_stencil: bool,
    num_masks: i32,
    batch: DrawBatch,
    masked: Option<MaskedBlock>,
    /// One entry for each of the list's blend layers, in order: where its content
    /// was drawn in a shared page, if it was.
    atlas_layers: VecDeque<Option<AtlasLayer>>,
}

impl<'encoder, 'global: 'encoder> WgpuCommandHandler<'encoder, 'global> {
    #[expect(clippy::too_many_arguments)]
    fn new(
        descriptors: &'encoder Descriptors,
        staging_belt: &'encoder mut wgpu::util::StagingBelt,
        dynamic_transforms: &'encoder DynamicTransforms,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'encoder Vec<Mesh>,
        quality: StageQuality,
        width: u32,
        height: u32,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) -> Self {
        // DirectX does support drawing lines, but it's very inconsistent.
        // With MSAA, lines have 1.4px thickness, which makes them too thick.
        // Without MSAA, lines have 1px thickness, but their placement is sometimes off.
        let emulate_lines = descriptors.backend == Backend::Dx12;

        Self {
            descriptors,
            quality,
            width,
            height,
            nearest_layer,
            meshes,
            staging_belt,
            dynamic_transforms,
            draw_encoder,
            texture_pool,
            emulate_lines,

            lists: dynamic_transforms.take_lists(),
            chunk_start: ListLengths::default(),
            scissor: None,
            needs_stencil: false,
            num_masks: 0,
            batch: dynamic_transforms.take_batch(),
            masked: None,
            atlas_layers: VecDeque::new(),
        }
    }

    /// Replaces every blend with a RenderBitmap, with the subcommands rendered out to a temporary texture
    /// Every complex blend will be its own item, but every other draw will be chunked together
    fn chunk_blends(&mut self, mut commands: CommandList) -> ChunkLists {
        self.draw_layer_atlas(&mut commands);
        commands.execute(self);
        self.finish_masked_block();
        self.flush_batch();
        self.flush_current();
        self.dynamic_transforms
            .return_batch(mem::take(&mut self.batch));
        mem::take(&mut self.lists)
    }

    fn flush_batch(&mut self) {
        let (mut levels, used) = self.batch.take_levels();
        for level in &mut levels[..used] {
            if !level.copies.is_empty() {
                self.flush_current();
                self.lists.chunks.push(Chunk::CopyParent {
                    regions: mem::take(&mut level.copies),
                });
            }
            let level_len = level.items.len();
            for item in level.items.drain(..) {
                match item {
                    BatchItem::Draw(draw) => self.push_pending(draw),
                    BatchItem::Blend(chunk) => {
                        self.flush_current();
                        self.lists.chunks.push(chunk);
                    }
                    BatchItem::Masked(mut items) => {
                        self.needs_stencil = true;
                        let masked_len = items.len();
                        for item in items.drain(..) {
                            match item {
                                MaskedItem::Draw(draw) => self.push_pending(draw),
                                MaskedItem::Mask(command) => {
                                    self.set_scissor(None);
                                    self.lists.commands.push(command);
                                }
                                MaskedItem::Copy(region) => {
                                    self.flush_current();
                                    self.lists.chunks.push(Chunk::CopyParent {
                                        regions: vec![region],
                                    });
                                }
                                MaskedItem::Blend(chunk) => {
                                    self.flush_current();
                                    self.lists.chunks.push(chunk);
                                }
                            }
                        }
                        shrink_to_last_use(&mut items, masked_len);
                        self.batch.spare_masked.push(items);
                    }
                }
            }
            shrink_to_last_use(&mut level.items, level_len);
        }
        levels.truncate(used);
        self.batch.return_levels(levels);
    }

    fn push_pending(&mut self, draw: PendingDraw) {
        let mut command = draw.command;
        self.push_draw(
            draw.transform,
            draw.vertices,
            |instance_index, vertex_offset| {
                command.set_indices(instance_index, vertex_offset);
                command
            },
        );
        // After `push_draw`, which may have started a new chunk, so the scissor is in the draw's.
        if draw.scissor != self.scissor {
            let command = self.lists.commands.pop().expect("push_draw adds the draw");
            self.set_scissor(draw.scissor);
            self.lists.commands.push(command);
        }
    }

    fn set_scissor(&mut self, scissor: Option<PixelRegion>) {
        if scissor != self.scissor {
            self.lists.commands.push(DrawCommand::Scissor(
                scissor.unwrap_or_else(|| PixelRegion::for_whole_size(self.width, self.height)),
            ));
            self.scissor = scissor;
        }
    }

    fn record_mask(&mut self, command: DrawCommand) {
        self.masked
            .get_or_insert_with(|| self.batch.masked_block())
            .items
            .push(MaskedItem::Mask(command));
    }

    fn add_to_batch(
        &mut self,
        width: u32,
        height: u32,
        regions: &[PixelRegion],
        reads_below: bool,
        copy: Option<PixelRegion>,
        item: BatchItem,
    ) {
        self.batch
            .add(width, height, regions, reads_below, copy, item);
        if crate::stats::sequential_draws() {
            self.flush_batch();
        }
    }

    fn finish_masked_block(&mut self) {
        if let Some(block) = self.masked.take() {
            self.add_to_batch(
                self.width,
                self.height,
                &block.regions,
                block.reads_below,
                None,
                BatchItem::Masked(block.items),
            );
        }
    }

    fn footprint(&self, matrix: &Matrix, bounds: swf::Rectangle<Twips>) -> PixelRegion {
        let mut region = PixelRegion::from(*matrix * bounds);
        region.x_min = region.x_min.saturating_sub(1);
        region.y_min = region.y_min.saturating_sub(1);
        region.x_max = region.x_max.saturating_add(1);
        region.y_max = region.y_max.saturating_add(1);
        region.clamp(self.width, self.height);
        region
    }

    /// Compositing a layer of `commands` changes only the pixels they land on:
    /// layers start transparent, and blends leave what's below a transparent
    /// pixel alone (except Alpha and Erase, which change the layer they're in).
    fn commands_footprint(&self, commands: &CommandList) -> PixelRegion {
        let mut union: Option<PixelRegion> = None;
        let mut add = |region: PixelRegion| {
            if !region.is_empty() {
                match &mut union {
                    Some(union) => union.union(region),
                    None => union = Some(region),
                }
            }
        };
        for command in &commands.commands {
            match command {
                Command::RenderShape { shape, transform } => {
                    add(self.footprint(&transform.matrix, as_mesh(shape).bounds))
                }
                Command::RenderBitmap {
                    transform,
                    pixel_snapping,
                    region,
                    ..
                } => {
                    let mut matrix = transform.matrix;
                    pixel_snapping.apply(&mut matrix);
                    matrix *= Matrix::scale(region.width() as f32, region.height() as f32);
                    add(self.quad_footprint(&matrix).region)
                }
                Command::RenderStage3D { bitmap, transform } => {
                    let texture = &as_texture(bitmap).texture;
                    let matrix = transform.matrix
                        * Matrix::scale(texture.width() as f32, texture.height() as f32);
                    add(self.quad_footprint(&matrix).region)
                }
                Command::DrawRect { matrix, .. } => add(self.quad_footprint(matrix).region),
                Command::DrawLine { matrix, .. } | Command::DrawLineRect { matrix, .. } => {
                    let mut matrix = *matrix;
                    matrix.tx += Twips::HALF_PX;
                    matrix.ty += Twips::HALF_PX;
                    add(self.quad_footprint(&matrix).region)
                }
                Command::RenderAlphaMask {
                    maskee_commands, ..
                } => add(self.commands_footprint(maskee_commands)),
                Command::Blend(commands, _) => add(self.commands_footprint(commands)),
                Command::PushMask
                | Command::ActivateMask
                | Command::DeactivateMask
                | Command::PopMask => {}
            }
        }
        union.unwrap_or(PixelRegion::for_whole_size(0, 0))
    }

    fn layer_rect(
        &self,
        blend_mode: &RenderBlendMode,
        commands: &CommandList,
        footprint: PixelRegion,
    ) -> Option<LayerRect> {
        if footprint.is_empty()
            || matches!(
                blend_mode,
                RenderBlendMode::Shader(_)
                    | RenderBlendMode::Builtin(BlendMode::Alpha | BlendMode::Erase)
            )
            || reads_other_layers(commands)
        {
            return None;
        }
        let round = |n: u32| n.div_ceil(LAYER_SIZE_STEP) * LAYER_SIZE_STEP;
        let (width, height) = (round(footprint.width()), round(footprint.height()));
        if u64::from(width) * u64::from(height) * 2 > u64::from(self.width) * u64::from(self.height)
        {
            return None;
        }
        Some(LayerRect {
            x: footprint.x_min,
            y: footprint.y_min,
            width,
            height,
        })
    }

    fn quad_footprint(&self, matrix: &Matrix) -> Footprint {
        Footprint {
            region: self.footprint(
                matrix,
                swf::Rectangle {
                    x_min: Twips::ZERO,
                    y_min: Twips::ZERO,
                    x_max: Twips::ONE_PX,
                    y_max: Twips::ONE_PX,
                },
            ),
            reads_below: false,
        }
    }

    fn flush_current(&mut self) {
        let end = self.lists.lengths();
        if end.commands == self.chunk_start.commands {
            return;
        }
        self.scissor = None;
        let start = mem::replace(&mut self.chunk_start, end);
        self.lists.chunks.push(Chunk::Draw {
            commands: start.commands..end.commands,
            needs_stencil: self.needs_stencil,
            transforms: start.transforms..end.transforms,
            quads: start.quads..end.quads,
        });
    }

    fn add_to_current(
        &mut self,
        matrix: Matrix,
        tz: f64,
        color_transform: ColorTransform,
        footprint: Footprint,
        command_builder: impl FnOnce(u32) -> DrawCommand,
    ) {
        self.add_to_current_with_vertices(
            matrix,
            tz,
            color_transform,
            None,
            footprint,
            |instance_index, _| command_builder(instance_index),
        )
    }

    fn add_to_current_with_vertices(
        &mut self,
        matrix: Matrix,
        tz: f64,
        color_transform: ColorTransform,
        vertices: Option<&[PosUvVertex]>,
        footprint: Footprint,
        command_builder: impl FnOnce(u32, Option<wgpu::BufferAddress>) -> DrawCommand,
    ) {
        let transform = Transforms {
            world_matrix: [
                [matrix.a, matrix.b, 0.0, 0.0],
                [matrix.c, matrix.d, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [
                    matrix.tx.to_pixels() as f32,
                    matrix.ty.to_pixels() as f32,
                    tz as f32,
                    1.0,
                ],
            ],
            mult_color: color_transform.mult_rgba_normalized(),
            add_color: color_transform.add_rgba_normalized(),
        };
        let draw = PendingDraw {
            transform,
            vertices: vertices.map(|v| {
                v.try_into()
                    .expect("Batched draws have a quad's vertices or none")
            }),
            command: command_builder(0, vertices.map(|_| 0)),
            scissor: None,
        };
        if let Some(block) = &mut self.masked {
            block.regions.push(footprint.region);
            block.items.push(MaskedItem::Draw(draw));
        } else {
            let region = footprint.region;
            self.add_to_batch(
                self.width,
                self.height,
                &[region],
                footprint.reads_below,
                footprint.reads_below.then_some(region),
                BatchItem::Draw(draw),
            );
        }
    }

    fn push_draw(
        &mut self,
        transform: Transforms,
        quad: Option<[PosUvVertex; 4]>,
        command_builder: impl FnOnce(u32, Option<wgpu::BufferAddress>) -> DrawCommand,
    ) {
        let fits = |count: usize, size: usize, buffer: &wgpu::Buffer| {
            ((count + 1) * size) as wgpu::BufferAddress <= buffer.size()
        };
        let quad_size = size_of::<[PosUvVertex; 4]>();
        let start = self.chunk_start;
        if !fits(
            self.lists.transforms.len() - start.transforms,
            size_of::<Transforms>(),
            &self.dynamic_transforms.buffer,
        ) || quad.is_some()
            && !fits(
                self.lists.quads.len() - start.quads,
                quad_size,
                &self.dynamic_transforms.vertex_buffer,
            )
        {
            self.flush_current();
        }
        let start = self.chunk_start;
        let instance_index = (self.lists.transforms.len() - start.transforms) as u32;
        let vertex_offset = quad.map(|quad| {
            let offset = (self.lists.quads.len() - start.quads) * quad_size;
            self.lists.quads.push(quad);
            offset as wgpu::BufferAddress
        });
        self.lists.transforms.push(transform);
        self.lists
            .commands
            .push(command_builder(instance_index, vertex_offset));
    }
    fn add_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
        blend: DirectBlend,
    ) {
        let texture = as_texture(&bitmap);

        let mut matrix = transform.matrix;
        pixel_snapping.apply(&mut matrix);
        matrix *= Matrix::scale(region.width() as f32, region.height() as f32);

        let vertices: &[PosUvVertex] = {
            let (u0, u1, v0, v1) = (
                region.x_min as f32 / texture.texture.width() as f32,
                region.x_max as f32 / texture.texture.width() as f32,
                region.y_min as f32 / texture.texture.height() as f32,
                region.y_max as f32 / texture.texture.height() as f32,
            );
            &[
                PosUvVertex::new(0.0, 0.0, u0, v0),
                PosUvVertex::new(1.0, 0.0, u1, v0),
                PosUvVertex::new(1.0, 1.0, u1, v1),
                PosUvVertex::new(0.0, 1.0, u0, v1),
            ]
        };

        let footprint = Footprint {
            reads_below: self.reads_below(blend),
            ..self.quad_footprint(&matrix)
        };
        self.add_to_current_with_vertices(
            matrix,
            transform.tz,
            transform.color_transform,
            Some(vertices),
            footprint,
            |instance_index, vertex_offset| DrawCommand::RenderBitmap {
                bitmap,
                instance_index,
                vertex_offset,
                smoothing,
                blend_mode: blend,
                render_stage3d: false,
            },
        );
    }

    fn add_shape(&mut self, shape: ShapeHandle, transform: Transform, blend: DirectBlend) {
        let footprint = Footprint {
            region: self.footprint(&transform.matrix, as_mesh(&shape).bounds),
            reads_below: self.reads_below(blend),
        };
        self.add_to_current(
            transform.matrix,
            transform.tz,
            transform.color_transform,
            footprint,
            |instance_index| DrawCommand::RenderShape {
                shape,
                instance_index,
                blend,
            },
        );
    }

    fn direct_blend(
        &self,
        commands: &CommandList,
        blend_mode: &RenderBlendMode,
    ) -> Option<DirectBlend> {
        let blend = DirectBlend::for_layer(blend_mode, true)?;
        match commands.commands.as_slice() {
            [Command::RenderShape { shape, .. }] if as_mesh(shape).flat => {}
            [Command::RenderBitmap { .. }] => {}
            _ => return None,
        }
        (!matches!(blend, DirectBlend::Complex(_))
            || self.parent_copy_region(&commands.commands[0]).is_some())
        .then_some(blend)
    }

    fn try_blend_directly(
        &mut self,
        commands: &mut CommandList,
        blend_mode: &RenderBlendMode,
    ) -> bool {
        let Some(blend) = self.direct_blend(commands, blend_mode) else {
            return false;
        };
        if let DirectBlend::Complex(_) = blend {
            let region = self
                .parent_copy_region(&commands.commands[0])
                .expect("direct_blend checked it");
            crate::stats::count(&crate::stats::BLEND_LAYERS_DIRECT);
            if region.is_empty() {
                return true;
            }
            if self.reads_below(blend)
                && let Some(block) = &mut self.masked
            {
                block.items.push(MaskedItem::Copy(region));
                block.reads_below = true;
            }
        } else {
            crate::stats::count(&crate::stats::BLEND_LAYERS_DIRECT);
        }
        match commands.commands.pop() {
            Some(Command::RenderShape { shape, transform }) => {
                self.add_shape(shape, transform, blend);
            }
            Some(Command::RenderBitmap {
                bitmap,
                transform,
                smoothing,
                pixel_snapping,
                region,
            }) => {
                self.add_bitmap(bitmap, transform, smoothing, pixel_snapping, region, blend);
            }
            _ => unreachable!("matched above"),
        }
        true
    }

    /// A blend layer whose content can be drawn in a shared page: one that isn't
    /// drawn directly, has a layer of its own size and nothing in its content
    /// that reads or makes other layers. Its footprint must not touch the
    /// target's edge, where it's clipped, so the content stays inside its slot.
    fn atlas_candidate(
        &self,
        commands: &CommandList,
        blend_mode: &RenderBlendMode,
    ) -> Option<(LayerRect, PixelRegion, DirectBlend)> {
        if self.direct_blend(commands, blend_mode).is_some()
            || commands.commands.iter().any(|command| {
                matches!(
                    command,
                    Command::Blend(..)
                        | Command::RenderAlphaMask { .. }
                        | Command::RenderStage3D { .. }
                )
            })
        {
            return None;
        }
        let blend = DirectBlend::for_layer(blend_mode, false)?;
        let footprint = self.commands_footprint(commands);
        if footprint.x_min == 0
            || footprint.y_min == 0
            || footprint.x_max >= self.width
            || footprint.y_max >= self.height
        {
            return None;
        }
        let rect = self.layer_rect(blend_mode, commands, footprint)?;
        (rect.width <= LAYER_ATLAS_SIZE && rect.height <= LAYER_ATLAS_SIZE)
            .then_some((rect, footprint, blend))
    }

    /// Draws the content of the list's blend layers that can share a page into
    /// as few pages as fit them, so each costs a slot instead of a render pass.
    fn draw_layer_atlas(&mut self, commands: &mut CommandList) {
        let mut candidates = Vec::new();
        for command in &mut commands.commands {
            if let Command::Blend(content, blend_mode) = command {
                if let Some((rect, footprint, blend)) = self.atlas_candidate(content, blend_mode) {
                    candidates.push(AtlasCandidate {
                        index: self.atlas_layers.len(),
                        rect,
                        footprint,
                        blend,
                        content,
                    });
                }
                self.atlas_layers.push_back(None);
            }
        }
        if candidates.len() < 2 || crate::stats::sequential_draws() {
            return;
        }
        candidates.sort_by_key(|candidate| Reverse(candidate.rect.height));
        let mut page = Vec::new();
        let (mut x, mut y, mut shelf) = (0, 0, 0);
        for candidate in candidates {
            if x + candidate.rect.width > LAYER_ATLAS_SIZE {
                (x, y, shelf) = (0, y + shelf, 0);
            }
            if y + candidate.rect.height > LAYER_ATLAS_SIZE {
                self.draw_layer_atlas_page(mem::take(&mut page));
                (x, y, shelf) = (0, 0, 0);
            }
            let rect = candidate.rect;
            page.push(PlacedLayer {
                index: candidate.index,
                rect,
                footprint: candidate.footprint,
                blend: candidate.blend,
                content: mem::take(candidate.content),
                slot: (x, y),
            });
            x += rect.width;
            shelf = shelf.max(rect.height);
        }
        self.draw_layer_atlas_page(page);
    }

    fn draw_layer_atlas_page(&mut self, mut page: Vec<PlacedLayer>) {
        let used = |end: u32| {
            end.next_power_of_two()
                .clamp(LAYER_SIZE_STEP, LAYER_ATLAS_SIZE)
        };
        let width = used(
            page.iter()
                .map(|layer| layer.slot.0 + layer.rect.width)
                .max()
                .unwrap_or(0),
        );
        let height = used(
            page.iter()
                .map(|layer| layer.slot.1 + layer.rect.height)
                .max()
                .unwrap_or(0),
        );
        let mut commands = CommandList::new();
        for layer in &mut page {
            translate_commands(
                &mut layer.content,
                Twips::from_pixels_i32(layer.slot.0 as i32 - layer.rect.x as i32),
                Twips::from_pixels_i32(layer.slot.1 as i32 - layer.rect.y as i32),
            );
            commands.commands.append(&mut layer.content.commands);
        }
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            width,
            height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let target = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            commands,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        target.ensure_cleared(self.draw_encoder);
        crate::backend::submit_if_too_many_passes(
            self.descriptors,
            self.staging_belt,
            self.draw_encoder.recorder,
        );
        let texture = Arc::new(target.take_color_texture());
        let binds = self
            .descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.descriptors.bind_layouts.bitmap,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(
                            self.descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
                label: None,
            });
        for layer in page {
            self.atlas_layers[layer.index] = Some(AtlasLayer {
                texture: texture.clone(),
                binds: binds.clone(),
                size: (width, height),
                slot: layer.slot,
                rect: layer.rect,
                footprint: layer.footprint,
                blend: layer.blend,
            });
        }
    }

    /// Composites a layer from its page, as `blend` composites one from its own texture.
    fn composite_atlas_layer(&mut self, layer: AtlasLayer) {
        let AtlasLayer {
            texture,
            binds,
            size: (width, height),
            slot: (x, y),
            rect,
            footprint,
            blend,
        } = layer;
        let matrix = Matrix::translate(
            Twips::from_pixels_i32(rect.x as i32),
            Twips::from_pixels_i32(rect.y as i32),
        ) * Matrix::scale(rect.width as f32, rect.height as f32);
        let (u0, u1, v0, v1) = (
            x as f32 / width as f32,
            (x + rect.width) as f32 / width as f32,
            y as f32 / height as f32,
            (y + rect.height) as f32 / height as f32,
        );
        let vertices = [
            PosUvVertex::new(0.0, 0.0, u0, v0),
            PosUvVertex::new(1.0, 0.0, u1, v0),
            PosUvVertex::new(1.0, 1.0, u1, v1),
            PosUvVertex::new(0.0, 1.0, u0, v1),
        ];
        let reads_below = self.reads_below(blend);
        if let (true, Some(block)) = (reads_below, &mut self.masked) {
            block.items.push(MaskedItem::Copy(footprint));
            block.reads_below = true;
        }
        self.add_to_current_with_vertices(
            matrix,
            0.0,
            ColorTransform::default(),
            Some(&vertices),
            Footprint {
                region: footprint,
                reads_below,
            },
            |instance_index, vertex_offset| DrawCommand::RenderTexture {
                _texture: texture,
                binds,
                instance_index,
                vertex_offset,
                blend_mode: blend,
            },
        );
    }

    fn reads_below(&self, blend: DirectBlend) -> bool {
        matches!(blend, DirectBlend::Complex(_)) && self.descriptors.fetch_blend.is_none()
    }

    fn parent_copy_region(&self, command: &Command) -> Option<PixelRegion> {
        let bounds = match command {
            Command::RenderShape { shape, transform } => {
                if transform.perspective_projection.is_some() {
                    return None;
                }
                transform.matrix * as_mesh(shape).bounds
            }
            Command::RenderBitmap {
                transform,
                pixel_snapping,
                region,
                ..
            } => {
                if transform.perspective_projection.is_some() {
                    return None;
                }
                let mut matrix = transform.matrix;
                pixel_snapping.apply(&mut matrix);
                matrix
                    * swf::Rectangle {
                        x_min: Twips::ZERO,
                        y_min: Twips::ZERO,
                        x_max: Twips::from_pixels(region.width().into()),
                        y_max: Twips::from_pixels(region.height().into()),
                    }
            }
            _ => return None,
        };
        let mut region = PixelRegion::from(bounds);
        region.x_min = region.x_min.saturating_sub(1);
        region.y_min = region.y_min.saturating_sub(1);
        region.x_max += 1;
        region.y_max += 1;
        region.clamp(self.width, self.height);
        Some(region)
    }
}

impl CommandHandler for WgpuCommandHandler<'_, '_> {
    fn blend(&mut self, mut commands: CommandList, blend_mode: RenderBlendMode) {
        crate::stats::count(
            &crate::stats::BLEND_LAYERS[match &blend_mode {
                RenderBlendMode::Builtin(mode) => *mode as usize,
                RenderBlendMode::Shader(_) => 15,
            }],
        );
        if let Some(Some(layer)) = self.atlas_layers.pop_front() {
            self.composite_atlas_layer(layer);
            return;
        }
        if self.try_blend_directly(&mut commands, &blend_mode) {
            return;
        }
        // Dual-source multiply blends each sample with its own pixels below, which changes a layer's
        // multisampled edges, so layers multiply through the parent copy like the other complex modes.
        let direct = DirectBlend::for_layer(&blend_mode, false);
        let footprint = self.commands_footprint(&commands);
        let layer_rect = self.layer_rect(&blend_mode, &commands, footprint);
        if let Some(rect) = layer_rect {
            translate_commands(
                &mut commands,
                -Twips::from_pixels_i32(rect.x as i32),
                -Twips::from_pixels_i32(rect.y as i32),
            );
        }
        let (surface_width, surface_height) =
            layer_rect.map_or((self.width, self.height), |rect| (rect.width, rect.height));
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            surface_width,
            surface_height,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let target_layer = if let RenderBlendMode::Builtin(BlendMode::Layer) = &blend_mode {
            LayerRef::Current
        } else {
            self.nearest_layer
        };
        let blend_type = BlendType::from(blend_mode);
        let clear_color = blend_type.default_color();
        let target = surface.draw_commands(
            RenderTargetMode::FreshWithColor(clear_color),
            self.descriptors,
            self.meshes,
            commands,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            target_layer,
            self.texture_pool,
        );
        target.ensure_cleared(self.draw_encoder);
        crate::backend::submit_if_too_many_passes(
            self.descriptors,
            self.staging_belt,
            self.draw_encoder.recorder,
        );

        // We currently do not support shader blends in masks. In order not to
        // break other parts of the scene, we just fall back to a normal blend.
        //
        // TODO Add support for shader blends in masks.
        let is_shader_blend_in_mask =
            self.num_masks > 0 && matches!(blend_type, BlendType::Shader(_));
        let direct = if is_shader_blend_in_mask {
            Some(DirectBlend::NORMAL)
        } else {
            direct
        };

        match direct {
            Some(blend_mode) => {
                let origin = layer_rect.map_or(Matrix::IDENTITY, |rect| {
                    Matrix::translate(
                        Twips::from_pixels_i32(rect.x as i32),
                        Twips::from_pixels_i32(rect.y as i32),
                    )
                });
                let transform = Transform {
                    matrix: origin * Matrix::scale(target.width() as f32, target.height() as f32),
                    tz: 0.0,
                    color_transform: Default::default(),
                    perspective_projection: None,
                };
                let texture = target.take_color_texture();
                let bind_group =
                    self.descriptors
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            layout: &self.descriptors.bind_layouts.bitmap,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(texture.view()),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(
                                        self.descriptors.bitmap_samplers.get_sampler(false, false),
                                    ),
                                },
                            ],
                            label: None,
                        });
                let reads_below = self.reads_below(blend_mode);
                if reads_below && footprint.is_empty() {
                    return;
                }
                if let (true, Some(block)) = (reads_below, &mut self.masked) {
                    block.items.push(MaskedItem::Copy(footprint));
                    block.reads_below = true;
                }
                let footprint = Footprint {
                    region: footprint,
                    reads_below,
                };
                self.add_to_current(
                    transform.matrix,
                    transform.tz,
                    transform.color_transform,
                    footprint,
                    |instance_index| DrawCommand::RenderTexture {
                        _texture: Arc::new(texture),
                        binds: bind_group,
                        instance_index,
                        vertex_offset: None,
                        blend_mode,
                    },
                );
            }
            None => {
                // Alpha and Erase change the nearest layer, and shaders may
                // change pixels the layer doesn't cover.
                let region = match blend_type {
                    BlendType::Complex(ComplexBlend::Alpha | ComplexBlend::Erase)
                    | BlendType::Shader(_) => None,
                    _ => Some(footprint),
                };
                let chunk_blend_mode = match blend_type {
                    BlendType::Complex(complex) => ChunkBlendMode::Complex(complex),
                    BlendType::Shader(shader) => ChunkBlendMode::Shader(shader),
                    _ => unreachable!(),
                };
                let chunk = Chunk::Blend {
                    texture: target.take_color_texture(),
                    blend_mode: chunk_blend_mode,
                    needs_stencil: self.num_masks > 0,
                    region: layer_rect,
                };
                if let Some(block) = &mut self.masked {
                    block.regions.push(
                        region.unwrap_or(PixelRegion::for_whole_size(self.width, self.height)),
                    );
                    block.reads_below = true;
                    block.items.push(MaskedItem::Blend(chunk));
                } else if let Some(region) = region {
                    self.add_to_batch(
                        self.width,
                        self.height,
                        &[region],
                        true,
                        None,
                        BatchItem::Blend(chunk),
                    );
                } else {
                    self.flush_batch();
                    self.flush_current();
                    self.lists.chunks.push(chunk);
                    self.needs_stencil = false;
                }
            }
        }
    }

    fn render_bitmap(
        &mut self,
        bitmap: BitmapHandle,
        transform: Transform,
        smoothing: bool,
        pixel_snapping: PixelSnapping,
        region: PixelRegion,
    ) {
        self.add_bitmap(
            bitmap,
            transform,
            smoothing,
            pixel_snapping,
            region,
            DirectBlend::NORMAL,
        );
    }

    fn render_stage3d(&mut self, bitmap: BitmapHandle, transform: Transform) {
        let mut matrix = transform.matrix;
        {
            let texture = as_texture(&bitmap);
            matrix *= Matrix::scale(
                texture.texture.width() as f32,
                texture.texture.height() as f32,
            );
        }
        let footprint = self.quad_footprint(&matrix);
        self.add_to_current(
            matrix,
            transform.tz,
            transform.color_transform,
            footprint,
            |instance_index| DrawCommand::RenderBitmap {
                bitmap,
                instance_index,
                vertex_offset: None,
                smoothing: false,
                blend_mode: DirectBlend::NORMAL,
                render_stage3d: true,
            },
        );
    }

    fn render_shape(&mut self, shape: ShapeHandle, transform: Transform) {
        self.add_shape(shape, transform, DirectBlend::NORMAL);
    }

    fn draw_rect(&mut self, color: Color, matrix: Matrix) {
        let footprint = self.quad_footprint(&matrix);
        self.add_to_current(
            matrix,
            0.0,
            ColorTransform::multiply_from(color),
            footprint,
            |instance_index| DrawCommand::DrawRect { instance_index },
        );
    }

    fn draw_line(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;
            let footprint = self.quad_footprint(&matrix);
            self.add_to_current(
                matrix,
                0.0,
                ColorTransform::multiply_from(color),
                footprint,
                |instance_index| DrawCommand::DrawLine { instance_index },
            );
        }
    }

    fn draw_line_rect(&mut self, color: Color, mut matrix: Matrix) {
        if self.emulate_lines {
            let mut cl = CommandList::new();
            emulate_line_rect(&mut cl, color, matrix);
            cl.execute(self);
        } else {
            matrix.tx += Twips::HALF_PX;
            matrix.ty += Twips::HALF_PX;
            let footprint = self.quad_footprint(&matrix);
            self.add_to_current(
                matrix,
                0.0,
                ColorTransform::multiply_from(color),
                footprint,
                |instance_index| DrawCommand::DrawLineRect { instance_index },
            );
        }
    }

    fn push_mask(&mut self) {
        self.num_masks += 1;
        self.masked
            .get_or_insert_with(|| self.batch.masked_block())
            .items
            .push(MaskedItem::Mask(DrawCommand::PushMask));
    }

    fn activate_mask(&mut self) {
        self.record_mask(DrawCommand::ActivateMask);
    }

    fn deactivate_mask(&mut self) {
        self.record_mask(DrawCommand::DeactivateMask);
    }

    fn pop_mask(&mut self) {
        self.num_masks -= 1;
        self.record_mask(DrawCommand::PopMask);
        if self.num_masks == 0 {
            self.finish_masked_block();
        }
    }

    fn render_alpha_mask(&mut self, maskee_commands: CommandList, mask_commands: CommandList) {
        let surface = Surface::new(
            self.descriptors,
            self.quality,
            self.width,
            self.height,
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let maskee = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            maskee_commands,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        maskee.ensure_cleared(self.draw_encoder);
        let matrix = Matrix::scale(maskee.width() as f32, maskee.height() as f32);
        let maskee = maskee.take_color_texture();

        let mask = surface.draw_commands(
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            self.descriptors,
            self.meshes,
            mask_commands,
            self.staging_belt,
            self.dynamic_transforms,
            self.draw_encoder,
            LayerRef::None,
            self.texture_pool,
        );
        mask.ensure_cleared(self.draw_encoder);
        let mask = mask.take_color_texture();

        let binds = self
            .descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &self.descriptors.bind_layouts.alpha_mask,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(maskee.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(mask.view()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(
                            self.descriptors.bitmap_samplers.get_sampler(false, false),
                        ),
                    },
                ],
                label: None,
            });

        let footprint = self.quad_footprint(&matrix);
        self.add_to_current(
            matrix,
            0.0,
            Default::default(),
            footprint,
            |instance_index| DrawCommand::RenderAlphaMask {
                maskee: Box::new(maskee),
                mask: Box::new(mask),
                binds,
                instance_index,
            },
        );
    }
}
