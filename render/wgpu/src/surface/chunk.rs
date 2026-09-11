use super::target::PoolOrArcTexture;
use crate::blend::{ComplexBlend, DirectBlend};
use crate::mesh::{DrawType, as_mesh};
use crate::pipelines::{MultiplyPipelines, ShapePipeline};
use crate::{
    Descriptors, MaskState, Pipelines, PosColorVertex, PosUvVertex, PosVertex, as_texture,
};
use ruffle_render::backend::ShapeHandle;
use ruffle_render::bitmap::{BitmapHandle, PixelRegion};
use ruffle_render::pixel_bender::PixelBenderShaderHandle;
use std::ops::Range;
use std::sync::Arc;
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
                instances,
                vertex_offset,
                smoothing,
                blend_mode,
                render_stage3d,
            } => self.render_bitmap(
                render_pass,
                bitmap,
                instances,
                *smoothing,
                *blend_mode,
                *render_stage3d,
                *vertex_offset,
            ),
            DrawCommand::RenderTexture {
                _texture,
                binds,
                instances,
                vertex_offset,
                blend_mode,
            } => self.render_texture(render_pass, instances, *vertex_offset, binds, *blend_mode),
            DrawCommand::RenderShape {
                shape,
                instances,
                blend,
            } => self.render_shape(render_pass, shape, instances, *blend),
            DrawCommand::DrawRect { instances } => self.draw_rect(render_pass, instances),
            DrawCommand::DrawLine { instances } => self.draw_lines::<false>(render_pass, instances),
            DrawCommand::DrawLineRect { instances } => {
                self.draw_lines::<true>(render_pass, instances)
            }
            DrawCommand::PushMask => self.push_mask(render_pass),
            DrawCommand::ActivateMask => self.activate_mask(render_pass),
            DrawCommand::DeactivateMask => self.deactivate_mask(render_pass),
            DrawCommand::PopMask => self.pop_mask(render_pass),
            DrawCommand::RenderAlphaMask {
                maskee,
                mask,
                binds,
                instances,
            } => self.render_alpha_mask(render_pass, maskee, mask, binds, instances),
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
        instances: &Range<u32>,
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

        render_pass.draw_indexed(indices, base_vertex, instances.clone());
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_bitmap(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bitmap: &'encoder BitmapHandle,
        instances: &Range<u32>,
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
                instances,
            );
        }
    }

    pub fn render_texture(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        instances: &Range<u32>,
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
                instances,
            );
        }
    }

    pub fn render_shape(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        shape: &'encoder ShapeHandle,
        instances: &Range<u32>,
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
                        instances,
                    );
                } else {
                    self.draw::<PosUvVertex>(
                        render_pass,
                        &mesh.vertex_buffer,
                        vertex_offset,
                        &mesh.index_buffer,
                        mesh.index_format,
                        indices.clone(),
                        instances,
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
        instances: &Range<u32>,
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
            instances,
        );

        if cfg!(feature = "render_debug_labels") {
            render_pass.pop_debug_group();
        }
    }

    pub fn draw_rect(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        instances: &Range<u32>,
    ) {
        self.prep_color(render_pass, DirectBlend::NORMAL);

        self.draw::<PosColorVertex>(
            render_pass,
            &self.descriptors.quad.vertices_pos_color,
            0,
            &self.descriptors.quad.indices,
            wgpu::IndexFormat::Uint32,
            0..6,
            instances,
        );
    }

    pub fn draw_lines<const RECT: bool>(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        instances: &Range<u32>,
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
            instances,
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
        instances: Range<u32>,
        vertex_offset: Option<wgpu::BufferAddress>,
        smoothing: bool,
        blend_mode: DirectBlend,
        render_stage3d: bool,
    },
    RenderTexture {
        _texture: Arc<PoolOrArcTexture>,
        binds: wgpu::BindGroup,
        instances: Range<u32>,
        vertex_offset: Option<wgpu::BufferAddress>,
        blend_mode: DirectBlend,
    },
    RenderAlphaMask {
        maskee: Box<PoolOrArcTexture>,
        mask: Box<PoolOrArcTexture>,
        binds: wgpu::BindGroup,
        instances: Range<u32>,
    },
    RenderShape {
        shape: ShapeHandle,
        instances: Range<u32>,
        blend: DirectBlend,
    },
    DrawRect {
        instances: Range<u32>,
    },
    DrawLine {
        instances: Range<u32>,
    },
    DrawLineRect {
        instances: Range<u32>,
    },
    PushMask,
    ActivateMask,
    DeactivateMask,
    PopMask,
    Scissor(PixelRegion),
}

impl DrawCommand {
    /// A copy for drawing part of the same thing, if it holds nothing that can't be shared.
    pub(super) fn copy_for_part(&self) -> Option<DrawCommand> {
        Some(match self {
            DrawCommand::RenderBitmap {
                bitmap,
                instances,
                vertex_offset,
                smoothing,
                blend_mode,
                render_stage3d,
            } => DrawCommand::RenderBitmap {
                bitmap: bitmap.clone(),
                instances: instances.clone(),
                vertex_offset: *vertex_offset,
                smoothing: *smoothing,
                blend_mode: *blend_mode,
                render_stage3d: *render_stage3d,
            },
            DrawCommand::RenderTexture {
                _texture,
                binds,
                instances,
                vertex_offset,
                blend_mode,
            } => DrawCommand::RenderTexture {
                _texture: _texture.clone(),
                binds: binds.clone(),
                instances: instances.clone(),
                vertex_offset: *vertex_offset,
                blend_mode: *blend_mode,
            },
            DrawCommand::RenderShape {
                shape,
                instances,
                blend,
            } => DrawCommand::RenderShape {
                shape: shape.clone(),
                instances: instances.clone(),
                blend: *blend,
            },
            DrawCommand::DrawRect { instances } => DrawCommand::DrawRect {
                instances: instances.clone(),
            },
            DrawCommand::DrawLine { instances } => DrawCommand::DrawLine {
                instances: instances.clone(),
            },
            DrawCommand::DrawLineRect { instances } => DrawCommand::DrawLineRect {
                instances: instances.clone(),
            },
            _ => return None,
        })
    }

    pub(super) fn set_indices(&mut self, index: u32, offset: Option<wgpu::BufferAddress>) {
        match self {
            DrawCommand::RenderBitmap {
                instances,
                vertex_offset,
                ..
            }
            | DrawCommand::RenderTexture {
                instances,
                vertex_offset,
                ..
            } => {
                *instances = index..index + 1;
                *vertex_offset = offset;
            }
            DrawCommand::RenderAlphaMask { instances, .. }
            | DrawCommand::RenderShape { instances, .. }
            | DrawCommand::DrawRect { instances }
            | DrawCommand::DrawLine { instances }
            | DrawCommand::DrawLineRect { instances } => *instances = index..index + 1,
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
