use super::buffers::{DrawBuffers, DrawOffsets};
use super::mask::MaskState;
use super::target::PoolOrArcTexture;
use crate::blend::{ComplexBlend, DirectBlend};
use crate::mesh::as_mesh;
use crate::pipelines::{MultiplyPipelines, ShapePipeline};
use crate::{Descriptors, Pipelines, PosColorVertex, PosUvVertex, PosVertex};
use ruffle_render::bitmap::{BitmapHandle, PixelRegion};
use ruffle_render::pixel_bender::PixelBenderShaderHandle;
use std::ops::Range;
use std::sync::Arc;
pub struct CommandRenderer<'encoder> {
    pipelines: &'encoder Pipelines,
    descriptors: &'encoder Descriptors,
    mask_state: MaskState,
    needs_stencil: bool,
    opaque_target: bool,
    chunk_vertices: Option<wgpu::BufferSlice<'encoder>>,
    parent_copy: Option<&'encoder wgpu::BindGroup>,
    pipeline: Option<&'encoder wgpu::RenderPipeline>,
    bind_group: Option<&'encoder wgpu::BindGroup>,
    parent_copy_bound: Option<(&'encoder wgpu::BindGroup, u32)>,
    vertex_buffer: Option<wgpu::BufferSlice<'encoder>>,
    index_buffer: Option<(&'encoder wgpu::Buffer, wgpu::IndexFormat)>,
    stencil_reference: Option<u32>,
}

impl<'encoder> CommandRenderer<'encoder> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pipelines: &'encoder Pipelines,
        descriptors: &'encoder Descriptors,
        chunk_vertices: Option<wgpu::BufferSlice<'encoder>>,
        mask_state: MaskState,
        needs_stencil: bool,
        opaque_target: bool,
        parent_copy: Option<&'encoder wgpu::BindGroup>,
    ) -> Self {
        Self {
            pipelines,
            mask_state,
            descriptors,
            needs_stencil,
            opaque_target,
            chunk_vertices,
            parent_copy,
            pipeline: None,
            bind_group: None,
            parent_copy_bound: None,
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

    fn bind_parent_copy(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        blend: DirectBlend,
    ) {
        if let DirectBlend::Complex(mode) = blend {
            let offset = DirectBlend::complex_direct_mode(mode)
                * self.descriptors.complex_direct_mode_stride;
            let binds = match &self.descriptors.fetch_blend {
                Some(binds) => binds,
                None => self
                    .parent_copy
                    .expect("A complex blend draw must follow a parent copy"),
            };
            if self.parent_copy_bound != Some((binds, offset)) {
                render_pass.set_bind_group(3, binds, &[offset]);
                self.parent_copy_bound = Some((binds, offset));
            }
        }
    }

    pub fn execute(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        command: &'encoder DrawCommand,
    ) {
        if self.needs_stencil
            && let Some(reference) = self.mask_state.stencil_reference()
        {
            self.set_stencil_reference(render_pass, reference);
        }

        match command {
            DrawCommand::Draw { material, offsets } => self.draw(render_pass, material, offsets),
            DrawCommand::SetMask(state) => self.mask_state = *state,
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
            self.set_pipeline(render_pass, pipeline.pipeline_for(self.mask_state.mode));
        } else {
            self.set_pipeline(render_pass, pipeline.stencilless_pipeline());
        }
    }

    fn prep_color(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>, blend: DirectBlend) {
        self.set_shape_pipeline(render_pass, self.pipelines.color(blend));
        self.bind_parent_copy(render_pass, blend);
    }

    fn prep_lines(&mut self, render_pass: &mut wgpu::RenderPass<'encoder>) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.lines.pipeline_for(self.mask_state.mode),
            );
        } else {
            self.set_pipeline(render_pass, self.pipelines.lines.stencilless_pipeline());
        }
    }

    fn prep_gradient(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
        blend: DirectBlend,
    ) {
        self.set_shape_pipeline(render_pass, self.pipelines.gradient(blend));
        self.set_bind_group(render_pass, bind_group);
        self.bind_parent_copy(render_pass, blend);
    }

    fn prep_bitmap(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
        blend: DirectBlend,
        render_stage3d: bool,
    ) {
        let pipeline = match (self.needs_stencil, render_stage3d) {
            (true, true) => &self.pipelines.bitmap_opaque_dummy_stencil,
            (true, false) => self
                .pipelines
                .bitmap(blend)
                .pipeline_for(self.mask_state.mode),
            (false, true) => &self.pipelines.bitmap_opaque,
            (false, false) => self.pipelines.bitmap(blend).stencilless_pipeline(),
        };
        self.set_pipeline(render_pass, pipeline);

        self.set_bind_group(render_pass, bind_group);
        self.bind_parent_copy(render_pass, blend);
    }

    fn prep_alpha_mask(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        bind_group: &'encoder wgpu::BindGroup,
    ) {
        if self.needs_stencil {
            self.set_pipeline(
                render_pass,
                self.pipelines.alpha_mask.pipeline_for(self.mask_state.mode),
            );
        } else {
            self.set_pipeline(
                render_pass,
                self.pipelines.alpha_mask.stencilless_pipeline(),
            );
        }

        self.set_bind_group(render_pass, bind_group);
    }

    fn draw(
        &mut self,
        render_pass: &mut wgpu::RenderPass<'encoder>,
        material: &'encoder DrawMaterial,
        offsets: &'encoder DrawOffsets,
    ) {
        let (stride, second) = match material {
            DrawMaterial::Texture {
                binds,
                blend,
                stage3d,
                ..
            } => {
                self.prep_bitmap(render_pass, binds, *blend, *stage3d);
                (
                    size_of::<PosUvVertex>(),
                    self.second_step(*blend).map(|p| &p.bitmap),
                )
            }
            DrawMaterial::Gradient { binds, blend } => {
                self.prep_gradient(render_pass, binds, *blend);
                (
                    size_of::<PosUvVertex>(),
                    self.second_step(*blend).map(|p| &p.gradient),
                )
            }
            DrawMaterial::Color(blend) => {
                self.prep_color(render_pass, *blend);
                (
                    size_of::<PosColorVertex>(),
                    self.second_step(*blend).map(|p| &p.color),
                )
            }
            DrawMaterial::Line => {
                self.prep_lines(render_pass);
                (size_of::<PosColorVertex>(), None)
            }
            DrawMaterial::AlphaMask { binds, .. } => {
                self.prep_alpha_mask(render_pass, binds);
                (size_of::<PosVertex>(), None)
            }
        };
        let quad = &self.descriptors.quad;
        let (vertex_buffer, index_buffer, index_format) = match &offsets.buffers {
            DrawBuffers::Quad => (
                quad.vertex_buffer.slice(..),
                &quad.index_buffer,
                wgpu::IndexFormat::Uint32,
            ),
            DrawBuffers::Chunk => (
                self.chunk_vertices.expect("Chunk vertices were uploaded"),
                &quad.index_buffer,
                wgpu::IndexFormat::Uint32,
            ),
            DrawBuffers::Mesh(handle) => {
                let mesh = as_mesh(handle);
                (
                    mesh.vertex_buffer.slice(..),
                    &mesh.index_buffer,
                    mesh.index_format,
                )
            }
        };
        let (vertices, base_vertex) = if self.descriptors.base_vertex {
            let base_vertex = offsets.vertices.start / stride as u64;
            (vertex_buffer, base_vertex as i32)
        } else {
            (vertex_buffer.slice(offsets.vertices.start..), 0)
        };
        if self.vertex_buffer != Some(vertices) {
            render_pass.set_vertex_buffer(0, vertices);
            self.vertex_buffer = Some(vertices);
        }
        if self.index_buffer != Some((index_buffer, index_format)) {
            render_pass.set_index_buffer(index_buffer.slice(..), index_format);
            self.index_buffer = Some((index_buffer, index_format));
        }

        render_pass.draw_indexed(
            offsets.indices.clone(),
            base_vertex,
            offsets.instances.clone(),
        );
        if let Some(second) = second {
            self.set_shape_pipeline(render_pass, second);
            render_pass.draw_indexed(
                offsets.indices.clone(),
                base_vertex,
                offsets.instances.clone(),
            );
        }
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

#[derive(Clone, Debug)]
pub enum DrawTexture {
    Bitmap { _handle: BitmapHandle },
    Layer { _texture: Arc<PoolOrArcTexture> },
}

#[derive(Clone, Debug)]
pub enum DrawMaterial {
    Texture {
        _texture: Option<DrawTexture>,
        binds: wgpu::BindGroup,
        blend: DirectBlend,
        stage3d: bool,
    },
    AlphaMask {
        _textures: Arc<[PoolOrArcTexture; 2]>,
        binds: wgpu::BindGroup,
    },
    Color(DirectBlend),
    Gradient {
        binds: wgpu::BindGroup,
        blend: DirectBlend,
    },
    Line,
}

#[derive(Debug)]
pub enum DrawCommand {
    Draw {
        material: DrawMaterial,
        offsets: DrawOffsets,
    },
    SetMask(MaskState),
    Scissor(PixelRegion),
}
impl DrawCommand {
    pub fn try_merge(&mut self, other: &Self) -> bool {
        let (
            Self::Draw { material, offsets },
            Self::Draw {
                material: next,
                offsets: other,
            },
        ) = (self, other)
        else {
            return false;
        };
        if offsets.instances.end != other.instances.start
            || offsets.vertices != other.vertices
            || offsets.indices != other.indices
            || !offsets.buffers.same_as(&other.buffers)
            || !material.can_instance_with(next)
        {
            return false;
        }
        offsets.instances.end = other.instances.end;
        true
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Draw { material, .. } => match material {
                DrawMaterial::Texture { .. } => "render texture",
                DrawMaterial::AlphaMask { .. } => "render alpha mask",
                DrawMaterial::Color(_) => "draw color",
                DrawMaterial::Gradient { .. } => "draw gradient",
                DrawMaterial::Line => "draw line",
            },
            Self::SetMask(_) => "set mask state",
            Self::Scissor(_) => "scissor",
        }
    }
}

impl DrawMaterial {
    fn can_instance_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Color(DirectBlend::Trivial(a)), Self::Color(DirectBlend::Trivial(b))) => a == b,
            (Self::Line, Self::Line) => true,
            (
                Self::Gradient {
                    binds: a,
                    blend: DirectBlend::Trivial(ab),
                },
                Self::Gradient {
                    binds: b,
                    blend: DirectBlend::Trivial(bb),
                },
            ) => a == b && ab == bb,
            (
                Self::Texture {
                    binds: a,
                    blend: DirectBlend::Trivial(ab),
                    stage3d: a3,
                    ..
                },
                Self::Texture {
                    binds: b,
                    blend: DirectBlend::Trivial(bb),
                    stage3d: b3,
                    ..
                },
            ) => a == b && ab == bb && a3 == b3,
            (Self::AlphaMask { binds: a, .. }, Self::AlphaMask { binds: b, .. }) => a == b,
            _ => false,
        }
    }
}
