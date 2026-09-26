use crate::descriptors::{Descriptors, Quad};
use crate::surface::{ChunkLists, DrawBatch};
use crate::{PosUvVertex, Transforms};
use ruffle_render::transform::Transform;
use std::ops::Range;

const MAX_TRANSFORMS_BYTES: u64 = 64 << 10;

pub struct ChunkBuffers {
    pub transforms: wgpu::Buffer,
    pub vertex_buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
    /// One for each surface being drawn: a blend layer's surface is drawn
    /// while its parent's lists are in use.
    lists: Vec<ChunkLists>,
    batches: Vec<DrawBatch>,
}

pub fn transforms_per_draw(limits: &wgpu::Limits) -> u64 {
    limits
        .max_uniform_buffer_binding_size
        .min(MAX_TRANSFORMS_BYTES)
        / size_of::<Transforms>() as u64
}

impl ChunkBuffers {
    pub fn new(descriptors: &Descriptors) -> Self {
        let transforms = descriptors.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: transforms_per_draw(&descriptors.limits) * size_of::<Transforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vertex_buffer = descriptors.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 1024,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = descriptors
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &descriptors.bind_layouts.transforms,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: transforms.as_entire_binding(),
                }],
            });
        Self {
            transforms,
            bind_group,
            vertex_buffer,
            lists: Vec::new(),
            batches: Vec::new(),
        }
    }

    pub fn take_lists(&mut self) -> ChunkLists {
        self.lists.pop().unwrap_or_default()
    }

    pub fn return_lists(&mut self, mut lists: ChunkLists) {
        lists.clear();
        self.lists.push(lists);
    }

    pub fn take_batch(&mut self) -> DrawBatch {
        self.batches.pop().unwrap_or_default()
    }

    pub fn return_batch(&mut self, batch: DrawBatch) {
        self.batches.push(batch);
    }

    pub fn drop_lists(&mut self) {
        self.lists = Vec::new();
        self.batches = Vec::new();
    }
}

#[derive(Default)]
pub struct ChunkBufferBuilder {
    pub(super) transforms: Vec<Transforms>,
    pub(super) quads: Vec<[PosUvVertex; 4]>,
}
impl ChunkBufferBuilder {
    pub(super) fn clear(&mut self) {
        self.transforms.clear();
        self.quads.clear();
    }
    pub(super) fn transform_fits(&self, buffers: &ChunkBuffers, start: usize) -> bool {
        ((self.transforms.len() - start + 1) * size_of::<Transforms>()) as u64
            <= buffers.transforms.size()
    }

    pub(super) fn add_transform(&mut self, start: usize, transform: Transform) -> u32 {
        let instance_index = (self.transforms.len() - start) as u32;
        let matrix = transform.matrix;
        let instance = Transforms {
            world_matrix: [
                [matrix.a, matrix.b, 0.0, 0.0],
                [matrix.c, matrix.d, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [
                    matrix.tx.to_pixels() as f32,
                    matrix.ty.to_pixels() as f32,
                    transform.tz as f32,
                    1.0,
                ],
            ],
            mult_color: transform.color_transform.mult_rgba_normalized(),
            add_color: transform.color_transform.add_rgba_normalized(),
        };
        self.transforms.push(instance);
        instance_index
    }

    pub(super) fn add_draw(
        &mut self,
        quads_start: usize,
        instance: u32,
        quad: &Quad,
        vertices: DrawVertices,
    ) -> DrawOffsets {
        let indices = match vertices {
            DrawVertices::Line => Quad::LINE,
            DrawVertices::RectLine => Quad::RECT_LINE,
            _ => Quad::INDICES,
        };
        let (buffers, vertices) = match vertices {
            DrawVertices::PosQuad => (DrawBuffers::Quad, quad.vertices_pos.clone()),
            DrawVertices::Line | DrawVertices::RectLine | DrawVertices::PosColorQuad => {
                (DrawBuffers::Quad, quad.vertices_pos_color.clone())
            }
            DrawVertices::PosUvQuad => (DrawBuffers::Quad, quad.vertices_pos_uv.clone()),
            DrawVertices::CustomPosUvQuad(quad) => {
                let offset = (self.quads.len() - quads_start) * size_of::<[PosUvVertex; 4]>();
                self.quads.push(quad);
                (
                    DrawBuffers::Chunk,
                    offset as u64..(offset + size_of::<[PosUvVertex; 4]>()) as u64,
                )
            }
        };
        DrawOffsets {
            buffers,
            indices,
            instances: instance..instance + 1,
            vertices,
        }
    }
    pub(super) fn copy_to(
        &self,
        buffers: &mut ChunkBuffers,
        device: &wgpu::Device,
        transforms: std::ops::Range<usize>,
        quads: std::ops::Range<usize>,
        staging_belt: &mut wgpu::util::StagingBelt,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        super::write_buffer(
            staging_belt,
            encoder,
            &buffers.transforms,
            bytemuck::cast_slice(&self.transforms[transforms]),
        );
        let vertices = bytemuck::cast_slice(&self.quads[quads]);
        if vertices.len() as u64 > buffers.vertex_buffer.size() {
            buffers.vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: create_debug_label!("Chunk vertices").as_deref(),
                size: vertices.len() as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        super::write_buffer(staging_belt, encoder, &buffers.vertex_buffer, vertices);
    }
}

#[derive(Clone, Copy)]
pub enum DrawVertices {
    PosQuad,
    Line,
    RectLine,
    PosColorQuad,
    PosUvQuad,
    CustomPosUvQuad([PosUvVertex; 4]),
}

#[derive(Clone, Debug)]
pub enum DrawBuffers {
    Quad,
    Chunk,
    Mesh(ruffle_render::backend::ShapeHandle),
}

#[derive(Clone, Debug)]
pub struct DrawOffsets {
    pub instances: std::ops::Range<u32>,
    pub vertices: Range<wgpu::BufferAddress>,
    pub buffers: DrawBuffers,
    pub indices: Range<u32>,
}

impl DrawBuffers {
    pub(super) fn same_as(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Quad, Self::Quad) | (Self::Chunk, Self::Chunk) => true,
            (Self::Mesh(a), Self::Mesh(b)) => std::sync::Arc::ptr_eq(&a.0, &b.0),
            _ => false,
        }
    }
}
