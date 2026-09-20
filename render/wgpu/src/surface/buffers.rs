use crate::descriptors::Descriptors;
use crate::surface::{ChunkLists, DrawBatch};
use crate::{PosUvVertex, Transforms};
use std::cell::RefCell;
use std::mem;

const MAX_TRANSFORMS_BYTES: u64 = 64 << 10;

pub struct ChunkBuffers {
    pub transforms: wgpu::Buffer,
    pub vertex_buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
    /// One for each surface being drawn: a blend layer's surface is drawn
    /// while its parent's lists are in use.
    lists: RefCell<Vec<ChunkLists>>,
    batches: RefCell<Vec<DrawBatch>>,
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
            size: (mem::size_of::<PosUvVertex>() as u64
                * 4
                * transforms_per_draw(&descriptors.limits))
            .min(descriptors.limits.max_buffer_size),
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
            lists: RefCell::default(),
            batches: RefCell::default(),
        }
    }

    pub fn take_lists(&self) -> ChunkLists {
        self.lists.borrow_mut().pop().unwrap_or_default()
    }

    pub fn return_lists(&self, mut lists: ChunkLists) {
        lists.clear();
        self.lists.borrow_mut().push(lists);
    }

    pub fn take_batch(&self) -> DrawBatch {
        self.batches.borrow_mut().pop().unwrap_or_default()
    }

    pub fn return_batch(&self, batch: DrawBatch) {
        self.batches.borrow_mut().push(batch);
    }

    pub fn drop_lists(&self) {
        self.lists.take();
        self.batches.take();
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
    pub(super) fn fits(
        &self,
        buffers: &ChunkBuffers,
        transforms_start: usize,
        quads_start: usize,
        quad: Option<&[PosUvVertex; 4]>,
    ) -> bool {
        let fits = |count: usize, size: usize, buffer: &wgpu::Buffer| {
            ((count + 1) * size) as wgpu::BufferAddress <= buffer.size()
        };
        let quad_size = size_of::<[PosUvVertex; 4]>();
        fits(
            self.transforms.len() - transforms_start,
            size_of::<Transforms>(),
            &buffers.transforms,
        ) && (quad.is_none()
            || fits(
                self.quads.len() - quads_start,
                quad_size,
                &buffers.vertex_buffer,
            ))
    }
    pub(super) fn add_draw(
        &mut self,
        transforms_start: usize,
        quads_start: usize,
        transform: Transforms,
        quad: Option<[PosUvVertex; 4]>,
    ) -> (u32, Option<wgpu::BufferAddress>) {
        let instances = (self.transforms.len() - transforms_start) as u32;
        let vertex_offset = quad.map(|quad| {
            let offset = (self.quads.len() - quads_start) * size_of::<[PosUvVertex; 4]>();
            self.quads.push(quad);
            offset as wgpu::BufferAddress
        });
        self.transforms.push(transform);
        (instances, vertex_offset)
    }
    pub(super) fn copy_to(
        &self,
        buffers: &ChunkBuffers,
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
        super::write_buffer(
            staging_belt,
            encoder,
            &buffers.vertex_buffer,
            bytemuck::cast_slice(&self.quads[quads]),
        );
    }
}
