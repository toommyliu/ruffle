use crate::descriptors::Descriptors;
use crate::globals::Globals;
use fnv::FnvHashMap;
use std::fmt::{Debug, Formatter};
use std::ops::Deref;
use std::sync::{Arc, Mutex, Weak};

type PoolInner<T> = Mutex<Vec<T>>;
type Constructor<Type, Description> = Box<dyn Fn(&Descriptors, &Description) -> Type>;

#[derive(Debug, Default)]
pub struct TexturePool {
    pools: FnvHashMap<TextureKey, BufferPool<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible>>,
    globals_cache: FnvHashMap<GlobalsKey, Arc<Globals>>,
    frame: u64,
    last_used: FnvHashMap<TextureKey, u64>,
    globals_last_used: FnvHashMap<GlobalsKey, u64>,
}

impl TexturePool {
    pub fn new() -> Self {
        Default::default()
    }

    pub fn get_texture(
        &mut self,
        descriptors: &Descriptors,
        size: wgpu::Extent3d,
        usage: wgpu::TextureUsages,
        format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible> {
        let key = TextureKey {
            size,
            usage,
            format,
            sample_count,
        };
        self.last_used.insert(key, self.frame);
        let pool = self.pools.entry(key).or_insert_with(|| {
            let label = if cfg!(feature = "render_debug_labels") {
                use std::sync::atomic::{AtomicU32, Ordering};
                static ID_COUNT: AtomicU32 = AtomicU32::new(0);
                let id = ID_COUNT.fetch_add(1, Ordering::Relaxed);
                create_debug_label!("Pooled texture {}", id)
            } else {
                None
            };
            BufferPool::new(Box::new(move |descriptors, _description| {
                crate::stats::count(&crate::stats::POOL_TEXTURES_CREATED);
                let texture = descriptors.device.create_texture(&wgpu::TextureDescriptor {
                    label: label.as_deref(),
                    size,
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    view_formats: &[],
                    usage,
                });
                let view = texture.create_view(&Default::default());
                (texture, view)
            }))
        });
        pool.take(descriptors, AlwaysCompatible)
    }

    pub fn get_globals(
        &mut self,
        descriptors: &Descriptors,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Arc<Globals> {
        let key = GlobalsKey {
            viewport_width,
            viewport_height,
        };
        self.globals_last_used.insert(key, self.frame);
        self.globals_cache
            .entry(key)
            .or_insert_with(|| {
                Arc::new(Globals::new(
                    &descriptors.device,
                    &descriptors.bind_layouts.globals,
                    viewport_width,
                    viewport_height,
                ))
            })
            .clone()
    }

    pub fn idle_bytes(&self) -> u64 {
        self.pools
            .iter()
            .map(|(key, pool)| key.bytes() * pool.len() as u64)
            .sum()
    }

    pub fn end_frame(&mut self, max_idle_frames: u64, max_idle_bytes: u64) {
        let frame = self.frame;
        let fresh = |last: &u64| frame - *last <= max_idle_frames;
        let mut idle: Vec<_> = self
            .last_used
            .iter()
            .filter(|(_, last)| **last != frame)
            .map(|(key, last)| (*last, *key))
            .collect();
        idle.sort_unstable_by_key(|(last, _)| std::cmp::Reverse(*last));
        let mut kept_bytes = 0;
        for (last, key) in idle {
            kept_bytes += self
                .pools
                .get(&key)
                .map_or(0, |pool| key.bytes() * pool.len() as u64);
            if !fresh(&last) || kept_bytes > max_idle_bytes {
                self.last_used.remove(&key);
            }
        }
        self.pools.retain(|key, pool| {
            let used = self.last_used.contains_key(key);
            if !used {
                pool.destroy_available();
            }
            used
        });
        self.globals_last_used.retain(|_, last| fresh(last));
        self.globals_cache
            .retain(|key, _| self.globals_last_used.contains_key(key));
        self.frame += 1;
    }

    pub fn clear(&mut self) {
        self.destroy_idle_textures();
        *self = Self::new();
    }

    pub fn destroy_idle_textures(&self) {
        for pool in self.pools.values() {
            pool.destroy_available();
        }
    }
}

impl<Description: BufferDescription> BufferPool<(wgpu::Texture, wgpu::TextureView), Description> {
    fn destroy_available(&self) {
        for ((texture, _), _) in self.take_available() {
            texture.destroy();
        }
    }
}

impl<Description: BufferDescription> BufferPool<wgpu::Buffer, Description> {
    pub fn destroy_available(&self) {
        for (buffer, _) in self.take_available() {
            buffer.destroy();
        }
    }
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct TextureKey {
    size: wgpu::Extent3d,
    usage: wgpu::TextureUsages,
    format: wgpu::TextureFormat,
    sample_count: u32,
}

impl TextureKey {
    fn bytes(&self) -> u64 {
        let texel = self.format.block_copy_size(None).unwrap_or(4);
        u64::from(self.size.width)
            * u64::from(self.size.height)
            * u64::from(texel)
            * u64::from(self.sample_count)
    }
}

#[derive(Copy, Clone, Debug, Hash, Eq, PartialEq)]
struct GlobalsKey {
    viewport_width: u32,
    viewport_height: u32,
}

pub trait BufferDescription: Clone + Debug {
    type Cost: Ord;

    /// If the potential buffer represented by this description (`self`)
    /// fits another existing buffer and its description (`other`),
    /// return the cost to use that buffer instead of making a new one.
    ///
    /// Cost is an arbitrary unit, but lower is better.
    /// None means that the other buffer cannot be used in place of this one.
    fn cost_to_use(&self, other: &Self) -> Option<Self::Cost>;
}

#[derive(Clone, Debug)]
pub struct AlwaysCompatible;

impl BufferDescription for AlwaysCompatible {
    type Cost = ();

    fn cost_to_use(&self, _other: &Self) -> Option<()> {
        Some(())
    }
}

pub struct BufferPool<Type, Description: BufferDescription> {
    available: Arc<PoolInner<(Type, Description)>>,
    constructor: Constructor<Type, Description>,
}

impl<Type, Description: BufferDescription> Debug for BufferPool<Type, Description> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferPool").finish()
    }
}

impl<Type, Description: BufferDescription> BufferPool<Type, Description> {
    pub fn new(constructor: Constructor<Type, Description>) -> Self {
        Self {
            available: Arc::new(Mutex::new(vec![])),
            constructor,
        }
    }

    pub fn len(&self) -> usize {
        self.available
            .lock()
            .expect("Should not be able to lock recursively")
            .len()
    }

    fn take_available(&self) -> Vec<(Type, Description)> {
        std::mem::take(
            &mut *self
                .available
                .lock()
                .expect("Should not be able to lock recursively"),
        )
    }

    pub fn take(
        &self,
        descriptors: &Descriptors,
        description: Description,
    ) -> PoolEntry<Type, Description> {
        let mut guard = self
            .available
            .lock()
            .expect("Should not be able to lock recursively");
        let mut best: Option<(Description::Cost, usize)> = None;
        for i in 0..guard.len() {
            if let Some(cost) = description.cost_to_use(&guard[i].1) {
                if let Some(best) = &mut best {
                    if best.0 > cost {
                        *best = (cost, i);
                    }
                } else if best.is_none() {
                    best = Some((cost, i));
                }
            }
        }

        let (item, used_description) = if let Some((_, best)) = best {
            guard.swap_remove(best)
        } else {
            let item = (self.constructor)(descriptors, &description);
            (item, description)
        };
        PoolEntry {
            item: Some(item),
            description: used_description,
            pool: Arc::downgrade(&self.available),
        }
    }
}

pub struct PoolEntry<Type, Description: BufferDescription> {
    item: Option<Type>,
    description: Description,
    pool: Weak<PoolInner<(Type, Description)>>,
}

impl<Type, Description: BufferDescription> Debug for PoolEntry<Type, Description>
where
    Type: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PoolEntry").field(&self.item).finish()
    }
}

impl<Type, Description: BufferDescription> Drop for PoolEntry<Type, Description> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take()
            && let Some(pool) = self.pool.upgrade()
        {
            pool.lock()
                .expect("Should not be able to lock recursively")
                .push((item, self.description.clone()))
        }
    }
}

impl<Type, Description: BufferDescription> Deref for PoolEntry<Type, Description> {
    type Target = Type;

    fn deref(&self) -> &Self::Target {
        self.item.as_ref().expect("Item should exist until dropped")
    }
}

const MAX_FILTER_GROUPS: usize = 4096;

const MAX_PENDING_BYTES: u64 = 64 * 1024;

/// Uniforms and vertices needed only by the frame being recorded, written
/// through a staging belt at increasing offsets of one buffer. wgpu's WebGPU
/// backend doesn't destroy a dropped buffer, so a buffer made for each of them
/// keeps its shared memory in the browser's GPU process until the JavaScript
/// collector finds it.
#[derive(Debug)]
pub struct FrameUploads {
    belt: wgpu::util::StagingBelt,
    encoder: Option<wgpu::CommandEncoder>,
    buffer: wgpu::Buffer,
    used: u64,
    pending: Vec<u8>,
    pending_start: u64,
    retired: Vec<wgpu::Buffer>,
    filter_groups: FnvHashMap<FilterGroupKey, wgpu::BindGroup>,
    last_filter_groups: FnvHashMap<FilterGroupKey, wgpu::BindGroup>,
}

#[derive(Debug, PartialEq, Eq, Hash)]
enum FilterGroupKey {
    Textures {
        layout: wgpu::BindGroupLayout,
        source: wgpu::TextureView,
        sampler: wgpu::Sampler,
        blurred: Option<wgpu::TextureView>,
    },
    Uniforms {
        layout: wgpu::BindGroupLayout,
        buffer: wgpu::Buffer,
        size: u64,
    },
}

impl FrameUploads {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: Self::create(device, 256 * 1024),
            belt: wgpu::util::StagingBelt::new(device.clone(), 65536),
            encoder: None,
            used: 0,
            pending: Vec::new(),
            pending_start: 0,
            retired: Vec::new(),
            filter_groups: FnvHashMap::default(),
            last_filter_groups: FnvHashMap::default(),
        }
    }

    fn create(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: create_debug_label!("Scratch buffer").as_deref(),
            size,
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn write(
        &mut self,
        device: &wgpu::Device,
        data: &[u8],
        alignment: u64,
    ) -> (wgpu::Buffer, u64) {
        self.write_range(device, data, alignment, data.len() as u64)
    }

    pub fn write_range(
        &mut self,
        device: &wgpu::Device,
        data: &[u8],
        alignment: u64,
        binding_size: u64,
    ) -> (wgpu::Buffer, u64) {
        let mut offset = self.used.next_multiple_of(alignment);
        if offset + binding_size > self.buffer.size() {
            self.flush_pending(device);
            let size = (self.buffer.size() * 2)
                .max(binding_size.next_power_of_two())
                .min(device.limits().max_buffer_size)
                .min(u32::MAX as u64 & !3);
            let grown = Self::create(device, size);
            self.retired
                .push(std::mem::replace(&mut self.buffer, grown));
            offset = 0;
        }
        if data.is_empty() {
            return (self.buffer.clone(), offset);
        }
        let end = offset + data.len() as u64;
        if data.len() as u64 > MAX_PENDING_BYTES {
            self.flush_pending(device);
            self.copy(device, offset, data);
        } else {
            if self.pending.is_empty() || end - self.pending_start > MAX_PENDING_BYTES {
                self.flush_pending(device);
                self.pending_start = offset;
            }
            self.pending
                .resize((offset - self.pending_start) as usize, 0);
            self.pending.extend_from_slice(data);
        }
        self.used = end;
        (self.buffer.clone(), offset)
    }

    fn copy(&mut self, device: &wgpu::Device, offset: u64, data: &[u8]) {
        let Some(size) = wgpu::BufferSize::new(data.len() as u64) else {
            return;
        };
        let encoder = self
            .encoder
            .get_or_insert_with(|| device.create_command_encoder(&Default::default()));
        self.belt
            .write_buffer(encoder, &self.buffer, offset, size)
            .copy_from_slice(data);
    }

    fn flush_pending(&mut self, device: &wgpu::Device) {
        let mut pending = std::mem::take(&mut self.pending);
        pending.resize(pending.len().next_multiple_of(4), 0);
        self.copy(device, self.pending_start, &pending);
        pending.clear();
        self.pending = pending;
    }

    pub fn uniform(&mut self, descriptors: &Descriptors, data: &[u8]) -> UploadedRange {
        self.upload(
            &descriptors.device,
            data,
            descriptors
                .limits
                .min_uniform_buffer_offset_alignment
                .into(),
        )
    }

    pub fn vertices(&mut self, device: &wgpu::Device, data: &[u8]) -> UploadedRange {
        self.upload(device, data, wgpu::COPY_BUFFER_ALIGNMENT)
    }

    fn upload(&mut self, device: &wgpu::Device, data: &[u8], alignment: u64) -> UploadedRange {
        let (buffer, offset) = self.write(device, data, alignment);
        UploadedRange {
            buffer,
            offset,
            size: data.len() as u64,
        }
    }

    pub fn filter_textures(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        source: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        blurred: Option<&wgpu::TextureView>,
    ) -> wgpu::BindGroup {
        let key = FilterGroupKey::Textures {
            layout: layout.clone(),
            source: source.clone(),
            sampler: sampler.clone(),
            blurred: blurred.cloned(),
        };
        self.filter_group(key, || {
            let entries = [
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(blurred.unwrap_or(source)),
                },
            ];
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!("Filter textures").as_deref(),
                layout,
                entries: &entries[..if blurred.is_some() { 3 } else { 2 }],
            })
        })
    }

    pub fn filter_uniforms(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
        size: u64,
    ) -> wgpu::BindGroup {
        let key = FilterGroupKey::Uniforms {
            layout: layout.clone(),
            buffer: buffer.clone(),
            size,
        };
        self.filter_group(key, || {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: create_debug_label!("Filter uniforms").as_deref(),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(size),
                    }),
                }],
            })
        })
    }

    fn filter_group(
        &mut self,
        key: FilterGroupKey,
        create: impl FnOnce() -> wgpu::BindGroup,
    ) -> wgpu::BindGroup {
        if let Some(group) = self.filter_groups.get(&key) {
            return group.clone();
        }
        if self.filter_groups.len() >= MAX_FILTER_GROUPS {
            self.end_frame();
        }
        let group = self.last_filter_groups.remove(&key).unwrap_or_else(create);
        self.filter_groups.insert(key, group.clone());
        group
    }

    pub fn end_frame(&mut self) {
        self.last_filter_groups = std::mem::take(&mut self.filter_groups);
    }

    pub fn finish_before_draws(
        &mut self,
        device: &wgpu::Device,
        draws: &mut wgpu::CommandEncoder,
    ) -> impl Iterator<Item = wgpu::CommandBuffer> + use<> {
        self.flush_pending(device);
        self.belt.finish();
        let copies = self.encoder.take().map(wgpu::CommandEncoder::finish);
        let draws = std::mem::replace(draws, device.create_command_encoder(&Default::default()));
        copies.into_iter().chain([draws.finish()])
    }

    pub fn recall(&mut self) {
        self.belt.recall();
        self.used = 0;
        for buffer in self.retired.drain(..) {
            buffer.destroy();
        }
    }
}

pub struct UploadedRange {
    buffer: wgpu::Buffer,
    offset: u64,
    size: u64,
}

impl UploadedRange {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    pub fn offset(&self) -> u32 {
        self.offset as u32
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size: wgpu::BufferSize::new(self.size),
        })
    }

    pub fn slice(&self) -> wgpu::BufferSlice<'_> {
        self.buffer.slice(self.offset..self.offset + self.size)
    }
}
