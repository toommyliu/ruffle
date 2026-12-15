use crate::backend::RenderTargetMode;
use crate::buffer_pool::{AlwaysCompatible, PoolEntry, TexturePool};
use crate::descriptors::Descriptors;
use crate::globals::Globals;
use ruffle_render::bitmap::PixelRegion;
use std::cell::{Cell, OnceCell};
use std::sync::Arc;

#[derive(Clone, Copy)]
enum ParentCopy {
    BlendBuffer,
    /// The resolve buffer the pass reseeds from. It holds the image as it was
    /// when the parent was copied wherever a draw reads it: nothing earlier in a
    /// batch level draws under a draw that reads below.
    Reseed,
}

#[derive(Debug)]
pub struct ResolveBuffer {
    texture: PoolOrArcTexture,
}

impl ResolveBuffer {
    pub fn new(
        descriptors: &Descriptors,
        size: wgpu::Extent3d,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
        pool: &mut TexturePool,
    ) -> Self {
        let texture = pool.get_texture(descriptors, size, usage, format, 1);
        Self {
            texture: PoolOrArcTexture::Pool(texture),
        }
    }

    pub fn new_manual(texture: wgpu::Texture, view: wgpu::TextureView) -> Self {
        Self {
            texture: PoolOrArcTexture::Manual((texture, view)),
        }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        match self.texture {
            PoolOrArcTexture::Pool(ref texture) => &texture.1,
            PoolOrArcTexture::Manual(ref texture) => &texture.1,
        }
    }

    pub fn texture(&self) -> &wgpu::Texture {
        match self.texture {
            PoolOrArcTexture::Pool(ref texture) => &texture.0,
            PoolOrArcTexture::Manual(ref texture) => &texture.0,
        }
    }

    pub fn take_texture(self) -> PoolOrArcTexture {
        self.texture
    }
}

#[derive(Debug)]
pub struct FrameBuffer {
    texture: PoolOrArcTexture,
    size: wgpu::Extent3d,
}

#[derive(Debug)]
/// Holds either a `PoolEntry` texture, or an `Arc`-wrapped texture.
/// This is used to select between using a texture pool for our framebuffer/resolve-buffer
/// (when rendering to the main screen), or rendering to a non-pooled `Texture`
/// (when doing an offscreen render to a BitmapData texture)
pub enum PoolOrArcTexture {
    Pool(PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible>),
    Manual((wgpu::Texture, wgpu::TextureView)),
}

impl PoolOrArcTexture {
    pub fn texture(&self) -> &wgpu::Texture {
        match self {
            PoolOrArcTexture::Pool(texture) => &texture.0,
            PoolOrArcTexture::Manual(texture) => &texture.0,
        }
    }
    pub fn view(&self) -> &wgpu::TextureView {
        match self {
            PoolOrArcTexture::Pool(texture) => &texture.1,
            PoolOrArcTexture::Manual(texture) => &texture.1,
        }
    }
}

impl FrameBuffer {
    pub fn new(
        descriptors: &Descriptors,
        sample_count: u32,
        size: wgpu::Extent3d,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
        pool: &mut TexturePool,
    ) -> Self {
        let texture = pool.get_texture(descriptors, size, usage, format, sample_count);

        Self {
            texture: PoolOrArcTexture::Pool(texture),
            size,
        }
    }

    pub fn new_manual(texture: wgpu::Texture, view: wgpu::TextureView) -> Self {
        Self {
            size: texture.size(),
            texture: PoolOrArcTexture::Manual((texture, view)),
        }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        match self.texture {
            PoolOrArcTexture::Pool(ref texture) => &texture.1,
            PoolOrArcTexture::Manual(ref texture) => &texture.1,
        }
    }

    pub fn texture(&self) -> &wgpu::Texture {
        match self.texture {
            PoolOrArcTexture::Pool(ref texture) => &texture.0,
            PoolOrArcTexture::Manual(ref texture) => &texture.0,
        }
    }

    pub fn take_texture(self) -> PoolOrArcTexture {
        self.texture
    }

    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }
}

#[derive(Debug)]
pub struct BlendBuffer {
    texture: PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible>,
}

impl BlendBuffer {
    pub fn new(
        descriptors: &Descriptors,
        size: wgpu::Extent3d,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
        pool: &mut TexturePool,
    ) -> Self {
        let texture = pool.get_texture(descriptors, size, usage, format, 1);

        Self { texture }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.texture.1
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture.0
    }
}

#[derive(Debug)]
pub struct StencilBuffer {
    texture: PoolEntry<(wgpu::Texture, wgpu::TextureView), AlwaysCompatible>,
}

impl StencilBuffer {
    pub fn new(
        descriptors: &Descriptors,
        msaa_sample_count: u32,
        size: wgpu::Extent3d,
        usage: wgpu::TextureUsages,
        pool: &mut TexturePool,
    ) -> Self {
        let texture = pool.get_texture(
            descriptors,
            size,
            usage,
            wgpu::TextureFormat::Stencil8,
            msaa_sample_count,
        );

        Self { texture }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.texture.1
    }
}

/// With multisampling on Metal, a pass keeps its samples only while it runs: it
/// resolves into one of two resolve buffers and discards them, and the next
/// pass starts by drawing that image into the frame buffer and resolves into
/// the other buffer (a pass can't sample the buffer it resolves into).
/// Apple GPUs hold samples in tile memory, and storing and reloading them
/// moves the whole multisampled texture twice a pass, which dominates GPU time
/// on large targets. The cost is that an edge drawn over one from an earlier
/// pass blends with its resolved pixel, so the image depends slightly on where
/// passes split. Other GPUs keep the samples in memory between passes, where
/// redrawing the image costs more than keeping them.
pub struct CommandTarget {
    frame_buffer: FrameBuffer,
    blend_buffer: OnceCell<BlendBuffer>,
    resolve_buffer: Option<ResolveBuffer>,
    spare_resolve_buffer: OnceCell<ResolveBuffer>,
    resolved_to_spare: Cell<bool>,
    reseed_bind_groups: [OnceCell<wgpu::BindGroup>; 2],
    parent_copy: Cell<Option<ParentCopy>>,
    blend_buffer_parent_copy: OnceCell<wgpu::BindGroup>,
    reseed_parent_copies: [OnceCell<wgpu::BindGroup>; 2],
    frame_buffer_holds_image: Cell<bool>,
    keep_samples: bool,
    depth: OnceCell<StencilBuffer>,
    transient_depth: OnceCell<StencilBuffer>,
    globals: Arc<Globals>,
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    sample_count: u32,
    color_needs_clear: OnceCell<bool>,
    render_target_mode: RenderTargetMode,
}

impl CommandTarget {
    pub fn new(
        descriptors: &Descriptors,
        pool: &mut TexturePool,
        size: wgpu::Extent3d,
        format: wgpu::TextureFormat,
        sample_count: u32,
        render_target_mode: RenderTargetMode,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Self {
        let globals = pool.get_globals(descriptors, size.width, size.height);
        let keep_samples =
            descriptors.backend != wgpu::Backend::Metal || crate::stats::keep_samples();

        let mut make_pooled_frame_buffer = || {
            FrameBuffer::new(
                descriptors,
                sample_count,
                size,
                format,
                if sample_count > 1 && !keep_samples {
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
                } else if sample_count > 1 {
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                } else {
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::TEXTURE_BINDING
                },
                pool,
            )
        };

        let (frame_buffer, resolve_buffer) =
            if let RenderTargetMode::ExistingWithColor(texture, view, _) = &render_target_mode {
                if sample_count > 1 {
                    (
                        make_pooled_frame_buffer(),
                        Some(ResolveBuffer::new_manual(texture.clone(), view.clone())),
                    )
                } else {
                    (FrameBuffer::new_manual(texture.clone(), view.clone()), None)
                }
            } else if sample_count > 1 {
                (
                    make_pooled_frame_buffer(),
                    Some(ResolveBuffer::new(
                        descriptors,
                        size,
                        format,
                        wgpu::TextureUsages::COPY_SRC
                            | wgpu::TextureUsages::COPY_DST
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::RENDER_ATTACHMENT,
                        pool,
                    )),
                )
            } else {
                (make_pooled_frame_buffer(), None)
            };

        if let RenderTargetMode::FreshWithTexture(texture) = &render_target_mode {
            encoder.copy_texture_to_texture(
                texture.as_image_copy(),
                resolve_buffer
                    .as_ref()
                    .map_or_else(|| frame_buffer.texture(), |b| b.texture())
                    .as_image_copy(),
                size,
            );
        }

        Self {
            frame_buffer,
            blend_buffer: OnceCell::new(),
            resolve_buffer,
            spare_resolve_buffer: OnceCell::new(),
            resolved_to_spare: Cell::new(false),
            reseed_bind_groups: Default::default(),
            parent_copy: Cell::new(None),
            blend_buffer_parent_copy: OnceCell::new(),
            reseed_parent_copies: Default::default(),
            frame_buffer_holds_image: Cell::new(false),
            keep_samples,
            depth: OnceCell::new(),
            transient_depth: OnceCell::new(),
            globals,
            size,
            format,
            sample_count,
            color_needs_clear: OnceCell::new(),
            render_target_mode,
        }
    }

    pub fn width(&self) -> u32 {
        self.size.width
    }

    pub fn height(&self) -> u32 {
        self.size.height
    }

    pub fn ensure_cleared(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.color_needs_clear.get().is_some() {
            return;
        }
        // If we aren't clearing with a color (eg a texture instead)
        // the there's no point in creating a new render pass that does nothing.
        if self.render_target_mode.color().is_some() {
            crate::backend::count_render_pass(crate::stats::PassKind::Clear);
            encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: create_debug_label!("Clearing command target").as_deref(),
                color_attachments: &[self.color_attachments()],
                ..Default::default()
            });
        }
    }

    /// Leaves the image in the texture this target was made for, if it has one.
    pub fn finish(&self, encoder: &mut wgpu::CommandEncoder) {
        if let (Some(primary), RenderTargetMode::ExistingWithColor(..), true) = (
            &self.resolve_buffer,
            &self.render_target_mode,
            self.resolved_to_spare.get(),
        ) {
            encoder.copy_texture_to_texture(
                self.color_texture().as_image_copy(),
                primary.texture().as_image_copy(),
                self.size,
            );
            self.resolved_to_spare.set(false);
        }
    }

    pub fn take_color_texture(self) -> PoolOrArcTexture {
        if self.resolved_to_spare.get() {
            return self
                .spare_resolve_buffer
                .into_inner()
                .expect("Resolved into the spare buffer")
                .take_texture();
        }
        self.resolve_buffer
            .map(|b| b.take_texture())
            .unwrap_or_else(|| self.frame_buffer.take_texture())
    }

    pub fn globals(&self) -> &Globals {
        &self.globals
    }

    /// With multisampling, only for a pass that clears the target: its samples
    /// aren't kept.
    pub fn color_attachments(&self) -> Option<wgpu::RenderPassColorAttachment<'_>> {
        let mut load = wgpu::LoadOp::Load;
        if self.color_needs_clear.set(false).is_ok()
            && let Some(clear_color) = self.render_target_mode.color()
        {
            load = wgpu::LoadOp::Clear(clear_color);
        } else {
            debug_assert!(self.resolve_buffer.is_none() || self.frame_buffer_holds_image.get());
        }
        let keep_samples = self.resolve_buffer.is_none() || self.keep_samples;
        self.frame_buffer_holds_image.set(keep_samples);
        Some(wgpu::RenderPassColorAttachment {
            view: self.frame_buffer.view(),
            resolve_target: self.resolved().map(|b| b.view()),
            ops: wgpu::Operations {
                load,
                store: if keep_samples {
                    wgpu::StoreOp::Store
                } else {
                    wgpu::StoreOp::Discard
                },
            },
            depth_slice: None,
        })
    }

    /// For a pass that draws one quad over the whole target: with
    /// multisampling it draws into the resolved image, and the next pass
    /// starts from that.
    pub fn image_attachment(&self) -> (Option<wgpu::RenderPassColorAttachment<'_>>, u32) {
        if self.resolve_buffer.is_none() {
            return (self.color_attachments(), 1);
        }
        self.frame_buffer_holds_image.set(false);
        (
            Some(wgpu::RenderPassColorAttachment {
                view: self.color_view(),
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            }),
            1,
        )
    }

    /// The color attachment for a pass, and, with multisampling, the image the
    /// pass has to draw first with `reseed` (the samples of the last pass are
    /// gone).
    pub fn pass_color_attachment(
        &self,
        descriptors: &Descriptors,
        pool: &mut TexturePool,
    ) -> (
        Option<wgpu::RenderPassColorAttachment<'_>>,
        Option<&wgpu::BindGroup>,
    ) {
        let Some(primary) = self.resolve_buffer.as_ref() else {
            return (self.color_attachments(), None);
        };
        let keep_samples = self.keep_samples;
        let clear_color = self
            .color_needs_clear
            .set(false)
            .is_ok()
            .then(|| self.render_target_mode.color())
            .flatten();
        let (load, reseed) = match clear_color {
            Some(color) => (wgpu::LoadOp::Clear(color), None),
            None if self.frame_buffer_holds_image.get() => (wgpu::LoadOp::Load, None),
            None => {
                let image = self.color_view();
                let reseed = self.reseed_bind_groups[usize::from(self.resolved_to_spare.get())]
                    .get_or_init(|| {
                        descriptors
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                layout: &descriptors.bind_layouts.bitmap,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(image),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::Sampler(
                                            descriptors.bitmap_samplers.get_sampler(false, false),
                                        ),
                                    },
                                ],
                                label: create_debug_label!("Reseed bind group").as_deref(),
                            })
                    });
                self.resolved_to_spare.set(!self.resolved_to_spare.get());
                (wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), Some(reseed))
            }
        };
        self.frame_buffer_holds_image.set(keep_samples);
        let resolve = if self.resolved_to_spare.get() {
            self.spare_resolve_buffer.get_or_init(|| {
                ResolveBuffer::new(
                    descriptors,
                    self.size,
                    self.format,
                    wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    pool,
                )
            })
        } else {
            primary
        };
        (
            Some(wgpu::RenderPassColorAttachment {
                view: self.frame_buffer.view(),
                resolve_target: Some(resolve.view()),
                ops: wgpu::Operations {
                    load,
                    store: if keep_samples {
                        wgpu::StoreOp::Store
                    } else {
                        wgpu::StoreOp::Discard
                    },
                },
                depth_slice: None,
            }),
            reseed,
        )
    }

    pub fn reseed(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        descriptors: &Descriptors,
        image: &wgpu::BindGroup,
        with_stencil: bool,
    ) {
        let pipeline = descriptors.copy_pipeline(self.format, self.sample_count, with_stencil);
        render_pass.set_pipeline(&pipeline);
        render_pass.set_bind_group(2, image, &[]);
        render_pass.draw(0..3, 0..1);
    }

    fn resolved(&self) -> Option<&ResolveBuffer> {
        let primary = self.resolve_buffer.as_ref()?;
        Some(if self.resolved_to_spare.get() {
            self.spare_resolve_buffer
                .get()
                .expect("Resolved into the spare buffer")
        } else {
            primary
        })
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// The stencil only holds masks, and popping a mask restores what pushing it
    /// changed, so with no mask active it's all zeros: a pass only needs to load
    /// it if masks are active when it starts (`masks_before`), and to store it if
    /// they are when it ends (`masks_after`).
    pub fn stencil_attachment(
        &self,
        descriptors: &Descriptors,
        pool: &mut TexturePool,
        masks_before: bool,
        masks_after: bool,
    ) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
        if !masks_before && !masks_after && descriptors.backend == wgpu::Backend::Metal {
            let stencil = self.transient_depth.get_or_init(|| {
                StencilBuffer::new(
                    descriptors,
                    self.sample_count,
                    self.size,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TRANSIENT_ATTACHMENT,
                    pool,
                )
            });
            return Some(wgpu::RenderPassDepthStencilAttachment {
                view: stencil.view(),
                depth_ops: None,
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            });
        }
        let new_buffer = self.depth.get().is_none();
        let stencil = self.depth.get_or_init(|| {
            StencilBuffer::new(
                descriptors,
                self.sample_count,
                self.size,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
                pool,
            )
        });
        Some(wgpu::RenderPassDepthStencilAttachment {
            view: stencil.view(),
            depth_ops: None,
            stencil_ops: Some(wgpu::Operations {
                load: if masks_before && !new_buffer {
                    wgpu::LoadOp::Load
                } else {
                    wgpu::LoadOp::Clear(0)
                },
                store: if masks_after {
                    wgpu::StoreOp::Store
                } else {
                    wgpu::StoreOp::Discard
                },
            }),
        })
    }

    pub fn update_blend_buffer(
        &self,
        descriptors: &Descriptors,
        pool: &mut TexturePool,
        encoder: &mut wgpu::CommandEncoder,
    ) -> &BlendBuffer {
        let blend_buffer = self.blend_buffer.get_or_init(|| {
            BlendBuffer::new(
                descriptors,
                self.size,
                self.format,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                pool,
            )
        });
        self.ensure_cleared(encoder);
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: self.color_texture(),
                mip_level: 0,
                origin: Default::default(),
                aspect: Default::default(),
            },
            wgpu::TexelCopyTextureInfo {
                texture: blend_buffer.texture(),
                mip_level: 0,
                origin: Default::default(),
                aspect: Default::default(),
            },
            self.frame_buffer.size(),
        );
        blend_buffer
    }

    pub fn copy_parent(
        &self,
        descriptors: &Descriptors,
        pool: &mut TexturePool,
        encoder: &mut wgpu::CommandEncoder,
        regions: Vec<PixelRegion>,
    ) {
        self.ensure_cleared(encoder);
        if self.resolve_buffer.is_some() && !self.frame_buffer_holds_image.get() {
            self.parent_copy.set(Some(ParentCopy::Reseed));
            return;
        }
        for region in regions {
            self.update_blend_buffer_region(descriptors, pool, encoder, region);
        }
        self.parent_copy.set(Some(ParentCopy::BlendBuffer));
    }

    /// Call before `pass_color_attachment`, which moves on from the resolve
    /// buffer the pass reseeds from.
    pub fn parent_copy(&self, descriptors: &Descriptors) -> Option<&wgpu::BindGroup> {
        let (bind_group, view) = match self.parent_copy.get()? {
            ParentCopy::BlendBuffer => (
                &self.blend_buffer_parent_copy,
                self.blend_buffer
                    .get()
                    .expect("copy_parent filled the blend buffer")
                    .view(),
            ),
            ParentCopy::Reseed => (
                &self.reseed_parent_copies[usize::from(self.resolved_to_spare.get())],
                self.color_view(),
            ),
        };
        Some(bind_group.get_or_init(|| {
            descriptors
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: create_debug_label!("Parent copy binds").as_deref(),
                    layout: &descriptors.bind_layouts.parent_copy,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &descriptors.complex_direct_modes,
                                offset: 0,
                                size: wgpu::BufferSize::new(16),
                            }),
                        },
                    ],
                })
        }))
    }

    pub fn update_blend_buffer_region(
        &self,
        descriptors: &Descriptors,
        pool: &mut TexturePool,
        encoder: &mut wgpu::CommandEncoder,
        region: PixelRegion,
    ) -> &BlendBuffer {
        let blend_buffer = self.blend_buffer.get_or_init(|| {
            BlendBuffer::new(
                descriptors,
                self.size,
                self.format,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                pool,
            )
        });
        self.ensure_cleared(encoder);
        let origin = wgpu::Origin3d {
            x: region.x_min,
            y: region.y_min,
            z: 0,
        };
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: self.color_texture(),
                mip_level: 0,
                origin,
                aspect: Default::default(),
            },
            wgpu::TexelCopyTextureInfo {
                texture: blend_buffer.texture(),
                mip_level: 0,
                origin,
                aspect: Default::default(),
            },
            wgpu::Extent3d {
                width: region.width(),
                height: region.height(),
                depth_or_array_layers: 1,
            },
        );
        blend_buffer
    }

    pub fn color_view(&self) -> &wgpu::TextureView {
        self.resolved()
            .map(|b| b.view())
            .unwrap_or_else(|| self.frame_buffer.view())
    }

    pub fn color_texture(&self) -> &wgpu::Texture {
        self.resolved()
            .map(|b| b.texture())
            .unwrap_or_else(|| self.frame_buffer.texture())
    }
}
