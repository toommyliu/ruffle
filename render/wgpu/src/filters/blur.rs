use super::FilterLayout;
use crate::Texture;
use crate::backend::RenderTargetMode;
use crate::buffer_pool::{FrameUploads, TexturePool};
use crate::descriptors::Descriptors;
use crate::filters::{FilterSource, FilterVertex, VERTEX_BUFFERS_DESCRIPTION_FILTERS};
use crate::surface::target::CommandTarget;
use crate::utils::SampleCountMap;
use bytemuck::{Pod, Zeroable};
use ruffle_render::bitmap::PixelRegion;
use std::sync::OnceLock;
use swf::{BlurFilter as BlurFilterArgs, Fixed16};
use wgpu::{BufferSlice, CommandEncoder, RenderPipeline, TextureView};

/// This is a 1:1 match of `struct Filter` in `blur.wgsl`. See that, and the usage below, for more info.
/// Since WebGL requires 16 byte struct size (alignment), some of these fields (namely m2 and last_weight)
/// are passed in precomputed, even though they are trivial to get (addition/multiplication by constant).
/// The struct would have to be padded with dummy data otherwise anyway - these are at least useful.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, PartialEq)]
struct BlurUniform {
    direction: [f32; 2],
    full_size: f32,
    m: f32,
    m2: f32,
    first_weight: f32,
    last_offset: f32,
    last_weight: f32,
    uv_bounds: [f32; 4],
}

/// One direction of `struct Filter` in `blur_2d.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, PartialEq)]
struct BlurAxis {
    full_size: f32,
    m2: f32,
    first_weight: f32,
    last_offset: f32,
    last_weight: f32,
    step: f32,
    _padding: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable, PartialEq)]
struct Blur2dUniform {
    x: BlurAxis,
    y: BlurAxis,
    uv_scale: [f32; 2],
    uv_offset: [f32; 2],
    uv_bounds: [f32; 4],
}

struct Kernel {
    full_size: f32,
    m: f32,
    first_weight: f32,
    last_offset: f32,
    last_weight: f32,
}

impl Kernel {
    fn new(strength: f32) -> Option<Self> {
        // Full width of the kernel (left edge to right edge)
        let full_size = strength.min(255.0);
        if full_size <= 1.0 {
            // A width of 1 or less is a noop (it'd just sample itself and nothing else)
            return None;
        }

        // See this article for additional information on the fractional blur algorithm, as this
        // implementation was inspired by it: https://fgiesen.wordpress.com/2012/08/01/fast-blurs-2/

        // This is how much the blur "extends past" the center pixel to either side.
        let radius = (full_size - 1.0) / 2.0;

        // This is how many simple double-1 weighted pixel pairs we can sample in the center.
        // Note how we're not using floor() here. This is to guarantee that alpha is not 0 when
        // radius is a whole number: That would cause the division below to end the universe,
        // and more importantly, also waste at least one sampling of the texture (the first one).
        // This way, alpha is 1 instead in those cases (with m being one smaller), and the last
        // two samplings can be fused into one, at the right place and with the right weight.
        let m = radius.ceil() - 1.0;
        // Not the transparency kind. It's almost the fractional part of radius.
        // If radius is a whole number, however, it's 1 instead of 0.
        // The rounding is done to imitate the fixed-point calculations in Flash Player,
        // improving emulation accuracy somewhat.
        let alpha = ((radius - m) * 255.0).floor() / 255.0;

        // These control how and where the last pair of pixels are to be sampled,
        // so that the next-to-last will end up with an effective weight of 1.0,
        // and the last one with a weight of alpha. Note that the offset is relative
        // to the center of the next-to-last sampled pixel, in the range of 0 to 0.5.
        let last_offset = 1.0 / ((1.0 / alpha) + 1.0);
        let last_weight = alpha + 1.0;
        Some(Self {
            full_size,
            m,
            first_weight: alpha,
            last_offset,
            last_weight,
        })
    }

    fn axis(&self, texels: f32) -> BlurAxis {
        BlurAxis {
            full_size: self.full_size,
            m2: self.m * 2.0,
            first_weight: self.first_weight,
            last_offset: self.last_offset,
            last_weight: self.last_weight,
            step: 1.0 / texels,
            _padding: [0.0; 2],
        }
    }
}

const MAX_SINGLE_PASS_SAMPLES: f32 = 30.0;

/// Blurs at least this many pixels wide are made at half size, and those four
/// times as wide at a quarter size.
const HALF_SIZE_BLUR: f32 = 16.0;

fn reduction(filter: &BlurFilterArgs) -> (u32, u32) {
    let factor = |blur: Fixed16| match blur.to_f32() {
        blur if blur >= HALF_SIZE_BLUR * 4.0 => 4,
        blur if blur >= HALF_SIZE_BLUR => 2,
        _ => 1,
    };
    (factor(filter.blur_x), factor(filter.blur_y))
}

fn reduced(filter: &BlurFilterArgs, (factor_x, factor_y): (u32, u32)) -> BlurFilterArgs {
    BlurFilterArgs {
        blur_x: Fixed16::from_f32(filter.blur_x.to_f32() / factor_x as f32),
        blur_y: Fixed16::from_f32(filter.blur_y.to_f32() / factor_y as f32),
        flags: filter.flags,
    }
}

fn reduced_size((width, height): (u32, u32), (factor_x, factor_y): (u32, u32)) -> (u32, u32) {
    (width.div_ceil(factor_x), height.div_ceil(factor_y))
}

fn single_pass_kernels(filter: &BlurFilterArgs) -> Option<[Kernel; 2]> {
    let kernel_x = Kernel::new(filter.blur_x.to_f32())?;
    let kernel_y = Kernel::new(filter.blur_y.to_f32())?;
    // Every vertical tap blurs a row: first, pairs, last.
    let samples = (kernel_y.m + 2.0) * (kernel_x.m + 2.0);
    (filter.num_passes() == 1 && samples <= MAX_SINGLE_PASS_SAMPLES).then_some([kernel_x, kernel_y])
}

impl Blur2dUniform {
    fn new(source: &FilterSource, [kernel_x, kernel_y]: &[Kernel; 2]) -> Self {
        let texture_width = source.texture.width() as f32;
        let texture_height = source.texture.height() as f32;
        Self {
            x: kernel_x.axis(texture_width),
            y: kernel_y.axis(texture_height),
            uv_scale: [
                source.size.0 as f32 / texture_width,
                source.size.1 as f32 / texture_height,
            ],
            uv_offset: [
                source.point.0 as f32 / texture_width,
                source.point.1 as f32 / texture_height,
            ],
            uv_bounds: source.uv_bounds(),
        }
    }
}

/// A 1:1 match of `struct Filter` in `blur_shrink.wgsl` and `blur_grow.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ResampleUniform {
    step: [f32; 2],
    texel: [f32; 2],
    samples: [f32; 2],
    m: f32,
    alpha: f32,
    full_size: f32,
    _padding: [f32; 3],
    uv_bounds: [f32; 4],
}

pub struct SinglePassBlurs<'a> {
    blurs: &'a [(FilterSource<'a>, &'a BlurFilterArgs)],
    textures: wgpu::BindGroup,
    args: wgpu::BindGroup,
    uniforms_offset: u64,
    stride: usize,
}

/// A part of a texture for `BlurFilter::apply_two_pass_in_place` to blur.
pub struct InPlaceBlur<'a> {
    pub source: FilterSource<'a>,
    pub filter: &'a BlurFilterArgs,
    /// How many times smaller, horizontally and vertically, to blur it.
    pub factor: (u32, u32),
    /// Whether its last pass scales the result back up to the part's size.
    pub grow: bool,
    /// Pixels of the part outside this region, relative to its point, are transparent.
    pub content: PixelRegion,
}

#[derive(Clone, Copy, PartialEq)]
enum Resampling {
    Shrink,
    Grow,
}

impl InPlaceBlur<'_> {
    fn steps(&self) -> usize {
        self.filter.num_passes() as usize * 2
    }

    fn resampling(&self, step: usize) -> Option<Resampling> {
        if self.factor == (1, 1) {
            None
        } else if step == 0 {
            Some(Resampling::Shrink)
        } else if self.grow && step + 1 == self.steps() {
            Some(Resampling::Grow)
        } else {
            None
        }
    }
}

pub struct BlurFilter {
    textures: wgpu::BindGroupLayout,
    layout: FilterLayout,
    layout_2d: FilterLayout,
    resample_layout: FilterLayout,
    pipelines_shrink: SampleCountMap<OnceLock<wgpu::RenderPipeline>>,
    pipelines_grow: SampleCountMap<OnceLock<wgpu::RenderPipeline>>,
    pipelines_2d: SampleCountMap<OnceLock<wgpu::RenderPipeline>>,
    pipelines: SampleCountMap<OnceLock<wgpu::RenderPipeline>>,
}

impl BlurFilter {
    pub fn new(device: &wgpu::Device) -> Self {
        let textures = super::texture_layout(device, false);
        Self {
            layout: FilterLayout::new::<BlurUniform>(
                device,
                &textures,
                wgpu::ShaderStages::VERTEX_FRAGMENT,
            ),
            layout_2d: FilterLayout::new::<Blur2dUniform>(
                device,
                &textures,
                wgpu::ShaderStages::FRAGMENT,
            ),
            resample_layout: FilterLayout::new::<ResampleUniform>(
                device,
                &textures,
                wgpu::ShaderStages::FRAGMENT,
            ),
            textures,
            pipelines_shrink: Default::default(),
            pipelines_grow: Default::default(),
            pipelines_2d: Default::default(),
            pipelines: Default::default(),
        }
    }

    fn pipeline(&self, descriptors: &Descriptors, msaa_sample_count: u32) -> &wgpu::RenderPipeline {
        self.pipelines.get_or_init(msaa_sample_count, || {
            make_pipeline(
                descriptors,
                &self.layout.pipeline,
                &descriptors.shaders.blur_filter,
                msaa_sample_count,
            )
        })
    }

    fn pipeline_resample(
        &self,
        descriptors: &Descriptors,
        msaa_sample_count: u32,
        resampling: Resampling,
    ) -> &wgpu::RenderPipeline {
        let (pipelines, module) = match resampling {
            Resampling::Shrink => (
                &self.pipelines_shrink,
                &descriptors.shaders.blur_shrink_filter,
            ),
            Resampling::Grow => (&self.pipelines_grow, &descriptors.shaders.blur_grow_filter),
        };
        pipelines.get_or_init(msaa_sample_count, || {
            make_pipeline(
                descriptors,
                &self.resample_layout.pipeline,
                module,
                msaa_sample_count,
            )
        })
    }

    fn pipeline_2d(
        &self,
        descriptors: &Descriptors,
        msaa_sample_count: u32,
    ) -> &wgpu::RenderPipeline {
        self.pipelines_2d.get_or_init(msaa_sample_count, || {
            make_pipeline(
                descriptors,
                &self.layout_2d.pipeline,
                &descriptors.shaders.blur_2d_filter,
                msaa_sample_count,
            )
        })
    }

    #[expect(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        uploads: &mut FrameUploads,
        source: &FilterSource,
        filter: &BlurFilterArgs,
        destination: Option<&Texture>,
    ) -> Option<CommandTarget> {
        let factor = self.in_place_reduction(filter);
        let size = source.texture.size();
        if factor == (1, 1)
            || source.point != (0, 0)
            || source.size != (size.width, size.height)
            || source.texture.sample_count() != 1
            || source.texture.format() != wgpu::TextureFormat::Rgba8Unorm
        {
            return self.apply_full_size(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                source,
                filter,
                destination,
            );
        }
        let steps = CommandTarget::new(
            descriptors,
            texture_pool,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            1,
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            draw_encoder,
        );
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            1,
            match destination.filter(|destination| {
                destination.texture.size() == size
                    && destination.texture.format() == wgpu::TextureFormat::Rgba8Unorm
                    && destination.texture.sample_count() == 1
            }) {
                Some(destination) => RenderTargetMode::ExistingWithColor(
                    destination.texture.clone(),
                    destination.view().clone(),
                    wgpu::Color::TRANSPARENT,
                ),
                None => RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            },
            draw_encoder,
        );
        self.apply_two_pass_in_place(
            descriptors,
            draw_encoder,
            uploads,
            [&steps, &target],
            &[InPlaceBlur {
                source: FilterSource {
                    clamp_to_rect: true,
                    ..*source
                },
                filter,
                factor,
                grow: true,
                content: PixelRegion::for_whole_size(source.size.0, source.size.1),
            }],
            None,
        );
        Some(target)
    }

    #[expect(clippy::too_many_arguments)]
    fn apply_full_size(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        uploads: &mut FrameUploads,
        source: &FilterSource,
        filter: &BlurFilterArgs,
        destination: Option<&Texture>,
    ) -> Option<CommandTarget> {
        let sample_count = source.texture.sample_count();
        let format = source.texture.format();
        let pipeline = self.pipeline(descriptors, sample_count);
        let destination = destination.filter(|destination| {
            destination.texture.size()
                == wgpu::Extent3d {
                    width: source.size.0,
                    height: source.size.1,
                    depth_or_array_layers: 1,
                }
                && destination.texture.format() == format
                && destination.texture.sample_count() == sample_count
        });
        if let Some(kernels) = single_pass_kernels(filter) {
            return Some(self.apply_single_pass(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                source,
                &kernels,
                destination.filter(|destination| destination.texture != *source.texture),
            ));
        }
        let kernel_x = Kernel::new(filter.blur_x.to_f32());
        let kernel_y = Kernel::new(filter.blur_y.to_f32());
        let directions = usize::from(kernel_x.is_some()) + usize::from(kernel_y.is_some());
        let total_passes = filter.num_passes() as usize * directions;
        let mut passes = 0;

        let mut flip = CommandTarget::new(
            descriptors,
            texture_pool,
            wgpu::Extent3d {
                width: source.size.0,
                height: source.size.1,
                depth_or_array_layers: 1,
            },
            format,
            sample_count,
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            draw_encoder,
        );
        let mut flop = CommandTarget::new(
            descriptors,
            texture_pool,
            wgpu::Extent3d {
                width: source.size.0,
                height: source.size.1,
                depth_or_array_layers: 1,
            },
            format,
            sample_count,
            RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            draw_encoder,
        );

        let vertices = uploads.vertices(
            &descriptors.device,
            bytemuck::cast_slice(&[source.vertices()]),
        );

        let mut first = true;
        for _ in 0..(filter.num_passes() as usize) {
            for i in 0..2 {
                let horizontal = i % 2 == 0;
                let Some(kernel) = (if horizontal { &kernel_x } else { &kernel_y }) else {
                    continue;
                };

                passes += 1;
                // The last pass can render straight into the destination, unless
                // it reads from it (a single pass, reading the source).
                let into_destination = destination.filter(|destination| {
                    passes == total_passes && !(first && destination.texture == *source.texture)
                });

                let (previous_view, previous_vertices, previous_width, previous_height, uv_bounds) =
                    if first {
                        first = false;
                        (
                            source.view,
                            vertices.slice(),
                            source.texture.width() as f32,
                            source.texture.height() as f32,
                            source.uv_bounds(),
                        )
                    } else {
                        (
                            flip.color_view(),
                            descriptors
                                .quad
                                .vertex_buffer
                                .slice(descriptors.quad.filter_vertices.clone()),
                            flip.width() as f32,
                            flip.height() as f32,
                            FilterSource::for_entire_texture(
                                flip.color_texture(),
                                flip.color_view(),
                            )
                            .uv_bounds(),
                        )
                    };

                let uniform = BlurUniform {
                    direction: if horizontal {
                        [1.0 / previous_width, 0.0]
                    } else {
                        [0.0, 1.0 / previous_height]
                    },
                    full_size: kernel.full_size,
                    m: kernel.m,
                    m2: kernel.m * 2.0,
                    first_weight: kernel.first_weight,
                    last_offset: kernel.last_offset,
                    last_weight: kernel.last_weight,
                    uv_bounds,
                };
                let uniform = uploads.uniform(descriptors, bytemuck::cast_slice(&[uniform]));

                if let Some(destination) = into_destination {
                    let target = CommandTarget::new(
                        descriptors,
                        texture_pool,
                        destination.texture.size(),
                        format,
                        sample_count,
                        RenderTargetMode::ExistingWithColor(
                            destination.texture.clone(),
                            destination.view().clone(),
                            wgpu::Color::TRANSPARENT,
                        ),
                        draw_encoder,
                    );
                    self.render_with_uniform_buffers(
                        descriptors,
                        draw_encoder,
                        uploads,
                        pipeline,
                        &target,
                        previous_view,
                        previous_vertices,
                        &uniform,
                    );
                    return Some(target);
                }

                self.render_with_uniform_buffers(
                    descriptors,
                    draw_encoder,
                    uploads,
                    pipeline,
                    &flop,
                    previous_view,
                    previous_vertices,
                    &uniform,
                );

                std::mem::swap(&mut flip, &mut flop);
            }
        }

        if first {
            // Nothing happened, don't return an empty unused texture
            None
        } else {
            Some(flip)
        }
    }

    /// Both passes of a one-quality blur at once, with `blur_2d.wgsl`, into
    /// `destination` if given (it mustn't be the source) or a new target.
    #[expect(clippy::too_many_arguments)]
    fn apply_single_pass(
        &self,
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        uploads: &mut FrameUploads,
        source: &FilterSource,
        kernels: &[Kernel; 2],
        destination: Option<&Texture>,
    ) -> CommandTarget {
        let sample_count = source.texture.sample_count();
        let format = source.texture.format();
        let size = wgpu::Extent3d {
            width: source.size.0,
            height: source.size.1,
            depth_or_array_layers: 1,
        };
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            size,
            format,
            sample_count,
            match destination {
                Some(destination) => RenderTargetMode::ExistingWithColor(
                    destination.texture.clone(),
                    destination.view().clone(),
                    wgpu::Color::TRANSPARENT,
                ),
                None => RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
            },
            draw_encoder,
        );
        let uniform = Blur2dUniform::new(source, kernels);
        let uniform = uploads.uniform(descriptors, bytemuck::cast_slice(&[uniform]));

        let textures = uploads.filter_textures(
            &descriptors.device,
            &self.textures,
            source.view,
            descriptors.bitmap_samplers.get_sampler(false, true),
            None,
        );
        let args = self
            .layout_2d
            .bind(uploads, &descriptors.device, uniform.buffer());

        crate::backend::count_render_pass(crate::stats::PassKind::Filter);
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!("Single pass blur filter").as_deref(),
            color_attachments: &[target.color_attachments()],
            ..Default::default()
        });
        render_pass.set_pipeline(self.pipeline_2d(descriptors, sample_count));
        render_pass.set_bind_group(0, &textures, &[]);
        render_pass.set_bind_group(1, &args, &[uniform.offset()]);
        render_pass.set_vertex_buffer(
            0,
            descriptors
                .quad
                .vertex_buffer
                .slice(descriptors.quad.filter_vertices.clone()),
        );
        render_pass.set_index_buffer(
            descriptors.quad.index_buffer.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.draw_indexed(0..6, 0, 0..1);
        drop(render_pass);
        target
    }

    pub fn is_single_pass(&self, filter: &BlurFilterArgs) -> bool {
        single_pass_kernels(filter).is_some()
    }

    pub fn prepare_single_pass_in_place<'a>(
        &self,
        descriptors: &Descriptors,
        uploads: &mut FrameUploads,
        blurs: &'a [(FilterSource<'a>, &'a BlurFilterArgs)],
    ) -> Option<SinglePassBlurs<'a>> {
        let (first, _) = blurs.first()?;
        let size = std::mem::size_of::<Blur2dUniform>();
        let stride =
            size.next_multiple_of(descriptors.limits.min_uniform_buffer_offset_alignment as usize);
        let mut uniforms = vec![0; stride * blurs.len()];
        for ((source, filter), uniform) in blurs.iter().zip(uniforms.chunks_mut(stride)) {
            let kernels = single_pass_kernels(filter).expect("Only single-pass blurs");
            uniform[..size]
                .copy_from_slice(bytemuck::bytes_of(&Blur2dUniform::new(source, &kernels)));
        }
        let (uniforms, uniforms_offset) =
            uploads.write(&descriptors.device, &uniforms, stride as u64);
        let textures = uploads.filter_textures(
            &descriptors.device,
            &self.textures,
            first.view,
            descriptors.bitmap_samplers.get_sampler(false, true),
            None,
        );
        let args = self.layout_2d.bind(uploads, &descriptors.device, &uniforms);
        Some(SinglePassBlurs {
            blurs,
            textures,
            args,
            uniforms_offset,
            stride,
        })
    }

    /// Blurs parts of one texture, each with a filter that `is_single_pass`,
    /// into the same places in `target`, in one render pass.
    pub fn apply_single_pass_in_place(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut wgpu::CommandEncoder,
        target: &CommandTarget,
        blurs: &SinglePassBlurs,
    ) {
        crate::backend::count_render_pass(crate::stats::PassKind::Filter);
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!("Single pass blur filters").as_deref(),
            color_attachments: &[target.color_attachments()],
            ..Default::default()
        });
        self.draw_single_pass(descriptors, &mut render_pass, blurs);
    }

    fn draw_single_pass(
        &self,
        descriptors: &Descriptors,
        render_pass: &mut wgpu::RenderPass,
        prepared: &SinglePassBlurs,
    ) {
        let sample_count = prepared.blurs[0].0.texture.sample_count();
        render_pass.set_pipeline(self.pipeline_2d(descriptors, sample_count));
        render_pass.set_vertex_buffer(
            0,
            descriptors
                .quad
                .vertex_buffer
                .slice(descriptors.quad.filter_vertices.clone()),
        );
        render_pass.set_index_buffer(
            descriptors.quad.index_buffer.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.set_bind_group(0, &prepared.textures, &[]);
        for (i, (source, _)) in prepared.blurs.iter().enumerate() {
            render_pass.set_viewport(
                source.point.0 as f32,
                source.point.1 as f32,
                source.size.0 as f32,
                source.size.1 as f32,
                0.0,
                1.0,
            );
            render_pass.set_scissor_rect(
                source.point.0,
                source.point.1,
                source.size.0,
                source.size.1,
            );
            render_pass.set_bind_group(
                1,
                &prepared.args,
                &[prepared.uniforms_offset as u32 + (i * prepared.stride) as u32],
            );
            render_pass.draw_indexed(0..6, 0, 0..1);
        }
    }

    /// Whether `apply_two_pass_in_place` can blur with `filter`.
    pub fn is_two_pass(&self, filter: &BlurFilterArgs) -> bool {
        single_pass_kernels(filter).is_none()
            && Kernel::new(filter.blur_x.to_f32()).is_some()
            && Kernel::new(filter.blur_y.to_f32()).is_some()
    }

    /// How many times smaller, horizontally and vertically,
    /// `apply_two_pass_in_place` can make `filter`'s result.
    pub fn in_place_reduction(&self, filter: &BlurFilterArgs) -> (u32, u32) {
        if self.is_two_pass(filter) {
            reduction(filter)
        } else {
            (1, 1)
        }
    }

    /// Blurs parts of one texture, each with a filter that `is_two_pass`, a
    /// direction at a time for all of them: from the parts into `targets[0]`,
    /// then back and forth between the two targets, which must be the size of
    /// the source. The results end up in the same places in `targets[1]`; one
    /// that doesn't grow stays its factor times smaller, at the start of its
    /// place.
    pub fn apply_two_pass_in_place(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut wgpu::CommandEncoder,
        uploads: &mut FrameUploads,
        targets: [&CommandTarget; 2],
        blurs: &[InPlaceBlur],
        single_pass: Option<&SinglePassBlurs>,
    ) {
        let Some(first) = blurs.first() else {
            return;
        };
        let width = first.source.texture.width() as f32;
        let height = first.source.texture.height() as f32;
        let direction = |step: usize| {
            if step.is_multiple_of(2) {
                [1.0 / width, 0.0]
            } else {
                [0.0, 1.0 / height]
            }
        };
        let steps = blurs
            .iter()
            .map(InPlaceBlur::steps)
            .max()
            .unwrap_or_default();
        let alignment = descriptors.limits.min_uniform_buffer_offset_alignment as usize;
        let size = std::mem::size_of::<BlurUniform>();
        let stride = size.next_multiple_of(alignment);
        let resample_size = std::mem::size_of::<ResampleUniform>();
        let resample_stride = resample_size.next_multiple_of(alignment);
        let mut uniforms = vec![0; stride * steps * blurs.len()];
        let mut resample_uniforms = vec![0; resample_stride * 2 * blurs.len()];
        let mut vertices = Vec::with_capacity(blurs.len() * 3);
        let mut scissors = vec![PixelRegion::for_whole_size(0, 0); steps * blurs.len()];
        for (i, blur) in blurs.iter().enumerate() {
            let InPlaceBlur {
                source,
                factor,
                content,
                ..
            } = *blur;
            let filter = reduced(blur.filter, factor);
            let kernels = [
                Kernel::new(filter.blur_x.to_f32()).expect("Blurs horizontally"),
                Kernel::new(filter.blur_y.to_f32()).expect("Blurs vertically"),
            ];
            let small = reduced_size(source.size, factor);
            let result = FilterSource {
                size: small,
                ..source
            };
            let mut reach = PixelRegion {
                x_min: content.x_min / factor.0,
                y_min: content.y_min / factor.1,
                x_max: content.x_max.div_ceil(factor.0),
                y_max: content.y_max.div_ceil(factor.1),
            };
            for step in 0..blur.steps() {
                let kernel = &kernels[step % 2];
                let [x, y] = direction(step);
                let taps = kernel.m as u32 + 2;
                if step.is_multiple_of(2) {
                    reach.x_min = reach.x_min.saturating_sub(taps);
                    reach.x_max = reach.x_max.saturating_add(taps);
                } else {
                    reach.y_min = reach.y_min.saturating_sub(taps);
                    reach.y_max = reach.y_max.saturating_add(taps);
                }
                let mut scissor = if blur.resampling(step) == Some(Resampling::Grow) {
                    PixelRegion {
                        x_min: reach.x_min.saturating_sub(1).saturating_mul(factor.0),
                        y_min: reach.y_min.saturating_sub(1).saturating_mul(factor.1),
                        x_max: reach.x_max.saturating_add(1).saturating_mul(factor.0),
                        y_max: reach.y_max.saturating_add(1).saturating_mul(factor.1),
                    }
                } else {
                    reach
                };
                let (scissor_width, scissor_height) = match blur.resampling(step) {
                    Some(Resampling::Grow) => source.size,
                    _ => small,
                };
                scissor.clamp(scissor_width, scissor_height);
                if let Some(earlier) = step.checked_sub(2) {
                    let earlier = scissors[earlier * blurs.len() + i];
                    if !earlier.is_empty() {
                        scissor.union(earlier);
                    }
                }
                scissors[step * blurs.len() + i] = scissor;
                let Some(resampling) = blur.resampling(step) else {
                    let uniform = BlurUniform {
                        direction: [x, y],
                        full_size: kernel.full_size,
                        m: kernel.m,
                        m2: kernel.m * 2.0,
                        first_weight: kernel.first_weight,
                        last_offset: kernel.last_offset,
                        last_weight: kernel.last_weight,
                        uv_bounds: if step == 0 {
                            source.uv_bounds()
                        } else {
                            result.uv_bounds()
                        },
                    };
                    let offset = (step * blurs.len() + i) * stride;
                    uniforms[offset..offset + size].copy_from_slice(bytemuck::bytes_of(&uniform));
                    continue;
                };
                let uniform = match resampling {
                    Resampling::Shrink => ResampleUniform {
                        step: [x * factor.0 as f32, y * factor.1 as f32],
                        texel: [1.0 / width, 1.0 / height],
                        samples: [factor.0.div_ceil(2) as f32, factor.1.div_ceil(2) as f32],
                        m: kernel.m,
                        alpha: kernel.first_weight,
                        full_size: kernel.full_size,
                        _padding: [0.0; 3],
                        uv_bounds: source.uv_bounds(),
                    },
                    Resampling::Grow => ResampleUniform {
                        step: [x, y],
                        texel: [0.0; 2],
                        samples: [0.0; 2],
                        m: kernel.m,
                        alpha: kernel.first_weight,
                        full_size: kernel.full_size,
                        _padding: [0.0; 3],
                        uv_bounds: result.uv_bounds(),
                    },
                };
                let offset = (2 * i + resampling as usize) * resample_stride;
                resample_uniforms[offset..offset + resample_size]
                    .copy_from_slice(bytemuck::bytes_of(&uniform));
            }
            vertices.push(
                FilterSource {
                    size: (small.0 * factor.0, small.1 * factor.1),
                    ..source
                }
                .vertices(),
            );
            vertices.push(result.vertices());
            vertices.push(
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|[x, y]| FilterVertex {
                    position: [x, y],
                    uv: [
                        (source.point.0 as f32 + x * source.size.0 as f32 / factor.0 as f32)
                            / width,
                        (source.point.1 as f32 + y * source.size.1 as f32 / factor.1 as f32)
                            / height,
                    ],
                }),
            );
        }
        let resamples = blurs.iter().any(|blur| blur.factor != (1, 1));
        let uniforms = uploads.write(&descriptors.device, &uniforms, stride as u64);
        let resample_uniforms = resamples.then(|| {
            uploads.write(
                &descriptors.device,
                &resample_uniforms,
                resample_stride as u64,
            )
        });
        let (vertices, vertices_offset) = uploads.write(
            &descriptors.device,
            bytemuck::cast_slice(&vertices),
            stride as u64,
        );
        let vertices_size = std::mem::size_of::<[FilterVertex; 4]>() as u64;
        let sample_count = first.source.texture.sample_count();
        let sampler = descriptors.bitmap_samplers.get_sampler(false, true);

        let blur_group = self.layout.bind(uploads, &descriptors.device, &uniforms.0);
        let resample_group = resample_uniforms.as_ref().map(|(buffer, offset)| {
            (
                self.resample_layout
                    .bind(uploads, &descriptors.device, buffer),
                *offset as usize,
            )
        });
        for step in 0..steps {
            let input = if step == 0 {
                first.source.view
            } else {
                targets[(step - 1) % 2].color_view()
            };
            let textures =
                uploads.filter_textures(&descriptors.device, &self.textures, input, sampler, None);
            crate::backend::count_render_pass(crate::stats::PassKind::Filter);
            let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: create_debug_label!("Blur filters").as_deref(),
                color_attachments: &[targets[step % 2].color_attachments()],
                ..Default::default()
            });
            render_pass.set_index_buffer(
                descriptors.quad.index_buffer.slice(..),
                wgpu::IndexFormat::Uint32,
            );
            if descriptors.base_vertex {
                render_pass.set_vertex_buffer(0, vertices.slice(vertices_offset..));
            }
            render_pass.set_bind_group(0, &textures, &[]);
            let mut pipeline = None;
            for (i, blur) in blurs.iter().enumerate() {
                let scissor = scissors[step * blurs.len() + i];
                if step >= blur.steps() || scissor.is_empty() {
                    continue;
                }
                render_pass.set_scissor_rect(
                    blur.source.point.0 + scissor.x_min,
                    blur.source.point.1 + scissor.y_min,
                    scissor.width(),
                    scissor.height(),
                );
                let resample = blur.resampling(step);
                let (viewport, set) = match resample {
                    Some(Resampling::Grow) => (blur.source.size, 2),
                    _ => (
                        reduced_size(blur.source.size, blur.factor),
                        usize::from(step > 0),
                    ),
                };
                render_pass.set_viewport(
                    blur.source.point.0 as f32,
                    blur.source.point.1 as f32,
                    viewport.0 as f32,
                    viewport.1 as f32,
                    0.0,
                    1.0,
                );
                if pipeline != Some(resample) {
                    render_pass.set_pipeline(match resample {
                        Some(resampling) => {
                            self.pipeline_resample(descriptors, sample_count, resampling)
                        }
                        None => self.pipeline(descriptors, sample_count),
                    });
                    pipeline = Some(resample);
                }
                let (group, offset) = match resample {
                    Some(resampling) => {
                        let (group, base) = resample_group
                            .as_ref()
                            .expect("Reduced blur has resampling uniforms");
                        (
                            group,
                            *base + (2 * i + resampling as usize) * resample_stride,
                        )
                    }
                    None => (
                        &blur_group,
                        uniforms.1 as usize + (step * blurs.len() + i) * stride,
                    ),
                };
                render_pass.set_bind_group(1, group, &[offset as u32]);
                let set = 3 * i + set;
                if descriptors.base_vertex {
                    render_pass.draw_indexed(0..6, 4 * set as i32, 0..1);
                } else {
                    render_pass.set_vertex_buffer(
                        0,
                        vertices.slice(vertices_offset + set as u64 * vertices_size..),
                    );
                    render_pass.draw_indexed(0..6, 0, 0..1);
                }
            }
            if step + 1 == steps
                && let Some(single_pass) = single_pass
            {
                self.draw_single_pass(descriptors, &mut render_pass, single_pass);
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn render_with_uniform_buffers(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut CommandEncoder,
        uploads: &mut FrameUploads,
        pipeline: &RenderPipeline,
        destination: &CommandTarget,
        source: &TextureView,
        vertices: BufferSlice,
        uniform: &crate::buffer_pool::UploadedRange,
    ) {
        let textures = uploads.filter_textures(
            &descriptors.device,
            &self.textures,
            source,
            descriptors.bitmap_samplers.get_sampler(false, true),
            None,
        );
        let args = self
            .layout
            .bind(uploads, &descriptors.device, uniform.buffer());

        crate::backend::count_render_pass(crate::stats::PassKind::Filter);
        let mut render_pass = draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: create_debug_label!("Blur filter").as_deref(),
            color_attachments: &[destination.color_attachments()],
            ..Default::default()
        });
        render_pass.set_pipeline(pipeline);

        render_pass.set_bind_group(0, &textures, &[]);
        render_pass.set_bind_group(1, &args, &[uniform.offset()]);

        render_pass.set_vertex_buffer(0, vertices);
        render_pass.set_index_buffer(
            descriptors.quad.index_buffer.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        render_pass.draw_indexed(0..6, 0, 0..1);
    }
}

fn make_pipeline(
    descriptors: &Descriptors,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    msaa_sample_count: u32,
) -> wgpu::RenderPipeline {
    let label = create_debug_label!("Blur Filter ({} msaa)", msaa_sample_count);
    descriptors
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: label.as_deref(),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("main_vertex"),
                buffers: &VERTEX_BUFFERS_DESCRIPTION_FILTERS,
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::default(),
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: msaa_sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("main_fragment"),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        })
}
