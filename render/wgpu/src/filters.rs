mod bevel;
mod blur;
mod color_matrix;
mod displacement_map;
mod drop_shadow;
mod glow;
mod shader;

use std::collections::HashSet;
use std::sync::{LazyLock, Mutex};

use crate::Texture;
use crate::backend::RenderTargetMode;
use crate::buffer_pool::{FrameUploads, TexturePool};
use crate::descriptors::Descriptors;
use crate::filters::bevel::BevelFilter;
use crate::filters::blur::BlurFilter;
pub use crate::filters::blur::InPlaceBlur;
use crate::filters::color_matrix::ColorMatrixFilter;
use crate::filters::displacement_map::DisplacementMapFilter;
use crate::filters::drop_shadow::DropShadowFilter;
use crate::filters::glow::GlowFilter;
use crate::filters::shader::ShaderFilter;
use crate::surface::target::CommandTarget;
use bytemuck::{Pod, Zeroable};
use ruffle_render::filters::Filter;
use wgpu::vertex_attr_array;

#[derive(Clone, Copy, Debug)]
pub struct FilterSource<'a> {
    pub texture: &'a wgpu::Texture,
    pub view: &'a wgpu::TextureView,
    pub point: (u32, u32),
    pub size: (u32, u32),
    /// Whether filters may read only `point` and `size`, not the rest of the
    /// texture.
    pub clamp_to_rect: bool,
}

impl<'a> FilterSource<'a> {
    pub fn for_entire_texture(texture: &'a wgpu::Texture, view: &'a wgpu::TextureView) -> Self {
        Self {
            texture,
            view,
            point: (0, 0),
            size: (texture.width(), texture.height()),
            clamp_to_rect: false,
        }
    }

    fn output_target(
        &self,
        descriptors: &Descriptors,
        pool: &mut TexturePool,
        encoder: &mut wgpu::CommandEncoder,
        destination: Option<&Texture>,
    ) -> CommandTarget {
        let size = wgpu::Extent3d {
            width: self.size.0,
            height: self.size.1,
            depth_or_array_layers: 1,
        };
        let format = self.texture.format();
        let samples = self.texture.sample_count();
        let mode = match destination {
            Some(dst)
                if dst.texture != *self.texture
                    && dst.texture.size() == size
                    && dst.texture.format() == format
                    && dst.texture.sample_count() == 1
                    && samples == 1 =>
            {
                RenderTargetMode::ExistingWithColor(
                    dst.texture.clone(),
                    dst.view().clone(),
                    wgpu::Color::TRANSPARENT,
                )
            }
            _ => RenderTargetMode::FreshWithColor(wgpu::Color::TRANSPARENT),
        };
        CommandTarget::new(descriptors, pool, size, format, samples, mode, encoder)
    }

    /// The texture coordinates of the outermost texel centers filters may read.
    /// Clamping to texel centers samples like clamp-to-edge addressing.
    pub fn uv_bounds(&self) -> [f32; 4] {
        let width = self.texture.width();
        let height = self.texture.height();
        let (point, size) = if self.clamp_to_rect {
            (self.point, self.size)
        } else {
            ((0, 0), (width, height))
        };
        [
            (point.0 as f32 + 0.5) / width as f32,
            (point.1 as f32 + 0.5) / height as f32,
            ((point.0 + size.0) as f32 - 0.5) / width as f32,
            ((point.1 + size.1) as f32 - 0.5) / height as f32,
        ]
    }

    pub fn vertices(&self) -> [FilterVertex; 4] {
        let source_width = self.texture.width() as f32;
        let source_height = self.texture.height() as f32;
        let left = self.point.0;
        let top = self.point.1;
        let right = left + self.size.0;
        let bottom = top + self.size.1;
        [
            FilterVertex {
                position: [0.0, 0.0],
                uv: [left as f32 / source_width, top as f32 / source_height],
            },
            FilterVertex {
                position: [1.0, 0.0],
                uv: [right as f32 / source_width, top as f32 / source_height],
            },
            FilterVertex {
                position: [1.0, 1.0],
                uv: [right as f32 / source_width, bottom as f32 / source_height],
            },
            FilterVertex {
                position: [0.0, 1.0],
                uv: [left as f32 / source_width, bottom as f32 / source_height],
            },
        ]
    }

    /// `blurred` is the blurred source: either a texture of the source's size
    /// or the source itself.
    pub fn vertices_with_blur_offset(
        &self,
        blurred: &FilterSource,
        blur_offset: (f32, f32),
    ) -> [FilterVertexWithBlur; 4] {
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|position| FilterVertexWithBlur {
            position,
            source_uv: self.uv_at(position, (0.0, 0.0)),
            blur_uv: blurred.uv_at(position, blur_offset),
        })
    }

    /// `blurred` holds this source's blur at its start, `factor` times smaller.
    pub fn vertices_with_reduced_blur(
        &self,
        blurred: &FilterSource,
        (factor_x, factor_y): (u32, u32),
    ) -> [FilterVertexWithBlur; 4] {
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].map(|[x, y]| FilterVertexWithBlur {
            position: [x, y],
            source_uv: self.uv_at([x, y], (0.0, 0.0)),
            blur_uv: [
                (blurred.point.0 as f32 + x * self.size.0 as f32 / factor_x as f32)
                    / blurred.texture.width() as f32,
                (blurred.point.1 as f32 + y * self.size.1 as f32 / factor_y as f32)
                    / blurred.texture.height() as f32,
            ],
        })
    }

    fn uv_at(&self, [x, y]: [f32; 2], offset: (f32, f32)) -> [f32; 2] {
        [
            (self.point.0 as f32 + x * self.size.0 as f32 + offset.0) / self.texture.width() as f32,
            (self.point.1 as f32 + y * self.size.1 as f32 + offset.1)
                / self.texture.height() as f32,
        ]
    }

    pub fn vertices_with_highlight_and_shadow(
        &self,
        blur_offset: (f32, f32),
    ) -> [FilterVertexWithDoubleBlur; 4] {
        let source_width = self.texture.width() as f32;
        let source_height = self.texture.height() as f32;
        let source_left = self.point.0 as f32;
        let source_top = self.point.1 as f32;
        let source_right = (self.point.0 + self.size.0) as f32;
        let source_bottom = (self.point.1 + self.size.1) as f32;
        [
            FilterVertexWithDoubleBlur {
                position: [0.0, 0.0],
                source_uv: [source_left / source_width, source_top / source_height],
                blur_uv_left: [
                    (source_left + blur_offset.0) / source_width,
                    (source_top + blur_offset.1) / source_height,
                ],
                blur_uv_right: [
                    (source_left - blur_offset.0) / source_width,
                    (source_top - blur_offset.1) / source_height,
                ],
            },
            FilterVertexWithDoubleBlur {
                position: [1.0, 0.0],
                source_uv: [source_right / source_width, source_top / source_height],
                blur_uv_left: [
                    (source_right + blur_offset.0) / source_width,
                    (source_top + blur_offset.1) / source_height,
                ],
                blur_uv_right: [
                    (source_right - blur_offset.0) / source_width,
                    (source_top - blur_offset.1) / source_height,
                ],
            },
            FilterVertexWithDoubleBlur {
                position: [1.0, 1.0],
                source_uv: [source_right / source_width, source_bottom / source_height],
                blur_uv_left: [
                    (source_right + blur_offset.0) / source_width,
                    (source_bottom + blur_offset.1) / source_height,
                ],
                blur_uv_right: [
                    (source_right - blur_offset.0) / source_width,
                    (source_bottom - blur_offset.1) / source_height,
                ],
            },
            FilterVertexWithDoubleBlur {
                position: [0.0, 1.0],
                source_uv: [source_left / source_width, source_bottom / source_height],
                blur_uv_left: [
                    (source_left + blur_offset.0) / source_width,
                    (source_bottom + blur_offset.1) / source_height,
                ],
                blur_uv_right: [
                    (source_left - blur_offset.0) / source_width,
                    (source_bottom - blur_offset.1) / source_height,
                ],
            },
        ]
    }
}

fn texture_layout(device: &wgpu::Device, blurred: bool) -> wgpu::BindGroupLayout {
    let texture = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            multisampled: false,
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    };
    let entries = [
        texture,
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 2,
            ..texture
        },
    ];
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        entries: &entries[..if blurred { 3 } else { 2 }],
        label: create_debug_label!("Filter textures").as_deref(),
    })
}

struct FilterLayout {
    uniforms: wgpu::BindGroupLayout,
    pipeline: wgpu::PipelineLayout,
    size: u64,
}

impl FilterLayout {
    fn new<T: Pod>(
        device: &wgpu::Device,
        textures: &wgpu::BindGroupLayout,
        visibility: wgpu::ShaderStages,
    ) -> Self {
        let size = size_of::<T>() as u64;
        let uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(size),
                },
                count: None,
            }],
            label: create_debug_label!("Filter uniforms").as_deref(),
        });
        let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(textures), Some(&uniforms)],
            immediate_size: 0,
        });
        Self {
            uniforms,
            pipeline,
            size,
        }
    }

    fn bind(
        &self,
        uploads: &mut FrameUploads,
        device: &wgpu::Device,
        buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        uploads.filter_uniforms(device, &self.uniforms, buffer, self.size)
    }
}

pub struct Filters {
    pub blur: BlurFilter,
    pub color_matrix: ColorMatrixFilter,
    pub shader: ShaderFilter,
    pub glow: GlowFilter,
    pub bevel: BevelFilter,
    pub displacement_map: DisplacementMapFilter,
}

impl Filters {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            blur: BlurFilter::new(device),
            color_matrix: ColorMatrixFilter::new(device),
            shader: ShaderFilter::new(),
            glow: GlowFilter::new(device),
            bevel: BevelFilter::new(device),
            displacement_map: DisplacementMapFilter::new(device),
        }
    }

    /// Applies `filter` to `source`. Some filters can render their result
    /// straight into `destination` (a texture the size of `source`'s region
    /// that it doesn't read), saving a copy; check the returned target's
    /// texture to see whether this one did.
    #[expect(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        descriptors: &Descriptors,
        draw_encoder: &mut wgpu::CommandEncoder,
        texture_pool: &mut TexturePool,
        uploads: &mut FrameUploads,
        source: FilterSource,
        filter: Filter,
        destination: Option<&Texture>,
    ) -> CommandTarget {
        let target = match filter {
            Filter::ColorMatrixFilter(filter) => Some(descriptors.filters.color_matrix.apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                &filter,
                destination,
            )),
            Filter::BlurFilter(filter) => descriptors.filters.blur.apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                &filter,
                destination,
            ),
            Filter::ShaderFilter(shader) => Some(descriptors.filters.shader.apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                shader,
            )),
            Filter::GlowFilter(filter) => Some(descriptors.filters.glow.apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                &filter,
                &self.blur,
                (0.0, 0.0),
                destination,
            )),
            Filter::DropShadowFilter(filter) => Some(DropShadowFilter::apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                &filter,
                &self.blur,
                &self.glow,
                destination,
            )),
            Filter::BevelFilter(filter) => Some(descriptors.filters.bevel.apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                &filter,
                &self.blur,
            )),
            Filter::DisplacementMapFilter(filter) => descriptors.filters.displacement_map.apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                &filter,
            ),
            filter => {
                static WARNED_FILTERS: LazyLock<Mutex<HashSet<&'static str>>> =
                    LazyLock::new(Default::default);

                let name = match filter {
                    Filter::GradientGlowFilter(_) => "GradientGlowFilter",
                    Filter::GradientBevelFilter(_) => "GradientBevelFilter",
                    Filter::ConvolutionFilter(_) => "ConvolutionFilter",
                    Filter::ColorMatrixFilter(_)
                    | Filter::BlurFilter(_)
                    | Filter::GlowFilter(_)
                    | Filter::DropShadowFilter(_)
                    | Filter::BevelFilter(_)
                    | Filter::DisplacementMapFilter(_)
                    | Filter::ShaderFilter(_) => unreachable!(),
                };
                // Only warn once per filter type
                if WARNED_FILTERS.lock().unwrap().insert(name) {
                    tracing::warn!("Unsupported filter {filter:?}");
                }
                None
            }
        };

        let target = target.unwrap_or_else(|| {
            // Apply a default color matrix - it's essentially a blit
            // TODO: Not need to do this.
            descriptors.filters.color_matrix.apply(
                descriptors,
                texture_pool,
                draw_encoder,
                uploads,
                &source,
                &Default::default(),
                destination,
            )
        });

        target.ensure_cleared(draw_encoder);
        target
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FilterVertex {
    pub position: [f32; 2],
    pub uv: [f32; 2],
}

pub const VERTEX_BUFFERS_DESCRIPTION_FILTERS: [Option<wgpu::VertexBufferLayout>; 1] =
    [Some(wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<FilterVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attr_array![
            0 => Float32x2,
            1 => Float32x2,
        ],
    })];

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FilterVertexWithBlur {
    pub position: [f32; 2],
    pub source_uv: [f32; 2],
    pub blur_uv: [f32; 2],
}

pub const VERTEX_BUFFERS_DESCRIPTION_FILTERS_WITH_BLUR: [Option<wgpu::VertexBufferLayout>; 1] =
    [Some(wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<FilterVertexWithBlur>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &vertex_attr_array![
            0 => Float32x2,
            1 => Float32x2,
            2 => Float32x2,
        ],
    })];

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct FilterVertexWithDoubleBlur {
    pub position: [f32; 2],
    pub source_uv: [f32; 2],
    pub blur_uv_left: [f32; 2],
    pub blur_uv_right: [f32; 2],
}

pub const VERTEX_BUFFERS_DESCRIPTION_FILTERS_WITH_DOUBLE_BLUR: [Option<wgpu::VertexBufferLayout>;
    1] = [Some(wgpu::VertexBufferLayout {
    array_stride: std::mem::size_of::<FilterVertexWithDoubleBlur>() as u64,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: &vertex_attr_array![
        0 => Float32x2,
        1 => Float32x2,
        2 => Float32x2,
        3 => Float32x2,
    ],
})];
