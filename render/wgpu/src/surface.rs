use self::mask::MaskState;
pub(crate) mod buffers;
mod chunk;
mod commands;
pub(crate) mod mask;
pub mod target;

use self::chunk::{Chunk, ChunkBlendMode, CommandRenderer, DrawCommand};
use self::commands::chunk_blends;
pub(crate) use self::commands::fits_blended_slot;
use crate::backend::RenderTargetMode;
use crate::blend::ComplexBlend;
use crate::buffer_pool::{FrameUploads, TexturePool};
use crate::filters::FilterSource;
use crate::mesh::Mesh;
use crate::pixel_bender::{ShaderMode, run_pixelbender_shader_impl};
use crate::surface::buffers::ChunkBuffers;
use crate::utils::run_copy_pipeline;
use crate::{Descriptors, Pipelines};
use ruffle_render::bitmap::PixelRegion;
use ruffle_render::commands::CommandList;
use ruffle_render::pixel_bender_support::{ImageInputTexture, PixelBenderShaderArgument};
use ruffle_render::quality::StageQuality;
use std::sync::Arc;
use target::CommandTarget;
use tracing::instrument;
use wgpu_profiler::Scope;

pub(crate) use crate::surface::commands::commands_footprint;
pub use crate::surface::commands::{ChunkLists, DrawBatch, LayerRef};

#[derive(Debug)]
pub struct Surface {
    size: wgpu::Extent3d,
    quality: StageQuality,
    sample_count: u32,
    pipelines: Arc<Pipelines>,
    format: wgpu::TextureFormat,
}

impl Surface {
    pub fn new(
        descriptors: &Descriptors,
        quality: StageQuality,
        width: u32,
        height: u32,
        frame_buffer_format: wgpu::TextureFormat,
    ) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let sample_count =
            descriptors.supported_sample_count(quality.sample_count(), frame_buffer_format);
        let pipelines = descriptors.pipelines(sample_count, frame_buffer_format);
        Self {
            size,
            quality,
            sample_count,
            pipelines,
            format: frame_buffer_format,
        }
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_stage<'encoder, 'global: 'encoder>(
        &self,
        frame_view: &wgpu::TextureView,
        clear: wgpu::Color,
        descriptors: &'global Descriptors,
        uploads: &'global mut FrameUploads,
        chunk_buffers: &'global mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        meshes: &'global Vec<Mesh>,
        commands: CommandList,
        texture_pool: &'global mut TexturePool,
    ) {
        let lists = chunk_blends(
            commands,
            descriptors,
            uploads,
            chunk_buffers,
            draw_encoder,
            meshes,
            self.quality,
            self.size.width,
            self.size.height,
            LayerRef::None,
            texture_pool,
        );
        // The drawable can be attachment-only. A later pass might have to sample the resolve.
        let frame = frame_view.texture();
        let direct = matches!(lists.chunks.as_slice(), [Chunk::Draw { .. }])
            && frame.size() == self.size
            && frame.sample_count() == 1
            && crate::utils::remove_srgb(frame.format()) == self.format;
        let mode = if direct {
            RenderTargetMode::ExistingWithColor(frame.clone(), frame_view.clone(), clear)
        } else {
            RenderTargetMode::FreshWithColor(clear)
        };
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            self.size,
            self.format,
            self.sample_count,
            mode,
            draw_encoder,
        );
        let target = self.draw_chunks(
            target,
            lists,
            clear.a >= 1.0,
            descriptors,
            uploads,
            chunk_buffers,
            draw_encoder,
            LayerRef::None,
            texture_pool,
        );
        if !direct {
            run_copy_pipeline(
                descriptors,
                self.format,
                frame_view,
                target.color_view(),
                1,
                draw_encoder,
            );
        }
    }

    #[expect(clippy::too_many_arguments)]
    #[instrument(level = "debug", skip_all)]
    pub fn draw_commands<'encoder, 'global: 'encoder>(
        &self,
        render_target_mode: RenderTargetMode,
        descriptors: &'encoder Descriptors,
        meshes: &'encoder Vec<Mesh>,
        commands: CommandList,
        uploads: &'encoder mut FrameUploads,
        chunk_buffers: &'encoder mut ChunkBuffers,
        draw_encoder: &'encoder mut Scope<'global, wgpu::CommandEncoder>,
        nearest_layer: LayerRef<'encoder>,
        texture_pool: &'encoder mut TexturePool,
    ) -> CommandTarget {
        // Every draw and blend but Alpha, Erase and shaders keeps an opaque pixel opaque.
        let opaque = render_target_mode
            .color()
            .is_some_and(|color| color.a >= 1.0);
        let target = CommandTarget::new(
            descriptors,
            texture_pool,
            self.size,
            self.format,
            self.sample_count,
            render_target_mode,
            draw_encoder,
        );

        let lists = chunk_blends(
            commands,
            descriptors,
            uploads,
            chunk_buffers,
            draw_encoder,
            meshes,
            self.quality,
            target.width(),
            target.height(),
            match nearest_layer {
                LayerRef::Current => LayerRef::Parent(&target),
                layer => layer,
            },
            texture_pool,
        );

        self.draw_chunks(
            target,
            lists,
            opaque,
            descriptors,
            uploads,
            chunk_buffers,
            draw_encoder,
            nearest_layer,
            texture_pool,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn draw_chunks(
        &self,
        target: CommandTarget,
        mut lists: ChunkLists,
        mut opaque: bool,
        descriptors: &Descriptors,
        uploads: &mut FrameUploads,
        chunk_buffers: &mut ChunkBuffers,
        draw_encoder: &mut Scope<'_, wgpu::CommandEncoder>,
        nearest_layer: LayerRef<'_>,
        texture_pool: &mut TexturePool,
    ) -> CommandTarget {
        let mut mask_state = MaskState::empty();
        for chunk in lists.chunks.drain(..) {
            match chunk {
                Chunk::Draw {
                    commands,
                    needs_stencil,
                    transforms,
                    quads,
                } => {
                    let (transforms_group, transform_offset, vertices) = lists.buffers.upload(
                        chunk_buffers,
                        descriptors,
                        transforms,
                        quads,
                        uploads,
                    );
                    let chunk = &lists.commands[commands];
                    let masks_after = chunk
                        .iter()
                        .rev()
                        .find_map(|command| match command {
                            DrawCommand::SetMask(state) => Some(state.count),
                            _ => None,
                        })
                        .unwrap_or(mask_state.count);
                    crate::backend::count_render_pass(crate::stats::PassKind::Draw);
                    let parent_copy = target.parent_copy(descriptors);
                    let (color, reseed) = target.pass_color_attachment(descriptors, texture_pool);
                    let mut render_pass = draw_encoder.scoped_render_pass(
                        format!(
                            "Chunked draw calls {}",
                            if needs_stencil {
                                "(with stencil)"
                            } else {
                                "(Stencilless)"
                            }
                        ),
                        wgpu::RenderPassDescriptor {
                            color_attachments: &[color],
                            depth_stencil_attachment: if needs_stencil {
                                target.stencil_attachment(
                                    descriptors,
                                    texture_pool,
                                    mask_state.count > 0,
                                    masks_after > 0,
                                )
                            } else {
                                None
                            },
                            ..Default::default()
                        },
                    );
                    if let Some(image) = reseed {
                        target.reseed(&mut render_pass, descriptors, image, needs_stencil);
                    }
                    render_pass.set_bind_group(0, target.globals().bind_group(), &[]);
                    render_pass.set_bind_group(1, transforms_group, &[transform_offset]);
                    let mut renderer = CommandRenderer::new(
                        &self.pipelines,
                        descriptors,
                        vertices.as_ref().map(|v| v.slice()),
                        mask_state,
                        needs_stencil,
                        opaque,
                        parent_copy,
                    );

                    for command in chunk {
                        if cfg!(feature = "profile-with-tracy") {
                            renderer.execute(&mut render_pass.scope(command.name()), command);
                        } else {
                            renderer.execute(&mut render_pass, command);
                        }
                    }

                    mask_state = renderer.mask_state();
                }
                Chunk::CopyParent { regions } => {
                    target.copy_parent(descriptors, texture_pool, draw_encoder, regions);
                }
                Chunk::Blend {
                    texture,
                    blend_mode: ChunkBlendMode::Shader(shader),
                    needs_stencil,
                    region: _,
                } => {
                    assert!(!needs_stencil, "Shader blend mode not implemented in masks");
                    let parent_blend_buffer =
                        target.update_blend_buffer(descriptors, texture_pool, draw_encoder);
                    let (color, sample_count) = target.image_attachment();
                    run_pixelbender_shader_impl(
                        descriptors,
                        shader,
                        ShaderMode::Filter,
                        &[
                            PixelBenderShaderArgument::ImageInput {
                                index: 0,
                                channels: 0xFF,
                                name: "background".to_string(),
                                texture: Some(ImageInputTexture::TextureRef(
                                    parent_blend_buffer.texture(),
                                )),
                            },
                            PixelBenderShaderArgument::ImageInput {
                                index: 1,
                                channels: 0xff,
                                name: "foreground".to_string(),
                                texture: Some(ImageInputTexture::TextureRef(texture.texture())),
                            },
                        ],
                        parent_blend_buffer.texture(),
                        draw_encoder,
                        uploads,
                        color,
                        sample_count,
                        &FilterSource::for_entire_texture(texture.texture(), texture.view()),
                    )
                    .expect("Failed to run PixelBender blend mode");
                    opaque = false;
                }
                Chunk::Blend {
                    texture,
                    blend_mode: ChunkBlendMode::Complex(blend_mode),
                    needs_stencil,
                    region,
                } => {
                    let parent = match blend_mode {
                        ComplexBlend::Alpha | ComplexBlend::Erase => {
                            match nearest_layer {
                                LayerRef::None => {
                                    // An Alpha or Erase with no Layer above it should be ignored
                                    continue;
                                }
                                LayerRef::Current => &target,
                                LayerRef::Parent(layer) => layer,
                            }
                        }
                        _ => &target,
                    };
                    opaque &= !matches!(blend_mode, ComplexBlend::Alpha | ComplexBlend::Erase);

                    let parent_blend_buffer = match region {
                        Some(rect) => {
                            let mut copy =
                                PixelRegion::for_region(rect.x, rect.y, rect.width, rect.height);
                            copy.clamp(parent.width(), parent.height());
                            if copy.is_empty() {
                                continue;
                            }
                            parent.update_blend_buffer_region(
                                descriptors,
                                texture_pool,
                                draw_encoder,
                                copy,
                            )
                        }
                        None => parent.update_blend_buffer(descriptors, texture_pool, draw_encoder),
                    };
                    let (width, height) = (target.width() as f32, target.height() as f32);
                    let rect = region.map_or([0.0, 0.0, 1.0, 1.0], |rect| {
                        [
                            rect.x as f32 / width,
                            rect.y as f32 / height,
                            rect.width as f32 / width,
                            rect.height as f32 / height,
                        ]
                    });
                    let (region_buffer, region_offset) = uploads.write(
                        &descriptors.device,
                        bytemuck::cast_slice(&rect),
                        descriptors
                            .limits
                            .min_uniform_buffer_offset_alignment
                            .into(),
                    );

                    let blend_bind_group =
                        descriptors
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: create_debug_label!(
                                    "Complex blend binds {:?} {}",
                                    blend_mode,
                                    if needs_stencil {
                                        "(with stencil)"
                                    } else {
                                        "(Stencilless)"
                                    }
                                )
                                .as_deref(),
                                layout: &descriptors.bind_layouts.blend,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: wgpu::BindingResource::TextureView(
                                            parent_blend_buffer.view(),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(
                                            texture.view(),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::Sampler(
                                            descriptors.bitmap_samplers.get_sampler(false, false),
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: wgpu::BindingResource::Buffer(
                                            wgpu::BufferBinding {
                                                buffer: &region_buffer,
                                                offset: region_offset,
                                                size: wgpu::BufferSize::new(16),
                                            },
                                        ),
                                    },
                                ],
                            });

                    crate::backend::count_render_pass(crate::stats::PassKind::Blend);
                    let (color, reseed) = target.pass_color_attachment(descriptors, texture_pool);
                    let mut render_pass =
                        draw_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: create_debug_label!(
                                "Complex blend {:?} {}",
                                blend_mode,
                                if needs_stencil {
                                    "(with stencil)"
                                } else {
                                    "(Stencilless)"
                                }
                            )
                            .as_deref(),
                            color_attachments: &[color],
                            depth_stencil_attachment: if needs_stencil {
                                target.stencil_attachment(
                                    descriptors,
                                    texture_pool,
                                    mask_state.count > 0,
                                    mask_state.count > 0,
                                )
                            } else {
                                None
                            },
                            ..Default::default()
                        });
                    if let Some(image) = reseed {
                        target.reseed(&mut render_pass, descriptors, image, needs_stencil);
                    }
                    render_pass.set_bind_group(0, target.globals().bind_group(), &[]);

                    if needs_stencil {
                        if let Some(reference) = mask_state.stencil_reference() {
                            render_pass.set_stencil_reference(reference);
                        }
                        render_pass.set_pipeline(
                            self.pipelines.complex_blends[blend_mode].pipeline_for(mask_state.mode),
                        );
                    } else {
                        render_pass.set_pipeline(
                            self.pipelines.complex_blends[blend_mode].stencilless_pipeline(),
                        );
                    }

                    render_pass.set_bind_group(2, &blend_bind_group, &[]);

                    render_pass.set_vertex_buffer(
                        0,
                        descriptors
                            .quad
                            .vertex_buffer
                            .slice(descriptors.quad.vertices_pos.clone()),
                    );
                    render_pass.set_index_buffer(
                        descriptors.quad.index_buffer.slice(..),
                        wgpu::IndexFormat::Uint32,
                    );

                    render_pass.draw_indexed(0..6, 0, 0..1);
                }
            }
            crate::backend::submit_if_too_many_passes(descriptors, uploads, draw_encoder.recorder);
        }

        chunk_buffers.return_lists(lists);

        // If nothing happened, ensure it's cleared so we don't operate on garbage data
        target.ensure_cleared(draw_encoder);
        target.finish(draw_encoder);

        target
    }

    pub fn quality(&self) -> StageQuality {
        self.quality
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }
}
