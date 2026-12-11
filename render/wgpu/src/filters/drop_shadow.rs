use crate::buffer_pool::{FrameUploads, TexturePool};
use crate::descriptors::Descriptors;
use crate::filters::FilterSource;
use crate::filters::blur::BlurFilter;
use crate::filters::glow::GlowFilter;
use crate::surface::target::CommandTarget;
use swf::DropShadowFilter as DropShadowFilterArgs;

/// Drop shadow is just Glow with an offset.
/// None of this strictly needs to be a struct,
/// but it helps for code organisation + if we want to specialise the implementation in the future
pub struct DropShadowFilter;

impl DropShadowFilter {
    #[expect(clippy::too_many_arguments)]
    pub fn apply(
        descriptors: &Descriptors,
        texture_pool: &mut TexturePool,
        draw_encoder: &mut wgpu::CommandEncoder,
        uploads: &mut FrameUploads,
        source: &FilterSource,
        filter: &DropShadowFilterArgs,
        blur_filter: &BlurFilter,
        glow_filter: &GlowFilter,
        destination: Option<&crate::Texture>,
    ) -> CommandTarget {
        let distance = filter.distance.to_f32();
        let angle = filter.angle.to_f32();
        let x = angle.cos() * distance;
        let y = angle.sin() * distance;
        glow_filter.apply(
            descriptors,
            texture_pool,
            draw_encoder,
            uploads,
            source,
            &filter.inner_glow_filter(),
            blur_filter,
            (-x, -y),
            destination,
        )
    }
}
