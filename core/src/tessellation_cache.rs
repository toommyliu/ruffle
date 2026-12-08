use ruffle_render::backend::{RendererId, ShapeHandle};
use ruffle_render::matrix::Matrix;
use ruffle_render::scale9::Scale9;
use std::cell::RefCell;

/// How many times its own scale a tessellation can be drawn at before its curves show their
/// segments.
const RETESSELLATION_SCALE_THRESHOLD: f32 = 2.0;

/// The inverse of the retessellation scale threshold
/// Used to avoid computing the inverse repeatedly when comparing scale ratios against the threshold.
const RETESSELLATION_SCALE_THRESHOLD_INVERSE: f32 = 1.0 / RETESSELLATION_SCALE_THRESHOLD;

/// The maximum number of retessellated shapes to cache per original shape.
const RETESSELLATION_CACHE_SIZE: usize = 4;

/// A shape's tessellations at different scales. A tessellation draws correctly at any scale
/// below its own, so the cache drops its coarsest entry when it's full and never retessellates
/// for a scale it has already covered.
#[derive(Clone, Debug)]
pub(crate) struct TessellationCache {
    renderer: Option<RendererId>,
    entries: [Option<(f32, ShapeHandle)>; RETESSELLATION_CACHE_SIZE],
}

impl TessellationCache {
    pub(crate) fn new() -> Self {
        Self {
            renderer: None,
            entries: std::array::from_fn(|_| None),
        }
    }

    /// The coarsest cached tessellation that covers `target_scale`.
    pub(crate) fn find(&self, renderer: RendererId, target_scale: f32) -> Option<ShapeHandle> {
        if self.renderer != Some(renderer) {
            return None;
        }
        self.entries
            .iter()
            .flatten()
            .filter(|(scale, _)| target_scale <= scale * RETESSELLATION_SCALE_THRESHOLD)
            .min_by(|(a, _), (b, _)| a.total_cmp(b))
            .map(|(_, handle)| handle.clone())
    }

    pub(crate) fn insert(&mut self, renderer: RendererId, scale: f32, handle: ShapeHandle) {
        if self.renderer != Some(renderer) {
            *self = Self {
                renderer: Some(renderer),
                ..Self::new()
            };
        }
        let scale_of = |entry: &Option<(f32, ShapeHandle)>| {
            entry
                .as_ref()
                .map_or(f32::NEG_INFINITY, |(scale, _)| *scale)
        };
        if let Some(coarsest) = self
            .entries
            .iter_mut()
            .min_by(|a, b| scale_of(a).total_cmp(&scale_of(b)))
        {
            *coarsest = Some((scale, handle));
        }
    }

    /// Returns the number of cached entries currently stored in the cache.
    pub(crate) fn len(&self) -> usize {
        self.entries.iter().flatten().count()
    }
}

/// The tessellation of a shape sliced by a scaling grid, for one grid, scale and place in the
/// gridded object. A sliced shape's size is in its vertices, so another size needs another.
#[derive(Clone, Debug, Default)]
pub(crate) struct SlicedTessellation(RefCell<Option<Box<Sliced>>>);

#[derive(Clone, Debug)]
struct Sliced {
    renderer: RendererId,
    scale9: Scale9,
    to_grid: Matrix,
    scale: f32,
    handle: ShapeHandle,
}

impl SlicedTessellation {
    pub(crate) fn get_or_insert_with(
        &self,
        renderer: RendererId,
        scale9: &Scale9,
        to_grid: Matrix,
        scale: f32,
        tessellate: impl FnOnce() -> Option<ShapeHandle>,
    ) -> Option<ShapeHandle> {
        if let Some(sliced) = &*self.0.borrow() {
            let ratio = f32::abs(scale / sliced.scale);
            if sliced.renderer == renderer
                && sliced.scale9 == *scale9
                && sliced.to_grid == to_grid
                && (RETESSELLATION_SCALE_THRESHOLD_INVERSE..=RETESSELLATION_SCALE_THRESHOLD)
                    .contains(&ratio)
            {
                return Some(sliced.handle.clone());
            }
        }
        let handle = tessellate()?;
        *self.0.borrow_mut() = Some(Box::new(Sliced {
            renderer,
            scale9: *scale9,
            to_grid,
            scale,
            handle: handle.clone(),
        }));
        Some(handle)
    }

    pub(crate) fn clear(&self) {
        self.0.take();
    }
}
