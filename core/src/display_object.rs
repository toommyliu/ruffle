use crate::avm1::{
    ActivationIdentifier as Avm1ActivationIdentifier, Object as Avm1Object, Value as Avm1Value,
};
use crate::avm2::{
    Activation as Avm2Activation, Avm2, Error as Avm2Error, LoaderInfoObject,
    Multiname as Avm2Multiname, Object as Avm2Object, StageObject as Avm2StageObject, TObject as _,
    Value as Avm2Value,
};
use crate::context::{BitmapCacheMode, RenderContext, UpdateContext};
use crate::drawing::Drawing;
use crate::expiring::{Expiring, ExpiringValues};
use crate::prelude::*;
use crate::string::{AvmString, WStr, WString};
use crate::tag_utils::SwfMovie;
use crate::types::{Degrees, Percent};
use crate::vminterface::Instantiator;
use bitflags::bitflags;
use gc_arena::barrier::{Unlock, Write, unlock};
use gc_arena::lock::{Lock, OnceLock};
use gc_arena::{Collect, Gc, Mutation};
use ruffle_macros::{enum_trait_object, istr};
use ruffle_render::perspective_projection::PerspectiveProjection;
use ruffle_render::pixel_bender::PixelBenderShaderHandle;
use ruffle_render::scale9::Scale9;
use ruffle_render::transform::{Transform, TransformStack};
use std::borrow::Cow;
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::fmt::Debug;
use std::hash::Hash;
use std::num::NonZero;
use std::rc::Rc;
use std::sync::Arc;
use swf::{ColorTransform, Fixed8};

mod avm1_button;
mod avm2_button;
mod bitmap;
mod container;
mod edit_text;
mod graphic;
mod interactive;
mod loader_display;
mod morph_shape;
mod movie_clip;
mod stage;
mod text;
mod text_line;
mod video;

use crate::avm1::Activation;
use crate::display_object::bitmap::BitmapWeak;
pub use crate::display_object::container::{
    DisplayObjectContainer, TDisplayObjectContainer, dispatch_added_event_only,
    dispatch_added_to_stage_event_only,
};
pub use avm1_button::{Avm1Button, ButtonState, ButtonTracking};
pub use avm2_button::Avm2Button;
pub use bitmap::{Bitmap, BitmapClass};
#[allow(unused)]
pub use edit_text::LayoutDebugBoxesFlag;
pub use edit_text::{AutoSizeMode, EditText, TextSelection};
pub use graphic::{Graphic, GraphicDefinition};
pub use interactive::{Avm2MousePick, InteractiveObject, TInteractiveObject};
pub use loader_display::LoaderDisplay;
pub use morph_shape::MorphShape;
pub use movie_clip::{
    GotoInfo, MovieClip, MovieClipDefinition, MovieClipHandle, MovieClipWeak, Scene, StopOrPlay,
};
use ruffle_render::backend::{BitmapCacheEntry, RenderBackend};
use ruffle_render::bitmap::{BitmapInfo, PixelSnapping};
use ruffle_render::blend::ExtendedBlendMode;
use ruffle_render::commands::{CommandHandler, CommandList, RenderBlendMode};
use ruffle_render::filters::Filter;
pub use stage::{Stage, StageAlign, StageDisplayState, StageScaleMode, WindowMode};
pub use text::{Text, TextSnapshot};
pub use text_line::TextLine;
pub use video::Video;

use self::loader_display::LoaderDisplayWeak;

/// If a `DisplayObject` is marked `cacheAsBitmap` (via tag or AS),
/// this struct keeps the information required to uphold that cache.
/// A cached Display Object must have its bitmap invalidated when
/// any "visual" change happens, which can include:
/// - Changing the rotation
/// - Changing the scale
/// - Changing the alpha
/// - Changing the color transform
/// - Any "visual" change to children, **including** position changes
///
/// Position changes to the cached Display Object does not regenerate the cache,
/// allowing Display Objects to move freely without being regenerated.
///
/// Flash isn't very good at always recognising when it should be invalidated,
/// and there's cases such as changing the blend mode which don't always trigger it.
///
#[derive(Clone, Debug, Default)]
pub struct BitmapCache {
    /// The `Matrix.a` value that was last used with this cache
    matrix_a: f32,
    /// The `Matrix.b` value that was last used with this cache
    matrix_b: f32,
    /// The `Matrix.c` value that was last used with this cache
    matrix_c: f32,
    /// The `Matrix.d` value that was last used with this cache
    matrix_d: f32,

    /// The width of the original bitmap, pre-filters
    source_width: u32,

    /// The height of the original bitmap, pre-filters
    source_height: u32,

    /// The offset used to draw the final bitmap (i.e. if a filter increases the size)
    draw_offset: Point<i32>,

    /// The current contents of the cache, if any. Values are post-filters.
    texture: Rc<Expiring<BitmapInfo>>,

    texture_width: u32,
    texture_height: u32,
    requires_full_target: bool,

    /// Whether we warned that this bitmap was too large to be cached
    warned_for_oversize: bool,
}

fn texture_size(width: u32, height: u32) -> (u32, u32) {
    let pad = |n: u32| (n.saturating_add((n / 4).min(64)).saturating_add(31)) & !31;
    (pad(width), pad(height))
}

fn fits_texture(width: u32, height: u32, texture_width: u32, texture_height: u32) -> bool {
    let used = u64::from(width) * u64::from(height);
    let texture = u64::from(texture_width) * u64::from(texture_height);
    width <= texture_width
        && height <= texture_height
        && (texture <= 4 * used || texture <= 128 * 128)
}

fn acceptable_cache_size(width: u32, height: u32, swf_version: u8) -> bool {
    if swf_version > 9 {
        width < 8191 && height < 8191 && width * height < 16777215
    } else {
        width < 2880 && height < 2880
    }
}

impl BitmapCache {
    /// Forcefully make this BitmapCache invalid and require regeneration.
    /// This should be used for changes that aren't automatically detected, such as children.
    pub fn make_dirty(&mut self) {
        // Setting the old transform to something invalid is a cheap way of making it invalid,
        // without reserving an extra field for.
        self.matrix_a = f32::NAN;
        self.requires_full_target = false;
    }

    fn is_dirty(
        &self,
        other: &Matrix,
        bounds: &Rectangle<Twips>,
        exact: bool,
        source_width: u32,
        source_height: u32,
        region: Rectangle<i32>,
    ) -> bool {
        let same_matrix = self.matrix_a == other.a
            && self.matrix_b == other.b
            && self.matrix_c == other.c
            && self.matrix_d == other.d;
        !(same_matrix || !exact && self.drawn_within_slack(other, bounds))
            || self.source_width != source_width
            || self.source_height != source_height
            || self.draw_offset != Point::new(region.x_min, region.y_min)
            || self.texture.value.borrow().as_ref().is_none_or(|bitmap| {
                (bitmap.width, bitmap.height) != (region.width() as u32, region.height() as u32)
            })
    }

    fn drawn_within_slack(&self, matrix: &Matrix, bounds: &Rectangle<Twips>) -> bool {
        const SLACK_PIXELS: f64 = 0.25;
        let [a, b, c, d] = [matrix.a, matrix.b, matrix.c, matrix.d].map(f64::from);
        let det = a * d - b * c;
        if self.matrix_a.is_nan() || det == 0.0 {
            return false;
        }
        let [da, db, dc, dd] =
            [self.matrix_a, self.matrix_b, self.matrix_c, self.matrix_d].map(f64::from);
        let tx = matrix.tx.to_pixels();
        let ty = matrix.ty.to_pixels();
        let xs = [bounds.x_min.to_pixels() - tx, bounds.x_max.to_pixels() - tx];
        let ys = [bounds.y_min.to_pixels() - ty, bounds.y_max.to_pixels() - ty];
        xs.into_iter()
            .flat_map(|x| ys.map(|y| (x, y)))
            .all(|(x, y)| {
                let local_x = (d * x - c * y) / det;
                let local_y = (a * y - b * x) / det;
                let drawn_x = da * local_x + dc * local_y;
                let drawn_y = db * local_x + dd * local_y;
                (drawn_x - x).hypot(drawn_y - y) <= SLACK_PIXELS
            })
    }

    /// Clears any dirtiness and ensure there's an appropriately sized texture allocated
    #[expect(clippy::too_many_arguments)]
    fn update(
        &mut self,
        mc: &Mutation<'_>,
        renderer: &mut dyn RenderBackend,
        matrix: Matrix,
        source_width: u32,
        source_height: u32,
        actual_width: u32,
        actual_height: u32,
        draw_offset: Point<i32>,
        swf_version: u8,
        exact_size: bool,
    ) {
        self.matrix_a = matrix.a;
        self.matrix_b = matrix.b;
        self.matrix_c = matrix.c;
        self.matrix_d = matrix.d;
        self.source_width = source_width;
        self.source_height = source_height;
        self.draw_offset = draw_offset;
        if let Some(current) = &mut *self.texture.value.borrow_mut()
            && if exact_size {
                (actual_width, actual_height) == (self.texture_width, self.texture_height)
            } else {
                fits_texture(
                    actual_width,
                    actual_height,
                    self.texture_width,
                    self.texture_height,
                )
            }
        {
            current.width = actual_width;
            current.height = actual_height;
            return;
        }
        if renderer.is_offscreen_supported()
            && let Some(actual_width) = NonZero::new(actual_width)
            && let Some(actual_height) = NonZero::new(actual_height)
            && acceptable_cache_size(actual_width.get(), actual_height.get(), swf_version)
        {
            let grew = self.texture.value.borrow().is_some()
                && (actual_width.get() > self.texture_width
                    || actual_height.get() > self.texture_height);
            let (texture_width, texture_height) = if exact_size || !grew {
                (actual_width.get(), actual_height.get())
            } else {
                texture_size(actual_width.get(), actual_height.get())
            };
            let handle = NonZero::new(texture_width)
                .zip(NonZero::new(texture_height))
                .and_then(|(w, h)| renderer.create_empty_texture(w, h).ok())
                .map(|handle| (handle, texture_width, texture_height))
                .or_else(|| {
                    renderer
                        .create_empty_texture(actual_width, actual_height)
                        .ok()
                        .map(|handle| (handle, actual_width.get(), actual_height.get()))
                });
            let bitmap = handle.map(|(handle, texture_width, texture_height)| {
                self.texture_width = texture_width;
                self.texture_height = texture_height;
                let bytes = f64::from(texture_width) * f64::from(texture_height) * 4.0;
                mc.metrics()
                    .adjust_debt(bytes / crate::string::BYTES_PER_ALLOCATION);
                BitmapInfo {
                    width: actual_width.get(),
                    height: actual_height.get(),
                    handle,
                }
            });
            self.texture.value.replace(bitmap);
        } else {
            self.texture.value.take();
        }
    }

    /// Explicitly clears the cached value and drops any resources.
    /// This should only be used in situations where you can't render to the cache and it needs to be
    /// temporarily disabled.
    fn clear(&mut self) {
        self.texture.value.take();
    }

    fn bitmap(&self, textures: &mut ExpiringValues<BitmapInfo>) -> Option<BitmapInfo> {
        textures.used(&self.texture);
        self.texture.value.borrow().clone()
    }
}

#[derive(Clone)]
pub struct RenderOptions {
    /// Whether to skip rendering masks.
    ///
    /// Masks are usually skipped when rendering, but when e.g. rendering
    /// the mask itself, it can't be skipped.
    ///
    /// Masks are skipped by default.
    pub skip_masks: bool,

    /// Whether to apply object's base transform.
    ///
    /// For instance, when calling BitmapData.draw, object's transform is not
    /// applied.
    ///
    /// Transform is applied by default.
    pub apply_transform: bool,

    /// Whether to apply base transform's matrix when rendering.
    ///
    /// Sometimes we need to render an object without applying its matrix, but
    /// with applying other parts of its transform (e.g. color transform).
    /// This happens e.g. when rendering alpha masks.
    ///
    /// Matrix is applied by default.
    pub apply_matrix: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            apply_transform: true,
            skip_masks: true,
            apply_matrix: true,
        }
    }
}

#[derive(Clone, Collect, Debug)]
#[collect(no_drop)]
pub enum RenderMask<'gc> {
    /// There's no mask.
    None,

    /// Stencil masks are the classic, default masks used in Flash Player.
    ///
    /// The masker behaves like a stencil, and masks everything outside its
    /// rendered pixels irrespectively of the pixels themselves.
    /// The maskee acts like being masked with the masker's hit test image.
    Stencil(DisplayObject<'gc>),

    /// Alpha masks are the more advanced (and more intuitive) masks used when
    /// CAB is enabled.
    ///
    /// The maskee is being masked based on the value of the masker's alpha
    /// channel.
    Alpha(DisplayObject<'gc>),
}

#[derive(Clone, Copy, Collect)]
#[collect(no_drop)]
enum InstanceName<'gc> {
    Unassigned,
    Generated(i32),
    String(AvmString<'gc>),
}

impl<'gc> InstanceName<'gc> {
    fn text(self) -> Option<Cow<'gc, WStr>> {
        match self {
            Self::Unassigned => None,
            Self::Generated(id) => Some(Cow::Owned(WString::from_utf8_owned(format!(
                "instance{id}"
            )))),
            Self::String(name) => Some(Cow::Borrowed(name.as_wstr())),
        }
    }
}

#[derive(Clone, Collect)]
#[collect(no_drop)]
// Ensure this always has the same alignment as its subclasses (needed for `Gc` casts).
#[repr(align(8))]
pub struct DisplayObjectBase<'gc> {
    rare: OnceLock<Box<RareDisplayObjectFields<'gc>>>,
    filters: RefCell<Box<[Filter]>>,
    parent: Lock<Option<DisplayObject<'gc>>>,
    place_frame: Cell<u16>,
    depth: Cell<Depth>,
    ratio: Cell<u16>,
    name: Lock<InstanceName<'gc>>,
    clip_depth: Cell<Depth>,

    // The transform of this display object.
    // (Split into several fields for easier access)
    matrix: Cell<Matrix>,
    color_transform: Cell<ColorTransform>,

    // Cached transform properties `_xscale`, `_yscale`, `_rotation`.
    // These are expensive to calculate, so they will be calculated and cached
    // when AS requests one of these properties.
    rotation: Cell<Degrees>,
    scale_x: Cell<Percent>,
    scale_y: Cell<Percent>,
    skew: Cell<f64>,

    /// The blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    blend_mode: Cell<ExtendedBlendMode>,

    /// Bit flags for various display object properties.
    flags: Cell<DisplayObjectFlags>,

    global_matrix: Cell<(u32, Matrix)>,

    interpolation: Cell<(u64, Matrix, Matrix)>,
}

#[derive(Clone, Collect, Default)]
#[collect(no_drop)]
struct RareDisplayObjectFields<'gc> {
    perspective_projection: Cell<Option<PerspectiveProjection>>,
    tz: Cell<f64>,
    sound_transform: Cell<SoundTransform>,
    masker: Lock<Option<DisplayObject<'gc>>>,
    maskee: Lock<Option<DisplayObject<'gc>>>,
    meta_data: Lock<Option<Avm2Object<'gc>>>,
    opaque_background: Cell<Option<Color>>,
    blend_shader: RefCell<Option<PixelBenderShaderHandle>>,
    cache: RefCell<Option<BitmapCache>>,
    // ActionScript sees scrollRect writes immediately. Rendering and coordinate
    // conversions use the previous rectangle until pre_render.
    next_scroll_rect: Cell<Rectangle<Twips>>,
    scroll_rect: Cell<Option<Rectangle<Twips>>>,
    scaling_grid: Cell<Rectangle<Twips>>,
}

const NOT_INTERPOLATED: (u64, Matrix, Matrix) = (u64::MAX, Matrix::IDENTITY, Matrix::IDENTITY);

impl Default for DisplayObjectBase<'_> {
    fn default() -> Self {
        Self {
            rare: OnceLock::new(),
            filters: Default::default(),
            parent: Default::default(),
            place_frame: Default::default(),
            depth: Default::default(),
            ratio: Default::default(),
            name: Lock::new(InstanceName::Unassigned),
            clip_depth: Default::default(),
            matrix: Default::default(),
            color_transform: Default::default(),
            rotation: Cell::new(Degrees::from_radians(0.0)),
            scale_x: Cell::new(Percent::from_unit(1.0)),
            scale_y: Cell::new(Percent::from_unit(1.0)),
            skew: Cell::new(0.0),
            blend_mode: Default::default(),
            flags: Cell::new(
                DisplayObjectFlags::VISIBLE
                    .union(DisplayObjectFlags::FRAME_WORK)
                    .union(DisplayObjectFlags::ENTER_FRAME_WORK),
            ),
            global_matrix: Cell::new((0, Matrix::IDENTITY)),
            interpolation: Cell::new(NOT_INTERPOLATED),
        }
    }
}

thread_local! {
    static GLOBAL_MATRIX_GENERATION: Cell<u32> = const { Cell::new(0) };
    static LAST_GLOBAL_MATRIX_GENERATION: Cell<u32> = const { Cell::new(0) };
}

/// Only for code that can't move or reparent display objects.
pub struct GlobalMatrixCache {
    was_enabled: bool,
}

impl GlobalMatrixCache {
    pub fn enable() -> Self {
        Self {
            was_enabled: set_global_matrix_cache(true),
        }
    }

    pub fn suspend() -> Self {
        Self {
            was_enabled: set_global_matrix_cache(false),
        }
    }
}

impl Drop for GlobalMatrixCache {
    fn drop(&mut self) {
        set_global_matrix_cache(self.was_enabled);
    }
}

fn set_global_matrix_cache(enabled: bool) -> bool {
    let generation = if enabled {
        LAST_GLOBAL_MATRIX_GENERATION.with(|last| {
            let next = last.get().wrapping_add(1).max(1);
            last.set(next);
            next
        })
    } else {
        0
    };
    GLOBAL_MATRIX_GENERATION.replace(generation) != 0
}

impl<'gc> DisplayObjectBase<'gc> {
    fn rare_fields(&self) -> Option<&RareDisplayObjectFields<'gc>> {
        self.rare.get().map(Box::as_ref)
    }

    fn init_rare_fields(&self) -> &RareDisplayObjectFields<'gc> {
        // SAFETY: The default fields contain no GC pointers.
        unsafe { self.rare.unlock_unchecked() }.get_or_init(Box::default)
    }

    fn write_rare_fields(this: &Write<Self>) -> &Write<RareDisplayObjectFields<'gc>> {
        // SAFETY: The box belongs exclusively to the base covered by this write barrier.
        unsafe { Write::assume(this.init_rare_fields()) }
    }

    fn contains_flag(&self, flag: DisplayObjectFlags) -> bool {
        self.flags.get().contains(flag)
    }

    fn set_flag(&self, flag: DisplayObjectFlags, value: bool) {
        let mut flags = self.flags.get();
        flags.set(flag, value);
        self.flags.set(flags);
    }

    /// Reset all properties that would be adjusted by a movie load.
    fn reset_for_movie_load(&self) {
        let flags_to_keep = self.flags.get() & DisplayObjectFlags::LOCK_ROOT;
        self.flags.set(flags_to_keep | DisplayObjectFlags::VISIBLE);
    }

    fn depth(&self) -> Depth {
        self.depth.get()
    }

    fn set_depth(&self, depth: Depth) {
        self.depth.set(depth);
    }

    fn place_frame(&self) -> u16 {
        self.place_frame.get()
    }

    fn set_place_frame(&self, frame: u16) {
        self.place_frame.set(frame);
    }

    fn transform(&self, apply_matrix: bool) -> Transform {
        Transform {
            matrix: if apply_matrix {
                self.matrix.get()
            } else {
                Matrix::IDENTITY
            },
            color_transform: self.color_transform.get(),
            perspective_projection: self.perspective_projection(),
            tz: self.z(),
        }
    }

    fn interpolated_matrix(&self, frame: u64, alpha: f32) -> Matrix {
        let current = self.matrix.get();
        let (seen, previous, last) = self.interpolation.get();
        let previous = match frame.checked_sub(seen) {
            Some(0) => previous,
            Some(1) => last,
            _ => current,
        };
        self.interpolation.set((frame, previous, current));
        if moved_smoothly(&previous, &current) {
            lerp_matrix(&previous, &current, alpha)
        } else {
            current
        }
    }

    pub fn matrix(&self) -> Matrix {
        self.matrix.get()
    }

    pub fn set_matrix(&self, matrix: Matrix) {
        self.matrix.set(matrix);
        self.set_scale_rotation_cached(false);
    }

    pub fn color_transform(&self) -> ColorTransform {
        self.color_transform.get()
    }

    pub fn set_color_transform(&self, color_transform: ColorTransform) {
        self.color_transform.set(color_transform);
    }

    pub fn perspective_projection(&self) -> Option<PerspectiveProjection> {
        self.rare_fields()
            .and_then(|fields| fields.perspective_projection.get())
    }

    pub fn set_perspective_projection(
        &self,
        perspective_projection: Option<PerspectiveProjection>,
    ) -> bool {
        if perspective_projection.is_none() && self.rare_fields().is_none() {
            return false;
        }
        let old = self
            .init_rare_fields()
            .perspective_projection
            .replace(perspective_projection);
        perspective_projection != old
    }

    fn x(&self) -> Twips {
        self.matrix.get().tx
    }

    fn set_x(&self, x: Twips) -> bool {
        let mut matrix = self.matrix.get();
        let changed = matrix.tx != x;
        matrix.tx = x;
        self.matrix.set(matrix);
        self.set_transformed_by_script(true);
        changed
    }

    fn y(&self) -> Twips {
        self.matrix.get().ty
    }

    fn set_y(&self, y: Twips) -> bool {
        let mut matrix = self.matrix.get();
        let changed = matrix.ty != y;
        matrix.ty = y;
        self.matrix.set(matrix);
        self.set_transformed_by_script(true);
        changed
    }

    fn z(&self) -> f64 {
        self.rare_fields().map_or(0.0, |fields| fields.tz.get())
    }

    fn set_z(&self, tz: f64) -> bool {
        let changed = self.z() != tz;
        self.set_transformed_by_script(true);
        self.init_rare_fields().tz.set(tz);
        changed
    }

    /// Caches the scale and rotation factors for this display object, if necessary.
    /// Calculating these requires heavy trig ops, so we only do it when `_xscale`, `_yscale` or
    /// `_rotation` is accessed.
    fn cache_scale_rotation(&self) {
        if !self.scale_rotation_cached() {
            let Matrix { a, b, c, d, .. } = self.matrix.get();
            let a = f64::from(a);
            let b = f64::from(b);
            let c = f64::from(c);
            let d = f64::from(d);

            // If this object's transform matrix is:
            // [[a c tx]
            //  [b d ty]]
            // After transformation, the X-axis and Y-axis will turn into the column vectors x' = <a, b> and y' = <c, d>.
            // We derive the scale, rotation, and skew values from these transformed axes.
            // The skew value is not exposed by ActionScript, but is remembered internally.
            // xscale = len(x')
            // yscale = len(y')
            // rotation = atan2(b, a)  (the rotation of x' from the normal x-axis).
            // skew = atan2(-c, d) - atan2(b, a)  (the signed difference between y' and x' rotation)

            // This can produce some surprising results due to the overlap between flipping/rotation/skewing.
            // For example, in Flash, using Modify->Transform->Flip Horizontal and then tracing _xscale, _yscale, and _rotation
            // will output 100, 100, and 180. (a horizontal flip could also be a 180 degree skew followed by 180 degree rotation!)
            let rotation_x = f64::atan2(b, a);
            let rotation_y = f64::atan2(-c, d);
            let scale_x = f64::sqrt(a * a + b * b);
            let scale_y = f64::sqrt(c * c + d * d);
            self.rotation.set(Degrees::from_radians(rotation_x));
            self.scale_x.set(Percent::from_unit(scale_x));
            self.scale_y.set(Percent::from_unit(scale_y));
            self.skew.set(rotation_y - rotation_x);
        }
    }

    fn rotation(&self) -> Degrees {
        self.cache_scale_rotation();
        self.rotation.get()
    }

    fn set_rotation(&self, degrees: Degrees) -> bool {
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        let changed = self.rotation.get() != degrees;
        self.rotation.set(degrees);

        // FIXME - this isn't quite correct. In Flash player,
        // trying to set rotation to NaN does nothing if the current
        // matrix 'b' and 'd' terms are both zero. However, if one
        // of those terms is non-zero, then the entire matrix gets
        // modified in a way that depends on its starting values.
        // I haven't been able to figure out how to reproduce those
        // values, so for now, we never modify the matrix if the
        // rotation is NaN. Hopefully, there are no SWFs depending
        // on the weird behavior when b or d is non-zero.
        if degrees.into_radians().is_nan() {
            return changed;
        }

        let skew = self.skew.get();
        let cos_x = f64::cos(degrees.into_radians());
        let sin_x = f64::sin(degrees.into_radians());
        let cos_y = f64::cos(degrees.into_radians() + skew);
        let sin_y = f64::sin(degrees.into_radians() + skew);
        let scale_x = self.scale_x.get().unit();
        let scale_y = self.scale_y.get().unit();
        let mut matrix = self.matrix.get();
        matrix.a = (scale_x * cos_x) as f32;
        matrix.b = (scale_x * sin_x) as f32;
        matrix.c = (scale_y * -sin_y) as f32;
        matrix.d = (scale_y * cos_y) as f32;
        self.matrix.set(matrix);

        changed
    }

    fn scale_x(&self) -> Percent {
        self.cache_scale_rotation();
        self.scale_x.get()
    }

    fn set_scale_x(&self, mut value: Percent) -> bool {
        let changed = self.scale_x.get() != value;
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        self.scale_x.set(value);

        // Note - in order to match Flash's behavior, the 'scale_x' field is set to NaN
        // (which gets reported back to ActionScript), but we treat it as 0 for
        // the purposes of updating the matrix
        if value.percent().is_nan() {
            value = 0.0.into();
        }

        // Similarly, a rotation of `NaN` can be reported to ActionScript, but we
        // treat it as 0.0 when calculating the matrix
        let mut rot = self.rotation.get().into_radians();
        if rot.is_nan() {
            rot = 0.0;
        }

        let cos = f64::cos(rot);
        let sin = f64::sin(rot);
        let mut matrix = self.matrix.get();
        matrix.a = (cos * value.unit()) as f32;
        matrix.b = (sin * value.unit()) as f32;
        self.matrix.set(matrix);

        changed
    }

    fn scale_y(&self) -> Percent {
        self.cache_scale_rotation();
        self.scale_y.get()
    }

    fn set_scale_y(&self, mut value: Percent) -> bool {
        let changed = self.scale_y.get() != value;
        self.set_transformed_by_script(true);
        self.cache_scale_rotation();
        self.scale_y.set(value);

        // Note - in order to match Flash's behavior, the 'scale_y' field is set to NaN
        // (which gets reported back to ActionScript), but we treat it as 0 for
        // the purposes of updating the matrix
        if value.percent().is_nan() {
            value = 0.0.into();
        }

        // Similarly, a rotation of `NaN` can be reported to ActionScript, but we
        // treat it as 0.0 when calculating the matrix
        let mut rot = self.rotation.get().into_radians();
        if rot.is_nan() {
            rot = 0.0;
        }

        let skew = self.skew.get();
        let cos = f64::cos(rot + skew);
        let sin = f64::sin(rot + skew);
        let mut matrix = self.matrix.get();
        matrix.c = (-sin * value.unit()) as f32;
        matrix.d = (cos * value.unit()) as f32;
        self.matrix.set(matrix);

        changed
    }

    fn set_name(this: &Write<Self>, name: InstanceName<'gc>) {
        unlock!(this, Self, name).set(name);
    }

    fn filters(&self) -> Ref<'_, [Filter]> {
        Ref::map(self.filters.borrow(), |filters| &**filters)
    }

    fn set_filters(&self, filters: Box<[Filter]>) -> bool {
        let changed = filters != *self.filters.borrow();
        self.filters.replace(filters);
        if changed {
            self.recheck_cache_as_bitmap();
        }
        changed
    }

    fn alpha(&self) -> f64 {
        f64::from(self.color_transform().a_multiply)
    }

    fn set_alpha(&self, value: f64) -> bool {
        self.set_transformed_by_script(true);
        let value = Fixed8::from_f64(value);
        let mut tf = self.color_transform.get();
        let changed = tf.a_multiply != value;
        tf.a_multiply = value;
        self.color_transform.set(tf);
        changed
    }

    fn clip_depth(&self) -> Depth {
        self.clip_depth.get()
    }

    fn set_clip_depth(&self, depth: Depth) {
        self.clip_depth.set(depth);
    }

    fn parent(&self) -> Option<DisplayObject<'gc>> {
        self.parent.get()
    }

    /// You should almost always use `DisplayObject.set_parent` instead, which
    /// properly handles 'orphan' movie clips
    fn set_parent_ignoring_orphan_list(this: &Write<Self>, parent: Option<DisplayObject<'gc>>) {
        unlock!(this, Self, parent).set(parent)
    }

    fn avm1_removed(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::AVM1_REMOVED)
    }

    fn avm1_pending_removal(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::AVM1_PENDING_REMOVAL)
    }

    pub fn should_skip_next_enter_frame(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::SKIP_NEXT_ENTER_FRAME)
    }

    pub fn set_skip_next_enter_frame(&self, skip: bool) {
        self.set_flag(DisplayObjectFlags::SKIP_NEXT_ENTER_FRAME, skip);
    }

    fn set_avm1_removed(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::AVM1_REMOVED, value);
    }

    fn set_avm1_pending_removal(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::AVM1_PENDING_REMOVAL, value);
    }

    fn scale_rotation_cached(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::SCALE_ROTATION_CACHED)
    }

    fn set_scale_rotation_cached(&self, set_flag: bool) {
        let flags = if set_flag {
            self.flags.get() | DisplayObjectFlags::SCALE_ROTATION_CACHED
        } else {
            self.flags.get() - DisplayObjectFlags::SCALE_ROTATION_CACHED
        };
        self.flags.set(flags);
    }

    pub fn sound_transform(&self) -> SoundTransform {
        self.rare_fields()
            .map(|fields| fields.sound_transform.get())
            .unwrap_or_default()
    }

    pub fn set_sound_transform(&self, sound_transform: SoundTransform) {
        self.init_rare_fields().sound_transform.set(sound_transform);
    }

    fn visible(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::VISIBLE)
    }

    fn set_visible(&self, value: bool) -> bool {
        let changed = self.visible() != value;
        self.set_flag(DisplayObjectFlags::VISIBLE, value);
        changed
    }

    fn blend_mode(&self) -> ExtendedBlendMode {
        self.blend_mode.get()
    }

    fn set_blend_mode(&self, value: ExtendedBlendMode) -> bool {
        self.blend_mode.replace(value) != value
    }

    fn blend_shader(&self) -> Option<PixelBenderShaderHandle> {
        self.rare_fields()?.blend_shader.borrow().clone()
    }

    fn set_blend_shader(&self, value: Option<PixelBenderShaderHandle>) {
        *self.init_rare_fields().blend_shader.borrow_mut() = value;
    }

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with this color.
    fn opaque_background(&self) -> Option<Color> {
        self.rare_fields()
            .and_then(|fields| fields.opaque_background.get())
    }

    /// The opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    fn set_opaque_background(&self, value: Option<Color>) -> bool {
        let value = value.map(|mut color| {
            color.a = 255;
            color
        });
        if self.opaque_background() == value {
            return false;
        }
        self.init_rare_fields().opaque_background.set(value);
        true
    }

    fn is_root(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::IS_ROOT)
    }

    fn set_is_root(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::IS_ROOT, value);
    }

    fn lock_root(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::LOCK_ROOT)
    }

    fn set_lock_root(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::LOCK_ROOT, value);
    }

    fn transformed_by_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::TRANSFORMED_BY_SCRIPT)
    }

    fn set_transformed_by_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::TRANSFORMED_BY_SCRIPT, value);
    }

    fn placed_by_avm1_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::PLACED_BY_AVM1_SCRIPT)
    }

    fn set_placed_by_avm1_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::PLACED_BY_AVM1_SCRIPT, value);
    }

    fn placed_by_avm2_script(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::PLACED_BY_AVM2_SCRIPT)
    }

    fn set_placed_by_avm2_script(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::PLACED_BY_AVM2_SCRIPT, value);
    }

    fn manual_frame_construct(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::MANUAL_FRAME_CONSTRUCT)
    }

    fn set_manual_frame_construct(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::MANUAL_FRAME_CONSTRUCT, value);
    }

    fn is_bitmap_cached_preference(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::CACHE_AS_BITMAP)
    }

    fn set_bitmap_cached_preference(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::CACHE_AS_BITMAP, value);
        self.recheck_cache_as_bitmap();
    }

    fn bitmap_cache_mut(&self) -> Option<RefMut<'_, BitmapCache>> {
        RefMut::filter_map(self.rare_fields()?.cache.borrow_mut(), Option::as_mut).ok()
    }

    /// Invalidates a cached bitmap, if it exists.
    /// This may only be called once per frame - the first call will return true, regardless of
    /// if there was a cache.
    /// Any subsequent calls will return false, indicating that you do not need to invalidate the ancestors.
    /// This is reset during rendering.
    fn invalidate_cached_bitmap(&self) -> bool {
        if self.contains_flag(DisplayObjectFlags::CACHE_INVALIDATED) {
            return false;
        }
        if let Some(mut cache) = self.bitmap_cache_mut() {
            cache.make_dirty();
        }
        self.set_flag(DisplayObjectFlags::CACHE_INVALIDATED, true);
        true
    }

    fn clear_invalidate_flag(&self) {
        self.set_flag(DisplayObjectFlags::CACHE_INVALIDATED, false);
    }

    fn recheck_cache_as_bitmap(&self) {
        if self.is_bitmap_cached_preference() || !self.filters.borrow().is_empty() {
            self.init_rare_fields()
                .cache
                .borrow_mut()
                .get_or_insert_default();
        } else if let Some(fields) = self.rare_fields() {
            fields.cache.replace(None);
        }
    }

    fn instantiated_by_timeline(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::INSTANTIATED_BY_TIMELINE)
    }

    fn set_instantiated_by_timeline(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::INSTANTIATED_BY_TIMELINE, value);
    }

    fn has_scroll_rect(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_SCROLL_RECT)
    }

    fn set_has_scroll_rect(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_SCROLL_RECT, value);
    }

    fn has_explicit_name(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_EXPLICIT_NAME)
    }

    fn set_has_explicit_name(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_EXPLICIT_NAME, value);
    }

    fn masker(&self) -> Option<DisplayObject<'gc>> {
        self.rare_fields().and_then(|fields| fields.masker.get())
    }

    fn set_masker(this: &Write<Self>, node: Option<DisplayObject<'gc>>) {
        let fields = Self::write_rare_fields(this);
        unlock!(fields, RareDisplayObjectFields, masker).set(node);
    }

    fn maskee(&self) -> Option<DisplayObject<'gc>> {
        self.rare_fields().and_then(|fields| fields.maskee.get())
    }

    fn set_maskee(this: &Write<Self>, node: Option<DisplayObject<'gc>>) {
        let fields = Self::write_rare_fields(this);
        unlock!(fields, RareDisplayObjectFields, maskee).set(node);
    }

    fn meta_data(&self) -> Option<Avm2Object<'gc>> {
        self.rare_fields().and_then(|fields| fields.meta_data.get())
    }

    fn set_meta_data(this: &Write<Self>, value: Avm2Object<'gc>) {
        let fields = Self::write_rare_fields(this);
        unlock!(fields, RareDisplayObjectFields, meta_data).set(Some(value));
    }

    pub fn has_matrix3d_stub(&self) -> bool {
        self.contains_flag(DisplayObjectFlags::HAS_MATRIX3D_STUB)
    }

    pub fn set_has_matrix3d_stub(&self, value: bool) {
        self.set_flag(DisplayObjectFlags::HAS_MATRIX3D_STUB, value)
    }
}

/// Indicates which kind of bounds should be returned by `self_bounds`.
/// In most cases `BoundsMode::Engine` should be used.
#[derive(Copy, Clone, Debug)]
pub enum BoundsMode {
    /// The bounds visible on the stage (e.g. takes MorphShape ratio into
    /// account). Used for hit testing and rendering.
    Engine,

    /// The bounds returned by ActionScript (e.g. doesn't take MorphShape
    /// ratio into account - always uses ratio 0 AKA start shape).
    /// This is used in AVM1 in MovieClip::getBounds(), getRect(), _width, _height, hitTest (object)
    /// Used in AVM2 in DO::getBounds(), width, height, hitTestObject()
    /// Used in both AVM1 and AVM2 for Transform.pixelBounds.
    Script,

    /// Like `BoundsMode::Script`, but excludes drawing and shape strokes from
    /// the final bounds. This is used to implement AVM2 `DisplayObject.getRect`
    ScriptWithoutStrokes,
}

impl BoundsMode {
    pub fn includes_strokes(self) -> bool {
        // All bounds modes except `ScriptWithoutStrokes` include strokes.
        !matches!(self, BoundsMode::ScriptWithoutStrokes)
    }
}

struct DrawCacheInfo {
    bitmap: BitmapInfo,
    dirty: bool,
    base_transform: Transform,
    offset: Point<Twips>,
    crop: swf::PointDelta<Twips>,
    clipped: bool,
    filters: Vec<Filter>,
}

fn moved_smoothly(from: &Matrix, to: &Matrix) -> bool {
    const MAX_STEP: u32 = 100 * Twips::TWIPS_PER_PIXEL as u32;
    from != to
        && from.tx.get().abs_diff(to.tx.get()) <= MAX_STEP
        && from.ty.get().abs_diff(to.ty.get()) <= MAX_STEP
        && from.determinant() * to.determinant() > 0.0
}

fn lerp_matrix(from: &Matrix, to: &Matrix, alpha: f32) -> Matrix {
    use std::f32::consts::{PI, TAU};
    let lerp = |from: f32, to: f32| from + (to - from) * alpha;
    let lerp_twips = |from: Twips, to: Twips| {
        Twips::new(lerp(from.get() as f32, to.get() as f32).round() as i32)
    };
    let mut matrix = Matrix {
        tx: lerp_twips(from.tx, to.tx),
        ty: lerp_twips(from.ty, to.ty),
        ..*to
    };
    if (from.a, from.b, from.c, from.d) != (to.a, to.b, to.c, to.d) {
        let rotation_and_rest = |m: &Matrix| {
            let scale_x = m.a.hypot(m.b);
            let skew = (m.a * m.c + m.b * m.d) / scale_x;
            (m.b.atan2(m.a), scale_x, skew, m.determinant() / scale_x)
        };
        let (from_angle, from_scale_x, from_skew, from_scale_y) = rotation_and_rest(from);
        let (to_angle, to_scale_x, to_skew, to_scale_y) = rotation_and_rest(to);
        let turn = (to_angle - from_angle + PI).rem_euclid(TAU) - PI;
        let (sin, cos) = (from_angle + turn * alpha).sin_cos();
        let scale_x = lerp(from_scale_x, to_scale_x);
        let skew = lerp(from_skew, to_skew);
        let scale_y = lerp(from_scale_y, to_scale_y);
        matrix.a = cos * scale_x;
        matrix.b = sin * scale_x;
        matrix.c = cos * skew - sin * scale_y;
        matrix.d = sin * skew + cos * scale_y;
    }
    matrix
}

/// Extra source pixels needed on either side of a cropped filter target.
fn add_filter_reach(reach: Point<i32>, filter: &Filter, view: &Matrix) -> Option<Point<i32>> {
    let mut blur = match filter {
        Filter::BlurFilter(blur) => blur.clone(),
        Filter::GlowFilter(glow) => glow.inner_blur_filter(),
        Filter::ColorMatrixFilter(_) => return Some(reach),
        _ => return None,
    };
    // Include the linear samples used to shrink and grow wide blurs.
    blur.scale(view.a, view.d);
    let padding = |width: swf::Fixed16| {
        (width.to_f64().max(1.0).ceil() as i32 + 4) * i32::from(blur.num_passes())
    };
    Some(Point::new(
        reach.x.saturating_add(padding(blur.blur_x)),
        reach.y.saturating_add(padding(blur.blur_y)),
    ))
}

fn visible_cache_rect(
    full: Rectangle<i32>,
    origin: Point<Twips>,
    view: Rectangle<Twips>,
    reach: Point<i32>,
) -> Rectangle<i32> {
    // Pan in blocks so short movements reuse the cache. Each block also spans
    // whole samples when the backend blurs at half or quarter size.
    const BLOCK: i32 = 32;
    let axis = |min: i32, max: i32, origin: Twips, lo: Twips, hi: Twips, pad: i32| {
        let origin = origin.to_pixels();
        let lo = ((lo.to_pixels() - origin).floor() as i32)
            .saturating_sub(pad)
            .clamp(min, max);
        let hi = ((hi.to_pixels() - origin).ceil() as i32)
            .saturating_add(pad)
            .clamp(min, max);
        if lo >= hi {
            return (lo, lo);
        }
        let start = min + (lo - min).div_euclid(BLOCK) * BLOCK;
        let end = min + (hi - min + BLOCK - 1).div_euclid(BLOCK) * BLOCK;
        (start.clamp(min, max), end.clamp(min, max))
    };
    let (x_min, x_max) = axis(
        full.x_min, full.x_max, origin.x, view.x_min, view.x_max, reach.x,
    );
    let (y_min, y_max) = axis(
        full.y_min, full.y_max, origin.y, view.y_min, view.y_max, reach.y,
    );
    Rectangle {
        x_min,
        x_max,
        y_min,
        y_max,
    }
}

fn record_cache<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    base_transform: &Transform,
    offset: Point<Twips>,
    scale9: Option<(DisplayObject<'gc>, Scale9)>,
) -> CommandList {
    let mut transform_stack = TransformStack::new();
    transform_stack.push(&Transform {
        color_transform: Default::default(),
        matrix: Matrix {
            tx: -offset.x,
            ty: -offset.y,
            ..base_transform.matrix
        },
        perspective_projection: base_transform.perspective_projection,
        tz: Default::default(),
    });
    let mut offscreen_context = RenderContext {
        renderer: context.renderer,
        commands: CommandList::new(),
        cache_draws: context.cache_draws,
        gc_context: context.gc_context,
        library: context.library,
        ui: context.ui,
        transform_stack: &mut transform_stack,
        is_offscreen: true,
        bitmap_cache: context.bitmap_cache,
        stage: context.stage,
        scale9,
        interpolation: context.interpolation,
        cache_root: context
            .interpolation
            .map(|_| cache_root_for(context.cache_root, this)),
    };
    this.render_self(&mut offscreen_context);
    offscreen_context.commands
}

fn crop_cache_commands(commands: &mut CommandList, crop: swf::PointDelta<Twips>) -> bool {
    use ruffle_render::commands::Command;
    // Layers can have their own sampling coordinates. A blend shader can read
    // the background anywhere in the full target.
    if commands.commands.iter().any(|command| {
        matches!(
            command,
            Command::Blend(..) | Command::RenderAlphaMask { .. } | Command::RenderStage3D { .. }
        )
    }) {
        return false;
    }
    for command in &mut commands.commands {
        let matrix = match command {
            Command::RenderBitmap {
                transform,
                pixel_snapping,
                ..
            } => {
                pixel_snapping.apply(&mut transform.matrix);
                *pixel_snapping = PixelSnapping::Never;
                &mut transform.matrix
            }
            Command::RenderShape { transform, .. } => &mut transform.matrix,
            Command::DrawRect { matrix, .. }
            | Command::DrawLine { matrix, .. }
            | Command::DrawLineRect { matrix, .. } => matrix,
            _ => continue,
        };
        matrix.tx -= crop.dx;
        matrix.ty -= crop.dy;
    }
    true
}

pub fn render_base<'gc>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    options: RenderOptions,
) {
    if options.skip_masks && this.maskee().is_some() {
        // Skip rendering masks (unless we are rendering one explicitly).
        return;
    }

    if options.apply_transform {
        let mut transform = this.base().transform(options.apply_matrix);
        if let (true, Some((frame, alpha)), None) = (
            options.apply_matrix,
            context.interpolation,
            context.cache_root,
        ) {
            transform.matrix = this.base().interpolated_matrix(frame, alpha);
        }
        context.transform_stack.push(&transform);

        // A zero multiplier also cancels every alpha offset further down the tree.
        let color = &context.transform_stack.transform().color_transform;
        if color.a_multiply == Fixed8::ZERO
            && color.a_add <= 0
            && this.blend_mode() == ExtendedBlendMode::Normal
            && !context.commands.drawing_mask()
        {
            context.transform_stack.pop();
            return;
        }
    }

    let scale9 = this
        .scale9()
        .filter(|_| {
            options.apply_transform
                && options.apply_matrix
                && this.maskee().is_none()
                && !context.commands.drawing_mask()
        })
        .map(|scale9| (this, scale9));
    let outer_scale9 = scale9.map(|scale9| context.scale9.replace(scale9));

    let blend_mode = this.blend_mode();
    let original_commands = if blend_mode != ExtendedBlendMode::Normal {
        Some(std::mem::take(&mut context.commands))
    } else {
        None
    };

    let cached = match context.bitmap_cache {
        BitmapCacheMode::Stage => this.is_bitmap_cached(),
        BitmapCacheMode::Draw if !options.apply_transform => false,
        _ => this.filters().iter().any(|filter| !filter.impotent()),
    };
    let mut outside_stage = false;
    let mut prepared_commands = None;
    let cache_info = if cached {
        let base_transform = context.transform_stack.transform();
        let view_matrix = match context.bitmap_cache {
            BitmapCacheMode::Stage | BitmapCacheMode::StageFiltersOnly => {
                context.stage.view_matrix()
            }
            BitmapCacheMode::Draw => Matrix::IDENTITY,
        };
        let bounds: Rectangle<Twips> = this.render_bounds_with_transform(
            &base_transform.matrix,
            false, // we want to do the filter growth for this object ourselves, to know the offsets
            &view_matrix,
        );
        let width = bounds.width().to_pixels().ceil().max(0.0);
        let height = bounds.height().to_pixels().ceil().max(0.0);
        if width <= u16::MAX as f64 && height <= u16::MAX as f64 {
            let width = width as u32;
            let height = height as u32;
            let mut filter_rect = Rectangle {
                x_min: Twips::ZERO,
                x_max: Twips::from_pixels_i32(width as i32),
                y_min: Twips::ZERO,
                y_max: Twips::from_pixels_i32(height as i32),
            };
            let exact_size = this.filters().iter().any(|filter| {
                !filter.impotent()
                    && matches!(
                        filter,
                        Filter::DisplacementMapFilter(_) | Filter::ShaderFilter(_)
                    )
            });
            for filter in this.filters().iter().filter(|filter| !filter.impotent()) {
                let mut filter = filter.clone();
                // Scaling is done by the view matrix only, nothing in-between
                filter.scale(view_matrix.a, view_matrix.d);
                filter_rect = filter.calculate_dest_rect(filter_rect);
            }
            let mut filter_rect = Rectangle {
                x_min: filter_rect.x_min.to_pixels().floor() as i32,
                x_max: filter_rect.x_max.to_pixels().ceil() as i32,
                y_min: filter_rect.y_min.to_pixels().floor() as i32,
                y_max: filter_rect.y_max.to_pixels().ceil() as i32,
            };
            let full = filter_rect;
            let offset = Point::new(
                bounds.x_min - base_transform.matrix.tx + Twips::from_pixels_i32(full.x_min),
                bounds.y_min - base_transform.matrix.ty + Twips::from_pixels_i32(full.y_min),
            );
            let view = context.stage.view_bounds();
            // Smaller caches can move across the stage without repainting.
            if !context.is_offscreen
                && (f64::from(filter_rect.width()) > view.width().to_pixels()
                    || f64::from(filter_rect.height()) > view.height().to_pixels())
                && base_transform.tz == 0.0
                && base_transform.perspective_projection.is_none()
                && acceptable_cache_size(
                    filter_rect.width() as u32,
                    filter_rect.height() as u32,
                    this.swf_version(),
                )
                && context.renderer.should_crop_bitmap_cache(
                    filter_rect.width() as u32,
                    filter_rect.height() as u32,
                )
                && let Some(reach) = this
                    .filters()
                    .iter()
                    .filter(|f| !f.impotent())
                    .try_fold(Point::new(1, 1), |reach, filter| {
                        add_filter_reach(reach, filter, &view_matrix)
                    })
            {
                let mut origin = Point::new(bounds.x_min, bounds.y_min);
                if let Some(scroll) = this.scroll_rect() {
                    origin +=
                        base_transform.matrix * swf::PointDelta::new(-scroll.x_min, -scroll.y_min);
                }
                filter_rect = visible_cache_rect(filter_rect, origin, view, reach);
                outside_stage = filter_rect.width() == 0 || filter_rect.height() == 0;
            }
            let mut crop = swf::PointDelta::ZERO;
            let actual_width = filter_rect.width() as u32;
            let actual_height = filter_rect.height() as u32;
            let bitmap = match context.bitmap_cache {
                _ if outside_stage => None,
                BitmapCacheMode::Stage | BitmapCacheMode::StageFiltersOnly => {
                    let base = this.base();
                    base.bitmap_cache_mut().and_then(|mut cache| {
                        if cache.requires_full_target {
                            filter_rect = full;
                        }
                        let dirty = cache.is_dirty(
                            &base_transform.matrix,
                            &bounds,
                            scale9.is_some(),
                            width,
                            height,
                            filter_rect,
                        );
                        if filter_rect != full {
                            crop = swf::PointDelta::new(
                                Twips::from_pixels_i32(filter_rect.x_min - full.x_min),
                                Twips::from_pixels_i32(filter_rect.y_min - full.y_min),
                            );
                            if dirty {
                                drop(cache);
                                let mut commands =
                                    record_cache(this, context, &base_transform, offset, scale9);
                                cache = base.bitmap_cache_mut()?;
                                if !crop_cache_commands(&mut commands, crop) {
                                    cache.requires_full_target = true;
                                    filter_rect = full;
                                    crop = swf::PointDelta::ZERO;
                                }
                                prepared_commands = Some(commands);
                            }
                        }
                        if dirty {
                            cache.update(
                                context.gc_context,
                                context.renderer,
                                base_transform.matrix,
                                width,
                                height,
                                filter_rect.width() as u32,
                                filter_rect.height() as u32,
                                Point::new(filter_rect.x_min, filter_rect.y_min),
                                this.swf_version(),
                                exact_size,
                            );
                        }
                        cache
                            .bitmap(context.library.cache_textures_mut())
                            .map(|bitmap| (bitmap, dirty))
                    })
                }
                BitmapCacheMode::Draw => NonZero::new(actual_width)
                    .zip(NonZero::new(actual_height))
                    .filter(|_| context.renderer.is_offscreen_supported())
                    .and_then(|(w, h)| context.renderer.create_empty_texture(w, h).ok())
                    .map(|handle| {
                        let bitmap = BitmapInfo {
                            handle,
                            width: actual_width,
                            height: actual_height,
                        };
                        (bitmap, true)
                    }),
            };
            bitmap.map(|(bitmap, dirty)| DrawCacheInfo {
                bitmap,
                dirty,
                base_transform,
                offset,
                crop,
                clipped: filter_rect != full,
                filters: if dirty {
                    this.filters()
                        .iter()
                        .filter(|filter| !filter.impotent())
                        .map(|filter| {
                            let mut filter = filter.clone();
                            filter.scale(view_matrix.a, view_matrix.d);
                            filter
                        })
                        .collect()
                } else {
                    Vec::new()
                },
            })
        } else {
            if context.bitmap_cache != BitmapCacheMode::Draw
                && let Some(mut cache) = this.base().bitmap_cache_mut()
            {
                if !cache.warned_for_oversize {
                    tracing::warn!(
                        "Skipping cacheAsBitmap for incredibly large object {:?} ({width} x {height})",
                        this.name()
                    );
                    cache.warned_for_oversize = true;
                }
                cache.clear();
            }
            None
        }
    } else {
        None
    };

    // We can't hold `cache` (which will hold `base`), so this is split up
    if let Some(cache_info) = cache_info {
        if cache_info.dirty {
            let commands = prepared_commands.unwrap_or_else(|| {
                record_cache(
                    this,
                    context,
                    &cache_info.base_transform,
                    cache_info.offset,
                    scale9,
                )
            });
            context.cache_draws.push(BitmapCacheEntry {
                clipped: cache_info.clipped,
                handle: cache_info.bitmap.handle.clone(),
                commands,
                clear: this.opaque_background().unwrap_or_default(),
                filters: cache_info.filters,
            });
        }

        // When rendering it back, ensure we're only keeping the translation - scale/rotation is within the image already
        apply_standard_mask_and_scroll(
            this,
            context,
            |context| {
                let region = cache_info.bitmap.full_region();
                let position = context.transform_stack.transform().matrix;
                let mut matrix = Matrix::translate(
                    position.tx + cache_info.offset.x,
                    position.ty + cache_info.offset.y,
                );
                if cache_info.crop != swf::PointDelta::ZERO {
                    // Snap in the full cache's coordinates, including ties either side of zero.
                    PixelSnapping::Always.apply(&mut matrix);
                    matrix.tx += cache_info.crop.dx;
                    matrix.ty += cache_info.crop.dy;
                }
                context.commands.render_bitmap(
                    cache_info.bitmap.handle,
                    Transform {
                        matrix,
                        color_transform: cache_info.base_transform.color_transform,
                        perspective_projection: cache_info.base_transform.perspective_projection,
                        tz: cache_info.base_transform.tz,
                    },
                    true,
                    PixelSnapping::Always, // cacheAsBitmap forces pixel snapping
                    region,
                )
            },
            &options,
        );
    } else if !outside_stage {
        let masked_background = this.opaque_background().and_then(|background| {
            if context.bitmap_cache == BitmapCacheMode::StageFiltersOnly
                && !cached
                && this.is_bitmap_cached()
            {
                Some(background)
            } else {
                draw_opaque_background(this, context, background, true);
                None
            }
        });
        apply_standard_mask_and_scroll(
            this,
            context,
            |context| {
                if let Some(background) = masked_background {
                    let color = &context.transform_stack.transform().color_transform * background;
                    draw_opaque_background(this, context, color, false);
                }
                this.render_self(context);
            },
            &options,
        );
    }

    if let Some(original_commands) = original_commands {
        let sub_commands = std::mem::replace(&mut context.commands, original_commands);
        // If there's nothing to draw, throw away the blend entirely.
        if !sub_commands.is_empty() {
            let render_blend_mode = if let ExtendedBlendMode::Shader = blend_mode {
                // Note - Flash appears to let you set blend mode to shader
                // without having blend shader set.  In this case, Flash seems
                // to fall back to a normal blend.
                if let Some(shader) = this.blend_shader() {
                    RenderBlendMode::Shader(shader)
                } else {
                    RenderBlendMode::Builtin(swf::BlendMode::Normal)
                }
            } else {
                RenderBlendMode::Builtin(blend_mode.try_into().unwrap())
            };
            context.commands.blend(sub_commands, render_blend_mode);
        }
    }

    if let Some(outer_scale9) = outer_scale9 {
        context.scale9 = outer_scale9;
    }

    if options.apply_transform {
        context.transform_stack.pop();
    }
}

fn draw_opaque_background<'gc>(
    object: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    color: Color,
    include_own_filters: bool,
) {
    let bounds = object.render_bounds_with_transform(
        &context.transform_stack.transform().matrix,
        include_own_filters,
        &context.stage.view_matrix(),
    );
    context
        .commands
        .draw_rect(color, Matrix::create_box_from_rectangle(&bounds));
}

fn is_in_subtree<'gc>(object: DisplayObject<'gc>, root: DisplayObject<'gc>) -> bool {
    std::iter::successors(Some(object), |object| object.parent())
        .any(|object| DisplayObject::ptr_eq(object, root))
}

fn cache_root_for<'gc>(
    outer: Option<DisplayObject<'gc>>,
    this: DisplayObject<'gc>,
) -> DisplayObject<'gc> {
    outer
        .filter(|&root| is_in_subtree(this, root))
        .unwrap_or(this)
}

fn draw_mask<'gc>(
    context: &mut RenderContext<'_, 'gc>,
    mask: DisplayObject<'gc>,
    draw: impl FnOnce(&mut RenderContext<'_, 'gc>),
) {
    let outer = context.cache_root;
    context.cache_root = outer.map(|root| cache_root_for(Some(root), mask));
    draw(context);
    context.cache_root = outer;
}

fn interpolated_local_to_global_matrix<'gc>(
    this: DisplayObject<'gc>,
    frame: u64,
    alpha: f32,
    cache_root: Option<DisplayObject<'gc>>,
) -> Matrix {
    let mut cached = cache_root.is_some_and(|root| is_in_subtree(this, root));
    let mut matrix = Matrix::IDENTITY;
    let mut node = Some(this);
    while let Some(object) = node.filter(|object| object.as_stage().is_none()) {
        cached &= !cache_root.is_some_and(|root| DisplayObject::ptr_eq(object, root));
        if let Some(rect) = object.scroll_rect() {
            matrix = Matrix::translate(-rect.x_min, -rect.y_min) * matrix;
        }
        let local = if cached {
            object.base().matrix()
        } else {
            object.base().interpolated_matrix(frame, alpha)
        };
        matrix = local * matrix;
        node = object.parent();
    }
    matrix
}

/// This applies the **standard** method of `mask` and `scrollRect`.
///
/// It uses the stencil buffer so that any pixel drawn in the mask will allow the inner contents to show.
/// This is what is used for most cases, except for cacheAsBitmap-on-cacheAsBitmap.
pub fn apply_standard_mask_and_scroll<'gc, F>(
    this: DisplayObject<'gc>,
    context: &mut RenderContext<'_, 'gc>,
    draw: F,
    options: &RenderOptions,
) where
    F: FnOnce(&mut RenderContext<'_, 'gc>),
{
    let scroll_rect_matrix = if let Some(rect) = this.scroll_rect() {
        let cur_transform = context.transform_stack.transform();
        // The matrix we use for actually drawing a rectangle for cropping purposes
        // Note that we do *not* apply the translation yet
        Some(
            cur_transform.matrix
                * Matrix::scale(
                    rect.width().to_pixels() as f32,
                    rect.height().to_pixels() as f32,
                ),
        )
    } else {
        None
    };

    if let Some(rect) = this.scroll_rect() {
        // Translate everything that we render (including DisplayObject.mask)
        context.transform_stack.push(&Transform {
            matrix: Matrix::translate(-rect.x_min, -rect.y_min),
            color_transform: Default::default(),
            perspective_projection: None,
            tz: 0.0,
        });
    }

    let mask = this.get_render_mask();
    let mut mask_transform = ruffle_render::transform::Transform::default();
    if let RenderMask::Stencil(m) | RenderMask::Alpha(m) = mask {
        let local_to_global = |object: DisplayObject<'gc>| match context.interpolation {
            Some((frame, alpha)) => {
                interpolated_local_to_global_matrix(object, frame, alpha, context.cache_root)
            }
            None => object.local_to_global_matrix(),
        };
        if options.apply_transform {
            mask_transform.matrix = local_to_global(this).inverse().unwrap_or_default();
        }
        mask_transform.matrix *= local_to_global(m);
    }
    if let RenderMask::Stencil(m) = mask {
        context.commands.push_mask();
        context.transform_stack.push(&mask_transform);
        draw_mask(context, m, |context| m.render_self(context));
        context.transform_stack.pop();
        context.commands.activate_mask();
    }

    // There are two parts to 'DisplayObject.scrollRect':
    // a scroll effect (translation), and a crop effect.
    // This scroll is implementing by applying a translation matrix
    // when we defined 'scroll_rect_matrix'.
    // The crop is implemented as a rectangular mask using the height
    // and width provided by 'scrollRect'.

    // Note that this mask is applied *in addition to* a mask defined
    // with 'DisplayObject.mask'. We will end up rendering content that
    // lies in the intersection of the scroll rect and DisplayObject.mask,
    // which is exactly the behavior that we want.
    if let Some(rect_mat) = scroll_rect_matrix {
        context.commands.push_mask();
        // The color doesn't matter, as this is a mask.
        context.commands.draw_rect(Color::WHITE, rect_mat);
        context.commands.activate_mask();
    }

    if let RenderMask::Alpha(m) = mask {
        let original_commands = std::mem::take(&mut context.commands);

        draw(context);

        let maskee_commands = std::mem::take(&mut context.commands);

        context.transform_stack.push(&mask_transform);
        let options = RenderOptions {
            skip_masks: false,
            apply_matrix: false,
            ..Default::default()
        };
        draw_mask(context, m, |context| {
            m.render_with_options(context, options)
        });
        context.transform_stack.pop();

        let mask_commands = std::mem::replace(&mut context.commands, original_commands);

        context
            .commands
            .render_alpha_mask(maskee_commands, mask_commands);
    } else {
        draw(context);
    }

    if let Some(rect_mat) = scroll_rect_matrix {
        // Draw the rectangle again after deactivating the mask,
        // to reset the stencil buffer.
        context.commands.deactivate_mask();
        context.commands.draw_rect(Color::WHITE, rect_mat);
        context.commands.pop_mask();
    }

    if let RenderMask::Stencil(m) = mask {
        context.commands.deactivate_mask();
        context.transform_stack.push(&mask_transform);
        draw_mask(context, m, |context| m.render_self(context));
        context.transform_stack.pop();
        context.commands.pop_mask();
    }

    if scroll_rect_matrix.is_some() {
        // Remove the translation that we pushed
        context.transform_stack.pop();
    }
}

#[enum_trait_object(
    #[derive(Clone, Collect, Debug, Copy)]
    #[collect(no_drop)]
    pub enum DisplayObject<'gc> {
        Stage(Stage<'gc>),
        Bitmap(Bitmap<'gc>),
        Avm1Button(Avm1Button<'gc>),
        Avm2Button(Avm2Button<'gc>),
        EditText(EditText<'gc>),
        TextLine(TextLine<'gc>),
        Graphic(Graphic<'gc>),
        MorphShape(MorphShape<'gc>),
        MovieClip(MovieClip<'gc>),
        Text(Text<'gc>),
        Video(Video<'gc>),
        LoaderDisplay(LoaderDisplay<'gc>)
    }
)]
pub trait TDisplayObject<'gc>:
    'gc + Clone + Copy + Collect<'gc> + Debug + Into<DisplayObject<'gc>>
{
    fn base(self) -> Gc<'gc, DisplayObjectBase<'gc>>;

    #[no_dynamic]
    fn as_ptr(self) -> *const DisplayObjectPtr {
        Gc::as_ptr(self.base()).cast()
    }

    /// The `SCALE_ROTATION_CACHED` flag should only be set in SWFv5+.
    /// So scaling/rotation values always have to get recalculated from the matrix in SWFv4.
    /// SWF version 0 means non-SWF content (a loaded image); since loading images requires
    /// `loadMovie` (SWFv5+) or `MovieClipLoader` (SWFv6+), this can't occur in a SWFv4 context.
    /// Therefore, loaded images are supposed to work the way SWF >= 5 movies do in this regard,
    /// but the SWF version of the MovieClips created for loaded images can't inherit their
    /// version from the loading movie - they have to be reported as -1 to ActionScript.
    #[no_dynamic]
    fn set_scale_rotation_cached(self) {
        if self.swf_version() == 0 || self.swf_version() >= 5 {
            self.base().set_scale_rotation_cached(true);
        }
    }

    fn id(self) -> CharacterId;

    #[no_dynamic]
    fn depth(self) -> Depth {
        self.base().depth()
    }

    #[no_dynamic]
    fn set_depth(self, depth: Depth) {
        self.base().set_depth(depth)
    }

    /// The untransformed inherent bounding box of this object.
    /// These bounds do **not** include child DisplayObjects.
    /// To get the bounds including children, use `bounds`, `local_bounds`, or `world_bounds`.
    ///
    /// The `mode` parameter indicates which kind of bounds to return:
    /// - `BoundsMode::Engine`: Actual visual bounds (for hit testing, rendering)
    /// - `BoundsMode::Script`: Bounds as reported by ActionScript (some objects like MorphShape
    ///   always return the start shape's bounds)
    ///
    /// Implementors must override this method.
    /// Leaf DisplayObjects should return their bounds.
    /// Composite DisplayObjects that only contain children should return `Default::default()`
    fn self_bounds(self, mode: BoundsMode) -> Rectangle<Twips>;

    /// The untransformed bounding box of this object including children.
    #[no_dynamic]
    fn bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.bounds_with_transform(&Matrix::default(), mode)
    }

    /// The local bounding box of this object including children, in its parent's coordinate system.
    #[no_dynamic]
    fn local_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.bounds_with_transform(&self.base().matrix(), mode)
    }

    /// Whether this object, drawn with the current transform, misses the
    /// viewport.
    #[no_dynamic]
    fn is_culled(self, context: &RenderContext<'_, '_>) -> bool {
        !context.is_offscreen
            && !self
                .bounds_with_transform(
                    &context.transform_stack.transform().matrix,
                    BoundsMode::Engine,
                )
                .intersects(&context.stage.view_bounds())
    }

    /// The world bounding box of this object including children, relative to the stage.
    #[no_dynamic]
    fn world_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.bounds_with_transform(&self.local_to_global_matrix_without_own_scroll_rect(), mode)
    }

    /// The world bounding box of this object, as reported by `Transform.pixelBounds`.
    fn pixel_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        self.world_bounds(mode)
    }

    /// Bounds used for drawing debug rects and picking objects.
    #[no_dynamic]
    fn debug_rect_bounds(self) -> Rectangle<Twips> {
        // Make the rect at least as big as highlight bounds to ensure that anything
        // interactive is also highlighted even if not included in world bounds.
        let highlight_bounds = self
            .as_interactive()
            .map(|int| int.highlight_bounds())
            .unwrap_or_default();
        self.world_bounds(BoundsMode::Engine)
            .union(&highlight_bounds)
    }

    /// Gets the bounds of this object and all children, transformed by a given matrix.
    /// This function recurses down and transforms the AABB each child before adding
    /// it to the bounding box. This gives a tighter AABB then if we simply transformed
    /// the overall AABB.
    ///
    /// The `mode` parameter indicates which kind of bounds to return.
    fn bounds_with_transform(self, matrix: &Matrix, mode: BoundsMode) -> Rectangle<Twips> {
        // A scroll rect completely overrides an object's bounds,
        // and can even grow the bounding box to be larger than the actual content
        if let Some(scroll_rect) = self.scroll_rect() {
            return *matrix
                * Rectangle {
                    x_min: Twips::ZERO,
                    y_min: Twips::ZERO,
                    x_max: scroll_rect.width(),
                    y_max: scroll_rect.height(),
                };
        }

        let mut bounds = *matrix * self.self_bounds(mode);

        if let Some(ctr) = self.as_container() {
            for child in ctr.iter_render_list() {
                let matrix = *matrix * child.base().matrix();
                bounds = bounds.union(&child.bounds_with_transform(&matrix, mode));
            }
        }

        bounds
    }

    /// Gets the **render bounds** of this object and all its children.
    /// This differs from the bounds that are exposed to Flash, in two main ways:
    /// - It may be larger if filters are applied which will increase the size of what's shown
    /// - It does not respect scroll rects
    ///
    /// Uses `BoundsMode::Engine` as this is for rendering purposes.
    fn render_bounds_with_transform(
        self,
        matrix: &Matrix,
        include_own_filters: bool,
        view_matrix: &Matrix,
    ) -> Rectangle<Twips> {
        let mut bounds = *matrix * self.self_bounds(BoundsMode::Engine);

        if let Some(ctr) = self.as_container() {
            for child in ctr.iter_render_list() {
                let matrix = *matrix * child.base().matrix();
                bounds =
                    bounds.union(&child.render_bounds_with_transform(&matrix, true, view_matrix));
            }
        }

        if include_own_filters && bounds.is_valid() {
            for mut filter in self.filters().iter().cloned() {
                filter.scale(view_matrix.a, view_matrix.d);
                bounds = filter.calculate_dest_rect(bounds);
            }
        }

        bounds
    }

    #[no_dynamic]
    fn place_frame(self) -> u16 {
        self.base().place_frame()
    }

    #[no_dynamic]
    fn set_place_frame(self, frame: u16) {
        self.base().set_place_frame(frame)
    }

    /// Sets the matrix of this object.
    /// This does NOT invalidate the cache, as it's often used with other operations.
    /// It is the callers responsibility to do so.
    fn set_matrix(self, matrix: Matrix) {
        self.base().set_matrix(matrix);
    }

    /// Sets the color transform of this object.
    /// This does NOT invalidate the cache, as it's often used with other operations.
    /// It is the callers responsibility to do so.
    #[no_dynamic]
    fn set_color_transform(self, color_transform: ColorTransform) {
        self.base().set_color_transform(color_transform)
    }

    /// Sets the perspective projection of this object.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_perspective_projection(self, perspective_projection: Option<PerspectiveProjection>) {
        if self
            .base()
            .set_perspective_projection(perspective_projection)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn local_to_global_matrix_without_own_scroll_rect(self) -> Matrix {
        let generation = GLOBAL_MATRIX_GENERATION.get();
        if generation != 0 {
            let (stamp, matrix) = self.base().global_matrix.get();
            if stamp == generation {
                return matrix;
            }
            let matrix = match self.parent() {
                Some(parent) if parent.as_stage().is_none() => {
                    let mut parent_matrix = parent.local_to_global_matrix_without_own_scroll_rect();
                    if let Some(rect) = parent.scroll_rect() {
                        parent_matrix *= Matrix::translate(-rect.x_min, -rect.y_min);
                    }
                    parent_matrix * self.base().matrix()
                }
                _ => self.base().matrix(),
            };
            self.base().global_matrix.set((generation, matrix));
            return matrix;
        }

        let mut node = self.parent();
        let mut matrix = self.base().matrix();
        while let Some(display_object) = node {
            // We want to transform to Stage-local coordinates,
            // so do *not* apply the Stage's matrix
            if display_object.as_stage().is_some() {
                break;
            }
            if let Some(rect) = display_object.scroll_rect() {
                matrix = Matrix::translate(-rect.x_min, -rect.y_min) * matrix;
            }
            matrix = display_object.base().matrix() * matrix;
            node = display_object.parent();
        }
        matrix
    }

    /// Returns the matrix for transforming from this object's local space to global stage space.
    fn local_to_global_matrix(self) -> Matrix {
        let mut matrix = Matrix::IDENTITY;
        if let Some(rect) = self.scroll_rect() {
            matrix = Matrix::translate(-rect.x_min, -rect.y_min) * matrix;
        }
        self.local_to_global_matrix_without_own_scroll_rect() * matrix
    }

    /// Returns the matrix for transforming from global stage to this object's local space.
    /// `None` is returned if the object has zero scale.
    #[no_dynamic]
    fn global_to_local_matrix(self) -> Option<Matrix> {
        self.local_to_global_matrix().inverse()
    }

    /// Converts a local position to a global stage position
    #[no_dynamic]
    fn local_to_global(self, local: Point<Twips>) -> Point<Twips> {
        self.local_to_global_matrix() * local
    }

    /// Converts a local position on the stage to a local position on this display object
    /// Returns `None` if the object has zero scale.
    #[no_dynamic]
    fn global_to_local(self, global: Point<Twips>) -> Option<Point<Twips>> {
        self.global_to_local_matrix().map(|matrix| matrix * global)
    }

    /// Converts the mouse position on the stage to a local position on this display object.
    /// If the object has zero scale, then the stage `TWIPS_TO_PIXELS` matrix will be used.
    /// This matches Flash's behavior for `mouseX`/`mouseY` on an object with zero scale.
    #[no_dynamic]
    fn local_mouse_position(self, context: &UpdateContext<'gc>) -> Point<Twips> {
        let stage = context.stage;
        let pixel_ratio = stage.view_matrix().a;
        let virtual_to_device = Matrix::scale(pixel_ratio, pixel_ratio);

        // Get mouse pos in global device pixels
        let global_twips = *context.mouse_position;
        let global_device_twips = virtual_to_device * global_twips;
        let global_device_pixels = Matrix::TWIPS_TO_PIXELS * global_device_twips;

        // Make transformation matrix
        let local_twips_to_global_twips = self.local_to_global_matrix();
        let twips_to_device_pixels = virtual_to_device * Matrix::TWIPS_TO_PIXELS;
        let local_twips_to_global_device_pixels =
            twips_to_device_pixels * local_twips_to_global_twips;
        let global_device_pixels_to_local_twips = local_twips_to_global_device_pixels
            .inverse()
            .unwrap_or(Matrix::IDENTITY);

        // Get local mouse position in twips
        global_device_pixels_to_local_twips * global_device_pixels
    }

    /// The `x` position in pixels of this display object in local space.
    /// Returned by the `_x`/`x` ActionScript properties.
    fn x(self) -> Twips {
        self.base().x()
    }

    /// Sets the `x` position in pixels of this display object in local space.
    /// Set by the `_x`/`x` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_x(self, x: Twips) {
        if self.base().set_x(x)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    /// The `y` position in pixels of this display object in local space.
    /// Returned by the `_y`/`y` ActionScript properties.
    fn y(self) -> Twips {
        self.base().y()
    }

    /// Sets the `y` position in pixels of this display object in local space.
    /// Set by the `_y`/`y` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_y(self, y: Twips) {
        if self.base().set_y(y)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    /// The `z` position in local space.
    /// Returned by the `z` ActionScript properties.
    fn z(self) -> f64 {
        self.base().z()
    }

    /// Sets the `z` position of this display object in local space.
    /// Set by the `z` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    fn set_z(self, z: f64) {
        if self.base().set_z(z)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled,
            // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
            parent.invalidate_cached_bitmap();
        }
    }

    /// The rotation in degrees this display object in local space.
    /// Returned by the `_rotation`/`rotation` ActionScript properties.
    #[no_dynamic]
    fn rotation(self) -> Degrees {
        let degrees = self.base().rotation();
        self.set_scale_rotation_cached();
        degrees
    }

    /// Sets the rotation in degrees this display object in local space.
    /// Set by the `_rotation`/`rotation` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_rotation(self, radians: Degrees) {
        if self.base().set_rotation(radians) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// The X axis scale for this display object in local space.
    /// Returned by the `_xscale`/`scaleX` ActionScript properties.
    #[no_dynamic]
    fn scale_x(self) -> Percent {
        let percent = self.base().scale_x();
        self.set_scale_rotation_cached();
        percent
    }

    /// Sets the X axis scale for this display object in local space.
    /// Set by the `_xscale`/`scaleX` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_scale_x(self, value: Percent) {
        if self.base().set_scale_x(value) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// The Y axis scale for this display object in local space.
    /// Returned by the `_yscale`/`scaleY` ActionScript properties.
    #[no_dynamic]
    fn scale_y(self) -> Percent {
        let percent = self.base().scale_y();
        self.set_scale_rotation_cached();
        percent
    }

    /// Sets the Y axis scale for this display object in local space.
    /// Returned by the `_yscale`/`scaleY` ActionScript properties.
    /// This invalidates any ancestors cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_scale_y(self, value: Percent) {
        if self.base().set_scale_y(value) {
            self.set_scale_rotation_cached();
            if let Some(parent) = self.parent() {
                // Self-transform changes are automatically handled,
                // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// Gets the pixel width of the AABB containing this display object in local space.
    /// Returned by the ActionScript `_width`/`width` properties.
    fn width(self) -> f64 {
        self.local_bounds(BoundsMode::Script).width().to_pixels()
    }

    /// Sets the pixel width of this display object in local space.
    /// The width is based on the AABB of the object.
    /// Set by the ActionScript `_width`/`width` properties.
    /// This does odd things on rotated clips to match the behavior of Flash.
    fn set_width(self, _context: &mut UpdateContext<'gc>, value: f64) {
        let object_bounds = self.bounds(BoundsMode::Script);
        let object_width = object_bounds.width().to_pixels();
        let object_height = object_bounds.height().to_pixels();
        let aspect_ratio = object_height / object_width;

        let (target_scale_x, target_scale_y) = if object_width != 0.0 {
            (value / object_width, value / object_height)
        } else {
            (0.0, 0.0)
        };

        // No idea about the derivation of this -- figured it out via lots of trial and error.
        // It has to do with the length of the sides A, B of an AABB enclosing the object's OBB with sides a, b:
        // A = sin(t) * a + cos(t) * b
        // B = cos(t) * a + sin(t) * b
        let prev_scale_x = self.scale_x().unit();
        let prev_scale_y = self.scale_y().unit();
        let rotation = self.rotation();
        let cos = f64::abs(f64::cos(rotation.into_radians()));
        let sin = f64::abs(f64::sin(rotation.into_radians()));
        let mut new_scale_x = aspect_ratio * (cos * target_scale_x + sin * target_scale_y)
            / ((cos + aspect_ratio * sin) * (aspect_ratio * cos + sin));
        let mut new_scale_y =
            (sin * prev_scale_x + aspect_ratio * cos * prev_scale_y) / (aspect_ratio * cos + sin);

        if !new_scale_x.is_finite() {
            new_scale_x = 0.0;
        }

        if !new_scale_y.is_finite() {
            new_scale_y = 0.0;
        }

        self.set_scale_x(Percent::from_unit(new_scale_x));
        self.set_scale_y(Percent::from_unit(new_scale_y));
    }

    /// Gets the pixel height of the AABB containing this display object in local space.
    /// Returned by the ActionScript `_height`/`height` properties.
    fn height(self) -> f64 {
        self.local_bounds(BoundsMode::Script).height().to_pixels()
    }

    /// Sets the pixel height of this display object in local space.
    /// Set by the ActionScript `_height`/`height` properties.
    /// This does odd things on rotated clips to match the behavior of Flash.
    fn set_height(self, _context: &mut UpdateContext<'gc>, value: f64) {
        let object_bounds = self.bounds(BoundsMode::Script);
        let object_width = object_bounds.width().to_pixels();
        let object_height = object_bounds.height().to_pixels();
        let aspect_ratio = object_width / object_height;

        let (target_scale_x, target_scale_y) = if object_height != 0.0 {
            (value / object_width, value / object_height)
        } else {
            (0.0, 0.0)
        };

        // No idea about the derivation of this -- figured it out via lots of trial and error.
        // It has to do with the length of the sides A, B of an AABB enclosing the object's OBB with sides a, b:
        // A = sin(t) * a + cos(t) * b
        // B = cos(t) * a + sin(t) * b
        let prev_scale_x = self.scale_x().unit();
        let prev_scale_y = self.scale_y().unit();
        let rotation = self.rotation();
        let cos = f64::abs(f64::cos(rotation.into_radians()));
        let sin = f64::abs(f64::sin(rotation.into_radians()));
        let mut new_scale_x =
            (aspect_ratio * cos * prev_scale_x + sin * prev_scale_y) / (aspect_ratio * cos + sin);
        let mut new_scale_y = aspect_ratio * (sin * target_scale_x + cos * target_scale_y)
            / ((cos + aspect_ratio * sin) * (aspect_ratio * cos + sin));

        if !new_scale_x.is_finite() {
            new_scale_x = 0.0;
        }

        if !new_scale_y.is_finite() {
            new_scale_y = 0.0;
        }

        self.set_scale_x(Percent::from_unit(new_scale_x));
        self.set_scale_y(Percent::from_unit(new_scale_y));
    }

    #[no_dynamic]
    fn ratio(self) -> u16 {
        self.base().ratio.get()
    }

    #[no_dynamic]
    fn set_ratio(self, context: &mut UpdateContext<'gc>, ratio: u16) {
        self.base().ratio.set(ratio);
        self.invalidate_cached_bitmap();
        self.on_ratio_changed(context, ratio);
    }

    fn on_ratio_changed(self, _context: &mut UpdateContext<'gc>, _new_ratio: u16) {}

    /// The opacity of this display object.
    /// 1 is fully opaque.
    /// Returned by the `_alpha`/`alpha` ActionScript properties.
    #[no_dynamic]
    fn alpha(self) -> f64 {
        self.base().alpha()
    }

    /// Sets the opacity of this display object.
    /// 1 is fully opaque.
    /// Set by the `_alpha`/`alpha` ActionScript properties.
    /// This invalidates any cacheAsBitmap automatically.
    #[no_dynamic]
    fn set_alpha(self, value: f64) {
        if self.base().set_alpha(value)
            && let Some(parent) = self.parent()
        {
            // Self-transform changes are automatically handled
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn name(self) -> Option<Cow<'gc, WStr>> {
        self.base().name.get().text()
    }

    #[no_dynamic]
    fn avm_name(self, mc: &Mutation<'gc>) -> Option<AvmString<'gc>> {
        let base = self.base();
        match base.name.get() {
            InstanceName::Unassigned => None,
            InstanceName::String(name) => Some(name),
            generated => {
                let name = AvmString::new(mc, generated.text()?.into_owned());
                DisplayObjectBase::set_name(Gc::write(mc, base), InstanceName::String(name));
                Some(name)
            }
        }
    }

    #[no_dynamic]
    fn set_name(self, mc: &Mutation<'gc>, name: AvmString<'gc>) {
        DisplayObjectBase::set_name(Gc::write(mc, self.base()), InstanceName::String(name))
    }

    fn filters(self) -> Ref<'gc, [Filter]> {
        Gc::as_ref(self.base()).filters()
    }

    fn set_filters(self, filters: Box<[Filter]>) {
        if self.base().set_filters(filters) {
            self.invalidate_cached_bitmap();
        }
    }

    /// Returns the dot-syntax path to this display object, e.g. `_level0.foo.clip`
    #[no_dynamic]
    fn path(self) -> WString {
        if let Some(parent) = self.avm1_parent() {
            let mut path = parent.path();
            path.push_byte(b'.');
            if let Some(name) = self.name() {
                path.push_str(&name);
            }
            path
        } else {
            WString::from_utf8_owned(format!("_level{}", self.depth()))
        }
    }

    /// Returns the Flash 4 slash-syntax path to this display object, e.g. `/foo/clip`.
    /// Returned by the `_target` property in AVM1.
    #[no_dynamic]
    fn slash_path(self) -> WString {
        fn build_slash_path(object: DisplayObject<'_>) -> WString {
            if let Some(parent) = object.avm1_parent() {
                let mut path = build_slash_path(parent);
                path.push_byte(b'/');
                if let Some(name) = object.name() {
                    path.push_str(&name);
                }
                path
            } else {
                let level = object.depth();
                if level == 0 {
                    // _level0 does not append its name in slash syntax.
                    WString::new()
                } else {
                    // Other levels do append their name.
                    WString::from_utf8_owned(format!("_level{level}"))
                }
            }
        }

        if self.avm1_parent().is_some() {
            build_slash_path(self)
        } else {
            // _target of _level0 should just be '/'.
            WString::from_unit(b'/'.into())
        }
    }

    #[no_dynamic]
    fn clip_depth(self) -> Depth {
        self.base().clip_depth()
    }

    #[no_dynamic]
    fn set_clip_depth(self, depth: Depth) {
        self.base().set_clip_depth(depth);
    }

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function merely exposes the display object parent,
    /// without any further filtering.
    #[no_dynamic]
    fn parent(self) -> Option<DisplayObject<'gc>> {
        self.base().parent()
    }

    /// Set the parent of this display object.
    #[no_dynamic]
    fn set_parent(self, context: &mut UpdateContext<'gc>, parent: Option<DisplayObject<'gc>>) {
        let had_parent = self.parent().is_some();
        if !DisplayObject::option_ptr_eq(self.parent(), parent) {
            self.base().interpolation.set(NOT_INTERPOLATED);
        }
        let write = Gc::write(context.gc(), self.base());
        DisplayObjectBase::set_parent_ignoring_orphan_list(write, parent);
        if parent.is_some() {
            self.base().set_flag(DisplayObjectFlags::FRAME_WORK, false);
            self.mark_frame_work();
            self.base()
                .set_flag(DisplayObjectFlags::ENTER_FRAME_WORK, false);
            self.mark_enter_frame_work();
        }
        let parent_removed = had_parent && parent.is_none();

        if parent_removed {
            if let Some(int) = self.as_interactive() {
                int.drop_focus(context);
            }

            self.on_parent_removed(context);
        }
    }

    /// This method is called when the parent is removed.
    /// It may be overwritten to inject some implementation-specific behavior.
    fn on_parent_removed(self, _context: &mut UpdateContext<'gc>) {}

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function implements the concept of parenthood as
    /// seen in AVM1. Notably, it disallows access to the `Stage` and to
    /// non-AVM1 DisplayObjects; for an unfiltered concept of parent,
    /// use the `parent` method.
    #[no_dynamic]
    fn avm1_parent(self) -> Option<DisplayObject<'gc>> {
        self.parent()
            .filter(|p| p.as_stage().is_none())
            .filter(|p| !p.movie().is_action_script_3())
    }

    /// Retrieve the parent of this display object.
    ///
    /// This version of the function implements the concept of parenthood as
    /// seen in AVM2. Notably, it disallows access to non-container parents.
    #[no_dynamic]
    fn avm2_parent(self) -> Option<DisplayObject<'gc>> {
        self.parent().filter(|p| p.as_container().is_some())
    }

    #[no_dynamic]
    fn masker(self) -> Option<DisplayObject<'gc>> {
        self.base().masker()
    }

    #[no_dynamic]
    fn set_masker(
        self,
        mc: &Mutation<'gc>,
        node: Option<DisplayObject<'gc>>,
        remove_old_link: bool,
    ) {
        if remove_old_link {
            let old_masker = self.base().masker();
            if let Some(old_masker) = old_masker {
                old_masker.set_maskee(mc, None, false);
            }
            if let Some(parent) = self.parent() {
                // Masks are natively handled by cacheAsBitmap - don't invalidate self, only parents
                parent.invalidate_cached_bitmap();
            }
        }
        DisplayObjectBase::set_masker(Gc::write(mc, self.base()), node);
    }

    #[no_dynamic]
    fn maskee(self) -> Option<DisplayObject<'gc>> {
        self.base().maskee()
    }

    #[no_dynamic]
    fn set_maskee(
        self,
        mc: &Mutation<'gc>,
        node: Option<DisplayObject<'gc>>,
        remove_old_link: bool,
    ) {
        if remove_old_link {
            let old_maskee = self.base().maskee();
            if let Some(old_maskee) = old_maskee {
                old_maskee.set_masker(mc, None, false);
            }
            self.invalidate_cached_bitmap();
        }
        DisplayObjectBase::set_maskee(Gc::write(mc, self.base()), node);
    }

    #[no_dynamic]
    fn get_render_mask(self) -> RenderMask<'gc> {
        match self.masker() {
            None => RenderMask::None,
            Some(mask) if self.is_bitmap_cached() && mask.is_bitmap_cached() => {
                RenderMask::Alpha(mask)
            }
            Some(mask) => RenderMask::Stencil(mask),
        }
    }

    /// High level method for setting the mask. Sets both masker and maskee.
    ///
    /// Equivalent to setting the mask from AVM.
    #[no_dynamic]
    fn set_mask(self, mask: Option<DisplayObject<'gc>>, mc: &Mutation<'gc>) {
        self.set_clip_depth(0);
        self.set_masker(mc, mask, true);
        if let Some(mask) = mask {
            mask.set_clip_depth(0);
            mask.set_maskee(mc, Some(self), true);
        }
    }

    #[no_dynamic]
    fn scroll_rect(self) -> Option<Rectangle<Twips>> {
        self.base()
            .rare_fields()
            .and_then(|fields| fields.scroll_rect.get())
    }

    #[no_dynamic]
    fn next_scroll_rect(self) -> Rectangle<Twips> {
        self.base()
            .rare_fields()
            .map(|fields| fields.next_scroll_rect.get())
            .unwrap_or_default()
    }

    #[no_dynamic]
    fn set_next_scroll_rect(self, rectangle: Rectangle<Twips>) {
        self.base()
            .init_rare_fields()
            .next_scroll_rect
            .set(rectangle);

        // Scroll rect is natively handled by cacheAsBitmap - don't invalidate self, only parents
        if let Some(parent) = self.parent() {
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn scaling_grid(self) -> Rectangle<Twips> {
        self.base()
            .rare_fields()
            .map(|fields| fields.scaling_grid.get())
            .unwrap_or_default()
    }

    #[no_dynamic]
    fn set_scaling_grid(self, rect: Rectangle<Twips>) {
        if rect != self.scaling_grid() {
            self.base().init_rare_fields().scaling_grid.set(rect);
        }
        self.invalidate_cached_bitmap();
    }

    #[no_dynamic]
    fn scale9_bounds(self) -> Rectangle<Twips> {
        let mut bounds = self.self_bounds(BoundsMode::ScriptWithoutStrokes);
        if let Some(container) = self.as_container() {
            for child in container.iter_render_list() {
                if matches!(
                    child,
                    DisplayObject::Graphic(_)
                        | DisplayObject::MovieClip(_)
                        | DisplayObject::Bitmap(_)
                        | DisplayObject::MorphShape(_)
                ) {
                    let child_bounds = child.self_bounds(BoundsMode::ScriptWithoutStrokes);
                    bounds = bounds.union(&(child.base().matrix() * child_bounds));
                }
            }
        }
        bounds
    }

    #[no_dynamic]
    fn scale9(self) -> Option<Scale9> {
        let grid = self.scaling_grid();
        if !grid.is_valid() {
            return None;
        }
        // Flash slices with a skew of 1/4096, but not of 1/2048.
        const MAX_SKEW: f32 = 1.0 / 4096.0;
        let matrix = self.base().matrix();
        if matrix.b.abs() > MAX_SKEW || matrix.c.abs() > MAX_SKEW {
            return None;
        }
        Scale9::new(self.scale9_bounds(), grid, matrix.a, matrix.d)
    }

    /// The grid slicing this object's drawing, and the matrix from this object's coordinates to
    /// the gridded object's.
    #[no_dynamic]
    fn slicing_grid(self, context: &RenderContext<'_, 'gc>) -> Option<(Scale9, Matrix)> {
        let (owner, scale9) = context.scale9?;
        if context.commands.drawing_mask() || self.maskee().is_some() {
            None
        } else if DisplayObject::ptr_eq(owner, self) {
            Some((scale9, Matrix::IDENTITY))
        } else if matches!(self, DisplayObject::Graphic(_))
            && DisplayObject::option_ptr_eq(self.parent(), Some(owner))
        {
            Some((scale9, self.base().matrix()))
        } else {
            None
        }
    }

    #[no_dynamic]
    /// Whether this object has been removed. Only applies to AVM1.
    fn avm1_removed(self) -> bool {
        self.base().avm1_removed()
    }

    #[no_dynamic]
    // Sets whether this object has been removed. Only applies to AVM1
    fn set_avm1_removed(self, value: bool) {
        self.base().set_avm1_removed(value)
    }

    #[no_dynamic]
    /// Is this object waiting to be removed on the start of the next frame
    fn avm1_pending_removal(self) -> bool {
        self.base().avm1_pending_removal()
    }

    #[no_dynamic]
    fn set_avm1_pending_removal(self, value: bool) {
        self.base().set_avm1_pending_removal(value)
    }

    /// Whether this display object is visible.
    /// Invisible objects are not rendered, but otherwise continue to exist normally.
    /// Returned by the `_visible`/`visible` ActionScript properties.
    #[no_dynamic]
    fn visible(self) -> bool {
        self.base().visible()
    }

    /// Sets whether this display object will be visible.
    /// Invisible objects are not rendered, but otherwise continue to exist normally.
    /// Returned by the `_visible`/`visible` ActionScript properties.
    #[no_dynamic]
    fn set_visible(self, context: &mut UpdateContext<'gc>, value: bool) {
        if self.base().set_visible(value)
            && let Some(parent) = self.parent()
        {
            // We don't need to invalidate ourselves, we're just toggling if the bitmap is rendered.
            parent.invalidate_cached_bitmap();
        }

        if !value && let Some(int) = self.as_interactive() {
            // The focus is dropped when it's made invisible.
            int.drop_focus(context);
        }
    }

    #[no_dynamic]
    fn meta_data(self) -> Option<Avm2Object<'gc>> {
        self.base().meta_data()
    }

    #[no_dynamic]
    fn set_meta_data(self, mc: &Mutation<'gc>, value: Avm2Object<'gc>) {
        DisplayObjectBase::set_meta_data(Gc::write(mc, self.base()), value);
    }

    /// The blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    #[no_dynamic]
    fn blend_mode(self) -> ExtendedBlendMode {
        self.base().blend_mode()
    }

    /// Sets the blend mode used when rendering this display object.
    /// Values other than the default `BlendMode::Normal` implicitly cause cache-as-bitmap behavior.
    #[no_dynamic]
    fn set_blend_mode(self, value: ExtendedBlendMode) {
        if self.base().set_blend_mode(value)
            && let Some(parent) = self.parent()
        {
            // We don't need to invalidate ourselves, we're just toggling how the bitmap is rendered.

            // Note that Flash does not always invalidate on changing the blend mode;
            // but that's a bug we don't need to copy :)
            parent.invalidate_cached_bitmap();
        }
    }

    #[no_dynamic]
    fn blend_shader(self) -> Option<PixelBenderShaderHandle> {
        self.base().blend_shader()
    }

    #[no_dynamic]
    fn set_blend_shader(self, value: Option<PixelBenderShaderHandle>) {
        self.base().set_blend_shader(value);
        self.set_blend_mode(ExtendedBlendMode::Shader);
    }

    #[no_dynamic]
    /// The opaque background color of this display object.
    fn opaque_background(self) -> Option<Color> {
        self.base().opaque_background()
    }

    /// Sets the opaque background color of this display object.
    /// The bounding box of the display object will be filled with the given color. This also
    /// triggers cache-as-bitmap behavior. Only solid backgrounds are supported; the alpha channel
    /// is ignored.
    #[no_dynamic]
    fn set_opaque_background(self, value: Option<Color>) {
        if self.base().set_opaque_background(value) {
            self.invalidate_cached_bitmap();
        }
    }

    /// Whether this display object represents the root of loaded content.
    #[no_dynamic]
    fn is_root(self) -> bool {
        self.base().is_root()
    }

    /// Sets whether this display object represents the root of loaded content.
    #[no_dynamic]
    fn set_is_root(self, value: bool) {
        self.base().set_is_root(value);
    }

    /// The sound transform for sounds played inside this display object.
    #[no_dynamic]
    fn set_sound_transform(
        self,
        context: &mut UpdateContext<'gc>,
        sound_transform: SoundTransform,
    ) {
        self.base().set_sound_transform(sound_transform);
        context.set_sound_transforms_dirty();
    }

    /// Whether this display object is used as the _root of itself and its children.
    /// Returned by the `_lockroot` ActionScript property.
    #[no_dynamic]
    fn lock_root(self) -> bool {
        self.base().lock_root()
    }

    /// Sets whether this display object is used as the _root of itself and its children.
    /// Returned by the `_lockroot` ActionScript property.
    #[no_dynamic]
    fn set_lock_root(self, value: bool) {
        self.base().set_lock_root(value);
    }

    /// Whether this display object has been transformed by ActionScript.
    /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
    #[no_dynamic]
    fn transformed_by_script(self) -> bool {
        self.base().transformed_by_script()
    }

    /// Sets whether this display object has been transformed by ActionScript.
    /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
    #[no_dynamic]
    fn set_transformed_by_script(self, value: bool) {
        self.base().set_transformed_by_script(value)
    }

    /// Whether this display object prefers to be cached into a bitmap rendering.
    /// This is the PlaceObject `cacheAsBitmap` flag - and may be overridden if filters are applied.
    /// Consider `is_bitmap_cached` for if a bitmap cache is actually in use.
    #[no_dynamic]
    fn is_bitmap_cached_preference(self) -> bool {
        self.base().is_bitmap_cached_preference()
    }

    /// Whether this display object is using a bitmap cache, whether by preference or necessity.
    #[no_dynamic]
    fn is_bitmap_cached(self) -> bool {
        self.base()
            .rare_fields()
            .is_some_and(|fields| fields.cache.borrow().is_some())
    }

    /// Explicitly sets the preference of this display object to be cached into a bitmap rendering.
    /// Note that the object will still be bitmap cached if a filter is active.
    #[no_dynamic]
    fn set_bitmap_cached_preference(self, value: bool) {
        self.base().set_bitmap_cached_preference(value)
    }

    /// Whether this display object has a scroll rectangle applied.
    #[no_dynamic]
    fn has_scroll_rect(self) -> bool {
        self.base().has_scroll_rect()
    }

    /// Sets whether this display object has a scroll rectangle applied.
    #[no_dynamic]
    fn set_has_scroll_rect(self, value: bool) {
        self.base().set_has_scroll_rect(value)
    }

    /// Whether this display object has been created by ActionScript 1/2.
    #[no_dynamic]
    fn placed_by_avm1_script(self) -> bool {
        self.base().placed_by_avm1_script()
    }

    /// Sets whether this display object has been created by ActionScript 1/2.
    #[no_dynamic]
    fn set_placed_by_avm1_script(self, value: bool) {
        self.base().set_placed_by_avm1_script(value);
    }

    /// Whether this display object has been created by ActionScript 3.
    /// When this flag is set, changes from SWF `RemoveObject` tags are
    /// ignored.
    #[no_dynamic]
    fn placed_by_avm2_script(self) -> bool {
        self.base().placed_by_avm2_script()
    }

    /// When this flag is set, changes from SWF `RemoveObject` tags are
    /// ignored.
    #[no_dynamic]
    fn set_placed_by_avm2_script(self, value: bool) {
        self.base().set_placed_by_avm2_script(value)
    }

    #[no_dynamic]
    fn manual_frame_construct(&self) -> bool {
        self.base().manual_frame_construct()
    }

    /// When this flag is set, the object will not be instantiated in-line with
    /// normal frame construction by `MovieClip::construct_frame`.
    #[no_dynamic]
    fn set_manual_frame_construct(&self, value: bool) {
        self.base().set_manual_frame_construct(value);
    }

    /// Whether this display object has been instantiated by the timeline.
    /// When this flag is set, attempts to change the object's name from AVM2
    /// throw an exception.
    #[no_dynamic]
    fn instantiated_by_timeline(self) -> bool {
        self.base().instantiated_by_timeline()
    }

    /// Sets whether this display object has been instantiated by the timeline.
    /// When this flag is set, attempts to change the object's name from AVM2
    /// throw an exception.
    #[no_dynamic]
    fn set_instantiated_by_timeline(self, value: bool) {
        self.base().set_instantiated_by_timeline(value);
    }

    /// Whether this display object was placed by a SWF tag with an explicit
    /// name.
    ///
    /// When this flag is set, the object will attempt to set a dynamic property
    /// on the parent with the same name as itself.
    #[no_dynamic]
    fn has_explicit_name(self) -> bool {
        self.base().has_explicit_name()
    }

    /// Sets whether this display object was placed by a SWF tag with an
    /// explicit name.
    ///
    /// When this flag is set, the object will attempt to set a dynamic property
    /// on the parent with the same name as itself.
    #[no_dynamic]
    fn set_has_explicit_name(self, value: bool) {
        self.base().set_has_explicit_name(value);
    }
    fn state(&self) -> Option<ButtonState> {
        None
    }

    fn set_state(self, _context: &mut UpdateContext<'gc>, _state: ButtonState) {}

    /// Run any start-of-frame actions for this display object.
    ///
    /// When fired on `Stage`, this also emits the AVM2 `enterFrame` broadcast.
    fn enter_frame(self, _context: &mut UpdateContext<'gc>) {
        self.base().set_skip_next_enter_frame(false);
        self.settle_enter_frame_work(false);
    }

    /// Construct all display objects that the timeline indicates should exist
    /// this frame, and their children.
    ///
    /// This function should ensure the following, from the point of view of
    /// downstream VMs:
    ///
    /// 1. That the object itself has been allocated, if not constructed
    /// 2. That newly created children have been instantiated and are present
    ///    as properties on the class
    fn construct_frame(self, _context: &mut UpdateContext<'gc>) {}

    /// To be called when an AVM2 display object has finished being constructed.
    ///
    /// This function must be called once and ONLY once, after the object's
    /// AVM2 side has been constructed. Typically, this is in construct_frame,
    /// unless your object needs to construct itself earlier or later. When
    /// this function is called on the child, it will fire its add events and,
    /// if possible, set a named property on the parent matching the name of
    /// the object.
    ///
    /// This still needs to be called for objects placed by AVM2, since we
    /// need to stop the underlying MovieClip if the constructed class
    /// does not extend MovieClip.
    ///
    /// Since we construct AVM2 display objects after they are allocated and
    /// placed on the render list, these steps have to be done by the child
    /// object to signal to its parent that it was added.
    #[no_dynamic]
    #[inline(never)]
    fn on_construction_complete(self, context: &mut UpdateContext<'gc>) {
        let placed_by_avm2_script = self.placed_by_avm2_script();
        self.fire_added_events(context);
        // Check `self.placed_by_avm2_script()` before we fire events, since those
        // events might `placed_by_avm2_script`
        if !placed_by_avm2_script {
            self.set_on_parent_field(context);
        }

        if let Some(movie) = self.as_movie_clip() {
            let obj = movie
                .object2()
                .expect("MovieClip object should have been constructed");
            let movieclip_class = context.avm2.classes().movieclip.inner_class_definition();
            // It's possible to have a DefineSprite tag with multiple frames, but have
            // the corresponding `SymbolClass` *not* extend `MovieClip` (e.g. extending `Sprite` directly.)
            // When this occurs, Flash Player will run the first frame, and immediately stop.
            // However, Flash Player runs frames for the root movie clip, even if it doesn't extend `MovieClip`.
            if !obj.is_of_type(movieclip_class) && !movie.is_root() {
                movie.stop(context);
            }
            movie.set_initialized();
        }
    }

    #[no_dynamic]
    fn fire_added_events(self, context: &mut UpdateContext<'gc>) {
        if !self.placed_by_avm2_script() {
            // Since we construct AVM2 display objects after they are
            // allocated and placed on the render list, we have to emit all
            // events after this point.
            //
            // Children added to buttons by the timeline do not emit events.
            if self.parent().and_then(|p| p.as_avm2_button()).is_none() {
                dispatch_added_event_only(self, context);
                if self.avm2_stage(context).is_some() {
                    dispatch_added_to_stage_event_only(self, context);
                }
            }
        }
    }

    #[no_dynamic]
    fn set_on_parent_field(self, context: &mut UpdateContext<'gc>) {
        if self.has_explicit_name()
            && let Some(parent) = self.parent().and_then(|p| p.object2())
        {
            let parent = Avm2Value::from(parent);

            if let Some(child) = self.object2()
                && let Some(name) = self.avm_name(context.gc())
            {
                let domain = context
                    .library
                    .library_for_movie(self.movie())
                    .unwrap()
                    .avm2_domain();

                let mut activation = Avm2Activation::from_domain(context, domain);
                let multiname = Avm2Multiname::new(activation.avm2().find_public_namespace(), name);
                let set_result = parent.init_property(&multiname, child.into(), &mut activation);

                if let Err(err) = set_result {
                    Avm2::uncaught_error(
                        &mut activation,
                        Some(self.movie()),
                        err,
                        &format!("Error setting AVM2 child named \"{}\"", name),
                    );
                }
            }
        }
    }

    /// Run any frame scripts (if they exist and this object needs to run them).
    fn run_frame_scripts(self, context: &mut UpdateContext<'gc>) {
        if let Some(container) = self.as_container() {
            for child in container.iter_render_list() {
                if child.has_frame_work() {
                    child.run_frame_scripts(context);
                    child.settle_frame_work();
                }
            }
        }
    }

    #[no_dynamic]
    fn needs_enter_frame(self) -> bool {
        self.base()
            .contains_flag(DisplayObjectFlags::ENTER_FRAME_WORK)
            || self.base().should_skip_next_enter_frame()
    }

    #[no_dynamic]
    fn mark_enter_frame_work(self) {
        let mut node = Some(self);
        while let Some(object) = node {
            // An object with the flag has it on all of its ancestors too.
            if object
                .base()
                .contains_flag(DisplayObjectFlags::ENTER_FRAME_WORK)
            {
                break;
            }
            object
                .base()
                .set_flag(DisplayObjectFlags::ENTER_FRAME_WORK, true);
            node = object.parent();
        }
    }

    #[no_dynamic]
    fn skip_next_enter_frame(self) {
        self.base().set_skip_next_enter_frame(true);
        self.mark_enter_frame_work();
    }

    #[no_dynamic]
    fn settle_enter_frame_work(self, has_own_work: bool) {
        let idle = !has_own_work
            && !self.base().should_skip_next_enter_frame()
            && self
                .as_container()
                .is_none_or(|c| c.iter_render_list().all(|child| !child.needs_enter_frame()));
        if idle {
            self.base()
                .set_flag(DisplayObjectFlags::ENTER_FRAME_WORK, false);
        }
    }

    #[no_dynamic]
    fn has_frame_work(self) -> bool {
        self.base().contains_flag(DisplayObjectFlags::FRAME_WORK)
    }

    #[no_dynamic]
    fn mark_frame_work(self) {
        let mut node = Some(self);
        while let Some(object) = node {
            // An object with the flag has it on all of its ancestors too.
            if object.has_frame_work() {
                break;
            }
            object.base().set_flag(DisplayObjectFlags::FRAME_WORK, true);
            node = object.parent();
        }
    }

    #[no_dynamic]
    fn settle_frame_work(self) {
        let idle = match self {
            DisplayObject::MovieClip(clip) => clip.frame_work_done(),
            DisplayObject::Graphic(graphic) => {
                graphic.object2().is_some() || !graphic.movie().is_action_script_3()
            }
            DisplayObject::MorphShape(_)
            | DisplayObject::Text(_)
            | DisplayObject::EditText(_)
            | DisplayObject::Bitmap(_)
            | DisplayObject::Video(_) => true,
            _ => false,
        };
        if idle {
            self.base().set_flag(DisplayObjectFlags::FRAME_WORK, false);
        }
    }

    /// Called before the child is about to be rendered.
    /// Note that this happens even if the child is invisible
    /// (as long as the child is still on a render list)
    #[no_dynamic]
    fn pre_render(self, _context: &mut RenderContext<'_, 'gc>) {
        let this = self.base();
        this.clear_invalidate_flag();
        if this.has_scroll_rect() {
            let fields = this.init_rare_fields();
            fields.scroll_rect.set(Some(fields.next_scroll_rect.get()));
        } else if let Some(fields) = this.rare_fields() {
            fields.scroll_rect.set(None);
        }
    }

    fn render_self(self, _context: &mut RenderContext<'_, 'gc>) {}

    #[no_dynamic]
    fn render(self, context: &mut RenderContext<'_, 'gc>) {
        self.render_with_options(context, Default::default())
    }

    fn render_with_options(self, context: &mut RenderContext<'_, 'gc>, options: RenderOptions) {
        render_base(self.into(), context, options)
    }

    #[cfg(not(feature = "avm_debug"))]
    #[no_dynamic]
    fn display_render_tree(self, _depth: usize) {}

    #[cfg(feature = "avm_debug")]
    #[no_dynamic]
    fn display_render_tree(self, depth: usize) {
        let mut self_str = &*format!("{self:?}");
        if let Some(end_char) = self_str.find(|c: char| !c.is_ascii_alphanumeric()) {
            self_str = &self_str[..end_char];
        }

        let bounds = self.world_bounds(BoundsMode::Engine);

        let mut classname = "".to_string();
        if let Some(o) = self.object2() {
            classname = format!("{:?}", o.base().class_name());
        }

        println!(
            "{} rel({},{}) abs({},{}) {} {} {} id={} depth={}",
            " ".repeat(depth),
            self.x(),
            self.y(),
            bounds.x_min.to_pixels(),
            bounds.y_min.to_pixels(),
            classname,
            self.name().map(|s| s.to_string()).unwrap_or_default(),
            self_str,
            self.id(),
            depth
        );

        if let Some(ctr) = self.as_container() {
            ctr.recurse_render_tree(depth + 1);
        }
    }

    fn avm1_unload(self, context: &mut UpdateContext<'gc>) {
        // Unload children.
        if let Some(ctr) = self.as_container() {
            for child in ctr.iter_render_list() {
                child.avm1_unload(context);
            }
        }

        if let Some(node) = self.maskee() {
            node.set_masker(context.gc(), None, true);
        } else if let Some(node) = self.masker() {
            node.set_maskee(context.gc(), None, true);
        }

        // Unregister any text field variable bindings, and replace them on the unbound list.
        Avm1TextFieldBinding::unregister_bindings(self.into(), context);

        self.set_avm1_removed(true);
    }

    fn avm1_text_field_bindings(&self) -> Option<Ref<'_, [Avm1TextFieldBinding<'gc>]>> {
        None
    }

    fn avm1_text_field_bindings_mut(
        &self,
        _mc: &Mutation<'gc>,
    ) -> Option<RefMut<'_, Vec<Avm1TextFieldBinding<'gc>>>> {
        None
    }

    #[no_dynamic]
    fn apply_place_object(self, context: &mut UpdateContext<'gc>, place_object: &swf::PlaceObject) {
        // PlaceObject tags only apply if this object has not been dynamically moved by AS code.
        if !self.transformed_by_script() {
            if let Some(matrix) = place_object.matrix {
                self.set_matrix(matrix.into());
                if let Some(parent) = self.parent() {
                    // Self-transform changes are automatically handled,
                    // we only want to inform ancestors to avoid unnecessary invalidations for tx/ty
                    parent.invalidate_cached_bitmap();
                }
            }
            if let Some(color_transform) = &place_object.color_transform {
                self.set_color_transform(*color_transform);
                if let Some(parent) = self.parent() {
                    parent.invalidate_cached_bitmap();
                }
            }
            if let Some(ratio) = place_object.ratio {
                self.set_ratio(context, ratio);
            }
            if let Some(is_bitmap_cached) = place_object.is_bitmap_cached {
                self.set_bitmap_cached_preference(is_bitmap_cached);
            }
            if let Some(blend_mode) = place_object.blend_mode {
                self.set_blend_mode(blend_mode.into());
            }
            if self.swf_version() >= 11 {
                if let Some(visible) = place_object.is_visible {
                    self.set_visible(context, visible);
                }
                if let Some(mut color) = place_object.background_color {
                    let color = if color.a > 0 {
                        // Force opaque background to have no transpranecy.
                        color.a = 255;
                        Some(color)
                    } else {
                        None
                    };
                    self.set_opaque_background(color);
                }
            }
            if let Some(filters) = &place_object.filters {
                self.set_filters(filters.iter().map(Filter::from).collect());
            }
            // Purposely omitted properties:
            // name, clip_depth, clip_actions
            // These properties are only set on initial placement in `MovieClip::instantiate_child`
            // and can not be modified by subsequent PlaceObject tags.
        }
    }

    /// Called when this object should be replaced by a PlaceObject tag.
    fn replace_with(self, _context: &mut UpdateContext<'gc>, _id: CharacterId) {
        // Noop for most symbols; only shapes can replace their innards with another Graphic.
    }

    fn object1(self) -> Option<Avm1Object<'gc>>;

    #[no_dynamic]
    fn object1_or_undef(self) -> Avm1Value<'gc> {
        self.object1()
            .map(|o| o.into())
            .unwrap_or(Avm1Value::Undefined)
    }

    #[no_dynamic]
    fn object1_or_null(self) -> Avm1Value<'gc> {
        self.object1().map(|o| o.into()).unwrap_or(Avm1Value::Null)
    }

    /// Equivalent to `self.object1_or_undef().coerce_to_object_or_bare()`, but avoids
    /// the need for an activation.
    ///
    /// [MOULINS]: Like `coerce_to_object_bare`, I suspect that usages of this method
    /// are incorrect,
    #[no_dynamic]
    fn object1_or_bare(self, mc: &Mutation<'gc>) -> Avm1Object<'gc> {
        self.object1()
            .unwrap_or_else(|| Avm1Object::new_without_proto(mc))
    }

    fn object2(self) -> Option<Avm2StageObject<'gc>>;

    fn set_object2(self, _context: &mut UpdateContext<'gc>, _to: Avm2StageObject<'gc>) {}

    #[no_dynamic]
    fn object2_or_null(self) -> Avm2Value<'gc> {
        self.object2().map(|o| o.into()).unwrap_or(Avm2Value::Null)
    }

    /// Tests if a given stage position point intersects with the world bounds of this object.
    #[no_dynamic]
    fn hit_test_bounds(self, point: Point<Twips>) -> bool {
        self.world_bounds(BoundsMode::Engine).contains(point)
    }

    /// Tests if a given object's world bounds intersects with the world bounds
    /// of this object.
    #[no_dynamic]
    fn hit_test_object(self, other: DisplayObject<'gc>) -> bool {
        // This is only used in ActionScript so it gets a BoundsMode::Script.
        self.world_bounds(BoundsMode::Script)
            .intersects(&other.world_bounds(BoundsMode::Script))
    }

    /// Tests if a given stage position point intersects within this object, considering the art.
    fn hit_test_shape(
        self,
        _context: &mut UpdateContext<'gc>,
        point: Point<Twips>,
        options: HitTestOptions,
    ) -> bool {
        // Default to using bounding box.
        (!options.contains(HitTestOptions::SKIP_INVISIBLE) || self.visible())
            && self.hit_test_bounds(point)
    }

    fn post_instantiation(
        self,
        _context: &mut UpdateContext<'gc>,
        _init_object: Option<Avm1Object<'gc>>,
        _instantiated_by: Instantiator,
        _run_frame: bool,
    ) {
        // Noop.
    }

    /// Return the version of the SWF that created this movie clip.
    fn swf_version(self) -> u8 {
        self.movie().version()
    }

    /// Return the SWF that defines this display object.
    fn movie(self) -> Arc<SwfMovie>;

    fn loader_info(self) -> Option<LoaderInfoObject<'gc>> {
        None
    }

    /// Whether this object can be used as a mask.
    /// If this returns false and this object is used as a mask, the mask will not be applied.
    /// This is used by movie clips to disable the mask when there are no children, for example.
    fn allow_as_mask(self) -> bool {
        true
    }

    /// Obtain the top-most non-Stage parent of the display tree hierarchy.
    ///
    /// This function implements the AVM1 concept of root clips. For the AVM2
    /// version, see `avm2_root`.
    #[no_dynamic]
    fn avm1_root(self) -> DisplayObject<'gc> {
        let mut root = self;
        loop {
            if root.lock_root() {
                break;
            }
            if let Some(parent) = root.avm1_parent() {
                if !parent.movie().is_action_script_3() {
                    root = parent;
                } else {
                    // We've traversed upwards into a loader AVM2 movie, so break.
                    break;
                }
            } else {
                break;
            }
        }
        root
    }

    /// `avm1_root`, but disregards _lockroot
    #[no_dynamic]
    fn avm1_root_no_lock(self) -> DisplayObject<'gc> {
        let mut root = self;
        while let Some(parent) = root.avm1_parent() {
            if !parent.movie().is_action_script_3() {
                root = parent;
            } else {
                // We've traversed upwards into a loader AVM2 movie, so break.
                break;
            }
        }
        root
    }

    /// Obtain the top-most Stage or LoaderDisplay object of the display tree hierarchy, for use in mixed AVM.
    #[no_dynamic]
    fn avm1_stage(self) -> DisplayObject<'gc> {
        let mut root = self;
        loop {
            if let Some(parent) = root.parent() {
                if matches!(
                    parent,
                    DisplayObject::LoaderDisplay(_) | DisplayObject::Stage(_)
                ) {
                    return parent;
                }
                root = parent;
            } else {
                return root;
            }
        }
    }

    /// Obtain the top-most non-Stage parent of the display tree hierarchy, if
    /// a suitable object exists.
    ///
    /// This function implements the AVM2 concept of root clips. For the AVM1
    /// version, see `avm1_root`.
    #[no_dynamic]
    fn avm2_root(self) -> Option<DisplayObject<'gc>> {
        let mut parent = Some(self);
        while let Some(p) = parent {
            if p.is_root() {
                return parent;
            }
            if let Some(p_parent) = p.parent()
                && !p_parent.movie().is_action_script_3()
            {
                // We've traversed upwards into a loader AVM1 movie, so return the current parent.
                return parent;
            }
            parent = p.parent();
        }
        None
    }

    /// Obtain the root of the display tree hierarchy, if a suitable object
    /// exists.
    ///
    /// This implements the AVM2 concept of `stage`. Notably, it deliberately
    /// will fail to locate the current player's stage for objects that are not
    /// rooted to the DisplayObject hierarchy correctly. If you just want to
    /// access the current player's stage, grab it from the context.
    #[no_dynamic]
    fn avm2_stage(self, _context: &UpdateContext<'gc>) -> Option<DisplayObject<'gc>> {
        let mut parent = Some(self);
        while let Some(p) = parent {
            if p.as_stage().is_some() {
                return parent;
            }
            parent = p.parent();
        }
        None
    }

    /// Determine if this display object is currently on the stage.
    #[no_dynamic]
    fn is_on_stage(self, context: &UpdateContext<'gc>) -> bool {
        let mut ancestor = self.avm2_parent();
        while let Some(parent) = ancestor {
            if parent.avm2_parent().is_some() {
                ancestor = parent.avm2_parent();
            } else {
                break;
            }
        }

        let ancestor = ancestor.unwrap_or(self);
        DisplayObject::ptr_eq(ancestor, context.stage.into())
    }

    /// Assigns a default instance name `instanceN` to this object.
    #[no_dynamic]
    fn set_default_instance_name(self, context: &mut UpdateContext<'gc>) {
        let base = self.base();
        if matches!(base.name.get(), InstanceName::Unassigned) {
            DisplayObjectBase::set_name(
                Gc::write(context.gc(), base),
                InstanceName::Generated(*context.instance_counter),
            );
            *context.instance_counter = context.instance_counter.wrapping_add(1);
        }
    }

    /// Assigns a default root name to this object.
    ///
    /// The default root names change based on the AVM configuration of the
    /// clip; AVM2 clips get `rootN` while AVM1 clips get blank strings.
    #[no_dynamic]
    fn set_default_root_name(self, context: &mut UpdateContext<'gc>) {
        if self.movie().is_action_script_3() {
            let name = AvmString::new_utf8(context.gc(), format!("root{}", self.depth() + 1));
            self.set_name(context.gc(), name);
        } else {
            self.set_name(context.gc(), istr!(context, ""));
        }
    }

    /// Inform this object and its ancestors that it has visually changed and must be redrawn.
    /// If this object or any ancestor is marked as cacheAsBitmap, it will invalidate that cache.
    #[no_dynamic]
    fn invalidate_cached_bitmap(self) {
        if self.base().invalidate_cached_bitmap() {
            // Don't inform ancestors if we've already done so this frame
            if let Some(parent) = self.parent() {
                parent.invalidate_cached_bitmap();
            }
        }
    }

    /// Retrieve a named property from the AVM1 object.
    ///
    /// This is required as some boolean properties in AVM1 can in fact hold any value.
    #[no_dynamic]
    fn get_avm1_boolean_property<F>(
        self,
        name: AvmString<'gc>,
        context: &mut UpdateContext<'gc>,
        default: F,
    ) -> bool
    where
        F: FnOnce(&mut UpdateContext<'gc>) -> bool,
    {
        if let Some(object) = self.object1() {
            let mut activation = Activation::from_nothing(
                context,
                Avm1ActivationIdentifier::root("[AVM1 Boolean Property]"),
                self.avm1_root(),
            );
            if let Ok(value) = object.get(name, &mut activation) {
                match value {
                    Avm1Value::Undefined => default(activation.context),
                    _ => value.as_bool(activation.swf_version()),
                }
            } else {
                default(activation.context)
            }
        } else {
            false
        }
    }

    #[no_dynamic]
    fn set_avm1_property(
        self,
        name: AvmString<'gc>,
        value: Avm1Value<'gc>,
        context: &mut UpdateContext<'gc>,
    ) {
        if let Some(object) = self.object1() {
            let mut activation = Activation::from_nothing(
                context,
                Avm1ActivationIdentifier::root("[AVM1 Property Set]"),
                self.avm1_root(),
            );
            let _ = object.set(name, value, &mut activation);
        }
    }

    fn as_drawing(&self) -> Option<RefMut<'_, Drawing>> {
        None
    }

    #[no_dynamic]
    fn as_container(self) -> Option<DisplayObjectContainer<'gc>> {
        match self {
            Self::Avm1Button(dobj) => Some(DisplayObjectContainer::Avm1Button(dobj)),
            Self::LoaderDisplay(dobj) => Some(DisplayObjectContainer::LoaderDisplay(dobj)),
            Self::MovieClip(dobj) => Some(DisplayObjectContainer::MovieClip(dobj)),
            Self::Stage(dobj) => Some(DisplayObjectContainer::Stage(dobj)),
            _ => None,
        }
    }
}

pub enum DisplayObjectPtr {}

macro_rules! impl_downcast_methods {
    ($(
        $vis:vis fn $fn_name:ident for $variant:ident;
    )*) => { $(
        #[doc = concat!("Downcast this display object as a `", stringify!($variant), "`.")]
        #[inline(always)]
        $vis fn $fn_name(self) -> Option<$variant<'gc>> {
            if let Self::$variant(obj) = self {
                Some(obj)
            } else {
                None
            }
        }
    )* }
}

impl<'gc> DisplayObject<'gc> {
    pub fn ptr_eq<T: TDisplayObject<'gc>>(a: T, b: T) -> bool {
        std::ptr::eq(a.as_ptr(), b.as_ptr())
    }

    pub fn option_ptr_eq(a: Option<DisplayObject<'gc>>, b: Option<DisplayObject<'gc>>) -> bool {
        a.map(|o| o.as_ptr()) == b.map(|o| o.as_ptr())
    }

    impl_downcast_methods! {
        pub fn as_stage for Stage;
        pub fn as_avm1_button for Avm1Button;
        pub fn as_avm2_button for Avm2Button;
        pub fn as_movie_clip for MovieClip;
        pub fn as_edit_text for EditText;
        pub fn as_text_line for TextLine;
        pub fn as_text for Text;
        pub fn as_morph_shape for MorphShape;
        pub fn as_video for Video;
        pub fn as_bitmap for Bitmap;
    }

    pub fn as_interactive(self) -> Option<InteractiveObject<'gc>> {
        match self {
            Self::Avm1Button(dobj) => Some(InteractiveObject::Avm1Button(dobj)),
            Self::Avm2Button(dobj) => Some(InteractiveObject::Avm2Button(dobj)),
            Self::EditText(dobj) => Some(InteractiveObject::EditText(dobj)),
            Self::TextLine(dobj) => Some(InteractiveObject::TextLine(dobj)),
            Self::LoaderDisplay(dobj) => Some(InteractiveObject::LoaderDisplay(dobj)),
            Self::MovieClip(dobj) => Some(InteractiveObject::MovieClip(dobj)),
            Self::Stage(dobj) => Some(InteractiveObject::Stage(dobj)),
            _ => None,
        }
    }

    pub fn downgrade(self) -> DisplayObjectWeak<'gc> {
        match self {
            DisplayObject::MovieClip(mc) => DisplayObjectWeak::MovieClip(mc.downgrade()),
            DisplayObject::LoaderDisplay(l) => DisplayObjectWeak::LoaderDisplay(l.downgrade()),
            DisplayObject::Bitmap(b) => DisplayObjectWeak::Bitmap(b.downgrade()),
            _ => panic!("Downgrade not yet implemented for {self:?}"),
        }
    }
}

bitflags! {
    /// Bit flags used by `DisplayObject`.
    #[derive(Clone, Copy)]
    struct DisplayObjectFlags: u32 {
        /// Whether this object has been removed from the display list.
        /// Necessary in AVM1 to throw away queued actions from removed movie clips.
        const AVM1_REMOVED             = 1 << 0;

        /// If this object is visible (`_visible` property).
        const VISIBLE                  = 1 << 1;

        /// Whether the `_xscale`, `_yscale` and `_rotation` of the object have been calculated and cached.
        const SCALE_ROTATION_CACHED    = 1 << 2;

        /// Whether this object has been transformed by ActionScript.
        /// When this flag is set, changes from SWF `PlaceObject` tags are ignored.
        const TRANSFORMED_BY_SCRIPT    = 1 << 3;

        /// Whether this object has been placed in a container by ActionScript 3.
        /// When this flag is set, changes from SWF `RemoveObject` tags are ignored.
        // TODO [KJ] Can we repurpose it to cover PLACED_BY_AVM1_SCRIPT too?
        const PLACED_BY_AVM2_SCRIPT    = 1 << 4;

        /// Whether this object has been instantiated by a SWF tag.
        /// When this flag is set, attempts to change the object's name from AVM2 throw an exception.
        const INSTANTIATED_BY_TIMELINE = 1 << 5;

        /// Whether this object is a "root", the top-most display object of a loaded SWF or Bitmap.
        /// Used by `MovieClip.getBytesLoaded` in AVM1 and `DisplayObject.root` in AVM2.
        const IS_ROOT                  = 1 << 6;

        /// Whether this object has `_lockroot` set to true, in which case
        /// it becomes the _root of itself and of any children
        const LOCK_ROOT                = 1 << 7;

        /// Whether this object will be cached to bitmap.
        const CACHE_AS_BITMAP          = 1 << 8;

        /// Whether this object has a scroll rectangle applied.
        const HAS_SCROLL_RECT          = 1 << 9;

        /// Whether this object has an explicit name.
        const HAS_EXPLICIT_NAME        = 1 << 10;

        /// Flag set when we should skip running our next 'enterFrame'
        /// for ourself and our children.
        /// This is set for objects constructed from ActionScript,
        /// which are observed to lag behind objects placed by the timeline
        /// (even if they are both placed in the same frame)
        const SKIP_NEXT_ENTER_FRAME    = 1 << 11;

        /// If this object has already had `invalidate_cached_bitmap` called this frame
        const CACHE_INVALIDATED        = 1 << 12;

        /// If this AVM1 object is pending removal (will be removed on the next frame).
        const AVM1_PENDING_REMOVAL     = 1 << 13;

        /// Whether this object has matrix3D (used for stubbing).
        const HAS_MATRIX3D_STUB        = 1 << 14;

        /// Whether this object has been placed by an AVM1 method,
        /// i.e. attachMovie, createEmptyMovieClip, duplicateMovieClip.
        // TODO [KJ] Can this be merged with PLACED_BY_AVM2_SCRIPT?
        const PLACED_BY_AVM1_SCRIPT    = 1 << 15;

        /// Whether this object was placed by the timeline on a `MovieClip`
        /// before the `MovieClip` had its AVM2 object constructed. Such objects
        /// are only instantiated by `Sprite.constructChildren`, which is
        /// usually called when `super()` is called in a `Sprite` subclass.
        /// However, if `super()` (and therefore `Sprite.constructChildren()`)
        /// is never called, the object will never be instantiated. We mark all
        /// objects placed by the timeline on a load frame with this flag to
        /// ensure that `MovieClip::construct_frame` does not instantiate them
        /// (they need to be instantiated "manually" by
        /// `Sprite.constructChildren`).
        const MANUAL_FRAME_CONSTRUCT  = 1 << 16;

        /// Something at or below this object may have frames to construct or
        /// scripts to run.
        const FRAME_WORK              = 1 << 17;

        /// Something at or below this object may play, have queued timeline
        /// tags or skip its next `enter_frame`.
        const ENTER_FRAME_WORK        = 1 << 18;
    }
}

bitflags! {
    /// Defines how hit testing should be performed.
    /// Used for mouse picking and ActionScript's hitTestClip functions.
    #[derive(Clone, Copy)]
    pub struct HitTestOptions: u8 {
        /// Ignore objects used as masks (setMask / clipDepth).
        const SKIP_MASK = 1 << 0;

        /// Ignore objects with the ActionScript's visibility flag turned off.
        const SKIP_INVISIBLE = 1 << 1;

        /// Check only the specified object. Ignore any children of that object.
        const SKIP_CHILDREN = 1 << 2;

        /// The options used for `hitTest` calls in ActionScript.
        const AVM_HIT_TEST = Self::SKIP_MASK.bits();

        /// The options used for mouse picking, such as clicking on buttons.
        const MOUSE_PICK = Self::SKIP_MASK.bits() | Self::SKIP_INVISIBLE.bits();
    }
}

/// A binding from a property of an AVM1 StageObject to an EditText text field.
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub struct Avm1TextFieldBinding<'gc> {
    pub text_field: EditText<'gc>,
    pub variable_name: AvmString<'gc>,
}

impl<'gc> Avm1TextFieldBinding<'gc> {
    pub fn bind_variables(activation: &mut Activation<'_, 'gc>) {
        // Check all unbound text fields to see if they apply to this object.
        // TODO: Replace with `Vec::drain_filter` when stable.
        let mut i = 0;
        let mut len = activation.context.unbound_text_fields.len();
        while i < len {
            if activation.context.unbound_text_fields[i]
                .try_bind_text_field_variable(activation, false)
            {
                activation.context.unbound_text_fields.swap_remove(i);
                len -= 1;
            } else {
                i += 1;
            }
        }
    }

    /// Registers a text field variable binding for this stage object.
    /// Whenever a property with the given name is changed, we should change the text in the text field.
    pub fn register_binding(self, dobj: DisplayObject<'gc>, mc: &Mutation<'gc>) {
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            bindings.push(self);
        }
    }

    /// Removes a text field binding for the given text field.
    /// Does not place the text field on the unbound list.
    /// Caller is responsible for placing the text field on the unbound list, if necessary.
    pub fn clear_binding(dobj: DisplayObject<'gc>, text_field: EditText<'gc>, mc: &Mutation<'gc>) {
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            bindings.retain(|b| !DisplayObject::ptr_eq(text_field, b.text_field));
        }
    }

    /// Clears all text field bindings from this stage object, and places the textfields on the unbound list.
    /// This is called when the object is removed from the stage.
    pub fn unregister_bindings(dobj: DisplayObject<'gc>, context: &mut UpdateContext<'gc>) {
        let mc = context.gc();
        if let Some(mut bindings) = dobj.avm1_text_field_bindings_mut(mc) {
            for binding in bindings.drain(..) {
                binding.text_field.clear_bound_display_object(context);
                context.unbound_text_fields.push(binding.text_field);
            }
        }
    }
}

/// Represents the sound transform of sounds played inside a Flash MovieClip.
/// Every value is a percentage (0-100), but out of range values are allowed.
/// In AVM1, this is returned by `Sound.getTransform`.
/// In AVM2, this is returned by `Sprite.soundTransform`.
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub struct SoundTransform {
    pub volume: i32,
    pub left_to_left: i32,
    pub left_to_right: i32,
    pub right_to_left: i32,
    pub right_to_right: i32,
}

impl SoundTransform {
    pub const MAX_VOLUME: i32 = 100;

    /// Applies another SoundTransform on top of this SoundTransform.
    #[must_use]
    pub fn concat(mut self, other: SoundTransform) -> SoundTransform {
        const MAX_VOLUME: i64 = SoundTransform::MAX_VOLUME as i64;

        // It seems like Flash masks the results below to 30-bit integers:
        // * Specifically, 0x40000000, -0x40000000 and -0x80000000 are equivalent to zero.
        // Negative values are equivalent to their absolute value.
        const MASK: i32 = (1 << 30) - 1;

        self.volume =
            (i64::from(self.volume) * i64::from(other.volume) / MAX_VOLUME).abs() as i32 & MASK;

        // This is a 2x2 matrix multiply between the transforms.
        // Done with integer math to match Flash behavior.
        let ll0: i64 = self.left_to_left.into();
        let lr0: i64 = self.left_to_right.into();
        let rl0: i64 = self.right_to_left.into();
        let rr0: i64 = self.right_to_right.into();
        let ll1: i64 = other.left_to_left.into();
        let lr1: i64 = other.left_to_right.into();
        let rl1: i64 = other.right_to_left.into();
        let rr1: i64 = other.right_to_right.into();
        self.left_to_left = ((ll0 * ll1 + rl0 * lr1) / MAX_VOLUME) as i32 & MASK;
        self.left_to_right = ((lr0 * ll1 + rr0 * lr1) / MAX_VOLUME) as i32 & MASK;
        self.right_to_left = ((ll0 * rl1 + rl0 * rr1) / MAX_VOLUME) as i32 & MASK;
        self.right_to_right = ((lr0 * rl1 + rr0 * rr1) / MAX_VOLUME) as i32 & MASK;

        self
    }

    /// Returns the pan of this transform.
    /// -100 is full left and 100 is full right.
    /// This matches the behavior of AVM1 `Sound.getPan()`
    pub fn pan(&self) -> i32 {
        // It's not clear why Flash has the weird `abs` behavior, but this
        // matches the values that Flash returns (see `sound` regression test).
        if self.left_to_left != Self::MAX_VOLUME {
            Self::MAX_VOLUME - self.left_to_left.abs()
        } else {
            self.right_to_right.abs() - Self::MAX_VOLUME
        }
    }

    /// Modifies the pan of this transform.
    /// -100 is full left and 100 is full right.
    /// This matches the behavior of AVM1 `Sound.setPan()`.
    #[must_use]
    pub fn with_pan(mut self, pan: i32) -> SoundTransform {
        if pan >= 0 {
            self.left_to_left = Self::MAX_VOLUME - pan;
            self.right_to_right = Self::MAX_VOLUME;
        } else {
            self.left_to_left = Self::MAX_VOLUME;
            self.right_to_right = Self::MAX_VOLUME + pan;
        }
        self.left_to_right = 0;
        self.right_to_left = 0;
        self
    }

    pub fn from_avm2_object(as3_st: Avm2Object<'_>) -> Self {
        let sound_transform = as3_st
            .as_sound_transform()
            .expect("Should pass SoundTransform");

        SoundTransform {
            left_to_left: (sound_transform.left_to_left() * 100.0) as i32,
            left_to_right: (sound_transform.left_to_right() * 100.0) as i32,
            right_to_left: (sound_transform.right_to_left() * 100.0) as i32,
            right_to_right: (sound_transform.right_to_right() * 100.0) as i32,
            volume: (sound_transform.volume() * 100.0) as i32,
        }
    }

    pub fn into_avm2_object<'gc>(
        self,
        activation: &mut Avm2Activation<'_, 'gc>,
    ) -> Result<Avm2Object<'gc>, Avm2Error<'gc>> {
        let as3_st = activation
            .avm2()
            .classes()
            .soundtransform
            .construct(activation, &[])?
            .as_object()
            .unwrap()
            .as_sound_transform()
            .unwrap();

        as3_st.set_left_to_left(self.left_to_left as f64 / 100.0);
        as3_st.set_left_to_right(self.left_to_right as f64 / 100.0);
        as3_st.set_right_to_left(self.right_to_left as f64 / 100.0);
        as3_st.set_right_to_right(self.right_to_right as f64 / 100.0);
        as3_st.set_volume(self.volume as f64 / 100.0);

        Ok(as3_st.into())
    }
}

impl Default for SoundTransform {
    fn default() -> Self {
        Self {
            volume: 100,
            left_to_left: 100,
            left_to_right: 0,
            right_to_left: 0,
            right_to_right: 100,
        }
    }
}

/// A version of `DisplayObject` that holds weak pointers.
/// Currently, this is only used by orphan handling, so we only
/// need two variants. If other use cases arise, feel free
/// to add more variants.
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub enum DisplayObjectWeak<'gc> {
    MovieClip(MovieClipWeak<'gc>),
    LoaderDisplay(LoaderDisplayWeak<'gc>),
    Bitmap(BitmapWeak<'gc>),
}

impl<'gc> DisplayObjectWeak<'gc> {
    pub fn as_ptr(&self) -> *const DisplayObjectPtr {
        match self {
            DisplayObjectWeak::MovieClip(mc) => mc.as_ptr(),
            DisplayObjectWeak::LoaderDisplay(ld) => ld.as_ptr(),
            DisplayObjectWeak::Bitmap(b) => b.as_ptr(),
        }
    }

    pub fn upgrade(&self, mc: &Mutation<'gc>) -> Option<DisplayObject<'gc>> {
        match self {
            DisplayObjectWeak::MovieClip(movie) => movie.upgrade(mc).map(|m| m.into()),
            DisplayObjectWeak::LoaderDisplay(ld) => ld.upgrade(mc).map(|ld| ld.into()),
            DisplayObjectWeak::Bitmap(b) => b.upgrade(mc).map(|ld| ld.into()),
        }
    }
}

#[cfg(test)]
mod interpolation_tests {
    use super::*;
    use crate::tag_utils::SwfMovie;
    use ruffle_render::commands::Command;
    use ruffle_render::shape_utils::DrawCommand;

    fn at(x: i32) -> Matrix {
        Matrix::translate(Twips::from_pixels_i32(x), Twips::ZERO)
    }

    fn drawn(base: &DisplayObjectBase<'_>, matrix: Matrix, frame: u64) -> Matrix {
        base.set_matrix(matrix);
        base.interpolated_matrix(frame, 0.5)
    }

    #[test]
    fn draws_between_the_last_two_frames() {
        let base = DisplayObjectBase::default();
        assert_eq!(drawn(&base, at(0), 1), at(0));
        assert_eq!(drawn(&base, at(10), 2), at(5));
        assert_eq!(base.interpolated_matrix(2, 1.0), at(10));
    }

    #[test]
    fn snaps_after_a_jump() {
        let base = DisplayObjectBase::default();
        drawn(&base, at(0), 1);
        assert_eq!(drawn(&base, at(500), 2), at(500));
    }

    #[test]
    fn snaps_after_a_flip() {
        let base = DisplayObjectBase::default();
        drawn(&base, Matrix::IDENTITY, 1);
        let flipped = Matrix::scale(-1.0, 1.0);
        assert_eq!(drawn(&base, flipped, 2), flipped);
    }

    #[test]
    fn snaps_after_skipped_frames() {
        let base = DisplayObjectBase::default();
        drawn(&base, at(0), 1);
        assert_eq!(drawn(&base, at(10), 3), at(10));
    }

    #[test]
    fn turns_instead_of_shrinking() {
        let base = DisplayObjectBase::default();
        drawn(&base, Matrix::IDENTITY, 1);
        let halfway = drawn(&base, Matrix::rotate(std::f32::consts::PI), 2);
        assert!(halfway.a.abs() < 1e-6, "{halfway:?}");
        assert!((halfway.b.abs() - 1.0).abs() < 1e-6, "{halfway:?}");
        assert!((halfway.determinant() - 1.0).abs() < 1e-6, "{halfway:?}");
    }

    fn square(clip: MovieClip<'_>) {
        let mut drawing = clip.drawing_mut();
        drawing.set_fill_style(Some(swf::FillStyle::Color(swf::Color::WHITE)));
        for (x, y) in [(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)] {
            drawing.draw_command(DrawCommand::LineTo(swf::Point::new(
                Twips::from_pixels_i32(x),
                Twips::from_pixels_i32(y),
            )));
        }
    }

    fn drawn_x<'gc>(
        update: &mut UpdateContext<'gc>,
        object: MovieClip<'gc>,
        frame: u64,
        alpha: f32,
    ) -> Vec<f64> {
        draw_x(update, object, frame, alpha, None)
    }

    fn drawn_x_in_cache<'gc>(
        update: &mut UpdateContext<'gc>,
        object: MovieClip<'gc>,
        frame: u64,
        alpha: f32,
        outer_cache_root: Option<DisplayObject<'gc>>,
    ) -> Vec<f64> {
        let cache_root = cache_root_for(outer_cache_root, object.into());
        draw_x(update, object, frame, alpha, Some(cache_root))
    }

    fn draw_x<'gc>(
        update: &mut UpdateContext<'gc>,
        object: MovieClip<'gc>,
        frame: u64,
        alpha: f32,
        cache_root: Option<DisplayObject<'gc>>,
    ) -> Vec<f64> {
        let mut transform_stack = TransformStack::new();
        if cache_root.is_some() {
            transform_stack.push(&Transform {
                matrix: object.base().interpolated_matrix(frame, alpha),
                ..Default::default()
            });
        }
        let mut cache_draws = Vec::new();
        let mut context = RenderContext {
            renderer: update.renderer,
            commands: CommandList::new(),
            cache_draws: &mut cache_draws,
            gc_context: update.gc_context,
            library: update.library,
            ui: update.ui,
            transform_stack: &mut transform_stack,
            is_offscreen: true,
            bitmap_cache: BitmapCacheMode::Draw,
            stage: update.stage,
            scale9: None,
            interpolation: Some((frame, alpha)),
            cache_root,
        };
        if cache_root.is_some() {
            object.render_self(&mut context);
        } else {
            object.render(&mut context);
        }
        shape_x(context.commands)
    }

    fn shape_x(commands: CommandList) -> Vec<f64> {
        commands
            .commands
            .into_iter()
            .flat_map(|command| match command {
                Command::RenderShape { transform, .. } => vec![transform.matrix.tx.to_pixels()],
                Command::RenderAlphaMask {
                    maskee_commands,
                    mask_commands,
                } => [shape_x(maskee_commands), shape_x(mask_commands)].concat(),
                _ => vec![],
            })
            .collect()
    }

    fn with_update(f: impl for<'gc> FnOnce(&mut UpdateContext<'gc>)) {
        let player = crate::PlayerBuilder::new()
            .with_movie(SwfMovie::empty(8, None))
            .build();
        player.lock().unwrap().mutate_with_update_context(f);
    }

    #[test]
    fn scrolled_clips_hit_test_where_they_are_drawn() {
        with_update(|update| {
            let px = Twips::from_pixels_i32;
            let clip = MovieClip::new(update.root_swf.clone(), update.gc());
            clip.set_x(px(20));
            clip.set_y(px(30));
            clip.base()
                .init_rare_fields()
                .scroll_rect
                .set(Some(Rectangle {
                    x_min: px(20),
                    y_min: px(70),
                    x_max: px(120),
                    y_max: px(120),
                }));
            let shown = Rectangle {
                x_min: px(20),
                y_min: px(30),
                x_max: px(120),
                y_max: px(80),
            };
            assert_eq!(clip.world_bounds(BoundsMode::Engine), shown);
            assert!(clip.hit_test_bounds(Point::new(px(70), px(70))));
            assert!(!clip.hit_test_bounds(Point::new(px(70), px(10))));
        });
    }

    #[test]
    fn masks_stay_put_while_their_content_moves() {
        with_update(|update| {
            let content = MovieClip::new(update.root_swf.clone(), update.gc());
            let mask = MovieClip::new(update.root_swf.clone(), update.gc());
            square(content);
            square(mask);
            mask.set_x(Twips::from_pixels_i32(50));
            content.set_mask(Some(mask.into()), update.gc());
            assert_eq!(drawn_x(update, content, 1, 0.5), [50.0, 0.0, 50.0]);
            content.set_x(Twips::from_pixels_i32(10));
            assert_eq!(drawn_x(update, content, 2, 0.5), [50.0, 5.0, 50.0]);
        });
    }

    #[test]
    fn masks_stay_put_while_a_cached_container_moves() {
        with_update(|update| {
            let container = MovieClip::new(update.root_swf.clone(), update.gc());
            let content = MovieClip::new(update.root_swf.clone(), update.gc());
            let mask = MovieClip::new(update.root_swf.clone(), update.gc());
            square(content);
            square(mask);
            DisplayObject::from(container)
                .as_container()
                .unwrap()
                .insert_at_index(update, content.into(), 0);
            mask.set_x(Twips::from_pixels_i32(50));
            content.set_mask(Some(mask.into()), update.gc());
            assert_eq!(
                drawn_x_in_cache(update, container, 1, 0.5, None),
                [50.0, 0.0, 50.0]
            );
            container.set_x(Twips::from_pixels_i32(10));
            content.set_x(Twips::from_pixels_i32(20));
            assert_eq!(
                drawn_x_in_cache(update, container, 2, 0.5, None),
                [50.0, 25.0, 50.0]
            );
        });
    }

    #[test]
    fn masks_stay_put_inside_a_cache_drawn_from_another_cache() {
        with_update(|update| {
            let container = MovieClip::new(update.root_swf.clone(), update.gc());
            let outside = MovieClip::new(update.root_swf.clone(), update.gc());
            let content = MovieClip::new(update.root_swf.clone(), update.gc());
            let mask = MovieClip::new(update.root_swf.clone(), update.gc());
            square(content);
            square(mask);
            DisplayObject::from(outside)
                .as_container()
                .unwrap()
                .insert_at_index(update, content.into(), 0);
            outside.set_x(Twips::from_pixels_i32(50));
            mask.set_x(Twips::from_pixels_i32(100));
            content.set_mask(Some(mask.into()), update.gc());
            let container = Some(container.into());
            assert_eq!(
                drawn_x_in_cache(update, outside, 1, 0.5, container),
                [100.0, 50.0, 100.0]
            );
            content.set_x(Twips::from_pixels_i32(20));
            assert_eq!(
                drawn_x_in_cache(update, outside, 2, 0.5, container),
                [100.0, 70.0, 100.0]
            );
        });
    }

    #[test]
    fn masks_stay_put_inside_a_mask_drawn_from_a_cache() {
        with_update(|update| {
            let container = MovieClip::new(update.root_swf.clone(), update.gc());
            let content = MovieClip::new(update.root_swf.clone(), update.gc());
            let outer_mask = MovieClip::new(update.root_swf.clone(), update.gc());
            let child = MovieClip::new(update.root_swf.clone(), update.gc());
            let inner = MovieClip::new(update.root_swf.clone(), update.gc());
            let inner_mask = MovieClip::new(update.root_swf.clone(), update.gc());
            for clip in [content, inner, inner_mask] {
                square(clip);
            }
            for (parent, clip) in [(container, content), (outer_mask, child), (child, inner)] {
                DisplayObject::from(parent)
                    .as_container()
                    .unwrap()
                    .insert_at_index(update, clip.into(), 0);
            }
            outer_mask.set_x(Twips::from_pixels_i32(50));
            inner_mask.set_x(Twips::from_pixels_i32(100));
            content.set_bitmap_cached_preference(true);
            outer_mask.set_bitmap_cached_preference(true);
            content.set_mask(Some(outer_mask.into()), update.gc());
            inner.set_mask(Some(inner_mask.into()), update.gc());
            assert_eq!(
                drawn_x_in_cache(update, container, 1, 0.5, None),
                [0.0, 100.0, 50.0, 100.0]
            );
            child.set_x(Twips::from_pixels_i32(20));
            assert_eq!(
                drawn_x_in_cache(update, container, 2, 0.5, None),
                [0.0, 100.0, 70.0, 100.0]
            );
        });
    }

    #[test]
    fn snaps_when_moved_to_another_parent() {
        with_update(|update| {
            let first = MovieClip::new(update.root_swf.clone(), update.gc());
            let second = MovieClip::new(update.root_swf.clone(), update.gc());
            let item = MovieClip::new(update.root_swf.clone(), update.gc());
            square(item);
            item.set_parent(update, Some(first.into()));
            assert_eq!(drawn_x(update, item, 1, 0.5), [0.0]);
            item.set_parent(update, Some(second.into()));
            item.set_x(Twips::from_pixels_i32(10));
            assert_eq!(drawn_x(update, item, 2, 0.5), [10.0]);
        });
    }
}
