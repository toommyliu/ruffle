use crate::avm1::Object as Avm1Object;
use crate::avm2::{
    Activation as Avm2Activation, Avm2, ClassObject as Avm2ClassObject,
    StageObject as Avm2StageObject,
};
use crate::context::{RenderContext, UpdateContext};
use crate::display_object::{BoundsMode, DisplayObjectBase};
use crate::drawing::Drawing;
use crate::expiring::{Expiring, ExpiringValues};
use crate::library::MovieLibrarySource;
use crate::prelude::*;
use crate::tag_utils::{SwfMovie, SwfSlice};
use crate::tessellation_cache::{SlicedTessellation, TessellationCache};
use crate::vminterface::Instantiator;
use core::fmt;
use gc_arena::barrier::unlock;
use gc_arena::lock::Lock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_common::utils::HasPrefixField;
use ruffle_render::backend::ShapeHandle;
use ruffle_render::backend::null::NullBitmapSource;
use ruffle_render::commands::CommandHandler;
use ruffle_render::scale9::Scale9;
use std::cell::{Cell, OnceCell, Ref, RefCell, RefMut};
use std::rc::Rc;
use std::sync::Arc;

#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct Graphic<'gc>(Gc<'gc, GraphicData<'gc>>);

impl fmt::Debug for Graphic<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graphic")
            .field("ptr", &Gc::as_ptr(self.0))
            .finish()
    }
}

#[derive(Clone, Collect, HasPrefixField)]
#[collect(no_drop)]
#[repr(C, align(8))]
pub struct GraphicData<'gc> {
    base: DisplayObjectBase<'gc>,
    shared: Lock<Gc<'gc, GraphicShared>>,
    class: Lock<Option<Avm2ClassObject<'gc>>>,
    avm2_object: Lock<Option<Avm2StageObject<'gc>>>,
    /// This is lazily allocated on demand, to make `GraphicData` smaller in the common case.
    #[collect(require_static)]
    drawing: OnceCell<Box<RefCell<Drawing>>>,
    #[collect(require_static)]
    sliced: SlicedTessellation,
}

/// A shape in a movie's library. Placing it makes a `Graphic` that shares its art.
#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct GraphicDefinition<'gc>(Gc<'gc, GraphicDefinitionData<'gc>>);

impl fmt::Debug for GraphicDefinition<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphicDefinition")
            .field("ptr", &Gc::as_ptr(self.0))
            .finish()
    }
}

#[derive(Collect)]
#[collect(no_drop)]
struct GraphicDefinitionData<'gc> {
    shared: Gc<'gc, GraphicShared>,
    class: Lock<Option<Avm2ClassObject<'gc>>>,
    #[collect(require_static)]
    scaling_grid: Cell<Rectangle<Twips>>,
}

impl<'gc> GraphicDefinition<'gc> {
    pub fn from_swf_tag(
        mc: &Mutation<'gc>,
        header: &swf::ShapeHeader,
        tag: SwfSlice,
        tag_version: u8,
    ) -> Self {
        let shared = GraphicShared {
            id: header.id,
            shape_bounds: header.shape_bounds,
            edge_bounds: header.edge_bounds,
            fallback_handle: OnceCell::new(),
            has_records: header.has_records,
            shape: Default::default(),
            tag,
            tag_version,
            scaled_handle: RefCell::new(TessellationCache::new()),
        };
        GraphicDefinition(Gc::new(
            mc,
            GraphicDefinitionData {
                shared: Gc::new(mc, shared),
                class: Lock::new(None),
                scaling_grid: Default::default(),
            },
        ))
    }

    pub fn instantiate(self, mc: &Mutation<'gc>) -> Graphic<'gc> {
        let graphic = Graphic::new(mc, self.0.shared, self.0.class.get());
        graphic.set_scaling_grid(self.0.scaling_grid.get());
        graphic
    }

    pub fn set_avm2_class(self, mc: &Mutation<'gc>, class: Avm2ClassObject<'gc>) {
        unlock!(Gc::write(mc, self.0), GraphicDefinitionData, class).set(Some(class));
    }

    pub fn set_scaling_grid(self, rect: Rectangle<Twips>) {
        self.0.scaling_grid.set(rect);
    }

    pub(crate) fn library_evidence(self) -> [Gc<'gc, ()>; 2] {
        [Gc::erase(self.0), Gc::erase(self.0.shared)]
    }
}

impl<'gc> Graphic<'gc> {
    fn new(
        mc: &Mutation<'gc>,
        shared: Gc<'gc, GraphicShared>,
        class: Option<Avm2ClassObject<'gc>>,
    ) -> Self {
        Graphic(Gc::new(
            mc,
            GraphicData {
                base: Default::default(),
                shared: Lock::new(shared),
                class: Lock::new(class),
                avm2_object: Lock::new(None),
                drawing: OnceCell::new(),
                sliced: Default::default(),
            },
        ))
    }

    /// Construct an empty `Graphic`.
    pub fn empty(context: &mut UpdateContext<'gc>) -> Self {
        let shared = GraphicShared {
            id: 0,
            shape_bounds: Default::default(),
            edge_bounds: Default::default(),
            fallback_handle: OnceCell::new(),
            has_records: false,
            shape: Default::default(),
            tag: SwfSlice::empty(context.root_swf.clone()),
            tag_version: 1,
            scaled_handle: RefCell::new(TessellationCache::new()),
        };
        Self::new(context.gc(), Gc::new(context.gc(), shared), None)
    }

    pub fn drawing_mut(&self) -> RefMut<'_, Drawing> {
        self.0.drawing.get_or_init(Default::default).borrow_mut()
    }

    fn set_shared(self, mc: &Mutation<'gc>, shared: Gc<'gc, GraphicShared>) {
        unlock!(Gc::write(mc, self.0), GraphicData, shared).set(shared);
    }

    fn sliced_handle(
        self,
        context: &mut RenderContext,
        scale9: &Scale9,
        to_grid: Matrix,
        scale: f32,
    ) -> Option<ShapeHandle> {
        self.0
            .sliced
            .get_or_insert_with(scale9, to_grid, scale, || {
                let shared = self.0.shared.get();
                let shape = shared.shape(context.library.decoded_shapes_mut());
                let library = context
                    .library
                    .library_for_movie(shared.tag.movie.clone())?;
                scale9.slice((&*shape).into(), to_grid, |shape| {
                    context.renderer.register_shape_with_scale(
                        shape,
                        &MovieLibrarySource { library },
                        scale,
                    )
                })
            })
    }

    /// Returns the best shape handle for the current scale, retessellating if necessary.
    fn get_or_retessellate_handle(
        self,
        context: &mut RenderContext,
        current_scale: f32,
    ) -> ShapeHandle {
        // Since graphics are created from a shared shape, we may be able to reuse a
        // cached tessellation from another instance at a similar scale.
        let shared = self.0.shared.get();

        {
            let mut cache = shared.scaled_handle.borrow_mut();
            if let Some(handle) = cache.find_near_and_touch(current_scale) {
                // Found a cached handle at a similar scale; reuse it.
                return handle;
            }
        }

        // Retessellate at the new scale
        let shape = shared.shape(context.library.decoded_shapes_mut());
        let library = context.library.library_for_movie(shared.tag.movie.clone());
        if let Some(library) = library {
            let new_handle = context.renderer.register_shape_with_scale(
                (&*shape).into(),
                &MovieLibrarySource { library },
                current_scale,
            );

            {
                let mut cache = shared.scaled_handle.borrow_mut();
                tracing::debug!(
                    "Graphic id={} retessellated: new_scale={:.2}, cache_size={}",
                    shared.id,
                    current_scale,
                    cache.len()
                );
                cache.insert(current_scale, new_handle.clone());
            }

            new_handle
        } else {
            shared
                .fallback_handle
                .get_or_init(|| {
                    context
                        .renderer
                        .register_shape((&*shape).into(), &NullBitmapSource)
                })
                .clone()
        }
    }
}

impl<'gc> TDisplayObject<'gc> for Graphic<'gc> {
    fn base(self) -> Gc<'gc, DisplayObjectBase<'gc>> {
        HasPrefixField::as_prefix_gc(self.0)
    }

    fn id(self) -> CharacterId {
        self.0.shared.get().id
    }

    fn self_bounds(self, mode: BoundsMode) -> Rectangle<Twips> {
        let include_strokes = mode.includes_strokes();

        if let Some(drawing) = self.0.drawing.get() {
            drawing.borrow().self_bounds(include_strokes)
        } else if include_strokes {
            self.0.shared.get().shape_bounds
        } else {
            self.0.shared.get().edge_bounds
        }
    }

    fn construct_frame(self, context: &mut UpdateContext<'gc>) {
        if self.movie().is_action_script_3() && self.object2().is_none() {
            let class_object = self
                .0
                .class
                .get()
                .unwrap_or_else(|| context.avm2.classes().shape);

            let mut activation = Avm2Activation::from_nothing(context);

            match Avm2StageObject::for_display_object_childless(
                &mut activation,
                self.into(),
                class_object,
            ) {
                Ok(object) => self.set_object2(activation.context, object),
                Err(err) => {
                    Avm2::uncaught_error(
                        &mut activation,
                        Some(self.movie()),
                        err,
                        "Error running AVM2 construction for shape",
                    );
                }
            }

            self.on_construction_complete(context);
        }
    }

    fn replace_with(self, context: &mut UpdateContext<'gc>, id: CharacterId) {
        // Static assets like Graphics can replace themselves via a PlaceObject tag with PlaceObjectAction::Replace.
        // This does not create a new instance, but instead swaps out the underlying static data to point to the new art.
        if let Some(new_graphic) = context
            .library
            .library_for_movie_mut(self.movie())
            .get_graphic(id)
        {
            self.set_shared(context.gc(), new_graphic.0.shared);
            self.0.sliced.clear();
        } else {
            tracing::warn!("PlaceObject: expected Graphic at character ID {}", id);
        }
        self.invalidate_cached_bitmap();
    }

    fn render_self(self, context: &mut RenderContext<'_, 'gc>) {
        if self.is_culled(context) {
            return;
        }

        let slicing = self.slicing_grid(context);
        if let Some(drawing) = self.0.drawing.get() {
            match slicing {
                Some((scale9, to_grid)) => {
                    drawing.borrow().render_sliced(context, &scale9, to_grid)
                }
                None => drawing.borrow().render(context),
            }
        } else if self.0.shared.get().has_records {
            let transform = context.transform_stack.transform();

            if let Some((scale9, to_grid)) = slicing
                && let Some(unscale) = scale9.unscale(to_grid)
            {
                let mut transform = transform.clone();
                transform.matrix *= unscale;
                let scale = tessellation_scale(&transform.matrix);
                if let Some(handle) = self.sliced_handle(context, &scale9, to_grid, scale) {
                    context.commands.render_shape(handle, transform);
                    return;
                }
            }

            let handle =
                self.get_or_retessellate_handle(context, tessellation_scale(&transform.matrix));

            context.commands.render_shape(handle, transform)
        }
    }

    fn hit_test_shape(
        self,
        context: &mut UpdateContext<'gc>,
        point: Point<Twips>,
        options: HitTestOptions,
    ) -> bool {
        // Transform point to local coordinates and test.
        if (!options.contains(HitTestOptions::SKIP_INVISIBLE) || self.visible())
            && self.world_bounds(BoundsMode::Engine).contains(point)
        {
            let Some(local_matrix) = self.global_to_local_matrix() else {
                return false;
            };
            let point = local_matrix * point;
            if let Some(drawing) = self.0.drawing.get() {
                if drawing.borrow().hit_test(point, &local_matrix) {
                    return true;
                }
            } else {
                let shared = self.0.shared.get();
                return shared.has_records
                    && ruffle_render::shape_utils::shape_hit_test(
                        &shared.shape(context.library.decoded_shapes_mut()),
                        point,
                        &local_matrix,
                    );
            }
        }

        false
    }

    fn post_instantiation(
        self,
        context: &mut UpdateContext<'gc>,
        _init_object: Option<Avm1Object<'gc>>,
        _instantiated_by: Instantiator,
        _run_frame: bool,
    ) {
        if self.movie().is_action_script_3() {
            self.set_default_instance_name(context);
        }
    }

    fn movie(self) -> Arc<SwfMovie> {
        self.0.shared.get().tag.movie.clone()
    }

    fn object1(self) -> Option<Avm1Object<'gc>> {
        None
    }

    fn object2(self) -> Option<Avm2StageObject<'gc>> {
        self.0.avm2_object.get()
    }

    fn set_object2(self, context: &mut UpdateContext<'gc>, to: Avm2StageObject<'gc>) {
        let mc = context.gc();
        unlock!(Gc::write(mc, self.0), GraphicData, avm2_object).set(Some(to));
    }

    fn as_drawing(&self) -> Option<RefMut<'_, Drawing>> {
        Some(self.drawing_mut())
    }
}

fn tessellation_scale(matrix: &Matrix) -> f32 {
    let scale_x = f32::abs(matrix.a + matrix.c);
    let scale_y = f32::abs(matrix.b + matrix.d);
    ((scale_x * scale_x + scale_y * scale_y) / 2.0).sqrt()
}

/// Data shared between all instances of a Graphic.
#[derive(Collect)]
#[collect(require_static)]
struct GraphicShared {
    id: CharacterId,
    has_records: bool,
    shape: Rc<Expiring<swf::Shape>>,
    tag: SwfSlice,
    tag_version: u8,
    fallback_handle: OnceCell<ShapeHandle>,
    shape_bounds: Rectangle<Twips>,
    edge_bounds: Rectangle<Twips>,
    #[collect(require_static)]
    scaled_handle: RefCell<TessellationCache>,
}

impl GraphicShared {
    fn shape(&self, shapes: &mut ExpiringValues<swf::Shape>) -> Ref<'_, swf::Shape> {
        shapes.used(&self.shape);
        if self.shape.value.borrow().is_none() {
            let shape = swf::read::Reader::new(self.tag.data(), self.tag.version())
                .read_define_shape(self.tag_version)
                .unwrap_or_else(|error| {
                    tracing::error!("Shape {} no longer decodes: {error}", self.id);
                    swf::Shape {
                        version: self.tag_version,
                        id: self.id,
                        shape_bounds: self.shape_bounds,
                        edge_bounds: self.edge_bounds,
                        flags: swf::ShapeFlag::empty(),
                        styles: swf::ShapeStyles {
                            fill_styles: Vec::new(),
                            line_styles: Vec::new(),
                        },
                        shape: Vec::new(),
                    }
                });
            self.shape.value.replace(Some(shape));
        }
        Ref::map(self.shape.value.borrow(), |shape| {
            shape.as_ref().expect("Decoded above")
        })
    }
}
