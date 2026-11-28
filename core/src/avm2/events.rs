//! Core event structure

use crate::avm2::Avm2;
use crate::avm2::activation::Activation;
use crate::avm2::function::FunctionArgs;
use crate::avm2::globals::slots::flash_events_event_dispatcher as slots;
use crate::avm2::object::{EventObject, FunctionObject, FunctionObjectWeak, Object, TObject as _};
use crate::display_object::TDisplayObject;
use crate::string::AvmString;
use crate::tag_utils::SwfMovie;
use fnv::FnvHashMap;
use gc_arena::{Collect, Gc, GcWeak, Mutation};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Which phase of event dispatch is currently occurring.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EventPhase {
    /// The event has yet to be fired on the target and is descending the
    /// ancestors of the event target.
    Capturing = 1,

    /// The event is currently firing on the target.
    AtTarget = 2,

    /// The event has already fired on the target and is ascending the
    /// ancestors of the event target.
    Bubbling = 3,
}

/// How this event is allowed to propagate.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PropagationMode {
    /// Propagate events normally.
    Allow,

    /// Stop capturing or bubbling events.
    Stop,

    /// Stop running event handlers altogether.
    StopImmediate,
}

/// Represents data fields of an event that can be fired on an object that
/// implements `IEventDispatcher`.
#[derive(Clone, Collect)]
#[collect(no_drop)]
pub struct Event<'gc> {
    /// Whether the event "bubbles" - fires on its parents after it
    /// fires on the child.
    bubbles: bool,

    /// Whether the event has a default response that an event handler
    /// can request to not occur.
    cancelable: bool,

    /// Whether the event's default response has been cancelled.
    cancelled: bool,

    /// Whether event propagation has stopped.
    #[collect(require_static)]
    propagation: PropagationMode,

    /// The object currently having its event handlers invoked.
    current_target: Option<Object<'gc>>,

    /// The current event phase.
    #[collect(require_static)]
    event_phase: EventPhase,

    /// The object this event was dispatched on.
    target: Option<Object<'gc>>,

    /// The name of the event being triggered.
    event_type: AvmString<'gc>,
}

impl<'gc> Event<'gc> {
    /// Construct a new event of a given type.
    pub fn new(event_type: AvmString<'gc>) -> Self {
        Event {
            bubbles: false,
            cancelable: false,
            cancelled: false,
            propagation: PropagationMode::Allow,
            current_target: None,
            event_phase: EventPhase::AtTarget,
            target: None,
            event_type,
        }
    }

    pub fn event_type(&self) -> AvmString<'gc> {
        self.event_type
    }

    pub fn set_event_type(&mut self, event_type: AvmString<'gc>) {
        self.event_type = event_type;
    }

    pub fn is_bubbling(&self) -> bool {
        self.bubbles
    }

    pub fn set_bubbles(&mut self, bubbling: bool) {
        self.bubbles = bubbling;
    }

    pub fn is_cancelable(&self) -> bool {
        self.cancelable
    }

    pub fn set_cancelable(&mut self, cancelable: bool) {
        self.cancelable = cancelable;
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    pub fn cancel(&mut self) {
        if self.cancelable {
            self.cancelled = true;
        }
    }

    pub fn is_propagation_stopped(&self) -> bool {
        self.propagation != PropagationMode::Allow
    }

    pub fn stop_propagation(&mut self) {
        if self.propagation != PropagationMode::StopImmediate {
            self.propagation = PropagationMode::Stop;
        }
    }

    pub fn is_propagation_stopped_immediately(&self) -> bool {
        self.propagation == PropagationMode::StopImmediate
    }

    pub fn stop_immediate_propagation(&mut self) {
        self.propagation = PropagationMode::StopImmediate;
    }

    pub fn phase(&self) -> EventPhase {
        self.event_phase
    }

    pub fn set_phase(&mut self, phase: EventPhase) {
        self.event_phase = phase;
    }

    pub fn target(&self) -> Option<Object<'gc>> {
        self.target
    }

    pub fn set_target(&mut self, target: Object<'gc>) {
        self.target = Some(target)
    }

    pub fn current_target(&self) -> Option<Object<'gc>> {
        self.current_target
    }

    pub fn set_current_target(&mut self, current_target: Object<'gc>) {
        self.current_target = Some(current_target)
    }
}

/// A set of handlers organized by event type, priority, and order added.
#[derive(Clone, Collect)]
#[collect(no_drop)]
pub struct DispatchList<'gc>(FnvHashMap<AvmString<'gc>, BTreeMap<i32, Vec<EventHandler<'gc>>>>);

impl<'gc> DispatchList<'gc> {
    /// Construct a new dispatch list.
    pub fn new() -> Self {
        Self(Default::default())
    }

    /// Get all of the event handlers for a given event type, if such a type
    /// exists.
    fn get_event(&self, event: AvmString<'gc>) -> Option<&BTreeMap<i32, Vec<EventHandler<'gc>>>> {
        self.0.get(&event)
    }

    /// Get all of the event handlers for a given event type, for mutation.
    ///
    /// If the event type does not exist, it will be added to the dispatch
    /// list.
    fn get_event_mut(
        &mut self,
        event: AvmString<'gc>,
    ) -> &mut BTreeMap<i32, Vec<EventHandler<'gc>>> {
        self.0.entry(event).or_default()
    }

    /// Get a single priority level of event handlers for a given event type,
    /// for mutation.
    fn get_event_priority_mut(
        &mut self,
        event: AvmString<'gc>,
        priority: i32,
    ) -> &mut Vec<EventHandler<'gc>> {
        self.0
            .entry(event)
            .or_default()
            .entry(priority)
            .or_default()
    }

    /// Add an event handler to this dispatch list.
    ///
    /// This enforces the invariant that an `EventHandler` must not appear at
    /// more than one priority (since we can't enforce that with clever-er data
    /// structure selection). If an event handler already exists, it will not
    /// be added again, and this function will silently fail.
    pub fn add_event_listener(
        &mut self,
        event: AvmString<'gc>,
        priority: i32,
        handler: FunctionObject<'gc>,
        use_capture: bool,
        use_weak_reference: bool,
        registered_by: Option<Arc<SwfMovie>>,
    ) {
        let mut new_handler = EventHandler::new(handler, use_capture, use_weak_reference);
        new_handler.registered_by = registered_by;

        if let Some(event_sheaf) = self.0.get_mut(&event) {
            for set in event_sheaf.values_mut() {
                set.retain(|h| !h.is_dropped());
            }
            for other_set in event_sheaf.values() {
                if other_set.contains(&new_handler) {
                    return;
                }
            }
        }

        self.get_event_priority_mut(event, priority)
            .push(new_handler);
    }

    /// Remove an event handler from this dispatch list.
    ///
    /// Any listener that has the same handler and capture-phase flag will be
    /// removed from any priority in the list.
    pub fn remove_event_listener(
        &mut self,
        event: AvmString<'gc>,
        handler: FunctionObject<'gc>,
        use_capture: bool,
    ) {
        // Equality ignores strength, so this also removes weak listeners.
        let old_handler = EventHandler::new(handler, use_capture, false);

        for set in self.get_event_mut(event).values_mut() {
            if let Some(pos) = set.iter().position(|h| *h == old_handler) {
                set.remove(pos);
            }
        }
    }

    pub fn remove_event_listeners_registered_by(
        &mut self,
        is_registrant: impl Fn(&Arc<SwfMovie>) -> bool,
    ) {
        for set in self.0.values_mut().flat_map(|sheaf| sheaf.values_mut()) {
            set.retain(|handler| !handler.registered_by.as_ref().is_some_and(&is_registrant));
        }
    }

    /// Determine if there are any event listeners in this dispatch list.
    pub fn has_event_listener(&self, event: AvmString<'gc>) -> bool {
        if let Some(event_sheaf) = self.get_event(event) {
            for set in event_sheaf.values() {
                if set.iter().any(|h| !h.is_dropped()) {
                    return true;
                }
            }
        }

        false
    }

    /// Yield the event handlers on this dispatch list for a given event.
    ///
    /// Event handlers will be yielded in the order they are intended to be
    /// executed.
    ///
    /// `use_capture` indicates if you want handlers that execute during the
    /// capture phase, or handlers that execute during the bubble and target
    /// phases.
    pub fn iter_event_handlers<'a>(
        &'a self,
        event: AvmString<'gc>,
        use_capture: bool,
        mc: &'a Mutation<'gc>,
    ) -> impl 'a + Iterator<Item = FunctionObject<'gc>> {
        self.get_event(event)
            .into_iter()
            .flat_map(|sheaf| sheaf.iter().rev())
            .flat_map(|(_p, v)| v.iter())
            .filter(move |eh| eh.use_capture == use_capture)
            .filter_map(move |eh| eh.handler.upgrade(mc))
    }
}

impl Default for DispatchList<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// A single instance of an event handler.
#[derive(Clone, Collect)]
#[collect(no_drop)]
struct EventHandler<'gc> {
    /// The event handler to call.
    handler: Listener<'gc>,

    /// Indicates if this handler should only be called for capturing events
    /// (when `true`), or if it should only be called for bubbling and
    /// at-target events (when `false`).
    use_capture: bool,

    #[collect(require_static)]
    registered_by: Option<Arc<SwfMovie>>,
}

#[derive(Clone, Copy, Collect)]
#[collect(no_drop)]
enum Listener<'gc> {
    Strong(FunctionObject<'gc>),
    Weak(FunctionObjectWeak<'gc>),
}

impl<'gc> Listener<'gc> {
    fn upgrade(self, mc: &Mutation<'gc>) -> Option<FunctionObject<'gc>> {
        match self {
            Listener::Strong(function) => Some(function),
            Listener::Weak(function) => function.0.upgrade(mc).map(FunctionObject),
        }
    }

    fn as_ptr(self) -> *const () {
        match self {
            Listener::Strong(function) => Gc::as_ptr(function.0).cast(),
            Listener::Weak(function) => GcWeak::as_ptr(function.0).cast(),
        }
    }
}

impl<'gc> EventHandler<'gc> {
    fn new(handler: FunctionObject<'gc>, use_capture: bool, use_weak_reference: bool) -> Self {
        let handler = if use_weak_reference {
            Listener::Weak(FunctionObjectWeak(Gc::downgrade(handler.0)))
        } else {
            Listener::Strong(handler)
        };
        Self {
            handler,
            use_capture,
            registered_by: None,
        }
    }

    fn is_dropped(&self) -> bool {
        matches!(self.handler, Listener::Weak(function) if function.0.is_dropped())
    }
}

impl PartialEq for EventHandler<'_> {
    fn eq(&self, rhs: &Self) -> bool {
        // Comparing addresses is safe for weak listeners too: a GcWeak keeps
        // its allocation alive, so a dead function's address isn't reused.
        self.use_capture == rhs.use_capture
            && std::ptr::eq(self.handler.as_ptr(), rhs.handler.as_ptr())
    }
}

impl Eq for EventHandler<'_> {}

impl Hash for EventHandler<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.use_capture.hash(state);
        self.handler.as_ptr().hash(state);
    }
}

/// Retrieve the parent of a given `EventDispatcher`.
///
/// `EventDispatcher` does not provide a generic way for it's subclasses to
/// indicate ancestry. Instead, only specific event targets provide a hierarchy
/// to traverse. If no hierarchy is available, this returns `None`, as if the
/// target had no parent.
pub fn parent_of(target: Object<'_>) -> Option<Object<'_>> {
    if let Some(dobj) = target.as_display_object()
        && let Some(dparent) = dobj.parent()
        && let Some(parent) = dparent.object2()
    {
        return Some(parent.into());
    }

    None
}

/// Whether an event of `event_type` dispatched on `this` would find a listener in any phase: on
/// `this`, or on an ancestor of its target.
pub fn has_listener_in_ancestry<'gc>(this: Object<'gc>, event_type: AvmString<'gc>) -> bool {
    let listens = |dispatcher: Object<'gc>| {
        dispatcher
            .get_slot(slots::DISPATCH_LIST)
            .as_object()
            .and_then(|list| {
                list.as_dispatch()
                    .map(|list| list.has_event_listener(event_type))
            })
            .unwrap_or(false)
    };

    if listens(this) {
        return true;
    }

    let target = this.get_slot(slots::TARGET).as_object().unwrap_or(this);
    let mut parent = target.as_display_object().and_then(|dobj| dobj.parent());
    while let Some(parent_dobj) = parent {
        if parent_dobj
            .object2()
            .is_some_and(|parent_obj| listens(parent_obj.into()))
        {
            return true;
        }
        parent = parent_dobj.parent();
    }

    false
}

/// Call all of the event handlers on a given target.
///
/// The `target` is the current target of the `event`. `event` must be a valid
/// `EventObject`, or this function will panic. You must have already set the
/// event's phase to match what targets you are dispatching to, or you will
/// call the wrong handlers.
fn dispatch_event_to_target<'gc>(
    activation: &mut Activation<'_, 'gc>,
    dispatcher: Object<'gc>,
    real_target: Object<'gc>,
    current_target: Object<'gc>,
    event: EventObject<'gc>,
    simulate_dispatch: bool,
) {
    avm_debug!(
        activation.context.avm2,
        "Event dispatch: {} to {current_target:?}",
        event.event().event_type(),
    );

    let dispatch_list = dispatcher.get_slot(slots::DISPATCH_LIST).as_object();

    if dispatch_list.is_none() {
        // Objects with no dispatch list act as if they had an empty one
        return;
    }

    let dispatch_list = dispatch_list.unwrap();

    let mut evtmut = event.event_mut(activation.gc());
    let name = evtmut.event_type();
    let use_capture = evtmut.phase() == EventPhase::Capturing;

    let handlers: Vec<FunctionObject<'gc>> = dispatch_list
        .as_dispatch()
        .expect("Internal dispatch list is missing during dispatch!")
        .iter_event_handlers(name, use_capture, activation.gc())
        .collect();

    if !handlers.is_empty() {
        evtmut.set_target(real_target);
        evtmut.set_current_target(current_target);
    }

    drop(evtmut);

    if simulate_dispatch {
        return;
    }

    for handler in handlers.iter() {
        if event.event().is_propagation_stopped_immediately() {
            break;
        }

        let global = activation.context.avm2.toplevel_global_object().unwrap();

        let args = &[event.into()];
        let result = handler.call(activation, global.into(), FunctionArgs::from_slice(args));
        if let Err(err) = result {
            let event_name = event.event().event_type();

            Avm2::uncaught_error(
                activation,
                Some(handler.executable().as_method().owner_movie()),
                err,
                &format!("Error dispatching event \"{}\"", event_name),
            );
        }
    }
}

pub fn dispatch_event<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Object<'gc>,
    event: EventObject<'gc>,
    simulate_dispatch: bool,
) -> bool {
    let target = this.get_slot(slots::TARGET).as_object().unwrap_or(this);

    let mut ancestor_list = SmallVec::<[Object<'gc>; 16]>::new();
    // Edge case - during button construction, we fire bubbling events for objects
    // that are in the hierarchy (and have `DisplayObject.stage` return the actual stage),
    // but do not yet have their *parent* object constructed. As a result, we walk through
    // the parent DisplayObject hierarchy, only adding ancestors that have objects constructed.
    let mut parent = target.as_display_object().and_then(|dobj| dobj.parent());
    while let Some(parent_dobj) = parent {
        if let Some(parent_obj) = parent_dobj.object2() {
            ancestor_list.push(parent_obj.into());
        }
        parent = parent_dobj.parent();
    }

    dispatch_event_through(
        activation,
        this,
        target,
        &ancestor_list,
        event,
        simulate_dispatch,
    )
}

/// `ancestor_list` runs from the nearest ancestor to the farthest.
pub fn dispatch_event_through<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Object<'gc>,
    target: Object<'gc>,
    ancestor_list: &[Object<'gc>],
    event: EventObject<'gc>,
    simulate_dispatch: bool,
) -> bool {
    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::Capturing);

    for ancestor in ancestor_list.iter().rev() {
        if event.event().is_propagation_stopped() {
            break;
        }

        dispatch_event_to_target(
            activation,
            *ancestor,
            target,
            *ancestor,
            event,
            simulate_dispatch,
        );
    }

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::AtTarget);

    if !event.event().is_propagation_stopped() {
        dispatch_event_to_target(activation, this, target, target, event, simulate_dispatch);
    }

    event
        .event_mut(activation.context.gc_context)
        .set_phase(EventPhase::Bubbling);

    if event.event().is_bubbling() {
        for ancestor in ancestor_list.iter() {
            if event.event().is_propagation_stopped() {
                break;
            }

            dispatch_event_to_target(
                activation,
                *ancestor,
                target,
                *ancestor,
                event,
                simulate_dispatch,
            );
        }
    }

    // If the target is set, the event was handled
    event.event().target.is_some()
}

/// Like `dispatch_event`, but does not run the Capturing and Bubbling phases,
/// and dispatches the event regardless of whether propagation has been stopped.
/// This matches FP's event broadcasting logic.
pub fn broadcast_event<'gc>(
    activation: &mut Activation<'_, 'gc>,
    this: Object<'gc>,
    event: EventObject<'gc>,
) {
    let target = this.get_slot(slots::TARGET).as_object().unwrap_or(this);

    event
        .event_mut(activation.gc())
        .set_phase(EventPhase::AtTarget);

    dispatch_event_to_target(activation, this, target, target, event, false);
}
