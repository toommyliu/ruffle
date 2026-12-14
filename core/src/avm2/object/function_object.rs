//! Function object impl

use crate::avm2::Error;
use crate::avm2::activation::Activation;
use crate::avm2::error::make_error_1064;
use crate::avm2::function::{BoundMethod, FunctionArgs};
use crate::avm2::method::Method;
use crate::avm2::object::script_object::{ScriptObject, ScriptObjectData};
use crate::avm2::object::{ClassObject, Object, TObject};
use crate::avm2::scope::ScopeChain;
use crate::avm2::value::Value;
use crate::context::UpdateContext;
use crate::string::AvmString;
use core::fmt;
use gc_arena::barrier::unlock;
use gc_arena::{Collect, Gc, GcWeak, Mutation, lock::Lock};
use ruffle_common::utils::HasPrefixField;
use ruffle_macros::istr;

/// An Object which can be called to execute its function code.
#[derive(Collect, Clone, Copy)]
#[collect(no_drop)]
pub struct FunctionObject<'gc>(pub Gc<'gc, FunctionObjectData<'gc>>);

#[derive(Collect, Clone, Copy, Debug)]
#[collect(no_drop)]
pub struct FunctionObjectWeak<'gc>(pub GcWeak<'gc, FunctionObjectData<'gc>>);

impl fmt::Debug for FunctionObject<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FunctionObject")
            .field("ptr", &Gc::as_ptr(self.0))
            .field("name", &self.0.exec.debug_full_name())
            .finish()
    }
}

#[derive(Collect, Clone, HasPrefixField)]
#[collect(no_drop)]
#[repr(C, align(8))]
pub struct FunctionObjectData<'gc> {
    /// Base script object
    base: ScriptObjectData<'gc>,

    /// Executable code
    exec: BoundMethod<'gc>,

    /// Attached prototype (note: not the same thing as base object's proto)
    prototype: Lock<Prototype<'gc>>,
}

#[derive(Collect, Clone, Copy)]
#[collect(no_drop)]
enum Prototype<'gc> {
    Unmade,
    Set(Option<Object<'gc>>),
}

impl<'gc> FunctionObject<'gc> {
    /// Construct a function from an ABC method and the current closure scope.
    ///
    /// The given `receiver`, if supplied, will override any user-specified
    /// `this` parameter.
    ///
    /// It is the caller's responsibility to ensure that the `receiver` passed
    /// to this method is not Value::Null or Value::Undefined.
    pub fn from_method(
        context: &mut UpdateContext<'gc>,
        method: Method<'gc>,
        scope: ScopeChain<'gc>,
        receiver: Option<Value<'gc>>,
        bound_superclass_object: Option<ClassObject<'gc>>,
    ) -> FunctionObject<'gc> {
        let fn_class = context.avm2.classes().function;
        let exec = BoundMethod::from_method(method, scope, receiver, bound_superclass_object);

        FunctionObject(Gc::new(
            context.gc(),
            FunctionObjectData {
                base: ScriptObjectData::new(fn_class),
                exec,
                prototype: Lock::new(Prototype::Unmade),
            },
        ))
    }

    pub fn call(
        self,
        activation: &mut Activation<'_, 'gc>,
        receiver: Value<'gc>,
        arguments: FunctionArgs<'_, 'gc>,
    ) -> Result<Value<'gc>, Error<'gc>> {
        let exec = &self.0.exec;

        exec.exec(receiver, arguments, activation, Some(self))
    }

    pub fn construct(
        self,
        activation: &mut Activation<'_, 'gc>,
        arguments: FunctionArgs<'_, 'gc>,
    ) -> Result<Object<'gc>, Error<'gc>> {
        let method = self.0.exec.as_method();
        if method.bound_class().is_some() {
            // If the Method is class-bound, attempting to construct it throws
            // an error
            return Err(make_error_1064(activation, method));
        }

        let object_class = activation.avm2().classes().object;

        let prototype = if let Some(proto) = self.prototype(activation.context) {
            proto
        } else {
            let proto = object_class.prototype();
            self.set_prototype(Some(proto), activation.gc());
            proto
        };

        let instance = ScriptObject::custom_object(
            activation.gc(),
            object_class.inner_class_definition(),
            Some(prototype),
            object_class.instance_vtable(),
        );

        let result = self.call(activation, instance.into(), arguments)?;

        // If the constructor returns an object, use that instead of the created instance
        // TODO: avmplus returns null here if the constructor returns null
        if let Value::Object(obj) = result {
            Ok(obj)
        } else {
            Ok(instance)
        }
    }

    pub fn prototype(self, context: &mut UpdateContext<'gc>) -> Option<Object<'gc>> {
        if let Prototype::Set(proto) = self.0.prototype.get() {
            return proto;
        }
        let proto = ScriptObject::new_object(context);
        let constructor_prop = istr!(context, "constructor");
        proto.set_dynamic_property(constructor_prop, self.into(), context.gc());
        proto.set_local_property_is_enumerable(context.gc(), constructor_prop, false);
        self.set_prototype(Some(proto), context.gc());
        Some(proto)
    }

    pub fn set_prototype(&self, proto: Option<Object<'gc>>, mc: &Mutation<'gc>) {
        unlock!(Gc::write(mc, self.0), FunctionObjectData, prototype).set(Prototype::Set(proto));
    }

    pub fn executable(&self) -> &BoundMethod<'gc> {
        &self.0.exec
    }
}

impl<'gc> TObject<'gc> for FunctionObject<'gc> {
    fn gc_base(&self) -> Gc<'gc, ScriptObjectData<'gc>> {
        HasPrefixField::as_prefix_gc(self.0)
    }

    fn to_string(&self, mc: &Mutation<'gc>) -> AvmString<'gc> {
        let method = self.0.exec.as_method();
        let method_index = method.abc_method_index();

        AvmString::new_utf8(mc, format!("[object Function-{method_index}]"))
    }
}
