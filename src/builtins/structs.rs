//! `defstruct` instances and a few place setters.

use super::*;
use crate::interp::{Interp, LResult, MANY, Prim};
use std::cell::RefCell;
use std::rc::Rc;

pub struct StructInfo {
    pub name: Symbol,
    pub parent: Option<Rc<StructInfo>>,
    /// Every slot, inherited ones first: a list of `(name default-form)`.
    pub slot_specs: Val,
    pub slots: Vec<Symbol>,
}

impl StructInfo {
    pub fn is_a(&self, name: Symbol) -> bool {
        self.name == name || self.parent.as_ref().is_some_and(|p| p.is_a(name))
    }
}

pub struct StructInstance {
    pub info: Rc<StructInfo>,
    pub slots: RefCell<Vec<Val>>,
}

pub fn instance(r: Raw) -> Option<Rc<StructInstance>> {
    match payload(r) {
        Some(Payload::Any(rc, _)) => rc.clone().downcast::<StructInstance>().ok(),
        _ => None,
    }
}

fn instance_or_err(it: &mut Interp, r: Raw) -> LResult<Rc<StructInstance>> {
    match instance(r) {
        Some(s) => Ok(s),
        None => Err(it.type_error(r, "STRUCTURE-OBJECT")),
    }
}

pub fn slot_value(it: &mut Interp, obj: Raw, name: Symbol) -> LResult<Val> {
    let s = instance_or_err(it, obj)?;
    match s.info.slots.iter().position(|n| *n == name) {
        Some(i) => Ok(s.slots.borrow()[i].clone()),
        None => Err(it.error(format!("The slot {} is missing from the object.", name.name()))),
    }
}

fn p_set_slot_value(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let name = sym(it, a[1])?;
    if let Some(Payload::Cond(c)) = payload(a[0]) {
        let value = crate::stochastic::export_val(v(a[2]));
        let mut slots = c.slots.borrow_mut();
        match slots.iter_mut().find(|(n, _)| *n == name) {
            Some(slot) => slot.1 = value,
            None => slots.push((name, value)),
        }
        return Ok(v(a[2]));
    }
    let s = instance_or_err(it, a[0])?;
    match s.info.slots.iter().position(|n| *n == name) {
        Some(i) => {
            s.slots.borrow_mut()[i] = crate::stochastic::export_val(v(a[2]));
            Ok(v(a[2]))
        }
        None => Err(it.error(format!("The slot {} is missing from the object.", name.name()))),
    }
}

pub static PRIMS: &[Prim] = &[
    prim!("%DEFSTRUCT", 3, 3, |it, a| {
        // name, parent or NIL, list of (slot default)
        let name = sym(it, a[0])?;
        let parent = if a[1] == NIL {
            None
        } else {
            let p = sym(it, a[1])?;
            match it.structs.get(&p) {
                Some(info) => Some(info.clone()),
                None => return Err(it.error(format!("DEFSTRUCT: unknown structure {} in :INCLUDE", p.name()))),
            }
        };
        let _g = crate::stochastic::OutsideAlloc::enter();
        let specs = crate::stochastic::export_val(v(a[2]));
        let slots = specs.iter().filter_map(|s| s.car().as_symbol()).collect();
        it.structs.insert(name, Rc::new(StructInfo { name, parent, slot_specs: specs, slots }));
        Ok(v(a[0]))
    }),
    prim!("%STRUCT-SLOTS", 1, 1, |it, a| {
        let name = sym(it, a[0])?;
        match it.structs.get(&name) {
            Some(info) => Ok(info.slot_specs.clone()),
            None => Err(it.error(format!("{} does not name a structure", name.name()))),
        }
    }),
    prim!("%MAKE-STRUCT", 1, MANY, |it, a| {
        let name = sym(it, a[0])?;
        let Some(info) = it.structs.get(&name).cloned() else {
            return Err(it.error(format!("{} does not name a structure", name.name())));
        };
        let mut slots: Vec<Val> = a[1..].iter().map(|r| crate::stochastic::export_val(v(*r))).collect();
        slots.resize(info.slots.len(), Val::NIL);
        Ok(Val::any(Rc::new(StructInstance { info, slots: RefCell::new(slots) }), name.name()))
    }),
    prim!("%STRUCT-REF", 2, 2, |it, a| {
        let s = instance_or_err(it, a[0])?;
        let i = index(it, a[1])?;
        let slots = s.slots.borrow();
        match slots.get(i) {
            Some(x) => Ok(x.clone()),
            None => Err(it.error("structure slot index out of range")),
        }
    }),
    prim!("%STRUCT-SET", 3, 3, |it, a| {
        let s = instance_or_err(it, a[0])?;
        let i = index(it, a[1])?;
        let value = crate::stochastic::export_val(v(a[2]));
        let mut slots = s.slots.borrow_mut();
        if i >= slots.len() {
            drop(slots);
            return Err(it.error("structure slot index out of range"));
        }
        slots[i] = value;
        Ok(v(a[2]))
    }),
    prim!("%STRUCT-P", 2, 2, |it, a| {
        let name = sym(it, a[1])?;
        ok_bool(instance(a[0]).is_some_and(|s| s.info.is_a(name)))
    }),
    prim!("COPY-STRUCTURE", 1, 1, |it, a| {
        let s = instance_or_err(it, a[0])?;
        let slots = s.slots.borrow().clone();
        Ok(Val::any(Rc::new(StructInstance { info: s.info.clone(), slots: RefCell::new(slots) }), s.info.name.name()))
    }),
    prim!("%SET-SLOT-VALUE", 3, 3, p_set_slot_value),
    prim!("%SET-SYMBOL-PLIST", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        let _g = crate::stochastic::OutsideAlloc::enter();
        let plist = crate::stochastic::export_val(v(a[1]));
        it.cell(s).plist = plist;
        Ok(v(a[1]))
    }),
];
