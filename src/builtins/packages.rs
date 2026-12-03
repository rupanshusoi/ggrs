//! Packages as Lisp sees them: `defpackage`, `in-package`, `intern` and friends.
//!
//! The namespaces themselves are in [`crate::symbol::package`].

use super::*;
use crate::interp::{Interp, LResult, MANY, Prim};
use crate::symbol::package::{self, BASE, Status};
use crate::symbol::syms;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// The id of the package of keywords, which is not a namespace of [`package`].
const KEYWORD: u32 = u32::MAX;

/// A package as a Lisp object.
pub struct PackageObj {
    pub id: u32,
}

thread_local! {
    static OBJECTS: RefCell<HashMap<u32, Val>> = RefCell::new(HashMap::new());
}

/// The one object of a package.
pub fn package_object(id: u32) -> Val {
    OBJECTS.with(|o| o.borrow_mut().entry(id).or_insert_with(|| Val::any(Rc::new(PackageObj { id }), "PACKAGE")).clone())
}

pub fn package_name(id: u32) -> String {
    if id == KEYWORD { "KEYWORD".into() } else { package::name(id) }
}

/// The package a value of `*package*` stands for.
pub fn package_id(v: &Val) -> u32 {
    match v.payload() {
        Some(Payload::Any(rc, _)) => match rc.downcast_ref::<PackageObj>() {
            Some(p) if p.id != KEYWORD => p.id,
            _ => BASE,
        },
        _ => BASE,
    }
}

/// A package designator: a package, or the name of one.
fn find_package(it: &mut Interp, r: Raw) -> LResult<Option<u32>> {
    if let Some(Payload::Any(rc, _)) = payload(r)
        && let Some(p) = rc.downcast_ref::<PackageObj>()
    {
        return Ok(Some(p.id));
    }
    let name = string_designator(it, r)?;
    Ok(if name == "KEYWORD" {
        Some(KEYWORD)
    } else if let Some(id) = package::find(&name) {
        Some(id)
    } else if package::is_base_name(&name) {
        Some(BASE)
    } else {
        None
    })
}

fn package_arg(it: &mut Interp, a: &[Raw], i: usize) -> LResult<u32> {
    match a.get(i) {
        None => Ok(package::current()),
        Some(r) => match find_package(it, *r)? {
            Some(id) => Ok(id),
            None => Err(it.err(
                "PACKAGE-ERROR",
                format!("The name {} does not designate any package.", crate::printer::raw_to_string(*r, true)),
            )),
        },
    }
}

fn status_keyword(status: Status) -> Val {
    Val::keyword(match status {
        Status::Internal => "INTERNAL",
        Status::External => "EXTERNAL",
        Status::Inherited => "INHERITED",
    })
}

/// A package named by a clause of `defpackage`.  One the program has not
/// defined is taken for a package of the implementation: the base.
fn clause_package(it: &mut Interp, designator: &Val) -> LResult<u32> {
    let name = string_designator(it, designator.raw())?;
    Ok(package::find(&name).unwrap_or(BASE))
}

/// `(%defpackage "NAME" (clause...))`: `defpackage` and `uiop:define-package`.
fn p_defpackage(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let name = string_of(it, a[0])?.to_string();
    let id = package::ensure(&name);
    if id == BASE {
        // A package of the implementation: there is nothing to define.
        return Ok(package_object(BASE));
    }
    let clauses = list_to_vec(it, a[1])?;
    let clause = |key: &str| -> Vec<Val> {
        clauses.iter().filter(|c| c.is_cons() && c.car().as_symbol().is_some_and(|s| s.is_keyword() && s.name() == key)).cloned().collect()
    };
    let names = |it: &mut Interp, items: Val| -> LResult<Vec<String>> {
        let mut out = Vec::new();
        for item in items.iter() {
            out.push(string_designator(it, item.raw())?);
        }
        Ok(out)
    };
    for c in clause("NICKNAMES") {
        for nick in names(it, c.cdr())? {
            package::add_nickname(id, &nick);
        }
    }
    for c in clause("LOCAL-NICKNAMES") {
        for pair in c.cdr().iter() {
            let nick = string_designator(it, pair.car().raw())?;
            let target = string_designator(it, pair.cadr().raw())?;
            package::add_local_nickname(id, &nick, &target);
        }
    }
    for c in clause("SHADOW") {
        for n in names(it, c.cdr())? {
            package::shadow(id, &n);
        }
    }
    for key in ["SHADOWING-IMPORT-FROM", "IMPORT-FROM"] {
        for c in clause(key) {
            let from = clause_package(it, &c.cadr())?;
            let from_name = string_designator(it, c.cadr().raw())?;
            for n in names(it, c.cddr())? {
                let symbol = package::intern(from, &n);
                crate::pprint::note_import(it, &from_name, symbol);
                package::import(id, symbol);
            }
        }
    }
    for key in ["USE", "MIX", "USE-REEXPORT", "MIX-REEXPORT"] {
        for c in clause(key) {
            for used in c.cdr().iter() {
                if let Ok(name) = string_designator(it, used.raw()) {
                    crate::pprint::note_package_use(&name);
                }
                let used = clause_package(it, &used)?;
                package::use_package(id, used);
            }
        }
    }
    for c in clause("INTERN") {
        for n in names(it, c.cdr())? {
            package::intern(id, &n);
        }
    }
    for c in clause("EXPORT") {
        for n in names(it, c.cdr())? {
            package::export(id, package::intern(id, &n));
        }
    }
    for key in ["REEXPORT", "USE-REEXPORT", "MIX-REEXPORT"] {
        for c in clause(key) {
            for from in c.cdr().iter() {
                let from = clause_package(it, &from)?;
                for s in package::external_symbols(from) {
                    package::export(id, s);
                }
            }
        }
    }
    Ok(package_object(id))
}

/// `(%in-package "NAME")`
fn p_in_package(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let name = string_of(it, a[0])?.to_string();
    // A package nobody defined is taken for one of the implementation.
    let id = package::find(&name).unwrap_or(BASE);
    if id == BASE {
        crate::pprint::note_in_package(&name);
    }
    let object = package_object(id);
    it.set_symbol_value(syms().package_var, object.clone());
    Ok(object)
}

fn symbols_arg(it: &mut Interp, r: Raw) -> LResult<Vec<Symbol>> {
    let items = if is_cons(r) { list_to_vec(it, r)? } else if r == NIL { Vec::new() } else { vec![v(r)] };
    let mut out = Vec::new();
    for item in items {
        out.push(sym(it, item.raw())?);
    }
    Ok(out)
}

/// The symbol named `name` in the package of an optional argument.
fn intern_in(it: &mut Interp, a: &[Raw], name: &str) -> LResult<(Val, Val)> {
    let id = package_arg(it, a, 1)?;
    if id == KEYWORD {
        return Ok((Val::keyword(name), Val::keyword("EXTERNAL")));
    }
    let status = package::find_symbol(id, name).map(|(_, st)| status_keyword(st)).unwrap_or(Val::NIL);
    Ok((Val::sym(package::intern(id, name)), status))
}

pub static PRIMS: &[Prim] = &[
    prim!("%DEFPACKAGE", 2, 2, p_defpackage),
    prim!("%IN-PACKAGE", 1, 1, p_in_package),
    prim!("FIND-PACKAGE", 1, 1, |it, a| Ok(find_package(it, a[0])?.map(package_object).unwrap_or(Val::NIL))),
    prim!("PACKAGEP", 1, 1, |_, a| ok_bool(v(a[0]).as_any::<PackageObj>().is_some())),
    prim!("PACKAGE-NAME", 1, 1, |it, a| {
        let id = package_arg(it, a, 0)?;
        Ok(Val::string(package_name(id)))
    }),
    prim!("PACKAGE-NICKNAMES", 1, 1, |it, a| {
        let id = package_arg(it, a, 0)?;
        Ok(if id == KEYWORD { Val::NIL } else { Val::list_from(package::nicknames(id).into_iter().map(Val::string)) })
    }),
    prim!("PACKAGE-USE-LIST", 1, 1, |it, a| {
        let id = package_arg(it, a, 0)?;
        Ok(if id == KEYWORD { Val::NIL } else { Val::list_from(package::use_list(id).into_iter().map(package_object)) })
    }),
    prim!("LIST-ALL-PACKAGES", 0, 0, |_, _| {
        Ok(Val::list_from(package::all().into_iter().chain(std::iter::once(KEYWORD)).map(package_object)))
    }),
    prim!("MAKE-PACKAGE", 1, MANY, |it, a| {
        let name = string_designator(it, a[0])?;
        let id = package::ensure(&name);
        if let Some(nicknames) = key_arg(a, 1, Symbol::keyword("NICKNAMES")) {
            for nick in list_to_vec(it, nicknames)? {
                let nick = string_designator(it, nick.raw())?;
                package::add_nickname(id, &nick);
            }
        }
        if let Some(uses) = key_arg(a, 1, Symbol::keyword("USE")) {
            for used in list_to_vec(it, uses)? {
                if used.is_symbol() || used.as_str().is_some() {
                    let name = string_designator(it, used.raw())?;
                    crate::pprint::note_package_use(&name);
                }
                if let Some(used) = find_package(it, used.raw())?
                    && used != KEYWORD
                {
                    package::use_package(id, used);
                }
            }
        }
        Ok(package_object(id))
    }),
    prim!("USE-PACKAGE", 1, 2, |it, a| {
        let id = package_arg(it, a, 1)?;
        let used = if is_cons(a[0]) { list_to_vec(it, a[0])? } else { vec![v(a[0])] };
        for u in used {
            if u.is_symbol() || u.as_str().is_some() {
                let name = string_designator(it, u.raw())?;
                crate::pprint::note_package_use(&name);
            }
            if let Some(u) = find_package(it, u.raw())?
                && u != KEYWORD
                && id != KEYWORD
            {
                package::use_package(id, u);
            }
        }
        Ok(Val::t())
    }),
    prim!("EXPORT", 1, 2, |it, a| {
        let id = package_arg(it, a, 1)?;
        for s in symbols_arg(it, a[0])? {
            if id != KEYWORD {
                package::export(id, s);
            }
        }
        Ok(Val::t())
    }),
    prim!("IMPORT", 1, 2, |it, a| {
        let id = package_arg(it, a, 1)?;
        for s in symbols_arg(it, a[0])? {
            if id != KEYWORD {
                package::import(id, s);
            }
        }
        Ok(Val::t())
    }),
    prim!("SHADOW", 1, 2, |it, a| {
        let id = package_arg(it, a, 1)?;
        let names = if is_cons(a[0]) { list_to_vec(it, a[0])? } else { vec![v(a[0])] };
        for n in names {
            let n = string_designator(it, n.raw())?;
            if id != KEYWORD {
                package::shadow(id, &n);
            }
        }
        Ok(Val::t())
    }),
    prim!("ADD-PACKAGE-LOCAL-NICKNAME", 2, 3, |it, a| {
        let id = package_arg(it, a, 2)?;
        let nick = string_designator(it, a[0])?;
        let target = match v(a[1]).as_any::<PackageObj>() {
            Some(p) => package_name(p.id),
            None => string_designator(it, a[1])?,
        };
        if id != KEYWORD {
            package::add_local_nickname(id, &nick, &target);
        }
        Ok(package_object(id))
    }),
    prim!("INTERN", 1, 2, |it, a| {
        let name = string_of(it, a[0])?.to_string();
        let (symbol, status) = intern_in(it, a, &name)?;
        Ok(it.values2(symbol, status))
    }),
    prim!("FIND-SYMBOL", 1, 2, |it, a| {
        let name = string_of(it, a[0])?.to_string();
        let id = package_arg(it, a, 1)?;
        if id == KEYWORD {
            return Ok(it.values2(Val::keyword(&name), Val::keyword("EXTERNAL")));
        }
        Ok(match package::find_symbol(id, &name) {
            Some((s, status)) => it.values2(Val::sym(s), status_keyword(status)),
            None => it.values2(Val::NIL, Val::NIL),
        })
    }),
    prim!(pure "SYMBOL-PACKAGE", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        Ok(if s.is_keyword() {
            package_object(KEYWORD)
        } else if s.is_interned() {
            package_object(s.package())
        } else {
            Val::NIL
        })
    }),
];

pub fn install(it: &mut Interp) {
    it.defvar("*PACKAGE*", package_object(BASE));
}
