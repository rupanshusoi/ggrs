//! Built-in functions: the subset of Common Lisp (plus the Alexandria and
//! Serapeum helpers the original leans on) that scripts for this library use.

use crate::interp::{Interp, LResult, MANY, Prim};
use crate::number::Num;
use crate::symbol::Symbol;
use crate::value::*;

pub mod control;
pub mod format;
pub mod io;
pub mod lists;
pub mod numbers;
pub mod packages;
pub mod strings;
pub mod structs;

macro_rules! prim {
    ($name:expr, $min:expr, $max:expr, $f:expr) => {
        crate::interp::Prim { name: $name, min: $min, max: $max, func: $f, flags: 0 }
    };
    (pure $name:expr, $min:expr, $max:expr, $f:expr) => {
        crate::interp::Prim { name: $name, min: $min, max: $max, func: $f, flags: crate::interp::PURE }
    };
}
pub(crate) use prim;

#[inline(always)]
pub fn v(r: Raw) -> Val {
    Val::from_borrowed(r)
}

#[inline(always)]
pub fn ok_bool(b: bool) -> LResult<Val> {
    Ok(Val::bool(b))
}

pub fn fix(it: &mut Interp, r: Raw) -> LResult<i64> {
    if is_fixnum(r) { Ok(fixnum_value(r)) } else { Err(it.type_error(r, "FIXNUM")) }
}

pub fn index(it: &mut Interp, r: Raw) -> LResult<usize> {
    if is_fixnum(r) && fixnum_value(r) >= 0 { Ok(fixnum_value(r) as usize) } else { Err(it.type_error(r, "(INTEGER 0)")) }
}

pub fn sym(it: &mut Interp, r: Raw) -> LResult<Symbol> {
    if is_symbol(r) { Ok(raw_symbol(r)) } else { Err(it.type_error(r, "SYMBOL")) }
}

pub fn num(it: &mut Interp, r: Raw) -> LResult<Num> {
    match raw_to_num(r) {
        Some(n) => Ok(n),
        None => Err(it.type_error(r, "NUMBER")),
    }
}

pub fn string_of<'a>(it: &mut Interp, r: Raw) -> LResult<&'a str> {
    match payload(r) {
        Some(Payload::Str(s)) => Ok(s.as_str()),
        _ => Err(it.type_error(r, "STRING")),
    }
}

/// A string designator: a string, a symbol (its name) or a character.
pub fn string_designator(it: &mut Interp, r: Raw) -> LResult<String> {
    if is_symbol(r) {
        return Ok(raw_symbol(r).name().to_string());
    }
    if is_char(r) {
        return Ok(char_value(r).to_string());
    }
    Ok(string_of(it, r)?.to_string())
}

pub fn list_to_vec(it: &mut Interp, r: Raw) -> LResult<Vec<Val>> {
    let mut out = Vec::new();
    let mut cur = r;
    while is_cons(cur) {
        out.push(v(raw_car(cur)));
        cur = raw_cdr(cur);
    }
    if cur != NIL {
        return Err(it.type_error(r, "LIST"));
    }
    Ok(out)
}

/// The elements of a list, vector or string.
pub fn seq_to_vec(it: &mut Interp, r: Raw) -> LResult<Vec<Val>> {
    match payload(r) {
        Some(Payload::Vector(items)) => Ok(items.borrow().clone()),
        Some(Payload::Str(s)) => Ok(s.chars().map(Val::char).collect()),
        _ => {
            if r == NIL || is_cons(r) {
                list_to_vec(it, r)
            } else {
                Err(it.type_error(r, "SEQUENCE"))
            }
        }
    }
}

/// Build a sequence of the same kind as `like` from `items`.
pub fn seq_like(like: Raw, items: Vec<Val>) -> Val {
    match payload(like) {
        Some(Payload::Vector(_)) => Val::vector(items),
        Some(Payload::Str(_)) => Val::string(items.iter().filter_map(|c| c.as_char()).collect::<String>()),
        _ => Val::list(&items),
    }
}

/// Find keyword `name` in the plist that starts at `args[start]`.
pub fn key_arg(args: &[Raw], start: usize, name: Symbol) -> Option<Raw> {
    let want = symbol_raw(name);
    let mut i = start;
    while i + 1 < args.len() {
        if args[i] == want {
            return Some(args[i + 1]);
        }
        i += 2;
    }
    None
}

macro_rules! keywords {
    ($($field:ident = $name:expr),* $(,)?) => {
        pub struct Kws { $(pub $field: Symbol),* }
        pub fn kws() -> &'static Kws {
            static K: std::sync::OnceLock<Kws> = std::sync::OnceLock::new();
            K.get_or_init(|| Kws { $($field: Symbol::keyword($name)),* })
        }
    };
}

keywords! {
    test = "TEST", test_not = "TEST-NOT", key = "KEY", start = "START", end = "END", from_end = "FROM-END",
    count = "COUNT", initial_value = "INITIAL-VALUE", initial_element = "INITIAL-ELEMENT",
    initial_contents = "INITIAL-CONTENTS", size = "SIZE", stream = "STREAM", element_type = "ELEMENT-TYPE",
    adjustable = "ADJUSTABLE", fill_pointer = "FILL-POINTER", junk_allowed = "JUNK-ALLOWED", radix = "RADIX",
    start1 = "START1", end1 = "END1", start2 = "START2", end2 = "END2", format_control = "FORMAT-CONTROL",
    format_arguments = "FORMAT-ARGUMENTS", datum = "DATUM", expected_type = "EXPECTED-TYPE", name = "NAME",
    escape = "ESCAPE", pretty = "PRETTY", base = "BASE", readably = "READABLY",
}

/// The `:test` and `:key` arguments of the sequence functions.
pub struct TestKey {
    test: Option<Val>,
    negate: bool,
    key: Option<Val>,
    builtin: u8,
}

impl TestKey {
    pub fn parse(args: &[Raw], start: usize) -> TestKey {
        let k = kws();
        let mut negate = false;
        let mut test = key_arg(args, start, k.test).map(v);
        if test.is_none()
            && let Some(t) = key_arg(args, start, k.test_not)
        {
            test = Some(v(t));
            negate = true;
        }
        let key = key_arg(args, start, k.key).map(v).filter(|x| x.truthy());
        let mut tk = TestKey { test, negate, key, builtin: 1 };
        tk.classify();
        tk
    }
    pub fn eql() -> TestKey {
        TestKey { test: None, negate: false, key: None, builtin: 1 }
    }
    pub fn with_test(test: Val) -> TestKey {
        let mut tk = TestKey { test: Some(test), negate: false, key: None, builtin: 0 };
        tk.classify();
        tk
    }
    fn classify(&mut self) {
        self.builtin = match &self.test {
            None => 1,
            Some(f) => {
                let name = match f.payload() {
                    Some(Payload::Prim(p)) => p.name,
                    _ => match f.as_symbol() {
                        Some(s) => s.name(),
                        None => "",
                    },
                };
                match name {
                    "EQ" => 0,
                    "EQL" => 1,
                    "EQUAL" => 2,
                    _ => 255,
                }
            }
        };
    }
    #[inline]
    pub fn key(&self, it: &mut Interp, item: &Val) -> LResult<Val> {
        match &self.key {
            Some(f) => it.funcall1(f, item),
            None => Ok(item.clone()),
        }
    }
    /// Apply the test to two values (the key has already been applied).
    #[inline]
    pub fn test(&self, it: &mut Interp, a: &Val, b: &Val) -> LResult<bool> {
        let r = match self.builtin {
            0 => a == b,
            1 => a.eql(b),
            2 => a.equal(b),
            _ => it.apply(self.test.as_ref().unwrap(), &[a.clone(), b.clone()])?.truthy(),
        };
        Ok(r != self.negate)
    }
    /// Does `item` match `elt` (applying the key to `elt`)?
    #[inline]
    pub fn matches(&self, it: &mut Interp, item: &Val, elt: &Val) -> LResult<bool> {
        let k = self.key(it, elt)?;
        self.test(it, item, &k)
    }
}

/// `:start`/`:end` bounds for a sequence of length `len`.
pub fn bounds(it: &mut Interp, args: &[Raw], start: usize, len: usize) -> LResult<(usize, usize)> {
    let k = kws();
    let s = match key_arg(args, start, k.start) {
        Some(r) if r != NIL => index(it, r)?,
        _ => 0,
    };
    let e = match key_arg(args, start, k.end) {
        Some(r) if r != NIL => index(it, r)?,
        _ => len,
    };
    if s > e || e > len {
        return Err(it.error(format!("The bounding indices {} and {} are bad for a sequence of length {}.", s, e, len)));
    }
    Ok((s, e))
}

pub fn install(it: &mut Interp) {
    let tables: &[&'static [Prim]] = &[
        lists::PRIMS,
        numbers::PRIMS,
        strings::PRIMS,
        packages::PRIMS,
        control::PRIMS,
        io::PRIMS,
        structs::PRIMS,
        crate::stochastic::PRIMS,
        crate::eqsat::PRIMS,
    ];
    for table in tables {
        for p in table.iter() {
            debug_assert!(p.max == MANY || p.min <= p.max, "{}", p.name);
            let s = Symbol::intern(p.name);
            it.cell(s).function = Val::new_obj(Payload::Prim(p));
        }
    }
    control::install_conditions(it);
    io::install_streams(it);
    it.defconstant("MOST-POSITIVE-FIXNUM", Val::fixnum(MOST_POSITIVE_FIXNUM));
    it.defconstant("MOST-NEGATIVE-FIXNUM", Val::fixnum(MOST_NEGATIVE_FIXNUM));
    it.defconstant("PI", Val::double(std::f64::consts::PI));
    it.defconstant("INTERNAL-TIME-UNITS-PER-SECOND", Val::fixnum(1_000_000));
    it.defconstant("MOST-POSITIVE-SINGLE-FLOAT", Val::single(f32::MAX));
    it.defconstant("MOST-POSITIVE-DOUBLE-FLOAT", Val::double(f64::MAX));
    it.defconstant("SINGLE-FLOAT-EPSILON", Val::single(5.960_465e-8));
    it.defconstant("LAMBDA-LIST-KEYWORDS", crate::reader::read_one("(&allow-other-keys &aux &body &environment &key &optional &rest &whole)").unwrap());
    packages::install(it);
    it.defvar("*PRINT-PRETTY*", Val::t());
    it.defvar("*PRINT-ESCAPE*", Val::t());
    it.defvar("*PRINT-READABLY*", Val::NIL);
    it.defvar("*PRINT-RIGHT-MARGIN*", Val::NIL);
    it.defvar("*PRINT-MISER-WIDTH*", Val::NIL);
    it.defvar("*PRINT-LENGTH*", Val::NIL);
    it.defvar("*PRINT-LEVEL*", Val::NIL);
    it.defvar("*PRINT-CIRCLE*", Val::NIL);
    it.defvar("*PRINT-BASE*", Val::fixnum(10));
    it.defvar("*READ-BASE*", Val::fixnum(10));
    it.defvar("*READ-DEFAULT-FLOAT-FORMAT*", Val::intern("SINGLE-FLOAT"));
    it.defvar("*GENSYM-COUNTER*", Val::fixnum(0));
    it.defvar("*FEATURES*", crate::reader::read_one("(:ggs-rust :rust-ggs :x86-64 :64-bit :common-lisp :ansi-cl)").unwrap());
    it.defvar("*LOAD-TRUENAME*", Val::NIL);
    it.defvar("*LOAD-PATHNAME*", Val::NIL);
    it.defvar("*DEFAULT-PATHNAME-DEFAULTS*", Val::string(""));
    it.defvar("*POSIX-ARGV*", Val::NIL);
    numbers::install_random(it);
    crate::stochastic::install(it);
    crate::eqsat::install(it);
    crate::macros::install(it);
    if let Err(u) = it.eval_str(include_str!("../prelude.lisp")) {
        let msg = it.describe_unwind(u);
        panic!("error in the prelude: {msg}");
    }
    if let Err(u) = it.eval_str(include_str!("../ggs.lisp")) {
        let msg = it.describe_unwind(u);
        panic!("error in the ggs prelude: {msg}");
    }
    if let Err(u) = it.eval_str(include_str!("../eqsat.lisp")) {
        let msg = it.describe_unwind(u);
        panic!("error in the eqsat prelude: {msg}");
    }
    it.booted = true;
}
