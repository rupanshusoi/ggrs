//! Bodies of analysis clauses and guards without the interpreter.
//!
//! The original compiles the "make" function of an analysis to machine code,
//! so the body of a clause such as `(+ (cost ?x) (cost ?y) 1)` costs a few
//! instructions there.  Most of what the interpreter does for such a body is
//! overhead of the general case: a frame on its stack, a call through a
//! function object for every analysis datum, arguments passed on the stack to
//! `+`.  A body made only of the constructs below is therefore translated to
//! a tree that is evaluated here, with the data of other analyses read
//! straight from the eclass and arithmetic on fixnums done in place.
//! Everything else stays a function of the interpreter, and whatever is not a
//! fixnum, or is in any way unusual, is handed to the very primitive the
//! interpreter would call, so the two agree on values and on errors.

use super::analysis::the_error;
use super::graph::*;
use super::pattern::{self, Binding};
use crate::interp::{Interp, LResult, Prim};
use crate::ir::Ir;
use crate::symbol::{Symbol, syms};
use crate::types::{TypeSpec, typep};
use crate::value::*;
use std::cell::Cell;
use std::rc::Rc;

/// What `(get-analysis-data name enode)` reads: an analysis, and the type its
/// data had when the code using it was compiled.
pub struct AccessorInfo {
    pub name: Val,
    ty: TypeSpec,
    ty_form: Val,
    unchecked: bool,
    /// Where the analysis was in the e-graph it was last read from.
    hint: Cell<u32>,
}

impl AccessorInfo {
    pub fn new(name: Val, ty: TypeSpec, ty_form: Val) -> AccessorInfo {
        let unchecked = matches!(ty, TypeSpec::T);
        AccessorInfo { name, ty, ty_form, unchecked, hint: Cell::new(0) }
    }

    /// The datum of the eclass of `enode`, checked against the type.
    #[inline]
    pub fn read(&self, it: &mut Interp, enode: Raw) -> LResult<Val> {
        unsafe {
            if let Some(e) = enode_ptr(enode)
                && let Some(g) = graph_ptr(it.cell(syms().egraph_var).value.raw())
                && Enode::gid(e) == (*g).id
            {
                let analyses = &(*g).analyses;
                let mut i = self.hint.get() as usize;
                if !(i < analyses.len() && analyses[i].name.raw() == self.name.raw()) {
                    match analyses.iter().position(|a| a.name.raw() == self.name.raw()) {
                        Some(j) => {
                            self.hint.set(j as u32);
                            i = j;
                        }
                        None => return self.read_slow(it, enode),
                    }
                }
                let datum = *ClassInfo::data((*find(e)).core.info).add(i);
                if self.unchecked || typep(it, datum, &self.ty)? {
                    return Ok(Val::from_borrowed(datum));
                }
                return Err(the_error(it, datum, &self.ty, &self.ty_form));
            }
        }
        self.read_slow(it, enode)
    }

    /// The general case, which also signals the errors.
    #[cold]
    #[inline(never)]
    fn read_slow(&self, it: &mut Interp, enode: Raw) -> LResult<Val> {
        let v = super::analysis::enode_analysis_data(it, self.name.raw(), enode)?;
        if self.unchecked || typep(it, v.raw(), &self.ty)? {
            return Ok(v);
        }
        Err(the_error(it, v.raw(), &self.ty, &self.ty_form))
    }
}

/// `(%analysis-data INFO ENODE)`: what `get-analysis-data` expands to.
pub fn p_analysis_data(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    match payload(a[0]) {
        Some(Payload::Any(rc, _)) => match rc.downcast_ref::<AccessorInfo>() {
            Some(info) => info.read(it, a[1]),
            None => Err(it.type_error(a[0], "ANALYSIS-ACCESSOR")),
        },
        _ => Err(it.type_error(a[0], "ANALYSIS-ACCESSOR")),
    }
}

pub const ANALYSIS_DATA: &str = "%ANALYSIS-DATA";

// ----- functions of two arguments

/// A function called with two arguments, such as the merge function of an analysis.
pub enum Fn2 {
    Min(&'static Prim),
    Max(&'static Prim),
    Prim(&'static Prim),
    Other,
}

impl Fn2 {
    pub fn of(f: &Val) -> Fn2 {
        match f.payload() {
            Some(Payload::Prim(p)) => {
                let p: &'static Prim = p;
                if !(p.min <= 2 && p.max >= 2) {
                    return Fn2::Other;
                }
                match p.name {
                    "MIN" => Fn2::Min(p),
                    "MAX" => Fn2::Max(p),
                    _ => Fn2::Prim(p),
                }
            }
            _ => Fn2::Other,
        }
    }

    /// `(funcall f a b)`, where `f` is the function this was made of.
    #[inline(always)]
    pub fn call(&self, it: &mut Interp, f: &Val, a: Raw, b: Raw) -> LResult<Val> {
        match self {
            Fn2::Min(p) => {
                if is_fixnum(a) && is_fixnum(b) {
                    return Ok(Val::from_borrowed(if (b as i64) < (a as i64) { b } else { a }));
                }
                call_prim(it, p, &[a, b])
            }
            Fn2::Max(p) => {
                if is_fixnum(a) && is_fixnum(b) {
                    return Ok(Val::from_borrowed(if (b as i64) > (a as i64) { b } else { a }));
                }
                call_prim(it, p, &[a, b])
            }
            Fn2::Prim(p) => call_prim(it, p, &[a, b]),
            Fn2::Other => it.apply_raw(f.raw(), &[a, b]),
        }
    }
}

#[inline(always)]
fn call_prim(it: &mut Interp, p: &'static Prim, args: &[Raw]) -> LResult<Val> {
    let r = (p.func)(it, args);
    it.mv_set = false;
    r
}

// ----- bodies

const MAX_SLOTS: usize = 16;
const MAX_ARGS: usize = 8;

#[derive(Clone, Copy)]
enum FixOp {
    Add,
    Sub,
    Mul,
    Lt,
    Gt,
    Le,
    Ge,
    NumEq,
    Min,
    Max,
}

enum Fx {
    Const(Val),
    Local(u32),
    Global(Symbol),
    /// Store in a variable; a binding gives NIL, an assignment the value.
    Set(u32, Box<Fx>, bool),
    If(Box<Fx>, Box<Fx>, Box<Fx>),
    Progn(Box<[Fx]>),
    Data(Rc<AccessorInfo>, Box<Fx>),
    /// A numeric primitive of two arguments, done in place on fixnums.
    Fix2(FixOp, &'static Prim, Box<Fx>, Box<Fx>),
    Not(Box<Fx>),
    Eq(Box<Fx>, Box<Fx>),
    Prim(&'static Prim, Box<[Fx]>),
    Call(Symbol, Box<[Fx]>),
    Funcall(Box<Fx>, Box<[Fx]>),
    Function(Symbol),
}

fn translate_all(irs: &[Ir]) -> Option<Box<[Fx]>> {
    irs.iter().map(translate).collect::<Option<Vec<Fx>>>().map(Vec::into_boxed_slice)
}

fn fold(op: FixOp, p: &'static Prim, args: Box<[Fx]>) -> Fx {
    let mut args = args.into_vec().into_iter();
    let mut acc = args.next().expect("at least two arguments");
    for x in args {
        acc = Fx::Fix2(op, p, Box::new(acc), Box::new(x));
    }
    acc
}

fn translate(ir: &Ir) -> Option<Fx> {
    Some(match ir {
        Ir::Const(v) => Fx::Const(v.clone()),
        Ir::Local(var) if !var.boxed() => Fx::Local(var.slot),
        Ir::Global(s) => Fx::Global(*s),
        Ir::Bind(var, x) if !var.boxed() => Fx::Set(var.slot, Box::new(translate(x)?), false),
        Ir::SetLocal(var, x) if !var.boxed() => Fx::Set(var.slot, Box::new(translate(x)?), true),
        Ir::If(c, a, b) => Fx::If(Box::new(translate(c)?), Box::new(translate(a)?), Box::new(translate(b)?)),
        Ir::Progn(xs) => Fx::Progn(translate_all(xs)?),
        Ir::The(_, x) => translate(x)?,
        Ir::CallPrim(p, args) => {
            let p: &'static Prim = p;
            if p.name == ANALYSIS_DATA
                && let [Ir::Const(info), enode] = &args[..]
                && let Some(info) = info.as_any::<AccessorInfo>()
            {
                return Some(Fx::Data(info, Box::new(translate(enode)?)));
            }
            if args.len() > MAX_ARGS {
                return None;
            }
            let args = translate_all(args)?;
            // The primitives of several arguments work from the left, two at a time.
            let op = match (p.name, args.len()) {
                ("+", 2..) => Some(FixOp::Add),
                ("*", 2..) => Some(FixOp::Mul),
                ("-", 2..) => Some(FixOp::Sub),
                ("<", 2) => Some(FixOp::Lt),
                (">", 2) => Some(FixOp::Gt),
                ("<=", 2) => Some(FixOp::Le),
                (">=", 2) => Some(FixOp::Ge),
                ("=", 2) => Some(FixOp::NumEq),
                ("MIN", 2) => Some(FixOp::Min),
                ("MAX", 2) => Some(FixOp::Max),
                _ => None,
            };
            match (op, p.name, args.len()) {
                (Some(op), _, _) => fold(op, p, args),
                (None, "NOT" | "NULL", 1) => Fx::Not(Box::new(args.into_vec().remove(0))),
                (None, "EQ", 2) => {
                    let mut args = args.into_vec();
                    let b = args.pop()?;
                    let a = args.pop()?;
                    Fx::Eq(Box::new(a), Box::new(b))
                }
                _ => Fx::Prim(p, args),
            }
        }
        Ir::CallGlobal(s, args) if args.len() <= MAX_ARGS => Fx::Call(*s, translate_all(args)?),
        Ir::Funcall(f, args) if args.len() <= MAX_ARGS => Fx::Funcall(Box::new(translate(f)?), translate_all(args)?),
        Ir::Function(s) => Fx::Function(*s),
        _ => return None,
    })
}

/// The variables of a body: owned references.
struct Frame {
    slots: [Raw; MAX_SLOTS],
    n: usize,
}

impl Drop for Frame {
    #[inline(always)]
    fn drop(&mut self) {
        for r in &self.slots[..self.n] {
            raw_dec(*r);
        }
    }
}

/// The arguments of a call: owned references.
struct Args {
    raws: [Raw; MAX_ARGS],
    n: usize,
}

impl Drop for Args {
    #[inline(always)]
    fn drop(&mut self) {
        for r in &self.raws[..self.n] {
            raw_dec(*r);
        }
    }
}

fn eval_args(args: &[Fx], it: &mut Interp, fr: &mut Frame) -> LResult<Args> {
    let mut out = Args { raws: [NIL; MAX_ARGS], n: 0 };
    for a in args {
        let v = eval(a, it, fr)?;
        out.raws[out.n] = v.into_raw();
        out.n += 1;
    }
    Ok(out)
}

fn eval(fx: &Fx, it: &mut Interp, fr: &mut Frame) -> LResult<Val> {
    match fx {
        Fx::Const(v) => Ok(v.clone()),
        Fx::Local(i) => Ok(Val::from_borrowed(fr.slots[*i as usize])),
        Fx::Global(s) => {
            let v = &it.cell(*s).value;
            if v.is_unbound() {
                return Err(it.err("UNBOUND-VARIABLE", format!("The variable {} is unbound.", s.name())));
            }
            Ok(v.clone())
        }
        Fx::Set(i, x, wanted) => {
            let v = eval(x, it, fr)?;
            let result = if *wanted { v.clone() } else { Val::NIL };
            let old = std::mem::replace(&mut fr.slots[*i as usize], v.into_raw());
            raw_dec(old);
            Ok(result)
        }
        Fx::If(c, a, b) => {
            if eval(c, it, fr)?.truthy() {
                eval(a, it, fr)
            } else {
                eval(b, it, fr)
            }
        }
        Fx::Progn(xs) => {
            let Some((last, init)) = xs.split_last() else {
                return Ok(Val::NIL);
            };
            for x in init {
                eval(x, it, fr)?;
            }
            eval(last, it, fr)
        }
        Fx::Data(info, x) => {
            let e = eval(x, it, fr)?;
            info.read(it, e.raw())
        }
        Fx::Fix2(op, p, a, b) => {
            let x = eval(a, it, fr)?;
            let y = eval(b, it, fr)?;
            let (xr, yr) = (x.raw(), y.raw());
            if is_fixnum(xr) && is_fixnum(yr) {
                let (m, n) = (fixnum_value(xr), fixnum_value(yr));
                match op {
                    FixOp::Add => {
                        if fits_fixnum(m + n) {
                            return Ok(Val::fixnum(m + n));
                        }
                    }
                    FixOp::Sub => {
                        if fits_fixnum(m - n) {
                            return Ok(Val::fixnum(m - n));
                        }
                    }
                    FixOp::Mul => {
                        if let Some(k) = m.checked_mul(n)
                            && fits_fixnum(k)
                        {
                            return Ok(Val::fixnum(k));
                        }
                    }
                    FixOp::Lt => return Ok(Val::bool(m < n)),
                    FixOp::Gt => return Ok(Val::bool(m > n)),
                    FixOp::Le => return Ok(Val::bool(m <= n)),
                    FixOp::Ge => return Ok(Val::bool(m >= n)),
                    FixOp::NumEq => return Ok(Val::bool(m == n)),
                    FixOp::Min => return Ok(if n < m { y } else { x }),
                    FixOp::Max => return Ok(if n > m { y } else { x }),
                }
            }
            call_prim(it, p, &[xr, yr])
        }
        Fx::Not(x) => Ok(Val::bool(!eval(x, it, fr)?.truthy())),
        Fx::Eq(a, b) => {
            let x = eval(a, it, fr)?;
            let y = eval(b, it, fr)?;
            Ok(Val::bool(x.raw() == y.raw()))
        }
        Fx::Prim(p, args) => {
            let args = eval_args(args, it, fr)?;
            call_prim(it, p, &args.raws[..args.n])
        }
        Fx::Call(s, args) => {
            let args = eval_args(args, it, fr)?;
            let f = it.cell(*s).function.clone();
            if f.is_unbound() {
                return Err(it.err("UNDEFINED-FUNCTION", format!("The function {} is undefined.", s.name())));
            }
            it.apply_raw(f.raw(), &args.raws[..args.n])
        }
        Fx::Funcall(f, args) => {
            let f = eval(f, it, fr)?;
            let args = eval_args(args, it, fr)?;
            it.apply_raw(f.raw(), &args.raws[..args.n])
        }
        Fx::Function(s) => it.function_value(*s),
    }
}

/// A body that runs without the interpreter.
pub struct FastBody {
    fx: Fx,
    nslots: usize,
    nparams: usize,
}

impl FastBody {
    /// The body of a function made by [`body_closure`](super::body_closure),
    /// if all of it is within reach.
    pub fn of(closure: &Val) -> Option<FastBody> {
        let Some(Payload::Closure(c)) = closure.payload() else {
            return None;
        };
        let def = &c.def;
        let nslots = def.nslots as usize;
        let simple = def.is_simple()
            && def.captures.is_empty()
            && nslots <= MAX_SLOTS
            && def.required.iter().enumerate().all(|(i, v)| v.slot as usize == i && !v.boxed());
        if !simple {
            return None;
        }
        Some(FastBody { fx: translate(&def.body)?, nslots, nparams: def.required.len() })
    }

    /// Run the body with the variables of its pattern.
    ///
    /// # Safety
    /// `regs` holds the registers the bindings refer to.
    #[inline]
    pub unsafe fn run(&self, it: &mut Interp, params: &[Binding], regs: *const u64) -> LResult<Val> {
        debug_assert!(params.len() == self.nparams);
        let mut fr = Frame { slots: [NIL; MAX_SLOTS], n: self.nslots };
        for (slot, b) in fr.slots.iter_mut().zip(params) {
            *slot = match b {
                Binding::Enode(r) | Binding::Value(r) => {
                    let raw = unsafe { *regs.add(*r as usize) };
                    raw_inc(raw);
                    raw
                }
                Binding::Seq(_) => unsafe { pattern::binding_value(regs, *b) }.into_raw(),
            };
        }
        let r = eval(&self.fx, it, &mut fr);
        it.mv_set = false;
        r
    }
}
