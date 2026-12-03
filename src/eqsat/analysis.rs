//! E-class analyses: the original's `compute-make-lambda` and `compiled-analysis`.
//!
//! The "make" function of an analysis computes the datum of one enode from
//! the clauses of `define-analysis`.  The original generates a lambda and
//! compiles it; here the dispatch on the function symbol and the matching of
//! each clause are native (a [`pattern`](super::pattern) program per clause),
//! and only the bodies of the clauses, which are arbitrary Lisp, are functions
//! of the interpreter, called with the variables of their pattern.

use super::graph::*;
use super::pattern::*;
use super::fast::{FastBody, Fn2};
use super::{Deps, analysis_env, body_closure};
use std::cell::Cell;
use crate::hashtable::{HashTest, LHash};
use crate::interp::{Interp, LResult};
use crate::stochastic::compile::get_analysis;
use crate::symbol::Symbol;
use crate::types::{TypeSpec, parse_type, typep};
use crate::value::*;
use crate::walker::Env;
use std::rc::Rc;

/// The original's `analysis-info`.
pub struct AnalysisInfo {
    pub name: Val,
    pub make: Rc<CompiledMake>,
    pub merge: Val,
    pub bottom: Val,
}

/// One clause of an analysis: a pattern for the arguments of the enode and a body.
pub struct Clause {
    ops: Vec<Op>,
    nregs: usize,
    /// What to call the body with.
    params: Vec<Binding>,
    body: Val,
    /// The body again, if it can run without the interpreter.
    fast: Option<FastBody>,
    _consts: Vec<Val>,
}

pub struct CompiledMake {
    bottom: Val,
    /// Set when the bottom is not self-evaluating: the original splices the
    /// value into the lambda as a form.
    bottom_thunk: Option<Val>,
    ty: TypeSpec,
    ty_form: Val,
    /// The type does not involve `satisfies`.
    ty_pure: bool,
    merge: Val,
    merge2: Fn2,
    /// Has the bottom been checked against the type?  Only remembered for a
    /// constant bottom.
    bottom_ok: Cell<bool>,
    /// `(?x body...)` clauses, last first.
    var_clauses: Vec<Clause>,
    /// Clauses whose function symbol is a variable; they all run.
    bind_groups: Vec<Vec<Clause>>,
    /// The other clauses by function symbol; at most one group runs.
    case_groups: Vec<(Val, Vec<Clause>)>,
    nregs: usize,
    pub deps: Rc<Deps>,
}

fn getf(plist: &Val, key: &str) -> Val {
    let key = Symbol::keyword(key);
    let mut cur = plist.clone();
    while cur.is_cons() {
        if cur.car().is_sym(key) {
            return cur.cadr();
        }
        cur = cur.cddr();
    }
    Val::NIL
}

fn self_evaluating(v: &Val) -> bool {
    match v.as_symbol() {
        Some(s) => s.is_nil() || s == Symbol::t() || s.is_keyword(),
        None => !v.is_cons(),
    }
}

/// `(the TYPE value)` failed.
pub fn the_error(it: &mut Interp, datum: Raw, ty: &TypeSpec, ty_form: &Val) -> crate::interp::Unwind {
    let expected = type_name(ty, ty_form);
    let msg = format!("The value {} is not of type {}", crate::printer::raw_to_string(datum, true), expected);
    let slots = vec![(Symbol::intern("DATUM"), Val::from_borrowed(datum)), (Symbol::intern("EXPECTED-TYPE"), ty_form.clone())];
    let c = it.make_condition(Symbol::intern("TYPE-ERROR"), msg, slots);
    it.signal_error(c)
}

/// A type the way SBCL names it in a type error.
fn type_name(ty: &TypeSpec, form: &Val) -> String {
    match ty {
        TypeSpec::Integer(Some(0), Some(1)) => "BIT".into(),
        TypeSpec::Integer(Some(lo), Some(hi)) if *lo == MOST_NEGATIVE_FIXNUM && *hi == MOST_POSITIVE_FIXNUM => "FIXNUM".into(),
        TypeSpec::Integer(Some(0), Some(hi)) => format!("(MOD {})", *hi as i128 + 1),
        TypeSpec::Integer(Some(0), None) => "UNSIGNED-BYTE".into(),
        TypeSpec::Integer(None, None) => "INTEGER".into(),
        TypeSpec::Integer(lo, hi) => {
            let b = |x: &Option<i64>| x.map(|n| n.to_string()).unwrap_or_else(|| "*".into());
            if hi.is_none() { format!("(INTEGER {})", b(lo)) } else { format!("(INTEGER {} {})", b(lo), b(hi)) }
        }
        _ => crate::printer::prin1_to_string(form),
    }
}

impl CompiledMake {
    /// `(funcall merge a b)`
    #[inline(always)]
    pub fn merge(&self, it: &mut Interp, a: Raw, b: Raw) -> LResult<Val> {
        self.merge2.call(it, &self.merge, a, b)
    }

    #[inline(always)]
    fn check(&self, it: &mut Interp, v: &Val) -> LResult<()> {
        if matches!(self.ty, TypeSpec::T) || typep(it, v.raw(), &self.ty)? {
            return Ok(());
        }
        Err(the_error(it, v.raw(), &self.ty, &self.ty_form))
    }
}

fn pure_type(ty: &TypeSpec) -> bool {
    match ty {
        TypeSpec::Satisfies(_) => false,
        TypeSpec::Or(ts) | TypeSpec::And(ts) => ts.iter().all(pure_type),
        TypeSpec::Not(t) => pure_type(t),
        _ => true,
    }
}

/// The clauses of one function symbol, for `compute-analysis-clause`.
fn compile_group(it: &mut Interp, fsym: &Val, clauses: &[Val], env: &Env) -> LResult<Vec<Clause>> {
    let fsym_var = fsym.as_symbol().filter(|s| s.is_var());
    let mut out = Vec::new();
    for clause in clauses {
        let pat = clause.car();
        let args = if pat.is_cons() { crate::builtins::list_to_vec(it, pat.cdr().raw())? } else { Vec::new() };
        let mut c = Compiler::default();
        let top = c.new_reg();
        if let Some(fv) = fsym_var {
            let dst = c.new_reg();
            c.ops.push(Op::Fsym { node: top, dst });
            c.bind(fv, Binding::Value(dst), false);
        }
        c.ops.push(Op::ArityEq { node: top, n: args.len() as u32 });
        for (i, arg) in args.iter().enumerate() {
            let dst = c.new_reg();
            c.ops.push(Op::Arg { node: top, i: i as u32, dst });
            if var_p(arg) {
                // A plain LET in the original: no test against an earlier
                // variable of the same name, and no sequence variables.
                c.bind(arg.as_symbol().unwrap(), Binding::Enode(dst), false);
            } else {
                let arg_enode = Symbol::uninterned("ARG-ENODE");
                c.bind(arg_enode, Binding::Enode(dst), true);
                let mut entries = Vec::new();
                parse_pattern(it, arg, arg_enode, &mut entries)?;
                c.expand_match(it, &mut vec![arg_enode], &entries)?;
            }
        }
        out.push(finish_clause(it, c, &clause.cdr(), env)?);
    }
    Ok(out)
}

fn finish_clause(it: &mut Interp, c: Compiler, body: &Val, env: &Env) -> LResult<Clause> {
    let visible = c.visible();
    let names: Vec<Symbol> = visible.iter().map(|(s, _)| *s).collect();
    let body = body_closure(it, "ANALYSIS-CLAUSE", &names, body, env)?;
    let fast = FastBody::of(&body);
    Ok(Clause { ops: c.ops, nregs: c.nregs, params: visible.iter().map(|(_, b)| *b).collect(), body, fast, _consts: c.consts })
}

/// `compute-make-lambda` and `compile`.
fn compile_make(it: &mut Interp, merge: &Val, bottom: &Val, ty_form: &Val, clauses: &Val) -> LResult<CompiledMake> {
    let _outside = crate::stochastic::OutsideAlloc::enter();
    let deps = Rc::new(Deps::default());
    let env = analysis_env(&deps);
    let ty = parse_type(it, ty_form)?;
    let clauses = crate::builtins::list_to_vec(it, clauses.raw())?;

    let saved = std::mem::replace(&mut it.defer_macro_errors, true);
    let r = (|| -> LResult<CompiledMake> {
        let bottom_thunk =
            if self_evaluating(bottom) { None } else { Some(body_closure(it, "ANALYSIS-BOTTOM", &[], &Val::list(std::slice::from_ref(bottom)), &env)?) };

        // (partition #'var-p clauses :key #'car)
        let mut var_clauses = Vec::new();
        let mut groups: Vec<(Val, Vec<Val>)> = Vec::new();
        for clause in &clauses {
            let pat = clause.car();
            if var_p(&pat) {
                let mut c = Compiler::default();
                let top = c.new_reg();
                c.bind(pat.as_symbol().unwrap(), Binding::Enode(top), false);
                var_clauses.push(finish_clause(it, c, &clause.cdr(), &env)?);
            } else {
                // (assort fsym-clauses :key (compose #'ensure-car #'car))
                let key = if pat.is_cons() { pat.car() } else { pat };
                match groups.iter_mut().find(|(k, _)| k.eql(&key)) {
                    Some((_, members)) => members.push(clause.clone()),
                    None => groups.push((key, vec![clause.clone()])),
                }
            }
        }
        var_clauses.reverse();

        let mut bind_groups = Vec::new();
        let mut case_groups = Vec::new();
        for (key, members) in &groups {
            let compiled = compile_group(it, key, members, &env)?;
            if var_p(key) {
                bind_groups.push(compiled);
            } else {
                case_groups.push((crate::stochastic::export_val(key.clone()), compiled));
            }
        }
        let nregs = var_clauses
            .iter()
            .chain(bind_groups.iter().flatten())
            .chain(case_groups.iter().flat_map(|(_, g)| g.iter()))
            .map(|c| c.nregs)
            .max()
            .unwrap_or(1)
            .max(1);
        Ok(CompiledMake {
            bottom: bottom.clone(),
            bottom_thunk,
            ty_pure: pure_type(&ty),
            ty,
            ty_form: ty_form.clone(),
            merge: merge.clone(),
            merge2: Fn2::of(merge),
            bottom_ok: Cell::new(false),
            var_clauses,
            bind_groups,
            case_groups,
            nregs,
            deps: deps.clone(),
        })
    })();
    it.defer_macro_errors = saved;
    r
}

pub fn new_cache() -> LHash {
    LHash::new(HashTest::Equal)
}

/// `compiled-analysis`
pub fn compiled_analysis(it: &mut Interp, name: &Val) -> LResult<AnalysisInfo> {
    let def = get_analysis(it, name)?;
    let merge_form = getf(&def, "MERGE-FORM");
    let bottom = getf(&def, "BOTTOM");
    let clauses = getf(&def, "CLAUSES");
    let ty = getf(&def, "TYPE");
    let merge = it.eval_form(&merge_form)?;
    let merge = crate::stochastic::export_val(merge);
    let key = Val::list(&[merge.clone(), bottom.clone(), ty.clone(), clauses.clone()]);
    let cached = it.eqsat.makes.get(key.raw()).and_then(|v| v.as_any::<CompiledMake>());
    let make = match cached {
        // Code that reads other analyses was compiled against their types.
        Some(m) if m.deps.current(it) => m,
        _ => {
            let m = Rc::new(compile_make(it, &merge, &bottom, &ty, &clauses)?);
            it.eqsat.makes.insert(key, Val::any(m.clone(), "COMPILED-MAKE"));
            m
        }
    };
    Ok(AnalysisInfo { name: name.clone(), make, merge, bottom })
}

const INLINE_REGS: usize = 24;

/// Call the "make" function of an analysis on an enode.
pub fn run_make(it: &mut Interp, make: &Rc<CompiledMake>, enode: *mut Enode) -> LResult<Val> {
    let mut result = match &make.bottom_thunk {
        Some(thunk) => {
            let bottom = it.apply(thunk, &[])?;
            make.check(it, &bottom)?;
            bottom
        }
        None => {
            if !make.bottom_ok.get() {
                make.check(it, &make.bottom)?;
                // A type that calls a predicate is asked every time.
                make.bottom_ok.set(make.ty_pure);
            }
            make.bottom.clone()
        }
    };
    let mut inline = [0u64; INLINE_REGS];
    let mut spill: Vec<u64>;
    let regs: *mut u64 = if make.nregs <= INLINE_REGS {
        inline.as_mut_ptr()
    } else {
        spill = vec![0u64; make.nregs];
        spill.as_mut_ptr()
    };
    unsafe { *regs = Enode::raw(enode) };

    let run = |it: &mut Interp, clause: &Clause, result: &mut Val| -> LResult<()> {
        let mut body = |it: &mut Interp, regs: *mut u64| -> LResult<()> {
            let value = unsafe {
                match &clause.fast {
                    Some(fast) => fast.run(it, &clause.params, regs)?,
                    None => super::call_body(it, &clause.body, &clause.params, regs)?,
                }
            };
            // (setf result (funcall merge result (locally body...)))
            let merged = make.merge(it, result.raw(), value.raw())?;
            make.check(it, &merged)?;
            *result = merged;
            Ok(())
        };
        unsafe { exec(&clause.ops, 0, std::ptr::null_mut(), it, regs, &mut body) }
    };

    for clause in &make.var_clauses {
        run(it, clause, &mut result)?;
    }
    for group in &make.bind_groups {
        for clause in group {
            run(it, clause, &mut result)?;
        }
    }
    if !make.case_groups.is_empty() {
        let fsym = unsafe { Enode::fsym(enode) };
        for (key, group) in &make.case_groups {
            if fsym_eql(key.raw(), fsym) {
                for clause in group {
                    run(it, clause, &mut result)?;
                }
                break;
            }
        }
    }
    Ok(result)
}

/// `enode-analysis-data`: the datum of the eclass of an enode for the analysis `name`.
pub fn enode_analysis_data(it: &mut Interp, name: Raw, enode: Raw) -> LResult<Val> {
    let e = super::enode_arg(it, enode)?;
    let (_keep, g) = current_graph(it)?;
    unsafe {
        let index = (&(*g).analyses).iter().position(|a| a.name.raw() == name);
        let Some(index) = index else {
            return Err(it.error(format!("Analysis {} missing from egraph.", crate::printer::raw_to_string(name, false))));
        };
        super::check_owner(it, g, e)?;
        let info = (*find(e)).core.info;
        Ok(Val::from_borrowed(*ClassInfo::data(info).add(index)))
    }
}
