//! The equality saturation backend.
//!
//! * [`graph`] — enodes, eclasses, the hash cons, union-find, rebuilding;
//! * [`pattern`] — the pattern-match compiler and the matcher;
//! * [`rules`] — rewrite rules and the cache of compiled rules;
//! * [`analysis`] — e-class analyses;
//! * [`extract`] — greedy and ILP extraction;
//! * [`lp`] — the linear programming solver behind `lp-extract`.
//!
//! This module holds what Lisp sees of all that: the functions of the
//! original's `ggs/eqsat` package.  `run-rewrites` and the backoff scheduler
//! are written in Lisp (`eqsat.lisp`), on top of the rule functions made here.

pub mod analysis;
pub mod extract;
pub mod fast;
pub mod graph;
pub mod lp;
pub mod pattern;
pub mod rules;

use crate::builtins::{key_arg, prim, v};
use crate::hashtable::{HashTest, LHash};
use crate::interp::{Closure, Interp, LResult, MANY, Prim, Unwind};
use crate::printer::raw_to_string;
use crate::symbol::{Symbol, syms};
use crate::types::parse_type;
use crate::value::*;
use crate::walker::{Entry, Env, NativeMacro, tmpl};
use graph::*;
use pattern::Binding;
use std::cell::RefCell;
use std::rc::Rc;

/// What the interpreter keeps for this backend.
pub struct EqsatState {
    /// `*compiled-makes*`
    pub makes: LHash,
    /// `*compiled-rules*`
    pub rules: LHash,
}

impl Default for EqsatState {
    fn default() -> EqsatState {
        EqsatState { makes: LHash::new(HashTest::Equal), rules: LHash::new(HashTest::Equal) }
    }
}

/// The analyses some compiled code reads through `get-analysis-data`, with
/// the types they declared at the time.  The original bakes the type into the
/// code (`(the TYPE ...)`) and never looks back; here code whose analyses
/// have since been redefined with another type is compiled again.
#[derive(Default)]
pub struct Deps(RefCell<Vec<(Val, Option<Val>)>>);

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

impl Deps {
    fn note(&self, name: &Val, ty: Option<Val>) {
        let mut deps = self.0.borrow_mut();
        if !deps.iter().any(|(n, _)| n == name) {
            deps.push((name.clone(), ty));
        }
    }

    /// Do the analyses still declare the types the code was compiled with?
    pub fn current(&self, it: &mut Interp) -> bool {
        let deps = self.0.borrow();
        for (name, ty) in deps.iter() {
            let now = match crate::stochastic::compile::get_prop(it, name, syms().analysis) {
                Ok(def) => def.map(|d| getf(&d, "TYPE")),
                Err(_) => None,
            };
            match (ty, now) {
                (None, None) => {}
                (Some(a), Some(b)) if a.equal(&b) => {}
                _ => return false,
            }
        }
        true
    }
}

pub fn macro_entry(name: Symbol, f: impl Fn(&mut Interp, &Val, &Env) -> LResult<Val> + 'static) -> Entry {
    Entry::Macro(name, Val::new_obj(Payload::NativeMacro(NativeMacro(Rc::new(f)))))
}

pub fn macro_args(it: &mut Interp, form: &Val, n: usize) -> LResult<Vec<Val>> {
    let args = form.cdr().to_vec();
    if args.len() != n || !form.is_proper_list() {
        return Err(it.program_error(format!(
            "Error while parsing arguments to DEFMACRO {}: invalid number of elements in {} to satisfy the lambda list: exactly {} expected, but got {}",
            crate::printer::prin1_to_string(&form.car()),
            crate::printer::prin1_to_string(&form.cdr()),
            n,
            args.len()
        )));
    }
    Ok(args)
}

/// The local macro `get-analysis-data` of rules and analyses:
/// `(the TYPE (enode-analysis-data 'NAME ENODE))`.
fn analysis_macro(deps: &Rc<Deps>) -> Entry {
    let deps = deps.clone();
    macro_entry(syms().get_analysis_data, move |it, form, _| {
        let args = macro_args(it, form, 2)?;
        let name = &args[0];
        let def = match crate::stochastic::compile::get_prop(it, name, syms().analysis)? {
            Some(def) => def,
            None => {
                deps.note(name, None);
                return Err(it.error(format!("Undefined analysis {}", crate::printer::princ_to_string(name))));
            }
        };
        let ty_form = getf(&def, "TYPE");
        deps.note(name, Some(ty_form.clone()));
        let ty = parse_type(it, &ty_form)?;
        let accessor = Val::any(Rc::new(fast::AccessorInfo::new(name.clone(), ty, ty_form)), "ANALYSIS-ACCESSOR");
        Ok(tmpl("(%analysis-data (quote $0) $1)", &[accessor, args[1].clone()]))
    })
}

/// The lexical environment of the clauses of an analysis.
pub fn analysis_env(deps: &Rc<Deps>) -> Env {
    Env::default().push(analysis_macro(deps))
}

/// The lexical environment of the body of a rule.
pub fn rule_env(deps: &Rc<Deps>, top_node: Symbol) -> Env {
    Env::default().push(analysis_macro(deps)).push(rules::yield_rewrite_macro(top_node))
}

/// `(lambda PARAMS BODY...)` as a function of the interpreter.
pub fn body_closure(it: &mut Interp, name: &str, params: &[Symbol], body: &Val, env: &Env) -> LResult<Val> {
    let params = Val::list_from(params.iter().map(|s| Val::sym(*s)));
    let lambda = Val::list_star(&[Val::sym(syms().lambda), params], body.clone());
    let def = it.walk_lambda_in_env(Some(Symbol::intern(name)), &lambda, env)?;
    Ok(Val::new_obj(Payload::Closure(Closure { def, caps: Box::new([]) })))
}

/// Call a body with the variables of its pattern.
///
/// # Safety
/// `regs` holds the registers the bindings refer to.
#[inline]
pub unsafe fn call_body(it: &mut Interp, f: &Val, params: &[Binding], regs: *const u64) -> LResult<Val> {
    unsafe {
        const N: usize = 12;
        if params.len() <= N && !params.iter().any(|b| matches!(b, Binding::Seq(_))) {
            let mut raws = [NIL; N];
            for (slot, b) in raws.iter_mut().zip(params) {
                if let Binding::Enode(r) | Binding::Value(r) = b {
                    *slot = *regs.add(*r as usize);
                }
            }
            return it.apply_raw(f.raw(), &raws[..params.len()]);
        }
        let vals: Vec<Val> = params.iter().map(|b| pattern::binding_value(regs, *b)).collect();
        it.apply(f, &vals)
    }
}

/// Run `f`, which compiles something, the way SBCL's `compile` runs a macro
/// expander: an error is reported on `*error-output*` and turned into the
/// message of the error that running the offending form will signal.
pub fn compile_time<T>(it: &mut Interp, shown: &str, f: impl FnOnce(&mut Interp) -> LResult<T>) -> LResult<Result<T, String>> {
    // The handlers of the program do not see the error.
    let saved: Vec<crate::interp::Handler> = it.handlers.drain(..).collect();
    let r = f(it);
    it.handlers.clear();
    it.handlers.extend(saved);
    match r {
        Ok(x) => Ok(Ok(x)),
        Err(Unwind::Error) => {
            let cond = std::mem::take(&mut it.unwind_value);
            let message = match cond.payload() {
                Some(Payload::Cond(c)) => c.message.borrow().clone(),
                _ => crate::printer::princ_to_string(&cond),
            };
            let compile_error = format!("during macroexpansion of {}. Use *BREAK-ON-SIGNALS* to intercept.\n\n {}", shown, message);
            let mut report = String::from("; caught ERROR:\n");
            for line in compile_error.lines() {
                report.push_str(";   ");
                report.push_str(line);
                report.push('\n');
            }
            report.push_str("; \n");
            crate::builtins::io::write_to_designator(it, syms().error_output, &report, true)?;
            Ok(Err(format!(
                "Execution of a form compiled with errors.\nForm:\n  {}\nCompile-time error:\n  {}",
                shown, compile_error
            )))
        }
        Err(u) => Err(u),
    }
}

// ----- arguments

/// `(check-type VAR enode)` failed.
fn not_an_enode(it: &mut Interp, r: Raw, var: &str) -> Unwind {
    // The words are SBCL's, for the vectors that enodes are in the original.
    let msg = format!("The value of GGS/EQSAT::{} is {}, which is not of type SIMPLE-VECTOR.", var, raw_to_string(r, true));
    let slots = vec![(Symbol::intern("DATUM"), Val::from_borrowed(r)), (Symbol::intern("EXPECTED-TYPE"), Val::intern("ENODE"))];
    let c = it.make_condition(Symbol::intern("SIMPLE-TYPE-ERROR"), msg, slots);
    it.signal_error(c)
}

#[inline(always)]
pub fn enode_arg_named(it: &mut Interp, r: Raw, var: &str) -> LResult<*mut Enode> {
    match enode_ptr(r) {
        Some(e) => Ok(e),
        None => Err(not_an_enode(it, r, var)),
    }
}

/// An argument that must be an enode.
#[inline(always)]
pub fn enode_arg(it: &mut Interp, r: Raw) -> LResult<*mut Enode> {
    enode_arg_named(it, r, "ENODE")
}

/// An argument of a vector accessor of the original.
fn enode_slot_arg(it: &mut Interp, r: Raw) -> LResult<*mut Enode> {
    match enode_ptr(r) {
        Some(e) => Ok(e),
        None => Err(it.type_error(r, "SIMPLE-VECTOR")),
    }
}

/// Enodes only mean something in their own e-graph.  The original would
/// quietly corrupt both; here it is an error.
#[inline(always)]
pub fn check_owner(it: &mut Interp, g: *mut Graph, e: *mut Enode) -> LResult<()> {
    if unsafe { Enode::gid(e) != (*g).id } {
        return Err(foreign_enode(it, e));
    }
    Ok(())
}

#[cold]
fn foreign_enode(it: &mut Interp, e: *mut Enode) -> Unwind {
    it.error(format!("The enode {} does not belong to the e-graph that *EGRAPH* is bound to.", raw_to_string(Enode::raw(e), true)))
}

fn egraph_arg(it: &mut Interp, r: Raw) -> LResult<(Val, *mut Graph)> {
    match graph_ptr(r) {
        Some(g) => Ok((v(r), g)),
        None => Err(it.type_error(r, "GGS/EQSAT::EGRAPH")),
    }
}

/// The arguments of a node to be made: each is checked and found, in order.
fn find_args(it: &mut Interp, args: &[Raw], out: &mut Vec<*mut Enode>) -> LResult<()> {
    for r in args {
        let e = enode_arg(it, *r)?;
        out.push(unsafe { find(e) });
    }
    Ok(())
}

fn find_list_args(it: &mut Interp, list: Raw, out: &mut Vec<*mut Enode>) -> LResult<()> {
    let mut cur = list;
    while is_cons(cur) {
        let e = enode_arg(it, raw_car(cur))?;
        out.push(unsafe { find(e) });
        cur = raw_cdr(cur);
    }
    if cur != NIL {
        return Err(it.type_error(list, "LIST"));
    }
    Ok(())
}

fn fsym_arg(r: Raw) -> Val {
    crate::stochastic::export_val(v(r))
}

fn make_node(it: &mut Interp, fsym: Raw, args: &[*mut Enode]) -> LResult<Val> {
    let (_keep, g) = current_graph(it)?;
    for e in args {
        check_owner(it, g, *e)?;
    }
    let fsym = fsym_arg(fsym);
    unsafe { Ok(Enode::val(intern(g, fsym.raw(), args))) }
}

fn merge_make_node(it: &mut Interp, existing: Raw, fsym: Raw, args: &[*mut Enode]) -> LResult<Val> {
    let existing = enode_ptr(existing).expect("checked by the caller");
    let (_keep, g) = current_graph(it)?;
    check_owner(it, g, existing)?;
    for e in args {
        check_owner(it, g, *e)?;
    }
    let fsym = fsym_arg(fsym);
    unsafe { intern_merge(it, g, existing, fsym.raw(), args)? };
    Ok(Val::NIL)
}

// ----- primitives

fn p_make_egraph(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if a.len() % 2 != 0 {
        return Err(it.program_error("odd number of &KEY arguments"));
    }
    let analyses = key_arg(a, 0, Symbol::keyword("ANALYSES")).unwrap_or(NIL);
    // (mapcar #'compiled-analysis (ensure-list analyses))
    let names = if analyses == NIL || is_cons(analyses) { crate::builtins::list_to_vec(it, analyses)? } else { vec![v(analyses)] };
    let mut infos = Vec::with_capacity(names.len());
    for name in &names {
        infos.push(analysis::compiled_analysis(it, name)?);
    }
    Ok(new_graph(infos))
}

fn p_make_enode(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let mut args = Vec::with_capacity(a.len() - 1);
    find_args(it, &a[1..], &mut args)?;
    make_node(it, a[0], &args)
}

fn p_make_enode_from_args(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let mut args = Vec::new();
    find_list_args(it, a[1], &mut args)?;
    make_node(it, a[0], &args)
}

fn p_enode_merge(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let x = enode_arg_named(it, a[0], "X")?;
    let y = enode_arg_named(it, a[1], "Y")?;
    unsafe { merge(it, x, y)? };
    Ok(Val::NIL)
}

/// `(enode-merge EXISTING (make-enode FSYM ARG...))` in one step.
fn p_merge_make_enode(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    enode_arg_named(it, a[0], "EXISTING")?;
    let mut args = Vec::with_capacity(a.len() - 2);
    find_args(it, &a[2..], &mut args)?;
    merge_make_node(it, a[0], a[1], &args)
}

fn p_merge_make_enode_from_args(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    enode_arg_named(it, a[0], "EXISTING")?;
    let mut args = Vec::new();
    find_list_args(it, a[2], &mut args)?;
    merge_make_node(it, a[0], a[1], &args)
}

fn p_enode_find(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_arg(it, a[0])?;
    unsafe { Ok(Enode::val(find(e))) }
}

fn p_enode_fsym(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_slot_arg(it, a[0])?;
    Ok(v(unsafe { Enode::fsym(e) }))
}

fn p_enode_n_args(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_slot_arg(it, a[0])?;
    Ok(Val::fixnum(unsafe { Enode::nargs(e) } as i64))
}

fn p_enode_arg(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_slot_arg(it, a[1])?;
    let n = unsafe { Enode::nargs(e) };
    if !is_fixnum(a[0]) {
        return Err(it.type_error(a[0], "FIXNUM"));
    }
    let i = fixnum_value(a[0]);
    if i < 0 || i as usize >= n {
        return Err(it.error(format!(
            "Invalid index {} for (SIMPLE-VECTOR {}), should be a non-negative integer below {}.",
            i + 4,
            n + 4,
            n + 4
        )));
    }
    unsafe { Ok(Enode::val(Enode::arg(e, i as usize))) }
}

fn p_map_enode_args(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_slot_arg(it, a[1])?;
    let mut out = ListBuilder::new();
    unsafe {
        for i in 0..Enode::nargs(e) {
            let arg = Enode::val(Enode::arg(e, i));
            out.push(it.apply_raw(a[0], &[arg.raw()])?);
        }
    }
    Ok(out.finish())
}

fn p_list_enodes(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_arg(it, a[0])?;
    unsafe { Ok(list_enodes(e)) }
}

fn p_enode_representative_p(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_slot_arg(it, a[0])?;
    Ok(Val::bool(unsafe { (*e).core.parent.is_null() }))
}

fn p_enode_canonical_p(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let e = enode_slot_arg(it, a[0])?;
    Ok(Val::bool(unsafe { canonical_p(e) }))
}

fn p_egraph_rebuild(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if a.len() % 2 != 0 {
        return Err(it.program_error("odd number of &KEY arguments"));
    }
    let (_keep, g) = current_graph(it)?;
    // (and prune-constant (ensure-function prune-constant))
    let prune = match key_arg(a, 0, Symbol::keyword("PRUNE-CONSTANT")) {
        None | Some(NIL) => None,
        Some(r) if is_symbol(r) => Some(it.function_value(raw_symbol(r))?),
        Some(r) => Some(v(r)),
    };
    unsafe { rebuild(it, g, prune.as_ref())? };
    Ok(Val::NIL)
}

fn p_egraph_n_enodes(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (_keep, g) = egraph_arg(it, a[0])?;
    Ok(Val::int(unsafe { n_enodes(g) } as i64))
}

fn p_egraph_n_eclasses(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (_keep, g) = egraph_arg(it, a[0])?;
    Ok(Val::int(unsafe { (*g).n_eclasses } as i64))
}

fn p_egraph_class_list(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (_keep, g) = egraph_arg(it, a[0])?;
    unsafe {
        let classes = (*g).class_list.clone();
        Ok(Val::list_from(classes.iter().map(|c| Enode::val(*c))))
    }
}

fn p_enode_analysis_data(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    analysis::enode_analysis_data(it, a[0], a[1])
}

/// `term-enode`
fn p_term_enode(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    use std::collections::HashMap;
    type Memo = HashMap<FsymKey, Option<*mut Enode>, std::hash::BuildHasherDefault<PassHasher>>;
    fn check_var(it: &mut Interp, maybe_var: Raw, whole: Raw) -> LResult<()> {
        if is_symbol(maybe_var) && raw_symbol(maybe_var).is_var() {
            return Err(it.error(format!("Variable {} in {}", raw_to_string(maybe_var, false), raw_to_string(whole, false))));
        }
        Ok(())
    }
    fn process(it: &mut Interp, term: Raw, whole: Raw, memo: &mut Memo) -> LResult<*mut Enode> {
        let marker = 0u8;
        if (&marker as *const u8 as usize) < it.stack_limit() {
            return Err(it.stack_exhausted());
        }
        match memo.get(&FsymKey(term)) {
            Some(None) => return Err(it.error("Cycle")),
            Some(Some(e)) => return Ok(*e),
            None => {}
        }
        memo.insert(FsymKey(term), None);
        let e = if is_cons(term) {
            check_var(it, raw_car(term), whole)?;
            let mut args = Vec::new();
            let mut cur = raw_cdr(term);
            while is_cons(cur) {
                args.push(process(it, raw_car(cur), whole, memo)?);
                cur = raw_cdr(cur);
            }
            if cur != NIL {
                return Err(it.type_error(raw_cdr(term), "LIST"));
            }
            // (apply #'make-enode (car term) args)
            for a in args.iter_mut() {
                *a = unsafe { find(*a) };
            }
            let made = make_node(it, raw_car(term), &args)?;
            enode_ptr(made.raw()).unwrap()
        } else if let Some(e) = enode_ptr(term) {
            e
        } else {
            check_var(it, term, whole)?;
            let made = make_node(it, term, &[])?;
            enode_ptr(made.raw()).unwrap()
        };
        memo.insert(FsymKey(term), Some(e));
        Ok(e)
    }
    // The memo table holds the subterms by address: keep the term alive.
    let term = v(a[0]);
    let mut memo = Memo::default();
    let e = process(it, term.raw(), term.raw(), &mut memo)?;
    unsafe { Ok(Enode::val(e)) }
}

/// `check-egraph`: various sanity checks.
fn p_check_egraph(it: &mut Interp, _: &[Raw]) -> LResult<Val> {
    use std::collections::HashSet;
    let (_keep, g) = current_graph(it)?;
    let shown = |e: *mut Enode| raw_to_string(Enode::raw(e), false);
    let format = |it: &mut Interp, control: &str, args: &[Val]| -> LResult<()> {
        let mut all = vec![Val::t(), Val::string(control)];
        all.extend(args.iter().cloned());
        it.funcall_sym("FORMAT", &all).map(|_| ())
    };
    unsafe {
        // The eclasses that the hash cons reaches, in the order it reaches them.
        let mut classes: Vec<*mut Enode> = Vec::new();
        let mut class_set: HashSet<*mut Enode> = HashSet::new();
        for node in hash_cons_nodes(g) {
            let class = find(node);
            if class_set.insert(class) {
                classes.push(class);
            }
        }
        format(it, "~&There're ~a eclasses.~%", &[Val::from(classes.len())])?;
        let listed = (*g).class_list.clone();
        let index: HashSet<*mut Enode> = listed.iter().copied().collect();
        if index.len() != (*g).n_eclasses {
            return Err(it.error("Duplicate eclasses in class list."));
        }
        if listed.len() != (*g).n_eclasses {
            return Err(it.error(format!("N-ECLASSES {} disagrees with class list length {}.", (*g).n_eclasses, listed.len())));
        }
        let describe = |nodes: Vec<*mut Enode>| -> String {
            let items: Vec<String> = nodes.into_iter().map(shown).collect();
            format!("({})", items.join(" "))
        };
        let missing: Vec<*mut Enode> = classes.iter().copied().filter(|c| !index.contains(c)).rev().collect();
        if !missing.is_empty() {
            return Err(it.error(format!("Missing eclasses:\n {}", describe(missing))));
        }
        let extra: Vec<*mut Enode> = listed.iter().copied().filter(|c| !class_set.contains(c)).rev().collect();
        if !extra.is_empty() {
            return Err(it.error(format!("Extra eclasses:\n {}", describe(extra))));
        }
        let mut n_parent_list = 0usize;
        let mut n_parent_list_distinct = 0usize;
        let mut n_parent_list_non_canonical = 0usize;
        // (hash-table-keys classes) lists the latest first.
        for &class in classes.iter().rev() {
            let nodes = class_nodes(class);
            for &node in &nodes {
                if !canonical_p(node) {
                    return Err(it.error(format!("Non canonical node {} on {}'s node list", shown(node), shown(class))));
                }
                for &arg in Enode::arg_slice(node) {
                    if !class_parents(arg).contains(&node) {
                        return Err(it.error(format!("Missing parent link from {} to {}", shown(arg), shown(node))));
                    }
                }
            }
            // (remove-duplicates nodes :test 'term-equal)
            let mut distinct: Vec<*mut Enode> = Vec::new();
            for &node in &nodes {
                let same = |other: &*mut Enode| {
                    fsym_eql(Enode::fsym(*other), Enode::fsym(node)) && Enode::arg_slice(*other) == Enode::arg_slice(node)
                };
                if !distinct.iter().any(same) {
                    distinct.push(node);
                }
            }
            if distinct.len() != nodes.len() {
                it.warn_simple("SIMPLE-WARNING", format!("Duplicates in {}'s enodes:\n {}", shown(class), describe(nodes)))?;
            }
            let parents = class_parents(class);
            for &node in &parents {
                if canonical_p(node) {
                    if !Enode::arg_slice(node).contains(&class) {
                        return Err(it.error(format!("Extra parent link from {} to {}", shown(class), shown(node))));
                    }
                } else {
                    // Non-canonical enodes are allowed in the parent list (and ignored).
                    n_parent_list_non_canonical += 1;
                }
            }
            // So are duplicates.
            n_parent_list += parents.len();
            n_parent_list_distinct += parents.iter().collect::<HashSet<_>>().len();
        }
        let percent = |n: usize, d: usize| -> Val {
            Val::from_num(crate::number::Num::Fix(100 * n as i64).div(&crate::number::Num::Fix(d as i64)).unwrap_or(crate::number::Num::Fix(0)))
        };
        if n_parent_list_non_canonical != 0 {
            format(
                it,
                "~a/~a (~,2$%) elements in parent list are non-canonical.~%",
                &[
                    Val::from(n_parent_list_non_canonical),
                    Val::from(n_parent_list),
                    percent(n_parent_list_non_canonical, n_parent_list),
                ],
            )?;
        }
        let n_dup = n_parent_list - n_parent_list_distinct;
        if n_dup != 0 {
            format(
                it,
                "~a/~a (~,2$%) elements in parent list are duplicates.~%",
                &[Val::from(n_dup), Val::from(n_parent_list), percent(n_dup, n_parent_list)],
            )?;
        }
    }
    Ok(Val::NIL)
}

fn p_compiled_rules(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    rules::compiled_rules(it, &v(a[0]))
}

fn p_precompile_rule(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    rules::precompile_rule(it, &v(a[0]), &v(a[1]))
}

fn p_get_rules(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    crate::stochastic::compile::get_rules(it, &v(a[0]))
}

fn p_get_analysis(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    crate::stochastic::compile::get_analysis(it, &v(a[0]))
}

/// What the compiler macro of `enode-merge` does in the original: a merge
/// with a node made on the spot becomes one operation, which never creates an
/// eclass for the new node.
pub fn fuse_enode_merge(form: &Val) -> Option<Val> {
    if !(form.is_proper_list() && form.list_len() == 3) {
        return None;
    }
    let y = form.caddr();
    if !y.is_cons() {
        return None;
    }
    let head = y.car().as_symbol()?;
    match head.name() {
        "MAKE-ENODE" if !head.is_keyword() => Some(tmpl("(%merge-make-enode $0 $1 $@2)", &[form.cadr(), y.cadr(), y.cddr()])),
        "MAKE-ENODE-FROM-ARGS" if !head.is_keyword() => {
            Some(tmpl("(%merge-make-enode-from-args $0 $1 $2)", &[form.cadr(), y.cadr(), y.caddr()]))
        }
        _ => None,
    }
}

/// How an enode prints: the term it heads, a few levels deep.
pub fn print_enode(out: &mut String, r: Raw, escape: bool) {
    fn term(out: &mut String, e: *mut Enode, escape: bool, depth: usize) {
        unsafe {
            let n = Enode::nargs(e);
            let fsym = Enode::fsym(e);
            let head = |out: &mut String| {
                if is_enode(fsym) { out.push_str("#<ENODE>") } else { crate::printer::print_raw(out, fsym, escape) }
            };
            if n == 0 {
                head(out);
                return;
            }
            out.push('(');
            head(out);
            for (i, arg) in Enode::arg_slice(e).iter().enumerate() {
                out.push(' ');
                if depth == 0 || i >= 8 {
                    out.push_str("...");
                    if i >= 8 {
                        break;
                    }
                } else {
                    term(out, *arg, escape, depth - 1);
                }
            }
            out.push(')');
        }
    }
    out.push_str("#<ENODE ");
    term(out, (r - TAG_OBJ) as *mut Enode, escape, 3);
    out.push('>');
}

pub fn install(it: &mut Interp) {
    // Unbound until a program binds it, as DEFVAR-UNBOUND leaves it.
    it.cell(syms().egraph_var).special = true;
}

pub static PRIMS: &[Prim] = &[
    prim!("MAKE-EGRAPH", 0, MANY, p_make_egraph),
    prim!("EGRAPH-P", 1, 1, |_, a| Ok(Val::bool(graph_ptr(a[0]).is_some()))),
    prim!("MAKE-ENODE", 1, MANY, p_make_enode),
    prim!("MAKE-ENODE-FROM-ARGS", 2, 2, p_make_enode_from_args),
    prim!("ENODE-MERGE", 2, 2, p_enode_merge),
    prim!("%MERGE-MAKE-ENODE", 2, MANY, p_merge_make_enode),
    prim!("%MERGE-MAKE-ENODE-FROM-ARGS", 3, 3, p_merge_make_enode_from_args),
    prim!("ENODE-FIND", 1, 1, p_enode_find),
    prim!(pure "ENODE-P", 1, 1, |_, a| Ok(Val::bool(is_enode(a[0])))),
    prim!("ENODE-FSYM", 1, 1, p_enode_fsym),
    prim!("ENODE-N-ARGS", 1, 1, p_enode_n_args),
    prim!("ENODE-ARG", 2, 2, p_enode_arg),
    prim!("MAP-ENODE-ARGS", 2, 2, p_map_enode_args),
    prim!("LIST-ENODES", 1, 1, p_list_enodes),
    prim!("ENODE-REPRESENTATIVE-P", 1, 1, p_enode_representative_p),
    prim!("ENODE-CANONICAL-P", 1, 1, p_enode_canonical_p),
    prim!("EGRAPH-REBUILD", 0, MANY, p_egraph_rebuild),
    prim!("EGRAPH-N-ENODES", 1, 1, p_egraph_n_enodes),
    prim!("EGRAPH-N-ECLASSES", 1, 1, p_egraph_n_eclasses),
    prim!("EGRAPH-CLASS-LIST", 1, 1, p_egraph_class_list),
    prim!("CHECK-EGRAPH", 0, 0, p_check_egraph),
    prim!("ENODE-ANALYSIS-DATA", 2, 2, p_enode_analysis_data),
    prim!(fast::ANALYSIS_DATA, 2, 2, fast::p_analysis_data),
    prim!("TERM-ENODE", 1, 1, p_term_enode),
    prim!("COMPILED-RULES", 1, 1, p_compiled_rules),
    prim!("%PRECOMPILE-EQSAT-RULE", 2, 2, p_precompile_rule),
    prim!("GET-RULES", 1, 1, p_get_rules),
    prim!("GET-ANALYSIS", 1, 1, p_get_analysis),
    prim!("GREEDY-SELECT", 1, 1, extract::p_greedy_select),
    prim!("BUILD-TERM", 2, 2, extract::p_build_term),
    prim!("GREEDY-EXTRACT", 2, 2, extract::p_greedy_extract),
    prim!("LP-SELECT", 2, 2, extract::p_lp_select),
    prim!("LP-EXTRACT", 2, 2, extract::p_lp_extract),
];
