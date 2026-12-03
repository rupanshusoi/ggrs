//! Rewrite rules: the original's `compute-rule-lambda`, `compiled-rules` and
//! the cache of compiled rules.
//!
//! A rule is a pattern and a body.  The original turns it into a lambda that
//! loops over the matches of the pattern and runs the body for each, with
//! `yield-rewrite` bound to a macro that builds the right-hand side and merges
//! it with the matched node.  The lambda takes a `:match-limit`: when given,
//! the matches are first counted, and going over the limit signals
//! `match-limit-exceeded` before anything is rewritten.
//!
//! Here the loops are a [`pattern`](super::pattern) program.  The body that
//! `defrw` makes for an ordinary rule, `(when GUARD (yield-rewrite RHS))`, is
//! run natively: the guard (when it is not `t`) is a function of the
//! interpreter, and the right-hand side is instantiated directly.  Any other
//! body is a function of the interpreter in which `yield-rewrite` expands to
//! calls of the e-graph primitives.

use super::fast::FastBody;
use super::graph::*;
use super::pattern::*;
use super::{Deps, body_closure, call_body, check_owner, compile_time, enode_arg, macro_args, macro_entry, rule_env};
use crate::interp::{Interp, LResult};
use crate::printer::prin1_to_string;
use crate::stochastic::compile::get_rules;
use crate::symbol::{Symbol, syms};
use crate::value::*;
use crate::walker::{Entry, tmpl};
use std::rc::Rc;

/// The right-hand side of a rule whose variables all come from its pattern.
enum Tmpl {
    /// A variable bound to an enode of the e-graph.
    Enode(Reg),
    /// A variable bound to a function symbol, used where an enode is expected.
    Value(Reg),
    Node { fsym: FsymSrc, items: Vec<Item> },
}

enum FsymSrc {
    Const(Val),
    Reg(Reg),
}

enum Item {
    One(Tmpl),
    Seq(SeqRef),
}

enum Body {
    /// `(when t (yield-rewrite RHS))`
    Native(Tmpl),
    /// `(when GUARD (yield-rewrite RHS))`
    Guarded(Val, Option<FastBody>, Tmpl),
    Lisp(Val),
}

enum Kind {
    /// The pattern could not be compiled: running the rule signals the error,
    /// as running code that SBCL compiled with errors does.
    Broken(String),
    Ready { ops: Vec<Op>, nregs: usize, top: Reg, params: Vec<Binding>, body: Body, _consts: Vec<Val> },
}

pub struct CompiledRule {
    /// The rule set the rule was written in.
    name: Val,
    rule: Val,
    kind: Kind,
    deps: Rc<Deps>,
}

/// What the cache of compiled rules holds: the function `run-rewrites` calls
/// (whose identity keys the tables of a backoff state) and the rule behind it.
pub struct RuleEntry {
    func: Val,
    rule: Rc<CompiledRule>,
}

fn native_template(visible: &[(Symbol, Binding)], t: &Val) -> Option<Tmpl> {
    let lookup = |v: &Val| -> Option<Binding> {
        let s = v.as_symbol()?;
        visible.iter().find(|(n, _)| *n == s).map(|(_, b)| *b)
    };
    if t.is_cons() {
        if !t.is_proper_list() {
            return None;
        }
        let head = t.car();
        let fsym = if var_p(&head) {
            match lookup(&head)? {
                Binding::Enode(r) | Binding::Value(r) => FsymSrc::Reg(r),
                Binding::Seq(_) => return None,
            }
        } else {
            FsymSrc::Const(crate::stochastic::export_val(head))
        };
        let mut items = Vec::new();
        for arg in t.cdr().iter() {
            if seq_var_p(&arg) {
                match lookup(&arg)? {
                    Binding::Seq(s) => items.push(Item::Seq(s)),
                    _ => return None,
                }
            } else {
                items.push(Item::One(native_template(visible, &arg)?));
            }
        }
        Some(Tmpl::Node { fsym, items })
    } else if var_p(t) {
        match lookup(t)? {
            Binding::Enode(r) => Some(Tmpl::Enode(r)),
            Binding::Value(r) => Some(Tmpl::Value(r)),
            Binding::Seq(_) => None,
        }
    } else {
        // A non-variable atom is short for a function symbol without arguments.
        Some(Tmpl::Node { fsym: FsymSrc::Const(crate::stochastic::export_val(t.clone())), items: Vec::new() })
    }
}

/// `expand-template` as a form, for bodies that run in the interpreter.
fn template_form(t: &Val) -> Val {
    if t.is_cons() {
        let head = t.car();
        let fsym = if var_p(&head) { head } else { Val::list(&[Val::sym(syms().quote), head]) };
        let args = t.cdr();
        if args.iter().any(|a| seq_var_p(&a)) {
            let items = Val::list_from(args.iter().map(|a| if seq_var_p(&a) { a } else { tmpl("(list $0)", &[template_form(&a)]) }));
            tmpl("(make-enode-from-args $0 (append $@1))", &[fsym, items])
        } else {
            let items = Val::list_from(args.iter().map(|a| template_form(&a)));
            tmpl("(make-enode $0 $@1)", &[fsym, items])
        }
    } else if var_p(t) {
        t.clone()
    } else {
        template_form(&Val::list(std::slice::from_ref(t)))
    }
}

/// The local macro `yield-rewrite`: `(enode-merge top-node <template>)`.  The
/// walker fuses the merge with the construction of the node, as the compiler
/// macro of the original does.
pub fn yield_rewrite_macro(top_node: Symbol) -> Entry {
    macro_entry(syms().yield_rewrite, move |it, form, _| {
        let rhs = macro_args(it, form, 1)?.remove(0);
        Ok(tmpl("(enode-merge $0 $1)", &[Val::sym(top_node), template_form(&rhs)]))
    })
}

/// The arguments of a node of the template: each is found as soon as it is made.
unsafe fn push_items(it: &mut Interp, g: *mut Graph, regs: *const u64, items: &[Item], stack: &mut Vec<*mut Enode>) -> LResult<()> {
    unsafe {
        for item in items {
            match item {
                Item::One(t) => {
                    let e = build(it, g, regs, t, stack)?;
                    stack.push(e);
                }
                Item::Seq(s) => {
                    for e in seq_slice(regs, *s) {
                        stack.push(find(*e));
                    }
                }
            }
        }
        Ok(())
    }
}

#[inline(always)]
unsafe fn fsym_of(regs: *const u64, f: &FsymSrc) -> Raw {
    match f {
        FsymSrc::Const(v) => v.raw(),
        FsymSrc::Reg(r) => unsafe { *regs.add(*r as usize) },
    }
}

/// The representative of the enode a (sub)template stands for.
unsafe fn build(it: &mut Interp, g: *mut Graph, regs: *const u64, t: &Tmpl, stack: &mut Vec<*mut Enode>) -> LResult<*mut Enode> {
    unsafe {
        match t {
            Tmpl::Enode(r) => Ok(find((*regs.add(*r as usize) - TAG_OBJ) as *mut Enode)),
            Tmpl::Value(r) => {
                let e = enode_arg(it, *regs.add(*r as usize))?;
                check_owner(it, g, e)?;
                Ok(find(e))
            }
            Tmpl::Node { fsym, items } => {
                let base = stack.len();
                push_items(it, g, regs, items, stack)?;
                let e = intern(g, fsym_of(regs, fsym), &stack[base..]);
                stack.truncate(base);
                Ok(find(e))
            }
        }
    }
}

/// `(yield-rewrite RHS)`: merge the eclass of `top` with the instance of the template.
unsafe fn yield_native(it: &mut Interp, g: *mut Graph, top: *mut Enode, regs: *const u64, t: &Tmpl, stack: &mut Vec<*mut Enode>) -> LResult<()> {
    unsafe {
        stack.clear();
        match t {
            Tmpl::Enode(r) => merge_in(it, g, top, (*regs.add(*r as usize) - TAG_OBJ) as *mut Enode),
            Tmpl::Value(r) => {
                let e = super::enode_arg_named(it, *regs.add(*r as usize), "Y")?;
                check_owner(it, g, e)?;
                merge_in(it, g, top, e)
            }
            Tmpl::Node { fsym, items } => {
                push_items(it, g, regs, items, stack)?;
                intern_merge(it, g, top, fsym_of(regs, fsym), &stack[..])
            }
        }
    }
}

/// `(when GUARD (yield-rewrite RHS))`, the body `defrw` gives a plain rule.
fn canonical_body(body: &Val) -> Option<(Val, Val)> {
    let w = syms();
    if !(body.is_cons() && body.cdr().is_nil()) {
        return None;
    }
    let form = body.car();
    if !(form.is_proper_list() && form.list_len() == 3 && form.car().is_sym(w.when)) {
        return None;
    }
    let y = form.caddr();
    if !(y.is_proper_list() && y.list_len() == 2 && y.car().is_sym(w.yield_rewrite)) {
        return None;
    }
    Some((form.cadr(), y.cadr()))
}

/// `compute-rule-lambda` and `compile`.
fn compile_rule(it: &mut Interp, name: &Val, rule: &Val) -> LResult<Rc<CompiledRule>> {
    let _outside = crate::stochastic::OutsideAlloc::enter();
    let deps = Rc::new(Deps::default());
    let top_node = Symbol::uninterned("TOP-NODE");
    let pat = rule.car();
    let body = rule.cdr();

    // (do-match-all (top-node PAT) ...).  An error here is, in the original,
    // an error during macroexpansion inside COMPILE.
    let shown = prin1_to_string(&Val::list_star(
        &[Val::intern("DO-MATCH-ALL"), Val::list(&[Val::intern("TOP-NODE"), pat.clone()])],
        body.clone(),
    ));
    let compiled = compile_time(it, &shown, |it| {
        let mut c = Compiler::default();
        if var_p(&pat) {
            // A single variable scans every eclass.
            let node = c.new_reg();
            c.ops.push(Op::ForClassList { node });
            c.bind(pat.as_symbol().unwrap(), Binding::Enode(node), false);
            c.bind(top_node, Binding::Enode(node), false);
        } else {
            let mut entries = Vec::new();
            parse_pattern(it, &pat, top_node, &mut entries)?;
            c.expand_match(it, &mut Vec::new(), &entries)?;
        }
        Ok(c)
    })?;
    let c = match compiled {
        Ok(c) => c,
        Err(text) => return Ok(Rc::new(CompiledRule { name: name.clone(), rule: rule.clone(), kind: Kind::Broken(text), deps })),
    };

    let visible = c.visible();
    let names: Vec<Symbol> = visible.iter().map(|(s, _)| *s).collect();
    let params: Vec<Binding> = visible.iter().map(|(_, b)| *b).collect();
    let top = match c.lookup(top_node) {
        Some(Binding::Enode(r)) => r,
        _ => unreachable!(),
    };
    let env = rule_env(&deps, top_node);
    let saved = std::mem::replace(&mut it.defer_macro_errors, true);
    let native = canonical_body(&body).and_then(|(guard, rhs)| native_template(&visible, &rhs).map(|t| (guard, t)));
    let r = match native {
        Some((guard, t)) if guard.is_sym(Symbol::t()) => Ok(Body::Native(t)),
        Some((guard, t)) => {
            body_closure(it, "RULE-GUARD", &names, &Val::list(std::slice::from_ref(&guard)), &env).map(|g| {
                let fast = FastBody::of(&g);
                Body::Guarded(g, fast, t)
            })
        }
        None => body_closure(it, "RULE-BODY", &names, &body, &env).map(Body::Lisp),
    };
    it.defer_macro_errors = saved;
    let body = r?;
    Ok(Rc::new(CompiledRule {
        name: name.clone(),
        rule: rule.clone(),
        kind: Kind::Ready { ops: c.ops, nregs: c.nregs, top, params, body, _consts: c.consts },
        deps,
    }))
}

const INLINE_REGS: usize = 32;

/// Call a compiled rule: `(funcall rule :match-limit LIMIT)`.
fn run_rule(it: &mut Interp, rule: &CompiledRule, match_limit: Option<i64>) -> LResult<Val> {
    let (ops, nregs, top, params, body) = match &rule.kind {
        Kind::Broken(text) => return Err(it.err("COMPILED-PROGRAM-ERROR", text.clone())),
        Kind::Ready { ops, nregs, top, params, body, .. } => (ops, *nregs, *top as usize, params, body),
    };
    let (_keep, g) = current_graph(it)?;
    let mut inline = [0u64; INLINE_REGS];
    let mut spill: Vec<u64>;
    let regs: *mut u64 = if nregs <= INLINE_REGS {
        inline.as_mut_ptr()
    } else {
        spill = vec![0u64; nregs];
        spill.as_mut_ptr()
    };
    unsafe {
        let _matching = MatchGuard::enter(g);
        if let Some(limit) = match_limit {
            // The matches are counted before any is acted upon.
            let mut remaining = limit;
            let mut count = |it: &mut Interp, _: *mut u64| -> LResult<()> {
                remaining -= 1;
                if remaining < 0 {
                    let cond = crate::builtins::control::make_condition_of_type(
                        it,
                        Symbol::intern("MATCH-LIMIT-EXCEEDED"),
                        &[
                            Val::keyword("NAME").raw(),
                            rule.name.raw(),
                            Val::keyword("RULE").raw(),
                            rule.rule.raw(),
                            Val::keyword("MATCH-LIMIT").raw(),
                            make_fixnum(limit),
                        ],
                    )?;
                    return Err(it.signal_error(cond));
                }
                Ok(())
            };
            exec(ops, 0, g, it, regs, &mut count)?;
        }
        match body {
            Body::Native(t) => {
                let mut stack: Vec<*mut Enode> = Vec::with_capacity(16);
                let mut apply = |it: &mut Interp, regs: *mut u64| -> LResult<()> {
                    let top = (*regs.add(top) - TAG_OBJ) as *mut Enode;
                    yield_native(it, g, top, regs, t, &mut stack)
                };
                exec(ops, 0, g, it, regs, &mut apply)?;
            }
            Body::Guarded(guard, fast, t) => {
                let mut stack: Vec<*mut Enode> = Vec::with_capacity(16);
                let mut apply = |it: &mut Interp, regs: *mut u64| -> LResult<()> {
                    let passed = match fast {
                        Some(fast) => fast.run(it, params, regs)?,
                        None => call_body(it, guard, params, regs)?,
                    };
                    if passed.is_nil() {
                        return Ok(());
                    }
                    let top = (*regs.add(top) - TAG_OBJ) as *mut Enode;
                    yield_native(it, g, top, regs, t, &mut stack)
                };
                exec(ops, 0, g, it, regs, &mut apply)?;
            }
            Body::Lisp(f) => {
                let mut apply = |it: &mut Interp, regs: *mut u64| -> LResult<()> { call_body(it, f, params, regs).map(|_| ()) };
                exec(ops, 0, g, it, regs, &mut apply)?;
            }
        }
    }
    Ok(Val::NIL)
}

/// The function object of a rule: `(lambda (&key match-limit) ...)`.
fn rule_function(rule: Rc<CompiledRule>) -> Val {
    Val::new_obj(Payload::Native(Box::new(move |it: &mut Interp, args: &[Raw]| {
        if args.len() % 2 != 0 {
            return Err(it.program_error("odd number of &KEY arguments"));
        }
        let key = Symbol::keyword("MATCH-LIMIT");
        let mut limit: Option<Raw> = None;
        for pair in args.chunks(2) {
            if pair[0] == symbol_raw(key) {
                limit.get_or_insert(pair[1]);
            } else if pair[0] != symbol_raw(Symbol::keyword("ALLOW-OTHER-KEYS")) {
                return Err(it.program_error(format!("unknown &KEY argument: {}", crate::printer::raw_to_string(pair[0], true))));
            }
        }
        let limit = match limit {
            None | Some(NIL) => None,
            Some(r) if is_fixnum(r) => Some(fixnum_value(r)),
            // No fixnum counter runs out before a bignum limit does.
            Some(r) if matches!(payload(r), Some(Payload::Big(_))) => None,
            Some(r) => return Err(it.type_error(r, "FIXNUM")),
        };
        run_rule(it, &rule, limit)
    })))
}

fn cache_key(rule_set: &Val, rule: &Val) -> Val {
    Val::list(&[rule_set.clone(), rule.clone()])
}

fn install_rule(it: &mut Interp, rule_set: &Val, rule: &Val) -> LResult<Val> {
    let compiled = compile_rule(it, rule_set, rule)?;
    let func = rule_function(compiled.clone());
    let entry = Rc::new(RuleEntry { func: func.clone(), rule: compiled });
    let key = crate::stochastic::export_val(cache_key(rule_set, rule));
    it.eqsat.rules.insert(key, Val::any(entry, "COMPILED-RULE"));
    Ok(func)
}

/// `compiled-rules`: an alist of `((function included-from...) ...)`.
pub fn compiled_rules(it: &mut Interp, name: &Val) -> LResult<Val> {
    fn process(it: &mut Interp, rule_set: &Val, top: &Val, warned: &mut bool, depth: usize) -> LResult<Vec<Vec<Val>>> {
        if depth > 1000 {
            return Err(it.err("STORAGE-CONDITION", "Control stack exhausted (a rule set includes itself?)"));
        }
        let mut entries: Vec<Vec<Val>> = Vec::new();
        for rule in get_rules(it, rule_set)?.iter() {
            if rule.is_symbol() {
                entries.extend(process(it, &rule, top, warned, depth + 1)?);
                continue;
            }
            let key = cache_key(rule_set, &rule);
            let cached = it.eqsat.rules.get(key.raw()).and_then(|v| v.as_any::<RuleEntry>());
            let func = match cached {
                // A rule that reads analyses was compiled against their types.
                Some(entry) if entry.rule.deps.current(it) => entry.func.clone(),
                _ => {
                    if !*warned {
                        let form = Val::list(&[Val::intern("PRECOMPILE-EQSAT-RULE-SET"), top.clone()]);
                        let warning = crate::builtins::control::make_condition_of_type(
                            it,
                            Symbol::intern("RUNTIME-COMPILE-WARNING"),
                            &[Val::keyword("FORM").raw(), form.raw()],
                        )?;
                        it.warn(warning)?;
                        *warned = true;
                    }
                    install_rule(it, rule_set, &rule)?
                }
            };
            entries.push(vec![func]);
        }
        // (mapcar (rcurry #'append (list rule-set)) ...)
        for e in &mut entries {
            e.push(rule_set.clone());
        }
        Ok(entries)
    }
    let mut warned = false;
    let entries = process(it, name, name, &mut warned, 0)?;
    Ok(Val::list_from(entries.iter().map(|e| Val::list(e))))
}

/// What `precompile-eqsat-rule-set` does for one rule: compile it and put it in the cache.
pub fn precompile_rule(it: &mut Interp, rule_set: &Val, rule: &Val) -> LResult<Val> {
    install_rule(it, rule_set, rule)
}
