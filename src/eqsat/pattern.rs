//! Patterns: the original's `parse-pattern` and `expand-match`.
//!
//! The original expands a pattern into nested `dolist`s over the indexes of
//! the e-graph and lets the Lisp compiler do the rest.  Here the same
//! expansion yields a short program for a matcher ([`exec`]): one instruction
//! per loop, binding or test of the generated code, in the same order, so
//! that matches are found in the same order.
//!
//! The expansion itself is reproduced literally, including the names it gives
//! to its variables: whether a repeated variable is compared with its first
//! occurrence depends, in the original, on the *name* of a generated symbol
//! (see [`Compiler::expand_match`]).

use super::graph::*;
use crate::interp::{Interp, LResult};
use crate::printer::princ_to_string;
use crate::symbol::Symbol;
use crate::value::*;

pub type Reg = u16;

/// The arguments of a node from `start` up to `trailing` before the last:
/// what a sequence variable is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqRef {
    pub node: Reg,
    pub start: u32,
    pub trailing: u32,
}

/// What a variable of the generated code holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// An enode of the e-graph being matched.
    Enode(Reg),
    /// Any Lisp object: a function symbol.
    Value(Reg),
    /// A list of enodes.
    Seq(SeqRef),
}

#[derive(Clone, Copy, Debug)]
pub enum Op {
    /// Every node with this function symbol, from the index of the e-graph.
    ForGlobal { fsym: Raw, node: Reg },
    /// Every eclass (the pattern is a single variable).
    ForClassList { node: Reg },
    /// The nodes with this function symbol in the eclass of an argument.
    ForClassFsym { class: Reg, fsym: Raw, node: Reg },
    /// All the nodes in the eclass of an argument.
    ForClassAll { class: Reg, node: Reg },
    ArityEq { node: Reg, n: u32 },
    ArityGe { node: Reg, n: u32 },
    Fsym { node: Reg, dst: Reg },
    Arg { node: Reg, i: u32, dst: Reg },
    /// The argument `k` places before the last.
    ArgFromEnd { node: Reg, k: u32, dst: Reg },
    Eq { a: Reg, b: Reg },
    SeqEq { a: SeqRef, b: SeqRef },
    /// A sequence against a Lisp list held in a register.
    SeqEqValue { a: SeqRef, b: Reg },
    Fail,
}

pub struct ScopeEntry {
    pub sym: Symbol,
    pub binding: Binding,
    /// A variable made up by the expansion, which no body can name.
    pub internal: bool,
}

#[derive(Default)]
pub struct Compiler {
    pub ops: Vec<Op>,
    pub nregs: usize,
    /// The variables bound so far, innermost last.
    pub scope: Vec<ScopeEntry>,
    /// Keeps the constants of the program alive.
    pub consts: Vec<Val>,
}

/// One entry of a parsed pattern: `(eclass-var fsym . arg-vars)`.
pub struct PatEntry {
    var: Symbol,
    fsym: Val,
    arg_vars: Vec<Symbol>,
    /// Which of the argument variables are variables of the pattern (the
    /// others stand for sub-patterns).
    user: Vec<bool>,
}

pub fn var_p(v: &Val) -> bool {
    v.as_symbol().is_some_and(|s| s.is_var())
}

pub fn seq_var_p(v: &Val) -> bool {
    v.as_symbol().is_some_and(|s| s.is_seq_var())
}

/// `gensym-1`: a fresh symbol named after `thing`.
fn gensym_1(thing: &Val) -> Symbol {
    Symbol::gensym(&princ_to_string(thing))
}

/// `parse-pattern`
pub fn parse_pattern(it: &mut Interp, pat: &Val, eclass_var: Symbol, out: &mut Vec<PatEntry>) -> LResult<()> {
    if pat.is_cons() {
        let fsym = pat.car();
        let args = crate::builtins::list_to_vec(it, pat.cdr().raw())?;
        let arg_vars: Vec<Symbol> = args.iter().map(|a| if var_p(a) { a.as_symbol().unwrap() } else { gensym_1(&fsym) }).collect();
        let user = args.iter().map(var_p).collect();
        out.push(PatEntry { var: eclass_var, fsym, arg_vars: arg_vars.clone(), user });
        for (arg, var) in args.iter().zip(arg_vars) {
            if !var_p(arg) {
                parse_pattern(it, arg, var, out)?;
            }
        }
        Ok(())
    } else if var_p(pat) {
        Err(it.error("Single variable pattern should not be handled here."))
    } else {
        // A non-variable atom is short for a function symbol without arguments.
        parse_pattern(it, &Val::list(std::slice::from_ref(pat)), eclass_var, out)
    }
}

/// `seq-var-pos`
fn seq_var_pos(it: &mut Interp, arg_vars: &[Symbol]) -> LResult<Option<usize>> {
    let pos = arg_vars.iter().position(|s| s.is_seq_var());
    if let Some(p) = pos
        && arg_vars[p + 1..].iter().any(|s| s.is_seq_var())
    {
        let shown = Val::list_from(arg_vars.iter().map(|s| Val::sym(*s)));
        return Err(it.error(format!("Multiple sequence variables in {}.", princ_to_string(&shown))));
    }
    Ok(pos)
}

impl Compiler {
    pub fn new_reg(&mut self) -> Reg {
        let r = self.nregs;
        self.nregs += 1;
        assert!(r < Reg::MAX as usize, "pattern too large");
        r as Reg
    }

    pub fn bind(&mut self, sym: Symbol, binding: Binding, internal: bool) {
        self.scope.push(ScopeEntry { sym, binding, internal });
    }

    /// The innermost binding of a variable.
    pub fn lookup(&self, sym: Symbol) -> Option<Binding> {
        self.scope.iter().rev().find(|e| e.sym == sym).map(|e| e.binding)
    }

    fn constant(&mut self, v: &Val) -> Raw {
        let v = crate::stochastic::export_val(v.clone());
        let r = v.raw();
        self.consts.push(v);
        r
    }

    /// `expand-match`: code that solves for the entries of a parsed pattern.
    /// `bound` is the original's BOUND-VARS.
    pub fn expand_match(&mut self, it: &mut Interp, bound: &mut Vec<Symbol>, entries: &[PatEntry]) -> LResult<()> {
        for e in entries {
            // (lisp-var var): a variable met before gets a fresh name, after
            // the function symbol of the pattern it now occurs in.
            fn lisp_var(var: Symbol, fsym: &Val, bound: &mut Vec<Symbol>) -> (Symbol, bool) {
                if bound.contains(&var) {
                    (gensym_1(fsym), true)
                } else {
                    bound.push(var);
                    (var, false)
                }
            }
            let lisp_arg_vars: Vec<(Symbol, bool)> = e.arg_vars.iter().map(|v| lisp_var(*v, &e.fsym, bound)).collect();
            let n_args = e.arg_vars.len();
            let seq_pos = seq_var_pos(it, &e.arg_vars)?;
            let lhs_bound = bound.contains(&e.var);
            let fsym_sym = e.fsym.as_symbol().filter(|s| s.is_var());
            let fsym_var = fsym_sym.map(|s| lisp_var(s, &e.fsym, bound));
            let (node_var, node_made) = lisp_var(e.var, &e.fsym, bound);

            // The loop over the candidates.
            let node = self.new_reg();
            if fsym_var.is_some() {
                if !lhs_bound {
                    return Err(it.error("The assertion LHS-BOUND-P failed."));
                }
                match self.lookup(e.var) {
                    Some(Binding::Enode(class)) => self.ops.push(Op::ForClassAll { class, node }),
                    _ => self.ops.push(Op::Fail),
                }
            } else if lhs_bound {
                let fsym = self.constant(&e.fsym);
                match self.lookup(e.var) {
                    Some(Binding::Enode(class)) => self.ops.push(Op::ForClassFsym { class, fsym, node }),
                    _ => self.ops.push(Op::Fail),
                }
            } else {
                let fsym = self.constant(&e.fsym);
                self.ops.push(Op::ForGlobal { fsym, node });
            }
            self.bind(node_var, Binding::Enode(node), node_made);

            // Arity first, then the bindings (one parallel LET in the original).
            self.ops.push(match seq_pos {
                Some(_) => Op::ArityGe { node, n: n_args as u32 - 1 },
                None => Op::ArityEq { node, n: n_args as u32 },
            });
            let mut new: Vec<(Symbol, Binding, bool)> = Vec::new();
            if let Some((fv, made)) = fsym_var {
                let dst = self.new_reg();
                self.ops.push(Op::Fsym { node, dst });
                new.push((fv, Binding::Value(dst), made));
            }
            for (i, (lv, made)) in lisp_arg_vars.iter().enumerate() {
                let binding = match seq_pos {
                    Some(p) if i == p => {
                        Binding::Seq(SeqRef { node, start: i as u32, trailing: (n_args - i - 1) as u32 })
                    }
                    Some(p) if i > p => {
                        let dst = self.new_reg();
                        self.ops.push(Op::ArgFromEnd { node, k: (n_args - i - 1) as u32, dst });
                        Binding::Enode(dst)
                    }
                    _ => {
                        let dst = self.new_reg();
                        self.ops.push(Op::Arg { node, i: i as u32, dst });
                        Binding::Enode(dst)
                    }
                };
                new.push((*lv, binding, *made || !e.user[i]));
            }
            for (s, b, hidden) in &new {
                self.bind(*s, *b, *hidden);
            }

            // The tests.  A variable function symbol is always compared with
            // the variable of that name (itself, at its first occurrence).
            if let (Some((fv, _)), Some(fs)) = (fsym_var, fsym_sym)
                && fv != fs
            {
                let a = match self.lookup(fv) {
                    Some(Binding::Value(r)) => r,
                    _ => unreachable!(),
                };
                match self.lookup(fs) {
                    Some(Binding::Enode(b) | Binding::Value(b)) => self.ops.push(Op::Eq { a, b }),
                    // A list made for the occasion is never EQ to anything.
                    _ => self.ops.push(Op::Fail),
                }
            }
            // An argument variable met before is compared with its first
            // occurrence -- unless its fresh name looks like a variable, which
            // happens when the function symbol of the pattern is one: such a
            // repetition is not checked.
            for ((lv, _), var) in lisp_arg_vars.iter().zip(e.arg_vars.iter()) {
                if !(var.is_var() && !lv.is_var()) {
                    continue;
                }
                let mine = new.iter().find(|(s, _, _)| s == lv).map(|(_, b, _)| *b);
                let first = self.lookup(*var);
                self.ops.push(match (var.is_seq_var(), mine, first) {
                    (true, Some(Binding::Seq(a)), Some(Binding::Seq(b))) => Op::SeqEq { a, b },
                    (true, Some(Binding::Seq(a)), Some(Binding::Enode(b) | Binding::Value(b))) => Op::SeqEqValue { a, b },
                    (false, Some(Binding::Enode(a)), Some(Binding::Enode(b) | Binding::Value(b))) => Op::Eq { a, b },
                    _ => Op::Fail,
                });
            }
        }
        Ok(())
    }

    /// The variables a body can refer to, each with its innermost binding.
    pub fn visible(&self) -> Vec<(Symbol, Binding)> {
        let mut out: Vec<(Symbol, Binding)> = Vec::new();
        for e in self.scope.iter().rev() {
            if !e.internal && !out.iter().any(|(s, _)| *s == e.sym) {
                out.push((e.sym, e.binding));
            }
        }
        out.reverse();
        out
    }
}

// ----- running a program

#[inline(always)]
unsafe fn seq_bounds(regs: *const u64, s: SeqRef) -> (*mut *mut Enode, usize) {
    unsafe {
        let node = (*regs.add(s.node as usize) - TAG_OBJ) as *mut Enode;
        let n = Enode::nargs(node);
        // The arity test has made sure of `n >= start + trailing`.
        (Enode::args(node).add(s.start as usize), n - s.start as usize - s.trailing as usize)
    }
}

/// The elements of a sequence variable.
pub unsafe fn seq_slice<'a>(regs: *const u64, s: SeqRef) -> &'a [*mut Enode] {
    unsafe {
        let (p, n) = seq_bounds(regs, s);
        std::slice::from_raw_parts(p, n)
    }
}

/// Run `ops` from `pc`, calling `body` for every solution.
///
/// # Safety
/// `regs` must have room for the registers of the program and `g` must be the
/// e-graph of the enodes in them (it may be null for a program without
/// [`Op::ForGlobal`] and [`Op::ForClassList`]).  The indexes of the e-graph
/// must stay alive for the duration: see [`MatchGuard`].
pub unsafe fn exec<F>(ops: &[Op], mut pc: usize, g: *mut Graph, it: &mut Interp, regs: *mut u64, body: &mut F) -> LResult<()>
where
    F: FnMut(&mut Interp, *mut u64) -> LResult<()>,
{
    unsafe {
        macro_rules! enode {
            ($r:expr) => {
                (*regs.add($r as usize) - TAG_OBJ) as *mut Enode
            };
        }
        loop {
            if pc >= ops.len() {
                return body(it, regs);
            }
            match *ops.get_unchecked(pc) {
                Op::ArityEq { node, n } => {
                    if Enode::nargs(enode!(node)) != n as usize {
                        return Ok(());
                    }
                }
                Op::ArityGe { node, n } => {
                    if Enode::nargs(enode!(node)) < n as usize {
                        return Ok(());
                    }
                }
                Op::Fsym { node, dst } => *regs.add(dst as usize) = Enode::fsym(enode!(node)),
                Op::Arg { node, i, dst } => *regs.add(dst as usize) = Enode::raw(Enode::arg(enode!(node), i as usize)),
                Op::ArgFromEnd { node, k, dst } => {
                    let e = enode!(node);
                    *regs.add(dst as usize) = Enode::raw(Enode::arg(e, Enode::nargs(e) - 1 - k as usize));
                }
                Op::Eq { a, b } => {
                    if *regs.add(a as usize) != *regs.add(b as usize) {
                        return Ok(());
                    }
                }
                Op::SeqEq { a, b } => {
                    if seq_slice(regs, a) != seq_slice(regs, b) {
                        return Ok(());
                    }
                }
                Op::SeqEqValue { a, b } => {
                    let mut cur = *regs.add(b as usize);
                    for e in seq_slice(regs, a) {
                        if !is_cons(cur) || raw_car(cur) != Enode::raw(*e) {
                            return Ok(());
                        }
                        cur = raw_cdr(cur);
                    }
                    if cur != NIL {
                        return Ok(());
                    }
                }
                Op::Fail => return Ok(()),
                Op::ForGlobal { fsym, node } => {
                    let (segs, nsegs) = match (*g).fsym_index.get(&FsymKey(fsym)) {
                        Some(v) => (v.as_ptr(), v.len()),
                        None => return Ok(()),
                    };
                    for s in 0..nsegs {
                        let seg = *segs.add(s);
                        for j in 0..seg.len {
                            *regs.add(node as usize) = Enode::raw(*seg.nodes.add(j));
                            exec(ops, pc + 1, g, it, regs, body)?;
                        }
                    }
                    return Ok(());
                }
                Op::ForClassList { node } => {
                    let classes = (*g).class_list.clone();
                    for &class in classes.iter() {
                        *regs.add(node as usize) = Enode::raw(class);
                        exec(ops, pc + 1, g, it, regs, body)?;
                    }
                    return Ok(());
                }
                Op::ForClassFsym { class, fsym, node } => {
                    // The index is the single source of truth: no `find` here.
                    let info = (*enode!(class)).core.info;
                    if info.is_null() {
                        return Ok(());
                    }
                    let entries = (*info).index;
                    let n = (*info).index_len;
                    for k in 0..n {
                        let entry = *entries.add(k);
                        if fsym_eql(entry.fsym, fsym) {
                            for j in 0..entry.len {
                                *regs.add(node as usize) = Enode::raw(*entry.nodes.add(j));
                                exec(ops, pc + 1, g, it, regs, body)?;
                            }
                            break;
                        }
                    }
                    return Ok(());
                }
                Op::ForClassAll { class, node } => {
                    let info = (*enode!(class)).core.info;
                    if info.is_null() {
                        return Ok(());
                    }
                    let entries = (*info).index;
                    let n = (*info).index_len;
                    for k in 0..n {
                        let entry = *entries.add(k);
                        for j in 0..entry.len {
                            *regs.add(node as usize) = Enode::raw(*entry.nodes.add(j));
                            exec(ops, pc + 1, g, it, regs, body)?;
                        }
                    }
                    return Ok(());
                }
            }
            pc += 1;
        }
    }
}

/// The value of a variable for a Lisp body.  A sequence becomes a fresh list.
pub unsafe fn binding_value(regs: *const u64, b: Binding) -> Val {
    unsafe {
        match b {
            Binding::Enode(r) | Binding::Value(r) => Val::from_borrowed(*regs.add(r as usize)),
            Binding::Seq(s) => {
                let mut out = ListBuilder::new();
                for e in seq_slice(regs, s) {
                    out.push(Val::from_borrowed(Enode::raw(*e)));
                }
                out.finish()
            }
        }
    }
}
