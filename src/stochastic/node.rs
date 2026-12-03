//! Rose nodes: the terms of a running search.
//!
//! In the original a node is a simple-vector `#(weight n-rewrites fsym
//! analysis... arg...)`.  Here it is a block of 8-byte words with the same
//! logical layout behind a header word:
//!
//! ```text
//!   word 0      length of the Lisp vector (low 32 bits) | collector flags
//!   word 1      weight, as the bits of an f32           (vector index 0)
//!   word 2      n-rewrites, as a machine integer        (vector index 1)
//!   word 3      fsym                                    (vector index 2)
//!   word 4...   analysis values, then arguments         (vector index 3...)
//! ```
//!
//! `offset` is, as in the original, the vector index of the first argument:
//! 3 plus the number of analyses of the rule set.

use super::heap::{adopt, cur_ctx};
use crate::builtins::{fix, index, prim, v};
use crate::interp::{Frame, Interp, LResult, Prim};
use crate::ir::{Ir, VarInfo};
use crate::symbol::Symbol;
use crate::value::*;
use crate::walker::{Entry, Env};
use std::rc::Rc;

/// Not in the nursery: the collector neither moves nor traces the node.
pub const NODE_OLD: u64 = 1 << 32;
/// Moved by the collector; word 1 holds the new address.
pub const NODE_FORWARDED: u64 = 1 << 33;
/// Outlives its search.
pub const NODE_PERMANENT: u64 = 1 << 34;

/// Vector index of the first analysis slot (`+rose-node-args-offset+`).
pub const ARGS_OFFSET: usize = 3;

#[inline(always)]
pub fn node_ptr(r: Raw) -> *mut u64 {
    debug_assert!(is_node(r));
    (r - TAG_NODE) as *mut u64
}
/// The length of the node as a Lisp vector.
#[inline(always)]
pub fn node_len(r: Raw) -> usize {
    unsafe { *node_ptr(r) as u32 as usize }
}
#[inline(always)]
pub fn node_weight(r: Raw) -> f32 {
    unsafe { f32::from_bits(*node_ptr(r).add(1) as u32) }
}
#[inline(always)]
pub fn set_node_weight(r: Raw, w: f32) {
    unsafe { *node_ptr(r).add(1) = w.to_bits() as u64 }
}
#[inline(always)]
pub fn node_n_rewrites(r: Raw) -> i64 {
    unsafe { *node_ptr(r).add(2) as i64 }
}
#[inline(always)]
pub fn set_node_n_rewrites(r: Raw, n: i64) {
    unsafe { *node_ptr(r).add(2) = n as u64 }
}
#[inline(always)]
pub fn node_fsym(r: Raw) -> Raw {
    unsafe { *node_ptr(r).add(3) }
}
/// The word at vector index `j` (2 or more: fsym, analyses, arguments).
#[inline(always)]
pub fn node_slot(r: Raw, j: usize) -> Raw {
    unsafe { *node_ptr(r).add(j + 1) }
}
#[inline(always)]
pub fn set_node_slot(r: Raw, j: usize, value: Raw) {
    unsafe { *node_ptr(r).add(j + 1) = value }
}
/// Bytes a node of vector length `len` occupies (allocations are multiples of 16).
#[inline(always)]
pub fn node_bytes(len: usize) -> usize {
    (8 * (len + 1) + 15) & !15
}

impl super::SearchCtx {
    /// A fresh node with weight 0.0, n-rewrites -1 and every other slot unset.
    #[inline(always)]
    pub fn new_node(&mut self, len: usize) -> Raw {
        let p = self.alloc(node_bytes(len)) as *mut u64;
        unsafe {
            *p = len as u64;
            *p.add(1) = 0;
            *p.add(2) = (-1i64) as u64;
        }
        p as u64 + TAG_NODE
    }

    /// `node-replace-arg`: a copy of `node` with argument `i` replaced; the
    /// rose data and the analyses are left for `finalize-node` to fill in.
    #[inline]
    pub fn node_replace_arg(&mut self, node: Raw, i: usize, new_arg: Raw, offset: usize) -> Raw {
        let len = node_len(node);
        let new = self.new_node(len);
        set_node_slot(new, 2, node_fsym(node));
        for j in ARGS_OFFSET..offset {
            set_node_slot(new, j, make_fixnum(0));
        }
        for j in offset..len {
            set_node_slot(new, j, node_slot(node, j));
        }
        if offset + i < len {
            set_node_slot(new, offset + i, new_arg);
        }
        new
    }
}

/// The element of a node seen as a Lisp vector.
pub fn node_svref(it: &mut Interp, r: Raw, i: usize) -> LResult<Val> {
    if i >= node_len(r) {
        return Err(it.error(format!("Invalid index {} for a rose node of length {}.", i, node_len(r))));
    }
    Ok(match i {
        0 => Val::single(node_weight(r)),
        1 => Val::int(node_n_rewrites(r)),
        _ => Val::from_borrowed(node_slot(r, i)),
    })
}

pub fn node_equal(x: Raw, y: Raw, offset: usize) -> bool {
    if x == y {
        return true;
    }
    match (is_node(x), is_node(y)) {
        (false, false) => raw_eql(x, y),
        (true, true) => {
            let len = node_len(x);
            len == node_len(y)
                && raw_eql(node_fsym(x), node_fsym(y))
                && (offset..len).all(|j| node_equal(node_slot(x, j), node_slot(y, j), offset))
        }
        _ => false,
    }
}

pub fn seq_equal(xs: Raw, ys: Raw, offset: usize) -> bool {
    let (mut a, mut b) = (xs, ys);
    while is_cons(a) && is_cons(b) {
        if !node_equal(raw_car(a), raw_car(b), offset) {
            return false;
        }
        a = raw_cdr(a);
        b = raw_cdr(b);
    }
    !is_cons(a) && !is_cons(b)
}

/// `(fastexp2 p (constant-for-fastexp2 base))`: an approximation of `base^p`.
#[inline(always)]
pub fn fastexp2(p: i64, base_constant: i64) -> f32 {
    let x = p.wrapping_mul(base_constant).wrapping_add((127 << 23) - 366393);
    let top = 1e20f32.to_bits() as i64;
    f32::from_bits(x.min(top).max(0) as u32)
}

/// `(constant-for-fastexp2 (exp (/ beta 2)))`, in SBCL's single-float arithmetic.
pub fn beta_constant(beta: f32) -> i64 {
    use crate::number::Num;
    let scaled = Num::Single(beta)
        .div(&Num::Fix(2))
        .map(|half| half.exp())
        .and_then(|base| base.log(&Num::Fix(2)))
        .and_then(|l| Num::Fix(1 << 23).mul(&l).floor(&Num::Fix(1)));
    match scaled {
        Ok((q, _)) => q.to_i64().unwrap_or(i64::MAX),
        Err(_) => i64::MAX,
    }
}

// ----- evaluation of the node-building IR

pub fn eval_make_node(it: &mut Interp, offset: u32, fsym: &Ir, items: &[(bool, Ir)], fr: Frame) -> LResult<Val> {
    let base = it.stack.len();
    for (_, ir) in items {
        let pushed = match it.eval(ir, fr) {
            Ok(x) => {
                if it.stack.len() >= it.stack_slots {
                    Err(it.stack_exhausted())
                } else {
                    it.stack.push(x);
                    Ok(())
                }
            }
            Err(e) => Err(e),
        };
        if let Err(e) = pushed {
            it.stack.truncate(base);
            return Err(e);
        }
    }
    it.mv_set = false;
    let f = match it.eval(fsym, fr) {
        Ok(f) => f,
        Err(e) => {
            it.stack.truncate(base);
            return Err(e);
        }
    };
    it.mv_set = false;
    let mut n = 0;
    for (k, (is_seq, _)) in items.iter().enumerate() {
        if *is_seq {
            let list = &it.stack[base + k];
            if !list.is_proper_list() {
                let r = list.raw();
                it.stack.truncate(base);
                return Err(it.type_error(r, "LIST"));
            }
            n += list.list_len();
        } else {
            n += 1;
        }
    }
    let ctx = it.search;
    if ctx.is_null() {
        it.stack.truncate(base);
        return Err(it.error("Rose nodes can only be built while a stochastic search is running."));
    }
    let offset = offset as usize;
    let node = unsafe { (*ctx).new_node(offset + n) };
    set_node_slot(node, 2, adopt(f));
    for j in ARGS_OFFSET..offset {
        set_node_slot(node, j, make_fixnum(0));
    }
    let mut j = offset;
    for (k, (is_seq, _)) in items.iter().enumerate() {
        let item = std::mem::take(&mut it.stack[base + k]);
        if *is_seq {
            for x in item.iter() {
                set_node_slot(node, j, adopt(x));
                j += 1;
            }
        } else {
            set_node_slot(node, j, adopt(item));
            j += 1;
        }
    }
    it.stack.truncate(base);
    Ok(unsafe { Val::from_raw(node) })
}

pub fn eval_for_args(
    it: &mut Interp,
    node: &Ir,
    offset: u32,
    arg: &Rc<VarInfo>,
    index: Option<&VarInfo>,
    body: &Ir,
    fr: Frame,
) -> LResult<Val> {
    let node = it.eval(node, fr)?;
    it.mv_set = false;
    let r = node.raw();
    if !is_node(r) {
        return Err(it.type_error(r, "ROSE-NODE"));
    }
    let offset = offset as usize;
    for j in offset..node_len(r) {
        it.store_var(fr, arg, Val::from_borrowed(node_slot(r, j)));
        if let Some(ix) = index {
            it.store_var(fr, ix, Val::fixnum((j - offset) as i64));
        }
        it.eval(body, fr)?;
    }
    it.mv_set = false;
    Ok(Val::NIL)
}

pub fn eval_call_finalize(it: &mut Interp, node: Val) -> LResult<Val> {
    let ctx = it.search;
    if ctx.is_null() {
        return Err(it.error("Rose nodes can only be finalized while a stochastic search is running."));
    }
    let r = unsafe { super::search::call_finalize(ctx, it, node.raw()) }?;
    Ok(Val::from_borrowed(r))
}

// ----- special forms

fn fixnum_operand(it: &mut Interp, x: &Val, form: &Val) -> LResult<u32> {
    match x.as_fixnum() {
        Some(n) if n >= 0 => Ok(n as u32),
        _ => Err(it.program_error(format!("Bad offset in {}", crate::printer::prin1_to_string(form)))),
    }
}

/// `(%make-node offset fsym (:one form)|(:seq form)...)`
fn sf_make_node(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let offset = fixnum_operand(it, &form.cadr(), form)?;
    let fsym = it.walk(&form.caddr(), env)?;
    let seq = Symbol::keyword("SEQ");
    let mut items = Vec::new();
    for item in form.cdddr().iter() {
        items.push((item.car().is_sym(seq), it.walk(&item.cadr(), env)?));
    }
    Ok(Ir::MakeNode(offset, Box::new(fsym), items))
}

/// `(%do-node-args (arg offset node) body...)`; `arg` may be `(arg index)`.
fn sf_do_node_args(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let spec = form.cadr();
    let offset = fixnum_operand(it, &spec.cadr(), form)?;
    let node = it.walk(&spec.caddr(), env)?;
    let names = spec.car();
    let (arg_name, index_name) = if names.is_cons() { (names.car(), names.cadr()) } else { (names, Val::NIL) };
    let Some(arg_sym) = arg_name.as_symbol() else {
        return Err(it.program_error("Bad variable in %DO-NODE-ARGS"));
    };
    let depth = it.fn_stack.len() - 1;
    let arg = it.new_var(arg_sym);
    let mut env2 = env.push(Entry::Var(arg_sym, arg.clone(), depth));
    let index = match index_name.as_symbol().filter(|s| !s.is_nil()) {
        Some(s) => {
            let var = it.new_var(s);
            env2 = env2.push(Entry::Var(s, var.clone(), depth));
            Some(var)
        }
        None => None,
    };
    let body = it.walk_body(&form.cddr(), &env2)?;
    Ok(Ir::ForArgs(Box::new(node), offset, arg, index, Box::new(body)))
}

/// `(%call-finalize node)`
fn sf_call_finalize(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let x = it.walk(&form.cadr(), env)?;
    Ok(Ir::CallFinalize(Box::new(x)))
}

pub fn install_special_forms(it: &mut Interp) {
    let table: &[(&str, crate::walker::SpecialForm)] =
        &[("%MAKE-NODE", sf_make_node), ("%DO-NODE-ARGS", sf_do_node_args), ("%CALL-FINALIZE", sf_call_finalize)];
    for (name, f) in table {
        it.special_forms.insert(Symbol::intern(name), *f);
    }
}

// ----- primitives

fn node(it: &mut Interp, r: Raw) -> LResult<Raw> {
    if is_node(r) { Ok(r) } else { Err(it.type_error(r, "ROSE-NODE")) }
}

fn slot_index(it: &mut Interp, n: Raw, j: i64) -> LResult<usize> {
    if j >= 2 && (j as usize) < node_len(n) {
        Ok(j as usize)
    } else {
        Err(it.error(format!("Invalid index {} for a rose node of length {}.", j, node_len(n))))
    }
}

fn p_rose_node_p(_: &mut Interp, a: &[Raw]) -> LResult<Val> {
    Ok(Val::bool(is_node(a[0])))
}

fn p_fsym(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    Ok(Val::from_borrowed(node_fsym(node(it, a[0])?)))
}

fn p_weight(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    Ok(Val::single(node_weight(node(it, a[0])?)))
}

fn p_n_rewrites(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    Ok(Val::int(node_n_rewrites(node(it, a[0])?)))
}

fn p_set_n_rewrites(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = node(it, a[0])?;
    set_node_n_rewrites(n, fix(it, a[1])?);
    Ok(v(a[1]))
}

fn p_add_n_rewrites(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = node(it, a[0])?;
    let new = node_n_rewrites(n).wrapping_add(fix(it, a[1])?);
    set_node_n_rewrites(n, new);
    Ok(Val::int(new))
}

fn p_add_weight(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = node(it, a[0])?;
    if !is_single(a[1]) {
        return Err(it.type_error(a[1], "SINGLE-FLOAT"));
    }
    let new = node_weight(n) + single_value(a[1]);
    set_node_weight(n, new);
    Ok(Val::single(new))
}

fn p_node_slot(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = node(it, a[0])?;
    let j = fix(it, a[1])?;
    let j = slot_index(it, n, j)?;
    Ok(Val::from_borrowed(node_slot(n, j)))
}

fn p_node_set_slot(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = node(it, a[0])?;
    let j = fix(it, a[1])?;
    let j = slot_index(it, n, j)?;
    set_node_slot(n, j, adopt(v(a[2])));
    Ok(v(a[2]))
}

fn p_n_variadic_slots(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let offset = fix(it, a[0])?;
    let n = node(it, a[1])?;
    Ok(Val::fixnum(node_len(n) as i64 - offset))
}

fn p_get_variadic_slot(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (i, offset) = (fix(it, a[0])?, fix(it, a[1])?);
    let n = node(it, a[2])?;
    let j = slot_index(it, n, i + offset)?;
    Ok(Val::from_borrowed(node_slot(n, j)))
}

fn p_variadic_slot_from_end(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let from_end = fix(it, a[0])?;
    let n = node(it, a[1])?;
    let j = slot_index(it, n, node_len(n) as i64 - 1 - from_end)?;
    Ok(Val::from_borrowed(node_slot(n, j)))
}

fn p_variadic_slots_between(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (from_start, from_end, offset) = (index(it, a[0])?, index(it, a[1])?, index(it, a[2])?);
    let n = node(it, a[3])?;
    let len = node_len(n);
    let first = offset.max(2) + from_start;
    let mut b = ListBuilder::new();
    if from_end < len {
        for j in first..len - from_end {
            b.push(Val::from_borrowed(node_slot(n, j)));
        }
    }
    Ok(b.finish())
}

fn p_node_replace_arg(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = node(it, a[0])?;
    let (i, offset) = (index(it, a[1])?, index(it, a[3])?);
    let ctx = cur_ctx();
    if ctx.is_null() {
        return Err(it.error("Rose nodes can only be built while a stochastic search is running."));
    }
    let new_arg = adopt(v(a[2]));
    let new = unsafe { (*ctx).node_replace_arg(n, i, new_arg, offset.max(ARGS_OFFSET)) };
    Ok(unsafe { Val::from_raw(new) })
}

fn p_node_equal(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let offset = index(it, a[2])?;
    Ok(Val::bool(node_equal(a[0], a[1], offset.max(ARGS_OFFSET))))
}

fn p_seq_equal(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let offset = index(it, a[2])?;
    Ok(Val::bool(seq_equal(a[0], a[1], offset.max(ARGS_OFFSET))))
}

fn p_fastexp2_ctx(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let p = fix(it, a[0])?;
    let ctx = it.search;
    if ctx.is_null() {
        return Err(it.error("%FASTEXP2 used outside of a stochastic search."));
    }
    Ok(Val::single(fastexp2(p, unsafe { (*ctx).beta_constant })))
}

fn p_fastexp2(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    Ok(Val::single(fastexp2(fix(it, a[0])?, fix(it, a[1])?)))
}

fn p_constant_for_fastexp2(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let base = crate::builtins::num(it, a[0])?;
    let r = base.log(&crate::number::Num::Fix(2)).and_then(|l| crate::number::Num::Fix(1 << 23).mul(&l).floor(&crate::number::Num::Fix(1)));
    match r {
        Ok((q, _)) => Ok(Val::from_num(q)),
        Err(e) => Err(it.err("ARITHMETIC-ERROR", e.to_string())),
    }
}

fn p_set_last_fired(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let ctx = it.search;
    if !ctx.is_null() && is_symbol(a[0]) {
        unsafe { (*ctx).last_fired = a[0] };
    }
    Ok(v(a[0]))
}

pub static PRIMS: &[Prim] = &[
    prim!(pure "ROSE-NODE-P", 1, 1, p_rose_node_p),
    prim!(pure "ROSE-NODE-FSYM", 1, 1, p_fsym),
    prim!(pure "ROSE-NODE-WEIGHT", 1, 1, p_weight),
    prim!(pure "ROSE-NODE-N-REWRITES", 1, 1, p_n_rewrites),
    prim!("%NODE-SET-N-REWRITES", 2, 2, p_set_n_rewrites),
    prim!("%NODE-ADD-N-REWRITES", 2, 2, p_add_n_rewrites),
    prim!("%NODE-ADD-WEIGHT", 2, 2, p_add_weight),
    prim!(pure "%NODE-SLOT", 2, 2, p_node_slot),
    prim!("%NODE-SET-SLOT", 3, 3, p_node_set_slot),
    prim!(pure "N-VARIADIC-SLOTS", 2, 2, p_n_variadic_slots),
    prim!(pure "GET-VARIADIC-SLOT", 3, 3, p_get_variadic_slot),
    prim!(pure "VARIADIC-SLOT-FROM-END", 2, 2, p_variadic_slot_from_end),
    prim!(pure "VARIADIC-SLOTS-BETWEEN", 4, 4, p_variadic_slots_between),
    prim!("NODE-REPLACE-ARG", 4, 4, p_node_replace_arg),
    prim!(pure "NODE-EQUAL", 3, 3, p_node_equal),
    prim!(pure "SEQ-EQUAL", 3, 3, p_seq_equal),
    prim!(pure "%FASTEXP2", 1, 1, p_fastexp2_ctx),
    prim!(pure "FASTEXP2", 2, 2, p_fastexp2),
    prim!(pure "CONSTANT-FOR-FASTEXP2", 1, 1, p_constant_for_fastexp2),
    prim!("%SET-LAST-FIRED", 1, 1, p_set_last_fired),
];
