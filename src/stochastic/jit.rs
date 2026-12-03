//! The JIT: the four functions of a rule set as machine code.
//!
//! The original gets its speed from `compile`: a rule set becomes a handful of
//! Lisp functions that SBCL turns into machine code specialized on the rules.
//! Here the walked forms of those functions ([`crate::ir::Ir`]) are translated
//! with Cranelift.  The interpreter stays the reference: every construct
//! compiles either to code that does what the interpreter does, or to a call
//! of the very routine the interpreter uses.
//!
//! * **Values** are the interpreter's tagged words.  Compiled code does no
//!   reference counting: between two safepoints of the driver nothing a search
//!   can reach is freed, because whatever is reference counted is kept alive
//!   either by a long-lived owner (a constant of the code) or by the registry
//!   of the search ([`super::heap`]).  The runtime entry points below put the
//!   values they return into the registry.
//! * **Fast paths and slow paths.**  An operation whose operands have the
//!   expected shape (fixnums, nodes, ...) is done inline; anything else calls
//!   the primitive itself, so errors and unusual types behave exactly as in
//!   the interpreter.
//! * **Types** are inferred to drop checks: a variable that is never assigned
//!   has the type of its initial value; an assigned variable or an analysis
//!   slot of a node is assumed to have its declared type, every store is
//!   checked against the assumption at compile time, and a violated assumption
//!   is dropped before compiling again.  Declarations are never trusted.
//! * **Everything else** (closures, dynamic bindings, handlers, multiple
//!   values, ...) is evaluated by the interpreter in place: such a subtree is a
//!   "site", entered with the variables it reads copied into an interpreter
//!   frame.  A function that cannot be compiled even so stays interpreted.

use super::node::*;
use super::search::SearchCtx;
use crate::interp::{Frame, Interp, Prim, Unwind};
use crate::ir::{Capture, Ir, LambdaDef, VarInfo, VarRef};
use crate::symbol::Symbol;
use crate::types::TypeSpec;
use crate::value::*;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    self, AbiParam, Block, BlockArg, FuncRef, InstBuilder, MemFlagsData, SigRef, StackSlot, StackSlotData,
    StackSlotKind, Value, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use std::collections::HashMap;
use std::mem::offset_of;
use std::rc::Rc;

pub type FinalizeFn = unsafe extern "C" fn(*mut SearchCtx, Raw) -> Raw;
pub type SampleInfFn = unsafe extern "C" fn(*mut SearchCtx, Raw, Raw) -> Raw;
pub type SampleFinFn = unsafe extern "C" fn(*mut SearchCtx, Raw, f32) -> Raw;
pub type GetCostFn = unsafe extern "C" fn(*mut SearchCtx, Raw) -> Raw;

/// The machine code of a rule set.  A function that could not be compiled is `None`.
pub struct JitCode {
    module: Option<JITModule>,
    pub finalize: Option<FinalizeFn>,
    pub sample_inf: Option<SampleInfFn>,
    pub sample_fin: Option<SampleFinFn>,
    pub get_cost: Option<GetCostFn>,
    /// What the code points to.
    _sites: Vec<Box<Site>>,
    _descs: Vec<Box<NodeDesc>>,
    /// The global functions the code is specialised on: it calls their
    /// compiled bodies, which are only right for these definitions.
    deps: Vec<(Symbol, Val)>,
}

impl JitCode {
    /// Has a function the code is specialised on been redefined?
    pub fn stale(&self, it: &mut Interp) -> bool {
        self.deps.iter().any(|(s, f)| it.cell(*s).function.raw() != f.raw())
    }
}

impl Drop for JitCode {
    fn drop(&mut self) {
        if let Some(m) = self.module.take() {
            // The rule set is going away, so none of its code is running.
            unsafe { m.free_memory() };
        }
    }
}

fn env_flag(name: &str) -> Option<bool> {
    std::env::var(name).ok().map(|v| !(v.is_empty() || v == "0"))
}

/// `GGS_JIT=0` keeps everything in the interpreter.
pub fn enabled() -> bool {
    env_flag("GGS_JIT").unwrap_or(true)
}

fn debug() -> bool {
    env_flag("GGS_JIT_DEBUG").unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Ty {
    /// No value: control does not get here.
    Never,
    Any,
    /// Anything but a rose node.
    NonNode,
    /// A node of the rule set whose vector has at least this many elements.
    Node(u32),
    /// A fixnum within inclusive bounds.
    Fix(i64, i64),
    Single,
}

fn join(a: Ty, b: Ty) -> Ty {
    match (a, b) {
        (Ty::Never, x) | (x, Ty::Never) => x,
        (Ty::Any, _) | (_, Ty::Any) => Ty::Any,
        (Ty::Node(m), Ty::Node(n)) => Ty::Node(m.min(n)),
        (Ty::Node(_), _) | (_, Ty::Node(_)) => Ty::Any,
        (Ty::Fix(a, b), Ty::Fix(c, d)) => Ty::Fix(a.min(c), b.max(d)),
        (Ty::Single, Ty::Single) => Ty::Single,
        _ => Ty::NonNode,
    }
}

/// Is every value of type `a` a value of type `b`?
fn subtype(a: Ty, b: Ty) -> bool {
    match (a, b) {
        (Ty::Never, _) | (_, Ty::Any) => true,
        (Ty::Node(m), Ty::Node(n)) => m >= n,
        (Ty::Fix(a, b), Ty::Fix(c, d)) => a >= c && b <= d,
        (Ty::Single, Ty::Single) => true,
        (Ty::Fix(..) | Ty::Single | Ty::NonNode, Ty::NonNode) => true,
        _ => false,
    }
}

/// What is known of a value of type `cur` once `fact` has been established.
fn meet(cur: Ty, fact: Ty) -> Ty {
    match (cur, fact) {
        (Ty::Node(m), Ty::Node(n)) => Ty::Node(m.max(n)),
        (Ty::Any, f) => f,
        (c, _) => c,
    }
}

fn spec_ty(spec: &TypeSpec) -> Ty {
    if let Some((lo, hi)) = spec.fixnum_range() {
        return Ty::Fix(lo, hi);
    }
    match spec {
        TypeSpec::SingleFloat => Ty::Single,
        _ => Ty::Any,
    }
}

fn fix_range(lo: i128, hi: i128) -> Option<Ty> {
    let ok = |n: i128| (MOST_NEGATIVE_FIXNUM as i128..=MOST_POSITIVE_FIXNUM as i128).contains(&n);
    if ok(lo) && ok(hi) { Some(Ty::Fix(lo as i64, hi as i64)) } else { None }
}

// ---------------------------------------------------------------------------
// The runtime: what compiled code calls
// ---------------------------------------------------------------------------

/// A subtree the interpreter evaluates on behalf of compiled code.
pub struct Site {
    ir: *const Ir,
    nslots: u32,
    /// Frame slots of the variables copied in, in the order of the spill area.
    ins: Box<[u32]>,
    /// Frame slots of the variables copied back.
    outs: Box<[u32]>,
}

/// The shape of a node built from a template with sequence variables.
pub struct NodeDesc {
    offset: u32,
    seq: Box<[bool]>,
}

/// Give a value that compiled code will hold to the registry of the search.
#[inline(always)]
unsafe fn keep(ctx: *mut SearchCtx, v: Val) -> Raw {
    let r = v.raw();
    if is_counted_ptr(r) {
        unsafe { (*ctx).heap.registry.push(v) };
    } else {
        std::mem::forget(v);
    }
    r
}

#[inline(always)]
unsafe fn fail(ctx: *mut SearchCtx, e: Unwind) -> Raw {
    unsafe { (*ctx).pending = Some(e) };
    ERR_SENTINEL
}

unsafe extern "C" fn rt_call_prim(ctx: *mut SearchCtx, prim: *const Prim, args: *const Raw, n: usize) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        let args = std::slice::from_raw_parts(args, n);
        it.mv_set = false;
        match ((*prim).func)(it, args) {
            Ok(v) => keep(ctx, v),
            Err(e) => fail(ctx, e),
        }
    }
}

unsafe extern "C" fn rt_call_global(ctx: *mut SearchCtx, sym: Raw, args: *const Raw, n: usize) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        let args = std::slice::from_raw_parts(args, n);
        let s = raw_symbol(sym);
        let f = it.cell(s).function.clone();
        if f.is_unbound() {
            let e = it.err("UNDEFINED-FUNCTION", format!("The function {} is undefined.", s.name()));
            return fail(ctx, e);
        }
        match it.apply_raw_mv(f.raw(), args) {
            Ok(v) => keep(ctx, v),
            Err(e) => fail(ctx, e),
        }
    }
}

unsafe extern "C" fn rt_funcall(ctx: *mut SearchCtx, f: Raw, args: *const Raw, n: usize) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        let args = std::slice::from_raw_parts(args, n);
        match it.apply_raw_mv(f, args) {
            Ok(v) => keep(ctx, v),
            Err(e) => fail(ctx, e),
        }
    }
}

unsafe extern "C" fn rt_global(ctx: *mut SearchCtx, sym: Raw) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        let s = raw_symbol(sym);
        let v = it.cell(s).value.clone();
        if v.is_unbound() {
            let e = it.err("UNBOUND-VARIABLE", format!("The variable {} is unbound.", s.name()));
            return fail(ctx, e);
        }
        keep(ctx, v)
    }
}

unsafe extern "C" fn rt_set_global(ctx: *mut SearchCtx, sym: Raw, v: Raw) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        it.mv_set = false;
        it.set_symbol_value(raw_symbol(sym), Val::from_borrowed(v));
        v
    }
}

unsafe extern "C" fn rt_function(ctx: *mut SearchCtx, sym: Raw) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        match it.function_value(raw_symbol(sym)) {
            Ok(v) => keep(ctx, v),
            Err(e) => fail(ctx, e),
        }
    }
}

unsafe extern "C" fn rt_eval_site(ctx: *mut SearchCtx, site: *const Site, spill: *mut Raw) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        let site = &*site;
        let base = it.stack.len();
        let top = base + site.nslots as usize;
        if top > it.stack_slots {
            let e = it.stack_exhausted();
            return fail(ctx, e);
        }
        it.stack.resize(top, Val::NIL);
        for (k, slot) in site.ins.iter().enumerate() {
            it.stack[base + *slot as usize] = Val::from_borrowed(*spill.add(k));
        }
        let fr = Frame { fp: base, caps: std::ptr::null() };
        let r = it.eval(&*site.ir, fr);
        for (k, slot) in site.outs.iter().enumerate() {
            let v = std::mem::take(&mut it.stack[base + *slot as usize]);
            *spill.add(k) = keep(ctx, v);
        }
        it.stack.truncate(base);
        match r {
            Ok(v) => keep(ctx, v),
            Err(e) => fail(ctx, e),
        }
    }
}

unsafe extern "C" fn rt_alloc_slow(ctx: *mut SearchCtx, bytes: usize) -> usize {
    unsafe { (*ctx).alloc_slow(bytes) }
}

/// A value read out of a reference-counted cons: the cons may let go of it
/// while compiled code still holds it.
unsafe extern "C" fn rt_adopt(ctx: *mut SearchCtx, v: Raw) -> Raw {
    unsafe { keep(ctx, Val::from_borrowed(v)) }
}

unsafe extern "C" fn rt_make_node_seq(ctx: *mut SearchCtx, desc: *const NodeDesc, fsym: Raw, items: *const Raw) -> Raw {
    unsafe {
        let d = &*desc;
        let items = std::slice::from_raw_parts(items, d.seq.len());
        let mut n = 0;
        for (k, is_seq) in d.seq.iter().enumerate() {
            if *is_seq {
                let list = Val::from_borrowed(items[k]);
                if !list.is_proper_list() {
                    let it = &mut *(*ctx).interp;
                    let e = it.type_error(items[k], "LIST");
                    return fail(ctx, e);
                }
                n += list.list_len();
            } else {
                n += 1;
            }
        }
        let offset = d.offset as usize;
        let node = (*ctx).new_node(offset + n);
        set_node_slot(node, 2, fsym);
        for j in ARGS_OFFSET..offset {
            set_node_slot(node, j, make_fixnum(0));
        }
        let mut j = offset;
        for (k, is_seq) in d.seq.iter().enumerate() {
            if *is_seq {
                let mut cur = items[k];
                while is_cons(cur) {
                    let x = raw_car(cur);
                    if is_counted_ptr(x) {
                        (*ctx).heap.registry.push(Val::from_borrowed(x));
                    }
                    set_node_slot(node, j, x);
                    j += 1;
                    cur = raw_cdr(cur);
                }
            } else {
                set_node_slot(node, j, items[k]);
                j += 1;
            }
        }
        node
    }
}

/// What a specialised list routine answers when the primitive has to do the
/// work (it also knows how to complain).  Never a first-class value.
const NOT_HANDLED: Raw = UNBOUND;

/// `(append a b)`: a copy of the list `a` that ends in `b`.
unsafe extern "C" fn rt_append2(ctx: *mut SearchCtx, a: Raw, b: Raw) -> Raw {
    unsafe {
        let mut n = 0usize;
        let mut cur = a;
        while is_cons(cur) {
            n += 1;
            cur = raw_cdr(cur);
        }
        if cur != NIL {
            return NOT_HANDLED;
        }
        if n == 0 {
            return b;
        }
        let c = &mut *ctx;
        let p = c.alloc(16 * n) as *mut Raw;
        let mut q = p;
        let mut cur = a;
        loop {
            let x = raw_car(cur);
            // A reference-counted cons owns its fields; the copy does not.
            if is_counted_ptr(x) && !is_young_cons(cur) {
                c.heap.registry.push(Val::from_borrowed(x));
            }
            *q = x;
            cur = raw_cdr(cur);
            if !is_cons(cur) {
                *q.add(1) = b;
                break;
            }
            *q.add(1) = q.add(2) as u64 - 8 + TAG_CONS;
            q = q.add(2);
        }
        p as u64 - 8 + TAG_CONS
    }
}

/// `(subseq list start end)` for a list.  Like SBCL, it looks at no more of
/// the list than it needs.
unsafe extern "C" fn rt_subseq(ctx: *mut SearchCtx, list: Raw, start: Raw, end: Raw) -> Raw {
    unsafe {
        if !(is_cons(list) || list == NIL) || !is_fixnum(start) || !(end == NIL || is_fixnum(end)) {
            return NOT_HANDLED;
        }
        let s = fixnum_value(start);
        if s < 0 {
            return NOT_HANDLED;
        }
        let mut cur = list;
        for _ in 0..s {
            if !is_cons(cur) {
                return NOT_HANDLED;
            }
            cur = raw_cdr(cur);
        }
        // How many elements, all of them there?
        let n = if end == NIL {
            let mut n = 0usize;
            let mut rest = cur;
            while is_cons(rest) {
                n += 1;
                rest = raw_cdr(rest);
            }
            if rest != NIL {
                return NOT_HANDLED;
            }
            n
        } else {
            let e = fixnum_value(end);
            if e < s {
                return NOT_HANDLED;
            }
            let n = (e - s) as usize;
            let mut rest = cur;
            for _ in 0..n {
                if !is_cons(rest) {
                    return NOT_HANDLED;
                }
                rest = raw_cdr(rest);
            }
            n
        };
        if n == 0 {
            return NIL;
        }
        let c = &mut *ctx;
        let p = c.alloc(16 * n) as *mut Raw;
        let mut q = p;
        for k in 0..n {
            let x = raw_car(cur);
            if is_counted_ptr(x) && !is_young_cons(cur) {
                c.heap.registry.push(Val::from_borrowed(x));
            }
            *q = x;
            *q.add(1) = if k + 1 == n { NIL } else { q.add(2) as u64 - 8 + TAG_CONS };
            q = q.add(2);
            cur = raw_cdr(cur);
        }
        p as u64 - 8 + TAG_CONS
    }
}

/// `(nth n list)`.
unsafe extern "C" fn rt_nth(ctx: *mut SearchCtx, n: Raw, list: Raw) -> Raw {
    unsafe {
        if !is_fixnum(n) || fixnum_value(n) < 0 {
            return NOT_HANDLED;
        }
        let mut cur = list;
        for _ in 0..fixnum_value(n) {
            if cur == NIL {
                return NIL;
            }
            if !is_cons(cur) {
                return NOT_HANDLED;
            }
            cur = raw_cdr(cur);
        }
        if cur == NIL {
            return NIL;
        }
        if !is_cons(cur) {
            return NOT_HANDLED;
        }
        let x = raw_car(cur);
        if is_counted_ptr(x) && !is_young_cons(cur) {
            (*ctx).heap.registry.push(Val::from_borrowed(x));
        }
        x
    }
}

unsafe extern "C" fn rt_node_equal(a: Raw, b: Raw, offset: usize) -> u64 {
    node_equal(a, b, offset) as u64
}

unsafe extern "C" fn rt_seq_equal(a: Raw, b: Raw, offset: usize) -> u64 {
    seq_equal(a, b, offset) as u64
}

unsafe extern "C" fn rt_eql(a: Raw, b: Raw) -> u64 {
    raw_eql(a, b) as u64
}

/// Finalize something that is not known to be a node, or with a `finalize-node` that is not compiled.
unsafe extern "C" fn rt_finalize(ctx: *mut SearchCtx, node: Raw) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        match super::search::call_finalize(ctx, it, node) {
            Ok(r) => r,
            Err(e) => fail(ctx, e),
        }
    }
}

unsafe extern "C" fn rt_stack_exhausted(ctx: *mut SearchCtx, _unused: Raw) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        let e = it.stack_exhausted();
        fail(ctx, e)
    }
}

unsafe extern "C" fn rt_not_a_node(ctx: *mut SearchCtx, v: Raw) -> Raw {
    unsafe {
        let it = &mut *(*ctx).interp;
        let e = it.type_error(v, "ROSE-NODE");
        fail(ctx, e)
    }
}

// ---------------------------------------------------------------------------
// Sites
// ---------------------------------------------------------------------------

/// Does the interpreter evaluate this node on behalf of compiled code?
fn is_site(ir: &Ir) -> bool {
    match ir {
        Ir::DynBind(..)
        | Ir::Catch(..)
        | Ir::Throw(..)
        | Ir::UnwindProtect(..)
        | Ir::MvCall(..)
        | Ir::MvProg1(..)
        | Ir::MvBind(..)
        | Ir::HandlerBind(..)
        | Ir::Lambda(_) => true,
        // A closure may leave through the block or the tagbody.
        Ir::Block(v, _) | Ir::Tagbody(v, ..) => v.captured.get(),
        // A variable in a heap cell lives in the interpreter's frame.
        Ir::Progn(xs) => xs.iter().any(|x| match x {
            Ir::Bind(v, _) => v.boxed(),
            Ir::MvBind(vs, _) => vs.iter().any(|v| v.boxed()),
            _ => false,
        }),
        Ir::ForArgs(_, _, a, i, _) => a.boxed() || i.as_ref().is_some_and(|v| v.boxed()),
        _ => false,
    }
}

#[derive(Default)]
struct SiteScan<'a> {
    refs: Vec<&'a Rc<VarInfo>>,
    sets: Vec<u32>,
    binds: Vec<u32>,
    exits: Vec<u32>,
    stores_slots: bool,
    bad: Option<&'static str>,
}

fn stores_slots(ir: &Ir) -> bool {
    let mut found = false;
    fn go(ir: &Ir, found: &mut bool) {
        match ir {
            Ir::CallPrim(p, _) if p.name == "%NODE-SET-SLOT" => *found = true,
            Ir::Lambda(def) => go(&def.body, found),
            _ => {}
        }
        if !*found {
            ir.for_each_child(&mut |c| go(c, found));
        }
    }
    go(ir, &mut found);
    found
}

fn scan_site<'a>(ir: &'a Ir, s: &mut SiteScan<'a>) {
    match ir {
        Ir::Local(v) => s.refs.push(v),
        Ir::SetLocal(v, _) => {
            s.refs.push(v);
            s.sets.push(v.slot);
        }
        Ir::Bind(v, _) => s.binds.push(v.slot),
        Ir::MvBind(vs, _) => s.binds.extend(vs.iter().map(|v| v.slot)),
        Ir::ForArgs(_, _, a, i, _) => {
            s.binds.push(a.slot);
            if let Some(i) = i {
                s.binds.push(i.slot);
            }
        }
        Ir::Block(v, _) | Ir::Tagbody(v, ..) => s.binds.push(v.slot),
        Ir::ReturnFrom(r, _) | Ir::Go(r, _) => match r {
            VarRef::Local(v) => s.exits.push(v.slot),
            VarRef::Captured(_) => s.bad = Some("captured exit in a top-level function"),
        },
        Ir::Captured(..) | Ir::SetCaptured(..) => s.bad = Some("captured variable in a top-level function"),
        Ir::Lambda(def) => {
            for c in &def.captures {
                match c {
                    Capture::Local(v) => s.refs.push(v),
                    Capture::Outer(_) => s.bad = Some("captured variable in a top-level function"),
                }
            }
            if stores_slots(&def.body) {
                s.stores_slots = true;
            }
        }
        Ir::CallPrim(p, _) if p.name == "%NODE-SET-SLOT" => s.stores_slots = true,
        _ => {}
    }
    ir.for_each_child(&mut |c| scan_site(c, s));
}

// ---------------------------------------------------------------------------
// Code generation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Finalize,
    SampleInf,
    SampleFin,
    GetCost,
    /// A global function that the functions of the rule set call.
    Global,
}

/// A value in compiled code.
#[derive(Clone, Copy)]
enum V {
    /// A tagged word.
    T(Value),
    /// An unboxed single-float.
    F(Value),
}

#[derive(Clone, Copy)]
struct VarSlot {
    var: Variable,
    f32: bool,
    ty: Ty,
}

struct BlockInfo {
    exit: Block,
    ty: Ty,
    want: bool,
}

/// The cold continuation of an operation: where it goes when its operands do
/// not have the shape the inline code handles.
#[derive(Default)]
struct Slow {
    block: Option<Block>,
}

/// A global function with a plain lambda list that compiled code calls: its
/// body is compiled along with the rule set and called directly.
struct GlobalFn {
    sym: Symbol,
    /// The definition; also keeps the constants of the body alive.
    closure: Val,
    def: Rc<LambdaDef>,
    id: FuncId,
    sig: ir::Signature,
    /// The type of its value, once its body is compiled.
    ret: Ty,
}

/// What the functions of a rule set share while they are compiled.
struct Shared {
    offset: usize,
    t: Raw,
    /// `finalize-node`, when it is compiled.
    finalize: Option<FuncId>,
    call_conv: cranelift_codegen::isa::CallConv,
    globals: Vec<GlobalFn>,
    /// Symbol id to index in `globals`.
    global_index: HashMap<usize, usize>,
}

/// A call of a global function by name: `(f x)` or `(funcall #'f x)`.
fn global_call(ir: &Ir) -> Option<(Symbol, &[Ir])> {
    match ir {
        Ir::CallGlobal(s, args) => Some((*s, args)),
        Ir::Funcall(f, args) => match &**f {
            Ir::Function(s) => Some((*s, args)),
            _ => None,
        },
        _ => None,
    }
}

/// Find the global functions that the code calls and that can be compiled
/// with it, callees before callers.
fn discover(it: &mut Interp, module: &mut JITModule, sh: &mut Shared, ir: &Ir, order: &mut Vec<usize>) {
    // The interpreter evaluates sites, calls included.
    if is_site(ir) {
        return;
    }
    if let Some((s, args)) = global_call(ir)
        && !sh.global_index.contains_key(&s.id())
        && sh.globals.len() < 512
    {
        let f = it.cell(s).function.clone();
        if let Some(Payload::Closure(c)) = f.payload()
            && c.caps.is_empty()
            && c.def.captures.is_empty()
            && c.def.is_simple()
            && c.def.required.len() == args.len()
            && args.len() <= 16
        {
            let mut sig = module.make_signature();
            for _ in 0..=args.len() {
                sig.params.push(AbiParam::new(I64));
            }
            sig.returns.push(AbiParam::new(I64));
            let k = sh.globals.len();
            if let Ok(id) = module.declare_function(&format!("global-{k}"), Linkage::Local, &sig) {
                let def = c.def.clone();
                sh.global_index.insert(s.id(), k);
                sh.globals.push(GlobalFn { sym: s, closure: f.clone(), def: def.clone(), id, sig, ret: Ty::Any });
                discover(it, module, sh, &def.body, order);
                order.push(k);
            }
        }
    }
    ir.for_each_child(&mut |c| discover(it, module, sh, c, order));
}

/// The body of a global function that could not be compiled: the interpreter runs it.
fn build_stub(module: &mut JITModule, sh: &Shared, g: &GlobalFn, index: u32) -> ir::Function {
    let mut func = ir::Function::with_name_signature(ir::UserFuncName::user(0, index), g.sig.clone());
    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fctx);
    let mut s = ir::Signature::new(sh.call_conv);
    for _ in 0..4 {
        s.params.push(AbiParam::new(I64));
    }
    s.returns.push(AbiParam::new(I64));
    let sig4 = b.import_signature(s);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let args: Vec<Value> = b.block_params(entry).to_vec();
    let n = args.len() - 1;
    let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8 * n.max(1) as u32, 3));
    for k in 0..n {
        b.ins().stack_store(I64, args[1 + k], slot, 8 * k as i32);
    }
    let addr = b.ins().stack_addr(I64, slot, 0);
    let sym = b.ins().iconst(I64, symbol_raw(g.sym) as i64);
    let count = b.ins().iconst(I64, n as i64);
    let callee = b.ins().iconst(I64, rt_call_global as *const () as usize as i64);
    let inst = b.ins().call_indirect(sig4, callee, &[args[0], sym, addr, count]);
    let r = b.inst_results(inst)[0];
    b.ins().return_(&[r]);
    b.seal_all_blocks();
    b.finalize(module.target_config());
    func
}

struct Fx<'a, 'b> {
    b: FunctionBuilder<'b>,
    sh: &'a Shared,
    /// Assumed types of the assigned variables, by frame slot.
    hyps: &'a mut HashMap<u32, Ty>,
    /// Assumed types of the analysis slots of a node.
    slot_tys: &'a mut Vec<Ty>,
    sites: &'a mut Vec<Box<Site>>,
    descs: &'a mut Vec<Box<NodeDesc>>,
    ctx: Value,
    vars: Vec<Option<VarSlot>>,
    refine: Vec<(u32, Ty)>,
    blocks: HashMap<u32, BlockInfo>,
    tags: HashMap<u32, Vec<Block>>,
    err_block: Block,
    scratch: StackSlot,
    scratch_words: u32,
    sig2: SigRef,
    sig3: SigRef,
    sig4: SigRef,
    finalize_ref: Option<FuncRef>,
    /// The compiled global functions, as this function refers to them.
    global_refs: Vec<FuncRef>,
    nslots: u32,
    bail: Option<&'static str>,
    /// An assumption was dropped: the code generated so far is void.
    retry: bool,
}

const I64: ir::Type = types::I64;
const F32: ir::Type = types::F32;

const OFF_LEN: i32 = -5;
const OFF_WEIGHT: i32 = 3;
const OFF_NREW: i32 = 11;
const OFF_FSYM: i32 = 19;

fn slot_off(j: usize) -> i32 {
    3 + 8 * j as i32
}

fn mf() -> MemFlagsData {
    MemFlagsData::trusted()
}

fn const_fix(ir: &Ir) -> Option<i64> {
    match ir {
        Ir::Const(v) => v.as_fixnum(),
        Ir::The(_, x) => const_fix(x),
        _ => None,
    }
}

/// Primitives that neither signal errors nor have effects, whatever their arguments.
fn total_prim(name: &str) -> bool {
    matches!(
        name,
        "ROSE-NODE-P" | "EQ" | "EQL" | "NOT" | "NULL" | "ENDP" | "CONSP" | "ATOM" | "LISTP" | "SYMBOLP" | "NUMBERP" | "FIXNUMP"
    )
}

#[derive(Clone, Copy, PartialEq)]
enum Arith {
    Add,
    Sub,
    Mul,
    Min,
    Max,
}

#[derive(Clone, Copy)]
enum Test {
    NodeP,
    Eq,
    Eql,
    Tag(u64, u64, bool),
    Listp,
    Cmp(IntCC, FloatCC),
    Sign(IntCC, FloatCC),
    /// A comparison of three or more numbers.
    Chain(IntCC),
    /// A kind of number: whether a single-float is one; heap numbers ask the primitive.
    Number(bool),
    NodeEqual(bool, usize),
}

impl<'a, 'b> Fx<'a, 'b> {
    // ----- small helpers

    fn ic(&mut self, n: i64) -> Value {
        self.b.ins().iconst(I64, n)
    }

    fn nil(&mut self) -> (V, Ty) {
        let v = self.ic(NIL as i64);
        (V::T(v), Ty::NonNode)
    }

    fn never(&mut self) -> (V, Ty) {
        let v = self.ic(NIL as i64);
        (V::T(v), Ty::Never)
    }

    fn give_up(&mut self, why: &'static str) -> (V, Ty) {
        if self.bail.is_none() {
            self.bail = Some(why);
        }
        self.nil()
    }

    fn band_k(&mut self, x: Value, k: i64) -> Value {
        let k = self.ic(k);
        self.b.ins().band(x, k)
    }

    fn add_k(&mut self, x: Value, k: i64) -> Value {
        let k = self.ic(k);
        self.b.ins().iadd(x, k)
    }

    fn shl_k(&mut self, x: Value, k: i64) -> Value {
        let k = self.ic(k);
        self.b.ins().ishl(x, k)
    }

    fn sar_k(&mut self, x: Value, k: i64) -> Value {
        let k = self.ic(k);
        self.b.ins().sshr(x, k)
    }

    fn shr_k(&mut self, x: Value, k: i64) -> Value {
        let k = self.ic(k);
        self.b.ins().ushr(x, k)
    }

    fn cmp_k(&mut self, cc: IntCC, x: Value, k: i64) -> Value {
        let k = self.ic(k);
        self.b.ins().icmp(cc, x, k)
    }

    fn tag_f32(&mut self, f: Value) -> Value {
        let bits = self.b.ins().bitcast(types::I32, MemFlagsData::new(), f);
        let wide = self.b.ins().uextend(I64, bits);
        let hi = self.shl_k(wide, 32);
        let k = self.ic(SUBTAG_SINGLE as i64);
        self.b.ins().bor(hi, k)
    }

    fn untag_f32(&mut self, t: Value) -> Value {
        let hi = self.shr_k(t, 32);
        let bits = self.b.ins().ireduce(types::I32, hi);
        self.b.ins().bitcast(F32, MemFlagsData::new(), bits)
    }

    /// The tagged word of a value.
    fn tag(&mut self, v: V) -> Value {
        match v {
            V::T(t) => t,
            V::F(f) => self.tag_f32(f),
        }
    }

    /// The float of a value known to be a single-float.
    fn float(&mut self, v: V) -> Value {
        match v {
            V::T(t) => self.untag_f32(t),
            V::F(f) => f,
        }
    }

    fn jump(&mut self, blk: Block) {
        let no: [BlockArg; 0] = [];
        self.b.ins().jump(blk, &no);
    }

    fn jump1(&mut self, blk: Block, v: Value) {
        self.b.ins().jump(blk, &[BlockArg::Value(v)]);
    }

    fn brif(&mut self, c: Value, t: Block, e: Block) {
        let no: [BlockArg; 0] = [];
        self.b.ins().brif(c, t, &no, e, &no);
    }

    /// Leave the current block for good; what is generated next is unreachable.
    fn dead_block(&mut self) {
        let blk = self.b.create_block();
        self.b.switch_to_block(blk);
    }

    fn is_node(&mut self, v: Value) -> Value {
        let t = self.band_k(v, TAG_MASK as i64);
        self.cmp_k(IntCC::Equal, t, TAG_NODE as i64)
    }

    fn is_fix(&mut self, v: Value) -> Value {
        let t = self.band_k(v, 1);
        self.cmp_k(IntCC::Equal, t, 0)
    }

    fn load(&mut self, base: Value, off: i32) -> Value {
        self.b.ins().load(I64, mf(), base, off)
    }

    fn store(&mut self, v: Value, base: Value, off: i32) {
        self.b.ins().store(mf(), v, base, off);
    }

    // ----- calls into the runtime

    fn call(&mut self, f: usize, sig: SigRef, args: &[Value]) -> Value {
        let callee = self.ic(f as i64);
        let inst = self.b.ins().call_indirect(sig, callee, args);
        self.b.inst_results(inst)[0]
    }

    /// Propagate a pending non-local exit.
    fn check_err(&mut self, r: Value) {
        let bad = self.cmp_k(IntCC::Equal, r, ERR_SENTINEL as i64);
        let cont = self.b.create_block();
        let err = self.err_block;
        self.brif(bad, err, cont);
        self.b.switch_to_block(cont);
    }

    /// Put words where a runtime routine can read them; the address.
    fn spill(&mut self, vals: &[Value]) -> Value {
        self.scratch_words = self.scratch_words.max(vals.len() as u32);
        for (k, v) in vals.iter().enumerate() {
            self.b.ins().stack_store(I64, *v, self.scratch, 8 * k as i32);
        }
        self.b.ins().stack_addr(I64, self.scratch, 0)
    }

    fn call_prim(&mut self, p: &'static Prim, args: &[Value]) -> Value {
        let addr = self.spill(args);
        let prim = self.ic(p as *const Prim as i64);
        let n = self.ic(args.len() as i64);
        let ctx = self.ctx;
        let r = self.call(rt_call_prim as *const () as usize, self.sig4, &[ctx, prim, addr, n]);
        self.check_err(r);
        r
    }

    // ----- slow paths

    /// Go on only if `ok`; otherwise the operation is done by its primitive.
    fn guard(&mut self, slow: &mut Slow, ok: Value) {
        let blk = match slow.block {
            Some(b) => b,
            None => {
                let b = self.b.create_block();
                self.b.set_cold_block(b);
                slow.block = Some(b);
                b
            }
        };
        let cont = self.b.create_block();
        self.brif(ok, cont, blk);
        self.b.switch_to_block(cont);
    }

    /// Go on only if not `bad`.
    fn guard_not(&mut self, slow: &mut Slow, bad: Value) {
        let blk = match slow.block {
            Some(b) => b,
            None => {
                let b = self.b.create_block();
                self.b.set_cold_block(b);
                slow.block = Some(b);
                b
            }
        };
        let cont = self.b.create_block();
        self.brif(bad, blk, cont);
        self.b.switch_to_block(cont);
    }

    fn guard_node(&mut self, slow: &mut Slow, v: Value, ty: Ty) {
        if !matches!(ty, Ty::Node(_)) {
            let ok = self.is_node(v);
            self.guard(slow, ok);
        }
    }

    fn guard_fix(&mut self, slow: &mut Slow, v: Value, ty: Ty) {
        if !matches!(ty, Ty::Fix(..)) {
            let ok = self.is_fix(v);
            self.guard(slow, ok);
        }
    }

    /// Join the inline result with the result of the primitive.
    fn finish(&mut self, slow: Slow, fast: V, p: &'static Prim, args: &[Value]) -> V {
        let Some(blk) = slow.block else {
            return fast;
        };
        let merge = self.b.create_block();
        match fast {
            V::T(t) => {
                self.b.append_block_param(merge, I64);
                self.jump1(merge, t);
                self.b.switch_to_block(blk);
                let r = self.call_prim(p, args);
                self.jump1(merge, r);
                self.b.switch_to_block(merge);
                V::T(self.b.block_params(merge)[0])
            }
            V::F(f) => {
                self.b.append_block_param(merge, F32);
                self.jump1(merge, f);
                self.b.switch_to_block(blk);
                let r = self.call_prim(p, args);
                let rf = self.untag_f32(r);
                self.jump1(merge, rf);
                self.b.switch_to_block(merge);
                V::F(self.b.block_params(merge)[0])
            }
        }
    }

    /// Like [`Fx::finish`] for a truth value.
    fn finish_test(&mut self, slow: Slow, fast: Value, p: &'static Prim, args: &[Value]) -> Value {
        let Some(blk) = slow.block else {
            return fast;
        };
        let merge = self.b.create_block();
        self.b.append_block_param(merge, types::I8);
        self.jump1(merge, fast);
        self.b.switch_to_block(blk);
        let r = self.call_prim(p, args);
        let c = self.cmp_k(IntCC::NotEqual, r, NIL as i64);
        self.jump1(merge, c);
        self.b.switch_to_block(merge);
        self.b.block_params(merge)[0]
    }

    // ----- variables and types

    fn slot_type(&self, slot: u32) -> Ty {
        for (s, ty) in self.refine.iter().rev() {
            if *s == slot {
                return *ty;
            }
        }
        match self.vars.get(slot as usize) {
            Some(Some(vs)) => vs.ty,
            _ => Ty::Any,
        }
    }

    fn hyp(&mut self, var: &VarInfo) -> Ty {
        if let Some(t) = self.hyps.get(&var.slot) {
            return *t;
        }
        let t = match &*var.ty.borrow() {
            Some(spec) => spec_ty(spec),
            None => Ty::Any,
        };
        self.hyps.insert(var.slot, t);
        t
    }

    fn drop_hyp(&mut self, slot: u32) {
        self.hyps.insert(slot, Ty::Any);
        self.retry = true;
    }

    fn drop_slot_hyps(&mut self) {
        for t in self.slot_tys.iter_mut() {
            if *t != Ty::Any {
                *t = Ty::Any;
                self.retry = true;
            }
        }
    }

    fn declare(&mut self, slot: u32, f32: bool, ty: Ty) -> VarSlot {
        if let Some(vs) = self.vars[slot as usize] {
            let vs = VarSlot { ty, ..vs };
            self.vars[slot as usize] = Some(vs);
            return vs;
        }
        let var = self.b.declare_var(if f32 { F32 } else { I64 });
        let vs = VarSlot { var, f32, ty };
        self.vars[slot as usize] = Some(vs);
        vs
    }

    /// Initialise or assign a variable.
    fn set_var(&mut self, var: &VarInfo, v: V, ty: Ty) {
        if var.boxed() {
            self.give_up("variable in a heap cell");
            return;
        }
        let (f32, vty) = if var.assigned.get() {
            let h = self.hyp(var);
            if !subtype(ty, h) {
                self.drop_hyp(var.slot);
            }
            (h == Ty::Single, h)
        } else {
            (ty == Ty::Single, ty)
        };
        let vs = self.declare(var.slot, f32, vty);
        let val = if vs.f32 { self.float(v) } else { self.tag(v) };
        self.b.def_var(vs.var, val);
    }

    fn get_var(&mut self, var: &VarInfo) -> (V, Ty) {
        if var.boxed() {
            return self.give_up("variable in a heap cell");
        }
        let Some(vs) = self.vars[var.slot as usize] else {
            return self.give_up("variable used before its binding");
        };
        let v = self.b.use_var(vs.var);
        let ty = self.slot_type(var.slot);
        (if vs.f32 { V::F(v) } else { V::T(v) }, ty)
    }

    /// The truth of a form that can be decided without running anything.
    fn static_cond(&self, ir: &Ir) -> Option<bool> {
        match ir {
            Ir::Const(v) => Some(v.truthy()),
            Ir::The(_, x) => self.static_cond(x),
            Ir::Local(v) if !v.boxed() => match self.slot_type(v.slot) {
                Ty::Fix(..) | Ty::Single | Ty::Node(_) => Some(true),
                _ => None,
            },
            Ir::CallPrim(p, args) => match (p.name, args.as_slice()) {
                ("ROSE-NODE-P", [Ir::Local(v)]) if !v.boxed() => match self.slot_type(v.slot) {
                    Ty::Node(_) => Some(true),
                    Ty::Fix(..) | Ty::Single | Ty::NonNode => Some(false),
                    _ => None,
                },
                ("ROSE-NODE-P", [Ir::Const(c)]) => Some(c.is_node()),
                ("NOT" | "NULL" | "ENDP", [x]) => self.static_cond(x).map(|b| !b),
                _ => None,
            },
            Ir::If(c, a, b) => {
                if self.static_cond(c)? {
                    self.static_cond(a)
                } else {
                    self.static_cond(b)
                }
            }
            Ir::Progn(xs) if xs.len() == 1 => self.static_cond(&xs[0]),
            _ => None,
        }
    }

    /// Neither effects nor errors: nothing to do when the value is not needed.
    fn is_trivial(&self, ir: &Ir) -> bool {
        match ir {
            Ir::Const(_) => true,
            Ir::Local(v) => !v.boxed(),
            Ir::The(_, x) => self.is_trivial(x),
            Ir::Bind(v, x) => !v.boxed() && self.is_trivial(x),
            Ir::Progn(xs) => xs.iter().all(|x| self.is_trivial(x)),
            Ir::If(c, a, b) => self.is_trivial(c) && self.is_trivial(a) && self.is_trivial(b),
            Ir::CallPrim(p, args) => total_prim(p.name) && args.iter().all(|x| self.is_trivial(x)),
            _ => false,
        }
    }

    /// `(n-variadic-slots offset var)` compared with a constant: (frame slot, offset, constant).
    fn arity_test(&self, a: &Ir, b: &Ir) -> Option<(u32, i64, i64)> {
        let Ir::CallPrim(p, args) = a else {
            return None;
        };
        if p.name != "N-VARIADIC-SLOTS" || args.len() != 2 {
            return None;
        }
        let off = const_fix(&args[0])?;
        let Ir::Local(v) = &args[1] else {
            return None;
        };
        let k = const_fix(b)?;
        if v.assigned.get() || v.boxed() || off < 0 || k < 0 || off + k > u32::MAX as i64 {
            return None;
        }
        Some((v.slot, off, k))
    }

    /// What a condition tells about the variables it mentions, when true and when false.
    fn facts(&self, c: &Ir, yes: &mut Vec<(u32, Ty)>, no: &mut Vec<(u32, Ty)>) {
        let base = self.sh.offset as u32;
        match c {
            Ir::The(_, x) => self.facts(x, yes, no),
            Ir::If(c1, c2, f) if matches!(&**f, Ir::Const(v) if v.is_nil()) => {
                let mut ignore = Vec::new();
                self.facts(c1, yes, &mut ignore);
                self.facts(c2, yes, &mut ignore);
            }
            Ir::CallPrim(p, args) => match (p.name, args.as_slice()) {
                ("ROSE-NODE-P", [Ir::Local(v)]) if !v.assigned.get() && !v.boxed() => {
                    yes.push((v.slot, Ty::Node(base)));
                    no.push((v.slot, Ty::NonNode));
                }
                ("NOT" | "NULL" | "ENDP", [x]) => self.facts(x, no, yes),
                ("=", [a, b]) => {
                    if let Some((slot, off, k)) = self.arity_test(a, b).or_else(|| self.arity_test(b, a)) {
                        yes.push((slot, Ty::Node((off + k) as u32)));
                        no.push((slot, Ty::Node(base)));
                    }
                }
                (">=", [a, b]) | ("<=", [b, a]) => {
                    if let Some((slot, off, k)) = self.arity_test(a, b) {
                        yes.push((slot, Ty::Node((off + k) as u32)));
                        no.push((slot, Ty::Node(base)));
                    }
                }
                (">", [a, b]) | ("<", [b, a]) => {
                    if let Some((slot, off, k)) = self.arity_test(a, b) {
                        yes.push((slot, Ty::Node((off + k + 1).min(u32::MAX as i64) as u32)));
                        no.push((slot, Ty::Node(base)));
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn with_facts<R>(&mut self, facts: Vec<(u32, Ty)>, f: impl FnOnce(&mut Self) -> R) -> R {
        let mark = self.refine.len();
        for (slot, fact) in facts {
            let cur = self.slot_type(slot);
            self.refine.push((slot, meet(cur, fact)));
        }
        let r = f(self);
        self.refine.truncate(mark);
        r
    }

    // ----- expressions

    fn emit(&mut self, ir: &Ir, want: bool) -> (V, Ty) {
        if self.bail.is_some() {
            return self.nil();
        }
        if is_site(ir) {
            return self.gen_site(ir);
        }
        if !want
            && matches!(ir, Ir::Progn(_) | Ir::If(..) | Ir::CallPrim(..) | Ir::The(..) | Ir::Const(_) | Ir::Local(_))
            && self.is_trivial(ir)
        {
            return self.nil();
        }
        match ir {
            Ir::Const(v) => {
                let r = v.raw();
                let ty = if is_fixnum(r) {
                    Ty::Fix(fixnum_value(r), fixnum_value(r))
                } else if is_single(r) {
                    Ty::Single
                } else if is_node(r) {
                    Ty::Any
                } else {
                    Ty::NonNode
                };
                (V::T(self.ic(r as i64)), ty)
            }
            Ir::Local(var) => self.get_var(var),
            Ir::SetLocal(var, x) => {
                let (v, ty) = self.emit(x, true);
                if self.vars[var.slot as usize].is_none() {
                    return self.give_up("assignment before the binding");
                }
                self.set_var(var, v, ty);
                (v, ty)
            }
            Ir::Bind(var, x) => {
                let (v, ty) = self.emit(x, true);
                self.set_var(var, v, ty);
                self.nil()
            }
            Ir::Global(s) => {
                let sym = self.ic(symbol_raw(*s) as i64);
                let ctx = self.ctx;
                let r = self.call(rt_global as *const () as usize, self.sig2, &[ctx, sym]);
                self.check_err(r);
                (V::T(r), Ty::Any)
            }
            Ir::SetGlobal(s, x) => {
                let (v, ty) = self.emit(x, true);
                let t = self.tag(v);
                let sym = self.ic(symbol_raw(*s) as i64);
                let ctx = self.ctx;
                self.call(rt_set_global as *const () as usize, self.sig3, &[ctx, sym, t]);
                (v, ty)
            }
            Ir::Function(s) => {
                let sym = self.ic(symbol_raw(*s) as i64);
                let ctx = self.ctx;
                let r = self.call(rt_function as *const () as usize, self.sig2, &[ctx, sym]);
                self.check_err(r);
                (V::T(r), Ty::NonNode)
            }
            Ir::If(c, a, b) => self.gen_if(c, a, b, want),
            Ir::Progn(xs) => {
                let Some((last, init)) = xs.split_last() else {
                    return self.nil();
                };
                for x in init {
                    let (_, ty) = self.emit(x, false);
                    if ty == Ty::Never {
                        return self.never();
                    }
                }
                self.emit(last, want)
            }
            Ir::The(_, x) => self.emit(x, want),
            Ir::CallPrim(p, args) => self.gen_prim(p, args, want),
            _ if global_call(ir).is_some_and(|(s, args)| {
                self.sh.global_index.get(&s.id()).is_some_and(|k| self.sh.globals[*k].def.required.len() == args.len())
            }) =>
            {
                // A function compiled along with the rule set.
                let (s, args) = global_call(ir).unwrap();
                let k = self.sh.global_index[&s.id()];
                let mut vals = vec![self.ctx];
                vals.extend(self.gen_args(args));
                let inst = self.b.ins().call(self.global_refs[k], &vals);
                let r = self.b.inst_results(inst)[0];
                self.check_err(r);
                (V::T(r), self.sh.globals[k].ret)
            }
            Ir::CallGlobal(s, args) => {
                let vals = self.gen_args(args);
                let addr = self.spill(&vals);
                let sym = self.ic(symbol_raw(*s) as i64);
                let n = self.ic(vals.len() as i64);
                let ctx = self.ctx;
                let r = self.call(rt_call_global as *const () as usize, self.sig4, &[ctx, sym, addr, n]);
                self.check_err(r);
                (V::T(r), Ty::Any)
            }
            Ir::Funcall(f, args) => {
                let (fv, _) = self.emit(f, true);
                let fv = self.tag(fv);
                let vals = self.gen_args(args);
                let addr = self.spill(&vals);
                let n = self.ic(vals.len() as i64);
                let ctx = self.ctx;
                let r = self.call(rt_funcall as *const () as usize, self.sig4, &[ctx, fv, addr, n]);
                self.check_err(r);
                (V::T(r), Ty::Any)
            }
            Ir::Block(var, body) => {
                let exit = self.b.create_block();
                if want {
                    self.b.append_block_param(exit, I64);
                }
                self.blocks.insert(var.slot, BlockInfo { exit, ty: Ty::Never, want });
                let (v, t) = self.emit(body, want);
                self.jump_value(exit, v, want);
                let info = self.blocks.get_mut(&var.slot).unwrap();
                info.ty = join(info.ty, t);
                let ty = info.ty;
                self.blocks.remove(&var.slot);
                self.b.switch_to_block(exit);
                if want {
                    (V::T(self.b.block_params(exit)[0]), ty)
                } else {
                    let (v, _) = self.nil();
                    (v, if ty == Ty::Never { Ty::Never } else { Ty::NonNode })
                }
            }
            Ir::ReturnFrom(r, x) => {
                let VarRef::Local(var) = r else {
                    return self.give_up("captured exit in a top-level function");
                };
                let Some(info) = self.blocks.get(&var.slot) else {
                    return self.give_up("return from an unknown block");
                };
                let (exit, want_value) = (info.exit, info.want);
                let (v, t) = self.emit(x, want_value);
                self.jump_value(exit, v, want_value);
                if let Some(info) = self.blocks.get_mut(&var.slot) {
                    info.ty = join(info.ty, t);
                }
                self.dead_block();
                self.never()
            }
            Ir::Tagbody(var, stmts, targets) => {
                let blocks: Vec<Block> = targets.iter().map(|_| self.b.create_block()).collect();
                self.tags.insert(var.slot, blocks.clone());
                let mut dead = false;
                for k in 0..=stmts.len() {
                    for (i, target) in targets.iter().enumerate() {
                        if *target as usize == k {
                            // Whatever came before falls into the tag.
                            self.jump(blocks[i]);
                            self.b.switch_to_block(blocks[i]);
                            dead = false;
                        }
                    }
                    if k == stmts.len() || dead {
                        continue;
                    }
                    let (_, t) = self.emit(&stmts[k], false);
                    if t == Ty::Never {
                        dead = true;
                    }
                }
                self.tags.remove(&var.slot);
                if dead { self.never() } else { self.nil() }
            }
            Ir::Go(r, index) => {
                let VarRef::Local(var) = r else {
                    return self.give_up("captured exit in a top-level function");
                };
                let Some(blk) = self.tags.get(&var.slot).and_then(|t| t.get(*index as usize)).copied() else {
                    return self.give_up("go to an unknown tag");
                };
                self.jump(blk);
                self.dead_block();
                self.never()
            }
            Ir::MakeNode(offset, fsym, items) => self.gen_make_node(*offset, fsym, items),
            Ir::ForArgs(node, offset, arg, index, body) => self.gen_for_args(node, *offset, arg, index.as_deref(), body),
            Ir::CallFinalize(x) => {
                let (v, t) = self.emit(x, true);
                let node = self.tag(v);
                let ctx = self.ctx;
                match (t, self.finalize_ref) {
                    (Ty::Node(_), Some(f)) => {
                        let inst = self.b.ins().call(f, &[ctx, node]);
                        let r = self.b.inst_results(inst)[0];
                        self.check_err(r);
                        // `finalize-node` returns the node it was given.
                        (V::T(node), t)
                    }
                    _ => {
                        let r = self.call(rt_finalize as *const () as usize, self.sig2, &[ctx, node]);
                        self.check_err(r);
                        (V::T(r), Ty::Any)
                    }
                }
            }
            Ir::Captured(..) | Ir::SetCaptured(..) => self.give_up("captured variable in a top-level function"),
            // The remaining kinds are sites.
            _ => self.give_up("unexpected form"),
        }
    }

    fn gen_args(&mut self, args: &[Ir]) -> Vec<Value> {
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            let (v, _) = self.emit(a, true);
            vals.push(self.tag(v));
        }
        vals
    }

    fn jump_value(&mut self, blk: Block, v: V, want: bool) {
        if want {
            let t = self.tag(v);
            self.jump1(blk, t);
        } else {
            self.jump(blk);
        }
    }

    fn gen_if(&mut self, c: &Ir, a: &Ir, b: &Ir, want: bool) -> (V, Ty) {
        if let Some(k) = self.static_cond(c) {
            return self.emit(if k { a } else { b }, want);
        }
        let then_b = self.b.create_block();
        let else_b = self.b.create_block();
        let merge = self.b.create_block();
        if want {
            self.b.append_block_param(merge, I64);
        }
        let (mut yes, mut no) = (Vec::new(), Vec::new());
        self.facts(c, &mut yes, &mut no);
        self.gen_cond(c, then_b, else_b);
        let mut ty = Ty::Never;
        for (blk, facts, branch) in [(then_b, yes, a), (else_b, no, b)] {
            self.b.switch_to_block(blk);
            let (v, t) = self.with_facts(facts, |fx| fx.emit(branch, want));
            self.jump_value(merge, v, want);
            ty = join(ty, t);
        }
        self.b.switch_to_block(merge);
        if want {
            (V::T(self.b.block_params(merge)[0]), ty)
        } else {
            let (v, _) = self.nil();
            (v, if ty == Ty::Never { Ty::Never } else { Ty::NonNode })
        }
    }

    /// Branch on the truth of a form.  Leaves the current block finished.
    fn gen_cond(&mut self, c: &Ir, t: Block, e: Block) {
        if self.bail.is_some() {
            self.jump(e);
            return;
        }
        if let Some(k) = self.static_cond(c) {
            self.jump(if k { t } else { e });
            return;
        }
        match c {
            Ir::The(_, x) => self.gen_cond(x, t, e),
            // (or a b): (let ((g a)) (if g g b))
            Ir::Progn(xs)
                if !is_site(c)
                    && matches!(xs.as_slice(),
                        [Ir::Bind(g, _), Ir::If(c1, a1, _)]
                            if !g.assigned.get() && !g.boxed()
                                && matches!(&**c1, Ir::Local(v) if Rc::ptr_eq(v, g))
                                && matches!(&**a1, Ir::Local(v) if Rc::ptr_eq(v, g))) =>
            {
                let [Ir::Bind(g, a), Ir::If(_, _, rest)] = xs.as_slice() else { unreachable!() };
                let mid = self.b.create_block();
                self.gen_cond(a, t, mid);
                self.b.switch_to_block(mid);
                // Here the variable is known to be false.
                let (nil, ty) = self.nil();
                self.set_var(g, nil, ty);
                self.gen_cond(rest, t, e);
            }
            Ir::Progn(xs) if !is_site(c) && !xs.is_empty() => {
                let (last, init) = xs.split_last().unwrap();
                for x in init {
                    self.emit(x, false);
                }
                self.gen_cond(last, t, e);
            }
            Ir::If(c2, a, b) if !is_site(c) => {
                let then_b = self.b.create_block();
                let else_b = self.b.create_block();
                let (mut yes, mut no) = (Vec::new(), Vec::new());
                self.facts(c2, &mut yes, &mut no);
                self.gen_cond(c2, then_b, else_b);
                self.b.switch_to_block(then_b);
                self.with_facts(yes, |fx| fx.gen_cond(a, t, e));
                self.b.switch_to_block(else_b);
                self.with_facts(no, |fx| fx.gen_cond(b, t, e));
            }
            Ir::CallPrim(p, args) if matches!(p.name, "NOT" | "NULL" | "ENDP") && args.len() == 1 => {
                self.gen_cond(&args[0], e, t)
            }
            _ => {
                if let Ir::CallPrim(p, args) = c
                    && let Some(test) = self.test_kind(p, args)
                {
                    let cond = self.gen_test(p, test, args);
                    self.brif(cond, t, e);
                    return;
                }
                let (v, ty) = self.emit(c, true);
                match ty {
                    Ty::Fix(..) | Ty::Single | Ty::Node(_) => self.jump(t),
                    _ => {
                        let x = self.tag(v);
                        let is_nil = self.cmp_k(IntCC::Equal, x, NIL as i64);
                        self.brif(is_nil, e, t);
                    }
                }
            }
        }
    }

    // ----- sites

    fn gen_site(&mut self, ir: &Ir) -> (V, Ty) {
        let mut s = SiteScan::default();
        let mut outs: Vec<u32> = Vec::new();
        scan_site(ir, &mut s);
        if let Ir::MvBind(vars, _) = ir {
            // The variables are bound for what follows the site.
            outs.extend(vars.iter().map(|v| v.slot));
            s.binds.retain(|slot| !outs.contains(slot));
        }
        if let Some(why) = s.bad {
            return self.give_up(why);
        }
        if s.exits.iter().any(|slot| !s.binds.contains(slot)) {
            return self.give_up("non-local exit out of interpreted code");
        }
        let mut ins: Vec<u32> = Vec::new();
        for v in &s.refs {
            if s.binds.contains(&v.slot) || outs.contains(&v.slot) || ins.contains(&v.slot) {
                continue;
            }
            if v.boxed() {
                return self.give_up("variable in a heap cell");
            }
            ins.push(v.slot);
        }
        for slot in &s.sets {
            if !s.binds.contains(slot) && !outs.contains(slot) {
                outs.push(*slot);
            }
        }
        if s.stores_slots {
            self.drop_slot_hyps();
        }

        let mut words = Vec::with_capacity(ins.len());
        for slot in &ins {
            let Some(vs) = self.vars[*slot as usize] else {
                return self.give_up("variable used before its binding");
            };
            let v = self.b.use_var(vs.var);
            words.push(if vs.f32 { self.tag_f32(v) } else { v });
        }
        self.scratch_words = self.scratch_words.max(outs.len() as u32);
        let site = Box::new(Site {
            ir: ir as *const Ir,
            nslots: self.nslots,
            ins: ins.into_boxed_slice(),
            outs: outs.clone().into_boxed_slice(),
        });
        let site_ptr = self.ic(&*site as *const Site as i64);
        self.sites.push(site);
        let addr = self.spill(&words);
        let ctx = self.ctx;
        let r = self.call(rt_eval_site as *const () as usize, self.sig3, &[ctx, site_ptr, addr]);
        self.check_err(r);
        for (k, slot) in outs.iter().enumerate() {
            let t = self.b.ins().stack_load(I64, I64, self.scratch, 8 * k as i32);
            match self.vars[*slot as usize] {
                Some(vs) => {
                    // Nothing is known of what the interpreter stored.
                    if vs.ty != Ty::Any {
                        self.drop_hyp(*slot);
                    }
                    let val = if vs.f32 { self.untag_f32(t) } else { t };
                    self.b.def_var(vs.var, val);
                }
                None => {
                    let vs = self.declare(*slot, false, Ty::Any);
                    self.b.def_var(vs.var, t);
                }
            }
        }
        (V::T(r), Ty::Any)
    }

    // ----- nodes

    /// Allocate in the nursery; the address.
    fn alloc(&mut self, bytes: usize) -> Value {
        let size = self.ic(bytes as i64);
        self.alloc_v(size)
    }

    /// Cons the items onto `tail`, in the nursery.  Compiled code already
    /// keeps what it holds alive, so there is nothing to register.
    fn conses(&mut self, items: &[Value], tail: Value) -> Value {
        let n = items.len();
        if n == 0 {
            return tail;
        }
        let p = self.alloc(16 * n);
        for (k, v) in items.iter().enumerate() {
            self.store(*v, p, 16 * k as i32);
            let next = if k + 1 == n { tail } else { self.add_k(p, 16 * (k as i64 + 1) - 8 + TAG_CONS as i64) };
            self.store(next, p, 16 * k as i32 + 8);
        }
        self.add_k(p, TAG_CONS as i64 - 8)
    }

    /// Allocate a number of bytes (a multiple of 16) known at run time.
    fn alloc_v(&mut self, size: Value) -> Value {
        let ctx = self.ctx;
        let free = self.load(ctx, offset_of!(SearchCtx, free) as i32);
        let new = self.b.ins().iadd(free, size);
        let limit = self.load(ctx, offset_of!(SearchCtx, limit) as i32);
        let fits = self.b.ins().icmp(IntCC::UnsignedLessThanOrEqual, new, limit);
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        self.b.set_cold_block(slow);
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I64);
        self.brif(fits, fast, slow);
        self.b.switch_to_block(fast);
        self.store(new, ctx, offset_of!(SearchCtx, free) as i32);
        self.jump1(merge, free);
        self.b.switch_to_block(slow);
        let p = self.call(rt_alloc_slow as *const () as usize, self.sig2, &[ctx, size]);
        self.jump1(merge, p);
        self.b.switch_to_block(merge);
        self.b.block_params(merge)[0]
    }

    fn gen_make_node(&mut self, offset: u32, fsym: &Ir, items: &[(bool, Ir)]) -> (V, Ty) {
        // The items first, then the function symbol, like the interpreter.
        let mut vals = Vec::with_capacity(items.len());
        for (_, x) in items {
            let (v, _) = self.emit(x, true);
            vals.push(self.tag(v));
        }
        let (f, _) = self.emit(fsym, true);
        let f = self.tag(f);
        let offset = offset as usize;
        if items.iter().any(|(seq, _)| *seq) || offset < ARGS_OFFSET {
            let desc = Box::new(NodeDesc { offset: offset as u32, seq: items.iter().map(|(seq, _)| *seq).collect() });
            let desc_ptr = self.ic(&*desc as *const NodeDesc as i64);
            self.descs.push(desc);
            let addr = self.spill(&vals);
            let ctx = self.ctx;
            let r = self.call(rt_make_node_seq as *const () as usize, self.sig4, &[ctx, desc_ptr, f, addr]);
            self.check_err(r);
            return (V::T(r), Ty::Node(self.sh.offset as u32));
        }
        let len = offset + vals.len();
        let p = self.alloc(node_bytes(len));
        let header = self.ic(len as i64);
        self.store(header, p, 0);
        let zero = self.ic(0);
        self.store(zero, p, 8);
        let minus_one = self.ic(-1);
        self.store(minus_one, p, 16);
        self.store(f, p, 24);
        for j in ARGS_OFFSET..offset {
            self.store(zero, p, 8 * (j as i32 + 1));
        }
        for (k, v) in vals.iter().enumerate() {
            self.store(*v, p, 8 * ((offset + k) as i32 + 1));
        }
        let node = self.add_k(p, TAG_NODE as i64);
        (V::T(node), Ty::Node(len.max(self.sh.offset) as u32))
    }

    fn gen_for_args(&mut self, node: &Ir, offset: u32, arg: &VarInfo, index: Option<&VarInfo>, body: &Ir) -> (V, Ty) {
        let (nv, nt) = self.emit(node, true);
        let n = self.tag(nv);
        if !matches!(nt, Ty::Node(_)) {
            let ok = self.is_node(n);
            let cont = self.b.create_block();
            let bad = self.b.create_block();
            self.b.set_cold_block(bad);
            self.brif(ok, cont, bad);
            self.b.switch_to_block(bad);
            let ctx = self.ctx;
            self.call(rt_not_a_node as *const () as usize, self.sig2, &[ctx, n]);
            let err = self.err_block;
            self.jump(err);
            self.b.switch_to_block(cont);
        }
        if self.is_trivial(body) {
            return self.nil();
        }
        let len = self.b.ins().uload32(mf(), n, OFF_LEN);
        let header = self.b.create_block();
        self.b.append_block_param(header, I64);
        let body_b = self.b.create_block();
        let exit = self.b.create_block();
        let first = self.ic(offset as i64);
        self.jump1(header, first);
        self.b.switch_to_block(header);
        let j = self.b.block_params(header)[0];
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, j, len);
        self.brif(more, body_b, exit);
        self.b.switch_to_block(body_b);
        let scaled = self.shl_k(j, 3);
        let addr = self.b.ins().iadd(n, scaled);
        let v = self.load(addr, 3);
        self.set_var(arg, V::T(v), Ty::Any);
        if let Some(ix) = index {
            let i = self.add_k(j, -(offset as i64));
            let tagged = self.shl_k(i, 1);
            self.set_var(ix, V::T(tagged), Ty::Fix(0, u32::MAX as i64));
        }
        self.emit(body, false);
        let next = self.add_k(j, 1);
        self.jump1(header, next);
        self.b.switch_to_block(exit);
        self.nil()
    }

    // ----- primitives

    fn test_kind(&self, p: &'static Prim, args: &[Ir]) -> Option<Test> {
        Some(match (p.name, args.len()) {
            ("ROSE-NODE-P", 1) => Test::NodeP,
            ("EQ", 2) => Test::Eq,
            ("EQL", 2) => Test::Eql,
            ("CONSP", 1) => Test::Tag(TAG_MASK, TAG_CONS, true),
            ("ATOM", 1) => Test::Tag(TAG_MASK, TAG_CONS, false),
            ("SYMBOLP", 1) => Test::Tag(0xF, TAG_SYM, true),
            ("FIXNUMP", 1) => Test::Tag(1, 0, true),
            ("LISTP", 1) => Test::Listp,
            ("=", 2) => Test::Cmp(IntCC::Equal, FloatCC::Equal),
            ("/=", 2) => Test::Cmp(IntCC::NotEqual, FloatCC::NotEqual),
            ("<", 2) => Test::Cmp(IntCC::SignedLessThan, FloatCC::LessThan),
            ("<=", 2) => Test::Cmp(IntCC::SignedLessThanOrEqual, FloatCC::LessThanOrEqual),
            (">", 2) => Test::Cmp(IntCC::SignedGreaterThan, FloatCC::GreaterThan),
            (">=", 2) => Test::Cmp(IntCC::SignedGreaterThanOrEqual, FloatCC::GreaterThanOrEqual),
            ("=", n) if n >= 3 => Test::Chain(IntCC::Equal),
            ("<", n) if n >= 3 => Test::Chain(IntCC::SignedLessThan),
            ("<=", n) if n >= 3 => Test::Chain(IntCC::SignedLessThanOrEqual),
            (">", n) if n >= 3 => Test::Chain(IntCC::SignedGreaterThan),
            (">=", n) if n >= 3 => Test::Chain(IntCC::SignedGreaterThanOrEqual),
            ("INTEGERP" | "RATIONALP", 1) => Test::Number(false),
            ("NUMBERP" | "REALP", 1) => Test::Number(true),
            ("ZEROP", 1) => Test::Sign(IntCC::Equal, FloatCC::Equal),
            ("PLUSP", 1) => Test::Sign(IntCC::SignedGreaterThan, FloatCC::GreaterThan),
            ("MINUSP", 1) => Test::Sign(IntCC::SignedLessThan, FloatCC::LessThan),
            ("NODE-EQUAL" | "SEQ-EQUAL", 3) => match const_fix(&args[2]) {
                Some(off) if (0..1 << 24).contains(&off) => {
                    Test::NodeEqual(p.name == "SEQ-EQUAL", (off as usize).max(ARGS_OFFSET))
                }
                _ => return None,
            },
            _ => return None,
        })
    }

    /// The truth of a predicate call, as an i8.
    fn gen_test(&mut self, p: &'static Prim, test: Test, args: &[Ir]) -> Value {
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(self.emit(a, true));
        }
        let truth = |fx: &mut Self, b: bool| fx.b.ins().iconst(types::I8, b as i64);
        match test {
            Test::NodeP => match vals[0].1 {
                Ty::Node(_) => truth(self, true),
                Ty::Fix(..) | Ty::Single | Ty::NonNode => truth(self, false),
                _ => {
                    let x = self.tag(vals[0].0);
                    self.is_node(x)
                }
            },
            Test::Eq => {
                let a = self.tag(vals[0].0);
                let b = self.tag(vals[1].0);
                self.b.ins().icmp(IntCC::Equal, a, b)
            }
            Test::Eql => {
                let a = self.tag(vals[0].0);
                let b = self.tag(vals[1].0);
                // Only two heap numbers can be EQL without being EQ.
                let immediate = |ir: &Ir, ty: Ty| {
                    matches!(ty, Ty::Fix(..) | Ty::Single | Ty::Node(_)) || matches!(ir, Ir::Const(c) if !is_obj(c.raw()))
                };
                if immediate(&args[0], vals[0].1) || immediate(&args[1], vals[1].1) {
                    return self.b.ins().icmp(IntCC::Equal, a, b);
                }
                let merge = self.b.create_block();
                self.b.append_block_param(merge, types::I8);
                let differ = self.b.create_block();
                let slow = self.b.create_block();
                self.b.set_cold_block(slow);
                let same = self.b.ins().icmp(IntCC::Equal, a, b);
                let yes = truth(self, true);
                let no: [BlockArg; 0] = [];
                self.b.ins().brif(same, merge, &[BlockArg::Value(yes)], differ, &no);
                self.b.switch_to_block(differ);
                // Both heap objects?
                let both = self.b.ins().bor(a, b);
                let low = self.band_k(both, 0b110);
                let low_a = self.band_k(a, 1);
                let low_b = self.band_k(b, 1);
                let ones = self.b.ins().band(low_a, low_b);
                let objs = self.cmp_k(IntCC::Equal, low, 0);
                let odd = self.cmp_k(IntCC::NotEqual, ones, 0);
                let heap = self.b.ins().band(objs, odd);
                let no_v = truth(self, false);
                self.b.ins().brif(heap, slow, &no, merge, &[BlockArg::Value(no_v)]);
                self.b.switch_to_block(slow);
                let r = self.call(rt_eql as *const () as usize, self.sig2, &[a, b]);
                let c = self.cmp_k(IntCC::NotEqual, r, 0);
                self.jump1(merge, c);
                self.b.switch_to_block(merge);
                self.b.block_params(merge)[0]
            }
            Test::Tag(mask, tag, sense) => {
                let x = self.tag(vals[0].0);
                let t = self.band_k(x, mask as i64);
                self.cmp_k(if sense { IntCC::Equal } else { IntCC::NotEqual }, t, tag as i64)
            }
            Test::Listp => {
                let x = self.tag(vals[0].0);
                let t = self.band_k(x, TAG_MASK as i64);
                let cons = self.cmp_k(IntCC::Equal, t, TAG_CONS as i64);
                let nil = self.cmp_k(IntCC::Equal, x, NIL as i64);
                self.b.ins().bor(cons, nil)
            }
            Test::Cmp(icc, fcc) => {
                let ((av, at), (bv, bt)) = (vals[0], vals[1]);
                self.compare(p, icc, fcc, av, at, bv, bt, None)
            }
            Test::Sign(icc, fcc) => {
                let (av, at) = vals[0];
                let zero = self.ic(0);
                self.compare(p, icc, fcc, av, at, V::T(zero), Ty::Fix(0, 0), Some(()))
            }
            Test::Chain(icc) => {
                let tagged: Vec<Value> = vals.iter().map(|(v, _)| self.tag(*v)).collect();
                if vals.iter().any(|(_, t)| matches!(t, Ty::Single | Ty::Node(_))) {
                    let r = self.call_prim(p, &tagged);
                    return self.cmp_k(IntCC::NotEqual, r, NIL as i64);
                }
                // All fixnums?  Their low bits are all zero.
                let mut slow = Slow::default();
                let mut unknown: Option<Value> = None;
                for (k, (_, t)) in vals.iter().enumerate() {
                    if !matches!(t, Ty::Fix(..)) {
                        unknown = Some(match unknown {
                            Some(u) => self.b.ins().bor(u, tagged[k]),
                            None => tagged[k],
                        });
                    }
                }
                if let Some(u) = unknown {
                    let ok = self.is_fix(u);
                    self.guard(&mut slow, ok);
                }
                let mut c = self.b.ins().icmp(icc, tagged[0], tagged[1]);
                for k in 1..tagged.len() - 1 {
                    let next = self.b.ins().icmp(icc, tagged[k], tagged[k + 1]);
                    c = self.b.ins().band(c, next);
                }
                self.finish_test(slow, c, p, &tagged)
            }
            Test::Number(single) => {
                let (v, ty) = vals[0];
                match ty {
                    Ty::Fix(..) => return truth(self, true),
                    Ty::Single => return truth(self, single),
                    Ty::Node(_) => return truth(self, false),
                    _ => {}
                }
                let x = self.tag(v);
                let merge = self.b.create_block();
                self.b.append_block_param(merge, types::I8);
                let other = self.b.create_block();
                let heap = self.b.create_block();
                self.b.set_cold_block(heap);
                let no: [BlockArg; 0] = [];
                let yes = truth(self, true);
                let fix = self.is_fix(x);
                self.b.ins().brif(fix, merge, &[BlockArg::Value(yes)], other, &no);
                self.b.switch_to_block(other);
                // A heap object may be a bignum, a ratio or a double-float.
                let tag = self.band_k(x, TAG_MASK as i64);
                let is_obj = self.cmp_k(IntCC::Equal, tag, TAG_OBJ as i64);
                let sub = self.band_k(x, IMM_MASK as i64);
                let is_single = self.cmp_k(IntCC::Equal, sub, SUBTAG_SINGLE as i64);
                let immediate = if single { is_single } else { truth(self, false) };
                self.b.ins().brif(is_obj, heap, &no, merge, &[BlockArg::Value(immediate)]);
                self.b.switch_to_block(heap);
                let r = self.call_prim(p, &[x]);
                let c = self.cmp_k(IntCC::NotEqual, r, NIL as i64);
                self.jump1(merge, c);
                self.b.switch_to_block(merge);
                self.b.block_params(merge)[0]
            }
            Test::NodeEqual(seq, off) => {
                let a = self.tag(vals[0].0);
                let b = self.tag(vals[1].0);
                let merge = self.b.create_block();
                self.b.append_block_param(merge, types::I8);
                let differ = self.b.create_block();
                let same = self.b.ins().icmp(IntCC::Equal, a, b);
                let yes = truth(self, true);
                let no: [BlockArg; 0] = [];
                self.b.ins().brif(same, merge, &[BlockArg::Value(yes)], differ, &no);
                self.b.switch_to_block(differ);
                let off = self.ic(off as i64);
                let f = if seq { rt_seq_equal as *const () as usize } else { rt_node_equal as *const () as usize };
                let r = self.call(f, self.sig3, &[a, b, off]);
                let c = self.cmp_k(IntCC::NotEqual, r, 0);
                self.jump1(merge, c);
                self.b.switch_to_block(merge);
                self.b.block_params(merge)[0]
            }
        }
    }

    /// A numeric comparison.  `unary` marks a comparison with zero (ZEROP and
    /// friends), whose primitive takes the first operand only.
    #[allow(clippy::too_many_arguments)]
    fn compare(&mut self, p: &'static Prim, icc: IntCC, fcc: FloatCC, av: V, at: Ty, bv: V, bt: Ty, unary: Option<()>) -> Value {
        if at == Ty::Single && (bt == Ty::Single || unary.is_some()) {
            let a = self.float(av);
            let b = if unary.is_some() { self.b.ins().f32const(0.0) } else { self.float(bv) };
            return self.b.ins().fcmp(fcc, a, b);
        }
        let a = self.tag(av);
        let b = self.tag(bv);
        let slow_args: Vec<Value> = if unary.is_some() { vec![a] } else { vec![a, b] };
        let hopeless = |t: Ty| matches!(t, Ty::Single | Ty::Node(_));
        if hopeless(at) || hopeless(bt) {
            let r = self.call_prim(p, &slow_args);
            return self.cmp_k(IntCC::NotEqual, r, NIL as i64);
        }
        let mut slow = Slow::default();
        self.guard_fix2(&mut slow, a, at, b, bt);
        let c = self.b.ins().icmp(icc, a, b);
        self.finish_test(slow, c, p, &slow_args)
    }

    /// Both operands fixnums?
    fn guard_fix2(&mut self, slow: &mut Slow, a: Value, at: Ty, b: Value, bt: Ty) {
        match (matches!(at, Ty::Fix(..)), matches!(bt, Ty::Fix(..))) {
            (true, true) => {}
            (true, false) => self.guard_fix(slow, b, bt),
            (false, true) => self.guard_fix(slow, a, at),
            (false, false) => {
                let both = self.b.ins().bor(a, b);
                let ok = self.is_fix(both);
                self.guard(slow, ok);
            }
        }
    }

    /// One step of `+ - * min max`.  `slow_args` are the arguments of the
    /// primitive that does the same thing.
    fn arith(&mut self, p: &'static Prim, op: Arith, a: (V, Ty), b: (V, Ty), slow_args: Option<Vec<Value>>) -> (V, Ty) {
        let ((av, at), (bv, bt)) = (a, b);
        if at == Ty::Single && bt == Ty::Single && matches!(op, Arith::Add | Arith::Sub | Arith::Mul) {
            let x = self.float(av);
            let y = self.float(bv);
            let r = match op {
                Arith::Add => self.b.ins().fadd(x, y),
                Arith::Sub => self.b.ins().fsub(x, y),
                _ => self.b.ins().fmul(x, y),
            };
            return (V::F(r), Ty::Single);
        }
        let x = self.tag(av);
        let y = self.tag(bv);
        let slow_args = slow_args.unwrap_or_else(|| vec![x, y]);
        let hopeless = |t: Ty| matches!(t, Ty::Single | Ty::Node(_));
        if hopeless(at) || hopeless(bt) {
            return (V::T(self.call_prim(p, &slow_args)), Ty::NonNode);
        }
        // The range of the result when both operands are fixnums of known ranges.
        let range = match (at, bt) {
            (Ty::Fix(al, ah), Ty::Fix(bl, bh)) => {
                let (al, ah, bl, bh) = (al as i128, ah as i128, bl as i128, bh as i128);
                match op {
                    Arith::Add => fix_range(al + bl, ah + bh),
                    Arith::Sub => fix_range(al - bh, ah - bl),
                    Arith::Mul => {
                        let c = [al * bl, al * bh, ah * bl, ah * bh];
                        fix_range(*c.iter().min().unwrap(), *c.iter().max().unwrap())
                    }
                    Arith::Min => fix_range(al.min(bl), ah.min(bh)),
                    Arith::Max => fix_range(al.max(bl), ah.max(bh)),
                }
            }
            _ => None,
        };
        let mut slow = Slow::default();
        self.guard_fix2(&mut slow, x, at, y, bt);
        let r = match op {
            Arith::Min => self.b.ins().smin(x, y),
            Arith::Max => self.b.ins().smax(x, y),
            Arith::Add | Arith::Sub | Arith::Mul if range.is_some() => match op {
                Arith::Add => self.b.ins().iadd(x, y),
                Arith::Sub => self.b.ins().isub(x, y),
                _ => {
                    let n = self.sar_k(y, 1);
                    self.b.ins().imul(x, n)
                }
            },
            _ => {
                let (r, overflow) = match op {
                    Arith::Add => self.b.ins().sadd_overflow(x, y),
                    Arith::Sub => self.b.ins().ssub_overflow(x, y),
                    _ => {
                        let n = self.sar_k(y, 1);
                        self.b.ins().smul_overflow(x, n)
                    }
                };
                self.guard_not(&mut slow, overflow);
                r
            }
        };
        let exact = slow.block.is_none();
        let r = self.finish(slow, V::T(r), p, &slow_args);
        let ty = match range {
            Some(t) if exact => t,
            _ => Ty::NonNode,
        };
        (r, ty)
    }

    fn gen_prim(&mut self, p: &'static Prim, args: &[Ir], want: bool) -> (V, Ty) {
        if let Some(test) = self.test_kind(p, args) {
            let c = self.gen_test(p, test, args);
            if !want {
                return self.nil();
            }
            let t = self.ic(self.sh.t as i64);
            let n = self.ic(NIL as i64);
            return (V::T(self.b.ins().select(c, t, n)), Ty::NonNode);
        }
        let offset = self.sh.offset;
        match (p.name, args.len()) {
            ("NOT" | "NULL" | "ENDP", 1) => {
                let (v, ty) = self.emit(&args[0], true);
                let x = self.tag(v);
                let c = match ty {
                    Ty::Fix(..) | Ty::Single | Ty::Node(_) => self.b.ins().iconst(types::I8, 0),
                    _ => self.cmp_k(IntCC::Equal, x, NIL as i64),
                };
                let t = self.ic(self.sh.t as i64);
                let n = self.ic(NIL as i64);
                (V::T(self.b.ins().select(c, t, n)), Ty::NonNode)
            }
            ("+" | "-" | "*" | "MIN" | "MAX", n) if n >= 2 => {
                let op = match p.name {
                    "+" => Arith::Add,
                    "-" => Arith::Sub,
                    "*" => Arith::Mul,
                    "MIN" => Arith::Min,
                    _ => Arith::Max,
                };
                let mut vals = Vec::with_capacity(n);
                for a in args {
                    vals.push(self.emit(a, true));
                }
                let mut acc = vals[0];
                for v in &vals[1..] {
                    acc = self.arith(p, op, acc, *v, None);
                }
                acc
            }
            ("-", 1) => {
                let a = self.emit(&args[0], true);
                let x = self.tag(a.0);
                let zero = self.ic(0);
                self.arith(p, Arith::Sub, (V::T(zero), Ty::Fix(0, 0)), (V::T(x), a.1), Some(vec![x]))
            }
            ("1+" | "1-", 1) => {
                let a = self.emit(&args[0], true);
                let x = self.tag(a.0);
                let one = self.ic(make_fixnum(1) as i64);
                let op = if p.name == "1+" { Arith::Add } else { Arith::Sub };
                self.arith(p, op, (V::T(x), a.1), (V::T(one), Ty::Fix(1, 1)), Some(vec![x]))
            }
            ("CAR" | "FIRST" | "CDR" | "REST", 1) => {
                let (v, _) = self.emit(&args[0], true);
                let x = self.tag(v);
                let field = if matches!(p.name, "CAR" | "FIRST") { 5 } else { 13 };
                (V::T(self.gen_cxr(p, x, field)), Ty::Any)
            }
            ("ROSE-NODE-FSYM", 1) => {
                let (v, t) = self.emit(&args[0], true);
                let n = self.tag(v);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, t);
                let r = self.load(n, OFF_FSYM);
                (self.finish(slow, V::T(r), p, &[n]), Ty::Any)
            }
            ("ROSE-NODE-WEIGHT", 1) => {
                let (v, t) = self.emit(&args[0], true);
                let n = self.tag(v);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, t);
                let r = self.b.ins().load(F32, mf(), n, OFF_WEIGHT);
                (self.finish(slow, V::F(r), p, &[n]), Ty::Single)
            }
            ("ROSE-NODE-N-REWRITES", 1) => {
                let (v, t) = self.emit(&args[0], true);
                let n = self.tag(v);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, t);
                let count = self.load(n, OFF_NREW);
                // A count too large for a fixnum is a bignum.
                let (r, overflow) = self.b.ins().sadd_overflow(count, count);
                self.guard_not(&mut slow, overflow);
                (self.finish(slow, V::T(r), p, &[n]), Ty::NonNode)
            }
            ("%NODE-SET-N-REWRITES", 2) => {
                let (nv, nt) = self.emit(&args[0], true);
                let n = self.tag(nv);
                let (xv, xt) = self.emit(&args[1], true);
                let x = self.tag(xv);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, nt);
                self.guard_fix(&mut slow, x, xt);
                let count = self.sar_k(x, 1);
                self.store(count, n, OFF_NREW);
                (self.finish(slow, V::T(x), p, &[n, x]), xt)
            }
            ("%NODE-ADD-N-REWRITES", 2) if !want => {
                let (nv, nt) = self.emit(&args[0], true);
                let n = self.tag(nv);
                let (xv, xt) = self.emit(&args[1], true);
                let x = self.tag(xv);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, nt);
                self.guard_fix(&mut slow, x, xt);
                let count = self.load(n, OFF_NREW);
                let more = self.sar_k(x, 1);
                let new = self.b.ins().iadd(count, more);
                self.store(new, n, OFF_NREW);
                let (nil, _) = self.nil();
                self.finish(slow, nil, p, &[n, x]);
                self.nil()
            }
            ("%NODE-ADD-WEIGHT", 2) => {
                let (nv, nt) = self.emit(&args[0], true);
                let n = self.tag(nv);
                let (wv, wt) = self.emit(&args[1], true);
                let t = self.tag(wv);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, nt);
                let w = if wt == Ty::Single {
                    self.float(wv)
                } else {
                    let sub = self.band_k(t, IMM_MASK as i64);
                    let ok = self.cmp_k(IntCC::Equal, sub, SUBTAG_SINGLE as i64);
                    self.guard(&mut slow, ok);
                    self.untag_f32(t)
                };
                let old = self.b.ins().load(F32, mf(), n, OFF_WEIGHT);
                let new = self.b.ins().fadd(old, w);
                self.b.ins().store(mf(), new, n, OFF_WEIGHT);
                (self.finish(slow, V::F(new), p, &[n, t]), Ty::Single)
            }
            ("%NODE-SLOT", 2) => {
                let (nv, nt) = self.emit(&args[0], true);
                let n = self.tag(nv);
                match const_fix(&args[1]) {
                    Some(j) if (2..1 << 24).contains(&j) => {
                        let j = j as usize;
                        let index = self.ic(make_fixnum(j as i64) as i64);
                        let mut slow = Slow::default();
                        self.guard_node(&mut slow, n, nt);
                        self.guard_len(&mut slow, n, nt, j + 1);
                        let r = self.load(n, slot_off(j));
                        let ty = if (ARGS_OFFSET..offset).contains(&j) { self.slot_tys[j - ARGS_OFFSET] } else { Ty::Any };
                        (self.finish(slow, V::T(r), p, &[n, index]), ty)
                    }
                    _ => {
                        let (jv, _) = self.emit(&args[1], true);
                        let j = self.tag(jv);
                        (V::T(self.call_prim(p, &[n, j])), Ty::Any)
                    }
                }
            }
            ("%NODE-SET-SLOT", 3) => {
                let (nv, nt) = self.emit(&args[0], true);
                let n = self.tag(nv);
                match const_fix(&args[1]) {
                    Some(j) if (2..1 << 24).contains(&j) => {
                        let j = j as usize;
                        let index = self.ic(make_fixnum(j as i64) as i64);
                        let (xv, xt) = self.emit(&args[2], true);
                        let x = self.tag(xv);
                        if (ARGS_OFFSET..offset).contains(&j) && !subtype(xt, self.slot_tys[j - ARGS_OFFSET]) {
                            self.slot_tys[j - ARGS_OFFSET] = Ty::Any;
                            self.retry = true;
                        }
                        let mut slow = Slow::default();
                        self.guard_node(&mut slow, n, nt);
                        self.guard_len(&mut slow, n, nt, j + 1);
                        self.store(x, n, slot_off(j));
                        (self.finish(slow, V::T(x), p, &[n, index, x]), xt)
                    }
                    _ => {
                        let (jv, _) = self.emit(&args[1], true);
                        let j = self.tag(jv);
                        let (xv, xt) = self.emit(&args[2], true);
                        let x = self.tag(xv);
                        self.drop_slot_hyps();
                        (V::T(self.call_prim(p, &[n, j, x])), xt)
                    }
                }
            }
            ("N-VARIADIC-SLOTS", 2) if const_fix(&args[0]).is_some_and(|o| (0..1 << 24).contains(&o)) => {
                let off = const_fix(&args[0]).unwrap();
                let off_v = self.ic(make_fixnum(off) as i64);
                let (nv, nt) = self.emit(&args[1], true);
                let n = self.tag(nv);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, nt);
                let len = self.b.ins().uload32(mf(), n, OFF_LEN);
                let arity = self.add_k(len, -off);
                let r = self.shl_k(arity, 1);
                let least = match nt {
                    Ty::Node(m) => (m as i64).max(offset as i64),
                    _ => offset as i64,
                };
                (self.finish(slow, V::T(r), p, &[off_v, n]), Ty::Fix(least - off, u32::MAX as i64))
            }
            ("GET-VARIADIC-SLOT", 3) if const_fix(&args[1]).is_some_and(|o| (0..1 << 24).contains(&o)) => {
                let off = const_fix(&args[1]).unwrap();
                let off_v = self.ic(make_fixnum(off) as i64);
                match const_fix(&args[0]) {
                    Some(i) if i + off >= 2 && i + off < (1 << 24) => {
                        let j = (i + off) as usize;
                        let i_v = self.ic(make_fixnum(i) as i64);
                        let (nv, nt) = self.emit(&args[2], true);
                        let n = self.tag(nv);
                        let mut slow = Slow::default();
                        self.guard_node(&mut slow, n, nt);
                        self.guard_len(&mut slow, n, nt, j + 1);
                        let r = self.load(n, slot_off(j));
                        (self.finish(slow, V::T(r), p, &[i_v, off_v, n]), Ty::Any)
                    }
                    _ => {
                        let (iv, it) = self.emit(&args[0], true);
                        let i = self.tag(iv);
                        let (nv, nt) = self.emit(&args[2], true);
                        let n = self.tag(nv);
                        let mut slow = Slow::default();
                        self.guard_fix(&mut slow, i, it);
                        self.guard_node(&mut slow, n, nt);
                        // 2 <= i + offset < length, as one unsigned comparison
                        let len = self.b.ins().uload32(mf(), n, OFF_LEN);
                        let untagged = self.sar_k(i, 1);
                        let j = self.add_k(untagged, off - 2);
                        let room = self.add_k(len, -2);
                        let ok = self.b.ins().icmp(IntCC::UnsignedLessThan, j, room);
                        self.guard(&mut slow, ok);
                        let scaled = self.shl_k(j, 3);
                        let addr = self.b.ins().iadd(n, scaled);
                        let r = self.load(addr, slot_off(2));
                        (self.finish(slow, V::T(r), p, &[i, off_v, n]), Ty::Any)
                    }
                }
            }
            ("VARIADIC-SLOT-FROM-END", 2) if const_fix(&args[0]).is_some_and(|k| (0..1 << 24).contains(&k)) => {
                let k = const_fix(&args[0]).unwrap();
                let k_v = self.ic(make_fixnum(k) as i64);
                let (nv, nt) = self.emit(&args[1], true);
                let n = self.tag(nv);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, nt);
                // The slot is at index length - 1 - k, which must be 2 or more.
                self.guard_len(&mut slow, n, nt, k as usize + 3);
                let len = self.b.ins().uload32(mf(), n, OFF_LEN);
                let scaled = self.shl_k(len, 3);
                let addr = self.b.ins().iadd(n, scaled);
                let r = self.load(addr, 3 - 8 * (1 + k as i32));
                (self.finish(slow, V::T(r), p, &[k_v, n]), Ty::Any)
            }
            ("+" | "*", 1) => {
                let (v, ty) = self.emit(&args[0], true);
                match ty {
                    Ty::Fix(..) | Ty::Single => (v, ty),
                    _ => {
                        let x = self.tag(v);
                        let mut slow = Slow::default();
                        self.guard_fix(&mut slow, x, ty);
                        (self.finish(slow, V::T(x), p, &[x]), Ty::NonNode)
                    }
                }
            }
            ("LIST", n) if n >= 1 => {
                let vals = self.gen_args(args);
                let nil = self.ic(NIL as i64);
                (V::T(self.conses(&vals, nil)), Ty::NonNode)
            }
            ("CONS", 2) => {
                let vals = self.gen_args(args);
                (V::T(self.conses(&vals[..1], vals[1])), Ty::NonNode)
            }
            ("LIST*", n) if n >= 2 => {
                let vals = self.gen_args(args);
                (V::T(self.conses(&vals[..n - 1], vals[n - 1])), Ty::NonNode)
            }
            ("APPEND", 0) => self.nil(),
            ("APPEND", 1) => self.emit(&args[0], true),
            ("APPEND", n) => {
                // Everything is evaluated in order.  A list made on the spot
                // is kept as its items, which are consed straight onto what
                // follows; any other list is copied by the runtime.
                enum Part {
                    Items(Vec<Value>),
                    Whole(Value),
                }
                let mut parts = Vec::with_capacity(n - 1);
                for a in &args[..n - 1] {
                    match a {
                        Ir::CallPrim(q, items) if q.name == "LIST" => parts.push(Part::Items(self.gen_args(items))),
                        _ => {
                            let (v, _) = self.emit(a, true);
                            parts.push(Part::Whole(self.tag(v)));
                        }
                    }
                }
                let (last, last_ty) = self.emit(&args[n - 1], true);
                let last = self.tag(last);
                let nil = self.ic(NIL as i64);
                let ctx = self.ctx;
                let mut slow = Slow::default();
                let mut tail = last;
                let mut made = false;
                for part in parts.iter().rev() {
                    match part {
                        Part::Items(items) => {
                            made |= !items.is_empty();
                            tail = self.conses(items, tail);
                        }
                        Part::Whole(x) => {
                            let r = self.call(rt_append2 as *const () as usize, self.sig3, &[ctx, *x, tail]);
                            let ok = self.cmp_k(IntCC::NotEqual, r, NOT_HANDLED as i64);
                            self.guard(&mut slow, ok);
                            tail = r;
                        }
                    }
                }
                let ty = if made || last_ty == Ty::NonNode { Ty::NonNode } else { Ty::Any };
                let Some(blk) = slow.block else {
                    return (V::T(tail), ty);
                };
                // Something is not a list: the primitive says so.
                let merge = self.b.create_block();
                self.b.append_block_param(merge, I64);
                self.jump1(merge, tail);
                self.b.switch_to_block(blk);
                let mut full = Vec::with_capacity(n);
                for part in &parts {
                    match part {
                        Part::Items(items) => full.push(self.conses(items, nil)),
                        Part::Whole(x) => full.push(*x),
                    }
                }
                full.push(last);
                let r = self.call_prim(p, &full);
                self.jump1(merge, r);
                self.b.switch_to_block(merge);
                (V::T(self.b.block_params(merge)[0]), ty)
            }
            ("LENGTH", 1) => {
                let (v, _) = self.emit(&args[0], true);
                let x = self.tag(v);
                let mut slow = Slow::default();
                let head = self.b.create_block();
                self.b.append_block_param(head, I64);
                self.b.append_block_param(head, I64);
                let body = self.b.create_block();
                let exit = self.b.create_block();
                let zero = self.ic(0);
                self.b.ins().jump(head, &[BlockArg::Value(x), BlockArg::Value(zero)]);
                self.b.switch_to_block(head);
                let cur = self.b.block_params(head)[0];
                let count = self.b.block_params(head)[1];
                let tag = self.band_k(cur, TAG_MASK as i64);
                let is_cons = self.cmp_k(IntCC::Equal, tag, TAG_CONS as i64);
                self.brif(is_cons, body, exit);
                self.b.switch_to_block(body);
                let next = self.load(cur, 13);
                let more = self.add_k(count, 2);
                self.b.ins().jump(head, &[BlockArg::Value(next), BlockArg::Value(more)]);
                self.b.switch_to_block(exit);
                let ok = self.cmp_k(IntCC::Equal, cur, NIL as i64);
                self.guard(&mut slow, ok);
                (self.finish(slow, V::T(count), p, &[x]), Ty::Fix(0, 1 << 48))
            }
            ("SUBSEQ", 2 | 3) => {
                let vals = self.gen_args(args);
                let end = if vals.len() == 3 { vals[2] } else { self.ic(NIL as i64) };
                let ctx = self.ctx;
                let mut slow = Slow::default();
                let r = self.call(rt_subseq as *const () as usize, self.sig4, &[ctx, vals[0], vals[1], end]);
                let ok = self.cmp_k(IntCC::NotEqual, r, NOT_HANDLED as i64);
                self.guard(&mut slow, ok);
                (self.finish(slow, V::T(r), p, &vals), Ty::Any)
            }
            ("NTH", 2) => {
                let vals = self.gen_args(args);
                let ctx = self.ctx;
                let mut slow = Slow::default();
                let r = self.call(rt_nth as *const () as usize, self.sig3, &[ctx, vals[0], vals[1]]);
                let ok = self.cmp_k(IntCC::NotEqual, r, NOT_HANDLED as i64);
                self.guard(&mut slow, ok);
                (self.finish(slow, V::T(r), p, &vals), Ty::Any)
            }
            ("VARIADIC-SLOTS-BETWEEN", 4)
                if args[..3].iter().all(|a| const_fix(a).is_some_and(|k| (0..1 << 24).contains(&k))) =>
            {
                let (from_start, from_end, off) =
                    (const_fix(&args[0]).unwrap(), const_fix(&args[1]).unwrap(), const_fix(&args[2]).unwrap());
                let consts: Vec<Value> =
                    [from_start, from_end, off].iter().map(|k| self.ic(make_fixnum(*k) as i64)).collect();
                let (nv, nt) = self.emit(&args[3], true);
                let n = self.tag(nv);
                let nil = self.ic(NIL as i64);
                let mut slow = Slow::default();
                self.guard_node(&mut slow, n, nt);
                // The slots first .. length - from_end - 1.
                let first = off.max(2) + from_start;
                let len = self.b.ins().uload32(mf(), n, OFF_LEN);
                let count = self.add_k(len, -(first + from_end));
                let some = self.cmp_k(IntCC::SignedGreaterThan, count, 0);
                let build = self.b.create_block();
                let merge = self.b.create_block();
                self.b.append_block_param(merge, I64);
                let no: [BlockArg; 0] = [];
                self.b.ins().brif(some, build, &no, merge, &[BlockArg::Value(nil)]);
                self.b.switch_to_block(build);
                let bytes = self.shl_k(count, 4);
                let cells = self.alloc_v(bytes);
                let end = self.b.ins().iadd(cells, bytes);
                let src = self.add_k(n, slot_off(first as usize) as i64);
                let copy = self.b.create_block();
                self.b.append_block_param(copy, I64);
                self.b.append_block_param(copy, I64);
                let done = self.b.create_block();
                self.b.ins().jump(copy, &[BlockArg::Value(cells), BlockArg::Value(src)]);
                self.b.switch_to_block(copy);
                let dst = self.b.block_params(copy)[0];
                let from = self.b.block_params(copy)[1];
                let item = self.load(from, 0);
                self.store(item, dst, 0);
                let next = self.add_k(dst, 16);
                let link = self.add_k(dst, 16 - 8 + TAG_CONS as i64);
                self.store(link, dst, 8);
                let from_next = self.add_k(from, 8);
                let last = self.b.ins().icmp(IntCC::Equal, next, end);
                self.b.ins().brif(last, done, &no, copy, &[BlockArg::Value(next), BlockArg::Value(from_next)]);
                self.b.switch_to_block(done);
                self.store(nil, end, -8);
                let list = self.add_k(cells, TAG_CONS as i64 - 8);
                self.jump1(merge, list);
                self.b.switch_to_block(merge);
                let r = self.b.block_params(merge)[0];
                let mut slow_args = consts;
                slow_args.push(n);
                (self.finish(slow, V::T(r), p, &slow_args), Ty::NonNode)
            }
            ("%FASTEXP2", 1) => {
                let (xv, xt) = self.emit(&args[0], true);
                let x = self.tag(xv);
                let mut slow = Slow::default();
                self.guard_fix(&mut slow, x, xt);
                let ctx = self.ctx;
                let flags = mf().with_readonly(true);
                let bc = self.b.ins().load(I64, flags, ctx, offset_of!(SearchCtx, beta_constant) as i32);
                let power = self.sar_k(x, 1);
                let scaled = self.b.ins().imul(power, bc);
                let biased = self.add_k(scaled, (127 << 23) - 366393);
                let top = self.ic(1e20f32.to_bits() as i64);
                let capped = self.b.ins().smin(biased, top);
                let zero = self.ic(0);
                let clamped = self.b.ins().smax(capped, zero);
                let bits = self.b.ins().ireduce(types::I32, clamped);
                let f = self.b.ins().bitcast(F32, MemFlagsData::new(), bits);
                (self.finish(slow, V::F(f), p, &[x]), Ty::Single)
            }
            ("%SET-LAST-FIRED", 1) if matches!(&args[0], Ir::Const(c) if c.is_symbol()) => {
                let (v, ty) = self.emit(&args[0], true);
                let x = self.tag(v);
                let ctx = self.ctx;
                self.store(x, ctx, offset_of!(SearchCtx, last_fired) as i32);
                (V::T(x), ty)
            }
            _ => {
                let vals = self.gen_args(args);
                let r = self.call_prim(p, &vals);
                let ty = match p.name {
                    "LENGTH" | "LIST-LENGTH" => Ty::Fix(0, 1 << 48),
                    "NODE-REPLACE-ARG" => Ty::Node(offset as u32),
                    "CONS" | "LIST" | "LIST*" | "APPEND" | "REVERSE" | "VARIADIC-SLOTS-BETWEEN" => Ty::NonNode,
                    _ => Ty::Any,
                };
                (V::T(r), ty)
            }
        }
    }

    /// The node has at least `need` elements?
    fn guard_len(&mut self, slow: &mut Slow, n: Value, nt: Ty, need: usize) {
        let known = match nt {
            Ty::Node(m) => (m as usize).max(self.sh.offset),
            _ => self.sh.offset,
        };
        if need > known {
            let len = self.b.ins().uload32(mf(), n, OFF_LEN);
            let ok = self.cmp_k(IntCC::UnsignedGreaterThanOrEqual, len, need as i64);
            self.guard(slow, ok);
        }
    }

    /// CAR or CDR: the field of a cons, NIL for NIL, the primitive for anything else.
    fn gen_cxr(&mut self, p: &'static Prim, x: Value, field: i32) -> Value {
        let merge = self.b.create_block();
        self.b.append_block_param(merge, I64);
        let cons_b = self.b.create_block();
        let other = self.b.create_block();
        let slow = self.b.create_block();
        self.b.set_cold_block(slow);
        let counted = self.b.create_block();
        let adopt = self.b.create_block();
        self.b.set_cold_block(adopt);
        let no: [BlockArg; 0] = [];

        let tag = self.band_k(x, TAG_MASK as i64);
        let is_cons = self.cmp_k(IntCC::Equal, tag, TAG_CONS as i64);
        self.brif(is_cons, cons_b, other);

        self.b.switch_to_block(other);
        let is_nil = self.cmp_k(IntCC::Equal, x, NIL as i64);
        self.b.ins().brif(is_nil, merge, &[BlockArg::Value(x)], slow, &no);

        self.b.switch_to_block(slow);
        let r = self.call_prim(p, &[x]);
        self.jump1(merge, r);

        self.b.switch_to_block(cons_b);
        let v = self.load(x, field);
        // A reference-counted cons owns its fields; whoever takes a counted
        // value out of one must keep it alive.
        let low = self.band_k(v, 0b1101);
        let is_counted = self.cmp_k(IntCC::Equal, low, 0b0001);
        self.b.ins().brif(is_counted, counted, &no, merge, &[BlockArg::Value(v)]);

        self.b.switch_to_block(counted);
        let young = self.band_k(x, 0b1000);
        let in_nursery = self.cmp_k(IntCC::NotEqual, young, 0);
        self.b.ins().brif(in_nursery, merge, &[BlockArg::Value(v)], adopt, &no);

        self.b.switch_to_block(adopt);
        let ctx = self.ctx;
        self.call(rt_adopt as *const () as usize, self.sig2, &[ctx, v]);
        self.jump1(merge, v);

        self.b.switch_to_block(merge);
        self.b.block_params(merge)[0]
    }
}

// ---------------------------------------------------------------------------
// Driving the compiler
// ---------------------------------------------------------------------------

enum Built {
    /// The function and the type of its value.
    Done(ir::Function, Ty),
    Bail(&'static str),
}

#[allow(clippy::too_many_arguments)]
fn build(
    module: &mut JITModule,
    sh: &Shared,
    kind: Kind,
    def: &LambdaDef,
    sig: &ir::Signature,
    index: u32,
    slot_tys: &mut Vec<Ty>,
    sites: &mut Vec<Box<Site>>,
    descs: &mut Vec<Box<NodeDesc>>,
) -> Built {
    let params = match kind {
        Kind::Finalize | Kind::GetCost => 1,
        Kind::SampleInf | Kind::SampleFin => 2,
        Kind::Global => def.required.len(),
    };
    if !def.is_simple() || def.required.len() != params || !def.captures.is_empty() {
        return Built::Bail("unexpected lambda list");
    }
    let mut hyps: HashMap<u32, Ty> = HashMap::new();
    let mut fctx = FunctionBuilderContext::new();
    // Each round drops at least one assumption.
    for _ in 0..10_000 {
        let mut func = ir::Function::with_name_signature(ir::UserFuncName::user(0, index), sig.clone());
        let finalize_ref = sh.finalize.map(|id| module.declare_func_in_func(id, &mut func));
        let global_refs: Vec<FuncRef> =
            sh.globals.iter().map(|g| module.declare_func_in_func(g.id, &mut func)).collect();
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let helper = |b: &mut FunctionBuilder, n: usize| {
            let mut s = ir::Signature::new(sh.call_conv);
            for _ in 0..n {
                s.params.push(AbiParam::new(I64));
            }
            s.returns.push(AbiParam::new(I64));
            b.import_signature(s)
        };
        let (sig2, sig3, sig4) = (helper(&mut b, 2), helper(&mut b, 3), helper(&mut b, 4));
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let args: Vec<Value> = b.block_params(entry).to_vec();
        let err_block = b.create_block();
        b.set_cold_block(err_block);
        let scratch = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
        let mut fx = Fx {
            b,
            sh,
            hyps: &mut hyps,
            slot_tys,
            sites,
            descs,
            ctx: args[0],
            vars: vec![None; def.nslots as usize],
            refine: Vec::new(),
            blocks: HashMap::new(),
            tags: HashMap::new(),
            err_block,
            scratch,
            scratch_words: 1,
            sig2,
            sig3,
            sig4,
            finalize_ref,
            global_refs,
            nslots: def.nslots,
            bail: None,
            retry: false,
        };
        if kind == Kind::Global {
            // User code may recurse without end: like the interpreter, stop
            // before the control stack runs out.
            let sp = fx.b.ins().get_stack_pointer(I64);
            let ctx = fx.ctx;
            let limit = fx.load(ctx, offset_of!(SearchCtx, stack_limit) as i32);
            let ok = fx.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, sp, limit);
            let cont = fx.b.create_block();
            let deep = fx.b.create_block();
            fx.b.set_cold_block(deep);
            fx.brif(ok, cont, deep);
            fx.b.switch_to_block(deep);
            fx.call(rt_stack_exhausted as *const () as usize, fx.sig2, &[ctx, ctx]);
            let err = fx.err_block;
            fx.jump(err);
            fx.b.switch_to_block(cont);
            for (k, var) in def.required.iter().enumerate() {
                fx.set_var(var, V::T(args[1 + k]), Ty::Any);
            }
        } else {
            // The arguments, as the driver passes them.
            let subject_ty = if kind == Kind::GetCost { Ty::Any } else { Ty::Node(sh.offset as u32) };
            fx.set_var(&def.required[0], V::T(args[1]), subject_ty);
            match kind {
                Kind::SampleInf => fx.set_var(&def.required[1], V::T(args[2]), Ty::Fix(0, MOST_POSITIVE_FIXNUM)),
                Kind::SampleFin => fx.set_var(&def.required[1], V::F(args[2]), Ty::Single),
                _ => {}
            }
        }
        let (v, value_ty) = fx.emit(&def.body, true);
        let result = fx.tag(v);
        fx.b.ins().return_(&[result]);
        fx.b.switch_to_block(fx.err_block);
        let sentinel = fx.ic(ERR_SENTINEL as i64);
        fx.b.ins().return_(&[sentinel]);

        let (bail, retry, words) = (fx.bail, fx.retry, fx.scratch_words);
        fx.b.func.sized_stack_slots[scratch].size = 8 * words;
        fx.b.seal_all_blocks();
        fx.b.finalize(module.target_config());
        if let Some(why) = bail {
            return Built::Bail(why);
        }
        if !retry {
            return Built::Done(func, value_ty);
        }
    }
    Built::Bail("type assumptions did not settle")
}

/// Compile the functions of a rule set.  `slot_specs` are the declared types
/// of the analyses, in the order of their slots.
pub fn compile(
    it: &mut Interp,
    offset: usize,
    slot_specs: &[Rc<TypeSpec>],
    defs: [&Rc<LambdaDef>; 4],
) -> Option<JitCode> {
    if !enabled() {
        return None;
    }
    let verify = env_flag("GGS_JIT_VERIFY").unwrap_or(cfg!(debug_assertions));
    let flags = [
        ("opt_level", "speed"),
        ("enable_verifier", if verify { "true" } else { "false" }),
        ("unwind_info", "false"),
    ];
    let builder = match JITBuilder::with_flags(&flags, default_libcall_names()) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("; rust-ggs: no JIT on this machine ({e}); rule sets are interpreted");
            return None;
        }
    };
    let mut module = JITModule::new(builder);
    let call_conv = module.isa().default_call_conv();
    let signature = |module: &JITModule, kind: Kind| {
        let mut sig = module.make_signature();
        sig.params.push(AbiParam::new(I64));
        sig.params.push(AbiParam::new(I64));
        match kind {
            Kind::SampleInf => sig.params.push(AbiParam::new(I64)),
            Kind::SampleFin => sig.params.push(AbiParam::new(F32)),
            _ => {}
        }
        sig.returns.push(AbiParam::new(I64));
        sig
    };
    const KINDS: [Kind; 4] = [Kind::Finalize, Kind::SampleInf, Kind::SampleFin, Kind::GetCost];
    const NAMES: [&str; 4] = ["finalize-node", "sample-inf-temp", "sample-fin-temp", "get-cost"];
    let sigs: Vec<ir::Signature> = KINDS.iter().map(|k| signature(&module, *k)).collect();
    let finalize_id = module.declare_function(NAMES[0], Linkage::Local, &sigs[0]).ok()?;

    // A node starts with fixnum 0 in its analysis slots.
    let mut slot_tys: Vec<Ty> = slot_specs.iter().map(|s| join(spec_ty(s), Ty::Fix(0, 0))).collect();
    let mut sites = Vec::new();
    let mut descs = Vec::new();
    let mut sh = Shared {
        offset,
        t: symbol_raw(Symbol::t()),
        finalize: Some(finalize_id),
        call_conv,
        globals: Vec::new(),
        global_index: HashMap::new(),
    };
    // The global functions the rules call are compiled with them.
    let mut order = Vec::new();
    if env_flag("GGS_JIT_GLOBALS").unwrap_or(true) {
        for def in &defs {
            discover(it, &mut module, &mut sh, &def.body, &mut order);
        }
    }
    let mut built: Vec<Option<ir::Function>>;
    let mut built_globals: Vec<Option<ir::Function>>;
    let mut rounds = 0;
    loop {
        rounds += 1;
        built = Vec::new();
        built_globals = sh.globals.iter().map(|_| None).collect();
        let assumed = slot_tys.clone();
        sh.finalize = Some(finalize_id);
        for g in sh.globals.iter_mut() {
            g.ret = Ty::Any;
        }
        // Callees first: a caller uses the type of their value.
        for &k in &order {
            let (def, sig) = (sh.globals[k].def.clone(), sh.globals[k].sig.clone());
            match build(&mut module, &sh, Kind::Global, &def, &sig, 4 + k as u32, &mut slot_tys, &mut sites, &mut descs)
            {
                Built::Done(f, ty) => {
                    built_globals[k] = Some(f);
                    sh.globals[k].ret = ty;
                }
                Built::Bail(why) => {
                    if debug() {
                        eprintln!("; jit: {} stays interpreted: {}", sh.globals[k].sym.name(), why);
                    }
                    if stores_slots(&def.body) {
                        slot_tys.iter_mut().for_each(|t| *t = Ty::Any);
                    }
                }
            }
            if slot_tys != assumed {
                break;
            }
        }
        for (i, kind) in KINDS.iter().enumerate() {
            if slot_tys != assumed {
                break;
            }
            let f = match build(&mut module, &sh, *kind, defs[i], &sigs[i], i as u32, &mut slot_tys, &mut sites, &mut descs) {
                Built::Done(f, _) => Some(f),
                Built::Bail(why) => {
                    if debug() {
                        eprintln!("; jit: {} stays interpreted: {}", NAMES[i], why);
                    }
                    // The interpreter stores what it likes into the analysis slots.
                    if stores_slots(&defs[i].body) {
                        slot_tys.iter_mut().for_each(|t| *t = Ty::Any);
                    }
                    if i == 0 {
                        sh.finalize = None;
                    }
                    None
                }
            };
            built.push(f);
            if slot_tys != assumed {
                break;
            }
        }
        if slot_tys == assumed {
            break;
        }
        if rounds > 64 {
            return None;
        }
    }
    if debug() {
        eprintln!("; jit: analysis slots {:?} after {} round(s)", slot_tys, rounds);
    }

    let mut ids: Vec<Option<FuncId>> = Vec::new();
    let mut sizes = [0usize; 4];
    let mut cx = module.make_context();
    let mut global_sizes = Vec::new();
    for (k, f) in built_globals.into_iter().enumerate() {
        let g = &sh.globals[k];
        cx.func = match f {
            Some(f) => f,
            None => build_stub(&mut module, &sh, g, 4 + k as u32),
        };
        if env_flag("GGS_JIT_DUMP").unwrap_or(false) {
            eprintln!("; jit: {}\n{}", g.sym.name(), cx.func.display());
        }
        if let Err(e) = module.define_function(g.id, &mut cx) {
            eprintln!("; rust-ggs: compiling {} failed ({e:?}); the rule set is interpreted", g.sym.name());
            return None;
        }
        let size = cx.compiled_code().map(|c| c.code_info().total_size).unwrap_or(0);
        if debug() {
            eprintln!("; jit: {} is {} bytes, a {:?}", g.sym.name(), size, g.ret);
        }
        global_sizes.push(size as usize);
        module.clear_context(&mut cx);
    }
    for (i, f) in built.into_iter().enumerate() {
        let Some(func) = f else {
            ids.push(None);
            continue;
        };
        let id = if i == 0 { finalize_id } else { module.declare_function(NAMES[i], Linkage::Local, &sigs[i]).ok()? };
        if env_flag("GGS_JIT_DUMP").unwrap_or(false) {
            eprintln!("; jit: {}\n{}", NAMES[i], func.display());
        }
        cx.func = func;
        if let Err(e) = module.define_function(id, &mut cx) {
            eprintln!("; rust-ggs: compiling {} failed ({e:?}); the rule set is interpreted", NAMES[i]);
            return None;
        }
        let size = cx.compiled_code().map(|c| c.code_info().total_size).unwrap_or(0);
        if debug() {
            eprintln!("; jit: {} is {} bytes", NAMES[i], size);
        }
        sizes[i] = size as usize;
        module.clear_context(&mut cx);
        ids.push(Some(id));
    }
    if ids.iter().all(|id| id.is_none()) {
        return None;
    }
    if let Err(e) = module.finalize_definitions() {
        eprintln!("; rust-ggs: the JIT failed ({e:?}); the rule set is interpreted");
        return None;
    }
    let ptr = |k: usize| ids[k].map(|id| module.get_finalized_function(id));
    if crate::prof::active() {
        for k in 0..4 {
            if let Some(p) = ptr(k) {
                crate::prof::register(NAMES[k], p as usize, sizes[k]);
            }
        }
        for (k, g) in sh.globals.iter().enumerate() {
            let p = module.get_finalized_function(g.id);
            crate::prof::register(&g.sym.name(), p as usize, global_sizes[k]);
        }
    }
    let deps = sh.globals.iter().map(|g| (g.sym, g.closure.clone())).collect();
    unsafe {
        Some(JitCode {
            finalize: ptr(0).map(|p| std::mem::transmute::<*const u8, FinalizeFn>(p)),
            sample_inf: ptr(1).map(|p| std::mem::transmute::<*const u8, SampleInfFn>(p)),
            sample_fin: ptr(2).map(|p| std::mem::transmute::<*const u8, SampleFinFn>(p)),
            get_cost: ptr(3).map(|p| std::mem::transmute::<*const u8, GetCostFn>(p)),
            module: Some(module),
            _sites: sites,
            _descs: descs,
            deps,
        })
    }
}
