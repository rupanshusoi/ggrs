//! Lisp values.
//!
//! A value is one 64-bit word.  The low bits are a tag:
//!
//! ```text
//!   ......0   fixnum, value = word >> 1 (63 bits, the same range as SBCL)
//!   ...0001   heap object with an `ObjHeader` (boxed numbers, strings, functions, ...)
//!   ...0011   reference-counted cons
//!   ...1011   cons in the nursery of a running search
//!   ...0101   rose node of the stochastic backend
//!   ...0111   symbol (16-byte aligned pointer; NIL is the null pointer)
//!   ...1111   immediate: single-float, character, markers
//! ```
//!
//! [`Val`] owns one reference (it is reference counted through `Clone`/`Drop`).
//! [`Raw`] is the same word without ownership; compiled search code and the
//! primitives it shares with the interpreter traffic in `Raw`.
//!
//! Only heap objects and ordinary conses are reference counted.  The memory a
//! search allocates as it goes (rose nodes and the conses of a nursery) belongs
//! to a copying collector instead; the tag alone tells the two kinds apart, so
//! `Clone` and `Drop` never touch nursery memory.  A nursery cons is two words
//! (car, cdr) and its pointer is biased so that the field offsets are those of
//! an ordinary cons.  See [`crate::stochastic::heap`] for the rules that keep
//! the two worlds apart.

use crate::number::{BigRational, Num};
use crate::symbol::{Symbol, SymbolData};
use num_bigint::BigInt;
use std::any::Any;
use std::cell::{Cell, RefCell, UnsafeCell};
use std::marker::PhantomData;
use std::rc::Rc;

pub type Raw = u64;

pub const TAG_MASK: u64 = 7;
pub const TAG_OBJ: u64 = 1;
pub const TAG_CONS: u64 = 3;
pub const TAG_NODE: u64 = 5;
pub const TAG_SYM: u64 = 7;

pub const NIL: Raw = 7;
pub const IMM_MASK: u64 = 0xFF;
pub const SUBTAG_SINGLE: u64 = 0x0F;
pub const SUBTAG_CHAR: u64 = 0x1F;
/// Marks an unbound variable / unsupplied argument.  Never visible to Lisp code.
pub const UNBOUND: Raw = 0x2F;
/// Returned by raw (search-world) functions when an unwind is pending.
pub const ERR_SENTINEL: Raw = 0x3F;

pub const MOST_POSITIVE_FIXNUM: i64 = (1 << 62) - 1;
pub const MOST_NEGATIVE_FIXNUM: i64 = -(1 << 62);

pub const TAG_YOUNG_CONS: u64 = 0b1011;
/// In the car of a nursery cons that the collector has moved; the cdr holds the new address.
pub const FORWARD_MARK: Raw = 0x4F;

/// Mark bit used by the nursery collector on reference-counted objects it reaches.
pub const FLAG_MARK: u8 = 4;
/// A container (vector, closure, cell, hash table) created while a search was
/// running: it may point to objects in the search nursery.
pub const FLAG_SEARCHBORN: u8 = 8;

#[repr(C)]
pub struct ObjHeader {
    pub rc: u32,
    pub flags: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
pub struct Cons {
    pub hdr: ObjHeader,
    pub car: Raw,
    pub cdr: Raw,
}

#[repr(C)]
pub struct Obj {
    pub hdr: ObjHeader,
    pub payload: Payload,
}

/// Everything that is neither a cons, a node, a symbol nor an immediate.
///
/// The representation is pinned down (`repr(u64)`: an eight-byte tag followed
/// by the fields of the variant) and kept at 40 bytes, because the enodes of
/// the equality-saturation backend are heap objects laid out by hand inside
/// the arenas of their e-graph: see [`crate::eqsat::graph::Enode`].
#[repr(u64)]
pub enum Payload {
    Big(BigInt),
    Ratio(Box<BigRational>),
    Double(f64),
    Str(String),
    Vector(RefCell<Vec<Val>>),
    Closure(crate::interp::Closure),
    Prim(&'static crate::interp::Prim),
    /// A Rust closure callable from Lisp.
    Native(Box<crate::interp::NativeFn>),
    /// A macro expander implemented in Rust (used for the local macros of the rule compilers).
    NativeMacro(crate::walker::NativeMacro),
    Hash(Box<RefCell<crate::hashtable::LHash>>),
    Cond(Box<crate::interp::Condition>),
    /// A mutable box holding a captured variable.
    Cell(UnsafeCell<Val>),
    /// Any other Rust object: e-graphs, random states, ...
    Any(Rc<dyn Any>, &'static str),
    /// An enode.  Such an object is never made by [`Val::new_obj`]: it lives in
    /// the arena of its e-graph, followed by its arguments.
    Enode(crate::eqsat::graph::EnodeCore),
}

const _: () = assert!(std::mem::size_of::<Payload>() == 40 && std::mem::size_of::<Obj>() == 48);

#[repr(transparent)]
pub struct Val(Raw, PhantomData<*mut ()>);

#[inline(always)]
pub fn is_fixnum(r: Raw) -> bool {
    r & 1 == 0
}
#[inline(always)]
pub fn fixnum_value(r: Raw) -> i64 {
    (r as i64) >> 1
}
#[inline(always)]
pub fn make_fixnum(n: i64) -> Raw {
    debug_assert!((MOST_NEGATIVE_FIXNUM..=MOST_POSITIVE_FIXNUM).contains(&n));
    (n << 1) as u64
}
#[inline(always)]
pub fn fits_fixnum(n: i64) -> bool {
    (MOST_NEGATIVE_FIXNUM..=MOST_POSITIVE_FIXNUM).contains(&n)
}
#[inline(always)]
pub fn tag_of(r: Raw) -> u64 {
    r & TAG_MASK
}
#[inline(always)]
pub fn is_cons(r: Raw) -> bool {
    r & TAG_MASK == TAG_CONS
}
#[inline(always)]
pub fn is_obj(r: Raw) -> bool {
    r & TAG_MASK == TAG_OBJ
}
#[inline(always)]
pub fn is_node(r: Raw) -> bool {
    r & TAG_MASK == TAG_NODE
}
#[inline(always)]
pub fn is_symbol(r: Raw) -> bool {
    r & 0xF == TAG_SYM
}
#[inline(always)]
pub fn is_single(r: Raw) -> bool {
    r & IMM_MASK == SUBTAG_SINGLE
}
#[inline(always)]
pub fn single_value(r: Raw) -> f32 {
    f32::from_bits((r >> 32) as u32)
}
#[inline(always)]
pub fn make_single(f: f32) -> Raw {
    ((f.to_bits() as u64) << 32) | SUBTAG_SINGLE
}
#[inline(always)]
pub fn is_char(r: Raw) -> bool {
    r & IMM_MASK == SUBTAG_CHAR
}
#[inline(always)]
pub fn make_char(c: char) -> Raw {
    ((c as u64) << 8) | SUBTAG_CHAR
}
#[inline(always)]
pub fn char_value(r: Raw) -> char {
    char::from_u32((r >> 8) as u32).unwrap_or('\u{fffd}')
}
/// Heap object or ordinary cons: the two kinds of word that are reference counted.
#[inline(always)]
pub fn is_counted_ptr(r: Raw) -> bool {
    r & 0b1101 == 0b0001
}
/// Is `r` a cons in the nursery of a search?
#[inline(always)]
pub fn is_young_cons(r: Raw) -> bool {
    r & 0xF == TAG_YOUNG_CONS
}
#[inline(always)]
pub fn header<'a>(r: Raw) -> &'a mut ObjHeader {
    debug_assert!(is_counted_ptr(r));
    unsafe { &mut *((r & !TAG_MASK) as *mut ObjHeader) }
}
#[inline(always)]
pub fn cons_ptr(r: Raw) -> *mut Cons {
    debug_assert!(is_cons(r));
    (r - TAG_CONS) as *mut Cons
}
#[inline(always)]
pub fn raw_car(r: Raw) -> Raw {
    unsafe { (*cons_ptr(r)).car }
}
#[inline(always)]
pub fn raw_cdr(r: Raw) -> Raw {
    unsafe { (*cons_ptr(r)).cdr }
}
#[inline(always)]
pub fn obj_ref<'a>(r: Raw) -> &'a Obj {
    debug_assert!(is_obj(r));
    unsafe { &*((r - TAG_OBJ) as *const Obj) }
}
#[inline(always)]
pub fn payload<'a>(r: Raw) -> Option<&'a Payload> {
    if is_obj(r) { Some(&obj_ref(r).payload) } else { None }
}
#[inline(always)]
pub fn raw_symbol(r: Raw) -> Symbol {
    debug_assert!(is_symbol(r));
    if r == NIL { Symbol::nil() } else { Symbol::from_ptr((r - TAG_SYM) as *const SymbolData) }
}
#[inline(always)]
pub fn symbol_raw(s: Symbol) -> Raw {
    if s.is_nil() { NIL } else { s.as_ptr() as u64 + TAG_SYM }
}

#[inline(always)]
pub fn raw_inc(r: Raw) {
    if is_counted_ptr(r) {
        header(r).rc += 1;
    }
}

#[inline(always)]
pub fn raw_dec(r: Raw) {
    if is_counted_ptr(r) {
        let h = header(r);
        h.rc -= 1;
        if h.rc == 0 {
            free_object(r);
        }
    }
}

#[cold]
#[inline(never)]
fn free_object(r: Raw) {
    if is_cons(r) {
        // Walk the cdr chain iteratively so that long lists do not overflow the stack.
        let mut cur = r;
        loop {
            let cell = cons_ptr(cur);
            let (car, next) = unsafe { ((*cell).car, (*cell).cdr) };
            release_cons(cell);
            raw_dec(car);
            if is_cons(next) && is_counted_ptr(next) {
                let h = header(next);
                h.rc -= 1;
                if h.rc == 0 {
                    cur = next;
                    continue;
                }
            } else {
                raw_dec(next);
            }
            break;
        }
    } else if let Payload::Enode(_) = obj_ref(r).payload {
        // An enode belongs to its e-graph, which goes away as a whole.
        crate::eqsat::graph::enode_released(r);
    } else {
        unsafe { drop(Box::from_raw((r - TAG_OBJ) as *mut Obj)) };
    }
}

/// Allocate a cons.  Takes ownership of one reference to each field.  While a
/// search is running on this thread the cons goes to the search nursery.
#[inline]
pub fn alloc_cons_owned(car: Raw, cdr: Raw) -> Raw {
    let ctx = crate::stochastic::alloc_ctx();
    if !ctx.is_null() {
        return crate::stochastic::young_cons(ctx, car, cdr);
    }
    if crate::stochastic::may_be_young(car) || crate::stochastic::may_be_young(cdr) {
        // An ordinary cons must not point into a nursery.
        let car = crate::stochastic::export_val(unsafe { Val::from_raw(car) }).into_raw();
        let cdr = crate::stochastic::export_val(unsafe { Val::from_raw(cdr) }).into_raw();
        return alloc_rc_cons(car, cdr);
    }
    alloc_rc_cons(car, cdr)
}

/// Conses that this thread has freed, linked through their `car`, for the
/// next ones it makes: lists come and go all the time in interpreted code, and
/// taking a cell from here is several times cheaper than asking the allocator.
struct ConsPool {
    head: Cell<*mut Cons>,
    len: Cell<usize>,
}

/// How many freed conses a thread keeps (a megabyte of them).
const CONS_POOL_CELLS: usize = 1 << 15;

impl Drop for ConsPool {
    fn drop(&mut self) {
        let mut cell = self.head.replace(std::ptr::null_mut());
        self.len.set(0);
        while !cell.is_null() {
            let next = unsafe { (*cell).car } as *mut Cons;
            drop(unsafe { Box::from_raw(cell) });
            cell = next;
        }
    }
}

thread_local! {
    static CONS_POOL: ConsPool = const { ConsPool { head: Cell::new(std::ptr::null_mut()), len: Cell::new(0) } };
}

/// Give the memory of a cons back.
#[inline]
fn release_cons(cell: *mut Cons) {
    let kept = CONS_POOL.try_with(|pool| {
        let len = pool.len.get();
        if len >= CONS_POOL_CELLS {
            return false;
        }
        unsafe { (*cell).car = pool.head.get() as Raw };
        pool.head.set(cell);
        pool.len.set(len + 1);
        true
    });
    if kept != Ok(true) {
        drop(unsafe { Box::from_raw(cell) });
    }
}

/// Allocate a reference-counted cons whatever the allocation mode.
#[inline]
pub fn alloc_rc_cons(car: Raw, cdr: Raw) -> Raw {
    let cons = Cons { hdr: ObjHeader { rc: 1, flags: 0, _pad: [0; 3] }, car, cdr };
    let pooled = CONS_POOL.try_with(|pool| {
        let cell = pool.head.get();
        if !cell.is_null() {
            pool.head.set(unsafe { (*cell).car } as *mut Cons);
            pool.len.set(pool.len.get() - 1);
        }
        cell
    });
    let cell = match pooled {
        Ok(cell) if !cell.is_null() => {
            unsafe { cell.write(cons) };
            cell
        }
        _ => Box::into_raw(Box::new(cons)),
    };
    cell as u64 + TAG_CONS
}

/// Store `v` into a field of a cons, respecting who owns what: the fields of a
/// nursery cons do not own references, and an ordinary cons must not point into
/// a nursery.
unsafe fn store_cons_field(cons: Raw, field: *mut Raw, v: Val) {
    unsafe {
        if is_young_cons(cons) {
            *field = crate::stochastic::adopt(v);
        } else {
            let v = crate::stochastic::export_val(v);
            let old = *field;
            *field = v.into_raw();
            raw_dec(old);
        }
    }
}

impl Clone for Val {
    #[inline(always)]
    fn clone(&self) -> Val {
        raw_inc(self.0);
        Val(self.0, PhantomData)
    }
}

impl Drop for Val {
    #[inline(always)]
    fn drop(&mut self) {
        raw_dec(self.0);
    }
}

impl PartialEq for Val {
    /// Identity (`eq`).
    fn eq(&self, other: &Val) -> bool {
        self.0 == other.0
    }
}
impl Eq for Val {}
impl std::hash::Hash for Val {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state)
    }
}

impl Default for Val {
    fn default() -> Val {
        Val::NIL
    }
}

impl Val {
    pub const NIL: Val = Val(NIL, PhantomData);

    /// Take ownership of a raw word that already carries a reference.
    #[inline(always)]
    pub unsafe fn from_raw(r: Raw) -> Val {
        Val(r, PhantomData)
    }
    /// Make an owned value out of a borrowed word.
    #[inline(always)]
    pub fn from_borrowed(r: Raw) -> Val {
        raw_inc(r);
        Val(r, PhantomData)
    }
    #[inline(always)]
    pub fn raw(&self) -> Raw {
        self.0
    }
    /// Give up ownership without dropping the reference.
    #[inline(always)]
    pub fn into_raw(self) -> Raw {
        let r = self.0;
        std::mem::forget(self);
        r
    }
    pub fn unbound() -> Val {
        Val(UNBOUND, PhantomData)
    }
    #[inline(always)]
    pub fn is_unbound(&self) -> bool {
        self.0 == UNBOUND
    }

    #[inline(always)]
    pub fn fixnum(n: i64) -> Val {
        Val(make_fixnum(n), PhantomData)
    }
    /// An integer of any size.
    pub fn int(n: i64) -> Val {
        if fits_fixnum(n) { Val::fixnum(n) } else { Val::new_obj(Payload::Big(BigInt::from(n))) }
    }
    pub fn single(f: f32) -> Val {
        Val(make_single(f), PhantomData)
    }
    pub fn double(f: f64) -> Val {
        Val::new_obj(Payload::Double(f))
    }
    pub fn char(c: char) -> Val {
        Val(make_char(c), PhantomData)
    }
    pub fn bool(b: bool) -> Val {
        if b { Val::t() } else { Val::NIL }
    }
    pub fn t() -> Val {
        Val::sym(Symbol::t())
    }
    #[inline(always)]
    pub fn sym(s: Symbol) -> Val {
        Val(symbol_raw(s), PhantomData)
    }
    pub fn intern(name: &str) -> Val {
        Val::sym(Symbol::intern(name))
    }
    pub fn keyword(name: &str) -> Val {
        Val::sym(Symbol::keyword(name))
    }
    pub fn string(s: impl Into<String>) -> Val {
        Val::new_obj(Payload::Str(s.into()))
    }
    pub fn vector(items: Vec<Val>) -> Val {
        Val::new_obj(Payload::Vector(RefCell::new(items)))
    }
    pub fn any<T: Any>(value: Rc<T>, type_name: &'static str) -> Val {
        Val::new_obj(Payload::Any(value, type_name))
    }
    pub fn new_obj(payload: Payload) -> Val {
        let container = matches!(payload, Payload::Vector(_) | Payload::Closure(_) | Payload::Hash(_) | Payload::Cell(_));
        let flags = if container && !crate::stochastic::alloc_ctx().is_null() { FLAG_SEARCHBORN } else { 0 };
        let b = Box::new(Obj { hdr: ObjHeader { rc: 1, flags, _pad: [0; 3] }, payload });
        Val(Box::into_raw(b) as u64 + TAG_OBJ, PhantomData)
    }
    #[inline]
    pub fn cons(car: Val, cdr: Val) -> Val {
        Val(alloc_cons_owned(car.into_raw(), cdr.into_raw()), PhantomData)
    }
    pub fn list(items: &[Val]) -> Val {
        let mut out = Val::NIL;
        for item in items.iter().rev() {
            out = Val::cons(item.clone(), out);
        }
        out
    }
    pub fn list_from<I: IntoIterator<Item = Val>>(items: I) -> Val {
        let mut b = ListBuilder::new();
        for item in items {
            b.push(item);
        }
        b.finish()
    }
    /// `(a b . tail)`
    pub fn list_star(items: &[Val], tail: Val) -> Val {
        let mut out = tail;
        for item in items.iter().rev() {
            out = Val::cons(item.clone(), out);
        }
        out
    }
    pub fn from_num(n: Num) -> Val {
        match n {
            Num::Fix(i) => Val::fixnum(i),
            Num::Big(b) => Val::new_obj(Payload::Big(*b)),
            Num::Ratio(r) => Val::new_obj(Payload::Ratio(r)),
            Num::Single(f) => Val::single(f),
            Num::Double(d) => Val::double(d),
        }
    }

    // ----- predicates and accessors

    #[inline(always)]
    pub fn is_nil(&self) -> bool {
        self.0 == NIL
    }
    #[inline(always)]
    pub fn truthy(&self) -> bool {
        self.0 != NIL
    }
    #[inline(always)]
    pub fn is_fixnum(&self) -> bool {
        is_fixnum(self.0)
    }
    #[inline(always)]
    pub fn as_fixnum(&self) -> Option<i64> {
        if is_fixnum(self.0) { Some(fixnum_value(self.0)) } else { None }
    }
    #[inline(always)]
    pub fn is_cons(&self) -> bool {
        is_cons(self.0)
    }
    pub fn is_list(&self) -> bool {
        self.is_nil() || self.is_cons()
    }
    pub fn is_atom(&self) -> bool {
        !self.is_cons()
    }
    #[inline(always)]
    pub fn is_symbol(&self) -> bool {
        is_symbol(self.0)
    }
    #[inline(always)]
    pub fn as_symbol(&self) -> Option<Symbol> {
        if is_symbol(self.0) { Some(raw_symbol(self.0)) } else { None }
    }
    pub fn is_sym(&self, s: Symbol) -> bool {
        self.0 == symbol_raw(s)
    }
    pub fn is_node(&self) -> bool {
        is_node(self.0)
    }
    pub fn payload(&self) -> Option<&Payload> {
        payload(self.0)
    }
    pub fn as_str(&self) -> Option<&str> {
        match self.payload() {
            Some(Payload::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_single(&self) -> Option<f32> {
        if is_single(self.0) { Some(single_value(self.0)) } else { None }
    }
    pub fn as_char(&self) -> Option<char> {
        if is_char(self.0) { Some(char_value(self.0)) } else { None }
    }
    pub fn as_any<T: Any>(&self) -> Option<Rc<T>> {
        match self.payload() {
            Some(Payload::Any(rc, _)) => rc.clone().downcast::<T>().ok(),
            _ => None,
        }
    }
    pub fn is_number(&self) -> bool {
        raw_is_number(self.0)
    }
    pub fn to_num(&self) -> Option<Num> {
        raw_to_num(self.0)
    }
    pub fn is_function(&self) -> bool {
        matches!(self.payload(), Some(Payload::Closure(_) | Payload::Prim(_) | Payload::Native(_)))
    }

    /// `car`, with `(car nil)` = nil.  Panics on a non-list: check first where the input is untrusted.
    #[inline]
    pub fn car(&self) -> Val {
        if self.is_cons() { Val::from_borrowed(raw_car(self.0)) } else { Val::NIL }
    }
    #[inline]
    pub fn cdr(&self) -> Val {
        if self.is_cons() { Val::from_borrowed(raw_cdr(self.0)) } else { Val::NIL }
    }
    pub fn cadr(&self) -> Val {
        self.cdr().car()
    }
    pub fn cddr(&self) -> Val {
        self.cdr().cdr()
    }
    pub fn caddr(&self) -> Val {
        self.cddr().car()
    }
    pub fn cdddr(&self) -> Val {
        self.cddr().cdr()
    }
    pub fn cadddr(&self) -> Val {
        self.cdddr().car()
    }
    pub fn caar(&self) -> Val {
        self.car().car()
    }
    pub fn nth(&self, n: usize) -> Val {
        let mut cur = self.0;
        for _ in 0..n {
            if !is_cons(cur) {
                return Val::NIL;
            }
            cur = raw_cdr(cur);
        }
        if is_cons(cur) { Val::from_borrowed(raw_car(cur)) } else { Val::NIL }
    }
    pub fn set_car(&self, v: Val) {
        debug_assert!(self.is_cons());
        unsafe { store_cons_field(self.0, &mut (*cons_ptr(self.0)).car, v) }
    }
    pub fn set_cdr(&self, v: Val) {
        debug_assert!(self.is_cons());
        unsafe { store_cons_field(self.0, &mut (*cons_ptr(self.0)).cdr, v) }
    }
    /// Iterate over the elements of a proper (or dotted: the tail is ignored) list.
    pub fn iter(&self) -> ListIter {
        ListIter { cur: self.0 }
    }
    pub fn list_len(&self) -> usize {
        let mut n = 0;
        let mut cur = self.0;
        while is_cons(cur) {
            n += 1;
            cur = raw_cdr(cur);
        }
        n
    }
    pub fn to_vec(&self) -> Vec<Val> {
        self.iter().collect()
    }
    /// True for a proper list (NIL-terminated chain of conses).
    pub fn is_proper_list(&self) -> bool {
        let mut cur = self.0;
        while is_cons(cur) {
            cur = raw_cdr(cur);
        }
        cur == NIL
    }

    pub fn eql(&self, other: &Val) -> bool {
        raw_eql(self.0, other.0)
    }
    pub fn equal(&self, other: &Val) -> bool {
        raw_equal(self.0, other.0)
    }
}

pub fn raw_is_number(r: Raw) -> bool {
    is_fixnum(r)
        || is_single(r)
        || matches!(payload(r), Some(Payload::Big(_) | Payload::Ratio(_) | Payload::Double(_)))
}

pub fn raw_to_num(r: Raw) -> Option<Num> {
    if is_fixnum(r) {
        return Some(Num::Fix(fixnum_value(r)));
    }
    if is_single(r) {
        return Some(Num::Single(single_value(r)));
    }
    match payload(r) {
        Some(Payload::Big(b)) => Some(Num::Big(Box::new(b.clone()))),
        Some(Payload::Ratio(q)) => Some(Num::Ratio(q.clone())),
        Some(Payload::Double(d)) => Some(Num::Double(*d)),
        _ => None,
    }
}

pub fn raw_eql(a: Raw, b: Raw) -> bool {
    if a == b {
        return true;
    }
    if !is_obj(a) || !is_obj(b) {
        return false;
    }
    match (&obj_ref(a).payload, &obj_ref(b).payload) {
        (Payload::Big(x), Payload::Big(y)) => x == y,
        (Payload::Ratio(x), Payload::Ratio(y)) => x == y,
        (Payload::Double(x), Payload::Double(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

pub fn raw_equal(a: Raw, b: Raw) -> bool {
    let (mut a, mut b) = (a, b);
    loop {
        if a == b {
            return true;
        }
        if is_cons(a) && is_cons(b) {
            if !raw_equal(raw_car(a), raw_car(b)) {
                return false;
            }
            a = raw_cdr(a);
            b = raw_cdr(b);
            continue;
        }
        if is_obj(a) && is_obj(b) {
            return match (&obj_ref(a).payload, &obj_ref(b).payload) {
                (Payload::Str(x), Payload::Str(y)) => x == y,
                _ => raw_eql(a, b),
            };
        }
        return false;
    }
}

/// A structural hash consistent with `equal`.
pub fn raw_equal_hash(r: Raw, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    let mut cur = r;
    let mut budget = 64;
    loop {
        if is_cons(cur) && budget > 0 {
            budget -= 1;
            raw_equal_hash(raw_car(cur), h);
            cur = raw_cdr(cur);
            continue;
        }
        break;
    }
    if is_cons(cur) {
        0x5eed_u64.hash(h);
        return;
    }
    match payload(cur) {
        Some(Payload::Str(s)) => s.hash(h),
        Some(Payload::Big(b)) => b.hash(h),
        Some(Payload::Ratio(q)) => q.hash(h),
        Some(Payload::Double(d)) => d.to_bits().hash(h),
        _ => cur.hash(h),
    }
}

pub struct ListIter {
    cur: Raw,
}

impl Iterator for ListIter {
    type Item = Val;
    #[inline]
    fn next(&mut self) -> Option<Val> {
        if is_cons(self.cur) {
            let v = Val::from_borrowed(raw_car(self.cur));
            self.cur = raw_cdr(self.cur);
            Some(v)
        } else {
            None
        }
    }
}

impl ListIter {
    /// What is left of the list (the current tail).
    pub fn rest(&self) -> Val {
        Val::from_borrowed(self.cur)
    }
}

/// Builds a list front to back.
pub struct ListBuilder {
    head: Val,
    tail: Raw,
}

impl Default for ListBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ListBuilder {
    pub fn new() -> ListBuilder {
        ListBuilder { head: Val::NIL, tail: NIL }
    }
    pub fn push(&mut self, v: Val) {
        let cell = Val::cons(v, Val::NIL);
        let raw = cell.raw();
        if self.tail == NIL {
            self.head = cell;
        } else {
            // The previous tail's cdr is NIL, so there is nothing to release.
            unsafe { store_cons_field(self.tail, &mut (*cons_ptr(self.tail)).cdr, cell) };
        }
        self.tail = raw;
    }
    pub fn extend(&mut self, list: &Val) {
        for v in list.iter() {
            self.push(v);
        }
    }
    pub fn is_empty(&self) -> bool {
        self.tail == NIL
    }
    pub fn finish(self) -> Val {
        self.head
    }
    /// Finish with `tail` as the final cdr.
    pub fn finish_with(self, tail: Val) -> Val {
        if self.tail == NIL {
            tail
        } else {
            unsafe { store_cons_field(self.tail, &mut (*cons_ptr(self.tail)).cdr, tail) };
            self.head
        }
    }
}

impl std::fmt::Debug for Val {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", crate::printer::prin1_to_string(self))
    }
}

impl std::fmt::Display for Val {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", crate::printer::princ_to_string(self))
    }
}

/// View a slice of owned values as raw words.
#[inline(always)]
pub fn as_raws(vals: &[Val]) -> &[Raw] {
    unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const Raw, vals.len()) }
}

/// Convenience: build a list from heterogeneous items that convert to values.
#[macro_export]
macro_rules! list {
    () => { $crate::value::Val::NIL };
    ($($x:expr),+ $(,)?) => { $crate::value::Val::list(&[$($crate::value::Val::from($x)),+]) };
}

impl From<&Val> for Val {
    fn from(v: &Val) -> Val {
        v.clone()
    }
}
impl From<Symbol> for Val {
    fn from(s: Symbol) -> Val {
        Val::sym(s)
    }
}
impl From<i64> for Val {
    fn from(n: i64) -> Val {
        Val::int(n)
    }
}
impl From<i32> for Val {
    fn from(n: i32) -> Val {
        Val::fixnum(n as i64)
    }
}
impl From<usize> for Val {
    fn from(n: usize) -> Val {
        Val::int(n as i64)
    }
}
impl From<bool> for Val {
    fn from(b: bool) -> Val {
        Val::bool(b)
    }
}
impl From<&str> for Val {
    /// Interns a symbol (not a string): `list![“progn”, x]` reads like the Lisp it builds.
    fn from(s: &str) -> Val {
        Val::intern(s)
    }
}

