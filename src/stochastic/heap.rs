//! Memory for a running search.
//!
//! The original leans on SBCL's allocator: a proposal builds a handful of
//! short-lived vectors and conses by bumping a pointer, and a generational
//! collector reclaims them.  This module gives a search the same thing.
//!
//! * **The nursery.**  Rose nodes and conses made while a search runs are
//!   bump-allocated in the search's nursery.  They are not reference counted
//!   and their fields do not own references.
//! * **The collector** copies what is reachable from the current node into a
//!   fresh nursery.  It only runs between proposals, when no code holds
//!   pointers into the nursery, so nothing ever moves under running code.  A
//!   proposal that outgrows the nursery simply gets another chunk.
//! * **The registry** keeps reference-counted objects (bignums, strings,
//!   closures, ...) alive while nursery memory points at them.  The collector
//!   drops the entries it cannot reach.
//! * **Old nodes.**  The nodes of the initial term are copied out of the
//!   nursery once ("tenured"): every restart begins from them.
//! * **Leaving the search.**  Whatever is stored where it outlives a proposal
//!   — a global variable, a property list, an object that existed before the
//!   search — is *exported* first: nursery conses become ordinary conses and
//!   nodes are copied to memory that is never freed.  Containers created during
//!   the search ([`FLAG_SEARCHBORN`]) may point into the nursery; the collector
//!   traces through them, and exporting one exports its contents.

use super::{AddressMap, SearchCtx};
use super::node::*;
use crate::value::*;
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::Cell;

const MIN_CHUNK: usize = 256 << 10;
const MAX_CHUNK: usize = 64 << 20;

pub struct Chunk {
    ptr: *mut u8,
    size: usize,
}

/// Chunks that searches of this thread have given back, for the next search.
/// Memory that comes fresh from the system costs a call into it and a page
/// fault for every page touched, which is most of what a short search takes.
struct Pool {
    chunks: Vec<(*mut u8, usize)>,
    bytes: usize,
}

/// Only chunks up to this size are kept,
const POOLED_CHUNK: usize = 1 << 20;
/// and no more than this much in all.
const POOL_BYTES: usize = 8 << 20;

impl Drop for Pool {
    fn drop(&mut self) {
        for &(ptr, size) in &self.chunks {
            unsafe { dealloc(ptr, Layout::from_size_align(size, 4096).unwrap()) }
        }
    }
}

thread_local! {
    static POOL: std::cell::RefCell<Pool> = const { std::cell::RefCell::new(Pool { chunks: Vec::new(), bytes: 0 }) };
}

impl Chunk {
    pub fn new(size: usize) -> Chunk {
        let size = (size + 4095) & !4095;
        if size <= POOLED_CHUNK {
            let pooled = POOL.try_with(|pool| {
                let mut pool = pool.borrow_mut();
                let i = pool.chunks.iter().rposition(|c| c.1 == size)?;
                pool.bytes -= size;
                Some(pool.chunks.swap_remove(i).0)
            });
            if let Ok(Some(ptr)) = pooled {
                return Chunk { ptr, size };
            }
        }
        let layout = Layout::from_size_align(size, 4096).unwrap();
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        Chunk { ptr, size }
    }
    #[inline(always)]
    pub fn start(&self) -> usize {
        self.ptr as usize
    }
    #[inline(always)]
    pub fn end(&self) -> usize {
        self.ptr as usize + self.size
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        if self.size <= POOLED_CHUNK {
            let kept = POOL.try_with(|pool| {
                let mut pool = pool.borrow_mut();
                let keep = pool.bytes + self.size <= POOL_BYTES;
                if keep {
                    pool.chunks.push((self.ptr, self.size));
                    pool.bytes += self.size;
                }
                keep
            });
            if kept == Ok(true) {
                return;
            }
        }
        unsafe { dealloc(self.ptr, Layout::from_size_align(self.size, 4096).unwrap()) }
    }
}

pub struct Heap {
    /// The nursery; the last chunk is the one being filled.
    chunks: Vec<Chunk>,
    spare: Option<Chunk>,
    chunk_size: usize,
    /// Collect when less than this is left at a safepoint.
    margin: usize,
    /// One reference for every counted object that nursery memory points at.
    pub registry: Vec<Val>,
    registry_limit: usize,
    old_chunks: Vec<Chunk>,
    old_free: usize,
    old_limit: usize,
    /// References held on behalf of the old nodes.
    pub old_registry: Vec<Val>,
    work: Vec<Raw>,
    marked: Vec<Raw>,
    rehash: Vec<Raw>,
    pub collections: u64,
}

impl Heap {
    pub fn new() -> Heap {
        Heap {
            chunks: Vec::new(),
            spare: None,
            chunk_size: MIN_CHUNK,
            margin: MIN_CHUNK / 8,
            registry: Vec::new(),
            registry_limit: 1 << 16,
            old_chunks: Vec::new(),
            old_free: 0,
            old_limit: 0,
            old_registry: Vec::new(),
            work: Vec::new(),
            marked: Vec::new(),
            rehash: Vec::new(),
            collections: 0,
        }
    }
}

impl Default for Heap {
    fn default() -> Heap {
        Heap::new()
    }
}

thread_local! {
    static CUR_CTX: Cell<*mut SearchCtx> = const { Cell::new(std::ptr::null_mut()) };
    static ALLOC_CTX: Cell<*mut SearchCtx> = const { Cell::new(std::ptr::null_mut()) };
}

/// The search whose nursery receives new conses on this thread, if any.
#[inline(always)]
pub fn alloc_ctx() -> *mut SearchCtx {
    ALLOC_CTX.with(|c| c.get())
}

/// The search running on this thread, if any.
#[inline(always)]
pub fn cur_ctx() -> *mut SearchCtx {
    CUR_CTX.with(|c| c.get())
}

/// Makes a search the current one of its thread for as long as the guard lives.
pub struct Activation {
    prev_cur: *mut SearchCtx,
    prev_alloc: *mut SearchCtx,
    interp: *mut crate::interp::Interp,
    prev_interp_search: *mut SearchCtx,
}

impl Activation {
    pub fn enter(ctx: *mut SearchCtx, interp: &mut crate::interp::Interp) -> Activation {
        let prev_cur = CUR_CTX.with(|c| c.replace(ctx));
        let prev_alloc = ALLOC_CTX.with(|c| c.replace(ctx));
        let prev_interp_search = std::mem::replace(&mut interp.search, ctx);
        Activation { prev_cur, prev_alloc, interp, prev_interp_search }
    }
}

impl Drop for Activation {
    fn drop(&mut self) {
        CUR_CTX.with(|c| c.set(self.prev_cur));
        ALLOC_CTX.with(|c| c.set(self.prev_alloc));
        unsafe { (*self.interp).search = self.prev_interp_search };
    }
}

/// While this guard lives, conses are allocated outside the nursery.  Code that
/// keeps values in long-lived Rust structures (the walker, the rule-set cache,
/// result terms) runs under it.
pub struct OutsideAlloc(*mut SearchCtx);

impl OutsideAlloc {
    pub fn enter() -> OutsideAlloc {
        OutsideAlloc(ALLOC_CTX.with(|c| c.replace(std::ptr::null_mut())))
    }
}

impl Drop for OutsideAlloc {
    fn drop(&mut self) {
        ALLOC_CTX.with(|c| c.set(self.0));
    }
}

pub fn with_outside_alloc<R>(f: impl FnOnce() -> R) -> R {
    let _g = OutsideAlloc::enter();
    f()
}

/// Could `r` point into a search nursery (directly, or through a container made during a search)?
#[inline(always)]
pub fn may_be_young(r: Raw) -> bool {
    match r & 0xF {
        TAG_YOUNG_CONS => true,
        0b0101 => unsafe { *node_ptr(r) & NODE_PERMANENT == 0 },
        0b0001 => header(r).flags & FLAG_SEARCHBORN != 0,
        _ => false,
    }
}

/// Hand a value over to nursery memory, which does not own references: counted
/// objects go to the registry of the running search.
#[inline]
pub fn adopt(v: Val) -> Raw {
    let r = v.raw();
    if is_counted_ptr(r) {
        let ctx = cur_ctx();
        if !ctx.is_null() {
            unsafe { (*ctx).heap.registry.push(v) };
            return r;
        }
    }
    // Nothing to count, or no search to hold the reference (it is then leaked).
    std::mem::forget(v);
    r
}

/// Allocate a cons in the nursery of `ctx`.  Takes over one reference to each field.
#[inline]
pub fn young_cons(ctx: *mut SearchCtx, car: Raw, cdr: Raw) -> Raw {
    unsafe {
        let c = &mut *ctx;
        if is_counted_ptr(car) {
            c.heap.registry.push(Val::from_raw(car));
        }
        if is_counted_ptr(cdr) {
            c.heap.registry.push(Val::from_raw(cdr));
        }
        let p = c.alloc(16) as *mut Raw;
        *p = car;
        *p.add(1) = cdr;
        // Biased so that car and cdr sit at the offsets of an ordinary cons.
        p as u64 - 8 + TAG_CONS
    }
}

/// The value to store into `target` (NIL: a global place): a place that
/// outlives the proposal gets an exported value.
#[inline]
pub fn barrier(target: Raw, v: Val) -> Val {
    if !may_be_young(v.raw()) {
        return v;
    }
    if is_obj(target) && header(target).flags & FLAG_SEARCHBORN != 0 {
        return v;
    }
    export_slow(v)
}

/// A version of `v` that does not depend on any nursery.
#[inline]
pub fn export_val(v: Val) -> Val {
    if !may_be_young(v.raw()) {
        return v;
    }
    export_slow(v)
}

#[cold]
#[inline(never)]
fn export_slow(v: Val) -> Val {
    let mut e = Exporter { ctx: cur_ctx(), dest: Dest::Permanent, memo: AddressMap::default() };
    e.exp(v.raw())
}

#[derive(PartialEq, Clone, Copy)]
enum Dest {
    /// The old space of the running search.
    Old,
    /// Memory that outlives every search.
    Permanent,
}

struct Exporter {
    ctx: *mut SearchCtx,
    dest: Dest,
    memo: AddressMap<Raw>,
}

impl Exporter {
    /// The exported counterpart of `r`, as an owned value.
    fn exp(&mut self, r: Raw) -> Val {
        if is_young_cons(r) {
            return self.exp_cons(r);
        }
        if is_node(r) {
            return unsafe { Val::from_raw(self.exp_node(r)) };
        }
        if is_obj(r) {
            let h = header(r);
            if h.flags & FLAG_SEARCHBORN != 0 {
                // Cleared first, so that a cyclic structure is visited once.
                h.flags &= !FLAG_SEARCHBORN;
                self.clean(r);
            }
        }
        Val::from_borrowed(r)
    }

    fn exp_cons(&mut self, r: Raw) -> Val {
        if let Some(&done) = self.memo.get(&r) {
            return Val::from_borrowed(done);
        }
        let head = alloc_rc_cons(NIL, NIL);
        self.memo.insert(r, head);
        let (mut src, mut dst) = (r, head);
        loop {
            let car = self.exp(raw_car(src));
            unsafe { (*cons_ptr(dst)).car = car.into_raw() };
            let next = raw_cdr(src);
            if is_young_cons(next) && !self.memo.contains_key(&next) {
                let cell = alloc_rc_cons(NIL, NIL);
                self.memo.insert(next, cell);
                unsafe { (*cons_ptr(dst)).cdr = cell };
                src = next;
                dst = cell;
            } else {
                let cdr = self.exp(next);
                unsafe { (*cons_ptr(dst)).cdr = cdr.into_raw() };
                break;
            }
        }
        unsafe { Val::from_raw(head) }
    }

    fn exp_node(&mut self, r: Raw) -> Raw {
        unsafe {
            let p = node_ptr(r);
            let w0 = *p;
            if w0 & NODE_PERMANENT != 0 || (self.dest == Dest::Old && w0 & NODE_OLD != 0) {
                return r;
            }
            if let Some(&done) = self.memo.get(&r) {
                return done;
            }
            let len = w0 as u32 as usize;
            let bytes = node_bytes(len);
            let q = match self.dest {
                Dest::Old => (*self.ctx).old_alloc(bytes),
                Dest::Permanent => permanent_alloc(bytes),
            } as *mut u64;
            let flags = if self.dest == Dest::Old { NODE_OLD } else { NODE_OLD | NODE_PERMANENT };
            *q = len as u64 | flags;
            *q.add(1) = *p.add(1);
            *q.add(2) = *p.add(2);
            let new = q as u64 + TAG_NODE;
            self.memo.insert(r, new);
            for j in 2..len {
                let v = self.exp(*p.add(j + 1));
                *q.add(j + 1) = self.keep(v);
            }
            new
        }
    }

    /// Give the reference `v` carries to whoever owns the destination.
    fn keep(&mut self, v: Val) -> Raw {
        let r = v.raw();
        if is_counted_ptr(r) && self.dest == Dest::Old {
            unsafe { (*self.ctx).heap.old_registry.push(v) };
        } else {
            std::mem::forget(v);
        }
        r
    }

    /// Export the contents of a container in place.  The container stops being
    /// the search's business, so what it holds must outlive the search.
    fn clean(&mut self, r: Raw) {
        if self.dest != Dest::Permanent {
            let dest = std::mem::replace(&mut self.dest, Dest::Permanent);
            let memo = std::mem::take(&mut self.memo);
            self.clean(r);
            self.dest = dest;
            self.memo = memo;
            return;
        }
        fn each(e: &mut Exporter, items: &mut [Val]) {
            for x in items.iter_mut() {
                if may_be_young(x.raw()) {
                    let old = std::mem::take(x);
                    *x = e.exp(old.raw());
                }
            }
        }
        match &obj_ref(r).payload {
            Payload::Vector(items) => each(self, unsafe { &mut *items.as_ptr() }),
            Payload::Closure(c) => {
                let caps = unsafe { std::slice::from_raw_parts_mut(c.caps.as_ptr() as *mut Val, c.caps.len()) };
                each(self, caps)
            }
            Payload::Cell(c) => each(self, std::slice::from_mut(unsafe { &mut *c.get() })),
            Payload::Hash(h) => unsafe { &mut *h.as_ptr() }.rehash_with(|v| self.exp(v.raw())),
            _ => {}
        }
    }
}

fn permanent_alloc(bytes: usize) -> usize {
    let layout = Layout::from_size_align(bytes, 16).unwrap();
    let p = unsafe { alloc(layout) };
    if p.is_null() {
        handle_alloc_error(layout);
    }
    p as usize
}

impl SearchCtx {
    pub(super) fn init_heap(&mut self) {
        let c = Chunk::new(self.heap.chunk_size);
        self.free = c.start();
        self.limit = c.end();
        self.heap.chunks.push(c);
    }

    /// Allocate `bytes` (a multiple of 16) in the nursery.
    #[inline(always)]
    pub fn alloc(&mut self, bytes: usize) -> usize {
        let p = self.free;
        let new = p + bytes;
        if new > self.limit {
            return self.alloc_slow(bytes);
        }
        self.free = new;
        p
    }

    #[cold]
    #[inline(never)]
    pub fn alloc_slow(&mut self, bytes: usize) -> usize {
        let c = Chunk::new(self.heap.chunk_size.max(bytes * 2));
        let p = c.start();
        self.free = p + bytes;
        self.limit = c.end();
        self.heap.chunks.push(c);
        p
    }

    fn old_alloc(&mut self, bytes: usize) -> usize {
        if self.heap.old_free + bytes > self.heap.old_limit {
            let c = Chunk::new((64 << 10).max(bytes * 2));
            self.heap.old_free = c.start();
            self.heap.old_limit = c.end();
            self.heap.old_chunks.push(c);
        }
        let p = self.heap.old_free;
        self.heap.old_free += bytes;
        p
    }

    /// Move the graph of `root` out of the nursery for the rest of the search.
    pub fn tenure(&mut self, root: Raw) -> Raw {
        let mut e = Exporter { ctx: self, dest: Dest::Old, memo: AddressMap::default() };
        let v = e.exp(root);
        e.keep(v)
    }

    /// Forget everything in the nursery.
    pub fn reset_nursery(&mut self) {
        self.heap.registry.clear();
        self.heap.chunks.truncate(1);
        let c = &self.heap.chunks[0];
        self.free = c.start();
        self.limit = c.end();
    }

    /// Should the collector run at this safepoint?
    #[inline(always)]
    pub fn needs_gc(&self) -> bool {
        self.limit - self.free < self.heap.margin
            || self.heap.chunks.len() > 1
            || self.heap.registry.len() >= self.heap.registry_limit
    }

    /// Copy what `root` reaches into a fresh nursery and drop the rest.
    #[inline(never)]
    pub fn collect(&mut self, root: &mut Raw) {
        let from = std::mem::take(&mut self.heap.chunks);
        let outgrown = from.len() > 1;
        let want = self.heap.chunk_size;
        let to = match self.heap.spare.take() {
            Some(c) if c.size == want => c,
            _ => Chunk::new(want),
        };
        self.free = to.start();
        self.limit = to.end();
        self.heap.chunks.push(to);

        *root = self.copy(*root);
        while let Some(obj) = self.heap.work.pop() {
            self.scan(obj);
        }
        for r in std::mem::take(&mut self.heap.rehash) {
            if let Some(Payload::Hash(h)) = payload(r) {
                unsafe { &mut *h.as_ptr() }.rebuild_index();
            }
        }

        // Keep one registry entry for each counted object that is still reachable.
        let registry = std::mem::take(&mut self.heap.registry);
        let mut kept = Vec::with_capacity(registry.len().min(1024));
        for v in registry {
            let h = header(v.raw());
            if h.flags & FLAG_MARK != 0 {
                h.flags &= !FLAG_MARK;
                kept.push(v);
            }
        }
        self.heap.registry = kept;
        for r in self.heap.marked.drain(..) {
            header(r).flags &= !FLAG_MARK;
        }
        self.heap.registry_limit = (self.heap.registry.len() * 2).max(1 << 16);

        // Size the next nursery from what survived.
        let n = self.heap.chunks.len();
        let live = self.heap.chunks[..n - 1].iter().map(|c| c.size).sum::<usize>() + (self.free - self.heap.chunks[n - 1].start());
        let target = ((live * 32).clamp(MIN_CHUNK, MAX_CHUNK).max(live * 4) + 4095) & !4095;
        self.heap.chunk_size = target;
        if outgrown {
            self.heap.margin *= 2;
        }
        self.heap.margin = self.heap.margin.clamp(target / 16, target / 2);
        self.heap.spare = from.into_iter().find(|c| c.size == target);
        self.heap.collections += 1;
    }

    fn copy(&mut self, r: Raw) -> Raw {
        unsafe {
            match r & 0xF {
                TAG_YOUNG_CONS => {
                    let a = (r + 8 - TAG_CONS) as *mut Raw;
                    if *a == FORWARD_MARK {
                        return *a.add(1);
                    }
                    let p = self.alloc(16) as *mut Raw;
                    *p = *a;
                    *p.add(1) = *a.add(1);
                    let new = p as u64 - 8 + TAG_CONS;
                    *a = FORWARD_MARK;
                    *a.add(1) = new;
                    self.heap.work.push(new);
                    new
                }
                0b0101 => {
                    let p = node_ptr(r);
                    let w0 = *p;
                    if w0 & NODE_OLD != 0 {
                        return r;
                    }
                    if w0 & NODE_FORWARDED != 0 {
                        return *p.add(1);
                    }
                    let len = w0 as u32 as usize;
                    let q = self.alloc(node_bytes(len)) as *mut u64;
                    std::ptr::copy_nonoverlapping(p, q, len + 1);
                    let new = q as u64 + TAG_NODE;
                    *p = w0 | NODE_FORWARDED;
                    *p.add(1) = new;
                    self.heap.work.push(new);
                    new
                }
                0b0001 | 0b0011 => {
                    let h = header(r);
                    if h.flags & FLAG_MARK == 0 {
                        h.flags |= FLAG_MARK;
                        self.heap.marked.push(r);
                        if is_obj(r) && h.flags & FLAG_SEARCHBORN != 0 {
                            self.heap.work.push(r);
                        }
                    }
                    r
                }
                _ => r,
            }
        }
    }

    /// Update the fields of an object the collector has reached.
    fn scan(&mut self, r: Raw) {
        unsafe {
            if is_young_cons(r) {
                let a = (r + 8 - TAG_CONS) as *mut Raw;
                *a = self.copy(*a);
                *a.add(1) = self.copy(*a.add(1));
            } else if is_node(r) {
                let p = node_ptr(r);
                let len = *p as u32 as usize;
                for j in 2..len {
                    *p.add(j + 1) = self.copy(*p.add(j + 1));
                }
            } else {
                // A container made during the search.  Only words that are not
                // reference counted can change, so they are rewritten in place.
                let mut each = |items: &mut [Val]| {
                    for x in items.iter_mut() {
                        let old = x.raw();
                        let new = self.copy(old);
                        if new != old {
                            std::ptr::write(x as *mut Val as *mut Raw, new);
                        }
                    }
                };
                match &obj_ref(r).payload {
                    Payload::Vector(items) => each(&mut *items.as_ptr()),
                    Payload::Closure(c) => each(std::slice::from_raw_parts_mut(c.caps.as_ptr() as *mut Val, c.caps.len())),
                    Payload::Cell(c) => each(std::slice::from_mut(&mut *c.get())),
                    Payload::Hash(h) => {
                        (*h.as_ptr()).update_words(|w| self.copy(w));
                        self.heap.rehash.push(r);
                    }
                    _ => {}
                }
            }
        }
    }
}
