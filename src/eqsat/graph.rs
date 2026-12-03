//! The e-graph: enodes, eclasses, the hash cons, union-find and rebuilding.
//!
//! This follows `eqsat/egraph.lisp` of the original operation for operation,
//! because the order in which things are stored is observable: it decides the
//! order in which rules meet their matches, which node a tie in extraction
//! picks, and what `list-enodes` returns.  What differs is where the data
//! lives.  The original's enodes and eclass records are Lisp vectors linked by
//! Lisp lists; here they are records in arenas owned by the e-graph:
//!
//! * an enode is a heap object like any other for the rest of the system (a
//!   [`Payload::Enode`]), laid out by hand so that its arguments follow it;
//! * the node and parent lists of an eclass are singly linked cells, with the
//!   same sharing and destructive updates as the conses of the original;
//! * the indexes that matching reads (`fsym-index` of an eclass and of the
//!   e-graph) are arrays built by `egraph-rebuild`, in the order in which the
//!   original's nested `dolist`s would visit them.
//!
//! Nothing in an arena is freed before the e-graph itself.  An enode that a
//! Lisp value still refers to keeps the whole e-graph alive, as it does under
//! the garbage collector of the original: the reference count of an enode
//! counts the references from outside plus one for the e-graph, and an e-graph
//! whose handle is gone lives on until the last such reference is dropped.

use super::analysis::AnalysisInfo;
use crate::interp::{Interp, LResult};
use crate::symbol::syms;
use crate::value::*;
use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::rc::Rc;

/// The canonical flag: cleared when an argument of the node stops being representative.
pub const CANON: u64 = 1;
/// Used by `egraph-rebuild` to visit each eclass once.
pub const SEEN: u64 = 2;
const HASH_SHIFT: u32 = 2;
const NARGS_SHIFT: u32 = 34;
pub const MAX_ARGS: usize = (1 << 30) - 1;
/// The discriminant of [`Payload::Enode`].
pub const ENODE_TAG: u64 = 13;
const ENODE_BYTES: usize = 48;
const INFO_BYTES: usize = 40;

/// The part of an enode that is the payload of its heap object.
#[repr(C)]
pub struct EnodeCore {
    /// Union-find parent; null for a representative.
    pub parent: *mut Enode,
    /// The eclass record, for a representative (and for one merged away since the last rebuild).
    pub info: *mut ClassInfo,
    /// Flags, the hash code and the number of arguments.
    pub meta: u64,
    /// The function symbol (any Lisp object); an owned reference.
    pub fsym: Raw,
}

/// An enode as it lies in memory: an [`Obj`] whose payload is [`Payload::Enode`],
/// followed by the argument enodes.
#[repr(C)]
pub struct Enode {
    pub hdr: ObjHeader,
    tag: u64,
    pub core: EnodeCore,
}

const _: () = assert!(std::mem::size_of::<Enode>() == ENODE_BYTES && std::mem::size_of::<Obj>() == ENODE_BYTES);

#[repr(C)]
pub struct ClassInfo {
    pub n_parents: u64,
    pub parents: *mut Link,
    pub nodes: *mut Link,
    /// The nodes of the class by function symbol, as of the last rebuild.
    pub index: *const IndexEntry,
    pub index_len: usize,
    // The analysis data (owned references) follow.
}

#[repr(C)]
pub struct Link {
    pub node: *mut Enode,
    pub next: *mut Link,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IndexEntry {
    pub fsym: Raw,
    pub nodes: *const *mut Enode,
    pub len: usize,
}

/// A run of nodes with one function symbol inside one eclass.
#[derive(Clone, Copy)]
pub struct Segment {
    pub nodes: *const *mut Enode,
    pub len: usize,
}

impl Enode {
    #[inline(always)]
    pub unsafe fn nargs(this: *const Enode) -> usize {
        unsafe { ((*this).core.meta >> NARGS_SHIFT) as usize }
    }
    #[inline(always)]
    pub unsafe fn hash(this: *const Enode) -> u32 {
        unsafe { ((*this).core.meta >> HASH_SHIFT) as u32 }
    }
    #[inline(always)]
    pub unsafe fn args(this: *const Enode) -> *mut *mut Enode {
        unsafe { (this as *mut u8).add(ENODE_BYTES) as *mut *mut Enode }
    }
    #[inline(always)]
    pub unsafe fn arg(this: *const Enode, i: usize) -> *mut Enode {
        unsafe { *Self::args(this).add(i) }
    }
    #[inline(always)]
    pub unsafe fn arg_slice<'a>(this: *const Enode) -> &'a [*mut Enode] {
        unsafe { std::slice::from_raw_parts(Self::args(this), Self::nargs(this)) }
    }
    #[inline(always)]
    pub unsafe fn fsym(this: *const Enode) -> Raw {
        unsafe { (*this).core.fsym }
    }
    #[inline(always)]
    pub unsafe fn canonical(this: *const Enode) -> bool {
        unsafe { (*this).core.meta & CANON != 0 }
    }
    /// The enode as a Lisp word (without a reference of its own).
    #[inline(always)]
    pub fn raw(this: *const Enode) -> Raw {
        this as u64 + TAG_OBJ
    }
    /// The enode as a Lisp value.
    #[inline(always)]
    pub unsafe fn val(this: *const Enode) -> Val {
        unsafe {
            let h = &mut (*(this as *mut Enode)).hdr;
            if h.rc == 0 {
                // An e-graph that has lost its handle gains a reference from outside.
                (*graph_of(this)).external += 1;
            }
            h.rc += 1;
            Val::from_raw(Self::raw(this))
        }
    }
    /// The number of the e-graph the enode belongs to.
    #[inline(always)]
    pub fn gid(this: *const Enode) -> u32 {
        let p = unsafe { (*this).hdr._pad };
        u32::from_le_bytes([p[0], p[1], p[2], 0])
    }
}

#[inline(always)]
fn enode_size(nargs: usize) -> usize {
    (ENODE_BYTES + 8 * nargs + 15) & !15
}

/// Is this word an enode?
#[inline(always)]
pub fn is_enode(r: Raw) -> bool {
    is_obj(r) && unsafe { *((r - TAG_OBJ + 8) as *const u64) } == ENODE_TAG
}

#[inline(always)]
pub fn enode_ptr(r: Raw) -> Option<*mut Enode> {
    if is_enode(r) { Some((r - TAG_OBJ) as *mut Enode) } else { None }
}

impl ClassInfo {
    #[inline(always)]
    pub unsafe fn data(this: *const ClassInfo) -> *mut Raw {
        unsafe { (this as *mut u8).add(INFO_BYTES) as *mut Raw }
    }
}

// ----- arenas

/// In place of the tag of an enode: the rest of the cache line is unused.
const PAD_TAG: u64 = u64::MAX;

struct Chunk {
    base: *mut u8,
    size: usize,
    used: usize,
}

/// Bump allocation in chunks that are only freed together.
pub struct Arena {
    chunks: Vec<Chunk>,
    /// Index of the chunk being filled.
    active: usize,
    cur: usize,
    end: usize,
    next_size: usize,
}

impl Arena {
    pub fn new(first: usize) -> Arena {
        Arena { chunks: Vec::new(), active: 0, cur: 0, end: 0, next_size: first }
    }

    /// `bytes` must be a multiple of 16.
    #[inline(always)]
    pub fn alloc(&mut self, bytes: usize) -> *mut u8 {
        let p = self.cur;
        let n = p + bytes;
        if n <= self.end && p != 0 {
            self.cur = n;
            p as *mut u8
        } else {
            self.grow(bytes)
        }
    }

    /// Like `alloc`, for an object that should not straddle two cache lines:
    /// one of at most 64 bytes starts a new line if it does not fit in the
    /// current one.  The words skipped are marked with [`PAD_TAG`].
    #[inline(always)]
    pub fn alloc_in_line(&mut self, bytes: usize) -> *mut u8 {
        let p = self.cur;
        let off = p & 63;
        if off + bytes > 64 && bytes <= 64 && p != 0 && p + 64 - off + bytes <= self.end {
            unsafe { *((p + 8) as *mut u64) = PAD_TAG };
            self.cur = p + 64 - off;
        }
        self.alloc(bytes)
    }

    fn seal(&mut self) {
        if let Some(c) = self.chunks.get_mut(self.active)
            && self.cur != 0
        {
            c.used = self.cur - c.base as usize;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, bytes: usize) -> *mut u8 {
        self.seal();
        // A chunk kept from before a reset?
        while self.cur != 0 && self.active + 1 < self.chunks.len() {
            self.active += 1;
            let c = &mut self.chunks[self.active];
            if c.size >= bytes {
                self.cur = c.base as usize + bytes;
                self.end = c.base as usize + c.size;
                return c.base;
            }
            c.used = 0;
        }
        if self.cur == 0 && !self.chunks.is_empty() {
            let c = &self.chunks[0];
            if c.size >= bytes {
                self.active = 0;
                self.cur = c.base as usize + bytes;
                self.end = c.base as usize + c.size;
                return c.base;
            }
        }
        let size = self.next_size.max(bytes).next_multiple_of(4096);
        self.next_size = (self.next_size * 2).min(8 << 20);
        let base = unsafe { alloc(Layout::from_size_align(size, 64).unwrap()) };
        if base.is_null() {
            std::alloc::handle_alloc_error(Layout::from_size_align(size, 64).unwrap());
        }
        self.chunks.push(Chunk { base, size, used: 0 });
        self.active = self.chunks.len() - 1;
        self.cur = base as usize + bytes;
        self.end = base as usize + size;
        base
    }

    /// Forget everything allocated, keeping the memory for reuse.
    pub fn reset(&mut self) {
        for c in &mut self.chunks {
            c.used = 0;
        }
        self.active = 0;
        self.cur = 0;
        self.end = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// The filled part of every chunk, in allocation order.
    fn filled(&mut self) -> Vec<(usize, usize)> {
        self.seal();
        self.chunks.iter().filter(|c| c.used > 0).map(|c| (c.base as usize, c.used)).collect()
    }

    pub fn bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.size).sum()
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        for c in &self.chunks {
            unsafe { dealloc(c.base, Layout::from_size_align(c.size, 64).unwrap()) };
        }
    }
}

// ----- hashing function symbols

/// A hash consistent with `eql`.
#[inline(always)]
pub fn fsym_hash(f: Raw) -> u64 {
    if !is_obj(f) {
        return f.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fsym_hash_slow(f)
}

#[cold]
fn fsym_hash_slow(f: Raw) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match &obj_ref(f).payload {
        Payload::Big(b) => b.hash(&mut h),
        Payload::Ratio(q) => q.hash(&mut h),
        Payload::Double(d) => d.to_bits().hash(&mut h),
        _ => return f.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    }
    h.finish()
}

#[inline(always)]
pub fn fsym_eql(a: Raw, b: Raw) -> bool {
    a == b || (is_obj(a) && is_obj(b) && raw_eql(a, b))
}

#[derive(Clone, Copy)]
pub struct FsymKey(pub Raw);

impl PartialEq for FsymKey {
    fn eq(&self, o: &FsymKey) -> bool {
        fsym_eql(self.0, o.0)
    }
}
impl Eq for FsymKey {}
impl Hash for FsymKey {
    fn hash<H: Hasher>(&self, h: &mut H) {
        h.write_u64(fsym_hash(self.0))
    }
}

/// The hash of an [`FsymKey`] is already mixed.
#[derive(Default)]
pub struct PassHasher(u64);

impl Hasher for PassHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0.rotate_left(8)) ^ *b as u64;
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

pub type FsymMap = HashMap<FsymKey, Vec<Segment>, BuildHasherDefault<PassHasher>>;

#[inline(always)]
pub fn term_hash(fsym: Raw, args: &[*mut Enode]) -> u32 {
    let mut h = fsym_hash(fsym);
    for a in args {
        h = (h.rotate_left(5) ^ (*a as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    (h >> 32) as u32
}

// ----- the e-graph

pub struct Graph {
    pub id: u32,
    /// False once the Lisp object for the e-graph is gone.
    handle_alive: bool,
    destroying: bool,
    /// Without a handle: the number of enodes still referenced from outside.
    external: usize,

    enodes: Arena,
    infos: Arena,
    links: Arena,
    index: Arena,
    /// Indexes replaced by a rebuild while a match was still reading them.
    retired: Vec<(Arena, FsymMap)>,
    /// Matches in progress.
    pub matching: u32,

    // The hash cons: every canonical enode, in insertion order.
    probe: Vec<u64>,
    mask: usize,
    kv: Vec<*mut Enode>,
    count: usize,
    limit: usize,

    /// Representatives of all eclasses, as of the last rebuild.
    pub class_list: Rc<Vec<*mut Enode>>,
    pub n_eclasses: usize,
    pub fsym_index: FsymMap,
    pub work_list: Vec<*mut Enode>,
    pub analyses: Vec<AnalysisInfo>,
    pub analysis_work_list: Vec<*mut Enode>,
    /// Scratch space of `rebuild`.
    groups: Vec<(Raw, usize, usize)>,
}

struct GraphTable {
    slots: Vec<*mut Graph>,
    free: Vec<u32>,
}

thread_local! {
    static GRAPHS: RefCell<GraphTable> = const { RefCell::new(GraphTable { slots: Vec::new(), free: Vec::new() }) };
}

/// The e-graph an enode belongs to.
#[inline]
pub fn graph_of(e: *const Enode) -> *mut Graph {
    let id = Enode::gid(e) as usize;
    GRAPHS.with(|t| t.borrow().slots[id])
}

/// The Lisp object for an e-graph holds this.
pub struct GraphHandle {
    pub g: *mut Graph,
}

impl Drop for GraphHandle {
    fn drop(&mut self) {
        unsafe { handle_dropped(self.g) }
    }
}

pub static EGRAPH_TYPE_NAME: &str = "EGRAPH";

/// The e-graph behind a Lisp value, if it is one.
#[inline(always)]
pub fn graph_ptr(r: Raw) -> Option<*mut Graph> {
    match payload(r) {
        Some(Payload::Any(rc, name)) if std::ptr::eq(name.as_ptr(), EGRAPH_TYPE_NAME.as_ptr()) => {
            Some(unsafe { (*(Rc::as_ptr(rc) as *const GraphHandle)).g })
        }
        _ => None,
    }
}

/// `(make-egraph)`: a new e-graph as a Lisp value.
pub fn new_graph(analyses: Vec<AnalysisInfo>) -> Val {
    let g = Box::into_raw(Box::new(Graph {
        id: 0,
        handle_alive: true,
        destroying: false,
        external: 0,
        enodes: Arena::new(16 << 10),
        infos: Arena::new(8 << 10),
        links: Arena::new(8 << 10),
        index: Arena::new(8 << 10),
        retired: Vec::new(),
        matching: 0,
        probe: vec![0; 32],
        mask: 31,
        kv: Vec::new(),
        count: 0,
        limit: 22,
        class_list: Rc::new(Vec::new()),
        n_eclasses: 0,
        fsym_index: FsymMap::default(),
        work_list: Vec::new(),
        analyses,
        analysis_work_list: Vec::new(),
        groups: Vec::new(),
    }));
    let id = GRAPHS.with(|t| {
        let mut t = t.borrow_mut();
        match t.free.pop() {
            Some(id) => {
                t.slots[id as usize] = g;
                id
            }
            None => {
                t.slots.push(g);
                (t.slots.len() - 1) as u32
            }
        }
    });
    assert!(id < 1 << 24, "too many e-graphs alive at once");
    unsafe { (*g).id = id };
    Val::any(Rc::new(GraphHandle { g }), EGRAPH_TYPE_NAME)
}

/// Visit every enode ever made in the e-graph.
unsafe fn for_each_enode(g: *mut Graph, mut f: impl FnMut(*mut Enode)) {
    unsafe {
        for (base, used) in (*g).enodes.filled() {
            let mut p = base;
            while p < base + used {
                let e = p as *mut Enode;
                if (*e).tag == PAD_TAG {
                    p = (p + 64) & !63;
                    continue;
                }
                p += enode_size(Enode::nargs(e));
                f(e);
            }
        }
    }
}

unsafe fn handle_dropped(g: *mut Graph) {
    unsafe {
        (*g).handle_alive = false;
        // Nothing can ask for analysis data any more: release it, so that data
        // which refers to enodes does not keep the e-graph alive.
        let ndata = (*g).analyses.len();
        if ndata > 0 {
            let size = (INFO_BYTES + 8 * ndata + 15) & !15;
            let mut dropped: Vec<Val> = Vec::new();
            for (base, used) in (*g).infos.filled() {
                let mut p = base;
                while p < base + used {
                    let data = ClassInfo::data(p as *const ClassInfo);
                    for i in 0..ndata {
                        dropped.push(Val::from_raw(std::ptr::replace(data.add(i), NIL)));
                    }
                    p += size;
                }
            }
            drop(dropped);
        }
        (*g).analyses.clear();
        // Give up the reference the e-graph holds on each of its enodes.
        let mut external = 0;
        for_each_enode(g, |e| {
            (*e).hdr.rc -= 1;
            if (*e).hdr.rc > 0 {
                external += 1;
            }
        });
        (*g).external = external;
        if external == 0 {
            destroy(g);
        }
    }
}

/// The last reference to an enode of an e-graph without a handle went away.
pub fn enode_released(r: Raw) {
    let e = (r - TAG_OBJ) as *mut Enode;
    let g = graph_of(e);
    unsafe {
        debug_assert!(!(*g).handle_alive);
        (*g).external -= 1;
        if (*g).external == 0 && !(*g).destroying {
            destroy(g);
        }
    }
}

unsafe fn destroy(g: *mut Graph) {
    unsafe {
        (*g).destroying = true;
        let mut fsyms: Vec<Val> = Vec::new();
        for_each_enode(g, |e| {
            let f = (*e).core.fsym;
            if is_counted_ptr(f) {
                fsyms.push(Val::from_raw(std::ptr::replace(&mut (*e).core.fsym, NIL)));
            }
        });
        drop(fsyms);
        if (*g).external != 0 {
            // A function symbol referred back into the e-graph and its release
            // woke an enode up again: leave the e-graph to that reference.
            (*g).destroying = false;
            return;
        }
        let id = (*g).id;
        GRAPHS.with(|t| {
            let mut t = t.borrow_mut();
            t.slots[id as usize] = std::ptr::null_mut();
            t.free.push(id);
        });
        drop(Box::from_raw(g));
    }
}

/// Memory held by the e-graph, in bytes (for diagnostics).
pub unsafe fn graph_bytes(g: *mut Graph) -> usize {
    unsafe {
        (*g).enodes.bytes() + (*g).infos.bytes() + (*g).links.bytes() + (*g).index.bytes() + (*g).probe.len() * 8 + (*g).kv.capacity() * 8
    }
}

// ----- the hash cons

#[inline(always)]
unsafe fn term_equal(n: *const Enode, fsym: Raw, args: &[*mut Enode]) -> bool {
    unsafe {
        if Enode::nargs(n) != args.len() || !fsym_eql((*n).core.fsym, fsym) {
            return false;
        }
        let a = Enode::args(n);
        for (i, x) in args.iter().enumerate() {
            if *a.add(i) != *x {
                return false;
            }
        }
        true
    }
}

/// The probe slot of the key, and the enode there if the key is present.
#[inline(always)]
unsafe fn hc_find(g: *mut Graph, h32: u32, fsym: Raw, args: &[*mut Enode]) -> (usize, *mut Enode) {
    unsafe {
        let mask = (*g).mask;
        let probe = (*g).probe.as_ptr();
        let kv = (*g).kv.as_ptr();
        let mut slot = h32 as usize & mask;
        loop {
            let e = *probe.add(slot);
            if e == 0 {
                return (slot, std::ptr::null_mut());
            }
            if (e >> 32) as u32 == h32 {
                let n = *kv.add((e as u32 - 1) as usize);
                if term_equal(n, fsym, args) {
                    return (slot, n);
                }
            }
            slot = (slot + 1) & mask;
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn hc_rebuild_probe(g: *mut Graph, cap: usize) {
    unsafe {
        let g = &mut *g;
        g.probe.clear();
        g.probe.resize(cap, 0);
        g.mask = cap - 1;
        g.limit = cap * 7 / 10;
        for (i, &n) in g.kv.iter().enumerate() {
            if n.is_null() {
                continue;
            }
            let h32 = Enode::hash(n);
            let mut slot = h32 as usize & g.mask;
            while g.probe[slot] != 0 {
                slot = (slot + 1) & g.mask;
            }
            g.probe[slot] = ((h32 as u64) << 32) | (i as u64 + 1);
        }
    }
}

/// Add an absent key.
#[inline(always)]
unsafe fn hc_insert(g: *mut Graph, mut slot: usize, h32: u32, n: *mut Enode) {
    unsafe {
        if (*g).count >= (*g).limit || (*g).kv.len() == (*g).kv.capacity() {
            hc_make_room(g);
            slot = h32 as usize & (*g).mask;
            while (&(*g).probe)[slot] != 0 {
                slot = (slot + 1) & (*g).mask;
            }
        }
        let g = &mut *g;
        g.kv.push(n);
        g.probe[slot] = ((h32 as u64) << 32) | g.kv.len() as u64;
        g.count += 1;
    }
}

#[cold]
#[inline(never)]
unsafe fn hc_make_room(g: *mut Graph) {
    unsafe {
        let gr = &mut *g;
        if gr.kv.len() == gr.kv.capacity() {
            if gr.kv.len() - gr.count > gr.kv.len() / 4 {
                // Many removed entries: pack the survivors, keeping their order.
                gr.kv.retain(|n| !n.is_null());
            } else {
                let more = gr.kv.len().max(16);
                gr.kv.reserve(more);
            }
            assert!(gr.kv.len() < u32::MAX as usize - 1, "e-graph too large");
            let cap = if gr.count >= gr.limit { gr.probe.len() * 2 } else { gr.probe.len() };
            hc_rebuild_probe(g, cap);
        } else {
            hc_rebuild_probe(g, gr.probe.len() * 2);
        }
    }
}

/// `hash-cons-rem`: remove the entry equal to `n`.
unsafe fn hc_remove(g: *mut Graph, n: *mut Enode) -> bool {
    unsafe {
        let h32 = Enode::hash(n);
        let (slot, found) = hc_find(g, h32, (*n).core.fsym, Enode::arg_slice(n));
        if found.is_null() {
            return false;
        }
        let g = &mut *g;
        let i = (g.probe[slot] as u32 - 1) as usize;
        g.kv[i] = std::ptr::null_mut();
        g.count -= 1;
        // Backward-shift deletion keeps probing free of tombstones.
        let mask = g.mask;
        let (mut si, mut sj) = (slot, slot);
        loop {
            sj = (sj + 1) & mask;
            let e = g.probe[sj];
            if e == 0 {
                g.probe[si] = 0;
                return true;
            }
            let home = (e >> 32) as usize & mask;
            let stays = if si <= sj { si < home && home <= sj } else { si < home || home <= sj };
            if !stays {
                g.probe[si] = e;
                si = sj;
            }
        }
    }
}

/// `egraph-n-enodes`
pub unsafe fn n_enodes(g: *mut Graph) -> usize {
    unsafe { (*g).count }
}

/// Every enode of the hash cons, in insertion order.
pub unsafe fn hash_cons_nodes(g: *mut Graph) -> Vec<*mut Enode> {
    unsafe { (*g).kv.iter().copied().filter(|n| !n.is_null()).collect() }
}

// ----- union-find

#[inline(always)]
pub unsafe fn find(e: *mut Enode) -> *mut Enode {
    unsafe {
        let parent = (*e).core.parent;
        if parent.is_null() { e } else { find_slow(e, parent) }
    }
}

#[inline(never)]
unsafe fn find_slow(mut e: *mut Enode, mut parent: *mut Enode) -> *mut Enode {
    unsafe {
        loop {
            let grandparent = (*parent).core.parent;
            if grandparent.is_null() {
                return parent;
            }
            (*e).core.parent = grandparent;
            e = parent;
            parent = grandparent;
        }
    }
}

// ----- making enodes

#[inline(always)]
unsafe fn push_link(g: *mut Graph, head: *mut *mut Link, node: *mut Enode) {
    unsafe {
        let l = (*g).links.alloc(16) as *mut Link;
        (*l).node = node;
        (*l).next = *head;
        *head = l;
    }
}

#[inline(always)]
unsafe fn alloc_enode(g: *mut Graph, fsym: Raw, args: &[*mut Enode], h32: u32, parent: *mut Enode, info: *mut ClassInfo) -> *mut Enode {
    unsafe {
        let n = args.len();
        let p = (*g).enodes.alloc_in_line(enode_size(n)) as *mut Enode;
        let id = (*g).id.to_le_bytes();
        raw_inc(fsym);
        std::ptr::write(
            p as *mut Obj,
            Obj {
                hdr: ObjHeader { rc: 1, flags: 0, _pad: [id[0], id[1], id[2]] },
                payload: Payload::Enode(EnodeCore {
                    parent,
                    info,
                    meta: CANON | ((h32 as u64) << HASH_SHIFT) | ((n as u64) << NARGS_SHIFT),
                    fsym,
                }),
            },
        );
        debug_assert!((*p).tag == ENODE_TAG);
        std::ptr::copy_nonoverlapping(args.as_ptr(), Enode::args(p), n);
        // An odd number of arguments leaves a word of padding; keep it defined.
        if n % 2 == 1 {
            *Enode::args(p).add(n) = std::ptr::null_mut();
        }
        p
    }
}

#[inline(always)]
unsafe fn register_parent(g: *mut Graph, enode: *mut Enode, args: &[*mut Enode]) {
    unsafe {
        for &a in args {
            let info = (*a).core.info;
            push_link(g, &mut (*info).parents, enode);
            (*info).n_parents += 1;
        }
    }
}

/// `%intern-enode`: the enode for a key whose arguments are representatives.
#[inline]
pub unsafe fn intern(g: *mut Graph, fsym: Raw, args: &[*mut Enode]) -> *mut Enode {
    unsafe {
        let h32 = term_hash(fsym, args);
        let (slot, found) = hc_find(g, h32, fsym, args);
        if !found.is_null() {
            return found;
        }
        let ndata = (*g).analyses.len();
        let info = (*g).infos.alloc((INFO_BYTES + 8 * ndata + 15) & !15) as *mut ClassInfo;
        std::ptr::write(
            info,
            ClassInfo { n_parents: 0, parents: std::ptr::null_mut(), nodes: std::ptr::null_mut(), index: std::ptr::null(), index_len: 0 },
        );
        let enode = alloc_enode(g, fsym, args, h32, std::ptr::null_mut(), info);
        push_link(g, &mut (*info).nodes, enode);
        register_parent(g, enode, args);
        if ndata > 0 {
            let data = ClassInfo::data(info);
            for i in 0..ndata {
                let bottom = (&(*g).analyses)[i].bottom.raw();
                raw_inc(bottom);
                *data.add(i) = bottom;
            }
            (*g).analysis_work_list.push(enode);
        }
        hc_insert(g, slot, h32, enode);
        enode
    }
}

/// `%intern-merge-enode`: `(%enode-merge eclass (%intern-enode key))` in one step.
#[inline]
pub unsafe fn intern_merge(it: &mut Interp, g: *mut Graph, eclass: *mut Enode, fsym: Raw, args: &[*mut Enode]) -> LResult<()> {
    unsafe {
        let eclass = find(eclass);
        let h32 = term_hash(fsym, args);
        let (slot, found) = hc_find(g, h32, fsym, args);
        if !found.is_null() {
            return merge_in(it, g, found, eclass);
        }
        let enode = alloc_enode(g, fsym, args, h32, eclass, std::ptr::null_mut());
        push_link(g, &mut (*(*eclass).core.info).nodes, enode);
        register_parent(g, enode, args);
        if !(*g).analyses.is_empty() {
            (*g).analysis_work_list.push(enode);
        }
        hc_insert(g, slot, h32, enode);
        Ok(())
    }
}

/// The e-graph `*egraph*` is bound to.  The value returned keeps it alive.
pub fn current_graph(it: &mut Interp) -> LResult<(Val, *mut Graph)> {
    let s = syms().egraph_var;
    let v = it.cell(s).value.clone();
    if v.is_unbound() {
        return Err(it.err("UNBOUND-VARIABLE", "The variable *EGRAPH* is unbound."));
    }
    match graph_ptr(v.raw()) {
        Some(g) => Ok((v, g)),
        None => Err(it.type_error(v.raw(), "EGRAPH")),
    }
}

/// The same without taking a reference: for callers that already keep the e-graph alive.
#[inline(always)]
pub fn current_graph_ptr(it: &mut Interp) -> LResult<*mut Graph> {
    let s = syms().egraph_var;
    match graph_ptr(it.cell(s).value.raw()) {
        Some(g) => Ok(g),
        None => current_graph(it).map(|(_, g)| g),
    }
}

/// `%enode-merge`, for callers that know the e-graph.
#[inline]
pub unsafe fn merge_in(it: &mut Interp, g: *mut Graph, x: *mut Enode, y: *mut Enode) -> LResult<()> {
    unsafe {
        let x = find(x);
        let y = find(y);
        if x == y {
            return Ok(());
        }
        merge_roots(it, g, x, y)
    }
}

/// `%enode-merge`: the e-graph is looked up, as in the original, only when
/// there is something to merge.
pub unsafe fn merge(it: &mut Interp, x: *mut Enode, y: *mut Enode) -> LResult<()> {
    unsafe {
        let x = find(x);
        let y = find(y);
        if x == y {
            return Ok(());
        }
        let (_keep, g) = current_graph(it)?;
        super::check_owner(it, g, x)?;
        super::check_owner(it, g, y)?;
        merge_roots(it, g, x, y)
    }
}

/// Merge two distinct representatives.
unsafe fn merge_roots(it: &mut Interp, g: *mut Graph, mut x: *mut Enode, mut y: *mut Enode) -> LResult<()> {
    unsafe {
        let mut px = (*x).core.info;
        let mut py = (*y).core.info;
        if (*px).n_parents < (*py).n_parents {
            std::mem::swap(&mut x, &mut y);
            std::mem::swap(&mut px, &mut py);
        }
        let mut l = (*py).parents;
        while !l.is_null() {
            let p = (*l).node;
            if (*p).core.meta & CANON != 0 {
                (*p).core.meta &= !CANON;
                (*g).work_list.push(p);
            }
            l = (*l).next;
        }
        // (nreconc (nodes py) (nodes px))
        let mut tail = (*px).nodes;
        let mut cur = (*py).nodes;
        while !cur.is_null() {
            let next = (*cur).next;
            (*cur).next = tail;
            tail = cur;
            cur = next;
        }
        (*px).nodes = tail;
        (*y).core.parent = x;
        if (*g).analyses.is_empty() {
            return Ok(());
        }
        let ndata = (*g).analyses.len();
        let mut incoming: Vec<Val> = Vec::with_capacity(ndata);
        let data = ClassInfo::data(py);
        for i in 0..ndata {
            incoming.push(Val::from_borrowed(*data.add(i)));
        }
        merge_analysis_data(it, g, x, &incoming)
    }
}

/// `merge-analysis-data`: fold new data into the data of an eclass and, when
/// that changes anything, queue the parents of the eclass for their analyses.
pub unsafe fn merge_analysis_data(it: &mut Interp, g: *mut Graph, eclass: *mut Enode, incoming: &[Val]) -> LResult<()> {
    unsafe {
        let info = (*eclass).core.info;
        let mut changed = false;
        let n = (*g).analyses.len().min(incoming.len());
        for (i, new_datum) in incoming.iter().enumerate().take(n) {
            let make = (&(*g).analyses)[i].make.clone();
            let slot = ClassInfo::data(info).add(i);
            let old = Val::from_borrowed(*slot);
            let new = make.merge(it, old.raw(), new_datum.raw())?;
            let new = crate::stochastic::export_val(new);
            changed |= new.raw() != old.raw();
            let slot = ClassInfo::data(info).add(i);
            let prev = Val::from_raw(std::ptr::replace(slot, new.into_raw()));
            drop(prev);
        }
        if changed {
            let mut l = (*info).parents;
            while !l.is_null() {
                (*g).analysis_work_list.push((*l).node);
                l = (*l).next;
            }
        }
        Ok(())
    }
}

/// `list-enodes`: the nodes of the eclass of `e` as a fresh list.
pub unsafe fn list_enodes(e: *mut Enode) -> Val {
    unsafe {
        let class = find(e);
        let info = (*class).core.info;
        let mut out = ListBuilder::new();
        if info.is_null() {
            return out.finish();
        }
        let mut l = (*info).nodes;
        while !l.is_null() {
            out.push(Enode::val((*l).node));
            l = (*l).next;
        }
        out.finish()
    }
}

/// The nodes of the eclass of `e`, as a vector.
pub unsafe fn class_nodes(e: *mut Enode) -> Vec<*mut Enode> {
    unsafe {
        let info = (*find(e)).core.info;
        let mut out = Vec::new();
        if info.is_null() {
            return out;
        }
        let mut l = (*info).nodes;
        while !l.is_null() {
            out.push((*l).node);
            l = (*l).next;
        }
        out
    }
}

pub unsafe fn class_parents(e: *mut Enode) -> Vec<*mut Enode> {
    unsafe {
        let info = (*e).core.info;
        let mut out = Vec::new();
        if info.is_null() {
            return out;
        }
        let mut l = (*info).parents;
        while !l.is_null() {
            out.push((*l).node);
            l = (*l).next;
        }
        out
    }
}

// ----- rebuilding

/// A match is reading the indexes: a rebuild must not free them.
pub struct MatchGuard(*mut Graph);

impl MatchGuard {
    pub unsafe fn enter(g: *mut Graph) -> MatchGuard {
        unsafe { (*g).matching += 1 };
        MatchGuard(g)
    }
}

impl Drop for MatchGuard {
    fn drop(&mut self) {
        unsafe {
            (*self.0).matching -= 1;
            if (*self.0).matching == 0 && !(*self.0).retired.is_empty() {
                (*self.0).retired.clear();
            }
        }
    }
}

/// `egraph-rebuild`
pub unsafe fn rebuild(it: &mut Interp, g: *mut Graph, prune_constant: Option<&Val>) -> LResult<()> {
    unsafe {
        // Upward propagation.  Duplicates in the work list are harmless.
        let mut key: Vec<*mut Enode> = Vec::new();
        while let Some(enode) = (*g).work_list.pop() {
            hc_remove(g, enode);
            key.clear();
            for &a in Enode::arg_slice(enode) {
                key.push(find(a));
            }
            intern_merge(it, g, enode, (*enode).core.fsym, &key)?;
        }

        // The indexes of the previous rebuild go away.
        for &class in (*g).class_list.iter() {
            let info = (*class).core.info;
            if !info.is_null() {
                (*info).index = std::ptr::null();
                (*info).index_len = 0;
            }
        }
        if (*g).matching > 0 {
            let arena = std::mem::replace(&mut (*g).index, Arena::new(64 << 10));
            let map = std::mem::take(&mut (*g).fsym_index);
            (*g).retired.push((arena, map));
        } else {
            (*g).index.reset();
            (*g).fsym_index.clear();
        }

        // The eclasses: the representatives of the canonical enodes, in the
        // order in which the hash cons first meets one of their nodes.
        let mut classes: Vec<*mut Enode> = Vec::with_capacity((*g).n_eclasses);
        {
            let kv = &(*g).kv;
            for &node in kv.iter() {
                if node.is_null() {
                    continue;
                }
                let class = find(node);
                if class != node {
                    // An eclass merged away since the last rebuild.
                    (*node).core.info = std::ptr::null_mut();
                }
                if (*class).core.meta & SEEN == 0 {
                    (*class).core.meta |= SEEN;
                    classes.push(class);
                }
            }
        }
        (*g).n_eclasses = classes.len();
        let classes = Rc::new(classes);
        (*g).class_list = classes.clone();

        for &class in classes.iter() {
            (*class).core.meta &= !SEEN;
            let info = (*class).core.info;
            // Drop the nodes that are no longer canonical, keeping the order.
            let mut prev: *mut *mut Link = &mut (*info).nodes;
            let mut cell = *prev;
            while !cell.is_null() {
                if (*(*cell).node).core.meta & CANON != 0 {
                    prev = &mut (*cell).next;
                } else {
                    *prev = (*cell).next;
                }
                cell = *prev;
            }

            if let Some(pred) = prune_constant {
                let mut cell = (*info).nodes;
                while !cell.is_null() {
                    let node = (*cell).node;
                    if it.apply_raw(pred.raw(), &[(*node).core.fsym])?.truthy() {
                        let l = (*g).links.alloc(16) as *mut Link;
                        (*l).node = node;
                        (*l).next = std::ptr::null_mut();
                        (*info).nodes = l;
                        break;
                    }
                    cell = (*cell).next;
                }
            }

            // The nodes by function symbol.  The original pushes each node on
            // the entry of its symbol, and new entries on the front of an
            // alist: entries end up latest first, and so do the nodes of each.
            let first = (*info).nodes;
            if first.is_null() {
                continue;
            }
            if (*first).next.is_null() {
                let nodes = (*g).index.alloc(16) as *mut *mut Enode;
                *nodes = (*first).node;
                let entry = (*g).index.alloc(32) as *mut IndexEntry;
                *entry = IndexEntry { fsym: (*(*first).node).core.fsym, nodes, len: 1 };
                (*info).index = entry;
                (*info).index_len = 1;
                continue;
            }
            let groups = &mut (*g).groups;
            groups.clear();
            let mut total = 0;
            let mut cell = first;
            while !cell.is_null() {
                let fsym = (*(*cell).node).core.fsym;
                match groups.iter_mut().find(|e| fsym_eql(e.0, fsym)) {
                    Some(e) => e.1 += 1,
                    None => groups.push((fsym, 1, 0)),
                }
                total += 1;
                cell = (*cell).next;
            }
            let k = groups.len();
            let nodes = (*g).index.alloc((8 * total + 15) & !15) as *mut *mut Enode;
            let entries = (*g).index.alloc((24 * k + 15) & !15) as *mut IndexEntry;
            // Entry j of the array is group k-1-j; `e.2` is where its nodes end.
            let mut start = 0;
            for j in 0..k {
                let e = &mut groups[k - 1 - j];
                *entries.add(j) = IndexEntry { fsym: e.0, nodes: nodes.add(start), len: e.1 };
                start += e.1;
                e.2 = start;
            }
            let mut cell = first;
            while !cell.is_null() {
                let node = (*cell).node;
                let fsym = (*node).core.fsym;
                let e = groups.iter_mut().find(|e| fsym_eql(e.0, fsym)).unwrap();
                e.2 -= 1;
                *nodes.add(e.2) = node;
                cell = (*cell).next;
            }
            (*info).index = entries;
            (*info).index_len = k;
        }

        // The index of the whole e-graph: for each function symbol, the nodes
        // of the eclasses that have it, latest eclass first.
        {
            let map = &mut (*g).fsym_index;
            for &class in classes.iter().rev() {
                let info = (*class).core.info;
                let entries = std::slice::from_raw_parts((*info).index, (*info).index_len);
                for e in entries {
                    map.entry(FsymKey(e.fsym)).or_default().push(Segment { nodes: e.nodes, len: e.len });
                }
            }
        }

        // Analyses come last, so that they can match against fresh indexes.
        // Oldest first: arguments before the nodes that use them.
        let mut fresh: Vec<Val> = Vec::new();
        loop {
            let batch = std::mem::take(&mut (*g).analysis_work_list);
            if batch.is_empty() {
                break;
            }
            for &enode in batch.iter() {
                if (*enode).core.meta & CANON != 0 {
                    let n = (*g).analyses.len();
                    fresh.clear();
                    for i in 0..n {
                        let make = (&(*g).analyses)[i].make.clone();
                        fresh.push(super::analysis::run_make(it, &make, enode)?);
                    }
                    merge_analysis_data(it, g, find(enode), &fresh)?;
                }
            }
        }
        Ok(())
    }
}

/// `enode-canonical-p`: are all the arguments representatives?
pub unsafe fn canonical_p(e: *mut Enode) -> bool {
    unsafe { Enode::arg_slice(e).iter().all(|a| (**a).core.parent.is_null()) }
}
