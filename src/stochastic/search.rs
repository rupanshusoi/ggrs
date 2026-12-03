//! The search driver: `stochastic-search`.
//!
//! A transcription of the original's `stochastic-search-1`: restarts with
//! successive seeds, and inside a run one proposal after another, each picking
//! a rewrite somewhere in the term (uniformly while walking, by weight
//! otherwise) and applying it.

use super::AddressMap;
use super::compile::{CompiledRuleSet, INF_COST, analyses_alist, compiled_rule_set};
use super::heap::{Activation, Heap, OutsideAlloc, adopt, export_val};
use super::node::*;
use super::rng::Mt;
use crate::interp::{Interp, LResult, Unwind};
use crate::number::Num;
use crate::symbol::{Symbol, syms};
use crate::value::*;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// The state of a running search that compiled code reaches through a
/// pointer.  The first fields are the ones the generated code uses.
#[repr(C)]
pub struct SearchCtx {
    /// Bump allocation in the nursery.
    pub free: usize,
    pub limit: usize,
    /// `(constant-for-fastexp2 (exp (/ beta 2)))`
    pub beta_constant: i64,
    /// The rule set of the rewrite last applied (`*last-fired-ruleset*`).
    pub last_fired: Raw,
    pub interp: *mut Interp,
    /// Vector index of the first argument of a node.
    pub offset: usize,
    pub finalize: Raw,
    pub sample_inf: Raw,
    pub sample_fin: Raw,
    pub get_cost: Raw,
    /// The same functions as machine code, where they are compiled.
    pub jit_finalize: Option<super::jit::FinalizeFn>,
    pub jit_sample_inf: Option<super::jit::SampleInfFn>,
    pub jit_sample_fin: Option<super::jit::SampleFinFn>,
    pub jit_get_cost: Option<super::jit::GetCostFn>,
    /// The non-local exit that made compiled code return [`ERR_SENTINEL`].
    pub pending: Option<Unwind>,
    /// The lowest address the control stack may reach in compiled code.
    pub stack_limit: usize,
    /// [`Interp::fn_epoch`] when the machine code was last known to be current.
    pub fn_epoch: u64,
    pub heap: Heap,
    /// Keeps the machine code alive.
    pub jit: Option<Rc<super::jit::JitCode>>,
    /// Keeps the functions above alive.
    pub rules: Rc<CompiledRuleSet>,
}

impl SearchCtx {
    pub fn new(it: &mut Interp, rules: Rc<CompiledRuleSet>, beta_constant: i64) -> Box<SearchCtx> {
        let jit = rules.machine_code(it);
        let mut ctx = Box::new(SearchCtx {
            free: 0,
            limit: 0,
            beta_constant,
            last_fired: NIL,
            interp: std::ptr::null_mut(),
            offset: rules.offset,
            finalize: rules.finalize.raw(),
            sample_inf: rules.sample_inf.raw(),
            sample_fin: rules.sample_fin.raw(),
            get_cost: rules.get_cost.raw(),
            jit_finalize: jit.as_ref().and_then(|j| j.finalize),
            jit_sample_inf: jit.as_ref().and_then(|j| j.sample_inf),
            jit_sample_fin: jit.as_ref().and_then(|j| j.sample_fin),
            jit_get_cost: jit.as_ref().and_then(|j| j.get_cost),
            pending: None,
            stack_limit: compiled_stack_limit(it),
            fn_epoch: it.fn_epoch,
            heap: Heap::new(),
            jit,
            rules,
        });
        ctx.init_heap();
        ctx
    }
}

/// How deep compiled code may recurse.  Its frames are as small as those of
/// the original's compiled code, which runs on SBCL's 2 MB control stack; the
/// interpreter's budget is far larger and would let a runaway recursion touch
/// all of it before it is stopped.
fn compiled_stack_limit(it: &Interp) -> usize {
    const ROOM: usize = 64 << 20;
    let marker = 0u8;
    let here = &marker as *const u8 as usize;
    it.stack_limit().max(here.saturating_sub(ROOM))
}

impl SearchCtx {
    /// A global function has been redefined while the search runs.  Machine
    /// code that was specialised on the old definition is not used any more;
    /// the next search compiles the rule set again.
    #[cold]
    fn functions_changed(&mut self, it: &mut Interp) {
        self.fn_epoch = it.fn_epoch;
        if self.jit.as_ref().is_some_and(|j| j.stale(it)) {
            self.jit_finalize = None;
            self.jit_sample_inf = None;
            self.jit_sample_fin = None;
            self.jit_get_cost = None;
        }
    }
}

// ----- calling the functions of the rule set

/// Finalize a freshly built node.
///
/// # Safety
/// `ctx` must be the search that is active on this thread.
pub unsafe fn call_finalize(ctx: *mut SearchCtx, it: &mut Interp, node: Raw) -> LResult<Raw> {
    unsafe {
        if let Some(f) = (*ctx).jit_finalize
            && is_node(node)
        {
            (*ctx).interp = it;
            return compiled_result(ctx, it, f(ctx, node));
        }
        let f = (*ctx).finalize;
        let r = it.apply_raw(f, &[node])?;
        Ok(adopt(r))
    }
}

/// What a compiled function returned, as the interpreter sees it.
#[inline(always)]
unsafe fn compiled_result(ctx: *mut SearchCtx, it: &mut Interp, r: Raw) -> LResult<Raw> {
    it.mv_set = false;
    if r == ERR_SENTINEL {
        return Err(unsafe { (*ctx).pending.take() }.unwrap_or(Unwind::Error));
    }
    Ok(r)
}

/// `sample-inf-temp`: the node `node` becomes when its rewrite number `value` is applied.
unsafe fn call_sample_inf(ctx: *mut SearchCtx, it: &mut Interp, node: Raw, value: i64) -> LResult<Raw> {
    unsafe {
        if let Some(f) = (*ctx).jit_sample_inf {
            (*ctx).interp = it;
            return compiled_result(ctx, it, f(ctx, node, make_fixnum(value)));
        }
        let f = (*ctx).sample_inf;
        let r = it.apply_raw(f, &[node, make_fixnum(value)])?;
        Ok(adopt(r))
    }
}

/// `sample-fin-temp`: the same for the rewrite found at weight `value`.
unsafe fn call_sample_fin(ctx: *mut SearchCtx, it: &mut Interp, node: Raw, value: f32) -> LResult<Raw> {
    unsafe {
        if let Some(f) = (*ctx).jit_sample_fin {
            (*ctx).interp = it;
            return compiled_result(ctx, it, f(ctx, node, value));
        }
        let f = (*ctx).sample_fin;
        let r = it.apply_raw(f, &[node, make_single(value)])?;
        Ok(adopt(r))
    }
}

unsafe fn call_get_cost(ctx: *mut SearchCtx, it: &mut Interp, node: Raw) -> LResult<Val> {
    unsafe {
        if let Some(f) = (*ctx).jit_get_cost {
            (*ctx).interp = it;
            let r = compiled_result(ctx, it, f(ctx, node))?;
            return Ok(export_val(Val::from_borrowed(r)));
        }
        let f = (*ctx).get_cost;
        let r = it.apply_raw(f, &[node])?;
        Ok(export_val(r))
    }
}

// ----- terms and nodes

/// `term-node`: the rose tree of a term.  Shared subterms give shared nodes.
unsafe fn term_node(ctx: *mut SearchCtx, it: &mut Interp, term: Raw) -> LResult<Raw> {
    let offset = unsafe { (*ctx).offset };
    // `None` marks a term whose node is being built.
    let mut memo: AddressMap<Option<Raw>> = AddressMap::default();
    let mut work: Vec<(Raw, bool)> = Vec::with_capacity(64);
    work.push((term, false));
    let mut done: Vec<Raw> = Vec::with_capacity(32);
    while let Some((t, args_done)) = work.pop() {
        if !is_cons(t) {
            done.push(adopt(Val::from_borrowed(t)));
            continue;
        }
        if !args_done {
            match memo.get(&t) {
                Some(None) => return Err(it.error("Cycle")),
                Some(Some(node)) => {
                    done.push(*node);
                    continue;
                }
                None => {}
            }
            let args = raw_cdr(t);
            if args == NIL {
                // (f) is the constant f
                done.push(adopt(Val::from_borrowed(raw_car(t))));
                continue;
            }
            memo.insert(t, None);
            work.push((t, true));
            let first = work.len();
            let mut cur = args;
            while is_cons(cur) {
                work.push((raw_car(cur), false));
                cur = raw_cdr(cur);
            }
            if cur != NIL {
                return Err(it.type_error(args, "LIST"));
            }
            // The arguments are processed from left to right.
            work[first..].reverse();
        } else {
            let mut n = 0;
            let mut cur = raw_cdr(t);
            while is_cons(cur) {
                n += 1;
                cur = raw_cdr(cur);
            }
            let node = unsafe { (*ctx).new_node(offset + n) };
            set_node_slot(node, 2, adopt(Val::from_borrowed(raw_car(t))));
            for j in ARGS_OFFSET..offset {
                set_node_slot(node, j, make_fixnum(0));
            }
            let base = done.len() - n;
            for (k, arg) in done[base..].iter().enumerate() {
                set_node_slot(node, offset + k, *arg);
            }
            done.truncate(base);
            let node = unsafe { call_finalize(ctx, it, node) }?;
            memo.insert(t, Some(node));
            done.push(node);
        }
    }
    Ok(done.pop().unwrap_or(NIL))
}

/// `node-term`: the term of a rose tree, as an ordinary list that outlives the search.
pub fn node_term(root: Raw, offset: usize) -> Val {
    let _outside = OutsideAlloc::enter();
    let mut memo: AddressMap<Val> = AddressMap::default();
    let mut work: Vec<(Raw, bool)> = Vec::with_capacity(64);
    work.push((root, false));
    let mut done: Vec<Val> = Vec::with_capacity(32);
    while let Some((r, args_done)) = work.pop() {
        if !is_node(r) {
            done.push(export_val(Val::from_borrowed(r)));
        } else if args_done {
            let n = node_len(r).saturating_sub(offset);
            let args = Val::list(&done[done.len() - n..]);
            done.truncate(done.len() - n);
            let term = Val::cons(export_val(Val::from_borrowed(node_fsym(r))), args);
            memo.insert(r, term.clone());
            done.push(term);
        } else if let Some(term) = memo.get(&r) {
            done.push(term.clone());
        } else {
            work.push((r, true));
            for j in (offset..node_len(r)).rev() {
                work.push((node_slot(r, j), false));
            }
        }
    }
    done.pop().unwrap_or(Val::NIL)
}

// ----- numbers of the driver

fn less(it: &mut Interp, a: &Val, b: &Val) -> LResult<bool> {
    let (x, y) = (a.raw(), b.raw());
    if is_fixnum(x) && is_fixnum(y) {
        return Ok(fixnum_value(x) < fixnum_value(y));
    }
    compare(it, a, b, |o| o == std::cmp::Ordering::Less)
}

fn less_or_equal(it: &mut Interp, a: &Val, b: &Val) -> LResult<bool> {
    let (x, y) = (a.raw(), b.raw());
    if is_fixnum(x) && is_fixnum(y) {
        return Ok(fixnum_value(x) <= fixnum_value(y));
    }
    compare(it, a, b, |o| o != std::cmp::Ordering::Greater)
}

#[cold]
fn compare(it: &mut Interp, a: &Val, b: &Val, test: impl Fn(std::cmp::Ordering) -> bool) -> LResult<bool> {
    let x = real(it, a)?;
    let y = real(it, b)?;
    Ok(x.num_cmp(&y).is_some_and(test))
}

fn real(it: &mut Interp, v: &Val) -> LResult<Num> {
    match v.to_num() {
        Some(n) => Ok(n),
        None => Err(it.type_error(v.raw(), "REAL")),
    }
}

/// An integer argument as a counter: values no count of proposals can reach saturate.
fn counter(n: &Num) -> i64 {
    match n.to_i64() {
        Some(x) => x,
        None if n.is_minus() => i64::MIN,
        None => i64::MAX,
    }
}

// ----- the search

pub struct Params {
    pub seed: Num,
    pub stride: Num,
    pub beta: f32,
    pub soft_walk: i64,
    pub soft_stall: Option<i64>,
    pub hard_walk: i64,
    pub max_stall: Option<i64>,
    pub target_cost: Val,
    /// In internal time units (microseconds).
    pub max_time: Option<f64>,
    pub max_restart: Option<Num>,
    pub verbose: bool,
    pub save_cost_history: bool,
    pub save_full_history: bool,
}

#[derive(PartialEq, Clone, Copy)]
enum Phase {
    /// About to start the run of the next seed.
    Restart,
    Run,
    Done,
}

pub struct Search {
    ctx: Box<SearchCtx>,
    p: Params,
    finish_flag: FinishFlag,
    init_term: Val,
    /// Lives in the old space of the search.
    init_node: Raw,
    init_cost: Val,
    best_term: Val,
    best_cost: Val,
    n_accepted: i64,
    n_restart: i64,
    cost_history: Vec<(i64, Val)>,
    full_history: Vec<Vec<Val>>,
    start: Instant,
    last_seed: Option<Num>,

    phase: Phase,
    seed_1: Num,
    node: Raw,
    best_cost_1: Val,
    n_stall: i64,
    best_cost_soft: Val,
    n_stall_soft: i64,
    n_walk: i64,
    i: i64,
    /// The value of `*random-state*` for the run.
    random_state: Val,
    path: Vec<(Raw, u32)>,
}

/// Set by the search that reaches the target cost; the searches running
/// alongside it stop when they see it.
#[derive(Clone)]
pub struct FinishFlag {
    flag: *const AtomicBool,
    _owner: Option<Arc<AtomicBool>>,
}

impl FinishFlag {
    #[allow(clippy::new_without_default)]
    pub fn new() -> FinishFlag {
        let owner = Arc::new(AtomicBool::new(false));
        FinishFlag { flag: Arc::as_ptr(&owner), _owner: Some(owner) }
    }

    /// A flag that lives somewhere else, such as in memory shared between processes.
    ///
    /// # Safety
    /// `flag` must stay valid for as long as the result is used.
    pub unsafe fn at(flag: *const AtomicBool) -> FinishFlag {
        FinishFlag { flag, _owner: None }
    }

    #[inline(always)]
    pub fn get(&self) -> bool {
        unsafe { (*self.flag).load(Ordering::Relaxed) }
    }

    pub fn set(&self) {
        unsafe { (*self.flag).store(true, Ordering::Relaxed) }
    }
}

pub struct Outcome {
    pub best_term: Val,
    pub best_cost: Val,
    pub n_accepted: i64,
    pub n_restart: i64,
    pub cost_history: Option<Vec<(i64, Val)>>,
    pub full_history: Option<Vec<Vec<Val>>>,
}

/// The generator `*random-state*` currently holds, cached while it does not change.
struct Rng {
    state: Val,
    mt: *const RefCell<Mt>,
}

impl Rng {
    #[inline(always)]
    fn get(&mut self, it: &mut Interp) -> LResult<&RefCell<Mt>> {
        let cur = it.cell(syms().random_state_var).value.raw();
        if cur != self.state.raw() {
            self.refresh(it)?;
        }
        Ok(unsafe { &*self.mt })
    }

    #[cold]
    fn refresh(&mut self, it: &mut Interp) -> LResult<()> {
        let state = it.cell(syms().random_state_var).value.clone();
        match state.as_any::<RefCell<Mt>>() {
            Some(mt) => {
                self.mt = Rc::as_ptr(&mt);
                self.state = state;
                Ok(())
            }
            None => Err(it.type_error(state.raw(), "RANDOM-STATE")),
        }
    }
}

impl Search {
    /// Set a search up: build the rose tree of `term` and take its cost.
    pub fn new(
        it: &mut Interp,
        term: &Val,
        rules: Rc<CompiledRuleSet>,
        p: Params,
        finish_flag: FinishFlag,
    ) -> LResult<Search> {
        let start = Instant::now();
        let beta_constant = beta_constant(p.beta);
        if (INF_COST as i128) * (beta_constant as i128) > MOST_POSITIVE_FIXNUM as i128 {
            let beta = crate::printer::princ_to_string(&Val::single(p.beta));
            return Err(it.error(format!("BETA {} is too large.", beta)));
        }
        let mut ctx = SearchCtx::new(it, rules, beta_constant);
        let offset = ctx.offset;
        let cp: *mut SearchCtx = &mut *ctx;
        let setup = {
            let _active = Activation::enter(cp, it);
            (|| {
                let node = unsafe { term_node(cp, it, term.raw()) }?;
                let cost = unsafe { call_get_cost(cp, it, node) }?;
                Ok((node, cost))
            })()
        };
        let (node, init_cost) = match setup {
            Ok(x) => x,
            Err(e) => {
                leave_with_error(it);
                return Err(e);
            }
        };
        let best_term = node_term(node, offset);
        // Every run starts from these nodes: move them out of the nursery.
        let init_node = ctx.tenure(node);
        ctx.reset_nursery();
        Ok(Search {
            ctx,
            finish_flag,
            init_term: term.clone(),
            init_node,
            best_cost: init_cost.clone(),
            best_term,
            n_accepted: 0,
            n_restart: 0,
            cost_history: Vec::new(),
            full_history: Vec::new(),
            start,
            last_seed: p.max_restart.as_ref().map(|m| p.seed.add(m)),
            phase: Phase::Restart,
            seed_1: p.seed.clone(),
            node: init_node,
            best_cost_1: init_cost.clone(),
            n_stall: 0,
            best_cost_soft: init_cost.clone(),
            n_stall_soft: 0,
            n_walk: 0,
            i: 0,
            random_state: Val::NIL,
            path: Vec::new(),
            init_cost,
            p,
        })
    }

    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Run up to `budget` proposals.  Returns whether the search is over.
    pub fn run(&mut self, it: &mut Interp, budget: u64) -> LResult<bool> {
        if self.phase == Phase::Done {
            return Ok(true);
        }
        let cp: *mut SearchCtx = &mut *self.ctx;
        self.ctx.interp = it as *mut Interp;
        let r = {
            let _active = Activation::enter(cp, it);
            // The run's generator is the value of *RANDOM-STATE*, so that the
            // rules draw from the same stream as the driver.
            let var = syms().random_state_var;
            let outer = std::mem::replace(&mut it.cell(var).value, self.random_state.clone());
            let r = self.steps(it, budget);
            self.random_state = std::mem::replace(&mut it.cell(var).value, outer);
            r
        };
        match r {
            Ok(()) => Ok(self.phase == Phase::Done),
            Err(e) => {
                self.phase = Phase::Done;
                leave_with_error(it);
                Err(e)
            }
        }
    }

    fn steps(&mut self, it: &mut Interp, mut budget: u64) -> LResult<()> {
        let cp: *mut SearchCtx = &mut *self.ctx;
        let offset = self.ctx.offset;
        let var = syms().random_state_var;
        let end_time = self.p.max_time;
        let mut rng = Rng { state: Val::NIL, mt: std::ptr::null() };
        loop {
            if self.phase == Phase::Restart {
                // (let* ((*random-state* (sb-ext:seed-random-state seed-1)) ...)
                let mt = match &self.seed_1 {
                    n if n.is_integer() => crate::builtins::numbers::seed_from_num(it, n)?,
                    n => {
                        let v = Val::from_num(n.clone());
                        return Err(it.type_error(v.raw(), "(OR (UNSIGNED-BYTE) RANDOM-STATE BOOLEAN)"));
                    }
                };
                it.cell(var).value = crate::builtins::numbers::make_random_state_val(mt);
                self.node = self.init_node;
                unsafe { (*cp).reset_nursery() };
                self.best_cost_1 = self.init_cost.clone();
                self.n_stall = 0;
                self.best_cost_soft = self.init_cost.clone();
                self.n_stall_soft = 0;
                self.n_walk = self.p.hard_walk;
                if let Some(last) = &self.last_seed
                    && self.seed_1.ge(last)
                {
                    self.phase = Phase::Done;
                    return Ok(());
                }
                if self.p.save_full_history {
                    let _outside = OutsideAlloc::enter();
                    let first = Val::list(&[
                        Val::keyword("TERM"),
                        self.init_term.clone(),
                        Val::keyword("COST"),
                        self.init_cost.clone(),
                    ]);
                    self.full_history.push(vec![Val::keyword("SEED"), Val::from_num(self.seed_1.clone()), first]);
                }
                self.n_restart += 1;
                self.i = 0;
                self.phase = Phase::Run;
            }

            // One run of the search.
            loop {
                if budget == 0 {
                    return Ok(());
                }
                budget -= 1;
                if unsafe { (*cp).needs_gc() } {
                    unsafe { (*cp).collect(&mut self.node) };
                }
                if unsafe { (*cp).fn_epoch } != it.fn_epoch {
                    unsafe { (*cp).functions_changed(it) };
                }
                if self.finish_flag.get()
                    || end_time.is_some_and(|end| self.i % 1024 == 0 && self.start.elapsed().as_micros() as f64 >= end)
                {
                    self.phase = Phase::Done;
                    return Ok(());
                }
                let node = self.node;
                if !is_node(node) || node_n_rewrites(node) == 0 {
                    self.phase = Phase::Done;
                    return Ok(());
                }

                let new = if self.n_walk > 0 {
                    self.n_walk -= 1;
                    let n = node_n_rewrites(node);
                    if n < 0 {
                        return Err(it.type_error(make_fixnum(n), "(OR (INTEGER 1) (FLOAT (0)))"));
                    }
                    let value = rng.get(it)?.borrow_mut().random_fixnum(n);
                    self.rewrite_n(it, cp, node, offset, value)?
                } else {
                    let w = node_weight(node);
                    if !(w > 0.0) {
                        return Err(it.type_error(make_single(w), "(OR (INTEGER 1) (FLOAT (0)))"));
                    }
                    let value = rng.get(it)?.borrow_mut().random_single(w);
                    self.rewrite_w(it, cp, node, offset, value)?
                };
                self.node = new;
                self.n_accepted += 1;
                let cost = unsafe { call_get_cost(cp, it, new) }?;
                if self.p.save_full_history {
                    let _outside = OutsideAlloc::enter();
                    let fired = Val::from_borrowed(unsafe { (*cp).last_fired });
                    let step = Val::list(&[
                        Val::keyword("TERM"),
                        node_term(new, offset),
                        Val::keyword("COST"),
                        cost.clone(),
                        Val::keyword("RULESET"),
                        fired,
                    ]);
                    self.full_history.last_mut().unwrap().push(step);
                }

                // Check for cost function decrease
                if less(it, &cost, &self.best_cost_1)? {
                    if self.p.verbose {
                        self.report(it, "~&Iteration ~a/~a found ~a ~a~%", &cost, new, offset)?;
                    }
                    self.best_cost_1 = cost.clone();
                    self.n_stall = 0;
                    if less(it, &cost, &self.best_cost)? {
                        self.best_cost = cost.clone();
                        self.best_term = node_term(new, offset);
                        if self.p.save_cost_history {
                            self.cost_history.push((self.start.elapsed().as_micros() as i64, cost.clone()));
                        }
                        if less_or_equal(it, &cost, &self.p.target_cost)? {
                            self.finish_flag.set();
                            self.phase = Phase::Done;
                            return Ok(());
                        }
                    }
                } else {
                    self.n_stall += 1;
                }

                // inf-temp walk (soft restart) bookkeeping
                if self.n_walk > 0 || less(it, &cost, &self.best_cost_soft)? {
                    self.best_cost_soft = cost.clone();
                    self.n_stall_soft = 0;
                } else {
                    self.n_stall_soft += 1;
                }
                if let Some(soft_stall) = self.p.soft_stall
                    && self.n_stall_soft >= soft_stall
                {
                    self.n_walk = self.p.soft_walk;
                    self.n_stall_soft = 0;
                }

                // Check for restart
                let stalled = self.p.max_stall.is_some_and(|m| self.n_stall >= m);
                let keep_going = !stalled && less(it, &cost, &Val::int(INF_COST))?;
                if !keep_going {
                    if self.p.verbose {
                        self.report(it, "~&Iteration ~a/~a restart ~a ~a~%", &cost, new, offset)?;
                    }
                    break;
                }
                self.i += 1;
            }
            self.seed_1 = self.seed_1.add(&self.p.stride);
            self.phase = Phase::Restart;
        }
    }

    #[cold]
    fn report(&mut self, it: &mut Interp, control: &str, cost: &Val, node: Raw, offset: usize) -> LResult<()> {
        let _outside = OutsideAlloc::enter();
        let args = [
            Val::t(),
            Val::string(control),
            Val::from_num(self.seed_1.clone()),
            Val::int(self.i),
            cost.clone(),
            node_term(node, offset),
        ];
        it.funcall_sym("FORMAT", &args)?;
        Ok(())
    }

    /// `search-rewrite-n-rewrites`: apply the rewrite number `value` of the tree.
    fn rewrite_n(&mut self, it: &mut Interp, cp: *mut SearchCtx, node: Raw, offset: usize, mut value: i64) -> LResult<Raw> {
        self.path.clear();
        let mut cur = node;
        'descend: loop {
            for j in offset..node_len(cur) {
                let arg = node_slot(cur, j);
                if is_node(arg) {
                    let a = node_n_rewrites(arg);
                    if a <= value {
                        value -= a;
                    } else {
                        self.path.push((cur, (j - offset) as u32));
                        cur = arg;
                        continue 'descend;
                    }
                }
            }
            break;
        }
        let result = unsafe { call_sample_inf(cp, it, cur, value) }?;
        self.rebuild(it, cp, result, offset)
    }

    /// `search-rewrite-weight`: apply the rewrite found at weight `value`.
    fn rewrite_w(&mut self, it: &mut Interp, cp: *mut SearchCtx, node: Raw, offset: usize, mut value: f32) -> LResult<Raw> {
        self.path.clear();
        let mut cur = node;
        'descend: loop {
            for j in offset..node_len(cur) {
                let arg = node_slot(cur, j);
                if is_node(arg) {
                    let a = node_weight(arg);
                    if a <= value {
                        value -= a;
                    } else {
                        self.path.push((cur, (j - offset) as u32));
                        cur = arg;
                        continue 'descend;
                    }
                }
            }
            break;
        }
        let result = unsafe { call_sample_fin(cp, it, cur, value) }?;
        self.rebuild(it, cp, result, offset)
    }

    /// Put a rewritten subterm back: new nodes along the path to the root.
    #[inline]
    fn rebuild(&mut self, it: &mut Interp, cp: *mut SearchCtx, mut result: Raw, offset: usize) -> LResult<Raw> {
        while let Some((parent, i)) = self.path.pop() {
            let new = unsafe { (*cp).node_replace_arg(parent, i as usize, result, offset) };
            result = unsafe { call_finalize(cp, it, new) }?;
        }
        Ok(result)
    }

    pub fn finish(self) -> Outcome {
        Outcome {
            best_term: self.best_term,
            best_cost: self.best_cost,
            n_accepted: self.n_accepted,
            n_restart: self.n_restart,
            cost_history: self.p.save_cost_history.then_some(self.cost_history),
            full_history: self.p.save_full_history.then_some(self.full_history),
        }
    }
}

/// A non-local exit is leaving the search: what it carries must not depend on the nursery.
fn leave_with_error(it: &mut Interp) {
    let _outside = OutsideAlloc::enter();
    let value = std::mem::take(&mut it.unwind_value);
    it.unwind_value = export_val(value);
    let tag = std::mem::take(&mut it.unwind_tag);
    it.unwind_tag = export_val(tag);
    it.mv.clear();
    it.mv_set = false;
}

impl Outcome {
    /// The inverse of [`to_values`](Outcome::to_values).
    pub fn from_values(values: &[Val]) -> Option<Outcome> {
        let [best_term, best_cost, stats] = values else {
            return None;
        };
        let get = |key: &str| crate::builtins::lists::getf(stats, &Val::keyword(key));
        let cost_history = match get("COST-HISTORY") {
            Some(list) => {
                let mut out = Vec::new();
                for entry in list.iter() {
                    out.push((entry.car().to_num()?.to_i64()?, entry.cadr()));
                }
                Some(out)
            }
            None => None,
        };
        let full_history = get("FULL-HISTORY").map(|list| list.iter().map(|run| run.iter().collect::<Vec<Val>>()).collect());
        Some(Outcome {
            best_term: best_term.clone(),
            best_cost: best_cost.clone(),
            n_accepted: get("N-ACCEPTED")?.to_num()?.to_i64()?,
            n_restart: get("N-RESTART")?.to_num()?.to_i64()?,
            cost_history,
            full_history,
        })
    }

    /// The three values of `stochastic-search`, as a list.
    pub fn to_values(self) -> Vec<Val> {
        let _outside = OutsideAlloc::enter();
        let mut stats = ListBuilder::new();
        stats.push(Val::keyword("N-ACCEPTED"));
        stats.push(Val::int(self.n_accepted));
        stats.push(Val::keyword("N-RESTART"));
        stats.push(Val::int(self.n_restart));
        if let Some(history) = self.cost_history {
            stats.push(Val::keyword("COST-HISTORY"));
            stats.push(Val::list_from(history.into_iter().map(|(t, cost)| Val::list(&[Val::int(t), cost]))));
        }
        if let Some(history) = self.full_history {
            stats.push(Val::keyword("FULL-HISTORY"));
            stats.push(Val::list_from(history.into_iter().map(|run| Val::list(&run))));
        }
        vec![self.best_term, self.best_cost, stats.finish()]
    }
}

// ----- the Lisp function

const KEYS: &[&str] = &[
    "SEED",
    "STRIDE",
    "BETA",
    "SOFT-WALK",
    "SOFT-STALL",
    "HARD-WALK",
    "MAX-STALL",
    "TARGET-COST",
    "MAX-TIME",
    "MAX-RESTART",
    "PROXY-COST",
    "ANALYSES",
    "VERBOSE",
    "SAVE-COST-HISTORY",
    "SAVE-FULL-HISTORY",
    "NPROC",
    "WORKERS",
];

pub struct Keys<'a> {
    plist: &'a [Raw],
}

impl Keys<'_> {
    fn check(&self, it: &mut Interp) -> LResult<()> {
        if self.plist.len() % 2 != 0 {
            return Err(it.program_error("odd number of &KEY arguments"));
        }
        let allow = Symbol::keyword("ALLOW-OTHER-KEYS");
        if self.get("ALLOW-OTHER-KEYS").is_some_and(|v| v != NIL) {
            return Ok(());
        }
        for pair in self.plist.chunks(2) {
            let known = is_symbol(pair[0]) && {
                let s = raw_symbol(pair[0]);
                s == allow || (s.is_keyword() && KEYS.contains(&s.name()))
            };
            if !known {
                return Err(it.program_error(format!(
                    "unknown &KEY argument: {}",
                    crate::printer::raw_to_string(pair[0], true)
                )));
            }
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<Raw> {
        // Comparing names is cheaper than looking the keyword up.
        let named = |key: Raw| {
            is_symbol(key) && {
                let s = raw_symbol(key);
                s.is_keyword() && s.name() == name
            }
        };
        self.plist.chunks_exact(2).find(|pair| named(pair[0])).map(|pair| pair[1])
    }

    fn integer(&self, it: &mut Interp, name: &str, default: i64) -> LResult<Num> {
        match self.get(name) {
            None => Ok(Num::Fix(default)),
            Some(r) => match raw_to_num(r) {
                Some(n) if n.is_integer() => Ok(n),
                _ => Err(it.type_error(r, "INTEGER")),
            },
        }
    }

    fn integer_or_null(&self, it: &mut Interp, name: &str, default: Option<i64>) -> LResult<Option<Num>> {
        match self.get(name) {
            None => Ok(default.map(Num::Fix)),
            Some(NIL) => Ok(None),
            Some(r) => match raw_to_num(r) {
                Some(n) if n.is_integer() => Ok(Some(n)),
                _ => Err(it.type_error(r, "(OR NULL INTEGER)")),
            },
        }
    }

    fn number(&self, it: &mut Interp, name: &str, default: i64) -> LResult<Num> {
        match self.get(name) {
            None => Ok(Num::Fix(default)),
            Some(r) => match raw_to_num(r) {
                Some(n) => Ok(n),
                None => Err(it.type_error(r, "NUMBER")),
            },
        }
    }

    fn flag(&self, name: &str) -> bool {
        self.get(name).is_some_and(|v| v != NIL)
    }
}

/// `(stochastic-search term rule-set cost &key ...)`
fn stochastic_search(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if a.len() < 3 {
        return Err(it.program_error(format!("invalid number of arguments: {} (calling STOCHASTIC-SEARCH)", a.len())));
    }
    // Whatever the search keeps must not live in the nursery of an enclosing search.
    let _outside = OutsideAlloc::enter();
    let term = export_val(Val::from_borrowed(a[0]));
    let rule_set = export_val(Val::from_borrowed(a[1]));
    let cost = export_val(Val::from_borrowed(a[2]));
    let keys = Keys { plist: &a[3..] };
    keys.check(it)?;

    // If the user sets any budget parameter, MAX-RESTART does not default to 64.
    let budget_given = keys.get("TARGET-COST").is_some() || keys.get("MAX-TIME").is_some();
    let default_restart = if budget_given { None } else { Some(64) };

    if keys.get("WORKERS").is_some_and(|w| w != NIL) {
        return super::parallel::search_with_workers(it, &term, &rule_set, &cost, a);
    }
    let nproc = keys.number(it, "NPROC", 1)?;
    if nproc.gt(&Num::Fix(1)) {
        return super::parallel::search_in_parallel(it, &term, &rule_set, &cost, a, &nproc);
    }
    if nproc.num_eq(&Num::Fix(0)) {
        let stats = Val::list(&[Val::keyword("N-ACCEPTED"), Val::fixnum(0), Val::keyword("N-RESTART"), Val::fixnum(0)]);
        return Ok(it.set_values(vec![term, Val::int(INF_COST), stats]));
    }

    let (rules, params) = prepare(it, &rule_set, &cost, &keys, default_restart)?;
    let mut search = Search::new(it, &term, rules, params, FinishFlag::new())?;
    search.run(it, u64::MAX)?;
    let values = search.finish().to_values();
    Ok(it.set_values(values))
}

/// The keyword arguments of `stochastic-search-1`, checked like its declarations do,
/// and the compiled rule set.
pub fn prepare(
    it: &mut Interp,
    rule_set: &Val,
    cost: &Val,
    keys: &Keys,
    default_restart: Option<i64>,
) -> LResult<(Rc<CompiledRuleSet>, Params)> {
    let seed = keys.number(it, "SEED", 0)?;
    let stride = keys.number(it, "STRIDE", 1)?;
    let beta = match keys.get("BETA") {
        None => 2.0,
        Some(r) if is_single(r) => single_value(r),
        Some(r) => return Err(it.type_error(r, "SINGLE-FLOAT")),
    };
    let soft_walk = keys.integer(it, "SOFT-WALK", 0)?;
    let soft_stall = keys.integer_or_null(it, "SOFT-STALL", None)?;
    let hard_walk = match keys.get("HARD-WALK") {
        None => soft_walk.clone(),
        Some(_) => keys.integer(it, "HARD-WALK", 0)?,
    };
    let max_stall = keys.integer_or_null(it, "MAX-STALL", Some(16000))?;
    let max_restart = keys.integer_or_null(it, "MAX-RESTART", default_restart)?;
    let target_cost = keys.get("TARGET-COST").map(Val::from_borrowed).unwrap_or(Val::fixnum(0));
    let proxy_cost = keys.get("PROXY-COST").map(Val::from_borrowed).unwrap_or(cost.clone());
    let analyses = keys.get("ANALYSES").map(Val::from_borrowed).unwrap_or(Val::NIL);

    let alist = analyses_alist(it, cost, &proxy_cost, &export_val(analyses))?;
    let rules = compiled_rule_set(it, rule_set, cost, &export_val(proxy_cost), &alist)?;

    let max_time = match keys.get("MAX-TIME") {
        None | Some(NIL) => None,
        Some(r) => match raw_to_num(r) {
            Some(n) => Some(n.to_f64() * 1e6),
            None => return Err(it.type_error(r, "NUMBER")),
        },
    };
    let params = Params {
        seed,
        stride,
        beta,
        soft_walk: counter(&soft_walk),
        soft_stall: soft_stall.as_ref().map(counter),
        hard_walk: counter(&hard_walk),
        max_stall: max_stall.as_ref().map(counter),
        target_cost: export_val(target_cost),
        max_time,
        max_restart,
        verbose: keys.flag("VERBOSE"),
        save_cost_history: keys.flag("SAVE-COST-HISTORY"),
        save_full_history: keys.flag("SAVE-FULL-HISTORY"),
    };
    Ok((rules, params))
}

impl<'a> Keys<'a> {
    pub fn new(plist: &'a [Raw]) -> Keys<'a> {
        Keys { plist }
    }
}

pub fn install(it: &mut Interp) {
    it.define_native("STOCHASTIC-SEARCH", stochastic_search);
    it.define_native("%PRECOMPILE-RULE-SET", |it, a| {
        if a.len() != 6 {
            return Err(it.program_error("invalid number of arguments (calling %PRECOMPILE-RULE-SET)"));
        }
        let args: Vec<Val> = a.iter().map(|r| Val::from_borrowed(*r)).collect();
        super::compile::precompile(it, &args[0], &args[1], &args[2], &args[3], &args[4], &args[5])
    });
    it.define_native("%COMPILED-PROGRAM-ERROR", |it, a| {
        let message = match a.first().and_then(|r| payload(*r)) {
            Some(Payload::Str(s)) => s.as_str().to_string(),
            _ => "Execution of a form compiled with errors.".to_string(),
        };
        Err(it.err("COMPILED-PROGRAM-ERROR", message))
    });
    it.define_native("GET-RULES-RESOLVE-SYMBOLS", |it, a| {
        if a.len() != 1 {
            return Err(it.program_error("invalid number of arguments (calling GET-RULES-RESOLVE-SYMBOLS)"));
        }
        super::compile::get_rules_resolve_symbols(it, &Val::from_borrowed(a[0]))
    });
    it.define_native("ANALYSES-ALIST", |it, a| {
        if a.len() != 3 {
            return Err(it.program_error("invalid number of arguments (calling ANALYSES-ALIST)"));
        }
        let _outside = OutsideAlloc::enter();
        let args: Vec<Val> = a.iter().map(|r| export_val(Val::from_borrowed(*r))).collect();
        analyses_alist(it, &args[0], &args[1], &args[2])
    });
    // (%dump-rule-set-ir rule-set cost [proxy-cost [analyses]]): the IR of the
    // four functions, for debugging the compilers.
    it.define_native("%DUMP-RULE-SET-IR", |it, a| {
        if a.len() < 2 {
            return Err(it.program_error("invalid number of arguments (calling %DUMP-RULE-SET-IR)"));
        }
        let _outside = OutsideAlloc::enter();
        let name = Val::from_borrowed(a[0]);
        let cost = Val::from_borrowed(a[1]);
        let proxy = a.get(2).map(|r| Val::from_borrowed(*r)).unwrap_or(cost.clone());
        let analyses = a.get(3).map(|r| Val::from_borrowed(*r)).unwrap_or(Val::NIL);
        let alist = analyses_alist(it, &cost, &proxy, &analyses)?;
        let rules = compiled_rule_set(it, &name, &cost, &proxy, &alist)?;
        let mut text = String::new();
        for (label, f) in [
            ("FINALIZE-NODE", &rules.finalize),
            ("SAMPLE-INF-TEMP", &rules.sample_inf),
            ("SAMPLE-FIN-TEMP", &rules.sample_fin),
            ("GET-COST", &rules.get_cost),
        ] {
            if let Some(Payload::Closure(c)) = f.payload() {
                text.push_str(&format!(";;; {} ({} slots)\n{}\n\n", label, c.def.nslots, c.def.body.dump()));
            }
        }
        Ok(Val::string(text))
    });
    it.define_native("GET-RULES", |it, a| {
        if a.len() != 1 {
            return Err(it.program_error("invalid number of arguments (calling GET-RULES)"));
        }
        super::compile::get_rules(it, &Val::from_borrowed(a[0]))
    });
    it.define_native("GET-ANALYSIS", |it, a| {
        if a.len() != 1 {
            return Err(it.program_error("invalid number of arguments (calling GET-ANALYSIS)"));
        }
        super::compile::get_analysis(it, &Val::from_borrowed(a[0]))
    });
}
