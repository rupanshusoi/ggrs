//! The evaluator: symbol cells, the value stack, function calls, conditions.

use crate::ir::*;
use crate::printer::raw_to_string;
use crate::symbol::{Symbol, syms};
use crate::types::TypeSpec;
use crate::value::*;
use std::cell::{RefCell, UnsafeCell};
use std::collections::HashMap;
use std::rc::Rc;

pub type LResult<T> = Result<T, Unwind>;

/// A non-local exit in progress.  Its payload lives in the interpreter
/// (`unwind_value`, `unwind_id`, ...), which keeps `LResult` two words wide.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Unwind {
    /// An error nobody handled; the condition is in `unwind_value`.
    Error,
    ReturnFrom,
    Go,
    Throw,
    /// `muffle-warning`
    Muffle,
}

pub type PrimFn = fn(&mut Interp, &[Raw]) -> LResult<Val>;

pub struct Prim {
    pub name: &'static str,
    pub min: u16,
    pub max: u16,
    pub func: PrimFn,
    pub flags: u8,
}

pub const MANY: u16 = u16::MAX;
/// The primitive neither has side effects nor calls back into the evaluator.
pub const PURE: u8 = 1;

pub type NativeFn = dyn Fn(&mut Interp, &[Raw]) -> LResult<Val>;

pub struct Closure {
    pub def: Rc<LambdaDef>,
    pub caps: Box<[Val]>,
}

pub struct Condition {
    pub ctype: Symbol,
    pub message: RefCell<String>,
    pub slots: RefCell<Vec<(Symbol, Val)>>,
}

pub struct SymCell {
    pub value: Val,
    pub function: Val,
    pub macro_fn: Option<Val>,
    pub plist: Val,
    pub special: bool,
    pub constant: bool,
    pub deftype: Option<Val>,
    /// `(defun (setf name) ...)`: called with the new value first.
    pub setf_fn: Option<Val>,
    /// `defsetf`-style expander: called with the place's argument forms and the value form.
    pub setf_expander: Option<Val>,
    pub symbol_macro: Option<Val>,
}

impl Default for SymCell {
    fn default() -> SymCell {
        SymCell {
            value: Val::unbound(),
            function: Val::unbound(),
            macro_fn: None,
            plist: Val::NIL,
            special: false,
            constant: false,
            deftype: None,
            setf_fn: None,
            setf_expander: None,
            symbol_macro: None,
        }
    }
}

pub struct Handler {
    pub ty: Rc<TypeSpec>,
    pub func: Val,
}

/// The frame of the function being evaluated.
#[derive(Copy, Clone)]
pub struct Frame {
    pub fp: usize,
    pub caps: *const Val,
}

pub struct ConditionInfo {
    pub parents: Vec<Symbol>,
    pub report: Option<Val>,
    /// (slot name, initarg, initform thunk)
    pub slots: Vec<(Symbol, Option<Symbol>, Option<Val>)>,
}

const STACK_SLOTS: usize = 1 << 20;
/// Slots kept back for the handlers of a stack exhaustion.
const STACK_RESERVE: usize = 1 << 14;

pub struct Interp {
    pub cells: Vec<SymCell>,
    pub stack: Vec<Val>,
    /// How many slots of `stack` may be used.
    pub stack_slots: usize,
    pub mv: Vec<Val>,
    pub mv_set: bool,
    pub unwind_value: Val,
    pub unwind_tag: Val,
    pub unwind_id: u64,
    pub unwind_index: u32,
    pub next_id: u64,
    pub handlers: Vec<Handler>,
    pub conditions: HashMap<Symbol, ConditionInfo>,
    pub special_forms: HashMap<Symbol, crate::walker::SpecialForm>,
    pub fn_stack: Vec<Rc<crate::walker::FnCtx>>,
    pub stack_base: usize,
    pub stack_budget: usize,
    pub gensym_counter: u64,
    pub structs: HashMap<Symbol, Rc<crate::builtins::structs::StructInfo>>,
    /// The search in progress on this thread, if any.
    pub search: *mut crate::stochastic::SearchCtx,
    /// Counts the changes of global function definitions.  Machine code that
    /// is specialised on some definitions checks it to notice a redefinition.
    pub fn_epoch: u64,
    /// Is the implementation loaded?  Functions defined from then on are the
    /// program's.
    pub booted: bool,
    /// The functions and macros the program defined, for the pretty printer:
    /// where a macro's `&body` is, -1 for anything else.
    pub user_fbound: HashMap<Symbol, i8>,
    /// The file that is being loaded.
    pub source_file: Option<Rc<str>>,
    /// Where the program's `defun`s and `defmacro`s came from: redefining one
    /// from somewhere else is worth a warning, as in SBCL.
    pub definition_files: HashMap<Symbol, Option<Rc<str>>>,
    pub stochastic: crate::stochastic::StochasticState,
    pub eqsat: crate::eqsat::EqsatState,
    /// Set while the functions of a rule set are compiled: errors during
    /// macroexpansion then surface when the offending form runs.
    pub defer_macro_errors: bool,
    pub start_time: std::time::Instant,
}

fn cell_get(v: &Val) -> Val {
    match v.payload() {
        Some(Payload::Cell(c)) => unsafe { (*c.get()).clone() },
        _ => v.clone(),
    }
}

fn cell_set(cell: &Val, v: Val) {
    if let Some(Payload::Cell(c)) = cell.payload() {
        let v = crate::stochastic::barrier(cell.raw(), v);
        unsafe { *c.get() = v };
    }
}

pub fn new_cell(v: Val) -> Val {
    Val::new_obj(Payload::Cell(UnsafeCell::new(v)))
}

impl Interp {
    pub fn new() -> Box<Interp> {
        let mut interp = Box::new(Interp {
            cells: Vec::new(),
            stack: Vec::with_capacity(STACK_SLOTS + STACK_RESERVE),
            stack_slots: STACK_SLOTS,
            mv: Vec::new(),
            mv_set: false,
            unwind_value: Val::NIL,
            unwind_tag: Val::NIL,
            unwind_id: 0,
            unwind_index: 0,
            next_id: 0,
            handlers: Vec::new(),
            conditions: HashMap::new(),
            special_forms: HashMap::new(),
            fn_stack: Vec::new(),
            stack_base: 0,
            stack_budget: 1 << 20,
            gensym_counter: 0,
            structs: HashMap::new(),
            booted: false,
            user_fbound: HashMap::new(),
            source_file: None,
            definition_files: HashMap::new(),
            search: std::ptr::null_mut(),
            fn_epoch: 0,
            stochastic: Default::default(),
            eqsat: Default::default(),
            defer_macro_errors: false,
            start_time: std::time::Instant::now(),
        });
        let marker = 0u8;
        interp.stack_base = &marker as *const u8 as usize;
        crate::walker::install_special_forms(&mut interp);
        crate::builtins::install(&mut interp);
        interp
    }

    /// Declare how much native stack the evaluator may use from the current depth on.
    pub fn set_stack_budget(&mut self, bytes: usize) {
        let marker = 0u8;
        self.stack_base = &marker as *const u8 as usize;
        self.stack_budget = bytes;
    }

    #[inline(always)]
    pub fn cell(&mut self, s: Symbol) -> &mut SymCell {
        let id = s.id();
        if id >= self.cells.len() {
            self.cells.resize_with(id + 1, SymCell::default);
        }
        &mut self.cells[id]
    }

    pub fn symbol_value(&mut self, s: Symbol) -> Option<Val> {
        if s.is_keyword() {
            return Some(Val::sym(s));
        }
        let v = &self.cell(s).value;
        if v.is_unbound() { None } else { Some(v.clone()) }
    }

    pub fn set_symbol_value(&mut self, s: Symbol, v: Val) {
        let v = crate::stochastic::barrier(NIL, v);
        self.cell(s).value = v;
        if s == syms().package_var {
            self.sync_package();
        }
    }

    /// Tell the reader and the printer what `*package*` is now.
    pub fn sync_package(&mut self) {
        let v = self.cell(syms().package_var).value.clone();
        crate::symbol::package::set_current(crate::builtins::packages::package_id(&v));
    }

    pub fn defvar(&mut self, name: &str, v: Val) {
        let s = Symbol::intern(name);
        let c = self.cell(s);
        c.value = v;
        c.special = true;
    }

    pub fn defconstant(&mut self, name: &str, v: Val) {
        let s = Symbol::intern(name);
        let c = self.cell(s);
        c.value = v;
        c.special = true;
        c.constant = true;
    }

    pub fn function_value(&mut self, s: Symbol) -> LResult<Val> {
        let f = &self.cell(s).function;
        if f.is_unbound() {
            return Err(self.err("UNDEFINED-FUNCTION", format!("The function {} is undefined.", s.name())));
        }
        Ok(f.clone())
    }

    pub fn set_function(&mut self, s: Symbol, f: Val) {
        let f = crate::stochastic::export_val(f);
        self.fn_epoch += 1;
        if self.booted {
            self.user_fbound.insert(s, -1);
        }
        let c = self.cell(s);
        c.function = f;
        c.macro_fn = None;
    }

    pub fn define_native(&mut self, name: &str, f: impl Fn(&mut Interp, &[Raw]) -> LResult<Val> + 'static) {
        let v = Val::new_obj(Payload::Native(Box::new(f)));
        self.set_function(Symbol::intern(name), v);
    }

    pub fn gensym(&mut self, prefix: &str) -> Symbol {
        self.gensym_counter += 1;
        Symbol::uninterned(&format!("{}{}", prefix, self.gensym_counter))
    }

    // ----- conditions

    pub fn condition_subtype_p(&self, ctype: Symbol, ancestor: Symbol) -> bool {
        if ctype == ancestor {
            return true;
        }
        match self.conditions.get(&ctype) {
            Some(info) => info.parents.iter().any(|p| self.condition_subtype_p(*p, ancestor)),
            None => false,
        }
    }

    pub fn make_condition(&mut self, ctype: Symbol, message: String, slots: Vec<(Symbol, Val)>) -> Val {
        let slots = slots.into_iter().map(|(k, v)| (k, crate::stochastic::export_val(v))).collect();
        Val::new_obj(Payload::Cond(Box::new(Condition { ctype, message: RefCell::new(message), slots: RefCell::new(slots) })))
    }

    /// Run the applicable handlers.  Returns `Err` if one of them transfers control.
    pub fn signal(&mut self, cond: &Val) -> LResult<()> {
        let mut i = self.handlers.len();
        while i > 0 {
            i -= 1;
            if i >= self.handlers.len() {
                continue;
            }
            let ty = self.handlers[i].ty.clone();
            let func = self.handlers[i].func.clone();
            if crate::types::typep(self, cond.raw(), &ty)? {
                // The handler runs with only the older handlers visible.
                let saved: Vec<Handler> = self.handlers.drain(i..).collect();
                let r = self.apply(&func, std::slice::from_ref(cond));
                self.handlers.truncate(i);
                self.handlers.extend(saved);
                r?;
            }
        }
        Ok(())
    }

    /// Signal an error condition; the result is the unwind to propagate.
    pub fn signal_error(&mut self, cond: Val) -> Unwind {
        match self.signal(&cond) {
            Err(u) => u,
            Ok(()) => {
                self.unwind_value = cond;
                Unwind::Error
            }
        }
    }

    pub fn err(&mut self, ctype: &str, message: impl Into<String>) -> Unwind {
        let c = self.make_condition(Symbol::intern(ctype), message.into(), vec![]);
        self.signal_error(c)
    }

    pub fn make_error(&mut self, message: &str) -> Unwind {
        self.err("SIMPLE-ERROR", message)
    }

    pub fn error(&mut self, message: impl Into<String>) -> Unwind {
        self.err("SIMPLE-ERROR", message)
    }

    pub fn program_error(&mut self, message: impl Into<String>) -> Unwind {
        self.err("SIMPLE-PROGRAM-ERROR", message)
    }

    pub fn type_error(&mut self, datum: Raw, expected: &str) -> Unwind {
        let msg = format!("The value {} is not of type {}", raw_to_string(datum, true), expected);
        self.err("SIMPLE-TYPE-ERROR", msg)
    }

    /// Signal a warning.  Unless a handler muffles it, it is printed to `*error-output*`.
    pub fn warn(&mut self, cond: Val) -> LResult<()> {
        match self.signal(&cond) {
            Err(Unwind::Muffle) => Ok(()),
            Err(u) => Err(u),
            Ok(()) => {
                let label = match cond.payload() {
                    Some(Payload::Cond(c))
                        if self.condition_subtype_p(c.ctype, Symbol::intern("STYLE-WARNING"))
                            && c.ctype.name() != "REDEFINITION-WARNING" =>
                    {
                        "STYLE-WARNING"
                    }
                    _ => "WARNING",
                };
                // As SBCL's `warn` prints it.
                let stream = self.cell(syms().error_output).value.clone();
                let label = Val::sym(Symbol::intern(label));
                crate::builtins::format::format_stream(self, &stream, "~&~@<~S: ~3i~:_~A~:>~%", &[label, cond])?;
                crate::builtins::io::write_to_designator(self, syms().error_output, "", true)
            }
        }
    }

    /// `defun` or `defmacro` defines `s`, in code that came from `file`.  SBCL
    /// warns when that replaces a definition from somewhere else.
    pub fn note_definition(&mut self, s: Symbol, definer: &str, file: Option<Rc<str>>) -> LResult<()> {
        if !self.booted {
            return Ok(());
        }
        let Some(old) = self.definition_files.insert(s, file.clone()) else {
            return Ok(());
        };
        if matches!((&old, &file), (Some(a), Some(b)) if a == b) {
            return Ok(());
        }
        let message = format!("redefining {} in {}", crate::pprint::symbol_with_prefix(s), definer);
        self.warn_simple("REDEFINITION-WARNING", message)
    }

    pub fn warn_simple(&mut self, ctype: &str, message: String) -> LResult<()> {
        let c = self.make_condition(Symbol::intern(ctype), message, vec![]);
        self.warn(c)
    }

    /// Describe the pending unwind for a top-level report.
    pub fn describe_unwind(&mut self, u: Unwind) -> String {
        match u {
            Unwind::Error => {
                let c = std::mem::take(&mut self.unwind_value);
                match c.payload() {
                    Some(Payload::Cond(cond)) => format!("{}: {}", cond.ctype.name(), cond.message.borrow()),
                    _ => format!("error: {}", crate::printer::princ_to_string(&c)),
                }
            }
            Unwind::ReturnFrom => "CONTROL-ERROR: attempt to RETURN-FROM a block that no longer exists".into(),
            Unwind::Go => "CONTROL-ERROR: attempt to GO to a tag that no longer exists".into(),
            Unwind::Throw => format!(
                "CONTROL-ERROR: attempt to THROW to a tag that does not exist: {}",
                crate::printer::prin1_to_string(&self.unwind_tag)
            ),
            Unwind::Muffle => "CONTROL-ERROR: no MUFFLE-WARNING restart is active".into(),
        }
    }

    // ----- the value stack

    #[inline(always)]
    fn push(&mut self, v: Val) -> LResult<()> {
        if self.stack.len() >= self.stack_slots {
            return Err(self.stack_exhausted());
        }
        self.stack.push(v);
        Ok(())
    }

    /// The control stack is exhausted: signal a `storage-condition`.  Its
    /// handlers run on top of that stack, so (like SBCL lifting its guard
    /// page) they get a reserve while the condition is signalled.
    #[cold]
    pub fn stack_exhausted(&mut self) -> Unwind {
        let saved = (self.stack_slots, self.stack_budget);
        if self.stack_slots < self.stack.capacity() {
            self.stack_slots = self.stack.capacity();
            self.stack_budget += self.stack_budget / 8;
        }
        let u = self.err("STORAGE-CONDITION", "Control stack exhausted");
        (self.stack_slots, self.stack_budget) = saved;
        u
    }

    /// The lowest address the control stack may reach.
    pub fn stack_limit(&self) -> usize {
        self.stack_base.saturating_sub(self.stack_budget)
    }

    #[inline]
    fn eval_args(&mut self, args: &[Ir], fr: Frame) -> LResult<usize> {
        let base = self.stack.len();
        for a in args {
            let r = match self.eval(a, fr) {
                Ok(v) => self.push(v),
                Err(e) => Err(e),
            };
            if let Err(e) = r {
                self.stack.truncate(base);
                return Err(e);
            }
        }
        self.mv_set = false;
        Ok(base)
    }

    #[inline(always)]
    fn args_slice(&self, base: usize, n: usize) -> &'static [Raw] {
        // The stack never reallocates, and the callee only pushes above these slots.
        unsafe { std::slice::from_raw_parts(self.stack.as_ptr().add(base) as *const Raw, n) }
    }

    #[inline(always)]
    fn init_var(&mut self, fp: usize, var: &VarInfo, v: Val) {
        let v = if var.boxed() { new_cell(v) } else { v };
        self.stack[fp + var.slot as usize] = v;
    }

    // ----- multiple values

    /// Return several values from a primitive.
    pub fn set_values(&mut self, vals: Vec<Val>) -> Val {
        let primary = vals.first().cloned().unwrap_or(Val::NIL);
        self.mv = vals;
        self.mv_set = true;
        primary
    }

    pub fn values2(&mut self, a: Val, b: Val) -> Val {
        self.mv.clear();
        self.mv.push(a.clone());
        self.mv.push(b);
        self.mv_set = true;
        a
    }

    /// All the values of the form just evaluated, given its primary value.
    pub fn take_values(&mut self, primary: Val) -> Vec<Val> {
        if self.mv_set {
            self.mv_set = false;
            std::mem::take(&mut self.mv)
        } else {
            vec![primary]
        }
    }

    // ----- calls

    /// Call `f`, giving its primary value.
    pub fn apply(&mut self, f: &Val, args: &[Val]) -> LResult<Val> {
        let r = self.apply_mv(f, args);
        self.mv_set = false;
        r
    }

    pub fn apply_raw(&mut self, f: Raw, args: &[Raw]) -> LResult<Val> {
        let r = self.apply_raw_mv(f, args);
        self.mv_set = false;
        r
    }

    /// Call `f`, leaving all of its values in place for the caller of the caller.
    pub fn apply_mv(&mut self, f: &Val, args: &[Val]) -> LResult<Val> {
        let base = self.stack.len();
        if base + args.len() > self.stack_slots {
            return Err(self.stack_exhausted());
        }
        for a in args {
            self.stack.push(a.clone());
        }
        self.mv_set = false;
        self.call_function(f.raw(), base, args.len())
    }

    pub fn apply_raw_mv(&mut self, f: Raw, args: &[Raw]) -> LResult<Val> {
        let base = self.stack.len();
        if base + args.len() > self.stack_slots {
            return Err(self.stack_exhausted());
        }
        for a in args {
            self.stack.push(Val::from_borrowed(*a));
        }
        self.mv_set = false;
        self.call_function(f, base, args.len())
    }

    pub fn funcall1(&mut self, f: &Val, a: &Val) -> LResult<Val> {
        self.apply(f, std::slice::from_ref(a))
    }

    pub fn funcall_sym(&mut self, name: &str, args: &[Val]) -> LResult<Val> {
        let f = self.function_value(Symbol::intern(name))?;
        self.apply(&f, args)
    }

    /// Call `f` on the `nargs` values at `base` of the stack; pops them.
    pub fn call_function(&mut self, f: Raw, base: usize, nargs: usize) -> LResult<Val> {
        match payload(f) {
            Some(Payload::Closure(c)) => {
                let c: *const Closure = c;
                // The caller keeps the function object alive for the duration of the call.
                self.call_closure(unsafe { &*c }, base, nargs)
            }
            Some(Payload::Prim(p)) => {
                if nargs < p.min as usize || (p.max != MANY && nargs > p.max as usize) {
                    self.stack.truncate(base);
                    return Err(self.program_error(format!(
                        "invalid number of arguments: {} (calling {})",
                        nargs, p.name
                    )));
                }
                let r = (p.func)(self, self.args_slice(base, nargs));
                self.stack.truncate(base);
                r
            }
            Some(Payload::Native(n)) => {
                let n: *const NativeFn = &**n;
                let r = unsafe { (*n)(self, self.args_slice(base, nargs)) };
                self.stack.truncate(base);
                r
            }
            _ => {
                if is_symbol(f) {
                    let s = raw_symbol(f);
                    let g = self.cell(s).function.clone();
                    if !g.is_unbound() {
                        return self.call_function(g.raw(), base, nargs);
                    }
                    self.stack.truncate(base);
                    return Err(self.err("UNDEFINED-FUNCTION", format!("The function {} is undefined.", s.name())));
                }
                self.stack.truncate(base);
                Err(self.type_error(f, "FUNCTION"))
            }
        }
    }

    fn call_closure(&mut self, c: &Closure, base: usize, nargs: usize) -> LResult<Val> {
        let def = &*c.def;
        let fr = Frame { fp: base, caps: c.caps.as_ptr() };
        let top = base + def.nslots as usize;
        if top > self.stack_slots {
            self.stack.truncate(base);
            return Err(self.stack_exhausted());
        }
        {
            let marker = 0u8;
            let here = &marker as *const u8 as usize;
            if self.stack_base.wrapping_sub(here) > self.stack_budget && self.stack_base > here {
                self.stack.truncate(base);
                return Err(self.stack_exhausted());
            }
        }
        if def.is_simple() {
            if nargs != def.required.len() {
                self.stack.truncate(base);
                return Err(self.arg_count_error(def, nargs));
            }
            self.stack.resize(top, Val::NIL);
        } else if let Err(e) = self.bind_complex(def, fr, nargs) {
            self.stack.truncate(base);
            return Err(e);
        }
        let boxed = def.boxed_params.get_or_init(|| {
            def.required.iter().filter(|v| v.boxed()).map(|v| v.slot).collect::<Vec<u32>>().into_boxed_slice()
        });
        for &slot in boxed.iter() {
            let i = base + slot as usize;
            let v = std::mem::take(&mut self.stack[i]);
            self.stack[i] = new_cell(v);
        }
        let r = self.eval(&def.body, fr);
        self.stack.truncate(base);
        r
    }

    #[cold]
    fn arg_count_error(&mut self, def: &LambdaDef, nargs: usize) -> Unwind {
        let name = def.name.map(|n| n.name().to_string()).unwrap_or_else(|| "a lambda".into());
        self.program_error(format!("invalid number of arguments: {} (calling {})", nargs, name))
    }

    fn bind_complex(&mut self, def: &LambdaDef, fr: Frame, nargs: usize) -> LResult<()> {
        let base = fr.fp;
        let nreq = def.required.len();
        if nargs < nreq {
            return Err(self.arg_count_error(def, nargs));
        }
        let extra: Vec<Val> = self.stack.drain(base + nreq..).collect();
        self.stack.resize(base + def.nslots as usize, Val::NIL);
        let nopt = def.optional.len();
        if extra.len() > nopt && def.rest.is_none() && !def.has_key {
            return Err(self.arg_count_error(def, nargs));
        }
        for (i, o) in def.optional.iter().enumerate() {
            let supplied = i < extra.len();
            let v = if supplied {
                extra[i].clone()
            } else {
                match &o.default {
                    Some(ir) => {
                        let v = self.eval(ir, fr)?;
                        self.mv_set = false;
                        v
                    }
                    None => Val::NIL,
                }
            };
            self.init_var(base, &o.var, v);
            if let Some(s) = &o.supplied {
                self.init_var(base, s, Val::bool(supplied));
            }
        }
        let rest: &[Val] = if extra.len() > nopt { &extra[nopt..] } else { &[] };
        if let Some(r) = &def.rest {
            self.init_var(base, r, Val::list(rest));
        }
        if def.has_key {
            if rest.len() % 2 != 0 {
                return Err(self.program_error("odd number of &KEY arguments"));
            }
            let allow_kw = Symbol::keyword("ALLOW-OTHER-KEYS");
            let mut allow = def.allow_other_keys;
            for pair in rest.chunks(2) {
                if pair[0].is_sym(allow_kw) && pair[1].truthy() {
                    allow = true;
                }
            }
            if !allow {
                for pair in rest.chunks(2) {
                    let known = pair[0].as_symbol().is_some_and(|k| k == allow_kw || def.keys.iter().any(|kp| kp.key == k));
                    if !known {
                        return Err(self.program_error(format!(
                            "unknown &KEY argument: {}",
                            crate::printer::prin1_to_string(&pair[0])
                        )));
                    }
                }
            }
            for kp in &def.keys {
                let found = rest.chunks(2).find(|pair| pair[0].is_sym(kp.key));
                let supplied = found.is_some();
                let v = match found {
                    Some(pair) => pair[1].clone(),
                    None => match &kp.default {
                        Some(ir) => {
                            let v = self.eval(ir, fr)?;
                            self.mv_set = false;
                            v
                        }
                        None => Val::NIL,
                    },
                };
                self.init_var(base, &kp.var, v);
                if let Some(s) = &kp.supplied {
                    self.init_var(base, s, Val::bool(supplied));
                }
            }
        }
        Ok(())
    }

    fn make_closure(&mut self, def: &Rc<LambdaDef>, fr: Frame) -> Val {
        let caps: Vec<Val> = def
            .captures
            .iter()
            .map(|c| match c {
                Capture::Local(var) => self.stack[fr.fp + var.slot as usize].clone(),
                Capture::Outer(i) => unsafe { (*fr.caps.add(*i as usize)).clone() },
            })
            .collect();
        Val::new_obj(Payload::Closure(Closure { def: def.clone(), caps: caps.into_boxed_slice() }))
    }

    #[inline(always)]
    fn var_ref_id(&self, r: &VarRef, fr: Frame) -> u64 {
        let v = match r {
            VarRef::Local(var) => self.stack[fr.fp + var.slot as usize].raw(),
            VarRef::Captured(i) => unsafe { (*fr.caps.add(*i as usize)).raw() },
        };
        fixnum_value(v) as u64
    }

    // ----- the evaluator

    pub fn eval(&mut self, ir: &Ir, fr: Frame) -> LResult<Val> {
        match ir {
            Ir::Const(v) => Ok(v.clone()),
            Ir::Local(var) => {
                let v = &self.stack[fr.fp + var.slot as usize];
                Ok(if var.boxed() { cell_get(v) } else { v.clone() })
            }
            Ir::Captured(i, var) => {
                let v = unsafe { &*fr.caps.add(*i as usize) };
                Ok(if var.boxed() { cell_get(v) } else { v.clone() })
            }
            Ir::Global(s) => {
                let v = &self.cell(*s).value;
                if v.is_unbound() {
                    return Err(self.err("UNBOUND-VARIABLE", format!("The variable {} is unbound.", s.name())));
                }
                Ok(v.clone())
            }
            Ir::SetLocal(var, x) => {
                let v = self.eval(x, fr)?;
                self.mv_set = false;
                let i = fr.fp + var.slot as usize;
                if var.boxed() {
                    cell_set(&self.stack[i], v.clone());
                } else {
                    self.stack[i] = v.clone();
                }
                Ok(v)
            }
            Ir::SetCaptured(i, _, x) => {
                let v = self.eval(x, fr)?;
                self.mv_set = false;
                cell_set(unsafe { &*fr.caps.add(*i as usize) }, v.clone());
                Ok(v)
            }
            Ir::SetGlobal(s, x) => {
                let v = self.eval(x, fr)?;
                self.mv_set = false;
                self.set_symbol_value(*s, v.clone());
                Ok(v)
            }
            Ir::Bind(var, x) => {
                let v = self.eval(x, fr)?;
                self.mv_set = false;
                self.init_var(fr.fp, var, v);
                Ok(Val::NIL)
            }
            Ir::DynBind(s, init, body) => {
                let v = self.eval(init, fr)?;
                self.mv_set = false;
                let v = crate::stochastic::barrier(NIL, v);
                let old = std::mem::replace(&mut self.cell(*s).value, v);
                let package = *s == syms().package_var;
                if package {
                    self.sync_package();
                }
                let r = self.eval(body, fr);
                self.cell(*s).value = old;
                if package {
                    self.sync_package();
                }
                r
            }
            Ir::If(c, a, b) => {
                let t = self.eval(c, fr)?;
                self.mv_set = false;
                if t.truthy() { self.eval(a, fr) } else { self.eval(b, fr) }
            }
            Ir::Progn(xs) => {
                let Some((last, init)) = xs.split_last() else {
                    return Ok(Val::NIL);
                };
                for x in init {
                    self.eval(x, fr)?;
                }
                self.mv_set = false;
                self.eval(last, fr)
            }
            Ir::CallPrim(p, args) => {
                let base = self.eval_args(args, fr)?;
                let r = (p.func)(self, self.args_slice(base, args.len()));
                self.stack.truncate(base);
                r
            }
            Ir::CallGlobal(s, args) => {
                let base = self.eval_args(args, fr)?;
                let f = self.cell(*s).function.clone();
                if f.is_unbound() {
                    self.stack.truncate(base);
                    return Err(self.err("UNDEFINED-FUNCTION", format!("The function {} is undefined.", s.name())));
                }
                self.call_function(f.raw(), base, args.len())
            }
            Ir::Funcall(f, args) => {
                let f = self.eval(f, fr)?;
                let base = self.eval_args(args, fr)?;
                self.call_function(f.raw(), base, args.len())
            }
            Ir::Lambda(def) => Ok(self.make_closure(def, fr)),
            Ir::Function(s) => self.function_value(*s),
            Ir::Block(var, body) => {
                self.next_id += 1;
                let id = self.next_id;
                self.stack[fr.fp + var.slot as usize] = Val::fixnum(id as i64);
                match self.eval(body, fr) {
                    Err(Unwind::ReturnFrom) if self.unwind_id == id => Ok(std::mem::take(&mut self.unwind_value)),
                    r => r,
                }
            }
            Ir::ReturnFrom(r, x) => {
                let id = self.var_ref_id(r, fr);
                self.mv_set = false;
                let v = self.eval(x, fr)?;
                self.unwind_value = v;
                self.unwind_id = id;
                Err(Unwind::ReturnFrom)
            }
            Ir::Tagbody(var, stmts, tags) => {
                self.next_id += 1;
                let id = self.next_id;
                self.stack[fr.fp + var.slot as usize] = Val::fixnum(id as i64);
                let mut pc = 0;
                while pc < stmts.len() {
                    match self.eval(&stmts[pc], fr) {
                        Ok(_) => pc += 1,
                        Err(Unwind::Go) if self.unwind_id == id => pc = tags[self.unwind_index as usize] as usize,
                        Err(e) => return Err(e),
                    }
                }
                self.mv_set = false;
                Ok(Val::NIL)
            }
            Ir::Go(r, index) => {
                self.unwind_id = self.var_ref_id(r, fr);
                self.unwind_index = *index;
                Err(Unwind::Go)
            }
            Ir::Catch(tag, body) => {
                let tag = self.eval(tag, fr)?;
                match self.eval(body, fr) {
                    Err(Unwind::Throw) if self.unwind_tag == tag => {
                        self.unwind_tag = Val::NIL;
                        Ok(std::mem::take(&mut self.unwind_value))
                    }
                    r => r,
                }
            }
            Ir::Throw(tag, x) => {
                let tag = self.eval(tag, fr)?;
                self.mv_set = false;
                let v = self.eval(x, fr)?;
                self.unwind_tag = tag;
                self.unwind_value = v;
                Err(Unwind::Throw)
            }
            Ir::UnwindProtect(body, cleanup) => {
                let r = self.eval(body, fr);
                let saved = (
                    std::mem::take(&mut self.unwind_value),
                    std::mem::take(&mut self.unwind_tag),
                    self.unwind_id,
                    self.unwind_index,
                    std::mem::take(&mut self.mv),
                    self.mv_set,
                );
                let c = self.eval(cleanup, fr);
                if let Err(e) = c {
                    return Err(e);
                }
                (self.unwind_value, self.unwind_tag, self.unwind_id, self.unwind_index, self.mv, self.mv_set) = saved;
                r
            }
            Ir::MvCall(f, forms) => {
                let f = self.eval(f, fr)?;
                let base = self.stack.len();
                for form in forms {
                    self.mv_set = false;
                    let r = match self.eval(form, fr) {
                        Ok(v) => {
                            let vals = self.take_values(v);
                            let mut r = Ok(());
                            for v in vals {
                                r = self.push(v);
                                if r.is_err() {
                                    break;
                                }
                            }
                            r
                        }
                        Err(e) => Err(e),
                    };
                    if let Err(e) = r {
                        self.stack.truncate(base);
                        return Err(e);
                    }
                }
                self.mv_set = false;
                let n = self.stack.len() - base;
                self.call_function(f.raw(), base, n)
            }
            Ir::MvProg1(first, rest) => {
                self.mv_set = false;
                let v = self.eval(first, fr)?;
                let saved_set = self.mv_set;
                let saved = if saved_set { std::mem::take(&mut self.mv) } else { Vec::new() };
                self.eval(rest, fr)?;
                self.mv = saved;
                self.mv_set = saved_set;
                Ok(v)
            }
            Ir::MvBind(vars, form) => {
                self.mv_set = false;
                let v = self.eval(form, fr)?;
                if self.mv_set {
                    self.mv_set = false;
                    let vals = std::mem::take(&mut self.mv);
                    for (i, var) in vars.iter().enumerate() {
                        self.init_var(fr.fp, var, vals.get(i).cloned().unwrap_or(Val::NIL));
                    }
                    self.mv = vals;
                    self.mv.clear();
                } else {
                    for (i, var) in vars.iter().enumerate() {
                        self.init_var(fr.fp, var, if i == 0 { v.clone() } else { Val::NIL });
                    }
                }
                Ok(Val::NIL)
            }
            Ir::The(_, x) => self.eval(x, fr),
            Ir::HandlerBind(hs, body) => {
                let n = self.handlers.len();
                let mut new = Vec::with_capacity(hs.len());
                for (ty, h) in hs {
                    let func = self.eval(h, fr)?;
                    new.push(Handler { ty: ty.clone(), func });
                }
                // The first handler of a cluster is tried first: push in reverse.
                new.reverse();
                self.handlers.extend(new);
                self.mv_set = false;
                let r = self.eval(body, fr);
                self.handlers.truncate(n);
                r
            }
            Ir::MakeNode(offset, fsym, items) => crate::stochastic::eval_make_node(self, *offset, fsym, items, fr),
            Ir::ForArgs(node, offset, arg, index, body) => {
                crate::stochastic::eval_for_args(self, node, *offset, arg, index.as_deref(), body, fr)
            }
            Ir::CallFinalize(x) => {
                let node = self.eval(x, fr)?;
                self.mv_set = false;
                crate::stochastic::eval_call_finalize(self, node)
            }
        }
    }

    /// Store into a frame variable from outside the evaluator proper.
    pub fn store_var(&mut self, fr: Frame, var: &VarInfo, v: Val) {
        self.init_var(fr.fp, var, v);
    }

    // ----- top level

    /// Evaluate a form as if typed at the top level.
    pub fn eval_form(&mut self, form: &Val) -> LResult<Val> {
        let form = crate::stochastic::with_outside_alloc(|| crate::stochastic::export_val(form.clone()));
        let expanded = self.macroexpand_toplevel(&form)?;
        if expanded.is_cons() {
            let head = expanded.car();
            let w = syms();
            if head.is_sym(w.progn) {
                let mut last = Val::NIL;
                for sub in expanded.cdr().iter() {
                    last = self.eval_form(&sub)?;
                }
                return Ok(last);
            }
        }
        let def = self.walk_toplevel(&expanded)?;
        self.mv_set = false;
        let base = self.stack.len();
        let clo = Closure { def, caps: Box::new([]) };
        self.call_closure(&clo, base, 0)
    }

    /// Read and evaluate every form in `text`; the value of the last one is returned.
    pub fn eval_str(&mut self, text: &str) -> LResult<Val> {
        let mut reader = crate::reader::Reader::new(text);
        let mut last = Val::NIL;
        loop {
            match reader.read() {
                Ok(Some(form)) => last = self.eval_form(&form)?,
                Ok(None) => return Ok(last),
                Err(e) => return Err(self.err("READER-ERROR", e.message)),
            }
        }
    }

    pub fn load_file(&mut self, path: &str) -> LResult<Val> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => return Err(self.err("FILE-ERROR", format!("Cannot load {}: {}", path, e))),
        };
        // `load` binds `*package*`.
        let package = self.cell(syms().package_var).value.clone();
        let in_cl_user = crate::pprint::in_cl_user();
        let outer = self.source_file.replace(Rc::from(path));
        let r = self.eval_str(&text);
        self.source_file = outer;
        self.cell(syms().package_var).value = package;
        crate::pprint::set_in_cl_user(in_cl_user);
        self.sync_package();
        r?;
        Ok(Val::t())
    }
}

/// Convenience for primitives: an owned view of argument `i`.
#[inline(always)]
pub fn arg(args: &[Raw], i: usize) -> Val {
    Val::from_borrowed(args[i])
}
