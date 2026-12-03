//! Using ggs from Rust.
//!
//! A [`Session`] is one Lisp world: the rule sets, analyses and functions that
//! were defined in it, and the e-graph of `*egraph*`.  Programs are written in
//! the same S-expression language as for the Common Lisp original, and values
//! come back as [`Val`]s.
//!
//! ```
//! use ggs::api::Session;
//! use ggs::value::Val;
//!
//! let mut ggs = Session::new();
//! ggs.eval(
//!     "(defrw* cancel
//!        ((+ (- ?a) ?a) 0)
//!        ((+ ?a ?b) (+ ?b ?a))
//!        ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
//!        ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
//!        ((+ ?a 0) ?a))
//!      (define-analysis (ast-size :merge #'min :bottom +inf-cost+ :type cost)
//!        ((?f ?x ?y) (+ 1 (ast-size ?x) (ast-size ?y)))
//!        ((?f ?x) (+ 1 (ast-size ?x)))
//!        ((?f) 1))
//!      (precompile-stochastic-rule-set cancel ast-size)",
//! )
//! .unwrap();
//! let term = ggs.read("(+ (+ (- x) (+ y (- x))) (+ (- y) x))").unwrap();
//! let found = ggs.stochastic_search(&term, "cancel", "ast-size", &[("max-restart", Val::fixnum(4))]).unwrap();
//! assert_eq!(ggs.print(&found.term), "(- X)");
//! assert_eq!(found.cost.as_fixnum(), Some(2));
//! ```
//!
//! A session belongs to the thread that made it.  Lisp code recurses on the
//! native stack (about two kilobytes for a call of an interpreted function),
//! and a session refuses to go deeper than its stack budget, with a Lisp
//! error instead of a crash.  The budget is most of what is left of the
//! stack of the thread when the session is made, or what
//! [`Session::set_stack_budget`] says; [`with_large_stack`] runs a closure on
//! a thread that has room for deep recursion.

use crate::interp::{Interp, Unwind};
use crate::symbol::Symbol;
use crate::value::*;
use std::fmt;
use std::path::Path;

/// A Lisp error that nobody handled, or another non-local exit that left the
/// evaluated code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    /// The type of the condition, like `SIMPLE-ERROR` or `UNBOUND-VARIABLE`.
    pub condition: String,
    /// What the condition reports.
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}: {}", self.condition, self.message)
    }
}

impl std::error::Error for Error {}

/// What `stochastic-search` returns.
#[derive(Debug, Clone)]
pub struct Search {
    /// The best term found.
    pub term: Val,
    /// Its cost.
    pub cost: Val,
    /// The property list of further information: `:n-accepted`, `:n-restart`,
    /// and `:cost-history` and `:full-history` if they were asked for.
    pub info: Val,
}

impl Search {
    /// A property of [`Search::info`], like `"n-accepted"`.
    pub fn property(&self, name: &str) -> Option<Val> {
        let key = Symbol::keyword(&name.to_uppercase());
        let mut cur = self.info.clone();
        while cur.is_cons() {
            if cur.car().is_sym(key) {
                return Some(cur.cadr());
            }
            cur = cur.cddr();
        }
        None
    }
}

pub struct Session {
    it: Box<Interp>,
}

impl Default for Session {
    fn default() -> Session {
        Session::new()
    }
}

impl Session {
    /// A new Lisp world with ggs loaded, in the package `COMMON-LISP-USER`
    /// (where everything of ggs is accessible).
    pub fn new() -> Session {
        let mut it = Interp::new();
        let budget = match remaining_stack() {
            // Leave room for what the deepest Lisp frame calls natively.
            Some(left) => left - (left / 8).max(256 << 10).min(left / 2),
            None => 1 << 20,
        };
        it.set_stack_budget(budget);
        Session { it }
    }

    /// How much native stack Lisp code may use, counted from the frame that
    /// calls this.  Use it on a thread whose stack is known to be bigger.
    pub fn set_stack_budget(&mut self, bytes: usize) {
        self.it.set_stack_budget(bytes);
    }

    fn error(&mut self, u: Unwind) -> Error {
        if u == Unwind::Error
            && let Some(Payload::Cond(c)) = self.it.unwind_value.payload()
        {
            let e = Error { condition: c.ctype.name().to_string(), message: c.message.borrow().clone() };
            self.it.unwind_value = Val::NIL;
            return e;
        }
        let text = self.it.describe_unwind(u);
        match text.split_once(": ") {
            Some((condition, message)) => Error { condition: condition.to_string(), message: message.to_string() },
            None => Error { condition: "ERROR".to_string(), message: text },
        }
    }

    /// Read and evaluate every form of `source`; the value of the last one.
    pub fn eval(&mut self, source: &str) -> Result<Val, Error> {
        let r = self.it.eval_str(source);
        self.it.mv_set = false;
        r.map_err(|u| self.error(u))
    }

    /// Like [`Session::eval`], with all the values of the last form.
    pub fn eval_values(&mut self, source: &str) -> Result<Vec<Val>, Error> {
        match self.it.eval_str(source) {
            Ok(primary) => Ok(self.it.take_values(primary)),
            Err(u) => Err(self.error(u)),
        }
    }

    /// `load` a source file.
    pub fn load(&mut self, path: impl AsRef<Path>) -> Result<(), Error> {
        let path = path.as_ref().to_string_lossy().into_owned();
        let r = self.it.load_file(&path);
        self.it.mv_set = false;
        r.map(|_| ()).map_err(|u| self.error(u))
    }

    /// Read one object from its printed representation, without evaluating it.
    pub fn read(&mut self, text: &str) -> Result<Val, Error> {
        match crate::reader::Reader::new(text).read() {
            Ok(Some(form)) => Ok(form),
            Ok(None) => Err(Error { condition: "END-OF-FILE".to_string(), message: "nothing to read".to_string() }),
            Err(e) => Err(Error { condition: "READER-ERROR".to_string(), message: e.message }),
        }
    }

    /// The printed representation of a value, as `prin1` writes it.
    pub fn print(&mut self, value: &Val) -> String {
        crate::pprint::to_string(&mut self.it, value, true).unwrap_or_else(|_| crate::printer::prin1_to_string(value))
    }

    /// The printed representation of a value, as `princ` writes it.
    pub fn display(&mut self, value: &Val) -> String {
        crate::pprint::to_string(&mut self.it, value, false).unwrap_or_else(|_| crate::printer::princ_to_string(value))
    }

    /// The symbol that `name` reads as: `"stochastic-search"`, `"my-package::foo"`.
    pub fn symbol(&mut self, name: &str) -> Result<Symbol, Error> {
        let value = self.read(name)?;
        value.as_symbol().ok_or_else(|| Error { condition: "TYPE-ERROR".to_string(), message: format!("{name} is not a symbol") })
    }

    /// A keyword, for the keyword arguments of [`Session::call`].
    pub fn keyword(&self, name: &str) -> Val {
        Val::keyword(&name.to_uppercase())
    }

    /// Call the function that `function` names; all its values.
    pub fn call(&mut self, function: &str, args: &[Val]) -> Result<Vec<Val>, Error> {
        let symbol = self.symbol(function)?;
        let f = match self.it.function_value(symbol) {
            Ok(f) => f,
            Err(u) => return Err(self.error(u)),
        };
        match self.it.apply_mv(&f, args) {
            Ok(primary) => Ok(self.it.take_values(primary)),
            Err(u) => Err(self.error(u)),
        }
    }

    /// `stochastic-search`: look for a term that `rule_set` rewrites `term` to
    /// and that minimises the analysis `cost`.  `options` are the keyword
    /// arguments, like `("max-time", ...)` or `("nproc", ...)`.
    pub fn stochastic_search(&mut self, term: &Val, rule_set: &str, cost: &str, options: &[(&str, Val)]) -> Result<Search, Error> {
        let mut args = vec![term.clone(), Val::sym(self.symbol(rule_set)?), Val::sym(self.symbol(cost)?)];
        for (name, value) in options {
            args.push(self.keyword(name));
            args.push(value.clone());
        }
        let mut values = self.call("stochastic-search", &args)?.into_iter();
        let mut next = || values.next().unwrap_or(Val::NIL);
        Ok(Search { term: next(), cost: next(), info: next() })
    }

    /// May the searches of `:nproc` run in forked processes, in parallel?  That
    /// is off unless a program allows it, because forking is only safe while
    /// no other thread of the process is doing anything; with it off, the
    /// searches take turns in this process and find the same results.  The
    /// setting is for the whole process.
    pub fn allow_fork(&mut self, on: bool) {
        crate::stochastic::parallel::allow_fork(on);
    }

    /// The interpreter itself, for what this API does not cover.
    pub fn interp(&mut self) -> &mut Interp {
        &mut self.it
    }
}

/// How much of the stack of this thread is left below the current frame, if
/// the system can tell.
fn remaining_stack() -> Option<usize> {
    let marker = 0u8;
    let here = &marker as *const u8 as usize;
    let low = stack_low()?;
    (here > low).then(|| here - low)
}

/// The lowest address of the stack of this thread.
#[cfg(target_os = "linux")]
fn stack_low() -> Option<usize> {
    // SAFETY: the attribute object is initialised by pthread_getattr_np and
    // destroyed before it goes out of scope.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return None;
        }
        let mut low: *mut libc::c_void = std::ptr::null_mut();
        let mut size: libc::size_t = 0;
        let (mut guard, mut failed) = (0, false);
        failed |= libc::pthread_attr_getstack(&attr, &mut low, &mut size) != 0;
        failed |= libc::pthread_attr_getguardsize(&attr, &mut guard) != 0;
        libc::pthread_attr_destroy(&mut attr);
        (!failed && size > 0).then(|| low as usize + guard)
    }
}

#[cfg(target_os = "macos")]
fn stack_low() -> Option<usize> {
    // SAFETY: both functions only read the description of the calling thread.
    unsafe {
        let this = libc::pthread_self();
        let high = libc::pthread_get_stackaddr_np(this) as usize;
        let size = libc::pthread_get_stacksize_np(this);
        (size > 0 && high > size).then(|| high - size)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn stack_low() -> Option<usize> {
    None
}

/// Run `f` on a thread with a stack of `bytes` bytes (which the system only
/// commits as far as it is used).  A [`Session`] made in `f` can be given most
/// of that as its stack budget.
pub fn with_large_stack<R: Send + 'static>(bytes: usize, f: impl FnOnce() -> R + Send + 'static) -> R {
    let thread = std::thread::Builder::new().stack_size(bytes).spawn(f).expect("cannot start a thread");
    match thread.join() {
        Ok(r) => r,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}
