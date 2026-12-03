//! The intermediate representation shared by the interpreter and the JIT.
//!
//! The walker ([`crate::walker`]) macroexpands a form and resolves its
//! variables, producing a tree of [`Ir`] nodes.  The interpreter evaluates the
//! tree directly; the stochastic backend compiles the trees of a rule set to
//! machine code.

use crate::interp::Prim;
use crate::symbol::Symbol;
use crate::types::TypeSpec;
use crate::value::Val;
use std::cell::{Cell, OnceCell, RefCell};
use std::rc::Rc;

/// A lexical variable.  It lives in a frame slot of the function that binds it.
pub struct VarInfo {
    pub name: Symbol,
    pub slot: u32,
    pub assigned: Cell<bool>,
    pub captured: Cell<bool>,
    /// Declared type, if any.
    pub ty: RefCell<Option<Rc<TypeSpec>>>,
}

impl VarInfo {
    /// A variable that is both captured by a closure and assigned lives in a heap cell.
    #[inline(always)]
    pub fn boxed(&self) -> bool {
        self.assigned.get() && self.captured.get()
    }
}

/// Where a closure finds the value of a variable it captures, when it is created.
pub enum Capture {
    /// A slot of the creating function's frame.
    Local(Rc<VarInfo>),
    /// A captured value of the creating function's own closure.
    Outer(u32),
}

pub struct OptParam {
    pub var: Rc<VarInfo>,
    pub default: Option<Ir>,
    pub supplied: Option<Rc<VarInfo>>,
}

pub struct KeyParam {
    pub key: Symbol,
    pub var: Rc<VarInfo>,
    pub default: Option<Ir>,
    pub supplied: Option<Rc<VarInfo>>,
}

pub struct LambdaDef {
    pub name: Option<Symbol>,
    pub required: Vec<Rc<VarInfo>>,
    pub optional: Vec<OptParam>,
    pub rest: Option<Rc<VarInfo>>,
    pub keys: Vec<KeyParam>,
    pub has_key: bool,
    pub allow_other_keys: bool,
    pub nslots: u32,
    pub captures: Vec<Capture>,
    pub body: Ir,
    /// Slots of required parameters that live in cells (computed on first call).
    pub boxed_params: OnceCell<Box<[u32]>>,
}

impl LambdaDef {
    pub fn is_simple(&self) -> bool {
        self.optional.is_empty() && self.rest.is_none() && !self.has_key
    }
}

/// How a block or tagbody instance is located from a `return-from` or `go`.
pub enum VarRef {
    Local(Rc<VarInfo>),
    Captured(u32),
}

pub enum Ir {
    Const(Val),
    Local(Rc<VarInfo>),
    Captured(u32, Rc<VarInfo>),
    Global(Symbol),
    SetLocal(Rc<VarInfo>, Box<Ir>),
    SetCaptured(u32, Rc<VarInfo>, Box<Ir>),
    SetGlobal(Symbol, Box<Ir>),
    /// Initialise a fresh binding.  Evaluates to NIL.
    Bind(Rc<VarInfo>, Box<Ir>),
    /// Bind a special variable around the body.
    DynBind(Symbol, Box<Ir>, Box<Ir>),
    If(Box<Ir>, Box<Ir>, Box<Ir>),
    Progn(Vec<Ir>),
    CallPrim(&'static Prim, Vec<Ir>),
    CallGlobal(Symbol, Vec<Ir>),
    Funcall(Box<Ir>, Vec<Ir>),
    Lambda(Rc<LambdaDef>),
    /// `#'name` for a global function.
    Function(Symbol),
    Block(Rc<VarInfo>, Box<Ir>),
    ReturnFrom(VarRef, Box<Ir>),
    /// Statements and, for each tag, the index of the statement it precedes.
    Tagbody(Rc<VarInfo>, Vec<Ir>, Vec<u32>),
    Go(VarRef, u32),
    Catch(Box<Ir>, Box<Ir>),
    Throw(Box<Ir>, Box<Ir>),
    UnwindProtect(Box<Ir>, Box<Ir>),
    /// `(multiple-value-call f forms...)`
    MvCall(Box<Ir>, Vec<Ir>),
    MvProg1(Box<Ir>, Box<Ir>),
    /// Bind variables to the values of the form.  Evaluates to NIL.
    MvBind(Vec<Rc<VarInfo>>, Box<Ir>),
    The(Rc<TypeSpec>, Box<Ir>),
    /// Handler bindings: (type, handler function) pairs, and the body.
    HandlerBind(Vec<(Rc<TypeSpec>, Ir)>, Box<Ir>),

    // ----- the stochastic backend
    /// Build a rose node: the vector index of its first argument, the fsym,
    /// and items that are single arguments or (flagged) lists of them.
    MakeNode(u32, Box<Ir>, Vec<(bool, Ir)>),
    /// Loop over the arguments of a node: (node, offset, argument variable, index variable, body).
    ForArgs(Box<Ir>, u32, Rc<VarInfo>, Option<Rc<VarInfo>>, Box<Ir>),
    /// Finalize a freshly built node with the rule set being compiled.
    CallFinalize(Box<Ir>),
}

impl Ir {
    pub fn nil() -> Ir {
        Ir::Const(Val::NIL)
    }

    /// Visit the direct children of a node.
    pub fn for_each_child<'a>(&'a self, f: &mut dyn FnMut(&'a Ir)) {
        match self {
            Ir::Const(_) | Ir::Local(_) | Ir::Captured(..) | Ir::Global(_) | Ir::Lambda(_) | Ir::Function(_) => {}
            Ir::Go(..) => {}
            Ir::SetLocal(_, x)
            | Ir::SetCaptured(_, _, x)
            | Ir::SetGlobal(_, x)
            | Ir::Bind(_, x)
            | Ir::Block(_, x)
            | Ir::ReturnFrom(_, x)
            | Ir::MvBind(_, x)
            | Ir::The(_, x)
            | Ir::CallFinalize(x) => f(x),
            Ir::DynBind(_, a, b) | Ir::Catch(a, b) | Ir::Throw(a, b) | Ir::UnwindProtect(a, b) | Ir::MvProg1(a, b) => {
                f(a);
                f(b)
            }
            Ir::If(a, b, c) => {
                f(a);
                f(b);
                f(c)
            }
            Ir::Progn(xs) | Ir::CallPrim(_, xs) | Ir::CallGlobal(_, xs) | Ir::Tagbody(_, xs, _) => xs.iter().for_each(f),
            Ir::Funcall(x, xs) | Ir::MvCall(x, xs) => {
                f(x);
                xs.iter().for_each(f)
            }
            Ir::HandlerBind(hs, body) => {
                for (_, h) in hs {
                    f(h)
                }
                f(body)
            }
            Ir::MakeNode(_, fsym, items) => {
                f(fsym);
                for (_, i) in items {
                    f(i)
                }
            }
            Ir::ForArgs(node, _, _, _, body) => {
                f(node);
                f(body)
            }
        }
    }
}

// ----- debugging

impl Ir {
    /// An S-expression rendering of the tree, for debugging the compilers.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        self.dump_into(&mut out, 0);
        out
    }

    fn dump_into(&self, out: &mut String, depth: usize) {
        use std::fmt::Write;
        let var = |v: &VarInfo| format!("{}@{}{}", v.name.name(), v.slot, if v.boxed() { "!" } else { "" });
        let nl = |out: &mut String, depth: usize| {
            out.push('\n');
            for _ in 0..depth {
                out.push_str("  ");
            }
        };
        let list = |out: &mut String, head: &str, xs: &[&Ir], depth: usize| {
            out.push('(');
            out.push_str(head);
            for x in xs {
                nl(out, depth + 1);
                x.dump_into(out, depth + 1);
            }
            out.push(')');
        };
        match self {
            Ir::Const(v) => {
                let _ = write!(out, "'{}", crate::printer::prin1_to_string(v));
            }
            Ir::Local(v) => out.push_str(&var(v)),
            Ir::Captured(i, v) => {
                let _ = write!(out, "(captured {} {})", i, var(v));
            }
            Ir::Global(s) => {
                let _ = write!(out, "(global {})", s.name());
            }
            Ir::SetLocal(v, x) => list(out, &format!("set {}", var(v)), &[x], depth),
            Ir::SetCaptured(i, v, x) => list(out, &format!("set-captured {} {}", i, var(v)), &[x], depth),
            Ir::SetGlobal(s, x) => list(out, &format!("set-global {}", s.name()), &[x], depth),
            Ir::Bind(v, x) => list(out, &format!("bind {}", var(v)), &[x], depth),
            Ir::DynBind(s, a, b) => list(out, &format!("dynbind {}", s.name()), &[a, b], depth),
            Ir::If(a, b, c) => list(out, "if", &[a, b, c], depth),
            Ir::Progn(xs) => list(out, "progn", &xs.iter().collect::<Vec<_>>(), depth),
            Ir::CallPrim(p, xs) => list(out, &format!("prim {}", p.name), &xs.iter().collect::<Vec<_>>(), depth),
            Ir::CallGlobal(s, xs) => list(out, &format!("call {}", s.name()), &xs.iter().collect::<Vec<_>>(), depth),
            Ir::Funcall(f, xs) => {
                let mut all: Vec<&Ir> = vec![f];
                all.extend(xs.iter());
                list(out, "funcall", &all, depth)
            }
            Ir::Lambda(def) => list(out, &format!("lambda/{}caps", def.captures.len()), &[&def.body], depth),
            Ir::Function(s) => {
                let _ = write!(out, "(function {})", s.name());
            }
            Ir::Block(v, x) => list(out, &format!("block {}", var(v)), &[x], depth),
            Ir::ReturnFrom(r, x) => {
                let name = match r {
                    VarRef::Local(v) => var(v),
                    VarRef::Captured(i) => format!("captured-{}", i),
                };
                list(out, &format!("return-from {}", name), &[x], depth)
            }
            Ir::Tagbody(v, xs, tags) => {
                list(out, &format!("tagbody {} {:?}", var(v), tags), &xs.iter().collect::<Vec<_>>(), depth)
            }
            Ir::Go(r, i) => {
                let name = match r {
                    VarRef::Local(v) => var(v),
                    VarRef::Captured(i) => format!("captured-{}", i),
                };
                let _ = write!(out, "(go {} {})", name, i);
            }
            Ir::Catch(a, b) => list(out, "catch", &[a, b], depth),
            Ir::Throw(a, b) => list(out, "throw", &[a, b], depth),
            Ir::UnwindProtect(a, b) => list(out, "unwind-protect", &[a, b], depth),
            Ir::MvCall(f, xs) => {
                let mut all: Vec<&Ir> = vec![f];
                all.extend(xs.iter());
                list(out, "mv-call", &all, depth)
            }
            Ir::MvProg1(a, b) => list(out, "mv-prog1", &[a, b], depth),
            Ir::MvBind(vs, x) => {
                let names: Vec<String> = vs.iter().map(|v| var(v)).collect();
                list(out, &format!("mv-bind ({})", names.join(" ")), &[x], depth)
            }
            Ir::The(_, x) => list(out, "the", &[x], depth),
            Ir::HandlerBind(hs, body) => {
                let mut all: Vec<&Ir> = hs.iter().map(|(_, h)| h).collect();
                all.push(body);
                list(out, "handler-bind", &all, depth)
            }
            Ir::MakeNode(offset, fsym, items) => {
                let mut all: Vec<&Ir> = vec![fsym];
                all.extend(items.iter().map(|(_, x)| x));
                let kinds: String = items.iter().map(|(seq, _)| if *seq { '@' } else { '.' }).collect();
                list(out, &format!("make-node {} {}", offset, kinds), &all, depth)
            }
            Ir::ForArgs(node, offset, arg, index, body) => {
                let ix = index.as_ref().map(|v| var(v)).unwrap_or_default();
                list(out, &format!("for-args {} {} {}", offset, var(arg), ix), &[node, body], depth)
            }
            Ir::CallFinalize(x) => list(out, "call-finalize", &[x], depth),
        }
    }
}
