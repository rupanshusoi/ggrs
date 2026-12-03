//! The walker: macroexpansion and lexical analysis, from forms to [`Ir`].
//!
//! The lexical environment ([`Env`]) is a persistent list, so that macros can
//! capture it (`&environment`) and expand forms in it later.  The rule compilers
//! rely on this the way the original relies on `macroexpand-1` with an
//! environment: pattern variables are symbol macros, and whether a form
//! "expands to a `(term ...)` form" decides between static and dynamic matching.

use crate::interp::{Interp, LResult, MANY};
use crate::ir::*;
use crate::symbol::{Symbol, syms};
use crate::types::{TypeSpec, parse_type};
use crate::value::*;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

pub type SpecialForm = fn(&mut Interp, &Val, &Env) -> LResult<Ir>;

/// A macro expander implemented in Rust: (interpreter, whole form, environment) -> expansion.
#[derive(Clone)]
pub struct NativeMacro(pub Rc<dyn Fn(&mut Interp, &Val, &Env) -> LResult<Val>>);

pub struct FnCtx {
    pub nslots: Cell<u32>,
    /// Captured variables and, for each, its index among the captures of the
    /// enclosing function (`None`: it is a local of the enclosing function).
    pub captures: RefCell<Vec<(Rc<VarInfo>, Option<u32>)>>,
}

impl FnCtx {
    pub fn new() -> FnCtx {
        FnCtx { nslots: Cell::new(0), captures: RefCell::new(Vec::new()) }
    }
}

pub enum Entry {
    Var(Symbol, Rc<VarInfo>, usize),
    Special(Symbol),
    SymMacro(Symbol, Val),
    Fun(Symbol, Rc<VarInfo>, usize),
    Macro(Symbol, Val),
    Block(Symbol, Rc<VarInfo>, usize),
    Tags(Rc<VarInfo>, Vec<Val>, usize),
}

pub struct EnvNode {
    pub entry: Entry,
    pub next: Env,
}

#[derive(Clone, Default)]
pub struct Env(pub Option<Rc<EnvNode>>);

impl Env {
    pub fn push(&self, entry: Entry) -> Env {
        Env(Some(Rc::new(EnvNode { entry, next: self.clone() })))
    }
    pub fn iter(&self) -> EnvIter<'_> {
        EnvIter(self)
    }
    pub fn lookup_var(&self, s: Symbol) -> Option<&Entry> {
        self.iter().find(|e| match e {
            Entry::Var(n, ..) | Entry::Special(n) | Entry::SymMacro(n, _) => *n == s,
            _ => false,
        })
    }
    pub fn lookup_fun(&self, s: Symbol) -> Option<&Entry> {
        self.iter().find(|e| match e {
            Entry::Fun(n, ..) | Entry::Macro(n, _) => *n == s,
            _ => false,
        })
    }
    pub fn to_val(&self) -> Val {
        Val::any(Rc::new(self.clone()), "ENVIRONMENT")
    }
    pub fn from_val(v: &Val) -> Env {
        v.as_any::<Env>().map(|e| (*e).clone()).unwrap_or_default()
    }
}

pub struct EnvIter<'a>(&'a Env);

impl<'a> Iterator for EnvIter<'a> {
    type Item = &'a Entry;
    fn next(&mut self) -> Option<&'a Entry> {
        let node = self.0.0.as_ref()?;
        self.0 = &node.next;
        Some(&node.entry)
    }
}

// ----- code templates

thread_local! {
    static TEMPLATES: RefCell<HashMap<usize, Val>> = RefCell::new(HashMap::new());
}

/// Build code from a template: `$0`..`$9` are replaced by the arguments and
/// `$@0`..`$@9` splice a list argument.
pub fn tmpl(src: &'static str, args: &[Val]) -> Val {
    let parsed = TEMPLATES.with(|t| {
        let key = src.as_ptr() as usize;
        if let Some(v) = t.borrow().get(&key) {
            return v.clone();
        }
        let _g = crate::stochastic::OutsideAlloc::enter();
        // The symbols of a template are those of the implementation.
        let v = crate::symbol::package::in_base(|| crate::reader::read_one(src))
            .unwrap_or_else(|e| panic!("bad template {src:?}: {}", e.message));
        t.borrow_mut().insert(key, v.clone());
        v
    });
    subst(&parsed, args)
}

fn placeholder(v: &Val) -> Option<(bool, usize)> {
    let s = v.as_symbol()?;
    let name = s.name().as_bytes();
    if name.len() == 2 && name[0] == b'$' && name[1].is_ascii_digit() {
        return Some((false, (name[1] - b'0') as usize));
    }
    if name.len() == 3 && name[0] == b'$' && name[1] == b'@' && name[2].is_ascii_digit() {
        return Some((true, (name[2] - b'0') as usize));
    }
    None
}

fn subst(t: &Val, args: &[Val]) -> Val {
    if let Some((false, i)) = placeholder(t) {
        return args[i].clone();
    }
    if !t.is_cons() {
        return t.clone();
    }
    let mut b = ListBuilder::new();
    let mut cur = t.clone();
    while cur.is_cons() {
        let item = cur.car();
        match placeholder(&item) {
            Some((true, i)) => b.extend(&args[i]),
            _ => b.push(subst(&item, args)),
        }
        cur = cur.cdr();
    }
    b.finish_with(subst(&cur, args))
}

// ----- helpers for bodies and declarations

/// Split a body into its `declare` specifiers and the remaining forms.
pub fn split_body(body: &Val, allow_doc: bool) -> (Vec<Val>, Val) {
    let w = syms();
    let mut decls = Vec::new();
    let mut cur = body.clone();
    let mut doc_seen = !allow_doc;
    loop {
        let form = cur.car();
        if form.is_cons() && form.car().is_sym(w.declare) {
            decls.extend(form.cdr().iter());
            cur = cur.cdr();
        } else if !doc_seen && form.as_str().is_some() && cur.cdr().is_cons() {
            doc_seen = true;
            cur = cur.cdr();
        } else {
            break;
        }
    }
    (decls, cur)
}

fn decl_specials(decls: &[Val]) -> Vec<Symbol> {
    let w = syms();
    let mut out = Vec::new();
    for d in decls {
        if d.car().is_sym(w.special) {
            out.extend(d.cdr().iter().filter_map(|v| v.as_symbol()));
        }
    }
    out
}

fn is_self_evaluating_symbol(s: Symbol) -> bool {
    s.is_keyword() || s.is_nil() || s == Symbol::t()
}

impl Interp {
    fn cur_depth(&self) -> usize {
        self.fn_stack.len() - 1
    }

    pub fn new_var(&mut self, name: Symbol) -> Rc<VarInfo> {
        let ctx = self.fn_stack.last().expect("walking outside a function context");
        let slot = ctx.nslots.get();
        ctx.nslots.set(slot + 1);
        Rc::new(VarInfo { name, slot, assigned: Cell::new(false), captured: Cell::new(false), ty: RefCell::new(None) })
    }

    /// The index of `var` (owned by the function at `depth`) among the captures of the current function.
    fn capture(&mut self, var: &Rc<VarInfo>, depth: usize) -> u32 {
        let cur = self.cur_depth();
        let mut src: Option<u32> = None;
        for d in depth + 1..=cur {
            let f = self.fn_stack[d].clone();
            let mut caps = f.captures.borrow_mut();
            let idx = match caps.iter().position(|(v, _)| Rc::ptr_eq(v, var)) {
                Some(i) => i,
                None => {
                    caps.push((var.clone(), src));
                    caps.len() - 1
                }
            };
            src = Some(idx as u32);
        }
        var.captured.set(true);
        src.unwrap()
    }

    fn var_ir(&mut self, var: &Rc<VarInfo>, depth: usize) -> Ir {
        if depth == self.cur_depth() { Ir::Local(var.clone()) } else { Ir::Captured(self.capture(var, depth), var.clone()) }
    }

    fn var_loc(&mut self, var: &Rc<VarInfo>, depth: usize) -> VarRef {
        if depth == self.cur_depth() { VarRef::Local(var.clone()) } else { VarRef::Captured(self.capture(var, depth)) }
    }

    fn is_special(&mut self, s: Symbol, local: &[Symbol]) -> bool {
        local.contains(&s) || self.cell(s).special
    }

    fn syntax_error(&mut self, what: &str, form: &Val) -> crate::interp::Unwind {
        self.program_error(format!("{}: {}", what, crate::printer::prin1_to_string(form)))
    }

    fn parse_type_or_t(&mut self, spec: &Val) -> Rc<TypeSpec> {
        let n = self.handlers.len();
        // Unknown types are not an error here: they just carry no information.
        let saved: Vec<crate::interp::Handler> = self.handlers.drain(..).collect();
        let r = parse_type(self, spec);
        self.handlers.truncate(0);
        self.handlers.extend(saved);
        debug_assert_eq!(n, self.handlers.len());
        match r {
            Ok(TypeSpec::Named(_)) | Err(_) => Rc::new(TypeSpec::T),
            Ok(t) => Rc::new(t),
        }
    }

    fn apply_type_decls(&mut self, decls: &[Val], env: &Env) {
        let w = syms();
        for d in decls {
            let head = d.car();
            let (spec, vars) = if head.is_sym(w.type_) {
                (d.cadr(), d.cddr())
            } else if head.is_sym(w.ignore)
                || head.is_sym(w.ignorable)
                || head.is_sym(w.special)
                || head.is_sym(w.optimize)
                || head.is_sym(w.dynamic_extent)
                || head.is_sym(w.inline)
                || head.is_sym(w.notinline)
                || head.is_sym(w.ftype)
                || head.is_sym(w.values)
            {
                continue;
            } else {
                (head, d.cdr())
            };
            let ty = self.parse_type_or_t(&spec);
            if ty.is_t() {
                continue;
            }
            for v in vars.iter() {
                if let Some(s) = v.as_symbol()
                    && let Some(Entry::Var(_, var, _)) = env.lookup_var(s)
                {
                    *var.ty.borrow_mut() = Some(ty.clone());
                }
            }
        }
    }

    // ----- macroexpansion

    pub fn call_expander(&mut self, expander: &Val, form: &Val, env: &Env) -> LResult<Val> {
        if let Some(Payload::NativeMacro(m)) = expander.payload() {
            let m = m.clone();
            return (m.0)(self, form, env);
        }
        self.apply(expander, &[form.clone(), env.to_val()])
    }

    /// One step of macroexpansion.  The flag tells whether the form was expanded.
    pub fn macroexpand_1(&mut self, form: &Val, env: &Env) -> LResult<(Val, bool)> {
        if let Some(s) = form.as_symbol() {
            if is_self_evaluating_symbol(s) {
                return Ok((form.clone(), false));
            }
            return Ok(match env.lookup_var(s) {
                Some(Entry::SymMacro(_, exp)) => (exp.clone(), true),
                Some(_) => (form.clone(), false),
                None => match self.cell(s).symbol_macro.clone() {
                    Some(exp) => (exp, true),
                    None => (form.clone(), false),
                },
            });
        }
        if form.is_cons()
            && let Some(s) = form.car().as_symbol()
        {
            match env.lookup_fun(s) {
                Some(Entry::Macro(_, exp)) => {
                    let exp = exp.clone();
                    return Ok((self.call_expander(&exp, form, env)?, true));
                }
                Some(_) => return Ok((form.clone(), false)),
                None => {}
            }
            if self.special_forms.contains_key(&s) {
                return Ok((form.clone(), false));
            }
            if let Some(exp) = self.cell(s).macro_fn.clone() {
                return Ok((self.call_expander(&exp, form, env)?, true));
            }
        }
        Ok((form.clone(), false))
    }

    pub fn macroexpand(&mut self, form: &Val, env: &Env) -> LResult<(Val, bool)> {
        let mut cur = form.clone();
        let mut any = false;
        loop {
            let (next, expanded) = self.macroexpand_1(&cur, env)?;
            if !expanded {
                return Ok((cur, any));
            }
            any = true;
            cur = next;
        }
    }

    /// Expand the macros at the head of a top-level form.
    pub fn macroexpand_toplevel(&mut self, form: &Val) -> LResult<Val> {
        let _g = crate::stochastic::OutsideAlloc::enter();
        Ok(self.macroexpand(form, &Env::default())?.0)
    }

    // ----- walking

    pub fn walk_toplevel(&mut self, form: &Val) -> LResult<Rc<LambdaDef>> {
        let _g = crate::stochastic::OutsideAlloc::enter();
        let saved = std::mem::take(&mut self.fn_stack);
        self.fn_stack.push(Rc::new(FnCtx::new()));
        let r = self.walk(form, &Env::default());
        let ctx = self.fn_stack.pop().unwrap();
        self.fn_stack = saved;
        let body = r?;
        Ok(Rc::new(LambdaDef {
            name: None,
            required: Vec::new(),
            optional: Vec::new(),
            rest: None,
            keys: Vec::new(),
            has_key: false,
            allow_other_keys: false,
            nslots: ctx.nslots.get(),
            captures: Vec::new(),
            body,
            boxed_params: OnceCell::new(),
        }))
    }

    /// Walk a `(lambda ...)` form with no lexical environment, giving a function definition.
    pub fn walk_lambda_toplevel(&mut self, name: Option<Symbol>, lambda: &Val) -> LResult<Rc<LambdaDef>> {
        let _g = crate::stochastic::OutsideAlloc::enter();
        let saved = std::mem::take(&mut self.fn_stack);
        let r = self.walk_lambda(name, &lambda.cadr(), &lambda.cddr(), &Env::default(), None);
        self.fn_stack = saved;
        r
    }

    /// Walk a `(lambda ...)` form in an environment of local macros.
    pub fn walk_lambda_in_env(&mut self, name: Option<Symbol>, lambda: &Val, env: &Env) -> LResult<Rc<LambdaDef>> {
        let _g = crate::stochastic::OutsideAlloc::enter();
        let saved = std::mem::take(&mut self.fn_stack);
        let r = self.walk_lambda(name, &lambda.cadr(), &lambda.cddr(), env, None);
        self.fn_stack = saved;
        r
    }

    /// Expand a macro call met while walking.
    ///
    /// The functions of a rule set are compiled the way SBCL's `compile` does
    /// it: an error during macroexpansion is reported, and the offending form
    /// is replaced by code that signals an error if it is ever run.
    fn expand_for_walk(&mut self, expander: &Val, form: &Val, env: &Env) -> LResult<Val> {
        if !self.defer_macro_errors {
            return self.call_expander(expander, form, env);
        }
        // The handlers of the program do not see the error, as with SBCL.
        let saved: Vec<crate::interp::Handler> = self.handlers.drain(..).collect();
        let r = self.call_expander(expander, form, env);
        self.handlers.clear();
        self.handlers.extend(saved);
        match r {
            Err(crate::interp::Unwind::Error) => {
                let cond = std::mem::take(&mut self.unwind_value);
                let message = match cond.payload() {
                    Some(Payload::Cond(c)) => c.message.borrow().clone(),
                    _ => crate::printer::princ_to_string(&cond),
                };
                let shown = crate::printer::prin1_to_string(form);
                let compile_error =
                    format!("during macroexpansion of {}. Use *BREAK-ON-SIGNALS* to intercept.\n\n {}", shown, message);
                let mut report = String::from("; caught ERROR:\n");
                for line in compile_error.lines() {
                    report.push_str(if line.is_empty() { ";   " } else { ";   " });
                    report.push_str(line);
                    report.push('\n');
                }
                report.push_str("; \n");
                crate::builtins::io::write_to_designator(self, syms().error_output, &report, true)?;
                let text = format!(
                    "Execution of a form compiled with errors.\nForm:\n  {}\nCompile-time error:\n  {}",
                    shown, compile_error
                );
                Ok(Val::list(&[Val::intern("%COMPILED-PROGRAM-ERROR"), Val::string(text)]))
            }
            r => r,
        }
    }

    pub fn walk(&mut self, form: &Val, env: &Env) -> LResult<Ir> {
        if let Some(s) = form.as_symbol() {
            return self.walk_symbol(s, form, env);
        }
        if !form.is_cons() {
            return Ok(Ir::Const(form.clone()));
        }
        let head = form.car();
        let Some(s) = head.as_symbol() else {
            if head.is_cons() && head.car().is_sym(syms().lambda) {
                return self.walk_lambda_call(&head, &form.cdr(), env);
            }
            return Err(self.syntax_error("Illegal function call", form));
        };
        match env.lookup_fun(s) {
            Some(Entry::Macro(_, exp)) => {
                let exp = exp.clone();
                let expansion = self.expand_for_walk(&exp, form, env)?;
                return self.walk(&expansion, env);
            }
            Some(Entry::Fun(_, var, depth)) => {
                let (var, depth) = (var.clone(), *depth);
                let f = self.var_ir(&var, depth);
                let args = self.walk_args(&form.cdr(), env)?;
                return Ok(Ir::Funcall(Box::new(f), args));
            }
            _ => {}
        }
        if let Some(sf) = self.special_forms.get(&s).copied() {
            return sf(self, form, env);
        }
        if let Some(exp) = self.cell(s).macro_fn.clone() {
            let expansion = self.expand_for_walk(&exp, form, env)?;
            return self.walk(&expansion, env);
        }
        // The compiler macro of the original's ENODE-MERGE: merging with a
        // node made on the spot is one operation.
        if s == syms().enode_merge
            && matches!(self.cell(s).function.payload(), Some(Payload::Prim(_)))
            && let Some(fused) = crate::eqsat::fuse_enode_merge(form)
        {
            return self.walk(&fused, env);
        }
        let args = self.walk_args(&form.cdr(), env)?;
        if let Some(Payload::Prim(p)) = self.cell(s).function.payload() {
            let p: &'static crate::interp::Prim = p;
            if args.len() >= p.min as usize && (p.max == MANY || args.len() <= p.max as usize) {
                return Ok(Ir::CallPrim(p, args));
            }
        }
        Ok(Ir::CallGlobal(s, args))
    }

    fn walk_symbol(&mut self, s: Symbol, form: &Val, env: &Env) -> LResult<Ir> {
        if is_self_evaluating_symbol(s) {
            return Ok(Ir::Const(form.clone()));
        }
        match env.lookup_var(s) {
            Some(Entry::Var(_, var, depth)) => {
                let (var, depth) = (var.clone(), *depth);
                Ok(self.var_ir(&var, depth))
            }
            Some(Entry::SymMacro(_, exp)) => {
                let exp = exp.clone();
                self.walk(&exp, env)
            }
            Some(_) => Ok(Ir::Global(s)),
            None => {
                let c = self.cell(s);
                if let Some(exp) = c.symbol_macro.clone() {
                    return self.walk(&exp, env);
                }
                if c.constant && !c.value.is_unbound() {
                    return Ok(Ir::Const(c.value.clone()));
                }
                Ok(Ir::Global(s))
            }
        }
    }

    pub fn walk_args(&mut self, args: &Val, env: &Env) -> LResult<Vec<Ir>> {
        let mut out = Vec::new();
        for a in args.iter() {
            out.push(self.walk(&a, env)?);
        }
        Ok(out)
    }

    pub fn walk_body(&mut self, forms: &Val, env: &Env) -> LResult<Ir> {
        let mut out = Vec::new();
        for f in forms.iter() {
            out.push(self.walk(&f, env)?);
        }
        Ok(match out.len() {
            0 => Ir::nil(),
            1 => out.pop().unwrap(),
            _ => Ir::Progn(out),
        })
    }

    /// Walk a body that may start with declarations.
    fn walk_locally(&mut self, body: &Val, env: &Env) -> LResult<Ir> {
        let (decls, forms) = split_body(body, false);
        let mut env2 = env.clone();
        for s in decl_specials(&decls) {
            env2 = env2.push(Entry::Special(s));
        }
        self.apply_type_decls(&decls, &env2);
        self.walk_body(&forms, &env2)
    }

    /// `((lambda (a b) body...) x y)`: bind like `let` when the lambda list is simple.
    fn walk_lambda_call(&mut self, lambda: &Val, args: &Val, env: &Env) -> LResult<Ir> {
        let ll = lambda.cadr();
        let simple = ll.is_proper_list()
            && ll.iter().all(|p| p.as_symbol().is_some_and(|s| !s.name().starts_with('&')))
            && ll.list_len() == args.list_len();
        if simple {
            let bindings = Val::list_from(ll.iter().zip(args.iter()).map(|(p, a)| Val::list(&[p, a])));
            let form = Val::cons(Val::sym(syms().let_), Val::cons(bindings, lambda.cddr()));
            return self.walk(&form, env);
        }
        let def = self.walk_lambda(None, &ll, &lambda.cddr(), env, None)?;
        let args = self.walk_args(args, env)?;
        Ok(Ir::Funcall(Box::new(Ir::Lambda(def)), args))
    }

    pub fn walk_lambda(
        &mut self,
        name: Option<Symbol>,
        ll: &Val,
        body: &Val,
        env: &Env,
        block: Option<Symbol>,
    ) -> LResult<Rc<LambdaDef>> {
        self.fn_stack.push(Rc::new(FnCtx::new()));
        let r = self.walk_lambda_inner(name, ll, body, env, block);
        let ctx = self.fn_stack.pop().unwrap();
        let mut def = r?;
        def.nslots = ctx.nslots.get();
        def.captures = ctx
            .captures
            .borrow()
            .iter()
            .map(|(var, src)| match src {
                None => Capture::Local(var.clone()),
                Some(i) => Capture::Outer(*i),
            })
            .collect();
        Ok(Rc::new(def))
    }

    fn walk_lambda_inner(
        &mut self,
        name: Option<Symbol>,
        ll: &Val,
        body: &Val,
        env: &Env,
        block: Option<Symbol>,
    ) -> LResult<LambdaDef> {
        let w = syms();
        let depth = self.cur_depth();
        let (decls, forms) = split_body(body, true);
        let specials = decl_specials(&decls);
        let mut env2 = env.clone();
        let mut special_params: Vec<(Symbol, Rc<VarInfo>)> = Vec::new();
        let mut def = LambdaDef {
            name,
            required: Vec::new(),
            optional: Vec::new(),
            rest: None,
            keys: Vec::new(),
            has_key: false,
            allow_other_keys: false,
            nslots: 0,
            captures: Vec::new(),
            body: Ir::nil(),
            boxed_params: OnceCell::new(),
        };
        let mut aux = ListBuilder::new();
        #[derive(PartialEq)]
        enum Mode {
            Req,
            Opt,
            Rest,
            Key,
            Aux,
        }
        let mut mode = Mode::Req;
        let mut cur = ll.clone();
        loop {
            if !cur.is_cons() {
                if let Some(s) = cur.as_symbol().filter(|s| !s.is_nil()) {
                    // dotted lambda list: (a b . rest)
                    let var = self.bind_param(s, &specials, &mut env2, &mut special_params, depth);
                    def.rest = Some(var);
                }
                break;
            }
            let p = cur.car();
            cur = cur.cdr();
            if let Some(s) = p.as_symbol() {
                if s == w.optional {
                    mode = Mode::Opt;
                    continue;
                } else if s == w.rest || s == w.body {
                    mode = Mode::Rest;
                    continue;
                } else if s == w.key {
                    mode = Mode::Key;
                    def.has_key = true;
                    continue;
                } else if s == w.allow_other_keys {
                    def.allow_other_keys = true;
                    continue;
                } else if s == w.aux {
                    mode = Mode::Aux;
                    continue;
                }
            }
            match mode {
                Mode::Req => {
                    let Some(s) = p.as_symbol() else {
                        return Err(self.syntax_error("Bad parameter in lambda list", ll));
                    };
                    let var = self.bind_param(s, &specials, &mut env2, &mut special_params, depth);
                    def.required.push(var);
                }
                Mode::Opt => {
                    let (s, default, svar) = if p.is_cons() { (p.car(), p.cadr(), p.caddr()) } else { (p.clone(), Val::NIL, Val::NIL) };
                    let has_default = p.is_cons() && p.cdr().is_cons();
                    let default = if has_default { Some(self.walk(&default, &env2)?) } else { None };
                    let Some(s) = s.as_symbol() else {
                        return Err(self.syntax_error("Bad &OPTIONAL parameter", ll));
                    };
                    let var = self.bind_param(s, &specials, &mut env2, &mut special_params, depth);
                    let supplied =
                        svar.as_symbol().filter(|s| !s.is_nil()).map(|sv| self.bind_param(sv, &specials, &mut env2, &mut special_params, depth));
                    def.optional.push(OptParam { var, default, supplied });
                }
                Mode::Rest => {
                    let Some(s) = p.as_symbol() else {
                        return Err(self.syntax_error("Bad &REST parameter", ll));
                    };
                    let var = self.bind_param(s, &specials, &mut env2, &mut special_params, depth);
                    def.rest = Some(var);
                }
                Mode::Key => {
                    let (spec, default, svar) = if p.is_cons() { (p.car(), p.cadr(), p.caddr()) } else { (p.clone(), Val::NIL, Val::NIL) };
                    let has_default = p.is_cons() && p.cdr().is_cons();
                    let (key, s) = if spec.is_cons() {
                        (spec.car().as_symbol(), spec.cadr().as_symbol())
                    } else {
                        (spec.as_symbol().map(|s| Symbol::keyword(s.name())), spec.as_symbol())
                    };
                    let (Some(key), Some(s)) = (key, s) else {
                        return Err(self.syntax_error("Bad &KEY parameter", ll));
                    };
                    let default = if has_default { Some(self.walk(&default, &env2)?) } else { None };
                    let var = self.bind_param(s, &specials, &mut env2, &mut special_params, depth);
                    let supplied =
                        svar.as_symbol().filter(|s| !s.is_nil()).map(|sv| self.bind_param(sv, &specials, &mut env2, &mut special_params, depth));
                    def.keys.push(KeyParam { key, var, default, supplied });
                }
                Mode::Aux => aux.push(if p.is_cons() { p } else { Val::list(&[p, Val::NIL]) }),
            }
        }
        // The body, inside the `&aux` bindings and the function's block.
        let mut body_forms = forms;
        if let Some(b) = block {
            body_forms = Val::list(&[Val::cons(Val::sym(w.block), Val::cons(Val::sym(b), body_forms))]);
        }
        let decl_form =
            if decls.is_empty() { Val::NIL } else { Val::list(&[Val::cons(Val::sym(w.declare), Val::list(&decls))]) };
        let body_ir = if aux.is_empty() {
            for s in &specials {
                if env2.lookup_var(*s).is_none() {
                    env2 = env2.push(Entry::Special(*s));
                }
            }
            self.apply_type_decls(&decls, &env2);
            self.walk_body(&body_forms, &env2)?
        } else {
            let mut b = ListBuilder::new();
            b.push(Val::sym(w.let_star));
            b.push(aux.finish());
            b.extend(&decl_form);
            b.extend(&body_forms);
            self.walk(&b.finish(), &env2)?
        };
        let mut body_ir = body_ir;
        for (s, var) in special_params.into_iter().rev() {
            body_ir = Ir::DynBind(s, Box::new(Ir::Local(var)), Box::new(body_ir));
        }
        def.body = body_ir;
        Ok(def)
    }

    fn bind_param(
        &mut self,
        s: Symbol,
        specials: &[Symbol],
        env: &mut Env,
        special_params: &mut Vec<(Symbol, Rc<VarInfo>)>,
        depth: usize,
    ) -> Rc<VarInfo> {
        if self.is_special(s, specials) {
            let var = self.new_var(s);
            special_params.push((s, var.clone()));
            var
        } else {
            let var = self.new_var(s);
            *env = env.push(Entry::Var(s, var.clone(), depth));
            var
        }
    }

    fn walk_let(&mut self, form: &Val, env: &Env, sequential: bool) -> LResult<Ir> {
        let (decls, forms) = split_body(&form.cddr(), false);
        let specials = decl_specials(&decls);
        let depth = self.cur_depth();
        let mut stmts = Vec::new();
        let mut env2 = env.clone();
        let mut dyn_binds: Vec<(Symbol, Ir)> = Vec::new();
        let bindings = form.cadr();
        if !bindings.is_proper_list() {
            return Err(self.syntax_error("Malformed LET bindings", form));
        }
        let n = bindings.list_len();
        for b in bindings.iter() {
            let (name, init) = if b.is_cons() { (b.car(), b.cadr()) } else { (b.clone(), Val::NIL) };
            let Some(s) = name.as_symbol() else {
                return Err(self.syntax_error("Malformed LET binding", &b));
            };
            let special = self.is_special(s, &specials);
            if sequential && !dyn_binds.is_empty() {
                // let* after a special binding: nest the rest so it sees the binding
                let mut rest = ListBuilder::new();
                let mut found = false;
                for b2 in bindings.iter() {
                    if b2 == b {
                        found = true;
                    }
                    if found {
                        rest.push(b2);
                    }
                }
                let mut inner = ListBuilder::new();
                inner.push(Val::sym(syms().let_star));
                inner.push(rest.finish());
                inner.extend(&form.cddr());
                let inner_ir = self.walk(&inner.finish(), &env2)?;
                let mut body_ir = inner_ir;
                for (s, init) in dyn_binds.into_iter().rev() {
                    body_ir = Ir::DynBind(s, Box::new(init), Box::new(body_ir));
                }
                stmts.push(body_ir);
                return Ok(Ir::Progn(stmts));
            }
            let init_ir = self.walk(&init, if sequential { &env2 } else { env })?;
            if special {
                if sequential || n == 1 {
                    dyn_binds.push((s, init_ir));
                } else {
                    let tmp = self.new_var(s);
                    stmts.push(Ir::Bind(tmp.clone(), Box::new(init_ir)));
                    dyn_binds.push((s, Ir::Local(tmp)));
                }
            } else {
                let var = self.new_var(s);
                stmts.push(Ir::Bind(var.clone(), Box::new(init_ir)));
                env2 = env2.push(Entry::Var(s, var, depth));
            }
        }
        for s in &specials {
            if !dyn_binds.iter().any(|(d, _)| d == s) {
                env2 = env2.push(Entry::Special(*s));
            }
        }
        for (s, _) in &dyn_binds {
            env2 = env2.push(Entry::Special(*s));
        }
        self.apply_type_decls(&decls, &env2);
        let mut body_ir = self.walk_body(&forms, &env2)?;
        for (s, init) in dyn_binds.into_iter().rev() {
            body_ir = Ir::DynBind(s, Box::new(init), Box::new(body_ir));
        }
        if stmts.is_empty() {
            return Ok(body_ir);
        }
        stmts.push(body_ir);
        Ok(Ir::Progn(stmts))
    }

    fn walk_setq_one(&mut self, name: &Val, value: &Val, env: &Env) -> LResult<Ir> {
        let Some(s) = name.as_symbol() else {
            return Err(self.syntax_error("SETQ of a non-symbol", name));
        };
        match env.lookup_var(s) {
            Some(Entry::Var(_, var, depth)) => {
                let (var, depth) = (var.clone(), *depth);
                var.assigned.set(true);
                let v = self.walk(value, env)?;
                Ok(if depth == self.cur_depth() {
                    Ir::SetLocal(var, Box::new(v))
                } else {
                    let i = self.capture(&var, depth);
                    Ir::SetCaptured(i, var, Box::new(v))
                })
            }
            Some(Entry::SymMacro(_, exp)) => {
                let form = Val::list(&[Val::sym(syms().setf), exp.clone(), value.clone()]);
                self.walk(&form, env)
            }
            Some(_) => Ok(Ir::SetGlobal(s, Box::new(self.walk(value, env)?))),
            None => {
                if let Some(exp) = self.cell(s).symbol_macro.clone() {
                    let form = Val::list(&[Val::sym(syms().setf), exp, value.clone()]);
                    return self.walk(&form, env);
                }
                Ok(Ir::SetGlobal(s, Box::new(self.walk(value, env)?)))
            }
        }
    }

    /// Build the expander function of a macro defined by `defmacro` or `macrolet`.
    pub fn make_macro_expander(&mut self, name: Symbol, ll: &Val, body: &Val) -> LResult<Val> {
        let w = syms();
        let whole = Val::sym(Symbol::uninterned("WHOLE"));
        let envv = Val::sym(Symbol::uninterned("ENV"));
        // &environment may appear anywhere at the top level of the lambda list
        let mut env_var = Val::NIL;
        let mut clean = ListBuilder::new();
        let mut cur = ll.clone();
        while cur.is_cons() {
            if cur.car().is_sym(w.environment) {
                env_var = cur.cadr();
                cur = cur.cddr();
                continue;
            }
            clean.push(cur.car());
            cur = cur.cdr();
        }
        let ll = clean.finish_with(cur);
        let (decls, forms) = split_body(body, true);
        let decl_form =
            if decls.is_empty() { Val::NIL } else { Val::list(&[Val::cons(Val::sym(w.declare), Val::list(&decls))]) };
        let block = Val::cons(Val::sym(w.block), Val::cons(Val::sym(name), forms));
        let mut inner_body = ListBuilder::new();
        inner_body.extend(&decl_form);
        inner_body.push(block);
        let dbind = self.expand_destructuring(&ll, &tmpl("(cdr $0)", &[whole.clone()]), &inner_body.finish(), Some(&whole))?;
        let lambda = if env_var.is_nil() {
            tmpl("(lambda ($0 $1) (declare (ignorable $1)) $2)", &[whole, envv, dbind])
        } else {
            tmpl("(lambda ($0 $1) (let (($2 $1)) (declare (ignorable $2)) $3))", &[whole, envv, env_var, dbind])
        };
        let def = self.walk_lambda_toplevel(Some(name), &lambda)?;
        Ok(Val::new_obj(Payload::Closure(crate::interp::Closure { def, caps: Box::new([]) })))
    }

    /// Expand `(destructuring-bind ll value . body)` into `let*`.
    pub fn expand_destructuring(&mut self, ll: &Val, value: &Val, body: &Val, whole: Option<&Val>) -> LResult<Val> {
        let mut bindings = ListBuilder::new();
        let mut ignorable = ListBuilder::new();
        let src = Val::sym(self.gensym("D"));
        bindings.push(Val::list(&[src.clone(), value.clone()]));
        ignorable.push(src.clone());
        self.destructure(ll, src, whole, &mut bindings, &mut ignorable)?;
        let mut out = ListBuilder::new();
        out.push(Val::sym(syms().let_star));
        out.push(bindings.finish());
        out.push(tmpl("(declare (ignorable $@0))", &[ignorable.finish()]));
        out.extend(body);
        Ok(out.finish())
    }

    fn destructure(
        &mut self,
        ll: &Val,
        src: Val,
        whole: Option<&Val>,
        bindings: &mut ListBuilder,
        ignorable: &mut ListBuilder,
    ) -> LResult<()> {
        let w = syms();
        #[derive(PartialEq, Copy, Clone)]
        enum Mode {
            Req,
            Opt,
            Key,
            Aux,
            Done,
        }
        let mut mode = Mode::Req;
        let mut rest = src; // variable holding what is left of the list
        let mut cur = ll.clone();
        let mut has_rest = false;
        let mut allow_other = false;
        let mut keys_seen = ListBuilder::new();
        let mut key_src = Val::NIL;
        let quote = |v: Val| Val::list(&[Val::sym(syms().quote), v]);
        if cur.is_cons() && cur.car().is_sym(w.whole) {
            let target = whole.cloned().unwrap_or_else(|| rest.clone());
            let wv = cur.cadr();
            if wv.is_cons() {
                let tmp = Val::sym(self.gensym("W"));
                bindings.push(Val::list(&[tmp.clone(), target]));
                ignorable.push(tmp.clone());
                self.destructure(&wv, tmp, None, bindings, ignorable)?;
            } else {
                bindings.push(Val::list(&[wv, target]));
            }
            cur = cur.cddr();
        }
        loop {
            if !cur.is_cons() {
                if cur.as_symbol().is_some_and(|s| !s.is_nil()) {
                    bindings.push(Val::list(&[cur.clone(), rest.clone()]));
                    has_rest = true;
                }
                break;
            }
            let p = cur.car();
            cur = cur.cdr();
            if let Some(s) = p.as_symbol() {
                if s == w.optional {
                    mode = Mode::Opt;
                    continue;
                } else if s == w.rest || s == w.body {
                    let var = cur.car();
                    cur = cur.cdr();
                    if var.is_cons() {
                        let tmp = Val::sym(self.gensym("R"));
                        bindings.push(Val::list(&[tmp.clone(), rest.clone()]));
                        ignorable.push(tmp.clone());
                        self.destructure(&var, tmp, None, bindings, ignorable)?;
                    } else {
                        bindings.push(Val::list(&[var, rest.clone()]));
                    }
                    has_rest = true;
                    mode = Mode::Done;
                    continue;
                } else if s == w.key {
                    mode = Mode::Key;
                    key_src = rest.clone();
                    has_rest = true;
                    continue;
                } else if s == w.allow_other_keys {
                    allow_other = true;
                    continue;
                } else if s == w.aux {
                    mode = Mode::Aux;
                    continue;
                } else if s == w.environment {
                    cur = cur.cdr();
                    continue;
                }
            }
            match mode {
                Mode::Req => {
                    let next = Val::sym(self.gensym("D"));
                    let elt = tmpl("(%dbind-car $0 $1)", &[rest.clone(), quote(ll.clone())]);
                    if p.is_cons() {
                        let tmp = Val::sym(self.gensym("P"));
                        bindings.push(Val::list(&[tmp.clone(), elt]));
                        ignorable.push(tmp.clone());
                        self.destructure(&p, tmp, None, bindings, ignorable)?;
                    } else {
                        bindings.push(Val::list(&[p, elt]));
                    }
                    bindings.push(Val::list(&[next.clone(), tmpl("(cdr $0)", &[rest.clone()])]));
                    ignorable.push(next.clone());
                    rest = next;
                }
                Mode::Opt => {
                    let (var, default, svar) = if p.is_cons() { (p.car(), p.cadr(), p.caddr()) } else { (p.clone(), Val::NIL, Val::NIL) };
                    let next = Val::sym(self.gensym("D"));
                    if !svar.is_nil() {
                        bindings.push(Val::list(&[svar, tmpl("(consp $0)", &[rest.clone()])]));
                    }
                    let elt = tmpl("(if (consp $0) (car $0) $1)", &[rest.clone(), default]);
                    if var.is_cons() {
                        let tmp = Val::sym(self.gensym("P"));
                        bindings.push(Val::list(&[tmp.clone(), elt]));
                        ignorable.push(tmp.clone());
                        self.destructure(&var, tmp, None, bindings, ignorable)?;
                    } else {
                        bindings.push(Val::list(&[var, elt]));
                    }
                    bindings.push(Val::list(&[next.clone(), tmpl("(cdr $0)", &[rest.clone()])]));
                    ignorable.push(next.clone());
                    rest = next;
                }
                Mode::Key => {
                    let (spec, default, svar) = if p.is_cons() { (p.car(), p.cadr(), p.caddr()) } else { (p.clone(), Val::NIL, Val::NIL) };
                    let (key, var) = if spec.is_cons() {
                        (spec.car(), spec.cadr())
                    } else {
                        (Val::keyword(spec.as_symbol().map(|s| s.name()).unwrap_or("")), spec.clone())
                    };
                    keys_seen.push(key.clone());
                    let found = Val::sym(self.gensym("K"));
                    bindings.push(Val::list(&[found.clone(), tmpl("(%plist-find $0 $1)", &[key_src.clone(), quote(key)])]));
                    ignorable.push(found.clone());
                    let elt = tmpl("(if $0 (car (cdr $0)) $1)", &[found.clone(), default]);
                    if var.is_cons() {
                        let tmp = Val::sym(self.gensym("P"));
                        bindings.push(Val::list(&[tmp.clone(), elt]));
                        ignorable.push(tmp.clone());
                        self.destructure(&var, tmp, None, bindings, ignorable)?;
                    } else {
                        bindings.push(Val::list(&[var, elt]));
                    }
                    if !svar.is_nil() {
                        bindings.push(Val::list(&[svar, tmpl("(if $0 t nil)", &[found])]));
                    }
                }
                Mode::Aux => bindings.push(if p.is_cons() { p } else { Val::list(&[p, Val::NIL]) }),
                Mode::Done => {}
            }
        }
        if !key_src.is_nil() && !allow_other {
            let tmp = Val::sym(self.gensym("C"));
            bindings.push(Val::list(&[tmp.clone(), tmpl("(%check-keys $0 $1)", &[key_src, quote(keys_seen.finish())])]));
            ignorable.push(tmp);
        } else if !has_rest {
            let tmp = Val::sym(self.gensym("C"));
            bindings.push(Val::list(&[tmp.clone(), tmpl("(%dbind-end $0 $1)", &[rest, quote(ll.clone())])]));
            ignorable.push(tmp);
        }
        Ok(())
    }

    /// Expand a backquoted form into list-building code.
    pub fn expand_backquote(&mut self, x: &Val, depth: usize) -> Val {
        let w = syms();
        let quote = |v: Val| Val::list(&[Val::sym(w.quote), v]);
        if !x.is_cons() {
            return match x.as_symbol() {
                Some(s) if !is_self_evaluating_symbol(s) => quote(x.clone()),
                _ => x.clone(),
            };
        }
        let head = x.car();
        if head.is_sym(w.unquote) {
            if depth == 1 {
                return x.cadr();
            }
            return Val::list(&[Val::sym(w.list), quote(head), self.expand_backquote(&x.cadr(), depth - 1)]);
        }
        if head.is_sym(w.backquote) {
            return Val::list(&[Val::sym(w.list), quote(head), self.expand_backquote(&x.cadr(), depth + 1)]);
        }
        if !has_unquote(x, depth) {
            return quote(x.clone());
        }
        // A list: collect segments for APPEND.
        let mut segments: Vec<Val> = Vec::new();
        let mut run = ListBuilder::new(); // consecutive single items => one (LIST ...)
        let mut tail = Val::NIL;
        let mut cur = x.clone();
        let flush = |run: &mut ListBuilder, segments: &mut Vec<Val>| {
            if !run.is_empty() {
                let items = std::mem::take(run).finish();
                segments.push(Val::cons(Val::sym(w.list), items));
            }
        };
        loop {
            if !cur.is_cons() {
                if !cur.is_nil() {
                    tail = self.expand_backquote(&cur, depth);
                }
                break;
            }
            // (a . ,b) reads as (a %unquote b)
            if cur.car().is_sym(w.unquote) && cur.cdr().is_cons() && cur.cddr().is_nil() {
                tail = if depth == 1 { cur.cadr() } else { self.expand_backquote(&cur, depth) };
                break;
            }
            let item = cur.car();
            if item.is_cons() && item.car().is_sym(w.unquote_splicing) {
                if depth == 1 {
                    flush(&mut run, &mut segments);
                    segments.push(item.cadr());
                } else {
                    let inner = self.expand_backquote(&item.cadr(), depth - 1);
                    run.push(Val::list(&[Val::sym(w.list), quote(item.car()), inner]));
                }
            } else {
                run.push(self.expand_backquote(&item, depth));
            }
            cur = cur.cdr();
        }
        if segments.is_empty() {
            let items = run.finish();
            return if tail.is_nil() {
                Val::cons(Val::sym(w.list), items)
            } else {
                let mut b = ListBuilder::new();
                b.push(Val::sym(w.list_star));
                b.extend(&items);
                b.push(tail);
                b.finish()
            };
        }
        flush(&mut run, &mut segments);
        if !tail.is_nil() {
            segments.push(tail);
        } else if segments.len() == 1 {
            // a single spliced list must still be copied only if followed by something; keep it as is
            return segments.pop().unwrap();
        }
        Val::cons(Val::sym(w.append), Val::list(&segments))
    }
}

fn has_unquote(x: &Val, depth: usize) -> bool {
    let w = syms();
    let mut cur = x.clone();
    while cur.is_cons() {
        let head = cur.car();
        if head.is_sym(w.unquote) || head.is_sym(w.unquote_splicing) || head.is_sym(w.backquote) {
            return true;
        }
        if head.is_cons() && has_unquote(&head, depth) {
            return true;
        }
        cur = cur.cdr();
    }
    false
}

// ----- special forms

fn sf_quote(_: &mut Interp, form: &Val, _: &Env) -> LResult<Ir> {
    Ok(Ir::Const(form.cadr()))
}

fn sf_function(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let x = form.cadr();
    if let Some(s) = x.as_symbol() {
        if let Some(Entry::Fun(_, var, depth)) = env.lookup_fun(s) {
            let (var, depth) = (var.clone(), *depth);
            return Ok(it.var_ir(&var, depth));
        }
        return Ok(Ir::Function(s));
    }
    if x.is_cons() && x.car().is_sym(syms().lambda) {
        let def = it.walk_lambda(None, &x.cadr(), &x.cddr(), env, None)?;
        return Ok(Ir::Lambda(def));
    }
    if x.is_cons() && x.car().is_sym(syms().setf) {
        let form = tmpl("(%setf-function (quote $0))", &[x.cadr()]);
        return it.walk(&form, env);
    }
    Err(it.syntax_error("Bad FUNCTION form", form))
}

fn sf_lambda(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let def = it.walk_lambda(None, &form.cadr(), &form.cddr(), env, None)?;
    Ok(Ir::Lambda(def))
}

fn sf_if(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let c = it.walk(&form.cadr(), env)?;
    let a = it.walk(&form.caddr(), env)?;
    let b = it.walk(&form.cadddr(), env)?;
    Ok(Ir::If(Box::new(c), Box::new(a), Box::new(b)))
}

fn sf_progn(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    it.walk_body(&form.cdr(), env)
}

fn sf_locally(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    it.walk_locally(&form.cdr(), env)
}

fn sf_eval_when(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    it.walk_body(&form.cddr(), env)
}

fn sf_let(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    it.walk_let(form, env, false)
}

fn sf_let_star(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    it.walk_let(form, env, true)
}

fn sf_setq(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let mut out = Vec::new();
    let mut cur = form.cdr();
    while cur.is_cons() {
        out.push(it.walk_setq_one(&cur.car(), &cur.cadr(), env)?);
        cur = cur.cddr();
    }
    Ok(match out.len() {
        0 => Ir::nil(),
        1 => out.pop().unwrap(),
        _ => Ir::Progn(out),
    })
}

fn sf_flet(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let depth = it.cur_depth();
    let mut stmts = Vec::new();
    let mut env2 = env.clone();
    for f in form.cadr().iter() {
        let Some(name) = f.car().as_symbol() else {
            return Err(it.syntax_error("Bad FLET binding", &f));
        };
        let def = it.walk_lambda(Some(name), &f.cadr(), &f.cddr(), env, Some(name))?;
        let var = it.new_var(name);
        stmts.push(Ir::Bind(var.clone(), Box::new(Ir::Lambda(def))));
        env2 = env2.push(Entry::Fun(name, var, depth));
    }
    stmts.push(it.walk_locally(&form.cddr(), &env2)?);
    Ok(Ir::Progn(stmts))
}

fn sf_labels(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let depth = it.cur_depth();
    let mut stmts = Vec::new();
    let mut env2 = env.clone();
    let mut vars = Vec::new();
    for f in form.cadr().iter() {
        let Some(name) = f.car().as_symbol() else {
            return Err(it.syntax_error("Bad LABELS binding", &f));
        };
        let var = it.new_var(name);
        var.assigned.set(true);
        stmts.push(Ir::Bind(var.clone(), Box::new(Ir::nil())));
        env2 = env2.push(Entry::Fun(name, var.clone(), depth));
        vars.push((name, var));
    }
    for (f, (name, var)) in form.cadr().iter().zip(vars) {
        let def = it.walk_lambda(Some(name), &f.cadr(), &f.cddr(), &env2, Some(name))?;
        stmts.push(Ir::SetLocal(var, Box::new(Ir::Lambda(def))));
    }
    stmts.push(it.walk_locally(&form.cddr(), &env2)?);
    Ok(Ir::Progn(stmts))
}

fn sf_macrolet(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let mut env2 = env.clone();
    for m in form.cadr().iter() {
        let Some(name) = m.car().as_symbol() else {
            return Err(it.syntax_error("Bad MACROLET binding", &m));
        };
        let saved = std::mem::take(&mut it.fn_stack);
        let expander = it.make_macro_expander(name, &m.cadr(), &m.cddr());
        it.fn_stack = saved;
        env2 = env2.push(Entry::Macro(name, expander?));
    }
    it.walk_locally(&form.cddr(), &env2)
}

fn sf_symbol_macrolet(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let mut env2 = env.clone();
    for b in form.cadr().iter() {
        let Some(name) = b.car().as_symbol() else {
            return Err(it.syntax_error("Bad SYMBOL-MACROLET binding", &b));
        };
        env2 = env2.push(Entry::SymMacro(name, b.cadr()));
    }
    it.walk_locally(&form.cddr(), &env2)
}

fn sf_block(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let Some(name) = form.cadr().as_symbol() else {
        return Err(it.syntax_error("Bad BLOCK name", form));
    };
    let var = it.new_var(name);
    let env2 = env.push(Entry::Block(name, var.clone(), it.cur_depth()));
    let body = it.walk_body(&form.cddr(), &env2)?;
    Ok(Ir::Block(var, Box::new(body)))
}

fn sf_return_from(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let Some(name) = form.cadr().as_symbol() else {
        return Err(it.syntax_error("Bad RETURN-FROM", form));
    };
    let found = env.iter().find_map(|e| match e {
        Entry::Block(n, var, depth) if *n == name => Some((var.clone(), *depth)),
        _ => None,
    });
    let Some((var, depth)) = found else {
        return Err(it.program_error(format!("RETURN-FROM: no block named {} is visible", name.name())));
    };
    let loc = it.var_loc(&var, depth);
    let v = it.walk(&form.caddr(), env)?;
    Ok(Ir::ReturnFrom(loc, Box::new(v)))
}

fn is_tag(v: &Val) -> bool {
    v.is_symbol() || v.is_fixnum()
}

fn sf_tagbody(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let var = it.new_var(Symbol::intern("TAGBODY"));
    let tags: Vec<Val> = form.cdr().iter().filter(is_tag).collect();
    let env2 = env.push(Entry::Tags(var.clone(), tags, it.cur_depth()));
    let mut stmts = Vec::new();
    let mut targets = Vec::new();
    for item in form.cdr().iter() {
        if is_tag(&item) {
            targets.push(stmts.len() as u32);
        } else {
            stmts.push(it.walk(&item, &env2)?);
        }
    }
    Ok(Ir::Tagbody(var, stmts, targets))
}

fn sf_go(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let tag = form.cadr();
    let found = env.iter().find_map(|e| match e {
        Entry::Tags(var, tags, depth) => tags.iter().position(|t| t.eql(&tag)).map(|i| (var.clone(), *depth, i as u32)),
        _ => None,
    });
    let Some((var, depth, index)) = found else {
        return Err(it.program_error(format!("GO: no tag named {} is visible", crate::printer::prin1_to_string(&tag))));
    };
    Ok(Ir::Go(it.var_loc(&var, depth), index))
}

fn sf_catch(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let tag = it.walk(&form.cadr(), env)?;
    let body = it.walk_body(&form.cddr(), env)?;
    Ok(Ir::Catch(Box::new(tag), Box::new(body)))
}

fn sf_throw(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let tag = it.walk(&form.cadr(), env)?;
    let v = it.walk(&form.caddr(), env)?;
    Ok(Ir::Throw(Box::new(tag), Box::new(v)))
}

fn sf_unwind_protect(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let body = it.walk(&form.cadr(), env)?;
    let cleanup = it.walk_body(&form.cddr(), env)?;
    Ok(Ir::UnwindProtect(Box::new(body), Box::new(cleanup)))
}

fn sf_the(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let ty = it.parse_type_or_t(&form.cadr());
    let x = it.walk(&form.caddr(), env)?;
    Ok(if ty.is_t() { x } else { Ir::The(ty, Box::new(x)) })
}

fn sf_declare(_: &mut Interp, _: &Val, _: &Env) -> LResult<Ir> {
    Ok(Ir::nil())
}

fn sf_mv_call(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let f = it.walk(&form.cadr(), env)?;
    let args = it.walk_args(&form.cddr(), env)?;
    Ok(Ir::MvCall(Box::new(f), args))
}

fn sf_mv_prog1(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let first = it.walk(&form.cadr(), env)?;
    let rest = it.walk_body(&form.cddr(), env)?;
    Ok(Ir::MvProg1(Box::new(first), Box::new(rest)))
}

fn sf_mv_bind(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let (decls, forms) = split_body(&form.cdddr(), false);
    let specials = decl_specials(&decls);
    let depth = it.cur_depth();
    let values = it.walk(&form.caddr(), env)?;
    let mut env2 = env.clone();
    let mut vars = Vec::new();
    let mut dyn_binds = Vec::new();
    for v in form.cadr().iter() {
        let Some(s) = v.as_symbol() else {
            return Err(it.syntax_error("Bad MULTIPLE-VALUE-BIND variable", &v));
        };
        let var = it.new_var(s);
        if it.is_special(s, &specials) {
            dyn_binds.push((s, var.clone()));
        } else {
            env2 = env2.push(Entry::Var(s, var.clone(), depth));
        }
        vars.push(var);
    }
    it.apply_type_decls(&decls, &env2);
    let mut body = it.walk_body(&forms, &env2)?;
    for (s, var) in dyn_binds.into_iter().rev() {
        body = Ir::DynBind(s, Box::new(Ir::Local(var)), Box::new(body));
    }
    Ok(Ir::Progn(vec![Ir::MvBind(vars, Box::new(values)), body]))
}

fn sf_handler_bind(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let mut hs = Vec::new();
    for b in form.cadr().iter() {
        let ty = match parse_type(it, &b.car()) {
            Ok(t) => Rc::new(t),
            Err(e) => return Err(e),
        };
        let h = it.walk(&b.cadr(), env)?;
        hs.push((ty, h));
    }
    let body = it.walk_body(&form.cddr(), env)?;
    Ok(Ir::HandlerBind(hs, Box::new(body)))
}

fn sf_backquote(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let expansion = it.expand_backquote(&form.cadr(), 1);
    it.walk(&expansion, env)
}

fn sf_funcall(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let w = syms();
    let f = form.cadr();
    let args = form.cddr();
    if f.is_cons() && f.car().is_sym(w.function) {
        let target = f.cadr();
        if target.is_symbol() || (target.is_cons() && target.car().is_sym(w.lambda)) {
            return it.walk(&Val::cons(target, args), env);
        }
    }
    if f.is_cons() && f.car().is_sym(w.lambda) {
        return it.walk(&Val::cons(f, args), env);
    }
    let fir = it.walk(&f, env)?;
    let args = it.walk_args(&args, env)?;
    Ok(Ir::Funcall(Box::new(fir), args))
}

fn sf_defun(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let name = form.cadr();
    let (sym, setf) = if name.is_cons() && name.car().is_sym(syms().setf) {
        (name.cadr().as_symbol(), true)
    } else {
        (name.as_symbol(), false)
    };
    let Some(sym) = sym else {
        return Err(it.syntax_error("Bad function name", form));
    };
    let def = it.walk_lambda(Some(sym), &form.caddr(), &form.cdddr(), env, Some(sym))?;
    if setf {
        return Ok(Ir::CallGlobal(Symbol::intern("%DEFSETF-FUNCTION"), vec![Ir::Const(Val::sym(sym)), Ir::Lambda(def)]));
    }
    Ok(Ir::CallGlobal(Symbol::intern("%DEFUN"), vec![Ir::Const(Val::sym(sym)), Ir::Lambda(def), source_file(it)]))
}

/// The file the code that is being compiled comes from, for `note_definition`.
fn source_file(it: &Interp) -> Ir {
    Ir::Const(match &it.source_file {
        Some(path) => Val::string(&**path),
        None => Val::NIL,
    })
}

fn sf_defmacro(it: &mut Interp, form: &Val, _env: &Env) -> LResult<Ir> {
    let Some(name) = form.cadr().as_symbol() else {
        return Err(it.syntax_error("Bad macro name", form));
    };
    let saved = std::mem::take(&mut it.fn_stack);
    let expander = it.make_macro_expander(name, &form.caddr(), &form.cdddr());
    it.fn_stack = saved;
    let expander = expander?;
    let indentation = match crate::pprint::macro_indentation(&form.caddr()) {
        Some(n) => Val::fixnum(n as i64),
        None => Val::NIL,
    };
    Ok(Ir::CallGlobal(
        Symbol::intern("%DEFMACRO"),
        vec![Ir::Const(Val::sym(name)), Ir::Const(expander), Ir::Const(indentation), source_file(it)],
    ))
}

fn sf_defvar(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let Some(name) = form.cadr().as_symbol() else {
        return Err(it.syntax_error("Bad variable name", form));
    };
    it.cell(name).special = true;
    let always = form.car().as_symbol().is_some_and(|s| s.name() == "DEFPARAMETER");
    let has_init = form.cddr().is_cons();
    let mut stmts = Vec::new();
    if has_init {
        let init = it.walk(&form.caddr(), env)?;
        let set = Ir::SetGlobal(name, Box::new(init));
        if always {
            stmts.push(set);
        } else {
            let boundp = Ir::CallGlobal(Symbol::intern("BOUNDP"), vec![Ir::Const(Val::sym(name))]);
            stmts.push(Ir::If(Box::new(boundp), Box::new(Ir::nil()), Box::new(set)));
        }
    }
    stmts.push(Ir::Const(Val::sym(name)));
    Ok(Ir::Progn(stmts))
}

fn sf_defconstant(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let Some(name) = form.cadr().as_symbol() else {
        return Err(it.syntax_error("Bad constant name", form));
    };
    let init = it.walk(&form.caddr(), env)?;
    Ok(Ir::CallGlobal(Symbol::intern("%DEFCONSTANT"), vec![Ir::Const(Val::sym(name)), init]))
}

fn sf_declaim(it: &mut Interp, form: &Val, _: &Env) -> LResult<Ir> {
    for d in form.cdr().iter() {
        if d.car().is_sym(syms().special) {
            for s in d.cdr().iter().filter_map(|v| v.as_symbol()) {
                it.cell(s).special = true;
            }
        }
    }
    Ok(Ir::nil())
}

fn sf_load_time_value(it: &mut Interp, form: &Val, _: &Env) -> LResult<Ir> {
    let saved = std::mem::take(&mut it.fn_stack);
    let r = it.eval_form(&form.cadr());
    it.fn_stack = saved;
    Ok(Ir::Const(r?))
}

fn sf_destructuring_bind(it: &mut Interp, form: &Val, env: &Env) -> LResult<Ir> {
    let expansion = it.expand_destructuring(&form.cadr(), &form.caddr(), &form.cdddr(), None)?;
    it.walk(&expansion, env)
}

fn sf_ignore(_: &mut Interp, _: &Val, _: &Env) -> LResult<Ir> {
    Ok(Ir::nil())
}

pub fn install_special_forms(it: &mut Interp) {
    let table: &[(&str, SpecialForm)] = &[
        ("QUOTE", sf_quote),
        ("FUNCTION", sf_function),
        ("LAMBDA", sf_lambda),
        ("IF", sf_if),
        ("PROGN", sf_progn),
        ("LOCALLY", sf_locally),
        ("EVAL-WHEN", sf_eval_when),
        ("LET", sf_let),
        ("LET*", sf_let_star),
        ("SETQ", sf_setq),
        ("FLET", sf_flet),
        ("LABELS", sf_labels),
        ("MACROLET", sf_macrolet),
        ("SYMBOL-MACROLET", sf_symbol_macrolet),
        ("BLOCK", sf_block),
        ("RETURN-FROM", sf_return_from),
        ("TAGBODY", sf_tagbody),
        ("GO", sf_go),
        ("CATCH", sf_catch),
        ("THROW", sf_throw),
        ("UNWIND-PROTECT", sf_unwind_protect),
        ("THE", sf_the),
        ("DECLARE", sf_declare),
        ("MULTIPLE-VALUE-CALL", sf_mv_call),
        ("MULTIPLE-VALUE-PROG1", sf_mv_prog1),
        ("MULTIPLE-VALUE-BIND", sf_mv_bind),
        ("HANDLER-BIND", sf_handler_bind),
        ("%BACKQUOTE", sf_backquote),
        ("FUNCALL", sf_funcall),
        ("DEFUN", sf_defun),
        ("DEFMACRO", sf_defmacro),
        ("DEFVAR", sf_defvar),
        ("DEFPARAMETER", sf_defvar),
        ("DEFCONSTANT", sf_defconstant),
        ("DECLAIM", sf_declaim),
        ("PROCLAIM", sf_ignore),
        ("LOAD-TIME-VALUE", sf_load_time_value),
        ("DESTRUCTURING-BIND", sf_destructuring_bind),
    ];
    for (name, f) in table {
        it.special_forms.insert(Symbol::intern(name), *f);
    }
    crate::stochastic::install_special_forms(it);
}
