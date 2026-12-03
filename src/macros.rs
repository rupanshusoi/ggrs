//! Macros implemented in Rust: `setf` and the modify macros, and `loop`.

use crate::interp::{Interp, LResult};
use crate::symbol::{Symbol, syms};
use crate::value::*;
use crate::walker::{Entry, Env, NativeMacro, tmpl};
use std::rc::Rc;

pub fn define_macro(it: &mut Interp, name: &str, f: impl Fn(&mut Interp, &Val, &Env) -> LResult<Val> + 'static) {
    let m = Val::new_obj(Payload::NativeMacro(NativeMacro(Rc::new(f))));
    it.fn_epoch += 1;
    let c = it.cell(Symbol::intern(name));
    c.macro_fn = Some(m);
    c.function = Val::unbound();
}

fn quote(v: Val) -> Val {
    Val::list(&[Val::sym(syms().quote), v])
}

fn is_trivial(v: &Val) -> bool {
    !v.is_cons() || v.car().is_sym(syms().quote)
}

fn uninterned(name: &str) -> Val {
    Val::sym(Symbol::uninterned(name))
}

// ----- setf

/// Setters whose expansion is a template over the place's arguments (`$0`..) and the value (`$9`).
fn builtin_setter(name: &str) -> Option<&'static str> {
    Some(match name {
        "CAR" | "FIRST" => "(%set-car $0 $9)",
        "CDR" | "REST" => "(%set-cdr $0 $9)",
        "CADR" | "SECOND" => "(%set-car (cdr $0) $9)",
        "CDDR" => "(%set-cdr (cdr $0) $9)",
        "CAAR" => "(%set-car (car $0) $9)",
        "CDAR" => "(%set-cdr (car $0) $9)",
        "CADDR" | "THIRD" => "(%set-car (cddr $0) $9)",
        "CADDDR" | "FOURTH" => "(%set-car (cdddr $0) $9)",
        "NTH" => "(%set-nth $0 $1 $9)",
        "AREF" | "SVREF" | "ELT" | "CHAR" | "SCHAR" => "(%set-elt $0 $1 $9)",
        "GETHASH" => "(%puthash $0 $1 $9)",
        "GET" => "(%put $0 $1 $9)",
        "SYMBOL-VALUE" => "(set $0 $9)",
        "SYMBOL-FUNCTION" | "FDEFINITION" => "(%set-fdefinition $0 $9)",
        "MACRO-FUNCTION" => "(%set-macro-function $0 $9)",
        "SLOT-VALUE" => "(%set-slot-value $0 $1 $9)",
        "SYMBOL-PLIST" => "(%set-symbol-plist $0 $9)",
        _ => return None,
    })
}

fn is_macro_place(it: &mut Interp, head: Symbol, env: &Env) -> bool {
    match env.lookup_fun(head) {
        Some(Entry::Macro(..)) => true,
        Some(_) => false,
        None => {
            let c = it.cell(head);
            c.macro_fn.is_some() && c.setf_expander.is_none() && c.setf_fn.is_none() && builtin_setter(head.name()).is_none()
        }
    }
}

fn setf_one(it: &mut Interp, place: &Val, value: &Val, env: &Env) -> LResult<Val> {
    let w = syms();
    if place.is_symbol() {
        let (exp, expanded) = it.macroexpand_1(place, env)?;
        if expanded {
            return setf_one(it, &exp, value, env);
        }
        return Ok(Val::list(&[Val::sym(w.setq), place.clone(), value.clone()]));
    }
    let head = match place.car().as_symbol() {
        Some(s) if place.is_cons() => s,
        _ => return Err(it.program_error(format!("SETF: bad place {}", crate::printer::prin1_to_string(place)))),
    };
    let args = place.cdr();
    if is_macro_place(it, head, env) {
        let (exp, _) = it.macroexpand_1(place, env)?;
        return setf_one(it, &exp, value, env);
    }
    if let Some(expander) = it.cell(head).setf_expander.clone() {
        let mut call = vec![value.clone()];
        call.extend(args.iter());
        return it.apply(&expander, &call);
    }
    if it.cell(head).setf_fn.is_none() {
        match head.name() {
            "THE" => return setf_one(it, &args.cadr(), value, env),
            "GETF" => {
                let tmp = uninterned("NEW");
                return Ok(tmpl(
                    "(let (($0 $1)) (setf $2 (%putf $2 $3 $0)) $0)",
                    &[tmp, value.clone(), args.car(), args.cadr()],
                ));
            }
            "VALUES" => {
                let temps: Vec<Val> = args.iter().map(|_| Val::sym(it.gensym("V"))).collect();
                let mut sets = ListBuilder::new();
                for (p, t) in args.iter().zip(temps.iter()) {
                    sets.push(tmpl("(setf $0 $1)", &[p, t.clone()]));
                }
                return Ok(tmpl(
                    "(multiple-value-bind $0 $1 $@2 (values $@0))",
                    &[Val::list(&temps), value.clone(), sets.finish()],
                ));
            }
            name => {
                if let Some(t) = builtin_setter(name) {
                    let mut a: Vec<Val> = (0..9).map(|i| args.nth(i)).collect();
                    a.push(value.clone());
                    return Ok(tmpl(t, &a));
                }
            }
        }
    }
    // (defun (setf head) (new-value args...))
    if args.iter().all(|a| is_trivial(&a)) || is_trivial(value) {
        return Ok(tmpl("(%funcall-setf (quote $0) $1 $@2)", &[Val::sym(head), value.clone(), args]));
    }
    let mut bindings = ListBuilder::new();
    let mut temps = ListBuilder::new();
    for a in args.iter() {
        let t = Val::sym(it.gensym("A"));
        bindings.push(Val::list(&[t.clone(), a]));
        temps.push(t);
    }
    Ok(tmpl(
        "(let* $0 (%funcall-setf (quote $1) $2 $@3))",
        &[bindings.finish(), Val::sym(head), value.clone(), temps.finish()],
    ))
}

fn expand_setf(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let mut pairs = form.cdr();
    let n = pairs.list_len();
    if n % 2 != 0 {
        return Err(it.program_error("odd number of arguments to SETF"));
    }
    if n == 2 {
        return setf_one(it, &pairs.car(), &pairs.cadr(), env);
    }
    let mut b = ListBuilder::new();
    b.push(Val::sym(syms().progn));
    while pairs.is_cons() {
        b.push(tmpl("(setf $0 $1)", &[pairs.car(), pairs.cadr()]));
        pairs = pairs.cddr();
    }
    Ok(b.finish())
}

/// Rewrite a place so that its subforms are evaluated only once: the bindings
/// to establish (for `let*`) and the place to read and write inside them.
fn place_temps(it: &mut Interp, place: &Val, env: &Env) -> LResult<(Vec<Val>, Val)> {
    if !place.is_cons() {
        if place.is_symbol() {
            let (exp, expanded) = it.macroexpand_1(place, env)?;
            if expanded {
                return place_temps(it, &exp, env);
            }
        }
        return Ok((Vec::new(), place.clone()));
    }
    let Some(head) = place.car().as_symbol() else {
        return Ok((Vec::new(), place.clone()));
    };
    if is_macro_place(it, head, env) {
        let (exp, _) = it.macroexpand_1(place, env)?;
        return place_temps(it, &exp, env);
    }
    if head.name() == "THE" {
        let (b, p) = place_temps(it, &place.caddr(), env)?;
        return Ok((b, Val::list(&[place.car(), place.cadr(), p])));
    }
    let mut bindings = Vec::new();
    let mut new_place = ListBuilder::new();
    new_place.push(place.car());
    for (i, a) in place.cdr().iter().enumerate() {
        if head.name() == "GETF" && i == 0 {
            let (b, p) = place_temps(it, &a, env)?;
            bindings.extend(b);
            new_place.push(p);
        } else if is_trivial(&a) {
            new_place.push(a);
        } else {
            let t = Val::sym(it.gensym("P"));
            bindings.push(Val::list(&[t.clone(), a]));
            new_place.push(t);
        }
    }
    Ok((bindings, new_place.finish()))
}

fn with_bindings(bindings: Vec<Val>, body: Val) -> Val {
    if bindings.is_empty() { body } else { tmpl("(let* $0 $1)", &[Val::list(&bindings), body]) }
}

/// `(setf place (f place))` with single evaluation of the place's subforms.
fn modify(it: &mut Interp, place: &Val, env: &Env, f: impl FnOnce(&Val) -> Val) -> LResult<Val> {
    let (bindings, p) = place_temps(it, place, env)?;
    let new_value = f(&p);
    Ok(with_bindings(bindings, tmpl("(setf $0 $1)", &[p, new_value])))
}

fn install_setf(it: &mut Interp) {
    define_macro(it, "SETF", expand_setf);
    define_macro(it, "PSETF", |it, form, _| {
        let mut bindings = ListBuilder::new();
        let mut sets = ListBuilder::new();
        let mut cur = form.cdr();
        while cur.is_cons() {
            let t = Val::sym(it.gensym("N"));
            bindings.push(Val::list(&[t.clone(), cur.cadr()]));
            sets.push(tmpl("(setf $0 $1)", &[cur.car(), t]));
            cur = cur.cddr();
        }
        Ok(tmpl("(let $0 $@1 nil)", &[bindings.finish(), sets.finish()]))
    });
    define_macro(it, "PSETQ", |_, form, _| Ok(Val::cons(Val::intern("PSETF"), form.cdr())));
    define_macro(it, "INCF", |it, form, env| {
        let delta = if form.cddr().is_cons() { form.caddr() } else { Val::fixnum(1) };
        modify(it, &form.cadr(), env, |p| tmpl("(+ $0 $1)", &[p.clone(), delta]))
    });
    define_macro(it, "DECF", |it, form, env| {
        let delta = if form.cddr().is_cons() { form.caddr() } else { Val::fixnum(1) };
        modify(it, &form.cadr(), env, |p| tmpl("(- $0 $1)", &[p.clone(), delta]))
    });
    define_macro(it, "PUSH", |it, form, env| {
        let item = form.cadr();
        let (mut bindings, p) = place_temps(it, &form.caddr(), env)?;
        let item_form = if is_trivial(&item) {
            item
        } else {
            let t = Val::sym(it.gensym("I"));
            bindings.insert(0, Val::list(&[t.clone(), item]));
            t
        };
        Ok(with_bindings(bindings, tmpl("(setf $0 (cons $1 $0))", &[p, item_form])))
    });
    define_macro(it, "PUSHNEW", |it, form, env| {
        let item = form.cadr();
        let (mut bindings, p) = place_temps(it, &form.caddr(), env)?;
        let t = Val::sym(it.gensym("I"));
        bindings.insert(0, Val::list(&[t.clone(), item]));
        Ok(with_bindings(bindings, tmpl("(setf $0 (adjoin $1 $0 $@2))", &[p, t, form.cdddr()])))
    });
    define_macro(it, "POP", |it, form, env| {
        let (bindings, p) = place_temps(it, &form.cadr(), env)?;
        let t = Val::sym(it.gensym("L"));
        Ok(with_bindings(bindings, tmpl("(let (($0 $1)) (setf $1 (cdr $0)) (car $0))", &[t, p])))
    });
    for (name, func) in [
        ("APPENDF", "APPEND"),
        ("NCONCF", "NCONC"),
        ("UNIONF", "UNION"),
        ("MAXF", "MAX"),
        ("MINF", "MIN"),
    ] {
        define_macro(it, name, move |it, form, env| {
            modify(it, &form.cadr(), env, |p| Val::cons(Val::intern(func), Val::cons(p.clone(), form.cddr())))
        });
    }
    for (name, func) in [("DELETEF", "DELETE"), ("REMOVEF", "REMOVE")] {
        define_macro(it, name, move |it, form, env| {
            modify(it, &form.cadr(), env, |p| {
                Val::cons(Val::intern(func), Val::cons(form.caddr(), Val::cons(p.clone(), form.cdddr())))
            })
        });
    }
    define_macro(it, "REMF", |it, form, env| {
        let (bindings, p) = place_temps(it, &form.cadr(), env)?;
        let found = Val::sym(it.gensym("F"));
        Ok(with_bindings(
            bindings,
            tmpl("(let (($0 (%plist-find $1 $2))) (when $0 (setf $1 (%remf $1 $2)) t))", &[found, p, form.caddr()]),
        ))
    });
    define_macro(it, "ROTATEF", |it, form, env| {
        let places = form.cdr().to_vec();
        if places.len() < 2 {
            return Ok(Val::NIL);
        }
        let mut bindings = Vec::new();
        let mut ps = Vec::new();
        for p in &places {
            let (b, np) = place_temps(it, p, env)?;
            bindings.extend(b);
            ps.push(np);
        }
        let temps: Vec<Val> = ps.iter().map(|_| Val::sym(it.gensym("R"))).collect();
        for (t, p) in temps.iter().zip(ps.iter()) {
            bindings.push(Val::list(&[t.clone(), p.clone()]));
        }
        let mut body = ListBuilder::new();
        body.push(Val::sym(syms().progn));
        for (i, p) in ps.iter().enumerate() {
            body.push(tmpl("(setf $0 $1)", &[p.clone(), temps[(i + 1) % temps.len()].clone()]));
        }
        body.push(Val::NIL);
        Ok(with_bindings(bindings, body.finish()))
    });
    define_macro(it, "SHIFTF", |it, form, env| {
        let items = form.cdr().to_vec();
        if items.len() < 2 {
            return Ok(form.cadr());
        }
        let (places, newvalue) = items.split_at(items.len() - 1);
        let mut bindings = Vec::new();
        let mut ps = Vec::new();
        for p in places {
            let (b, np) = place_temps(it, p, env)?;
            bindings.extend(b);
            ps.push(np);
        }
        let temps: Vec<Val> = ps.iter().map(|_| Val::sym(it.gensym("S"))).collect();
        for (t, p) in temps.iter().zip(ps.iter()) {
            bindings.push(Val::list(&[t.clone(), p.clone()]));
        }
        let mut body = ListBuilder::new();
        body.push(Val::sym(syms().progn));
        for (i, p) in ps.iter().enumerate() {
            let v = if i + 1 < temps.len() { temps[i + 1].clone() } else { newvalue[0].clone() };
            body.push(tmpl("(setf $0 $1)", &[p.clone(), v]));
        }
        body.push(temps[0].clone());
        Ok(with_bindings(bindings, body.finish()))
    });
}

// ----- loop

fn loop_kw(v: &Val) -> Option<&'static str> {
    v.as_symbol().map(|s| s.name())
}

fn is_kw(v: Option<&Val>, names: &[&str]) -> bool {
    v.and_then(loop_kw).is_some_and(|n| names.contains(&n))
}

struct ListAcc {
    var: Val,
    tail: Val,
}

struct LoopState<'a> {
    it: &'a mut Interp,
    forms: Vec<Val>,
    pos: usize,
    name: Val,
    bindings: Vec<Val>,
    prologue: Vec<Val>,
    first: Vec<Val>,
    rest: Vec<Val>,
    body: Vec<Val>,
    epilogue: Vec<Val>,
    result: Option<Val>,
    list_accs: Vec<ListAcc>,
    num_accs: Vec<Val>,
    default_list: Option<usize>,
    default_num: Option<Val>,
    end_tag: Val,
}

const BODY_KEYWORDS: &[&str] = &[
    "DO", "DOING", "COLLECT", "COLLECTING", "APPEND", "APPENDING", "NCONC", "NCONCING", "SUM", "SUMMING", "COUNT",
    "COUNTING", "MAXIMIZE", "MAXIMIZING", "MINIMIZE", "MINIMIZING", "WHEN", "IF", "UNLESS", "WHILE", "UNTIL", "RETURN",
    "ALWAYS", "NEVER", "THEREIS",
];

const FOR_PREPOSITIONS: &[&str] = &[
    "IN", "ON", "=", "ACROSS", "FROM", "UPFROM", "DOWNFROM", "TO", "UPTO", "BELOW", "DOWNTO", "ABOVE", "BY", "BEING",
];

impl LoopState<'_> {
    fn err(&mut self, msg: &str) -> crate::interp::Unwind {
        self.it.program_error(format!("LOOP: {msg}"))
    }

    fn peek(&self) -> Option<&Val> {
        self.forms.get(self.pos)
    }

    fn next(&mut self, what: &str) -> LResult<Val> {
        match self.forms.get(self.pos) {
            Some(v) => {
                self.pos += 1;
                Ok(v.clone())
            }
            None => Err(self.err(&format!("missing {what}"))),
        }
    }

    fn accept(&mut self, names: &[&str]) -> bool {
        if is_kw(self.peek(), names) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn gensym(&mut self, prefix: &str) -> Val {
        Val::sym(self.it.gensym(prefix))
    }

    fn bind(&mut self, var: Val, init: Val) {
        self.bindings.push(Val::list(&[var, init]));
    }

    /// The forms that follow `do`, `initially` or `finally`: everything up to the next atom.
    fn compound_forms(&mut self) -> Vec<Val> {
        let mut out = Vec::new();
        while self.peek().is_some_and(|f| f.is_cons()) {
            out.push(self.forms[self.pos].clone());
            self.pos += 1;
        }
        out
    }

    /// Bind every variable of a (possibly destructuring) pattern to NIL.
    fn bind_pattern(&mut self, pat: &Val) {
        if pat.is_nil() {
            return;
        }
        if pat.is_cons() {
            self.bind_pattern(&pat.car());
            self.bind_pattern(&pat.cdr());
        } else {
            self.bind(pat.clone(), Val::NIL);
        }
    }

    /// Code assigning the parts of `value` to the variables of `pat`.
    fn assign_pattern(&mut self, pat: &Val, value: Val) -> Val {
        if pat.is_nil() {
            return value;
        }
        if !pat.is_cons() {
            return Val::list(&[Val::sym(syms().setq), pat.clone(), value]);
        }
        fn walk(pat: &Val, access: Val, out: &mut ListBuilder) {
            if pat.is_nil() {
                return;
            }
            if !pat.is_cons() {
                out.push(Val::list(&[Val::sym(syms().setq), pat.clone(), access]));
                return;
            }
            walk(&pat.car(), tmpl("(car $0)", &[access.clone()]), out);
            walk(&pat.cdr(), tmpl("(cdr $0)", &[access]), out);
        }
        let tmp = self.gensym("D");
        let mut sets = ListBuilder::new();
        walk(pat, tmp.clone(), &mut sets);
        tmpl("(let (($0 $1)) $@2)", &[tmp, value, sets.finish()])
    }

    fn end_when(&self, test: Val) -> Val {
        tmpl("(when $0 (go $1))", &[test, self.end_tag.clone()])
    }

    fn parse_with(&mut self) -> LResult<()> {
        loop {
            let var = self.next("a variable after WITH")?;
            if self.accept(&["OF-TYPE"]) {
                self.next("a type")?;
            }
            let init = if self.accept(&["="]) { self.next("a value after =")? } else { Val::NIL };
            if var.is_cons() {
                let tmp = self.gensym("W");
                self.bind(tmp.clone(), init);
                fn walk(st: &mut LoopState, pat: &Val, access: Val) {
                    if pat.is_nil() {
                        return;
                    }
                    if !pat.is_cons() {
                        st.bind(pat.clone(), access);
                        return;
                    }
                    walk(st, &pat.car(), tmpl("(car $0)", &[access.clone()]));
                    walk(st, &pat.cdr(), tmpl("(cdr $0)", &[access]));
                }
                walk(self, &var, tmp);
            } else {
                self.bind(var, init);
            }
            if !self.accept(&["AND"]) {
                return Ok(());
            }
        }
    }

    fn parse_for(&mut self) -> LResult<()> {
        loop {
            let var = self.next("a variable after FOR")?;
            if self.accept(&["OF-TYPE"]) {
                self.next("a type")?;
            } else if self.peek().is_some_and(|t| t.is_symbol()) && !is_kw(self.peek(), FOR_PREPOSITIONS) {
                // a simple type specifier: `for i fixnum from 0`
                self.pos += 1;
            }
            let prep = self.next("a preposition in FOR")?;
            match loop_kw(&prep) {
                Some("IN") => {
                    let list = self.next("a list")?;
                    let by = if self.accept(&["BY"]) { Some(self.next("a step function")?) } else { None };
                    let tmp = self.gensym("L");
                    self.bind(tmp.clone(), list);
                    let step = match by {
                        Some(f) => {
                            let fv = self.gensym("BY");
                            self.bind(fv.clone(), f);
                            tmpl("(setq $0 (funcall $1 $0))", &[tmp.clone(), fv])
                        }
                        None => tmpl("(setq $0 (cdr $0))", &[tmp.clone()]),
                    };
                    self.bind_pattern(&var);
                    let test = self.end_when(tmpl("(endp $0)", &[tmp.clone()]));
                    let set = self.assign_pattern(&var, tmpl("(car $0)", &[tmp]));
                    self.first.push(test.clone());
                    self.first.push(set.clone());
                    self.rest.push(step);
                    self.rest.push(test);
                    self.rest.push(set);
                }
                Some("ON") => {
                    let list = self.next("a list")?;
                    let by = if self.accept(&["BY"]) { Some(self.next("a step function")?) } else { None };
                    let simple = var.is_symbol() && !var.is_nil();
                    let tmp = if simple { var.clone() } else { self.gensym("L") };
                    self.bind(tmp.clone(), list);
                    let step = match by {
                        Some(f) => {
                            let fv = self.gensym("BY");
                            self.bind(fv.clone(), f);
                            tmpl("(setq $0 (funcall $1 $0))", &[tmp.clone(), fv])
                        }
                        None => tmpl("(setq $0 (cdr $0))", &[tmp.clone()]),
                    };
                    let test = self.end_when(tmpl("(atom $0)", &[tmp.clone()]));
                    self.first.push(test.clone());
                    self.rest.push(step);
                    self.rest.push(test);
                    if !simple {
                        self.bind_pattern(&var);
                        let set = self.assign_pattern(&var, tmp);
                        self.first.push(set.clone());
                        self.rest.push(set);
                    }
                }
                Some("=") => {
                    let init = self.next("a value after =")?;
                    let then = if self.accept(&["THEN"]) { self.next("a form after THEN")? } else { init.clone() };
                    self.bind_pattern(&var);
                    let set_first = self.assign_pattern(&var, init);
                    let set_rest = self.assign_pattern(&var, then);
                    self.first.push(set_first);
                    self.rest.push(set_rest);
                }
                Some("ACROSS") => {
                    let vector = self.next("a vector")?;
                    let (vec, idx, len) = (self.gensym("V"), self.gensym("I"), self.gensym("N"));
                    self.bind(vec.clone(), vector);
                    self.bind(idx.clone(), Val::fixnum(0));
                    self.bind(len.clone(), tmpl("(length $0)", &[vec.clone()]));
                    self.bind_pattern(&var);
                    let test = self.end_when(tmpl("(>= $0 $1)", &[idx.clone(), len]));
                    let set = self.assign_pattern(&var, tmpl("(aref $0 $1)", &[vec, idx.clone()]));
                    self.first.push(test.clone());
                    self.first.push(set.clone());
                    self.rest.push(tmpl("(setq $0 (1+ $0))", &[idx]));
                    self.rest.push(test);
                    self.rest.push(set);
                }
                Some("BEING") => {
                    self.accept(&["THE", "EACH"]);
                    let kind = self.next("HASH-KEYS or HASH-VALUES")?;
                    let keys = match loop_kw(&kind) {
                        Some("HASH-KEY" | "HASH-KEYS") => true,
                        Some("HASH-VALUE" | "HASH-VALUES") => false,
                        _ => return Err(self.err("only hash table iteration is supported after BEING")),
                    };
                    if !self.accept(&["OF", "IN"]) {
                        return Err(self.err("expected OF or IN"));
                    }
                    let table = self.next("a hash table")?;
                    let mut other = Val::NIL;
                    if self.accept(&["USING"]) {
                        other = self.next("a USING clause")?.cadr();
                    }
                    let tmp = self.gensym("H");
                    self.bind(tmp.clone(), tmpl("(hash-table-alist $0)", &[table]));
                    self.bind_pattern(&var);
                    self.bind_pattern(&other);
                    let test = self.end_when(tmpl("(endp $0)", &[tmp.clone()]));
                    let (key_form, value_form) =
                        (tmpl("(car (car $0))", &[tmp.clone()]), tmpl("(cdr (car $0))", &[tmp.clone()]));
                    let (mine, theirs) = if keys { (key_form, value_form) } else { (value_form, key_form) };
                    let set = self.assign_pattern(&var, mine);
                    let set_other = if other.is_nil() { None } else { Some(self.assign_pattern(&other, theirs)) };
                    self.first.push(test.clone());
                    self.first.push(set.clone());
                    self.rest.push(tmpl("(setq $0 (cdr $0))", &[tmp]));
                    self.rest.push(test);
                    self.rest.push(set);
                    if let Some(s) = set_other {
                        self.first.push(s.clone());
                        self.rest.push(s);
                    }
                }
                Some("FROM" | "UPFROM" | "DOWNFROM" | "TO" | "UPTO" | "BELOW" | "DOWNTO" | "ABOVE" | "BY") => {
                    self.pos -= 1;
                    let mut start = Val::fixnum(0);
                    let mut limit: Option<(Val, bool)> = None;
                    let mut step = Val::fixnum(1);
                    let mut down = false;
                    loop {
                        let Some(p) = self.peek().and_then(loop_kw) else { break };
                        match p {
                            "FROM" | "UPFROM" => {
                                self.pos += 1;
                                start = self.next("a start value")?;
                            }
                            "DOWNFROM" => {
                                self.pos += 1;
                                start = self.next("a start value")?;
                                down = true;
                            }
                            "TO" | "UPTO" => {
                                self.pos += 1;
                                limit = Some((self.next("a limit")?, true));
                            }
                            "BELOW" => {
                                self.pos += 1;
                                limit = Some((self.next("a limit")?, false));
                            }
                            "DOWNTO" => {
                                self.pos += 1;
                                limit = Some((self.next("a limit")?, true));
                                down = true;
                            }
                            "ABOVE" => {
                                self.pos += 1;
                                limit = Some((self.next("a limit")?, false));
                                down = true;
                            }
                            "BY" => {
                                self.pos += 1;
                                step = self.next("a step")?;
                            }
                            _ => break,
                        }
                    }
                    self.bind(var.clone(), start);
                    let test = match limit {
                        Some((l, inclusive)) => {
                            let lv = if l.is_number() {
                                l
                            } else {
                                let lv = self.gensym("LIMIT");
                                self.bind(lv.clone(), l);
                                lv
                            };
                            let op = match (down, inclusive) {
                                (false, true) => ">",
                                (false, false) => ">=",
                                (true, true) => "<",
                                (true, false) => "<=",
                            };
                            Some(self.end_when(Val::list(&[Val::intern(op), var.clone(), lv])))
                        }
                        None => None,
                    };
                    let sv = if step.is_number() {
                        step
                    } else {
                        let sv = self.gensym("STEP");
                        self.bind(sv.clone(), step);
                        sv
                    };
                    let op = if down { "-" } else { "+" };
                    if let Some(t) = &test {
                        self.first.push(t.clone());
                    }
                    self.rest.push(Val::list(&[
                        Val::sym(syms().setq),
                        var.clone(),
                        Val::list(&[Val::intern(op), var, sv]),
                    ]));
                    if let Some(t) = test {
                        self.rest.push(t);
                    }
                }
                _ => return Err(self.err("unknown FOR preposition")),
            }
            if !self.accept(&["AND"]) {
                return Ok(());
            }
        }
    }

    fn list_acc(&mut self, into: Option<Val>) -> usize {
        match into {
            Some(var) => {
                if let Some(i) = self.list_accs.iter().position(|a| a.var == var) {
                    return i;
                }
                let tail = self.gensym("TAIL");
                self.bind(var.clone(), Val::NIL);
                self.bind(tail.clone(), Val::NIL);
                self.list_accs.push(ListAcc { var, tail });
                self.list_accs.len() - 1
            }
            None => {
                if let Some(i) = self.default_list {
                    return i;
                }
                let var = self.gensym("ACC");
                let tail = self.gensym("TAIL");
                self.bind(var.clone(), Val::NIL);
                self.bind(tail.clone(), Val::NIL);
                if self.result.is_none() {
                    self.result = Some(var.clone());
                }
                self.list_accs.push(ListAcc { var, tail });
                self.default_list = Some(self.list_accs.len() - 1);
                self.list_accs.len() - 1
            }
        }
    }

    fn num_acc(&mut self, into: Option<Val>, init: Val) -> Val {
        match into {
            Some(var) => {
                if !self.num_accs.contains(&var) {
                    self.bind(var.clone(), init);
                    self.num_accs.push(var.clone());
                }
                var
            }
            None => {
                if let Some(v) = &self.default_num {
                    return v.clone();
                }
                let var = self.gensym("ACC");
                self.bind(var.clone(), init);
                if self.result.is_none() {
                    self.result = Some(var.clone());
                }
                self.default_num = Some(var.clone());
                var
            }
        }
    }

    fn parse_into(&mut self) -> LResult<Option<Val>> {
        if self.accept(&["INTO"]) { Ok(Some(self.next("a variable after INTO")?)) } else { Ok(None) }
    }

    /// A chain of clauses joined by AND, as one form.
    fn parse_selectable(&mut self) -> LResult<Val> {
        let mut clauses = ListBuilder::new();
        clauses.push(Val::sym(syms().progn));
        loop {
            clauses.push(self.parse_body_clause()?);
            if !self.accept(&["AND"]) {
                break;
            }
        }
        Ok(clauses.finish())
    }

    fn parse_body_clause(&mut self) -> LResult<Val> {
        let tok = self.next("a clause")?;
        let Some(kw) = loop_kw(&tok) else {
            return Err(self.err(&format!("unexpected form {}", crate::printer::prin1_to_string(&tok))));
        };
        match kw {
            "DO" | "DOING" => {
                let forms = self.compound_forms();
                Ok(Val::cons(Val::sym(syms().progn), Val::list(&forms)))
            }
            "COLLECT" | "COLLECTING" | "APPEND" | "APPENDING" | "NCONC" | "NCONCING" => {
                let expr = self.next("a form to accumulate")?;
                let into = self.parse_into()?;
                let i = self.list_acc(into);
                let (var, tail) = (self.list_accs[i].var.clone(), self.list_accs[i].tail.clone());
                let cell = uninterned("CELL");
                Ok(if kw.starts_with("COLLECT") {
                    tmpl(
                        "(let (($0 (cons $1 nil))) (if $3 (%set-cdr $3 $0) (setq $2 $0)) (setq $3 $0))",
                        &[cell, expr, var, tail],
                    )
                } else {
                    tmpl(
                        "(let (($0 (copy-list $1))) (when $0 (if $3 (%set-cdr $3 $0) (setq $2 $0)) (setq $3 (last $0))))",
                        &[cell, expr, var, tail],
                    )
                })
            }
            "SUM" | "SUMMING" => {
                let expr = self.next("a form to sum")?;
                let into = self.parse_into()?;
                let var = self.num_acc(into, Val::fixnum(0));
                Ok(tmpl("(setq $0 (+ $0 $1))", &[var, expr]))
            }
            "COUNT" | "COUNTING" => {
                let expr = self.next("a form to count")?;
                let into = self.parse_into()?;
                let var = self.num_acc(into, Val::fixnum(0));
                Ok(tmpl("(when $1 (setq $0 (1+ $0)))", &[var, expr]))
            }
            "MAXIMIZE" | "MAXIMIZING" | "MINIMIZE" | "MINIMIZING" => {
                let expr = self.next("a form")?;
                let into = self.parse_into()?;
                let var = self.num_acc(into, Val::NIL);
                let op = Val::intern(if kw.starts_with("MAX") { "MAX" } else { "MIN" });
                let tmp = uninterned("X");
                Ok(tmpl("(let (($0 $1)) (setq $2 (if $2 ($3 $2 $0) $0)))", &[tmp, expr, var, op]))
            }
            "WHEN" | "IF" | "UNLESS" => {
                let test = self.next("a condition")?;
                let then = self.parse_selectable()?;
                let otherwise = if self.accept(&["ELSE"]) { self.parse_selectable()? } else { Val::NIL };
                self.accept(&["END"]);
                Ok(if kw == "UNLESS" {
                    tmpl("(if $0 $2 $1)", &[test, then, otherwise])
                } else {
                    tmpl("(if $0 $1 $2)", &[test, then, otherwise])
                })
            }
            "WHILE" => {
                let test = self.next("a condition")?;
                Ok(self.end_when(tmpl("(not $0)", &[test])))
            }
            "UNTIL" => {
                let test = self.next("a condition")?;
                Ok(self.end_when(test))
            }
            "RETURN" => {
                let expr = self.next("a form after RETURN")?;
                Ok(tmpl("(return-from $0 $1)", &[self.name.clone(), expr]))
            }
            "ALWAYS" => {
                let expr = self.next("a form")?;
                if self.result.is_none() {
                    self.result = Some(Val::t());
                }
                Ok(tmpl("(unless $1 (return-from $0 nil))", &[self.name.clone(), expr]))
            }
            "NEVER" => {
                let expr = self.next("a form")?;
                if self.result.is_none() {
                    self.result = Some(Val::t());
                }
                Ok(tmpl("(when $1 (return-from $0 nil))", &[self.name.clone(), expr]))
            }
            "THEREIS" => {
                let expr = self.next("a form")?;
                let tmp = uninterned("X");
                Ok(tmpl("(let (($2 $1)) (when $2 (return-from $0 $2)))", &[self.name.clone(), expr, tmp]))
            }
            _ => Err(self.err(&format!("unknown keyword {kw}"))),
        }
    }

    fn parse(&mut self) -> LResult<()> {
        while self.pos < self.forms.len() {
            let tok = self.forms[self.pos].clone();
            match loop_kw(&tok) {
                Some("NAMED") => {
                    self.pos += 1;
                    self.name = self.next("a block name")?;
                }
                Some("WITH") => {
                    self.pos += 1;
                    self.parse_with()?;
                }
                Some("FOR" | "AS") => {
                    self.pos += 1;
                    self.parse_for()?;
                }
                Some("REPEAT") => {
                    self.pos += 1;
                    let n = self.next("a count")?;
                    let cnt = self.gensym("REPEAT");
                    self.bind(cnt.clone(), n);
                    let test = self.end_when(tmpl("(<= $0 0)", &[cnt.clone()]));
                    self.first.push(test.clone());
                    self.rest.push(tmpl("(setq $0 (1- $0))", &[cnt]));
                    self.rest.push(test);
                }
                Some("INITIALLY") => {
                    self.pos += 1;
                    let forms = self.compound_forms();
                    self.prologue.extend(forms);
                }
                Some("FINALLY") => {
                    self.pos += 1;
                    if self.accept(&["RETURN"]) {
                        let expr = self.next("a form after RETURN")?;
                        self.epilogue.push(tmpl("(return-from $0 $1)", &[self.name.clone(), expr]));
                    } else {
                        let forms = self.compound_forms();
                        self.epilogue.extend(forms);
                    }
                }
                Some(k) if BODY_KEYWORDS.contains(&k) => {
                    let clause = self.parse_body_clause()?;
                    self.body.push(clause);
                }
                _ => {
                    return Err(self.err(&format!("unexpected form {}", crate::printer::prin1_to_string(&tok))));
                }
            }
        }
        Ok(())
    }
}

fn expand_loop(it: &mut Interp, form: &Val, _env: &Env) -> LResult<Val> {
    let forms = form.cdr().to_vec();
    if forms.iter().all(|f| f.is_cons()) {
        // the simple loop
        let top = uninterned("TOP");
        return Ok(tmpl("(block nil (tagbody $0 $@1 (go $0)))", &[top, form.cdr()]));
    }
    let end_tag = uninterned("END-LOOP");
    let mut st = LoopState {
        it,
        forms,
        pos: 0,
        name: Val::NIL,
        bindings: Vec::new(),
        prologue: Vec::new(),
        first: Vec::new(),
        rest: Vec::new(),
        body: Vec::new(),
        epilogue: Vec::new(),
        result: None,
        list_accs: Vec::new(),
        num_accs: Vec::new(),
        default_list: None,
        default_num: None,
        end_tag: end_tag.clone(),
    };
    st.parse()?;
    let next_tag = uninterned("NEXT-LOOP");
    let mut body = ListBuilder::new();
    body.push(Val::intern("TAGBODY"));
    for f in st.prologue.iter().chain(st.first.iter()) {
        body.push(f.clone());
    }
    body.push(next_tag.clone());
    for f in st.body.iter().chain(st.rest.iter()) {
        body.push(f.clone());
    }
    body.push(tmpl("(go $0)", &[next_tag]));
    body.push(end_tag);
    for f in &st.epilogue {
        body.push(f.clone());
    }
    body.push(tmpl("(return-from $0 $1)", &[st.name.clone(), st.result.clone().unwrap_or(Val::NIL)]));
    Ok(tmpl("(block $0 (let* $1 $2))", &[st.name.clone(), Val::list(&st.bindings), body.finish()]))
}

pub fn install(it: &mut Interp) {
    install_setf(it);
    define_macro(it, "LOOP", expand_loop);
    let _ = quote;
}
