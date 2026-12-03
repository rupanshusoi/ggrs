//! Equality, function application, evaluation, types, conditions and the
//! helpers the definition forms (`defun`, `defmacro`, ...) expand into.

use super::*;
use crate::interp::{ConditionInfo, Interp, LResult, MANY, Prim, Unwind};
use crate::walker::Env;
use std::rc::Rc;

pub fn equalp(a: Raw, b: Raw) -> bool {
    if a == b {
        return true;
    }
    if is_cons(a) && is_cons(b) {
        return equalp(raw_car(a), raw_car(b)) && equalp(raw_cdr(a), raw_cdr(b));
    }
    if is_char(a) && is_char(b) {
        return char_value(a).eq_ignore_ascii_case(&char_value(b));
    }
    if let (Some(x), Some(y)) = (raw_to_num(a), raw_to_num(b)) {
        return x.num_eq(&y);
    }
    match (payload(a), payload(b)) {
        (Some(Payload::Str(x)), Some(Payload::Str(y))) => x.eq_ignore_ascii_case(y),
        (Some(Payload::Vector(x)), Some(Payload::Vector(y))) => {
            let (x, y) = (x.borrow(), y.borrow());
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| equalp(p.raw(), q.raw()))
        }
        _ => raw_equal(a, b),
    }
}

fn p_apply(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (last, mid) = a[1..].split_last().unwrap();
    let mut args: Vec<Val> = mid.iter().map(|r| v(*r)).collect();
    args.extend(list_to_vec(it, *last)?);
    it.apply_mv(&v(a[0]), &args)
}

/// Collect the slot specifications of a condition type and its ancestors.
fn condition_slots(it: &Interp, ctype: Symbol, out: &mut Vec<(Symbol, Option<Symbol>, Option<Val>)>) {
    if let Some(info) = it.conditions.get(&ctype) {
        for s in &info.slots {
            if !out.iter().any(|o| o.0 == s.0) {
                out.push(s.clone());
            }
        }
        for p in info.parents.clone() {
            condition_slots(it, p, out);
        }
    }
}

pub fn condition_report(it: &Interp, ctype: Symbol) -> Option<Val> {
    let info = it.conditions.get(&ctype)?;
    if let Some(r) = &info.report {
        return Some(r.clone());
    }
    info.parents.iter().find_map(|p| condition_report(it, *p))
}

pub fn make_condition_of_type(it: &mut Interp, ctype: Symbol, initargs: &[Raw]) -> LResult<Val> {
    if !it.conditions.contains_key(&ctype) {
        return Err(it.error(format!("{} is not a condition type", ctype.name())));
    }
    let k = kws();
    let mut specs = Vec::new();
    condition_slots(it, ctype, &mut specs);
    let mut slots: Vec<(Symbol, Val)> = Vec::new();
    for (name, initarg, initform) in specs {
        let supplied = initarg.and_then(|ia| key_arg(initargs, 0, ia));
        let value = match (supplied, initform) {
            (Some(r), _) => v(r),
            (None, Some(thunk)) => it.apply(&thunk, &[])?,
            (None, None) => Val::NIL,
        };
        slots.push((name, value));
    }
    let control = key_arg(initargs, 0, k.format_control);
    let fargs = key_arg(initargs, 0, k.format_arguments).unwrap_or(NIL);
    if let Some(c) = control {
        slots.push((Symbol::intern("FORMAT-CONTROL"), v(c)));
        slots.push((Symbol::intern("FORMAT-ARGUMENTS"), v(fargs)));
    }
    if let Some(d) = key_arg(initargs, 0, k.datum) {
        slots.push((Symbol::intern("DATUM"), v(d)));
    }
    if let Some(d) = key_arg(initargs, 0, k.expected_type) {
        slots.push((Symbol::intern("EXPECTED-TYPE"), v(d)));
    }
    if let Some(d) = key_arg(initargs, 0, k.name) {
        slots.push((Symbol::intern("NAME"), v(d)));
    }
    let cond = it.make_condition(ctype, String::new(), slots);
    let message = if let Some(report) = condition_report(it, ctype) {
        if let Some(s) = report.as_str() {
            s.to_string()
        } else {
            let stream = super::io::make_string_output_stream();
            it.apply(&report, &[cond.clone(), stream.clone()])?;
            super::io::take_string_output(&stream)
        }
    } else if let Some(c) = control {
        let args = list_to_vec(it, fargs)?;
        match payload(c) {
            Some(Payload::Str(s)) => super::format::format_to_string(it, s, &args)?,
            _ => crate::printer::raw_to_string(c, false),
        }
    } else if let Some(d) = key_arg(initargs, 0, k.datum) {
        format!(
            "The value {} is not of type {}",
            crate::printer::raw_to_string(d, true),
            crate::printer::raw_to_string(key_arg(initargs, 0, k.expected_type).unwrap_or(NIL), true)
        )
    } else {
        format!("Condition {} was signalled.", ctype.name())
    };
    if let Some(Payload::Cond(c)) = cond.payload() {
        *c.message.borrow_mut() = message;
    }
    Ok(cond)
}

/// The condition designated by the arguments of `error`, `warn` or `signal`.
fn designated_condition(it: &mut Interp, a: &[Raw], default_type: &str) -> LResult<Val> {
    let datum = a[0];
    if let Some(Payload::Cond(_)) = payload(datum) {
        return Ok(v(datum));
    }
    if let Some(Payload::Str(control)) = payload(datum) {
        let args: Vec<Val> = a[1..].iter().map(|r| v(*r)).collect();
        let message = super::format::format_to_string(it, control, &args)?;
        let slots =
            vec![(Symbol::intern("FORMAT-CONTROL"), v(datum)), (Symbol::intern("FORMAT-ARGUMENTS"), Val::list(&args))];
        return Ok(it.make_condition(Symbol::intern(default_type), message, slots));
    }
    if is_symbol(datum) {
        return make_condition_of_type(it, raw_symbol(datum), &a[1..]);
    }
    Err(it.type_error(datum, "condition designator"))
}

fn p_error(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let cond = designated_condition(it, a, "SIMPLE-ERROR")?;
    Err(it.signal_error(cond))
}

fn p_warn(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let cond = designated_condition(it, a, "SIMPLE-WARNING")?;
    it.warn(cond)?;
    Ok(Val::NIL)
}

fn p_signal(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let cond = designated_condition(it, a, "SIMPLE-CONDITION")?;
    it.signal(&cond)?;
    Ok(Val::NIL)
}

fn p_slot_value(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let name = sym(it, a[1])?;
    if let Some(Payload::Cond(c)) = payload(a[0]) {
        let found = c.slots.borrow().iter().find(|(n, _)| *n == name).map(|(_, x)| x.clone());
        return match found {
            Some(x) => Ok(x),
            None => Err(it.error(format!("The slot {} is missing from the condition.", name.name()))),
        };
    }
    super::structs::slot_value(it, a[0], name)
}

fn p_define_condition(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    // name parents ((slot initarg initform-thunk) ...) report
    let name = sym(it, a[0])?;
    let mut parents: Vec<Symbol> = v(a[1]).iter().filter_map(|p| p.as_symbol()).collect();
    if parents.is_empty() {
        parents.push(Symbol::intern("CONDITION"));
    }
    let slots = v(a[2])
        .iter()
        .map(|s| (s.car().as_symbol().unwrap(), s.cadr().as_symbol().filter(|x| !x.is_nil()), Some(s.caddr()).filter(|x| x.truthy())))
        .collect();
    let report = Some(v(a[3])).filter(|r| r.truthy());
    it.conditions.insert(name, ConditionInfo { parents, report, slots });
    Ok(v(a[0]))
}

pub fn install_conditions(it: &mut Interp) {
    let table: &[(&str, &[&str])] = &[
        ("CONDITION", &[]),
        ("SERIOUS-CONDITION", &["CONDITION"]),
        ("ERROR", &["SERIOUS-CONDITION"]),
        ("WARNING", &["CONDITION"]),
        ("STYLE-WARNING", &["WARNING"]),
        ("REDEFINITION-WARNING", &["STYLE-WARNING"]),
        ("SIMPLE-CONDITION", &["CONDITION"]),
        ("SIMPLE-ERROR", &["SIMPLE-CONDITION", "ERROR"]),
        ("SIMPLE-WARNING", &["SIMPLE-CONDITION", "WARNING"]),
        ("SIMPLE-STYLE-WARNING", &["SIMPLE-CONDITION", "STYLE-WARNING"]),
        ("TYPE-ERROR", &["ERROR"]),
        ("SIMPLE-TYPE-ERROR", &["SIMPLE-CONDITION", "TYPE-ERROR"]),
        ("PROGRAM-ERROR", &["ERROR"]),
        ("SIMPLE-PROGRAM-ERROR", &["SIMPLE-CONDITION", "PROGRAM-ERROR"]),
        ("CONTROL-ERROR", &["ERROR"]),
        ("ARITHMETIC-ERROR", &["ERROR"]),
        ("DIVISION-BY-ZERO", &["ARITHMETIC-ERROR"]),
        ("FLOATING-POINT-OVERFLOW", &["ARITHMETIC-ERROR"]),
        ("CELL-ERROR", &["ERROR"]),
        ("UNBOUND-VARIABLE", &["CELL-ERROR"]),
        ("UNDEFINED-FUNCTION", &["CELL-ERROR"]),
        ("STREAM-ERROR", &["ERROR"]),
        ("END-OF-FILE", &["STREAM-ERROR"]),
        ("PARSE-ERROR", &["ERROR"]),
        ("READER-ERROR", &["PARSE-ERROR", "STREAM-ERROR"]),
        ("FILE-ERROR", &["ERROR"]),
        ("PACKAGE-ERROR", &["ERROR"]),
        ("STORAGE-CONDITION", &["SERIOUS-CONDITION"]),
    ];
    for (name, parents) in table {
        it.conditions.insert(
            Symbol::intern(name),
            ConditionInfo { parents: parents.iter().map(|p| Symbol::intern(p)).collect(), report: None, slots: Vec::new() },
        );
    }
}

fn p_typep(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let ty = crate::types::parse_type(it, &v(a[1]))?;
    ok_bool(crate::types::typep(it, a[0], &ty)?)
}

fn p_type_of(_: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let r = a[0];
    let name = if is_fixnum(r) {
        "FIXNUM"
    } else if is_cons(r) {
        "CONS"
    } else if is_node(r) {
        "ROSE-NODE"
    } else if r == NIL {
        "NULL"
    } else if is_symbol(r) {
        if raw_symbol(r).is_keyword() {
            "KEYWORD"
        } else if r == Val::t().raw() {
            "BOOLEAN"
        } else {
            "SYMBOL"
        }
    } else if is_single(r) {
        "SINGLE-FLOAT"
    } else if is_char(r) {
        "CHARACTER"
    } else {
        match payload(r) {
            Some(Payload::Big(_)) => "BIGNUM",
            Some(Payload::Ratio(_)) => "RATIO",
            Some(Payload::Double(_)) => "DOUBLE-FLOAT",
            Some(Payload::Str(_)) => "STRING",
            Some(Payload::Vector(_)) => "SIMPLE-VECTOR",
            Some(Payload::Closure(_) | Payload::Prim(_) | Payload::Native(_)) => "FUNCTION",
            Some(Payload::Hash(_)) => "HASH-TABLE",
            Some(Payload::Cond(c)) => return Ok(Val::sym(c.ctype)),
            Some(Payload::Any(_, name)) => return Ok(Val::intern(name)),
            Some(Payload::Enode(_)) => "ENODE",
            _ => "T",
        }
    };
    Ok(Val::intern(name))
}

fn p_coerce(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let ty = a[1];
    let name = if is_cons(ty) { raw_car(ty) } else { ty };
    let name = if is_symbol(name) { raw_symbol(name).name() } else { "" };
    match name {
        "T" => Ok(v(a[0])),
        "LIST" | "VECTOR" | "SIMPLE-VECTOR" | "STRING" | "SIMPLE-STRING" | "ARRAY" | "SIMPLE-ARRAY" => {
            let items = seq_to_vec(it, a[0])?;
            super::lists::make_sequence_of_type(it, ty, items)
        }
        "SINGLE-FLOAT" | "FLOAT" | "SHORT-FLOAT" => {
            let n = num(it, a[0])?;
            Ok(Val::from_num(if name == "FLOAT" { n.to_single() } else { n.coerce_single() }))
        }
        "DOUBLE-FLOAT" | "LONG-FLOAT" => Ok(Val::from_num(num(it, a[0])?.to_double())),
        "CHARACTER" => {
            if is_char(a[0]) {
                return Ok(v(a[0]));
            }
            let s = string_designator(it, a[0])?;
            match s.chars().next() {
                Some(c) if s.chars().count() == 1 => Ok(Val::char(c)),
                _ => Err(it.type_error(a[0], "CHARACTER designator")),
            }
        }
        "FUNCTION" => {
            if is_symbol(a[0]) {
                return it.function_value(raw_symbol(a[0]));
            }
            Ok(v(a[0]))
        }
        _ => {
            let parsed = crate::types::parse_type(it, &v(ty))?;
            if crate::types::typep(it, a[0], &parsed)? {
                Ok(v(a[0]))
            } else {
                Err(it.error(format!(
                    "{} can't be converted to type {}.",
                    crate::printer::raw_to_string(a[0], true),
                    crate::printer::raw_to_string(ty, true)
                )))
            }
        }
    }
}

fn p_macroexpand(it: &mut Interp, a: &[Raw], all: bool) -> LResult<Val> {
    let env = if a.len() > 1 { Env::from_val(&v(a[1])) } else { Env::default() };
    let _g = crate::stochastic::OutsideAlloc::enter();
    let saved = std::mem::take(&mut it.fn_stack);
    let r = if all { it.macroexpand(&v(a[0]), &env) } else { it.macroexpand_1(&v(a[0]), &env) };
    it.fn_stack = saved;
    let (form, expanded) = r?;
    Ok(it.values2(form, Val::bool(expanded)))
}

fn or_test(it: &mut Interp, x: Raw, y: Raw, same: bool) -> LResult<Val> {
    if x == NIL {
        return Ok(v(y));
    }
    if y == NIL || same {
        return Ok(v(x));
    }
    Err(it.error(format!(
        "Conflicting values: {} vs {}",
        crate::printer::raw_to_string(x, true),
        crate::printer::raw_to_string(y, true)
    )))
}

fn native(f: impl Fn(&mut Interp, &[Raw]) -> LResult<Val> + 'static) -> Val {
    Val::new_obj(Payload::Native(Box::new(f)))
}

fn exit_code(it: &mut Interp, a: &[Raw]) -> LResult<i32> {
    let code = key_arg(a, 0, Symbol::keyword("CODE")).or_else(|| a.first().copied().filter(|r| is_fixnum(*r)));
    Ok(match code {
        Some(c) => fix(it, c)? as i32,
        None => 0,
    })
}

pub static PRIMS: &[Prim] = &[
    prim!(pure "EQ", 2, 2, |_, a| ok_bool(a[0] == a[1])),
    prim!(pure "EQL", 2, 2, |_, a| ok_bool(raw_eql(a[0], a[1]))),
    prim!(pure "EQUAL", 2, 2, |_, a| ok_bool(raw_equal(a[0], a[1]))),
    prim!(pure "EQUALP", 2, 2, |_, a| ok_bool(equalp(a[0], a[1]))),
    prim!(pure "NOT", 1, 1, |_, a| ok_bool(a[0] == NIL)),
    prim!(pure "IDENTITY", 1, 1, |_, a| Ok(v(a[0]))),
    prim!("VALUES", 0, MANY, |it, a| Ok(it.set_values(a.iter().map(|r| v(*r)).collect()))),
    prim!("VALUES-LIST", 1, 1, |it, a| {
        let vals = list_to_vec(it, a[0])?;
        Ok(it.set_values(vals))
    }),
    prim!("APPLY", 2, MANY, p_apply),
    prim!("FUNCALL", 1, MANY, |it, a| it.apply_raw_mv(a[0], &a[1..])),
    prim!("EVAL", 1, 1, |it, a| it.eval_form(&v(a[0]))),
    prim!("MACROEXPAND-1", 1, 2, |it, a| p_macroexpand(it, a, false)),
    prim!("MACROEXPAND", 1, 2, |it, a| p_macroexpand(it, a, true)),
    prim!("CONSTANTP", 1, 2, |it, a| {
        let x = v(a[0]);
        if let Some(s) = x.as_symbol() {
            return ok_bool(s.is_keyword() || s.is_nil() || s == Symbol::t() || it.cell(s).constant);
        }
        ok_bool(!x.is_cons() || x.car().is_sym(crate::symbol::syms().quote))
    }),
    prim!(pure "FUNCTIONP", 1, 1, |_, a| ok_bool(v(a[0]).is_function())),
    prim!(pure "COMPILED-FUNCTION-P", 1, 1, |_, a| ok_bool(v(a[0]).is_function())),
    prim!("COMPILE", 1, 2, |it, a| {
        if a.len() > 1 && a[1] != NIL {
            let f = it.eval_form(&v(a[1]))?;
            if a[0] != NIL {
                let s = sym(it, a[0])?;
                it.set_function(s, f.clone());
                return Ok(v(a[0]));
            }
            return Ok(f);
        }
        Ok(v(a[0]))
    }),
    prim!(pure "TYPE-OF", 1, 1, p_type_of),
    prim!("TYPEP", 2, 3, p_typep),
    prim!("SUBTYPEP", 2, 3, |it, a| {
        let x = crate::types::parse_type(it, &v(a[0]))?;
        let y = crate::types::parse_type(it, &v(a[1]))?;
        let r = crate::types::subtypep(&x, &y);
        Ok(it.values2(Val::bool(r), Val::t()))
    }),
    prim!("COERCE", 2, 2, p_coerce),
    prim!("ERROR", 1, MANY, p_error),
    prim!("WARN", 1, MANY, p_warn),
    prim!("SIGNAL", 1, MANY, p_signal),
    prim!("MUFFLE-WARNING", 0, 1, |_, _| Err(Unwind::Muffle)),
    prim!("%PROGV", 3, 3, |it, a| {
        // (progv symbols values . body): bind the symbols dynamically around a thunk.
        let symbols = list_to_vec(it, a[0])?;
        let values = list_to_vec(it, a[1])?;
        let mut saved = Vec::with_capacity(symbols.len());
        for (i, s) in symbols.iter().enumerate() {
            let name = sym(it, s.raw())?;
            // A symbol without a value is made unbound.
            let new = values.get(i).cloned().unwrap_or_else(Val::unbound);
            saved.push((name, std::mem::replace(&mut it.cell(name).value, new)));
        }
        it.sync_package();
        let r = it.apply_raw_mv(a[2], &[]);
        for (name, old) in saved.into_iter().rev() {
            it.cell(name).value = old;
        }
        it.sync_package();
        r
    }),
    prim!("MAKE-CONDITION", 1, MANY, |it, a| {
        let s = sym(it, a[0])?;
        make_condition_of_type(it, s, &a[1..])
    }),
    prim!("%DEFINE-CONDITION", 4, 4, p_define_condition),
    prim!("SLOT-VALUE", 2, 2, p_slot_value),
    prim!(pure "SIMPLE-CONDITION-FORMAT-CONTROL", 1, 1, |it, a| {
        p_slot_value(it, &[a[0], symbol_raw(Symbol::intern("FORMAT-CONTROL"))])
    }),
    prim!(pure "SIMPLE-CONDITION-FORMAT-ARGUMENTS", 1, 1, |it, a| {
        p_slot_value(it, &[a[0], symbol_raw(Symbol::intern("FORMAT-ARGUMENTS"))])
    }),
    prim!("GET-INTERNAL-REAL-TIME", 0, 0, |it, _| Ok(Val::int(it.start_time.elapsed().as_micros() as i64))),
    prim!("GET-INTERNAL-RUN-TIME", 0, 0, |it, _| Ok(Val::int(it.start_time.elapsed().as_micros() as i64))),
    prim!("GET-UNIVERSAL-TIME", 0, 0, |_, _| {
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        Ok(Val::int(secs as i64 + 2_208_988_800))
    }),
    prim!("SLEEP", 1, 1, |it, a| {
        let secs = num(it, a[0])?.to_f64();
        std::thread::sleep(std::time::Duration::from_secs_f64(secs.max(0.0)));
        Ok(Val::NIL)
    }),
    prim!("EXIT", 0, MANY, |it, a| {
        let code = exit_code(it, a)?;
        super::io::flush_all(it);
        std::process::exit(code)
    }),
    prim!("QUIT", 0, MANY, |it, a| {
        let code = exit_code(it, a)?;
        super::io::flush_all(it);
        std::process::exit(code)
    }),
    prim!(pure "LISP-IMPLEMENTATION-TYPE", 0, 0, |_, _| Ok(Val::string("rust-ggs"))),
    prim!(pure "LISP-IMPLEMENTATION-VERSION", 0, 0, |_, _| Ok(Val::string(env!("CARGO_PKG_VERSION")))),
    prim!("GC", 0, MANY, |_, _| Ok(Val::NIL)),
    prim!("GET-FLOATING-POINT-MODES", 0, 0, |_, _| Ok(Val::NIL)),
    prim!("SET-FLOATING-POINT-MODES", 0, MANY, |_, _| Ok(Val::NIL)),
    prim!("%DEFUN", 2, 3, |it, a| {
        let s = sym(it, a[0])?;
        if it.booted {
            let file = a.get(2).and_then(|f| v(*f).as_str().map(Rc::from));
            it.note_definition(s, "DEFUN", file)?;
        }
        it.set_function(s, v(a[1]));
        Ok(v(a[0]))
    }),
    prim!("%DEFMACRO", 2, 4, |it, a| {
        let s = sym(it, a[0])?;
        if it.booted {
            let file = a.get(3).and_then(|f| v(*f).as_str().map(Rc::from));
            it.note_definition(s, "DEFMACRO", file)?;
        }
        it.fn_epoch += 1;
        if it.booted {
            // where the `&body` is, for the pretty printer
            let indentation = a.get(2).and_then(|n| v(*n).as_fixnum()).unwrap_or(-1);
            it.user_fbound.insert(s, indentation as i8);
        }
        let c = it.cell(s);
        c.macro_fn = Some(v(a[1]));
        c.function = Val::unbound();
        Ok(v(a[0]))
    }),
    prim!("%SET-MACRO-FUNCTION", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        if it.booted {
            it.user_fbound.insert(s, -1);
        }
        it.cell(s).macro_fn = Some(v(a[1]));
        Ok(v(a[1]))
    }),
    prim!("%DEFCONSTANT", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        let _g = crate::stochastic::OutsideAlloc::enter();
        let value = crate::stochastic::export_val(v(a[1]));
        let c = it.cell(s);
        c.value = value;
        c.special = true;
        c.constant = true;
        Ok(v(a[0]))
    }),
    prim!("%DEFTYPE", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        it.cell(s).deftype = Some(v(a[1]));
        Ok(v(a[0]))
    }),
    prim!("%DEFINE-SYMBOL-MACRO", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        it.cell(s).symbol_macro = Some(v(a[1]));
        Ok(v(a[0]))
    }),
    prim!("%DEFSETF-FUNCTION", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        it.cell(s).setf_fn = Some(v(a[1]));
        Ok(v(a[0]))
    }),
    prim!("%DEFSETF-EXPANDER", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        it.cell(s).setf_expander = Some(v(a[1]));
        Ok(v(a[0]))
    }),
    prim!("%SETF-FUNCTION", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        match it.cell(s).setf_fn.clone() {
            Some(f) => Ok(f),
            None => Err(it.err("UNDEFINED-FUNCTION", format!("The function (SETF {}) is undefined.", s.name()))),
        }
    }),
    prim!("%FUNCALL-SETF", 2, MANY, |it, a| {
        let s = sym(it, a[0])?;
        match it.cell(s).setf_fn.clone() {
            Some(f) => it.apply_raw(f.raw(), &a[1..]),
            None => Err(it.err("UNDEFINED-FUNCTION", format!("The function (SETF {}) is undefined.", s.name()))),
        }
    }),
    prim!("%PROCLAIM-SPECIAL", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        it.cell(s).special = true;
        Ok(Val::NIL)
    }),
    prim!(pure "CONSTANTLY", 1, 1, |_, a| {
        let x = v(a[0]);
        Ok(native(move |_, _| Ok(x.clone())))
    }),
    prim!(pure "COMPLEMENT", 1, 1, |_, a| {
        let f = v(a[0]);
        Ok(native(move |it, args| Ok(Val::bool(it.apply_raw(f.raw(), args)?.is_nil()))))
    }),
    prim!(pure "COMPOSE", 1, MANY, |_, a| {
        let fs: Vec<Val> = a.iter().map(|r| v(*r)).collect();
        Ok(native(move |it, args| {
            let (last, init) = fs.split_last().unwrap();
            let mut x = it.apply_raw(last.raw(), args)?;
            for f in init.iter().rev() {
                x = it.funcall1(f, &x)?;
            }
            Ok(x)
        }))
    }),
    prim!(pure "CURRY", 1, MANY, |_, a| {
        let f = v(a[0]);
        let first: Vec<Val> = a[1..].iter().map(|r| v(*r)).collect();
        Ok(native(move |it, args| {
            let mut all = first.clone();
            all.extend(args.iter().map(|r| v(*r)));
            it.apply(&f, &all)
        }))
    }),
    prim!(pure "RCURRY", 1, MANY, |_, a| {
        let f = v(a[0]);
        let last: Vec<Val> = a[1..].iter().map(|r| v(*r)).collect();
        Ok(native(move |it, args| {
            let mut all: Vec<Val> = args.iter().map(|r| v(*r)).collect();
            all.extend(last.iter().cloned());
            it.apply(&f, &all)
        }))
    }),
    prim!(pure "MAKE-OR-TEST", 1, 1, |_, a| {
        let test = v(a[0]);
        Ok(native(move |it, args| {
            if args.len() != 2 {
                return Err(it.program_error("invalid number of arguments"));
            }
            if args[0] == NIL {
                return Ok(v(args[1]));
            }
            if args[1] == NIL {
                return Ok(v(args[0]));
            }
            let same = it.apply_raw(test.raw(), args)?.truthy();
            or_test(it, args[0], args[1], same)
        }))
    }),
    prim!(pure "OR-EQL", 2, 2, |it, a| or_test(it, a[0], a[1], raw_eql(a[0], a[1]))),
    prim!(pure "OR-EQUAL", 2, 2, |it, a| or_test(it, a[0], a[1], raw_equal(a[0], a[1]))),
];
