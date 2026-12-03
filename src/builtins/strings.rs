//! Strings, characters and symbols.

use super::*;
use crate::interp::{Interp, LResult, MANY, Prim};

fn string_compare(it: &mut Interp, a: &[Raw], fold: bool) -> LResult<std::cmp::Ordering> {
    let mut x = string_designator(it, a[0])?;
    let mut y = string_designator(it, a[1])?;
    if fold {
        x = x.to_uppercase();
        y = y.to_uppercase();
    }
    Ok(x.cmp(&y))
}

fn char_of(it: &mut Interp, r: Raw) -> LResult<char> {
    if is_char(r) { Ok(char_value(r)) } else { Err(it.type_error(r, "CHARACTER")) }
}

fn char_chain(it: &mut Interp, a: &[Raw], fold: bool, ok: fn(std::cmp::Ordering) -> bool) -> LResult<Val> {
    let mut chars = Vec::with_capacity(a.len());
    for r in a {
        let c = char_of(it, *r)?;
        chars.push(if fold { c.to_ascii_uppercase() } else { c });
    }
    Ok(Val::bool(chars.windows(2).all(|w| ok(w[0].cmp(&w[1])))))
}

fn trim(it: &mut Interp, a: &[Raw], left: bool, right: bool) -> LResult<Val> {
    let bag: Vec<char> = seq_to_vec(it, a[0])?.iter().filter_map(|c| c.as_char()).collect();
    let s = string_designator(it, a[1])?;
    let mut out: &str = &s;
    if left {
        out = out.trim_start_matches(|c| bag.contains(&c));
    }
    if right {
        out = out.trim_end_matches(|c| bag.contains(&c));
    }
    Ok(Val::string(out))
}

fn capitalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_word = false;
    for c in s.chars() {
        if c.is_alphanumeric() {
            if in_word {
                out.extend(c.to_lowercase());
            } else {
                out.extend(c.to_uppercase());
            }
            in_word = true;
        } else {
            out.push(c);
            in_word = false;
        }
    }
    out
}

fn p_parse_integer(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let k = kws();
    let s = string_of(it, a[0])?;
    let chars: Vec<char> = s.chars().collect();
    let (start, end) = bounds(it, a, 1, chars.len())?;
    let radix = key_arg(a, 1, k.radix).map(|r| fix(it, r)).transpose()?.unwrap_or(10) as u32;
    let junk = key_arg(a, 1, k.junk_allowed).is_some_and(|r| r != NIL);
    let text: String = chars[start..end].iter().collect();
    let t = text.trim();
    let (neg, digits) = match t.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let valid_len = digits.chars().take_while(|c| c.is_digit(radix)).count();
    if valid_len == 0 || (valid_len != digits.chars().count() && !junk) {
        if junk {
            return Ok(it.values2(Val::NIL, Val::fixnum(start as i64)));
        }
        return Err(it.err("PARSE-ERROR", format!("not an integer string: {:?}", s)));
    }
    let digits: String = digits.chars().take(valid_len).collect();
    let n = num_bigint::BigInt::parse_bytes(digits.as_bytes(), radix).unwrap();
    let n = if neg { -n } else { n };
    Ok(it.values2(Val::from_num(crate::number::Num::from_bigint(n)), Val::fixnum(end as i64)))
}

fn symbolicate(it: &mut Interp, a: &[Raw]) -> LResult<String> {
    let mut name = String::new();
    for r in a {
        if is_fixnum(*r) {
            name.push_str(&fixnum_value(*r).to_string());
        } else {
            name.push_str(&string_designator(it, *r)?);
        }
    }
    Ok(name)
}

pub static PRIMS: &[Prim] = &[
    prim!(pure "STRING", 1, 1, |it, a| {
        if matches!(payload(a[0]), Some(Payload::Str(_))) {
            return Ok(v(a[0]));
        }
        Ok(Val::string(string_designator(it, a[0])?))
    }),
    prim!(pure "STRINGP", 1, 1, |_, a| ok_bool(matches!(payload(a[0]), Some(Payload::Str(_))))),
    prim!(pure "STRING=", 2, MANY, |it, a| ok_bool(string_compare(it, a, false)?.is_eq())),
    prim!(pure "STRING/=", 2, MANY, |it, a| ok_bool(string_compare(it, a, false)?.is_ne())),
    prim!(pure "STRING-EQUAL", 2, MANY, |it, a| ok_bool(string_compare(it, a, true)?.is_eq())),
    prim!(pure "STRING<", 2, MANY, |it, a| ok_bool(string_compare(it, a, false)?.is_lt())),
    prim!(pure "STRING>", 2, MANY, |it, a| ok_bool(string_compare(it, a, false)?.is_gt())),
    prim!(pure "STRING<=", 2, MANY, |it, a| ok_bool(string_compare(it, a, false)?.is_le())),
    prim!(pure "STRING>=", 2, MANY, |it, a| ok_bool(string_compare(it, a, false)?.is_ge())),
    prim!(pure "STRING-LESSP", 2, MANY, |it, a| ok_bool(string_compare(it, a, true)?.is_lt())),
    prim!(pure "STRING-GREATERP", 2, MANY, |it, a| ok_bool(string_compare(it, a, true)?.is_gt())),
    prim!(pure "STRING-UPCASE", 1, 1, |it, a| Ok(Val::string(string_designator(it, a[0])?.to_uppercase()))),
    prim!(pure "STRING-DOWNCASE", 1, 1, |it, a| Ok(Val::string(string_designator(it, a[0])?.to_lowercase()))),
    prim!(pure "STRING-CAPITALIZE", 1, 1, |it, a| Ok(Val::string(capitalize(&string_designator(it, a[0])?)))),
    prim!(pure "STRING-TRIM", 2, 2, |it, a| trim(it, a, true, true)),
    prim!(pure "STRING-LEFT-TRIM", 2, 2, |it, a| trim(it, a, true, false)),
    prim!(pure "STRING-RIGHT-TRIM", 2, 2, |it, a| trim(it, a, false, true)),
    prim!(pure "STRING-PREFIX-P", 2, 2, |it, a| {
        let p = string_designator(it, a[0])?;
        ok_bool(string_designator(it, a[1])?.starts_with(&p))
    }),
    prim!(pure "STRING-SUFFIX-P", 2, 2, |it, a| {
        let p = string_designator(it, a[0])?;
        ok_bool(string_designator(it, a[1])?.ends_with(&p))
    }),
    prim!(pure "CHAR", 2, 2, |it, a| {
        let s = string_of(it, a[0])?;
        let i = index(it, a[1])?;
        match s.chars().nth(i) {
            Some(c) => Ok(Val::char(c)),
            None => Err(it.error(format!("Invalid index {} for string {:?}", i, s))),
        }
    }),
    prim!(pure "SCHAR", 2, 2, |it, a| {
        let s = string_of(it, a[0])?;
        let i = index(it, a[1])?;
        match s.chars().nth(i) {
            Some(c) => Ok(Val::char(c)),
            None => Err(it.error(format!("Invalid index {} for string {:?}", i, s))),
        }
    }),
    prim!(pure "CHAR-CODE", 1, 1, |it, a| Ok(Val::fixnum(char_of(it, a[0])? as i64))),
    prim!(pure "CHAR-INT", 1, 1, |it, a| Ok(Val::fixnum(char_of(it, a[0])? as i64))),
    prim!(pure "CODE-CHAR", 1, 1, |it, a| {
        let n = fix(it, a[0])?;
        Ok(char::from_u32(n as u32).map(Val::char).unwrap_or(Val::NIL))
    }),
    prim!(pure "CHARACTER", 1, 1, |it, a| {
        if is_char(a[0]) {
            return Ok(v(a[0]));
        }
        let s = string_designator(it, a[0])?;
        let mut cs = s.chars();
        match (cs.next(), cs.next()) {
            (Some(c), None) => Ok(Val::char(c)),
            _ => Err(it.type_error(a[0], "CHARACTER designator")),
        }
    }),
    prim!(pure "CHARACTERP", 1, 1, |_, a| ok_bool(is_char(a[0]))),
    prim!(pure "CHAR=", 1, MANY, |it, a| char_chain(it, a, false, |o| o.is_eq())),
    prim!(pure "CHAR/=", 1, MANY, |it, a| char_chain(it, a, false, |o| o.is_ne())),
    prim!(pure "CHAR<", 1, MANY, |it, a| char_chain(it, a, false, |o| o.is_lt())),
    prim!(pure "CHAR>", 1, MANY, |it, a| char_chain(it, a, false, |o| o.is_gt())),
    prim!(pure "CHAR<=", 1, MANY, |it, a| char_chain(it, a, false, |o| o.is_le())),
    prim!(pure "CHAR>=", 1, MANY, |it, a| char_chain(it, a, false, |o| o.is_ge())),
    prim!(pure "CHAR-EQUAL", 1, MANY, |it, a| char_chain(it, a, true, |o| o.is_eq())),
    prim!(pure "CHAR-UPCASE", 1, 1, |it, a| Ok(Val::char(char_of(it, a[0])?.to_ascii_uppercase()))),
    prim!(pure "CHAR-DOWNCASE", 1, 1, |it, a| Ok(Val::char(char_of(it, a[0])?.to_ascii_lowercase()))),
    prim!(pure "ALPHA-CHAR-P", 1, 1, |it, a| ok_bool(char_of(it, a[0])?.is_alphabetic())),
    prim!(pure "ALPHANUMERICP", 1, 1, |it, a| ok_bool(char_of(it, a[0])?.is_alphanumeric())),
    prim!(pure "UPPER-CASE-P", 1, 1, |it, a| ok_bool(char_of(it, a[0])?.is_uppercase())),
    prim!(pure "LOWER-CASE-P", 1, 1, |it, a| ok_bool(char_of(it, a[0])?.is_lowercase())),
    prim!(pure "DIGIT-CHAR-P", 1, 2, |it, a| {
        let radix = if a.len() > 1 { fix(it, a[1])? as u32 } else { 10 };
        Ok(char_of(it, a[0])?.to_digit(radix).map(|d| Val::fixnum(d as i64)).unwrap_or(Val::NIL))
    }),
    prim!(pure "MAKE-STRING", 1, MANY, |it, a| {
        let n = index(it, a[0])?;
        let c = key_arg(a, 1, kws().initial_element).and_then(|r| v(r).as_char()).unwrap_or(' ');
        Ok(Val::string(std::iter::repeat_n(c, n).collect::<String>()))
    }),
    prim!(pure "PARSE-INTEGER", 1, MANY, p_parse_integer),
    // ----- symbols
    prim!(pure "SYMBOLP", 1, 1, |_, a| ok_bool(is_symbol(a[0]))),
    prim!(pure "KEYWORDP", 1, 1, |_, a| ok_bool(is_symbol(a[0]) && raw_symbol(a[0]).is_keyword())),
    prim!(pure "SYMBOL-NAME", 1, 1, |it, a| Ok(Val::string(sym(it, a[0])?.name()))),
    prim!("SYMBOL-VALUE", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        match it.symbol_value(s) {
            Some(x) => Ok(x),
            None => Err(it.err("UNBOUND-VARIABLE", format!("The variable {} is unbound.", s.name()))),
        }
    }),
    prim!("SET", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        it.set_symbol_value(s, v(a[1]));
        Ok(v(a[1]))
    }),
    prim!("BOUNDP", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        ok_bool(it.symbol_value(s).is_some())
    }),
    prim!("MAKUNBOUND", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        it.cell(s).value = Val::unbound();
        Ok(v(a[0]))
    }),
    prim!("FBOUNDP", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        let c = it.cell(s);
        ok_bool(!c.function.is_unbound() || c.macro_fn.is_some() || it.special_forms.contains_key(&s))
    }),
    prim!("FMAKUNBOUND", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        it.fn_epoch += 1;
        it.user_fbound.remove(&s);
        let c = it.cell(s);
        c.function = Val::unbound();
        c.macro_fn = None;
        Ok(v(a[0]))
    }),
    prim!("SYMBOL-FUNCTION", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        it.function_value(s)
    }),
    prim!("FDEFINITION", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        it.function_value(s)
    }),
    prim!("%SET-FDEFINITION", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        it.set_function(s, v(a[1]));
        Ok(v(a[1]))
    }),
    prim!("MACRO-FUNCTION", 1, 2, |it, a| {
        let s = sym(it, a[0])?;
        Ok(it.cell(s).macro_fn.clone().unwrap_or(Val::NIL))
    }),
    prim!("SPECIAL-OPERATOR-P", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        ok_bool(it.special_forms.contains_key(&s))
    }),
    prim!("SYMBOL-PLIST", 1, 1, |it, a| {
        let s = sym(it, a[0])?;
        Ok(it.cell(s).plist.clone())
    }),
    prim!("GET", 2, 3, |it, a| {
        let s = sym(it, a[0])?;
        let plist = it.cell(s).plist.clone();
        Ok(match super::lists::getf(&plist, &v(a[1])) {
            Some(x) => x,
            None => {
                if a.len() > 2 {
                    v(a[2])
                } else {
                    Val::NIL
                }
            }
        })
    }),
    prim!("%PUT", 3, 3, |it, a| {
        let s = sym(it, a[0])?;
        let _g = crate::stochastic::OutsideAlloc::enter();
        let value = crate::stochastic::export_val(v(a[2]));
        let plist = it.cell(s).plist.clone();
        let new = super::lists::putf(&plist, &v(a[1]), value);
        it.cell(s).plist = new;
        Ok(v(a[2]))
    }),
    prim!("REMPROP", 2, 2, |it, a| {
        let s = sym(it, a[0])?;
        let plist = it.cell(s).plist.clone();
        let found = super::lists::getf(&plist, &v(a[1])).is_some();
        if found {
            let mut b = ListBuilder::new();
            let mut cur = plist;
            while cur.is_cons() {
                if cur.car().raw() != a[1] {
                    b.push(cur.car());
                    b.push(cur.cadr());
                }
                cur = cur.cddr();
            }
            it.cell(s).plist = b.finish();
        }
        ok_bool(found)
    }),
    prim!(pure "MAKE-SYMBOL", 1, 1, |it, a| Ok(Val::sym(Symbol::uninterned(string_of(it, a[0])?)))),
    prim!(pure "COPY-SYMBOL", 1, 2, |it, a| Ok(Val::sym(Symbol::uninterned(sym(it, a[0])?.name())))),
    prim!("GENSYM", 0, 1, |it, a| {
        let prefix = if a.is_empty() || is_fixnum(a[0]) { "G".to_string() } else { string_designator(it, a[0])? };
        Ok(Val::sym(it.gensym(&prefix)))
    }),
    prim!("MAKE-GENSYM", 0, 1, |it, a| {
        let prefix = if a.is_empty() { "G".to_string() } else { string_designator(it, a[0])? };
        Ok(Val::sym(it.gensym(&prefix)))
    }),
    prim!("GENTEMP", 0, 2, |it, a| {
        let prefix = if a.is_empty() { "T".to_string() } else { string_designator(it, a[0])? };
        it.gensym_counter += 1;
        let name = format!("{}{}", prefix, it.gensym_counter);
        Ok(Val::sym(crate::symbol::package::intern(crate::symbol::package::current(), &name)))
    }),
    prim!("MAKE-GENSYM-LIST", 1, 2, |it, a| {
        let n = index(it, a[0])?;
        let prefix = if a.len() > 1 { string_designator(it, a[1])? } else { "G".to_string() };
        Ok(Val::list_from((0..n).map(|_| Val::sym(it.gensym(&prefix)))))
    }),
    prim!("SYMBOLICATE", 0, MANY, |it, a| {
        let name = symbolicate(it, a)?;
        Ok(Val::sym(crate::symbol::package::intern(crate::symbol::package::current(), &name)))
    }),
    prim!(pure "MAKE-KEYWORD", 1, 1, |it, a| Ok(Val::keyword(&string_designator(it, a[0])?))),
];
