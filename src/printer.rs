//! Printer: `prin1` (readable) and `princ` (for humans), laid out as SBCL does
//! with `*print-pretty*` off.

use crate::number::parse_number;
use crate::symbol::{Symbol, syms};
use crate::value::*;

pub fn prin1_to_string(v: &Val) -> String {
    let mut s = String::new();
    print_raw(&mut s, v.raw(), true);
    s
}

pub fn princ_to_string(v: &Val) -> String {
    let mut s = String::new();
    print_raw(&mut s, v.raw(), false);
    s
}

pub fn raw_to_string(r: Raw, escape: bool) -> String {
    let mut s = String::new();
    print_raw(&mut s, r, escape);
    s
}

thread_local! {
    /// Is `(quote x)` printed as `'x`?  SBCL does so only when it prints prettily.
    static SUGAR: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Run `f` with lists like `(quote x)` printed in full, as with `*print-pretty*` off.
pub fn without_sugar<R>(f: impl FnOnce() -> R) -> R {
    let old = SUGAR.with(|s| s.replace(false));
    let r = f();
    SUGAR.with(|s| s.set(old));
    r
}

fn symbol_needs_bars(name: &str) -> bool {
    if name.is_empty() {
        return true;
    }
    if name.chars().all(|c| c == '.') {
        return true;
    }
    if parse_number(name).is_some() {
        return true;
    }
    name.chars().any(|c| {
        c.is_lowercase()
            || c.is_whitespace()
            || matches!(c, '(' | ')' | '\'' | '`' | ',' | ';' | '"' | '|' | '\\' | ':' | '#')
                && !(c == '#' && !name.starts_with('#'))
    })
}

/// The name of a symbol as `prin1` writes it, without a package prefix.
pub fn without_prefix(s: Symbol) -> String {
    let name = s.name();
    if !symbol_needs_bars(name) {
        return name.to_string();
    }
    let mut out = String::from("|");
    for c in name.chars() {
        if c == '|' || c == '\\' {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('|');
    out
}

pub fn print_symbol(out: &mut String, s: Symbol, escape: bool) {
    let name = s.name();
    if !escape {
        out.push_str(name);
        return;
    }
    if s.is_keyword() {
        out.push(':');
    } else if !s.is_interned() {
        out.push_str("#:");
    } else if (s.package() != 0 || crate::symbol::package::current() != 0)
        && let Some((package, colons)) = crate::symbol::package::prefix(s)
    {
        out.push_str(&package);
        out.push_str(colons);
    }
    if symbol_needs_bars(name) {
        out.push('|');
        for c in name.chars() {
            if c == '|' || c == '\\' {
                out.push('\\');
            }
            out.push(c);
        }
        out.push('|');
    } else {
        out.push_str(name);
    }
}

fn char_name(c: char) -> Option<&'static str> {
    Some(match c {
        ' ' => " ",
        '\n' => "Newline",
        '\t' => "Tab",
        '\r' => "Return",
        '\0' => "Nul",
        '\u{8}' => "Backspace",
        '\u{c}' => "Page",
        '\u{7f}' => "Rubout",
        '\u{1b}' => "Esc",
        _ => return None,
    })
}

pub fn print_raw(out: &mut String, r: Raw, escape: bool) {
    if is_fixnum(r) {
        out.push_str(&fixnum_value(r).to_string());
        return;
    }
    match tag_of(r) {
        TAG_CONS => print_list(out, r, escape),
        TAG_NODE => out.push_str("#<ROSE-NODE>"),
        TAG_SYM => {
            if is_symbol(r) {
                print_symbol(out, raw_symbol(r), escape);
            } else if is_single(r) {
                out.push_str(&crate::number::Num::Single(single_value(r)).to_lisp_string());
            } else if is_char(r) {
                let c = char_value(r);
                if escape {
                    out.push_str("#\\");
                    match char_name(c) {
                        Some(n) => out.push_str(n),
                        None => out.push(c),
                    }
                } else {
                    out.push(c);
                }
            } else if r == UNBOUND {
                out.push_str("#<unbound>");
            } else {
                out.push_str("#<immediate>");
            }
        }
        _ => match &obj_ref(r).payload {
            Payload::Big(b) => out.push_str(&b.to_string()),
            Payload::Ratio(q) => {
                out.push_str(&q.numer().to_string());
                out.push('/');
                out.push_str(&q.denom().to_string());
            }
            Payload::Double(d) => out.push_str(&crate::number::Num::Double(*d).to_lisp_string()),
            Payload::Str(s) => {
                if escape {
                    out.push('"');
                    for c in s.chars() {
                        if c == '"' || c == '\\' {
                            out.push('\\');
                        }
                        out.push(c);
                    }
                    out.push('"');
                } else {
                    out.push_str(s);
                }
            }
            Payload::Vector(items) => {
                out.push_str("#(");
                for (i, item) in items.borrow().iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    print_raw(out, item.raw(), escape);
                }
                out.push(')');
            }
            Payload::Closure(c) => match c.def.name {
                Some(name) => {
                    out.push_str("#<FUNCTION ");
                    print_symbol(out, name, true);
                    out.push('>');
                }
                None => out.push_str("#<FUNCTION (LAMBDA ())>"),
            },
            Payload::Prim(p) => {
                out.push_str("#<FUNCTION ");
                out.push_str(p.name);
                out.push('>');
            }
            Payload::Native(_) => out.push_str("#<FUNCTION (NATIVE)>"),
            Payload::NativeMacro(_) => out.push_str("#<MACRO-FUNCTION>"),
            Payload::Hash(h) => {
                out.push_str(&format!("#<HASH-TABLE :COUNT {}>", h.borrow().len()));
            }
            Payload::Cond(c) => {
                if escape {
                    out.push_str("#<");
                    print_symbol(out, c.ctype, true);
                    out.push_str(&format!(" {:?}>", c.message.borrow()));
                } else {
                    out.push_str(&c.message.borrow());
                }
            }
            Payload::Cell(_) => out.push_str("#<CELL>"),
            Payload::Enode(_) => crate::eqsat::print_enode(out, r, escape),
            Payload::Any(rc, name) => {
                if let Some(p) = rc.downcast_ref::<crate::builtins::packages::PackageObj>() {
                    out.push_str("#<PACKAGE \"");
                    out.push_str(&crate::builtins::packages::package_name(p.id));
                    out.push_str("\">");
                    return;
                } else if let Some(s) = rc.downcast_ref::<crate::builtins::structs::StructInstance>() {
                    out.push_str("#S(");
                    print_symbol(out, s.info.name, escape);
                    for (slot, value) in s.info.slots.iter().zip(s.slots.borrow().iter()) {
                        out.push_str(" :");
                        out.push_str(slot.name());
                        out.push(' ');
                        print_raw(out, value.raw(), escape);
                    }
                    out.push(')');
                    return;
                }
                out.push_str("#<");
                out.push_str(name);
                out.push('>');
            }
        },
    }
}

fn print_list(out: &mut String, r: Raw, escape: bool) {
    // (quote x) => 'x, (function f) => #'f, and the backquote forms
    let head = raw_car(r);
    let rest = raw_cdr(r);
    if is_symbol(head) && is_cons(rest) && raw_cdr(rest) == NIL {
        let s = raw_symbol(head);
        let w = syms();
        let sugar = SUGAR.with(|s| s.get());
        let prefix = if s == w.quote && sugar {
            Some("'")
        } else if s == w.function && sugar {
            Some("#'")
        } else if s == w.backquote {
            Some("`")
        } else if s == w.unquote {
            Some(",")
        } else if s == w.unquote_splicing {
            Some(",@")
        } else {
            None
        };
        if let Some(p) = prefix {
            out.push_str(p);
            print_raw(out, raw_car(rest), escape);
            return;
        }
    }
    out.push('(');
    let mut cur = r;
    let mut first = true;
    loop {
        if !first {
            out.push(' ');
        }
        first = false;
        print_raw(out, raw_car(cur), escape);
        let next = raw_cdr(cur);
        if is_cons(next) {
            cur = next;
        } else {
            if next != NIL {
                out.push_str(" . ");
                print_raw(out, next, escape);
            }
            break;
        }
    }
    out.push(')');
}
