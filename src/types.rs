//! A small model of Common Lisp type specifiers: enough for `typep`, for the
//! `:type` of analyses, and for the type inference of the rule compiler.

use crate::interp::{Interp, LResult};
use crate::symbol::Symbol;
use crate::value::*;

#[derive(Clone, Debug)]
pub enum TypeSpec {
    T,
    Nil,
    /// Integers within inclusive bounds (`None` = unbounded).
    Integer(Option<i64>, Option<i64>),
    SingleFloat,
    DoubleFloat,
    Float,
    Ratio,
    Rational,
    Real,
    Number,
    Symbol,
    Keyword,
    Null,
    Cons,
    List,
    Atom,
    String,
    Character,
    Function,
    Vector,
    HashTable,
    RoseNode,
    Member(Vec<Val>),
    Or(Vec<TypeSpec>),
    And(Vec<TypeSpec>),
    Not(Box<TypeSpec>),
    Satisfies(Symbol),
    /// A condition type or any other named type we only know by name.
    Named(Symbol),
}

fn bound(v: &Val) -> Option<i64> {
    // `*` or a missing bound is unbounded; `(n)` is an exclusive bound.
    if v.is_cons() {
        return v.car().as_fixnum();
    }
    v.as_fixnum()
}

impl TypeSpec {
    pub fn fixnum() -> TypeSpec {
        TypeSpec::Integer(Some(MOST_NEGATIVE_FIXNUM), Some(MOST_POSITIVE_FIXNUM))
    }

    /// If every value of this type is a fixnum, its inclusive range.
    pub fn fixnum_range(&self) -> Option<(i64, i64)> {
        match self {
            TypeSpec::Integer(Some(lo), Some(hi)) if fits_fixnum(*lo) && fits_fixnum(*hi) => Some((*lo, *hi)),
            TypeSpec::Member(items) => {
                let mut lo = i64::MAX;
                let mut hi = i64::MIN;
                for it in items {
                    let n = it.as_fixnum()?;
                    lo = lo.min(n);
                    hi = hi.max(n);
                }
                if items.is_empty() { None } else { Some((lo, hi)) }
            }
            TypeSpec::Or(alts) => {
                let mut lo = i64::MAX;
                let mut hi = i64::MIN;
                for a in alts {
                    let (l, h) = a.fixnum_range()?;
                    lo = lo.min(l);
                    hi = hi.max(h);
                }
                if alts.is_empty() { None } else { Some((lo, hi)) }
            }
            TypeSpec::And(parts) => parts.iter().find_map(|p| p.fixnum_range()),
            _ => None,
        }
    }

    pub fn is_t(&self) -> bool {
        matches!(self, TypeSpec::T)
    }
}

/// Parse a type specifier, expanding `deftype`s.
pub fn parse_type(interp: &mut Interp, spec: &Val) -> LResult<TypeSpec> {
    let (head, args) = if spec.is_cons() { (spec.car(), spec.cdr()) } else { (spec.clone(), Val::NIL) };
    let Some(sym) = head.as_symbol() else {
        return Err(interp.make_error(&format!("Bad type specifier: {}", crate::printer::prin1_to_string(spec))));
    };
    if let Some(expander) = interp.cell(sym).deftype.clone() {
        let expansion = interp.apply(&expander, &args.to_vec())?;
        return parse_type(interp, &expansion);
    }
    let star = |v: &Val| v.as_symbol().is_some_and(|s| s.name() == "*");
    Ok(match sym.name() {
        "T" => TypeSpec::T,
        "NIL" => TypeSpec::Nil,
        "INTEGER" => {
            let lo_v = args.car();
            let hi_v = args.cadr();
            let mut lo = if args.is_nil() || star(&lo_v) { None } else { bound(&lo_v) };
            let mut hi = if args.cdr().is_nil() || star(&hi_v) { None } else { bound(&hi_v) };
            if lo_v.is_cons() {
                lo = lo.map(|x| x + 1);
            }
            if hi_v.is_cons() {
                hi = hi.map(|x| x - 1);
            }
            TypeSpec::Integer(lo, hi)
        }
        "FIXNUM" => TypeSpec::fixnum(),
        "BIT" => TypeSpec::Integer(Some(0), Some(1)),
        "UNSIGNED-BYTE" => match args.car().as_fixnum() {
            Some(n) if n < 62 => TypeSpec::Integer(Some(0), Some((1i64 << n) - 1)),
            _ => TypeSpec::Integer(Some(0), None),
        },
        "SIGNED-BYTE" => match args.car().as_fixnum() {
            Some(n) if n <= 62 && n >= 1 => TypeSpec::Integer(Some(-(1i64 << (n - 1))), Some((1i64 << (n - 1)) - 1)),
            _ => TypeSpec::Integer(None, None),
        },
        "MOD" => match args.car().as_fixnum() {
            Some(n) => TypeSpec::Integer(Some(0), Some(n - 1)),
            None => TypeSpec::Integer(Some(0), None),
        },
        "NON-NEGATIVE-FIXNUM" => TypeSpec::Integer(Some(0), Some(MOST_POSITIVE_FIXNUM)),
        "POSITIVE-FIXNUM" => TypeSpec::Integer(Some(1), Some(MOST_POSITIVE_FIXNUM)),
        "BIGNUM" => TypeSpec::And(vec![TypeSpec::Integer(None, None), TypeSpec::Not(Box::new(TypeSpec::fixnum()))]),
        "SINGLE-FLOAT" | "SHORT-FLOAT" => TypeSpec::SingleFloat,
        "DOUBLE-FLOAT" | "LONG-FLOAT" => TypeSpec::DoubleFloat,
        "FLOAT" => TypeSpec::Float,
        "RATIO" => TypeSpec::Ratio,
        "RATIONAL" => TypeSpec::Rational,
        "REAL" => TypeSpec::Real,
        "NUMBER" => TypeSpec::Number,
        "SYMBOL" => TypeSpec::Symbol,
        "KEYWORD" => TypeSpec::Keyword,
        "NULL" => TypeSpec::Null,
        "BOOLEAN" => TypeSpec::Member(vec![Val::NIL, Val::t()]),
        "CONS" => TypeSpec::Cons,
        "LIST" => TypeSpec::List,
        "ATOM" => TypeSpec::Atom,
        "STRING" | "SIMPLE-STRING" => TypeSpec::String,
        "CHARACTER" | "BASE-CHAR" | "STANDARD-CHAR" => TypeSpec::Character,
        "FUNCTION" | "COMPILED-FUNCTION" => TypeSpec::Function,
        "VECTOR" | "SIMPLE-VECTOR" | "ARRAY" | "SIMPLE-ARRAY" | "SEQUENCE" if sym.name() != "SEQUENCE" => {
            TypeSpec::Vector
        }
        "SEQUENCE" => TypeSpec::Or(vec![TypeSpec::List, TypeSpec::Vector, TypeSpec::String]),
        "HASH-TABLE" => TypeSpec::HashTable,
        "ROSE-NODE" => TypeSpec::RoseNode,
        "MEMBER" => TypeSpec::Member(args.to_vec()),
        "EQL" => TypeSpec::Member(vec![args.car()]),
        "OR" => {
            let mut v = Vec::new();
            for a in args.iter() {
                v.push(parse_type(interp, &a)?);
            }
            TypeSpec::Or(v)
        }
        "AND" => {
            let mut v = Vec::new();
            for a in args.iter() {
                v.push(parse_type(interp, &a)?);
            }
            TypeSpec::And(v)
        }
        "NOT" => TypeSpec::Not(Box::new(parse_type(interp, &args.car())?)),
        "SATISFIES" => match args.car().as_symbol() {
            Some(s) => TypeSpec::Satisfies(s),
            None => return Err(interp.make_error("Bad SATISFIES type specifier")),
        },
        "VALUES" => TypeSpec::T,
        _ => TypeSpec::Named(sym),
    })
}

pub fn typep(interp: &mut Interp, v: Raw, ty: &TypeSpec) -> LResult<bool> {
    Ok(match ty {
        TypeSpec::T => true,
        TypeSpec::Nil => false,
        TypeSpec::Integer(lo, hi) => {
            if is_fixnum(v) {
                let n = fixnum_value(v);
                lo.is_none_or(|l| n >= l) && hi.is_none_or(|h| n <= h)
            } else if let Some(Payload::Big(b)) = payload(v) {
                // A bignum is outside every bound that fits in a fixnum.
                use num_traits::Signed;
                if b.is_negative() { lo.is_none() } else { hi.is_none() }
            } else {
                false
            }
        }
        TypeSpec::SingleFloat => is_single(v),
        TypeSpec::DoubleFloat => matches!(payload(v), Some(Payload::Double(_))),
        TypeSpec::Float => is_single(v) || matches!(payload(v), Some(Payload::Double(_))),
        TypeSpec::Ratio => matches!(payload(v), Some(Payload::Ratio(_))),
        TypeSpec::Rational => is_fixnum(v) || matches!(payload(v), Some(Payload::Big(_) | Payload::Ratio(_))),
        TypeSpec::Real | TypeSpec::Number => raw_is_number(v),
        TypeSpec::Symbol => is_symbol(v),
        TypeSpec::Keyword => is_symbol(v) && raw_symbol(v).is_keyword(),
        TypeSpec::Null => v == NIL,
        TypeSpec::Cons => is_cons(v),
        TypeSpec::List => is_cons(v) || v == NIL,
        TypeSpec::Atom => !is_cons(v),
        TypeSpec::String => matches!(payload(v), Some(Payload::Str(_))),
        TypeSpec::Character => is_char(v),
        TypeSpec::Function => {
            matches!(payload(v), Some(Payload::Closure(_) | Payload::Prim(_) | Payload::Native(_)))
        }
        TypeSpec::Vector => matches!(payload(v), Some(Payload::Vector(_))),
        TypeSpec::HashTable => matches!(payload(v), Some(Payload::Hash(_))),
        TypeSpec::RoseNode => is_node(v),
        TypeSpec::Member(items) => items.iter().any(|i| raw_eql(i.raw(), v)),
        TypeSpec::Or(alts) => {
            for a in alts {
                if typep(interp, v, a)? {
                    return Ok(true);
                }
            }
            false
        }
        TypeSpec::And(parts) => {
            for p in parts {
                if !typep(interp, v, p)? {
                    return Ok(false);
                }
            }
            true
        }
        TypeSpec::Not(inner) => !typep(interp, v, inner)?,
        TypeSpec::Satisfies(f) => {
            let func = interp.function_value(*f)?;
            interp.apply(&func, &[Val::from_borrowed(v)])?.truthy()
        }
        TypeSpec::Named(name) => match payload(v) {
            Some(Payload::Cond(c)) => interp.condition_subtype_p(c.ctype, *name),
            Some(Payload::Any(rc, tn)) => {
                name.name() == *tn
                    || rc.downcast_ref::<crate::builtins::structs::StructInstance>().is_some_and(|s| s.info.is_a(*name))
            }
            Some(Payload::Enode(_)) => name.name() == "ENODE",
            _ => false,
        },
    })
}

/// A conservative `subtypep`: `true` only when the relation is certain.
pub fn subtypep(a: &TypeSpec, b: &TypeSpec) -> bool {
    use TypeSpec::*;
    match (a, b) {
        (_, T) => true,
        (Nil, _) => true,
        (Or(alts), _) => alts.iter().all(|x| subtypep(x, b)),
        (_, Or(alts)) if alts.iter().any(|x| subtypep(a, x)) => true,
        (_, And(parts)) => parts.iter().all(|x| subtypep(a, x)),
        (And(parts), _) => parts.iter().any(|x| subtypep(x, b)),
        (Member(items), _) => items.iter().all(|i| match b {
            Integer(lo, hi) => i.as_fixnum().is_some_and(|n| lo.is_none_or(|l| n >= l) && hi.is_none_or(|h| n <= h)),
            Member(others) => others.iter().any(|o| o.eql(i)),
            Symbol => i.is_symbol(),
            Null => i.is_nil(),
            List => i.is_nil() || i.is_cons(),
            Number | Real => i.is_number(),
            Rational => i.as_fixnum().is_some(),
            _ => false,
        }),
        (Integer(lo1, hi1), Integer(lo2, hi2)) => {
            let lo_ok = match (lo1, lo2) {
                (_, None) => true,
                (None, Some(_)) => false,
                (Some(a), Some(b)) => a >= b,
            };
            let hi_ok = match (hi1, hi2) {
                (_, None) => true,
                (None, Some(_)) => false,
                (Some(a), Some(b)) => a <= b,
            };
            lo_ok && hi_ok
        }
        (Integer(..), Rational | Real | Number | Atom) => true,
        (Ratio, Rational | Real | Number | Atom) => true,
        (Rational, Rational | Real | Number | Atom) => true,
        (SingleFloat, SingleFloat | Float | Real | Number | Atom) => true,
        (DoubleFloat, DoubleFloat | Float | Real | Number | Atom) => true,
        (Float, Float | Real | Number | Atom) => true,
        (Real, Real | Number | Atom) => true,
        (Number, Number | Atom) => true,
        (Keyword, Keyword | Symbol | Atom) => true,
        (Null, Null | Symbol | List | Atom) => true,
        (Symbol, Symbol | Atom) => true,
        (Cons, Cons | List) => true,
        (List, List) => true,
        (String, String | Atom) => true,
        (Character, Character | Atom) => true,
        (Function, Function | Atom) => true,
        (Vector, Vector | Atom) => true,
        (HashTable, HashTable | Atom) => true,
        (RoseNode, RoseNode | Atom) => true,
        (Named(x), Named(y)) => x == y,
        _ => false,
    }
}
