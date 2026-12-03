//! Arithmetic.  Fixnum cases are handled inline; everything else goes through
//! the numeric tower in [`crate::number`].

use super::*;
use crate::interp::{Interp, LResult, MANY, Prim, Unwind};
use crate::number::{Num, NumError};
use crate::stochastic::rng::Mt;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

pub fn num_err(it: &mut Interp, e: NumError) -> Unwind {
    match e {
        NumError::DivisionByZero => it.err("DIVISION-BY-ZERO", "arithmetic error DIVISION-BY-ZERO signalled"),
        NumError::Domain(msg) => it.err("ARITHMETIC-ERROR", msg),
    }
}

macro_rules! nr {
    ($it:expr, $e:expr) => {
        match $e {
            Ok(x) => x,
            Err(e) => return Err(num_err($it, e)),
        }
    };
}

#[inline]
pub fn add2(it: &mut Interp, a: Raw, b: Raw) -> LResult<Val> {
    if is_fixnum(a) && is_fixnum(b) {
        return Ok(Val::int(fixnum_value(a) + fixnum_value(b)));
    }
    Ok(Val::from_num(num(it, a)?.add(&num(it, b)?)))
}

#[inline]
pub fn sub2(it: &mut Interp, a: Raw, b: Raw) -> LResult<Val> {
    if is_fixnum(a) && is_fixnum(b) {
        return Ok(Val::int(fixnum_value(a) - fixnum_value(b)));
    }
    Ok(Val::from_num(num(it, a)?.sub(&num(it, b)?)))
}

#[inline]
pub fn mul2(it: &mut Interp, a: Raw, b: Raw) -> LResult<Val> {
    if is_fixnum(a) && is_fixnum(b) {
        return Ok(match fixnum_value(a).checked_mul(fixnum_value(b)) {
            Some(p) => Val::int(p),
            None => Val::from_num(Num::from_i128(fixnum_value(a) as i128 * fixnum_value(b) as i128)),
        });
    }
    Ok(Val::from_num(num(it, a)?.mul(&num(it, b)?)))
}

pub fn div2(it: &mut Interp, a: Raw, b: Raw) -> LResult<Val> {
    let r = num(it, a)?.div(&num(it, b)?);
    Ok(Val::from_num(nr!(it, r)))
}

/// Numeric comparison; `None` when unordered (NaN).
#[inline]
pub fn cmp2(it: &mut Interp, a: Raw, b: Raw) -> LResult<Option<Ordering>> {
    if is_fixnum(a) && is_fixnum(b) {
        return Ok(Some(fixnum_value(a).cmp(&fixnum_value(b))));
    }
    Ok(num(it, a)?.num_cmp(&num(it, b)?))
}

fn compare_chain(it: &mut Interp, a: &[Raw], ok: fn(Option<Ordering>) -> bool) -> LResult<Val> {
    if a.len() == 1 {
        num(it, a[0])?;
    }
    for w in a.windows(2) {
        let c = cmp2(it, w[0], w[1])?;
        if !ok(c) {
            return Ok(Val::NIL);
        }
    }
    Ok(Val::t())
}

fn p_add(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    match a.len() {
        0 => Ok(Val::fixnum(0)),
        1 => {
            num(it, a[0])?;
            Ok(v(a[0]))
        }
        2 => add2(it, a[0], a[1]),
        _ => {
            let mut acc = add2(it, a[0], a[1])?;
            for x in &a[2..] {
                acc = add2(it, acc.raw(), *x)?;
            }
            Ok(acc)
        }
    }
}

fn p_sub(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if a.len() == 1 {
        return sub2(it, make_fixnum(0), a[0]);
    }
    let mut acc = sub2(it, a[0], a[1])?;
    for x in &a[2..] {
        acc = sub2(it, acc.raw(), *x)?;
    }
    Ok(acc)
}

fn p_mul(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    match a.len() {
        0 => Ok(Val::fixnum(1)),
        1 => {
            num(it, a[0])?;
            Ok(v(a[0]))
        }
        _ => {
            let mut acc = mul2(it, a[0], a[1])?;
            for x in &a[2..] {
                acc = mul2(it, acc.raw(), *x)?;
            }
            Ok(acc)
        }
    }
}

fn p_div(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if a.len() == 1 {
        return div2(it, make_fixnum(1), a[0]);
    }
    let mut acc = div2(it, a[0], a[1])?;
    for x in &a[2..] {
        acc = div2(it, acc.raw(), *x)?;
    }
    Ok(acc)
}

pub fn max2(it: &mut Interp, a: Raw, b: Raw) -> LResult<Val> {
    if is_fixnum(a) && is_fixnum(b) {
        return Ok(v(if fixnum_value(a) >= fixnum_value(b) { a } else { b }));
    }
    Ok(Val::from_num(num(it, a)?.max(&num(it, b)?)))
}

pub fn min2(it: &mut Interp, a: Raw, b: Raw) -> LResult<Val> {
    if is_fixnum(a) && is_fixnum(b) {
        return Ok(v(if fixnum_value(a) <= fixnum_value(b) { a } else { b }));
    }
    Ok(Val::from_num(num(it, a)?.min(&num(it, b)?)))
}

fn fold2(it: &mut Interp, a: &[Raw], f: fn(&mut Interp, Raw, Raw) -> LResult<Val>) -> LResult<Val> {
    num(it, a[0])?;
    let mut acc = v(a[0]);
    for x in &a[1..] {
        acc = f(it, acc.raw(), *x)?;
    }
    Ok(acc)
}

fn rounding(it: &mut Interp, a: &[Raw], mode: u8) -> LResult<Val> {
    let x = num(it, a[0])?;
    let d = if a.len() > 1 { num(it, a[1])? } else { Num::Fix(1) };
    if let (Num::Fix(n), Num::Fix(m)) = (&x, &d)
        && *m != 0
        && mode == 0
    {
        let q = n.div_euclid(*m);
        let r = n.rem_euclid(*m);
        // div_euclid rounds so that the remainder is non-negative; floor wants the sign of the divisor
        let (q, r) = if r != 0 && *m < 0 { (q - 1, r + *m) } else { (q, r) };
        return Ok(it.values2(Val::int(q), Val::int(r)));
    }
    let r = match mode {
        0 => x.floor(&d),
        1 => x.ceiling(&d),
        2 => x.truncate(&d),
        _ => x.round(&d),
    };
    let (q, r) = nr!(it, r);
    Ok(it.values2(Val::from_num(q), Val::from_num(r)))
}

fn int_op(it: &mut Interp, a: &[Raw], identity: i64, f: fn(&Num, &Num) -> Result<Num, NumError>) -> LResult<Val> {
    let mut acc = Num::Fix(identity);
    for x in a {
        let n = num(it, *x)?;
        acc = nr!(it, f(&acc, &n));
    }
    Ok(Val::from_num(acc))
}

pub fn random_state_of(it: &mut Interp, r: Option<Raw>) -> LResult<Rc<RefCell<Mt>>> {
    let state = match r {
        Some(r) => v(r),
        None => it.cell(crate::symbol::syms().random_state_var).value.clone(),
    };
    match state.as_any::<RefCell<Mt>>() {
        Some(s) => Ok(s),
        None => Err(it.type_error(state.raw(), "RANDOM-STATE")),
    }
}

pub fn make_random_state_val(mt: Mt) -> Val {
    Val::any(Rc::new(RefCell::new(mt)), "RANDOM-STATE")
}

/// `(sb-ext:seed-random-state seed)` for an integer seed.
pub fn seed_from_num(it: &mut Interp, seed: &Num) -> LResult<Mt> {
    match seed {
        Num::Fix(n) if *n >= 0 => Ok(Mt::from_u64(*n as u64)),
        Num::Big(b) if num_traits::Signed::is_positive(&**b) => {
            let (_, digits) = b.to_u32_digits();
            Ok(Mt::from_integer_words(&digits))
        }
        _ => Err(it.type_error(Val::from_num(seed.clone()).raw(), "(OR (UNSIGNED-BYTE) RANDOM-STATE BOOLEAN)")),
    }
}

fn os_seed() -> Mt {
    let mut words = [0u32; 8];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| {
            use std::io::Read;
            let mut buf = [0u8; 32];
            f.read_exact(&mut buf)?;
            for (i, w) in words.iter_mut().enumerate() {
                *w = u32::from_le_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap());
            }
            Ok(())
        })
        .is_ok();
    if !ok {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(1);
        words[0] = t as u32;
        words[1] = (t >> 32) as u32;
        words[2] = std::process::id();
    }
    Mt::from_words(&words)
}

fn p_seed_random_state(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if a.is_empty() || a[0] == NIL {
        let cur = random_state_of(it, None)?;
        return Ok(make_random_state_val(cur.borrow().clone()));
    }
    if a[0] == Val::t().raw() {
        return Ok(make_random_state_val(os_seed()));
    }
    if let Some(s) = v(a[0]).as_any::<RefCell<Mt>>() {
        return Ok(make_random_state_val(s.borrow().clone()));
    }
    let n = num(it, a[0])?;
    Ok(make_random_state_val(seed_from_num(it, &n)?))
}

fn p_random(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let state = random_state_of(it, a.get(1).copied())?;
    let mut mt = state.borrow_mut();
    let arg = a[0];
    if is_fixnum(arg) && fixnum_value(arg) > 0 {
        return Ok(Val::fixnum(mt.random_fixnum(fixnum_value(arg))));
    }
    if is_single(arg) && single_value(arg) > 0.0 {
        return Ok(Val::single(mt.random_single(single_value(arg))));
    }
    match payload(arg) {
        Some(Payload::Double(d)) if *d > 0.0 => Ok(Val::double(mt.random_double(*d))),
        Some(Payload::Big(b)) if num_traits::Signed::is_positive(b) => {
            // Accept/reject over enough 32-bit chunks (the stream differs from SBCL's for bignums).
            let bits = b.bits();
            loop {
                let mut digits = Vec::new();
                let mut left = bits;
                while left > 0 {
                    let c = mt.chunk();
                    digits.push(if left >= 32 { c } else { c & ((1u32 << left) - 1) });
                    left = left.saturating_sub(32);
                }
                let candidate = num_bigint::BigInt::from(num_bigint::BigUint::new(digits));
                if &candidate < b {
                    return Ok(Val::from_num(Num::from_bigint(candidate)));
                }
            }
        }
        _ => {
            drop(mt);
            Err(it.type_error(arg, "(OR (INTEGER 1) (FLOAT (0)))"))
        }
    }
}

pub fn install_random(it: &mut Interp) {
    it.defvar("*RANDOM-STATE*", make_random_state_val(Mt::from_u32(5489)));
}

fn float_of(it: &mut Interp, r: Raw) -> LResult<Num> {
    num(it, r)
}

fn p_coerce_float(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let x = float_of(it, a[0])?;
    let double = a.len() > 1 && matches!(payload(a[1]), Some(Payload::Double(_)));
    Ok(Val::from_num(if double { x.to_double() } else { x.to_single() }))
}

pub static PRIMS: &[Prim] = &[
    prim!(pure "+", 0, MANY, p_add),
    prim!(pure "-", 1, MANY, p_sub),
    prim!(pure "*", 0, MANY, p_mul),
    prim!(pure "/", 1, MANY, p_div),
    prim!(pure "1+", 1, 1, |it, a| add2(it, a[0], make_fixnum(1))),
    prim!(pure "1-", 1, 1, |it, a| sub2(it, a[0], make_fixnum(1))),
    prim!(pure "=", 1, MANY, |it, a| compare_chain(it, a, |c| c == Some(Ordering::Equal))),
    prim!(pure "<", 1, MANY, |it, a| compare_chain(it, a, |c| c == Some(Ordering::Less))),
    prim!(pure ">", 1, MANY, |it, a| compare_chain(it, a, |c| c == Some(Ordering::Greater))),
    prim!(pure "<=", 1, MANY, |it, a| compare_chain(it, a, |c| matches!(c, Some(Ordering::Less | Ordering::Equal)))),
    prim!(pure ">=", 1, MANY, |it, a| compare_chain(it, a, |c| matches!(c, Some(Ordering::Greater | Ordering::Equal)))),
    prim!(pure "/=", 1, MANY, |it, a| {
        for i in 0..a.len() {
            for j in i + 1..a.len() {
                if cmp2(it, a[i], a[j])? == Some(Ordering::Equal) {
                    return Ok(Val::NIL);
                }
            }
        }
        if a.len() == 1 {
            num(it, a[0])?;
        }
        Ok(Val::t())
    }),
    prim!(pure "MAX", 1, MANY, |it, a| fold2(it, a, max2)),
    prim!(pure "MIN", 1, MANY, |it, a| fold2(it, a, min2)),
    prim!(pure "ABS", 1, 1, |it, a| Ok(Val::from_num(num(it, a[0])?.abs()))),
    prim!(pure "SIGNUM", 1, 1, |it, a| {
        let n = num(it, a[0])?;
        let s = if n.is_zero() { 0 } else if n.is_plus() { 1 } else { -1 };
        Ok(match n {
            Num::Single(_) => Val::single(s as f32),
            Num::Double(_) => Val::double(s as f64),
            _ => Val::fixnum(s),
        })
    }),
    prim!(pure "FLOOR", 1, 2, |it, a| rounding(it, a, 0)),
    prim!(pure "CEILING", 1, 2, |it, a| rounding(it, a, 1)),
    prim!(pure "TRUNCATE", 1, 2, |it, a| rounding(it, a, 2)),
    prim!(pure "ROUND", 1, 2, |it, a| rounding(it, a, 3)),
    prim!(pure "MOD", 2, 2, |it, a| {
        if is_fixnum(a[0]) && is_fixnum(a[1]) && fixnum_value(a[1]) > 0 {
            return Ok(Val::fixnum(fixnum_value(a[0]).rem_euclid(fixnum_value(a[1]))));
        }
        let r = num(it, a[0])?.modulo(&num(it, a[1])?);
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "REM", 2, 2, |it, a| {
        let r = num(it, a[0])?.rem(&num(it, a[1])?);
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "EXPT", 2, 2, |it, a| {
        let r = num(it, a[0])?.expt(&num(it, a[1])?);
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "SQRT", 1, 1, |it, a| {
        let r = num(it, a[0])?.sqrt();
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "ISQRT", 1, 1, |it, a| {
        let r = num(it, a[0])?.isqrt();
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "EXP", 1, 1, |it, a| Ok(Val::from_num(num(it, a[0])?.exp()))),
    prim!(pure "LOG", 1, 2, |it, a| {
        let x = num(it, a[0])?;
        let r = if a.len() > 1 { x.log(&num(it, a[1])?) } else { x.ln() };
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "SIN", 1, 1, |it, a| Ok(Val::from_num(num(it, a[0])?.sin()))),
    prim!(pure "COS", 1, 1, |it, a| Ok(Val::from_num(num(it, a[0])?.cos()))),
    prim!(pure "TAN", 1, 1, |it, a| Ok(Val::from_num(num(it, a[0])?.tan()))),
    prim!(pure "ATAN", 1, 1, |it, a| Ok(Val::from_num(num(it, a[0])?.atan()))),
    prim!(pure "GCD", 0, MANY, |it, a| int_op(it, a, 0, |x, y| x.gcd(y))),
    prim!(pure "LCM", 0, MANY, |it, a| int_op(it, a, 1, |x, y| x.lcm(y))),
    prim!(pure "LOGAND", 0, MANY, |it, a| int_op(it, a, -1, |x, y| x.logand(y))),
    prim!(pure "LOGIOR", 0, MANY, |it, a| int_op(it, a, 0, |x, y| x.logior(y))),
    prim!(pure "LOGXOR", 0, MANY, |it, a| int_op(it, a, 0, |x, y| x.logxor(y))),
    prim!(pure "LOGNOT", 1, 1, |it, a| {
        let r = num(it, a[0])?.lognot();
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "ASH", 2, 2, |it, a| {
        let c = fix(it, a[1])?;
        let r = num(it, a[0])?.ash(c);
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "INTEGER-LENGTH", 1, 1, |it, a| {
        let r = num(it, a[0])?.integer_length();
        Ok(Val::int(nr!(it, r) as i64))
    }),
    prim!(pure "LOGCOUNT", 1, 1, |it, a| {
        let r = num(it, a[0])?.logcount();
        Ok(Val::int(nr!(it, r) as i64))
    }),
    prim!(pure "NUMERATOR", 1, 1, |it, a| {
        let r = num(it, a[0])?.numerator();
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "DENOMINATOR", 1, 1, |it, a| {
        let r = num(it, a[0])?.denominator();
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "FLOAT", 1, 2, p_coerce_float),
    prim!(pure "RATIONAL", 1, 1, |it, a| {
        let r = num(it, a[0])?.rational();
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "RATIONALIZE", 1, 1, |it, a| {
        let r = num(it, a[0])?.rational();
        Ok(Val::from_num(nr!(it, r)))
    }),
    prim!(pure "ZEROP", 1, 1, |it, a| ok_bool(num(it, a[0])?.is_zero())),
    prim!(pure "PLUSP", 1, 1, |it, a| ok_bool(num(it, a[0])?.is_plus())),
    prim!(pure "MINUSP", 1, 1, |it, a| ok_bool(num(it, a[0])?.is_minus())),
    prim!(pure "EVENP", 1, 1, |it, a| {
        let r = num(it, a[0])?.is_even();
        ok_bool(nr!(it, r))
    }),
    prim!(pure "ODDP", 1, 1, |it, a| {
        let r = num(it, a[0])?.is_odd();
        ok_bool(nr!(it, r))
    }),
    prim!(pure "NUMBERP", 1, 1, |_, a| ok_bool(raw_is_number(a[0]))),
    prim!(pure "REALP", 1, 1, |_, a| ok_bool(raw_is_number(a[0]))),
    prim!(pure "INTEGERP", 1, 1, |_, a| ok_bool(is_fixnum(a[0]) || matches!(payload(a[0]), Some(Payload::Big(_))))),
    prim!(pure "FIXNUMP", 1, 1, |_, a| ok_bool(is_fixnum(a[0]))),
    prim!(pure "RATIONALP", 1, 1, |_, a| {
        ok_bool(is_fixnum(a[0]) || matches!(payload(a[0]), Some(Payload::Big(_) | Payload::Ratio(_))))
    }),
    prim!(pure "FLOATP", 1, 1, |_, a| ok_bool(is_single(a[0]) || matches!(payload(a[0]), Some(Payload::Double(_))))),
    prim!(pure "SINGLE-FLOAT-BITS", 1, 1, |it, a| {
        if !is_single(a[0]) {
            return Err(it.type_error(a[0], "SINGLE-FLOAT"));
        }
        Ok(Val::fixnum(single_value(a[0]).to_bits() as i32 as i64))
    }),
    prim!(pure "BITS-SINGLE-FLOAT", 1, 1, |it, a| Ok(Val::single(f32::from_bits(fix(it, a[0])? as u32)))),
    prim!("RANDOM", 1, 2, p_random),
    prim!("SEED-RANDOM-STATE", 0, 1, p_seed_random_state),
    prim!("MAKE-RANDOM-STATE", 0, 1, p_seed_random_state),
    prim!(pure "RANDOM-STATE-P", 1, 1, |_, a| ok_bool(v(a[0]).as_any::<RefCell<Mt>>().is_some())),
];
