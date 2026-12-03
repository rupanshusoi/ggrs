//! Common Lisp's numeric tower, modelled bit for bit on SBCL 2.6.11 (x86-64, glibc).
//!
//! The tower has five representations: fixnums (62 bits + sign, like SBCL),
//! bignums, ratios, single-floats and double-floats.  There are no complex
//! numbers: every operation whose Lisp result would be complex returns
//! `Err(NumError::Domain(..))`.
//!
//! The reference semantics are those of SBCL's generic functions as called
//! with arguments of unknown type (`(funcall #'+ a b)`), which is also what
//! SBCL-compiled code does when it knows nothing about the types.
//! `tests/sbcl_crosscheck.rs` compares every operation of this module with
//! SBCL on a generated corpus, printed result against printed result.
//!
//! # Fidelity notes
//!
//! * Float arithmetic is plain IEEE-754 round-to-nearest-even, as in SBCL.
//!   Irrational functions call the C library exactly the way SBCL does
//!   (`irrat.lisp`): a single-float argument is widened to double, passed to
//!   libm and the result is narrowed again.  Results are therefore identical
//!   to SBCL's as long as both run against the same libm.
//! * SBCL runs with the floating-point traps `:overflow`, `:invalid` and
//!   `:divide-by-zero` enabled.  Operations that return a [`NumResult`]
//!   reproduce those traps as errors (`DivisionByZero`, or `Domain` with a
//!   message starting with `"floating-point overflow"` /
//!   `"floating-point invalid operation"`).  Operations whose signature has no
//!   error channel (`add`, `sub`, `mul`, `neg`, `abs`, `exp`, `sin`, `cos`,
//!   `tan`, `atan`, `max`, `min`, `to_single`, `to_double`, `to_f64`, the
//!   comparisons) return what SBCL returns when those traps are masked
//!   (`sb-int:with-float-traps-masked`): infinities and NaNs.  The `try_*`
//!   variants (`try_add`, `try_sub`, `try_mul`, `try_exp`, `try_sin`,
//!   `try_cos`, `try_tan`, `try_atan`, `try_to_single`, `try_to_double`,
//!   `try_coerce_single`) reproduce the traps instead; a computation that
//!   uses only those and the other fallible operations never produces an
//!   infinity or a NaN, exactly like SBCL in its default configuration.
//! * When the mathematical result is complex, SBCL computes the complex
//!   number, and computing it can trap (`(log -7 1)` is a division by zero,
//!   `(expt -1e30 2.5)` overflows).  Those traps are reproduced, so the error
//!   is the one SBCL signals; otherwise the error is `Domain("complex result
//!   ...")`.
//! * Rational to float conversion is correctly rounded (nearest-even), which
//!   is what SBCL's `float-ratio` / `bignum-to-float` produce, and comparisons
//!   between floats and rationals are exact.
//! * Not modelled: signalling NaNs (they are only printed the way SBCL prints
//!   them), and SBCL's heap limit (see [`MAX_INTEGER_BITS`]).
//!
//! # `BigRational`
//!
//! [`BigRational`] is `num_rational::Ratio<num_bigint::BigInt>` built on the
//! `num-bigint` this crate depends on directly.  It is *not*
//! `num_rational::BigRational`: num-rational 0.4.2 defines that alias over its
//! own private dependency, num-bigint 0.4, whose `BigInt` is a different type
//! from num-bigint 0.5's.  Import the alias from this module.

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::Ratio;
use num_traits::{One, Pow, Signed, ToPrimitive, Zero};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::hint::black_box;

/// An exact ratio of two `num_bigint::BigInt`s (see the module docs for why
/// this is not `num_rational::BigRational`).
pub type BigRational = Ratio<BigInt>;

/// SBCL's `most-positive-fixnum` on 64-bit platforms.
pub const MOST_POSITIVE_FIXNUM: i64 = (1 << 62) - 1;
/// SBCL's `most-negative-fixnum` on 64-bit platforms.
pub const MOST_NEGATIVE_FIXNUM: i64 = -(1 << 62);

/// Integer results that would need more bits than this are refused with a
/// `Domain` error instead of being computed (`expt`, `ash`, the `R` exponent
/// marker of the reader).  SBCL itself fails on such results with "can't
/// represent result of left shift", "Exponent too large to fit into memory" or
/// heap exhaustion, depending on the operation and the heap size.
pub const MAX_INTEGER_BITS: u64 = 1 << 30;

/// A Common Lisp real number.
#[derive(Clone, Debug)]
pub enum Num {
    /// A fixnum. Invariant: within `[MOST_NEGATIVE_FIXNUM, MOST_POSITIVE_FIXNUM]`.
    Fix(i64),
    /// A bignum. Invariant: outside the fixnum range.
    Big(Box<BigInt>),
    /// A ratio. Invariant: reduced, denominator > 1.
    Ratio(Box<BigRational>),
    /// A single-float.
    Single(f32),
    /// A double-float.
    Double(f64),
}

/// An arithmetic error.
#[derive(Clone, Debug, PartialEq)]
pub enum NumError {
    /// CL `division-by-zero` (exact division by zero, or the IEEE
    /// divide-by-zero trap: `(/ 1.0 0.0)`, `(log 0)`, `(expt 0.0 -1)`).
    DivisionByZero,
    /// Any other arithmetic error, with a message.  Messages start with
    /// `"floating-point overflow"`, `"floating-point invalid operation"`,
    /// `"complex result"` or describe a type / size error.
    Domain(String),
}

pub type NumResult<T> = Result<T, NumError>;

impl fmt::Display for NumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumError::DivisionByZero => f.write_str("arithmetic error DIVISION-BY-ZERO signalled"),
            NumError::Domain(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for NumError {}

impl fmt::Display for Num {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_lisp_string())
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[cold]
fn overflow_error() -> NumError {
    NumError::Domain("floating-point overflow".to_string())
}

#[cold]
fn invalid_error() -> NumError {
    NumError::Domain("floating-point invalid operation".to_string())
}

#[cold]
fn complex_error(op: &str, args: &[&Num]) -> NumError {
    let mut msg = format!("complex result: ({op}");
    for a in args {
        msg.push(' ');
        msg.push_str(&a.to_lisp_string());
    }
    msg.push_str(") is not a real number");
    NumError::Domain(msg)
}

#[cold]
fn type_error(value: &Num, expected: &str) -> NumError {
    NumError::Domain(format!(
        "type error: the value {} is not of type {}",
        value.to_lisp_string(),
        expected
    ))
}

#[cold]
fn too_large_error(what: &str) -> NumError {
    NumError::Domain(format!("integer too large: {what}"))
}

// ---------------------------------------------------------------------------
// IEEE helpers
// ---------------------------------------------------------------------------

/// The operations the float code needs, for `f32` and `f64`.
trait Flt:
    Copy
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    const ZERO: Self;
    /// `most-negative-fixnum` as a float (exact).
    const MIN_FIX: Self;
    /// The largest float that is not above `most-positive-fixnum`.
    const MAX_FIX: Self;
    fn wrap(self) -> Num;
    fn of_i64(n: i64) -> Self;
    fn widen(self) -> f64;
    fn fl_floor(self) -> Self;
    fn fl_ceil(self) -> Self;
    fn fl_trunc(self) -> Self;
    fn fl_round_even(self) -> Self;
    fn fl_abs(self) -> Self;
    fn as_i64(self) -> i64;
    fn nan(self) -> bool;
    fn finite(self) -> bool;
}

impl Flt for f32 {
    const ZERO: f32 = 0.0;
    const MIN_FIX: f32 = -4611686018427387904.0; // -2^62
    const MAX_FIX: f32 = 4611685743549480960.0; // 2^62 - 2^38
    #[inline]
    fn wrap(self) -> Num {
        Num::Single(self)
    }
    #[inline]
    fn of_i64(n: i64) -> f32 {
        n as f32
    }
    #[inline]
    fn widen(self) -> f64 {
        self as f64
    }
    #[inline]
    fn fl_floor(self) -> f32 {
        self.floor()
    }
    #[inline]
    fn fl_ceil(self) -> f32 {
        self.ceil()
    }
    #[inline]
    fn fl_trunc(self) -> f32 {
        self.trunc()
    }
    #[inline]
    fn fl_round_even(self) -> f32 {
        self.round_ties_even()
    }
    #[inline]
    fn fl_abs(self) -> f32 {
        self.abs()
    }
    #[inline]
    fn as_i64(self) -> i64 {
        self as i64
    }
    #[inline]
    fn nan(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn finite(self) -> bool {
        self.is_finite()
    }
}

impl Flt for f64 {
    const ZERO: f64 = 0.0;
    const MIN_FIX: f64 = -4611686018427387904.0; // -2^62
    const MAX_FIX: f64 = 4611686018427387392.0; // 2^62 - 2^9
    #[inline]
    fn wrap(self) -> Num {
        Num::Double(self)
    }
    #[inline]
    fn of_i64(n: i64) -> f64 {
        n as f64
    }
    #[inline]
    fn widen(self) -> f64 {
        self
    }
    #[inline]
    fn fl_floor(self) -> f64 {
        self.floor()
    }
    #[inline]
    fn fl_ceil(self) -> f64 {
        self.ceil()
    }
    #[inline]
    fn fl_trunc(self) -> f64 {
        self.trunc()
    }
    #[inline]
    fn fl_round_even(self) -> f64 {
        self.round_ties_even()
    }
    #[inline]
    fn fl_abs(self) -> f64 {
        self.abs()
    }
    #[inline]
    fn as_i64(self) -> i64 {
        self as i64
    }
    #[inline]
    fn nan(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn finite(self) -> bool {
        self.is_finite()
    }
}

/// Emulate SBCL's enabled traps for the result `r` of an arithmetic
/// operation on `a` and `b`: a NaN produced from non-NaN operands is the
/// invalid-operation trap, an infinity produced from finite operands is the
/// overflow trap.
#[inline]
fn trap_check<T: Flt>(r: T, a: T, b: T) -> NumResult<T> {
    if r.finite() {
        Ok(r)
    } else if r.nan() {
        if a.nan() || b.nan() {
            Ok(r)
        } else {
            Err(invalid_error())
        }
    } else if a.finite() && b.finite() {
        Err(overflow_error())
    } else {
        Ok(r)
    }
}

#[inline]
fn t_add<T: Flt>(a: T, b: T) -> NumResult<T> {
    trap_check(a + b, a, b)
}

#[inline]
fn t_sub<T: Flt>(a: T, b: T) -> NumResult<T> {
    trap_check(a - b, a, b)
}

#[inline]
fn t_mul<T: Flt>(a: T, b: T) -> NumResult<T> {
    trap_check(a * b, a, b)
}

#[inline]
fn t_div<T: Flt>(a: T, b: T) -> NumResult<T> {
    if b == T::ZERO && a.finite() && a != T::ZERO {
        return Err(NumError::DivisionByZero);
    }
    trap_check(a / b, a, b)
}

/// `(coerce x 'single-float)` for a double, with the overflow trap.
#[inline]
fn narrow_checked(x: f64) -> NumResult<f32> {
    let r = x as f32;
    if r.is_infinite() && x.is_finite() {
        Err(overflow_error())
    } else {
        Ok(r)
    }
}

// The C library, called the way SBCL calls it.  `black_box` keeps the
// optimizer from specialising a call on a constant argument: LLVM would
// otherwise rewrite e.g. `pow(x, 0.5)` as `sqrt(x)` and `pow(x, 2.0)` as
// `x * x`, which need not agree with libm's `pow` in the last bit.

#[inline(never)]
fn libm_exp(x: f64) -> f64 {
    black_box(x).exp()
}

#[inline(never)]
fn libm_log(x: f64) -> f64 {
    black_box(x).ln()
}

#[inline(never)]
fn libm_log2(x: f64) -> f64 {
    black_box(x).log2()
}

#[inline(never)]
fn libm_log1p(x: f64) -> f64 {
    black_box(x).ln_1p()
}

#[inline(never)]
fn libm_pow(x: f64, y: f64) -> f64 {
    black_box(x).powf(black_box(y))
}

#[inline(never)]
fn libm_sin(x: f64) -> f64 {
    black_box(x).sin()
}

#[inline(never)]
fn libm_cos(x: f64) -> f64 {
    black_box(x).cos()
}

#[inline(never)]
fn libm_tan(x: f64) -> f64 {
    black_box(x).tan()
}

#[inline(never)]
fn libm_atan(x: f64) -> f64 {
    black_box(x).atan()
}

/// `%log2` with SBCL's traps; the argument is never negative.
fn log2_checked(x: f64) -> NumResult<f64> {
    if x == 0.0 {
        Err(NumError::DivisionByZero)
    } else {
        Ok(libm_log2(x))
    }
}

/// `%log` with SBCL's traps; the argument is never negative.
fn log_checked(x: f64) -> NumResult<f64> {
    if x == 0.0 {
        Err(NumError::DivisionByZero)
    } else {
        Ok(libm_log(x))
    }
}

/// `%pow` with SBCL's traps.
fn pow_checked(x: f64, y: f64) -> NumResult<f64> {
    let r = libm_pow(x, y);
    if r.is_nan() {
        if x.is_nan() || y.is_nan() {
            Ok(r)
        } else {
            Err(invalid_error())
        }
    } else if r.is_infinite() && x.is_finite() && y.is_finite() {
        if x == 0.0 {
            Err(NumError::DivisionByZero)
        } else {
            Err(overflow_error())
        }
    } else {
        Ok(r)
    }
}

/// Split a finite double into `(mantissa, exponent, negative)` with
/// `|x| = mantissa * 2^exponent`; `None` for infinities and NaNs.
#[inline]
fn decode_f64(x: f64) -> Option<(u64, i32, bool)> {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0x7ff {
        None
    } else if exp == 0 {
        Some((frac, -1074, neg))
    } else {
        Some((frac | (1u64 << 52), exp - 1075, neg))
    }
}

/// The exact integer value of a float known to be integral and finite.
fn integral_float_to_bigint(x: f64) -> Option<BigInt> {
    let (m, e, neg) = decode_f64(x)?;
    let mag = if e >= 0 {
        BigInt::from(m) << (e as u32)
    } else {
        BigInt::from(m >> ((-e) as u32).min(63))
    };
    Some(if neg { -mag } else { mag })
}

/// Parameters of an IEEE binary format, for the correctly rounded conversions.
#[derive(Clone, Copy)]
struct Format {
    /// Significand precision in bits.
    prec: i64,
    /// Exponent of the least significant bit of the smallest subnormal.
    min_e: i64,
    /// Exponent of the leading bit of the largest finite value.
    max_top: i64,
}

const F32_FORMAT: Format = Format { prec: 24, min_e: -149, max_top: 127 };
const F64_FORMAT: Format = Format { prec: 53, min_e: -1074, max_top: 1023 };

/// The correctly rounded (nearest-even) value of `|num| / den` in format `f`,
/// as `Some((m, e))` meaning `m * 2^e` with `m <= 2^prec`, or `None` when the
/// value is too large for the format.  `den` must be positive.
fn round_ratio(num: &BigInt, den: &BigInt, f: Format) -> Option<(u64, i64)> {
    if num.is_zero() {
        return Some((0, 0));
    }
    let a = num.bits() as i64;
    let b = den.bits() as i64;
    // 2^(a-b-1) < |num|/den < 2^(a-b+1)
    if a - b - 1 > f.max_top {
        return None;
    }
    if a - b + 1 < f.min_e - 1 {
        return Some((0, 0));
    }
    // Scale so that the integer quotient has prec+2 or prec+3 bits.
    let s = f.prec + 2 - (a - b);
    let mag = num.magnitude();
    let (q, sticky) = if den.is_one() {
        if s >= 0 {
            (mag << (s as u64), false)
        } else {
            let drop = (-s) as u64;
            (mag >> drop, mag.trailing_zeros().unwrap_or(0) < drop)
        }
    } else {
        let d = den.magnitude();
        let (q, r) = if s >= 0 { (mag << (s as u64)).div_rem(d) } else { mag.div_rem(&(d << ((-s) as u64))) };
        (q, !r.is_zero())
    };
    let q = q.to_u64().expect("quotient fits in 64 bits");
    let len = 64 - q.leading_zeros() as i64;
    // Number of low bits of q that do not fit in the significand.
    let drop = (len - f.prec).max(f.min_e + s);
    debug_assert!(drop >= 2);
    if drop > 63 {
        // Below half of the smallest subnormal.
        return Some((0, 0));
    }
    let mut m = q >> drop;
    let half = (q >> (drop - 1)) & 1 == 1;
    let rest = sticky || (q & ((1u64 << (drop - 1)) - 1)) != 0;
    if half && (rest || m & 1 == 1) {
        m += 1;
    }
    if m == 0 {
        return Some((0, 0));
    }
    let e = drop - s;
    let top = e + (64 - m.leading_zeros() as i64) - 1;
    if top > f.max_top { None } else { Some((m, e)) }
}

fn assemble_f64(m: u64, e: i64, neg: bool) -> f64 {
    let sign = if neg { 1u64 << 63 } else { 0 };
    if m == 0 {
        return f64::from_bits(sign);
    }
    let len = 64 - m.leading_zeros() as i64;
    let top = e + len - 1;
    let bits = if top >= -1022 {
        let mant = if len <= 53 { m << (53 - len) } else { m >> (len - 53) };
        (((top + 1023) as u64) << 52) | (mant & ((1u64 << 52) - 1))
    } else {
        m << (e + 1074)
    };
    f64::from_bits(bits | sign)
}

fn assemble_f32(m: u64, e: i64, neg: bool) -> f32 {
    let sign = if neg { 1u32 << 31 } else { 0 };
    if m == 0 {
        return f32::from_bits(sign);
    }
    let len = 64 - m.leading_zeros() as i64;
    let top = e + len - 1;
    let bits = if top >= -126 {
        let mant = if len <= 24 { m << (24 - len) } else { m >> (len - 24) };
        (((top + 127) as u32) << 23) | (mant as u32 & ((1u32 << 23) - 1))
    } else {
        (m << (e + 149)) as u32
    };
    f32::from_bits(bits | sign)
}

/// `num / den` as a correctly rounded double (infinite on overflow).
fn ratio_to_f64(num: &BigInt, den: &BigInt) -> f64 {
    let neg = num.is_negative();
    match round_ratio(num, den, F64_FORMAT) {
        Some((m, e)) => assemble_f64(m, e, neg),
        None => {
            if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        }
    }
}

/// `num / den` as a correctly rounded single (infinite on overflow).
fn ratio_to_f32(num: &BigInt, den: &BigInt) -> f32 {
    let neg = num.is_negative();
    match round_ratio(num, den, F32_FORMAT) {
        Some((m, e)) => assemble_f32(m, e, neg),
        None => {
            if neg {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        }
    }
}

/// The exact rational value of a finite double.
fn f64_to_rational(x: f64) -> Option<Num> {
    let (m, e, neg) = decode_f64(x)?;
    if m == 0 {
        return Some(Num::Fix(0));
    }
    let tz = m.trailing_zeros();
    let m = m >> tz;
    let e = e + tz as i32;
    let signed = if neg { -(m as i64) } else { m as i64 };
    Some(if e >= 0 {
        if e <= 9 {
            Num::Fix(signed << e)
        } else {
            Num::from_bigint(BigInt::from(signed) << (e as u32))
        }
    } else {
        // m is odd, so the ratio is already reduced.
        Num::Ratio(Box::new(Ratio::new_raw(BigInt::from(signed), BigInt::one() << ((-e) as u32))))
    })
}

/// Compare the fixnum `a` with the double `f` exactly.
#[inline]
fn cmp_i64_f64(a: i64, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f >= 9223372036854775808.0 {
        return Some(Ordering::Less);
    }
    if f < -9223372036854775808.0 {
        return Some(Ordering::Greater);
    }
    let t = f.trunc();
    let ti = t as i64;
    Some(match a.cmp(&ti) {
        Ordering::Equal => {
            if f > t {
                Ordering::Less
            } else if f < t {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        other => other,
    })
}

/// Compare the rational `r` with the double `f` exactly.
fn cmp_rational_f64(r: &Num, f: f64) -> Option<Ordering> {
    if let Num::Fix(a) = r {
        return cmp_i64_f64(*a, f);
    }
    if f.is_nan() {
        return None;
    }
    if f == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if f == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    let (m, e, neg) = decode_f64(f)?;
    let fm = if neg { -BigInt::from(m) } else { BigInt::from(m) };
    Some(match r {
        Num::Big(b) => {
            if e >= 0 {
                (**b).cmp(&(fm << (e as u32)))
            } else if b.is_negative() {
                // |f| < 2^53 < |b|
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
        Num::Ratio(q) => {
            if e >= 0 {
                q.numer().cmp(&((fm << (e as u32)) * q.denom()))
            } else {
                (q.numer() << ((-e) as u32)).cmp(&(fm * q.denom()))
            }
        }
        _ => unreachable!("cmp_rational_f64 called with a float"),
    })
}

// ---------------------------------------------------------------------------
// Rational helpers
// ---------------------------------------------------------------------------

/// Build a canonical rational from an arbitrary numerator and non-zero
/// denominator.
fn make_ratio(n: BigInt, d: BigInt) -> Num {
    assert!(!d.is_zero(), "ratio with a zero denominator");
    let g = n.gcd(&d);
    let (mut n, mut d) = if g.is_one() { (n, d) } else { (n / &g, d / &g) };
    if d.is_negative() {
        n = -n;
        d = -d;
    }
    if d.is_one() { Num::from_bigint(n) } else { Num::Ratio(Box::new(Ratio::new_raw(n, d))) }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoundMode {
    Floor,
    Ceiling,
    Truncate,
    Round,
}

/// Round the exact quotient `n / d` (d non-zero) to an integer.
fn round_quotient(n: &BigInt, d: &BigInt, mode: RoundMode) -> BigInt {
    let (q, r) = n.div_rem(d);
    if r.is_zero() {
        return q;
    }
    // The exact quotient is not an integer; q is rounded toward zero.
    let positive = n.is_negative() == d.is_negative();
    match mode {
        RoundMode::Truncate => q,
        RoundMode::Floor => {
            if positive {
                q
            } else {
                q - 1
            }
        }
        RoundMode::Ceiling => {
            if positive {
                q + 1
            } else {
                q
            }
        }
        RoundMode::Round => {
            let twice = r.magnitude() << 1u32;
            let away = match twice.cmp(d.magnitude()) {
                Ordering::Greater => true,
                Ordering::Equal => q.is_odd(),
                Ordering::Less => false,
            };
            if !away {
                q
            } else if positive {
                q + 1
            } else {
                q - 1
            }
        }
    }
}

/// The fixnum/fixnum case of the rounding functions.
#[inline]
fn fix_round_div(a: i64, b: i64, mode: RoundMode) -> (i64, i64) {
    // Fixnums are 63-bit, so none of this can overflow an i64.
    let mut q = a / b;
    let mut r = a % b;
    if r != 0 {
        let same_sign = (a < 0) == (b < 0);
        match mode {
            RoundMode::Truncate => {}
            RoundMode::Floor => {
                if !same_sign {
                    q -= 1;
                    r += b;
                }
            }
            RoundMode::Ceiling => {
                if same_sign {
                    q += 1;
                    r -= b;
                }
            }
            RoundMode::Round => {
                let twice = r.unsigned_abs() << 1;
                let limit = b.unsigned_abs();
                if twice > limit || (twice == limit && q & 1 == 1) {
                    if same_sign {
                        q += 1;
                        r -= b;
                    } else {
                        q -= 1;
                        r += b;
                    }
                }
            }
        }
    }
    (q, r)
}

/// Rounding division of two rationals, exactly.
fn rational_round_div(x: &Num, y: &Num, mode: RoundMode) -> NumResult<(Num, Num)> {
    if let (Num::Fix(a), Num::Fix(b)) = (x, y) {
        if *b == 0 {
            return Err(NumError::DivisionByZero);
        }
        let (q, r) = fix_round_div(*a, *b, mode);
        return Ok((Num::from_i64(q), Num::Fix(r)));
    }
    if y.is_zero() {
        return Err(NumError::DivisionByZero);
    }
    match (x.integer_cow(), y.integer_cow()) {
        (Some(a), Some(b)) => {
            let q = round_quotient(&a, &b, mode);
            let r = &*a - &q * &*b;
            Ok((Num::from_bigint(q), Num::from_bigint(r)))
        }
        _ => {
            let (xn, xd) = x.rational_parts();
            let (yn, yd) = y.rational_parts();
            // x / y = (xn * yd) / (xd * yn)
            let q = round_quotient(&(&*xn * &*yd), &(&*xd * &*yn), mode);
            // x - q * y = (xn * yd - q * yn * xd) / (xd * yd)
            let rn = &*xn * &*yd - &q * &*yn * &*xd;
            let rd = &*xd * &*yd;
            Ok((Num::from_bigint(q), make_ratio(rn, rd)))
        }
    }
}

/// Rounding division of two floats, the way SBCL's compiler open-codes it
/// (`float-tran.lisp`): the quotient is computed in floating point and then
/// rounded, the remainder is `x - y * quotient` in floating point.
fn float_round_div<T: Flt>(x: T, f: T, mode: RoundMode) -> NumResult<(Num, Num)> {
    let div = t_div(x, f)?;
    if div.nan() {
        // SBCL's range test on the quotient traps on a NaN.
        return Err(invalid_error());
    }
    if div >= T::MIN_FIX && div <= T::MAX_FIX {
        match mode {
            RoundMode::Floor | RoundMode::Ceiling => {
                let quot = if mode == RoundMode::Floor { div.fl_floor() } else { div.fl_ceil() };
                // Adding zero turns -0.0 into 0.0, as SBCL does.
                let rem = t_sub(x, t_mul(f, quot + T::ZERO)?)?;
                Ok((Num::from_i64(quot.as_i64()), rem.wrap()))
            }
            RoundMode::Truncate | RoundMode::Round => {
                let r = if mode == RoundMode::Truncate {
                    div.fl_trunc().as_i64()
                } else {
                    div.fl_round_even().as_i64()
                };
                let rem = t_sub(x, t_mul(f, T::of_i64(r))?)?;
                Ok((Num::from_i64(r), rem.wrap()))
            }
        }
    } else {
        // Outside the fixnum range the quotient is already an integer.  This
        // is SBCL's `unary-truncate-*-to-bignum-div`, which checks for a zero
        // divisor itself (reached with an infinite dividend).
        if f == T::ZERO {
            return Err(NumError::DivisionByZero);
        }
        let big = integral_float_to_bigint(div.widen()).ok_or_else(invalid_error)?;
        let rem = t_sub(x, t_mul(div, f)?)?;
        Ok((Num::from_bigint(big), rem.wrap()))
    }
}

/// A pair of operands after float contagion.
enum Operands<'a> {
    Rational(&'a Num, &'a Num),
    Single(f32, f32),
    Double(f64, f64),
}

/// Apply CL's contagion rules to a pair of operands.  A rational that is too
/// large for the float format becomes an infinity.
#[inline]
fn contagion<'a>(a: &'a Num, b: &'a Num) -> Operands<'a> {
    match (a, b) {
        (Num::Single(x), Num::Single(y)) => Operands::Single(*x, *y),
        (Num::Double(x), Num::Double(y)) => Operands::Double(*x, *y),
        (Num::Single(x), Num::Double(y)) => Operands::Double(*x as f64, *y),
        (Num::Double(x), Num::Single(y)) => Operands::Double(*x, *y as f64),
        (Num::Single(x), r) => Operands::Single(*x, r.to_f32()),
        (r, Num::Single(y)) => Operands::Single(r.to_f32(), *y),
        (Num::Double(x), r) => Operands::Double(*x, r.to_f64()),
        (r, Num::Double(y)) => Operands::Double(r.to_f64(), *y),
        _ => Operands::Rational(a, b),
    }
}

/// Like [`contagion`], but a rational too large for the float format is the
/// floating-point overflow trap, as in SBCL.
fn contagion_checked<'a>(a: &'a Num, b: &'a Num) -> NumResult<Operands<'a>> {
    let ops = contagion(a, b);
    match ops {
        Operands::Single(x, y) => {
            if (x.is_infinite() && a.is_rational()) || (y.is_infinite() && b.is_rational()) {
                return Err(overflow_error());
            }
        }
        Operands::Double(x, y) => {
            if (x.is_infinite() && a.is_rational()) || (y.is_infinite() && b.is_rational()) {
                return Err(overflow_error());
            }
        }
        Operands::Rational(..) => {}
    }
    Ok(ops)
}

// ---------------------------------------------------------------------------
// The numeric tower
// ---------------------------------------------------------------------------

impl Num {
    // ----- constructors ----------------------------------------------------

    /// An integer from an `i64` (a fixnum when it fits, else a bignum).
    #[inline]
    pub fn from_i64(n: i64) -> Num {
        if (MOST_NEGATIVE_FIXNUM..=MOST_POSITIVE_FIXNUM).contains(&n) {
            Num::Fix(n)
        } else {
            Num::Big(Box::new(BigInt::from(n)))
        }
    }

    /// An integer from an `i128`.
    #[inline]
    pub fn from_i128(n: i128) -> Num {
        if (MOST_NEGATIVE_FIXNUM as i128..=MOST_POSITIVE_FIXNUM as i128).contains(&n) {
            Num::Fix(n as i64)
        } else {
            Num::Big(Box::new(BigInt::from(n)))
        }
    }

    /// An integer from a `u64`.
    #[inline]
    pub fn from_u64(n: u64) -> Num {
        if n <= MOST_POSITIVE_FIXNUM as u64 { Num::Fix(n as i64) } else { Num::Big(Box::new(BigInt::from(n))) }
    }

    /// An integer from a `BigInt` (a fixnum when it fits).
    pub fn from_bigint(n: BigInt) -> Num {
        match n.to_i64() {
            Some(v) if (MOST_NEGATIVE_FIXNUM..=MOST_POSITIVE_FIXNUM).contains(&v) => Num::Fix(v),
            _ => Num::Big(Box::new(n)),
        }
    }

    /// A rational from a `BigRational`; the result is an integer when the
    /// reduced denominator is 1.  Panics if the denominator is zero.
    pub fn from_ratio(r: BigRational) -> Num {
        let (n, d) = r.into_raw();
        make_ratio(n, d)
    }

    // ----- internal accessors ----------------------------------------------

    /// The value of an integer as a `BigInt`.
    fn integer_cow(&self) -> Option<Cow<'_, BigInt>> {
        match self {
            Num::Fix(n) => Some(Cow::Owned(BigInt::from(*n))),
            Num::Big(b) => Some(Cow::Borrowed(&**b)),
            _ => None,
        }
    }

    /// Numerator and denominator of a rational (panics for floats).
    fn rational_parts(&self) -> (Cow<'_, BigInt>, Cow<'_, BigInt>) {
        match self {
            Num::Fix(n) => (Cow::Owned(BigInt::from(*n)), Cow::Owned(BigInt::one())),
            Num::Big(b) => (Cow::Borrowed(&**b), Cow::Owned(BigInt::one())),
            Num::Ratio(r) => (Cow::Borrowed(r.numer()), Cow::Borrowed(r.denom())),
            _ => unreachable!("rational_parts called with a float"),
        }
    }

    /// The nearest single (round to nearest even), i.e. `(coerce x
    /// 'single-float)`; infinite when the value is too large.
    pub fn to_f32(&self) -> f32 {
        match self {
            Num::Fix(n) => *n as f32,
            Num::Big(b) => ratio_to_f32(b, &BigInt::one()),
            Num::Ratio(r) => ratio_to_f32(r.numer(), r.denom()),
            Num::Single(x) => *x,
            Num::Double(x) => *x as f32,
        }
    }

    /// `(coerce x 'double-float)` with SBCL's overflow trap.
    fn to_f64_checked(&self) -> NumResult<f64> {
        let x = self.to_f64();
        if x.is_infinite() && self.is_rational() { Err(overflow_error()) } else { Ok(x) }
    }

    /// `(coerce x 'single-float)` with SBCL's overflow trap.
    fn to_f32_checked(&self) -> NumResult<f32> {
        match self {
            Num::Double(x) => narrow_checked(*x),
            _ => {
                let x = self.to_f32();
                if x.is_infinite() && self.is_rational() { Err(overflow_error()) } else { Ok(x) }
            }
        }
    }

    // ----- arithmetic ------------------------------------------------------

    /// CL `+`.
    #[inline]
    pub fn add(&self, o: &Num) -> Num {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Num::from_i64(a + b);
        }
        self.add_slow(o)
    }

    fn add_slow(&self, o: &Num) -> Num {
        match contagion(self, o) {
            Operands::Single(x, y) => Num::Single(x + y),
            Operands::Double(x, y) => Num::Double(x + y),
            Operands::Rational(a, b) => match (a.integer_cow(), b.integer_cow()) {
                (Some(x), Some(y)) => Num::from_bigint(&*x + &*y),
                _ => {
                    let (an, ad) = a.rational_parts();
                    let (bn, bd) = b.rational_parts();
                    make_ratio(&*an * &*bd + &*bn * &*ad, &*ad * &*bd)
                }
            },
        }
    }

    /// CL `-` with two arguments.
    #[inline]
    pub fn sub(&self, o: &Num) -> Num {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Num::from_i64(a - b);
        }
        self.sub_slow(o)
    }

    fn sub_slow(&self, o: &Num) -> Num {
        match contagion(self, o) {
            Operands::Single(x, y) => Num::Single(x - y),
            Operands::Double(x, y) => Num::Double(x - y),
            Operands::Rational(a, b) => match (a.integer_cow(), b.integer_cow()) {
                (Some(x), Some(y)) => Num::from_bigint(&*x - &*y),
                _ => {
                    let (an, ad) = a.rational_parts();
                    let (bn, bd) = b.rational_parts();
                    make_ratio(&*an * &*bd - &*bn * &*ad, &*ad * &*bd)
                }
            },
        }
    }

    /// CL `*`.
    #[inline]
    pub fn mul(&self, o: &Num) -> Num {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return match a.checked_mul(*b) {
                Some(p) => Num::from_i64(p),
                None => Num::from_i128(*a as i128 * *b as i128),
            };
        }
        self.mul_slow(o)
    }

    fn mul_slow(&self, o: &Num) -> Num {
        match contagion(self, o) {
            Operands::Single(x, y) => Num::Single(x * y),
            Operands::Double(x, y) => Num::Double(x * y),
            Operands::Rational(a, b) => match (a.integer_cow(), b.integer_cow()) {
                (Some(x), Some(y)) => Num::from_bigint(&*x * &*y),
                _ => {
                    let (an, ad) = a.rational_parts();
                    let (bn, bd) = b.rational_parts();
                    make_ratio(&*an * &*bn, &*ad * &*bd)
                }
            },
        }
    }

    /// CL `+` with SBCL's float traps: where [`Num::add`] returns an
    /// infinity or a NaN that SBCL would not have produced, this returns the
    /// error SBCL signals instead (see the module documentation).
    #[inline]
    pub fn try_add(&self, o: &Num) -> NumResult<Num> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Ok(Num::from_i64(a + b));
        }
        match contagion_checked(self, o)? {
            Operands::Single(x, y) => Ok(Num::Single(t_add(x, y)?)),
            Operands::Double(x, y) => Ok(Num::Double(t_add(x, y)?)),
            Operands::Rational(..) => Ok(self.add_slow(o)),
        }
    }

    /// CL `-` with SBCL's float traps (see [`Num::try_add`]).
    #[inline]
    pub fn try_sub(&self, o: &Num) -> NumResult<Num> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Ok(Num::from_i64(a - b));
        }
        match contagion_checked(self, o)? {
            Operands::Single(x, y) => Ok(Num::Single(t_sub(x, y)?)),
            Operands::Double(x, y) => Ok(Num::Double(t_sub(x, y)?)),
            Operands::Rational(..) => Ok(self.sub_slow(o)),
        }
    }

    /// CL `*` with SBCL's float traps (see [`Num::try_add`]).
    #[inline]
    pub fn try_mul(&self, o: &Num) -> NumResult<Num> {
        if let (Num::Fix(_), Num::Fix(_)) = (self, o) {
            return Ok(self.mul(o));
        }
        match contagion_checked(self, o)? {
            Operands::Single(x, y) => Ok(Num::Single(t_mul(x, y)?)),
            Operands::Double(x, y) => Ok(Num::Double(t_mul(x, y)?)),
            Operands::Rational(..) => Ok(self.mul_slow(o)),
        }
    }

    /// CL `/` with two arguments: `(/ 3 6)` is `1/2`, `(/ 6 3)` is `2`.
    /// Division by zero is an error for rationals and (SBCL traps) for floats.
    pub fn div(&self, o: &Num) -> NumResult<Num> {
        match contagion_checked(self, o)? {
            Operands::Single(x, y) => Ok(Num::Single(t_div(x, y)?)),
            Operands::Double(x, y) => Ok(Num::Double(t_div(x, y)?)),
            Operands::Rational(a, b) => {
                if let (Num::Fix(x), Num::Fix(y)) = (a, b) {
                    if *y == 0 {
                        return Err(NumError::DivisionByZero);
                    }
                    if x % y == 0 {
                        return Ok(Num::from_i64(x / y));
                    }
                } else if b.is_zero() {
                    return Err(NumError::DivisionByZero);
                }
                let (an, ad) = a.rational_parts();
                let (bn, bd) = b.rational_parts();
                Ok(make_ratio(&*an * &*bd, &*ad * &*bn))
            }
        }
    }

    /// CL `-` with one argument.
    #[inline]
    pub fn neg(&self) -> Num {
        match self {
            Num::Fix(n) => Num::from_i64(-*n),
            Num::Big(b) => Num::from_bigint(-&**b),
            Num::Ratio(r) => Num::Ratio(Box::new(Ratio::new_raw(-r.numer(), r.denom().clone()))),
            Num::Single(x) => Num::Single(-*x),
            Num::Double(x) => Num::Double(-*x),
        }
    }

    /// CL `abs`.
    #[inline]
    pub fn abs(&self) -> Num {
        match self {
            Num::Fix(n) => Num::from_i64(n.abs()),
            Num::Big(b) => {
                if b.is_negative() {
                    Num::from_bigint(-&**b)
                } else {
                    self.clone()
                }
            }
            Num::Ratio(r) => {
                if r.numer().is_negative() {
                    Num::Ratio(Box::new(Ratio::new_raw(-r.numer(), r.denom().clone())))
                } else {
                    self.clone()
                }
            }
            Num::Single(x) => Num::Single(x.abs()),
            Num::Double(x) => Num::Double(x.abs()),
        }
    }

    // ----- comparison ------------------------------------------------------

    /// Exact numeric comparison, like SBCL's: a float is compared with a
    /// rational by its exact rational value.  `None` only if a NaN is involved.
    #[inline]
    pub fn num_cmp(&self, o: &Num) -> Option<Ordering> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Some(a.cmp(b));
        }
        self.num_cmp_slow(o)
    }

    fn num_cmp_slow(&self, o: &Num) -> Option<Ordering> {
        match (self, o) {
            (Num::Single(x), Num::Single(y)) => x.partial_cmp(y),
            (Num::Double(x), Num::Double(y)) => x.partial_cmp(y),
            (Num::Single(x), Num::Double(y)) => (*x as f64).partial_cmp(y),
            (Num::Double(x), Num::Single(y)) => x.partial_cmp(&(*y as f64)),
            (Num::Single(x), r) => cmp_rational_f64(r, *x as f64).map(Ordering::reverse),
            (Num::Double(x), r) => cmp_rational_f64(r, *x).map(Ordering::reverse),
            (r, Num::Single(y)) => cmp_rational_f64(r, *y as f64),
            (r, Num::Double(y)) => cmp_rational_f64(r, *y),
            (Num::Fix(a), Num::Fix(b)) => Some(a.cmp(b)),
            (Num::Fix(_), Num::Big(b)) => Some(if b.is_negative() { Ordering::Greater } else { Ordering::Less }),
            (Num::Big(a), Num::Fix(_)) => Some(if a.is_negative() { Ordering::Less } else { Ordering::Greater }),
            (Num::Big(a), Num::Big(b)) => Some(a.cmp(b)),
            _ => {
                let (an, ad) = self.rational_parts();
                let (bn, bd) = o.rational_parts();
                Some((&*an * &*bd).cmp(&(&*bn * &*ad)))
            }
        }
    }

    /// CL `=`.
    #[inline]
    pub fn num_eq(&self, o: &Num) -> bool {
        self.num_cmp(o) == Some(Ordering::Equal)
    }

    /// CL `eql`: same type and same value.  `(eql 1 1.0)` and
    /// `(eql 0.0 -0.0)` are false; floats are compared by representation.
    #[inline]
    pub fn eql(&self, o: &Num) -> bool {
        match (self, o) {
            (Num::Fix(a), Num::Fix(b)) => a == b,
            (Num::Big(a), Num::Big(b)) => a == b,
            (Num::Ratio(a), Num::Ratio(b)) => a.numer() == b.numer() && a.denom() == b.denom(),
            (Num::Single(a), Num::Single(b)) => a.to_bits() == b.to_bits(),
            (Num::Double(a), Num::Double(b)) => a.to_bits() == b.to_bits(),
            _ => false,
        }
    }

    /// CL `<`.
    #[inline]
    pub fn lt(&self, o: &Num) -> bool {
        self.num_cmp(o) == Some(Ordering::Less)
    }

    /// CL `<=`.
    #[inline]
    pub fn le(&self, o: &Num) -> bool {
        matches!(self.num_cmp(o), Some(Ordering::Less | Ordering::Equal))
    }

    /// CL `>`.
    #[inline]
    pub fn gt(&self, o: &Num) -> bool {
        self.num_cmp(o) == Some(Ordering::Greater)
    }

    /// CL `>=`.
    #[inline]
    pub fn ge(&self, o: &Num) -> bool {
        matches!(self.num_cmp(o), Some(Ordering::Greater | Ordering::Equal))
    }

    /// CL `max` as SBCL implements it: no contagion, and of two equal
    /// arguments the first is returned (`(max 1 1.0)` is `1`,
    /// `(max 1 2.0)` is `2.0`, `(max 3 2.0)` is `3`).
    #[inline]
    pub fn max(&self, o: &Num) -> Num {
        if o.gt(self) { o.clone() } else { self.clone() }
    }

    /// CL `min` as SBCL implements it (see [`Num::max`]).
    #[inline]
    pub fn min(&self, o: &Num) -> Num {
        if o.lt(self) { o.clone() } else { self.clone() }
    }

    // ----- rounding division -----------------------------------------------

    fn round_div(&self, divisor: &Num, mode: RoundMode) -> NumResult<(Num, Num)> {
        match contagion_checked(self, divisor)? {
            Operands::Rational(x, y) => rational_round_div(x, y, mode),
            Operands::Single(x, y) => float_round_div(x, y, mode),
            Operands::Double(x, y) => float_round_div(x, y, mode),
        }
    }

    /// CL `floor`: both values, `(quotient, remainder)`.
    #[inline]
    pub fn floor(&self, divisor: &Num) -> NumResult<(Num, Num)> {
        self.round_div(divisor, RoundMode::Floor)
    }

    /// CL `ceiling`: both values.
    #[inline]
    pub fn ceiling(&self, divisor: &Num) -> NumResult<(Num, Num)> {
        self.round_div(divisor, RoundMode::Ceiling)
    }

    /// CL `truncate`: both values.
    #[inline]
    pub fn truncate(&self, divisor: &Num) -> NumResult<(Num, Num)> {
        self.round_div(divisor, RoundMode::Truncate)
    }

    /// CL `round` (round half to even): both values.
    #[inline]
    pub fn round(&self, divisor: &Num) -> NumResult<(Num, Num)> {
        self.round_div(divisor, RoundMode::Round)
    }

    /// CL `mod`: the second value of `floor`.
    #[inline]
    pub fn modulo(&self, d: &Num) -> NumResult<Num> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, d) {
            if *b == 0 {
                return Err(NumError::DivisionByZero);
            }
            return Ok(Num::Fix(fix_round_div(*a, *b, RoundMode::Floor).1));
        }
        Ok(self.round_div(d, RoundMode::Floor)?.1)
    }

    /// CL `rem`: the second value of `truncate`.
    #[inline]
    pub fn rem(&self, d: &Num) -> NumResult<Num> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, d) {
            if *b == 0 {
                return Err(NumError::DivisionByZero);
            }
            return Ok(Num::Fix(a % b));
        }
        Ok(self.round_div(d, RoundMode::Truncate)?.1)
    }

    // ----- powers and logarithms -------------------------------------------

    /// CL `expt`.  Exact for a rational base and an integer power (negative
    /// powers give ratios); otherwise SBCL's dispatch onto libm's `pow`.
    pub fn expt(&self, power: &Num) -> NumResult<Num> {
        match (self, power) {
            (Num::Fix(_) | Num::Big(_) | Num::Ratio(_), Num::Fix(_) | Num::Big(_)) => intexp(self, power),
            (Num::Single(x), Num::Fix(_) | Num::Big(_)) => {
                let y = power.to_f64_checked()?;
                Ok(Num::Single(narrow_checked(pow_checked(*x as f64, y)?)?))
            }
            (Num::Double(x), Num::Fix(_) | Num::Big(_)) => {
                let y = power.to_f64_checked()?;
                Ok(Num::Double(pow_checked(*x, y)?))
            }
            (Num::Double(_), Num::Ratio(_)) => self.real_expt(power, true),
            (Num::Fix(_) | Num::Big(_) | Num::Ratio(_) | Num::Single(_), Num::Ratio(_) | Num::Single(_)) => {
                self.real_expt(power, false)
            }
            (_, Num::Double(_)) => self.real_expt(power, true),
            (Num::Double(_), Num::Single(_)) => self.real_expt(power, true),
        }
    }

    /// SBCL's `real-expt`: both arguments are coerced to double.
    fn real_expt(&self, power: &Num, double: bool) -> NumResult<Num> {
        let x = self.to_f64_checked()?;
        let y = power.to_f64_checked()?;
        if x.is_nan() {
            // SBCL's (>= x 0) traps on a NaN.
            return Err(invalid_error());
        }
        if x >= 0.0 || x == f64::NEG_INFINITY || y.trunc() == y {
            let r = pow_checked(x, y)?;
            if double { Ok(Num::Double(r)) } else { Ok(Num::Single(narrow_checked(r)?)) }
        } else {
            // The result is complex.  SBCL computes its two parts, and that
            // computation can still trap.
            let y_pi = y * std::f64::consts::PI;
            let pow = pow_checked(-x, y)?;
            let re = pow * libm_cos(y_pi);
            let im = pow * libm_sin(y_pi);
            if !double {
                narrow_checked(re)?;
                narrow_checked(im)?;
            }
            Err(complex_error("expt", &[self, power]))
        }
    }

    /// CL `sqrt`; an error for negative arguments.
    pub fn sqrt(&self) -> NumResult<Num> {
        match self {
            Num::Single(x) => {
                if *x < 0.0 {
                    Err(complex_error("sqrt", &[self]))
                } else {
                    Ok(Num::Single(x.sqrt()))
                }
            }
            Num::Double(x) => {
                if *x < 0.0 {
                    Err(complex_error("sqrt", &[self]))
                } else {
                    Ok(Num::Double(x.sqrt()))
                }
            }
            _ => {
                // SBCL goes through double precision for rationals.
                let x = self.to_f64_checked()?;
                if self.is_minus() {
                    // The imaginary part of the complex result can overflow.
                    narrow_checked((-x).sqrt())?;
                    return Err(complex_error("sqrt", &[self]));
                }
                Ok(Num::Single(narrow_checked(x.sqrt())?))
            }
        }
    }

    /// CL `exp`.
    pub fn exp(&self) -> Num {
        match self {
            Num::Double(x) => Num::Double(libm_exp(*x)),
            _ => Num::Single(libm_exp(self.to_f32() as f64) as f32),
        }
    }

    /// CL `exp` with SBCL's float traps (see [`Num::try_add`]).
    pub fn try_exp(&self) -> NumResult<Num> {
        self.unary_checked(libm_exp)
    }

    /// SBCL's `handle-reals` with its traps: a rational is coerced to
    /// single-float first, a single-float goes through double precision.
    fn unary_checked(&self, f: fn(f64) -> f64) -> NumResult<Num> {
        let checked = |x: f64| {
            let r = f(x);
            if r.is_nan() && !x.is_nan() {
                Err(invalid_error())
            } else if r.is_infinite() && x.is_finite() {
                Err(overflow_error())
            } else {
                Ok(r)
            }
        };
        match self {
            Num::Double(x) => Ok(Num::Double(checked(*x)?)),
            _ => Ok(Num::Single(narrow_checked(checked(self.to_f32_checked()? as f64)?)?)),
        }
    }

    /// CL `log` with one argument (natural logarithm); an error for negative
    /// arguments and (SBCL traps) for zero.
    pub fn ln(&self) -> NumResult<Num> {
        // SBCL: (let ((log2e 1.4426950408889634d0)) ...)
        const LOG2E: f64 = 1.4426950408889634;
        match self {
            Num::Fix(_) | Num::Big(_) => {
                if self.is_minus() {
                    return Err(complex_error("log", &[self]));
                }
                Ok(Num::Single(narrow_checked(log2_nonnegative_rational(self)? / LOG2E)?))
            }
            Num::Ratio(r) => {
                if self.is_minus() {
                    return Err(complex_error("log", &[self]));
                }
                let n = r.numer();
                let d = r.denom();
                let diff = n.bits() as i64 - d.bits() as i64;
                // (<= 3/4 number 5/4)
                let near_one = (-1..=1).contains(&diff) && {
                    let n4 = n << 2u32;
                    n4 >= d * 3 && n4 <= d * 5
                };
                if near_one {
                    let x = ratio_to_f64(&(n - d), d);
                    Ok(Num::Single(narrow_checked(libm_log1p(x))?))
                } else {
                    let ln = log2_nonnegative_rational(&Num::from_bigint(n.clone()))?;
                    let ld = log2_nonnegative_rational(&Num::from_bigint(d.clone()))?;
                    Ok(Num::Single(narrow_checked((ln - ld) / LOG2E)?))
                }
            }
            Num::Single(x) => {
                if *x < 0.0 {
                    Err(complex_error("log", &[self]))
                } else {
                    Ok(Num::Single(narrow_checked(log_checked(*x as f64)?)?))
                }
            }
            Num::Double(x) => {
                if *x < 0.0 {
                    Err(complex_error("log", &[self]))
                } else {
                    Ok(Num::Double(log_checked(*x)?))
                }
            }
        }
    }

    /// CL `log` with two arguments, `(log self base)`, following the case
    /// analysis of SBCL's `log` in `irrat.lisp`.
    pub fn log(&self, base: &Num) -> NumResult<Num> {
        if base.is_zero() {
            // ANSI says log with base zero returns zero.
            return Ok(if matches!(self, Num::Double(_)) || matches!(base, Num::Double(_)) {
                Num::Double(0.0)
            } else {
                Num::Single(0.0)
            });
        }
        match (self, base) {
            (Num::Single(x), Num::Single(y)) => {
                // (/ (log number) (log base)) in single precision.
                let q = cx_div(log_single(*x)?, log_single(*y)?)?;
                self.finish_log(q, base, Num::Single)
            }
            (Num::Single(_) | Num::Double(_), Num::Single(_) | Num::Double(_)) => {
                // At least one double: both logarithms in double precision.
                let q = cx_div(log_double(self.to_f64())?, log_double(base.to_f64())?)?;
                self.finish_log(q, base, Num::Double)
            }
            (Num::Single(_) | Num::Double(_), _) => {
                let q = cx_div(log2_double(self.to_f64())?, log2_rational(base)?)?;
                self.finish_log2(q, base, matches!(self, Num::Double(_)))
            }
            (_, Num::Single(_) | Num::Double(_)) => {
                let q = cx_div(log2_rational(self)?, log2_double(base.to_f64())?)?;
                self.finish_log2(q, base, matches!(base, Num::Double(_)))
            }
            _ => {
                if !self.is_minus() && !base.is_minus() {
                    let a = log2_nonnegative_rational(self)?;
                    let b = log2_nonnegative_rational(base)?;
                    Ok(Num::Single(narrow_checked(t_div(a, b)?)?))
                } else {
                    let q = cx_div(log2_rational(self)?, log2_rational(base)?)?;
                    self.finish_log2(q, base, false)
                }
            }
        }
    }

    /// The result of `(log self base)` from the quotient of two logarithms.
    fn finish_log<T: Flt>(&self, q: Cx<T>, base: &Num, wrap: fn(T) -> Num) -> NumResult<Num> {
        match q {
            Cx::Real(r) => Ok(wrap(r)),
            Cx::Complex(..) => Err(complex_error("log", &[self, base])),
        }
    }

    /// The result of `(log self base)` from a quotient of base-2 logarithms
    /// computed in double precision, to be coerced to the result type.
    fn finish_log2(&self, q: Cx<f64>, base: &Num, double: bool) -> NumResult<Num> {
        match q {
            Cx::Real(r) => {
                if double {
                    Ok(Num::Double(r))
                } else {
                    Ok(Num::Single(narrow_checked(r)?))
                }
            }
            Cx::Complex(re, im) => {
                if !double {
                    // Coercing the complex result to single precision can trap.
                    narrow_checked(re)?;
                    narrow_checked(im)?;
                }
                Err(complex_error("log", &[self, base]))
            }
        }
    }

    // ----- trigonometry ----------------------------------------------------

    /// CL `sin`.
    pub fn sin(&self) -> Num {
        match self {
            Num::Double(x) => Num::Double(libm_sin(*x)),
            _ => Num::Single(libm_sin(self.to_f32() as f64) as f32),
        }
    }

    /// CL `cos`.
    pub fn cos(&self) -> Num {
        match self {
            Num::Double(x) => Num::Double(libm_cos(*x)),
            _ => Num::Single(libm_cos(self.to_f32() as f64) as f32),
        }
    }

    /// CL `tan`.
    pub fn tan(&self) -> Num {
        match self {
            Num::Double(x) => Num::Double(libm_tan(*x)),
            _ => Num::Single(libm_tan(self.to_f32() as f64) as f32),
        }
    }

    /// CL `atan` with one argument.
    pub fn atan(&self) -> Num {
        match self {
            Num::Double(x) => Num::Double(libm_atan(*x)),
            _ => Num::Single(libm_atan(self.to_f32() as f64) as f32),
        }
    }

    /// CL `sin` with SBCL's float traps (see [`Num::try_add`]).
    pub fn try_sin(&self) -> NumResult<Num> {
        self.unary_checked(libm_sin)
    }

    /// CL `cos` with SBCL's float traps (see [`Num::try_add`]).
    pub fn try_cos(&self) -> NumResult<Num> {
        self.unary_checked(libm_cos)
    }

    /// CL `tan` with SBCL's float traps (see [`Num::try_add`]).
    pub fn try_tan(&self) -> NumResult<Num> {
        self.unary_checked(libm_tan)
    }

    /// CL `atan` with SBCL's float traps (see [`Num::try_add`]).
    pub fn try_atan(&self) -> NumResult<Num> {
        self.unary_checked(libm_atan)
    }

    // ----- integer functions -----------------------------------------------

    /// CL `isqrt`; the argument must be a non-negative integer.
    pub fn isqrt(&self) -> NumResult<Num> {
        match self {
            Num::Fix(n) if *n >= 0 => Ok(Num::Fix((*n as u64).isqrt() as i64)),
            Num::Big(b) if b.is_positive() => Ok(Num::from_bigint(b.sqrt())),
            _ => Err(type_error(self, "UNSIGNED-BYTE")),
        }
    }

    /// CL `gcd` of two integers.
    pub fn gcd(&self, o: &Num) -> NumResult<Num> {
        match (self, o) {
            (Num::Fix(a), Num::Fix(b)) => Ok(Num::from_u64(a.unsigned_abs().gcd(&b.unsigned_abs()))),
            _ => match (self.integer_cow(), o.integer_cow()) {
                (Some(a), Some(b)) => Ok(Num::from_bigint(a.gcd(&b))),
                (None, _) => Err(type_error(self, "INTEGER")),
                (_, None) => Err(type_error(o, "INTEGER")),
            },
        }
    }

    /// CL `lcm` of two integers.
    pub fn lcm(&self, o: &Num) -> NumResult<Num> {
        match (self.integer_cow(), o.integer_cow()) {
            (Some(a), Some(b)) => {
                if a.is_zero() || b.is_zero() {
                    Ok(Num::Fix(0))
                } else {
                    Ok(Num::from_bigint(a.lcm(&b)))
                }
            }
            (None, _) => Err(type_error(self, "INTEGER")),
            (_, None) => Err(type_error(o, "INTEGER")),
        }
    }

    /// CL `ash`: shift left by `count` bits, or right (flooring) when
    /// `count` is negative.
    pub fn ash(&self, count: i64) -> NumResult<Num> {
        match self {
            Num::Fix(n) => {
                if count <= 0 {
                    let c = count.unsigned_abs();
                    Ok(Num::Fix(if c >= 63 { *n >> 63 } else { *n >> c }))
                } else if *n == 0 {
                    Ok(Num::Fix(0))
                } else if count < 64 {
                    Ok(Num::from_i128((*n as i128) << count))
                } else if count as u64 >= MAX_INTEGER_BITS {
                    Err(too_large_error("can't represent result of left shift"))
                } else {
                    Ok(Num::from_bigint(BigInt::from(*n) << (count as u64)))
                }
            }
            Num::Big(b) => {
                if count <= 0 {
                    let c = count.unsigned_abs();
                    if c >= b.bits() {
                        Ok(Num::Fix(if b.is_negative() { -1 } else { 0 }))
                    } else {
                        Ok(Num::from_bigint(&**b >> c))
                    }
                } else if (count as u64).saturating_add(b.bits()) > MAX_INTEGER_BITS {
                    Err(too_large_error("can't represent result of left shift"))
                } else {
                    Ok(Num::from_bigint(&**b << (count as u64)))
                }
            }
            _ => Err(type_error(self, "INTEGER")),
        }
    }

    /// CL `logand` of two integers.
    #[inline]
    pub fn logand(&self, o: &Num) -> NumResult<Num> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Ok(Num::Fix(a & b));
        }
        self.bitwise(o, |a, b| a & b)
    }

    /// CL `logior` of two integers.
    #[inline]
    pub fn logior(&self, o: &Num) -> NumResult<Num> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Ok(Num::Fix(a | b));
        }
        self.bitwise(o, |a, b| a | b)
    }

    /// CL `logxor` of two integers.
    #[inline]
    pub fn logxor(&self, o: &Num) -> NumResult<Num> {
        if let (Num::Fix(a), Num::Fix(b)) = (self, o) {
            return Ok(Num::Fix(a ^ b));
        }
        self.bitwise(o, |a, b| a ^ b)
    }

    fn bitwise(&self, o: &Num, op: fn(&BigInt, &BigInt) -> BigInt) -> NumResult<Num> {
        match (self.integer_cow(), o.integer_cow()) {
            (Some(a), Some(b)) => Ok(Num::from_bigint(op(&a, &b))),
            (None, _) => Err(type_error(self, "INTEGER")),
            (_, None) => Err(type_error(o, "INTEGER")),
        }
    }

    /// CL `lognot`.
    pub fn lognot(&self) -> NumResult<Num> {
        match self {
            Num::Fix(n) => Ok(Num::Fix(!*n)),
            Num::Big(b) => Ok(Num::from_bigint(!&**b)),
            _ => Err(type_error(self, "INTEGER")),
        }
    }

    /// CL `integer-length`.
    pub fn integer_length(&self) -> NumResult<u64> {
        match self {
            Num::Fix(n) => {
                let v = if *n < 0 { !*n } else { *n };
                Ok(64 - v.leading_zeros() as u64)
            }
            Num::Big(b) => {
                let bits = b.bits();
                if b.is_negative() && b.magnitude().trailing_zeros() == Some(bits - 1) {
                    // -(2^k) needs one bit less than 2^k.
                    Ok(bits - 1)
                } else {
                    Ok(bits)
                }
            }
            _ => Err(type_error(self, "INTEGER")),
        }
    }

    /// CL `logcount`: the number of 1 bits of a non-negative integer, of 0
    /// bits of a negative one.
    pub fn logcount(&self) -> NumResult<u64> {
        match self {
            Num::Fix(n) => {
                let v = if *n < 0 { !*n } else { *n };
                Ok(v.count_ones() as u64)
            }
            Num::Big(b) => {
                if b.is_negative() {
                    Ok((!&**b).magnitude().count_ones())
                } else {
                    Ok(b.magnitude().count_ones())
                }
            }
            _ => Err(type_error(self, "INTEGER")),
        }
    }

    /// CL `numerator`.
    pub fn numerator(&self) -> NumResult<Num> {
        match self {
            Num::Fix(_) | Num::Big(_) => Ok(self.clone()),
            Num::Ratio(r) => Ok(Num::from_bigint(r.numer().clone())),
            _ => Err(type_error(self, "RATIONAL")),
        }
    }

    /// CL `denominator`.
    pub fn denominator(&self) -> NumResult<Num> {
        match self {
            Num::Fix(_) | Num::Big(_) => Ok(Num::Fix(1)),
            Num::Ratio(r) => Ok(Num::from_bigint(r.denom().clone())),
            _ => Err(type_error(self, "RATIONAL")),
        }
    }

    // ----- conversions -----------------------------------------------------

    /// The nearest double (round to nearest even); infinite when a rational
    /// is too large.
    pub fn to_f64(&self) -> f64 {
        match self {
            Num::Fix(n) => *n as f64,
            Num::Big(b) => ratio_to_f64(b, &BigInt::one()),
            Num::Ratio(r) => ratio_to_f64(r.numer(), r.denom()),
            Num::Single(x) => *x as f64,
            Num::Double(x) => *x,
        }
    }

    /// CL `(float x)`: a rational becomes a single-float, a float (single
    /// *or double*) is returned unchanged.  See [`Num::coerce_single`].
    pub fn to_single(&self) -> Num {
        match self {
            Num::Single(_) | Num::Double(_) => self.clone(),
            _ => Num::Single(self.to_f32()),
        }
    }

    /// CL `(float x 1d0)`, i.e. `(coerce x 'double-float)`.
    pub fn to_double(&self) -> Num {
        Num::Double(self.to_f64())
    }

    /// CL `(coerce x 'single-float)`: always a single-float.
    pub fn coerce_single(&self) -> Num {
        Num::Single(self.to_f32())
    }

    /// CL `(float x)` with SBCL's overflow trap for rationals that are too
    /// large (see [`Num::try_add`]).
    pub fn try_to_single(&self) -> NumResult<Num> {
        match self {
            Num::Single(_) | Num::Double(_) => Ok(self.clone()),
            _ => Ok(Num::Single(self.to_f32_checked()?)),
        }
    }

    /// CL `(float x 1d0)` with SBCL's overflow trap.
    pub fn try_to_double(&self) -> NumResult<Num> {
        Ok(Num::Double(self.to_f64_checked()?))
    }

    /// CL `(coerce x 'single-float)` with SBCL's overflow trap.
    pub fn try_coerce_single(&self) -> NumResult<Num> {
        Ok(Num::Single(self.to_f32_checked()?))
    }

    /// CL `rational`: the exact rational value of a float.
    pub fn rational(&self) -> NumResult<Num> {
        match self {
            Num::Single(x) => f64_to_rational(*x as f64).ok_or_else(invalid_error),
            Num::Double(x) => f64_to_rational(*x).ok_or_else(invalid_error),
            _ => Ok(self.clone()),
        }
    }

    /// `Some` only for fixnums.
    #[inline]
    pub fn to_i64(&self) -> Option<i64> {
        match self {
            Num::Fix(n) => Some(*n),
            _ => None,
        }
    }

    // ----- predicates ------------------------------------------------------

    /// CL `zerop`.
    #[inline]
    pub fn is_zero(&self) -> bool {
        match self {
            Num::Fix(n) => *n == 0,
            Num::Big(_) | Num::Ratio(_) => false,
            Num::Single(x) => *x == 0.0,
            Num::Double(x) => *x == 0.0,
        }
    }

    /// CL `plusp`.
    #[inline]
    pub fn is_plus(&self) -> bool {
        match self {
            Num::Fix(n) => *n > 0,
            Num::Big(b) => b.is_positive(),
            Num::Ratio(r) => r.numer().is_positive(),
            Num::Single(x) => *x > 0.0,
            Num::Double(x) => *x > 0.0,
        }
    }

    /// CL `minusp`.
    #[inline]
    pub fn is_minus(&self) -> bool {
        match self {
            Num::Fix(n) => *n < 0,
            Num::Big(b) => b.is_negative(),
            Num::Ratio(r) => r.numer().is_negative(),
            Num::Single(x) => *x < 0.0,
            Num::Double(x) => *x < 0.0,
        }
    }

    /// CL `integerp`.
    #[inline]
    pub fn is_integer(&self) -> bool {
        matches!(self, Num::Fix(_) | Num::Big(_))
    }

    /// CL `rationalp`.
    #[inline]
    pub fn is_rational(&self) -> bool {
        matches!(self, Num::Fix(_) | Num::Big(_) | Num::Ratio(_))
    }

    /// CL `floatp`.
    #[inline]
    pub fn is_float(&self) -> bool {
        matches!(self, Num::Single(_) | Num::Double(_))
    }

    /// CL `evenp`.
    #[inline]
    pub fn is_even(&self) -> NumResult<bool> {
        match self {
            Num::Fix(n) => Ok(n & 1 == 0),
            Num::Big(b) => Ok(b.is_even()),
            _ => Err(type_error(self, "INTEGER")),
        }
    }

    /// CL `oddp`.
    #[inline]
    pub fn is_odd(&self) -> NumResult<bool> {
        self.is_even().map(|even| !even)
    }

    // ----- printing --------------------------------------------------------

    /// What SBCL's `prin1` prints with `*read-default-float-format*` bound to
    /// `single-float` (and, for infinities, `*package*` being `CL-USER` or any
    /// other package that uses `SB-EXT`).
    pub fn to_lisp_string(&self) -> String {
        match self {
            Num::Fix(n) => n.to_string(),
            Num::Big(b) => b.to_string(),
            Num::Ratio(r) => format!("{}/{}", r.numer(), r.denom()),
            Num::Single(x) => {
                if x.is_nan() {
                    let quiet = x.to_bits() & 0x0040_0000 != 0;
                    format!("#<SINGLE-FLOAT {} NaN>", if quiet { "quiet" } else { "trapping" })
                } else if x.is_infinite() {
                    if *x > 0.0 { "#.SINGLE-FLOAT-POSITIVE-INFINITY" } else { "#.SINGLE-FLOAT-NEGATIVE-INFINITY" }
                        .to_string()
                } else if *x == 0.0 {
                    if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_string()
                } else {
                    layout_float(x.is_sign_negative(), &format!("{:e}", x.abs()), false)
                }
            }
            Num::Double(x) => {
                if x.is_nan() {
                    let quiet = x.to_bits() & 0x0008_0000_0000_0000 != 0;
                    format!("#<DOUBLE-FLOAT {} NaN>", if quiet { "quiet" } else { "trapping" })
                } else if x.is_infinite() {
                    if *x > 0.0 { "#.DOUBLE-FLOAT-POSITIVE-INFINITY" } else { "#.DOUBLE-FLOAT-NEGATIVE-INFINITY" }
                        .to_string()
                } else if *x == 0.0 {
                    if x.is_sign_negative() { "-0.0d0" } else { "0.0d0" }.to_string()
                } else {
                    layout_float(x.is_sign_negative(), &format!("{:e}", x.abs()), true)
                }
            }
        }
    }

    // ----- hashing ---------------------------------------------------------

    /// Feed the number to a hasher, consistently with [`Num::eql`]: numbers
    /// that are `eql` produce the same hash input.
    #[inline]
    pub fn hash_eql<H: Hasher>(&self, h: &mut H) {
        match self {
            Num::Fix(n) => h.write_i64(*n),
            Num::Big(b) => {
                h.write_u8(1);
                b.hash(h);
            }
            Num::Ratio(r) => {
                h.write_u8(2);
                r.numer().hash(h);
                r.denom().hash(h);
            }
            Num::Single(x) => {
                h.write_u8(3);
                h.write_u32(x.to_bits());
            }
            Num::Double(x) => {
                h.write_u8(4);
                h.write_u64(x.to_bits());
            }
        }
    }
}

/// Lay out the shortest round-trip digits of a positive float the way
/// SBCL's `print-float` does.  `sci` is Rust's `{:e}` rendering.
fn layout_float(negative: bool, sci: &str, double: bool) -> String {
    let (mantissa, exponent) = sci.split_once('e').expect("exponent in {:e} output");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    // The value is 0.DIGITS * 10^k.
    let k = exponent.parse::<i32>().expect("decimal exponent") + 1;
    let n = digits.len() as i32;
    let mut out = String::with_capacity(digits.len() + 8);
    if negative {
        out.push('-');
    }
    if -3 < k && k < 8 {
        if k > 0 {
            if n <= k {
                out.push_str(&digits);
                for _ in 0..(k - n) {
                    out.push('0');
                }
                out.push_str(".0");
            } else {
                out.push_str(&digits[..k as usize]);
                out.push('.');
                out.push_str(&digits[k as usize..]);
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-k) {
                out.push('0');
            }
            out.push_str(&digits);
        }
        if double {
            out.push_str("d0");
        }
    } else {
        out.push_str(&digits[..1]);
        out.push('.');
        if n > 1 {
            out.push_str(&digits[1..]);
        } else {
            out.push('0');
        }
        out.push(if double { 'd' } else { 'e' });
        out.push_str(&(k - 1).to_string());
    }
    out
}

// ---------------------------------------------------------------------------
// expt and log helpers
// ---------------------------------------------------------------------------

/// SBCL's `intexp`: a rational base raised to an integer power, exactly.
fn intexp(base: &Num, power: &Num) -> NumResult<Num> {
    let p = match power {
        Num::Fix(p) => *p,
        Num::Big(b) => {
            // Not a fixnum: only trivial bases have a representable result.
            return match base {
                Num::Fix(1) => Ok(Num::Fix(1)),
                Num::Fix(-1) => Ok(Num::Fix(if b.is_even() { 1 } else { -1 })),
                Num::Fix(0) => {
                    if b.is_positive() {
                        Ok(Num::Fix(0))
                    } else {
                        Err(NumError::DivisionByZero)
                    }
                }
                _ => Err(NumError::Domain(format!("Exponent too large to fit into memory: {b}"))),
            };
        }
        _ => unreachable!("intexp called with a non-integer power"),
    };
    if p == 0 {
        return Ok(Num::Fix(1));
    }
    let abs_p = p.unsigned_abs();
    if let Num::Fix(b) = base {
        match *b {
            0 => return if p > 0 { Ok(Num::Fix(0)) } else { Err(NumError::DivisionByZero) },
            1 => return Ok(Num::Fix(1)),
            -1 => return Ok(Num::Fix(if p & 1 == 0 { 1 } else { -1 })),
            _ => {}
        }
        if p > 0 && abs_p <= u32::MAX as u64 {
            if let Some(v) = b.checked_pow(abs_p as u32) {
                return Ok(Num::from_i64(v));
            }
        }
    }
    let (n, d) = base.rational_parts();
    let power_of = |x: &BigInt| -> NumResult<BigInt> {
        if x.is_one() {
            return Ok(BigInt::one());
        }
        // |x| >= 2^(bits-1), so the result has more than (bits-1)*p bits.
        if (x.bits() - 1) as u128 * abs_p as u128 >= MAX_INTEGER_BITS as u128 {
            return Err(too_large_error("result of EXPT"));
        }
        Ok(Pow::pow(x, abs_p))
    };
    let rn = power_of(&n)?;
    let rd = power_of(&d)?;
    Ok(if p > 0 { make_ratio(rn, rd) } else { make_ratio(rd, rn) })
}

/// SBCL's `log2/nonnegative-rational`.
fn log2_nonnegative_rational(x: &Num) -> NumResult<f64> {
    // (typep x 'sb-vm:signed-word)
    match x {
        Num::Fix(n) => return log2_checked(*n as f64),
        Num::Big(b) => {
            if let Some(n) = b.to_i64() {
                return log2_checked(n as f64);
            }
        }
        _ => {}
    }
    let (p, q) = x.rational_parts();
    if let Num::Ratio(_) = x {
        // (< 1/2 x 2)
        if &*p << 1u32 > *q && *p < &*q << 1u32 {
            let xm1 = ratio_to_f64(&(&*p - &*q), &q);
            return Ok(libm_log1p(xm1) / std::f64::consts::LN_2);
        }
    }
    let e = p.bits() as i64 - q.bits() as i64;
    if (-1020..=1020).contains(&e) {
        Ok(libm_log2(ratio_to_f64(&p, &q)))
    } else {
        let f = if e > 0 { ratio_to_f64(&p, &(&*q << (e as u64))) } else { ratio_to_f64(&(&*p << ((-e) as u64)), &q) };
        Ok(e as f64 + libm_log2(f))
    }
}

/// A real or complex float: an intermediate result of the two-argument `log`.
/// Complex results are not representable, but SBCL computes them, and which
/// error it ends up signalling depends on the traps along the way.
#[derive(Clone, Copy)]
enum Cx<T> {
    Real(T),
    Complex(T, T),
}

/// `(/ pi (log 2d0))`: the imaginary part of the base-2 logarithm of a
/// negative number.
const PI_OVER_LN_2: f64 = std::f64::consts::PI / std::f64::consts::LN_2;

/// SBCL's `two-arg-/` on real or complex floats, with its traps.
fn cx_div<T: Flt>(x: Cx<T>, y: Cx<T>) -> NumResult<Cx<T>> {
    match (x, y) {
        (Cx::Real(a), Cx::Real(b)) => Ok(Cx::Real(t_div(a, b)?)),
        (Cx::Complex(rx, ix), Cx::Real(b)) => {
            let re = t_div(rx, b)?;
            let im = t_div(ix, b)?;
            Ok(Cx::Complex(re, im))
        }
        (x, Cx::Complex(ry, iy)) => {
            let (rx, ix) = match x {
                Cx::Real(a) => (a, T::ZERO),
                Cx::Complex(r, i) => (r, i),
            };
            if ry.nan() || iy.nan() {
                // (> (abs ry) (abs iy)) traps on a NaN.
                return Err(invalid_error());
            }
            if ry.fl_abs() > iy.fl_abs() {
                let r = t_div(iy, ry)?;
                let dn = t_add(ry, t_mul(r, iy)?)?;
                let re = t_div(t_add(rx, t_mul(ix, r)?)?, dn)?;
                let im = t_div(t_sub(ix, t_mul(rx, r)?)?, dn)?;
                Ok(Cx::Complex(re, im))
            } else {
                let r = t_div(ry, iy)?;
                let dn = t_add(iy, t_mul(r, ry)?)?;
                let re = t_div(t_add(t_mul(rx, r)?, ix)?, dn)?;
                let im = t_div(t_sub(t_mul(ix, r)?, rx)?, dn)?;
                Ok(Cx::Complex(re, im))
            }
        }
    }
}

/// SBCL's `log2/rational`.
fn log2_rational(x: &Num) -> NumResult<Cx<f64>> {
    if x.is_minus() {
        Ok(Cx::Complex(log2_nonnegative_rational(&x.neg())?, PI_OVER_LN_2))
    } else {
        Ok(Cx::Real(log2_nonnegative_rational(x)?))
    }
}

/// SBCL's `log2/double-float`.
fn log2_double(x: f64) -> NumResult<Cx<f64>> {
    if x.is_nan() {
        // (minusp x) traps on a NaN.
        Err(invalid_error())
    } else if x < 0.0 {
        Ok(Cx::Complex(libm_log2(-x), PI_OVER_LN_2))
    } else {
        Ok(Cx::Real(log2_checked(x)?))
    }
}

/// `(log x)` of a single-float, as used by the two-argument `log`.
fn log_single(x: f32) -> NumResult<Cx<f32>> {
    if x < 0.0 {
        Ok(Cx::Complex(libm_log(-x as f64) as f32, std::f32::consts::PI))
    } else {
        Ok(Cx::Real(narrow_checked(log_checked(x as f64)?)?))
    }
}

/// `(log x)` of a double-float, as used by the two-argument `log`.
fn log_double(x: f64) -> NumResult<Cx<f64>> {
    if x < 0.0 { Ok(Cx::Complex(libm_log(-x), std::f64::consts::PI)) } else { Ok(Cx::Real(log_checked(x)?)) }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

/// The code points of the zero digit of every block of Unicode decimal digits
/// that SBCL 2.6.11's `digit-char-p` recognises (each block has ten digits).
const UNICODE_ZEROS: [u32; 76] = [
    0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66, 0xDE6, 0xE50, 0xED0, 0xF20,
    0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0,
    0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x10D30, 0x10D40, 0x11066, 0x110F0, 0x11136, 0x111D0,
    0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x116D0, 0x116DA, 0x11730, 0x118E0, 0x11950, 0x11BF0, 0x11C50,
    0x11D50, 0x11DA0, 0x11DE0, 0x11F50, 0x16130, 0x16A60, 0x16AC0, 0x16B50, 0x16D70, 0x1CCF0, 0x1D7CE, 0x1D7D8,
    0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1, 0x1E950, 0x1FBF0,
];

/// `digit-char-p` in base 10, as an ASCII digit.  SBCL accepts any Unicode
/// decimal digit in the integer part of a number and in ratios.
#[inline]
fn unicode_digit(c: char) -> Option<u8> {
    if c.is_ascii_digit() {
        return Some(c as u8);
    }
    let code = c as u32;
    if code < UNICODE_ZEROS[0] {
        return None;
    }
    let i = UNICODE_ZEROS.partition_point(|z| *z <= code);
    let d = code - UNICODE_ZEROS[i - 1];
    if d < 10 { Some(b'0' + d as u8) } else { None }
}

#[inline]
fn is_exponent_marker(c: char) -> bool {
    matches!(c, 'e' | 'E' | 'f' | 'F' | 'd' | 'D' | 's' | 'S' | 'l' | 'L' | 'r' | 'R')
}

enum Parsed {
    NotANumber,
    Number(Num),
    /// A float too large for its format: the infinity it rounds to.
    Overflow(Num),
    /// A ratio with a zero denominator.
    ZeroDenominator,
    /// An exact (`R` marker) number too large to build.
    TooLarge,
}

fn parse_decimal(digits: &[u8], negative: bool) -> Num {
    if digits.len() <= 18 {
        let mut v: i64 = 0;
        for d in digits {
            v = v * 10 + (d - b'0') as i64;
        }
        Num::Fix(if negative { -v } else { v })
    } else {
        let v = BigInt::parse_bytes(digits, 10).expect("decimal digits");
        Num::from_bigint(if negative { -v } else { v })
    }
}

/// The states of SBCL's `read-token` that matter for numbers in base 10.
#[derive(Clone, Copy)]
enum ReadState {
    Start,
    Sign,
    LeftDigit,
    MiddleDot,
    RightDigit,
    LoneDot,
    Exponent,
    ExptSign,
    ExptDigit,
    Ratio,
    RatioDigit,
}

fn scan_number(token: &str) -> Parsed {
    // Most tokens are symbols: reject them on their first character.
    match token.as_bytes().first() {
        Some(b'0'..=b'9' | b'+' | b'-' | b'.') => {}
        Some(b) if *b >= 0x80 => {}
        _ => return Parsed::NotANumber,
    }
    let mut negative = false;
    let mut int_digits: Vec<u8> = Vec::new();
    let mut frac_digits: Vec<u8> = Vec::new();
    let mut den_digits: Vec<u8> = Vec::new();
    let mut exp_digits: Vec<u8> = Vec::new();
    let mut exp_negative = false;
    let mut marker = 'e';
    let mut state = ReadState::Start;
    for c in token.chars() {
        state = match state {
            ReadState::Start => {
                if c == '+' || c == '-' {
                    negative = c == '-';
                    ReadState::Sign
                } else if let Some(d) = unicode_digit(c) {
                    int_digits.push(d);
                    ReadState::LeftDigit
                } else if c == '.' {
                    ReadState::LoneDot
                } else {
                    return Parsed::NotANumber;
                }
            }
            ReadState::Sign => {
                if let Some(d) = unicode_digit(c) {
                    int_digits.push(d);
                    ReadState::LeftDigit
                } else if c == '.' {
                    ReadState::LoneDot
                } else {
                    return Parsed::NotANumber;
                }
            }
            ReadState::LeftDigit => {
                if let Some(d) = unicode_digit(c) {
                    int_digits.push(d);
                    ReadState::LeftDigit
                } else if c == '.' {
                    ReadState::MiddleDot
                } else if is_exponent_marker(c) {
                    marker = c;
                    ReadState::Exponent
                } else if c == '/' {
                    ReadState::Ratio
                } else {
                    return Parsed::NotANumber;
                }
            }
            ReadState::MiddleDot | ReadState::RightDigit => {
                if c.is_ascii_digit() {
                    frac_digits.push(c as u8);
                    ReadState::RightDigit
                } else if is_exponent_marker(c) {
                    marker = c;
                    ReadState::Exponent
                } else {
                    return Parsed::NotANumber;
                }
            }
            ReadState::LoneDot => {
                if c.is_ascii_digit() {
                    frac_digits.push(c as u8);
                    ReadState::RightDigit
                } else {
                    return Parsed::NotANumber;
                }
            }
            ReadState::Exponent => {
                if c == '+' || c == '-' {
                    exp_negative = c == '-';
                    ReadState::ExptSign
                } else if c.is_ascii_digit() {
                    exp_digits.push(c as u8);
                    ReadState::ExptDigit
                } else {
                    return Parsed::NotANumber;
                }
            }
            ReadState::ExptSign | ReadState::ExptDigit => {
                if c.is_ascii_digit() {
                    exp_digits.push(c as u8);
                    ReadState::ExptDigit
                } else {
                    return Parsed::NotANumber;
                }
            }
            ReadState::Ratio | ReadState::RatioDigit => {
                if let Some(d) = unicode_digit(c) {
                    den_digits.push(d);
                    ReadState::RatioDigit
                } else {
                    return Parsed::NotANumber;
                }
            }
        };
    }
    match state {
        // "123" and "123." are integers.
        ReadState::LeftDigit | ReadState::MiddleDot => Parsed::Number(parse_decimal(&int_digits, negative)),
        ReadState::RatioDigit => {
            let den = parse_decimal(&den_digits, false);
            if den.is_zero() {
                return Parsed::ZeroDenominator;
            }
            let num = parse_decimal(&int_digits, negative);
            let (n, _) = num.rational_parts();
            let (d, _) = den.rational_parts();
            Parsed::Number(make_ratio(n.into_owned(), d.into_owned()))
        }
        ReadState::RightDigit | ReadState::ExptDigit => {
            make_float(negative, &int_digits, &frac_digits, marker, exp_negative, &exp_digits)
        }
        _ => Parsed::NotANumber,
    }
}

/// SBCL's `make-float`: the decimal value is converted exactly and rounded
/// once to the target format.
fn make_float(
    negative: bool,
    int_digits: &[u8],
    frac_digits: &[u8],
    marker: char,
    exp_negative: bool,
    exp_digits: &[u8],
) -> Parsed {
    if matches!(marker, 'r' | 'R') {
        // SBCL extension: an exact rational.
        let mut digits = int_digits.to_vec();
        digits.extend_from_slice(frac_digits);
        let mantissa = BigInt::parse_bytes(&digits, 10).expect("decimal digits");
        let limit = (MAX_INTEGER_BITS / 4) as i64;
        let mut exponent: i64 = 0;
        for d in exp_digits {
            exponent = exponent * 10 + (d - b'0') as i64;
            if exponent > limit {
                return Parsed::TooLarge;
            }
        }
        let e10 = if exp_negative { -exponent } else { exponent } - frac_digits.len() as i64;
        let mantissa = if negative { -mantissa } else { mantissa };
        let scale: BigInt = Pow::pow(&BigInt::from(10), e10.unsigned_abs());
        return Parsed::Number(if e10 >= 0 { Num::from_bigint(mantissa * scale) } else { make_ratio(mantissa, scale) });
    }
    let mut text = String::with_capacity(int_digits.len() + frac_digits.len() + exp_digits.len() + 4);
    let push_digits = |text: &mut String, digits: &[u8]| {
        if digits.is_empty() {
            text.push('0');
        } else {
            text.extend(digits.iter().map(|d| *d as char));
        }
    };
    push_digits(&mut text, int_digits);
    text.push('.');
    push_digits(&mut text, frac_digits);
    text.push('e');
    if exp_negative {
        text.push('-');
    }
    push_digits(&mut text, exp_digits);
    // Rust's decimal parser is correctly rounded, like SBCL's reader.
    if matches!(marker, 'd' | 'D' | 'l' | 'L') {
        let v: f64 = text.parse().expect("float syntax");
        let n = Num::Double(if negative { -v } else { v });
        if v.is_infinite() { Parsed::Overflow(n) } else { Parsed::Number(n) }
    } else {
        let v: f32 = text.parse().expect("float syntax");
        let n = Num::Single(if negative { -v } else { v });
        if v.is_infinite() { Parsed::Overflow(n) } else { Parsed::Number(n) }
    }
}

/// Parse a token with standard CL number syntax and `*read-base*` 10, the way
/// SBCL's reader does with `*read-default-float-format*` = `single-float`.
/// `None` if the token is not a number (then it is a symbol).
///
/// Tokens that SBCL's reader rejects with a `reader-error` have no faithful
/// answer here; use [`try_parse_number`] to detect them.  This function
/// returns the infinity for a float that overflows its format (`1e99`, what
/// SBCL reads with float traps masked) and `None` for a ratio with a zero
/// denominator (`1/0`).
pub fn parse_number(token: &str) -> Option<Num> {
    match scan_number(token) {
        Parsed::Number(n) | Parsed::Overflow(n) => Some(n),
        Parsed::NotANumber | Parsed::ZeroDenominator | Parsed::TooLarge => None,
    }
}

/// Like [`parse_number`], but tokens for which SBCL's reader signals a
/// `reader-error` are reported as errors: `DivisionByZero` for `1/0`,
/// `Domain` for floats that overflow their format (`1e99`, `1d999`).
pub fn try_parse_number(token: &str) -> NumResult<Option<Num>> {
    match scan_number(token) {
        Parsed::Number(n) => Ok(Some(n)),
        Parsed::NotANumber => Ok(None),
        Parsed::Overflow(_) => Err(overflow_error()),
        Parsed::ZeroDenominator => Err(NumError::DivisionByZero),
        Parsed::TooLarge => Err(too_large_error("exponent of an exact number")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(s: &str) -> Num {
        parse_number(s).unwrap_or_else(|| panic!("not a number: {s}"))
    }

    fn p(x: &Num) -> String {
        x.to_lisp_string()
    }

    #[test]
    fn fixnum_boundaries() {
        let max = Num::Fix(MOST_POSITIVE_FIXNUM);
        let min = Num::Fix(MOST_NEGATIVE_FIXNUM);
        assert!(matches!(max.add(&Num::Fix(1)), Num::Big(_)));
        assert_eq!(p(&max.add(&Num::Fix(1))), "4611686018427387904");
        assert!(matches!(max.add(&Num::Fix(1)).sub(&Num::Fix(1)), Num::Fix(MOST_POSITIVE_FIXNUM)));
        assert!(matches!(min.neg(), Num::Big(_)));
        assert!(matches!(min.neg().neg(), Num::Fix(MOST_NEGATIVE_FIXNUM)));
        assert!(matches!(min.abs(), Num::Big(_)));
        assert_eq!(p(&max.mul(&max)), "21267647932558653957237540927630737409");
        assert_eq!(p(&min.div(&Num::Fix(-1)).unwrap()), "4611686018427387904");
        assert_eq!(p(&min.floor(&Num::Fix(-1)).unwrap().0), "4611686018427387904");
    }

    #[test]
    fn constructors() {
        for v in [0i128, 1, -1, MOST_POSITIVE_FIXNUM as i128, MOST_NEGATIVE_FIXNUM as i128] {
            assert!(matches!(Num::from_i128(v), Num::Fix(x) if x as i128 == v));
            assert!(matches!(Num::from_bigint(BigInt::from(v)), Num::Fix(x) if x as i128 == v));
        }
        for v in [
            MOST_POSITIVE_FIXNUM as i128 + 1,
            MOST_NEGATIVE_FIXNUM as i128 - 1,
            i64::MAX as i128,
            i64::MIN as i128,
            i64::MAX as i128 + 1,
            i128::MAX,
            i128::MIN,
        ] {
            assert!(matches!(Num::from_i128(v), Num::Big(_)));
            assert_eq!(p(&Num::from_i128(v)), v.to_string());
            assert!(matches!(Num::from_bigint(BigInt::from(v)), Num::Big(_)));
        }
        assert!(matches!(Num::from_i64(i64::MAX), Num::Big(_)));
        assert!(matches!(Num::from_i64(i64::MIN), Num::Big(_)));
        assert!(matches!(Num::from_i64(MOST_POSITIVE_FIXNUM), Num::Fix(_)));
        assert!(matches!(Num::from_u64(u64::MAX), Num::Big(_)));
        assert_eq!(p(&Num::from_u64(u64::MAX)), "18446744073709551615");
        assert!(matches!(Num::from_u64(MOST_POSITIVE_FIXNUM as u64), Num::Fix(_)));

        let ratio = |n: i64, d: i64| Num::from_ratio(BigRational::new_raw(BigInt::from(n), BigInt::from(d)));
        assert_eq!(p(&ratio(6, 4)), "3/2");
        assert_eq!(p(&ratio(6, -4)), "-3/2");
        assert_eq!(p(&ratio(-6, -3)), "2");
        assert_eq!(p(&ratio(0, -5)), "0");
        assert!(matches!(ratio(6, 3), Num::Fix(2)));
        assert!(matches!(ratio(1, 2), Num::Ratio(_)));
        let big = BigInt::from(MOST_POSITIVE_FIXNUM) + 1;
        assert!(matches!(Num::from_ratio(BigRational::new_raw(&big * 2, BigInt::from(2))), Num::Big(_)));
        assert!(ratio(2, 4).eql(&n("1/2")));
    }

    #[test]
    fn trapping_variants() {
        let overflow = |r: NumResult<Num>| matches!(r, Err(NumError::Domain(m)) if m.starts_with("floating-point overflow"));
        assert!(overflow(n("1e38").try_mul(&n("1e38"))));
        assert!(overflow(n("3e38").try_add(&n("3e38"))));
        assert!(overflow(n("-3e38").try_sub(&n("3e38"))));
        assert!(overflow(n("1000").try_exp()));
        assert!(overflow(n("1r40").try_to_single()));
        assert!(overflow(n("1d300").try_coerce_single()));
        assert_eq!(p(&n("1e38").mul(&n("1e38"))), "#.SINGLE-FLOAT-POSITIVE-INFINITY");
        assert_eq!(p(&n("1.5").try_add(&n("1")).unwrap()), "2.5");
        assert_eq!(p(&n("1").try_exp().unwrap()), "2.7182817");
        assert_eq!(p(&n("1/2").try_to_double().unwrap()), "0.5d0");
    }

    #[test]
    fn exact_division() {
        assert_eq!(p(&Num::Fix(3).div(&Num::Fix(6)).unwrap()), "1/2");
        assert_eq!(p(&Num::Fix(6).div(&Num::Fix(3)).unwrap()), "2");
        assert_eq!(p(&Num::Fix(1).div(&Num::Fix(-3)).unwrap()), "-1/3");
        assert_eq!(Num::Fix(1).div(&Num::Fix(0)).err(), Some(NumError::DivisionByZero));
        assert_eq!(Num::Single(1.0).div(&Num::Fix(0)).err(), Some(NumError::DivisionByZero));
    }

    #[test]
    fn rounding() {
        let show = |r: NumResult<(Num, Num)>| {
            let (q, r) = r.unwrap();
            format!("{} {}", p(&q), p(&r))
        };
        assert_eq!(show(n("5.5").floor(&n("2"))), "2 1.5");
        assert_eq!(show(n("-5.5").floor(&n("2"))), "-3 0.5");
        assert_eq!(show(n("2.5").round(&n("1"))), "2 0.5");
        assert_eq!(show(n("3.5").round(&n("1"))), "4 -0.5");
        assert_eq!(show(n("-7").floor(&n("2"))), "-4 1");
        assert_eq!(show(n("-7").truncate(&n("2"))), "-3 -1");
        assert_eq!(show(n("-7").ceiling(&n("2"))), "-3 -1");
        assert_eq!(show(n("7").round(&n("2"))), "4 -1");
        assert_eq!(show(n("5").round(&n("2"))), "2 1");
        assert_eq!(show(n("7/2").round(&n("1"))), "4 -1/2");
        assert_eq!(show(n("1e30").truncate(&n("1"))), "1000000015047466219876688855040 0.0");
        assert_eq!(show(n("-0.0").floor(&n("1"))), "0 -0.0");
    }

    #[test]
    fn printing() {
        for (input, expected) in [
            ("1.0", "1.0"),
            ("0.001", "0.001"),
            ("1234567.0", "1234567.0"),
            ("1e7", "1.0e7"),
            ("1e-4", "1.0e-4"),
            ("1.2345678e7", "1.2345678e7"),
            ("1d0", "1.0d0"),
            ("1.5d10", "1.5d10"),
            ("1d-4", "1.0d-4"),
            ("-0.0", "-0.0"),
            ("0d0", "0.0d0"),
            ("123456.7", "123456.7"),
            ("100.0", "100.0"),
            ("1d6", "1000000.0d0"),
            ("9.99e-4", "9.99e-4"),
            ("3.4028235e38", "3.4028235e38"),
            ("1e-45", "1.0e-45"),
            ("-6/3", "-2"),
            ("10.", "10"),
            ("1.5r0", "3/2"),
        ] {
            assert_eq!(p(&n(input)), expected, "printing {input}");
        }
        assert_eq!(p(&Num::Single(f32::INFINITY)), "#.SINGLE-FLOAT-POSITIVE-INFINITY");
        assert_eq!(p(&Num::Double(f64::NEG_INFINITY)), "#.DOUBLE-FLOAT-NEGATIVE-INFINITY");
        assert_eq!(p(&Num::Single(f32::NAN)), "#<SINGLE-FLOAT quiet NaN>");
    }

    #[test]
    fn reading() {
        for token in ["+", "-", ".", "1+", "1/", "/2", "1/2/3", "e3", "1e", "--1", "1.5.2", "abc", "", "1/0", "+.e3"] {
            assert!(parse_number(token).is_none(), "{token} should not be a number");
        }
        assert_eq!(try_parse_number("1/0").err(), Some(NumError::DivisionByZero));
        assert!(try_parse_number("1e99").is_err());
        assert!(matches!(parse_number("1e99"), Some(Num::Single(x)) if x == f32::INFINITY));
        assert!(matches!(n("1e3"), Num::Single(x) if x == 1000.0));
        assert!(matches!(n("1.5D-3"), Num::Double(x) if x == 0.0015));
        assert!(matches!(n("-.5e3"), Num::Single(x) if x == -500.0));
        assert!(matches!(n("4611686018427387904"), Num::Big(_)));
        assert!(matches!(n("-4611686018427387904"), Num::Fix(MOST_NEGATIVE_FIXNUM)));
        assert!(matches!(n("1e100000000000000000000"), Num::Single(x) if x == f32::INFINITY));
        assert!(matches!(n("1e-100000000000000000000"), Num::Single(x) if x == 0.0));
    }

    #[test]
    fn comparison_and_equality() {
        assert!(n("1").num_eq(&n("1.0")));
        assert!(!n("1").eql(&n("1.0")));
        assert!(!n("0.0").eql(&n("-0.0")));
        assert!(n("0.0").num_eq(&n("-0.0")));
        assert!(n("16777217").gt(&n("1.6777216e7")));
        assert!(!n("1/3").num_eq(&n("0.33333334")));
        assert_eq!(Num::Single(f32::NAN).num_cmp(&n("1")), None);
        assert_eq!(p(&n("1").max(&n("1.0"))), "1");
        assert_eq!(p(&n("1").max(&n("2.0"))), "2.0");
        assert_eq!(p(&n("1").max(&n("0.5"))), "1");
        assert_eq!(p(&n("1").min(&n("1.0"))), "1");
    }

    #[test]
    fn hashing_is_consistent_with_eql() {
        use std::collections::hash_map::DefaultHasher;
        let hash = |x: &Num| {
            let mut h = DefaultHasher::new();
            x.hash_eql(&mut h);
            h.finish()
        };
        let a = n("123456789012345678901234567890");
        let b = n("123456789012345678901234567889").add(&Num::Fix(1));
        assert!(a.eql(&b));
        assert_eq!(hash(&a), hash(&b));
        assert_eq!(hash(&n("1/2")), hash(&Num::Fix(2).div(&Num::Fix(4)).unwrap()));
        assert_ne!(hash(&n("0.0")), hash(&n("-0.0")));
    }
}
