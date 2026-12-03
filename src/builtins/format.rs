//! `format`: the directives that scripts for this library use.

use super::io::{Stream, make_string_output_stream, stream_column, take_string_output, write_stream};
use crate::interp::{Interp, LResult};
use crate::pprint::{self, Newline};
use crate::printer::{prin1_to_string, princ_to_string};
use crate::symbol::{Symbol, package};
use crate::value::*;
use std::rc::Rc;

struct Directive {
    params: Vec<Option<Param>>,
    colon: bool,
    at: bool,
    ch: char,
}

#[derive(Clone)]
enum Param {
    Int(i64),
    Char(char),
    FromArg,
    Remaining,
}

struct Args<'a> {
    items: &'a [Val],
    pos: usize,
    /// What a dotted list ends with.
    tail: Option<Val>,
    /// Are these the elements of the list of a logical block?  Then taking one
    /// is a `pprint-pop`.
    block: bool,
    /// How many elements a logical block took, for `*print-length*`.
    count: i64,
}

impl<'a> Args<'a> {
    fn new(items: &'a [Val]) -> Args<'a> {
        Args { items, pos: 0, tail: None, block: false, count: 0 }
    }

    /// The next argument; `None` when the logical block whose list these are is over.
    fn next(&mut self, it: &mut Interp, out: &mut Out) -> LResult<Option<Val>> {
        if self.pos >= self.items.len() && self.tail.is_none() {
            return Err(it.error("FORMAT: no more arguments"));
        }
        if self.block {
            if self.pos >= self.items.len() {
                // the atom a dotted list ends with
                let tail = self.tail.take().unwrap();
                out.push_str(". ");
                out.flush();
                pprint::output_object(it, &out.stream, &tail)?;
                return Ok(None);
            }
            let readably = it.cell(Symbol::intern("*PRINT-READABLY*")).value.truthy();
            if !readably && it.cell(Symbol::intern("*PRINT-LENGTH*")).value.as_fixnum() == Some(self.count) {
                out.push_str("...");
                return Ok(None);
            }
            self.count += 1;
        }
        self.plain(it).map(Some)
    }

    /// The next argument, as the value of a `V` parameter.
    fn plain(&mut self, it: &mut Interp) -> LResult<Val> {
        match self.items.get(self.pos) {
            Some(x) => {
                self.pos += 1;
                Ok(x.clone())
            }
            None => Err(it.error("FORMAT: no more arguments")),
        }
    }

    fn remaining(&self) -> usize {
        self.items.len().saturating_sub(self.pos) + self.tail.is_some() as usize
    }
}

/// Signals how a nested piece of a control string ended.
enum Flow {
    Normal,
    /// `~^` asked to leave the enclosing iteration.
    Escape,
    /// The list of the enclosing logical block is exhausted.
    BlockExit,
}

/// Where the output goes: a stream, through a small buffer.
struct Out {
    stream: Val,
    st: Rc<Stream>,
    buf: String,
}

impl Out {
    fn new(it: &mut Interp, stream: &Val) -> LResult<Out> {
        match stream.as_any::<Stream>() {
            Some(st) => Ok(Out { stream: stream.clone(), st, buf: String::new() }),
            None => Err(it.type_error(stream.raw(), "STREAM")),
        }
    }

    fn push(&mut self, c: char) {
        self.buf.push(c);
    }

    fn push_str(&mut self, s: &str) {
        self.buf.push_str(s);
    }

    fn flush(&mut self) {
        if !self.buf.is_empty() {
            write_stream(&self.st, &self.buf);
            self.buf.clear();
        }
    }

    /// The column the stream is at; a pretty stream does not know.
    fn column(&mut self) -> Option<usize> {
        self.flush();
        stream_column(&self.st)
    }
}

pub fn format_to_string(it: &mut Interp, control: &str, args: &[Val]) -> LResult<String> {
    let stream = make_string_output_stream();
    format_stream(it, &stream, control, args)?;
    Ok(take_string_output(&stream))
}

/// `format` to a stream.
pub fn format_stream(it: &mut Interp, stream: &Val, control: &str, args: &[Val]) -> LResult<()> {
    let chars: Vec<char> = control.chars().collect();
    let mut out = Out::new(it, stream)?;
    let mut a = Args::new(args);
    let r = run(it, &chars, &mut a, &mut out);
    out.flush();
    r.map(|_| ())
}

/// The elements of a list, and the atom it ends with if it is dotted.
fn list_items(list: &Val) -> (Vec<Val>, Option<Val>) {
    let mut items = Vec::new();
    let mut cur = list.raw();
    while is_cons(cur) {
        items.push(Val::from_borrowed(raw_car(cur)));
        cur = raw_cdr(cur);
    }
    (items, if cur == NIL { None } else { Some(Val::from_borrowed(cur)) })
}

/// `~<...~:@>`: a `~:_` after every group of blanks in the text of the block.
fn add_fill_style_newlines(it: &mut Interp, body: &[char]) -> LResult<Vec<char>> {
    let mut out = Vec::with_capacity(body.len() + 16);
    let mut i = 0;
    while i < body.len() {
        if body[i] == '~' {
            let (d, next) = parse_directive(it, body, i + 1)?;
            let mut end = next;
            if d.ch == '/' {
                while end < body.len() && body[end] != '/' {
                    end += 1;
                }
                end = (end + 1).min(body.len());
            }
            out.extend_from_slice(&body[i..end]);
            i = end;
        } else if body[i] == ' ' {
            while i < body.len() && body[i] == ' ' {
                out.push(' ');
                i += 1;
            }
            out.extend("~:_".chars());
        } else {
            out.push(body[i]);
            i += 1;
        }
    }
    Ok(out)
}

/// `~/name/`: the function a name in a control string stands for.
fn call_function(it: &mut Interp, name: &str, out: &mut Out, arg: &Val, d: &Directive) -> LResult<()> {
    let upper = name.to_uppercase();
    let (prefix, bare) = match upper.find(':') {
        Some(i) => (Some(&upper[..i]), upper[i..].trim_start_matches(':')),
        None => (None, &upper[..]),
    };
    match bare {
        "PPRINT-FILL" => return pprint::pprint_list(it, &out.stream, arg, d.colon, Newline::Fill, None),
        "PPRINT-LINEAR" => return pprint::pprint_list(it, &out.stream, arg, d.colon, Newline::Linear, None),
        "PPRINT-TABULAR" => {
            let size = match d.params.first() {
                Some(Some(Param::Int(n))) => (*n).max(0) as usize,
                _ => 16,
            };
            return pprint::pprint_list(it, &out.stream, arg, d.colon, Newline::Fill, Some(size));
        }
        "PPRINT-LAMBDA-LIST" => return pprint::pprint_lambda_list(it, &out.stream, arg),
        _ => {}
    }
    let home = match prefix {
        Some(p) => package::resolve(p, package::BASE),
        None => package::BASE,
    };
    let symbol = package::intern(home, bare);
    let f = it.function_value(symbol)?;
    let flag = |on: bool| if on { Val::t() } else { Val::NIL };
    it.apply(&f, &[out.stream.clone(), arg.clone(), flag(d.colon), flag(d.at)])?;
    Ok(())
}

fn parse_directive(it: &mut Interp, c: &[char], mut i: usize) -> LResult<(Directive, usize)> {
    // c[i] is the character after the tilde
    let mut params = Vec::new();
    loop {
        if i >= c.len() {
            return Err(it.error("FORMAT: control string ends in the middle of a directive"));
        }
        let ch = c[i];
        if ch == '\'' {
            params.push(Some(Param::Char(*c.get(i + 1).unwrap_or(&' '))));
            i += 2;
        } else if ch == 'v' || ch == 'V' {
            params.push(Some(Param::FromArg));
            i += 1;
        } else if ch == '#' {
            params.push(Some(Param::Remaining));
            i += 1;
        } else if ch.is_ascii_digit() || ((ch == '-' || ch == '+') && c.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let start = i;
            i += 1;
            while i < c.len() && c[i].is_ascii_digit() {
                i += 1;
            }
            let s: String = c[start..i].iter().collect();
            params.push(Some(Param::Int(s.parse().unwrap_or(0))));
        } else if ch == ',' {
            params.push(None);
            i += 1;
            continue;
        } else {
            break;
        }
        if i < c.len() && c[i] == ',' {
            i += 1;
            // a trailing comma followed by a directive char leaves the next parameter unset
            continue;
        }
        break;
    }
    let (mut colon, mut at) = (false, false);
    while i < c.len() && (c[i] == ':' || c[i] == '@') {
        if c[i] == ':' {
            colon = true;
        } else {
            at = true;
        }
        i += 1;
    }
    if i >= c.len() {
        return Err(it.error("FORMAT: control string ends in the middle of a directive"));
    }
    Ok((Directive { params, colon, at, ch: c[i] }, i + 1))
}

fn int_param(it: &mut Interp, d: &Directive, n: usize, a: &mut Args) -> LResult<Option<i64>> {
    Ok(match d.params.get(n).cloned().flatten() {
        Some(Param::Int(x)) => Some(x),
        Some(Param::Char(c)) => Some(c as i64),
        Some(Param::Remaining) => Some(a.remaining() as i64),
        Some(Param::FromArg) => a.plain(it)?.as_fixnum(),
        None => None,
    })
}

fn char_param(it: &mut Interp, d: &Directive, n: usize, a: &mut Args, default: char) -> LResult<char> {
    Ok(match d.params.get(n).cloned().flatten() {
        Some(Param::Char(c)) => c,
        Some(Param::FromArg) => a.plain(it)?.as_char().unwrap_or(default),
        _ => default,
    })
}

/// Find the end of a bracketed construct opened at `start` (just past the opening
/// directive).  Returns the positions of the `~;` separators and of the closing directive.
fn find_close(it: &mut Interp, c: &[char], start: usize, open: char, close: char) -> LResult<(Vec<(usize, usize, bool)>, usize, usize)> {
    let mut depth = 0;
    let mut seps = Vec::new();
    let mut i = start;
    while i < c.len() {
        if c[i] == '~' {
            let (d, next) = parse_directive(it, c, i + 1)?;
            if d.ch == open {
                depth += 1;
            } else if d.ch == close {
                if depth == 0 {
                    return Ok((seps, i, next));
                }
                depth -= 1;
            } else if d.ch == ';' && depth == 0 {
                seps.push((i, next, d.colon));
            }
            i = next;
        } else {
            i += 1;
        }
    }
    Err(it.error(format!("FORMAT: missing ~{}", close)))
}

fn pad(s: String, mincol: Option<i64>, padchar: char, left: bool) -> String {
    let len = s.chars().count() as i64;
    match mincol {
        Some(m) if m > len => {
            let padding: String = std::iter::repeat_n(padchar, (m - len) as usize).collect();
            if left { padding + &s } else { s + &padding }
        }
        _ => s,
    }
}

fn with_commas(digits: &str) -> String {
    let (sign, body) = match digits.strip_prefix('-') {
        Some(b) => ("-", b),
        None => ("", digits),
    };
    let mut out = String::new();
    for (i, ch) in body.chars().enumerate() {
        if i > 0 && (body.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    format!("{sign}{out}")
}

/// The digits of a non-negative finite `x` with `d` decimals.  SBCL rounds
/// the exact value of the float, a tie away from zero.
fn fixed_digits(x: f64, d: usize) -> String {
    use num_bigint::BigInt;
    // x = mantissa * 2^exponent, exactly.
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & ((1u64 << 52) - 1);
    let (mantissa, exponent) = if biased == 0 { (fraction, -1074) } else { (fraction | (1u64 << 52), biased - 1075) };
    let scaled = BigInt::from(mantissa) * BigInt::from(10).pow(d as u32);
    let rounded = if exponent >= 0 {
        scaled << (exponent as usize)
    } else {
        // floor(scaled / 2^k + 1/2)
        let k = (-exponent) as usize;
        ((scaled << 1usize) + (BigInt::from(1) << k)) >> (k + 1)
    };
    let mut s = rounded.to_string();
    while s.len() <= d {
        s.insert(0, '0');
    }
    s.insert(s.len() - d, '.');
    s
}

fn fixed(x: f64, d: Option<i64>) -> String {
    match d {
        Some(d) if x.is_finite() => {
            let digits = fixed_digits(x.abs(), d.max(0) as usize);
            if x.is_sign_negative() && digits.chars().any(|c| c.is_ascii_digit() && c != '0') { format!("-{digits}") } else { digits }
        }
        Some(d) => format!("{:.*}", d.max(0) as usize, x),
        None => {
            let s = format!("{}", x);
            if s.contains('.') || s.contains("inf") || s.contains("NaN") { s } else { s + ".0" }
        }
    }
}

/// `~$`: SBCL's `format-dollars`.
fn dollars(x: &Val, d: usize, n: i64, w: i64, padchar: char, colon: bool, at: bool) -> String {
    use crate::number::Num;
    let f = match x.to_num() {
        Some(Num::Single(f)) => f as f64,
        Some(Num::Double(f)) => f,
        // A rational is coerced to a single float.
        Some(other) => other.to_f32() as f64,
        None => f64::NAN,
    };
    if !f.is_finite() {
        return pad(princ_to_string(x), Some(w), ' ', true);
    }
    let sign = if f.is_sign_negative() {
        "-"
    } else if at {
        "+"
    } else {
        ""
    };
    let digits = fixed_digits(f.abs(), d);
    let (whole, fraction) = digits.split_once('.').unwrap_or((&digits, ""));
    // No digit stands for a zero before the point.
    let whole = if whole == "0" { "" } else { whole };
    let pointplace = whole.len() as i64;
    let mut s = String::new();
    if colon {
        s.push_str(sign);
    }
    for _ in 0..(w - sign.len() as i64 - n.max(pointplace) - 1 - d as i64).max(0) {
        s.push(padchar);
    }
    if !colon {
        s.push_str(sign);
    }
    for _ in 0..(n - pointplace).max(0) {
        s.push('0');
    }
    s.push_str(whole);
    s.push('.');
    s.push_str(fraction);
    s
}

/// The next argument of a directive; the logical block ends where its list does.
macro_rules! next {
    ($a:expr, $it:expr, $out:expr) => {
        match $a.next($it, $out)? {
            Some(x) => x,
            None => return Ok(Flow::BlockExit),
        }
    };
}

fn run(it: &mut Interp, c: &[char], a: &mut Args, out: &mut Out) -> LResult<Flow> {
    let mut i = 0;
    while i < c.len() {
        if c[i] != '~' {
            out.push(c[i]);
            i += 1;
            continue;
        }
        let (d, next) = parse_directive(it, c, i + 1)?;
        i = next;
        match d.ch.to_ascii_lowercase() {
            'a' | 's' => {
                let escape = d.ch.eq_ignore_ascii_case(&'s');
                if d.params.is_empty() {
                    let x = next!(a, it, out);
                    if d.colon && x.raw() == NIL {
                        out.push_str("()");
                    } else {
                        out.flush();
                        pprint::print(it, &out.stream, &x, escape)?;
                    }
                } else {
                    let mincol = int_param(it, &d, 0, a)?;
                    let padchar = char_param(it, &d, 3, a, ' ')?;
                    let x = next!(a, it, out);
                    let s = if d.colon && x.raw() == NIL { "()".to_string() } else { pprint::to_string(it, &x, escape)? };
                    out.push_str(&pad(s, mincol, padchar, d.at));
                }
            }
            'w' => {
                let x = next!(a, it, out);
                out.flush();
                if d.colon {
                    let pretty = Symbol::intern("*PRINT-PRETTY*");
                    let stream = out.stream.clone();
                    pprint::with_variable(it, pretty, Val::t(), |it| pprint::output_object(it, &stream, &x))?;
                } else {
                    pprint::output_object(it, &out.stream, &x)?;
                }
            }
            '_' => {
                out.flush();
                let kind = match (d.colon, d.at) {
                    (false, false) => Newline::Linear,
                    (false, true) => Newline::Miser,
                    (true, false) => Newline::Fill,
                    (true, true) => Newline::Mandatory,
                };
                pprint::pprint_newline(it, &out.stream, kind);
            }
            'i' => {
                let n = int_param(it, &d, 0, a)?.unwrap_or(0);
                out.flush();
                pprint::pprint_indent(it, &out.stream, d.colon, n);
            }
            '/' => {
                let start = i;
                while i < c.len() && c[i] != '/' {
                    i += 1;
                }
                let name: String = c[start..i.min(c.len())].iter().collect();
                i = (i + 1).min(c.len());
                let x = next!(a, it, out);
                out.flush();
                call_function(it, &name, out, &x, &d)?;
            }
            'd' | 'b' | 'o' | 'x' => {
                let x = next!(a, it, out);
                let mincol = int_param(it, &d, 0, a)?;
                let padchar = char_param(it, &d, 1, a, ' ')?;
                let radix = match d.ch.to_ascii_lowercase() {
                    'b' => 2,
                    'o' => 8,
                    'x' => 16,
                    _ => 10,
                };
                let mut s = match x.to_num() {
                    Some(crate::number::Num::Fix(n)) if radix != 10 => {
                        let mag = match radix {
                            2 => format!("{:b}", n.unsigned_abs()),
                            8 => format!("{:o}", n.unsigned_abs()),
                            _ => format!("{:X}", n.unsigned_abs()),
                        };
                        if n < 0 { format!("-{mag}") } else { mag }
                    }
                    Some(crate::number::Num::Big(b)) if radix != 10 => b.to_str_radix(radix).to_uppercase(),
                    _ => princ_to_string(&x),
                };
                let is_int = x.is_fixnum() || matches!(x.payload(), Some(Payload::Big(_)));
                if is_int {
                    if d.colon {
                        s = with_commas(&s);
                    }
                    if d.at && !s.starts_with('-') {
                        s.insert(0, '+');
                    }
                }
                out.push_str(&pad(s, mincol, padchar, true));
            }
            'r' => {
                let radix = int_param(it, &d, 0, a)?;
                let x = next!(a, it, out);
                let s = match (radix, x.to_num()) {
                    (Some(r), Some(crate::number::Num::Fix(n))) if (2..=36).contains(&r) => {
                        num_bigint::BigInt::from(n).to_str_radix(r as u32).to_uppercase()
                    }
                    _ => princ_to_string(&x),
                };
                out.push_str(&s);
            }
            '$' => {
                let x = next!(a, it, out);
                let digits = int_param(it, &d, 0, a)?.unwrap_or(2).max(0) as usize;
                let n = int_param(it, &d, 1, a)?.unwrap_or(1);
                let w = int_param(it, &d, 2, a)?.unwrap_or(0);
                let padchar = char_param(it, &d, 3, a, ' ')?;
                out.push_str(&dollars(&x, digits, n, w, padchar, d.colon, d.at));
            }
            'f' => {
                let x = next!(a, it, out);
                let (w, dd) = (int_param(it, &d, 0, a)?, int_param(it, &d, 1, a)?);
                let padchar = char_param(it, &d, 4, a, ' ')?;
                let s = match x.to_num() {
                    Some(n) => {
                        let mut s = fixed(n.to_f64(), dd);
                        if d.at && !s.starts_with('-') {
                            s.insert(0, '+');
                        }
                        s
                    }
                    None => princ_to_string(&x),
                };
                out.push_str(&pad(s, w, padchar, true));
            }
            'e' | 'g' => {
                let x = next!(a, it, out);
                let s = match x.to_num() {
                    Some(n) => {
                        let dd = int_param(it, &d, 1, a)?;
                        match dd {
                            Some(dd) => format!("{:.*e}", dd as usize, n.to_f64()).replace('e', "e+").replace("e+-", "e-"),
                            None => princ_to_string(&x),
                        }
                    }
                    None => princ_to_string(&x),
                };
                out.push_str(&s);
            }
            '%' => {
                let n = int_param(it, &d, 0, a)?.unwrap_or(1);
                for _ in 0..n {
                    out.push('\n');
                }
            }
            '&' => {
                let n = int_param(it, &d, 0, a)?.unwrap_or(1);
                if n > 0 {
                    if out.column() != Some(0) {
                        out.push('\n');
                    }
                    for _ in 1..n {
                        out.push('\n');
                    }
                }
            }
            '~' => {
                let n = int_param(it, &d, 0, a)?.unwrap_or(1);
                for _ in 0..n {
                    out.push('~');
                }
            }
            '|' => out.push('\u{c}'),
            'c' => {
                let x = next!(a, it, out);
                if d.colon || d.at {
                    out.push_str(&if d.at { prin1_to_string(&x) } else { princ_to_string(&x) });
                } else {
                    out.push_str(&princ_to_string(&x));
                }
            }
            't' => {
                let colnum = int_param(it, &d, 0, a)?.unwrap_or(1).max(0) as usize;
                let colinc = int_param(it, &d, 1, a)?.unwrap_or(1).max(0) as usize;
                let column = out.column();
                let spaces = match column {
                    // On a pretty stream a tab is laid out with the rest.
                    None => {
                        pprint::pprint_tab(it, &out.stream, d.colon, d.at, colnum, colinc);
                        0
                    }
                    Some(_) if d.colon => 0,
                    // relative tabulation
                    Some(cur) if d.at => {
                        if colinc > 0 {
                            (cur + colnum).div_ceil(colinc) * colinc - cur
                        } else {
                            colnum
                        }
                    }
                    Some(cur) if cur < colnum => colnum - cur,
                    Some(cur) if colinc > 0 => colinc - (cur - colnum) % colinc,
                    Some(_) => 0,
                };
                for _ in 0..spaces {
                    out.push(' ');
                }
            }
            '*' => {
                let n = int_param(it, &d, 0, a)?;
                if d.at {
                    a.pos = n.unwrap_or(0).max(0) as usize;
                } else if d.colon {
                    a.pos = a.pos.saturating_sub(n.unwrap_or(1).max(0) as usize);
                } else {
                    a.pos = (a.pos + n.unwrap_or(1).max(0) as usize).min(a.items.len());
                }
            }
            'p' => {
                if d.colon {
                    a.pos = a.pos.saturating_sub(1);
                }
                let x = next!(a, it, out);
                let one = x.as_fixnum() == Some(1);
                out.push_str(match (d.at, one) {
                    (false, true) => "",
                    (false, false) => "s",
                    (true, true) => "y",
                    (true, false) => "ies",
                });
            }
            '?' => {
                let control = next!(a, it, out);
                let Some(s) = control.as_str() else {
                    return Err(it.type_error(control.raw(), "STRING"));
                };
                let sub: Vec<char> = s.chars().collect();
                let flow = if d.at {
                    run(it, &sub, a, out)?
                } else {
                    let list = next!(a, it, out).to_vec();
                    let mut sub_args = Args::new(&list);
                    run(it, &sub, &mut sub_args, out)?
                };
                if let Flow::BlockExit = flow {
                    return Ok(Flow::BlockExit);
                }
            }
            '^' => {
                if a.remaining() == 0 {
                    return Ok(Flow::Escape);
                }
            }
            '\n' => {
                if d.at {
                    out.push('\n');
                }
                if !d.colon {
                    while i < c.len() && c[i].is_whitespace() {
                        i += 1;
                    }
                }
            }
            '{' => {
                let (_, close_at, after) = find_close(it, c, i, '{', '}')?;
                let body: Vec<char> = c[i..close_at].to_vec();
                i = after;
                let limit = int_param(it, &d, 0, a)?;
                let mut count = 0;
                if d.at {
                    // iterate over the remaining arguments
                    loop {
                        if a.remaining() == 0 || limit.is_some_and(|l| count >= l) {
                            break;
                        }
                        count += 1;
                        if d.colon {
                            let sub = next!(a, it, out).to_vec();
                            let mut sub_args = Args::new(&sub);
                            if let Flow::BlockExit = run(it, &body, &mut sub_args, out)? {
                                return Ok(Flow::BlockExit);
                            }
                        } else {
                            match run(it, &body, a, out)? {
                                Flow::Normal => {}
                                Flow::Escape => break,
                                Flow::BlockExit => return Ok(Flow::BlockExit),
                            }
                        }
                    }
                } else {
                    let list = next!(a, it, out).to_vec();
                    let mut sub_args = Args::new(&list);
                    loop {
                        if sub_args.remaining() == 0 || limit.is_some_and(|l| count >= l) {
                            break;
                        }
                        count += 1;
                        if d.colon {
                            let sub = sub_args.plain(it)?.to_vec();
                            let mut inner = Args::new(&sub);
                            if let Flow::BlockExit = run(it, &body, &mut inner, out)? {
                                return Ok(Flow::BlockExit);
                            }
                        } else {
                            match run(it, &body, &mut sub_args, out)? {
                                Flow::Normal => {}
                                Flow::Escape => break,
                                Flow::BlockExit => return Ok(Flow::BlockExit),
                            }
                        }
                    }
                }
            }
            '[' => {
                let (seps, close_at, after) = find_close(it, c, i, '[', ']')?;
                let mut clauses: Vec<(usize, usize)> = Vec::new();
                let mut default_clause = None;
                let mut start = i;
                for (k, (sep_at, sep_next, colon)) in seps.iter().enumerate() {
                    clauses.push((start, *sep_at));
                    start = *sep_next;
                    if *colon {
                        default_clause = Some(k + 1);
                    }
                }
                clauses.push((start, close_at));
                i = after;
                let chosen = if d.colon {
                    let x = next!(a, it, out);
                    Some(if x.truthy() { 1 } else { 0 })
                } else if d.at {
                    if a.items.get(a.pos).is_some_and(|x| x.truthy()) {
                        Some(0)
                    } else {
                        a.pos += 1;
                        None
                    }
                } else {
                    let n = match int_param(it, &d, 0, a)? {
                        Some(n) => n,
                        None => next!(a, it, out).as_fixnum().unwrap_or(-1),
                    };
                    if n >= 0 && (n as usize) < clauses.len() && default_clause != Some(n as usize) {
                        Some(n as usize)
                    } else {
                        default_clause
                    }
                };
                if let Some(k) = chosen
                    && let Some((s, e)) = clauses.get(k)
                {
                    let body: Vec<char> = c[*s..*e].to_vec();
                    match run(it, &body, a, out)? {
                        Flow::Normal => {}
                        flow => return Ok(flow),
                    }
                }
            }
            '(' => {
                let (_, close_at, after) = find_close(it, c, i, '(', ')')?;
                let body: Vec<char> = c[i..close_at].to_vec();
                i = after;
                // The text is collected, then converted.
                let column = out.column().unwrap_or(1);
                let collector = make_string_output_stream();
                let mut inner = Out::new(it, &collector)?;
                inner.st.col.set(column);
                let flow = run(it, &body, a, &mut inner)?;
                inner.flush();
                let s = take_string_output(&collector);
                let converted = match (d.colon, d.at) {
                    (false, false) => s.to_lowercase(),
                    (true, true) => s.to_uppercase(),
                    (true, false) => {
                        let mut o = String::new();
                        let mut in_word = false;
                        for ch in s.chars() {
                            if ch.is_alphanumeric() {
                                if in_word {
                                    o.extend(ch.to_lowercase());
                                } else {
                                    o.extend(ch.to_uppercase());
                                }
                                in_word = true;
                            } else {
                                o.push(ch);
                                in_word = false;
                            }
                        }
                        o
                    }
                    (false, true) => {
                        let lower = s.to_lowercase();
                        let mut done = false;
                        lower
                            .chars()
                            .map(|ch| {
                                if !done && ch.is_alphabetic() {
                                    done = true;
                                    ch.to_ascii_uppercase()
                                } else {
                                    ch
                                }
                            })
                            .collect()
                    }
                };
                out.push_str(&converted);
                match flow {
                    Flow::Normal => {}
                    flow => return Ok(flow),
                }
            }
            '<' => {
                let (seps, close_at, after) = find_close(it, c, i, '<', '>')?;
                let (close, _) = parse_directive(it, c, close_at + 1)?;
                if close.colon {
                    // A logical block: prefix, body and suffix.
                    let (mut prefix, mut suffix) =
                        if d.colon { ("(".to_string(), ")".to_string()) } else { (String::new(), String::new()) };
                    let mut per_line = false;
                    let (body_start, body_end) = match seps.len() {
                        0 => (i, close_at),
                        1 | 2 => {
                            prefix = c[i..seps[0].0].iter().collect();
                            per_line = parse_directive(it, c, seps[0].0 + 1)?.0.at;
                            if seps.len() == 2 {
                                suffix = c[seps[1].1..close_at].iter().collect();
                                (seps[0].1, seps[1].0)
                            } else {
                                (seps[0].1, close_at)
                            }
                        }
                        _ => return Err(it.error("FORMAT: Too many segments for ~<...~:>")),
                    };
                    let mut body: Vec<char> = c[body_start..body_end].to_vec();
                    if close.at {
                        body = add_fill_style_newlines(it, &body)?;
                    }
                    i = after;
                    // `~@<` takes all the arguments that are left, `~<` a list.
                    let (items, tail) = if d.at {
                        let rest = a.items[a.pos.min(a.items.len())..].to_vec();
                        let tail = a.tail.take();
                        a.pos = a.items.len();
                        (rest, tail)
                    } else {
                        let x = next!(a, it, out);
                        if !x.is_cons() && x.raw() != NIL {
                            // What is not a list is printed as it is.
                            out.flush();
                            let stream = out.stream.clone();
                            pprint::with_pretty_stream(it, &stream, |it, pretty| pprint::output_object(it, pretty, &x))?;
                            continue;
                        }
                        list_items(&x)
                    };
                    out.flush();
                    let stream = out.stream.clone();
                    pprint::with_pretty_stream(it, &stream, |it, pretty| {
                        if !pprint::enter_level(it) {
                            if let Some(st) = pretty.as_any::<Stream>() {
                                write_stream(&st, "#");
                            }
                            return Ok(());
                        }
                        pprint::start_logical_block(pretty, &prefix, per_line, &suffix);
                        let mut inner_args = Args { items: &items, pos: 0, tail, block: true, count: 0 };
                        let r = match Out::new(it, pretty) {
                            Ok(mut inner) => {
                                let r = run(it, &body, &mut inner_args, &mut inner);
                                inner.flush();
                                r.map(|_| ())
                            }
                            Err(e) => Err(e),
                        };
                        pprint::end_logical_block(pretty);
                        pprint::leave_level();
                        r
                    })?;
                    continue;
                }
                // Justification: emit the segments one after another.
                let mut start = i;
                let mut pieces = Vec::new();
                for (sep_at, sep_next, _) in &seps {
                    pieces.push((start, *sep_at));
                    start = *sep_next;
                }
                pieces.push((start, close_at));
                i = after;
                for (s, e) in pieces {
                    let body: Vec<char> = c[s..e].to_vec();
                    run(it, &body, a, out)?;
                }
            }
            other => {
                return Err(it.error(format!("FORMAT: unknown directive ~{}", other)));
            }
        }
    }
    Ok(Flow::Normal)
}
