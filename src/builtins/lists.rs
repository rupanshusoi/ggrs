//! Conses, lists, sequences, vectors and hash tables.

use super::*;
use crate::hashtable::{HashTest, LHash};
use crate::interp::{Interp, LResult, MANY, Prim};
use std::cell::RefCell;

fn car_of(it: &mut Interp, r: Raw) -> LResult<Raw> {
    if is_cons(r) {
        Ok(raw_car(r))
    } else if r == NIL {
        Ok(NIL)
    } else {
        Err(it.type_error(r, "LIST"))
    }
}

fn cdr_of(it: &mut Interp, r: Raw) -> LResult<Raw> {
    if is_cons(r) {
        Ok(raw_cdr(r))
    } else if r == NIL {
        Ok(NIL)
    } else {
        Err(it.type_error(r, "LIST"))
    }
}

/// Apply a path of car/cdr operations, written like the letters of `c[ad]+r` (applied right to left).
fn cxr(it: &mut Interp, r: Raw, path: &[u8]) -> LResult<Val> {
    let mut cur = r;
    for op in path.iter().rev() {
        cur = if *op == b'a' { car_of(it, cur)? } else { cdr_of(it, cur)? };
    }
    Ok(v(cur))
}

macro_rules! cxr_prim {
    ($name:expr, $path:expr) => {
        prim!(pure $name, 1, 1, |it, a| cxr(it, a[0], $path))
    };
}

fn nthcdr_raw(it: &mut Interp, n: usize, list: Raw) -> LResult<Raw> {
    let mut cur = list;
    for _ in 0..n {
        if cur == NIL {
            return Ok(NIL);
        }
        cur = cdr_of(it, cur)?;
    }
    Ok(cur)
}

fn nth_prim(it: &mut Interp, n: usize, list: Raw) -> LResult<Val> {
    let tail = nthcdr_raw(it, n, list)?;
    Ok(v(car_of(it, tail)?))
}

fn p_last(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = if a.len() > 1 { index(it, a[1])? } else { 1 };
    let len = v(a[0]).list_len();
    Ok(v(nthcdr_raw(it, len.saturating_sub(n), a[0])?))
}

fn p_butlast(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let n = if a.len() > 1 { index(it, a[1])? } else { 1 };
    let items = list_to_vec(it, a[0])?;
    let keep = items.len().saturating_sub(n);
    Ok(Val::list(&items[..keep]))
}

fn p_append(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let Some((last, init)) = a.split_last() else {
        return Ok(Val::NIL);
    };
    let mut b = ListBuilder::new();
    for l in init {
        let mut cur = *l;
        while is_cons(cur) {
            b.push(v(raw_car(cur)));
            cur = raw_cdr(cur);
        }
        if cur != NIL {
            return Err(it.type_error(*l, "LIST"));
        }
    }
    Ok(b.finish_with(v(*last)))
}

fn p_list_star(_: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (last, init) = a.split_last().unwrap();
    let mut out = v(*last);
    for x in init.iter().rev() {
        out = Val::cons(v(*x), out);
    }
    Ok(out)
}

fn p_length(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let r = a[0];
    let n = match payload(r) {
        Some(Payload::Vector(items)) => items.borrow().len(),
        Some(Payload::Str(s)) => s.chars().count(),
        _ => {
            if is_node(r) {
                crate::stochastic::node_len(r)
            } else {
                let mut n = 0;
                let mut cur = r;
                while is_cons(cur) {
                    n += 1;
                    cur = raw_cdr(cur);
                }
                if cur != NIL {
                    return Err(it.type_error(r, "SEQUENCE"));
                }
                n
            }
        }
    };
    Ok(Val::fixnum(n as i64))
}

fn p_reverse(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let mut items = seq_to_vec(it, a[0])?;
    items.reverse();
    Ok(seq_like(a[0], items))
}

fn copy_tree(r: Raw) -> Val {
    if !is_cons(r) {
        return v(r);
    }
    let mut b = ListBuilder::new();
    let mut cur = r;
    while is_cons(cur) {
        b.push(copy_tree(raw_car(cur)));
        cur = raw_cdr(cur);
    }
    b.finish_with(v(cur))
}

fn p_member(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let tk = TestKey::parse(a, 2);
    let item = v(a[0]);
    let mut cur = a[1];
    while is_cons(cur) {
        if tk.matches(it, &item, &v(raw_car(cur)))? {
            return Ok(v(cur));
        }
        cur = raw_cdr(cur);
    }
    Ok(Val::NIL)
}

fn p_assoc(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let tk = TestKey::parse(a, 2);
    let item = v(a[0]);
    let mut cur = a[1];
    while is_cons(cur) {
        let entry = raw_car(cur);
        if is_cons(entry) && tk.matches(it, &item, &v(raw_car(entry)))? {
            return Ok(v(entry));
        }
        cur = raw_cdr(cur);
    }
    Ok(Val::NIL)
}

fn p_rassoc(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let tk = TestKey::parse(a, 2);
    let item = v(a[0]);
    let mut cur = a[1];
    while is_cons(cur) {
        let entry = raw_car(cur);
        if is_cons(entry) && tk.matches(it, &item, &v(raw_cdr(entry)))? {
            return Ok(v(entry));
        }
        cur = raw_cdr(cur);
    }
    Ok(Val::NIL)
}

pub fn plist_find(plist: Raw, key: Raw) -> Option<Raw> {
    let mut cur = plist;
    while is_cons(cur) {
        if raw_car(cur) == key {
            return Some(cur);
        }
        cur = raw_cdr(cur);
        if !is_cons(cur) {
            break;
        }
        cur = raw_cdr(cur);
    }
    None
}

pub fn getf(plist: &Val, key: &Val) -> Option<Val> {
    plist_find(plist.raw(), key.raw()).map(|cell| v(cell).cadr())
}

/// A plist like `plist` in which `key` maps to `value`.
pub fn putf(plist: &Val, key: &Val, value: Val) -> Val {
    match plist_find(plist.raw(), key.raw()) {
        Some(cell) => {
            v(cell).cdr().set_car(value);
            plist.clone()
        }
        None => Val::cons(key.clone(), Val::cons(value, plist.clone())),
    }
}

fn remf(plist: &Val, key: &Val) -> Val {
    let mut b = ListBuilder::new();
    let mut cur = plist.clone();
    while cur.is_cons() {
        if cur.car() != *key {
            b.push(cur.car());
            b.push(cur.cadr());
        }
        cur = cur.cddr();
    }
    b.finish()
}

/// The lists to iterate over in the `map` family: stops when the shortest is exhausted.
fn map_lists(
    it: &mut Interp,
    f: &Val,
    lists: &[Raw],
    on_tails: bool,
    mut each: impl FnMut(&mut Interp, Val) -> LResult<()>,
) -> LResult<()> {
    if lists.len() == 1 {
        let mut cur = lists[0];
        while is_cons(cur) {
            let x = if on_tails { v(cur) } else { v(raw_car(cur)) };
            let r = it.funcall1(f, &x)?;
            each(it, r)?;
            cur = raw_cdr(cur);
        }
        if cur != NIL {
            return Err(it.type_error(lists[0], "LIST"));
        }
        return Ok(());
    }
    let mut curs: Vec<Raw> = lists.to_vec();
    loop {
        if curs.iter().any(|c| !is_cons(*c)) {
            return Ok(());
        }
        let args: Vec<Val> = curs.iter().map(|c| if on_tails { v(*c) } else { v(raw_car(*c)) }).collect();
        let r = it.apply(f, &args)?;
        each(it, r)?;
        for c in curs.iter_mut() {
            *c = raw_cdr(*c);
        }
    }
}

fn p_mapcar(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[0]);
    let mut b = ListBuilder::new();
    map_lists(it, &f, &a[1..], false, |_, r| {
        b.push(r);
        Ok(())
    })?;
    Ok(b.finish())
}

fn p_maplist(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[0]);
    let mut b = ListBuilder::new();
    map_lists(it, &f, &a[1..], true, |_, r| {
        b.push(r);
        Ok(())
    })?;
    Ok(b.finish())
}

fn p_mapc(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[0]);
    map_lists(it, &f, &a[1..], false, |_, _| Ok(()))?;
    Ok(v(a[1]))
}

fn p_mapl(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[0]);
    map_lists(it, &f, &a[1..], true, |_, _| Ok(()))?;
    Ok(v(a[1]))
}

fn p_mapcan(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[0]);
    let mut b = ListBuilder::new();
    map_lists(it, &f, &a[1..], false, |_, r| {
        b.extend(&r);
        Ok(())
    })?;
    Ok(b.finish())
}

fn p_mapcon(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[0]);
    let mut b = ListBuilder::new();
    map_lists(it, &f, &a[1..], true, |_, r| {
        b.extend(&r);
        Ok(())
    })?;
    Ok(b.finish())
}

fn p_map(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[1]);
    let seqs: Vec<Vec<Val>> = a[2..].iter().map(|s| seq_to_vec(it, *s)).collect::<LResult<_>>()?;
    let n = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let args: Vec<Val> = seqs.iter().map(|s| s[i].clone()).collect();
        out.push(it.apply(&f, &args)?);
    }
    make_sequence_of_type(it, a[0], out)
}

/// Build a sequence of the type named by a `concatenate`/`map`/`coerce` result type.
pub fn make_sequence_of_type(it: &mut Interp, ty: Raw, items: Vec<Val>) -> LResult<Val> {
    let name = if is_cons(ty) { raw_car(ty) } else { ty };
    let name = if is_symbol(name) { raw_symbol(name).name() } else { "" };
    match name {
        "NIL" => Ok(Val::NIL),
        "LIST" | "CONS" | "T" => Ok(Val::list(&items)),
        "VECTOR" | "SIMPLE-VECTOR" | "ARRAY" | "SIMPLE-ARRAY" => Ok(Val::vector(items)),
        "STRING" | "SIMPLE-STRING" | "BASE-STRING" | "SIMPLE-BASE-STRING" => {
            let mut s = String::new();
            for c in &items {
                match c.as_char() {
                    Some(ch) => s.push(ch),
                    None => return Err(it.type_error(c.raw(), "CHARACTER")),
                }
            }
            Ok(Val::string(s))
        }
        _ => Err(it.error(format!("Unsupported sequence type: {}", crate::printer::raw_to_string(ty, true)))),
    }
}

fn p_reduce(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let k = kws();
    let f = v(a[0]);
    let all = seq_to_vec(it, a[1])?;
    let (s, e) = bounds(it, a, 2, all.len())?;
    let key = key_arg(a, 2, k.key).map(v).filter(|x| x.truthy());
    let from_end = key_arg(a, 2, k.from_end).is_some_and(|r| r != NIL);
    let mut items: Vec<Val> = all[s..e].to_vec();
    if let Some(kf) = &key {
        for x in items.iter_mut() {
            *x = it.funcall1(kf, x)?;
        }
    }
    let init = key_arg(a, 2, k.initial_value).map(v);
    if from_end {
        items.reverse();
    }
    let mut iter = items.into_iter();
    let mut acc = match init {
        Some(i) => i,
        None => match iter.next() {
            Some(x) => x,
            None => return it.apply(&f, &[]),
        },
    };
    for x in iter {
        acc = if from_end { it.apply(&f, &[x, acc])? } else { it.apply(&f, &[acc, x])? };
    }
    Ok(acc)
}

#[derive(Copy, Clone, PartialEq)]
enum Pred {
    Item,
    If,
    IfNot,
}

/// Decide, for each element in the bounds, whether it matches the item or predicate.
struct Matcher {
    tk: TestKey,
    pred: Pred,
    target: Val,
    start: usize,
    end: usize,
    from_end: bool,
    count: Option<usize>,
}

impl Matcher {
    fn parse(it: &mut Interp, a: &[Raw], pred: Pred, len: usize) -> LResult<Matcher> {
        let k = kws();
        let (start, end) = bounds(it, a, 2, len)?;
        let count = match key_arg(a, 2, k.count) {
            Some(r) if r != NIL => Some(fix(it, r)?.max(0) as usize),
            _ => None,
        };
        Ok(Matcher {
            tk: TestKey::parse(a, 2),
            pred,
            target: v(a[0]),
            start,
            end,
            from_end: key_arg(a, 2, k.from_end).is_some_and(|r| r != NIL),
            count,
        })
    }
    fn hit(&self, it: &mut Interp, elt: &Val) -> LResult<bool> {
        match self.pred {
            Pred::Item => self.tk.matches(it, &self.target, elt),
            Pred::If | Pred::IfNot => {
                let k = self.tk.key(it, elt)?;
                let r = it.funcall1(&self.target, &k)?.truthy();
                Ok(r == (self.pred == Pred::If))
            }
        }
    }
    /// Indices of the matching elements, in the order the operation visits them.
    fn order(&self) -> Vec<usize> {
        if self.from_end { (self.start..self.end).rev().collect() } else { (self.start..self.end).collect() }
    }
}

fn find_generic(it: &mut Interp, a: &[Raw], pred: Pred, want_position: bool) -> LResult<Val> {
    let items = seq_to_vec(it, a[1])?;
    let m = Matcher::parse(it, a, pred, items.len())?;
    for i in m.order() {
        if m.hit(it, &items[i])? {
            return Ok(if want_position { Val::fixnum(i as i64) } else { items[i].clone() });
        }
    }
    Ok(Val::NIL)
}

fn count_generic(it: &mut Interp, a: &[Raw], pred: Pred) -> LResult<Val> {
    let items = seq_to_vec(it, a[1])?;
    let m = Matcher::parse(it, a, pred, items.len())?;
    let mut n = 0;
    for i in m.order() {
        if m.hit(it, &items[i])? {
            n += 1;
        }
    }
    Ok(Val::fixnum(n))
}

fn remove_generic(it: &mut Interp, a: &[Raw], pred: Pred) -> LResult<Val> {
    let items = seq_to_vec(it, a[1])?;
    let m = Matcher::parse(it, a, pred, items.len())?;
    let mut drop = vec![false; items.len()];
    let mut n = 0;
    for i in m.order() {
        if m.count.is_some_and(|c| n >= c) {
            break;
        }
        if m.hit(it, &items[i])? {
            drop[i] = true;
            n += 1;
        }
    }
    let out: Vec<Val> = items.into_iter().zip(drop).filter(|(_, d)| !*d).map(|(x, _)| x).collect();
    Ok(seq_like(a[1], out))
}

fn substitute_generic(it: &mut Interp, a: &[Raw], pred: Pred) -> LResult<Val> {
    // (substitute new old seq ...) / (substitute-if new pred seq ...)
    let new = v(a[0]);
    let mut items = seq_to_vec(it, a[2])?;
    let shifted: Vec<Raw> = a[1..].to_vec();
    let m = Matcher::parse(it, &shifted, pred, items.len())?;
    let mut n = 0;
    for i in m.order() {
        if m.count.is_some_and(|c| n >= c) {
            break;
        }
        if m.hit(it, &items[i])? {
            items[i] = new.clone();
            n += 1;
        }
    }
    Ok(seq_like(a[2], items))
}

fn quantifier(it: &mut Interp, a: &[Raw], stop_on: bool, result_when_stopped: Option<bool>) -> LResult<Val> {
    // every: stop on false -> NIL, else T.  some: stop on true -> that value, else NIL.
    let f = v(a[0]);
    let seqs: Vec<Vec<Val>> = a[1..].iter().map(|s| seq_to_vec(it, *s)).collect::<LResult<_>>()?;
    let n = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    for i in 0..n {
        let args: Vec<Val> = seqs.iter().map(|s| s[i].clone()).collect();
        let r = it.apply(&f, &args)?;
        if r.truthy() == stop_on {
            return Ok(match result_when_stopped {
                Some(b) => Val::bool(b),
                None => r,
            });
        }
    }
    Ok(match result_when_stopped {
        Some(b) => Val::bool(!b),
        None => Val::NIL,
    })
}

/// A stable merge sort with a Lisp predicate.
fn sort_vals(it: &mut Interp, items: Vec<Val>, pred: &Val, key: Option<&Val>) -> LResult<Vec<Val>> {
    let keyed: Vec<(Val, Val)> = match key {
        Some(kf) => {
            let mut out = Vec::with_capacity(items.len());
            for x in items {
                let k = it.funcall1(kf, &x)?;
                out.push((k, x));
            }
            out
        }
        None => items.into_iter().map(|x| (x.clone(), x)).collect(),
    };
    fn merge_sort(it: &mut Interp, v: Vec<(Val, Val)>, pred: &Val) -> LResult<Vec<(Val, Val)>> {
        if v.len() <= 1 {
            return Ok(v);
        }
        let mut left = v;
        let right = left.split_off(left.len() / 2);
        let left = merge_sort(it, left, pred)?;
        let right = merge_sort(it, right, pred)?;
        let mut out = Vec::with_capacity(left.len() + right.len());
        let mut l = left.into_iter().peekable();
        let mut r = right.into_iter().peekable();
        loop {
            match (l.peek(), r.peek()) {
                (Some(a), Some(b)) => {
                    // take from the right only if it is strictly less
                    if it.apply(pred, &[b.0.clone(), a.0.clone()])?.truthy() {
                        out.push(r.next().unwrap());
                    } else {
                        out.push(l.next().unwrap());
                    }
                }
                (Some(_), None) => out.push(l.next().unwrap()),
                (None, Some(_)) => out.push(r.next().unwrap()),
                (None, None) => break,
            }
        }
        Ok(out)
    }
    Ok(merge_sort(it, keyed, pred)?.into_iter().map(|(_, x)| x).collect())
}

fn p_sort(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let items = seq_to_vec(it, a[0])?;
    let pred = v(a[1]);
    let key = key_arg(a, 2, kws().key).map(v).filter(|x| x.truthy());
    let sorted = sort_vals(it, items, &pred, key.as_ref())?;
    if let Some(Payload::Vector(cell)) = payload(a[0]) {
        *cell.borrow_mut() = sorted;
        return Ok(v(a[0]));
    }
    Ok(seq_like(a[0], sorted))
}

fn p_remove_duplicates(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let items = seq_to_vec(it, a[0])?;
    let tk = TestKey::parse(a, 1);
    let from_end = key_arg(a, 1, kws().from_end).is_some_and(|r| r != NIL);
    let mut keys = Vec::with_capacity(items.len());
    for x in &items {
        keys.push(tk.key(it, x)?);
    }
    let n = items.len();
    let mut keep = vec![true; n];
    if from_end {
        // keep the first occurrence
        for i in 0..n {
            if !keep[i] {
                continue;
            }
            for j in i + 1..n {
                if keep[j] && tk.test(it, &keys[i], &keys[j])? {
                    keep[j] = false;
                }
            }
        }
    } else {
        // keep the last occurrence
        for i in 0..n {
            for j in i + 1..n {
                if tk.test(it, &keys[i], &keys[j])? {
                    keep[i] = false;
                    break;
                }
            }
        }
    }
    let out: Vec<Val> = items.into_iter().zip(keep).filter(|(_, k)| *k).map(|(x, _)| x).collect();
    Ok(seq_like(a[0], out))
}

fn p_subseq(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    // A list: like SBCL, no more of it is visited than needed.  (The compiled
    // rule sets do the same thing in `rt_subseq`.)
    if (is_cons(a[0]) || a[0] == NIL)
        && is_fixnum(a[1])
        && fixnum_value(a[1]) >= 0
        && (a.len() < 3 || a[2] == NIL || is_fixnum(a[2]))
    {
        let s = fixnum_value(a[1]);
        let end = if a.len() > 2 && a[2] != NIL { Some(fixnum_value(a[2])) } else { None };
        'lazy: {
            let mut cur = a[0];
            for _ in 0..s {
                if !is_cons(cur) {
                    break 'lazy;
                }
                cur = raw_cdr(cur);
            }
            let mut b = ListBuilder::new();
            match end {
                Some(e) => {
                    if e < s {
                        break 'lazy;
                    }
                    for _ in 0..e - s {
                        if !is_cons(cur) {
                            break 'lazy;
                        }
                        b.push(v(raw_car(cur)));
                        cur = raw_cdr(cur);
                    }
                }
                None => {
                    while is_cons(cur) {
                        b.push(v(raw_car(cur)));
                        cur = raw_cdr(cur);
                    }
                    if cur != NIL {
                        break 'lazy;
                    }
                }
            }
            return Ok(b.finish());
        }
    }
    let items = seq_to_vec(it, a[0])?;
    let s = index(it, a[1])?;
    let e = if a.len() > 2 && a[2] != NIL { index(it, a[2])? } else { items.len() };
    if s > e || e > items.len() {
        return Err(it.error(format!(
            "The bounding indices {} and {} are bad for a sequence of length {}.",
            s,
            e,
            items.len()
        )));
    }
    Ok(seq_like(a[0], items[s..e].to_vec()))
}

fn p_elt(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let i = index(it, a[1])?;
    match payload(a[0]) {
        Some(Payload::Vector(items)) => match items.borrow().get(i) {
            Some(x) => Ok(x.clone()),
            None => Err(it.error(format!("Invalid index {} for a vector of length {}", i, items.borrow().len()))),
        },
        Some(Payload::Str(s)) => match s.chars().nth(i) {
            Some(c) => Ok(Val::char(c)),
            None => Err(it.error(format!("Invalid index {} for a string", i))),
        },
        _ => {
            if is_node(a[0]) {
                return crate::stochastic::node_svref(it, a[0], i);
            }
            let tail = nthcdr_raw(it, i, a[0])?;
            if !is_cons(tail) {
                return Err(it.error(format!("The index {} is too large for the list.", i)));
            }
            Ok(v(raw_car(tail)))
        }
    }
}

fn p_set_elt(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let i = index(it, a[1])?;
    let value = v(a[2]);
    match payload(a[0]) {
        Some(Payload::Vector(items)) => {
            let mut items = items.borrow_mut();
            if i >= items.len() {
                let n = items.len();
                drop(items);
                return Err(it.error(format!("Invalid index {} for a vector of length {}", i, n)));
            }
            items[i] = crate::stochastic::barrier(a[0], value.clone());
            Ok(value)
        }
        _ => {
            let tail = nthcdr_raw(it, i, a[0])?;
            if !is_cons(tail) {
                return Err(it.error(format!("The index {} is too large for the sequence.", i)));
            }
            v(tail).set_car(value.clone());
            Ok(value)
        }
    }
}

fn set_op(it: &mut Interp, a: &[Raw], op: u8) -> LResult<Val> {
    let tk = TestKey::parse(a, 2);
    let xs = list_to_vec(it, a[0])?;
    let ys = list_to_vec(it, a[1])?;
    let mut ykeys = Vec::with_capacity(ys.len());
    for y in &ys {
        ykeys.push(tk.key(it, y)?);
    }
    let mut out = Vec::new();
    let in_y = |it: &mut Interp, x: &Val| -> LResult<bool> {
        let kx = tk.key(it, x)?;
        for ky in &ykeys {
            if tk.test(it, &kx, ky)? {
                return Ok(true);
            }
        }
        Ok(false)
    };
    match op {
        // union
        0 => {
            for x in &xs {
                if !in_y(it, x)? {
                    out.push(x.clone());
                }
            }
            out.extend(ys.iter().cloned());
        }
        // intersection
        1 => {
            for x in &xs {
                if in_y(it, x)? {
                    out.push(x.clone());
                }
            }
        }
        // set-difference
        2 => {
            for x in &xs {
                if !in_y(it, x)? {
                    out.push(x.clone());
                }
            }
        }
        // subsetp
        _ => {
            for x in &xs {
                if !in_y(it, x)? {
                    return Ok(Val::NIL);
                }
            }
            return Ok(Val::t());
        }
    }
    Ok(Val::list(&out))
}

fn sublis(alist: &Val, tree: &Val) -> Val {
    for entry in alist.iter() {
        if entry.car().eql(tree) {
            return entry.cdr();
        }
    }
    if tree.is_cons() { Val::cons(sublis(alist, &tree.car()), sublis(alist, &tree.cdr())) } else { tree.clone() }
}

fn subst(new: &Val, old: &Val, tree: &Val) -> Val {
    if tree.eql(old) {
        return new.clone();
    }
    if tree.is_cons() { Val::cons(subst(new, old, &tree.car()), subst(new, old, &tree.cdr())) } else { tree.clone() }
}

fn flatten(tree: Raw, out: &mut ListBuilder) {
    let mut cur = tree;
    while is_cons(cur) {
        let x = raw_car(cur);
        if is_cons(x) {
            flatten(x, out);
        } else if x != NIL {
            out.push(v(x));
        }
        cur = raw_cdr(cur);
    }
    if cur != NIL {
        out.push(v(cur));
    }
}

fn p_concatenate(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let mut items = Vec::new();
    for s in &a[1..] {
        items.extend(seq_to_vec(it, *s)?);
    }
    make_sequence_of_type(it, a[0], items)
}

fn p_search(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let needle = seq_to_vec(it, a[0])?;
    let hay = seq_to_vec(it, a[1])?;
    let tk = TestKey::parse(a, 2);
    if needle.len() > hay.len() {
        return Ok(Val::NIL);
    }
    'outer: for i in 0..=hay.len() - needle.len() {
        for (j, n) in needle.iter().enumerate() {
            if !tk.test(it, n, &hay[i + j])? {
                continue 'outer;
            }
        }
        return Ok(Val::fixnum(i as i64));
    }
    Ok(Val::NIL)
}

fn p_mismatch(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let xs = seq_to_vec(it, a[0])?;
    let ys = seq_to_vec(it, a[1])?;
    let tk = TestKey::parse(a, 2);
    for i in 0..xs.len().min(ys.len()) {
        if !tk.test(it, &xs[i], &ys[i])? {
            return Ok(Val::fixnum(i as i64));
        }
    }
    Ok(if xs.len() == ys.len() { Val::NIL } else { Val::fixnum(xs.len().min(ys.len()) as i64) })
}

fn p_make_array(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let k = kws();
    let dims = if is_cons(a[0]) { raw_car(a[0]) } else { a[0] };
    let n = index(it, dims)?;
    if let Some(c) = key_arg(a, 1, k.initial_contents) {
        return Ok(Val::vector(seq_to_vec(it, c)?));
    }
    let init = key_arg(a, 1, k.initial_element).map(v).unwrap_or(Val::fixnum(0));
    let is_string = key_arg(a, 1, k.element_type).is_some_and(|t| is_symbol(t) && matches!(raw_symbol(t).name(), "CHARACTER" | "BASE-CHAR"));
    if is_string {
        let c = init.as_char().unwrap_or(' ');
        return Ok(Val::string(std::iter::repeat_n(c, n).collect::<String>()));
    }
    let fill_zero = key_arg(a, 1, k.fill_pointer).is_some_and(|f| is_fixnum(f) && fixnum_value(f) == 0);
    Ok(Val::vector(if fill_zero { Vec::with_capacity(n) } else { vec![init; n] }))
}

fn vector_cell<'a>(it: &mut Interp, r: Raw) -> LResult<&'a RefCell<Vec<Val>>> {
    match payload(r) {
        Some(Payload::Vector(items)) => Ok(items),
        _ => Err(it.type_error(r, "VECTOR")),
    }
}

fn hash_cell<'a>(it: &mut Interp, r: Raw) -> LResult<&'a RefCell<LHash>> {
    match payload(r) {
        Some(Payload::Hash(h)) => Ok(h),
        _ => Err(it.type_error(r, "HASH-TABLE")),
    }
}

fn p_make_hash_table(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let test = match key_arg(a, 0, kws().test) {
        None => HashTest::Eql,
        Some(t) => {
            let name = match payload(t) {
                Some(Payload::Prim(p)) => p.name,
                _ if is_symbol(t) => raw_symbol(t).name(),
                _ => "",
            };
            match name {
                "EQ" => HashTest::Eq,
                "EQL" => HashTest::Eql,
                "EQUAL" | "EQUALP" => HashTest::Equal,
                _ => return Err(it.error("Unsupported hash table test")),
            }
        }
    };
    let size = match key_arg(a, 0, Symbol::keyword("SIZE")) {
        Some(n) if is_fixnum(n) && fixnum_value(n) > 0 => fixnum_value(n) as usize,
        _ => 0,
    };
    Ok(Val::new_obj(Payload::Hash(Box::new(RefCell::new(LHash::with_size(test, size))))))
}

fn p_gethash(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let h = hash_cell(it, a[1])?;
    let found = h.borrow().get(a[0]).cloned();
    Ok(match found {
        Some(x) => it.values2(x, Val::t()),
        None => {
            let d = if a.len() > 2 { v(a[2]) } else { Val::NIL };
            it.values2(d, Val::NIL)
        }
    })
}

fn p_puthash(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let h = hash_cell(it, a[1])?;
    let key = crate::stochastic::barrier(a[1], v(a[0]));
    let value = crate::stochastic::barrier(a[1], v(a[2]));
    h.borrow_mut().insert(key, value);
    Ok(v(a[2]))
}

fn p_maphash(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let f = v(a[0]);
    let entries = hash_cell(it, a[1])?.borrow().entries();
    for (k, x) in entries {
        it.apply(&f, &[k, x])?;
    }
    Ok(Val::NIL)
}

fn p_partition(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    // serapeum:partition pred seq &key key  => two values: matching, the rest
    let f = v(a[0]);
    let items = seq_to_vec(it, a[1])?;
    let key = key_arg(a, 2, kws().key).map(v).filter(|x| x.truthy());
    let (mut yes, mut no) = (Vec::new(), Vec::new());
    for x in items {
        let k = match &key {
            Some(kf) => it.funcall1(kf, &x)?,
            None => x.clone(),
        };
        if it.funcall1(&f, &k)?.truthy() { yes.push(x) } else { no.push(x) }
    }
    Ok(it.values2(seq_like(a[1], yes), seq_like(a[1], no)))
}

fn p_assort(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    // serapeum:assort seq &key key test: group equivalent elements, in order of first appearance
    let items = seq_to_vec(it, a[0])?;
    let tk = TestKey::parse(a, 1);
    let mut groups: Vec<(Val, Vec<Val>)> = Vec::new();
    for x in items {
        let k = tk.key(it, &x)?;
        let mut found = None;
        for (i, (gk, _)) in groups.iter().enumerate() {
            if tk.test(it, &k, gk)? {
                found = Some(i);
                break;
            }
        }
        match found {
            Some(i) => groups[i].1.push(x),
            None => groups.push((k, vec![x])),
        }
    }
    Ok(Val::list_from(groups.into_iter().map(|(_, g)| seq_like(a[0], g))))
}

fn p_remove_from_plist(_: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let mut b = ListBuilder::new();
    let mut cur = a[0];
    while is_cons(cur) {
        let key = raw_car(cur);
        let rest = raw_cdr(cur);
        if !a[1..].contains(&key) {
            b.push(v(key));
            b.push(v(rest).car());
        }
        cur = if is_cons(rest) { raw_cdr(rest) } else { NIL };
    }
    Ok(b.finish())
}

fn p_dbind_car(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if is_cons(a[0]) {
        Ok(v(raw_car(a[0])))
    } else {
        Err(it.program_error(format!(
            "Too few elements to satisfy the lambda list {}",
            crate::printer::raw_to_string(a[1], true)
        )))
    }
}

fn p_dbind_end(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    if a[0] == NIL {
        Ok(Val::NIL)
    } else {
        Err(it.program_error(format!(
            "Too many elements to satisfy the lambda list {}",
            crate::printer::raw_to_string(a[1], true)
        )))
    }
}

fn p_check_keys(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let allow = symbol_raw(Symbol::keyword("ALLOW-OTHER-KEYS"));
    let mut cur = a[0];
    let allowed = getf(&v(a[0]), &v(allow)).is_some_and(|x| x.truthy());
    while is_cons(cur) {
        let key = raw_car(cur);
        if !allowed && key != allow && !v(a[1]).iter().any(|k| k.raw() == key) {
            return Err(it.program_error(format!("Unknown keyword argument {}", crate::printer::raw_to_string(key, true))));
        }
        let rest = raw_cdr(cur);
        if !is_cons(rest) {
            return Err(it.program_error("Odd number of keyword arguments"));
        }
        cur = raw_cdr(rest);
    }
    Ok(Val::NIL)
}

pub static PRIMS: &[Prim] = &[
    prim!(pure "CONS", 2, 2, |_, a| Ok(Val::cons(v(a[0]), v(a[1])))),
    cxr_prim!("CAR", b"a"),
    cxr_prim!("CDR", b"d"),
    cxr_prim!("FIRST", b"a"),
    cxr_prim!("REST", b"d"),
    cxr_prim!("CAAR", b"aa"),
    cxr_prim!("CADR", b"ad"),
    cxr_prim!("CDAR", b"da"),
    cxr_prim!("CDDR", b"dd"),
    cxr_prim!("CAAAR", b"aaa"),
    cxr_prim!("CAADR", b"aad"),
    cxr_prim!("CADAR", b"ada"),
    cxr_prim!("CADDR", b"add"),
    cxr_prim!("CDAAR", b"daa"),
    cxr_prim!("CDADR", b"dad"),
    cxr_prim!("CDDAR", b"dda"),
    cxr_prim!("CDDDR", b"ddd"),
    cxr_prim!("CADDDR", b"addd"),
    cxr_prim!("CDDDDR", b"dddd"),
    cxr_prim!("CADADR", b"adad"),
    cxr_prim!("CADDAR", b"adda"),
    cxr_prim!("SECOND", b"ad"),
    cxr_prim!("THIRD", b"add"),
    cxr_prim!("FOURTH", b"addd"),
    prim!(pure "FIFTH", 1, 1, |it, a| nth_prim(it, 4, a[0])),
    prim!(pure "SIXTH", 1, 1, |it, a| nth_prim(it, 5, a[0])),
    prim!(pure "SEVENTH", 1, 1, |it, a| nth_prim(it, 6, a[0])),
    prim!(pure "EIGHTH", 1, 1, |it, a| nth_prim(it, 7, a[0])),
    prim!(pure "NINTH", 1, 1, |it, a| nth_prim(it, 8, a[0])),
    prim!(pure "TENTH", 1, 1, |it, a| nth_prim(it, 9, a[0])),
    prim!(pure "NTH", 2, 2, |it, a| {
        let n = index(it, a[0])?;
        nth_prim(it, n, a[1])
    }),
    prim!(pure "NTHCDR", 2, 2, |it, a| {
        let n = index(it, a[0])?;
        Ok(v(nthcdr_raw(it, n, a[1])?))
    }),
    prim!(pure "LAST", 1, 2, p_last),
    prim!(pure "LASTCAR", 1, 1, |it, a| {
        let len = v(a[0]).list_len();
        nth_prim(it, len.saturating_sub(1), a[0])
    }),
    prim!(pure "BUTLAST", 1, 2, p_butlast),
    prim!("NBUTLAST", 1, 2, p_butlast),
    prim!(pure "LIST", 0, MANY, |_, a| Ok(Val::list_from(a.iter().map(|r| v(*r))))),
    prim!(pure "LIST*", 1, MANY, p_list_star),
    prim!(pure "APPEND", 0, MANY, p_append),
    prim!("NCONC", 0, MANY, p_append),
    prim!(pure "REVERSE", 1, 1, p_reverse),
    prim!("NREVERSE", 1, 1, p_reverse),
    prim!(pure "REVAPPEND", 2, 2, |it, a| {
        let mut out = v(a[1]);
        for x in list_to_vec(it, a[0])? {
            out = Val::cons(x, out);
        }
        Ok(out)
    }),
    prim!(pure "LENGTH", 1, 1, p_length),
    prim!(pure "LIST-LENGTH", 1, 1, p_length),
    prim!(pure "COPY-LIST", 1, 1, |_, a| {
        let mut b = ListBuilder::new();
        let mut cur = a[0];
        while is_cons(cur) {
            b.push(v(raw_car(cur)));
            cur = raw_cdr(cur);
        }
        Ok(b.finish_with(v(cur)))
    }),
    prim!(pure "COPY-TREE", 1, 1, |_, a| Ok(copy_tree(a[0]))),
    prim!(pure "COPY-ALIST", 1, 1, |_, a| {
        Ok(Val::list_from(v(a[0]).iter().map(|e| if e.is_cons() { Val::cons(e.car(), e.cdr()) } else { e })))
    }),
    prim!(pure "COPY-SEQ", 1, 1, |it, a| {
        let items = seq_to_vec(it, a[0])?;
        Ok(seq_like(a[0], items))
    }),
    prim!(pure "ENDP", 1, 1, |_, a| ok_bool(a[0] == NIL)),
    prim!(pure "NULL", 1, 1, |_, a| ok_bool(a[0] == NIL)),
    prim!(pure "CONSP", 1, 1, |_, a| ok_bool(is_cons(a[0]))),
    prim!(pure "LISTP", 1, 1, |_, a| ok_bool(is_cons(a[0]) || a[0] == NIL)),
    prim!(pure "ATOM", 1, 1, |_, a| ok_bool(!is_cons(a[0]))),
    prim!(pure "ACONS", 3, 3, |_, a| Ok(Val::cons(Val::cons(v(a[0]), v(a[1])), v(a[2])))),
    prim!(pure "PAIRLIS", 2, 3, |it, a| {
        let ks = list_to_vec(it, a[0])?;
        let vs = list_to_vec(it, a[1])?;
        let mut out = if a.len() > 2 { v(a[2]) } else { Val::NIL };
        for (k, x) in ks.into_iter().zip(vs) {
            out = Val::cons(Val::cons(k, x), out);
        }
        Ok(out)
    }),
    prim!(pure "MAKE-LIST", 1, 3, |it, a| {
        let n = index(it, a[0])?;
        let init = key_arg(a, 1, kws().initial_element).map(v).unwrap_or(Val::NIL);
        Ok(Val::list_from(std::iter::repeat_n(init, n)))
    }),
    prim!("RPLACA", 2, 2, |it, a| {
        if !is_cons(a[0]) {
            return Err(it.type_error(a[0], "CONS"));
        }
        v(a[0]).set_car(v(a[1]));
        Ok(v(a[0]))
    }),
    prim!("RPLACD", 2, 2, |it, a| {
        if !is_cons(a[0]) {
            return Err(it.type_error(a[0], "CONS"));
        }
        v(a[0]).set_cdr(v(a[1]));
        Ok(v(a[0]))
    }),
    prim!("%SET-CAR", 2, 2, |it, a| {
        if !is_cons(a[0]) {
            return Err(it.type_error(a[0], "CONS"));
        }
        v(a[0]).set_car(v(a[1]));
        Ok(v(a[1]))
    }),
    prim!("%SET-CDR", 2, 2, |it, a| {
        if !is_cons(a[0]) {
            return Err(it.type_error(a[0], "CONS"));
        }
        v(a[0]).set_cdr(v(a[1]));
        Ok(v(a[1]))
    }),
    prim!("%SET-NTH", 3, 3, |it, a| {
        let n = index(it, a[0])?;
        let tail = nthcdr_raw(it, n, a[1])?;
        if !is_cons(tail) {
            return Err(it.error("(SETF NTH): the list is too short"));
        }
        v(tail).set_car(v(a[2]));
        Ok(v(a[2]))
    }),
    prim!("MEMBER", 2, MANY, p_member),
    prim!("MEMBER-IF", 2, MANY, |it, a| {
        let f = v(a[0]);
        let key = key_arg(a, 2, kws().key).map(v).filter(|x| x.truthy());
        let mut cur = a[1];
        while is_cons(cur) {
            let x = v(raw_car(cur));
            let k = match &key {
                Some(kf) => it.funcall1(kf, &x)?,
                None => x,
            };
            if it.funcall1(&f, &k)?.truthy() {
                return Ok(v(cur));
            }
            cur = raw_cdr(cur);
        }
        Ok(Val::NIL)
    }),
    prim!("ASSOC", 2, MANY, p_assoc),
    prim!("RASSOC", 2, MANY, p_rassoc),
    prim!("ASSOC-VALUE", 2, MANY, |it, a| {
        // alexandria:assoc-value alist key &key test
        let shifted = [a[1], a[0]];
        let mut args: Vec<Raw> = shifted.to_vec();
        args.extend_from_slice(&a[2..]);
        let e = p_assoc(it, &args)?;
        Ok(it.values2(e.cdr(), e))
    }),
    prim!(pure "GETF", 2, 3, |_, a| {
        Ok(match plist_find(a[0], a[1]) {
            Some(cell) => v(cell).cadr(),
            None => {
                if a.len() > 2 {
                    v(a[2])
                } else {
                    Val::NIL
                }
            }
        })
    }),
    prim!("%PUTF", 3, 3, |_, a| Ok(putf(&v(a[0]), &v(a[1]), v(a[2])))),
    prim!("%REMF", 2, 2, |_, a| Ok(remf(&v(a[0]), &v(a[1])))),
    prim!(pure "%PLIST-FIND", 2, 2, |_, a| Ok(plist_find(a[0], a[1]).map(v).unwrap_or(Val::NIL))),
    prim!(pure "%DBIND-CAR", 2, 2, p_dbind_car),
    prim!(pure "%DBIND-END", 2, 2, p_dbind_end),
    prim!(pure "%CHECK-KEYS", 2, 2, p_check_keys),
    prim!("MAPCAR", 2, MANY, p_mapcar),
    prim!("MAPC", 2, MANY, p_mapc),
    prim!("MAPCAN", 2, MANY, p_mapcan),
    prim!("MAPPEND", 2, MANY, p_mapcan),
    prim!("MAPLIST", 2, MANY, p_maplist),
    prim!("MAPL", 2, MANY, p_mapl),
    prim!("MAPCON", 2, MANY, p_mapcon),
    prim!("MAP", 3, MANY, p_map),
    prim!("REDUCE", 2, MANY, p_reduce),
    prim!("FIND", 2, MANY, |it, a| find_generic(it, a, Pred::Item, false)),
    prim!("FIND-IF", 2, MANY, |it, a| find_generic(it, a, Pred::If, false)),
    prim!("FIND-IF-NOT", 2, MANY, |it, a| find_generic(it, a, Pred::IfNot, false)),
    prim!("POSITION", 2, MANY, |it, a| find_generic(it, a, Pred::Item, true)),
    prim!("POSITION-IF", 2, MANY, |it, a| find_generic(it, a, Pred::If, true)),
    prim!("POSITION-IF-NOT", 2, MANY, |it, a| find_generic(it, a, Pred::IfNot, true)),
    prim!("COUNT", 2, MANY, |it, a| count_generic(it, a, Pred::Item)),
    prim!("COUNT-IF", 2, MANY, |it, a| count_generic(it, a, Pred::If)),
    prim!("COUNT-IF-NOT", 2, MANY, |it, a| count_generic(it, a, Pred::IfNot)),
    prim!("REMOVE", 2, MANY, |it, a| remove_generic(it, a, Pred::Item)),
    prim!("REMOVE-IF", 2, MANY, |it, a| remove_generic(it, a, Pred::If)),
    prim!("REMOVE-IF-NOT", 2, MANY, |it, a| remove_generic(it, a, Pred::IfNot)),
    prim!("DELETE", 2, MANY, |it, a| remove_generic(it, a, Pred::Item)),
    prim!("DELETE-IF", 2, MANY, |it, a| remove_generic(it, a, Pred::If)),
    prim!("DELETE-IF-NOT", 2, MANY, |it, a| remove_generic(it, a, Pred::IfNot)),
    prim!("SUBSTITUTE", 3, MANY, |it, a| substitute_generic(it, a, Pred::Item)),
    prim!("SUBSTITUTE-IF", 3, MANY, |it, a| substitute_generic(it, a, Pred::If)),
    prim!("EVERY", 2, MANY, |it, a| quantifier(it, a, false, Some(false))),
    prim!("SOME", 2, MANY, |it, a| quantifier(it, a, true, None)),
    prim!("NOTANY", 2, MANY, |it, a| quantifier(it, a, true, Some(false))),
    prim!("NOTEVERY", 2, MANY, |it, a| quantifier(it, a, false, Some(true))),
    prim!("SORT", 2, MANY, p_sort),
    prim!("STABLE-SORT", 2, MANY, p_sort),
    prim!("REMOVE-DUPLICATES", 1, MANY, p_remove_duplicates),
    prim!("DELETE-DUPLICATES", 1, MANY, p_remove_duplicates),
    prim!(pure "SUBSEQ", 2, 3, p_subseq),
    prim!(pure "ELT", 2, 2, p_elt),
    prim!(pure "AREF", 2, 2, p_elt),
    prim!(pure "SVREF", 2, 2, p_elt),
    prim!("%SET-ELT", 3, 3, p_set_elt),
    prim!("UNION", 2, MANY, |it, a| set_op(it, a, 0)),
    prim!("INTERSECTION", 2, MANY, |it, a| set_op(it, a, 1)),
    prim!("SET-DIFFERENCE", 2, MANY, |it, a| set_op(it, a, 2)),
    prim!("SUBSETP", 2, MANY, |it, a| set_op(it, a, 3)),
    prim!("ADJOIN", 2, MANY, |it, a| {
        let found = p_member(it, a)?;
        Ok(if found.truthy() { v(a[1]) } else { Val::cons(v(a[0]), v(a[1])) })
    }),
    prim!(pure "SUBLIS", 2, 2, |_, a| Ok(sublis(&v(a[0]), &v(a[1])))),
    prim!(pure "SUBST", 3, 3, |_, a| Ok(subst(&v(a[0]), &v(a[1]), &v(a[2])))),
    prim!(pure "TREE-EQUAL", 2, 2, |_, a| ok_bool(raw_equal(a[0], a[1]))),
    prim!(pure "FLATTEN", 1, 1, |_, a| {
        let mut b = ListBuilder::new();
        if is_cons(a[0]) {
            flatten(a[0], &mut b);
        } else if a[0] != NIL {
            b.push(v(a[0]));
        }
        Ok(b.finish())
    }),
    prim!(pure "ENSURE-LIST", 1, 1, |_, a| Ok(if is_cons(a[0]) || a[0] == NIL { v(a[0]) } else { Val::list(&[v(a[0])]) })),
    prim!(pure "ENSURE-CAR", 1, 1, |_, a| Ok(if is_cons(a[0]) { v(raw_car(a[0])) } else { v(a[0]) })),
    prim!(pure "ENSURE-CONS", 1, 1, |_, a| Ok(if is_cons(a[0]) { v(a[0]) } else { Val::cons(v(a[0]), Val::NIL) })),
    prim!(pure "IOTA", 1, MANY, |it, a| {
        let n = index(it, a[0])?;
        let start = key_arg(a, 1, kws().start).map(|r| fix(it, r)).transpose()?.unwrap_or(0);
        let step = key_arg(a, 1, Symbol::keyword("STEP")).map(|r| fix(it, r)).transpose()?.unwrap_or(1);
        Ok(Val::list_from((0..n as i64).map(|i| Val::fixnum(start + i * step))))
    }),
    prim!(pure "REMOVE-FROM-PLIST", 1, MANY, p_remove_from_plist),
    prim!("DELETE-FROM-PLIST", 1, MANY, p_remove_from_plist),
    prim!("PARTITION", 2, MANY, p_partition),
    prim!("ASSORT", 1, MANY, p_assort),
    prim!(pure "ONLY-ELT", 1, 1, |it, a| {
        let items = seq_to_vec(it, a[0])?;
        if items.len() != 1 {
            return Err(it.error(format!("Not a sequence of length 1: {}", crate::printer::raw_to_string(a[0], true))));
        }
        Ok(items[0].clone())
    }),
    prim!(pure "CONCATENATE", 1, MANY, p_concatenate),
    prim!("SEARCH", 2, MANY, p_search),
    prim!("MISMATCH", 2, MANY, p_mismatch),
    prim!(pure "VECTOR", 0, MANY, |_, a| Ok(Val::vector(a.iter().map(|r| v(*r)).collect()))),
    prim!("MAKE-ARRAY", 1, MANY, p_make_array),
    prim!("VECTOR-PUSH-EXTEND", 2, 3, |it, a| {
        let cell = vector_cell(it, a[1])?;
        let x = crate::stochastic::barrier(a[1], v(a[0]));
        cell.borrow_mut().push(x);
        Ok(Val::fixnum(cell.borrow().len() as i64 - 1))
    }),
    prim!("VECTOR-PUSH", 2, 2, |it, a| {
        let cell = vector_cell(it, a[1])?;
        let x = crate::stochastic::barrier(a[1], v(a[0]));
        cell.borrow_mut().push(x);
        Ok(Val::fixnum(cell.borrow().len() as i64 - 1))
    }),
    prim!("VECTOR-POP", 1, 1, |it, a| {
        let cell = vector_cell(it, a[0])?;
        let x = cell.borrow_mut().pop();
        match x {
            Some(x) => Ok(x),
            None => Err(it.error("VECTOR-POP: the vector is empty")),
        }
    }),
    prim!(pure "VECTORP", 1, 1, |_, a| ok_bool(matches!(payload(a[0]), Some(Payload::Vector(_) | Payload::Str(_))))),
    prim!(pure "SIMPLE-VECTOR-P", 1, 1, |_, a| ok_bool(matches!(payload(a[0]), Some(Payload::Vector(_))))),
    prim!(pure "ARRAYP", 1, 1, |_, a| ok_bool(matches!(payload(a[0]), Some(Payload::Vector(_) | Payload::Str(_))))),
    prim!("FILL", 2, MANY, |it, a| {
        let cell = vector_cell(it, a[0])?;
        let x = crate::stochastic::barrier(a[0], v(a[1]));
        for slot in cell.borrow_mut().iter_mut() {
            *slot = x.clone();
        }
        Ok(v(a[0]))
    }),
    prim!("MAKE-HASH-TABLE", 0, MANY, p_make_hash_table),
    prim!("GETHASH", 2, 3, p_gethash),
    prim!("%PUTHASH", 3, 3, p_puthash),
    prim!("REMHASH", 2, 2, |it, a| {
        let h = hash_cell(it, a[1])?;
        ok_bool(h.borrow_mut().remove(a[0]))
    }),
    prim!("CLRHASH", 1, 1, |it, a| {
        hash_cell(it, a[0])?.borrow_mut().clear();
        Ok(v(a[0]))
    }),
    prim!(pure "HASH-TABLE-COUNT", 1, 1, |it, a| Ok(Val::fixnum(hash_cell(it, a[0])?.borrow().len() as i64))),
    prim!(pure "HASH-TABLE-P", 1, 1, |_, a| ok_bool(matches!(payload(a[0]), Some(Payload::Hash(_))))),
    prim!("MAPHASH", 2, 2, p_maphash),
    prim!(pure "HASH-TABLE-KEYS", 1, 1, |it, a| {
        let entries = hash_cell(it, a[0])?.borrow().entries();
        Ok(Val::list_from(entries.into_iter().map(|(k, _)| k)))
    }),
    prim!(pure "HASH-TABLE-VALUES", 1, 1, |it, a| {
        let entries = hash_cell(it, a[0])?.borrow().entries();
        Ok(Val::list_from(entries.into_iter().map(|(_, x)| x)))
    }),
    prim!(pure "HASH-TABLE-ALIST", 1, 1, |it, a| {
        let entries = hash_cell(it, a[0])?.borrow().entries();
        Ok(Val::list_from(entries.into_iter().map(|(k, x)| Val::cons(k, x))))
    }),
];
