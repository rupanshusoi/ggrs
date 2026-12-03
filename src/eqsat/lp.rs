//! Linear programming for `lp-extract`.
//!
//! The original hands its problem to the `linear-programming` library: a
//! parser of linear expressions and constraints, a dense tableau simplex (two
//! phases when the trivial basis is infeasible) over Lisp's generic
//! arithmetic, and a depth-first branch and bound for the integer variables.
//! Which of several optimal selections the extraction returns depends on every
//! detail of that code -- the order of the columns, which comes from the order
//! of hash table traversals; the tie-breaking of the pivot rules -- so this is
//! a transcription of it, function for function, and not another solver.
//!
//! Numbers are [`Num`]s: exact rationals stay exact, and floats are compared
//! with the library's tolerances.

use crate::builtins::list_to_vec;
use crate::builtins::numbers::num_err;
use crate::interp::{Interp, LResult, Unwind};
use crate::number::Num;
use crate::printer::{prin1_to_string, princ_to_string};
use crate::symbol::Symbol;
use crate::value::*;
use std::cmp::Ordering;
use std::collections::HashMap;

/// A linear expression: an alist from variables to coefficients.  Constants
/// are the coefficient of `+constant+`.
type Expr = Vec<(Val, Num)>;

fn constant_sym() -> Val {
    Val::intern("+CONSTANT+")
}

/// A key that hashes like an `eql` hash table of Lisp hashes it.
#[derive(Clone)]
struct Key(Val);

impl PartialEq for Key {
    fn eq(&self, o: &Key) -> bool {
        raw_eql(self.0.raw(), o.0.raw())
    }
}
impl Eq for Key {}
impl std::hash::Hash for Key {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        match self.0.to_num() {
            Some(n) if !self.0.is_fixnum() => n.hash_eql(h),
            _ => self.0.raw().hash(h),
        }
    }
}

/// An `eql` hash table that remembers the order of insertion (nothing is
/// ever removed from the tables of this module).
struct Table<T> {
    index: HashMap<Key, usize>,
    entries: Vec<(Val, T)>,
}

impl<T> Table<T> {
    fn new() -> Table<T> {
        Table { index: HashMap::new(), entries: Vec::new() }
    }
    fn get(&self, key: &Val) -> Option<&T> {
        self.index.get(&Key(key.clone())).map(|i| &self.entries[*i].1)
    }
    fn set(&mut self, key: &Val, value: T) {
        match self.index.get(&Key(key.clone())) {
            Some(i) => self.entries[*i].1 = value,
            None => {
                self.index.insert(Key(key.clone()), self.entries.len());
                self.entries.push((key.clone(), value));
            }
        }
    }
}

fn div(it: &mut Interp, a: &Num, b: &Num) -> LResult<Num> {
    a.div(b).map_err(|e| num_err(it, e))
}

fn less(a: &Num, b: &Num) -> bool {
    a.num_cmp(b) == Some(Ordering::Less)
}

fn greater(a: &Num, b: &Num) -> bool {
    a.num_cmp(b) == Some(Ordering::Greater)
}

fn is_zero(a: &Num) -> bool {
    a.num_cmp(&Num::Fix(0)) == Some(Ordering::Equal)
}

// ----- floating point tolerance (the library's `utils`)

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Rational,
    Single,
    Double,
}

fn kind(x: &Num) -> Kind {
    match x {
        Num::Single(_) => Kind::Single,
        Num::Double(_) => Kind::Double,
        _ => Kind::Rational,
    }
}

/// `float-contagion`
fn contagion(a: Kind, b: Kind) -> Kind {
    if a == b {
        a
    } else if a == Kind::Rational {
        b
    } else if b == Kind::Rational {
        a
    } else {
        Kind::Double
    }
}

/// `(* factor <the epsilon of the kind>)`
fn slack(k: Kind, factor: &Num) -> Num {
    match k {
        // SBCL's SINGLE-FLOAT-EPSILON and DOUBLE-FLOAT-EPSILON.
        Kind::Single => factor.mul(&Num::Single(f32::from_bits(0x3380_0001))),
        Kind::Double => factor.mul(&Num::Double(f64::from_bits(0x3CA0_0000_0000_0001))),
        Kind::Rational => Num::Fix(0),
    }
}

/// `fp=`
fn fp_eq(a: &Num, b: &Num, factor: &Num) -> bool {
    match contagion(kind(a), kind(b)) {
        Kind::Rational => a.num_eq(b),
        k => !greater(&a.sub(b).abs(), &slack(k, factor)),
    }
}

/// `fp<`
fn fp_lt(a: &Num, b: &Num, factor: &Num) -> bool {
    match contagion(kind(a), kind(b)) {
        Kind::Rational => less(a, b),
        k => less(a, &b.sub(&slack(k, factor))),
    }
}

/// `fp>`
fn fp_gt(a: &Num, b: &Num, factor: &Num) -> bool {
    match contagion(kind(a), kind(b)) {
        Kind::Rational => greater(a, b),
        k => greater(a, &b.add(&slack(k, factor))),
    }
}

// ----- linear expressions (the library's `expressions`)

fn nonlinear(it: &mut Interp, expr: &Val) -> Unwind {
    it.err("NONLINEAR-ERROR", format!("{} is not a linear expression", prin1_to_string(expr)))
}

fn parsing_error(it: &mut Interp, description: String) -> Unwind {
    it.err("PARSING-ERROR", description)
}

/// `linear-constant-p`
fn constant_p(e: &Expr) -> bool {
    e.len() == 1 && e[0].0.raw() == constant_sym().raw()
}

/// `sum-linear-expressions`
fn sum_exprs(exprs: &[Expr]) -> Expr {
    let mut sum: Table<Num> = Table::new();
    // (alist-hash-table (first exprs)): the first of two entries for a key wins.
    if let Some(first) = exprs.first() {
        for (k, c) in first {
            if sum.get(k).is_none() {
                sum.set(k, c.clone());
            }
        }
    }
    for e in exprs.iter().skip(1) {
        for (k, c) in e {
            let new = match sum.get(k) {
                Some(old) => old.add(c),
                None => Num::Fix(0).add(c),
            };
            sum.set(k, new);
        }
    }
    // (hash-table-alist sum): the latest first.
    sum.entries.into_iter().rev().collect()
}

/// `scale-linear-expression`
fn scale(e: &Expr, scalar: &Num) -> Expr {
    e.iter().map(|(k, c)| (k.clone(), scalar.mul(c))).collect()
}

fn number_of(it: &mut Interp, v: &Val) -> LResult<Num> {
    match v.to_num() {
        Some(n) => Ok(n),
        None => Err(it.type_error(v.raw(), "NUMBER")),
    }
}

/// `parse-linear-expression`
fn parse_expr(it: &mut Interp, expr: &Val) -> LResult<Expr> {
    if expr.is_symbol() {
        return Ok(vec![(expr.clone(), Num::Fix(1))]);
    }
    if let Some(n) = expr.to_num() {
        return Ok(vec![(constant_sym(), n)]);
    }
    if !expr.is_cons() {
        return Err(parsing_error(it, format!("{} is not a symbol, number, or an expression", prin1_to_string(expr))));
    }
    let head = expr.car();
    let rest = list_to_vec(it, expr.cdr().raw())?;
    let op = match head.as_symbol() {
        Some(s) => s,
        None => return Err(nonlinear(it, expr)),
    };
    let parse_all = |it: &mut Interp, items: &[Val]| -> LResult<Vec<Expr>> { items.iter().map(|x| parse_expr(it, x)).collect() };
    if op.is_keyword() {
        return match op.name() {
            // The low-level specifiers.
            "ALIST" => {
                let mut out = Vec::new();
                for entry in &rest {
                    let coef = number_of(it, &entry.cdr())?;
                    out.push((entry.car(), coef));
                }
                Ok(out)
            }
            "PLIST" => {
                let mut out = Vec::new();
                for pair in rest.chunks(2) {
                    let coef = number_of(it, pair.get(1).unwrap_or(&Val::NIL))?;
                    out.push((pair[0].clone(), coef));
                }
                Ok(out)
            }
            _ => Err(nonlinear(it, expr)),
        };
    }
    match op.name() {
        "+" => Ok(sum_exprs(&parse_all(it, &rest)?)),
        "*" => {
            let factors = parse_all(it, &rest)?;
            let mut variable: Option<Expr> = None;
            let mut constant = Num::Fix(1);
            for fact in factors {
                if constant_p(&fact) {
                    constant = constant.mul(&fact[0].1);
                } else if variable.is_some() {
                    return Err(nonlinear(it, expr));
                } else if !fact.is_empty() {
                    variable = Some(fact);
                }
            }
            Ok(match variable {
                Some(v) => scale(&v, &constant),
                None => vec![(constant_sym(), constant)],
            })
        }
        "-" => {
            let first = parse_expr(it, rest.first().unwrap_or(&Val::NIL))?;
            if rest.len() == 1 {
                Ok(scale(&first, &Num::Fix(-1)))
            } else {
                let others = sum_exprs(&parse_all(it, rest.get(1..).unwrap_or(&[]))?);
                Ok(sum_exprs(&[first, scale(&others, &Num::Fix(-1))]))
            }
        }
        "/" => {
            if rest.len() == 1 {
                let val = parse_expr(it, &rest[0])?;
                if !constant_p(&val) {
                    return Err(nonlinear(it, expr));
                }
                let inverse = div(it, &Num::Fix(1), &val[0].1)?;
                Ok(vec![(constant_sym(), inverse)])
            } else {
                let divisors = parse_all(it, rest.get(1..).unwrap_or(&[]))?;
                let dividend = parse_expr(it, rest.first().unwrap_or(&Val::NIL))?;
                if !divisors.iter().all(constant_p) {
                    return Err(nonlinear(it, expr));
                }
                let mut product = Num::Fix(1);
                for d in &divisors {
                    product = product.mul(&d[0].1);
                }
                let inverse = div(it, &Num::Fix(1), &product)?;
                Ok(scale(&dividend, &inverse))
            }
        }
        _ => Err(nonlinear(it, expr)),
    }
}

// ----- problems (the library's `problem`)

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rel {
    Le,
    Ge,
    Eq,
}

#[derive(Clone)]
struct Constraint {
    rel: Rel,
    sum: Expr,
    rhs: Num,
}

type Bound = (Option<Num>, Option<Num>);

pub struct Problem {
    max: bool,
    vars: Vec<Val>,
    objective_var: Val,
    objective_func: Expr,
    integer_vars: Vec<Val>,
    /// `(var . (lower . upper))`
    var_bounds: Vec<(Val, Bound)>,
    constraints: Vec<Constraint>,
}

/// `add-bound`
fn add_bound(table: &mut Table<Bound>, var: &Val, new: Bound, implicit_lb: Option<Num>) {
    let bound = match table.get(var) {
        Some(old) => {
            // nil is an infinity: negative for a lower bound, positive for an upper one.
            let lb = match (&old.0, &new.0) {
                (None, y) => y.clone(),
                (x, None) => x.clone(),
                (Some(x), Some(y)) => Some(x.max(y)),
            };
            let ub = match (&old.1, &new.1) {
                (None, y) => y.clone(),
                (x, None) => x.clone(),
                (Some(x), Some(y)) => Some(x.min(y)),
            };
            (lb, ub)
        }
        None => (new.0.or(implicit_lb), new.1),
    };
    table.set(var, bound);
}

struct Parsed {
    constraints: Vec<Constraint>,
    integer: Vec<Val>,
    bounds: Vec<(Val, Bound)>,
}

/// `parse-linear-constraints`
fn parse_constraints(it: &mut Interp, exprs: &Val) -> LResult<Parsed> {
    let mut bound_table: Table<Bound> = Table::new();
    let mut equalities: Vec<(Rel, Vec<Expr>)> = Vec::new();
    let mut integer: Vec<Val> = Vec::new();
    let named = |v: &Val, name: &str| v.as_symbol().is_some_and(|s| !s.is_keyword() && s.name() == name);
    // (unioning list into integer)
    let union = |integer: &mut Vec<Val>, new: &[Val]| {
        let fresh: Vec<Val> = new.iter().filter(|x| !integer.iter().any(|y| raw_eql(x.raw(), y.raw()))).cloned().collect();
        integer.extend(fresh);
    };
    for expr in list_to_vec(it, exprs.raw())? {
        if !expr.is_list() {
            return Err(it.type_error(expr.raw(), "LIST"));
        }
        let head = expr.car();
        let rest = list_to_vec(it, expr.cdr().raw())?;
        if named(&head, "<=") || named(&head, "<") {
            if named(&head, "<") {
                it.warn_simple("SIMPLE-WARNING", "< constraints are deprecated in favor of <= ones due to misleading semantics.".into())?;
            }
            let parsed = rest.iter().map(|x| parse_expr(it, x)).collect::<LResult<Vec<Expr>>>()?;
            equalities.push((Rel::Le, parsed));
        } else if named(&head, ">=") || named(&head, ">") {
            if named(&head, ">") {
                it.warn_simple("SIMPLE-WARNING", "> constraints are deprecated in favor of >= ones due to misleading semantics.".into())?;
            }
            let mut parsed = rest.iter().map(|x| parse_expr(it, x)).collect::<LResult<Vec<Expr>>>()?;
            parsed.reverse();
            equalities.push((Rel::Le, parsed));
        } else if named(&head, "=") {
            let parsed = rest.iter().map(|x| parse_expr(it, x)).collect::<LResult<Vec<Expr>>>()?;
            equalities.push((Rel::Eq, parsed));
        } else if named(&head, "INTEGER") {
            union(&mut integer, &rest);
        } else if named(&head, "BOUNDS") {
            for entry in &rest {
                let invalid = |it: &mut Interp| parsing_error(it, format!("Invalid bounds entry {}", prin1_to_string(entry)));
                if !entry.is_list() {
                    return Err(it.type_error(entry.raw(), "LIST"));
                }
                let items = list_to_vec(it, entry.raw())?;
                let item = |i: usize| items.get(i).cloned().unwrap_or(Val::NIL);
                if item(0).is_symbol() {
                    if !(items.len() <= 2 && (item(1).is_nil() || item(1).is_number())) {
                        return Err(invalid(it));
                    }
                    add_bound(&mut bound_table, &item(0), (None, item(1).to_num()), None);
                } else {
                    if !(item(0).is_number() && item(1).is_symbol() && (item(2).is_nil() || item(2).is_number())) {
                        return Err(invalid(it));
                    }
                    add_bound(&mut bound_table, &item(1), (item(0).to_num(), item(2).to_num()), None);
                }
            }
        } else if named(&head, "BINARY") {
            union(&mut integer, &rest);
            for var in &rest {
                add_bound(&mut bound_table, var, (Some(Num::Fix(0)), Some(Num::Fix(1))), None);
            }
        } else {
            return Err(parsing_error(it, format!("{} is not a valid constraint", princ_to_string(&expr))));
        }
    }

    let mut simple: Vec<Constraint> = Vec::new();
    let constant = constant_sym();
    for (rel, sides) in &equalities {
        // A chain a <= b <= c is a <= b and b <= c.
        for pair in sides.windows(2) {
            let lin = sum_exprs(&[pair[0].clone(), scale(&pair[1], &Num::Fix(-1))]);
            let constant_term = lin.iter().find(|(k, _)| k.raw() == constant.raw()).map(|(_, c)| c.clone()).unwrap_or(Num::Fix(0));
            let rhs = constant_term.neg();
            let sum: Expr = lin.into_iter().filter(|(k, _)| k.raw() != constant.raw()).collect();
            if sum.len() == 1 {
                // A constraint on one variable is a bound.
                let (var, coef) = &sum[0];
                let value = div(it, &rhs, coef)?;
                let new = if *rel == Rel::Eq {
                    (Some(value.clone()), Some(value))
                } else if !greater(coef, &Num::Fix(0)) {
                    (Some(value), None)
                } else {
                    (None, Some(value))
                };
                // Without a previous bound, the implicit one applies.
                add_bound(&mut bound_table, var, new, Some(Num::Fix(0)));
            } else if *rel == Rel::Eq {
                simple.push(Constraint { rel: Rel::Eq, sum, rhs });
            } else if !less(&rhs, &Num::Fix(0)) {
                simple.push(Constraint { rel: Rel::Le, sum, rhs });
            } else {
                simple.push(Constraint { rel: Rel::Ge, sum: scale(&sum, &Num::Fix(-1)), rhs: rhs.neg() });
            }
        }
    }
    for (var, (lb, ub)) in &bound_table.entries {
        if let (Some(lb), Some(ub)) = (lb, ub)
            && less(ub, lb)
        {
            let shown = |n: &Num| princ_to_string(&Val::from_num(n.clone()));
            return Err(it.err(
                "INVALID-BOUNDS-ERROR",
                format!("The bounds for variable {} are invalid. Upper bound={}, Lower bound={}", princ_to_string(var), shown(ub), shown(lb)),
            ));
        }
    }
    // (hash-table-alist bound-table)
    Ok(Parsed { constraints: simple, integer, bounds: bound_table.entries.into_iter().rev().collect() })
}

/// `parse-linear-problem`
pub fn parse_linear_problem(it: &mut Interp, objective_exp: &Val, constraints: &Val) -> LResult<Problem> {
    let named = |v: &Val, name: &str| v.as_symbol().is_some_and(|s| !s.is_keyword() && s.name() == name);
    let first = |v: &Val| if v.is_cons() { v.car() } else { Val::NIL };
    let mut objective_var_p = named(&first(objective_exp), "=");
    let mut objective = if objective_var_p { objective_exp.caddr() } else { objective_exp.clone() };
    let mut objective_var = if objective_var_p { objective_exp.cadr() } else { Val::sym(Symbol::gensym("Z")) };
    if !objective_var_p && objective.is_cons() {
        let second = objective.cadr();
        if second.is_cons() && named(&second.car(), "=") {
            objective_var = second.cadr();
            objective = Val::list(&[objective.car(), second.caddr()]);
            objective_var_p = true;
        }
    }
    let _ = objective_var_p;
    let ty = first(&objective);
    if !(named(&ty, "MIN") || named(&ty, "MAX")) {
        return Err(parsing_error(
            it,
            format!("{} is neither min nor max in objective function {}", princ_to_string(&ty), princ_to_string(&objective)),
        ));
    }
    let objective_func = parse_expr(it, &objective.cadr())?;
    let parsed = parse_constraints(it, constraints)?;
    // All the variables referenced.
    let mut var_set: Table<()> = Table::new();
    for (var, _) in &objective_func {
        var_set.set(var, ());
    }
    for var in &parsed.integer {
        var_set.set(var, ());
    }
    for (var, _) in &parsed.bounds {
        var_set.set(var, ());
    }
    for c in &parsed.constraints {
        for (var, _) in &c.sum {
            var_set.set(var, ());
        }
    }
    // (hash-table-keys var-set)
    let vars: Vec<Val> = var_set.entries.into_iter().rev().map(|(k, _)| k).collect();
    Ok(Problem {
        max: named(&ty, "MAX"),
        vars,
        objective_var,
        objective_func,
        integer_vars: parsed.integer,
        var_bounds: parsed.bounds,
        constraints: parsed.constraints,
    })
}

// ----- the simplex method (the library's `simplex`)

/// How a variable of the problem maps to columns of the tableau.
#[derive(Clone)]
enum Mapping {
    /// The column holds the variable less its lower bound.
    Positive(usize, Num),
    /// The column holds the upper bound less the variable.
    Negative(usize, Num),
    /// The variable is the difference of this column and the next.
    Signed(usize),
}

struct Tableau {
    /// Is the problem of this tableau a maximisation?
    max: bool,
    /// The objective variable of the problem of this tableau, if it has a name.
    objective_var: Option<Val>,
    matrix: Vec<Num>,
    cols: usize,
    basis: Vec<usize>,
    var_count: usize,
    constraint_count: usize,
    factor: Num,
}

impl Tableau {
    #[inline(always)]
    fn at(&self, r: usize, c: usize) -> &Num {
        &self.matrix[r * self.cols + c]
    }
    #[inline(always)]
    fn set(&mut self, r: usize, c: usize, v: Num) {
        self.matrix[r * self.cols + c] = v;
    }
    fn objective_value(&self) -> &Num {
        self.at(self.constraint_count, self.var_count)
    }
}

type Mappings = HashMap<Key, Mapping>;

/// The ways solving can fail.
enum Fail {
    Infeasible,
    Unwind(Unwind),
}

impl From<Unwind> for Fail {
    fn from(u: Unwind) -> Fail {
        Fail::Unwind(u)
    }
}

enum Built {
    One(Tableau),
    /// The trivial basis is not feasible: a tableau with artificial
    /// variables to find a basis for the real one.
    TwoPhase(Tableau, Tableau),
}

fn missing_mapping(it: &mut Interp) -> Unwind {
    it.error("NIL fell through ECASE expression. Wanted one of (POSITIVE NEGATIVE SIGNED).")
}

/// `build-tableau`
fn build_tableau(it: &mut Interp, problem: &Problem, instance_constraints: &[Constraint], factor: &Num) -> LResult<(Built, Mappings)> {
    let mut constraints: Vec<Constraint> = instance_constraints.to_vec();
    let num_problem_vars = problem.vars.len();
    let mut mappings: Mappings = HashMap::new();
    let bound_of = |var: &Val| problem.var_bounds.iter().find(|(v, _)| raw_eql(v.raw(), var.raw())).map(|(_, b)| b);

    if constraints.is_empty() {
        // No constraints: max or min out each variable in a trivial tableau.
        let n = num_problem_vars;
        let cols = n + 1;
        let mut matrix = vec![Num::Fix(0); (n + 1) * cols];
        let mut objective_value = Num::Fix(0);
        let basis: Vec<usize> = (0..n).collect();
        for (i, var) in problem.vars.iter().enumerate() {
            let coef = match problem.objective_func.iter().find(|(v, _)| raw_eql(v.raw(), var.raw())) {
                Some((_, c)) => c.clone(),
                None => return Err(it.type_error(NIL, "REAL")),
            };
            let bound = bound_of(var);
            matrix[i * cols + i] = Num::Fix(1);
            let nonnegative = !less(&coef, &Num::Fix(0));
            let limit = if nonnegative == problem.max { bound.and_then(|b| b.1.clone()) } else { bound.and_then(|b| b.0.clone()) };
            match limit {
                Some(limit) => {
                    objective_value = objective_value.add(&coef.mul(&limit));
                    mappings.insert(Key(var.clone()), Mapping::Positive(i, limit));
                }
                None => return Err(it.err("UNBOUNDED-PROBLEM-ERROR", "Problem is unbounded")),
            }
        }
        matrix[n * cols + n] = objective_value;
        let t = Tableau {
            max: problem.max,
            objective_var: Some(problem.objective_var.clone()),
            matrix,
            cols,
            basis,
            var_count: n,
            constraint_count: n,
            factor: factor.clone(),
        };
        return Ok((Built::One(t), mappings));
    }

    let mut num_problem_var_cols = num_problem_vars;
    let mut column = 0;
    for var in &problem.vars {
        let mapping = match bound_of(var) {
            None => Mapping::Positive(column, Num::Fix(0)),
            Some((Some(lb), Some(ub))) => {
                // The upper bound becomes a constraint, at the front.
                let one = vec![(var.clone(), Num::Fix(1))];
                let c = if !less(ub, &Num::Fix(0)) {
                    Constraint { rel: Rel::Le, sum: one, rhs: ub.clone() }
                } else {
                    Constraint { rel: Rel::Ge, sum: one, rhs: ub.neg() }
                };
                constraints.insert(0, c);
                Mapping::Positive(column, lb.clone())
            }
            Some((Some(lb), None)) => Mapping::Positive(column, lb.clone()),
            Some((None, Some(ub))) => Mapping::Negative(column, ub.clone()),
            Some((None, None)) => {
                let m = Mapping::Signed(column);
                column += 1;
                num_problem_var_cols += 1;
                m
            }
        };
        mappings.insert(Key(var.clone()), mapping);
        column += 1;
    }

    let num_constraints = constraints.len();
    let num_slack = constraints.iter().filter(|c| c.rel != Rel::Eq).count();
    let num_cols = num_problem_var_cols + num_slack + 1;
    let mut matrix = vec![Num::Fix(0); (num_constraints + 1) * num_cols];
    let mut basis = vec![0usize; num_constraints];
    // Latest first, as the original pushes them.
    let mut artificial_rows: Vec<usize> = Vec::new();
    let rhs_col = num_cols - 1;
    let mut col_offset = 0;
    for (row, constraint) in constraints.iter().enumerate() {
        let base = row * num_cols;
        matrix[base + rhs_col] = constraint.rhs.clone();
        for (var, coef) in &constraint.sum {
            match mappings.get(&Key(var.clone())) {
                Some(Mapping::Positive(col, lb)) => {
                    matrix[base + col] = coef.clone();
                    matrix[base + rhs_col] = matrix[base + rhs_col].sub(&coef.mul(lb));
                }
                Some(Mapping::Negative(col, ub)) => {
                    matrix[base + col] = coef.neg();
                    matrix[base + rhs_col] = matrix[base + rhs_col].sub(&coef.mul(ub));
                }
                Some(Mapping::Signed(col)) => {
                    matrix[base + col] = coef.clone();
                    matrix[base + col + 1] = coef.neg();
                }
                None => return Err(missing_mapping(it)),
            }
        }
        // Make sure the right-hand side is not negative.
        let mut rel = constraint.rel;
        if less(&matrix[base + rhs_col], &Num::Fix(0)) {
            for col in 0..num_cols {
                matrix[base + col] = matrix[base + col].neg();
            }
            rel = match rel {
                Rel::Le => Rel::Ge,
                Rel::Ge => Rel::Le,
                Rel::Eq => Rel::Eq,
            };
        }
        // The slack variable.
        match rel {
            Rel::Le => {
                matrix[base + num_problem_var_cols + col_offset] = Num::Fix(1);
                basis[row] = num_problem_var_cols + col_offset;
                col_offset += 1;
            }
            Rel::Ge => {
                artificial_rows.insert(0, row);
                matrix[base + num_problem_var_cols + col_offset] = Num::Fix(-1);
                basis[row] = num_cols;
                col_offset += 1;
            }
            Rel::Eq => {
                artificial_rows.insert(0, row);
                basis[row] = num_cols;
            }
        }
    }
    // The objective row.
    let obj = num_constraints * num_cols;
    for (var, coef) in &problem.objective_func {
        match mappings.get(&Key(var.clone())) {
            Some(Mapping::Positive(col, lb)) => {
                matrix[obj + col] = coef.neg();
                matrix[obj + rhs_col] = matrix[obj + rhs_col].add(&coef.mul(lb));
            }
            Some(Mapping::Negative(col, ub)) => {
                matrix[obj + col] = coef.clone();
                matrix[obj + rhs_col] = matrix[obj + rhs_col].add(&coef.mul(ub));
            }
            Some(Mapping::Signed(col)) => {
                matrix[obj + col] = coef.neg();
                matrix[obj + col + 1] = coef.clone();
            }
            None => return Err(missing_mapping(it)),
        }
    }

    let art = if artificial_rows.is_empty() {
        None
    } else {
        let num_art = artificial_rows.len();
        let num_art_cols = num_cols + num_art;
        let mut art_matrix = vec![Num::Fix(0); (num_constraints + 1) * num_art_cols];
        let mut art_basis = basis.clone();
        for (i, &row) in artificial_rows.iter().enumerate() {
            art_basis[row] = num_cols - 1 + i;
            art_matrix[row * num_art_cols + num_cols - 1 + i] = Num::Fix(1);
        }
        let is_art: Vec<bool> = (0..num_constraints).map(|r| artificial_rows.contains(&r)).collect();
        // Copy the coefficients; the objective is the sum of the artificial rows.
        for c in 0..num_cols - 1 {
            let mut sum = Num::Fix(0);
            for r in 0..num_constraints {
                let x = matrix[r * num_cols + c].clone();
                if is_art[r] {
                    sum = sum.add(&x);
                }
                art_matrix[r * num_art_cols + c] = x;
            }
            art_matrix[num_constraints * num_art_cols + c] = sum;
        }
        // Copy the right-hand sides.
        let c = num_art_cols - 1;
        let mut sum = Num::Fix(0);
        for r in 0..num_constraints {
            let x = matrix[r * num_cols + num_cols - 1].clone();
            if is_art[r] {
                sum = sum.add(&x);
            }
            art_matrix[r * num_art_cols + c] = x;
        }
        art_matrix[num_constraints * num_art_cols + c] = sum;
        Some(Tableau {
            // The artificial problem is a minimisation.
            max: false,
            objective_var: None,
            matrix: art_matrix,
            cols: num_art_cols,
            basis: art_basis,
            var_count: num_cols - 1 + num_art,
            constraint_count: num_constraints,
            factor: factor.clone(),
        })
    };
    let main = Tableau {
        max: problem.max,
        objective_var: Some(problem.objective_var.clone()),
        matrix,
        cols: num_cols,
        basis,
        var_count: num_cols - 1,
        constraint_count: num_constraints,
        factor: factor.clone(),
    };
    Ok((
        match art {
            Some(art) => Built::TwoPhase(art, main),
            None => Built::One(main),
        },
        mappings,
    ))
}

/// `n-pivot-row`
fn pivot_row(it: &mut Interp, t: &mut Tableau, entering_col: usize, changing_row: usize) -> LResult<()> {
    let cols = t.cols;
    let rows = t.matrix.len() / cols;
    let base = changing_row * cols;
    let row_scale = t.matrix[base + entering_col].clone();
    for c in 0..cols {
        t.matrix[base + c] = div(it, &t.matrix[base + c], &row_scale)?;
    }
    let pivot: Vec<Num> = t.matrix[base..base + cols].to_vec();
    for r in 0..rows {
        if r == changing_row {
            continue;
        }
        let rb = r * cols;
        let scale = t.matrix[rb + entering_col].clone();
        for c in 0..cols {
            t.matrix[rb + c] = t.matrix[rb + c].sub(&scale.mul(&pivot[c]));
        }
    }
    t.basis[changing_row] = entering_col;
    Ok(())
}

/// `find-entering-column`: the column to add to the basis.
fn find_entering_column(it: &mut Interp, t: &Tableau) -> LResult<Option<usize>> {
    if t.var_count == 0 {
        return Err(it.type_error(NIL, "INTEGER"));
    }
    let row = t.constraint_count;
    let mut col = 0;
    for i in 1..t.var_count {
        let better = if t.max { less(t.at(row, i), t.at(row, col)) } else { greater(t.at(row, i), t.at(row, col)) };
        if better {
            col = i;
        }
    }
    let tolerance = div(it, &t.factor, &Num::Fix(8))?;
    let zero = Num::Fix(0);
    let improves = if t.max { fp_lt(t.at(row, col), &zero, &tolerance) } else { fp_gt(t.at(row, col), &zero, &tolerance) };
    Ok(if improves { Some(col) } else { None })
}

/// `find-pivoting-row`: the row whose variable leaves the basis.
fn find_pivoting_row(it: &mut Interp, t: &Tableau, entering_col: usize) -> LResult<Option<usize>> {
    let tolerance = div(it, &t.factor, &Num::Fix(2))?;
    let zero = Num::Fix(0);
    let mut best: Option<(usize, Num)> = None;
    for i in 0..t.constraint_count {
        if fp_lt(&zero, t.at(i, entering_col), &tolerance) {
            let ratio = div(it, t.at(i, t.var_count), t.at(i, entering_col))?;
            match &best {
                Some((_, least)) if !less(&ratio, least) => {}
                _ => best = Some((i, ratio)),
            }
        }
    }
    Ok(best.map(|(i, _)| i))
}

/// `n-solve-tableau` for one tableau.
fn solve_one(it: &mut Interp, t: &mut Tableau) -> LResult<()> {
    while let Some(entering) = find_entering_column(it, t)? {
        match find_pivoting_row(it, t, entering)? {
            Some(row) => pivot_row(it, t, entering, row)?,
            None => return Err(it.err("UNBOUNDED-PROBLEM-ERROR", "Problem is unbounded")),
        }
    }
    Ok(())
}

/// `n-solve-tableau`
fn solve_tableau(it: &mut Interp, built: Built) -> Result<Tableau, Fail> {
    let (mut art, mut main) = match built {
        Built::One(mut t) => {
            solve_one(it, &mut t)?;
            return Ok(t);
        }
        Built::TwoPhase(art, main) => (art, main),
    };
    solve_one(it, &mut art)?;
    if !fp_eq(&Num::Fix(0), art.objective_value(), &art.factor) {
        return Err(Fail::Infeasible);
    }
    let num_vars = main.var_count;
    let num_art_vars = art.var_count;
    let num_constraints = main.constraint_count;

    // All artificial variables must be out of the basis.  Degeneracy allows
    // one to be zero and still in it.
    for i in 0..art.basis.len() {
        let basis_col = art.basis[i];
        if basis_col >= num_vars {
            if !is_zero(art.at(i, num_art_vars)) {
                return Err(Fail::Unwind(it.error(format!("Artificial variable {} still non-zero", basis_col))));
            }
            // A variable outside the basis with a nonzero in this row.
            let new_col = (0..num_vars).find(|&j| !is_zero(art.at(i, j)) && !art.basis.contains(&j));
            match new_col {
                Some(j) => pivot_row(it, &mut art, j, i)?,
                None => return Err(Fail::Unwind(it.error("Artificial variable still in basis and cannot be replaced"))),
            }
        }
    }

    // Copy the coefficients and right-hand sides.
    for row in 0..num_constraints {
        for col in 0..num_vars {
            let x = art.at(row, col).clone();
            main.set(row, col, x);
        }
        let x = art.at(row, num_art_vars).clone();
        main.set(row, num_vars, x);
    }
    // Make the basis columns and the objective row match.
    for i in 0..art.basis.len() {
        let basis_col = art.basis[i];
        main.basis[i] = basis_col;
        let scale = main.at(num_constraints, basis_col).clone();
        if !is_zero(&scale) {
            for col in 0..=num_vars {
                let x = main.at(num_constraints, col).sub(&scale.mul(main.at(i, col)));
                main.set(num_constraints, col, x);
            }
        }
    }
    solve_one(it, &mut main)?;
    Ok(main)
}

/// `tableau-variable`
fn tableau_variable(it: &mut Interp, t: &Tableau, mappings: &Mappings, var: &Val) -> LResult<Num> {
    if t.objective_var.as_ref().is_some_and(|z| z.raw() == var.raw()) {
        return Ok(t.objective_value().clone());
    }
    let value = |col: usize| -> Option<&Num> { t.basis.iter().position(|b| *b == col).map(|idx| t.at(idx, t.var_count)) };
    match mappings.get(&Key(var.clone())) {
        None => Err(it.error(format!("{} is not a variable in the tableau", prin1_to_string(var)))),
        Some(Mapping::Positive(col, lb)) => Ok(lb.add(value(*col).unwrap_or(&Num::Fix(0)))),
        Some(Mapping::Negative(col, ub)) => Ok(match value(*col) {
            Some(x) => ub.add(&x.neg()),
            None => ub.add(&Num::Fix(0)),
        }),
        Some(Mapping::Signed(col)) => Ok(value(*col).unwrap_or(&Num::Fix(0)).sub(value(*col + 1).unwrap_or(&Num::Fix(0)))),
    }
}

pub struct Solution {
    tableau: Tableau,
    mappings: Mappings,
    pub objective_value: Num,
}

/// `violated-integer-constraint`: a variable that must be an integer and is not.
fn violated_integer_constraint(it: &mut Interp, problem: &Problem, t: &Tableau, mappings: &Mappings) -> LResult<Option<(Val, Num)>> {
    for var in &problem.integer_vars {
        let value = tableau_variable(it, t, mappings, var)?;
        if !value.is_integer() {
            return Ok(Some((var.clone(), value)));
        }
    }
    Ok(None)
}

/// `simplex-solver`: branch and bound over the simplex method.
pub fn solve_problem(it: &mut Interp, problem: &Problem) -> LResult<Solution> {
    let factor = Num::Fix(1024);
    let mut current: Option<Solution> = None;
    // Each entry is the constraints a branch adds to the problem.
    let mut stack: Vec<Vec<Constraint>> = vec![Vec::new()];
    // Is the new value better than the best so far?
    let improves = |best: &Num, value: &Num| if problem.max { less(best, value) } else { greater(best, value) };
    while let Some(entry) = stack.pop() {
        // (append extra-constraints (problem-constraints problem))
        let constraints: Vec<Constraint> = entry.iter().cloned().chain(problem.constraints.iter().cloned()).collect();
        let (built, mappings) = build_tableau(it, problem, &constraints, &factor)?;
        let tab = match solve_tableau(it, built) {
            Ok(tab) => tab,
            // An infeasible leaf.
            Err(Fail::Infeasible) => continue,
            Err(Fail::Unwind(u)) => return Err(u),
        };
        let violated = violated_integer_constraint(it, problem, &tab, &mappings)?;
        let value = tab.objective_value().clone();
        match violated {
            // This branch cannot contain the optimal solution.
            Some(_) if current.as_ref().is_some_and(|c| !improves(&c.objective_value, &value)) => {}
            // Not integral, but not hopeless: branch on the variable.
            Some((var, x)) => {
                let one = Num::Fix(1);
                let floor = x.floor(&one).map_err(|e| num_err(it, e))?.0;
                let ceiling = x.ceiling(&one).map_err(|e| num_err(it, e))?.0;
                let mut below = vec![Constraint { rel: Rel::Le, sum: vec![(var.clone(), Num::Fix(1))], rhs: floor }];
                below.extend(entry.iter().cloned());
                let mut above = vec![Constraint { rel: Rel::Ge, sum: vec![(var, Num::Fix(1))], rhs: ceiling }];
                above.extend(entry.iter().cloned());
                // The stack is a list in the original: the first is taken next.
                stack.push(above);
                stack.push(below);
            }
            None => {
                if current.as_ref().is_none_or(|c| improves(&c.objective_value, &value)) {
                    current = Some(Solution { tableau: tab, mappings, objective_value: value });
                }
            }
        }
    }
    match current {
        Some(solution) => Ok(solution),
        None => Err(it.err("INFEASIBLE-PROBLEM-ERROR", "Problem has no feasible region")),
    }
}

/// `solution-variable`
pub fn solution_variable(it: &mut Interp, solution: &Solution, var: &Val) -> LResult<Num> {
    tableau_variable(it, &solution.tableau, &solution.mappings, var)
}
