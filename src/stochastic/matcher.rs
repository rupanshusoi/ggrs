//! The pattern-match compiler.
//!
//! `do-match*` compiles `(PAT BODY...)` clauses into one decision tree; it is
//! used for the left-hand sides of all the rules of a rule set at once, and for
//! the clauses of analyses.  It is also a partial evaluator: a subject of the
//! form `(term TMPL)` — the right-hand side of a rule, whose shape is known when
//! the rule set is compiled — is matched at expansion time, so the analyses of
//! a candidate rewrite are computed without building the candidate.
//!
//! These are the macros of the original's `match.lisp`, expander for expander:
//! the decision trees come out the same, and with them the order in which
//! candidate rewrites are enumerated and their weights summed.  They are
//! ordinary macros of the embedded Lisp, written in Rust.

use crate::interp::{Interp, LResult};
use crate::macros::define_macro;
use crate::printer::{prin1_to_string, princ_to_string};
use crate::symbol::{Symbol, syms};
use crate::value::*;
use crate::walker::{Env, tmpl};

pub fn var_p(v: &Val) -> bool {
    v.as_symbol().is_some_and(|s| s.is_var())
}

pub fn seq_var_p(v: &Val) -> bool {
    v.as_symbol().is_some_and(|s| s.is_seq_var())
}

fn quote(v: Val) -> Val {
    Val::list(&[Val::sym(syms().quote), v])
}

fn ensure_car(v: &Val) -> Val {
    if v.is_cons() { v.car() } else { v.clone() }
}

fn ensure_list(v: &Val) -> Val {
    if v.is_list() { v.clone() } else { Val::list(std::slice::from_ref(v)) }
}

/// `gensym-1`: a fresh symbol that still reads as the same kind of variable.
fn gensym_1(it: &mut Interp, thing: &Val) -> Val {
    Val::sym(it.gensym(&princ_to_string(thing)))
}

pub fn term_form_p(it: &mut Interp, form: &Val) -> LResult<bool> {
    if form.is_cons() && form.car().is_sym(syms().term) {
        if form.list_len() == 2 {
            return Ok(true);
        }
        return Err(it.error(format!("Illegal term form: {}", prin1_to_string(form))));
    }
    Ok(false)
}

/// Try to expand `form` to `(term ...)` in `env` and normalize it to `(term
/// (fsym args...))`.  `(term ?var)` normalizes to the bare `?var`.
pub fn resolve_term_form(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let mut cur = form.clone();
    loop {
        if !term_form_p(it, &cur)? {
            let (next, expanded) = it.macroexpand_1(&cur, env)?;
            if !expanded {
                return Ok(cur);
            }
            cur = next;
            continue;
        }
        let x = cur.cadr();
        if var_p(&x) {
            return Ok(x);
        }
        if !x.is_cons() {
            return Ok(Val::list(&[Val::sym(syms().term), Val::list(&[x])]));
        }
        return Ok(cur);
    }
}

pub fn expand_to_term_form_p(it: &mut Interp, form: &Val, env: &Env) -> LResult<bool> {
    let resolved = resolve_term_form(it, form, env)?;
    term_form_p(it, &resolved)
}

/// A subject after `resolve-term-form`: a variable, or the function symbol and
/// the arguments of a `(term (fsym args...))` form.
enum Subject {
    Dynamic,
    Static(Val, Vec<Val>),
}

fn classify(it: &mut Interp, subject: &Val, env: &Env, who: &str) -> LResult<Subject> {
    let resolved = resolve_term_form(it, subject, env)?;
    if resolved.is_symbol() {
        return Ok(Subject::Dynamic);
    }
    if term_form_p(it, &resolved)? {
        let t = resolved.cadr();
        return Ok(Subject::Static(t.car(), t.cdr().to_vec()));
    }
    Err(it.error(format!("{}: the subject {} is neither a variable nor a term form.", who, prin1_to_string(subject))))
}

fn collect_vars(tree: &Val, out: &mut Vec<Val>) {
    let mut cur = tree.clone();
    while cur.is_cons() {
        collect_vars(&cur.car(), out);
        cur = cur.cdr();
    }
    if var_p(&cur) && !out.contains(&cur) {
        out.push(cur);
    }
}

fn sublis(renames: &[(Val, Val)], tree: &Val) -> Val {
    if tree.is_cons() {
        return Val::cons(sublis(renames, &tree.car()), sublis(renames, &tree.cdr()));
    }
    match renames.iter().find(|(old, _)| old == tree) {
        Some((_, new)) => new.clone(),
        None => tree.clone(),
    }
}

/// `(do-match* offset category subject (pat body...)...)`
fn m_do_match(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let args = form.cdr();
    let (offset, category, clauses) = (args.car(), args.cadr(), args.cdddr());
    let subject = resolve_term_form(it, &args.caddr(), env)?;
    // Rename the variables of a static subject to avoid capture.
    let (bindings, subject) = if term_form_p(it, &subject)? {
        let mut vars = Vec::new();
        collect_vars(&subject, &mut vars);
        let mut renames = Vec::new();
        for var in vars {
            let new = gensym_1(it, &var);
            renames.push((var, new));
        }
        let bindings = Val::list_from(renames.iter().map(|(old, new)| Val::list(&[new.clone(), old.clone()])));
        (bindings, sublis(&renames, &subject))
    } else {
        let var = Val::sym(it.gensym("SUBJECT"));
        (Val::list(&[Val::list(&[var.clone(), subject])]), var)
    };
    let mut rows = ListBuilder::new();
    for clause in clauses.iter() {
        let (pat, body) = decompose_consistency_check(it, &clause.car(), &clause.cdr());
        rows.push(Val::list(&[pat, body]));
    }
    Ok(tmpl(
        "(let $0 (symbol-macrolet ((%offset% $1)) (%do-match* $2 ($3) $@4)))",
        &[bindings, offset, category, subject, rows.finish()],
    ))
}

/// Rename the repeated variables of `pat` apart and wrap `body` in the checks
/// that the renamed occurrences are equal.
fn decompose_consistency_check(it: &mut Interp, pat: &Val, body: &Val) -> (Val, Val) {
    struct State {
        vars: Vec<Val>,
        checks: Vec<Val>,
    }
    fn process_var(it: &mut Interp, st: &mut State, var: Val) -> Val {
        if st.vars.contains(&var) {
            let new = gensym_1(it, &var);
            let test = if seq_var_p(&var) { "(seq-equal $0 $1 %offset%)" } else { "(node-equal $0 $1 %offset%)" };
            st.checks.push(tmpl(test, &[var, new.clone()]));
            new
        } else {
            st.vars.push(var.clone());
            var
        }
    }
    fn process(it: &mut Interp, st: &mut State, pat: &Val) -> Val {
        if pat.is_cons() {
            let head = pat.car();
            let head = if var_p(&head) { process_var(it, st, head) } else { head };
            let mut rest = ListBuilder::new();
            for p in pat.cdr().iter() {
                rest.push(process(it, st, &p));
            }
            Val::cons(head, rest.finish())
        } else if var_p(pat) {
            process_var(it, st, pat.clone())
        } else {
            pat.clone()
        }
    }
    let mut st = State { vars: Vec::new(), checks: Vec::new() };
    let pat = process(it, &mut st, pat);
    // The original accumulates the checks with PUSH.
    st.checks.reverse();
    (pat, tmpl("(when (and $@0) $@1)", &[Val::list(&st.checks), body.clone()]))
}

fn seq_var_pos(it: &mut Interp, args: &Val) -> LResult<Option<usize>> {
    let items = args.to_vec();
    let pos = items.iter().position(seq_var_p);
    if let Some(p) = pos
        && items[p + 1..].iter().any(seq_var_p)
    {
        return Err(it.error(format!("Multiple sequence variables in {}.", princ_to_string(args))));
    }
    Ok(pos)
}

struct Arity {
    fsym: Val,
    n_args: usize,
    seq_pos: Option<usize>,
}

fn fsym_arity_info(it: &mut Interp, pat: &Val) -> LResult<Arity> {
    if pat.is_cons() {
        Ok(Arity { fsym: pat.car(), n_args: pat.list_len() - 1, seq_pos: seq_var_pos(it, &pat.cdr())? })
    } else {
        Ok(Arity { fsym: pat.clone(), n_args: 0, seq_pos: None })
    }
}

/// `(%do-match* category (subject...) (pat... body)...)`: patterns are linear;
/// match the subjects simultaneously.
fn m_do_match_star(it: &mut Interp, form: &Val, _env: &Env) -> LResult<Val> {
    let category = form.cadr();
    let subjects = form.caddr();
    let pat_mat = form.cdddr();
    if pat_mat.is_nil() {
        return Ok(Val::NIL);
    }
    if subjects.is_nil() {
        let mut b = ListBuilder::new();
        b.push(Val::sym(syms().progn));
        for row in pat_mat.iter() {
            if row.list_len() != 1 {
                return Err(it.error(format!("%DO-MATCH*: malformed row {}", prin1_to_string(&row))));
            }
            b.push(row.car());
        }
        return Ok(b.finish());
    }
    let mut subjects = subjects.to_vec();
    if !(category.is_sym(Symbol::t()) || subjects.len() == 1) {
        return Err(it.error("CATEGORY only make sense for single subject."));
    }
    let mut rows: Vec<Vec<Val>> = pat_mat.iter().map(|r| r.to_vec()).collect();
    let ncols = subjects.len();
    if rows.iter().any(|r| r.len() != ncols + 1) {
        return Err(it.error(format!("%DO-MATCH*: malformed pattern matrix {}", prin1_to_string(&pat_mat))));
    }

    // Column selection: the column that tests the most patterns goes first.
    let tested: Vec<usize> = (0..ncols).map(|c| rows.iter().filter(|r| !var_p(&ensure_car(&r[c]))).count()).collect();
    let most = *tested.iter().max().unwrap();
    let selected = tested.iter().position(|n| *n == most).unwrap();
    subjects.swap(0, selected);
    for row in rows.iter_mut() {
        row.swap(0, selected);
    }
    let subject = subjects[0].clone();
    let rest = Val::list(&subjects[1..]);

    let (bind_rows, constructor_rows): (Vec<Vec<Val>>, Vec<Vec<Val>>) = rows.into_iter().partition(|r| var_p(&r[0]));

    let bind_form = if bind_rows.is_empty() {
        Val::NIL
    } else {
        let mut new_rows = ListBuilder::new();
        for row in &bind_rows {
            let n = row.len();
            let mut r = ListBuilder::new();
            for p in &row[1..n - 1] {
                r.push(p.clone());
            }
            r.push(tmpl("(symbol-macrolet (($0 $1)) $2)", &[row[0].clone(), subject.clone(), row[n - 1].clone()]));
            new_rows.push(r.finish());
        }
        tmpl("(%do-match* t $0 $@1)", &[rest.clone(), new_rows.finish()])
    };

    // Group the constructor rows by function symbol and arity.
    let mut groups: Vec<(Arity, Vec<Vec<Val>>)> = Vec::new();
    for row in constructor_rows {
        let info = fsym_arity_info(it, &row[0])?;
        match groups.iter_mut().find(|(g, _)| g.fsym.equal(&info.fsym) && g.n_args == info.n_args && g.seq_pos == info.seq_pos) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((info, vec![row])),
        }
    }
    let mut clauses = ListBuilder::new();
    for (_, rows) in &groups {
        let first = ensure_list(&rows[0][0]);
        let fsym = first.car();
        let mut arg_vars = ListBuilder::new();
        for pat in first.cdr().iter() {
            arg_vars.push(Val::sym(it.gensym(if seq_var_p(&pat) { "??ARGS" } else { "?ARG" })));
        }
        let arg_vars = arg_vars.finish();
        let mut new_rows = ListBuilder::new();
        for row in rows {
            let mut r = ListBuilder::new();
            r.extend(&ensure_list(&row[0]).cdr());
            for x in &row[1..] {
                r.push(x.clone());
            }
            new_rows.push(r.finish());
        }
        clauses.push(tmpl(
            "(($0 $@1) (%do-match* t ($@1 $@2) $@3))",
            &[fsym, arg_vars, rest.clone(), new_rows.finish()],
        ));
    }
    Ok(tmpl("(progn $0 (%do-match-1 $1 $2 $@3))", &[bind_form, category, subject, clauses.finish()]))
}

/// Merge the clauses that test the same function symbol, keeping their order.
fn merge_similar_clauses(clauses: Vec<(Val, Vec<Val>)>) -> Val {
    let mut merged: Vec<(Val, Vec<Val>)> = Vec::new();
    for (fsym, body) in clauses {
        match merged.iter_mut().find(|(f, _)| f.eql(&fsym)) {
            Some((_, b)) => b.extend(body),
            None => merged.push((fsym, body)),
        }
    }
    Val::list_from(merged.into_iter().map(|(fsym, body)| Val::cons(Val::list(&[fsym]), Val::list(&body))))
}

/// `(%do-match-1 category subject ((fsym var...) body...)...)`: one level of
/// function symbol and arity matching.
fn m_do_match_1(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let category = form.cadr();
    let subject = form.caddr();
    let mut compound: Vec<(Val, Vec<Val>)> = Vec::new();
    let mut constant: Vec<(Val, Vec<Val>)> = Vec::new();
    for clause in form.cdddr().iter() {
        let pat = clause.car();
        let body = clause.cdr();
        let Arity { fsym, n_args, seq_pos } = fsym_arity_info(it, &pat)?;
        if n_args > 0 {
            let check_form = match seq_pos {
                Some(_) => tmpl("(arity-check/static >= $0 $1)", &[subject.clone(), Val::from(n_args - 1)]),
                None => tmpl("(arity-check/static = $0 $1)", &[subject.clone(), Val::from(n_args)]),
            };
            let check = it.macroexpand(&check_form, env)?.0;
            if check.truthy() {
                let mut bindings = ListBuilder::new();
                for (i, var) in pat.cdr().iter().enumerate() {
                    let value = match seq_pos {
                        Some(p) if i == p => tmpl(
                            "(get-args-between/static $0 $1 $2)",
                            &[subject.clone(), Val::from(i), Val::from(n_args - i - 1)],
                        ),
                        Some(p) if i > p => {
                            tmpl("(get-arg-from-end/static $0 $1)", &[subject.clone(), Val::from(n_args - i - 1)])
                        }
                        _ => tmpl("(get-arg/static $0 $1)", &[subject.clone(), Val::from(i)]),
                    };
                    bindings.push(Val::list(&[var, value]));
                }
                let guarded = tmpl(
                    "(when $0 (let/static expand-to-term-form-p $1 (declare (ignorable $@2)) $@3))",
                    &[check, bindings.finish(), pat.cdr(), body.clone()],
                );
                compound.push((fsym.clone(), vec![guarded]));
            }
        }
        if n_args == 0 {
            constant.push((fsym.clone(), body.to_vec()));
        }
        // A single sequence variable also matches a constant, and binds NIL.
        if n_args == 1 && seq_pos.is_some() {
            constant.push((fsym, vec![tmpl("(symbol-macrolet (($0 nil)) $@1)", &[pat.cadr(), body])]));
        }
    }
    let any = !compound.is_empty() || !constant.is_empty();
    let compound = merge_similar_clauses(compound);
    let constant = merge_similar_clauses(constant);
    let name = category.as_symbol().map(|s| s.name()).unwrap_or("");
    Ok(match name {
        "T" => {
            if expand_to_term_form_p(it, &subject, env)? {
                tmpl("(progn (case/bind/constant $0 $@1) (case/bind/compound $0 $@2))", &[subject, constant, compound])
            } else if any {
                tmpl(
                    "(if (rose-node-p $0) (case/bind/compound $0 $@2) (case/bind/constant $0 $@1))",
                    &[subject, constant, compound],
                )
            } else {
                Val::NIL
            }
        }
        "CONSTANT" => tmpl("(case/bind/constant $0 $@1)", &[subject, constant]),
        "COMPOUND" => tmpl("(case/bind/compound $0 $@1)", &[subject, compound]),
        _ => {
            return Err(it.error(format!(
                "{} fell through ECASE expression. Wanted one of (T CONSTANT COMPOUND).",
                prin1_to_string(&category)
            )));
        }
    })
}

/// `(case/bind keyform clauses...)`: like CASE, but `((?var) ...)` clauses
/// run before everything else and bind `?var`.
fn m_case_bind(_it: &mut Interp, form: &Val, _env: &Env) -> LResult<Val> {
    let keyform = form.cadr();
    let mut bind_forms = ListBuilder::new();
    let mut real_cases = ListBuilder::new();
    for case in form.cddr().iter() {
        let key = case.car();
        if key.is_cons() && var_p(&key.car()) {
            bind_forms.push(tmpl(
                "(let (($0 $1)) (declare (ignorable $0)) $@2)",
                &[key.car(), keyform.clone(), case.cdr()],
            ));
        } else {
            real_cases.push(case);
        }
    }
    let (bind_forms, real_cases) = (bind_forms.finish(), real_cases.finish());
    Ok(match (bind_forms.truthy(), real_cases.truthy()) {
        (true, true) => tmpl("(progn $@0 (case $1 $@2))", &[bind_forms, keyform, real_cases]),
        (true, false) => tmpl("(progn $@0)", &[bind_forms]),
        (false, true) => tmpl("(case $0 $@1)", &[keyform, real_cases]),
        (false, false) => Val::NIL,
    })
}

/// `(case/bind/static fsym clauses...)`: like `case/bind`, decided now if `fsym` is a constant.
fn m_case_bind_static(_it: &mut Interp, form: &Val, _env: &Env) -> LResult<Val> {
    let fsym = form.cadr();
    let clauses = form.cddr();
    if var_p(&fsym) {
        return Ok(tmpl("(case/bind $0 $@1)", &[fsym, clauses]));
    }
    Ok(case_bind_static_constant(&fsym, &clauses))
}

fn case_bind_static_constant(fsym: &Val, clauses: &Val) -> Val {
    let mut b = ListBuilder::new();
    b.push(Val::sym(syms().progn));
    for c in clauses.iter() {
        let key = c.car().car();
        if key.eql(fsym) {
            b.extend(&c.cdr());
        } else if var_p(&key) {
            b.push(tmpl("(symbol-macrolet (($0 $1)) $@2)", &[key, quote(fsym.clone()), c.cdr()]));
        }
    }
    b.finish()
}

fn case_bind_static(fsym: &Val, clauses: &Val) -> Val {
    tmpl("(case/bind/static $0 $@1)", &[fsym.clone(), clauses.clone()])
}

/// `(case/bind/constant subject clauses...)`: the subject is an unboxed constant.
fn m_case_bind_constant(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let subject = form.cadr();
    let clauses = form.cddr();
    Ok(match classify(it, &subject, env, "CASE/BIND/CONSTANT")? {
        Subject::Dynamic => tmpl("(case/bind $0 $@1)", &[subject, clauses]),
        Subject::Static(fsym, args) => {
            if args.iter().all(seq_var_p) {
                tmpl("(unless (or $@0) $1)", &[Val::list(&args), case_bind_static(&fsym, &clauses)])
            } else {
                Val::NIL
            }
        }
    })
}

/// The items of an argument list: a sequence variable stands for its elements.
fn arg_items(args: &[Val]) -> Val {
    Val::list_from(args.iter().map(|a| if seq_var_p(a) { a.clone() } else { tmpl("(list (term $0))", std::slice::from_ref(a)) }))
}

/// `(case/bind/compound subject clauses...)`: the subject is a rose node.
///
/// Around a static subject it binds `%args%` and the macro `%ensure-args%`,
/// which builds the argument list of the subject on demand, once.
fn m_case_bind_compound(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let subject = form.cadr();
    let clauses = form.cddr();
    Ok(match classify(it, &subject, env, "CASE/BIND/COMPOUND")? {
        Subject::Dynamic => tmpl("(case/bind (rose-node-fsym $0) $@1)", &[subject, clauses]),
        Subject::Static(fsym, args) => {
            if args.is_empty() {
                return Ok(Val::NIL);
            }
            let inner = if args.iter().all(seq_var_p) {
                tmpl("(when (or $@0) $1)", &[Val::list(&args), case_bind_static(&fsym, &clauses)])
            } else {
                case_bind_static(&fsym, &clauses)
            };
            tmpl(
                "(let (%args%)
                   (declare (ignorable %args%))
                   (macrolet ((%ensure-args% () '(or %args% (setq %args% (append $@0)))))
                     $1))",
                &[arg_items(&args), inner],
            )
        }
    })
}

/// `(arity-check/static cmp subject n-args)`
fn m_arity_check_static(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let cmp = form.cadr();
    let subject = form.caddr();
    let n_args = form.cadddr();
    Ok(match classify(it, &subject, env, "ARITY-CHECK/STATIC")? {
        Subject::Dynamic => tmpl("($0 (n-variadic-slots %offset% $1) $2)", &[cmp, subject, n_args]),
        Subject::Static(_, args) => {
            let n = n_args.as_fixnum().unwrap_or(0);
            let (seq, normal): (Vec<&Val>, Vec<&Val>) = args.iter().partition(|a| seq_var_p(a));
            if seq.is_empty() {
                let holds = match cmp.as_symbol().map(|s| s.name()) {
                    Some("=") => args.len() as i64 == n,
                    Some(">=") => args.len() as i64 >= n,
                    _ => return Err(it.error(format!("ARITY-CHECK/STATIC: unknown comparison {}", prin1_to_string(&cmp)))),
                };
                Val::bool(holds)
            } else {
                let lengths = Val::list_from(seq.iter().map(|a| tmpl("(length $0)", &[(*a).clone()])));
                tmpl("($0 (+ $@1) $2)", &[cmp, lengths, Val::from(n - normal.len() as i64)])
            }
        }
    })
}

fn first_seq_var_pos(args: &[Val]) -> usize {
    args.iter().position(seq_var_p).unwrap_or(args.len())
}

fn last_seq_var_pos(args: &[Val]) -> i64 {
    args.iter().rposition(seq_var_p).map(|p| p as i64).unwrap_or(-1)
}

/// `(get-arg/static subject i)`
fn m_get_arg_static(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let subject = form.cadr();
    let i = form.caddr();
    Ok(match classify(it, &subject, env, "GET-ARG/STATIC")? {
        Subject::Dynamic => tmpl("(get-variadic-slot $0 %offset% $1)", &[i, subject]),
        Subject::Static(_, args) => {
            let k = i.as_fixnum().unwrap_or(0) as usize;
            if k < first_seq_var_pos(&args) {
                tmpl("(term $0)", &[args[k].clone()])
            } else {
                tmpl("(nth $0 (%ensure-args%))", &[i])
            }
        }
    })
}

/// `(get-arg-from-end/static subject from-end)`
fn m_get_arg_from_end_static(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let subject = form.cadr();
    let from_end = form.caddr();
    Ok(match classify(it, &subject, env, "GET-ARG-FROM-END/STATIC")? {
        Subject::Dynamic => tmpl("(variadic-slot-from-end $0 $1)", &[from_end, subject]),
        Subject::Static(_, args) => {
            let fe = from_end.as_fixnum().unwrap_or(0);
            let j = args.len() as i64 - (fe + 1);
            if j > last_seq_var_pos(&args) && j >= 0 {
                tmpl("(term $0)", &[args[j as usize].clone()])
            } else {
                tmpl("(nth (- (length (%ensure-args%)) $0) %args%)", &[Val::from(fe + 1)])
            }
        }
    })
}

/// `(get-args-between/static subject i from-end)`
fn m_get_args_between_static(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let subject = form.cadr();
    let i = form.caddr();
    let from_end = form.cadddr();
    Ok(match classify(it, &subject, env, "GET-ARGS-BETWEEN/STATIC")? {
        Subject::Dynamic => tmpl("(variadic-slots-between $0 $1 %offset% $2)", &[i, from_end, subject]),
        Subject::Static(_, args) => {
            let k = i.as_fixnum().unwrap_or(0);
            let fe = from_end.as_fixnum().unwrap_or(0);
            let j = args.len() as i64 - (fe + 1);
            if k <= first_seq_var_pos(&args) as i64 && last_seq_var_pos(&args) <= j && k <= j + 1 && k >= 0 {
                tmpl("(append $@0)", &[arg_items(&args[k as usize..(j + 1) as usize])])
            } else {
                tmpl("(subseq (%ensure-args%) $0 (- (length %args%) $1))", &[i, from_end])
            }
        }
    })
}

/// `(let/static constantp bindings body...)`: like LET, but a binding whose
/// value form satisfies `constantp` becomes a symbol macro.
fn m_let_static(it: &mut Interp, form: &Val, env: &Env) -> LResult<Val> {
    let pred = form.cadr();
    let body = form.cdddr();
    let builtin = pred.as_symbol().is_some_and(|s| s.name() == "EXPAND-TO-TERM-FORM-P");
    let mut fixed = ListBuilder::new();
    let mut dynamic = ListBuilder::new();
    for b in form.caddr().iter() {
        let value = b.cadr();
        let is_static = if builtin {
            expand_to_term_form_p(it, &value, env)?
        } else {
            it.apply(&pred, &[value.clone(), env.to_val()])?.truthy()
        };
        if is_static {
            fixed.push(Val::list(&[b.car(), value]));
        } else {
            dynamic.push(b);
        }
    }
    let (fixed, dynamic) = (fixed.finish(), dynamic.finish());
    Ok(match (fixed.truthy(), dynamic.truthy()) {
        (true, true) => tmpl("(symbol-macrolet $0 (let $1 $@2))", &[fixed, dynamic, body]),
        (true, false) => tmpl("(symbol-macrolet $0 $@1)", &[fixed, body]),
        _ => tmpl("(let $0 $@1)", &[dynamic, body]),
    })
}

pub fn install(it: &mut Interp) {
    define_macro(it, "DO-MATCH*", m_do_match);
    define_macro(it, "%DO-MATCH*", m_do_match_star);
    define_macro(it, "%DO-MATCH-1", m_do_match_1);
    define_macro(it, "CASE/BIND", m_case_bind);
    define_macro(it, "CASE/BIND/STATIC", m_case_bind_static);
    define_macro(it, "CASE/BIND/CONSTANT", m_case_bind_constant);
    define_macro(it, "CASE/BIND/COMPOUND", m_case_bind_compound);
    define_macro(it, "ARITY-CHECK/STATIC", m_arity_check_static);
    define_macro(it, "GET-ARG/STATIC", m_get_arg_static);
    define_macro(it, "GET-ARG-FROM-END/STATIC", m_get_arg_from_end_static);
    define_macro(it, "GET-ARGS-BETWEEN/STATIC", m_get_args_between_static);
    define_macro(it, "LET/STATIC", m_let_static);
    it.define_native("EXPAND-TO-TERM-FORM-P", |it, a| {
        let env = a.get(1).map(|e| Env::from_val(&Val::from_borrowed(*e))).unwrap_or_default();
        Ok(Val::bool(expand_to_term_form_p(it, &Val::from_borrowed(a[0]), &env)?))
    });
    it.define_native("VAR-P", |_, a| Ok(Val::bool(a.first().is_some_and(|x| var_p(&Val::from_borrowed(*x))))));
    it.define_native("SEQ-VAR-P", |_, a| Ok(Val::bool(a.first().is_some_and(|x| seq_var_p(&Val::from_borrowed(*x))))));
}
