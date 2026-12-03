//! Compiling a rule set.
//!
//! A rule set, a cost analysis, a proxy cost and further analyses compile to
//! four functions (the original's `compute-rule-set-lambda`):
//!
//! * `finalize-node` fills in a freshly built node: its analyses, the number
//!   of rewrites available in its subtree and their total weight;
//! * `sample-inf-temp` and `sample-fin-temp` pick one of the rewrites of a
//!   node, uniformly or by weight, and build the rewritten node;
//! * `get-cost` reads the cost of a node.
//!
//! The functions are generated as Lisp forms around `do-match*`, with the rule
//! bodies and analysis clauses (arbitrary Lisp) spliced in, then walked like any
//! other code.  Compiled rule sets are cached under the same key as the
//! original: the rules themselves, the analyses and their definitions, so that
//! redefining any of them compiles afresh.

use super::matcher::{expand_to_term_form_p, seq_var_p, var_p};
use super::node::ARGS_OFFSET;
use crate::interp::{Closure, Interp, LResult};
use crate::printer::prin1_to_string;
use crate::symbol::{Symbol, syms};
use crate::types::{TypeSpec, parse_type, subtypep};
use crate::value::*;
use crate::walker::{Entry, Env, NativeMacro, tmpl};
use std::cell::RefCell;
use std::rc::Rc;

pub const INF_COST: i64 = 10_000_000_000;

pub struct CompiledRuleSet {
    /// Vector index of the first argument of a node: 3 + the number of analyses.
    pub offset: usize,
    pub finalize: Val,
    pub sample_inf: Val,
    pub sample_fin: Val,
    pub get_cost: Val,
    /// The declared types of the analyses, in the order of their slots.
    slot_types: Vec<Rc<TypeSpec>>,
    /// The same functions as machine code, where they could be compiled.
    jit: RefCell<Option<Rc<super::jit::JitCode>>>,
}

impl CompiledRuleSet {
    fn compile_jit(&self, it: &mut Interp) -> Option<Rc<super::jit::JitCode>> {
        let defs: Vec<Rc<crate::ir::LambdaDef>> = [&self.finalize, &self.sample_inf, &self.sample_fin, &self.get_cost]
            .iter()
            .filter_map(|f| match f.payload() {
                Some(Payload::Closure(c)) => Some(c.def.clone()),
                _ => None,
            })
            .collect();
        match defs.as_slice() {
            [a, b, c, d] => super::jit::compile(it, self.offset, &self.slot_types, [a, b, c, d]).map(Rc::new),
            _ => None,
        }
    }

    /// The machine code of the rule set.  It is specialised on the global
    /// functions the rules call, and made again when one of them has been
    /// redefined.
    pub fn machine_code(&self, it: &mut Interp) -> Option<Rc<super::jit::JitCode>> {
        let stale = self.jit.borrow().as_ref().is_some_and(|j| j.stale(it));
        if stale {
            let fresh = self.compile_jit(it);
            *self.jit.borrow_mut() = fresh;
        }
        self.jit.borrow().clone()
    }
}

fn quote(v: Val) -> Val {
    Val::list(&[Val::sym(syms().quote), v])
}

fn getf(plist: &Val, key: &str) -> Val {
    let key = Symbol::keyword(key);
    let mut cur = plist.clone();
    while cur.is_cons() {
        if cur.car().is_sym(key) {
            return cur.cadr();
        }
        cur = cur.cddr();
    }
    Val::NIL
}

/// `(get symbol indicator)`, telling an absent property from a NIL one.
pub fn get_prop(it: &mut Interp, name: &Val, indicator: Symbol) -> LResult<Option<Val>> {
    let Some(s) = name.as_symbol() else {
        return Err(it.type_error(name.raw(), "SYMBOL"));
    };
    let mut cur = it.cell(s).plist.clone();
    while cur.is_cons() {
        if cur.car().is_sym(indicator) {
            return Ok(Some(cur.cadr()));
        }
        cur = cur.cddr();
    }
    Ok(None)
}

pub fn get_rules(it: &mut Interp, name: &Val) -> LResult<Val> {
    match get_prop(it, name, syms().rules)? {
        Some(rules) => Ok(rules),
        None => Err(it.error(format!("Undefined rule set {}", crate::printer::princ_to_string(name)))),
    }
}

pub fn get_analysis(it: &mut Interp, name: &Val) -> LResult<Val> {
    match get_prop(it, name, syms().analysis)? {
        Some(a) => Ok(a),
        None => Err(it.error(format!("Undefined analysis {}", crate::printer::princ_to_string(name)))),
    }
}

/// The rules of a rule set with the rule sets it includes spliced in, each
/// annotated with the rule set it comes from.
pub fn get_rules_resolve_symbols(it: &mut Interp, name: &Val) -> LResult<Val> {
    /// The rules in order, each with the name of the rule set it is from.
    fn walk(it: &mut Interp, name: &Val, depth: usize, out: &mut Vec<(Val, Val)>) -> LResult<()> {
        if depth > 1000 {
            return Err(it.err("STORAGE-CONDITION", "Control stack exhausted (a rule set includes itself?)"));
        }
        for rule in get_rules(it, name)?.iter() {
            if rule.is_symbol() {
                walk(it, &rule, depth + 1, out)?;
            } else {
                out.push((name.clone(), rule));
            }
        }
        Ok(())
    }
    let mut rules = Vec::with_capacity(16);
    walk(it, name, 0, &mut rules)?;

    // Every search asks for this list, to look its compiled rule set up.  The
    // list made the last time is as good as a new one if it was made from the
    // same rules: its entries share the pattern and the body of their rule,
    //   (pattern (symbol-macrolet ((%current-ruleset% 'name)) . body))
    // so only the rule itself, the list of rules and the name are to compare.
    let cacheable = name.is_symbol();
    if cacheable && let Some(last) = it.stochastic.resolved.get(&name.raw()) {
        let mut entries = last.iter();
        let same = rules.iter().all(|(set, rule)| {
            entries.next().is_some_and(|entry| {
                let wrapper = entry.cadr();
                entry.car().raw() == rule.car().raw()
                    && wrapper.cddr().raw() == rule.cdr().raw()
                    && wrapper.cadr().car().cadr().cadr().raw() == set.raw()
            })
        }) && entries.next().is_none();
        if same {
            return Ok(last.clone());
        }
    }
    let mut out = ListBuilder::new();
    for (set, rule) in &rules {
        let wrapper = tmpl("(symbol-macrolet ((%current-ruleset% (quote $0))))", std::slice::from_ref(set));
        let wrapper = Val::cons(wrapper.car(), Val::cons(wrapper.cadr(), rule.cdr()));
        out.push(Val::list(&[rule.car(), wrapper]));
    }
    let resolved = out.finish();
    if cacheable {
        it.stochastic.resolved.insert(name.raw(), resolved.clone());
    }
    Ok(resolved)
}

/// `((name . definition) ...)` for the proxy cost, the cost and the other
/// analyses, in the order of their slots in a node.
pub fn analyses_alist(it: &mut Interp, cost: &Val, proxy_cost: &Val, analyses: &Val) -> LResult<Val> {
    if !analyses.is_proper_list() {
        return Err(it.type_error(analyses.raw(), "LIST"));
    }
    let mut names: Vec<Val> = Vec::new();
    for name in [proxy_cost.clone(), cost.clone()].into_iter().chain(analyses.iter()) {
        if !names.iter().any(|n| n.eql(&name)) {
            names.push(name);
        }
    }
    let mut out = ListBuilder::new();
    for name in names {
        let def = get_analysis(it, &name)?;
        out.push(Val::cons(name, def));
    }
    Ok(out.finish())
}

/// What the generated code is specialized on, shared by the local macros.
struct Cx {
    offset: usize,
    analyses: Vec<(Val, Val)>,
    proxy: Val,
    // The variables of the generated functions.  They are uninterned, like the
    // internal symbols of the original, so that rule bodies cannot capture them.
    subject: Val,
    arg: Val,
    index: Val,
    result: Val,
    sample: Val,
    counter: Val,
    /// Bound as a symbol macro to T where a rewrite applies to a constant
    /// argument (and must be put back into the node holding it), else to NIL.
    context: Symbol,
}

#[derive(Clone, Copy)]
enum Mode {
    Finalize,
    SampleInf,
    SampleFin,
    GetCost,
}

/// `expand-template`: code that builds the term `tmpl`, the right-hand side of a rule.
fn expand_template(cx: &Cx, t: &Val) -> Val {
    if t.is_cons() {
        let head = t.car();
        let fsym = if var_p(&head) { head } else { quote(head) };
        let mut items = ListBuilder::new();
        let mut all_seq = true;
        for arg in t.cdr().iter() {
            if seq_var_p(&arg) {
                items.push(tmpl("(:seq $0)", &[arg]));
            } else {
                all_seq = false;
                items.push(tmpl("(:one $0)", &[expand_template(cx, &arg)]));
            }
        }
        // With nothing but empty sequences for arguments the term is a constant.
        let test = if all_seq { Val::cons(Val::sym(syms().or), t.cdr()) } else { Val::t() };
        tmpl(
            "(if $0 (%call-finalize (%make-node $1 $2 $@3)) $2)",
            &[test, Val::from(cx.offset), fsym, items.finish()],
        )
    } else if var_p(t) {
        t.clone()
    } else {
        quote(t.clone())
    }
}

/// `expand-analysis`: code that computes an analysis of `subject` by matching its clauses.
fn expand_analysis(cx: &Cx, analysis: &Val, category: &str, subject: &Val) -> Val {
    let merge = getf(analysis, "MERGE-FORM");
    let mut clauses = ListBuilder::new();
    for clause in getf(analysis, "CLAUSES").iter() {
        clauses.push(tmpl(
            "($0 (setq $1 (funcall $2 $1 (locally $@3))))",
            &[clause.car(), cx.result.clone(), merge.clone(), clause.cdr()],
        ));
    }
    tmpl(
        "(let (($0 (quote $1)))
           (declare (type $2 $0))
           (do-match* $3 $4 $5 $@6)
           $0)",
        &[
            cx.result.clone(),
            getf(analysis, "BOTTOM"),
            getf(analysis, "TYPE"),
            Val::from(cx.offset),
            Val::intern(category),
            subject.clone(),
            clauses.finish(),
        ],
    )
}

/// `expand-analysis-access`: the stored value for a node, computed in place for anything else.
fn expand_analysis_access(it: &mut Interp, cx: &Cx, name: &Val, subject: &Val, env: Option<&Env>) -> LResult<Val> {
    let Some(index) = cx.analyses.iter().position(|(n, _)| n.eql(name)) else {
        return Err(it.error(format!("Analysis {} not present.", prin1_to_string(name))));
    };
    let analysis = &cx.analyses[index].1;
    if let Some(env) = env
        && expand_to_term_form_p(it, subject, env)?
    {
        return Ok(expand_analysis(cx, analysis, "T", subject));
    }
    Ok(tmpl(
        "(the $0 (if (rose-node-p $1) (%node-slot $1 $2) $3))",
        &[
            getf(analysis, "TYPE"),
            subject.clone(),
            Val::from(ARGS_OFFSET + index),
            expand_analysis(cx, analysis, "CONSTANT", subject),
        ],
    ))
}

fn macro_entry(name: Symbol, f: impl Fn(&mut Interp, &Val, &Env) -> LResult<Val> + 'static) -> Entry {
    Entry::Macro(name, Val::new_obj(Payload::NativeMacro(NativeMacro(Rc::new(f)))))
}

fn macro_args(it: &mut Interp, form: &Val, n: usize) -> LResult<Vec<Val>> {
    let args = form.cdr().to_vec();
    if args.len() != n || !form.is_proper_list() {
        return Err(it.program_error(format!(
            "Error while parsing arguments to DEFMACRO {}: invalid number of elements in {} to satisfy the lambda list: exactly {} expected, but got {}",
            prin1_to_string(&form.car()),
            prin1_to_string(&form.cdr()),
            n,
            args.len()
        )));
    }
    Ok(args)
}

/// The lexical environment the generated functions are walked in: the local
/// macros of the original (`get-analysis-data`, `term`, `yield-rewrite`).
fn local_macros(cx: &Rc<Cx>, mode: Mode) -> Env {
    let w = syms();
    let mut env = Env::default();
    let c = cx.clone();
    env = env.push(macro_entry(w.get_analysis_data, move |it, form, env| {
        let args = macro_args(it, form, 2)?;
        expand_analysis_access(it, &c, &args[0], &args[1], Some(env))
    }));
    let c = cx.clone();
    env = env.push(macro_entry(w.term, move |it, form, _| {
        let args = macro_args(it, form, 1)?;
        Ok(expand_template(&c, &args[0]))
    }));
    env = env.push(macro_entry(Symbol::intern("%FINALIZE-NODE"), move |it, form, _| {
        let args = macro_args(it, form, 1)?;
        Ok(tmpl("(%call-finalize $0)", &args))
    }));
    if matches!(mode, Mode::GetCost) {
        return env;
    }
    let c = cx.clone();
    env.push(macro_entry(w.yield_rewrite, move |it, form, env| {
        let rhs = macro_args(it, form, 1)?.remove(0);
        // What the rewrite is worth: the proxy cost it saves, as a weight.
        let gain = || {
            tmpl("(%fastexp2 (- cost (get-analysis-data $0 (term $1))))", &[c.proxy.clone(), rhs.clone()])
        };
        // The node the rewrite produces, in the context it applies in.
        let rewritten = || {
            let in_argument = matches!(env.lookup_var(c.context), Some(Entry::SymMacro(_, v)) if v.truthy());
            if in_argument {
                tmpl(
                    "(%call-finalize (node-replace-arg $0 $1 (term $2) $3))",
                    &[c.subject.clone(), c.index.clone(), rhs.clone(), Val::from(c.offset)],
                )
            } else {
                tmpl("(term $0)", &[rhs.clone()])
            }
        };
        let fire = |it: &mut Interp| {
            let _ = it;
            tmpl(
                "(when (minusp $0) (%set-last-fired %current-ruleset%) (return-from $1 $2))",
                &[c.counter.clone(), c.sample.clone(), rewritten()],
            )
        };
        Ok(match mode {
            Mode::Finalize => tmpl(
                "(progn (%node-add-n-rewrites $0 1) (%node-add-weight $0 $1))",
                &[c.subject.clone(), gain()],
            ),
            Mode::SampleInf => tmpl("(progn (setq $0 (- $0 1)) $1)", &[c.counter.clone(), fire(it)]),
            Mode::SampleFin => tmpl("(progn (setq $0 (- $0 $1)) $2)", &[c.counter.clone(), gain(), fire(it)]),
            Mode::GetCost => unreachable!(),
        })
    }))
}

fn finalize_lambda(cx: &Cx, rules: &Val) -> Val {
    let mut stores = ListBuilder::new();
    for (i, (_, analysis)) in cx.analyses.iter().enumerate() {
        stores.push(tmpl(
            "(%node-set-slot $0 $1 $2)",
            &[cx.subject.clone(), Val::from(ARGS_OFFSET + i), expand_analysis(cx, analysis, "COMPOUND", &cx.subject)],
        ));
    }
    tmpl(
        "(lambda ($0)
           ;; rewrites inside the arguments
           (%node-set-n-rewrites $0 0)
           (%do-node-args ($1 $2 $0)
             (when (rose-node-p $1)
               (%node-add-n-rewrites $0 (rose-node-n-rewrites $1))
               (%node-add-weight $0 (rose-node-weight $1))))
           ;; analyses
           $@3
           ;; weights of the rewrites of the node itself
           (let ((cost (get-analysis-data $4 $0)))
             (declare (type cost cost) (ignorable cost))
             (symbol-macrolet (($5 nil))
               (do-match* $2 compound $0 $@6)))
           ;; and of its constant arguments
           (%do-node-args ($1 $2 $0)
             (unless (rose-node-p $1)
               (let ((cost (get-analysis-data $4 $1)))
                 (declare (type cost cost) (ignorable cost))
                 (symbol-macrolet (($5 t))
                   (do-match* $2 constant $1 $@6)))))
           $0)",
        &[
            cx.subject.clone(),
            cx.arg.clone(),
            Val::from(cx.offset),
            stores.finish(),
            cx.proxy.clone(),
            Val::sym(cx.context),
            rules.clone(),
        ],
    )
}

fn sample_inf_lambda(cx: &Cx, rules: &Val) -> Val {
    tmpl(
        "(lambda ($0 $1)
           (declare (type fixnum $1))
           (block $2
             (symbol-macrolet (($3 nil))
               (do-match* $4 compound $0 $@5))
             (%do-node-args (($6 $7) $4 $0)
               (unless (rose-node-p $6)
                 (symbol-macrolet (($3 t))
                   (do-match* $4 constant $6 $@5))))
             $0))",
        &[
            cx.subject.clone(),
            cx.counter.clone(),
            cx.sample.clone(),
            Val::sym(cx.context),
            Val::from(cx.offset),
            rules.clone(),
            cx.arg.clone(),
            cx.index.clone(),
        ],
    )
}

fn sample_fin_lambda(cx: &Cx, rules: &Val) -> Val {
    tmpl(
        "(lambda ($0 $1)
           (declare (type single-float $1))
           (block $2
             (let ((cost (get-analysis-data $8 $0)))
               (declare (type cost cost) (ignorable cost))
               (symbol-macrolet (($3 nil))
                 (do-match* $4 compound $0 $@5)))
             (%do-node-args (($6 $7) $4 $0)
               (unless (rose-node-p $6)
                 (let ((cost (get-analysis-data $8 $6)))
                   (declare (type cost cost) (ignorable cost))
                   (symbol-macrolet (($3 t))
                     (do-match* $4 constant $6 $@5)))))
             $0))",
        &[
            cx.subject.clone(),
            cx.counter.clone(),
            cx.sample.clone(),
            Val::sym(cx.context),
            Val::from(cx.offset),
            rules.clone(),
            cx.arg.clone(),
            cx.index.clone(),
            cx.proxy.clone(),
        ],
    )
}

/// `compute-rule-set-lambda` followed by `compile`.
fn compile_rule_set(it: &mut Interp, rules: &Val, cost: &Val, proxy_cost: &Val, alist: &Val) -> LResult<Rc<CompiledRuleSet>> {
    let analyses: Vec<(Val, Val)> = alist.iter().map(|e| (e.car(), e.cdr())).collect();
    let proxy_type = analyses.iter().find(|(n, _)| n.eql(proxy_cost)).map(|(_, a)| getf(a, "TYPE")).unwrap_or(Val::t());
    let is_cost = match parse_type(it, &proxy_type) {
        Ok(ty) => subtypep(&ty, &TypeSpec::Integer(Some(0), Some(INF_COST))),
        Err(e) => return Err(e),
    };
    if !is_cost {
        it.warn_simple(
            "SIMPLE-STYLE-WARNING",
            format!(
                "Cost analysis {} has :TYPE {}, which is not a subtype of COST.",
                prin1_to_string(proxy_cost),
                prin1_to_string(&proxy_type)
            ),
        )?;
    }

    let offset = ARGS_OFFSET + analyses.len();
    let un = |name: &str| Val::sym(Symbol::uninterned(name));
    let cx = Rc::new(Cx {
        offset,
        analyses,
        proxy: proxy_cost.clone(),
        subject: un("SUBJECT"),
        arg: un("ARG"),
        index: un("I"),
        result: un("RESULT"),
        sample: un("SAMPLE"),
        counter: un("REMAINING"),
        context: Symbol::uninterned("CONTEXT"),
    });
    // Each rule body sits in its own LOCALLY, as in the original.
    let rules = Val::list_from(rules.iter().map(|rule| tmpl("($0 (locally $@1))", &[rule.car(), rule.cdr()])));

    let node = un("NODE");
    let get_cost = Val::list(&[
        Val::sym(syms().lambda),
        Val::list(&[node.clone()]),
        expand_analysis_access(it, &cx, cost, &node, None)?,
    ]);
    let lambdas = [
        ("FINALIZE-NODE", Mode::Finalize, finalize_lambda(&cx, &rules)),
        ("SAMPLE-INF-TEMP", Mode::SampleInf, sample_inf_lambda(&cx, &rules)),
        ("SAMPLE-FIN-TEMP", Mode::SampleFin, sample_fin_lambda(&cx, &rules)),
        ("GET-COST", Mode::GetCost, get_cost),
    ];
    let mut functions = Vec::new();
    let saved = std::mem::replace(&mut it.defer_macro_errors, true);
    for (name, mode, lambda) in &lambdas {
        let env = local_macros(&cx, *mode);
        match it.walk_lambda_in_env(Some(Symbol::intern(name)), lambda, &env) {
            Ok(def) => functions.push(Val::new_obj(Payload::Closure(Closure { def, caps: Box::new([]) }))),
            Err(e) => {
                it.defer_macro_errors = saved;
                return Err(e);
            }
        }
    }
    it.defer_macro_errors = saved;

    // Machine code for the same functions.
    let mut slot_types = Vec::new();
    for (_, analysis) in &cx.analyses {
        let spec = parse_type(it, &getf(analysis, "TYPE")).unwrap_or(TypeSpec::T);
        slot_types.push(Rc::new(spec));
    }
    let get_cost = functions.pop().unwrap();
    let sample_fin = functions.pop().unwrap();
    let sample_inf = functions.pop().unwrap();
    let finalize = functions.pop().unwrap();
    let compiled =
        CompiledRuleSet { offset, finalize, sample_inf, sample_fin, get_cost, slot_types, jit: RefCell::new(None) };
    let jit = compiled.compile_jit(it);
    *compiled.jit.borrow_mut() = jit;
    Ok(Rc::new(compiled))
}

fn cache_key(rules: &Val, cost: &Val, proxy_cost: &Val, alist: &Val) -> Val {
    Val::list(&[rules.clone(), cost.clone(), proxy_cost.clone(), alist.clone()])
}

/// The compiled form of a rule set for a search, compiling it (with a
/// `runtime-compile-warning`) unless it is cached.
pub fn compiled_rule_set(it: &mut Interp, name: &Val, cost: &Val, proxy_cost: &Val, alist: &Val) -> LResult<Rc<CompiledRuleSet>> {
    let _outside = super::OutsideAlloc::enter();
    let rules = get_rules_resolve_symbols(it, name)?;
    let key = cache_key(&rules, cost, proxy_cost, alist);
    if let Some(found) = it.stochastic.cache.get(key.raw()).and_then(|v| v.as_any::<CompiledRuleSet>()) {
        return Ok(found);
    }
    // (precompile-stochastic-rule-set name cost [(:proxy-cost p)] [(:analyses (a...))])
    let mut form = ListBuilder::new();
    form.push(Val::intern("PRECOMPILE-STOCHASTIC-RULE-SET"));
    form.push(name.clone());
    form.push(cost.clone());
    if !proxy_cost.eql(cost) {
        form.push(Val::list(&[Val::keyword("PROXY-COST"), proxy_cost.clone()]));
    }
    let others = Val::list_from(alist.iter().map(|e| e.car()).filter(|n| !n.eql(cost) && !n.eql(proxy_cost)));
    if others.truthy() {
        form.push(Val::list(&[Val::keyword("ANALYSES"), others]));
    }
    let form = form.finish();
    let warning = crate::builtins::control::make_condition_of_type(
        it,
        Symbol::intern("RUNTIME-COMPILE-WARNING"),
        &[Val::keyword("FORM").raw(), form.raw()],
    )?;
    it.warn(warning)?;
    let compiled = compile_rule_set(it, &rules, cost, proxy_cost, alist)?;
    it.stochastic.cache.insert(key, Val::any(compiled.clone(), "COMPILED-RULE-SET"));
    Ok(compiled)
}

/// The run-time half of `precompile-stochastic-rule-set`: `rules` and `alist`
/// are the definitions the macro saw when it was expanded.
pub fn precompile(
    it: &mut Interp,
    rules: &Val,
    name: &Val,
    cost: &Val,
    proxy_cost: &Val,
    analyses: &Val,
    alist: &Val,
) -> LResult<Val> {
    let _outside = super::OutsideAlloc::enter();
    if !rules.equal(&get_rules_resolve_symbols(it, name)?) {
        it.warn_simple(
            "SIMPLE-WARNING",
            format!("Rule set {} changed between compile and load time", prin1_to_string(name)),
        )?;
    }
    if !alist.equal(&analyses_alist(it, cost, proxy_cost, analyses)?) {
        it.warn_simple(
            "SIMPLE-WARNING",
            format!("Analysis definitions for {} changed between compile and load time", prin1_to_string(analyses)),
        )?;
    }
    let compiled = compile_rule_set(it, rules, cost, proxy_cost, alist)?;
    it.stochastic.cache.insert(cache_key(rules, cost, proxy_cost, alist), Val::any(compiled.clone(), "COMPILED-RULE-SET"));
    Ok(Val::list(&[
        Val::intern("FINALIZE-NODE"),
        compiled.finalize.clone(),
        Val::intern("SAMPLE-INF-TEMP"),
        compiled.sample_inf.clone(),
        Val::intern("SAMPLE-FIN-TEMP"),
        compiled.sample_fin.clone(),
        Val::intern("GET-COST"),
        compiled.get_cost.clone(),
    ]))
}
