//! Extraction: `eqsat/extract.lisp` of the original.
//!
//! `greedy-select` picks, for every eclass, the node its cost analysis likes
//! best; `lp-select` states the choice as an integer linear program (see
//! [`lp`](super::lp)).  Either way the selection is a Lisp hash table from
//! eclasses to enodes, which `build-term` turns into a term.

use super::analysis::{compiled_analysis, enode_analysis_data, run_make};
use super::graph::*;
use super::{enode_arg, lp};
use crate::builtins::v;
use crate::hashtable::{HashTest, LHash};
use crate::interp::{Interp, LResult};
use crate::symbol::Symbol;
use crate::value::*;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;

fn new_table() -> Val {
    Val::new_obj(Payload::Hash(Box::new(RefCell::new(LHash::new(HashTest::Eql)))))
}

fn table_put(table: &Val, key: Val, value: Val) {
    if let Some(Payload::Hash(h)) = table.payload() {
        h.borrow_mut().insert(key, value);
    }
}

/// `(eclass-info-nodes (enode-class-info class))`, without looking for the
/// representative: an eclass merged away since the last rebuild still has its
/// record.
unsafe fn info_nodes(class: *mut Enode) -> Vec<*mut Enode> {
    unsafe {
        let mut out = Vec::new();
        let info = (*class).core.info;
        if info.is_null() {
            return out;
        }
        let mut l = (*info).nodes;
        while !l.is_null() {
            out.push((*l).node);
            l = (*l).next;
        }
        out
    }
}

/// `greedy-select`: a table from each eclass to its cheapest node.
fn greedy_select(it: &mut Interp, cost_analysis: &Val) -> LResult<Val> {
    let make = compiled_analysis(it, cost_analysis)?.make;
    let selections = new_table();
    let (_keep, g) = current_graph(it)?;
    let classes = unsafe { (*g).class_list.clone() };
    for &class in classes.iter() {
        let mut best_cost = Val::NIL;
        let mut best_node: Option<*mut Enode> = None;
        for node in unsafe { info_nodes(class) } {
            let cost = run_make(it, &make, node)?;
            // (or (not best-cost) (and cost (< cost best-cost)))
            let better = if best_cost.is_nil() {
                true
            } else if cost.is_nil() {
                false
            } else {
                match crate::builtins::numbers::cmp2(it, cost.raw(), best_cost.raw())? {
                    Some(Ordering::Less) => true,
                    _ => false,
                }
            };
            if better {
                best_cost = cost;
                best_node = Some(node);
            }
        }
        let node = match best_node {
            Some(n) => unsafe { Enode::val(n) },
            None => Val::NIL,
        };
        table_put(&selections, unsafe { Enode::val(class) }, node);
    }
    Ok(selections)
}

type Memo = HashMap<FsymKey, Option<Val>, BuildHasherDefault<PassHasher>>;

/// `build-term`: the term of an eclass under a selection.  Shared eclasses
/// give shared subterms.
fn build_term(it: &mut Interp, enode: Raw, selections: &Val) -> LResult<Val> {
    fn process(it: &mut Interp, class: Raw, selections: &LHashRef, memo: &mut Memo) -> LResult<Val> {
        let marker = 0u8;
        if (&marker as *const u8 as usize) < it.stack_limit() {
            return Err(it.stack_exhausted());
        }
        match memo.get(&FsymKey(class)) {
            Some(None) => return Err(it.error("Cycle")),
            Some(Some(term)) => return Ok(term.clone()),
            None => {}
        }
        memo.insert(FsymKey(class), None);
        let selected = selections.0.borrow().get(class).cloned().unwrap_or(Val::NIL);
        let Some(node) = enode_ptr(selected.raw()) else {
            return Err(it.type_error(selected.raw(), "SIMPLE-VECTOR"));
        };
        let term = unsafe {
            let fsym = Val::from_borrowed(Enode::fsym(node));
            let n = Enode::nargs(node);
            if n > 0 {
                let mut args = ListBuilder::new();
                for i in 0..n {
                    let arg = Enode::val(Enode::arg(node, i));
                    args.push(process(it, arg.raw(), selections, memo)?);
                }
                Val::cons(fsym, args.finish())
            } else {
                fsym
            }
        };
        if term.is_nil() {
            // A result of NIL is not remembered.
            memo.remove(&FsymKey(class));
        } else {
            memo.insert(FsymKey(class), Some(term.clone()));
        }
        Ok(term)
    }
    let e = enode_arg(it, enode)?;
    let root = unsafe { Enode::val(find(e)) };
    let table = match selections.payload() {
        Some(Payload::Hash(h)) => LHashRef(h),
        _ => return Err(it.type_error(selections.raw(), "HASH-TABLE")),
    };
    let mut memo = Memo::default();
    process(it, root.raw(), &table, &mut memo)
}

struct LHashRef<'a>(&'a RefCell<LHash>);

pub fn p_greedy_select(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    greedy_select(it, &v(a[0]))
}

pub fn p_build_term(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    build_term(it, a[0], &v(a[1]))
}

/// `greedy-extract`: the term and its cost.
pub fn p_greedy_extract(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let analysis = v(a[1]);
    let selections = greedy_select(it, &analysis)?;
    let term = build_term(it, a[0], &selections)?;
    let cost = enode_analysis_data(it, analysis.raw(), a[0])?;
    Ok(it.values2(term, cost))
}

/// `lp-select`: the selection that minimises the total weight of the chosen
/// nodes, and that weight.
fn lp_select(it: &mut Interp, enode: &Val, weight_analysis: &Val) -> LResult<(Val, Val)> {
    struct State {
        /// eclass -> the variable of the eclass, or `visiting`
        class_vars: LHash,
        enode_vars: LHash,
        make: std::rc::Rc<super::analysis::CompiledMake>,
        objective_terms: Val,
        constraints: Val,
        visiting: Val,
    }
    fn push(list: &mut Val, item: Val) {
        *list = Val::cons(item, std::mem::take(list));
    }
    fn gensym_1(thing: &Val) -> Val {
        Val::sym(Symbol::gensym(&crate::printer::princ_to_string(thing)))
    }
    fn lp_sym(name: &str) -> Val {
        Val::intern(name)
    }
    fn deep(it: &mut Interp) -> LResult<()> {
        let marker = 0u8;
        if (&marker as *const u8 as usize) < it.stack_limit() {
            return Err(it.stack_exhausted());
        }
        Ok(())
    }
    fn visit_class(it: &mut Interp, st: &mut State, class: &Val) -> LResult<Val> {
        deep(it)?;
        // (ensure-gethash class class-vars ...)
        if let Some(var) = st.class_vars.get(class.raw()) {
            return Ok(var.clone());
        }
        // Mark the eclass, to detect a back edge from one of its enodes.
        st.class_vars.insert(class.clone(), st.visiting.clone());
        let var = gensym_1(&Val::intern("CLASS"));
        let e = enode_arg(it, class.raw())?;
        let nodes = unsafe { list_enodes(e) };
        let mut sum = ListBuilder::new();
        sum.push(lp_sym("+"));
        for node in nodes.iter() {
            let term = visit_enode(it, st, &node)?;
            if !term.is_nil() {
                sum.push(term);
            }
        }
        push(&mut st.constraints, Val::list(&[lp_sym("<="), var.clone(), sum.finish()]));
        st.class_vars.insert(class.clone(), var.clone());
        Ok(var)
    }
    /// The variable of an enode, or NIL for an enode with a back edge to an
    /// eclass being visited, which is left out.
    fn visit_enode(it: &mut Interp, st: &mut State, enode: &Val) -> LResult<Val> {
        deep(it)?;
        let e = enode_ptr(enode.raw()).expect("LIST-ENODES returns enodes");
        let args: Vec<Val> = unsafe { Enode::arg_slice(e).iter().map(|a| Enode::val(*a)).collect() };
        for class in &args {
            if st.class_vars.get(class.raw()).is_some_and(|x| x.raw() == st.visiting.raw()) {
                return Ok(Val::NIL);
            }
        }
        let cost = run_make(it, &st.make.clone(), e)?;
        let var = gensym_1(&Val::from_borrowed(unsafe { Enode::fsym(e) }));
        st.enode_vars.insert(enode.clone(), var.clone());
        push(&mut st.objective_terms, Val::list(&[lp_sym("*"), cost, var.clone()]));
        for class in &args {
            let class_var = visit_class(it, st, class)?;
            push(&mut st.constraints, Val::list(&[lp_sym("<="), var.clone(), class_var]));
        }
        Ok(var)
    }

    let make = compiled_analysis(it, weight_analysis)?.make;
    let mut st = State {
        class_vars: LHash::new(HashTest::Eql),
        enode_vars: LHash::new(HashTest::Eql),
        make,
        objective_terms: Val::NIL,
        constraints: Val::NIL,
        visiting: Val::intern("VISITING"),
    };
    // (dolist (enode (ensure-list enode)) ...)
    let roots = if enode.is_list() { crate::builtins::list_to_vec(it, enode.raw())? } else { vec![enode.clone()] };
    for root in &roots {
        let e = enode_arg(it, root.raw())?;
        let class = unsafe { Enode::val(find(e)) };
        let var = visit_class(it, &mut st, &class)?;
        push(&mut st.constraints, Val::list(&[lp_sym("<="), Val::fixnum(1), var]));
    }

    // (hash-table-values table): the latest first.
    let values = |table: &LHash| -> Vec<Val> { table.entries().into_iter().rev().map(|(_, var)| var).collect() };
    let objective = Val::list(&[lp_sym("MIN"), Val::cons(lp_sym("+"), st.objective_terms.clone())]);
    let mut constraints = ListBuilder::new();
    constraints.extend(&st.constraints);
    constraints.push(Val::cons(lp_sym("BINARY"), Val::list(&values(&st.class_vars))));
    constraints.push(Val::cons(lp_sym("BINARY"), Val::list(&values(&st.enode_vars))));
    let problem = lp::parse_linear_problem(it, &objective, &constraints.finish())?;
    let solution = lp::solve_problem(it, &problem)?;

    let selections = new_table();
    for (enode, var) in st.enode_vars.entries() {
        let value = lp::solution_variable(it, &solution, &var)?;
        if value.is_plus() {
            let e = enode_ptr(enode.raw()).expect("an enode");
            table_put(&selections, unsafe { Enode::val(find(e)) }, enode);
        }
    }
    Ok((selections, Val::from_num(solution.objective_value.clone())))
}

pub fn p_lp_select(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (selections, cost) = lp_select(it, &v(a[0]), &v(a[1]))?;
    Ok(it.values2(selections, cost))
}

/// `lp-extract`: the term and its cost, by integer linear programming.
pub fn p_lp_extract(it: &mut Interp, a: &[Raw]) -> LResult<Val> {
    let (selections, cost) = lp_select(it, &v(a[0]), &v(a[1]))?;
    let term = build_term(it, a[0], &selections)?;
    Ok(it.values2(term, cost))
}
