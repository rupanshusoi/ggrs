//! The stochastic backend: term rewriting as a random walk over rose trees.
//!
//! * [`matcher`] — the pattern-match compiler (`do-match*`);
//! * [`compile`] — turning a rule set into its four functions;
//! * [`node`] — rose nodes and the primitives the generated code uses;
//! * [`heap`] — memory for a running search;
//! * [`jit`] — the functions of a rule set as machine code;
//! * [`search`] — the driver, `stochastic-search`;
//! * [`parallel`] — several searches at once (`:nproc`, `:workers`);
//! * [`rng`] — SBCL's random number generator, for identical trajectories.

pub mod compile;
pub mod heap;
pub mod jit;
pub mod matcher;
pub mod node;
pub mod parallel;
pub mod rng;
pub mod search;

pub use heap::{OutsideAlloc, adopt, alloc_ctx, barrier, cur_ctx, export_val, may_be_young, with_outside_alloc, young_cons};
pub use node::{PRIMS, eval_call_finalize, eval_for_args, eval_make_node, node_len, node_svref};
pub use search::SearchCtx;

/// The tables that a search keys by address (of a term, of a node).
pub type AddressMap<V> = crate::hashtable::FastMap<crate::value::Raw, V>;

use crate::hashtable::{HashTest, LHash};
use crate::interp::{ConditionInfo, Interp};
use crate::symbol::Symbol;

/// What the interpreter keeps for the stochastic backend.
pub struct StochasticState {
    /// Compiled rule sets (`*compiled-rule-sets*`), keyed by the rules and analyses they were made from.
    pub cache: LHash,
    /// What `get-rules-resolve-symbols` made of a rule set the last time, by
    /// the name of the rule set.
    pub resolved: AddressMap<crate::value::Val>,
}

impl Default for StochasticState {
    fn default() -> StochasticState {
        StochasticState { cache: LHash::new(HashTest::Equal), resolved: AddressMap::default() }
    }
}

pub fn install_special_forms(it: &mut Interp) {
    node::install_special_forms(it);
}

pub fn install(it: &mut Interp) {
    it.conditions.insert(
        Symbol::intern("COMPILED-PROGRAM-ERROR"),
        ConditionInfo { parents: vec![Symbol::intern("PROGRAM-ERROR")], report: None, slots: Vec::new() },
    );
    matcher::install(it);
    search::install(it);
    parallel::install(it);
}
