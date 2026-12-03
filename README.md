# rust-ggs

A port of [ggs](https://github.com/kparen/ggs) by Qiantan Hong — rewrite-based
optimisation by stochastic term rewriting and by equality saturation — from
Common Lisp to Rust.

Programs for the original run unchanged: the port reads the same S-expression
language (`defrw`, `defrw*`, `define-analysis`, `stochastic-search`,
`run-rewrites`, `greedy-extract`, ..., with arbitrary Lisp in guards, rule
bodies and analyses), returns the same values and prints the same text.  With
the same seed a search takes the same trajectory as under SBCL, proposal by
proposal.

```
$ cargo build --release
$ ./target/release/ggs --eval '(in-package :ggs-user)' --repl
* (defrw* cancel
    ((+ (- ?a) ?a) 0)
    ((+ ?a ?b) (+ ?b ?a))
    ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
    ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
    ((+ ?a 0) ?a))
...
* (define-analysis (ast-size :merge #'min :bottom +inf-cost+ :type cost)
    ((?f ?x ?y) (+ 1 (ast-size ?x) (ast-size ?y)))
    ((?f ?x) (+ 1 (ast-size ?x)))
    ((?f) 1))
...
* (stochastic-search '(+ (+ (- x) (+ y (- x))) (+ (- y) x)) 'cancel 'ast-size
                     :max-restart 1 :verbose t)
WARNING:
   Compiling at runtime, precompile it with
   (PRECOMPILE-STOCHASTIC-RULE-SET CANCEL AST-SIZE)
Iteration 0/11 found 9 (+ (- X) (+ (- Y) (+ Y 0)))
Iteration 0/13 found 7 (+ (+ (- Y) Y) (- X))
Iteration 0/14 found 4 (+ 0 (- X))
Iteration 0/16 found 2 (- X)
(- X)
2
(:N-ACCEPTED 17 :N-RESTART 1)
```

The rule and analysis languages are described in the `README.org` and
`REFERENCE.org` of the original; everything there applies here.

## How it works

The original leans on Lisp: rules, guards and analyses are Lisp code, and a
rule set is turned into Lisp source that `compile` makes machine code of at run
time.  The port has the same three layers.

* **A Lisp** (`src/reader.rs`, `walker.rs`, `interp.rs`, `builtins/`): reader,
  macro expander, an evaluator, and the part of Common Lisp that ggs and its
  users need — numbers with bignums and ratios, conditions and restarts,
  packages, structures, `loop`, `format`, and SBCL's pretty printer
  (`pprint.rs`), so that terms and messages are laid out as SBCL lays them out.
* **Stochastic search** (`src/stochastic/`): a rule set together with its
  analyses is compiled at run time to machine code with
  [Cranelift](https://cranelift.dev) (`jit.rs`): matching, sampling, rewriting
  and the incremental analyses of the search tree.  Guards, bodies and
  analyses that are simple enough become machine code as well; the rest is
  called in the evaluator.  The random number generator is SBCL's MT19937
  and the floating-point arithmetic of the sampler is the original's, which
  is what makes trajectories identical.
* **Equality saturation** (`src/eqsat/`): e-graph, pattern compiler, rule
  scheduler with backoff, analyses, greedy and LP extraction.

## The `ggs` program

```
ggs [OPTION | FILE]...

  FILE, --load FILE   load a source file
  --eval FORMS, -e    read and evaluate the forms in the argument
  --script FILE       load FILE and exit
  --repl              start the read-eval-print loop when the options are done
  --quit              do not start the read-eval-print loop
  --end-toplevel-options
                      the remaining arguments are for the program: *posix-argv*
  --version, --help
```

Files and options are processed in order.  With neither a file nor `--eval`
the read-eval-print loop starts; its prompt and output are those of SBCL's.
SBCL's `--non-interactive`, `--noinform`, `--no-userinit`, `--no-sysinit` and
`--disable-debugger` are accepted, so a command line written for
`sbcl --load ...` keeps working (nothing has to be loaded for ggs itself).
An error that nothing handles is reported on standard error and the exit code
is 1; there is no debugger.

The current package is `COMMON-LISP-USER` at first, as in SBCL;
`(in-package :ggs-user)` is what programs for the original start with.

Environment variables:

| | |
|---|---|
| `GGS_JIT=0` | run rule sets in the interpreter instead of compiling them |
| `GGS_FORK=0` | run the searches of `:nproc` in one process, in turns |
| `GGS_PROF=FILE` | write a sampling profile of the run to `FILE` |

`:nproc N` runs the `N` searches in forked processes (the original uses
threads), and `:workers` with `worker-loop` speak the original's protocol over
streams.

## From Rust

```rust
use ggs::api::Session;
use ggs::value::Val;

let mut ggs = Session::new();
ggs.load("rules.lisp")?;                       // or ggs.eval("(defrw* ...)")
let term = ggs.read("(+ (+ (- x) (+ y (- x))) (+ (- y) x))")?;
let found = ggs.stochastic_search(&term, "cancel", "ast-size",
                                  &[("max-time", Val::fixnum(1))])?;
println!("{} costs {}", ggs.print(&found.term), ggs.display(&found.cost));
```

A `Session` is one Lisp world.  `eval`, `eval_values`, `load`, `read`, `print`,
`call` and `stochastic_search` are its interface; everything else, the
equality saturation interface included, is reached through `eval` and `call`.
See the documentation of `ggs::api` (`cargo doc --open`).  Two things to know:

* Lisp code recurses on the native stack.  A session refuses to go deeper
  than most of what is left of its thread's stack and signals a Lisp error
  instead; `ggs::api::with_large_stack` gives a computation a big stack.
* Searches with `:nproc` take turns in one process unless the program calls
  `Session::allow_fork(true)`: forking is only safe in a program whose other
  threads are idle.  The results are the same either way.

## Tests

```
cargo test --release
```

runs, besides the unit tests and the tests of the Rust API:

* the test suites of the original (MIT License), copied unchanged from its
  commit `ae934bb` into `tests/upstream` (5723 checks of the stochastic
  backend, 110 of equality saturation), on a small FiveAM stand-in
  (`tests/lisp/fiveam.lisp`);
* `tests/golden`: what the searches of `tests/golden/trajectories.lisp` over
  all benchmark workloads print (results, statistics, full histories) must be
  byte for byte what the original prints under SBCL — with the rule sets
  compiled and interpreted, with `:nproc` forked and not;
* a read-eval-print-loop transcript and the command line.

## Performance

`bench/compare.sh [SECONDS [ROUNDS]]` runs every workload of
`bench/workloads*.lisp` in the original under SBCL and in the port, in turns,
and prints the median proposals per second of each.  It needs SBCL with
Quicklisp and the original in `../ggs` (or `$GGS_ORIGINAL`).  On the machine
the port was written on (SBCL 2.6.11, one second per workload, three rounds):

```
workload                       SBCL ggs       rust-ggs    ratio
reassoc-8/depth                11821494       15081351    1.28x
reassoc-64/depth                5507881        7515979    1.36x
reassoc-1024/depth               953930        1825494    1.91x
cancel-readme/size             45302937       60157297    1.33x
ring-40/op-cost                 6283482        7590251    1.21x
ring-400/op-cost                2768298        3541882    1.28x
ring-40/size+proxy              5957681        7471731    1.25x
fold-60/size                    5002880        6398733    1.28x
variadic-12/width               4773984        5216714    1.09x
ring-40/walk                    3438367        4344951    1.26x
ring-40/weighted                4562916        6975172    1.53x
helper-fold-60/size             4855636        6301492    1.30x
analysis-fold-60/size           4811529        5887719    1.22x
const-fold-60/size              6796727        8796985    1.29x
cancel-readme/short             7547395        8998035    1.19x
```

The last line is 1000 searches of some 50 proposals each per round of the
loop, where setting a search up and taking its result are most of the work;
the others are one long search each.

With `:nproc 8` the port made 57 million proposals per second on
`ring-40/op-cost` and 48 million on `fold-60/size` (7.8 and 6.4 million with
one process); the original, with threads, 27 and 15 million (6.1 and 5.1 with
one).

The equality saturation benchmarks of the original (`bench.math`,
`bench.math.diff`, `bench.matmul`, `bench.matmul-plain` in
`tests/upstream/eqsat`) took 0.22 s, 0.34 s, 0.11 s and 0.34 s a run on
average in the port, and 0.39 s, 0.37 s, 0.12 s and 0.45 s in the original:

```
./target/release/ggs tests/lisp/fiveam.lisp tests/lisp/eqsat-support.lisp \
    tests/upstream/eqsat/{simple,math,matmul,redefinition}.lisp \
    --eval '(run! :ggs/eqsat/bench)'
```

## Differences from the original

* **Packages.**  The packages of the implementation (`GGS`, `GGS/STOCHASTIC`,
  `GGS/EQSAT`, `ALEXANDRIA`, `SERAPEUM`, ...) are one namespace together with
  `COMMON-LISP` and `COMMON-LISP-USER`; packages that programs define are
  real.  So a program can reach internals without a package prefix, internal
  symbols print without one (in the value of
  `precompile-stochastic-rule-set`, for example), and which lists the pretty
  printer lays out as function calls (SBCL asks whether the first symbol
  names a function) is decided from a table of what SBCL would answer.
* **Processes instead of threads** for `:nproc`.  Side effects that a search
  has in a child (a rule body that counts in a global variable, say) do not
  reach the parent; results, statistics, histories and `:verbose` output do.
* **`:workers`.**  A worker answers both forms that it is sent, and the port
  reads both answers; the original reads one, and so takes the answer to the
  first form (which sets the floating-point modes) for the result of the
  search.  `worker-loop` returns at the end of its input.
* **Errors.**  Conditions have the types of the original and of SBCL where
  programs can tell, and the text of messages is SBCL's in the common cases,
  not in all.  There is no debugger and no backtrace, and none of SBCL's
  compiler notes and warnings ("undefined variable", "deleting unreachable
  code"); redefinition warnings are printed.
* **Costs are checked.**  An analysis declared `:type cost` that yields
  something else than an integer signals a `type-error` in a search.  The
  original is compiled with `(safety 0)` and does not look, so what it does
  with a floating-point cost, say, is undefined (it may well print a
  plausible result).
* **E-nodes** are opaque objects, not simple vectors, and using an e-node of
  another e-graph is an error.  The upstream test `redefine-guard-analysis-type`
  passes here; in the original under SBCL 2.6.11 it ends in an error.
* **Time.**  The times in `:cost-history` are in microseconds in both, but
  SBCL reads a clock that advances every few milliseconds, so it reports 0
  where the port reports the microseconds that passed.
* **Not there:** CLOS (`defclass`, `defgeneric`, `defmethod`; structures are
  there), pathnames (file names are strings), the macro
  `pprint-logical-block` (`pprint-newline`, `pprint-indent`, `pprint-tab` and
  the `format` directives are there), the `format` directives `~E` and `~G`,
  `sxhash`, `compile-file`, `documentation`, `describe`, `trace`, the
  debugger, and whatever else of Common Lisp the programs tried so far have
  not needed.  Of ggs itself: the helpers that the internal package
  `ggs/util` exports for the implementation (`define-variadic-structure`,
  `memo-labels`, ...), and `enode-arg` is a function, not a macro.
* The equality saturation example in the original's README passes
  `:max-time`, `:max-iter` and `:initial-match-limit` to `run-rewrites`, which
  its code does not accept (`&key verbose prune-constant backoff-state`); the
  port follows the code.
