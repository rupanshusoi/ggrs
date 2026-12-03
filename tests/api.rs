//! The Rust API: sessions, values, errors.

use ggs::api::{Error, Session, with_large_stack};
use ggs::value::Val;

const CANCEL: &str = "
(defrw* cancel
  ((+ (- ?a) ?a) 0)
  ((+ ?a ?b) (+ ?b ?a))
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((+ ?a 0) ?a))
(define-analysis (ast-size :merge #'min :bottom +inf-cost+ :type cost)
  ((?f ?x ?y) (+ 1 (ast-size ?x) (ast-size ?y)))
  ((?f ?x) (+ 1 (ast-size ?x)))
  ((?f) 1))
(precompile-stochastic-rule-set cancel ast-size)";

#[test]
fn evaluates_and_prints() {
    let mut ggs = Session::new();
    let v = ggs.eval("(defun square (x) (* x x)) (list (square 12) \"a\" #\\b 'c 1/2 1.5)").unwrap();
    assert_eq!(ggs.print(&v), "(144 \"a\" #\\b C 1/2 1.5)");
    assert_eq!(ggs.display(&v), "(144 a b C 1/2 1.5)");
    let values = ggs.eval_values("(floor 7 2)").unwrap();
    assert_eq!(values.iter().map(|v| v.as_fixnum()).collect::<Vec<_>>(), [Some(3), Some(1)]);
    assert!(ggs.eval_values("(values)").unwrap().is_empty());
}

#[test]
fn reads_without_evaluating() {
    let mut ggs = Session::new();
    let form = ggs.read("(+ 1 (* 2 x))").unwrap();
    assert_eq!(ggs.print(&form), "(+ 1 (* 2 X))");
    assert_eq!(ggs.read("").unwrap_err().condition, "END-OF-FILE");
    assert!(ggs.read("(1 2").is_err());
}

#[test]
fn reports_errors() {
    let mut ggs = Session::new();
    let e = ggs.eval("(error \"no ~a for ~s\" 'room \"x\")").unwrap_err();
    assert_eq!(e, Error { condition: "SIMPLE-ERROR".to_string(), message: "no ROOM for \"x\"".to_string() });
    assert_eq!(e.to_string(), "SIMPLE-ERROR: no ROOM for \"x\"");
    assert_eq!(ggs.eval("nowhere-bound").unwrap_err().condition, "UNBOUND-VARIABLE");
    assert_eq!(ggs.eval("(nowhere-defined 1)").unwrap_err().condition, "UNDEFINED-FUNCTION");
    // The session is still usable.
    assert_eq!(ggs.eval("(+ 1 2)").unwrap().as_fixnum(), Some(3));
}

#[test]
fn calls_functions() {
    let mut ggs = Session::new();
    ggs.eval("(defun scale (x &key (by 1)) (values (* x by) by))").unwrap();
    let by = ggs.keyword("by");
    let values = ggs.call("scale", &[Val::fixnum(3), by, Val::fixnum(4)]).unwrap();
    assert_eq!(values.iter().map(|v| v.as_fixnum()).collect::<Vec<_>>(), [Some(12), Some(4)]);
    assert_eq!(ggs.call("no-such-function", &[]).unwrap_err().condition, "UNDEFINED-FUNCTION");
}

#[test]
fn searches() {
    let mut ggs = Session::new();
    ggs.eval(CANCEL).unwrap();
    let term = ggs.read("(+ (+ (- x) (+ y (- x))) (+ (- y) x))").unwrap();
    let found = ggs.stochastic_search(&term, "cancel", "ast-size", &[("max-restart", Val::fixnum(4))]).unwrap();
    assert_eq!(ggs.print(&found.term), "(- X)");
    assert_eq!(found.cost.as_fixnum(), Some(2));
    assert!(found.property("n-accepted").and_then(|n| n.as_fixnum()).unwrap() > 0);
    assert!(found.property("no-such-property").is_none());

    // The same search from the textual interface gives the same answer.
    let again = ggs
        .eval_values("(stochastic-search '(+ (+ (- x) (+ y (- x))) (+ (- y) x)) 'cancel 'ast-size :max-restart 4)")
        .unwrap();
    assert_eq!(ggs.print(&again[0]), "(- X)");
    assert_eq!(again[1].as_fixnum(), Some(2));
}

#[test]
fn searches_with_several_processes_in_turns() {
    // Forking is off for a program that embeds the library, like this test
    // program with its threads; :nproc still gives the results of all runs.
    let mut ggs = Session::new();
    ggs.eval(CANCEL).unwrap();
    let term = ggs.read("(+ (+ (- x) (+ y (- x))) (+ (- y) x))").unwrap();
    let options = [("max-restart", Val::fixnum(2)), ("nproc", Val::fixnum(3))];
    let found = ggs.stochastic_search(&term, "cancel", "ast-size", &options).unwrap();
    assert_eq!(ggs.print(&found.term), "(- X)");
    assert_eq!(found.cost.as_fixnum(), Some(2));
}

#[test]
fn saturates() {
    let mut ggs = Session::new();
    let v = ggs
        .eval(
            "(defrw commute-add (+ ?a ?b) (+ ?b ?a))
             (defrw add-0 (+ ?a 0) ?a)
             (defrw mul-0 (* ?a 0) 0)
             (defrw commute-mul (* ?a ?b) (* ?b ?a))
             (define-analysis (size :merge #'min :bottom +inf-cost+ :type cost)
               ((?f ?x ?y) (+ 1 (size ?x) (size ?y)))
               ((?f) 1))
             (let* ((*egraph* (make-egraph :analyses 'size))
                    (a (term-enode '(+ (* 0 42) (+ foo 0)))))
               (egraph-rebuild)
               (loop repeat 10 thereis (run-rewrites '(commute-add commute-mul add-0 mul-0)))
               (greedy-extract a 'size))",
        )
        .unwrap();
    assert_eq!(ggs.print(&v), "FOO");
}

#[test]
fn sessions_are_separate() {
    let mut one = Session::new();
    let mut two = Session::new();
    one.eval("(defun only-here () 1)").unwrap();
    assert_eq!(one.eval("(only-here)").unwrap().as_fixnum(), Some(1));
    assert_eq!(two.eval("(only-here)").unwrap_err().condition, "UNDEFINED-FUNCTION");
}

#[test]
fn deep_recursion_is_an_error() {
    let mut ggs = Session::new();
    ggs.eval("(defun deep (n) (if (= n 0) 0 (+ 1 (deep (- n 1)))))").unwrap();
    assert_eq!(ggs.eval("(deep 200)").unwrap().as_fixnum(), Some(200));
    let e = ggs.eval("(deep 100000000)").unwrap_err();
    assert_eq!(e.condition, "STORAGE-CONDITION");
    assert_eq!(ggs.eval("(deep 200)").unwrap().as_fixnum(), Some(200));

    // With a bigger stack the recursion fits.
    let n = with_large_stack(1 << 30, || {
        let mut ggs = Session::new();
        ggs.set_stack_budget(900 << 20);
        ggs.eval("(defun deep (n) (if (= n 0) 0 (+ 1 (deep (- n 1)))))").unwrap();
        ggs.eval("(deep 200000)").unwrap().as_fixnum()
    });
    assert_eq!(n, Some(200000));
}

#[test]
fn reads_and_writes_files() {
    let dir = std::env::temp_dir().join(format!("ggs-api-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("terms.lisp");
    let mut ggs = Session::new();
    ggs.eval(&format!("(defparameter *path* {:?})", path.to_str().unwrap())).unwrap();
    let v = ggs
        .eval(
            "(with-open-file (out *path* :direction :output :if-exists :supersede)
               (print '(+ a (* b 0)) out)
               (print '(f \"x\") out))
             (with-open-file (in *path*)
               (list (read in) (read in) (read in nil :eof)))",
        )
        .unwrap();
    assert_eq!(ggs.print(&v), "((+ A (* B 0)) (F \"x\") :EOF)");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "\n(+ A (* B 0)) \n(F \"x\") ");
    assert_eq!(ggs.eval("(open \"/no/such/directory/file\")").unwrap_err().condition, "FILE-ERROR");
    std::fs::remove_dir_all(&dir).unwrap();
}
