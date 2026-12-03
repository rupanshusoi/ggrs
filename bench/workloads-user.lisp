;;;; More workloads, loaded after workloads.lisp: rule sets and analyses that
;;;; call into user code (functions, closures, generic arithmetic).
;;;; Shared verbatim by the original ggs (SBCL) and rust-ggs.

(in-package :ggs-user)

;;; A cost that asks a user function for the weight of each operator.

(defun op-weight (f)
  (case f
    (* 4)
    (pow 10)
    (t 1)))

(define-analysis (weighted :merge #'min :bottom +inf-cost+ :type cost)
  ((?f ?x ?y) (+ (op-weight ?f) (weighted ?x) (weighted ?y)))
  ((?f ?x) (+ 1 (weighted ?x)))
  ((?f) 1))

;;; Constant folding through helper functions.

(defun small-p (x)
  (and (integerp x) (<= -64 x 64)))

(defun fold-op (op a b)
  (case op
    (+ (+ a b))
    (* (* a b))
    (t nil)))

(defrw* helper-fold
  ((+ ?a ?b) (+ ?b ?a))
  ((* ?a ?b) (* ?b ?a))
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((* ?a (+ ?b ?c)) (+ (* ?a ?b) (* ?a ?c)))
  ((+ (* ?a ?b) (* ?a ?c)) (* ?a (+ ?b ?c)))
  ((?op (?a) (?b)) :eval
   (when (and (small-p ?a) (small-p ?b))
     (let ((?n (fold-op ?op ?a ?b)))
       (when (and ?n (small-p ?n))
         (yield-rewrite (?n))))))
  ((+ ?a 0) ?a)
  ((* ?a 1) ?a))

;;; An analysis that is not a cost: the value of a constant subterm, merged
;;; by a closure, and a rule set that reads it.

(define-analysis (const-value :merge (lambda (a b) (or a b)) :bottom nil)
  ((+ ?x ?y) (let ((a (const-value ?x)) (b (const-value ?y)))
               (and a b (+ a b))))
  ((* ?x ?y) (let ((a (const-value ?x)) (b (const-value ?y)))
               (and a b (* a b))))
  ((?n) (and (integerp ?n) ?n)))

(defrw* analysis-fold
  ((+ ?a ?b) (+ ?b ?a))
  ((* ?a ?b) (* ?b ?a))
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((* ?a (+ ?b ?c)) (+ (* ?a ?b) (* ?a ?c)))
  ((+ (* ?a ?b) (* ?a ?c)) (* ?a (+ ?b ?c)))
  ((?op ?a ?b) :eval
   (let ((a (const-value ?a)) (b (const-value ?b)))
     (when (and a b (member ?op '(+ *)))
       (let ((?n (if (eq ?op '+) (+ a b) (* a b))))
         (when (< (abs ?n) 1000)
           (yield-rewrite (?n))))))))

;;; Rational arithmetic: the constant folder of the reference manual.

(defrw* const-fold
  ((+ ?a ?b) (+ ?b ?a))
  ((* ?a ?b) (* ?b ?a))
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((/ (+ ?a ?b) ?c) (+ (/ ?a ?c) (/ ?b ?c)))
  ((+ (/ ?a ?c) (/ ?b ?c)) (/ (+ ?a ?b) ?c))
  ((+ (?a) (?b)) :eval
   (when (and (numberp ?a) (numberp ?b))
     (let ((?n (+ ?a ?b)))
       (yield-rewrite (?n)))))
  ((* (?a) (?b)) :eval
   (when (and (numberp ?a) (numberp ?b))
     (let ((?n (* ?a ?b)))
       (yield-rewrite (?n)))))
  ((- (?a) (?b)) :eval
   (when (and (numberp ?a) (numberp ?b))
     (let ((?n (- ?a ?b)))
       (yield-rewrite (?n)))))
  ((/ (?a) (?b)) :eval
   (when (and (numberp ?a) (numberp ?b) (not (= ?b 0)))
     (let ((?n (/ ?a ?b)))
       (yield-rewrite (?n))))))

(setq *workloads*
      (append *workloads*
              (list
               (list "ring-40/weighted" (random-term 40 1 '(+ * + *) '(a b c d 0 1 2)) 'ring 'weighted)
               (list "helper-fold-60/size" (random-term 60 3 '(+ * +) '(a b 0 1 2 3 5)) 'helper-fold 'ast-size)
               (list "analysis-fold-60/size" (random-term 60 3 '(+ * +) '(a b 0 1 2 3 5)) 'analysis-fold 'ast-size
                     :analyses '(const-value))
               (list "const-fold-60/size" (random-term 60 5 '(+ * / + -) '(a b 1 2 3 5 7)) 'const-fold 'ast-size))))
