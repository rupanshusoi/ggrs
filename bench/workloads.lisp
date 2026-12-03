;;;; Benchmark workloads shared verbatim by the original ggs (SBCL) and rust-ggs.
;;;; Only uses the ggs DSL plus a small portable subset of Common Lisp.

(in-package :ggs-user)

;;; Analyses

(define-analysis (ast-size :merge #'min :bottom +inf-cost+ :type cost)
  ((?f ?x ?y) (+ 1 (ast-size ?x) (ast-size ?y)))
  ((?f ?x) (+ 1 (ast-size ?x)))
  ((?f) 1))

(define-analysis (ast-depth :merge #'min :bottom +inf-cost+ :type cost)
  ((?f ?x ?y) (+ 1 (max (ast-depth ?x) (ast-depth ?y))))
  ((?f ?x) (+ 1 (ast-depth ?x)))
  ((?f) 1))

;; Multiplications and powers are expensive.
(define-analysis (op-cost :merge #'min :bottom +inf-cost+ :type cost)
  ((pow ?x ?y) (+ 10 (op-cost ?x) (op-cost ?y)))
  ((* ?x ?y) (+ 4 (op-cost ?x) (op-cost ?y)))
  ((?f ?x ?y) (if (or (eq ?f '*) (eq ?f 'pow)) +inf-cost+ (+ 1 (op-cost ?x) (op-cost ?y))))
  ((?f ?x) (+ 1 (op-cost ?x)))
  ((?f) 1))

;;; Rule sets

(defrw* reassoc
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((+ ?a ?b) (+ ?b ?a)))

(defrw* cancel
  ((+ (- ?a) ?a) 0)
  ((+ ?a ?b) (+ ?b ?a))
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((+ ?a 0) ?a))

(defrw* ring
  ((+ ?a ?b) (+ ?b ?a))
  ((* ?a ?b) (* ?b ?a))
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((* (* ?a ?b) ?c) (* ?a (* ?b ?c)))
  ((* ?a (* ?b ?c)) (* (* ?a ?b) ?c))
  ((* ?a (+ ?b ?c)) (+ (* ?a ?b) (* ?a ?c)))
  ((+ (* ?a ?b) (* ?a ?c)) (* ?a (+ ?b ?c)))
  ((+ ?a 0) ?a)
  ((* ?a 1) ?a)
  ((* ?a 0) 0)
  ((+ (- ?a) ?a) 0)
  ((- (- ?a)) ?a)
  ((* ?a ?a) (pow ?a 2))
  ((pow ?a 2) (* ?a ?a))
  ((* ?a (pow ?a 2)) (pow ?a 3))
  ((pow ?a 3) (* ?a (pow ?a 2))))

;; Guards, :eval rules and constant folding.
(defrw* fold
  ((+ ?a ?b) (+ ?b ?a))
  ((* ?a ?b) (* ?b ?a))
  ((+ (+ ?a ?b) ?c) (+ ?a (+ ?b ?c)))
  ((+ ?a (+ ?b ?c)) (+ (+ ?a ?b) ?c))
  ((* ?a (+ ?b ?c)) (+ (* ?a ?b) (* ?a ?c)))
  ((+ (* ?a ?b) (* ?a ?c)) (* ?a (+ ?b ?c)))
  ((+ (?a) (?b)) :eval
   (when (and (numberp ?a) (numberp ?b))
     (let ((?n (+ ?a ?b)))
       (yield-rewrite (?n)))))
  ((* (?a) (?b)) :eval
   (when (and (numberp ?a) (numberp ?b))
     (let ((?n (* ?a ?b)))
       (yield-rewrite (?n)))))
  ((+ ?a 0) ?a :guard (<= (ast-depth ?a) 3))
  ((* ?a 1) ?a))

;; Sequence variables.
(defrw* variadic
  ((sum ?x ??xs ?y) (sum ?y ??xs ?x))
  ((sum ??xs ?y) (sum ?y ??xs))
  ((sum ?x ?y ??xs) (sum (sum ?x ?y) ??xs))
  ((sum (sum ?x ?y) ??xs) (sum ?x ?y ??xs)))

(define-analysis (width :merge #'min :bottom +inf-cost+ :type cost)
  ((?f ?x ??xs ?y) (+ 2 (length ??xs) (width ?x) (width ?y)))
  ((?f ?x) (+ 1 (width ?x)))
  ((?f) 1))

;;; Term generators

(defun left-sum (n)
  "(+ (+ (+ v0 v1) v2) ...) over N leaves."
  (let ((term 'v0))
    (do ((i 1 (+ i 1)))
        ((>= i n) term)
      (setq term (list '+ term (intern (format nil "V~a" i)))))))

(defun lcg (seed)
  (mod (+ (* seed 1103515245) 12345) 2147483648))

(defun random-term (size seed ops leaves)
  "A pseudo-random binary term with SIZE leaves. Returns (values term seed)."
  (if (<= size 1)
      (let ((seed (lcg seed)))
        (values (nth (mod (floor seed 65536) (length leaves)) leaves) seed))
      (let* ((seed (lcg seed))
             (op (nth (mod (floor seed 65536) (length ops)) ops))
             (seed (lcg seed))
             (left-size (+ 1 (mod (floor seed 65536) (- size 1)))))
        (multiple-value-bind (left seed) (random-term left-size seed ops leaves)
          (multiple-value-bind (right seed) (random-term (- size left-size) seed ops leaves)
            (values (list op left right) seed))))))

(defun flat-sum (n)
  (cons 'sum (let ((acc nil))
               (do ((i (- n 1) (- i 1)))
                   ((< i 0) acc)
                 (setq acc (cons (intern (format nil "V~a" i)) acc))))))

;;; Workload table: (name term rule-set cost . search-args)

(defparameter *workloads*
  (list
   (list "reassoc-8/depth" (left-sum 8) 'reassoc 'ast-depth)
   (list "reassoc-64/depth" (left-sum 64) 'reassoc 'ast-depth)
   (list "reassoc-1024/depth" (left-sum 1024) 'reassoc 'ast-depth)
   (list "cancel-readme/size"
         '(+ (+ (+ (- x) (+ y (- x))) (+ (- y) x)) (+ (+ z (- w)) (+ (+ w (- z)) (+ u (+ v (- u))))))
         'cancel 'ast-size)
   (list "ring-40/op-cost" (random-term 40 1 '(+ * + *) '(a b c d 0 1 2)) 'ring 'op-cost)
   (list "ring-400/op-cost" (random-term 400 7 '(+ * + *) '(a b c d 0 1 2)) 'ring 'op-cost)
   (list "ring-40/size+proxy" (random-term 40 1 '(+ * + *) '(a b c d 0 1 2)) 'ring 'ast-size
         :proxy-cost 'op-cost)
   (list "fold-60/size" (random-term 60 3 '(+ * +) '(a b 0 1 2 3 5)) 'fold 'ast-size
         :analyses '(ast-depth))
   (list "variadic-12/width" (flat-sum 12) 'variadic 'width)
   (list "ring-40/walk" (random-term 40 1 '(+ * + *) '(a b c d 0 1 2)) 'ring 'op-cost
         :soft-walk 8 :soft-stall 64)))
