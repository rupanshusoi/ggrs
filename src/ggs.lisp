;;;; The ggs-level definitions that are written in Lisp: the forms shared by
;;;; both backends (`common.lisp' in the original).

(defconstant +inf-cost+ (expt 10 10))

(deftype cost ()
  "Value type for cost analyses expected by stochastic backend."
  `(integer 0 ,+inf-cost+))

(define-condition runtime-compile-warning (warning)
  ((form :initarg :form))
  (:report (lambda (c s)
             (format s "~@<Compiling at runtime, precompile it with ~S~:@>"
                     (slot-value c 'form)))))

(defmacro defrw (name &rest rule)
  "Define ruleset NAME consisting of a single RULE.

Equivalent to (DEFRW* NAME RULE), See DEFRW* for rule format."
  `(defrw* ,name ,rule))

(defmacro defrw* (name &body rules)
  "Define ruleset NAME consisting of RULES.

Each RULE can be either:

- A symbol that names another ruleset. It will be included in NAME.

- A list of form (LHS RHS [:guard CONDITION]). This defines a rule that match
  LHS pattern and rewrite to RHS, if CONDITION evaluates to true.

- A list of form (LHS :eval BODY...). This defines a rule that match LHS pattern
  and evaluate BODY for each match. BODY may use YIELD-REWRITE to yield
  candidate rewrites, potentially multiple times.

The rule (lhs rhs :guard condition) is equivalent to the :EVAL rule
\(lhs :eval (when condition (yield-rewrite rhs)))."
  (labels ((canonicalize (rule)
             (cond ((symbolp rule) rule)
                   ((eql (cadr rule) :eval)
                    (cons (car rule) (cddr rule)))
                   (t
                    (destructuring-bind (rhs &key (guard t)) (rest rule)
                      `(,(car rule)
                        (when ,guard (yield-rewrite ,rhs))))))))
    `(eval-always (setf (get ',name 'rules) ',(mapcar #'canonicalize rules)))))

(defmacro yield-rewrite (rhs)
  "Inside :EVAL rules, yield a candidate rewrite with RHS as template."
  (declare (ignore rhs))
  (error "YIELD-REWRITE must be used in :EVAL rules in `defrw' or `defrw*'."))

(defmacro get-analysis-data (name term)
  "What analysis accessor NAME expands to.

Backends `macrolet' bind this placeholder inside `defrw', `defrw*' and `define-analysis'."
  (declare (ignore term))
  (error "Analysis accessor ~S can only be used inside `defrw', `defrw*' or `define-analysis'."
         name))

(defmacro define-analysis ((name &key merge bottom (type t)) &body clauses)
  "Define analysis NAME and a macro NAME that takes a single term argument and
returns its NAME analysis value. The macro can only be used inside `defrw',
`defrw*' or `define-analysis'.

MERGE should evaluate to a function that takes two arguments and return their
lattice merge, and BOTTOM should evaluate to the lattice bottom element.

Each CLAUSE should be of form (PAT BODY...). BODY should evaluates to the
analysis value for the term matching PAT. It's tolerated for such value to be
not of TYPE, as long as merging it with a value of TYPE produces a result of
TYPE."
  `(progn
     (defmacro ,name (term)
       `(get-analysis-data ,',name ,term))
     (eval-always
       (setf (get ',name 'analysis)
             (list :merge-form ',merge :bottom ,bottom :type ',type
                   :clauses '(,@clauses))))))

;;; The stochastic backend

(defmacro precompile-stochastic-rule-set (name cost &key (proxy-cost cost) analyses)
  "Compile rule set NAME at compile time for STOCHASTIC-SEARCH with the same COST,
PROXY-COST and ANALYSES (unevaluated)."
  (let ((rules (get-rules-resolve-symbols name))
        (analyses-alist (analyses-alist cost proxy-cost analyses)))
    `(%precompile-rule-set ',rules ',name ',cost ',proxy-cost ',analyses ',analyses-alist)))

;;; Searching in other processes: the `:workers' of STOCHASTIC-SEARCH.
;;;
;;; A worker is a process that runs WORKER-LOOP: it reads forms from its
;;; standard input, evaluates each and prints (:RESULT value...) or
;;; (:ERROR "message") on a line of its standard output.  WORKERS is a list
;;; of such processes as UIOP:LAUNCH-PROGRAM returns them, started with
;;; :INPUT :STREAM :OUTPUT :STREAM.

(defun get-floating-point-modes ()
  '(:traps (:overflow :invalid :divide-by-zero) :rounding-mode :nearest
    :current-exceptions nil :accrued-exceptions nil :fast-mode nil))

(defun set-floating-point-modes (&rest modes)
  (declare (ignore modes))
  (values))

(defun worker-loop ()
  "Serve searches for another process: read forms from standard input, print
what each evaluates to.  Return at the end of the input."
  (with-standard-io-syntax
    (loop
      (handler-case
          (prin1 (cons :result (multiple-value-list (eval (read)))))
        (end-of-file () (return))
        (serious-condition (c)
          (prin1 (cons :error (princ-to-string c)))))
      (terpri)
      (finish-output))))

(defun %worker-reply (proc)
  (with-standard-io-syntax (read (process-info-output proc))))

(defun %search-with-workers (term rule-set cost args)
  ;; If user sets any budget parameter, don't set MAX-RESTART=64.
  (unless (get-properties args '(:max-restart))
    (when (or (get-properties args '(:target-cost)) (get-properties args '(:max-time)))
      (setf (getf args :max-restart) nil)))
  (let* ((workers (getf args :workers))
         (seed (getf args :seed 0))
         (stride (getf args :stride 1))
         (n-workers (length workers)))
    (multiple-value-bind (nproc rem) (floor (getf args :nproc 1) n-workers)
      (loop for proc in workers
            for i from 0
            for nproc-1 = (if (< i rem) (1+ nproc) nproc)
            do (let ((stream (process-info-input proc)))
                 (with-standard-io-syntax
                   (write `(set-floating-point-modes ',(get-floating-point-modes))
                          :stream stream)
                   (terpri stream)
                   (write `(apply #'stochastic-search
                                  ',term ',rule-set ',cost
                                  :seed ',(+ seed (* i stride))
                                  :stride ',(* n-workers stride)
                                  :nproc ',nproc-1
                                  ',(remove-from-plist args :workers :nproc :seed :stride))
                          :stream stream)
                   (terpri stream)
                   (finish-output stream)))))
    ;; Every worker answers each of the two forms sent; the search is the
    ;; second.  All the answers are read before any is looked at, so that an
    ;; error in one worker leaves nothing behind in the others.
    (let ((replies (mapcar (lambda (proc)
                             (%worker-reply proc)
                             (%worker-reply proc))
                           workers)))
      (dolist (reply replies)
        (ecase (car reply)
          (:result)
          (:error (error "Error in worker: ~a"
                         (if (consp (cdr reply)) (cadr reply) (cdr reply))))))
      (values-list (reduce #'%reduce-stochastic-result replies :key #'cdr)))))
