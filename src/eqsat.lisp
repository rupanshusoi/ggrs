;;;; The equality saturation backend: the part that is written in Lisp.
;;;;
;;;; The e-graph, the matcher, the rule and analysis compilers and extraction
;;;; are native (src/eqsat/); what is here sits on top of them and follows
;;;; `eqsat/run.lisp' of the original.

(define-condition match-limit-exceeded (error)
  ((name :initarg :name)
   (rule :initarg :rule)
   (match-limit :initarg :match-limit))
  (:report (lambda (c s)
             (format s "Match limit ~a for rule ~a ~a exceeded."
                     (slot-value c 'match-limit)
                     (slot-value c 'name)
                     (slot-value c 'rule)))))

;;; The conditions of the linear programming library behind `lp-extract'.

(define-condition parsing-error (error)
  ((description :initarg :description :reader description)))

(define-condition nonlinear-error (parsing-error)
  ((expression :initarg :expression :reader nonlinear-expression)))

(define-condition invalid-bounds-error (parsing-error)
  ((var :initarg :var) (ub :initarg :ub) (lb :initarg :lb)))

(define-condition solver-error (error) ())

(define-condition unbounded-problem-error (solver-error) ()
  (:report "Problem is unbounded"))

(define-condition infeasible-problem-error (solver-error) ()
  (:report "Problem has no feasible region"))

(defmacro do-enode-args ((arg-var enode &optional result) &body body)
  "Evaluate BODY with each successive argument of ENODE bound to ARG-VAR, and
return RESULT.  ARG-VAR can be a list (ARG-VAR INDEX-VAR)."
  (let ((slot-var (if (consp arg-var) (car arg-var) arg-var))
        (index-var (if (consp arg-var) (car (cdr arg-var)) nil))
        (node (gensym "ENODE"))
        (i (gensym "I")))
    `(let ((,node ,enode))
       (dotimes (,i (enode-n-args ,node) ,result)
         (let ((,slot-var (enode-arg ,i ,node))
               ,@(when index-var `((,index-var ,i))))
           ,@body)))))

(defmacro precompile-eqsat-rule-set (name)
  "Compile rule set NAME for `run-rewrites' now, instead of when it first runs."
  (let ((rules (get-rules name)))
    `(let ((rules (get-rules ',name)))
       (unless (equal rules ',rules)
         (warn "Rule set ~A changed between compile and load time" ',name))
       ,@(mapcar (lambda (rule)
                   (if (symbolp rule)
                       `(precompile-eqsat-rule-set ,rule)
                       `(%precompile-eqsat-rule ',name ',rule)))
                 rules)
       ',name)))

(defun alist-like-get (key-or-keys alist-like &optional default)
  "If KEY-OR-KEYS is a list, earlier key takes precedence (like an inheritance
hierarchy)."
  (typecase alist-like
    (cons
     (dolist (key (ensure-list key-or-keys))
       (let ((entry (assoc key alist-like)))
         (when entry
           (return-from alist-like-get (cdr entry)))))
     (let ((entry (assoc t alist-like)))
       (if entry (cdr entry) default)))
    (t alist-like)))

(defstruct (backoff-state (:constructor %make-backoff-state))
  (ban-until-table (make-hash-table))
  (ban-times-table (make-hash-table))
  initial-match-limit initial-ban-length)

(defun make-backoff-state (&key (initial-match-limit 1000) (initial-ban-length 5))
  "Can be passed as `:backoff-state' argument to `run-rewrites' to schedule rules
in the style of egg's BackoffScheduler. INITIAL-MATCH-LIMIT and
INITIAL-BAN-LENGTH can either be numbers that specify the respective values for
all rules, or alists of form ((RULE . VALUE) ...) that provide rule-specific
configurations. If RULE names a rule set, VALUE applies to each individual rule
included in that rule set. Explicit NIL VALUE disables backoff scheduling for
applicable rules. If RULE is T, VALUE specifies the default value for all
rules. When multiple configuration values are applicable for a rule, the most
specific one takes precedence. INITIAL-BAN-LENGTH defaults to 5 when no value is
specified and INITIAL-MATCH-LIMIT defaults to 1000 when no value is specified."
  (%make-backoff-state :initial-match-limit initial-match-limit
                       :initial-ban-length initial-ban-length))

(defun run-rewrites (rule-sets &key verbose prune-constant backoff-state)
  "Run RULE-SETS on `*egraph*' for one iteration. RULE-SETS can be a symbol naming
a single rule set, or a list of such symbols. Return T if running RULE-SETS with
the same options repeatedly will no longer change `*egraph*', i.e. `*egraph*' is
saturated. PRUNE-CONSTANT can be nil or a predicate, such that if some constant
satisfies it, all other enodes within the same eclass are deleted. BACKOFF-STATE
can be nil or an object made by `make-backoff-state' which enables scheduling in
the style of egg's BackoffScheduler.

Note: this function does not call `egraph-rebuild' upfront. Particularly, if you
have added some terms to EGRAPH, you MUST call `egraph-rebuild' before calling
this function."
  (let* ((n-enodes (egraph-n-enodes *egraph*))
         (n-eclasses (egraph-n-eclasses *egraph*))
         (rules (mappend #'compiled-rules (ensure-list rule-sets)))
         (some-rule-banned nil))
    (when verbose (format t "Applying rules... "))
    (unwind-protect
         (dolist (entry rules)
           (let ((rule (car entry))
                 (included-names (cdr entry)))
             (cond (backoff-state
                    (let* ((ban-until-table (backoff-state-ban-until-table backoff-state))
                           (ban-times-table (backoff-state-ban-times-table backoff-state))
                           (ban-until (gethash rule ban-until-table))
                           (ban-times (gethash rule ban-times-table 0))
                           (initial-match-limit
                             (alist-like-get included-names
                                             (backoff-state-initial-match-limit backoff-state)
                                             1000))
                           (initial-ban-length
                             (alist-like-get included-names
                                             (backoff-state-initial-ban-length backoff-state)
                                             5))
                           (match-limit (and initial-match-limit initial-ban-length
                                             (min (ash initial-match-limit ban-times)
                                                  most-positive-fixnum))))
                      (cond ((not ban-until)
                             (handler-case (funcall rule :match-limit match-limit)
                               (match-limit-exceeded (c)
                                 (when verbose (format t "~&~a~%" c))
                                 (setf some-rule-banned t)
                                 (setf (gethash rule ban-until-table)
                                       (1- (ash initial-ban-length ban-times)))
                                 (incf (gethash rule ban-times-table 0)))))
                            (t (setf some-rule-banned t)
                               (if (> ban-until 1)
                                   (decf (gethash rule ban-until-table))
                                   (remhash rule ban-until-table))))))
                   (t (funcall rule)))))
      (when verbose (format t "Rebuilding... "))
      (egraph-rebuild :prune-constant prune-constant))
    (let ((n-enodes-1 (egraph-n-enodes *egraph*))
          (n-eclasses-1 (egraph-n-eclasses *egraph*)))
      (when verbose
        (format t "Done. ~a enodes, ~a eclasses~%" n-enodes-1 n-eclasses-1))
      (and (= n-enodes n-enodes-1) (= n-eclasses n-eclasses-1)
           (not some-rule-banned)))))
