;;;; Deterministic searches whose full trajectories are compared between the
;;;; original (SBCL) and rust-ggs.  Loaded after bench/workloads.lisp and
;;;; bench/workloads-user.lisp.

(in-package :ggs-user)

(defun show-search (name term rule-set cost &rest args)
  (let ((*print-pretty* nil))
    (multiple-value-bind (best best-cost plist)
        (handler-bind ((warning #'muffle-warning))
          (apply #'stochastic-search term rule-set cost :save-full-history t args))
      (format t "~&== ~a ~s~%" name args)
      (format t "best ~s~%cost ~s~%accepted ~s restarts ~s~%"
              best best-cost (getf plist :n-accepted) (getf plist :n-restart))
      (dolist (run (getf plist :full-history))
        (format t "seed ~s~%" (getf run :seed))
        (dolist (move (cddr run))
          (format t " ~s ~s ~s~%" (getf move :cost) (getf move :ruleset) (getf move :term)))))))

(dolist (w *workloads*)
  (destructuring-bind (name term rule-set cost &rest args) w
    (let ((big (> (length (let ((*print-pretty* nil)) (princ-to-string term))) 1000)))
      (apply #'show-search name term rule-set cost
             :max-restart 3 :max-stall (if big 40 150) args)
      (apply #'show-search name term rule-set cost
             :seed 7 :stride 3 :max-restart 4 :max-stall (if big 20 60) :beta 1.25 args)
      (apply #'show-search name term rule-set cost
             :seed 100 :max-restart 2 :max-stall (if big 20 80) :hard-walk 5 :soft-walk 3 :soft-stall 10
             (let ((rest (copy-list args)))
               (remf rest :soft-walk) (remf rest :soft-stall) rest)))))
