;;;; Time every workload: proposals per second of STOCHASTIC-SEARCH.
;;;; Shared verbatim by the original ggs (SBCL) and rust-ggs.

(in-package :ggs-user)

(defun bench (seconds &optional only)
  (dolist (w *workloads*)
    (destructuring-bind (name term rule-set cost &rest args) w
      (when (or (null only) (search only name))
        (handler-bind ((warning #'muffle-warning))
          ;; warm up: compiles the rule set
          (apply #'stochastic-search term rule-set cost :max-time 0.05 args)
          (let ((start (get-internal-real-time)))
            (multiple-value-bind (best best-cost plist)
                (apply #'stochastic-search term rule-set cost :max-time seconds args)
              (declare (ignore best))
              (let ((elapsed (/ (- (get-internal-real-time) start)
                                (float internal-time-units-per-second 1d0))))
                (format t "~&~24a ~12,0f proposals/sec  (accepted ~a, restarts ~a, best ~a, ~,2fs)~%"
                        name (/ (getf plist :n-accepted) elapsed)
                        (getf plist :n-accepted) (getf plist :n-restart) best-cost elapsed)
                (finish-output))))))))
  (when (or (null only) (search only "cancel-readme/short"))
    (bench-short-calls seconds)))

(defun bench-short-calls (seconds)
  "Many searches of a few dozen proposals each, where setting a search up and
taking its result are most of the work."
  (let ((term '(+ (+ (- x) (+ y (- x))) (+ (- y) x)))
        (calls 0)
        (accepted 0))
    (handler-bind ((warning #'muffle-warning))
      (stochastic-search term 'cancel 'ast-size :max-restart 1))
    (let ((start (get-internal-real-time)))
      (flet ((elapsed ()
               (/ (- (get-internal-real-time) start)
                  (float internal-time-units-per-second 1d0))))
        (loop
          (dotimes (i 1000)
            (multiple-value-bind (best best-cost plist)
                (stochastic-search term 'cancel 'ast-size :seed (+ calls i) :max-restart 1)
              (declare (ignore best best-cost))
              (incf accepted (getf plist :n-accepted))))
          (incf calls 1000)
          (when (>= (elapsed) seconds)
            (return)))
        (let ((elapsed (elapsed)))
          (format t "~&~24a ~12,0f proposals/sec  (accepted ~a, ~a calls, ~,2f us per call, ~,2fs)~%"
                  "cancel-readme/short" (/ accepted elapsed)
                  accepted calls (/ (* elapsed 1d6) calls) elapsed)
          (finish-output))))))
