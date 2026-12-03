;;;; A small stand-in for the FiveAM forms the upstream test suites use:
;;;; DEF-SUITE*, DEF-SUITE, IN-SUITE, DEF-TEST, TEST, IS, IS-TRUE, IS-FALSE,
;;;; SIGNALS, FINISHES, PASS, FAIL and RUN!.  Tests run in definition order;
;;;; every check is counted, and an error escaping a test counts as one failure.
;;;; Suites nest as in FiveAM: (RUN! SUITE) runs the tests of SUITE and of the
;;;; suites defined :IN it.

(defvar *5am-tests* '())
(defvar *5am-pass* 0)
(defvar *5am-fail* 0)
(defvar *5am-current* nil)
;; The suite new tests go into, and each suite's parent.
(defvar *5am-suite* nil)
(defvar *5am-parents* '())

(defun %5am-def-suite (name in)
  (let ((entry (assoc name *5am-parents*)))
    (if entry
        (setf (cdr entry) in)
        (push (cons name in) *5am-parents*)))
  name)

(defmacro def-suite (name &key description in)
  (declare (ignore description))
  `(%5am-def-suite ',name ',in))
(defmacro def-suite* (name &key description in)
  (declare (ignore description))
  `(setq *5am-suite* (%5am-def-suite ',name ',in)))
(defmacro in-suite (name) `(setq *5am-suite* ',name))
(defmacro in-suite* (name &key description in)
  (declare (ignore description))
  `(setq *5am-suite* (%5am-def-suite ',name ',in)))

(defun %5am-register (name function &optional (suite *5am-suite*))
  ;; Like FiveAM, a test runs in the package it was defined in.
  (let ((entry (assoc name *5am-tests*)))
    (if entry
        (setf (cdr entry) (list function suite *package*))
        (setq *5am-tests* (append *5am-tests* (list (list name function suite *package*))))))
  name)

(defun %5am-in-suite-p (suite wanted)
  (loop
    (cond ((eq suite wanted) (return t))
          ((null suite) (return nil)))
    (setq suite (cdr (assoc suite *5am-parents*)))))

(defmacro def-test (name (&key suite &allow-other-keys) &body body)
  `(%5am-register ',name (lambda () ,@body) ,@(when suite `(',suite))))

(defmacro test (name &body body)
  `(%5am-register ',(if (consp name) (car name) name)
                  (lambda () ,@(if (stringp (car body)) (cdr body) body))))

(defun %5am-pass ()
  (incf *5am-pass*)
  t)

(defun %5am-fail (form reason)
  (incf *5am-fail*)
  (let ((*print-pretty* nil))
    (format t "~&  FAIL in ~a: ~s~@[~%    ~a~]~%" *5am-current* form reason))
  nil)

(defmacro is (test &rest reason-args)
  `(if ,test
       (%5am-pass)
       (%5am-fail ',test ,(if reason-args `(format nil ,@reason-args) nil))))

(defmacro is-true (form &rest reason-args) `(is ,form ,@reason-args))
(defmacro is-false (form &rest reason-args) `(is (not ,form) ,@reason-args))

(defmacro pass (&rest ignore) (declare (ignore ignore)) `(%5am-pass))
(defmacro fail (&rest reason-args)
  `(%5am-fail 'fail ,(if reason-args `(format nil ,@reason-args) nil)))

(defmacro signals (condition-spec &body body)
  (let ((condition (if (consp condition-spec) (car condition-spec) condition-spec))
        (block-name (gensym "SIGNALS")))
    `(block ,block-name
       (handler-bind ((,condition (lambda (c)
                                    (declare (ignore c))
                                    (return-from ,block-name (%5am-pass)))))
         ,@body)
       (%5am-fail '(signals ,condition-spec ,@body) "Failed to signal the condition."))))

(defmacro finishes (&body body)
  (let ((ok (gensym "OK")))
    `(let ((,ok nil))
       (unwind-protect (progn ,@body (setq ,ok t))
         (if ,ok (%5am-pass) (%5am-fail '(finishes ,@body) "Did not finish."))))))

(defun run! (&optional suite)
  "Run the tests of SUITE and of the suites in it; all tests without SUITE."
  (setq *5am-pass* 0 *5am-fail* 0)
  (dolist (entry *5am-tests*)
    (when (or (null suite) (%5am-in-suite-p (car (cdr (cdr entry))) suite))
      (let ((*5am-current* (car entry))
            (*package* (car (cdr (cdr (cdr entry))))))
        (handler-case (funcall (car (cdr entry)))
          (error (c)
            (%5am-fail (car entry) (format nil "Unexpected error: ~a" c)))))))
  (format t "~&Did ~a checks.~%   Pass: ~a~%   Fail: ~a~%" (+ *5am-pass* *5am-fail*) *5am-pass* *5am-fail*)
  (zerop *5am-fail*))
