;;;; Standard macros and functions that are easier to write in Lisp.
;;;; SETF, the modify macros and LOOP are implemented in Rust (macros.rs).

(defmacro when (test &body body) `(if ,test (progn ,@body) nil))
(defmacro unless (test &body body) `(if ,test nil (progn ,@body)))

(defmacro and (&rest forms)
  (if (null forms)
      t
      (if (null (cdr forms))
          (car forms)
          `(if ,(car forms) (and ,@(cdr forms)) nil))))

(defmacro or (&rest forms)
  (if (null forms)
      nil
      (if (null (cdr forms))
          (car forms)
          (let ((g (gensym "OR")))
            `(let ((,g ,(car forms))) (if ,g ,g (or ,@(cdr forms))))))))

(defmacro cond (&rest clauses)
  (if (null clauses)
      nil
      (let ((clause (car clauses)))
        (if (null (cdr clause))
            (let ((g (gensym "COND")))
              `(let ((,g ,(car clause))) (if ,g ,g (cond ,@(cdr clauses)))))
            (if (eq (car clause) t)
                `(progn ,@(cdr clause))
                `(if ,(car clause) (progn ,@(cdr clause)) (cond ,@(cdr clauses))))))))

(defmacro prog1 (first &body body)
  (let ((g (gensym "PROG1")))
    `(let ((,g ,first)) ,@body ,g)))

(defmacro prog2 (first second &body body)
  `(progn ,first (prog1 ,second ,@body)))

(defmacro return (&optional value) `(return-from nil ,value))

(defun %case-test (key keys test)
  ;; A few keys are compared one by one, which compiles to plain comparisons.
  (cond ((null keys) nil)
        ((null (cdr keys)) `(,test ,key ',(car keys)))
        ((null (nthcdr 4 keys)) `(if (,test ,key ',(car keys)) t ,(%case-test key (cdr keys) test)))
        (t `(member ,key ',keys :test (function ,test)))))

(defun %case-clauses (key clauses test)
  (mapcar (lambda (clause)
            (let ((keys (car clause))
                  (body (or (cdr clause) '(nil))))
              (cond ((or (eq keys t) (eq keys 'otherwise)) `(t ,@body))
                    ((listp keys) `(,(%case-test key keys test) ,@body))
                    (t `((,test ,key ',keys) ,@body)))))
          clauses))

(defmacro case (keyform &body clauses)
  (let ((g (gensym "KEY")))
    `(let ((,g ,keyform))
       (declare (ignorable ,g))
       (cond ,@(%case-clauses g clauses 'eql)))))

(defmacro ecase (keyform &body clauses)
  (let ((g (gensym "KEY")))
    `(let ((,g ,keyform))
       (cond ,@(%case-clauses g clauses 'eql)
             (t (error "~S fell through ECASE expression." ,g))))))

(defmacro ccase (keyform &body clauses) `(ecase ,keyform ,@clauses))

(defmacro switch ((keyform &key (test ''eql)) &body clauses)
  (let ((g (gensym "KEY")))
    `(let ((,g ,keyform))
       (cond ,@(mapcar (lambda (clause)
                         (if (or (eq (car clause) t) (eq (car clause) 'otherwise))
                             `(t ,@(cdr clause))
                             `((funcall ,test ,g ,(car clause)) ,@(cdr clause))))
                       clauses)))))

(defmacro string-case (keyform &body clauses)
  (let ((g (gensym "KEY")))
    `(let ((,g ,keyform))
       (cond ,@(%case-clauses g clauses 'equal)))))

(defun %typecase-clauses (key clauses)
  (mapcar (lambda (clause)
            (let ((body (or (cdr clause) '(nil))))
              (if (or (eq (car clause) t) (eq (car clause) 'otherwise))
                  `(t ,@body)
                  `((typep ,key ',(car clause)) ,@body))))
          clauses))

(defmacro typecase (keyform &body clauses)
  (let ((g (gensym "KEY")))
    `(let ((,g ,keyform))
       (declare (ignorable ,g))
       (cond ,@(%typecase-clauses g clauses)))))

(defmacro etypecase (keyform &body clauses)
  (let ((g (gensym "KEY")))
    `(let ((,g ,keyform))
       (cond ,@(%typecase-clauses g clauses)
             (t (error "~S fell through ETYPECASE expression." ,g))))))

(defmacro ctypecase (keyform &body clauses) `(etypecase ,keyform ,@clauses))

(defun %split-declarations (body)
  (let ((decls nil))
    (tagbody
     top
       (when (and (consp body) (consp (car body)) (eq (car (car body)) 'declare))
         (setq decls (cons (car body) decls))
         (setq body (cdr body))
         (go top)))
    (cons (reverse decls) body)))

(defmacro dolist ((var list &optional result) &body body)
  (let ((g (gensym "LIST")) (top (gensym "TOP")) (end (gensym "END")))
    `(block nil
       (let ((,g ,list))
         (tagbody
          ,top
            (if (endp ,g) (go ,end))
            (let ((,var (car ,g))) ,@body)
            (setq ,g (cdr ,g))
            (go ,top)
          ,end))
       ,@(if result `((let ((,var nil)) (declare (ignorable ,var)) ,result)) '(nil)))))

(defmacro dotimes ((var count &optional result) &body body)
  (let ((n (gensym "N")) (i (gensym "I")) (top (gensym "TOP")) (end (gensym "END")))
    `(block nil
       (let ((,n ,count) (,i 0))
         (tagbody
          ,top
            (if (>= ,i ,n) (go ,end))
            (let ((,var ,i)) ,@body)
            (setq ,i (+ ,i 1))
            (go ,top)
          ,end)
         ,@(if result `((let ((,var ,i)) (declare (ignorable ,var)) ,result)) '(nil))))))

(defun %do-expansion (let-op set-op varlist end body)
  (let ((top (gensym "TOP"))
        (split (%split-declarations body)))
    `(block nil
       (,let-op ,(mapcar (lambda (v) (if (consp v) (list (car v) (car (cdr v))) v)) varlist)
         ,@(car split)
         (tagbody
          ,top
            (if ,(car end) (return (progn ,@(cdr end))))
            (tagbody ,@(cdr split))
            (,set-op ,@(mapcan (lambda (v)
                                 (if (and (consp v) (cdr (cdr v)))
                                     (list (car v) (car (cdr (cdr v))))
                                     nil))
                               varlist))
            (go ,top))))))

(defmacro do (varlist end &body body) (%do-expansion 'let 'psetq varlist end body))
(defmacro do* (varlist end &body body) (%do-expansion 'let* 'setq varlist end body))

(defmacro prog (bindings &body body)
  (let ((split (%split-declarations body)))
    `(block nil (let ,bindings ,@(car split) (tagbody ,@(cdr split))))))

(defmacro prog* (bindings &body body)
  (let ((split (%split-declarations body)))
    `(block nil (let* ,bindings ,@(car split) (tagbody ,@(cdr split))))))

(defmacro multiple-value-list (form) `(multiple-value-call (function list) ,form))

(defmacro multiple-value-setq (vars form)
  (let ((temps (mapcar (lambda (v) (declare (ignore v)) (gensym "V")) vars)))
    `(multiple-value-bind ,temps ,form
       ,@(mapcar (lambda (v tmp) `(setq ,v ,tmp)) vars temps)
       ,(car temps))))

(defmacro nth-value (n form) `(nth ,n (multiple-value-list ,form)))

(defmacro named-lambda (name lambda-list &body body)
  (declare (ignore name))
  `(lambda ,lambda-list ,@body))

(defmacro with-gensyms (names &body body)
  `(let ,(mapcar (lambda (n)
                   (if (consp n)
                       `(,(car n) (gensym ,(string (car (cdr n)))))
                       `(,n (gensym ,(string n)))))
                 names)
     ,@body))

(defmacro with-unique-names (names &body body) `(with-gensyms ,names ,@body))

(defmacro once-only (names &body body)
  (let ((gensyms (mapcar (lambda (n) (declare (ignore n)) (gensym "ONCE")) names))
        (vars (mapcar (lambda (n) (if (consp n) (car n) n)) names))
        (inits (mapcar (lambda (n) (if (consp n) (car (cdr n)) n)) names)))
    `(let ,(mapcar (lambda (g) `(,g (gensym "O"))) gensyms)
       (list 'let (list ,@(mapcar (lambda (g init) `(list ,g ,init)) gensyms inits))
             (let ,(mapcar (lambda (v g) `(,v ,g)) vars gensyms)
               ,@body)))))

(defun %binding-list (bindings)
  (if (and (consp bindings) (symbolp (car bindings)))
      (list bindings)
      bindings))

(defmacro if-let (bindings then &optional else)
  (let ((bindings (%binding-list bindings)))
    `(let ,bindings (if (and ,@(mapcar (function car) bindings)) ,then ,else))))

(defmacro when-let (bindings &body body)
  (let ((bindings (%binding-list bindings)))
    `(let ,bindings (when (and ,@(mapcar (function car) bindings)) ,@body))))

(defmacro when-let* (bindings &body body)
  (let ((bindings (%binding-list bindings)))
    (if (null bindings)
        `(progn ,@body)
        `(let (,(car bindings))
           (when ,(car (car bindings))
             (when-let* ,(cdr bindings) ,@body))))))

(defmacro assert (test &optional places datum &rest args)
  (declare (ignore places))
  `(unless ,test
     ,(if datum
          `(error ,datum ,@args)
          `(error "The assertion ~S failed." ',test))))

(defmacro check-type (place type &optional string)
  (declare (ignore string))
  `(unless (typep ,place ',type)
     (error 'simple-type-error :datum ,place :expected-type ',type)))

(defmacro deftype (name lambda-list &body body)
  `(progn (%deftype ',name (lambda ,lambda-list ,@body)) ',name))

(defmacro define-symbol-macro (name expansion)
  `(progn (%define-symbol-macro ',name ',expansion) ',name))

(defmacro defsetf (name &rest rest)
  (if (and (car rest) (symbolp (car rest)))
      `(progn
         (%defsetf-expander ',name
                            (lambda (value &rest args)
                              (append (list ',(car rest)) args (list value))))
         ',name)
      `(progn
         (%defsetf-expander ',name (lambda (,(car (car (cdr rest))) ,@(car rest)) ,@(cdr (cdr rest))))
         ',name)))

(defun %modify-macro-args (lambda-list)
  (let ((fixed nil) (rest nil) (mode nil))
    (dolist (p lambda-list)
      (cond ((eq p '&optional) (setq mode :optional))
            ((eq p '&rest) (setq mode :rest))
            ((eq mode :rest) (setq rest p))
            (t (setq fixed (cons (if (consp p) (car p) p) fixed)))))
    (values (reverse fixed) rest)))

(defmacro define-modify-macro (name lambda-list function &optional doc)
  (declare (ignore doc))
  (multiple-value-bind (fixed rest) (%modify-macro-args lambda-list)
    (let ((place (gensym "PLACE")))
      `(defmacro ,name (,place ,@lambda-list)
         (list 'setf ,place (list* ',function ,place ,@fixed ,rest))))))

;;; Conditions

(defmacro define-condition (name parents slots &rest options)
  (let ((report (car (cdr (assoc :report options)))))
    `(progn
       (%define-condition
        ',name ',parents
        (list ,@(mapcar (lambda (slot)
                          (let* ((slot (if (consp slot) slot (list slot)))
                                 (opts (cdr slot)))
                            `(list ',(car slot) ',(getf opts :initarg)
                                   ,(if (%plist-find opts :initform)
                                        `(lambda () ,(getf opts :initform))
                                        nil))))
                        slots))
        ,(cond ((stringp report) report)
               (report `(function ,report))
               (t nil)))
       ,@(mapcan (lambda (slot)
                   (let ((out nil))
                     (when (consp slot)
                       (do ((opts (cdr slot) (cdr (cdr opts))))
                           ((null opts))
                         (when (or (eq (car opts) :reader) (eq (car opts) :accessor))
                           (setq out (cons `(defun ,(car (cdr opts)) (condition)
                                              (slot-value condition ',(car slot)))
                                           out)))))
                     out))
                 slots)
       ',name)))

(defmacro handler-case (form &rest clauses)
  (let ((no-error (assoc :no-error clauses)))
    (if no-error
        (let ((normal (gensym "NORMAL")) (outer (gensym "OUTER")))
          `(block ,outer
             (multiple-value-call (lambda ,(car (cdr no-error)) ,@(cdr (cdr no-error)))
               (block ,normal
                 (return-from ,outer
                   (handler-case (return-from ,normal ,form)
                     ,@(remove no-error clauses)))))))
        (let ((block (gensym "HANDLER-CASE"))
              (var (gensym "CONDITION"))
              (tags (mapcar (lambda (c) (declare (ignore c)) (gensym "CLAUSE")) clauses)))
          `(block ,block
             (let ((,var nil))
               (declare (ignorable ,var))
               (tagbody
                  (handler-bind ,(mapcar (lambda (clause tag)
                                           `(,(car clause) (lambda (c) (setq ,var c) (go ,tag))))
                                         clauses tags)
                    (return-from ,block ,form))
                  ,@(mapcan (lambda (clause tag)
                              (list tag
                                    `(return-from ,block
                                       ,(if (car (cdr clause))
                                            `(let ((,(car (car (cdr clause))) ,var))
                                               ,@(cdr (cdr clause)))
                                            `(locally ,@(cdr (cdr clause)))))))
                            clauses tags))))))))

(defmacro progv (symbols values &body body)
  `(%progv ,symbols ,values (lambda () ,@body)))

(defmacro ignore-errors (&body body)
  `(handler-case (progn ,@body)
     (error (c) (values nil c))))

(defmacro with-simple-restart ((name format-control &rest args) &body body)
  (declare (ignore name format-control args))
  `(progn ,@body))

(defmacro restart-case (form &rest clauses)
  (declare (ignore clauses))
  form)

(defun cerror (continue-string datum &rest args)
  (declare (ignore continue-string))
  (apply (function error) datum args))

(defun condition-message (condition) (princ-to-string condition))

;;; Streams

(defmacro with-output-to-string ((var &optional string) &body body)
  (declare (ignore string))
  `(let ((,var (make-string-output-stream)))
     ,@body
     (get-output-stream-string ,var)))

(defmacro with-input-from-string ((var string) &body body)
  `(let ((,var (make-string-input-stream ,string))) ,@body))

(defmacro with-open-stream ((var stream) &body body)
  `(let ((,var ,stream))
     (unwind-protect (progn ,@body)
       (when ,var (close ,var)))))

(defmacro with-open-file ((var path &rest options) &body body)
  `(with-open-stream (,var (open ,path ,@options)) ,@body))

(defun read-file-into-string (path &key external-format)
  (declare (ignore external-format))
  (with-open-file (in path)
    (with-output-to-string (out)
      (loop for char = (read-char in nil nil)
            while char
            do (write-char char out)))))

(defun read-file-string (path &key) (read-file-into-string path))

(defun read-file-lines (path &key)
  (with-open-file (in path)
    (loop for line = (read-line in nil nil)
          while line
          collect line)))

(defun read-file-forms (path &key)
  (with-open-file (in path)
    (let ((eof (list nil)))
      (loop for form = (read in nil eof)
            until (eq form eof)
            collect form))))

(defun read-file-form (path &key) (car (read-file-forms path)))

(defun write-string-into-file (string path &key (if-exists :error) (if-does-not-exist :create) external-format)
  (declare (ignore external-format))
  (with-open-file (out path :direction :output :if-exists if-exists :if-does-not-exist if-does-not-exist)
    (write-string string out))
  string)

(defmacro with-standard-io-syntax (&body body)
  `(let ((*print-pretty* nil) (*print-readably* t) (*print-escape* t))
     ,@body))

(defmacro print-unreadable-object ((object stream &key type identity) &body body)
  (declare (ignore identity))
  `(progn
     (write-string "#<" ,stream)
     ,@(when type `((princ (type-of ,object) ,stream) (write-string " " ,stream)))
     ,@body
     (write-string ">" ,stream)
     nil))

(defmacro time (form)
  (let ((start (gensym "START")) (values (gensym "VALUES")))
    `(let* ((,start (get-internal-real-time))
            (,values (multiple-value-list ,form)))
       (format *trace-output* "~&Evaluation took:~%  ~,3F seconds of real time~%"
               (/ (- (get-internal-real-time) ,start) 1000000.0))
       (values-list ,values))))

;;; Structures

(defmacro defstruct (name-and-options &rest slots)
  (let* ((name (if (consp name-and-options) (car name-and-options) name-and-options))
         (options (if (consp name-and-options) (cdr name-and-options) nil))
         (conc-name (symbolicate name "-"))
         (constructor (symbolicate "MAKE-" name))
         (predicate (symbolicate name "-P"))
         (copier (symbolicate "COPY-" name))
         (include nil))
    (dolist (o options)
      (let ((key (if (consp o) (car o) o))
            (arg (if (consp o) (car (cdr o)) nil)))
        (cond ((eq key :conc-name) (setq conc-name (if arg arg "")))
              ((eq key :constructor) (setq constructor arg))
              ((eq key :predicate) (setq predicate arg))
              ((eq key :copier) (setq copier arg))
              ((eq key :include) (setq include arg)))))
    (when (stringp (car slots)) (setq slots (cdr slots)))
    (let* ((own (mapcar (lambda (s) (if (consp s) (list (car s) (car (cdr s))) (list s nil))) slots))
           (all (append (if include (%struct-slots include) nil) own))
           (index -1))
      `(progn
         (%defstruct ',name ',include ',all)
         ,@(when constructor
             `((defun ,constructor (&key ,@all)
                 (%make-struct ',name ,@(mapcar (function car) all)))))
         ,@(when predicate `((defun ,predicate (object) (%struct-p object ',name))))
         ,@(when copier `((defun ,copier (object) (copy-structure object))))
         ,@(mapcan (lambda (s)
                     (setq index (+ index 1))
                     (let ((accessor (symbolicate conc-name (car s))))
                       (list `(defun ,accessor (object) (%struct-ref object ,index))
                             `(defun (setf ,accessor) (value object) (%struct-set object ,index value)))))
                   all)
         ',name))))

;;; Odds and ends that scripts written for the original may contain.

(defmacro eval-always (&body body) `(progn ,@body))
(defmacro defconst (name value &optional doc) (declare (ignore doc)) `(defconstant ,name ,value))
(defmacro define-compiler-macro (&rest ignore) (declare (ignore ignore)) nil)
(defmacro defsubst (name lambda-list &body body) `(defun ,name ,lambda-list ,@body))
(defmacro -> (&rest ignore) (declare (ignore ignore)) nil)
(defmacro without-package-locks (&body body) `(progn ,@body))

(defun require (&rest ignore) (declare (ignore ignore)) nil)
(defun provide (&rest ignore) (declare (ignore ignore)) nil)
(defun quickload (&rest ignore) (declare (ignore ignore)) t)
(defun load-system (&rest ignore) (declare (ignore ignore)) t)
(defun test-system (&rest ignore) (declare (ignore ignore)) t)

(defun mapcar* (function &rest lists) (apply (function mapcar) function lists))

(defun get-properties (plist indicator-list)
  (do ((tail plist (cddr tail)))
      ((null tail) (values nil nil nil))
    (when (member (car tail) indicator-list)
      (return (values (car tail) (cadr tail) tail)))))

;;; Packages

(defmacro in-package (name)
  `(%in-package ,(string name)))

(defmacro defpackage (name &rest options)
  `(%defpackage ,(string name) ',options))

(defmacro define-package (name &rest options)
  `(%defpackage ,(string name) ',options))
