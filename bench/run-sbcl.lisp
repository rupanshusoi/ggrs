;;;; Baseline driver: load the original ggs under SBCL and time each workload.
;;;;   sbcl --noinform --no-userinit --non-interactive --load bench/run-sbcl.lisp [seconds [name-substring]]
;;;; The original is looked for in $GGS_ORIGINAL, by default ../ggs next to this
;;;; repository; Quicklisp provides its dependencies.
(load "~/quicklisp/setup.lisp")
(push (let ((dir (sb-ext:posix-getenv "GGS_ORIGINAL")))
        (if (and dir (plusp (length dir)))
            (pathname (concatenate 'string (string-right-trim "/" dir) "/"))
            (truename (merge-pathnames "../../ggs/"
                                       (make-pathname :name nil :type nil
                                                      :defaults (or *load-truename* *default-pathname-defaults*))))))
      asdf:*central-registry*)
(ql:quickload :ggs :silent t)
(in-package :ggs-user)
(load (merge-pathnames "workloads.lisp" (or *load-truename* *default-pathname-defaults*)))
(load (merge-pathnames "workloads-user.lisp" (or *load-truename* *default-pathname-defaults*)))
(load (merge-pathnames "bench.lisp" (or *load-truename* *default-pathname-defaults*)))

(bench (let ((arg (second sb-ext:*posix-argv*))) (if arg (read-from-string arg) 2))
       (third sb-ext:*posix-argv*))
