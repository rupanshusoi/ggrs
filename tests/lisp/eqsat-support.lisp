;;;; Stand-ins for the libraries the upstream eqsat tests use besides FiveAM:
;;;; trivial-benchmark (a timer that samples the real time of a body) and
;;;; trivial-garbage.

(defun gc (&key full) (declare (ignore full)) nil)

(defstruct (timer (:constructor %make-timer)) (samples nil))

(defun make-instance (class &rest initargs)
  (declare (ignore initargs))
  (if (eq class 'timer)
      (%make-timer)
      (error "MAKE-INSTANCE: unknown class ~S" class)))

(defmacro with-sampling ((timer) &body body)
  (let ((start (gensym "START")))
    `(let ((,start (get-internal-real-time)))
       (multiple-value-prog1 (progn ,@body)
         (push (/ (- (get-internal-real-time) ,start)
                  (float internal-time-units-per-second 1d0))
               (timer-samples ,timer))))))

(defun report (timer)
  (let* ((samples (sort (copy-list (timer-samples timer)) #'<))
         (n (length samples))
         (total (reduce #'+ samples)))
    (if (zerop n)
        (format t "~&No samples.~%")
        (format t "~&REAL-TIME  samples ~a  total ~,6f  minimum ~,6f  maximum ~,6f  median ~,6f  average ~,6f~%"
                n total (first samples) (car (last samples))
                (nth (floor n 2) samples) (/ total n)))
    timer))
