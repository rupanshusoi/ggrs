#!/bin/sh
# Trajectory parity: the port must print exactly what the original ggs prints
# under SBCL (tests/golden/trajectories.sbcl.txt.gz) for every search in
# tests/golden/trajectories.lisp.  The environment is passed on, e.g.
#   GGS_JIT=0 tests/golden/check.sh
# The reference is made with the original library loaded in SBCL:
#   sbcl --non-interactive --load <ggs loader> --eval "(in-package :ggs-user)" \
#        --load bench/workloads.lisp --load bench/workloads-user.lisp \
#        --load tests/golden/trajectories.lisp | gzip > tests/golden/trajectories.sbcl.txt.gz
set -e
cd "$(dirname "$0")/../.."
BIN=${GGS_BIN:-./target/release/ggs}
want=$(zcat tests/golden/trajectories.sbcl.txt.gz | md5sum)
got=$("$BIN" bench/workloads.lisp bench/workloads-user.lisp tests/golden/trajectories.lisp 2>/dev/null | md5sum)
if [ "$want" = "$got" ]; then
    echo "trajectories: identical to SBCL"
else
    echo "trajectories: DIFFERENT from SBCL" >&2
    exit 1
fi
