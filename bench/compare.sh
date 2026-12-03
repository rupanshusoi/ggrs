#!/bin/sh
# Proposals per second of the original ggs (SBCL) and of rust-ggs, side by side.
#   bench/compare.sh [seconds per workload] [rounds]
# The two implementations take turns for a number of rounds (default 3) and
# the median of each workload is reported, so that a noisy machine does not
# favour either.
set -e
cd "$(dirname "$0")/.."
SECONDS_EACH=${1:-1}
ROUNDS=${2:-3}
BIN=${GGS_BIN:-./target/release/ggs}
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
i=0
while [ "$i" -lt "$ROUNDS" ]; do
    sbcl --noinform --no-userinit --non-interactive --load bench/run-sbcl.lisp "$SECONDS_EACH" 2>/dev/null \
        | grep "proposals/sec" | awk '{print "sbcl", $1, $2}' >> "$OUT/all"
    "$BIN" bench/workloads.lisp bench/workloads-user.lisp bench/bench.lisp --eval "(bench $SECONDS_EACH)" 2>/dev/null \
        | grep "proposals/sec" | awk '{print "rust", $1, $2}' >> "$OUT/all"
    i=$((i + 1))
done
awk '
function median(list,    n, a, i, j, t) {
    n = split(list, a, " ")
    for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (a[j] + 0 < a[i] + 0) { t = a[i]; a[i] = a[j]; a[j] = t }
    return (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2
}
{
    if (!($2 in seen)) { seen[$2] = 1; order[++count] = $2 }
    runs[$1, $2] = runs[$1, $2] " " ($3 + 0)
}
END {
    printf "%-24s %14s %14s %8s\n", "workload", "SBCL ggs", "rust-ggs", "ratio"
    for (k = 1; k <= count; k++) {
        w = order[k]
        s = median(runs["sbcl", w]); r = median(runs["rust", w])
        printf "%-24s %14.0f %14.0f %7.2fx\n", w, s, r, (s > 0 ? r / s : 0)
    }
}' "$OUT/all"
