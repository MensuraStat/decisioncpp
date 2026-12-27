#!/usr/bin/env bash
# Performance comparison tests for decisioncpp.
# Usage: ./run_perf.sh [repo_root]        (repo_root contains stat/; defaults to ../..)
#        PERF_REPS=5 ./run_perf.sh         (min-of-N timed runs per W, default 3)
#        CXX=clang++ ./run_perf.sh
#
# IMPORTANT: wall-clock columns are INFORMATIONAL ONLY. The only assertions in
# these programs are bit-for-bit identity across W (and declared golden paths).
# A faster W that changes one bit is reported as FAIL.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${1:-$(cd "$HERE/../.." && pwd)}"
CXX="${CXX:-g++}"
REPS="${PERF_REPS:-3}"
FLAGS="-std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I$ROOT -I$HERE -DPERF_REPS=$REPS"
BUILD="$HERE/.build"
mkdir -p "$BUILD"
pass=0; fail=0; warns=0
for src in "$HERE"/bench_*.cpp; do
    name="$(basename "$src" .cpp)"
    exe="$BUILD/$name"
    clog="$BUILD/$name.build.log"
    rlog="$BUILD/$name.run.log"
    if ! "$CXX" $FLAGS "$src" -o "$exe" 2>"$clog"; then
        echo "[BUILD-FAIL] $name"
        while IFS= read -r line; do echo "    $line"; done < "$clog"
        fail=$((fail+1))
        continue
    fi
    if [ -s "$clog" ]; then
        warns=$((warns+1))
        echo "[WARN] $name compiler diagnostics:"
        while IFS= read -r line; do echo "    $line"; done < "$clog"
    fi
    if "$exe" >"$rlog" 2>&1; then
        while IFS= read -r line; do echo "$line"; done < "$rlog"
        pass=$((pass+1))
    else
        echo "[RUN-FAIL] $name"
        while IFS= read -r line; do echo "$line"; done < "$rlog"
        fail=$((fail+1))
    fi
done
echo
echo "=== perf tests: PASS=$pass FAIL=$fail BUILD_WARN=$warns ==="
echo "    compiler: $CXX $FLAGS"
echo "    hardware: $(nproc) logical CPUs visible to this process"
echo "    NOTE: wall-clock is informational; bit-for-bit identity is the only assertion."
[ "$fail" -eq 0 ]
