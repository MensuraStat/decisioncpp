#!/usr/bin/env bash
# Per-file tests for decisioncpp.
# Usage:  ./run_all.sh [repo_root]        (repo_root contains stat/; defaults to ../..)
# Each *_test.cpp includes exactly ONE stat/*.h and is compiled/run as its own process,
# so a header's self-containedness and its contract are checked independently.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${1:-$(cd "$HERE/../.." && pwd)}"
CXX="${CXX:-g++}"
FLAGS="-std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I$ROOT -I$HERE"
BUILD="$HERE/.build"
mkdir -p "$BUILD"
pass=0; fail=0; warns=0
for src in "$HERE"/*_test.cpp; do
    name="$(basename "$src" _test.cpp)"
    exe="$BUILD/${name}_test"
    clog="$BUILD/${name}.build.log"
    rlog="$BUILD/${name}.run.log"
    if ! "$CXX" $FLAGS "$src" -o "$exe" 2>"$clog"; then
        echo "[BUILD-FAIL] $name.h"
        while IFS= read -r line; do echo "    $line"; done < "$clog"
        fail=$((fail+1))
        continue
    fi
    if [ -s "$clog" ]; then
        warns=$((warns+1))
        echo "[WARN] $name.h compiler diagnostics:"
        while IFS= read -r line; do echo "    $line"; done < "$clog"
    fi
    if "$exe" >"$rlog" 2>&1; then
        while IFS= read -r line; do echo "$line"; done < "$rlog"
        pass=$((pass+1))
    else
        echo "[RUN-FAIL] $name.h"
        while IFS= read -r line; do echo "$line"; done < "$rlog"
        fail=$((fail+1))
    fi
done
echo "=== per-file tests: PASS=$pass FAIL=$fail BUILD_WARN=$warns ==="
echo "    compiler: $CXX $FLAGS"
[ "$fail" -eq 0 ]
