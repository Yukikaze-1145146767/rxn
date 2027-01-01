#!/usr/bin/env bash
# Compare the fast 2048x2048 case across three releases with balanced order.
set -euo pipefail
if (( $# != 3 )); then
    echo "usage: bash bench/gemv_regression.sh earlier.a baseline.a candidate.a" >&2
    exit 1
fi
mkdir -p build
out=$(mktemp -d build/gemv.XXXXXX)
echo "Writing results to $out" >&2
cxx=${CXX:-c++}
"$cxx" -std=c++17 -O2 -pthread -ffp-contract=off -Iinclude -c bench/bench.cpp -o "$out/driver.o"
"$cxx" -pthread "$out/driver.o" "$1" -o "$out/earlier"
"$cxx" -pthread "$out/driver.o" "$2" -o "$out/base"
"$cxx" -pthread "$out/driver.o" "$3" -o "$out/new"
{
    echo 'round,version,mode,case,median_ns,q1_ns,q3_ns,reps'
    i=0
    for cycle in 1 2; do
        for order in 'earlier base new' 'new base earlier' 'base new earlier' \
                     'earlier new base' 'new earlier base' 'base earlier new'; do
            ((i+=1))
            for v in $order; do
                "$out/$v" 31 2 - focus gemv_2048 |
                    awk -v v="$v" -v i="$i" 'NR>1 {print i "," v "," $0}'
            done
        done
    done
} | tee "$out/runs.csv"
