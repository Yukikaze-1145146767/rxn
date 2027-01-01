#!/usr/bin/env bash
# 只从 Git 已提交版本构建，保留所有逐轮数据和输出差分。
set -euo pipefail
mkdir -p build
d=$(mktemp -d build/cloud.XXXXXX)
echo "Results: $d"
c++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -c bench/bench.cpp -o "$d/bench.o"
for v in base pair quad; do
    case $v in
        base) rev=refs/tags/production-snapshot ;;
        pair) rev=refs/tags/reuse-pair-snapshot ;;
        quad) rev=refs/tags/reuse-quad-snapshot ;;
    esac
    git rev-parse --verify "$rev^{commit}" >> "$d/versions.txt"
    mkdir "$d/$v-src"
    git archive "$rev" | tar -x -C "$d/$v-src"
    cmake -S "$d/$v-src" -B "$d/$v-out" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$d/$v-out" -j 2
    ctest --test-dir "$d/$v-out" --output-on-failure --timeout 60
    lib="$d/$v-out/librxn.a"
    c++ -pthread "$d/bench.o" "$lib" -o "$d/$v"
    c++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -Isrc bench/reuse-check.cpp "$lib" -o "$d/check-$v"
    "$d/check-$v"
done
bash bench/k128-rotate.sh "$d/gemm" gemm 9 2 "$d/base" "$d/pair" "$d/quad"
for v in pair quad; do
    for suite in products compact multi; do
        bash bench/compare.sh "$d/base-out/librxn.a" "$d/$v-out/librxn.a" "$suite" \
            > "$d/$v-$suite.csv" 2> "$d/$v-$suite.log" || { cat "$d/$v-$suite.log" >&2; exit 1; }
        cat "$d/$v-$suite.log" >&2
        cat "$d/$v-$suite.csv"
    done
done
