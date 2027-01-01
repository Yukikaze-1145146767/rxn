#!/usr/bin/env bash
# 对同一个基准程序做六套完整差分，并验证 C 接口和分配约定。
set -euo pipefail
base=$1
out=$(mktemp -d build/check.XXXXXX)
echo "Writing results to $out"
for mode in release generic asan tsan; do
    args=(-DCMAKE_BUILD_TYPE=Release -DRXN_BUILD_BENCH=ON)
    if [[ $mode == generic ]]; then args+=(-DRXN_ENABLE_AVX2=OFF); fi
    if [[ $mode == asan || $mode == tsan ]]; then
        san="-fsanitize=thread"
        if [[ $mode == asan ]]; then
            san="-fsanitize=address,undefined -fno-sanitize-recover=all"
        fi
        flags="-O2 -pthread -g -fno-omit-frame-pointer $san"
        args=(-DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags")
    fi
    cmake -S . -B "$out/$mode" "${args[@]}" > "$out/$mode.log"
    cmake --build "$out/$mode" -j 2 >> "$out/$mode.log"
    ctest --test-dir "$out/$mode" --output-on-failure --timeout 60
done
"$out/release/rxn_c11"
cc -std=c11 -pedantic-errors -Iinclude -c tests/c11.c -o "$out/example.o"
c++ -pthread "$out/example.o" "$out/release/librxn.a" -o "$out/example"
"$out/example"
cc -std=c11 -pedantic-errors -O2 -Iinclude -c tests/allocations.c -o "$out/alloc.o"
c++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -c bench/bench.cpp -o "$out/bench.o"
c++ -pthread "$out/bench.o" "$base" -o "$out/baseline"
for mode in release generic; do
    lib="$out/$mode/librxn.a"
    c++ -pthread "$out/alloc.o" "$lib" -o "$out/alloc-$mode"
    "$out/alloc-$mode"
    echo "alloc $mode passed"
    c++ -pthread "$out/bench.o" "$lib" -o "$out/bench-$mode"
done
for suite in compact standard large focus products multi; do
    "$out/baseline" 1 2 "$out/ref" "$suite" > "$out/$suite.csv"
    for run in release-1 release-2 release-4 generic-2; do
        "$out/bench-${run%-*}" 1 "${run#*-}" "$out/test" "$suite" > "$out/$suite-$run.csv"
        cmp "$out/ref" "$out/test"
        echo "$suite $run $(wc -c < "$out/ref") ok"
    done
done
