#!/usr/bin/env bash
# 在单独副本中对照 A 条带的复用行数。正式计时与分段计时分开构建。
set -euo pipefail
out=$1
lib=$2
mkdir -p "$out"
if [[ ! -d "$out/src" ]]; then
    git archive HEAD src | tar -x -C "$out"
    patch -s -p1 -d "$out" < bench/cache-results/profile.patch
fi
flags=(-std=c++17 -O2 -DNDEBUG -pthread -ffp-contract=off -Iinclude -I"$out/src")
c++ "${flags[@]}" -c bench/bench.cpp -o "$out/bench.o"
c++ -pthread "$out/bench.o" "$lib" -o "$out/current"
for variant in 4x128 4x96 8x96 16x96; do
    defines=(-DSTRIPE_ROWS="${variant%x*}" -DPANEL_K="${variant#*x}")
    for mode in timed profile; do
        if [[ $mode == timed && $variant == 4x128 ]]; then continue; fi
        opts=()
        if [[ $mode == profile ]]; then opts=(-DPROFILE_PACKED); fi
        c++ "${flags[@]}" "${defines[@]}" "${opts[@]}" "$out/bench.o" \
            "$out/src/kernels_ai.cpp" "$lib" -o "$out/$mode-$variant"
    done
done
echo 'round,variant,mode,case,median_ns,q1_ns,q3_ns,reps' > "$out/runs.csv"
echo 'round,variant,start_ms,end_ms' > "$out/windows.csv"
# 四个版本在每个位置各出现两次，前后次序平衡。
order=(4x128 4x96 16x96 8x96)
for ((round=1; round<=8; ++round)); do
    for ((pos=0; pos<4; ++pos)); do
        index=$(( ((round-1)/2 + (round%2 ? pos : 3-pos)) % 4 ))
        variant=${order[index]}
        binary="$out/timed-$variant"
        if [[ $variant == 4x128 ]]; then binary="$out/current"; fi
        start=$(date +%s%3N)
        "$binary" 5 2 "$out/$variant.bin" products gemm > "$out/last.csv"
        echo "$round,$variant,$start,$(date +%s%3N)" >> "$out/windows.csv"
        cmp "$out/4x128.bin" "$out/$variant.bin"
        awk -v key="$round,$variant," 'NR>1 {print key $0}' "$out/last.csv" >> "$out/runs.csv"
    done
done
echo 'round,variant,strict,m,k,n,pack_a_ns,pack_b_ns,core_ns,write_ns' > "$out/profile.csv"
for round in 1 2 3 4; do
    for ((pos=0; pos<4; ++pos)); do
        variant=${order[(round%2 ? pos : 3-pos)]}
        "$out/profile-$variant" 5 2 "$out/check.bin" products gemm \
            > "$out/last.csv" 2> "$out/ticks.csv"
        cmp "$out/4x128.bin" "$out/check.bin"
        awk -v key="$round,$variant," '{print key $0}' "$out/ticks.csv" >> "$out/profile.csv"
    done
done
