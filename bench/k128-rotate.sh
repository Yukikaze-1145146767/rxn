#!/usr/bin/env bash
# 每个程序使用相同的 bench.o。按位置轮换并反向，逐次检查整个输出。
set -euo pipefail
out=$1
filter=$2
samples=$3
cycles=$4
shift 4
mkdir -p "$out"
bins=("$@")
n=$#
echo 'round,variant,mode,case,median_ns,q1_ns,q3_ns,reps' > "$out/runs.csv"
echo 'round,variant,start_ms,end_ms' > "$out/windows.csv"
for ((i=0; i<2*n*cycles; ++i)); do
    for ((j=0; j<n; ++j)); do
        exe=${bins[(i/2 + (i%2 ? n-1-j : j))%n]}
        key="$((i+1)),${exe##*/}"
        start=$(date +%s%3N)
        "$exe" "$samples" 2 "$out/test" products "$filter" > "$out/last.csv"
        echo "$key,$start,$(date +%s%3N)" >> "$out/windows.csv"
        test -s "$out/test"
        if ((i==0 && j==0)); then cp "$out/test" "$out/ref"; fi
        cmp "$out/ref" "$out/test"
        awk -v key="$key" 'NR>1 {print key "," $0}' "$out/last.csv" >> "$out/runs.csv"
    done
done
