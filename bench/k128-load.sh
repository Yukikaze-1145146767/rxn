#!/usr/bin/env bash
# 第一组按 ABBA 顺序，每次执行前暂停；第二组紧接着连续运行，重复两轮 ABBA。
set -euo pipefail
d=$1
echo 'round,variant,mode,case,median_ns,q1_ns,q3_ns,reps' > "$d/load-runs.csv"
echo 'round,variant,start_ms,end_ms' > "$d/load-windows.csv"
for ((r=1; r<=6; ++r)); do
    order=(base pack16)
    if ((r%2==0)); then order=(pack16 base); fi
    for v in "${order[@]}"; do
        if ((r<=2)); then sleep 45; fi
        start=$(date +%s%3N)
        "$d/$v" 9 2 - products gemm_1024 > "$d/last.csv"
        echo "$r,$v,$start,$(date +%s%3N)" >> "$d/load-windows.csv"
        awk -v key="$r,$v" 'NR>1 {print key "," $0}' "$d/last.csv" >> "$d/load-runs.csv"
    done
done
