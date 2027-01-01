#!/usr/bin/env bash
# 与首轮使用相同的程序。逐轮等待主机空闲，计时进程省去向 Windows 文件系统导出矩阵。
set -euo pipefail
d=$1
quiet() {
  for ((i=0;i<120;i++)); do
    if tail -20 "$d/host.csv" | awk -F, '{s+=$5} END {exit !(NR==20 && s/20<20 && systime()*1000-$1<3000)}'; then return; fi
    sleep 2
  done
  echo "busy"; return 4
}
mkdir "$d/quiet"
out="$d/quiet"
echo 'round,variant,mode,case,median_ns,q1_ns,q3_ns,reps' > "$out/runs.csv"
echo 'round,variant,start_ms,end_ms' > "$out/windows.csv"
bins=(base pair quad repack)
for ((r=0; r<8; ++r)); do
    quiet
    for ((p=0; p<4; ++p)); do
        v=${bins[(r/2+(r%2 ? 3-p : p))%4]}
        start=$(date +%s%3N)
        "$d/$v" 9 2 - products gemm > "$out/last.csv"
        echo "$((r+1)),$v,$start,$(date +%s%3N)" >> "$out/windows.csv"
        awk -v key="$((r+1)),$v" 'NR>1 {print key "," $0}' "$out/last.csv" >> "$out/runs.csv"
    done
done
wc -l "$out/runs.csv"
