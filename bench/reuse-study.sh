#!/usr/bin/env bash
# 基线、不同复用行数、等大小但重复打包的对照。所有变体仅改独立副本。
set -euo pipefail
d=$1
mkdir -p "$d"
quiet() {
  if [[ ! -f $d/host.csv ]]; then return; fi
  for ((i=0;i<120;i++)); do
    if tail -20 "$d/host.csv" | awk -F, '{s+=$5} END {exit !(NR==20 && s/20<22 && systime()*1000-$1<3000)}'; then return; fi
    sleep 2
  done
  echo "busy"; return 4
}
mkdir "$d/base-src"
git archive refs/tags/production-snapshot | tar -x -C "$d/base-src"
cmake -G Ninja -S "$d/base-src" -B "$d/base-out" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF > "$d/build.log"
cmake --build "$d/base-out" -j 2 >> "$d/build.log"
c++ -std=c++17 -O2 -ffp-contract=off -pthread -Iinclude -c bench/bench.cpp -o "$d/bench.o"
c++ -pthread "$d/bench.o" "$d/base-out/librxn.a" -o "$d/base"
quiet
date +%s%3N > "$d/base.start"
"$d/base" 7 2 "$d/base.bin" products > "$d/base.csv"
date +%s%3N > "$d/base.end"
mkdir "$d/trial"
git archive refs/tags/production-snapshot src | tar -x -C "$d/trial"
patch -s -p1 -d "$d/trial" < bench/reuse-results/trial.patch
flags=(-std=c++17 -O2 -ffp-contract=off -DNDEBUG -pthread -Iinclude)
for v in pair quad repack; do
  opt=(-DREUSE=2)
  if [[ $v == quad ]]; then opt=(-DREUSE=4); elif [[ $v == repack ]]; then opt+=(-DREPACK); fi
  c++ "${flags[@]}" "${opt[@]}" -c "$d/trial/src/kernels_ai.cpp" -o "$d/kernels_ai.cpp.o"
  cp "$d/base-out/librxn.a" "$d/$v.a"
  ar rcs "$d/$v.a" "$d/kernels_ai.cpp.o"
  c++ -pthread "$d/bench.o" "$d/$v.a" -o "$d/$v"
done
quiet
bash bench/k128-rotate.sh "$d/rotate" gemm 5 1 "$d/base" "$d/pair" "$d/quad" "$d/repack"
wc -l "$d/rotate/"*.csv
mkdir "$d/profile-src"
cp -R "$d/trial/src" "$d/profile-src/"
patch -s -p1 -d "$d/profile-src" < bench/reuse-results/profile.patch
# 单独计时各任务的打包、计算和写回。每个进程的完整输出都与首版比较。
order=(base pair quad repack)
for v in "${order[@]}"; do
    opt=(-DREUSE=2)
    case $v in
        base) opt=(-DREUSE=1);;
        quad) opt=(-DREUSE=4);;
        repack) opt+=(-DREPACK);;
    esac
    c++ "${flags[@]}" "${opt[@]}" "$d/bench.o" "$d/profile-src/src/kernels_ai.cpp" \
        "$d/base-out/librxn.a" -o "$d/profile-$v"
done
quiet
echo 'round,variant,strict,m,k,n,panels,packed_bytes,acc_bytes,pack_ns,core_ns,write_ns' > "$d/profile.csv"
echo 'round,variant,start_ms,end_ms' > "$d/profile-windows.csv"
for r in 1 2 3 4; do
    for ((p=0; p<4; ++p)); do
        v=${order[((r-1)/2+(r%2 ? p : 3-p))%4]}
        start=$(date +%s%3N)
        "$d/profile-$v" 5 2 "$d/check.bin" products gemm > "$d/last.csv" 2> "$d/ticks.csv"
        echo "$r,$v,$start,$(date +%s%3N)" >> "$d/profile-windows.csv"
        cmp "$d/rotate/ref" "$d/check.bin"
        awk -v key="$r,$v" '{print key "," $0}' "$d/ticks.csv" >> "$d/profile.csv"
    done
done
wc -l "$d/profile.csv"
c++ -std=c++17 -O2 -pthread -ffp-contract=off -Iinclude -Isrc -c bench/reuse-check.cpp -o "$d/check.o"
cc -std=c11 -O2 -pedantic-errors -Iinclude -c tests/allocations.c -o "$d/alloc.o"
for v in base pair quad repack; do
    lib="$d/$v.a"
    if [[ $v == base ]]; then lib="$d/base-out/librxn.a"; fi
    c++ -pthread "$d/check.o" "$lib" -o "$d/check-$v"
    "$d/check-$v"
    c++ -pthread "$d/alloc.o" "$lib" -o "$d/alloc-$v"
    "$d/alloc-$v"
    echo "$v alloc passed"
done
