#!/usr/bin/env bash
# 从两个已提交版本重建四种 K=128 实验程序，正式库不含实验开关。
set -euo pipefail
d=$1
mkdir -p "$d"
for rev in eba7f15 cc74472; do
    mkdir "$d/$rev"
    git archive "$rev" | tar -x -C "$d/$rev"
    cmake -S "$d/$rev" -B "$d/$rev/out" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
    cmake --build "$d/$rev/out" -j 2
done
base="$d/eba7f15/out/librxn.a"
flags=(-std=c++17 -O2 -ffp-contract=off -pthread -Iinclude)
c++ "${flags[@]}" -c bench/bench.cpp -o "$d/bench.o"
for v in base repeat; do c++ -pthread "$d/bench.o" "$base" -o "$d/$v"; done
cmp "$d/base" "$d/repeat"
c++ -pthread "$d/bench.o" "$d/cc74472/out/librxn.a" -o "$d/prior"
"$d/base" 7 2 "$d/products.bin" products > "$d/baseline.csv"
bash bench/k128-rotate.sh "$d/gemv" gemv_2048 51 2 "$d/base" "$d/prior" "$d/repeat"
c++ "${flags[@]}" -Isrc bench/k128.cpp -o "$d/micro"
objdump -dC -Mintel "$d/micro" > "$d/micro.asm"
"$d/micro" > "$d/micro.csv"
mkdir "$d/trial"
git archive eba7f15 src | tar -x -C "$d/trial"
patch -s -p1 -d "$d/trial" < bench/k128-results/trial.patch
for v in pack16 pairs permute; do
    opt=-DALT=$v
    if [[ $v == pack16 ]]; then opt=-DPACK16; fi
    c++ "${flags[@]}" -DNDEBUG -Ibench "$opt" -c "$d/trial/src/kernels_ai.cpp" -o "$d/kernels_ai.cpp.o"
    cp "$base" "$d/$v.a"
    ar rcs "$d/$v.a" "$d/kernels_ai.cpp.o"
    c++ -pthread "$d/bench.o" "$d/$v.a" -o "$d/$v"
done
bash bench/k128-rotate.sh "$d/gemm" gemm 5 1 "$d/base" "$d/pairs" "$d/pack16" "$d/permute"
