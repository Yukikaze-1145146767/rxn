#!/usr/bin/env bash
# Run from the rxn project root with two Release archives.
set -euo pipefail
if (( $# < 2 || $# > 3 )) || [[ ! ${3:-large} =~ ^(large|focus|products|multi|compact)$ ]]; then
    echo "usage: bash bench/compare.sh path/to/old/librxn.a path/to/new/librxn.a [large|focus|products|multi|compact]" >&2
    exit 1
fi
mkdir -p build
out=$(mktemp -d build/pair.XXXXXX)
echo "Writing results to $out" >&2
cxx=${CXX:-c++}
"$cxx" -std=c++17 -O2 -pthread -ffp-contract=off -Iinclude -c bench/bench.cpp -o "$out/bench.o"
"$cxx" -pthread "$out/bench.o" "$1" -o "$out/before"
"$cxx" -pthread "$out/bench.o" "$2" -o "$out/after"
rounds=4
if [[ ${3:-} == products ]]; then rounds=8; fi
echo "round,version,group,start_ms,end_ms" > "$out/windows.csv"
echo "round,version,mode,case,median_ns,q1_ns,q3_ns,reps" > "$out/runs.csv"
for ((i=1; i<=rounds; ++i)); do
    pair="before after"
    if ((i % 2 == 0)); then pair="after before"; fi
    for version in $pair; do
        groups=(all)
        if [[ ${3:-} == products ]]; then groups=(gemm gemv); fi
        for group in "${groups[@]}"; do
            samples=11
            if [[ ${3:-} == multi ]]; then samples=5; fi
            filter=()
            if [[ $group != all ]]; then
                sleep 3
                filter=("$group")
                if [[ $group == gemm ]]; then samples=7; else samples=31; fi
            fi
            dump=-
            suffix=
            if [[ $group != all ]]; then suffix="-$group"; fi
            if ((i == 1)); then dump="$out/$version$suffix.bin"; fi
            start=$(date +%s%3N)
            raw="$out/$version-$i$suffix.csv"
            "$out/$version" "$samples" 2 "$dump" "${3:-}" "${filter[@]}" > "$raw"
            echo "$i,$version,$group,$start,$(date +%s%3N)" >> "$out/windows.csv"
            awk -v prefix="$i,$version," 'NR>1 {print prefix $0}' "$raw" >> "$out/runs.csv"
            if ((i == 1)) && [[ $version == after ]]; then cmp "$out/before$suffix.bin" "$dump"; fi
        done
    done
done

# 每侧轮数均为偶数，取中间两个观测值的均值。
awk -F, '
    FNR == 1 { next }
    {
        k = $3 "," $4
        side = $2 == "before" ? 1 : 2
        if (!(k in seen)) { order[++n] = k; seen[k] = 1 }
        key = side SUBSEP k
        value = $5 + 0
        j = ++count[key]
        while (j > 1 && values[key,j-1] > value) {
            values[key,j] = values[key,j-1]
            --j
        }
        values[key,j] = value
    }
    END {
        print "mode,case,before_ns,after_ns,speedup"
        for (i = 1; i <= n; ++i) {
            k = order[i]
            for (s = 1; s <= 2; ++s) {
                mid = count[s,k]/2
                med[s] = (values[s,k,mid] + values[s,k,mid+1])/2
            }
            printf "%s,%.3f,%.3f,%.3f\n", k,med[1],med[2],med[1]/med[2]
        }
    }' "$out/runs.csv" | tee "$out/summary.csv"
