#!/usr/bin/env bash
# Use each revision's own private Call and Pool declarations.
set -euo pipefail
if (( $# != 3 )); then
    echo "usage: bash bench/compare_dispatch.sh old/source old/librxn.a new/librxn.a" >&2
    exit 1
fi
mkdir -p build
out=$(mktemp -d build/dispatch.XXXXXX)
cxx=${CXX:-c++}
flags=(-std=c++17 -O2 -pthread -ffp-contract=off)
"$cxx" "${flags[@]}" -I"$1/include" -I"$1/src" bench/dispatch.cpp "$2" -o "$out/before"
"$cxx" "${flags[@]}" -Iinclude -Isrc bench/dispatch.cpp "$3" -o "$out/after"
echo "version,round,case,median_ns,q1_ns,q3_ns"
for i in {1..8}; do
    pair="before after"
    if (( i%2 == 0 )); then pair="after before"; fi
    for version in $pair; do
        result=$("$out/$version")
        echo "$version,$i,$result"
    done
done
