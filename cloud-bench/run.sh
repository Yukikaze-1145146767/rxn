#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "CPU affinity: $(taskset -pc $$)"
echo "Source archive commit 3c1187d10d4ecd375f0be38dd7b301becd33929d"
grep -m1 'model name' /proc/cpuinfo
g++ --version | head -1
p=$(python -c 'import numpy,pathlib;print(pathlib.Path(numpy.__file__).parent.parent/"numpy.libs")')
ob=$(find "$p" -maxdepth 1 -name 'libscipy_openblas64*.so' -print -quit)
net=$(readlink -f /lib/x86_64-linux-gnu/libblas.so.3)
sha256sum "$ob" "$net"
g++ -Iinclude -std=c++17 -O2 -DNDEBUG -pthread -ffp-contract=off src/*.cpp cloud-bench/cloud_gemm.cpp -ldl -o cloud-bench/cloud_gemm
LD_LIBRARY_PATH="$p${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" cloud-bench/cloud_gemm "$ob" "$net" > cloud-bench/results.csv
