# 固定 K 分块深度 128，相邻行块复用 B

生产实现保留 `eba7f15`。两块与四块复用确实减少了 B 的打包量，低负载下均未取得可重复的整体提速。严格 1024³ 复测基线 115.745 ms，按 2×1024³ 计 18.55 GFLOP/s。100× 要求不超过 1.15745 ms，按同一口径约 1.86 TFLOP/s。未达到 100×，没有 SOTA 证据。

## 实验设计

AMD FX-9800P，Windows 主机，Arch Linux WSL2 两个逻辑处理器，GCC 16.2.1。用 git archive 取出 `eba7f15`，Release，-O2、-ffp-contract=off。先用独立构建的静态库测 [products 基线](bench/reuse-results/base.csv)，再在[隔离副本](bench/reuse-results/trial.patch)中替换 kernels_ai.cpp.o。所有变体复用同一 bench.o，调用 Executor::gemm_f32，两个 worker，种子 9413。products 用 1 MiB Workspace。1024³、512³ 和 513×511×513 为 M×K×N。转置 B 的 128×1024×1024 不触发复用，用于观察波动。

- base 保持原 128 行 × 64 列，每个任务保留 4 KiB A、64 KiB B、64 KiB 双精度累加区。
- pair 与 quad 分别让同一任务处理相邻的 2、4 个行块。每个 K 段只打包一次 B，然后遍历 256、512 行。A 仍按四行打包，4×8 微内核不变。每个任务的累加区扩大到 128、256 KiB。
- repack 的任务划分和工作区同 pair，在第 129 行前重新打包同一 B，隔离重复打包成本。这个额外分支也可能改变编译器生成的指令。
- 只在原大块路径中，M ≥ 256、N ≥ 64、合并后仍有足够任务且空间充足时尝试。每个任务独占面板，不跨调用缓存。K 分段始终按原顺序处理，每个输出由一个任务写回，尾段只处理实际深度。原有小工作区和通用 CPU 路径不变。

## 两批公开入口计时

进程顺序轮换并反转，各八轮。表中为各轮批中位数的中位数，单位 ms，括号为比同轮基线更快的轮数。倍率为两侧中位数之比。每批均检查进程内输出确定性。

[首轮](bench/reuse-results/rotate-runs.csv)每组五批，32 个进程的全部 GEMM 输出与首个基线逐字节比较通过。[窗口](bench/reuse-results/rotate-windows.csv)中 repack 主机忙碌度中位数 70.12%，其余三版 53.30%–59.46%，首轮受其他负载影响。

| 输入 | base | pair | quad | repack |
|---|---:|---:|---:|---:|
| 严格 1024³ | 99.359 | 103.017 (4) | 95.909 (6) | 105.218 (3) |
| 高速 1024³ | 99.281 | 106.168 (2) | 101.991 (4) | 110.916 (1) |
| 严格 512³ | 12.979 | 14.443 (3) | 14.016 (4) | 12.086 (4) |
| 高速 512³ | 14.425 | 13.203 (5) | 13.139 (4) | 12.706 (6) |
| 严格尾块 | 13.615 | 14.449 (3) | 14.509 (3) | 13.763 (4) |
| 高速尾块 | 13.140 | 13.348 (5) | 13.532 (3) | 13.773 (3) |

[低负载复测](bench/reuse-results/quiet-runs.csv)用同一组二进制，每组九批。每轮等待最近 20 个主机采样的平均忙碌度低于 20%，进程不再导出矩阵。[每轮首个进程](bench/reuse-results/quiet-windows.csv)前 10 秒均值为 6.37%–18.83%。执行期间包含两线程计算，四版忙碌度中位数 54.97%–56.12%，估计频率中位数分别为 2580.5、2572.5、2586、2608 MHz。

| 输入 | base | pair | quad | repack |
|---|---:|---:|---:|---:|
| 严格 1024³ | 115.745 | 114.980 (5) | 116.027 (4) | 115.149 (3) |
| 高速 1024³ | 114.468 | 117.806 (3) | 112.614 (3) | 119.633 (4) |
| 严格 512³ | 15.845 | 14.634 (4) | 16.232 (3) | 15.624 (5) |
| 高速 512³ | 14.279 | 14.295 (4) | 15.616 (2) | 14.617 (3) |
| 严格尾块 | 15.982 | 14.803 (6) | 15.272 (4) | 15.826 (4) |
| 高速尾块 | 14.953 | 15.030 (4) | 14.407 (4) | 14.415 (5) |

严格 1024³ 的 quad 从 1.036× 变为 0.998×，高速从 0.973× 变为 1.016×。高速 512³ 复测 quad 只有 0.914×。pair 严格尾块复测 1.080×，首轮 0.942×。连不触发复用的转置 B 都出现严格 1.107× 的变化，单次小幅优势不足以支持更换生产实现。

## 减少的打包与累加区开销

[独立插桩](bench/reuse-results/profile.patch)在每个 K 段记录打包次数、写入面板的 double 字节数、微内核对累加区的逻辑读写以及分段时间。[四轮记录](bench/reuse-results/profile.csv)去掉预热与校准，每版每形状每模式保留 20 次调用。每次将两个任务的耗时按阶段相加，再取中位数，单位 ms。计算段包含打包 A、4×8 运算、累加区读写和循环控制。写回包括转换、数值检查和写 C。插桩有开销，任务可以重叠，这些时间不能相加当作 API 延迟。

| 严格 1024³ | B 打包次数 | B 写入 MiB | 累加读写 MiB | 打包 B | 计算段 | 写回 |
|---|---:|---:|---:|---:|---:|---:|
| base | 1024 | 64 | 120 | 34.972 | 190.232 | 5.565 |
| pair | 512 | 32 | 120 | 17.720 | 213.508 | 6.613 |
| quad | 256 | 16 | 120 | 9.089 | 203.618 | 6.949 |
| repack | 1024 | 64 | 120 | 27.146 | 206.258 | 6.346 |

同样的 256 行调度下，pair 比 repack 少打包 512 次，累计打包时间少 9.426 ms，计算段多 7.250 ms。高速 1024³ 从 base 到 quad，打包从 31.878 降至 8.392 ms，计算段从 192.969 升至 217.871 ms。严格 512³ 的 quad 比 base 少用 2.445 ms 打包，计算段多用 4.265 ms。

固定深度后，每个有效 4×8 微块在 1024³ 都做 8 次累加区保存、7 次读回，合计 15×8×1024² 字节，另有最终写回读取。512³ 为 14 MiB。尾块计入补齐到 4 行与 8 列的部分，三种行数均为 15025920 字节。quad 尾块还要为第 513 行另打包一次，B 面板数从 180 减至 72。逻辑读写量相同，单个任务需要同时保留的累加数据变多，独立任务数也减少。未测物理缓存未命中，无法把计算段变化单独归因于缓存。

## 工作区和数值边界

64 位环境下每任务连同 A、B、累加区共 132、196、324 KiB。候选沿用原来的容量检查，当前 mark 后为每任务另留 24 字节描述符，整体另留 63 字节对齐余量。不够时仍能使用原大块、12 KiB 面板和只需任务描述符的路径。两任务在 64 字节对齐基址、mark 为 1 时，剩余 55 字节正好能容纳描述符，54 字节返回 ResourceExceeded，优先于已取消。

[边界程序](bench/reuse-check.cpp)用 517×257×73 检查以上每个面板门槛及少一字节、非零 mark、β 为零和非零、跨 K 段的强抵消、同一地址改变 B、非有限数、取消、超时和回滚。两种模式逐元素与独立 K 顺序 double 参考比较。四版均通过，并各跑过原 glibc 分配探针，见[结果](bench/reuse-results/check.txt)。原探针的 131 行输入未触发合并路径。

## 同机 OpenBLAS

对保留的正式实现与 scipy-openblas32 0.3.34.481.8 各用两线程，按 [openblas.cpp](bench/openblas.cpp) 交替六轮，每轮五次。单位 ms。完整耗时包含 float 转 double、DGEMM 和转回 float。倍率为完整耗时除以 rxn 严格模式。

| 内核 | 输入 | rxn | DGEMM | 完整耗时 | 倍率 | rxn 胜场 |
|---|---|---:|---:|---:|---:|---:|
| [Sandybridge](bench/reuse-results/default.csv) | 512³ | 13.912 | 20.670 | 22.416 | 1.611× | 6/6 |
| Sandybridge | 1024³ | 117.634 | 231.568 | 238.965 | 2.031× | 6/6 |
| [Haswell](bench/reuse-results/Haswell.csv) | 512³ | 14.521 | 11.320 | 13.044 | 0.898× | 2/6 |
| Haswell | 1024³ | 110.973 | 109.187 | 116.696 | 1.052× | 6/6 |

普通输入逐个 float 相同。强抵消输入中 rxn 的全部输出为 1，[默认](bench/reuse-results/default.txt)和[指定内核](bench/reuse-results/Haswell.txt)的首项为 0，两种尺寸的所有元素均偏离 1。外部结果不能证明同一数值约定下达到 SOTA。

## 三套独立对照与主机记录

[products](bench/reuse-results/products-summary.csv)、[compact](bench/reuse-results/compact-summary.csv)、[multi](bench/reuse-results/multi-summary.csv) 均用同一 bench.o 分别链接 base 和 quad，按 compare.sh 交替八轮、四轮、四轮。每套启动前等待最近 20 个样本的全机忙碌度均值低于 22%，随后编译基准并连续运行。首个计时进程前 10 秒均值分别为 33.06%、29.92%、28.96%，严格低负载结论以上文逐轮等待的八轮复测为准。

- products 18 组中 14 组更快。严格 1024³ 为 119.417 → 111.523 ms，1.071×，4/8。高速为 113.694 → 107.197 ms，1.061×，7/8。严格 512³ 为 0.953×，高速 1.075×。严格尾块 0.964×，高速 0.928×。转置 B 不触发复用，严格仍测得 1.095×。
- compact 不触发复用，12 组中 3 组更快，倍率中位数 0.971×。高速转置 B 的 1024×1024×8 为 0.878×，0/4。
- multi 168 组中 73 组更快，倍率中位数 0.9915×。低于 0.90× 有 25 组，高于 1.10× 有 29 组。触发复用的 18 组 64 列 GEMM 只有 3 组更快。严格预排 2048²×64 为 29.773 → 34.884 ms，0.853×，0/4。相同形状高速 1.105×，3/4。高速含重排 1024²×64 为 0.686×，0/4。

[主机采样](bench/reuse-results/host.csv)覆盖编译、比较、间歇与正式库验收。估计频率 1781–3304 MHz，ACPI 热区 43.05–48.05°C，性能上限 100%，限制标志和热区节流原因均为 0。各组起止时间和逐轮记录在[同目录](bench/reuse-results/)。频率有波动，缺少封装温度与硬件热降频状态，无法确定降频原因。

## 验收和分支

[正式库](bench/reuse-results/verify.txt)与[四块候选](bench/reuse-results/verify-quad.txt)各自从源码构建，分别通过 Release、generic、ASan 联合 UBSan、TSan 共 8 个 CTest，CMake 和独立 C11 示例各通过八个算子，两个分配探针通过。每版六套输入的 Release 1、2、4 worker 以及 generic 2 worker 均与两线程基线逐字节一致，各 24 组。README 的 C++ 示例在正式库输出 17 39。用[扩大到 517 行的分配探针](bench/reuse-results/alloc.patch)补测四版，全部通过。

两个独立 Git 分支直接从 eba7f15 建立，只有 src/simd_ai.hpp 的 SharedBlock 和 src/kernels_ai.cpp 的 gemm_f32 调度有变化。两分支重新从提交构建，分别对照计时库逐字节一致，均通过 [Release CTest 和边界检查](bench/reuse-results/branches.txt)。两块版未单独跑消毒器和全部六套差分。

| 分支 | 提交 | 每任务工作区，不含描述符 | 单次 1024³ 的 B 打包量 |
|---|---|---:|---:|
| perf/reuse-b2 | bba26fdebde900208ffef828195da2bedd82a61d | 196 KiB | 32 MiB |
| perf/reuse-b4 | c957ad67240d6ecb79cfa848c73cba98dbd2a411 | 324 KiB | 16 MiB |

## 云端复测

在包含三条分支的本地 Git 仓库中，进入 perf/reuse-b-eba7f15 运行 [reuse-cloud.sh](bench/reuse-cloud.sh)。也可把已导出的 rxn-reuse.bundle 放到云端工作目录，在支持 AVX2 和 FMA 的 Linux x86-64 上执行以下命令。

```bash
git clone -b perf/reuse-b-eba7f15 rxn-reuse.bundle rxn-cloud
cd rxn-cloud
bash bench/reuse-cloud.sh
```

该脚本按提交构建三个版本，用同一 bench.o 做 12 轮正反轮换，每轮九批。预期 build/cloud.*/gemm/runs.csv 有 288 行数据，每次对照完整输出。随后分别与基线运行三套对照，各产生 18、12、168 行汇总。脚本经过 Bash 语法检查，本轮已分别执行构建、差分和基准步骤，尚未在云端运行整套脚本。不要把本机数据当作云端结论。

本机四版及插桩复现按 [README](README.md#性能与复测) 操作。以下命令沿用同一 d，四块完整验收对独立源码副本执行，外部对照沿用 [OpenBLAS 构建步骤](CACHE_PERFORMANCE.md#复现)，令 lib 为 base。

```bash
set -eo pipefail
base="$PWD/$d/base-out/librxn.a"
CMAKE_GENERATOR=Ninja bash bench/verify.sh "$base"
mkdir -p "$d/quad-check/build"
git archive c957ad6 | tar -x -C "$d/quad-check"
(cd "$d/quad-check" && CMAKE_GENERATOR=Ninja bash bench/verify.sh "$base")
for s in products compact multi; do
    bash bench/compare.sh "$base" "$d/quad.a" "$s"
done
```
