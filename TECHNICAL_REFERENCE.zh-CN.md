# RXN 技术参考

[返回中文首页](README.zh-CN.md) · [English overview](README.md)

原有完整技术说明保留于此。历史基线提交仅为测量证据标识，部分旧脚本依赖未公开历史；可复现的公开快照和替代命令见 [PUBLICATION.md](PUBLICATION.md)。


可嵌入的 C++17 CPU 数值静态库，提供 C11 接口。只依赖标准库和线程库。矩阵按行存放，渲染使用列向量。所有入口同步返回。

## 编译与运行

在项目根目录用 GCC、CMake 和 POSIX 线程构建。

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j 2
ctest --test-dir build/release --output-on-failure --timeout 60
./build/release/rxn_c11
```

预期 CTest 的 `runtime` 和 `c11` 均通过，最后一行输出 `C11: all 8 operators passed`。静态库为 `build/release/librxn.a`。只构建库时配置 `-DBUILD_TESTING=OFF`。用 CMake 嵌入时可直接使用 `add_subdirectory(rxn)` 和 `target_link_libraries(my_app PRIVATE rxn)`。

[tests/c11.c](tests/c11.c) 是完整调用示例，涵盖创建、八个算子、取消和清理。纯 C 调用方可独立编译并使用 C++ 链接器链接。

```sh
cc -std=c11 -pedantic-errors -Iinclude -c tests/c11.c -o build/release/example.o
c++ -pthread build/release/example.o build/release/librxn.a -o build/release/example
./build/release/example
```

## C++ 接入示例

```cpp
#include "rxn.hpp"
#include <cstdio>

int main() {
    rxn::Executor executor;
    rxn::Workspace workspace(1024);
    float a[] = {1,2,3,4}, x[] = {5,6}, y[2];
    rxn::TensorView A{a, rxn::DType::F32, 2, {2,2}, {2,1}};
    rxn::TensorView X{x, rxn::DType::F32, 1, {2}, {1}};
    rxn::TensorView Y{y, rxn::DType::F32, 1, {2}, {1}};
    auto status = executor.gemv_f32(A,X,Y,workspace);
    if (status != rxn::Status::Ok) return static_cast<int>(status);
    std::printf("%.0f %.0f\n", y[0], y[1]);
}
```

预期输出 `17 39`。将示例存为 `build/release/example.cpp` 后可以运行以下命令。

```sh
c++ -std=c++17 -O2 -pthread -Iinclude build/release/example.cpp build/release/librxn.a -o build/release/gemv
./build/release/gemv
```

## 调用约定

- 可在多个线程间共享 Executor。每个在途调用独占一个 Workspace 和可写输出，共享只读输入。调用完成前保持执行器、取消源和所有缓冲区有效。销毁执行器前由宿主结束外部调用。
- 张量秩为 1 到 4，shape、以元素计的 stride 均为正。输入可以不连续，输出必须连续。调用方提供对齐且覆盖完整物理跨度的有效数组。逻辑字节上限按单个张量计算，批量渲染按输入和输出之和计算。I8 仅用于识别类型。
- 保证矩阵乘法可覆盖任一输入，求逆和点变换可完全原位。GEMM 的 C 可作为自身累加项，beta 为零时无需初始化。其余情况请分离输入与输出，避免部分重叠。
- 池和队列在构造时分配。每个非空批量或张量调用在 Workspace 中为每个活跃任务原位构造一个描述符，任务数至多为 workers。在常规 64 位平台上预留 `24 * workers + 7` 字节可覆盖描述符与对齐。算子会回滚到入口 mark。4×4 运算只用栈。空批次不消耗 Workspace，C 接口仍需有效工作区句柄。
- x86 GCC/Clang 构建在运行时分别检测 AVX2 和 FMA，保留仅 AVX2 和通用 CPU 路径。不要全局打开 `-mavx2`、`-mfma`、`-march=native` 或 fast-math，否则可能破坏回退或数值约定。自动分派的 Softmax 在部分连续和跨轴布局使用双精度向量指数，跨平台或不同内核的最后一位可能有差异。
- GEMV 与单行或单列 GEMM 可对独立分组累加。若误差区间不能确保与顺序求和得到同一个 float，就逐行按原顺序重算。请在所有线程使用默认的舍入到最近值模式，保持一致的浮点环境。
- 支持 AVX2/FMA 时，GEMM 的打包路径在常规 64 位平台建议于当前 mark 之后预留 `(135168 + 24) * workers + 63` 字节，每个任务独占 132 KiB。空间较少时仍可用每任务 12 KiB 的 B 面板。只剩描述符空间时，符合条件的转置、跨步及边缘块会在栈上使用 6 KiB 小面板，完整的连续块可以直接计算。自定义线程栈需计入面板以外的调用开销。行内连续的 A 乘 2–4 列只需任务描述符。行主序 GEMV 的向量步长大于 1 时，描述符以外再预留 `4 * K + 63` 字节可用连续副本。原有工作区下限不变。
- 时间预算为相对纳秒数，零表示无限制。取消与超时为协作式，返回前必等本次所有任务结束。错误返回后请丢弃可能已部分写入的结果，原位调用同理。反向 AABB 属于参数错误，优先级高于资源限制与取消，因此会先检查所有包围盒，可能延迟响应。
- 严格模式检查输入是否有限。高速模式跳过独立的输入扫描，求逆在建立增广矩阵时仍检查非有限值，以区分奇异和数值错误。两种模式都检查浮点结果。请保持相同的浮点环境，禁用 fast-math。每个输出由唯一任务按固定次序归约，保证同一构建与运行环境下成功结果可复现。
- 对一般 4×4 矩阵使用带行缩放的部分主元消元，归一化主元不超过 `256 * epsilon(float)` 时判定数值奇异。对末行为 `[0,0,0,1]` 的仿射矩阵，前三行以线性部分缩放，避免平移 40000 导致误判。点变换不做透视除法。视锥平面朝内，接触边界算可见。

## 消毒器检查

分别构建，确保 C 和 C++ 编译与最终链接采用同一组检查选项。

```sh
for mode in asan tsan; do
    if [ "$mode" = asan ]; then
        san="-fsanitize=address,undefined -fno-sanitize-recover=all"
    else
        san="-fsanitize=thread"
    fi
    flags="-O2 -pthread -g -fno-omit-frame-pointer $san"
    cmake -S . -B "build/$mode" -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" &&
    cmake --build "build/$mode" -j 2 &&
    ctest --test-dir "build/$mode" --output-on-failure --timeout 60 || exit 1
done
```

[tests/runtime.cpp](tests/runtime.cpp) 用长双精度参考计算检查转置、正步长、归一化、矩阵残差与点变换。并发测试覆盖单槽队列饱和、调用方执行、共享执行器、提前终止与工作区回滚。

## 性能与复测

已有完整 Git 历史和两条候选分支时，可直接执行 `bash bench/reuse-cloud.sh`。它会从三个固定提交独立构建，预期轮换结果有 288 行数据，并为每个候选分别生成三套汇总。详见[云端复测](REUSE_PERFORMANCE.md#云端复测)。

[相邻行块复用 B 的低负载实测](REUSE_PERFORMANCE.md) 固定 K 分块深度 128，比较 `eba7f15`、两块复用、四块复用和两块重复打包。生产库保持原实现。Linux x86-64 需要 AVX2、FMA、glibc、GCC、Bash、Git、tar、patch、CMake、Ninja 和 binutils。

```bash
mkdir -p build
d=$(mktemp -d build/reuse.XXXXXX)
bash bench/reuse-study.sh "$d"
```

预期 `$d/rotate/runs.csv` 有 256 行数据，`$d/profile.csv` 有 1024 行数据，四版均输出工作区检查和分配探针通过。若另开 PowerShell 7 运行下文的主机监控，将文件设为同一个实验目录下的 `host.csv`，再运行 `bash bench/reuse-quiet.sh "$d"`，预期 `$d/quiet/runs.csv` 另有 256 行数据。复测要求主机采样持续更新。

[固定 K 分块深度 128 的微内核、GEMV 和主机负载对照](K128_PERFORMANCE.md) 以 `eba7f15` 为基线。三种候选均未获得可重复净收益，生产代码不变。以下命令在支持 AVX2 和 FMA 的 Linux x86-64 环境运行，使用 GCC、Bash、Git、patch、CMake、tar 和 binutils。

```bash
mkdir -p build
d=$(mktemp -d build/k128.XXXXXX)
bash bench/k128-study.sh "$d"
```

成功时 `$d/micro.csv`、`$d/gemv/runs.csv`、`$d/gemm/runs.csv` 分别有 200、144、256 行数据，不含表头。微内核逐行核对 double，公开接口每轮比较输出字节。独立复测、完整验收和外部对照见报告。

[小工作区 GEMM、微内核与 OpenBLAS 实测](CACHE_PERFORMANCE.md) 以 `cc74472` 为基线。可在项目根目录直接复测，依赖 Bash、Git、CMake、GCC 和 glibc。

```bash
set -eo pipefail
mkdir -p build
d=$(mktemp -d build/cache.XXXXXX)
git archive cc74472 | tar -x -C "$d"
cmake -S "$d" -B "$d/base" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$d/base" -j 2
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DRXN_BUILD_BENCH=ON
cmake --build build/release -j 2
bash bench/verify.sh "$d/base/librxn.a"
for suite in compact products multi; do
    bash bench/compare.sh "$d/base/librxn.a" build/release/librxn.a "$suite"
done
```

`verify.sh` 在独立目录重新构建 Release、通用 CPU、ASan 联合 UBSan、TSan。预期每套通过两个测试，独立 C11 示例通过八个算子，两个分配探针通过，六套输入各输出四行 `ok`。三次性能对比的汇总依次有 12、18、168 行数据。需要的编译选项和可选外部对照见实测报告。

[多向量与 GEMM 数据复用实测](MULTI_PERFORMANCE.md) 以 `36973ad` 为基线。历史记录见 [大 GEMM 与行主序 GEMV](PRODUCT_PERFORMANCE.md)、[GEMM、GEMV 和 Softmax](DENSE_PERFORMANCE.md)、[AVX2 初版](SIMD_PERFORMANCE.md) 和 [首次优化](PERFORMANCE.md)。

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DRXN_BUILD_BENCH=ON
cmake --build build/release -j 2
./build/release/rxn_bench 11 2 build/output.bin large
./build/release/rxn_bench 7 2 - products
./build/release/rxn_dispatch
```

`rxn_bench` 参数依次为每组采样批数、worker 数、输出文件（`-` 跳过写文件）、可选套件和用例名称子串。默认运行 32 组常规输入，默认套件和 `compact` 使用 4096 字节工作区，其余套件使用 1 MiB。输出一个表头和各组的耗时统计，单位为纳秒。

- `compact` 包含 12 组小工作区 GEMM。运行 `./build/release/rxn_bench 11 2 - compact 1024x1024x8` 可得到严格和高速各两行，分别使用行主序 B 和转置视图。
- `large` 包含 28 组大规模输入。
- `focus` 包含 26 组 GEMM、GEMV、Softmax。
- `products` 输出 18 行数据，涵盖 1024³ GEMM、转置 B、尾块、行主序 GEMV、长行和向量步长 2。可执行 `./build/release/rxn_bench 31 2 - products gemv_2048`，预期得到严格和高速各两行。
- `multi` 输出 168 行数据。可执行 `./build/release/rxn_bench 5 2 - multi 2048x2048x8`，预期严格和高速各四行。分别计时逐列 GEMV、预排好的 GEMM、含输入重排的 GEMM 和直接使用转置视图的 GEMM，逐元素比对失败返回 6。

若同一个 M×K 矩阵要乘 N 个连续存放的 K 维向量，将它们视为 N×K 的 X，一次调用 `executor.gemm_f32(A,X,Y,1,0,false,true,workspace)`。输出 Y 为连续的 M×N，元素 `Y[i*N+j]` 对应第 j 个向量的第 i 个结果。若输入已经排成 K×N，把最后一个转置参数改为 `false`。每次调用都读取当前输入。

`rxn_dispatch` 只派发两个空任务，报告每次派发至完成的中位数、下四分位数和上四分位数，单位为纳秒。

### 验证通用 CPU 回退

```sh
cmake -S . -B build/generic -DCMAKE_BUILD_TYPE=Release -DRXN_BUILD_BENCH=ON -DRXN_ENABLE_AVX2=OFF
cmake --build build/generic -j 2
ctest --test-dir build/generic --output-on-failure --timeout 60
./build/generic/rxn_bench 3 2 build/generic.bin large
cmp build/output.bin build/generic.bin
```

两次运行均成功、结果逐字节相同时，cmp 退出码为 0，终端无输出。

### 与上一版比较

在含历史提交的仓库根目录执行以下命令。两个版本需用相同的编译器及构建选项。先按上文构建当前 Release。

```sh
mkdir -p build/36973ad-src
git archive 36973ad | tar -x -C build/36973ad-src
cmake -S build/36973ad-src -B build/36973ad -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/36973ad -j 2
bash bench/compare.sh build/36973ad/librxn.a build/release/librxn.a products
bash bench/compare.sh build/36973ad/librxn.a build/release/librxn.a multi
```

复测更早的基线可使用以下命令。

```sh
mkdir -p build/c754e2e-src
git archive c754e2e | tar -x -C build/c754e2e-src
cmake -S build/c754e2e-src -B build/c754e2e -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/c754e2e -j 2
bash bench/compare.sh build/c754e2e/librxn.a build/release/librxn.a products
bash bench/compare.sh build/c754e2e/librxn.a build/release/librxn.a focus
```

复核高速 GEMV 的历史回退可使用第三个版本，以下命令在含完整提交记录的仓库根目录运行。

```sh
mkdir -p build/earlier-src build/original
git archive 196478a | tar -x -C build/original
cmake -S build/original -B build/old -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/old -j 2
git archive 388a965 | tar -x -C build/earlier-src
cmake -S build/earlier-src -B build/earlier -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build/earlier -j 2
bash bench/gemv_regression.sh build/earlier/librxn.a build/old/librxn.a build/c754e2e/librxn.a
bash bench/compare_dispatch.sh build/original build/old/librxn.a build/release/librxn.a
```

`compare.sh` 用同一个基准目标文件分别链接两个版本，在 `build/pair.*` 保存每轮统计和汇总 CSV，第一轮比较完整输出。`products` 分开测 GEMM、GEMV，各轮换八轮，其他套件轮换四轮。调用线程参与计算，完成自身工作后也可以接手尚未被 worker 取出的本次任务。

在本机 Windows 主机的另一个 PowerShell 7 终端中，先启动监控再执行对比。下例持续 600 秒，提前结束可创建空文件 `build/host.csv.stop`。脚本读取主机英文性能计数器和 `\_TZ.THRM`，换机器需核对计数器和热区名称。热区读数不能用作 CPU 封装温度。

```powershell
./bench/monitor.ps1 build/host.csv 600
```

在 Linux/glibc 上检查 GEMM、GEMV 热路径的堆分配。以下两次运行均应静默退出，返回码为 0。91 到 95 表示探针捕获分配，其他非零值表示调用失败。该探针不链接进库。

```sh
cc -std=c11 -pedantic-errors -O2 -Iinclude -c tests/allocations.c -o build/alloc.o
for mode in release generic; do
    c++ -pthread build/alloc.o build/$mode/librxn.a -o build/alloc-$mode &&
    ./build/alloc-$mode || exit 1
done
```


## Public snapshot

See [publication and reproducibility](PUBLICATION.md) and [4-vCPU cloud benchmark](cloud-bench/REPORT.md).
