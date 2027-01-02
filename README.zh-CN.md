# RXN

**一个小型 CPU 算子库，用于高性能数值计算和 3D 数学运算。**

[English](README.md) | 简体中文

RXN 给 C 或 C++ 应用提供一些常用且经过优化的计算组件：矩阵相乘、神经网络中的数值归一化、3D 点变换，以及判断物体是否在摄像机视野内。

它最终编译为一个静态库，用 CMake 就能构建。不需要 Python 运行时、GPU 驱动或大型机器学习、图形框架。

## 它能做什么？

| 你想做什么 | RXN 提供什么 |
| --- | --- |
| 矩阵乘矩阵、矩阵乘向量 | GEMM、GEMV |
| 在神经网络实验中归一化数值 | Softmax、LayerNorm |
| 处理 3D 变换矩阵 | 4×4 矩阵乘法、求逆 |
| 一次变换大量 3D 点或判断物体是否可见 | 批量点变换、视锥剔除 |

RXN 是**专注于 CPU 的基础算子库**，不是 LLM 推理引擎，也不是完整的 BLAS 替代品。当前公开版本提供八个算子，主要处理 32 位浮点数，不包含 GPU 计算、量化推理或模型训练框架。

## 一分钟跑起来

在 Linux 上准备 GCC 或 Clang，以及 CMake，然后执行：

```sh
git clone https://github.com/Yukikaze-1145146767/rxn.git
cd rxn
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j 2
ctest --test-dir build/release --output-on-failure
./build/release/rxn_c11
```

正常情况下，两个 CTest 测试会通过，最后一条命令输出 `C11: all 8 operators passed`。编译得到的静态库位于 `build/release/librxn.a`。

### 第一次真正调用 RXN

将矩阵 `[[1, 2], [3, 4]]` 与向量 `[5, 6]` 相乘，结果为 `[17, 39]`。

把下面代码保存为仓库根目录的 `example.cpp`：

```cpp
#include "rxn.hpp"
#include <cstdio>

int main() {
    rxn::Executor executor;
    rxn::Workspace workspace(1024);

    float matrix[] = {1, 2, 3, 4};
    float input[] = {5, 6};
    float output[2]{};

    rxn::TensorView A{matrix, rxn::DType::F32, 2, {2, 2}, {2, 1}};
    rxn::TensorView x{input, rxn::DType::F32, 1, {2}, {1}};
    rxn::TensorView y{output, rxn::DType::F32, 1, {2}, {1}};

    if (executor.gemv_f32(A, x, y, workspace) != rxn::Status::Ok)
        return 1;
    std::printf("%.0f %.0f\n", output[0], output[1]);
}
```

```sh
c++ -std=c++17 -O2 -pthread -Iinclude example.cpp build/release/librxn.a -o build/release/example
./build/release/example
# 17 39
```

`Executor` 负责 CPU 计算，`Workspace` 提供可复用的临时内存，`TensorView` 描述已有数组，不用复制数据。C 语言调用者可直接查看[完整 C11 示例](tests/c11.c)。

## 为什么做 RXN？

- **小而独立。** 八个算子，支持 C++17 和 C11 接口，除标准库和线程库外不依赖第三方运行时。
- **可控。** 调用方提供输入、输出和工作内存；算子完成后同步返回。批量和张量算子支持协作式超时与取消。
- **面向 CPU。** 支持时自动选择 AVX2/FMA，否则走通用 CPU 路径。默认采用严格浮点模式。

## 性能怎么样？

以下是同一台本机、严格模式下，与 RXN 较早版本进行对比的三组实测数据：

| 操作 | 优化前 → 优化后 | 加速比 |
| --- | ---: | ---: |
| 矩阵乘向量，2048² 列主序 | 71.25 → 3.49 ms | 20.40× |
| Softmax，256×2048 首轴 | 40.82 → 6.06 ms | 6.74× |
| 方阵乘法，512³ | 34.61 → 22.86 ms | 1.51× |

[完整本机实测与方法](DENSE_PERFORMANCE.md) · [原始 CSV](bench/dense-results/summary.csv)

这些倍率是**相对 RXN 自身旧版本**，不是相对其他所有库。[4-vCPU 云端对照](cloud-bench/REPORT.md)还比较了 OpenBLAS 和参考 BLAS：单线程 1024³ 矩阵乘法中，RXN 为 79.95 ms，参考 BLAS 为 577.79 ms，OpenBLAS DGEMM（含输入输出数据转换）为 68.72 ms。这个用例中 RXN 快于参考 BLAS，但未快于 OpenBLAS。实际速度取决于 CPU、输入形状、内存布局和数值语义。

## 更多文档

| 文档 | 内容 |
| --- | --- |
| [完整技术参考](TECHNICAL_REFERENCE.zh-CN.md) | API 约定、工作区大小、浮点行为、取消机制、消毒器与历史性能复测 |
| [C++ 接口](include/rxn.hpp) / [C11 接口](include/rxn_c_api.h) | 完整公开接口 |
| [云端基准](cloud-bench/REPORT.md) | 测试环境、对照方法和原始耗时 |
| [发布说明](PUBLICATION.md) | 公开快照、源代码来源与复现边界 |

## 项目状态与许可证

本仓库是公开的研究快照，并非全部历史提交都已公开。可复现的公开版本请见发布说明。

RXN 采用 [Apache License 2.0](LICENSE)。欢迎在遵循许可证的前提下使用、修改和再分发，也欢迎通过 Issue 交流正确性、性能和文档问题。
