# RXN

**A small CPU library for fast numerical computation and 3D math.**

English | [简体中文](README.zh-CN.md)

RXN gives a native C or C++ application a handful of useful, optimized building blocks: multiply matrices, normalize neural-network activations, transform 3D points, and test whether objects are inside a camera's view.

You get a single static library that you can build with CMake. There is no Python runtime, no GPU driver, and no large machine-learning or graphics framework required.

## What can I use it for?

| I need to… | RXN provides |
| --- | --- |
| Multiply a matrix by another matrix or a vector | GEMM, GEMV |
| Normalize numbers in a neural-network experiment | Softmax, LayerNorm |
| Work with 3D matrices | 4×4 matrix multiplication and inversion |
| Transform many 3D points or find visible objects | Batched point transforms and frustum culling |

This is a focused **CPU kernel library**, not an LLM inference engine or a complete BLAS replacement. The current snapshot provides eight operations, primarily on 32-bit floating-point values. It does not implement GPU computation, quantized inference, or a training framework.

## Try it in a minute

On Linux, install a C/C++ compiler (GCC or Clang) and CMake, then:

```sh
git clone https://github.com/Yukikaze-1145146767/rxn.git
cd rxn
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j 2
ctest --test-dir build/release --output-on-failure
./build/release/rxn_c11
```

The two CTest tests should pass. The last command prints `C11: all 8 operators passed` when successful. The build produces `build/release/librxn.a`.

### A first real computation

Multiply the matrix `[[1, 2], [3, 4]]` by `[5, 6]`. The result is `[17, 39]`.

Save this as `example.cpp` in the repository root:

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

`Executor` manages CPU work, `Workspace` supplies reusable temporary memory, and `TensorView` describes an existing array without copying it. For C callers, see the [complete C11 example](tests/c11.c).

## Why RXN?

- **Small interface.** Eight operations, C++17 and C11 APIs, and no third-party runtime dependency beyond the standard library and threads.
- **Explicit resource control.** Callers provide buffers and reusable workspaces; operations return synchronously. Batch and tensor operations support cooperative time budgets and cancellation.
- **CPU-aware and testable.** Runtime AVX2/FMA dispatch where supported, a generic CPU fallback, and strict floating-point mode by default.

## How fast is it?

Here are three measured improvements over an earlier RXN revision, on the same local test machine, in strict mode:

| Operation | Before → after | Speedup |
| --- | ---: | ---: |
| Matrix × vector, column-major 2048² | 71.25 → 3.49 ms | 20.40× |
| Softmax, 256×2048 along the first axis | 40.82 → 6.06 ms | 6.74× |
| Square matrix multiply, 512³ | 34.61 → 22.86 ms | 1.51× |

[Full local results and methodology](DENSE_PERFORMANCE.md) · [Raw CSV](bench/dense-results/summary.csv)

These are **improvements relative to RXN's own earlier baseline**, not speedups against every other library. The [4-vCPU cloud comparison](cloud-bench/REPORT.md) also measures OpenBLAS and reference BLAS: for a single-thread 1024³ matrix multiply, RXN took 79.95 ms, compared with reference BLAS at 577.79 ms and OpenBLAS DGEMM including input/output conversions at 68.72 ms. RXN was faster than reference BLAS on that case, but not OpenBLAS. Results depend on the CPU, shape, layout and numerical semantics.

## Read more

| Document | What it contains |
| --- | --- |
| [Technical reference (中文)](TECHNICAL_REFERENCE.zh-CN.md) | API conventions, memory sizing, floating-point behavior, cancellation, sanitizer checks and historical benchmarks |
| [C++ API](include/rxn.hpp) / [C11 API](include/rxn_c_api.h) | The complete public interfaces |
| [Cloud benchmark](cloud-bench/REPORT.md) | Reproducible comparison, environment, methodology and raw timings |
| [Publication notes](PUBLICATION.md) | Public snapshot tags, source provenance and reproduction limits |

## Project status and license

This repository is a public research snapshot. Not every historical commit is available in the public repository; see the publication notes for reproducible public versions.

There is currently no LICENSE file in this snapshot. Public visibility alone does not grant permission to redistribute or reuse the source. Issues about correctness, performance, and documentation are welcome.
