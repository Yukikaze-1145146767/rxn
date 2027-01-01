#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace rxn {

enum class Status : int {
    Ok = 0, InvalidArgument = 1, Singular = 2, NumericalError = 3,
    Timeout = 4, Cancelled = 5, ResourceExceeded = 6, Unsupported = 7,
    InternalError = 8
};

enum class DType : int { F32 = 0, I8 = 1 };

struct TensorView {
    void* data = nullptr;
    DType dtype = DType::F32;
    int rank = 0;
    std::int64_t shape[4] = {};
    std::int64_t stride[4] = {}; // Elements, not bytes
};

struct Budget {
    std::uint64_t budget_ns = 0; // Relative to entry, 0 means unlimited
};

struct CancelToken {
    const std::atomic<bool>* flag = nullptr;
};

struct ExecutorConfig {
    std::size_t workers = 4;
    std::size_t max_parallel_tasks = 64;
    std::size_t max_tensor_bytes = 256ull * 1024 * 1024;
    bool strict_fp = true;
};

class Workspace {
public:
    explicit Workspace(std::size_t bytes, std::size_t align = 64);
    ~Workspace();
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    void reset();
    std::size_t mark() const;
    void rewind(std::size_t pos);
    void* alloc(std::size_t bytes, std::size_t align = 64);
    std::size_t capacity() const;
    std::size_t used() const;

private:
    unsigned char* storage_ = nullptr;
    unsigned char* base_ = nullptr;
    std::size_t capacity_;
    std::size_t used_ = 0;
};

namespace detail { class Pool; }

class Executor {
public:
    explicit Executor(ExecutorConfig cfg = {});
    ~Executor();
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;

    Status gemm_f32(const TensorView& a, const TensorView& b, TensorView& c,
                    float alpha, float beta, bool trans_a, bool trans_b,
                    Workspace& ws, Budget budget = {}, CancelToken cancel = {});
    Status gemv_f32(const TensorView& a, const TensorView& x, TensorView& y,
                    Workspace& ws, Budget budget = {}, CancelToken cancel = {});
    Status softmax_f32(const TensorView& x, TensorView& y, int axis,
                       Workspace& ws, Budget budget = {}, CancelToken cancel = {});
    Status layernorm_f32(const TensorView& x, const TensorView& gamma,
                         const TensorView& beta, TensorView& y, float eps,
                         Workspace& ws, Budget budget = {}, CancelToken cancel = {});

    Status mat4_mul(const float a[16], const float b[16], float out[16]);
    Status mat4_inverse(const float a[16], float out[16]);
    Status transform_points_batch(const float m[16], const float* in_xyz,
                                  std::size_t count, float* out_xyz, Workspace& ws,
                                  Budget budget = {}, CancelToken cancel = {});
    Status frustum_cull_batch(const float frustum[6][4], const float* aabb6,
                              std::size_t count, std::uint8_t* visible, Workspace& ws,
                              Budget budget = {}, CancelToken cancel = {});

private:
    detail::Pool* pool_;
};

} // namespace rxn
