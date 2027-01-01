#include "rxn_c_api.h"
#include "rxn.hpp"

struct rxn_executor {
    rxn::Executor impl;
    explicit rxn_executor(rxn::ExecutorConfig cfg) : impl(cfg) {}
};

struct rxn_workspace {
    rxn::Workspace impl;
    rxn_workspace(size_t bytes, size_t align) : impl(bytes, align) {}
};

struct rxn_cancel_source {
    std::atomic<bool> flag{false};
};

namespace {
rxn::TensorView view(const rxn_tensor_view& src) {
    rxn::TensorView t;
    t.data = src.data;
    t.dtype = static_cast<rxn::DType>(src.dtype);
    t.rank = src.rank;
    for (int i = 0; i < t.rank && i < 4; ++i) {
        t.shape[i] = src.shape[i];
        t.stride[i] = src.stride[i];
    }
    return t;
}

rxn::CancelToken token(const rxn_cancel_source* src) {
    return {src ? &src->flag : nullptr};
}
} // namespace

extern "C" {

rxn_executor* rxn_executor_create(const rxn_executor_config* cfg) try {
    rxn::ExecutorConfig config;
    if (cfg) config = {cfg->workers, cfg->max_parallel_tasks,
                       cfg->max_tensor_bytes, cfg->strict_fp != 0};
    return new rxn_executor(config);
} catch (...) {
    return nullptr;
}

void rxn_executor_destroy(rxn_executor* exec) { delete exec; }

rxn_workspace* rxn_workspace_create(size_t bytes, size_t align) try {
    return new rxn_workspace(bytes, align);
} catch (...) {
    return nullptr;
}

void rxn_workspace_reset(rxn_workspace* ws) {
    if (ws) ws->impl.reset();
}

void rxn_workspace_destroy(rxn_workspace* ws) { delete ws; }

rxn_cancel_source* rxn_cancel_source_create(void) try {
    return new rxn_cancel_source();
} catch (...) {
    return nullptr;
}

void rxn_cancel_source_cancel(rxn_cancel_source* src) {
    if (src) src->flag.store(true, std::memory_order_release);
}

void rxn_cancel_source_reset(rxn_cancel_source* src) {
    if (src) src->flag.store(false, std::memory_order_release);
}

int rxn_cancel_source_is_cancelled(const rxn_cancel_source* src) try {
    return src && src->flag.load(std::memory_order_acquire);
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

void rxn_cancel_source_destroy(rxn_cancel_source* src) { delete src; }

int rxn_gemm_f32(rxn_executor* exec, const rxn_tensor_view* a, const rxn_tensor_view* b,
                 rxn_tensor_view* c, float alpha, float beta, int trans_a, int trans_b,
                 rxn_workspace* ws, uint64_t budget_ns, const rxn_cancel_source* cancel) try {
    if (!exec || !ws || !a || !b || !c) return RXN_INVALID_ARGUMENT;
    auto av = view(*a);
    auto bv = view(*b);
    auto cv = view(*c);
    return static_cast<int>(exec->impl.gemm_f32(
        av, bv, cv, alpha, beta, trans_a != 0, trans_b != 0,
        ws->impl, {budget_ns}, token(cancel)));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

int rxn_gemv_f32(rxn_executor* exec, const rxn_tensor_view* a, const rxn_tensor_view* x,
                 rxn_tensor_view* y, rxn_workspace* ws, uint64_t budget_ns,
                 const rxn_cancel_source* cancel) try {
    if (!exec || !ws || !a || !x || !y) return RXN_INVALID_ARGUMENT;
    auto av = view(*a);
    auto xv = view(*x);
    auto yv = view(*y);
    return static_cast<int>(exec->impl.gemv_f32(
        av, xv, yv, ws->impl, {budget_ns}, token(cancel)));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

int rxn_softmax_f32(rxn_executor* exec, const rxn_tensor_view* x, rxn_tensor_view* y,
                    int axis, rxn_workspace* ws, uint64_t budget_ns,
                    const rxn_cancel_source* cancel) try {
    if (!exec || !ws || !x || !y) return RXN_INVALID_ARGUMENT;
    auto xv = view(*x);
    auto yv = view(*y);
    return static_cast<int>(exec->impl.softmax_f32(
        xv, yv, axis, ws->impl, {budget_ns}, token(cancel)));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

int rxn_layernorm_f32(rxn_executor* exec, const rxn_tensor_view* x,
                      const rxn_tensor_view* gamma, const rxn_tensor_view* beta,
                      rxn_tensor_view* y, float eps, rxn_workspace* ws,
                      uint64_t budget_ns, const rxn_cancel_source* cancel) try {
    if (!exec || !ws || !x || !gamma || !beta || !y) return RXN_INVALID_ARGUMENT;
    auto xv = view(*x);
    auto gammav = view(*gamma);
    auto betav = view(*beta);
    auto yv = view(*y);
    return static_cast<int>(exec->impl.layernorm_f32(
        xv, gammav, betav, yv, eps,
        ws->impl, {budget_ns}, token(cancel)));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

int rxn_mat4_mul(rxn_executor* exec, const float a[16], const float b[16], float out[16]) try {
    if (!exec) return RXN_INVALID_ARGUMENT;
    return static_cast<int>(exec->impl.mat4_mul(
        a, b, out));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

int rxn_mat4_inverse(rxn_executor* exec, const float a[16], float out[16]) try {
    if (!exec) return RXN_INVALID_ARGUMENT;
    return static_cast<int>(exec->impl.mat4_inverse(
        a, out));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

int rxn_transform_points_batch(rxn_executor* exec, const float m[16], const float* in_xyz,
                               size_t count, float* out_xyz, rxn_workspace* ws,
                               uint64_t budget_ns, const rxn_cancel_source* cancel) try {
    if (!exec || !ws) return RXN_INVALID_ARGUMENT;
    return static_cast<int>(exec->impl.transform_points_batch(
        m, in_xyz, count, out_xyz,
        ws->impl, {budget_ns}, token(cancel)));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

int rxn_frustum_cull_batch(rxn_executor* exec, const float frustum[6][4],
                           const float* aabb6, size_t count, uint8_t* visible,
                           rxn_workspace* ws, uint64_t budget_ns,
                           const rxn_cancel_source* cancel) try {
    if (!exec || !ws) return RXN_INVALID_ARGUMENT;
    return static_cast<int>(exec->impl.frustum_cull_batch(
        frustum, aabb6, count, visible,
        ws->impl, {budget_ns}, token(cancel)));
} catch (...) {
    return RXN_INTERNAL_ERROR;
}

} // extern "C"
