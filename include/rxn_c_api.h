#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum rxn_status {
    RXN_OK = 0, RXN_INVALID_ARGUMENT = 1, RXN_SINGULAR = 2,
    RXN_NUMERICAL_ERROR = 3, RXN_TIMEOUT = 4, RXN_CANCELLED = 5,
    RXN_RESOURCE_EXCEEDED = 6, RXN_UNSUPPORTED = 7, RXN_INTERNAL_ERROR = 8
};

typedef struct rxn_tensor_view {
    void* data;
    int dtype; /* 0 = F32, 1 = I8 */
    int rank;
    int64_t shape[4];
    int64_t stride[4];
} rxn_tensor_view;

typedef struct rxn_executor_config {
    size_t workers;
    size_t max_parallel_tasks;
    size_t max_tensor_bytes;
    int strict_fp;
} rxn_executor_config;

typedef struct rxn_executor rxn_executor;
typedef struct rxn_workspace rxn_workspace;
typedef struct rxn_cancel_source rxn_cancel_source;

rxn_executor* rxn_executor_create(const rxn_executor_config* cfg);
void rxn_executor_destroy(rxn_executor* exec);
rxn_workspace* rxn_workspace_create(size_t bytes, size_t align);
void rxn_workspace_reset(rxn_workspace* ws);
void rxn_workspace_destroy(rxn_workspace* ws);
rxn_cancel_source* rxn_cancel_source_create(void);
void rxn_cancel_source_cancel(rxn_cancel_source* src);
void rxn_cancel_source_reset(rxn_cancel_source* src);
int rxn_cancel_source_is_cancelled(const rxn_cancel_source* src);
void rxn_cancel_source_destroy(rxn_cancel_source* src);

int rxn_gemm_f32(rxn_executor* exec, const rxn_tensor_view* a, const rxn_tensor_view* b,
                 rxn_tensor_view* c, float alpha, float beta, int trans_a, int trans_b,
                 rxn_workspace* ws, uint64_t budget_ns, const rxn_cancel_source* cancel);
int rxn_gemv_f32(rxn_executor* exec, const rxn_tensor_view* a, const rxn_tensor_view* x,
                 rxn_tensor_view* y, rxn_workspace* ws, uint64_t budget_ns,
                 const rxn_cancel_source* cancel);
int rxn_softmax_f32(rxn_executor* exec, const rxn_tensor_view* x, rxn_tensor_view* y,
                    int axis, rxn_workspace* ws, uint64_t budget_ns,
                    const rxn_cancel_source* cancel);
int rxn_layernorm_f32(rxn_executor* exec, const rxn_tensor_view* x,
                      const rxn_tensor_view* gamma, const rxn_tensor_view* beta,
                      rxn_tensor_view* y, float eps, rxn_workspace* ws,
                      uint64_t budget_ns, const rxn_cancel_source* cancel);

int rxn_mat4_mul(rxn_executor* exec, const float a[16], const float b[16], float out[16]);
int rxn_mat4_inverse(rxn_executor* exec, const float a[16], float out[16]);
int rxn_transform_points_batch(rxn_executor* exec, const float m[16], const float* in_xyz,
                               size_t count, float* out_xyz, rxn_workspace* ws,
                               uint64_t budget_ns, const rxn_cancel_source* cancel);
int rxn_frustum_cull_batch(rxn_executor* exec, const float frustum[6][4],
                           const float* aabb6, size_t count, uint8_t* visible,
                           rxn_workspace* ws, uint64_t budget_ns,
                           const rxn_cancel_source* cancel);

#ifdef __cplusplus
}
#endif
