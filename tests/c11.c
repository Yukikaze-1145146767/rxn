#include "rxn_c_api.h"

#include <math.h>
#include <stdio.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "c11.c:%d failed: %s\n", __LINE__, #expr); return 1; \
} } while (0)

int main(void) {
    rxn_executor_destroy(NULL);
    rxn_workspace_reset(NULL);
    rxn_workspace_destroy(NULL);
    rxn_cancel_source_cancel(NULL);
    rxn_cancel_source_reset(NULL);
    rxn_cancel_source_destroy(NULL);
    CHECK(!rxn_cancel_source_is_cancelled(NULL));
    rxn_executor_config bad = {0, 1, 64, 1};
    CHECK(!rxn_executor_create(&bad));
    CHECK(!rxn_workspace_create(64, 3));

    rxn_executor* e = rxn_executor_create(NULL);
    rxn_workspace* w = rxn_workspace_create(512, 64);
    rxn_cancel_source* s = rxn_cancel_source_create();
    CHECK(e && w && s);
    float a[] = {1, 2, 3, 4}, b[] = {5, 6}, out[4] = {NAN, NAN, NAN, NAN};
    rxn_tensor_view A = {a, 0, 2, {2, 2}, {2, 1}};
    rxn_tensor_view C = {out, 0, 2, {2, 2}, {2, 1}};
    rxn_tensor_view X = {b, 0, 1, {2}, {1}};
    rxn_tensor_view Y = {out, 0, 1, {2}, {1}};
    float m[16] = {1,0,0,5, 0,1,0,6, 0,0,1,7, 0,0,0,1};
    float p[3] = {1, 2, 3};
    const float planes[6][4] = {{1,0,0,0}};
    const float box[6] = {-2,0,0,-1,1,1};
    uint8_t visible = 1;

    CHECK(rxn_gemm_f32(e,&A,&A,&C,1,0,1,0,w,0,NULL) == RXN_OK);
    CHECK(out[0] == 10 && out[1] == 14 && out[2] == 14 && out[3] == 20);
    CHECK(rxn_gemv_f32(e,&A,&X,&Y,w,0,s) == RXN_OK);
    CHECK(out[0] == 17 && out[1] == 39);
    CHECK(rxn_softmax_f32(e,&X,&Y,0,w,0,NULL) == RXN_OK);
    CHECK(fabs(out[0] - 0.26894142) < 1e-6 && fabs(out[0] + out[1] - 1) < 1e-6);
    CHECK(rxn_layernorm_f32(e,&X,&X,&X,&Y,0.75f,w,0,NULL) == RXN_OK);
    CHECK(out[0] == 2.5f && out[1] == 9);
    CHECK(rxn_mat4_mul(e,m,m,m) == RXN_OK && m[3] == 10);
    CHECK(rxn_mat4_inverse(e,m,m) == RXN_OK && m[11] == -14);
    CHECK(rxn_transform_points_batch(e,m,p,1,p,w,0,s) == RXN_OK);
    CHECK(p[0] == -9 && p[1] == -10 && p[2] == -11);
    CHECK(rxn_frustum_cull_batch(e,planes,box,1,&visible,w,0,s) == RXN_OK && !visible);
    rxn_cancel_source_cancel(s);
    CHECK(rxn_cancel_source_is_cancelled(s));
    CHECK(rxn_softmax_f32(e,&X,&Y,0,w,1,s) == RXN_CANCELLED);
    rxn_cancel_source_reset(s);
    CHECK(!rxn_cancel_source_is_cancelled(s));
    CHECK(rxn_gemv_f32(e,NULL,&X,&Y,w,0,s) == RXN_INVALID_ARGUMENT);
    CHECK(rxn_softmax_f32(e,&X,&Y,0,NULL,0,NULL) == RXN_INVALID_ARGUMENT);
    CHECK(rxn_mat4_mul(NULL,m,m,m) == RXN_INVALID_ARGUMENT);
    X.dtype = 99;
    CHECK(rxn_softmax_f32(e,&X,&Y,0,w,0,s) == RXN_INVALID_ARGUMENT);
    rxn_workspace_reset(w);
    rxn_workspace_destroy(w);
    rxn_executor_destroy(e);
    rxn_cancel_source_destroy(s);
    puts("C11: all 8 operators passed");
    return 0;
}
