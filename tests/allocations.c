// 仅用于 Linux/glibc 独立验证，包含所有 worker 在调用期间的分配。
#include "rxn_c_api.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

static _Atomic int active;
extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_memalign(size_t, size_t);

void *malloc(size_t n) {
    if (active) _exit(91);
    return __libc_malloc(n);
}
void *calloc(size_t n, size_t s) {
    if (active) _exit(92);
    return __libc_calloc(n,s);
}
void *realloc(void *p, size_t n) {
    if (active) _exit(93);
    return __libc_realloc(p,n);
}
void *aligned_alloc(size_t a, size_t n) {
    if (active) _exit(94);
    return __libc_memalign(a,n);
}
int posix_memalign(void **p, size_t a, size_t n) {
    if (active) _exit(95);
    *p = __libc_memalign(a,n);
    return *p ? 0 : 12;
}

int main(void) {
    enum { m=131, k=513, n=129 };
    static float a[m*k], b[k*n], c[m*n], x[2*k], y[m];
    for (int i=0; i<m*k; ++i) a[i]=(i%13)-6;
    for (int i=0; i<k*n; ++i) b[i]=(i%7)-3;
    for (int i=0; i<2*k; ++i) x[i]=(i%5)-2;
    rxn_tensor_view A={a,0,2,{m,k},{k,1}}, B={b,0,2,{k,n},{n,1}};
    rxn_tensor_view C={c,0,2,{m,n},{n,1}}, T={b,0,2,{n,k},{k,1}};
    rxn_tensor_view X={x,0,1,{k},{2}}, Y={y,0,1,{m},{1}};
    for (int strict=0; strict<=1; ++strict) {
        rxn_executor_config cfg={2,1,1<<24,strict};
        rxn_executor *e=rxn_executor_create(&cfg);
        rxn_workspace *w=rxn_workspace_create(1<<20,64);
        rxn_workspace *tight=rxn_workspace_create(128,64);
        if (!e || !w || !tight) return 1;
        active=1;
        for (int i=0; i<4; ++i) {
            if (rxn_gemm_f32(e,&A,&B,&C,1,0,0,0,w,0,NULL)!=RXN_OK) return 2;
            if (rxn_gemm_f32(e,&A,&T,&C,1,-.5f,0,1,w,0,NULL)!=RXN_OK) return 3;
            X.stride[0]=1+i%2;
            if (rxn_gemv_f32(e,&A,&X,&Y,w,0,NULL)!=RXN_OK) return 4;
            const int widths[]={2,3,4,16};
            const int cols=widths[i];
            rxn_tensor_view V={b,0,2,{cols,k},{k,1}}, D={c,0,2,{m,cols},{cols,1}};
            if (rxn_gemm_f32(e,&A,&V,&D,1,0,0,1,w,0,NULL)!=RXN_OK) return 5;
            if (rxn_gemm_f32(e,&A,&T,&C,1,0,0,1,tight,0,NULL)!=RXN_OK) return 6;
        }
        active=0;
        rxn_workspace_destroy(tight);
        rxn_workspace_destroy(w);
        rxn_executor_destroy(e);
    }
    return 0;
}
