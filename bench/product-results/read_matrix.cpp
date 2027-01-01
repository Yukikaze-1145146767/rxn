#include "internal.hpp"
#include <immintrin.h>
#include <cstdio>
using namespace rxn;
using namespace rxn::detail;
__attribute__((target("avx2"))) unsigned stream(const float* p, size_t n) {
    __m256i a[4]{};
    for (size_t j=0;j<n;j+=32) {
        if (j+512<n) {__builtin_prefetch(p+j+512,0,1);__builtin_prefetch(p+j+528,0,1);}
        #pragma GCC unroll 4
        for(size_t i=0;i<4;++i) a[i]=_mm256_or_si256(a[i],_mm256_castps_si256(_mm256_loadu_ps(p+j+i*8)));
    }
    auto m=_mm256_or_si256(_mm256_or_si256(a[0],a[1]),_mm256_or_si256(a[2],a[3]));
    return _mm256_movemask_ps(_mm256_castsi256_ps(m));
}
int main() {
    const size_t n=2048*2048;
    std::vector<float> a(n);
    for(size_t i=0;i<n;++i)a[i]=float(i%13)-5;
    Pool pool({2,64,256u<<20,false});
    Workspace w(1<<20);
    for(int round=0;round<5;++round) {
        double t[51];
        for(double& s:t){
            unsigned y[64]{};
            auto start=std::chrono::steady_clock::now();
            {
                Call call(pool,w,{},{});
                std::atomic<size_t> next{0};
                if(call.run(2,[&](size_t){
                    for(;;){
                        size_t i=next.fetch_add(1,std::memory_order_relaxed);
                        if(i>=64)break;
                        y[i]=stream(a.data()+i*n/64,n/64);
                    }
                    return true;
                })!=Status::Ok) return 2;
            }
            s=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            for(auto z:y) if(z!=255)return 3;
        }
        std::sort(t,t+51);
        printf("%.3f ms %.3f GB/s\n",t[25],n*4/(1e6*t[25]));
    }
}
