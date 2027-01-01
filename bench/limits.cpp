#include "internal.hpp"
#include <immintrin.h>
#include <cstdio>
using namespace rxn;
using namespace rxn::detail;

// 10 条独立依赖链，每轮 10 × 4 × 2 次浮点运算。
__attribute__((target("avx2,fma"),noinline))
double compute(size_t iterations, double seed) {
    __m256d a[10];
    for (int i=0;i<10;++i) a[i]=_mm256_set1_pd(seed+i);
    auto factor=_mm256_set1_pd(0.9999999), inc=_mm256_set1_pd(0.000004);
    for (size_t j=0;j<iterations;++j) {
        #pragma GCC unroll 10
        for (int i=0;i<10;++i) a[i]=_mm256_fmadd_pd(a[i],factor,inc);
    }
    for (int i=1;i<10;++i) a[0]=_mm256_add_pd(a[0],a[i]);
    double out[4];
    _mm256_storeu_pd(out,a[0]);
    return out[0]+out[1]+out[2]+out[3];
}

__attribute__((target("avx2"),noinline))
double scan(const float* p,size_t n,size_t repeats) {
    __m256i a[4]{};
    for (size_t t=0;t<repeats;++t) {
        asm volatile("" ::: "memory");
        for (size_t j=0;j<n;j+=32) {
            if (j+528<n) {
                __builtin_prefetch(p+j+512,0,1);
                __builtin_prefetch(p+j+528,0,1);
            }
            #pragma GCC unroll 4
            for (int i=0;i<4;++i)
                a[i]=_mm256_or_si256(a[i],_mm256_castps_si256(_mm256_loadu_ps(p+j+8*i)));
        }
    }
    auto x=_mm256_or_si256(_mm256_or_si256(a[0],a[1]),_mm256_or_si256(a[2],a[3]));
    return _mm256_movemask_ps(_mm256_castsi256_ps(x));
}

int main() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return 1;
    using Clock=std::chrono::steady_clock;
    std::vector<float> data(2u*8192*1024);
    for (size_t i=0;i<data.size();++i) data[i]=float(i%13)-5;
    std::puts("lanes,KiB_per_lane,unit,q1,median,q3");
    for (size_t lanes:{1u,2u}) {
        Pool pool({lanes,64,256u<<20,false});
        Workspace ws(4096);
        for (size_t kib:{0u,16u,256u,1024u,8192u,32768u}) {
            const size_t n=kib*256, reps=n?(16u<<20)/n:500000;
            double rates[11]{};
            for (int trial=-2;trial<11;++trial) {
                double result[2]{};
                auto start=Clock::now();
                {
                    Call call(pool,ws,{},{});
                    if (call.run(lanes,[&](size_t l) {
                        result[l]=n?scan(data.data()+n*l,n,reps):compute(reps,1.+l);
                        return true;
                    })!=Status::Ok) return 2;
                }
                double ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                for(size_t l=0;l<lanes;++l)
                    if (n ? result[l]!=255 : !(result[l]>200 && result[l]<1600)) return 3;
                if (trial>=0) rates[trial]=lanes*reps*(n?4*n:80)/ns;
            }
            std::sort(rates,rates+11);
            std::printf("%zu,%zu,%s,%.3f,%.3f,%.3f\n",lanes,kib,kib?"GB/s":"GFLOP/s",rates[2],rates[5],rates[8]);
        }
    }
}
