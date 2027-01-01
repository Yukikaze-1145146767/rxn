// 同机对照。只链接到独立基准，生产库仍无 BLAS 依赖。
#include "rxn.hpp"
#include <cblas.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace rxn;
using Clock = std::chrono::steady_clock;

int main() {
    scipy_openblas_set_num_threads(2);
    std::fprintf(stderr,"%s, %s, threads=%d\n",scipy_openblas_get_config(),
                 scipy_openblas_get_corename(),scipy_openblas_get_num_threads());
    if (scipy_openblas_get_num_threads()!=2) return 1;
    Executor executor({2,64,256u<<20,true});
    Workspace ws(1<<20);
    std::puts("size,round,method,median_ns,different_floats,dgemm_ns");
    for (int n : {512,1024}) {
        const int count=n*n;
        std::vector<float> a(count),b(count),out(count),ref(count);
        std::vector<double> x(count),y(count),z(count);
        // 与 products 取相同的输入前缀，B 的起点在 2048² 个随机数之后。
        unsigned state=9413;
        for (int i=0; i<2048*2048+count; ++i) {
            state=1664525*state+1013904223;
            const float value=(int(state>>8)-8388608)*0x1p-21f;
            if (i<count) a[i]=value;
            if (i>=2048*2048) b[i-2048*2048]=value;
        }
        TensorView A{a.data(),DType::F32,2,{n,n},{n,1}};
        TensorView B{b.data(),DType::F32,2,{n,n},{n,1}};
        TensorView C{out.data(),DType::F32,2,{n,n},{n,1}};
        auto run = [&](int method) {
            if (method==0) {
                if (executor.gemm_f32(A,B,C,1,0,false,false,ws)!=Status::Ok) std::exit(2);
                return 0.;
            } else {
                std::copy(a.begin(),a.end(),x.begin());
                std::copy(b.begin(),b.end(),y.begin());
                const auto start=Clock::now();
                scipy_cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,n,n,
                                  1.,x.data(),n,y.data(),n,0.,z.data(),n);
                const auto ns=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                std::copy(z.begin(),z.end(),out.begin());
                return ns;
            }
        };
        run(0);
        ref=out;
        run(1);
        for (int round=1; round<=6; ++round) {
            for (int pos=0; pos<2; ++pos) {
                const int method=(round-1+pos)%2;
                double times[5], kernels[5];
                int differences=0;
                for (int sample=0; sample<5; ++sample) {
                    const auto start=Clock::now();
                    kernels[sample]=run(method);
                    times[sample]=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                    int changed=0;
                    for (int i=0; i<count; ++i)
                        changed+=std::memcmp(&ref[i],&out[i],sizeof(float))!=0;
                    differences=std::max(differences,changed);
                }
                if (!method && differences) return 3;
                std::sort(times,times+5);
                std::sort(kernels,kernels+5);
                std::printf("%d,%d,%s,%.0f,%d,%.0f\n",n,round,method?"openblas":"rxn",
                            times[2],differences,kernels[2]);
            }
        }
        // 分块求和可能吞掉末项。顺序累加先精确抵消再加一。
        std::fill(a.begin(),a.end(),0.f);
        std::fill(b.begin(),b.end(),1.f);
        for (int i=0; i<n; ++i) {
            a[i*n]=0x1p60f;
            a[i*n+n-2]=-0x1p60f;
            a[i*n+n-1]=1.f;
        }
        run(0);
        if (std::count(out.begin(),out.end(),1.f)!=count) return 4;
        run(1);
        const int different=count-std::count(out.begin(),out.end(),1.f);
        std::fprintf(stderr,"cancellation n=%d rxn=1 openblas[0]=%g different=%d/%d\n",
                     n,out.front(),different,count);
    }
}
