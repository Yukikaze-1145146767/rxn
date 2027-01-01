// 以非零 mark 触及每种路径的工作区边界，并在同一地址改变 B。
#include "internal.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace rxn;
using std::size_t;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); std::exit(1); } } while (false)

int main() {
    constexpr int m=517,k=257,n=73;
    constexpr size_t tasks=2*sizeof(detail::Task);
    constexpr size_t minimum=tasks+alignof(detail::Task)-1;
    std::vector<float> a(m*k), b(k*n), y(m*n), ref(m*n);
    TensorView A{a.data(),DType::F32,2,{m,k},{k,1}};
    TensorView B{b.data(),DType::F32,2,{k,n},{n,1}};
    TensorView C{y.data(),DType::F32,2,{m,n},{n,1}};
    for (int i=0; i<m*k; ++i) a[i]=float(std::sin(.17*i));
    for (int i=0; i<k*n; ++i) b[i]=float(std::cos(.13*i));
    // 前两项在不同的 K 面板抵消，末项应当保留。
    std::fill_n(a.data()+256*k,k,0.f);
    a[256*k]=0x1p60f;
    a[256*k+255]=-0x1p60f;
    a[256*k+256]=1.f;
    b[0]=b[255*n]=b[256*n]=1.f;
    for (bool strict : {true,false}) {
        Executor e({2,1,1<<24,strict});
        std::atomic<bool> stop{true};
        Workspace shortfall(minimum);
        CHECK(shortfall.alloc(1,1));
        CHECK(e.gemm_f32(A,B,C,1,0,false,false,shortfall,{},{&stop})==Status::ResourceExceeded);
        CHECK(shortfall.used()==1);
        for (size_t kib : {0,12,132,196,324}) {
            const size_t need=kib ? tasks+63+2*kib*1024 : minimum;
            for (size_t left=need-(kib!=0); left<=need; ++left) {
                Workspace w(1+left);
                CHECK(w.alloc(1,1));
                for (float beta : {0.f,-.25f}) {
                    b.back()=-b.back();
                    std::fill(y.begin(),y.end(),beta ? 2.f : NAN);
                    for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
                        double sum=0;
                        for (int z=0; z<k; ++z) sum+=double(a[i*k+z])*b[z*n+j];
                        ref[i*n+j]=float(sum+beta*2.);
                    }
                    CHECK(e.gemm_f32(A,B,C,1,beta,false,false,w)==Status::Ok);
                    CHECK(!std::memcmp(y.data(),ref.data(),y.size()*sizeof(float)));
                    CHECK(y[256*n]==1+beta*2);
                    CHECK(w.used()==1);
                }
                CHECK(e.gemm_f32(A,B,C,1,0,false,false,w,{},{&stop})==Status::Cancelled);
                CHECK(e.gemm_f32(A,B,C,1,0,false,false,w,{1})==Status::Timeout);
                const float last=b.back();
                b.back()=INFINITY;
                CHECK(e.gemm_f32(A,B,C,0,0,false,false,w)==Status::NumericalError);
                b.back()=last;
                CHECK(w.used()==1);
            }
        }
    }
    std::printf("ok: minimum=%zu bytes after mark=1, strict and fast, 12/132/196/324 KiB boundaries\n",minimum);
}
