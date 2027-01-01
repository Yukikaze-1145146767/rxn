// 测量已经打包好的 4×8 内核。固定 K 和条带数，校验每一个 double。
#include "simd_ai.hpp"
#include "k128.hpp"
#include <cstdio>
#include <cstring>

using namespace rxn::detail::simd;
using Clock = std::chrono::steady_clock;
constexpr int K = 128, M = 128, N = 64;
struct Inputs {
    alignas(64) double a[M/4][K*4], b[N/8][K*8];
};
using Output = double[M][N];

template<Probe P>
RXN_FMA __attribute__((noinline,noclone))
void sweep(const Inputs& in, Output& out, int cols) {
    for (int i=0; i<M; i+=4) {
        for (int j=0; j<cols; j+=8) {
            const double* x = in.a[i/4];
            const double* y = in.b[j/8];
            Tile c{};
            #pragma GCC unroll 2
            for (int z=0; z<K; ++z) {
                step<P>(c,x,y);
                if constexpr (P != Probe::hold_a && P != Probe::hold_both) x += 4;
                if constexpr (P != Probe::hold_b && P != Probe::hold_both) y += 8;
            }
            c.save(out+i,j);
        }
    }
}

RXN_FMA void prepare(bool repeat, Inputs& in, Output& ref) {
    alignas(64) float a[M*K], b[K*N];
    unsigned state = 9413;
    for (int i=0; i<2048*2048+K*N; ++i) {
        state = 1664525*state+1013904223;
        const float v = (int(state>>8)-8388608)*0x1p-21f;
        if (i < M*K) a[i] = v;
        if (i >= 2048*2048) b[i-2048*2048] = v;
    }
    if (repeat) {
        // K 方向重复，移出循环后仍是同一个矩阵乘法。
        for (int i=0; i<M; ++i) std::fill_n(a+i*K,K,a[i*K]);
        for (int z=1; z<K; ++z) std::copy_n(b,N,b+z*N);
    }
    for (int i=0; i<M; i+=4) strips<4>(a+i*K,K,1,4,K,in.a[i/4]);
    for (int j=0; j<N; j+=8) strips<8>(b+j,1,N,8,K,in.b[j/8]);
    for (int i=0; i<M; ++i) {
        for (int j=0; j<N; ++j) {
            double s = 0.;
            for (int z=0; z<K; ++z) s += double(a[i*K+z])*b[z*N+j];
            ref[i][j] = s;
        }
    }
}

int main() {
    if (!has_fma()) return 1;
    Inputs in;
    alignas(64) Output ref, out;
    using Fn = void (*)(const Inputs&, Output&, int);
    struct Case { const char* name; Fn run; };
    const Case cases[] = {{"normal",sweep<Probe::normal>},{"hold_a",sweep<Probe::hold_a>},
                          {"hold_b",sweep<Probe::hold_b>},{"hold_both",sweep<Probe::hold_both>},
                          {"pairs",sweep<Probe::pairs>},{"permute",sweep<Probe::permute>}};
    std::puts("input,cols,round,variant,ns_per_k");
    for (bool repeat : {true,false}) {
        prepare(repeat,in,ref);
        for (int cols : {8,N}) {
            const int n = repeat ? 4 : 3;
            const int reps = 1024/cols;
            for (int r=0; r<4*n; ++r) {
                for (int p=0; p<n; ++p) {
                    const int id = (r/2+(r%2 ? n-1-p : p))%n;
                    auto test = cases[repeat || !id ? id : id+3];
                    test.run(in,out,cols);
                    double times[5];
                    for (auto& t : times) {
                        const auto start = Clock::now();
                        for (int b=0; b<reps; ++b) test.run(in,out,cols);
                        t = std::chrono::duration<double,std::nano>(Clock::now()-start).count();
                        for (int i=0; i<M; ++i)
                            if (std::memcmp(ref[i],out[i],cols*sizeof(double))) return 2;
                    }
                    std::sort(times,times+5);
                    std::printf("%s,%d,%d,%s,%.5f\n",repeat?"repeat":"random",cols,r+1,
                                test.name,times[2]/(reps*(M/4)*(cols/8)*K));
                }
            }
        }
    }
}
