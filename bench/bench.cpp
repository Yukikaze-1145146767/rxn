#include "rxn.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace rxn;
using Vec = std::vector<float>;

TensorView matrix(Vec& a, int m, int n) {
    return {a.data(), DType::F32, 2, {m,n}, {n,1}};
}

TensorView vector_view(Vec& a, int n) {
    return {a.data(), DType::F32, 1, {n}, {1}};
}

struct Bench {
    bool strict;
    FILE* dump;
    int samples;
    bool large;
    bool focus;
    bool products;
    bool multi;
    bool compact;
    const char* filter;
    template<class F>
    void measure(const char* name, const void* out, size_t bytes, F fn) const {
        if (filter && !std::strstr(name,filter)) return;
        using Clock = std::chrono::steady_clock;
        auto time = [&](int reps) {
            auto start = Clock::now();
            for (int i = 0; i < reps; ++i) {
                if (fn() != Status::Ok) {
                    std::fprintf(stderr, "failed: %s\n", name);
                    std::exit(2);
                }
            }
            return std::chrono::duration<double,std::nano>(Clock::now()-start).count();
        };
        time(2);
        std::vector<unsigned char> first(bytes);
        std::memcpy(first.data(), out, bytes);
        int reps = 1;
        while (time(reps) < 1500000 && reps < 1048576) reps *= 2;
        std::vector<double> ns(samples);
        for (auto& v : ns) {
            v = time(reps)/reps;
            if (std::memcmp(first.data(), out, bytes)) {
                std::fprintf(stderr, "nondeterministic: %s\n", name);
                std::exit(3);
            }
        }
        if (dump && std::fwrite(out,1,bytes,dump) != bytes) std::exit(4);
        std::sort(ns.begin(),ns.end());
        std::printf("%s,%s,%.2f,%.2f,%.2f,%d\n", strict?"strict":"fast",name,
                    ns[samples/2],ns[samples/4],ns[3*samples/4],reps);
        std::fflush(stdout);
    }
};

// 列向量原始存放为 N×K。每种调用都与 N 次独立 GEMV 逐元素核对。
void multi_vectors(Bench bench, Executor& exec, Workspace& ws, Vec& a, Vec& x) {
    for (int m : {1024,2048,2047}) {
        const int k = m;
        auto A = matrix(a,m,k);
        for (int n : {1,2,4,8,16,32,64}) {
            Vec b(k*n), columns(m*n), y(m*n);
            auto B = matrix(b,k,n), T = matrix(x,n,k), C = matrix(y,m,n);
            auto separate = [&] {
                for (int j=0; j<n; ++j) {
                    TensorView X{x.data()+j*k,DType::F32,1,{k},{1}};
                    TensorView Y{columns.data()+j*m,DType::F32,1,{m},{1}};
                    auto s = exec.gemv_f32(A,X,Y,ws);
                    if (s != Status::Ok) return s;
                }
                return Status::Ok;
            };
            auto reorder = [&] {
                for (int z=0; z<k; ++z)
                    for (int j=0; j<n; ++j) b[z*n+j] = x[j*k+z];
            };
            auto gemm = [&] { return exec.gemm_f32(A,B,C,1,0,false,false,ws); };
            auto transposed = [&] { return exec.gemm_f32(A,T,C,1,0,false,true,ws); };
            char name[64];
            auto label = [&](const char* method) {
                std::snprintf(name,sizeof(name),"%s_%dx%dx%d",method,m,k,n);
                return !bench.filter || std::strstr(name,bench.filter);
            };
            const auto bytes = y.size()*sizeof(float);
            if (label("separate")) bench.measure(name,columns.data(),bytes,separate);
            else if (separate() != Status::Ok) std::exit(2);
            auto run = [&](const char* method, auto fn) {
                if (!label(method)) return;
                bench.measure(name,y.data(),bytes,fn);
                for (int i=0; i<m; ++i)
                    for (int j=0; j<n; ++j)
                        if (std::memcmp(&y[i*n+j],&columns[j*m+i],sizeof(float))) {
                            std::fprintf(stderr,"%s mismatch (%d,%d)\n",name,i,j);
                            std::exit(6);
                        }
            };
            reorder();
            run("ready",gemm);
            run("reorder",[&] { reorder(); return gemm(); });
            run("transposed",transposed);
        }
    }
    if (ws.used()) std::exit(5);
}

void run(Bench bench, size_t workers) {
    Executor exec({workers,64,256u<<20,bench.strict});
    Workspace ws(bench.large ? 1024*1024 : 4096);
    Vec a(1024*1024), b(512*512), y(512*512), bias(1024);
    if (bench.large) {
        a.resize(2048*2048);
        b.resize(1024*1024);
        y.resize(1024*1024);
        bias.resize(2048);
    }
    unsigned state = 9413;
    for (Vec* v : {&a,&b,&bias})
        for (float& x : *v) {
            state = 1664525*state + 1013904223;
            x = (bench.products || bench.multi || bench.compact) ? (int(state>>8)-8388608)*0x1p-21f
                               : (int(state>>16)-32768)/8192.f;
        }
    if (bench.multi) return multi_vectors(bench,exec,ws,a,b);
    auto gemm = [&](const char* name, int m, int k, int n, bool tb) {
        auto A = matrix(a,m,k), B = tb ? matrix(b,n,k) : matrix(b,k,n), C = matrix(y,m,n);
        bench.measure(name,y.data(),m*n*4,[&] {
            return exec.gemm_f32(A,B,C,1,0,false,tb,ws);
        });
    };
    if (bench.compact) {
        gemm("gemm_1024x1024x8",1024,1024,8,false);
        gemm("gemm_TB_1024x1024x8",1024,1024,8,true);
        gemm("gemm_513x511x13",513,511,13,false);
        gemm("gemm_TB_513x511x17",513,511,17,true);
        gemm("gemm_TB_128x512x512",128,512,512,true);
        gemm("gemm_256",256,256,256,false);
        if (ws.used()) std::exit(5);
        return;
    }
    if (bench.products) {
        gemm("gemm_1024",1024,1024,1024,false);
        gemm("gemm_512",512,512,512,false);
        gemm("gemm_TB_128x1024x1024",128,1024,1024,true);
        gemm("gemm_513x511x513",513,511,513,false);
        auto rows = [&](const char* name, int m, int k, int step = 1) {
            auto A = matrix(a,m,k), X = vector_view(b,k), Y = vector_view(y,m);
            X.stride[0] = step;
            bench.measure(name,y.data(),m*sizeof(float),[&] {
                return exec.gemv_f32(A,X,Y,ws);
            });
        };
        rows("gemv_1024",1024,1024);
        rows("gemv_2048",2048,2048);
        rows("gemv_2047",2047,2047);
        rows("gemv_512x8192",512,8192);
        rows("gemv_2048_step2",2048,2048,2);
        if (ws.used()) std::exit(5);
        return;
    }
    if (bench.large) {
        gemm("gemm_512",512,512,512,false);
        gemm("gemm_TB_128x1024x1024",128,1024,1024,true);
    } else gemm("gemm_4",4,4,4,false);
    gemm("gemm_256",256,256,256,false);
    gemm("gemm_TB_64x512x512",64,512,512,true);
    if (bench.focus) {
        gemm("gemm_513x511x513",513,511,513,false);
        gemm("gemm_2048x2048x1",2048,2048,1,false);
        gemm("gemm_TB_1x1024x1024",1,1024,1024,true);
    }
    for (int n : {bench.large?2048:8,1024}) {
        auto A = matrix(a,n,n), X = vector_view(b,n), Y = vector_view(y,n);
        bench.measure(n==2048?"gemv_2048":n==8?"gemv_8":"gemv_1024",y.data(),n*4,[&] {
            return exec.gemv_f32(A,X,Y,ws);
        });
    }
    if (bench.focus) {
        auto A = matrix(a,2048,2048), X = vector_view(b,2048), Y = vector_view(y,2048);
        std::swap(A.stride[0], A.stride[1]);
        bench.measure("gemv_col_2048",y.data(),2048*4,[&] {
            return exec.gemv_f32(A,X,Y,ws);
        });
    }
    for (int m : {bench.large?256:1,128}) {
        const int n = m==256 ? 2048 : m==1 ? 16 : 1024;
        auto X = matrix(a,m,n), Y = matrix(y,m,n);
        auto G = vector_view(b,n), B = vector_view(bias,n);
        bench.measure(m==256?"softmax_256x2048":m==1?"softmax_16":"softmax_128x1024",y.data(),m*n*4,[&] {
            return exec.softmax_f32(X,Y,1,ws);
        });
        if (bench.focus) {
            if (m==256) bench.measure("softmax_axis0_256x2048",y.data(),m*n*4,[&] {
                return exec.softmax_f32(X,Y,0,ws);
            });
            continue;
        }
        bench.measure(m==256?"norm_256x2048":m==1?"norm_16":"norm_128x1024",y.data(),m*n*4,[&] {
            return exec.layernorm_f32(X,G,B,Y,1e-5f,ws);
        });
    }
    if (bench.focus) {
        if (ws.used()) std::exit(5);
        return;
    }
    float mat[16] = {1.5f,.2f,.1f,4, .2f,.9f,.1f,-2, .1f,-.2f,2,1, 0,0,0,1};
    if (!bench.large) {
        bench.measure("mat4_mul",y.data(),64,[&] { return exec.mat4_mul(mat,b.data(),y.data()); });
        bench.measure("mat4_inv_affine",y.data(),64,[&] { return exec.mat4_inverse(mat,y.data()); });
        bench.measure("mat4_inv_general",y.data(),64,[&] { return exec.mat4_inverse(a.data(),y.data()); });
    }
    const float planes[6][4] = {{1,0,0,2},{-1,0,0,2},{0,1,0,2},
                                {0,-1,0,2},{0,0,1,2},{0,0,-1,2}};
    const int count = bench.large ? 262144 : 65536;
    Vec boxes(6*count);
    std::vector<uint8_t> bits(count);
    for (int i=0; i<count; ++i) for(int j=0; j<3; ++j) {
        boxes[6*i+j] = a[3*i+j];
        boxes[6*i+j+3] = a[3*i+j] + .75f;
    }
    for (int n : {bench.large?count:4,65536}) {
        bench.measure(n==262144?"points_262144":n==4?"points_4":"points_65536",y.data(),12*n,[&] {
            return exec.transform_points_batch(mat,a.data(),n,y.data(),ws);
        });
        bench.measure(n==262144?"cull_262144":n==4?"cull_4":"cull_65536",bits.data(),n,[&] {
            return exec.frustum_cull_batch(planes,boxes.data(),n,bits.data(),ws);
        });
    }
    if (ws.used()) std::exit(5);
}

int main(int argc, char** argv) {
    int samples = argc>1 ? std::atoi(argv[1]) : 9;
    int workers = argc>2 ? std::atoi(argv[2]) : 2;
    if (samples<1 || workers<1 || workers>128) return 1;
    const bool file = argc>3 && std::strcmp(argv[3], "-");
    const bool focus = argc>4 && std::strcmp(argv[4],"focus")==0;
    const bool products = argc>4 && std::strcmp(argv[4],"products")==0;
    const bool multi = argc>4 && std::strcmp(argv[4],"multi")==0;
    const bool compact = argc>4 && std::strcmp(argv[4],"compact")==0;
    const bool large = focus || products || multi || (argc>4 && std::strcmp(argv[4],"large")==0);
    FILE* dump = file ? std::fopen(argv[3],"wb") : nullptr;
    if (file && !dump) return 1;
    std::puts("mode,case,median_ns,q1_ns,q3_ns,reps");
    for (bool strict : {true,false}) run({strict,dump,samples,large,focus,products,multi,compact,argc>5?argv[5]:nullptr},workers);
    return dump && std::fclose(dump) ? 1 : 0;
}
