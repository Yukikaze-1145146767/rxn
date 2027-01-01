#include "rxn.hpp"
#include "../src/internal.hpp"

#include <array>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace rxn;
using std::size_t;
using Vec = std::vector<float>;
using Ref = std::vector<long double>;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "runtime.cpp:%d failed: %s\n", __LINE__, #expr); \
    std::abort(); \
} } while (false)

TensorView dense(float* p, std::initializer_list<int64_t> dims) {
    TensorView t{p, DType::F32, static_cast<int>(dims.size())};
    std::copy(dims.begin(), dims.end(), t.shape);
    int64_t step = 1;
    for (int i = t.rank - 1; i >= 0; --i) {
        t.stride[i] = step;
        step *= t.shape[i];
    }
    return t;
}

void near(const Vec& result, const Ref& ref, long double tol = 1e-4L) {
    CHECK(result.size() == ref.size());
    long double error = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const long double diff = result[i] - ref[i];
        error += diff * diff;
        norm += ref[i] * ref[i];
    }
    CHECK(std::sqrt(error) <= tol * std::max(1.L, std::sqrt(norm)));
}

void workspace_and_validation() {
    for (size_t align : {0, 3, 12}) {
        try { Workspace w(10, align); CHECK(false); }
        catch (const std::invalid_argument&) {}
    }
    for (auto cfg : {ExecutorConfig{0,1,1}, ExecutorConfig{1,0,1}, ExecutorConfig{1,1,0}}) {
        try { Executor e(cfg); CHECK(false); }
        catch (const std::invalid_argument&) {}
    }

    Workspace w(512, 1), empty(0);
    CHECK(w.capacity() == 512 && !empty.alloc(1) && w.alloc(3, 1));
    auto mark = w.mark();
    void* p = w.alloc(5, 128);
    CHECK(p && reinterpret_cast<uintptr_t>(p) % 128 == 0);
    w.rewind(mark);
    w.rewind(513);
    CHECK(!w.alloc(1, 3) && !w.alloc(SIZE_MAX) && w.used() == mark);
    Executor e({2, 1, 16, true});
    float x[] = {1, 2, 3, 4, 5}, y[5]{};
    auto X = dense(x, {2, 2}), Y = dense(y, {2, 2});
    std::atomic<bool> flag{true};
    auto check = [&](TensorView t, Status expected) {
        CHECK(e.softmax_f32(t, Y, 1, empty, {1}, {&flag}) == expected);
    };
    auto bad = X;
    bad.rank = 5; check(bad, Status::InvalidArgument);
    bad = X; bad.data = nullptr; check(bad, Status::InvalidArgument);
    bad = X; bad.dtype = DType(-7); check(bad, Status::InvalidArgument);
    bad = X; bad.stride[1] = 0; check(bad, Status::InvalidArgument);
    bad = X; bad.shape[0] = -1; check(bad, Status::InvalidArgument);
    bad = X; bad.dtype = DType::I8; check(bad, Status::Unsupported);
    bad.shape[0] = 3; check(bad, Status::InvalidArgument);
    Y.stride[0] = 3; check(X, Status::InvalidArgument);
    Y.stride[0] = 2; check(X, Status::ResourceExceeded);
    CHECK(e.softmax_f32(X,Y,1,w,{1},{&flag}) == Status::Cancelled);
    CHECK(e.softmax_f32(X,Y,1,w,{1}) == Status::Timeout);
    CHECK(e.softmax_f32(X,Y,1,w,{UINT64_MAX}) == Status::Ok);
    CHECK(e.softmax_f32(X,Y,-1,w) == Status::InvalidArgument);
    CHECK(e.softmax_f32(X,Y,2,w) == Status::InvalidArgument);
    X.stride[3] = -1; X.shape[2] = 0;
    CHECK(e.softmax_f32(X,Y,0,w) == Status::Ok);
    // Keep shape equality so overflow cases cannot pass by shape mismatch.
    auto huge = dense(x,{3,2});
    huge.stride[0] = INT64_MAX; huge.stride[1] = 3;
    auto dst = dense(y,{3,2});
    CHECK(e.softmax_f32(huge,dst,0,w) == Status::InvalidArgument);
    huge = dense(x,{3,2}); huge.stride[0] = INT64_MAX / 3;
    CHECK(e.softmax_f32(huge,dst,0,w) == Status::InvalidArgument);
    huge = dense(x,{3,2}); huge.shape[0] = dst.shape[0] = INT64_MAX;
    CHECK(e.softmax_f32(huge,dst,0,w) == Status::InvalidArgument);
    huge.shape[1] = dst.shape[1] = 4;
    huge.stride[0] = dst.stride[0] = 4;
    CHECK(e.softmax_f32(huge,dst,0,w) == Status::InvalidArgument);
    auto v = dense(x,{5}), z = dense(y,{5});
    CHECK(e.softmax_f32(v,z,0,w,{1},{&flag}) == Status::ResourceExceeded);
    v.dtype = DType::I8;
    CHECK(e.softmax_f32(v,z,0,w,{1},{&flag}) == Status::Unsupported);
    // Logical bytes, not the span, determine the configured memory limit.
    v = dense(x,{3}); z = dense(y,{3}); v.stride[0] = 2;
    CHECK(e.softmax_f32(v,z,0,w) == Status::Ok);
    CHECK(e.layernorm_f32(v,v,v,z,0,w) == Status::InvalidArgument);
    CHECK(e.gemm_f32(X,X,Y,INFINITY,0,false,false,w) == Status::InvalidArgument);
    CHECK(e.gemm_f32(X,X,Y,1,NAN,false,false,w) == Status::InvalidArgument);
    CHECK(w.used() == mark);
    w.reset(); CHECK(w.mark() == 0);
}

void products(Executor& e) {
    Workspace w(2048);
    CHECK(w.alloc(11, 1));
    constexpr int m = 19, n = 35, k = 73;
    for (bool ta : {false,true}) for (bool tb : {false,true}) {
        Vec a(m*k*3, NAN), b(k*n*3, NAN), c(m*n, NAN), x(2*k,NAN), y(m);
        auto A = ta ? dense(a.data(),{k,m}) : dense(a.data(),{m,k});
        auto B = tb ? dense(b.data(),{n,k}) : dense(b.data(),{k,n});
        auto C = dense(c.data(),{m,n}), X = dense(x.data(),{k}), Y = dense(y.data(),{m});
        A.stride[0] = 2*A.shape[1]+1; A.stride[1] = 2;
        B.stride[0] = 2*B.shape[1]+1; B.stride[1] = 2;
        X.stride[0] = 2;
        Ref ref(m*n), v(m);
        for (int z = 0; z < k; ++z) {
            x[2*z] = std::cos(z*0.21);
            for (int i = 0; i < m; ++i) {
                const float left = std::sin(3.4*i+z);
                a[ta ? z*(2*m+1)+2*i : i*(2*k+1)+2*z] = left;
                v[i] += (long double)left * x[2*z];
                for (int j = 0; j < n; ++j) {
                    const float right = std::cos(j+z*0.73);
                    b[tb ? j*(2*k+1)+2*z : z*(2*n+1)+2*j] = right;
                    ref[i*n+j] += 1.25L*left*right;
                }
            }
        }
        CHECK(e.gemm_f32(A,B,C,1.25f,-0.f,ta,tb,w) == Status::Ok);
        near(c,ref);
        const auto first = c;
        CHECK(e.gemm_f32(A,B,C,1.25f,0,ta,tb,w) == Status::Ok);
        CHECK(!std::memcmp(c.data(),first.data(),c.size()*sizeof(float)));
        CHECK(e.gemm_f32(A,B,C,1.25f,-0.5f,ta,tb,w) == Status::Ok);
        for (size_t i = 0; i < c.size(); ++i) ref[i] -= 0.5L*first[i];
        near(c,ref);
        if (!ta) {
            CHECK(e.gemv_f32(A,X,Y,w) == Status::Ok);
            near(y,v);
        }
        c[0] = NAN;
        CHECK(e.gemm_f32(A,B,C,1,1,ta,tb,w) == Status::NumericalError);
        CHECK(w.used() == 11);
    }
}

void reductions(Executor& e) {
    Workspace w(1024);
    constexpr int len = 2*3*4*5;
    Vec x(2*len,NAN), y(len), g(10,NAN), b(10,NAN);
    auto X = dense(x.data(),{2,3,4,5}), Y = dense(y.data(),{2,3,4,5});
    for (auto& step : X.stride) step *= 2;
    for (int i = 0; i < len; ++i) x[i*2] = 1200*std::sin(i*0.8);
    Ref ref(len);
    for (int axis = 0; axis < 4; ++axis) {
        const int n = Y.shape[axis], step = Y.stride[axis];
        for (int i = 0; i < len; ++i) {
            int base = i - (i/step%n)*step;
            long double sum = 0;
            for (int j = 0; j < n; ++j)
                sum += std::exp((long double)x[2*(base+j*step)] - x[2*i]);
            ref[i] = 1/sum;
        }
        CHECK(e.softmax_f32(X,Y,axis,w) == Status::Ok);
        near(y,ref,1e-5L);
    }
    auto G = dense(g.data(),{5}), B = dense(b.data(),{5});
    G.stride[0] = B.stride[0] = 2;
    for (int j = 0; j < 5; ++j) { g[2*j] = j-3; b[2*j] = 1+j; }
    for (int i = 0; i < len; i += 5) {
        long double mean = 0, var = 0;
        for (int j = i; j < i+5; ++j) mean += x[2*j]/5.L;
        for (int j = i; j < i+5; ++j) var += std::pow(x[2*j]-mean,2)/5.L;
        for (int j = 0; j < 5; ++j)
            ref[i+j] = (x[2*(i+j)]-mean)/std::sqrt(var+1e-5L)*g[2*j]+b[2*j];
    }
    CHECK(e.layernorm_f32(X,G,B,Y,1e-5f,w) == Status::Ok);
    near(y,ref);
    X = dense(x.data(),{1}); Y = dense(y.data(),{1});
    G.shape[0] = B.shape[0] = 1;
    CHECK(e.layernorm_f32(X,G,B,Y,1e-6f,w) == Status::Ok && y[0] == b[0]);
}

void render(Executor& e) {
    Workspace w(1024), empty(0);
    using Mat = std::array<float,16>;
    const Mat t{1,0,0,40000, 0,1,0,20, 0,0,1,-50, 0,0,0,1};
    const Mat a{0,2,1,3, 3,4,0,0, 2,1,1,4, 1,0,0,1};
    for (Mat m : {t,a}) {
        auto inv = m;
        CHECK(e.mat4_inverse(inv.data(),inv.data()) == Status::Ok);
        long double residual = 0, ma = 0, mb = 0;
        for (int i = 0; i < 16; ++i) {
            long double err = -(i/4 == i%4);
            for (int j = 0; j < 4; ++j)
                err += (long double)m[i/4*4+j]*inv[j*4+i%4];
            residual += err*err;
            ma += (long double)m[i]*m[i];
            mb += (long double)inv[i]*inv[i];
        }
        CHECK(std::sqrt(residual) <= 1e-5L*std::max(1.L,std::sqrt(ma*mb)));
    }
    auto l = t, r = a;
    CHECK(e.mat4_mul(l.data(),a.data(),l.data()) == Status::Ok);
    CHECK(e.mat4_mul(t.data(),r.data(),r.data()) == Status::Ok);
    CHECK(l == r && l[0] == 40000 && l[3] == 40003);
    Mat bad{};
    CHECK(e.mat4_inverse(bad.data(),bad.data()) == Status::Singular);
    bad[15] = NAN;
    CHECK(e.mat4_inverse(bad.data(),bad.data()) == Status::NumericalError);

    const float f[6][4] = {{1,0,0,1},{-1,0,0,1},{0,1,0,1},
                           {0,-1,0,1},{0,0,1,1},{0,0,-1,1}};
    constexpr size_t n = 1301;
    Vec points(n*3), boxes(n*6);
    std::vector<uint8_t> visible(n);
    for (size_t i = 0; i < n*3; ++i) {
        points[i] = std::sin(i*.33)*32;
        boxes[(i/3)*6 + i%3] = float(int(i%13)-6)/2;
        boxes[(i/3)*6 + i%3+3] = float(int(i%13)-6)/2 + 1;
    }
    Vec original = points;
    CHECK(e.transform_points_batch(a.data(),points.data(),n,points.data(),w) == Status::Ok);
    CHECK(e.frustum_cull_batch(f,boxes.data(),n,visible.data(),w) == Status::Ok);
    for (size_t i = 0; i < n; ++i) {
        bool hit = true;
        for (int j = 0; j < 3; ++j) {
            long double ref = a[4*j+3];
            for (int k = 0; k < 3; ++k) ref += (long double)original[i*3+k]*a[4*j+k];
            CHECK(std::abs(points[3*i+j]-ref) <= 1e-5L*std::max(1.L,std::abs(ref)));
            hit &= boxes[6*i+j] <= 1 && boxes[6*i+j+3] >= -1;
        }
        CHECK(visible[i] == hit);
    }
    std::atomic<bool> flag{true};
    CHECK(e.transform_points_batch(t.data(),nullptr,0,nullptr,empty) == Status::Ok);
    CHECK(e.frustum_cull_batch(f,nullptr,0,nullptr,empty,{1},{&flag}) == Status::Cancelled);
    // A zero-sized call can finish within one steady_clock tick. Test the
    // deadline on a real batch whose mandatory bounds pass consumes time.
    CHECK(e.frustum_cull_batch(f,nullptr,0,nullptr,empty) == Status::Ok);
    const auto empty_result = e.frustum_cull_batch(f,nullptr,0,nullptr,empty,{1});
    CHECK(empty_result == Status::Ok || empty_result == Status::Timeout);
    CHECK(e.frustum_cull_batch(f,boxes.data(),n,visible.data(),w,{1}) == Status::Timeout);
    CHECK(e.frustum_cull_batch(f,boxes.data(),SIZE_MAX/25+1,visible.data(),w)
          == Status::InvalidArgument);
    CHECK(e.transform_points_batch(t.data(),points.data(),SIZE_MAX/24+1,points.data(),w)
          == Status::InvalidArgument);
    Executor small({1,1,24,true});
    CHECK(small.transform_points_batch(t.data(),points.data(),1,points.data(),w) == Status::Ok);
    CHECK(small.frustum_cull_batch(f,boxes.data(),1,visible.data(),w) == Status::ResourceExceeded);
    boxes[0] = 20;
    CHECK(small.frustum_cull_batch(f,boxes.data(),1,visible.data(),empty,{1},{&flag})
          == Status::InvalidArgument);
}

void optimized_paths(Executor& e) {
    Workspace w(512), short_ws(24);
    Vec a(9*1031), x(1031), y(9);
    Ref ref(9);
    for (size_t j = 0; j < x.size(); ++j) {
        x[j] = std::cos(j*.25);
        for (size_t i = 0; i < y.size(); ++i) {
            float& value = a[i*x.size()+j];
            value = std::sin(j*.7+i);
            ref[i] += (long double)value*x[j];
        }
    }
    auto A = dense(a.data(),{9,1031}), X = dense(x.data(),{1031}), Y = dense(y.data(),{9});
    CHECK(e.gemv_f32(A,X,Y,w) == Status::Ok);
    near(y,ref);
    // An inline multi-block call still reserves all its task descriptors.
    A.shape[1] = X.shape[0] = 7;
    if (sizeof(void*) == 8) CHECK(e.gemv_f32(A,X,Y,short_ws) == Status::ResourceExceeded);
    CHECK(short_ws.used() == 0);

    float m[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float p[] = {0,INFINITY,2};
    CHECK(e.transform_points_batch(m,p,1,p,w) == Status::NumericalError);
    float planes[6][4] = {{-1,2,-3,1},{2,-1,1,1},{-2,-1,3,0}};
    for (size_t i = 0; i < 200; ++i) {
        float box[6];
        for (int d = 0; d < 3; ++d) {
            box[d] = a[3*i+d];
            box[d+3] = box[d]+.4f;
        }
        bool hit = true;
        for (auto& f : planes) {
            bool any = false;
            for (int k = 0; k < 8; ++k) {
                double dist = f[3];
                for (int d = 0; d < 3; ++d)
                    dist += double(f[d])*box[d+((k>>d)&1)*3];
                any |= dist >= 0;
            }
            hit &= any;
        }
        uint8_t visible = 0;
        CHECK(e.frustum_cull_batch(planes,box,1,&visible,w) == Status::Ok);
        CHECK(visible == hit);
    }
}

void panels_and_tails(Executor& e, bool strict) {
    constexpr int m = 68, k = 131, n = 48;
    Workspace tight(512), roomy(1<<18);
    CHECK(roomy.alloc(3,1));
    Vec a(m*k), b(k*n), ref(m*n), out(m*n);
    for (int i=0; i<m*k; ++i) a[i] = std::sin(.12*i);
    for (int i=0; i<n*k; ++i) b[i] = std::cos(.33*i);
    for (bool ta : {false,true}) for (bool tb : {false,true}) {
        auto A = ta ? dense(a.data(),{k,m}) : dense(a.data(),{m,k});
        auto B = tb ? dense(b.data(),{n,k}) : dense(b.data(),{k,n});
        auto R = dense(ref.data(),{m,n}), C = dense(out.data(),{m,n});
        for (int i=0; i<m*n; ++i) ref[i] = out[i] = std::sin(.7*i);
        CHECK(e.gemm_f32(A,B,R,1.25f,-.375f,ta,tb,tight) == Status::Ok);
        CHECK(e.gemm_f32(A,B,C,1.25f,-.375f,ta,tb,roomy) == Status::Ok);
        CHECK(!std::memcmp(ref.data(),out.data(),out.size()*sizeof(float)));
        for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
            long double sum = 0;
            for (int z=0; z<k; ++z)
                sum += (long double)a[ta ? z*m+i : i*k+z] * b[tb ? j*k+z : z*n+j];
            const auto expected = 1.25L*sum - .375L*float(std::sin(.7*(i*n+j)));
            CHECK(std::abs(out[i*n+j]-expected) <= 1e-5L*std::max(1.L,std::abs(expected)));
        }
        CHECK(roomy.used() == 3 && tight.used() == 0);
    }
    constexpr int width = 1027;
    Vec x(width+1), y(width), g(width,1), b0(width,0);
    for (int i=0; i<width; ++i) x[1+i] = i-513;
    auto X = dense(x.data()+1,{width}), Y = dense(y.data(),{width});
    auto G = dense(g.data(),{width}), B = dense(b0.data(),{width});
    CHECK(e.layernorm_f32(X,G,B,Y,1e-5f,roomy) == Status::Ok);
    const double sd = std::sqrt((width*width-1)/12.0+1e-5);
    for (int i=0; i<width; ++i) CHECK(std::abs(y[i]-(i-513)/sd)<1e-6);
    CHECK(e.softmax_f32(X,Y,0,roomy) == Status::Ok);
    CHECK(std::abs(y.back()-(1-std::exp(-1.))) < 1e-6);
    x[17] = -INFINITY;
    CHECK(e.softmax_f32(X,Y,0,roomy) ==
          (strict ? Status::NumericalError : Status::Ok));

    float f[6][4] = {{-1,2,-3,1},{2,-1,1,1},{-2,-1,3,0}};
    Vec boxes(6*259);
    uint8_t mask[259];
    for (int i=0; i<259; ++i) for (int j=0; j<3; ++j) {
        boxes[6*i+j] = a[3*i+j];
        boxes[6*i+3+j] = a[3*i+j]+.4f;
    }
    CHECK(e.frustum_cull_batch(f,boxes.data(),259,mask,roomy) == Status::Ok);
    for (int i=0; i<259; ++i) {
        uint8_t single;
        CHECK(e.frustum_cull_batch(f,boxes.data()+6*i,1,&single,tight)==Status::Ok);
        CHECK(single == mask[i]);
    }
    Vec xyz(3*260,1);
    float mat[16] = {1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1};
    xyz[3*255+1] = NAN;
    CHECK(e.transform_points_batch(mat,xyz.data(),260,xyz.data(),roomy)==Status::NumericalError);
    CHECK(roomy.used() == 3);
}

// Compare the guarded lane reduction with the original binary64 left fold,
// including half-way ties and cancellation that forces an ordered retry.
void dense_products(Executor& e) {
    Workspace w(1<<18);
    constexpr int m = 772, k = 1032;
    Vec a(m*k), col((m+3)*k, NAN), x(k), y(m), expected(m);
    for (int j=0; j<k; ++j) x[j] = j<8 ? 1.f : float(std::cos(.174*j));
    for (int i=0; i<m; ++i) {
        float* row = a.data()+i*k;
        if (i < 4) {
            row[0] = 0x1p70f; row[1] = 1; row[2] = -0x1p70f; row[3] = -2;
        } else if (i < 8) {
            row[0] = 1; row[1] = 0x1p-24f; row[2] = (i-6)*0x1p-49f;
        } else {
            for (int j=0; j<k; ++j) row[j] = float(std::sin(.17*i+.39*j));
        }
        double sum = 0;
        for (int j=0; j<k; ++j) {
            sum += double(row[j])*x[j];
            col[j*(m+3)+i] = row[j];
        }
        expected[i] = static_cast<float>(sum);
    }
    auto A = dense(a.data(),{m,k}), X = dense(x.data(),{k}), Y = dense(y.data(),{m});
    CHECK(e.gemv_f32(A,X,Y,w)==Status::Ok && y==expected);
    TensorView T{col.data(),DType::F32,2,{m,k},{1,m+3}};
    CHECK(e.gemv_f32(T,X,Y,w)==Status::Ok && y==expected);
    auto B = dense(x.data(),{k,1}), C = dense(y.data(),{m,1});
    std::fill(y.begin(),y.end(),NAN);
    CHECK(e.gemm_f32(A,B,C,1,-0.f,false,false,w)==Status::Ok && y==expected);
    C = dense(y.data(),{1,m});
    CHECK(e.gemm_f32(B,A,C,1,0,true,true,w)==Status::Ok && y==expected);
    a[16*k+3] = INFINITY;
    CHECK(e.gemv_f32(A,X,Y,w)==Status::NumericalError);
    CHECK(w.used()==0);

    // Force a partial final panel on all three axes.
    Vec right(k*19), dst(35*19);
    for (size_t i=0;i<right.size();++i) right[i]=std::cos(i*.35);
    A = dense(a.data()+17*k,{35,k});
    B = dense(right.data(),{k,19});
    C = dense(dst.data(),{35,19});
    CHECK(e.gemm_f32(A,B,C,.75f,0,false,false,w)==Status::Ok);
    for (int i=0; i<35; ++i) for (int j=0; j<19; ++j) {
        double sum=0;
        for (int z=0; z<k; ++z) sum+=double(a[(i+17)*k+z])*right[z*19+j];
        CHECK(dst[i*19+j]==static_cast<float>(.75*sum));
    }
}

void blocked_products(Executor& e) {
    // 跨越两个 K 面板，行、列和微内核均有尾块。比较原序、低内存和打包路径。
    constexpr int m=71, k=135, n=73;
    Workspace large(1<<20), small(128);
    CHECK(large.alloc(13,1));
    Vec a(m*k), b(k*n), c(m*n), ref(m*n);
    for (int i=0; i<m*k; ++i) a[i]=std::sin(.13*i);
    for (int i=0; i<k*n; ++i) b[i]=std::cos(.19*i);
    for (bool ta : {false,true}) for (bool tb : {false,true}) {
        auto A=ta ? dense(a.data(),{k,m}) : dense(a.data(),{m,k});
        auto B=tb ? dense(b.data(),{n,k}) : dense(b.data(),{k,n});
        auto C=dense(c.data(),{m,n});
        for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
            double sum=0;
            for (int z=0; z<k; ++z)
                sum+=double(a[ta ? z*m+i : i*k+z])*b[tb ? j*k+z : z*n+j];
            ref[i*n+j]=float(.75*sum-.5*double(a[i*n+j]));
        }
        for (auto* ws : {&large,&small}) {
            std::copy_n(a.begin(),c.size(),c.begin());
            CHECK(e.gemm_f32(A,B,C,.75f,-.5f,ta,tb,*ws)==Status::Ok);
            CHECK(!std::memcmp(ref.data(),c.data(),c.size()*sizeof(float)));
        }
    }
    auto A=dense(a.data(),{m,k}), B=dense(b.data(),{k,n}), C=dense(c.data(),{m,n});
    std::fill(c.begin(),c.end(),NAN);
    CHECK(e.gemm_f32(A,B,C,1,-0.f,false,false,large)==Status::Ok);
    // 两个输入的行列都不连续，未使用的位置保持 NaN。
    Vec left(2*m*k-1,NAN), right(3*k*n-2,NAN);
    for (int i=0; i<m*k; ++i) left[2*i]=a[i];
    for (int i=0; i<k*n; ++i) right[3*i]=b[i];
    TensorView L{left.data(),DType::F32,2,{m,k},{2*k,2}};
    TensorView R{right.data(),DType::F32,2,{k,n},{3*n,3}};
    auto D=dense(ref.data(),{m,n});
    CHECK(e.gemm_f32(L,R,D,1,0,false,false,large)==Status::Ok);
    CHECK(!std::memcmp(ref.data(),c.data(),c.size()*sizeof(float)));
    b.back()=INFINITY;
    CHECK(e.gemm_f32(A,B,C,0,0,false,false,large)==Status::NumericalError);
    CHECK(large.used()==13 && small.used()==0);
}

void multi_vectors(Executor& e) {
    Workspace large(1<<20), tight(128), empty(0);
    CHECK(large.alloc(7,1));
    std::atomic<bool> cancelled{true};
    for (int n : {2,3,4,5,7,8,9,15,16,17,31,32,47,48,63,64,65,129}) {
        const int m=257+n%8, k=128+n%4, pitch=k+5;
        Vec a(m*pitch,NAN), b(2*n*k,NAN), y(m*n), ref(m*n);
        for (int i=0; i<m; ++i)
            for (int z=0; z<k; ++z) a[i*pitch+z]=std::sin(i+.113*z);
        a[0]=0x1p80f; a[1]=1; a[2]=-a[0];
        for (int j=0; j<n; ++j)
            for (int z=0; z<k; ++z) b[2*(j*k+z)]=z<3 ? 1.f : float(std::cos(j+.27*z));
        TensorView A{a.data(),DType::F32,2,{m,k},{pitch,1}};
        TensorView B{b.data(),DType::F32,2,{n,k},{2*k,2}};
        auto C=dense(y.data(),{m,n});
        for (auto* ws : {&large,&tight}) {
            // 同一地址的输入可在调用之间修改。
            b[0]=-b[0];
            a[2]=-a[0]*b[0];
            for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
                double sum=0;
                for (int z=0; z<k; ++z) sum+=double(a[i*pitch+z])*b[2*(j*k+z)];
                y[i*n+j]=float(i-j);
                ref[i*n+j]=float(.75*sum-.25*y[i*n+j]);
            }
            CHECK(e.gemm_f32(A,B,C,.75f,-.25f,false,true,*ws)==Status::Ok);
            CHECK(!std::memcmp(y.data(),ref.data(),y.size()*sizeof(float)));
        }
        CHECK(e.gemm_f32(A,B,C,1,0,false,true,large,{},{&cancelled})==Status::Cancelled);
        CHECK(e.gemm_f32(A,B,C,1,0,false,true,empty,{},{&cancelled})==Status::ResourceExceeded);
        CHECK(e.gemm_f32(A,B,C,1,0,false,true,large,{1})==Status::Timeout);
        y.back()=NAN;
        CHECK(e.gemm_f32(A,B,C,1,1,false,true,large)==Status::NumericalError);
        CHECK(e.gemm_f32(A,B,C,1,-0.f,false,true,large)==Status::Ok);
        b[b.size()-2]=INFINITY;
        CHECK(e.gemm_f32(A,B,C,0,0,false,true,large)==Status::NumericalError);
        CHECK(large.used()==7 && tight.used()==0);
    }
}

void compact_products(Executor& e) {
    Workspace tight(128);
    CHECK(tight.alloc(9,1));
    std::atomic<bool> cancel{true};
    for (int tail=0; tail<16; ++tail) {
        const int n=16+tail, m=16+tail%8, k=31+tail*3;
        const int stride=n+3;
        Vec a(k*m), b(k*stride,NAN), y(m*n), ref(m*n);
        for (int i=0; i<k*m; ++i) a[i]=std::cos(.071*i);
        for (int z=0; z<k; ++z)
            for (int j=0; j<n; ++j) b[z*stride+j]=std::sin(.17*z+.29*j);
        auto A=dense(a.data(),{k,m}), C=dense(y.data(),{m,n});
        TensorView B{b.data(),DType::F32,2,{k,n},{stride,1}};
        for (int i=0; i<m; ++i) for (int j=0; j<n; ++j) {
            double sum=0;
            for (int z=0; z<k; ++z) sum+=double(a[z*m+i])*b[z*stride+j];
            ref[i*n+j]=float(.75*sum-.5);
        }
        std::fill(y.begin(),y.end(),1.f);
        CHECK(e.gemm_f32(A,B,C,.75f,-.5f,true,false,tight)==Status::Ok);
        CHECK(!std::memcmp(ref.data(),y.data(),y.size()*sizeof(float)));
        CHECK(e.gemm_f32(A,B,C,1,0,true,false,tight,{},{&cancel})==Status::Cancelled);
        b[(k-1)*stride+n-1]=INFINITY;
        CHECK(e.gemm_f32(A,B,C,0,0,true,false,tight)==Status::NumericalError);
        CHECK(tight.used()==9);
    }
}

void row_tails(Executor& e) {
    Workspace large(1<<20), small(128);
    CHECK(large.alloc(5,1));
    // 检查预取距离两侧和分组求和的长度边界，行间留出不可参与计算的元素。
    for (int k : {63,64,127,128,129,65536,65537}) {
        constexpr int m=9;
        int pitch=k+7;
        Vec a((m-1)*pitch+k,NAN), x(k), y(m), ref(m);
        for (int j=0; j<k; ++j) x[j]=float(std::cos(j*.37));
        for (int i=0; i<m; ++i) {
            double sum=0;
            for (int j=0; j<k; ++j) {
                a[i*pitch+j]=float(std::sin(.29*i+.19*j));
                sum+=double(a[i*pitch+j])*x[j];
            }
            ref[i]=float(sum);
        }
        TensorView A{a.data(),DType::F32,2,{m,k},{pitch,1}};
        auto X=dense(x.data(),{k}), Y=dense(y.data(),{m});
        CHECK(e.gemv_f32(A,X,Y,large)==Status::Ok);
        CHECK(!std::memcmp(ref.data(),y.data(),m*sizeof(float)));
    }
    for (int tail=0; tail<16; ++tail) {
        const int m=36+tail%4, k=1024+tail;
        Vec a(m*k), x(2*k-1,NAN), y(m), ref(m);
        for (int j=0; j<k; ++j) x[2*j]=j<8 || j==k-1 ? 1.f : float(std::cos(j*.75));
        for (int i=0; i<m; ++i) {
            float* p=a.data()+i*k;
            if (i==0) {
                p[0]=0x1p80f; p[1]=1; p[2]=-p[0]; p[k-1]=-2;
            } else if (i<5) {
                p[0]=1; p[1]=0x1p-24f; p[k-1]=(i-3)*0x1p-49f;
            } else if (i==5) {
                p[k-1]=-0x1p-149f;
            } else if (i>6) {
                for (int j=0; j<k; ++j) p[j]=std::sin(.37*i+.29*j);
            }
            double sum=0;
            for (int j=0; j<k; ++j) sum+=double(p[j])*x[2*j];
            ref[i]=float(sum);
        }
        auto A=dense(a.data(),{m,k}), X=dense(x.data(),{k}), Y=dense(y.data(),{m});
        X.stride[0]=2;
        for (auto* ws : {&small,&large}) {
            CHECK(e.gemv_f32(A,X,Y,*ws)==Status::Ok);
            CHECK(!std::memcmp(ref.data(),y.data(),m*sizeof(float)));
            TensorView V{x.data(),DType::F32,2,{k,1},{2,1}};
            auto R=dense(y.data(),{1,m});
            CHECK(e.gemm_f32(V,A,R,1,0,true,true,*ws)==Status::Ok);
            CHECK(!std::memcmp(ref.data(),y.data(),m*sizeof(float)));
        }
        x.back()=NAN;
        CHECK(e.gemv_f32(A,X,Y,large)==Status::NumericalError);
        x.back()=1;
        for (int j=0; j<k; ++j) x[j]=x[2*j];
        auto B=dense(x.data(),{k,1}), C=dense(y.data(),{m,1});
        CHECK(e.gemm_f32(A,B,C,1,0,false,false,large)==Status::Ok);
        CHECK(!std::memcmp(ref.data(),y.data(),m*sizeof(float)));
        a.back()=INFINITY;
        X.stride[0]=1;
        CHECK(e.gemv_f32(A,X,Y,large)==Status::NumericalError);
        CHECK(large.used()==5 && small.used()==0);
    }
}

void dense_softmax(Executor& e, bool strict) {
    Workspace w(4096);
    constexpr int m=257, n=192;
    Vec x(m*n), y(m*n), repeat(m*n);
    for (int i=0; i<m*n; ++i) {
        const double boundary = (i%151+.5)*std::log(2.);
        x[i] = float(-boundary + 1e-6*std::sin(i*.21));
    }
    x[0]=FLT_MAX; x[1]=-FLT_MAX; x[n]=-104.f;
    auto X=dense(x.data(),{m,n}), Y=dense(y.data(),{m,n});
    auto R=dense(repeat.data(),{m,n});
    for (int axis : {0,1}) {
        CHECK(e.softmax_f32(X,Y,axis,w)==Status::Ok);
        CHECK(e.softmax_f32(X,R,axis,w)==Status::Ok);
        CHECK(std::memcmp(y.data(),repeat.data(),y.size()*sizeof(float))==0);
        const int count=axis ? n : m, step=axis ? 1 : n;
        for (int s=0; s<(axis ? m : n); ++s) {
            int first=axis ? s*n : s;
            long double top=x[first], sum=0;
            for (int j=0;j<count;++j) top=std::max(top,(long double)x[first+j*step]);
            for (int j=0;j<count;++j) sum+=std::exp(x[first+j*step]-top);
            for (int j=0;j<count;++j) {
                const int pos=first+j*step;
                const long double ref=std::exp(x[pos]-top)/sum;
                CHECK(std::abs(y[pos]-ref)<=2e-7L*ref+2e-45L);
            }
        }
    }
    for (int axis : {0,1}) {
        x[3]=-INFINITY;
        CHECK(e.softmax_f32(X,Y,axis,w)==(strict ? Status::NumericalError : Status::Ok));
        x[3]=NAN;
        CHECK(e.softmax_f32(X,Y,axis,w)==Status::NumericalError);
    }
}

void modes(bool strict) {
    Executor e({3,1,1<<24,strict});
    Workspace w(512);
    float x[] = {0,-INFINITY}, y[2]{};
    auto X = dense(x,{2}), Y = dense(y,{2});
    const auto expected = strict ? Status::NumericalError : Status::Ok;
    CHECK(e.softmax_f32(X,Y,0,w) == expected);
    if (!strict) CHECK(y[0] == 1 && y[1] == 0);
    x[1] = NAN;
    CHECK(e.softmax_f32(X,Y,0,w) == Status::NumericalError);
    x[0] = x[1] = FLT_MAX;
    auto A = dense(x,{1,2}), Z = dense(y,{1});
    CHECK(e.gemv_f32(A,X,Z,w) == Status::NumericalError);
    float m[16]{}, planes[6][4]{};
    m[15] = planes[5][3] = NAN;
    CHECK(e.transform_points_batch(m,nullptr,0,nullptr,w) == expected);
    CHECK(e.frustum_cull_batch(planes,nullptr,0,nullptr,w) == expected);
    CHECK(e.mat4_inverse(m,m) == Status::NumericalError);
    CHECK(w.used() == 0);
    dense_products(e);
    blocked_products(e);
    multi_vectors(e);
    compact_products(e);
    row_tails(e);
    dense_softmax(e,strict);
    panels_and_tails(e,strict);
    optimized_paths(e);
    products(e);
    reductions(e);
    render(e);
}

// Two workers and one queue slot cannot absorb four blocked first ranges.
// Ignore the last range, which always belongs to the submitting thread.
void saturated_queue() {
    detail::Pool pool({2,1,4096,true});
    std::atomic<bool> worker{false}, caller{false}, cancel{false};
    std::array<std::thread,4> submitters;
    for (auto& t : submitters) {
        t = std::thread([&] {
            const auto self = std::this_thread::get_id();
            Workspace w(128);
            std::atomic<bool> running{false};
            {
                detail::Call job(pool,w,{}, {&cancel});
                auto result = job.run(2,[&](size_t block) {
                    if (block == 1) {
                        // Hold the submitting thread until at least one worker
                        // has dequeued a range, before any reclaim can occur.
                        while (!worker.load()) std::this_thread::yield();
                        return true;
                    }
                    running.store(true);
                    if (self == std::this_thread::get_id()) caller.store(true);
                    else worker.store(true);
                    while (!job.stop()) std::this_thread::yield();
                    running.store(false);
                    return true;
                });
                CHECK(result == Status::Cancelled);
                CHECK(!running.load());
            }
            CHECK(w.used() == 0);
        });
    }
    while (!worker.load() || !caller.load()) std::this_thread::yield();
    cancel.store(true);
    for (auto& t : submitters) t.join();
}

void concurrency() {
    Executor e({4,1,64u<<20,false});
    std::vector<std::thread> callers;
    for (int id = 0; id < 8; ++id) {
        callers.emplace_back([&, id] {
            Workspace w(512);
            Vec a(64*65, id+1), x(65,2), y(64);
            auto A = dense(a.data(),{64,65}), X = dense(x.data(),{65}), Y = dense(y.data(),{64});
            for (int i = 0; i < 100; ++i) {
                const bool expire = i%5 == 0;
                CHECK(e.gemv_f32(A,X,Y,w,{expire ? 1u : 0u}) ==
                      (expire ? Status::Timeout : Status::Ok));
                if (!expire) for (float v : y) CHECK(v == 130*(id+1));
                CHECK(w.used() == 0);
            }
        });
    }
    for (auto& t : callers) t.join();

    // Release the workspace and output immediately on an interrupted GEMM.
    for (bool cancel : {false,true}) {
        Workspace w(cancel ? (1<<20) : 256);
        Vec a(1024*1024,1), y(a.size());
        auto A = dense(a.data(),{1024,1024}), Y = dense(y.data(),{1024,1024});
        std::atomic<bool> flag{false};
        std::thread trigger([&] {
            if (cancel) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                flag.store(true);
            }
        });
        auto status = e.gemm_f32(A,A,Y,1,0,false,false,w,{cancel ? 0u : 2000000u},{&flag});
        CHECK(status == (cancel ? Status::Cancelled : Status::Timeout));
        CHECK(w.used() == 0);
        std::fill(y.begin(),y.end(),-1);
        trigger.join();
    }
}

int main() {
    workspace_and_validation();
    modes(true);
    modes(false);
    saturated_queue();
    concurrency();
    std::puts("C++17: validation, numerics, rendering and concurrency passed");
}
