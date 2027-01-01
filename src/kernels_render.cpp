#include "internal.hpp"
#include "simd.hpp"

namespace rxn {
namespace {
using namespace detail;

bool finite_planes(const float planes[6][4]) {
    for (size_t i = 0; i < 6; ++i)
        if (!finite_array(planes[i], 4)) return false;
    return true;
}

// Pivot columns to the left are never read again. Keeping K constant
// also exposes the remaining contiguous operations to the compiler.
template<size_t K>
bool eliminate(double (&u)[4][8], double (&scale)[4], size_t dim) {
    constexpr double tol = 64 * std::numeric_limits<float>::epsilon() * 4;
    size_t pivot = K;
    double best = 0;
    for (size_t i = K; i < dim; ++i) {
        const double ratio = std::abs(u[i][K]) / scale[i];
        if (ratio > best) {
            best = ratio;
            pivot = i;
        }
    }
    if (best <= tol) return false;
    if (pivot != K) {
        std::swap(u[K], u[pivot]);
        std::swap(scale[K], scale[pivot]);
    }
    const double divisor = u[K][K];
    for (size_t j = K+1; j < 8; ++j) u[K][j] /= divisor;
    for (size_t i = 0; i < dim; ++i) {
        if (i == K) continue;
        const double factor = u[i][K];
        for (size_t j = K+1; j < 8; ++j) u[i][j] -= factor * u[K][j];
    }
    return true;
}

struct Plane {
    double a, b, c, d;
    int x, y, z;
};

#if RXN_HAS_AVX2
RXN_AVX2 inline __m256d transform4(const float* m, __m256d x, __m256d y, __m256d z) {
    auto v = _mm256_mul_pd(x, _mm256_set1_pd(m[0]));
    v = _mm256_add_pd(v, _mm256_mul_pd(y, _mm256_set1_pd(m[1])));
    v = _mm256_add_pd(v, _mm256_mul_pd(z, _mm256_set1_pd(m[2])));
    return _mm256_add_pd(v, _mm256_set1_pd(m[3]));
}

RXN_AVX2 bool points4(const float* m, const float* src, float* dst, size_t count) {
    for (size_t i = 0; i < count; i += 4) {
        const auto* p = src + 3*i;
        // All loads stay inside the current 12 floats, including in-place tails.
        auto a = _mm_loadu_ps(p);
        auto b = _mm_loadu_ps(p+3);
        auto c = _mm_loadu_ps(p+6);
        auto d = _mm_loadu_ps(p+8);
        d = _mm_shuffle_ps(d,d,_MM_SHUFFLE(3,3,2,1));
        _MM_TRANSPOSE4_PS(a,b,c,d);
        const auto x = _mm256_cvtps_pd(a), y = _mm256_cvtps_pd(b), z = _mm256_cvtps_pd(c);
        const auto u = transform4(m,x,y,z);
        const auto v = transform4(m+4,x,y,z);
        const auto w = transform4(m+8,x,y,z);
        if (!simd::in_range(u) || !simd::in_range(v) || !simd::in_range(w)) return false;
        a = _mm256_cvtpd_ps(u);
        b = _mm256_cvtpd_ps(v);
        c = _mm256_cvtpd_ps(w);
        d = _mm_setzero_ps();
        _MM_TRANSPOSE4_PS(a,b,c,d);
        auto* out = dst + 3*i;
        _mm_storeu_ps(out,a);
        _mm_storeu_ps(out+3,b);
        _mm_storeu_ps(out+6,c);
        const auto last = _mm_shuffle_ps(d,d,_MM_SHUFFLE(2,1,0,0));
        _mm_storeu_ps(out+8,_mm_blend_ps(last,_mm_shuffle_ps(c,c,0xaa),1));
    }
    return true;
}

RXN_AVX2 void boxes4(const Plane* planes, const float* src, std::uint8_t* dst, size_t count) {
    for (size_t i = 0; i < count; i += 4) {
        const auto* p = src+6*i;
        auto a = _mm_loadu_ps(p);
        auto b = _mm_loadu_ps(p+6);
        auto c = _mm_loadu_ps(p+12);
        auto d = _mm_loadu_ps(p+18);
        _MM_TRANSPOSE4_PS(a,b,c,d);
        auto e = _mm_loadu_ps(p+2);
        auto f = _mm_loadu_ps(p+8);
        auto g = _mm_loadu_ps(p+14);
        auto h = _mm_loadu_ps(p+20);
        _MM_TRANSPOSE4_PS(e,f,g,h);
        const __m256d coords[] = {_mm256_cvtps_pd(a), _mm256_cvtps_pd(b),
                                  _mm256_cvtps_pd(c), _mm256_cvtps_pd(d),
                                  _mm256_cvtps_pd(g), _mm256_cvtps_pd(h)};
        auto mask = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        for (size_t j = 0; j < 6; ++j) {
            const auto& q = planes[j];
            auto dist = _mm256_mul_pd(coords[q.x],_mm256_set1_pd(q.a));
            dist = _mm256_add_pd(dist,_mm256_mul_pd(coords[q.y],_mm256_set1_pd(q.b)));
            dist = _mm256_add_pd(dist,_mm256_mul_pd(coords[q.z],_mm256_set1_pd(q.c)));
            dist = _mm256_add_pd(dist,_mm256_set1_pd(q.d));
            mask = _mm256_and_pd(mask,_mm256_cmp_pd(dist,_mm256_setzero_pd(),_CMP_GE_OQ));
        }
        const unsigned flags = _mm256_movemask_pd(mask);
        for (unsigned j = 0; j < 4; ++j) dst[i+j] = (flags>>j)&1;
    }
}
#endif

constexpr size_t batch = 256;
} // namespace

Status Executor::mat4_mul(const float a[16], const float b[16], float out[16]) {
    if (!a || !b || !out) return Status::InvalidArgument;
    if (pool_->cfg.strict_fp && (!finite_array(a, 16) || !finite_array(b, 16)))
        return Status::NumericalError;
    float result[16];
    for (size_t i = 0; i < 4; ++i) {
        double row[4] = {};
        for (size_t k = 0; k < 4; ++k)
            for (size_t j = 0; j < 4; ++j)
                row[j] += double(a[4*i+k]) * b[4*k+j];
        for (size_t j = 0; j < 4; ++j)
            if (!store(result[4*i+j], row[j])) return Status::NumericalError;
    }
    std::copy_n(result, 16, out);
    return Status::Ok;
}

Status Executor::mat4_inverse(const float a[16], float out[16]) {
    if (!a || !out) return Status::InvalidArgument;
    double u[4][8] = {}, scale[4] = {};
    const bool affine = a[12] == 0 && a[13] == 0 && a[14] == 0 && a[15] == 1;
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            const double v = a[4 * i + j];
            // Even in fast mode a nonfinite matrix cannot be called singular.
            if (!std::isfinite(v)) return Status::NumericalError;
            u[i][j] = v;
            // For [R t; 0 1] the pivots of R are independent of translation.
            if (!affine || i == 3 || j != 3)
                scale[i] = std::max(scale[i], std::abs(v));
        }
        u[i][4 + i] = 1;
    }
    for (double s : scale)
        if (s == 0) return Status::Singular;

    const size_t dim = affine ? 3 : 4;
    if (!eliminate<0>(u, scale, dim) || !eliminate<1>(u, scale, dim) ||
        !eliminate<2>(u, scale, dim)) return Status::Singular;
    if (affine) {
        // The fourth row is already a unit pivot.
        for (size_t i = 0; i < 3; ++i) u[i][7] -= u[i][3];
    } else if (!eliminate<3>(u, scale, 4)) {
        return Status::Singular;
    }
    float result[16];
    for (size_t i = 0; i < 16; ++i)
        if (!store(result[i], u[i / 4][4 + i % 4])) return Status::NumericalError;
    std::copy_n(result, 16, out);
    return Status::Ok;
}

Status Executor::transform_points_batch(const float m[16], const float* in_xyz,
                                        size_t count, float* out_xyz, Workspace& ws,
                                        Budget budget, CancelToken cancel) {
    Call call(*pool_, ws, budget, cancel);
    constexpr size_t bytes = 6 * sizeof(float);
    if (!m || (count && (!in_xyz || !out_xyz)) || count > SIZE_MAX / bytes)
        return Status::InvalidArgument;
    if (count * bytes > pool_->cfg.max_tensor_bytes) return Status::ResourceExceeded;
    auto check = [&] { return !call.strict() || finite_array(m, 16); };
    if (!count) return call.finish(check());
    return call.run(ceil_div(count, batch), [&](size_t block) {
        const size_t end = std::min(count, (block + 1) * batch);
        size_t i = batch * block;
#if RXN_HAS_AVX2
        if (count >= 64 && simd::available()) {
            const size_t bulk = (end-i)/4*4;
            if (!points4(m, in_xyz+3*i, out_xyz+3*i, bulk)) return false;
            i += bulk;
        }
#endif
        for (; i < end; ++i) {
            const float* p = in_xyz + 3 * i;
            const double x = p[0], y = p[1], z = p[2];
            // Each input participates in every output, including when
            // a coefficient is zero. Nonfinite coordinates cannot disappear.
            const double tx = x*m[0] + y*m[1] + z*m[2] + m[3];
            const double ty = x*m[4] + y*m[5] + z*m[6] + m[7];
            const double tz = x*m[8] + y*m[9] + z*m[10] + m[11];
            auto* out = out_xyz + 3*i;
            if (!store(out[0], tx) || !store(out[1], ty) || !store(out[2], tz))
                return false;
        }
        return true;
    }, check, count <= 1024);
}

Status Executor::frustum_cull_batch(const float frustum[6][4], const float* aabb6,
                                    size_t count, std::uint8_t* visible,
                                    Workspace& ws, Budget budget, CancelToken cancel) {
    Call call(*pool_, ws, budget, cancel);
    constexpr size_t bytes = 6 * sizeof(float) + sizeof(std::uint8_t);
    if (!frustum || (count && (!aabb6 || !visible)) || count > SIZE_MAX / bytes)
        return Status::InvalidArgument;
    // Inverted boxes outrank even insufficient memory and pre-cancellation.
    for (size_t i = 0; i < count; ++i) {
        const auto* b = aabb6 + 6 * i;
        if (b[0] > b[3] || b[1] > b[4] || b[2] > b[5])
            return Status::InvalidArgument;
    }
    if (count * bytes > pool_->cfg.max_tensor_bytes) return Status::ResourceExceeded;
    auto check = [&] { return !call.strict() || finite_planes(frustum); };
    if (!count) return call.finish(check());
    Plane planes[6];
    for (size_t j = 0; j < 6; ++j) {
        const auto* f = frustum[j];
        planes[j] = {f[0], f[1], f[2], f[3], f[0]>=0 ? 3 : 0,
                     f[1]>=0 ? 4 : 1, f[2]>=0 ? 5 : 2};
    }
    return call.run(ceil_div(count, batch), [&](size_t block) {
        const size_t end = std::min(count, (block + 1) * batch);
        size_t i = batch * block;
#if RXN_HAS_AVX2
        if (count >= 64 && simd::available()) {
            const size_t bulk = (end-i)/4*4;
            if (call.strict() && !simd::finite(aabb6+6*i, 6*bulk)) return false;
            boxes4(planes, aabb6+6*i, visible+i, bulk);
            i += bulk;
        }
#endif
        for (; i < end; ++i) {
            const float* b = aabb6 + 6 * i;
            if (call.strict() && !finite_array(b, 6)) return false;
            bool inside = true;
            for (const auto& f : planes) {
                if (!(f.a*b[f.x] + f.b*b[f.y] + f.c*b[f.z] + f.d >= 0)) {
                    inside = false;
                    break;
                }
            }
            visible[i] = static_cast<std::uint8_t>(inside);
        }
        return true;
    }, check, count <= 1024);
}
} // namespace rxn
