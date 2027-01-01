#pragma once

#include "simd.hpp"
#if RXN_HAS_AVX2
#include <new>

namespace rxn::detail::simd {

#define RXN_FMA __attribute__((target("avx2,fma")))
inline bool has_fma() { return available() && __builtin_cpu_supports("fma"); }

// A product of two finite binary32 values is exact in binary64.
// Fusing its addition preserves the K-ordered binary64 result.
struct Tile {
    __m256d lo[4], hi[4];

    template<size_t N>
    RXN_AVX2 inline void load(const double (*acc)[N], size_t j) {
        #pragma GCC unroll 4
        for (size_t u=0; u<4; ++u) {
            lo[u] = _mm256_loadu_pd(acc[u]+j);
            hi[u] = _mm256_loadu_pd(acc[u]+j+4);
        }
    }
    template<size_t N>
    RXN_AVX2 inline void save(double (*acc)[N], size_t j) const {
        #pragma GCC unroll 4
        for (size_t u=0; u<4; ++u) {
            _mm256_storeu_pd(acc[u]+j,lo[u]);
            _mm256_storeu_pd(acc[u]+j+4,hi[u]);
        }
    }
};

RXN_FMA inline void fmadd(__m256d& lo, __m256d& hi, double a,
                            __m256d b0, __m256d b1) {
    const auto a4 = _mm256_set1_pd(a);
    lo = _mm256_fmadd_pd(a4,b0,lo);
    hi = _mm256_fmadd_pd(a4,b1,hi);
}

RXN_FMA inline void mac_fma(const float* a, const float* b, size_t ar, size_t ak,
                         size_t bk, size_t depth, double (*acc)[16], size_t rows) {
    for (size_t i = 0; i < rows; i += 4) {
        for (size_t j = 0; j < 16; j += 8) {
            Tile c;
            c.load(acc+i,j);
            for (size_t z = 0; z < depth; ++z) {
                const auto* left = a + i*ar + z*ak;
                const auto* right = b + z*bk + j;
                const auto lo = load4(right), hi = load4(right+4);
                fmadd(c.lo[0],c.hi[0],left[0],lo,hi);
                fmadd(c.lo[1],c.hi[1],left[ar],lo,hi);
                fmadd(c.lo[2],c.hi[2],left[2*ar],lo,hi);
                fmadd(c.lo[3],c.hi[3],left[3*ar],lo,hi);
            }
            c.save(acc+i,j);
        }
    }
}

// 按微内核消耗的次序存放 K×4 和 K×8 连续条带。每块只做一次类型转换。
template<size_t M, size_t N, size_t K>
struct alignas(64) PackedBlock {
    static_assert(M%4 == 0 && N%8 == 0);
    static constexpr size_t height = M, width = N, depth = K;
    double left[4*depth], right[width*depth], acc[height][width];
};
using Block = PackedBlock<128,64,128>;
using SharedBlock = PackedBlock<256,64,128>;
using SmallBlock = PackedBlock<8,16,32>;

template<size_t W>
RXN_FMA inline void strips(const float* p, size_t step, size_t kstep,
                          size_t count, size_t depth, double* out) {
    for (size_t i = 0; i < count; i += W, out += W*depth) {
        const auto* src = p + i*step;
        size_t z = 0;
        if (i+W <= count && step == 1) {
            for (; z < depth; ++z)
                for (size_t j = 0; j < W; j += 4)
                    _mm256_store_pd(out+z*W+j,load4(src+z*kstep+j));
        } else if (i+W <= count && kstep == 1) {
            for (; z+4 <= depth; z += 4) {
                for (size_t j = 0; j < W; j += 4) {
                    const auto* q = src + j*step + z;
                    auto a = _mm_loadu_ps(q), b = _mm_loadu_ps(q+step);
                    auto c = _mm_loadu_ps(q+2*step), d = _mm_loadu_ps(q+3*step);
                    _MM_TRANSPOSE4_PS(a,b,c,d);
                    auto* dst = out+z*W+j;
                    _mm256_store_pd(dst,     _mm256_cvtps_pd(a));
                    _mm256_store_pd(dst+W,   _mm256_cvtps_pd(b));
                    _mm256_store_pd(dst+2*W, _mm256_cvtps_pd(c));
                    _mm256_store_pd(dst+3*W, _mm256_cvtps_pd(d));
                }
            }
        }
        for (; z < depth; ++z)
            for (size_t j = 0; j < W; ++j)
                out[z*W+j] = i+j < count ? src[z*kstep+j*step] : 0.;
    }
}

// 直接读取四行连续的 K 片段，在寄存器中转置，沿行做 SIMD。
template<size_t N>
RXN_FMA inline bool narrow(Call& call, const float* a, const float* b,
                           size_t ar, size_t bk, size_t bc, size_t rows, size_t k,
                           double (*acc)[4]) {
    size_t i = 0;
    for (; i+4 <= rows; i+=4) {
        __m256d sums[N]{};
        size_t z = 0;
        for (; z+4 <= k; z+=4) {
            if ((z&1023)==0 && call.stop()) return false;
            const auto* p = a+i*ar+z;
            auto v0 = _mm_loadu_ps(p), v1 = _mm_loadu_ps(p+ar);
            auto v2 = _mm_loadu_ps(p+2*ar), v3 = _mm_loadu_ps(p+3*ar);
            _MM_TRANSPOSE4_PS(v0,v1,v2,v3);
            const __m128 v[] = {v0,v1,v2,v3};
            #pragma GCC unroll 4
            for (size_t t=0; t<4; ++t) {
                const auto left = _mm256_cvtps_pd(v[t]);
                #pragma GCC unroll 4
                for (size_t j=0; j<N; ++j)
                    sums[j] = _mm256_fmadd_pd(left,_mm256_set1_pd(b[(z+t)*bk+j*bc]),sums[j]);
            }
        }
        for (size_t j=0; j<N; ++j)
            for (size_t t=0; t<4; ++t) acc[i+t][j] = sums[j][t];
        for (; z<k; ++z)
            for (size_t t=0; t<4; ++t)
                for (size_t j=0; j<N; ++j)
                    acc[i+t][j] += double(a[(i+t)*ar+z])*b[z*bk+j*bc];
    }
    for (; i<rows; ++i) {
        std::fill_n(acc[i],N,0.);
        for (size_t z=0; z<k; ++z) {
            if ((z&1023)==0 && call.stop()) return false;
            for (size_t j=0; j<N; ++j)
                acc[i][j] += double(a[i*ar+z])*b[z*bk+j*bc];
        }
    }
    return true;
}

template<class Storage>
RXN_FMA inline bool multiply(Call& call, Storage& block, const float* a, const float* b,
                             size_t ar, size_t ak, size_t bk, size_t bc,
                             size_t rows, size_t cols, size_t k) {
    for (size_t start = 0; start < k; start += Storage::depth) {
        if (call.stop()) return false;
        const auto depth = std::min(k-start,Storage::depth);
        strips<8>(b+start*bk,bc,bk,cols,depth,block.right);
        for (size_t i = 0; i < rows; i += 4) {
            if (call.stop()) return false;
            // A 只需保留当前四行，腾出的空间用来让更多行复用 B。
            strips<4>(a+i*ar+start*ak,ar,ak,std::min<size_t>(4,rows-i),depth,block.left);
            for (size_t j = 0; j < cols; j += 8) {
                Tile c{};
                if (start) c.load(block.acc+i,j);
                auto* x = block.left;
                auto* y = block.right+j*depth;
                #pragma GCC unroll 2
                for (size_t z = 0; z < depth; ++z, x += 4, y += 8) {
                    const auto lo = _mm256_load_pd(y), hi = _mm256_load_pd(y+4);
                    fmadd(c.lo[0],c.hi[0],x[0],lo,hi);
                    fmadd(c.lo[1],c.hi[1],x[1],lo,hi);
                    fmadd(c.lo[2],c.hi[2],x[2],lo,hi);
                    fmadd(c.lo[3],c.hi[3],x[3],lo,hi);
                }
                c.save(block.acc+i,j);
            }
        }
    }
    return true;
}

inline bool ordered_dot(Call& call, const float* row, const float* x, size_t k, float& dst) {
    double sum = 0;
    for (size_t start = 0; start < k; start+=1024) {
        if (call.stop()) return true;
        const auto end = std::min(k,start+1024);
        for (size_t j = start; j < end; ++j) sum += double(row[j])*x[j];
    }
    return store(dst,sum);
}

// 同时累积各行平方和，用 Cauchy-Schwarz 界判断重排是否会影响最终舍入。
RXN_FMA inline bool dot4(Call& call, const float* a, size_t pitch, const float* x, size_t k,
                         double x2, float* dst, bool next_group) {
    __m256d sums[4]{}, squares[4]{};
    const auto bulk = k-k%16;
    for (size_t start=0; start<bulk; start+=1024) {
        if (call.stop()) return true;
        const size_t end = std::min(bulk,start+1024);
        for (size_t j=start; j<end; j+=16) {
            constexpr size_t ahead = 128;
            // 接近行尾时预取本任务的下一组完整行，跳过行间填充。
            if (j+ahead < k || (next_group && ahead <= k)) {
                const auto* next = j+ahead < k ? a+j+ahead : a+4*pitch+(j+ahead-k);
                __builtin_prefetch(next,0,1);
                __builtin_prefetch(next+pitch,0,1);
                __builtin_prefetch(next+2*pitch,0,1);
                __builtin_prefetch(next+3*pitch,0,1);
            }
            #pragma GCC unroll 4
            for (size_t t=0; t<16; t+=4) {
                const auto v = load4(x+j+t);
                #pragma GCC unroll 4
                for (size_t i=0; i<4; ++i) {
                    const auto u = load4(a+i*pitch+j+t);
                    sums[i] = _mm256_fmadd_pd(u,v,sums[i]);
                    squares[i] = _mm256_fmadd_pd(u,u,squares[i]);
                }
            }
        }
    }
    for (size_t i = 0; i < 4; ++i) {
        double v[4], q[4];
        _mm256_storeu_pd(v,sums[i]);
        _mm256_storeu_pd(q,squares[i]);
        double sum = (v[0]+v[1])+(v[2]+v[3]);
        double a2 = (q[0]+q[1])+(q[2]+q[3]);
        const auto* row = a+i*pitch;
        for (size_t j = bulk; j < k; ++j) {
            sum += double(row[j])*x[j];
            a2 += double(row[j])*row[j];
        }
        if (!std::isfinite(sum)) return false;
        // K >= 64 时两棵加法树深度之和至多 K + K/4 + 17。
        // 2Ku 还覆盖平方和、开方和区间端点的舍入，u = 2^-53。
        const double error = std::sqrt(a2*x2) * (std::numeric_limits<double>::epsilon()*k);
        if (std::abs(sum)>error && std::abs(sum)+error <= std::numeric_limits<float>::max()) {
            const float lo = static_cast<float>(sum-error);
            if (lo == static_cast<float>(sum+error)) {
                dst[i] = lo;
                continue;
            }
        }
        if (!ordered_dot(call,row,x,k,dst[i])) return false;
    }
    return true;
}

RXN_AVX2 inline void columns(const float* a, size_t pitch, const float* x,
                             size_t step, size_t k, size_t rows, double* sums) {
    size_t j = 0;
    for (; j+4 <= k; j+=4) {
        const auto* col = a+j*pitch;
        const auto v0 = _mm256_set1_pd(x[j*step]);
        const auto v1 = _mm256_set1_pd(x[(j+1)*step]);
        const auto v2 = _mm256_set1_pd(x[(j+2)*step]);
        const auto v3 = _mm256_set1_pd(x[(j+3)*step]);
        size_t i = 0;
        for (; i+4 <= rows; i+=4) {
            auto s = _mm256_loadu_pd(sums+i);
            s = _mm256_add_pd(s,_mm256_mul_pd(v0,load4(col+i)));
            s = _mm256_add_pd(s,_mm256_mul_pd(v1,load4(col+pitch+i)));
            s = _mm256_add_pd(s,_mm256_mul_pd(v2,load4(col+2*pitch+i)));
            s = _mm256_add_pd(s,_mm256_mul_pd(v3,load4(col+3*pitch+i)));
            _mm256_storeu_pd(sums+i,s);
        }
        for (; i<rows; ++i)
            for (size_t t=0; t<4; ++t) sums[i] += double(x[(j+t)*step])*col[t*pitch+i];
    }
    for (; j < k; ++j) {
        const auto v = _mm256_set1_pd(x[j*step]);
        const auto* col = a + j*pitch;
        size_t i = 0;
        for (; i+4 <= rows; i+=4) {
            const auto prev = _mm256_loadu_pd(sums+i);
            _mm256_storeu_pd(sums+i,_mm256_add_pd(prev,_mm256_mul_pd(v,load4(col+i))));
        }
        for (; i < rows; ++i) sums[i] += double(x[j*step])*col[i];
    }
}

// Keep eight independent vectors live. Each lane follows exactly the scalar
// K order. No horizontal reductions and no fused multiply-add instructions.
RXN_AVX2 inline void update(__m256d& lo, __m256d& hi, float a,
                            __m256d b0, __m256d b1) {
    const auto a4 = _mm256_set1_pd(a);
    lo = _mm256_add_pd(lo, _mm256_mul_pd(a4,b0));
    hi = _mm256_add_pd(hi, _mm256_mul_pd(a4,b1));
}

RXN_AVX2 inline void mac(const float* a, const float* b, size_t ar, size_t ak,
                         size_t bk, size_t depth, double (*acc)[16], size_t rows) {
    for (size_t i = 0; i < rows; i += 4) {
        for (size_t j = 0; j < 16; j += 8) {
            Tile c;
            c.load(acc+i,j);
            for (size_t z = 0; z < depth; ++z) {
                const auto* left = a + i*ar + z*ak;
                const auto* right = b + z*bk + j;
                const auto lo = load4(right), hi = load4(right+4);
                update(c.lo[0],c.hi[0],left[0],lo,hi);
                update(c.lo[1],c.hi[1],left[ar],lo,hi);
                update(c.lo[2],c.hi[2],left[2*ar],lo,hi);
                update(c.lo[3],c.hi[3],left[3*ar],lo,hi);
            }
            c.save(acc+i,j);
        }
    }
}

struct alignas(64) Panel {
    static constexpr size_t height = 32, depth = 128;
    double acc[height][16];
    float right[depth*16];
};

RXN_AVX2 inline void pack(const float* b, size_t bk, size_t bc,
                          size_t depth, float* packed) {
    size_t z = 0;
    if (bc == 1) {
        for (; z < depth; ++z) {
            _mm256_store_ps(packed+16*z, _mm256_loadu_ps(b+z*bk));
            _mm256_store_ps(packed+16*z+8, _mm256_loadu_ps(b+z*bk+8));
        }
    } else if (bk == 1) {
        for (; z+4 <= depth; z += 4) {
            for (size_t j = 0; j < 16; j += 4) {
                const auto* p = b+j*bc+z;
                auto a0 = _mm_loadu_ps(p);
                auto a1 = _mm_loadu_ps(p+bc);
                auto a2 = _mm_loadu_ps(p+2*bc);
                auto a3 = _mm_loadu_ps(p+3*bc);
                _MM_TRANSPOSE4_PS(a0,a1,a2,a3);
                auto* dst = packed + z*16+j;
                _mm_store_ps(dst,a0);
                _mm_store_ps(dst+16,a1);
                _mm_store_ps(dst+32,a2);
                _mm_store_ps(dst+48,a3);
            }
        }
    }
    for (; z < depth; ++z)
        for (size_t j = 0; j < 16; ++j)
            packed[z*16+j] = b[z*bk+j*bc];
}

RXN_AVX2 inline bool normalize(const float* x, const float* gamma, const float* beta,
                               float* y, double mean, double inv, size_t n) {
    const auto mu = _mm256_set1_pd(mean), scale = _mm256_set1_pd(inv);
    size_t i = 0;
    for (; i+4 <= n; i += 4) {
        const auto z = _mm256_mul_pd(_mm256_sub_pd(load4(x+i), mu), scale);
        const auto v = _mm256_add_pd(_mm256_mul_pd(z, load4(gamma+i)), load4(beta+i));
        if (!in_range(v)) return false;
        _mm_storeu_ps(y+i, _mm256_cvtpd_ps(v));
    }
    for (; i < n; ++i)
        if (!store(y[i], (x[i]-mean)*inv*gamma[i]+beta[i])) return false;
    return true;
}

// The argument is a logit minus the maximum. Split off a power of
// two, then evaluate the even and odd Taylor terms on |r| <= ln(2)/2.
// Terms below exp(-104) already round to zero in binary32.
RXN_FMA inline __m256d exp4(__m256d x) {
    const auto tiny = _mm256_cmp_pd(x,_mm256_set1_pd(-104.),_CMP_LT_OQ);
    x = _mm256_andnot_pd(tiny,x);
    const auto n = _mm256_round_pd(_mm256_mul_pd(x,_mm256_set1_pd(0x1.71547652b82fep+0)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r = _mm256_fnmadd_pd(n,_mm256_set1_pd(0x1.62e42fefa39efp-1),x);
    r = _mm256_fnmadd_pd(n,_mm256_set1_pd(0x1.abc9e3b39803fp-56),r);
    const auto q = _mm256_mul_pd(r,r);
    auto even = _mm256_set1_pd(1./479001600);
    auto odd = _mm256_set1_pd(1./39916800);
    even = _mm256_fmadd_pd(even,q,_mm256_set1_pd(1./3628800));
    odd = _mm256_fmadd_pd(odd,q,_mm256_set1_pd(1./362880));
    even = _mm256_fmadd_pd(even,q,_mm256_set1_pd(1./40320));
    odd = _mm256_fmadd_pd(odd,q,_mm256_set1_pd(1./5040));
    even = _mm256_fmadd_pd(even,q,_mm256_set1_pd(1./720));
    odd = _mm256_fmadd_pd(odd,q,_mm256_set1_pd(1./120));
    even = _mm256_fmadd_pd(even,q,_mm256_set1_pd(1./24));
    odd = _mm256_fmadd_pd(odd,q,_mm256_set1_pd(1./6));
    even = _mm256_fmadd_pd(even,q,_mm256_set1_pd(0.5));
    odd = _mm256_fmadd_pd(odd,q,_mm256_set1_pd(1.));
    even = _mm256_fmadd_pd(even,q,_mm256_set1_pd(1.));
    const auto p = _mm256_fmadd_pd(odd,r,even);
    const auto exponent = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(n));
    const auto bits = _mm256_slli_epi64(_mm256_add_epi64(exponent,_mm256_set1_epi64x(1023)),52);
    return _mm256_andnot_pd(tiny,_mm256_mul_pd(p,_mm256_castsi256_pd(bits)));
}

RXN_FMA inline double exp_sum(const float* x, float* dst, size_t n, float peak, double sum) {
    const auto hi = _mm256_set1_pd(peak);
    size_t i = 0;
    for (; i+4 <= n; i+=4) {
        const auto e = exp4(_mm256_sub_pd(load4(x+i),hi));
        _mm_storeu_ps(dst+i,_mm256_cvtpd_ps(e));
        double values[4];
        _mm256_storeu_pd(values,e);
        for (double v : values) sum += v;
    }
    for (; i < n; ++i) {
        const double e = std::exp(double(x[i])-peak);
        sum += e;
        dst[i] = static_cast<float>(e);
    }
    return sum;
}

// Process adjacent slices together. Each lane owns one normalizer and
// sees the axis in ascending order, even when row strides are large.
constexpr size_t stripe = 64;
RXN_FMA inline bool softmax_strip(Call& call, const float* src, float* dst,
                                  size_t n, size_t step) {
    alignas(32) float peak[stripe];
    alignas(32) double sum[stripe] = {};
    std::copy_n(src,stripe,peak);
    for (size_t i=1; i<n; ++i) {
        if ((i&31)==0 && call.stop()) return true;
        for (size_t j=0; j<stripe; j+=8)
            _mm256_store_ps(peak+j,_mm256_max_ps(_mm256_load_ps(peak+j),
                                                  _mm256_loadu_ps(src+i*step+j)));
    }
    for (size_t i=0; i<n; ++i) {
        if ((i&15)==0 && call.stop()) return true;
        for (size_t j=0; j<stripe; j+=4) {
            const auto e = exp4(_mm256_sub_pd(load4(src+i*step+j),load4(peak+j)));
            _mm256_store_pd(sum+j,_mm256_add_pd(_mm256_load_pd(sum+j),e));
            _mm_storeu_ps(dst+i*step+j,_mm256_cvtpd_ps(e));
        }
    }
    for (double v : sum) if (!std::isfinite(v) || v<1) return false;
    for (size_t i=0; i<n; ++i) {
        if ((i&31)==0 && call.stop()) return true;
        for (size_t j=0; j<stripe; j+=4) {
            auto* p = dst+i*step+j;
            _mm_storeu_ps(p,_mm256_cvtpd_ps(_mm256_div_pd(load4(p),_mm256_load_pd(sum+j))));
        }
    }
    return true;
}

RXN_AVX2 inline float maximum(const float* p, size_t n, float peak) {
    auto hi = _mm256_set1_ps(peak);
    size_t i = 0;
    for (; i+8 <= n; i += 8) hi = _mm256_max_ps(hi, _mm256_loadu_ps(p+i));
    float tmp[8];
    _mm256_storeu_ps(tmp,hi);
    for (float v : tmp) peak = std::max(peak,v);
    for (; i < n; ++i) peak = std::max(peak,p[i]);
    return peak;
}

RXN_AVX2 inline void divide(float* p, size_t n, double sum) {
    const auto den = _mm256_set1_pd(sum);
    size_t i = 0;
    for (; i+4 <= n; i+=4)
        _mm_storeu_ps(p+i,_mm256_cvtpd_ps(_mm256_div_pd(load4(p+i),den)));
    for (; i < n; ++i) p[i] = static_cast<float>(p[i]/sum);
}

} // namespace rxn::detail::simd
#endif
