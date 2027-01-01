// 仅供 K=128 的对照试验。对照和替代指令都使用原来的 K×4、K×8 打包格式。
#pragma once
namespace rxn::detail::simd {

enum class Probe { normal, hold_a, hold_b, hold_both, pairs, permute };

template<Probe P>
RXN_FMA inline __attribute__((always_inline))
void step(Tile& c, const double* x, const double* y) {
    const auto lo = _mm256_load_pd(y), hi = _mm256_load_pd(y+4);
    if constexpr (P == Probe::pairs) {
        #pragma GCC unroll 2
        for (int i=0; i<4; i+=2) {
            const auto v = _mm256_broadcast_pd(reinterpret_cast<const __m128d*>(x+i));
            const auto a = _mm256_unpacklo_pd(v,v), b = _mm256_unpackhi_pd(v,v);
            c.lo[i] = _mm256_fmadd_pd(a,lo,c.lo[i]);
            c.hi[i] = _mm256_fmadd_pd(a,hi,c.hi[i]);
            c.lo[i+1] = _mm256_fmadd_pd(b,lo,c.lo[i+1]);
            c.hi[i+1] = _mm256_fmadd_pd(b,hi,c.hi[i+1]);
        }
    } else if constexpr (P == Probe::permute) {
        const auto v = _mm256_load_pd(x);
        const __m256d a[] = {_mm256_permute4x64_pd(v,0x00),_mm256_permute4x64_pd(v,0x55),
                             _mm256_permute4x64_pd(v,0xaa),_mm256_permute4x64_pd(v,0xff)};
        #pragma GCC unroll 4
        for (int i=0; i<4; ++i) {
            c.lo[i] = _mm256_fmadd_pd(a[i],lo,c.lo[i]);
            c.hi[i] = _mm256_fmadd_pd(a[i],hi,c.hi[i]);
        }
    } else {
        #pragma GCC unroll 4
        for (int i=0; i<4; ++i) fmadd(c.lo[i],c.hi[i],x[i],lo,hi);
    }
}
} // namespace rxn::detail::simd
