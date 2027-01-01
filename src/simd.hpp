#pragma once

#include "internal.hpp"

// Never apply -mavx2 to a whole translation unit. The compiler's runtime
// feature test includes OS support for saving and restoring YMM registers.
#if !defined(RXN_DISABLE_AVX2) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#define RXN_HAS_AVX2 1
#define RXN_AVX2 __attribute__((target("avx2")))
#include <immintrin.h>

namespace rxn::detail::simd {
inline bool available() { return __builtin_cpu_supports("avx2"); }

RXN_AVX2 inline __m256d load4(const float* p) {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}

RXN_AVX2 inline bool in_range(__m256d v) {
    const __m256d max = _mm256_set1_pd(std::numeric_limits<float>::max());
    const __m256d abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), v);
    return _mm256_movemask_pd(_mm256_cmp_pd(abs, max, _CMP_LE_OQ)) == 15;
}

RXN_AVX2 inline bool finite(const float* p, size_t n) {
    const __m256i exp = _mm256_set1_epi32(0x7f800000);
    __m256i invalid = _mm256_setzero_si256();
    for (; n >= 8; p += 8, n -= 8) {
        const auto bits = _mm256_castps_si256(_mm256_loadu_ps(p));
        const auto bad = _mm256_cmpeq_epi32(_mm256_and_si256(bits, exp), exp);
        invalid = _mm256_or_si256(invalid, bad);
    }
    return _mm256_testz_si256(invalid, invalid) && finite_array(p, n);
}
} // namespace rxn::detail::simd
#else
#define RXN_HAS_AVX2 0
#endif
