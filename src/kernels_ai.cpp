#include "internal.hpp"
#include "simd_ai.hpp"

#include <initializer_list>
#include <optional>
#include <type_traits>

namespace rxn {
namespace {
using namespace detail;

struct View {
    const TensorView& t;
    size_t count = 1;
    size_t bytes = 0;
    bool contiguous = true;

    bool inspect(bool output) {
        if (!t.data || t.rank < 1 || t.rank > 4 ||
            (t.dtype != DType::F32 && t.dtype != DType::I8)) return false;
        constexpr auto limit = std::numeric_limits<size_t>::max();
        size_t last = 0;
        for (int d = t.rank - 1; d >= 0; --d) {
            if (t.shape[d] <= 0 || t.stride[d] <= 0 ||
                std::uint64_t(t.shape[d]) > limit || std::uint64_t(t.stride[d]) > limit)
                return false;
            const size_t n = t.shape[d], step = t.stride[d];
            if (step != count) contiguous = false;
            if (n > limit / count || n - 1 > (limit - last) / step) return false;
            count *= n;
            last += (n - 1) * step;
        }
        const size_t width = t.dtype == DType::F32 ? sizeof(float) : 1;
        if ((output && !contiguous) || count > limit / width ||
            last >= limit / width || last > std::size_t(PTRDIFF_MAX)) return false;
        bytes = count * width;
        const size_t span = (last + 1) * width;
        return span - 1 <= UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(t.data);
    }

    bool same_shape(const View& other) const {
        return t.rank == other.t.rank &&
               std::equal(t.shape, t.shape + t.rank, other.t.shape);
    }

    const float* data() const { return static_cast<const float*>(t.data); }

    // Decode the logical index of a slice, omitting the reduced dimension.
    size_t offset(size_t index, int skip) const {
        size_t pos = 0;
        for (int d = t.rank - 1; d >= 0; --d) {
            if (d == skip) continue;
            pos += (index % t.shape[d]) * t.stride[d];
            index /= t.shape[d];
        }
        return pos;
    }
};

Status supported(const Pool& pool, std::initializer_list<const View*> views) {
    for (auto* v : views)
        if (v->t.dtype != DType::F32) return Status::Unsupported;
    for (auto* v : views)
        if (v->bytes > pool.cfg.max_tensor_bytes) return Status::ResourceExceeded;
    return Status::Ok;
}

bool finite_inputs(Call& call, std::initializer_list<const View*> inputs) {
    if (!call.strict()) return true;
    for (auto* v : inputs) {
        if (!v) continue;
        const float* p = v->data();
        if (v->contiguous) {
            for (size_t i = 0; i < v->count; i += 2048) {
                if (call.stop()) return false;
                const size_t n = std::min<size_t>(2048, v->count-i);
#if RXN_HAS_AVX2
                if (n >= 64 && simd::available()) {
                    if (!simd::finite(p+i, n)) return false;
                    continue;
                }
#endif
                if (!finite_array(p+i,n)) return false;
            }
            continue;
        }
        const int last = v->t.rank - 1;
        const size_t width = v->t.shape[last];
        const size_t step = v->t.stride[last];
        for (size_t i = 0; i < v->count / width; ++i) {
            const auto* row = p + v->offset(i, last);
            for (size_t j = 0; j < width; ++j) {
                if ((j & 1023) == 0 && call.stop()) return false;
                if (!std::isfinite(row[j * step])) return false;
            }
        }
    }
    return true;
}
// A fixed-size microtile exposes independent columns to the vectorizer.
// Accumulate K in ascending order, even when B is a transposed view.
template<bool UnitColumns>
bool full_tile(Call& call, const float* a, const float* b, size_t ar, size_t ak,
               size_t bk, size_t bc, size_t k, double (&acc)[8][16]) {
    if (UnitColumns) bc = 1;
    for (size_t base = 0; base < k; base += 128) {
        if (call.stop()) return false;
        const size_t end = std::min(base+128, k);
        for (size_t i = 0; i < 8; i += 4) {
            for (size_t j = 0; j < 16; j += 4) {
                double sums[4][4];
                for (size_t u = 0; u < 4; ++u)
                    std::copy_n(acc[i+u]+j, 4, sums[u]);
                for (size_t z = base; z < end; ++z) {
                    const float* row = b + z*bk + j*bc;
                    const double right[] = {row[0],row[bc],row[2*bc],row[3*bc]};
                    auto update = [&](double (&dst)[4], double left) {
                        for (size_t v = 0; v < 4; ++v)
                            dst[v] += left * right[v];
                    };
                    const float* col = a + i*ar + z*ak;
                    update(sums[0], col[0]);
                    update(sums[1], col[ar]);
                    update(sums[2], col[2*ar]);
                    update(sums[3], col[3*ar]);
                }
                for (size_t u = 0; u < 4; ++u)
                    std::copy_n(sums[u], 4, acc[i+u]+j);
            }
        }
    }
    return true;
}
#if RXN_HAS_AVX2
std::optional<Status> dot_rows(Call& call, Workspace& ws, const float* a, size_t pitch,
                               const float* x, size_t step, float* y, size_t m, size_t k,
                               size_t block, size_t workers) {
    if (k < 64 || k > 65536 || m < 4 || !simd::has_fma()) return std::nullopt;
    const size_t lanes = std::min(ceil_div(m,block),workers);
    float* packed = nullptr;
    if (step != 1) {
        // 为任务描述符保留原有空间。放不下连续副本时直接按步长计算。
        const auto need = k*sizeof(float)+63+lanes*sizeof(Task)+alignof(Task)-1;
        if (ws.capacity()-ws.used() < need) return std::nullopt;
        packed = ::new (ws.alloc(k*sizeof(float),64)) float[k];
    }
    const float* data = packed ? packed : x;
    double x2 = 0;
    // 按整组行领取任务，避免等待尚未唤醒的 worker。
    alignas(64) std::atomic<size_t> next{0};
    const size_t chunk = m/lanes >= 256 ? 32 : block;
    return call.run(lanes, [&](size_t) {
        while (!call.stop()) {
            const size_t first = next.fetch_add(chunk,std::memory_order_relaxed);
            if (first >= m) break;
            const size_t end = std::min(m,first+chunk);
            size_t i = first;
            for (; i+4 <= end; i+=4)
                if (!simd::dot4(call,a+i*pitch,pitch,data,k,x2,y+i,i+8<=end)) return false;
            for (; i < end; ++i)
                if (!simd::ordered_dot(call,a+i*pitch,data,k,y[i])) return false;
        }
        return true;
    }, [&] {
        for (size_t start = 0; start < k; start+=1024) {
            if (call.stop()) return false;
            const size_t end = std::min(start+1024,k);
            if (packed)
                for (size_t j = start; j < end; ++j) packed[j] = x[j*step];
            for (size_t j = start; j < end; ++j) x2 += double(data[j])*data[j];
        }
        return std::isfinite(x2);
    }, m <= 8192/k);
}
#endif
} // namespace

Status Executor::gemm_f32(const TensorView& a, const TensorView& b, TensorView& c,
                          float alpha, float beta, bool trans_a, bool trans_b,
                          Workspace& ws, Budget budget, CancelToken cancel) {
    Call call(*pool_, ws, budget, cancel);
    View av{a}, bv{b}, cv{c};
    if (!av.inspect(false) || !bv.inspect(false) || !cv.inspect(true) ||
        a.rank != 2 || b.rank != 2 || c.rank != 2 ||
        !std::isfinite(alpha) || !std::isfinite(beta) ||
        a.shape[!trans_a] != b.shape[trans_b] ||
        a.shape[trans_a] != c.shape[0] || b.shape[!trans_b] != c.shape[1])
        return Status::InvalidArgument;
    auto status = supported(*pool_, {&av, &bv, &cv});
    if (status != Status::Ok) return status;

    const size_t m = c.shape[0], n = c.shape[1], k = a.shape[!trans_a];
    const size_t ar = a.stride[trans_a], ak = a.stride[!trans_a];
    const size_t bk = b.stride[trans_b], bc = b.stride[!trans_b];
    const float *ap = av.data(), *bp = bv.data();
    auto* cp = static_cast<float*>(c.data);
    constexpr size_t MR = 8, NR = 16, KR = 64;
    const size_t cols = ceil_div(n, NR);

    const auto validate = [&] {
        return finite_inputs(call, {&av, &bv, beta != 0 ? &cv : nullptr});
    };
    const auto write = [&](size_t r, size_t col, size_t rows, size_t width,
                           const auto* acc) {
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < width; ++j) {
                float& dst = cp[(r+i)*n + col+j];
                double value = alpha * acc[i][j];
                if (beta != 0) value += double(beta) * dst;
                if (!store(dst,value)) return false;
            }
        }
        return true;
    };
    const size_t tiles = ceil_div(m, MR) * cols;
#if RXN_HAS_AVX2
    if (((n == 1 && ak == 1) || (m == 1 && bk == 1)) && alpha == 1 && beta == 0) {
        auto result = dot_rows(call,ws,n == 1 ? ap : bp,n == 1 ? ar : bc,
                               n == 1 ? bp : ap,n == 1 ? bk : ak,cp,cv.count,k,
                               n == 1 ? MR : NR,pool_->cfg.workers);
        if (result) return *result;
    }
    const bool vectorize = simd::available() && k >= 16;
    const auto mac = simd::has_fma() ? simd::mac_fma : simd::mac;
    using simd::Panel;
    using simd::Block;
    const size_t lanes = std::min(tiles, pool_->cfg.workers);
    const size_t left = ws.capacity() - ws.used();
    // 每个输入都参与运算，非有限值必然传到受检写回（包括 alpha 为零时）。
    // beta 为零时仍跳过 C。成功返回无需单独扫描一遍 A、B 和 C。
    if (simd::has_fma() && ak == 1 && k >= 96 && m >= 8 && n >= 2 && n <= 4) {
        const auto kernel = n == 2 ? simd::narrow<2> :
                            n == 3 ? simd::narrow<3> : simd::narrow<4>;
        return call.run(tiles, [&](size_t tile) {
            const auto r = tile*MR, rows = std::min(m-r,MR);
            double acc[MR][4];
            if (!kernel(call,ap+r*ar,bp,ar,bk,bc,rows,k,acc)) return true;
            return write(r,0,rows,n,acc);
        });
    }
    const size_t wide_cols = ceil_div(n,Block::width);
    const size_t height = ceil_div(m,Block::height)*wide_cols >= lanes ?
                          Block::height : Block::height/2;
    const size_t groups = ceil_div(m,height)*wide_cols;
    if (simd::has_fma() && k >= 96 && m >= 48 && n >= 2 && groups >= lanes &&
        left >= 63 && lanes <= (left-63)/(sizeof(Block)+sizeof(Task))) {
        const auto run = [&](auto* tag, size_t h, size_t count) {
            using Storage = std::remove_pointer_t<decltype(tag)>;
            auto* mem = static_cast<unsigned char*>(ws.alloc(lanes*sizeof(Storage),64));
            if (!mem) return Status::ResourceExceeded;
            alignas(64) std::atomic<size_t> next{0};
            return call.run(lanes, [&](size_t lane) {
                auto& block = *::new (mem+lane*sizeof(Storage)) Storage;
                while (!call.stop()) {
                    const auto tile = next.fetch_add(1,std::memory_order_relaxed);
                    if (tile >= count) break;
                    const auto r = tile / wide_cols * h, col = tile % wide_cols * Block::width;
                    const auto rows = std::min(m-r,h), width = std::min(n-col,Block::width);
                    if (!simd::multiply(call,block,ap+r*ar,bp+col*bc,ar,ak,bk,bc,rows,width,k)) break;
                    if (!write(r,col,rows,width,block.acc)) return false;
                }
                return true;
            });
        };
        // 同一任务在每个 K 段只打包一次 B，供相邻行块使用。
        // 合并后仍需覆盖全部任务，空间不足时维持原分块。
        using simd::SharedBlock;
        const auto shared = ceil_div(m,SharedBlock::height)*wide_cols;
        if (m >= 256 && n >= 64 && shared >= lanes &&
            lanes <= (left-63)/(sizeof(SharedBlock)+sizeof(Task)))
            return run(static_cast<SharedBlock*>(nullptr),SharedBlock::height,shared);
        return run(static_cast<Block*>(nullptr),height,groups);
    }
    // Optional panel storage never displaces the original task descriptors.
    // Each lane owns a separate panel, even on caller-runs and reclaim paths.
    if (vectorize && k >= 96 && m >= Panel::height && n >= NR &&
        left >= 63 && lanes <= (left-63)/(sizeof(Panel)+sizeof(Task))) {
        auto* mem = static_cast<unsigned char*>(ws.alloc(lanes*sizeof(Panel),64));
        if (!mem) return Status::ResourceExceeded;
        const size_t panels = ceil_div(m, Panel::height) * cols;
        return call.run(lanes, [&](size_t lane) {
            auto& panel = *::new (mem+lane*sizeof(Panel)) Panel;
            for (size_t tile = lane; tile < panels; tile += lanes) {
                const auto r = tile / cols * Panel::height, col = tile % cols * NR;
                const auto rows = std::min(m-r, Panel::height);
                const auto width = std::min(n-col, NR);
                const size_t bulk = rows - rows%4;
                for (size_t i = 0; i < rows; ++i) std::fill_n(panel.acc[i], NR, 0.);
                for (size_t z = 0; z < k; z += Panel::depth) {
                    if (call.stop()) return true;
                    const size_t len = std::min(k-z, Panel::depth);
                    const float* a0 = ap+r*ar+z*ak;
                    const float* b0 = bp+z*bk+col*bc;
                    if (width == NR) {
                        simd::pack(b0,bk,bc,len,panel.right);
                    } else {
                        for (size_t t = 0; t < len; ++t) {
                            float* row = panel.right+t*NR;
                            for (size_t j = 0; j < width; ++j) row[j] = b0[t*bk+j*bc];
                            std::fill(row+width,row+NR,0.f);
                        }
                    }
                    mac(a0,panel.right,ar,ak,NR,len,panel.acc,bulk);
                    for (size_t i = bulk; i < rows; ++i)
                        for (size_t t = 0; t < len; ++t)
                            for (size_t j = 0; j < NR; ++j)
                                panel.acc[i][j] += double(a0[i*ar+t*ak])*panel.right[t*NR+j];
                }
                if (!write(r,col,rows,width,panel.acc)) return false;
            }
            return true;
        }, validate);
    }
#endif
    return call.run(tiles, [&](size_t tile) {
        const size_t r = tile / cols * MR, col = tile % cols * NR;
        const size_t rows = std::min(MR, m - r), width = std::min(NR, n - col);
#if RXN_HAS_AVX2
        // 小工作区下，用栈上的微型面板处理转置、跨步和边缘块。
        // 完整的连续块仍可直接读取，不需要打包。
        if (simd::has_fma() && k >= 32 && m >= 4 && n >= 5 &&
            (bc != 1 || width != NR || rows%4 != 0)) {
            simd::SmallBlock block;
            static_assert(MR == block.height && NR == block.width);
            if (!simd::multiply(call,block,ap+r*ar,bp+col*bc,ar,ak,bk,bc,rows,width,k))
                return true;
            return write(r,col,rows,width,block.acc);
        }
#endif
        double acc[MR][NR] = {};
#if RXN_HAS_AVX2
        if (vectorize && bc == 1 && rows%4 == 0 && width == NR) {
            for (size_t z = 0; z < k; z += KR) {
                if (call.stop()) return true;
                mac(ap+r*ar+z*ak, bp+z*bk+col, ar, ak, bk, std::min(k-z,KR), acc, rows);
            }
        } else
#endif
        if (rows == MR && width == NR) {
            auto micro = bc == 1 ? full_tile<true> : full_tile<false>;
            if (!micro(call, ap+r*ar, bp+col*bc, ar, ak, bk, bc, k, acc)) return true;
        } else {
            for (size_t base = 0; base < k; base += KR) {
                if (call.stop()) return true;
                const size_t end = std::min(k, base + KR);
                for (size_t z = base; z < end; ++z) {
                    double right[NR];
                    for (size_t j = 0; j < width; ++j)
                        right[j] = bp[z * bk + (col + j) * bc];
                    for (size_t i = 0; i < rows; ++i) {
                        const double left = ap[(r + i) * ar + z * ak];
                        for (size_t j = 0; j < width; ++j)
                            acc[i][j] += left * right[j];
                    }
                }
            }
        }
        return write(r,col,rows,width,acc);
    }, validate, cv.count <= 8192 / k);
}

Status Executor::gemv_f32(const TensorView& a, const TensorView& x, TensorView& y,
                          Workspace& ws, Budget budget, CancelToken cancel) {
    Call call(*pool_, ws, budget, cancel);
    View av{a}, xv{x}, yv{y};
    if (!av.inspect(false) || !xv.inspect(false) || !yv.inspect(true) ||
        a.rank != 2 || x.rank != 1 || y.rank != 1 ||
        x.shape[0] != a.shape[1] || y.shape[0] != a.shape[0])
        return Status::InvalidArgument;
    auto status = supported(*pool_, {&av, &xv, &yv});
    if (status != Status::Ok) return status;

    const size_t k = xv.count;
    auto* dst = static_cast<float*>(y.data);
    // Every input participates in a dot product. Under IEEE arithmetic
    // NaN/Inf cannot produce a finite sum, even with a zero multiplier.
    // The checked store therefore covers both inputs without rereading A.
    constexpr size_t rows = 8;
    // Traverse consecutive rows for column-major input. Keep partial sums
    // hot while streaming short, contiguous sections of successive columns.
    constexpr size_t strip = 256;
    const size_t strips = ceil_div(yv.count,strip);
    if (a.stride[0] == 1 && strips >= pool_->cfg.workers && yv.count >= strip) {
        const size_t pitch = a.stride[1], step = x.stride[0];
        return call.run(strips, [&](size_t block) {
            const size_t first = block*strip, len = std::min(strip,yv.count-first);
            double sums[strip] = {};
            for (size_t j = 0; j < k; j+=64) {
                if (call.stop()) return true;
                const size_t depth = std::min<size_t>(64,k-j);
#if RXN_HAS_AVX2
                if (simd::available()) {
                    simd::columns(av.data()+first+j*pitch,pitch,xv.data()+j*step,step,depth,len,sums);
                    continue;
                }
#endif
                for (size_t z = j; z < j+depth; ++z)
                    for (size_t i = 0; i < len; ++i)
                        sums[i] += double(xv.data()[z*step])*av.data()[first+z*pitch+i];
            }
            for (size_t i = 0; i < len; ++i)
                if (!store(dst[first+i],sums[i])) return false;
            return true;
        }, [] { return true; }, av.count <= 8192);
    }
#if RXN_HAS_AVX2
    if (a.stride[1] == 1) {
        auto result = dot_rows(call,ws,av.data(),a.stride[0],xv.data(),x.stride[0],dst,
                               yv.count,k,rows,pool_->cfg.workers);
        if (result) return *result;
    }
#endif
    return call.run(ceil_div(yv.count, rows), [&](size_t block) {
        const auto end = std::min(yv.count, (block + 1) * rows);
        size_t i = block * rows;
        if (a.stride[1] == 1 && x.stride[0] == 1) {
            const size_t pitch = a.stride[0];
            for (; i+4 <= end; i += 4) {
                const auto* base = av.data() + i*pitch;
                double sums[4] = {};
                for (size_t start = 0; start < k; start += 1024) {
                    if (call.stop()) return true;
                    const size_t last = std::min(k, start+1024);
                    for (size_t j = start; j < last; ++j) {
                        const double v = xv.data()[j];
                        sums[0] += v * base[j];
                        sums[1] += v * base[pitch+j];
                        sums[2] += v * base[2*pitch+j];
                        sums[3] += v * base[3*pitch+j];
                    }
                }
                for (size_t u = 0; u < 4; ++u)
                    if (!store(dst[i+u], sums[u])) return false;
            }
        }
        for (; i < end; ++i) {
            const auto* row = av.data() + i * a.stride[0];
            double sum = 0;
            for (size_t start = 0; start < k; start += 1024) {
                if (call.stop()) return true;
                const size_t last = std::min(k, start+1024);
                for (size_t j = start; j < last; ++j)
                    sum += double(row[j * a.stride[1]]) * xv.data()[j * x.stride[0]];
            }
            if (!store(dst[i], sum)) return false;
        }
        return true;
    }, [] { return true; }, av.count <= 8192);
}

Status Executor::softmax_f32(const TensorView& x, TensorView& y, int axis,
                             Workspace& ws, Budget budget, CancelToken cancel) {
    Call call(*pool_, ws, budget, cancel);
    View xv{x}, yv{y};
    if (!xv.inspect(false) || !yv.inspect(true) || !xv.same_shape(yv) ||
        axis < 0 || axis >= x.rank) return Status::InvalidArgument;
    auto status = supported(*pool_, {&xv, &yv});
    if (status != Status::Ok) return status;

    const size_t n = x.shape[axis], sx = x.stride[axis], sy = y.stride[axis];
#if RXN_HAS_AVX2
    const size_t strips = xv.count/n/simd::stripe;
    if (xv.contiguous && sy%simd::stripe == 0 && strips >= pool_->cfg.workers &&
        simd::has_fma()) {
        return call.run(strips, [&](size_t index) {
            const size_t slice = index*simd::stripe;
            const size_t pos = (slice/sy)*n*sy + slice%sy;
            return simd::softmax_strip(call,xv.data()+pos,static_cast<float*>(y.data)+pos,n,sy);
        }, [&] { return finite_inputs(call,{&xv}); }, xv.count <= 2048);
    }
#endif
    return call.run(xv.count / n, [&](size_t slice) {
        const auto* src = xv.data() + (xv.contiguous && sy == 1 ? slice*n : xv.offset(slice, axis));
        auto* dst = static_cast<float*>(y.data) + (slice / sy)*n*sy + slice%sy;
        float peak = src[0];
        for (size_t base = 0; base < n; base += 1024) {
            if (call.stop()) return true;
            const size_t end = std::min(n, base+1024);
#if RXN_HAS_AVX2
            if (sx == 1 && n >= 64 && simd::available()) {
                peak = simd::maximum(src+base, end-base, peak);
                continue;
            }
#endif
            for (size_t i = base; i < end; ++i)
                peak = std::max(peak, src[i*sx]);
        }
        double sum = 0;
        for (size_t base = 0; base < n; base += 1024) {
            if (call.stop()) return true;
            const size_t end = std::min(n, base+1024);
#if RXN_HAS_AVX2
            if (sx == 1 && sy == 1 && n >= 64 && simd::has_fma()) {
                sum = simd::exp_sum(src+base,dst+base,end-base,peak,sum);
                continue;
            }
#endif
            for (size_t i = base; i < end; ++i) {
                const double e = std::exp(double(src[i*sx]) - peak);
                sum += e;
                dst[i*sy] = static_cast<float>(e);
            }
        }
        // Each numerator is in [0,1] and one term is 1. A finite sum
        // therefore guarantees finite outputs without per-element checks.
        if (!std::isfinite(sum) || sum < 1) return false;
        for (size_t base = 0; base < n; base += 1024) {
            if (call.stop()) return true;
            const size_t end = std::min(n, base+1024);
#if RXN_HAS_AVX2
            if (sy == 1 && n >= 64 && simd::available()) {
                simd::divide(dst+base, end-base, sum);
                continue;
            }
#endif
            for (size_t i = base; i < end; ++i)
                dst[i*sy] = static_cast<float>(dst[i*sy] / sum);
        }
        return true;
    }, [&] { return finite_inputs(call, {&xv}); }, xv.count <= 2048);
}

Status Executor::layernorm_f32(const TensorView& x, const TensorView& gamma,
                               const TensorView& beta, TensorView& y, float eps,
                               Workspace& ws, Budget budget, CancelToken cancel) {
    Call call(*pool_, ws, budget, cancel);
    View xv{x}, gv{gamma}, bv{beta}, yv{y};
    if (!xv.inspect(false) || !gv.inspect(false) || !bv.inspect(false) ||
        !yv.inspect(true) || !xv.same_shape(yv) || gamma.rank != 1 || beta.rank != 1 ||
        gamma.shape[0] != x.shape[x.rank - 1] || beta.shape[0] != gamma.shape[0] ||
        !std::isfinite(eps) || eps <= 0) return Status::InvalidArgument;
    auto status = supported(*pool_, {&xv, &gv, &bv, &yv});
    if (status != Status::Ok) return status;

    const int last = x.rank - 1;
    const size_t n = gv.count, step = x.stride[last];
    return call.run(xv.count / n, [&](size_t slice) {
        const auto* src = xv.data() + (xv.contiguous ? slice*n : xv.offset(slice, last));
        auto* dst = static_cast<float*>(y.data) + slice * n;
        double mean = 0;
        for (size_t base = 0; base < n; base += 1024) {
            if (call.stop()) return true;
            const size_t end = std::min(n, base+1024);
            for (size_t i = base; i < end; ++i) mean += src[i*step];
        }
        mean /= n;
        double ss = 0;
        for (size_t base = 0; base < n; base += 1024) {
            if (call.stop()) return true;
            const size_t end = std::min(n, base+1024);
            for (size_t i = base; i < end; ++i) {
                const double diff = src[i*step] - mean;
                ss += diff * diff;
            }
        }
        const double inv = 1 / std::sqrt(ss / n + eps);
        for (size_t base = 0; base < n; base += 1024) {
            if (call.stop()) return true;
            const size_t end = std::min(n, base+1024);
#if RXN_HAS_AVX2
            if (n >= 64 && step == 1 && gamma.stride[0] == 1 && beta.stride[0] == 1 &&
                simd::available()) {
                if (!simd::normalize(src+base, gv.data()+base, bv.data()+base,
                                     dst+base, mean, inv, end-base)) return false;
                continue;
            }
#endif
            for (size_t i = base; i < end; ++i) {
                const double z = (src[i*step] - mean) * inv;
                if (!store(dst[i], z * gv.data()[i*gamma.stride[0]] +
                                   bv.data()[i*beta.stride[0]])) return false;
            }
        }
        return true;
    }, [&] { return finite_inputs(call, {&xv, &gv, &bv}); }, xv.count <= 4096);
}
} // namespace rxn
