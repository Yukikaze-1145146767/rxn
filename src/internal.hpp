#pragma once

#include "rxn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace rxn::detail {
using std::size_t;

class Call;
struct Task {
    Call* owner;
    size_t first, end;
    void compute();
    void execute();
};

class Pool {
public:
    explicit Pool(ExecutorConfig config);
    ~Pool();
    void submit(Task* task);
    Task* reclaim(Call* owner);
    const ExecutorConfig cfg;

private:
    void worker();
    void shutdown();
    std::mutex mutex_;
    std::condition_variable ready_;
    std::vector<Task*> ring_;
    std::vector<std::thread> threads_;
    size_t head_ = 0, size_ = 0;
    bool closing_ = false;
};

// One per invocation. Tasks borrow both the callback and its captures until join.
class Call {
public:
    Call(Pool& pool, Workspace& ws, Budget budget, CancelToken cancel)
        : start_(budget.budget_ns ? Clock::now() : Clock::time_point{}),
          pool_(pool), ws_(ws), mark_(ws.mark()), limit_(budget.budget_ns),
          flag_(cancel.flag) {}
    ~Call() { ws_.rewind(mark_); }

    bool strict() const { return pool_.cfg.strict_fp; }
    bool stop() {
        if (!flag_ && !limit_) return numerical_.load(std::memory_order_relaxed);
        return poll() != Status::Ok;
    }
    Status finish(bool finite = true);

    // Validate resources before polling. A callback returns false for a
    // numerical failure and true for success or cooperative early exit.
    template<class Kernel, class Check>
    Status run(size_t blocks, Kernel kernel, Check check, bool small = false) {
        const auto lanes = std::min(blocks, pool_.cfg.workers);
        auto* storage = ws_.alloc(lanes * sizeof(Task), alignof(Task));
        if (!storage) return Status::ResourceExceeded;
        if (stop()) return finish();
        if (!check()) return finish(false);
        // Reserve the same descriptors even on the inline path. This keeps
        // resource errors and their precedence independent of scheduling.
        if (lanes == 1 || small) {
            for (size_t i = 0; i < blocks; ++i) {
                if (i && stop()) break;
                if (!kernel(i)) return finish(false);
            }
            return finish();
        }
        context_ = &kernel;
        invoke_ = [](void* ctx, size_t block) {
            return (*static_cast<Kernel*>(ctx))(block);
        };
        dispatch(storage, blocks, lanes);
        return finish();
    }
    template<class Kernel>
    Status run(size_t blocks, Kernel kernel) {
        return run(blocks, kernel, [] { return true; });
    }

private:
    friend struct Task;
    Status poll();
    using Clock = std::chrono::steady_clock;
    const Clock::time_point start_;
    Pool& pool_;
    Workspace& ws_;
    const size_t mark_;
    const std::uint64_t limit_;
    const std::atomic<bool>* flag_;
    std::atomic<bool> cancelled_{false}, numerical_{false};
    std::mutex mutex_;
    std::condition_variable done_;
    size_t pending_ = 0;
    void* context_ = nullptr;
    bool (*invoke_)(void*, size_t) = nullptr;

    void dispatch(void* storage, size_t blocks, size_t lanes);
};

inline size_t ceil_div(size_t n, size_t d) {
    return n / d + (n % d != 0);
}

inline bool finite_array(const float* p, size_t n) {
    // Fold independent groups without a branch per element.
    for (; n >= 8; p += 8, n -= 8) {
        unsigned valid = 1;
        for (size_t j = 0; j < 8; ++j) valid &= std::isfinite(p[j]);
        if (!valid) return false;
    }
    for (size_t j = 0; j < n; ++j)
        if (!std::isfinite(p[j])) return false;
    return true;
}

inline bool store(float& out, double value) {
    if (!(std::abs(value) <= std::numeric_limits<float>::max())) return false;
    out = static_cast<float>(value);
    return true;
}

} // namespace rxn::detail
