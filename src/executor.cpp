#include "internal.hpp"

#include <new>
#include <stdexcept>

namespace rxn {
Executor::Executor(ExecutorConfig cfg) {
    if (!cfg.workers || !cfg.max_parallel_tasks || !cfg.max_tensor_bytes)
        throw std::invalid_argument("executor limits must be positive");
    pool_ = new detail::Pool(cfg);
}
Executor::~Executor() { delete pool_; }

namespace detail {
Pool::Pool(ExecutorConfig config) : cfg(config), ring_(cfg.max_parallel_tasks) {
    threads_.reserve(cfg.workers);
    try {
        for (size_t i = 0; i < cfg.workers; ++i)
            threads_.emplace_back(&Pool::worker, this);
    } catch (...) {
        shutdown();
        throw;
    }
}

Pool::~Pool() { shutdown(); }

void Pool::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closing_ = true;
    }
    ready_.notify_all();
    for (auto& t : threads_) t.join();
}

void Pool::submit(Task* task) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (size_ < ring_.size()) {
            ring_[(head_ + size_) % ring_.size()] = task;
            ++size_;
            ready_.notify_one();
            return;
        }
    }
    task->execute(); // Caller-Runs, never while holding the queue lock.
}

Task* Pool::reclaim(Call* owner) {
    // The queue mutex gives exactly one thread ownership. Never take a
    // different caller's task or anything already dequeued by a worker.
    std::lock_guard<std::mutex> lock(mutex_);
    if (!size_) return nullptr;
    Task* tail = ring_[(head_ + size_ - 1) % ring_.size()];
    if (tail->owner != owner) return nullptr;
    --size_;
    return tail;
}

void Pool::worker() {
    for (;;) {
        Task* task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [this] { return closing_ || size_; });
            if (!size_) return;
            task = ring_[head_];
            head_ = (head_ + 1) % ring_.size();
            --size_;
        }
        task->execute();
    }
}

Status Call::poll() {
    if (flag_ && flag_->load(std::memory_order_acquire))
        cancelled_.store(true, std::memory_order_relaxed);
    if (cancelled_.load(std::memory_order_relaxed)) return Status::Cancelled;
    if (limit_) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - start_).count();
        if (static_cast<std::uint64_t>(ns) >= limit_) return Status::Timeout;
    }
    return numerical_.load(std::memory_order_relaxed) ? Status::NumericalError : Status::Ok;
}

Status Call::finish(bool finite) {
    const auto status = poll();
    return status == Status::Ok && !finite ? Status::NumericalError : status;
}

void Task::compute() {
    Call& call = *owner;
    for (size_t i = first; i < end && !call.stop(); ++i) {
        if (!call.invoke_(call.context_, i)) {
            call.numerical_.store(true, std::memory_order_relaxed);
            break;
        }
    }
}

void Task::execute() {
    compute();
    Call& call = *owner;
    // Notify under lock. After the last unlock the caller may immediately
    // destroy its condition variable and reuse the storage for this task.
    std::lock_guard<std::mutex> lock(call.mutex_);
    if (--call.pending_ == 0) call.done_.notify_one();
}

void Call::dispatch(void* storage, size_t blocks, size_t lanes) {
    pending_ = lanes;
    auto* slot = static_cast<unsigned char*>(storage);
    size_t first = 0;
    for (size_t i = 0; i < lanes; ++i) {
        const size_t end = first + blocks / lanes + (i < blocks % lanes);
        // Placement construction only, in caller-owned storage.
        auto* task = ::new (slot) Task{this, first, end};
        // The submitting thread owns the last range while workers process
        // the earlier ones. A full queue can still run any range inline.
        if (i + 1 == lanes) task->compute();
        else pool_.submit(task);
        first = end;
        slot += sizeof(Task);
    }
    // Account for caller-owned ranges once. No completion mutex or wake-up
    // is needed when the submitting thread handled every range itself.
    size_t local = 1;
    while (local < lanes) {
        auto* task = pool_.reclaim(this);
        if (!task) break;
        task->compute();
        ++local;
    }
    if (local == lanes) return;
    std::unique_lock<std::mutex> lock(mutex_);
    pending_ -= local;
    done_.wait(lock, [this] { return pending_ == 0; });
}
} // namespace detail
} // namespace rxn
