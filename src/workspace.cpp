#include "rxn.hpp"

#include <limits>
#include <new>
#include <stdexcept>

namespace rxn {
namespace {
bool power_of_two(std::size_t n) { return n && !(n & (n - 1)); }

std::size_t padding(const void* p, std::size_t align) {
    return (std::uintptr_t{0} - reinterpret_cast<std::uintptr_t>(p)) & (align - 1);
}
} // namespace

Workspace::Workspace(std::size_t bytes, std::size_t align) : capacity_(bytes) {
    if (!power_of_two(align)) throw std::invalid_argument("invalid workspace alignment");
    if (!bytes) return;
    const auto extra = align - 1;
    if (bytes > std::numeric_limits<std::size_t>::max() - extra) throw std::bad_alloc();
    storage_ = new unsigned char[bytes + extra];
    base_ = storage_ + padding(storage_, align);
}

Workspace::~Workspace() { delete[] storage_; }
void Workspace::reset() { used_ = 0; }
std::size_t Workspace::mark() const { return used_; }
void Workspace::rewind(std::size_t pos) {
    if (pos <= used_) used_ = pos;
}

void* Workspace::alloc(std::size_t bytes, std::size_t align) {
    if (!base_ || !power_of_two(align)) return nullptr;
    const auto pad = padding(base_ + used_, align);
    const auto left = capacity_ - used_;
    if (pad > left || bytes > left - pad) return nullptr;
    auto* result = base_ + used_ + pad;
    used_ += pad + bytes;
    return result;
}

std::size_t Workspace::capacity() const { return capacity_; }
std::size_t Workspace::used() const { return used_; }

} // namespace rxn
