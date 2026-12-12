#pragma once
#include <atomic>
#include <cstdint>
#include <memory_resource>

namespace kimi {

// Count retained container allocations, including empty deque blocks and hash buckets.
// The NVMe worker allocates and frees payloads concurrently with a cold mirror vote.
class RetainedMemory final : public std::pmr::memory_resource {
public:
    uint64_t bytes() const { return used_.load(std::memory_order_relaxed); }

private:
    std::atomic<uint64_t> used_{0};
    void* do_allocate(size_t size, size_t alignment) override {
        void* p = std::pmr::new_delete_resource()->allocate(size, alignment);
        used_.fetch_add(size, std::memory_order_relaxed);
        return p;
    }
    void do_deallocate(void* p, size_t size, size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(p, size, alignment);
        used_.fetch_sub(size, std::memory_order_relaxed);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

}  // namespace kimi
