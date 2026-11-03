// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_KOKKOS_MEMORY_H
#define PBRT_KOKKOS_MEMORY_H

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/util/pstd.h>

#include <atomic>
#include <cstddef>
#include <mutex>

namespace pbrt {

// Memory resource for data that Kokkos kernels dereference through raw
// pointers. Allocations come from Kokkos::SharedSpace, which is visible to
// both the host and the default execution space (it is HostSpace on host-only
// backends). Kokkos must be initialized before the first allocation, and
// memory freed after Kokkos::finalize() is leaked rather than returned.
class KokkosMemoryResource : public pstd::pmr::memory_resource {
  public:
    size_t BytesAllocated() const { return bytesAllocated; }

    static KokkosMemoryResource singleton;

  private:
    void *do_allocate(size_t size, size_t alignment) override;
    void do_deallocate(void *p, size_t bytes, size_t alignment) override;
    bool do_is_equal(const memory_resource &other) const noexcept override {
        return this == &other;
    }

    // Kokkos allocation tracking is not documented as thread safe for
    // concurrent host callers, and scene construction allocates from many threads.
    std::mutex mutex;
    std::atomic<size_t> bytesAllocated{0};
};

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS

#endif  // PBRT_KOKKOS_MEMORY_H
