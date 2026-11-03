// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/kokkos/memory.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/util/check.h>

#include <Kokkos_Core.hpp>

namespace pbrt {

static_assert(Kokkos::has_shared_space,
              "The Kokkos backend must provide Kokkos::SharedSpace");

KokkosMemoryResource KokkosMemoryResource::singleton;

// Kokkos does not take an alignment; its spaces return at least cache-line
// (64 byte) aligned memory. Stricter requests (NanoVDB asks for 128) are met by
// over-allocating and keeping the original pointer just below the returned one.
static constexpr size_t kKokkosAlignment = 64;

void *KokkosMemoryResource::do_allocate(size_t size, size_t alignment) {
    if (size == 0)
        return nullptr;

    bool overAligned = alignment > kKokkosAlignment;
    size_t request = overAligned ? size + alignment + sizeof(void *) : size;

    std::lock_guard<std::mutex> lock(mutex);
    void *ptr = Kokkos::kokkos_malloc<Kokkos::SharedSpace>("pbrt", request);
    CHECK(ptr != nullptr);
    bytesAllocated += size;

    if (!overAligned) {
        DCHECK_EQ(0, intptr_t(ptr) % alignment);
        return ptr;
    }

    uintptr_t aligned =
        (uintptr_t(ptr) + sizeof(void *) + alignment - 1) & ~uintptr_t(alignment - 1);
    ((void **)aligned)[-1] = ptr;
    return (void *)aligned;
}

void KokkosMemoryResource::do_deallocate(void *p, size_t size, size_t alignment) {
    if (!p)
        return;

    void *original = alignment > kKokkosAlignment ? ((void **)p)[-1] : p;

    std::lock_guard<std::mutex> lock(mutex);
    // Static destructors can run after Kokkos::finalize(); leak in that case.
    if (!Kokkos::is_initialized() || Kokkos::is_finalized())
        return;
    Kokkos::kokkos_free<Kokkos::SharedSpace>(original);
    bytesAllocated -= size;
}

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS
