// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/kokkos/memory.h>
#include <pbrt/kokkos/test_util.h>
#include <pbrt/options.h>
#include <pbrt/util/memory.h>

#include <Kokkos_Core.hpp>

#include <cstring>
#include <vector>

using namespace pbrt;

// nvcc does not allow an extended lambda inside gtest's private TestBody(),
// so the kernel launch lives in a free function.
void FillKernel(int *p, int n) {
    Kokkos::parallel_for("fill", n, KOKKOS_LAMBDA(int i) { p[i] = 3 * i + 1; });
}

TEST(KokkosMemoryResource, AllocateAndUseInKernel) {
    EnsureKokkosInitialized();

    KokkosMemoryResource *mr = &KokkosMemoryResource::singleton;
    size_t before = mr->BytesAllocated();

    constexpr int n = 1 << 16;
    int *p = (int *)mr->allocate(n * sizeof(int), 64);
    ASSERT_NE(nullptr, p);
    EXPECT_EQ(0u, uintptr_t(p) % 64);
    EXPECT_EQ(before + n * sizeof(int), mr->BytesAllocated());

    // A kernel writes through the raw pointer; the host reads it after a fence.
    FillKernel(p, n);
    Kokkos::fence();
    for (int i = 0; i < n; ++i)
        ASSERT_EQ(3 * i + 1, p[i]) << i;

    // Alignments beyond what Kokkos guarantees are honoured (NanoVDB asks for 128).
    for (size_t alignment : {128u, 256u, 4096u}) {
        void *q = mr->allocate(1000, alignment);
        ASSERT_NE(nullptr, q);
        EXPECT_EQ(0u, uintptr_t(q) % alignment) << alignment;
        memset(q, 0xab, 1000);
        mr->deallocate(q, 1000, alignment);
    }
    EXPECT_EQ(before + n * sizeof(int), mr->BytesAllocated());

    // Zero-size requests do not allocate.
    EXPECT_EQ(nullptr, mr->allocate(0, 8));

    mr->deallocate(p, n * sizeof(int), 64);
    EXPECT_EQ(before, mr->BytesAllocated());

}

TEST(KokkosMemoryResource, KernelAccessibleResourceSelection) {
    bool saved = Options->useKokkos;

    Options->useKokkos = false;
    EXPECT_EQ(pstd::pmr::get_default_resource(), KernelAccessibleResource());

    Options->useKokkos = true;
    EXPECT_EQ(&KokkosMemoryResource::singleton, KernelAccessibleResource());

    Options->useKokkos = saved;
}

#endif  // PBRT_USE_KOKKOS
