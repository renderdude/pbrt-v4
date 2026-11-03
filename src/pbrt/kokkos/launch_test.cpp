// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/kokkos/memory.h>
#include <pbrt/kokkos/test_util.h>
#include <pbrt/wavefront/kokkos_launch.h>
#include <pbrt/wavefront/workitems.h>
#include <pbrt/wavefront/workqueue.h>

#include <Kokkos_Core.hpp>

#include <vector>

using namespace pbrt;

namespace {

// Mirrors how the wavefront integrator writes kernels: a member function
// launching a PBRT_CPU_GPU_LAMBDA that reads a member through *this*.
struct LaunchFixture {
    int scale = 7;
    int *out = nullptr;

    PBRT_CPU_GPU int Scaled(int i) const { return scale * i; }

    void Run(int n) {
        KokkosParallelFor("scale", n,
                          PBRT_CPU_GPU_LAMBDA(int i) { out[i] = Scaled(i); });
    }
};

}  // namespace

TEST(KokkosLaunch, MacroAnnotatedLambdaInMember) {
    EnsureKokkosInitialized();

    constexpr int n = 4096;
    KokkosMemoryResource *mr = &KokkosMemoryResource::singleton;
    // The fixture and its output live in kernel-accessible memory, as the
    // integrator does.
    Allocator alloc(mr);
    LaunchFixture *f = alloc.new_object<LaunchFixture>();
    f->out = (int *)mr->allocate(n * sizeof(int), 64);

    f->Run(n);
    KokkosFence();  // no-op unless --kokkos; the explicit fence below is what counts
    Kokkos::fence();

    for (int i = 0; i < n; ++i)
        ASSERT_EQ(7 * i, f->out[i]) << i;

    mr->deallocate(f->out, n * sizeof(int), 64);
    alloc.delete_object(f);

}

// Many kernel threads push into one queue: every push must get a distinct slot
// and the final size must count all of them.
TEST(KokkosWorkQueue, ConcurrentPushGetsDistinctSlots) {
    EnsureKokkosInitialized();

    constexpr int n = 1 << 16;
    Allocator alloc(&KokkosMemoryResource::singleton);
    WorkQueue<RayWorkItem> queue(n, alloc);
    WorkQueue<RayWorkItem> *q = &queue;
    EXPECT_EQ(0, q->Size());

    KokkosParallelFor("push", n, KOKKOS_LAMBDA(int i) {
        RayWorkItem w;
        w.pixelIndex = i;
        q->Push(w);
    });
    Kokkos::fence();

    ASSERT_EQ(n, q->Size());
    std::vector<char> seen(n, 0);
    for (int i = 0; i < n; ++i) {
        RayWorkItem stored = (*q)[i];
        int pixel = stored.pixelIndex;
        ASSERT_GE(pixel, 0);
        ASSERT_LT(pixel, n);
        ASSERT_EQ(0, seen[pixel]) << "pixel " << pixel << " stored twice";
        seen[pixel] = 1;
    }

    q->Reset();
    EXPECT_EQ(0, q->Size());
}

#endif  // PBRT_USE_KOKKOS
