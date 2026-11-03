// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/kokkos/memory.h>
#include <pbrt/kokkos/test_util.h>
#include <pbrt/wavefront/kokkos_launch.h>

#include <Kokkos_Core.hpp>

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

#endif  // PBRT_USE_KOKKOS
