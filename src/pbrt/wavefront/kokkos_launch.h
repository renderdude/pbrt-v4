// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_WAVEFRONT_KOKKOS_LAUNCH_H
#define PBRT_WAVEFRONT_KOKKOS_LAUNCH_H

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/options.h>
#include <pbrt/util/log.h>

#include <Kokkos_Core.hpp>

#include <type_traits>
#include <utility>

namespace pbrt {

namespace detail {

// Kokkos calls a functor through a const reference, but the wavefront kernels
// are mutable lambdas (as they are for GPUParallelFor), so hold a mutable copy.
template <typename F>
struct KokkosKernel {
    KOKKOS_FUNCTION void operator()(int index) const { func(index); }

    mutable F func;
};

}  // namespace detail

#ifdef KOKKOS_ENABLE_CUDA
// Without concurrent managed memory access (e.g., WSL2 and Windows) the host
// must not touch managed memory while a kernel is running, and the wavefront
// integrator reads its state on the host between launches.
inline bool KokkosWaitAfterLaunch() {
    static const bool wait = [] {
        int device = 0, concurrentAccess = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&concurrentAccess, cudaDevAttrConcurrentManagedAccess,
                               device);
        return concurrentAccess == 0;
    }();
    return wait;
}
#endif  // KOKKOS_ENABLE_CUDA

// Kokkos analogue of GPUParallelFor(): runs func(i) for i in [0, nItems).
// The launch is asynchronous with respect to the host (except as noted for
// KokkosWaitAfterLaunch()); call KokkosFence() before the host reads anything
// the kernel wrote.
template <typename F>
void KokkosParallelFor(const char *description, int nItems, F &&func) {
    LOG_VERBOSE("Kokkos launch: %s", description);
    Kokkos::parallel_for(description, Kokkos::RangePolicy<>(0, nItems),
                         detail::KokkosKernel<std::decay_t<F>>{std::forward<F>(func)});
#ifdef KOKKOS_ENABLE_CUDA
    if (KokkosWaitAfterLaunch())
        Kokkos::fence();
#endif
}

// Kokkos analogue of GPUWait(). A no-op unless --kokkos was given, since Kokkos
// is only initialized then.
inline void KokkosFence() {
    if (Options->useKokkos)
        Kokkos::fence();
}

}  // namespace pbrt

#else  // PBRT_USE_KOKKOS

namespace pbrt {

inline void KokkosFence() {}

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS

#endif  // PBRT_WAVEFRONT_KOKKOS_LAUNCH_H
