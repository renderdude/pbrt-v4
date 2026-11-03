// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_KOKKOS_TEST_UTIL_H
#define PBRT_KOKKOS_TEST_UTIL_H

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <Kokkos_Core.hpp>

#include <cstdlib>

namespace pbrt {

// pbrt_test does not use --kokkos, and Kokkos can be initialized only once per
// process, so tests share one initialization that is finalized at exit.
inline void EnsureKokkosInitialized() {
    static const bool initialized = [] {
        if (!Kokkos::is_initialized()) {
            // The Threads backend defaults to one thread; the tests need
            // concurrency to mean anything.
            Kokkos::InitializationSettings settings;
            settings.set_num_threads(4);
            Kokkos::initialize(settings);
            std::atexit([] {
                if (Kokkos::is_initialized() && !Kokkos::is_finalized())
                    Kokkos::finalize();
            });
        }
        return true;
    }();
    (void)initialized;
}

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS

#endif  // PBRT_KOKKOS_TEST_UTIL_H
