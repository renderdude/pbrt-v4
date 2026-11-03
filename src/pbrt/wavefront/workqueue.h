// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_WAVEFRONT_WORKQUEUE_H
#define PBRT_WAVEFRONT_WORKQUEUE_H

#include <pbrt/pbrt.h>

#include <pbrt/options.h>
#ifdef PBRT_BUILD_GPU_RENDERER
#include <pbrt/gpu/util.h>
#endif  // PBRT_BUILD_GPU_RENDERER
#include <pbrt/util/parallel.h>
#include <pbrt/util/pstd.h>
#include <pbrt/wavefront/kokkos_launch.h>

#include <atomic>
#include <utility>

#ifdef __CUDACC__

#ifdef PBRT_IS_WINDOWS
#if (__CUDA_ARCH__ < 700)
#define PBRT_USE_LEGACY_CUDA_ATOMICS
#endif
#else
#if (__CUDA_ARCH__ < 600)
#define PBRT_USE_LEGACY_CUDA_ATOMICS
#endif
#endif  // PBRT_IS_WINDOWS

#ifndef PBRT_USE_LEGACY_CUDA_ATOMICS
#include <cuda/atomic>
#endif

#endif  // __CUDACC__

// With Kokkos (and not the OptiX renderer, which keeps its own CUDA atomics), the
// queue size is a plain int updated with Kokkos atomics, so the same code is valid
// on host and device backends.
#if defined(PBRT_USE_KOKKOS) && !defined(PBRT_BUILD_GPU_RENDERER)
#define PBRT_WORKQUEUE_KOKKOS_ATOMICS
#endif

namespace pbrt {

// WorkQueue Definition
template <typename WorkItem>
class WorkQueue : public SOA<WorkItem> {
  public:
    // WorkQueue Public Methods
    WorkQueue() = default;
    WorkQueue(int n, Allocator alloc) : SOA<WorkItem>(n, alloc) {}
    WorkQueue &operator=(const WorkQueue &w) {
        SOA<WorkItem>::operator=(w);
#if defined(PBRT_WORKQUEUE_KOKKOS_ATOMICS)
        size = w.size;
#elif defined(PBRT_IS_GPU_CODE) && defined(PBRT_USE_LEGACY_CUDA_ATOMICS)
        size = w.size;
#else
        size.store(w.size.load());
#endif
        return *this;
    }

    PBRT_CPU_GPU
    int Size() const {
#if defined(PBRT_WORKQUEUE_KOKKOS_ATOMICS)
        return Kokkos::atomic_load(&size);
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
        return size;
#else
        return size.load(cuda::std::memory_order_relaxed);
#endif
#else
        return size.load(std::memory_order_relaxed);
#endif
    }
    PBRT_CPU_GPU
    void Reset() {
#if defined(PBRT_WORKQUEUE_KOKKOS_ATOMICS)
        Kokkos::atomic_store(&size, 0);
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
        size = 0;
#else
        size.store(0, cuda::std::memory_order_relaxed);
#endif
#else
        size.store(0, std::memory_order_relaxed);
#endif
    }

    PBRT_CPU_GPU
    int Push(WorkItem w) {
        int index = AllocateEntry();
        (*this)[index] = w;
        return index;
    }

  protected:
    // WorkQueue Protected Methods
    PBRT_CPU_GPU
    int AllocateEntry() {
#if defined(PBRT_WORKQUEUE_KOKKOS_ATOMICS)
        return Kokkos::atomic_fetch_add(&size, 1);
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
        return atomicAdd(&size, 1);
#else
        return size.fetch_add(1, cuda::std::memory_order_relaxed);
#endif
#else
        return size.fetch_add(1, std::memory_order_relaxed);
#endif
    }

  private:
    // WorkQueue Private Members
#if defined(PBRT_WORKQUEUE_KOKKOS_ATOMICS)
    int size = 0;
#elif defined(PBRT_IS_GPU_CODE)
#ifdef PBRT_USE_LEGACY_CUDA_ATOMICS
    int size = 0;
#else
    cuda::atomic<int, cuda::thread_scope_device> size{0};
#endif
#else
    std::atomic<int> size{0};
#endif  // PBRT_IS_GPU_CODE
};

// WorkQueue Inline Functions
template <typename F, typename WorkItem>
void ForAllQueued(const char *desc, const WorkQueue<WorkItem> *q, int maxQueued,
                  F &&func) {
    if (Options->useGPU) {
        // Launch GPU threads to process _q_ using _func_
#ifdef PBRT_BUILD_GPU_RENDERER
        GPUParallelFor(desc, maxQueued, [=] PBRT_GPU(int index) mutable {
            if (index >= q->Size())
                return;
            func((*q)[index]);
        });
#else
        LOG_FATAL("Options->useGPU was set without PBRT_BUILD_GPU_RENDERER enabled");
#endif

    } else if (Options->useKokkos) {
#ifdef PBRT_USE_KOKKOS
        // As for the GPU: launch for the maximum queue size and test _q_'s size
        // in the kernel, so the host never reads it between launches.
        KokkosParallelFor(desc, maxQueued, [=] PBRT_CPU_GPU(int index) mutable {
            if (index >= q->Size())
                return;
            func((*q)[index]);
        });
#else
        LOG_FATAL("Options->useKokkos was set without PBRT_USE_KOKKOS enabled");
#endif
    } else {
        // Process _q_ using _func_ with CPU threads
        LOG_VERBOSE("CPU launch: %s", desc);
        ParallelFor(0, q->Size(), [&](int index) { func((*q)[index]); });
    }
}

// MultiWorkQueue Definition
template <typename T>
class MultiWorkQueue;

template <typename... Ts>
class MultiWorkQueue<TypePack<Ts...>> {
  public:
    // MultiWorkQueue Public Methods
    template <typename T>
    PBRT_CPU_GPU WorkQueue<T> *Get() {
        return &pstd::get<WorkQueue<T>>(queues);
    }

    MultiWorkQueue(int n, Allocator alloc, pstd::span<const bool> haveType) {
        int index = 0;
        ((*Get<Ts>() = WorkQueue<Ts>(haveType[index++] ? n : 1, alloc)), ...);
    }

    template <typename T>
    PBRT_CPU_GPU int Size() const {
        return Get<T>()->Size();
    }
    template <typename T>
    PBRT_CPU_GPU int Push(const T &value) {
        return Get<T>()->Push(value);
    }

    PBRT_CPU_GPU
    void Reset() { (Get<Ts>()->Reset(), ...); }

  private:
    // MultiWorkQueue Private Members
    pstd::tuple<WorkQueue<Ts>...> queues;
};

}  // namespace pbrt

#endif  // PBRT_WAVEFRONT_WORKQUEUE_H
