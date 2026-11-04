// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_KOKKOS_BVH_H
#define PBRT_KOKKOS_BVH_H

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/ray.h>
#include <pbrt/util/pstd.h>
#include <pbrt/util/vecmath.h>

#include <cstdint>

namespace pbrt {

// A binary BVH over axis-aligned boxes, stored as flat arrays with no pointers
// into host objects, so that it can be traversed inside Kokkos kernels. It knows
// nothing about what the boxes contain: the caller supplies the leaf test.
struct alignas(32) KokkosBVHNode {
    Bounds3f bounds;
    // Leaf: first slot in the ordered primitive list. Interior: index of the
    // second child (the first child is the next node).
    int offset;
    uint16_t nPrimitives;  // 0 for an interior node
    uint8_t axis;          // interior node: split axis
};

class KokkosBVH {
  public:
    KokkosBVH() = default;

    // Builds a BVH over _bounds_ (one box per primitive) with a binned SAH.
    // Storage comes from _alloc_, which must give kernel-accessible memory.
    static KokkosBVH Build(pstd::span<const Bounds3f> bounds, int maxPrimsInNode,
                           Allocator alloc);

    PBRT_CPU_GPU
    Bounds3f Bounds() const { return nodes ? nodes[0].bounds : Bounds3f(); }
    PBRT_CPU_GPU
    bool Empty() const { return nodes == nullptr; }

    int NodeCount() const { return nNodes; }
    int PrimitiveCount() const { return nPrimitives; }
    int MaxDepth() const { return maxDepth; }

    // Visits the leaves a ray can reach, nearest-first along the split axes.
    // _leaf(i, &tMax)_ tests the primitive whose box was number _i_ in the array
    // passed to Build(), and returns true if it was hit closer than *tMax and
    // lowered *tMax to the hit distance. With _anyHit_ the traversal stops at
    // the first such hit. Returns whether anything was hit.
    template <typename F>
    PBRT_CPU_GPU bool Traverse(const Ray &ray, Float *tMax, bool anyHit, F &&leaf) const;

  private:
    const KokkosBVHNode *nodes = nullptr;
    const int *primIndices = nullptr;
    int nNodes = 0, nPrimitives = 0, maxDepth = 0;
};

template <typename F>
PBRT_CPU_GPU inline bool KokkosBVH::Traverse(const Ray &ray, Float *tMax, bool anyHit,
                                             F &&leaf) const {
    if (!nodes)
        return false;

    Vector3f invDir(1 / ray.d.x, 1 / ray.d.y, 1 / ray.d.z);
    int dirIsNeg[3] = {int(invDir.x < 0), int(invDir.y < 0), int(invDir.z < 0)};

    // The build keeps the tree shallower than this.
    int stack[64];
    int stackSize = 0, current = 0;
    bool hit = false;
    while (true) {
        const KokkosBVHNode &node = nodes[current];
        if (node.bounds.IntersectP(ray.o, ray.d, *tMax, invDir, dirIsNeg)) {
            if (node.nPrimitives > 0) {
                for (int i = 0; i < node.nPrimitives; ++i) {
                    if (leaf(primIndices[node.offset + i], tMax)) {
                        hit = true;
                        if (anyHit)
                            return true;
                    }
                }
                if (stackSize == 0)
                    break;
                current = stack[--stackSize];
            } else if (dirIsNeg[node.axis]) {
                stack[stackSize++] = current + 1;
                current = node.offset;
            } else {
                stack[stackSize++] = node.offset;
                current = current + 1;
            }
        } else {
            if (stackSize == 0)
                break;
            current = stack[--stackSize];
        }
    }
    return hit;
}

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS

#endif  // PBRT_KOKKOS_BVH_H
