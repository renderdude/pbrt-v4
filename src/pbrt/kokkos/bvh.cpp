// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/kokkos/bvh.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/util/check.h>
#include <pbrt/util/log.h>

#include <algorithm>
#include <vector>

namespace pbrt {

namespace {

// The CPU builder (cpu/aggregates.cpp) is tied to Primitive objects and keeps its
// node type private, so this builds directly from boxes.
struct BuildItem {
    int index;
    Bounds3f bounds;
    Point3f centroid;
};

struct Bucket {
    int count = 0;
    Bounds3f bounds;
};

class Builder {
  public:
    Builder(std::vector<BuildItem> &items, int maxPrimsInNode)
        : items(items), maxPrimsInNode(maxPrimsInNode) {
        nodes.reserve(2 * items.size());
    }

    int Build(int begin, int end, int depth) {
        maxDepth = std::max(maxDepth, depth);
        int nodeIndex = int(nodes.size());
        nodes.emplace_back();

        Bounds3f bounds;
        Bounds3f centroidBounds;
        for (int i = begin; i < end; ++i) {
            bounds = Union(bounds, items[i].bounds);
            centroidBounds = Union(centroidBounds, items[i].centroid);
        }
        nodes[nodeIndex].bounds = bounds;

        int n = end - begin;
        auto makeLeaf = [&]() {
            nodes[nodeIndex].offset = begin;
            nodes[nodeIndex].nPrimitives = uint16_t(n);
            nodes[nodeIndex].axis = 0;
            return nodeIndex;
        };
        if (n == 1)
            return makeLeaf();

        int dim = centroidBounds.MaxDimension();
        int mid = (begin + end) / 2;
        auto byCentroid = [dim](const BuildItem &a, const BuildItem &b) {
            return a.centroid[dim] < b.centroid[dim];
        };

        if (centroidBounds.pMax[dim] == centroidBounds.pMin[dim]) {
            // All centroids coincide: nothing to partition on.
            if (n <= maxPrimsInNode)
                return makeLeaf();
        } else if (depth >= forceBalancedDepth || n <= 2) {
            // Keep the tree shallow enough for the fixed traversal stack.
            std::nth_element(items.begin() + begin, items.begin() + mid,
                             items.begin() + end, byCentroid);
        } else {
            // Binned SAH
            constexpr int nBuckets = 12;
            Bucket buckets[nBuckets];
            auto bucketOf = [&](const BuildItem &item) {
                int b = int(nBuckets * centroidBounds.Offset(item.centroid)[dim]);
                return std::min(b, nBuckets - 1);
            };
            for (int i = begin; i < end; ++i) {
                Bucket &b = buckets[bucketOf(items[i])];
                ++b.count;
                b.bounds = Union(b.bounds, items[i].bounds);
            }

            // Cost of splitting after each bucket (relative to the node's area)
            constexpr int nSplits = nBuckets - 1;
            Float costs[nSplits] = {};
            int countBelow = 0;
            Bounds3f boundBelow;
            for (int i = 0; i < nSplits; ++i) {
                boundBelow = Union(boundBelow, buckets[i].bounds);
                countBelow += buckets[i].count;
                costs[i] += countBelow * boundBelow.SurfaceArea();
            }
            int countAbove = 0;
            Bounds3f boundAbove;
            for (int i = nSplits; i >= 1; --i) {
                boundAbove = Union(boundAbove, buckets[i].bounds);
                countAbove += buckets[i].count;
                costs[i - 1] += countAbove * boundAbove.SurfaceArea();
            }
            int minBucket = 0;
            Float minCost = Infinity;
            for (int i = 0; i < nSplits; ++i) {
                if (costs[i] < minCost) {
                    minCost = costs[i];
                    minBucket = i;
                }
            }
            Float leafCost = n;
            minCost = 0.5f + minCost / bounds.SurfaceArea();

            if (n <= maxPrimsInNode && minCost >= leafCost)
                return makeLeaf();

            BuildItem *midPtr = std::partition(
                items.data() + begin, items.data() + end,
                [&](const BuildItem &item) { return bucketOf(item) <= minBucket; });
            mid = int(midPtr - items.data());
            if (mid == begin || mid == end) {
                // Every item fell on one side; split by count instead.
                mid = (begin + end) / 2;
                std::nth_element(items.begin() + begin, items.begin() + mid,
                                 items.begin() + end, byCentroid);
            }
        }

        Build(begin, mid, depth + 1);
        int second = Build(mid, end, depth + 1);
        nodes[nodeIndex].offset = second;
        nodes[nodeIndex].nPrimitives = 0;
        nodes[nodeIndex].axis = uint8_t(dim);
        return nodeIndex;
    }

    std::vector<KokkosBVHNode> nodes;
    int maxDepth = 0;

  private:
    // The traversal stack holds 64 entries and the deepest SAH-driven part of the
    // tree plus a balanced remainder (<= 31 more levels for 2^31 items) fits.
    static constexpr int forceBalancedDepth = 32;

    std::vector<BuildItem> &items;
    int maxPrimsInNode;
};

}  // namespace

KokkosBVH KokkosBVH::Build(pstd::span<const Bounds3f> bounds, int maxPrimsInNode,
                           Allocator alloc) {
    KokkosBVH bvh;
    if (bounds.empty())
        return bvh;
    CHECK_GE(maxPrimsInNode, 1);
    maxPrimsInNode = std::min(maxPrimsInNode, 255);

    std::vector<BuildItem> items(bounds.size());
    for (size_t i = 0; i < bounds.size(); ++i) {
        items[i].index = int(i);
        items[i].bounds = bounds[i];
        items[i].centroid = .5f * bounds[i].pMin + .5f * bounds[i].pMax;
    }

    Builder builder(items, maxPrimsInNode);
    builder.Build(0, int(items.size()), 0);
    CHECK_LT(builder.maxDepth, 64);

    KokkosBVHNode *nodes = alloc.allocate_object<KokkosBVHNode>(builder.nodes.size());
    std::copy(builder.nodes.begin(), builder.nodes.end(), nodes);
    int *indices = alloc.allocate_object<int>(items.size());
    for (size_t i = 0; i < items.size(); ++i)
        indices[i] = items[i].index;

    bvh.nodes = nodes;
    bvh.primIndices = indices;
    bvh.nNodes = int(builder.nodes.size());
    bvh.nPrimitives = int(items.size());
    bvh.maxDepth = builder.maxDepth;
    LOG_VERBOSE("Kokkos BVH: %d nodes for %d primitives, depth %d", bvh.nNodes,
                bvh.nPrimitives, bvh.maxDepth);
    return bvh;
}

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS
