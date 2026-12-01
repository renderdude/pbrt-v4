// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/kokkos/bvh.h>
#include <pbrt/kokkos/memory.h>
#include <pbrt/kokkos/test_util.h>
#include <pbrt/shapes.h>
#include <pbrt/util/rng.h>
#include <pbrt/wavefront/kokkos_launch.h>

#include <Kokkos_Core.hpp>

#include <vector>

using namespace pbrt;

namespace {

struct Tri {
    Point3f p[3];
};

std::vector<Tri> RandomTriangles(int n, RNG &rng) {
    std::vector<Tri> tris(n);
    for (Tri &t : tris) {
        Point3f c(rng.Uniform<Float>() * 10, rng.Uniform<Float>() * 10,
                  rng.Uniform<Float>() * 10);
        for (int k = 0; k < 3; ++k)
            t.p[k] = c + Vector3f(rng.Uniform<Float>(), rng.Uniform<Float>(),
                                  rng.Uniform<Float>());
    }
    return tris;
}

std::vector<Bounds3f> BoundsOf(const std::vector<Tri> &tris) {
    std::vector<Bounds3f> b;
    for (const Tri &t : tris)
        b.push_back(Union(Bounds3f(t.p[0], t.p[1]), t.p[2]));
    return b;
}

struct Result {
    int hitIndex;
    Float t;
    int anyHit;
};

}  // namespace

// nvcc does not allow an extended lambda inside gtest's private TestBody(),
// so the kernel launch lives in a free function.
void TraverseAllRays(const KokkosBVH &bvh, const Tri *tris, const Ray *rays,
                     Result *results, int nRays) {
    KokkosParallelFor(
        "bvh test", nRays, KOKKOS_LAMBDA(int i) {
            const Ray &ray = rays[i];
            Result r{-1, Infinity, 0};
            auto leaf = [&](int index, Float *tMax) {
                pstd::optional<TriangleIntersection> ti = IntersectTriangle(
                    ray, *tMax, tris[index].p[0], tris[index].p[1], tris[index].p[2]);
                if (!ti)
                    return false;
                *tMax = ti->t;
                r.hitIndex = index;
                r.t = ti->t;
                return true;
            };
            Float tMax = Infinity;
            bvh.Traverse(ray, &tMax, false, leaf);

            // Any-hit uses its own leaf test so it does not touch the closest hit.
            Float tAny = Infinity;
            r.anyHit = bvh.Traverse(ray, &tAny, true, [&](int index, Float *tMaxAny) {
                pstd::optional<TriangleIntersection> ti = IntersectTriangle(
                    ray, *tMaxAny, tris[index].p[0], tris[index].p[1], tris[index].p[2]);
                if (!ti)
                    return false;
                *tMaxAny = ti->t;
                return true;
            });
            results[i] = r;
        });
}

// Traversal in a kernel must agree with testing every triangle.
TEST(KokkosBVH, MatchesBruteForce) {
    EnsureKokkosInitialized();
    RNG rng(7);

    for (int maxPrims : {1, 4}) {
        for (int nTris : {1, 2, 3, 100, 5000}) {
            std::vector<Tri> hostTris = RandomTriangles(nTris, rng);
            std::vector<Bounds3f> bounds = BoundsOf(hostTris);

            Allocator alloc(&KokkosMemoryResource::singleton);
            Tri *tris = alloc.allocate_object<Tri>(nTris);
            std::copy(hostTris.begin(), hostTris.end(), tris);
            KokkosBVH bvh = KokkosBVH::Build(bounds, maxPrims, alloc);
            ASSERT_FALSE(bvh.Empty());
            EXPECT_LT(bvh.MaxDepth(), 64);
            EXPECT_EQ(nTris, bvh.PrimitiveCount());

            constexpr int nRays = 4000;
            std::vector<Ray> hostRays(nRays);
            for (Ray &r : hostRays) {
                Point3f o(rng.Uniform<Float>() * 14 - 2, rng.Uniform<Float>() * 14 - 2,
                          rng.Uniform<Float>() * 14 - 2);
                Point3f target(rng.Uniform<Float>() * 10, rng.Uniform<Float>() * 10,
                               rng.Uniform<Float>() * 10);
                r = Ray(o, Normalize(target - o));
            }
            Ray *rays = alloc.allocate_object<Ray>(nRays);
            std::copy(hostRays.begin(), hostRays.end(), rays);
            Result *results = alloc.allocate_object<Result>(nRays);

            TraverseAllRays(bvh, tris, rays, results, nRays);
            Kokkos::fence();

            int nHit = 0, nIndexMismatch = 0;
            for (int i = 0; i < nRays; ++i) {
                Float bestT = Infinity;
                int best = -1;
                for (int j = 0; j < nTris; ++j) {
                    auto ti = IntersectTriangle(hostRays[i], bestT, hostTris[j].p[0],
                                                hostTris[j].p[1], hostTris[j].p[2]);
                    if (ti) {
                        bestT = ti->t;
                        best = j;
                    }
                }
                // The any-hit query reports a hit exactly when one exists.
                ASSERT_EQ(best >= 0, results[i].anyHit != 0) << "ray " << i;
                // Closest-hit distance is the brute-force minimum.
                ASSERT_EQ(best >= 0, results[i].hitIndex >= 0) << "ray " << i;
                if (best >= 0) {
                    ++nHit;
#ifdef KOKKOS_ENABLE_CUDA
                    // The device rounds IntersectTriangle slightly differently from
                    // the host (about 5e-6 relative at worst over these rays).
                    ASSERT_NEAR(bestT, results[i].t, 1e-5f * bestT) << "ray " << i;
#else
                    ASSERT_EQ(bestT, results[i].t) << "ray " << i;
#endif
                    // Coincident triangles may tie; the distance still matches.
                    nIndexMismatch += (best != results[i].hitIndex);
                }
            }
            EXPECT_EQ(0, nIndexMismatch) << "maxPrims " << maxPrims << " tris " << nTris;
            if (nTris >= 100)
                EXPECT_GT(nHit, 0);
        }
    }
}

TEST(KokkosBVH, EmptyAndDegenerate) {
    EnsureKokkosInitialized();
    Allocator alloc(&KokkosMemoryResource::singleton);

    KokkosBVH empty = KokkosBVH::Build({}, 4, alloc);
    EXPECT_TRUE(empty.Empty());
    Float tMax = Infinity;
    EXPECT_FALSE(empty.Traverse(Ray(Point3f(0, 0, 0), Vector3f(0, 0, 1)), &tMax, false,
                                [](int, Float *) { return true; }));

    // Many identical boxes: all centroids coincide, so leaves must still respect
    // the primitive limit and the tree must stay shallow.
    std::vector<Bounds3f> same(1000, Bounds3f(Point3f(0, 0, 0), Point3f(1, 1, 1)));
    KokkosBVH bvh = KokkosBVH::Build(same, 4, alloc);
    EXPECT_EQ(1000, bvh.PrimitiveCount());
    EXPECT_LT(bvh.MaxDepth(), 64);
    int visited = 0;
    Float t = Infinity;
    bvh.Traverse(Ray(Point3f(.5f, .5f, -1), Vector3f(0, 0, 1)), &t, false,
                 [&](int, Float *) {
                     ++visited;
                     return false;
                 });
    EXPECT_EQ(1000, visited);
}

#endif  // PBRT_USE_KOKKOS
