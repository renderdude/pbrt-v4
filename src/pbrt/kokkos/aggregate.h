// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#ifndef PBRT_KOKKOS_AGGREGATE_H
#define PBRT_KOKKOS_AGGREGATE_H

#include <pbrt/pbrt.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/kokkos/bvh.h>
#include <pbrt/lights.h>
#include <pbrt/materials.h>
#include <pbrt/scene.h>
#include <pbrt/util/pstd.h>
#include <pbrt/wavefront/integrator.h>

#include <map>
#include <string>
#include <vector>

namespace pbrt {

// What the closest-hit code needs besides the geometry, one per triangle mesh.
// This is the analogue of the OptiX shader binding table's TriangleMeshRecord.
struct KokkosTriangleRecord {
    const TriangleMesh *mesh;
    Material material;
    FloatTexture alphaTexture;
    pstd::span<Light> areaLights;
    MediumInterface *mediumInterface;
};

// Ray intersection for the wavefront integrator that runs in Kokkos kernels over
// a flat BVH, the counterpart of OptiXAggregate. All triangle meshes share one
// BVH; per-triangle arrays map a BVH slot back to its mesh record and triangle.
class KokkosAggregate : public WavefrontAggregate {
  public:
    KokkosAggregate(BasicScene &scene, NamedTextures &textures,
                    const std::map<int, pstd::vector<Light> *> &shapeIndexToAreaLights,
                    const std::map<std::string, Medium> &media,
                    const std::map<std::string, pbrt::Material> &namedMaterials,
                    const std::vector<pbrt::Material> &materials);

    Bounds3f Bounds() const { return bvh.Bounds(); }

    void IntersectClosest(int maxRays, const RayQueue *rayQueue,
                          EscapedRayQueue *escapedRayQueue,
                          HitAreaLightQueue *hitAreaLightQueue,
                          MaterialEvalQueue *basicEvalMaterialQueue,
                          MaterialEvalQueue *universalEvalMaterialQueue,
                          MediumSampleQueue *mediumSampleQueue,
                          RayQueue *nextRayQueue) const;

    void IntersectShadow(int maxRays, ShadowRayQueue *shadowRayQueue,
                         SOA<PixelSampleState> *pixelSampleState) const;

    void IntersectShadowTr(int maxRays, ShadowRayQueue *shadowRayQueue,
                           SOA<PixelSampleState> *pixelSampleState) const;

    void IntersectOneRandom(int maxRays,
                            SubsurfaceScatterQueue *subsurfaceScatterQueue) const;

  private:
    KokkosBVH bvh;
    const KokkosTriangleRecord *records = nullptr;
    const int *primRecord = nullptr;  // BVH primitive -> index into records
    const int *primTriangle = nullptr;  // BVH primitive -> triangle in that mesh
};

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS

#endif  // PBRT_KOKKOS_AGGREGATE_H
