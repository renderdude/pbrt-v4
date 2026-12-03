// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <pbrt/kokkos/aggregate.h>

#ifdef PBRT_USE_KOKKOS

#include <pbrt/kokkos/memory.h>
#include <pbrt/shapes.h>
#include <pbrt/textures.h>
#include <pbrt/util/error.h>
#include <pbrt/util/file.h>
#include <pbrt/util/loopsubdiv.h>
#include <pbrt/util/memory.h>
#include <pbrt/util/mesh.h>
#include <pbrt/util/parallel.h>
#include <pbrt/wavefront/intersect.h>
#include <pbrt/wavefront/kokkos_launch.h>

namespace pbrt {

namespace {

// These three mirror the static helpers of the same names in
// gpu/optix/aggregate.cpp, which is compiled only with CUDA and OptiX.
Material GetMaterial(const ShapeSceneEntity &shape,
                     const std::map<std::string, Material> &namedMaterials,
                     const std::vector<Material> &materials) {
    if (!shape.materialName.empty()) {
        auto iter = namedMaterials.find(shape.materialName);
        if (iter == namedMaterials.end())
            ErrorExit(&shape.loc, "%s: material not defined", shape.materialName);
        return iter->second;
    }
    CHECK_NE(shape.materialIndex, -1);
    return materials[shape.materialIndex];
}

MediumInterface *GetMediumInterface(const ShapeSceneEntity &shape,
                                    const std::map<std::string, Medium> &media,
                                    Allocator alloc) {
    if (shape.insideMedium.empty() && shape.outsideMedium.empty())
        return nullptr;

    auto getMedium = [&](const std::string &name) -> Medium {
        if (name.empty())
            return nullptr;
        auto iter = media.find(name);
        if (iter == media.end())
            ErrorExit(&shape.loc, "%s: medium not defined", name);
        return iter->second;
    };
    return alloc.new_object<MediumInterface>(getMedium(shape.insideMedium),
                                             getMedium(shape.outsideMedium));
}

// Counterpart of getAlphaTexture() in gpu/optix/aggregate.cpp. Where that one warns
// and ignores a texture that BasicTextureEvaluator cannot evaluate, this one stops:
// silently rendering a cut-out surface as opaque would make the images differ.
FloatTexture GetAlphaTexture(const ShapeSceneEntity &shape,
                             const std::map<std::string, FloatTexture> &floatTextures,
                             Allocator alloc) {
    FloatTexture alphaTexture;
    std::string alphaTexName = shape.parameters.GetTexture("alpha");
    if (alphaTexName.empty()) {
        if (Float alpha = shape.parameters.GetOneFloat("alpha", 1.f); alpha < 1.f)
            alphaTexture = alloc.new_object<FloatConstantTexture>(alpha);
        else
            return nullptr;
    } else {
        auto iter = floatTextures.find(alphaTexName);
        if (iter == floatTextures.end())
            ErrorExit(&shape.loc, "%s: alpha texture not defined.", alphaTexName);
        alphaTexture = iter->second;
    }
    if (!BasicTextureEvaluator().CanEvaluate({alphaTexture}, {}))
        ErrorExit(&shape.loc,
                  "%s: alpha texture is too complex for the Kokkos aggregate "
                  "(BasicTextureEvaluator cannot evaluate it).",
                  alphaTexName);
    return alphaTexture;
}

TriangleMesh *CreateTriangleMesh(const ShapeSceneEntity &shape, Allocator alloc) {
    if (shape.name == "trianglemesh")
        return Triangle::CreateMesh(shape.renderFromObject, shape.reverseOrientation,
                                    shape.parameters, &shape.loc, alloc);

    if (shape.name == "loopsubdiv") {
        int nLevels = shape.parameters.GetOneInt("levels", 3);
        std::vector<int> vertexIndices = shape.parameters.GetIntArray("indices");
        if (vertexIndices.empty())
            ErrorExit(&shape.loc, "Vertex indices \"indices\" not provided for "
                                  "LoopSubdiv shape.");
        std::vector<Point3f> P = shape.parameters.GetPoint3fArray("P");
        if (P.empty())
            ErrorExit(&shape.loc, "Vertex positions \"P\" not provided for "
                                  "LoopSubdiv shape.");
        return LoopSubdivide(shape.renderFromObject, shape.reverseOrientation, nLevels,
                             vertexIndices, P, alloc);
    }

    CHECK_EQ(shape.name, "plymesh");
    std::string filename = ResolveFilename(shape.parameters.GetOneString("filename", ""));
    if (filename.empty())
        ErrorExit(&shape.loc, "plymesh: \"filename\" must be provided.");
    if (!shape.parameters.GetTexture("displacement").empty())
        ErrorExit(&shape.loc, "plymesh: displacement is not yet supported by the Kokkos "
                              "aggregate.");
    TriQuadMesh plyMesh = TriQuadMesh::ReadPLY(filename);
    plyMesh.ConvertToOnlyTriangles();
    if (!plyMesh.quadIndices.empty() && shape.lightIndex != -1)
        ErrorExit(&shape.loc, "%s: PLY file being used as an area light has quads--this "
                              "is currently unsupported.",
                  filename);
    return alloc.new_object<TriangleMesh>(
        *shape.renderFromObject, shape.reverseOrientation, plyMesh.triIndices, plyMesh.p,
        std::vector<Vector3f>(), plyMesh.n, plyMesh.uv, plyMesh.faceIndices, alloc);
}

}  // namespace

KokkosAggregate::KokkosAggregate(
    BasicScene &scene, NamedTextures &textures,
    const std::map<int, pstd::vector<Light> *> &shapeIndexToAreaLights,
    const std::map<std::string, Medium> &media,
    const std::map<std::string, pbrt::Material> &namedMaterials,
    const std::vector<pbrt::Material> &materials) {
    if (!scene.instanceDefinitions.empty() || !scene.instances.empty())
        ErrorExit("The Kokkos aggregate does not yet support object instancing.");
    if (!scene.animatedShapes.empty())
        Warning("Ignoring %d animated shapes.", scene.animatedShapes.size());

    Allocator alloc(KernelAccessibleResource());

    // Build one mesh and record per triangle mesh shape.
    std::vector<KokkosTriangleRecord> hostRecords;
    std::vector<int> recordShape;
    for (size_t shapeIndex = 0; shapeIndex < scene.shapes.size(); ++shapeIndex) {
        const ShapeSceneEntity &shape = scene.shapes[shapeIndex];
        if (shape.name != "trianglemesh" && shape.name != "plymesh" &&
            shape.name != "loopsubdiv")
            ErrorExit(&shape.loc,
                      "%s: shape is not yet supported by the Kokkos aggregate "
                      "(triangle meshes only).",
                      shape.name);
        TriangleMesh *mesh = CreateTriangleMesh(shape, alloc);
        CHECK(mesh != nullptr);
        FloatTexture alphaTexture = GetAlphaTexture(shape, textures.floatTextures, alloc);
        shape.parameters.ReportUnused();

        KokkosTriangleRecord rec;
        rec.mesh = mesh;
        rec.alphaTexture = alphaTexture;
        rec.material = GetMaterial(shape, namedMaterials, materials);
        rec.areaLights = {};
        if (shape.lightIndex != -1) {
            if (!rec.material)
                Warning(&shape.loc, "Ignoring area light specification for shape "
                                    "with \"interface\" material.");
            else {
                auto iter = shapeIndexToAreaLights.find(int(shapeIndex));
                CHECK(iter != shapeIndexToAreaLights.end());
                CHECK_EQ(iter->second->size(), mesh->nTriangles);
                rec.areaLights = pstd::MakeSpan(*iter->second);
            }
        }
        rec.mediumInterface = GetMediumInterface(shape, media, alloc);
        hostRecords.push_back(rec);
    }

    // Flatten: one BVH over every triangle of every mesh.
    size_t nTriangles = 0;
    for (const KokkosTriangleRecord &rec : hostRecords)
        nTriangles += rec.mesh->nTriangles;
    CHECK_LT(nTriangles, size_t(1) << 31);

    KokkosTriangleRecord *recs =
        alloc.allocate_object<KokkosTriangleRecord>(hostRecords.size());
    int *recordOfPrim = alloc.allocate_object<int>(nTriangles);
    int *triangleOfPrim = alloc.allocate_object<int>(nTriangles);
    std::vector<Bounds3f> bounds(nTriangles);
    size_t prim = 0;
    for (size_t r = 0; r < hostRecords.size(); ++r) {
        recs[r] = hostRecords[r];
        const TriangleMesh *mesh = hostRecords[r].mesh;
        for (int t = 0; t < mesh->nTriangles; ++t, ++prim) {
            const int *v = &mesh->vertexIndices[3 * t];
            bounds[prim] = Union(Bounds3f(mesh->p[v[0]], mesh->p[v[1]]), mesh->p[v[2]]);
            recordOfPrim[prim] = int(r);
            triangleOfPrim[prim] = t;
        }
    }

    bvh = KokkosBVH::Build(bounds, 4, alloc);
    records = recs;
    primRecord = recordOfPrim;
    primTriangle = triangleOfPrim;
}

namespace {

// The result of a closest-hit query.
struct TriangleHit {
    int record = -1;
    int triangle = -1;
    TriangleIntersection ti;
};

// Intersect _ray_ with one triangle, then apply the record's alpha texture. This is
// the stochastic test of GeometricPrimitive::Intersect(), with the same random
// number; a hit it rejects is skipped, and the traversal goes on with the same ray.
PBRT_CPU_GPU inline pstd::optional<TriangleIntersection> IntersectTriangleWithAlpha(
    const KokkosTriangleRecord &rec, int triangle, const Ray &ray, Float tMax) {
    const int *v = &rec.mesh->vertexIndices[3 * triangle];
    pstd::optional<TriangleIntersection> ti = IntersectTriangle(
        ray, tMax, rec.mesh->p[v[0]], rec.mesh->p[v[1]], rec.mesh->p[v[2]]);
    if (!ti || !rec.alphaTexture)
        return ti;

    SurfaceInteraction intr =
        Triangle::InteractionFromIntersection(rec.mesh, triangle, *ti, ray.time, -ray.d);
    Float a = BasicTextureEvaluator()(rec.alphaTexture, intr);
    if (a >= 1)
        return ti;
    Float u = (a <= 0) ? 1.f : HashFloat(ray.o, ray.d, ti->t);
    if (u > a)
        return {};
    return ti;
}

// Closest hit of _ray_ in (0, *tMax) over every triangle; updates *tMax.
PBRT_CPU_GPU inline bool ClosestTriangleHit(const KokkosBVH &bvh,
                                            const KokkosTriangleRecord *records,
                                            const int *primRecord,
                                            const int *primTriangle, const Ray &ray,
                                            Float *tMax, TriangleHit *hit) {
    return bvh.Traverse(ray, tMax, false, [&](int prim, Float *tMaxPtr) {
        pstd::optional<TriangleIntersection> ti = IntersectTriangleWithAlpha(
            records[primRecord[prim]], primTriangle[prim], ray, *tMaxPtr);
        if (!ti)
            return false;
        *tMaxPtr = ti->t;
        hit->record = primRecord[prim];
        hit->triangle = primTriangle[prim];
        hit->ti = *ti;
        return true;
    });
}

// The SurfaceInteraction for a hit, with the record's material, area light and
// medium interface filled in as the OptiX closest-hit programs do.
PBRT_CPU_GPU inline SurfaceInteraction TriangleHitInteraction(
    const KokkosTriangleRecord *records, const TriangleHit &hit, const Ray &ray) {
    const KokkosTriangleRecord &rec = records[hit.record];
    SurfaceInteraction intr = Triangle::InteractionFromIntersection(
        rec.mesh, hit.triangle, hit.ti, ray.time, -ray.d);
    if (rec.mediumInterface && rec.mediumInterface->IsMediumTransition())
        intr.mediumInterface = rec.mediumInterface;
    intr.material = rec.material;
    if (!rec.areaLights.empty())
        intr.areaLight = rec.areaLights[hit.triangle];
    return intr;
}

}  // namespace

void KokkosAggregate::IntersectClosest(int maxRays, const RayQueue *rayQueue,
                                       EscapedRayQueue *escapedRayQueue,
                                       HitAreaLightQueue *hitAreaLightQueue,
                                       MaterialEvalQueue *basicEvalMaterialQueue,
                                       MaterialEvalQueue *universalEvalMaterialQueue,
                                       MediumSampleQueue *mediumSampleQueue,
                                       RayQueue *nextRayQueue) const {
    // Copy what the kernel needs so that it does not capture *this*.
    KokkosBVH bvh = this->bvh;
    const KokkosTriangleRecord *records = this->records;
    const int *primRecord = this->primRecord, *primTriangle = this->primTriangle;

    KokkosParallelFor(
        "Kokkos trace closest hit rays", maxRays, [=] PBRT_CPU_GPU(int index) {
            if (index >= rayQueue->Size())
                return;
            const RayWorkItem r = (*rayQueue)[index];
            const Ray ray = r.ray;

            TriangleHit hit;
            Float tMax = Infinity;
            ClosestTriangleHit(bvh, records, primRecord, primTriangle, ray, &tMax, &hit);

            if (hit.record < 0) {
                EnqueueWorkAfterMiss(r, mediumSampleQueue, escapedRayQueue);
                return;
            }

            SurfaceInteraction intr = TriangleHitInteraction(records, hit, ray);

            EnqueueWorkAfterIntersection(r, ray.medium, tMax, intr, mediumSampleQueue,
                                         nextRayQueue, hitAreaLightQueue,
                                         basicEvalMaterialQueue,
                                         universalEvalMaterialQueue);
        });
}

void KokkosAggregate::IntersectShadow(int maxRays, ShadowRayQueue *shadowRayQueue,
                                      SOA<PixelSampleState> *pixelSampleState) const {
    KokkosBVH bvh = this->bvh;
    const KokkosTriangleRecord *records = this->records;
    const int *primRecord = this->primRecord, *primTriangle = this->primTriangle;

    KokkosParallelFor(
        "Kokkos trace shadow rays", maxRays, [=] PBRT_CPU_GPU(int index) {
            if (index >= shadowRayQueue->Size())
                return;
            const ShadowRayWorkItem w = (*shadowRayQueue)[index];

            Float tMax = w.tMax;
            bool hit = bvh.Traverse(w.ray, &tMax, true, [&](int prim, Float *tMaxPtr) {
                pstd::optional<TriangleIntersection> ti = IntersectTriangleWithAlpha(
                    records[primRecord[prim]], primTriangle[prim], w.ray, *tMaxPtr);
                if (!ti)
                    return false;
                *tMaxPtr = ti->t;
                return true;
            });
            RecordShadowRayResult(w, pixelSampleState, hit);
        });
}

void KokkosAggregate::IntersectShadowTr(int maxRays, ShadowRayQueue *shadowRayQueue,
                                        SOA<PixelSampleState> *pixelSampleState) const {
    KokkosBVH bvh = this->bvh;
    const KokkosTriangleRecord *records = this->records;
    const int *primRecord = this->primRecord, *primTriangle = this->primTriangle;

    KokkosParallelFor(
        "Kokkos trace shadow Tr rays", maxRays, [=] PBRT_CPU_GPU(int index) {
            if (index >= shadowRayQueue->Size())
                return;
            const ShadowRayWorkItem w = (*shadowRayQueue)[index];

            // As in CPUAggregate: the last hit is kept so that the continuation ray
            // can be spawned from it.
            SurfaceInteraction intr;
            TraceTransmittance(
                w, pixelSampleState,
                [&](Ray ray, Float tMax) -> TransmittanceTraceResult {
                    TriangleHit hit;
                    ClosestTriangleHit(bvh, records, primRecord, primTriangle, ray, &tMax,
                                       &hit);
                    if (hit.record < 0)
                        return TransmittanceTraceResult{false, Point3f(), Material()};
                    intr = TriangleHitInteraction(records, hit, ray);
                    return TransmittanceTraceResult{true, intr.p(), intr.material};
                },
                [&](Point3f p) -> Ray { return intr.SpawnRayTo(p); });
        });
}

void KokkosAggregate::IntersectOneRandom(
    int maxRays, SubsurfaceScatterQueue *subsurfaceScatterQueue) const {
    KokkosBVH bvh = this->bvh;
    const KokkosTriangleRecord *records = this->records;
    const int *primRecord = this->primRecord, *primTriangle = this->primTriangle;

    KokkosParallelFor(
        "Kokkos trace random hit rays", maxRays, [=] PBRT_CPU_GPU(int index) {
            if (index >= subsurfaceScatterQueue->Size())
                return;
            const SubsurfaceScatterWorkItem &w = (*subsurfaceScatterQueue)[index];
            uint64_t seed = Hash(w.p0, w.p1);

            // As in CPUAggregate::IntersectOneRandom().
            WeightedReservoirSampler<SubsurfaceInteraction> wrs(seed);
            Interaction base(w.p0, 0.f /* FIXME time */, Medium());
            while (true) {
                Ray r = base.SpawnRayTo(w.p1);
                if (r.d == Vector3f(0, 0, 0))
                    break;
                TriangleHit hit;
                Float tMax = 1;
                ClosestTriangleHit(bvh, records, primRecord, primTriangle, r, &tMax,
                                   &hit);
                if (hit.record < 0)
                    break;
                SurfaceInteraction intr = TriangleHitInteraction(records, hit, r);
                base = intr;
                if (intr.material == w.material)
                    wrs.Add(SubsurfaceInteraction(intr), 1.f);
            }

            if (wrs.HasSample()) {
                subsurfaceScatterQueue->reservoirPDF[index] = wrs.SampleProbability();
                subsurfaceScatterQueue->ssi[index] = wrs.GetSample();
            } else
                subsurfaceScatterQueue->reservoirPDF[index] = 0;
        });
}

}  // namespace pbrt

#endif  // PBRT_USE_KOKKOS
