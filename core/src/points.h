// Point splats (T-95): billions of points (whitewater, foam, spray) splatted into the final
// render beside the path tracer, without a BVH. Points are read from a TLXP file, sorted
// once in Morton order, stored as 8 B (16-bit position in their chunk's box, 16-bit radius
// code) in chunks, resident on the card when they fit and streamed from pinned host memory
// otherwise. Each sample keeps the nearest point per pixel by a 64-bit atomic min of
// depth << 32 | sorted index, so the result does not depend on the order of the work.
//
// TLXP file, little endian: char magic[4] = "TLXP"; uint32 version = 1; uint64 count;
// uint32 flags (bit 0: a float radius follows each position); uint32 reserved[3];
// then count x (float x, y, z[, radius]) in object space.
#pragma once

#include <cuda_runtime.h>

#include "shared.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tlx {

struct PointCamera {
    float3 origin, lowerLeft, right, up, forward;  // as LaunchParams' cam* fields
    int ortho = 0;
    float lensRadius = 0.0f, focalDistance = 1.0f;
    int width = 0, height = 0;
};

struct PointStats {
    uint64_t count = 0;
    int resident = 0;           // 1: on the card; 0: streamed from pinned host memory
    float read_ms = 0, sort_ms = 0, encode_ms = 0, upload_ms = 0;
    float shade_ms = 0, splat_ms = 0;  // last final render
    uint32_t samples = 0;       // point samples of the last final render
    uint64_t device_bytes = 0;  // card memory the points hold (data, shade, staging)
    uint64_t host_bytes = 0;    // pinned host memory (streamed sets)
};

class Points {
public:
    static constexpr uint32_t kChunk = 8u << 20;  // points per chunk (a multiple of kPointGroup)

    Points() = default;
    ~Points();
    Points(const Points&) = delete;
    Points& operator=(const Points&) = delete;

    // Loads (or keeps, when path, transform and file time are unchanged) the set. transform:
    // object to world, 3 x 4 row major. radius: base radius (world units); albedo, opacity,
    // g: the look; samples: point samples per final render.
    void load(const std::string& path, const float* transform, float radius, const float* albedo, float opacity,
              float g, uint32_t samples);
    void clear();
    bool empty() const { return count_ == 0; }

    uint64_t count() const { return count_; }
    uint32_t numChunks() const { return uint32_t(chunks_.size()); }
    uint32_t chunkCount(uint32_t i) const { return chunks_[i].count; }
    float3 chunkMin(uint32_t i) const { return chunks_[i].min; }
    float3 chunkScale(uint32_t i) const { return chunks_[i].scale; }
    // The chunk's data on the card (resident, or copied into a staging buffer on stream).
    const uint2* chunkDevice(uint32_t i, int slot, cudaStream_t stream);
    float4* shade() { return shade_; }
    float4* unshadowed() { return unshadowed_; }
    // Before AUX_POINT_SHADE: the light visibility grid, cells about one group wide (the mean
    // longest side of a group's box), which the shade launches fill per point. The splats read
    // it trilinearly and scale each group's unshadowed light by it, so shadow edges do not
    // step at group borders.
    PointGrid prepareVisibility(cudaStream_t stream);
    float visibilityCell() const { return visCell_; }
    // After AUX_POINT_SHADE (rgb direct, w AO): AO averaged over smooth groups on each side in
    // sorted order, then, with aoDistance > 0, gathered into a hashed grid of cells aoDistance / 4
    // wide that each point sample reads trilinearly (no steps at group borders). The splats show
    // direct + albedo * ambient * AO.
    void finishShade(float3 ambient, uint32_t smooth, float aoDistance, cudaStream_t stream);
    uint64_t numGroups() const;
    float g() const { return g_; }
    float3 albedo() const { return albedo_; }
    uint32_t samples() const { return samples_; }

    // All point samples of a final render into accum (rgb: sum of point colours, w: hits),
    // width * height float4; depthMin: the path tracer's nearest first hit (float bits).
    void splat(const PointCamera& cam, const unsigned int* depthMin, float4* accum, cudaStream_t stream);
    // color, albedo (w = depth, kept): width * height float4, composited in place.
    void composite(const PointCamera& cam, const float4* accum, float4* color, float4* albedo, cudaStream_t stream);

    PointStats stats;

private:
    struct Chunk {
        uint32_t count;
        float3 min, scale;
        size_t offset;  // first point in data_ / host_
    };
    void release();

    std::string key_;
    uint64_t count_ = 0;
    std::vector<Chunk> chunks_;
    uint2* data_ = nullptr;     // resident: all chunks
    uint2* host_ = nullptr;     // streamed: all chunks, pinned
    uint2* stage_[2] = {nullptr, nullptr};
    cudaEvent_t staged_[2] = {nullptr, nullptr};
    float4* shade_ = nullptr;   // one per group: direct light, AO
    float4* shadeFinal_ = nullptr;  // one per group: the colour the splats show
    unsigned long long* fb_ = nullptr;  // kBatch frame buffers during splat
    size_t fbPixels_ = 0;
    float radius_ = 0.01f, opacity_ = 1.0f, g_ = 0.0f;
    float3 albedo_ = make_float3(0.8f, 0.8f, 0.8f);
    uint32_t samples_ = 64;
    float3 ambientAlbedo_ = make_float3(0.0f, 0.0f, 0.0f);  // albedo * ambient, set by finishShade
    // Hashed grids (pointgrid.h): AO per group, light visibility per point.
    struct GridBuf {
        unsigned long long* keys = nullptr;
        unsigned long long* sums = nullptr;
        unsigned int* counts = nullptr;
        int* overflow = nullptr;
        uint32_t capacity = 0;
        PointGrid g = {};  // g.mask 0: off
        void release();
        // Sized for about `cells` occupied cells of size h from lo, cleared on stream.
        void reset(double cells, float h, float3 lo, cudaStream_t stream);
        bool overflowed(cudaStream_t stream);
    };
    void bounds(float3& lo, float3& hi) const;
    GridBuf ao_, vis_;
    float4* unshadowed_ = nullptr;  // one per group: direct light without shadows
    float keepDirect_ = 1.0f;
    float visCell_ = 0.0f;
};

}  // namespace tlx
