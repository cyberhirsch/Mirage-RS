// Point splats (T-95), see points.h.
#include "points.h"
#include "pointgrid.h"
#include "shared.h"

#include <cub/cub.cuh>

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>

namespace tlx {

namespace {

#define PTS_CHECK(x)                                                                                \
    do {                                                                                            \
        cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess)                                                                      \
            throw std::runtime_error(std::string("points: ") + cudaGetErrorString(e_) + " (" #x ")"); \
    } while (0)

constexpr int kBatch = 16;  // samples per read of the point data
constexpr int kThreads = 256;

double nowMs()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__host__ __device__ inline float3 sub(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ inline float3 add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ inline float3 mul(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__host__ __device__ inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

__device__ __forceinline__ uint32_t hashU(uint32_t a)
{
    a ^= a >> 16; a *= 0x7feb352du; a ^= a >> 15; a *= 0x846ca68bu; a ^= a >> 16;
    return a;
}
__device__ __forceinline__ float unit(uint32_t h) { return (h >> 8) * (1.0f / 16777216.0f); }

// Concentric map of the unit square to the unit disc (Shirley and Chiu).
__device__ __forceinline__ float2 disc(float a, float b)
{
    a = 2.0f * a - 1.0f;
    b = 2.0f * b - 1.0f;
    if (a == 0.0f && b == 0.0f)
        return make_float2(0.0f, 0.0f);
    float r, phi;
    if (fabsf(a) > fabsf(b)) {
        r = a;
        phi = 0.785398163f * (b / a);
    } else {
        r = b;
        phi = 1.570796327f - 0.785398163f * (a / b);
    }
    return make_float2(r * cosf(phi), r * sinf(phi));
}

__host__ __device__ inline uint64_t spread21(uint64_t v)
{
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffull;
    v = (v | v << 16) & 0x1f0000ff0000ffull;
    v = (v | v << 8) & 0x100f00f00f00f00full;
    v = (v | v << 4) & 0x10c30c30c30c30c3ull;
    v = (v | v << 2) & 0x1249249249249249ull;
    return v;
}

__global__ void mortonKeys(const float3* pos, uint32_t n, uint32_t base, float3 lo, float3 inv, uint64_t* keys,
                           uint32_t* idx)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float3 p = pos[i];
    auto q = [](float x) { return uint64_t(fminf(fmaxf(x, 0.0f), 2097151.0f)); };
    const uint64_t x = q((p.x - lo.x) * inv.x), y = q((p.y - lo.y) * inv.y), z = q((p.z - lo.z) * inv.z);
    keys[base + i] = spread21(x) << 2 | spread21(y) << 1 | spread21(z);
    idx[base + i] = base + i;
}

struct SplatArgs {
    float3 origin, lowerLeft, right, up, forward, rightN, upN;
    float invR2, invU2, filmZ, pxPerFilm;
    int ortho, width, height;
    float lensRadius, focalDistance;
    float radius, opacity;
};

__global__ void splatKernel(const uint2* __restrict__ pts, uint32_t n, uint32_t indexBase, float3 mn, float3 sc,
                            SplatArgs a, const unsigned int* __restrict__ depthMin, unsigned long long* fb,
                            uint32_t s0, int S)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const uint2 q = pts[i];
    const float3 P = make_float3(mn.x + float(q.x & 0xffffu) * sc.x, mn.y + float(q.x >> 16) * sc.y,
                                 mn.z + float(q.y & 0xffffu) * sc.z);
    const float r = a.radius * exp2f((float(q.y >> 16) - 32768.0f) * (1.0f / 256.0f));
    const uint32_t gi = indexBase + i;
    const float3 d = sub(P, a.origin);
    const float z = a.ortho ? dot3(d, a.forward) - dot3(a.lowerLeft, a.forward) : dot3(d, a.forward);
    if (z <= 1e-6f)
        return;
    const float rpx = r * (a.ortho ? a.pxPerFilm : a.pxPerFilm * a.filmZ / z);
    const size_t np = size_t(a.width) * a.height;
    const unsigned long long key = (unsigned long long)__float_as_uint(z) << 32 | gi;
    const uint32_t hp = hashU(gi * 0x9e3779b1u + 0x632be5abu);
    for (int s = 0; s < S; ++s) {
        const uint32_t h = hashU(hp ^ hashU(s0 + uint32_t(s) + 0x51ed27u));
        float3 dq = d;
        if (a.lensRadius > 0.0f && !a.ortho) {
            // Thin lens as the path tracer's camera: the ray through the lens point and the
            // point meets the plane of focus; the pinhole projection of that meeting point.
            const float2 l = disc(unit(hashU(h ^ 0x1b873593u)), unit(hashU(h ^ 0xcc9e2d51u)));
            const float3 L = add(mul(a.rightN, l.x * a.lensRadius), mul(a.upN, l.y * a.lensRadius));
            const float3 dl = sub(d, L);
            dq = add(L, mul(dl, a.focalDistance / dot3(dl, a.forward)));
        }
        float3 ph;
        if (a.ortho)
            ph = sub(d, a.lowerLeft);
        else
            ph = sub(mul(dq, a.filmZ / dot3(dq, a.forward)), a.lowerLeft);
        float x = dot3(ph, a.right) * a.invR2 * a.width, y = dot3(ph, a.up) * a.invU2 * a.height;
        const float jx = unit(hashU(h ^ 0x85ebca6bu)), jy = unit(hashU(h ^ 0xc2b2ae35u));
        if (rpx < 0.5642f) {
            // Smaller than a pixel: one pixel, covered with the share of its area the disc
            // takes, at a random spot of the disc.
            const float2 o = disc(jx, jy);
            x += o.x * rpx;
            y += o.y * rpx;
            const float keep = fminf(1.0f, 3.14159265f * rpx * rpx) * a.opacity;
            if (unit(hashU(h ^ 0x27d4eb2fu)) >= keep)
                continue;
            const int px = __float2int_rd(x), py = __float2int_rd(y);
            if (px < 0 || py < 0 || px >= a.width || py >= a.height)
                continue;
            const size_t pix = size_t(py) * a.width + px;
            if (z >= __uint_as_float(depthMin[pix]))
                continue;
            unsigned long long* f = fb + size_t(s) * np + pix;
            if (key < *f)
                atomicMin(f, key);
        } else {
            // Larger: every pixel whose (jittered) sample spot lies in the disc, up to 4 px.
            const float R = fminf(rpx, 4.0f);
            x += jx - 0.5f;
            y += jy - 0.5f;
            const int x0 = max(__float2int_rd(x - R), 0), x1 = min(__float2int_rd(x + R), a.width - 1);
            const int y0 = max(__float2int_rd(y - R), 0), y1 = min(__float2int_rd(y + R), a.height - 1);
            for (int py = y0; py <= y1; ++py)
                for (int px = x0; px <= x1; ++px) {
                    const float dx = px + 0.5f - x, dy = py + 0.5f - y;
                    if (dx * dx + dy * dy > R * R)
                        continue;
                    if (a.opacity < 1.0f && unit(hashU(h ^ uint32_t(py * 7919 + px))) >= a.opacity)
                        continue;
                    const size_t pix = size_t(py) * a.width + px;
                    if (z >= __uint_as_float(depthMin[pix]))
                        continue;
                    unsigned long long* f = fb + size_t(s) * np + pix;
                    if (key < *f)
                        atomicMin(f, key);
                }
        }
    }
}

// One thread per point: its group's AO into the grid cell that holds it.
__global__ void aoInsertKernel(const uint2* __restrict__ pts, uint32_t n, uint32_t indexBase, float3 mn, float3 sc,
                               const float4* __restrict__ shade, PointGrid g)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const uint2 q = pts[i];
    const float3 P = make_float3(mn.x + float(q.x & 0xffffu) * sc.x, mn.y + float(q.x >> 16) * sc.y,
                                 mn.z + float(q.y & 0xffffu) * sc.z);
    gridInsert(g, P, shade[(indexBase + i) / kPointGroup].w);
}

// One thread per group: the longest side of its box, summed in units of 0.1 um (integer:
// deterministic).
__global__ void groupExtentKernel(const uint2* __restrict__ pts, uint32_t n, float3 sc, unsigned long long* sum)
{
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t a = g * kPointGroup;
    if (a >= n)
        return;
    const uint32_t b = min(n, a + kPointGroup);
    uint32_t lo[3] = {65535u, 65535u, 65535u}, hi[3] = {0u, 0u, 0u};
    for (uint32_t i = a; i < b; ++i) {
        const uint2 q = pts[i];
        const uint32_t c[3] = {q.x & 0xffffu, q.x >> 16, q.y & 0xffffu};
        for (int k = 0; k < 3; ++k) {
            lo[k] = min(lo[k], c[k]);
            hi[k] = max(hi[k], c[k]);
        }
    }
    const float e = fmaxf(float(hi[0] - lo[0]) * sc.x, fmaxf(float(hi[1] - lo[1]) * sc.y, float(hi[2] - lo[2]) * sc.z));
    atomicAdd(sum, (unsigned long long)fminf(e * 1e7f, 1e15f));
}

// One thread per pixel, the batch's samples in order: deterministic. With a grid, the sample's
// world position comes back from its pixel and depth; AO and light visibility are read there.
__global__ void gatherKernel(const unsigned long long* fb, size_t np, int S, const float4* shade,
                             const float4* unshadowed, SplatArgs a, PointGrid ao, PointGrid vis, float direct,
                             float3 ambientAlbedo, float4* accum)
{
    const size_t pix = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (pix >= np)
        return;
    const bool needP = ao.mask || vis.mask;
    float3 dir = make_float3(0.0f, 0.0f, 0.0f);
    if (needP) {
        const float u = (float(pix % a.width) + 0.5f) / float(a.width), v = (float(pix / a.width) + 0.5f) / float(a.height);
        dir = add(a.lowerLeft, add(mul(a.right, u), mul(a.up, v)));
    }
    float4 acc = accum[pix];
    for (int s = 0; s < S; ++s) {
        const unsigned long long k = fb[size_t(s) * np + pix];
        if (k == ~0ull)
            continue;
        const uint32_t grp = uint32_t(k) / kPointGroup;
        const float4 c = shade[grp];
        float occ = c.w;
        float3 lit = make_float3(c.x, c.y, c.z);
        if (needP) {
            const float z = __uint_as_float(uint32_t(k >> 32));
            float3 P;
            if (a.ortho)
                P = add(add(a.origin, dir), mul(a.forward, z / dot3(a.forward, a.forward)));
            else
                P = add(a.origin, mul(dir, z / dot3(dir, a.forward)));
            if (ao.mask)
                occ = gridAt(ao, P, c.w);
            if (vis.mask) {
                const float V = gridAt(vis, P, -1.0f);
                if (V >= 0.0f) {
                    const float4 un = unshadowed[grp];
                    lit = make_float3(direct * un.x * V, direct * un.y * V, direct * un.z * V);
                }
            }
        }
        acc.x += lit.x + ambientAlbedo.x * occ;
        acc.y += lit.y + ambientAlbedo.y * occ;
        acc.z += lit.z + ambientAlbedo.z * occ;
        acc.w += 1.0f;
    }
    accum[pix] = acc;
}

// AO averaged over the groups within smooth on each side in Morton order (near in space),
// in a fixed order: deterministic. The ambient term is added per sample in gatherKernel.
__global__ void finishShadeKernel(const float4* shade, uint64_t n, int smooth, float direct, float4* out)
{
    const uint64_t g = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (g >= n)
        return;
    const uint64_t a = g > uint64_t(smooth) ? g - smooth : 0, b = min(n - 1, g + uint64_t(smooth));
    float ao = 0.0f;
    for (uint64_t k = a; k <= b; ++k)
        ao += shade[k].w;
    ao /= float(b - a + 1);
    const float4 s = shade[g];
    out[g] = make_float4(direct * s.x, direct * s.y, direct * s.z, ao);
}

__global__ void compositeKernel(const float4* accum, size_t np, float invSamples, float3 albedo, float4* color,
                                float4* alb)
{
    const size_t pix = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (pix >= np)
        return;
    const float4 a = accum[pix];
    if (a.w <= 0.0f)
        return;
    const float cov = a.w * invSamples, keep = 1.0f - cov;
    float4 c = color[pix];
    c = make_float4(c.x * keep + a.x * invSamples, c.y * keep + a.y * invSamples, c.z * keep + a.z * invSamples,
                    c.w * keep + cov);
    color[pix] = c;
    if (alb) {
        float4 b = alb[pix];
        alb[pix] = make_float4(b.x * keep + albedo.x * cov, b.y * keep + albedo.y * cov, b.z * keep + albedo.z * cov, b.w);
    }
}

SplatArgs splatArgs(const PointCamera& c, float radius, float opacity)
{
    SplatArgs a = {};
    a.origin = c.origin;
    a.lowerLeft = c.lowerLeft;
    a.right = c.right;
    a.up = c.up;
    a.forward = c.forward;
    const float lr = std::sqrt(dot3(c.right, c.right)), lu = std::sqrt(dot3(c.up, c.up));
    a.rightN = mul(c.right, 1.0f / lr);
    a.upN = mul(c.up, 1.0f / lu);
    a.invR2 = 1.0f / (lr * lr);
    a.invU2 = 1.0f / (lu * lu);
    a.filmZ = dot3(c.lowerLeft, c.forward);
    a.pxPerFilm = float(c.width) / lr;
    a.ortho = c.ortho;
    a.width = c.width;
    a.height = c.height;
    a.lensRadius = c.lensRadius;
    a.focalDistance = c.focalDistance;
    a.radius = radius;
    a.opacity = opacity;
    return a;
}

std::string fileKey(const std::string& path, const float* t, float radius)
{
    struct stat st = {};
    if (stat(path.c_str(), &st) != 0)
        throw std::runtime_error("points: cannot open " + path);
    char buf[512];
    snprintf(buf, sizeof(buf), "|%lld|%lld|%.9g", (long long)st.st_size, (long long)st.st_mtime, radius);
    std::string k = path + buf;
    for (int i = 0; i < 12; ++i) {
        snprintf(buf, sizeof(buf), "|%.9g", t[i]);
        k += buf;
    }
    return k;
}

void parallelFor(size_t n, const std::function<void(size_t, size_t)>& f)
{
    const unsigned int threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    const size_t step = (n + threads - 1) / threads;
    for (unsigned int t = 0; t < threads; ++t) {
        const size_t a = t * step, b = std::min(n, a + step);
        if (a < b)
            pool.emplace_back(f, a, b);
    }
    for (auto& th : pool)
        th.join();
}

}  // namespace

Points::~Points() { release(); }

void Points::release()
{
    cudaFree(data_);
    cudaFreeHost(host_);
    for (int k = 0; k < 2; ++k) {
        cudaFree(stage_[k]);
        if (staged_[k])
            cudaEventDestroy(staged_[k]);
        stage_[k] = nullptr;
        staged_[k] = nullptr;
    }
    cudaFree(shade_);
    cudaFree(shadeFinal_);
    shadeFinal_ = nullptr;
    cudaFree(unshadowed_);
    unshadowed_ = nullptr;
    ao_.release();
    vis_.release();
    cudaFree(fb_);
    data_ = host_ = nullptr;
    shade_ = nullptr;
    fb_ = nullptr;
    fbPixels_ = 0;
    chunks_.clear();
    count_ = 0;
    key_.clear();
}

void Points::clear()
{
    release();
    stats = PointStats();
}

uint64_t Points::numGroups() const { return (count_ + kPointGroup - 1) / kPointGroup; }

void Points::load(const std::string& path, const float* t, float radius, const float* albedo, float opacity, float g,
                  uint32_t samples)
{
    radius_ = radius > 0.0f ? radius : 0.01f;
    opacity_ = std::min(std::max(opacity, 0.0f), 1.0f);
    g_ = std::min(std::max(g, -0.95f), 0.95f);
    albedo_ = make_float3(albedo[0], albedo[1], albedo[2]);
    samples_ = std::max(samples, 1u);
    const std::string key = fileKey(path, t, radius_);
    if (key == key_ && count_ > 0)
        return;  // same file and placement: keep the sorted set
    release();
    stats = PointStats();

    // Read, place in the world, bound.
    double t0 = nowMs();
    FILE* f = fopen(path.c_str(), "rb");
    if (!f)
        throw std::runtime_error("points: cannot open " + path);
    char magic[4];
    uint32_t version = 0, flags = 0, reserved[3];
    uint64_t n = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "TLXP", 4) != 0 || fread(&version, 4, 1, f) != 1
        || fread(&n, 8, 1, f) != 1 || fread(&flags, 4, 1, f) != 1 || fread(reserved, 4, 3, f) != 3 || version != 1) {
        fclose(f);
        throw std::runtime_error("points: " + path + " is not a TLXP version 1 file");
    }
    if (n == 0 || n >= 0xffffffffull) {
        fclose(f);
        throw std::runtime_error("points: count " + std::to_string(n) + " outside 1 .. 2^32 - 2");
    }
    const bool hasRadius = (flags & 1u) != 0;
    const int stride = hasRadius ? 4 : 3;
    std::vector<float3> pos(n);
    std::vector<uint16_t> rcode(hasRadius ? n : 0);
    std::vector<float> block(size_t(stride) << 22);
    float3 lo = make_float3(1e30f, 1e30f, 1e30f), hi = make_float3(-1e30f, -1e30f, -1e30f);
    for (uint64_t b = 0; b < n; b += 1u << 22) {
        const size_t m = size_t(std::min<uint64_t>(1u << 22, n - b));
        if (fread(block.data(), sizeof(float) * stride, m, f) != m) {
            fclose(f);
            throw std::runtime_error("points: " + path + " ends early");
        }
        for (size_t i = 0; i < m; ++i) {
            const float* s = block.data() + i * stride;
            float3 p = make_float3(t[0] * s[0] + t[1] * s[1] + t[2] * s[2] + t[3],
                                   t[4] * s[0] + t[5] * s[1] + t[6] * s[2] + t[7],
                                   t[8] * s[0] + t[9] * s[1] + t[10] * s[2] + t[11]);
            if (!(p.x == p.x && p.y == p.y && p.z == p.z))
                p = make_float3(0.0f, 0.0f, 0.0f);
            pos[b + i] = p;
            lo = make_float3(std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z));
            hi = make_float3(std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z));
            if (hasRadius) {
                const float rr = std::max(s[3], 1e-9f) / radius_;
                rcode[b + i] = uint16_t(std::min(65535.0f, std::max(0.0f, std::round(std::log2(rr) * 256.0f + 32768.0f))));
            }
        }
    }
    fclose(f);
    stats.read_ms = float(nowMs() - t0);

    // Morton order (21 bits per axis over the set's box), sorted on the card.
    t0 = nowMs();
    std::vector<uint32_t> order(n);
    {
        uint64_t *k0 = nullptr, *k1 = nullptr;
        uint32_t *v0 = nullptr, *v1 = nullptr;
        float3* dpos = nullptr;
        const uint32_t kBlock = 1u << 24;
        auto fail = [&](cudaError_t e) {
            cudaFree(k0); cudaFree(k1); cudaFree(v0); cudaFree(v1); cudaFree(dpos);
            if (e != cudaSuccess)
                throw std::runtime_error("points: sorting " + std::to_string(n) + " points needs "
                                         + std::to_string(n * 24 / 1000000) + " MB on the card: "
                                         + cudaGetErrorString(e));
        };
        cudaError_t e = cudaMalloc(&k0, n * 8);
        if (e == cudaSuccess) e = cudaMalloc(&k1, n * 8);
        if (e == cudaSuccess) e = cudaMalloc(&v0, n * 4);
        if (e == cudaSuccess) e = cudaMalloc(&v1, n * 4);
        if (e == cudaSuccess) e = cudaMalloc(&dpos, size_t(kBlock) * sizeof(float3));
        if (e != cudaSuccess) {
            cudaGetLastError();
            fail(e);
        }
        const float3 ext = sub(hi, lo);
        const float3 inv = make_float3(ext.x > 0 ? 2097151.0f / ext.x : 0.0f, ext.y > 0 ? 2097151.0f / ext.y : 0.0f,
                                       ext.z > 0 ? 2097151.0f / ext.z : 0.0f);
        for (uint64_t b = 0; b < n; b += kBlock) {
            const uint32_t m = uint32_t(std::min<uint64_t>(kBlock, n - b));
            PTS_CHECK(cudaMemcpy(dpos, pos.data() + b, size_t(m) * sizeof(float3), cudaMemcpyHostToDevice));
            mortonKeys<<<(m + kThreads - 1) / kThreads, kThreads>>>(dpos, m, uint32_t(b), lo, inv, k0, v0);
        }
        cub::DoubleBuffer<uint64_t> keys(k0, k1);
        cub::DoubleBuffer<uint32_t> vals(v0, v1);
        size_t tb = 0;
        PTS_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tb, keys, vals, int(n), 0, 63));
        void* tmp = nullptr;
        e = cudaMalloc(&tmp, tb);
        if (e != cudaSuccess) {
            cudaGetLastError();
            fail(e);
        }
        PTS_CHECK(cub::DeviceRadixSort::SortPairs(tmp, tb, keys, vals, int(n), 0, 63));
        PTS_CHECK(cudaMemcpy(order.data(), vals.Current(), n * 4, cudaMemcpyDeviceToHost));
        cudaFree(tmp);
        fail(cudaSuccess);
    }
    stats.sort_ms = float(nowMs() - t0);

    // Chunks of kChunk sorted points, 8 B each, quantised to the chunk's own box.
    t0 = nowMs();
    count_ = n;
    const uint32_t numChunks = uint32_t((n + kChunk - 1) / kChunk);
    chunks_.resize(numChunks);
    PTS_CHECK(cudaHostAlloc(&host_, n * sizeof(uint2), cudaHostAllocDefault));
    parallelFor(numChunks, [&](size_t ca, size_t cb) {
        for (size_t c = ca; c < cb; ++c) {
            const size_t a = c * kChunk, b = std::min<size_t>(n, a + kChunk);
            float3 mn = make_float3(1e30f, 1e30f, 1e30f), mx = make_float3(-1e30f, -1e30f, -1e30f);
            for (size_t i = a; i < b; ++i) {
                const float3 p = pos[order[i]];
                mn = make_float3(std::min(mn.x, p.x), std::min(mn.y, p.y), std::min(mn.z, p.z));
                mx = make_float3(std::max(mx.x, p.x), std::max(mx.y, p.y), std::max(mx.z, p.z));
            }
            const float3 ext = sub(mx, mn);
            const float3 sc = make_float3(std::max(ext.x, 1e-12f) / 65535.0f, std::max(ext.y, 1e-12f) / 65535.0f,
                                          std::max(ext.z, 1e-12f) / 65535.0f);
            for (size_t i = a; i < b; ++i) {
                const float3 p = pos[order[i]];
                auto q = [](float v, float lo, float s) {
                    return uint32_t(std::min(65535.0f, std::max(0.0f, std::round((v - lo) / s))));
                };
                const uint32_t qx = q(p.x, mn.x, sc.x), qy = q(p.y, mn.y, sc.y), qz = q(p.z, mn.z, sc.z);
                const uint32_t rc = rcode.empty() ? 32768u : rcode[order[i]];
                host_[i] = make_uint2(qx | qy << 16, qz | rc << 16);
            }
            chunks_[c] = Chunk{uint32_t(b - a), mn, sc, a};
        }
    });
    stats.encode_ms = float(nowMs() - t0);
    pos = std::vector<float3>();
    order = std::vector<uint32_t>();

    // On the card when it fits with 1.5 GB to spare, else streamed from the pinned copy.
    t0 = nowMs();
    const size_t bytes = n * sizeof(uint2), groupBytes = numGroups() * sizeof(float4);
    PTS_CHECK(cudaMalloc(&shade_, groupBytes));
    PTS_CHECK(cudaMalloc(&shadeFinal_, groupBytes));
    PTS_CHECK(cudaMalloc(&unshadowed_, groupBytes));
    size_t freeB = 0, totalB = 0;
    PTS_CHECK(cudaMemGetInfo(&freeB, &totalB));
    const char* force = getenv("TLX_POINTS_STREAM");  // tests: 1 = stream even when the set fits
    stats.resident = !(force && force[0] == '1') && bytes + (size_t(1536) << 20) < freeB
                     && cudaMalloc(&data_, bytes) == cudaSuccess;
    cudaGetLastError();
    if (stats.resident) {
        PTS_CHECK(cudaMemcpy(data_, host_, bytes, cudaMemcpyHostToDevice));
        cudaFreeHost(host_);
        host_ = nullptr;
        stats.device_bytes = bytes + 3 * groupBytes;
    } else {
        for (int k = 0; k < 2; ++k) {
            PTS_CHECK(cudaMalloc(&stage_[k], size_t(kChunk) * sizeof(uint2)));
            PTS_CHECK(cudaEventCreateWithFlags(&staged_[k], cudaEventDisableTiming));
        }
        stats.device_bytes = 2 * size_t(kChunk) * sizeof(uint2) + 3 * groupBytes;
        stats.host_bytes = bytes;
    }
    stats.upload_ms = float(nowMs() - t0);
    stats.count = n;
    key_ = key;
}

const uint2* Points::chunkDevice(uint32_t i, int slot, cudaStream_t stream)
{
    const Chunk& c = chunks_[i];
    if (data_)
        return data_ + c.offset;
    PTS_CHECK(cudaMemcpyAsync(stage_[slot], host_ + c.offset, size_t(c.count) * sizeof(uint2), cudaMemcpyHostToDevice,
                              stream));
    return stage_[slot];
}

void Points::splat(const PointCamera& cam, const unsigned int* depthMin, float4* accum, cudaStream_t stream)
{
    const double t0 = nowMs();
    const size_t np = size_t(cam.width) * cam.height;
    if (fbPixels_ != np) {
        cudaFree(fb_);
        fb_ = nullptr;
        PTS_CHECK(cudaMalloc(&fb_, np * kBatch * sizeof(unsigned long long)));
        fbPixels_ = np;
    }
    PTS_CHECK(cudaMemsetAsync(accum, 0, np * sizeof(float4), stream));
    const SplatArgs a = splatArgs(cam, radius_, opacity_);
    for (uint32_t s0 = 0; s0 < samples_; s0 += kBatch) {
        const int S = int(std::min<uint32_t>(kBatch, samples_ - s0));
        PTS_CHECK(cudaMemsetAsync(fb_, 0xff, np * S * sizeof(unsigned long long), stream));
        for (uint32_t c = 0; c < numChunks(); ++c) {
            // One stream: a staged copy waits for the kernel before it on the same slot.
            const uint2* d = chunkDevice(c, int(c & 1), stream);
            const Chunk& ch = chunks_[c];
            splatKernel<<<(ch.count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                d, ch.count, uint32_t(ch.offset), ch.min, ch.scale, a, depthMin, fb_, s0, S);
        }
        gatherKernel<<<unsigned((np + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
            fb_, np, S, shadeFinal_, unshadowed_, a, ao_.g, vis_.g, keepDirect_, ambientAlbedo_, accum);
    }
    PTS_CHECK(cudaGetLastError());
    PTS_CHECK(cudaStreamSynchronize(stream));
    stats.splat_ms = float(nowMs() - t0);
    stats.samples = samples_;
}

void Points::GridBuf::release()
{
    cudaFree(keys);
    cudaFree(sums);
    cudaFree(counts);
    cudaFree(overflow);
    keys = sums = nullptr;
    counts = nullptr;
    overflow = nullptr;
    capacity = 0;
    g = PointGrid{};
}

void Points::GridBuf::reset(double cells, float h, float3 lo, cudaStream_t stream)
{
    uint32_t cap = 1024;
    while (cap < 2.0 * cells && cap < (1u << 23))
        cap <<= 1;
    if (cap > capacity) {
        cudaFree(keys);
        cudaFree(sums);
        cudaFree(counts);
        keys = sums = nullptr;
        counts = nullptr;
        capacity = 0;
        PTS_CHECK(cudaMalloc(&keys, size_t(cap) * 8));
        PTS_CHECK(cudaMalloc(&sums, size_t(cap) * 8));
        PTS_CHECK(cudaMalloc(&counts, size_t(cap) * 4));
        capacity = cap;
    }
    if (!overflow)
        PTS_CHECK(cudaMalloc(&overflow, sizeof(int)));
    PTS_CHECK(cudaMemsetAsync(keys, 0xff, size_t(cap) * 8, stream));
    PTS_CHECK(cudaMemsetAsync(sums, 0, size_t(cap) * 8, stream));
    PTS_CHECK(cudaMemsetAsync(counts, 0, size_t(cap) * 4, stream));
    PTS_CHECK(cudaMemsetAsync(overflow, 0, sizeof(int), stream));
    g = PointGrid{keys, sums, counts, overflow, cap - 1, 1.0f / h, lo};
}

bool Points::GridBuf::overflowed(cudaStream_t stream)
{
    int o = 0;
    PTS_CHECK(cudaMemcpyAsync(&o, overflow, sizeof(int), cudaMemcpyDeviceToHost, stream));
    PTS_CHECK(cudaStreamSynchronize(stream));
    return o != 0;
}

void Points::bounds(float3& lo, float3& hi) const
{
    lo = make_float3(1e30f, 1e30f, 1e30f);
    hi = make_float3(-1e30f, -1e30f, -1e30f);
    for (const Chunk& c : chunks_) {
        const float3 top = add(c.min, mul(c.scale, 65535.0f));
        lo = make_float3(std::min(lo.x, c.min.x), std::min(lo.y, c.min.y), std::min(lo.z, c.min.z));
        hi = make_float3(std::max(hi.x, top.x), std::max(hi.y, top.y), std::max(hi.z, top.z));
    }
}

PointGrid Points::prepareVisibility(cudaStream_t stream)
{
    vis_.g.mask = 0;
    if (count_ == 0)
        return vis_.g;
    // Cell: the mean longest side of a group's box.
    unsigned long long* sum = nullptr;
    PTS_CHECK(cudaMalloc(&sum, sizeof(unsigned long long)));
    PTS_CHECK(cudaMemsetAsync(sum, 0, sizeof(unsigned long long), stream));
    for (uint32_t c = 0; c < numChunks(); ++c) {
        const uint2* d = chunkDevice(c, int(c & 1), stream);
        const Chunk& ch = chunks_[c];
        const uint32_t groups = (ch.count + kPointGroup - 1) / kPointGroup;
        groupExtentKernel<<<(groups + kThreads - 1) / kThreads, kThreads, 0, stream>>>(d, ch.count, ch.scale, sum);
    }
    unsigned long long total = 0;
    PTS_CHECK(cudaMemcpyAsync(&total, sum, sizeof(total), cudaMemcpyDeviceToHost, stream));
    PTS_CHECK(cudaStreamSynchronize(stream));
    cudaFree(sum);
    float3 lo, hi;
    bounds(lo, hi);
    const float3 ext = sub(hi, lo);
    const float longest = std::max(ext.x, std::max(ext.y, ext.z));
    const double groups = double(numGroups());
    float h = float(double(total) * 1e-7 / groups);
    h = std::max(h, longest / 2000000.0f);  // 21 bits per axis
    if (!(h > 0.0f))
        return vis_.g;
    // About one occupied cell per group; past the table's size, coarser cells (a surface: the
    // count falls with the square of the cell).
    const double maxCells = double(1u << 22);
    if (groups > maxCells)
        h *= float(std::sqrt(groups / maxCells));
    visCell_ = h;
    vis_.reset(std::min(groups * 2.0, maxCells), h, sub(lo, make_float3(h, h, h)), stream);
    if (const char* v = std::getenv("TLX_POINTS_VERBOSE"); v && v[0] == '1')
        fprintf(stderr, "points: visibility cell %.4g m, %u entries\n", h, vis_.capacity);
    return vis_.g;
}

void Points::finishShade(float3 ambient, uint32_t smooth, float aoDistance, cudaStream_t stream)
{
    const uint64_t n = numGroups();
    // TLX_POINTS_TERM=direct or ambient keeps one lighting term (diagnostics only).
    const char* term = std::getenv("TLX_POINTS_TERM");
    const float keepAmbient = (term && std::strcmp(term, "direct") == 0) ? 0.0f : 1.0f;
    keepDirect_ = (term && std::strcmp(term, "ambient") == 0) ? 0.0f : 1.0f;
    ambientAlbedo_ = make_float3(keepAmbient * ambient.x * albedo_.x, keepAmbient * ambient.y * albedo_.y,
                                 keepAmbient * ambient.z * albedo_.z);
    finishShadeKernel<<<unsigned((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(shade_, n, int(smooth),
                                                                                        keepDirect_, shadeFinal_);
    PTS_CHECK(cudaGetLastError());
    // The shade launches filled the visibility grid; a full table falls back to each group's light.
    if (vis_.g.mask && vis_.overflowed(stream))
        vis_.g.mask = 0;

    ao_.g.mask = 0;
    if (!(aoDistance > 0.0f) || count_ == 0)
        return;
    float3 lo, hi;
    bounds(lo, hi);
    const float3 ext = sub(hi, lo);
    float h = aoDistance * 0.25f;
    const float longest = std::max(ext.x, std::max(ext.y, ext.z));
    h = std::max(h, longest / 2000000.0f);  // 21 bits per axis
    const float3 glo = sub(lo, make_float3(h, h, h));  // a margin cell for the trilinear reads below lo
    for (int attempt = 0; attempt < 8; ++attempt, h *= 2.0f) {
        const double cells = double(std::ceil(ext.x / h) + 3) * double(std::ceil(ext.y / h) + 3)
                             * double(std::ceil(ext.z / h) + 3);
        ao_.reset(std::min(double(count_), cells), h, glo, stream);
        for (uint32_t c = 0; c < numChunks(); ++c) {
            const uint2* d = chunkDevice(c, int(c & 1), stream);
            const Chunk& ch = chunks_[c];
            aoInsertKernel<<<(ch.count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                d, ch.count, uint32_t(ch.offset), ch.min, ch.scale, shadeFinal_, ao_.g);
        }
        PTS_CHECK(cudaGetLastError());
        if (!ao_.overflowed(stream))
            return;
    }
    ao_.g.mask = 0;  // no grid fits: each group's AO
}

void Points::composite(const PointCamera& cam, const float4* accum, float4* color, float4* albedo, cudaStream_t stream)
{
    const size_t np = size_t(cam.width) * cam.height;
    compositeKernel<<<unsigned((np + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        accum, np, 1.0f / float(samples_), albedo_, color, albedo);
    PTS_CHECK(cudaGetLastError());
}

}  // namespace tlx
