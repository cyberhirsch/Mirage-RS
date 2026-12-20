// Hashed 3D grid of point values (T-95, T-97): AO and light visibility of point splats.
// Open addressing on packed cell coordinates; values as 16-bit fixed point summed with integer
// atomics, so the means do not depend on the order of the inserts (deterministic).
#pragma once
#include "shared.h"

namespace tlx {

constexpr unsigned long long kGridEmpty = ~0ull;
constexpr int kGridProbes = 128;

__device__ __forceinline__ unsigned int gridSlot(unsigned long long k, unsigned int mask)
{
    k ^= k >> 31; k *= 0x7fb5d329728ea185ull; k ^= k >> 27; k *= 0x81dadef4bc2dd44dull; k ^= k >> 33;
    return (unsigned int)k & mask;
}

__device__ __forceinline__ unsigned long long gridKey(int x, int y, int z)
{
    return (unsigned long long)(unsigned int)x << 42 | (unsigned long long)(unsigned int)y << 21 | (unsigned int)z;
}

// value in [0, 1] into the cell that holds P.
__device__ inline void gridInsert(const PointGrid& g, float3 P, float value)
{
    const int x = __float2int_rd((P.x - g.lo.x) * g.invH), y = __float2int_rd((P.y - g.lo.y) * g.invH),
              z = __float2int_rd((P.z - g.lo.z) * g.invH);
    if (x < 0 || y < 0 || z < 0 || x > 2097150 || y > 2097150 || z > 2097150) {
        atomicExch(g.overflow, 1);
        return;
    }
    const unsigned long long k = gridKey(x, y, z);
    const unsigned int v = __float2uint_rn(fminf(fmaxf(value, 0.0f), 1.0f) * 65535.0f);
    unsigned int s = gridSlot(k, g.mask);
    for (int p = 0; p < kGridProbes; ++p, s = (s + 1) & g.mask) {
        const unsigned long long prev = atomicCAS(g.keys + s, kGridEmpty, k);
        if (prev == kGridEmpty || prev == k) {
            atomicAdd(g.sums + s, (unsigned long long)v);
            atomicAdd(g.counts + s, 1u);
            return;
        }
    }
    atomicExch(g.overflow, 1);
}

// Mean of a cell; w = 0 when nothing lies in it.
__device__ __forceinline__ float gridCell(const PointGrid& g, int x, int y, int z, float& w)
{
    w = 0.0f;
    if (x < 0 || y < 0 || z < 0)
        return 0.0f;
    const unsigned long long k = gridKey(x, y, z);
    unsigned int s = gridSlot(k, g.mask);
    for (int p = 0; p < kGridProbes; ++p, s = (s + 1) & g.mask) {
        const unsigned long long kk = g.keys[s];
        if (kk == k) {
            const unsigned int c = g.counts[s];
            if (c == 0)
                return 0.0f;
            w = 1.0f;
            return float(g.sums[s]) / (65535.0f * float(c));
        }
        if (kk == kGridEmpty)
            break;
    }
    return 0.0f;
}

// Trilinear over the 8 cells around P, renormalised over the cells that hold points;
// fallback when none does.
__device__ inline float gridAt(const PointGrid& g, float3 P, float fallback)
{
    const float fx = (P.x - g.lo.x) * g.invH - 0.5f, fy = (P.y - g.lo.y) * g.invH - 0.5f,
                fz = (P.z - g.lo.z) * g.invH - 0.5f;
    const int x0 = __float2int_rd(fx), y0 = __float2int_rd(fy), z0 = __float2int_rd(fz);
    const float tx = fx - x0, ty = fy - y0, tz = fz - z0;
    float sum = 0.0f, wsum = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const int dx = c & 1, dy = (c >> 1) & 1, dz = c >> 2;
        float w;
        const float v = gridCell(g, x0 + dx, y0 + dy, z0 + dz, w);
        w *= (dx ? tx : 1.0f - tx) * (dy ? ty : 1.0f - ty) * (dz ? tz : 1.0f - tz);
        sum += w * v;
        wsum += w;
    }
    return wsum > 1e-6f ? sum / wsum : fallback;
}

}  // namespace tlx
