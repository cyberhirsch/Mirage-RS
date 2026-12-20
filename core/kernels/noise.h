// Portions ported from Cycles (intern/cycles/kernel/svm/{voronoi,white_noise,checker,brick,
// magic,wave,noise,fractal_noise,noise_texture,gradient}.h, util/hash.h): see THIRD_PARTY_NOTICES.md.
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-License-Identifier: Apache-2.0
// Procedural texture helpers for node programs: integer hashing (Jenkins lookup3 final
// mix), 3D gradient noise with fractal sums, and gradient ramps, with Blender's
// parameter meanings.
#pragma once

#include "vec_math.h"

namespace noise {

__forceinline__ __device__ unsigned int rot(unsigned int x, int k) { return (x << k) | (x >> (32 - k)); }

__forceinline__ __device__ void finalMix(unsigned int& a, unsigned int& b, unsigned int& c)
{
    c ^= b; c -= rot(b, 14);
    a ^= c; a -= rot(c, 11);
    b ^= a; b -= rot(a, 25);
    c ^= b; c -= rot(b, 16);
    a ^= c; a -= rot(c, 4);
    b ^= a; b -= rot(a, 14);
    c ^= b; c -= rot(b, 24);
}

__forceinline__ __device__ unsigned int hash2(unsigned int kx, unsigned int ky)
{
    unsigned int a, b, c;
    a = b = c = 0xdeadbeefu + (2u << 2) + 13u;
    b += ky;
    a += kx;
    finalMix(a, b, c);
    return c;
}

__forceinline__ __device__ unsigned int hash3(unsigned int kx, unsigned int ky, unsigned int kz)
{
    unsigned int a, b, c;
    a = b = c = 0xdeadbeefu + (3u << 2) + 13u;
    c += kz;
    b += ky;
    a += kx;
    finalMix(a, b, c);
    return c;
}

__forceinline__ __device__ float hashFloat2(float x, float y)
{
    return float(hash2(__float_as_uint(x), __float_as_uint(y))) / float(0xffffffffu);
}

__forceinline__ __device__ float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

__forceinline__ __device__ float grad(unsigned int hash, float x, float y, float z)
{
    const unsigned int h = hash & 15u;
    const float u = h < 8u ? x : y;
    const float vt = (h == 12u || h == 14u) ? x : z;
    const float v = h < 4u ? y : vt;
    return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}

__forceinline__ __device__ float lerp1(float a, float b, float t) { return a + (b - a) * t; }

// Signed gradient noise, roughly in [-1, 1].
__forceinline__ __device__ float perlin(float3 p)
{
    // Far from the origin float precision runs out; wrap as Blender does.
    p = make_float3(fmodf(p.x, 100000.0f) + (fabsf(p.x) >= 1000000.0f ? 0.5f : 0.0f),
                    fmodf(p.y, 100000.0f) + (fabsf(p.y) >= 1000000.0f ? 0.5f : 0.0f),
                    fmodf(p.z, 100000.0f) + (fabsf(p.z) >= 1000000.0f ? 0.5f : 0.0f));
    const float fx0 = floorf(p.x), fy0 = floorf(p.y), fz0 = floorf(p.z);
    const int X = int(fx0), Y = int(fy0), Z = int(fz0);
    const float fx = p.x - fx0, fy = p.y - fy0, fz = p.z - fz0;
    const float u = fade(fx), v = fade(fy), w = fade(fz);
    auto g = [&](int dx, int dy, int dz) {
        return grad(hash3(unsigned(X + dx), unsigned(Y + dy), unsigned(Z + dz)), fx - dx, fy - dy, fz - dz);
    };
    const float z0 = lerp1(lerp1(g(0, 0, 0), g(1, 0, 0), u), lerp1(g(0, 1, 0), g(1, 1, 0), u), v);
    const float z1 = lerp1(lerp1(g(0, 0, 1), g(1, 0, 1), u), lerp1(g(0, 1, 1), g(1, 1, 1), u), v);
    const float r = 0.982f * lerp1(z0, z1, w);
    return isfinite(r) ? r : 0.0f;
}

// Fractal Brownian motion: octaves 0 .. detail, the fraction of the last one blended in.
__forceinline__ __device__ float fbm(float3 p, float detail, float roughness, float lacunarity, bool normalize)
{
    detail = fminf(fmaxf(detail, 0.0f), 15.0f);
    float scale = 1.0f, amp = 1.0f, maxAmp = 0.0f, sum = 0.0f;
    const int octaves = int(detail);
    for (int i = 0; i <= octaves; ++i) {
        sum += perlin(p * scale) * amp;
        maxAmp += amp;
        amp *= fmaxf(roughness, 0.0f);
        scale *= lacunarity;
    }
    const float rest = detail - float(octaves);
    if (rest != 0.0f) {
        const float sum2 = sum + perlin(p * scale) * amp;
        return normalize ? lerp1(0.5f * sum / maxAmp + 0.5f, 0.5f * sum2 / (maxAmp + amp) + 0.5f, rest)
                         : lerp1(sum, sum2, rest);
    }
    return normalize ? 0.5f * sum / maxAmp + 0.5f : sum;
}

// Offset that decorrelates the noise channels: seed 0..2 distortion, 3..4 colour.
__forceinline__ __device__ float3 offset(float seed)
{
    return make_float3(100.0f + hashFloat2(seed, 0.0f) * 100.0f, 100.0f + hashFloat2(seed, 1.0f) * 100.0f,
                       100.0f + hashFloat2(seed, 2.0f) * 100.0f);
}

// Noise Texture (3D, fBm). k = (scale, detail, roughness, lacunarity); colour = three channels.
__forceinline__ __device__ float4 noiseTexture(float3 p, float4 k, float distortion, bool normalize, bool colour)
{
    p = p * k.x;
    if (distortion != 0.0f)
        p = p + make_float3(perlin(p + offset(0.0f)), perlin(p + offset(1.0f)), perlin(p + offset(2.0f))) * distortion;
    const float v = fbm(p, k.y, k.z, k.w, normalize);
    if (!colour)
        return make_float4(v, v, v, 1.0f);
    return make_float4(v, fbm(p + offset(3.0f), k.y, k.z, k.w, normalize),
                       fbm(p + offset(4.0f), k.y, k.z, k.w, normalize), 1.0f);
}

// Gradient Texture; kind as GRADIENT_TYPES in the add-on.
__forceinline__ __device__ float gradient(int kind, float3 p)
{
    float f;
    switch (kind) {
    case 1: { const float r = fmaxf(p.x, 0.0f); f = r * r; break; }                       // quadratic
    case 2: { const float r = fminf(fmaxf(p.x, 0.0f), 1.0f), t = r * r; f = 3.0f * t - 2.0f * t * r; break; }  // easing
    case 3: f = (p.x + p.y) * 0.5f; break;                                                  // diagonal
    case 4: f = atan2f(p.y, p.x) * (0.5f / 3.14159265f) + 0.5f; break;                      // radial
    case 5: { const float r = fmaxf(0.999999f - length(p), 0.0f); f = r * r; break; }       // quadratic sphere
    case 6: f = fmaxf(0.999999f - length(p), 0.0f); break;                                  // spherical
    default: f = p.x;                                                                       // linear
    }
    return fminf(fmaxf(f, 0.0f), 1.0f);
}

// Jenkins lookup3 with one and four keys, as Blender hashes floats for White Noise and Voronoi.
__forceinline__ __device__ unsigned int hash1(unsigned int kx)
{
    unsigned int a, b, c;
    a = b = c = 0xdeadbeefu + (1u << 2) + 13u;
    a += kx;
    finalMix(a, b, c);
    return c;
}

__forceinline__ __device__ unsigned int hash4(unsigned int kx, unsigned int ky, unsigned int kz, unsigned int kw)
{
    unsigned int a, b, c;
    a = b = c = 0xdeadbeefu + (4u << 2) + 13u;
    a += kx;
    b += ky;
    c += kz;
    a -= c; a ^= rot(c, 4);  c += b;
    b -= a; b ^= rot(a, 6);  a += c;
    c -= b; c ^= rot(b, 8);  b += a;
    a -= c; a ^= rot(c, 16); c += b;
    b -= a; b ^= rot(a, 19); a += c;
    c -= b; c ^= rot(b, 4);  b += a;
    a += kw;
    finalMix(a, b, c);
    return c;
}

__forceinline__ __device__ float unit(unsigned int h) { return float(h) / float(0xffffffffu); }
__forceinline__ __device__ float hashFloat1(float x) { return unit(hash1(__float_as_uint(x))); }
__forceinline__ __device__ float hashFloat3(float x, float y, float z)
{
    return unit(hash3(__float_as_uint(x), __float_as_uint(y), __float_as_uint(z)));
}
__forceinline__ __device__ float hashFloat4(float x, float y, float z, float w)
{
    return unit(hash4(__float_as_uint(x), __float_as_uint(y), __float_as_uint(z), __float_as_uint(w)));
}

// White Noise Texture in 1-4 dimensions (p.xyz, w): a value, or a colour.
__forceinline__ __device__ float4 whiteNoise(int dims, float3 p, float w, bool colour)
{
    float3 c;
    switch (dims) {
    case 1: c = make_float3(hashFloat1(w), hashFloat2(w, 1.0f), hashFloat2(w, 2.0f)); break;
    case 2: c = make_float3(hashFloat2(p.x, p.y), hashFloat3(p.x, p.y, 1.0f), hashFloat3(p.x, p.y, 2.0f)); break;
    case 4: c = make_float3(hashFloat4(p.x, p.y, p.z, w), hashFloat4(p.z, p.x, w, p.y), hashFloat4(w, p.z, p.y, p.x)); break;
    default: c = make_float3(hashFloat3(p.x, p.y, p.z), hashFloat4(p.x, p.y, p.z, 1.0f), hashFloat4(p.x, p.y, p.z, 2.0f));
    }
    return colour ? make_float4(c.x, c.y, c.z, 1.0f) : make_float4(c.x, c.x, c.x, 1.0f);
}

// Checker Texture: 1 on the first colour's cells, 0 on the second's.
__forceinline__ __device__ float checker(float3 p)
{
    const int x = abs(int(floorf((p.x + 0.000001f) * 0.999999f)));
    const int y = abs(int(floorf((p.y + 0.000001f) * 0.999999f)));
    const int z = abs(int(floorf((p.z + 0.000001f) * 0.999999f)));
    return ((x % 2 == y % 2) == (z % 2)) ? 1.0f : 0.0f;
}

__forceinline__ __device__ float brickNoise(unsigned int n)
{
    n = (n + 1013u) & 0x7fffffffu;
    n = (n >> 13) ^ n;
    const unsigned int nn = (n * (n * n * 60493u + 19990303u) + 1376312589u) & 0x7fffffffu;
    return 0.5f * (float(nn) / 1073741824.0f);
}

// Brick Texture: (tint, mortar). k = (scale, mortar size, mortar smooth, bias);
// shape = (brick width, row height, offset, squash); frequencies of offset and squash rows.
__forceinline__ __device__ float4 brick(float3 p, float4 k, float4 shape, int offsetFreq, int squashFreq)
{
    p = p * k.x;
    float width = shape.x, offset = 0.0f;
    const float height = shape.y;
    const int row = int(floorf(p.y / height));
    if (offsetFreq && squashFreq) {
        width *= (row % squashFreq) ? 1.0f : shape.w;
        offset = (row % offsetFreq) ? 0.0f : width * shape.z;
    }
    const int brickNum = int(floorf((p.x + offset) / width));
    const float x = (p.x + offset) - width * brickNum, y = p.y - height * row;
    const float tint = fminf(fmaxf(brickNoise(unsigned((row << 16) + (brickNum & 0xffff))) + k.w, 0.0f), 1.0f);
    float d = fminf(fminf(x, y), fminf(width - x, height - y));
    float mortar;
    if (d >= k.y) {
        mortar = 0.0f;
    } else if (k.z == 0.0f) {
        mortar = 1.0f;
    } else {
        d = 1.0f - d / k.y;
        const float t = d / k.z;
        mortar = d < k.z ? t * t * (3.0f - 2.0f * t) : 1.0f;
    }
    return make_float4(tint, mortar, 0.0f, 1.0f);
}

// Magic Texture colour; k = (scale, distortion), depth 0..10.
__forceinline__ __device__ float4 magic(float3 p, float4 k, int depth)
{
    p = p * k.x;
    float d = k.y;
    float x = sinf((p.x + p.y + p.z) * 5.0f);
    float y = cosf((-p.x + p.y - p.z) * 5.0f);
    float z = -cosf((-p.x - p.y + p.z) * 5.0f);
    if (depth > 0) {
        x *= d; y *= d; z *= d;
        y = -cosf(x - y + z) * d;
        if (depth > 1) { x = cosf(x - y - z) * d;
        if (depth > 2) { z = sinf(-x - y - z) * d;
        if (depth > 3) { x = -cosf(-x + y - z) * d;
        if (depth > 4) { y = -sinf(-x + y + z) * d;
        if (depth > 5) { y = -cosf(-x + y + z) * d;
        if (depth > 6) { x = cosf(x + y + z) * d;
        if (depth > 7) { z = sinf(x + y - z) * d;
        if (depth > 8) { x = -cosf(-x - y + z) * d;
        if (depth > 9) { y = -sinf(x - y + z) * d; }}}}}}}}}
    }
    if (d != 0.0f) {
        d *= 2.0f;
        x /= d; y /= d; z /= d;
    }
    return make_float4(0.5f - x, 0.5f - y, 0.5f - z, 1.0f);
}

// Wave Texture. k = (scale, distortion, detail, detail scale); extra = (detail roughness,
// phase); flags: bit 0 rings, bits 1-2 direction (X, Y, Z, diagonal/spherical), bits 3-4
// profile (sine, saw, triangle).
__forceinline__ __device__ float wave(float3 p, float4 k, float4 extra, int flags)
{
    p = (p * k.x + make_float3(0.000001f, 0.000001f, 0.000001f)) * 0.999999f;
    const int dir = (flags >> 1) & 3;
    float n;
    if (!(flags & 1)) {
        n = dir == 0 ? p.x * 20.0f : dir == 1 ? p.y * 20.0f : dir == 2 ? p.z * 20.0f : (p.x + p.y + p.z) * 10.0f;
    } else {
        const float3 r = make_float3(dir == 0 ? 0.0f : p.x, dir == 1 ? 0.0f : p.y, dir == 2 ? 0.0f : p.z);
        n = length(r) * 20.0f;
    }
    n += extra.y;
    if (k.y != 0.0f)
        n += k.y * (fbm(p * k.w, k.z, extra.x, 2.0f, true) * 2.0f - 1.0f);
    const int profile = (flags >> 3) & 3;
    if (profile == 0)
        return 0.5f + 0.5f * sinf(n - 1.57079633f);
    n *= 0.159154943f;  // 1 / 2 pi
    if (profile == 1)
        return n - floorf(n);
    return fabsf(n - floorf(n + 0.5f)) * 2.0f;
}

// Voronoi Texture in 2D and 3D, as Cycles' kernel/svm/voronoi.h: integer cell coordinates
// hashed with PCG, the nearest cell found by a distance bound, fractal octaves.

// PCG hashes of integer cells (signed arithmetic shift, wrapping products, as Cycles).
__forceinline__ __device__ int3 pcg3(int3 v)
{
    unsigned x = unsigned(v.x) * 1664525u + 1013904223u, y = unsigned(v.y) * 1664525u + 1013904223u,
             z = unsigned(v.z) * 1664525u + 1013904223u;
    x += y * z; y += z * x; z += x * y;
    x ^= unsigned(int(x) >> 16); y ^= unsigned(int(y) >> 16); z ^= unsigned(int(z) >> 16);
    x += y * z; y += z * x; z += x * y;
    return make_int3(int(x & 0x7fffffffu), int(y & 0x7fffffffu), int(z & 0x7fffffffu));
}

__forceinline__ __device__ int2 pcg2(int2 v)
{
    unsigned x = unsigned(v.x) * 1664525u + 1013904223u, y = unsigned(v.y) * 1664525u + 1013904223u;
    x += y * 1664525u; y += x * 1664525u;
    x ^= unsigned(int(x) >> 16); y ^= unsigned(int(y) >> 16);
    x += y * 1664525u; y += x * 1664525u;
    return make_int2(int(x & 0x7fffffffu), int(y & 0x7fffffffu));
}

__forceinline__ __device__ float3 cellHash3(int3 c)
{
    const int3 h = pcg3(c);
    const float k = 1.0f / float(0x7fffffffu);
    return make_float3(float(h.x) * k, float(h.y) * k, float(h.z) * k);
}

// A cell's feature point offset (2D: z = 0) and its colour.
__forceinline__ __device__ float3 cellPoint(bool is2d, int3 c)
{
    if (!is2d)
        return cellHash3(c);
    const int2 h = pcg2(make_int2(c.x, c.y));
    const float k = 1.0f / float(0x7fffffffu);
    return make_float3(float(h.x) * k, float(h.y) * k, 0.0f);
}

__forceinline__ __device__ float3 cellColour(bool is2d, int3 c)
{
    return cellHash3(is2d ? make_int3(c.x, c.y, 0) : c);
}

struct VoronoiParams {
    float scale, detail, roughness, lacunarity, smoothness, exponent, randomness, maxDistance;
    int feature, metric;  // feature 0 F1, 1 F2, 2 Smooth F1, 3 distance to edge, 4 n-sphere radius
    bool is2d, normalize;
};

__forceinline__ __device__ float3 absDiff(float3 a, float3 b)
{
    return make_float3(fabsf(a.x - b.x), fabsf(a.y - b.y), fabsf(a.z - b.z));
}

__forceinline__ __device__ float voronoiDistance(float3 a, float3 b, const VoronoiParams& v)
{
    const float3 d = absDiff(a, b);
    switch (v.metric) {
    case 1: return d.x + d.y + d.z;
    case 2: return fmaxf(fmaxf(d.x, d.y), d.z);
    case 3: return powf(powf(d.x, v.exponent) + powf(d.y, v.exponent) + powf(d.z, v.exponent), 1.0f / v.exponent);
    default: return length(d);
    }
}

// Orders distances as voronoiDistance does, more cheaply.
__forceinline__ __device__ float voronoiBound(float3 a, float3 b, const VoronoiParams& v)
{
    const float3 d = absDiff(a, b);
    switch (v.metric) {
    case 1: return d.x + d.y + d.z;
    case 2: return fmaxf(fmaxf(d.x, d.y), d.z);
    case 3: return powf(d.x, v.exponent) + powf(d.y, v.exponent) + powf(d.z, v.exponent);
    default: return dot(d, d);
    }
}

struct VoronoiOctave {
    float distance;
    float3 colour, position;
};

__forceinline__ __device__ VoronoiOctave voronoiOctave(const VoronoiParams& v, float3 p)
{
    const float3 cellF = make_float3(floorf(p.x), floorf(p.y), v.is2d ? 0.0f : floorf(p.z));
    const float3 local = make_float3(p.x - cellF.x, p.y - cellF.y, v.is2d ? 0.0f : p.z - cellF.z);
    const int3 cell = make_int3(int(cellF.x), int(cellF.y), int(cellF.z));
    VoronoiOctave out;
    if (v.feature == 2 && v.smoothness != 0.0f) {
        const int zs = v.is2d ? 0 : 2;
        float dist = 0.0f, h = -1.0f;
        float3 colour = make_float3(0.0f, 0.0f, 0.0f), pos = colour;
        for (int k = -zs; k <= zs; ++k)
            for (int j = -2; j <= 2; ++j)
                for (int i = -2; i <= 2; ++i) {
                    const int3 c = make_int3(cell.x + i, cell.y + j, cell.z + k);
                    const float3 point = make_float3(float(i), float(j), float(k)) + cellPoint(v.is2d, c) * v.randomness;
                    const float d = voronoiDistance(point, local, v);
                    if (h == -1.0f) {
                        h = 1.0f;
                    } else {
                        const float t = fminf(fmaxf(0.5f + 0.5f * (dist - d) / v.smoothness, 0.0f), 1.0f);
                        h = t * t * (3.0f - 2.0f * t);
                    }
                    float corr = v.smoothness * h * (1.0f - h);
                    dist = dist + (d - dist) * h - corr;
                    corr /= 1.0f + 3.0f * v.smoothness;
                    const float3 cc = cellColour(v.is2d, c);
                    const float3 cv = make_float3(corr, corr, corr);
                    colour = colour + (cc - colour) * h - cv;
                    pos = pos + (point - pos) * h - cv;
                }
        out.distance = dist;
        out.colour = colour;
        out.position = cellF + pos;
        if (v.is2d)
            out.position.z = 0.0f;
        return out;
    }
    const int zs = v.is2d ? 0 : 1;
    const bool f2 = v.feature == 1;
    float d1 = 3.4028235e38f, d2 = 3.4028235e38f;
    int3 o1 = make_int3(0, 0, 0), o2 = o1;
    float3 p1 = make_float3(0.0f, 0.0f, 0.0f), p2 = p1;
    for (int k = -zs; k <= zs; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const int3 c = make_int3(cell.x + i, cell.y + j, cell.z + k);
                const float3 point = make_float3(float(i), float(j), float(k)) + cellPoint(v.is2d, c) * v.randomness;
                const float d = f2 ? voronoiDistance(point, local, v) : voronoiBound(point, local, v);
                if (d < d1) {
                    d2 = d1; o2 = o1; p2 = p1;
                    d1 = d; o1 = make_int3(i, j, k); p1 = point;
                } else if (f2 && d < d2) {
                    d2 = d; o2 = make_int3(i, j, k); p2 = point;
                }
            }
    const int3 o = f2 ? o2 : o1;
    const float3 point = f2 ? p2 : p1;
    out.distance = f2 ? d2 : voronoiDistance(point, local, v);
    out.colour = cellColour(v.is2d, make_int3(cell.x + o.x, cell.y + o.y, cell.z + o.z));
    out.position = point + cellF;
    return out;
}

__forceinline__ __device__ float voronoiEdge(const VoronoiParams& v, float3 p)
{
    const float3 cellF = make_float3(floorf(p.x), floorf(p.y), v.is2d ? 0.0f : floorf(p.z));
    const float3 local = make_float3(p.x - cellF.x, p.y - cellF.y, v.is2d ? 0.0f : p.z - cellF.z);
    const int3 cell = make_int3(int(cellF.x), int(cellF.y), int(cellF.z));
    const int zs = v.is2d ? 0 : 1;
    float3 closest = make_float3(0.0f, 0.0f, 0.0f);
    float best = 3.4028235e38f;
    for (int k = -zs; k <= zs; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const int3 c = make_int3(cell.x + i, cell.y + j, cell.z + k);
                const float3 to = make_float3(float(i), float(j), float(k)) + cellPoint(v.is2d, c) * v.randomness - local;
                const float d = dot(to, to);
                if (d < best) { best = d; closest = to; }
            }
    best = 3.4028235e38f;
    for (int k = -zs; k <= zs; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const int3 c = make_int3(cell.x + i, cell.y + j, cell.z + k);
                const float3 to = make_float3(float(i), float(j), float(k)) + cellPoint(v.is2d, c) * v.randomness - local;
                const float3 perp = to - closest;
                if (dot(perp, perp) > 0.0001f)
                    best = fminf(best, dot((closest + to) * 0.5f, normalize(perp)));
            }
    return best;
}

__forceinline__ __device__ float voronoiRadius(const VoronoiParams& v, float3 p)
{
    const float3 cellF = make_float3(floorf(p.x), floorf(p.y), v.is2d ? 0.0f : floorf(p.z));
    const float3 local = make_float3(p.x - cellF.x, p.y - cellF.y, v.is2d ? 0.0f : p.z - cellF.z);
    const int3 cell = make_int3(int(cellF.x), int(cellF.y), int(cellF.z));
    const int zs = v.is2d ? 0 : 1;
    float3 closest = make_float3(0.0f, 0.0f, 0.0f);
    int3 co = make_int3(0, 0, 0);
    float best = 3.4028235e38f;
    for (int k = -zs; k <= zs; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const int3 c = make_int3(cell.x + i, cell.y + j, cell.z + k);
                const float3 point = make_float3(float(i), float(j), float(k)) + cellPoint(v.is2d, c) * v.randomness;
                const float3 d = point - local;
                if (dot(d, d) < best) { best = dot(d, d); closest = point; co = make_int3(i, j, k); }
            }
    best = 3.4028235e38f;
    float3 next = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = -zs; k <= zs; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                if (i == 0 && j == 0 && k == 0)
                    continue;
                const int3 o = make_int3(i + co.x, j + co.y, k + co.z);
                const int3 c = make_int3(cell.x + o.x, cell.y + o.y, cell.z + o.z);
                const float3 point = make_float3(float(o.x), float(o.y), float(o.z)) + cellPoint(v.is2d, c) * v.randomness;
                const float3 d = closest - point;
                if (dot(d, d) < best) { best = dot(d, d); next = point; }
            }
    return length(next - closest) * 0.5f;
}

// Voronoi Texture output (0 distance, 1 colour, 2 position, 3 radius) at p (unscaled).
__forceinline__ __device__ float4 voronoi(VoronoiParams v, float3 p, int output)
{
    v.detail = fminf(fmaxf(v.detail, 0.0f), 15.0f);
    v.roughness = fminf(fmaxf(v.roughness, 0.0f), 1.0f);
    v.randomness = fminf(fmaxf(v.randomness, 0.0f), 1.0f);
    v.smoothness = fminf(fmaxf(v.smoothness * 0.5f, 0.0f), 0.5f);
    p = p * v.scale;
    if (v.is2d)
        p.z = 0.0f;
    const bool zeroInput = v.detail == 0.0f || v.roughness == 0.0f;
    const float r = 0.5f + 0.5f * v.randomness;
    if (v.feature == 4) {
        const float radius = voronoiRadius(v, p);
        return make_float4(radius, radius, radius, 1.0f);
    }
    if (v.feature == 3) {
        v.maxDistance = r;
        float amplitude = 1.0f, maxAmp = v.maxDistance, scale = 1.0f, dist = 8.0f;
        for (int i = 0; i <= int(ceilf(v.detail)); ++i) {
            const float od = voronoiEdge(v, p * scale);
            if (zeroInput) { dist = od; break; }
            if (float(i) <= v.detail) {
                maxAmp = lerp1(maxAmp, v.maxDistance / scale, amplitude);
                dist = lerp1(dist, fminf(dist, od / scale), amplitude);
                scale *= v.lacunarity;
                amplitude *= v.roughness;
            } else {
                const float rest = v.detail - floorf(v.detail);
                if (rest != 0.0f) {
                    maxAmp = lerp1(maxAmp, lerp1(maxAmp, v.maxDistance / scale, amplitude), rest);
                    dist = lerp1(dist, fminf(dist, lerp1(dist, fminf(dist, od / scale), amplitude)), rest);
                }
            }
        }
        if (v.normalize)
            dist /= maxAmp;
        return make_float4(dist, dist, dist, 1.0f);
    }
    v.maxDistance = voronoiDistance(make_float3(0.0f, 0.0f, 0.0f), make_float3(r, r, v.is2d ? 0.0f : r), v)
                    * (v.feature == 1 ? 2.0f : 1.0f);
    float amplitude = 1.0f, maxAmp = 0.0f, scale = 1.0f;
    VoronoiOctave acc;
    acc.distance = 0.0f;
    acc.colour = acc.position = make_float3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i <= int(ceilf(v.detail)); ++i) {
        const VoronoiOctave o = voronoiOctave(v, p * scale);
        if (zeroInput) { maxAmp = 1.0f; acc = o; break; }
        const float3 op = o.position * (1.0f / scale);
        if (float(i) <= v.detail) {
            maxAmp += amplitude;
            acc.distance += o.distance * amplitude;
            acc.colour = acc.colour + o.colour * amplitude;
            acc.position = acc.position + (op - acc.position) * amplitude;
            scale *= v.lacunarity;
            amplitude *= v.roughness;
        } else {
            const float rest = v.detail - floorf(v.detail);
            if (rest != 0.0f) {
                maxAmp = lerp1(maxAmp, maxAmp + amplitude, rest);
                acc.distance = lerp1(acc.distance, acc.distance + o.distance * amplitude, rest);
                acc.colour = acc.colour + o.colour * (amplitude * rest);
                const float3 moved = acc.position + (op - acc.position) * amplitude;
                acc.position = acc.position + (moved - acc.position) * rest;
            }
        }
    }
    if (v.normalize) {
        acc.distance /= maxAmp * v.maxDistance;
        acc.colour = acc.colour * (1.0f / maxAmp);
    }
    if (output == 1)
        return make_float4(acc.colour.x, acc.colour.y, acc.colour.z, 1.0f);
    if (output == 2) {
        const float inv = v.scale != 0.0f ? 1.0f / v.scale : 0.0f;
        return make_float4(acc.position.x * inv, acc.position.y * inv, v.is2d ? 0.0f : acc.position.z * inv, 1.0f);
    }
    return make_float4(acc.distance, acc.distance, acc.distance, 1.0f);
}

}  // namespace noise
