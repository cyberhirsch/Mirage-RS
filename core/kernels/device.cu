// Portions ported from Cycles (intern/cycles/kernel/integrator/subsurface_random_walk.h,
// integrator/subsurface.h, closure/bssrdf.h, svm/displace.h, svm/ao.h, svm/bump.h,
// camera/camera.h, sample/mapping.h, light/sample.h, svm/bump.h, geom/primitive.h, util/color.h, svm/color_util.h,
// svm/mix.h, svm/math_util.h, svm/map_range.h, film/adaptive_sampling.h):
// see THIRD_PARTY_NOTICES.md.
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-License-Identifier: Apache-2.0
// OptiX programs: path tracer with a Principled BSDF subset, image textures,
// emissive meshes, an importance-sampled environment map and multiple
// importance sampling.
#include <optix.h>

#include "bsdf.h"
#include "noise.h"
#include "osl_globals.h"
#include "sampler.h"
#include "shared.h"
#include "pointgrid.h"
#include "vec_math.h"

using tlx::Light;
using tlx::Material;
using tlx::NodeOp;
using tlx::TriangleLight;

// A real call, not inlined: for large helpers used at several path vertices. Inlined, they
// raise the raygen programs' register pressure, and the spills slowed real-time paths
// several-fold.
#define TLX_CALL static __noinline__ __device__


extern "C" {
__constant__ tlx::LaunchParams params;
}

// --- Random numbers ---------------------------------------------------------

TLX_FN unsigned int pcgHash(unsigned int v)
{
    const unsigned int state = v * 747796405u + 2891336453u;
    const unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

TLX_FN float nextFloat(unsigned int& rng)
{
    rng = pcgHash(rng);
    return (rng >> 8) * (1.0f / 16777216.0f);
}

// --- Sampling helpers ----------------------------------------------------------

// Uniform direction inside a cone around axis; oneMinusCosMax = 1 - cos(half angle).
TLX_FN float3 sampleCone(float3 axis, float oneMinusCosMax, float u1, float u2)
{
    float3 t, b;
    makeBasis(axis, t, b);
    const float cosT = 1.0f - u1 * oneMinusCosMax;
    const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
    const float phi = 2.0f * TLX_PI * u2;
    return normalize(t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + axis * cosT);
}

// Shirley-Chiu concentric map, unit square to unit disk.
TLX_FN float2 sampleConcentricDisk(float u1, float u2)
{
    const float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f)
        return make_float2(0.0f, 0.0f);
    float r, phi;
    if (fabsf(a) > fabsf(b)) {
        r = a;
        phi = (TLX_PI * 0.25f) * (b / a);
    } else {
        r = b;
        phi = TLX_PI * 0.5f - (TLX_PI * 0.25f) * (a / b);
    }
    return make_float2(r * cosf(phi), r * sinf(phi));
}

TLX_FN float powerHeuristic(float a, float b)
{
    const float a2 = a * a;
    return a2 / (a2 + b * b);
}

// --- Materials -------------------------------------------------------------------

TLX_FN float srgbToLinear(float c)
{
    return c <= 0.04045f ? c * (1.0f / 12.92f) : powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

// A UDIM atlas (tlx_set_texture_tiles) maps uv into the cell of tile (floor u, floor v),
// inside its one-pixel border; false outside the grid.
TLX_FN bool atlasUv(int tex, float2& uv)
{
    const float4 g = params.textureTiles[tex];
    if (g.x == 0.0f)
        return true;
    const float tu = floorf(uv.x), tv = floorf(uv.y);
    if (tu < 0.0f || tv < 0.0f || tu >= g.x || tv >= g.y)
        return false;
    uv.x = (tu + g.z + (uv.x - tu) * (1.0f - 2.0f * g.z)) / g.x;
    uv.y = (tv + g.w + (uv.y - tv) * (1.0f - 2.0f * g.w)) / g.y;
    return true;
}

// A filtered texel: premultiplied colour divided by alpha after filtering where the node
// uses its Alpha output (as Cycles), then decoded from sRGB.
TLX_FN float4 textureFiltered(int tex, float2 uv)
{
    float4 c = tex2D<float4>(params.textures[tex], uv.x, uv.y);
    const unsigned char flags = params.textureFlags[tex];
    if (flags & tlx::TEXTURE_ASSOCIATED) {
        const float k = c.w > 0.0f ? 1.0f / c.w : 0.0f;
        c = make_float4(c.x * k, c.y * k, c.z * k, c.w);
    }
    if (flags & tlx::TEXTURE_SRGB)
        c = make_float4(srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z), c.w);
    return c;
}

TLX_FN float3 textureColor(int tex, float2 uv)
{
    if (!atlasUv(tex, uv))
        return make_float3(0.0f, 0.0f, 0.0f);
    const float4 c = textureFiltered(tex, uv);
    return make_float3(c.x, c.y, c.z);
}

TLX_FN const Material& materialFor(unsigned int id)
{
    return params.materials[id < params.numMaterials ? id : 0u];
}

// --- Node programs -----------------------------------------------------------------

// What a node program can read about the shading point and the ray.
struct NodeCtx {
    float2 uv;
    float3 objectPos;
    float3 normal;
    float3 trueNormal;      // the triangle's, unflipped (Geometry True Normal, Backfacing)
    unsigned int rayFlags;  // NODE_RAY_*
    int depth;
    int transparentDepth;
    float3 position;        // world space
    float3 incoming;        // unit, from the point towards where the ray came from
    unsigned int instance;  // instance index, ~0 = unknown
    float rayLength;
    float4 color;           // colour attribute
    float4 curve = {0.0f, 0.0f, 0.0f, -1.0f};  // Curves Info: intercept, length, random, thickness; w < 0 off curves
    const float3* worldToObject = nullptr;  // rows of the instance's 3x3, null where unknown
    float3 dpdu = {0.0f, 0.0f, 0.0f}, dpdv = {0.0f, 0.0f, 0.0f};  // world position along the UV map
    float3 restOffset = {0.0f, 0.0f, 0.0f};  // rest minus object position: Generated uses the rest shape
    float3 undispPos = {0.0f, 0.0f, 0.0f};     // world, undisplaced (true displacement)
    Sampler sampler = {0u, 0u};  // the path's, where a program may trace (Ambient Occlusion)
    float3 undispNormal = {0.0f, 0.0f, 0.0f};  // world, undisplaced; zero = no undisplaced surface
};

// The step of bump axis 1 or 2: a small offset in the tangent plane, as Cycles' Bump node
// steps along the ray differentials (the result does not depend on the step's size).
TLX_FN float3 bumpDelta(const NodeCtx& ctx, int axis)
{
    const float3 n = ctx.normal;
    const float3 a = fabsf(n.x) > 0.9f ? make_float3(0.0f, 1.0f, 0.0f) : make_float3(1.0f, 0.0f, 0.0f);
    const float3 tx = normalize(cross(a, n));
    const float eps = 1e-4f * ctx.rayLength + 1e-5f * length(ctx.position) + 1e-6f;
    return (axis == 1 ? tx : cross(n, tx)) * eps;
}

// ctx with the shading point of base moved along bump axis (0: not moved): position,
// object position and UV, as Cycles offsets every texture coordinate for a bump height.
// undisplaced: from the surface before true displacement (Cycles' svm_node_enter_bump_eval
// for Displacement and Bump), where the mesh has one.
TLX_FN void bumpOffset(NodeCtx& ctx, const NodeCtx& from, int axis, bool undisplaced)
{
    NodeCtx u;
    const bool und = undisplaced && dot(from.undispNormal, from.undispNormal) > 0.0f;
    if (und) {
        u = from;
        u.position = from.undispPos;
        u.objectPos = from.objectPos + from.restOffset;
        u.restOffset = make_float3(0.0f, 0.0f, 0.0f);
        u.normal = from.undispNormal;
    }
    const NodeCtx& base = und ? u : from;
    ctx.position = base.position;
    ctx.objectPos = base.objectPos;
    ctx.restOffset = base.restOffset;
    ctx.normal = base.normal;
    ctx.uv = base.uv;
    if (axis == 0)
        return;
    const float3 d = bumpDelta(base, axis);
    ctx.position = base.position + d;
    const float3* w = base.worldToObject;
    ctx.objectPos = base.objectPos + (w ? make_float3(dot(w[0], d), dot(w[1], d), dot(w[2], d)) : d);
    const float uu = dot(base.dpdu, base.dpdu), uv = dot(base.dpdu, base.dpdv), vv = dot(base.dpdv, base.dpdv);
    const float det = uu * vv - uv * uv;
    if (det > 1e-30f) {
        const float pu = dot(d, base.dpdu), pv = dot(d, base.dpdv);
        ctx.uv = make_float2(base.uv.x + (vv * pu - uv * pv) / det, base.uv.y + (uu * pv - uv * pu) / det);
    }
}

// A context without a ray (light sampling): only uv and the normal are known.
// Object motion blur: the shutter time of this thread's current sample (set by
// primaryRay), 0 without motion.
TLX_FN float rayTime()
{
    if (!params.rayTimes)
        return 0.0f;
    const uint3 i = optixGetLaunchIndex();
    const unsigned int k = i.y * optixGetLaunchDimensions().x + i.x;
    return k < params.numRayTimes ? params.rayTimes[k] : 0.0f;
}

TLX_FN NodeCtx rayless(float2 uv, float3 normal)
{
    NodeCtx ctx;
    ctx.uv = uv;
    ctx.objectPos = ctx.position = make_float3(0.0f, 0.0f, 0.0f);
    ctx.normal = ctx.incoming = ctx.trueNormal = normal;
    ctx.rayFlags = tlx::NODE_RAY_SHADOW;
    ctx.depth = 1;
    ctx.transparentDepth = 0;
    ctx.instance = ~0u;
    ctx.rayLength = 0.0f;
    ctx.color = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    return ctx;
}

TLX_FN float4 textureRgba(int tex, float2 uv)
{
    if (!atlasUv(tex, uv))
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return textureFiltered(tex, uv);
}

TLX_FN float3 xyz(float4 v) { return make_float3(v.x, v.y, v.z); }
TLX_FN float4 rgba(float3 c, float a = 1.0f) { return make_float4(c.x, c.y, c.z, a); }
TLX_FN float4 splat4(float v) { return make_float4(v, v, v, v); }
TLX_FN float saturatef(float v) { return fminf(fmaxf(v, 0.0f), 1.0f); }
TLX_FN float fractf(float v) { return v - floorf(v); }

TLX_FN float3 rgbToHsv(float3 c)
{
    const float cmax = fmaxf(c.x, fmaxf(c.y, c.z)), cmin = fminf(c.x, fminf(c.y, c.z));
    const float delta = cmax - cmin;
    float h = 0.0f, s = 0.0f;
    if (cmax != 0.0f)
        s = delta / cmax;
    if (s != 0.0f) {
        const float rc = (cmax - c.x) / delta, gc = (cmax - c.y) / delta, bc = (cmax - c.z) / delta;
        if (c.x == cmax)
            h = bc - gc;
        else if (c.y == cmax)
            h = 2.0f + rc - bc;
        else
            h = 4.0f + gc - rc;
        h /= 6.0f;
        if (h < 0.0f)
            h += 1.0f;
    }
    return make_float3(h, s, cmax);
}

TLX_FN float3 hsvToRgb(float3 hsv)
{
    const float h = hsv.x, s = hsv.y, v = hsv.z;
    if (s == 0.0f)
        return make_float3(v, v, v);
    const float hh = (h == 1.0f ? 0.0f : h) * 6.0f;
    const int i = int(floorf(hh));
    const float f = hh - float(i);
    const float p = v * (1.0f - s), q = v * (1.0f - s * f), t = v * (1.0f - s * (1.0f - f));
    switch (i) {
    case 0: return make_float3(v, t, p);
    case 1: return make_float3(q, v, p);
    case 2: return make_float3(p, v, t);
    case 3: return make_float3(p, q, v);
    case 4: return make_float3(t, p, v);
    default: return make_float3(v, p, q);
    }
}

TLX_FN float comp(float3 v, int k) { return k == 0 ? v.x : k == 1 ? v.y : v.z; }

// Blend modes in the order of mirage.nodes.BLEND_MODES.
TLX_FN float3 blendColor(int mode, float t, float3 a, float3 b)
{
    const float tm = 1.0f - t;
    float r[3];
    switch (mode) {
    case 1: return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)) * t + a * tm;  // darken
    case 2: return a * (make_float3(tm, tm, tm) + b * t);                                         // multiply
    case 3:                                                                                       // burn
        for (int k = 0; k < 3; ++k) {
            const float d = tm + t * comp(b, k);
            r[k] = d <= 0.0f ? 0.0f : saturatef(1.0f - (1.0f - comp(a, k)) / d);
        }
        return make_float3(r[0], r[1], r[2]);
    case 4: return make_float3(fmaxf(a.x, b.x * t), fmaxf(a.y, b.y * t), fmaxf(a.z, b.z * t));    // lighten
    case 5: return one3() - (make_float3(tm, tm, tm) + (one3() - b) * t) * (one3() - a);          // screen
    case 6:                                                                                       // dodge
        for (int k = 0; k < 3; ++k) {
            r[k] = comp(a, k);
            if (r[k] != 0.0f) {
                const float d = 1.0f - t * comp(b, k);
                r[k] = d <= 0.0f ? 1.0f : fminf(r[k] / d, 1.0f);
            }
        }
        return make_float3(r[0], r[1], r[2]);
    case 7: return a + b * t;                                                                     // add
    case 8:                                                                                       // overlay
        for (int k = 0; k < 3; ++k) {
            const float ak = comp(a, k), bk = comp(b, k);
            r[k] = ak < 0.5f ? ak * (tm + 2.0f * t * bk) : 1.0f - (tm + 2.0f * t * (1.0f - bk)) * (1.0f - ak);
        }
        return make_float3(r[0], r[1], r[2]);
    case 9: {                                                                                     // soft light
        const float3 scr = one3() - (one3() - b) * (one3() - a);
        return a * tm + ((one3() - a) * b * a + a * scr) * t;
    }
    case 10: return a + (b * 2.0f - one3()) * t;                                                  // linear light
    case 11: {                                                                                    // difference
        const float3 d = a - b;
        return a * tm + make_float3(fabsf(d.x), fabsf(d.y), fabsf(d.z)) * t;
    }
    case 12: return a * tm + (a + b - a * b * 2.0f) * t;                                          // exclusion
    case 13: return a - b * t;                                                                    // subtract
    case 14: return make_float3(b.x != 0.0f ? tm * a.x + t * a.x / b.x : a.x,                     // divide
                                b.y != 0.0f ? tm * a.y + t * a.y / b.y : a.y,
                                b.z != 0.0f ? tm * a.z + t * a.z / b.z : a.z);
    case 15: case 16: case 17: case 18: {                                                         // hue, saturation, value, color
        const float3 ha = rgbToHsv(a), hb = rgbToHsv(b);
        float3 h = ha;
        if (mode == 15) {
            if (hb.y == 0.0f) return a;
            h.x = hb.x;
        } else if (mode == 16) {
            if (ha.y == 0.0f) return a;
            h.y = hb.y;
        } else if (mode == 17) {
            h.z = hb.z;
        } else {
            if (hb.y == 0.0f) return a;
            h.x = hb.x;
            h.y = hb.y;
        }
        return a * tm + hsvToRgb(h) * t;
    }
    default: return a * tm + b * t;                                                               // mix
    }
}

// Math node operations in the order of mirage.nodes.MATH_OPS.
TLX_FN float mathOp(int op, float a, float b, float c)
{
    switch (op) {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    case 3: return b != 0.0f ? a / b : 0.0f;
    case 4: return a * b + c;
    case 5: return (a >= 0.0f || b == floorf(b)) ? powf(a, b) : 0.0f;
    case 6: return (a > 0.0f && b > 0.0f && b != 1.0f) ? logf(a) / logf(b) : 0.0f;
    case 7: return a > 0.0f ? sqrtf(a) : 0.0f;
    case 8: return a > 0.0f ? rsqrtf(a) : 0.0f;
    case 9: return fabsf(a);
    case 10: return expf(a);
    case 11: return fminf(a, b);
    case 12: return fmaxf(a, b);
    case 13: return a < b ? 1.0f : 0.0f;
    case 14: return a > b ? 1.0f : 0.0f;
    case 15: return a > 0.0f ? 1.0f : (a < 0.0f ? -1.0f : 0.0f);
    case 16: return fabsf(a - b) <= fmaxf(c, 1e-5f) ? 1.0f : 0.0f;
    case 17: {  // smooth minimum
        if (c == 0.0f) return fminf(a, b);
        const float h = fmaxf(c - fabsf(a - b), 0.0f) / c;
        return fminf(a, b) - h * h * h * c * (1.0f / 6.0f);
    }
    case 18: {  // smooth maximum
        if (c == 0.0f) return fmaxf(a, b);
        const float h = fmaxf(c - fabsf(a - b), 0.0f) / c;
        return fmaxf(a, b) + h * h * h * c * (1.0f / 6.0f);
    }
    case 19: return floorf(a + 0.5f);
    case 20: return floorf(a);
    case 21: return ceilf(a);
    case 22: return truncf(a);
    case 23: return a - floorf(a);
    case 24: return b != 0.0f ? fmodf(a, b) : 0.0f;
    case 25: return b != 0.0f ? a - floorf(a / b) * b : 0.0f;
    case 26: {  // wrap a into [c, b)
        const float range = b - c;
        return range != 0.0f ? a - range * floorf((a - c) / range) : c;
    }
    case 27: return b != 0.0f ? floorf(a / b) * b : 0.0f;
    case 28: {  // ping-pong
        if (b == 0.0f) return 0.0f;
        const float f = fractf((a - b) / (2.0f * b));
        return fabsf(f * 2.0f * b - b);
    }
    case 29: return sinf(a);
    case 30: return cosf(a);
    case 31: return tanf(a);
    case 32: return (a >= -1.0f && a <= 1.0f) ? asinf(a) : 0.0f;
    case 33: return (a >= -1.0f && a <= 1.0f) ? acosf(a) : 0.0f;
    case 34: return atanf(a);
    case 35: return atan2f(a, b);
    case 36: return sinhf(a);
    case 37: return coshf(a);
    case 38: return tanhf(a);
    case 39: return a * (TLX_PI / 180.0f);
    case 40: return a * (180.0f / TLX_PI);
    default: return 0.0f;
    }
}

// Vector math operations in the order of mirage.nodes.VECTOR_OPS.
TLX_FN float4 vectorOp(int op, float3 a, float3 b, float3 c, float scale)
{
    switch (op) {
    case 0: return rgba(a + b);
    case 1: return rgba(a - b);
    case 2: return rgba(a * b);
    case 3: return rgba(make_float3(b.x != 0.0f ? a.x / b.x : 0.0f, b.y != 0.0f ? a.y / b.y : 0.0f,
                                    b.z != 0.0f ? a.z / b.z : 0.0f));
    case 4: return rgba(a * b + c);
    case 5: return rgba(cross(a, b));
    case 6: return splat4(dot(a, b));
    case 7: return splat4(length(a - b));
    case 8: return splat4(length(a));
    case 9: return rgba(a * scale);
    case 10: return rgba(dot(a, a) > 0.0f ? normalize(a) : a);
    case 11: return rgba(make_float3(fabsf(a.x), fabsf(a.y), fabsf(a.z)));
    case 12: return rgba(make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)));
    case 13: return rgba(make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)));
    case 14: return rgba(make_float3(floorf(a.x), floorf(a.y), floorf(a.z)));
    case 15: return rgba(make_float3(ceilf(a.x), ceilf(a.y), ceilf(a.z)));
    case 16: return rgba(make_float3(fractf(a.x), fractf(a.y), fractf(a.z)));
    case 17: return rgba(make_float3(sinf(a.x), sinf(a.y), sinf(a.z)));
    case 18: return rgba(make_float3(cosf(a.x), cosf(a.y), cosf(a.z)));
    default: return rgba(a);
    }
}

// A 256-entry lookup table in nodeConsts, over [0, 1].
TLX_FN float4 lut(int base, float t, bool constant)
{
    const float x = saturatef(t) * 255.0f;
    if (constant)
        return params.nodeConsts[base + int(fminf(floorf(x + 0.5f), 255.0f))];
    const int i = min(int(x), 254);
    const float f = x - float(i);
    const float4 a = params.nodeConsts[base + i], b = params.nodeConsts[base + i + 1];
    return make_float4(a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f, a.z + (b.z - a.z) * f, a.w + (b.w - a.w) * f);
}

TLX_FN float mapRange(int mode, float v, float4 k, bool clampResult)
{
    float f = k.y != k.x ? (v - k.x) / (k.y - k.x) : 0.0f;
    if (mode == 1) {
        f = saturatef(f);
        f = f * f * (3.0f - 2.0f * f);
    } else if (mode == 2) {
        f = saturatef(f);
        f = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    }
    float r = k.z + f * (k.w - k.z);
    if (clampResult && mode == 0)
        r = k.w > k.z ? fminf(fmaxf(r, k.z), k.w) : fminf(fmaxf(r, k.w), k.z);
    return r;
}

// A Normal Map node's normal: colour c (0..1) in space, mixed with n by strength.
TLX_FN float3 normalMapped(float3 col, int space, float strength, float3 n, float3 dpdu, float3 dpdv,
                           const float3* worldToObject)
{
    const float3 c = col * 2.0f - make_float3(1.0f, 1.0f, 1.0f);
    float3 mapped;
    if (space == tlx::NORMAL_OBJECT && worldToObject) {
        // Normals transform by the transpose of the world-to-object matrix.
        mapped = worldToObject[0] * c.x + worldToObject[1] * c.y + worldToObject[2] * c.z;
    } else if (space == tlx::NORMAL_OBJECT || space == tlx::NORMAL_WORLD) {
        mapped = c;
    } else {
        const float3 t = dpdu - n * dot(n, dpdu);
        if (dot(t, t) < 1e-20f)
            return n;
        const float3 tn = normalize(t);
        float3 bn = cross(n, tn);
        if (dot(bn, dpdv) < 0.0f)
            bn = -bn;  // mirrored UVs
        mapped = c.x * tn + c.y * bn + c.z * n;
    }
    if (dot(mapped, mapped) > 1e-20f)
        n = normalize(n + (normalize(mapped) - n) * fmaxf(strength, 0.0f));
    return n;
}

// Dekal decals projected natively: Dekal's per-hit maths for native renderers (its
// docs/mirage_interface.md section 4, CORE_VERSION 13), equal to what its DCL_Core and
// DCL_ApplyNormal node graphs compute. Decals composite in order onto the incoming value v
// of one channel (0 colour, 1 roughness, 2 normal, 3 height).
TLX_FN float3 decalUnrotate(float3 v, float c, float s)  // Vector Rotate about Z by -rotation
{
    return make_float3(c * v.x + s * v.y, -s * v.x + c * v.y, v.z);
}

TLX_FN float3 decalSlope(float x, float y, float scale)  // (2x - 1, 2y - 1, 0) * (-scale / zof)
{
    const float3 e = make_float3(2.0f * x - 1.0f, 2.0f * y - 1.0f, 0.0f);
    return e * (-scale / sqrtf(fmaxf(1.0f - (e.x * e.x + e.y * e.y), 1e-6f)));
}

TLX_FN float4 decalOp(const NodeOp& o, const NodeCtx& ctx, float4 v)
{
    const int channel = o.i0;
    const unsigned int need = channel == 0 ? tlx::DECAL_CH_COLOR : channel == 1 ? tlx::DECAL_CH_ROUGH
                            : channel == 2 ? tlx::DECAL_CH_NORMAL : tlx::DECAL_CH_HEIGHT;
    const bool back = dot(ctx.trueNormal, ctx.incoming) < 0.0f;
    const float3 Ng = back ? ctx.normal * -1.0f : ctx.normal;  // Geometry Normal
    const float3 P = ctx.position;
    const unsigned int layers = ctx.instance < params.numDecalLayers ? params.decalLayers[ctx.instance] : ~0u;
    for (unsigned int i = 0; i < params.numDecals; ++i) {
        const float4* d = params.decals + i * tlx::DECAL_FLOAT4S;
        const unsigned int flags = unsigned(d[4].w);
        if (!(flags & need))
            continue;
        if (P.x < d[3].x || P.y < d[3].y || P.z < d[3].z || P.x > d[4].x || P.y > d[4].y || P.z > d[4].z)
            continue;
        if (!((layers >> unsigned(d[3].w)) & 1u))
            continue;
        const float3 inv0 = xyz(d[0]), inv1 = xyz(d[1]), inv2 = xyz(d[2]);
        const float3 q = P - make_float3(d[0].w, d[1].w, d[2].w);
        const float3 l = make_float3(dot(q, inv0), dot(q, inv1), dot(q, inv2));
        if (!(fmaxf(fabsf(l.x), fmaxf(fabsf(l.y), fabsf(l.z))) < 1.0f))
            continue;
        const float depth = saturatef((1.0f - fabsf(l.z)) / d[7].z);
        const float angle = saturatef(dot(Ng, normalize(inv2)) * d[8].z + d[8].w);
        const float mask = depth * angle;
        if (mask <= 0.0f)
            continue;
        // Decal UV: Mapping (Point) with scale s, rotation about Z, location, then fraction.
        const float cr = d[11].z, sr = d[11].w;
        const float sx = l.x * d[7].x, sy = l.y * d[7].y;
        const float fu = fractf(cr * sx - sr * sy + d[8].x), fv = fractf(sr * sx + cr * sy + d[8].y);
        const float2 uv = make_float2(fu * d[5].z + d[5].x, fv * d[5].w + d[5].y);
        const int texColor = int(d[6].x), texData = int(d[6].y), texNormal = int(d[6].z), texSlope = int(d[6].w);
        float4 colorPage = make_float4(0.0f, 0.0f, 0.0f, 0.0f), data = make_float4(0.5f, 1.0f, 0.5f, 0.5f);
        if ((flags & tlx::DECAL_SAMPLE_COLOR) && texColor >= 0)
            colorPage = textureRgba(texColor, uv);
        if (texData >= 0 && (flags & (tlx::DECAL_MAP_MASK | tlx::DECAL_MAP_ROUGH | tlx::DECAL_MAP_DISP)))
            data = textureRgba(texData, uv);
        const float w = (flags & tlx::DECAL_MAP_MASK) ? mask * data.y
                      : (flags & tlx::DECAL_SAMPLE_COLOR) ? mask * colorPage.w : mask;
        if (channel == 0) {
            const float fc = saturatef(w * d[9].x);
            const float3 A = xyz(v), B = xyz(colorPage);
            const int blend = int(d[11].y);
            float3 out;
            if (blend == 1) {
                out = A + (A * B - A) * fc;
            } else if (blend == 2) {
                const float g = 1.0f - fc;
                out = make_float3(
                    A.x < 0.5f ? A.x * (g + 2.0f * fc * B.x) : 1.0f - (g + 2.0f * fc * (1.0f - B.x)) * (1.0f - A.x),
                    A.y < 0.5f ? A.y * (g + 2.0f * fc * B.y) : 1.0f - (g + 2.0f * fc * (1.0f - B.y)) * (1.0f - A.y),
                    A.z < 0.5f ? A.z * (g + 2.0f * fc * B.z) : 1.0f - (g + 2.0f * fc * (1.0f - B.z)) * (1.0f - A.z));
            } else {
                out = A + (B - A) * fc;
            }
            v = rgba(out, v.w);
        } else if (channel == 1) {
            const float target = (flags & tlx::DECAL_MAP_ROUGH) ? data.x : d[9].y;
            v.x += (target - v.x) * (w * d[9].z);
        } else if (channel == 2) {
            const float c = cr, s = sr;
            float3 g = make_float3(0.0f, 0.0f, 0.0f);
            const bool normalMap = flags & tlx::DECAL_MAP_NORMAL, bumpMap = flags & tlx::DECAL_MAP_BUMP;
            const bool dispMap = flags & tlx::DECAL_MAP_DISP;
            float4 np = make_float4(0.5f, 0.5f, 0.5f, 0.5f);
            if ((normalMap || bumpMap) && texNormal >= 0)
                np = textureRgba(texNormal, uv);
            if (normalMap) {
                const float3 r = decalUnrotate(make_float3(2.0f * np.x - 1.0f, 2.0f * np.y - 1.0f, 0.0f), c, s);
                g = g + r * (-d[9].w / sqrtf(fmaxf(1.0f - (r.x * r.x + r.y * r.y), 1e-6f)));
            }
            float3 h = make_float3(0.0f, 0.0f, 0.0f);
            if (bumpMap)
                h = h + decalSlope(np.z, np.w, d[10].x);
            if (dispMap && (o.flags & 1)) {
                const float4 sp = texSlope >= 0 ? textureRgba(texSlope, uv) : make_float4(0.5f, 0.5f, 0.5f, 0.5f);
                h = h + decalSlope(sp.x, sp.y, d[10].y * d[10].w);
            }
            if (bumpMap || dispMap) {
                const float3 rh = decalUnrotate(h, c, s);
                // tiling / size per component, size = |C_i| = 1 / |Inv_i|
                g = g + make_float3(rh.x * d[7].x * length(inv0), rh.y * d[7].y * length(inv1),
                                    rh.z * d[7].z * length(inv2));
            }
            const float3 N = xyz(v);
            const float3 Tn = normalize(inv0);
            const float3 t = normalize(Tn - Ng * dot(Tn, Ng));
            const float3 b = cross(Ng, t);
            const float3 dn = normalize(make_float3(g.x * -1.0f, g.y * -1.0f, 1.0f));
            const float3 tt = make_float3(dot(N, t), dot(N, b), dot(N, Ng) + 1.0f);
            const float3 u = make_float3(-dn.x, -dn.y, dn.z);
            const float k = dot(tt, u) / fmaxf(tt.z, 1e-4f);
            const float3 rr = tt * k - u;
            const float3 wN = t * rr.x + b * rr.y + Ng * rr.z;
            v = rgba(normalize(N + (wN - N) * w), v.w);
        } else {
            const float wd = w * d[10].w;
            const float hd = (data.w - d[10].z) * d[10].y;
            const float H = v.x, base = o.k.y;
            const int blend = int(d[11].x);
            v.x = blend == 0 ? hd * wd + H
                : blend == 2 ? H + ((base + hd) - H) * wd
                             : H + (fmaxf(H, base + hd) - H) * wd;
        }
    }
    return channel == 1 || channel == 3 ? splat4(v.x) : v;  // float channels splatted, as float ops
}

TLX_FN unsigned int hashFloat3(float3 v);  // below

// Blackbody colour in Rec.709 (Cycles' svm_math_blackbody_color_rec709 and its tables):
// fits a / t + b t + c (red, green) and ((a t + b) t + c) t + d (blue) over 800-12000 K.
TLX_FN float3 blackbodyRec709(float t)
{
    if (t >= 12000.0f)
        return make_float3(0.8262954810464208f, 0.9945080501520986f, 1.566307710274283f);
    if (t < 800.0f)
        return make_float3(5.413294490189271f, -0.20319390035873933f, -0.0822535242887164f);
    const float R[7][3] = {
        {1.61919106e+03f, -2.05010916e-03f, 5.02995757e+00f}, {2.48845471e+03f, -1.11330907e-03f, 3.22621544e+00f},
        {3.34143193e+03f, -4.86551192e-04f, 1.76486769e+00f}, {4.09461742e+03f, -1.27446582e-04f, 7.25731635e-01f},
        {4.67028036e+03f, 2.91258199e-05f, 1.26703442e-01f}, {4.59509185e+03f, 2.87495649e-05f, 1.50345020e-01f},
        {3.78717450e+03f, 9.35907826e-06f, 3.99075871e-01f}};
    const float G[7][3] = {
        {-4.88999748e+02f, 6.04330754e-04f, -7.55807526e-02f}, {-7.55994277e+02f, 3.16730098e-04f, 4.78306139e-01f},
        {-1.02363977e+03f, 1.20223470e-04f, 9.36662319e-01f}, {-1.26571316e+03f, 4.87340896e-06f, 1.27054498e+00f},
        {-1.42529332e+03f, -4.01150431e-05f, 1.43972784e+00f}, {-1.17554822e+03f, -2.16378048e-05f, 1.30408023e+00f},
        {-5.00799571e+02f, -4.59832026e-06f, 1.09098763e+00f}};
    const float B[7][4] = {
        {5.96945309e-11f, -4.85742887e-08f, -9.70622247e-05f, -4.07936148e-03f},
        {2.40430366e-11f, 5.55021075e-08f, -1.98503712e-04f, 2.89312858e-02f},
        {-1.40949732e-11f, 1.89878968e-07f, -3.56632824e-04f, 9.10767778e-02f},
        {-3.61460868e-11f, 2.84822009e-07f, -4.93211319e-04f, 1.56723440e-01f},
        {-1.97075738e-11f, 1.75359352e-07f, -2.50542825e-04f, -2.22783266e-02f},
        {-1.61997957e-13f, -1.64216008e-08f, 3.86216271e-04f, -7.38077418e-01f},
        {6.72650283e-13f, -2.73078809e-08f, 4.24098264e-04f, -7.52335691e-01f}};
    const int i = t >= 6365.0f ? 6 : t >= 3315.0f ? 5 : t >= 1902.0f ? 4 : t >= 1449.0f ? 3
                : t >= 1167.0f ? 2 : t >= 965.0f ? 1 : 0;
    const float ti = 1.0f / t;
    return make_float3(R[i][0] * ti + R[i][1] * t + R[i][2], G[i][0] * ti + G[i][1] * t + G[i][2],
                       ((B[i][0] * t + B[i][1]) * t + B[i][2]) * t + B[i][3]);
}

TLX_FN float4 runOp(const NodeOp& o, const NodeCtx& ctx, const float4* r)
{
    const float4 a = o.a >= 0 ? r[o.a] : o.k;
    const float4 b = o.b >= 0 ? r[o.b] : o.k;
    const float4 c = o.c >= 0 ? r[o.c] : o.k;
    switch (o.op) {
    case tlx::OP_CONST: return o.k;
    case tlx::OP_DECAL: return decalOp(o, ctx, a);
    case tlx::OP_HAIR_INFO: {
        // As Cycles' svm_node_hair_info; the tangent normal as curve_tangent_normal.
        const bool strand = ctx.curve.w >= 0.0f;
        switch (o.i0) {
        case 0: return splat4(strand ? 1.0f : 0.0f);
        case 1: return splat4(strand ? ctx.curve.x : 0.0f);
        case 2: return splat4(strand ? ctx.curve.y : 0.0f);
        case 3: return splat4(strand ? ctx.curve.w : 0.0f);
        case 4: {
            if (!strand || dot(ctx.dpdu, ctx.dpdu) <= 0.0f)
                return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
            const float3 t = ctx.incoming - ctx.dpdu * (dot(ctx.dpdu, ctx.incoming) / dot(ctx.dpdu, ctx.dpdu));
            return rgba(normalize(t));
        }
        case 5: return splat4(strand ? ctx.curve.z : 0.0f);
        default: return splat4(0.0f);
        }
    }
    case tlx::OP_BLACKBODY: {
        const float3 bb = blackbodyRec709(a.x);
        if (o.i0 == 0)  // the Blackbody node
            return rgba(make_float3(fmaxf(bb.x, 0.0f), fmaxf(bb.y, 0.0f), fmaxf(bb.z, 0.0f)));
        // Principled Volume (Cycles' svm_node_principled_volume): Stefan-Boltzmann intensity.
        const float intensity = o.b >= 0 ? b.x : o.k.y;
        const float T = fmaxf(a.x, 0.0f), T4 = (T * T) * (T * T);
        const float I = 5.670373e-8f * 1e-6f / TLX_PI * (1.0f + (T4 - 1.0f) * intensity);
        return intensity > 0.0f && I > 0.0f ? rgba(blackbodyRec709(T) * I) : make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    case tlx::OP_UV: return make_float4(ctx.uv.x, ctx.uv.y, 0.0f, 1.0f);
    case tlx::OP_OBJECT: return rgba(ctx.objectPos);
    case tlx::OP_GENERATED: {
        // The instance's texture space (Cycles: the mesh's, applied to its undeformed positions).
        // Displacement evaluation (instance ~0u) carries its object's in dispTexSpace.
        const bool known = ctx.instance < params.numInstanceInfo;
        const float4 lo = known ? params.instanceInfo[5 * ctx.instance + 3] : params.dispTexSpace[0];
        const float4 inv = known ? params.instanceInfo[5 * ctx.instance + 4] : params.dispTexSpace[1];
        // Cycles' Generated takes the rest shape: undisplaced, or the rest_position attribute.
        const float3 p = ctx.objectPos + ctx.restOffset;
        return rgba(make_float3((p.x - lo.x) * inv.x, (p.y - lo.y) * inv.y, (p.z - lo.z) * inv.z));
    }
    case tlx::OP_NORMAL: {
        // Texture Coordinate Normal is object space: n times the inverse of the world-to-object
        // transpose, i.e. dotted with the rows' pairwise cross products.
        if (!ctx.worldToObject)
            return rgba(ctx.normal);
        const float3* m = ctx.worldToObject;
        const float3 n = make_float3(dot(cross(m[1], m[2]), ctx.normal), dot(cross(m[2], m[0]), ctx.normal),
                                     dot(cross(m[0], m[1]), ctx.normal));
        return rgba(normalize(n));
    }
    case tlx::OP_MATRIX: {
        const float4 x = params.nodeConsts[o.i0], y = params.nodeConsts[o.i0 + 1], z = params.nodeConsts[o.i0 + 2];
        const float w = o.flags ? 0.0f : 1.0f;
        return make_float4(x.x * a.x + x.y * a.y + x.z * a.z + x.w * w, y.x * a.x + y.y * a.y + y.z * a.z + y.w * w,
                           z.x * a.x + z.y * a.y + z.z * a.z + z.w * w, 1.0f);
    }
    case tlx::OP_TEXTURE: return o.i0 >= 0 ? textureRgba(o.i0, make_float2(a.x, a.y)) : make_float4(1.0f, 0.0f, 1.0f, 1.0f);
    case tlx::OP_MIX: {
        const float t = (o.flags & 2) ? saturatef(c.x) : c.x;
        float3 m = blendColor(o.i0, t, xyz(a), xyz(b));
        if (o.flags & 1)
            m = clamp01(m);
        return rgba(m);
    }
    case tlx::OP_MIX_FLOAT: {
        const float4 t = (o.flags & 4) ? c : splat4(c.x);  // 4: per-component factor
        return make_float4(a.x + (b.x - a.x) * t.x, a.y + (b.y - a.y) * t.y, a.z + (b.z - a.z) * t.z, 1.0f);
    }
    case tlx::OP_SEPARATE: {
        const float3 v = (o.flags & 1) ? rgbToHsv(xyz(a)) : xyz(a);
        return splat4(o.i0 == 3 ? a.w : comp(v, o.i0));
    }
    case tlx::OP_COMBINE: {
        const float3 v = make_float3(a.x, b.x, c.x);
        return rgba((o.flags & 1) ? hsvToRgb(make_float3(fractf(v.x), saturatef(v.y), v.z)) : v);
    }
    case tlx::OP_GRAY: return splat4(o.flags ? (a.x + a.y + a.z) * (1.0f / 3.0f) : luminance(xyz(a)));  // 1: average
    case tlx::OP_SPLAT: return splat4(a.x);
    case tlx::OP_HSV: {
        const float4 k = o.flags ? make_float4(b.x, b.y, b.z, c.x) : o.k;  // 1: hue, sat, val in b, fac in c
        const float3 in = xyz(a);
        float3 h = rgbToHsv(in);
        h.x = fractf(h.x + k.x + 0.5f);
        h.y = saturatef(h.y * k.y);
        h.z *= k.z;
        const float3 m = in + (hsvToRgb(h) - in) * k.w;
        return rgba(make_float3(fmaxf(m.x, 0.0f), fmaxf(m.y, 0.0f), fmaxf(m.z, 0.0f)));
    }
    case tlx::OP_RAMP: return lut(o.i0, a.x, o.flags & 1);
    case tlx::OP_CURVES: {
        const float3 in = xyz(a);
        const float3 out = make_float3(lut(o.i0, in.x, false).x, lut(o.i0, in.y, false).y, lut(o.i0, in.z, false).z);
        return rgba(in + (out - in) * c.x);
    }
    case tlx::OP_MATH: {
        const float v = mathOp(o.i0, a.x, b.x, c.x);
        return splat4((o.flags & 1) ? saturatef(v) : v);
    }
    case tlx::OP_VMATH: return vectorOp(o.i0, xyz(a), xyz(b), xyz(c), (o.flags & 1) ? b.x : o.k.x);
    case tlx::OP_INVERT: return rgba(xyz(a) + (one3() - xyz(a) * 2.0f) * c.x, a.w);
    case tlx::OP_MAP_RANGE: return splat4(mapRange(o.i0, a.x, o.k, o.flags & 1));
    case tlx::OP_NOISE: {
        float4 k = o.k;  // scale, detail, roughness, lacunarity; roughness b and scale c when linked
        if (o.b >= 0) k.z = b.x;
        if (o.c >= 0) k.x = c.x;
        return noise::noiseTexture(xyz(a), k, params.nodeConsts[o.i0].x, o.flags & 1, o.flags & 2);
    }
    case tlx::OP_GRADIENT: return splat4(noise::gradient(o.i0, xyz(a)));
    case tlx::OP_WHITE_NOISE: return noise::whiteNoise(o.i0, xyz(a), o.b >= 0 ? b.x : o.k.x, o.flags & 1);
    case tlx::OP_ENV_UV: {
        float3 d = xyz(a);
        const float len2 = dot(d, d);
        if (!(len2 > 0.0f))
            return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        d = d * rsqrtf(len2);
        if (o.i0 == 0)  // Cycles' direction_to_equirectangular
            return make_float4(0.5f - atan2f(d.y, d.x) * (0.5f * TLX_INV_PI),
                               1.0f - acosf(fminf(fmaxf(d.z, -1.0f), 1.0f)) * TLX_INV_PI, 0.0f, 1.0f);
        d.y -= 1.0f;  // direction_to_mirrorball
        const float div = 2.0f * sqrtf(fmaxf(-0.5f * d.y, 0.0f));
        if (div > 0.0f)
            d = d * (1.0f / div);
        return make_float4(0.5f * (d.x + 1.0f), 0.5f * (d.z + 1.0f), 0.0f, 1.0f);
    }
    case tlx::OP_BUMP: {
        // Cycles' svm_node_set_bump with the step of bumpDelta.
        const float3 n0 = ctx.normal;
        const float3 dx = bumpDelta(ctx, 1), dy = bumpDelta(ctx, 2);
        if (o.flags & 2) {
            // Bump from displacement: the normal of the displaced surface.
            const float3 m = cross(dx + (xyz(b) - xyz(a)), dy + (xyz(c) - xyz(a)));
            return dot(m, m) > 0.0f ? rgba(normalize(m)) : rgba(n0);
        }
        float3 n = n0;
        if (o.flags & 1) {
            const float3 v = xyz(b);
            if (dot(v, v) > 1e-20f)
                n = normalize(v);
        }
        const float3 rx = cross(dy, n), ry = cross(n, dx);
        const float det = dot(dx, rx);
        const float3 g = rx * (a.y - a.x) + ry * (a.z - a.x);
        // Seen from behind, Cycles bumps along the flipped normal.
        const float dist = dot(ctx.trueNormal, ctx.incoming) < 0.0f ? -o.k.y : o.k.y;
        float3 out = n * fabsf(det) - g * (det < 0.0f ? -dist : dist);
        const float len2 = dot(out, out);
        if (!(len2 > 0.0f))
            return rgba(n);
        const float s = fmaxf(o.k.x, 0.0f);
        return rgba(normalize(out * (s * rsqrtf(len2)) + n * (1.0f - s)));
    }
    case tlx::OP_NORMAL_MAP:
        return rgba(normalMapped(xyz(a), o.i0, b.x, ctx.normal, ctx.dpdu, ctx.dpdv, ctx.worldToObject));
    case tlx::OP_DISPLACE: {
        float3 n = ctx.normal;
        if ((o.flags & 1) && ctx.worldToObject) {
            // Cycles: the normal into object space, scaled there, back to world space.
            const float3* w = ctx.worldToObject;
            const float det = dot(w[0], cross(w[1], w[2]));
            if (fabsf(det) > 1e-30f) {
                const float inv = 1.0f / det;  // columns of the object-to-world 3x3
                const float3 c0 = cross(w[1], w[2]) * inv, c1 = cross(w[2], w[0]) * inv, c2 = cross(w[0], w[1]) * inv;
                float3 no = make_float3(dot(c0, n), dot(c1, n), dot(c2, n));
                if (dot(no, no) > 0.0f)
                    no = normalize(no);
                n = c0 * no.x + c1 * no.y + c2 * no.z;
            }
        }
        return rgba(n * ((a.x - b.x) * c.x));
    }
    case tlx::OP_AO:  // traced in runNodes; here unoccluded (shadow rays, as Cycles)
        return (o.flags & 8) ? splat4(1.0f) : a;
    case tlx::OP_CHECKER: return splat4(noise::checker(xyz(a) * o.k.x));
    case tlx::OP_BRICK:
        return noise::brick(xyz(a), o.k, params.nodeConsts[o.i0], o.flags & 255, (o.flags >> 8) & 255);
    case tlx::OP_MAGIC: return noise::magic(xyz(a), o.k, o.i0);
    case tlx::OP_WAVE: return splat4(noise::wave(xyz(a), o.k, params.nodeConsts[o.i0], o.flags));
    case tlx::OP_VORONOI: {
        const float4 e = params.nodeConsts[o.i0];
        noise::VoronoiParams v;
        v.scale = o.k.x; v.detail = o.k.y; v.roughness = o.k.z; v.lacunarity = o.k.w;
        v.smoothness = e.x; v.exponent = e.y; v.randomness = e.z; v.maxDistance = 0.0f;
        v.feature = o.flags & 7; v.metric = (o.flags >> 3) & 3;
        v.is2d = (o.flags >> 5) & 1; v.normalize = (o.flags >> 6) & 1;
        return noise::voronoi(v, xyz(a), (o.flags >> 7) & 3);
    }
    case tlx::OP_FRESNEL: {
        float3 n = o.b >= 0 ? normalize(xyz(b)) : ctx.normal;
        float eta = fmaxf(a.x, 1e-5f);
        if (dot(n, ctx.incoming) < 0.0f) {  // back side: Cycles flips the normal and inverts the IOR
            n = n * -1.0f;
            eta = 1.0f / eta;
        }
        return splat4(fresnelDielectric(dot(ctx.incoming, n), eta));
    }
    case tlx::OP_OBJECT_INFO: {
        if (ctx.instance >= params.numInstanceInfo)
            return o.i0 == 1 || o.i0 == 2 ? make_float4(1.0f, 1.0f, 1.0f, 1.0f) : make_float4(0.0f, 0.0f, 0.0f, o.i0 == 5 ? 1.0f : 0.0f);
        const float4* info = params.instanceInfo + 5 * ctx.instance;
        switch (o.i0) {
        case 0: return make_float4(info[0].x, info[0].y, info[0].z, 1.0f);
        case 1: return info[1];
        case 2: return splat4(info[1].w);
        case 3: return splat4(info[0].w);
        case 5: return make_float4(info[2].y, info[2].z, info[2].w, 1.0f);  // Attribute, type Object
        default: return splat4(info[2].x);
        }
    }
    case tlx::OP_CAMERA: {
        const float3 d = ctx.position - params.camOrigin;
        if (o.i0 == 2) return splat4(length(d));
        const float z = dot(d, normalize(params.camForward));
        if (o.i0 == 1) return splat4(z);
        if (o.i0 == 3) return rgba(make_float3(dot(d, normalize(params.camRight)), dot(d, normalize(params.camUp)), z));
        return rgba(normalize(make_float3(dot(d, normalize(params.camRight)), dot(d, normalize(params.camUp)), z)));
    }
    case tlx::OP_ATTRIBUTE: return ctx.color;
    case tlx::OP_TEXTURE3D: {
        if (o.i0 < 0)
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 uvw = xyz(a);
        if (o.flags & 2) {
            // One voxel per lookup, axis by axis the upper one with its trilinear weight
            // (Cycles' interp_trilinear_stochastic): nonlinear functions of the value then
            // average as in Cycles. Random numbers from the shading point and the seed.
            const float3 P = make_float3(uvw.x * o.k.x - 0.5f, uvw.y * o.k.y - 0.5f, uvw.z * o.k.z - 0.5f);
            const float3 p = make_float3(floorf(P.x), floorf(P.y), floorf(P.z));
            unsigned int h = mixHash(hashFloat3(ctx.position) ^ mixHash(params.seed + 0x9e3779b9u));
            const float r0 = float(h >> 8) * (1.0f / 16777216.0f);
            h = mixHash(h);
            const float r1 = float(h >> 8) * (1.0f / 16777216.0f);
            h = mixHash(h);
            const float r2 = float(h >> 8) * (1.0f / 16777216.0f);
            const float3 q = make_float3(p.x + (r0 < P.x - p.x ? 1.0f : 0.0f), p.y + (r1 < P.y - p.y ? 1.0f : 0.0f),
                                         p.z + (r2 < P.z - p.z ? 1.0f : 0.0f));
            uvw = make_float3((q.x + 0.5f) / o.k.x, (q.y + 0.5f) / o.k.y, (q.z + 0.5f) / o.k.z);
        }
        if (o.flags & 1) {
            const float v = tex3D<float>(params.textures[o.i0], uvw.x, uvw.y, uvw.z);
            return make_float4(v, v, v, v);
        }
        return tex3D<float4>(params.textures[o.i0], uvw.x, uvw.y, uvw.z);
    }
    case tlx::OP_GEOMETRY: {
        // Cycles turns both normals toward the ray on a back face.
        const bool back = dot(ctx.trueNormal, ctx.incoming) < 0.0f;
        switch (o.i0) {
        case 0: return rgba(ctx.position);
        case 1: return rgba(back ? ctx.normal * -1.0f : ctx.normal);
        case 2: return rgba(back ? ctx.trueNormal * -1.0f : ctx.trueNormal);
        case 3: return rgba(ctx.incoming);
        case 4: return splat4(back ? 1.0f : 0.0f);
        case 5: {  // Texture Coordinate Reflection: the incoming direction mirrored about the normal
            const float3 n = back ? ctx.normal * -1.0f : ctx.normal;
            return rgba(n * (2.0f * dot(n, ctx.incoming)) - ctx.incoming);
        }
        default: return splat4(0.0f);
        }
    }
    case tlx::OP_LAYER_WEIGHT: {
        const bool back = dot(ctx.trueNormal, ctx.incoming) < 0.0f;
        const float3 n = o.b >= 0 ? normalize(xyz(b)) : (back ? ctx.normal * -1.0f : ctx.normal);
        float blend = a.x;
        if (o.i0 == 0) {
            const float eta = fmaxf(1.0f - blend, 1e-5f);
            return splat4(fresnelDielectric(dot(ctx.incoming, n), back ? eta : 1.0f / eta));
        }
        float f = fabsf(dot(ctx.incoming, n));
        if (blend != 0.5f) {
            blend = fminf(fmaxf(blend, 0.0f), 1.0f - 1e-5f);
            f = powf(f, blend < 0.5f ? 2.0f * blend : 0.5f / (1.0f - blend));
        }
        return splat4(1.0f - f);
    }
    case tlx::OP_LIGHT_PATH:
        if (o.i0 == -2) return splat4(ctx.rayLength);
        if (o.i0 == 0) return splat4(float(ctx.depth));
        if (o.i0 < 0) return splat4(float(ctx.transparentDepth));
        return splat4((ctx.rayFlags & unsigned(o.i0)) ? 1.0f : 0.0f);
    case tlx::OP_BRIGHT_CONTRAST: {
        const float ka = 1.0f + o.k.y, kb = o.k.x - o.k.y * 0.5f;
        const float3 v = xyz(a) * ka + make_float3(kb, kb, kb);
        return rgba(make_float3(fmaxf(v.x, 0.0f), fmaxf(v.y, 0.0f), fmaxf(v.z, 0.0f)));
    }
    case tlx::OP_GAMMA: {
        const float g = b.x;
        return rgba(make_float3(a.x > 0.0f ? powf(a.x, g) : a.x, a.y > 0.0f ? powf(a.y, g) : a.y,
                                a.z > 0.0f ? powf(a.z, g) : a.z), a.w);
    }
    case tlx::OP_CLAMP: {
        const float lo = o.flags ? fminf(b.x, c.x) : b.x, hi = o.flags ? fmaxf(b.x, c.x) : c.x;
        return splat4(fminf(fmaxf(a.x, lo), hi));
    }
    default: return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

TLX_CALL bool occludedLocal(float3 origin, float3 dir, float tmax, unsigned int inst);

// Runs a material's node program into the registers r.
// Cycles' Ambient Occlusion node: the share of num cosine-free disk-sampled directions
// around n that reach distance unblocked; local: by the shaded object alone (Only Local).
TLX_CALL float ambientOcclusion(const NodeCtx& ctx, float3 n, float distance, int num, bool local)
{
    if (!(distance > 0.0f) || num < 1 || (local && ctx.instance == ~0u))
        return 1.0f;
    const float3 a = fabsf(n.x) > 0.9f ? make_float3(0.0f, 1.0f, 0.0f) : make_float3(1.0f, 0.0f, 0.0f);
    const float3 t = normalize(cross(a, n)), b = cross(n, t);
    const float3 origin = ctx.position + n * (1e-5f * (1.0f + length(ctx.position)));
    int open = 0;
    for (int s = 0; s < num; ++s) {
        // As Cycles' path_branched_rng_2D: the path's sequence, this ray's place among the node's.
        const Sampler branch{ctx.sampler.index * unsigned(num) + unsigned(s), ctx.sampler.seed};
        const float4 u = branch.get4(0xa0000u + 64u * unsigned(ctx.depth) + unsigned(ctx.transparentDepth));
        const float2 disk = sampleConcentricDisk(u.x, u.y);
        const float dx = disk.x, dy = disk.y;
        const float3 d = t * dx + b * dy + n * sqrtf(fmaxf(1.0f - dx * dx - dy * dy, 0.0f));
        if (local) {
            open += occludedLocal(origin, d, distance, ctx.instance) ? 0 : 1;
            continue;
        }
        unsigned int visible = 0u, tr = 0u, tg = 0u, tb = 0u;
        optixTrace(params.handle, origin, d, 0.0f, distance, rayTime(), OptixVisibilityMask(tlx::VISIBLE_SHADOW),
                   OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT
                   | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 1, visible, tr, tg, tb);
        open += (visible & 1u) ? 1 : 0;
    }
    return float(open) / float(num);
}

// Trace: whether ops may trace rays (Ambient Occlusion); not from any-hit programs.
template <bool Trace>
TLX_CALL void runNodes(const Material& m, const NodeCtx& ctx, float4* r)
{
    NodeCtx c = ctx;
    for (int i = 0; i < m.programLength; ++i) {
        const NodeOp& o = params.nodeOps[m.program + i];
        if (o.op == tlx::OP_BUMP_OFFSET) {
            bumpOffset(c, ctx, o.i0, (o.flags & 2) != 0);
            r[o.dst] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            continue;
        }
        if (Trace && params.anyAo && o.op == tlx::OP_AO) {
            float3 n = c.normal;
            if (o.flags & 4) {
                const float3 v = xyz(r[o.c]);
                if (dot(v, v) > 1e-20f)
                    n = normalize(v);
            }
            if (o.flags & 1)
                n = -n;
            const float ao = ambientOcclusion(c, n, o.b >= 0 ? r[o.b].x : o.k.x, o.i0, (o.flags & 16) != 0);
            const float4 col = o.a >= 0 ? r[o.a] : o.k;
            r[o.dst] = (o.flags & 8) ? splat4(ao) : make_float4(col.x * ao, col.y * ao, col.z * ao, col.w);
            continue;
        }
        r[o.dst] = runOp(o, c, r);
    }
}

TLX_FN float3 regColor(const float4* r, int reg, int tex, float2 uv, float3 constant)
{
    if (reg >= 0) return xyz(r[reg]);
    if (tex >= 0) return textureColor(tex, uv);
    return constant;
}

TLX_FN float regFloat(const float4* r, int reg, int tex, float2 uv, float constant)
{
    if (reg >= 0) return r[reg].x;
    if (tex >= 0) return luminance(textureColor(tex, uv));
    return constant;
}

TLX_FN float closureWeight(const Material& c, const float4* r)
{
    const float w = c.weightReg >= 0 ? c.weight * r[c.weightReg].x : c.weight;
    return fmaxf(w, 0.0f);
}

// Emission of one closure (Principled or Emission), times its weight.
TLX_FN float3 closureEmission(const Material& c, float2 uv, const float4* r)
{
    if (c.closure != tlx::CLOSURE_PRINCIPLED && c.closure != tlx::CLOSURE_EMISSION)
        return make_float3(0.0f, 0.0f, 0.0f);
    const float strength = c.emissionStrengthReg >= 0 ? r[c.emissionStrengthReg].x : c.emissionStrength;
    if (strength == 0.0f)
        return make_float3(0.0f, 0.0f, 0.0f);
    float3 color = c.emissionColorReg >= 0 ? xyz(r[c.emissionColorReg]) : c.emissionColor;
    if (c.emissionTex >= 0 && c.emissionColorReg < 0)
        color *= textureColor(c.emissionTex, uv);
    return color * (strength * closureWeight(c, r));
}

TLX_FN unsigned int materialBase(unsigned int id) { return id < params.numMaterials ? id : 0u; }

// Closure i of the material whose first entry is base.
TLX_FN const Material& closureAt(unsigned int base, int i)
{
    if (i == 0)
        return params.materials[base];
    const unsigned int j = unsigned(params.materials[base].extraClosures + i - 1);
    return params.materials[j < params.numMaterials ? j : base];
}

// Emission of a whole material (all closures); r holds its program's registers.
TLX_FN float3 materialEmission(unsigned int id, float2 uv, const float4* r)
{
    const unsigned int base = materialBase(id);
    const int n = params.materials[base].numClosures;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < n; ++i)
        sum += closureEmission(closureAt(base, i), uv, r);
    return sum;
}

TLX_FN ShadingParams shadingParams(const Material& m, float2 uv, bool frontFacing, const float4* r)
{
    ShadingParams sp;
    sp.baseColor = regColor(r, m.baseColorReg, m.baseColorTex, uv, m.baseColor);
    sp.specularTint = m.specularTint;
    sp.roughness = saturatef(regFloat(r, m.roughnessReg, m.roughnessTex, uv, m.roughness));
    sp.metallic = saturatef(regFloat(r, m.metallicReg, m.metallicTex, uv, m.metallic));
    sp.transmission = saturatef(m.transmissionReg >= 0 ? r[m.transmissionReg].x : m.transmission);
    sp.ior = m.ior;
    sp.specularIorLevel = m.specularReg >= 0 ? fmaxf(r[m.specularReg].x, 0.0f) : m.specularIorLevel;
    sp.flags = m.flags;
    sp.frontFacing = frontFacing;
    sp.translucent = m.closure == tlx::CLOSURE_TRANSLUCENT;
    sp.coatWeight = fmaxf(m.coatWeightReg >= 0 ? r[m.coatWeightReg].x : m.coatWeight, 0.0f);
    sp.coatRoughness = saturatef(m.coatRoughnessReg >= 0 ? r[m.coatRoughnessReg].x : m.coatRoughness);
    sp.coatIor = m.coatIor;
    sp.coatTint = m.coatTintReg >= 0 ? xyz(r[m.coatTintReg]) : m.coatTint;
    sp.coatNormal = m.coatNormalReg >= 0 ? xyz(r[m.coatNormalReg]) : make_float3(0.0f, 0.0f, 0.0f);
    sp.sheenWeight = fmaxf(m.sheenWeightReg >= 0 ? r[m.sheenWeightReg].x : m.sheenWeight, 0.0f);
    sp.sheenRoughness = m.sheenRoughness;
    sp.sheenTint = m.sheenTintReg >= 0 ? xyz(r[m.sheenTintReg]) : m.sheenTint;
    sp.anisotropic = 0.0f;  // set with the tangent in evalSurface
    sp.tangent = make_float3(0.0f, 0.0f, 0.0f);
    sp.subsurface = m.subsurfaceWeightReg >= 0 ? r[m.subsurfaceWeightReg].x : m.subsurfaceWeight;
    sp.sssRadius = m.subsurfaceScaleReg >= 0 ? m.subsurfaceRadius * r[m.subsurfaceScaleReg].x : m.subsurfaceRadius;
    sp.sssAnisotropy = m.subsurfaceAnisotropy;
    sp.sssIor = m.subsurfaceIor;
    sp.sssMethod = m.subsurfaceMethod;
    sp.cauchyB = m.cauchyB;
    return sp;
}

// Rodrigues rotation of p about a unit axis.
TLX_FN float3 rotateAround(float3 p, float3 axis, float angle)
{
    const float c = cosf(angle), s = sinf(angle);
    return p * c + cross(axis, p) * s + axis * (dot(axis, p) * (1.0f - c));
}

// Shading basis: the tangent along an anisotropic material's tangent, else any.
TLX_FN void shadingBasis(const ShadingParams& sp, float3 n, float3& t, float3& b)
{
    if (sp.anisotropic > 0.0f) {
        const float3 p = sp.tangent - n * dot(sp.tangent, n);
        if (dot(p, p) > 1e-12f) {
            t = normalize(p);
            b = cross(n, t);
            return;
        }
    }
    makeBasis(n, t, b);
}

// --- Lights ------------------------------------------------------------------------

struct LightSample {
    float3 direction;  // from the shading point towards the light
    float distance;    // to the emitting surface; huge for the sun
    float3 weight;     // Le / pdf(solid angle); 0 if the sample is invalid
    float pdf;         // solid-angle pdf; 0 for delta lights (no MIS)
};

TLX_FN LightSample invalidSample()
{
    LightSample s;
    s.weight = make_float3(0.0f, 0.0f, 0.0f);
    s.distance = 0.0f;
    s.direction = make_float3(0.0f, 0.0f, 1.0f);
    s.pdf = 0.0f;
    return s;
}

// --- Environment ---------------------------------------------------------------------
// Equirectangular, as Blender's Environment Texture: u = 0.5 - atan2(y, x) / (2 pi),
// v = 0.5 + asin(z) / pi, in texture space (world direction times the Mapping rotation).

TLX_FN float3 envToTexture(float3 d)
{
    return normalize(make_float3(dot(params.envRotX, d), dot(params.envRotY, d), dot(params.envRotZ, d)));
}

TLX_FN float2 envUV(float3 l)
{
    return make_float2(0.5f - atan2f(l.y, l.x) * (0.5f * TLX_INV_PI),
                       0.5f + asinf(fminf(fmaxf(l.z, -1.0f), 1.0f)) * TLX_INV_PI);
}

TLX_FN float3 envRadiance(float3 dWorld)
{
    const float2 uv = envUV(envToTexture(dWorld));
    const float4 c = tex2D<float4>(params.envTexture, uv.x, uv.y);
    return make_float3(c.x, c.y, c.z) * params.envScale;
}

// Solid-angle pdf of sampleEnvironment, without the light pick probability.
TLX_FN float envPdf(float3 dWorld)
{
    const float3 l = envToTexture(dWorld);
    const float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - l.z * l.z));
    if (sinTheta <= 0.0f)
        return 0.0f;
    const float2 uv = envUV(l);
    const int w = int(params.envWidth), h = int(params.envHeight);
    const int i = min(max(int(uv.x * w), 0), w - 1);
    const int j = min(max(int(uv.y * h), 0), h - 1);
    const float pUV = params.envMarginalPdf[j] * params.envConditionalPdf[j * w + i] * float(w) * float(h);
    return pUV / (2.0f * TLX_PI * TLX_PI * sinTheta);
}

// First index with u < cdf[index].
TLX_FN int searchCdf(const float* cdf, int n, float u)
{
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (u < cdf[mid])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

// Position of u inside cdf cell k, 0..1.
TLX_FN float cellOffset(const float* cdf, int k, float u)
{
    const float c0 = k > 0 ? cdf[k - 1] : 0.0f;
    const float width = cdf[k] - c0;
    return width > 0.0f ? fminf(fmaxf((u - c0) / width, 0.0f), 0.99999994f) : 0.5f;
}

TLX_FN LightSample sampleEnvironment(float u1, float u2)
{
    LightSample s = invalidSample();
    const int w = int(params.envWidth), h = int(params.envHeight);
    const int j = searchCdf(params.envMarginalCdf, h, u1);
    const float* rowCdf = params.envConditionalCdf + size_t(j) * w;
    const int i = searchCdf(rowCdf, w, u2);
    const float u = (i + cellOffset(rowCdf, i, u2)) / w;
    const float v = (j + cellOffset(params.envMarginalCdf, j, u1)) / h;

    const float phi = (0.5f - u) * 2.0f * TLX_PI;
    const float elevation = (v - 0.5f) * TLX_PI;
    const float cosE = cosf(elevation);  // = sin(theta)
    if (cosE <= 0.0f)
        return s;
    const float3 l = make_float3(cosE * cosf(phi), cosE * sinf(phi), sinf(elevation));
    // Back to world space: the rotation is orthonormal, so its inverse is its transpose.
    s.direction = normalize(params.envRotX * l.x + params.envRotY * l.y + params.envRotZ * l.z);
    s.pdf = params.envMarginalPdf[j] * params.envConditionalPdf[size_t(j) * w + i] * float(w) * float(h)
          / (2.0f * TLX_PI * TLX_PI * cosE);
    if (!(s.pdf > 0.0f))
        return invalidSample();
    s.distance = 1e16f;
    s.weight = envRadiance(s.direction) / s.pdf;
    return s;
}

TLX_FN float spotFactor(const Light& light, float3 fromLight)
{
    const float c = dot(light.direction, fromLight);
    if (c <= light.spotCosHalf)
        return 0.0f;
    if (light.spotSmooth <= 0.0f)
        return 1.0f;
    return smoothstep01((c - light.spotCosHalf) / light.spotSmooth);
}

// Rectangular area light as seen from p, for sampling by solid angle: the spherical
// rectangle parametrisation of Urena, Fajardo and King, "An Area-Preserving
// Parametrization for Spherical Rectangles" (EGSR 2013). Uniform in solid angle, so the
// cos / d^2 variation across a large or near light no longer adds noise. False when p is
// behind the light or the solid angle is too small for float precision; the caller then
// samples by area. Both sampleLight and intersectLights use it, so their pdfs agree.
struct SphericalRect {
    float3 o, x, y, z;
    float x0, x1, y0, y1, z0;
    float b0, b1, k, S;
};

// The part of a rectangle light that can reach p under its Spread, as Cycles'
// area_light_spread_clamp_light (light/area.h): the light clamped to the square around the
// circle of radius t tan(spread / 2) about p's foot point on the light's plane (t: p's
// distance to that plane). Sampling and the pdf of BSDF hits both use it, seen from the
// ray's origin (after a transparent surface, that surface's point, as in Cycles). c, u, v:
// the centre and full extents to sample; false when no part reaches p. Disks and lights
// without a spread limit are left whole.
TLX_FN bool spreadRect(const Light& L, float3 p, float3& c, float3& u, float3& v)
{
    c = L.position;
    u = L.axisU;
    v = L.axisV;
    if (L.type != tlx::LIGHT_AREA_RECT || L.spreadTan <= 0.0f || (params.portsOff & tlx::PORT_SPREAD))
        return true;
    const float lu = length(u), lv = length(v);
    const float t = dot(L.direction, p - c);
    if (!(lu > 0.0f && lv > 0.0f) || t <= 0.0f)
        return true;  // nothing to clamp; behind the light, the samplers reject p
    const float r = t * L.spreadTan;
    const float3 xu = u / lu, xv = v / lv;
    const float3 foot = p - t * L.direction;
    const float su = dot(xu, foot - c), sv = dot(xv, foot - c);
    const float minU = fmaxf(su - r, -0.5f * lu), maxU = fminf(su + r, 0.5f * lu);
    const float minV = fmaxf(sv - r, -0.5f * lv), maxV = fminf(sv + r, 0.5f * lv);
    if (minU >= maxU || minV >= maxV)
        return false;
    c = c + xu * (0.5f * (minU + maxU)) + xv * (0.5f * (minV + maxV));
    u = xu * (maxU - minU);
    v = xv * (maxV - minV);
    return true;
}

// Spherical rectangle of the rectangle centred at c with full extents u and v, emitting
// along n, seen from p.
TLX_CALL bool sphericalRect(float3 c, float3 u, float3 v, float3 n, float3 p, SphericalRect& r)
{
    const float exl = length(u), eyl = length(v);
    if (dot(p - c, n) <= 0.0f || exl <= 0.0f || eyl <= 0.0f)
        return false;
    r.o = p;
    r.x = u / exl;
    r.y = v / eyl;
    r.z = cross(r.x, r.y);
    const float3 d = c - 0.5f * u - 0.5f * v - p;
    r.x0 = dot(d, r.x);
    r.y0 = dot(d, r.y);
    r.z0 = dot(d, r.z);
    if (r.z0 > 0.0f) {
        r.z = -r.z;
        r.z0 = -r.z0;
    }
    r.x1 = r.x0 + exl;
    r.y1 = r.y0 + eyl;
    const float3 v00 = make_float3(r.x0, r.y0, r.z0), v01 = make_float3(r.x0, r.y1, r.z0);
    const float3 v10 = make_float3(r.x1, r.y0, r.z0), v11 = make_float3(r.x1, r.y1, r.z0);
    const float3 n0 = normalize(cross(v00, v10)), n1 = normalize(cross(v10, v11));
    const float3 n2 = normalize(cross(v11, v01)), n3 = normalize(cross(v01, v00));
    const float g0 = acosf(fminf(fmaxf(-dot(n0, n1), -1.0f), 1.0f));
    const float g1 = acosf(fminf(fmaxf(-dot(n1, n2), -1.0f), 1.0f));
    const float g2 = acosf(fminf(fmaxf(-dot(n2, n3), -1.0f), 1.0f));
    const float g3 = acosf(fminf(fmaxf(-dot(n3, n0), -1.0f), 1.0f));
    r.b0 = n0.z;
    r.b1 = n2.z;
    r.k = 2.0f * TLX_PI - g2 - g3;
    r.S = g0 + g1 - r.k;
    // Below about 1e-3 sr the angle sums lose the solid angle to cancellation.
    return r.S > 1e-3f && isfinite(r.S);
}

TLX_CALL float3 sphericalRectSample(const SphericalRect& r, float u, float v)
{
    const float au = u * r.S + r.k;
    const float fu = (cosf(au) * r.b0 - r.b1) / sinf(au);
    float cu = copysignf(1.0f, fu) / sqrtf(fu * fu + r.b0 * r.b0);
    cu = fminf(fmaxf(cu, -1.0f), 1.0f);
    float xu = -(cu * r.z0) / fmaxf(sqrtf(1.0f - cu * cu), 1e-12f);
    xu = fminf(fmaxf(xu, r.x0), r.x1);
    const float dd = sqrtf(xu * xu + r.z0 * r.z0);
    const float h0 = r.y0 / sqrtf(dd * dd + r.y0 * r.y0), h1 = r.y1 / sqrtf(dd * dd + r.y1 * r.y1);
    const float hv = h0 + v * (h1 - h0), hv2 = hv * hv;
    const float yv = hv2 < 1.0f - 1e-6f ? hv * dd / sqrtf(1.0f - hv2) : r.y1;
    return r.o + xu * r.x + yv * r.y + r.z0 * r.z;
}

// Spread of an area light: the factor on its radiance towards direction w (unit, from
// the light), 1 without a spread limit.
TLX_FN float spreadFactor(const Light& light, float3 w)
{
    if (light.spreadTan <= 0.0f)
        return 1.0f;
    const float c = dot(w, light.direction);
    if (c <= 0.0f)
        return 0.0f;
    const float t = sqrtf(fmaxf(0.0f, 1.0f - c * c)) / c;
    return fmaxf(0.0f, 1.0f - t / light.spreadTan) * light.spreadNorm;
}

TLX_CALL LightSample sampleLight(const Light& light, float3 p, float u1, float u2)
{
    LightSample s = invalidSample();
    switch (light.type) {
    case tlx::LIGHT_POINT:
    case tlx::LIGHT_SPOT: {
        const float3 toCenter = light.position - p;
        const float d2 = dot(toCenter, toCenter);
        const float d = sqrtf(d2);
        if (d2 <= 0.0f)
            return s;
        if (d <= light.radius) {
            // Inside the sphere (Cycles' point and spot lights): its radiance I / (pi r^2) from
            // every direction, without the spot cone; a uniform direction to the sphere's far
            // side, pdf 1 / (4 pi) as Cycles' volume rays. Rays leaving the sphere do not hit
            // it (intersectLights), so only the MIS share of these samples counts: Cycles
            // renders the same (a fog inside a 0.3 m point light, light_shaft_test).
            const float z = 1.0f - 2.0f * u1, rr = sqrtf(fmaxf(0.0f, 1.0f - z * z)), phi = 2.0f * TLX_PI * u2;
            s.direction = make_float3(rr * cosf(phi), rr * sinf(phi), z);
            const float b = dot(s.direction, toCenter);
            s.distance = b + sqrtf(fmaxf(0.0f, light.radius * light.radius - (d2 - b * b)));
            s.weight = light.emission * (4.0f / (light.radius * light.radius));  // (I / (pi r^2)) * 4 pi
            s.pdf = 0.25f / TLX_PI;
            return s;
        }
        const float3 axis = toCenter / d;
        float3 intensity = light.emission;
        if (light.type == tlx::LIGHT_SPOT && light.radius <= 0.0f) {
            const float f = spotFactor(light, -axis);
            if (f <= 0.0f)
                return s;
            intensity *= f;
        }
        if (light.radius <= 0.0f) {
            s.direction = axis;
            s.distance = d;
            s.weight = intensity / d2;
            return s;
        }
        // Sphere of radiance I / (pi r^2), sampled uniformly over the cone it subtends.
        const float r2 = light.radius * light.radius;
        const float sin2Max = r2 / d2;
        const float cosMax = sqrtf(fmaxf(0.0f, 1.0f - sin2Max));
        const float oneMinusCosMax = sin2Max / (1.0f + cosMax);
        s.direction = sampleCone(axis, oneMinusCosMax, u1, u2);
        const float b = dot(s.direction, toCenter);
        s.distance = b - sqrtf(fmaxf(0.0f, r2 - (d2 - b * b)));
        s.weight = intensity * (2.0f * oneMinusCosMax / r2);  // (I / (pi r^2)) * 2 pi (1 - cos)
        s.pdf = 1.0f / (2.0f * TLX_PI * oneMinusCosMax);
        if (light.type == tlx::LIGHT_SPOT) {
            // The cone along the sampled direction, as Cycles' spot_light_attenuation: near
            // the sphere, points outside the cone through its centre still see part of it.
            const float f = spotFactor(light, -s.direction);
            if (f <= 0.0f)
                return invalidSample();
            s.weight *= f;
        }
        return s;
    }
    case tlx::LIGHT_SUN: {
        // Disc of angular radius a; irradiance at normal incidence equals the emission.
        s.distance = 1e16f;
        if (light.radius <= 0.0f) {
            s.direction = light.direction;
            s.weight = light.emission;
            return s;
        }
        const float cosA = cosf(light.radius);
        s.direction = sampleCone(light.direction, 1.0f - cosA, u1, u2);
        s.weight = light.emission * (2.0f / (1.0f + cosA));
        s.pdf = 1.0f / (2.0f * TLX_PI * (1.0f - cosA));
        return s;
    }
    case tlx::LIGHT_AREA_RECT:
    case tlx::LIGHT_AREA_DISK: {
        float3 q, c, eu, ev;
        if (!spreadRect(light, p, c, eu, ev))
            return s;
        SphericalRect sr;
        if (light.type == tlx::LIGHT_AREA_RECT && sphericalRect(c, eu, ev, light.direction, p, sr)) {
            const float3 toLight = sphericalRectSample(sr, u1, u2) - p;
            const float d = length(toLight);
            if (!(d > 0.0f))
                return s;
            s.direction = toLight / d;
            s.distance = d;
            s.weight = light.emission * (sr.S * spreadFactor(light, -s.direction));  // radiance / pdf
            s.pdf = 1.0f / sr.S;
            return s;
        }
        float area = light.area;
        if (light.type == tlx::LIGHT_AREA_RECT) {
            q = c + eu * (u1 - 0.5f) + ev * (u2 - 0.5f);
            area = length(cross(eu, ev));
        } else {
            const float2 dk = sampleConcentricDisk(u1, u2);
            q = light.position + light.axisU * (0.5f * dk.x) + light.axisV * (0.5f * dk.y);
        }
        const float3 toLight = q - p;
        const float d2 = dot(toLight, toLight);
        if (d2 <= 0.0f)
            return s;
        const float d = sqrtf(d2);
        s.direction = toLight / d;
        const float cosLight = -dot(light.direction, s.direction);
        if (cosLight <= 0.0f)
            return s;  // one-sided emitter seen from behind
        s.distance = d;
        s.weight = light.emission * (cosLight * area / d2 * spreadFactor(light, -s.direction));
        s.pdf = d2 / (cosLight * area);
        return s;
    }
    case tlx::LIGHT_ENVIRONMENT:
        return sampleEnvironment(u1, u2);
    }
    return s;
}

// Emission of a light-sampled triangle at point q (world), uv: its material's program
// run at the object-space point of its instance, so Generated, Object and Object Info
// read as on a ray hit (Cycles evaluates the shader at the light sample's point).
TLX_FN float3 triangleEmission(const TriangleLight& tri, float2 uv, float3 q, float3 n)
{
    const Material& first = materialFor(tri.material);
    float4 r[tlx::NODE_REGISTERS];
    if (first.program >= 0) {
        NodeCtx ctx = rayless(uv, n);
        ctx.position = q;
        if (tri.instance != ~0u && tri.instance < params.numInstanceInfo) {
            const float4* w = optixGetInstanceInverseTransformFromHandle(
                optixGetInstanceTraversableFromIAS(params.handle, tri.instance));
            ctx.objectPos = make_float3(w[0].x * q.x + w[0].y * q.y + w[0].z * q.z + w[0].w,
                                        w[1].x * q.x + w[1].y * q.y + w[1].z * q.z + w[1].w,
                                        w[2].x * q.x + w[2].y * q.y + w[2].z * q.z + w[2].w);
            ctx.instance = tri.instance;
        }
        runNodes<false>(first, ctx, r);
    }
    return materialEmission(tri.material, uv, r);
}

// Cycles' choice for a triangle light seen from p (light/triangle.h): by solid angle when
// the longest edge is long against the distance to the triangle's plane (that distance
// divided by the doubled area, as Cycles measures it), by area otherwise.
TLX_FN bool triangleBySolidAngle(float3 p0, float3 p1, float3 p2, float3 p)
{
    if (params.portsOff & tlx::PORT_SOLID_ANGLE)
        return false;
    const float3 e0 = p1 - p0, e1 = p2 - p0, e2 = p2 - p1;
    const float longest = fmaxf(dot(e0, e0), fmaxf(dot(e1, e1), dot(e2, e2)));
    const float3 n = cross(e0, e1);
    const float d = dot(n, p0 - p) / dot(n, n);
    return longest > d * d;
}

TLX_FN float3 safeUnit(float3 v)
{
    const float l = length(v);
    return l > 0.0f ? v / l : v;
}

TLX_FN float sinFromCos(float c) { return sqrtf(fmaxf(1.0f - c * c, 0.0f)); }

// Solid angle of the triangle (a, b, c) as seen from p (Van Oosterom and Strackee).
TLX_FN float triangleSolidAngle(float3 a, float3 b, float3 c, float3 p)
{
    const float3 A = safeUnit(a - p), B = safeUnit(b - p), C = safeUnit(c - p);
    return 2.0f * atan2f(fabsf(dot(A, cross(B, C))), 1.0f + dot(B, C) + dot(A, C) + dot(A, B));
}

// Solid-angle pdf of sampleTriangleLight towards a point of the triangle (p0, p1, p2) at
// distance t from p, cosLight the cosine at the light; without the light pick probability.
TLX_FN float triangleLightPdf(float3 p0, float3 p1, float3 p2, float area, float3 p, float t, float cosLight)
{
    if (triangleBySolidAngle(p0, p1, p2, p)) {
        const float omega = triangleSolidAngle(p0, p1, p2, p);
        return omega > 0.0f ? 1.0f / omega : 0.0f;
    }
    return cosLight > 0.0f && area > 0.0f ? t * t / (cosLight * area) : 0.0f;
}

TLX_FN LightSample sampleTriangleLight(const TriangleLight& tri, float3 p, float u1, float u2)
{
    LightSample s = invalidSample();
    if (tri.area <= 0.0f)
        return s;
    const float3 n = normalize(cross(tri.p1 - tri.p0, tri.p2 - tri.p0));
    float b0, b1, b2;
    float3 q;
    if (triangleBySolidAngle(tri.p0, tri.p1, tri.p2, p)) {
        // Uniform in solid angle: Arvo, "Stratified Sampling of Spherical Triangles" (1995),
        // in the form of Cycles' triangle_light_sample.
        const float3 A = safeUnit(tri.p0 - p), B = safeUnit(tri.p1 - p), C = safeUnit(tri.p2 - p);
        const float cosA = dot(B, C), cosB = dot(A, C), cosC = dot(A, B);
        const float omega = 2.0f * atan2f(fabsf(dot(A, cross(B, C))), 1.0f + cosA + cosB + cosC);
        if (!(omega > 0.0f))
            return s;
        const float cosAlpha = dot(safeUnit(cross(A, B)), safeUnit(cross(A, C)));
        const float sinAlpha = sinFromCos(cosAlpha);
        const float alpha = acosf(fminf(fmaxf(cosAlpha, -1.0f), 1.0f));
        float sinPhi, cosPhi;
        sincosf(u1 * omega - alpha, &sinPhi, &cosPhi);
        const float uu = cosPhi - cosAlpha;
        const float vv = sinPhi + sinAlpha * cosC;
        const float num = (vv * cosPhi - uu * sinPhi) * cosAlpha - vv;
        const float den = (vv * sinPhi + uu * cosPhi) * sinAlpha;
        const float qq = den == 0.0f ? 1.0f : num / den;
        const float3 U = safeUnit(C - cosB * A);
        const float3 C2 = safeUnit(qq * A + sinFromCos(qq) * U);
        const float z = 1.0f - u2 * (1.0f - dot(C2, B));
        const float3 dir = z * B + sinFromCos(z) * safeUnit(C2 - dot(C2, B) * B);
        // Where the direction meets the planar triangle (Moller-Trumbore).
        const float3 e1 = tri.p1 - tri.p0, e2 = tri.p2 - tri.p0;
        const float3 pv = cross(dir, e2);
        const float det = dot(e1, pv);
        if (det == 0.0f)
            return s;
        const float3 tv = p - tri.p0;
        b1 = dot(tv, pv) / det;
        const float3 qv = cross(tv, e1);
        b2 = dot(dir, qv) / det;
        const float t = dot(e2, qv) / det;
        if (!(t > 0.0f) || b1 < -1e-4f || b2 < -1e-4f || b1 + b2 > 1.0f + 1e-4f)
            return s;
        b1 = fmaxf(b1, 0.0f);
        b2 = fmaxf(b2, 0.0f);
        b0 = fmaxf(1.0f - b1 - b2, 0.0f);
        q = p + dir * t;
        s.direction = dir;
        s.distance = t;
        s.pdf = 1.0f / omega;
    } else {
        const float su = sqrtf(u1);
        b0 = 1.0f - su;
        b1 = u2 * su;
        b2 = 1.0f - b0 - b1;
        q = tri.p0 * b0 + tri.p1 * b1 + tri.p2 * b2;
        const float3 toLight = q - p;
        const float d2 = dot(toLight, toLight);
        if (d2 <= 0.0f)
            return s;
        const float d = sqrtf(d2);
        s.direction = toLight / d;
        const float cosLight = fabsf(dot(n, s.direction));  // emission is two-sided
        if (cosLight <= 1e-6f)
            return s;
        s.distance = d;
        s.pdf = d2 / (cosLight * tri.area);
    }
    const float2 uv = make_float2(tri.uv0.x * b0 + tri.uv1.x * b1 + tri.uv2.x * b2,
                                  tri.uv0.y * b0 + tri.uv1.y * b1 + tri.uv2.y * b2);
    const float3 le = triangleEmission(tri, uv, q, n);
    s.weight = le / s.pdf;
    return s;
}

// The light flag that hides lights from the ray being traced (Cycles' path visibility: the
// kind of the last bounce, Transmission alone after a transmission; a volume scattering
// ray has no surface ray type).
TLX_FN int lightHideFlag(bool cameraRay, unsigned int rayFlags)
{
    return cameraRay || (params.portsOff & tlx::PORT_VISIBILITY) ? 0 : rayFlags == 0u ? tlx::LIGHT_HIDE_SCATTER
         : (rayFlags & tlx::NODE_RAY_TRANSMISSION) ? tlx::LIGHT_HIDE_TRANSMISSION
         : (rayFlags & (tlx::NODE_RAY_GLOSSY | tlx::NODE_RAY_SINGULAR)) ? tlx::LIGHT_HIDE_GLOSSY
         : tlx::LIGHT_HIDE_DIFFUSE;
}

// The closure kinds next-event estimation leaves out towards a light (see SKIP_*).
TLX_FN unsigned int lightSkip(int pick)
{
    if (pick < 0 || pick >= int(params.numLights) || (params.portsOff & tlx::PORT_VISIBILITY))
        return 0u;
    const int f = params.lights[pick].flags;
    return ((f & tlx::LIGHT_HIDE_DIFFUSE) ? SKIP_DIFFUSE : 0u) | ((f & tlx::LIGHT_HIDE_GLOSSY) ? SKIP_GLOSSY : 0u)
         | ((f & tlx::LIGHT_HIDE_TRANSMISSION) ? SKIP_TRANSMISSION : 0u);
}

// Closest analytic light along a ray (area and sphere lights are hit; the sun is
// handled on miss); lights with a flag in hide are not seen. Returns the light index or -1.
// pdf: the light-sampling pdf of the hit seen from from, the path's last vertex (as Cycles'
// ray.P, which transparent surfaces passed since do not move), not the ray's origin o.
TLX_CALL int intersectLights(float3 o, float3 d, float tmax, bool cameraRay, int hide, float3 from,
                             float& tHit, float3& le, float& pdf)
{
    int found = -1;
    tHit = tmax;
    for (unsigned int i = 0; i < params.numLights; ++i) {
        const Light& L = params.lights[i];
        if ((cameraRay && !(L.flags & tlx::LIGHT_VISIBLE_CAMERA)) || (L.flags & hide))
            continue;
        if (L.type == tlx::LIGHT_AREA_RECT || L.type == tlx::LIGHT_AREA_DISK) {
            const float denom = dot(d, L.direction);
            if (denom >= 0.0f)
                continue;  // back side does not emit and is not hit
            const float t = dot(L.position - o, L.direction) / denom;
            if (t <= 0.0f || t >= tHit)
                continue;
            const float3 rel = o + d * t - L.position;
            const float lx = dot(rel, L.axisU) / dot(L.axisU, L.axisU);
            const float ly = dot(rel, L.axisV) / dot(L.axisV, L.axisV);
            const bool inside = L.type == tlx::LIGHT_AREA_RECT
                ? (fabsf(lx) <= 0.5f && fabsf(ly) <= 0.5f)
                : (4.0f * (lx * lx + ly * ly) <= 1.0f);
            if (!inside)
                continue;
            float3 c, eu, ev;
            if (!spreadRect(L, from, c, eu, ev))
                continue;  // no part of it reaches from: not evaluated (Cycles)
            found = int(i);
            tHit = t;
            le = L.emission * spreadFactor(L, -d);
            SphericalRect sr;
            if (L.type == tlx::LIGHT_AREA_RECT && sphericalRect(c, eu, ev, L.direction, from, sr)) {
                pdf = 1.0f / sr.S;
            } else {
                const float3 toHit = o + d * t - from;
                const float d2 = dot(toHit, toHit);
                const float cosL = -dot(toHit, L.direction) * rsqrtf(fmaxf(d2, 1e-30f));
                pdf = cosL > 0.0f ? d2 / (cosL * (L.type == tlx::LIGHT_AREA_RECT ? length(cross(eu, ev)) : L.area)) : 0.0f;
            }
        } else if ((L.type == tlx::LIGHT_POINT || L.type == tlx::LIGHT_SPOT) && L.radius > 0.0f) {
            const float3 oc = o - L.position;
            const float b = dot(oc, d);
            const float c = dot(oc, oc) - L.radius * L.radius;
            if (c <= 0.0f)
                continue;  // inside the sphere: not hit (measured against Cycles, see sampleLight)
            const float disc = b * b - c;
            if (disc <= 0.0f)
                continue;
            const float t = -b - sqrtf(disc);
            if (t <= 0.0f || t >= tHit)
                continue;
            float factor = 1.0f;
            if (L.type == tlx::LIGHT_SPOT)
                factor = spotFactor(L, -d);  // along the ray, as sampleLight
            if (factor <= 0.0f)
                continue;
            const float r2 = L.radius * L.radius;
            const float d2 = fmaxf(dot(from - L.position, from - L.position), r2);
            const float sin2Max = r2 / d2;
            const float oneMinusCosMax = sin2Max / (1.0f + sqrtf(fmaxf(0.0f, 1.0f - sin2Max)));
            found = int(i);
            tHit = t;
            le = L.emission * (factor / (TLX_PI * r2));
            pdf = 1.0f / (2.0f * TLX_PI * oneMinusCosMax);
        }
    }
    return found;
}

// Local light selection. The analytic lights (sun, point, spot, area) keep their global
// share of the light samples, but among themselves are picked by an estimate of the
// irradiance each gives at the shading point, mixed with a tenth of their global weights
// so that no pdf is zero. Emissive triangles and the environment keep their global
// pdfs. A light that the BSDF cannot reach (behind a surface transparent to shadow rays
// only) then still gets NEE samples in proportion to what it adds, as with Cycles' light
// tree; a global power pick starves a nearby small light next to a bright sun.
constexpr unsigned int kLocalLights = 32;  // more analytic lights than this: global pick

TLX_FN unsigned int numAnalyticLights()
{
    return params.envLightIndex >= 0 ? unsigned(params.envLightIndex) : params.numLights;
}

TLX_FN float lightImportance(const Light& L, float3 p)
{
    switch (L.type) {
    case tlx::LIGHT_SUN:
        return luminance(L.emission);
    case tlx::LIGHT_AREA_RECT:
    case tlx::LIGHT_AREA_DISK: {
        const float3 v = p - L.position;
        const float h = dot(v, L.direction);
        if (h <= 0.0f)
            return 0.0f;  // behind the emitting side: the light adds nothing here
        const float d2 = dot(v, v);
        return luminance(L.emission) * L.area * fmaxf(h * rsqrtf(d2), 0.2f) / fmaxf(d2, L.area);
    }
    default: {
        const float3 v = p - L.position;
        return luminance(L.emission) / fmaxf(dot(v, v), fmaxf(L.radius * L.radius, 1e-4f));
    }
    }
}

// Pick probability of analytic light i (< numAnalyticLights) at p, given the share of the
// analytic lights and the sum of their importances there.
TLX_FN float localPick(unsigned int i, float share, float importance, float sum)
{
    const float global = params.lightPickPdf[i] / share;
    return share * (sum > 0.0f ? 0.9f * importance / sum + 0.1f * global : global);
}

// Pick probability of light i for a shading point at p (as pickLightAt picks).
TLX_CALL float lightPickPdfAt(int i, float3 p)
{
    const unsigned int n = numAnalyticLights();
    if (unsigned(i) >= n || n > kLocalLights || params.lightDistribution)
        return params.lightPickPdf[i];
    const float share = params.lightCdf[n - 1];
    if (share <= 0.0f)
        return 0.0f;
    float sum = 0.0f, mine = 0.0f;
    for (unsigned int k = 0; k < n; ++k) {
        const float imp = lightImportance(params.lights[k], p);
        sum += imp;
        if (k == unsigned(i))
            mine = imp;
    }
    return localPick(unsigned(i), share, mine, sum);
}

TLX_FN int pickLight(float u);

// Picks a light for a shading point at p; pdf = its pick probability.
TLX_CALL int pickLightAt(float u, float3 p, float& pdf)
{
    const unsigned int n = numAnalyticLights();
    const float share = n > 0 ? params.lightCdf[n - 1] : 0.0f;
    if (n == 0 || n > kLocalLights || params.lightDistribution || share <= 0.0f || u >= share) {
        const int i = pickLight(u);
        pdf = params.lightPickPdf[i];
        return i;
    }
    float imp[kLocalLights];
    float sum = 0.0f;
    for (unsigned int k = 0; k < n; ++k) {
        imp[k] = lightImportance(params.lights[k], p);
        sum += imp[k];
    }
    const float x = u / share;  // uniform in [0, 1) within the analytic share
    float c = 0.0f;
    for (unsigned int k = 0; k < n; ++k) {
        const float pk = localPick(k, share, imp[k], sum) / share;
        c += pk;
        if (x < c || k == n - 1) {
            pdf = pk * share;
            return int(k);
        }
    }
    pdf = 0.0f;
    return -1;
}

TLX_FN int pickLight(float u)
{
    // Binary search over the CDF of analytic lights followed by emissive triangles.
    int lo = 0, hi = int(params.numLights + params.numTriangleLights) - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (u < params.lightCdf[mid])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

// Normal Map and Bump nodes. n is the interpolated shading normal (world, unflipped);
// dpdu/dpdv the triangle's world-space derivatives along the UV map.
TLX_FN float3 perturbedNormal(const Material& m, float3 n, float2 uv, float3 dpdu, float3 dpdv, const float4* r,
                              const float3* worldToObject)
{
    if (m.normalSpace == tlx::NORMAL_DIRECT && m.normalReg >= 0) {
        const float3 d = xyz(r[m.normalReg]);
        if (dot(d, d) > 1e-20f)
            n = normalize(d);
    } else if (m.normalTex >= 0 || m.normalReg >= 0) {
        n = normalMapped(m.normalReg >= 0 ? xyz(r[m.normalReg]) : textureColor(m.normalTex, uv), m.normalSpace,
                         m.normalStrength, n, dpdu, dpdv, worldToObject);
    }
    if (m.bumpTex >= 0) {
        // Height gradient on the surface from central differences in UV.
        const float su = m.bumpStep.x, sv = m.bumpStep.y;
        const float hu = (luminance(textureColor(m.bumpTex, make_float2(uv.x + su, uv.y)))
                        - luminance(textureColor(m.bumpTex, make_float2(uv.x - su, uv.y)))) / (2.0f * su);
        const float hv = (luminance(textureColor(m.bumpTex, make_float2(uv.x, uv.y + sv)))
                        - luminance(textureColor(m.bumpTex, make_float2(uv.x, uv.y - sv)))) / (2.0f * sv);
        const float3 rx = cross(dpdv, n), ry = cross(n, dpdu);
        const float det = dot(dpdu, rx);
        if (fabsf(det) > 1e-20f) {
            const float3 bumped = normalize(n - m.bumpDistance * (hu * rx + hv * ry) / det);
            const float k = fmaxf(m.bumpStrength, 0.0f);
            n = normalize(k * bumped + (1.0f - k) * n);
        }
    }
    return n;
}

// Whether a closure has a glossy part (specular layer, metal or glass). Cycles bends the
// normal of those only: a Diffuse or Translucent BSDF keeps its full bump (measured).
TLX_FN bool hasGlossy(const ShadingParams& sp)
{
    return !sp.translucent && (sp.metallic > 0.0f || sp.transmission > 0.0f || sp.specularIorLevel > 0.0f
                               || sp.coatWeight > 0.0f);
}

// Bends a shading normal n (facing the viewer's side of ng) towards ng until the mirror
// direction of wo lies above the surface: n = sin(a) x + cos(a) ng in the plane of n and
// ng, with the largest a for which dot(reflect(wo, n), ng) >= threshold.
TLX_FN float3 validShadingNormal(float3 n, float3 ng, float3 wo)
{
    const float wz = dot(wo, ng);
    const float threshold = fminf(0.9f * wz, 0.01f);
    if (dot(2.0f * dot(n, wo) * n - wo, ng) >= threshold)
        return n;
    float3 x = n - dot(n, ng) * ng;
    if (dot(x, x) < 1e-20f)
        return ng;
    x = normalize(x);
    const float wx = dot(wo, x);
    // dot(reflect, ng) = wx sin(2a) + wz cos(2a) = r cos(2a - phi)
    const float r = sqrtf(wx * wx + wz * wz);
    if (r <= 0.0f)
        return ng;
    const float phi = atan2f(wx, wz);
    const float a = 0.5f * (phi + acosf(fminf(fmaxf(threshold / r, -1.0f), 1.0f)));
    const float a0 = atan2f(dot(n, x), dot(n, ng));
    const float ac = fminf(fmaxf(a, 0.0f), a0);
    return normalize(sinf(ac) * x + cosf(ac) * ng);
}

// --- Tracing ----------------------------------------------------------------------

// Colour attribute at barycentrics (w, b), white for a mesh without one.
TLX_FN float4 cornerColor(const tlx::MeshRecord& mesh, unsigned int prim, float w, float2 b)
{
    if (!mesh.cornerColors)
        return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 c0 = mesh.cornerColors[prim * 3 + 0], c1 = mesh.cornerColors[prim * 3 + 1],
                 c2 = mesh.cornerColors[prim * 3 + 2];
    return make_float4(w * c0.x + b.x * c1.x + b.y * c2.x, w * c0.y + b.x * c1.y + b.y * c2.y,
                       w * c0.z + b.x * c1.z + b.y * c2.z, w * c0.w + b.x * c1.w + b.y * c2.w);
}

struct HitInfo {
    float3 position;
    float3 geometricNormal;
    float3 shadingNormal;
    float3 smoothNormal;    // shading normal before normal and bump maps
    float3 dpdu, dpdv;      // world-space derivatives along the UV map (0 without UVs)
    float3 objectPos;       // object-space position, for Object and Generated coordinates
    float3 worldToObject[3];  // rows of the instance's world-to-object 3x3, for object-space normals
    float2 uv;
    float t;
    float area;          // world-space triangle area, for emissive MIS
    float3 triangle[3];  // world-space vertices, for emissive MIS (when area > 0)
    unsigned int material;
    int frontFacing;
    int hit;
    unsigned int instance;  // instance index, unique per object instance
    unsigned int mesh;      // mesh id (painted strokes anchored to objects)
    float3 restPos;         // object-space rest position (painted strokes)
    float3 restPlane;       // the triangle's normal at rest, unit; zero = not deforming or not wanted
    float3 undispPos;       // world, undisplaced position (true displacement)
    float3 undispNormal;    // world, undisplaced normal; zero without one
    float3 incoming;        // unit, towards the ray origin
    float4 color;           // colour attribute, white without one
    float4 curve;           // Curves Info: intercept, length, random, thickness; w < 0 off curves
    // Shadow terminator: where a light sample's shadow ray starts from, lifted off the flat
    // triangle onto the surface its normals describe (Cycles' smooth surface offset), for a
    // light side whose normal agrees with smoothNormal (up) or not (down).
    float3 terminatorUp, terminatorDown;
};

TLX_FN void packPointer(void* ptr, unsigned int& i0, unsigned int& i1)
{
    const unsigned long long u = reinterpret_cast<unsigned long long>(ptr);
    i0 = unsigned(u >> 32);
    i1 = unsigned(u & 0xffffffffull);
}

template <typename T>
TLX_FN T* payloadPointer()
{
    const unsigned long long u =
        (static_cast<unsigned long long>(optixGetPayload_0()) << 32) | optixGetPayload_1();
    return reinterpret_cast<T*>(u);
}

// mask: the instance visibility bits (TLX_VISIBLE_*) this kind of ray sees.
// Section planes and boxes: a point on the cut-away side of any plane, or inside a Cut
// Inside box, or outside a Keep Inside box.
TLX_FN bool clipped(float3 p)
{
    for (int i = 0; i < params.clipCount; ++i) {
        const float4 c = params.clipPlanes[i];
        if (c.x * p.x + c.y * p.y + c.z * p.z + c.w > 0.0f)
            return true;
    }
    for (int i = 0; i < params.clipBoxCount; ++i) {
        const float4 a = params.clipBoxes[3 * i], b = params.clipBoxes[3 * i + 1], c = params.clipBoxes[3 * i + 2];
        const float qx = a.x * p.x + a.y * p.y + a.z * p.z + a.w;
        const float qy = b.x * p.x + b.y * p.y + b.z * p.z + b.w;
        const float qz = c.x * p.x + c.y * p.y + c.z * p.z + c.w;
        const bool inside = fmaxf(fabsf(qx), fmaxf(fabsf(qy), fabsf(qz))) <= 1.0f;
        if (inside == bool((params.clipBoxCut >> i) & 1u))
            return true;
    }
    return false;
}

TLX_FN bool anyClip() { return params.clipCount > 0 || params.clipBoxCount > 0; }

struct ShadowCrossings;

// crossings: if given, volume-only boundaries (MATERIAL_VOLUME_BOUNDARY) are not hits but
// recorded there (__anyhit__shadow), in any order, as Cycles passes them without moving
// the ray (an offset ray would skip a surface coplanar with the boundary).
TLX_FN void traceRadiance(float3 origin, float3 direction, HitInfo& hit, unsigned int mask,
                          ShadowCrossings* crossings = nullptr)
{
    unsigned int p0, p1, c0 = 0u, c1 = 0u;
    packPointer(&hit, p0, p1);
    if (crossings)
        packPointer(crossings, c0, c1);
    float tmin = 0.0f;
    // Hits that a section plane cut away are passed through (at most 16 per ray).
    for (int k = 0; k < 16; ++k) {
        optixTrace(params.handle, origin, direction, tmin, 1e16f, rayTime(),
                   OptixVisibilityMask(mask), crossings ? 0u : unsigned(OPTIX_RAY_FLAG_DISABLE_ANYHIT),
                   0, 1, 0, p0, p1, c0, c1);
        if (!anyClip() || !hit.hit || !clipped(hit.position))
            return;
        tmin = hit.t * 1.00001f + 1e-5f;
        hit.hit = 0;
        hit.t = 1e16f;
    }
}

// Transmittance towards a light: 0 if blocked, else the tint of the transparent
// closures passed on the way (__anyhit__shadow).
// crossed: set if the ray passed a surface whose transparency depends on the ray type
// (MATERIAL_LIGHT_PATH, e.g. transparent to shadow rays only). A BSDF ray need not pass
// such a surface, so next-event estimation alone samples the light behind it: with
// params.lightPathFullWeight such a sample counts in full (and a BSDF ray through such a
// surface not at all); without, it keeps its MIS weight, as in Cycles.
// maxHits: transparent surfaces the ray may pass (as Cycles: Max Transparent less those
// the path passed); a ray that meets more is blocked.
// --- Media ------------------------------------------------------------------------------

// Coefficients of a medium at a point.
struct MediumPoint {
    float3 sigmaS, sigmaA, emission;
    float g;
};

// A heterogeneous medium's volume closures, run at x (world space) with the node program
// of its first closure; object coordinates from the bounding instance's transform.
TLX_FN void evalMedium(const tlx::Volume& V, unsigned int instance, float3 x, float3 dir, unsigned int rayFlags,
                       MediumPoint& m)
{
    if (V.closures < 0) {
        m.sigmaS = V.sigmaS;
        m.sigmaA = V.sigmaA;
        m.emission = V.emission;
        m.g = V.g;
        return;
    }
    NodeCtx ctx;
    ctx.uv = make_float2(0.0f, 0.0f);
    ctx.position = x;
    ctx.incoming = dir * -1.0f;
    ctx.normal = ctx.trueNormal = ctx.incoming;
    ctx.rayFlags = rayFlags;
    ctx.depth = 1;
    ctx.transparentDepth = 0;
    ctx.instance = instance < params.numInstanceInfo ? instance : ~0u;
    ctx.rayLength = 0.0f;
    ctx.color = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float3 rows[3];
    if (instance != ~0u) {
        const float4* w = optixGetInstanceInverseTransformFromHandle(
            optixGetInstanceTraversableFromIAS(params.handle, instance));
        for (int i = 0; i < 3; ++i)
            rows[i] = make_float3(w[i].x, w[i].y, w[i].z);
        ctx.objectPos = make_float3(dot(rows[0], x) + w[0].w, dot(rows[1], x) + w[1].w, dot(rows[2], x) + w[2].w);
        ctx.worldToObject = rows;
    } else {
        ctx.objectPos = x;
    }
    float4 r[tlx::NODE_REGISTERS];
    const Material& first = params.materials[V.closures];
    if (first.program >= 0)
        runNodes<false>(first, ctx, r);
    m.sigmaS = m.sigmaA = m.emission = make_float3(0.0f, 0.0f, 0.0f);
    float gw = 0.0f, gs = 0.0f;
    for (int i = 0; i < V.numClosures; ++i) {
        const Material& c = params.materials[V.closures + i];
        const float w = closureWeight(c, r);
        if (!(w > 0.0f))
            continue;
        if (c.closure == tlx::CLOSURE_VOLUME_SCATTER) {
            const float3 s = regColor(r, c.baseColorReg, c.baseColorTex, ctx.uv, c.baseColor) * w;
            m.sigmaS += s;
            const float a = (s.x + s.y + s.z) * (1.0f / 3.0f);
            gw += a;
            gs += a * c.anisotropic;
        } else if (c.closure == tlx::CLOSURE_VOLUME_ABSORPTION) {
            m.sigmaA += regColor(r, c.baseColorReg, c.baseColorTex, ctx.uv, c.baseColor) * w;
        } else if (c.closure == tlx::CLOSURE_EMISSION) {
            m.emission += regColor(r, c.emissionColorReg, c.emissionTex, ctx.uv, c.emissionColor)
                        * (regFloat(r, c.emissionStrengthReg, -1, ctx.uv, c.emissionStrength) * w);
        }
    }
    m.sigmaS = make_float3(fmaxf(m.sigmaS.x, 0.0f), fmaxf(m.sigmaS.y, 0.0f), fmaxf(m.sigmaS.z, 0.0f));
    m.sigmaA = make_float3(fmaxf(m.sigmaA.x, 0.0f), fmaxf(m.sigmaA.y, 0.0f), fmaxf(m.sigmaA.z, 0.0f));
    m.g = gw > 0.0f ? fminf(fmaxf(gs / gw, -0.99f), 0.99f) : 0.0f;
}

// Majorant of a heterogeneous medium over [a, b] of a ray (Cycles' volume_estimate_extrema
// for shaders it cannot bake): the largest extinction or emission at four stratified points,
// times 1.5, at least 0.5.
TLX_FN float mediumMajorant(const tlx::Volume& V, unsigned int instance, float3 o, float3 d, float a, float b,
                            unsigned int rayFlags, float u)
{
    if (V.majorant > 0.0f)
        return V.majorant;  // the exporter's bound (volume grids)
    if (V.noExtinction)
        return 0.5f;
    float m = 0.0f;
    for (int i = 0; i < 4; ++i) {
        MediumPoint p;
        evalMedium(V, instance, o + d * (a + (b - a) * (float(i) + u) * 0.25f), d, rayFlags, p);
        m = fmaxf(m, fmaxf(maxComponent(p.sigmaS + p.sigmaA), maxComponent(p.emission)));
    }
    return fmaxf(0.5f, 1.5f * m);
}

// The part [a, b] of [a, b] (a ray's) inside the bounding box of a medium's instance, as
// Cycles evaluates object volumes only inside their bounds (its octree): a ray that a
// tracking error left "inside" gathers nothing beyond the object. Bounds: the instance's
// texture space (instance info), the mesh's bounds unless set by hand.
TLX_FN bool mediumSpan(unsigned int instance, float3 o, float3 d, float& a, float& b)
{
    if (instance == ~0u || instance >= params.numInstanceInfo)
        return a < b;
    const float4* w = optixGetInstanceInverseTransformFromHandle(optixGetInstanceTraversableFromIAS(params.handle, instance));
    const float3 oo = make_float3(w[0].x * o.x + w[0].y * o.y + w[0].z * o.z + w[0].w,
                                  w[1].x * o.x + w[1].y * o.y + w[1].z * o.z + w[1].w,
                                  w[2].x * o.x + w[2].y * o.y + w[2].z * o.z + w[2].w);
    const float3 dd = make_float3(w[0].x * d.x + w[0].y * d.y + w[0].z * d.z,
                                  w[1].x * d.x + w[1].y * d.y + w[1].z * d.z,
                                  w[2].x * d.x + w[2].y * d.y + w[2].z * d.z);
    const float4 lo = params.instanceInfo[5 * instance + 3], inv = params.instanceInfo[5 * instance + 4];
    const float l[3] = {lo.x, lo.y, lo.z}, iv[3] = {inv.x, inv.y, inv.z};
    const float po[3] = {oo.x, oo.y, oo.z}, pd[3] = {dd.x, dd.y, dd.z};
    for (int k = 0; k < 3; ++k) {
        if (!(iv[k] > 0.0f))
            continue;  // flat or unknown along this axis
        const float h = l[k] + 1.0f / iv[k], m = 1e-4f * (h - l[k]);
        if (fabsf(pd[k]) < 1e-12f) {
            if (po[k] < l[k] - m || po[k] > h + m)
                return false;
            continue;
        }
        float t0 = (l[k] - m - po[k]) / pd[k], t1 = (h + m - po[k]) / pd[k];
        if (t0 > t1) {
            const float s = t0; t0 = t1; t1 = s;
        }
        a = fmaxf(a, t0);
        b = fminf(b, t1);
    }
    return a < b;
}

TLX_FN unsigned int hashFloat3(float3 v)
{
    return mixHash(__float_as_uint(v.x) ^ mixHash(__float_as_uint(v.y) ^ mixHash(__float_as_uint(v.z))));
}

// Transmittance through a heterogeneous medium over [a, b]: ratio tracking.
TLX_FN float3 ratioTrack(const tlx::Volume& V, unsigned int instance, float3 o, float3 d, float a, float b,
                         unsigned int& rng)
{
    if (!mediumSpan(instance, o, d, a, b))
        return make_float3(1.0f, 1.0f, 1.0f);
    const float bar = mediumMajorant(V, instance, o, d, a, b, tlx::NODE_RAY_SHADOW, nextFloat(rng));
    float3 T = make_float3(1.0f, 1.0f, 1.0f);
    float t = a;
    for (int i = 0; i < 1024; ++i) {
        t += -logf(fmaxf(1.0f - nextFloat(rng), 1e-30f)) / bar;
        if (t >= b)
            break;
        MediumPoint p;
        evalMedium(V, instance, o + d * t, d, tlx::NODE_RAY_SHADOW, p);
        T *= make_float3(1.0f, 1.0f, 1.0f) - (p.sigmaS + p.sigmaA) * (1.0f / bar);
        if (maxComponent(T) <= 1e-4f)
            return make_float3(0.0f, 0.0f, 0.0f);
    }
    return make_float3(fmaxf(T.x, 0.0f), fmaxf(T.y, 0.0f), fmaxf(T.z, 0.0f));
}

// Boundaries of heterogeneous media a shadow ray crosses (__anyhit__shadow, any order).
struct ShadowCrossings {
    int n;
    float t[16];
    int volume[16];
    unsigned int instance[16];
    bool entering[16];
};

// medium: the volume the ray starts in (-1 = none), bounded by mediumInstance. Volume
// boundaries on the way add their medium's optical depth (__anyhit__shadow, in any order):
// with crossings at t_i, the depth inside a homogeneous medium is sum(exits sigma t) -
// sum(entries sigma t) + sigma_open * distance, where sigma_open is the extinction of the
// media still open at the end. Heterogeneous media are ratio-tracked between their sorted
// crossings.
// An emissive mesh's linking, by instance (Session.set_emitter_links); 0 = none.
TLX_FN unsigned int emitterLink(unsigned int instance)
{
    return params.emitterLinks && instance < params.numEmitterLinks ? params.emitterLinks[instance] : 0u;
}

// Shadow linking: the light's blocker set + 1, or 0 when every object casts its shadows.
TLX_FN unsigned int shadowSet(int light)
{
    if (light < 0)
        return 0u;
    if (light >= int(params.numLights))
        return light < int(params.numLights + params.numTriangleLights)
            ? emitterLink(params.triangleLights[light - params.numLights].instance) >> 16 : 0u;
    const int f = params.lights[light].flags;
    return f & tlx::LIGHT_SHADOW_LINKED ? unsigned((f >> 16) & 31) + 1u : 0u;
}

// light: the light the ray goes to, for its shadow linking (-1 = none).
TLX_FN float3 traceShadow(float3 origin, float3 direction, float distance, bool* crossed = nullptr,
                          unsigned int maxHits = 0xffffffu, int medium = -1, unsigned int mediumInstance = ~0u,
                          int light = -1)
{
    // payload 0: bit 0 = reached the light (miss), bit 1 = crossed, bits 3-7 = shadow set + 1,
    // bits 8.. = hits left
    const unsigned int set = shadowSet(light);
    unsigned int visible = min(maxHits, 0xffffffu) << 8 | set << 3;
    unsigned int tr = __float_as_uint(1.0f), tg = tr, tb = tr;
    unsigned int a0 = __float_as_uint(0.0f), a1 = a0, a2 = a0, s0 = a0, s1 = a0, s2 = a0;
    ShadowCrossings xs;
    xs.n = 0;
    unsigned int c0 = 0u, c1 = 0u;
    if (params.anyHeterogeneous)
        packPointer(&xs, c0, c1);
    const unsigned int anyHit = params.anyTransparent || anyClip() || set ? 0u : unsigned(OPTIX_RAY_FLAG_DISABLE_ANYHIT);
    const float tmax = distance * 0.9999f;
    optixTrace(params.handle, origin, direction, 0.0f, tmax, rayTime(),
               OptixVisibilityMask(tlx::VISIBLE_SHADOW),
               anyHit | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 1, visible, tr, tg, tb, a0, a1, a2, s0, s1, s2, c0, c1);
    if (crossed)
        *crossed = (visible & 2u) != 0;
    if (!(visible & 1u) || xs.n > 16)
        return make_float3(0.0f, 0.0f, 0.0f);
    float3 t = make_float3(__uint_as_float(tr), __uint_as_float(tg), __uint_as_float(tb));
    float3 tau = make_float3(__uint_as_float(a0), __uint_as_float(a1), __uint_as_float(a2));
    float3 open = make_float3(__uint_as_float(s0), __uint_as_float(s1), __uint_as_float(s2));
    const bool startHet = medium >= 0 && params.volumes[medium].closures >= 0;
    if (medium >= 0 && !startHet)
        open += params.volumes[medium].sigmaS + params.volumes[medium].sigmaA;
    if (tmax < 1e15f)  // a distant light lies outside every (closed) medium
        tau += make_float3(fmaxf(open.x, 0.0f), fmaxf(open.y, 0.0f), fmaxf(open.z, 0.0f)) * tmax;
    if (maxComponent(tau) > 0.0f)
        t *= make_float3(expf(-fmaxf(tau.x, 0.0f)), expf(-fmaxf(tau.y, 0.0f)), expf(-fmaxf(tau.z, 0.0f)));
    if (startHet || xs.n > 0) {
        for (int i = 1; i < xs.n; ++i)  // insertion sort by distance
            for (int j = i; j > 0 && xs.t[j] < xs.t[j - 1]; --j) {
                const float ft = xs.t[j]; xs.t[j] = xs.t[j - 1]; xs.t[j - 1] = ft;
                const int fv = xs.volume[j]; xs.volume[j] = xs.volume[j - 1]; xs.volume[j - 1] = fv;
                const unsigned int fi = xs.instance[j]; xs.instance[j] = xs.instance[j - 1]; xs.instance[j - 1] = fi;
                const bool fe = xs.entering[j]; xs.entering[j] = xs.entering[j - 1]; xs.entering[j - 1] = fe;
            }
        unsigned int rng = hashFloat3(origin) ^ mixHash(hashFloat3(direction) + params.seed);
        int cur = startHet ? medium : -1;
        unsigned int curInst = mediumInstance;
        float from = 0.0f;
        for (int i = 0; i <= xs.n && !isBlack(t); ++i) {
            const float to = i < xs.n ? xs.t[i] : (tmax < 1e15f ? tmax : from);
            if (cur >= 0 && to > from)
                t *= ratioTrack(params.volumes[cur], curInst, origin, direction, from, to, rng);
            if (i == xs.n)
                break;
            if (xs.entering[i]) {
                cur = xs.volume[i];
                curInst = xs.instance[i];
            } else if (cur == xs.volume[i]) {
                cur = -1;
            }
            from = to;
        }
    }
    return t;
}

struct Frame {
    float3 t, b, n;
    __forceinline__ __device__ float3 toLocal(float3 v) const { return make_float3(dot(v, t), dot(v, b), dot(v, n)); }
    __forceinline__ __device__ float3 toWorld(float3 v) const { return t * v.x + b * v.y + n * v.z; }
};

// --- Programs -------------------------------------------------------------------------

TLX_FN void addTo(float4* buffer, unsigned int pixel, float3 v, float w)
{
    float4 a = buffer[pixel];
    a.x += v.x; a.y += v.y; a.z += v.z; a.w += w;
    buffer[pixel] = a;
}

// OSL camera shader, direct callable 2 (see Renderer::setCameraShader), called as
// Cycles calls it: P = position on the sensor in 0..1 from the bottom-left, N = lens
// sample in 0..1. Outputs position, direction and throughput in camera space (x right,
// y up, z forward); turns them into a world-space ray. False = no ray (zero throughput).
TLX_FN void oslCameraLocal(float u, float v, float lensU, float lensV, float out[9])
{
    tlx::OslShaderGlobals sg = {};
    const float4 r = params.oslRaster;
    sg.P = {r.x + r.z * u, r.y + r.w * v, 0.0f};
    sg.dPdx = {r.z / params.width, 0.0f, 0.0f};
    sg.dPdy = {0.0f, r.w / params.height, 0.0f};
    sg.N = {lensU, lensV, 0.0f};
    sg.raytype = 1;  // camera
    const float init[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    for (int i = 0; i < 9; ++i)
        out[i] = init[i];
    optixDirectCall<void>(2u, (void*)&sg, (void*)nullptr, (void*)nullptr, (void*)out, 0, (void*)nullptr);
}

TLX_FN bool oslCamera(float u, float v, float lensU, float lensV, float3& origin, float3& direction,
                      float3& weight)
{
    float out[9];
    oslCameraLocal(u, v, lensU, lensV, out);
    weight = make_float3(out[6], out[7], out[8]);
    const float3 d = out[3] * params.camRight + out[4] * params.camUp + out[5] * params.camForward;
    if ((weight.x == 0.0f && weight.y == 0.0f && weight.z == 0.0f) || dot(d, d) == 0.0f)
        return false;
    origin = params.camOrigin + out[0] * params.camRight + out[1] * params.camUp + out[2] * params.camForward;
    direction = normalize(d);
    return true;
}

// A point on the unit aperture: concentric disk or regular polygon, x squeezed by the
// anamorphic ratio (Cycles' camera_sample_aperture, sample_uniform_disk,
// regular_polygon_sample).
TLX_FN float2 apertureSample(float r1, float r2)
{
    float2 b;
    if (params.camBlades == 0.0f) {
        const float a = 2.0f * r1 - 1.0f, c = 2.0f * r2 - 1.0f;
        if (a == 0.0f && c == 0.0f) {
            b = make_float2(0.0f, 0.0f);
        } else {
            float r, phi;
            if (a * a > c * c) {
                r = a;
                phi = 0.25f * TLX_PI * (c / a);
            } else {
                r = c;
                phi = 0.5f * TLX_PI - 0.25f * TLX_PI * (a / c);
            }
            b = make_float2(r * cosf(phi), r * sinf(phi));
        }
    } else {
        const float corners = params.camBlades;
        float u = r1, v = r2;
        const float corner = floorf(u * corners);
        u = u * corners - corner;
        u = sqrtf(u);
        v = v * u;
        u = 1.0f - u;
        const float angle = TLX_PI / corners;
        const float2 p = make_float2((u + v) * cosf(angle), (u - v) * sinf(angle));
        const float rot = params.camBladeRotation + corner * 2.0f * angle;
        const float cr = cosf(rot), sr = sinf(rot);
        b = make_float2(cr * p.x - sr * p.y, sr * p.x + cr * p.y);
    }
    b.x *= params.camInvRatio;
    return b;
}

// The plane of the pupil around a chief ray.
TLX_FN void lensFrame(const float3& d, float3& e1, float3& e2)
{
    e1 = fabsf(d.x) < 0.9f ? normalize(cross(d, make_float3(1.0f, 0.0f, 0.0f)))
                           : normalize(cross(d, make_float3(0.0f, 1.0f, 0.0f)));
    e2 = cross(d, e1);
}

// Baked lens mode (9.1): a primary ray from the baked tables. One colour channel per
// sample (its own chief ray: chromatic aberration), weight 3 x that channel's vignetting;
// depth of field by an aperture sample across the chief ray, aimed at its focus point.
TLX_FN bool bakedLensRay(float u, float v, float r1, float r2, float3& origin, float3& direction, float3& weight)
{
    const int N = params.lensRes;
    const unsigned int n = N * N;
    // Real time (lensBaked 2) has one sample per pixel: a channel per sample would be colour
    // noise, so it takes green's ray with every channel's vignetting (no chromatic aberration).
    const bool hero = params.lensBaked == 1;
    float z = hero ? r1 * 3.0f : r1;
    const int c = hero ? min(int(z), 2) : 1;
    z -= hero ? float(c) : 0.0f;
    float3 vigRGB = make_float3(0.0f, 0.0f, 0.0f);
    const float fx = fminf(fmaxf(u, 0.0f), 1.0f) * (N - 1), fy = fminf(fmaxf(v, 0.0f), 1.0f) * (N - 1);
    const int i = min(int(fx), N - 2), j = min(int(fy), N - 2);
    const float tx = fx - i, ty = fy - j;
    float3 d = make_float3(0.0f, 0.0f, 0.0f), o = d;
    float vig = 0.0f, radius = 0.0f, vergence = 0.0f, area = 1.0f;
    for (int k = 0; k < 4; ++k) {
        const unsigned int idx = (j + (k >> 1)) * N + i + (k & 1);
        const float4 a = params.lensBDir[c * n + idx];
        if (a.w <= 0.0f)
            return false;
        const float w = ((k & 1) ? tx : 1.0f - tx) * ((k >> 1) ? ty : 1.0f - ty);
        const float4 b = params.lensBOrg[c * n + idx];
        const float2 p = params.lensBPupil[idx];
        d = d + w * make_float3(a.x, a.y, a.z);
        o = o + w * make_float3(b.x, b.y, b.z);
        vig += w * b.w;
        if (!hero)
            vigRGB = vigRGB + w * make_float3(params.lensBOrg[idx].w, b.w, params.lensBOrg[2 * n + idx].w);
        radius += w * p.x;
        vergence += w * p.y;
    }
    d = normalize(d);
    if (radius > 0.0f) {
        // The lens's own opening: a disk sample stretched to the pupil's reach at its angle,
        // weighted back to even over the area (not at real time: one sample a pixel, that is noise).
        const float2 l = apertureSample(z, r2);
        const int R = tlx::kLensShapeRes, A = tlx::kLensShapeAngles;
        const float sx = fminf(fmaxf(u, 0.0f), 1.0f) * (R - 1), sy = fminf(fmaxf(v, 0.0f), 1.0f) * (R - 1);
        const int si = min(int(sx), R - 2), sj = min(int(sy), R - 2);
        const float at = (atan2f(l.y, l.x) * (0.5f * TLX_INV_PI) + 0.5f) * A;
        const int a0 = min(int(at), A - 1), a1 = (a0 + 1) % A;
        const float ta = at - a0;
        float reach = 0.0f, mean2 = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float w = ((k & 1) ? sx - si : 1.0f - (sx - si)) * ((k >> 1) ? sy - sj : 1.0f - (sy - sj));
            const float* s = params.lensBShape + ((sj + (k >> 1)) * R + si + (k & 1)) * (A + 1);
            reach += w * (s[a0] + ta * (s[a1] - s[a0]));
            mean2 += w * s[A];
        }
        float3 e1, e2;
        lensFrame(d, e1, e2);
        const float3 shifted = o + (e1 * l.x + e2 * l.y) * reach;
        area = hero && mean2 > 0.0f ? reach * reach / mean2 : 1.0f;
        if (vergence > 1e-6f)
            d = normalize(o + d * (1.0f / vergence) - shifted);
        o = shifted;
    }
    origin = params.camOrigin + o.x * params.camRight + o.y * params.camUp + o.z * params.camForward;
    direction = normalize(d.x * params.camRight + d.y * params.camUp + d.z * params.camForward);
    weight = area * (hero ? make_float3(c == 0 ? 3.0f * vig : 0.0f, c == 1 ? 3.0f * vig : 0.0f, c == 2 ? 3.0f * vig : 0.0f)
                          : vigRGB);
    return vig != 0.0f;
}

// Camera ray for pixel (px, py) from sample group 0. False: the camera shader made no
// ray; the sample adds black.
TLX_FN bool primaryRay(unsigned int px, unsigned int py, const Sampler& sampler, float3& origin,
                       float3& direction, float3& throughput)
{
    const float4 uPixel = sampler.get4(0);
    const float u = (px + uPixel.x) / params.width;
    const float v = (py + uPixel.y) / params.height;
    float3 camOrigin = params.camOrigin, camLowerLeft = params.camLowerLeft, camRight = params.camRight,
           camUp = params.camUp, camForward = params.camForward;
    const float t = sampler.get4(0x6d62u).x;  // shutter time, own sample group
    if (params.rayTimes) {  // object motion blur: every ray of this sample at time t
        const uint3 i = optixGetLaunchIndex();
        const unsigned int k = i.y * optixGetLaunchDimensions().x + i.x;
        if (k < params.numRayTimes)
            params.rayTimes[k] = t;
    }
    if (params.camMotion) {
        // Camera motion blur: a uniform time in the shutter, the pose interpolated linearly
        // (the frame's basis vectors; exact for translation, close for small turns).
        camOrigin = camOrigin + (params.camOrigin1 - camOrigin) * t;
        camLowerLeft = camLowerLeft + (params.camLowerLeft1 - camLowerLeft) * t;
        camRight = camRight + (params.camRight1 - camRight) * t;
        camUp = camUp + (params.camUp1 - camUp) * t;
        camForward = normalize(camForward + (params.camForward1 - camForward) * t);
    }
    const float3 onFilm = camLowerLeft + u * camRight + v * camUp;
    throughput = make_float3(1.0f, 1.0f, 1.0f);
    if (params.camOrtho == 2 && params.lensBaked)
        return bakedLensRay(u, v, uPixel.z, uPixel.w, origin, direction, throughput);
    if (params.camOrtho == 2)
        return oslCamera(u, v, uPixel.z, uPixel.w, origin, direction, throughput);
    if (params.camOrtho) {
        origin = camOrigin + onFilm;
        direction = camForward;
    } else {
        origin = camOrigin;
        direction = normalize(onFilm);
        if (params.camLensRadius > 0.0f) {
            // Thin lens (Cycles): rays through the aperture meet on the plane of focus.
            float2 l = apertureSample(uPixel.z, uPixel.w);
            l = make_float2(l.x * params.camLensRadius, l.y * params.camLensRadius);
            const float3 focus = origin + direction * (params.camFocalDistance / dot(direction, camForward));
            origin = origin + normalize(camRight) * l.x + normalize(camUp) * l.y;
            direction = normalize(focus - origin);
        }
    }
    return true;
}

// --- Dispersion (milestone 12) ---------------------------------------------------------

// CIE 1931 colour matching functions, multi-lobe fit (Wyman, Sloan and Shirley 2013), as
// addon/mirage/spectral.py.
TLX_FN float cieLobe(float x, float mu, float s1, float s2)
{
    const float t = (x - mu) / (x < mu ? s1 : s2);
    return expf(-0.5f * t * t);
}

TLX_FN float3 cieXYZ(float l)
{
    return make_float3(1.056f * cieLobe(l, 599.8f, 37.9f, 31.0f) + 0.362f * cieLobe(l, 442.0f, 16.0f, 26.7f)
                           - 0.065f * cieLobe(l, 501.1f, 20.4f, 26.2f),
                       0.821f * cieLobe(l, 568.8f, 46.9f, 40.5f) + 0.286f * cieLobe(l, 530.9f, 16.3f, 31.1f),
                       1.217f * cieLobe(l, 437.0f, 11.8f, 36.0f) + 0.681f * cieLobe(l, 459.0f, 26.0f, 13.8f));
}

// A wavelength for a path that meets a dispersive surface, and the weight on its RGB
// throughput: linear Rec.709 of the wavelength's colour matching values, scaled per channel
// so that the weight averages to exactly (1, 1, 1) over [360, 830] nm (white stays white),
// over the pdf, the mixture of the fit's positive lobes (half-normal sides). RT samples the
// same way: three fixed wavelengths (the channel peaks) lost a whole channel wherever one
// peak's deviation missed what the spectrum's spread hits (prism: blue 0.03 of RS).
TLX_CALL float sampleWavelength(float4 u, float3& weight)
{
    // Lobes: amplitude, mean, left and right sigma; areas a sqrt(pi / 2) (s1 + s2).
    const float L[6][4] = {{1.056f, 599.8f, 37.9f, 31.0f}, {0.362f, 442.0f, 16.0f, 26.7f}, {0.821f, 568.8f, 46.9f, 40.5f},
                           {0.286f, 530.9f, 16.3f, 31.1f}, {1.217f, 437.0f, 11.8f, 36.0f}, {0.681f, 459.0f, 26.0f, 13.8f}};
    const float total = 324.362712f;  // sum of the areas
    float target = u.x * total;
    int j = 5;
    for (int i = 0; i < 6; ++i) {
        const float area = L[i][0] * 1.2533141f * (L[i][2] + L[i][3]);
        if (target < area) {
            j = i;
            break;
        }
        target -= area;
    }
    const float s1 = L[j][2], s2 = L[j][3];
    const bool left = u.y * (s1 + s2) < s1;
    const float x = 1.41421356f * erfinvf(fminf(u.z, 0.9999999f)) * (left ? s1 : s2);
    const float l = left ? L[j][1] - x : L[j][1] + x;
    float pdf = 0.0f;
    for (int i = 0; i < 6; ++i)
        pdf += L[i][0] * cieLobe(l, L[i][1], L[i][2], L[i][3]);
    pdf /= total;
    if (l < 360.0f || l > 830.0f || !(pdf > 0.0f)) {
        weight = make_float3(0.0f, 0.0f, 0.0f);
        return l;
    }
    const float3 x3 = cieXYZ(l);
    const float3 rgb = make_float3(3.2404542f * x3.x - 1.5371385f * x3.y - 0.4985314f * x3.z,
                                   -0.9692660f * x3.x + 1.8760108f * x3.y + 0.0415560f * x3.z,
                                   0.0556434f * x3.x - 0.2040259f * x3.y + 1.0572252f * x3.z);
    if (params.realtime) {
        // The response clipped at zero, normalised by its own integrals: the denoiser clips
        // its input at zero per frame, and the negative parts of the exact response (beyond
        // Rec.709's gamut) then left red and blue 38 % and 54 % too bright on the prism.
        weight = make_float3(fmaxf(rgb.x, 0.0f) / 176.177322f, fmaxf(rgb.y, 0.0f) / 115.391275f,
                             fmaxf(rgb.z, 0.0f) / 109.370546f) * (1.0f / pdf);
        return l;
    }
    // per channel: integral over [360, 830] of the Rec.709 response to equal energy
    weight = make_float3(rgb.x / 128.335162f, rgb.y / 101.543786f, rgb.z / 97.116889f) * (1.0f / pdf);
    return l;
}

// --- Real-time mode: ReSTIR DI and the radiance cache -----------------------------------

TLX_FN unsigned int rtHash(unsigned int pixel, unsigned int salt)
{
    return pcgHash(pixel * 9781u + params.frame * 6271u + salt * 0x9e3779b9u);
}

// --- NPR: toon shading ---------------------------------------------------------------

// Irradiance from the environment's spherical-harmonic fit at a world normal, before
// envScale; smooth and noise-free, without shadowing.
TLX_FN float3 envIrradianceSH(float3 nWorld)
{
    const float3 n = envToTexture(nWorld);
    const float y[9] = {0.282095f, 0.488603f * n.y, 0.488603f * n.z, 0.488603f * n.x, 1.092548f * n.x * n.y,
                        1.092548f * n.y * n.z, 0.315392f * (3.0f * n.z * n.z - 1.0f), 1.092548f * n.x * n.z,
                        0.546274f * (n.x * n.x - n.y * n.y)};
    float3 e = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < 9; ++k)
        e += params.envSH[k] * y[k];
    return make_float3(fmaxf(e.x, 0.0f), fmaxf(e.y, 0.0f), fmaxf(e.z, 0.0f));
}

// Colour of a camera hit in Mirage NPR: each analytic light lights the base colour in a
// few hard steps of its cosine, with a hard shadow and a hard highlight, plus a fill share
// of its strength everywhere. The world adds its light from a spherical-harmonic fit, cut
// into the same steps relative to its brightest direction.
TLX_FN float3 toonShade(const HitInfo& hit, float3 direction, const ShadingParams& sp, float3 ns, float3 ng,
                        float3 emission, float u1, float u2)
{
    float3 c = emission;
    const float3 base = sp.baseColor;
    const float3 p = hit.position;
    for (unsigned int i = 0; i < params.numLights; ++i) {
        if (int(i) == params.envLightIndex)
            continue;
        const LightSample ls = sampleLight(params.lights[i], p, 0.5f, 0.5f);
        if (isBlack(ls.weight))
            continue;
        c += base * ls.weight * (params.nprFill * TLX_INV_PI);
        const float cosL = dot(ns, ls.direction);
        if (cosL <= 0.0f)
            continue;
        if (params.nprShadows) {
            const float3 origin = offsetRay(p, dot(ls.direction, ng) < 0.0f ? -ng : ng);
            if (isBlack(traceShadow(origin, ls.direction, ls.distance, nullptr, 0xffffffu, -1, ~0u, int(i))))
                continue;
        }
        const float band = ceilf(cosL * float(params.nprBands) - 1e-4f) / float(params.nprBands);
        c += base * ls.weight * (band * TLX_INV_PI);
        if (params.nprSpecular > 0.0f && sp.roughness < 0.6f) {
            // Highlight spot: Blinn lobe sharpened by smoothness, cut hard at half height.
            const float3 h = normalize(ls.direction - direction);
            const float shininess = 2.0f / fmaxf(sp.roughness * sp.roughness, 1e-3f);
            if (powf(fmaxf(dot(ns, h), 0.0f), shininess) > 0.5f)
                c += sp.specularTint * ls.weight * (params.nprSpecular * (1.0f - sp.roughness) * TLX_INV_PI);
        }
    }
    if (params.envTexture) {
        const float3 e = envIrradianceSH(ns);
        const float t = params.envIrradianceMax > 0.0f ? luminance(e) / params.envIrradianceMax : 0.0f;
        if (t > 0.0f) {
            const float band = ceilf(fminf(t, 1.0f) * float(params.nprBands) - 1e-4f) / float(params.nprBands);
            c += base * e * params.envScale * (band / t * TLX_INV_PI);
        }
    } else {
        c += base * params.worldColor;  // a constant world: irradiance pi * colour
    }
    return c;
}

// The coat's normal (Coat Normal) in the shading frame: turned to the side the ray came
// from, as the shading normal, and made a valid reflection for the viewer (Cycles' coat
// normal gets the same treatment). (0, 0, 1) where there is none.
TLX_FN float3 coatNormalLocal(const ShadingParams& sp, const Frame& frame, float3 ng, float3 woWorld)
{
    if (!(sp.coatWeight > 0.0f) || !(dot(sp.coatNormal, sp.coatNormal) > 1e-20f))
        return make_float3(0.0f, 0.0f, 1.0f);
    float3 n = normalize(sp.coatNormal);
    if (dot(n, ng) < 0.0f)
        n = -n;
    if (!(params.portsOff & tlx::PORT_VALID_NORMAL))
        n = validShadingNormal(n, ng, woWorld);
    const float3 l = frame.toLocal(n);
    return l.z < 1.0f - 1e-6f ? normalize(l) : make_float3(0.0f, 0.0f, 1.0f);
}

// The sheen's normal (Cycles: base and coat normals mixed by Coat Weight), local.
TLX_FN float3 sheenNormalLocal(const ShadingParams& sp, float3 coatN)
{
    if (coatN.z >= 1.0f || !(sp.sheenWeight > 0.0f))
        return make_float3(0.0f, 0.0f, 1.0f);
    const float w = fminf(sp.coatWeight, 1.0f);
    return normalize(make_float3(coatN.x * w, coatN.y * w, 1.0f - w + coatN.z * w));
}

// Hands a BSDF the unperturbed normal when a normal or bump map tilted the shading frame.
TLX_FN void bumpFrame(Bsdf& b, const Frame& frame, const HitInfo& hit, float3 ng)
{
    if (hit.smoothNormal.x == hit.shadingNormal.x && hit.smoothNormal.y == hit.shadingNormal.y
        && hit.smoothNormal.z == hit.shadingNormal.z)
        return;
    const float3 n = dot(hit.smoothNormal, ng) < 0.0f ? -hit.smoothNormal : hit.smoothNormal;
    b.bumped = true;
    b.smoothN = frame.toLocal(n);
}

// A material evaluated at one path vertex: its node program, the emission of all its
// closures, and one scattering closure picked in proportion to its weight. The pick
// replaces the closure sum by one closure times scale (weight / probability).
TLX_FN bool strokeAt(const HitInfo& hit, int4& cell, float3& normal);
TLX_FN unsigned int strokeHash(int x, int y, int z, int w);

// NPR-2: the stroke's normal mixed into the shading normal (mNPR: mix(N, N_stroke, Strength)),
// and its per-stroke colour jitter.
TLX_FN void applyStroke(HitInfo& hit, ShadingParams& sp)
{
    int4 cell;
    float3 ns;
    if (!strokeAt(hit, cell, ns))
        ns = hit.geometricNormal;  // a sliver of a cell the export's samples missed: still flat
    float3 n = hit.shadingNormal;
    if (dot(ns, n) < 0.0f)
        ns = -ns;
    const bool plain = n.x == hit.smoothNormal.x && n.y == hit.smoothNormal.y && n.z == hit.smoothNormal.z;
    hit.shadingNormal = normalize(n + (ns - n) * params.strokeStrength);
    if (plain)
        hit.smoothNormal = hit.shadingNormal;  // a facet, not a bump: no bump shadowing
    if (params.strokeHue != 0.0f || params.strokeValue != 0.0f) {
        const unsigned int h = strokeHash(cell.x, cell.y, cell.z, cell.w);
        const float a = (h & 0xffffu) * (1.0f / 65535.0f) - 0.5f, b = (h >> 16) * (1.0f / 65535.0f) - 0.5f;
        float3 hsv = rgbToHsv(sp.baseColor);
        hsv.x = hsv.x + a * params.strokeHue;
        hsv.x -= floorf(hsv.x);
        hsv.z = fmaxf(hsv.z * (1.0f + 2.0f * b * params.strokeValue), 0.0f);
        sp.baseColor = hsvToRgb(hsv);
    }
}

struct SurfaceEval {
    float3 emission;
    int kind;            // CLOSURE_* of the pick, -1 = nothing scatters
    float3 scale;
    ShadingParams sp;    // the pick's parameters (Principled and Translucent)
};

// Random number for the closure pick at a path vertex, shared by the passes that shade it.
TLX_FN float closureRandom(const Sampler& sampler, unsigned int depth, int transparentDepth)
{
    const unsigned int h = mixHash(sampler.seed ^ mixHash(sampler.index * 0x9e3779b9u + depth * 0x85ebca6bu
                                                         + unsigned(transparentDepth) * 0xc2b2ae35u + 0x27d4eb2fu));
    return (h >> 8) * (1.0f / 16777216.0f);
}

// Evaluates the material at hit; perturbs hit.shadingNormal by the pick's normal map.
TLX_CALL SurfaceEval evalSurface(HitInfo& hit, unsigned int rayFlags, int depth, int transparentDepth, float u,
                                 Sampler sampler)
{
    const unsigned int base = materialBase(hit.material);
    const Material& first = params.materials[base];
    float4 r[tlx::NODE_REGISTERS];
    if (first.program >= 0) {
        NodeCtx ctx;
        ctx.uv = hit.uv;
        ctx.objectPos = hit.objectPos;
        ctx.restOffset = hit.restPos - hit.objectPos;
        ctx.undispPos = hit.undispPos;
        ctx.undispNormal = hit.undispNormal;
        ctx.worldToObject = hit.worldToObject;
        ctx.normal = hit.smoothNormal;
        ctx.trueNormal = hit.geometricNormal;
        ctx.dpdu = hit.dpdu;
        ctx.dpdv = hit.dpdv;
        ctx.rayFlags = rayFlags;
        ctx.depth = depth;
        ctx.transparentDepth = transparentDepth;
        ctx.position = hit.position;
        ctx.incoming = hit.incoming;
        ctx.instance = hit.instance;
        ctx.rayLength = hit.t;
        ctx.color = hit.color;
        ctx.curve = hit.curve;
        if (params.anyAo)
            ctx.sampler = sampler;
        runNodes<true>(first, ctx, r);
        if (first.displaceReg >= 0) {
            // Displacement as bump: the surface's own normal from here on (Cycles' sd->N).
            const float3 d = xyz(r[first.displaceReg]);
            if (dot(d, d) > 1e-20f)
                hit.smoothNormal = hit.shadingNormal = normalize(d);
        }
    }
    SurfaceEval e;
    e.emission = materialEmission(base, hit.uv, r);
    e.kind = -1;
    e.scale = make_float3(0.0f, 0.0f, 0.0f);
    const int n = first.numClosures;
    float total = 0.0f;
    for (int i = 0; i < n; ++i) {
        const Material& c = closureAt(base, i);
        if (c.closure != tlx::CLOSURE_EMISSION)
            total += closureWeight(c, r);
    }
    if (!(total > 0.0f))
        return e;
    float target = u * total;
    int pick = -1;
    for (int i = 0; i < n; ++i) {
        const Material& c = closureAt(base, i);
        if (c.closure == tlx::CLOSURE_EMISSION)
            continue;
        const float w = closureWeight(c, r);
        if (w <= 0.0f)
            continue;
        pick = i;
        if (target < w)
            break;
        target -= w;
    }
    if (pick < 0)
        return e;
    const Material& c = closureAt(base, pick);
    e.kind = c.closure;
    e.scale = make_float3(total, total, total);
    if (c.closure == tlx::CLOSURE_TRANSPARENT) {
        e.scale *= regColor(r, c.baseColorReg, c.baseColorTex, hit.uv, c.baseColor);
    } else if (c.closure == tlx::CLOSURE_PRINCIPLED || c.closure == tlx::CLOSURE_TRANSLUCENT) {
        e.sp = shadingParams(c, hit.uv, hit.frontFacing != 0, r);
        if ((c.normalTex >= 0 || c.normalReg >= 0 || c.bumpTex >= 0)
            && (dot(hit.dpdu, hit.dpdu) > 0.0f || c.normalSpace == tlx::NORMAL_DIRECT))
            hit.shadingNormal = perturbedNormal(c, hit.smoothNormal, hit.uv, hit.dpdu, hit.dpdv, r, hit.worldToObject);
        if (params.nprStrokes)
            applyStroke(hit, e.sp);
        // A constant may pass 1 (Glossy BSDF anisotropy, nodes.py); node-driven Principled values saturate.
        const float an = c.anisotropicReg >= 0 ? saturatef(r[c.anisotropicReg].x)
                                               : fminf(fmaxf(c.anisotropic, 0.0f), 0.9999f / 0.9f);
        if (an > 0.0f && c.closure == tlx::CLOSURE_PRINCIPLED) {
            const float3 n = hit.shadingNormal;
            float3 t;
            if (c.tangentReg >= 0) {
                t = xyz(r[c.tangentReg]);
            } else {
                // Cycles' default: a Tangent node, radial around the object's Z axis on
                // Generated coordinates, carried to world space as a normal.
                float3 g = make_float3(0.5f, 0.5f, 0.5f);
                if (hit.instance < params.numInstanceInfo) {
                    const float4 lo = params.instanceInfo[5 * hit.instance + 3];
                    const float4 inv = params.instanceInfo[5 * hit.instance + 4];
                    g = make_float3((hit.objectPos.x - lo.x) * inv.x, (hit.objectPos.y - lo.y) * inv.y,
                                    (hit.objectPos.z - lo.z) * inv.z);
                }
                const float3 to = make_float3(-(g.y - 0.5f), g.x - 0.5f, 0.0f);
                const float3* m = hit.worldToObject;
                t = m[0] * to.x + m[1] * to.y + m[2] * to.z;
                const float3 sn = hit.smoothNormal;
                const float3 q = cross(t, sn);
                t = dot(q, q) > 0.0f ? cross(sn, normalize(q)) : make_float3(0.0f, 0.0f, 0.0f);
            }
            const float rot = c.anisotropicRotationReg >= 0 ? r[c.anisotropicRotationReg].x : c.anisotropicRotation;
            if (rot != 0.0f)
                t = rotateAround(t, n, rot * 2.0f * TLX_PI);
            e.sp.anisotropic = dot(t, t) > 0.0f ? an : 0.0f;
            e.sp.tangent = t;
        }
    }
    return e;
}

// Shading frame and BSDF at a hit, as the path loop sets them up.
struct Surface {
    unsigned int instance;  // for light linking
    Frame frame;
    float3 ng;  // geometric normal facing the viewer
    float3 wo;  // local
    Bsdf bsdf;
    bool sharp; // mirror or clear glass: light sampling is pointless there
};

TLX_FN bool makeSurface(HitInfo& hit, float3 direction, Surface& s, const Sampler& sampler)
{
    SurfaceEval ev = evalSurface(hit, tlx::NODE_RAY_CAMERA, 0, 0, closureRandom(sampler, 0, 0), sampler);
    if (ev.kind != tlx::CLOSURE_PRINCIPLED && ev.kind != tlx::CLOSURE_TRANSLUCENT)
        return false;
    if (!params.anyCoatNormal)  // as the path's lobe flags: a bound pipeline drops the coat frame
        ev.sp.coatNormal = make_float3(0.0f, 0.0f, 0.0f);
    s.instance = hit.instance;
    s.ng = hit.geometricNormal;
    if (dot(s.ng, direction) > 0.0f)
        s.ng = -s.ng;
    float3 ns = hit.shadingNormal;
    if (dot(ns, s.ng) < 0.0f)
        ns = -ns;
    const float3 nsDiffuse = ns;
    if (hasGlossy(ev.sp))
        ns = validShadingNormal(ns, s.ng, -direction);
    s.frame.n = ns;
    shadingBasis(ev.sp, ns, s.frame.t, s.frame.b);
    s.wo = s.frame.toLocal(-direction);
    if (s.wo.z <= 1e-6f)
        s.wo.z = 1e-6f;
    const ShadingParams& sp = ev.sp;
    s.sharp = sp.roughness < 0.1f && (sp.metallic > 0.5f || sp.transmission > 0.5f);
    const float3 coatN = coatNormalLocal(sp, s.frame, s.ng, -direction);
    const float3 sheenN = sheenNormalLocal(sp, coatN);
    s.bsdf = setupBsdf(sp, s.wo.z, params.tables, coatN.z < 1.0f ? dot(s.wo, coatN) : -1.0f,
                       sheenN.z < 1.0f ? fmaxf(dot(s.wo, sheenN), 1e-6f) : -1.0f);
    s.bsdf.coatN = coatN;
    s.bsdf.sheenN = sheenN;
    s.bsdf.diffN = s.frame.toLocal(nsDiffuse);
    bumpFrame(s.bsdf, s.frame, hit, s.ng);
    return s.bsdf.valid;
}

// Receiver set k (of a light or an emissive mesh): whether the instance is in it.
TLX_FN bool inReceiverSet(unsigned int k, unsigned int instance)
{
    const unsigned int mask = instance < params.numInstanceInfo
        ? __float_as_uint(params.instanceInfo[5 * instance + 4].w) : 0u;
    return (mask >> k) & 1u;
}

// Light linking: false when the light has a receiver set the instance is not in.
TLX_FN bool lightReaches(int light, unsigned int instance)
{
    if (light < 0)
        return true;
    if (light >= int(params.numLights)) {
        const unsigned int link = light < int(params.numLights + params.numTriangleLights)
            ? emitterLink(params.triangleLights[light - params.numLights].instance) & 0xffffu : 0u;
        return !link || inReceiverSet(link - 1u, instance);
    }
    const int f = params.lights[light].flags;
    if (!(f & tlx::LIGHT_LINKED))
        return true;
    return inReceiverSet((f >> 8) & 31, instance);
}

// A light sample (light, u1, u2) replayed at a surface: the integrand in primary sample
// space, BSDF * cos * Le / pdf(solid angle). ls receives the light point for shadowing.
TLX_FN float3 restirIntegrand(float3 p, const Surface& s, int light, float u1, float u2, LightSample& ls)
{
    ls = !lightReaches(light, s.instance) ? invalidSample()
       : light < int(params.numLights) ? sampleLight(params.lights[light], p, u1, u2)
                                       : sampleTriangleLight(params.triangleLights[light - params.numLights], p, u1, u2);
    const float3 wi = s.frame.toLocal(ls.direction);
    if (isBlack(ls.weight) || (dot(ls.direction, s.ng) < 0.0f) != (wi.z < 0.0f))
        return make_float3(0.0f, 0.0f, 0.0f);  // wrong side of the true surface
    float pdfB;
    return evalBsdf(s.bsdf, s.wo, wi, pdfB, lightSkip(light)) * ls.weight;  // the light's ray visibility, as NEE
}

TLX_FN tlx::Reservoir emptyReservoir()
{
    tlx::Reservoir r;
    r.light = -1;
    r.u1 = r.u2 = r.wSum = r.M = r.W = r.pad0 = r.pad1 = 0.0f;
    return r;
}

// Weighted reservoir sampling step; true if the candidate was taken.
TLX_FN bool reservoirAdd(tlx::Reservoir& r, int light, float u1, float u2, float w, float M, float u)
{
    r.wSum += w;
    r.M += M;
    if (w > 0.0f && u * r.wSum < w) {
        r.light = light;
        r.u1 = u1;
        r.u2 = u2;
        return true;
    }
    return false;
}

// Merges reservoir q from another pixel or frame, its target re-evaluated at this
// surface; its candidate count is capped at Mcap. pHatSel tracks the chosen target.
TLX_FN void reservoirMerge(tlx::Reservoir& r, float& pHatSel, const tlx::Reservoir& q, float Mcap, float3 p,
                           const Surface& s, float u)
{
    const float M = fminf(q.M, Mcap);
    if (M <= 0.0f)
        return;
    float pHat = 0.0f;
    if (q.light >= 0 && q.light < int(params.numLights + params.numTriangleLights)) {
        LightSample ls;
        pHat = luminance(restirIntegrand(p, s, q.light, q.u1, q.u2, ls));
    }
    if (reservoirAdd(r, q.light, q.u1, q.u2, pHat * q.W * M, M, u))
        pHatSel = pHat;
}

TLX_FN void reservoirFinish(tlx::Reservoir& r, float pHatSel)
{
    r.W = pHatSel > 0.0f && r.M > 0.0f ? r.wSum / (r.M * pHatSel) : 0.0f;
}

// Same surface, judged by position and normal (temporal and spatial reuse).
TLX_FN bool similarSurface(float4 g, float4 n, float3 p, float3 normal, float t)
{
    return g.w > 0.0f && dot(make_float3(n.x, n.y, n.z), normal) > 0.9f
        && length(make_float3(g.x, g.y, g.z) - p) < 0.05f * t;
}

// --- OSL camera reprojection (milestone 9) ----------------------------------------------
// A lens maps film positions to rays; reprojection needs the reverse. The forward map is
// baked (chief rays on a film grid), an octahedral direction map gives a first guess of
// the film position, and Newton steps on the forward map refine it to a fraction of a pixel.

TLX_FN float2 octEncode(float3 d)
{
    const float s = fabsf(d.x) + fabsf(d.y) + fabsf(d.z);
    float x = d.x / s, y = d.y / s;
    if (d.z < 0.0f) {
        const float ox = (1.0f - fabsf(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        const float oy = (1.0f - fabsf(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = ox;
        y = oy;
    }
    return make_float2(x * 0.5f + 0.5f, y * 0.5f + 0.5f);
}

// Chief ray at film position uv (0..1), bilinear between the baked vertices; false where
// any of the four vertices has no ray.
TLX_FN bool lensSample(float2 uv, float3& d, float3& o)
{
    const int N = params.lensRes;
    const float fx = fminf(fmaxf(uv.x, 0.0f), 1.0f) * (N - 1), fy = fminf(fmaxf(uv.y, 0.0f), 1.0f) * (N - 1);
    const int i = min(int(fx), N - 2), j = min(int(fy), N - 2);
    const float tx = fx - i, ty = fy - j;
    d = make_float3(0.0f, 0.0f, 0.0f);
    o = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < 4; ++k) {
        const unsigned int idx = (j + (k >> 1)) * N + i + (k & 1);
        const float4 a = params.lensDir[idx];
        if (a.w <= 0.0f)
            return false;
        const float w = ((k & 1) ? tx : 1.0f - tx) * ((k >> 1) ? ty : 1.0f - ty);
        const float4 b = params.lensOrigin[idx];
        d = d + w * make_float3(a.x, a.y, a.z);
        o = o + w * make_float3(b.x, b.y, b.z);
    }
    d = normalize(d);
    return true;
}

// Film position whose chief ray points along d (camera space), from the direction map:
// the texel's own entry or the nearest filled one within two texels.
TLX_FN bool lensGuess(float3 d, float2& uv)
{
    const int M = params.lensInvRes;
    const float2 e = octEncode(d);
    const int cx = min(int(e.x * M), M - 1), cy = min(int(e.y * M), M - 1);
    for (int r = 0; r <= 2; ++r)
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx) {
                if (max(abs(dx), abs(dy)) != r)
                    continue;
                const int x = cx + dx, y = cy + dy;
                if (x < 0 || y < 0 || x >= M || y >= M)
                    continue;
                const float2 v = params.lensInverse[y * M + x];
                if (v.x >= 0.0f) {  // NaN = empty
                    uv = v;
                    return true;
                }
            }
    return false;
}

// OSL camera: the pixel centre's chief ray from the baked lens, in world space. The G-buffer
// uses it when the lens shader killed this frame's sample (at the aperture stop, say), so
// the pixel keeps its surface and history; the sample itself still adds black.
TLX_FN bool lensChiefRay(unsigned int px, unsigned int py, float3& origin, float3& direction)
{
    if (params.camOrtho != 2 || !params.lensDir)
        return false;
    float3 d, o;
    if (!lensSample(make_float2((px + 0.5f) / params.width, (py + 0.5f) / params.height), d, o))
        return false;
    origin = params.camOrigin + o.x * params.camRight + o.y * params.camUp + o.z * params.camForward;
    direction = normalize(d.x * params.camRight + d.y * params.camUp + d.z * params.camForward);
    return true;
}

TLX_FN bool lensPrevious(float3 x, bool isDirection, float2& out)
{
    const float3 R = params.prevCamRight, U = params.prevCamUp, F = params.prevCamForward;
    const float3 rel = isDirection ? x : x - params.prevCamOrigin;
    const float3 xl = make_float3(dot(rel, R) / dot(R, R), dot(rel, U) / dot(U, U), dot(rel, F) / dot(F, F));
    float2 uv;
    if (!lensGuess(normalize(xl), uv))
        return false;
    const float h = 1.0f / float(params.lensRes - 1);
    float3 d, o, du = make_float3(0.0f, 0.0f, 0.0f), dv = du, t = du;
    for (int it = 0; it < 4; ++it) {
        if (!lensSample(uv, d, o))
            return false;
        t = isDirection ? normalize(xl) : normalize(xl - o);
        float3 a, b, c, e, unused;
        const float2 ua = make_float2(fminf(uv.x + h, 1.0f), uv.y), ub = make_float2(fmaxf(uv.x - h, 0.0f), uv.y);
        const float2 va = make_float2(uv.x, fminf(uv.y + h, 1.0f)), vb = make_float2(uv.x, fmaxf(uv.y - h, 0.0f));
        if (!lensSample(ua, a, unused) || !lensSample(ub, b, unused) || !lensSample(va, c, unused)
            || !lensSample(vb, e, unused))
            return false;
        du = (a - b) * (1.0f / (ua.x - ub.x));
        dv = (c - e) * (1.0f / (va.y - vb.y));
        // Least squares in the tangent plane: [du dv] delta = t - d.
        const float3 r = t - d;
        const float a11 = dot(du, du), a12 = dot(du, dv), a22 = dot(dv, dv);
        const float det = a11 * a22 - a12 * a12;
        if (!(fabsf(det) > 1e-20f))
            return false;
        const float b1 = dot(du, r), b2 = dot(dv, r);
        uv.x += (a22 * b1 - a12 * b2) / det;
        uv.y += (a11 * b2 - a12 * b1) / det;
        if (uv.x < -0.01f || uv.y < -0.01f || uv.x > 1.01f || uv.y > 1.01f)
            return false;  // outside the previous frame
        uv.x = fminf(fmaxf(uv.x, 0.0f), 1.0f);
        uv.y = fminf(fmaxf(uv.y, 0.0f), 1.0f);
    }
    if (!lensSample(uv, d, o))
        return false;
    t = isDirection ? normalize(xl) : normalize(xl - o);
    // Converged to within a quarter pixel, or the guess sat on another branch (a seam).
    const float pixel = fmaxf(length(du) / params.width, length(dv) / params.height);
    if (length(t - d) > 0.25f * pixel)
        return false;
    out = make_float2(uv.x * params.width, uv.y * params.height);
    return true;
}

// Where a world point (or, for a miss, a direction) sat on the previous frame's film,
// in pixels. False when there is no previous frame or it was not in front of it.
TLX_FN bool previousPixel(float3 x, bool isDirection, float2& out)
{
    if (!params.prevValid)
        return false;
    if (params.prevCamOrtho == 2)
        return params.lensValid && lensPrevious(x, isDirection, out);
    const float3 R = params.prevCamRight, U = params.prevCamUp, L = params.prevCamLowerLeft;
    float3 film;
    if (params.prevCamOrtho) {
        if (isDirection)
            return false;
        film = x - params.prevCamOrigin - L;
    } else {
        const float3 d = isDirection ? x : x - params.prevCamOrigin;
        const float dz = dot(d, params.prevCamForward);
        if (dz <= 1e-8f)
            return false;
        film = d * (dot(L, params.prevCamForward) / dz) - L;
    }
    out = make_float2(dot(film, R) / dot(R, R) * params.width, dot(film, U) / dot(U, U) * params.height);
    return true;
}

TLX_FN unsigned long long mix64(unsigned long long x)
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Radiance cache cell of a point: size 2^floor(log2(distance * scale)), so cells cover
// about the same number of pixels near and far; split by the dominant normal axis.
TLX_FN unsigned long long cacheKey(float3 p, float3 n)
{
    const float dist = length(p - params.camOrigin);
    const int level = max(-24, min(24, int(floorf(log2f(fmaxf(dist * params.cacheCellScale, 1e-7f))))));
    const float inv = exp2f(-float(level));
    const unsigned long long ix = (unsigned long long)(int(floorf(p.x * inv)) & 0x1fffff);
    const unsigned long long iy = (unsigned long long)(int(floorf(p.y * inv)) & 0x1fffff);
    const unsigned long long iz = (unsigned long long)(int(floorf(p.z * inv)) & 0x1fffff);
    const float ax = fabsf(n.x), ay = fabsf(n.y), az = fabsf(n.z);
    const unsigned int axis = ax > ay && ax > az ? (n.x > 0.0f ? 0u : 1u)
                            : ay > az ? (n.y > 0.0f ? 2u : 3u) : (n.z > 0.0f ? 4u : 5u);
    const unsigned long long key = mix64(ix | (iy << 21) | (iz << 42)) ^ mix64((unsigned long long)((level + 32) * 8 + axis));
    return key | 1ull;  // 0 marks a free entry
}

TLX_FN int cacheSlot(unsigned long long key, bool insert)
{
    const unsigned int start = (unsigned int)(key % tlx::CACHE_SIZE);
    for (unsigned int i = 0; i < tlx::CACHE_PROBES; ++i) {
        const unsigned int slot = (start + i) & (tlx::CACHE_SIZE - 1);
        const unsigned long long k = params.cacheKeys[slot];
        if (k == key)
            return int(slot);
        if (k == 0ull) {
            if (!insert)
                return -1;
            const unsigned long long prev = atomicCAS(params.cacheKeys + slot, 0ull, key);
            if (prev == 0ull || prev == key)
                return int(slot);
        }
    }
    return -1;
}

// Shadow ray to a reservoir's light sample: its transmittance.
TLX_FN float3 restirVisible(float3 p, const Surface& s, const tlx::Reservoir& r)
{
    LightSample ls;
    if (isBlack(restirIntegrand(p, s, r.light, r.u1, r.u2, ls)))
        return make_float3(0.0f, 0.0f, 0.0f);
    const bool below = dot(ls.direction, s.ng) < 0.0f;
    const float3 origin = offsetRay(p, below ? -s.ng : s.ng);
    float3 dir = ls.direction;
    float dist = ls.distance;
    if (ls.distance < 1e15f) {
        const float3 toTarget = p + ls.direction * ls.distance - origin;
        dist = length(toTarget);
        dir = toTarget / dist;
    }
    return traceShadow(origin, dir, dist, nullptr, 0xffffffu, -1, ~0u, r.light);
}

// First pass of a real-time frame, per pixel: the first hit (G-buffer), motion vectors
// for the temporal denoiser, and ReSTIR's initial candidates plus temporal reuse.
extern "C" __global__ void __raygen__restir()
{
    const uint3 li = optixGetLaunchIndex();
    const unsigned int px = li.x, py = li.y, pixel = py * params.width + px;
    const Sampler sampler{params.sampleIndex, mixHash(pixel ^ mixHash(params.seed + 0x9e3779b9u))};
    float3 origin, direction, weight;
    tlx::Reservoir r = emptyReservoir();
    float4 g = make_float4(0.0f, 0.0f, 0.0f, -1.0f), gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float2 flow = make_float2(0.0f, 0.0f);
    const float2 here = make_float2(px + 0.5f, py + 0.5f);
    if (primaryRay(px, py, sampler, origin, direction, weight) || lensChiefRay(px, py, origin, direction)) {
        HitInfo hit;
        hit.hit = 0;
        hit.t = 1e16f;
        traceRadiance(origin, direction, hit, tlx::VISIBLE_CAMERA);
        float2 prev;
        if (previousPixel(hit.hit ? hit.position : direction, !hit.hit, prev))
            flow = make_float2(here.x - prev.x, here.y - prev.y);
        Surface s;
        const bool surface = hit.hit && makeSurface(hit, direction, s, sampler);
        if (surface && s.sharp)
            g.w = -2.0f;
        else if (surface) {
            g = make_float4(hit.position.x, hit.position.y, hit.position.z, hit.t);
            gn = make_float4(s.frame.n.x, s.frame.n.y, s.frame.n.z, 0.0f);
            const unsigned int numSampled = params.numLights + params.numTriangleLights;
            if (params.restir && numSampled > 0) {
                unsigned int rng = rtHash(pixel, 1);
                float pHatSel = 0.0f;
                for (unsigned int i = 0; i < params.restirCandidates; ++i) {
                    const int light = pickLight(nextFloat(rng));
                    const float pick = params.lightPickPdf[light];
                    const float u1 = nextFloat(rng), u2 = nextFloat(rng);
                    LightSample ls;
                    const float pHat = pick > 0.0f ? luminance(restirIntegrand(hit.position, s, light, u1, u2, ls)) : 0.0f;
                    if (reservoirAdd(r, light, u1, u2, pick > 0.0f ? pHat / pick : 0.0f, 1.0f, nextFloat(rng)))
                        pHatSel = pHat;
                }
                const float Mcur = r.M;
                reservoirFinish(r, pHatSel);
                // Visibility reuse: an occluded choice contributes nothing here, so it should
                // not be handed to neighbours or the next frame either.
                if (params.restirVisibility && r.light >= 0 && r.W > 0.0f && isBlack(restirVisible(hit.position, s, r))) {
                    r.W = 0.0f;
                    r.wSum = 0.0f;
                }
                if (params.restirTemporal && params.prevValid && previousPixel(hit.position, false, prev)) {
                    const int qx = int(floorf(prev.x)), qy = int(floorf(prev.y));
                    if (qx >= 0 && qy >= 0 && qx < int(params.width) && qy < int(params.height)) {
                        const unsigned int q = qy * params.width + qx;
                        if (similarSurface(params.prevGbuffer[q], params.prevGnormal[q], hit.position, s.frame.n, hit.t)) {
                            // Start from this frame's candidates as one reservoir, then the history.
                            tlx::Reservoir merged = emptyReservoir();
                            float sel = 0.0f;
                            reservoirMerge(merged, sel, r, Mcur, hit.position, s, nextFloat(rng));
                            reservoirMerge(merged, sel, params.prevReservoirs[q], 20.0f * Mcur, hit.position, s,
                                           nextFloat(rng));
                            reservoirFinish(merged, sel);
                            r = merged;
                        }
                    }
                }
            }
        }
    }
    params.reservoirs[pixel] = r;
    params.gbuffer[pixel] = g;
    params.gnormal[pixel] = gn;
    params.flow[pixel] = flow;
}

// Cycles' sample clamp: a light contribution scaled down to a sum of RGB of at most
// 3 x Clamp Direct (level 0, light leaving the first hit) or 3 x Clamp Indirect (deeper).
// level: the vertex the light was gathered at; -1 for what the camera sees directly.
TLX_FN float3 clampLight(float3 c, int level)
{
    if (params.portsOff & tlx::PORT_CLAMP)
        return c;
    const float limit = level > 0 ? params.clampIndirect : params.clampDirect;
    const float sum = fabsf(c.x) + fabsf(c.y) + fabsf(c.z);
    return limit > 0.0f && sum > limit ? c * (limit / sum) : c;
}

// Whether a light's emission is known before its shader runs (Cycles'
// surface_shader_constant_emission): lamps, and emissive triangles with a single Emission
// closure of constant colour and strength. Principled emission, textures and the
// environment map are not.
TLX_FN bool constantLightShader(int pick)
{
    if (pick < int(params.numLights))
        return params.lights[pick].type != tlx::LIGHT_ENVIRONMENT;
    const Material& m = materialFor(params.triangleLights[pick - params.numLights].material);
    return m.numClosures <= 1 && m.closure == tlx::CLOSURE_EMISSION && m.emissionColorReg < 0
        && m.emissionStrengthReg < 0 && m.weightReg < 0 && m.emissionTex < 0;
}

// Cycles' light threshold (light_sample_terminate): a light sample is kept with probability
// max(contribution) / threshold, its MIS weight included, and weighted up by its inverse
// (unbiased). A shader that is not constant is judged on max(Le) times the average of the
// BSDF part, as Cycles does once the emission is known (shade_light.h). f: BSDF times
// cosine (or phase), e: Le / pdf of the light sample with pick and MIS weight. Returns the
// survival probability, 0 when the sample is dropped.
TLX_FN float lightSurvival(float3 f, float3 e, int pick, float rnd)
{
    if (params.lightThreshold <= 0.0f)
        return 1.0f;
    const float worth = constantLightShader(pick) ? maxComponent(f * e)
                                                  : maxComponent(e) * ((f.x + f.y + f.z) * (1.0f / 3.0f));
    const float p = worth / params.lightThreshold;
    return p >= 1.0f ? 1.0f : (rnd < p ? p : 0.0f);
}

// Random number for Russian roulette at a surface (depth, and transparent surfaces passed).
TLX_FN float pathRouletteRandom(const Sampler& sampler, unsigned int depth, unsigned int transparent)
{
    const unsigned int h = mixHash(sampler.seed ^ mixHash(sampler.index * 0x2c1b3c6du + depth * 0x297a2d39u
                                                         + transparent * 0x7feb352du + 0x6b43a9b5u));
    return (h >> 8) * (1.0f / 16777216.0f);
}

// Random number for the light threshold roulette at a path vertex.
TLX_FN float lightRouletteRandom(const Sampler& sampler, unsigned int depth)
{
    const unsigned int h = mixHash(sampler.seed ^ mixHash(sampler.index * 0x68e31da4u + depth * 0xb5297a4du
                                                         + 0x1b56c4e9u));
    return (h >> 8) * (1.0f / 16777216.0f);
}

// One path through pixel (px, py), added to the accumulation buffers.
// --- Subsurface scattering: Cycles' random walk (integrator/subsurface_random_walk.h and
// subsurface.h, Apache-2.0, Blender Foundation), on one instance's surface. -------------

TLX_FN float sssExpPoly(float g, const float* c)
{
    float s = 0.0f, gp = 1.0f;
    for (int i = 0; i < 8; ++i, gp *= g)
        s += c[i] * gp;
    return s;
}

// Per channel (skin with anisotropy >= 0): albedo and mean free path to (sigma_t, alpha).
TLX_FN void sssRemap(float albedo, float d, float g, float& sigmaT, float& alpha)
{
    const float cA[8] = {1.8260523782f, -1.28451056436f, -1.79904629312f, 9.19393289202f, -22.8215585862f,
                         32.0234874259f, -23.6264803333f, 7.21067002658f};
    const float cB[8] = {31.1491581433f * 0.0f, 31.1491581433f, -201.847017512f, 841.576016723f, -2018.09288505f,
                         2731.71560286f, -1935.41424244f, 559.009054474f};
    const float cC[8] = {1.09686102424f, -0.394704063468f, 1.05258115941f, -8.83963712726f, 28.8643230661f,
                         -46.8802913581f, 38.5402837518f, -12.7181042538f};
    const float cD[8] = {0.496310210422f, 0.360146581622f, -2.15139309747f, 17.8896899217f, -55.2984010333f,
                         82.065982243f, -58.5106008578f, 15.8478295021f};
    const float cE[8] = {0.0f, 76.7316253952f, -594.356773233f, 2448.8834203f, -5576.68528998f, 7116.60171912f,
                         -4763.54467887f, 1303.5318055f};
    const float cF[8] = {2.40602999408f, -2.51814844609f, 9.18494908356f, -79.2191708682f, 259.082868209f,
                         -403.613804597f, 302.85712436f, -87.4370473567f};
    const float A = sssExpPoly(g, cA);
    const float Bv = 4.98511194385f + 0.127355959438f * expf(sssExpPoly(g, cB));
    const float C = sssExpPoly(g, cC);
    const float Dv = sssExpPoly(g, cD);
    const float E = 4.23190299701f + 0.00310603949088f * expf(sssExpPoly(g, cE));
    const float F = sssExpPoly(g, cF);
    const float blend = powf(albedo, 0.25f);
    alpha = (1.0f - blend) * A * powf(atanf(Bv * albedo), C) + blend * Dv * powf(atanf(E * albedo), F);
    alpha = fminf(fmaxf(alpha, 0.0f), 0.999999f);
    sigmaT = (1.0f / fmaxf(d, 1e-16f)) / (1.0f - g);
}

TLX_FN float sssGet(float3 v, int c) { return c == 0 ? v.x : c == 1 ? v.y : v.z; }

TLX_FN float phaseHG(float cosT, float g)
{
    if (fabsf(g) < 1e-3f)
        return 0.25f * TLX_INV_PI;
    const float fac = 1.0f + g * (g - 2.0f * cosT);
    return (1.0f - g * g) / (4.0f * TLX_PI * fac * sqrtf(fmaxf(fac, 0.0f)));
}

TLX_FN float3 dirFromCos(float3 axis, float cosT, float u)
{
    const float a = fabsf(axis.x) > 0.9f ? 0.0f : 1.0f;
    const float3 t = normalize(cross(make_float3(a, 1.0f - a, 0.0f), axis)), bt = cross(axis, t);
    const float sinT = sqrtf(fmaxf(1.0f - cosT * cosT, 0.0f)), phi = 2.0f * TLX_PI * u;
    return t * (sinT * cosf(phi)) + bt * (sinT * sinf(phi)) + axis * cosT;
}

// Henyey-Greenstein direction around the propagation direction d; its pdf is phaseHG.
TLX_FN float3 sampleHG(float3 d, float g, float u1, float u2)
{
    float cosT = 1.0f - 2.0f * u1;
    if (fabsf(g) >= 1e-3f) {
        const float k = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cosT = (1.0f + g * g - k * k) / (2.0f * g);
    }
    return dirFromCos(d, fminf(fmaxf(cosT, -1.0f), 1.0f), u2);
}

TLX_FN float3 expNeg(float3 x) { return make_float3(expf(-x.x), expf(-x.y), expf(-x.z)); }

// Integral of exp(-s t) over [0, d].
TLX_FN float expIntegral(float s, float d)
{
    const float x = s * d;
    return x < 1e-4f ? d * (1.0f - 0.5f * x) : (1.0f - expf(-x)) / s;
}

// Distance sampling in a homogeneous medium: a channel picked in proportion to the path
// throughput (P), then t ~ sigma_t[c] exp(-sigma_t[c] t). The pdf of t is
// dot(P, sigma_t * T(t)); the probability of no event before d is dot(P, T(d)).
TLX_FN float3 channelPick(float3 throughput)
{
    const float s = throughput.x + throughput.y + throughput.z;
    return s > 0.0f ? throughput / s : make_float3(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
}

TLX_FN float sampleDistance(float3 st, float3 P, float u1, float u2)
{
    const float s = u2 < P.x ? st.x : u2 < P.x + P.y ? st.y : st.z;
    return s > 0.0f ? -logf(fmaxf(1.0f - u1, 1e-30f)) / s : 1e30f;
}

// The weight that carries a path from a segment's start to t without an event there:
// T(t) / dot(P, T(t)) when the medium scatters (distance sampling), else T(t).
// Equiangular sampling (Kulla and Fajardo 2012) of the ray o + t d, t in [a, b], toward a
// point, spot or area light's centre: t = delta + D tan(theta), theta uniform between the
// angles of a and b. False for other lights.
TLX_FN bool equiangularSetup(const tlx::Light& L, float3 o, float3 d, float a, float b,
                             float& delta, float& D, float& thA, float& thB)
{
    if (L.type != tlx::LIGHT_POINT && L.type != tlx::LIGHT_SPOT && L.type != tlx::LIGHT_AREA_RECT
        && L.type != tlx::LIGHT_AREA_DISK)
        return false;
    delta = dot(L.position - o, d);
    D = fmaxf(length(L.position - (o + d * delta)), 1e-6f);
    thA = atan2f(a - delta, D);
    thB = atan2f(fminf(b, 1e15f) - delta, D);
    return thB > thA;
}

TLX_FN float equiangularPdf(float t, float delta, float D, float thA, float thB)
{
    const float x = t - delta;
    return D / ((thB - thA) * (D * D + x * x));
}

TLX_FN float3 passWeight(const tlx::Volume& V, float3 P, float t)
{
    const float3 st = V.sigmaS + V.sigmaA;
    if (t >= 1e29f)
        return isBlack(st) ? make_float3(1.0f, 1.0f, 1.0f) : make_float3(0.0f, 0.0f, 0.0f);
    const float3 T = expNeg(st * t);
    if (maxComponent(V.sigmaS) <= 0.0f)
        return T;
    const float pns = dot(P, T);
    return pns > 0.0f ? T / pns : make_float3(0.0f, 0.0f, 0.0f);
}

// Nearest hit of instance inst along the ray within tmax (Cycles' scene_intersect_local):
// other objects are passed through.
TLX_CALL bool traceLocal(float3 origin, float3 dir, float tmax, unsigned int inst, HitInfo& h)
{
    float travelled = 0.0f;
    for (int k = 0; k < 8; ++k) {
        h.hit = 0;
        h.t = 1e16f;
        traceRadiance(origin, dir, h, 0xffu);
        if (!h.hit || travelled + h.t > tmax)
            return false;
        if (h.instance == inst) {
            h.t += travelled;
            return true;
        }
        travelled += h.t;
        origin = offsetRay(h.position, dot(dir, h.geometricNormal) > 0.0f ? h.geometricNormal : -h.geometricNormal);
    }
    return false;
}

TLX_CALL bool occludedLocal(float3 origin, float3 dir, float tmax, unsigned int inst)
{
    HitInfo h;
    return traceLocal(origin, dir, tmax, inst, h);
}

// One random walk from P in direction D below a surface of normal N (outward). On success
// exit holds the surface where the walk left, D its direction and thr the walk's weight.
TLX_CALL bool randomWalk(float3 P, float3 D, float3 N, unsigned int inst, float3 albedo, float3 radius, float g,
                       int method, unsigned int& rng, float3& thr, HitInfo& exit, float3& outD)
{
    // Coefficients (subsurface_random_walk_coefficients).
    bool vanDeHulst = true;
    if (method == tlx::SSS_RANDOM_WALK_SKIN) {
        g = fminf(fmaxf(g, -0.99f), 0.9f);
        vanDeHulst = g < 0.0f;
    } else {
        g = fminf(fmaxf(g, -0.99f), 0.99f);
    }
    float st[3], al[3];
    for (int c = 0; c < 3; ++c) {
        const float a = sssGet(albedo, c), r = sssGet(radius, c);
        if (vanDeHulst) {
            const float s = 4.20863f * a - sqrtf(9.59217f + 41.6808f * a + 17.7126f * a * a) + 4.09712f;
            const float s2 = s * s;
            al[c] = fminf(fmaxf((1.0f - s2) / (1.0f - g * s2), 0.0f), 0.999999f);
            if (!(fabsf(1.0f - g * s2) > 0.0f))
                al[c] = 0.0f;
            st[c] = 1.0f / fmaxf(r, 1e-16f);
        } else {
            sssRemap(a, r, g, st[c], al[c]);
        }
    }
    // The closure weight holds the albedo, which scattering adds again: divide it out.
    float tp[3] = {thr.x, thr.y, thr.z};
    for (int c = 0; c < 3; ++c) {
        const float a = sssGet(albedo, c);
        tp[c] = a != 0.0f ? tp[c] / a : 0.0f;
    }
    for (int c = 0; c < 3; ++c)
        if (al[c] < 0.2f) {
            tp[c] *= al[c] / 0.2f;
            al[c] = 0.2f;
        }
    float ss[3];
    for (int c = 0; c < 3; ++c)
        ss[c] = st[c] * al[c];
    const float alMax = fmaxf(al[0], fmaxf(al[1], al[2]));
    const float diffLen = 1.0f / sqrtf(1.0f - powf(alMax, 2.44294f - 0.0215813f * alMax + 0.578637f / alMax));
    if (diffLen == 1.0f)
        return false;
    const float phaseLog = logf((diffLen + 1.0f) / (diffLen - 1.0f));
    bool hit = false, opposite = false;
    float oppositeDist = 0.0f;
    const float guidedOrg = 1.0f - fmaxf(0.5f, powf(fabsf(g), 0.125f));
    float ssStar[3], stStar[3];
    for (int c = 0; c < 3; ++c) {
        ssStar[c] = ss[c] * (1.0f - g);
        stStar[c] = st[c] - ss[c] + ssStar[c];
    }
    const float3 P0 = P;
    float3 rayP = P, rayD = D;
    for (int bounce = 0; bounce < 256; ++bounce) {
        float an = g, guided = guidedOrg, sT[3], sS[3];
        for (int c = 0; c < 3; ++c) {
            sT[c] = bounce <= 9 ? st[c] : stStar[c];
            sS[c] = bounce <= 9 ? ss[c] : ssStar[c];
        }
        if (bounce > 9) {
            an = 0.0f;
            guided = 0.75f;
        }
        // Channel pick by throughput * albedo.
        float w[3], wsum = 0.0f;
        for (int c = 0; c < 3; ++c) {
            w[c] = fabsf(tp[c] * al[c]);
            wsum += w[c];
        }
        float cp[3];
        for (int c = 0; c < 3; ++c)
            cp[c] = (1.0f - wsum) < 1.0f ? w[c] / wsum : 1.0f / 3.0f;
        const float uc = nextFloat(rng);
        const int channel = uc < cp[0] ? 0 : uc < cp[0] + cp[1] ? 1 : 2;
        float sampleSt = sT[channel];
        const float randt = nextFloat(rng);
        float backFrac = 0.0f, fwdPdf = 0.0f, fwdStretch = 1.0f, backPdf = 0.0f, backStretch = 1.0f;
        bool isGuided = false;
        if (bounce > 0) {
            isGuided = nextFloat(rng) < guided;
            bool guideBack = false;
            if (opposite) {
                const float x = fminf(fmaxf(dot(rayP - P0, -N), 0.0f), oppositeDist);
                backFrac = 1.0f / (1.0f + expf((oppositeDist - 2.0f * x) / diffLen));
                guideBack = nextFloat(rng) < backFrac;
            }
            const float r0 = nextFloat(rng), r1 = nextFloat(rng);
            float cosT, hgPdf;
            if (isGuided) {
                cosT = diffLen - (diffLen + 1.0f) * expf(-r0 * phaseLog);
                if (guideBack)
                    cosT = -cosT;
                const float3 nd = dirFromCos(N, cosT, r1);
                hgPdf = phaseHG(dot(rayD, nd), an);
                rayD = nd;
            } else {
                float c = 1.0f - 2.0f * r0;
                if (fabsf(an) >= 1e-3f) {
                    const float k = (1.0f - an * an) / (1.0f - an * c);
                    c = (1.0f + an * an - k * k) / (2.0f * an);
                }
                hgPdf = phaseHG(c, an);
                rayD = dirFromCos(rayD, c, r1);
                cosT = dot(rayD, N);
            }
            fwdPdf = 0.5f * TLX_INV_PI / ((diffLen - cosT) * phaseLog) / hgPdf;
            backPdf = 0.5f * TLX_INV_PI / ((diffLen + cosT) * phaseLog) / hgPdf;
            fwdStretch = 1.0f - cosT / diffLen;
            backStretch = 1.0f + cosT / diffLen;
            if (isGuided)
                sampleSt *= guideBack ? backStretch : fwdStretch;
        }
        float t = -logf(1.0f - randt) / sampleSt;
        const float minSt = fminf(sT[0], fminf(sT[1], sT[2]));
        const float tmax = bounce == 0 ? fmaxf(t, 10.0f / minSt) : t;
        HitInfo h;
        const bool found = traceLocal(rayP, rayD, tmax, inst, h);
        float tHit = found ? h.t : tmax;
        hit = found;
        if (bounce == 0) {
            if (found) {
                opposite = true;
                oppositeDist = dot(rayP + rayD * tHit - P0, -N);
            }
            hit = found && tHit < t;
        }
        if (hit) {
            t = tHit;
            exit = h;
        }
        rayP = rayP + rayD * t;
        // pdf and transmittance per channel; guided mixture past the first bounce.
        float pdfSum = 0.0f;
        float tr[3];
        for (int c = 0; c < 3; ++c) {
            tr[c] = expf(-sT[c] * t);
            float pc = hit ? tr[c] : sT[c] * tr[c];
            if (bounce > 0) {
                const float tf = expf(-fwdStretch * sT[c] * t);
                float gp = (hit ? tf : fwdStretch * sT[c] * tf) * fwdPdf;
                if (opposite) {
                    const float tb = expf(-backStretch * sT[c] * t);
                    const float bp = (hit ? tb : backStretch * sT[c] * tb) * backPdf;
                    gp = gp * (1.0f - backFrac) + bp * backFrac;
                }
                pc = pc * (1.0f - guided) + gp * guided;
            }
            pdfSum += cp[c] * pc;
        }
        for (int c = 0; c < 3; ++c)
            tp[c] *= (hit ? tr[c] : sS[c] * tr[c]) / pdfSum;
        if (hit)
            break;
        if (fmaxf(tp[0], fmaxf(tp[1], tp[2])) < 1e-6f)
            break;
    }
    if (!hit)
        return false;
    thr = make_float3(tp[0], tp[1], tp[2]);
    outD = rayD;
    return thr.x == thr.x && thr.y == thr.y && thr.z == thr.z;
}

// The direction into the surface (subsurface_entry_bounce): refraction through GGX of
// alpha at ior, or for skin half the time a cosine direction and otherwise alpha 1.
TLX_CALL bool sssEntry(float3 N, float3 wi, float alpha, float ior, int method, float u1, float u2, float3& D)
{
    float ua = u1;
    if (method == tlx::SSS_RANDOM_WALK_SKIN) {
        if (ua < 0.5f) {
            ua *= 2.0f;
            D = dirFromCos(-N, sqrtf(fmaxf(1.0f - ua, 0.0f)), u2);  // cosine around -N
            return true;
        }
        ua = 2.0f * (ua - 0.5f);
        alpha = 1.0f;
    }
    const float cosNI = dot(N, wi);
    if (cosNI <= 0.0f)
        return false;
    const float a = fabsf(N.x) > 0.9f ? 0.0f : 1.0f;
    const float3 X = normalize(cross(make_float3(a, 1.0f - a, 0.0f), N)), Y = cross(N, X);
    const float3 lI = make_float3(dot(X, wi), dot(Y, wi), cosNI);
    const float3 lH = sampleVNDF(lI, alpha, ua, u2);
    const float3 H = X * lH.x + Y * lH.y + N * lH.z;
    const float neta = 1.0f / fminf(fmaxf(ior, 1.01f), 3.8f);
    const float cosHI = dot(H, wi);
    const float arg = 1.0f - neta * neta * (1.0f - cosHI * cosHI);
    const float dnp = fmaxf(sqrtf(fmaxf(arg, 0.0f)), 1e-7f);
    D = wi * -neta + H * (neta * cosHI - dnp);
    return true;
}

// Skin radius adjustment (bssrdf_setup_radius, RANDOM_WALK_SKIN).
TLX_CALL float3 sssRadius(const ShadingParams& sp, float3 albedo)
{
    float3 r = sp.sssRadius;
    if (sp.sssMethod == tlx::SSS_BURLEY)
        return r * (0.25f * TLX_INV_PI);
    if (sp.sssMethod != tlx::SSS_RANDOM_WALK_SKIN)
        return r;
    const float ior = fminf(fmaxf(sp.sssIor, 1.01f), 3.8f), ie = 1.0f / ior;
    const float fdr = ie * (-1.440f * ie + 0.710f) + 0.668f + 0.0636f * ior;
    const float fta = (4.0f / 3.0f) * (1.0f + fdr) / (1.0f - fdr);
    float out[3];
    for (int c = 0; c < 3; ++c) {
        const float rd = sssGet(albedo, c);
        float ap;
        if (rd < 1e-4f) {
            ap = 0.0f;
        } else if (rd >= 0.995f) {
            ap = 0.999999f;
        } else {
            float x0 = 0.0f, x1 = 1.0f, xm = 0.5f;
            for (int i = 0; i < 12; ++i) {
                xm = 0.5f * (x0 + x1);
                const float s = sqrtf(3.0f * (1.0f - xm));
                const float f = 0.5f * xm * (1.0f + expf(-fta * s)) * expf(-s);
                if (f < rd)
                    x0 = xm;
                else
                    x1 = xm;
            }
            ap = xm;
        }
        out[c] = sssGet(r, c) * sqrtf(3.0f * (1.0f - ap));
    }
    return make_float3(out[0], out[1], out[2]);
}

// --- Christensen-Burley by disk sampling (closure/bssrdf.h, integrator/subsurface_disk.h). ---

TLX_FN float burleyEval(float d, float r)
{
    if (r >= 16.0f * d)
        return 0.0f;
    const float e3 = expf(-r / (3.0f * d));
    return (e3 * e3 * e3 + e3) / (4.0f * d);
}

TLX_FN float burleyPdf(float d, float r)
{
    return r == 0.0f ? 0.0f : burleyEval(d, r) * (1.0f / 0.9963790093708328f);
}

// The disk radius and half height for a random number, over one of the channels.
TLX_FN bool burleySample(float3 radius, float xi, float& r, float& h)
{
    int channels = 0;
    for (int c = 0; c < 3; ++c)
        channels += sssGet(radius, c) > 0.0f;
    if (!channels)
        return false;
    xi *= float(channels);
    float d = 0.0f;
    for (int c = 0, seen = 0; c < 3; ++c) {
        if (sssGet(radius, c) <= 0.0f)
            continue;
        if (xi < float(seen + 1) || seen + 1 == channels) {
            xi -= float(seen);
            d = sssGet(radius, c);
            break;
        }
        ++seen;
    }
    xi = fminf(xi, 1.0f) * 0.9963790093708328f;
    float x = xi <= 0.9f ? expf(xi * xi * 2.4f) - 1.0f : 15.0f;
    for (int i = 0; i < 10; ++i) {
        const float e3 = expf(-x / 3.0f), e = e3 * e3 * e3;
        const float f = 1.0f - 0.25f * e - 0.75f * e3 - xi, df = 0.25f * e + 0.25f * e3;
        if (fabsf(f) < 1e-6f || df == 0.0f)
            break;
        x = fmaxf(x - f / df, 0.0f);
    }
    r = x * d;
    const float rm = 16.0f * d;
    h = sqrtf(fmaxf(rm * rm - r * r, 0.0f));
    return true;
}

// One scatter from P on instance inst, Ng facing the viewer: a ray down one of three axes
// through a point of the disk, up to 4 of its hits on the object (a random subset), one of
// them resampled by weight. uAxis picks the axis and the angle, uRes the hit.
TLX_CALL bool subsurfaceDisk(float3 P, float3 Ng, unsigned int inst, bool frontFacing, float3 radius, float uR, float uAxis,
                             float uRes, unsigned int rng, float3& thr, HitInfo& exit, float3& outD)
{
    float3 N = Ng, T, B;
    makeBasis(N, T, B);
    float pickN = 0.5f, pickT = 0.25f, pickB = 0.25f;
    if (uAxis < 0.5f) {
        uAxis *= 2.0f;
    } else if (uAxis < 0.75f) {
        const float3 t = N;
        N = T;
        T = t;
        pickN = 0.25f;
        pickT = 0.5f;
        uAxis = (uAxis - 0.5f) * 4.0f;
    } else {
        const float3 t = N;
        N = B;
        B = t;
        pickN = 0.25f;
        pickB = 0.5f;
        uAxis = (uAxis - 0.75f) * 4.0f;
    }
    float diskR, h;
    if (!burleySample(radius, uR, diskR, h) || !(h > 0.0f))
        return false;
    const float phi = 2.0f * TLX_PI * uAxis;
    const float3 rayP = P + N * h + (T * cosf(phi) + B * sinf(phi)) * diskR;
    const float3 rayD = -N;
    const float tmax = 2.0f * h;

    HitInfo hits[4];
    int total = 0;
    float travelled = 0.0f;
    float3 origin = rayP;
    for (int k = 0; k < 32; ++k) {  // nearest first (the BVH's own order in Cycles)
        HitInfo c;
        if (!traceLocal(origin, rayD, tmax - travelled, inst, c))
            break;
        travelled += c.t;
        c.t = travelled;
        ++total;
        int slot = total - 1;
        if (total > 4) {
            rng = mixHash(rng + 0x68bc21ebu);
            slot = int(rng % (unsigned int)(total));
        }
        if (slot < 4)
            hits[slot] = c;
        origin = offsetRay(c.position, dot(rayD, c.geometricNormal) > 0.0f ? c.geometricNormal : -c.geometricNormal);
    }
    const int count = total < 4 ? total : 4;
    if (!count)
        return false;
    // In the order along the ray, so that the resampling is independent of the search.
    for (int a = 1; a < count; ++a)
        for (int b = a; b > 0 && hits[b].t < hits[b - 1].t; --b) {
            const HitInfo t = hits[b];
            hits[b] = hits[b - 1];
            hits[b - 1] = t;
        }
    float pdf = 0.0f;
    int channels = 0;
    for (int c = 0; c < 3; ++c)
        if (sssGet(radius, c) > 0.0f) {
            pdf += burleyPdf(sssGet(radius, c), diskR);
            ++channels;
        }
    pdf /= float(channels);
    if (!(pdf > 0.0f))
        return false;
    float3 weights[4];
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float3 n = hits[i].geometricNormal;
        const float pN = pickN * fabsf(dot(N, n)), pT = pickT * fabsf(dot(T, n)), pB = pickB * fabsf(dot(B, n));
        float w = pN / (pN * pN + pT * pT + pB * pB);
        if (total > 4)
            w *= float(total) / 4.0f;
        const float r = length(hits[i].position - P);
        weights[i] = make_float3(burleyPdf(radius.x, r), burleyPdf(radius.y, r), burleyPdf(radius.z, r)) * (w / pdf);
        sum += (weights[i].x + weights[i].y + weights[i].z) / 3.0f;
    }
    if (!(sum > 0.0f))
        return false;
    const float pick = uRes * sum;
    float partial = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float s = (weights[i].x + weights[i].y + weights[i].z) / 3.0f;
        if (pick < partial + s || i == count - 1) {
            if (!(s > 0.0f))
                return false;
            thr = thr * weights[i] * (sum / s);
            exit = hits[i];
            outD = frontFacing ? hits[i].geometricNormal : -hits[i].geometricNormal;
            return thr.x == thr.x && thr.y == thr.y && thr.z == thr.z;
        }
        partial += s;
    }
    return false;
}

// Subsurface lobe picked at a vertex: entry direction, random walk or disk, exit (sssHit, outD).
TLX_CALL bool subsurfaceBounce(const ShadingParams& sp, const HitInfo& hit, float3 ns, float3 nsDiffuse, float3 ng,
                               float3 wo, float u1, float u2, float uRes, unsigned int rng, float3& thr, HitInfo& exit, float3& outD)
{
    if (sp.sssMethod == tlx::SSS_BURLEY)
        return subsurfaceDisk(hit.position, ng, hit.instance, hit.frontFacing != 0, sssRadius(sp, clamp01(sp.baseColor)),
                              u1, u2, uRes, rng, thr, exit, outD);
    float3 D;
    if (!sssEntry(ns, wo, sp.roughness * sp.roughness, sp.sssMethod == tlx::SSS_RANDOM_WALK_SKIN ? sp.sssIor : sp.ior,
                  sp.sssMethod, u1, u2, D) || dot(ng, D) >= 0.0f)
        return false;
    const float3 alb = clamp01(sp.baseColor);
    return randomWalk(offsetRay(hit.position, -ng), D, nsDiffuse, hit.instance, alb, sssRadius(sp, alb),
                      sp.sssAnisotropy, sp.sssMethod, rng, thr, exit, outD);
}

// --- Painted strokes (NPR-2): mNPR's stretched 3D Voronoi cells (mnpr::stroke::find_cell,
// so Mirage and mNPR place the same strokes). --------------------

// Smooth 2D value noise in [0, 1] (screen-space brush noise of AUX_BRUSH).
TLX_FN float valueNoise2(float2 p)
{
    const float fx = floorf(p.x), fy = floorf(p.y);
    const float tx = p.x - fx, ty = p.y - fy;
    const float sx = tx * tx * (3.0f - 2.0f * tx), sy = ty * ty * (3.0f - 2.0f * ty);
    auto h = [](int x, int y) {
        unsigned int v = unsigned(x) * 0x8da6b343u ^ unsigned(y) * 0xd8163841u;
        v ^= v >> 15;
        v *= 0x2c1b3c6du;
        v ^= v >> 12;
        return float(v & 0xffffffu) * (1.0f / 16777215.0f);
    };
    const int ix = int(fx), iy = int(fy);
    const float a = h(ix, iy) + (h(ix + 1, iy) - h(ix, iy)) * sx;
    const float b = h(ix, iy + 1) + (h(ix + 1, iy + 1) - h(ix, iy + 1)) * sx;
    return a + (b - a) * sy;
}

TLX_FN float3 strokePcg3(float3 v)
{
    unsigned int x = __float_as_uint(v.x), y = __float_as_uint(v.y), z = __float_as_uint(v.z);
    x = x * 1664525u + 1013904223u;
    y = y * 1664525u + 1013904223u;
    z = z * 1664525u + 1013904223u;
    x += y * z;
    y += z * x;
    z += x * y;
    x ^= x >> 16u;
    y ^= y >> 16u;
    z ^= z >> 16u;
    x += y * z;
    y += z * x;
    z += x * y;
    const float r = 1.0f / 4294967296.0f;  // mNPR's pcg_rcp, 1 / float(0xffffffff)
    return make_float3(__uint2float_rn(x) * r, __uint2float_rn(y) * r, __uint2float_rn(z) * r);
}

// Tangent shape: a unit direction turned into the plane of the unit normal n (n = 0 for
// mNPR's shape); a direction along the normal stays as it is (strokes.py _in_plane).
TLX_FN float3 strokeInPlane(float3 d, float3 n)
{
    const float3 t = d - n * dot(d, n);
    const float tt = dot(t, t);
    return tt > 1e-6f ? t * (1.0f / sqrtf(tt)) : d;
}

TLX_FN void strokeTry(float3 q, int cx, int cy, int cz, float inv2, float& best, int4& id, float3 n)
{
    const float3 c = make_float3(float(cx), float(cy), float(cz));
    const float3 f = c + strokePcg3(c);
    const float3 v = q - f;
    const float3 d = strokeInPlane(normalize(strokePcg3(c + make_float3(17.31f, 17.31f, 17.31f)) * 2.0f
                                             - make_float3(1.0f, 1.0f, 1.0f) + make_float3(0.0f, 0.0f, 1e-4f)), n);
    const float along = dot(v, d);
    const float3 perp = v - d * along;
    const float dist = __fadd_rn(__fmul_rn(__fmul_rn(along, along), inv2), dot(perp, perp));
    if (dist < best) {
        best = dist;
        id = make_int4(cx, cy, cz, 0);
    }
}

// mNPR's search covers the 27 cells around q, which cuts strokes longer than about 1.5
// cells (its known weakness). Mirage goes on shell by shell while a farther cell could
// still win: the stretched distance is at least |v|^2 / stretch^2, and |v| at least q's
// distance to the cell. Where the 27 cells hold the winner the result is mNPR's.
TLX_FN int4 strokeCell(float3 q, float stretch, float3 n)
{
    const int bx = int(floorf(q.x)), by = int(floorf(q.y)), bz = int(floorf(q.z));
    float best = 1e30f;
    int4 id = make_int4(bx, by, bz, 0);
    const float inv2 = 1.0f / (stretch * stretch);
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x)
                strokeTry(q, bx + x, by + y, bz + z, inv2, best, id, n);
    const int R = min(int(ceilf(stretch * 1.7320508f)) + 1, 8);
    for (int m = 2; m <= R && float((m - 1) * (m - 1)) * inv2 < best; ++m)
        for (int z = -m; z <= m; ++z)
            for (int y = -m; y <= m; ++y)
                for (int x = -m; x <= m; ++x) {
                    if (max(abs(x), max(abs(y), abs(z))) != m)
                        continue;
                    const float ex = fmaxf(fmaxf(float(bx + x) - q.x, q.x - float(bx + x + 1)), 0.0f);
                    const float ey = fmaxf(fmaxf(float(by + y) - q.y, q.y - float(by + y + 1)), 0.0f);
                    const float ez = fmaxf(fmaxf(float(bz + z) - q.z, q.z - float(bz + z + 1)), 0.0f);
                    if ((ex * ex + ey * ey + ez * ez) * inv2 >= best)
                        continue;
                    strokeTry(q, bx + x, by + y, bz + z, inv2, best, id, n);
                }
    return id;
}

constexpr int STROKE_EMPTY = -2147483647 - 1;  // key.w of an empty table slot

TLX_FN unsigned int strokeHash(int x, int y, int z, int w)
{
    unsigned int h = unsigned(x) * 73856093u ^ unsigned(y) * 19349663u ^ unsigned(z) * 83492791u
                   ^ unsigned(w) * 2654435761u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    return h ^ (h >> 15);
}

// The stroke at a hit: its cell (w = instance or -1) and whether the table holds its normal.
TLX_FN bool strokeAt(const HitInfo& hit, int4& cell, float3& normal)
{
    const float3 p = params.strokeAnchor ? hit.restPos : hit.position;
    float3 n = make_float3(0.0f, 0.0f, 0.0f);
    if (params.strokeShape && params.strokeAnchor && dot(hit.restPlane, hit.restPlane) > 0.0f) {
        n = hit.restPlane;  // deforming: the plane at rest, where the strokes were placed
    } else if (params.strokeShape && hit.area > 0.0f) {  // the triangle's plane, in the anchor's space (as the export's)
        float3 e1 = hit.triangle[1] - hit.triangle[0], e2 = hit.triangle[2] - hit.triangle[0];
        if (params.strokeAnchor) {
            const float3* w = hit.worldToObject;
            e1 = make_float3(dot(w[0], e1), dot(w[1], e1), dot(w[2], e1));
            e2 = make_float3(dot(w[0], e2), dot(w[1], e2), dot(w[2], e2));
        }
        const float3 c = cross(e1, e2);
        const float cc = dot(c, c);
        if (cc > 0.0f)
            n = c * (1.0f / sqrtf(cc));
    }
    cell = strokeCell(p * params.strokeInvSize, params.strokeStretch, n);
    cell.w = params.strokeAnchor ? int(hit.mesh) : -1;
    unsigned int s = strokeHash(cell.x, cell.y, cell.z, cell.w) & params.strokeMask;
    for (unsigned int k = 0; k <= params.strokeMask; ++k) {
        const int4 key = params.strokeKeys[s];
        if (key.w == STROKE_EMPTY)
            return false;
        if (key.x == cell.x && key.y == cell.y && key.z == cell.z && key.w == cell.w) {
            const float4 n = params.strokeNormals[s];
            if (n.x * n.x + n.y * n.y + n.z * n.z < 1e-20f)
                return false;
            normal = normalize(make_float3(n.x, n.y, n.z));
            if (params.strokeAnchor) {  // object-space sums back to world
                const float3* w = hit.worldToObject;
                normal = normalize(w[0] * normal.x + w[1] * normal.y + w[2] * normal.z);
            }
            return true;
        }
        s = (s + 1) & params.strokeMask;
    }
    return false;
}

// The medium a camera ray starts in (Cycles' volume stack initialisation): boundaries along
// the ray, nearest first; a medium left before it was entered contains the origin.
TLX_FN int cameraMedium(float3 origin, float3 direction, unsigned int& instance)
{
    ShadowCrossings xs;
    xs.n = 0;
    unsigned int c0, c1;
    packPointer(&xs, c0, c1);
    unsigned int state = 4u, tr = 0u, tg = 0u, tb = 0u, a0 = 0u, a1 = 0u, a2 = 0u, s0 = 0u, s1 = 0u, s2 = 0u;
    optixTrace(params.handle, origin, direction, 0.0f, 1e16f, rayTime(), OptixVisibilityMask(0xff),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 1, state, tr, tg, tb, a0, a1, a2, s0, s1, s2, c0, c1);
    const int n = min(xs.n, 16);
    int entered[16];
    int numEntered = 0;
    for (int k = 0; k < n; ++k) {
        int best = -1;  // nearest crossing not yet visited (n is small)
        for (int i = 0; i < n; ++i)
            if (xs.volume[i] >= 0 && (best < 0 || xs.t[i] < xs.t[best]))
                best = i;
        const int v = xs.volume[best];
        xs.volume[best] = -1;
        bool wasEntered = false;
        for (int i = 0; i < numEntered; ++i)
            wasEntered |= entered[i] == v;
        if (xs.entering[best]) {
            entered[numEntered++] = v;
        } else if (!wasEntered) {
            instance = xs.instance[best];
            return v;
        }
    }
    return -1;
}

// A ray passing a surface whose material has a volume enters it (front side) or leaves it.
TLX_FN void crossBoundary(const HitInfo& hit, int& medium, unsigned int& mediumInstance)
{
    if (params.numVolumes == 0)  // the medium stays -1: a pipeline with numVolumes bound drops media
        return;
    const int v = params.materials[materialBase(hit.material)].volume;
    if (v < 0)
        return;
    if (hit.frontFacing) {
        medium = v;
        mediumInstance = hit.instance;
    } else if (medium == v) {
        medium = -1;
        mediumInstance = ~0u;
    }
}

TLX_FN void pathSample(unsigned int pixel, unsigned int px, unsigned int py, unsigned int sampleIndex)
{
    // Sample groups: 0 = pixel position; per bounce d, 1 + 2d = light sampling and
    // Russian roulette, 2 + 2d = BSDF sampling.
    const Sampler sampler{sampleIndex, mixHash(pixel ^ mixHash(params.seed + 0x9e3779b9u))};
    float3 origin, direction, throughput;
    const bool cameraOk = primaryRay(px, py, sampler, origin, direction, throughput);
    // Radiance cache: the cell the path is training, with the path's state on arrival.
    int cacheTrain = -1;
    float3 radianceAtCache = make_float3(0.0f, 0.0f, 0.0f), throughputAtCache = make_float3(1.0f, 1.0f, 1.0f);

    float3 radiance = make_float3(0.0f, 0.0f, 0.0f);
    float alpha = 1.0f;
    float prevPdf = 0.0f;  // BSDF pdf of the ray being traced; 0 for camera rays
    float3 prevPos = make_float3(0.0f, 0.0f, 0.0f);  // where that ray was sampled, for light pick pdfs
    unsigned int prevInstance = ~0u;                  // and on which instance (light linking)
    // The ray passed a ray-type-dependent transparent surface (see traceShadow): next-event
    // estimation took the whole weight of lights behind it, so a hit adds nothing.
    bool crossedLightPath = false;
    // Dispersion: the path's wavelength (nm) since it met a dispersive surface; 0 = RGB.
    float wavelength = 0.0f;
    // Passes and denoiser guides. Albedo and normal come from the first hit that is
    // not a sharp mirror or glass; specular vertices before it tint the albedo.
    float3 albedo = make_float3(0.0f, 0.0f, 0.0f);
    float3 guideNormal = make_float3(0.0f, 0.0f, 0.0f);
    float3 passNormal = make_float3(0.0f, 0.0f, 0.0f);
    float depthZ = 1e10f;
    float3 auxTint = make_float3(1.0f, 1.0f, 1.0f);
    bool auxDone = false;
    const unsigned int numSampled = params.numLights + params.numTriangleLights;
    int transparentDepth = 0;
    bool viaTransparent = false;  // the ray came through a transparent surface (Cycles' roulette counts those apart)
    unsigned int rayFlags = tlx::NODE_RAY_CAMERA;  // kind of the ray being traced, for Light Path
    // Cycles' bounce limits per type: past one, the next vertex only collects emission.
    unsigned int numDiffuse = 0, numGlossy = 0, numTransmission = 0;
    bool lastVertex = false;
    bool transparentStop = false;  // past Max Transparent: the next surface only emits
    float minRayPdf = 1e30f;  // smallest BSDF pdf along the path, for Filter Glossy
    // A random walk left the surface at sssHit: the next vertex is there, a white diffuse
    // BSDF (Cycles' subsurface exit), with no ray traced to it.
    bool sssExit = false;
    HitInfo sssHit;
    // The medium the ray travels in (Material::volume, -1 = none) and the instance
    // bounding it (light linking).
    int medium = -1;
    unsigned int mediumInstance = ~0u;
    unsigned int numVolume = 0, numBoundaries = 0;
    if (cameraOk && params.numVolumes > 0)
        medium = cameraMedium(origin, direction, mediumInstance);

    for (unsigned int depth = 0; cameraOk; ++depth) {
        const bool cameraRay = depth == 0;
        HitInfo hit;
        hit.hit = 0;
        hit.t = 1e16f;
        ShadowCrossings xs;  // volume boundaries the ray passes
        xs.n = 0;
        if (sssExit)
            hit = sssHit;
        else
        traceRadiance(origin, direction, hit,
                      cameraRay ? tlx::VISIBLE_CAMERA
                      : (rayFlags & tlx::NODE_RAY_TRANSMISSION) ? tlx::VISIBLE_TRANSMISSION
                      : (rayFlags & (tlx::NODE_RAY_GLOSSY | tlx::NODE_RAY_SINGULAR)) ? tlx::VISIBLE_GLOSSY
                      : tlx::VISIBLE_DIFFUSE, params.numVolumes > 0 ? &xs : nullptr);

        // Area and sphere lights in front of the surface (added below, after the medium).
        float lightT = 1e30f, lightPdf = 0.0f;
        float3 lightLe = make_float3(0.0f, 0.0f, 0.0f);
        const int lightIndex = params.numLights > 0 && !sssExit
            ? intersectLights(origin, direction, hit.t, cameraRay, lightHideFlag(cameraRay, rayFlags),
                              cameraRay || (params.portsOff & tlx::PORT_LAST_VERTEX) ? origin : prevPos,
                              lightT, lightLe, lightPdf) : -1;

        // Media along the segment, piece by piece between the volume boundaries passed:
        // in each, its emission, then a scattering event before the piece ends, if any,
        // which is this vertex (below). lightThroughput: the path's weight at lightT.
        float tScatter = 1e30f, scatterG = 0.0f;
        float3 lightThroughput = throughput;
        bool lightDone = false;
        // A homogeneous piece's distance-sampled scatter: its piece [eqA, eqB], the pdf of
        // its distance and the medium's sampling mode, for MIS against equiangular sampling.
        int eqMode = tlx::VOLUME_SAMPLE_DISTANCE;
        float eqA = 0.0f, eqB = 0.0f, eqPd = 0.0f;
        if (!sssExit && (medium >= 0 || xs.n > 0)) {
            const int n = min(xs.n, 16);
            for (int i = 1; i < n; ++i)  // insertion sort by distance
                for (int j = i; j > 0 && xs.t[j] < xs.t[j - 1]; --j) {
                    const float ft = xs.t[j]; xs.t[j] = xs.t[j - 1]; xs.t[j - 1] = ft;
                    const int fv = xs.volume[j]; xs.volume[j] = xs.volume[j - 1]; xs.volume[j - 1] = fv;
                    const unsigned int fi = xs.instance[j]; xs.instance[j] = xs.instance[j - 1]; xs.instance[j - 1] = fi;
                    const bool fe = xs.entering[j]; xs.entering[j] = xs.entering[j - 1]; xs.entering[j - 1] = fe;
                }
            const float end = hit.hit ? hit.t : 1e16f;
            const unsigned int rf = cameraRay ? tlx::NODE_RAY_CAMERA : rayFlags;
            unsigned int vr = mixHash(pixel ^ mixHash(sampleIndex * 0x9e3779b9u + depth * 0x85ebca6bu
                                                      + (numBoundaries + transparentDepth) * 0xc2b2ae35u + params.seed));
            float from = 0.0f;
            for (int k = 0; k <= n; ++k) {
                // A boundary at the surface itself (coplanar) is not passed: the ray stops there.
                const bool last = k == n || (hit.hit && xs.t[k] >= end * (1.0f - 1e-5f) - 1e-6f);
                const float to = last ? end : xs.t[k];
                float a = from, b = to;
                if (medium >= 0 && mediumSpan(mediumInstance, origin, direction, a, b)) {
                    const tlx::Volume& V = params.volumes[medium];
                    if (V.closures >= 0) {
                        // Heterogeneous: delta tracking against a majorant, with weights
                        // (spectral tracking, Kutz et al. 2017): each tentative collision adds
                        // emission / majorant, then scatters or passes as a null collision, by
                        // the throughput-weighted share of scattering and null extinction;
                        // absorption stays in the weights.
                        const float bar = mediumMajorant(V, mediumInstance, origin, direction, a, b, rf, nextFloat(vr));
                        float t = a;
                        for (int i = 0; i < 1024; ++i) {
                            t += -logf(fmaxf(1.0f - nextFloat(vr), 1e-30f)) / bar;
                            if (!lightDone && t > lightT) {
                                lightThroughput = throughput;
                                lightDone = true;
                            }
                            if (t >= b)
                                break;
                            MediumPoint mp;
                            evalMedium(V, mediumInstance, origin + direction * t, direction, rf, mp);
                            if (!isBlack(mp.emission))
                                radiance += clampLight(throughput * mp.emission * (1.0f / bar), int(depth) - 1);
                            const float3 sn = make_float3(bar, bar, bar) - mp.sigmaS - mp.sigmaA;
                            const float ps = dot(mp.sigmaS, throughput);
                            const float pn = dot(make_float3(fabsf(sn.x), fabsf(sn.y), fabsf(sn.z)), throughput);
                            if (!(ps + pn > 0.0f)) {
                                throughput = make_float3(0.0f, 0.0f, 0.0f);
                                break;
                            }
                            if (nextFloat(vr) * (ps + pn) < ps) {
                                throughput *= mp.sigmaS * ((ps + pn) / (bar * ps));
                                tScatter = t;
                                scatterG = mp.g;
                                break;
                            }
                            throughput *= sn * ((ps + pn) / (bar * pn));
                        }
                    } else {
                        // Homogeneous: emission in closed form, distance sampling.
                        const float3 st = V.sigmaS + V.sigmaA;
                        const float len = b - a;
                        if (!isBlack(V.emission) && len < 1e15f)
                            radiance += clampLight(throughput * V.emission
                                                   * make_float3(expIntegral(st.x, len), expIntegral(st.y, len),
                                                                 expIntegral(st.z, len)), int(depth) - 1);
                        const float3 P = channelPick(throughput);
                        const float3 before = throughput;
                        const bool direct = numSampled > 0 && !(depth > params.maxBounces || lastVertex || transparentStop);
                        if (V.sampling != tlx::VOLUME_SAMPLE_DISTANCE && direct && maxComponent(V.sigmaS) > 0.0f) {
                            // Light shafts: a scattering point sampled equiangularly toward a
                            // picked point, spot or area light, with next-event estimation
                            // there (MIS against the distance-sampled scatter below).
                            const float4 ue = sampler.get4(0x20000u + 64u * depth
                                                           + ((numBoundaries + transparentDepth + unsigned(k)) & 63u));
                            const float3 pa = origin + direction * a;
                            float pickB;
                            const int pick = pickLightAt(ue.z, pa, pickB);
                            float delta, D, thA, thB;
                            if (pick >= 0 && pick < int(params.numLights) && pickB > 0.0f && lightReaches(pick, mediumInstance)
                                && equiangularSetup(params.lights[pick], origin, direction, a, b, delta, D, thA, thB)) {
                                const float t = delta + D * tanf(thA + ue.w * (thB - thA));
                                const float pe = equiangularPdf(t, delta, D, thA, thB) * pickB;
                                const float3 p = origin + direction * t;
                                const LightSample ls = sampleLight(params.lights[pick], p, ue.x, ue.y);
                                if (pe > 0.0f && t > a && t < b && !isBlack(ls.weight)) {
                                    const float3 T = expNeg(st * (t - a));
                                    const float pickA = lightPickPdfAt(pick, p);
                                    float wt = 1.0f;
                                    if (V.sampling == tlx::VOLUME_SAMPLE_MIS) {
                                        const float pd = dot(P, st * T) * pickA;
                                        wt = pe * pe / (pe * pe + pd * pd);
                                    }
                                    const float ph = phaseHG(dot(direction, ls.direction), V.g);
                                    bool crossed;
                                    const float3 tr = traceShadow(p, ls.direction, ls.distance, &crossed,
                                                                  unsigned(max(int(params.maxTransparent) - transparentDepth, 0)),
                                                                  medium, mediumInstance, pick);
                                    if (!isBlack(tr)) {
                                        const float w = ls.pdf > 0.0f && !(crossed && params.lightPathFullWeight) && !shadowSet(pick)
                                            ? powerHeuristic(pickA * ls.pdf, ph) : 1.0f;
                                        radiance += clampLight(before * T * V.sigmaS * tr * ph * ls.weight * (w * wt / pe),
                                                               int(depth));
                                    }
                                }
                            }
                        }
                        if (maxComponent(V.sigmaS) > 0.0f) {
                            const float4 uv = sampler.get4(0x10000u + 64u * depth
                                                           + ((numBoundaries + transparentDepth + unsigned(k)) & 63u));
                            const float t = sampleDistance(st, P, uv.x, uv.y);
                            if (t < len) {
                                const float3 T = expNeg(st * t);
                                const float pdf = dot(P, st * T);
                                tScatter = a + t;
                                scatterG = V.g;
                                throughput *= pdf > 0.0f ? V.sigmaS * T / pdf : make_float3(0.0f, 0.0f, 0.0f);
                                if (direct) {
                                    eqMode = V.sampling;
                                    eqA = a;
                                    eqB = b;
                                    eqPd = pdf;
                                }
                            }
                        }
                        if (tScatter >= 1e30f)
                            throughput *= passWeight(V, P, len);
                        if (!lightDone && lightT < b) {
                            lightThroughput = before * passWeight(V, P, fmaxf(lightT - a, 0.0f));
                            lightDone = true;
                        }
                    }
                }
                if (!lightDone && lightT < to) {
                    lightThroughput = throughput;
                    lightDone = true;
                }
                if (tScatter < 1e30f || last)
                    break;
                if (xs.entering[k]) {
                    medium = xs.volume[k];
                    mediumInstance = xs.instance[k];
                } else if (medium == xs.volume[k]) {
                    medium = -1;
                    mediumInstance = ~0u;
                }
                if (++numBoundaries > 1024u)  // Cycles' VOLUME_BOUNDS_MAX
                    break;
                from = to;
            }
        }
        if (!lightDone)
            lightThroughput = throughput;

        // Area and sphere lights in front of the surface add their emission; as in
        // Cycles they do not block the ray, so the path continues to the surface.
        if (lightIndex >= 0 && lightT < tScatter
            && (cameraRay || (lightReaches(lightIndex, prevInstance) && !shadowSet(lightIndex)))) {
            const float w = cameraRay ? 1.0f : crossedLightPath ? 0.0f
                : powerHeuristic(prevPdf, lightPickPdfAt(lightIndex, prevPos) * lightPdf);
            radiance += clampLight(lightThroughput * lightLe * w, int(depth) - 1);
        }

        if (tScatter < 1e30f) {
            // Volume scattering vertex: next-event estimation with the phase function,
            // MIS against phase sampling, then a phase-sampled ray.
            if (depth > params.maxBounces || lastVertex || transparentStop || isBlack(throughput))
                break;
            const float3 p = origin + direction * tScatter;
            const float g = scatterG;
            const float4 uLight = sampler.get4(1 + 2 * depth);
            if (numSampled > 0) {
                float pickPdf;
                const int pick = pickLightAt(uLight.z, p, pickPdf);
                const LightSample ls = pick < 0 || !lightReaches(pick, mediumInstance) ? invalidSample()
                    : int(pick) < int(params.numLights)
                    ? sampleLight(params.lights[pick], p, uLight.x, uLight.y)
                    : sampleTriangleLight(params.triangleLights[pick - params.numLights], p, uLight.x, uLight.y);
                // Against equiangular sampling of the same light (light shafts, above).
                float wt = 1.0f;
                float delta, D, thA, thB;
                if (eqMode != tlx::VOLUME_SAMPLE_DISTANCE && pick >= 0 && pick < int(params.numLights)
                    && equiangularSetup(params.lights[pick], origin, direction, eqA, eqB, delta, D, thA, thB)) {
                    if (eqMode == tlx::VOLUME_SAMPLE_EQUIANGULAR) {
                        wt = 0.0f;
                    } else {
                        const float pe = equiangularPdf(tScatter, delta, D, thA, thB)
                                       * lightPickPdfAt(pick, origin + direction * eqA);
                        const float pd = eqPd * pickPdf;
                        wt = pd * pd / (pd * pd + pe * pe);
                    }
                }
                const float ph = !isBlack(ls.weight) && pickPdf > 0.0f && wt > 0.0f
                    && !(pick < int(params.numLights) && (params.lights[pick].flags & tlx::LIGHT_HIDE_SCATTER))
                    ? phaseHG(dot(direction, ls.direction), g) : 0.0f;
                const float survive = ph > 0.0f && params.lightThreshold > 0.0f
                    ? lightSurvival(make_float3(ph, ph, ph),
                                    ls.weight * ((ls.pdf > 0.0f && !shadowSet(pick) ? powerHeuristic(pickPdf * ls.pdf, ph) : 1.0f)
                                                 * wt / pickPdf),
                                    pick, lightRouletteRandom(sampler, depth))
                    : 1.0f;
                if (ph > 0.0f && survive > 0.0f) {
                    bool crossed;
                    const float3 tr = traceShadow(p, ls.direction, ls.distance, &crossed,
                                                  unsigned(max(int(params.maxTransparent) - transparentDepth, 0)),
                                                  medium, mediumInstance, pick);
                    if (!isBlack(tr)) {
                        // A shadow-linked light: next-event estimation alone (no BSDF hits of it).
                        const float w = ls.pdf > 0.0f && !(crossed && params.lightPathFullWeight) && !shadowSet(pick)
                            ? powerHeuristic(pickPdf * ls.pdf, ph) : 1.0f;
                        radiance += clampLight(throughput * tr * ph * ls.weight * (w * wt / (pickPdf * survive)), int(depth));
                    }
                }
            }
            const float4 uPhase = sampler.get4(2 + 2 * depth);
            const float3 next = sampleHG(direction, g, uPhase.x, uPhase.y);
            prevPdf = phaseHG(dot(direction, next), g);
            prevPos = p;
            prevInstance = mediumInstance;
            crossedLightPath = false;
            rayFlags = 0u;  // a volume scattering ray: none of the surface ray types
            lastVertex = ++numVolume > params.maxVolume;
            origin = p;
            direction = next;
            if (depth >= 3) {
                const float q = fminf(maxComponent(throughput), 0.95f);
                if (q <= 0.0f || uLight.w >= q)
                    break;
                throughput *= 1.0f / q;
            }
            continue;
        }

        if (!hit.hit) {
            if (cameraRay && params.npr)
                params.nprId[pixel] = 0xffffffffu;
            float3 background = make_float3(0.0f, 0.0f, 0.0f);
            if (cameraRay && params.transparentBackground) {
                alpha = 0.0f;
            } else if (cameraRay && params.envCameraTexture) {
                const float4 c = tex2D<float4>(params.envCameraTexture, envUV(direction).x, envUV(direction).y);
                background = make_float3(c.x, c.y, c.z);
                radiance += throughput * background;
            } else if (params.envTexture) {
                float w = 1.0f;
                if (!cameraRay && params.envLightIndex >= 0)
                    w = crossedLightPath ? 0.0f
                        : powerHeuristic(prevPdf, params.lightPickPdf[params.envLightIndex] * envPdf(direction));
                background = envRadiance(direction);
                radiance += clampLight(throughput * background * w, int(depth) - 1);
            } else {
                background = params.worldColor;
                radiance += clampLight(throughput * params.worldColor, int(depth) - 1);
            }
            if (!auxDone) {
                albedo = auxTint * clamp01(background);
                auxDone = true;
            }
            // Sun discs are reachable by BSDF rays only.
            for (unsigned int i = 0; !cameraRay && i < params.numLights; ++i) {
                const Light& L = params.lights[i];
                if (L.type != tlx::LIGHT_SUN || L.radius <= 0.0f || shadowSet(int(i)) || (L.flags & lightHideFlag(false, rayFlags)))
                    continue;
                const float cosA = cosf(L.radius);
                if (dot(direction, L.direction) < cosA)
                    continue;
                const float pdfL = 1.0f / (2.0f * TLX_PI * (1.0f - cosA));
                const float3 le = L.emission / (TLX_PI * (1.0f - cosA * cosA));
                if (!crossedLightPath)
                    radiance += clampLight(throughput * le * powerHeuristic(prevPdf, lightPickPdfAt(int(i), prevPos) * pdfL),
                                           int(depth) - 1);
            }
            break;
        }

        SurfaceEval ev;
        if (sssExit) {
            ev.emission = make_float3(0.0f, 0.0f, 0.0f);
            ev.kind = tlx::CLOSURE_PRINCIPLED;
            ev.scale = make_float3(1.0f, 1.0f, 1.0f);
            ShadingParams& d = ev.sp;
            d.baseColor = d.specularTint = d.coatTint = d.sheenTint = make_float3(1.0f, 1.0f, 1.0f);
            d.roughness = 0.5f;
            d.metallic = d.transmission = d.specularIorLevel = 0.0f;
            d.ior = 1.5f;
            d.flags = 0;
            d.frontFacing = true;
            d.translucent = false;
            d.coatWeight = d.coatRoughness = d.sheenWeight = d.sheenRoughness = d.anisotropic = 0.0f;
            d.coatNormal = make_float3(0.0f, 0.0f, 0.0f);
            d.coatIor = 1.5f;
            d.tangent = make_float3(0.0f, 0.0f, 0.0f);
            d.subsurface = 0.0f;
            d.sssRadius = make_float3(0.0f, 0.0f, 0.0f);
            d.sssAnisotropy = 0.0f;
            d.sssIor = 1.4f;
            d.sssMethod = 0;
            d.cauchyB = 0.0f;
            sssExit = false;
        } else {
            ev = evalSurface(hit, cameraRay ? tlx::NODE_RAY_CAMERA : rayFlags, int(depth),
                             transparentDepth, closureRandom(sampler, depth, transparentDepth), sampler);
            // Lobes no material in the scene uses: zero here, so that a pipeline with these
            // flags bound (Renderer::specialize) drops their code below.
            if (!params.anySubsurface)
                ev.sp.subsurface = 0.0f;
            if (!params.anyDispersion)
                ev.sp.cauchyB = 0.0f;
            if (!params.anyCoat)
                ev.sp.coatWeight = 0.0f;
            if (!params.anySheen)
                ev.sp.sheenWeight = 0.0f;
            if (!params.anyAnisotropic)
                ev.sp.anisotropic = 0.0f;
            if (!params.anyCoatNormal)
                ev.sp.coatNormal = make_float3(0.0f, 0.0f, 0.0f);
        }
        if (ev.kind == tlx::CLOSURE_PRINCIPLED && ev.sp.cauchyB > 0.0f) {
            // A dispersive surface: the path takes one wavelength from here on (milestone 12).
            if (wavelength <= 0.0f) {
                float3 w;
                wavelength = sampleWavelength(sampler.get4(0x5ec0u + depth), w);
                throughput *= w;
            }
            ev.sp.ior += ev.sp.cauchyB * (1.0f / (wavelength * wavelength) - 1.0f / (587.56f * 587.56f));
        }

        // Emission of the surface itself (two-sided).
        const float3 le = ev.emission;
        // A linked emissive mesh, as a lamp: seen by the camera; shadow linked, it lights by NEE alone.
        const unsigned int link = cameraRay ? 0u : emitterLink(hit.instance);
        if ((le.x != 0.0f || le.y != 0.0f || le.z != 0.0f)  // negative emission subtracts (Cycles)
            && !(link >> 16) && (!(link & 0xffffu) || inReceiverSet((link & 0xffffu) - 1u, prevInstance))) {
            float w = 1.0f;
            if (!cameraRay && params.numTriangleLights > 0 && params.lightWeightTotal > 0.0f) {
                // Seen from the path's last vertex, as the light hits above.
                const float3 from = (params.portsOff & tlx::PORT_LAST_VERTEX) ? origin : prevPos;
                const float3 toHit = hit.position - from;
                const float tFrom = length(toHit);
                const float cosL = tFrom > 0.0f ? fabsf(dot(hit.geometricNormal, toHit)) / tFrom : 0.0f;
                const float emissionWeight = params.materials[materialBase(hit.material)].emissionWeight;
                const float pick = params.lightDistribution ? (emissionWeight > 0.0f ? hit.area * params.triangleAreaPdf : 0.0f)
                                 : TLX_PI * hit.area * emissionWeight / params.lightWeightTotal;
                const float pdfL = hit.area > 0.0f && cosL > 0.0f
                    ? pick * triangleLightPdf(hit.triangle[0], hit.triangle[1], hit.triangle[2], hit.area,
                                              from, tFrom, cosL)
                    : 0.0f;
                w = crossedLightPath && pdfL > 0.0f ? 0.0f : powerHeuristic(prevPdf, pdfL);
            }
            radiance += clampLight(throughput * le * w, int(depth) - 1);
        }

        // Russian roulette as Cycles (path_state_continuation_probability), after the
        // surface's emission: past the minimum bounces (transparent ones counted apart when
        // the ray came through one) the path ends with probability 1 - min(sqrt(max
        // throughput), 1), and the survivors are weighted up, before light sampling and
        // clamping see them.
        if (params.russianRoulette
            && (viaTransparent ? unsigned(transparentDepth) > params.minTransparent : depth > params.minBounces)) {
            const float q = fminf(sqrtf(fmaxf(maxComponent(throughput), 0.0f)), 1.0f);
            if (q < 1.0f) {
                if (q <= 0.0f || pathRouletteRandom(sampler, depth, unsigned(transparentDepth)) >= q)
                    break;
                throughput = throughput * (1.0f / q);
            }
        }

        // Transparent closure: the ray carries on behind the surface, at the same depth.
        if (ev.kind == tlx::CLOSURE_TRANSPARENT) {
            throughput *= ev.scale;
            if (!cameraRay && params.lightPathFullWeight
                && (params.materials[materialBase(hit.material)].materialFlags & tlx::MATERIAL_LIGHT_PATH))
                crossedLightPath = true;
            if (isBlack(throughput) || transparentStop)
                break;
            if (params.materials[materialBase(hit.material)].materialFlags & tlx::MATERIAL_VOLUME_BOUNDARY) {
                if (++numBoundaries > 1024u)  // Cycles' VOLUME_BOUNDS_MAX
                    break;
            } else {
                transparentStop = ++transparentDepth >= int(params.maxTransparent);  // at the maximum: next surface ends it (Cycles)
            }
            crossBoundary(hit, medium, mediumInstance);
            origin = offsetRay(hit.position, dot(direction, hit.geometricNormal) > 0.0f
                                                 ? hit.geometricNormal : -hit.geometricNormal);
            viaTransparent = true;
            --depth;  // unsigned wrap-around is undone by the loop increment
            continue;
        }
        // Object and collection holdout (instance info [15]) cut the object out for camera
        // rays only; reflections and shadows see it as usual (Cycles).
        const bool objectHoldout = cameraRay && hit.instance < params.numInstanceInfo
                                && params.instanceInfo[5 * hit.instance + 3].w > 0.5f;
        if (ev.kind == tlx::CLOSURE_HOLDOUT || objectHoldout) {
            if (cameraRay)
                alpha = 0.0f;
            break;
        }
        if (ev.kind < 0)
            break;  // emission only

        if (cameraRay) {
            depthZ = params.camOrtho ? hit.t : dot(hit.position - origin, params.camForward);
            passNormal = dot(hit.shadingNormal, direction) > 0.0f ? -hit.shadingNormal : hit.shadingNormal;
            if (params.npr && !params.nprUseBands)
                params.nprId[pixel] = hit.instance;  // outlines only; the path tracer shades
            if (params.npr && params.nprUseBands) {
                // Mirage NPR: one toon-shaded hit and done.
                float3 ngT = hit.geometricNormal;
                if (dot(ngT, direction) > 0.0f)
                    ngT = -ngT;
                const float4 u = sampler.get4(1);
                radiance += throughput * toonShade(hit, direction, ev.sp, passNormal, ngT, le, u.x, u.y);
                albedo = clamp01(ev.sp.baseColor);
                guideNormal = passNormal;
                params.nprId[pixel] = hit.instance;
                break;
            }
        }

        // Real-time mode: past the first bounce, a sufficiently trained cache cell stands in
        // for the rest of the path. A quarter of the paths, rotating per frame, keep
        // going and train the cell instead.
        if (params.realtime && params.cache && depth == 1) {
            const float3 ngc = dot(hit.geometricNormal, direction) > 0.0f ? -hit.geometricNormal : hit.geometricNormal;
            const int slot = cacheSlot(cacheKey(hit.position, ngc), true);
            if (slot >= 0) {
                const float4 c = params.cacheValue[slot];
                if (!params.warmOnly && (rtHash(pixel, 7) & 3u) != 0u && c.w >= tlx::CACHE_MIN_SAMPLES) {
                    radiance += clampLight(throughput * make_float3(c.x, c.y, c.z), 1);
                    break;
                }
                cacheTrain = slot;
                radianceAtCache = radiance;
                throughputAtCache = throughput;
            }
        }

        // Past the bounce limit, a ray only collects emission. The vertex at the
        // limit still samples a BSDF ray: MIS gives part of its direct light to
        // that ray, and stopping before it would drop that part (as Cycles avoids
        // with its terminate-on-next-surface flag).
        if (depth > params.maxBounces || lastVertex || transparentStop)
            break;

        // Shading frame: both normals face the side the ray came from.
        float3 ng = hit.geometricNormal;
        if (dot(ng, direction) > 0.0f)
            ng = -ng;
        float3 ns = hit.shadingNormal;
        if (dot(ns, ng) < 0.0f)
            ns = -ns;
        const float3 nsDiffuse = ns;
        if (hasGlossy(ev.sp) && !(params.portsOff & tlx::PORT_VALID_NORMAL))
            ns = validShadingNormal(ns, ng, -direction);
        Frame frame;
        frame.n = ns;
        shadingBasis(ev.sp, ns, frame.t, frame.b);
        const float3 woWorld = -direction;
        float3 wo = frame.toLocal(woWorld);
        if (wo.z <= 1e-6f)
            wo.z = 1e-6f;  // shading normal tilted away from the viewer

        throughput *= ev.scale;
        const ShadingParams& sp = ev.sp;
        if (!auxDone) {
            const bool sharp = sp.roughness < 0.1f && (sp.metallic > 0.5f || sp.transmission > 0.5f);
            if (sharp && depth < 3) {
                auxTint *= clamp01(sp.baseColor);
            } else {
                albedo = auxTint * clamp01(sp.baseColor + clamp01(le));
                guideNormal = ns;
                auxDone = true;
            }
        }
        const float3 coatN = coatNormalLocal(sp, frame, ng, woWorld);
        // Burley after a diffuse bounce is plain diffuse (Cycles' bssrdf_setup).
        if (params.anySubsurface && sp.sssMethod == tlx::SSS_BURLEY && numDiffuse > 0)
            ev.sp.subsurface = 0.0f;
        const float3 sheenN = sheenNormalLocal(sp, coatN);
        Bsdf bsdf = setupBsdf(sp, wo.z, params.tables, coatN.z < 1.0f ? dot(wo, coatN) : -1.0f,
                              sheenN.z < 1.0f ? fmaxf(dot(wo, sheenN), 1e-6f) : -1.0f);
        bsdf.coatN = coatN;
        bsdf.sheenN = sheenN;
        // Filter Glossy (Cycles): after blurry bounces, glossy lobes get at least the
        // GGX alpha the path's smallest pdf allows, against fireflies. As in Cycles only
        // alpha changes; energy compensation stays that of the material's roughness.
        if (params.filterGlossy > 0.0f) {
            const float blurPdf = minRayPdf / params.filterGlossy;
            if (blurPdf < 1.0f && sqrtf(1.0f - blurPdf) * 0.5f > bsdf.alpha) {
                bsdf.alpha = sqrtf(1.0f - blurPdf) * 0.5f;
                bsdf.alpha2 = bsdf.alpha * bsdf.alpha;
            }
        }
        bsdf.diffN = frame.toLocal(nsDiffuse);
        bumpFrame(bsdf, frame, hit, ng);
        if (params.portsOff & tlx::PORT_BUMP_SHADOWING)
            bsdf.bumped = false;
        if ((rayFlags & tlx::NODE_RAY_DIFFUSE) && !(params.causticsReflective && params.causticsRefractive))
            dropCaustics(bsdf, params.causticsReflective != 0, params.causticsRefractive != 0);
        if (!bsdf.valid)
            break;

        const float4 uLight = sampler.get4(1 + 2 * depth);

        // Real-time mode: direct light at the first vertex from ReSTIR. Its reservoir from
        // __raygen__restir is merged with a few neighbours' and shaded with one shadow ray.
        // Light hits of the next ray then count nothing (prevPdf = 0 below): ReSTIR alone
        // estimates the direct light here.
        const bool restirHere = params.realtime && params.restir && depth == 0 && numSampled > 0
                              && params.gbuffer[pixel].w > 0.0f;
        if (restirHere) {
            Surface s;
            s.instance = hit.instance;
            s.frame = frame;
            s.ng = ng;
            s.wo = wo;
            s.bsdf = bsdf;
            s.sharp = false;
            unsigned int rng = rtHash(pixel, 2);
            tlx::Reservoir r = emptyReservoir();
            float pHatSel = 0.0f;
            const tlx::Reservoir own = params.reservoirs[pixel];
            reservoirMerge(r, pHatSel, own, own.M, hit.position, s, nextFloat(rng));
            for (unsigned int i = 0; i < params.restirSpatial; ++i) {
                const float radius = 16.0f * sqrtf(nextFloat(rng)), phi = 2.0f * TLX_PI * nextFloat(rng);
                const int qx = int(px) + int(radius * cosf(phi)), qy = int(py) + int(radius * sinf(phi));
                if (qx < 0 || qy < 0 || qx >= int(params.width) || qy >= int(params.height))
                    continue;
                const unsigned int q = qy * params.width + qx;
                if (q == pixel || !similarSurface(params.gbuffer[q], params.gnormal[q], hit.position, ns, hit.t))
                    continue;
                const tlx::Reservoir other = params.reservoirs[q];
                reservoirMerge(r, pHatSel, other, other.M, hit.position, s, nextFloat(rng));
            }
            reservoirFinish(r, pHatSel);
            params.outReservoirs[pixel] = r;
            if (!params.warmOnly && r.light >= 0 && r.W > 0.0f) {
                LightSample ls;
                const float3 contrib = restirIntegrand(hit.position, s, r.light, r.u1, r.u2, ls);
                if (!isBlack(contrib))
                    radiance += clampLight(throughput * contrib * restirVisible(hit.position, s, r) * r.W, 0);
            }
        } else if (params.realtime && params.restir && depth == 0) {
            params.outReservoirs[pixel] = emptyReservoir();
        }

        // Every live lane calls the shadow trace below, a dummy ray where none is due, so the
        // warp's lanes stay together after it (a conditional trace split them for good).
        bool shDo = false;
        float3 shO = hit.position, shD = make_float3(0.0f, 0.0f, 1.0f), shF = make_float3(0.0f, 0.0f, 0.0f),
               shW = make_float3(0.0f, 0.0f, 0.0f);
        float shDist = 1e-20f, shMis = -1.0f, shDen = 1.0f;
        unsigned int shHits = 0u, shMedInst = ~0u;
        int shMed = -1, shPick = -1;
        // Next-event estimation with MIS against BSDF sampling.
        if (numSampled > 0 && (!restirHere || params.warmOnly)) {
            float pickPdf;
            const int pick = pickLightAt(uLight.z, hit.position, pickPdf);
            const float lu1 = uLight.x, lu2 = uLight.y;
            const LightSample ls = pick < 0 || !lightReaches(pick, hit.instance) ? invalidSample()
                : int(pick) < int(params.numLights)
                ? sampleLight(params.lights[pick], hit.position, lu1, lu2)
                : sampleTriangleLight(params.triangleLights[pick - params.numLights], hit.position, lu1, lu2);
            if (!isBlack(ls.weight) && pickPdf > 0.0f) {
                float pdfB;
                const float3 wiL = frame.toLocal(ls.direction);
                const float3 f = evalBsdf(bsdf, wo, wiL, pdfB, lightSkip(pick));
                const bool below = dot(ls.direction, ng) < 0.0f;
                const float misNee = ls.pdf > 0.0f && !shadowSet(pick) ? powerHeuristic(pickPdf * ls.pdf, pdfB) : 1.0f;
                const float survive = params.lightThreshold > 0.0f
                    ? lightSurvival(f, ls.weight * (misNee / pickPdf), pick, lightRouletteRandom(sampler, depth))
                    : 1.0f;
                if (survive > 0.0f && !isBlack(f) && below == (wiL.z < 0.0f)) {  // same side rule as BSDF samples
                    // Aim at the sampled light point from the pushed-off origin: the push
                    // can exceed the shadow-ray margin near a light at grazing angles,
                    // and an emissive mesh would then shadow itself.
                    // Shadow terminator (Cycles' shadow_ray_offset, geometry offset 0.1, the
                    // default of every object): rays that leave close to the terminator start
                    // from the smooth surface the normals describe, not the flat triangle.
                    float3 from = hit.position;
                    {
                        constexpr float kCutoff = 0.1f;
                        float nl = dot(ns, ls.direction);
                        const float3 ngL = nl < 0.0f ? -ng : ng;
                        nl = fabsf(nl);
                        const float ngl = dot(ngL, ls.direction);
                        const float amount = nl < kCutoff ? fminf(fmaxf(2.0f - (ngl + nl) / kCutoff, 0.0f), 1.0f)
                                                          : fminf(fmaxf(1.0f - ngl / kCutoff, 0.0f), 1.0f);
                        if (amount > 0.0f && !(params.portsOff & tlx::PORT_TERMINATOR))
                            from += (dot(hit.smoothNormal, ngL) > 0.0f ? hit.terminatorUp : hit.terminatorDown) * amount;
                    }
                    const float3 shadowOrigin = offsetRay(from, below ? -ng : ng);
                    float3 shadowDir = ls.direction;
                    float shadowDist = ls.distance;
                    if (ls.distance < 1e15f) {
                        const float3 toTarget = hit.position + ls.direction * ls.distance - shadowOrigin;
                        shadowDist = length(toTarget);
                        shadowDir = toTarget / shadowDist;
                    }
                    shDo = true;
                    shO = shadowOrigin;
                    shD = shadowDir;
                    shDist = shadowDist;
                    // Transparent surfaces the shadow ray may pass: what the path has left
                    // (Cycles' integrate_shadow_max_transparent_hits).
                    shHits = unsigned(max(int(params.maxTransparent) - transparentDepth, 0));
                    shMed = below ? -1 : medium;
                    shMedInst = mediumInstance;
                    shPick = pick;
                    // A shadow-linked light: next-event estimation alone (no BSDF hits of it); -1 = weight 1.
                    shMis = ls.pdf > 0.0f && !shadowSet(pick) ? powerHeuristic(pickPdf * ls.pdf, pdfB) : -1.0f;
                    shF = f;
                    shW = ls.weight;
                    shDen = pickPdf * survive;
                }
            }
        }
        {
            bool crossed;
            const float3 tr = traceShadow(shO, shD, shDist, &crossed, shHits, shMed, shMedInst, shPick);
            if (shDo && !isBlack(tr)) {
                const float w = shMis >= 0.0f && !(crossed && params.lightPathFullWeight) ? shMis : 1.0f;
                radiance += clampLight(throughput * tr * shF * shW * (w / shDen), int(depth));  // master's order
            }
        }

        float3 wiLocal, weight;
        float pdf;
        const float4 uBsdf = sampler.get4(2 + 2 * depth);
        int lobe;
        if (!sampleBsdf(bsdf, wo, uBsdf.z, uBsdf.x, uBsdf.y, uBsdf.w, wiLocal, weight, pdf, &lobe))
            break;
        if (params.anySubsurface && lobe == LOBE_SUBSURFACE) {  // bound to 0: no random walk compiled in
            // Into the surface, a random walk, out where it leaves (Cycles' subsurface_bounce
            // and subsurface_scatter); the exit is the next vertex.
            float3 thr = throughput * weight, outD;
            if (!subsurfaceBounce(sp, hit, ns, nsDiffuse, ng, woWorld, uBsdf.x, uBsdf.y, uBsdf.w,
                                  mixHash(pixel ^ mixHash(sampleIndex * 0x9e3779b9u + depth * 0x85ebca6bu + params.seed)),
                                  thr, sssHit, outD))
                break;
            throughput = thr;
            sssExit = true;
            direction = -outD;  // as if the exit were reached from outside (Cycles)
            rayFlags = tlx::NODE_RAY_DIFFUSE | tlx::NODE_RAY_REFLECTION;
            lastVertex = ++numDiffuse > params.maxDiffuse;
            prevPdf = 0.0f;
            prevPos = hit.position;
            prevInstance = hit.instance;
            crossedLightPath = false;
            continue;
        }
        direction = frame.toWorld(wiLocal);
        const bool transmitted = wiLocal.z < 0.0f;
        // Reject directions on the wrong side of the true surface (shading-normal artefacts).
        if ((dot(direction, ng) < 0.0f) != transmitted)
            break;
        rayFlags = (transmitted ? tlx::NODE_RAY_TRANSMISSION : tlx::NODE_RAY_REFLECTION)
                 | (lobe == LOBE_DIFFUSE ? tlx::NODE_RAY_DIFFUSE
                    : sp.roughness < 0.01f ? tlx::NODE_RAY_SINGULAR : tlx::NODE_RAY_GLOSSY);
        if (lobe == LOBE_DIFFUSE)
            lastVertex = ++numDiffuse > params.maxDiffuse;
        else if (lobe == LOBE_TRANSMISSION)
            lastVertex = ++numTransmission > params.maxTransmission;
        else
            lastVertex = ++numGlossy > params.maxGlossy;
        minRayPdf = fminf(minRayPdf, pdf);
        throughput *= weight;
        viaTransparent = false;
        prevPdf = restirHere && !params.warmOnly ? 0.0f : pdf;
        prevPos = hit.position;
        prevInstance = hit.instance;
        crossedLightPath = false;
        origin = offsetRay(hit.position, transmitted ? -ng : ng);
        if (transmitted)
            crossBoundary(hit, medium, mediumInstance);

        if (!params.russianRoulette && depth >= 3) {  // Mirage's own; Cycles' at the next surface
            const float q = fminf(maxComponent(throughput), 0.95f);
            if (q <= 0.0f || uLight.w >= q)
                break;
            throughput *= 1.0f / q;
        }
    }

    if (cacheTrain >= 0) {
        // Radiance the path gathered past the cell's vertex, as seen from there.
        const float3 gathered = radiance - radianceAtCache;
        const float3 L = make_float3(throughputAtCache.x > 1e-6f ? gathered.x / throughputAtCache.x : 0.0f,
                                     throughputAtCache.y > 1e-6f ? gathered.y / throughputAtCache.y : 0.0f,
                                     throughputAtCache.z > 1e-6f ? gathered.z / throughputAtCache.z : 0.0f);
        if (L.x == L.x && L.y == L.y && L.z == L.z && L.x < 1e6f && L.y < 1e6f && L.z < 1e6f) {
            float4* a = params.cacheAccum + cacheTrain;
            atomicAdd(&a->x, L.x);
            atomicAdd(&a->y, L.y);
            atomicAdd(&a->z, L.z);
            atomicAdd(&a->w, 1.0f);
        }
    }

    // Buffers are cleared on restart; every sample adds.
    if (!(radiance.x == radiance.x && radiance.y == radiance.y && radiance.z == radiance.z))
        radiance = make_float3(0.0f, 0.0f, 0.0f);  // a NaN would poison the pixel for good
    addTo(params.accum, pixel, radiance, alpha);
    // Half the samples for the convergence test, split as Cycles does (after Christensen
    // et al., "Progressive Multi-Jittered Sample Sequences", 10.2.1) so that the half is
    // itself well stratified; a plain odd/even split of a Sobol sequence is not.
    if (__popc(sampleIndex & 0xaaaaaaaau) & 1u)
        addTo(params.accumHalf, pixel, radiance, alpha);
    addTo(params.accumAlbedo, pixel, albedo, depthZ);
    addTo(params.accumNormal, pixel, guideNormal, 0.0f);
    addTo(params.accumPassNormal, pixel, passNormal, 0.0f);
    params.pixelSamples[pixel] += 1;
    if (params.depthMin)  // point splats: nearest first hit over the samples (depths are >= 0)
        atomicMin(params.depthMin + pixel, __float_as_uint(fmaxf(depthZ, 0.0f)));
}

// Point splats (T-95): the light of one group of kPointGroup sorted points, each point one
// light sample with a Henyey-Greenstein phase toward the camera, shadowed by the scene (not
// by other points). Deterministic: the random numbers come from the point's index.
TLX_FN unsigned int ptsHash(unsigned int a)
{
    a ^= a >> 16; a *= 0x7feb352du; a ^= a >> 15; a *= 0x846ca68bu; a ^= a >> 16;
    return a;
}

TLX_FN void pointShadeGroup(unsigned int g)
{
    const unsigned int first = g * tlx::kPointGroup;
    if (first >= params.ptsCount)
        return;
    const unsigned int last = min(first + tlx::kPointGroup, params.ptsCount);
    const unsigned int numSampled = params.numLights + params.numTriangleLights;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f), sumU = make_float3(0.0f, 0.0f, 0.0f);
    float open = 0.0f;  // AO: summed transmittance of ptsAoRays uniform-sphere rays per point
    const unsigned int aoRays = params.ptsAoDistance > 0.0f ? max(params.ptsAoRays, 1u) : 0u;
    for (unsigned int k = first; k < last; ++k) {
        const uint2 q = params.ptsData[k];
        const float3 p = params.ptsMin + make_float3(float(q.x & 0xffffu), float(q.x >> 16), float(q.y & 0xffffu))
                                       * params.ptsScale;
        const float3 view = params.camOrtho ? params.camForward : normalize(p - params.camOrigin);
        const unsigned int h = ptsHash(params.ptsIndexBase + k);
        for (unsigned int r = 0; r < aoRays; ++r) {
            // Points have no normal: occlusion over the whole sphere of directions, by the
            // scene within ptsAoDistance (not by other points).
            const unsigned int hr = ptsHash(h + r * 0x9e3779b9u);
            const float z = 1.0f - 2.0f * (ptsHash(hr ^ 0x3c6ef372u) >> 8) * (1.0f / 16777216.0f);
            const float phi = 2.0f * TLX_PI * (ptsHash(hr ^ 0xa54ff53au) >> 8) * (1.0f / 16777216.0f);
            const float s = sqrtf(fmaxf(1.0f - z * z, 0.0f));
            const float3 tr = traceShadow(p, make_float3(s * cosf(phi), s * sinf(phi), z), params.ptsAoDistance);
            open += (tr.x + tr.y + tr.z) * (1.0f / 3.0f);
        }
        if (numSampled == 0)
            continue;
        const float u0 = (ptsHash(h ^ 0x68bc21ebu) >> 8) * (1.0f / 16777216.0f);
        const float u1 = (ptsHash(h ^ 0x02e5be93u) >> 8) * (1.0f / 16777216.0f);
        const float u2 = (ptsHash(h ^ 0x967a889bu) >> 8) * (1.0f / 16777216.0f);
        float pickPdf;
        const int pick = pickLightAt(u2, p, pickPdf);
        if (pick < 0 || pickPdf <= 0.0f)
            continue;
        const LightSample ls = pick < int(params.numLights)
            ? sampleLight(params.lights[pick], p, u0, u1)
            : sampleTriangleLight(params.triangleLights[pick - params.numLights], p, u0, u1);
        if (isBlack(ls.weight)
            || (pick < int(params.numLights) && (params.lights[pick].flags & tlx::LIGHT_HIDE_SCATTER)))
            continue;
        // g = 0: each point a small diffuse sphere, the Lambert sphere's phase function at the
        // phase angle a between the light and the camera seen from the point,
        // 8 / (3 pi) (sin a + (pi - a) cos a) / (4 pi); otherwise Henyey-Greenstein with g.
        float ph;
        if (params.ptsG == 0.0f) {
            const float ca = fminf(fmaxf(-dot(view, ls.direction), -1.0f), 1.0f);
            const float a = acosf(ca);
            ph = (2.0f / (3.0f * TLX_PI * TLX_PI)) * (sqrtf(fmaxf(1.0f - ca * ca, 0.0f)) + (TLX_PI - a) * ca);
        } else {
            ph = phaseHG(dot(view, ls.direction), params.ptsG);
        }
        const float3 tr = traceShadow(p, ls.direction, ls.distance, nullptr, 0xffffffu, -1, ~0u, pick);
        const float3 u = ls.weight * (ph / pickPdf);
        sum += tr * u;
        sumU += u;
        // This point's visibility of its light sample into the grid the splats read
        // (Points::prepareVisibility): shadow edges then follow points, not groups.
        const float lu = u.x + u.y + u.z;
        if (params.ptsVis.mask && lu > 0.0f && lu == lu)
            tlx::gridInsert(params.ptsVis, p, (tr.x * u.x + tr.y * u.y + tr.z * u.z) / lu);
    }
    const float inv = 1.0f / float(last - first);
    const float ao = aoRays ? open * inv / float(aoRays) : 1.0f;
    // rgb: direct light toward the camera; w: AO. Points::finishShade adds the ambient term
    // (uniform radiance from every direction, so the phase integrates to one) after the AO
    // is smoothed over neighbouring groups.
    const float3 c = params.ptsAlbedo * sum * inv;
    params.ptsShade[params.ptsGroupBase + g] =
        c.x == c.x && c.y == c.y && c.z == c.z ? make_float4(c.x, c.y, c.z, ao) : make_float4(0.0f, 0.0f, 0.0f, ao);
    if (params.ptsUnshadowed) {
        const float3 cu = params.ptsAlbedo * sumU * inv;
        params.ptsUnshadowed[params.ptsGroupBase + g] =
            cu.x == cu.x && cu.y == cu.y && cu.z == cu.z ? make_float4(cu.x, cu.y, cu.z, 0.0f) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

extern "C" __global__ void __raygen__path()
{
    // With adaptive sampling the launch covers only the pixels still sampling, packed
    // into a list, so warps stay full instead of idling on converged pixels.
    const uint3 li = optixGetLaunchIndex();
    const unsigned int pixel = params.useActiveList ? params.activeList[li.x] : li.y * params.width + li.x;
    const unsigned int px = pixel % params.width, py = pixel / params.width;
    if (params.adaptive && params.converged[pixel])
        return;
    // Several samples per launch when few pixels are launched: the launch overhead
    // would otherwise dominate.
    for (unsigned int i = 0; i < params.samplesPerLaunch; ++i)
        pathSample(pixel, px, py, params.sampleIndex + i);
}

// Adaptive sampling and resolve, one thread per pixel (see AuxPass).
// The convergence test follows Cycles (kernel/film/adaptive_sampling.h, after
// Dammertz et al., "A hierarchical automatic stopping condition for Monte Carlo
// global illumination"): the full mean against the mean of half the samples.
extern "C" __global__ void __raygen__aux()
{
    const uint3 li = optixGetLaunchIndex();
    if (params.auxPass == tlx::AUX_POINT_SHADE) {
        pointShadeGroup(li.x);
        return;
    }
    if (params.auxPass == tlx::AUX_CACHE) {
        // One thread per cache entry: fold this frame's samples into the running average.
        const unsigned int i = li.x;
        const float4 a = params.cacheAccum[i];
        if (a.w > 0.0f) {
            const float4 v = params.cacheValue[i];
            const float n = fminf(v.w, tlx::CACHE_MAX_SAMPLES);
            const float total = n + a.w;
            params.cacheValue[i] = make_float4((v.x * n + a.x) / total, (v.y * n + a.y) / total,
                                               (v.z * n + a.z) / total, total);
            params.cacheAccum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }
    if (params.auxPass == tlx::AUX_WORLD_BAKE) {
        // A world program sees the direction as position, incoming and normal (Cycles'
        // world shading point: P = D, N = -D, I = -D), and as Generated and Object coordinates.
        const float u = (li.x + 0.5f) / params.bakeWidth, v = (li.y + 0.5f) / params.bakeHeight;
        const float lon = (0.5f - u) * 2.0f * TLX_PI, lat = (v - 0.5f) * TLX_PI;
        const float3 d = make_float3(cosf(lat) * cosf(lon), cosf(lat) * sinf(lon), sinf(lat));
        NodeCtx ctx = rayless(make_float2(0.0f, 0.0f), d * -1.0f);
        ctx.position = ctx.objectPos = d;
        ctx.incoming = ctx.trueNormal = d * -1.0f;
        ctx.rayFlags = params.bakeFlags;
        ctx.depth = params.bakeFlags & tlx::NODE_RAY_CAMERA ? 0 : 1;
        ctx.rayLength = 1e30f;
        float4 r[tlx::NODE_REGISTERS];
        for (int k = 0; k < params.bakeLength; ++k) {
            const NodeOp& o = params.nodeOps[params.bakeProgram + k];
            r[o.dst] = runOp(o, ctx, r);
        }
        const float4 c = r[params.bakeReg];
        params.bakeOut[li.y * params.bakeWidth + li.x] = make_float4(c.x, c.y, c.z, 1.0f);
        return;
    }
    if (params.auxPass == tlx::AUX_LENS_BAKE) {
        // Chief ray of a film vertex: the throughput-weighted mean over a 4 x 4 grid of lens
        // samples, so depth of field and central obstructions average out to the ray through
        // the aperture's centre.
        const int N = params.lensRes;
        const float u = float(li.x) / (N - 1), v = float(li.y) / (N - 1);
        float3 d = make_float3(0.0f, 0.0f, 0.0f), o = d;
        float wsum = 0.0f, w2sum = 0.0f;
        for (int k = 0; k < 16; ++k) {
            float out[9];
            oslCameraLocal(u, v, ((k & 3) + 0.5f) / 4.0f, ((k >> 2) + 0.5f) / 4.0f, out);
            const float w = out[6] + out[7] + out[8];
            const float3 dir = make_float3(out[3], out[4], out[5]);
            w2sum += w * w;  // killed samples count too: they make the image noisy
            if (!(w > 0.0f) || !(dot(dir, dir) > 0.0f))
                continue;
            d = d + w * normalize(dir);
            o = o + w * make_float3(out[0], out[1], out[2]);
            wsum += w;
        }
        const unsigned int idx = li.y * N + li.x;
        const bool valid = wsum > 0.0f && dot(d, d) > 0.0f;
        d = valid ? normalize(d) : d;
        params.lensDir[idx] = make_float4(d.x, d.y, d.z, valid ? 1.0f : 0.0f);
        // w: the throughput's relative spread over the lens samples (vignetting, spectral).
        const float mean = wsum / 16.0f;
        const float spread = mean > 0.0f ? sqrtf(fmaxf(w2sum / 16.0f - mean * mean, 0.0f)) / mean : 0.0f;
        params.lensOrigin[idx] = valid ? make_float4(o.x / wsum, o.y / wsum, o.z / wsum, spread)
                                       : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    if (params.auxPass == tlx::AUX_LENS_BAKE_FULL) {
        // Per channel: the throughput-weighted chief ray and the mean throughput
        // (vignetting). Over all samples: the origins' spread (pupil radius; a uniform disk
        // has r^2 = 2 variance) and the focus: a sample's slope q against its offset p in the
        // pupil, both from one reference ray, 1 / t = -cov(p, q) / cov(p, p). Not the rays' narrowest
        // point: lateral colour spreads the slopes alone, and that point moves towards the lens.
        const int N = params.lensRes;
        const unsigned int n = N * N, idx = li.y * N + li.x;
        const float u = float(li.x) / (N - 1), v = float(li.y) / (N - 1);
        float3 dc[3], oc[3];
        float wc[3] = {0.0f, 0.0f, 0.0f}, vc[3] = {0.0f, 0.0f, 0.0f};
        for (int c = 0; c < 3; ++c)
            dc[c] = oc[c] = make_float3(0.0f, 0.0f, 0.0f);
        float3 m = make_float3(0.0f, 0.0f, 0.0f), dRef = m, oRef = m, sumP = m, sumQ = m;
        float oo = 0.0f, W = 0.0f, pq = 0.0f, pp = 0.0f;
        // Sobol shifted per vertex, not a grid: a lens that clips a radius takes 1/S steps of a grid's rings
        constexpr int S = 16;
        for (int k = 0; k < S * S; ++k) {
            float out[9];
            oslCameraLocal(u, v, toUnitFloat(sobol(k, 0) ^ mixHash(idx)), toUnitFloat(sobol(k, 1) ^ mixHash(idx + n)), out);
            float3 dir = make_float3(out[3], out[4], out[5]);
            if (!(dot(dir, dir) > 0.0f))
                continue;
            dir = normalize(dir);
            const float3 o = make_float3(out[0], out[1], out[2]);
            const float ws[3] = {fmaxf(out[6], 0.0f), fmaxf(out[7], 0.0f), fmaxf(out[8], 0.0f)};
            for (int c = 0; c < 3; ++c) {
                dc[c] = dc[c] + ws[c] * dir;
                oc[c] = oc[c] + ws[c] * o;
                wc[c] += ws[c];
                vc[c] += out[6 + c];  // signed: spectral weights go slightly negative in RGB
            }
            const float w = ws[0] + ws[1] + ws[2];
            if (!(w > 0.0f))
                continue;
            if (W == 0.0f) {
                dRef = dir;
                oRef = o;
            }
            const float3 rp = o - oRef, rq = dir - dRef;
            const float3 lp = rp - dRef * dot(dRef, rp), lq = rq - dRef * dot(dRef, rq);
            sumP = sumP + w * lp;
            sumQ = sumQ + w * lq;
            pq += w * dot(lp, lq);
            pp += w * dot(lp, lp);
            m = m + w * o;
            oo += w * dot(o, o);
            W += w;
        }
        for (int c = 0; c < 3; ++c) {
            const bool ok = wc[c] > 0.0f && dot(dc[c], dc[c]) > 0.0f;
            const float3 d = ok ? normalize(dc[c]) : dc[c];
            const float3 o = ok ? oc[c] / wc[c] : oc[c];
            params.lensBDir[c * n + idx] = make_float4(d.x, d.y, d.z, ok ? 1.0f : 0.0f);
            params.lensBOrg[c * n + idx] = make_float4(o.x, o.y, o.z, vc[c] / float(S * S));
        }
        float2 pupil = make_float2(0.0f, 0.0f);  // radius, vergence (1 / focus distance; 0 = infinity)
        if (W > 0.0f && wc[1] > 0.0f) {
            const float3 o = m / W;
            pupil.x = sqrtf(2.0f * fmaxf(oo / W - dot(o, o), 0.0f));
            const float cpq = pq - dot(sumP, sumQ) / W, cpp = pp - dot(sumP, sumP) / W;
            pupil.y = cpp > 0.0f ? fmaxf(-cpq / cpp, 0.0f) : 0.0f;
        }
        params.lensBPupil[idx] = pupil;
        return;
    }
    if (params.auxPass == tlx::AUX_LENS_BAKE_SHAPE) {
        // How far the samples that get through reach from the chief ray, by angle: the stop,
        // its blades and the rims that cut it to a cat's eye, as the lens has them.
        const int R = tlx::kLensShapeRes, A = tlx::kLensShapeAngles, N = params.lensRes;
        const unsigned int nearest = ((li.y * (N - 1) + (R - 1) / 2) / (R - 1)) * N + (li.x * (N - 1) + (R - 1) / 2) / (R - 1);
        const float4 a = params.lensBDir[N * N + nearest], b = params.lensBOrg[N * N + nearest];
        float reach[tlx::kLensShapeAngles];
        for (int i = 0; i < A; ++i)
            reach[i] = 0.0f;
        if (a.w > 0.0f) {
            const float3 chief = make_float3(b.x, b.y, b.z);
            float3 e1, e2;
            lensFrame(make_float3(a.x, a.y, a.z), e1, e2);
            for (int k = 0; k < 8192; ++k) {
                float out[9];
                oslCameraLocal(float(li.x) / (R - 1), float(li.y) / (R - 1), toUnitFloat(sobol(k, 0)), toUnitFloat(sobol(k, 1)), out);
                if (!(out[3] * out[3] + out[4] * out[4] + out[5] * out[5] > 0.0f) || !(fmaxf(out[6], 0.0f) + fmaxf(out[7], 0.0f) + fmaxf(out[8], 0.0f) > 0.0f))
                    continue;
                const float3 rel = make_float3(out[0], out[1], out[2]) - chief;
                const float x = dot(rel, e1), y = dot(rel, e2);
                const int bin = min(int((atan2f(y, x) * (0.5f * TLX_INV_PI) + 0.5f) * A), A - 1);
                reach[bin] = fmaxf(reach[bin], sqrtf(x * x + y * y));
            }
        }
        float* shape = params.lensBShape + (li.y * R + li.x) * (A + 1);
        float mean2 = 0.0f;
        for (int i = 0; i < A; ++i) {  // an angle no sample fell in: the nearest that one did
            float r = reach[i];
            for (int step = 1; r == 0.0f && step < A; ++step)
                r = fmaxf(reach[(i + step) % A], reach[(i + A - step) % A]);
            shape[i] = r;
            mean2 += r * r / A;
        }
        shape[A] = mean2;
        return;
    }
    if (params.auxPass == tlx::AUX_LENS_INVERT) {
        // Each film vertex writes its position into the texel its direction falls in; where
        // several land, any one is a fine first guess for the Newton steps.
        const int N = params.lensRes, M = params.lensInvRes;
        const float4 a = params.lensDir[li.y * N + li.x];
        if (a.w > 0.0f) {
            const float2 e = octEncode(make_float3(a.x, a.y, a.z));
            const int x = min(int(e.x * M), M - 1), y = min(int(e.y * M), M - 1);
            params.lensInverse[y * M + x] = make_float2(float(li.x) / (N - 1), float(li.y) / (N - 1));
        }
        return;
    }
    const unsigned int pixel = li.y * params.width + li.x;
    if (params.auxPass == tlx::AUX_OUTLINE) {
        // A pixel is on a line when a neighbour within the line width shows another
        // object, a clearly nearer surface or a fold, and that neighbour is the nearer of
        // the two: lines then sit outside silhouettes and on one side of creases. Coverage
        // falls off over the last pixel for smooth edges.
        const float w = params.nprLineWidth;
        const int R = int(ceilf(w));
        const float4 a = params.outAlbedo[pixel];
        const float dp = a.w;
        const float4 gn = params.outNormal[pixel];
        const float3 np = make_float3(gn.x, gn.y, gn.z);
        const float lp = length(np);
        const unsigned int idp = params.nprId[pixel];
        float nearest = 1e9f;
        for (int dy = -R; dy <= R; ++dy)
            for (int dx = -R; dx <= R; ++dx) {
                const float dist = sqrtf(float(dx * dx + dy * dy));
                if ((dx == 0 && dy == 0) || dist > w + 0.5f || dist >= nearest)
                    continue;
                const int x = int(li.x) + dx, y = int(li.y) + dy;
                if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height))
                    continue;
                const unsigned int q = y * params.width + x;
                const float dq = params.outAlbedo[q].w;
                if (!(dq < dp || (dq == dp && q < pixel)))
                    continue;  // the line belongs to the nearer side
                bool edge = params.nprId[q] != idp || dq < dp * (1.0f - params.nprDepthThreshold);
                if (!edge) {
                    const float4 gq = params.outNormal[q];
                    const float3 nq = make_float3(gq.x, gq.y, gq.z);
                    const float lq = length(nq);
                    edge = lp > 0.1f && lq > 0.1f && dot(np, nq) < params.nprCosCrease * lp * lq;
                }
                if (edge)
                    nearest = dist;
            }
        const float coverage = fminf(fmaxf(w + 0.5f - nearest, 0.0f), 1.0f);
        if (coverage > 0.0f) {
            const float4 c = params.outColor[pixel];
            const float3 l = params.nprLineColor;
            params.outColor[pixel] = make_float4(c.x + (l.x - c.x) * coverage, c.y + (l.y - c.y) * coverage,
                                                 c.z + (l.z - c.z) * coverage, fmaxf(c.w, coverage));
        }
        return;
    }
    if (params.auxPass == tlx::AUX_BRUSH) {
        // Silhouettes break up like paint: along a noise field, the nearer object's colour
        // spills a few pixels past its outline and the farther side bites into it. A pixel
        // takes the colour of the nearest pixel across an object boundary within its noisy
        // reach: reach = spill where that pixel is nearer than this one, erode where farther.
        const unsigned int idp = params.nprId[pixel];
        const float dp = idp == 0xffffffffu ? 1e30f : params.outAlbedo[pixel].w;
        const float s = 1.0f / params.nprBrushNoise;
        const float n = valueNoise2(make_float2(li.x * s, li.y * s));
        const float spill = params.nprSpill * n, erode = params.nprErode * (1.0f - n);
        const int R = int(ceilf(fmaxf(spill, erode)));
        float best = 1e9f;
        unsigned int from = pixel;
        for (int dy = -R; dy <= R; ++dy)
            for (int dx = -R; dx <= R; ++dx) {
                const float dist = sqrtf(float(dx * dx + dy * dy));
                if (dist >= best || (dx == 0 && dy == 0))
                    continue;
                const int x = int(li.x) + dx, y = int(li.y) + dy;
                if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height))
                    continue;
                const unsigned int q = y * params.width + x;
                const unsigned int idq = params.nprId[q];
                if (idq == idp)
                    continue;
                const float dq = idq == 0xffffffffu ? 1e30f : params.outAlbedo[q].w;
                if (dist <= (dq < dp ? spill : erode)) {
                    best = dist;
                    from = q;
                }
            }
        params.outColor[pixel] = params.nprSrc[from];
        return;
    }
    if (params.auxPass == tlx::AUX_HALVE) {
        // A still view at full size starts moving at half size (Upscale 2x): its average
        // carries over, 2 x 2 pixels averaged, so the image does not jump to the biased
        // moving frames. The surface kept for reprojection is the first of the four hit.
        const unsigned int fw = 2 * params.width;
        float4 hsum = make_float4(0.0f, 0.0f, 0.0f, 0.0f), g = make_float4(0.0f, 0.0f, 0.0f, 0.0f), gn = g;
        bool found = false;
        for (int k = 0; k < 4; ++k) {
            const unsigned int x = 2 * li.x + (k & 1), y = 2 * li.y + (k >> 1);
            const unsigned int q = min(y, 2 * params.height - 1) * fw + min(x, fw - 1);
            const float4 v = params.prevHistory[q];
            hsum = make_float4(hsum.x + v.x, hsum.y + v.y, hsum.z + v.z, hsum.w + v.w);
            const float4 pg = params.prevGbuffer[q];
            if (!found && (pg.w > 0.0f || k == 3)) {
                g = pg;
                gn = params.prevGnormal[q];
                found = pg.w > 0.0f;
            }
        }
        params.history[pixel] = make_float4(0.25f * hsum.x, 0.25f * hsum.y, 0.25f * hsum.z, 0.25f * hsum.w);
        params.gbuffer[pixel] = g;
        params.gnormal[pixel] = gn;
        return;
    }
    if (params.auxPass == tlx::AUX_FADE) {
        // A still view's average outgrows the denoiser: hand over to it as it lengthens,
        // so the image converges to the unbiased average instead of the denoiser's. The
        // weight n / (n + half) mixes the two by their errors (the average's falls as 1/n,
        // the denoiser's levels off), so the mix's error keeps falling.
        const float4 h = params.history[pixel];
        const float n = fmaxf(h.w - params.fadeStart, 0.0f);
        const float f = n / (n + params.fadeHalf);
        if (f > 0.0f) {
            const float4 d = params.fadeOut[pixel];
            params.fadeOut[pixel] = make_float4(d.x + (h.x - d.x) * f, d.y + (h.y - d.y) * f, d.z + (h.z - d.z) * f, d.w);
        }
        return;
    }
    if (params.auxPass == tlx::AUX_HISTORY) {
        // Running average of the frames this pixel's surface was seen in: follow the motion
        // vector to the previous frame and keep its average if the surface there matches.
        // Bilinear over the four previous pixels around the motion vector's end, each kept
        // only if its surface matches: nearest-pixel lookups would let sub-pixel motion
        // round to the same pixel frame after frame and drag the history along.
        const float4 cur = params.outColor[pixel];
        const float4 g = params.gbuffer[pixel];
        const float4 gn = params.gnormal[pixel];
        const float2 f = params.flow[pixel];
        float4 h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (params.prevValid && params.historyStill) {
            // Nothing moved: the pixel's average covers its whole footprint, so keep it
            // whatever surface this frame's jittered sample hit (silhouettes anti-alias).
            h = params.prevHistory[pixel];
        } else if (params.prevValid) {
            const float sx = li.x - f.x, sy = li.y - f.y;  // previous position in pixel-centre units
            const int x0 = int(floorf(sx)), y0 = int(floorf(sy));
            const float fx = sx - x0, fy = sy - y0;
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float wsum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int qx = x0 + (k & 1), qy = y0 + (k >> 1);
                if (qx < 0 || qy < 0 || qx >= int(params.width) || qy >= int(params.height))
                    continue;
                const float w = ((k & 1) ? fx : 1.0f - fx) * ((k >> 1) ? fy : 1.0f - fy);
                const unsigned int q = qy * params.width + qx;
                const float4 pg = params.prevGbuffer[q];
                bool keep;
                if (g.w > 0.0f)
                    keep = similarSurface(pg, params.prevGnormal[q], make_float3(g.x, g.y, g.z),
                                          make_float3(gn.x, gn.y, gn.z), g.w);
                else if (g.w == -1.0f)
                    // Background, reprojected by direction. A plain environment lookup needs no
                    // history; only lenses whose samples vary (vignetting, spectral tracing)
                    // keep it, clamped below.
                    keep = params.backgroundHistory && pg.w == -1.0f;
                else
                    keep = pg.w == -2.0f && fabsf(f.x) + fabsf(f.y) < 0.01f;  // mirrors: still camera only
                if (keep && w > 0.0f) {
                    const float4 v = params.prevHistory[q];
                    sum = make_float4(sum.x + w * v.x, sum.y + w * v.y, sum.z + w * v.z, sum.w + w * v.w);
                    wsum += w;
                }
            }
            if (wsum > 0.05f)
                h = make_float4(sum.x / wsum, sum.y / wsum, sum.z / wsum, sum.w / wsum);
            if (g.w == -1.0f && h.w > 0.0f) {
                // Background history is clamped to this frame's 3 x 3 neighbourhood: resampled
                // each frame, a bright sun would otherwise spread into a halo (milestone 9:
                // +1.9 % brightness looking at the sun).
                float3 lo = make_float3(1e30f, 1e30f, 1e30f), hi = make_float3(-1e30f, -1e30f, -1e30f);
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int x = int(li.x) + dx, y = int(li.y) + dy;
                        if (x < 0 || y < 0 || x >= int(params.width) || y >= int(params.height))
                            continue;
                        const float4 c = params.frameColor[y * params.width + x];
                        lo = make_float3(fminf(lo.x, c.x), fminf(lo.y, c.y), fminf(lo.z, c.z));
                        hi = make_float3(fmaxf(hi.x, c.x), fmaxf(hi.y, c.y), fmaxf(hi.z, c.z));
                    }
                h = make_float4(fminf(fmaxf(h.x, lo.x), hi.x), fminf(fmaxf(h.y, lo.y), hi.y),
                                fminf(fmaxf(h.z, lo.z), hi.z), h.w);
            }
        }
        // Still: an unbounded average, so the noise keeps falling (float counts are exact
        // to 2^24 frames). Moving: a window of historyFrames.
        const float count = params.historyStill ? h.w + params.historyWeight
                                                : fminf(h.w + 1.0f, float(params.historyFrames));
        const float a = (params.historyStill ? params.historyWeight : 1.0f) / count;
        const float3 c = make_float3(h.x + (cur.x - h.x) * a, h.y + (cur.y - h.y) * a, h.z + (cur.z - h.z) * a);
        params.history[pixel] = make_float4(c.x, c.y, c.z, count);
        params.outColor[pixel] = make_float4(c.x, c.y, c.z, cur.w);
        return;
    }
    const unsigned int n = params.pixelSamples[pixel];
    const float inv = n > 0 ? 1.0f / float(n) : 0.0f;

    if (params.auxPass == tlx::AUX_CHECK) {
        const float4 I = params.accum[pixel];
        const float4 H = params.accumHalf[pixel];
        // Mean of the half on the scale of the full sum: 2 * H.
        const float diff = (fabsf(I.x - 2.0f * H.x) + fabsf(I.y - 2.0f * H.y) + fabsf(I.z - 2.0f * H.z)) * inv;
        const float intensity = (I.x + I.y + I.z) * inv;
        const float norm = intensity < 1.0f ? sqrtf(intensity) : intensity;
        params.convergedTmp[pixel] = n >= 2 && diff / (0.0001f + norm) < params.adaptiveThreshold;
    } else if (params.auxPass == tlx::AUX_DILATE) {
        bool done = true;
        for (int dy = -1; dy <= 1 && done; ++dy)
            for (int dx = -1; dx <= 1 && done; ++dx) {
                const int x = int(li.x) + dx, y = int(li.y) + dy;
                if (x >= 0 && y >= 0 && x < int(params.width) && y < int(params.height))
                    done = params.convergedTmp[y * params.width + x] != 0;
            }
        params.converged[pixel] = done;
        if (!done)
            params.activeList[atomicAdd(params.activeCount, 1u)] = pixel;
    } else {
        const float4 c = params.accum[pixel];
        params.outColor[pixel] = make_float4(c.x * inv, c.y * inv, c.z * inv, c.w * inv);
        const float4 a = params.accumAlbedo[pixel];
        params.outAlbedo[pixel] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
        const float4 g = params.accumNormal[pixel];
        params.outNormal[pixel] = make_float4(g.x * inv, g.y * inv, g.z * inv, 0.0f);
        const float4 p = params.accumPassNormal[pixel];
        params.outPassNormal[pixel] = make_float4(p.x * inv, p.y * inv, p.z * inv, float(n));
    }
}

// Monte Carlo albedo tables, one launch thread per cell. weight = G2 / G1 per
// visible-normal sample (times Fresnel where the table includes it).
// True displacement (tlx_eval_displacement): the first closure's Displacement output at
// mesh vertices, as Cycles evaluates its displacement shader per vertex in object space.
extern "C" __global__ void __raygen__displace()
{
    const unsigned int i = optixGetLaunchIndex().x;
    if (i >= params.dispCount)
        return;
    const float* v = params.dispIn + size_t(i) * 8;
    const float3 po = make_float3(v[0], v[1], v[2]), no = make_float3(v[3], v[4], v[5]);
    const float3 r0 = make_float3(params.dispMatrix[0].x, params.dispMatrix[0].y, params.dispMatrix[0].z);
    const float3 r1 = make_float3(params.dispMatrix[1].x, params.dispMatrix[1].y, params.dispMatrix[1].z);
    const float3 r2 = make_float3(params.dispMatrix[2].x, params.dispMatrix[2].y, params.dispMatrix[2].z);
    const float3 t = make_float3(params.dispMatrix[0].w, params.dispMatrix[1].w, params.dispMatrix[2].w);
    // Rows of the inverse 3x3 (world to object) and the normal to world space.
    const float det = dot(r0, cross(r1, r2));
    const float inv = fabsf(det) > 1e-30f ? 1.0f / det : 0.0f;
    const float3 c0 = cross(r1, r2) * inv, c1 = cross(r2, r0) * inv, c2 = cross(r0, r1) * inv;  // columns of M^-1 transposed
    float3 w2o[3];
    w2o[0] = make_float3(c0.x, c1.x, c2.x);
    w2o[1] = make_float3(c0.y, c1.y, c2.y);
    w2o[2] = make_float3(c0.z, c1.z, c2.z);
    float3 nw = c0 * no.x + c1 * no.y + c2 * no.z;  // inverse transpose
    nw = dot(nw, nw) > 0.0f ? normalize(nw) : make_float3(0.0f, 0.0f, 1.0f);
    NodeCtx ctx;
    ctx.uv = make_float2(v[6], v[7]);
    ctx.objectPos = po;
    ctx.position = make_float3(dot(r0, po), dot(r1, po), dot(r2, po)) + t;
    ctx.normal = ctx.trueNormal = ctx.incoming = nw;
    ctx.rayFlags = 0u;
    ctx.depth = 0;
    ctx.transparentDepth = 0;
    ctx.instance = ~0u;
    ctx.rayLength = 1.0f;
    ctx.color = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    ctx.worldToObject = w2o;
    const Material& m = params.materials[materialBase(params.dispMaterial)];
    float3 d = make_float3(0.0f, 0.0f, 0.0f);
    if (m.program >= 0 && m.displaceVectorReg >= 0) {
        float4 r[tlx::NODE_REGISTERS];
        runNodes<false>(m, ctx, r);
        const float3 dw = xyz(r[m.displaceVectorReg]);
        d = make_float3(dot(w2o[0], dw), dot(w2o[1], dw), dot(w2o[2], dw));
    }
    params.dispOut[3 * i] = d.x;
    params.dispOut[3 * i + 1] = d.y;
    params.dispOut[3 * i + 2] = d.z;
}

extern "C" __global__ void __raygen__tables()
{
    constexpr int kSamples = 8192;
    const int cell = int(optixGetLaunchIndex().x);
    unsigned int rng = pcgHash(0x51ed270bu + cell);

    const int n2 = tlx::TABLE_GGX_N, n3 = tlx::TABLE_3D_N;
    int kind;  // 0 = E, 1 = Eavg, 2 = spec, 3 = glass in, 4 = glass out
    int local;
    if (cell < tlx::TABLE_GGX_EAVG) { kind = 0; local = cell - tlx::TABLE_GGX_E; }
    else if (cell < tlx::TABLE_SPEC) { kind = 1; local = cell - tlx::TABLE_GGX_EAVG; }
    else if (cell < tlx::TABLE_GLASS_IN) { kind = 2; local = cell - tlx::TABLE_SPEC; }
    else if (cell < tlx::TABLE_GLASS_OUT) { kind = 3; local = cell - tlx::TABLE_GLASS_IN; }
    else { kind = 4; local = cell - tlx::TABLE_GLASS_OUT; }

    float r, mu = 0.0f, eta = 1.0f;
    if (kind == 0) {
        r = float(local / n2) / float(n2 - 1);
        mu = float(local % n2) / float(n2 - 1);
    } else if (kind == 1) {
        r = float(local) / float(n2 - 1);
    } else {
        const int ei = local / (n3 * n3), ri = (local / n3) % n3, mi = local % n3;
        const float e = 1.0f + 2.0f * float(ei) / float(n3 - 1);
        eta = kind == 4 ? 1.0f / e : e;
        r = float(ri) / float(n3 - 1);
        mu = float(mi) / float(n3 - 1);
    }
    const float alpha = roughnessToAlpha(r);
    const float a2 = alpha * alpha;

    double sum = 0.0;
    for (int s = 0; s < kSamples; ++s) {
        const float m = kind == 1 ? sqrtf((s + nextFloat(rng)) / kSamples) : mu;  // Eavg: pdf 2 mu
        const float c = fmaxf(m, 1e-3f);
        const float3 wo = make_float3(sqrtf(fmaxf(0.0f, 1.0f - c * c)), 0.0f, c);
        const float3 h = sampleVNDF(wo, alpha, nextFloat(rng), nextFloat(rng));
        const float lo = ggxLambda(wo, a2);
        float3 wi;
        float f = 1.0f;
        if (kind <= 1) {
            wi = reflect(wo, h);
        } else if (kind == 2) {
            wi = reflect(wo, h);
            f = fresnelDielectric(dot(wo, h), eta);
        } else {
            const float fr = fresnelDielectric(dot(wo, h), eta);
            if (nextFloat(rng) < fr || !refract(wo, h, eta, wi))
                wi = reflect(wo, h);
        }
        const bool reflected = dot(wi, make_float3(0.0f, 0.0f, 1.0f)) > 0.0f;
        const bool wantReflect = kind <= 2 || dot(wo, h) * dot(wi, h) > 0.0f;
        if (reflected != wantReflect || wi.z == 0.0f)
            continue;
        sum += f * (1.0f + lo) / (1.0f + lo + ggxLambda(wi, a2));
    }
    params.tables[cell] = float(sum / kSamples);
}

extern "C" __global__ void __miss__radiance()
{
    payloadPointer<HitInfo>()->hit = 0;
}

TLX_FN float4 curveInfoAt(const tlx::MeshRecord& mesh, unsigned int prim, float u);  // below

// Shadow rays through transparent closures: the hit tints the ray and is ignored,
// unless nothing of it is transparent. Radiance rays disable any-hit.
extern "C" __global__ void __anyhit__shadow()
{
    if (anyClip()
        && clipped(optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax())) {
        optixIgnoreIntersection();
        return;
    }
    const tlx::MeshRecord& mesh = params.meshes[optixGetInstanceId()];
    const unsigned int prim = optixGetPrimitiveIndex();
    const unsigned int base = materialBase(mesh.triMaterials ? mesh.triMaterials[prim] : 0u);
    const Material& first = params.materials[base];
    if (!(optixGetRayFlags() & OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT)) {
        // A radiance ray (traceRadiance with crossings): volume-only boundaries are recorded
        // and passed; everything else is a hit.
        if (!(first.materialFlags & tlx::MATERIAL_VOLUME_BOUNDARY) || first.volume < 0
            || (mesh.flags & tlx::MESH_CURVES))
            return;
        const unsigned long long u = (static_cast<unsigned long long>(optixGetPayload_2()) << 32) | optixGetPayload_3();
        ShadowCrossings* sc = reinterpret_cast<ShadowCrossings*>(u);
        const uint3 vi = mesh.indices[prim];
        const float3 q0 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[vi.x]);
        const float3 q1 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[vi.y]);
        const float3 q2 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[vi.z]);
        if (sc->n < 16) {
            sc->t[sc->n] = optixGetRayTmax();
            sc->volume[sc->n] = first.volume;
            sc->instance[sc->n] = optixGetInstanceIndex();
            sc->entering[sc->n] = dot(cross(q1 - q0, q2 - q0), optixGetWorldRayDirection()) < 0.0f;
        }
        ++sc->n;
        optixIgnoreIntersection();
        return;
    }
    const unsigned int set = (optixGetPayload_0() >> 3) & 31u;
    if (set) {
        // Shadow linking: objects outside the light's blocker set cast no shadow of it (Cycles).
        const unsigned int inst = optixGetInstanceIndex();
        if (inst < params.numShadowSets && !((params.shadowSets[inst] >> (set - 1u)) & 1u)) {
            optixIgnoreIntersection();
            return;
        }
    }
    const bool probe = (optixGetPayload_0() & 4u) != 0;  // cameraMedium: record every boundary, pass all
    if (probe && first.volume < 0) {
        optixIgnoreIntersection();
        return;
    }
    if (!probe && !(first.materialFlags & tlx::MATERIAL_TRANSPARENT)) {
        optixTerminateRay();
        return;
    }
    const bool curve = (mesh.flags & tlx::MESH_CURVES) != 0;
    if (first.volume >= 0 && !curve) {
        // A medium boundary: its optical depth term (traceShadow). Facing as in
        // __closesthit__radiance: the world-space winding normal.
        const tlx::Volume& V = params.volumes[first.volume];
        const uint3 vi = mesh.indices[prim];
        const float3 q0 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[vi.x]);
        const float3 q1 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[vi.y]);
        const float3 q2 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[vi.z]);
        const bool entering = dot(cross(q1 - q0, q2 - q0), optixGetWorldRayDirection()) < 0.0f;
        const float th = optixGetRayTmax();
        if (V.closures >= 0 || probe) {
            const unsigned long long u = (static_cast<unsigned long long>(optixGetPayload_10()) << 32) | optixGetPayload_11();
            ShadowCrossings* sc = reinterpret_cast<ShadowCrossings*>(u);
            if (sc) {
                if (sc->n < 16) {
                    sc->t[sc->n] = th;
                    sc->volume[sc->n] = first.volume;
                    sc->instance[sc->n] = optixGetInstanceIndex();
                    sc->entering[sc->n] = entering;
                }
                ++sc->n;
            }
            if (probe) {
                optixIgnoreIntersection();
                return;
            }
        } else {
            const float3 st = (V.sigmaS + V.sigmaA) * (entering ? 1.0f : -1.0f);
            optixSetPayload_4(__float_as_uint(__uint_as_float(optixGetPayload_4()) - st.x * th));
            optixSetPayload_5(__float_as_uint(__uint_as_float(optixGetPayload_5()) - st.y * th));
            optixSetPayload_6(__float_as_uint(__uint_as_float(optixGetPayload_6()) - st.z * th));
            optixSetPayload_7(__float_as_uint(__uint_as_float(optixGetPayload_7()) + st.x));
            optixSetPayload_8(__float_as_uint(__uint_as_float(optixGetPayload_8()) + st.y));
            optixSetPayload_9(__float_as_uint(__uint_as_float(optixGetPayload_9()) + st.z));
        }
        if (first.materialFlags & tlx::MATERIAL_VOLUME_BOUNDARY) {
            optixIgnoreIntersection();  // no surface: not a transparent bounce (Cycles)
            return;
        }
    }
    const float2 bc = curve ? make_float2(0.0f, 0.0f) : optixGetTriangleBarycentrics();
    const float w = 1.0f - bc.x - bc.y;
    float2 uv = make_float2(0.0f, 0.0f);
    if (mesh.cornerUVs) {
        const float2 t0 = mesh.cornerUVs[prim * 3 + 0], t1 = mesh.cornerUVs[prim * 3 + 1], t2 = mesh.cornerUVs[prim * 3 + 2];
        uv = make_float2(w * t0.x + bc.x * t1.x + bc.y * t2.x, w * t0.y + bc.x * t1.y + bc.y * t2.y);
    }
    float4 r[tlx::NODE_REGISTERS];
    if (first.program >= 0) {
        NodeCtx ctx;
        ctx.uv = uv;
        if (curve) {
            ctx.objectPos = optixTransformPointFromWorldToObjectSpace(
                optixGetWorldRayOrigin() + optixGetWorldRayDirection() * optixGetRayTmax());
            const float u = (mesh.flags & tlx::MESH_RIBBON) ? __uint_as_float(optixGetAttribute_0())
                                                            : optixGetCurveParameter();
            ctx.curve = curveInfoAt(mesh, prim, u);
        } else {
            const uint3 tri = mesh.indices[prim];
            ctx.objectPos = w * mesh.vertices[tri.x] + bc.x * mesh.vertices[tri.y] + bc.y * mesh.vertices[tri.z];
        }
        if (mesh.cornerRest)
            ctx.restOffset = w * mesh.cornerRest[prim * 3] + bc.x * mesh.cornerRest[prim * 3 + 1]
                           + bc.y * mesh.cornerRest[prim * 3 + 2] - ctx.objectPos;
        ctx.rayFlags = tlx::NODE_RAY_SHADOW;
        ctx.depth = 1;
        ctx.transparentDepth = 0;
        const float3 dir = optixGetWorldRayDirection();
        ctx.rayLength = optixGetRayTmax();
        ctx.position = optixGetWorldRayOrigin() + dir * ctx.rayLength;
        ctx.incoming = normalize(dir) * -1.0f;
        ctx.normal = ctx.trueNormal = ctx.incoming;  // shadow rays: front side, approximately
        ctx.instance = optixGetInstanceIndex();
        ctx.color = cornerColor(mesh, prim, w, bc);
        runNodes<false>(first, ctx, r);  // any-hit: no tracing
    }
    float3 t = make_float3(0.0f, 0.0f, 0.0f);
    for (int i = 0; i < first.numClosures; ++i) {
        const Material& c = closureAt(base, i);
        if (c.closure == tlx::CLOSURE_TRANSPARENT)
            t += regColor(r, c.baseColorReg, c.baseColorTex, uv, c.baseColor) * closureWeight(c, r);
    }
    const float3 tint = make_float3(__uint_as_float(optixGetPayload_1()), __uint_as_float(optixGetPayload_2()),
                                    __uint_as_float(optixGetPayload_3())) * t;
    const unsigned int state = optixGetPayload_0();
    if (maxComponent(tint) < 1e-4f || (state >> 8) == 0u) {
        optixTerminateRay();  // opaque enough, or past the transparent surfaces allowed
        return;
    }
    optixSetPayload_1(__float_as_uint(tint.x));
    optixSetPayload_2(__float_as_uint(tint.y));
    optixSetPayload_3(__float_as_uint(tint.z));
    optixSetPayload_0((state - 256u) | ((first.materialFlags & tlx::MATERIAL_LIGHT_PATH) ? 2u : 0u));
    optixIgnoreIntersection();
}

extern "C" __global__ void __miss__shadow()
{
    optixSetPayload_0(optixGetPayload_0() | 1u);
}

// Hair (round Catmull-Rom curves): as Cycles' curve_shader_setup for thick curves
// (geom/curve_intersect.h). The normal points from the curve's centre line at the hit's
// curve parameter to the hit; it is the geometric normal too.
TLX_FN void curveHit(HitInfo* hit, const tlx::MeshRecord& mesh, unsigned int prim)
{
    float4 k[4];
    optixGetCatmullRomVertexData(k);
    const float u = optixGetCurveParameter();
    // Uniform Catmull-Rom basis and its derivative (Cycles' catmull_rom_basis_eval/_derivative).
    const float u2 = u * u, u3 = u2 * u;
    const float b0 = 0.5f * (-u3 + 2.0f * u2 - u), b1 = 0.5f * (3.0f * u3 - 5.0f * u2 + 2.0f),
                b2 = 0.5f * (-3.0f * u3 + 4.0f * u2 + u), b3 = 0.5f * (u3 - u2);
    const float d0 = 0.5f * (-3.0f * u2 + 4.0f * u - 1.0f), d1 = 0.5f * (9.0f * u2 - 10.0f * u),
                d2 = 0.5f * (-9.0f * u2 + 8.0f * u + 1.0f), d3 = 0.5f * (3.0f * u2 - 2.0f * u);
    const float3 p0 = make_float3(k[0].x, k[0].y, k[0].z), p1 = make_float3(k[1].x, k[1].y, k[1].z),
                 p2 = make_float3(k[2].x, k[2].y, k[2].z), p3 = make_float3(k[3].x, k[3].y, k[3].z);
    const float3 centre = b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3;
    const float3 dPdu = d0 * p0 + d1 * p1 + d2 * p2 + d3 * p3;

    const float3 dir = optixGetWorldRayDirection();
    hit->t = optixGetRayTmax();
    hit->position = optixGetWorldRayOrigin() + dir * hit->t;
    hit->incoming = normalize(dir) * -1.0f;
    const float3 pObj = optixTransformPointFromWorldToObjectSpace(hit->position);
    const float3 d = pObj - centre;
    float3 n = dot(d, d) > 0.0f ? normalize(optixTransformNormalFromObjectToWorldSpace(d)) : hit->incoming;
    hit->geometricNormal = hit->shadingNormal = hit->smoothNormal = n;
    hit->area = 0.0f;  // curves are not light-sampled (as Cycles)
    hit->terminatorUp = hit->terminatorDown = make_float3(0.0f, 0.0f, 0.0f);
    hit->uv = make_float2(0.0f, 0.0f);
    hit->material = mesh.triMaterials ? mesh.triMaterials[prim] : 0u;
    hit->color = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    hit->dpdu = optixTransformVectorFromObjectToWorldSpace(dPdu);
    hit->dpdv = cross(hit->dpdu, n);
    hit->objectPos = hit->restPos = pObj;
    hit->restPlane = make_float3(0.0f, 0.0f, 0.0f);
    hit->undispNormal = make_float3(0.0f, 0.0f, 0.0f);
    hit->undispPos = hit->position;
    hit->mesh = optixGetInstanceId();
    float m[12];
    optixGetWorldToObjectTransformMatrix(m);
    hit->worldToObject[0] = make_float3(m[0], m[1], m[2]);
    hit->worldToObject[1] = make_float3(m[4], m[5], m[6]);
    hit->worldToObject[2] = make_float3(m[8], m[9], m[10]);
    hit->frontFacing = dot(n, dir) < 0.0f;
    hit->instance = optixGetInstanceIndex();
    hit->curve = curveInfoAt(mesh, prim, u);
    hit->hit = 1;
}

// Rounded ribbons, Cycles' default hair shape: per Catmull-Rom segment, N quads facing the
// ray. Ported from Cycles' ribbon_intersect and ribbon_intersect_quad (geom/curve_intersect.h,
// Apache-2.0, adapted there from Embree).
struct Key4 {
    float3 p;
    float w;
};

TLX_FN Key4 crEval(const Key4 c[4], float u)
{
    const float t = u, s = 1.0f - u;
    const float n0 = -t * s * s, n1 = 2.0f + t * t * (3.0f * t - 5.0f), n2 = 2.0f + s * s * (3.0f * s - 5.0f),
                n3 = -s * t * t;
    return {0.5f * (c[0].p * n0 + c[1].p * n1 + c[2].p * n2 + c[3].p * n3),
            0.5f * (c[0].w * n0 + c[1].w * n1 + c[2].w * n2 + c[3].w * n3)};
}

TLX_FN float3 crDerivative(const Key4 c[4], float u)
{
    const float t = u, s = 1.0f - u;
    const float n0 = -s * s + 2.0f * s * t, n1 = 2.0f * t * (3.0f * t - 5.0f) + 3.0f * t * t,
                n2 = 2.0f * s * (3.0f * t + 2.0f) - 3.0f * s * s, n3 = -2.0f * s * t + t * t;
    return 0.5f * (c[0].p * n0 + c[1].p * n1 + c[2].p * n2 + c[3].p * n3);
}

// Curves Info at curve parameter u of segment prim (as Cycles): the intercept interpolated
// between the segment's keys, the curve's length and random, and the thickness: twice the
// linearly interpolated radius, scaled as curve_thickness by the object transform.
TLX_FN float4 curveInfoAt(const tlx::MeshRecord& mesh, unsigned int prim, float u)
{
    const float4* pts = reinterpret_cast<const float4*>(mesh.vertices);
    const unsigned int first = reinterpret_cast<const unsigned int*>(mesh.indices)[prim];
    const float4 k0 = pts[first + 1], k1 = pts[first + 2];
    const float r = 2.0f * ((k1.w - k0.w) * u + k0.w) * 0.57735027f;  // / sqrt(3)
    const float thickness = length(optixTransformVectorFromObjectToWorldSpace(make_float3(r, r, r)));
    if (!mesh.curveInfo)
        return make_float4(0.0f, 0.0f, 0.0f, thickness);
    const float4 a = mesh.curveInfo[first + 1], b = mesh.curveInfo[first + 2];
    return make_float4(a.x + (b.x - a.x) * u, a.y, a.z, thickness);
}

TLX_FN void ribbonKeys(const tlx::MeshRecord& mesh, unsigned int prim, Key4 c[4])
{
    const float4* pts = reinterpret_cast<const float4*>(mesh.vertices);
    const unsigned int first = reinterpret_cast<const unsigned int*>(mesh.indices)[prim];
    for (int i = 0; i < 4; ++i) {
        const float4 k = pts[first + i];
        c[i] = {make_float3(k.x, k.y, k.z), k.w};
    }
}

// A quad v0..v3 in ray space (ray along +z from the origin), back faces culled, split into
// v0,v1,v3 and v2,v3,v1 by the edge v1,v2.
TLX_FN bool ribbonQuad(float tmin, float tmax, float3 va, float3 vb, float3 vc, float3 vd, float& uo, float& vo,
                       float& to)
{
    const float3 D = make_float3(0.0f, 0.0f, 1.0f);
    const float WW = dot(cross(vd, vb - vd), D);
    const float3 v0 = WW <= 0.0f ? va : vc, v1 = WW <= 0.0f ? vb : vd, v2 = WW <= 0.0f ? vd : vb;
    const float3 e0 = v2 - v0, e1 = v0 - v1;
    const float U = dot(cross(v0, e0), D), V = dot(cross(v1, e1), D);
    if (!(fmaxf(U, V) <= 0.0f))
        return false;
    const float3 Ng = cross(e1, e0);
    const float den = dot(Ng, D);
    const float rcpDen = 1.0f / den;
    const float t = rcpDen * dot(v0, Ng);
    if (!(t >= tmin && t <= tmax) || !(den != 0.0f))
        return false;
    to = t;
    uo = WW <= 0.0f ? U * rcpDen : 1.0f - U * rcpDen;
    vo = WW <= 0.0f ? V * rcpDen : 1.0f - V * rcpDen;
    return true;
}

extern "C" __global__ void __intersection__curve_ribbon()
{
    const tlx::MeshRecord& mesh = params.meshes[optixGetInstanceId()];
    const unsigned int prim = optixGetPrimitiveIndex();
    const int N = int(mesh.flags >> tlx::MESH_RIBBON_SHIFT);
    Key4 c[4];
    ribbonKeys(mesh, prim, c);
    const float3 org = optixGetObjectRayOrigin(), rayD = optixGetObjectRayDirection();
    const float invLen = 1.0f / length(rayD);
    // Ray space: x, y across the ray, z along it scaled by 1 / |D| (t stays the ray's t).
    const float3 D = rayD * invLen;
    const float3 dx0 = make_float3(0.0f, D.z, -D.y), dx1 = make_float3(-D.z, 0.0f, D.x);
    const float3 sx = normalize(dot(dx0, dx0) > dot(dx1, dx1) ? dx0 : dx1);
    const float3 sy = normalize(cross(D, sx));
    const float3 sz = D * invLen;
    float mx = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float3 q = c[i].p - org;
        c[i].p = make_float3(dot(sx, q), dot(sy, q), dot(sz, q));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(c[i].p.x), fabsf(c[i].p.y)), fmaxf(fabsf(c[i].p.z), fabsf(c[i].w))));
    }
    const float eps = 4.0f * 1.1920929e-7f * mx;
    const float step = 1.0f / float(N);
    const float tmin = optixGetRayTmin();
    float tmax = optixGetRayTmax();

    Key4 p0 = crEval(c, 0.0f);
    float3 d0 = crDerivative(c, 0.0f);
    if (fmaxf(fmaxf(fabsf(d0.x), fabsf(d0.y)), fabsf(d0.z)) < eps)
        d0 = crEval(c, step).p - p0.p;
    float3 wn0 = normalize(make_float3(d0.y, -d0.x, 0.0f)) * p0.w;
    for (int i = 0; i < N; ++i) {
        const float u = i * step;
        const Key4 p1 = crEval(c, u + step);
        // Cylinder culling in the ray's xy plane.
        const float2 a = make_float2(p0.p.x, p0.p.y), dp = make_float2(p1.p.x - a.x, p1.p.y - a.y);
        const float num = dp.x * a.y - dp.y * a.x, r = fmaxf(p0.w, p1.w);
        const bool near = num * num <= r * r * (dp.x * dp.x + dp.y * dp.y);
        float3 d1 = crDerivative(c, u + step);
        if (fmaxf(fmaxf(fabsf(d1.x), fabsf(d1.y)), fabsf(d1.z)) < eps)
            d1 = p1.p - p0.p;
        const float3 wn1 = normalize(make_float3(d1.y, -d1.x, 0.0f)) * p1.w;
        float vu, vv, vt;
        if (near && ribbonQuad(tmin, tmax, p0.p + wn0, p1.p + wn1, p1.p - wn1, p0.p - wn0, vu, vv, vt)) {
            // Self intersections ignored, as Cycles (avoidance factor 2).
            const float rr = p0.w + (p1.w - p0.w) * vu;
            if (vt > 2.0f * rr * invLen) {
                optixReportIntersection(vt, 0u, __float_as_uint(u + vu * step), __float_as_uint(2.0f * vv - 1.0f));
                return;
            }
        }
        p0 = p1;
        wn0 = wn1;
    }
}

// As Cycles' curve_shader_setup for ribbons: a rounded normal from the hit's place across
// the strip; the geometric normal faces the ray.
TLX_FN void ribbonHit(HitInfo* hit, const tlx::MeshRecord& mesh, unsigned int prim)
{
    Key4 c[4];
    ribbonKeys(mesh, prim, c);
    const float u = __uint_as_float(optixGetAttribute_0());
    const float sine = __uint_as_float(optixGetAttribute_1());
    const float3 dir = optixGetWorldRayDirection();
    hit->t = optixGetRayTmax();
    hit->position = optixGetWorldRayOrigin() + dir * hit->t;
    hit->incoming = normalize(dir) * -1.0f;
    const float3 dPdu = crDerivative(c, u);
    const float3 Dobj = normalize(optixTransformVectorFromWorldToObjectSpace(dir));
    const float3 tangent = normalize(dPdu);
    const float3 bitangent = normalize(cross(tangent, Dobj * -1.0f));
    const float cosine = sqrtf(fmaxf(1.0f - sine * sine, 0.0f));
    const float3 nObj = normalize(bitangent * sine - normalize(cross(tangent, bitangent)) * cosine);
    hit->shadingNormal = hit->smoothNormal = normalize(optixTransformNormalFromObjectToWorldSpace(nObj));
    // Cycles' geometric normal here is the incoming direction, but its BSDFs use the smooth
    // normal on curves instead ("the geometric normal gives too much darkening otherwise",
    // closure/bsdf.h); Mirage's hemisphere tests read geometricNormal, so it is the smooth one.
    hit->geometricNormal = hit->shadingNormal;
    hit->area = 0.0f;
    hit->terminatorUp = hit->terminatorDown = make_float3(0.0f, 0.0f, 0.0f);
    hit->uv = make_float2(0.0f, 0.0f);
    hit->material = mesh.triMaterials ? mesh.triMaterials[prim] : 0u;
    hit->color = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    hit->dpdu = optixTransformVectorFromObjectToWorldSpace(dPdu);
    hit->dpdv = cross(hit->dpdu, hit->incoming);
    hit->objectPos = hit->restPos = optixTransformPointFromWorldToObjectSpace(hit->position);
    hit->restPlane = make_float3(0.0f, 0.0f, 0.0f);
    hit->undispNormal = make_float3(0.0f, 0.0f, 0.0f);
    hit->undispPos = hit->position;
    hit->mesh = optixGetInstanceId();
    float m[12];
    optixGetWorldToObjectTransformMatrix(m);
    hit->worldToObject[0] = make_float3(m[0], m[1], m[2]);
    hit->worldToObject[1] = make_float3(m[4], m[5], m[6]);
    hit->worldToObject[2] = make_float3(m[8], m[9], m[10]);
    hit->frontFacing = 1;
    hit->instance = optixGetInstanceIndex();
    hit->curve = curveInfoAt(mesh, prim, u);
    hit->hit = 1;
}

extern "C" __global__ void __closesthit__radiance()
{
    HitInfo* hit = payloadPointer<HitInfo>();
    const tlx::MeshRecord& mesh = params.meshes[optixGetInstanceId()];
    const unsigned int prim = optixGetPrimitiveIndex();
    if (mesh.flags & tlx::MESH_RIBBON) {
        ribbonHit(hit, mesh, prim);
        return;
    }
    if (mesh.flags & tlx::MESH_CURVES) {
        curveHit(hit, mesh, prim);
        return;
    }
    const float2 b = optixGetTriangleBarycentrics();
    const float w = 1.0f - b.x - b.y;

    const uint3 tri = mesh.indices[prim];
    const float3 p0 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[tri.x]);
    const float3 p1 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[tri.y]);
    const float3 p2 = optixTransformPointFromObjectToWorldSpace(mesh.vertices[tri.z]);
    hit->position = w * p0 + b.x * p1 + b.y * p2;

    const float3 cr = cross(p1 - p0, p2 - p0);
    hit->area = 0.5f * length(cr);
    hit->triangle[0] = p0;
    hit->triangle[1] = p1;
    hit->triangle[2] = p2;
    const float3 ng = normalize(cr);
    const float3 nObj = w * mesh.cornerNormals[prim * 3 + 0]
                      + b.x * mesh.cornerNormals[prim * 3 + 1]
                      + b.y * mesh.cornerNormals[prim * 3 + 2];
    hit->geometricNormal = ng;
    {
        // As Cycles' shadow_ray_smooth_surface_offset (light/sample.h): a parabolic lift of
        // the triangle by its corner normals, bounded by the local linear envelope.
        const float3 V0 = mesh.vertices[tri.x], V1 = mesh.vertices[tri.y], V2 = mesh.vertices[tri.z];
        const float3 N0 = mesh.cornerNormals[prim * 3 + 0], N1 = mesh.cornerNormals[prim * 3 + 1],
                     N2 = mesh.cornerNormals[prim * 3 + 2];
        const float u = w, v = b.x, s = b.y;
        const float3 P = V0 * u + V1 * v + V2 * s;
        const float a = dot(N2 - N0, V0 - V2), bb = dot(N2 - N1, V1 - V2), c = dot(N1 - N0, V1 - V0);
        const float h = a * u * (u - 1.0f) + (a + bb + c) * u * v + bb * v * (v - 1.0f);
        float h0 = fmaxf(fmaxf(dot(V1 - V0, N0), dot(V2 - V0, N0)), 0.0f);
        float h1 = fmaxf(fmaxf(dot(V0 - V1, N1), dot(V2 - V1, N1)), 0.0f);
        float h2 = fmaxf(fmaxf(dot(V0 - V2, N2), dot(V1 - V2, N2)), 0.0f);
        const float up = fmaxf(fminf(fminf(fmaxf(dot(V0 - P, N0) + h0, 0.0f), fmaxf(dot(V1 - P, N1) + h1, 0.0f)),
                                     fmaxf(dot(V2 - P, N2) + h2, 0.0f)), h * 0.5f);
        h0 = fmaxf(fmaxf(dot(V0 - V1, N0), dot(V0 - V2, N0)), 0.0f);
        h1 = fmaxf(fmaxf(dot(V1 - V0, N1), dot(V1 - V2, N1)), 0.0f);
        h2 = fmaxf(fmaxf(dot(V2 - V0, N2), dot(V2 - V1, N2)), 0.0f);
        const float down = fminf(-fminf(fminf(fmaxf(dot(P - V0, N0) + h0, 0.0f), fmaxf(dot(P - V1, N1) + h1, 0.0f)),
                                        fmaxf(dot(P - V2, N2) + h2, 0.0f)), h * 0.5f);
        const float3 nWorld = optixTransformVectorFromObjectToWorldSpace(nObj);  // normal x scale, as Cycles
        hit->terminatorUp = nWorld * up;
        hit->terminatorDown = nWorld * down;
    }
    hit->shadingNormal = dot(nObj, nObj) > 1e-12f
        ? normalize(optixTransformNormalFromObjectToWorldSpace(nObj)) : ng;
    hit->smoothNormal = hit->shadingNormal;
    if (mesh.flags & tlx::MESH_ROUND)  // one normal, as Cycles' curves and points (winding kept)
        hit->geometricNormal = dot(hit->shadingNormal, ng) < 0.0f ? -hit->shadingNormal : hit->shadingNormal;
    if (mesh.cornerUVs) {
        const float2 t0 = mesh.cornerUVs[prim * 3 + 0];
        const float2 t1 = mesh.cornerUVs[prim * 3 + 1];
        const float2 t2 = mesh.cornerUVs[prim * 3 + 2];
        hit->uv = make_float2(w * t0.x + b.x * t1.x + b.y * t2.x, w * t0.y + b.x * t1.y + b.y * t2.y);
    } else {
        hit->uv = make_float2(0.0f, 0.0f);
    }
    hit->material = mesh.triMaterials ? mesh.triMaterials[prim] : 0u;
    hit->color = cornerColor(mesh, prim, w, b);
    hit->dpdu = hit->dpdv = make_float3(0.0f, 0.0f, 0.0f);
    if (mesh.cornerUVs) {
        const float2 u0 = mesh.cornerUVs[prim * 3 + 0];
        const float2 d1 = make_float2(mesh.cornerUVs[prim * 3 + 1].x - u0.x, mesh.cornerUVs[prim * 3 + 1].y - u0.y);
        const float2 d2 = make_float2(mesh.cornerUVs[prim * 3 + 2].x - u0.x, mesh.cornerUVs[prim * 3 + 2].y - u0.y);
        const float det = d1.x * d2.y - d1.y * d2.x;
        if (fabsf(det) > 1e-20f) {
            const float3 e1 = p1 - p0, e2 = p2 - p0;
            hit->dpdu = (e1 * d2.y - e2 * d1.y) / det;
            hit->dpdv = (e2 * d1.x - e1 * d2.x) / det;
        }
    }
    hit->objectPos = w * mesh.vertices[tri.x] + b.x * mesh.vertices[tri.y] + b.y * mesh.vertices[tri.z];
    hit->restPos = mesh.cornerRest ? w * mesh.cornerRest[prim * 3] + b.x * mesh.cornerRest[prim * 3 + 1]
                                         + b.y * mesh.cornerRest[prim * 3 + 2]
                                   : hit->objectPos;
    hit->restPlane = make_float3(0.0f, 0.0f, 0.0f);
    if (params.strokeShape && params.strokeAnchor && mesh.cornerRest) {
        const float3 c = cross(mesh.cornerRest[prim * 3 + 1] - mesh.cornerRest[prim * 3],
                               mesh.cornerRest[prim * 3 + 2] - mesh.cornerRest[prim * 3]);
        const float cc = dot(c, c);
        if (cc > 0.0f)
            hit->restPlane = c * (1.0f / sqrtf(cc));
    }
    hit->undispNormal = make_float3(0.0f, 0.0f, 0.0f);
    hit->undispPos = hit->position;
    if (mesh.cornerRestNormals) {
        const float3 nu = w * mesh.cornerRestNormals[prim * 3] + b.x * mesh.cornerRestNormals[prim * 3 + 1]
                        + b.y * mesh.cornerRestNormals[prim * 3 + 2];
        float3 nw = optixTransformNormalFromObjectToWorldSpace(nu);
        if (dot(nw, nw) > 0.0f) {
            nw = normalize(nw);
            hit->undispNormal = normalize(nw);  // unflipped, as smoothNormal
            hit->undispPos = optixTransformPointFromObjectToWorldSpace(hit->restPos);
        }
    }
    hit->mesh = optixGetInstanceId();
    float m[12];
    optixGetWorldToObjectTransformMatrix(m);
    hit->worldToObject[0] = make_float3(m[0], m[1], m[2]);
    hit->worldToObject[1] = make_float3(m[4], m[5], m[6]);
    hit->worldToObject[2] = make_float3(m[8], m[9], m[10]);
    hit->frontFacing = dot(hit->geometricNormal, optixGetWorldRayDirection()) < 0.0f;
    hit->instance = optixGetInstanceIndex();
    hit->incoming = normalize(optixGetWorldRayDirection()) * -1.0f;
    hit->t = optixGetRayTmax();
    hit->curve = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    hit->hit = 1;
}
