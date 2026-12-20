// Portions ported from Cycles (intern/cycles/kernel/closure/bsdf_microfacet.h,
// closure/bsdf_util.h): see THIRD_PARTY_NOTICES.md.
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-License-Identifier: Apache-2.0
// Principled BSDF subset for device code. All directions are in the local
// shading frame (z = shading normal, facing the outgoing direction wo).
#pragma once
#include "shared.h"
#include "vec_math.h"

constexpr float TLX_MIN_ALPHA = 1e-4f;

TLX_FN float luminance(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
TLX_FN float3 lerp3(float3 a, float3 b, float t) { return a + (b - a) * t; }
TLX_FN float3 one3() { return make_float3(1.0f, 1.0f, 1.0f); }
TLX_FN float3 clamp01(float3 c)
{
    return make_float3(fminf(fmaxf(c.x, 0.0f), 1.0f), fminf(fmaxf(c.y, 0.0f), 1.0f),
                       fminf(fmaxf(c.z, 0.0f), 1.0f));
}
TLX_FN float roughnessToAlpha(float r) { return fmaxf(r * r, TLX_MIN_ALPHA); }

// --- GGX microfacet -----------------------------------------------------------

TLX_FN float ggxD(float3 h, float a2)
{
    // sin^2 + a2 cos^2, written without the cancellation of cos^2 (a2 - 1) + 1.
    const float d = h.x * h.x + h.y * h.y + a2 * h.z * h.z;
    return a2 / (TLX_PI * d * d);
}

TLX_FN float ggxLambda(float3 w, float a2)
{
    const float c2 = w.z * w.z;
    if (c2 >= 1.0f)
        return 0.0f;
    const float t2 = (1.0f - c2) / fmaxf(c2, 1e-12f);
    return 0.5f * (sqrtf(1.0f + a2 * t2) - 1.0f);
}

// Anisotropic GGX (alpha ax along the frame's tangent x, ay along y), as Cycles.
TLX_FN float ggxDA(float3 h, float ax, float ay)
{
    const float x = h.x / ax, y = h.y / ay;
    const float d = x * x + y * y + h.z * h.z;
    return 1.0f / (TLX_PI * ax * ay * d * d);
}

TLX_FN float ggxLambdaA(float3 w, float ax, float ay)
{
    const float c2 = w.z * w.z;
    const float s = (ax * ax * w.x * w.x + ay * ay * w.y * w.y) / fmaxf(c2, 1e-12f);
    return 0.5f * (sqrtf(1.0f + s) - 1.0f);
}

// Visible-normal sampling (Heitz 2018). wo.z > 0.
TLX_FN float3 sampleVNDF(float3 wo, float alpha, float u1, float u2, float alphaY = -1.0f)
{
    const float ay = alphaY > 0.0f ? alphaY : alpha;
    const float3 vh = normalize(make_float3(alpha * wo.x, ay * wo.y, wo.z));
    const float lensq = vh.x * vh.x + vh.y * vh.y;
    const float3 t1 = lensq > 0.0f ? make_float3(-vh.y, vh.x, 0.0f) * rsqrtf(lensq) : make_float3(1.0f, 0.0f, 0.0f);
    const float3 t2 = cross(vh, t1);
    const float r = sqrtf(u1);
    const float phi = 2.0f * TLX_PI * u2;
    const float p1 = r * cosf(phi);
    float p2 = r * sinf(phi);
    const float s = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * sqrtf(fmaxf(0.0f, 1.0f - p1 * p1)) + s * p2;
    const float3 nh = t1 * p1 + t2 * p2 + vh * sqrtf(fmaxf(0.0f, 1.0f - p1 * p1 - p2 * p2));
    return normalize(make_float3(alpha * nh.x, ay * nh.y, fmaxf(1e-6f, nh.z)));
}

TLX_FN float3 reflect(float3 wo, float3 h) { return h * (2.0f * dot(wo, h)) - wo; }

// eta = n_transmitted / n_incident. Returns false on total internal reflection.
TLX_FN bool refract(float3 wo, float3 h, float eta, float3& wi)
{
    const float cosI = dot(wo, h);
    const float sin2T = (1.0f - cosI * cosI) / (eta * eta);
    if (sin2T >= 1.0f)
        return false;
    const float cosT = sqrtf(1.0f - sin2T);
    wi = normalize(-wo / eta + h * (cosI / eta - cosT));
    return true;
}

TLX_FN float fresnelDielectric(float cosI, float eta)
{
    cosI = fminf(fmaxf(cosI, 0.0f), 1.0f);
    const float sin2T = (1.0f - cosI * cosI) / (eta * eta);
    if (sin2T >= 1.0f)
        return 1.0f;
    const float cosT = sqrtf(1.0f - sin2T);
    const float rs = (cosI - eta * cosT) / (cosI + eta * cosT);
    const float rp = (eta * cosI - cosT) / (eta * cosI + cosT);
    return 0.5f * (rs * rs + rp * rp);
}

TLX_FN float f0FromIor(float eta)
{
    const float f = (eta - 1.0f) / (eta + 1.0f);
    return f * f;
}

TLX_FN float iorFromF0(float f0)
{
    const float s = sqrtf(fminf(fmaxf(f0, 0.0f), 0.9999f));
    return (1.0f + s) / (1.0f - s);
}

// Schlick with the F82 tint term (Hoffman 2023), as Blender's Principled metal.
TLX_FN float3 fresnelF82(float3 f0, float3 tint, float c, float3& a)
{
    constexpr float muBar = 1.0f / 7.0f;
    const float oneMinus = 1.0f - muBar;
    const float pow5Bar = oneMinus * oneMinus * oneMinus * oneMinus * oneMinus;
    const float3 schlickBar = f0 + (one3() - f0) * pow5Bar;
    a = schlickBar * (one3() - tint) / (muBar * pow5Bar * oneMinus);
    const float m = 1.0f - fminf(fmaxf(c, 0.0f), 1.0f);
    const float m5 = m * m * m * m * m;
    return clamp01(f0 + (one3() - f0) * m5 - a * (c * m5 * m));
}

// --- Albedo tables --------------------------------------------------------------

TLX_FN float tableAxis(float x, int n, int& i0)
{
    const float f = fminf(fmaxf(x, 0.0f), 1.0f) * float(n - 1);
    i0 = min(int(f), n - 2);
    return f - float(i0);
}

TLX_FN float lookup2(const float* t, int n, float r, float mu)
{
    int ri, mi;
    const float fr = tableAxis(r, n, ri), fm = tableAxis(mu, n, mi);
    const float a = t[ri * n + mi] * (1.0f - fm) + t[ri * n + mi + 1] * fm;
    const float b = t[(ri + 1) * n + mi] * (1.0f - fm) + t[(ri + 1) * n + mi + 1] * fm;
    return a * (1.0f - fr) + b * fr;
}

TLX_FN float lookup1(const float* t, int n, float r)
{
    int ri;
    const float fr = tableAxis(r, n, ri);
    return t[ri] * (1.0f - fr) + t[ri + 1] * fr;
}

// e in [0, 1] maps eta 1..3 (or 1/eta for the exit table).
TLX_FN float lookup3(const float* t, int n, float e, float r, float mu)
{
    int ei;
    const float fe = tableAxis(e, n, ei);
    const float a = lookup2(t + ei * n * n, n, r, mu);
    const float b = lookup2(t + (ei + 1) * n * n, n, r, mu);
    return a * (1.0f - fe) + b * fe;
}

TLX_FN float etaAxis(float etaAboveOne) { return (etaAboveOne - 1.0f) * 0.5f; }

// --- Sheen (Zeltner, Burley and Chiang 2022: an LTC per view angle and roughness) ---

#include "sheen_table.h"

// Linear in x within a row, as Cycles' lookup_table_read.
TLX_FN float sheenRow(int row, float x)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f) * 31.0f;
    const int i = min(int(x), 31), n = min(i + 1, 31);
    const float t = x - float(i);
    return TLX_SHEEN_LTC[row * 32 + i] * (1.0f - t) + TLX_SHEEN_LTC[row * 32 + n] * t;
}

// Table k (0 a, 1 b, 2 albedo) at cos x and roughness y, as Cycles' lookup_table_read_2D.
TLX_FN float sheenTable(int k, float x, float y)
{
    y = fminf(fmaxf(y, 0.0f), 1.0f) * 31.0f;
    const int j = min(int(y), 31), n = min(j + 1, 31);
    const float t = y - float(j);
    const float d0 = sheenRow(k * 32 + j, x);
    return t == 0.0f ? d0 : d0 * (1.0f - t) + sheenRow(k * 32 + n, x) * t;
}

// --- Principled closure -----------------------------------------------------------

struct ShadingParams {
    float3 baseColor;
    float3 specularTint;
    float roughness;
    float metallic;
    float transmission;
    float ior;
    float specularIorLevel;
    int flags;
    bool frontFacing;
    bool translucent;   // Translucent BSDF: diffuse transmission of baseColor only
    float coatWeight, coatRoughness, coatIor;
    float3 coatTint;
    float3 coatNormal;  // world, unflipped (Coat Normal); zero = the shading normal
    float sheenWeight, sheenRoughness;
    float3 sheenTint;
    float anisotropic;  // > 0 only with a tangent
    float3 tangent;     // world, perpendicular to the shading normal; zero = none
    float subsurface;   // share of the diffuse base scattered below the surface
    float3 sssRadius;
    float sssAnisotropy, sssIor;
    int sssMethod;
    float cauchyB;  // dispersion (Material::cauchyB); ior is the path's wavelength's once applied
};

struct Bsdf {
    float alpha2, alpha;
    float3 diffuseWeight;
    float3 specScale;   // dielectric layer: (1-m)(1-t) * energy compensation
    float3 specF0;      // tinted normal-incidence reflectance
    float specF0Real;
    float specEta;
    float3 metalScale;
    float3 metalF0, metalTint;
    bool metalConstant;
    float glassScale;
    float3 glassReflTint, glassTransTint;
    float glassEta;     // n_t / n_i on this side
    float pDiffuse, pSpec, pMetal, pGlass, pTranslucent;
    float3 translucentWeight;
    float3 diffuseUnder;  // diffuse weight without the specular layer's share taken
    bool aniso;
    float ax, ay;       // anisotropic alphas of the specular and metal lobes
    float coatScale, coatEta, coatAlpha2, coatAlpha, pCoat;
    float3 sheenWeight;     // sheen weight * tint * albedo; zero = no sheen
    float sheenA, sheenB, pSheen;
    bool valid;
    bool bumped;        // shading normal perturbed by a normal or bump map
    float3 smoothN;     // the unperturbed normal, local to the shading frame
    float3 diffN;       // the diffuse lobe's normal, local: Cycles bends only glossy normals
    float3 coatN;       // the coat's normal, local (Coat Normal)
    float3 sheenN;      // the sheen's normal, local: base and coat normals by Coat Weight
    float3 sssWeight;   // subsurface entry weight (random walk); zero = none
    float sssFrac, pSSS;
};

TLX_FN float3 kullaContyScale(float3 favg, float e, float eavg)
{
    const float3 fms = favg * eavg / (one3() - favg * (1.0f - eavg));
    return one3() + fms * ((1.0f - e) / fmaxf(e, 1e-4f));
}

// The coat's frame around its normal n (local to the shading frame).
TLX_FN void coatFrame(float3 n, float3& t, float3& s)
{
    const float3 a = fabsf(n.x) > 0.9f ? make_float3(0.0f, 1.0f, 0.0f) : make_float3(1.0f, 0.0f, 0.0f);
    t = normalize(cross(a, n));
    s = cross(n, t);
}

// muC: the outgoing cosine to the coat's normal (Coat Normal), < 0 = muO; muS the same for the sheen's.
TLX_FN Bsdf setupBsdf(const ShadingParams& sp, float muO, const float* tables, float muC = -1.0f, float muS = -1.0f)
{
    Bsdf b;
    b.alpha = roughnessToAlpha(sp.roughness);
    b.alpha2 = b.alpha * b.alpha;
    const float r = sp.roughness;
    const float mu = fmaxf(muO, 1e-3f);
    const float m = fminf(fmaxf(sp.metallic, 0.0f), 1.0f);
    const float t = fminf(fmaxf(sp.transmission, 0.0f), 1.0f);
    const float e1 = lookup2(tables + tlx::TABLE_GGX_E, tlx::TABLE_GGX_N, r, mu);
    const float eavg = lookup1(tables + tlx::TABLE_GGX_EAVG, tlx::TABLE_GGX_N, r);

    // Dielectric specular layer over diffuse.
    float etaSpec = fmaxf(sp.ior, 1.0f);
    if (sp.specularIorLevel != 0.5f)
        etaSpec = iorFromF0(f0FromIor(etaSpec) * 2.0f * fmaxf(sp.specularIorLevel, 0.0f));
    etaSpec = fminf(etaSpec, 3.0f);
    b.specEta = etaSpec;
    b.specF0Real = f0FromIor(etaSpec);
    b.specF0 = sp.specularTint * b.specF0Real;
    const float eReal = lookup3(tables + tlx::TABLE_SPEC, tlx::TABLE_3D_N, etaAxis(etaSpec), r, mu);
    const float3 eTinted = b.specF0 * e1
        + (one3() - b.specF0) * ((eReal - b.specF0Real * e1) / fmaxf(1.0f - b.specF0Real, 1e-4f));
    const float3 favgSpec = b.specF0 + (one3() - b.specF0) * (1.0f / 21.0f);
    const float3 kSpec = kullaContyScale(favgSpec, e1, eavg);
    const float3 specAlbedo = clamp01(eTinted * kSpec);
    const float dielectric = (1.0f - m) * (1.0f - t);
    b.specScale = kSpec * dielectric;
    b.diffuseWeight = sp.baseColor * (one3() - specAlbedo) * dielectric;
    b.diffuseUnder = sp.baseColor * dielectric;

    // Metal.
    b.metalF0 = sp.baseColor;
    b.metalTint = sp.specularTint;
    b.metalConstant = (sp.flags & tlx::MAT_CONSTANT_METAL_FRESNEL) != 0;
    float3 favgMetal;
    if (b.metalConstant) {
        favgMetal = b.metalF0;
    } else {
        float3 a;
        fresnelF82(b.metalF0, b.metalTint, 1.0f, a);
        favgMetal = b.metalF0 + (one3() - b.metalF0) * (1.0f / 21.0f) - a * (1.0f / 126.0f);
    }
    b.metalScale = kullaContyScale(clamp01(favgMetal), e1, eavg) * m;

    // Glass: compensate the single-scattering energy loss of rough refraction.
    const float ior = fmaxf(sp.ior, 1e-3f);
    b.glassEta = sp.frontFacing ? ior : 1.0f / ior;
    float eGlass;
    if (fabsf(b.glassEta - 1.0f) < 1e-4f)
        eGlass = 1.0f;  // IOR 1: a straight pass-through of weight 1 (as Cycles samples, and tabulates, it)
    else if (b.glassEta >= 1.0f)
        eGlass = lookup3(tables + tlx::TABLE_GLASS_IN, tlx::TABLE_3D_N, etaAxis(fminf(b.glassEta, 3.0f)), r, mu);
    else
        eGlass = lookup3(tables + tlx::TABLE_GLASS_OUT, tlx::TABLE_3D_N, etaAxis(fminf(1.0f / b.glassEta, 3.0f)), r, mu);
    b.glassScale = (1.0f - m) * t / fmaxf(eGlass, 0.05f);
    b.glassReflTint = sp.specularTint;
    // Cycles: the Principled BSDF tints each refraction by the square root of the
    // (clamped) base colour, so that entering and leaving gives the colour; the Glass
    // BSDF tints by the colour itself.
    b.glassTransTint = (sp.flags & tlx::MAT_FULL_TRANSMISSION_TINT) ? sp.baseColor
        : make_float3(sqrtf(fminf(fmaxf(sp.baseColor.x, 0.0f), 1.0f)), sqrtf(fminf(fmaxf(sp.baseColor.y, 0.0f), 1.0f)),
                      sqrtf(fminf(fmaxf(sp.baseColor.z, 0.0f), 1.0f)));

    // Anisotropy (Cycles: aspect sqrt(1 - 0.9 a) stretches alpha along the tangent). The
    // tables keep r: sqrt(sqrt(ax ay)) = r. Glass stays isotropic.
    const float an = fminf(fmaxf(sp.anisotropic, 0.0f), 0.9999f / 0.9f);  // past 1: Glossy BSDF anisotropy (nodes.py)
    b.aniso = an > 0.0f;
    const float aspect = b.aniso ? sqrtf(1.0f - an * 0.9f) : 1.0f;
    b.ax = fmaxf(b.alpha / aspect, TLX_MIN_ALPHA);
    b.ay = fmaxf(b.alpha * aspect, TLX_MIN_ALPHA);

    // Sheen on top (Cycles' principled layering): the layers below lose its albedo.
    float3 under = one3(), underNoLoss = one3();
    float wSh = 0.0f, top = 1.0f;
    b.sheenWeight = make_float3(0.0f, 0.0f, 0.0f);
    b.sheenA = 1.0f;
    b.sheenB = 0.0f;
    const float3 sw = make_float3(fmaxf(sp.sheenWeight * sp.sheenTint.x, 0.0f), fmaxf(sp.sheenWeight * sp.sheenTint.y, 0.0f),
                                  fmaxf(sp.sheenWeight * sp.sheenTint.z, 0.0f));
    if (sp.sheenWeight > 1e-5f) {
        const float rs = fminf(fmaxf(sp.sheenRoughness, 1e-3f), 1.0f);
        const float muSheen = muS >= 0.0f ? muS : muO;
        const float a = sheenTable(0, muSheen, rs), albedo = sheenTable(2, muSheen, rs);
        if (fabsf(a) >= 1e-5f && albedo >= 1e-5f) {
            b.sheenA = a;
            b.sheenB = sheenTable(1, muSheen, rs);
            b.sheenWeight = sw * albedo;
            wSh = luminance(b.sheenWeight);
            top = fminf(fmaxf(1.0f - fmaxf(fmaxf(b.sheenWeight.x, b.sheenWeight.y), b.sheenWeight.z), 0.0f), 1.0f);
            under = underNoLoss = make_float3(top, top, top);
        }
    }

    // Coat: a GGX dielectric over everything else, which loses its albedo to it and is
    // tinted by absorption along the refracted path (Cycles' principled layering).
    float wC = 0.0f;
    b.coatScale = 0.0f;
    b.coatEta = 1.5f;
    b.coatAlpha = b.coatAlpha2 = 1.0f;
    const float cw = fmaxf(sp.coatWeight, 0.0f);
    b.coatN = b.sheenN = make_float3(0.0f, 0.0f, 1.0f);
    if (cw > 1e-5f) {
        const float mu = muC >= 0.0f ? fmaxf(muC, 1e-3f) : fmaxf(muO, 1e-3f);  // the coat's own cosine
        const float rc = fminf(fmaxf(sp.coatRoughness, 0.0f), 1.0f);
        b.coatAlpha = roughnessToAlpha(rc);
        b.coatAlpha2 = b.coatAlpha * b.coatAlpha;
        b.coatEta = fminf(fmaxf(sp.coatIor, 1.0f), 3.0f);
        const float f0 = f0FromIor(b.coatEta);
        const float e1c = lookup2(tables + tlx::TABLE_GGX_E, tlx::TABLE_GGX_N, rc, mu);
        const float eavgc = lookup1(tables + tlx::TABLE_GGX_EAVG, tlx::TABLE_GGX_N, rc);
        const float eRealC = lookup3(tables + tlx::TABLE_SPEC, tlx::TABLE_3D_N, etaAxis(b.coatEta), rc, mu);
        const float kC = kullaContyScale(make_float3(f0 + (1.0f - f0) * (1.0f / 21.0f), 0.0f, 0.0f), e1c, eavgc).x;
        const float albedo = fminf(eRealC * kC, 1.0f);
        b.coatScale = cw * kC * top;
        wC = cw * albedo * top;
        const float loss = fminf(fmaxf(1.0f - cw * albedo, 0.0f), 1.0f);
        under = under * loss;
        if (!(sp.coatTint.x == 1.0f && sp.coatTint.y == 1.0f && sp.coatTint.z == 1.0f)) {
            const float cosT = sqrtf(fmaxf(1.0f - (1.0f - mu * mu) / (b.coatEta * b.coatEta), 1e-6f));
            const float depth = 1.0f / cosT;
            const float3 tint = make_float3(powf(fmaxf(sp.coatTint.x, 0.0f), depth), powf(fmaxf(sp.coatTint.y, 0.0f), depth),
                                            powf(fmaxf(sp.coatTint.z, 0.0f), depth));
            const float3 atten = one3() + (tint - one3()) * cw;
            underNoLoss = underNoLoss * atten;
            under = under * atten;
        }
    }
    if (cw > 1e-5f || wSh > 0.0f) {
        b.diffuseWeight = b.diffuseWeight * under;
        b.diffuseUnder = b.diffuseUnder * underNoLoss;
        b.specScale = b.specScale * under;
        b.metalScale = b.metalScale * under;
        b.glassReflTint = b.glassReflTint * under;
        b.glassTransTint = b.glassTransTint * under;
    }
    const float lu = luminance(under);

    // Subsurface takes its share of the diffuse base (Cycles: base * subsurface * weight).
    b.sssFrac = sp.translucent ? 0.0f : fminf(fmaxf(sp.subsurface, 0.0f), 1.0f);
    b.sssWeight = b.diffuseWeight * b.sssFrac;
    b.diffuseWeight = b.diffuseWeight * (1.0f - b.sssFrac);
    // Cycles picks a BSSRDF by its average weight times the channel count.
    const float wSSS = b.sssFrac > 0.0f ? (b.sssWeight.x + b.sssWeight.y + b.sssWeight.z) : 0.0f;

    // Lobe selection probabilities, by estimated albedo.
    const float wD = luminance(b.diffuseWeight);
    const float wS = dielectric * luminance(specAlbedo) * lu;
    const float wM = m * fmaxf(luminance(clamp01(favgMetal)), 0.05f) * lu;
    const float wG = (1.0f - m) * t * lu;
    const float sum = wD + wS + wM + wG + wC + wSh + wSSS;
    b.valid = sum > 0.0f;
    b.bumped = false;
    b.diffN = make_float3(0.0f, 0.0f, 1.0f);
    b.pTranslucent = 0.0f;
    b.translucentWeight = make_float3(0.0f, 0.0f, 0.0f);
    if (sp.translucent) {
        // A lone diffuse transmission lobe.
        b.diffuseWeight = b.specScale = b.metalScale = make_float3(0.0f, 0.0f, 0.0f);
        b.glassScale = 0.0f;
        b.coatScale = 0.0f;
        b.sheenWeight = make_float3(0.0f, 0.0f, 0.0f);
        b.sssWeight = make_float3(0.0f, 0.0f, 0.0f);
        wC = wSh = 0.0f;
        b.pDiffuse = b.pSpec = b.pMetal = b.pGlass = 0.0f;
        b.translucentWeight = sp.baseColor;
        b.pTranslucent = 1.0f;
        b.valid = luminance(sp.baseColor) > 0.0f;
    }
    const float inv = b.valid ? 1.0f / sum : 0.0f;
    b.pDiffuse = wD * inv;
    b.pSpec = wS * inv;
    b.pMetal = wM * inv;
    b.pGlass = wG * inv;
    b.pCoat = wC * inv;
    b.pSheen = wSh * inv;
    b.pSSS = sp.translucent ? 0.0f : wSSS * inv;
    return b;
}

// Cycles' caustics switches: after a diffuse bounce, drop glossy reflection (specular
// layer, metal, glass reflection) and/or glossy refraction.
TLX_FN void dropCaustics(Bsdf& b, bool reflective, bool refractive)
{
    if (!reflective) {
        b.diffuseWeight = b.diffuseUnder * (1.0f - b.sssFrac);  // as in Cycles: no layer, so no layering loss
        b.sssWeight = b.diffuseUnder * b.sssFrac;
        b.specScale = b.metalScale = b.glassReflTint = make_float3(0.0f, 0.0f, 0.0f);
        b.coatScale = 0.0f;
        b.pSpec = b.pMetal = b.pCoat = 0.0f;
    }
    if (!refractive)
        b.glassTransTint = make_float3(0.0f, 0.0f, 0.0f);
    if (!reflective && !refractive) {
        b.glassScale = 0.0f;
        b.pGlass = 0.0f;
    }
    const float sum = b.pDiffuse + b.pSpec + b.pMetal + b.pGlass + b.pCoat + b.pSheen + b.pSSS;
    if (b.pTranslucent > 0.0f)
        return;
    b.valid = b.valid && sum > 0.0f;
    if (b.valid) {
        b.pDiffuse /= sum;
        b.pSpec /= sum;
        b.pMetal /= sum;
        b.pGlass /= sum;
        b.pCoat /= sum;
        b.pSheen /= sum;
        b.pSSS /= sum;
    }
}

TLX_FN float3 specFresnel(const Bsdf& b, float c)
{
    const float fr = fresnelDielectric(c, b.specEta);
    const float s = (fr - b.specF0Real) / fmaxf(1.0f - b.specF0Real, 1e-4f);
    return b.specF0 + (one3() - b.specF0) * s;
}

TLX_FN float3 metalFresnel(const Bsdf& b, float c)
{
    if (b.metalConstant)
        return b.metalF0;
    float3 a;
    return fresnelF82(b.metalF0, b.metalTint, c, a);
}

// Shadowing of a bumped diffuse lobe towards its terminator, as Cycles does it (measured
// against Cycles: equal to 4 decimals at tilts of 30 and 60 degrees): Chiang, Li
// and Burley 2019, "Taming the Shadow Terminator". The tilt between the smooth and the
// bumped normal becomes a GGX roughness (alpha^2 = tan^2 / 8), whose Smith masking of the
// light direction against the smooth normal is the term.
TLX_FN float bumpShadowing(const Bsdf& b, float3 wi)
{
    if (!b.bumped)
        return 1.0f;
    const float cosD = fminf(fabsf(b.smoothN.z), 1.0f);
    const float alpha2 = fminf(0.125f * (1.0f - cosD * cosD) / fmaxf(cosD * cosD, 1e-7f), 1.0f);
    const float cosI = fmaxf(fabsf(dot(b.smoothN, wi)), 1e-6f);
    const float tan2I = (1.0f - cosI * cosI) / (cosI * cosI);
    return 2.0f / (1.0f + sqrtf(1.0f + alpha2 * tan2I));
}

// The sheen LTC's frame around n: x towards wo in the tangent plane (Cycles' safe tangent).
TLX_FN void sheenFrame(float3 wo, float3 n, float3& t, float3& s)
{
    const float3 p = wo - n * dot(wo, n);
    const float r2 = dot(p, p);
    if (r2 > 1e-12f) {
        t = p * rsqrtf(r2);
        s = cross(n, t);
    } else if (n.z >= 1.0f) {
        t = make_float3(1.0f, 0.0f, 0.0f);
        s = make_float3(0.0f, 1.0f, 0.0f);
    } else {
        makeBasis(n, t, s);
    }
}

// The sheen LTC's density (= its f * cos per unit weight) at local direction l.
TLX_FN float sheenLtc(const Bsdf& b, float3 l)
{
    const float a = b.sheenA, c = b.sheenB;
    const float len2 = (a * l.x + c * l.z) * (a * l.x + c * l.z) + (a * l.y) * (a * l.y) + l.z * l.z;
    const float q = a / len2;
    return TLX_INV_PI * fmaxf(l.z, 0.0f) * q * q;
}

// Closure kinds next-event estimation leaves out towards a light hidden from them (Cycles'
// classes: sheen and translucency count as diffuse; glass is left out only when both
// glossy and transmission are).
enum { SKIP_DIFFUSE = 1, SKIP_GLOSSY = 2, SKIP_TRANSMISSION = 4 };

// Value f * |cos(wi)| and total pdf over all lobes; the lobes of the kinds in skip add
// to the pdf but not to the value.
TLX_FN float3 evalBsdf(const Bsdf& b, float3 wo, float3 wi, float& pdf, unsigned int skip = 0u)
{
    pdf = 0.0f;
    float3 value = make_float3(0.0f, 0.0f, 0.0f);
    if (!b.valid || wo.z <= 0.0f)
        return value;
    const float lambdaO = ggxLambda(wo, b.alpha2);
    const float g1o = 1.0f / (1.0f + lambdaO);
    const bool diffuse = !(skip & SKIP_DIFFUSE), glossy = !(skip & SKIP_GLOSSY);
    const bool glass = (skip & (SKIP_GLOSSY | SKIP_TRANSMISSION)) != (SKIP_GLOSSY | SKIP_TRANSMISSION);

    if (wi.z > 0.0f) {
        const float3 h = normalize(wo + wi);
        const float d = ggxD(h, b.alpha2);
        const float g2 = 1.0f / (1.0f + lambdaO + ggxLambda(wi, b.alpha2));
        const float common = d * g2 / (4.0f * wo.z);  // D G2 / (4 cos_o): f * cos_i without Fresnel
        const float pdfRefl = g1o * d / (4.0f * wo.z);
        const float c = dot(wo, h);
        // Specular and metal lobes: anisotropic where a tangent is set.
        float commonA = common, pdfReflA = pdfRefl;
        if (b.aniso && (b.pSpec > 0.0f || b.pMetal > 0.0f)) {
            const float da = ggxDA(h, b.ax, b.ay), lo = ggxLambdaA(wo, b.ax, b.ay);
            commonA = da / (1.0f + lo + ggxLambdaA(wi, b.ax, b.ay)) / (4.0f * wo.z);
            pdfReflA = da / (1.0f + lo) / (4.0f * wo.z);
        }

        const float cosD = fmaxf(dot(b.diffN, wi), 0.0f);
        if (diffuse)
            value += b.diffuseWeight * (cosD * TLX_INV_PI * bumpShadowing(b, wi));
        pdf += b.pDiffuse * cosD * TLX_INV_PI;
        if (b.pSheen > 0.0f) {
            float3 t, s;
            sheenFrame(wo, b.sheenN, t, s);
            const float v = sheenLtc(b, make_float3(dot(wi, t), dot(wi, s), dot(wi, b.sheenN)));
            if (diffuse)
                value += b.sheenWeight * v;
            pdf += b.pSheen * v;
        }
        if (b.pSpec > 0.0f) {
            if (glossy)
                value += b.specScale * specFresnel(b, c) * commonA;
            pdf += b.pSpec * pdfReflA;
        }
        if (b.pMetal > 0.0f) {
            if (glossy)
                value += b.metalScale * metalFresnel(b, c) * commonA;
            pdf += b.pMetal * pdfReflA;
        }
        if (b.pCoat > 0.0f || b.coatScale > 0.0f) {
            float3 woC = wo, wiC = wi, hC = h;
            float cC = c;
            if (b.coatN.z < 1.0f) {  // Coat Normal: the lobe in its own frame
                float3 t, s;
                coatFrame(b.coatN, t, s);
                woC = make_float3(dot(wo, t), dot(wo, s), dot(wo, b.coatN));
                wiC = make_float3(dot(wi, t), dot(wi, s), dot(wi, b.coatN));
                hC = normalize(woC + wiC);
                cC = dot(woC, hC);
            }
            if (woC.z > 0.0f && wiC.z > 0.0f) {
                const float dc = ggxD(hC, b.coatAlpha2), lo = ggxLambda(woC, b.coatAlpha2);
                const float cc = dc / (1.0f + lo + ggxLambda(wiC, b.coatAlpha2)) / (4.0f * woC.z);
                if (glossy)
                    value += make_float3(1.0f, 1.0f, 1.0f) * (b.coatScale * fresnelDielectric(cC, b.coatEta) * cc);
                pdf += b.pCoat * dc / (1.0f + lo) / (4.0f * woC.z);
            }
        }
        if (b.pGlass > 0.0f) {
            const float f = fresnelDielectric(c, b.glassEta);
            if (glass)
                value += b.glassReflTint * (b.glassScale * f * common);
            pdf += b.pGlass * f * pdfRefl;
        }
    } else if (wi.z < 0.0f && b.pTranslucent > 0.0f) {
        if (diffuse)
            value += b.translucentWeight * (-wi.z * TLX_INV_PI);
        pdf += b.pTranslucent * -wi.z * TLX_INV_PI;
    } else if (wi.z < 0.0f && b.pGlass > 0.0f) {
        // As Cycles' bsdf_microfacet_eval: the generalised half vector with absolute
        // cosines, and no check that the pair is a valid refraction (Cycles' TODOs: such
        // pairs, and IOR near 1, are evaluated as they come). Light sampling through rough
        // glass then adds what Cycles adds.
        const float eta = b.glassEta;
        const float3 hRaw = wo + wi * eta;
        const float len2 = dot(hRaw, hRaw);
        if (!(len2 > 1e-12f))
            return value;
        float3 h = hRaw * rsqrtf(len2);
        if (h.z < 0.0f)
            h = -h;
        const float oh = fabsf(dot(wo, h)), ih = dot(wi, h);
        const float d = ggxD(h, b.alpha2);
        const float g2 = 1.0f / (1.0f + lambdaO + ggxLambda(wi, b.alpha2));
        const float f = fresnelDielectric(oh, eta);
        const float jacobian = eta * eta * fabsf(ih) / len2;
        if (glass)
            value += b.glassTransTint * (b.glassScale * (1.0f - f) * d * g2 * oh * jacobian / wo.z);
        pdf += b.pGlass * (1.0f - f) * g1o * d * oh / wo.z * jacobian;
    }
    return value;
}

// Samples a direction; returns false if the path ends. weight = f * |cos| / pdf.
// Kind of the lobe a sample came from, as Cycles counts bounces.
enum { LOBE_DIFFUSE = 0, LOBE_GLOSSY = 1, LOBE_TRANSMISSION = 2, LOBE_SUBSURFACE = 3 };

TLX_FN bool sampleBsdf(const Bsdf& b, float3 wo, float uLobe, float u1, float u2, float uGlass,
                       float3& wi, float3& weight, float& pdf, int* lobe = nullptr)
{
    if (!b.valid || wo.z <= 0.0f)
        return false;
    bool transmit = false;
    int kind = LOBE_DIFFUSE;
    if (b.pTranslucent > 0.0f) {
        const float r = sqrtf(u1), phi = 2.0f * TLX_PI * u2;
        wi = make_float3(r * cosf(phi), r * sinf(phi), -sqrtf(fmaxf(0.0f, 1.0f - u1)));
        transmit = true;
    } else if (uLobe < b.pDiffuse) {
        const float r = sqrtf(u1), phi = 2.0f * TLX_PI * u2;
        wi = make_float3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.0f, 1.0f - u1)));
        // Not 1: rounding would split a pixel's samples between two frames (Cornell +6 % error). Not the
        // coat's form at assignment: same image, up to 3.6 % slower.
        if (b.diffN.z < 1.0f - 1e-5f) {  // cosine-distributed around a bent diffuse normal
            const float3 n = b.diffN;
            const float3 a = fabsf(n.x) > 0.9f ? make_float3(0.0f, 1.0f, 0.0f) : make_float3(1.0f, 0.0f, 0.0f);
            const float3 t = normalize(cross(a, n)), s = cross(n, t);
            wi = t * wi.x + s * wi.y + n * wi.z;
        }
    } else if (uLobe >= 1.0f - b.pSheen - b.pSSS && uLobe < 1.0f - b.pSheen) {
        // Subsurface: no direction here; the path enters the surface (randomWalk).
        weight = b.sssWeight * (1.0f / b.pSSS);
        wi = make_float3(0.0f, 0.0f, -1.0f);
        pdf = b.pSSS;
        if (lobe)
            *lobe = LOBE_SUBSURFACE;
        return true;
    } else if (uLobe >= 1.0f - b.pSheen) {
        // The LTC's cosine lobe, transformed: disk point lifted, then (x - z b, y, z a).
        const float r = sqrtf(u1), phi = 2.0f * TLX_PI * u2;
        const float dx = r * cosf(phi), dy = r * sinf(phi), dz = sqrtf(fmaxf(0.0f, 1.0f - u1));
        const float3 l = normalize(make_float3(dx - dz * b.sheenB, dy, dz * b.sheenA));
        float3 t, s;
        sheenFrame(wo, b.sheenN, t, s);
        wi = t * l.x + s * l.y + b.sheenN * l.z;
    } else {
        kind = LOBE_GLOSSY;
        if (uLobe < b.pDiffuse + b.pSpec + b.pMetal) {
            wi = reflect(wo, b.aniso ? sampleVNDF(wo, b.ax, u1, u2, b.ay) : sampleVNDF(wo, b.alpha, u1, u2));
        } else if (uLobe < b.pDiffuse + b.pSpec + b.pMetal + b.pCoat) {
            if (b.coatN.z < 1.0f) {  // Coat Normal: sampled in the coat's frame
                float3 t, s;
                coatFrame(b.coatN, t, s);
                const float3 woC = make_float3(dot(wo, t), dot(wo, s), dot(wo, b.coatN));
                if (woC.z <= 0.0f)
                    return false;
                const float3 wiC = reflect(woC, sampleVNDF(woC, b.coatAlpha, u1, u2));
                wi = t * wiC.x + s * wiC.y + b.coatN * wiC.z;
            } else {
                wi = reflect(wo, sampleVNDF(wo, b.coatAlpha, u1, u2));
            }
        } else {
            if (fabsf(b.glassEta - 1.0f) < 1e-4f) {
                // IOR 1: refraction passes straight through, a singular event (as Cycles;
                // the generalised half vector of evalBsdf is undefined there).
                wi = -wo;
                weight = b.glassTransTint * (b.glassScale / fmaxf(b.pGlass, 1e-6f));
                pdf = 1e6f;
                if (lobe)
                    *lobe = LOBE_TRANSMISSION;
                return !isBlack(weight);
            }
            const float3 h = sampleVNDF(wo, b.alpha, u1, u2);
            const float f = fresnelDielectric(dot(wo, h), b.glassEta);
            transmit = uGlass >= f && refract(wo, h, b.glassEta, wi);
            if (!transmit)
                wi = reflect(wo, h);
            else
                kind = LOBE_TRANSMISSION;
        }
    }
    if (lobe)
        *lobe = kind;
    // A microfacet reflection that points below the surface (or a refraction that
    // points above it) is lost energy, not a sample of the other lobe: the pdf in
    // evalBsdf only covers directions on the side their event produces. The
    // albedo tables drop these samples the same way, and compensation restores them.
    if ((wi.z < 0.0f) != transmit || wi.z == 0.0f)
        return false;
    const float3 value = evalBsdf(b, wo, wi, pdf);
    if (!(pdf > 0.0f) || isBlack(value))
        return false;
    weight = value / pdf;
    return isfinite(weight.x) && isfinite(weight.y) && isfinite(weight.z);
}
