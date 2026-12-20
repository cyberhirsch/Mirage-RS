// Minimal vector helpers for device code.
#pragma once
#include <vector_types.h>
#include <vector_functions.h>

#define TLX_FN static __forceinline__ __device__

constexpr float TLX_PI = 3.14159265358979323846f;
constexpr float TLX_INV_PI = 0.31830988618379067154f;

TLX_FN float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
TLX_FN float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
TLX_FN float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
TLX_FN float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
TLX_FN float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
TLX_FN float3 operator*(float s, float3 a) { return a * s; }
TLX_FN float3 operator/(float3 a, float s) { return a * (1.0f / s); }
TLX_FN float3 operator/(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
TLX_FN void operator+=(float3& a, float3 b) { a = a + b; }
TLX_FN void operator*=(float3& a, float3 b) { a = a * b; }
TLX_FN void operator*=(float3& a, float s) { a = a * s; }
TLX_FN float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
TLX_FN float3 cross(float3 a, float3 b)
{
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
TLX_FN float length(float3 a) { return sqrtf(dot(a, a)); }
TLX_FN float3 normalize(float3 a) { return a * rsqrtf(fmaxf(dot(a, a), 1e-30f)); }
TLX_FN float maxComponent(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
TLX_FN bool isBlack(float3 a) { return a.x <= 0.0f && a.y <= 0.0f && a.z <= 0.0f; }
TLX_FN float smoothstep01(float x)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

// Orthonormal basis around a unit vector (Duff et al. 2017).
TLX_FN void makeBasis(float3 n, float3& t, float3& b)
{
    const float s = copysignf(1.0f, n.z);
    const float a = -1.0f / (s + n.z);
    const float c = n.x * n.y * a;
    t = make_float3(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    b = make_float3(c, s + n.y * n.y * a, -n.y);
}

// Pushes a ray origin off a surface along its geometric normal, scaled to the
// magnitude of the position (Waechter and Binder, Ray Tracing Gems ch. 6).
TLX_FN float3 offsetRay(float3 p, float3 n)
{
    constexpr float origin = 1.0f / 32.0f;
    constexpr float floatScale = 1.0f / 65536.0f;
    constexpr float intScale = 256.0f;
    const int ix = int(intScale * n.x), iy = int(intScale * n.y), iz = int(intScale * n.z);
    const float px = __int_as_float(__float_as_int(p.x) + (p.x < 0.0f ? -ix : ix));
    const float py = __int_as_float(__float_as_int(p.y) + (p.y < 0.0f ? -iy : iy));
    const float pz = __int_as_float(__float_as_int(p.z) + (p.z < 0.0f ? -iz : iz));
    return make_float3(fabsf(p.x) < origin ? p.x + floatScale * n.x : px,
                       fabsf(p.y) < origin ? p.y + floatScale * n.y : py,
                       fabsf(p.z) < origin ? p.z + floatScale * n.z : pz);
}
