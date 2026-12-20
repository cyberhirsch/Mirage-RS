// Glare and bloom (milestone 9.1). The kernel is the aperture's Fraunhofer diffraction
// pattern away from its centre (one line per polygon edge, in closed form), summed over
// wavelengths, plus a wide veil; it is convolved with the image at half resolution by FFT. The light at the
// centre of the pattern stays in the full-resolution image, so sharpness is kept.
#include "glare.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tlx {

namespace {

constexpr int kRadius = 256;  // kernel radius in half-resolution pixels
constexpr int kWavelengths = 12;
constexpr int kRoundSides = 64;
constexpr float kPi = 3.14159265358979f;

void check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("glare: ") + what + ": " + cudaGetErrorString(e));
}

int nextPow2(int v)
{
    int p = 1;
    while (p < v)
        p <<= 1;
    return p;
}

int log2i(int v)
{
    int l = 0;
    while ((1 << l) < v)
        ++l;
    return l;
}

__device__ float2 cmul(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// Radix-2 FFT of `count` lines of length L in shared memory; line i starts at i * step and
// its elements are `stride` apart. sign -1 forward, +1 inverse; results times scale.
__global__ void fftLines(float2* data, int L, int log2L, int stride, int step, float sign, float scale)
{
    extern __shared__ float2 s[];
    float2* base = data + size_t(blockIdx.x) * step;
    for (int k = threadIdx.x; k < L; k += blockDim.x)
        s[__brev(unsigned(k)) >> (32 - log2L)] = base[size_t(k) * stride];
    __syncthreads();
    for (int len = 2; len <= L; len <<= 1) {
        const int half = len >> 1;
        for (int j = threadIdx.x; j < (L >> 1); j += blockDim.x) {
            const int pos = j & (half - 1);
            const int i0 = (j / half) * len + pos, i1 = i0 + half;
            float sn, cs;
            sincospif(sign * 2.0f * pos / len, &sn, &cs);
            const float2 a = s[i0], b = cmul(s[i1], make_float2(cs, sn));
            s[i0] = make_float2(a.x + b.x, a.y + b.y);
            s[i1] = make_float2(a.x - b.x, a.y - b.y);
        }
        __syncthreads();
    }
    for (int k = threadIdx.x; k < L; k += blockDim.x)
        base[size_t(k) * stride] = make_float2(s[k].x * scale, s[k].y * scale);
}

void fft2d(float2* data, int mx, int my, float sign, float scale, cudaStream_t stream)
{
    const int tx = std::min(mx / 2, 512), ty = std::min(my / 2, 512);
    fftLines<<<my, tx, mx * sizeof(float2), stream>>>(data, mx, log2i(mx), 1, mx, sign, 1.0f);
    fftLines<<<mx, ty, my * sizeof(float2), stream>>>(data, my, log2i(my), mx, 1, sign, scale);
}

struct Aperture {
    float2 v[kRoundSides];
    float across[kRoundSides];  // distance to the parallel edge opposite, 0 = none
    int n;
    float area;
    int round;  // a circle: no lines, the Airy pattern's ring average instead
};

// Wavelength times f-number, and each wavelength's share of the channels (each sums to 1).
struct Spectrum {
    float lambdaN[kWavelengths];
    float3 share[kWavelengths];
};

// The share of a fringe of angular frequency k (radians per metre) left after a pixel's tent.
__device__ float fringeContrast(float k, float pitch)
{
    const float x = 0.5f * k * pitch;
    if (x < 1e-3f)
        return 1.0f;
    const float s = sinf(x) / x;
    return s * s;
}

// Far from its centre, the pattern of a polygon is one thin line per edge, along the edge's
// normal both ways. Integrated across the line (Fraunhofer, edge term |q.n L sinc(q.e/2)|^2
// / |q|^4 over q across), the line carries L lambda N / (2 pi^2 r^2 area) of the light per
// unit length at distance r on the sensor (pupil of circumradius 1, side L, area area).
// The lines are microns wide, so a pixel gets the line's length inside it: a tent of one
// pixel across. Two parallel edges a distance W apart interfere: 1 - cos(pi r W / (lambda N))
// along the line. Each wavelength has its own period, which colours the line where a pixel
// is small enough to see them (a tent's average of the cosine) and leaves a plain tint
// otherwise. A circle has the same in its rings: J1^2 ~ (1 - sin(2 pi r / (lambda N))) / (pi x).
__global__ void kernelWeights(Aperture ap, int mx, int my, float pitch, Spectrum sp, float veil, float veilNorm,
                              float2* kr, float2* kg, float2* kb)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mx || y >= my)
        return;
    const int dx = x < mx / 2 ? x : x - mx, dy = y < my / 2 ? y : y - my;
    float3 w = make_float3(0.0f, 0.0f, 0.0f);
    const float r2 = float(dx * dx + dy * dy);
    if ((dx != 0 || dy != 0) && r2 <= float(kRadius * kRadius)) {
        float3 line = make_float3(0.0f, 0.0f, 0.0f);  // sum over lines of L / (2 pi^2 r^2 area) * pitch * tent * lambda N
        if (ap.round) {
            // Airy: |F|^2 = 4 pi^2 J1(q)^2 / q^2, J1^2 ~ 1 / (pi q) on average, so the density is
            // lambda N / (pi^3 r^3) on the sensor; times the pixel's area.
            const float r = sqrtf(r2) * pitch;
            const float airy = pitch * pitch / (kPi * kPi * kPi * r * r * r);
            for (int l = 0; l < kWavelengths; ++l) {
                const float k = 2.0f * kPi / sp.lambdaN[l];
                const float m = sp.lambdaN[l] * airy * (1.0f - sinf(k * r) * fringeContrast(k, pitch));
                line.x += sp.share[l].x * m;
                line.y += sp.share[l].y * m;
                line.z += sp.share[l].z * m;
            }
        }
        for (int j = 0; j < (ap.round ? 0 : ap.n); ++j) {
            const float2 a = ap.v[j], b = ap.v[(j + 1) % ap.n];
            const float ex = b.x - a.x, ey = b.y - a.y;
            const float len = sqrtf(ex * ex + ey * ey);
            const float nx = ey / len, ny = -ex / len;
            const float along = fabsf(dx * nx + dy * ny);       // pixels; both directions
            const float across = fabsf(-dx * ny + dy * nx);
            if (along < 0.5f || across >= 1.0f)
                continue;
            const float r = along * pitch;
            const float base = len / (2.0f * kPi * kPi * r * r * ap.area) * pitch * (1.0f - across);
            for (int l = 0; l < kWavelengths; ++l) {
                float m = sp.lambdaN[l] * base;
                if (ap.across[j] > 0.0f) {
                    const float k = kPi * ap.across[j] / sp.lambdaN[l];
                    m *= 1.0f - cosf(k * r) * fringeContrast(k, pitch);
                }
                line.x += sp.share[l].x * m;
                line.y += sp.share[l].y * m;
                line.z += sp.share[l].z * m;
            }
        }
        const float v = veil * veilNorm / powf(1.0f + r2 / 4.0f, 1.5f);
        w = make_float3(line.x + v, line.y + v, line.z + v);
    }
    const size_t i = size_t(y) * mx + x;
    kr[i] = make_float2(w.x, 0.0f);
    kg[i] = make_float2(w.y, 0.0f);
    kb[i] = make_float2(w.z, 0.0f);
}

__global__ void keepReal(const float2* kr, const float2* kg, const float2* kb, float* k, size_t n)
{
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    k[i] = kr[i].x;
    k[n + i] = kg[i].x;
    k[2 * n + i] = kb[i].x;
}

// The spectra at frequency 0 are the kernels' sums: the light each channel spreads.
__global__ void energyOf(const float* k, size_t n, float* energy)
{
    if (threadIdx.x < 3)
        energy[threadIdx.x] = fminf(k[threadIdx.x * n], 1.0f);
}

// Half-resolution image, above the threshold, into a = R + iG and b = B; zero padding.
__global__ void downsample(const float4* img, int w, int h, int pitch, float threshold, int mx, int my, float2* a,
                           float2* b)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mx || y >= my)
        return;
    float3 s = make_float3(0.0f, 0.0f, 0.0f);
    const int gw = (w + 1) / 2, gh = (h + 1) / 2;
    if (x < gw && y < gh) {
        for (int k = 0; k < 4; ++k) {
            const int sx = min(2 * x + (k & 1), w - 1), sy = min(2 * y + (k >> 1), h - 1);
            const float4 c = img[size_t(sy) * pitch + sx];
            s.x += fmaxf(c.x - threshold, 0.0f);
            s.y += fmaxf(c.y - threshold, 0.0f);
            s.z += fmaxf(c.z - threshold, 0.0f);
        }
        s = make_float3(0.25f * s.x, 0.25f * s.y, 0.25f * s.z);
    }
    const size_t i = size_t(y) * mx + x;
    a[i] = make_float2(s.x, s.y);
    b[i] = make_float2(s.z, 0.0f);
}

// a's spectrum holds R and G (Hermitian parts); each is multiplied by its own kernel.
__global__ void multiply(const float2* a, float2* b, float2* c, const float* k, int mx, int my)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= mx || y >= my)
        return;
    const size_t n = size_t(mx) * my, i = size_t(y) * mx + x;
    const size_t j = size_t((my - y) & (my - 1)) * mx + ((mx - x) & (mx - 1));
    const float2 z = a[i], zc = make_float2(a[j].x, -a[j].y);
    const float2 fr = make_float2(0.5f * (z.x + zc.x), 0.5f * (z.y + zc.y));
    const float2 fg = make_float2(0.5f * (z.y - zc.y), -0.5f * (z.x - zc.x));  // (z - zc) / 2i
    const float kr = k[i], kg = k[n + i], kb = k[2 * n + i];
    // fr kr + i fg kg
    c[i] = make_float2(fr.x * kr - fg.y * kg, fr.y * kr + fg.x * kg);
    b[i] = make_float2(b[i].x * kb, b[i].y * kb);
}

__device__ float3 sampleGlare(const float2* c, const float2* b, int mx, float x, float y, int gw, int gh)
{
    x = fminf(fmaxf(x, 0.0f), float(gw - 1));
    y = fminf(fmaxf(y, 0.0f), float(gh - 1));
    const int x0 = int(x), y0 = int(y), x1 = min(x0 + 1, gw - 1), y1 = min(y0 + 1, gh - 1);
    const float fx = x - x0, fy = y - y0;
    float3 r = make_float3(0.0f, 0.0f, 0.0f);
    const int xs[2] = {x0, x1}, ys[2] = {y0, y1};
    for (int k = 0; k < 4; ++k) {
        const float wgt = ((k & 1) ? fx : 1.0f - fx) * ((k & 2) ? fy : 1.0f - fy);
        const size_t i = size_t(ys[k >> 1]) * mx + xs[k & 1];
        r.x += wgt * c[i].x;
        r.y += wgt * c[i].y;
        r.z += wgt * b[i].x;
    }
    return r;
}

// out = image (1 - strength * spread) + strength * glare; the spread light leaves the sharp
// image only where it is above the threshold.
__global__ void composite(float4* img, int w, int h, int pitch, float strength, float threshold, const float* energy,
                          const float2* c, const float2* b, int mx, float4* pass)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h)
        return;
    const float3 g = sampleGlare(c, b, mx, 0.5f * x - 0.25f, 0.5f * y - 0.25f, (w + 1) / 2, (h + 1) / 2);
    float4& p = img[size_t(y) * pitch + x];
    const float4 old = p;
    const float lr = strength * energy[0] * fmaxf(p.x - threshold, 0.0f);
    const float lg = strength * energy[1] * fmaxf(p.y - threshold, 0.0f);
    const float lb = strength * energy[2] * fmaxf(p.z - threshold, 0.0f);
    p = make_float4(p.x - lr + strength * g.x, p.y - lg + strength * g.y, p.z - lb + strength * g.z, p.w);
    if (pass)
        pass[size_t(y) * w + x] = make_float4(p.x - old.x, p.y - old.y, p.z - old.z, 0.0f);
}

}  // namespace

bool GlareParams::operator==(const GlareParams& o) const
{
    return veil == o.veil && fstop == o.fstop && pixelPitch == o.pixelPitch && blades == o.blades
        && rotation == o.rotation && ratio == o.ratio;
}

Glare::~Glare()
{
    cudaFree(a_);
    cudaFree(b_);
    cudaFree(c_);
    cudaFree(k_);
    cudaFree(energy_);
}

void Glare::allocate(int mx, int my)
{
    if (mx == mx_ && my == my_)
        return;
    cudaFree(a_);
    cudaFree(b_);
    cudaFree(c_);
    cudaFree(k_);
    const size_t n = size_t(mx) * my;
    check(cudaMalloc(&a_, n * sizeof(float2)), "alloc");
    check(cudaMalloc(&b_, n * sizeof(float2)), "alloc");
    check(cudaMalloc(&c_, n * sizeof(float2)), "alloc");
    check(cudaMalloc(&k_, 3 * n * sizeof(float)), "alloc");
    if (!energy_)
        check(cudaMalloc(&energy_, 3 * sizeof(float)), "alloc");
    mx_ = mx;
    my_ = my;
    haveKernel_ = false;
}

void Glare::buildKernel(const GlareParams& p, int width, cudaStream_t stream)
{
    // The aperture as Cycles samples it: corners at rotation + (2k - 1) pi / n on the unit
    // circle, x squeezed by the anamorphic ratio.
    Aperture ap = {};
    ap.n = p.blades >= 3 ? std::min(p.blades, kRoundSides) : kRoundSides;
    ap.round = p.blades >= 3 ? 0 : 1;
    const float rot = p.blades >= 3 ? p.rotation : 0.0f;
    const float inv = p.ratio > 0.0f ? 1.0f / p.ratio : 1.0f;
    for (int k = 0; k < ap.n; ++k) {
        const float t = rot + (2.0f * k - 1.0f) * kPi / ap.n;
        ap.v[k] = make_float2(std::cos(t) * inv, std::sin(t));
    }
    ap.area = 0.0f;
    for (int k = 0; k < ap.n; ++k) {
        const float2 a = ap.v[k], b = ap.v[(k + 1) % ap.n];
        ap.area += 0.5f * (a.x * b.y - a.y * b.x);
    }
    for (int j = 0; j < (ap.round ? 0 : ap.n); ++j) {
        const float2 a = ap.v[j], b = ap.v[(j + 1) % ap.n];
        const float ex = b.x - a.x, ey = b.y - a.y, len = std::sqrt(ex * ex + ey * ey);
        ap.across[j] = 0.0f;
        for (int m = 0; m < ap.n; ++m) {
            const float2 c = ap.v[m], d = ap.v[(m + 1) % ap.n];
            const float fx = d.x - c.x, fy = d.y - c.y;
            if (m != j && ex * fx + ey * fy < 0.0f && std::fabs(ex * fy - ey * fx) < 1e-4f * len * len)
                ap.across[j] = std::fabs((c.x - a.x) * ey - (c.y - a.y) * ex) / len;
        }
    }
    // Veil: 1 / (1 + r^2 / 4)^1.5 over the kernel's disk, normalised to its share.
    double vsum = 0.0;
    for (int y = -kRadius; y <= kRadius; ++y)
        for (int x = -kRadius; x <= kRadius; ++x)
            if ((x || y) && x * x + y * y <= kRadius * kRadius)
                vsum += std::pow(1.0 + (x * x + y * y) / 4.0, -1.5);
    const float pitch = 2.0f * (p.pixelPitch > 0.0f ? p.pixelPitch : 0.036f / std::max(width, 1));
    const dim3 block(16, 16), grid((mx_ + 15) / 16, (my_ + 15) / 16);
    // The lines scale with lambda; channel responses are Gaussians at 600, 550 and 450 nm over
    // 400-700 nm.
    const float fnum = std::max(p.fstop, 0.1f);
    Spectrum sp = {};
    double nr = 0, ng = 0, nb = 0;
    for (int l = 0; l < kWavelengths; ++l) {
        const double nm = 400.0 + 300.0 * (l + 0.5) / kWavelengths;
        const double cr = std::exp(-0.5 * (nm - 600) * (nm - 600) / 1600), cg = std::exp(-0.5 * (nm - 550) * (nm - 550) / 1600),
                     cb = std::exp(-0.5 * (nm - 450) * (nm - 450) / 900);
        sp.lambdaN[l] = float(nm * 1e-9) * fnum;
        sp.share[l] = make_float3(float(cr), float(cg), float(cb));
        nr += cr; ng += cg; nb += cb;
    }
    for (int l = 0; l < kWavelengths; ++l)
        sp.share[l] = make_float3(sp.share[l].x / float(nr), sp.share[l].y / float(ng), sp.share[l].z / float(nb));
    kernelWeights<<<grid, block, 0, stream>>>(ap, mx_, my_, pitch, sp, p.veil, float(1.0 / vsum), a_, b_, c_);
    for (float2* k : {a_, b_, c_})
        fft2d(k, mx_, my_, -1.0f, 1.0f, stream);
    const size_t n = size_t(mx_) * my_;
    keepReal<<<unsigned((n + 255) / 256), 256, 0, stream>>>(a_, b_, c_, k_, n);
    energyOf<<<1, 32, 0, stream>>>(k_, n, energy_);
    check(cudaGetLastError(), "kernel");
    built_ = p;
    builtWidth_ = width;
    haveKernel_ = true;
}

void Glare::apply(float4* image, int width, int height, int pitch, const GlareParams& p, float4* pass,
                  cudaStream_t stream)
{
    if (p.strength <= 0.0f || width <= 0 || height <= 0)
        return;
    const int gw = (width + 1) / 2, gh = (height + 1) / 2;
    allocate(nextPow2(gw + kRadius), nextPow2(gh + kRadius));
    if (!haveKernel_ || !(built_ == p) || builtWidth_ != width)
        buildKernel(p, width, stream);
    const dim3 block(16, 16), grid((mx_ + 15) / 16, (my_ + 15) / 16);
    downsample<<<grid, block, 0, stream>>>(image, width, height, pitch, p.threshold, mx_, my_, a_, b_);
    fft2d(a_, mx_, my_, -1.0f, 1.0f, stream);
    fft2d(b_, mx_, my_, -1.0f, 1.0f, stream);
    multiply<<<grid, block, 0, stream>>>(a_, b_, c_, k_, mx_, my_);
    const float scale = 1.0f / (float(mx_) * my_);
    fft2d(c_, mx_, my_, 1.0f, scale, stream);
    fft2d(b_, mx_, my_, 1.0f, scale, stream);
    const dim3 full((width + 15) / 16, (height + 15) / 16);
    composite<<<full, block, 0, stream>>>(image, width, height, pitch, p.strength, p.threshold, energy_, c_, b_,
                                          mx_, pass);
    check(cudaGetLastError(), "apply");
}

}  // namespace tlx
