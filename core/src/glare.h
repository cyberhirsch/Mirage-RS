// Glare and bloom: the image convolved with the aperture's diffraction pattern plus a
// faint veil, by FFT at half resolution (milestone 9.1).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace tlx {

struct GlareParams {
    float strength = 0.0f;   // 1 = physical; 0 = off
    float veil = 0.0f;       // share of light scattered into the wide veil
    float threshold = 0.0f;  // only light above it glares; 0 = all (physical)
    float fstop = 8.0f;
    float pixelPitch = 0.0f; // metres per pixel on the sensor
    int blades = 0;          // 0 = round
    float rotation = 0.0f;
    float ratio = 1.0f;
    bool operator==(const GlareParams& o) const;
};

class Glare {
public:
    Glare() = default;
    ~Glare();
    Glare(const Glare&) = delete;
    Glare& operator=(const Glare&) = delete;

    // image: width x height RGBA, row pitch in pixels, linear HDR; glare is added in place.
    // pass (may be null): receives the added light (width x height, pitch width).
    void apply(float4* image, int width, int height, int pitch, const GlareParams& p, float4* pass,
               cudaStream_t stream);

private:
    void allocate(int mx, int my);
    void buildKernel(const GlareParams& p, int width, cudaStream_t stream);

    int mx_ = 0, my_ = 0;          // FFT size (half-resolution grid plus padding)
    float2* a_ = nullptr;          // R + iG
    float2* b_ = nullptr;          // B
    float2* c_ = nullptr;          // product of a_ with the kernel
    float* k_ = nullptr;           // kernel spectra, 3 x mx x my (real: the kernel is symmetric)
    float* energy_ = nullptr;      // light each channel loses to the glare (device, 3 floats)
    GlareParams built_;
    int builtWidth_ = 0;
    bool haveKernel_ = false;
};

}  // namespace tlx
