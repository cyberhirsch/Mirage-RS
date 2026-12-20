// Renderer services for OSL camera shaders on the GPU: the functions the PTX that OSL
// generates for a shader group calls into, linked with it in one OptiX pipeline.
// Camera shaders only ask for the cam: attributes; everything else reports failure.
#include <optix.h>

#include "osl_globals.h"
#include "shared.h"

extern "C" {
__constant__ tlx::LaunchParams params;
}

namespace {

// OSL ustring hashes of the attribute names (tlx_osl_camera checks them against OSL).
constexpr unsigned long long HASH_SENSOR_SIZE = 7525693591727141378ull;
constexpr unsigned long long HASH_IMAGE_RESOLUTION = 5199143367706113607ull;
constexpr unsigned long long HASH_APERTURE_ASPECT_RATIO = 8708221138893210943ull;
constexpr unsigned long long HASH_APERTURE_SIZE = 3708482920470008383ull;
constexpr unsigned long long HASH_APERTURE_POSITION = 12926784411960338650ull;
constexpr unsigned long long HASH_FOCAL_DISTANCE = 7162995161881858159ull;

// OIIO TypeDesc packed in 64 bits: basetype, aggregate, vecsemantics, reserved, arraylen.
struct TypeDesc {
    unsigned char basetype, aggregate, vecsemantics, reserved;
    int arraylen;
};
constexpr unsigned char BASETYPE_INT32 = 7, BASETYPE_FLOAT = 11;

// Writes n floats (and zero derivatives) if the requested type holds n floats.
__device__ bool putFloats(TypeDesc t, bool derivatives, const float* v, int n, void* result)
{
    if (t.basetype != BASETYPE_FLOAT)
        return false;
    const int size = t.aggregate * (t.arraylen > 0 ? t.arraylen : 1);
    if (size != n && !(n == 2 && size == 3))
        return false;
    float* out = static_cast<float*>(result);
    for (int i = 0; i < size; ++i)
        out[i] = i < n ? v[i] : 0.0f;
    if (derivatives)
        for (int i = size; i < 3 * size; ++i)
            out[i] = 0.0f;
    return true;
}

// Cycles' concentric disk mapping (sample_uniform_disk).
__device__ void uniformDisk(float u1, float u2, float& x, float& y)
{
    const float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f) {
        x = y = 0.0f;
        return;
    }
    float r, phi;
    if (a * a > b * b) {
        r = a;
        phi = 0.78539816f * (b / a);
    } else {
        r = b;
        phi = 1.57079633f - 0.78539816f * (a / b);
    }
    x = r * cosf(phi);
    y = r * sinf(phi);
}

}  // namespace

extern "C" __device__ void __direct_callable__tlx_osl_services() {}

struct UstringHash {
    unsigned long long hash;
};

// texture() options that OSL sets one by one before the lookup. rs_texture ignores
// them: the core's texture carries filter and wrap (black outside, as blenser's
// dirt_map asks), and the width is 0 there. Not in OSL's shadeops library on the GPU.
#define TLX_TEXTURE_OPTION(name, type) \
    extern "C" __device__ void osl_texture_set_##name(void* /*opt*/, type /*value*/) {}
TLX_TEXTURE_OPTION(firstchannel, int)
TLX_TEXTURE_OPTION(subimage, int)
TLX_TEXTURE_OPTION(interp_code, int)
TLX_TEXTURE_OPTION(swrap_code, int)
TLX_TEXTURE_OPTION(twrap_code, int)
TLX_TEXTURE_OPTION(rwrap_code, int)
TLX_TEXTURE_OPTION(stwrap_code, int)
TLX_TEXTURE_OPTION(swidth, float)
TLX_TEXTURE_OPTION(twidth, float)
TLX_TEXTURE_OPTION(rwidth, float)
TLX_TEXTURE_OPTION(stwidth, float)
TLX_TEXTURE_OPTION(sblur, float)
TLX_TEXTURE_OPTION(tblur, float)
TLX_TEXTURE_OPTION(rblur, float)
TLX_TEXTURE_OPTION(stblur, float)
TLX_TEXTURE_OPTION(fill, float)
TLX_TEXTURE_OPTION(time, float)
TLX_TEXTURE_OPTION(missingcolor_alpha, float)
#undef TLX_TEXTURE_OPTION

// texture() in a camera shader: the handle is the slot tlx_osl_camera gave the file
// (slot + 1), which the add-on mapped to one of the core's textures. Wrap and filter
// come from that texture; a missing file reads black.
extern "C" __device__ bool rs_texture(void* /*ec*/, UstringHash /*filename*/, void* handle, void* /*thread_info*/,
                                      void* /*options*/, float s, float t, float /*dsdx*/, float /*dtdx*/,
                                      float /*dsdy*/, float /*dtdy*/, int nchannels, float* result,
                                      float* dresultds, float* dresultdt, UstringHash* /*errormessage*/)
{
    const unsigned long long slot = reinterpret_cast<unsigned long long>(handle);
    float4 c = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (slot >= 1 && slot <= 8) {
        const int id = params.oslTextures[slot - 1];
        if (id >= 0) {
            // OIIO's t runs down from the top row; the core stores rows bottom to top.
            c = tex2D<float4>(params.textures[id], s, 1.0f - t);
            if (params.textureFlags[id] & tlx::TEXTURE_SRGB) {
                auto lin = [](float v) { return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f); };
                c = make_float4(lin(c.x), lin(c.y), lin(c.z), c.w);
            }
        }
    }
    const float v[4] = {c.x, c.y, c.z, c.w};
    for (int i = 0; i < nchannels; ++i) {
        result[i] = i < 4 ? v[i] : 0.0f;
        if (dresultds) dresultds[i] = 0.0f;
        if (dresultdt) dresultdt[i] = 0.0f;
    }
    return true;
}

extern "C" __device__ bool osl_get_attribute(void* sg_, int derivatives, unsigned long long /*object*/,
                                             unsigned long long name, int /*array_lookup*/, int /*index*/,
                                             long long type_abi, void* result)
{
    const TypeDesc type = *reinterpret_cast<const TypeDesc*>(&type_abi);
    const tlx::OslShaderGlobals* sg = static_cast<const tlx::OslShaderGlobals*>(sg_);
    if (name == HASH_SENSOR_SIZE) {
        const float v[2] = {params.oslSensorSize.x, params.oslSensorSize.y};
        return putFloats(type, derivatives, v, 2, result);
    }
    if (name == HASH_IMAGE_RESOLUTION) {
        if (type.basetype == BASETYPE_INT32 && type.aggregate * (type.arraylen > 0 ? type.arraylen : 1) == 2) {
            int* out = static_cast<int*>(result);
            out[0] = int(params.width);
            out[1] = int(params.height);
            return true;
        }
        const float v[2] = {float(params.width), float(params.height)};
        return putFloats(type, derivatives, v, 2, result);
    }
    if (name == HASH_APERTURE_ASPECT_RATIO)
        return putFloats(type, derivatives, &params.oslApertureRatio, 1, result);
    if (name == HASH_APERTURE_SIZE)
        return putFloats(type, derivatives, &params.oslApertureSize, 1, result);
    if (name == HASH_FOCAL_DISTANCE)
        return putFloats(type, derivatives, &params.oslFocalDistance, 1, result);
    if (name == HASH_APERTURE_POSITION) {
        // Lens sample on the aperture disk, as Cycles' camera_sample_aperture without blades.
        float x, y;
        uniformDisk(sg->N.x, sg->N.y, x, y);
        const float v[3] = {x * params.oslApertureSize / params.oslApertureRatio, y * params.oslApertureSize, 0.0f};
        return putFloats(type, derivatives, v, 3, result);
    }
    return false;
}
