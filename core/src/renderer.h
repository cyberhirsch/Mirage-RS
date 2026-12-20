#pragma once
#include <cuda_runtime.h>
#include <optix.h>

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "glare.h"
#include "points.h"
#include "shared.h"
#include "mirage.h"

namespace tlx {

// Owns one device allocation; grows on demand, never shrinks.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() { free(); }
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), size_(o.size_) { o.ptr_ = nullptr; o.size_ = 0; }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void reserve(size_t bytes);
    void upload(const void* data, size_t bytes);
    // Ordered on the stream; the host data may be reused when it returns.
    void uploadAsync(const void* data, size_t bytes, cudaStream_t stream);
    void free();
    CUdeviceptr ptr() const { return reinterpret_cast<CUdeviceptr>(ptr_); }
    template <typename T> T* as() const { return static_cast<T*>(ptr_); }

private:
    void* ptr_ = nullptr;
    size_t size_ = 0;
};

// A CUDA array plus the texture object that samples it.
class Texture {
public:
    Texture(const void* pixels, uint32_t width, uint32_t height, int format, int filter, int wrapU, int wrapV);
    // 3D (volume grid): float voxels, 1 or 4 channels, zero outside.
    Texture(const float* values, uint32_t width, uint32_t height, uint32_t depth, uint32_t channels, int filter);
    ~Texture();
    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;
    cudaTextureObject_t object() const { return object_; }
    bool srgb() const { return srgb_; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    // UDIM atlas grid (tlx_set_texture_tiles); 0 columns = a plain texture.
    uint32_t tileCols = 0, tileRows = 0;
    bool associated = false;  // colour premultiplied by alpha (tlx_set_texture_associated)

private:
    uint32_t width_ = 0, height_ = 0;
    cudaArray_t array_ = nullptr;
    cudaTextureObject_t object_ = 0;
    bool srgb_ = false;  // values are sRGB-encoded; the kernel decodes after filtering
};

struct Mesh {
    DeviceBuffer vertices;
    DeviceBuffer indices;
    DeviceBuffer normals;
    DeviceBuffer uvs;
    DeviceBuffer colors;
    DeviceBuffer rest;  // painted strokes: object-space rest position per corner
    DeviceBuffer restNormals;  // true displacement: undisplaced object-space normal per corner
    uint32_t flags = 0;  // MESH_ROUND
    // Hair: round Catmull-Rom curves. vertices holds x, y, z, radius per point, indices each
    // segment's first point (4 points per segment), numTriangles the segment count.
    bool curves = false;
    uint32_t ribbons = 0;  // curves as rounded ribbons: quads per segment; 0 = round
    DeviceBuffer aabbs;    // ribbons: one box per segment
    DeviceBuffer curveInfo;  // per point: intercept, curve length, curve random, 0 (Curves Info)
    std::vector<float> hostPoints;      // ribbons: for the boxes on refits
    std::vector<uint32_t> hostSegments;
    DeviceBuffer materials;
    DeviceBuffer gas;
    OptixTraversableHandle handle = 0;  // 0 = free slot
    uint32_t numVertices = 0, numTriangles = 0;
};

// Environment map with its sampling distribution: a marginal over rows and one
// conditional per row, weighted by luminance times sin(theta).
struct Environment {
    Texture* texture = nullptr;
    uint32_t width = 0, height = 0;
    float scale[3] = {1.0f, 1.0f, 1.0f};
    float rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    bool sampled = false;  // false for an all-black map
    // Low-frequency fit for NPR ambient light: 9 SH coefficients of the radiance and the
    // brightest irradiance over all normals.
    float sh[9][3] = {};
    float irradianceMax = 0.0f;
    DeviceBuffer marginalCdf, marginalPdf, conditionalCdf, conditionalPdf;
};

// Real spherical harmonics up to band 2 at a unit direction.
inline void shBasis(double x, double y, double z, double out[9])
{
    out[0] = 0.282095;
    out[1] = 0.488603 * y;
    out[2] = 0.488603 * z;
    out[3] = 0.488603 * x;
    out[4] = 1.092548 * x * y;
    out[5] = 1.092548 * y * z;
    out[6] = 0.315392 * (3.0 * z * z - 1.0);
    out[7] = 1.092548 * x * z;
    out[8] = 0.546274 * (x * x - y * y);
}

class Renderer {
public:
    explicit Renderer(const std::string& kernelDir);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void clearScene();
    void clearInstances();
    void removeMesh(int meshId);
    void removeTexture(int textureId);
    // Background strength and Mapping rotation of the current map: its importance grid is in
    // texture space, from the pixels alone, so neither needs it rebuilt.
    void setEnvironmentTransform(const float* scale, const float* rotation);
    void setEnvironment(const float* rgba, uint32_t width, uint32_t height,
                        const float* scale, const float* rotation);
    int addMesh(const float* positions, uint32_t numVertices,
                const uint32_t* indices, uint32_t numTriangles,
                const float* cornerNormals, const float* cornerUVs,
                const uint32_t* triangleMaterials);
    int addCurves(const float* points, uint32_t numPoints, const uint32_t* segments, uint32_t numSegments,
                  const uint32_t* segmentMaterials, uint32_t ribbons, const float* pointInfo);
    void addInstance(int meshId, const float* transform3x4, uint32_t visibility = TLX_VISIBLE_ALL);
    void setInstanceMotion(uint32_t count, const uint32_t* instances, const float* open3x4, const float* close3x4);
    int addTexture(const void* pixels, uint32_t width, uint32_t height, int format, int filter, int wrap);
    int addTexture3d(const float* values, uint32_t width, uint32_t height, uint32_t depth, uint32_t channels,
                     int filter);
    void setTextureTiles(int texture, uint32_t cols, uint32_t rows);
    void setTextureAssociated(int texture, bool associated);
    void bakeWorld(int program, int length, int resultReg, uint32_t rayFlags, uint32_t width, uint32_t height,
                   float* out);
    void setCameraEnvironment(const float* rgba, uint32_t width, uint32_t height);
    void setStrokeTable(const int32_t* keys, const float* normals, uint32_t count);
    // The table's two halves: the hash table (no GPU, any thread) and its upload.
    static uint32_t strokeCellCapacity(uint32_t count);
    static void buildStrokeCells(const int32_t* keys, const float* normals, uint32_t count, int32_t* outKeys,
                                 float* outNormals);
    void setStrokeCells(const int32_t* keys, const float* normals, uint32_t capacity);
    void setDecals(const float* decals, uint32_t count, const uint32_t* instanceLayers, uint32_t numInstances);
    // Point splats (T-95), composited into final renders (not real-time frames).
    void setPoints(const char* path, const float* transform, float radius, const float* albedo, float opacity,
                   float g, uint32_t samples, const float* ambient, float aoDistance, uint32_t aoRays,
                   uint32_t aoSmooth);
    void clearPoints();
    const PointStats& pointStats() const { return points_.stats; }
    void setInstanceInfo(const float* info, uint32_t count);
    void setShadowSets(const uint32_t* masks, uint32_t count);
    void setEmitterLinks(const uint32_t* links, uint32_t count);
    void setMeshColors(int meshId, const float* cornerColors);
    void setMeshRest(int meshId, const float* cornerPositions);
    void setMeshRestNormals(int meshId, const float* cornerNormals);
    void setMeshFlags(int meshId, uint32_t flags);
    void setCamera(const TlxCamera& camera) { camera_ = camera; }
    // OSL camera shader as PTX (see tlx_set_camera_shader); null cameraPtx removes it.
    void setCameraShader(const char* cameraPtx, const char* entry, const char* shadeopsPtx);
    void setCameraTextures(const int32_t* ids, uint32_t count);
    void setMaterials(const TlxMaterial* materials, uint32_t count);
    void setVolumes(const TlxVolume* volumes, uint32_t count);
    void setNodeProgram(const TlxNodeOp* ops, uint32_t numOps, const float* consts, uint32_t numConsts);
    void setLights(const TlxLight* lights, uint32_t count);
    void setEmissiveTriangles(const float* positions, const float* cornerUVs,
                              const uint32_t* materials, uint32_t count);
    void setEmissiveInstances(const uint32_t* instances, uint32_t count);
    void setSettings(const TlxSettings& settings)
    {
        if (settings.light_selection != settings_.light_selection)
            lightsDirty_ = true;  // the pick weights depend on it
        settings_ = settings;
    }
    void render(uint32_t width, uint32_t height, uint32_t samples, float* outRgba);
    // Adds samples [first, first + count) to the accumulation (first = 0 restarts it)
    // and writes the average so far; outRgba may be null to skip the readback.
    void renderSamples(uint32_t width, uint32_t height, uint32_t first, uint32_t count, float* outRgba);
    void getPass(int pass, float* outRgba);
    void denoise();
    TlxStats stats() const { return {accumSamples_, activePixels_}; }
    void renderFrame(uint32_t width, uint32_t height, const TlxRealtime& rt, float* outRgba);
    TlxFrameStats frameStats() const { return frameStats_; }
    const float* framePixels() const { return framePixels_; }
    void updateMesh(int meshId, const float* positions, uint32_t numVertices, const float* cornerNormals);
    void updateCurves(int meshId, const float* points, uint32_t numPoints, const float* pointInfo);

private:
    void createContext();
    void createPipeline(bool motion, bool curves);
    void linkPipeline();
    void destroyCameraShader();
    // Recompiles the pipeline with or without the motion flags (T-59: about 4-8 % slower
    // with them, so only scenes with object motion get them), the curve intersector (only
    // scenes with hair) and the launch parameters in bound (kBindable bits) fixed at zero.
    // In the background (real time, RS and F12 unless TLX_COMPILE_WAIT), a special module
    // compiles on the store's worker and the generic one renders until it is ready: a
    // feature switched on never waits for a compile (43-108 s cold).
    void ensurePipeline(bool motion, bool curves, uint32_t bound, bool background = false);
    static OptixPipelineCompileOptions pipelineOptionsFor(bool motion, bool curves);
    // The main module from the process-wide store (T-80): compiled once for every Renderer;
    // without wait, nullptr until a background compile has it.
    OptixModule compileModule(bool motion, bool curves, uint32_t bound, bool wait) const;
    static OptixModule buildModule(OptixDeviceContext context, const std::string& ptx,
                                   OptixModuleCompileOptions options, bool motion, bool curves, uint32_t bound);
    void installModule(OptixModule module, uint32_t bound);
public:
    // Background compiles of the modules used recently (Mirage/modules.txt), e.g. after an
    // update; and the store's queued plus running background compiles.
    void prefetchModules();
    static unsigned int pendingCompiles();
    // Whether a new Renderer would start without compiling the generic module; if not,
    // its compile starts in the background. True as well after that compile failed: the
    // Renderer then reports the error.
    static bool kernelReady(const std::string& kernelDir);
private:
    // Before a render's path launches: features that are off in p are compiled out (T-59:
    // the path kernel then spills about half as much, ~30 % faster).
    void specialize(const LaunchParams& p);
    // Before every launch: a parameter compiled in as zero but set in p is unbound (and
    // stays unbound, so launches that disagree do not recompile back and forth).
    void checkBound(const LaunchParams& p);
    void uploadParams(const LaunchParams& p);
    void createSbt();
    void computeTables();
public:
    // True displacement: the material's Displacement output at mesh vertices (tlx_eval_displacement).
    void evalDisplacement(uint32_t material, uint32_t count, const float* points, const float* objectToWorld,
                          const float* textureSpace, float* offsets);
private:
    void buildScene();
    void buildLights();
    LaunchParams launchParams();
    void launchAux(unsigned int pass);
    void resolve();
    void prepareAccumulation(uint32_t width, uint32_t height);
    void denoiseTemporal(bool history, bool upscale);
    void uploadParamsAsync(const LaunchParams& p);
    void buildGas(Mesh& mesh, bool update);

    cudaStream_t stream_ = nullptr;
    OptixDeviceContext context_ = nullptr;
    OptixModule module_ = nullptr;
    OptixProgramGroup raygenGroup_ = nullptr;
    OptixProgramGroup tablesGroup_ = nullptr;
    OptixProgramGroup auxGroup_ = nullptr;
    OptixProgramGroup restirGroup_ = nullptr;
    OptixProgramGroup displaceGroup_ = nullptr;
    OptixProgramGroup missGroup_ = nullptr;
    OptixProgramGroup shadowMissGroup_ = nullptr;
    OptixProgramGroup hitGroup_ = nullptr;
    OptixModule curveModule_ = nullptr;          // OptiX's round Catmull-Rom intersector
    OptixProgramGroup curveHitGroup_ = nullptr;  // hit group 1: round curves
    OptixProgramGroup ribbonHitGroup_ = nullptr; // hit group 2: ribbons (__intersection__curve_ribbon)
    OptixPipeline pipeline_ = nullptr;
    OptixPipelineCompileOptions pipelineOptions_ = {};
    OptixModuleCompileOptions moduleOptions_ = {};
    std::string kernelDir_;
    std::shared_ptr<const std::string> mainPtx_;  // device.ptx, shared with the store's compiles
    size_t ptxHash_ = 0;
    bool pipelineMotion_ = false;
    bool pipelineCurves_ = false;
    uint32_t pipelineBound_ = 0;  // kBindable bits compiled in as zero
    OptixModule genericModule_ = nullptr;  // nothing bound; module_ is this or a special one (store-owned)
    uint32_t wantedBound_ = 0;
    uint32_t unbindable_ = 0;     // bits found set in a launch while bound
    bool specializeOn_ = true;    // TLX_SPECIALIZE=0: no bound values (A/B runs)
    bool compileWait_ = false;    // TLX_COMPILE_WAIT=1: F12 and RS wait for the special module (timings)
    std::string oslCameraPtx_, oslCameraEntry_;  // the camera shader set last, for recompiles

    // OSL camera shader: renderer services, OSL's shadeops and the shader group, as
    // direct callables 0, 1 and 2.
    // Unresolved renderer services of the shadeops library get generated stubs
    // (callable 3) that report failure.
    OptixModule oslServicesModule_ = nullptr, oslShadeopsModule_ = nullptr, oslCameraModule_ = nullptr;
    OptixModule oslStubsModule_ = nullptr;
    OptixProgramGroup oslServicesGroup_ = nullptr, oslShadeopsGroup_ = nullptr, oslCameraGroup_ = nullptr;
    OptixProgramGroup oslStubsGroup_ = nullptr;
    std::string oslServicesPtx_;
    std::string oslShadeopsPtx_;  // source of oslShadeopsModule_, to reuse it
    DeviceBuffer callableRecords_;

    DeviceBuffer raygenRecord_, tablesRecord_, auxRecord_, restirRecord_, displaceRecord_, missRecord_, hitRecord_;
    OptixShaderBindingTable restirSbt_ = {};
    OptixShaderBindingTable sbt_ = {};
    OptixShaderBindingTable tablesSbt_ = {};
    OptixShaderBindingTable displaceSbt_ = {};
    OptixShaderBindingTable auxSbt_ = {};
    DeviceBuffer tables_;

    std::vector<Mesh> meshes_;
    std::vector<OptixInstance> instances_;
    DeviceBuffer instanceBuffer_, iasBuffer_, meshRecords_;
    // Object motion blur: instance index -> transforms at shutter open and close.
    struct InstanceMotion { uint32_t instance; float open[12], close[12]; };
    std::vector<InstanceMotion> motion_;
    DeviceBuffer motionTransforms_, rayTimes_;
    OptixTraversableHandle ias_ = 0;
    bool sceneDirty_ = true;
    // The instance tree is refitted when only transforms changed since it was built.
    std::vector<OptixTraversableHandle> iasLayout_;
    DeviceBuffer iasTemp_;
    bool lastIasRefit_ = false;
    uint32_t gasRefits_ = 0;

    std::vector<Texture*> textures_;  // null = free slot
    int cameraTextures_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};  // OSL camera texture() slots
    DeviceBuffer textureObjects_, textureFlags_, textureTiles_;
    DeviceBuffer instanceInfo_;
    uint32_t numInstanceInfo_ = 0;
    DeviceBuffer shadowSets_;
    uint32_t numShadowSets_ = 0;
    DeviceBuffer emitterLinks_;
    uint32_t numEmitterLinks_ = 0;
    bool texturesDirty_ = true;

    Environment env_;
    Texture* cameraEnv_ = nullptr;  // tlx_set_camera_environment
    DeviceBuffer bakeBuffer_;
    DeviceBuffer decals_, decalLayers_;  // Dekal decals (setDecals)
    uint32_t numDecals_ = 0, numDecalLayers_ = 0;
    DeviceBuffer strokeKeys_, strokeNormals_;  // open-addressing table, strokeCapacity_ slots
    uint32_t strokeCapacity_ = 0;
    DeviceBuffer brushSrc_;  // NPR erode / spill: outColor before the pass
    tlx::Glare glare_;
    DeviceBuffer glareImage_, glarePass_;  // the final image with glare, and the light it added
    tlx::GlareParams glareParams() const;
    const DeviceBuffer& withGlare(const DeviceBuffer& image, uint32_t width, uint32_t height, size_t pitch);
    uint32_t numDeviceLights_ = 0;  // analytic lights plus the environment
    int envLightIndex_ = -1;
    unsigned int portsOff_ = 0;  // TLX_PORTS_OFF, see PortFlags

    std::vector<TlxMaterial> hostMaterials_;
    std::vector<TlxVolume> hostVolumes_;
    bool anyHeterogeneous_ = false;
    DeviceBuffer volumeBuffer_;
    DeviceBuffer materialBuffer_;
    DeviceBuffer nodeOps_, nodeConsts_;
    uint32_t numNodeOps_ = 0;
    bool anyTransparent_ = false;
    bool anySubsurface_ = false, anyDispersion_ = false, anyCoat_ = false, anySheen_ = false, anyAnisotropic_ = false;
    bool anyAo_ = false;          // some node program has Ambient Occlusion
    bool anyCoatNormal_ = false;  // a coat with its own normal (Coat Normal)
    float materialEmissionWeight(uint32_t id) const;

    std::vector<TlxLight> hostLights_;
    std::vector<TriangleLight> hostTriangles_;
    DeviceBuffer lightBuffer_, triangleBuffer_, cdfBuffer_, pickPdfBuffer_;
    float lightWeightTotal_ = 0.0f;
    bool lightsDirty_ = true;
    float triangleAreaPdf_ = 0.0f;  // Cycles' light distribution: an emissive triangle's pick pdf per unit area

    // Accumulation (see LaunchParams) and the resolved averages.
    DeviceBuffer accum_, accumHalf_, accumAlbedo_, accumNormal_, accumPassNormal_, params_;
    DeviceBuffer pixelSamples_, converged_, convergedTmp_, activeCount_, activeList_;
    DeviceBuffer outColor_, outAlbedo_, outNormal_, outPassNormal_;
    uint32_t accumWidth_ = 0, accumHeight_ = 0, accumSamples_ = 0;
    uint32_t activePixels_ = 0;
    bool resolved_ = false;

    // Point splats (T-95): the set, the nearest first hit per pixel over a final render's
    // samples (float bits), the splat sums (rgb, hits), and whether shade and splat are current.
    Points points_;
    DeviceBuffer depthMin_, pointAccum_;
    bool pointDepthReady_ = false, pointShadeValid_ = false, pointSplatValid_ = false;
    float3 pointAmbient_ = {0.0f, 0.0f, 0.0f};
    float pointAoDistance_ = 0.0f;
    uint32_t pointAoRays_ = 1, pointAoSmooth_ = 0;  // AO rays per point; groups each side averaged
    PointCamera pointCamera(const LaunchParams& p) const;
    void shadePoints();

    // OptiX denoiser, created on first use; state sized for denoiserWidth_ x denoiserHeight_.
    OptixDenoiser denoiser_ = nullptr;
    DeviceBuffer denoiserState_, denoiserScratch_, denoiserAverage_, denoised_;
    size_t denoiserStateSize_ = 0, denoiserScratchSize_ = 0, denoiserAverageScratch_ = 0;
    uint32_t denoiserWidth_ = 0, denoiserHeight_ = 0;
    bool denoisedValid_ = false;

    // Real-time mode: per-pixel history of the previous frame and the radiance cache.
    DeviceBuffer nprId_;       // NPR: instance per pixel, for outlines between objects
    DeviceBuffer history_[2];  // AUX_HISTORY running averages, indexed like gbuffer_
    DeviceBuffer reservoirs_[3];  // [cur] initial + temporal, then out / prev alternate
    int resOut_ = 1, resPrev_ = 2;
    DeviceBuffer gbuffer_[2], gnormal_[2], flow_;
    int gCur_ = 0;
    DeviceBuffer cacheKeys_, cacheAccum_, cacheValue_;
    uint32_t rtWidth_ = 0, rtHeight_ = 0;
    bool rtHistory_ = false;
    // Still view (milestone 8.1): frames since the camera, view size or scene last changed.
    uint32_t stillFrames_ = 0;
    uint32_t stillSamples_ = 0;  // unbiased samples traced since the view went still
    uint32_t rtOutWidth_ = 0, rtOutHeight_ = 0;
    TlxCamera prevCamera_ = {};
    // OSL camera reprojection (milestone 9): the baked lens and what it was baked for.
    static constexpr int kLensRes = 512, kLensInvRes = 256;
    DeviceBuffer lensDir_, lensOrigin_, lensInverse_;
    DeviceBuffer frameColor_;  // copy of outColor_ for AUX_HISTORY's background clamp
    uint32_t lensShaderGen_ = 1;  // bumped by setCameraShader
    struct LensKey {
        uint32_t shader;
        float raster[4], sensor[2], aperture[2], focal;
    } lensKey_ = {};
    bool lensInvertible_ = false;
    float lensFolded_ = 0.0f;
    bool lensNoisy_ = false;  // lens samples' throughput varies: the background needs history
    bool bakeLens(const LaunchParams& base);
    // Baked lens mode: tables for primary rays without the shader.
    DeviceBuffer lensBDir_, lensBOrg_, lensBPupil_, lensBShape_;
    LensKey lensBKey_ = {};
    void bakeLensTables(LaunchParams& p, bool realtime);
    OptixDenoiser temporalDenoiser_ = nullptr;
    // Output and internal guide layers alternate between this frame and the previous;
    // with upscaling they are twice the input size.
    DeviceBuffer tdState_, tdScratch_, tdGuide_[2], tdOut_[2];
    size_t tdStateSize_ = 0, tdScratchSize_ = 0, tdAverageScratch_ = 0, tdGuidePixel_ = 0;
    uint32_t tdWidth_ = 0, tdHeight_ = 0;
    int tdGuideCur_ = 0;
    bool tdUpscale_ = false, rtUpscale_ = false;
    // Page-locked readback, two slots so a pipelined copy can run while the caller uses
    // the other; the copies go on their own stream.
    cudaStream_t copyStream_ = nullptr;
    // Page-locked staging for launch parameters: copies from pageable memory may block
    // the host until the stream's earlier work is done. A ring of slots, each reused only
    // after the frames that read it have been waited for.
    static constexpr int kParamSlots = 16;
    LaunchParams* paramStage_ = nullptr;
    int paramStageNext_ = 0;
    cudaEvent_t copyDone_[2] = {};
    float* pinned_[2] = {};
    size_t pinnedBytes_ = 0;
    uint32_t pinnedSize_[2][2] = {};
    bool pinnedPending_[2] = {};  // copy enqueued and not yet waited for
    bool pinnedHasFrame_[2] = {};  // holds (or is receiving) a pipelined frame
    float pinnedBuildMs_[2] = {};
    int pinnedSlot_ = 0;
    const float* framePixels_ = nullptr;
    cudaEvent_t events_[2][6] = {};  // per readback slot: frame start ... copy end
    TlxFrameStats frameStats_ = {};

    TlxCamera camera_ = {};
    TlxSettings settings_ = {{0.0f, 0.0f, 0.0f}, 12, 0, 0, 0.0f, 16};
};

}  // namespace tlx
