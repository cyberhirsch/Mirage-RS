#include "renderer.h"

#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        const cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess)                                                      \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(err_) \
                                     + " (" #call ")");                               \
    } while (0)

#define OPTIX_CHECK(call)                                                                   \
    do {                                                                                    \
        const OptixResult res_ = (call);                                                    \
        if (res_ != OPTIX_SUCCESS)                                                          \
            throw std::runtime_error(std::string("OptiX: ") + optixGetErrorString(res_)     \
                                     + " (" #call ")");                                     \
    } while (0)

#define OPTIX_CHECK_LOG(call)                                                               \
    do {                                                                                    \
        const OptixResult res_ = (call);                                                    \
        if (res_ != OPTIX_SUCCESS)                                                          \
            throw std::runtime_error(std::string("OptiX: ") + optixGetErrorString(res_)     \
                                     + " (" #call ")\n" + std::string(log, logSize));       \
    } while (0)

namespace tlx {

namespace {

template <typename T>
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct EmptyData {};

constexpr float kPi = 3.14159265358979323846f;

void logCallback(unsigned int level, const char* tag, const char* message, void*)
{
    std::fprintf(stderr, "[mirage][optix %u][%s] %s\n", level, tag, message);
}

std::string readFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open kernel file: " + path);
    std::stringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

// A PTX module defining every function that `library` declares .extern and `defined`
// does not define, each returning 0, plus one direct callable so a program group can
// carry the module into the pipeline. Camera shaders never reach these functions
// (texture lookups, tracing, closures), but OptiX must resolve them to link.
std::string stubPtx(const std::string& library, const std::string& defined)
{
    auto header = [&](const char* directive) {
        const size_t at = library.find(directive);
        return at == std::string::npos ? std::string() : library.substr(at, library.find('\n', at) - at);
    };
    std::string out = header(".version") + "\n" + header(".target") + "\n" + header(".address_size") + "\n\n";
    out += ".visible .func __direct_callable__tlx_osl_stubs()\n{\n\tret;\n}\n";
    std::set<std::string> stubbed;
    const std::string keyword = ".extern .func";
    for (size_t at = library.find(keyword); at != std::string::npos; at = library.find(keyword, at + 1)) {
        const size_t end = library.find(';', at);
        if (end == std::string::npos)
            break;
        std::string decl = library.substr(at + keyword.size(), end - at - keyword.size());
        // decl: [(.param .bN func_retval0)] name ( params )
        size_t pos = decl.find_first_not_of(" \t\r\n");
        std::string retType;
        if (pos != std::string::npos && decl[pos] == '(') {
            const size_t close = decl.find(')', pos);
            const std::string ret = decl.substr(pos, close - pos);
            retType = ret.find(".b64") != std::string::npos ? "b64" : ret.find(".f32") != std::string::npos ? "f32" : "b32";
            pos = close + 1;
        }
        const size_t nameStart = decl.find_first_not_of(" \t\r\n", pos);
        size_t nameEnd = nameStart;
        while (nameEnd < decl.size() && (std::isalnum((unsigned char)decl[nameEnd]) || decl[nameEnd] == '_' || decl[nameEnd] == '$'))
            ++nameEnd;
        const std::string name = decl.substr(nameStart, nameEnd - nameStart);
        // Definitions read "name(", declarations "name\n(" and calls "name, (".
        if (library.find(name + "(") != std::string::npos || defined.find(name + "(") != std::string::npos
            || !stubbed.insert(name).second)
            continue;
        out += "\n.visible .func" + decl + "\n{\n";
        if (retType == "f32")
            out += "\tst.param.f32 [func_retval0], 0f00000000;\n";
        else if (!retType.empty())
            out += "\tst.param." + retType + " [func_retval0], 0;\n";
        out += "\tret;\n}\n";
    }
    return out;
}

// Must match the device-side weight of emissive triangles hit by BSDF rays.
float luminance(const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

float3 f3(const float* v) { return make_float3(v[0], v[1], v[2]); }

// Launch parameters that switch whole features on: when zero in a render they are
// compiled in as zero (Renderer::specialize), and the compiler drops those features.
struct Bindable {
    size_t offset, size;
    const char* name;
};
#define TLX_BINDABLE(f) {offsetof(LaunchParams, f), sizeof(LaunchParams::f), #f}
constexpr Bindable kBindable[] = {
    TLX_BINDABLE(numVolumes), TLX_BINDABLE(anyHeterogeneous), TLX_BINDABLE(realtime), TLX_BINDABLE(restir),
    TLX_BINDABLE(cache), TLX_BINDABLE(npr), TLX_BINDABLE(nprUseBands), TLX_BINDABLE(nprStrokes),
    TLX_BINDABLE(clipCount), TLX_BINDABLE(clipBoxCount), TLX_BINDABLE(numDecals), TLX_BINDABLE(portsOff),
    TLX_BINDABLE(anyTransparent), TLX_BINDABLE(anySubsurface), TLX_BINDABLE(anyDispersion), TLX_BINDABLE(anyCoat),
    TLX_BINDABLE(anySheen), TLX_BINDABLE(anyAnisotropic), TLX_BINDABLE(filterGlossy), TLX_BINDABLE(clampDirect),
    TLX_BINDABLE(clampIndirect), TLX_BINDABLE(camOrtho), TLX_BINDABLE(camLensRadius), TLX_BINDABLE(camMotion),
    TLX_BINDABLE(numShadowSets), TLX_BINDABLE(envCameraTexture), TLX_BINDABLE(numRayTimes), TLX_BINDABLE(lensBaked),
    TLX_BINDABLE(lightPathFullWeight), TLX_BINDABLE(transparentBackground), TLX_BINDABLE(anyCoatNormal), TLX_BINDABLE(anyAo),
};
static_assert(sizeof(kBindable) / sizeof(kBindable[0]) <= 32, "kBindable bits fit a uint32_t");
#undef TLX_BINDABLE
constexpr unsigned int kNumBindable = sizeof(kBindable) / sizeof(kBindable[0]);

// What a bound parameter compiles in as: OptiX reads the field's whole size from here.
alignas(8) constexpr unsigned char kZeroBytes[8] = {};
constexpr bool bindablesFitZeroBytes()
{
    for (const Bindable& b : kBindable)
        if (b.size > sizeof(kZeroBytes))
            return false;
    return true;
}
static_assert(bindablesFitZeroBytes(), "a kBindable field is wider than kZeroBytes");

uint32_t zeroFields(const LaunchParams& p)
{
    uint32_t z = 0;
    for (unsigned int i = 0; i < kNumBindable; ++i)
        if (std::memcmp(reinterpret_cast<const unsigned char*>(&p) + kBindable[i].offset, kZeroBytes, kBindable[i].size) == 0)
            z |= 1u << i;
    return z;
}

}  // namespace

// --- DeviceBuffer ----------------------------------------------------------

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& o) noexcept
{
    if (this != &o) {
        free();
        ptr_ = o.ptr_;
        size_ = o.size_;
        o.ptr_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

void DeviceBuffer::reserve(size_t bytes)
{
    if (bytes <= size_)
        return;
    free();
    CUDA_CHECK(cudaMalloc(&ptr_, bytes));
    size_ = bytes;
}

void DeviceBuffer::upload(const void* data, size_t bytes)
{
    if (bytes == 0)
        return;
    reserve(bytes);
    CUDA_CHECK(cudaMemcpy(ptr_, data, bytes, cudaMemcpyHostToDevice));
}

void DeviceBuffer::uploadAsync(const void* data, size_t bytes, cudaStream_t stream)
{
    if (bytes == 0)
        return;
    reserve(bytes);
    CUDA_CHECK(cudaMemcpyAsync(ptr_, data, bytes, cudaMemcpyHostToDevice, stream));
}

void DeviceBuffer::free()
{
    if (ptr_)
        cudaFree(ptr_);
    ptr_ = nullptr;
    size_ = 0;
}

// --- Texture ---------------------------------------------------------------

Texture::Texture(const void* pixels, uint32_t width, uint32_t height, int format, int filter, int wrapU, int wrapV)
{
    if (!pixels || width == 0 || height == 0)
        throw std::runtime_error("addTexture: empty image");
    const bool half = format == TLX_TEX_RGBA16F;
    const bool full = format == TLX_TEX_RGBA32F;
    const bool wide = format == TLX_TEX_RGBA16_SRGB;
    const cudaChannelFormatDesc desc = half ? cudaCreateChannelDescHalf4()
                                     : full ? cudaCreateChannelDesc<float4>()
                                     : wide ? cudaCreateChannelDesc<ushort4>()
                                            : cudaCreateChannelDesc<uchar4>();
    const size_t rowBytes = size_t(width) * (full ? 16 : half || wide ? 8 : 4);
    CUDA_CHECK(cudaMallocArray(&array_, &desc, width, height));
    CUDA_CHECK(cudaMemcpy2DToArray(array_, 0, 0, pixels, rowBytes, rowBytes, height, cudaMemcpyHostToDevice));

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = array_;

    cudaTextureDesc tex = {};
    auto mode = [](int wrap) {
        return wrap == TLX_WRAP_EXTEND ? cudaAddressModeClamp
             : wrap == TLX_WRAP_CLIP   ? cudaAddressModeBorder
                                       : cudaAddressModeWrap;
    };
    tex.addressMode[0] = mode(wrapU);
    tex.addressMode[1] = mode(wrapV);
    tex.filterMode = filter == TLX_FILTER_CLOSEST ? cudaFilterModePoint : cudaFilterModeLinear;
    tex.readMode = half || full ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
    // sRGB is decoded in the kernel after filtering, as Cycles does for byte and 16-bit
    // images; decoding each texel first (tex.sRGB) brightens filtered edges.
    srgb_ = format == TLX_TEX_RGBA8_SRGB || wide;
    width_ = width;
    height_ = height;
    tex.normalizedCoords = 1;
    CUDA_CHECK(cudaCreateTextureObject(&object_, &res, &tex, nullptr));
}

Texture::Texture(const float* values, uint32_t width, uint32_t height, uint32_t depth, uint32_t channels,
                 int filter)
{
    if (!values || width == 0 || height == 0 || depth == 0)
        throw std::runtime_error("addTexture3d: empty grid");
    if (channels != 1 && channels != 4)
        throw std::runtime_error("addTexture3d: channels must be 1 or 4");
    const cudaChannelFormatDesc desc = channels == 1 ? cudaCreateChannelDesc<float>() : cudaCreateChannelDesc<float4>();
    const cudaExtent extent = make_cudaExtent(width, height, depth);
    CUDA_CHECK(cudaMalloc3DArray(&array_, &desc, extent));
    cudaMemcpy3DParms copy = {};
    copy.srcPtr = make_cudaPitchedPtr(const_cast<float*>(values), size_t(width) * channels * sizeof(float), width,
                                      height);
    copy.dstArray = array_;
    copy.extent = extent;
    copy.kind = cudaMemcpyHostToDevice;
    CUDA_CHECK(cudaMemcpy3D(&copy));

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = array_;
    cudaTextureDesc tex = {};
    for (int k = 0; k < 3; ++k)
        tex.addressMode[k] = cudaAddressModeBorder;  // background 0 outside the grid's box
    tex.filterMode = filter == TLX_FILTER_CLOSEST ? cudaFilterModePoint : cudaFilterModeLinear;
    tex.readMode = cudaReadModeElementType;
    tex.normalizedCoords = 1;
    width_ = width;
    height_ = height;
    CUDA_CHECK(cudaCreateTextureObject(&object_, &res, &tex, nullptr));
}

Texture::~Texture()
{
    if (object_) cudaDestroyTextureObject(object_);
    if (array_) cudaFreeArray(array_);
}

// --- Renderer --------------------------------------------------------------

namespace {
OptixDeviceContext storeContext(OptixLogCallback log);  // the module store's (below)
}

Renderer::Renderer(const std::string& kernelDir) : kernelDir_(kernelDir)
{
    if (const char* off = std::getenv("TLX_PORTS_OFF"))
        portsOff_ = unsigned(std::strtoul(off, nullptr, 0));
    if (const char* spec = std::getenv("TLX_SPECIALIZE"))
        specializeOn_ = std::strtol(spec, nullptr, 0) != 0;
    if (const char* wait = std::getenv("TLX_COMPILE_WAIT"))
        compileWait_ = std::strtol(wait, nullptr, 0) != 0;
    createContext();
    mainPtx_ = std::make_shared<const std::string>(readFile(kernelDir + "/device.ptx"));
    ptxHash_ = std::hash<std::string>()(*mainPtx_);
    createPipeline(false, false);
    createSbt();
    computeTables();
    TlxMaterial grey = {};
    grey.base_color[0] = grey.base_color[1] = grey.base_color[2] = 0.8f;
    grey.specular_tint[0] = grey.specular_tint[1] = grey.specular_tint[2] = 1.0f;
    grey.base_color_tex = grey.roughness_tex = grey.emission_tex = grey.metallic_tex = -1;
    grey.normal_tex = grey.bump_tex = -1;
    grey.weight = 1.0f;
    grey.weight_reg = grey.program = -1;
    grey.base_color_reg = grey.roughness_reg = grey.metallic_reg = grey.transmission_reg = -1;
    grey.emission_color_reg = grey.emission_strength_reg = grey.normal_reg = grey.bump_reg = -1;
    grey.specular_reg = grey.coat_normal_reg = -1;
    grey.roughness = 0.5f;
    grey.ior = 1.5f;
    grey.specular_ior_level = 0.5f;
    setMaterials(&grey, 1);
}

Renderer::~Renderer()
{
    // Device resources must go before the context they were used with.
    clearScene();
    if (pipeline_) optixPipelineDestroy(pipeline_);
    destroyCameraShader();
    if (oslShadeopsGroup_) optixProgramGroupDestroy(oslShadeopsGroup_);
    if (oslShadeopsModule_) optixModuleDestroy(oslShadeopsModule_);
    if (oslServicesGroup_) optixProgramGroupDestroy(oslServicesGroup_);
    if (oslStubsGroup_) optixProgramGroupDestroy(oslStubsGroup_);
    if (oslStubsModule_) optixModuleDestroy(oslStubsModule_);
    if (oslServicesModule_) optixModuleDestroy(oslServicesModule_);
    if (hitGroup_) optixProgramGroupDestroy(hitGroup_);
    if (curveHitGroup_) optixProgramGroupDestroy(curveHitGroup_);
    if (ribbonHitGroup_) optixProgramGroupDestroy(ribbonHitGroup_);
    if (curveModule_) optixModuleDestroy(curveModule_);
    if (shadowMissGroup_) optixProgramGroupDestroy(shadowMissGroup_);
    if (missGroup_) optixProgramGroupDestroy(missGroup_);
    if (denoiser_) optixDenoiserDestroy(denoiser_);
    if (temporalDenoiser_) optixDenoiserDestroy(temporalDenoiser_);
    if (copyStream_) cudaStreamSynchronize(copyStream_);
    for (float* p : pinned_)
        if (p) cudaFreeHost(p);
    for (cudaEvent_t e : copyDone_)
        if (e) cudaEventDestroy(e);
    if (copyStream_) cudaStreamDestroy(copyStream_);
    if (paramStage_) cudaFreeHost(paramStage_);
    for (auto& set : events_)
        for (cudaEvent_t e : set)
            if (e) cudaEventDestroy(e);
    if (restirGroup_) optixProgramGroupDestroy(restirGroup_);
    if (auxGroup_) optixProgramGroupDestroy(auxGroup_);
    if (tablesGroup_) optixProgramGroupDestroy(tablesGroup_);
    if (raygenGroup_) optixProgramGroupDestroy(raygenGroup_);
    // The main modules and the context are the store's: they stay for the next Renderer.
    if (stream_) cudaStreamDestroy(stream_);
}

void Renderer::createContext()
{
    CUDA_CHECK(cudaFree(nullptr));  // initialise the primary context
    CUDA_CHECK(cudaStreamCreate(&stream_));
    OPTIX_CHECK(optixInit());
    context_ = storeContext(&logCallback);
}

// Curve trees: built to allow refits and with vertex access for the hit programs; the
// curve intersector is compiled with the same flags.
static constexpr unsigned int kCurveBuildFlags =
    OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS;

OptixPipelineCompileOptions Renderer::pipelineOptionsFor(bool motion, bool curves)
{
    OptixPipelineCompileOptions o = {};
    // Object motion blur: a motion transform between an instance and its mesh (graph depth 3),
    // compiled in only for scenes with motion (ensurePipeline).
    o.usesMotionBlur = motion ? 1 : 0;
    o.traversableGraphFlags = motion ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY
                                     : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    o.numPayloadValues = 12;  // shadow rays: state, tint, volume optical depth, crossings
    o.numAttributeValues = 2;
    o.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    o.pipelineLaunchParamsVariableName = "params";
    o.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE
                             | (curves ? OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM : 0u);
    return o;
}

// Threads for one module compile (TLX_COMPILE_THREADS, default 4): OptiX splits the compile
// into tasks; a cap keeps the shared machine usable.
static unsigned int compileThreads()
{
    if (const char* n = std::getenv("TLX_COMPILE_THREADS"))
        return unsigned(std::max(1L, std::strtol(n, nullptr, 0)));
    return std::max(1u, std::min(4u, std::thread::hardware_concurrency()));
}

// optixModuleCreateWithTasks on a small pool: each task may hand out further tasks.
static OptixResult createModuleWithTasks(OptixDeviceContext context, const OptixModuleCompileOptions& options,
                                         const OptixPipelineCompileOptions& pipelineOptions, const std::string& ptx,
                                         char* log, size_t* logSize, OptixModule* module)
{
    OptixTask first = nullptr;
    OptixResult r = optixModuleCreateWithTasks(context, &options, &pipelineOptions, ptx.data(), ptx.size(), log,
                                               logSize, module, &first);
    if (r != OPTIX_SUCCESS)
        return r;
    std::mutex m;
    std::condition_variable cv;
    std::deque<OptixTask> queue{first};
    unsigned int busy = 0;
    const unsigned int threads = compileThreads();
    auto work = [&] {
        std::vector<OptixTask> more(threads * 4);
        for (;;) {
            OptixTask task;
            {
                std::unique_lock<std::mutex> lock(m);
                cv.wait(lock, [&] { return !queue.empty() || busy == 0; });
                if (queue.empty())
                    return;
                task = queue.front();
                queue.pop_front();
                ++busy;
            }
            unsigned int n = 0;
            optixTaskExecute(task, more.data(), unsigned(more.size()), &n);
            {
                std::lock_guard<std::mutex> lock(m);
                queue.insert(queue.end(), more.begin(), more.begin() + n);
                --busy;
            }
            cv.notify_all();
        }
    };
    std::vector<std::thread> pool;
    for (unsigned int i = 1; i < threads; ++i)
        pool.emplace_back(work);
    work();
    for (std::thread& t : pool)
        t.join();
    OptixModuleCompileState state = OPTIX_MODULE_COMPILE_STATE_FAILED;
    optixModuleGetCompilationState(*module, &state);
    return state == OPTIX_MODULE_COMPILE_STATE_COMPLETED ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_INPUT;
}

// --- Module store (T-80) --------------------------------------------------------------
// One OptiX context and the main modules for the whole process, shared by every Renderer
// (each viewport, real time, F12): a module compiles once, and a Renderer that goes away
// never waits for a compile. Background compiles run one at a time, newest request first,
// on a worker thread; a caller that must wait compiles on its own thread a module no one
// has started, or waits for the one running. Modules live until the process ends.
namespace {

class ModuleStore {
public:
    struct Key {
        size_t ptx;
        bool motion, curves;
        uint32_t bound;
        int regs, opt;
        bool operator<(const Key& o) const
        {
            return std::tie(ptx, motion, curves, bound, regs, opt) < std::tie(o.ptx, o.motion, o.curves, o.bound, o.regs, o.opt);
        }
    };
    using Job = std::function<OptixModule()>;

    static ModuleStore& get()
    {
        static ModuleStore* store = new ModuleStore();  // never destroyed: modules outlive Renderers
        return *store;
    }

    OptixDeviceContext context(OptixLogCallback log)
    {
        std::lock_guard<std::mutex> lock(m_);
        if (!context_) {
            OptixDeviceContextOptions options = {};
            options.logCallbackFunction = log;
            options.logCallbackLevel = 2;  // errors and warnings
            if (std::getenv("TLX_OPTIX_LOG"))  // compile feedback: registers and spills per program
                options.logCallbackLevel = 4;
            OPTIX_CHECK(optixDeviceContextCreate(nullptr, &options, &context_));
            setCache();
        }
        return context_;
    }

    OptixModule find(const Key& key, const Job& job, bool wait)
    {
        std::unique_lock<std::mutex> lock(m_);
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            it = entries_.emplace(key, Entry{}).first;
            it->second.job = job;
            if (!wait) {
                queue_.push_back(key);
                startWorker();
                cv_.notify_all();
            }
        }
        Entry& e = it->second;
        if (e.state == DONE) {
            if (wait && !e.module)
                throw std::runtime_error(e.error);
            return e.module;
        }
        if (!wait)
            return nullptr;
        if (e.state == QUEUED) {
            run(lock, e);
        } else {
            cv_.wait(lock, [&] { return e.state == DONE; });
        }
        if (!e.module)
            throw std::runtime_error(e.error);
        return e.module;
    }

    bool failed(const Key& key)
    {
        std::lock_guard<std::mutex> lock(m_);
        const auto it = entries_.find(key);
        return it != entries_.end() && it->second.state == DONE && !it->second.module;
    }

    unsigned int pending()
    {
        std::lock_guard<std::mutex> lock(m_);
        unsigned int n = running_;
        for (const Key& k : queue_)
            n += entries_.at(k).state == QUEUED ? 1u : 0u;
        return n;
    }

private:
    enum State { QUEUED, RUNNING, DONE };
    struct Entry {
        State state = QUEUED;
        OptixModule module = nullptr;
        std::string error;
        Job job;
    };

    // Compiles e's module with m_ released; m_ held again on return.
    void run(std::unique_lock<std::mutex>& lock, Entry& e)
    {
        e.state = RUNNING;
        ++running_;
        Job job = std::move(e.job);
        lock.unlock();
        OptixModule module = nullptr;
        std::string error;
        try {
            module = job();
        } catch (const std::exception& ex) {
            error = ex.what();
        }
        lock.lock();
        e.module = module;
        e.error = module ? std::string() : (error.empty() ? std::string("module compile failed") : error);
        e.state = DONE;
        --running_;
        cv_.notify_all();
    }

    void startWorker()
    {
        if (worker_)
            return;
        worker_ = true;
        std::thread([this] {
            std::unique_lock<std::mutex> lock(m_);
            for (;;) {
                cv_.wait(lock, [&] { return !queue_.empty(); });
                const Key k = queue_.back();
                queue_.pop_back();
                Entry& e = entries_.at(k);
                if (e.state == QUEUED)
                    run(lock, e);
            }
        }).detach();
    }

    // Mirage's own OptiX disk cache (OPTIX_CACHE_PATH, if set, wins), large enough for every
    // module a few scenes use (about 12 MB each): the default one is shared with Cycles.
    void setCache()
    {
        if (std::getenv("OPTIX_CACHE_PATH"))
            return;
        std::string dir;
#ifdef _WIN32
        if (const char* base = std::getenv("LOCALAPPDATA"))
            dir = std::string(base) + "\\Mirage\\OptixCache";
#else
        if (const char* base = std::getenv("XDG_CACHE_HOME"))
            dir = std::string(base) + "/mirage/optix";
        else if (const char* home = std::getenv("HOME"))
            dir = std::string(home) + "/.cache/mirage/optix";
#endif
        if (dir.empty())
            return;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (optixDeviceContextSetCacheLocation(context_, dir.c_str()) == OPTIX_SUCCESS)
            optixDeviceContextSetCacheDatabaseSizes(context_, size_t(3) << 30, size_t(4) << 30);
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::map<Key, Entry> entries_;
    std::vector<Key> queue_;  // background requests, newest last
    unsigned int running_ = 0;
    bool worker_ = false;
    OptixDeviceContext context_ = nullptr;
};

// Mirage/modules.txt next to the cache: the special modules used recently, one
// "motion curves bound" per line, for prefetchModules after an update.
std::string modulesListPath()
{
#ifdef _WIN32
    const char* base = std::getenv("LOCALAPPDATA");
    return base ? std::string(base) + "\\Mirage\\modules.txt" : std::string();
#else
    const char* home = std::getenv("HOME");
    return home ? std::string(home) + "/.cache/mirage/modules.txt" : std::string();
#endif
}

OptixDeviceContext storeContext(OptixLogCallback log) { return ModuleStore::get().context(log); }

std::mutex g_modulesListMutex;

void rememberModule(bool motion, bool curves, uint32_t bound)
{
    const std::string path = modulesListPath();
    if (path.empty())
        return;
    std::lock_guard<std::mutex> lock(g_modulesListMutex);
    static std::set<std::tuple<bool, bool, uint32_t>> seen;
    if (!seen.insert({motion, curves, bound}).second)
        return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::vector<std::string> lines;
    {
        std::ifstream in(path);
        for (std::string line; std::getline(in, line);)
            if (!line.empty())
                lines.push_back(line);
    }
    char entry[64];
    std::snprintf(entry, sizeof(entry), "%d %d 0x%x", motion ? 1 : 0, curves ? 1 : 0, bound);
    lines.erase(std::remove(lines.begin(), lines.end(), std::string(entry)), lines.end());
    lines.push_back(entry);
    if (lines.size() > 16)  // the most recent 16
        lines.erase(lines.begin(), lines.end() - 16);
    std::ofstream out(path, std::ios::trunc);
    for (const std::string& l : lines)
        out << l << "\n";
}

}  // namespace

static OptixModuleCompileOptions defaultModuleOptions()
{
    // The path kernel spills heavily at OptiX's default cap of 128 registers; 255 renders
    // Cornell 29 % and real-time frames 25-30 % faster on the 2080 Ti (T-59).
    // TLX_MAX_REGISTERS overrides it for A/B runs.
    OptixModuleCompileOptions o = {};
    o.maxRegisterCount = 255;
    if (const char* regs = std::getenv("TLX_MAX_REGISTERS"))
        o.maxRegisterCount = int(std::strtol(regs, nullptr, 0));
    o.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    o.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
    return o;
}

bool Renderer::kernelReady(const std::string& kernelDir)
{
    static std::mutex m;
    static std::shared_ptr<const std::string> ptx;
    static size_t hash = 0;
    static OptixDeviceContext context = nullptr;
    std::lock_guard<std::mutex> lock(m);
    if (!ptx) {
        CUDA_CHECK(cudaFree(nullptr));
        OPTIX_CHECK(optixInit());
        context = storeContext(&logCallback);
        ptx = std::make_shared<const std::string>(readFile(kernelDir + "/device.ptx"));
        hash = std::hash<std::string>()(*ptx);
    }
    const OptixModuleCompileOptions options = defaultModuleOptions();
    const ModuleStore::Key key{hash, false, false, 0u, options.maxRegisterCount, int(options.optLevel)};
    const auto p = ptx;
    const OptixDeviceContext c = context;
    ModuleStore& store = ModuleStore::get();
    return store.find(key, [=] { return buildModule(c, *p, options, false, false, 0u); }, false) != nullptr
        || store.failed(key);
}

OptixModule Renderer::compileModule(bool motion, bool curves, uint32_t bound, bool wait) const
{
    const ModuleStore::Key key{ptxHash_, motion, curves, bound, moduleOptions_.maxRegisterCount,
                               int(moduleOptions_.optLevel)};
    if (bound)
        rememberModule(motion, curves, bound);
    const auto ptx = mainPtx_;
    const OptixModuleCompileOptions options = moduleOptions_;
    const OptixDeviceContext context = context_;
    return ModuleStore::get().find(key, [=] { return buildModule(context, *ptx, options, motion, curves, bound); },
                                   wait);
}

unsigned int Renderer::pendingCompiles() { return ModuleStore::get().pending(); }

void Renderer::prefetchModules()
{
    std::ifstream in(modulesListPath());
    for (std::string line; std::getline(in, line);) {
        int motion = 0, curves = 0;
        unsigned int bound = 0;
        if (std::sscanf(line.c_str(), "%d %d %x", &motion, &curves, &bound) == 3)
            compileModule(motion != 0, curves != 0, bound, false);
    }
}

// device.ptx with the kBindable parameters in bound compiled in as zero. Touches no
// member, so it runs on the store's worker thread as well.
OptixModule Renderer::buildModule(OptixDeviceContext context, const std::string& ptx, OptixModuleCompileOptions options,
                                  bool motion, bool curves, uint32_t bound)
{
    char log[4096];
    size_t logSize = sizeof(log);
    OptixModuleCompileBoundValueEntry entries[kNumBindable] = {};
    unsigned int numBound = 0;
    for (unsigned int i = 0; i < kNumBindable; ++i)
        if (bound & (1u << i)) {
            entries[numBound].pipelineParamOffsetInBytes = kBindable[i].offset;
            entries[numBound].sizeInBytes = kBindable[i].size;
            entries[numBound].boundValuePtr = kZeroBytes;
            entries[numBound].annotation = kBindable[i].name;
            ++numBound;
        }
    options.boundValues = numBound ? entries : nullptr;
    options.numBoundValues = numBound;
    const OptixPipelineCompileOptions pipelineOptions = pipelineOptionsFor(motion, curves);
    const auto t0 = std::chrono::steady_clock::now();
    OptixModule module = nullptr;
    OPTIX_CHECK_LOG(createModuleWithTasks(context, options, pipelineOptions, ptx, log, &logSize, &module));
    if (std::getenv("TLX_OPTIX_LOG"))
        std::fprintf(stderr, "[mirage] module: motion %d, curves %d, bound 0x%x, %u threads, %.2f s\n", motion,
                     curves, bound, compileThreads(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return module;
}

// The main module's program groups and the pipeline, for module (generic or special).
// Fast next to compileModule: the real-time view switches modules between frames.
void Renderer::installModule(OptixModule module, uint32_t bound)
{
    char log[4096];
    size_t logSize = sizeof(log);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (OptixProgramGroup* g : {&raygenGroup_, &tablesGroup_, &missGroup_, &shadowMissGroup_, &hitGroup_, &curveHitGroup_,
                                 &ribbonHitGroup_, &auxGroup_, &restirGroup_, &displaceGroup_})
        if (*g) {
            optixProgramGroupDestroy(*g);
            *g = nullptr;
        }
    module_ = module;
    pipelineBound_ = bound;

    OptixProgramGroupOptions groupOptions = {};
    OptixProgramGroupDesc descs[8] = {};
    descs[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[0].raygen.module = module_;
    descs[0].raygen.entryFunctionName = "__raygen__path";
    descs[1].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[1].raygen.module = module_;
    descs[1].raygen.entryFunctionName = "__raygen__tables";
    descs[2].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descs[2].miss.module = module_;
    descs[2].miss.entryFunctionName = "__miss__radiance";
    descs[3].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descs[3].miss.module = module_;
    descs[3].miss.entryFunctionName = "__miss__shadow";
    descs[4].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[4].hitgroup.moduleCH = module_;
    descs[4].hitgroup.entryFunctionNameCH = "__closesthit__radiance";
    descs[4].hitgroup.moduleAH = module_;
    descs[4].hitgroup.entryFunctionNameAH = "__anyhit__shadow";
    descs[5].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[5].raygen.module = module_;
    descs[5].raygen.entryFunctionName = "__raygen__aux";
    descs[6].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[6].raygen.module = module_;
    descs[6].raygen.entryFunctionName = "__raygen__restir";
    descs[7].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[7].raygen.module = module_;
    descs[7].raygen.entryFunctionName = "__raygen__displace";

    OptixProgramGroup groups[8] = {};
    OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, descs, 8, &groupOptions, log, &logSize, groups));
    raygenGroup_ = groups[0];
    tablesGroup_ = groups[1];
    missGroup_ = groups[2];
    shadowMissGroup_ = groups[3];
    hitGroup_ = groups[4];
    auxGroup_ = groups[5];
    restirGroup_ = groups[6];
    displaceGroup_ = groups[7];
    if (pipelineCurves_) {
        // Hair: OptiX's built-in round Catmull-Rom intersector, with the triangle hit programs
        // (they tell curves by the primitive type).
        OptixProgramGroupDesc desc = descs[4];
        desc.hitgroup.moduleIS = curveModule_;
        desc.hitgroup.entryFunctionNameIS = nullptr;
        logSize = sizeof(log);
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &desc, 1, &groupOptions, log, &logSize, &curveHitGroup_));
        desc.hitgroup.moduleIS = module_;  // ribbons: Cycles' ribbon intersection
        desc.hitgroup.entryFunctionNameIS = "__intersection__curve_ribbon";
        logSize = sizeof(log);
        OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &desc, 1, &groupOptions, log, &logSize, &ribbonHitGroup_));
    }
    linkPipeline();
}

// Everything for new motion or curve flags, with the generic module: every module must
// share the pipeline options, so the OSL camera modules are rebuilt too.
void Renderer::createPipeline(bool motion, bool curves)
{
    moduleOptions_ = defaultModuleOptions();
    pipelineMotion_ = motion;
    pipelineCurves_ = curves;
    pipelineOptions_ = pipelineOptionsFor(motion, curves);
    genericModule_ = compileModule(motion, curves, 0, true);
    if (curves) {
        OptixBuiltinISOptions is = {};
        is.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM;
        is.usesMotionBlur = motion ? 1 : 0;
        is.buildFlags = kCurveBuildFlags;
        is.curveEndcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;
        OPTIX_CHECK(optixBuiltinISModuleGet(context_, &moduleOptions_, &pipelineOptions_, &is, &curveModule_));
    }
    installModule(genericModule_, 0);
}

void Renderer::ensurePipeline(bool motion, bool curves, uint32_t bound, bool background)
{
    wantedBound_ = bound;
    if (motion != pipelineMotion_ || curves != pipelineCurves_) {
        const auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        const std::string cameraPtx = oslCameraPtx_, entry = oslCameraEntry_, shadeops = oslShadeopsPtx_;
        destroyCameraShader();
        for (OptixProgramGroup* g : {&oslShadeopsGroup_, &oslServicesGroup_, &oslStubsGroup_})
            if (*g) {
                optixProgramGroupDestroy(*g);
                *g = nullptr;
            }
        for (OptixModule* m : {&oslShadeopsModule_, &oslStubsModule_, &oslServicesModule_, &curveModule_})
            if (*m) {
                optixModuleDestroy(*m);
                *m = nullptr;
            }
        genericModule_ = nullptr;  // the store's
        oslShadeopsPtx_.clear();
        createPipeline(motion, curves);
        if (!cameraPtx.empty())
            setCameraShader(cameraPtx.c_str(), entry.c_str(), shadeops.c_str());
        else
            createSbt();
        if (std::getenv("TLX_OPTIX_LOG"))
            std::fprintf(stderr, "[mirage] pipeline: motion %d, curves %d, %.2f s\n", motion, curves,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    if (bound == pipelineBound_)
        return;
    OptixModule special = bound ? compileModule(pipelineMotion_, pipelineCurves_, bound, !background) : genericModule_;
    if (special) {
        installModule(special, bound);
        createSbt();
        return;
    }
    // Not compiled yet: the generic module renders (if the current one binds a parameter
    // this launch sets) until the store has the special one, a launch after it finishes.
    if (pipelineBound_ & ~bound) {
        installModule(genericModule_, 0);
        createSbt();
    }
}

void Renderer::linkPipeline()
{
    char log[4096];
    size_t logSize = sizeof(log);
    if (pipeline_) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        optixPipelineDestroy(pipeline_);
        pipeline_ = nullptr;
    }
    std::vector<OptixProgramGroup> groups = {raygenGroup_, tablesGroup_, missGroup_, shadowMissGroup_,
                                             hitGroup_, auxGroup_, restirGroup_, displaceGroup_};
    if (curveHitGroup_) {
        groups.push_back(curveHitGroup_);
        groups.push_back(ribbonHitGroup_);
    }
    const bool osl = oslCameraGroup_ != nullptr;
    if (osl) {
        groups.push_back(oslServicesGroup_);
        groups.push_back(oslShadeopsGroup_);
        groups.push_back(oslCameraGroup_);
        groups.push_back(oslStubsGroup_);
    }

    OptixPipelineLinkOptions linkOptions = {};
    linkOptions.maxTraceDepth = 1;  // the path loop lives in raygen; no recursive traces
    OPTIX_CHECK_LOG(optixPipelineCreate(context_, &pipelineOptions_, &linkOptions, groups.data(),
                                        unsigned(groups.size()), log, &logSize, &pipeline_));

    // Depth 2 = IAS over GAS. Raygen -> closest hit, plus the camera shader called
    // directly from raygen when there is one.
    // The continuation stack holds the raygen's frame (path state, node registers) and the
    // hit programs'; sized from the compiled programs, never below the old fixed 4096.
    OptixStackSizes sizes = {};
    for (OptixProgramGroup g : groups)
        OPTIX_CHECK(optixUtilAccumulateStackSizes(g, &sizes, pipeline_));
    unsigned int dcFromTraversal = 0, dcFromState = 0, continuation = 0;
    OPTIX_CHECK(optixUtilComputeStackSizes(&sizes, 1, 0, osl ? 1 : 0, &dcFromTraversal, &dcFromState, &continuation));
    OPTIX_CHECK(optixPipelineSetStackSize(pipeline_, 0, dcFromState, std::max(continuation, 4096u),
                                          pipelineOptions_.usesMotionBlur ? 3 : 2));
}

void Renderer::destroyCameraShader()
{
    if (oslCameraGroup_) optixProgramGroupDestroy(oslCameraGroup_);
    if (oslCameraModule_) optixModuleDestroy(oslCameraModule_);
    oslCameraGroup_ = nullptr;
    oslCameraModule_ = nullptr;
}

void Renderer::setCameraTextures(const int32_t* ids, uint32_t count)
{
    for (uint32_t i = 0; i < 8; ++i)
        cameraTextures_[i] = i < count ? ids[i] : -1;
}

void Renderer::setCameraShader(const char* cameraPtx, const char* entry, const char* shadeopsPtx)
{
    char log[8192];
    size_t logSize = sizeof(log);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    destroyCameraShader();
    ++lensShaderGen_;
    oslCameraPtx_ = cameraPtx ? cameraPtx : "";
    oslCameraEntry_ = cameraPtx && entry ? entry : "";
    if (cameraPtx) {
        OptixProgramGroupOptions groupOptions = {};
        auto callable = [&](OptixModule module, const char* name, OptixProgramGroup* group) {
            OptixProgramGroupDesc desc = {};
            desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
            desc.callables.moduleDC = module;
            desc.callables.entryFunctionNameDC = name;
            logSize = sizeof(log);
            OPTIX_CHECK_LOG(optixProgramGroupCreate(context_, &desc, 1, &groupOptions, log, &logSize, group));
        };
        if (!oslServicesModule_) {
            oslServicesPtx_ = readFile(kernelDir_ + "/osl_services.ptx");
            logSize = sizeof(log);
            OPTIX_CHECK_LOG(optixModuleCreate(context_, &moduleOptions_, &pipelineOptions_, oslServicesPtx_.data(),
                                              oslServicesPtx_.size(), log, &logSize, &oslServicesModule_));
            callable(oslServicesModule_, "__direct_callable__tlx_osl_services", &oslServicesGroup_);
        }
        if (!oslShadeopsModule_ || oslShadeopsPtx_ != shadeopsPtx) {
            if (oslShadeopsGroup_) optixProgramGroupDestroy(oslShadeopsGroup_);
            if (oslShadeopsModule_) optixModuleDestroy(oslShadeopsModule_);
            oslShadeopsPtx_ = shadeopsPtx;
            logSize = sizeof(log);
            OPTIX_CHECK_LOG(optixModuleCreate(context_, &moduleOptions_, &pipelineOptions_, oslShadeopsPtx_.data(),
                                              oslShadeopsPtx_.size(), log, &logSize, &oslShadeopsModule_));
            callable(oslShadeopsModule_, "__direct_callable__dummy_shadeops", &oslShadeopsGroup_);

            if (oslStubsGroup_) optixProgramGroupDestroy(oslStubsGroup_);
            if (oslStubsModule_) optixModuleDestroy(oslStubsModule_);
            const std::string stubs = stubPtx(oslShadeopsPtx_, oslServicesPtx_);
            logSize = sizeof(log);
            OPTIX_CHECK_LOG(optixModuleCreate(context_, &moduleOptions_, &pipelineOptions_, stubs.data(),
                                              stubs.size(), log, &logSize, &oslStubsModule_));
            callable(oslStubsModule_, "__direct_callable__tlx_osl_stubs", &oslStubsGroup_);
        }
        logSize = sizeof(log);
        OPTIX_CHECK_LOG(optixModuleCreate(context_, &moduleOptions_, &pipelineOptions_, cameraPtx,
                                          std::strlen(cameraPtx), log, &logSize, &oslCameraModule_));
        callable(oslCameraModule_, entry, &oslCameraGroup_);
    }
    linkPipeline();
    createSbt();
}

void Renderer::createSbt()
{
    SbtRecord<EmptyData> rg = {}, tb = {}, ax = {}, rs = {}, dp = {}, ms[2] = {}, hg[3] = {};
    OPTIX_CHECK(optixSbtRecordPackHeader(displaceGroup_, &dp));
    displaceRecord_.upload(&dp, sizeof(dp));
    OPTIX_CHECK(optixSbtRecordPackHeader(restirGroup_, &rs));
    restirRecord_.upload(&rs, sizeof(rs));
    OPTIX_CHECK(optixSbtRecordPackHeader(raygenGroup_, &rg));
    OPTIX_CHECK(optixSbtRecordPackHeader(tablesGroup_, &tb));
    OPTIX_CHECK(optixSbtRecordPackHeader(auxGroup_, &ax));
    OPTIX_CHECK(optixSbtRecordPackHeader(missGroup_, &ms[0]));        // miss index 0: radiance
    OPTIX_CHECK(optixSbtRecordPackHeader(shadowMissGroup_, &ms[1]));  // miss index 1: shadow
    OPTIX_CHECK(optixSbtRecordPackHeader(hitGroup_, &hg[0]));      // hit group 0: triangles
    if (curveHitGroup_) {
        OPTIX_CHECK(optixSbtRecordPackHeader(curveHitGroup_, &hg[1]));   // hit group 1: round curves
        OPTIX_CHECK(optixSbtRecordPackHeader(ribbonHitGroup_, &hg[2]));  // hit group 2: ribbons
    }
    raygenRecord_.upload(&rg, sizeof(rg));
    tablesRecord_.upload(&tb, sizeof(tb));
    auxRecord_.upload(&ax, sizeof(ax));
    missRecord_.upload(ms, sizeof(ms));
    const unsigned int hitCount = curveHitGroup_ ? 3u : 1u;
    hitRecord_.upload(hg, hitCount * sizeof(hg[0]));

    sbt_.raygenRecord = raygenRecord_.ptr();
    sbt_.missRecordBase = missRecord_.ptr();
    sbt_.missRecordStrideInBytes = sizeof(ms[0]);
    sbt_.missRecordCount = 2;
    sbt_.hitgroupRecordBase = hitRecord_.ptr();
    sbt_.hitgroupRecordStrideInBytes = sizeof(hg[0]);
    sbt_.hitgroupRecordCount = hitCount;

    if (oslCameraGroup_) {
        SbtRecord<EmptyData> dc[4] = {};
        OPTIX_CHECK(optixSbtRecordPackHeader(oslServicesGroup_, &dc[0]));
        OPTIX_CHECK(optixSbtRecordPackHeader(oslShadeopsGroup_, &dc[1]));
        OPTIX_CHECK(optixSbtRecordPackHeader(oslCameraGroup_, &dc[2]));
        OPTIX_CHECK(optixSbtRecordPackHeader(oslStubsGroup_, &dc[3]));
        callableRecords_.upload(dc, sizeof(dc));
        sbt_.callablesRecordBase = callableRecords_.ptr();
        sbt_.callablesRecordStrideInBytes = sizeof(dc[0]);
        sbt_.callablesRecordCount = 4;
    }

    tablesSbt_ = sbt_;
    tablesSbt_.raygenRecord = tablesRecord_.ptr();
    auxSbt_ = sbt_;
    auxSbt_.raygenRecord = auxRecord_.ptr();
    restirSbt_ = sbt_;
    restirSbt_.raygenRecord = restirRecord_.ptr();
    displaceSbt_ = sbt_;
    displaceSbt_.raygenRecord = displaceRecord_.ptr();
}

void Renderer::evalDisplacement(uint32_t material, uint32_t count, const float* points, const float* objectToWorld,
                                const float* textureSpace, float* offsets)
{
    if (count == 0)
        return;
    if (material >= hostMaterials_.size())
        throw std::runtime_error("evalDisplacement: unknown material " + std::to_string(material));
    DeviceBuffer in, out;
    in.upload(points, size_t(count) * 8 * sizeof(float));
    out.reserve(size_t(count) * 3 * sizeof(float));
    LaunchParams p = launchParams();
    p.dispIn = in.as<const float>();
    p.dispOut = out.as<float>();
    p.dispCount = count;
    p.dispMaterial = material;
    for (int r = 0; r < 3; ++r)
        p.dispMatrix[r] = make_float4(objectToWorld[4 * r], objectToWorld[4 * r + 1], objectToWorld[4 * r + 2],
                                      objectToWorld[4 * r + 3]);
    p.dispTexSpace[0] = textureSpace ? make_float4(textureSpace[0], textureSpace[1], textureSpace[2], 0.0f)
                                     : make_float4(-1.0f, -1.0f, -1.0f, 0.0f);
    p.dispTexSpace[1] = textureSpace ? make_float4(textureSpace[4], textureSpace[5], textureSpace[6], 0.0f)
                                     : make_float4(0.5f, 0.5f, 0.5f, 0.0f);
    uploadParams(p);
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &displaceSbt_, count, 1, 1));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    CUDA_CHECK(cudaMemcpy(offsets, out.as<float>(), size_t(count) * 3 * sizeof(float), cudaMemcpyDeviceToHost));
}

void Renderer::computeTables()
{
    // Monte Carlo estimates of microfacet albedo, one launch thread per table cell.
    tables_.reserve(TABLE_SIZE * sizeof(float));
    LaunchParams p = {};
    p.tables = tables_.as<float>();
    uploadParams(p);
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &tablesSbt_,
                            TABLE_SIZE, 1, 1));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Renderer::clearScene()
{
    meshes_.clear();
    clearInstances();
    for (Texture* t : textures_)
        delete t;
    textures_.clear();
    texturesDirty_ = true;
    hostTriangles_.clear();
    setEnvironment(nullptr, 0, 0, nullptr, nullptr);
}

void Renderer::clearInstances()
{
    instances_.clear();
    motion_.clear();
    ias_ = 0;
    sceneDirty_ = true;
}

void Renderer::removeMesh(int meshId)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0)
        throw std::runtime_error("removeMesh: unknown mesh id " + std::to_string(meshId));
    for (const OptixInstance& inst : instances_)
        if (inst.instanceId == unsigned(meshId))
            throw std::runtime_error("removeMesh: mesh " + std::to_string(meshId) + " still has instances");
    meshes_[meshId] = Mesh();
    sceneDirty_ = true;
}

void Renderer::removeTexture(int textureId)
{
    if (textureId < 0 || size_t(textureId) >= textures_.size() || !textures_[textureId])
        throw std::runtime_error("removeTexture: unknown texture id " + std::to_string(textureId));
    delete textures_[textureId];
    textures_[textureId] = nullptr;
    texturesDirty_ = true;
}

void Renderer::setEnvironmentTransform(const float* scale, const float* rotation)
{
    if (!env_.texture)
        throw std::runtime_error("setEnvironmentTransform: no environment");
    std::memcpy(env_.scale, scale, sizeof(env_.scale));
    std::memcpy(env_.rotation, rotation, sizeof(env_.rotation));
}

void Renderer::setEnvironment(const float* rgba, uint32_t width, uint32_t height,
                              const float* scale, const float* rotation)
{
    delete env_.texture;
    env_ = Environment();
    lightsDirty_ = true;
    if (!rgba)
        return;
    if (width == 0 || height == 0)
        throw std::runtime_error("setEnvironment: empty image");
    // One non-finite value would spoil the map's totals, and with them half of the image.
    std::vector<float> finite;
    {
        const size_t count = size_t(width) * height * 4;
        size_t bad = 0;
        for (size_t i = 0; i < count; ++i)
            bad += !std::isfinite(rgba[i]);
        if (bad) {
            finite.assign(rgba, rgba + count);
            for (float& v : finite)
                if (!std::isfinite(v))
                    v = 0.0f;
            rgba = finite.data();
            fprintf(stderr, "setEnvironment: %zu non-finite values replaced by 0\n", bad);
        }
    }
    // Repeat around the horizon, clamp at the poles.
    env_.texture = new Texture(rgba, width, height, TLX_TEX_RGBA32F, TLX_FILTER_LINEAR,
                               TLX_WRAP_REPEAT, TLX_WRAP_EXTEND);
    env_.width = width;
    env_.height = height;
    if (scale)
        std::memcpy(env_.scale, scale, sizeof(env_.scale));
    if (rotation)
        std::memcpy(env_.rotation, rotation, sizeof(env_.rotation));

    // NPR ambient: project the radiance onto 9 spherical harmonics (texture space), then
    // find the brightest irradiance (Ramamoorthi and Hanrahan's band factors pi, 2pi/3,
    // pi/4) over a spread of normals, for cutting the ambient light into bands.
    {
        double sh[9][3] = {};
        const double dPhi = 2.0 * kPi / width, dTheta = kPi / height;
        for (uint32_t j = 0; j < height; ++j) {
            const double elevation = ((j + 0.5) / height - 0.5) * kPi;
            const double cosE = std::cos(elevation), dOmega = dPhi * dTheta * cosE;
            for (uint32_t i = 0; i < width; ++i) {
                const double phi = (0.5 - (i + 0.5) / width) * 2.0 * kPi;
                double y[9];
                shBasis(cosE * std::cos(phi), cosE * std::sin(phi), std::sin(elevation), y);
                const float* c = rgba + (size_t(j) * width + i) * 4;
                for (int k = 0; k < 9; ++k)
                    for (int ch = 0; ch < 3; ++ch)
                        if (std::isfinite(c[ch]))
                            sh[k][ch] += c[ch] * y[k] * dOmega;
            }
        }
        const double band[9] = {kPi, 2 * kPi / 3, 2 * kPi / 3, 2 * kPi / 3, kPi / 4, kPi / 4, kPi / 4, kPi / 4, kPi / 4};
        for (int k = 0; k < 9; ++k)
            for (int ch = 0; ch < 3; ++ch)
                env_.sh[k][ch] = float(sh[k][ch] * band[k]);  // irradiance coefficients
        double best = 0.0;
        constexpr int kDirections = 2048;
        for (int d = 0; d < kDirections; ++d) {  // Fibonacci sphere
            const double z = 1.0 - 2.0 * (d + 0.5) / kDirections, r = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double phi = d * kPi * (3.0 - std::sqrt(5.0));
            double y[9], e[3] = {};
            shBasis(r * std::cos(phi), r * std::sin(phi), z, y);
            for (int k = 0; k < 9; ++k)
                for (int ch = 0; ch < 3; ++ch)
                    e[ch] += env_.sh[k][ch] * y[k];
            const float ef[3] = {float(e[0]), float(e[1]), float(e[2])};
            best = std::max(best, double(luminance(ef)));
        }
        env_.irradianceMax = float(best);
    }

    // Pixel weight = mean luminance over the pixel's cell * sin(theta). Bilinear
    // filtering spreads each texel half a texel into its neighbours; the mean of
    // the filtered map over a cell is the [1 6 1] / 8 blur of the texels in u and
    // v. Weighting by the texel alone would give the cells beside a small bright
    // sun a sky-level pdf but up to half the sun's radiance: fireflies.
    // sin(theta): the solid angle of an equirectangular pixel shrinks towards the
    // poles. Row j (bottom to top) has v = (j + 0.5) / h, polar angle pi * (1 - v).
    const uint32_t srcW = width, srcH = height;
    // The weight grid is twice the image up to this width; a wider image keeps its own (memory, build time).
    constexpr uint32_t kDoubleMaxWidth = 4096;
    const uint32_t gridScale = srcW <= kDoubleMaxWidth ? 2 : 1;
    width = srcW * gridScale;
    height = srcH * gridScale;
    env_.width = width;
    env_.height = height;
    const size_t n = size_t(width) * height;
    std::vector<double> lum(n), blurU(n);
    std::vector<double> srcLum(gridScale > 1 ? size_t(srcW) * srcH : 0);
    std::vector<double>& texels = gridScale > 1 ? srcLum : lum;
    for (size_t k = 0; k < texels.size(); ++k) {
        const double l = luminance(rgba + k * 4);
        texels[k] = std::isfinite(l) && l > 0.0 ? l : 0.0;
    }
    for (uint32_t j = 0; gridScale > 1 && j < height; ++j) {
        const double y = (j + 0.5) / gridScale - 0.5;
        const int j0 = int(std::floor(y));
        const double fy = y - j0;
        const size_t ja = size_t(std::max(j0, 0)), jb = size_t(std::min(j0 + 1, int(srcH) - 1));
        for (uint32_t i = 0; i < width; ++i) {
            const double x = (i + 0.5) / gridScale - 0.5;
            const int i0 = int(std::floor(x));
            const double fx = x - i0;
            const size_t ia = size_t((i0 + int(srcW)) % int(srcW)), ib = size_t((i0 + 1) % int(srcW));
            lum[size_t(j) * width + i] = (1.0 - fy) * ((1.0 - fx) * srcLum[ja * srcW + ia] + fx * srcLum[ja * srcW + ib])
                                       + fy * ((1.0 - fx) * srcLum[jb * srcW + ia] + fx * srcLum[jb * srcW + ib]);
        }
    }
    for (uint32_t j = 0; j < height; ++j)
        for (uint32_t i = 0; i < width; ++i) {
            const size_t row = size_t(j) * width;
            blurU[row + i] = (lum[row + (i + width - 1) % width] + 6.0 * lum[row + i]
                              + lum[row + (i + 1) % width]) / 8.0;  // repeats around the horizon
        }
    std::vector<double> rowSums(height);
    std::vector<float> condCdf(n), condPdf(n);
    std::vector<double> row(width);
    double total = 0.0;
    for (uint32_t j = 0; j < height; ++j) {
        const double sinTheta = std::sin(kPi * (j + 0.5) / height);
        const uint32_t jd = j > 0 ? j - 1 : 0, ju = j + 1 < height ? j + 1 : j;  // clamped at the poles
        double sum = 0.0;
        for (uint32_t i = 0; i < width; ++i) {
            const double mean = (blurU[size_t(jd) * width + i] + 6.0 * blurU[size_t(j) * width + i]
                                 + blurU[size_t(ju) * width + i]) / 8.0;
            row[i] = mean * sinTheta;
            sum += row[i];
        }
        double cumulative = 0.0;
        for (uint32_t i = 0; i < width; ++i) {
            cumulative += row[i];
            const size_t k = size_t(j) * width + i;
            condPdf[k] = sum > 0.0 ? float(row[i] / sum) : 1.0f / width;
            condCdf[k] = sum > 0.0 ? float(cumulative / sum) : float(i + 1) / width;
        }
        condCdf[size_t(j) * width + width - 1] = 1.0f;
        rowSums[j] = sum;
        total += sum;
    }
    if (!(total > 0.0))
        return;  // black map: looked up on miss, never sampled
    env_.sampled = true;
    std::vector<float> margCdf(height), margPdf(height);
    double cumulative = 0.0;
    for (uint32_t j = 0; j < height; ++j) {
        cumulative += rowSums[j];
        margPdf[j] = float(rowSums[j] / total);
        margCdf[j] = float(cumulative / total);
    }
    margCdf[height - 1] = 1.0f;
    env_.marginalCdf.upload(margCdf.data(), margCdf.size() * sizeof(float));
    env_.marginalPdf.upload(margPdf.data(), margPdf.size() * sizeof(float));
    env_.conditionalCdf.upload(condCdf.data(), condCdf.size() * sizeof(float));
    env_.conditionalPdf.upload(condPdf.data(), condPdf.size() * sizeof(float));
}

int Renderer::addMesh(const float* positions, uint32_t numVertices,
                      const uint32_t* indices, uint32_t numTriangles,
                      const float* cornerNormals, const float* cornerUVs,
                      const uint32_t* triangleMaterials)
{
    if (!positions || !indices || !cornerNormals || numVertices == 0 || numTriangles == 0)
        throw std::runtime_error("addMesh: empty or missing buffers");

    Mesh mesh;
    mesh.vertices.upload(positions, size_t(numVertices) * 3 * sizeof(float));
    mesh.indices.upload(indices, size_t(numTriangles) * 3 * sizeof(uint32_t));
    mesh.normals.upload(cornerNormals, size_t(numTriangles) * 9 * sizeof(float));
    if (cornerUVs)
        mesh.uvs.upload(cornerUVs, size_t(numTriangles) * 6 * sizeof(float));
    if (triangleMaterials)
        mesh.materials.upload(triangleMaterials, size_t(numTriangles) * sizeof(uint32_t));

    mesh.numVertices = numVertices;
    mesh.numTriangles = numTriangles;
    buildGas(mesh, false);

    sceneDirty_ = true;
    for (size_t i = 0; i < meshes_.size(); ++i) {  // reuse a removed mesh's slot
        if (meshes_[i].handle == 0) {
            meshes_[i] = std::move(mesh);
            return int(i);
        }
    }
    meshes_.push_back(std::move(mesh));
    return int(meshes_.size()) - 1;
}

// Builds a mesh's tree, or refits it after its vertices moved. Built to allow refits.
void Renderer::buildGas(Mesh& mesh, bool update)
{
    const CUdeviceptr vertexBuffer = mesh.vertices.ptr();
    // Any-hit runs for shadow rays only (transparent closures); radiance rays disable it.
    const unsigned int flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;

    OptixBuildInput input = {};
    OptixAccelBuildOptions options = {};
    options.operation = update ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
    const CUdeviceptr widthBuffer = vertexBuffer + 3 * sizeof(float);
    const CUdeviceptr aabbBuffer = mesh.aabbs.ptr();
    if (mesh.curves && mesh.ribbons) {
        // Ribbons: custom primitives, a box per segment (__intersection__curve_ribbon).
        input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        input.customPrimitiveArray.aabbBuffers = &aabbBuffer;
        input.customPrimitiveArray.numPrimitives = mesh.numTriangles;
        input.customPrimitiveArray.flags = &flags;
        input.customPrimitiveArray.numSbtRecords = 1;
        options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    } else if (mesh.curves) {
        // Round Catmull-Rom segments, open ends (no end caps), as Cycles' thick curves.
        input.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
        input.curveArray.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM;
        input.curveArray.numPrimitives = mesh.numTriangles;
        input.curveArray.vertexBuffers = &vertexBuffer;
        input.curveArray.numVertices = mesh.numVertices;
        input.curveArray.vertexStrideInBytes = 4 * sizeof(float);
        input.curveArray.widthBuffers = &widthBuffer;
        input.curveArray.widthStrideInBytes = 4 * sizeof(float);
        input.curveArray.indexBuffer = mesh.indices.ptr();
        input.curveArray.indexStrideInBytes = sizeof(uint32_t);
        input.curveArray.flag = flags;
        input.curveArray.endcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT;
        options.buildFlags = kCurveBuildFlags;
    } else {
        input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        input.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
        input.triangleArray.numVertices = mesh.numVertices;
        input.triangleArray.vertexBuffers = &vertexBuffer;
        input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        input.triangleArray.indexStrideInBytes = 3 * sizeof(uint32_t);
        input.triangleArray.numIndexTriplets = mesh.numTriangles;
        input.triangleArray.indexBuffer = mesh.indices.ptr();
        input.triangleArray.flags = &flags;
        input.triangleArray.numSbtRecords = 1;
        options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    }

    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(context_, &options, &input, 1, &sizes));
    const size_t tempSize = update ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes;
    DeviceBuffer temp;
    temp.reserve(std::max<size_t>(tempSize, 8));
    if (!update)
        mesh.gas.reserve(sizes.outputSizeInBytes);
    OPTIX_CHECK(optixAccelBuild(context_, stream_, &options, &input, 1, temp.ptr(), tempSize,
                                mesh.gas.ptr(), sizes.outputSizeInBytes, &mesh.handle, nullptr, 0));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Renderer::updateMesh(int meshId, const float* positions, uint32_t numVertices, const float* cornerNormals)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0)
        throw std::runtime_error("updateMesh: unknown mesh id " + std::to_string(meshId));
    Mesh& mesh = meshes_[meshId];
    if (!positions || numVertices != mesh.numVertices)
        throw std::runtime_error("updateMesh: the vertex count changed; add a new mesh instead");
    mesh.vertices.upload(positions, size_t(numVertices) * 3 * sizeof(float));
    if (cornerNormals)
        mesh.normals.upload(cornerNormals, size_t(mesh.numTriangles) * 9 * sizeof(float));
    buildGas(mesh, true);
    ++gasRefits_;
    sceneDirty_ = true;
}

// A ribbon segment's box: the Catmull-Rom segment as a Bezier (P1, P1 + (P2 - P0) / 6,
// P2 - (P3 - P1) / 6, P2) lies in its control points' hull, widened by the largest radius.
static void ribbonBoxes(Mesh& mesh)
{
    std::vector<OptixAabb> boxes(mesh.hostSegments.size());
    const float* p = mesh.hostPoints.data();
    for (size_t s = 0; s < boxes.size(); ++s) {
        const float* k = p + size_t(mesh.hostSegments[s]) * 4;
        OptixAabb& b = boxes[s];
        b = {1e30f, 1e30f, 1e30f, -1e30f, -1e30f, -1e30f};
        float r = 0.0f;
        for (int c = 0; c < 4; ++c)
            r = std::max(r, k[c * 4 + 3]);
        for (int a = 0; a < 3; ++a) {
            const float q[4] = {k[4 + a], k[4 + a] + (k[8 + a] - k[a]) / 6.0f,
                                k[8 + a] - (k[12 + a] - k[4 + a]) / 6.0f, k[8 + a]};
            float lo = q[0], hi = q[0];
            for (float v : q) {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            (&b.minX)[a] = lo - r;
            (&b.maxX)[a] = hi + r;
        }
    }
    mesh.aabbs.upload(boxes.data(), boxes.size() * sizeof(OptixAabb));
}

int Renderer::addCurves(const float* points, uint32_t numPoints, const uint32_t* segments, uint32_t numSegments,
                        const uint32_t* segmentMaterials, uint32_t ribbons, const float* pointInfo)
{
    if (!points || !segments || numPoints < 4 || numSegments == 0)
        throw std::runtime_error("addCurves: empty or missing buffers");
    for (uint32_t i = 0; i < numSegments; ++i)
        if (segments[i] > numPoints - 4)
            throw std::runtime_error("addCurves: a segment starts past the last 4 points");
    Mesh mesh;
    mesh.curves = true;
    mesh.vertices.upload(points, size_t(numPoints) * 4 * sizeof(float));
    mesh.indices.upload(segments, size_t(numSegments) * sizeof(uint32_t));
    if (segmentMaterials)
        mesh.materials.upload(segmentMaterials, size_t(numSegments) * sizeof(uint32_t));
    if (pointInfo)
        mesh.curveInfo.upload(pointInfo, size_t(numPoints) * 4 * sizeof(float));
    mesh.numVertices = numPoints;
    mesh.numTriangles = numSegments;
    mesh.ribbons = ribbons;
    if (ribbons) {
        mesh.hostPoints.assign(points, points + size_t(numPoints) * 4);
        mesh.hostSegments.assign(segments, segments + numSegments);
        ribbonBoxes(mesh);
    }
    buildGas(mesh, false);
    sceneDirty_ = true;
    for (size_t i = 0; i < meshes_.size(); ++i) {
        if (meshes_[i].handle == 0) {
            meshes_[i] = std::move(mesh);
            return int(i);
        }
    }
    meshes_.push_back(std::move(mesh));
    return int(meshes_.size()) - 1;
}

void Renderer::updateCurves(int meshId, const float* points, uint32_t numPoints, const float* pointInfo)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0 || !meshes_[meshId].curves)
        throw std::runtime_error("updateCurves: unknown curves id " + std::to_string(meshId));
    Mesh& mesh = meshes_[meshId];
    if (!points || numPoints != mesh.numVertices)
        throw std::runtime_error("updateCurves: the point count changed; add new curves instead");
    mesh.vertices.upload(points, size_t(numPoints) * 4 * sizeof(float));
    if (pointInfo)
        mesh.curveInfo.upload(pointInfo, size_t(numPoints) * 4 * sizeof(float));
    if (mesh.ribbons) {
        mesh.hostPoints.assign(points, points + size_t(numPoints) * 4);
        ribbonBoxes(mesh);
    }
    buildGas(mesh, true);
    ++gasRefits_;
    sceneDirty_ = true;
}

void Renderer::addInstance(int meshId, const float* transform3x4, uint32_t visibility)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0)
        throw std::runtime_error("addInstance: unknown mesh id " + std::to_string(meshId));

    OptixInstance inst = {};
    std::memcpy(inst.transform, transform3x4, 12 * sizeof(float));
    inst.instanceId = unsigned(meshId);
    inst.sbtOffset = 0;
    inst.visibilityMask = visibility & 255u;
    inst.flags = OPTIX_INSTANCE_FLAG_NONE;
    inst.traversableHandle = meshes_[meshId].handle;
    instances_.push_back(inst);
    sceneDirty_ = true;
}

void Renderer::setInstanceMotion(uint32_t count, const uint32_t* instances, const float* open3x4,
                                 const float* close3x4)
{
    if (count > 0 && (!instances || !open3x4 || !close3x4))
        throw std::runtime_error("setInstanceMotion: missing arrays");
    motion_.clear();
    for (uint32_t i = 0; i < count; ++i) {
        if (instances[i] >= instances_.size())
            throw std::runtime_error("setInstanceMotion: unknown instance " + std::to_string(instances[i]));
        InstanceMotion m;
        m.instance = instances[i];
        std::memcpy(m.open, open3x4 + size_t(i) * 12, sizeof(m.open));
        std::memcpy(m.close, close3x4 + size_t(i) * 12, sizeof(m.close));
        motion_.push_back(m);
    }
    sceneDirty_ = true;
}

// SRT key of a 3x4 transform M = [A | t]: A = Q U (Gram-Schmidt on A's columns; Q a
// rotation, U upper triangular: scale and shear), Q as a quaternion.
static OptixSRTData srtOf(const double m[12])
{
    double a[3][3], q[3][3], u[3][3] = {};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            a[c][r] = m[r * 4 + c];  // a[c] = column c
    auto dot = [](const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; };
    for (int c = 0; c < 3; ++c) {
        double v[3] = {a[c][0], a[c][1], a[c][2]};
        for (int k = 0; k < c; ++k) {
            u[k][c] = dot(q[k], a[c]);
            for (int j = 0; j < 3; ++j)
                v[j] -= u[k][c] * q[k][j];
        }
        u[c][c] = std::sqrt(dot(v, v));
        for (int j = 0; j < 3; ++j)
            q[c][j] = u[c][c] > 1e-30 ? v[j] / u[c][c] : (j == c ? 1.0 : 0.0);
    }
    const double det = q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[1][0] * (q[0][1] * q[2][2] - q[0][2] * q[2][1])
                     + q[2][0] * (q[0][1] * q[1][2] - q[0][2] * q[1][1]);
    if (det < 0.0) {  // a mirror: into the scale
        for (int j = 0; j < 3; ++j)
            q[2][j] = -q[2][j];
        u[2][2] = -u[2][2];
    }
    // Rotation matrix R[r][c] = q[c][r] to a quaternion (w >= 0).
    const double r00 = q[0][0], r11 = q[1][1], r22 = q[2][2];
    double qx, qy, qz, qw;
    const double tr = r00 + r11 + r22;
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * s;
        qx = (q[1][2] - q[2][1]) / s;
        qy = (q[2][0] - q[0][2]) / s;
        qz = (q[0][1] - q[1][0]) / s;
    } else if (r00 > r11 && r00 > r22) {
        const double s = std::sqrt(1.0 + r00 - r11 - r22) * 2.0;
        qw = (q[1][2] - q[2][1]) / s;
        qx = 0.25 * s;
        qy = (q[1][0] + q[0][1]) / s;
        qz = (q[2][0] + q[0][2]) / s;
    } else if (r11 > r22) {
        const double s = std::sqrt(1.0 + r11 - r00 - r22) * 2.0;
        qw = (q[2][0] - q[0][2]) / s;
        qx = (q[1][0] + q[0][1]) / s;
        qy = 0.25 * s;
        qz = (q[2][1] + q[1][2]) / s;
    } else {
        const double s = std::sqrt(1.0 + r22 - r00 - r11) * 2.0;
        qw = (q[0][1] - q[1][0]) / s;
        qx = (q[2][0] + q[0][2]) / s;
        qy = (q[2][1] + q[1][2]) / s;
        qz = 0.25 * s;
    }
    if (qw < 0.0) {
        qx = -qx; qy = -qy; qz = -qz; qw = -qw;
    }
    OptixSRTData d = {};
    d.sx = float(u[0][0]); d.a = float(u[0][1]); d.b = float(u[0][2]);
    d.sy = float(u[1][1]); d.c = float(u[1][2]);
    d.sz = float(u[2][2]);
    d.qx = float(qx); d.qy = float(qy); d.qz = float(qz); d.qw = float(qw);
    d.tx = float(m[3]); d.ty = float(m[7]); d.tz = float(m[11]);
    return d;
}

// open^-1 * close, both 3x4 (affine).
static void relativeTransform(const float* open, const float* close, double out[12])
{
    const double a = open[0], b = open[1], c = open[2], d = open[4], e = open[5], f = open[6], g = open[8],
                 h = open[9], i = open[10];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    const double inv[3][3] = {{(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det},
                              {(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det},
                              {(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det}};
    const double t[3] = {open[3], open[7], open[11]};
    for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 4; ++col) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k)
                s += inv[r][k] * (close[k * 4 + col] - (col == 3 ? t[k] : 0.0));
            out[r * 4 + col] = s;
        }
    }
}

int Renderer::addTexture(const void* pixels, uint32_t width, uint32_t height, int format, int filter, int wrap)
{
    Texture* texture = new Texture(pixels, width, height, format, filter, wrap, wrap);
    texturesDirty_ = true;
    for (size_t i = 0; i < textures_.size(); ++i) {  // reuse a removed texture's slot
        if (!textures_[i]) {
            textures_[i] = texture;
            return int(i);
        }
    }
    textures_.push_back(texture);
    return int(textures_.size()) - 1;
}

int Renderer::addTexture3d(const float* values, uint32_t width, uint32_t height, uint32_t depth,
                           uint32_t channels, int filter)
{
    Texture* texture = new Texture(values, width, height, depth, channels, filter);
    texturesDirty_ = true;
    for (size_t i = 0; i < textures_.size(); ++i) {
        if (!textures_[i]) {
            textures_[i] = texture;
            return int(i);
        }
    }
    textures_.push_back(texture);
    return int(textures_.size()) - 1;
}

void Renderer::setMeshColors(int meshId, const float* cornerColors)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0)
        throw std::runtime_error("setMeshColors: unknown mesh id " + std::to_string(meshId));
    Mesh& mesh = meshes_[meshId];
    if (cornerColors)
        mesh.colors.upload(cornerColors, size_t(mesh.numTriangles) * 12 * sizeof(float));
    else
        mesh.colors.free();
    sceneDirty_ = true;
}

void Renderer::setMeshRest(int meshId, const float* cornerPositions)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0)
        throw std::runtime_error("setMeshRest: unknown mesh id " + std::to_string(meshId));
    Mesh& mesh = meshes_[meshId];
    if (cornerPositions)
        mesh.rest.upload(cornerPositions, size_t(mesh.numTriangles) * 9 * sizeof(float));
    else
        mesh.rest.free();
    sceneDirty_ = true;
}

void Renderer::setMeshRestNormals(int meshId, const float* cornerNormals)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0)
        throw std::runtime_error("setMeshRestNormals: unknown mesh id " + std::to_string(meshId));
    Mesh& mesh = meshes_[meshId];
    if (cornerNormals)
        mesh.restNormals.upload(cornerNormals, size_t(mesh.numTriangles) * 9 * sizeof(float));
    else
        mesh.restNormals.free();
    sceneDirty_ = true;
}

void Renderer::setMeshFlags(int meshId, uint32_t flags)
{
    if (meshId < 0 || size_t(meshId) >= meshes_.size() || meshes_[meshId].handle == 0)
        throw std::runtime_error("setMeshFlags: unknown mesh id " + std::to_string(meshId));
    meshes_[meshId].flags = flags;
    sceneDirty_ = true;
}

void Renderer::setInstanceInfo(const float* info, uint32_t count)
{
    if (count > 0 && !info)
        throw std::runtime_error("setInstanceInfo: missing data");
    if (count > 0)
        instanceInfo_.upload(info, size_t(count) * 20 * sizeof(float));
    numInstanceInfo_ = count;
}

void Renderer::setShadowSets(const uint32_t* masks, uint32_t count)
{
    if (count > 0 && !masks)
        throw std::runtime_error("setShadowSets: missing data");
    if (count > 0)
        shadowSets_.upload(masks, size_t(count) * sizeof(uint32_t));
    numShadowSets_ = count;
}

void Renderer::setEmitterLinks(const uint32_t* links, uint32_t count)
{
    if (count > 0 && !links)
        throw std::runtime_error("setEmitterLinks: missing data");
    if (count > 0)
        emitterLinks_.upload(links, size_t(count) * sizeof(uint32_t));
    numEmitterLinks_ = count;
}

void Renderer::setTextureTiles(int texture, uint32_t cols, uint32_t rows)
{
    if (texture < 0 || size_t(texture) >= textures_.size() || !textures_[texture])
        throw std::runtime_error("setTextureTiles: no such texture");
    Texture& t = *textures_[texture];
    if (cols > 0 && (cols > 10 || rows == 0 || t.width() % cols || t.height() % rows ||
                     t.width() / cols < 3 || t.height() / rows < 3))
        throw std::runtime_error("setTextureTiles: the grid does not divide the texture into tiles");
    t.tileCols = cols;
    t.tileRows = cols > 0 ? rows : 0;
    texturesDirty_ = true;
}

void Renderer::bakeWorld(int program, int length, int resultReg, uint32_t rayFlags, uint32_t width,
                         uint32_t height, float* out)
{
    if (!out || width == 0 || height == 0)
        throw std::runtime_error("bakeWorld: no output");
    if (program < 0 || length <= 0 || uint32_t(program + length) > numNodeOps_ || resultReg < 0
        || resultReg >= int(NODE_REGISTERS))
        throw std::runtime_error("bakeWorld: no such program");
    const size_t n = size_t(width) * height;
    bakeBuffer_.reserve(n * sizeof(float4));
    LaunchParams p = launchParams();
    p.auxPass = AUX_WORLD_BAKE;
    p.bakeProgram = program;
    p.bakeLength = length;
    p.bakeReg = resultReg;
    p.bakeFlags = rayFlags;
    p.bakeWidth = width;
    p.bakeHeight = height;
    p.bakeOut = bakeBuffer_.as<float4>();
    uploadParamsAsync(p);
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, width, height, 1));
    CUDA_CHECK(cudaMemcpyAsync(out, bakeBuffer_.as<void>(), n * sizeof(float4), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

// Stroke cells hashed into a power-of-two table, linear probing; an empty slot has w = INT_MIN.
static uint32_t strokeHash(int x, int y, int z, int w)
{
    uint32_t h = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u ^ uint32_t(w) * 2654435761u;
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    return h ^ (h >> 15);
}

void Renderer::setDecals(const float* decals, uint32_t count, const uint32_t* instanceLayers, uint32_t numInstances)
{
    numDecals_ = decals ? count : 0;
    if (numDecals_)
        decals_.upload(decals, size_t(count) * tlx::DECAL_FLOAT4S * sizeof(float4));
    numDecalLayers_ = instanceLayers ? numInstances : 0;
    if (numDecalLayers_)
        decalLayers_.upload(instanceLayers, size_t(numInstances) * sizeof(uint32_t));
}

uint32_t Renderer::strokeCellCapacity(uint32_t count)
{
    uint32_t cap = 16;
    while (cap < count * 2)
        cap *= 2;
    return cap;
}

void Renderer::buildStrokeCells(const int32_t* keys, const float* normals, uint32_t count, int32_t* outKeys,
                                float* outNormals)
{
    const uint32_t cap = strokeCellCapacity(count);
    int4* k = reinterpret_cast<int4*>(outKeys);
    float4* n = reinterpret_cast<float4*>(outNormals);
    std::fill(k, k + cap, make_int4(0, 0, 0, INT_MIN));
    std::fill(n, n + cap, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    for (uint32_t i = 0; i < count; ++i) {
        const int* key = keys + 4 * i;
        uint32_t s = strokeHash(key[0], key[1], key[2], key[3]) & (cap - 1);
        while (k[s].w != INT_MIN && !(k[s].x == key[0] && k[s].y == key[1] && k[s].z == key[2] && k[s].w == key[3]))
            s = (s + 1) & (cap - 1);
        k[s] = make_int4(key[0], key[1], key[2], key[3]);
        n[s].x += normals[3 * i];
        n[s].y += normals[3 * i + 1];
        n[s].z += normals[3 * i + 2];
    }
}

void Renderer::setStrokeCells(const int32_t* keys, const float* normals, uint32_t capacity)
{
    strokeKeys_.upload(keys, capacity * sizeof(int4));
    strokeNormals_.upload(normals, capacity * sizeof(float4));
    strokeCapacity_ = capacity;
}

void Renderer::setStrokeTable(const int32_t* keys, const float* normals, uint32_t count)
{
    strokeCapacity_ = 0;
    if (!keys || !normals || count == 0)
        return;
    const uint32_t cap = strokeCellCapacity(count);
    std::vector<int4> k(cap);
    std::vector<float4> n(cap);
    buildStrokeCells(keys, normals, count, reinterpret_cast<int32_t*>(k.data()), reinterpret_cast<float*>(n.data()));
    setStrokeCells(reinterpret_cast<int32_t*>(k.data()), reinterpret_cast<float*>(n.data()), cap);
}

void Renderer::setCameraEnvironment(const float* rgba, uint32_t width, uint32_t height)
{
    delete cameraEnv_;
    cameraEnv_ = nullptr;
    if (rgba && width > 0 && height > 0)
        cameraEnv_ = new Texture(rgba, width, height, TLX_TEX_RGBA32F, TLX_FILTER_LINEAR, TLX_WRAP_REPEAT,
                                 TLX_WRAP_EXTEND);
}

void Renderer::setTextureAssociated(int texture, bool associated)
{
    if (texture < 0 || size_t(texture) >= textures_.size() || !textures_[texture])
        throw std::runtime_error("setTextureAssociated: no such texture");
    textures_[texture]->associated = associated;
    texturesDirty_ = true;
}

void Renderer::setNodeProgram(const TlxNodeOp* ops, uint32_t numOps, const float* consts, uint32_t numConsts)
{
    static_assert(sizeof(TlxNodeOp) == sizeof(NodeOp), "TlxNodeOp and NodeOp must match");
    if (numOps > 0 && !ops)
        throw std::runtime_error("setNodeProgram: missing ops");
    if (numConsts > 0 && !consts)
        throw std::runtime_error("setNodeProgram: missing constants");
    if (numOps > 0)
        nodeOps_.upload(ops, size_t(numOps) * sizeof(NodeOp));
    if (numConsts > 0)
        nodeConsts_.upload(consts, size_t(numConsts) * 4 * sizeof(float));
    numNodeOps_ = numOps;
    anyAo_ = false;
    for (uint32_t i = 0; i < numOps; ++i)
        anyAo_ |= ops[i].op == tlx::OP_AO;
}

// Luminance of a material's constant emission over all its closures: the weight of its
// triangles among the lights. Register-driven factors count as 1.
float Renderer::materialEmissionWeight(uint32_t id) const
{
    if (id >= hostMaterials_.size())
        return 0.0f;
    const TlxMaterial& first = hostMaterials_[id];
    if (first.material_flags & TLX_MATERIAL_NO_NEE)
        return 0.0f;  // not light-sampled: a pick probability of 0 gives BSDF hits full weight
    const uint32_t n = first.num_closures > 0 ? uint32_t(first.num_closures) : 1u;
    float sum = 0.0f;
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t i = k == 0 ? id : uint32_t(first.extra_closures) + k - 1;
        if (i >= hostMaterials_.size())
            break;
        const TlxMaterial& m = hostMaterials_[i];
        if (m.closure != TLX_CLOSURE_PRINCIPLED && m.closure != TLX_CLOSURE_EMISSION)
            continue;
        const float color = m.emission_color_reg >= 0 ? 1.0f : luminance(m.emission_color);
        const float strength = m.emission_strength_reg >= 0 ? 1.0f : m.emission_strength;
        sum += color * strength * m.weight;
    }
    return sum > 0.0f ? sum : 0.0f;
}

void Renderer::setMaterials(const TlxMaterial* materials, uint32_t count)
{
    if (!materials || count == 0)
        throw std::runtime_error("setMaterials: need at least one material");
    hostMaterials_.assign(materials, materials + count);
    std::vector<Material> device(count);
    for (uint32_t i = 0; i < count; ++i) {
        const TlxMaterial& s = materials[i];
        Material& d = device[i];
        d.baseColor = f3(s.base_color);
        d.baseColorTex = s.base_color_tex;
        d.specularTint = f3(s.specular_tint);
        d.roughnessTex = s.roughness_tex;
        d.emissionColor = f3(s.emission_color);
        d.emissionTex = s.emission_tex;
        d.roughness = s.roughness;
        d.metallic = s.metallic;
        d.ior = s.ior;
        // Two-term Cauchy fit through n(d) = ior and the Abbe number (addon/mirage/spectral.py).
        d.cauchyB = s.abbe > 0.0f && std::isfinite(s.abbe)
            ? (s.ior - 1.0f) / (s.abbe * (1.0f / (486.13f * 486.13f) - 1.0f / (656.27f * 656.27f))) : 0.0f;
        d.specularIorLevel = s.specular_ior_level;
        d.transmission = s.transmission;
        d.emissionStrength = s.emission_strength;
        d.metallicTex = s.metallic_tex;
        d.flags = s.flags;
        d.normalTex = s.normal_tex;
        d.normalSpace = s.normal_space;
        d.normalStrength = s.normal_strength;
        d.bumpTex = s.bump_tex;
        d.bumpStrength = s.bump_strength;
        d.bumpDistance = s.bump_distance;
        d.bumpStep = make_float2(0.25f * s.bump_step[0], 0.25f * s.bump_step[1]);
        d.closure = s.closure;
        d.numClosures = s.num_closures > 0 ? s.num_closures : 1;
        d.extraClosures = s.extra_closures;
        d.weight = s.weight;
        d.weightReg = s.weight_reg;
        d.program = s.program;
        d.programLength = s.program_length;
        d.materialFlags = s.material_flags;
        d.baseColorReg = s.base_color_reg;
        d.roughnessReg = s.roughness_reg;
        d.metallicReg = s.metallic_reg;
        d.transmissionReg = s.transmission_reg;
        d.emissionColorReg = s.emission_color_reg;
        d.emissionStrengthReg = s.emission_strength_reg;
        d.normalReg = s.normal_reg;
        d.bumpReg = s.bump_reg;
        d.specularReg = s.specular_reg;
        d.coatWeight = s.coat_weight;
        d.coatRoughness = s.coat_roughness;
        d.coatIor = s.coat_ior;
        d.coatTint = f3(s.coat_tint);
        d.sheenWeight = s.sheen_weight;
        d.sheenRoughness = s.sheen_roughness;
        d.sheenTint = f3(s.sheen_tint);
        d.anisotropic = s.anisotropic;
        d.anisotropicRotation = s.anisotropic_rotation;
        d.coatWeightReg = s.coat_weight_reg;
        d.coatRoughnessReg = s.coat_roughness_reg;
        d.coatTintReg = s.coat_tint_reg;
        d.coatNormalReg = s.coat_normal_reg;
        d.sheenWeightReg = s.sheen_weight_reg;
        d.sheenTintReg = s.sheen_tint_reg;
        d.anisotropicReg = s.anisotropic_reg;
        d.tangentReg = s.tangent_reg;
        d.displaceReg = s.displace_reg;
        d.displaceVectorReg = s.displace_vector_reg;
        d.subsurfaceWeight = s.subsurface_weight;
        d.subsurfaceRadius = f3(s.subsurface_radius);
        d.subsurfaceAnisotropy = s.subsurface_anisotropy;
        d.subsurfaceIor = s.subsurface_ior;
        d.subsurfaceMethod = s.subsurface_method;
        d.subsurfaceWeightReg = s.subsurface_weight_reg;
        d.subsurfaceScaleReg = s.subsurface_scale_reg;
        d.anisotropicRotationReg = s.anisotropic_rotation_reg;
        d.volume = -1;
    }
    for (size_t v = 0; v < hostVolumes_.size(); ++v)
        if (hostVolumes_[v].material < count)
            device[hostVolumes_[v].material].volume = int(v);
    anyTransparent_ = anySubsurface_ = anyDispersion_ = anyCoat_ = anySheen_ = anyAnisotropic_ = anyCoatNormal_ = false;
    for (uint32_t i = 0; i < count; ++i) {
        const Material& d = device[i];
        device[i].emissionWeight = materialEmissionWeight(i);
        anyTransparent_ |= (materials[i].material_flags & TLX_MATERIAL_TRANSPARENT) != 0;
        anySubsurface_ |= d.subsurfaceWeight > 0.0f || d.subsurfaceWeightReg >= 0;
        anyDispersion_ |= d.cauchyB > 0.0f;
        anyCoat_ |= d.coatWeight > 0.0f || d.coatWeightReg >= 0;
        anyCoatNormal_ |= (d.coatWeight > 0.0f || d.coatWeightReg >= 0) && d.coatNormalReg >= 0;
        anySheen_ |= d.sheenWeight > 0.0f || d.sheenWeightReg >= 0;
        anyAnisotropic_ |= d.anisotropic > 0.0f || d.anisotropicReg >= 0;
    }
    materialBuffer_.upload(device.data(), device.size() * sizeof(Material));
    lightsDirty_ = true;  // emissive triangle weights depend on materials
}

void Renderer::setVolumes(const TlxVolume* volumes, uint32_t count)
{
    if (count > 0 && !volumes)
        throw std::runtime_error("setVolumes: null volume array");
    hostVolumes_.assign(volumes, volumes + count);
    std::vector<Volume> device(count);
    for (uint32_t i = 0; i < count; ++i) {
        const TlxVolume& s = volumes[i];
        device[i].sigmaS = f3(s.scatter);
        device[i].sigmaA = f3(s.absorption);
        device[i].emission = f3(s.emission);
        device[i].g = fminf(fmaxf(s.anisotropy, -0.99f), 0.99f);
        device[i].closures = s.num_closures > 0 ? s.closures : -1;
        device[i].numClosures = s.num_closures;
        device[i].noExtinction = s.no_extinction;
        device[i].majorant = fmaxf(s.majorant, 0.0f);
        device[i].sampling = s.sampling >= 0 && s.sampling <= 2 ? s.sampling : 0;
    }
    anyHeterogeneous_ = false;
    for (const Volume& v : device)
        anyHeterogeneous_ |= v.closures >= 0;
    if (count > 0)
        volumeBuffer_.upload(device.data(), device.size() * sizeof(Volume));
    if (!hostMaterials_.empty()) {
        const std::vector<TlxMaterial> materials = hostMaterials_;
        setMaterials(materials.data(), uint32_t(materials.size()));  // re-links Material::volume
    }
}

void Renderer::setLights(const TlxLight* lights, uint32_t count)
{
    if (count > 0 && !lights)
        throw std::runtime_error("setLights: null light array");
    hostLights_.assign(lights, lights + count);
    lightsDirty_ = true;
}

void Renderer::setEmissiveTriangles(const float* positions, const float* cornerUVs,
                                    const uint32_t* materials, uint32_t count)
{
    hostTriangles_.clear();
    if (count == 0)
        return;
    if (!positions || !materials)
        throw std::runtime_error("setEmissiveTriangles: missing buffers");
    hostTriangles_.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        TriangleLight& t = hostTriangles_[i];
        const float* p = positions + size_t(i) * 9;
        t.p0 = f3(p);
        t.p1 = f3(p + 3);
        t.p2 = f3(p + 6);
        if (cornerUVs) {
            const float* uv = cornerUVs + size_t(i) * 6;
            t.uv0 = make_float2(uv[0], uv[1]);
            t.uv1 = make_float2(uv[2], uv[3]);
            t.uv2 = make_float2(uv[4], uv[5]);
        } else {
            t.uv0 = t.uv1 = t.uv2 = make_float2(0.0f, 0.0f);
        }
        t.material = materials[i];
        t.instance = ~0u;
        const float ex = p[3] - p[0], ey = p[4] - p[1], ez = p[5] - p[2];
        const float fx = p[6] - p[0], fy = p[7] - p[1], fz = p[8] - p[2];
        const float cx = ey * fz - ez * fy, cy = ez * fx - ex * fz, cz = ex * fy - ey * fx;
        t.area = 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
    }
    lightsDirty_ = true;
}

void Renderer::setEmissiveInstances(const uint32_t* instances, uint32_t count)
{
    if (count != hostTriangles_.size())
        throw std::runtime_error("setEmissiveInstances: count differs from the emissive triangles");
    for (uint32_t i = 0; i < count; ++i)
        hostTriangles_[i].instance = instances ? instances[i] : ~0u;
    lightsDirty_ = true;
}

void Renderer::buildLights()
{
    lightsDirty_ = false;
    const bool withEnv = env_.texture && env_.sampled;
    const size_t numAnalytic = hostLights_.size() + (withEnv ? 1 : 0);
    const size_t numTotal = numAnalytic + hostTriangles_.size();

    std::vector<double> weights(numTotal, 0.0);
    std::vector<Light> device(numAnalytic);
    for (size_t i = 0; i < hostLights_.size(); ++i) {
        const TlxLight& s = hostLights_[i];
        Light& d = device[i];
        d.type = s.type;
        d.position = f3(s.position);
        d.direction = f3(s.direction);
        d.axisU = f3(s.u);
        d.axisV = f3(s.v);
        d.radius = s.radius;
        d.emission = f3(s.emission);
        d.spotCosHalf = s.spot_cos_half;
        d.spotSmooth = s.spot_smooth;
        d.area = s.area;
        d.flags = s.flags;
        d.spreadTan = d.spreadNorm = 0.0f;
        if (s.spread > 0.0f && s.spread < kPi) {
            // Radiance at angle t from the axis: max(0, 1 - tan t / tan a) times a gain that keeps
            // the emitted power (integral of cos t (1 - tan t / tan a) over the cone, against pi).
            const float a = 0.5f * s.spread;
            d.spreadTan = std::tan(a);
            d.spreadNorm = a > 0.05f ? d.spreadTan / (d.spreadTan - a) : 3.0f / (a * a);
        }
        weights[i] = s.weight > 0.0f ? s.weight : 0.0f;
    }
    for (size_t i = 0; i < hostTriangles_.size(); ++i) {
        const TriangleLight& t = hostTriangles_[i];
        float w = 0.0f;
        if (t.material < hostMaterials_.size()) {
            w = kPi * t.area * materialEmissionWeight(t.material);
        }
        weights[numAnalytic + i] = w > 0.0f ? w : 0.0f;
    }

    triangleAreaPdf_ = 0.0f;
    if (settings_.light_selection == 1 && !(portsOff_ & PORT_SELECTION)) {
        // Cycles' light distribution: every lamp alike, emissive triangles by area, half of
        // the samples to each kind when both are present.
        size_t lamps = withEnv ? 1 : 0;
        for (size_t i = 0; i < hostLights_.size(); ++i)
            lamps += weights[i] > 0.0 ? 1 : 0;
        double area = 0.0;
        for (size_t i = 0; i < hostTriangles_.size(); ++i)
            area += weights[numAnalytic + i] > 0.0 ? double(hostTriangles_[i].area) : 0.0;
        const double lampShare = area > 0.0 ? (lamps > 0 ? 0.5 : 0.0) : 1.0;
        for (size_t i = 0; i < hostLights_.size(); ++i)
            weights[i] = weights[i] > 0.0 ? lampShare / double(lamps) : 0.0;
        for (size_t i = 0; i < hostTriangles_.size(); ++i)
            weights[numAnalytic + i] = weights[numAnalytic + i] > 0.0
                ? (1.0 - lampShare) * hostTriangles_[i].area / area : 0.0;
        triangleAreaPdf_ = area > 0.0 ? float((1.0 - lampShare) / area) : 0.0f;
        if (withEnv) {
            envLightIndex_ = int(hostLights_.size());
            device[envLightIndex_] = Light();
            device[envLightIndex_].type = LIGHT_ENVIRONMENT;
            weights[envLightIndex_] = lampShare / double(lamps);
        } else {
            envLightIndex_ = -1;
        }
    }
    double total = 0.0;
    for (double w : weights)
        total += w;
    if (settings_.light_selection == 1 && !(portsOff_ & PORT_SELECTION)) {
        // weights are already probabilities
    } else if (withEnv) {
        // Lights and environment have no common unit; give the environment half
        // of the light samples when there are other lights, all otherwise.
        envLightIndex_ = int(hostLights_.size());
        device[envLightIndex_] = Light();
        device[envLightIndex_].type = LIGHT_ENVIRONMENT;
        weights[envLightIndex_] = total > 0.0 ? total : 1.0;
        total += weights[envLightIndex_];
    } else {
        envLightIndex_ = -1;
    }

    std::vector<float> cdf(numTotal), pdf(numTotal);
    double cumulative = 0.0;
    for (size_t i = 0; i < numTotal; ++i) {
        cumulative += weights[i];
        pdf[i] = total > 0.0 ? float(weights[i] / total) : 0.0f;
        cdf[i] = total > 0.0 ? float(cumulative / total) : 0.0f;
    }
    if (numTotal > 0 && total > 0.0)
        cdf[numTotal - 1] = 1.0f;

    lightBuffer_.upload(device.data(), device.size() * sizeof(Light));
    triangleBuffer_.upload(hostTriangles_.data(), hostTriangles_.size() * sizeof(TriangleLight));
    cdfBuffer_.upload(cdf.data(), cdf.size() * sizeof(float));
    pickPdfBuffer_.upload(pdf.data(), pdf.size() * sizeof(float));
    lightWeightTotal_ = total > 0.0 ? float(total) : 0.0f;
    numDeviceLights_ = unsigned(numAnalytic);
    if (total <= 0.0) {
        // Nothing to sample: disable next-event estimation entirely.
        numDeviceLights_ = 0;
        hostTriangles_.clear();
    }
}

void Renderer::buildScene()
{
    bool curves = false;
    for (const OptixInstance& inst : instances_)
        curves = curves || meshes_[inst.instanceId].curves;
    ensurePipeline(!motion_.empty(), curves, pipelineBound_);
    sceneDirty_ = false;
    ias_ = 0;
    if (instances_.empty()) {
        iasLayout_.clear();
        return;
    }

    std::vector<MeshRecord> records(meshes_.size());
    for (size_t i = 0; i < meshes_.size(); ++i) {
        records[i].vertices = meshes_[i].vertices.as<const float3>();
        records[i].indices = meshes_[i].indices.as<const uint3>();
        records[i].cornerNormals = meshes_[i].normals.as<const float3>();
        records[i].cornerUVs = meshes_[i].uvs.as<const float2>();
        records[i].cornerColors = meshes_[i].colors.as<const float4>();
        records[i].cornerRest = meshes_[i].rest.as<const float3>();
        records[i].cornerRestNormals = meshes_[i].restNormals.as<const float3>();
        records[i].triMaterials = meshes_[i].materials.as<const unsigned int>();
        records[i].curveInfo = meshes_[i].curveInfo.as<const float4>();
        records[i].flags = meshes_[i].flags | (meshes_[i].curves ? tlx::MESH_CURVES : 0u)
                         | (meshes_[i].ribbons ? tlx::MESH_RIBBON | (meshes_[i].ribbons << tlx::MESH_RIBBON_SHIFT) : 0u);
    }
    meshRecords_.upload(records.data(), records.size() * sizeof(MeshRecord));

    // Moving instances: the instance keeps the pose at shutter open (object-space lookups
    // read it), and an SRT motion transform below it goes from identity to open^-1 close.
    std::vector<OptixInstance> built = instances_;
    for (OptixInstance& inst : built)
        inst.sbtOffset = !meshes_[inst.instanceId].curves ? 0u : meshes_[inst.instanceId].ribbons ? 2u : 1u;
    if (!motion_.empty()) {
        constexpr size_t stride = (sizeof(OptixSRTMotionTransform) + OPTIX_TRANSFORM_BYTE_ALIGNMENT - 1)
                                / OPTIX_TRANSFORM_BYTE_ALIGNMENT * OPTIX_TRANSFORM_BYTE_ALIGNMENT;
        std::vector<unsigned char> host(stride * motion_.size(), 0);
        for (size_t k = 0; k < motion_.size(); ++k) {
            const InstanceMotion& m = motion_[k];
            OptixSRTMotionTransform t = {};
            t.child = meshes_[instances_[m.instance].instanceId].handle;
            t.motionOptions.numKeys = 2;
            t.motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
            t.motionOptions.timeBegin = 0.0f;
            t.motionOptions.timeEnd = 1.0f;
            const double identity[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
            double rel[12];
            relativeTransform(m.open, m.close, rel);
            t.srtData[0] = srtOf(identity);
            t.srtData[1] = srtOf(rel);
            std::memcpy(host.data() + k * stride, &t, sizeof(t));
            std::memcpy(built[m.instance].transform, m.open, sizeof(m.open));
        }
        motionTransforms_.reserve(host.size());
        motionTransforms_.upload(host.data(), host.size());
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (size_t k = 0; k < motion_.size(); ++k) {
            OptixTraversableHandle h = 0;
            OPTIX_CHECK(optixConvertPointerToTraversableHandle(
                context_, motionTransforms_.ptr() + k * stride, OPTIX_TRAVERSABLE_TYPE_SRT_MOTION_TRANSFORM, &h));
            built[motion_[k].instance].traversableHandle = h;
        }
    }
    instanceBuffer_.upload(built.data(), built.size() * sizeof(OptixInstance));

    OptixBuildInput input = {};
    input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances = instanceBuffer_.ptr();
    input.instanceArray.numInstances = unsigned(instances_.size());

    // Same instances of the same mesh trees in the same order: only transforms (or the
    // meshes' refitted trees) changed, and a refit keeps the tree's topology.
    std::vector<OptixTraversableHandle> layout;
    layout.reserve(instances_.size());
    for (const OptixInstance& inst : built)
        layout.push_back(inst.traversableHandle);
    const bool refit = motion_.empty() && !iasLayout_.empty() && layout == iasLayout_;

    OptixAccelBuildOptions options = {};
    // Random instance access: heterogeneous volumes read an instance's transform by index.
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_UPDATE
                       | OPTIX_BUILD_FLAG_ALLOW_RANDOM_INSTANCE_ACCESS;
    options.operation = refit ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes = {};
    OPTIX_CHECK(optixAccelComputeMemoryUsage(context_, &options, &input, 1, &sizes));
    const size_t tempSize = refit ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes;
    iasTemp_.reserve(std::max<size_t>(tempSize, 8));
    if (!refit)
        iasBuffer_.reserve(sizes.outputSizeInBytes);
    OPTIX_CHECK(optixAccelBuild(context_, stream_, &options, &input, 1, iasTemp_.ptr(), tempSize,
                                iasBuffer_.ptr(), sizes.outputSizeInBytes, &ias_, nullptr, 0));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    iasLayout_ = std::move(layout);
    lastIasRefit_ = refit;
}

void Renderer::render(uint32_t width, uint32_t height, uint32_t samples, float* outRgba)
{
    if (!outRgba)
        throw std::runtime_error("render: no output buffer");
    renderSamples(width, height, 0, samples > 0 ? samples : 1, outRgba);
}

LaunchParams Renderer::launchParams()
{
    if (sceneDirty_)
        buildScene();
    if (lightsDirty_)
        buildLights();
    if (texturesDirty_) {
        std::vector<cudaTextureObject_t> objects;
        std::vector<unsigned char> flags;
        std::vector<float4> tiles;
        for (const Texture* t : textures_) {
            objects.push_back(t ? t->object() : 0);
            flags.push_back(t ? (t->srgb() ? TEXTURE_SRGB : 0) | (t->associated ? TEXTURE_ASSOCIATED : 0) : 0);
            if (t && t->tileCols > 0)  // grid, and one border pixel as a fraction of a cell
                tiles.push_back(make_float4(float(t->tileCols), float(t->tileRows),
                                            float(t->tileCols) / float(t->width()),
                                            float(t->tileRows) / float(t->height())));
            else
                tiles.push_back(make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        textureObjects_.upload(objects.data(), objects.size() * sizeof(cudaTextureObject_t));
        textureFlags_.upload(flags.data(), flags.size());
        textureTiles_.upload(tiles.data(), tiles.size() * sizeof(float4));
        texturesDirty_ = false;
    }

    LaunchParams p = {};
    p.accum = accum_.as<float4>();
    p.accumHalf = accumHalf_.as<float4>();
    p.accumAlbedo = accumAlbedo_.as<float4>();
    p.accumNormal = accumNormal_.as<float4>();
    p.accumPassNormal = accumPassNormal_.as<float4>();
    p.pixelSamples = pixelSamples_.as<unsigned int>();
    p.converged = converged_.as<unsigned char>();
    p.convergedTmp = convergedTmp_.as<unsigned char>();
    p.activeCount = activeCount_.as<unsigned int>();
    p.activeList = activeList_.as<unsigned int>();
    p.adaptive = settings_.adaptive_threshold > 0.0f;
    p.adaptiveThreshold = settings_.adaptive_threshold;
    p.outColor = outColor_.as<float4>();
    p.outAlbedo = outAlbedo_.as<float4>();
    p.outNormal = outNormal_.as<float4>();
    p.outPassNormal = outPassNormal_.as<float4>();
    p.width = accumWidth_;
    p.height = accumHeight_;
    p.seed = 0x9e3779b9u ^ settings_.seed;
    p.camOrigin = f3(camera_.origin);
    p.camLowerLeft = f3(camera_.lower_left);
    p.camRight = f3(camera_.right);
    p.camUp = f3(camera_.up);
    p.camForward = f3(camera_.forward);
    p.camOrtho = camera_.ortho == TLX_CAMERA_OSL && !oslCameraGroup_ ? TLX_CAMERA_PERSPECTIVE : camera_.ortho;
    p.oslSensorSize = make_float2(camera_.sensor_size[0], camera_.sensor_size[1]);
    p.oslApertureSize = camera_.aperture_size;
    p.camLensRadius = camera_.ortho == TLX_CAMERA_PERSPECTIVE ? camera_.lens_radius : 0.0f;
    p.camFocalDistance = camera_.focal_distance;
    p.camBlades = camera_.aperture_blades >= 3 ? float(camera_.aperture_blades) : 0.0f;
    p.camBladeRotation = camera_.aperture_rotation;
    p.camInvRatio = camera_.aperture_ratio > 0.0f ? 1.0f / camera_.aperture_ratio : 1.0f;
    p.clipCount = std::min(std::max(settings_.clip_count, 0), 4);
    for (int i = 0; i < 4; ++i)
        p.clipPlanes[i] = make_float4(settings_.clip_planes[4 * i], settings_.clip_planes[4 * i + 1],
                                      settings_.clip_planes[4 * i + 2], settings_.clip_planes[4 * i + 3]);
    p.clipBoxCount = std::min(std::max(settings_.clip_box_count, 0), 4);
    p.clipBoxCut = settings_.clip_box_cut;
    for (int i = 0; i < 12; ++i)
        p.clipBoxes[i] = make_float4(settings_.clip_boxes[4 * i], settings_.clip_boxes[4 * i + 1],
                                     settings_.clip_boxes[4 * i + 2], settings_.clip_boxes[4 * i + 3]);
    p.camMotion = camera_.motion && camera_.ortho != TLX_CAMERA_OSL ? 1 : 0;
    p.camOrigin1 = f3(camera_.origin1);
    p.camLowerLeft1 = f3(camera_.lower_left1);
    p.camRight1 = f3(camera_.right1);
    p.camUp1 = f3(camera_.up1);
    p.camForward1 = f3(camera_.forward1);
    p.oslApertureRatio = camera_.aperture_ratio;
    p.oslFocalDistance = camera_.focal_distance;
    const float* r = camera_.raster;
    p.oslRaster = r[2] == 0.0f && r[3] == 0.0f ? make_float4(0.0f, 0.0f, 1.0f, 1.0f)
                                               : make_float4(r[0], r[1], r[2], r[3]);
    for (int i = 0; i < 8; ++i) {
        const int id = cameraTextures_[i];
        p.oslTextures[i] = id >= 0 && size_t(id) < textures_.size() && textures_[id] ? id : -1;
    }
    p.worldColor = f3(settings_.world_color);
    p.maxBounces = settings_.max_bounces;
    const TlxSettings& s = settings_;
    const bool cyc = s.use_integrator != 0;
    p.maxDiffuse = cyc ? s.max_diffuse_bounces : 0xffffffffu;
    p.maxGlossy = cyc ? s.max_glossy_bounces : 0xffffffffu;
    p.maxTransmission = cyc ? s.max_transmission_bounces : 0xffffffffu;
    p.maxTransparent = cyc ? s.max_transparent_bounces : 16u;
    p.maxVolume = cyc ? s.max_volume_bounces : 0xffffffffu;
    // Cycles compares a contribution's sum of RGB with three times the setting.
    p.clampDirect = cyc ? 3.0f * std::max(s.clamp_direct, 0.0f) : 0.0f;
    p.clampIndirect = cyc ? 3.0f * std::max(s.clamp_indirect, 0.0f) : 0.0f;
    p.filterGlossy = cyc ? std::max(s.filter_glossy, 0.0f) : 0.0f;
    p.causticsReflective = cyc ? s.caustics_reflective : 1;
    p.causticsRefractive = cyc ? s.caustics_refractive : 1;
    p.lightThreshold = cyc && !(portsOff_ & PORT_THRESHOLD) ? std::max(s.light_threshold, 0.0f) : 0.0f;
    p.russianRoulette = cyc && !(portsOff_ & PORT_ROULETTE);
    p.portsOff = portsOff_;
    p.minBounces = s.min_light_bounces + 1;  // Cycles keeps the setting plus one (measured)
    p.minTransparent = s.min_transparent_bounces + 1;
    p.transparentBackground = settings_.transparent_background;
    p.lightPathFullWeight = settings_.light_path_full_weight;
    p.npr = settings_.npr;
    p.nprBands = std::max<uint32_t>(1, settings_.npr_bands);
    p.nprShadows = settings_.npr_shadows;
    p.nprSpecular = settings_.npr_specular;
    p.nprLineWidth = settings_.npr_line_width;
    p.nprLineColor = f3(settings_.npr_line_color);
    p.nprCosCrease = cosf(settings_.npr_crease_angle);
    p.nprDepthThreshold = settings_.npr_depth_threshold;
    p.nprFill = settings_.npr_fill;
    p.nprUseBands = settings_.npr ? settings_.npr_use_bands : 0;
    p.nprStrokes = settings_.npr_strokes && strokeCapacity_ > 0 ? 1 : 0;
    p.nprErode = settings_.npr_erode;
    p.nprSpill = settings_.npr_spill;
    p.nprBrushNoise = std::max(settings_.npr_brush_noise, 1.0f);
    p.nprSrc = brushSrc_.as<const float4>();
    p.strokeInvSize = 1.0f / std::max(settings_.npr_stroke_size, 1e-4f);
    p.strokeStretch = std::max(settings_.npr_stroke_stretch, 1.0f);
    p.strokeStrength = std::min(std::max(settings_.npr_stroke_strength, 0.0f), 1.0f);
    p.strokeAnchor = settings_.npr_stroke_anchor;
    p.strokeShape = settings_.npr_stroke_shape;
    p.strokeHue = settings_.npr_stroke_hue;
    p.strokeValue = settings_.npr_stroke_value;
    p.decals = numDecals_ ? decals_.as<const float4>() : nullptr;
    p.numDecals = numDecals_;
    p.decalLayers = numDecalLayers_ ? decalLayers_.as<const unsigned int>() : nullptr;
    p.numDecalLayers = numDecalLayers_;
    p.strokeKeys = strokeKeys_.as<const int4>();
    p.strokeNormals = strokeNormals_.as<const float4>();
    p.strokeMask = strokeCapacity_ ? strokeCapacity_ - 1 : 0;
    for (int k = 0; k < 9; ++k)
        p.envSH[k] = f3(env_.sh[k]);
    p.envIrradianceMax = env_.irradianceMax;
    p.nprId = nprId_.as<unsigned int>();
    p.handle = ias_;
    p.meshes = meshRecords_.as<const MeshRecord>();
    p.materials = materialBuffer_.as<const Material>();
    p.numMaterials = unsigned(hostMaterials_.size());
    p.volumes = volumeBuffer_.as<const Volume>();
    p.numVolumes = unsigned(hostVolumes_.size());
    p.nodeOps = nodeOps_.as<const NodeOp>();
    p.nodeConsts = nodeConsts_.as<const float4>();
    p.anyTransparent = anyTransparent_ ? 1 : 0;
    p.anySubsurface = anySubsurface_ ? 1 : 0;
    p.anyDispersion = anyDispersion_ ? 1 : 0;
    p.anyCoat = anyCoat_ ? 1 : 0;
    p.anyCoatNormal = anyCoatNormal_ ? 1 : 0;
    p.anySheen = anySheen_ ? 1 : 0;
    p.anyAo = anyAo_ ? 1 : 0;
    p.anyAnisotropic = anyAnisotropic_ ? 1 : 0;
    p.anyHeterogeneous = anyHeterogeneous_ ? 1 : 0;
    p.textures = textureObjects_.as<const cudaTextureObject_t>();
    p.textureFlags = textureFlags_.as<const unsigned char>();
    p.textureTiles = textureTiles_.as<const float4>();
    p.instanceInfo = instanceInfo_.as<const float4>();
    p.numInstanceInfo = numInstanceInfo_;
    p.shadowSets = numShadowSets_ ? shadowSets_.as<const unsigned int>() : nullptr;
    p.numShadowSets = numShadowSets_;
    p.emitterLinks = numEmitterLinks_ ? emitterLinks_.as<const unsigned int>() : nullptr;
    p.numEmitterLinks = numEmitterLinks_;
    p.envCameraTexture = cameraEnv_ ? cameraEnv_->object() : 0;
    if (env_.texture) {
        p.envTexture = env_.texture->object();
        p.envWidth = env_.width;
        p.envHeight = env_.height;
        p.envScale = f3(env_.scale);
        p.envRotX = f3(env_.rotation);
        p.envRotY = f3(env_.rotation + 3);
        p.envRotZ = f3(env_.rotation + 6);
        p.envMarginalCdf = env_.marginalCdf.as<const float>();
        p.envMarginalPdf = env_.marginalPdf.as<const float>();
        p.envConditionalCdf = env_.conditionalCdf.as<const float>();
        p.envConditionalPdf = env_.conditionalPdf.as<const float>();
    }
    p.envLightIndex = numDeviceLights_ > 0 ? envLightIndex_ : -1;
    p.lights = lightBuffer_.as<const Light>();
    p.numLights = numDeviceLights_;
    p.triangleLights = triangleBuffer_.as<const TriangleLight>();
    p.numTriangleLights = unsigned(hostTriangles_.size());
    p.lightCdf = cdfBuffer_.as<const float>();
    p.lightPickPdf = pickPdfBuffer_.as<const float>();
    p.lightWeightTotal = lightWeightTotal_;
    p.lightDistribution = settings_.light_selection == 1 && !(portsOff_ & PORT_SELECTION);
    p.triangleAreaPdf = triangleAreaPdf_;
    p.tables = tables_.as<float>();
    return p;
}

void Renderer::launchAux(unsigned int pass)
{
    LaunchParams p = launchParams();
    p.auxPass = pass;
    uploadParams(p);
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_,
                            accumWidth_, accumHeight_, 1));
}

void Renderer::renderSamples(uint32_t width, uint32_t height, uint32_t first, uint32_t count, float* outRgba)
{
    if (width == 0 || height == 0)
        throw std::runtime_error("render: empty image");
    if (first > 0 && (width != accumWidth_ || height != accumHeight_ || first != accumSamples_))
        throw std::runtime_error("renderSamples: continuing needs the same size and first = samples so far");

    const size_t pixels = size_t(width) * height;
    if (first == 0) {
        prepareAccumulation(width, height);
        pointDepthReady_ = !points_.empty();
        if (pointDepthReady_) {  // nearest first hit per pixel, for the point splats' depth test
            depthMin_.reserve(pixels * sizeof(unsigned int));
            CUDA_CHECK(cudaMemsetAsync(depthMin_.as<void>(), 0x7f, pixels * sizeof(unsigned int), stream_));
        }
        pointShadeValid_ = pointSplatValid_ = false;
    }

    LaunchParams p = launchParams();
    if (pointDepthReady_)
        p.depthMin = depthMin_.as<unsigned int>();
    if (!motion_.empty()) {  // object motion blur: each pixel's sample time
        rayTimes_.reserve(pixels * sizeof(float));
        p.rayTimes = rayTimes_.as<float>();
        p.numRayTimes = uint32_t(pixels);
    }
    bakeLensTables(p, false);
    specialize(p);
    const bool adaptive = p.adaptive != 0;
    constexpr uint32_t kStep = 16;  // samples between convergence tests, as in Cycles
    const uint32_t minSamples = std::max<uint32_t>(settings_.adaptive_min_samples, kStep);
    const uint32_t end = first + count;
    for (uint32_t s = first; s < end;) {
        // After a convergence test the active pixels are listed (see AUX_DILATE).
        p.useActiveList = adaptive && activePixels_ < pixels;
        const uint32_t launched = p.useActiveList ? activePixels_ : uint32_t(pixels);
        // About 2^21 paths per launch: one sample at full HD, several once adaptive
        // sampling has stopped most pixels. Launches stay short (Windows TDR limit).
        // settings_.launch_samples, when set, fixes the size (final renders: one sample a launch).
        const uint32_t byPaths = std::max<uint32_t>(1, (1u << 21) / std::max(launched, 1u));
        uint32_t k = std::min<uint32_t>({settings_.launch_samples ? settings_.launch_samples : byPaths, 64, end - s});
        if (adaptive) {
            // Convergence tests fall on multiples of kStep (a multiple of 4): each aligned
            // block of 4 puts 2 samples in the half buffer, so it holds exactly half of
            // every pixel's samples. Launches end on those boundaries.
            k = s % kStep ? std::min(k, kStep - s % kStep) : std::max(k - k % kStep, std::min(kStep, end - s));
        }
        p.sampleIndex = s;
        p.samplesPerLaunch = k;
        uploadParams(p);
        if (launched > 0) {
            if (p.useActiveList)
                OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &sbt_,
                                        launched, 1, 1));
            else
                OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &sbt_,
                                        width, height, 1));
        }
        s += k;
        accumSamples_ = s;
        if (adaptive && accumSamples_ >= minSamples && accumSamples_ % kStep == 0 && launched > 0) {
            CUDA_CHECK(cudaMemsetAsync(activeCount_.as<void>(), 0, sizeof(unsigned int), stream_));
            launchAux(AUX_CHECK);
            launchAux(AUX_DILATE);
            CUDA_CHECK(cudaMemcpyAsync(&activePixels_, activeCount_.as<void>(), sizeof(unsigned int),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    resolved_ = false;
    denoisedValid_ = false;
    if (outRgba)
        getPass(TLX_PASS_COMBINED, outRgba);
}

void Renderer::prepareAccumulation(uint32_t width, uint32_t height)
{
    const size_t pixels = size_t(width) * height;
    for (DeviceBuffer* b : {&accum_, &accumHalf_, &accumAlbedo_, &accumNormal_, &accumPassNormal_,
                            &outColor_, &outAlbedo_, &outNormal_, &outPassNormal_})
        b->reserve(pixels * sizeof(float4));
    pixelSamples_.reserve(pixels * sizeof(unsigned int));
    nprId_.reserve(pixels * sizeof(unsigned int));
    converged_.reserve(pixels);
    convergedTmp_.reserve(pixels);
    activeCount_.reserve(sizeof(unsigned int));
    activeList_.reserve(pixels * sizeof(unsigned int));
    for (DeviceBuffer* b : {&accum_, &accumHalf_, &accumAlbedo_, &accumNormal_, &accumPassNormal_})
        CUDA_CHECK(cudaMemsetAsync(b->as<void>(), 0, pixels * sizeof(float4), stream_));
    CUDA_CHECK(cudaMemsetAsync(pixelSamples_.as<void>(), 0, pixels * sizeof(unsigned int), stream_));
    CUDA_CHECK(cudaMemsetAsync(converged_.as<void>(), 0, pixels, stream_));
    accumWidth_ = width;
    accumHeight_ = height;
    accumSamples_ = 0;
    activePixels_ = uint32_t(pixels);
}

// --- Real-time mode ----------------------------------------------------------------------

void Renderer::renderFrame(uint32_t width, uint32_t height, const TlxRealtime& rt, float* outRgba)
{
    if (width == 0 || height == 0)
        throw std::runtime_error("renderFrame: empty image");
    if (!events_[0][0]) {
        for (auto& set : events_)
            for (cudaEvent_t& e : set)
                CUDA_CHECK(cudaEventCreate(&e));
        for (cudaEvent_t& e : copyDone_)
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CUDA_CHECK(cudaStreamCreate(&copyStream_));
        if (!paramStage_)
            CUDA_CHECK(cudaMallocHost(&paramStage_, kParamSlots * sizeof(LaunchParams)));
    }
    const int slot = pinnedSlot_;
    cudaEvent_t* ev = events_[slot];
    const auto t0 = std::chrono::steady_clock::now();
    // Still view: nothing changed since the last frame (camera, view size, scene) and a
    // history is kept. The history then averages without limit, and after kStillFullRes frames Upscale 2x
    // renders at full size, so edges converge instead of being reconstructed.
    const bool outResized = width != rtOutWidth_ || height != rtOutHeight_;
    const bool still = rtHistory_ && !rt.reset && !outResized && !sceneDirty_ && rt.history_frames > 1
                       && !(rt.restir_flags & TLX_REALTIME_NO_STILL)
                       && std::memcmp(&camera_, &prevCamera_, sizeof(TlxCamera)) == 0;
    stillFrames_ = still ? stillFrames_ + 1 : 0;
    rtOutWidth_ = width;
    rtOutHeight_ = height;
    constexpr uint32_t kStillFullRes = 8;
    // After kStillUnbiased still frames the average continues without the radiance cache
    // and ReSTIR (both biased), kStillSamples paths per pixel per frame. The biased frames
    // before it fade out of the average as it grows.
    constexpr uint32_t kStillUnbiased = 32, kStillSamples = 4;
    const bool unbiased = stillFrames_ >= kStillUnbiased;
    if (!unbiased)
        stillSamples_ = 0;
    // Upscaling renders at half size; the denoiser output is cropped to width x height.
    const bool upscale = rt.denoise == TLX_REALTIME_DENOISE_UPSCALE && stillFrames_ < kStillFullRes;
    const uint32_t outWidth = width, outHeight = height;
    if (upscale) {
        width = (width + 1) / 2;
        height = (height + 1) / 2;
    }
    const size_t pixels = size_t(width) * height;
    const bool resized = width != rtWidth_ || height != rtHeight_ || upscale != rtUpscale_;
    // A still view at full size that starts moving at half size keeps its history (AUX_HALVE).
    const bool halve = resized && upscale && !rtUpscale_ && rtHistory_ && !rt.reset && !outResized
                       && rtWidth_ == 2 * width && rtHeight_ == 2 * height;
    rtUpscale_ = upscale;
    if (resized) {
        for (DeviceBuffer& b : reservoirs_)
            b.reserve(pixels * sizeof(Reservoir));
        for (int i = 0; i < 2; ++i) {
            gbuffer_[i].reserve(pixels * sizeof(float4));
            gnormal_[i].reserve(pixels * sizeof(float4));
        }
        flow_.reserve(pixels * sizeof(float2));
        for (DeviceBuffer& b : history_)
            b.reserve(pixels * sizeof(float4));
        rtWidth_ = width;
        rtHeight_ = height;
    }
    if (!cacheKeys_.as<void>()) {
        cacheKeys_.reserve(CACHE_SIZE * sizeof(unsigned long long));
        cacheAccum_.reserve(CACHE_SIZE * sizeof(float4));
        cacheValue_.reserve(CACHE_SIZE * sizeof(float4));
    }
    const bool reset = (resized && !halve) || rt.reset || !rtHistory_;
    // The radiance cache does not depend on the render size: a switch to or from full size
    // in a still view keeps it, so the image does not change brightness.
    if (rt.reset || outResized || !rtHistory_) {
        CUDA_CHECK(cudaMemsetAsync(cacheKeys_.as<void>(), 0, CACHE_SIZE * sizeof(unsigned long long), stream_));
        CUDA_CHECK(cudaMemsetAsync(cacheAccum_.as<void>(), 0, CACHE_SIZE * sizeof(float4), stream_));
        CUDA_CHECK(cudaMemsetAsync(cacheValue_.as<void>(), 0, CACHE_SIZE * sizeof(float4), stream_));
    }
    if (reset)
        rtHistory_ = false;
    prepareAccumulation(width, height);

    const bool rebuild = sceneDirty_;
    LaunchParams p = launchParams();  // builds or refits the trees
    if (halve) {
        // The last frame's buffers (full size) down into this frame's, which then become
        // the previous frame's.
        p.width = width;
        p.height = height;
        p.prevHistory = history_[1 - gCur_].as<float4>();
        p.prevGbuffer = gbuffer_[1 - gCur_].as<float4>();
        p.prevGnormal = gnormal_[1 - gCur_].as<float4>();
        p.history = history_[gCur_].as<float4>();
        p.gbuffer = gbuffer_[gCur_].as<float4>();
        p.gnormal = gnormal_[gCur_].as<float4>();
        p.auxPass = AUX_HALVE;
        uploadParamsAsync(p);
        OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, width, height, 1));
        gCur_ = 1 - gCur_;
    }
    // OSL camera: bake the lens when it or its framing changed (and start a new history:
    // the previous frame's film positions belong to the old lens). A lens that folds cannot
    // be reprojected; a moving camera then starts each frame's history afresh.
    const bool oslCam = p.camOrtho == TLX_CAMERA_OSL;
    frameStats_.lens_bake_ms = 0.0f;
    if (oslCam && bakeLens(p)) {
        rtHistory_ = false;
        stillFrames_ = 0;
    }
    const bool cameraMoved = std::memcmp(&camera_, &prevCamera_, sizeof(TlxCamera)) != 0;
    const bool lensFallback = oslCam && !lensInvertible_ && cameraMoved && !(rt.restir_flags & TLX_REALTIME_NO_LENS);
    frameStats_.lens_reprojection = oslCam ? (lensInvertible_ ? 1 : 0) : -1;
    frameStats_.lens_folded = oslCam ? lensFolded_ : 0.0f;
    frameStats_.lens_noisy = oslCam && lensNoisy_ ? 1 : 0;
    p.lensDir = lensDir_.as<float4>();
    p.lensOrigin = lensOrigin_.as<float4>();
    p.lensInverse = lensInverse_.as<float2>();
    p.lensRes = kLensRes;
    p.lensInvRes = kLensInvRes;
    bakeLensTables(p, true);
    if (p.lensBaked)
        p.lensBaked = 2;  // real time: green's chief ray, no per-channel rays
    p.backgroundHistory = oslCam && lensNoisy_ ? 1 : 0;
    p.lensValid = oslCam && lensInvertible_ && prevCamera_.ortho == TLX_CAMERA_OSL
                  && !(rt.restir_flags & TLX_REALTIME_NO_LENS) ? 1 : 0;
    frameStats_.ias_refit = rebuild && lastIasRefit_ ? 1 : 0;
    frameStats_.gas_refits = gasRefits_;  // counted by updateMesh since the last frame
    gasRefits_ = 0;
    const auto t1 = std::chrono::steady_clock::now();

    p.realtime = 1;
    p.adaptive = 0;
    p.useActiveList = 0;
    p.frame = rt.frame;
    p.sampleIndex = rt.frame;
    p.samplesPerLaunch = 1;
    // An unbiased still view uses neither ReSTIR nor the radiance cache, but keeps both
    // learning (warmOnly): cold, they would show as a brightness step when the view moves.
    p.restir = rt.restir;
    p.warmOnly = unbiased ? 1 : 0;
    p.restirCandidates = rt.restir_candidates;
    p.restirSpatial = rt.restir_spatial;
    p.restirTemporal = halve ? 0 : rt.restir_temporal;  // reservoirs are still at the old size
    p.restirVisibility = (rt.restir_flags & TLX_RESTIR_VISIBILITY_REUSE) != 0;
    // History for the next frame: the spatially merged reservoirs, or those before the
    // spatial pass (less reuse, less of the bias naive merge weights bring).
    const bool spatialHistory = (rt.restir_flags & TLX_RESTIR_SPATIAL_HISTORY) != 0;
    p.reservoirs = reservoirs_[spatialHistory ? 0 : resOut_].as<Reservoir>();
    p.outReservoirs = reservoirs_[spatialHistory ? resOut_ : 0].as<Reservoir>();
    p.prevReservoirs = reservoirs_[resPrev_].as<Reservoir>();
    p.gbuffer = gbuffer_[gCur_].as<float4>();
    p.gnormal = gnormal_[gCur_].as<float4>();
    p.prevGbuffer = gbuffer_[1 - gCur_].as<float4>();
    p.prevGnormal = gnormal_[1 - gCur_].as<float4>();
    p.flow = flow_.as<float2>();
    p.history = history_[gCur_].as<float4>();
    p.prevHistory = history_[1 - gCur_].as<float4>();
    p.historyFrames = rt.history_frames;
    p.historyStill = stillFrames_ > 0 && !resized ? 1 : 0;
    p.historyWeight = 1.0f;
    p.prevValid = rtHistory_ && !lensFallback ? 1 : 0;
    auto f3 = [](const float* v) { return make_float3(v[0], v[1], v[2]); };
    p.prevCamOrigin = f3(prevCamera_.origin);
    p.prevCamLowerLeft = f3(prevCamera_.lower_left);
    p.prevCamRight = f3(prevCamera_.right);
    p.prevCamUp = f3(prevCamera_.up);
    p.prevCamForward = f3(prevCamera_.forward);
    p.prevCamOrtho = prevCamera_.ortho;
    p.cache = rt.radiance_cache;
    p.cacheKeys = cacheKeys_.as<unsigned long long>();
    p.cacheAccum = cacheAccum_.as<float4>();
    p.cacheValue = cacheValue_.as<float4>();
    p.cacheCellScale = rt.cache_cell_scale > 0.0f ? rt.cache_cell_scale : 0.01f;
    if (rt.max_bounces)
        p.maxBounces = rt.max_bounces;
    specialize(p);
    frameStats_.pipeline_bound = pipelineBound_;
    uploadParamsAsync(p);

    CUDA_CHECK(cudaEventRecord(ev[0], stream_));
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &restirSbt_, width, height, 1));
    CUDA_CHECK(cudaEventRecord(ev[1], stream_));
    if (unbiased) {
        // Sample indices above the frame numbers' range, so no path repeats a frame's.
        // One launch per sample: a launch of several samples per pixel was 25-33 % slower
        // here (2080 Ti).
        p.samplesPerLaunch = 1;
        p.historyWeight = float(kStillSamples);
        for (uint32_t i = 0; i < kStillSamples; ++i) {
            p.sampleIndex = (1u << 24) + stillSamples_ + i;
            uploadParamsAsync(p);
            OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &sbt_, width, height, 1));
        }
        stillSamples_ += kStillSamples;
    } else {
        OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &sbt_, width, height, 1));
    }
    frameStats_.still_samples = unbiased ? stillSamples_ : 0u;
    CUDA_CHECK(cudaEventRecord(ev[2], stream_));
    if (p.cache) {
        p.auxPass = AUX_CACHE;
        uploadParamsAsync(p);
        OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, CACHE_SIZE, 1, 1));
    }
    CUDA_CHECK(cudaEventRecord(ev[3], stream_));
    // A pipelined copy of the previous frame may still be reading outColor_.
    if (pinnedPending_[1 - slot])
        CUDA_CHECK(cudaStreamWaitEvent(stream_, copyDone_[1 - slot], 0));
    accumSamples_ = 1;
    denoisedValid_ = false;
    p.auxPass = AUX_RESOLVE;
    uploadParamsAsync(p);
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, width, height, 1));
    resolved_ = true;
    if (rt.history_frames > 1) {
        frameColor_.reserve(pixels * sizeof(float4));
        CUDA_CHECK(cudaMemcpyAsync(frameColor_.as<void>(), outColor_.as<void>(), pixels * sizeof(float4),
                                   cudaMemcpyDeviceToDevice, stream_));
        p.frameColor = frameColor_.as<float4>();
        p.auxPass = AUX_HISTORY;
        uploadParamsAsync(p);
        OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, width, height, 1));
    }
    if (rt.denoise) {
        denoiseTemporal(rtHistory_ && !lensFallback, upscale);
        if (!upscale && rt.history_frames > 1) {
            p.auxPass = AUX_FADE;
            p.fadeOut = tdOut_[1 - tdGuideCur_].as<float4>();
            // In samples. Tuned on scripts/realtime_still_test.py: an earlier hand-over shows
            // the raw average while it is still noisier than the denoised one.
            p.fadeStart = 1024.0f;
            p.fadeHalf = 16384.0f;
            uploadParamsAsync(p);
            OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, width, height, 1));
        }
    }
    // Glare on the final (denoised) frame, into glareImage_, which the previous frame's
    // pipelined copy may still be reading.
    const bool glared = settings_.glare_strength > 0.0f;
    if (glared) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_, copyDone_[1 - slot], 0));
        const DeviceBuffer& img = rt.denoise ? tdOut_[1 - tdGuideCur_] : outColor_;
        withGlare(img, outWidth, outHeight, rt.denoise ? size_t(tdWidth_) * (upscale ? 2 : 1) : width);
    }
    CUDA_CHECK(cudaEventRecord(ev[4], stream_));

    const bool pipelined = !outRgba && rt.readback == 2;
    const size_t outBytes = size_t(outWidth) * outHeight * sizeof(float4);
    framePixels_ = nullptr;
    if (!outRgba && rt.readback) {
        if (pinnedBytes_ < outBytes) {
            CUDA_CHECK(cudaStreamSynchronize(copyStream_));
            for (float*& buffer : pinned_) {
                if (buffer) CUDA_CHECK(cudaFreeHost(buffer));
                buffer = nullptr;
                CUDA_CHECK(cudaMallocHost(&buffer, outBytes));
            }
            pinnedBytes_ = outBytes;
            pinnedPending_[0] = pinnedPending_[1] = false;
            pinnedHasFrame_[0] = pinnedHasFrame_[1] = false;
        }
        outRgba = pinned_[slot];
    }
    if (outRgba) {
        // The denoiser output is (2x) the render size and may be wider than the frame.
        const DeviceBuffer& src = glared ? glareImage_ : rt.denoise ? tdOut_[1 - tdGuideCur_] : outColor_;
        const size_t srcPitch = glared ? outWidth * sizeof(float4)
                                       : size_t(rt.denoise ? tdWidth_ * (upscale ? 2 : 1) : width) * sizeof(float4);
        const cudaStream_t s = pipelined ? copyStream_ : stream_;
        if (pipelined)
            CUDA_CHECK(cudaStreamWaitEvent(copyStream_, ev[4], 0));
        CUDA_CHECK(cudaMemcpy2DAsync(outRgba, outWidth * sizeof(float4), src.as<void>(), srcPitch,
                                     outWidth * sizeof(float4), outHeight, cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaEventRecord(ev[5], s));
        if (pipelined)
            CUDA_CHECK(cudaEventRecord(copyDone_[slot], copyStream_));
    } else {
        CUDA_CHECK(cudaEventRecord(ev[5], stream_));
    }
    pinnedBuildMs_[slot] = std::chrono::duration<float, std::milli>(t1 - t0).count();
    // Under WDDM the driver batches submissions until something queries the stream; without
    // this the GPU would idle while the host works on the previous frame.
    cudaStreamQuery(stream_);
    if (pipelined)
        cudaStreamQuery(copyStream_);
    frameStats_.enqueue_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // The frame whose timings are reported: this one, or with a pipelined readback the
    // previous one if it has the requested size (its copy has had a frame's time to finish).
    int shown = slot;
    if (pipelined) {
        pinnedSize_[slot][0] = outWidth;
        pinnedSize_[slot][1] = outHeight;
        pinnedPending_[slot] = true;
        pinnedHasFrame_[slot] = true;
        const int prev = 1 - slot;
        if (pinnedHasFrame_[prev] && pinnedSize_[prev][0] == outWidth && pinnedSize_[prev][1] == outHeight)
            shown = prev;
        CUDA_CHECK(cudaEventSynchronize(copyDone_[shown]));
        pinnedPending_[shown] = false;
        framePixels_ = pinned_[shown];
        pinnedSlot_ = 1 - slot;
    } else {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (pinnedPending_[1 - slot]) {
            CUDA_CHECK(cudaStreamSynchronize(copyStream_));
            pinnedPending_[1 - slot] = false;
        }
        pinnedHasFrame_[0] = pinnedHasFrame_[1] = false;
        if (outRgba == pinned_[slot])
            framePixels_ = pinned_[slot];
    }

    float ms[5];
    for (int i = 0; i < 5; ++i)
        CUDA_CHECK(cudaEventElapsedTime(&ms[i], events_[shown][i], events_[shown][i + 1]));
    frameStats_.build_ms = pinnedBuildMs_[shown];
    frameStats_.restir_ms = ms[0];
    frameStats_.path_ms = ms[1];
    frameStats_.cache_ms = ms[2];
    frameStats_.denoise_ms = ms[3];
    frameStats_.total_ms = pipelined ? pinnedBuildMs_[shown] + ms[0] + ms[1] + ms[2] + ms[3] + ms[4]
        : std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // This frame becomes the history of the next.
    prevCamera_ = camera_;
    gCur_ = 1 - gCur_;
    std::swap(resOut_, resPrev_);
    rtHistory_ = true;
}

// Bakes the OSL camera's lens for reprojection if the shader, raster, sensor, aperture or
// focus changed since the last bake; returns whether it baked. The fold test runs on the
// host: across film cells kFoldStride vertices wide the orientation of the mapped directions
// must not flip, skipping steps far longer than the median (seams, as between cubemap
// faces). Cells wider than one vertex step keep the bake's sampling noise (blenser lenses
// shift their lens samples per pixel) from flipping cells of a smooth lens.
// Baked lens mode (milestone 9.1): per film vertex and colour channel the chief ray and
// vignetting, and per vertex the entrance pupil's radius and the focus distance, from 16 x 16
// lens samples; primary rays then come from these tables instead of the shader. Smoothed
// over 5 x 5 vertices like the reprojection bake (blenser lenses jitter their samples):
// mean for rays and vignetting, median for pupil and focus.
void Renderer::bakeLensTables(LaunchParams& p, bool realtime)
{
    p.lensBaked = 0;
    if (p.camOrtho != TLX_CAMERA_OSL || !(settings_.lens_baked == 1 || (settings_.lens_baked == 2 && realtime)))
        return;
    LensKey key = {};
    key.shader = lensShaderGen_;
    std::memcpy(key.raster, &p.oslRaster, sizeof(key.raster));
    key.sensor[0] = p.oslSensorSize.x;
    key.sensor[1] = p.oslSensorSize.y;
    key.aperture[0] = p.oslApertureSize;
    key.aperture[1] = p.oslApertureRatio;
    key.focal = p.oslFocalDistance;
    const size_t n = size_t(kLensRes) * kLensRes;
    if (std::memcmp(&key, &lensBKey_, sizeof(key)) != 0) {
        lensBKey_ = key;
        lensBDir_.reserve(3 * n * sizeof(float4));
        lensBOrg_.reserve(3 * n * sizeof(float4));
        lensBPupil_.reserve(n * sizeof(float2));
        LaunchParams b = p;
        b.lensBDir = lensBDir_.as<float4>();
        b.lensBOrg = lensBOrg_.as<float4>();
        b.lensBPupil = lensBPupil_.as<float2>();
        b.lensRes = kLensRes;
        b.auxPass = AUX_LENS_BAKE_FULL;
        uploadParamsAsync(b);
        OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, kLensRes,
                                kLensRes, 1));
        std::vector<float4> dir(3 * n), org(3 * n), sd(3 * n), so(3 * n);
        std::vector<float2> pupil(n), sp(n);
        CUDA_CHECK(cudaMemcpyAsync(dir.data(), lensBDir_.as<void>(), 3 * n * sizeof(float4), cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaMemcpyAsync(org.data(), lensBOrg_.as<void>(), 3 * n * sizeof(float4), cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaMemcpyAsync(pupil.data(), lensBPupil_.as<void>(), n * sizeof(float2), cudaMemcpyDeviceToHost,
                                   stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        sp = pupil;
        for (int c = 0; c < 3; ++c)
            for (int j = 0; j < kLensRes; ++j)
                for (int i = 0; i < kLensRes; ++i) {
                    const size_t at = c * n + size_t(j) * kLensRes + i;
                    sd[at] = dir[at];
                    so[at] = org[at];
                    if (dir[at].w <= 0.0f)
                        continue;
                    float4 d = {0, 0, 0, 1}, o = {0, 0, 0, 0};
                    float count = 0.0f;
                    float pr[25], pv[25];
                    int np = 0;
                    for (int y = std::max(j - 2, 0); y <= std::min(j + 2, kLensRes - 1); ++y)
                        for (int x = std::max(i - 2, 0); x <= std::min(i + 2, kLensRes - 1); ++x) {
                            const size_t k = c * n + size_t(y) * kLensRes + x;
                            const float4 e = dir[k];
                            const float dx = e.x - dir[at].x, dy = e.y - dir[at].y, dz = e.z - dir[at].z;
                            const float reach = 0.05f * float(std::max(std::abs(x - i), std::abs(y - j)));
                            if (e.w <= 0.0f || dx * dx + dy * dy + dz * dz > reach * reach)
                                continue;
                            d.x += e.x; d.y += e.y; d.z += e.z;
                            o.x += org[k].x; o.y += org[k].y; o.z += org[k].z; o.w += org[k].w;
                            pr[np] = pupil[k - c * n].x;
                            pv[np++] = pupil[k - c * n].y;
                            count += 1.0f;
                        }
                    const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
                    sd[at] = make_float4(d.x / len, d.y / len, d.z / len, 1.0f);
                    so[at] = make_float4(o.x / count, o.y / count, o.z / count, o.w / count);
                    if (c == 1) {
                        // Median: where the lens starts to vignette, single vertices get
                        // outlier pupils and foci that would scatter rays.
                        std::nth_element(pr, pr + np / 2, pr + np);
                        std::nth_element(pv, pv + np / 2, pv + np);
                        sp[at - n] = make_float2(pr[np / 2], pv[np / 2]);
                    }
                }
        // Vignetting changes slowly over the film; a vertex's samples each have their own random
        // wavelength and leave it 1 % of mottling after the 5 x 5 above. Two box passes each way,
        // narrowing at the film's edge: one-sided, they would brighten the falloff into the corners.
        std::vector<float> vig(n);
        for (int c = 0; c < 3; ++c)
            for (int pass = 0; pass < 4; ++pass) {
                const bool across = pass & 1;
                for (int j = 0; j < kLensRes; ++j)
                    for (int i = 0; i < kLensRes; ++i) {
                        const size_t at = c * n + size_t(j) * kLensRes + i;
                        float sum = 0.0f, count = 0.0f;
                        const int along = across ? j : i, reach = std::min({6, along, kLensRes - 1 - along});
                        for (int r = -reach; r <= reach; ++r) {
                            const size_t k = at + std::ptrdiff_t(r) * (across ? kLensRes : 1);
                            if (sd[k].w > 0.0f) {
                                sum += so[k].w;
                                count += 1.0f;
                            }
                        }
                        vig[at - c * n] = sd[at].w > 0.0f ? sum / count : so[at].w;
                    }
                for (size_t k = 0; k < n; ++k)
                    so[c * n + k].w = vig[k];
            }
        CUDA_CHECK(cudaMemcpyAsync(lensBDir_.as<void>(), sd.data(), 3 * n * sizeof(float4), cudaMemcpyHostToDevice,
                                   stream_));
        CUDA_CHECK(cudaMemcpyAsync(lensBOrg_.as<void>(), so.data(), 3 * n * sizeof(float4), cudaMemcpyHostToDevice,
                                   stream_));
        CUDA_CHECK(cudaMemcpyAsync(lensBPupil_.as<void>(), sp.data(), n * sizeof(float2), cudaMemcpyHostToDevice,
                                   stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        lensBShape_.reserve(size_t(kLensShapeRes) * kLensShapeRes * (kLensShapeAngles + 1) * sizeof(float));
        b.lensBShape = lensBShape_.as<float>();
        b.auxPass = AUX_LENS_BAKE_SHAPE;
        uploadParamsAsync(b);
        OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, kLensShapeRes,
                                kLensShapeRes, 1));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    p.lensBaked = 1;
    p.lensBDir = lensBDir_.as<float4>();
    p.lensBOrg = lensBOrg_.as<float4>();
    p.lensBPupil = lensBPupil_.as<float2>();
    p.lensBShape = lensBShape_.as<float>();
    p.lensRes = kLensRes;
}

bool Renderer::bakeLens(const LaunchParams& base)
{
    LensKey key = {};
    key.shader = lensShaderGen_;
    std::memcpy(key.raster, &base.oslRaster, sizeof(key.raster));
    key.sensor[0] = base.oslSensorSize.x;
    key.sensor[1] = base.oslSensorSize.y;
    key.aperture[0] = base.oslApertureSize;
    key.aperture[1] = base.oslApertureRatio;
    key.focal = base.oslFocalDistance;
    if (std::memcmp(&key, &lensKey_, sizeof(key)) == 0)
        return false;
    lensKey_ = key;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = size_t(kLensRes) * kLensRes, m = size_t(kLensInvRes) * kLensInvRes;
    lensDir_.reserve(n * sizeof(float4));
    lensOrigin_.reserve(n * sizeof(float4));
    lensInverse_.reserve(m * sizeof(float2));
    CUDA_CHECK(cudaMemsetAsync(lensInverse_.as<void>(), 0xff, m * sizeof(float2), stream_));  // NaN
    LaunchParams p = base;
    p.lensDir = lensDir_.as<float4>();
    p.lensOrigin = lensOrigin_.as<float4>();
    p.lensInverse = lensInverse_.as<float2>();
    p.lensRes = kLensRes;
    p.lensInvRes = kLensInvRes;
    p.auxPass = AUX_LENS_BAKE;
    uploadParamsAsync(p);
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, kLensRes, kLensRes, 1));
    std::vector<float4> raw(n), rawOrigin(n), dir(n), origin(n);
    CUDA_CHECK(cudaMemcpyAsync(raw.data(), lensDir_.as<void>(), n * sizeof(float4), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(rawOrigin.data(), lensOrigin_.as<void>(), n * sizeof(float4), cudaMemcpyDeviceToHost,
                               stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    double spread = 0.0;
    size_t valid = 0;
    for (size_t i = 0; i < n; ++i)
        if (raw[i].w > 0.0f) {
            spread += rawOrigin[i].w;
            ++valid;
        }
    // Mean relative spread of the throughput over a vertex's lens samples: 0 for pinhole
    // and thin-lens cameras, large where samples die at the stop or carry one wavelength.
    lensNoisy_ = valid && spread / valid > 0.05;
    // Smooth over 5 x 5 vertices. Lens shaders that shift their lens samples per pixel
    // (blenser) leave aperture noise in each chief ray, enough to make the Newton steps
    // wander; a lens map is smooth at this scale. Neighbours more than 0.05 rad per vertex
    // away are another branch (a cubemap seam) and are left out.
    for (int j = 0; j < kLensRes; ++j)
        for (int i = 0; i < kLensRes; ++i) {
            const size_t c = size_t(j) * kLensRes + i;
            dir[c] = raw[c];
            origin[c] = rawOrigin[c];
            if (raw[c].w <= 0.0f)
                continue;
            float4 d = {0.0f, 0.0f, 0.0f, 1.0f}, o = {0.0f, 0.0f, 0.0f, 0.0f};
            float count = 0.0f;
            for (int y = std::max(j - 2, 0); y <= std::min(j + 2, kLensRes - 1); ++y)
                for (int x = std::max(i - 2, 0); x <= std::min(i + 2, kLensRes - 1); ++x) {
                    const float4 q = raw[size_t(y) * kLensRes + x];
                    const float dx = q.x - raw[c].x, dy = q.y - raw[c].y, dz = q.z - raw[c].z;
                    const float reach = 0.05f * float(std::max(std::abs(x - i), std::abs(y - j)));
                    if (q.w <= 0.0f || dx * dx + dy * dy + dz * dz > reach * reach)
                        continue;
                    const float4 r = rawOrigin[size_t(y) * kLensRes + x];
                    d.x += q.x; d.y += q.y; d.z += q.z;
                    o.x += r.x; o.y += r.y; o.z += r.z;
                    count += 1.0f;
                }
            const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            dir[c] = make_float4(d.x / len, d.y / len, d.z / len, 1.0f);
            origin[c] = make_float4(o.x / count, o.y / count, o.z / count, 0.0f);
        }
    CUDA_CHECK(cudaMemcpyAsync(lensDir_.as<void>(), dir.data(), n * sizeof(float4), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(lensOrigin_.as<void>(), origin.data(), n * sizeof(float4), cudaMemcpyHostToDevice,
                               stream_));
    p.auxPass = AUX_LENS_INVERT;
    uploadParamsAsync(p);
    OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, kLensRes, kLensRes, 1));
    // The host vectors must outlive the uploads.
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto at = [&](int i, int j) { return dir[size_t(j) * kLensRes + i]; };
    auto sub = [](float4 a, float4 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); };
    auto dot = [](float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    auto length = [&](float3 a) { return std::sqrt(dot(a, a)); };
    auto cross = [](float3 a, float3 b) {
        return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
    };
    constexpr int S = 4;  // kFoldStride
    std::vector<float> steps;
    steps.reserve(n);
    for (int j = 0; j + S < kLensRes; j += S)
        for (int i = 0; i + S < kLensRes; i += S)
            if (at(i, j).w > 0.0f && at(i + S, j).w > 0.0f)
                steps.push_back(length(sub(at(i + S, j), at(i, j))));
    size_t positive = 0, negative = 0;
    if (!steps.empty()) {
        std::nth_element(steps.begin(), steps.begin() + steps.size() / 2, steps.end());
        const float limit = 8.0f * steps[steps.size() / 2];
        for (int j = 0; j + S < kLensRes; j += S)
            for (int i = 0; i + S < kLensRes; i += S) {
                const float4 c = at(i, j), r = at(i + S, j), u = at(i, j + S);
                if (c.w <= 0.0f || r.w <= 0.0f || u.w <= 0.0f)
                    continue;
                const float3 a = sub(r, c), b = sub(u, c);
                if (length(a) > limit || length(b) > limit)
                    continue;
                const float s = dot(cross(a, b), make_float3(c.x, c.y, c.z));
                if (s > 0.0f)
                    ++positive;
                else if (s < 0.0f)
                    ++negative;
            }
    }
    const size_t cells = positive + negative;
    lensFolded_ = cells ? float(std::min(positive, negative)) / float(cells) : 1.0f;
    // A smooth lens flips no cell; a few in a million come from float noise at the poles.
    lensInvertible_ = cells > 0 && lensFolded_ < 1e-3f;
    frameStats_.lens_bake_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// Launch parameters through the stream from page-locked staging: a plain cudaMemcpy would
// wait for all work in flight, the previous frame's included, and stall the host.
void Renderer::specialize(const LaunchParams& p)
{
    if (!specializeOn_)
        return;
    uint32_t bound = zeroFields(p) & ~unbindable_;
    // Real time leaves its own switches (realtime, restir, cache; kBindable 2-4) unbound:
    // toggling ReSTIR or the cache in the viewport then needs no recompile (43-63 s cold).
    if (p.realtime)
        bound &= ~0x1cu;
    ensurePipeline(pipelineMotion_, pipelineCurves_, bound, p.realtime != 0 || !compileWait_);
}

void Renderer::checkBound(const LaunchParams& p)
{
    const uint32_t wrong = pipelineBound_ & ~zeroFields(p);
    if (wrong) {  // the generic module at once; specialize leaves these parameters out from now on
        unbindable_ |= wrong;
        installModule(genericModule_, 0);
        createSbt();
    }
}

void Renderer::uploadParams(const LaunchParams& p)
{
    checkBound(p);
    params_.upload(&p, sizeof(p));
}

void Renderer::uploadParamsAsync(const LaunchParams& p)
{
    checkBound(p);
    if (!paramStage_)  // a launch before the first render (bakeWorld)
        CUDA_CHECK(cudaMallocHost(&paramStage_, kParamSlots * sizeof(LaunchParams)));
    LaunchParams* slot = paramStage_ + paramStageNext_;
    paramStageNext_ = (paramStageNext_ + 1) % kParamSlots;
    *slot = p;
    params_.reserve(sizeof(LaunchParams));
    CUDA_CHECK(cudaMemcpyAsync(params_.as<void>(), slot, sizeof(LaunchParams), cudaMemcpyHostToDevice, stream_));
}

// OptiX temporal AOV denoiser on the resolved frame, guided by albedo, normal and the
// motion vectors; feeds back its previous output and internal guide layer. With upscale
// the output is twice the render size (TEMPORAL_UPSCALE2X).
void Renderer::denoiseTemporal(bool history, bool upscale)
{
    const uint32_t w = accumWidth_, h = accumHeight_;
    const uint32_t ow = upscale ? 2 * w : w, oh = upscale ? 2 * h : h;
    if (temporalDenoiser_ && upscale != tdUpscale_) {
        OPTIX_CHECK(optixDenoiserDestroy(temporalDenoiser_));
        temporalDenoiser_ = nullptr;
    }
    if (!temporalDenoiser_) {
        OptixDenoiserOptions options = {};
        options.guideAlbedo = 1;
        options.guideNormal = 1;
        options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
        OPTIX_CHECK(optixDenoiserCreate(context_, upscale ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X
                                                          : OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV,
                                        &options, &temporalDenoiser_));
        tdUpscale_ = upscale;
        tdWidth_ = tdHeight_ = 0;
    }
    if (w != tdWidth_ || h != tdHeight_) {
        OptixDenoiserSizes sizes = {};
        OPTIX_CHECK(optixDenoiserComputeMemoryResources(temporalDenoiser_, w, h, &sizes));
        tdStateSize_ = sizes.stateSizeInBytes;
        tdScratchSize_ = sizes.withoutOverlapScratchSizeInBytes;
        tdAverageScratch_ = sizes.computeAverageColorSizeInBytes;
        tdGuidePixel_ = sizes.internalGuideLayerPixelSizeInBytes;
        tdState_.reserve(tdStateSize_);
        tdScratch_.reserve(std::max(tdScratchSize_, tdAverageScratch_));
        for (DeviceBuffer& g : tdGuide_) {
            g.reserve(tdGuidePixel_ * ow * oh);
            CUDA_CHECK(cudaMemsetAsync(g.as<void>(), 0, tdGuidePixel_ * ow * oh, stream_));
        }
        for (DeviceBuffer& o : tdOut_) {
            o.reserve(size_t(ow) * oh * sizeof(float4));
            CUDA_CHECK(cudaMemsetAsync(o.as<void>(), 0, size_t(ow) * oh * sizeof(float4), stream_));
        }
        denoiserAverage_.reserve(3 * sizeof(float));
        OPTIX_CHECK(optixDenoiserSetup(temporalDenoiser_, stream_, w, h, tdState_.ptr(), tdStateSize_,
                                       tdScratch_.ptr(), tdScratchSize_));
        tdWidth_ = w;
        tdHeight_ = h;
        history = false;
    }
    auto image = [&](const DeviceBuffer& b, OptixPixelFormat format, size_t pixelBytes, bool output = false) {
        OptixImage2D img = {};
        img.data = b.ptr();
        img.width = output ? ow : w;
        img.height = output ? oh : h;
        img.pixelStrideInBytes = unsigned(pixelBytes);
        img.rowStrideInBytes = unsigned(img.width * pixelBytes);
        img.format = format;
        return img;
    };
    OptixDenoiserLayer layer = {};
    layer.input = image(outColor_, OPTIX_PIXEL_FORMAT_FLOAT4, sizeof(float4));
    layer.output = image(tdOut_[tdGuideCur_], OPTIX_PIXEL_FORMAT_FLOAT4, sizeof(float4), true);
    // Without history the previous output is not read, but must have the output's size.
    layer.previousOutput = image(tdOut_[1 - tdGuideCur_], OPTIX_PIXEL_FORMAT_FLOAT4, sizeof(float4), true);
    layer.type = OPTIX_DENOISER_AOV_TYPE_BEAUTY;
    OptixDenoiserGuideLayer guide = {};
    guide.albedo = image(outAlbedo_, OPTIX_PIXEL_FORMAT_FLOAT3, sizeof(float4));
    guide.normal = image(outNormal_, OPTIX_PIXEL_FORMAT_FLOAT3, sizeof(float4));
    guide.flow = image(flow_, OPTIX_PIXEL_FORMAT_FLOAT2, sizeof(float2));
    guide.previousOutputInternalGuideLayer = image(tdGuide_[1 - tdGuideCur_], OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER,
                                                   tdGuidePixel_, true);
    guide.outputInternalGuideLayer = image(tdGuide_[tdGuideCur_], OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER,
                                           tdGuidePixel_, true);

    OPTIX_CHECK(optixDenoiserComputeAverageColor(temporalDenoiser_, stream_, &layer.input, denoiserAverage_.ptr(),
                                                 tdScratch_.ptr(), tdAverageScratch_));
    OptixDenoiserParams params = {};
    params.hdrAverageColor = denoiserAverage_.ptr();
    params.temporalModeUsePreviousLayers = history ? 1 : 0;
    OPTIX_CHECK(optixDenoiserInvoke(temporalDenoiser_, stream_, &params, tdState_.ptr(), tdStateSize_, &guide,
                                    &layer, 1, 0, 0, tdScratch_.ptr(), tdScratchSize_));
    tdGuideCur_ = 1 - tdGuideCur_;  // this frame's output is now tdOut_[1 - tdGuideCur_]
}

void Renderer::resolve()
{
    if (resolved_)
        return;
    if (accumSamples_ == 0)
        throw std::runtime_error("no samples rendered yet");
    launchAux(AUX_RESOLVE);
    if (settings_.npr && (settings_.npr_erode > 0.0f || settings_.npr_spill > 0.0f)) {
        const size_t bytes = size_t(accumWidth_) * accumHeight_ * sizeof(float4);
        brushSrc_.reserve(bytes);
        CUDA_CHECK(cudaMemcpyAsync(brushSrc_.as<void>(), outColor_.as<void>(), bytes, cudaMemcpyDeviceToDevice, stream_));
        launchAux(AUX_BRUSH);
    }
    if (settings_.npr && settings_.npr_line_width > 0.0f)
        launchAux(AUX_OUTLINE);
    if (pointDepthReady_ && !points_.empty()) {
        // Point splats over the resolved image, before the denoiser (which reads outColor_
        // and the albedo guide). Shading and splats are computed once per render.
        const LaunchParams p = launchParams();
        if (p.camOrtho != TLX_CAMERA_OSL) {
            if (!pointShadeValid_)
                shadePoints();
            const PointCamera cam = pointCamera(p);
            if (!pointSplatValid_) {
                pointAccum_.reserve(size_t(accumWidth_) * accumHeight_ * sizeof(float4));
                points_.splat(cam, depthMin_.as<unsigned int>(), pointAccum_.as<float4>(), stream_);
                pointSplatValid_ = true;
            }
            points_.composite(cam, pointAccum_.as<float4>(), outColor_.as<float4>(), outAlbedo_.as<float4>(), stream_);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    resolved_ = true;
}

// --- Point splats (T-95) -------------------------------------------------------------------

void Renderer::setPoints(const char* path, const float* transform, float radius, const float* albedo, float opacity,
                         float g, uint32_t samples, const float* ambient, float aoDistance, uint32_t aoRays,
                         uint32_t aoSmooth)
{
    if (!path || !transform || !albedo)
        throw std::runtime_error("setPoints: path, transform and albedo are required");
    points_.load(path, transform, radius, albedo, opacity, g, samples);
    pointAmbient_ = ambient ? make_float3(ambient[0], ambient[1], ambient[2]) : make_float3(0.0f, 0.0f, 0.0f);
    pointAoDistance_ = std::max(aoDistance, 0.0f);
    pointAoRays_ = std::max(aoRays, 1u);
    pointAoSmooth_ = std::min(aoSmooth, 64u);
    pointShadeValid_ = pointSplatValid_ = false;
    resolved_ = false;
}

void Renderer::clearPoints()
{
    points_.clear();
    pointDepthReady_ = pointShadeValid_ = pointSplatValid_ = false;
    resolved_ = false;
}

PointCamera Renderer::pointCamera(const LaunchParams& p) const
{
    PointCamera c;
    c.origin = p.camOrigin;
    c.lowerLeft = p.camLowerLeft;
    c.right = p.camRight;
    c.up = p.camUp;
    c.forward = p.camForward;
    c.ortho = p.camOrtho == TLX_CAMERA_ORTHOGRAPHIC ? 1 : 0;
    c.lensRadius = p.camLensRadius;
    c.focalDistance = p.camFocalDistance;
    c.width = int(accumWidth_);
    c.height = int(accumHeight_);
    return c;
}

// The light of every group of sorted points, one AUX_POINT_SHADE launch per chunk.
void Renderer::shadePoints()
{
    const auto t0 = std::chrono::steady_clock::now();
    LaunchParams p = launchParams();
    p.auxPass = AUX_POINT_SHADE;
    p.ptsG = points_.g();
    p.ptsAlbedo = points_.albedo();
    p.ptsAoRays = pointAoRays_;
    p.ptsAoDistance = pointAoDistance_;
    p.ptsShade = points_.shade();
    p.ptsUnshadowed = points_.unshadowed();
    p.ptsVis = points_.prepareVisibility(stream_);
    for (uint32_t c = 0; c < points_.numChunks(); ++c) {
        p.ptsData = points_.chunkDevice(c, 0, stream_);
        p.ptsCount = points_.chunkCount(c);
        p.ptsIndexBase = c * Points::kChunk;
        p.ptsGroupBase = c * (Points::kChunk / kPointGroup);
        p.ptsMin = points_.chunkMin(c);
        p.ptsScale = points_.chunkScale(c);
        uploadParams(p);
        const unsigned int groups = (p.ptsCount + kPointGroup - 1) / kPointGroup;
        OPTIX_CHECK(optixLaunch(pipeline_, stream_, params_.ptr(), sizeof(LaunchParams), &auxSbt_, groups, 1, 1));
        CUDA_CHECK(cudaStreamSynchronize(stream_));  // the staging slot and params are reused
    }
    points_.finishShade(pointAmbient_, pointAoSmooth_, pointAoDistance_, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    points_.stats.shade_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pointShadeValid_ = true;
}

GlareParams Renderer::glareParams() const
{
    GlareParams g;
    g.strength = settings_.glare_strength;
    g.veil = settings_.glare_veil;
    g.threshold = settings_.glare_threshold;
    g.fstop = settings_.glare_fstop > 0.0f ? settings_.glare_fstop : 8.0f;
    g.pixelPitch = settings_.glare_pixel_pitch;
    g.blades = settings_.glare_blades;
    g.rotation = settings_.glare_rotation;
    g.ratio = settings_.glare_ratio > 0.0f ? settings_.glare_ratio : 1.0f;
    return g;
}

// A copy of image (pitch in pixels) with glare added; glarePass_ holds the added light.
const DeviceBuffer& Renderer::withGlare(const DeviceBuffer& image, uint32_t width, uint32_t height, size_t pitch)
{
    const size_t bytes = size_t(width) * height * sizeof(float4);
    glareImage_.reserve(bytes);
    glarePass_.reserve(bytes);
    CUDA_CHECK(cudaMemcpy2DAsync(glareImage_.as<void>(), width * sizeof(float4), image.as<void>(),
                                 pitch * sizeof(float4), width * sizeof(float4), height, cudaMemcpyDeviceToDevice,
                                 stream_));
    glare_.apply(glareImage_.as<float4>(), int(width), int(height), int(width), glareParams(),
                 glarePass_.as<float4>(), stream_);
    return glareImage_;
}

void Renderer::getPass(int pass, float* outRgba)
{
    if (!outRgba)
        throw std::runtime_error("getPass: null output");
    const DeviceBuffer* source = nullptr;
    switch (pass) {
    case TLX_PASS_COMBINED: source = &outColor_; break;
    case TLX_PASS_ALBEDO: source = &outAlbedo_; break;
    case TLX_PASS_DENOISING_NORMAL: source = &outNormal_; break;
    case TLX_PASS_NORMAL: source = &outPassNormal_; break;
    case TLX_PASS_DENOISED:
        if (!denoisedValid_)
            throw std::runtime_error("getPass: call tlx_denoise first");
        source = &denoised_;
        break;
    case TLX_PASS_GLARE:
        source = denoisedValid_ ? &denoised_ : &outColor_;
        break;
    case TLX_PASS_FLOW: {
        std::vector<float2> flow(size_t(rtWidth_) * rtHeight_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaMemcpy(flow.data(), flow_.as<void>(), flow.size() * sizeof(float2), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < flow.size(); ++i) {
            outRgba[4 * i] = flow[i].x;
            outRgba[4 * i + 1] = flow[i].y;
            outRgba[4 * i + 2] = outRgba[4 * i + 3] = 0.0f;
        }
        return;
    }
    default: throw std::runtime_error("getPass: unknown pass");
    }
    resolve();
    const bool glare = settings_.glare_strength > 0.0f
                    && (pass == TLX_PASS_COMBINED || pass == TLX_PASS_DENOISED || pass == TLX_PASS_GLARE);
    if (glare) {
        source = &withGlare(*source, accumWidth_, accumHeight_, accumWidth_);
        if (pass == TLX_PASS_GLARE)
            source = &glarePass_;
    } else if (pass == TLX_PASS_GLARE) {
        std::fill(outRgba, outRgba + size_t(accumWidth_) * accumHeight_ * 4, 0.0f);
        return;
    }
    CUDA_CHECK(cudaMemcpy(outRgba, source->as<void>(), size_t(accumWidth_) * accumHeight_ * sizeof(float4),
                          cudaMemcpyDeviceToHost));
}

void Renderer::denoise()
{
    resolve();
    const uint32_t w = accumWidth_, h = accumHeight_;
    if (!denoiser_) {
        OptixDenoiserOptions options = {};
        options.guideAlbedo = 1;
        options.guideNormal = 1;
        options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
        OPTIX_CHECK(optixDenoiserCreate(context_, OPTIX_DENOISER_MODEL_KIND_AOV, &options, &denoiser_));
    }
    if (w != denoiserWidth_ || h != denoiserHeight_) {
        OptixDenoiserSizes sizes = {};
        OPTIX_CHECK(optixDenoiserComputeMemoryResources(denoiser_, w, h, &sizes));
        denoiserStateSize_ = sizes.stateSizeInBytes;
        denoiserScratchSize_ = sizes.withoutOverlapScratchSizeInBytes;
        denoiserAverageScratch_ = sizes.computeAverageColorSizeInBytes;
        denoiserState_.reserve(denoiserStateSize_);
        denoiserScratch_.reserve(std::max(denoiserScratchSize_, denoiserAverageScratch_));
        denoiserAverage_.reserve(3 * sizeof(float));
        OPTIX_CHECK(optixDenoiserSetup(denoiser_, stream_, w, h, denoiserState_.ptr(), denoiserStateSize_,
                                       denoiserScratch_.ptr(), denoiserScratchSize_));
        denoiserWidth_ = w;
        denoiserHeight_ = h;
    }
    denoised_.reserve(size_t(w) * h * sizeof(float4));

    auto image = [&](const DeviceBuffer& b, OptixPixelFormat format) {
        OptixImage2D img = {};
        img.data = b.ptr();
        img.width = w;
        img.height = h;
        img.rowStrideInBytes = w * sizeof(float4);
        img.pixelStrideInBytes = sizeof(float4);
        img.format = format;
        return img;
    };
    OptixDenoiserLayer layer = {};
    layer.input = image(outColor_, OPTIX_PIXEL_FORMAT_FLOAT4);
    layer.output = image(denoised_, OPTIX_PIXEL_FORMAT_FLOAT4);
    OptixDenoiserGuideLayer guide = {};
    guide.albedo = image(outAlbedo_, OPTIX_PIXEL_FORMAT_FLOAT3);  // w holds depth, skipped by the stride
    guide.normal = image(outNormal_, OPTIX_PIXEL_FORMAT_FLOAT3);

    OPTIX_CHECK(optixDenoiserComputeAverageColor(denoiser_, stream_, &layer.input, denoiserAverage_.ptr(),
                                                 denoiserScratch_.ptr(), denoiserAverageScratch_));
    OptixDenoiserParams params = {};
    params.hdrAverageColor = denoiserAverage_.ptr();
    OPTIX_CHECK(optixDenoiserInvoke(denoiser_, stream_, &params, denoiserState_.ptr(), denoiserStateSize_,
                                    &guide, &layer, 1, 0, 0, denoiserScratch_.ptr(), denoiserScratchSize_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    denoisedValid_ = true;
}

}  // namespace tlx
