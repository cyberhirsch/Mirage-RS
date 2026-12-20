// tlx_osl_camera: compiles a Blender OSL camera shader (.oso) to OptiX PTX.
//
//     tlx_osl_camera <shader.oso> <params.txt> <out_dir>
//
// params.txt holds one instance value per line: "name<TAB>type<TAB>v1 v2 ...", with
// type float, int, color, point, vector, normal or string (string: the rest of the line).
// Writes out_dir/camera.ptx, out_dir/entry.txt (the direct-callable name),
// out_dir/shadeops.ptx (OSL's library of shading operations) and out_dir/textures.txt
// (the image files the shader's texture() calls name, one per line; line k is slot k).
// The PTX holds slot k + 1 as the texture handle; the caller loads the files and tells
// the core which of its textures each slot is (tlx_set_camera_textures).
//
// The shader's outputs land in the caller's output buffer as floats: position 0..2,
// direction 3..5, throughput 6..8. It runs in its own process: OSL links an
// OpenImageIO that differs from the one Blender has loaded.

#include <OSL/oslexec.h>
#include <OSL/rendererservices.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace OSL;

namespace {

class Services final : public RendererServices {
public:
    int supports(string_view feature) const override { return feature == "OptiX"; }

    TextureHandle* get_texture_handle(ustring filename, ShadingContext*, const TextureOpt*) override
    {
        for (size_t i = 0; i < files.size(); ++i)
            if (files[i] == filename.string())
                return slot(i);
        files.push_back(filename.string());
        return slot(files.size() - 1);
    }
    TextureHandle* get_texture_handle(ustringhash filename, ShadingContext* context,
                                      const TextureOpt* options) override
    {
        return get_texture_handle(ustring::from_hash(filename.hash()), context, options);
    }
    bool good(TextureHandle* handle) override { return handle != nullptr; }

    std::vector<std::string> files;

private:
    static TextureHandle* slot(size_t i) { return reinterpret_cast<TextureHandle*>(i + 1); }
};

class Errors final : public ErrorHandler {
public:
    void operator()(int errcode, const std::string& msg) override
    {
        if (errcode >= EH_ERROR)
            std::fprintf(stderr, "OSL error: %s\n", msg.c_str());
        else if (errcode >= EH_WARNING)
            std::fprintf(stderr, "OSL warning: %s\n", msg.c_str());
        if (errcode >= EH_ERROR)
            failed = true;
    }
    bool failed = false;
};

bool readFile(const std::string& path, std::string& out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    std::ostringstream s;
    s << f.rdbuf();
    out = s.str();
    return true;
}

bool writeFile(const std::string& path, const char* data, size_t size)
{
    std::ofstream f(path, std::ios::binary);
    f.write(data, std::streamsize(size));
    return bool(f);
}

// The device code compares attribute names with these hashes; check they are the
// ones this OSL computes.
bool checkHashes()
{
    const struct { const char* name; unsigned long long hash; } expected[] = {
        {"cam:sensor_size", 7525693591727141378ull},
        {"cam:image_resolution", 5199143367706113607ull},
        {"cam:aperture_aspect_ratio", 8708221138893210943ull},
        {"cam:aperture_size", 3708482920470008383ull},
        {"cam:aperture_position", 12926784411960338650ull},
        {"cam:focal_distance", 7162995161881858159ull},
    };
    bool ok = true;
    for (const auto& e : expected) {
        if (ustring(e.name).hash() != e.hash) {
            std::fprintf(stderr, "string hash of %s is %llu, the device code expects %llu\n", e.name,
                         (unsigned long long)ustring(e.name).hash(), e.hash);
            ok = false;
        }
    }
    return ok;
}

bool setParameters(ShadingSystem& ss, const std::string& text)
{
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty())
            continue;
        const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos) {
            std::fprintf(stderr, "bad parameter line: %s\n", line.c_str());
            return false;
        }
        const std::string name = line.substr(0, t1), type = line.substr(t1 + 1, t2 - t1 - 1),
                          values = line.substr(t2 + 1);
        std::istringstream v(values);
        if (type == "float") {
            float f = 0.0f;
            v >> f;
            ss.Parameter(name, TypeFloat, &f);
        } else if (type == "int") {
            int i = 0;
            v >> i;
            ss.Parameter(name, TypeInt, &i);
        } else if (type == "color" || type == "point" || type == "vector" || type == "normal") {
            float f[3] = {0.0f, 0.0f, 0.0f};
            v >> f[0] >> f[1] >> f[2];
            const TypeDesc td = type == "color" ? TypeColor
                                : type == "point" ? TypePoint
                                : type == "vector" ? TypeVector
                                                   : TypeNormal;
            ss.Parameter(name, td, f);
        } else if (type == "string") {
            ustring s(values);
            ss.Parameter(name, TypeString, &s);
        } else {
            std::fprintf(stderr, "parameter %s: unsupported type %s\n", name.c_str(), type.c_str());
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::fprintf(stderr, "usage: tlx_osl_camera <shader.oso> <params.txt> <out_dir>\n");
        return 2;
    }
    const std::string osoPath = argv[1], paramsPath = argv[2], outDir = argv[3];
    std::string oso, params;
    if (!readFile(osoPath, oso)) {
        std::fprintf(stderr, "cannot read %s\n", osoPath.c_str());
        return 1;
    }
    readFile(paramsPath, params);  // may be absent: no instance values
    if (!checkHashes())
        return 1;

    Services services;
    Errors errors;
    ShadingSystem ss(&services, nullptr, &errors);
    // Shader-local storage on the callable's stack: the caller passes no group data.
    ss.attribute("max_optix_groupdata_alloc", 8192);

    if (!ss.LoadMemoryCompiledShader("tlx_camera", oso) || errors.failed)
        return 1;
    ShaderGroupRef group = ss.ShaderGroupBegin("tlx_camera_group");
    if (!setParameters(ss, params))
        return 1;
    ss.Shader("shader", "tlx_camera", "camera");
    ss.ShaderGroupEnd();
    if (errors.failed || !group)
        return 1;

    const ustring outputs[] = {ustring("position"), ustring("direction"), ustring("throughput")};
    ss.attribute(group.get(), "renderer_outputs", TypeDesc(TypeDesc::STRING, 3), outputs);
    const SymLocationDesc locations[] = {
        SymLocationDesc("camera.position", TypePoint, false, SymArena::Outputs, 0 * sizeof(float)),
        SymLocationDesc("camera.direction", TypeVector, false, SymArena::Outputs, 3 * sizeof(float)),
        SymLocationDesc("camera.throughput", TypeColor, false, SymArena::Outputs, 6 * sizeof(float)),
    };
    ss.add_symlocs(group.get(), locations);
    ss.optimize_group(group.get(), nullptr);
    if (errors.failed)
        return 1;

    std::string ptx, entry;
    ss.getattribute(group.get(), "ptx_compiled_version", TypeDesc::PTR, &ptx);
    ss.getattribute(group.get(), "group_fused_name", entry);
    if (ptx.empty() || entry.empty()) {
        std::fprintf(stderr, "OSL produced no PTX for the camera shader\n");
        return 1;
    }
    const char* shadeops = nullptr;
    int shadeopsSize = 0;
    ss.getattribute("shadeops_cuda_ptx", TypeDesc::PTR, &shadeops);
    ss.getattribute("shadeops_cuda_ptx_size", TypeDesc::INT, &shadeopsSize);
    if (!shadeops || shadeopsSize <= 0) {
        std::fprintf(stderr, "OSL was built without the CUDA shadeops library\n");
        return 1;
    }

    if (!writeFile(outDir + "/camera.ptx", ptx.data(), ptx.size())
        || !writeFile(outDir + "/entry.txt", entry.data(), entry.size())
        || !writeFile(outDir + "/shadeops.ptx", shadeops, size_t(shadeopsSize))) {
        std::fprintf(stderr, "cannot write to %s\n", outDir.c_str());
        return 1;
    }
    std::string textures;
    for (const std::string& file : services.files)
        textures += file + "\n";
    if (!writeFile(outDir + "/textures.txt", textures.data(), textures.size())) {
        std::fprintf(stderr, "cannot write to %s\n", outDir.c_str());
        return 1;
    }
    std::printf("camera shader compiled: %zu bytes of PTX, entry %s\n", ptx.size(), entry.c_str());
    return 0;
}
