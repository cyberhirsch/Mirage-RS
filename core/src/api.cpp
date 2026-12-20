// C ABI wrapper: no exception crosses into Python.
#include "renderer.h"
#include "strokes.h"
#include "mirage.h"

#include <optix_function_table_definition.h>

#include <exception>
#include <stdexcept>
#include <string>

struct TlxSession {
    tlx::Renderer renderer;
    explicit TlxSession(const std::string& kernelDir) : renderer(kernelDir) {}
};

namespace {

thread_local std::string g_lastError;

template <typename F>
int guarded(F&& f)
{
    try {
        g_lastError.clear();
        return f();
    } catch (const std::exception& e) {
        g_lastError = e.what();
    } catch (...) {
        g_lastError = "unknown error";
    }
    return -1;
}

int noSession()
{
    g_lastError = "null session";
    return -1;
}

}  // namespace

extern "C" {

TLX_API const char* tlx_version(void) { return "0.5.0"; }

TLX_API const char* tlx_last_error(void) { return g_lastError.c_str(); }

TLX_API TlxSession* tlx_create(const char* kernel_dir)
{
    TlxSession* session = nullptr;
    guarded([&] {
        session = new TlxSession(kernel_dir ? kernel_dir : ".");
        return 0;
    });
    return session;
}

TLX_API void tlx_destroy(TlxSession* session) { delete session; }

TLX_API unsigned int tlx_pending_compiles(void) { return tlx::Renderer::pendingCompiles(); }

TLX_API int tlx_stroke_table(const float* points, const float* units, const double* normals, const int* ids,
                             long long count, float stretch, int* out_keys, float* out_normals)
{
    return guarded([&] {
        return int(tlx::strokeTable(points, units, normals, ids, size_t(count), stretch, out_keys, out_normals));
    });
}

TLX_API int tlx_kernel_ready(const char* kernel_dir)
{
    return guarded([&] { return tlx::Renderer::kernelReady(kernel_dir ? kernel_dir : ".") ? 1 : 0; });
}

TLX_API int tlx_prefetch_modules(TlxSession* session)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.prefetchModules(); return 0; });
}

TLX_API int tlx_clear_scene(TlxSession* session)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.clearScene(); return 0; });
}

TLX_API int tlx_clear_instances(TlxSession* session)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.clearInstances(); return 0; });
}

TLX_API int tlx_remove_mesh(TlxSession* session, int mesh_id)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.removeMesh(mesh_id); return 0; });
}

TLX_API int tlx_remove_texture(TlxSession* session, int texture_id)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.removeTexture(texture_id); return 0; });
}

TLX_API int tlx_bake_world(TlxSession* session, int program, int length, int result_reg, uint32_t ray_flags,
                           uint32_t width, uint32_t height, float* out)
{
    if (!session) return noSession();
    return guarded([&] {
        session->renderer.bakeWorld(program, length, result_reg, ray_flags, width, height, out);
        return 0;
    });
}

TLX_API int tlx_set_decals(TlxSession* session, const float* decals, uint32_t count,
                           const uint32_t* instance_layers, uint32_t num_instances)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setDecals(decals, count, instance_layers, num_instances); return 0; });
}

TLX_API int tlx_set_points(TlxSession* session, const char* path, const float* transform, float radius,
                           const float* albedo, float opacity, float g, uint32_t samples, const float* ambient,
                           float ao_distance, uint32_t ao_rays, uint32_t ao_smooth)
{
    if (!session) return noSession();
    return guarded([&] {
        session->renderer.setPoints(path, transform, radius, albedo, opacity, g, samples, ambient, ao_distance, ao_rays,
                                    ao_smooth);
        return 0;
    });
}

TLX_API int tlx_clear_points(TlxSession* session)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.clearPoints(); return 0; });
}

TLX_API int tlx_get_point_stats(TlxSession* session, TlxPointStats* stats)
{
    if (!session || !stats) return noSession();
    return guarded([&] {
        const tlx::PointStats& s = session->renderer.pointStats();
        stats->count = s.count;
        stats->resident = s.resident;
        stats->read_ms = s.read_ms;
        stats->sort_ms = s.sort_ms;
        stats->encode_ms = s.encode_ms;
        stats->upload_ms = s.upload_ms;
        stats->shade_ms = s.shade_ms;
        stats->splat_ms = s.splat_ms;
        stats->samples = s.samples;
        stats->device_bytes = s.device_bytes;
        stats->host_bytes = s.host_bytes;
        return 0;
    });
}

TLX_API int tlx_set_stroke_table(TlxSession* session, const int32_t* keys, const float* normals, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setStrokeTable(keys, normals, count); return 0; });
}

TLX_API uint32_t tlx_stroke_cell_capacity(uint32_t count)
{
    return tlx::Renderer::strokeCellCapacity(count);
}

TLX_API int tlx_build_stroke_cells(const int32_t* keys, const float* normals, uint32_t count, int32_t* out_keys,
                                   float* out_normals)
{
    return guarded([&] { tlx::Renderer::buildStrokeCells(keys, normals, count, out_keys, out_normals); return 0; });
}

TLX_API int tlx_set_stroke_cells(TlxSession* session, const int32_t* keys, const float* normals, uint32_t capacity)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setStrokeCells(keys, normals, capacity); return 0; });
}

TLX_API int tlx_set_camera_environment(TlxSession* session, const float* rgba, uint32_t width, uint32_t height)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setCameraEnvironment(rgba, width, height); return 0; });
}

TLX_API int tlx_set_environment(TlxSession* session, const float* rgba, uint32_t width, uint32_t height,
                                const float* scale, const float* rotation)
{
    if (!session) return noSession();
    return guarded([&] {
        session->renderer.setEnvironment(rgba, width, height, scale, rotation);
        return 0;
    });
}

TLX_API int tlx_set_environment_transform(TlxSession* session, const float* scale, const float* rotation)
{
    if (!session) return noSession();
    return guarded([&] {
        session->renderer.setEnvironmentTransform(scale, rotation);
        return 0;
    });
}

TLX_API int tlx_add_mesh(TlxSession* session,
                         const float* positions, uint32_t num_vertices,
                         const uint32_t* indices, uint32_t num_triangles,
                         const float* corner_normals,
                         const float* corner_uvs,
                         const uint32_t* triangle_materials)
{
    if (!session) return noSession();
    return guarded([&] {
        return session->renderer.addMesh(positions, num_vertices, indices, num_triangles,
                                         corner_normals, corner_uvs, triangle_materials);
    });
}

TLX_API int tlx_add_curves(TlxSession* session, const float* points, uint32_t num_points,
                           const uint32_t* segments, uint32_t num_segments, const uint32_t* segment_materials,
                           uint32_t ribbons, const float* point_info)
{
    if (!session) return noSession();
    return guarded([&] {
        return session->renderer.addCurves(points, num_points, segments, num_segments, segment_materials, ribbons,
                                           point_info);
    });
}

TLX_API int tlx_update_curves(TlxSession* session, int mesh_id, const float* points, uint32_t num_points,
                              const float* point_info)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.updateCurves(mesh_id, points, num_points, point_info); return 0; });
}

TLX_API int tlx_add_texture(TlxSession* session, const void* pixels, uint32_t width, uint32_t height,
                            int32_t format, int32_t filter, int32_t wrap)
{
    if (!session) return noSession();
    return guarded([&] { return session->renderer.addTexture(pixels, width, height, format, filter, wrap); });
}

TLX_API int tlx_add_texture3d(TlxSession* session, const float* values, uint32_t width, uint32_t height,
                              uint32_t depth, uint32_t channels, int32_t filter)
{
    if (!session) return noSession();
    return guarded([&] { return session->renderer.addTexture3d(values, width, height, depth, channels, filter); });
}

TLX_API int tlx_set_mesh_rest(TlxSession* session, int mesh_id, const float* corner_positions)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setMeshRest(mesh_id, corner_positions); return 0; });
}

TLX_API int tlx_set_mesh_rest_normals(TlxSession* session, int mesh_id, const float* corner_normals)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setMeshRestNormals(mesh_id, corner_normals); return 0; });
}

TLX_API int tlx_set_mesh_flags(TlxSession* session, int mesh_id, uint32_t flags)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setMeshFlags(mesh_id, flags); return 0; });
}

TLX_API int tlx_set_mesh_colors(TlxSession* session, int mesh_id, const float* corner_colors)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setMeshColors(mesh_id, corner_colors); return 0; });
}

TLX_API int tlx_set_instance_info(TlxSession* session, const float* info, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setInstanceInfo(info, count); return 0; });
}

TLX_API int tlx_set_shadow_sets(TlxSession* session, const uint32_t* masks, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setShadowSets(masks, count); return 0; });
}

TLX_API int tlx_set_emitter_links(TlxSession* session, const uint32_t* links, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setEmitterLinks(links, count); return 0; });
}

TLX_API int tlx_set_texture_tiles(TlxSession* session, int texture, uint32_t cols, uint32_t rows)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setTextureTiles(texture, cols, rows); return 0; });
}

TLX_API int tlx_set_texture_associated(TlxSession* session, int texture, int associated)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setTextureAssociated(texture, associated != 0); return 0; });
}

TLX_API int tlx_set_emissive_triangles(TlxSession* session, const float* positions,
                                       const float* corner_uvs, const uint32_t* materials,
                                       uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] {
        session->renderer.setEmissiveTriangles(positions, corner_uvs, materials, count);
        return 0;
    });
}

TLX_API int tlx_set_emissive_instances(TlxSession* session, const uint32_t* instances, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setEmissiveInstances(instances, count); return 0; });
}

TLX_API int tlx_set_node_program(TlxSession* session, const TlxNodeOp* ops, uint32_t num_ops,
                                 const float* consts, uint32_t num_consts)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setNodeProgram(ops, num_ops, consts, num_consts); return 0; });
}

TLX_API int tlx_eval_displacement(TlxSession* session, uint32_t material, uint32_t count, const float* points,
                                  const float* object_to_world, const float* texture_space, float* offsets)
{
    if (!session) return noSession();
    return guarded([&] {
        session->renderer.evalDisplacement(material, count, points, object_to_world, texture_space, offsets);
        return 0;
    });
}

TLX_API int tlx_set_materials(TlxSession* session, const TlxMaterial* materials, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setMaterials(materials, count); return 0; });
}

TLX_API int tlx_set_volumes(TlxSession* session, const TlxVolume* volumes, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setVolumes(volumes, count); return 0; });
}

TLX_API int tlx_set_lights(TlxSession* session, const TlxLight* lights, uint32_t count)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setLights(lights, count); return 0; });
}

TLX_API int tlx_set_settings(TlxSession* session, const TlxSettings* settings)
{
    if (!session || !settings) return noSession();
    return guarded([&] { session->renderer.setSettings(*settings); return 0; });
}

TLX_API int tlx_add_instance(TlxSession* session, int mesh_id, const float* transform_3x4)
{
    return tlx_add_instance_visible(session, mesh_id, transform_3x4, TLX_VISIBLE_ALL);
}

TLX_API int tlx_add_instance_visible(TlxSession* session, int mesh_id, const float* transform_3x4,
                                     uint32_t visibility)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.addInstance(mesh_id, transform_3x4, visibility); return 0; });
}

TLX_API int tlx_add_instances(TlxSession* session, uint32_t count, const int32_t* mesh_ids,
                              const float* transforms_3x4, const uint32_t* visibility)
{
    if (!session || (count && (!mesh_ids || !transforms_3x4 || !visibility))) return noSession();
    return guarded([&] {
        for (uint32_t i = 0; i < count; ++i)
            session->renderer.addInstance(mesh_ids[i], transforms_3x4 + 12 * size_t(i), visibility[i]);
        return 0;
    });
}

TLX_API int tlx_set_instance_motion(TlxSession* session, uint32_t count, const uint32_t* instances,
                                    const float* open_3x4, const float* close_3x4)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.setInstanceMotion(count, instances, open_3x4, close_3x4); return 0; });
}

TLX_API int tlx_set_camera(TlxSession* session, const TlxCamera* camera)
{
    if (!session || !camera) return noSession();
    return guarded([&] { session->renderer.setCamera(*camera); return 0; });
}

TLX_API int tlx_render_frame(TlxSession* session, uint32_t width, uint32_t height, const TlxRealtime* realtime,
                             float* out_rgba)
{
    if (!session || !realtime) return noSession();
    return guarded([&] { session->renderer.renderFrame(width, height, *realtime, out_rgba); return 0; });
}

TLX_API int tlx_frame_pixels(TlxSession* session, const float** pixels)
{
    if (!session || !pixels) return noSession();
    *pixels = session->renderer.framePixels();
    return *pixels ? 0 : guarded([]() -> int { throw std::runtime_error("no frame read back yet"); });
}

TLX_API int tlx_get_frame_stats(TlxSession* session, TlxFrameStats* stats)
{
    if (!session || !stats) return noSession();
    *stats = session->renderer.frameStats();
    return 0;
}

TLX_API int tlx_update_mesh(TlxSession* session, int mesh_id, const float* positions, uint32_t num_vertices,
                            const float* corner_normals)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.updateMesh(mesh_id, positions, num_vertices, corner_normals); return 0; });
}

TLX_API int tlx_set_camera_shader(TlxSession* session, const char* camera_ptx, const char* entry,
                                  const char* shadeops_ptx)
{
    if (!session) return noSession();
    if (camera_ptx && (!entry || !shadeops_ptx)) return guarded([] { throw std::invalid_argument(
        "tlx_set_camera_shader: a camera shader needs its entry name and the shadeops library"); return 0; });
    return guarded([&] { session->renderer.setCameraShader(camera_ptx, entry, shadeops_ptx); return 0; });
}

TLX_API int tlx_set_camera_textures(TlxSession* session, const int32_t* ids, uint32_t count)
{
    if (!session) return noSession();
    if (count > 8 || (count && !ids)) return guarded([] { throw std::invalid_argument(
        "tlx_set_camera_textures: at most 8 camera textures"); return 0; });
    return guarded([&] { session->renderer.setCameraTextures(ids, count); return 0; });
}

TLX_API int tlx_render(TlxSession* session, uint32_t width, uint32_t height,
                       uint32_t samples, float* out_rgba)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.render(width, height, samples, out_rgba); return 0; });
}

TLX_API int tlx_render_samples(TlxSession* session, uint32_t width, uint32_t height,
                               uint32_t first_sample, uint32_t num_samples, float* out_rgba)
{
    if (!session) return noSession();
    return guarded([&] {
        session->renderer.renderSamples(width, height, first_sample, num_samples, out_rgba);
        return 0;
    });
}

TLX_API int tlx_get_pass(TlxSession* session, int32_t pass, float* out_rgba)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.getPass(pass, out_rgba); return 0; });
}

TLX_API int tlx_denoise(TlxSession* session)
{
    if (!session) return noSession();
    return guarded([&] { session->renderer.denoise(); return 0; });
}

TLX_API int tlx_get_stats(TlxSession* session, TlxStats* stats)
{
    if (!session || !stats) return noSession();
    return guarded([&] { *stats = session->renderer.stats(); return 0; });
}

}  // extern "C"
