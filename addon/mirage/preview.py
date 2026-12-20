"""T-80: what the viewport shows while the kernel compiles on first use (minutes, cold): the
scene's meshes rasterised with Blender's gpu module, in their base colours under a fixed
light. Needs nothing from the render core, so it appears at once and Blender stays usable;
the render replaces it as soon as the kernel is ready."""

import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

MAX_TRIANGLES = 2_000_000  # beyond this the rest of the scene is left out of the stand-in
LIGHT = np.array((0.34, -0.5, 0.8))
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _material_colour(mat):
    """The Principled or Diffuse base colour if not driven, else the material's viewport colour."""
    if mat is None:
        return (0.8, 0.8, 0.8)
    if mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            sock = node.inputs.get("Base Color") or (node.inputs.get("Color") if node.type == "BSDF_DIFFUSE" else None)
            if sock is not None and hasattr(sock, "default_value"):
                return tuple(sock.default_value)[:3]
    return tuple(mat.diffuse_color)[:3]


def _triangles(mesh):
    """(positions, normals, material index) per triangle corner, object space."""
    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    corners = np.empty(n * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", corners)
    verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", verts)
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", normals)
    normals = normals.reshape(-1, 3)
    mats = np.empty(n, dtype=np.int32)
    mesh.loop_triangles.foreach_get("material_index", mats)
    return co[verts[corners]], normals[corners], np.repeat(mats, 3)


class Preview:
    def __init__(self, depsgraph):
        positions, colours = [], []
        total = 0
        cache = {}
        for inst in depsgraph.object_instances:
            obj = inst.object
            if obj.type != "MESH" or total >= MAX_TRIANGLES:
                continue
            mesh = obj.data
            key = mesh.original.name_full if mesh.original else mesh.name_full
            data = cache.get(key)
            if data is None:
                data = _triangles(mesh)
                table = [_material_colour(s.material) for s in obj.material_slots] or [(0.8, 0.8, 0.8)]
                table = np.array(table, dtype=np.float32)
                data = (*data, table[np.minimum(data[2], len(table) - 1)])
                cache[key] = data
            p, n, _, albedo = data
            if not len(p):
                continue
            m = np.array(inst.matrix_world, dtype=np.float32)
            world = p @ m[:3, :3].T + m[:3, 3]
            normal = n @ np.linalg.inv(m[:3, :3])
            normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            shade = 0.3 + 0.7 * np.maximum(normal @ LIGHT, 0.0)[:, None]
            colours.append(np.concatenate([np.power(np.clip(albedo * shade, 0.0, 1.0), 1 / 2.2),
                                           np.ones((len(p), 1), dtype=np.float32)], axis=1))
            positions.append(world)
            total += len(p) // 3
        self._batch = None
        self._shader = gpu.shader.from_builtin("SMOOTH_COLOR")
        if positions:
            self._batch = batch_for_shader(self._shader, "TRIS", {"pos": np.concatenate(positions).astype(np.float32),
                                                                  "color": np.concatenate(colours).astype(np.float32)})

    def draw(self, context):
        fb = gpu.state.active_framebuffer_get()
        fb.clear(color=(0.05, 0.05, 0.05, 1.0), depth=1.0)
        if self._batch is None:
            return
        rv3d = context.region_data
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(True)
        with gpu.matrix.push_pop():
            with gpu.matrix.push_pop_projection():
                gpu.matrix.load_matrix(rv3d.view_matrix)
                gpu.matrix.load_projection_matrix(rv3d.window_matrix)
                self._batch.draw(self._shader)
        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
