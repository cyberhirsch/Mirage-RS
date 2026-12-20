"""Milestone 11b: section planes. A Mirage section plane cutting a sphere, a monkey and a box must
render like Cycles rendering the same meshes bisected along that plane, two-seed criterion:
"open" with the plane's Caps off (open cuts), "caps" with Caps on, against Cycles rendering the
closed meshes (sphere, box) bisected and their cut filled (the monkey is not closed: no cap).
Mirage RT through the plane is compared with RS (open cuts).

    blender -b --factory-startup --python scripts/section_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "section"))
PLANE_CO = Vector((0.0, -0.2, 0.0))
PLANE_NO = Vector((0.3, -1.0, 0.4)).normalized()   # cut side: towards the camera, a little up


def build(bisect, caps=False):
    scene = T.empty_scene(400, 240)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    floor = T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)),
                         size=30, location=(0, 0, -0.8))
    objs = [floor, T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("a", (0.8, 0.3, 0.1)),
                         smooth=True, radius=0.7, location=(-1.7, 0, 0), segments=64, ring_count=32),
            T.add_object(bpy.ops.mesh.primitive_monkey_add, T.diffuse_material("b", (0.2, 0.6, 0.3)), size=1.4,
                         location=(0, 0.2, 0)),
            T.add_object(bpy.ops.mesh.primitive_cube_add, T.diffuse_material("c", (0.2, 0.3, 0.8)), size=1.2,
                         location=(1.7, 0, 0))]
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(-30)))
    T.add_camera(scene, (0.5, -7, 1.5), (math.radians(80), 0, math.radians(4)), lens=40)
    if bisect:
        for o in objs:
            bm = bmesh.new()
            bm.from_mesh(o.data)
            inv = o.matrix_world.inverted()
            co, no = inv @ PLANE_CO, (inv.to_3x3().transposed().inverted() @ PLANE_NO).normalized()
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            cut = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=no, clear_outer=True)["geom_cut"]
            if caps and o.name.startswith(("Sphere", "Cube")):
                edges = [e for e in cut if isinstance(e, bmesh.types.BMEdge)]
                bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges, normal=no)
            bm.to_mesh(o.data)
            bm.free()
    else:
        e = bpy.data.objects.new("section", None)
        scene.collection.objects.link(e)
        e.matrix_world = Matrix.Translation(PLANE_CO) @ PLANE_NO.to_track_quat("Z", "Y").to_matrix().to_4x4()
        e.mirage_section = True
        e.mirage_section_caps = caps
    return scene


def render(scene, path):
    return T.render(scene, path)[0]


def compare(caps):
    tag = "caps" if caps else "open"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()
    scene = build(True, caps)
    T.setup_cycles(scene, SAMPLES, seed=1)
    c1 = render(scene, os.path.join(OUT, f"cycles1_{tag}.exr"))
    T.setup_cycles(scene, SAMPLES, seed=2)
    c2 = render(scene, os.path.join(OUT, f"cycles2_{tag}.exr"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()
    scene = build(False, caps)
    T.setup_mirage(scene, SAMPLES)
    m = render(scene, os.path.join(OUT, f"mirage_{tag}.exr"))
    err, expected = T.block_error(m, c1), T.block_error(c2, c1)
    ratio = T.mean_ratio(m, c1)
    ok = bool(np.all(np.abs(ratio - 1.0) < 0.01) and err <= 1.3 * expected + 0.002)
    print(f"SECTION RS vs Cycles ({tag}): ratio {' '.join(f'{r:.4f}' for r in ratio)} | block error "
          f"{err * 100:.3f} %, expected {expected * 100:.3f} % | {'PASS' if ok else 'FAIL'}")
    T.save_png([c1, m, np.abs(m - c1) * 10.0], os.path.join(OUT, f"section_{tag}.png"))
    return ok, c1, m, scene


if __name__ == "__main__":
    ok_caps = compare(True)[0]
    ok, c1, m, scene = compare(False)
    ok = ok and ok_caps
    # RT through the plane against RS.
    from mirage import core, engine, export
    session = core.Session()
    _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
    session.set_settings(world_color=world, max_bounces=12, clip_planes=engine.section_planes(scene))
    W, H = 400, 240
    rs = session.render(W, H, SAMPLES).reshape(H, W, 4)[:, :, :3].astype(np.float64)
    rt = None
    acc = np.zeros_like(rs)
    for f in range(64):
        rt = session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, denoise=0, history_frames=0))
        acc += rt.reshape(H, W, 4)[:, :, :3]
    acc /= 64
    rt_err = T.block_error(acc, rs)
    print(f"SECTION RT (64 frames, no denoiser) vs RS: block error {rt_err * 100:.3f} %, "
          f"mean ratio {' '.join(f'{r:.4f}' for r in T.mean_ratio(acc, rs))}")
    session.close()
    T.save_png([c1, m, acc[::-1] if False else acc], os.path.join(OUT, "section.png"))
    print("PASS" if ok else "FAIL")
