"""Milestone 11b: section boxes. A Mirage section box (a Cube empty marked Mirage Section,
turned and scaled) over a sphere, a cube and a torus must render like Cycles rendering the
same meshes cut by a Boolean modifier with the box (Exact; Intersect for Keep Inside,
Difference for Cut Inside; the cut faces in the object's own material, as Mirage's caps),
two-seed criterion, both modes with caps. Mirage RT is compared with RS (Keep Inside).

    blender -b --factory-startup --python scripts/section_box_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "section_box"))
W, H = 400, 240
BOX = (Matrix.Translation((0.2, -0.1, 0.25)) @ Euler((0.2, -0.15, 0.5)).to_matrix().to_4x4()
       @ Matrix.Diagonal((1.9, 0.75, 0.6, 1.0)))


def build(mode, boolean):
    scene = T.empty_scene(W, H)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=30,
                 location=(0, 0, -1.2))  # clear of the box: all cut in Keep Inside, untouched in Cut Inside
    objs = [T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("a", (0.8, 0.3, 0.1)),
                         smooth=True, radius=0.7, location=(-1.7, 0, 0), segments=64, ring_count=32),
            T.add_object(bpy.ops.mesh.primitive_cube_add, T.diffuse_material("c", (0.2, 0.3, 0.8)), size=1.2,
                         location=(0, 0, 0), rotation=(0.0, 0.0, 0.4)),
            T.add_object(bpy.ops.mesh.primitive_torus_add, T.diffuse_material("t", (0.2, 0.6, 0.3)),
                         location=(1.7, 0, 0), rotation=(math.radians(70), 0, 0), major_radius=0.6,
                         minor_radius=0.22)]
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(-30)))
    T.add_camera(scene, (0.5, -7, 1.5), (math.radians(80), 0, math.radians(4)), lens=40)
    if boolean:
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        cutter = bpy.context.active_object
        cutter.matrix_world = BOX
        cutter.hide_render = True
        for o in objs:
            mod = o.modifiers.new("box", "BOOLEAN")
            mod.solver = "EXACT"
            mod.operation = "INTERSECT" if mode == "KEEP" else "DIFFERENCE"
            mod.object = cutter
            mod.material_mode = "INDEX"  # the cut faces in the object's first material
        if mode == "KEEP":
            scene.objects["Plane"].hide_render = True  # the floor is all outside the box
    else:
        e = bpy.data.objects.new("section", None)
        scene.collection.objects.link(e)
        e.empty_display_type = "CUBE"
        e.matrix_world = BOX
        e.mirage_section = True
        e.mirage_section_box = mode
        e.mirage_section_caps = True
    return scene


def compare(mode):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()
    scene = build(mode, True)
    T.setup_cycles(scene, SAMPLES, seed=1)
    c1 = T.render(scene, os.path.join(OUT, f"cycles1_{mode}.exr"))[0]
    T.setup_cycles(scene, SAMPLES, seed=2)
    c2 = T.render(scene, os.path.join(OUT, f"cycles2_{mode}.exr"))[0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()
    scene = build(mode, False)
    T.setup_mirage(scene, SAMPLES)
    m = T.render(scene, os.path.join(OUT, f"mirage_{mode}.exr"))[0]
    err, expected = T.block_error(m, c1), T.block_error(c2, c1)
    ratio = T.mean_ratio(m, c1)
    ok = bool(np.all(np.abs(ratio - 1.0) < 0.01) and err <= 1.3 * expected + 0.002)
    print(f"SECTIONBOX {mode} RS vs Cycles: ratio {' '.join(f'{r:.4f}' for r in ratio)} | block error "
          f"{err * 100:.3f} %, expected {expected * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    T.save_png([c1, m, np.abs(m - c1) * 10.0], os.path.join(OUT, f"section_box_{mode}.png"))
    return ok, scene


if __name__ == "__main__":
    ok_cut = compare("CUT")[0]
    ok, scene = compare("KEEP")
    ok = ok and ok_cut
    from mirage import core, engine, export
    session = core.Session()
    _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
    session.set_settings(world_color=world, max_bounces=12, clip_planes=engine.section_planes(scene),
                         clip_boxes=engine.section_boxes(scene))
    rs = session.render(W, H, SAMPLES).reshape(H, W, 4)[:, :, :3].astype(np.float64)
    acc = np.zeros_like(rs)
    for f in range(64):
        rt = session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, denoise=0, history_frames=0))
        acc += rt.reshape(H, W, 4)[:, :, :3]
    acc /= 64
    print(f"SECTIONBOX RT (64 frames, no denoiser) vs RS: block error {T.block_error(acc, rs) * 100:.3f} %, "
          f"mean ratio {' '.join(f'{r:.4f}' for r in T.mean_ratio(acc, rs))}", flush=True)
    session.close()
    print("PASS" if ok else "FAIL")
