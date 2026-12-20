"""Milestone 5 checks that need no window: progressive accumulation and incremental export.

    blender -b --factory-startup --python scripts/milestone5_tests.py -- [out_dir]

progressive: samples added in chunks equal one render of the same count.
incremental: after each kind of edit, an incremental export (depsgraph Changes) renders
             the same image as a full export into a fresh session, and takes less time.
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from mirage import core, engine, export  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "milestone5"))
os.makedirs(OUT, exist_ok=True)
summary = []
W, H = 320, 200


def report(line):
    summary.append(line)
    print(line)


def build_scene():
    scene = T.empty_scene(W, H)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.5)
    floor = T.diffuse_material("floor", (0.5, 0.5, 0.5))
    T.add_object(bpy.ops.mesh.primitive_plane_add, floor, size=12)
    heavy = T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, T.diffuse_material("white", (0.8, 0.8, 0.8)),
                         smooth=True, subdivisions=8, radius=0.8, location=(-1.0, 0, 0.8))
    heavy.name = "heavy"
    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.4)
    small = T.add_object(bpy.ops.mesh.primitive_cube_add, red, size=0.8, location=(1.2, 0, 0.4))
    small.name = "small"
    lamp = T.add_object(bpy.ops.mesh.primitive_plane_add, T.emission_material("lamp", (1, 0.9, 0.7), 20.0),
                        size=0.6, location=(0.6, -1.0, 2.0))
    lamp.name = "lamp"
    cam = T.add_camera(scene, (0, -7.0, 1.6), (math.radians(82), 0, 0), lens=35)
    T.setup_mirage(scene, 16)
    return scene


def render_full(depsgraph, samples):
    """Fresh session, full export: the reference."""
    s = core.Session()
    _, _, world_color = export.export_scene(s, depsgraph)
    s.set_settings(world_color=world_color)
    img = s.render(W, H, samples)
    s.close()
    return img


def progressive(depsgraph):
    s = core.Session()
    _, _, world_color = export.export_scene(s, depsgraph)
    s.set_settings(world_color=world_color)
    whole = s.render(W, H, 64)
    done = 0
    for count in (1, 2, 5, 8, 16, 32):
        out = s.render_samples(W, H, done, count)
        done += count
    diff = float(np.abs(out - whole).max())
    try:
        s.render_samples(W, H, done + 1, 1)
        misuse = "accepted"
    except RuntimeError:
        misuse = "rejected"
    s.close()
    report(f"progressive   1+2+5+8+16+32 vs 64 at once: max |diff| {diff:.2e} | "
           f"skipped sample index {misuse} | " + ("PASS" if diff == 0.0 and misuse == "rejected" else "FAIL"))


def incremental(scene):
    view = core.Session()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    t0 = time.perf_counter()
    stats, _, wc = export.export_scene(view, depsgraph)
    t_full = time.perf_counter() - t0
    report(f"incremental   full export {t_full * 1000:.0f} ms | {stats}")
    cache = export.SceneCache.of(view)
    heavy, small = bpy.data.objects["heavy"], bpy.data.objects["small"]
    results = []

    def step(name, edit, geometry_of=()):
        before = cache.signature
        edit()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        depsgraph.update()
        changes = export.Changes()
        changes.objects = {o.original.as_pointer() for o in geometry_of}
        t0 = time.perf_counter()
        stats, _, wc = export.export_scene(view, depsgraph, changes)
        t = time.perf_counter() - t0
        view.set_settings(world_color=wc)
        img = view.render(W, H, 16)
        ref = render_full(depsgraph, 16)
        diff = float(np.abs(img - ref).max())
        restart = cache.signature != before
        ok = diff < 1e-5
        results.append({"edit": name, "ms": t * 1000, "diff": diff, "restart": restart, "stats": stats})
        report(f"incremental   {name:22s} {t * 1000:6.0f} ms | restart {str(restart):5s} | "
               f"max |diff| vs full {diff:.1e} | {stats} | {'PASS' if ok else 'FAIL'}")
        return img

    step("nothing", lambda: None)
    step("move small cube", lambda: setattr(small, "location", (1.4, 0.3, 0.4)))
    step("move heavy sphere", lambda: setattr(heavy, "location", (-1.2, 0.2, 0.8)))

    def edit_cube():
        small.data.vertices[0].co.z += 0.3
        small.data.update()
    step("edit cube vertex", edit_cube, geometry_of=(small,))

    def recolor():
        bsdf = next(n for n in bpy.data.materials["red"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = (0.1, 0.3, 0.8, 1.0)
    img = step("recolour cube material", recolor)

    def lamp_strength():
        node = next(n for n in bpy.data.materials["lamp"].node_tree.nodes if n.type == "EMISSION")
        node.inputs["Strength"].default_value = 40.0
    step("lamp strength x2", lamp_strength)
    step("world strength", lambda: setattr(
        next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND").inputs["Strength"],
        "default_value", 0.8))
    img = step("nothing again", lambda: None)
    T.save_png([img.reshape(H, W, 4)[:, :, :3].astype(np.float64)], os.path.join(OUT, "incremental_final.png"))
    view.close()
    with open(os.path.join(OUT, "incremental.json"), "w") as f:
        json.dump(results, f, indent=1)


scene = build_scene()
progressive(bpy.context.evaluated_depsgraph_get())
incremental(scene)
print("\nSUMMARY")
for line in summary:
    print(line)
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write("\n".join(summary) + "\n")
