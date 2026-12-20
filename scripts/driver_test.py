"""Milestone 11a: node socket values driven by drivers are read from the depsgraph-evaluated
material. Emissive cards whose colour and strength are driven by the frame and by an object
property; rendered at two frames in one session (the second export reuses persistent data),
each against Cycles at the same frame with the two-seed criterion.

    blender -b --factory-startup --python scripts/driver_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from nodes_test import new_material  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 32
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "driver"))


def driven_card(name, x, expression, socket="Strength", index=-1, target=None):
    mat, nt, out = new_material(name)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (0.9, 0.6, 0.3, 1)
    nt.links.new(e.outputs[0], out.inputs["Surface"])
    fc = e.inputs[socket].driver_add("default_value", index) if index >= 0 else \
        e.inputs[socket].driver_add("default_value")
    d = fc.driver
    d.type = "SCRIPTED"
    if target is not None:
        var = d.variables.new()
        var.name = "p"
        var.targets[0].id = target
        var.targets[0].data_path = '["level"]'
    d.expression = expression
    bpy.ops.mesh.primitive_plane_add(size=0.9, location=(x, 0, 0), rotation=(math.radians(90), 0, 0))
    obj = bpy.context.active_object
    obj.data.materials.append(mat)
    return obj


def build():
    scene = T.empty_scene(240, 80)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    holder = bpy.data.objects.new("holder", None)
    scene.collection.objects.link(holder)
    holder["level"] = 0.2
    # The property is keyed, so the driver reading it changes with the frame as well.
    holder.keyframe_insert('["level"]', frame=1)
    holder["level"] = 1.4
    holder.keyframe_insert('["level"]', frame=9)
    driven_card("by_frame", -1.0, "0.1 * frame")
    driven_card("by_property", 0.0, "p", target=holder)
    driven_card("colour_channel", 1.0, "0.05 * frame", socket="Color", index=1)
    T.add_camera(scene, (0, -5, 0), (math.radians(90), 0, 0), ortho_scale=3.0)
    return scene


def judge(name, cyc_a, cyc_b, tlx, tlx_b):
    floor, tlx_floor = T.block_error(cyc_b, cyc_a), T.block_error(tlx_b, tlx)
    expected = math.sqrt((floor ** 2 + tlx_floor ** 2) / 2)
    err, ratio = T.block_error(tlx, cyc_a), T.mean_ratio(tlx, cyc_a)
    ok = bool(np.all(np.abs(np.asarray(ratio) - 1.0) < 0.01) and err <= 1.3 * expected + 0.002)
    print(f"{name}: ratio {' '.join(f'{r:.4f}' for r in ratio)}, block error {err * 100:.3f} % "
          f"(expected {expected * 100:.3f} %) {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    scene = build()
    oks = []
    for frame in (3, 8):
        scene.frame_set(frame)
        folder = os.path.join(OUT, f"frame{frame}")
        renders = []
        for seed in (1, 2):
            T.setup_cycles(scene, SAMPLES, seed=seed, bounces=0)
            renders.append(T.render(scene, os.path.join(folder, f"cycles_seed{seed}.exr"))[0])
        for seed in (0, 1):
            T.setup_mirage(scene, SAMPLES, bounces=0, seed=seed)
            renders.append(T.render(scene, os.path.join(folder, f"mirage_seed{seed}.exr"))[0])
        T.save_png([renders[0], renders[2], np.abs(renders[2] - renders[0]) * 10.0],
                   os.path.join(folder, "compare.png"))
        oks.append(judge(f"frame {frame}", *renders))
    print("=== Driven socket values: Mirage vs Cycles ===")
    print("PASS" if all(oks) else "FAIL")
