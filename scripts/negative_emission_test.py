"""T-62: negative emission subtracts light, as in Cycles.

    blender -b --factory-startup --python scripts/negative_emission_test.py -- [samples] [case ...]

A grey floor and wall lit by a large positive emitter, with a second emitter of negative
strength (or negative colour) facing the floor: Cycles subtracts its light where BSDF rays
hit it; it is never light-sampled. G1's criterion against Cycles: mean ratio per channel
within 1 %, block error at most 1.25 times the expected noise plus 0.02 %.
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 1024
CASES = argv[1:] or ["strength", "colour", "camera"]
OUT = os.path.join(T.ROOT, "build", "negative_emission")


def build(case):
    def make():
        scene = T.empty_scene(160, 120)
        T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
        grey = T.diffuse_material("grey", (0.7, 0.7, 0.7))
        T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=10.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=10.0, location=(0.0, 3.0, 2.0),
                     rotation=(math.radians(90), 0.0, 0.0))
        T.add_object(bpy.ops.mesh.primitive_plane_add, T.emission_material("light", (1.0, 0.9, 0.8), 6.0),
                     size=2.0, location=(-1.5, 0.5, 3.0), rotation=(math.radians(180), 0.0, 0.0))
        if case == "colour":
            negative = T.emission_material("negative", (-0.5, 0.3, 0.2), 2.0)
        else:
            negative = T.emission_material("negative", (0.6, 0.8, 1.0), -1.5)
        # Faces down at the floor; in "camera" the camera sees it directly as well.
        T.add_object(bpy.ops.mesh.primitive_plane_add, negative, size=1.5, location=(1.2, 0.5, 1.5),
                     rotation=(math.radians(180 if case != "camera" else 150), 0.0, 0.0))
        T.add_camera(scene, (0.0, -6.0, 2.5), (math.radians(78), 0.0, 0.0), lens=30)
        return scene
    return make


if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for case in CASES:
        m = T.compare_with_cycles(case, build(case), OUT, SAMPLES, bounces=8)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.25 * m["expected"] + 0.0002)
        ok_all = ok_all and ok
        print(f"NEGEMIT {case}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
