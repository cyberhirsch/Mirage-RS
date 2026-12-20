"""Milestone 9.1: perspective depth of field (thin lens, aperture blades, rotation, anamorphic
ratio) against Cycles, with the two-seed criterion of tlx_testing.compare_with_cycles. Small
bright emitters out of focus show the bokeh shape.

    blender -b --factory-startup --python scripts/dof_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "dof"))
CASES = (("round", 0, 0.0, 1.0), ("blades6", 6, 0.3, 1.0), ("blades5_ratio", 5, 0.0, 1.6))


def make_build(blades, rotation, ratio):
    def build():
        scene = T.empty_scene(400, 240)
        T.set_world(scene, (0.05, 0.05, 0.06), 1.0)
        grey = T.diffuse_material("grey", (0.6, 0.6, 0.6))
        lamp = T.emission_material("lamp", (1.0, 0.9, 0.7), 40.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=30, location=(0, 0, -1))
        for i, (x, y) in enumerate(((-1.5, 2.0), (0.0, 0.0), (1.4, -2.0))):
            T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, grey, smooth=True, radius=0.5,
                         location=(x, y, -0.5))
        for k in range(5):
            T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, lamp, radius=0.03,
                         location=(-2.0 + k, 6.0, 0.5 + 0.2 * k))
        T.add_light(scene, "SUN", (0, 0, 5), 2.0, rotation=(math.radians(40), 0, math.radians(20)))
        cam = T.add_camera(scene, (0, -7, 0.6), (math.radians(86), 0, 0), lens=50)
        d = cam.data.dof
        d.use_dof = True
        d.focus_distance = 7.0
        d.aperture_fstop = 1.4
        d.aperture_blades = blades
        d.aperture_rotation = rotation
        d.aperture_ratio = ratio
        return scene
    return build


if __name__ == "__main__":
    ok = True
    for name, blades, rotation, ratio in CASES:
        m = T.compare_with_cycles("dof_" + name, make_build(blades, rotation, ratio), OUT, SAMPLES)
        passed = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok = ok and passed
        print(f"DOF {name:14s} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error "
              f"{m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} % | {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
