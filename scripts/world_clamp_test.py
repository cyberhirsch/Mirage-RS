"""A constant-colour world under Clamp Indirect, against Cycles (T-77;
tlx_testing.compare_with_cycles, two-seed criterion). Cycles samples a constant background
as a light; lit by BSDF hits alone, Mirage matched it unclamped (0.9997) but not clamped
(1.0064). A grey room lit by the world through an opening:

    clamp      Clamp Indirect 0.3
    noclamp    no clamping
    tree       Clamp Indirect 0.3 with the Light Tree

    blender -b --factory-startup --python scripts/world_clamp_test.py -- [samples] [case...]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 128
CASES = argv[1:] or ["clamp", "noclamp", "tree"]
OUT = os.path.join(T.ROOT, "build", "world_clamp")


def build():
    scene = T.empty_scene(96, 72)
    T.set_world(scene, (1.0, 1.0, 1.0), 3.0)
    grey = T.diffuse_material("grey", (0.6, 0.6, 0.6))
    T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=6.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=6.0, location=(0.0, 3.0, 3.0),
                 rotation=(1.5708, 0.0, 0.0))
    T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=2.0, location=(0.0, 1.0, 2.5))
    T.add_camera(scene, (0.0, -5.0, 2.0), (1.35, 0.0, 0.0))
    return scene


def setter(clamp, tree):
    def configure(scene):
        c = scene.cycles
        c.use_light_tree = tree
        c.sample_clamp_direct = 0.0
        c.sample_clamp_indirect = clamp
        c.light_sampling_threshold = 0.0
    return configure


SETUPS = {"clamp": setter(0.3, False), "noclamp": setter(0.0, False), "tree": setter(0.3, True)}

if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for case in CASES:
        m = T.compare_with_cycles(case, build, OUT, SAMPLES, bounces=4, configure=SETUPS[case])
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.003) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok_all = ok_all and ok
        print(f"WORLD {case}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
