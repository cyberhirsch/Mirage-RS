"""Milestone 11a: Principled BSDF coat and anisotropy against Cycles, with the two-seed
criterion of tlx_testing.compare_with_cycles. Smooth spheres under a sun and a grey world:

1. Coat 1.0 (roughness 0.05) over a red diffuse base
2. Coat 0.6 (roughness 0.3, IOR 1.6, tint) over a rough dielectric
3. Anisotropic metal (0.8, default radial tangent)
4. Anisotropic dielectric (0.5, rotation 0.25)
5. Coat over an anisotropic metal
6. Sheen (white, roughness 0.3) over a dark base, with a coat
7. Sheen (tinted, roughness 0.7) over a rough base

    blender -b --factory-startup --python scripts/layers_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 512
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "layers"))

SPHERES = [
    ("coat", dict(**{"Base Color": (0.8, 0.1, 0.1, 1), "Roughness": 0.5, "Coat Weight": 1.0, "Coat Roughness": 0.05})),
    ("coat_tint", dict(**{"Base Color": (0.2, 0.6, 0.3, 1), "Roughness": 0.6, "Coat Weight": 0.6,
                          "Coat Roughness": 0.3, "Coat IOR": 1.6, "Coat Tint": (0.9, 0.5, 0.2, 1)})),
    ("aniso_metal", dict(**{"Base Color": (0.9, 0.7, 0.4, 1), "Metallic": 1.0, "Roughness": 0.4, "Anisotropic": 0.8})),
    ("aniso_dielectric", dict(**{"Base Color": (0.1, 0.2, 0.6, 1), "Roughness": 0.3, "Anisotropic": 0.5,
                                 "Anisotropic Rotation": 0.25})),
    ("coat_aniso", dict(**{"Base Color": (0.7, 0.7, 0.75, 1), "Metallic": 1.0, "Roughness": 0.5, "Anisotropic": 0.9,
                           "Coat Weight": 1.0, "Coat Roughness": 0.1})),
    ("sheen_coat", dict(**{"Base Color": (0.05, 0.05, 0.2, 1), "Roughness": 0.5, "Sheen Weight": 1.0,
                           "Sheen Roughness": 0.3, "Coat Weight": 0.5})),
    ("sheen", dict(**{"Base Color": (0.4, 0.1, 0.1, 1), "Roughness": 0.8, "Sheen Weight": 0.8,
                      "Sheen Roughness": 0.7, "Sheen Tint": (0.9, 0.8, 0.3, 1)})),
]


# lowsheen in the arguments: T-64, the table's lowest roughness rows.
if "lowsheen" in sys.argv:
    SPHERES = [(f"sheen{int(r * 100):02d}_{tag}", dict(**{"Base Color": base, "Roughness": 0.5, "Sheen Weight": 1.0,
                                                          "Sheen Roughness": r}))
               for r in (0.02, 0.05, 0.08)
               for tag, base in (("dark", (0.02, 0.02, 0.05, 1)), ("mid", (0.4, 0.1, 0.1, 1)))]


def build():
    scene = T.empty_scene(480, 160)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=20)
    for i, (name, inputs) in enumerate(SPHERES):
        mat, _ = T.principled_material(name, **inputs)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.45, location=(1.05 * (i - 3), 0, 0.45),
                                             segments=64, ring_count=32, rotation=(0.4, 0.3, 0))
        bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.materials.append(mat)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(25)))
    T.add_camera(scene, (0, -6.5, 1.6), (math.radians(80), 0, 0), lens=30)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("layers", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Coat and anisotropy: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'layers')}")
    print("PASS" if ok else "FAIL")
