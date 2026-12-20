"""Milestone 11a: Principled subsurface scattering (random walk) against Cycles, with the
two-seed criterion of tlx_testing.compare_with_cycles. Objects under a sun and a grey world:

1. sphere, Random Walk, skin-like radius, weight 1
2. sphere, Random Walk (Skin), anisotropy 0.8
3. sphere, weight 0.5 with a textured base colour (the split with diffuse)
4. thin box lit from behind (light through the slab)
5. sphere, Christensen-Burley (disk sampling)
6. thin box, Christensen-Burley

    blender -b --factory-startup --python scripts/sss_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "sss"))


def sss(name, method="RANDOM_WALK", weight=1.0, radius=(1.0, 0.4, 0.2), scale=0.2, aniso=0.0, colour=(0.8, 0.5, 0.4)):
    mat, p = T.principled_material(name, base_color=colour, roughness=0.4)
    p.subsurface_method = method
    p.inputs["Subsurface Weight"].default_value = weight
    p.inputs["Subsurface Radius"].default_value = radius
    p.inputs["Subsurface Scale"].default_value = scale
    p.inputs["Subsurface Anisotropy"].default_value = aniso
    return mat, p


def build():
    scene = T.empty_scene(480, 280)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    a, _ = sss("walk")
    b, _ = sss("skin", method="RANDOM_WALK_SKIN", aniso=0.8)
    c, p = sss("half", weight=0.5)
    nt = c.node_tree
    tex = nt.nodes.new("ShaderNodeTexChecker")
    tex.inputs["Scale"].default_value = 4.0
    tex.inputs["Color1"].default_value = (0.9, 0.6, 0.4, 1)
    tex.inputs["Color2"].default_value = (0.3, 0.6, 0.8, 1)
    nt.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    d, _ = sss("slab", radius=(1.0, 0.6, 0.3), scale=0.3)
    e, _ = sss("burley", method="BURLEY")
    f, _ = sss("burley_slab", method="BURLEY", radius=(1.0, 0.6, 0.3), scale=0.3)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, e, smooth=True, radius=0.7,
                 location=(0.3, 0, 1.6), segments=96, ring_count=48)
    burley_slab = T.add_object(bpy.ops.mesh.primitive_cube_add, f, location=(1.9, 0, 1.6), size=1.0)
    burley_slab.scale = (0.7, 0.08, 0.7)
    for i, mat in enumerate((a, b, c)):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, radius=0.7,
                     location=(-3.0 + 1.6 * i, 0, 0), segments=96, ring_count=48)
    slab = T.add_object(bpy.ops.mesh.primitive_cube_add, d, location=(1.9, 0, 0), size=1.0)
    slab.scale = (0.7, 0.08, 0.7)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(60), 0, math.radians(160)))
    T.add_camera(scene, (0, -9, 0.8), (math.radians(90), 0, 0), lens=45)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("sss", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Subsurface: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'sss')}")
    print("PASS" if ok else "FAIL")
