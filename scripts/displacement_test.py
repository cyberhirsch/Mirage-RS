"""Milestone 11b: true displacement against Cycles (tlx_testing.compare_with_cycles, two-seed
criterion). Cycles moves a mesh's vertices by its material's Displacement output when the
material's Displacement method is Displacement Only or Displacement and Bump (no adaptive
subdivision: the vertices the mesh has); Mirage evaluates the same output on the GPU
(tlx_eval_displacement) and recomputes the normals.

- grid: a 160 x 160 grid, Displacement Only, height from a Wave texture (object space);
- sphere: a subdivided UV sphere, Displacement and Bump, height from a Noise texture.

    blender -b --factory-startup --python scripts/displacement_test.py -- [samples] [out_dir] [case ...]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "displacement"))
ONLY = argv[2:]


def displaced_material(name, color, method, texture, scale):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    if hasattr(mat, "displacement_method"):
        mat.displacement_method = method
    else:
        mat.cycles.displacement_method = method
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    out = nt.nodes["Material Output"]
    tex = nt.nodes.new(texture)
    if texture == "ShaderNodeTexWave":
        tex.inputs["Scale"].default_value = 3.0
        tex.inputs["Distortion"].default_value = 2.0
    else:
        tex.inputs["Scale"].default_value = 4.0
    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Scale"].default_value = scale
    disp.inputs["Midlevel"].default_value = 0.5
    nt.links.new(tex.outputs["Fac"], disp.inputs["Height"])
    nt.links.new(disp.outputs["Displacement"], out.inputs["Displacement"])
    return mat


def stage():
    scene = T.empty_scene(400, 240)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(50), 0, math.radians(30)))
    T.add_camera(scene, (0, -5, 2.6), (math.radians(64), 0, 0), lens=40)
    return scene


def grid():
    scene = stage()
    T.add_object(bpy.ops.mesh.primitive_grid_add,
                 displaced_material("waves", (0.6, 0.5, 0.4), "DISPLACEMENT", "ShaderNodeTexWave", 0.3),
                 smooth=True, x_subdivisions=160, y_subdivisions=160, size=4)
    return scene


def sphere():
    scene = stage()
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=30,
                 location=(0, 0, -1.0))
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add,
                 displaced_material("bumpy", (0.3, 0.5, 0.8), "BOTH", "ShaderNodeTexNoise", 0.25),
                 smooth=True, radius=0.9, segments=128, ring_count=64, location=(0, 0, 0))
    return scene


CASES = (("grid", grid), ("sphere", sphere))
build = sphere  # rt_parity.py

if __name__ == "__main__":
    T.register_addon()
    ok = True
    for name, build in CASES:
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles(name, build, OUT, SAMPLES)
        passed = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok = ok and passed
        print(f"DISPLACE {name:8s} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error "
              f"{m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} % | {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
