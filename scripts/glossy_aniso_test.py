"""T-65: Glossy BSDF anisotropy and Principled glass with Anisotropic against Cycles, with
the two-seed criterion of tlx_testing.compare_with_cycles. Smooth spheres under a sun and a
grey world (the default radial tangent):

1. Glossy BSDF, roughness 0.3, Anisotropy 0.5
2. Glossy BSDF, roughness 0.4, Anisotropy -0.6
3. Glossy BSDF, roughness 0.3, Anisotropy 0.9, Rotation 0.1
4. Principled glass (Transmission 1, roughness 0.2) with Anisotropic 0.8: isotropic in
   both, as Cycles builds its refraction lobe without a tangent

    blender -b --factory-startup --python scripts/glossy_aniso_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "glossy_aniso"))


def glossy(name, color, roughness, anisotropy, rotation=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    g = nt.nodes.new("ShaderNodeBsdfAnisotropic")  # Glossy BSDF
    g.inputs["Color"].default_value = (*color, 1.0)
    g.inputs["Roughness"].default_value = roughness
    g.inputs["Anisotropy"].default_value = anisotropy
    g.inputs["Rotation"].default_value = rotation
    nt.links.new(g.outputs[0], out.inputs["Surface"])
    return mat


def build():
    scene = T.empty_scene(480, 160)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=20)
    glass, _ = T.principled_material("glass", base_color=(0.9, 0.95, 1.0), roughness=0.2, transmission_weight=1.0,
                                     anisotropic=0.8)
    mats = [glossy("g05", (0.9, 0.7, 0.4), 0.3, 0.5), glossy("gm06", (0.6, 0.7, 0.9), 0.4, -0.6),
            glossy("g09", (0.8, 0.8, 0.8), 0.3, 0.9, 0.1), glass]
    for i, mat in enumerate(mats):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(1.4 * (i - 1.5), 0, 0.6),
                                             segments=96, ring_count=48, rotation=(0.4, 0.3, 0))
        bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.materials.append(mat)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(25)))
    T.add_camera(scene, (0, -6.5, 1.6), (math.radians(80), 0, 0), lens=30)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("glossy_aniso", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.25 * m["expected"] + 0.0002)
    print(f"GANISO ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
          f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
