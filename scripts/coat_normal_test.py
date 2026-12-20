"""T-65: Principled Coat Normal against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles. Smooth spheres under a sun and a grey world:

1. clear coat (roughness 0.05) bumped by noise over a smooth red base
2. smooth coat (Coat Normal from the Geometry node) over a base bumped by noise
3. tinted coat 0.6 (roughness 0.2) with its own bump, the base bumped differently
4. coat over metal, Coat Normal from a Normal Map node fed by noise (Tangent space)
5. sheen with a half-weight coat bumped by noise: the sheen's normal lies between the two

    blender -b --factory-startup --python scripts/coat_normal_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "coat_normal"))


def bump(mat, scale, strength):
    nt = mat.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = strength
    nt.links.new(noise.outputs["Fac"], b.inputs["Height"])
    return b.outputs["Normal"]


def normal_map(mat, scale):
    nt = mat.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    mix = nt.nodes.new("ShaderNodeMix")  # colour around (0.5, 0.5, 1): a gentle tangent-space tilt
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = 0.6
    mix.inputs[6].default_value = (0.5, 0.5, 1.0, 1.0)
    nt.links.new(noise.outputs["Color"], mix.inputs[7])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(mix.outputs[2], nm.inputs["Color"])
    return nm.outputs["Normal"]


def materials():
    out = []
    mat, p = T.principled_material("coat_bumped", base_color=(0.8, 0.1, 0.1), roughness=0.5,
                                   coat_weight=1.0, coat_roughness=0.05)
    mat.node_tree.links.new(bump(mat, 12.0, 1.0), p.inputs["Coat Normal"])
    out.append(mat)
    mat, p = T.principled_material("base_bumped", base_color=(0.1, 0.3, 0.7), roughness=0.4,
                                   coat_weight=1.0, coat_roughness=0.05)
    mat.node_tree.links.new(bump(mat, 10.0, 0.8), p.inputs["Normal"])
    geo = mat.node_tree.nodes.new("ShaderNodeNewGeometry")
    mat.node_tree.links.new(geo.outputs["Normal"], p.inputs["Coat Normal"])
    out.append(mat)
    mat, p = T.principled_material("tinted", base_color=(0.2, 0.6, 0.3), roughness=0.6, coat_weight=0.6,
                                   coat_roughness=0.2, coat_ior=1.6, coat_tint=(0.9, 0.5, 0.2))
    mat.node_tree.links.new(bump(mat, 6.0, 0.5), p.inputs["Normal"])
    mat.node_tree.links.new(bump(mat, 15.0, 1.0), p.inputs["Coat Normal"])
    out.append(mat)
    mat, p = T.principled_material("metal_mapped", base_color=(0.9, 0.7, 0.4), metallic=1.0, roughness=0.35,
                                   coat_weight=1.0, coat_roughness=0.1)
    mat.node_tree.links.new(normal_map(mat, 8.0), p.inputs["Coat Normal"])
    out.append(mat)
    mat, p = T.principled_material("sheen_on_coat", base_color=(0.1, 0.1, 0.4), roughness=0.6, coat_weight=0.5,
                                   coat_roughness=0.3)
    p.inputs["Sheen Weight"].default_value = 1.0
    p.inputs["Sheen Roughness"].default_value = 0.4
    p.inputs["Sheen Tint"].default_value = (1.0, 0.8, 0.5, 1.0)
    mat.node_tree.links.new(bump(mat, 9.0, 1.0), p.inputs["Coat Normal"])
    out.append(mat)
    return out


def build():
    scene = T.empty_scene(480, 160)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=20)
    mats = materials()
    for i, mat in enumerate(mats):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(1.4 * (i - 1.5), 0, 0.6),
                                             segments=96, ring_count=48, rotation=(0.4, 0.3, 0))
        bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.materials.append(mat)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(25)))
    T.add_camera(scene, (0, -6.5, 1.6), (math.radians(80), 0, 0), lens=30)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("coat_normal", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.25 * m["expected"] + 0.0002)
    print(f"COATN ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
          f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
