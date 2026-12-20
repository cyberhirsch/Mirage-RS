"""Milestone 11a: the Geometry and Layer Weight nodes against Cycles, with the two-seed
criterion of tlx_testing.compare_with_cycles. Under a sun and a grey world:

1. Layer Weight Fresnel (blend 0.3) mixing Diffuse and Glossy on a smooth sphere
2. Layer Weight Facing (blend 0.75) as a ramp into Base Color on a smooth sphere
3. Layer Weight Facing against Geometry True Normal on a faceted sphere
4. Geometry Normal remapped to colour (0.5 n + 0.5) as emission
5. Geometry Backfacing choosing between two colours on a card seen from behind and one
   seen from the front
6. Geometry Position into a Noise Texture, and Incoming dotted with Normal as Roughness

    blender -b --factory-startup --python scripts/geometry_test.py -- [samples] [out_dir]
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
SAMPLES = int(argv[0]) if len(argv) > 0 else 1024
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "geometry"))


def principled(nt, out):
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return p


def mat_fresnel_weight():
    mat, nt, out = new_material("lw_fresnel")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.3
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.8, 0.3, 0.1, 1.0)
    g = nt.nodes.new("ShaderNodeBsdfGlossy")
    g.inputs["Roughness"].default_value = 0.25
    m = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Fresnel"], m.inputs["Fac"])
    nt.links.new(d.outputs[0], m.inputs[1])
    nt.links.new(g.outputs[0], m.inputs[2])
    nt.links.new(m.outputs[0], out.inputs["Surface"])
    return mat


def facing_ramp(nt, p, fac):
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.9, 0.8, 0.1, 1.0)
    ramp.color_ramp.elements[1].color = (0.1, 0.2, 0.9, 1.0)
    nt.links.new(fac, ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])


def mat_facing():
    mat, nt, out = new_material("lw_facing")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.75
    facing_ramp(nt, principled(nt, out), lw.outputs["Facing"])
    return mat


def mat_facing_true_normal():
    mat, nt, out = new_material("lw_true_normal")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.4
    nt.links.new(geo.outputs["True Normal"], lw.inputs["Normal"])
    facing_ramp(nt, principled(nt, out), lw.outputs["Facing"])
    return mat


def mat_normal_colour():
    mat, nt, out = new_material("geo_normal")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    v = nt.nodes.new("ShaderNodeVectorMath")
    v.operation = "MULTIPLY_ADD"
    v.inputs[1].default_value = (0.5, 0.5, 0.5)
    v.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], v.inputs[0])
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(v.outputs[0], e.inputs["Color"])
    nt.links.new(e.outputs[0], out.inputs["Surface"])
    return mat


def mat_backfacing():
    mat, nt, out = new_material("geo_backfacing")
    p = principled(nt, out)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    m.inputs[6].default_value = (0.1, 0.7, 0.2, 1.0)
    m.inputs[7].default_value = (0.8, 0.1, 0.5, 1.0)
    nt.links.new(geo.outputs["Backfacing"], m.inputs["Factor"])
    nt.links.new(m.outputs[2], p.inputs["Base Color"])
    return mat


def mat_position_incoming():
    mat, nt, out = new_material("geo_position")
    p = principled(nt, out)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 4.0
    nt.links.new(geo.outputs["Position"], n.inputs["Vector"])
    nt.links.new(n.outputs["Color"], p.inputs["Base Color"])
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(geo.outputs["Incoming"], dot.inputs[0])
    nt.links.new(geo.outputs["Normal"], dot.inputs[1])
    nt.links.new(dot.outputs["Value"], p.inputs["Roughness"])
    return mat


def build():
    scene = T.empty_scene(256)
    T.set_world(scene, (0.25, 0.28, 0.32), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)), size=10)

    def sphere(mat, loc, smooth=True):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.4, location=loc, segments=16, ring_count=8)
        if smooth:
            bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.materials.append(mat)

    sphere(mat_fresnel_weight(), (-1.1, 0.4, 0.4))
    sphere(mat_facing(), (0.0, 0.4, 0.4))
    sphere(mat_facing_true_normal(), (1.1, 0.4, 0.4))
    sphere(mat_normal_colour(), (-1.1, -0.7, 0.4))
    sphere(mat_position_incoming(), (1.1, -0.7, 0.4))
    back = mat_backfacing()
    for x, turn in ((-0.25, 0.0), (0.25, 180.0)):  # the second card shows the camera its back
        bpy.ops.mesh.primitive_plane_add(size=0.45, location=(x, -0.7, 0.35),
                                         rotation=(math.radians(75), 0, math.radians(turn)))
        bpy.context.active_object.data.materials.append(back)

    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(35), 0, math.radians(30)))
    T.add_camera(scene, (0, -4.4, 2.2), (math.radians(66), 0, 0), lens=35)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("geometry", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Geometry and Layer Weight: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'geometry')}")
    print("PASS" if ok else "FAIL")
