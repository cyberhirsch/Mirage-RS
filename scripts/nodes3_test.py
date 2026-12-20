"""Milestone 11a: Vector Rotate and Attribute nodes against Cycles, with the two-seed
criterion of tlx_testing.compare_with_cycles. Emissive cards, direct view only:

1. Vector Rotate (Euler XYZ) of Object coordinates about a centre, into a Checker
2. Vector Rotate (axis and angle, inverted), into a Checker
3. Vector Rotate (Z axis), into a Checker
4-5. Attribute (Object) of a custom property, different on two objects sharing a material
6. Attribute (Object) 'color': the object colour
7. Attribute (Geometry) of the UV map by name, into a Checker

    blender -b --factory-startup --python scripts/nodes3_test.py -- [samples] [out_dir]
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
SAMPLES = int(argv[0]) if len(argv) > 0 else 64
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "nodes3"))


def emissive(name, make):
    mat, nt, out = new_material(name)
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(make(nt), e.inputs["Color"])
    nt.links.new(e.outputs[0], out.inputs["Surface"])
    return mat


def checker(nt, vec):
    c = nt.nodes.new("ShaderNodeTexChecker")
    c.inputs["Scale"].default_value = 3.0
    c.inputs["Color1"].default_value = (0.9, 0.5, 0.1, 1)
    c.inputs["Color2"].default_value = (0.1, 0.3, 0.8, 1)
    nt.links.new(vec, c.inputs["Vector"])
    return c.outputs["Color"]


def rotate(kind, **settings):
    def make(nt):
        coord = nt.nodes.new("ShaderNodeTexCoord")
        r = nt.nodes.new("ShaderNodeVectorRotate")
        r.rotation_type = kind
        for key, value in settings.items():
            if key in r.inputs:
                r.inputs[key].default_value = value
            else:
                setattr(r, key, value)
        nt.links.new(coord.outputs["Object"], r.inputs["Vector"])
        return checker(nt, r.outputs["Vector"])
    return make


def attribute(name, kind="OBJECT", output="Color", via_checker=False):
    def make(nt):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = kind
        a.attribute_name = name
        return checker(nt, a.outputs["Vector"]) if via_checker else a.outputs[output]
    return make


def card(mat, x, y):
    bpy.ops.mesh.primitive_plane_add(size=0.9, location=(x, 0, y), rotation=(math.radians(90), 0, 0))
    obj = bpy.context.active_object
    obj.data.materials.append(mat)
    return obj


def build():
    scene = T.empty_scene(320, 160)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    card(emissive("euler", rotate("EULER_XYZ", Rotation=(0.3, 0.5, 0.9), Center=(0.1, 0.0, 0.2))), -1.5, 0.5)
    card(emissive("axis", rotate("AXIS_ANGLE", Axis=(1.0, 1.0, 0.3), Angle=0.8, invert=True)), -0.5, 0.5)
    card(emissive("z_axis", rotate("Z_AXIS", Angle=0.6)), 0.5, 0.5)
    prop = emissive("custom", attribute("tint"))
    a = card(prop, 1.5, 0.5)
    a["tint"] = (0.9, 0.2, 0.4)
    b = card(prop, -1.5, -0.5)
    b["tint"] = 0.35
    c = card(emissive("object_colour", attribute("color")), -0.5, -0.5)
    c.color = (0.2, 0.8, 0.5, 1.0)
    d = card(emissive("uv_by_name", attribute("UVMap", "GEOMETRY", via_checker=True)), 0.5, -0.5)
    d.data.uv_layers[0].name = "UVMap"
    T.add_camera(scene, (0, -5, 0), (math.radians(90), 0, 0), ortho_scale=4.2)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("nodes3", build, OUT, SAMPLES, bounces=0)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Vector Rotate and Attribute: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'nodes3')}")
    print("PASS" if ok else "FAIL")
