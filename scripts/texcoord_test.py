"""T-60: Texture Coordinate outputs against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles. Emissive objects, direct view only:

1. Generated on a rotated, non-uniformly scaled cube (its own bounds)
2. Generated (unlinked texture vector) into a Checker on Suzanne, offset from her origin
3. Camera coordinates, remapped into colour
4. Reflection, remapped into colour, on a sphere
5. Object coordinates of a rotated, scaled Empty into a Checker
6. Normal (object space) on a rotated, non-uniformly scaled sphere

    blender -b --factory-startup --python scripts/texcoord_test.py -- [samples] [out_dir]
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
SAMPLES = int(argv[0]) if len(argv) > 0 else 128
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "texcoord"))


def emissive(name, make):
    mat, nt, out = new_material(name)
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(make(nt), e.inputs["Color"])
    nt.links.new(e.outputs[0], out.inputs["Surface"])
    return mat


def remap(nt, sock, scale=0.5, offset=0.5):
    m = nt.nodes.new("ShaderNodeVectorMath")
    m.operation = "MULTIPLY_ADD"
    m.inputs[1].default_value = (scale,) * 3
    m.inputs[2].default_value = (offset,) * 3
    nt.links.new(sock, m.inputs[0])
    return m.outputs[0]


def texco(nt, output, obj=None):
    t = nt.nodes.new("ShaderNodeTexCoord")
    t.object = obj
    return t.outputs[output]


def checker(nt, vec=None, scale=4.0):
    c = nt.nodes.new("ShaderNodeTexChecker")
    c.inputs["Scale"].default_value = scale
    c.inputs["Color1"].default_value = (0.9, 0.5, 0.1, 1)
    c.inputs["Color2"].default_value = (0.1, 0.3, 0.8, 1)
    if vec is not None:
        nt.links.new(vec, c.inputs["Vector"])
    return c.outputs["Color"]


def place(op, mat, **kw):
    op(**kw)
    obj = bpy.context.active_object
    obj.data.materials.append(mat)
    return obj


def build():
    scene = T.empty_scene(320, 200)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    cube = place(bpy.ops.mesh.primitive_cube_add, emissive("generated", lambda nt: texco(nt, "Generated")),
                 size=1.0, location=(-2.2, 0, 0.8), rotation=(0.3, 0.5, 0.2))
    cube.scale = (1.0, 0.5, 0.3)
    monkey = place(bpy.ops.mesh.primitive_monkey_add, emissive("generated_checker", lambda nt: checker(nt)),
                   size=1.0, location=(0, 0, 0.8))
    monkey.data.transform(__import__("mathutils").Matrix.Translation((0.3, 0.0, 0.2)))
    place(bpy.ops.mesh.primitive_plane_add, emissive("camera", lambda nt: remap(nt, texco(nt, "Camera"), 0.2)),
          size=1.2, location=(2.2, 0, 0.8), rotation=(math.radians(90), 0, 0))
    bpy.ops.object.empty_add(location=(0.5, 0, 0.3), rotation=(0.4, 0.2, 0.7))
    empty = bpy.context.active_object
    empty.scale = (0.6, 1.3, 1.0)
    place(bpy.ops.mesh.primitive_plane_add, emissive("object_empty", lambda nt: checker(nt, texco(nt, "Object", empty), 2.0)),
          size=1.2, location=(-2.2, 0, -0.8), rotation=(math.radians(90), 0, 0))
    place(bpy.ops.mesh.primitive_uv_sphere_add, emissive("reflection", lambda nt: remap(nt, texco(nt, "Reflection"))),
          radius=0.6, location=(0, 0, -0.8))
    bpy.ops.object.shade_smooth()
    sphere = place(bpy.ops.mesh.primitive_uv_sphere_add, emissive("normal", lambda nt: remap(nt, texco(nt, "Normal"))),
                   radius=0.6, location=(2.2, 0, -0.8), rotation=(0.5, 0.9, 0.1))
    bpy.ops.object.shade_smooth()
    sphere.scale = (1.0, 0.6, 1.3)
    T.add_camera(scene, (0, -7, 0), (math.radians(90), 0, 0), lens=40)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("texcoord", build, OUT, SAMPLES, bounces=0)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Texture Coordinate: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'texcoord')}")
    print("PASS" if ok else "FAIL")
