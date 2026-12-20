"""Hit attributes read without a node program, against Cycles with the two-seed criterion of
tlx_testing.compare_with_cycles: a plain tangent-space normal map and a plain bump map (the
derivatives), an object-space normal map and default anisotropic tangents on rotated triangles
(world-to-object). Anchored painted strokes (rest position) have no Cycles counterpart: they
are checked by strokes_test.py, "strokes fixed to a moving object".

Only the plain bump map has been seen to fail here, on a variant that skipped its derivatives.
Tangent, object-space and anisotropic have no failing control yet: their pass proves little.

    blender -b --factory-startup --python scripts/hit_attrs_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normalmap_test as N  # noqa: E402
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "hit_attrs"))


def normal_mapped(name, img, space):
    mat, p = N.principled(name, (0.7, 0.7, 0.7), 0.3)
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.space = space
    nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], p.inputs["Normal"])
    return mat


def bumped(name, img):
    mat, p = N.principled(name, (0.7, 0.7, 0.7), 0.3)
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.04
    nt.links.new(tex.outputs["Color"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return mat


def build(case):
    """One case alone: a launch flag is per scene, so another material could hide a fault."""
    scene = T.empty_scene(256, 256)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    normal, height = N.images()
    tilt = (math.radians(70), math.radians(25), math.radians(40))
    if case == "aniso":
        mat = T.principled_material("aniso", base_color=(0.9, 0.8, 0.6), metallic=1.0, roughness=0.3, anisotropic=0.8)[0]
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, radius=1.0, rotation=tilt, segments=64,
                     ring_count=32)
    else:
        mat = bumped("bump", height) if case == "bump" else normal_mapped(case, normal, case.upper())
        T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=2.0, rotation=tilt)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(25)))
    T.add_camera(scene, (0, -5, 0), (math.radians(90), 0, 0), lens=40)
    return scene


if __name__ == "__main__":
    all_ok = True
    for case in ("tangent", "bump", "object", "aniso"):
        m = T.compare_with_cycles(f"hit_attrs_{case}", lambda: build(case), OUT, SAMPLES)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        all_ok &= ok
        print(f"HITATTRS {case} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if all_ok else "FAIL")
