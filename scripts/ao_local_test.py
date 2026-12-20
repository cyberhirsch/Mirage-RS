"""T-65: the Ambient Occlusion node's Only Local against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles. Each object emits its AO node's Color, so the image is the
occlusion itself; the floor and a wall stand close to every object:

1. a torus, Only Local: its own inner ring occludes, the floor and wall do not
2. a sphere pressed against the wall, Only Local: unoccluded
3. the same sphere without Only Local: the wall and floor occlude
4. a torus, Only Local and Inside

    blender -b --factory-startup --python scripts/ao_local_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "ao_local"))


def ao_material(name, color, local, inside=False):
    mat = T.emission_material(name, color, 1.0)
    nt = mat.node_tree
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Color"].default_value = (*color, 1.0)
    ao.inputs["Distance"].default_value = 1.5
    ao.samples = 8
    ao.only_local = local
    ao.inside = inside
    em = next(n for n in nt.nodes if n.type == "EMISSION")
    nt.links.new(ao.outputs["Color"], em.inputs["Color"])
    return mat


def build():
    scene = T.empty_scene(480, 160)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    grey = T.diffuse_material("grey", (0.5, 0.5, 0.5))
    T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=20)
    T.add_object(bpy.ops.mesh.primitive_cube_add, grey, size=1.0, location=(0, 1.1, 1.0), scale=(6, 0.2, 1))
    T.add_object(bpy.ops.mesh.primitive_torus_add, ao_material("torus_local", (0.9, 0.8, 0.6), True), smooth=True,
                 location=(-2.1, 0.3, 0.3), rotation=(math.radians(60), 0, 0), major_radius=0.5, minor_radius=0.22,
                 major_segments=96, minor_segments=32)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, ao_material("sphere_local", (0.6, 0.8, 0.9), True),
                 smooth=True, radius=0.5, location=(-0.7, 0.5, 0.5), segments=96, ring_count=48)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, ao_material("sphere_global", (0.6, 0.8, 0.9), False),
                 smooth=True, radius=0.5, location=(0.7, 0.5, 0.5), segments=96, ring_count=48)
    T.add_object(bpy.ops.mesh.primitive_torus_add, ao_material("torus_inside", (0.8, 0.9, 0.6), True, True),
                 smooth=True, location=(2.1, 0.3, 0.3), rotation=(math.radians(60), 0, 0), major_radius=0.5,
                 minor_radius=0.22, major_segments=96, minor_segments=32)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(25)))
    T.add_camera(scene, (0, -6.5, 1.4), (math.radians(82), 0, 0), lens=30)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("ao_local", build, OUT, SAMPLES)
    # G1: the mean within 2 % per channel; the block error is reported only.
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02))
    print(f"AOL ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
          f"expected {m['expected'] * 100:.3f} % (report only) | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok else "FAIL")
