"""T-48 reduction: the shed's world (an HDRI in a node group, Generated coordinates through a
Mapping rotated by the group's Rotation input, Strength 8), appended from the shed file, lighting
a closed grey box through one small opening in its roof, against Cycles
(tlx_testing.compare_with_cycles, two-seed criterion). Cases: the shed's rotation, no rotation,
and a lit open box (the world seen widely).

    blender -b --factory-startup --python scripts/world_gap_test.py -- <the_shed.blend> [samples] [case ...]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SHED = argv[0]
SAMPLES = int(argv[1]) if len(argv) > 1 else 512
ONLY = argv[2:]
OUT = os.path.join(T.ROOT, "build", "world_gap")


def build(rotation=None, hole=0.4, closed=True):
    def make():
        scene = T.empty_scene(320, 240)
        with bpy.data.libraries.load(SHED, link=False) as (src, dst):
            dst.worlds = ["goegap"]
        world = dst.worlds[0]
        scene.world = world
        if rotation is not None:
            for n in world.node_tree.nodes:
                if n.type == "GROUP" and "Rotation" in n.inputs:
                    n.inputs["Rotation"].default_value = rotation
        grey = T.diffuse_material("grey", (0.5, 0.5, 0.5))
        # A box 4 x 4 x 2.5 m seen from inside; its top replaced by a roof with a square hole.
        T.add_object(bpy.ops.mesh.primitive_cube_add, grey, size=1.0, location=(0, 0, 1.25), scale=(4.0, 4.0, 2.5))
        room = bpy.context.active_object
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.object.mode_set(mode="OBJECT")
        for p in room.data.polygons:
            p.select = p.normal.z > 0.5
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.delete(type="FACE")
        bpy.ops.object.mode_set(mode="OBJECT")
        if closed:
            h = hole / 2.0
            for (x0, x1, y0, y1) in ((-2, 2, h, 2), (-2, 2, -2, -h), (-2, -h, -h, h), (h, 2, -h, h)):
                T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=1.0,
                             location=((x0 + x1) / 2, (y0 + y1) / 2, 2.5), scale=(x1 - x0, y1 - y0, 1.0))
        T.add_camera(scene, (0, -1.8, 1.2), (math.radians(80), 0, 0), lens=18)
        return scene
    return make


CASES = (
    ("gap_shed_rotation", build()),
    ("gap_no_rotation", build(rotation=0.0)),
    ("open_shed_rotation", build(closed=False)),
)

if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for name, make in CASES:
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles(name, make, OUT, SAMPLES)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok_all = ok_all and ok
        print(f"WORLD {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
