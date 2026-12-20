"""T-48 reduction: the shed's emissive roof materials (greenhouse_roof, ph_shed_roof_plastic.001:
Emission plus transparency through Light Path, Emission Sampling None), appended from the
shed file onto the roof of a closed grey room, against Cycles (tlx_testing.compare_with_cycles,
two-seed criterion). The room is lit only through the roof; the camera is inside.

    blender -b --factory-startup --python scripts/shed_roof_test.py -- <the_shed.blend> [samples] [material ...]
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
NAMES = argv[2:] or ["greenhouse_roof", "ph_shed_roof_plastic.001"]
OUT = os.path.join(T.ROOT, "build", "shed_roof")


def build(name):
    def make():
        scene = T.empty_scene(320, 240)
        T.set_world(scene, (0.6, 0.7, 0.9), 2.0)
        T.add_light(scene, "SUN", (0, 0, 10), 4.0, rotation=(math.radians(30), 0, math.radians(20)))
        with bpy.data.libraries.load(SHED, link=False) as (src, dst):
            dst.materials = [name]
        roof_mat = dst.materials[0]
        grey = T.diffuse_material("grey", (0.5, 0.5, 0.5))
        # A closed room 4 x 4 x 2.5 m without its top; the roof plane closes it.
        T.add_object(bpy.ops.mesh.primitive_cube_add, grey, size=1.0, location=(0, 0, 1.25),
                     scale=(4.0, 4.0, 2.5))
        room = bpy.context.active_object
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.object.mode_set(mode="OBJECT")
        for p in room.data.polygons:
            p.select = p.normal.z > 0.5
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.delete(type="FACE")
        bpy.ops.object.mode_set(mode="OBJECT")
        T.add_object(bpy.ops.mesh.primitive_plane_add, roof_mat, size=4.0, location=(0, 0, 2.5))
        bpy.ops.object.shade_smooth()
        bpy.context.active_object.data.uv_layers.new() if not bpy.context.active_object.data.uv_layers else None
        T.add_camera(scene, (0, -1.8, 1.2), (math.radians(80), 0, 0), lens=20)
        return scene
    return make


if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for name in NAMES:
        m = T.compare_with_cycles(name, build(name), OUT, SAMPLES)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok_all = ok_all and ok
        print(f"ROOF {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
