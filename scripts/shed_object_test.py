"""T-48 reduction: objects appended from the shed file (their own materials and transforms) into
a plain scene, against Cycles (tlx_testing.compare_with_cycles, two-seed criterion).

    bulb:   a closed grey room around the objects, lit only by their own emission
    leaves: a grey floor under a uniform grey sky, the objects seen against it
    leaves_back: the same, the sun behind the objects (translucency)

    blender -b --factory-startup --python scripts/shed_object_test.py -- <the_shed.blend> <bulb|leaves|leaves_back> [samples] <object ...>
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SHED, MODE = argv[0], argv[1]
SAMPLES = int(argv[2])
NAMES = argv[3:]
OUT = os.path.join(T.ROOT, "build", "shed_object")


def make():
    scene = T.empty_scene(320, 240)
    with bpy.data.libraries.load(SHED, link=False) as (src, dst):
        dst.objects = list(NAMES)
    lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for obj in dst.objects:
        obj.parent = None
        scene.collection.objects.link(obj)
        for c in obj.bound_box:
            p = obj.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, p))
            hi = Vector(map(max, hi, p))
    centre, size = (lo + hi) / 2, max((hi - lo).length, 0.05)
    grey = T.diffuse_material("grey", (0.5, 0.5, 0.5))
    if MODE == "bulb":
        T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
        T.add_object(bpy.ops.mesh.primitive_cube_add, grey, size=1.0, location=centre, scale=(3.0, 3.0, 3.0))
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.flip_normals()
        bpy.ops.object.mode_set(mode="OBJECT")
        dist = max(size * 3.0, 0.4)
    else:
        T.set_world(scene, (0.8, 0.8, 0.8), 1.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=50.0, location=(centre.x, centre.y, lo.z - 0.05))
        back = MODE == "leaves_back"  # the sun behind the leaves, shining toward the camera
        T.add_light(scene, "SUN", (0, 0, 10), 3.0,
                    rotation=(math.radians(60), 0, 0) if back else (math.radians(35), 0, math.radians(30)))
        dist = size * 1.4
    side = 1.0 if MODE == "leaves_back" else -1.0
    cam = centre + Vector((0.0, side * dist, dist * 0.35))
    d = centre - cam
    rot = d.to_track_quat("-Z", "Y").to_euler()
    T.add_camera(scene, tuple(cam), tuple(rot), lens=35)
    print(f"OBJ {MODE}: {len(dst.objects)} objects, bounds {tuple(round(x, 2) for x in lo)} .. {tuple(round(x, 2) for x in hi)}",
          flush=True)
    return scene


if __name__ == "__main__":
    T.register_addon()
    m = T.compare_with_cycles(MODE, make, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print(f"OBJ {MODE}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
          f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
