"""Export time with and without the cross-render mesh cache, on a static heavy mesh.

    blender -b --factory-startup --python scripts/cache_timing.py -- [subdivisions]
"""

import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from mirage import engine, export  # noqa: E402

args = T.script_args()
level = int(args[0]) if args else 8

scene = T.empty_scene(64)
T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, T.diffuse_material("m", (0.5, 0.5, 0.5)),
             subdivisions=level, radius=1.0)
T.add_camera(scene, (0, -5, 0), (1.5708, 0, 0))
depsgraph = bpy.context.evaluated_depsgraph_get()

engine.free_session()
session = engine.get_session()
times = []
for _ in range(3):
    t0 = time.perf_counter()
    stats, _, _ = export.export_scene(session, depsgraph)
    times.append(time.perf_counter() - t0)
    print("TIMING", f"{times[-1]:.3f} s", stats)
print(f"TIMING cold {times[0]:.3f} s, warm {min(times[1:]):.3f} s")
