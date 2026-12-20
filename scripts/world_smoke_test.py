"""T-82: the world seen by the camera, against Cycles: a sphere under a world colour in F12 (the
two-seed criterion's mean, burned-in pair) and in real time. Seconds, once per kernel commit on each
platform: a wrong bound value showed the camera a black world on Windows alone.

    blender -b --factory-startup --python scripts/world_smoke_test.py -- [out_dir]
"""

import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

from mirage import core, export  # noqa: E402

argv = T.script_args()
OUT = os.path.abspath(argv[0] if argv else os.path.join(T.ROOT, "build", "world_smoke"))


def build():
    scene = T.empty_scene(320, 180)
    T.set_world(scene, (0.3, 0.4, 0.6), 1.0)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("grey", (0.5, 0.5, 0.5)),
                 smooth=True, radius=0.5)
    T.add_camera(scene, (0, -4, 0), (np.pi / 2, 0, 0), lens=35)
    return scene


m = T.compare_with_cycles("world_smoke", build, OUT, 64)
f12 = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02))
print(f"WORLD F12 ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | {'PASS' if f12 else 'FAIL'}", flush=True)

scene = build()
session = core.Session()
_, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
session.set_settings(world_color=world, max_bounces=12)
W, H = 320, 180
ref = np.array((0.3, 0.4, 0.6))
acc = np.zeros(3)
kw = dict(denoise=False, restir=False, radiance_cache=False)
t0 = time.time()  # the special kernel compiles in the background: wait for it
session.render_frame(W, H, core.Realtime.make(0, reset=True, **kw))
while session.frame_stats()["pipeline_bound"] == 0 and time.time() - t0 < 300:
    session.render_frame(W, H, core.Realtime.make(1, **kw))
for f in range(32):
    img = session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, **kw)).reshape(H, W, 4)
    acc += img[:8, :8, :3].mean(axis=(0, 1)) / 32
rt = bool(np.all(np.abs(acc / ref - 1.0) < 0.02))
print(f"WORLD RT corner ratio {' '.join(f'{r:.4f}' for r in acc / ref)} | {'PASS' if rt else 'FAIL'}", flush=True)
print("PASS" if f12 and rt else "FAIL")
