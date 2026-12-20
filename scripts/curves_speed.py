"""Milestone 11b: hair speed, native curves against tessellated tubes (curves.NATIVE_CURVES),
in RT (Session.render_frame, viewport defaults) and RS (render_samples), on curves_render_test's
hair scene. Median frame time over 60 frames after 10 warm-up frames.

    blender -b --factory-startup --python scripts/curves_speed.py
"""

import os
import statistics
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
import curves_render_test as C  # noqa: E402

T.register_addon()
from mirage import core, curves, export  # noqa: E402

W, H = 960, 540


def timed(native, shape):
    curves.NATIVE_CURVES = native
    scene = C.hair()
    scene.cycles_curves.shape = shape
    depsgraph = bpy.context.evaluated_depsgraph_get()
    session = core.Session()
    _, _, world = export.export_scene(session, depsgraph)
    session.set_settings(world_color=world, max_bounces=4, seed=0)
    rt = []
    for f in range(70):
        t0 = time.perf_counter()
        session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, max_bounces=4))
        if f >= 10:
            rt.append(time.perf_counter() - t0)
    session.render_samples(W, H, 0, 8)
    t0 = time.perf_counter()
    session.render_samples(W, H, 0, 64)
    rs = time.perf_counter() - t0
    session.close()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()
    return statistics.median(rt) * 1000.0, rs


for shape in ("RIBBONS", "THICK"):
    for native in (True, False):
        rt, rs = timed(native, shape)
        print(f"HAIRSPEED {shape:7s} {'native' if native else 'tubes '}: RT {rt:.2f} ms/frame, RS 64 spp {rs:.2f} s",
              flush=True)
