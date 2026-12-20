"""T-59: the real-time view keeps rendering while a specialised pipeline compiles.

    OPTIX_CACHE_MAXSIZE=0 blender -b --factory-startup --python scripts/specialize_test.py

Cornell in real time with no section plane (the pipeline compiles section planes out),
then a plane switched on: the next frames must render at once with the generic pipeline
(G3: first frame within 50 ms of the edit) and match an F12 render with the plane; once
the background compile is done, frames keep matching. Run with the OptiX disk cache off,
or the compile is a cache hit and the wait it guards against does not happen.
"""
import os
import sys
import time

import bpy  # noqa: F401
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from mirage import core, export  # noqa: E402


def build_cornell():
    """The milestone 6 Cornell box (as scripts/realtime_smoke.py)."""
    M6 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "milestone6_tests.py")
    ns = {"__file__": M6}
    src = open(M6).read()
    exec(src.split("def read_exr")[0].replace("TESTS = args[1:]", "TESTS = []"), ns)
    exec("def build_cornell" + src.split("def build_cornell")[1].split("def adaptive")[0], ns)
    return ns["build_cornell"](256)

FIRST_FRAME_MS = 50.0
W = H = 256
PLANE = (0.0, 0.0, 1.0, -0.5)  # cuts away the box above z = 0.5

scene = build_cornell()
depsgraph = bpy.context.evaluated_depsgraph_get()
session = core.Session()
_, _, world = export.export_scene(session, depsgraph)


def settings(planes):
    session.set_settings(world_color=world, max_bounces=12, clip_planes=planes)


def frames(n, first):
    times, bound, acc = [], [], np.zeros((H, W, 3))
    for f in range(first, first + n):
        t0 = time.perf_counter()
        img = session.render_frame(W, H, core.Realtime.make(f, reset=f == first, denoise=False, restir=False,
                                                            radiance_cache=False))
        times.append((time.perf_counter() - t0) * 1000.0)
        bound.append(session.frame_stats()["pipeline_bound"])
        acc += img.reshape(H, W, 4)[:, :, :3]
    return times, bound, acc / n


def until_special(first, seconds=240.0):
    """Frames until the pipeline compiled in the background is in use; seconds waited."""
    t0 = time.time()
    while time.time() - t0 < seconds:
        _, bound, _ = frames(5, first)
        if bound[-1] != 0:
            return time.time() - t0
    return None


settings((PLANE,))
ref = session.render_samples(W, H, 0, 1024).reshape(H, W, 4)[:, :, :3]  # F12 may wait for its compile
settings(())
frames(4, 0)
waited = until_special(10)
print(f"SPECIALIZE no plane: special pipeline after {waited} s", flush=True)
settings((PLANE,))
times, bound, img = frames(64, 1000)
print(f"SPECIALIZE plane on: first frame {times[0]:.1f} ms (limit {FIRST_FRAME_MS:.0f}), slowest {max(times):.1f} ms, "
      f"median {np.median(times):.1f} ms, pipelines {sorted(set(hex(b) for b in bound))}", flush=True)
ratio_generic = img.mean() / ref.mean()
waited2 = until_special(2000)
times2, bound2, img2 = frames(64, 3000)
ratio_special = img2.mean() / ref.mean()
print(f"SPECIALIZE special pipeline after {waited2} s: {sorted(set(hex(b) for b in bound2))}, "
      f"median {np.median(times2):.1f} ms | mean ratio generic {ratio_generic:.4f}, special {ratio_special:.4f}",
      flush=True)
ok = (waited is not None and waited2 is not None and max(times) <= FIRST_FRAME_MS and all(b != 0 for b in bound2)
      and abs(ratio_generic - 1) < 0.02 and abs(ratio_special - 1) < 0.02)
print("SPECIALIZE", "PASS" if ok else "FAIL", flush=True)
