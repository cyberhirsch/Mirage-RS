"""T-53: the whole-factor box path of the texture downscale (export._area_resample) gives the
same pixels as the general two-axis area resample, and is faster. CPU only, no Blender:

    python scripts/resample_test.py
"""

import os
import time

import numpy as np

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "addon", "mirage", "export.py"),
           encoding="utf-8").read()
ns = {"np": np}
exec(SRC[SRC.index("def _area_resample_axis"):SRC.index("LINEAR_SPACES")], ns)  # bpy-free part


def general(px, height, width):
    return ns["_area_resample_axis"](ns["_area_resample_axis"](px, width, 1), height, 0)


rng = np.random.default_rng(7)
ok = True
for shape, out in (((64, 64, 4), (16, 16)), ((48, 96, 4), (24, 24)), ((90, 60, 3), (30, 20)),
                   ((64, 32, 4), (64, 16)), ((50, 70, 4), (20, 30))):
    for dtype in (np.uint8, np.float32):
        px = rng.integers(0, 256, shape).astype(dtype) if dtype == np.uint8 else rng.random(shape, dtype=np.float32)
        a, b = ns["_area_resample"](px, *out), general(px, *out)
        err = float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-6))
        good = a.shape == b.shape and a.dtype == np.float32 and err < 1e-6
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} {shape} -> {out} {np.dtype(dtype).name}: max relative diff {err:.2e}")

px = rng.random((4096, 4096, 4), dtype=np.float32)
times = {}
for name, fn in (("box", ns["_area_resample"]), ("general", general)):
    best = 1e9
    for _ in range(3):
        t = time.perf_counter()
        fn(px, 1024, 1024)
        best = min(best, time.perf_counter() - t)
    times[name] = best
fast = times["box"] < times["general"]
ok &= fast
print(f"{'PASS' if fast else 'FAIL'} 4096 float32 -> 1024: box {times['box'] * 1000:.0f} ms, "
      f"general {times['general'] * 1000:.0f} ms")
print("PASS" if ok else "FAIL")
