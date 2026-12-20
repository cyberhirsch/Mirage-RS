"""Milestone 11b item 7: Dekal phase 2 renders more decals per material than Cycles allows.
One plane receiver carries a grid of N x N small colour decals, each its own colour, lit by
a uniform white world (a diffuse pixel shows its albedo). Dekal builds the Cycles/EEVEE
graph within its per-material budget (prefs node_budget, uniform_budget) and drops the
lowest-priority decals past it (mat["dcl_dropped"]); Mirage projects every decal natively.

Checked: Dekal drops decals at its default budget (else the test proves nothing); Mirage
shows every decal's colour at its centre (within 3 %); Cycles at the default budget, and
with "lifted" Cycles with the budget lifted (every decal in its graph), reported as the
number of decals it shows and its time.

Measured on the shuttle (2080 Ti), 16 samples at 512 x 512, Dekal's default budget keeping
102 decals:
    grid 16 (256 decals): Mirage 256/256 in 1.9 s; Cycles 102/256; lifted, Cycles 256/256 in 2.2 s
    grid 32 (1024):       Mirage 1024/1024 in 3.5 s; Cycles 102/1024; lifted, Cycles had not
                          finished after 20 minutes (stopped)
    grid 48 (2304):       Mirage 2304/2304 in 2.9 s; Cycles 102/2304

    blender -b --factory-startup --python scripts/dekal_count_test.py -- [grid] [samples] [lifted]
"""

import colorsys
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

DEKAL = os.environ.get("DEKAL_ROOT", "G:/Code/Blender/Dekal")
sys.path.insert(0, DEKAL)
import dekal as pd  # noqa: E402
from dekal import ops, prefs, receivers, sync  # noqa: E402

argv = T.script_args()
GRID = int(argv[0]) if len(argv) > 0 else 32
SAMPLES = int(argv[1]) if len(argv) > 1 else 16
LIFTED = "lifted" in argv[2:]
RES = 512
OUT = os.path.join(T.ROOT, "build", "dekal_count")
BASE = 0.5  # receiver albedo


def colours(n):
    """n distinct linear colours, none near the grey base."""
    out = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((i * 0.61803399) % 1.0, 0.75, 0.9 if i % 2 else 0.6)
        out.append((r, g, b))
    return out


def build():
    scene = T.empty_scene(RES)
    pd.register()
    T.set_world(scene, (1.0, 1.0, 1.0), 1.0)
    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = bpy.context.object
    mat, _ = T.principled_material("Recv", base_color=(BASE, BASE, BASE), roughness=1.0,
                                   specular_ior_level=0.0)  # diffuse only: a pixel is its albedo
    plane.data.materials.append(mat)
    T.add_camera(scene, (0.0, 0.0, 3.0), (0.0, 0.0, 0.0), ortho_scale=2.0)
    receivers.prepare_objects([plane])
    cols = colours(GRID * GRID)
    cell = 2.0 / GRID
    centres = []
    for j in range(GRID):
        for i in range(GRID):
            k = j * GRID + i
            img = bpy.data.images.new(f"c{k}", 8, 8, alpha=True)
            img.pixels.foreach_set((list(cols[k]) + [1.0]) * 64)
            img.pack()
            c = Vector((-1.0 + (i + 0.5) * cell, -1.0 + (j + 0.5) * cell, 0.0))
            ops.create_decal(bpy.context, c, Vector((0, 0, 1)), None, img, size=cell * 0.6)
            centres.append(((i + 0.5) / GRID, (j + 0.5) / GRID))
    bpy.context.view_layer.update()
    sync.sync()
    return scene, mat, cols, centres


def linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def shown(img, cols, centres):
    """Decals whose centre pixel shows their colour (sRGB images, decoded) within 3 %."""
    h, w, _ = img.shape
    for (u, v), c in list(zip(centres, cols))[:3]:
        print("DEKALCOUNT probe", np.round(img[int(v * h), int(u * w)], 4), "expected", np.round(linear(c), 4),
              "edge", np.round(img[int(v * h), int((u - 0.5 / GRID) * w) + 1], 4), flush=True)
    ok = 0
    for (u, v), c in zip(centres, cols):
        px = img[int(v * h), int(u * w)]
        ok += bool(np.all(np.abs(px - linear(c)) <= 0.03 * np.maximum(linear(c), 0.05)))
    return ok


def run(scene, engine, label):
    path = os.path.join(OUT, f"{label}.exr")
    if engine == "CYCLES":
        T.setup_cycles(scene, SAMPLES)
    else:
        T.setup_mirage(scene, SAMPLES)
    t0 = time.perf_counter()
    try:
        img, _ = T.render(scene, path)
    except Exception as e:  # noqa: BLE001 - Cycles may fail on the lifted budget
        return None, time.perf_counter() - t0, str(e)
    return img, time.perf_counter() - t0, ""


if __name__ == "__main__":
    scene, mat, cols, centres = build()
    n = GRID * GRID
    dropped = int(mat.get("dcl_dropped", 0))
    print(f"DEKALCOUNT decals {n}, in Dekal's graph {int(mat.get('dcl_decals', 0))}, dropped {dropped}", flush=True)
    m, ms, _ = run(scene, "MIRAGE", "mirage")
    k_m = shown(m, cols, centres)
    c, cs, err = run(scene, "CYCLES", "cycles_budget")
    k_c = shown(c, cols, centres) if c is not None else 0
    print(f"DEKALCOUNT Mirage shows {k_m}/{n} ({ms:.1f} s) | Cycles at Dekal's budget shows {k_c}/{n} "
          f"({cs:.1f} s) {err}", flush=True)
    c2 = None
    if LIFTED:  # every decal in Cycles' graph; from about 1,000 decals Cycles takes too long to report
        prefs._Defaults.node_budget = prefs._Defaults.uniform_budget = 10 ** 7
        sync.sync()
        print(f"DEKALCOUNT lifted budget: in Dekal's graph {int(mat.get('dcl_decals', 0))}, "
              f"dropped {int(mat.get('dcl_dropped', 0))}", flush=True)
        c2, cs2, err2 = run(scene, "CYCLES", "cycles_all")
        k_c2 = shown(c2, cols, centres) if c2 is not None else 0
        print(f"DEKALCOUNT Cycles with every decal shows {k_c2}/{n} ({cs2:.1f} s) {err2}", flush=True)
    imgs = [x for x in (m, c, c2) if x is not None]
    T.save_png(imgs, os.path.join(OUT, "dekal_count.png"))
    passed = dropped > 0 and k_m == n
    print("PASS" if passed else "FAIL")
