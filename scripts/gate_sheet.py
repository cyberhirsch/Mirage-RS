"""T-81 sheets for a speed gate: per scene, each timing render side by side (benchmark.py time
stage, Cycles too), every panel burned in with its own engine, time, GPU and commit. The Cycles
reference gets a file of its own.

    blender -b --factory-startup --python scripts/gate_sheet.py -- out_dir ref_dir scene label=time_dir ...

Writes out_dir/<scene>.png (the sheet) and out_dir/<scene>_<label>.png (each panel alone)."""

import json
import os
import re
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_burnin as B  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
OUT, REF, SCENE = os.path.abspath(args[0]), args[1], args[2]
TREES = [a.split("=", 1) for a in args[3:]]


def load(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3].astype(np.float64)
    bpy.data.images.remove(img)
    return px


os.makedirs(OUT, exist_ok=True)
with open(os.path.join(REF, f"{SCENE}.json")) as f:
    ref_info = json.load(f)
ref = np.load(os.path.join(REF, f"{SCENE}.npy")).astype(np.float64)
ref_panel = B.burn(ref, [f"Cycles ref  {ref_info['seconds']:.0f} s", ref_info.get("gpu", "card unknown"),
                       ref_info.get("commit", "Cycles (Blender)"), f"{SCENE} {ref_info['samples']} spp"])
panels = []
B.save_png([ref_panel], os.path.join(OUT, f"{SCENE}_cycles_ref.png"))
for label, folder in TREES:
    exr = next(n for n in sorted(os.listdir(folder)) if re.match(rf"{SCENE}_off\d+_\d+\.exr$", n))
    with open(os.path.join(folder, exr[:-4] + ".json")) as f:
        info = json.load(f)
    img = B.burn(load(os.path.join(folder, exr)),
                 [f"{info['engine']}  {info['median_s']:.2f} s", info["gpu"], f"{label} {info['commit']}",
                  f"{SCENE} {info['samples']} spp"])
    B.save_png([img], os.path.join(OUT, f"{SCENE}_{label}.png"))
    panels.append(img)
B.save_png(panels, os.path.join(OUT, f"{SCENE}.png"))
print(f"SHEET {os.path.join(OUT, SCENE + '.png')}", flush=True)
