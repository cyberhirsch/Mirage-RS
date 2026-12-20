"""T-78 (a): relative MSE of the port-timing renders (benchmark.py time stage) against the
T-12 Cycles references, the reference's own noise taken off as in the sweeps.

    blender -b --factory-startup --python scripts/port_error.py -- images_dir ref_dir scene ...
"""

import json
import os
import re
import sys

import bpy
import numpy as np

args = sys.argv[sys.argv.index("--") + 1:]
IMAGES, REF = args[0], args[1]
EPS = 0.01


def load(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    return px.astype(np.float64)


for scene in args[2:]:
    ref = np.load(os.path.join(REF, f"{scene}.npy")).astype(np.float64)
    with open(os.path.join(REF, f"{scene}.json")) as f:
        noise = json.load(f)["noise_rel_mse"]
    for name in sorted(os.listdir(IMAGES), key=lambda n: int(re.search(r"_off(\d+)_", n).group(1)) if "_off" in n else -1):
        m = re.match(rf"{scene}_off(\d+)_(\d+)\.exr$", name)
        if not m:
            continue
        img = load(os.path.join(IMAGES, name))
        err = float(np.mean((img - ref) ** 2 / (ref ** 2 + EPS))) - noise
        print(f"ERR {scene} ports_off {m.group(1)} samples {m.group(2)} rel_mse {err * 100:.4f} %", flush=True)
