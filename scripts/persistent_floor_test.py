"""T-56 check of persistent_shed_test's floor: on a real scene (the shed), the next frame
rendered cold several times (session freed each time) and once reusing the session of the
previous frame. If reusing were stale, the reused render would differ from the cold ones
more than they differ from each other. Prints every pair: pixels above 1e-4, mean, max.
The .blend is never saved.

    blender -b <scene.blend> --python scripts/persistent_floor_test.py -- [colds]
"""

import itertools
import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
COLDS = int(argv[0]) if argv else 4
T.register_addon()
from mirage import engine  # noqa: E402

OUT = os.path.join(tempfile.gettempdir(), "mirage_persistent_floor")
os.makedirs(OUT, exist_ok=True)
scene = bpy.context.scene
scene.render.engine = "MIRAGE"
scene.render.resolution_percentage = 10
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
props = scene.mirage
props.samples = 4
props.use_adaptive_sampling = False
props.use_denoising = False


def render(tag):
    return T.render(scene, os.path.join(OUT, f"{tag}.exr"))[0]


engine.free_session()
render("previous")  # the session the reused render keeps
scene.frame_set(scene.frame_current + 1)
bpy.context.view_layer.update()
images = {"reused": render("reused")}
for k in range(COLDS):
    engine.free_session()
    images[f"cold{k}"] = render(f"cold{k}")
rows = {"cold-cold": [], "reused-cold": []}
for a, b in itertools.combinations(images, 2):
    d = np.abs(images[a] - images[b])
    px, mean, mx = int((d.max(2) > 1e-4).sum()), float(d.mean()), float(d.max())
    kind = "reused-cold" if "reused" in (a, b) else "cold-cold"
    rows[kind].append(px)
    print(f"FLOOR {a} vs {b}: pixels > 1e-4 {px}, mean {mean:.2e}, max {mx:.2e}", flush=True)
for kind, px in rows.items():
    print(f"FLOOR {kind}: pixels > 1e-4 min {min(px)}, median {int(np.median(px))}, max {max(px)}", flush=True)
