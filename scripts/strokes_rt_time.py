"""NPR-2 item 5: real-time frame time at 1920 x 1080 with painted strokes off, with mNPR's
stroke shape and with the Tangent shape (subdivided Suzanne of strokes_test.py, temporal
upscale denoiser, median of 30 frames after 10).

    blender -b --factory-startup --python scripts/strokes_rt_time.py
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strokes_test as S  # noqa: E402
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import core, export, strokes  # noqa: E402

W, H = 1920, 1080
for label, shape in (("off", None), ("mNPR", "MNPR"), ("Tangent", "TANGENT")):
    scene, _ = S.build("suzanne")
    scene.mirage.npr_strokes_all_modes = True
    scene.mirage.npr_stroke_value = 0.5
    scene.mnpr_use_strokes = shape is not None
    if shape:
        scene.mirage.npr_stroke_shape = shape
    session = core.Session()
    _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
    session.set_settings(world_color=world, max_bounces=12, strokes=strokes.stroke_settings(scene))
    times = []
    for f in range(40):
        session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, denoise=2))
        if f >= 10:
            times.append(session.frame_stats()["total_ms"])
    ms = float(np.median(times))
    print(f"STROKES RT 1080p {label:8s} {ms:.1f} ms = {1000 / ms:.0f} fps", flush=True)
    session.close()
