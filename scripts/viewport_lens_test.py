"""Milestone 8.2: the RS viewport's camera view runs a blenser lens shader. Runs in a
Blender window (not -b):

    blender --factory-startup --python scripts/viewport_lens_test.py -- [out_dir] [lens_id ...]

For each lens: the milestone 7 scene with the lens applied, Rendered shading in camera
view, waits for 256 samples, then compares the camera-frame pixels with two F12 renders
(seeds 1 and 2): the viewport-F12 block error must be within 1.5 times the F12 seed-to-seed
block error. Saves screenshots and a strip (viewport, F12, difference x10), then quits."""

import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
import blenser_sweep as S  # noqa: E402

_vt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewport_test.py")
_ns = {"__file__": _vt, "__name__": "viewport_lens"}
exec(open(_vt).read().split("def run():")[0], _ns)  # helpers only: view3d, camera_frame_rect, crop
view3d, screenshot, camera_frame_rect, crop_to_camera, viewport_image = (
    _ns[n] for n in ("view3d", "screenshot", "camera_frame_rect", "crop_to_camera", "viewport_image"))
from mirage import engine  # noqa: E402

args = [a for a in T.script_args() if not a.startswith("--")]
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "viewport_lens"))
LENSES = args[1:] or ["agfa_solagon_50_f2_us2745315_ex1", "canon_ef_15_f28_fisheye_jps6317421",
                      "cooke_anamorphic_i_40_us10078201"]
CONVERGED = 256
os.makedirs(OUT, exist_ok=True)
_ns["OUT"] = OUT
log, results = [], {}


def say(line):
    log.append(line)
    print("VIEWLENS", line, flush=True)


def setup(lens_id):
    T.register_addon()
    with open(os.path.join(S.BLENSER, "catalogue.json"), encoding="utf-8") as f:
        e = next(x for x in json.load(f) if x["id"] == lens_id)
    scene = S.build_scene((480, 300), fresh=False)
    S.apply_lens(scene.camera.data, e)
    scene.render.engine = "MIRAGE"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    scene.mirage.mode = "RS"
    scene.mirage.samples = CONVERGED
    scene.mirage.preview_samples = CONVERGED
    scene.mirage.use_denoising = False
    scene.mirage.use_viewport_denoising = False
    window, area, region = view3d()
    space = area.spaces.active
    space.overlay.show_overlays = False
    space.show_gizmo = False
    space.region_3d.view_perspective = "CAMERA"
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.view3d.view_center_camera()
    space.shading.type = "RENDERED"
    return scene


def f12(scene, seed):
    path = os.path.join(OUT, f"f12_{seed}.exr")
    scene.mirage.seed = seed
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    return px


def compare(scene, lens_id):
    shot = screenshot(f"{lens_id}_viewport.png")
    img = viewport_image()
    rect = camera_frame_rect()
    w, h = scene.render.resolution_x, scene.render.resolution_y
    view = crop_to_camera(img, rect, w, h)[:, :, :3]
    a, b = f12(scene, 1), f12(scene, 2)
    err = T.block_error(view, a, 8)
    noise = T.block_error(b, a, 8)
    ok = err <= 1.5 * noise + 0.002
    results[lens_id] = dict(block_error=err, f12_seed_error=noise, ratio=list(T.mean_ratio(view, a)),
                            samples=engine.viewport_stats.get("samples"), ok=bool(ok), screenshot=shot)
    T.save_png([view, a, np.abs(view - a) * 10.0], os.path.join(OUT, f"{lens_id}_viewport_vs_f12.png"))
    say(f"{lens_id}: viewport vs F12 block error {err * 100:.2f} %, F12 seed 1 vs 2 {noise * 100:.2f} % "
        f"-> {'PASS' if ok else 'FAIL'}")


def finish():
    with open(os.path.join(OUT, "viewport_lens.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(OUT, "viewport_lens.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=0.5)


def run():
    state = {"i": 0, "t": time.perf_counter(), "scene": setup(LENSES[0])}

    def tick():
        s = engine.viewport_stats
        if time.perf_counter() - state["t"] > 300:
            say(f"{LENSES[state['i']]}: timeout at {s.get('samples', 0)} samples")
            finish()
            return None
        if s.get("samples", 0) >= CONVERGED and s.get("draw_time", 0) > state["t"]:
            say(f"{LENSES[state['i']]}: {CONVERGED} samples at {s['width']}x{s['height']} in "
                f"{s['draw_time'] - state['t']:.1f} s")
            compare(state["scene"], LENSES[state["i"]])
            state["i"] += 1
            if state["i"] >= len(LENSES):
                finish()
                return None
            state["scene"] = setup(LENSES[state["i"]])
            state["t"] = time.perf_counter()
        return 0.1

    bpy.app.timers.register(tick, first_interval=2.0)
    # Safety net: quit whatever happens.
    bpy.app.timers.register(lambda: finish() and None, first_interval=1200.0)


run()
