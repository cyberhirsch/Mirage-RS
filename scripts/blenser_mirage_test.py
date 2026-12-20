"""Milestone 8.2 (T-08b): the blenser add-on with Mirage as the engine. Runs in a Blender
window (not -b), because Ghosts & Glow looks for an Image Editor:

    blender --factory-startup --python scripts/blenser_mirage_test.py -- out_dir blenser_dir [lens_id]

blenser_dir: a blenser package to import (lenses, prescriptions and core included).
Applies a lens with blenser.use_lens while Mirage is the engine, checks that Mirage stays,
renders F12, checks that the Combined pass is linear float with lights above 1.0, then
runs Ghosts & Glow (blenser.render_post) and measures what the ghosts added. Quits."""

import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
import blenser_sweep as S  # noqa: E402

args = [a for a in T.script_args() if not a.startswith("--")]
OUT = os.path.abspath(args[0])
BLENSER_DIR = os.path.abspath(args[1])
LENS = args[2] if len(args) > 2 else "agfa_solagon_50_f2_us2745315_ex1"
os.makedirs(OUT, exist_ok=True)
log, results = [], {}


def say(line):
    log.append(line)
    print("BLENSER", line, flush=True)


def finish():
    with open(os.path.join(OUT, "blenser_mirage.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(OUT, "blenser_mirage.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=0.5)


def image_rgb(img):
    w, h = img.size
    return np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]


def run():
    T.register_addon()
    sys.path.insert(0, os.path.dirname(BLENSER_DIR))
    blenser = __import__(os.path.basename(BLENSER_DIR))
    blenser.register()
    scene = S.build_scene((480, 300), fresh=False)
    # A small, very bright lamp in view, for the ghosts to start from.
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.emission_material("bulb", (1.0, 0.95, 0.85), 2000.0),
                 radius=0.08, location=(1.6, 1.0, 1.9))
    scene.render.engine = "MIRAGE"
    scene.mirage.mode = "RS"
    scene.mirage.samples = 128
    scene.mirage.use_denoising = False
    with bpy.context.temp_override(camera=scene.camera.data):
        result = bpy.ops.blenser.use_lens(lens_id=LENS)
    cam = scene.camera.data
    results["use_lens"] = list(result)
    results["engine_after_use_lens"] = scene.render.engine
    results["camera"] = dict(type=cam.type, mode=cam.custom_mode, lens=cam.blenser_lens)
    say(f"use_lens {LENS}: {result}; engine now {scene.render.engine}; camera {cam.type} "
        f"{cam.custom_mode} {cam.blenser_lens}")

    path = os.path.join(OUT, "f12.exr")
    scene.render.filepath = path
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    clean = image_rgb(img)
    results["f12"] = dict(float_buffer=img.is_float, depth=img.depth, max=float(clean.max()),
                          mean=float(clean.mean()), above_20=int((clean.max(axis=2) > 20.0).sum()))
    bpy.data.images.remove(img)
    say(f"F12: float {results['f12']['float_buffer']} ({results['f12']['depth']} bit), max {clean.max():.1f}, "
        f"{results['f12']['above_20']} pixels above the 20.0 light threshold")
    T.save_png([clean], os.path.join(OUT, "f12.png"))

    scene.blenser_post.ghosts = 3.0
    scene.blenser_post.quality = "DRAFT"
    result = bpy.ops.blenser.render_post()
    post = bpy.data.images.get("blenser post")
    results["render_post"] = list(result)
    if post is None:
        say(f"render_post {result}: no 'blenser post' image")
    else:
        ghosts = image_rgb(post)
        added = np.clip(ghosts - clean, 0, None)
        # Ghosts land away from the light: count added light outside the bright pixels.
        away = clean.max(axis=2) < 5.0
        results["ghosts"] = dict(added_mean=float(added.mean()), added_away_mean=float(added[away].mean()),
                                 pixels_brightened=float((added.max(axis=2) > 0.01).mean()))
        say(f"render_post {result}: ghosts added mean {added.mean():.4f}; away from the lights "
            f"{added[away].mean():.4f}; {results['ghosts']['pixels_brightened'] * 100:.1f} % of pixels brightened "
            f"by more than 0.01")
        T.save_png([clean, ghosts, added * 10.0], os.path.join(OUT, "ghosts_strip.png"))
    finish()


def start():
    try:
        run()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        say(f"error: {type(e).__name__}: {e}")
        finish()


bpy.app.timers.register(start, first_interval=1.0)
bpy.app.timers.register(lambda: finish() and None, first_interval=900.0)  # safety net
