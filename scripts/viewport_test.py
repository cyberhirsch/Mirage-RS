"""Milestone 5 viewport test. Runs in a Blender window (not -b):

    blender --factory-startup --python scripts/viewport_test.py -- [out_dir]

Builds a scene, switches the 3D viewport to Rendered shading in camera view and drives
it from a timer: waits for convergence, measures edit-to-first-frame latency for several
kinds of edit, compares the viewport's camera-frame pixels with an F12 render, checks the
display colour management against a screenshot, then quits. Results go to out_dir."""

import json
import math
import os
import sys
import time

import bpy
import numpy as np
from bpy_extras.view3d_utils import location_3d_to_region_2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from mirage import engine  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "viewport"))
os.makedirs(OUT, exist_ok=True)
CONVERGED = 256
log = []
results = {}


def say(line):
    log.append(line)
    print("VIEWPORT", line, flush=True)


# --- Scene ------------------------------------------------------------------------------

def build():
    T.register_addon()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 480, 300, 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.5)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=12)
    T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, T.diffuse_material("white", (0.8, 0.8, 0.8)),
                 smooth=True, subdivisions=8, radius=0.8, location=(-1.0, 0, 0.8)).name = "heavy"
    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.4)
    T.add_object(bpy.ops.mesh.primitive_cube_add, red, size=0.8, location=(1.2, 0, 0.4)).name = "small"
    gold, _ = T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.2)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, gold, smooth=True, segments=64, ring_count=32,
                 radius=0.5, location=(0.2, 1.0, 0.5)).name = "gold"
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.emission_material("lamp", (1, 0.9, 0.7), 20.0),
                 size=0.6, location=(0.6, -1.0, 2.0)).name = "lamp"
    T.add_camera(scene, (0, -7.0, 1.6), (math.radians(82), 0, 0), lens=35)
    T.setup_mirage(scene, CONVERGED)
    scene.mirage.preview_samples = CONVERGED
    return scene


def view3d():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                return window, area, region
    raise RuntimeError("no 3D viewport")


def setup_view():
    window, area, region = view3d()
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screen_full_area()
    window, area, region = view3d()
    space = area.spaces.active
    space.overlay.show_overlays = False
    space.show_gizmo = False
    space.region_3d.view_perspective = "CAMERA"
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.view3d.view_center_camera()
    space.shading.type = "RENDERED"


def screenshot(name):
    window, area, region = view3d()
    path = os.path.join(OUT, name)
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=path)
    return path


# --- Measurements -------------------------------------------------------------------------

def camera_frame_rect():
    """Camera frame in viewport render pixels (x0, y0, x1, y1), from the scene camera corners."""
    scene = bpy.context.scene
    window, area, region = view3d()
    cam = scene.camera
    frame = [cam.matrix_world @ v for v in cam.data.view_frame(scene=scene)]
    pts = [location_3d_to_region_2d(region, area.spaces.active.region_3d, p) for p in frame]
    xs, ys = [p.x for p in pts], [p.y for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def viewport_image():
    s = engine.viewport_stats
    return s["pixels"].reshape(s["height"], s["width"], 4).copy()


def crop_to_camera(img, rect, out_w, out_h):
    """Area average of the camera frame region of the viewport image over each of
    out_w x out_h output pixels, from a bilinearly sampled summed-area table."""
    x0, y0, x1, y1 = rect
    h, w, c = img.shape
    sat = np.zeros((h + 1, w + 1, c))
    sat[1:, 1:] = img.astype(np.float64).cumsum(0).cumsum(1)

    def integral(x, y):  # integral over [0, x] x [0, y], x and y arrays in pixels
        x = np.clip(x, 0, w)
        y = np.clip(y, 0, h)
        xi = np.minimum(x.astype(int), w - 1)
        yi = np.minimum(y.astype(int), h - 1)
        fx = (x - xi)[None, :, None]
        fy = (y - yi)[:, None, None]
        a = sat[yi][:, xi]
        b = sat[yi][:, xi + 1]
        cc = sat[yi + 1][:, xi]
        d = sat[yi + 1][:, xi + 1]
        return (a * (1 - fx) + b * fx) * (1 - fy) + (cc * (1 - fx) + d * fx) * fy

    ex = x0 + np.arange(out_w + 1) * (x1 - x0) / out_w
    ey = y0 + np.arange(out_h + 1) * (y1 - y0) / out_h
    s = integral(ex, ey)
    area = ((x1 - x0) / out_w) * ((y1 - y0) / out_h)
    return (s[1:, 1:] - s[1:, :-1] - s[:-1, 1:] + s[:-1, :-1]) / area


def srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


# --- Timer-driven steps -----------------------------------------------------------------

def edits():
    scene = bpy.context.scene
    small = bpy.data.objects["small"]
    bsdf = next(n for n in bpy.data.materials["red"].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    lamp = next(n for n in bpy.data.materials["lamp"].node_tree.nodes if n.type == "EMISSION")
    heavy = bpy.data.objects["heavy"]

    def orbit():
        rv3d = view3d()[1].spaces.active.region_3d
        rv3d.view_perspective = "PERSP"
        rv3d.view_rotation.rotate(__import__("mathutils").Euler((0, 0, 0.05)))
        view3d()[1].tag_redraw()

    def edit_mesh():
        small.data.vertices[0].co.z += 0.2
        small.data.update()

    return [
        ("move cube", lambda: setattr(small, "location", (1.4, 0.3, 0.4))),
        ("move 327k-tri sphere", lambda: setattr(heavy, "location", (-1.2, 0.2, 0.8))),
        ("edit cube mesh", edit_mesh),
        ("material colour", lambda: bsdf.inputs["Base Color"].__setattr__("default_value", (0.1, 0.3, 0.8, 1))),
        ("lamp strength", lambda: lamp.inputs["Strength"].__setattr__("default_value", 40.0)),
        ("world strength", lambda: next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
         .inputs["Strength"].__setattr__("default_value", 0.8)),
        ("orbit view", orbit),
    ]


def run():
    scene = build()
    setup_view()
    state = {"phase": "converge", "t": time.perf_counter(), "edit": 0, "edits": None}
    latencies = []

    def tick():
        s = engine.viewport_stats
        now = time.perf_counter()
        if now - state["t"] > 60:
            say(f"timeout in phase {state['phase']}")
            finish()
            return None
        phase = state["phase"]
        if phase == "converge":
            if s.get("samples", 0) >= CONVERGED and s.get("draw_time", 0) > state["t"]:
                results["converge_s"] = s["draw_time"] - state["t"]
                results["viewport_size"] = (s["width"], s["height"])
                results["sample_ms"] = s["sample_ms"]
                say(f"converged: {CONVERGED} samples at {s['width']}x{s['height']} in "
                    f"{results['converge_s']:.2f} s ({s['sample_ms']:.2f} ms/sample)")
                compare_with_f12(scene)
                state["phase"], state["edits"] = "edit", edits()
                state["t"] = time.perf_counter()
            return 0.05
        if phase == "edit":
            if state["edit"] >= len(state["edits"]):
                results["latencies"] = latencies
                screenshot("viewport_after_edits.png")
                finish()
                return None
            name, fn = state["edits"][state["edit"]]
            state["pending"] = (name, time.perf_counter())
            fn()
            state["phase"] = "wait"
            return 0.01
        if phase == "wait":
            name, t_edit = state["pending"]
            first = s.get("first_sample_time", 0)
            if first > t_edit and s.get("samples", 0) >= 1:
                lat = (first - t_edit) * 1000
                exp = s.get("export_ms", 0) if s.get("update_time", 0) > t_edit else 0.0
                latencies.append({"edit": name, "first_frame_ms": lat, "export_ms": exp})
                say(f"edit '{name}': first frame {lat:.0f} ms after the edit (export {exp:.0f} ms)")
                state["edit"] += 1
                state["phase"] = "settle"
                state["t"] = time.perf_counter()
            return 0.005
        if phase == "settle":
            if s.get("samples", 0) >= 16 or now - state["t"] > 2:
                if state["edit"] == 1:
                    screenshot("viewport_progress_16.png")
                state["phase"] = "edit"
                state["t"] = time.perf_counter()
            return 0.05
        return None

    bpy.app.timers.register(tick, first_interval=1.0)


def compare_with_f12(scene):
    shot = screenshot("viewport_converged.png")
    img = viewport_image()
    rect = camera_frame_rect()
    w, h = scene.render.resolution_x, scene.render.resolution_y
    np.save(os.path.join(OUT, "viewport_linear.npy"), img.astype(np.float32))
    view = crop_to_camera(img, rect, w, h)[:, :, :3]
    f12_path = os.path.join(OUT, "f12.exr")
    scene.render.filepath = f12_path
    bpy.ops.render.render(write_still=True)
    f12_img = bpy.data.images.load(f12_path)
    f12 = np.array(f12_img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(f12_img)
    # Nearest-pixel resampling and noise: compare 8x8 block means.
    err = T.block_error(view, f12, 8)
    ratio = T.mean_ratio(view, f12)
    results["frame_rect"] = rect
    results["f12_block_error"] = err
    results["f12_ratio"] = list(ratio)
    T.save_png([view, f12, np.abs(view - f12) * 10.0], os.path.join(OUT, "viewport_vs_f12.png"))
    say(f"viewport camera frame vs F12: block error {err * 100:.2f} %, mean ratio "
        f"{ratio[0]:.4f} {ratio[1]:.4f} {ratio[2]:.4f}")

    # Colour management: the screenshot should show sRGB(viewport linear) with Standard.
    shot_img = bpy.data.images.load(shot)
    sw, sh = shot_img.size
    px = np.array(shot_img.pixels[:], dtype=np.float64).reshape(sh, sw, 4)[:, :, :3]
    bpy.data.images.remove(shot_img)
    region = view3d()[2]
    s = engine.viewport_stats
    # Screenshot covers the whole area; the window region sits at its bottom-left.
    ox, oy = region.x - view3d()[1].x, region.y - view3d()[1].y
    ys, xs = np.mgrid[0:s["height"]:7, 0:s["width"]:7]
    lin = img[ys, xs, :3]
    shown = px[np.clip(ys + oy, 0, sh - 1), np.clip(xs + ox, 0, sw - 1)]
    managed = float(np.median(np.abs(shown - srgb(lin))))
    raw = float(np.median(np.abs(shown - np.clip(lin, 0, 1))))
    results["display_error_srgb"] = managed
    results["display_error_raw"] = raw
    say(f"display: median |screen - sRGB(linear)| {managed:.4f}, |screen - linear| {raw:.4f} -> "
        + ("colour-managed" if managed < raw else "NOT colour-managed"))


def finish():
    with open(os.path.join(OUT, "viewport.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(OUT, "viewport.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=0.5)


run()
