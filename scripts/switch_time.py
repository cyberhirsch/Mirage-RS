"""T-80: time from choosing a renderer to the first pixels in a Blender window (not -b).

    blender --factory-startup build/factory.blend --python scripts/switch_time.py -- out_dir [--rounds N]

Builds a small scene of several materials, sets the viewport to Rendered shading under
Workbench, then switches: Workbench -> Mirage RS -> RT -> RS -> Cycles -> Mirage RS, N rounds
in the same Blender session. Each step's time runs from the switch to the first redraw whose
pixel at the viewport centre comes from the new renderer (Mirage: its own draw record; Cycles:
the centre pixel changes and is lit). Mirage's share is split by wrapping core.Session:
session creation (context, PTX load, generic module), export, the first render call
(specialised module, upload, first launch). TLX_OPTIX_LOG=1 adds the per-module compile times
to stderr. The OptiX cache is wherever OPTIX_CACHE_PATH points (cold = an empty folder).
Writes out_dir/switch_time.json and a burned-in screenshot per step."""

import json
import os
import sys
import time

import bpy
import gpu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
t_import = time.perf_counter()
os.environ["TLX_COMPILE_WAIT"] = "0"  # as in a user's session, not as in the tests
import tlx_testing as T  # noqa: E402
import tlx_burnin  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args and not args[0].startswith("--") else os.path.join(T.ROOT, "build", "switch"))
ROUNDS = int(args[args.index("--rounds") + 1]) if "--rounds" in args else 2
STEP_TIMEOUT = 420.0
os.makedirs(OUT, exist_ok=True)
results = dict(gpu=tlx_burnin.gpu_name(), commit=tlx_burnin.commit(),
               optix_cache=os.environ.get("OPTIX_CACHE_PATH", "default"), steps=[])


def say(line):
    print("SWITCH", line, flush=True)


# --- Mirage's phases: wrap the session ----------------------------------------------

from mirage import core, engine  # noqa: E402

phases = []  # (name, start, seconds), in order
_orig_init, _orig_samples, _orig_frame = core.Session.__init__, core.Session.render_samples, \
    core.Session.render_frame_pinned


def _init(self, *a, **k):
    t0 = time.perf_counter()
    _orig_init(self, *a, **k)
    self._tlx_first = True
    phases.append(("session", t0, time.perf_counter() - t0))


def _wrap_first(orig, name):
    def call(self, *a, **k):
        if not getattr(self, "_tlx_first", False):
            return orig(self, *a, **k)
        self._tlx_first = False
        t0 = time.perf_counter()
        out = orig(self, *a, **k)
        phases.append((name, t0, time.perf_counter() - t0))
        return out
    return call


core.Session.__init__ = _init
core.Session.render_samples = _wrap_first(_orig_samples, "first_render")
core.Session.render_frame_pinned = _wrap_first(_orig_frame, "first_frame")


# --- Scene and view -------------------------------------------------------------------

def build():
    T.register_addon()
    results["import_register_s"] = time.perf_counter() - t_import
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1280, 720, 100
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=12)
    mats = [T.principled_material("plastic", base_color=(0.9, 0.85, 0.8), roughness=0.4)[0],
            T.principled_material("gold", base_color=(1.0, 0.77, 0.34), metallic=1.0, roughness=0.2)[0],
            T.principled_material("glass", transmission_weight=1.0, roughness=0.0)[0],
            T.principled_material("coat", base_color=(0.2, 0.4, 0.8), coat_weight=1.0, roughness=0.5)[0]]
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mats[0], smooth=True, radius=0.9, location=(0, 0, 0.9),
                 segments=64, ring_count=32)
    for i, m in enumerate(mats[1:]):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, m, smooth=True, radius=0.5,
                     location=(-1.8 + 1.8 * i, 1.6, 0.5), segments=64, ring_count=32)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(0.7, 0, 0.4))
    T.add_camera(scene, (0, -6, 2.2), (1.22, 0, 0), lens=35)
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.cycles.samples = 1024
    scene.cycles.preview_samples = 1024
    return scene


def view3d():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                return window, area, next(r for r in area.regions if r.type == "WINDOW")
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
    say(f"viewport region {region.width} x {region.height}")


# The centre pixel of every viewport redraw, read after the engine drew.
centre = {"value": None, "time": 0.0}


def _post_pixel():
    region = bpy.context.region
    fb = gpu.state.active_framebuffer_get()
    px = fb.read_color(region.width // 2, region.height // 2, 1, 1, 4, 0, "FLOAT")
    px.dimensions = 4
    centre["value"] = tuple(px[:3])
    centre["time"] = time.perf_counter()


def screenshot(name):
    window, area, region = view3d()
    path = os.path.join(OUT, name)
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=path)
    return path


def build_line(eng):
    """What the panel's third line names: a Cycles step's Blender, else Mirage's commit."""
    return f"Cycles, Blender {bpy.app.version_string}" if eng == "CYCLES" else results["commit"]


def burn_screenshot(path, lines):
    img = bpy.data.images.load(path)
    w, h = img.size
    import numpy as np
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    srgb = px  # the screenshot is display-referred: write it back unencoded
    out = tlx_burnin.burn(srgb, lines)
    lin = np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4)
    tlx_burnin.save_png([lin], path)


# --- The switches ---------------------------------------------------------------------

def steps():
    seq = [("Workbench to Mirage RS", "MIRAGE", "RS")]
    for r in range(ROUNDS):
        seq += [("Mirage RS to RT", "MIRAGE", "RT"), ("Mirage RT to RS", "MIRAGE", "RS"),
                ("Mirage RS to Cycles", "CYCLES", None), ("Cycles to Mirage RS", "MIRAGE", "RS")]
    return seq


def run():
    scene = build()
    setup_view()
    bpy.types.SpaceView3D.draw_handler_add(_post_pixel, (), "WINDOW", "POST_PIXEL")
    seq = steps()
    state = {"i": -1, "t0": 0.0, "before": None, "phases": 0, "done_at": None}

    def start(i):
        name, eng, mode = seq[i]
        state.update(i=i, before=centre["value"], phases=len(phases), done_at=None)
        engine.viewport_stats.clear()
        state["t0"] = time.perf_counter()
        if mode:
            scene.mirage.mode = mode
        scene.render.engine = eng
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()
        say(f"{name}: switched")

    def arrived(name, eng):
        t0 = state["t0"]
        if eng == "MIRAGE":
            return engine.viewport_stats.get("draw_time", 0.0) > t0
        v, b = centre["value"], state["before"]
        return (centre["time"] > t0 and v is not None and max(v) > 0.05 and
                (b is None or max(abs(x - y) for x, y in zip(v, b)) > 1e-3))

    def tick():
        try:
            i = state["i"]
            if i < 0:
                start(0)
                return 0.05
            name, eng, mode = seq[i]
            now = time.perf_counter()
            if state["done_at"] is None:
                shown = engine.viewport_stats.get("preview_first")
                if shown and shown > state["t0"] and state.get("shot") != i and now - shown > 1.0:
                    state["shot"] = i  # the stand-in, while it is up
                    path = screenshot(f"step{i:02d}_standin.png")
                    burn_screenshot(path, [f"{name}  stand-in {shown - state['t0']:.2f} s", results["gpu"],
                                           build_line(eng)])
                if arrived(name, eng) or now - state["t0"] > STEP_TIMEOUT:
                    timed_out = not arrived(name, eng)
                    first = (engine.viewport_stats.get("draw_time") if eng == "MIRAGE" else centre["time"]) or now
                    seconds = first - state["t0"]
                    # The rasterised stand-in, if one came first: the first pixels of a cold start.
                    shown = engine.viewport_stats.get("preview_first")
                    stand_in = shown - state["t0"] if shown and shown > state["t0"] else None
                    ph = {n: s for n, _, s in phases[state["phases"]:]}
                    entry = dict(step=name, round=0 if i == 0 else (i - 1) // 4 + 1, first_pixels_s=seconds,
                                 stand_in_s=stand_in,
                                 timed_out=timed_out, phases=ph,
                                 export_ms=engine.viewport_stats.get("export_ms"))
                    results["steps"].append(entry)
                    say(f"{name}: render {seconds:.2f} s{' TIMEOUT' if timed_out else ''}"
                        f"{f', stand-in {stand_in:.2f} s' if stand_in is not None else ''} | "
                        + ", ".join(f"{k} {v:.2f} s" for k, v in ph.items()))
                    state["done_at"] = now
                return 0.02
            if now - state["done_at"] < 3.0:  # let the view settle (and background compiles run)
                return 0.1
            e = results["steps"][-1]
            shot = screenshot(f"step{i:02d}.png")
            burn_screenshot(shot, [f"{e['step']}  first pixels {e['first_pixels_s']:.2f} s",
                                   results["gpu"], build_line(eng)])
            if i + 1 < len(seq):
                start(i + 1)
                return 0.02
            finish()
            return None
        except Exception:
            import traceback
            traceback.print_exc()
            finish()
            return None

    bpy.app.timers.register(tick, first_interval=2.0)
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=3600.0)


def finish():
    with open(os.path.join(OUT, "switch_time.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=0.5)


try:
    run()
except Exception:
    import traceback
    traceback.print_exc()
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=0.5)
