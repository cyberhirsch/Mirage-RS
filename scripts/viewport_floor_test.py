"""The main thread's gaps in a viewport with nothing changing, in a Blender window (not -b): what
a 10 ms timer sees under Mirage, Solid shading or Cycles, and the draws in those gaps. The file
is never saved.

    blender --factory-startup scene.blend --python scripts/viewport_floor_test.py -- mirage|solid|cycles [seconds]
"""

import os
import sys
import time

import bpy

os.environ["TLX_COMPILE_WAIT"] = "0"  # as in a user's session, not as in the tests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
MODE = args[0]
SECONDS = float(args[1]) if len(args) > 1 else 20.0
T.register_addon()
from mirage import engine  # noqa: E402

scene = bpy.context.scene
scene.mnpr_use_strokes = False
if MODE == "mirage":
    scene.render.engine = "MIRAGE"
    scene.mirage.mode = "NPR"
elif MODE == "cycles":
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    scene.cycles.device = "GPU"

gaps = []
draws = []
state = dict(phase="start", last=time.perf_counter(), t0=time.perf_counter(), start=0.0)


def on_draw():
    draws.append(time.perf_counter())


bpy.types.SpaceView3D.draw_handler_add(on_draw, (), "WINDOW", "POST_PIXEL")


def area_3d():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                return area
    return None


def report():
    if not gaps:
        print(f"FLOOR {MODE}: no gaps", flush=True)
        return
    times = sorted(g for g, _ in gaps)
    worst = max(gaps)
    in_worst = sum(1 for d in draws if worst[1] - worst[0] <= d <= worst[1])
    longest_draw = max((b - a for a, b in zip(draws, draws[1:])), default=0.0)
    print(f"FLOOR {MODE}: {len(gaps)} ticks in {SECONDS:.0f} s, longest gap {worst[0]:.3f} s with {in_worst} draws in it, "
          f"median {times[len(times) // 2]:.3f} s, 99th {times[int(len(times) * 0.99)]:.3f} s; {len(draws)} draws, "
          f"longest between draws {longest_draw:.3f} s; samples {engine.viewport_stats.get('samples')}", flush=True)


def tick():
    now = time.perf_counter()
    gap = now - state["last"]
    state["last"] = now
    if state["phase"] == "start":
        area = area_3d()
        if area is None:
            return 0.5
        area.spaces.active.shading.type = "SOLID" if MODE == "solid" else "RENDERED"
        state["phase"] = "first"
        state["first"] = now
        return 0.1
    if state["phase"] == "first":
        ready = now - state["first"] > 90.0 if MODE == "cycles" else now - state["first"] > 5.0
        if MODE == "mirage":
            ready = bool(engine.viewport_stats.get("first_sample_time"))
        if now - state["t0"] > 600:
            print(f"FLOOR {MODE}: not ready in 600 s", flush=True)
            bpy.ops.wm.quit_blender()
            return None
        if ready:
            state["phase"] = "settle"
            state["settle"] = now
        return 0.1
    if state["phase"] == "settle":
        if now - state["settle"] > 5.0:
            state["phase"] = "measure"
            state["start"] = time.perf_counter()
            state["last"] = state["start"]
            draws.clear()
        return 0.01
    gaps.append((gap, now))
    if now - state["start"] > SECONDS:
        report()
        bpy.ops.wm.quit_blender()
        return None
    area_3d().tag_redraw()
    return 0.01


bpy.app.timers.register(tick, first_interval=1.0)
