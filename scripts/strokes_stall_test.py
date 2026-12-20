"""NPR-2: the longest stall of Blender's main thread during a stroke change in a viewport, in a
Blender window (not -b). The file is never saved.

    blender --factory-startup scene.blend --python scripts/strokes_stall_test.py -- [out_dir] [size]

A 10 ms timer records the gap between its ticks, from the change until the new table is on the
card. Steps: strokes on, a size change, a change mid-build, strokes off. Target: under 0.2 s.
The first export of the scene is not part of a stroke change and is not measured."""

import json
import os
import sys
import time

import bpy

os.environ["TLX_COMPILE_WAIT"] = "0"  # as in a user's session, not as in the tests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "strokes_stall"))
SIZE = float(args[1]) if len(args) > 1 else 0.1
os.makedirs(OUT, exist_ok=True)
T.register_addon()
from mirage import core, engine, export, strokes  # noqa: E402

scene = bpy.context.scene
scene.render.engine = "MIRAGE"
scene.mirage.mode = "NPR"
scene.mnpr_use_strokes = False
scene.mnpr_stroke_size = SIZE
scene.mnpr_stroke_stretch = 3.0

results = []
uploaded = []
_poll = strokes.poll_build


def poll(session, cache):
    r = _poll(session, cache)
    if r[0]:
        uploaded.append((time.perf_counter(), cache.stroke_applied["size"]))
    return r


strokes.poll_build = poll
exports = []
builds = []
polls = [0]
_export = export.export_scene
_run = strokes._Build.run


def timed_export(*a, **k):
    t = time.perf_counter()
    r = _export(*a, **k)
    exports.append(time.perf_counter() - t)
    return r


def timed_run(self, *a, **k):
    t = time.perf_counter()
    _run(self, *a, **k)
    builds.append((round(self.settings["size"], 5), round(time.perf_counter() - t, 1), self.stale, self.cells is not None))


def counted_poll(session, cache):
    polls[0] += 1
    return poll(session, cache)


upload_ms = []
_cells = core.Session.set_stroke_cells


def timed_cells(self, *a, **k):
    t = time.perf_counter()
    r = _cells(self, *a, **k)
    upload_ms.append(round((time.perf_counter() - t) * 1e3, 1))
    return r


draws = []  # (ms in view_draw, the engine's time per sample in ms, samples so far)
_draw = engine.MirageRenderEngine.view_draw


def timed_draw(self, *a, **k):
    t = time.perf_counter()
    r = _draw(self, *a, **k)
    draws.append((round((time.perf_counter() - t) * 1e3, 1), round(self._sample_time * 1e3, 1), self._view_samples))
    return r


engine.MirageRenderEngine.view_draw = timed_draw
core.Session.set_stroke_cells = timed_cells
export.export_scene = timed_export
strokes._Build.run = timed_run
strokes.poll_build = counted_poll


def draw_summary():
    if not draws:
        return "no draws"
    ms = sorted(d[0] for d in draws)
    return (f"{len(ms)} draws, median {ms[len(ms) // 2]} ms, longest {ms[-1]} ms, last sample time {draws[-1][1]} ms, "
            f"samples {draws[0][2]} to {draws[-1][2]}")


def say(line):
    print("STALL", line, flush=True)


def view():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                return area
    return None


class Step:
    def __init__(self, name, change, until):
        self.name, self.change, self.until = name, change, until


def set_on():
    scene.mnpr_use_strokes = True


def set_size(v):
    def f():
        scene.mnpr_stroke_size = v
    return f


def set_off():
    scene.mnpr_use_strokes = False


def set_shape():
    scene.mirage.npr_stroke_shape = "TANGENT"


def set_anchor():
    scene.mirage.npr_stroke_anchor = "OBJECT"


STEPS = [Step("strokes on", set_on, SIZE), Step("size change", set_size(SIZE * 1.3), SIZE * 1.3),
         Step("change mid-build, first", set_size(SIZE * 1.6), None),
         Step("change mid-build, second", set_size(SIZE * 2.0), SIZE * 2.0),
         Step("shape to Tangent", set_shape, SIZE * 2.0), Step("anchor to Object", set_anchor, SIZE * 2.0),
         Step("strokes off", set_off, "off")]
state = dict(phase="start", last=time.perf_counter(), start=0.0, gap=0.0, step=-1, count=0, t0=time.perf_counter())


def finish():
    with open(os.path.join(OUT, "strokes_stall.json"), "w") as f:
        json.dump(results, f, indent=1)
    worst = max((r["longest_gap_s"] for r in results), default=0.0)
    say(f"longest gap {worst:.3f} s, {state.get('base', 0.0):.3f} s without a change (target 0.2 s)")
    bpy.ops.wm.quit_blender()


def next_step():
    state["step"] += 1
    if state["step"] >= len(STEPS):
        finish()
        return None
    step = STEPS[state["step"]]
    uploaded.clear()
    state.update(start=time.perf_counter(), gap=0.0, count=0)
    exports.clear()
    builds.clear()
    upload_ms.clear()
    draws.clear()
    polls[0] = 0
    step.change()
    scene.update_tag()  # as a button in the interface does
    say(f"{step.name}: changed")
    return 0.01


def tick():
    now = time.perf_counter()
    gap = now - state["last"]
    state["last"] = now
    if state["phase"] == "start":
        area = view()
        if area is None:
            return 0.5
        area.spaces.active.shading.type = "RENDERED"
        state["phase"] = "first"
        return 0.1
    if state["phase"] == "first":
        # The first export done and sampling: the scene's own load is behind us.
        if now - state["t0"] > 900:
            say("no first pixels in 900 s")
            finish()
            return None
        if engine.viewport_stats.get("first_sample_time"):
            state["phase"] = "settle"
            state["settle"] = now
        for area in bpy.context.window_manager.windows[0].screen.areas:
            area.tag_redraw()
        return 0.1
    if state["phase"] == "settle":
        state["base"] = max(state.get("base", 0.0), gap)
        if now - state["settle"] > 20:
            say(f"no change, sampling only: longest gap {state['base']:.3f} s, {draw_summary()}")
            state["phase"] = "steps"
            state["last"] = time.perf_counter()
            return next_step()
        return 0.01
    state["gap"] = max(state["gap"], gap)
    step = STEPS[state["step"]]
    done = False
    if step.until is None:
        done = now - state["start"] > 1.0  # a change one second into the build
    elif step.until == "off":
        done = now - state["start"] > 3.0
    else:
        done = any(abs(size - step.until) < 1e-6 for _, size in uploaded)
    if now - state["start"] > 240:
        say(f"{step.name}: no table in 240 s")
        done = True
    if done:
        seconds = now - state["start"]
        results.append(dict(step=step.name, seconds=seconds, longest_gap_s=state["gap"],
                            uploads=[round(size, 5) for _, size in uploaded], exports=list(exports),
                            builds=list(builds), polls=polls[0], upload_ms=list(upload_ms), draws=list(draws)))
        say(f"{step.name}: {seconds:.2f} s, longest gap {state['gap']:.3f} s, uploads {results[-1]['uploads']}, "
            f"exports {[round(e, 2) for e in exports]}, builds {builds}, polls {polls[0]}, upload ms {upload_ms}, {draw_summary()}")
        return next_step()
    return 0.01


bpy.app.timers.register(tick, first_interval=1.0)
