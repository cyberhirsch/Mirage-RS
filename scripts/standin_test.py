"""T-80: the stand-in during the first compile, in a Blender window (not -b), on an empty OptiX cache.

    OPTIX_CACHE_PATH=<empty> blender --factory-startup --python scripts/standin_test.py -- out_dir [hair] [motion]

Sets a viewport to Rendered under Mirage RS, then orbits it 5 degrees every 0.25 s and moves an
object once, until the render takes over by itself. Passes if Blender never stalls for a second
while the stand-in shows (longest gap between timer ticks), the stand-in follows the orbit, and the
render arrives without being asked. hair and motion add what makes the pipeline need another
module, to name the scenes that still block: these report the stall and do not fail on it."""

import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Euler, Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["TLX_COMPILE_WAIT"] = "0"  # as in a user's session, not as in the tests
import tlx_testing as T  # noqa: E402
import tlx_burnin  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "standin"))
HAIR, MOTION = "hair" in args, "motion" in args
LIMIT = 600.0
os.makedirs(OUT, exist_ok=True)


def say(line):
    print("STANDIN", line, flush=True)


T.register_addon()
from mirage import core  # noqa: E402

rendered = {"first": None}
_orig = core.Session.render_samples


def _samples(self, *a, **k):
    out = _orig(self, *a, **k)
    if rendered["first"] is None:
        rendered["first"] = time.perf_counter()
    return out


core.Session.render_samples = _samples


def build():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=12)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.8, 0.2, 0.1)),
                 smooth=True, radius=0.9, location=(0, 0, 0.9), segments=64, ring_count=32)
    ball = bpy.context.active_object
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(0.7, 0, 0.4))
    T.add_camera(scene, (0, -6, 2.2), (1.22, 0, 0), lens=35)
    if HAIR:
        bpy.context.view_layer.objects.active = ball
        ball.select_set(True)
        bpy.ops.object.modifier_add(type="PARTICLE_SYSTEM")
        settings = ball.particle_systems[0].settings
        settings.type = "HAIR"
        settings.count = 200
    if MOTION:
        ball.keyframe_insert("location", frame=1)
        ball.location.x += 1.0
        ball.keyframe_insert("location", frame=10)
        scene.frame_set(5)
        scene.render.use_motion_blur = True
    scene.render.engine = "MIRAGE"
    scene.mirage.mode = "RS"
    return scene, ball


def view3d():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                return window, area, next(r for r in area.regions if r.type == "WINDOW")
    raise RuntimeError("no 3D viewport")


frames = {"count": 0, "shots": []}


def _post_pixel():
    frames["count"] += 1


def screenshot(name, engine, seconds, note):
    window, area, region = view3d()
    path = os.path.join(OUT, name)
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.screen.screenshot_area(filepath=path)
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    frames["shots"].append(px[h // 4:3 * h // 4, w // 4:3 * w // 4].copy())
    out = tlx_burnin.burn(px, tlx_burnin.info_lines(engine, seconds, note))
    tlx_burnin.save_png([np.where(out <= 0.04045, out / 12.92, ((out + 0.055) / 1.055) ** 2.4)], path)


scene, ball = build()
state = dict(t0=None, last=None, gap=0.0, gap_at=0.0, ticks=0, orbits=0, moved=False, shots=0, after=None)


def finish():
    took = rendered["first"] - state["t0"] if rendered["first"] else None
    moved = len(frames["shots"]) >= 2 and float(np.abs(frames["shots"][0] - frames["shots"][1]).max()) > 0.05
    say(f"ticks {state['ticks']}, redraws {frames['count']}, stand-in follows the orbit {moved}, "
        f"orbit steps {state['orbits']}, longest stall {state['gap']:.2f} s at {state['gap_at']:.1f} s, "
        f"render after {took if took is None else round(took, 1)} s")
    if HAIR or MOTION:
        say(f"{'hair ' if HAIR else ''}{'motion ' if MOTION else ''}report only: "
            f"{'blocks' if state['gap'] >= 1.0 else 'does not block'}, {state['gap']:.1f} s")
    else:
        ok = state["gap"] < 1.0 and moved and rendered["first"] is not None
        say("PASS" if ok else "FAIL")
    bpy.ops.wm.quit_blender()


def tick():
    now = time.perf_counter()
    if state["t0"] is None:
        window, area, region = view3d()
        with bpy.context.temp_override(window=window, area=area, region=region):
            bpy.ops.screen.screen_full_area()
        window, area, region = view3d()
        space = area.spaces.active
        space.overlay.show_overlays = False
        space.show_gizmo = False
        space.shading.type = "RENDERED"
        bpy.types.SpaceView3D.draw_handler_add(_post_pixel, (), "WINDOW", "POST_PIXEL")
        state["t0"] = state["last"] = now
        return 0.05
    gap = now - state["last"]
    if gap > state["gap"]:
        state["gap"], state["gap_at"] = gap, now - state["t0"]
    state["last"] = now
    state["ticks"] += 1
    if state["ticks"] % 5 == 0:
        state["orbits"] += 1
        r3d = view3d()[1].spaces.active.region_3d
        r3d.view_rotation = Euler((0, 0, math.radians(5.0))).to_quaternion() @ Quaternion(r3d.view_rotation)
    if not state["moved"] and now - state["t0"] > 8.0:
        state["moved"] = True
        ball.location.x += 0.5
    if rendered["first"] is None and state["shots"] < 2 and now - state["t0"] > 5.0 * (state["shots"] + 1):
        state["shots"] += 1
        screenshot(f"standin_{state['shots']}.png", "Stand-in, compiling", now - state["t0"], "orbiting")
        state["last"] = time.perf_counter()  # the test's own screenshot is not a stall
    if rendered["first"] is not None and state["after"] is None:
        state["after"] = now
    if state["after"] is not None and now - state["after"] > 3.0:
        screenshot("render.png", "Mirage RS", rendered["first"] - state["t0"], "viewport, first render")
        finish()
        return None
    if now - state["t0"] > LIMIT:
        say(f"no render after {LIMIT:.0f} s")
        finish()
        return None
    return 0.05


bpy.app.timers.register(tick, first_interval=1.0)
