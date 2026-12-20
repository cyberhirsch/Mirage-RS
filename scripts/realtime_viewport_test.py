"""Milestone 8 viewport test: real-time mode in a Blender window (not -b).

    blender --factory-startup build/factory.blend --python scripts/realtime_viewport_test.py -- [out_dir] [--1080p]

A .blend on the command line keeps the splash screen away (save one with factory settings).
--1080p splits the viewport's area down to a 1920 x 1080 drawing region.
--osl makes the camera Blender's advanced OSL template (distortion, swirl, depth of field):
the camera view then runs the shader in real time (milestone 9).

Builds the milestone 5 viewport scene, switches the 3D viewport to Rendered shading with
real-time mode on and measures the frames Blender actually draws per second: still, while
the view orbits, while an object moves and while a mesh deforms, for each denoiser setting.
Takes screenshots (the header popover open in one), then quits. Results go to out_dir."""

import json
import math
import os
import sys
import time

import bpy
import mathutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args and not args[0].startswith("--") else
                      os.path.join(T.ROOT, "build", "realtime_viewport"))
os.makedirs(OUT, exist_ok=True)
log = []
results = {}


def say(line):
    log.append(line)
    print("REALTIME", line, flush=True)


def build():
    T.register_addon()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
    scene.view_settings.view_transform = "Standard"
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.5)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=12)
    T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, T.diffuse_material("white", (0.8, 0.8, 0.8)),
                 smooth=True, subdivisions=7, radius=0.8, location=(-1.0, 0, 0.8)).name = "heavy"
    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.4)
    T.add_object(bpy.ops.mesh.primitive_cube_add, red, size=0.8, location=(1.2, 0, 0.4)).name = "small"
    gold, _ = T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.2)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, gold, smooth=True, segments=64, ring_count=32,
                 radius=0.5, location=(0.2, 1.0, 0.5)).name = "gold"
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.emission_material("lamp", (1, 0.9, 0.7), 20.0),
                 size=0.6, location=(0.6, -1.0, 2.0)).name = "lamp"
    # A cloth-like grid under a wave modifier: deforms every frame with unchanged topology.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=200, y_subdivisions=200, size=2.5, location=(0, -1.8, 0.05))
    flag = bpy.context.active_object
    flag.name = "flag"
    flag.data.materials.append(T.diffuse_material("flag", (0.2, 0.5, 0.3)))
    wave = flag.modifiers.new("wave", "WAVE")
    wave.height, wave.width, wave.speed = 0.15, 0.6, 0.25
    cam = T.add_camera(scene, (0, -7.0, 1.6), (math.radians(82), 0, 0), lens=35)
    if "--osl" in sys.argv:
        import cycles.osl
        templates = os.path.join(bpy.utils.system_resource("SCRIPTS"), "templates_osl")
        cam.data.type = "CUSTOM"
        cam.data.custom_mode = "INTERNAL"
        cam.data.custom_shader = bpy.data.texts.load(os.path.join(templates, "advanced_camera.osl"))
        cycles.osl.update_custom_camera_shader(cam.data, lambda kind, msg: None)
        for name, value in {"do_distortion": 1, "do_swirl": 1, "distortion_k1": -0.2, "swirl_scale": 40.0,
                            "swirl_amplitude": 0.01}.items():
            cam.data.cycles_custom[name] = value
        scene.cycles.shading_system = True
    T.setup_mirage(scene, 64)
    scene.mirage.mode = "RS" if "--rs" in sys.argv else "RT"  # --rs: a diagnostic look at RS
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
    if "--1080p" in sys.argv:
        shrink_to(1920, 1080)  # in the normal layout: a maximised area cannot be split
    else:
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


def shrink_to(width, height):
    """Splits the viewport's area so its drawing region is width x height; the split-off
    parts become text editors, which cost nothing to draw."""
    for direction, size, extent in (("VERTICAL", width, "width"), ("HORIZONTAL", height, "height")):
        window, area, region = view3d()
        have = getattr(region, extent)
        if have <= size:
            continue
        # The factor applies to the area; the header and toolbars sit inside it.
        target = getattr(area, extent) - (have - size)
        factor = target / getattr(area, extent)
        with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=region):
            bpy.ops.screen.area_split(direction=direction, factor=factor)
        # Both parts are viewports now: keep the one of the target size.
        views = [a for a in window.screen.areas if a.type == "VIEW_3D"]
        keep = min(views, key=lambda a: abs(getattr(a, extent) - target))
        for a in views:
            if a != keep:
                a.type = "TEXT_EDITOR"
    window, area, region = view3d()
    say(f"viewport region {region.width} x {region.height}")


def screenshot(name, full=False):
    window, area, region = view3d()
    path = os.path.join(OUT, name)
    with bpy.context.temp_override(window=window, area=area, region=region):
        if full:
            bpy.ops.screen.screenshot(filepath=path)
        else:
            bpy.ops.screen.screenshot_area(filepath=path)
    return path


def stats():
    from mirage import engine
    return engine.viewport_stats


# Phases: (name, denoiser, action per tick, seconds measured after 1.5 s warm-up)
def orbit():
    rv3d = view3d()[1].spaces.active.region_3d
    rv3d.view_perspective = "PERSP"
    rv3d.view_rotation.rotate(mathutils.Euler((0, 0, 0.01)))


def move():
    small = bpy.data.objects["small"]
    small.location.x = 1.2 + 0.4 * math.sin(time.perf_counter() * 2.0)


def deform():
    scene = bpy.context.scene
    scene.frame_set(scene.frame_current + 1)


PHASES = [
    ("still", "UPSCALE", None),
    ("orbit", "UPSCALE", orbit),
    ("move object", "UPSCALE", move),
    ("deform mesh", "UPSCALE", deform),
    ("still", "TEMPORAL", None),
    ("orbit", "TEMPORAL", orbit),
    ("still", "OFF", None),
]
WARMUP, MEASURE = 1.5, 4.0


def run():
    scene = build()
    if "--rgba32f" in sys.argv:
        from mirage import engine
        engine.VIEW_TEXTURE_FORMAT = "RGBA32F"
        say("display texture RGBA32F")
    setup_view()
    state = {"phase": -1, "t": time.perf_counter() + 2.0, "frames0": 0, "shot": False}
    results["phases"] = []

    def tick():
        s = stats()
        now = time.perf_counter()
        i = state["phase"]
        if i >= 0:
            name, denoise, action = PHASES[i]
            if action and now > state["t"] - WARMUP:
                action()
            if now >= state["t"] and not state["measuring"]:
                state["measuring"] = True
                state["frames0"] = s.get("frames", 0)
                state["t0"] = now
                state["samples"] = []
            if state["measuring"]:
                fs = s.get("frame_stats")
                if fs:
                    state["samples"].append((fs["total_ms"], s.get("upload_ms", 0.0), fs["gas_refits"],
                                             fs["ias_refit"]))
                if now - state["t0"] >= MEASURE:
                    frames = s.get("frames", 0) - state["frames0"]
                    fps = frames / (now - state["t0"])
                    n = max(1, len(state["samples"]))
                    frame_ms = sorted(x[0] for x in state["samples"])[n // 2] if state["samples"] else 0.0
                    upload_ms = sorted(x[1] for x in state["samples"])[n // 2] if state["samples"] else 0.0
                    refits = sum(x[2] for x in state["samples"])
                    ias = sum(x[3] for x in state["samples"])
                    entry = dict(phase=name, denoise=denoise, fps=fps, frames=frames, frame_ms=frame_ms,
                                 upload_ms=upload_ms, width=s.get("width"), height=s.get("height"),
                                 gas_refits_seen=refits, ias_refits_seen=ias)
                    results["phases"].append(entry)
                    say(f"{name:12s} {denoise:8s} {fps:5.1f} fps drawn | core frame {frame_ms:.1f} ms, "
                        f"texture upload {upload_ms:.1f} ms | {s.get('width')}x{s.get('height')} | "
                        f"GAS refits {refits}, IAS refits {ias}")
                    shot = f"realtime_{i}_{name.replace(' ', '_')}_{denoise.lower()}.png"
                    screenshot(shot)
                    if i == 0:
                        open_popover()
                        state["popover"] = now
                        state["phase_next"] = True
                    i = state["phase"] = i + 1
                    if i >= len(PHASES):
                        finish()
                        return None
                    start_phase(scene, state)
            return 0.0
        if now >= state["t"]:
            state["phase"] = 0
            start_phase(scene, state)
        return 0.05

    bpy.app.timers.register(tick, first_interval=1.0)
    # Whatever goes wrong in a timer, the window must not stay open.
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=180.0)


def start_phase(scene, state):
    name, denoise, _ = PHASES[state["phase"]]
    scene.mirage.realtime_denoise = denoise
    if state["phase"] > 0 and PHASES[state["phase"] - 1][2] is orbit and name != "orbit":
        setup_camera_view()
    state["t"] = time.perf_counter() + WARMUP
    state["measuring"] = False


def setup_camera_view():
    window, area, region = view3d()
    area.spaces.active.region_3d.view_perspective = "CAMERA"


def open_popover():
    window, area, region = view3d()
    header = next(r for r in area.regions if r.type == "HEADER")
    with bpy.context.temp_override(window=window, area=area, region=header):
        bpy.ops.wm.call_panel(name="VIEW3D_PT_mirage_realtime", keep_open=True)

    def shoot():
        screenshot("realtime_popover.png", full=True)
        return None
    bpy.app.timers.register(shoot, first_interval=0.5)


def finish():
    with open(os.path.join(OUT, "realtime_viewport.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(OUT, "realtime_viewport.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=0.5)


try:
    run()
except Exception:
    import traceback
    traceback.print_exc()
    bpy.app.timers.register(lambda: bpy.ops.wm.quit_blender() and None, first_interval=0.5)
