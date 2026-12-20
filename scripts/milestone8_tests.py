"""Milestone 8: real-time mode (Session.render_frame), headless.

    refit     deforming mesh refitted vs rebuilt: same image, build time; IAS refit on a move
    restir    ReSTIR DI on 64 small lights: noise of one frame, mean of 256 frames vs reference
    cache     radiance cache in the Cornell box: noise and mean
    temporal  flicker and error: no denoiser, history, per-frame denoiser, temporal, temporal upscale
    motion    error of a sliding camera against references (ghosting of the history)
    fps       frame times at 1920 x 1080 with the camera moving (target 30 fps)

    blender -b --factory-startup --python scripts/milestone8_tests.py -- out_dir [test ...] [--strokes]
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "milestone8"))
TESTS = args[1:] or ["refit", "restir", "cache", "temporal", "motion", "fps"]
os.makedirs(OUT, exist_ok=True)
data = {}
lines = []

T.register_addon()
from mirage import core, export, strokes  # noqa: E402


def report(line):
    print(line)
    lines.append(line)


def build_cornell(res=256):
    m6 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "milestone6_tests.py")
    ns = {"__file__": m6}
    src = open(m6).read()
    exec(src.split("def read_exr")[0].replace("TESTS = args[1:]", "TESTS = []").replace(
        "T.register_addon()", ""), ns)
    exec("def build_cornell" + src.split("def build_cornell")[1].split("def adaptive")[0], ns)
    return ns["build_cornell"](res)


def build_lights(res=256, count=64):
    """A floor with spheres under many small coloured point lights the camera does not see."""
    scene = T.empty_scene(res)
    T.set_world(scene, (0.02, 0.02, 0.025), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)), size=20)
    for i in range(6):
        a = i * math.tau / 6
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material(f"s{i}", (0.7, 0.7, 0.7)),
                     smooth=True, radius=0.5, location=(2.5 * math.cos(a), 2.5 * math.sin(a), 0.5))
    rng = np.random.default_rng(3)
    for i in range(count):
        x, y = rng.uniform(-6, 6, 2)
        light = T.add_light(scene, "POINT", (x, y, rng.uniform(0.3, 2.0)), 15.0, shadow_soft_size=0.05,
                            visible_camera=False)
        light.data.color = tuple(rng.uniform(0.2, 1.0, 3))
    T.add_camera(scene, (0, -9, 6), (math.radians(55), 0, 0), lens=30)
    return scene


STROKES = "--strokes" in args  # painted strokes on (NPR-2: RT keeps 30 fps with them)


def session_for(scene, bounces=12):
    if STROKES:
        scene.mnpr_use_strokes = True
        scene.mirage.npr_strokes_all_modes = True
    depsgraph = bpy.context.evaluated_depsgraph_get()
    session = core.Session()
    _, _, world = export.export_scene(session, depsgraph)
    session.set_settings(world_color=world, max_bounces=bounces,
                         strokes=strokes.stroke_settings(scene) if STROKES else None)
    return session


def rgb(img, w, h):
    return img.reshape(h, w, 4)[:, :, :3].astype(np.float64)


def rel_rmse(a, ref):
    return float(np.sqrt(np.mean((a - ref) ** 2)) / ref.mean())


def run_frames(session, w, h, n, ref, **kw):
    """n real-time frames: mean single-frame error (from frame 16 on), mean image."""
    acc = np.zeros((h, w, 3))
    errs = []
    for f in range(n):
        one = rgb(session.render_frame(w, h, core.Realtime.make(f, reset=f == 0, **kw)), w, h)
        acc += one
        if f >= 16:
            errs.append(rel_rmse(one, ref))
    return float(np.mean(errs)), acc / n, one


# --- refit ------------------------------------------------------------------------

def refit():
    T.empty_scene(256)
    scene = bpy.context.scene
    T.set_world(scene, (0.3, 0.35, 0.4), 1.0)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=1000, y_subdivisions=1000, size=8)
    grid = bpy.context.active_object
    grid.data.materials.append(T.diffuse_material("grid", (0.7, 0.6, 0.5)))
    wave = grid.modifiers.new("wave", "WAVE")
    wave.height, wave.width, wave.speed = 0.4, 1.0, 0.1
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.2, 0.4, 0.8)), smooth=True,
                 radius=0.8, location=(1.5, 0, 1.2))
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(0.6, 0.2, 0))
    T.add_camera(scene, (0, -9, 5), (math.radians(60), 0, 0), lens=35)
    W = H = 256
    rt = core.Realtime.make(0, denoise=False, restir=False, radiance_cache=False)

    def export_at(session, frame, refit_on):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        t0 = time.perf_counter()
        stats, _, world = export.export_scene(session, depsgraph, refit=refit_on)
        session.set_settings(world_color=world, max_bounces=6)
        t1 = time.perf_counter()
        session.render_frame(W, H, rt)
        return stats, (t1 - t0) * 1000, session.frame_stats()

    a = core.Session()
    export_at(a, 1, True)
    stats_refit, export_refit, fs_refit = export_at(a, 9, True)
    img_refit = rgb(a.render_samples(W, H, 0, 64), W, H)
    b = core.Session()
    export_at(b, 1, False)
    stats_rebuild, export_rebuild, fs_rebuild = export_at(b, 9, False)
    img_rebuild = rgb(b.render_samples(W, H, 0, 64), W, H)
    diff = rel_rmse(img_refit, img_rebuild)
    # A transform-only change: the instance tree is refitted.
    ball = bpy.data.objects["Sphere"] if "Sphere" in bpy.data.objects else \
        [o for o in bpy.data.objects if o.type == "MESH" and o is not grid][0]
    ball.location.x -= 0.5
    _, _, fs_move = export_at(a, 9, True)
    # Core time of a new tree against a refit, for the grid's evaluated arrays.
    c = core.Session()
    timings = {"add": [], "update": []}
    for frame in (10, 11, 12):
        scene.frame_set(frame)
        arr = export._mesh_arrays(grid.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        t0 = time.perf_counter()
        mesh_id = c.add_mesh(arr["positions"], arr["indices"], arr["normals"], arr["uvs"])
        t1 = time.perf_counter()
        c.update_mesh(mesh_id, arr["positions"], arr["normals"])
        t2 = time.perf_counter()
        c.remove_mesh(mesh_id)
        timings["add"].append((t1 - t0) * 1000)
        timings["update"].append((t2 - t1) * 1000)
    add_ms, update_ms = float(np.median(timings["add"])), float(np.median(timings["update"]))
    c.close()
    T.save_png([np.clip(img_refit, 0, 1), np.clip(img_rebuild, 0, 1)], os.path.join(OUT, "refit.png"))
    ok = ("1 refitted" in stats_refit and fs_refit["gas_refits"] == 1 and diff < 0.002
          and fs_move["ias_refit"] == 1 and update_ms < add_ms)
    report(f"refit       2M-triangle wave grid: update_mesh {update_ms:.1f} ms vs add_mesh {add_ms:.1f} ms | "
           f"export with refit {export_refit:.0f} ms vs new upload {export_rebuild:.0f} ms | "
           f"image difference {diff * 100:.4f} % | move: IAS refit {fs_move['ias_refit']}, build "
           f"{fs_move['build_ms']:.2f} ms | {'PASS' if ok else 'FAIL'}")
    data["refit"] = dict(stats_refit=stats_refit, stats_rebuild=stats_rebuild, refit=fs_refit,
                         rebuild=fs_rebuild, move=fs_move, export_refit_ms=export_refit,
                         export_rebuild_ms=export_rebuild, add_mesh_ms=add_ms, update_mesh_ms=update_ms,
                         difference=diff, passed=ok)


# --- restir / cache -----------------------------------------------------------------

def noise_and_bias(name, scene_builder, variants, check):
    scene_builder()
    session = session_for(bpy.context.scene)
    W = H = 256
    ref = rgb(session.render_samples(W, H, 0, 4096), W, H)
    results = {}
    frames = [np.clip(ref, 0, 1)]
    for label, kw in variants:
        err, mean, last = run_frames(session, W, H, 256, ref, denoise=False, history_frames=0, **kw)
        ratio = float(mean.mean() / ref.mean())
        results[label] = dict(one_frame_rmse=err, ratio=ratio, mean_rmse=rel_rmse(mean, ref))
        frames.append(np.clip(last, 0, 1))
        report(f"{name:11s} {label:13s} one frame {err * 100:6.1f} % | mean of 256 frames: ratio "
               f"{ratio:.4f}, error {results[label]['mean_rmse'] * 100:.2f} %")
    T.save_png(frames, os.path.join(OUT, f"{name}.png"))
    ok = check(results)
    report(f"{name:11s} {'PASS' if ok else 'FAIL'}")
    data[name] = dict(results, passed=ok)
    session.close()


def restir():
    noise_and_bias("restir", build_lights, (
        ("plain", dict(restir=False, radiance_cache=False)),
        ("ris", dict(radiance_cache=False, spatial=0, temporal=False)),
        ("restir", dict(radiance_cache=False)),
        ("restir+cache", {}),
    ), lambda r: (r["restir"]["one_frame_rmse"] < 0.5 * r["plain"]["one_frame_rmse"]
                  and all(abs(v["ratio"] - 1) < 0.01 for v in r.values())))


def cache():
    noise_and_bias("cache", build_cornell, (
        ("plain", dict(restir=False, radiance_cache=False)),
        ("cache", dict(restir=False)),
        ("restir+cache", {}),
    ), lambda r: (r["cache"]["one_frame_rmse"] < 0.9 * r["plain"]["one_frame_rmse"]
                  and all(abs(v["ratio"] - 1) < 0.01 for v in r.values())))


# --- temporal ---------------------------------------------------------------------

def temporal():
    build_cornell()
    session = session_for(bpy.context.scene)
    W = H = 256
    ref = rgb(session.render_samples(W, H, 0, 4096), W, H)
    results, shots = {}, [np.clip(ref, 0, 1)]
    variants = (("none", 0, 0), ("history", 0, 32), ("per-frame", "frame", 0), ("temporal raw", 1, 0),
                ("temporal", 1, 32), ("upscale", 2, 32))
    for label, denoise, history in variants:
        prev, flicker, errs = None, [], []
        for f in range(64):
            img = session.render_frame(W, H, core.Realtime.make(
                f, reset=f == 0, denoise=denoise if isinstance(denoise, int) else 0, history_frames=history))
            if denoise == "frame":
                session.denoise()
                img = session.get_pass(core.PASS_DENOISED, W, H)
            cur = rgb(img, W, H)
            if f >= 16:
                flicker.append(float(np.mean(np.abs(cur - prev)) / ref.mean()))
                errs.append(rel_rmse(cur, ref))
            prev = cur
        results[label] = dict(flicker=float(np.mean(flicker)), error=float(np.mean(errs)))
        shots.append(np.clip(cur, 0, 1))
        report(f"temporal    {label:12s} frame-to-frame change {results[label]['flicker'] * 100:6.2f} % | "
               f"error vs reference {results[label]['error'] * 100:6.2f} %")
    T.save_png(shots, os.path.join(OUT, "temporal.png"))
    ok = (results["temporal"]["flicker"] < 0.5 * results["per-frame"]["flicker"]
          and results["upscale"]["flicker"] < 0.5 * results["per-frame"]["flicker"]
          and results["temporal"]["error"] < results["per-frame"]["error"])
    report(f"temporal    {'PASS' if ok else 'FAIL'}")
    data["temporal"] = dict(results, passed=ok)
    session.close()


MOTION_VARIANTS = (("per-frame", "frame", 0), ("temporal", 1, 32), ("upscale", 2, 32))
if "--motion-diagnose" in sys.argv:
    MOTION_VARIANTS += (("none", 0, 0), ("history", 0, 32), ("temporal raw", 1, 0))


def motion():
    """Camera sliding sideways: the reprojected history must not smear (ghosting)."""
    scene = build_cornell()
    session = session_for(scene)
    W = H = 256
    cam = scene.camera
    start = cam.location.copy()
    results, shots = {}, []
    refs = {}
    for label, denoise, history in MOTION_VARIANTS:
        errs = []
        for f in range(48):
            cam.location = start + cam.matrix_world.to_3x3().col[0] * (0.015 * f)
            camera = export._camera(bpy.context.evaluated_depsgraph_get())
            session.set_camera(camera)
            img = session.render_frame(W, H, core.Realtime.make(
                f, reset=f == 0, denoise=denoise if isinstance(denoise, int) else 0, history_frames=history))
            if denoise == "frame":
                session.denoise()
                img = session.get_pass(core.PASS_DENOISED, W, H)
            if f in (16, 32, 47):
                cur = rgb(img, W, H).copy()
                if f not in refs:
                    # Progressive samples share only the accumulation buffers, which each
                    # real-time frame clears; reservoirs and history are left alone.
                    refs[f] = rgb(session.render_samples(W, H, 0, 1024), W, H)
                errs.append(rel_rmse(cur, refs[f]))
                if f == 47:
                    shots.append(np.clip(cur, 0, 1))
        results[label] = float(np.mean(errs))
        report(f"motion      {label:12s} error vs reference while moving {results[label] * 100:6.2f} %")
    shots.append(np.clip(refs[47], 0, 1))
    T.save_png(shots, os.path.join(OUT, "motion.png"))
    ok = results["temporal"] <= 1.25 * results["per-frame"]
    report(f"motion      {'PASS' if ok else 'FAIL'}")
    data["motion"] = dict(results, passed=ok)
    session.close()


# --- fps --------------------------------------------------------------------------

def fps():
    W, H = 1920, 1080
    results = {}
    ok = True
    for name, builder in (("cornell", build_cornell), ("lights", build_lights)):
        builder()
        session = session_for(bpy.context.scene)
        cam = bpy.context.scene.camera
        start = cam.location.copy()
        for label, kw in (("plain, no denoiser", dict(restir=False, radiance_cache=False, denoise=False)),
                          ("full, temporal", dict(denoise=1, max_bounces=4)),
                          ("full, upscale", dict(denoise=2, max_bounces=4))):
            times = []
            for f in range(60):
                # A moving camera: a still view refines at full size instead (milestone 8.1).
                cam.location = start + cam.matrix_world.to_3x3().col[0] * (0.002 * f)
                session.set_camera(export._camera(bpy.context.evaluated_depsgraph_get()))
                session.render_frame_pinned(W, H, core.Realtime.make(f, reset=f == 0, **kw))
                if f >= 10:
                    times.append(session.frame_stats())
            med = {k: float(np.median([t[k] for t in times])) for k in times[0]}
            results[f"{name} {label}"] = med
            report(f"fps         {name:8s} {label:20s} {med['total_ms']:5.1f} ms = {1000 / med['total_ms']:3.0f} fps "
                   f"(restir {med['restir_ms']:.2f}, paths {med['path_ms']:.2f}, cache {med['cache_ms']:.2f}, "
                   f"denoise {med['denoise_ms']:.2f})")
        ok = ok and results[f"{name} full, upscale"]["total_ms"] <= 1000 / 30
        session.close()
    report(f"fps         full + upscale denoiser at 30 fps or more: {'PASS' if ok else 'FAIL'}")
    data["fps"] = dict(results, passed=ok)


for test in (t for t in TESTS if not t.startswith("--")):
    globals()[test]()
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(data, f, indent=1, default=float)
