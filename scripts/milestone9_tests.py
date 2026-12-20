"""Milestone 9: OSL camera shaders in real-time mode (Session.render_frame), headless.

    motion    orbiting camera, error (display range) against references: perspective, the three template
              cameras and a blenser lens with the baked lens inverse, and without it (milestone 8 behaviour)
    fold      a lens that folds (left half mirrors the right): no reprojection, no smearing
    fps       frame times at 1920 x 1080 with the camera orbiting (target 30 fps); --blenser adds a lens,
              --wide renders 2560 x 1341
    --baked   OSL cameras in baked lens mode (milestone 9.1)

    blender -b --factory-startup --python scripts/milestone9_tests.py -- out_dir [test ...]
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "milestone9"))
TESTS = args[1:] or ["motion", "fold", "fps"]
TEMPLATES = os.path.join(bpy.utils.system_resource("SCRIPTS"), "templates_osl")
NO_LENS = 512  # TLX_REALTIME_NO_LENS
os.makedirs(OUT, exist_ok=True)
data = {}
lines = []

T.register_addon()
from mirage import core, export  # noqa: E402

# A perspective camera mirrored about the film's vertical centre line: two film positions
# see each direction, so the lens has no inverse.
FOLD_OSL = """
shader camera(float focal_length = 35.0,
              output point position = 0.0,
              output vector direction = 0.0,
              output color throughput = 1.0)
{
  vector sensor_size;
  getattribute("cam:sensor_size", sensor_size);
  point Pfilm = camera_shader_raster_position() - point(0.5);
  Pfilm[0] = fabs(Pfilm[0]) * 2.0 - 0.5;
  Pfilm *= sensor_size / focal_length;
  direction = normalize(vector(Pfilm[0], Pfilm[1], 1.0));
}
"""

CAMERAS = {
    "perspective": dict(),
    # Same field of view as the perspective camera: its errors should match.
    "basic": dict(template="basic_camera.osl", params={"focal_length": 35.0}),
    "advanced": dict(template="advanced_camera.osl", dof=(7.0, 2.8),
                     params={"do_distortion": 1, "do_swirl": 1, "do_dof": 1, "distortion_k1": -0.2,
                             "swirl_scale": 40.0, "swirl_amplitude": 0.01}),
    "cubemap": dict(template="cubemap_camera.osl"),
    "fold": dict(source=FOLD_OSL),
    "blenser": dict(lens="agfa_solagon_50_f2_us2745315_ex1"),  # a real prescription, traced spectrally
}


def report(line):
    print(line, flush=True)
    lines.append(line)


def build(res, template=None, source=None, params=None, dof=None, lens=None):
    """The milestone 7 scene (sky, floor, four balls, a metal cube) through a camera."""
    scene = T.empty_scene(*res)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.6)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=40)
    colours = ((0.8, 0.2, 0.1), (0.1, 0.6, 0.2), (0.2, 0.3, 0.8), (0.8, 0.7, 0.1))
    for i, c in enumerate(colours):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material(f"ball{i}", c), smooth=True,
                     radius=0.6, location=(-2.4 + 1.6 * i, 1.5 * i - 1.0, 0.6))
    metal, _ = T.principled_material("metal", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.15)
    T.add_object(bpy.ops.mesh.primitive_cube_add, metal, size=1.0, location=(0.8, -2.5, 0.5))
    cam = T.add_camera(scene, (0, -7.0, 1.4), (1.45, 0, 0.0), lens=35)
    cam.data.sensor_width = 36.0
    if dof:
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = dof[0]
        cam.data.dof.aperture_fstop = dof[1]
    if template or source:
        import cycles.osl
        text = bpy.data.texts.load(os.path.join(TEMPLATES, template)) if template else bpy.data.texts.new("fold")
        if source:
            text.write(source)
        cam.data.type = "CUSTOM"
        cam.data.custom_mode = "INTERNAL"
        cam.data.custom_shader = text
        cycles.osl.update_custom_camera_shader(cam.data, lambda kind, msg: None)
        for name, value in (params or {}).items():
            cam.data.cycles_custom[name] = value
    if lens:
        import blenser_sweep as S
        with open(os.path.join(S.BLENSER, "catalogue.json"), encoding="utf-8") as f:
            S.apply_lens(cam.data, next(x for x in json.load(f) if x["id"] == lens))
    scene.cycles.shading_system = True
    return scene


BAKED = "--baked" in sys.argv  # milestone 9.1: OSL cameras in baked lens mode


def session_for(scene, bounces=8):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    session = core.Session()
    _, _, world = export.export_scene(session, depsgraph)
    session.set_settings(world_color=world, max_bounces=bounces, lens_baked=BAKED)
    return session


def rgb(img, w, h):
    return img.reshape(h, w, 4)[:, :, :3].astype(np.float64)


def rel_rmse(a, ref):
    """Relative RMSE of the display-range image (clipped at 1): the sun, visible to the
    cubemap and the wide lenses, would otherwise outweigh every other pixel."""
    a, ref = np.clip(a, 0.0, 1.0), np.clip(ref, 0.0, 1.0)
    return float(np.sqrt(np.mean((a - ref) ** 2)) / ref.mean())


def orbit(cam, start, f, step_deg=2.0, centre=Vector((0.0, 0.0, 0.6))):
    """Camera turned f steps about the vertical axis through the scene's centre."""
    rot = Matrix.Rotation(math.radians(step_deg * f), 4, "Z")
    cam.matrix_world = Matrix.Translation(centre) @ rot @ Matrix.Translation(-centre) @ start


def set_camera(session):
    session.set_camera(export._camera(bpy.context.evaluated_depsgraph_get()))


def run_orbit(session, cam, start, W, H, refs, variant, frames=48, check=(16, 32, 47)):
    """Orbits for `frames` frames; error against 1024-sample references at the check frames."""
    denoise, history, flags = variant
    errs, shot, stats = [], None, None
    for f in range(frames):
        orbit(cam, start, f)
        set_camera(session)
        img = session.render_frame(W, H, core.Realtime.make(
            f, reset=f == 0, denoise=denoise if isinstance(denoise, int) else 0, history_frames=history,
            restir_flags=flags))
        if f == 0:
            stats = session.frame_stats()
        if denoise == "frame":
            session.denoise()
            img = session.get_pass(core.PASS_DENOISED, W, H)
        if f in check:
            cur = rgb(img, W, H).copy()
            if f not in refs:
                refs[f] = rgb(session.render_samples(W, H, 0, 1024), W, H)
            errs.append(rel_rmse(cur, refs[f]))
            shot = cur
    return float(np.mean(errs)), shot, stats


# "none" and "history" have no denoiser, so the history's reprojection shows undisguised.
VARIANTS = (("none", (0, 0, 0)), ("history", (0, 32, 0)), ("per-frame", ("frame", 0, 0)), ("temporal", (1, 32, 0)),
            ("upscale", (2, 32, 0)))
NO_LENS_VARIANTS = (("history, no lens inverse", (0, 32, NO_LENS)), ("temporal, no lens inverse", (1, 32, NO_LENS)),
                    ("upscale, no lens inverse", (2, 32, NO_LENS)))


def motion():
    """Orbiting camera: with the lens inverse the history follows the scene through the lens."""
    results, shots = {}, []
    # A cubemap pixel spans 90 / 80 = 1.1 degrees, a 320-pixel perspective one 0.17: wider
    # pixels lose more history to the surface test on grazing floors, so the cubemap is
    # compared with a perspective camera of the same pixel size (52 pixels for 54 degrees).
    for name, (W, H) in (("perspective", (320, 200)), ("basic", (320, 200)), ("advanced", (320, 200)),
                         ("perspective, 1.1 deg pixels", (52, 32)), ("cubemap", (320, 200)),
                         ("blenser", (320, 200))):
        lens = not name.startswith("perspective")
        scene = build((W, H), **CAMERAS[name.split(",")[0]])
        session = session_for(scene)
        cam = scene.camera
        start = cam.matrix_world.copy()
        refs = {}
        res = {}
        for label, variant in VARIANTS + (NO_LENS_VARIANTS if lens else ()):
            err, shot, stats = run_orbit(session, cam, start, W, H, refs, variant)
            res[label] = err
            res["lens_bake_ms"] = max(res.get("lens_bake_ms", 0.0), stats["lens_bake_ms"])  # first run bakes
            if label == "temporal":
                res["lens_reprojection"] = stats["lens_reprojection"]
                res["lens_folded"] = stats["lens_folded"]
                res["lens_noisy"] = stats["lens_noisy"]
                if (W, H) == (320, 200):
                    shots.append(np.clip(shot, 0, 1))
            report(f"motion      {name:28s} {label:26s} error while orbiting {err * 100:6.2f} %")
        if (W, H) == (320, 200):
            shots.append(np.clip(refs[47], 0, 1))
        if lens:
            report(f"motion      {name:28s} lens reprojection {res['lens_reprojection']}, "
                   f"folded cells {res['lens_folded'] * 100:.3f} %, noisy samples {res['lens_noisy']}, "
                   f"bake {res['lens_bake_ms']:.0f} ms")
        results[name] = res
        session.close()
    T.save_png(shots, os.path.join(OUT, "motion.png"))
    # The cameras see different images (depth of field, distortion, a whole sphere), so each
    # is judged by what its history gains over no history (no denoiser: the reprojection
    # shows undisguised), against a perspective camera's gain; the basic camera has the
    # perspective camera's field of view and must also match its temporal error.
    gain = {n: r["history"] / r["none"] for n, r in results.items()}
    # The done-when names the three template cameras; the blenser lens is reported alongside.
    base = {"basic": "perspective", "advanced": "perspective", "cubemap": "perspective, 1.1 deg pixels",
            "blenser": "perspective"}
    persp = results["perspective"]["temporal"]
    ok = (all(gain[n] <= 1.1 * gain[b] and results[n]["lens_reprojection"] == 1 for n, b in base.items()
              if n != "blenser")
          and results["basic"]["temporal"] <= 1.1 * persp)
    for n in gain:
        r = results[n]
        report(f"motion      {n:28s} history / no history {gain[n]:.3f}"
               + (f" (zero motion vectors: {r['history, no lens inverse'] / r['none']:.3f})" if n in base else "")
               + f"; temporal / per-frame {r['temporal'] / r['per-frame']:.3f}")
    report(f"motion      history gains as much through each template camera as through perspective of equal pixel size "
           f"(within 10 %), basic matches perspective's {persp * 100:.2f} %: {'PASS' if ok else 'FAIL'}")
    data["motion"] = dict(results, passed=ok)


def fold():
    """A lens without an inverse: moving frames start a fresh history (plain accumulation)."""
    W, H = 320, 200
    scene = build((W, H), **CAMERAS["fold"])
    session = session_for(scene)
    cam = scene.camera
    start = cam.matrix_world.copy()
    refs, res, shots = {}, {}, []
    for label, variant in (("per-frame", ("frame", 0, 0)), ("history, no denoiser", (0, 32, 0)),
                           ("temporal", (1, 32, 0)),
                           ("history, no denoiser, zero motion (m8)", (0, 32, NO_LENS)),
                           ("temporal, zero motion (m8)", (1, 32, NO_LENS))):
        err, shot, stats = run_orbit(session, cam, start, W, H, refs, variant)
        res[label] = err
        if label == "temporal":
            res["lens_reprojection"] = stats["lens_reprojection"]
            res["lens_folded"] = stats["lens_folded"]
        shots.append(np.clip(shot, 0, 1))
        report(f"fold        {label:40s} error while orbiting {err * 100:6.2f} %")
    shots.append(np.clip(refs[47], 0, 1))
    # Then still: the history must accumulate again (milestone 8.1).
    orbit(cam, start, 47)
    set_camera(session)
    still = []
    for f in range(48, 48 + 128):
        img = session.render_frame(W, H, core.Realtime.make(f, reset=False, denoise=1, history_frames=32))
        if f in (49, 48 + 127):
            still.append(rel_rmse(rgb(img, W, H), refs[47]))
    res["still after 1 frame"], res["still after 128 frames"] = still
    report(f"fold        lens reprojection {res['lens_reprojection']}, folded cells {res['lens_folded'] * 100:.1f} %")
    report(f"fold        still: error {still[0] * 100:.2f} % after 1 frame, {still[1] * 100:.2f} % after 128")
    T.save_png(shots, os.path.join(OUT, "fold.png"))
    ok = (res["lens_reprojection"] == 0 and res["temporal"] <= 1.1 * res["per-frame"]
          and still[1] < 0.5 * still[0])
    report(f"fold        falls back (no inverse), no worse than the per-frame denoiser, refines when still: "
           f"{'PASS' if ok else 'FAIL'}")
    data["fold"] = dict(res, passed=ok)
    session.close()


def fps():
    W, H = (2560, 1341) if "--wide" in sys.argv else (1920, 1080)  # --wide: T-44's window
    results, ok = {}, True
    cases = [(n, CAMERAS[n]) for n in ("perspective", "basic", "advanced", "cubemap")]
    if "--blenser" in sys.argv:
        cases.append(("blenser lens", CAMERAS["blenser"]))
    for name, case in cases:
        scene = build((W, H), **case)
        session = session_for(scene)
        cam = scene.camera
        start = cam.matrix_world.copy()
        for label, kw in (("full, temporal", dict(denoise=1, max_bounces=4)),
                          ("full, upscale", dict(denoise=2, max_bounces=4))):
            times, bake = [], 0.0
            for f in range(60):
                orbit(cam, start, f, step_deg=0.1)
                set_camera(session)
                session.render_frame_pinned(W, H, core.Realtime.make(f, reset=f == 0, **kw))
                st = session.frame_stats()
                bake = max(bake, st["lens_bake_ms"])
                if f >= 10:
                    times.append(st)
            med = {k: float(np.median([t[k] for t in times])) for k in times[0]}
            med["lens_bake_ms"] = bake
            results[f"{name} {label}"] = med
            report(f"fps         {name:12s} {label:15s} {med['total_ms']:5.1f} ms = {1000 / med['total_ms']:3.0f} fps "
                   f"(restir {med['restir_ms']:.2f}, paths {med['path_ms']:.2f}, denoise {med['denoise_ms']:.2f}; "
                   f"lens bake {bake:.0f} ms, reprojection {int(med['lens_reprojection'])})")
            if name in ("basic", "advanced", "cubemap") and label == "full, upscale":
                ok = ok and med["total_ms"] <= 1000 / 30
        session.close()
    report(f"fps         template cameras, full + upscale denoiser at 30 fps or more: {'PASS' if ok else 'FAIL'}")
    data["fps"] = dict(results, passed=ok)


for test in (t for t in TESTS if not t.startswith("--")):
    globals()[test]()
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(data, f, indent=1, default=float)
