"""Quick real-time mode check: per-frame noise and the mean of many frames against a
converged progressive render, then frame times at 1920 x 1080.

    blender -b --factory-startup --python scripts/realtime_smoke.py -- [cornell|lights]
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

from mirage import core, export  # noqa: E402


def build_cornell():
    M6 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "milestone6_tests.py")
    ns = {"__file__": M6}
    src = open(M6).read()
    exec(src.split("def read_exr")[0].replace("TESTS = args[1:]", "TESTS = []"), ns)
    exec("def build_cornell" + src.split("def build_cornell")[1].split("def adaptive")[0], ns)
    return ns["build_cornell"](256)


def build_lights(count=64):
    """A floor with a few objects under many small coloured point lights."""
    scene = T.empty_scene(256)
    T.set_world(scene, (0.02, 0.02, 0.025), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)), size=20)
    for i in range(6):
        a = i * math.tau / 6
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material(f"s{i}", (0.7, 0.7, 0.7)),
                     smooth=True, radius=0.5, location=(2.5 * math.cos(a), 2.5 * math.sin(a), 0.5))
    rng = np.random.default_rng(3)
    for i in range(count):
        x, y = rng.uniform(-6, 6, 2)
        light = T.add_light(scene, "POINT", (x, y, rng.uniform(0.3, 2.0)), 15.0, shadow_soft_size=0.05)
        light.data.color = tuple(rng.uniform(0.2, 1.0, 3))
        light.visible_camera = False
    T.add_camera(scene, (0, -9, 6), (math.radians(55), 0, 0), lens=30)
    return scene


which = (T.script_args() or ["cornell"])[0]
scene = build_cornell() if which == "cornell" else build_lights()
depsgraph = bpy.context.evaluated_depsgraph_get()
session = core.Session()
_, _, world = export.export_scene(session, depsgraph)
session.set_settings(world_color=world, max_bounces=12)
W = H = 256
ref = session.render_samples(W, H, 0, 4096).reshape(H, W, 4)[:, :, :3]
VARIANTS = {
    "plain": dict(restir=False, radiance_cache=False),
    "ris": dict(radiance_cache=False, spatial=0, temporal=False),
    "temporal": dict(radiance_cache=False, spatial=0),
    "spatial": dict(radiance_cache=False, temporal=False),
    "restir": dict(radiance_cache=False),
    "restir+cache": {},
    "cache": dict(restir=False),
    "restir_vis": dict(radiance_cache=False, restir_flags=1),
    "restir_spathist": dict(radiance_cache=False, restir_flags=2),
    "restir_vis_spathist": dict(radiance_cache=False, restir_flags=3),
}
chosen = T.script_args()[1].split(",") if len(T.script_args()) > 1 else ["plain", "restir", "restir+cache"]
for label, kw in ((k, VARIANTS[k]) for k in chosen):
    acc = np.zeros((H, W, 3))
    n = 256
    errs = []
    for f in range(n):
        img = session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, denoise=False, **kw))
        one = img.reshape(H, W, 4)[:, :, :3]
        acc += one
        if f >= 16:
            errs.append(np.sqrt(np.mean((one - ref) ** 2)) / ref.mean())
    acc /= n
    st = session.frame_stats()
    print(f"RT {which} {label:13s} mean ratio {acc.mean() / ref.mean():.4f} | 1-frame rel. RMSE "
          f"{np.mean(errs) * 100:.1f} % | {n}-frame rel. RMSE "
          f"{np.sqrt(np.mean((acc - ref) ** 2)) / ref.mean() * 100:.2f} % | frame {st['total_ms']:.2f} ms")

if "--no-timing" in sys.argv:
    sys.exit(0)
W, H = 1920, 1080
for label, kw in (("plain", dict(restir=False, radiance_cache=False, denoise=False)),
                  ("full, no denoiser", dict(denoise=False)),
                  ("full + temporal denoiser", {}),
                  ("full + upscale denoiser", dict(denoise=2)),
                  ("upscale, 4 bounces", dict(denoise=2, max_bounces=4)),
                  ("upscale, 4 b., pinned", dict(denoise=2, max_bounces=4, pinned=True))):
    times = []
    pinned = kw.pop("pinned", False)
    for f in range(40):
        rt = core.Realtime.make(f, reset=f == 0, **kw)
        if pinned:
            session.render_frame_pinned(W, H, rt)
        else:
            session.render_frame(W, H, rt)
        if f >= 10:
            times.append(session.frame_stats())
    med = {k: float(np.median([t[k] for t in times])) for k in times[0]}
    print(f"RT {which} 1080p {label:24s} total {med['total_ms']:.1f} ms = {1000 / med['total_ms']:.0f} fps "
          f"(restir {med['restir_ms']:.2f}, path {med['path_ms']:.2f}, cache {med['cache_ms']:.2f}, "
          f"denoise {med['denoise_ms']:.2f}, rest {med['total_ms'] - med['restir_ms'] - med['path_ms'] - med['cache_ms'] - med['denoise_ms']:.2f})")
