"""Milestone 6 checks: render passes against Cycles, adaptive sampling, the OptiX
denoiser and animation rendering, all through Blender's render operator.

    blender -b --factory-startup --python scripts/milestone6_tests.py -- [out_dir] [tests...]

tests: passes adaptive denoise animation (default: all)
"""

import json
import math
import os
import sys
import time

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from mirage import engine  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "milestone6"))
TESTS = args[1:] or ["passes", "adaptive", "denoise", "animation"]
summary = []
data = {}


def report(line):
    summary.append(line)
    print(line, flush=True)


def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def build(res=(320, 200)):
    scene = T.empty_scene(*res)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.6)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=12)
    gold, _ = T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.25)
    glass, _ = T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0)
    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.4)
    white = T.diffuse_material("white", (0.8, 0.8, 0.8))
    for i, mat in enumerate((gold, glass, red, white)):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=64, ring_count=32,
                     radius=0.6, location=(-2.1 + 1.4 * i, 0, 0.6))
    T.add_light(scene, "AREA", (1.5, -2.0, 3.0), 300.0, rotation=(0.6, 0.3, 0), size=1.0)
    cam = T.add_camera(scene, (0, -7.0, 1.6), (0, 0, 0), lens=35)
    look_at(cam, (0, 0, 0.6))
    return scene


def read_exr(path):
    """{channel name: array (h, w), rows bottom to top} for every subimage."""
    channels = {}
    inp = oiio.ImageInput.open(path)
    sub = 0
    while inp.seek_subimage(sub, 0):
        spec = inp.spec()
        pixels = inp.read_image(sub, 0, 0, spec.nchannels, "float")
        for c, name in enumerate(spec.channelnames):
            channels[name] = np.flipud(np.asarray(pixels)[:, :, c]).astype(np.float64)
        sub += 1
    inp.close()
    return channels


def layer(channels, pass_name, comps):
    keys = [k for k in channels if k.split(".")[-2:-1] == [pass_name]]
    out = []
    for c in comps:
        match = [k for k in keys if k.endswith("." + c)]
        if not match:
            raise KeyError(f"{pass_name}.{c} not in {sorted(channels)[:12]}...")
        out.append(channels[match[0]])
    return np.stack(out, axis=2)


def render_multilayer(scene, path):
    scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"  # Blender 5: multilayer EXR
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return read_exr(path)


def rgb(channels):
    return layer(channels, "Combined", "RGB")


def rel_rmse(img, ref):
    return float(np.sqrt(np.mean((img - ref) ** 2)) / np.mean(ref))


def norm_rmse(img, ref):
    """RMS of the error that adaptive sampling bounds: |R+G+B difference| / sqrt(R+G+B)."""
    i = ref.sum(2)
    return float(np.sqrt(np.mean(((img - ref).sum(2) / (1e-4 + np.where(i < 1, np.sqrt(i), i))) ** 2)))


# --- Passes against Cycles --------------------------------------------------------------

def passes():
    folder = os.path.join(OUT, "passes")
    scene = build()
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    T.setup_cycles(scene, 64)
    cyc = render_multilayer(scene, os.path.join(folder, "cycles.exr"))
    T.setup_mirage(scene, 64)
    tlx = render_multilayer(scene, os.path.join(folder, "mirage.exr"))

    zc, zt = layer(cyc, "Depth", "Z")[:, :, 0], layer(tlx, "Depth", "Z")[:, :, 0]
    hit = (zc < 1e5) & (zt < 1e5)
    z_err = float(np.median(np.abs(zt[hit] - zc[hit]) / zc[hit]))
    miss_c, miss_t = float(zc[~hit].max()) if (~hit).any() else 0, float(zt[~hit].max()) if (~hit).any() else 0
    nc, nt = layer(cyc, "Normal", "XYZ"), layer(tlx, "Normal", "XYZ")
    lit = np.linalg.norm(nc, axis=2) > 0.5
    n_err = float(np.median(np.linalg.norm(nt - nc, axis=2)[lit]))
    n_mean = float(np.mean(np.linalg.norm(nt - nc, axis=2)[lit]))
    data["passes"] = {"depth_median_rel": z_err, "miss_cycles": miss_c, "miss_mirage": miss_t,
                      "normal_median": n_err, "normal_mean": n_mean}
    zmax = float(np.percentile(zc[hit], 99))
    vis = [np.repeat(np.clip(z / zmax, 0, 1)[:, :, None], 3, axis=2) for z in (zc, zt)]
    T.save_png(vis + [nc * 0.5 + 0.5, nt * 0.5 + 0.5], os.path.join(folder, "depth_normal.png"))
    ok = z_err < 1e-3 and n_err < 0.02
    report(f"passes        Depth median rel. diff {z_err:.2e} (miss: Cycles {miss_c:.3g}, Mirage {miss_t:.3g}) | "
           f"Normal median |diff| {n_err:.4f}, mean {n_mean:.4f} | {'PASS' if ok else 'FAIL'}")


# --- Adaptive sampling --------------------------------------------------------------------

def mirage_render(scene, path, samples, adaptive=0.0, denoise=False, seed=0):
    T.setup_mirage(scene, samples, seed=seed)
    props = scene.mirage
    props.use_adaptive_sampling = adaptive > 0
    props.adaptive_threshold = adaptive or 0.01
    props.adaptive_min_samples = 16  # as cycles_render sets for Cycles
    props.use_denoising = denoise
    ch = render_multilayer(scene, path)
    return rgb(ch), dict(engine.render_stats), ch


def build_cornell(res=256, glass=False):
    """Cornell box. Without glass the walls converge at different rates and every pixel
    costs about the same; with a glass sphere caustic noise keeps most pixels sampling."""
    scene = T.empty_scene(res)
    white = T.diffuse_material("white", (0.73, 0.73, 0.73))
    red = T.diffuse_material("red", (0.63, 0.065, 0.05))
    green = T.diffuse_material("green", (0.14, 0.45, 0.091))
    r90 = math.radians(90)
    for mat, loc, rot in ((white, (0, 0, 0), (0, 0, 0)), (white, (0, 0, 2), (0, 0, 0)),
                          (white, (0, 1, 1), (r90, 0, 0)), (red, (-1, 0, 1), (0, r90, 0)),
                          (green, (1, 0, 1), (0, r90, 0))):
        T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=2.0, location=loc, rotation=rot)
    if glass:
        mat, _ = T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0)
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=64, ring_count=32,
                     radius=0.35, location=(0.3, -0.2, 0.35))
    else:
        box = T.add_object(bpy.ops.mesh.primitive_cube_add, white, size=0.6, location=(0.35, -0.3, 0.3))
        box.rotation_euler = (0, 0, math.radians(17))
    tall = T.add_object(bpy.ops.mesh.primitive_cube_add, white, size=0.6, location=(-0.35, 0.3, 0.6))
    tall.scale = (1, 1, 2)
    tall.rotation_euler = (0, 0, math.radians(-17))
    T.add_light(scene, "AREA", (0, 0, 1.99), 30.0, visible_camera=False, size=0.5)
    T.add_camera(scene, (0, -3.6, 1), (r90, 0, 0), lens=36.0 / (2.0 * math.tan(math.radians(20))))
    return scene


def cycles_render(scene, path, samples, adaptive=0.0):
    T.setup_cycles(scene, samples)
    c = scene.cycles
    c.use_adaptive_sampling = adaptive > 0
    c.adaptive_threshold = adaptive or 0.01
    c.adaptive_min_samples = 16
    scene.view_layers[0].cycles.pass_debug_sample_count = True
    t0 = time.perf_counter()
    ch = render_multilayer(scene, path)
    return rgb(ch), time.perf_counter() - t0, layer(ch, "Debug Sample Count", "X")[:, :, 0]


MAX_SPP = 4096


def adaptive():
    folder = os.path.join(OUT, "adaptive")
    scene = build_cornell()
    scene.mirage.use_pass_sample_count = True
    ref, _, _ = mirage_render(scene, os.path.join(folder, "reference_32768.exr"), 32768, seed=7)
    rows = []
    for spp in (512, 1024, 2048, 4096):
        img, st, _ = mirage_render(scene, os.path.join(folder, f"uniform_{spp}.exr"), spp)
        rows.append({"mode": "uniform", "mean_spp": spp, "seconds": st["render_s"], "raw": rel_rmse(img, ref),
                     "nraw": norm_rmse(img, ref), "ratio": float(np.mean(img) / np.mean(ref))})
    # Uniform error^2 = a / N + b, where b is the reference's own noise; for both metrics.
    n = np.array([r["mean_spp"] for r in rows], dtype=float)
    fit = {}
    for key in ("raw", "nraw"):
        e2 = np.array([r[key] ** 2 for r in rows])
        a, b = np.linalg.lstsq(np.stack([1 / n, np.ones_like(n)], 1), e2, rcond=None)[0]
        fit[key] = (a, max(b, 0.0))
    sec_per_spp = float(np.polyfit(n, [r["seconds"] for r in rows], 1)[0])
    maps = {}
    for thr in (0.05, 0.02, 0.01):
        img, st, ch = mirage_render(scene, os.path.join(folder, f"adaptive_{thr}.exr"), MAX_SPP, adaptive=thr)
        count = layer(ch, "Debug Sample Count", "X")[:, :, 0]
        maps[thr] = count
        rows.append({"mode": f"adaptive {thr}", "mean_spp": float(count.mean()), "seconds": st["render_s"],
                     "raw": rel_rmse(img, ref), "nraw": norm_rmse(img, ref),
                     "ratio": float(np.mean(img) / np.mean(ref))})
    for r in rows:
        for key, name in (("raw", "error"), ("nraw", "nerror")):
            a, b = fit[key]
            r[name] = float(np.sqrt(max(r[key] ** 2 - b, 1e-12)))
            r[name + "_uniform_s"] = float(a / r[name] ** 2 * sec_per_spp)
        r["speedup"] = r["nerror_uniform_s"] / r["seconds"]
        report(f"adaptive      {r['mode']:15s} mean spp {r['mean_spp']:7.1f} | {r['seconds']:6.2f} s | "
               f"rel. RMSE {r['error'] * 100:.3f} % (uniform needs {r['error_uniform_s']:.2f} s) | "
               f"normalised RMSE {r['nerror']:.4f} (uniform needs {r['nerror_uniform_s']:.2f} s: "
               f"x{r['speedup']:.2f}) | mean ratio {r['ratio']:.4f}")

    # Cycles at the same settings: how much of the uniform time does adaptive sampling save?
    _, t_cu, _ = cycles_render(scene, os.path.join(folder, "cycles_uniform.exr"), MAX_SPP)
    _, t_ca, cyc = cycles_render(scene, os.path.join(folder, "cycles_adaptive_0.01.exr"), MAX_SPP, 0.01)
    cyc_spp = cyc * MAX_SPP if cyc.max() <= 1.0 else cyc  # Cycles stores the fraction of the samples
    tlx = maps[0.01]
    t_tu = next(r for r in rows if r["mode"] == "uniform" and r["mean_spp"] == MAX_SPP)["seconds"]
    t_ta = next(r for r in rows if r["mode"] == "adaptive 0.01")["seconds"]
    corr = float(np.corrcoef(cyc_spp.ravel(), tlx.ravel())[0, 1])
    report(f"adaptive      at 0.01, {MAX_SPP} max: Cycles mean spp {cyc_spp.mean():.0f}, adaptive/uniform time "
           f"{t_ca:.2f}/{t_cu:.2f} s = {t_ca / t_cu:.2f} | Mirage mean spp {tlx.mean():.0f}, "
           f"{t_ta:.2f}/{t_tu:.2f} s = {t_ta / t_tu:.2f} | sample maps correlate {corr:.3f}")
    vis = [np.repeat((m / MAX_SPP)[:, :, None], 3, axis=2) for m in (cyc_spp, tlx)]
    T.save_png(vis, os.path.join(folder, "sample_counts_cycles_mirage.png"))
    data["adaptive"] = {"rows": rows, "reference_noise": float(np.sqrt(b)),
                        "cycles_mean_spp": float(cyc_spp.mean()), "mirage_mean_spp": float(tlx.mean()),
                        "cycles_time_ratio": t_ca / t_cu, "mirage_time_ratio": t_ta / t_tu,
                        "map_correlation": corr}
    bias_ok = all(abs(r["ratio"] - 1) < 0.005 for r in rows)
    spp = [next(r for r in rows if r["mode"] == f"adaptive {t}")["mean_spp"] for t in (0.05, 0.02, 0.01)]
    monotone = spp[0] < spp[1] < spp[2] < MAX_SPP
    report("adaptive      unbiased within 0.5 %, fewer samples at looser thresholds, adaptive/uniform time "
           "no worse than Cycles': " + ("PASS" if bias_ok and monotone and t_ta / t_tu <= t_ca / t_cu + 0.1
                                        else "FAIL"))


# --- Denoiser ---------------------------------------------------------------------------------

def denoise():
    folder = os.path.join(OUT, "denoise")
    scene = build((480, 300))
    scene.mirage.use_pass_denoising_data = True
    ref, _, _ = mirage_render(scene, os.path.join(folder, "reference_8192.exr"), 8192, seed=7)
    strip = []
    results = []
    for spp in (4, 16, 64):
        _, st, ch = mirage_render(scene, os.path.join(folder, f"denoised_{spp}.exr"), spp, denoise=True)
        noisy = layer(ch, "Noisy Image", "RGB")
        den = rgb(ch)
        e_noisy, e_den = rel_rmse(noisy, ref), rel_rmse(den, ref)
        results.append({"spp": spp, "noisy": e_noisy, "denoised": e_den, "passes_s": st["passes_s"],
                        "mean_ratio": float(np.mean(den) / np.mean(ref))})
        report(f"denoise       {spp:3d} spp: rel. RMSE noisy {e_noisy * 100:.2f} % -> denoised {e_den * 100:.2f} % | "
               f"mean ratio {np.mean(den) / np.mean(ref):.4f} | passes + denoise {st['passes_s'] * 1000:.0f} ms")
        if spp == 16:
            strip = [noisy, den, ref]
            albedo = layer(ch, "Denoising Albedo", "RGB")
            normal = layer(ch, "Denoising Normal", "XYZ")
            T.save_png([albedo, normal * 0.5 + 0.5], os.path.join(folder, "guides_16.png"))
    T.save_png(strip, os.path.join(folder, "noisy_denoised_reference_16.png"))
    data["denoise"] = results
    ok = all(r["denoised"] < r["noisy"] * 0.5 and abs(r["mean_ratio"] - 1) < 0.02 for r in results)
    report("denoise       error at least halved, mean within 2 %: " + ("PASS" if ok else "FAIL"))


# --- Animation ------------------------------------------------------------------------------

def animation():
    folder = os.path.join(OUT, "animation")
    scene = build()
    T.setup_mirage(scene, 64)
    scene.mirage.use_denoising = True
    sphere = next(o for o in scene.objects if o.type == "MESH" and o.active_material
                  and o.active_material.name == "red")
    sphere.location = (0.7, 0, 0.6)
    sphere.keyframe_insert("location", frame=1)
    sphere.location = (0.7, 0, 1.6)
    sphere.keyframe_insert("location", frame=3)
    scene.frame_start, scene.frame_end = 1, 3
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = os.path.join(folder, "frame_####")
    bpy.ops.render.render(animation=True)
    frames = []
    for f in (1, 2, 3):
        img = bpy.data.images.load(os.path.join(folder, f"frame_{f:04d}.exr"))
        w, h = img.size
        frames.append(np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3])
        bpy.data.images.remove(img)
    diffs = [float(np.abs(frames[i + 1] - frames[i]).mean()) for i in range(2)]
    T.save_png(frames, os.path.join(folder, "frames.png"))
    ok = all(d > 1e-3 for d in diffs)
    data["animation"] = {"frame_diffs": diffs}
    report(f"animation     3 frames written; mean |frame difference| {diffs[0]:.4f}, {diffs[1]:.4f} | "
           + ("PASS" if ok else "FAIL"))


for name in TESTS:
    globals()[name]()
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write("\n".join(summary) + "\n")
with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(data, f, indent=1)
print("\n=== Milestone 6 summary ===")
for line in summary:
    print(line)
