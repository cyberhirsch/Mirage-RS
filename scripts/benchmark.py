"""T-12: time to equal quality, Mirage RS against Cycles (OptiX).

    blender -b --factory-startup --python scripts/benchmark.py -- out_dir STAGE SCENE [options]

STAGE:
    ref    Cycles reference: two halves of --ref-samples (seeds 101 and 102), capped at
           --ref-minutes; writes ref/<scene>_a.exr, _b.exr and ref/<scene>.json with the
           reference's own noise (relative MSE of the mean of the halves, from their difference).
    sweep  Error over time for both engines in three configurations:
             plain     fixed samples 1, 2, 4, ... until the error is below 0.35 %;
             adaptive  noise threshold 0.5, 0.2, 0.1, ... (max 16,384 samples);
             denoised  the adaptive sweep plus the OptiX denoiser in both engines.
           Each point: render time as the median of 3 runs, relative MSE against the reference.
           Writes sweep/<scene>.json. --configs plain[,adaptive,denoised] picks configurations,
           --runs the timed runs per point (default 3).
    time   Mirage alone at --samples (default 256) fixed samples, --runs timed renders (default
           3); prints the median render time and the mean pixel value (A/B of kernel changes,
           e.g. with TLX_PORTS_OFF set in the environment). --engine CYCLES times Cycles (OptiX)
           the same way, warm, so both can sit in one column on one card.
SCENE: cornell, veach, materials, sky, instances, heavy, lens, or blend:<path.blend> for a
production scene (its active scene and camera, resolution kept).

Relative MSE: mean over pixels and channels of (x - ref)^2 / (ref^2 + 0.01), minus the
reference's own noise. 1 % error = 0.01.

Render time only: Mirage reports its render (and, denoised, its denoising) time itself;
Cycles' render time runs from its first "Sample" status to the end of the render, so scene
sync and kernel loading stay out. Both are logged separately, as is the GPU load before
each run. Settings as milestone 7: no clamping, Filter Glossy 0, light threshold 0, box
filter, 12 bounces of every kind, Cycles persistent data on (no re-sync between runs).
scripts/benchmark_report.py turns the JSON into curves and the table."""

import json
import math
import os
import statistics
import subprocess
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
import tlx_burnin  # noqa: E402

args = T.script_args()
OUT, STAGE, SCENE = os.path.abspath(args[0]), args[1], args[2]
OPTS = dict(zip(args[3::2], args[4::2]))
REF_SAMPLES = int(OPTS.get("--ref-samples", 65536))
REF_MINUTES = float(OPTS.get("--ref-minutes", 20))
RUNS = int(OPTS.get("--runs", 3))
CONFIGS = OPTS.get("--configs", "plain,adaptive,denoised").split(",")
STOP_ERROR = 0.0035          # a sweep stops once the error is below this (brackets 0.5 %)
MAX_SAMPLES = 16384
POINT_LIMIT_S = 240.0        # a sweep stops once one render takes longer
THRESHOLDS = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.0025, 0.00125]
EPS = 0.01


# --- Scenes --------------------------------------------------------------------------------

def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def _stage(scene):
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=12)
    cam = T.add_camera(scene, (0, -7.0, 1.6), (0, 0, 0), lens=35)
    look_at(cam, (0, 0, 0.8))


def build_cornell():
    """Milestone 6's Cornell box, 768 x 768."""
    scene = T.empty_scene(768)
    white = T.diffuse_material("white", (0.73, 0.73, 0.73))
    red = T.diffuse_material("red", (0.63, 0.065, 0.05))
    green = T.diffuse_material("green", (0.14, 0.45, 0.091))
    r90 = math.radians(90)
    for mat, loc, rot in ((white, (0, 0, 0), (0, 0, 0)), (white, (0, 0, 2), (0, 0, 0)),
                          (white, (0, 1, 1), (r90, 0, 0)), (red, (-1, 0, 1), (0, r90, 0)),
                          (green, (1, 0, 1), (0, r90, 0))):
        T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=2.0, location=loc, rotation=rot)
    box = T.add_object(bpy.ops.mesh.primitive_cube_add, white, size=0.6, location=(0.35, -0.3, 0.3))
    box.rotation_euler = (0, 0, math.radians(17))
    tall = T.add_object(bpy.ops.mesh.primitive_cube_add, white, size=0.6, location=(-0.35, 0.3, 0.6))
    tall.scale = (1, 1, 2)
    tall.rotation_euler = (0, 0, math.radians(-17))
    T.add_light(scene, "AREA", (0, 0, 1.99), 30.0, visible_camera=False, size=0.5)
    T.add_camera(scene, (0, -3.6, 1), (r90, 0, 0), lens=36.0 / (2.0 * math.tan(math.radians(20))))
    return scene


def build_veach():
    """Milestone 3's Veach MIS scene, 960 x 640."""
    scene = T.empty_scene(960, 640)
    T.set_world(scene, (1, 1, 1), 0.01)
    cam = T.add_camera(scene, (0, -6.0, 2.4), (0, 0, 0), lens=40)
    look_at(cam, (0, 0, 0.4))
    light_center = Vector((0, 2.5, 2.6))
    for i, rough in enumerate((0.05, 0.12, 0.25, 0.5)):
        c = Vector((0, -1.3 + 0.8 * i, 0.15 * i))
        n = ((cam.location - c).normalized() + (light_center - c).normalized()).normalized()
        mat, _ = T.principled_material(f"plate{i}", base_color=(0.8, 0.8, 0.8), metallic=1.0, roughness=rough)
        plate = T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=1.0, location=c,
                             rotation=(math.atan2(-n.y, n.z), 0, 0))
        plate.scale = (4.0, 0.7, 0.03)
    for i, radius in enumerate((0.03, 0.1, 0.3, 0.9)):
        T.add_light(scene, "POINT", (-2.4 + 1.6 * i, 2.5, 2.6), 80.0, shadow_soft_size=radius)
    return scene


def build_materials():
    """Milestone 3's materials scene (red, gold, glass, frosted glass, texture), 1200 x 500."""
    scene = T.empty_scene(1200, 500)
    T.set_world(scene, (1, 1, 1), 0.1)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=20)
    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.3)
    gold, _ = T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.25)
    glass, _ = T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0, ior=1.45)
    frosted, _ = T.principled_material("frosted", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.4,
                                       ior=1.45)
    textured, p = T.principled_material("textured", roughness=0.5)
    image = bpy.data.images.new("grid", 512, 512)
    image.generated_type = "COLOR_GRID"
    tex = textured.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    textured.node_tree.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    for i, mat in enumerate((red, gold, glass, frosted, textured)):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=96, ring_count=48,
                     radius=0.45, location=(-2.2 + 1.1 * i, 0, 0.45))
    T.add_light(scene, "AREA", (0, -1.0, 4.0), 600.0, size=2.0, visible_camera=False)
    cam = T.add_camera(scene, (0, -6.5, 1.6), (0, 0, 0), lens=50)
    look_at(cam, (0, 0, 0.45))
    return scene


def build_sky():
    """Milestone 4's HDRI scene: gold, chrome, glass and red spheres under a rotated sky, 960 x 540."""
    scene = T.empty_scene(960, 540)
    T.set_world_environment(scene, T.synthetic_sky(), 1.0, rotation=(0.25, 0.0, 1.1))
    _stage(scene)
    gold, _ = T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.2)
    chrome, _ = T.principled_material("chrome", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.05)
    glass, _ = T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0)
    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.4)
    for i, mat in enumerate((gold, chrome, glass, red)):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=96, ring_count=48,
                     radius=0.6, location=(-2.1 + 1.4 * i, 0, 0.6))
    return scene


def build_instances():
    """Milestone 4's 900 instances of one mesh under a sun and sky colour, 960 x 540."""
    scene = T.empty_scene(960, 540)
    T.set_world(scene, (0.6, 0.7, 1.0), 0.5)
    _stage(scene)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(0.6, 0.2, 0.5), angle=math.radians(3))
    red, _ = T.principled_material("inst", base_color=(0.7, 0.3, 0.2), roughness=0.35)
    src = T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, red, smooth=True, subdivisions=3, radius=0.12)
    rng = np.random.default_rng(4)
    for i in range(899):
        obj = bpy.data.objects.new(f"inst{i}", src.data)
        obj.location = (rng.uniform(-3, 3), rng.uniform(-2, 4), 0.12)
        obj.scale = (rng.uniform(0.5, 1.5),) * 3
        scene.collection.objects.link(obj)
    return scene


def build_heavy():
    """Tier 2: about 8.4 M triangles. A displaced terrain (2,000 x 2,000 quads), a dense
    glass ico sphere, a frosted glass torus knot of spheres and metal spheres under the
    HDRI sky, 1280 x 720."""
    scene = T.empty_scene(1280, 720)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=400.0), 1.0, rotation=(0.0, 0.0, 2.3))
    ground, _ = T.principled_material("ground", base_color=(0.45, 0.4, 0.33), roughness=0.8)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2001, y_subdivisions=2001, size=24)
    terrain = bpy.context.active_object
    terrain.data.materials.append(ground)
    n = len(terrain.data.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    terrain.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    x, y = co[:, 0], co[:, 1]
    co[:, 2] = (0.35 * np.sin(0.7 * x) * np.cos(0.5 * y) + 0.08 * np.sin(3.1 * x + 1.3 * y)
                + 0.02 * np.sin(11.0 * x) * np.sin(9.0 * y)) * np.clip((np.hypot(x, y + 2) - 2.5) / 3, 0, 1)
    terrain.data.vertices.foreach_set("co", co.ravel())
    terrain.data.update()
    glass, _ = T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0)
    frosted, _ = T.principled_material("frosted", base_color=(0.9, 0.95, 1), transmission_weight=1.0,
                                       roughness=0.3)
    chrome, _ = T.principled_material("chrome", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.08)
    copper, _ = T.principled_material("copper", base_color=(0.95, 0.64, 0.54), metallic=1.0, roughness=0.3)
    T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, glass, smooth=True, subdivisions=7, radius=0.9,
                 location=(0.0, 0.0, 1.0))
    bpy.ops.mesh.primitive_torus_add(major_radius=0.9, minor_radius=0.25, major_segments=256, minor_segments=64,
                                     location=(-2.4, 0.8, 0.9), rotation=(1.2, 0.3, 0))
    torus = bpy.context.active_object
    torus.data.materials.append(frosted)
    bpy.ops.object.shade_smooth()
    for i, (mat, loc) in enumerate(((chrome, (2.3, 0.4, 0.7)), (copper, (1.3, 2.4, 0.6)), (chrome, (-1.2, 2.8, 0.5)))):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=128, ring_count=64,
                     radius=0.55 + 0.1 * i, location=loc)
    cam = T.add_camera(scene, (0.5, -7.5, 2.4), (0, 0, 0), lens=32)
    look_at(cam, (0, 0.6, 0.7))
    return scene


def build_lens():
    """The milestone 7 scene through a blenser lens: the 7Artisans 50 mm f/0.95 (APS-C),
    a fast spherical prime, wide open, 960 x 600."""
    import blenser_sweep as S
    scene = S.build_scene((960, 600))
    with open(os.path.join(S.BLENSER, "catalogue.json"), encoding="utf-8") as f:
        e = next(x for x in json.load(f) if x["id"] == "7artisans_50_f095_apsc_cn216526483")
    S.apply_lens(scene.camera.data, e)
    return scene


def build_blend(path):
    bpy.ops.wm.open_mainfile(filepath=path)
    T.register_addon()
    return bpy.context.scene


SCENES = dict(cornell=build_cornell, veach=build_veach, materials=build_materials, sky=build_sky,
              instances=build_instances, heavy=build_heavy, lens=build_lens)


def build(name):
    scene = build_blend(name[6:]) if name.startswith("blend:") else SCENES[name]()
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"  # a file that renders multilayer EXR
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    return scene


def scene_id(name):
    return os.path.splitext(os.path.basename(name[6:]))[0] if name.startswith("blend:") else name


# --- Engines -------------------------------------------------------------------------------

def gpu_state():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        util, mem = (int(v) for v in out.stdout.strip().split(","))
        return util, mem
    except (OSError, ValueError, subprocess.SubprocessError):
        return -1, -1


def wait_for_gpu(limit_s=60):
    """Waits (up to limit_s) for the GPU to be under 30 % busy; returns the load seen last."""
    t0 = time.perf_counter()
    while True:
        util, mem = gpu_state()
        if util < 30 or time.perf_counter() - t0 > limit_s:
            return util, mem
        time.sleep(5)


def configure(scene, engine, samples, seed, adaptive=None, denoise=False):
    """adaptive: noise threshold or None (fixed samples)."""
    if engine == "CYCLES":
        T.setup_cycles(scene, samples, seed=seed)
        c = scene.cycles
        c.use_adaptive_sampling = adaptive is not None
        if adaptive is not None:
            c.adaptive_threshold = adaptive
            c.samples = MAX_SAMPLES
        c.use_denoising = denoise
        if denoise:
            c.denoiser = "OPTIX"
            c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.render.use_persistent_data = True
    else:
        T.setup_mirage(scene, samples, seed=seed)
        p = scene.mirage
        p.use_adaptive_sampling = adaptive is not None
        if adaptive is not None:
            p.adaptive_threshold = adaptive
            p.samples = MAX_SAMPLES
        p.use_denoising = denoise


def _set_cap(scene, engine, samples):
    """Adaptive with a sample cap: the cap is the sample count; min samples no higher."""
    if engine == "CYCLES":
        scene.cycles.samples = samples
        scene.cycles.adaptive_min_samples = min(16, samples) if samples < 16 else 0
    else:
        scene.mirage.samples = samples
        scene.mirage.adaptive_min_samples = max(4, min(16, samples))


_cycles_marks = {}


def _stats_handler(*a):
    """Cycles' status text: "Sample 0/N" once the scene is synced and the kernels loaded,
    "Finished" after the last sample (and the denoiser)."""
    text = str(a[0]) if a else ""
    if "Sample " in text and "first_sample" not in _cycles_marks:
        _cycles_marks["first_sample"] = time.perf_counter()
    if "Finished" in text:
        _cycles_marks["finished"] = time.perf_counter()


def render(scene, engine, path):
    """Renders; returns (image, render seconds, overhead seconds)."""
    from mirage import engine as mirage
    scene.render.filepath = path
    _cycles_marks.clear()
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    total = time.perf_counter() - t0
    if engine == "CYCLES":
        if "first_sample" not in _cycles_marks or "finished" not in _cycles_marks:
            raise RuntimeError("Cycles status messages not seen: cannot time the render alone")
        render_s = _cycles_marks["finished"] - _cycles_marks["first_sample"]
    else:
        s = mirage.render_stats
        render_s = s["render_s"] + (s["passes_s"] if scene.mirage.use_denoising else 0.0)
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    return px, render_s, total - render_s


def rel_mse(img, ref):
    return float(np.mean((img.astype(np.float64) - ref) ** 2 / (ref.astype(np.float64) ** 2 + EPS)))


# --- Stages --------------------------------------------------------------------------------

def stage_ref(scene, sid):
    folder = os.path.join(OUT, "ref")
    os.makedirs(folder, exist_ok=True)
    # Time a short render to cap the reference at REF_MINUTES (two halves).
    bpy.app.handlers.render_stats.append(_stats_handler)
    configure(scene, "CYCLES", 256, 101)
    util, mem = wait_for_gpu()
    _, probe_s, _ = render(scene, "CYCLES", os.path.join(folder, f"{sid}_probe.exr"))
    per_sample = probe_s / 256
    half = REF_SAMPLES // 2
    while half > 256 and 2 * half * per_sample > REF_MINUTES * 60:
        half //= 2
    halves, times = [], []
    for seed, tag in ((101, "a"), (102, "b")):
        configure(scene, "CYCLES", half, seed)
        img, s, _ = render(scene, "CYCLES", os.path.join(folder, f"{sid}_{tag}.exr"))
        halves.append(img.astype(np.float64))
        times.append(s)
    ref = (halves[0] + halves[1]) / 2
    # Each half has noise variance v; their difference 2v, their mean v/2.
    noise = float(np.mean((halves[0] - halves[1]) ** 2 / (ref ** 2 + EPS))) / 4
    np.save(os.path.join(folder, f"{sid}.npy"), ref.astype(np.float32))
    info = dict(scene=sid, samples=2 * half, seconds=sum(times), per_sample_ms=per_sample * 1000,
                noise_rel_mse=noise, gpu_before=[util, mem], resolution=list(ref.shape[1::-1]),
                gpu=tlx_burnin.gpu_name(), commit=tlx_burnin.commit())
    with open(os.path.join(folder, f"{sid}.json"), "w") as f:
        json.dump(info, f, indent=1)
    os.remove(os.path.join(folder, f"{sid}_probe.exr"))
    print(f"BENCH ref {sid}: {2 * half} samples in {sum(times):.0f} s, own noise {noise * 100:.4f} %", flush=True)


def stage_sweep(scene, sid):
    folder = os.path.join(OUT, "sweep")
    os.makedirs(folder, exist_ok=True)
    ref = np.load(os.path.join(OUT, "ref", f"{sid}.npy")).astype(np.float64)
    with open(os.path.join(OUT, "ref", f"{sid}.json")) as f:
        ref_noise = json.load(f)["noise_rel_mse"]
    bpy.app.handlers.render_stats.append(_stats_handler)
    work = os.path.join(folder, "tmp")
    os.makedirs(work, exist_ok=True)
    data = dict(scene=sid, reference_noise=ref_noise, runs=RUNS, curves={})
    previous = os.path.join(folder, f"{sid}.json")
    if os.path.exists(previous):  # keep the curves of configurations run before (--configs)
        with open(previous) as f:
            old = json.load(f)
        if abs(old.get("reference_noise", -1) - ref_noise) < 1e-12:
            data["curves"] = old.get("curves", {})
    for engine in ("MIRAGE", "CYCLES"):
        # Warm-up: kernel loading, OSL compile and scene sync happen here, timed apart.
        configure(scene, engine, 1, 1)
        t0 = time.perf_counter()
        render(scene, engine, os.path.join(work, "warm.exr"))
        data[f"{engine.lower()}_warmup_s"] = time.perf_counter() - t0
        for config in CONFIGS:
            # plain and denoised sweep the sample count (denoised: adaptive at 0.01 below it, so
            # the curve starts above 1 % error); adaptive sweeps the noise threshold.
            steps = THRESHOLDS if config == "adaptive" else [2 ** k for k in range(15)]
            points = []
            for step in steps:
                if config == "plain":
                    configure(scene, engine, step, 1)
                elif config == "adaptive":
                    configure(scene, engine, 16, 1, adaptive=step)
                else:
                    configure(scene, engine, step, 1, adaptive=0.01, denoise=True)
                    _set_cap(scene, engine, step)
                runs = []
                for r in range(RUNS):
                    util, mem = wait_for_gpu()
                    img, render_s, overhead_s = render(scene, engine, os.path.join(work, "img.exr"))
                    runs.append(dict(render_s=render_s, overhead_s=overhead_s, gpu_util=util, gpu_mem=mem))
                err = rel_mse(img, ref) - ref_noise
                point = dict(step=step, error=err, render_s=statistics.median(r["render_s"] for r in runs),
                             overhead_s=statistics.median(r["overhead_s"] for r in runs), runs=runs)
                points.append(point)
                print(f"BENCH {sid} {engine:8s} {config:8s} {step:>8} | error {err * 100:7.3f} % | "
                      f"render {point['render_s']:7.2f} s (overhead {point['overhead_s']:.2f} s) | "
                      f"GPU {util} %", flush=True)
                with open(os.path.join(folder, f"{sid}.json"), "w") as f:
                    json.dump(data, f, indent=1)
                if err < STOP_ERROR or point["render_s"] > POINT_LIMIT_S or (config != "adaptive" and step >= MAX_SAMPLES):
                    break
            data["curves"][f"{engine.lower()}_{config}"] = points
    with open(os.path.join(folder, f"{sid}.json"), "w") as f:
        json.dump(data, f, indent=1)


def stage_time(scene, sid):
    samples = int(OPTS.get("--samples", 256))
    engine = OPTS.get("--engine", "MIRAGE")
    label = "Mirage RS" if engine == "MIRAGE" else "Cycles"
    configure(scene, engine, samples, 0)
    if engine == "CYCLES":
        bpy.app.handlers.render_stats.append(_stats_handler)
    os.makedirs(os.path.join(OUT, "time"), exist_ok=True)
    path = os.path.join(OUT, "time", f"{sid}_off{os.environ.get('TLX_PORTS_OFF', '0')}_{samples}.exr")
    render(scene, engine, path)  # warm-up: export, kernel load
    times = []
    for _ in range(RUNS):
        util, _mem = wait_for_gpu()
        img, render_s, _ = render(scene, engine, path)
        times.append(render_s)
    mean = img.reshape(-1, 3).mean(axis=0)
    # The last render, burned in with the median time (T-81), and its record for gate_sheet.py.
    median = statistics.median(times)
    burned = f"Cycles, Blender {bpy.app.version_string}" if label == "Cycles" else label
    tlx_burnin.save_png([tlx_burnin.burn(img, tlx_burnin.info_lines(burned, median, f"{sid} {samples} spp"))],
                        path[:-4] + ".png")
    with open(path[:-4] + ".json", "w") as f:
        json.dump(dict(scene=sid, samples=samples, median_s=median, runs=times, engine=label,
                       gpu=tlx_burnin.gpu_name(),
                       commit=tlx_burnin.commit() if engine == "MIRAGE" else f"Blender {bpy.app.version_string}"),
                  f, indent=1)
    print(f"BENCH time {sid} samples {samples} ports_off {os.environ.get('TLX_PORTS_OFF', '0')} "
          f"median {statistics.median(times):.4f} s runs {' '.join(f'{x:.4f}' for x in times)} "
          f"mean {mean[0]:.5f} {mean[1]:.5f} {mean[2]:.5f} gpu {util} %", flush=True)


def main():
    T.register_addon()
    scene = build(SCENE)
    sid = scene_id(SCENE)
    if STAGE == "ref":
        stage_ref(scene, sid)
    elif STAGE == "sweep":
        stage_sweep(scene, sid)
    elif STAGE == "time":
        stage_time(scene, sid)
    else:
        raise SystemExit(f"unknown stage {STAGE}")


main()
