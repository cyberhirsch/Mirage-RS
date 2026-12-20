"""Shared helpers for the Blender-side test scripts: scene building, renderer
setup, rendering to arrays, comparison metrics and PNG output."""

import os
import re
import sys
import time
import weakref

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Tests and timings render with the specialised kernel from the first sample (T-80: by
# default it compiles in the background while the generic one renders).
os.environ.setdefault("TLX_COMPILE_WAIT", "1")
sys.path.insert(0, os.environ.get("TLX_ADDON_DIR", os.path.join(ROOT, "addon")))  # a staged copy while Blender locks the DLL
import mirage  # noqa: E402
import tlx_burnin  # noqa: E402

# Arrays render() returned, by id: (weak reference, engine, seconds), so that save_png can
# burn each panel's own render time and engine into it (T-81).
_rendered = {}

_registered = False


def register_addon():
    global _registered
    if not _registered:
        mirage.register()
        _registered = True


def script_args():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


# --- Scene building -----------------------------------------------------------------

def empty_scene(res_x, res_y=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    register_addon()  # factory reset unregisters non-bundled add-ons' classes
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x = res_x
    r.resolution_y = res_y or res_x
    r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    set_world(scene, (0.0, 0.0, 0.0), 0.0)
    return scene


def set_world(scene, color, strength):
    if scene.world is None:
        scene.world = bpy.data.worlds.new("world")
    world = scene.world
    world.color = color
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength


def set_world_environment(scene, image, strength=1.0, rotation=None):
    """Background <- Environment Texture (image), optionally through a Mapping node
    with the given Euler XYZ rotation."""
    set_world(scene, (1.0, 1.0, 1.0), strength)
    tree = scene.world.node_tree
    bg = next(n for n in tree.nodes if n.type == "BACKGROUND")
    env = tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = image
    tree.links.new(env.outputs["Color"], bg.inputs["Color"])
    if rotation is not None:
        mapping = tree.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = rotation
        coords = tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
        tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    return env


def synthetic_sky(name="sky", width=512, height=256, sun=(0.6, 0.6), sun_radius=0.035, sun_radiance=2000.0):
    """Float equirectangular image: blue sky gradient, brown ground, a red patch for
    orientation checks and a small bright sun. sun = (azimuth, elevation) in radians,
    azimuth measured as atan2(y, x) in texture space."""
    v = (np.arange(height) + 0.5) / height
    u = (np.arange(width) + 0.5) / width
    elev = (v - 0.5) * np.pi
    azim = (0.5 - u) * 2.0 * np.pi
    E, A = np.meshgrid(elev, azim, indexing="ij")
    img = np.zeros((height, width, 4), np.float32)
    img[..., 3] = 1.0
    sky = np.clip(np.sin(E), 0, 1)[..., None]
    img[..., :3] = np.where(E[..., None] > 0,
                            (0.35, 0.55, 1.0) * (1.0 - 0.6 * sky) + 0.15,
                            (0.25, 0.18, 0.12))
    patch = (np.abs(A - 2.2) < 0.25) & (np.abs(E - 0.25) < 0.15)
    img[patch, :3] = (4.0, 0.2, 0.1)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    s = np.array([np.cos(sun[1]) * np.cos(sun[0]), np.cos(sun[1]) * np.sin(sun[0]), np.sin(sun[1])])
    img[(d @ s) > np.cos(sun_radius), :3] = sun_radiance
    image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    image.pixels.foreach_set(img.ravel())
    image.update()
    return image


def _replace_surface(mat, node_type):
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    for n in list(nodes):
        if n.type != "OUTPUT_MATERIAL":
            nodes.remove(n)
    node = nodes.new(node_type)
    mat.node_tree.links.new(node.outputs[0], nodes["Material Output"].inputs["Surface"])
    return node


def diffuse_material(name, color):
    mat = bpy.data.materials.new(name)
    d = _replace_surface(mat, "ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (*color, 1.0)
    d.inputs["Roughness"].default_value = 0.0
    return mat


def emission_material(name, color, strength):
    mat = bpy.data.materials.new(name)
    e = _replace_surface(mat, "ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1.0)
    e.inputs["Strength"].default_value = strength
    return mat


def principled_material(name, **inputs):
    """inputs: Principled socket names with spaces replaced by underscores, e.g. base_color."""
    mat = bpy.data.materials.new(name)
    p = _replace_surface(mat, "ShaderNodeBsdfPrincipled")
    for key, value in inputs.items():
        sock = p.inputs[key.replace("_", " ").title().replace("Ior", "IOR")]
        if isinstance(value, tuple) and len(value) == 3:
            value = (*value, 1.0)
        sock.default_value = value
    return mat, p


def add_object(op, material=None, smooth=False, **kwargs):
    op(**kwargs)
    obj = bpy.context.active_object
    if material is not None:
        obj.data.materials.append(material)
    if smooth:
        bpy.ops.object.shade_smooth()
    return obj


def add_camera(scene, location, rotation, lens=None, ortho_scale=None):
    cam = bpy.data.cameras.new("cam")
    if ortho_scale is not None:
        cam.type = "ORTHO"
        cam.ortho_scale = ortho_scale
    elif lens is not None:
        cam.lens = lens
    obj = bpy.data.objects.new("cam", cam)
    obj.location = location
    obj.rotation_euler = rotation
    scene.collection.objects.link(obj)
    scene.camera = obj
    return obj


def add_light(scene, kind, location, power, rotation=(0, 0, 0), visible_camera=True, **settings):
    light = bpy.data.lights.new(kind.lower(), kind)
    light.energy = power
    if hasattr(light, "use_soft_falloff"):
        light.use_soft_falloff = False  # physical sphere lights, as Mirage renders them
    for k, v in settings.items():
        setattr(light, k, v)
    obj = bpy.data.objects.new(kind.lower(), light)
    obj.location = location
    obj.rotation_euler = rotation
    obj.visible_camera = visible_camera
    scene.collection.objects.link(obj)
    return obj


# --- Renderers --------------------------------------------------------------------

def neutral_integrator(scene, bounces):
    """Cycles' integrator settings that leave light paths alone: no clamps, no
    filtering, no light threshold, caustics on, every bounce type up to bounces.
    Mirage follows them too (T-55)."""
    c = scene.cycles
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.light_sampling_threshold = 0.0
    c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = bounces
    c.caustics_reflective = c.caustics_refractive = True
    c.blur_glossy = 0.0


def setup_cycles(scene, samples, seed=1, bounces=12):
    scene.render.engine = "CYCLES"
    scene["tlx_cycles_setup"] = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    c = scene.cycles
    c.device = "GPU"
    c.samples = samples
    c.seed = seed
    c.use_adaptive_sampling = False
    c.use_denoising = False
    neutral_integrator(scene, bounces)
    c.pixel_filter_type = "BOX"
    c.filter_width = 1.0


def setup_mirage(scene, samples, bounces=12, seed=0):
    scene.render.engine = "MIRAGE"
    scene.mirage.samples = samples
    scene.mirage.max_bounces = bounces
    scene.mirage.override_max_bounces = True  # the other integrator settings follow scene.cycles
    if not scene.get("tlx_cycles_setup"):
        neutral_integrator(scene, bounces)  # a Mirage-only test: no Cycles approximations
    scene.mirage.seed = seed
    # Fixed sample counts and no denoiser, as setup_cycles does for Cycles.
    scene.mirage.use_adaptive_sampling = False
    scene.mirage.use_denoising = False


def engine_label(scene):
    """The engine as the burn-in names it: Cycles, or Mirage and its mode (RS, RT, NPR)."""
    if scene.render.engine == "CYCLES":
        return f"Cycles, Blender {bpy.app.version_string}"
    if scene.render.engine != "MIRAGE":
        return scene.render.engine.title()
    return "Mirage " + scene.mirage.mode


def remember(img, engine, seconds):
    """Marks img as rendered by engine in seconds, for the burn-in of save_png."""
    _rendered[id(img)] = (weakref.ref(img), engine, seconds)
    return img


def render_info(img):
    """(engine, seconds) of an array render() returned, or None."""
    e = _rendered.get(id(img))
    return (e[1], e[2]) if e is not None and e[0]() is img else None


def render(scene, path):
    """Renders to an EXR at path; returns (RGB array rows bottom-up, seconds of the render alone)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scene.render.filepath = path
    marks = {}

    def stats(*a):  # Cycles' status: kernels load after "Sample 0/N", so timing starts at the first later count
        m = re.search(r"Sample (\d+)/(\d+)", str(a[0] if a else ""))
        if m and "first" not in marks and 0 < int(m[1]) < int(m[2]):
            marks["first"] = time.perf_counter(), int(m[1]), int(m[2])

    bpy.app.handlers.render_stats.append(stats)
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    t1 = time.perf_counter()
    bpy.app.handlers.render_stats.remove(stats)
    seconds = t1 - t0
    # The burn-in shows the render alone, without export, kernel load or compile; a time that
    # cannot leave them out says so.
    label = engine_label(scene)
    if scene.render.engine == "MIRAGE":
        from mirage import engine
        sampling = engine.render_stats["sampling_s"]
    elif "first" in marks:
        t, k, n = marks["first"]
        sampling = (t1 - t) * n / (n - k)
    else:
        sampling, label = seconds, label + " incl load"
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    return remember(px, label, sampling), sampling


# --- Metrics and output -------------------------------------------------------------

def blocks(img, block):
    h, w, _ = img.shape
    return img[: h - h % block, : w - w % block].reshape(h // block, block, w // block, block, 3).mean(axis=(1, 3))


def block_error(a, b, block=8, lit=0.01):
    """Mean relative difference of block means, over blocks the reference b sees as lit."""
    ba, bb = blocks(a, block), blocks(b, block)
    mask = bb > lit
    return float(np.mean(np.abs(ba - bb)[mask] / bb[mask]))


def mean_ratio(a, b):
    return a.reshape(-1, 3).mean(axis=0) / np.maximum(b.reshape(-1, 3).mean(axis=0), 1e-12)


def burned(img, label=None):
    """img with its burn-in strip: engine and time if render() made it (or label), GPU, commit."""
    info = render_info(img)
    if info is not None:
        lines = tlx_burnin.info_lines(*info)
    else:
        lines = tlx_burnin.info_lines(label or "derived")
    return tlx_burnin.burn(img, lines)


def save_png(images, path, labels=None, burn=True):
    """Side by side, sRGB encoded. Each panel gets its own burn-in strip (T-81); labels names
    the panels render() did not make (e.g. "|diff| x 10")."""
    if burn:
        labels = list(labels or []) + [None] * len(images)
        images = [burned(img, lab) for img, lab in zip(images, labels)]
    strip = np.concatenate(images, axis=1)
    h, w, _ = strip.shape
    c = np.clip(strip, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    rgba = np.concatenate([srgb, np.ones((h, w, 1))], axis=2)
    img = bpy.data.images.new("compare", w, h, alpha=False)
    img.pixels.foreach_set(rgba.astype(np.float32).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def compare_with_cycles(name, build, out_dir, samples, bounces=12, block=8, configure=None):
    """Renders the scene from build() in Cycles and Mirage, twice each with different seeds.
    Returns a dict of metrics; writes EXRs and compare.png (Cycles | Mirage | |diff| x 10).

    floor and tlx_floor are each renderer's own seed-to-seed block error. For two unbiased
    renders, the expected Mirage-vs-Cycles error is sqrt((floor^2 + tlx_floor^2) / 2).
    configure(scene), if given, runs after each setup_cycles (Cycles settings both use)."""
    configure = configure or (lambda scene: None)
    folder = os.path.join(out_dir, name)
    scene = build()
    setup_cycles(scene, samples, seed=1, bounces=bounces)
    configure(scene)
    cyc_a, t_c = render(scene, os.path.join(folder, "cycles_seed1.exr"))
    setup_cycles(scene, samples, seed=2, bounces=bounces)
    configure(scene)
    cyc_b, _ = render(scene, os.path.join(folder, "cycles_seed2.exr"))
    setup_mirage(scene, samples, bounces=bounces)
    tlx, t_t = render(scene, os.path.join(folder, "mirage.exr"))
    setup_mirage(scene, samples, bounces=bounces, seed=1)
    tlx_b, _ = render(scene, os.path.join(folder, "mirage_seed1.exr"))
    save_png([cyc_a, tlx, np.abs(tlx - cyc_a) * 10.0], os.path.join(folder, "compare.png"),
             labels=[None, None, "|diff| x 10"])
    save_png([cyc_a], os.path.join(folder, "cycles.png"))
    save_png([tlx], os.path.join(folder, "mirage.png"))
    floor = block_error(cyc_b, cyc_a, block)
    tlx_floor = block_error(tlx_b, tlx, block)
    return {
        "ratio": mean_ratio(tlx, cyc_a),
        "error": block_error(tlx, cyc_a, block),
        "floor": floor,
        "tlx_floor": tlx_floor,
        "expected": float(np.sqrt((floor ** 2 + tlx_floor ** 2) / 2)),
        "t_cycles": t_c,
        "t_mirage": t_t,
        "mirage": tlx,
        "cycles": cyc_a,
    }
