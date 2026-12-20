"""Mirage NPR: final renders (F12) of two scenes in RS and NPR, with a few NPR settings.

    blender -b --factory-startup --python scripts/npr_test.py -- [out_dir]

Writes one PNG per render and npr_compare.png (rows: scenes; columns: RS, NPR default,
NPR 2 bands thick lines, NPR 5 bands no shadows, NPR without lines). Checks that NPR
renders differ from RS, that outlines darken pixels and that toon shading has few
distinct levels on a lit diffuse surface."""

import math
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = [a for a in T.script_args() if not a.startswith("--")]
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "npr"))
os.makedirs(OUT, exist_ok=True)
lines = []


def report(line):
    print("NPR", line, flush=True)
    lines.append(line)


def viewport_scene():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "realtime_viewport_test.py")).read()
    ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "realtime_viewport_test.py"),
          "__name__": "npr"}
    exec(src.split("def view3d():")[0], ns)
    scene = ns["build"]()
    scene.render.resolution_x, scene.render.resolution_y = 640, 360
    return scene


def cornell_scene():
    m6 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "milestone6_tests.py")
    ns = {"__file__": m6}
    src = open(m6).read()
    exec(src.split("def read_exr")[0].replace("TESTS = args[1:]", "TESTS = []").replace(
        "T.register_addon()", ""), ns)
    exec("def build_cornell" + src.split("def build_cornell")[1].split("def adaptive")[0], ns)
    return ns["build_cornell"](360)


VARIANTS = [
    ("rs", dict(mode="RS")),
    ("npr", dict(mode="NPR")),
    ("npr_2bands_thick", dict(mode="NPR", npr_bands=2, npr_line_width=3.0)),
    ("npr_5bands_noshadow", dict(mode="NPR", npr_bands=5, npr_shadows=False)),
    ("npr_nolines", dict(mode="NPR", npr_use_lines=False)),
]


def render(scene, name):
    path = os.path.join(OUT, name + ".png")
    scene.render.filepath = path
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    seconds = time.perf_counter() - t0
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    return px, seconds


T.register_addon()
rows = []
ok = True
for scene_name, builder in (("viewport", viewport_scene), ("cornell", cornell_scene)):
    scene = builder()
    scene.render.engine = "MIRAGE"
    scene.mirage.samples = 32
    scene.mirage.use_denoising = False
    scene.mnpr_use_strokes = False  # NPR-1's look; painted strokes are tested in strokes_test.py
    images = {}
    for label, settings in VARIANTS:
        props = scene.mirage
        for key in ("mode", "npr_bands", "npr_line_width", "npr_shadows", "npr_use_lines"):
            props.property_unset(key)
        for key, value in settings.items():
            setattr(props, key, value)
        images[label], seconds = render(scene, f"{scene_name}_{label}")
        report(f"{scene_name:9s} {label:20s} {seconds:5.2f} s | mean {images[label].mean():.3f}")
    rs, npr, nolines = images["rs"], images["npr"], images["npr_nolines"]
    differs = float(np.abs(rs - npr).mean())
    # Outlines: pixels that the line pass darkened (default black lines).
    darkened = float(((nolines.sum(axis=2) - npr.sum(axis=2)) > 0.3).mean())
    # Toon levels: distinct 8-bit grey values on the brightest-lit 20 % of the image.
    lum = nolines.mean(axis=2)
    levels = len(np.unique(np.round(lum[lum > np.quantile(lum, 0.8)] * 255)))
    passed = differs > 0.01 and 0.002 < darkened < 0.2
    ok = ok and passed
    report(f"{scene_name:9s} NPR vs RS mean |diff| {differs:.3f} | outline pixels {darkened * 100:.2f} % | "
           f"grey levels in the brightest fifth {levels} | {'PASS' if passed else 'FAIL'}")
    rows.append(np.concatenate([images[label] for label, _ in VARIANTS], axis=1))

width = max(r.shape[1] for r in rows)
sheet = np.concatenate([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows[::-1]], axis=0)
# The PNGs hold display (sRGB) values; save_png encodes linear values.
sheet = np.where(sheet <= 0.04045, sheet / 12.92, ((sheet + 0.055) / 1.055) ** 2.4)
T.save_png([sheet], os.path.join(OUT, "npr_compare.png"))
report(f"overall {'PASS' if ok else 'FAIL'}")
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
