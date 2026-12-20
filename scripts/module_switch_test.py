"""T-80: an F12 render that starts on the generic kernel and moves to the special one when its
background compile ends gives the same image as one on the special kernel throughout.

    TLX_COMPILE_WAIT=1 blender -b --factory-startup --python scripts/module_switch_test.py -- out render special 0 8192
    TLX_COMPILE_WAIT=1 blender -b ... -- out render seed1 1 8192
    TLX_COMPILE_WAIT=0 OPTIX_CACHE_PATH=<empty> TLX_OPTIX_LOG=1 blender -b ... -- out render mixed 0 8192
    blender -b ... -- out compare

The mixed render must last longer than the special module's compile: its log has to show the
module line for the special module before the render's end. Pass: mean within 0.1 % per channel
and the block error against the special render within 1.25 x the seed-to-seed error."""

import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT, STAGE = os.path.abspath(args[0]), args[1]
os.makedirs(OUT, exist_ok=True)


def build():
    scene = T.empty_scene(1280, 720)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=20)
    mats = [T.principled_material("plastic", base_color=(0.9, 0.5, 0.3), roughness=0.4)[0],
            T.principled_material("gold", base_color=(1.0, 0.77, 0.34), metallic=1.0, roughness=0.2)[0],
            T.principled_material("glass", transmission_weight=1.0, roughness=0.05)[0],
            T.principled_material("coat", base_color=(0.2, 0.4, 0.8), coat_weight=1.0, roughness=0.5)[0]]
    for i, mat in enumerate(mats):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, radius=0.7,
                     location=(1.6 * (i - 1.5), 0, 0.7), segments=64, ring_count=32)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(50), 0, math.radians(30)))
    T.add_camera(scene, (0, -7, 2.0), (math.radians(78), 0, 0), lens=35)
    return scene


if STAGE == "render":
    name, seed, samples = args[2], int(args[3]), int(args[4])
    scene = build()
    T.setup_mirage(scene, samples, seed=seed)
    img, seconds = T.render(scene, os.path.join(OUT, f"{name}.exr"))
    np.save(os.path.join(OUT, f"{name}.npy"), img.astype(np.float32))
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(dict(seconds=T.render_info(img)[1], samples=samples, seed=seed), f)
    print(f"MODSWITCH {name}: {seconds:.1f} s, {samples} spp", flush=True)
else:
    def load(name):
        with open(os.path.join(OUT, f"{name}.json")) as f:
            seconds = json.load(f)["seconds"]
        img = np.load(os.path.join(OUT, f"{name}.npy")).astype(np.float64)
        return T.remember(img, f"Mirage RS {name}", seconds)

    special, seed1, mixed = load("special"), load("seed1"), load("mixed")
    T.save_png([special, mixed, np.abs(mixed - special) * 10.0], os.path.join(OUT, "compare.png"),
               labels=[None, None, "|diff| x 10"])
    ratio = T.mean_ratio(mixed, special)
    error, floor = T.block_error(mixed, special), T.block_error(seed1, special)
    ok = bool(np.all(np.abs(ratio - 1.0) < 0.001) and error <= 1.25 * floor)
    print(f"MODSWITCH ratio {' '.join(f'{r:.5f}' for r in ratio)} | block error {error * 100:.4f} %, "
          f"seed-to-seed {floor * 100:.4f} % | {'PASS' if ok else 'FAIL'}", flush=True)
