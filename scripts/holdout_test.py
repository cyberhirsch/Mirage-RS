"""Milestone 11b: holdout and object ray visibility against Cycles, RGBA with a transparent film.

Objects: a Holdout-material sphere, an object set to Holdout (Object > Visibility), a sphere
in a Holdout collection, a sphere hidden from the camera (still casting a shadow and seen in
the mirror), a sphere casting no shadow, a sphere hidden from glossy rays, on a mirror-like
floor under a sun and a grey world.

    blender -b --factory-startup --python scripts/holdout_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "holdout"))


def build():
    scene = T.empty_scene(480, 200)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    scene.render.film_transparent = True
    floor, _ = T.principled_material("floor", base_color=(0.5, 0.5, 0.5), metallic=1.0, roughness=0.15)
    T.add_object(bpy.ops.mesh.primitive_plane_add, floor, size=20, location=(0, 0, -0.7))
    red = T.diffuse_material("red", (0.8, 0.2, 0.1))
    hold = bpy.data.materials.new("holdout")
    hold.use_nodes = True
    nt = hold.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    h = nt.nodes.new("ShaderNodeHoldout")
    nt.links.new(h.outputs[0], out.inputs["Surface"])
    objs = []
    for i in range(6):
        objs.append(T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, hold if i == 0 else red, smooth=True,
                                 radius=0.6, location=(-3.75 + 1.5 * i, 0, 0)))
    objs[1].is_holdout = True
    coll = bpy.data.collections.new("held")
    scene.collection.children.link(coll)
    for c in objs[2].users_collection:
        c.objects.unlink(objs[2])
    coll.objects.link(objs[2])
    bpy.context.view_layer.layer_collection.children["held"].holdout = True
    objs[3].visible_camera = False
    objs[4].visible_shadow = False
    objs[5].visible_glossy = False
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(35), 0, math.radians(20)))
    T.add_camera(scene, (0, -9, 1.6), (math.radians(80), 0, 0), lens=40)
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    return scene


def render(scene, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)
    bpy.data.images.remove(img)
    return px


def blockerr(a, b, block=8):
    h, w, _ = a.shape
    f = lambda x: x[: h - h % block, : w - w % block].reshape(h // block, block, w // block, block, 4).mean(axis=(1, 3))
    return float(np.mean(np.abs(f(a) - f(b))))


if __name__ == "__main__":
    T.register_addon()
    scene = build()
    imgs = {}
    for name, seed in (("cycles1", 1), ("cycles2", 2)):
        T.setup_cycles(scene, SAMPLES, seed=seed)
        scene.render.film_transparent = True
        imgs[name] = render(scene, os.path.join(OUT, name + ".exr"))
    T.setup_mirage(scene, SAMPLES)
    scene.render.film_transparent = True
    imgs["mirage"] = render(scene, os.path.join(OUT, "mirage.exr"))
    err, expected = blockerr(imgs["mirage"], imgs["cycles1"]), blockerr(imgs["cycles2"], imgs["cycles1"])
    a_err = float(np.mean(np.abs(imgs["mirage"][:, :, 3] - imgs["cycles1"][:, :, 3])))
    a_exp = float(np.mean(np.abs(imgs["cycles2"][:, :, 3] - imgs["cycles1"][:, :, 3])))
    ok = err <= 1.3 * expected + 0.002 and a_err <= 1.3 * a_exp + 0.002
    print(f"HOLDOUT RGBA block error {err:.4f} (Cycles seeds {expected:.4f}); alpha mean |diff| {a_err:.4f} "
          f"(Cycles seeds {a_exp:.4f}); alpha mean Mirage {imgs['mirage'][:, :, 3].mean():.4f} "
          f"Cycles {imgs['cycles1'][:, :, 3].mean():.4f}")
    T.save_png([imgs["cycles1"][:, :, :3], imgs["mirage"][:, :, :3],
                np.repeat(imgs["cycles1"][:, :, 3:], 3, axis=2), np.repeat(imgs["mirage"][:, :, 3:], 3, axis=2)],
               os.path.join(OUT, "holdout.png"))
    print("PASS" if ok else "FAIL")
