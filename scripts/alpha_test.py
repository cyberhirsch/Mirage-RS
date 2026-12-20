"""Milestone 11a, alpha: cards cut out by image alpha, against Cycles.

Four cards in front of a coloured wall, lit by a sun (their shadows fall on the floor):
1. Principled Alpha from an 8-bit PNG's alpha (Straight), colour from the same image;
2. Principled Alpha constant 0.35;
3. the same PNG with Alpha mode Premultiplied (the Color output is un-premultiplied);
4. the same PNG with Alpha mode Channel Packed (colour and alpha independent).

    blender -b --factory-startup --python scripts/alpha_test.py -- [samples] [out_dir]"""

import math
import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 512
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "alpha"))
PNG = os.path.join(tempfile.gettempdir(), "mirage_alpha_card.png")
PREMUL_PNG = os.path.join(tempfile.gettempdir(), "mirage_alpha_card_premul.png")
TEX = 128


def write_png():
    """Rings of colour with soft-edged alpha holes, saved as an 8-bit RGBA PNG."""
    u, v = np.meshgrid((np.arange(TEX) + 0.5) / TEX, (np.arange(TEX) + 0.5) / TEX)
    r = np.hypot(u - 0.5, v - 0.5)
    px = np.zeros((TEX, TEX, 4), np.float32)
    px[..., 0] = 0.5 + 0.5 * np.sin(20 * r)
    px[..., 1] = 0.3 + 0.3 * np.cos(13 * u)
    px[..., 2] = 0.8 * v
    px[..., 3] = np.clip(0.5 + 0.5 * np.sin(9 * math.pi * u) * np.sin(7 * math.pi * v) * 1.6, 0, 1)
    premul = px.copy()
    premul[..., :3] *= premul[..., 3:]  # a file that really holds premultiplied colour
    for data, path in ((px, PNG), (premul, PREMUL_PNG)):
        img = bpy.data.images.new("card_src", TEX, TEX, alpha=True)
        img.pixels.foreach_set(data.reshape(-1))
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
        bpy.data.images.remove(img)


def card(name, location, alpha_mode=None, const_alpha=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Roughness"].default_value = 0.6
    if const_alpha is not None:
        p.inputs["Base Color"].default_value = (0.2, 0.6, 0.9, 1)
        p.inputs["Alpha"].default_value = const_alpha
    else:
        img = bpy.data.images.load(PREMUL_PNG if alpha_mode == "PREMUL" else PNG, check_existing=False)
        img.alpha_mode = alpha_mode
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        nt.links.new(t.outputs["Color"], p.inputs["Base Color"])
        nt.links.new(t.outputs["Alpha"], p.inputs["Alpha"])
    bpy.ops.mesh.primitive_plane_add(size=0.9, location=location, rotation=(math.radians(90), 0, 0))
    bpy.context.active_object.data.materials.append(mat)


def build():
    scene = T.empty_scene(256, 160)
    T.set_world(scene, (0.25, 0.3, 0.4), 1.0)
    write_png()
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.7, 0.7, 0.7)), size=8)
    wall = T.diffuse_material("wall", (0.8, 0.35, 0.2))
    T.add_object(bpy.ops.mesh.primitive_plane_add, wall, size=8, location=(0, 1.2, 2),
                 rotation=(math.radians(90), 0, 0))
    card("straight", (-1.5, 0, 0.6), "STRAIGHT")
    card("constant", (-0.5, 0, 0.6), const_alpha=0.35)
    card("premul", (0.5, 0, 0.6), "PREMUL")
    card("packed", (1.5, 0, 0.6), "CHANNEL_PACKED")
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(35), math.radians(-20), 0))
    T.add_camera(scene, (0, -4.2, 1.4), (math.radians(82), 0, 0), lens=35)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("alpha", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Alpha: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'alpha')}")
    print("PASS" if ok else "FAIL")
