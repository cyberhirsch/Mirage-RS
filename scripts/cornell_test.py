"""Milestone 2 check: a diffuse Cornell box rendered by Cycles and by Mirage, each
twice with two seeds (the two-seed criterion of tlx_testing.compare_with_cycles). Each
renderer's seed-to-seed error gives its noise floor; the Mirage-vs-Cycles error must
stay within what two unbiased renders with those floors are expected to differ by.

    blender -b --factory-startup --python scripts/cornell_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

ROOT = T.ROOT

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SAMPLES = int(argv[0]) if len(argv) > 0 else 4096
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(ROOT, "build", "cornell"))
RES = 256
BOUNCES = 12
BLOCK = 8  # compare 8x8-pixel block means to average the noise down


def diffuse_material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.remove(nodes["Principled BSDF"])
    d = nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (*color, 1.0)
    d.inputs["Roughness"].default_value = 0.0
    mat.node_tree.links.new(d.outputs[0], nodes["Material Output"].inputs["Surface"])
    return mat


def add_plane(mat, location, rotation):
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=location, rotation=rotation)
    bpy.context.active_object.data.materials.append(mat)


def add_box(mat, location, scale, angle):
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=location, rotation=(0, 0, math.radians(angle)))
    obj = bpy.context.active_object
    obj.scale = scale
    obj.data.materials.append(mat)


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    white = diffuse_material("white", (0.73, 0.73, 0.73))
    red = diffuse_material("red", (0.63, 0.065, 0.05))
    green = diffuse_material("green", (0.14, 0.45, 0.091))
    r90 = math.radians(90)
    add_plane(white, (0, 0, 0), (0, 0, 0))     # floor
    add_plane(white, (0, 0, 2), (0, 0, 0))     # ceiling
    add_plane(white, (0, 1, 1), (r90, 0, 0))   # back
    add_plane(red, (-1, 0, 1), (0, r90, 0))    # left
    add_plane(green, (1, 0, 1), (0, r90, 0))   # right
    add_box(white, (0.35, -0.3, 0.3), (0.3, 0.3, 0.3), 17)
    add_box(white, (-0.35, 0.3, 0.6), (0.3, 0.3, 0.6), -17)

    light = bpy.data.lights.new("ceiling", "AREA")
    light.shape = "SQUARE"
    light.size = 0.5
    light.energy = 30.0
    light_obj = bpy.data.objects.new("ceiling", light)
    light_obj.location = (0, 0, 1.99)
    light_obj.visible_camera = False  # Mirage does not draw lights yet
    scene.collection.objects.link(light_obj)

    cam = bpy.data.cameras.new("cam")
    cam.lens = 36.0 / (2.0 * math.tan(math.radians(20)))  # 40 degree field of view
    cam_obj = bpy.data.objects.new("cam", cam)
    cam_obj.location = (0, -3.6, 1)
    cam_obj.rotation_euler = (r90, 0, 0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.world = bpy.data.worlds.new("black")
    scene.world.color = (0, 0, 0)
    if scene.world.node_tree:
        for node in scene.world.node_tree.nodes:
            if node.type == "BACKGROUND":
                node.inputs["Strength"].default_value = 0.0

    r = scene.render
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    return scene


os.makedirs(OUT, exist_ok=True)
T.register_addon()

m = T.compare_with_cycles("cornell", build_scene, OUT, SAMPLES, bounces=BOUNCES, block=BLOCK)
ratio = m["ratio"]
# The milestone 7 rule: within 30 % of the expected seed-to-seed error (plus 0.2 % slack).
ok = bool(np.all(np.abs(np.asarray(ratio) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
print("\n=== Cornell box: Mirage vs Cycles ===")
print(f"{RES}x{RES}, {SAMPLES} spp, {BOUNCES} bounces, {BLOCK}x{BLOCK} blocks")
print(f"mean ratio Mirage/Cycles (R, G, B): {ratio[0]:.4f} {ratio[1]:.4f} {ratio[2]:.4f}")
print(f"block error Mirage vs Cycles: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
print(f"noise floors (seed vs seed): Cycles {m['floor'] * 100:.3f} %, Mirage {m['tlx_floor'] * 100:.3f} %")
print(f"wall time incl. export: Cycles {m['t_cycles']:.2f} s, Mirage {m['t_mirage']:.2f} s")
print(f"images: {os.path.join(OUT, 'cornell')}")
print("PASS" if ok else "FAIL")
