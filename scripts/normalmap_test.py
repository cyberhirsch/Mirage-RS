"""Milestone 11 check: Normal Map and Bump nodes against Cycles, with the two-seed
criterion of tlx_testing.compare_with_cycles. Three objects share one height field:
a plane with a tangent-space normal map, a plane with a Bump node on the height image,
and a smooth UV sphere with the normal map (tangents vary across the mesh).

    blender -b --factory-startup --python scripts/normalmap_test.py -- [samples] [out_dir]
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
SAMPLES = int(argv[0]) if len(argv) > 0 else 1024
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(ROOT, "build", "normalmap"))
RES = 256
BOUNCES = 12
BLOCK = 8
TEX = 256


def height_field():
    """Smooth bumps: 0..1, periodic so the texture tiles."""
    u, v = np.meshgrid(np.arange(TEX) / TEX, np.arange(TEX) / TEX)
    h = 0.5 + 0.25 * np.sin(2 * math.pi * 4 * u) * np.cos(2 * math.pi * 3 * v) \
        + 0.25 * np.sin(2 * math.pi * (2 * u + 5 * v))
    return h


def make_image(name, rgb):
    img = bpy.data.images.new(name, TEX, TEX, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    px = np.ones((TEX, TEX, 4), dtype=np.float32)
    px[..., :3] = rgb
    img.pixels.foreach_set(px.reshape(-1))
    img.pack()
    return img


def images():
    h = height_field()
    # Tangent-space normals of a surface displaced by 0.04 * h over a unit UV square.
    k = 0.04 * TEX
    dhdu = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * k
    dhdv = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * k
    n = np.stack([-dhdu, -dhdv, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return make_image("normal", n * 0.5 + 0.5), make_image("height", np.repeat(h[..., None], 3, axis=-1))


def principled(name, color, rough, metal=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    p = mat.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    return mat, p


def image_node(mat, img):
    t = mat.node_tree.nodes.new("ShaderNodeTexImage")
    t.image = img
    return t


def normal_map_material(name, img, color, rough, metal=0.0):
    mat, p = principled(name, color, rough, metal)
    nm = mat.node_tree.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.0
    mat.node_tree.links.new(image_node(mat, img).outputs["Color"], nm.inputs["Color"])
    mat.node_tree.links.new(nm.outputs["Normal"], p.inputs["Normal"])
    return mat


def bump_material(name, img, color, rough):
    mat, p = principled(name, color, rough)
    b = mat.node_tree.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 1.0
    b.inputs["Distance"].default_value = 0.08
    mat.node_tree.links.new(image_node(mat, img).outputs["Color"], b.inputs["Height"])
    mat.node_tree.links.new(b.outputs["Normal"], p.inputs["Normal"])
    return mat


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    normal_img, height_img = images()

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(-1.05, 0, 0))
    bpy.context.active_object.data.materials.append(
        normal_map_material("nm_plane", normal_img, (0.7, 0.7, 0.7), 0.35))
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(1.05, 0, 0))
    bpy.context.active_object.data.materials.append(bump_material("bump_plane", height_img, (0.7, 0.6, 0.5), 0.35))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.55, location=(0, 0.6, 0.55), segments=48, ring_count=24)
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(
        normal_map_material("nm_sphere", normal_img, (0.9, 0.7, 0.4), 0.3, metal=1.0))

    light = bpy.data.lights.new("key", "AREA")
    light.size = 1.0
    light.energy = 300.0
    light_obj = bpy.data.objects.new("key", light)
    light_obj.location = (-2.0, -1.5, 2.5)
    light_obj.rotation_euler = (math.radians(40), 0, math.radians(-50))
    light_obj.visible_camera = False
    scene.collection.objects.link(light_obj)

    cam = bpy.data.cameras.new("cam")
    cam.lens = 40.0
    cam_obj = bpy.data.objects.new("cam", cam)
    cam_obj.location = (0, -3.6, 2.6)
    cam_obj.rotation_euler = (math.radians(55), 0, 0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.world = bpy.data.worlds.new("grey")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.2, 0.22, 0.25, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    r = scene.render
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    return scene


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    T.register_addon()

    m = T.compare_with_cycles("normalmap", build_scene, OUT, SAMPLES, bounces=BOUNCES, block=BLOCK)
    ratio = m["ratio"]
    ok = bool(np.all(np.abs(np.asarray(ratio) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("\n=== Normal Map and Bump: Mirage vs Cycles ===")
    print(f"{RES}x{RES}, {SAMPLES} spp, {BOUNCES} bounces, {BLOCK}x{BLOCK} blocks")
    print(f"mean ratio Mirage/Cycles (R, G, B): {ratio[0]:.4f} {ratio[1]:.4f} {ratio[2]:.4f}")
    print(f"block error Mirage vs Cycles: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"noise floors (seed vs seed): Cycles {m['floor'] * 100:.3f} %, Mirage {m['tlx_floor'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'normalmap')}")
    print("PASS" if ok else "FAIL")
