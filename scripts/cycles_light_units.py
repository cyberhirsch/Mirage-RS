"""Measures how Cycles turns Blender light settings into radiometric quantities.
A white diffuse plane (albedo 1) is lit straight from above; an orthographic camera
reads the radiance at the point under the light, so irradiance E = pi * L.

    blender -b --factory-startup --python scripts/cycles_light_units.py
"""

import math
import os
import tempfile

import bpy
import numpy as np

H = 2.0  # light height above the plane


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 256
    scene.cycles.use_denoising = False
    scene.cycles.sample_clamp_indirect = 0
    scene.cycles.light_sampling_threshold = 0
    scene.cycles.max_bounces = 1
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("black")
    scene.world.color = (0, 0, 0)
    if scene.world.node_tree:  # new worlds may come with a grey Background node
        for node in scene.world.node_tree.nodes:
            if node.type == "BACKGROUND":
                node.inputs["Strength"].default_value = 0.0

    bpy.ops.mesh.primitive_plane_add(size=1000)
    mat = bpy.data.materials.new("white")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.remove(nodes["Principled BSDF"])
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")  # pure Lambert, albedo 1
    diffuse.inputs["Color"].default_value = (1, 1, 1, 1)
    diffuse.inputs["Roughness"].default_value = 0.0
    mat.node_tree.links.new(diffuse.outputs[0], nodes["Material Output"].inputs["Surface"])
    bpy.context.active_object.data.materials.append(mat)

    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = 0.01
    cam_obj = bpy.data.objects.new("cam", cam)
    cam_obj.location = (0, 0, 10)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return scene


def add_light(scene, kind, power, **settings):
    light = bpy.data.lights.new(kind, kind)
    light.energy = power
    for k, v in settings.items():
        setattr(light, k, v)
    obj = bpy.data.objects.new(kind, light)
    obj.location = (0, 0, H)
    obj.visible_camera = False
    scene.collection.objects.link(obj)
    return light


def measure(scene):
    path = os.path.join(tempfile.gettempdir(), "tlx_units.exr")
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    px = np.array(img.pixels[:]).reshape(-1, 4)
    bpy.data.images.remove(img)
    return float(px[:, 0].mean())


cases = []
s = reset(); add_light(s, "POINT", 100.0, shadow_soft_size=0.0)
L = measure(s); E = math.pi * L
cases.append(("POINT r=0, 100 W", L, f"I/P = {E * H * H / 100:.6f}  (1/4pi = {1 / (4 * math.pi):.6f})"))

s = reset(); add_light(s, "POINT", 100.0, shadow_soft_size=0.25)
L = measure(s); E = math.pi * L
cases.append(("POINT r=0.25, 100 W", L, f"I/P = {E * H * H / 100:.6f} (sphere, near field)"))

s = reset(); add_light(s, "SPOT", 100.0, shadow_soft_size=0.0, spot_size=math.radians(60), spot_blend=0.0)
L = measure(s); E = math.pi * L
cases.append(("SPOT r=0, 100 W", L, f"I/P = {E * H * H / 100:.6f}"))

s = reset(); add_light(s, "SUN", 3.0, angle=0.0)
L = measure(s); E = math.pi * L
cases.append(("SUN 3 W/m2", L, f"E/S = {E / 3:.6f}"))

for shape, size in (("SQUARE", 0.05), ("DISK", 0.05)):
    s = reset(); add_light(s, "AREA", 100.0, shape=shape, size=size)
    A = size * size if shape == "SQUARE" else math.pi * size * size / 4
    L = measure(s); E = math.pi * L
    # Small emitter straight above: E = Le * A / H^2, so Le = E * H^2 / A.
    Le = E * H * H / A
    cases.append((f"AREA {shape} {size} m, 100 W", L, f"Le*A/P = {Le * A / 100:.6f}"))

print("\n=== Cycles light units ===")
print(f"Blender {bpy.app.version_string}")
for name, L, note in cases:
    print(f"{name:28s} L = {L:.6f}   {note}")
