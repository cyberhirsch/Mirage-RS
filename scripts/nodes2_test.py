"""Milestone 11 check: procedural and scene-data nodes against Cycles, with the two-seed
criterion of tlx_testing.compare_with_cycles. Under a sun and a grey world:

1. Noise Texture (3D fBm, generated coordinates) as Base Color, its colour output
   through a Mapping node as Roughness
2. Gradient Textures (linear, radial, spherical) multiplied together
3. Fresnel mixing Diffuse and Glossy on a sphere
4. Object Info Random driving a ramp, on several instances of one mesh
5. Color Attribute (corner domain) as Base Color
6. Camera Data View Z Depth and Light Path Ray Length into a ramp

    blender -b --factory-startup --python scripts/nodes2_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from nodes_test import new_material  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SAMPLES = int(argv[0]) if len(argv) > 0 else 1024
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "nodes2"))
RES = 256


def principled(nt, out):
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return p


def mat_noise():
    mat, nt, out = new_material("noise")
    p = principled(nt, out)
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 3.0
    n.inputs["Detail"].default_value = 3.5
    n.inputs["Roughness"].default_value = 0.6
    nt.links.new(n.outputs[0], p.inputs["Base Color"])
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (2.0, 2.0, 2.0)
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Distortion"].default_value = 0.5
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], n2.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(n2.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], p.inputs["Roughness"])
    return mat


def mat_gradient():
    mat, nt, out = new_material("gradient")
    p = principled(nt, out)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mix = None
    for kind in ("LINEAR", "RADIAL", "SPHERICAL"):
        g = nt.nodes.new("ShaderNodeTexGradient")
        g.gradient_type = kind
        nt.links.new(coord.outputs["Object"], g.inputs["Vector"])
        if mix is None:
            mix = g.outputs["Color"]
            continue
        m = nt.nodes.new("ShaderNodeMix")
        m.data_type = "RGBA"
        m.blend_type = "ADD"
        m.inputs["Factor"].default_value = 0.5
        nt.links.new(mix, m.inputs[6])
        nt.links.new(g.outputs["Color"], m.inputs[7])
        mix = m.outputs[2]
    nt.links.new(mix, p.inputs["Base Color"])
    return mat


def mat_fresnel():
    mat, nt, out = new_material("fresnel")
    f = nt.nodes.new("ShaderNodeFresnel")
    f.inputs["IOR"].default_value = 1.8
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.2, 0.4, 0.8, 1.0)
    g = nt.nodes.new("ShaderNodeBsdfGlossy")
    g.inputs["Roughness"].default_value = 0.2
    m = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(f.outputs[0], m.inputs["Fac"])
    nt.links.new(d.outputs[0], m.inputs[1])
    nt.links.new(g.outputs[0], m.inputs[2])
    nt.links.new(m.outputs[0], out.inputs["Surface"])
    return mat


def mat_object_random():
    mat, nt, out = new_material("object_random")
    p = principled(nt, out)
    info = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.9, 0.2, 0.1, 1.0)
    ramp.color_ramp.elements[1].color = (0.1, 0.3, 0.9, 1.0)
    nt.links.new(info.outputs["Random"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    return mat


def mat_color_attribute():
    mat, nt, out = new_material("color_attribute")
    p = principled(nt, out)
    a = nt.nodes.new("ShaderNodeVertexColor")
    nt.links.new(a.outputs["Color"], p.inputs["Base Color"])
    return mat


def mat_camera_data():
    mat, nt, out = new_material("camera_data")
    p = principled(nt, out)
    cam = nt.nodes.new("ShaderNodeCameraData")
    lp = nt.nodes.new("ShaderNodeLightPath")
    m = nt.nodes.new("ShaderNodeMath")
    m.operation = "MULTIPLY"
    nt.links.new(cam.outputs["View Z Depth"], m.inputs[0])
    nt.links.new(lp.outputs["Ray Length"], m.inputs[1])
    r = nt.nodes.new("ShaderNodeMapRange")
    r.inputs["From Min"].default_value = 15.0
    r.inputs["From Max"].default_value = 30.0
    nt.links.new(m.outputs[0], r.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.1, 0.8, 0.2, 1.0)
    ramp.color_ramp.elements[1].color = (0.9, 0.9, 0.2, 1.0)
    nt.links.new(r.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    return mat


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    floor = T.diffuse_material("floor", (0.6, 0.6, 0.6))
    bpy.ops.mesh.primitive_plane_add(size=10.0)
    bpy.context.active_object.data.materials.append(floor)

    def card(mat, loc):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=loc, rotation=(math.radians(70), 0, 0))
        ob = bpy.context.active_object
        ob.scale = (0.55, 0.55, 0.55)
        ob.data.materials.append(mat)
        return ob

    card(mat_noise(), (-1.3, 0.0, 0.6))
    card(mat_gradient(), (0.0, 0.0, 0.6))
    attr = card(mat_color_attribute(), (1.3, 0.0, 0.6))
    colors = attr.data.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    for i, c in enumerate([(1, 0.1, 0.1, 1), (0.1, 1, 0.1, 1), (0.1, 0.1, 1, 1), (1, 1, 0.1, 1)]):
        colors.data[i].color = c
    attr.data.color_attributes.render_color_index = 0

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(-1.0, -1.0, 0.35))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_fresnel())
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(1.0, -1.0, 0.35))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_camera_data())

    rnd = mat_object_random()
    bpy.ops.mesh.primitive_cube_add(size=0.22, location=(-0.4, -1.1, 0.11))
    cube = bpy.context.active_object
    cube.data.materials.append(rnd)
    for i in range(1, 6):
        dup = cube.copy()  # linked duplicates: one mesh, one random number per object
        dup.location = (-0.4 + 0.18 * i, -1.1 + 0.25 * (i % 2), 0.11)
        scene.collection.objects.link(dup)

    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 3.0
    sun.angle = math.radians(3.0)
    sun_obj = bpy.data.objects.new("sun", sun)
    sun_obj.rotation_euler = (math.radians(35), 0.0, math.radians(30))
    scene.collection.objects.link(sun_obj)
    T.set_world(scene, (0.25, 0.28, 0.32), 1.0)

    cam = bpy.data.cameras.new("cam")
    cam.lens = 35.0
    cam_obj = bpy.data.objects.new("cam", cam)
    cam_obj.location = (0.0, -4.6, 2.2)
    cam_obj.rotation_euler = (math.radians(68), 0, 0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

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
    m = T.compare_with_cycles("nodes2", build_scene, OUT, SAMPLES, bounces=12, block=8)
    ratio = m["ratio"]
    ok = bool(np.all(np.abs(np.asarray(ratio) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("\n=== Procedural and scene-data nodes: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {ratio[0]:.4f} {ratio[1]:.4f} {ratio[2]:.4f}")
    print(f"block error Mirage vs Cycles: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"noise floors (seed vs seed): Cycles {m['floor'] * 100:.3f} %, Mirage {m['tlx_floor'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'nodes2')}")
    print("PASS" if ok else "FAIL")
