"""Milestone 11 check: shader node programs and closures against Cycles, with the two-seed
criterion of tlx_testing.compare_with_cycles. Five objects under a sun and a grey world:

1. Mix Shader of Diffuse and Glossy, factor from a texture through a Mapping node
2. Principled with Base Color = Hue/Saturation of a texture multiplied (Mix) by a ramp,
   Roughness from Separate Color
3. A leaf card: Mix Shader of Transparent and (Principled + Translucent) by a texture's alpha
4. RGB Curves and Math on a texture, into Base Color
5. Emission seen by camera rays only (Light Path), a diffuse surface otherwise

    blender -b --factory-startup --python scripts/nodes_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SAMPLES = int(argv[0]) if len(argv) > 0 else 1024
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "nodes"))
RES = 256
TEX = 128


def pattern_image():
    u, v = np.meshgrid(np.arange(TEX) / TEX, np.arange(TEX) / TEX)
    px = np.ones((TEX, TEX, 4), dtype=np.float32)
    px[..., 0] = 0.5 + 0.5 * np.sin(2 * math.pi * 3 * u)
    px[..., 1] = 0.5 + 0.5 * np.cos(2 * math.pi * 2 * v)
    px[..., 2] = (u + v) * 0.5
    px[..., 3] = ((np.sin(2 * math.pi * 4 * u) * np.sin(2 * math.pi * 4 * v)) > -0.2).astype(np.float32)
    img = bpy.data.images.new("pattern", TEX, TEX, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "STRAIGHT"
    img.pixels.foreach_set(px.reshape(-1))
    img.pack()
    return img


def new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    return mat, nt, nt.nodes["Material Output"]


def tex_node(nt, img, scale=None):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img
    if scale is not None:
        coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = scale
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, 0.3)
        nt.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], t.inputs["Vector"])
    return t


def mat_mix_shader(img):
    mat, nt, out = new_material("mix_shader")
    t = tex_node(nt, img, scale=(2.0, 1.5, 1.0))
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.8, 0.3, 0.2, 1.0)
    g = nt.nodes.new("ShaderNodeBsdfGlossy")
    g.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1.0)
    g.inputs["Roughness"].default_value = 0.3
    m = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(t.outputs["Color"], m.inputs["Fac"])
    nt.links.new(d.outputs[0], m.inputs[1])
    nt.links.new(g.outputs[0], m.inputs[2])
    nt.links.new(m.outputs[0], out.inputs["Surface"])
    return mat


def mat_color_ops(img):
    mat, nt, out = new_material("color_ops")
    t = tex_node(nt, img)
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = 0.3
    hsv.inputs["Saturation"].default_value = 1.4
    hsv.inputs["Value"].default_value = 0.9
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.2, 0.4, 0.9, 1.0)
    ramp.color_ramp.elements[1].color = (1.0, 0.9, 0.6, 1.0)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.8
    nt.links.new(t.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(t.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Blue"], ramp.inputs["Fac"])
    nt.links.new(hsv.outputs["Color"], mix.inputs[6])
    nt.links.new(ramp.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], p.inputs["Base Color"])
    nt.links.new(sep.outputs["Green"], p.inputs["Roughness"])
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return mat


def mat_leaf(img):
    mat, nt, out = new_material("leaf")
    t = tex_node(nt, img)
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = (0.2, 0.5, 0.1, 1.0)
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    tr.inputs["Color"].default_value = (0.3, 0.6, 0.1, 1.0)
    add = nt.nodes.new("ShaderNodeMixShader")
    add.inputs["Fac"].default_value = 0.4
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(p.outputs[0], add.inputs[1])
    nt.links.new(tr.outputs[0], add.inputs[2])
    nt.links.new(t.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(transparent.outputs[0], mix.inputs[1])
    nt.links.new(add.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def mat_curves_math(img):
    mat, nt, out = new_material("curves_math")
    t = tex_node(nt, img)
    curves = nt.nodes.new("ShaderNodeRGBCurve")
    c = curves.mapping.curves[3]
    c.points[0].location = (0.0, 0.1)
    c.points[1].location = (1.0, 0.8)
    c.points.new(0.5, 0.6)
    curves.mapping.update()
    math_node = nt.nodes.new("ShaderNodeMath")
    math_node.operation = "POWER"
    math_node.inputs[1].default_value = 2.0
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(t.outputs["Color"], curves.inputs["Color"])
    nt.links.new(curves.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(t.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Red"], math_node.inputs[0])
    nt.links.new(math_node.outputs[0], p.inputs["Roughness"])
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return mat


def mat_light_path():
    mat, nt, out = new_material("light_path")
    lp = nt.nodes.new("ShaderNodeLightPath")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (0.2, 0.8, 1.0, 1.0)
    e.inputs["Strength"].default_value = 2.0
    d = nt.nodes.new("ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (0.7, 0.7, 0.7, 1.0)
    m = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], m.inputs["Fac"])
    nt.links.new(d.outputs[0], m.inputs[1])
    nt.links.new(e.outputs[0], m.inputs[2])
    nt.links.new(m.outputs[0], out.inputs["Surface"])
    return mat


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    img = pattern_image()
    floor = T.diffuse_material("floor", (0.6, 0.6, 0.6))
    bpy.ops.mesh.primitive_plane_add(size=8.0)
    bpy.context.active_object.data.materials.append(floor)

    def card(mat, loc, rot=(math.radians(70), 0, 0), size=1.1):
        bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=rot)
        bpy.context.active_object.data.materials.append(mat)

    card(mat_mix_shader(img), (-1.3, 0.0, 0.6))
    card(mat_color_ops(img), (0.0, 0.0, 0.6))
    card(mat_curves_math(img), (1.3, 0.0, 0.6))
    card(mat_leaf(img), (-0.65, -1.0, 0.45), size=0.8)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0.75, -1.0, 0.35))
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(mat_light_path())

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
    m = T.compare_with_cycles("nodes", build_scene, OUT, SAMPLES, bounces=12, block=8)
    ratio = m["ratio"]
    ok = bool(np.all(np.abs(np.asarray(ratio) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("\n=== Node programs and closures: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {ratio[0]:.4f} {ratio[1]:.4f} {ratio[2]:.4f}")
    print(f"block error Mirage vs Cycles: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"noise floors (seed vs seed): Cycles {m['floor'] * 100:.3f} %, Mirage {m['tlx_floor'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'nodes')}")
    print("PASS" if ok else "FAIL")
