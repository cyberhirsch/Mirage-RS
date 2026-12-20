"""Milestone 11a: Bump nodes with procedural heights and the material Displacement output
(rendered as bump) against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles. Smooth spheres under a sun and a grey world:

1. Noise Texture height, Principled (roughness 0.35)
2. Wave Texture height, inverted, Diffuse
3. Voronoi distance height through Object coordinates, strength 0.6
4. Image Texture height through a Mapping node (UV offsets per bump step)
5. Displacement node of a Noise height on the material output

    blender -b --factory-startup --python scripts/bump_test.py -- [samples] [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 128
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "bump"))


def surface(name, kind="principled"):
    if kind == "principled":
        mat, bsdf = T.principled_material(name, base_color=(0.7, 0.55, 0.4), roughness=0.35)
    else:
        mat = T.diffuse_material(name, (0.7, 0.7, 0.7))
        bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_DIFFUSE")
    return mat, mat.node_tree, bsdf


def bumped(name, height, kind="principled", strength=1.0, distance=0.1, invert=False):
    mat, nt, bsdf = surface(name, kind)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.invert = invert
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    nt.links.new(height(nt), bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def noise(nt):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 6.0
    return n.outputs["Factor"] if "Factor" in n.outputs else n.outputs["Fac"]


def wave(nt):
    w = nt.nodes.new("ShaderNodeTexWave")
    w.inputs["Scale"].default_value = 4.0
    w.inputs["Distortion"].default_value = 2.0
    return w.outputs["Color"]


def voronoi(nt):
    coord = nt.nodes.new("ShaderNodeTexCoord")
    v = nt.nodes.new("ShaderNodeTexVoronoi")
    v.inputs["Scale"].default_value = 4.0
    nt.links.new(coord.outputs["Object"], v.inputs["Vector"])
    return v.outputs["Distance"]


def stripes_image():
    w, h = 256, 128
    img = bpy.data.images.new("stripes", w, h, float_buffer=True)
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    v = 0.5 + 0.5 * np.sin(2 * math.pi * (8 * x + 3 * y))
    img.pixels.foreach_set(np.stack([v, v, v, np.ones_like(v)], -1).astype(np.float32).ravel())
    # A file image, as scenes have: renderers may not see an unsaved generated buffer.
    os.makedirs(OUT, exist_ok=True)
    img.filepath_raw = os.path.join(OUT, "stripes.exr")
    img.file_format = "OPEN_EXR"
    img.save()
    loaded = bpy.data.images.load(img.filepath_raw, check_existing=False)
    loaded.colorspace_settings.name = "Non-Color"
    return loaded


def mapped_image(nt):
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, 0.4)
    nt.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = stripes_image()
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    return tex.outputs["Color"]


def displaced(name):
    mat, nt, _ = surface(name)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.inputs["Scale"].default_value = 0.08
    nt.links.new(noise(nt), d.inputs["Height"])
    nt.links.new(d.outputs["Displacement"], out.inputs["Displacement"])
    if hasattr(mat, "displacement_method"):
        mat.displacement_method = "BUMP"
    return mat


def build():
    scene = T.empty_scene(500, 120)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    mats = [bumped("noise", noise), bumped("wave", wave, kind="diffuse", invert=True),
            bumped("voronoi", voronoi, strength=0.6), bumped("image", mapped_image, distance=0.05),
            displaced("displacement")]
    for i, mat in enumerate(mats):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, radius=0.8,
                     location=(-3.6 + 1.8 * i, 0, 0), segments=128, ring_count=64)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(25)))
    T.add_camera(scene, (0, -9, 0.6), (math.radians(86), 0, 0), lens=40)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("bump", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Procedural bump and Displacement: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'bump')}")
    print("PASS" if ok else "FAIL")
