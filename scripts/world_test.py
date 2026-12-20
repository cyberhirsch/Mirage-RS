"""Milestone 11a: world node trees that the environment cannot take directly, baked by
Mirage's world program, against Cycles with the two-seed criterion of
tlx_testing.compare_with_cycles. Two diffuse spheres under one world, the world in view:

- a gradient over the ray direction (Generated Z through Map Range into Mix Color)
- plus an Environment Texture in mirror-ball projection of a generated image (Add Shader)
- camera rays see another colour (Mix Shader by Light Path Is Camera Ray)

    blender -b --factory-startup --python scripts/world_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "world"))


def ball_image():
    """A float image of soft colour bands, so the mirror-ball lookup shows its mapping."""
    w = h = 128
    img = bpy.data.images.new("ball", w, h, float_buffer=True)
    y, x = np.mgrid[0:h, 0:w] / np.array([h - 1, w - 1])[:, None, None]
    px = np.stack([0.5 + 0.5 * np.sin(6 * x), 0.5 + 0.5 * np.cos(5 * y), x * y, np.ones_like(x)], -1)
    img.pixels.foreach_set(px.astype(np.float32).ravel())
    os.makedirs(OUT, exist_ok=True)
    img.filepath_raw = os.path.join(OUT, "ball.exr")
    img.file_format = "OPEN_EXR"
    img.save()
    return bpy.data.images.load(img.filepath_raw, check_existing=False)


def world(scene):
    w = bpy.data.worlds.new("nodes")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value = -1.0
    nt.links.new(sep.outputs["Z"], rng.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (0.6, 0.35, 0.15, 1)
    mix.inputs["B"].default_value = (0.2, 0.45, 1.0, 1)
    nt.links.new(rng.outputs["Result"], mix.inputs["Factor"])
    sky = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(mix.outputs["Result"], sky.inputs["Color"])
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = ball_image()
    env.projection = "MIRROR_BALL"
    ball = nt.nodes.new("ShaderNodeBackground")
    ball.inputs["Strength"].default_value = 0.4
    nt.links.new(env.outputs["Color"], ball.inputs["Color"])
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(sky.outputs[0], add.inputs[0])
    nt.links.new(ball.outputs[0], add.inputs[1])
    seen = nt.nodes.new("ShaderNodeBackground")
    seen.inputs["Color"].default_value = (0.05, 0.3, 0.1, 1)
    path = nt.nodes.new("ShaderNodeLightPath")
    choose = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Camera Ray"], choose.inputs["Fac"])
    nt.links.new(add.outputs[0], choose.inputs[1])
    nt.links.new(seen.outputs[0], choose.inputs[2])
    nt.links.new(choose.outputs[0], out.inputs["Surface"])
    scene.world = w


def build():
    scene = T.empty_scene(320, 160)
    world(scene)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("grey", (0.8, 0.8, 0.8)),
                 smooth=True, radius=0.8, location=(-1.0, 0, 0), segments=96, ring_count=48)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("white", (0.9, 0.9, 0.9)),
                 smooth=True, radius=0.8, location=(1.0, 0, 0), segments=96, ring_count=48)
    T.add_camera(scene, (0, -6, 0.3), (math.radians(88), 0, 0), lens=40)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("world", build, OUT, SAMPLES, bounces=4)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== World node program: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'world')}")
    print("PASS" if ok else "FAIL")
