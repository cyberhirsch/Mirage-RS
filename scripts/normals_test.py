"""Milestone 11a: normals through node graphs, displacement vectors, Ambient Occlusion and
socket-driven Noise against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles. Smooth spheres on a floor under a sun and a grey world:

1. two Normal Map nodes mixed (Mix, vector) into the BSDF Normal
2. a Bump node whose Normal input is a Normal Map (the base normal of the bump)
3. a Normal Map's output used as a colour (base colour), the sphere unbumped
4. the material Displacement from a Mix of two Displacement nodes
5. an Ambient Occlusion node's Color into base colour (the floor occludes)
6. Noise Texture whose Roughness and Scale come from other nodes, into base colour

    blender -b --factory-startup --python scripts/normals_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "normals"))


def normal_image(name, fx, fy):
    """A tangent-space normal map of a smooth height sin(fx u) sin(fy v), saved as a file."""
    w, h = 256, 128
    img = bpy.data.images.new(name, w, h, float_buffer=True)
    v, u = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    dx = 0.5 * np.cos(2 * math.pi * fx * u) * np.sin(2 * math.pi * fy * v)
    dy = 0.5 * np.sin(2 * math.pi * fx * u) * np.cos(2 * math.pi * fy * v)
    n = np.stack([-dx, -dy, np.ones_like(dx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    img.pixels.foreach_set(np.concatenate([n * 0.5 + 0.5, np.ones_like(dx)[..., None]], -1).astype(np.float32).ravel())
    os.makedirs(OUT, exist_ok=True)
    img.filepath_raw = os.path.join(OUT, f"{name}.exr")
    img.file_format = "OPEN_EXR"
    img.save()
    loaded = bpy.data.images.load(img.filepath_raw, check_existing=False)
    loaded.colorspace_settings.name = "Non-Color"
    return loaded


def normal_map(nt, image, strength=1.0):
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = strength
    nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
    return nm.outputs["Normal"]


def principled(name, colour=(0.7, 0.55, 0.4), roughness=0.35):
    mat, bsdf = T.principled_material(name, base_color=colour, roughness=roughness)
    return mat, mat.node_tree, bsdf


def mixed_normals(a, b):
    mat, nt, bsdf = principled("mixed_normals")
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "VECTOR"
    mix.inputs["Factor"].default_value = 0.4
    nt.links.new(normal_map(nt, a), mix.inputs[4])
    nt.links.new(normal_map(nt, b), mix.inputs[5])
    nt.links.new(mix.outputs[1], bsdf.inputs["Normal"])
    return mat


def bump_on_normal_map(a):
    mat, nt, bsdf = principled("bump_on_map")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 7.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.05
    nt.links.new(noise.outputs[0], bump.inputs["Height"])
    nt.links.new(normal_map(nt, a), bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def normal_as_colour(a):
    mat, nt, bsdf = principled("normal_colour", roughness=0.6)
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "ABSOLUTE"
    nt.links.new(normal_map(nt, a), vm.inputs[0])
    nt.links.new(vm.outputs[0], bsdf.inputs["Base Color"])
    return mat


def displacement_mix():
    mat, nt, _ = principled("displacement_mix")
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    disps = []
    for scale, kind in ((6.0, "ShaderNodeTexNoise"), (3.0, "ShaderNodeTexWave")):
        tex = nt.nodes.new(kind)
        tex.inputs["Scale"].default_value = scale
        d = nt.nodes.new("ShaderNodeDisplacement")
        d.inputs["Scale"].default_value = 0.06
        nt.links.new(tex.outputs[0] if kind.endswith("Noise") else tex.outputs["Factor" if "Factor" in tex.outputs else "Fac"],
                     d.inputs["Height"])
        disps.append(d.outputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "VECTOR"
    mix.inputs["Factor"].default_value = 0.5
    nt.links.new(disps[0], mix.inputs[4])
    nt.links.new(disps[1], mix.inputs[5])
    nt.links.new(mix.outputs[1], out.inputs["Displacement"])
    if hasattr(mat, "displacement_method"):
        mat.displacement_method = "BUMP"
    return mat


def ambient_occlusion():
    mat, nt, bsdf = principled("ao", roughness=0.6)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Color"].default_value = (0.9, 0.8, 0.6, 1)
    ao.inputs["Distance"].default_value = 0.6
    ao.samples = 16
    nt.links.new(ao.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def driven_noise():
    mat, nt, bsdf = principled("driven_noise", roughness=0.6)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Object"], sep.inputs[0])
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value = -1.0
    nt.links.new(sep.outputs["Z"], rng.inputs["Value"])
    scale = nt.nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY_ADD"
    scale.inputs[1].default_value = 6.0
    scale.inputs[2].default_value = 2.0
    nt.links.new(sep.outputs["X"], scale.inputs[0])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(rng.outputs["Result"], noise.inputs["Roughness"])
    nt.links.new(scale.outputs[0], noise.inputs["Scale"])
    nt.links.new(noise.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build():
    scene = T.empty_scene(600, 120)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    a, b = normal_image("nm_a", 6, 3), normal_image("nm_b", 2, 5)
    mats = [mixed_normals(a, b), bump_on_normal_map(a), normal_as_colour(b), displacement_mix(),
            ambient_occlusion(), driven_noise()]
    for i, mat in enumerate(mats):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, radius=0.8,
                     location=(-4.5 + 1.8 * i, 0, 0), segments=128, ring_count=64)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)),
                 size=20, location=(0, 0, -0.82))
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(25)))
    T.add_camera(scene, (0, -11, 0.8), (math.radians(87), 0, 0), lens=40)
    return scene


if __name__ == "__main__":
    m = T.compare_with_cycles("normals", build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Normals through nodes, displacement, AO: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'normals')}")
    print("PASS" if ok else "FAIL")
