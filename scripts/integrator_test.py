"""Cycles' integrator settings (T-55) against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles. Mirage takes them from scene.cycles; each case sets
some of them on a scene with diffuse, glossy, metal and glass surfaces:

    bounces      diffuse 1, glossy 1, transmission 2
    transparent  transparent 1 (a card with a transparent mix)
    clamp      Clamp Direct 1.0, Clamp Indirect 0.2
    filter     Filter Glossy 1.0 (a sharp mirror lit through diffuse bounces)
    caustics   reflective and refractive caustics off
    simplify     Simplify texture limit 128 on a 512 x 512 striped wall (Closest)
    threshold    light threshold 1.0 with 40 dim point lights (Cycles applies it only
                 without its light tree, so the case turns that off)

    blender -b --factory-startup --python scripts/integrator_test.py -- [samples] [out_dir] [cases...]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "integrator"))
CASES = argv[2:] or ["bounces", "transparent", "clamp", "filter", "caustics", "threshold", "simplify"]


def transparent_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.6
    nt.links.new(nt.nodes.new("ShaderNodeBsdfDiffuse").outputs[0], mix.inputs[1])
    nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def stripes_material(name, size=512):
    """Fine stripes that average out when the image is scaled down."""
    img = bpy.data.images.new(name, size, size)
    x = np.arange(size)
    v = np.where((x[None, :] // 2 + x[:, None] // 3) % 2 == 0, 0.9, 0.1).astype(np.float32)
    px = np.ones((size, size, 4), np.float32)
    px[..., 0], px[..., 1], px[..., 2] = v, v * 0.4, 0.2
    img.pixels.foreach_set(px.reshape(-1))
    img.pack()
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Closest"
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 1.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.0
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build_scene(dim_lights=0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    grey = T.diffuse_material("grey", (0.7, 0.7, 0.7))
    red = stripes_material("stripes")
    bpy.ops.mesh.primitive_plane_add(size=8.0)
    bpy.context.active_object.data.materials.append(grey)
    bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 2.0, 2.0), rotation=(math.radians(90), 0, 0))
    bpy.context.active_object.data.materials.append(red)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add,
                 T.principled_material("mirror", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.02)[0],
                 smooth=True, radius=0.6, location=(-1.0, 0.5, 0.6))
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add,
                 T.principled_material("glass", transmission_weight=1.0, roughness=0.15, ior=1.5)[0],
                 smooth=True, radius=0.5, location=(0.6, -0.4, 0.5))
    T.add_object(bpy.ops.mesh.primitive_plane_add, transparent_material("card"), size=1.2,
                 location=(1.6, 0.6, 0.6), rotation=(math.radians(90), 0, math.radians(-30)))
    T.add_object(bpy.ops.mesh.primitive_cube_add,
                 T.principled_material("plastic", base_color=(0.2, 0.4, 0.8), roughness=0.3)[0],
                 size=0.6, location=(-0.2, 1.2, 0.3))
    T.add_light(scene, "AREA", (0.5, -1.0, 3.0), 120.0, size=0.6)
    T.add_light(scene, "POINT", (-2.0, -1.0, 1.5), 60.0, shadow_soft_size=0.05)
    rng = np.random.default_rng(5)
    for i in range(dim_lights):
        x, y = rng.uniform(-3, 3, 2)
        T.add_light(scene, "POINT", (x, y, rng.uniform(0.3, 2.5)), rng.uniform(0.02, 0.3), shadow_soft_size=0.1,
                    visible_camera=False)
    T.set_world(scene, (0.05, 0.06, 0.08), 1.0)
    T.add_camera(scene, (0.0, -6.0, 2.6), (math.radians(72), 0.0, 0.0), lens=35)
    r = scene.render
    r.resolution_x = r.resolution_y = 192
    r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    return scene


def setter(**values):
    def configure(scene):
        for k, v in values.items():
            setattr(scene.cycles, k, v)
    return configure


SETUPS = {
    "bounces": (0, setter(diffuse_bounces=1, glossy_bounces=1, transmission_bounces=2)),
    "transparent": (0, setter(transparent_max_bounces=1)),
    "clamp": (0, setter(sample_clamp_direct=1.0, sample_clamp_indirect=0.2)),
    "filter": (0, setter(blur_glossy=1.0)),
    "caustics": (0, setter(caustics_reflective=False, caustics_refractive=False)),
    "threshold": (40, setter(light_sampling_threshold=1.0, use_light_tree=False)),
    "simplify": (0, lambda scene: (setattr(scene.render, "use_simplify", True),
                                   setattr(scene.cycles, "texture_limit_render", "128"))),
}
# Reported, not judged (none at present).
REPORT_ONLY = set()

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    T.register_addon()
    # Each setting is judged by its effect, the mean change against the scene without it,
    # which must agree with Cycles' within 0.5 %; the base scene's own ratio is printed.
    bases = {}
    all_ok = True
    for case in CASES:
        dim, configure = SETUPS[case]
        if dim not in bases:
            bases[dim] = T.compare_with_cycles(f"base{dim}", lambda: build_scene(dim), OUT, SAMPLES, bounces=12)
            b = bases[dim]
            print(f"base{dim}: ratio {' '.join(f'{r:.4f}' for r in b['ratio'])} | error {b['error'] * 100:.3f} % "
                  f"vs expected {b['expected'] * 100:.3f} %")
        base = bases[dim]
        m = T.compare_with_cycles(case, lambda: build_scene(dim), OUT, SAMPLES, bounces=12, block=8,
                                  configure=configure)
        eff_t = m["mirage"].mean((0, 1)) / base["mirage"].mean((0, 1))
        eff_c = m["cycles"].mean((0, 1)) / base["cycles"].mean((0, 1))
        effect = eff_t / eff_c
        ok = bool(np.all(np.abs(effect - 1.0) < 0.005))
        if case not in REPORT_ONLY:
            all_ok = all_ok and ok
        print(f"{case:11s} effect Cycles {eff_c.mean():.4f}, Mirage {eff_t.mean():.4f} (ratio "
              f"{effect[0]:.4f} {effect[1]:.4f} {effect[2]:.4f}) | error {m['error'] * 100:.3f} % vs expected "
              f"{m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}{' (report only)' if case in REPORT_ONLY else ''}")
    print("PASS" if all_ok else "FAIL")
