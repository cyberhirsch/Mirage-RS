"""Milestone 11b, volumes against Cycles (tlx_testing.compare_with_cycles):

- scatter: a volume-only cube of Principled Volume (coloured, anisotropic, with
  absorption) on a floor, lit by a sun and an area light; Volume bounces 4;
- glass: a thick glass slab filled with Volume Absorption (refraction enters and leaves
  the medium) before a chequered emissive wall; judged also by the medium's effect
  (with over without, Mirage's against Cycles');
- emission: a volume-only sphere with an Emission shader on its Volume output, next to a
  diffuse sphere it lights, under a dim world;
- fog: a scattering box around a diffuse sphere and a point light (surfaces and a light
  inside a medium), seen from outside;
- noise: heterogeneous, Principled Volume density from a Noise Texture (Generated);
- glow: heterogeneous emission only, strength from Object Z (like the shed's fog);
- inside: the camera inside a heterogeneous scattering and emitting medium.

Criterion as the other comparisons: mean ratio within 2 %, block error at most 1.3 times
the seed-to-seed expectation plus 0.002.

    blender -b --factory-startup --python scripts/volume_render_test.py -- [samples] [out_dir] [case ...]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "volume_render"))
ONLY = argv[2:]


def volume_material(name, kind, **inputs):
    """A material with no surface and one volume shader on its Volume output."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    node = nt.nodes.new(kind)
    for k, v in inputs.items():
        node.inputs[k].default_value = v
    nt.links.new(node.outputs[0], out.inputs["Volume"])
    return mat


def floor(scene, checker=False):
    mat = T.diffuse_material("floor", (0.6, 0.6, 0.6))
    if checker:
        nt = mat.node_tree
        chk = nt.nodes.new("ShaderNodeTexChecker")
        chk.inputs["Scale"].default_value = 8.0
        chk.inputs["Color1"].default_value = (0.8, 0.8, 0.8, 1)
        chk.inputs["Color2"].default_value = (0.1, 0.1, 0.1, 1)
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_DIFFUSE")
        nt.links.new(chk.outputs["Color"], bsdf.inputs["Color"])
    T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=20, location=(0, 0, -1))


def scatter():
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.05, 0.06, 0.08), 1.0)
    floor(scene)
    T.add_object(bpy.ops.mesh.primitive_cube_add, volume_material(
        "cloud", "ShaderNodeVolumePrincipled", Color=(0.9, 0.7, 0.5, 1), Density=1.5, Anisotropy=0.4,
        **{"Absorption Color": (0.6, 0.8, 1.0, 1)}), size=1.6, location=(0, 0, -0.15))
    T.add_light(scene, "SUN", (0, 0, 5), 2.0, rotation=(math.radians(35), 0, math.radians(30)))
    T.add_light(scene, "AREA", (-2.0, -1.5, 2.0), 200.0, rotation=(math.radians(50), 0, math.radians(-50)))
    T.add_camera(scene, (0, -5.5, 1.2), (math.radians(80), 0, 0), lens=40)
    return scene


def glass():
    # A thick slab, turned a little, in front of a chequered emissive wall: the camera
    # sees the wall through two refractions and the medium between them.
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.02, 0.02, 0.02), 1.0)
    wall = T.emission_material("wall", (1.0, 1.0, 1.0), 1.0)
    nt = wall.node_tree
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 6.0
    chk.inputs["Color1"].default_value = (1.0, 0.9, 0.8, 1)
    chk.inputs["Color2"].default_value = (0.1, 0.15, 0.2, 1)
    nt.links.new(chk.outputs["Color"], next(n for n in nt.nodes if n.type == "EMISSION").inputs["Color"])
    T.add_object(bpy.ops.mesh.primitive_plane_add, wall, size=8, location=(0, 2.5, 0),
                 rotation=(math.radians(90), 0, 0))
    mat, _ = T.principled_material("glass", transmission_weight=1.0, roughness=0.0, ior=1.45)
    nt = mat.node_tree
    ab = nt.nodes.new("ShaderNodeVolumeAbsorption")
    ab.inputs["Color"].default_value = (0.2, 0.5, 0.9, 1)
    ab.inputs["Density"].default_value = 1.5
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    nt.links.new(ab.outputs[0], out.inputs["Volume"])
    slab = T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=1.0, location=(0, 0, 0),
                        rotation=(0, 0, math.radians(20)))
    slab.scale = (2.4, 0.6, 1.6)
    T.add_camera(scene, (0, -5, 0.4), (math.radians(85), 0, 0), lens=40)
    return scene


def emission():
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.02, 0.02, 0.02), 1.0)
    floor(scene)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, volume_material(
        "glow", "ShaderNodeEmission", Color=(1.0, 0.5, 0.2, 1), Strength=3.0), radius=0.7, location=(-0.8, 0, -0.2))
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.8, 0.8, 0.8)),
                 smooth=True, radius=0.5, location=(0.8, 0, -0.5))
    T.add_camera(scene, (0, -5, 1.0), (math.radians(82), 0, 0), lens=40)
    return scene


def fog():
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.02, 0.02, 0.03), 1.0)
    floor(scene)
    T.add_object(bpy.ops.mesh.primitive_cube_add, volume_material(
        "fog", "ShaderNodeVolumeScatter", Color=(0.8, 0.85, 0.9, 1), Density=0.25, Anisotropy=0.2),
        size=4.0, location=(0, 0, 0.99))
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.7, 0.4, 0.3)),
                 smooth=True, radius=0.5, location=(0.4, 0.3, -0.5))
    T.add_light(scene, "POINT", (-0.6, -0.2, 1.2), 150.0)
    T.add_camera(scene, (0, -6.5, 1.5), (math.radians(80), 0, 0), lens=40)
    return scene


def noise():
    # Heterogeneous: Principled Volume density from a Noise Texture over Generated coordinates.
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.05, 0.06, 0.08), 1.0)
    floor(scene)
    mat = volume_material("cloud", "ShaderNodeVolumePrincipled", Color=(0.9, 0.8, 0.7, 1), Anisotropy=0.3,
                          **{"Absorption Color": (0.7, 0.8, 1.0, 1)})
    nt = mat.node_tree
    vol = next(n for n in nt.nodes if n.type == "PRINCIPLED_VOLUME")
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = 3.0
    ramp = nt.nodes.new("ShaderNodeMath")
    ramp.operation = "MULTIPLY"
    ramp.inputs[1].default_value = 4.0
    nt.links.new(tex.outputs["Fac"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], vol.inputs["Density"])
    T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=1.6, location=(0, 0, -0.15))
    T.add_light(scene, "SUN", (0, 0, 5), 2.0, rotation=(math.radians(35), 0, math.radians(30)))
    T.add_light(scene, "AREA", (-2.0, -1.5, 2.0), 200.0, rotation=(math.radians(50), 0, math.radians(-50)))
    T.add_camera(scene, (0, -5.5, 1.2), (math.radians(80), 0, 0), lens=40)
    return scene


def glow():
    # Heterogeneous emission only (the shed's fog): Emission strength from a gradient over
    # Object coordinates, in a volume-only box, next to a diffuse sphere it lights.
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.02, 0.02, 0.02), 1.0)
    floor(scene)
    mat = volume_material("glow", "ShaderNodeEmission", Color=(1.0, 0.6, 0.3, 1))
    nt = mat.node_tree
    em = next(n for n in nt.nodes if n.type == "EMISSION")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY_ADD"
    mul.inputs[1].default_value = 1.5
    mul.inputs[2].default_value = 1.5
    nt.links.new(coord.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mul.inputs[0])
    nt.links.new(mul.outputs[0], em.inputs["Strength"])
    T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=1.4, location=(-0.8, 0, -0.25))
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.8, 0.8, 0.8)),
                 smooth=True, radius=0.5, location=(0.9, 0, -0.5))
    T.add_camera(scene, (0, -5, 1.0), (math.radians(82), 0, 0), lens=40)
    return scene


def inside():
    # The camera inside a heterogeneous medium (scattering plus emission from Object Z),
    # which also holds the floor, a sphere and a point light.
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.02, 0.02, 0.03), 1.0)
    floor(scene)
    mat = volume_material("haze", "ShaderNodeVolumePrincipled", Color=(0.8, 0.85, 0.9, 1),
                          **{"Emission Color": (1.0, 0.7, 0.4, 1)})
    nt = mat.node_tree
    vol = next(n for n in nt.nodes if n.type == "PRINCIPLED_VOLUME")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    dens = nt.nodes.new("ShaderNodeMath")
    dens.operation = "MULTIPLY_ADD"
    dens.inputs[1].default_value = 0.05
    dens.inputs[2].default_value = 0.12
    nt.links.new(coord.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], dens.inputs[0])
    nt.links.new(dens.outputs[0], vol.inputs["Density"])
    nt.links.new(dens.outputs[0], vol.inputs["Emission Strength"])
    T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=12.0, location=(0, 0, 4.99))
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.7, 0.4, 0.3)),
                 smooth=True, radius=0.5, location=(0.4, 0.3, -0.5))
    T.add_light(scene, "POINT", (-0.6, -0.2, 1.2), 150.0)
    T.add_camera(scene, (0, -4.5, 1.2), (math.radians(80), 0, 0), lens=35)
    return scene


def configure(scene):
    scene.cycles.volume_bounces = 4


if __name__ == "__main__":
    T.register_addon()
    results = []
    for name, build in (("scatter", scatter), ("glass", glass), ("emission", emission), ("fog", fog),
                        ("noise", noise), ("glow", glow), ("inside", inside)):
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles(name, build, OUT, SAMPLES, configure=configure)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        if name == "glass":
            # Also the volume's effect alone: the image with the medium over the one
            # without, per pixel block, Mirage's against Cycles' (independent of the glass).
            def no_volume():
                scene = glass()
                nt = bpy.data.materials["glass"].node_tree
                out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
                for link in list(out.inputs["Volume"].links):
                    nt.links.remove(link)
                return scene

            base = T.compare_with_cycles("glass_base", no_volume, OUT, SAMPLES, configure=configure)
            bt, bc = T.blocks(base["mirage"], 8), T.blocks(base["cycles"], 8)
            lit = (bt > 0.01) & (bc > 0.01)
            eff = (T.blocks(m["mirage"], 8)[lit] / bt[lit]) / (T.blocks(m["cycles"], 8)[lit] / bc[lit])
            ok = ok and bool(abs(float(np.mean(eff)) - 1.0) < 0.005 and float(np.mean(np.abs(eff - 1.0))) < 0.01)
            print(f"VOLUME glass effect (with / without medium, Mirage over Cycles): mean {np.mean(eff):.4f}, "
                  f"mean |deviation| {np.mean(np.abs(eff - 1.0)) * 100:.3f} %")
        results.append(ok)
        print(f"VOLUME {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, Mirage {m['t_mirage']:.1f} s"
              f" | {'PASS' if ok else 'FAIL'}")
    print("PASS" if results and all(results) else "FAIL")
