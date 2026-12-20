"""Isolates the materials-scene differences against Cycles: rough glass and the
image-textured sphere.

    blender -b --factory-startup --python scripts/materials_debug.py -- [out_dir] [tests...]

tests: glass_furnace texture (default: both)
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "materials_debug"))
TESTS = args[1:] or ["glass_furnace", "texture"]
FROSTED = [t.split(":", 1)[1] for t in TESTS if t.startswith("frosted:")]  # frosted:<variant> picks one
if FROSTED:
    TESTS.append("frosted")


def look_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def furnace_mean(img, res):
    ys, xs = np.mgrid[0:res, 0:res]
    inside = np.hypot((xs + 0.5) / res * 2.4 - 1.2, (ys + 0.5) / res * 2.4 - 1.2) < 0.9
    return float(img.mean(axis=2)[inside].mean())


def glass_furnace():
    """White furnace in both renderers: how much energy each keeps through rough glass."""
    res = 64
    for rough in (0.1, 0.25, 0.4, 0.6, 1.0):
        scene = T.empty_scene(res)
        T.set_world(scene, (1.0, 1.0, 1.0), 1.0)
        mat, _ = T.principled_material("g", base_color=(1, 1, 1), transmission_weight=1.0, roughness=rough,
                                       ior=1.45)
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=128, ring_count=64)
        T.add_camera(scene, (0, -5, 0), (math.radians(90), 0, 0), ortho_scale=2.4)
        T.setup_cycles(scene, 1024, bounces=128)
        cyc, _ = T.render(scene, os.path.join(OUT, "glass_furnace", f"cycles_r{rough}.exr"))
        T.setup_mirage(scene, 1024, bounces=128)
        tlx, _ = T.render(scene, os.path.join(OUT, "glass_furnace", f"mirage_r{rough}.exr"))
        c, t = furnace_mean(cyc, res), furnace_mean(tlx, res)
        print(f"RESULT glass furnace r{rough:<4} Cycles {c:.4f}  Mirage {t:.4f}  ratio {t / c:.4f}")


def textured_scene(interpolation, float_image):
    def build():
        scene = T.empty_scene(200, 200)
        T.set_world(scene, (1, 1, 1), 0.1)
        T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=20)
        mat, p = T.principled_material("textured", roughness=0.5)
        image = bpy.data.images.new("grid", 512, 512, float_buffer=float_image)
        image.generated_type = "COLOR_GRID"
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.interpolation = interpolation
        mat.node_tree.links.new(tex.outputs["Color"], p.inputs["Base Color"])
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=96, ring_count=48,
                     radius=0.45, location=(0, 0, 0.45))
        T.add_light(scene, "AREA", (0, -1.0, 4.0), 600.0, size=2.0, visible_camera=False)
        cam = T.add_camera(scene, (0, -2.5, 1.0), (0, 0, 0), lens=50)
        look_at(cam, (0, 0, 0.45))
        return scene
    return build


def texture():
    for interp, flt in (("Linear", False), ("Closest", False), ("Linear", True)):
        name = f"texture_{interp.lower()}_{'float' if flt else 'byte'}"
        m = T.compare_with_cycles(name, textured_scene(interp, flt), OUT, 1024)
        r = m["ratio"]
        print(f"RESULT {name:24s} ratio {r[0]:.4f} {r[1]:.4f} {r[2]:.4f} | error {m['error'] * 100:.3f} % "
              f"vs expected {m['expected'] * 100:.3f} %")


def glass_plane():
    """One glass interface in a white world, seen at cos(angle) = mu. The pixel is the
    energy-compensated single-scattering albedo: 1 for a perfect compensation table."""
    rows = []
    for side in ("front", "back"):
        for rough in (0.25, 0.4, 0.6, 1.0):
            for mu in (0.1, 0.3, 0.5, 0.7, 0.9):
                scene = T.empty_scene(8)
                T.set_world(scene, (1.0, 1.0, 1.0), 1.0)
                mat, _ = T.principled_material("g", base_color=(1, 1, 1), transmission_weight=1.0,
                                               roughness=rough, ior=1.45)
                plane = T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=100.0)
                if side == "back":
                    plane.rotation_euler = (math.pi, 0, 0)  # normal down; the camera sees the back
                theta = math.acos(mu)
                cam = T.add_camera(scene, (0, -5 * math.sin(theta), 5 * math.cos(theta)), (0, 0, 0),
                                   ortho_scale=0.5)
                look_at(cam, (0, 0, 0))
                values = []
                for setup in (lambda: T.setup_cycles(scene, 4096, bounces=1),
                              lambda: T.setup_mirage(scene, 4096, bounces=1)):
                    setup()
                    img, _ = T.render(scene, os.path.join(OUT, "glass_plane", "tmp.exr"))
                    values.append(float(img.mean()))
                rows.append((side, rough, mu, *values))
                print(f"RESULT plane {side:5s} r{rough:<4} mu {mu:.1f}  Cycles {values[0]:.4f}  "
                      f"Mirage {values[1]:.4f}  ratio {values[1] / values[0]:.4f}")
    np.savetxt(os.path.join(OUT, "glass_plane", "glass_plane.csv"),
               np.array([(0 if s == "front" else 1, r, m, c, t) for s, r, m, c, t in rows]),
               delimiter=",", header="back,roughness,mu,cycles,mirage", fmt="%.5f")


def frosted_scene(world, light, roughness=0.4, smooth=True):
    def build():
        scene = T.empty_scene(200, 200)
        T.set_world(scene, (1, 1, 1), world)
        T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=20)
        mat, _ = T.principled_material("frosted", base_color=(1, 1, 1), transmission_weight=1.0,
                                       roughness=roughness, ior=1.45)
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=smooth,
                     segments=96 if smooth else 384, ring_count=48 if smooth else 192,
                     radius=0.45, location=(0, 0, 0.45))
        if light:
            T.add_light(scene, "AREA", (0, -1.0, 4.0), 600.0, size=2.0, visible_camera=False)
        cam = T.add_camera(scene, (0, -2.5, 1.0), (0, 0, 0), lens=50)
        look_at(cam, (0, 0, 0.45))
        return scene
    return build


def frosted():
    variants = (("both", 0.1, True, 0.4, True, 12), ("light_only", 0.0, True, 0.4, True, 12),
                ("world_only", 1.0, False, 0.4, True, 12), ("light_only_r0", 0.0, True, 0.0, True, 12),
                ("light_only_flat", 0.0, True, 0.4, False, 12), ("light_only_b64", 0.0, True, 0.4, True, 64))
    for name, world, light, rough, smooth, bounces in variants:
        if FROSTED and name not in FROSTED:
            continue
        m = T.compare_with_cycles(f"frosted_{name}", frosted_scene(world, light, rough, smooth), OUT, 2048,
                                  bounces=bounces)
        r = m["ratio"]
        print(f"RESULT frosted {name:14s} ratio {r[0]:.4f} {r[1]:.4f} {r[2]:.4f} | error {m['error'] * 100:.3f} % "
              f"vs expected {m['expected'] * 100:.3f} %")


if "frosted" in TESTS:
    frosted()
if "glass_plane" in TESTS:
    glass_plane()
if "glass_furnace" in TESTS:
    glass_furnace()
if "texture" in TESTS:
    texture()
