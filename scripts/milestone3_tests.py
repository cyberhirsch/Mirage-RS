"""Milestone 3 checks: white furnace (energy conservation of each BSDF), a Veach
MIS scene, a materials scene with an image texture, and a Cornell box lit by an
emissive mesh. All but the furnace compare Mirage against Cycles.

    blender -b --factory-startup --python scripts/milestone3_tests.py -- [out_dir] [tests...]

tests: furnace veach materials emissive (default: all)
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
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "milestone3"))
LAMP_Z = float(os.environ.get("TLX_LAMP_Z", "1.98"))  # emissive test: lamp height below the 2 m ceiling
TESTS = args[1:] or ["furnace", "veach", "materials", "emissive"]
summary = []


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def verdict(m, tolerance=1.25):
    """Error within tolerance of what the two renderers' own noise explains; a bias adds on top."""
    ok = m["error"] <= tolerance * m["expected"] + 2e-4 and np.all(np.abs(m["ratio"] - 1.0) < 0.01)
    return "PASS" if ok else "FAIL"


def report_compare(name, m):
    r = m["ratio"]
    line = (f"{name:10s} ratio {r[0]:.4f} {r[1]:.4f} {r[2]:.4f} | error {m['error'] * 100:.3f} % "
            f"vs expected {m['expected'] * 100:.3f} % | noise Cycles {m['floor'] * 100:.3f} %, "
            f"Mirage {m['tlx_floor'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, Mirage {m['t_mirage']:.1f} s"
            f" | {verdict(m)}")
    summary.append(line)
    print(line)


# --- White furnace -----------------------------------------------------------------

FURNACE = [
    ("diffuse", "diffuse", {}),
    ("dielectric r0.0", "principled", dict(base_color=(1, 1, 1), roughness=0.0)),
    ("dielectric r0.5", "principled", dict(base_color=(1, 1, 1), roughness=0.5)),
    ("dielectric r1.0", "principled", dict(base_color=(1, 1, 1), roughness=1.0)),
    ("metal r0.1", "principled", dict(base_color=(1, 1, 1), metallic=1.0, roughness=0.1)),
    ("metal r0.5", "principled", dict(base_color=(1, 1, 1), metallic=1.0, roughness=0.5)),
    ("metal r1.0", "principled", dict(base_color=(1, 1, 1), metallic=1.0, roughness=1.0)),
    ("glass r0.0", "principled", dict(base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0)),
    ("glass r0.5", "principled", dict(base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.5)),
    ("glass r1.0", "principled", dict(base_color=(1, 1, 1), transmission_weight=1.0, roughness=1.0)),
]


def furnace():
    res = 96
    folder = os.path.join(OUT, "furnace")
    strips = []
    ys, xs = np.mgrid[0:res, 0:res]
    # Orthographic scale 2.4 over a unit sphere: keep pixels well inside the silhouette.
    rad = np.hypot((xs + 0.5) / res * 2.4 - 1.2, (ys + 0.5) / res * 2.4 - 1.2)
    inside = rad < 0.9
    for label, kind, inputs in FURNACE:
        scene = T.empty_scene(res)
        T.set_world(scene, (1.0, 1.0, 1.0), 1.0)
        mat = T.diffuse_material("white", (1, 1, 1)) if kind == "diffuse" else T.principled_material("m", **inputs)[0]
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=128, ring_count=64, radius=1.0)
        T.add_camera(scene, (0, -5, 0), (math.radians(90), 0, 0), ortho_scale=2.4)
        T.setup_mirage(scene, 1024, bounces=128)
        img, _ = T.render(scene, os.path.join(folder, label.replace(" ", "_") + ".exr"))
        lum = img.mean(axis=2)
        mean = float(lum[inside].mean())
        worst = float(np.abs(T.blocks(img, 8).mean(axis=2) - 1.0).max())
        line = f"furnace {label:16s} mean {mean:.4f} | worst 8x8 block {worst * 100:.2f} % | " + \
               ("PASS" if abs(mean - 1.0) < 0.01 and worst < 0.03 else "FAIL")
        summary.append(line)
        print(line)
        strips.append(img)
    T.save_png(strips, os.path.join(folder, "furnace.png"))


# --- Veach MIS scene -----------------------------------------------------------------

def build_veach():
    scene = T.empty_scene(384, 256)
    T.set_world(scene, (1, 1, 1), 0.01)
    cam = T.add_camera(scene, (0, -6.0, 2.4), (0, 0, 0), lens=40)
    look_at(cam, (0, 0, 0.4))
    light_center = Vector((0, 2.5, 2.6))
    for i, rough in enumerate((0.05, 0.12, 0.25, 0.5)):
        c = Vector((0, -1.3 + 0.8 * i, 0.15 * i))
        n = ((cam.location - c).normalized() + (light_center - c).normalized()).normalized()
        tilt = math.atan2(-n.y, n.z)
        mat, _ = T.principled_material(f"plate{i}", base_color=(0.8, 0.8, 0.8), metallic=1.0, roughness=rough)
        plate = T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=1.0, location=c, rotation=(tilt, 0, 0))
        plate.scale = (4.0, 0.7, 0.03)
    for i, radius in enumerate((0.03, 0.1, 0.3, 0.9)):
        T.add_light(scene, "POINT", (-2.4 + 1.6 * i, 2.5, 2.6), 80.0, shadow_soft_size=radius)
    return scene


# --- Materials scene ------------------------------------------------------------------

def build_materials():
    scene = T.empty_scene(480, 200)
    T.set_world(scene, (1, 1, 1), 0.1)
    floor = T.diffuse_material("floor", (0.5, 0.5, 0.5))
    T.add_object(bpy.ops.mesh.primitive_plane_add, floor, size=20, location=(0, 0, 0))

    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.3)
    gold, _ = T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.25)
    glass, _ = T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0, ior=1.45)
    frosted, _ = T.principled_material("frosted", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.4, ior=1.45)
    textured, p = T.principled_material("textured", roughness=0.5)
    image = bpy.data.images.new("grid", 512, 512)
    image.generated_type = "COLOR_GRID"
    tex = textured.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    textured.node_tree.links.new(tex.outputs["Color"], p.inputs["Base Color"])

    for i, mat in enumerate((red, gold, glass, frosted, textured)):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=96, ring_count=48,
                     radius=0.45, location=(-2.2 + 1.1 * i, 0, 0.45))
    T.add_light(scene, "AREA", (0, -1.0, 4.0), 600.0, size=2.0, visible_camera=False)
    cam = T.add_camera(scene, (0, -6.5, 1.6), (0, 0, 0), lens=50)
    look_at(cam, (0, 0, 0.45))
    return scene


# --- Cornell box lit by an emissive mesh ---------------------------------------------------

def build_emissive():
    scene = T.empty_scene(256)
    white = T.diffuse_material("white", (0.73, 0.73, 0.73))
    red = T.diffuse_material("red", (0.63, 0.065, 0.05))
    green = T.diffuse_material("green", (0.14, 0.45, 0.091))
    r90 = math.radians(90)
    for mat, loc, rot in ((white, (0, 0, 0), (0, 0, 0)), (white, (0, 0, 2), (0, 0, 0)),
                          (white, (0, 1, 1), (r90, 0, 0)), (red, (-1, 0, 1), (0, r90, 0)),
                          (green, (1, 0, 1), (0, r90, 0))):
        T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=2.0, location=loc, rotation=rot)
    box = T.add_object(bpy.ops.mesh.primitive_cube_add, white, size=2.0, location=(0.35, -0.3, 0.3),
                       rotation=(0, 0, math.radians(17)))
    box.scale = (0.3, 0.3, 0.3)
    box = T.add_object(bpy.ops.mesh.primitive_cube_add, white, size=2.0, location=(-0.35, 0.3, 0.6),
                       rotation=(0, 0, math.radians(-17)))
    box.scale = (0.3, 0.3, 0.6)
    lamp = T.emission_material("lamp", (1.0, 0.9, 0.7), 25.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, lamp, size=0.5, location=(0, 0, LAMP_Z))
    T.add_camera(scene, (0, -3.6, 1), (r90, 0, 0), lens=36.0 / (2.0 * math.tan(math.radians(20))))
    return scene


if "furnace" in TESTS:
    furnace()
if "veach" in TESTS:
    report_compare("veach", T.compare_with_cycles("veach", build_veach, OUT, 1024))
if "materials" in TESTS:
    report_compare("materials", T.compare_with_cycles("materials", build_materials, OUT, 2048))
if "emissive" in TESTS:
    report_compare("emissive", T.compare_with_cycles("emissive", build_emissive, OUT, 4096))

print("\n=== Milestone 3 summary ===")
for line in summary:
    print(line)
print(f"images: {OUT}")
