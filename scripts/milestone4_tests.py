"""Milestone 4 checks: environment maps (importance sampling, Mapping rotation, mixing
with lights) against Cycles, instancing, and the cross-render mesh cache.

    blender -b --factory-startup --python scripts/milestone4_tests.py -- [out_dir] [tests...]

tests: furnace env_diffuse env_materials env_lights instancing multi_material cache (default: all)
"""

import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from mirage import engine, export  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "milestone4"))
TESTS = args[1:] or ["furnace", "env_diffuse", "env_materials", "env_lights", "instancing", "multi_material",
                     "cache"]
summary = []


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def verdict(m, tolerance=1.25):
    ok = m["error"] <= tolerance * m["expected"] + 2e-4 and np.all(np.abs(m["ratio"] - 1.0) < 0.01)
    return "PASS" if ok else "FAIL"


def report(line):
    summary.append(line)
    print(line)


def report_compare(name, m):
    r = m["ratio"]
    report(f"{name:13s} ratio {r[0]:.4f} {r[1]:.4f} {r[2]:.4f} | error {m['error'] * 100:.3f} % "
           f"vs expected {m['expected'] * 100:.3f} % | noise Cycles {m['floor'] * 100:.3f} %, "
           f"Mirage {m['tlx_floor'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, "
           f"Mirage {m['t_mirage']:.1f} s | {verdict(m)}")


def export_stats(scene):
    """Runs the exporter directly and returns its stats line."""
    session = engine.get_session()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    stats, warnings, _ = export.export_scene(session, depsgraph)
    for w in warnings:
        print("warning:", w)
    return stats


# --- Furnace: uniform environment map, white diffuse sphere ------------------------------

def furnace():
    scene = T.empty_scene(96)
    image = bpy.data.images.new("uniform", 64, 32, alpha=True, float_buffer=True)
    image.pixels.foreach_set(np.ones(64 * 32 * 4, np.float32))
    T.set_world_environment(scene, image, 1.0)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("white", (1, 1, 1)),
                 smooth=True, segments=128, ring_count=64, radius=1.0)
    T.add_camera(scene, (0, -5, 0), (math.radians(90), 0, 0), ortho_scale=2.4)
    T.setup_mirage(scene, 1024, bounces=128)
    img, _ = T.render(scene, os.path.join(OUT, "furnace", "env_uniform.exr"))
    ys, xs = np.mgrid[0:96, 0:96]
    inside = np.hypot((xs + 0.5) / 96 * 2.4 - 1.2, (ys + 0.5) / 96 * 2.4 - 1.2) < 0.9
    mean = float(img.mean(axis=2)[inside].mean())
    worst = float(np.abs(T.blocks(img, 8).mean(axis=2) - 1.0).max())
    report(f"furnace env   mean {mean:.4f} | worst 8x8 block {worst * 100:.2f} % | "
           + ("PASS" if abs(mean - 1.0) < 0.01 and worst < 0.03 else "FAIL"))


# --- Environment scenes -------------------------------------------------------------------

def _stage(scene):
    floor = T.diffuse_material("floor", (0.5, 0.5, 0.5))
    T.add_object(bpy.ops.mesh.primitive_plane_add, floor, size=12, location=(0, 0, 0))
    cam = T.add_camera(scene, (0, -7.0, 1.6), (0, 0, 0), lens=35)
    look_at(cam, (0, 0, 0.8))


def build_env_diffuse():
    scene = T.empty_scene(320, 200)
    T.set_world_environment(scene, T.synthetic_sky(), 1.0)
    _stage(scene)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("white", (0.8, 0.8, 0.8)),
                 smooth=True, segments=96, ring_count=48, radius=0.8, location=(0, 0, 0.8))
    return scene


def build_env_materials():
    scene = T.empty_scene(400, 200)
    # Rotation checks the Mapping convention: the sun and the red patch move.
    T.set_world_environment(scene, T.synthetic_sky(), 1.0, rotation=(0.25, 0.0, 1.1))
    _stage(scene)
    gold, _ = T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.2)
    chrome, _ = T.principled_material("chrome", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.05)
    glass, _ = T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0)
    red, _ = T.principled_material("red", base_color=(0.8, 0.1, 0.1), roughness=0.4)
    for i, mat in enumerate((gold, chrome, glass, red)):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, segments=96, ring_count=48,
                     radius=0.6, location=(-2.1 + 1.4 * i, 0, 0.6))
    return scene


def build_env_lights():
    scene = T.empty_scene(320, 200)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.5)
    _stage(scene)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("white", (0.8, 0.8, 0.8)),
                 smooth=True, segments=96, ring_count=48, radius=0.8, location=(0, 0, 0.8))
    T.add_light(scene, "AREA", (1.5, -1.5, 3.0), 400.0, size=1.0, visible_camera=False)
    return scene


# --- Instancing ------------------------------------------------------------------------------

def build_instancing():
    scene = T.empty_scene(320, 200)
    T.set_world(scene, (0.6, 0.7, 1.0), 0.5)
    _stage(scene)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(0.6, 0.2, 0.5), angle=math.radians(3))
    red, _ = T.principled_material("inst", base_color=(0.7, 0.3, 0.2), roughness=0.35)
    src = T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, red, smooth=True, subdivisions=3, radius=0.12)
    rng = np.random.default_rng(4)
    for i in range(899):
        obj = bpy.data.objects.new(f"inst{i}", src.data)  # linked duplicate: same mesh
        obj.location = (rng.uniform(-3, 3), rng.uniform(-2, 4), 0.12)
        obj.scale = (rng.uniform(0.5, 1.5),) * 3
        scene.collection.objects.link(obj)
    return scene


def instancing():
    m = T.compare_with_cycles("instancing", build_instancing, OUT, 512)
    report_compare("instancing", m)
    report(f"instancing    export: {export_stats(bpy.context.scene)}")


def build_multi_material():
    """One mesh, three material slots assigned per face."""
    scene = T.empty_scene(256, 160)
    T.set_world(scene, (0.8, 0.85, 1.0), 1.0)
    _stage(scene)
    mats = [T.diffuse_material("a", (0.8, 0.1, 0.1)), T.diffuse_material("b", (0.1, 0.7, 0.1)),
            T.principled_material("c", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.2)[0]]
    obj = T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mats[0], smooth=True, segments=32, ring_count=16,
                       radius=0.9, location=(0, 0, 0.9))
    for m in mats[1:]:
        obj.data.materials.append(m)
    for poly in obj.data.polygons:
        poly.material_index = (poly.index // 7) % 3
    return scene


# --- Cache: frame 2 after frame 1 must equal frame 2 from a fresh session --------------------------

def build_animated():
    scene = T.empty_scene(256, 160)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=300.0), 1.0)
    _stage(scene)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("static", (0.7, 0.7, 0.7)),
                 smooth=True, segments=512, ring_count=256, radius=0.8, location=(-1.5, 0.5, 0.8))
    mover = T.add_object(bpy.ops.mesh.primitive_cube_add, T.diffuse_material("mover", (0.2, 0.5, 0.8)),
                         size=0.8, location=(1.0, 0, 0.4))
    mover.keyframe_insert("location", frame=1)
    mover.location.x = 2.0
    mover.keyframe_insert("location", frame=2)
    blob = T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, T.diffuse_material("blob", (0.8, 0.6, 0.2)),
                        smooth=True, subdivisions=5, radius=0.5, location=(0.2, -0.8, 0.6))
    disp = blob.modifiers.new("wobble", "DISPLACE")
    disp.strength = 0.0
    disp.keyframe_insert("strength", frame=1)
    disp.strength = 0.3
    disp.keyframe_insert("strength", frame=2)
    T.setup_mirage(scene, 64)
    return scene


def cache():
    folder = os.path.join(OUT, "cache")
    engine.free_session()
    scene = build_animated()
    scene.frame_set(1)
    img1, t1 = T.render(scene, os.path.join(folder, "warm_frame1.exr"))
    scene.frame_set(2)
    stats_warm = export_stats(scene)  # what the cache keeps for frame 2
    scene.frame_set(1)
    T.render(scene, os.path.join(folder, "warm_frame1_again.exr"))
    scene.frame_set(2)
    t0 = time.perf_counter()
    warm, _ = T.render(scene, os.path.join(folder, "warm_frame2.exr"))
    t_warm = time.perf_counter() - t0
    engine.free_session()
    t0 = time.perf_counter()
    cold, _ = T.render(scene, os.path.join(folder, "cold_frame2.exr"))
    t_cold = time.perf_counter() - t0
    diff = float(np.abs(warm - cold).max())
    moved = float(np.abs(warm - img1).mean())
    report(f"cache         frame 2 warm vs fresh session: max diff {diff:.2e}; frame 1 vs 2 mean diff "
           f"{moved:.4f} | warm {t_warm:.2f} s, fresh {t_cold:.2f} s (fresh includes OptiX setup) | "
           + ("PASS" if diff < 1e-5 and moved > 1e-3 else "FAIL"))
    report(f"cache         export of frame 2 after frame 1: {stats_warm}")
    T.save_png([img1, warm, cold], os.path.join(folder, "frames.png"))


if "furnace" in TESTS:
    furnace()
if "env_diffuse" in TESTS:
    report_compare("env_diffuse", T.compare_with_cycles("env_diffuse", build_env_diffuse, OUT, 1024))
if "env_materials" in TESTS:
    report_compare("env_materials", T.compare_with_cycles("env_materials", build_env_materials, OUT, 1024))
if "env_lights" in TESTS:
    report_compare("env_lights", T.compare_with_cycles("env_lights", build_env_lights, OUT, 1024))
if "instancing" in TESTS:
    instancing()
if "multi_material" in TESTS:
    report_compare("multi_mat", T.compare_with_cycles("multi_material", build_multi_material, OUT, 512))
if "cache" in TESTS:
    cache()

print("\n=== Milestone 4 summary ===")
for line in summary:
    print(line)
print(f"images: {OUT}")
