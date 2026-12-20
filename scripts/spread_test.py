"""Area light Spread against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles: a scaled, tilted rectangular light with a 70 degree
spread over a floor and a box.

    blender -b --factory-startup --python scripts/spread_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "spread"))


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    grey = T.diffuse_material("grey", (0.6, 0.6, 0.6))
    bpy.ops.mesh.primitive_plane_add(size=8.0)
    bpy.context.active_object.data.materials.append(grey)
    bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.8, 0.3, 0.4))
    bpy.context.active_object.data.materials.append(grey)
    light = bpy.data.objects.new("area", bpy.data.lights.new("area", "AREA"))
    light.data.shape = "RECTANGLE"
    light.data.size, light.data.size_y = 1.0, 0.5
    light.data.energy = 150.0
    light.data.spread = math.radians(70.0)
    light.location = (-0.5, 0.0, 2.0)
    light.rotation_euler = (0.0, math.radians(20.0), 0.0)
    light.scale = (1.5, 1.0, 1.0)
    scene.collection.objects.link(light)
    T.set_world(scene, (0.05, 0.05, 0.05), 1.0)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.location = (0.0, -5.0, 3.0)
    cam.rotation_euler = (math.radians(55), 0.0, 0.0)
    scene.collection.objects.link(cam)
    scene.camera = cam
    r = scene.render
    r.resolution_x = r.resolution_y = 192
    r.resolution_percentage = 100
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    return scene


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    T.register_addon()
    m = T.compare_with_cycles("spread", build_scene, OUT, SAMPLES, bounces=12, block=8)
    ratio = m["ratio"]
    ok = bool(np.all(np.abs(np.asarray(ratio) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("\n=== Area light Spread: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {ratio[0]:.4f} {ratio[1]:.4f} {ratio[2]:.4f}")
    print(f"block error Mirage vs Cycles: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    print(f"noise floors (seed vs seed): Cycles {m['floor'] * 100:.3f} %, Mirage {m['tlx_floor'] * 100:.3f} %")
    print("PASS" if ok else "FAIL")
