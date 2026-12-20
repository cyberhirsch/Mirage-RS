"""Milestone 11b: motion blur against Cycles (two-seed criterion). slide, slide_turn: the
camera slides and turns during the shutter (Center, 0.5 and 1.0 frames), the objects stand
still. objects, objects_half: the camera stands still, one cube slides, one spins (90
degrees about Z, tilting), one grows and rises.

    blender -b --factory-startup --python scripts/motion_blur_test.py -- [samples] [out_dir] [case ...]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "motion_blur"))
ONLY = argv[2:]


def linear(obj):
    action = obj.animation_data.action
    curves = action.layers[0].strips[0].channelbags[0].fcurves if hasattr(action, "layers") else action.fcurves
    for fc in curves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"


def objects_build(shutter):
    """The camera stands still; the cubes slide, spin (about Z and tilted) and grow."""
    def build():
        scene = T.empty_scene(400, 240)
        T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=30,
                     location=(0, 0, -0.6))
        cubes = [T.add_object(bpy.ops.mesh.primitive_cube_add, T.diffuse_material(f"c{i}", c), size=0.8,
                              location=(-1.5 + 1.5 * i, 0, 0))
                 for i, c in enumerate(((0.8, 0.2, 0.1), (0.1, 0.6, 0.2), (0.2, 0.3, 0.8)))]
        T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(30)))
        T.add_camera(scene, (0, -7, 0.8), (math.radians(84), 0, 0), lens=45)
        scene.frame_start, scene.frame_end = 1, 10
        slide, spin, grow = cubes
        for f, s in ((1, -1.0), (10, 1.0)):
            slide.location.x = -1.5 + 0.6 * s
            slide.keyframe_insert("location", frame=f)
            spin.rotation_euler = (math.radians(20 * s), 0.0, math.radians(90 * s))
            spin.keyframe_insert("rotation_euler", frame=f)
            grow.scale = (1.0 + 0.3 * s,) * 3
            grow.location.z = 0.3 * s
            grow.keyframe_insert("scale", frame=f)
            grow.keyframe_insert("location", frame=f)
        for c in cubes:
            linear(c)
        scene.frame_set(5)
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = shutter
        scene.render.motion_blur_position = "CENTER"
        return scene
    return build


def make_build(shutter, turn):
    def build():
        scene = T.empty_scene(400, 240)
        T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=30,
                     location=(0, 0, -0.6))
        for i, c in enumerate(((0.8, 0.2, 0.1), (0.1, 0.6, 0.2), (0.2, 0.3, 0.8))):
            T.add_object(bpy.ops.mesh.primitive_cube_add, T.diffuse_material(f"c{i}", c), size=0.8,
                         location=(-1.5 + 1.5 * i, 0, 0))
        T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(30)))
        cam = T.add_camera(scene, (0, -7, 0.8), (math.radians(84), 0, 0), lens=45)
        scene.frame_start, scene.frame_end = 1, 10
        for f, x, rz in ((1, -1.0, -turn), (10, 1.0, turn)):
            cam.location.x = x
            cam.rotation_euler.z = math.radians(rz)
            cam.keyframe_insert("location", frame=f)
            cam.keyframe_insert("rotation_euler", frame=f)
        linear(cam)
        scene.frame_set(5)
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = shutter
        scene.render.motion_blur_position = "CENTER"
        return scene
    return build


if __name__ == "__main__":
    ok = True
    for name, build in (("slide", make_build(1.0, 0.0)), ("slide_turn", make_build(0.5, 4.0)),
                        ("objects", objects_build(1.0)), ("objects_half", objects_build(0.5))):
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles("mblur_" + name, build, OUT, SAMPLES)
        passed = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok = ok and passed
        print(f"MBLUR {name:12s} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error "
              f"{m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} % | {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
