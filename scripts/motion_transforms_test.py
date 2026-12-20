"""Milestone 11b, object motion blur, export side (CPU only, no render): export.instance_motion
reads each moving geometry instance's matrix at shutter open and close.

Scene: a cube keyframed along X (linear), a static sphere, a child of the cube, and a
collection instance carried by a rotating empty. Checked: shutter times for Start, Center
and End; moving instances found with the right matrices; static ones left out; the frame
put back; motion blur off gives {}.

    blender -b --factory-startup --python scripts/motion_transforms_test.py
"""

import math
import os
import sys

import bpy
from bpy_extras import anim_utils
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import export  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


scene = T.empty_scene(64, 64)
bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0))
cube = bpy.context.object
cube.keyframe_insert("location", frame=1)
cube.location = (10, 0, 0)
cube.keyframe_insert("location", frame=11)
bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 5, 0))
sphere = bpy.context.object
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0, 0, 2))
child = bpy.context.object
child.parent = cube
coll = bpy.data.collections.new("inst")
bpy.ops.mesh.primitive_cone_add(location=(1, 0, 0))
cone = bpy.context.object
for c in cone.users_collection:
    c.objects.unlink(cone)
coll.objects.link(cone)
spinner = bpy.data.objects.new("spinner", None)
scene.collection.objects.link(spinner)
spinner.instance_type = "COLLECTION"
spinner.instance_collection = coll
spinner.keyframe_insert("rotation_euler", frame=1)
spinner.rotation_euler = (0, 0, math.radians(100))
spinner.keyframe_insert("rotation_euler", frame=11)

for obj in (cube, spinner):  # linear motion, so the expected poses are exact
    ad = obj.animation_data
    bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)
    for fc in bag.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"

scene.frame_set(5)
r = scene.render
r.use_motion_blur = True
r.motion_blur_shutter = 0.5
for pos, expect in (("START", (5.0, 5.5)), ("CENTER", (4.75, 5.25)), ("END", (4.5, 5.0))):
    r.motion_blur_position = pos
    t = export.shutter_times(scene)
    check(f"shutter {pos}", t is not None and abs(t[0] - expect[0]) < 1e-6 and abs(t[1] - expect[1]) < 1e-6, t)
r.motion_blur_position = "CENTER"


def frame_set(frame, subframe):
    scene.frame_set(frame, subframe=subframe)


dg = bpy.context.evaluated_depsgraph_get()
motion = export.instance_motion(scene, dg, frame_set)
names = sorted(k[0] for k in motion)
check("moving instances found", names == sorted(["Cube", "Cube.001", "Cone"]), names)
check("frame put back", scene.frame_current == 5 and abs(scene.frame_subframe) < 1e-6,
      (scene.frame_current, scene.frame_subframe))


def mat(m16):
    return Matrix([m16[0:4], m16[4:8], m16[8:12], m16[12:16]])


# The cube moves 1 unit per frame along X: x = frame - 1 at 4.75 and 5.25.
open_, close = next(v for k, v in motion.items() if k[0] == "Cube")
check("cube at shutter open", abs(mat(open_).translation.x - 3.75) < 1e-4, mat(open_).translation)
check("cube at shutter close", abs(mat(close).translation.x - 4.25) < 1e-4, mat(close).translation)
o, c = next(v for k, v in motion.items() if k[0] == "Cube.001")
check("child follows its parent", abs(mat(c).translation.x - mat(o).translation.x - 0.5) < 1e-4)
o, c = next(v for k, v in motion.items() if k[0] == "Cone")
turn = math.degrees(math.atan2(mat(c).translation.y, mat(c).translation.x)
                    - math.atan2(mat(o).translation.y, mat(o).translation.x))
check("collection instance turns 5 degrees", abs(turn - 5.0) < 1e-3, f"{turn:.4f}")
check("instance key carries the instancer path", any(k[0] == "Cone" and k[3] and k[2] for k in motion))
r.use_motion_blur = False
check("motion blur off", export.instance_motion(scene, dg, frame_set) == {})
print("PASS" if all(results) else "FAIL")
