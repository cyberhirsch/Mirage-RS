"""Smoke render inside Blender: registers the add-on from this repo, builds a
small scene with instancing, and renders it with Mirage.

    blender -b --factory-startup --python scripts/blender_render_test.py -- [out.png]
"""

import os
import sys

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "addon"))
import mirage  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out_path = os.path.abspath(argv[0] if argv else os.path.join(ROOT, "build", "default_scene.png"))

mirage.register()
scene = bpy.context.scene

# Factory scene: cube at the origin, camera, light. Add a smooth monkey and
# a row of linked duplicates that share one mesh (one GAS, several IAS entries).
bpy.ops.mesh.primitive_monkey_add(location=(0, -2.5, 1))
monkey = bpy.context.active_object
monkey.modifiers.new("Subsurf", "SUBSURF").levels = 2
bpy.ops.object.shade_smooth()

bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(2.5, 0, 0))
sphere = bpy.context.active_object
bpy.ops.object.shade_smooth()
for i in range(1, 5):
    dup = sphere.copy()  # shares sphere.data
    dup.location = (2.5, 1.2 * i, 0)
    scene.collection.objects.link(dup)

scene.render.engine = "MIRAGE"
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.render.resolution_percentage = 100
scene.mirage.samples = 16
scene.view_settings.view_transform = "Standard"
scene.render.filepath = out_path
scene.render.image_settings.file_format = "PNG"

bpy.ops.render.render(write_still=True)
print(f"Mirage test render written to {out_path}" if os.path.exists(out_path)
      else "Mirage test render FAILED: no output file")
