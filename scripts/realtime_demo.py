"""Opens the milestone 8 viewport scene in Mirage RT, for trying it by hand.

    blender --factory-startup build/factory.blend --python scripts/realtime_demo.py

The settings are in the viewport header popover (Mirage RT button, top right)."""

import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "realtime_viewport_test.py")).read()
# Scene building and view setup only; the timed phases and the quit stay out.
exec(src.split("def stats():")[0], globals())

build()
window, area, region = view3d()
space = area.spaces.active
space.region_3d.view_perspective = "CAMERA"
with bpy.context.temp_override(window=window, area=area, region=region):
    bpy.ops.view3d.view_center_camera()
space.shading.type = "RENDERED"
bpy.context.scene.frame_end = 10000  # Space plays the Wave modifier for a deforming mesh
