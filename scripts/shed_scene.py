"""The shed (blenser's the_shed.blend) for rt_parity.py: the open file's scene at a quarter of
its resolution, lights picked as its Cycles settings say (Light Tree off). Run with the .blend
open; it is never saved.

    blender -b G:/Code/Blender/blenser/scenes/the_shed.blend --python scripts/rt_parity.py -- shed_scene
"""

import bpy

import tlx_testing as T

SETTINGS = dict(light_selection="DISTRIBUTION")


def build():
    T.register_addon()
    scene = bpy.context.scene
    scene.render.resolution_percentage = 25
    return scene
