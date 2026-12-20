"""An object with a Data Transfer modifier exports and renders: enum flag properties read as a
set, which cannot be part of the geometry cache's key. Without the GPU part: nogpu.

    blender -b --factory-startup --python scripts/modifier_signature_test.py -- [nogpu]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import export  # noqa: E402

scene = bpy.context.scene
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
T.set_world(scene, (0.5, 0.5, 0.5), 1.0)
T.add_object(bpy.ops.mesh.primitive_cube_add, T.diffuse_material("grey", (0.5, 0.5, 0.5)))
cube = bpy.context.active_object
mod = cube.modifiers.new("transfer", "DATA_TRANSFER")
mod.data_types_edges = {"SHARP_EDGE"}
T.add_camera(scene, (0, -6, 0), (1.5708, 0, 0), lens=35)

sig = export._modifier_signature(cube)
hash(sig)
print("MODSIG signature hashes,", len(sig), "values", flush=True)
if "nogpu" in T.script_args():
    print("MODSIG PASS (no render)", flush=True)
else:
    T.setup_mirage(scene, 4)
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.resolution_x = scene.render.resolution_y = 64
    img, _ = T.render(scene, os.path.join(T.ROOT, "build", "modifier_signature", "out.exr"))
    print("MODSIG", "PASS" if float(np.mean(img)) > 0.01 else "FAIL", "mean", float(np.mean(img)), flush=True)
