"""Compiles Blender's three template camera shaders with Blender's OSL compiler and then
to OptiX PTX with tlx_osl_camera; prints sizes, timings and the PTX's external calls.

    blender -b --factory-startup --python scripts/osl_camera_compile_check.py
"""
import os
import re
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402,F401  (puts the add-on on sys.path)
from mirage import osl_camera  # noqa: E402

templates = os.path.join(bpy.utils.system_resource("SCRIPTS"), "templates_osl")
for name in ("basic_camera.osl", "advanced_camera.osl", "cubemap_camera.osl"):
    cam = bpy.data.cameras.new(name)
    cam.type = "CUSTOM"
    cam.custom_mode = "INTERNAL"
    cam.custom_shader = bpy.data.texts.load(os.path.join(templates, name))
    if name.startswith("advanced"):
        import cycles.osl
        cycles.osl.update_custom_camera_shader(cam, lambda kind, msg: None)
        for p in ("do_distortion", "do_swirl", "do_dof"):
            cam.cycles_custom[p] = 1
    t0 = time.perf_counter()
    try:
        ptx, entry, shadeops, _ = osl_camera.compile_camera(cam)
    except RuntimeError as e:
        print(f"CHECK {name}: FAILED {e}")
        continue
    externs = sorted(set(re.findall(r"\.extern \.func[^\n]*?(\w+)\s*\(", ptx)))
    print(f"CHECK {name}: {len(ptx):,} bytes PTX, entry {entry}, shadeops {len(shadeops):,} bytes, "
          f"{time.perf_counter() - t0:.2f} s; external calls: {externs}")
