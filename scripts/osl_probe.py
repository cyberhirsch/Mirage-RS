"""Probe what Cycles hands an OSL camera shader: raster position, cam: attributes,
lens samples. A camera shader writes the values into its throughput, the world is a
constant white emitter, so each pixel reads them back.

    blender -b --factory-startup --python scripts/osl_probe.py -- out_dir
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

OUT = os.path.abspath(T.script_args()[0])
os.makedirs(OUT, exist_ok=True)

PROBES = {
    "raster": "color(camera_shader_raster_position())",
    "sensor": "color(sensor)",
    "resolution": "color(res)",
    "aperture_size": "color(asize, aratio, fdist)",
    "aperture_position": "color(apos) + color(0.5, 0.5, 0.0)",
    "random": "color(camera_shader_random_sample())",
}
SRC = """shader camera(output point position = 0.0, output vector direction = 0.0,
                     output color throughput = 1.0)
{{
  vector sensor = 0; vector res = 0; float asize = 0; float aratio = 0; float fdist = 0;
  point apos = 0;
  getattribute("cam:sensor_size", sensor);
  getattribute("cam:image_resolution", res);
  getattribute("cam:aperture_size", asize);
  getattribute("cam:aperture_aspect_ratio", aratio);
  getattribute("cam:focal_distance", fdist);
  getattribute("cam:aperture_position", apos);
  direction = vector(0, 0, 1);
  throughput = {expr};
}}
"""

scene = T.empty_scene(64, 48)
T.set_world(scene, (1.0, 1.0, 1.0), 1.0)
cam = T.add_camera(scene, (0, 0, 0), (0, 0, 0), lens=50)
cam.data.type = "CUSTOM"
cam.data.sensor_width = 36.0
cam.data.dof.use_dof = True
cam.data.dof.focus_distance = 7.0
cam.data.dof.aperture_fstop = 2.0
T.setup_cycles(scene, 1)
scene.cycles.shading_system = True  # OSL
scene.cycles.device = "CPU"
scene.cycles.use_denoising = False
scene.cycles.pixel_filter_type = "BOX"
scene.cycles.filter_width = 0.01  # sample at pixel centres
scene.view_settings.view_transform = "Standard"

for name, expr in PROBES.items():
    text = bpy.data.texts.new(name + ".osl")
    text.write(SRC.format(expr=expr))
    cam.data.custom_mode = "INTERNAL"
    cam.data.custom_shader = text
    img, _ = T.render(scene, os.path.join(OUT, name + ".exr"))
    h, w = img.shape[:2]
    print(f"PROBE {name}: bottom-left {img[0, 0]}, top-left {img[-1, 0]}, "
          f"bottom-right {img[0, -1]}, centre {img[h // 2, w // 2]}, mean {img.reshape(-1, 3).mean(0)}, "
          f"min {img.reshape(-1, 3).min(0)}, max {img.reshape(-1, 3).max(0)}")
