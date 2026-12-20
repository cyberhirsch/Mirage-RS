"""Milestone 7: OSL camera shaders in final renders, against Cycles with OSL on.
Blender's three template cameras (basic, advanced with distortion, swirl noise and
depth of field, cubemap) render the same scene in both engines.

    blender -b --factory-startup --python scripts/milestone7_tests.py -- out_dir [test ...]
"""

import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "milestone7"))
TESTS = args[1:] or ["basic", "advanced", "cubemap", "perspective"]
SAMPLES = 256
TEMPLATES = os.path.join(bpy.utils.system_resource("SCRIPTS"), "templates_osl")
data = {}
lines = []


def report(line):
    print(line)
    lines.append(line)


def build(template, res=(320, 200), params=None, dof=None):
    def make():
        scene = T.empty_scene(*res)
        T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.6)
        T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=40)
        colours = ((0.8, 0.2, 0.1), (0.1, 0.6, 0.2), (0.2, 0.3, 0.8), (0.8, 0.7, 0.1))
        for i, c in enumerate(colours):
            T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material(f"ball{i}", c), smooth=True,
                         radius=0.6, location=(-2.4 + 1.6 * i, 1.5 * i - 1.0, 0.6))
        metal, _ = T.principled_material("metal", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.15)
        T.add_object(bpy.ops.mesh.primitive_cube_add, metal, size=1.0, location=(0.8, -2.5, 0.5))
        cam = T.add_camera(scene, (0, -7.0, 1.4), (1.45, 0, 0.0), lens=35)
        cam.data.sensor_width = 36.0
        if dof:
            cam.data.dof.use_dof = True
            cam.data.dof.focus_distance = dof[0]
            cam.data.dof.aperture_fstop = dof[1]
        if template:
            text = bpy.data.texts.load(os.path.join(TEMPLATES, template))
            cam.data.type = "CUSTOM"
            cam.data.custom_mode = "INTERNAL"
            cam.data.custom_shader = text
            import cycles.osl
            cycles.osl.update_custom_camera_shader(cam.data, lambda kind, msg: None)
            for name, value in (params or {}).items():
                cam.data.cycles_custom[name] = value
        scene.cycles.shading_system = True  # OSL, needed by Cycles for camera shaders
        return scene
    return make


CASES = {
    "basic": dict(template="basic_camera.osl"),
    "advanced": dict(template="advanced_camera.osl", dof=(7.0, 1.4),
                     params={"do_distortion": 1, "do_swirl": 1, "do_dof": 1, "distortion_k1": -0.2,
                             "swirl_scale": 40.0, "swirl_amplitude": 0.01}),
    "cubemap": dict(template="cubemap_camera.osl", res=(320, 240)),
    # The same scene through Blender's own perspective camera: Mirage's normal path.
    "perspective": dict(template=None),
}


def run(name):
    case = CASES[name]
    t0 = time.perf_counter()
    m = T.compare_with_cycles(name, build(**case), OUT, SAMPLES)
    seconds = time.perf_counter() - t0
    ratio = m["ratio"]
    ok = bool(np.all(np.abs(ratio - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    report(f"{name:12s} ratio {ratio[0]:.4f} {ratio[1]:.4f} {ratio[2]:.4f} | error {m['error'] * 100:.3f} % "
           f"vs expected {m['expected'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, Mirage "
           f"{m['t_mirage']:.1f} s | {'PASS' if ok else 'FAIL'}")
    data[name] = {k: (v.tolist() if isinstance(v, np.ndarray) and v.size < 8 else v)
                  for k, v in m.items() if k not in ("mirage", "cycles")}
    data[name]["pass"] = ok
    data[name]["seconds_total"] = seconds


T.register_addon()
for test in TESTS:
    run(test)
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(data, f, indent=1, default=float)
