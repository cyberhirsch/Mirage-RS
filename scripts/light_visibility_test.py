"""Light objects' ray visibility (Object > Visibility > Ray Visibility: Diffuse, Glossy,
Transmission) against Cycles (T-48: the shed's area lights have Transmission off;
tlx_testing.compare_with_cycles, two-seed criterion). An area light and a point light
over a grey floor with a glossy ball, a glass ball and a translucent panel:

    all            every ray type on
    diffuse        Diffuse off
    glossy         Glossy off
    transmission   Transmission off (the shed's lights)
    glossy_trans   Glossy and Transmission off (glass left out too)

    blender -b --factory-startup --python scripts/light_visibility_test.py -- [samples] [case...]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 256
CASES = argv[1:] or ["all", "diffuse", "glossy", "transmission", "glossy_trans"]
OUT = os.path.join(T.ROOT, "build", "light_visibility")

OFF = {"all": (), "diffuse": ("visible_diffuse",), "glossy": ("visible_glossy",),
       "transmission": ("visible_transmission",), "glossy_trans": ("visible_glossy", "visible_transmission")}


def build(off):
    def make():
        scene = T.empty_scene(160, 120)
        T.set_world(scene, (1.0, 1.0, 1.0), 0.05)
        grey = T.diffuse_material("grey", (0.6, 0.6, 0.6))
        T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=12.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=12.0, location=(0.0, 3.0, 3.0),
                     rotation=(1.5708, 0.0, 0.0))
        glossy, _ = T.principled_material("glossy", base_color=(0.8, 0.5, 0.3), metallic=1.0, roughness=0.25)
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, glossy, smooth=True, radius=0.6, location=(-1.4, 0.5, 0.6))
        glass, _ = T.principled_material("glass", transmission_weight=1.0, roughness=0.1, ior=1.45)
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, glass, smooth=True, radius=0.6, location=(0.2, 0.0, 0.6))
        leaf = bpy.data.materials.new("leaf")
        T._replace_surface(leaf, "ShaderNodeBsdfTranslucent").inputs["Color"].default_value = (0.3, 0.7, 0.2, 1.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, leaf, size=1.4, location=(1.7, 0.3, 1.0),
                     rotation=(0.0, 1.2, 0.3))
        area = T.add_light(scene, "AREA", (0.0, -0.5, 3.0), 200.0, rotation=(0.3, 0.0, 0.0),
                           visible_camera=False, shape="RECTANGLE", size=2.0, size_y=1.0)
        point = T.add_light(scene, "POINT", (2.5, -1.5, 2.0), 150.0, shadow_soft_size=0.3)
        for o in (area, point):
            for attr in off:
                setattr(o, attr, False)
        T.add_camera(scene, (0.0, -6.0, 2.2), (math.radians(78), 0.0, 0.0), lens=30)
        return scene
    return make


if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for case in CASES:
        m = T.compare_with_cycles(case, build(OFF[case]), OUT, SAMPLES, bounces=8)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.25 * m["expected"] + 0.0002)
        ok_all = ok_all and ok
        print(f"LIGHTVIS {case}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
