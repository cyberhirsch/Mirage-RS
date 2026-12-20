"""T-48 reduction: one area light as the shed has them (square, size 1, Spread 100 degrees,
Normalize on, non-uniformly scaled object, an Emission node tree with Strength 1, invisible
to the camera) in a closed grey room, against Cycles (tlx_testing.compare_with_cycles, two-seed
criterion). Cases vary one property at a time.

    blender -b --factory-startup --python scripts/area_light_shed_test.py -- [samples] [case ...]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 512
OUT = os.path.join(T.ROOT, "build", "area_light_shed")


def build(spread=math.radians(100.0), scale=(2.0, 7.6, 1.0), nodes=True, tilt=-0.2, location=(0.0, 0.0, 2.7),
          sheets=()):
    """sheets: heights of horizontal sheets of a 0.5 grey Transparent BSDF across the room (the
    shed's roof plastic is transparent to shadow rays)."""
    def make():
        scene = T.empty_scene(320, 240)
        T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
        grey = T.diffuse_material("grey", (0.5, 0.5, 0.5))
        T.add_object(bpy.ops.mesh.primitive_cube_add, grey, size=1.0, location=(0, 0, 1.5), scale=(6.0, 10.0, 3.0))
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.flip_normals()  # seen from inside
        bpy.ops.object.mode_set(mode="OBJECT")
        T.add_object(bpy.ops.mesh.primitive_cube_add, grey, size=0.8, location=(0.8, 1.0, 0.4))
        if sheets:
            clear = bpy.data.materials.new("clear")
            T._replace_surface(clear, "ShaderNodeBsdfTransparent").inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
            for z in sheets:
                T.add_object(bpy.ops.mesh.primitive_plane_add, clear, location=(0.0, 0.0, z), scale=(3.0, 5.0, 1.0))
        light = T.add_light(scene, "AREA", location, 117.8, rotation=(0.0, tilt, 0.0),
                            visible_camera=False, shape="SQUARE", size=1.0, spread=spread)
        light.data.color = (1.0, 0.864, 0.725)
        light.scale = scale
        if nodes:
            light.data.use_nodes = True
        T.add_camera(scene, (0, -4.6, 1.4), (math.radians(85), 0, 0), lens=18)
        return scene
    return make


def shed_settings(**only):
    """The shed's Cycles integrator settings (all, or only the ones named)."""
    values = {"use_light_tree": False, "sample_clamp_indirect": 5.0, "diffuse_bounces": 4,
              "light_sampling_threshold": 0.01}
    pick = {k: v for k, v in values.items() if not only or k in only}

    def configure(scene):
        for k, v in pick.items():
            setattr(scene.cycles, k, v)
    return configure


CASES = (
    ("shed_like", build(), None),
    ("spread_180", build(spread=math.pi), None),
    ("unscaled", build(scale=(1.0, 1.0, 1.0)), None),
    ("no_nodes", build(nodes=False), None),
    ("shed_settings", build(), shed_settings()),
    ("light_tree_off", build(), shed_settings(use_light_tree=1)),
    ("clamp_indirect_5", build(), shed_settings(sample_clamp_indirect=1)),
    ("diffuse_4", build(), shed_settings(diffuse_bounces=1)),
    ("threshold", build(), shed_settings(light_sampling_threshold=1)),
    ("ceiling_5cm", build(location=(0.0, 0.0, 2.95)), shed_settings()),
    ("wall_10cm", build(tilt=-1.563, scale=(1.6, 7.6, 1.0), location=(2.9, 0.0, 1.7)), shed_settings()),
    ("wall_10cm_noclamp", build(tilt=-1.563, scale=(1.6, 7.6, 1.0), location=(2.9, 0.0, 1.7)),
     shed_settings(use_light_tree=1, diffuse_bounces=1)),
    ("under_sheet", build(sheets=(2.3,)), None),
    ("under_sheet_shed", build(sheets=(2.3,)), shed_settings()),
    ("under_two_sheets", build(sheets=(2.3, 2.2)), shed_settings()),
    ("under_sheet_spread_180", build(sheets=(2.3,), spread=math.pi), None),
    ("under_sheet_unscaled", build(sheets=(2.3,), scale=(1.0, 1.0, 1.0)), None),
)

if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    only = argv[1:]
    for name, make, configure in CASES:
        if only and name not in only:
            continue
        m = T.compare_with_cycles(name, make, OUT, SAMPLES, configure=configure)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok_all = ok_all and ok
        print(f"AREA {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
