"""Milestone 11b: light shafts. A thin scattering fog box (Volume Scatter, density 0.15)
holds a floor, a sphere casting a shadow shaft and a light; the camera looks in from
outside. Equiangular sampling toward point, spot and area lights, combined with distance
sampling by MIS, as Cycles' Material > Settings > Volume > Sampling:

- spot: a narrow spot light above the sphere (just out of frame), Multiple Importance (the default);
- point: a 0.3 m point light beside the sphere, Multiple Importance (camera rays pass through
  it: fog inside the light counts its next-event share only, as Cycles);
- area: a small area light pointing down, Multiple Importance;
- spot_distance, spot_equiangular: the spot scene with the other two sampling modes,
  reported only (single-strategy estimators; their noise, in Mirage's distance mode above
  Cycles', which forces a direct scatter point inside the lit cone, decides the ratio).

Each case against Cycles in the same mode (two-seed criterion). Mirage's own seed-to-seed
block error is printed as its noise, so the modes compare at equal samples.

    blender -b --factory-startup --python scripts/light_shaft_test.py -- [samples] [out_dir] [case ...]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args() if __name__ == "__main__" else []  # rt_parity.py imports build
SAMPLES = int(argv[0]) if len(argv) > 0 else 128
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "light_shaft"))
ONLY = argv[2:]


def fog_scene(light, sampling="MULTIPLE_IMPORTANCE"):
    def built():
        scene = T.empty_scene(320, 240)
        T.set_world(scene, (0.0, 0.0, 0.0), 1.0)
        T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)),
                     size=5.5, location=(0, 0, -1))
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.7, 0.7, 0.7)),
                     smooth=True, radius=0.35, location=(0.0, 0.0, 0.2))
        mat = bpy.data.materials.new("fog")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        sc = nt.nodes.new("ShaderNodeVolumeScatter")
        sc.inputs["Density"].default_value = 0.15
        sc.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1)
        nt.links.new(sc.outputs[0], out.inputs["Volume"])
        mat.cycles.volume_sampling = sampling
        T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=6.0, location=(0, 0, 1.9))
        if light == "spot":
            T.add_light(scene, "SPOT", (0.2, 0.3, 3.2), 400.0, spot_size=math.radians(35), spot_blend=0.1,
                        shadow_soft_size=0.15)
        elif light == "point":
            T.add_light(scene, "POINT", (0.9, 0.4, 0.5), 60.0, shadow_soft_size=0.3)
        else:
            T.add_light(scene, "AREA", (0.3, 0.2, 2.0), 150.0, size=0.3)
        T.add_camera(scene, (0, -7.5, 1.3), (math.radians(82), 0, 0), lens=35)
        return scene
    return built


CASES = (
    ("spot", fog_scene("spot")),
    ("point", fog_scene("point")),
    ("area", fog_scene("area")),
    ("spot_distance", fog_scene("spot", "DISTANCE")),
    ("spot_equiangular", fog_scene("spot", "EQUIANGULAR")),
)
REPORT_ONLY = {"spot_distance", "spot_equiangular"}
build = fog_scene("spot")  # rt_parity.py


def configure(scene):
    scene.cycles.volume_bounces = 2


if __name__ == "__main__":
    T.register_addon()
    ok = True
    for name, built in CASES:
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles(name, built, OUT, SAMPLES, configure=configure)
        passed = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok = ok and (passed or name in REPORT_ONLY)
        print(f"SHAFT {name:17s} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error "
              f"{m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} % | noise Mirage "
              f"{m['tlx_floor'] * 100:.3f} %, Cycles {m['floor'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, "
              f"Mirage {m['t_mirage']:.1f} s | {'PASS' if passed else 'FAIL'}{' (report only)' if name in REPORT_ONLY else ''}",
              flush=True)
    print("PASS" if ok else "FAIL")
