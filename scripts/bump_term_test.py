"""T-47: the bump shadowing term of a Diffuse BSDF, Mirage against Cycles.

A white diffuse plane whose shading normal is tilted by a constant Normal Map (object
space), lit by a sun swept across the sky in the plane of the tilt, direct light only.
The ratio to the same plane without the tilt, divided by the Lambert ratio, is the term.
Cycles' measured term is Chiang, Li and Burley's (2019): a GGX masking with alpha^2 =
tan^2(tilt) / 8 against the smooth normal. Each angle must agree within 0.002.

    blender -b --factory-startup --python scripts/bump_term_test.py"""

import math
import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

OUT = os.path.join(tempfile.gettempdir(), "mirage_bump_term")
TOLERANCE = 0.002


def build(tilt, theta, tilted):
    scene = T.empty_scene(8)
    mat = bpy.data.materials.new("m")
    d = T._replace_surface(mat, "ShaderNodeBsdfDiffuse")
    d.inputs["Color"].default_value = (1, 1, 1, 1)
    if tilted:
        nm = mat.node_tree.nodes.new("ShaderNodeNormalMap")
        nm.space = "OBJECT"
        nm.inputs["Color"].default_value = (math.sin(tilt) * 0.5 + 0.5, 0.5, math.cos(tilt) * 0.5 + 0.5, 1)
        mat.node_tree.links.new(nm.outputs["Normal"], d.inputs["Normal"])
    bpy.ops.mesh.primitive_plane_add(size=20)
    bpy.context.active_object.data.materials.append(mat)
    T.add_camera(scene, (0, 0, 5), (0, 0, 0))
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 1.0
    sun.angle = 0.0
    obj = bpy.data.objects.new("sun", sun)
    obj.rotation_euler = (0, theta, 0)  # direction to the sun: (sin theta, 0, cos theta)
    scene.collection.objects.link(obj)
    return scene


def term(engine, tilt, theta):
    values = []
    for tilted in (False, True):
        scene = build(tilt, theta, tilted)
        if engine == "cycles":
            T.setup_cycles(scene, 16, bounces=0)
        else:
            T.setup_mirage(scene, 16, bounces=0)
        img, _ = T.render(scene, os.path.join(OUT, f"{engine}_{tilted}.exr"))
        values.append(img[2:6, 2:6].mean())
    light = np.array([math.sin(theta), 0.0, math.cos(theta)])
    lambert = max(light @ np.array([math.sin(tilt), 0.0, math.cos(tilt)]), 0.0) / light[2]
    return values[1] / values[0] / lambert


failures = 0
for tilt_deg in (30, 60):
    for theta_deg in (-80, -50, -20, 0, 20, 50):  # negative: the tilt faces away from the sun
        tilt, theta = math.radians(tilt_deg), math.radians(theta_deg)
        if math.cos(theta - tilt) < 0.05:
            continue  # the bumped normal faces away: no light either way
        c, m = term("cycles", tilt, theta), term("mirage", tilt, theta)
        ok = abs(m - c) <= TOLERANCE
        failures += not ok
        print(f"BUMPTERM {'PASS' if ok else 'FAIL'} tilt {tilt_deg} sun {theta_deg:+d}: Cycles {c:.4f}, Mirage {m:.4f}")
print(f"BUMPTERM {'ALL PASS' if not failures else f'{failures} FAILED'}")
