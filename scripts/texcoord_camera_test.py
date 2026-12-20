"""Texture Coordinate > Camera against Cycles: a tilted plane and a sphere emitting a Noise
Texture (and the raw coordinate) on Camera coordinates through a Mapping, as the shed's
jacaranda leaves use them (tlx_testing.compare_with_cycles, two-seed criterion).

    blender -b --factory-startup --python scripts/texcoord_camera_test.py -- [samples]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 64
OUT = os.path.join(T.ROOT, "build", "texcoord_camera")


def emitter(name, raw):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.0, 2.0, 2.0)
    nt.links.new(tc.outputs["Camera"], mp.inputs["Vector"])
    if raw:
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        comb = nt.nodes.new("ShaderNodeCombineColor")
        nt.links.new(mp.outputs["Vector"], sep.inputs["Vector"])
        for i, ch in enumerate("XYZ"):
            # 0.5 + 0.1 * coordinate keeps the colour positive over the frame
            m = nt.nodes.new("ShaderNodeMath")
            m.operation = "MULTIPLY_ADD"
            m.inputs[1].default_value = 0.1
            m.inputs[2].default_value = 0.5
            nt.links.new(sep.outputs[ch], m.inputs[0])
            nt.links.new(m.outputs[0], comb.inputs[i])
        nt.links.new(comb.outputs["Color"], em.inputs["Color"])
    else:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def build(raw):
    def make():
        scene = T.empty_scene(320, 240)
        T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
        mat = emitter("camtex", raw)
        T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=4.0, location=(0, 0, 0), rotation=(0.4, 0.2, 0.3))
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, radius=0.6, location=(0.8, -0.5, 0.7))
        T.add_camera(scene, (1.0, -5.0, 3.0), (math.radians(60), 0, math.radians(10)), lens=35)
        return scene
    return make


if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for name, raw in (("camera_raw", True), ("camera_noise", False)):
        m = T.compare_with_cycles(name, build(raw), OUT, SAMPLES, bounces=1)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok_all = ok_all and ok
        print(f"CAM {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
