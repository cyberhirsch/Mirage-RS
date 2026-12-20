"""Milestone 11b Dekal: Dekal's decal test scene (203 projectors over 5 receiving materials)
rendered in Mirage against Cycles (tlx_testing.compare_with_cycles, two-seed criterion).
Mirage projects the decals natively (phase 2, decals.py); decals.NATIVE = False renders
Dekal's shader-composited graphs instead (phase 1). The file is opened, never saved.

    blender -b G:/Code/Blender/Dekal/tests/test_scene.blend --factory-startup \
        --python scripts/dekal_render_test.py -- [samples] [percent] [mode]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args() if __name__ == "__main__" else []  # rt_parity.py imports build()
SAMPLES = int(argv[0]) if len(argv) > 0 else 128
PERCENT = int(argv[1]) if len(argv) > 1 else 50
MODE = argv[2] if len(argv) > 2 else "full"  # full, or diagnostics: color, roughness, normal
OUT = os.path.join(T.ROOT, "build", "dekal")


def build():
    T.register_addon()  # rt_parity.py calls build() directly
    scene = bpy.context.scene
    scene.render.resolution_percentage = PERCENT
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    if MODE in ("color", "roughness", "normal"):
        # Diagnostic: one output of the decal compositing as emission, no displacement.
        for m in bpy.data.materials:
            if not (m.node_tree and m.get("dcl_uid")):
                continue
            nt = m.node_tree
            out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
            surf = next(n for n in nt.nodes if n.type == "GROUP")
            em = nt.nodes.new("ShaderNodeEmission")
            sock = {"color": "Color", "roughness": "Roughness", "normal": "Normal"}[MODE]
            if MODE == "normal":
                vm = nt.nodes.new("ShaderNodeVectorMath")
                vm.operation = "MULTIPLY_ADD"
                vm.inputs[1].default_value = (0.5, 0.5, 0.5)
                vm.inputs[2].default_value = (0.5, 0.5, 0.5)
                nt.links.new(surf.outputs[sock], vm.inputs[0])
                nt.links.new(vm.outputs[0], em.inputs["Color"])
            else:
                nt.links.new(surf.outputs[sock], em.inputs["Color"])
            nt.links.new(em.outputs[0], out.inputs["Surface"])
            for l in list(out.inputs["Displacement"].links):
                nt.links.remove(l)
    return scene


if __name__ == "__main__":
    T.register_addon()
    sys.setrecursionlimit(1000)
    m = T.compare_with_cycles("test_scene" if MODE == "full" else MODE, build, OUT, SAMPLES)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print(f"DEKAL {MODE} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error "
          f"{m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, "
          f"Mirage {m['t_mirage']:.1f} s | {'PASS' if ok else 'FAIL'}")
    print("PASS" if ok else "FAIL")
