"""T-73: the Curves Info node on hair against Cycles (tlx_testing.compare_with_cycles,
two-seed criterion): each output as emission on curves_render_test's hair scene (600
curves) with the floor, in both hair shapes (Rounded Ribbons and 3D Curves). Length and
Thickness are scaled into a visible range; Tangent Normal is shown as 0.5 n + 0.5.

    blender -b --factory-startup --python scripts/curves_info_test.py -- [samples] [output ...]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
import curves_render_test as C  # noqa: E402

argv = T.script_args() if __name__ == "__main__" else []  # rt_parity.py imports build
SAMPLES = int(argv[0]) if argv else 64
ONLY = argv[1:]
OUT = os.path.join(T.ROOT, "build", "curves_info")
OUTPUTS = (("Is Strand", 1.0), ("Intercept", 1.0), ("Length", 0.5), ("Thickness", 40.0),
           ("Tangent Normal", None), ("Random", 1.0))


def scene_for(output, scale, shape):
    def built():
        scene = C.hair()
        scene.cycles_curves.shape = shape
        mat = bpy.data.materials["hairmat"]
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        info = nt.nodes.new("ShaderNodeHairInfo")
        vm = nt.nodes.new("ShaderNodeVectorMath")
        vm.operation = "MULTIPLY_ADD"
        if scale is None:
            vm.inputs[1].default_value = (0.5, 0.5, 0.5)
            vm.inputs[2].default_value = (0.5, 0.5, 0.5)
        else:
            vm.inputs[1].default_value = (scale, scale, scale)
            vm.inputs[2].default_value = (0.0, 0.0, 0.0)
        nt.links.new(info.outputs[output], vm.inputs[0])
        nt.links.new(vm.outputs[0], em.inputs["Color"])
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        return scene
    return built


# rt_parity.py: the most view-dependent output, Tangent Normal, on ribbons
build = scene_for("Tangent Normal", None, "RIBBONS")

if __name__ == "__main__":
    T.register_addon()
    ok = True
    for shape in ("RIBBONS", "THICK"):
        for output, scale in OUTPUTS:
            if ONLY and output not in ONLY:
                continue
            name = f"{output.lower().replace(' ', '_')}_{shape.lower()}"
            m = T.compare_with_cycles(name, scene_for(output, scale, shape), OUT, SAMPLES)
            passed = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
            ok = ok and passed
            print(f"HAIRINFO {name:24s} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error "
                  f"{m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} % | {'PASS' if passed else 'FAIL'}",
                  flush=True)
    print("PASS" if ok else "FAIL")
