"""Milestone 11b Dekal phase 1, CPU side (no render): the node compiler takes Dekal's
generated graphs.

1. Every material of Dekal's 203-decal test scene compiles at Python's default recursion
   limit, with no unsupported-node warning; the only warning left is the Displacement
   node's Normal input (rendered with the shading normal).
2. constant() folds Vector Math, so a Mapping rotation driven like Dekal's DCL_Core
   (Combine XYZ of a Vector Math Dot Product of constants) is used, not its own value.

    blender -b G:/Code/Blender/Dekal/tests/test_scene.blend --factory-startup \
        --python scripts/dekal_compile_test.py
"""

import math
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import export, nodes  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


class Textures:  # image nodes get a placeholder id: no file reads
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: 1


sys.setrecursionlimit(1000)
warnings = export.Warnings()
compiler = nodes.Compiler(Textures(), warnings)
t = time.perf_counter()
mats = [m for m in bpy.data.materials if m.node_tree and m.get("dcl_uid")]
for m in mats:
    nodes.compile_material(compiler, m)
dt = time.perf_counter() - t
check("receiving materials compile", len(mats) == 5, f"{len(mats)} in {dt:.1f} s")
unsupported = [w for w in warnings.messages if "not supported" in w or "magenta" in w]
check("no unsupported nodes", not unsupported, unsupported[:3])
other = [w for w in warnings.messages if "Displacement Normal input is ignored" not in w]
check("only the Displacement Normal warning left", not other, other[:3])

# Folding as in DCL_Core: Rotation = Combine XYZ(0, 0, dot(UV Location, (0, 0, 1))).
m = bpy.data.materials.new("fold")
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
uv = nt.nodes.new("ShaderNodeCombineXYZ")
uv.inputs["Z"].default_value = 0.7
dot = nt.nodes.new("ShaderNodeVectorMath")
dot.operation = "DOT_PRODUCT"
nt.links.new(uv.outputs[0], dot.inputs[0])
dot.inputs[1].default_value = (0.0, 0.0, 1.0)
rot = nt.nodes.new("ShaderNodeCombineXYZ")
nt.links.new(dot.outputs["Value"], rot.inputs["Z"])
mapping = nt.nodes.new("ShaderNodeMapping")
nt.links.new(rot.outputs[0], mapping.inputs["Rotation"])
check("Vector Math Dot Product folds", all(abs(a - b) < 1e-6 for a, b in zip(nodes.constant(mapping.inputs["Rotation"]), (0.0, 0.0, 0.7))),
      nodes.constant(mapping.inputs["Rotation"]))
scale = nt.nodes.new("ShaderNodeVectorMath")
scale.operation = "SCALE"
nt.links.new(uv.outputs[0], scale.inputs[0])
scale.inputs["Scale"].default_value = 2.0
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(scale.outputs["Vector"], sep.inputs[0])
probe = nt.nodes.new("ShaderNodeMath")
nt.links.new(sep.outputs["Z"], probe.inputs[0])
check("Scale and Separate XYZ fold", abs(nodes.constant(probe.inputs[0]) - 1.4) < 1e-6, nodes.constant(probe.inputs[0]))
w = export.Warnings()
c = nodes.Compiler(Textures(), w)
tex = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(tex.outputs["UV"], mapping.inputs["Vector"])
out = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
img = nt.nodes.new("ShaderNodeTexChecker")
nt.links.new(mapping.outputs[0], img.inputs["Vector"])
nt.links.new(img.outputs["Color"], bsdf.inputs["Color"])
nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
nodes.compile_material(c, m)
rows = [tuple(r) for r in c.consts]
expect = (math.cos(0.7), -math.sin(0.7), 0.0)
found = any(len(r) >= 3 and all(abs(a - b) < 1e-5 for a, b in zip(r[:3], expect)) for r in rows)
check("Mapping uses the folded rotation", found and not [x for x in w.messages if "Mapping" in x], w.messages)
print("PASS" if all(results) else "FAIL")
