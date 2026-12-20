"""Milestone 11b, volumes, export side (CPU only, no render).

1. addon/mirage/volume.py reads a VDB file written here (density and colour grids, voxel
   size 0.1, a Volume object moved to (1, 2, 3)): values equal the grid's at sample voxels,
   and voxel_to_world puts voxels where OpenVDB's transform and the object matrix do.
2. nodes.compile_volume: Principled Volume, Volume Scatter + Absorption, and (with a .blend
   argument holding a material named ph_shed_fog_volume) the shed's fog, with no warnings.

    blender -b [scene.blend] --factory-startup --python scripts/volume_read_test.py
"""

import math
import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import core, export, nodes, volume  # noqa: E402

import openvdb as vdb  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


# The shed's fog, when its .blend is open: compiled before empty_scene clears the file.
fog = bpy.data.materials.get("ph_shed_fog_volume")
if fog is not None:
    fog_warnings = export.Warnings()
    res = nodes.compile_volume(nodes.Compiler(None, fog_warnings), fog)
    ok = res is not None and [m.closure for m in res[0]] == [core.CLOSURE_EMISSION] and res[0][0].emission_strength_reg >= 0
    check("shed fog compiles: emission with node-driven strength, no warnings", ok and not fog_warnings.messages,
          f"{len(res[1]) if res else 0} ops; warnings {fog_warnings.messages}")

# 1. A VDB file with known values.
rng = np.random.default_rng(3)
dens = vdb.FloatGrid()
dens.name = "density"
dens.transform = vdb.createLinearTransform(voxelSize=0.1)
acc = dens.getAccessor()
cells = {}
for _ in range(200):
    ijk = tuple(int(x) for x in rng.integers(-5, 12, 3))
    v = float(rng.random()) + 0.1
    acc.setValueOn(ijk, v)
    cells[ijk] = v
col = vdb.Vec3SGrid()
col.name = "color"
col.transform = vdb.createLinearTransform(voxelSize=0.1)
cacc = col.getAccessor()
for ijk in list(cells)[:50]:
    cacc.setValueOn(ijk, (0.1, 0.5, 0.9))
path = os.path.join(tempfile.mkdtemp(), "test.vdb")
vdb.write(path, grids=[dens, col])

scene = T.empty_scene(64, 64)
vol = bpy.data.volumes.new("v")
vol.filepath = path
obj = bpy.data.objects.new("v", vol)
obj.location = (1, 2, 3)
scene.collection.objects.link(obj)
dg = bpy.context.evaluated_depsgraph_get()
grids = volume.read_volume(obj.evaluated_get(dg))
check("grids found", sorted(grids) == ["color", "density"], sorted(grids))
g = grids.get("density")
if g:
    o = g["origin"]
    ok = all(abs(g["values"][k - o[2], j - o[1], i - o[0]] - v) < 1e-6 for (i, j, k), v in cells.items())
    check("density values at 200 voxels", ok)
    (i, j, k), _ = next(iter(cells.items()))
    p = g["voxel_to_world"] @ np.array([i - o[0], j - o[1], k - o[2], 1.0])
    expect = np.array(dens.transform.indexToWorld((i, j, k))) + np.array([1, 2, 3])
    check("voxel to world", np.allclose(p[:3], expect, atol=1e-5), (p[:3], expect))
c = grids.get("color")
check("colour grid is (z, y, x, 3)", c is not None and c["values"].ndim == 4 and c["values"].shape[3] == 3)

# 2. Volume shader compile.
def material(build):
    m = bpy.data.materials.new("vol")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(build(nt), out.inputs["Volume"])
    return m


def principled(nt):
    n = nt.nodes.new("ShaderNodeVolumePrincipled")
    n.inputs["Color"].default_value = (0.8, 0.6, 0.4, 1)
    n.inputs["Density"].default_value = 2.0
    n.inputs["Anisotropy"].default_value = 0.3
    n.inputs["Absorption Color"].default_value = (0.25, 0.25, 0.25, 1)
    n.inputs["Emission Strength"].default_value = 1.5
    return n.outputs[0]


def scatter_absorb(nt):
    s = nt.nodes.new("ShaderNodeVolumeScatter")
    s.inputs["Density"].default_value = 0.5
    a = nt.nodes.new("ShaderNodeVolumeAbsorption")
    a.inputs["Color"].default_value = (0.2, 0.4, 1.0, 1)
    a.inputs["Density"].default_value = 3.0
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(s.outputs[0], add.inputs[0])
    nt.links.new(a.outputs[0], add.inputs[1])
    return add.outputs[0]


def compile_(mat):
    warnings = export.Warnings()
    compiler = nodes.Compiler(None, warnings)
    return nodes.compile_volume(compiler, mat), list(warnings.messages)


(cl, _), w = compile_(material(principled))
kinds = [m.closure for m in cl]
check("Principled Volume closures", kinds == [core.CLOSURE_VOLUME_SCATTER, core.CLOSURE_VOLUME_ABSORPTION,
                                               core.CLOSURE_EMISSION], kinds)
check("density in the weight", abs(cl[0].weight - 2.0) < 1e-6 and abs(cl[1].weight - 2.0) < 1e-6)
check("anisotropy", abs(cl[0].anisotropic - 0.3) < 1e-6)
expect = [(1 - c) * (1 - math.sqrt(0.25)) for c in (0.8, 0.6, 0.4)]
check("absorption colour", np.allclose(list(cl[1].base_color), expect, atol=1e-6), list(cl[1].base_color))
check("emission strength", abs(cl[2].emission_strength - 1.5) < 1e-6)
(cl, _), w = compile_(material(scatter_absorb))
check("Scatter + Absorption", [m.closure for m in cl] == [core.CLOSURE_VOLUME_SCATTER, core.CLOSURE_VOLUME_ABSORPTION]
      and abs(cl[0].weight - 0.5) < 1e-6 and abs(cl[1].weight - 3.0) < 1e-6
      and np.allclose(list(cl[1].base_color), [0.8, 0.6, 0.0], atol=1e-6))
print("PASS" if all(results) else "FAIL")
