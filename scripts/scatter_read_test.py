"""Milestone 11c, scatter layout (CPU only, no render): addon/mirage/scatter.py reads a
Geometry Nodes scatter of about 1 M instances (Distribute Points on Faces, Instance on
Points with random rotation and scale, two references) in bulk.

Checked: the count, the transforms against depsgraph.object_instances' matrix_world
(every 97th of the first 20,000), the reference split, and read time and bytes per instance
(reported against a per-instance Python loop over 20,000 instances).

    blender -b --factory-startup --python scripts/scatter_read_test.py -- [density]
"""

import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
DENSITY = float(argv[0]) if argv else 2500.0  # points per m^2 on a 20 x 20 m plane: 1 M
T.register_addon()
from mirage import scatter  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


scene = T.empty_scene(64, 64)
bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0, 0, -10))
cube = bpy.context.object
bpy.ops.mesh.primitive_ico_sphere_add(radius=0.03, location=(0, 0, -10))
ico = bpy.context.object
coll = bpy.data.collections.new("refs")
for o in (cube, ico):
    coll.objects.link(o)
bpy.ops.mesh.primitive_plane_add(size=20, location=(1, 2, 3), rotation=(0.2, 0.1, 0.3))
plane = bpy.context.object

tree = bpy.data.node_groups.new("scatter", "GeometryNodeTree")
tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
N = tree.nodes
gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
dist = N.new("GeometryNodeDistributePointsOnFaces")
dist.inputs["Density"].default_value = DENSITY
inst = N.new("GeometryNodeInstanceOnPoints")
info = N.new("GeometryNodeCollectionInfo")
info.inputs["Collection"].default_value = coll
info.inputs["Separate Children"].default_value = True
info.inputs["Reset Children"].default_value = True
rot = N.new("FunctionNodeRandomValue")
rot.data_type = "FLOAT_VECTOR"
rot.inputs["Max"].default_value = (6.3, 6.3, 6.3)
scl = N.new("FunctionNodeRandomValue")
scl.data_type = "FLOAT"
for sock in scl.inputs:  # the float Min and Max (the node keeps one pair per type)
    if sock.enabled and sock.type == "VALUE" and sock.name in ("Min", "Max"):
        sock.default_value = 0.5 if sock.name == "Min" else 2.0
L = tree.links
L.new(gi.outputs[0], dist.inputs["Mesh"])
L.new(dist.outputs["Points"], inst.inputs["Points"])
L.new(info.outputs[0], inst.inputs["Instance"])
inst.inputs["Pick Instance"].default_value = True
L.new(next(o for o in rot.outputs if o.enabled and o.type == "VECTOR"), inst.inputs["Rotation"])
L.new(next(o for o in scl.outputs if o.enabled and o.type == "VALUE"), inst.inputs["Scale"])
L.new(inst.outputs[0], go.inputs[0])
plane.modifiers.new("scatter", "NODES").node_group = tree

dg = bpy.context.evaluated_depsgraph_get()
pe = plane.evaluated_get(dg)
t = time.perf_counter()
data = scatter.read_instances(pe)
read = time.perf_counter() - t
n = len(data["reference"]) if data else 0
check("about 1 M instances", data is not None and n > 0.9 * DENSITY * 400, f"{n:,}")
bpi = scatter.bytes_per_instance(data)
print(f"INFO bulk read {read:.3f} s ({read / n * 1e9:.0f} ns per instance), {bpi:.0f} bytes per instance, "
      f"{bpi * 10e6 / 2 ** 20:.0f} MiB for 10 M")
refs = np.bincount(data["reference"], minlength=2)
check("two references, both used", len(data["references"]) == 2 and refs.min() > 0.4 * n, refs.tolist())

# Ground truth: depsgraph.object_instances, instances of the plane in order.
t = time.perf_counter()
truth = []
for k, oi in enumerate(dg.object_instances):
    if oi.is_instance and oi.parent and oi.parent.original == plane:
        truth.append(np.array(oi.matrix_world, np.float32)[:3])
    if len(truth) >= 20000:
        break
loop = time.perf_counter() - t
print(f"INFO per-instance Python loop: {loop / max(len(truth), 1) * 1e9:.0f} ns per instance "
      f"(estimated {loop / max(len(truth), 1) * n:.1f} s for all)")
truth = np.array(truth)
sample = np.arange(0, len(truth), 97)
err = float(np.abs(data["transforms"][sample] - truth[sample]).max())
check("transforms equal matrix_world", err < 1e-4, f"max diff {err:.2e} over {len(sample)} instances")
check("bulk read faster than the loop", read / n < loop / max(len(truth), 1))
print("PASS" if all(results) else "FAIL")
