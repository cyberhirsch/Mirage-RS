"""Milestone 11b, hair curves and point clouds, export side (CPU only, no render):
addon/mirage/curves.py reads an evaluated Curves object and a Point Cloud object
(made by Geometry Nodes Mesh to Points) with the expected positions, radii and offsets.

    blender -b --factory-startup --python scripts/curves_read_test.py
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import curves  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


scene = T.empty_scene(64, 64)
# Hair: two curves of 3 and 4 points.
hc = bpy.data.hair_curves.new("hair")
hc.add_curves([3, 4])
pos = np.arange(7 * 3, dtype=np.float32) * 0.1
hc.attributes["position"].data.foreach_set("vector", pos)
rad = hc.attributes.new("radius", "FLOAT", "POINT")
rad.data.foreach_set("value", np.linspace(0.02, 0.005, 7).astype(np.float32))
hair = bpy.data.objects.new("hair", hc)
scene.collection.objects.link(hair)

# Point cloud: Mesh to Points on a grid's vertices, radius 0.05.
bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=2)
grid = bpy.context.object
tree = bpy.data.node_groups.new("points", "GeometryNodeTree")
tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
gi, go = tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")
m2p = tree.nodes.new("GeometryNodeMeshToPoints")
m2p.inputs["Radius"].default_value = 0.05
tree.links.new(gi.outputs[0], m2p.inputs["Mesh"])
tree.links.new(m2p.outputs[0], go.inputs[0])
grid.modifiers.new("pts", "NODES").node_group = tree

dg = bpy.context.evaluated_depsgraph_get()
h = curves.read_curves(hair.evaluated_get(dg))
check("hair offsets", h is not None and h["offsets"].tolist() == [0, 3, 7], h and h["offsets"].tolist())
check("hair positions", h is not None and np.allclose(h["positions"].reshape(-1), pos), "")
check("hair radius", h is not None and np.allclose(h["radius"], np.linspace(0.02, 0.005, 7)), "")
check("hair materials", h is not None and h["materials"].tolist() == [0, 0])
hc.attributes.remove(hc.attributes["radius"])
dg.update()
h = curves.read_curves(hair.evaluated_get(dg))
check("hair default radius", h is not None and np.allclose(h["radius"], curves.DEFAULT_RADIUS))

pc = [inst.object for inst in dg.object_instances if inst.object.type == "POINTCLOUD"]
check("point cloud evaluated", len(pc) == 1, [o.type for o in pc])
if pc:
    p = curves.read_points(pc[0])
    check("point count = grid vertices", p is not None and len(p["positions"]) == len(grid.data.vertices), p and len(p["positions"]))
    check("point radius", p is not None and np.allclose(p["radius"], 0.05))
    verts = np.array([v.co[:] for v in grid.data.vertices], np.float32)
    ok = p is not None and np.allclose(np.sort(p["positions"], axis=0), np.sort(verts, axis=0), atol=1e-6)
    check("point positions = grid vertices", ok)
print("PASS" if all(results) else "FAIL")
