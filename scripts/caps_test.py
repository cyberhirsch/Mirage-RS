"""Milestone 11b, section caps, export side (CPU only, no render): addon/mirage/caps.py
fills the cut of closed meshes exactly once.

Cases: a cube cut through its centre (square cap, area 4), a UV sphere cut off-centre
(disc), a torus cut through its middle (annulus: the hole stays open), a plane that misses.
"Exactly once": every cut edge borders exactly one cap triangle, the caps lie in the plane,
and their area equals the cut's polygon area.

    blender -b --factory-startup --python scripts/caps_test.py
"""

import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import caps  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


def area(tris):
    return float(0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum())


def _key(p):
    """A point as integers at 1e-4 m (float32 caps against bmesh's doubles; no -0.0)."""
    return tuple(int(round(float(x) * 1e4)) for x in p)


def cut_loops_area(obj, plane):
    """Area enclosed by the cut (outer loops minus holes), from the bisected outline."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    n = Vector(plane[:3]).normalized()
    cut = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=-plane[3] * n,
                                 plane_no=n, clear_outer=True)["geom_cut"]
    edges = [e for e in cut if isinstance(e, bmesh.types.BMEdge)]
    keys = {tuple(sorted(_key(v.co) for v in e.verts)) for e in edges}
    bm.free()
    return keys


def run(name, obj, plane, expect_area, tol):
    tris = caps.cap_triangles(obj.data, obj.matrix_world, plane)
    n = np.array(plane[:3]) / np.linalg.norm(plane[:3])
    dist = np.abs(tris.reshape(-1, 3) @ n + plane[3] / np.linalg.norm(plane[:3]))
    a = area(tris)
    check(f"{name}: caps in the plane", len(tris) > 0 and dist.max() < 1e-4, f"{len(tris)} triangles")
    check(f"{name}: area", abs(a - expect_area) < tol, f"{a:.5f} (expected {expect_area:.5f})")
    cut = cut_loops_area(obj, plane)
    edges = {}
    for t in tris:
        for i in range(3):
            e = tuple(sorted((_key(t[i]), _key(t[(i + 1) % 3]))))
            edges[e] = edges.get(e, 0) + 1
    once = all(edges.get(tuple(sorted(e)), 0) == 1 for e in cut)
    inner = all(c == 2 for e, c in edges.items() if e not in cut)
    check(f"{name}: each cut edge borders one cap triangle, inner edges two", once and inner,
          f"{len(cut)} cut edges")


scene = T.empty_scene(64, 64)
bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
run("cube", bpy.context.object, (0.0, 0.0, 1.0, 0.0), 4.0, 1e-4)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=64, ring_count=32, location=(3, 0, 0))
sphere = bpy.context.object
z = 0.3
# A plane at z = 0.3 cuts the polygonal sphere along an edge ring: compare with the polygon.
loop = cut_loops_area(sphere, (0.0, 0.0, 1.0, -z))
pts = np.array(sorted({p for e in loop for p in e}, key=lambda p: math.atan2(p[1], p[0] - 3e4))) * 1e-4
poly = 0.5 * abs(np.dot(pts[:, 0], np.roll(pts[:, 1], 1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], 1)))
run("sphere off-centre", sphere, (0.0, 0.0, 1.0, -z), poly, 1e-4)
check("sphere cap close to the disc", abs(poly - math.pi * (1 - z * z)) < 0.01, f"{poly:.4f} vs {math.pi * (1 - z * z):.4f}")
bpy.ops.mesh.primitive_torus_add(major_radius=1.0, minor_radius=0.25, major_segments=64, minor_segments=16,
                                 location=(0, 4, 0))
torus = bpy.context.object
loop = cut_loops_area(torus, (0.0, 0.0, 1.0, 0.0))
r = np.array(sorted({math.hypot(p[0], p[1] - 4e4) for e in loop for p in e})) * 1e-4
ro, ri = r.max(), r.min()
annulus = 0.5 * 64 * math.sin(2 * math.pi / 64) * (ro * ro - ri * ri)
run("torus annulus", torus, (0.0, 0.0, 1.0, 0.0), annulus, 1e-3)
miss = caps.cap_triangles(torus.data, torus.matrix_world, (0.0, 0.0, 1.0, -5.0))
check("plane that misses gives no cap", len(miss) == 0)

# Section box: a cube of size 2 at the origin inside a box of half sizes (0.5, 0.5, 2). Keep
# Inside caps the x and y faces (the z faces miss the cube): 4 caps of 1 x 2, offset inwards.
# Cut Inside caps the same four squares, offset outwards.
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 0))
cube = bpy.context.active_object
box = bpy.data.objects.new("box", None)
bpy.context.scene.collection.objects.link(box)
box.empty_display_type = "CUBE"
box.scale = (0.5, 0.5, 2.0)
box.mirage_section = True
bpy.context.view_layer.update()
for mode, sign in (("KEEP", -1.0), ("CUT", 1.0)):
    box.mirage_section_box = mode
    specs = caps.cap_specs(bpy.context.scene)
    tris = [caps.object_caps(cube, cube.matrix_world, [p], b) for p, b in specs]
    tris = np.concatenate([t for t in tris if len(t)])
    check(f"box {mode}: four 1 x 2 caps", abs(area(tris) - 8.0) < 1e-3, f"area {area(tris):.5f}")
    q = np.abs(tris.reshape(-1, 3) / np.array([0.5, 0.5, 2.0])).max(axis=1)  # box space, max |q|
    kept = np.all(q > 1.0) if sign > 0 else np.all(q <= 1.0 + 1e-6)
    check(f"box {mode}: caps on the kept side ({'outside' if sign > 0 else 'inside'})", kept,
          f"max |q| {q.min():.6f} .. {q.max():.6f}")
    rows = caps.section_boxes(bpy.context.scene)
    check(f"box {mode}: core box", len(rows) == 1 and rows[0][1] == (mode == "CUT")
          and abs(rows[0][0][0] - 2.0) < 1e-6, rows)
box.mirage_section = False
print("PASS" if all(results) else "FAIL")
