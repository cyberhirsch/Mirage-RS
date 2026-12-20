"""Milestone 11b, true displacement, export side: dicing (CPU only, no Blender needed).

A 2 m plane (two triangles) 5 m in front of a camera with a 1000 px focal length: its
longest edge (the diagonal, 2.83 m) spans 566 px, so at dicing rate 8 it splits 71 times.
Checked: split count, vertex count (n + 1)^2 (shared diagonal merged: no cracks), triangle
count 2 n^2, positions on a regular grid in the plane, barycentric sources reproduce the
positions, and a cap from Max Subdivisions.

    python scripts/dicing_test.py
"""

import importlib.util
import math
import os
import sys

import numpy as np

spec = importlib.util.spec_from_file_location(
    "displace", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "addon", "mirage", "displace.py"))
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
idx = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
cam = np.eye(4)
cam[2, 3] = 5.0  # at z = 5 looking down -Z at the plane
n = D.split_count(pos, idx, np.eye(4), cam, 1000.0, dicing_rate=8.0)
expect = math.ceil(math.hypot(2, 2) * 1000 / 5 / 8)
check("split count", n == expect, f"{n} (expected {expect})")
check("Max Subdivisions caps it", D.split_count(pos, idx, np.eye(4), cam, 1000.0, 8.0, max_level=4) == 16)
P, I, src = D.dice(pos, idx, n)
check("vertex count (n + 1)^2", len(P) == (n + 1) ** 2, f"{len(P)}")
check("triangle count 2 n^2", len(I) == 2 * n * n, f"{len(I)}")
grid = np.round((P[:, :2] + 1) * n / 2, 4)
check("positions on the regular grid", np.allclose(grid, np.round(grid)) and np.allclose(P[:, 2], 0))
tri = idx[src[:, 0].astype(int)]
b1, b2 = src[:, 1:2], src[:, 2:3]
rebuilt = (1 - b1 - b2) * pos[tri[:, 0]] + b1 * pos[tri[:, 1]] + b2 * pos[tri[:, 2]]
check("barycentric sources", np.allclose(rebuilt, P, atol=1e-5))
area = 0.5 * np.abs(np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])[:, 2]).sum()
check("diced area equals the plane", abs(area - 4.0) < 1e-4, f"{area:.6f}")
edges = np.sort(np.concatenate([I[:, [0, 1]], I[:, [1, 2]], I[:, [2, 0]]]), axis=1)
_, counts = np.unique(edges, axis=0, return_counts=True)
boundary = int((counts == 1).sum())
check("no cracks: only the outline is open", boundary == 4 * n and counts.max() == 2, f"{boundary} open edges")
print("PASS" if all(results) else "FAIL")
