"""True displacement, export side (milestone 11b item 4): dicing on the CPU. The
displacement graph itself is evaluated by the node VM, which runs on the GPU only, so
moving the diced vertices waits for kernel work.

Dicing: Cycles' dicing rate (pixels per micro-edge) from the camera. One split count per
mesh, from its longest edge as projected: every triangle is split into n x n, so shared
edges get the same vertices and no cracks open (Cycles splits per edge and stitches;
this costs more triangles where the mesh is far, never fewer)."""

import math

import numpy as np


def projected_length(a, b, camera_matrix, focal_px):
    """Pixel length of segments a-b (world, (m, 3) each) seen by a perspective camera:
    camera_matrix the camera's world matrix (4x4, numpy), focal_px the focal length in
    pixels. Segments behind the camera count by their distance (no clipping)."""
    inv = np.linalg.inv(camera_matrix)
    pa = a @ inv[:3, :3].T + inv[:3, 3]
    pb = b @ inv[:3, :3].T + inv[:3, 3]
    depth = np.maximum(np.minimum(-pa[:, 2], -pb[:, 2]), 1e-6)  # camera looks along -Z
    return np.linalg.norm(pa - pb, axis=1) * focal_px / depth


def split_count(positions, indices, matrix_world, camera_matrix, focal_px, dicing_rate=1.0, max_level=12):
    """Splits per triangle edge so that no micro-edge exceeds dicing_rate pixels, capped at
    2^max_level (Cycles' Max Subdivisions)."""
    world = positions @ np.asarray(matrix_world)[:3, :3].T + np.asarray(matrix_world)[:3, 3]
    tri = world[indices]
    longest = 0.0
    for i, j in ((0, 1), (1, 2), (2, 0)):
        longest = max(longest, float(projected_length(tri[:, i], tri[:, j], camera_matrix, focal_px).max()))
    return int(min(max(math.ceil(longest / max(dicing_rate, 1e-6)), 1), 2 ** max_level))


def dice(positions, indices, n):
    """Every triangle split into n x n: (positions (V, 3), indices (T, 3), source (V, 3)
    as (triangle, b1, b2) barycentrics of each new vertex in its first triangle, for
    interpolating attributes). Vertices on shared edges and corners are merged."""
    positions = np.asarray(positions, np.float64)
    indices = np.asarray(indices, np.int64)
    # Lattice points (i, j) of one triangle: b1 = i / n, b2 = j / n, i + j <= n.
    ii, jj = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = ii + jj <= n
    li, lj = ii[keep], jj[keep]
    lattice = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(li, lj))}
    b1, b2 = li / n, lj / n
    b0 = 1.0 - b1 - b2
    # Small triangles of the lattice.
    small = []
    for i in range(n):
        for j in range(n - i):
            small.append((lattice[(i, j)], lattice[(i + 1, j)], lattice[(i, j + 1)]))
            if i + j < n - 1:
                small.append((lattice[(i + 1, j)], lattice[(i + 1, j + 1)], lattice[(i, j + 1)]))
    small = np.array(small, np.int64)
    t = len(indices)
    p = (b0[None, :, None] * positions[indices[:, 0]][:, None, :]
         + b1[None, :, None] * positions[indices[:, 1]][:, None, :]
         + b2[None, :, None] * positions[indices[:, 2]][:, None, :])  # (T, L, 3)
    # Merge points that sit on the same original vertex or edge: key each lattice point by
    # its original vertex ids and integer weights, so the merge is exact.
    v = indices[:, None, :].repeat(len(li), 1)  # (T, L, 3)
    w = np.stack([n - li - lj, li, lj], axis=1)[None].repeat(t, 0)  # (T, L, 3)
    w = np.where(w > 0, w, 0)
    vid = np.where(w > 0, v, -1)
    order = np.argsort(vid, axis=2)  # canonical order of (vertex, weight) pairs
    keys = np.concatenate([np.take_along_axis(vid, order, 2), np.take_along_axis(w, order, 2)], axis=2)
    keys = keys.reshape(-1, 6)
    uniq, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    out_pos = p.reshape(-1, 3)[first]
    out_idx = inverse.reshape(t, -1)[np.arange(t)[:, None, None], small[None]].reshape(-1, 3)
    src_tri = first // len(li)
    src_l = first % len(li)
    source = np.stack([src_tri, b1[src_l], b2[src_l]], axis=1)
    return out_pos.astype(np.float32), out_idx.astype(np.int32), source
