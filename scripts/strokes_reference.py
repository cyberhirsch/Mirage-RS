# The stroke cell search (find_cells, _pcg3) comes from Seb Hirsch's own earlier work; see
# THIRD_PARTY_NOTICES.md.
"""The stroke table's search in NumPy: core/src/strokes.cpp must give these bytes.
Slow (T-84); a reference for scripts/strokes_native_test.py, not part of the add-on."""

import math

import numpy as np


def _pcg3(v):
    """mNPR's pcg_3d of float32 (n, 3): the float bits hashed to three floats in [0, 1)."""
    u = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32).copy()
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    with np.errstate(over="ignore"):
        x *= np.uint32(1664525); x += np.uint32(1013904223)
        y *= np.uint32(1664525); y += np.uint32(1013904223)
        z *= np.uint32(1664525); z += np.uint32(1013904223)
        x += y * z
        y += z * x
        z += x * y
        x ^= x >> np.uint32(16)
        y ^= y >> np.uint32(16)
        z ^= z >> np.uint32(16)
        x += y * z
        y += z * x
        z += x * y
    return u.astype(np.float32) * np.float32(1.0 / 4294967296.0)


def _try(q, base, off, inv2, best, cell, idx, normals=None):
    """Cell base + off against the points idx: keeps the nearer under the stretched distance."""
    c = base[idx] + np.asarray(off, dtype=np.int32)
    cf = c.astype(np.float32)
    v = q[idx] - (cf + _pcg3(cf))
    d = _pcg3(cf + np.float32(17.31)) * np.float32(2.0) - np.float32(1.0) + _OFFSET
    d /= np.sqrt(np.einsum("ij,ij->i", d, d))[:, None]
    if normals is not None:
        d = _in_plane(d, normals[idx])
    along = np.einsum("ij,ij->i", v, d)
    perp = v - d * along[:, None]
    dist = along * along * inv2 + np.einsum("ij,ij->i", perp, perp)
    m = dist < best[idx]
    best[idx[m]] = dist[m]
    cell[idx[m]] = c[m]


_OFFSET = np.array([0.0, 0.0, 1e-4], dtype=np.float32)


def _in_plane(d, n):
    """Tangent shape: unit directions d turned into the planes of unit normals n, the
    kernel's strokeInPlane; a direction along the normal stays as it is."""
    t = d - n * np.einsum("ij,ij->i", d, n)[:, None]
    tt = np.einsum("ij,ij->i", t, t)
    ok = tt > np.float32(1e-6)
    d = d.copy()
    d[ok] = t[ok] / np.sqrt(tt[ok])[:, None]
    return d


def find_cells(q, stretch, normals=None):
    """The stroke cell of each grid-space point q (n, 3) float32: int32 (n, 3). normals:
    unit surface normals (n, 3) for the tangent shape, None for mNPR's.
    The nearest hashed feature point, distance stretched along each cell's hashed direction:
    along^2 / stretch^2 + |perp|^2 (mnpr::stroke::find_cell over the 27 cells around), then
    farther shells while one could still win, as the kernel's strokeCell does."""
    q = np.asarray(q, dtype=np.float32)
    base = np.floor(q).astype(np.int32)
    best = np.full(len(q), np.inf, dtype=np.float32)
    cell = base.copy()
    inv2 = np.float32(1.0 / (stretch * stretch))
    everyone = np.arange(len(q))
    for z in (-1, 0, 1):
        for y in (-1, 0, 1):
            for x in (-1, 0, 1):
                _try(q, base, (x, y, z), inv2, best, cell, everyone, normals)
    reach = min(int(math.ceil(stretch * 1.7320508)) + 1, 8)
    for m in range(2, reach + 1):
        active = everyone[np.float32((m - 1) * (m - 1)) * inv2 < best]
        if len(active) == 0:
            break
        r = np.arange(-m, m + 1)
        for z in r:
            for y in r:
                for x in r:
                    if max(abs(x), abs(y), abs(z)) != m:
                        continue
                    lo = (base[active] + np.array([x, y, z], dtype=np.int32)).astype(np.float32)
                    e = np.maximum(np.maximum(lo - q[active], q[active] - (lo + 1.0)), 0.0)
                    idx = active[np.einsum("ij,ij->i", e, e) * inv2 < best[active]]
                    if len(idx):
                        _try(q, base, (x, y, z), inv2, best, cell, idx, normals)
    return cell


def _reduce(keys, normals):
    """Sums normals of equal keys."""
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    out = np.zeros((len(uniq), 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.bincount(inverse, weights=normals[:, k], minlength=len(uniq))
    return uniq, out
