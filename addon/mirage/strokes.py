"""Painted strokes (Mirage NPR-2): the table of stroke normals.

Space is cut into mNPR's stretched 3D Voronoi cells, one stroke each. At export, points
sampled over every triangle (area-weighted) find their cell, and each cell sums the face
normals of its points; the kernel looks a hit's cell up and shades it with that normal, so
a stroke is one flat facet, the same in every view and frame."""

import hashlib
import threading

import numpy as np

from . import core

SAMPLES_PER_CELL = 12     # sample points per stroke-width square of surface
MAX_SAMPLES = 6_000_000   # whole scene; denser meshes are sampled more thinly
CHUNK = 1 << 20
ANCHORS = {"WORLD": 0, "OBJECT": 1}
SHAPES = {"MNPR": 0, "TANGENT": 1}


def _samples(tris, count, rng):
    """count[i] uniform points on each triangle (t, 3, 3): points and their triangle index."""
    which = np.repeat(np.arange(len(tris)), count)
    r1, r2 = rng.random(len(which), dtype=np.float32), rng.random(len(which), dtype=np.float32)
    s = np.sqrt(r1)
    a, b = 1.0 - s, s * (1.0 - r2)
    t = tris[which]
    p = t[:, 0] * a[:, None] + t[:, 1] * b[:, None] + t[:, 2] * (1.0 - a - b)[:, None]
    return p.astype(np.float32), which


def _canonical(indices):
    """Triangles (t, 3) in an order of their own, winding kept: export's order differs between
    processes, and the samples follow it."""
    first = indices.argmin(axis=1)[:, None]
    t = np.take_along_axis(indices, (first + np.arange(3)) % 3, axis=1)
    return t[np.lexsort((t[:, 2], t[:, 1], t[:, 0]))]


def _surfaces(geometry, inst_mesh, matrices, anchor):
    """(key, positions to place the samples, positions for the normals, draw) per surface: one
    per mesh for Object anchoring (rest positions, object space), one per instance for World
    anchoring (world space). draw names a mesh's own random draws, from its topology: mesh ids
    and which meshes merge can differ between reads of a file, the topology does not. World
    shares one stream (None): its walk over the instances is stable."""
    if anchor:
        for mesh_id in sorted(set(inst_mesh)):
            g = geometry.get(mesh_id)
            if g is None:
                continue
            tris = _canonical(g.indices)
            cur = g.positions[tris]
            place = g.rest[tris] if g.rest is not None else cur
            draw = int.from_bytes(hashlib.blake2b(tris.tobytes(), digest_size=8).digest(), "little")
            yield mesh_id, place, cur, draw
    else:
        for i, mesh_id in enumerate(inst_mesh):
            g = geometry.get(mesh_id)
            if g is None:
                continue
            m = matrices[i]
            world = (g.positions @ m[:3, :3].T + m[:3, 3]).astype(np.float32)[_canonical(g.indices)]
            yield -1, world, world, None


def build_table(geometry, inst_mesh, matrices, size, stretch, anchor, seed=0, shape=0, stale=None):
    """Stroke cells and their summed normals for the scene: (keys (n, 4) int32, normals (n, 3)),
    or None once stale() says the result is no longer wanted."""
    inv = 1.0 / max(size, 1e-4)
    stretch = max(stretch, 1.0)
    surfaces = list(_surfaces(geometry, inst_mesh, matrices, anchor))
    areas = []
    for _, place, cur, _ in surfaces:
        e = np.cross(place[:, 1] - place[:, 0], place[:, 2] - place[:, 0])
        areas.append(0.5 * np.sqrt(np.einsum("ij,ij->i", e, e)))
    if anchor:  # each distinct surface once and in a fixed order: merged meshes keep the density
        distinct = {(s[3], f"{float(a.sum()):.3e}") for s, a in zip(surfaces, areas)}
        total = sum(sorted(float(area) for _, area in distinct)) * inv * inv * SAMPLES_PER_CELL
    else:
        total = sum(float(a.sum()) for a in areas) * inv * inv * SAMPLES_PER_CELL
    density = SAMPLES_PER_CELL * min(1.0, MAX_SAMPLES / max(total, 1.0))
    rng = np.random.default_rng(seed)
    points, units, normals, ids = [], [], [], []
    for (key, place, cur, draw), area in zip(surfaces, areas):
        if stale is not None and stale():
            return None
        if draw is not None:
            rng = np.random.default_rng([seed, draw, len(place)])
        count = np.maximum(np.ceil(area * inv * inv * density), 1).astype(np.int64)
        n = np.cross(cur[:, 1] - cur[:, 0], cur[:, 2] - cur[:, 0]) * 0.5  # area-weighted face normal
        n = n / count[:, None]
        start = 0
        while start < len(place):
            # Triangles in groups of about CHUNK samples.
            csum = np.cumsum(count[start:])
            stop = start + max(1, int(np.searchsorted(csum, CHUNK)))
            pts, which = _samples(place[start:stop], count[start:stop], rng)
            if shape:  # the kernel's: the plane of the triangle where the strokes are found, at rest for Object
                f = np.cross(place[start:stop, 1] - place[start:stop, 0], place[start:stop, 2] - place[start:stop, 0])
                f /= np.maximum(np.sqrt(np.einsum("ij,ij->i", f, f)), 1e-30)[:, None]
                units.append(f.astype(np.float32)[which])
            points.append(pts)
            normals.append(n[start:stop][which])
            ids.append(np.full(len(pts), key, np.int32))
            start = stop
    if not points:
        return np.zeros((0, 4), np.int32), np.zeros((0, 3), np.float32)
    return core.stroke_table(np.concatenate(points) * np.float32(inv), np.concatenate(units) if shape else None,
                             np.concatenate(normals), np.concatenate(ids), stretch)


def stroke_settings(scene):
    """The scene's painted-stroke settings for Session.set_settings(strokes=...), or None."""
    props = scene.mirage
    if not getattr(scene, "mnpr_use_strokes", False):
        return None
    if props.mode != "NPR" and not props.npr_strokes_all_modes:
        return None
    return dict(size=scene.mnpr_stroke_size, stretch=scene.mnpr_stroke_stretch,
                strength=scene.mnpr_stroke_strength, anchor=ANCHORS[props.npr_stroke_anchor],
                shape=SHAPES[props.npr_stroke_shape],
                hue=props.npr_stroke_hue, value=props.npr_stroke_value)


_edited = False


def stroke_edit():
    """A stroke setting changed (their update callback): the next viewport update needs no export."""
    global _edited
    _edited = True


def take_edit():
    global _edited
    edited, _edited = _edited, False
    return edited


def table_settings(s):
    """The settings a stroke table was built for: the kernel must search with the same."""
    return {k: s[k] for k in ("size", "stretch", "anchor", "shape")}


def view_settings(scene, cache):
    """stroke_settings for the viewport: the table on the card decides the search, until a
    table being built replaces it; no table yet, no strokes yet."""
    s = stroke_settings(scene)
    applied = getattr(cache, "stroke_applied", None)
    if s is None or applied is None:
        return None
    return dict(s, **applied)


class _Build:
    """A stroke table being built on a thread for one signature."""

    def __init__(self, sig, settings):
        self.sig, self.settings = sig, settings
        self.stale = False
        self.done = False
        self.cells = None
        self.error = None
        self.thread = None

    def run(self, before, geometry, inst_mesh, matrices):
        try:
            if before is not None:  # one at a time; the last one asked for is the one that counts
                before.thread.join()
            if not self.stale:
                s = self.settings
                table = build_table(geometry, inst_mesh, matrices, s["size"], s["stretch"], s["anchor"], shape=s["shape"],
                                    stale=lambda: self.stale)
                if table is not None and len(table[0]):
                    self.cells = core.stroke_cells(*table)
        except Exception as e:
            self.error = e
        self.done = True


def _supersede(cache):
    """The running build's result is not wanted any more; returns it, for the next to wait on."""
    build = getattr(cache, "stroke_build", None)
    if build is not None:
        build.stale = True
    cache.stroke_build = None
    return build


def poll_build(session, cache):
    """From the thread that renders: uploads a finished build. Returns (uploaded, still building)."""
    build = getattr(cache, "stroke_build", None)
    if build is None:
        return False, False
    if not build.done:
        return False, True
    cache.stroke_build = None
    if build.error is not None:
        raise build.error
    if build.cells is None:
        session.set_stroke_table(None)
    else:
        session.set_stroke_cells(*build.cells)
    cache.stroke_signature = build.sig
    cache.stroke_applied = table_settings(build.settings)
    cache.stroke_version = getattr(cache, "stroke_version", 0) + 1
    return True, False


def export_strokes(session, cache, scene, geometry, inst_mesh, matrices, background=False):
    """Uploads the stroke table when strokes are on and the table's inputs changed; background:
    builds it on a thread, the table on the card stays until poll_build replaces it."""
    s = stroke_settings(scene)
    if s is None:
        _supersede(cache)
        cache.stroke_applied = None
        if getattr(cache, "stroke_signature", None) is not None:
            session.set_stroke_table(None)
            cache.stroke_signature = None
            cache.stroke_version = getattr(cache, "stroke_version", 0) + 1
        return
    sig = (s["size"], s["stretch"], s["anchor"], s["shape"], tuple(inst_mesh),
           tuple(geometry[m].digest for m in sorted(set(inst_mesh)) if m in geometry),
           matrices.tobytes() if s["anchor"] == 0 else b"")
    build = getattr(cache, "stroke_build", None)
    if getattr(cache, "stroke_signature", None) == sig:
        _supersede(cache)
        return
    if background:
        if build is not None and build.sig == sig:
            return
        before = _supersede(cache)
        build = cache.stroke_build = _Build(sig, s)
        build.thread = threading.Thread(target=build.run, args=(before, geometry, inst_mesh, matrices), daemon=True)
        build.thread.start()
        return
    _supersede(cache)
    keys, normals = build_table(geometry, inst_mesh, matrices, s["size"], s["stretch"], s["anchor"],
                                shape=s["shape"])
    session.set_stroke_table(keys, normals)
    cache.stroke_signature = sig
    cache.stroke_applied = table_settings(s)
    cache.stroke_version = getattr(cache, "stroke_version", 0) + 1
