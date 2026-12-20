"""Hair curves and point clouds (milestone 11b item 5): their geometry read from evaluated
Curves and Point Cloud objects in bulk. Hair goes to the core as round Catmull-Rom curves
(OptiX curves, as Cycles' thick curves); points become triangles (mesh_arrays).

Radius: the "radius" attribute; without one, Blender's default of 0.01 m (not yet
compared with Cycles)."""

import numpy as np

DEFAULT_RADIUS = 0.01


def _attribute(attributes, name, width, count, dtype=np.float32):
    a = attributes.get(name)
    if a is None or len(a.data) != count:
        return None
    out = np.empty(count * width, dtype)
    a.data.foreach_get("vector" if width == 3 else "value", out)
    return out.reshape(count, width) if width > 1 else out


def read_curves(obj):
    """An evaluated Curves object's hair: {"positions" (n, 3) object space, "radius" (n,),
    "offsets" (curves + 1,) first point of each curve, "materials" (curves,) slot index};
    None if it has no curves."""
    data = obj.data
    n, m = len(data.points), len(data.curves)
    if n == 0 or m == 0:
        return None
    positions = _attribute(data.attributes, "position", 3, n)
    radius = _attribute(data.attributes, "radius", 1, n)
    offsets = np.empty(m + 1, np.int32)
    data.curve_offset_data.foreach_get("value", offsets)
    materials = _attribute(data.attributes, "material_index", 1, m, np.int32)
    return {"positions": positions,
            "radius": radius if radius is not None else np.full(n, DEFAULT_RADIUS, np.float32),
            "offsets": offsets,
            "materials": materials if materials is not None else np.zeros(m, np.int32)}


def read_points(obj):
    """An evaluated Point Cloud object's points: {"positions" (n, 3) object space,
    "radius" (n,), "materials" (n,)}; None if it has no points."""
    data = obj.data
    n = len(data.points)
    if n == 0:
        return None
    positions = _attribute(data.attributes, "position", 3, n)
    radius = _attribute(data.attributes, "radius", 1, n)
    materials = _attribute(data.attributes, "material_index", 1, n, np.int32)
    return {"positions": positions,
            "radius": radius if radius is not None else np.full(n, DEFAULT_RADIUS, np.float32),
            "materials": materials if materials is not None else np.zeros(n, np.int32)}


# --- Native curves --------------------------------------------------------------------
# Each curve's keys with the first and last repeated (as Cycles' curve keys at the ends), so
# segment j of a curve uses extended points j..j+3 and runs between keys j and j+1.

NATIVE_CURVES = True  # False: hair as tessellated tubes (below)


def ribbon_subdivisions(scene):
    """Render Properties > Curves, as Cycles reads it: quads per segment for Rounded Ribbons
    (Blender's default), 0 for 3D Curves."""
    settings = getattr(scene, "cycles_curves", None)
    if settings is None:
        return 4  # Cycles' defaults: Rounded Ribbons, 2 subdivisions
    # Subdivisions n gives 2^n quads per segment (measured against Cycles: n = 2 matches 4).
    return 1 << max(int(settings.subdivisions), 0) if settings.shape == "RIBBONS" else 0


def _native(c, ribbons):
    """mesh_arrays' form for native curves: "positions" (P, 3) and "radius" (P,) of the
    extended points, "indices" (S, 3) each segment's first point (column 0; the others
    follow it, for the reuse digests), "slots" (S,), "ribbons" (1,) quads per segment or 0."""
    offsets = c["offsets"].astype(np.int64)
    counts = np.diff(offsets)
    valid = counts >= 2
    cnt, starts = counts[valid], offsets[:-1][valid]
    if len(cnt) == 0:
        return None
    ext = cnt + 2
    ext_off = np.cumsum(ext) - ext
    local = np.arange(ext.sum()) - np.repeat(ext_off, ext)
    src = np.repeat(starts, ext) + np.clip(local - 1, 0, np.repeat(cnt - 1, ext))
    segs = cnt - 1
    seg_first = np.repeat(ext_off, segs) + (np.arange(segs.sum()) - np.repeat(np.cumsum(segs) - segs, segs))
    pos = c["positions"][src].astype(np.float64)
    rad = c["radius"][src].astype(np.float64)
    return {"rest": None, "positions": pos.astype(np.float32),
            "radius": np.maximum(rad, 0.0).astype(np.float32),
            "indices": (seg_first[:, None] + np.arange(3)[None, :]).astype(np.uint32),
            "normals": None, "uvs": None, "slots": np.repeat(c["materials"][valid], segs).astype(np.int32),
            "colors": None, "ribbons": np.array([ribbons], np.int32), "info": _info(c, valid)[src]}


def _info(c, valid):
    """Curves Info data per key, as Cycles' sync makes it: intercept (distance along the keys
    from the root over the curve's length), the curve's length, and its random (Cycles'
    hash of the curve index); (n, 4) float32."""
    from .export import _hash_floats  # export imports this module
    p = c["positions"].astype(np.float64)
    offsets = c["offsets"].astype(np.int64)
    counts = np.diff(offsets)
    curve = np.repeat(np.arange(len(counts)), counts)
    step = np.zeros(len(p))
    step[1:] = np.linalg.norm(p[1:] - p[:-1], axis=1)
    step[offsets[:-1][counts > 0]] = 0.0  # each curve starts at 0
    cum = np.cumsum(step)
    cum -= np.repeat(cum[np.minimum(offsets[:-1], max(len(p) - 1, 0))], counts) if len(p) else 0.0
    total = np.zeros(len(counts))
    last = offsets[1:] - 1
    total[counts > 0] = cum[last[counts > 0]]
    info = np.zeros((len(p), 4), np.float32)
    t = total[curve]
    info[:, 0] = np.where(t > 0.0, cum / np.where(t > 0.0, t, 1.0), 0.0)
    info[:, 1] = t
    info[:, 2] = _hash_floats(np.arange(len(counts)))[curve]
    return info


def points(arrays):
    """(P, 4) x, y, z, radius of native curve arrays, for Session.add_curves."""
    return np.concatenate([arrays["positions"], arrays["radius"][:, None]], 1)


# --- Triangles ------------------------------------------------------------------------
# Hair renders as round tubes along Catmull-Rom curves through the points and points as
# smooth spheres, both as triangles in object space, so every renderer path (materials,
# light sampling, RT) takes them as it takes meshes. Cycles intersects round curves and
# spheres exactly; the tessellation is fine enough that the difference stays in the noise
# (scripts/curves_render_test.py).

TUBE_SIDES = 12
CURVE_STEPS = 4      # tube rings per curve segment (Catmull-Rom subdivision)
SPHERE_LEVELS = 3    # icosphere subdivisions per point (1280 triangles; fewer for many points)
SPHERE_DENSE = 20_000


def _catmull_rom(p, steps):
    """Points along a uniform Catmull-Rom spline through p (n, k), steps per segment,
    first and last points kept; the end points are repeated (as Cycles' curve keys)."""
    n = len(p)
    if n < 2:
        return p.copy()
    ext = np.concatenate([p[:1], p, p[-1:]])
    t = (np.arange(steps) / steps)[:, None]
    t2, t3 = t * t, t * t * t
    out = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(p[-1:])
    return np.concatenate(out)


def _tube(points, radius, sides):
    """Ring vertices, radial normals and triangle indices of a tube along points (m, 3)
    with radius (m,); frames by parallel transport."""
    m = len(points)
    tangents = np.gradient(points, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    a = np.array([0.0, 0.0, 1.0]) if abs(tangents[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(tangents[0], a)
    u /= np.linalg.norm(u)
    us = np.empty((m, 3))
    for i in range(m):
        if i:
            u = u - tangents[i] * np.dot(u, tangents[i])
            length = np.linalg.norm(u)
            u = u / length if length > 1e-12 else us[i - 1]
        us[i] = u
    vs = np.cross(tangents, us)
    ang = 2.0 * np.pi * np.arange(sides) / sides
    normals = (np.cos(ang)[None, :, None] * us[:, None, :] + np.sin(ang)[None, :, None] * vs[:, None, :])
    verts = points[:, None, :] + normals * radius[:, None, None]
    ring = np.arange(m - 1)[:, None] * sides
    j = np.arange(sides)[None, :]
    a0, a1 = ring + j, ring + (j + 1) % sides
    b0, b1 = a0 + sides, a1 + sides
    tris = np.stack([np.stack([a0, a1, b0], -1), np.stack([a1, b1, b0], -1)], 2).reshape(-1, 3)  # outwards
    return verts.reshape(-1, 3), normals.reshape(-1, 3), tris  # open ends, as Cycles' cap planes


def _icosphere(levels):
    """Unit icosphere: vertices (which are also the normals) and triangles."""
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(levels):
        mid = {}

        def middle(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                p = verts[a] + verts[b]
                verts.append(p / np.linalg.norm(p))
                mid[key] = len(verts) - 1
            return mid[key]

        f = [tri for a, b, c in f for tri in
             ((a, middle(a, b), middle(c, a)), (b, middle(b, c), middle(a, b)),
              (c, middle(c, a), middle(b, c)), (middle(a, b), middle(b, c), middle(c, a)))]
    verts, f = np.array(verts), np.array(f, np.int64)
    # Faces lie inside the sphere: scale so the facets sit halfway between their corners
    # (on the sphere) and their centres, about the sphere's mean width.
    centre = np.linalg.norm(verts[f].mean(1), axis=1).mean()
    return verts * (2.0 / (1.0 + centre)), f


def _arrays(positions, normals, indices, slots):
    tris = indices.astype(np.uint32).reshape(-1, 3)
    return {"rest": None, "positions": positions.astype(np.float32).reshape(-1, 3), "indices": tris,
            "normals": normals.astype(np.float32)[tris].reshape(-1, 3, 3), "uvs": None,
            "slots": slots.astype(np.int32), "colors": None}


def mesh_arrays(obj, ribbons=4):
    """Arrays of an evaluated Curves or Point Cloud object in export._mesh_arrays' form, or
    None without geometry; ribbons: ribbon_subdivisions of the scene."""
    if obj.type == "CURVES":
        c = read_curves(obj)
        if c is None:
            return None
        if NATIVE_CURVES:
            return _native(c, ribbons)
        pos, nrm, idx, slots = [], [], [], []
        base = 0
        for k in range(len(c["offsets"]) - 1):
            a, b = c["offsets"][k], c["offsets"][k + 1]
            if b - a < 2:
                continue
            pts = _catmull_rom(np.concatenate([c["positions"][a:b], c["radius"][a:b, None]], 1).astype(np.float64),
                               CURVE_STEPS)
            v, n, t = _tube(pts[:, :3], np.maximum(pts[:, 3], 0.0), TUBE_SIDES)
            pos.append(v)
            nrm.append(n)
            idx.append(t + base)
            slots.append(np.full(len(t), c["materials"][k], np.int32))
            base += len(v)
        if not pos:
            return None
        return _arrays(np.concatenate(pos), np.concatenate(nrm), np.concatenate(idx), np.concatenate(slots))
    if obj.type == "POINTCLOUD":
        p = read_points(obj)
        if p is None:
            return None
        n = len(p["positions"])
        unit, faces = _icosphere(SPHERE_LEVELS if n <= SPHERE_DENSE else 2 if n <= 10 * SPHERE_DENSE else 1)
        normals_unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
        verts = p["positions"][:, None, :] + unit[None, :, :] * p["radius"][:, None, None]
        normals = np.broadcast_to(normals_unit[None], (n, len(unit), 3))
        idx = (faces[None, :, :] + (np.arange(n) * len(unit))[:, None, None]).reshape(-1, 3)
        slots = np.repeat(p["materials"], len(faces))
        return _arrays(verts.reshape(-1, 3), normals.reshape(-1, 3), idx, slots)
    return None
