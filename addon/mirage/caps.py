"""Section caps (milestone 11b item 8): the geometry that closes a closed mesh where a
section plane or box cuts it, made on the CPU with bmesh and exported as extra triangles in
the mesh's first material, a hair inside the kept side so the plane does not cut them away.

Section boxes: an empty marked Mirage Section shown as a Cube is a box (its display size,
then its transform). Keep Inside cuts away everything outside the box (an architectural
section box), Cut Inside everything inside it (a cutaway). The core tests the box in its
unit space (section_boxes); the caps fill each face's cut, bounded by the face's square."""

import bmesh
import numpy as np
from mathutils import Matrix, Vector

CAP_OFFSET = 1e-4  # metres the caps sit inside the kept side, times max(1, the cut's size)


def section_planes(scene, caps_only=False):
    """Section planes: empties marked Mirage Section Plane cut away everything on their +Z
    side, as (nx, ny, nz, d) with n . p + d > 0 on the cut side; at most 4. caps_only: only
    the planes whose Caps option is on."""
    planes = []
    for obj in scene.objects:
        if (obj.type == "EMPTY" and getattr(obj, "mirage_section", False) and obj.visible_get()
                and obj.empty_display_type != "CUBE"):
            m = obj.matrix_world
            n = (m.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            planes.append(((n.x, n.y, n.z, -n.dot(m.translation)), getattr(obj, "mirage_section_caps", True)))
    planes = planes[:4]
    return [p for p, c in planes if c or not caps_only]


def _boxes(scene):
    """(matrix_world scaled by the display size, cut inside, caps) per section box; at most 4."""
    out = []
    for obj in scene.objects:
        if (obj.type == "EMPTY" and getattr(obj, "mirage_section", False) and obj.visible_get()
                and obj.empty_display_type == "CUBE"):
            m = obj.matrix_world @ Matrix.Scale(obj.empty_display_size, 4)
            out.append((m, getattr(obj, "mirage_section_box", "KEEP") == "CUT",
                        getattr(obj, "mirage_section_caps", True)))
    return out[:4]


def section_boxes(scene):
    """Section boxes for Session.set_settings: (world-to-box rows, 12 floats: the box is
    |q| <= 1 in q = M p, cut inside) per box; at most 4."""
    out = []
    for m, cut, _ in _boxes(scene):
        inv = m.inverted_safe()
        out.append((tuple(inv[r][c] for r in range(3) for c in range(4)), cut))
    return out


def _face_planes(m):
    """A box's six faces as outward planes (nx, ny, nz, d), n . p + d > 0 outside; with the
    box's world matrix m (unit cube [-1, 1]^3), unnormalised normals normalised here."""
    normal_matrix = m.to_3x3().inverted_safe().transposed()
    planes = []
    for axis in range(3):
        for s in (1.0, -1.0):
            local = Vector((0.0, 0.0, 0.0))
            local[axis] = s
            n = (normal_matrix @ local).normalized()
            c = m @ local  # the face's centre
            planes.append((n.x, n.y, n.z, -n.dot(c)))
    return planes


def cap_specs(scene):
    """What to cap: (plane, bounds) with plane (nx, ny, nz, d) cutting away n . p + d > 0 and
    bounds planes the cap stays on the inner side of (a box face's square); planes with
    Caps on, then the six faces of every box with Caps on."""
    specs = [(p, ()) for p in section_planes(scene, caps_only=True)]
    for m, cut, caps in _boxes(scene):
        if not caps:
            continue
        faces = _face_planes(m)
        for i, f in enumerate(faces):
            bounds = tuple(g for j, g in enumerate(faces) if j // 2 != i // 2)
            plane = tuple(-x for x in f) if cut else f  # Cut Inside: the box's inner side is cut
            specs.append((plane, bounds))
    return specs


def _straddles(obj, matrix_world, plane):
    """Whether the object's bounding box has corners on both sides of the plane."""
    n, d = np.array(plane[:3]), plane[3]
    box = np.array([matrix_world @ Vector(c) for c in obj.bound_box])
    side = box @ n + d
    return side.min() < 0.0 < side.max()


def _closed(mesh):
    """Every edge has exactly two faces (a cap only closes a closed surface)."""
    if not mesh.polygons:
        return False
    counts = np.zeros(len(mesh.edges), np.int32)
    keys = np.zeros(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("edge_index", keys)
    np.add.at(counts, keys, 1)
    return bool(np.all(counts == 2))


def object_caps(obj, matrix_world, planes, bounds=()):
    """Cap triangles (k, 3, 3), world space, for an evaluated mesh object and the capping
    planes it straddles, kept on the inner side of the bounds planes; each set moved
    CAP_OFFSET into the kept side of its plane."""
    out = []
    mesh = obj.data
    if mesh is None or not planes:
        return np.zeros((0, 3, 3), np.float32)
    closed = None
    for plane in planes:
        if not _straddles(obj, matrix_world, plane):
            continue
        if closed is None:
            closed = _closed(mesh)
        if not closed:
            break
        tris = cap_triangles(mesh, matrix_world, plane, bounds)
        if len(tris):
            n = np.array(plane[:3], np.float32)
            n /= np.linalg.norm(n)
            size = float(np.abs(tris).max()) if tris.size else 1.0
            out.append(tris - n * (CAP_OFFSET * max(1.0, size)))
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 3, 3), np.float32)


def cap_arrays(tris, planes_normals):
    """(positions, indices, corner normals) for add_mesh from cap triangles and each
    triangle's outward normal (the plane's +Z, towards the cut-away side)."""
    k = len(tris)
    positions = tris.reshape(-1, 3).astype(np.float32)
    indices = np.arange(3 * k, dtype=np.uint32).reshape(-1, 3)
    normals = np.repeat(planes_normals.astype(np.float32), 3, axis=0)
    return positions, indices, normals


def cap_triangles(mesh, matrix_world, plane, bounds=()):
    """World-space triangles (k, 3, 3) filling the cut of mesh by plane (nx, ny, nz, d),
    the cut side n . p + d > 0 as in engine.section_planes; nested cut loops (an annulus)
    keep their holes. bounds: planes the cap is trimmed to (their n . p + d <= 0 side).
    Empty when the plane misses the mesh."""
    n = Vector(plane[:3])
    if n.length == 0.0:
        return np.zeros((0, 3, 3), np.float32)
    n.normalize()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(matrix_world)
        co = -plane[3] * n / Vector(plane[:3]).length  # a point on the plane
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        cut = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=n, clear_outer=True)["geom_cut"]
        edges = [e for e in cut if isinstance(e, bmesh.types.BMEdge)]
        if not edges:
            return np.zeros((0, 3, 3), np.float32)
        before = set(bm.faces)
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges, normal=n)
        tris = np.array([[v.co[:] for v in f.verts] for f in bm.faces if f not in before],
                        np.float32).reshape(-1, 3, 3)
    finally:
        bm.free()
    return _trim(tris, bounds) if bounds and len(tris) else tris


def _trim(tris, bounds):
    """Triangles (k, 3, 3) cut to the inner side (n . p + d <= 0) of every bounds plane."""
    bm = bmesh.new()
    try:
        for t in tris:
            bm.faces.new([bm.verts.new(p) for p in t])
        for b in bounds:
            if not bm.faces:
                break
            n = Vector(b[:3])
            co = -b[3] * n / n.length_squared
            geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
            bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=n.normalized(), clear_outer=True)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        return np.array([[v.co[:] for v in f.verts] for f in bm.faces], np.float32).reshape(-1, 3, 3)
    finally:
        bm.free()
