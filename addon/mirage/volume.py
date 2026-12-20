"""Volumes, export side (milestone 11b item 3): VDB grids of Volume objects read with
Blender's bundled OpenVDB module into dense arrays over each grid's active bounding box,
with the voxel-to-world matrix; export._volume_object renders them as 3D textures.

Layout: dense float32, (z, y, x) for scalar grids and (z, y, x, 3) for vector grids, so a
3D texture can take it as is. Sparse (leaf-brick) layout for big grids comes later."""

import os
import tempfile

import bpy
import numpy as np

try:
    import openvdb as vdb
except ImportError:  # Blender built without it
    vdb = None

GRIDS = ("density", "temperature", "flame", "color")


def _index_to_world(grid):
    """4x4 matrix (row-major, numpy) taking voxel index coordinates to grid space."""
    t = grid.transform
    o = np.array(t.indexToWorld((0, 0, 0)), np.float64)
    m = np.eye(4)
    for i, e in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        m[:3, i] = np.array(t.indexToWorld(e), np.float64) - o
    m[:3, 3] = o
    return m


def volume_file(obj):
    """The VDB file a Volume object shows at the current frame (sequences resolved by
    Blender), or None."""
    data = obj.data
    if data is None or not data.filepath:
        return None
    resolved = getattr(data.grids, "frame_filepath", "")
    return bpy.path.abspath(resolved or data.filepath, library=data.library)


def made_by_modifiers(obj):
    """True when the object's grids are not simply its file's: modifiers or geometry nodes
    made or changed them."""
    return not obj.data.filepath or len(obj.modifiers) > 0


def save_evaluated(obj):
    """The evaluated grids in a temporary VDB file (the caller removes it), or None. Python
    reaches a grid's voxels only through a file."""
    handle, path = tempfile.mkstemp(suffix=".vdb", prefix="mirage_grids_")
    os.close(handle)
    try:
        if obj.data.grids.save(path):
            return path
    except RuntimeError:
        pass
    os.remove(path)
    return None


def read_grids(path, names=GRIDS):
    """{grid name: {"values": dense array, "index_to_grid": 4x4, "origin": (i, j, k) of
    values[0, 0, 0], "background": value}} for the named grids found in the VDB file."""
    if vdb is None:
        return {}
    out = {}
    grids, _ = vdb.readAll(path)
    for g in grids:
        if g.name not in names or g.activeVoxelCount() == 0:
            continue
        lo, hi = g.evalActiveVoxelBoundingBox()
        dims = tuple(int(h - l + 1) for l, h in zip(lo, hi))
        vector = g.valueTypeName.startswith("vec3")
        arr = np.zeros(dims + ((3,) if vector else ()), np.float32)
        arr[...] = g.background if not vector else np.array(g.background, np.float32)
        g.copyToArray(arr, ijk=lo)
        # copyToArray fills [i][j][k]; the kernel's 3D texture wants (z, y, x).
        values = np.ascontiguousarray(np.swapaxes(arr, 0, 2))
        out[g.name] = {"values": values, "index_to_grid": _index_to_world(g), "origin": tuple(int(x) for x in lo),
                       "background": g.background}
    return out


def read_volume(obj, names=GRIDS):
    """An evaluated Volume object's grids (read_grids) with "voxel_to_world": its object
    matrix times the grid's index-to-grid matrix, the voxel at values[0, 0, 0] at index 0."""
    path = volume_file(obj)
    if path is None:
        return {}
    grids = read_grids(path, names)
    world = np.array(obj.matrix_world, np.float64)
    for g in grids.values():
        shift = np.eye(4)
        shift[:3, 3] = g["origin"]
        g["voxel_to_world"] = world @ g["index_to_grid"] @ shift
    return grids
