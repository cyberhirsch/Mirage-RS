"""Proxies, export side (milestone 11c): an on-disk cache of export-ready mesh arrays, so
heavy meshes load from disk instead of being evaluated and read again, across sessions.

Key: what the evaluated mesh follows from, stable across sessions (unlike the in-memory
cache's pointers, T-56): a digest of the original mesh's vertices, corners, faces and
material slots (foreach_get, cheap next to evaluation), the modifier settings, and the
object's material names. Objects whose modifiers read other datablocks, or with shape
keys, are not cached (their key could not see those change). An edit to any
of them gives a new key, so a stale entry is never read. Values: the arrays, stored
uncompressed (.npy in one .npz), loaded byte-exact."""

import hashlib
import os

import numpy as np


def _modifier_settings(obj):
    sig = []
    for m in obj.modifiers:
        sig.append(m.type)
        for p in m.bl_rna.properties:
            if p.type == "COLLECTION" or p.identifier == "rna_type":
                continue
            v = getattr(m, p.identifier, None)
            if p.type == "POINTER":
                v = (v.name, v.library.filepath if getattr(v, "library", None) else "") if hasattr(v, "name") else None
            elif getattr(p, "is_array", False):
                v = tuple(v)
            sig.append((p.identifier, v))
    return repr(sig).encode()


def cacheable(obj):
    """Whether the key captures everything the object's mesh follows from: not when a
    modifier reads another datablock (armature, hook, Geometry Nodes tree, texture ...),
    whose changes the key cannot see, nor with shape keys."""
    if obj.type != "MESH" or obj.data.shape_keys is not None:
        return False
    for m in obj.modifiers:
        if m.type == "NODES":
            return False
        for p in m.bl_rna.properties:
            if p.type == "POINTER" and p.identifier != "rna_type" and getattr(m, p.identifier, None) is not None:
                return False
    return True


def persistent_key(obj):
    """A hex key for an original mesh object's export, stable across sessions; None when
    it cannot be cached (cacheable)."""
    if not cacheable(obj):
        return None
    mesh = obj.data
    h = hashlib.blake2b(digest_size=20)
    for coll, attr, dtype, width in ((mesh.vertices, "co", np.float32, 3), (mesh.loops, "vertex_index", np.int32, 1),
                                     (mesh.polygons, "loop_start", np.int32, 1),
                                     (mesh.polygons, "material_index", np.int32, 1)):
        a = np.empty(len(coll) * width, dtype)
        coll.foreach_get(attr, a)
        h.update(attr.encode())
        h.update(a.tobytes())
    for name in mesh.attributes.keys():  # UVs, colours and custom attributes change the export too
        a = mesh.attributes[name]
        h.update(f"{name}:{a.domain}:{a.data_type}:{len(a.data)}".encode())
        if a.data_type in ("FLOAT", "INT", "FLOAT2", "FLOAT_VECTOR", "FLOAT_COLOR"):
            width = {"FLOAT": 1, "INT": 1, "FLOAT2": 2, "FLOAT_VECTOR": 3, "FLOAT_COLOR": 4}[a.data_type]
            field = {"FLOAT2": "vector", "FLOAT_VECTOR": "vector", "FLOAT_COLOR": "color"}.get(a.data_type, "value")
            v = np.empty(len(a.data) * width, np.int32 if a.data_type == "INT" else np.float32)
            a.data.foreach_get(field, v)
            h.update(v.tobytes())
    h.update(_modifier_settings(obj))
    h.update(repr([s.material.name if s.material else "" for s in obj.material_slots]).encode())
    return h.hexdigest()


class MeshDiskCache:
    """Export arrays on disk, one .npz per key under root."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def path(self, key):
        return os.path.join(self.root, key + ".npz")

    def save(self, key, arrays):
        """arrays: {name: numpy array}; written to a temporary file, then renamed, so a
        reader never sees a half-written entry."""
        tmp = self.path(key) + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, self.path(key))

    def load(self, key):
        """{name: array} for key, or None if it is not cached."""
        p = self.path(key)
        if not os.path.exists(p):
            return None
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
