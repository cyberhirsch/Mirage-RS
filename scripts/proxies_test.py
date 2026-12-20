"""Milestone 11c, proxies (CPU only, no render): addon/mirage/proxies.py.

Checked: the export arrays of a subdivided Suzanne save and load byte-exact; the key is
the same after saving and reopening the file (a new session's pointers); and it changes
after an edit to a vertex, a modifier setting, a UV, or a material slot; objects with a
modifier reading another object, or with shape keys, get no key. Works on a temp
copy only.

    blender -b --factory-startup --python scripts/proxies_test.py
"""

import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import export, proxies  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


tmp = tempfile.mkdtemp()
T.empty_scene(64, 64)
bpy.ops.mesh.primitive_monkey_add()
obj = bpy.context.object
obj.name = "suz"
obj.modifiers.new("sub", "SUBSURF").levels = 2
obj.data.materials.append(T.diffuse_material("m", (0.5, 0.5, 0.5)))
dg = bpy.context.evaluated_depsgraph_get()
ev = obj.evaluated_get(dg)
mesh = ev.to_mesh()
n = len(mesh.vertices)
pos = np.empty(n * 3, np.float32)
mesh.vertices.foreach_get("co", pos)
mesh.calc_loop_triangles()
tri = np.empty(len(mesh.loop_triangles) * 3, np.int32)
mesh.loop_triangles.foreach_get("vertices", tri)
ev.to_mesh_clear()
arrays = {"positions": pos.reshape(-1, 3), "indices": tri.reshape(-1, 3),
          "materials": np.zeros(len(tri) // 3, np.int32)}

cache = proxies.MeshDiskCache(os.path.join(tmp, "cache"))
key = proxies.persistent_key(obj)
cache.save(key, arrays)
back = cache.load(key)
check("saved and loaded byte-exact", back is not None and all(
    back[k].dtype == v.dtype and back[k].shape == v.shape and back[k].tobytes() == v.tobytes() for k, v in arrays.items()),
      f"{len(arrays['indices']):,} triangles")
check("unknown key misses", cache.load("0" * 40) is None)

blend = os.path.join(tmp, "proxy_test.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
bpy.ops.wm.open_mainfile(filepath=blend)
T.register_addon()
obj = bpy.data.objects["suz"]
check("key stable across sessions", proxies.persistent_key(obj) == key)


def changed(name, edit):
    before = proxies.persistent_key(obj)
    edit()
    after = proxies.persistent_key(obj)
    check(f"stale after {name}", after != before and cache.load(after) is None)


changed("a vertex edit", lambda: obj.data.vertices[0].co.__setitem__(0, obj.data.vertices[0].co[0] + 1e-4))
changed("a modifier setting", lambda: setattr(obj.modifiers["sub"], "levels", 3))
changed("a UV edit", lambda: obj.data.uv_layers.active.data[0].uv.__setitem__(0, 0.123))
changed("a material slot", lambda: obj.data.materials.__setitem__(0, T.diffuse_material("other", (1, 0, 0))))
arm = bpy.data.objects.new("arm", bpy.data.armatures.new("arm"))
bpy.context.scene.collection.objects.link(arm)
obj.modifiers.new("arm", "ARMATURE").object = arm
check("not cached with a modifier reading another object", proxies.persistent_key(obj) is None)
obj.modifiers.remove(obj.modifiers["arm"])
obj.shape_key_add(name="Basis")
check("not cached with shape keys", proxies.persistent_key(obj) is None)
print("PASS" if all(results) else "FAIL")
