"""Milestone 11b, Dekal decals, export side (CPU only, no render): addon/mirage/dekal.py
reads Dekal's test scene. Settings read from the raw ID properties (Dekal not registered)
must equal those read through Dekal's registered property group; order, channels,
receiving materials and the local frame are checked.

    blender -b G:/Code/Blender/Dekal/tests/test_scene.blend --factory-startup \
        --python scripts/dekal_read_test.py -- [dekal_repo]
"""

import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
DEKAL = argv[0] if argv else r"G:\Code\Blender\Dekal"
T.register_addon()
from mirage import dekal  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


def comparable(s):
    return {k: (v.name if isinstance(v, bpy.types.ID) else round(v, 5) if isinstance(v, float)
                else tuple(round(x, 5) for x in v) if isinstance(v, tuple) else v) for k, v in s.items()}


dg = bpy.context.evaluated_depsgraph_get()
raw = dekal.projectors(dg)
n_empty = sum(1 for o in bpy.data.objects if o.type == "EMPTY" and o.get("dcl") and o["dcl"].get("is_decal"))
check("projectors found", len(raw) == n_empty and len(raw) > 0, f"{len(raw)} of {n_empty}")
keys = [(p["settings"]["priority"], p["settings"]["created"], p["settings"]["uid"]) for p in raw]
check("compositing order", keys == sorted(keys))
check("every decal has channels", all(p["channels"] for p in raw),
      f"{sum(1 for p in raw if p['channels'])} of {len(raw)}")
receivers = [m.name for m in bpy.data.materials if dekal.receiver(m) is not None]
marked = [m.name for m in bpy.data.materials if m.get("dcl_uid")]
check("receiving materials", receivers == marked and receivers, receivers)

# Local frame: the box centre maps to 0 and a box corner to (1, 1, 1).
p = raw[0]
inv0, inv1, inv2, t = p["frame"]
mw = bpy.data.objects[p["name"]].matrix_world
corner = mw @ Vector((1, 1, 1))
loc = [sum((corner[i] - t[i]) * inv[i] for i in range(3)) for inv in (inv0, inv1, inv2)]
check("local frame of a box corner", all(abs(x - 1) < 1e-4 for x in loc), [round(x, 5) for x in loc])

# The same settings through Dekal's own registered properties.
sys.path.insert(0, DEKAL)
import dekal as dekal_addon  # noqa: E402  (Dekal's package, not ours)
dekal_addon.register()
dg = bpy.context.evaluated_depsgraph_get()
reg = {q["name"]: q for q in dekal.projectors(dg)}
mismatch = []
for q in raw:
    a, b = comparable(q["settings"]), comparable(reg[q["name"]]["settings"])
    diff = [k for k in a if a[k] != b[k]]
    if diff:
        mismatch.append((q["name"], [(k, a[k], b[k]) for k in diff][:3]))
check("ID-property read equals the registered add-on", not mismatch and len(reg) == len(raw), mismatch[:3])
check("on/off and channels agree", all(reg[q["name"]]["on"] == q["on"] and reg[q["name"]]["channels"] == q["channels"]
                                       for q in raw))
print("PASS" if all(results) else "FAIL")
