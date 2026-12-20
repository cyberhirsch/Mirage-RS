"""Milestone 11c, GPU memory budget (CPU only, no render, no upload): addon/mirage/
budget.py accounts an export's GPU bytes from element counts. Run on a scene, the export
goes through a Ledger over a recording stub session; the accounted buffer bytes must equal
the bytes of the arrays the export hands over, converted to the core's types (float32,
uint32, the texture's texel type). The report against a nominal free memory is printed.

    blender -b scene.blend --python scripts/budget_test.py -- [free_gib]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
FREE = float(argv[0]) * 2 ** 30 if argv else 22.0 * 2 ** 30
T.register_addon()
from mirage import budget, core, export  # noqa: E402

TEXEL = {core.TEX_RGBA16F: np.float16, core.TEX_RGBA32F: np.float32}


class Recorder:
    """Records converted array bytes per category; ids for everything else."""

    def __init__(self):
        self.n = 0
        self.bytes = {"geometry": 0, "textures": 0, "instances": 0}

    def _id(self):
        self.n += 1
        return self.n

    def add_mesh(self, positions, indices, corner_normals, corner_uvs=None, triangle_materials=None):
        b = (np.asarray(positions, np.float32).nbytes + np.asarray(indices, np.uint32).nbytes
             + np.asarray(corner_normals, np.float32).nbytes)
        if corner_uvs is not None:
            b += np.asarray(corner_uvs, np.float32).nbytes
        if triangle_materials is not None:
            b += np.asarray(triangle_materials, np.uint32).nbytes
        self.bytes["geometry"] += b
        return self._id()

    def set_mesh_rest(self, mesh_id, corner_positions):
        if corner_positions is not None:
            self.bytes["geometry"] += np.asarray(corner_positions, np.float32).nbytes

    def add_texture(self, pixels, width, height, fmt, *a, **k):
        self.bytes["textures"] += np.asarray(pixels).astype(TEXEL.get(fmt, np.uint8), copy=False).nbytes
        return self._id()

    def add_instances(self, mesh_ids, matrices, visibility):
        self.bytes["instances"] += len(mesh_ids) * budget.INSTANCE_BYTES  # OptixInstance, built in the core

    def set_instance_info(self, info):
        self.bytes["instances"] += np.asarray(info, np.float32).nbytes

    def __getattr__(self, name):
        if name.startswith("_") or name == "mirage_cache":
            raise AttributeError(name)
        return lambda *a, **k: self._id()


rec = Recorder()
ledger = budget.Ledger(rec)
export.export_scene(ledger, bpy.context.evaluated_depsgraph_get())
ok = True
for k, v in rec.bytes.items():
    good = ledger.bytes[k] == v
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {k}: accounted {ledger.bytes[k]:,} bytes, arrays {v:,} bytes")
print(ledger.report(FREE))
print("PASS" if ok else "FAIL")
