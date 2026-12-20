"""The stroke table in the core gives the bytes of the NumPy reference: cells and summed normals,
both shapes, stretches past the search's reach, small strokes, points past int32. CPU only.

    blender -b --factory-startup --python scripts/strokes_native_test.py
"""

import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strokes_reference as R  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("mirage_core", os.path.join(ROOT, "addon", "mirage", "core.py"))
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

BATCH = 1 << 20
N = 60000
rng = np.random.default_rng(84)
direction = rng.normal(size=(N, 3))
points = (np.cumsum(direction * 0.02, axis=0) + rng.normal(size=(N, 3)) * 8.0).astype(np.float32)
units = rng.normal(size=(N, 3))
units = (units / np.sqrt((units * units).sum(axis=1))[:, None]).astype(np.float32)
units[::1000] = 0.0  # a degenerate triangle
units[1::1000] = np.eye(3, dtype=np.float32)[np.arange(len(units[1::1000])) % 3]  # along an axis
normals = rng.normal(size=(N, 3)) * 0.01
ids = rng.integers(0, 40, N, dtype=np.int32)


def reference(q, stretch, unit, column, nrm):
    parts = []
    for start in range(0, len(q), BATCH):
        stop = start + BATCH
        cells = R.find_cells(q[start:stop], stretch, None if unit is None else unit[start:stop])
        k = np.empty((len(cells), 4), dtype=np.int32)
        k[:, :3] = cells
        k[:, 3] = column[start:stop]
        parts.append(R._reduce(k, nrm[start:stop]))
    uniq, sums = R._reduce(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    return uniq.astype(np.int32), sums.astype(np.float32)


failed = 0


def case(name, q, stretch, unit=None, column=ids, nrm=normals):
    global failed
    keys, summed = core.stroke_table(q, unit, nrm, column, stretch)
    want_keys, want_sums = reference(q, stretch, unit, column, nrm)
    good = keys.tobytes() == want_keys.tobytes() and summed.tobytes() == want_sums.tobytes()
    failed += not good
    print(f"STROKENATIVE {'PASS' if good else 'FAIL'} {name}: {len(keys)} rows", flush=True)


for shape, unit in (("mNPR", None), ("Tangent", units)):
    for s in (1.0, 1.5, 3.0, 4.1, 5.0, 8.0, 20.0):
        case(f"{shape} stretch {s:g}", points, s, unit)
    for scale in (10.0, 1e3, 1e-2):
        case(f"{shape} size x{scale:g}", (points.astype(np.float64) * scale).astype(np.float32), 3.0, unit)
    for off in (1e5, 2**24, 2e9, 2**31, 3e9, -3e9, 1e12):
        case(f"{shape} offset {off:g}", (points.astype(np.float64) + off).astype(np.float32), 3.0, unit)
# Two batches: sums across them follow the reference's order.
many = BATCH + 20000
pick = rng.integers(0, N, many)
case("mNPR two batches, cells shared", points[pick], 3.0, None, ids[pick], normals[pick])
print("STROKENATIVE", "PASS" if not failed else f"FAIL {failed}", flush=True)
sys.exit(1 if failed else 0)
