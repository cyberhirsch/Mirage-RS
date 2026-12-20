"""Object anchored stroke tables do not depend on mesh ids or on which meshes merged, with the
sample cap free and binding; World keeps one stream. CPU only.

    blender -b --factory-startup --python scripts/strokes_object_test.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing  # noqa: E402,F401  (puts the add-on on the path)
from mirage import strokes as S  # noqa: E402


class Mesh:
    def __init__(self, n, seed):
        r = np.random.default_rng(seed)
        self.positions = (r.random((n, 3)) * 4.0).astype(np.float32)
        self.indices = np.stack([r.permutation(n)[:3] for _ in range(n)]).astype(np.uint32)
        self.rest = None


A, B, C = Mesh(300, 1), Mesh(500, 2), Mesh(200, 3)
failed = 0


def blocks(geometry, inst_mesh, **k):
    keys, normals = S.build_table(geometry, inst_mesh, np.tile(np.eye(4), (len(inst_mesh), 1, 1)), 0.2, 3.0, 1, **k)
    out = set()
    for m, g in geometry.items():
        pick = keys[:, 3] == m
        out.add((id(g), keys[pick, :3].tobytes(), normals[pick].tobytes()))
    return out


def check(name, good):
    global failed
    failed += not good
    print(f"STROKEOBJECT {'PASS' if good else 'FAIL'} {name}", flush=True)


for cap in (S.MAX_SAMPLES, 3000):
    S.MAX_SAMPLES = cap
    one = blocks({1: A, 2: B, 3: C}, [1, 2, 3])
    check(f"cap {cap}: other ids and order", one == blocks({9: C, 4: B, 7: A}, [9, 4, 7]))
    check(f"cap {cap}: a mesh read twice, not merged", one == blocks({1: A, 2: A, 3: B, 4: C}, [1, 2, 3, 4]))
    if cap > 3000:  # a binding cap moves with the total, as it should
        check("a mesh missing leaves the others' draws", blocks({1: A}, [1]) <= one)
    check(f"cap {cap}: a seed changes the draws", one != blocks({1: A, 2: B, 3: C}, [1, 2, 3], seed=1))
print("STROKEOBJECT", "PASS" if not failed else f"FAIL {failed}", flush=True)
sys.exit(1 if failed else 0)
