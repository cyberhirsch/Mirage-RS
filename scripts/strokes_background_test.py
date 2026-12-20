"""The viewport's stroke table, built on a thread: the same bytes as the synchronous build, the
table on the card stays while it builds, a change mid-build supersedes it and a stale result is
never uploaded; strokes off drops it. CPU only.

    blender -b --factory-startup --python scripts/strokes_background_test.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing  # noqa: E402,F401  (puts the add-on on the path)
from mirage import core, strokes as S  # noqa: E402


class Mesh:
    def __init__(self, n, seed):
        r = np.random.default_rng(seed)
        self.positions = (r.random((n, 3)) * 4.0).astype(np.float32)
        self.indices = np.stack([r.permutation(n)[:3] for _ in range(n)]).astype(np.uint32)
        self.rest = None
        self.digest = bytes([seed])


class Props:
    mode = "NPR"
    npr_strokes_all_modes = False
    npr_stroke_anchor = "OBJECT"
    npr_stroke_shape = "MNPR"
    npr_stroke_hue = 0.0
    npr_stroke_value = 0.0


class Scene:
    mirage = Props()
    mnpr_use_strokes = True
    mnpr_stroke_size = 0.02
    mnpr_stroke_stretch = 3.0
    mnpr_stroke_strength = 1.0


class Cache:
    pass


class Session:
    def __init__(self):
        self.uploads = []

    def set_stroke_cells(self, keys, normals, capacity):
        self.uploads.append((keys.tobytes(), normals.tobytes(), capacity))

    def set_stroke_table(self, keys=None, normals=None):
        self.uploads.append(None)


failed = 0


def check(name, good):
    global failed
    failed += not good
    print(f"STROKEBG {'PASS' if good else 'FAIL'} {name}", flush=True)


def finish(session, cache):
    for _ in range(6000):
        uploaded, building = S.poll_build(session, cache)
        if uploaded or not building:
            return uploaded
        time.sleep(0.01)
    raise RuntimeError("the build did not finish")


geometry = {1: Mesh(4000, 1), 2: Mesh(6000, 2)}
inst, matrices = [1, 2], np.tile(np.eye(4), (2, 1, 1))
session, cache, scene = Session(), Cache(), Scene()


def export():
    S.export_strokes(session, cache, scene, geometry, inst, matrices, background=True)


t = time.perf_counter()
export()
returned = time.perf_counter() - t
check(f"the export does not wait for the build ({returned * 1e3:.1f} ms)", cache.stroke_build is not None and returned < 0.2)
check("no table yet, no strokes in the search", S.view_settings(scene, cache) is None)
check("a build finishes and uploads", finish(session, cache) and len(session.uploads) == 1)
k, n = S.build_table(geometry, inst, matrices, 0.02, 3.0, 1)
ck, cn, cap = core.stroke_cells(k, n)
check("bytes equal to the synchronous build", session.uploads[0] == (ck.tobytes(), cn.tobytes(), cap))
check("the search follows the table on the card", S.view_settings(scene, cache)["size"] == 0.02)
export()
check("nothing to build when nothing changed", getattr(cache, "stroke_build", None) is None and len(session.uploads) == 1)

scene.mnpr_stroke_size = 0.03
export()
first = cache.stroke_build
check("while it builds, the old table's settings stay", S.view_settings(scene, cache)["size"] == 0.02)
scene.mnpr_stroke_size = 0.04
export()
check("a change mid-build supersedes it", first.stale and cache.stroke_build is not first)
finish(session, cache)
first.thread.join()
k, n = S.build_table(geometry, inst, matrices, 0.04, 3.0, 1)
ck, cn, cap = core.stroke_cells(k, n)
check("only the last table is uploaded", len(session.uploads) == 2 and session.uploads[1] == (ck.tobytes(), cn.tobytes(), cap))

scene.mnpr_stroke_size = 0.05
export()
scene.mnpr_stroke_size = 0.04
export()
check("back to the table on the card: the build is dropped", getattr(cache, "stroke_build", None) is None)
scene.mnpr_stroke_size = 0.05
export()
build = cache.stroke_build
scene.mnpr_use_strokes = False
export()
check("strokes off: the build is dropped, the table removed", build.stale and session.uploads[-1] is None
      and S.view_settings(scene, cache) is None)
build.thread.join()
check("a dropped build uploads nothing", len(session.uploads) == 3)
print("STROKEBG", "PASS" if not failed else f"FAIL {failed}", flush=True)
sys.exit(1 if failed else 0)
