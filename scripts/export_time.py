"""T-53: a scene's cold export time, CPU only (no render, no upload): the export goes into a
stub session that keeps a digest of every texture's pixels, so a run that reads the
texture cache can be checked against one that decoded. Run in a fresh Blender for a cold
export; the decode threads and the texture cache follow TLX_DECODE_THREADS and
TLX_TEXTURE_CACHE (see addon/mirage/export.py).

    blender -b scene.blend --python scripts/export_time.py -- [tag] [digest]
"""

import hashlib
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
TAG = argv[0] if argv else ""
DIGEST = "digest" in argv[1:]  # hashing the pixels costs as much as the export: off for timing
T.register_addon()
from mirage import export  # noqa: E402


class Stub:
    """Ids for everything; a running digest of the texture pixels in upload order."""

    def __init__(self):
        self.n = 0
        self.textures = 0
        self.digest = hashlib.sha1()

    def _id(self):
        self.n += 1
        return self.n

    def add_texture(self, pixels, width, height, fmt, *a, **k):
        if DIGEST:
            px = np.ascontiguousarray(pixels)
            self.digest.update(f"{width}x{height}:{fmt}:{px.dtype}".encode())
            self.digest.update(px.tobytes())
        self.textures += 1
        return self._id()

    def __getattr__(self, name):
        if name.startswith("_") or name == "mirage_cache":
            raise AttributeError(name)
        return lambda *a, **k: self._id()


stub = Stub()
depsgraph = bpy.context.evaluated_depsgraph_get()
profile = None
if os.environ.get("TLX_PROFILE"):  # diagnostic: the cold export under cProfile
    import cProfile
    import pstats
    profile = cProfile.Profile()
    profile.enable()
t0 = time.perf_counter()
export.export_scene(stub, depsgraph)
seconds = time.perf_counter() - t0
if profile is not None:
    profile.disable()
    pstats.Stats(profile).sort_stats("tottime").print_stats(30)
print(f"EXPORT {TAG} {seconds:.2f} s | threads {export.DECODE_THREADS} | cache {export.TEXTURE_CACHE} | "
      f"{stub.textures} textures, digest {stub.digest.hexdigest()[:16]}", flush=True)
