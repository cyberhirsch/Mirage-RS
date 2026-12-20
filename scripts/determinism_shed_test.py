"""T-61: are renders of one state, same seed, bit-identical? On a real scene (the shed):
three cold renders (session freed, full export and acceleration builds each time) and two
warm ones (the session kept), compared pairwise: differing pixels, where, and by how much.
With argument "single", one cold render only (for compute-sanitizer initcheck); with
"trace", two cold exports with every core call's arguments hashed and compared. The .blend
is never saved.

    blender -b <scene.blend> --python scripts/determinism_shed_test.py -- [single|trace] [percent] [samples]
"""

import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import engine  # noqa: E402

argv = T.script_args()
SINGLE = bool(argv) and argv[0] == "single"
rest = [a for a in argv if a not in ("single", "trace")]
PERCENT = int(rest[0]) if len(rest) > 0 else 10
SAMPLES = int(rest[1]) if len(rest) > 1 else 4

OUT = os.path.join(tempfile.gettempdir(), "mirage_determinism")
os.makedirs(OUT, exist_ok=True)
scene = bpy.context.scene
scene.render.engine = "MIRAGE"
scene.render.resolution_percentage = PERCENT
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
props = scene.mirage
props.samples = SAMPLES
props.use_adaptive_sampling = False
props.use_denoising = False


def render(tag, cold):
    if cold:
        engine.free_session()
    img, _ = T.render(scene, os.path.join(OUT, f"{tag}.exr"))
    return np.asarray(img, np.float64)


if SINGLE:
    render("single", True)
    print("DETERMINISM single render done")
    sys.exit(0)

if "trace" in argv:
    # What the exporter hands the core in two cold exports: each Session call's arguments,
    # hashed, compared in order and as a multiset.
    import ctypes
    import hashlib

    from mirage import core

    calls = []

    def digest(v):
        h = hashlib.sha1()
        if isinstance(v, np.ndarray):
            h.update(str(v.dtype).encode() + str(v.shape).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, (ctypes.Structure, ctypes.Array)):
            h.update(bytes(v))
        elif isinstance(v, (list, tuple)):
            for x in v:
                h.update(digest(x).encode())
        else:
            h.update(repr(v).encode())
        return h.hexdigest()[:12]

    meshes = []  # add_mesh arguments, to see how the differing ones differ

    def wrap(name, fn):
        def inner(self, *args, **kwargs):
            calls.append((name, digest(list(args) + sorted(kwargs.items()))))
            if name == "add_mesh":
                meshes.append([np.array(a, copy=True) if a is not None else None for a in args])
            return fn(self, *args, **kwargs)
        return inner

    skip = {"render", "render_samples", "get_pass", "denoise", "render_frame", "render_frame_pinned",
            "frame_stats", "stats", "close"}
    for name, fn in list(vars(core.Session).items()):
        if callable(fn) and not name.startswith("_") and name not in skip:
            setattr(core.Session, name, wrap(name, fn))
    streams, mesh_runs = [], []
    for tag in ("trace_a", "trace_b"):
        calls.clear()
        meshes.clear()
        render(tag, True)
        streams.append(list(calls))
        mesh_runs.append(list(meshes))
    # Pair meshes by triangle count and vertex count; report how pairs that differ differ.
    by_size = {}
    for m in mesh_runs[1]:
        by_size.setdefault((m[0].shape, m[1].shape), []).append(m)
    names = ("positions", "indices", "normals", "uvs", "materials")
    shown = 0
    for m in mesh_runs[0]:
        cands = by_size.get((m[0].shape, m[1].shape), [])
        if not cands or any(all(np.array_equal(x, y) if x is not None else y is None for x, y in zip(m, c))
                            for c in cands):
            continue
        c = min(cands, key=lambda c: float(np.abs(c[0] - m[0]).max()) if c[0].shape == m[0].shape else 1e30)
        parts = []
        for n, x, y in zip(names, m, c):
            if x is None or y is None or x.shape != y.shape:
                parts.append(f"{n} {'none' if x is None else x.shape}/{'none' if y is None else y.shape}")
                continue
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            if d.max() > 0:
                parts.append(f"{n} max {d.max():.2e} in {int((d > 0).sum())} of {d.size}")
        print(f"DETERMINISM mesh {m[0].shape[0]} verts {m[1].shape[0]} tris: " + "; ".join(parts))
        shown += 1
        if shown >= 12:
            break
    a, b = streams
    print(f"DETERMINISM trace: {len(a)} and {len(b)} calls")
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if first is not None:
        print(f"DETERMINISM trace: first difference at call {first}: {a[first]} vs {b[first]}")
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    only_a, only_b = ca - cb, cb - ca
    print(f"DETERMINISM trace: as multisets, {sum(only_a.values())} calls only in a, {sum(only_b.values())} only in b")
    for name in sorted({n for n, _ in list(only_a) + list(only_b)}):
        print(f"DETERMINISM trace:   {name}: a {sum(v for (n, _), v in only_a.items() if n == name)}, "
              f"b {sum(v for (n, _), v in only_b.items() if n == name)}")
    sys.exit(0)

images = {"cold_a": render("cold_a", True), "cold_b": render("cold_b", True), "cold_c": render("cold_c", True)}
images["warm_a"] = render("warm_a", False)
images["warm_b"] = render("warm_b", False)
names = list(images)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        d = np.abs(images[a] - images[b])[..., :3].max(2)
        ys, xs = np.nonzero(d > 0.0)
        where = ", ".join(f"({x},{y}) {d[y, x]:.1e}" for y, x in list(zip(ys, xs))[:6])
        print(f"DETERMINISM {a} vs {b}: {len(ys)} differing pixels of {d.size}, max {d.max():.2e}"
              f"{' at ' + where if len(ys) else ''}")
