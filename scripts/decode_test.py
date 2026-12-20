"""T-53: the threaded image decoder (export._prepare, OpenImageIO) gives the same upload
pixels as reading the file through Blender (image.pixels, _associate, _upload_type), for
every image file the .blend uses that it accepts; reports the files it leaves to Blender.
CPU only (no render, no GPU):

    blender -b scene.blend --python scripts/decode_test.py -- [texture_limit]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
LIMIT = int(argv[0]) if argv else 1024
T.register_addon()
from mirage import export  # noqa: E402


def through_blender(path, image):
    img = bpy.data.images.load(path, check_existing=False)
    try:
        img.colorspace_settings.name = image.colorspace_settings.name
        img.alpha_mode = image.alpha_mode
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        export._associate(px.reshape(-1, 4), image, img.is_float)
        return export._upload_type(px.reshape(h, w, 4), img.is_float, LIMIT)
    finally:
        bpy.data.images.remove(img)


ok, seen, left = True, set(), []
for image in list(bpy.data.images):
    if image.source not in ("FILE", "TILED") or image.packed_file is not None:
        continue
    if image.source == "TILED":
        files = list((export._tile_files(image) or {}).values())
    else:
        files = [bpy.path.abspath(image.filepath, library=image.library)]
    for path in files:
        key = (path, export._space(image), image.alpha_mode)
        if key in seen or not os.path.exists(path):
            continue
        seen.add(key)
        mine = export._prepare(path, export._space(image), image.alpha_mode, LIMIT)
        if mine is None:
            left.append(os.path.basename(path))
            continue
        ref = through_blender(path, image)
        if mine.dtype != ref.dtype or mine.shape != ref.shape:
            print(f"FAIL {os.path.basename(path)}: {mine.dtype} {mine.shape} vs Blender {ref.dtype} {ref.shape}")
            ok = False
            continue
        a, b = mine.astype(np.float32), ref.astype(np.float32)
        d = np.where(a == b, 0.0, np.abs(a - b))  # equal infinities (HDR overflow in float16) count as equal
        # bytes: rounding may differ by one level; float16: by about one ulp
        limit = 1.0 if mine.dtype == np.uint8 else 2e-3 * max(1.0, float(np.abs(b[np.isfinite(b)]).max(initial=0.0)))
        good = float(d.max()) <= limit
        ok &= good
        if not good or "-v" in argv:
            print(f"{'PASS' if good else 'FAIL'} {os.path.basename(path)} ({key[1]}, {key[2]}, {mine.dtype}): "
                  f"max diff {float(d.max()):.4g}, mean {float(d.mean()):.3g}")
print(f"DECODE {len(seen) - len(left)} files decoded in threads match Blender's read; "
      f"{len(left)} left to Blender: {', '.join(sorted(set(left)))}")
print("PASS" if ok else "FAIL")
