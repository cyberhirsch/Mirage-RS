"""Burn-in for comparison images (T-81): a corner strip with the render time, graphics card,
engine and commit, written into each panel; a Cycles panel carries no Mirage commit. No bpy needed.

    lines = info_lines("Cycles", 8.81)
    img = burn(img, lines)   # img: float RGB, rows bottom-up (Blender pixel order)

The commit comes from TLX_COMMIT if set (gpuq jobs, whose mirror has no .git), else git;
"+mod" marks uncommitted changes under core/ or addon/."""

import os
import subprocess
import textwrap

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 5x7 glyphs, one 5-bit row per entry; lower case is drawn as upper case.
_GLYPHS = {
    "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110", "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111", "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111", "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110", "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001", "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110", "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101", "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110", "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010", "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100", "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000", ".": "00000 00000 00000 00000 00000 01100 01100",
    ",": "00000 00000 00000 00000 01100 00100 01000", ":": "00000 01100 01100 00000 01100 01100 00000",
    "-": "00000 00000 00000 11111 00000 00000 00000", "+": "00000 00100 00100 11111 00100 00100 00000",
    "/": "00001 00010 00010 00100 01000 01000 10000", "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000", "%": "11000 11001 00010 00100 01000 10011 00011",
    "=": "00000 00000 11111 00000 11111 00000 00000", "_": "00000 00000 00000 00000 00000 00000 11111",
    "|": "00100 00100 00100 00100 00100 00100 00100", "?": "01110 10001 00001 00010 00100 00000 00100",
}
_BITMAPS = {c: np.array([[b == "1" for b in row] for row in g.split()], dtype=bool) for c, g in _GLYPHS.items()}

_gpu = None


def gpu_name():
    global _gpu
    if _gpu is None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL)
            _gpu = out.stdout.strip().splitlines()[0].strip() if out.returncode == 0 and out.stdout.strip() else ""
        except (OSError, subprocess.SubprocessError):
            _gpu = ""
        _gpu = _gpu or "unknown GPU"
    return _gpu


_commit = None


def commit():
    global _commit
    if _commit is None:
        _commit = os.environ.get("TLX_COMMIT", "")
        if not _commit:
            try:
                git = ["git", "-C", ROOT]
                kw = dict(capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL)
                head = subprocess.run(git + ["rev-parse", "--short=7", "HEAD"], **kw)
                if head.returncode == 0:
                    dirty = subprocess.run(git + ["status", "--porcelain", "--", "core", "addon"], **kw)
                    _commit = head.stdout.strip() + ("+mod" if dirty.stdout.strip() else "")
            except (OSError, subprocess.SubprocessError):
                pass
        _commit = _commit or "unknown commit"
    return _commit


def info_lines(engine, seconds=None, extra=None):
    """The strip's lines: engine and time, graphics card, commit unless the engine is Cycles (and extra, if given)."""
    first = engine if seconds is None else f"{engine}  {seconds:.2f} s"
    return [first, gpu_name()] + ([] if engine.startswith("Cycles") else [commit()]) + ([extra] if extra else [])


def burn(img, lines, scale=None):
    """A copy of img (float RGB, rows bottom-up) with lines in white on a dark strip at the
    top left corner. scale: glyph pixel size, by default 1 below 300 rows, else 2+."""
    out = np.array(img, dtype=np.float64, copy=True)
    h, w = out.shape[:2]
    s = scale or max(1, h // 300 + (1 if h >= 300 else 0))
    pad, lh = 2 * s, 9 * s
    # A line wider than the panel wraps: the time at its end must always show.
    fit = max(1, (w - 2 * pad) // (6 * s))
    lines = [part for t in lines for part in (textwrap.wrap(t, fit) or [""])]
    text_w = max(len(t) for t in lines) * 6 * s
    box_w, box_h = min(w, text_w + 2 * pad), min(h, len(lines) * lh + 2 * pad - 2 * s)
    top = out[::-1]  # a view with row 0 at the top of the picture
    top[:box_h, :box_w, :3] *= 0.15
    for i, text in enumerate(lines):
        y0 = pad + i * lh
        for j, ch in enumerate(text.upper()):
            g = _BITMAPS.get(ch, _BITMAPS["?"])
            x0 = pad + j * 6 * s
            if x0 + 5 * s > box_w or y0 + 7 * s > box_h:
                break
            big = np.kron(g, np.ones((s, s), dtype=bool))
            region = top[y0:y0 + 7 * s, x0:x0 + 5 * s, :3]
            region[big] = 1.0
    return out


def save_png(images, path):
    """Panels side by side as an sRGB PNG (each already burned in); needs Blender's bpy."""
    import bpy
    strip = np.concatenate(images, axis=1)
    h, w, _ = strip.shape
    c = np.clip(strip, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    rgba = np.concatenate([srgb, np.ones((h, w, 1))], axis=2)
    img = bpy.data.images.new("burnin", w, h, alpha=False)
    img.pixels.foreach_set(rgba.astype(np.float32).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
