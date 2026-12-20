"""T-30: the export lists of the stand-ins for OpenImageIO's video and raw readers, which the OSL
camera compiler links but never calls, and the DLLs that nothing needs once they are in.
Rerun when external/deps changes. Writes core/tools/osl_stubs/<dll>.def and removed.txt.

    python scripts/make_osl_stubs.py"""
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "addon", "mirage", "lib", "osl")
SEARCH = [os.path.join(ROOT, "external", "deps", "Library", "bin"), os.path.join(ROOT, "external", "osl", "bin"), LIB]
STUBS = ("avcodec-61.dll", "avformat-61.dll", "avutil-59.dll", "swscale-8.dll", "heif.dll", "raw.dll")
OUT = os.path.join(ROOT, "core", "tools", "osl_stubs")


def find(name):
    for d in SEARCH:
        for f in os.listdir(d):
            if f.lower() == name.lower():
                return os.path.join(d, f)


def imports(path):
    """{dll: [imported names]} from the PE import table; 64-bit images only."""
    b = open(path, "rb").read()
    pe = struct.unpack_from("<I", b, 0x3c)[0]
    n = struct.unpack_from("<H", b, pe + 6)[0]
    opt = struct.unpack_from("<H", b, pe + 20)[0]
    va = struct.unpack_from("<I", b, pe + 24 + 112 + 8)[0]
    sec = [struct.unpack_from("<IIII", b, pe + 24 + opt + i * 40 + 8) for i in range(n)]

    def off(rva):
        for vs, v, rs, r in sec:
            if v <= rva < v + max(vs, rs):
                return rva - v + r

    def text(p):
        return b[p:b.index(b"\0", p)].decode()

    out = {}
    if not va:
        return out
    p = off(va)
    while True:
        lookup, _, _, name, thunk = struct.unpack_from("<IIIII", b, p)
        if name == 0:
            return out
        names = out.setdefault(text(off(name)), [])
        q = off(lookup or thunk)
        while True:
            e = struct.unpack_from("<Q", b, q)[0]
            if e == 0:
                break
            if not e >> 63:  # by ordinal: only system DLLs do that here
                names.append(text(off(e & 0x7fffffff) + 2))
            q += 8
        p += 20


def closure(stubbed):
    """{dll lower: its imports}, from the tool, not following the stand-ins."""
    seen = {}
    stack = ["tlx_osl_camera.exe"]
    while stack:
        x = stack.pop()
        path = find(x)
        if x.lower() in seen or path is None:
            continue
        seen[x.lower()] = imports(path) if not (stubbed and x.lower() in STUBS) else {}
        stack += list(seen[x.lower()])
    return seen


full, kept = closure(False), closure(True)
os.makedirs(OUT, exist_ok=True)
for stub in STUBS:
    names = sorted({n for deps in kept.values() for d, ns in deps.items() if d.lower() == stub for n in ns})
    with open(os.path.join(OUT, stub[:-4] + ".def"), "w", newline="\n") as f:
        f.write(f"LIBRARY {stub}\nEXPORTS\n" + "".join(f"    {n}=tlx_osl_stub\n" for n in names))
    print(stub, len(names), "exports")
gone = sorted(os.path.basename(find(k)) for k in full if k not in kept)
with open(os.path.join(OUT, "removed.txt"), "w", newline="\n") as f:
    f.write("\n".join(gone) + "\n")
size = lambda ks: sum(os.path.getsize(find(k)) for k in ks if find(k)) / 1e6
print(f"{len(full)} files {size(full):.0f} MB; removed {len(gone)}, left {len(kept)} files with stand-ins counted as the originals, "
      f"{size(k for k in kept if k not in STUBS):.0f} MB without them")
