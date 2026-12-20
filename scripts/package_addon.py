"""Builds the add-on zip in dist/ from addon/mirage and its built lib/, for a private release.
Fails if a library that must not ship is in it, a stand-in has been replaced by the real thing, something
the tree builds is missing, the sources differ from the commit, or a library has no licence text.
Prints what the libraries say about their licences and what they import; that is a report, not a check.

    python scripts/package_addon.py VERSION [--dirty] [--no-licences]          e.g. 0.7.0-rc1

The zip is named mirage-VERSION-<commit>.zip, with -dirty when --dirty lets changed sources through.
--dirty and --no-licences are for test builds, not for a release. Nothing is uploaded."""
import os
import re
import shutil
import struct
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "addon", "mirage")
TEXTS = os.path.join(ROOT, "third_party_licenses")
# GPL or LGPL libraries of the OSL tool's dependencies: never in a closed-source zip (T-30, T-66).
FORBIDDEN = re.compile(r"x264|x265|openh264|rsvg|cairo|pango|gdk_pixbuf|gio-|glib-|gobject-|gmodule-|libxml2|"
                       r"aom\.|SvtAv1|dav1d|mp3lame|vorbis|opus|libde265|swresample|intl-|iconv|fribidi|"
                       r"harfbuzz|graphite2|pixman|fontconfig|libcrypto|libssl|lcms2", re.I)
# Stand-ins (core/tools/osl_stubs): these names are allowed only as these small files.
STAND_INS = {"avcodec-61.dll", "avformat-61.dll", "avutil-59.dll", "swscale-8.dll", "heif.dll", "raw.dll"}
STAND_IN_MAX = 64 * 1024
# Each library of lib/osl and its text in third_party_licenses/, as THIRD_PARTY_NOTICES.md lists them.
LICENCES = {
    r"oslexec|oslnoise|oslquery": "OpenShadingLanguage.txt", r"OpenImageIO": "OpenImageIO.txt",
    r"Iex|IlmThread|OpenEXR": "OpenEXR.txt", r"Imath": "Imath.txt", r"boost_": "Boost.txt", r"tbb": "oneTBB.txt",
    r"Lerc": "LERC.txt", r"freetype": "FreeType.txt", r"libpng": "libpng.txt", r"jpeg": "libjpeg-turbo.txt",
    r"tiff": "libtiff.txt", r"libwebp|libsharpyuv": "libwebp.txt", r"openjp2": "OpenJPEG.txt",
    r"openjph": "OpenJPH.txt", r"gif": "giflib.txt", r"deflate": "libdeflate.txt", r"pugixml": "pugixml.txt",
    r"liblzma": "liblzma.txt", r"zlib": "zlib.txt", r"zstd": "Zstandard.txt",
    r"msvcp|vcruntime": "MicrosoftVisualCpp.txt",
}
ALWAYS_TEXTS = {"LLVM.txt"}  # linked into oslexec
# Text that says something about a licence. A bare "GPL" also matches machine code.
LICENCE_STRINGS = re.compile(rb"--enable-gpl|--enable-nonfree|--enable-libx26[45]|GNU (Lesser )?General Public|"
                             rb"Free Software Foundation")
SYSTEM_DLL = re.compile(r"(?i)^(kernel32|user32|gdi32|advapi32|ws2_32|shell32|ole32|oleaut32|bcrypt|secur32|ntdll|"
                        r"shlwapi|comdlg32|psapi|dbghelp|dbgeng|cfgmgr32|version|winmm|crypt32|rpcrt4|userenv|"
                        r"ucrtbase|api-ms-win-.*|ext-ms-.*)\.dll$")


def built_files():
    """What CMakeLists.txt builds into lib/: every kernel, whichever branch this is, the core and the OSL tool."""
    cmake = open(os.path.join(ROOT, "CMakeLists.txt"), encoding="utf-8").read()
    files = [f"lib/{k}.ptx" for k in re.findall(r"add_library\(\w+ OBJECT core/kernels/(\w+)\.cu\)", cmake)]
    files += [f"lib/{c}.dll" for c in re.findall(r"add_library\((\w+) SHARED", cmake)]
    files += [f"lib/osl/{e}.exe" for e in re.findall(r"add_executable\((\w+)", cmake)]
    files += [f"lib/osl/{n}" for n in sorted(STAND_INS)]
    return files


def pe_imports(data):
    """The DLL names a PE file imports."""
    pe = struct.unpack_from("<I", data, 0x3c)[0]
    sections, opt_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    rva = struct.unpack_from("<I", data, opt + (112 if struct.unpack_from("<H", data, opt)[0] == 0x20b else 96) + 8)[0]
    table = [struct.unpack_from("<IIII", data, opt + opt_size + 40 * i + 8) for i in range(sections)]

    def offset(r):
        return next((r - va + raw for vs, va, rs, raw in table if va <= r < va + max(vs, rs)), None)

    names, at = [], offset(rva)
    while at is not None:
        name = struct.unpack_from("<I", data, at + 12)[0]
        if not name:
            break
        start = offset(name)
        names.append(data[start:data.index(b"\0", start)].decode("ascii", "replace"))
        at += 20
    return names


def content_report(folder):
    """A report: nothing found here says nothing about a statically linked licence."""
    present = {n.lower() for n in os.listdir(folder)}
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith((".dll", ".exe")):
            continue
        data = open(os.path.join(folder, name), "rb").read()
        strings = sorted({m.group(0).decode() for m in LICENCE_STRINGS.finditer(data)})
        missing = [i for i in pe_imports(data) if i.lower() not in present and not SYSTEM_DLL.match(i)]
        if strings or missing:
            print(f"report: {name}: licence strings {strings}, imports not beside it {missing}")
    print(f"report: read {os.path.basename(folder)}/")


args = [a for a in sys.argv[1:] if not a.startswith("--")]
flags = set(sys.argv[1:]) - set(args)
if len(args) != 1 or flags - {"--dirty", "--no-licences"}:
    sys.exit(__doc__)
version = args[0]
commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                        stdin=subprocess.DEVNULL, check=True).stdout.strip()
changed = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "addon", "core", "CMakeLists.txt",
                          "scripts/package_addon.py", "THIRD_PARTY_NOTICES.md", "third_party_licenses"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL, check=True).stdout
if changed and "--dirty" not in flags:
    sys.exit(f"package_addon: sources differ from {commit}, the zip would carry its name:\n{changed}")
if changed:
    commit += "-dirty"
dist = os.path.join(ROOT, "dist")
stage = os.path.join(dist, "stage", "mirage")
shutil.rmtree(os.path.join(dist, "stage"), ignore_errors=True)
shutil.copytree(SRC, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.exp", "*.lib", "*.pdb"))
shutil.copy(os.path.join(ROOT, "THIRD_PARTY_NOTICES.md"), stage)
if os.path.isdir(TEXTS):
    shutil.copytree(TEXTS, os.path.join(stage, "third_party_licenses"))

bad = [f"{rel}: built by this tree, missing" for rel in built_files() if not os.path.exists(os.path.join(stage, rel))]
for folder, _, files in os.walk(stage):
    for name in files:
        path = os.path.join(folder, name)
        if FORBIDDEN.search(name):
            bad.append(f"{name}: must not ship")
        elif name.lower() in STAND_INS and os.path.getsize(path) > STAND_IN_MAX:
            bad.append(f"{name}: {os.path.getsize(path)} bytes, the real library and not its stand-in")
osl = os.path.join(stage, "lib", "osl")
needed = set(ALWAYS_TEXTS)
for name in os.listdir(osl) if os.path.isdir(osl) else ():
    if name.lower().endswith(".dll") and name.lower() not in STAND_INS:
        text = next((t for pat, t in LICENCES.items() if re.match(pat, name, re.I)), None)
        if text:
            needed.add(text)
        else:
            bad.append(f"{name}: not in LICENCES")
absent = sorted(t for t in needed if not os.path.exists(os.path.join(TEXTS, t)))
if absent and "--no-licences" not in flags:
    bad.append("no licence text in third_party_licenses/: " + ", ".join(absent))
if bad:
    sys.exit("package_addon: " + "; ".join(bad))
content_report(osl)
content_report(os.path.join(stage, "lib"))

manifest = os.path.join(stage, "blender_manifest.toml")
text = open(manifest, encoding="utf-8").read()
text, n = re.subn(r'(?m)^version = ".*"$', f'version = "{version}"', text)
assert n == 1
open(manifest, "w", encoding="utf-8", newline="\n").write(text)

out = os.path.join(dist, f"mirage-{version}-{commit}.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for folder, _, files in os.walk(stage):
        for name in sorted(files):
            path = os.path.join(folder, name)
            z.write(path, os.path.relpath(path, stage).replace(os.sep, "/"))
print(f"{out}: {os.path.getsize(out) / 1e6:.1f} MB")
