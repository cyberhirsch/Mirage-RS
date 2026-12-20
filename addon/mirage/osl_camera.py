"""OSL camera shaders (Camera type Custom): the camera's .osl or .oso is compiled to
OptiX PTX by lib/osl/tlx_osl_camera.exe, a separate process because OSL links an
OpenImageIO that differs from Blender's. Results are cached by shader and parameters."""

import hashlib
import os
import subprocess
import tempfile

import bpy

from . import core

TOOL = os.path.join(core.LIB_DIR, "osl", "tlx_osl_camera.exe")
_CACHE_DIR = os.path.join(tempfile.gettempdir(), "mirage_osl")
_compiled = {}  # key -> (camera ptx, entry)
_shadeops = None


def available():
    return os.path.exists(TOOL)


def _compile_osl(source_path):
    """Blender's own OSL compiler (oslc, with Cycles' stdcycles.h); returns .oso text.
    Cached on disk by the source text."""
    import _cycles
    with open(source_path, "rb") as f:
        digest = hashlib.sha1(f.read()).hexdigest()
    out = os.path.join(_CACHE_DIR, digest + ".oso")
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            return f.read()
    if not _cycles.osl_compile(source_path, out):
        raise RuntimeError(f"OSL camera shader {source_path} does not compile; see the console")
    with open(out, encoding="utf-8") as f:
        return f.read()


def bytecode(cam):
    """The camera's shader as .oso text."""
    os.makedirs(_CACHE_DIR, exist_ok=True)
    if cam.custom_mode == "INTERNAL":
        if cam.custom_shader is None:
            raise RuntimeError("Custom camera has no shader text")
        source = cam.custom_shader.as_string()
        path = os.path.join(_CACHE_DIR, hashlib.sha1(source.encode()).hexdigest() + ".osl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(source)
        return _compile_osl(path)
    path = bpy.path.abspath(cam.custom_filepath, library=cam.library)
    if not os.path.exists(path):
        raise RuntimeError(f"Custom camera shader file {path} not found")
    if path.lower().endswith(".oso"):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return _compile_osl(path)


def _parameters(oso_text, cam):
    """Instance values as tlx_osl_camera's params.txt: the camera's Cycles properties
    (cam.cycles_custom) where set, the shader's defaults otherwise."""
    import oslquery
    path = os.path.join(_CACHE_DIR, hashlib.sha1(oso_text.encode()).hexdigest() + ".oso")
    with open(path, "w", encoding="utf-8") as f:
        f.write(oso_text)
    query = oslquery.OSLQuery(path)
    props = cam.cycles_custom
    lines = []
    for p in query.parameters:
        if p.isoutput or p.isclosure:
            continue
        t = p.type
        value = props[p.name] if p.name in props else p.value
        values = list(value) if hasattr(value, "__len__") and not isinstance(value, str) else [value]
        if t.basetype == t.basetype.STRING:
            lines.append(f"{p.name}\tstring\t{values[0]}")
        elif t.basetype == t.basetype.INT:
            lines.append(f"{p.name}\tint\t{int(values[0])}")
        elif t.basetype == t.basetype.FLOAT and t.aggregate == t.aggregate.SCALAR:
            lines.append(f"{p.name}\tfloat\t{float(values[0])!r}")
        elif t.basetype == t.basetype.FLOAT and t.aggregate == t.aggregate.VEC3:
            kind = {t.vecsemantics.COLOR: "color", t.vecsemantics.POINT: "point",
                    t.vecsemantics.NORMAL: "normal"}.get(t.vecsemantics, "vector")
            v = (values * 3)[:3] if len(values) == 1 else values[:3]
            lines.append(f"{p.name}\t{kind}\t" + " ".join(repr(float(x)) for x in v))
        else:
            raise RuntimeError(f"Camera shader parameter {p.name}: type {t} is not supported")
    return "\n".join(lines) + "\n"


def compile_camera(cam):
    """Returns (camera ptx, entry name, shadeops ptx, texture files) for the camera's
    shader; texture file k is what the shader's texture() slot k reads."""
    global _shadeops
    if not available():
        raise RuntimeError("OSL camera shaders need lib/osl/tlx_osl_camera.exe, which this build lacks")
    oso = bytecode(cam)
    params = _parameters(oso, cam)
    key = hashlib.sha1((oso + "\0" + params).encode()).hexdigest()
    work = os.path.join(_CACHE_DIR, key)
    outputs = ("camera.ptx", "entry.txt", "shadeops.ptx", "textures.txt")
    if key not in _compiled or _shadeops is None:
        # The work directory doubles as a disk cache: long lens shaders take seconds to compile.
        if not all(os.path.exists(os.path.join(work, n)) for n in outputs):
            os.makedirs(work, exist_ok=True)
            oso_path = os.path.join(work, "shader.oso")
            params_path = os.path.join(work, "params.txt")
            with open(oso_path, "w", encoding="utf-8") as f:
                f.write(oso)
            with open(params_path, "w", encoding="utf-8") as f:
                f.write(params)
            proc = subprocess.run([TOOL, oso_path, params_path, work], capture_output=True, text=True,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode != 0:
                raise RuntimeError("OSL camera shader: " + (proc.stderr.strip() or proc.stdout.strip()
                                                            or f"tlx_osl_camera failed ({proc.returncode})"))
        texts = []
        for n in outputs:
            with open(os.path.join(work, n), encoding="utf-8") as f:
                texts.append(f.read())
        ptx, entry, shadeops, textures = texts
        if _shadeops is None:
            _shadeops = shadeops
        _compiled[key] = (ptx, entry.strip(), tuple(line for line in textures.splitlines() if line))
    ptx, entry, textures = _compiled[key]
    return ptx, entry, _shadeops, textures


def sensor_size(cam, scene):
    """Sensor width and height in mm after Blender's sensor fit, as cam:sensor_size."""
    r = scene.render
    x = r.resolution_x * r.pixel_aspect_x
    y = r.resolution_y * r.pixel_aspect_y
    fit = cam.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if x >= y else "VERTICAL"
        size = cam.sensor_width
    else:
        size = cam.sensor_width if fit == "HORIZONTAL" else cam.sensor_height
    if fit == "HORIZONTAL":
        return size, size * y / x
    return size * x / y, size
