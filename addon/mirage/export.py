"""Depsgraph -> core scene: meshes, instances, materials, textures, lights, world, camera.

Meshes, textures and the environment map persist in the core between renders.
A final render reads them again, hashes the arrays and uploads only what changed,
so the GPU structures of unchanged geometry are kept from frame to frame. The
viewport also passes the depsgraph's Changes, and objects and images it does not
list are taken from the cache without reading them at all."""

import hashlib
import math
import os
import re
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from . import caps, core, curves, decals, nodes, osl_camera, strokes
from . import volume as vdb_io

try:
    import OpenImageIO as oiio  # bundled with Blender
except ImportError:
    oiio = None

GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"}
MAGENTA = (1.0, 0.0, 1.0)  # marks anything not translated yet

# Light units measured against Cycles in Blender 5.2 (scripts/cycles_light_units.py):
# point/spot intensity = P / (4 pi) W/sr; sun irradiance = strength; area radiance =
# P / (pi A) with Normalize on, P / pi with it off.
SUN_WEIGHT_AREA = math.pi * 10.0 ** 2  # sun sampling weight as if lighting a 10 m disc
NO_NEE_TRIANGLES = 50000  # more emissive triangles than this of node-driven strength: no NEE


def _luminance(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


class Warnings:
    """Collects one message per unsupported feature for the render report."""

    def __init__(self):
        self.messages = []

    def add(self, message):
        if message not in self.messages:
            self.messages.append(message)


def _digest(*arrays):
    """Identity of arrays for the reuse caches: CRC-32 and Adler-32 of each, 64 bits, with
    dtypes and shapes. Not cryptographic; it only has to tell an edited mesh from an
    unchanged one. In Blender's Python they run at 3.7 and 2.3 GB/s, BLAKE2b at 0.6 and
    SHA-256 at 0.07, and a big mesh's arrays are hashed on every export."""
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        if a is None:
            h.update(b"-")
        else:
            a = np.ascontiguousarray(a)
            h.update(str((a.dtype, a.shape)).encode())
            h.update(zlib.crc32(a.data).to_bytes(4, "little") + zlib.adler32(a.data).to_bytes(4, "little"))
    return h.digest()


class Changes:
    """Objects whose geometry changed and images that changed since the last export,
    as original-datablock addresses. Passing None to export_scene reads everything."""

    def __init__(self, new_depsgraph=False):
        self.objects = set()
        self.images = set()
        # The changes span depsgraphs (final renders): evaluated addresses of the last
        # export may now belong to other data, so only original addresses count.
        self.new_depsgraph = new_depsgraph
        self.everything = False  # an update that may change any object's render geometry

    @classmethod
    def from_updates(cls, depsgraph):
        changes = cls()
        changes.add(depsgraph)
        return changes

    def add(self, depsgraph):
        """Adds a depsgraph's updates (final renders collect them between renders)."""
        for update in depsgraph.updates:
            data = update.id
            if isinstance(data, bpy.types.Object):
                if update.is_updated_geometry:
                    self.objects.add(data.original.as_pointer())
            elif isinstance(data, bpy.types.Image):
                self.images.add(data.original.as_pointer())
            elif self.new_depsgraph and not isinstance(data, _KNOWN_IDS):
                self.everything = True


# Updates that change no render geometry beyond what object updates say: shading (read
# again by every export), collections and the scene (render-only settings are compared
# separately), and object data (its objects get geometry updates).
_KNOWN_IDS = (bpy.types.Material, bpy.types.ShaderNodeTree, bpy.types.World, bpy.types.Light,
              bpy.types.Camera, bpy.types.Scene, bpy.types.Collection, bpy.types.Mesh, bpy.types.Curve,
              bpy.types.MetaBall)


def _as_float3(v):
    """A property value as three floats, or None."""
    if isinstance(v, bool):
        v = float(v)
    if isinstance(v, (int, float)):
        return (float(v),) * 3
    try:
        vals = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    if not vals:
        return None
    return tuple((vals + [0.0, 0.0])[:3]) if len(vals) >= 2 else (vals[0],) * 3


def _object_attribute(obj, name):
    """The Attribute node's Object value of name for obj, as Cycles looks it up: an RNA
    path of the object, its custom property, then the same on its data; 0 if none."""
    for src in (obj, obj.original, obj.data):
        if src is None:
            continue
        for get in (lambda: src.path_resolve(name), lambda: src[name]):
            try:
                v = _as_float3(get())
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            if v is not None:
                return v
    return (0.0, 0.0, 0.0)


def _texture_space(obj):
    """Generated texture space as (low corner xyz, 0, 1 / size xyz, 0): Cycles maps a mesh's
    undeformed positions through its texture space (auto: the original mesh's bounds) to
    (p - location) / (2 size) + 0.5."""
    data = obj.original.data
    if data is None or not hasattr(data, "texspace_location"):
        data = obj.data if obj.data is not None and hasattr(obj.data, "texspace_location") else None
    if data is None:
        return (-1.0, -1.0, -1.0, 0.0, 0.5, 0.5, 0.5, 0.0)
    loc, size = data.texspace_location, data.texspace_size
    inv = [0.5 / s if s != 0.0 else 0.0 for s in size]
    return (loc[0] - size[0], loc[1] - size[1], loc[2] - size[2], 0.0, inv[0], inv[1], inv[2], 0.0)


def _modifier_signature(obj):
    """The settings of an original object's modifiers. Render-only ones (a Render level)
    send the viewport's depsgraph no geometry update, so final renders compare these."""
    sig = []
    for m in obj.modifiers:
        for p in m.bl_rna.properties:
            if p.type == "COLLECTION" or p.identifier == "rna_type":
                continue
            v = getattr(m, p.identifier, None)
            if p.type == "POINTER":
                v = v.as_pointer() if v is not None else 0
            elif getattr(p, "is_array", False):
                v = tuple(v)
            elif isinstance(v, set):  # an enum flag property; a set cannot be part of a key
                v = tuple(sorted(v))
            sig.append(v)
    return tuple(sig)


def _unchanged(changes, kind, datablock):
    return changes is not None and datablock.original.as_pointer() not in getattr(changes, kind)


def _image_stamp(image):
    """What an image's pixels follow from, without reading them: its file (path, time and
    size) or its packed data, with the read settings. None when that is not enough
    (edited in Blender, generated, a movie or sequence, a missing file)."""
    image = image.original
    if image.is_dirty or image.source not in {"FILE", "TILED"}:
        return None
    read = (image.colorspace_settings.name, image.alpha_mode, image.use_half_precision)
    if image.packed_file is not None:
        return ("packed", image.packed_file.size, zlib.crc32(image.packed_file.data)) + read
    path = bpy.path.abspath(image.filepath, library=image.library)
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (path, st.st_mtime_ns, st.st_size) + read


class SceneCache:
    """What the core holds from earlier renders of this session: content digest -> id.
    Keyed by content, not by datablock: evaluated datablocks get new addresses
    whenever the depsgraph is rebuilt, and identical content can share one upload."""

    def __init__(self):
        self.meshes = {}
        self.textures = {}
        self.environment = None  # digest of the uploaded map, or None
        # Material ids stay fixed per material, so cached meshes keep valid triangle ids.
        self.material_ids = {}  # original material address -> id
        # Lookups that let an incremental export skip reading unchanged data.
        self.geometry = {}  # (evaluated data, slot materials) -> _Geometry or _NO_GEOMETRY
        self.geometry_by_object = {}  # (original object, original data, materials) -> _Geometry
        self.image_digests = {}  # (image, interpolation, extension) -> texture digest
        self.image_stamps = {}   # (_image_stamp, interpolation, extension, limit) -> texture digest
        self.atlas_digests = {}  # (UDIM tile files and times, read settings) -> texture digest
        self.environment_pixels = None  # (image, width, height, pixel digest)
        self.environment_source = None  # the same for the map the session holds, None for a baked one or none
        self.signature = None  # digest of everything but meshes and the camera
        # Materials, lights and world: a change drops the real-time history.
        self.shading_signature = None
        # Refits: (original object, materials) -> (digest, topology digest) of its last mesh.
        self.mesh_keys = {}
        self.camera_shader = None  # (ptx, entry, shadeops) set in the core, or None

    @staticmethod
    def of(session):
        cache = getattr(session, "mirage_cache", None)
        if cache is None:
            cache = session.mirage_cache = SceneCache()
        return cache


class _Reuse:
    """One render's view of a SceneCache table: ids kept or uploaded this render."""

    def __init__(self, table, remove):
        self.table = table
        self.remove = remove
        self.used = set()
        self.uploaded = 0
        self.reused = 0

    def get(self, digest, upload):
        item_id = self.table.get(digest)
        if item_id is None:
            item_id = self.table[digest] = upload()
            self.uploaded += 1
        elif digest not in self.used:
            self.reused += 1
        self.used.add(digest)
        return item_id

    def drop_unused(self):
        for digest in [d for d in self.table if d not in self.used]:
            self.remove(self.table.pop(digest))


# --- Node helpers ---------------------------------------------------------------

def _output_node(tree, kind):
    outputs = [n for n in tree.nodes if n.type == kind and getattr(n, "is_active_output", True)]
    for n in outputs:
        if getattr(n, "target", "ALL") in {"ALL", "CYCLES"}:
            return n
    return outputs[0] if outputs else None


# --- Textures -------------------------------------------------------------------

def texture_limit(depsgraph):
    """Cycles' Simplify texture limit for this render (0 = none): the largest image side."""
    scene = depsgraph.scene
    cycles = getattr(scene, "cycles", None)
    if not scene.render.use_simplify or cycles is None:
        return 0
    value = cycles.texture_limit_render if depsgraph.mode == "RENDER" else cycles.texture_limit
    return 0 if value == "OFF" else int(value)


def _area_resample_axis(px, n_out, axis):
    """px averaged over n_out equal boxes along axis, from cumulative sums: O(size)."""
    n_in = px.shape[axis]
    if n_in % n_out == 0:  # whole factor: plain box average, as f strided adds (fast in numpy)
        f = n_in // n_out
        index = [slice(None)] * px.ndim
        index[axis] = slice(0, None, f)
        out = px[tuple(index)].astype(np.float32)
        for k in range(1, f):
            index[axis] = slice(k, None, f)
            out += px[tuple(index)]
        out *= np.float32(1 / f)
        return out
    c = np.concatenate([np.zeros_like(np.take(px, [0], axis)), np.cumsum(px, axis, dtype=np.float64)], axis)
    edges = np.arange(n_out + 1) * (n_in / n_out)
    lo = np.minimum(edges.astype(np.int64), n_in - 1)
    frac = (edges - lo).reshape((-1,) + (1,) * (px.ndim - axis - 1))
    integral = np.take(c, lo, axis) * (1 - frac) + np.take(c, lo + 1, axis) * frac
    return (np.diff(integral, axis=axis) * (n_out / n_in)).astype(np.float32)


def _box_resample(px, fh, fw):
    """px (h, w, c) averaged over whole fh x fw boxes, as float32: rows first, as adds of
    contiguous slabs, so the strided column pass reads an fh times smaller image."""
    h, w, c = px.shape
    rows = px.reshape(h // fh, fh, w, c)
    s = rows[:, 0].astype(np.float32)
    for k in range(1, fh):
        s += rows[:, k]
    cols = s.reshape(h // fh, w // fw, fw, c)
    out = cols[:, :, 0].copy()
    for k in range(1, fw):
        out += cols[:, :, k]
    out *= np.float32(1 / (fh * fw))
    return out


def _area_resample(px, height, width):
    """px (h, w, 4) averaged over boxes to (height, width, 4)."""
    h, w = px.shape[:2]
    if h % height == 0 and w % width == 0:  # whole factors (power-of-two textures): twice as fast
        return _box_resample(px, h // height, w // width)
    return _area_resample_axis(_area_resample_axis(px, width, 1), height, 0)


LINEAR_SPACES = {"Non-Color", "Linear Rec.709", "Linear", "Raw"}
if oiio is not None:
    _UNASSOCIATED = oiio.ImageSpec()  # read alpha images as stored, not premultiplied
    _UNASSOCIATED.attribute("oiio:UnassociatedAlpha", 1)
# Files decoded at once (the Captain, T-53: 16): half the cores at most, the rest left free.
DECODE_THREADS = int(os.environ.get("TLX_DECODE_THREADS", 0)) or max(2, min(16, (os.cpu_count() or 8) // 2))
# On-disk cache of upload-ready texture pixels (T-53), keyed by file, its size and time and
# the read settings; the least recently used files go past TLX_TEXTURE_CACHE_GB (4: the
# shed needs 2.8).
# TLX_TEXTURE_CACHE=0 turns it off.
TEXTURE_CACHE = os.environ.get("TLX_TEXTURE_CACHE") or os.path.join(tempfile.gettempdir(), "mirage_textures")
TEXTURE_CACHE_BYTES = float(os.environ.get("TLX_TEXTURE_CACHE_GB", 4)) * 2 ** 30
_CACHE_VERSION = 2


def _decode_file(path, colorspace, alpha_mode, keep_encoded=False):
    """An image file's pixels as Blender's image.pixels holds them, (h, w, 4) bottom-up:
    uint8 for 8-bit files (stored values, as Blender keeps byte images), float32 scene
    linear for deeper ones. Read with OpenImageIO, which releases the GIL, so several
    files decode at once. None where this could differ from Blender's own read (colour
    spaces other than sRGB and linear, unknown formats, alpha cases not measured).

    keep_encoded: 16-bit sRGB files as Cycles' texture holds them instead, uint16 stored
    values, Straight colour premultiplied in them, decoded only after filtering
    (straight_alpha_test: filtered steps and colour with Alpha unused match only so).

    Alpha, as measured against Blender's image.pixels (T-53, the shed's 19 alpha images,
    all exact): read unassociated (OpenImageIO would premultiply PNG colour); 8-bit
    Straight kept as stored; deeper Straight colour linearised, then premultiplied
    (Blender's float buffers); Alpha None: colour as stored, alpha 1. Not measured, so
    left to Blender: EXR with alpha, 8-bit other than Straight, data (Non-Color) images
    whose alpha is not all 1."""
    if oiio is None:
        return None
    inp = oiio.ImageInput.open(path, _UNASSOCIATED)
    if inp is None:
        return None
    try:
        spec = inp.spec()
        ch, fmt = spec.nchannels, spec.format.basetype
        if ch not in (1, 2, 3, 4) or spec.depth > 1 or spec.width * spec.height == 0:
            return None
        if fmt == oiio.UINT8:
            is_float = False
        elif fmt in (oiio.UINT16, oiio.HALF, oiio.FLOAT):
            is_float = True
        else:
            return None
        if ch in (2, 4) and (alpha_mode not in ("STRAIGHT", "NONE") or path.lower().endswith(".exr")
                             or (fmt == oiio.UINT8 and alpha_mode != "STRAIGHT")):
            return None
        linear = colorspace in LINEAR_SPACES
        if not linear and colorspace != "sRGB":
            return None
        wide = fmt == oiio.UINT16
        px = inp.read_image(0, 0, 0, ch, "uint16" if wide else "float" if is_float else "uint8")
    finally:
        inp.close()
    if px is None:
        return None
    px = np.asarray(px).reshape(spec.height, spec.width, ch)[::-1]
    alpha = px[..., -1].copy() if ch in (2, 4) else None  # stored alpha: never colour-converted
    if wide and not linear and keep_encoded:
        out = np.empty((spec.height, spec.width, 4), np.uint16)
        out[..., :3] = px[..., :1] if ch in (1, 2) else px[..., :3]
        if ch in (2, 4) and alpha_mode == "STRAIGHT":
            out[..., 3] = alpha
            out[..., :3] = np.round(out[..., :3] * (alpha[..., None] / np.float32(65535)))
        else:
            out[..., 3] = 65535
        return out
    if wide:  # through a table: 16-bit values to linear floats
        px = (_SRGB16 if not linear else _LINEAR16)[px]
    elif is_float and not linear:
        px = np.where(px <= 0.04045, px / 12.92, np.power((np.maximum(px, 0) + 0.055) / 1.055, 2.4))
    out = np.empty((spec.height, spec.width, 4), np.uint8 if not is_float else np.float32)
    gray = ch in (1, 2)
    out[..., :3] = px[..., :1] if gray else px[..., :3]
    if ch in (2, 4) and alpha_mode == "STRAIGHT":
        out[..., 3] = _LINEAR16[alpha] if wide else alpha
        if is_float and colorspace == "Non-Color":
            if (out[..., 3] < 1).any():  # premultiplied or not: not measured
                return None
        elif is_float and colorspace == "sRGB":
            out[..., :3] *= out[..., 3:]
        elif is_float:
            return None
    else:
        out[..., 3] = 1 if is_float else 255
    return out


_LINEAR16 = (np.arange(65536) / 65535).astype(np.float32)
_SRGB16 = np.where(_LINEAR16 <= 0.04045, _LINEAR16 / 12.92,
                   ((_LINEAR16.astype(np.float64) + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _float_type(px):
    """Float pixels as float16, or float32 if a value would not fit: from 65520 up float16
    holds inf, and an unclipped sun is that bright."""
    return px.astype(np.float32 if max(px.max(), -px.min()) >= 65520.0 else np.float16)


def _prepare(path, colorspace, alpha_mode, limit):
    """Upload-ready pixels of an image file (a worker thread's job): uint8, uint16 (16-bit
    sRGB, encoded) or _float_type, scaled to the Simplify limit. None if _decode_file cannot
    read it as Blender would."""
    px = _decode_file(path, colorspace, alpha_mode, keep_encoded=True)
    if px is None:
        return None
    if px.dtype == np.uint16:
        if limit and max(px.shape[:2]) > limit:
            px = np.round(np.clip(_limited(px.astype(np.float32), limit), 0, 65535)).astype(np.uint16)
        return px
    if px.dtype == np.uint8 and alpha_mode == "STRAIGHT" and colorspace != "Non-Color" and (px[..., 3] < 255).any():
        px = _premultiplied_bytes(px)
    if px.dtype == np.uint8:
        if limit and max(px.shape[:2]) > limit:
            px = _limited(px, limit)
            px += 0.5
            px = px.astype(np.uint8)
        return px
    return _float_type(_limited(px, limit))


def _cache_path(path, colorspace, alpha_mode, limit):
    if TEXTURE_CACHE == "0":
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|{colorspace}|{alpha_mode}|{limit}|{_CACHE_VERSION}"
    return os.path.join(TEXTURE_CACHE, hashlib.sha1(key.encode()).hexdigest() + ".npy")


def _prepare_cached(path, colorspace, alpha_mode, limit):
    """_prepare through the disk cache: a hit is read back as written, a miss is decoded
    and stored (written aside, then renamed, so a reader never sees half a file)."""
    cached = _cache_path(path, colorspace, alpha_mode, limit)
    if cached is not None and os.path.exists(cached):
        try:
            px = np.load(cached)
            os.utime(cached)  # recently used
            return px
        except (OSError, ValueError):
            pass
    px = _prepare(path, colorspace, alpha_mode, limit)
    if px is not None and cached is not None:
        try:
            os.makedirs(TEXTURE_CACHE, exist_ok=True)
            part = f"{cached}.{os.getpid()}.{id(px)}.part"
            with open(part, "wb") as f:
                np.save(f, px)
            os.replace(part, cached)
        except OSError:
            pass
    return px


def _trim_cache():
    """Least recently used cache files removed until the cache fits TEXTURE_CACHE_BYTES."""
    if TEXTURE_CACHE == "0" or not os.path.isdir(TEXTURE_CACHE):
        return
    files = []
    for e in os.scandir(TEXTURE_CACHE):
        if e.name.endswith(".npy"):
            st = e.stat()
            files.append((st.st_mtime, st.st_size, e.path))
    total = sum(f[1] for f in files)
    for _, size, path in sorted(files):
        if total <= TEXTURE_CACHE_BYTES:
            break
        try:
            os.remove(path)
            total -= size
        except OSError:
            pass


class _Loader:
    """Image files decoded in DECODE_THREADS worker threads, a few ahead of the export,
    in the order they were planned. A file asked for out of turn is read on the spot;
    planned files the export has passed are dropped (their node was not used)."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(DECODE_THREADS) if oiio is not None else None
        self.window = 2 * DECODE_THREADS  # results waiting at most: bounds the memory
        self.plan = []
        self.order = {}  # job -> its place in the plan
        self.next = 0
        self.jobs = {}
        self.done = set()

    def add(self, job):
        if self.pool is not None and job not in self.order:
            self.order[job] = len(self.plan)
            self.plan.append(job)

    def start(self):
        while self.pool is not None and len(self.jobs) < self.window and self.next < len(self.plan):
            job = self.plan[self.next]
            self.next += 1
            if job not in self.done and job not in self.jobs:
                self.jobs[job] = self.pool.submit(_prepare_cached, *job)

    def take(self, job):
        """_prepare(*job), from a worker if it was planned."""
        if self.pool is None:
            return None
        self.done.add(job)
        future = self.jobs.pop(job, None)
        place = self.order.get(job)
        if place is not None:  # skip and drop what the export has passed, with some slack
            self.next = max(self.next, place + 1)
            for passed in [j for j in self.jobs if self.order[j] < place - DECODE_THREADS]:
                self.jobs.pop(passed).cancel()
        try:
            result = future.result() if future is not None else _prepare_cached(*job)
        except Exception:  # Blender's own read follows
            result = None
        self.start()
        return result

    def close(self):
        if self.pool is not None:
            for future in self.jobs.values():
                future.cancel()
            self.jobs.clear()
            self.pool.shutdown(wait=True)
            self.pool = None
            _trim_cache()


def _file_is_float(path, image):
    """Whether Blender holds the file as floats (deeper than 8 bits), from its header
    alone: image.is_float would decode the whole file."""
    inp = oiio.ImageInput.open(path) if oiio is not None else None
    if inp is None:
        return image.is_float
    try:
        return inp.spec().format.basetype != oiio.UINT8
    finally:
        inp.close()


def _space(image):
    cs = image.colorspace_settings
    return "Non-Color" if cs.is_data else cs.name


def _tile_files(image):
    """{tile number: file path} of a UDIM image, None if a tile file is missing."""
    path = bpy.path.abspath(image.filepath, library=image.library)
    files = {}
    for n in [t.number for t in image.tiles]:
        if "<UDIM>" in path:
            tile_path = path.replace("<UDIM>", str(n))
        else:  # name.1001.png: the tile number is the last four-digit group
            tile_path = re.sub(r"1\d{3}(?=\D*$)", str(n), path)
        if not os.path.exists(tile_path):
            return None
        files[n] = tile_path
    return files


def _associated(image):
    """Whether an image's texture holds colour premultiplied by alpha, as Cycles keeps
    Straight and Premultiplied colour images (data images stay as stored)."""
    cs = image.colorspace_settings
    return image.alpha_mode in {"STRAIGHT", "PREMUL"} and not (cs.is_data or cs.name == "Non-Color")


def _divides(node):
    """Whether lookups divide the colour by alpha: Cycles does so only where the node's
    Alpha output is used, and returns the premultiplied colour otherwise."""
    return node is not None and node.image is not None and _associated(node.image) and "Alpha" in node.outputs and node.outputs["Alpha"].is_linked


def _premultiplied_bytes(px):
    """Stored bytes (..., 4) with the colour premultiplied by alpha in them, truncated as
    Cycles' byte textures hold it (c * a // 255; straight_alpha_test)."""
    out = px.astype(np.uint32)
    out[..., :3] = out[..., :3] * out[..., 3:] // 255
    return out.astype(np.uint8)


def _wide_srgb(image):
    """Whether Blender holds an image as float pixels that Cycles keeps as 16-bit stored
    values (sRGB PNG or TIFF): its texture is then encoded (_encoded16)."""
    return (image.is_float and image.colorspace_settings.name == "sRGB" and image.file_format in {"PNG", "TIFF"}
            and image.alpha_mode in {"STRAIGHT", "NONE"})


def _wide_file(path, image):
    """_wide_srgb from a file's header, for UDIM tiles (whose image reports neither depth
    nor format before it is loaded)."""
    if (oiio is None or image.colorspace_settings.name != "sRGB" or image.alpha_mode not in {"STRAIGHT", "NONE"}
            or not path.lower().endswith((".png", ".tif", ".tiff"))):
        return False
    inp = oiio.ImageInput.open(path)
    if inp is None:
        return False
    try:
        return inp.spec().format.basetype == oiio.UINT16
    finally:
        inp.close()


def _encoded16(px):
    """Blender's float pixels of such an image, lin(c) * a, as uint16 stored values with the
    colour premultiplied in them, c * a (see _decode_file's keep_encoded). px: (n, 4)."""
    a = px[:, 3:4]
    c = np.divide(px[:, :3], a, out=np.zeros_like(px[:, :3]), where=a > 0)
    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)
    out = np.empty(px.shape, np.uint16)
    out[:, :3] = np.round(np.clip(c * a, 0, 1) * 65535)
    out[:, 3:] = np.round(np.clip(a, 0, 1) * 65535)
    return out


def _associate(px, image, is_float):
    """Blender's pixels premultiplied by alpha, in place, where Cycles' texture holds them
    so. Blender hands out straight colour of byte images in both alpha modes (a
    Premultiplied file's colour divided) but already premultiplied float pixels. px: (n, 4)."""
    if _associated(image) and not is_float:
        b = np.round(px * 255.0).astype(np.uint32)  # the stored bytes
        px[:, :3] = (b[:, :3] * b[:, 3:4] // 255) * np.float32(1 / 255)  # truncated (_premultiplied_bytes)


def _upload_type(px, is_float, limit):
    """Blender's float32 pixels (h, w, 4) scaled to the limit, as uint8 or _float_type."""
    px = _limited(px, limit)
    return _float_type(px) if is_float else _to_bytes(px.reshape(-1)).reshape(px.shape)


def _to_bytes(px):
    """float pixels 0..1 (overwritten) -> uint8, rounded."""
    np.multiply(px, 255.0, out=px)
    np.add(px, 0.5, out=px)
    np.clip(px, 0, 255, out=px)
    return px.astype(np.uint8)


def _limited(px, limit):
    """px (h, w, 4) scaled down, keeping its aspect, to at most limit pixels a side."""
    h, w = px.shape[:2]
    if not limit or max(w, h) <= limit:
        return px
    f = limit / max(w, h)
    return _area_resample(px, max(1, round(h * f)), max(1, round(w * f)))


class TextureTable:
    def __init__(self, session, warnings, reuse, cache, changes, limit=0):
        self.session = session
        self.limit = limit  # Simplify texture limit, 0 = none
        self.warnings = warnings
        self.reuse = reuse
        self.cache = cache
        self.changes = changes
        self.ids = {}
        self.digests = {}
        self.stamps = {}  # this export's cache.image_stamps
        self.loader = _Loader()

    def plan(self, depsgraph, override=None):
        """Starts decoding the image files that the export will read (not in the cache),
        in worker threads, in about the order it reads them: materials by first use in
        the instance list, image nodes as reached from the output."""
        cached = {k[0] for k in self.cache.image_stamps}
        cached_tiles = {k[0] for k in self.cache.atlas_digests}

        def image_node(node):
            image = node.image.original
            if image.is_dirty or image.packed_file is not None:
                return
            if image.source == "TILED":  # cached by tile files, not stamps
                files = _tile_files(image)
                if files is None or tuple((n, f, os.path.getmtime(f)) for n, f in sorted(files.items())) \
                        in cached_tiles:
                    return
                for f in files.values():
                    self.loader.add((f, _space(image), image.alpha_mode, self.limit))
                return
            stamp = _image_stamp(image)
            if stamp is not None and stamp not in cached:
                self.loader.add((stamp[0], _space(image), image.alpha_mode, self.limit))

        def reach(node, seen):
            if node.as_pointer() in seen:
                return
            seen.add(node.as_pointer())
            if node.type == "TEX_IMAGE" and node.image is not None:
                image_node(node)
            elif node.type == "GROUP" and node.node_tree is not None:
                for out in node.node_tree.nodes:
                    if out.type == "GROUP_OUTPUT":
                        reach(out, seen)
            for sock in node.inputs:
                for link in sock.links:
                    if link.is_valid and not link.is_muted:
                        reach(link.from_node, seen)

        materials = {}
        if override is not None:
            materials[override.as_pointer()] = override
        else:
            for inst in depsgraph.object_instances:
                if inst.object.type in GEOMETRY_TYPES:
                    for m in _object_materials(inst.object):
                        if m is not None:
                            materials.setdefault(m.as_pointer(), m)
        for m in materials.values():
            out = nodes._output_node(m.node_tree, "OUTPUT_MATERIAL") if m.use_nodes and m.node_tree else None
            if out is not None:
                reach(out, set())
        self.loader.start()

    def id_for(self, node):
        """Texture id for an Image Texture node, or -1 if it cannot be used."""
        image = node.image
        if image is None:
            return -1
        key = (image.original.as_pointer(), node.interpolation, getattr(node, "extension", "REPEAT"), self.limit, _divides(node))
        if key in self.ids:
            return self.ids[key]
        stamp = _image_stamp(image)
        stamp_key = stamp and (stamp, node.interpolation, getattr(node, "extension", "REPEAT"), self.limit, _divides(node))
        if stamp_key:
            # The file tells whether it changed (a reload, for one, sends no update).
            digest = self.cache.image_stamps.get(stamp_key)
        else:  # edited in Blender, generated, packed: the depsgraph's updates tell
            digest = self.cache.image_digests.get(key)
            if not _unchanged(self.changes, "images", image):
                digest = None
        if digest in self.reuse.table:
            tex_id = self.reuse.get(digest, None)
            self.digests[key] = digest
        else:
            tex_id = self._upload(image, node, key)
        if stamp_key and key in self.digests:
            self.stamps[stamp_key] = self.digests[key]
        self.ids[key] = tex_id
        return tex_id

    def id_for_file(self, path, cam):
        """Texture id for an image file that a camera shader's texture() reads, -1 if it
        cannot be loaded (the shader then reads black, as Cycles does)."""
        full = bpy.path.abspath(path, library=cam.library)
        if not os.path.exists(full):
            self.warnings.add(f"Camera shader image '{path}' not found; it reads as black")
            return -1
        try:
            image = bpy.data.images.load(full, check_existing=True)
        except RuntimeError as e:
            self.warnings.add(f"Camera shader image '{path}' cannot be read ({e}); it reads as black")
            return -1
        # OSL's texture() returns the file's values as stored, as in Cycles: no colour conversion.
        key = ("camera", full, os.path.getmtime(full))
        if key in self.ids:
            return self.ids[key]
        self.ids[key] = tex_id = self._upload(image, None, key, raw=True)
        return tex_id

    def _upload(self, image, node, key, raw=False):
        if not raw and image.source == "FILE" and image.packed_file is None and not image.is_dirty:
            px = self.loader.take((bpy.path.abspath(image.filepath, library=image.library), _space(image),
                                   image.alpha_mode, self.limit))
            if px is not None:
                h, w = px.shape[:2]
                fmt = (self._byte_format(image) if px.dtype == np.uint8
                       else core.TEX_RGBA16_SRGB if px.dtype == np.uint16
                       else core.TEX_RGBA32F if px.dtype == np.float32 else core.TEX_RGBA16F)
                return self._add(px.reshape(-1), w, h, fmt, node, key, identity=(_image_stamp(image), self.limit),
                                 associated=_divides(node))
        if not raw and image.source == "TILED":
            tex_id = self._upload_tiled(image, node, key)
            if tex_id is not None:
                return tex_id
        w, h = image.size
        if w == 0 or h == 0:
            self.warnings.add(f"Image '{image.name}' has no pixels (missing file?)")
            return -1
        cs = image.colorspace_settings
        pixels = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        if not raw:
            _associate(pixels.reshape(-1, 4), image, image.is_float)
        if not raw and self.limit and max(w, h) > self.limit:
            pixels = _limited(pixels.reshape(h, w, 4), self.limit)
            h, w = pixels.shape[:2]
            pixels = pixels.reshape(-1)
        if raw:
            data = _float_type(pixels) if image.is_float else np.clip(pixels * 255.0 + 0.5, 0, 255).astype(np.uint8)
            fmt = (core.TEX_RGBA32F if data.dtype == np.float32 else core.TEX_RGBA16F) if image.is_float else core.TEX_RGBA8_LINEAR
            if not image.is_float and not (cs.is_data or cs.name == "Non-Color"):
                # Blender decoded sRGB into pixels; undo it to get the stored values back.
                p = pixels.reshape(-1, 4)[:, :3]
                enc = np.where(p <= 0.0031308, p * 12.92, 1.055 * np.power(np.maximum(p, 0), 1 / 2.4) - 0.055)
                data = data.reshape(-1, 4)
                data[:, :3] = np.clip(enc * 255.0 + 0.5, 0, 255).astype(np.uint8)
                data = data.reshape(-1)
            filt, wrap = core.FILTER_LINEAR, core.WRAP_CLIP
            digest = _digest(data, np.array([w, h, fmt, filt, wrap]))
            self.digests[key] = digest
            return self.reuse.get(digest, lambda: self.session.add_texture(data, w, h, fmt, filt, wrap))
        if _wide_srgb(image):
            fmt, data = core.TEX_RGBA16_SRGB, _encoded16(pixels.reshape(-1, 4)).reshape(-1)
        elif image.is_float:
            data = _float_type(pixels)
            fmt = core.TEX_RGBA32F if data.dtype == np.float32 else core.TEX_RGBA16F
        else:
            fmt, data = self._byte_format(image), _to_bytes(pixels)
        return self._add(data, w, h, fmt, node, key, associated=_divides(node))

    def _byte_format(self, image):
        cs = image.colorspace_settings
        linear = cs.is_data or cs.name in {"Non-Color", "Linear Rec.709", "Linear", "Raw"}
        if not linear and cs.name != "sRGB":
            self.warnings.add(f"Image '{image.name}': colour space {cs.name} treated as sRGB")
        return core.TEX_RGBA8_LINEAR if linear else core.TEX_RGBA8_SRGB

    def _add(self, data, w, h, fmt, node, key, cols=0, rows=0, identity=None, associated=False):
        """Texture id for pixels, uploaded unless identical ones are already in the core.
        identity: what the pixels follow from (file stamps), so they need no hashing."""
        filt = core.FILTER_CLOSEST if node.interpolation == "Closest" else core.FILTER_LINEAR
        if getattr(node, "extension", "REPEAT") == "MIRROR":
            self.warnings.add("Image extension Mirror is rendered as Repeat")
        wrap = {"EXTEND": core.WRAP_EXTEND, "CLIP": core.WRAP_CLIP}.get(getattr(node, "extension", "REPEAT"), core.WRAP_REPEAT)
        if cols:
            wrap = core.WRAP_EXTEND  # the atlas cells carry their own wrapped borders
        params = (w, h, fmt, filt, wrap, cols, rows, associated)
        if identity is None:
            digest = _digest(data, np.array(params))
        else:
            digest = hashlib.blake2b(repr((identity, params)).encode(), digest_size=16).digest()
        self.digests[key] = digest

        def upload():
            tex_id = self.session.add_texture(data, w, h, fmt, filt, wrap)
            if cols:
                self.session.set_texture_tiles(tex_id, cols, rows)
            if associated:
                self.session.set_texture_associated(tex_id, True)
            return tex_id
        return self.reuse.get(digest, upload)

    def _upload_tiled(self, image, node, key):
        """Texture id of a UDIM image as one atlas of its tiles (tlx_set_texture_tiles),
        each with a one-pixel border (wrapped for Repeat, else the edge), read from the
        tile files; None (tile 1001 only) if the tiles cannot all be read at one size.
        Atlases are cached by their files' paths and times, so a re-render skips the read."""
        numbers = [t.number for t in image.tiles]
        cols = max((n - 1001) % 10 for n in numbers) + 1
        rows = max((n - 1001) // 10 for n in numbers) + 1
        files = _tile_files(image)
        if files is None:
            self.warnings.add(f"Image '{image.name}': a UDIM tile file is missing; only tile 1001 is used")
            return None
        cs = image.colorspace_settings
        is_float = _file_is_float(files[min(files)], image)
        wide = is_float and _wide_file(files[min(files)], image)  # 16-bit sRGB: stored values
        atlas_key = (tuple((n, f, os.path.getmtime(f)) for n, f in sorted(files.items())), cs.name,
                     image.alpha_mode, is_float, wide, node.interpolation, getattr(node, "extension", "REPEAT"),
                     self.limit)
        digest = self.cache.atlas_digests.get(atlas_key)
        if digest is not None and digest in self.reuse.table:
            self.digests[key] = digest
            return self.reuse.get(digest, None)

        tiles = {n: self._read_tile(image, f, is_float, wide) for n, f in files.items()}
        shapes = {t.shape for t in tiles.values()}
        if len(shapes) != 1:
            self.warnings.add(f"Image '{image.name}': UDIM tiles differ in size; only tile 1001 is used")
            return None
        th, tw, _ = shapes.pop()
        mode = "wrap" if getattr(node, "extension", "REPEAT") in {"REPEAT", "MIRROR"} else "edge"
        full = any(t.dtype == np.float32 for t in tiles.values())
        atlas = np.zeros((rows * (th + 2), cols * (tw + 2), 4),
                         dtype=np.uint16 if wide else np.float32 if full else np.float16 if is_float else np.uint8)
        for n, px in tiles.items():
            col, row = (n - 1001) % 10, (n - 1001) // 10
            atlas[row * (th + 2):(row + 1) * (th + 2), col * (tw + 2):(col + 1) * (tw + 2)] = \
                np.pad(px, ((1, 1), (1, 1), (0, 0)), mode=mode)
        fmt = (core.TEX_RGBA16_SRGB if wide else core.TEX_RGBA32F if full
               else core.TEX_RGBA16F if is_float else self._byte_format(image))
        tex_id = self._add(atlas.reshape(-1), cols * (tw + 2), rows * (th + 2), fmt, node, key, cols, rows,
                           identity=atlas_key, associated=_divides(node))
        self.cache.atlas_digests[atlas_key] = self.digests[key]
        return tex_id

    def _read_tile(self, image, path, is_float, wide=False):
        """One tile's RGBA pixels (rows bottom-up, scaled to the limit, uint8, _float_type or,
        wide, uint16 stored values as _encoded16), read as Blender reads the tiled image's
        tile 1001: with its colour space and alpha."""
        px = self.loader.take((path, _space(image), image.alpha_mode, self.limit))
        if px is not None and (px.dtype == np.uint16 if wide else px.dtype != np.uint16 and (px.dtype != np.uint8) == is_float):
            return px
        img = bpy.data.images.load(path, check_existing=False)
        try:
            # Read as the tiled image reads its tile 1001 (colour space, alpha).
            img.colorspace_settings.name = image.colorspace_settings.name
            img.alpha_mode = image.alpha_mode
            tw, th = img.size
            px = np.empty(tw * th * 4, dtype=np.float32)
            img.pixels.foreach_get(px)
            _associate(px.reshape(-1, 4), image, img.is_float)
        finally:
            bpy.data.images.remove(img)
        if wide:
            px = _encoded16(px.reshape(-1, 4)).reshape(th, tw, 4)
            if self.limit and max(th, tw) > self.limit:
                px = np.round(np.clip(_limited(px.astype(np.float32), self.limit), 0, 65535)).astype(np.uint16)
            return px
        return _upload_type(px.reshape(th, tw, 4), is_float, self.limit)


# --- Materials ------------------------------------------------------------------

class MaterialTable:
    def __init__(self, textures, warnings, ids):
        self.textures = textures
        self.warnings = warnings
        self.ids = ids  # persistent across exports; translations are redone every export
        # id 0: no material, Blender's default grey; ids not used this export keep it too.
        self.materials = [core.material() for _ in range(max(ids.values(), default=0) + 1)]
        self.translated = set()
        self.compiler = nodes.Compiler(textures, warnings)
        self.extra = []      # closures 2..n of every material, placed after the id table
        self.ops = []        # node programs of all materials
        self.closures = {}   # id -> all its closures, for emission checks
        self.no_light_sampling = set()  # ids whose Cycles Emission Sampling is None
        self.auto_light_sampling = set()  # ids whose Cycles Emission Sampling is Auto
        self.color_users = set()  # ids whose program reads the colour attribute
        self.dispersion = {}  # id -> (ior, abbe) of materials with Mirage dispersion
        self.volumes = {}     # id -> core.Volume of materials with a Volume output

    def reads_colors(self, mats):
        """Whether any of the materials reads the mesh colour attribute."""
        return any(self.id_for(m) in self.color_users for m in mats)

    def id_for(self, mat):
        if mat is None:
            return 0
        key = mat.original.as_pointer()
        mat_id = self.ids.get(key)
        if mat_id is None:
            mat_id = self.ids[key] = len(self.materials)
            self.materials.append(None)
        sampling = getattr(getattr(mat, "cycles", None), "emission_sampling", "AUTO")
        if sampling == "NONE":
            self.no_light_sampling.add(mat_id)
        elif sampling == "AUTO":
            self.auto_light_sampling.add(mat_id)
        if mat_id not in self.translated:
            self._translate(mat_id, mat)
            self.translated.add(mat_id)
        return mat_id

    def emission_from_nodes(self, mat_id):
        """Whether a node program sets the material's emission strength or colour."""
        return any(m.emission_strength_reg >= 0 or m.emission_color_reg >= 0
                   for m in self.closures.get(mat_id, (self.materials[mat_id],)))

    def emission_estimate(self, mat_id):
        """Cycles' estimate of a material's emission, which its Auto Emission Sampling
        compares with 0.5 (measured): per emitting closure the largest channel of the colour
        times the strength, an input set by nodes counting as 1, summed with the closure
        weights."""
        total = 0.0
        for m in self.closures.get(mat_id, (self.materials[mat_id],)):
            if m.closure not in (core.CLOSURE_PRINCIPLED, core.CLOSURE_EMISSION):
                continue
            color = 1.0 if m.emission_color_reg >= 0 else max(abs(c) for c in m.emission_color)
            strength = 1.0 if m.emission_strength_reg >= 0 else abs(m.emission_strength)
            total += color * strength * (1.0 if m.weight_reg >= 0 else m.weight)
        return total

    def is_emissive(self, mat_id):
        for m in self.closures.get(mat_id, (self.materials[mat_id],)):
            if m.closure not in (core.CLOSURE_PRINCIPLED, core.CLOSURE_EMISSION):
                continue
            strength = m.emission_strength_reg >= 0 or m.emission_strength > 0.0
            color = m.emission_color_reg >= 0 or _luminance(m.emission_color) > 0.0
            if strength and color and (m.weight_reg >= 0 or m.weight > 0.0):
                return True
        return False

    def table(self):
        """The full material table: one entry per id, then the extra closures."""
        base = len(self.materials)
        out = list(self.materials)
        for m in out:
            if m.num_closures > 1:
                m.extra_closures += base
        out.extend(self.extra)
        for v in self.volumes.values():
            if v.num_closures > 0:
                v.closures += base
        return out

    def _volume(self, mat_id, mat, compiled):
        """Adds the volume of compile_volume's result for mat_id; returns it (or None)."""
        volume = volume_for(compiled, mat_id, self.warnings, mat.name)
        if volume is not None and volume.num_closures > 0:
            # Heterogeneous: its closures go after the id table (relative until
            # table()), the first carrying the node program.
            vclosures, vops = compiled
            if vops:
                vclosures[0].program, vclosures[0].program_length = len(self.ops), len(vops)
                self.ops.extend(vops)
            volume.closures = len(self.extra)
            self.extra.extend(vclosures)
            # Emission only and provably at most 1/3: the kernel's majorant would always be its floor.
            volume.no_extinction = int(not any(c.closure in (core.CLOSURE_VOLUME_SCATTER, core.CLOSURE_VOLUME_ABSORPTION) for c in vclosures)
                                       and _emission_bound(vclosures, vops, self.compiler.consts) * 1.001 <= 1.0 / 3.0)
        if volume is not None:
            # Material > Settings > Volume > Sampling (Cycles' default: Multiple Importance)
            volume.sampling = {"DISTANCE": core.VOLUME_SAMPLE_DISTANCE, "EQUIANGULAR": core.VOLUME_SAMPLE_EQUIANGULAR}.get(
                getattr(getattr(mat, "cycles", None), "volume_sampling", ""), core.VOLUME_SAMPLE_MIS)
            self.volumes[mat_id] = volume
        return volume

    def grid_volume_id(self, mat, key, grids, density):
        """Material id of a Volume object's medium: its material's Volume output compiled
        with the object's grids (Compiler.grids) and density scale. The boundary (the
        grids' box) is a pass-through surface, as Cycles renders no surface on volumes."""
        mat_id = self.ids.get(key)
        if mat_id is None:
            mat_id = self.ids[key] = len(self.materials)
            self.materials.append(None)
        if mat_id in self.translated:
            return mat_id
        self.translated.add(mat_id)
        m = core.material(base_color=(1.0, 1.0, 1.0))
        m.closure = core.CLOSURE_TRANSPARENT
        m.num_closures = 1
        m.extra_closures = len(self.extra)
        m.material_flags = core.MATERIAL_TRANSPARENT | core.MATERIAL_VOLUME_BOUNDARY
        self.materials[mat_id] = m
        self.closures[mat_id] = [m]
        self.volumes.pop(mat_id, None)
        c = self.compiler
        c.grids, c.volume_density = grids, density
        try:
            compiled = nodes.compile_volume(c, mat) if mat is not None else nodes.compile_default_volume(c)
        finally:
            c.grids, c.volume_density = {}, 1.0
        mat = mat if mat is not None else nodes.DEFAULT_VOLUME
        volume = self._volume(mat_id, mat, compiled)
        if volume is not None and volume.num_closures > 0:
            if c.extinction_bounds and None not in c.extinction_bounds:
                volume.majorant = max(sum(c.extinction_bounds) * 1.001, 1e-6)
            else:
                self.warnings.add(f"Volume '{mat.name}': density driven by nodes, its bound is estimated "
                                  "per ray (noisy, slightly dark where it peaks)")
        return mat_id

    def _translate(self, mat_id, mat):
        tree = mat.node_tree
        if tree is None or not getattr(mat, "use_nodes", True):
            closures, ops, flags = [core.material(base_color=tuple(mat.diffuse_color[:3]), roughness=mat.roughness,
                                                  metallic=mat.metallic)], [], 0
        else:
            closures, ops, flags = nodes.compile_material(self.compiler, mat)
        self.volumes.pop(mat_id, None)
        if tree is not None and getattr(mat, "use_nodes", True):
            self._volume(mat_id, mat, nodes.compile_volume(self.compiler, mat))
        first = closures[0]
        first.num_closures = len(closures)
        first.extra_closures = len(self.extra)  # relative until table()
        first.material_flags = flags
        if ops:
            first.program, first.program_length = len(self.ops), len(ops)
            self.ops.extend(ops)
            if any(op.op == nodes.OP_ATTRIBUTE for op in ops):
                self.color_users.add(mat_id)
        self.extra.extend(closures[1:])
        self.materials[mat_id] = first
        abbe = float(getattr(mat, "mirage_abbe", 0.0))
        refract = [m for m in closures if m.closure == core.CLOSURE_PRINCIPLED
                   and (m.transmission > 0.0 or m.transmission_reg >= 0)]
        self.dispersion.pop(mat_id, None)
        if abbe > 0.0 and refract:
            self.dispersion[mat_id] = (float(refract[0].ior), abbe)
            for m in refract:
                m.abbe = abbe
        self.closures[mat_id] = closures


def _interval_mul(a, b):
    ps = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (float("-inf"), float("inf")) if any(math.isnan(p) for p in ps) else (min(ps), max(ps))


def _emission_bound(closures, ops, consts):
    """Bound over all points of a heterogeneous medium's summed absolute emission, largest channel, from
    its compiled program; infinity where any input cannot be bounded (textures, coordinates, attributes,
    grids and every op not listed). Follows runOp, blendColor and mathOp in the kernel."""
    inf = float("inf")
    unbounded = ((-inf, inf),) * 3
    mix, add, mul = (nodes.BLEND_MODES.index(n) for n in ("MIX", "ADD", "MULTIPLY"))
    regs = {}

    def read(r, k):
        return regs.get(r, unbounded) if r >= 0 else tuple((x, x) for x in k[:3])

    def plus(p, q):
        return p[0] + q[0], p[1] + q[1]

    def minus(p, q):
        return p[0] - q[1], p[1] - q[0]

    def hull(*ps):
        return min(p[0] for p in ps), max(p[1] for p in ps)

    def lerp(a, b, t):
        return plus(a, _interval_mul(minus(b, a), t))

    for o in ops:
        a, b, c = read(o.a, o.k), read(o.b, o.k), read(o.c, o.k)
        out = unbounded
        if o.op == nodes.OP_CONST:
            out = tuple((x, x) for x in o.k[:3])
        elif o.op == nodes.OP_GRADIENT:
            out = ((0.0, 1.0),) * 3
        elif o.op == nodes.OP_SPLAT:
            out = (a[0],) * 3
        elif o.op == nodes.OP_GRAY:  # luminance or average: weights positive, summing to 1
            out = (hull(*a),) * 3
        elif o.op == nodes.OP_SEPARATE and not o.flags & 1 and o.i0 < 3:
            out = (a[o.i0],) * 3
        elif o.op == nodes.OP_COMBINE and not o.flags & 1:
            out = (a[0], b[0], c[0])
        elif o.op == nodes.OP_RAMP:
            rows = consts[o.i0:o.i0 + nodes.LUT_SIZE]
            out = tuple((min(r[i] for r in rows), max(r[i] for r in rows)) for i in range(3))
        elif o.op == nodes.OP_MIX_FLOAT:
            out = tuple(lerp(a[i], b[i], c[i] if o.flags & 4 else c[0]) for i in range(3))
        elif o.op == nodes.OP_MIX and o.i0 in (mix, add, mul):
            t = (max(c[0][0], 0.0), min(c[0][1], 1.0)) if o.flags & 2 else c[0]
            if o.i0 == mix:
                out = tuple(lerp(a[i], b[i], t) for i in range(3))
            elif o.i0 == add:
                out = tuple(plus(a[i], _interval_mul(b[i], t)) for i in range(3))
            else:
                out = tuple(_interval_mul(a[i], lerp((1.0, 1.0), b[i], t)) for i in range(3))
            if o.flags & 1:
                out = tuple((min(max(p[0], 0.0), 1.0), min(max(p[1], 0.0), 1.0)) for p in out)
        elif o.op == nodes.OP_MATH:
            name = nodes.MATH_OPS[o.i0]
            x, y, z = a[0], b[0], c[0]
            v = {"ADD": lambda: plus(x, y), "SUBTRACT": lambda: minus(x, y), "MULTIPLY": lambda: _interval_mul(x, y),
                 "MULTIPLY_ADD": lambda: plus(_interval_mul(x, y), z),
                 "MINIMUM": lambda: (min(x[0], y[0]), min(x[1], y[1])),
                 "MAXIMUM": lambda: (max(x[0], y[0]), max(x[1], y[1]))}.get(name)
            v = v() if v else (-inf, inf)
            if o.flags & 1:
                v = (min(max(v[0], 0.0), 1.0), min(max(v[1], 0.0), 1.0))
            out = (v,) * 3
        regs[o.dst] = out
    total = [0.0, 0.0, 0.0]
    for m in closures:
        if m.closure != core.CLOSURE_EMISSION:
            continue
        if m.emission_tex >= 0:
            return inf
        col = regs.get(m.emission_color_reg, unbounded) if m.emission_color_reg >= 0 else tuple((x, x) for x in m.emission_color[:3])
        s = regs.get(m.emission_strength_reg, unbounded)[0] if m.emission_strength_reg >= 0 else (m.emission_strength, m.emission_strength)
        w = _interval_mul((m.weight, m.weight), regs.get(m.weight_reg, unbounded)[0]) if m.weight_reg >= 0 else (m.weight, m.weight)
        w = (max(w[0], 0.0), max(w[1], 0.0))
        for i in range(3):
            e = _interval_mul(_interval_mul(col[i], s), w)
            total[i] += max(abs(e[0]), abs(e[1]))
    return max(total)


def volume_for(compiled, mat_id, warnings, name=""):
    """The core.Volume of compile_volume's result (closures, ops), or None. Homogeneous
    (constant closures): the sum of the closures (Cycles adds volume closures). Scatter:
    sigma_s = weight * colour, g averaged by scattering; absorption: sigma_a = weight *
    colour; emission: weight * strength * colour. Heterogeneous (closures driven by nodes):
    num_closures set, closures filled in by the caller, evaluated on the GPU."""
    if compiled is None:
        return None
    closures, _ = compiled
    v = core.Volume()
    v.material = mat_id
    v.closures = -1
    regs = ("weight_reg", "base_color_reg", "emission_color_reg", "emission_strength_reg")
    if any(getattr(c, r) >= 0 for c in closures for r in regs) or any(c.base_color_tex >= 0 for c in closures):
        v.num_closures = len(closures)
        return v
    s, a, e = np.zeros(3), np.zeros(3), np.zeros(3)
    g_sum = 0.0
    for c in closures:
        col = np.array(c.base_color[:3], np.float64)
        if c.closure == core.CLOSURE_VOLUME_SCATTER:
            s += c.weight * col
            g_sum += c.weight * col.mean() * c.anisotropic
        elif c.closure == core.CLOSURE_VOLUME_ABSORPTION:
            a += c.weight * col
        elif c.closure == core.CLOSURE_EMISSION:
            e += c.weight * c.emission_strength * np.array(c.emission_color[:3], np.float64)
    if not (s.any() or a.any() or e.any()):
        return None
    v.scatter[:] = s.tolist()
    v.absorption[:] = a.tolist()
    v.emission[:] = e.tolist()
    v.anisotropy = g_sum / s.mean() if s.mean() > 0.0 else 0.0
    return v


# --- Volume objects -------------------------------------------------------------

_GRID_META = {}  # file stamp -> {grid name: (index_to_grid, origin, shape, largest value)}


def _grid_names(tree, seen=None):
    """Grid names a material's node tree may read: Principled Volume attribute inputs
    and Geometry Attribute nodes, through node groups."""
    names, seen = set(), seen if seen is not None else set()
    if tree is None or tree.as_pointer() in seen:
        return names
    seen.add(tree.as_pointer())
    for n in tree.nodes:
        if n.type == "PRINCIPLED_VOLUME":
            for s in ("Density Attribute", "Color Attribute", "Temperature Attribute"):
                if s in n.inputs and n.inputs[s].default_value:
                    names.add(n.inputs[s].default_value)
        elif n.type == "ATTRIBUTE" and n.attribute_type == "GEOMETRY" and n.attribute_name:
            names.add(n.attribute_name)
        elif n.type == "GROUP":
            names |= _grid_names(n.node_tree, seen)
    return names


def _volume_object(obj, session, materials, cache, texture_reuse, mesh_reuse, warnings):
    """(mesh id, texture space) of a Volume object's grids as a medium in their box, or None.
    Its material's Volume output reads the grids of the VDB file it shows; the grids sit in
    3D textures (kept while the file is unchanged), the box mesh is the medium's boundary."""
    mats = [m for m in _object_materials(obj) if m is not None]
    mat = mats[0] if mats else None  # none: Cycles' default volume
    if mat is not None and mat.node_tree is None:
        warnings.add(f"Volume '{obj.name}': material without nodes, not rendered")
        return None
    try:
        obj.data.grids.load()
    except (AttributeError, RuntimeError):
        pass
    made = vdb_io.made_by_modifiers(obj)
    path = vdb_io.save_evaluated(obj) if made else vdb_io.volume_file(obj)
    if path is None or not os.path.isfile(path):
        warnings.add(f"Volume '{obj.name}': no grids to read, not rendered")
        return None
    st = os.stat(path)
    if made:  # a new file each export: known by its content
        with open(path, "rb") as f:
            stamp = (obj.original.name, hashlib.sha1(f.read()).hexdigest(), st.st_size)
    else:
        stamp = (path, st.st_mtime_ns, st.st_size)
    names = _grid_names(mat.node_tree) if mat is not None else {"density"}
    meta = _GRID_META.get(stamp)
    if meta is None or not names <= set(meta["_asked"]):
        data = vdb_io.read_grids(path, tuple(names))
        meta = {"_asked": tuple(names)}
        for name, g in data.items():
            values = g["values"]
            if values.ndim == 4:  # vec3 -> 4 channels
                values = np.concatenate([values, np.zeros(values.shape[:3] + (1,), np.float32)], axis=3)
            meta[name] = (g["index_to_grid"], g["origin"], values.shape[:3],
                          float(np.max(values[..., :3]) if values.ndim == 4 else np.max(values)), values)
        _GRID_META.clear()  # one file's grids at a time
        _GRID_META[stamp] = meta
    if made:
        os.remove(path)
    grids, lo, hi = {}, None, None
    for name in sorted(n for n in meta if n != "_asked"):
        g2i, origin, shape, vmax, values = meta[name][:5]
        tex = texture_reuse.get(("vdb", stamp, name), lambda v=values: session.add_texture3d(v))
        dims = np.array(shape[::-1], np.float64)  # x, y, z
        to_index = np.linalg.inv(g2i)
        m = np.diag([*(1.0 / dims), 1.0]) @ np.block([[np.eye(3), (0.5 - np.array(origin))[:, None]],
                                                       [np.zeros((1, 3)), np.ones((1, 1))]]) @ to_index
        rows = materials.compiler.add_consts(m[:3])
        grids[name] = (tex, rows, 1 if len(values.shape) == 3 else 4, vmax, tuple(dims))
        # The medium's box: one voxel past the outer voxel centres, where the filter fades to 0.
        corners = np.array([[x, y, z, 1.0] for x in (-1.0, dims[0]) for y in (-1.0, dims[1])
                            for z in (-1.0, dims[2])])
        corners[:, :3] += np.array(origin)
        p = (corners @ g2i.T)[:, :3]
        lo = p.min(0) if lo is None else np.minimum(lo, p.min(0))
        hi = p.max(0) if hi is None else np.maximum(hi, p.max(0))
    # Principled Volume's default attribute names are optional (Cycles skips missing ones).
    missing = names - set(grids) - {"density", "temperature", "color", "flame"}
    if missing:
        warnings.add(f"Volume '{obj.name}': grids {sorted(missing)} not in its VDB file (0)")
    if lo is None:
        return None
    space = getattr(getattr(obj.data, "render", None), "space", "OBJECT")
    density = 1.0
    if space == "OBJECT":
        # Density per unit of object space: Cycles divides by the object's scale along (1, 1, 1).
        size = np.array(obj.matrix_world)[:3, :3] @ (np.ones(3) / math.sqrt(3.0))
        density = 1.0 / max(float(np.linalg.norm(size)), 1e-12)
    mat_id = materials.grid_volume_id(mat, ("grid", obj.original.as_pointer(), mat.original.as_pointer() if mat else 0, stamp),
                                      grids, density)
    box = _box_mesh(lo, hi)
    mesh_id = mesh_reuse.get(("volume box", tuple(lo), tuple(hi), mat_id),
                             lambda: session.add_mesh(*box, None, np.full(12, mat_id, np.uint32)))
    size = np.maximum(hi - lo, 1e-12)
    return mesh_id, (*lo, 0.0, *(1.0 / size), 0.0)


def _box_mesh(lo, hi):
    """(positions, indices, corner normals) of the box [lo, hi], faces outwards."""
    p = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], np.float32)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    normals = [(0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0)]
    idx, nrm = [], []
    for q, n in zip(quads, normals):
        idx += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        nrm += [[n] * 3, [n] * 3]
    return p, np.array(idx, np.uint32), np.array(nrm, np.float32)


# --- Geometry -------------------------------------------------------------------

def _ray_visibility(obj):
    """Blender's object ray visibility as core.VISIBLE_* bits."""
    bits = 0
    for attr, bit in (("visible_camera", core.VISIBLE_CAMERA), ("visible_shadow", core.VISIBLE_SHADOW),
                      ("visible_diffuse", core.VISIBLE_DIFFUSE), ("visible_glossy", core.VISIBLE_GLOSSY),
                      ("visible_transmission", core.VISIBLE_TRANSMISSION)):
        if getattr(obj, attr, True):
            bits |= bit
    return bits


def _holdout_objects(view_layer):
    """Names of the objects in collections set to Holdout in the view layer."""
    names = set()

    def walk(lc, inherited):
        h = inherited or lc.holdout
        if h:
            names.update(o.name for o in lc.collection.objects)
        for child in lc.children:
            walk(child, h)
    walk(view_layer.layer_collection, False)
    return names


def _object_materials(obj):
    if obj.material_slots:
        return [slot.material for slot in obj.material_slots]
    return list(getattr(obj.data, "materials", None) or [])


def _true_displacement(mat):
    """Whether a material moves its mesh's vertices (Displacement Only or Displacement and
    Bump, with something linked to its Displacement output)."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    method = getattr(mat, "displacement_method", None) or getattr(getattr(mat, "cycles", None),
                                                                  "displacement_method", "BUMP")
    if method not in ("DISPLACEMENT", "BOTH"):
        return False
    out = nodes._output_node(mat.node_tree, "OUTPUT_MATERIAL")
    return out is not None and "Displacement" in out.inputs and out.inputs["Displacement"].is_linked


def _displace(session, mesh_id, a, tri_materials, displaced, matrix, texspace):
    """True displacement of an uploaded mesh, as Cycles: each vertex moved by its first
    triangle's material, evaluated on the GPU in object space; smooth corners take the area-
    weighted normals of the moved surface, flat corners its face normals."""
    pos, idx = a["positions"].reshape(-1, 3).astype(np.float32), a["indices"].reshape(-1, 3).astype(np.int64)
    nrm = a["normals"].reshape(-1, 3, 3).astype(np.float32)  # per corner
    nv = len(pos)
    first = np.full(nv, -1, np.int64)  # first corner of each vertex
    corners = idx.reshape(-1)
    order = np.arange(len(corners))[::-1]
    first[corners[order]] = order
    used = first >= 0
    vtri = np.where(used, first // 3, 0)
    vnorm = np.zeros((nv, 3), np.float32)
    np.add.at(vnorm, corners, nrm.reshape(-1, 3))
    vnorm /= np.maximum(np.linalg.norm(vnorm, axis=1, keepdims=True), 1e-12)
    uvs = a["uvs"].reshape(-1, 2)[np.where(used, first, 0)] if a["uvs"] is not None else np.zeros((nv, 2), np.float32)
    vmat = tri_materials[vtri]
    offsets = np.zeros((nv, 3), np.float32)
    for mat_id in displaced:
        sel = np.nonzero(used & (vmat == mat_id))[0]
        if len(sel):
            offsets[sel] = session.eval_displacement(int(mat_id), pos[sel], vnorm[sel], uvs[sel], matrix,
                                                     texspace)
    moved = pos + offsets
    if a.get("rest") is None:  # Generated coordinates keep to the undisplaced shape, as Cycles
        session.set_mesh_rest(mesh_id, pos[idx].reshape(-1, 3))
    session.set_mesh_rest_normals(mesh_id, nrm)  # Displacement and Bump bumps from these
    sharp = a.get("sharp")
    flat = np.zeros(len(idx), dtype=bool) if sharp is None else np.asarray(sharp, dtype=bool)
    tri = moved[idx]
    face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_n = face / np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-20)
    smooth = np.zeros((nv, 3), np.float32)  # unit face normals summed, unweighted (as Cycles)
    np.add.at(smooth, corners, np.repeat(face_n, 3, axis=0))
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-20)
    normals = np.where(flat[:, None, None], face_n[:, None, :], smooth[idx]).astype(np.float32)
    session.update_mesh(mesh_id, moved, normals)
    return moved


def _uv_layer(mesh):
    layers = mesh.uv_layers
    for layer in layers:
        if layer.active_render:
            return layer
    return layers.active


def _fan_loops(mesh, tri_faces):
    """Corner (loop) indices of the mesh's triangles, as loop_triangles has them, for a mesh
    of triangles and quads: Blender splits a quad (a, b, c, d) into (a, b, c) and (a, c, d),
    a fan from its first corner. Faces with more corners are ear-clipped, so those meshes
    return None. Face sizes follow from the triangle count per face (faces' corners are
    stored in order); a sample of triangles is checked against loop_triangles."""
    num_faces = len(mesh.polygons)
    if num_faces == 0 or len(tri_faces) == 0:
        return None
    per_face = np.bincount(tri_faces, minlength=num_faces)
    if per_face.max() > 2 or per_face.min() < 1 or np.any(np.diff(tri_faces) < 0):
        return None
    start = np.cumsum(per_face + 2) - (per_face + 2)
    if start[-1] + per_face[-1] + 2 != len(mesh.loops):
        return None
    # Triangle k of its face (0 or 1): (s, s + k + 1, s + k + 2).
    k = np.arange(len(tri_faces)) - np.repeat(np.cumsum(per_face) - per_face, per_face)
    s = start[tri_faces]
    loops = np.stack([s, s + k + 1, s + k + 2], axis=1).astype(np.intc)
    rng = np.random.default_rng(len(tri_faces))
    for t in rng.integers(0, len(tri_faces), size=min(64, len(tri_faces))):
        if tuple(mesh.loop_triangles[int(t)].loops) != tuple(loops[t]):
            return None
    return loops.ravel()


def _mesh_arrays(obj_eval, colors=False, ribbons=4):
    """Triangle arrays of an evaluated object, or None if it has no triangles.
    "slots" holds each triangle's material slot index; "colors" the render colour
    attribute per corner if colors is set and the mesh has one, else None. Hair curves
    come as native curves ("radius" set, see curves.mesh_arrays), point clouds as spheres."""
    if obj_eval.type in ("CURVES", "POINTCLOUD"):
        return curves.mesh_arrays(obj_eval, ribbons)
    mesh = obj_eval.to_mesh()
    try:
        if mesh is None:
            return None
        mesh.calc_loop_triangles()
        num_tris = len(mesh.loop_triangles)
        if num_tris == 0:
            return None

        # Attribute and loop_triangle_polygons reads are several times faster than
        # vertices.co and loop_triangles.material_index on large meshes.
        positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        pos_attr = mesh.attributes.get("position")
        if pos_attr is not None:
            pos_attr.data.foreach_get("vector", positions)
        else:
            mesh.vertices.foreach_get("co", positions)
        # Integer buffers are np.intc: foreach_get copies in bulk only when the buffer's
        # format is C int, and on Windows np.int32 is C long (1 s instead of 0.01 s per
        # 16 M values). loop_triangles' own vertices and loops have no bulk path at all
        # (3.9 s for 8 M triangles), so they are rebuilt from the triangle-to-face map.
        tri_faces = np.empty(num_tris, dtype=np.intc)
        mesh.loop_triangle_polygons.foreach_get("value", tri_faces)
        tri_loops = _fan_loops(mesh, tri_faces)
        if tri_loops is None:
            tri_loops = np.empty(num_tris * 3, dtype=np.intc)
            mesh.loop_triangles.foreach_get("loops", tri_loops)
        corner_verts = np.empty(len(mesh.loops), dtype=np.intc)
        cv_attr = mesh.attributes.get(".corner_vert")
        if cv_attr is not None:
            cv_attr.data.foreach_get("value", corner_verts)
        else:
            mesh.loops.foreach_get("vertex_index", corner_verts)
        indices = np.take(corner_verts, tri_loops)

        loop_normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
        if hasattr(mesh, "corner_normals"):  # Blender 4.1+
            mesh.corner_normals.foreach_get("vector", loop_normals)
        else:
            mesh.calc_normals_split()
            mesh.loops.foreach_get("normal", loop_normals)
        corner_normals = np.take(loop_normals.reshape(-1, 3), tri_loops, axis=0)  # 1.8x a fancy index
        # Flat-shaded faces, per triangle (true displacement recomputes their normals flat).
        face_sharp = np.zeros(len(mesh.polygons), dtype=bool)
        sharp_attr = mesh.attributes.get("sharp_face")
        if sharp_attr is not None:
            sharp_attr.data.foreach_get("value", face_sharp)
        elif not hasattr(mesh, "corner_normals"):
            smooth = np.empty(len(mesh.polygons), dtype=bool)
            mesh.polygons.foreach_get("use_smooth", smooth)
            face_sharp = ~smooth
        tri_sharp = face_sharp[tri_faces]

        corner_uvs = None
        layer = _uv_layer(mesh)
        if layer is not None:
            loop_uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            if hasattr(layer, "uv"):  # Blender 3.5+
                layer.uv.foreach_get("vector", loop_uvs)
            else:
                layer.data.foreach_get("uv", loop_uvs)
            corner_uvs = np.take(loop_uvs.reshape(-1, 2), tri_loops, axis=0).reshape(-1, 3, 2)

        slots = np.zeros(num_tris, dtype=np.int32)
        mat_attr = mesh.attributes.get("material_index")
        if mat_attr is not None:
            face_slots = np.empty(len(mesh.polygons), dtype=np.intc)
            mat_attr.data.foreach_get("value", face_slots)
            slots = face_slots[tri_faces].astype(np.int32)
        # No material_index attribute: every face uses slot 0.

        corner_colors = None
        attrs = mesh.color_attributes
        if colors and 0 <= attrs.render_color_index < len(attrs):
            attr = attrs[attrs.render_color_index]
            col = np.empty(len(attr.data) * 4, dtype=np.float32)
            attr.data.foreach_get("color", col)  # linear, for byte and float attributes
            col = col.reshape(-1, 4)
            if attr.domain == "POINT":
                col = col[corner_verts]
            corner_colors = np.take(col, tri_loops, axis=0).reshape(-1, 3, 4)

        # Painted strokes keep to the undeformed shape: Blender's rest_position attribute
        # (Object > Add Rest Position), else the original mesh's vertices when the
        # modifiers kept their count (armatures, shape keys, deform modifiers).
        rest = None
        rest_attr = mesh.attributes.get("rest_position")
        if rest_attr is not None and rest_attr.domain == "POINT" and rest_attr.data_type == "FLOAT_VECTOR":
            rest = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            rest_attr.data.foreach_get("vector", rest)
        else:
            orig = obj_eval.original.data
            if (isinstance(orig, bpy.types.Mesh) and len(orig.vertices) == len(mesh.vertices)
                    and len(orig.vertices) > 0):
                rest = np.empty(len(orig.vertices) * 3, dtype=np.float32)
                orig.vertices.foreach_get("co", rest)
        if rest is not None:
            rest = rest.reshape(-1, 3)
            if np.array_equal(rest, positions.reshape(-1, 3)):
                rest = None  # not deformed

        return {
            "rest": rest,
            "positions": positions.reshape(-1, 3),
            "indices": indices.astype(np.uint32).reshape(-1, 3),
            "normals": corner_normals,
            "sharp": tri_sharp,
            "uvs": corner_uvs,
            "slots": slots,
            "colors": corner_colors,
        }
    finally:
        obj_eval.to_mesh_clear()


_NO_GEOMETRY = object()  # cache entry of an object without triangles


class _Geometry:
    """What an export keeps of a mesh read: enough to rebuild its triangle materials and
    emissive triangles without reading it again. Normals are not kept; an upload reads anew."""

    def __init__(self, arrays):
        self.positions = arrays["positions"]
        self.rest = arrays["rest"]
        self.indices = arrays["indices"]
        self.uvs = arrays["uvs"]
        self.slots = arrays["slots"]
        self.curves = arrays.get("radius") is not None  # hair: segments, not triangles
        self.digest = _digest(arrays["positions"], arrays["indices"], arrays["normals"],
                              arrays["uvs"], arrays["slots"], arrays["colors"], arrays.get("radius"),
                              arrays.get("ribbons"))
        # Same topology: a deformed mesh whose tree can be refitted instead of rebuilt.
        self.topology = _digest(np.array([len(arrays["positions"])]), arrays["indices"],
                                arrays["uvs"], arrays["slots"], arrays.get("ribbons"))


def _name_hash(name):
    h = 0
    for c in name.encode():
        h = (h * 37 + c) & 0xffffffff
    return h


def _hash_float(key):
    """Object Info Random from an instance's random id: an integer hash (Jenkins
    lookup3 final mix of (key, 0)) in [0, 1]."""
    m = 0xffffffff
    rot = lambda x, k: ((x << k) | (x >> (32 - k))) & m
    a = b = c = (0xdeadbeef + (2 << 2) + 13) & m
    a = (a + (key & m)) & m
    c ^= b; c = (c - rot(b, 14)) & m
    a ^= c; a = (a - rot(c, 11)) & m
    b ^= a; b = (b - rot(a, 25)) & m
    c ^= b; c = (c - rot(b, 16)) & m
    a ^= c; a = (a - rot(c, 4)) & m
    b ^= a; b = (b - rot(a, 14)) & m
    c ^= b; c = (c - rot(b, 24)) & m
    return c / m


def _hash_floats(keys):
    """_hash_float of an int array."""
    m = np.uint64(0xffffffff)
    k = keys.astype(np.int64).astype(np.uint64) & m

    def rot(x, s):
        return ((x << np.uint64(s)) | (x >> np.uint64(32 - s))) & m

    a = b = c = np.full_like(k, (0xdeadbeef + (2 << 2) + 13) & 0xffffffff)
    a = (a + k) & m
    c = c ^ b; c = (c - rot(b, 14)) & m
    a = a ^ c; a = (a - rot(c, 11)) & m
    b = b ^ a; b = (b - rot(a, 25)) & m
    c = c ^ b; c = (c - rot(b, 16)) & m
    a = a ^ c; a = (a - rot(c, 4)) & m
    b = b ^ a; b = (b - rot(a, 14)) & m
    c = c ^ b; c = (c - rot(b, 24)) & m
    return c / float(0xffffffff)


# --- Lights ---------------------------------------------------------------------

def shutter_times(scene):
    """Motion blur (Render > Motion Blur): the frames, with subframe, at shutter open and
    close; None when motion blur is off."""
    r = scene.render
    if not r.use_motion_blur or r.motion_blur_shutter <= 0.0:
        return None
    start = {"START": 0.0, "CENTER": -0.5, "END": -1.0}.get(r.motion_blur_position, -0.5) * r.motion_blur_shutter
    now = scene.frame_current + scene.frame_subframe
    return now + start, now + start + r.motion_blur_shutter


def _instance_key(inst):
    """An instance's identity across frames: its object and, for instances, the instancer
    path (persistent_id), as Cycles matches motion steps."""
    obj = inst.object.original
    return (obj.name, obj.library.filepath if obj.library else "",
            tuple(inst.persistent_id) if inst.is_instance else (), inst.is_instance)


def instance_motion(scene, depsgraph, frame_set):
    """Object motion blur, export side: {instance key: (matrix at shutter open, at shutter
    close)} for geometry instances that move during the shutter (16 floats each, row-major);
    {} with motion blur off. frame_set(frame, subframe) moves the scene (the render engine's
    frame_set in a render); the scene is put back afterwards."""
    times = shutter_times(scene)
    if times is None:
        return {}
    frame, sub = scene.frame_current, scene.frame_subframe
    poses = []
    try:
        for t in times:
            frame_set(int(math.floor(t)), t - math.floor(t))
            poses.append({_instance_key(inst): tuple(v for row in inst.matrix_world for v in row)
                          for inst in depsgraph.object_instances if inst.object.type in GEOMETRY_TYPES})
    finally:
        frame_set(frame, sub)
    return {k: (m, poses[1][k]) for k, m in poses[0].items() if k in poses[1] and poses[1][k] != m}


def _light_link_set(obj, link_sets, link_index, which="receiver_collection", limit=32):
    """Light linking (Object > Shading > Light Linking > Receiver Collection): the light's
    receiver set index, adding the set; None when the light lights everything. With
    which="blocker_collection", shadow linking's blocker set in the same way."""
    ll = getattr(obj.original, "light_linking", None)
    coll = getattr(ll, which) if ll is not None else None
    if coll is None:
        return None
    key = coll.name
    if key not in link_index:
        if len(link_sets) >= limit:
            return None
        include, exclude = set(), set()
        for o, co in zip(coll.objects, coll.collection_objects):  # same order; no back reference
            (exclude if co.light_linking.link_state == "EXCLUDE" else include).add(o.name)
        for c, cc in zip(coll.children, coll.collection_children):
            names = {o.name for o in c.all_objects}
            (exclude if cc.light_linking.link_state == "EXCLUDE" else include).update(names)
        link_index[key] = len(link_sets)
        link_sets.append((include, exclude))
    return link_index[key]


def _receiver_mask(name, link_sets):
    """Bit k set when receiver set k includes the object: listed as Include, or, in a set
    with no Include entries, not listed as Exclude."""
    mask = 0
    for k, (include, exclude) in enumerate(link_sets):
        if name not in exclude and (name in include or not include):
            mask |= 1 << k
    return mask


def _light(obj, matrix):
    """core.Light for a Blender light object, or None if it emits nothing."""
    light_data = obj.data
    scale = light_data.energy * 2.0 ** getattr(light_data, "exposure", 0.0)
    color = Vector(light_data.color)
    if getattr(light_data, "use_temperature", False):
        color = color * Vector(light_data.temperature_color)
    if scale <= 0.0 or max(color) <= 0.0:
        return None

    m3 = matrix.to_3x3()
    position = matrix.translation
    forward = (m3 @ Vector((0.0, 0.0, -1.0))).normalized()  # lights emit along local -Z

    l = core.Light()
    l.position[:] = position[:]
    l.flags = core.LIGHT_VISIBLE_CAMERA if getattr(obj, "visible_camera", True) else 0
    for attr, bit in (("visible_diffuse", core.LIGHT_HIDE_DIFFUSE), ("visible_glossy", core.LIGHT_HIDE_GLOSSY),
                      ("visible_transmission", core.LIGHT_HIDE_TRANSMISSION),
                      ("visible_volume_scatter", core.LIGHT_HIDE_SCATTER)):
        if not getattr(obj, attr, True):
            l.flags |= bit
    kind = light_data.type
    if kind in {"POINT", "SPOT"}:
        intensity = color * (scale / (4.0 * math.pi))
        l.type = core.LIGHT_SPOT if kind == "SPOT" else core.LIGHT_POINT
        l.radius = light_data.shadow_soft_size
        l.direction[:] = forward[:]
        l.emission[:] = intensity[:]
        if kind == "SPOT":
            cos_half = math.cos(light_data.spot_size * 0.5)
            l.spot_cos_half = cos_half
            l.spot_smooth = (1.0 - cos_half) * light_data.spot_blend
        l.weight = 4.0 * math.pi * _luminance(intensity)
    elif kind == "SUN":
        irradiance = color * scale
        l.type = core.LIGHT_SUN
        l.radius = light_data.angle * 0.5
        l.direction[:] = (-forward)[:]
        l.emission[:] = irradiance[:]
        l.weight = SUN_WEIGHT_AREA * _luminance(irradiance)
    elif kind == "AREA":
        shape = light_data.shape
        size_x = light_data.size
        size_y = light_data.size_y if shape in {"RECTANGLE", "ELLIPSE"} else light_data.size
        u = m3 @ Vector((size_x, 0.0, 0.0))
        v = m3 @ Vector((0.0, size_y, 0.0))
        disk = shape in {"DISK", "ELLIPSE"}
        area = u.cross(v).length * (math.pi / 4.0 if disk else 1.0)
        if area <= 0.0:
            return None
        normalize = getattr(light_data, "normalize", True)
        radiance = color * (scale / (math.pi * (area if normalize else 1.0)))
        l.type = core.LIGHT_AREA_DISK if disk else core.LIGHT_AREA_RECT
        l.direction[:] = (-u.cross(v).normalized())[:]
        l.u[:] = u[:]
        l.v[:] = v[:]
        l.area = area
        l.emission[:] = radiance[:]
        l.spread = getattr(light_data, "spread", math.pi)
        l.weight = math.pi * area * _luminance(radiance)
    else:
        return None
    return l if l.weight > 0.0 else None


# --- World and camera -------------------------------------------------------------

def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _environment_rotation(node, warnings, ctx=()):
    """World-to-texture rotation from the Environment Texture's Vector input."""
    source, out, ctx = nodes.follow(node.inputs["Vector"], ctx)
    if source is None:
        return Matrix.Identity(3)
    if source.type == "TEX_COORD":
        if out.name != "Generated":
            warnings.add(f"World: texture coordinate {out.name} is treated as Generated")
        return Matrix.Identity(3)
    if source.type != "MAPPING":
        warnings.add(f"World: {source.bl_label} on the environment Vector is ignored")
        return Matrix.Identity(3)
    values = {}
    for name in ("Location", "Rotation", "Scale"):
        sock = source.inputs.get(name)
        if sock is None:
            continue
        v = nodes.constant(sock, ctx)
        if v is None:
            warnings.add(f"World: Mapping {name} is driven by nodes; its own value is used")
            v = tuple(sock.default_value)
        values[name] = v
    upstream, up_out, _ = nodes.follow(source.inputs["Vector"], ctx)
    if upstream is not None and not (upstream.type == "TEX_COORD" and up_out.name == "Generated"):
        warnings.add(f"World: {upstream.bl_label} before the Mapping node is ignored")
    rotation = Euler(values["Rotation"], "XYZ").to_matrix()
    scale = Vector(values["Scale"])
    if min(scale) <= 0.0 or max(scale) - min(scale) > 1e-6 * max(scale):
        warnings.add("World: Mapping scale other than uniform and positive is ignored")
    if source.vector_type == "TEXTURE":
        return rotation.transposed()
    if source.vector_type == "POINT" and Vector(values.get("Location", (0, 0, 0))).length > 0.0:
        warnings.add("World: Mapping location has no effect on directions and is ignored")
    return rotation


def _environment_pixels(image, warnings):
    """Linear float32 RGBA of an environment image, or None."""
    w, h = image.size
    if w == 0 or h == 0:
        warnings.add(f"Image '{image.name}' has no pixels (missing file?)")
        return None
    pixels = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    cs = image.colorspace_settings
    linear = cs.is_data or cs.name in {"Non-Color", "Linear Rec.709", "Linear", "Raw"}
    if not image.is_float and not linear:
        if cs.name != "sRGB":
            warnings.add(f"Image '{image.name}': colour space {cs.name} treated as sRGB")
        rgba = pixels.reshape(-1, 4)
        rgba[:, :3] = _srgb_to_linear(rgba[:, :3])
    elif image.is_float and not linear:
        warnings.add(f"Image '{image.name}': float image in colour space {cs.name} is read as linear")
    return pixels


WORLD_BAKE_WIDTHS = (1024, 2048)  # least and most; a small sun falls between samples at 1024


def _world_direct(world):
    """Whether a world is a Background of a constant colour or of an Environment Texture
    (through a Mapping at most), which the environment takes without a node program."""
    if world is None or world.node_tree is None or not getattr(world, "use_nodes", True):
        return True
    out = _output_node(world.node_tree, "OUTPUT_WORLD")
    if out is None:
        return True
    node, _, ctx = nodes.follow(out.inputs["Surface"])
    if node is None:
        return True
    if node.type != "BACKGROUND" or nodes.constant(node.inputs["Strength"], ctx) is None:
        return False
    source, out_sock, ctx = nodes.follow(node.inputs["Color"], ctx)
    if source is None:
        return True
    if source.type != "TEX_ENVIRONMENT" or out_sock.name != "Color" or source.image is None \
            or source.projection != "EQUIRECTANGULAR":
        return False
    vec, vout, vctx = nodes.follow(source.inputs["Vector"], ctx)
    if vec is None or (vec.type == "TEX_COORD" and vout.name == "Generated"):
        return True
    if vec.type != "MAPPING":
        return False
    up, up_out, _ = nodes.follow(vec.inputs["Vector"], vctx)
    return up is None or (up.type == "TEX_COORD" and up_out.name == "Generated")


def _world_program(materials, world):
    """(first op, length, result register, uses Light Path) of the world's node program,
    appended to the materials' programs; None for a world the environment takes directly."""
    if _world_direct(world):
        return None
    compiled = nodes.compile_world(materials.compiler, world)
    if compiled is None:
        return None
    ops, reg, light_path = compiled
    start = len(materials.ops)
    materials.ops.extend(ops)
    return start, len(ops), reg, light_path


def _world_bake_size(world):
    """(width, height) a world's program bakes at: the width of its largest Environment
    Texture within WORLD_BAKE_WIDTHS, the least with none. Viewport and final alike."""
    width, seen, trees = 0, set(), [world.node_tree]
    while trees:
        tree = trees.pop()
        if tree is None or tree in seen:
            continue
        seen.add(tree)
        for node in tree.nodes:
            if node.type == "TEX_ENVIRONMENT" and node.image is not None:
                width = max(width, node.image.size[0])
            elif node.type == "GROUP":
                trees.append(node.node_tree)
    width = min(max(width, WORLD_BAKE_WIDTHS[0]), WORLD_BAKE_WIDTHS[1])
    return width, width // 2


def _bake_world(session, cache, world, program):
    """Bakes the world program into the environment (and, when it tells camera rays apart,
    what camera rays see)."""
    start, length, reg, light_path = program
    w, h = _world_bake_size(world)
    lighting = session.bake_world(start, length, reg, nodes.LIGHT_PATH["Is Diffuse Ray"] | nodes.LIGHT_PATH["Is Reflection Ray"], w, h)
    camera = session.bake_world(start, length, reg, nodes.LIGHT_PATH["Is Camera Ray"], w, h) if light_path else None
    digest = _digest(lighting, camera if camera is not None else np.zeros(1, np.float32))
    if cache.environment != digest:
        session.set_environment(lighting, w, h)
        session.set_camera_environment(camera, w, h)
        cache.environment = digest
    cache.environment_pixels = None
    cache.environment_source = None


def export_world(session, cache, world, warnings, changes=None, program=None):
    """Sets or removes the environment map. Returns the constant world colour
    (used only when there is no environment map)."""
    if program is not None:
        _bake_world(session, cache, world, program)
        return (0.0, 0.0, 0.0)
    session.set_camera_environment(None)
    env, color = _world_nodes(world, warnings)
    if env is None:
        if cache.environment is not None:
            session.set_environment(None)
            cache.environment = None
        cache.environment_pixels = None
        cache.environment_source = None
        return color
    node, strength, env_ctx = env
    image = node.image
    w, h = image.size
    key = (image.original.as_pointer(), w, h)
    pixels = None
    known = cache.environment_pixels
    if known is not None and known[:3] == key and _unchanged(changes, "images", image):
        pixel_digest = known[3]
    else:
        pixels = _environment_pixels(image, warnings)
        if pixels is None:
            cache.environment_pixels = None
            return MAGENTA
        pixel_digest = _digest(pixels)
        cache.environment_pixels = key + (pixel_digest,)
    rotation = np.array(_environment_rotation(node, warnings, env_ctx), dtype=np.float32)
    scale = np.full(3, strength, dtype=np.float32)
    digest = _digest(np.frombuffer(pixel_digest, dtype=np.uint8), np.array([w, h]), scale, rotation)
    if cache.environment != digest:
        source = key + (pixel_digest,)
        if cache.environment_source == source:
            session.set_environment_transform(scale, rotation)  # same pixels: the map and its grid stand
        else:
            if pixels is None:
                pixels = _environment_pixels(image, warnings)
            session.set_environment(pixels, w, h, scale, rotation)
            cache.environment_source = source
        cache.environment = digest
    return (0.0, 0.0, 0.0)


def _world_nodes(world, warnings):
    """((environment node, strength) or None, constant colour)."""
    if world is None:
        return None, (0.0, 0.0, 0.0)
    tree = world.node_tree
    if tree is None or not getattr(world, "use_nodes", True):
        return None, tuple(world.color[:3])
    out = _output_node(tree, "OUTPUT_WORLD")
    if out is None:
        return None, (0.0, 0.0, 0.0)
    node, _, ctx = nodes.follow(out.inputs["Surface"])
    if node is None:
        return None, (0.0, 0.0, 0.0)
    if node.type != "BACKGROUND":
        warnings.add(f"World: {node.bl_label} is not supported yet (magenta)")
        return None, MAGENTA
    color, strength = node.inputs["Color"], node.inputs["Strength"]
    s = nodes.constant(strength, ctx)
    if s is None:
        warnings.add("World: Strength driven by nodes; its own value is used")
        s = float(strength.default_value)
    s = float(s)
    source, out_sock, ctx = nodes.follow(color, ctx)
    if source is None:
        return None, tuple(c * s for c in out_sock.default_value[:3])
    if source.type != "TEX_ENVIRONMENT" or out_sock.name != "Color" or source.image is None:
        warnings.add(f"World: Background colour from {source.bl_label} is not supported yet (magenta)")
        return None, MAGENTA
    if source.projection != "EQUIRECTANGULAR":
        warnings.add("World: Mirror Ball projection is read as equirectangular")
    return (source, s, ctx), (0.0, 0.0, 0.0)


def _camera(depsgraph):
    scene = depsgraph.scene
    if scene.camera is None:
        raise RuntimeError("Scene has no active camera")
    cam_obj = scene.camera.evaluated_get(depsgraph)
    cam = cam_obj.data

    # view_frame already applies lens, sensor fit, shift and render aspect.
    frame = cam.view_frame(scene=scene)
    xs = [v.x for v in frame]
    ys = [v.y for v in frame]
    z = frame[0].z
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    mw = cam_obj.matrix_world
    rot = mw.to_3x3().normalized()
    origin = mw.translation
    right = rot @ Vector((x1 - x0, 0.0, 0.0))
    up = rot @ Vector((0.0, y1 - y0, 0.0))
    forward = (rot @ Vector((0.0, 0.0, -1.0))).normalized()

    if cam.type == "ORTHO":
        lower_left = rot @ Vector((x0, y0, 0.0))
        return core.Camera.make(origin, lower_left, right, up, forward, ortho=True)
    if cam.type == "CUSTOM":
        # Cycles' camera space: x right, y up, z forward (Blender's -Z).
        dof = cam.dof
        focal_distance = _focal_distance(dof, origin, forward)
        aperture = 1.0 / (2.0 * dof.aperture_fstop) if dof.use_dof and dof.aperture_fstop > 0 else 0.0
        return core.Camera.make_osl(origin, rot @ Vector((1.0, 0.0, 0.0)), rot @ Vector((0.0, 1.0, 0.0)),
                                    forward, osl_camera.sensor_size(cam, scene), aperture,
                                    dof.aperture_ratio, focal_distance)
    if cam.type != "PERSP":
        raise RuntimeError(f"Camera type {cam.type} is not supported yet")
    lower_left = rot @ Vector((x0, y0, z))
    camera = core.Camera.make(origin, lower_left, right, up, forward)
    dof = cam.dof
    if dof.use_dof and dof.aperture_fstop > 0:
        # Cycles: lens radius = focal length / (2 f-number), in scene units.
        unit = scene.unit_settings.scale_length or 1.0
        camera.set_dof(cam.lens * 1e-3 / (2.0 * dof.aperture_fstop) / unit,
                       _focal_distance(dof, origin, forward), dof.aperture_blades, dof.aperture_rotation,
                       dof.aperture_ratio)
    return camera


def _focal_distance(dof, origin, forward):
    if dof.focus_object is not None:
        focus = dof.focus_object.matrix_world.translation - origin
        if dof.focus_subtarget and dof.focus_object.type == "ARMATURE":
            bone = dof.focus_object.pose.bones.get(dof.focus_subtarget)
            if bone is not None:
                focus = dof.focus_object.matrix_world @ bone.head - origin
        return max(focus.dot(forward), 1e-5)
    return dof.focus_distance


def osl_view_camera(depsgraph, perspective_matrix):
    """The scene's Custom camera for the viewport's camera view: the camera frame, where
    Blender draws it in the view (perspective_matrix: the view's world-to-clip), is the
    shader's sensor; the region around it continues the sensor, as Cycles does."""
    camera = _camera(depsgraph)
    cam_obj = depsgraph.scene.camera.evaluated_get(depsgraph)
    xs, ys = [], []
    for v in cam_obj.data.view_frame(scene=depsgraph.scene):
        p = perspective_matrix @ (cam_obj.matrix_world @ v).to_4d()
        xs.append(0.5 + 0.5 * p.x / p.w)
        ys.append(0.5 + 0.5 * p.y / p.w)
    fx0, fx1, fy0, fy1 = min(xs), max(xs), min(ys), max(ys)
    if fx1 - fx0 > 1e-6 and fy1 - fy0 > 1e-6:
        camera.raster[:] = [-fx0 / (fx1 - fx0), -fy0 / (fy1 - fy0), 1.0 / (fx1 - fx0), 1.0 / (fy1 - fy0)]
    return camera


def _set_camera_shader(session, cache, depsgraph, textures):
    """Gives the core the OSL shader of a Custom camera, or removes the last one, and
    loads the image files its texture() calls read (blenser's dirt_map)."""
    cam_obj = depsgraph.scene.camera  # None: the viewport of a scene without a camera
    cam = cam_obj.evaluated_get(depsgraph).data if cam_obj is not None else None
    compiled = osl_camera.compile_camera(cam) if cam is not None and cam.type == "CUSTOM" else None
    shader = compiled[:3] if compiled else None
    if shader != cache.camera_shader:
        session.set_camera_shader(*shader) if shader else session.set_camera_shader()
        cache.camera_shader = shader
    files = compiled[3] if compiled else ()
    if len(files) > 8:
        textures.warnings.add(f"Camera shader reads {len(files)} images; only the first 8 are used")
    session.set_camera_textures([textures.id_for_file(f, cam) for f in files[:8]])


# --- Scene ------------------------------------------------------------------------

def _export_points(session, depsgraph, warnings):
    """Point splats (T-95, first build): the first visible object with a custom property
    mirage_points (path of a TLXP file, core/src/points.h) feeds the final render, placed by
    the object's matrix. Optional properties: mirage_points_radius (m), _albedo (rgb),
    _opacity, _g (phase), _samples, _ambient (rgb), _ao_distance (m, 0 = no AO), _ao_rays (per
    point), _ao_smooth (groups of 64 on each side the AO is averaged over). Real-time
    frames do not show them."""
    for obj in depsgraph.scene.objects:  # empties too (depsgraph.objects lists geometry only)
        path = obj.get("mirage_points")
        if not path or obj.hide_render:
            continue
        path = bpy.path.abspath(str(path))
        m = np.array(obj.matrix_world, dtype=np.float32)
        try:
            session.set_points(path, m, float(obj.get("mirage_points_radius", 0.002)),
                               tuple(obj.get("mirage_points_albedo", (0.8, 0.8, 0.8))),
                               float(obj.get("mirage_points_opacity", 1.0)), float(obj.get("mirage_points_g", 0.0)),
                               int(obj.get("mirage_points_samples", 64)),
                               tuple(obj.get("mirage_points_ambient", (0.0, 0.0, 0.0))),
                               float(obj.get("mirage_points_ao_distance", 0.5)),
                               int(obj.get("mirage_points_ao_rays", 1)), int(obj.get("mirage_points_ao_smooth", 2)))
        except RuntimeError as e:
            warnings.add(f"Points of {obj.name}: {e}")
            session.clear_points()
        return
    session.clear_points()


def _export_decals(session, depsgraph, textures, inst_names, warnings):
    """Dekal's projectors and each instance's receiver layers (decals.py), for the decal op
    in materials with Dekal's surface group."""
    if not decals.NATIVE:
        session.set_decals()
        return
    pages = decals.page_nodes(bpy.data)
    rows, notes = decals.export(depsgraph, lambda name: textures.id_for(pages[name]) if name in pages else -1)
    for note in notes:
        warnings.add(note)
    if not len(rows):
        session.set_decals()
        return
    masks = {}
    for name in inst_names:
        if name not in masks:
            obj = bpy.data.objects.get(name)
            masks[name] = decals.layer_mask(obj) if obj is not None else 0
    session.set_decals(rows, np.array([masks[n] for n in inst_names], np.uint32))


def export_scene(session, depsgraph, changes=None, camera=None, refit=False, motion=None, background=False):
    """Fills the session from the evaluated depsgraph, reusing unchanged meshes and
    textures from earlier renders. changes: Changes since the last export of this
    session, or None to read everything. camera: core.Camera, or None for the scene
    camera. refit: a mesh whose vertices moved but whose topology did not gets new
    positions and a refitted tree instead of a new upload (real-time viewport). motion:
    instance_motion's result (object motion blur), or None. background: what can wait is built
    on a thread (the viewport's stroke table, strokes.poll_build uploads it).
    Returns (stats string, warnings, world colour); the cache's signature then tells
    whether anything but the camera differs from the last export."""
    session.clear_instances()
    cache = SceneCache.of(session)
    warnings = Warnings()
    mesh_reuse = _Reuse(cache.meshes, session.remove_mesh)
    texture_reuse = _Reuse(cache.textures, session.remove_texture)
    textures = TextureTable(session, warnings, texture_reuse, cache, changes, texture_limit(depsgraph))
    textures.plan(depsgraph, depsgraph.view_layer.material_override)
    materials = MaterialTable(textures, warnings, cache.material_ids)
    override = depsgraph.view_layer.material_override  # View Layer > Filter > Material Override
    geometry = {}  # this export's cache.geometry
    mesh_ids = {}
    ribbons = curves.ribbon_subdivisions(depsgraph.scene)  # hair shape, a scene setting
    emitters = {}  # mesh key -> arrays restricted to emissive triangles
    emissive_positions, emissive_uvs, emissive_materials, emissive_instances = [], [], [], []
    lights = []
    # Per instance, added in bulk after the loop: mesh id, 16 matrix floats, ray
    # visibility, random id and Object Info (colour, pass index); emitter instances.
    inst_mesh, inst_matrix, inst_visibility, inst_random, inst_info = [], [], [], [], []
    inst_emitters = []  # (mesh key, instance index)
    inst_links = {}  # instance index: an emissive mesh's linking, Session.set_emitter_links
    inst_motion = []  # (instance index, matrix at shutter open, at close): object motion blur
    inst_holdout = []
    inst_names = []
    holdout_objects = _holdout_objects(depsgraph.view_layer)
    per_object = {}  # evaluated object and data -> (mesh key, visibility, info, name hash, stable key)
    attr_values = {}  # per_object key -> its Object attribute value (Attribute node, type Object)
    geometry_by_object = {}  # this export's cache.geometry_by_object
    mesh_keys = {}  # this export's cache.mesh_keys
    num_tris = 0
    num_read = 0
    num_refit = 0

    link_sets = []  # light linking: (include names, exclude names) per receiver collection
    link_index = {}
    block_sets = []  # shadow linking: the same per blocker collection
    block_index = {}
    cap_planes = caps.cap_specs(depsgraph.scene)  # (plane, bounds): planes, then box faces
    displace_jobs = []  # (mesh id, arrays, triangle materials, displacing material ids, object matrix)
    cap_jobs = []  # (object, its instance index, material id): section caps
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type == "LIGHT":
            light = _light(obj, inst.matrix_world)
            if light is not None:
                k = _light_link_set(obj, link_sets, link_index)
                if k is not None:
                    light.flags |= core.LIGHT_LINKED | (k << 8)
                k = _light_link_set(obj, block_sets, block_index, "blocker_collection", 31)
                if k is not None:
                    light.flags |= core.LIGHT_SHADOW_LINKED | (k << 16)
                lights.append(light)
            continue
        if obj.type == "VOLUME":
            grid_volume = _volume_object(obj, session, materials, cache, texture_reuse, mesh_reuse, warnings)
            if grid_volume is not None:
                mesh_id, texspace = grid_volume
                inst_mesh.append(mesh_id)
                inst_holdout.append(1.0 if obj.original.is_holdout or obj.original.name in holdout_objects else 0.0)
                inst_names.append(obj.original.name)
                inst_matrix.extend([v for row in inst.matrix_world for v in row])
                inst_visibility.append(_ray_visibility(obj))
                inst_random.append(inst.random_id if inst.is_instance else _name_hash(obj.name))
                inst_info.append((*obj.color, float(obj.pass_index), 0.0, 0.0, 0.0, *texspace))
            continue
        if obj.type not in GEOMETRY_TYPES:
            continue
        is_instance = inst.is_instance
        if is_instance:  # an instancer's object can carry other data per instance
            data = obj.data
            per_key = (obj.as_pointer(), data.as_pointer() if data is not None else 0)
        else:
            data, per_key = None, obj.as_pointer()
        per = per_object.get(per_key)
        if per is None:
            # Instances of one object share its evaluated data; materials can differ per object.
            slot_materials = _object_materials(obj)
            if override is not None:
                slot_materials = [override] * max(len(slot_materials), 1)
            mat_key = tuple(m.as_pointer() if m else 0 for m in slot_materials)
            # Evaluated data gets new addresses in each depsgraph (each F12 render has its
            # own); the original object and data keep theirs. Not for geometry that an
            # instancer makes (its object is the instancer): one key, many meshes.
            # (An evaluated mesh's .original is itself; the original object's data is the key.)
            orig_data = obj.original.data
            by_object = None
            if orig_data is not None and \
                    not (inst.is_instance and inst.parent is not None and obj.original == inst.parent.original):
                by_object = (obj.original.as_pointer(), orig_data.as_pointer(),
                             tuple(m.original.as_pointer() if m else 0 for m in slot_materials),
                             _modifier_signature(obj.original))
            if (by_object is not None and not is_instance and changes is not None and changes.new_depsgraph
                    and _unchanged(changes, "objects", obj) and by_object in cache.geometry_by_object):
                # Final render of an unchanged object: keyed by the original, so its
                # evaluated data is never touched (Blender builds render subdivision then).
                key = by_object
            else:
                if data is None:
                    data = obj.data
                key = (data.as_pointer() if data is not None else obj.as_pointer(), mat_key)
            per = per_object[per_key] = (
                key, _ray_visibility(obj), (*obj.color, float(obj.pass_index), 0.0, 0.0, 0.0,
                                            *_texture_space(obj)),
                _name_hash(obj.name), by_object)
        key = per[0]
        if key not in mesh_ids:  # first instance of this object: slot_materials and mat_key are set
            by_object = per[4]
            entry = None
            if _unchanged(changes, "objects", obj):
                entry = None if changes.new_depsgraph else cache.geometry.get(key)
                entry = entry or cache.geometry_by_object.get(by_object)
            arrays = None
            colors = materials.reads_colors(slot_materials)
            if entry is None:
                arrays = _mesh_arrays(obj, colors, ribbons)
                entry = _Geometry(arrays) if arrays is not None else _NO_GEOMETRY
                num_read += 1
            geometry[key] = entry
            if entry is _NO_GEOMETRY:
                mesh_ids[key] = -1
            else:
                lookup = np.array([materials.id_for(m) for m in slot_materials] or [0], dtype=np.uint32)
                tri_materials = lookup[np.clip(entry.slots, 0, len(lookup) - 1)]

                # A cached hair entry may predate a change of the scene's hair shape.
                digest = _digest(np.frombuffer(entry.digest, dtype=np.uint8), lookup,
                                 np.array([ribbons]) if entry.curves else None)
                topology = _digest(np.frombuffer(entry.topology, dtype=np.uint8), lookup)

                # Evaluated data gets a new address with each evaluation; the original object does not.
                stable = (obj.original.as_pointer(), mat_key)

                displaced = [materials.id_for(m) for m in slot_materials if _true_displacement(m)]

                def upload(obj=obj, arrays=arrays, tri_materials=tri_materials, stable=stable, topology=topology,
                           colors=colors, displaced=displaced, matrix=np.array(inst.matrix_world, np.float32),
                           texspace=_texture_space(obj)):
                    nonlocal num_refit
                    a = arrays if arrays is not None else _mesh_arrays(obj, colors, ribbons)
                    old_digest, old_topology = cache.mesh_keys.get(stable, (None, None))
                    if (refit and old_topology == topology and old_digest in mesh_reuse.table
                            and old_digest not in mesh_reuse.used):
                        mesh_id = mesh_reuse.table.pop(old_digest)
                        if a.get("radius") is not None:
                            session.update_curves(mesh_id, curves.points(a), a["info"])
                        else:
                            session.update_mesh(mesh_id, a["positions"], a["normals"])
                        num_refit += 1
                        return mesh_id
                    if a.get("radius") is not None:  # hair: no displacement, colours or rest (as Cycles)
                        return session.add_curves(curves.points(a), a["indices"][:, 0], tri_materials,
                                                  int(a["ribbons"][0]), a["info"])
                    mesh_id = session.add_mesh(a["positions"], a["indices"], a["normals"], a["uvs"],
                                               tri_materials)
                    if a["colors"] is not None:
                        session.set_mesh_colors(mesh_id, a["colors"])
                    if a["rest"] is not None:
                        session.set_mesh_rest(mesh_id, a["rest"][a["indices"]])
                    if obj.type in ("CURVES", "POINTCLOUD"):
                        session.set_mesh_flags(mesh_id, core.MESH_ROUND)
                    if displaced:  # moved once the materials are on the GPU
                        displace_jobs.append((mesh_id, a, tri_materials, displaced, matrix, texspace))
                    return mesh_id

                mesh_ids[key] = mesh_reuse.get(digest, upload)
                mesh_keys[stable] = (digest, topology)
                num_tris += len(entry.indices)
                emissive_ids = np.array([materials.is_emissive(i) for i in range(len(materials.materials))])
                mask = emissive_ids[tri_materials]
                if mask.any() and not entry.curves:  # emissive hair is not light-sampled (as Cycles)
                    emitters[key] = {
                        "positions": entry.positions,
                        "indices": entry.indices[mask],
                        "uvs": entry.uvs[mask] if entry.uvs is not None else None,
                        "materials": tri_materials[mask],
                    }
        if per[4] is not None:  # every object sharing the mesh, for the next final render
            geometry_by_object.setdefault(per[4], geometry[key])
        mesh_id = mesh_ids[key]
        if mesh_id < 0:
            continue
        if key in emitters:
            k = _light_link_set(obj, link_sets, link_index)
            b = _light_link_set(obj, block_sets, block_index, "blocker_collection", 31)
            if k is not None or b is not None:
                inst_links[len(inst_mesh)] = (0 if k is None else k + 1) | (0 if b is None else b + 1) << 16
            inst_emitters.append((key, len(inst_mesh)))
        if motion:
            poses = motion.get(_instance_key(inst))
            if poses is not None:
                inst_motion.append((len(inst_mesh), *poses))
        inst_mesh.append(mesh_id)
        inst_holdout.append(1.0 if obj.original.is_holdout or obj.original.name in holdout_objects else 0.0)
        inst_names.append(obj.original.name)
        inst_matrix.extend([v for row in inst.matrix_world for v in row])
        inst_visibility.append(per[1])
        # Object Info Random: Cycles hashes an instance's random id, or a plain object's name.
        inst_random.append(inst.random_id if inst.is_instance else per[3])
        row = per[2]
        names = materials.compiler.object_attrs
        if names:
            value = attr_values.get(per_key)
            if value is None:
                value = attr_values[per_key] = _object_attribute(obj, names[0])
            row = row[:5] + value + row[8:]
        inst_info.append(row)
        if cap_planes and not is_instance and obj.type == "MESH":
            first = _object_materials(obj)
            first = override if override is not None else (first[0] if first else None)
            cap_jobs.append((obj, len(inst_mesh) - 1, materials.id_for(first)))

    for obj, i, mat_id in cap_jobs:  # section caps: one mesh per object, identity transform
        matrix = Matrix(np.array(inst_matrix[16 * i:16 * i + 16]).reshape(4, 4).tolist())
        normals, parts = [], []
        for plane, bounds in cap_planes:
            tris = caps.object_caps(obj, matrix, [plane], bounds)
            if len(tris):
                parts.append(tris)
                n = np.array(plane[:3], np.float32)
                normals.append(np.repeat((n / np.linalg.norm(n))[None], len(tris), axis=0))
        if not parts:
            continue
        positions, indices, corner_normals = caps.cap_arrays(np.concatenate(parts), np.concatenate(normals))
        mesh_id = session.add_mesh(positions, indices, corner_normals, None,
                                   np.full(len(indices), mat_id, np.uint32))
        inst_mesh.append(mesh_id)
        inst_holdout.append(inst_holdout[i])
        inst_names.append(inst_names[i])
        inst_matrix.extend([1.0 if r == c else 0.0 for r in range(4) for c in range(4)])
        inst_visibility.append(inst_visibility[i])
        inst_random.append(inst_random[i])
        inst_info.append(inst_info[i])
        num_tris += len(indices)

    matrices = np.array(inst_matrix, dtype=np.float32).reshape(-1, 4, 4)
    session.add_instances(inst_mesh, matrices, inst_visibility)
    if inst_motion:
        session.set_instance_motion([m[0] for m in inst_motion], [m[1] for m in inst_motion],
                                    [m[2] for m in inst_motion])
    info = np.zeros((len(inst_mesh), 20), np.float32)
    info[:, :3] = matrices[:, :3, 3]
    info[:, 3] = _hash_floats(np.array(inst_random, dtype=np.int64))
    info[:, 4:] = np.array(inst_info, dtype=np.float32).reshape(-1, 16)
    info[:, 15] = np.array(inst_holdout, dtype=np.float32)  # Object > Visibility > Holdout, collection holdout
    if link_sets:  # light linking: receiver mask bits, stored as float bits
        masks = np.array([_receiver_mask(n, link_sets) for n in inst_names], dtype=np.uint32)
        info[:, 19] = masks.view(np.float32)
    session.set_instance_info(info)
    # shadow linking: blocker masks, with the receiver sets' include/exclude rule
    session.set_shadow_sets(np.array([_receiver_mask(n, block_sets) for n in inst_names], dtype=np.uint32)
                            if block_sets else None)
    links = None
    if inst_links:
        links = np.zeros(len(inst_mesh), np.uint32)
        links[list(inst_links)] = list(inst_links.values())
    session.set_emitter_links(links)
    _export_decals(session, depsgraph, textures, inst_names, warnings)
    _export_points(session, depsgraph, warnings)
    cache.stroke_inputs =({mesh_ids[k]: g for k, g in geometry.items() if mesh_ids.get(k, -1) >= 0}, inst_mesh, matrices)
    strokes.export_strokes(session, cache, depsgraph.scene, *cache.stroke_inputs, background=background)
    for key, i in inst_emitters:
        emitter, matrix = emitters[key], matrices[i]
        world = emitter["positions"] @ matrix[:3, :3].T + matrix[:3, 3]
        emissive_positions.append(world[emitter["indices"]])
        uvs = emitter["uvs"]
        emissive_uvs.append(uvs if uvs is not None else np.zeros((len(emitter["indices"]), 3, 2), np.float32))
        emissive_materials.append(emitter["materials"])
        emissive_instances.append(np.full(len(emitter["indices"]), i, np.uint32))
    # Instances are cleared, so meshes that no object uses any more can go.
    if camera is None:
        _set_camera_shader(session, cache, depsgraph, textures)
    else:
        # Viewport (RS and RT): the shader is loaded in any view, so switching to camera
        # view needs no new export; outside camera view a broken shader only warns.
        try:
            _set_camera_shader(session, cache, depsgraph, textures)
        except RuntimeError as e:
            if camera.ortho == core.CAMERA_OSL:
                raise
            warnings.add(str(e))
    mesh_reuse.drop_unused()
    texture_reuse.drop_unused()
    cache.geometry = geometry
    cache.geometry_by_object = geometry_by_object
    cache.mesh_keys = mesh_keys
    cache.image_digests = textures.digests
    cache.image_stamps = textures.stamps
    textures.loader.close()

    # Many small emitters of unknown strength (node-driven, such as dust particles) would
    # take light samples from the real lights; leave them to BSDF hits (unbiased). So are
    # the materials whose Cycles Emission Sampling is None, as Cycles: their emission may
    # depend on the ray type (Light Path), which a light sample would read differently; and,
    # as Cycles, those on Auto whose estimated emission is at most 0.5.
    if emissive_materials:
        tri_mats = np.concatenate(emissive_materials)
        ids, counts = np.unique(tri_mats, return_counts=True)
        skip = [int(i) for i, c in zip(ids, counts)
                if (c > NO_NEE_TRIANGLES and materials.emission_from_nodes(int(i)))
                or int(i) in materials.no_light_sampling
                or (int(i) in materials.auto_light_sampling and materials.emission_estimate(int(i)) <= 0.5)]
        if skip:
            for i in skip:
                materials.materials[i].material_flags |= core.MATERIAL_NO_NEE
            keep = ~np.isin(tri_mats, skip)
            emissive_positions = [np.concatenate(emissive_positions)[keep]]
            emissive_uvs = [np.concatenate(emissive_uvs)[keep]]
            emissive_instances = [np.concatenate(emissive_instances)[keep]]
            emissive_materials = [tri_mats[keep]] if keep.any() else []
    world_program = _world_program(materials, depsgraph.scene.world)
    table = materials.table()
    session.set_node_program(materials.ops, np.array(materials.compiler.consts, dtype=np.float32).reshape(-1, 4))
    session.set_materials(table)
    for mesh_id, a, tri_materials, displaced, matrix, texspace in displace_jobs:
        _displace(session, mesh_id, a, tri_materials, displaced, matrix, texspace)
    session.set_volumes(list(materials.volumes.values()))
    session.set_lights(lights)
    if emissive_materials:
        emissive = (np.concatenate(emissive_positions), np.concatenate(emissive_uvs),
                    np.concatenate(emissive_materials))
        session.set_emissive_triangles(*emissive, instances=np.concatenate(emissive_instances))
    else:
        emissive = (None, None, None)
        session.set_emissive_triangles(None, None, [])
    world_color = export_world(session, cache, depsgraph.scene.world, warnings, changes, world_program)
    if camera is None:
        camera = _camera(depsgraph)
    session.set_camera(camera)

    def raw(structs):
        return np.frombuffer(b"".join(bytes(x) for x in structs), dtype=np.uint8)

    cache.signature = _digest(
        raw(table), raw(materials.ops), np.array(materials.compiler.consts, dtype=np.float32), raw(lights), *emissive, np.array(world_color, dtype=np.float32),
        np.frombuffer(cache.environment or b"", dtype=np.uint8),
        np.array([inst_mesh, inst_visibility], dtype=np.int32), matrices,
        np.array([getattr(cache, "stroke_version", 0)], dtype=np.int64))
    cache.shading_signature = _digest(
        raw(table), raw(materials.ops), np.array(materials.compiler.consts, dtype=np.float32), raw(lights), np.array([sum(len(m) for m in emissive_materials)]),
        np.array(world_color, dtype=np.float32), np.frombuffer(cache.environment or b"", dtype=np.uint8))

    num_meshes = len({v for v in mesh_ids.values() if v >= 0})
    num_emissive = sum(len(m) for m in emissive_materials)
    refitted = f", {num_refit} refitted" if num_refit else ""
    stats = (f"{num_meshes} meshes ({mesh_reuse.reused} reused, {num_read} read{refitted}), "
             f"{len(inst_mesh)} instances, "
             f"{num_tris:,} triangles, {len(lights)} lights, {num_emissive:,} emissive triangles, "
             f"{len(textures.ids)} textures ({texture_reuse.reused} reused), "
             f"world {'map' if cache.environment is not None else 'colour'}")
    return stats, warnings.messages, world_color
