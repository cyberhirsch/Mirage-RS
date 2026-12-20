"""T-95 point splats, first build: cornell box with N million points.
  1. a thin sheet (clustered) and a uniform box, timed: point shade and splat per sample, peak card memory
     (the job samples nvidia-smi), path render without points beside;
  2. bit-equal images: the sheet in random order against the same points in another order, resident
     against streamed (TLX_POINTS_STREAM=1), and a repeat;
  3. look: a 2 M point sheet as Mirage splats against Cycles rendering the same points as spheres
     (Geometry Nodes Mesh to Points), side by side with burn-in, mean ratios.
    blender -b --factory-startup --python scripts/points_test.py -- out_dir [N_millions] [res] [spp]"""
import hashlib
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import core, export  # noqa: E402

args = T.script_args()
OUT = args[0]
NM = float(args[1]) if len(args) > 1 else 100.0
RES = int(args[2]) if len(args) > 2 else 512
SPP = int(args[3]) if len(args) > 3 else 64
os.makedirs(OUT, exist_ok=True)
os.environ["TLX_POINTS_VERBOSE"] = "1"  # prints the visibility cell
TMP = os.environ.get("TLX_POINTS_TMP", "/tmp/tlx_points")
os.makedirs(TMP, exist_ok=True)

M6 = os.path.join(os.getcwd(), "scripts", "milestone6_tests.py")
ns = {"__file__": M6}
src = open(M6).read()
exec(src.split("def read_exr")[0].replace("TESTS = args[1:]", "TESTS = []"), ns)
exec("def build_cornell" + src.split("def build_cornell")[1].split("def adaptive")[0], ns)


def write_tlxp(path, pos):
    with open(path, "wb") as f:
        f.write(b"TLXP")
        f.write(np.array([1], np.uint32).tobytes())
        f.write(np.array([len(pos)], np.uint64).tobytes())
        f.write(np.array([0, 0, 0, 0], np.uint32).tobytes())
        f.write(np.ascontiguousarray(pos, np.float32).tobytes())


def sheet(n, rng):
    p = np.empty((n, 3), np.float32)
    p[:, 0] = rng.uniform(-0.9, 0.9, n)
    p[:, 1] = rng.uniform(-0.9, 0.9, n)
    p[:, 2] = 0.25 + 0.004 * rng.standard_normal(n, dtype=np.float32)
    return p


def box(n, rng):
    p = np.empty((n, 3), np.float32)
    p[:, 0] = rng.uniform(-0.5, 0.5, n)
    p[:, 1] = rng.uniform(-0.5, 0.5, n)
    p[:, 2] = rng.uniform(0.6, 1.6, n)
    return p


def digest(img):
    return hashlib.sha1(np.ascontiguousarray(img, np.float32).tobytes()).hexdigest()[:16]


scene = ns["build_cornell"](RES)
T.setup_mirage(scene, SPP)
holder = bpy.data.objects.new("points_holder", None)
scene.collection.objects.link(holder)

rng = np.random.default_rng(95)
n = int(NM * 1e6)
t0 = time.perf_counter()
files = {}
pts = sheet(n, rng)
files["sheet"] = os.path.join(TMP, "sheet.tlxp")
write_tlxp(files["sheet"], pts)
order = np.argsort(pts[:, 0], kind="stable")
files["sheet_xsorted"] = os.path.join(TMP, "sheet_xsorted.tlxp")
write_tlxp(files["sheet_xsorted"], pts[order])
del pts, order
files["box"] = os.path.join(TMP, "box.tlxp")
write_tlxp(files["box"], box(n, rng))
print(f"PTS files written: {n} points each, {time.perf_counter() - t0:.1f} s", flush=True)

session = core.Session()
RADIUS = 0.0005


def render_with(path, label, stream=False):
    if path:
        holder["mirage_points"] = path
        holder["mirage_points_radius"] = RADIUS
        holder["mirage_points_samples"] = SPP
    elif "mirage_points" in holder:
        del holder["mirage_points"]
    os.environ["TLX_POINTS_STREAM"] = "1" if stream else "0"
    session.clear_points()
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    t1 = time.perf_counter()
    _, warns, world = export.export_scene(session, depsgraph)
    t_export = time.perf_counter() - t1
    for w in warns:
        print(f"PTS {label} warning: {w}", flush=True)
    session.set_settings(world_color=world, max_bounces=12)
    t1 = time.perf_counter()
    session.render_samples(RES, RES, 0, SPP, readback=False)
    t_path = time.perf_counter() - t1
    t1 = time.perf_counter()
    img = session.get_pass(core.PASS_COMBINED, RES, RES).reshape(RES, RES, 4)
    t_resolve = time.perf_counter() - t1
    st = session.point_stats()
    print(f"PTS {label}: export {t_export:.2f} s (read {st['read_ms']:.0f} sort {st['sort_ms']:.0f} encode "
          f"{st['encode_ms']:.0f} upload {st['upload_ms']:.0f} ms), path {t_path:.2f} s for {SPP} spp, resolve "
          f"{t_resolve:.3f} s (shade {st['shade_ms']:.1f} ms, splat {st['splat_ms']:.1f} ms for {st['samples']} "
          f"samples = {st['splat_ms'] / max(st['samples'], 1):.2f} ms per sample), resident {st['resident']}, "
          f"card {st['device_bytes'] / 1e9:.2f} GB, pinned host {st['host_bytes'] / 1e9:.2f} GB, "
          f"mean {img[:, :, :3].mean():.5f}, sha1 {digest(img)}", flush=True)
    return img


# AO variants (label, rays per point, groups averaged on each side); ambient 0.5, AO 0.5 m.
AMBIENT = float(os.environ.get("TLX_POINTS_AMBIENT", "0.5"))
AO_VARIANTS = [("1 ray", 1, 0), ("4 rays", 4, 0), ("16 rays", 16, 0), ("1 ray +-2", 1, 2), ("4 rays +-2", 4, 2)]


def set_ao(rays, smooth):
    holder["mirage_points_ambient"] = (AMBIENT, AMBIENT, AMBIENT)
    holder["mirage_points_ao_distance"] = 0.5
    holder["mirage_points_ao_rays"] = rays
    holder["mirage_points_ao_smooth"] = smooth


base = render_with(None, "no points")
for vlabel, rays, smooth in AO_VARIANTS:
    set_ao(rays, smooth)
    a = render_with(files["sheet"], f"[{vlabel}] sheet random order")
    b = render_with(files["sheet_xsorted"], f"[{vlabel}] sheet x-sorted order")
    c = render_with(files["sheet"], f"[{vlabel}] sheet random order, streamed", stream=True)
    d = render_with(files["sheet"], f"[{vlabel}] sheet random order, repeat")
    for name, x in (("x-sorted", b), ("streamed", c), ("repeat", d)):
        diff = np.abs(a - x)
        print(f"PTS [{vlabel}] equal sheet vs {name}: {'BIT-EQUAL' if digest(a) == digest(x) else 'DIFFERENT'}, "
              f"max |diff| {diff.max():.3g}, pixels differing {int((diff.max(axis=2) > 0).sum())}", flush=True)
set_ao(4, 2)
bx = render_with(files["box"], "[4 rays +-2] box")
session.clear_points()
for k in files.values():
    os.remove(k)
T.save_png([base[:, :, :3], a[:, :, :3], bx[:, :, :3]], os.path.join(OUT, "points_cornell.png"),
           labels=["Mirage RS, no points", f"Mirage RS + {NM:g} M sheet", f"Mirage RS + {NM:g} M box"])

# --- Look against Cycles: the same 2 M points as Cycles spheres. ------------------------------
NL, RL = 2_000_000, 0.003
look = sheet(NL, np.random.default_rng(7))
lf = os.path.join(TMP, "look.tlxp")
write_tlxp(lf, look)
me = bpy.data.meshes.new("look_pts")
me.vertices.add(NL)
me.vertices.foreach_set("co", look.ravel())
me.update()
obj = bpy.data.objects.new("look_pts", me)
scene.collection.objects.link(obj)
ng = bpy.data.node_groups.new("mesh_to_points", "GeometryNodeTree")
ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
mp, sm = ng.nodes.new("GeometryNodeMeshToPoints"), ng.nodes.new("GeometryNodeSetMaterial")
mp.inputs["Radius"].default_value = RL
mat, _ = T.principled_material("foam", base_color=(0.8, 0.8, 0.8), roughness=1.0)
sm.inputs["Material"].default_value = mat
ng.links.new(gi.outputs[0], mp.inputs["Mesh"])
ng.links.new(mp.outputs[0], sm.inputs["Geometry"])
ng.links.new(sm.outputs[0], go.inputs[0])
mod = obj.modifiers.new("points", "NODES")
mod.node_group = ng

holder["mirage_points"] = lf
holder["mirage_points_radius"] = RL
holder["mirage_points_samples"] = SPP
holder["mirage_points_albedo"] = (0.8, 0.8, 0.8)
os.environ["TLX_POINTS_STREAM"] = "0"
obj.hide_render = True
T.setup_mirage(scene, SPP)
from mirage import engine as tlx_engine  # noqa: E402


def render_mirage(path):
    """F12 render; the burn-in time includes the passes, where the point shade and splat run."""
    img, _ = T.render(scene, path)
    rs = tlx_engine.render_stats
    tm = rs["sampling_s"] + rs["passes_s"]
    return T.remember(img, T.engine_label(scene), tm), tm


mirs = []
for label, rays, smooth in AO_VARIANTS:
    set_ao(rays, smooth)
    img, tm = render_mirage(os.path.join(OUT, "look_mirage.exr"))
    mirs.append((label, img, tm))
# Tiling diagnostic: the pick with one lighting term at a time.
terms = []
pick_ao = next((v for v in AO_VARIANTS if v[0] == os.environ.get("TLX_POINTS_PICK")), AO_VARIANTS[0])
for term in ("direct", "ambient"):
    set_ao(pick_ao[1], pick_ao[2])
    os.environ["TLX_POINTS_TERM"] = term
    img, tm = render_mirage(os.path.join(OUT, "look_mirage.exr"))
    terms.append((f"{pick_ao[0]} {term} only", img, tm))
os.environ.pop("TLX_POINTS_TERM", None)
obj.hide_render = False
del holder["mirage_points"]
T.setup_cycles(scene, SPP)
cyc, tc = T.render(scene, os.path.join(OUT, "look_cycles.exr"))
os.remove(lf)

# Panel means in linear light; boxes measured on the 512 px look image (x0, x1, y0, y1 from the
# top), scaled to RES and flipped to the arrays' bottom-up rows.
REGIONS = {"sheet left": (45, 110, 412, 440), "sheet right": (425, 462, 402, 425),
           "sheet front": (150, 250, 437, 447), "floor below sheet": (150, 350, 490, 505),
           "back wall": (200, 300, 150, 200)}


def panel(img, box):
    f = RES / 512.0
    x0, x1, y0, y1 = (int(round(v * f)) for v in box)
    return float(img[RES - y1:RES - y0, x0:x1].mean())


print(f"PTS look 2 M sheet r {RL} m, Cycles {tc:.2f} s; panel means (linear) Cycles / Mirage variants:", flush=True)
for name, box in REGIONS.items():
    c = panel(cyc, box)
    row = " | ".join(f"{label}: {panel(img, box):.4f} ({panel(img, box) / max(c, 1e-9):.3f} x)"
                     for label, img, _ in mirs)
    print(f"PTS look {name:18s} Cycles {c:.4f} | {row}", flush=True)


def spread(img, box):
    """Blotchiness: std of luminance after a 3 px box blur, relative to the mean, over the box."""
    f = RES / 512.0
    x0, x1, y0, y1 = (int(round(v * f)) for v in box)
    lum = img[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722])
    pad = np.pad(lum, 1, mode="edge")
    blur = sum(pad[1 + dy:1 + dy + lum.shape[0], 1 + dx:1 + dx + lum.shape[1]]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
    r = blur[RES - y1:RES - y0, x0:x1]
    return float(r.std() / max(r.mean(), 1e-9))


for name in ("sheet front", "sheet left"):
    print(f"PTS look spread {name:12s} (3 px blur, std / mean): Cycles {spread(cyc, REGIONS[name]):.4f} | "
          + " | ".join(f"{label}: {spread(img, REGIONS[name]):.4f}" for label, img, _ in mirs), flush=True)
for label, img, tm in mirs:
    print(f"PTS look Mirage {label}: {tm:.2f} s, mean ratio whole image {T.mean_ratio(img, cyc)}", flush=True)
T.save_png([cyc] + [img for _, img, _ in mirs], os.path.join(OUT, "look_variants.png"))
for label, img, tm in terms:
    print(f"PTS look term {label}: {tm:.2f} s, spread sheet front {spread(img, REGIONS['sheet front']):.4f}, "
          f"sheet left {spread(img, REGIONS['sheet left']):.4f}, mean sheet front "
          f"{panel(img, REGIONS['sheet front']):.4f}", flush=True)
T.save_png([img for _, img, _ in terms], os.path.join(OUT, "look_terms.png"))
pick = os.environ.get("TLX_POINTS_PICK")
for label, img, _ in mirs:
    if label == pick:
        T.save_png([cyc, img], os.path.join(OUT, "look_compare.png"))
        print(f"PTS look_compare.png: Cycles | Mirage {label}", flush=True)
print("PTS done", flush=True)
