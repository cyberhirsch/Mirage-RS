"""NPR-2: painted strokes. Renders and table checks:

1. long strokes: a sphere and a subdivided Suzanne (character mesh) at Stretch 3 shade in flat
   patches that are longer than at Stretch 1;
2. no smooth patches: every lit 8 x 8 block of those renders is mostly flat;
3. strokes fixed to objects: with Anchor Object, moving object, camera and light together
   leaves the image unchanged (Anchor World changes it); a deforming mesh (shape key) keeps
   the same stroke cells;
4. silhouette erode and spill change pixels only near silhouettes;
5. Bands only, Strokes only and both render, and differ.

    blender -b --factory-startup --python scripts/strokes_test.py -- [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
OUT = os.path.abspath(argv[0] if argv else os.path.join(T.ROOT, "build", "strokes"))
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def build(kind="sphere", res=(480, 360)):
    scene = T.empty_scene(*res)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    mat = T.diffuse_material("white", (0.8, 0.8, 0.8))
    if kind == "plane":  # facing the camera: stroke shapes without foreshortening
        obj = T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=6.0, rotation=(math.radians(90), 0, 0))
    elif kind == "sphere":
        obj = T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, radius=1.0,
                           segments=96, ring_count=48)
    else:
        obj = T.add_object(bpy.ops.mesh.primitive_monkey_add, mat, smooth=True, size=2.0)
        mod = obj.modifiers.new("subd", "SUBSURF")
        mod.levels = mod.render_levels = 2
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(50), 0, math.radians(30)), angle=0.0)
    T.add_camera(scene, (0, -4.5, 0), (math.radians(90), 0, 0), lens=50)
    T.setup_mirage(scene, 1, bounces=0)
    p = scene.mirage
    p.mode = "NPR"
    p.npr_use_bands = False
    p.npr_use_lines = False
    scene.mnpr_use_strokes = True
    scene.mnpr_stroke_size = 0.12
    scene.mnpr_stroke_stretch = 3.0
    scene.mnpr_stroke_strength = 1.0
    return scene, obj


def render(scene, name):
    return T.render(scene, os.path.join(OUT, name + ".exr"))[0][:, :, 0]


def flat_mask(img):
    """Pixels equal to a 4-neighbour (inside a flat stroke)."""
    eq = np.zeros(img.shape, bool)
    for axis in (0, 1):
        same = np.abs(np.diff(img, axis=axis)) < 1e-5
        if axis == 0:
            eq[1:] |= same
            eq[:-1] |= same
        else:
            eq[:, 1:] |= same
            eq[:, :-1] |= same
    return eq


def smooth_blocks(img, lit=0.02, block=8):
    flat = flat_mask(img)
    h, w = img.shape
    h, w = h - h % block, w - w % block
    litb = (img[:h, :w] > lit).reshape(h // block, block, w // block, block).all(axis=(1, 3))
    flatb = flat[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))
    return int(np.sum(litb & (flatb < 0.5))), int(np.sum(litb))


def patches(img, lit):
    """Connected flat patches: a label per pixel (-1 outside), equal 4-neighbours joined."""
    h, w = img.shape
    on = img > lit
    label = np.where(on, np.arange(h * w).reshape(h, w), h * w)
    joins = [(np.abs(img[1:] - img[:-1]) < 1e-5) & on[1:] & on[:-1],
             (np.abs(img[:, 1:] - img[:, :-1]) < 1e-5) & on[:, 1:] & on[:, :-1]]
    while True:
        old = label.copy()
        m = np.minimum(label[1:], label[:-1])
        label[1:] = np.where(joins[0], m, label[1:])
        label[:-1] = np.where(joins[0], np.minimum(label[:-1], label[1:]), label[:-1])
        m = np.minimum(label[:, 1:], label[:, :-1])
        label[:, 1:] = np.where(joins[1], m, label[:, 1:])
        label[:, :-1] = np.where(joins[1], np.minimum(label[:, :-1], label[:, 1:]), label[:, :-1])
        if np.array_equal(old, label):
            return np.where(on, label, -1)


def stroke_aspect(img, lit=0.02):
    """Median length / width of the connected flat patches of at least 30 pixels."""
    label = patches(img, lit)
    ys, xs = np.nonzero(label >= 0)
    ids = label[ys, xs]
    order = np.argsort(ids, kind="stable")
    ids, ys, xs = ids[order], ys[order], xs[order]
    cuts = np.nonzero(np.diff(ids))[0] + 1
    aspects = []
    for gy, gx in zip(np.split(ys, cuts), np.split(xs, cuts)):
        if len(gy) < 30:
            continue
        c = np.cov(np.stack([gx, gy]).astype(np.float64))
        ev = np.linalg.eigvalsh(c)
        if ev[0] > 1e-6:
            aspects.append(math.sqrt(ev[1] / ev[0]))
    return float(np.median(aspects)) if aspects else 0.0, len(aspects)


def long_strokes():
    # Stroke shapes on a plane facing the camera, strokes told apart by value jitter.
    scene, _ = build("plane")
    scene.mirage.npr_stroke_value = 1.0
    a3, n3 = stroke_aspect(render(scene, "plane_stretch3"))
    scene.mnpr_stroke_stretch = 1.0
    a1, n1 = stroke_aspect(render(scene, "plane_stretch1"))
    check("stroke length follows Stretch", a3 > 1.1 * a1,
          f"median aspect on a plane {a3:.2f} at Stretch 3 ({n3} strokes), {a1:.2f} at Stretch 1 ({n1})")
    # mNPR's shape (random 3D directions) is reported; the Tangent shape (directions in the
    # surface) is the one item 1 asks of.
    for shape in ("MNPR", "TANGENT"):
        for kind in ("sphere", "suzanne"):
            scene, _ = build(kind)
            scene.mirage.npr_stroke_shape = shape
            scene.mirage.npr_stroke_value = 0.5
            tag = f"{kind}_{shape.lower()}"
            smooth = render(scene, tag + "_stretch3")
            a3, n3 = stroke_aspect(smooth)
            patches, lit = smooth_blocks(smooth)
            scene.mnpr_stroke_stretch = 1.0
            a1, n1 = stroke_aspect(render(scene, tag + "_stretch1"))
            scene.mnpr_use_strokes = False
            plain = render(scene, tag + "_plain")
            pp, _ = smooth_blocks(plain)
            detail = f"median aspect {a3:.2f} at Stretch 3 ({n3} strokes), {a1:.2f} at Stretch 1 ({n1})"
            if shape == "TANGENT":
                check(f"{kind} long strokes ({shape})", a3 > 1.1 * a1, detail)
            else:
                print(f"INFO {kind} long strokes ({shape}): {detail}", flush=True)
            check(f"{kind} no smooth patches ({shape})", patches == 0 and pp > 0.5 * lit,
                  f"{patches} of {lit} lit blocks smooth with strokes, {pp} without")


def rigid_motion():
    out, count = {}, {}
    for anchor, shape in (("OBJECT", "MNPR"), ("WORLD", "MNPR"), ("OBJECT", "TANGENT")):
        scene, obj = build("suzanne")
        scene.mirage.npr_stroke_anchor = anchor
        scene.mirage.npr_stroke_shape = shape
        scene.mirage.npr_stroke_value = 0.6
        tag = f"rigid_{anchor.lower()}_{shape.lower()}"
        a = render(scene, tag + "_a")
        count[anchor, shape] = np.unique(patches(a, 0.02)).size - 1
        m = Matrix.Translation((0.7, 0.3, -0.2)) @ Matrix.Rotation(math.radians(37), 4, "Z")
        for o in scene.objects:
            o.matrix_world = m @ o.matrix_world
        b = render(scene, tag + "_b")
        out[anchor, shape] = float(np.mean(np.abs(a - b) > 1e-3))
    check("strokes fixed to a moving object",
          out["OBJECT", "MNPR"] < 0.002 and out["OBJECT", "TANGENT"] < 0.002 and out["WORLD", "MNPR"] > 0.05,
          f"pixels changed: Anchor Object {out['OBJECT', 'MNPR'] * 100:.3f} % (Tangent "
          f"{out['OBJECT', 'TANGENT'] * 100:.3f} %), Anchor World {out['WORLD', 'MNPR'] * 100:.1f} %")


    # Unmoved, anchored strokes are strokes: a rest position that never arrived would look fixed above.
    check("anchored strokes about as many as world ones", 0.5 < count["OBJECT", "MNPR"] / count["WORLD", "MNPR"] < 2.0,
          f"flat patches: Anchor Object {count['OBJECT', 'MNPR']}, Anchor World {count['WORLD', 'MNPR']}")


def deforming():
    from mirage import export, strokes
    scene, obj = build("sphere")
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="squash")
    for v in key.data:
        v.co.z *= 0.5
        v.co.x += 0.3 * v.co.z
    for shape, code in (("MNPR", 0), ("TANGENT", 1)):
        tables = []
        for value in (0.2, 0.9):
            key.value = value
            dg = bpy.context.evaluated_depsgraph_get()
            arrays = export._mesh_arrays(obj.evaluated_get(dg))
            g = export._Geometry(arrays)
            keys, _ = strokes.build_table({0: g}, [0], np.eye(4, dtype=np.float32)[None], 0.12, 3.0, 1, shape=code)
            tables.append((g.rest is not None, {tuple(k) for k in keys}))
        same = tables[0][1] == tables[1][1]
        common = len(tables[0][1] & tables[1][1]) / max(len(tables[0][1] | tables[1][1]), 1)
        check(f"strokes fixed to a deforming object ({shape})", tables[0][0] and tables[1][0] and same,
              f"rest read: {tables[0][0]}, {tables[1][0]}; stroke cells {len(tables[0][1])} and "
              f"{len(tables[1][1])}, in common {common * 100:.1f} %")
        # The kernel finds the table's cells: a cell it misses shades as the bare triangle.
        scene.mirage.npr_stroke_anchor = "OBJECT"
        scene.mirage.npr_stroke_shape = shape
        scene.mnpr_stroke_size = 0.12
        scene.mnpr_stroke_stretch = 3.0
        key.value = 0.0
        rest = render(scene, f"deform_{shape.lower()}_rest")
        key.value = 0.9
        moved = render(scene, f"deform_{shape.lower()}_moved")
        a, b = np.unique(patches(rest, 0.02)).size - 1, np.unique(patches(moved, 0.02)).size - 1
        ok = 0.6 < b / max(a, 1) < 1.4
        check(f"a deformed object shows its strokes ({shape})", ok, f"flat patches at rest {a}, deformed {b}")


def silhouettes():
    scene, _ = build("sphere")
    T.set_world(scene, (0.2, 0.25, 0.3), 1.0)
    scene.mirage.npr_use_bands = True
    ref = T.render(scene, os.path.join(OUT, "brush_off.exr"))[0]
    scene.mirage.npr_erode = 5.0
    scene.mirage.npr_spill = 5.0
    img = T.render(scene, os.path.join(OUT, "brush_on.exr"))[0]
    bg = ref[0, 0]
    obj = np.abs(ref - bg).max(axis=2) > 1e-3
    edge = np.zeros_like(obj)
    edge[1:] |= obj[1:] != obj[:-1]
    edge[:, 1:] |= obj[:, 1:] != obj[:, :-1]
    near = edge.copy()
    for _ in range(8):
        n = near.copy()
        n[1:] |= near[:-1]
        n[:-1] |= near[1:]
        n[:, 1:] |= near[:, :-1]
        n[:, :-1] |= near[:, 1:]
        near = n
    changed = np.abs(img - ref).max(axis=2) > 1e-3
    inside = int(np.sum(changed & ~obj)), int(np.sum(changed & obj))
    check("silhouettes erode and spill", changed.sum() > 200 and not np.any(changed & ~near),
          f"{int(changed.sum())} pixels changed ({inside[0]} spilled outward, {inside[1]} eroded), "
          f"{int(np.sum(changed & ~near))} away from silhouettes")


def combinations():
    imgs = {}
    for name, bands, strokes_on in (("bands", True, False), ("strokes", False, True), ("both", True, True)):
        scene, _ = build("suzanne")
        T.set_world(scene, (0.2, 0.25, 0.3), 1.0)
        scene.mirage.npr_use_bands = bands
        scene.mirage.npr_use_lines = True
        scene.mnpr_use_strokes = strokes_on
        scene.mirage.samples = 16
        imgs[name] = T.render(scene, os.path.join(OUT, f"combo_{name}.exr"))[0]
    finite = all(np.isfinite(i).all() and i.mean() > 0.01 for i in imgs.values())
    diffs = {f"{a}/{b}": float(np.mean(np.abs(imgs[a] - imgs[b])))
             for a, b in (("bands", "strokes"), ("bands", "both"), ("strokes", "both"))}
    check("bands only, strokes only, both", finite and min(diffs.values()) > 0.005,
          ", ".join(f"{k} mean diff {v:.4f}" for k, v in diffs.items()))
    T.save_png([imgs["bands"], imgs["strokes"], imgs["both"]], os.path.join(OUT, "combinations.png"))


if __name__ == "__main__":
    T.register_addon()
    long_strokes()
    rigid_motion()
    deforming()
    silhouettes()
    combinations()
    print(f"=== Painted strokes: {sum(results)} of {len(results)} checks pass ===")
    print("PASS" if all(results) else "FAIL")
