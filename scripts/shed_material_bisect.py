"""T-48: which materials carry Mirage's excess brightness on a real scene (the shed). Renders
Mirage and Cycles (same samples, seed, resolution) with the scene's materials, then with one
class of materials at a time replaced by grey diffuse, and reports the Mirage/Cycles mean
ratio per variant: a class whose greying moves the ratio toward 1 carries the excess.
Classes (a material can be in several): glass, metal, coat, sheen, sss, emission, alpha,
volume (objects with a Volume output, hidden instead), other. The .blend is never saved.

    blender -b <scene.blend> --python scripts/shed_material_bisect.py -- [percent] [samples] [class ...]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
PERCENT = int(argv[0]) if len(argv) > 0 else 25
SAMPLES = int(argv[1]) if len(argv) > 1 else 128
ONLY = argv[2:]
OUT = os.path.join(T.ROOT, "build", "shed_bisect")
os.makedirs(OUT, exist_ok=True)

T.register_addon()
scene = bpy.context.scene
scene.render.resolution_percentage = PERCENT
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"


def linked(node, name):
    s = node.inputs.get(name)
    return s is not None and s.is_linked


def value(node, name, default=0.0):
    s = node.inputs.get(name)
    if s is None:
        return default
    v = s.default_value
    return max(v[:3]) if hasattr(v, "__len__") else float(v)


def classes(mat):
    """Classes of a node material, from every shader node in its tree (groups included)."""
    out = set()
    if not mat.node_tree:
        return {"other"}

    def walk(tree, seen):
        if tree is None or tree.as_pointer() in seen:
            return
        seen.add(tree.as_pointer())
        for n in tree.nodes:
            t = n.type
            if t == "GROUP":
                walk(n.node_tree, seen)
            elif t == "OUTPUT_MATERIAL" and n.inputs["Volume"].is_linked:
                out.add("volume")
            elif t in ("BSDF_GLASS", "BSDF_REFRACTION"):
                out.add("glass")
            elif t == "EMISSION":
                out.add("emission")
            elif t in ("BSDF_TRANSPARENT",):
                out.add("alpha")
            elif t == "SUBSURFACE_SCATTERING":
                out.add("sss")
            elif t == "BSDF_SHEEN":
                out.add("sheen")
            elif t == "BSDF_PRINCIPLED":
                if value(n, "Transmission Weight") > 0 or linked(n, "Transmission Weight"):
                    out.add("glass")
                if value(n, "Metallic") > 0 or linked(n, "Metallic"):
                    out.add("metal")
                if value(n, "Coat Weight") > 0 or linked(n, "Coat Weight"):
                    out.add("coat")
                if value(n, "Sheen Weight") > 0 or linked(n, "Sheen Weight"):
                    out.add("sheen")
                if value(n, "Subsurface Weight") > 0 or linked(n, "Subsurface Weight"):
                    out.add("sss")
                if (value(n, "Emission Strength") > 0 or linked(n, "Emission Strength")) and \
                        (value(n, "Emission Color") > 0 or linked(n, "Emission Color")):
                    out.add("emission")
                if value(n, "Alpha", 1.0) < 1 or linked(n, "Alpha"):
                    out.add("alpha")
    walk(mat.node_tree, set())
    return out or {"other"}


mats = [m for m in bpy.data.materials if m.users]
by_class = {}
for m in mats:
    for c in classes(m):
        by_class.setdefault(c, []).append(m)
print("BISECT classes: " + ", ".join(f"{c} {len(v)}" for c, v in sorted(by_class.items())))

grey = bpy.data.materials.new("t48_grey")
grey.use_nodes = True
grey.node_tree.nodes.clear()
out = grey.node_tree.nodes.new("ShaderNodeOutputMaterial")
d = grey.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
d.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)
grey.node_tree.links.new(d.outputs[0], out.inputs["Surface"])


def slots_using(targets):
    ids = {m.name for m in targets}
    return [(o, i) for o in scene.objects for i, s in enumerate(o.material_slots)
            if s.material is not None and s.material.name in ids]


def swap(targets, hide=False):
    """Replace the materials (object-level slot override), or hide their objects (media);
    returns an undo list."""
    undo = []
    if hide:
        for o in {o for o, _ in slots_using(targets)}:
            undo.append((o, None, o.hide_render, None))
            o.hide_render = True
        return undo
    for o, i in slots_using(targets):
        s = o.material_slots[i]
        undo.append((o, i, s.link, s.material))
        s.link = "OBJECT"
        s.material = grey
    return undo


def restore(undo):
    for o, i, link, mat in reversed(undo):
        if i is None:
            o.hide_render = link
            continue
        s = o.material_slots[i]
        s.material = None
        s.link = link
        if link == "OBJECT":
            s.material = mat


def ratio(tag):
    T.setup_cycles(scene, SAMPLES, seed=1)
    c, _ = T.render(scene, os.path.join(OUT, f"{tag}_cycles.exr"))
    T.setup_mirage(scene, SAMPLES, seed=1)
    t, _ = T.render(scene, os.path.join(OUT, f"{tag}_mirage.exr"))
    c, t = np.asarray(c)[..., :3], np.asarray(t)[..., :3]
    return t.mean() / c.mean(), c.mean(), t.mean()


media = set(by_class.get("volume", []))
surfaces = [m for m in mats if m not in media]

if ONLY and ONLY[0] == "halve":
    # Greedy halving within one class: grey each half, keep the half whose greying brings
    # the ratio closer to 1, until a few materials are left.
    group = sorted(by_class[ONLY[1]], key=lambda m: m.name)
    level = 0
    while len(group) > 2:
        half = len(group) // 2
        results = []
        for part in (group[:half], group[half:]):
            undo = swap(part)
            try:
                r, cm, tm = ratio(f"halve{level}_{len(results)}")
            finally:
                restore(undo)
            results.append((abs(r - 1.0), r, part))
            print(f"BISECT halve {level}: {len(part)} greyed -> {r:.4f} (Cycles {cm:.4f}): "
                  f"{', '.join(m.name for m in part[:6])}{' ...' if len(part) > 6 else ''}")
        group = min(results, key=lambda x: x[0])[2]
        level += 1
    print(f"BISECT halve result: {', '.join(m.name for m in group)}")
    for m in group:
        for n in m.node_tree.nodes if m.node_tree else ():
            if n.type == "BSDF_PRINCIPLED":
                info = {s.name: ("linked" if s.is_linked else
                                 tuple(round(x, 3) for x in s.default_value) if hasattr(s.default_value, "__len__")
                                 else round(float(s.default_value), 3))
                        for s in n.inputs if s.name in ("Base Color", "Metallic", "Roughness", "IOR",
                                                        "Specular IOR Level", "Specular Tint", "Anisotropic",
                                                        "Coat Weight", "Normal")}
                print(f"BISECT   {m.name}: {info}")
    sys.exit(0)
variants = [("all", [])] + [(c, v) for c, v in sorted(by_class.items()) if c != "other"] + \
    [("everything grey", surfaces)]
for name, targets in variants:
    if ONLY and name not in ONLY and name != "all":
        continue
    undo = swap(targets, hide=name == "volume")
    try:
        r, cm, tm = ratio(name.replace(" ", "_"))
    finally:
        restore(undo)
    print(f"BISECT {name:16s} ({len(targets):3d} materials greyed): Mirage/Cycles {r:.4f} "
          f"(Cycles mean {cm:.4f}, Mirage {tm:.4f})")
