"""Dekal decals projected natively (milestone 11b item 7, phase 2): the projectors dekal.py
reads, packed for the core, which composites them at each shading point (OP_DECAL) instead
of evaluating the node graphs Dekal generates. Per-hit maths: Dekal's interface for native
renderers (G:/Code/Blender/Dekal/docs/mirage_interface.md, section 4), in the core.

Every decal renders: Dekal's EEVEE budget drops (mat["dcl_dropped"]) are ignored (Captain,
2026-11-01)."""

import math

import numpy as np

from . import dekal

FLOATS = 48  # per decal, tlx_set_decals
NATIVE = True  # False: Dekal's node graphs are evaluated as Cycles does (phase 1)

# Flag bits, shared with the core (DECAL_* in shared.h): maps present, channels written.
MAPS = {"color": 1, "mask": 2, "rough": 4, "normal": 8, "bump": 16, "disp": 32}
CHANNELS = {"BaseColor": 64, "Roughness": 128, "Normal": 256, "Height": 512}
SAMPLE_COLOR = 1024  # the Color page is read: BaseColor written, or its alpha is the weight
BLEND = {"MIX": 0, "MULTIPLY": 1, "OVERLAY": 2}
DISP_BLEND = {"ADD": 0, "MAX": 1, "REPLACE": 2}
PAGES = (("Color", {"color"}), ("Data", {"mask", "rough", "disp"}), ("Normal", {"normal", "bump"}),
         ("Slope", {"disp"}))


def page_nodes(bdata):
    """Atlas page image name -> an Image Texture node that samples it in Dekal's graphs
    (Linear, Extend), for TextureTable.id_for."""
    nodes = {}
    for g in bdata.node_groups:
        if g.name.startswith("DCL_"):
            for n in g.nodes:
                if n.type == "TEX_IMAGE" and n.image is not None and n.image.name.startswith("DCL_Atlas_"):
                    nodes.setdefault(n.image.name, n)
    return nodes


def export(depsgraph, texture_id):
    """(decals (n, FLOATS) float32 in compositing order, warnings): the projectors that are on
    and write a channel. texture_id(image name) -> texture id or -1."""
    rows, warnings = [], []
    for p in dekal.projectors(depsgraph):
        s, ch = p["settings"], p["channels"]
        if not p["on"] or not ch:
            continue  # off: Dekal's mask is 0 everywhere (K = B = 0)
        maps = dekal.maps(s)
        page = s["atlas_page"]
        tex = [-1, -1, -1, -1]
        for i, (kind, need) in enumerate(PAGES):
            if page >= 0 and maps & need:
                tex[i] = texture_id(f"DCL_Atlas_{kind}_{page}")
                if tex[i] < 0:
                    warnings.append(f"Dekal: atlas page DCL_Atlas_{kind}_{page} is missing")
        flags = sum(MAPS[m] for m in maps) + sum(CHANNELS[c] for c in ch)
        if page >= 0 and "color" in maps and ("BaseColor" in ch or "mask" not in maps):
            flags |= SAMPLE_COLOR
        inv = np.array(p["frame"][:3], np.float64)
        t = np.array(p["frame"][3], np.float64)
        cols = inv / np.maximum((inv * inv).sum(1, keepdims=True), 1e-300)  # C_i back from Inv_i
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64)
        world = corners @ cols + t
        lo, hi = world.min(0), world.max(0)
        cs, ce = math.cos(s["angle_start"]), math.cos(s["angle_end"])
        ce = min(ce, cs - 1e-4)
        k = 1.0 / (cs - ce)
        tiling, offset, rot = s["uv_tiling"], s["uv_offset"], float(s["uv_rotation"])
        rows.append([*inv[0], t[0], *inv[1], t[1], *inv[2], t[2],
                     *lo, float(s["layer"]), *hi, float(flags),
                     *s["atlas_rect"], *[float(v) for v in tex],
                     0.5 * tiling[0], 0.5 * tiling[1], max(float(s["depth_fade"]), 1e-5), rot,
                     0.5 + offset[0], 0.5 + offset[1], k, -ce * k,
                     s["color_opacity"], s["rough_value"], s["rough_opacity"], s["normal_opacity"],
                     s["bump_distance"] * s["bump_strength"], s["disp_scale"], s["disp_midlevel"], s["disp_opacity"],
                     float(DISP_BLEND.get(s["disp_blend"], 0)), float(BLEND.get(s["blend_mode"], 0)),
                     math.cos(rot), math.sin(rot)])
    return np.array(rows, np.float32).reshape(-1, FLOATS), warnings


def layer_mask(obj):
    """Receiver layers of an object: bit n where dekal.layer_factor(obj, n) is non-zero
    (Dekal writes 1.0; its node path multiplies by the value)."""
    return sum(1 << n for n in range(32) if dekal.layer_factor(obj, n) != 0.0)


def is_surface(node):
    """Dekal's receiving-material group (DCL_Surface), compiled as the decal op."""
    return node.type == "GROUP" and bool(node.get("dcl_surface"))
