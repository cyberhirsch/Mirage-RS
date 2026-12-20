"""Dekal decals, export side (milestone 11b item 7): reading Dekal's projectors and receiving
materials as Dekal's interface spec describes them (G:/Code/Blender/Dekal/docs/
mirage_interface.md, CORE_VERSION 13). decals.py packs them for the core's native
projection.

Works with or without the Dekal add-on registered: without it the settings sit in the ID
property group obj["dcl"], which stores only values changed from the defaults, enums as
item indices."""

import json

# DCL_DecalSettings fields that affect the image, with Dekal's defaults (dekal/props.py).
DEFAULTS = {
    "is_decal": False, "uid": "", "created": 0.0, "priority": 0, "layer": 0,
    "visible": True, "solo": False, "flattened": False,
    "color_image": None, "color_enable": True, "color_opacity": 1.0, "blend_mode": "MIX",
    "mask_image": None,
    "rough_image": None, "rough_enable": False, "rough_value": 0.5, "rough_opacity": 1.0,
    "normal_image": None, "normal_enable": True, "normal_directx": False, "normal_opacity": 1.0,
    "bump_image": None, "bump_enable": True, "bump_strength": 1.0, "bump_distance": 0.01,
    "disp_image": None, "disp_enable": True, "disp_scale": 0.05, "disp_midlevel": 0.0,
    "disp_blend": "ADD", "disp_opacity": 1.0,
    "region": (0.0, 0.0, 1.0, 1.0), "uv_offset": (0.0, 0.0), "uv_rotation": 0.0, "uv_tiling": (1.0, 1.0),
    "angle_start": 1.0471976, "angle_end": 1.3962634, "depth_fade": 0.1,
    "atlas_key": "", "atlas_page": -1, "atlas_rect": (0.0, 0.0, 1.0, 1.0),
}
ENUMS = {"blend_mode": ("MIX", "MULTIPLY", "OVERLAY"), "disp_blend": ("ADD", "MAX", "REPLACE")}


def settings(obj):
    """obj's Dekal settings as a plain dict (every field in DEFAULTS), or None if it is
    not a projector."""
    if obj.type != "EMPTY":
        return None
    group = getattr(obj, "dcl", None)
    if group is not None:  # the add-on is registered
        values = {k: getattr(group, k, v) for k, v in DEFAULTS.items()}
    else:
        raw = obj.get("dcl")
        if raw is None:
            return None
        values = {}
        for k, v in DEFAULTS.items():
            got = raw.get(k, v)
            if k in ENUMS and isinstance(got, int):
                got = ENUMS[k][got] if 0 <= got < len(ENUMS[k]) else v
            elif hasattr(got, "to_list"):
                got = tuple(got.to_list())
            elif isinstance(v, bool):
                got = bool(got)
            values[k] = got
    for k in ("region", "uv_offset", "uv_tiling", "atlas_rect"):
        values[k] = tuple(float(x) for x in values[k])
    return values if values["is_decal"] else None


def maps(s):
    """The decal's atlas maps (spec section 3, Channels)."""
    out = set()
    if s["color_image"] is not None:
        out.add("color")
    if s["mask_image"] is not None:
        out.add("mask")
    for name in ("rough", "normal", "bump", "disp"):
        if s[name + "_enable"] and s[name + "_image"] is not None:
            out.add(name)
    return out


def channels(s):
    """Channels the decal writes: subset of BaseColor, Roughness, Normal, Height."""
    m, page_ok = maps(s), s["atlas_page"] >= 0
    out = set()
    if page_ok and s["color_enable"] and "color" in m:
        out.add("BaseColor")
    if s["rough_enable"]:
        out.add("Roughness")
    if page_ok and m & {"normal", "bump", "disp"}:
        out.add("Normal")
    if page_ok and "disp" in m:
        out.add("Height")
    return out


def local_frame(matrix_world):
    """(Inv_0, Inv_1, Inv_2, T): local coordinates of P are dot(P - T, Inv_i), the node
    path's formula (not a true inverse; it differs for sheared matrices)."""
    m = matrix_world
    cols = [tuple(m[r][i] for r in range(3)) for i in range(3)]
    inv = []
    for c in cols:
        n2 = max(sum(x * x for x in c), 1e-12)
        inv.append(tuple(x / n2 for x in c))
    return inv[0], inv[1], inv[2], tuple(m[r][3] for r in range(3))


def projectors(depsgraph):
    """Projectors in compositing order (priority, created, uid), each as
    {"name", "settings", "on", "channels", "frame"}. Instanced projectors are skipped,
    as Dekal's node path does not support them."""
    found = []
    for inst in depsgraph.object_instances:
        if inst.is_instance:
            continue
        s = settings(inst.object)
        if s is None:
            continue
        found.append((inst.object.name, s, local_frame(inst.matrix_world)))
    any_solo = any(s["solo"] for _, s, _ in found)
    found.sort(key=lambda f: (f[1]["priority"], f[1]["created"], f[1]["uid"]))
    return [{"name": name, "settings": s, "frame": frame, "channels": channels(s),
             "on": bool(s["visible"] and not s["flattened"] and (s["solo"] or not any_solo))}
            for name, s, frame in found]


def receiver(mat):
    """A prepared receiving material's Dekal surface node, as
    {"uid", "node", "direct", "targets"}; None if the material does not receive decals."""
    if mat is None or not mat.get("dcl_uid") or not mat.node_tree:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "GROUP" and node.get("dcl_surface"):
            targets = node.get("dcl_targets")
            try:
                targets = json.loads(targets) if isinstance(targets, str) else targets
            except ValueError:
                targets = None
            return {"uid": mat["dcl_uid"], "node": node, "direct": bool(node.get("dcl_direct", False)),
                    "targets": targets}
    return None


def layer_factor(obj, layer):
    """The receiver object's multiplier for a decal layer (custom property dcl_layer_<n>,
    0 when missing)."""
    return float(obj.get(f"dcl_layer_{layer}", 0.0))
