"""Milestone 12, dispersion source (CPU only, no render): the Mirage material property
Material.mirage_abbe and its export record (MaterialTable.dispersion).

Checked: the property is registered with default 0 and its panel draws for Mirage; a glass
(transmission 1, IOR 1.52) with Abbe 64 is recorded as (1.52, 64), its refracting closure
carries the Abbe number to the core, and nothing warns (milestone 12 renders it); a glass Glass BSDF with Abbe 25 is recorded with its IOR; a glass with
Abbe 0, and a diffuse material with Abbe 40 (nothing refracts), are not recorded; changing
the Abbe number back to 0 drops the record on the next translation.

    blender -b --factory-startup --python scripts/dispersion_material_test.py
"""

import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import engine, export  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


T.empty_scene(16, 16)


def principled(name, transmission, ior, abbe):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Transmission Weight"].default_value = transmission
    bsdf.inputs["IOR"].default_value = ior
    mat.mirage_abbe = abbe
    return mat


def glass_bsdf(name, ior, abbe):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    g = nt.nodes.new("ShaderNodeBsdfGlass")
    g.inputs["IOR"].default_value = ior
    nt.links.new(g.outputs["BSDF"], out.inputs["Surface"])
    mat.mirage_abbe = abbe
    return mat


check("property registered, default 0", bpy.data.materials.new("d").mirage_abbe == 0.0)
check("panel registered for Mirage", engine.MATERIAL_PT_mirage_dispersion in engine.classes
      and "MIRAGE" in engine.MATERIAL_PT_mirage_dispersion.COMPAT_ENGINES)


def table():
    warnings = export.Warnings()
    textures = export.TextureTable(None, warnings, None, None, None)
    return export.MaterialTable(textures, warnings, {}), warnings


mats, warnings = table()
crown = principled("crown", 1.0, 1.52, 64.0)
flint = glass_bsdf("flint", 1.78, 25.0)
plain = principled("plain_glass", 1.0, 1.5, 0.0)
diffuse = principled("diffuse", 0.0, 1.5, 40.0)
ids = {name: mats.id_for(m) for name, m in
       (("crown", crown), ("flint", flint), ("plain", plain), ("diffuse", diffuse))}
rec = mats.dispersion.get(ids["crown"])
check("Principled glass recorded", rec is not None and abs(rec[0] - 1.52) < 1e-6 and rec[1] == 64.0, rec)
rec = mats.dispersion.get(ids["flint"])
check("Glass BSDF recorded", rec is not None and abs(rec[0] - 1.78) < 1e-6 and rec[1] == 25.0, rec)
check("Abbe 0 not recorded", ids["plain"] not in mats.dispersion)
check("no refraction not recorded", ids["diffuse"] not in mats.dispersion)
check("Abbe number on the refracting closures", all(c.abbe == 64.0 for c in mats.closures[ids["crown"]])
      and all(c.abbe == 25.0 for c in mats.closures[ids["flint"]]))
check("plain glass closure without Abbe", all(c.abbe == 0.0 for c in mats.closures[ids["plain"]]))
check("no warning", not any("Dispersion" in w for w in warnings.messages), warnings.messages)

crown.mirage_abbe = 0.0
mats._translate(ids["crown"], crown)
check("record dropped when Abbe goes to 0", ids["crown"] not in mats.dispersion)

mats, warnings = table()
mats.id_for(plain)
mats.id_for(diffuse)
check("no warning without dispersion", not warnings.messages, warnings.messages)
print("PASS" if all(results) else "FAIL")
