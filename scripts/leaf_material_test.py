"""T-48 reduction of the shed's jacaranda leaf material, built from plain nodes and taken apart
one step at a time, against Cycles (tlx_testing.compare_with_cycles, two-seed criterion): a
green Principled BSDF at Specular IOR Level 0.3 on a plane and a sphere under a grey sky with a
sun behind them; then Add Shader with a Translucent BSDF; then a constant Alpha below 1 (the
alpha cutout: Transparent 1 - alpha plus the Translucent on top).

The shed_* cases append the shed's own material instead (needs SHED=<the_shed.blend> in the
environment), whole or with one group input unlinked.

    blender -b --factory-startup --python scripts/leaf_material_test.py -- [samples] [case ...]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 256
ONLY = argv[1:]
OUT = os.path.join(T.ROOT, "build", "leaf_material")
GREEN = (0.05, 0.194, 0.029, 1.0)


def leaf(name, spec=0.3, translucent=0.0, alpha=1.0, roughness=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    p.inputs["Base Color"].default_value = GREEN
    p.inputs["Roughness"].default_value = roughness
    p.inputs["Specular IOR Level"].default_value = spec
    p.inputs["Alpha"].default_value = alpha
    shader = p.outputs["BSDF"]
    if translucent > 0.0:
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        tr.inputs["Color"].default_value = GREEN
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = translucent
        nt.links.new(tr.outputs["BSDF"], mix.inputs[2])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(p.outputs["BSDF"], add.inputs[0])
        nt.links.new(mix.outputs["Shader"], add.inputs[1])
        shader = add.outputs["Shader"]
    nt.links.new(shader, out.inputs["Surface"])
    return mat


def shed_leaf(unlink=None):
    with bpy.data.libraries.load(os.environ["SHED"], link=False) as (src, dst):
        dst.materials = ["jacaranda_tree_leaves"]
    mat = dst.materials[0]
    if unlink:
        group = mat.node_tree.nodes["jacaranda_tree_leaves"]
        for link in list(group.inputs[unlink].links):
            mat.node_tree.links.remove(link)
    return mat


def build(shed=False, unlink=None, stack=0, transparent_bounces=None, **kw):
    def make():
        scene = T.empty_scene(320, 240)
        T.set_world(scene, (0.8, 0.8, 0.8), 1.0)
        mat = shed_leaf(unlink) if shed else leaf("leaf", **kw)
        grey = T.diffuse_material("grey", (0.5, 0.5, 0.5))
        T.add_object(bpy.ops.mesh.primitive_plane_add, grey, size=30.0, location=(0, 0, -0.6))
        T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=1.4, location=(-0.6, 0, 0.2), rotation=(1.2, 0.0, 0.3))
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mat, smooth=True, radius=0.45, location=(0.7, 0.2, 0.0))
        for i in range(stack):  # parallel cutout planes between the camera and the sun
            T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=1.0, location=(-0.1, 0.9 - 0.12 * i, 0.3),
                         rotation=(math.radians(90), 0.0, 0.0))
        if transparent_bounces is not None:
            scene.cycles.transparent_max_bounces = transparent_bounces
        T.add_light(scene, "SUN", (0, 0, 10), 3.0, rotation=(math.radians(60), 0, 0))
        T.add_camera(scene, (0.0, 3.2, 1.0), (math.radians(78), 0, math.radians(180)), lens=35)
        return scene
    return make


CASES = (
    ("principled_spec03", build()),
    ("principled_spec05", build(spec=0.5)),
    ("add_translucent", build(translucent=0.4)),
    ("cutout_translucent", build(translucent=0.4, alpha=0.3)),
    ("cutout_only", build(alpha=0.3)),
    ("shed_leaf", build(shed=True)),
    ("shed_leaf_no_normal", build(shed=True, unlink="Normal")),
    ("shed_leaf_no_alpha", build(shed=True, unlink="Alpha")),
    ("shed_leaf_no_diffuse", build(shed=True, unlink="Diffuse")),
    ("shed_leaf_no_rough", build(shed=True, unlink="Rough")),
    ("stack12_cutout", build(stack=12, alpha=0.3)),
    ("stack12_cutout_translucent", build(stack=12, alpha=0.3, translucent=0.4)),
    ("stack12_tb4", build(stack=12, alpha=0.3, translucent=0.4, transparent_bounces=4)),
)

if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for name, make in CASES:
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles(name, make, OUT, SAMPLES)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok_all = ok_all and ok
        print(f"LEAF {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
