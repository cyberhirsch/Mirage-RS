"""Milestone 11b: hair curves and point clouds against Cycles (tlx_testing.compare_with_cycles,
two-seed criterion: mean ratio within 2 %, block error at most 1.3 times the seed-to-seed
expectation plus 0.002). Hair goes to the core as Catmull-Rom curves in the scene's shape
(Render Properties > Curves): Rounded Ribbons, Blender's default, or 3D Curves (round, OptiX
curves). Points render as triangle spheres.

- hair, hair_3d: 600 curves of 6 points standing on a disc, bent and thinning to the tip;
- points: a grid of 144 points made by Geometry Nodes (Mesh to Points, Set Material);
- thick, thick_3d: 5 thick bent curves (radius 0.1 to 0.04).

    blender -b --factory-startup --python scripts/curves_render_test.py -- [samples] [out_dir] [case ...]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "curves_render"))
ONLY = argv[2:]


def stage():
    scene = T.empty_scene(400, 240)
    T.set_world(scene, (0.3, 0.32, 0.36), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=30,
                 location=(0, 0, 0))
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(30)))
    T.add_camera(scene, (0, -4.5, 1.6), (math.radians(72), 0, 0), lens=45)
    return scene


def hair():
    scene = stage()
    rng = np.random.default_rng(7)
    n, k = 600, 6
    hc = bpy.data.hair_curves.new("hair")
    hc.add_curves([k] * n)
    r = 1.1 * np.sqrt(rng.random(n))
    a = 2 * np.pi * rng.random(n)
    root = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
    t = np.linspace(0.0, 1.0, k)[None, :, None]
    bend = np.stack([np.cos(a + 1.0), np.sin(a + 1.0), np.zeros(n)], 1)[:, None, :]
    pos = root[:, None, :] + t * np.array([0.0, 0.0, 1.2]) + (t ** 2) * 0.5 * bend
    hc.attributes["position"].data.foreach_set("vector", pos.reshape(-1).astype(np.float32))
    rad = hc.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", np.tile(np.linspace(0.012, 0.003, k), n).astype(np.float32))
    hc.materials.append(T.diffuse_material("hairmat", (0.7, 0.45, 0.2)))
    obj = bpy.data.objects.new("hair", hc)
    scene.collection.objects.link(obj)
    return scene


def points():
    scene = stage()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=2.4, location=(0, 0, 0.5))
    grid = bpy.context.object
    grid.rotation_euler = (math.radians(60), 0, math.radians(20))
    mat = T.diffuse_material("pointmat", (0.2, 0.4, 0.8))
    tree = bpy.data.node_groups.new("points", "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")
    m2p = tree.nodes.new("GeometryNodeMeshToPoints")
    m2p.inputs["Radius"].default_value = 0.09
    sm = tree.nodes.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = mat
    tree.links.new(gi.outputs[0], m2p.inputs["Mesh"])
    tree.links.new(m2p.outputs[0], sm.inputs["Geometry"])
    tree.links.new(sm.outputs[0], go.inputs[0])
    grid.modifiers.new("pts", "NODES").node_group = tree
    return scene


def thick():
    scene = stage()
    hc = bpy.data.hair_curves.new("thick")
    hc.add_curves([4] * 5)
    pos = []
    for i in range(5):
        x = -1.2 + 0.6 * i
        pos += [(x, 0.0, 0.0), (x + 0.15, 0.1, 0.5), (x - 0.1, 0.0, 1.0), (x + 0.2 * (i - 2), -0.2, 1.4)]
    hc.attributes["position"].data.foreach_set("vector", np.array(pos, np.float32).reshape(-1))
    rad = hc.attributes.new("radius", "FLOAT", "POINT")
    rad.data.foreach_set("value", np.tile(np.array([0.1, 0.08, 0.06, 0.04], np.float32), 5))
    hc.materials.append(T.diffuse_material("thickmat", (0.7, 0.45, 0.2)))
    obj = bpy.data.objects.new("thick", hc)
    scene.collection.objects.link(obj)
    return scene


def round_curves(build):
    def built():
        scene = build()
        scene.cycles_curves.shape = "THICK"  # 3D Curves
        return scene
    return built


build = hair  # rt_parity.py: lit Rounded Ribbons hair

CASES = (("hair", hair), ("hair_3d", round_curves(hair)), ("points", points), ("thick", thick),
         ("thick_3d", round_curves(thick)))

if __name__ == "__main__":
    T.register_addon()
    ok = True
    for name, build in CASES:
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles(name, build, OUT, SAMPLES)
        passed = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok = ok and passed
        print(f"CURVES {name:8s} ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error "
              f"{m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} % | {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
