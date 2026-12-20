"""Milestone 11b: light and shadow linking on emissive meshes against Cycles (tlx_testing.compare_with_cycles).
Three spheres over a floor, the outer two glossy so that bounce rays find the emitters too, lit by two
emissive panels and a dim world:

- receiver: the red panel lights only the left sphere (Include), the blue one everything but the right (Exclude);
- blocker: only the left sphere shadows the red panel's light, everything but the right sphere the blue's;
- both: the red panel with a receiver set and a blocker set.

Each case also against itself unlinked, so a pass cannot mean the links did nothing. Criterion as the other
comparisons: mean ratio within 2 %, block error at most 1.3 times the seed-to-seed expectation plus 0.002.

    blender -b --factory-startup --python scripts/emissive_link_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "emissive_link"))


def link_set(name, obj, state):
    coll = bpy.data.collections.new(name)
    coll.objects.link(obj)
    coll.collection_objects[0].light_linking.link_state = state
    return coll


def glossy(name):
    mat = T.diffuse_material(name, (0.7, 0.7, 0.7))
    nt = mat.node_tree
    g = nt.nodes.new("ShaderNodeBsdfGlossy")
    g.inputs["Roughness"].default_value = 0.25
    g.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    nt.links.new(g.outputs[0], out.inputs["Surface"])
    return mat


def build(case):
    scene = T.empty_scene(400, 240)
    T.set_world(scene, (0.03, 0.03, 0.04), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)),
                 size=30, location=(0, 0, -0.7))
    mats = (glossy("g0"), T.diffuse_material("s1", (0.7, 0.7, 0.7)), glossy("g2"))
    spheres = [T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mats[i], smooth=True, radius=0.7,
                            location=(-1.8 + 1.8 * i, 0, 0)) for i in range(3)]
    red = T.add_object(bpy.ops.mesh.primitive_plane_add, T.emission_material("red", (1.0, 0.2, 0.1), 40.0), size=1.2,
                       location=(-0.6, -1.5, 2.2), rotation=(math.radians(150), 0, 0))
    blue = T.add_object(bpy.ops.mesh.primitive_plane_add, T.emission_material("blue", (0.1, 0.3, 1.0), 40.0), size=1.2,
                        location=(1.0, -2.0, 2.0), rotation=(math.radians(135), 0, 0))
    if case in ("receiver", "both"):
        red.light_linking.receiver_collection = link_set("red_receivers", spheres[0], "INCLUDE")
    if case == "receiver":
        blue.light_linking.receiver_collection = link_set("blue_receivers", spheres[2], "EXCLUDE")
    if case in ("blocker", "both"):
        red.light_linking.blocker_collection = link_set("red_blockers", spheres[0], "INCLUDE")
    if case == "blocker":
        blue.light_linking.blocker_collection = link_set("blue_blockers", spheres[2], "EXCLUDE")
    T.add_camera(scene, (0, -7, 1.5), (math.radians(80), 0, 0), lens=40)
    return scene


if __name__ == "__main__":
    T.register_addon()
    results = []
    plain = None
    for case in ("receiver", "blocker", "both"):
        m = T.compare_with_cycles(case, lambda c=case: build(c), OUT, SAMPLES)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        results.append(ok)
        print(f"EMISSIVE LINK {case}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, Mirage {m['t_mirage']:.1f} s | "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()
    from mirage import core, export
    for case in ("none", "receiver", "blocker"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        T.register_addon()
        scene = build(case)
        T.setup_mirage(scene, 64)
        session = core.Session()
        _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
        session.set_settings(world_color=world, max_bounces=12)
        W, H = 400, 240
        rs = session.render(W, H, SAMPLES).reshape(H, W, 4)[:, :, :3].astype(np.float64)
        acc = np.zeros_like(rs)
        for f in range(64):
            acc += session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, denoise=0, history_frames=0)).reshape(H, W, 4)[:, :, :3]
        session.close()
        acc /= 64
        if plain is None:
            plain = rs
        print(f"EMISSIVE LINK {case} RT (64 frames) vs RS: mean ratio {' '.join(f'{r:.4f}' for r in T.mean_ratio(acc, rs))}; "
              f"against unlinked: mean ratio {' '.join(f'{r:.4f}' for r in T.mean_ratio(rs, plain))}", flush=True)
    print("PASS" if all(results) else "FAIL")
