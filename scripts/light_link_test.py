"""Milestone 11b: light linking against Cycles. A red point light lights only the objects of its
receiver collection (one sphere, Include), a blue area light lights everything but one sphere
(Exclude only); a sun lights everything. Two-seed criterion, then RT against RS.

    blender -b --factory-startup --python scripts/light_link_test.py -- [samples] [out_dir]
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
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "light_link"))
NOLINK = "nolink" in argv


def build():
    scene = T.empty_scene(400, 240)
    T.set_world(scene, (0.05, 0.05, 0.06), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)),
                 size=30, location=(0, 0, -0.7))
    spheres = [T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material(f"s{i}", (0.7, 0.7, 0.7)),
                            smooth=True, radius=0.7, location=(-1.8 + 1.8 * i, 0, 0)) for i in range(3)]
    T.add_light(scene, "SUN", (0, 0, 5), 0.5, rotation=(math.radians(40), 0, math.radians(-30)))
    red = T.add_light(scene, "POINT", (0, -1.5, 1.5), 400.0)
    red.data.color = (1.0, 0.2, 0.1)
    blue = T.add_light(scene, "AREA", (1.0, -2.0, 2.0), 300.0, rotation=(math.radians(45), 0, 0))
    blue.data.color = (0.1, 0.3, 1.0)
    inc = bpy.data.collections.new("red_receivers")
    inc.objects.link(spheres[0])
    if not NOLINK:
        red.light_linking.receiver_collection = inc
    exc = bpy.data.collections.new("blue_receivers")
    exc.objects.link(spheres[2])
    if not NOLINK:
        blue.light_linking.receiver_collection = exc
    exc.collection_objects[0].light_linking.link_state = "EXCLUDE"  # noqa
    T.add_camera(scene, (0, -7, 1.5), (math.radians(80), 0, 0), lens=40)
    return scene


if __name__ == "__main__":
    T.register_addon()
    scene = build()
    T.setup_cycles(scene, SAMPLES, seed=1)
    c1 = T.render(scene, os.path.join(OUT, "cycles1.exr"))[0]
    T.setup_cycles(scene, SAMPLES, seed=2)
    c2 = T.render(scene, os.path.join(OUT, "cycles2.exr"))[0]
    T.setup_mirage(scene, SAMPLES)
    m = T.render(scene, os.path.join(OUT, "mirage.exr"))[0]
    err, expected = T.block_error(m, c1), T.block_error(c2, c1)
    ratio = T.mean_ratio(m, c1)
    ok = bool(np.all(np.abs(ratio - 1.0) < 0.02) and err <= 1.3 * expected + 0.002)
    print(f"LIGHT LINK RS vs Cycles: ratio {' '.join(f'{r:.4f}' for r in ratio)} | block error "
          f"{err * 100:.3f} %, expected {expected * 100:.3f} % | {'PASS' if ok else 'FAIL'}")
    from mirage import core, export
    session = core.Session()
    _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
    session.set_settings(world_color=world, max_bounces=12)
    W, H = 400, 240
    rs = session.render(W, H, SAMPLES).reshape(H, W, 4)[:, :, :3].astype(np.float64)
    acc = np.zeros_like(rs)
    for f in range(64):
        rt = session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, denoise=0, history_frames=0))
        acc += rt.reshape(H, W, 4)[:, :, :3]
    acc /= 64
    print(f"LIGHT LINK RT (64 frames, no denoiser) vs RS: block error {T.block_error(acc, rs) * 100:.3f} %, "
          f"mean ratio {' '.join(f'{r:.4f}' for r in T.mean_ratio(acc, rs))}")
    session.close()
    T.save_png([c1, m, acc], os.path.join(OUT, "light_link.png"))
    print("PASS" if ok else "FAIL")
