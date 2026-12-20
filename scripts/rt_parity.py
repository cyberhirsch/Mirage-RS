"""RT parity (milestone 11a done-when): renders the scene of each named test script in RS
(progressive samples, no denoiser) and in RT (render_frame at the viewport defaults, a still
camera, a fixed number of frames) and reports how far RT is from RS: mean ratio per channel
and the block error, the measure tlx_testing.compare_with_cycles uses.

    blender -b --factory-startup --python scripts/rt_parity.py -- [--frames 240] [--samples 1024] test ...

Each test is a module of scripts/ with a build() returning the scene (world_test, bump_test,
layers_test ...) and optionally SETTINGS, extra Session.set_settings arguments. Writes build/rt_parity/<test>.png (RS | RT | |diff| x 10)."""

import importlib
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OPTS = dict(zip(args, args[1:]))
FRAMES = int(OPTS.get("--frames", 240))
SAMPLES = int(OPTS.get("--samples", 1024))
TESTS = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
OUT = os.path.join(T.ROOT, "build", "rt_parity")
BOUNCES = 4


def parity(name):
    sys.argv = [sys.argv[0], "--"]  # the module reads its own arguments on import
    module = importlib.import_module(name)
    from mirage import core, export
    scene = module.build()
    w, h = scene.render.resolution_x, scene.render.resolution_y
    depsgraph = bpy.context.evaluated_depsgraph_get()
    session = core.Session()
    _, _, world = export.export_scene(session, depsgraph)
    session.set_settings(world_color=world, max_bounces=BOUNCES, seed=0, **getattr(module, "SETTINGS", {}))
    rs = session.render_samples(w, h, 0, SAMPLES).reshape(h, w, 4)[:, :, :3].astype(np.float64)
    rt = None
    for f in range(FRAMES):
        rt = session.render_frame(w, h, core.Realtime.make(f, reset=f == 0, max_bounces=BOUNCES))
    rt = rt.reshape(h, w, 4)[:, :, :3].astype(np.float64)
    ratio = T.mean_ratio(rt, rs)
    err = T.block_error(rt, rs)
    os.makedirs(OUT, exist_ok=True)
    T.save_png([rs, rt, np.abs(rt - rs) * 10.0], os.path.join(OUT, f"{name}.png"))
    print(f"PARITY {name:16s} RT/RS ratio {' '.join(f'{r:.4f}' for r in ratio)} | block error {err * 100:6.3f} %",
          flush=True)


for test in TESTS:
    parity(test)
