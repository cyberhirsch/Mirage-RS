"""Noise comparison: renders a milestone 3 scene twice per renderer with different
seeds and reports each renderer's own noise, so variance can be told apart from bias.
Cycles runs with and without its light tree.

    blender -b --factory-startup --python scripts/noise_test.py -- [out_dir] [scene] [samples]

scene: veach (default), materials, emissive
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if len(args) > 0 else os.path.join(T.ROOT, "build", "noise"))
SCENE = args[1] if len(args) > 1 else "veach"
SAMPLES = int(args[2]) if len(args) > 2 else 1024

sys.argv = sys.argv[:sys.argv.index("--") + 1] + [OUT, "none"]  # milestone3_tests: run no test on import
import milestone3_tests as M  # noqa: E402

scene = {"veach": M.build_veach, "materials": M.build_materials, "emissive": M.build_emissive}[SCENE]()
folder = os.path.join(OUT, SCENE)


def pair(label, setup):
    imgs = []
    for seed in (1, 2):
        setup(seed)
        img, t = T.render(scene, os.path.join(folder, f"{label}_seed{seed}.exr"))
        imgs.append(img)
    return imgs, t


def cycles(light_tree):
    def setup(seed):
        T.setup_cycles(scene, SAMPLES, seed=seed)
        scene.cycles.use_light_tree = light_tree
    return setup


runs = {
    "cycles_tree": pair("cycles_tree", cycles(True)),
    "cycles_notree": pair("cycles_notree", cycles(False)),
    "mirage": pair("mirage", lambda seed: T.setup_mirage(scene, SAMPLES, seed=seed)),
}
ref = runs["cycles_tree"][0][0]
lit = ref.mean(axis=2) > 0.01
print(f"\n=== Noise, {SCENE}, {SAMPLES} spp ===")
for label, ((a, b), t) in runs.items():
    # Per-pixel relative noise of one render: the difference of two seeds has twice its variance.
    noise = np.sqrt(np.mean(((a - b) ** 2).mean(axis=2)[lit]) / 2) / ref.mean(axis=2)[lit].mean()
    print(f"{label:14s} pixel noise {noise * 100:6.2f} %  | 8x8 seed-vs-seed {T.block_error(a, b) * 100:.3f} %"
          f" | mean ratio to Cycles {T.mean_ratio(a, ref).mean():.4f} | {t:.1f} s")
T.save_png([runs["cycles_tree"][0][0], runs["cycles_notree"][0][0], runs["mirage"][0][0]],
           os.path.join(folder, "noise.png"))
