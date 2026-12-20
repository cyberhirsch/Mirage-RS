"""T-59: cost of the always-on motion flags. Times Mirage RS on benchmark.py's cornell and
materials scenes (plain sampling, no denoiser) at 32, 64 and 128 samples, median of 5 runs.
Since T-59 the motion flags are compiled in only for scenes with object motion; the 2026-11-02
A/B (flags always on vs off) used a TLX_MOTION_OFF switch since removed.

    blender -b --factory-startup --python scripts/motion_flag_cost.py -- [scene ...]
"""

import importlib.util
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

SCENES = T.script_args() or ["cornell", "materials"]
OUT = os.path.join(T.ROOT, "build", "motion_flag_cost")

# benchmark.py runs main() on import: give it an unknown stage and keep its helpers.
argv = sys.argv
sys.argv = argv[:argv.index("--") + 1] + [OUT, "none", SCENES[0]] if "--" in argv else argv + ["--", OUT, "none", SCENES[0]]
spec = importlib.util.spec_from_file_location("benchmark", os.path.join(os.path.dirname(__file__), "benchmark.py"))
B = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(B)
except SystemExit:
    pass
sys.argv = argv

label = "auto"
for name in SCENES:
    scene = B.build(name)
    for spp in (32, 64, 128):
        B.configure(scene, "MIRAGE", spp, seed=1)
        B.render(scene, "MIRAGE", os.path.join(OUT, f"{name}_{label}.exr"))  # warm-up
        times = []
        for _ in range(5):
            util, _mem = B.wait_for_gpu()
            _img, t, _o = B.render(scene, "MIRAGE", os.path.join(OUT, f"{name}_{label}.exr"))
            times.append(t)
        print(f"FLAGCOST {label} {name} {spp} spp: median {statistics.median(times):.3f} s "
              f"(min {min(times):.3f}, max {max(times):.3f}; GPU busy {util} % before the last run)", flush=True)
