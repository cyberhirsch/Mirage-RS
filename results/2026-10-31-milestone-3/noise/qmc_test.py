"""Is Cycles' lower noise from its sample pattern? Average N one-sample Cycles renders
(each pixel gets one sample per seed, so no stratification within the pixel) and
compare with one N-sample Cycles render and with Mirage."""
import os, sys
import numpy as np
sys.path.insert(0, r"G:\Code\Mirage\scripts")
out = sys.argv[sys.argv.index("--") + 1]
sys.argv = sys.argv[:sys.argv.index("--") + 1] + [out, "none"]
import tlx_testing as T
import milestone3_tests as M

N = 64
scene = M.build_veach()
tmp = os.path.join(out, "tmp.exr")

def cyc(samples, seed, pattern="TABULATED_SOBOL"):
    T.setup_cycles(scene, samples, seed=seed)
    scene.cycles.sampling_pattern = pattern
    return T.render(scene, tmp)[0]

def tlx(samples, seed):
    T.setup_mirage(scene, samples, seed=seed)
    return T.render(scene, tmp)[0]

ref = cyc(4096, 99)
lit = T.blocks(ref, 8).mean(axis=2) > 0.05

def noise(a, b):
    d = np.abs(T.blocks(a, 8) - T.blocks(b, 8)).mean(axis=2)
    return float(d[lit].sum() / T.blocks(ref, 8).mean(axis=2)[lit].sum())

def pixnoise(a, b):
    m = ref.mean(axis=2) > 0.05
    return float(np.median(np.abs(a - b).mean(axis=2)[m] / ref.mean(axis=2)[m]))

res = {}
res["cycles 64spp sobol"] = (cyc(N, 1), cyc(N, 2))
res["cycles 64spp blue"] = (cyc(N, 1, "BLUE_NOISE"), cyc(N, 2, "BLUE_NOISE"))
res["cycles 64x1spp"] = tuple(sum(cyc(1, 1000 * s + i) for i in range(N)) / N for s in (1, 2))
res["mirage 64spp"] = (tlx(N, 1), tlx(N, 2))
for k, (a, b) in res.items():
    print(f"RESULT {k:20s} block noise {noise(a, b) * 100:.3f} %  median pixel |diff| {pixnoise(a, b) * 100:.2f} %"
          f"  mean ratio {T.mean_ratio(a, ref).mean():.4f}")
