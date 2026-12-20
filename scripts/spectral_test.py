"""Milestone 12, dispersion tables (CPU only, no Blender needed): addon/mirage/spectral.py
against the analytic formulas.

Checked: the Cauchy fit reproduces the IOR at the d line and the Abbe number for BK7
(1.5168, 64.17) and dense flint SF11 (1.78472, 25.68); BK7's fitted IOR at F and C is
within 2e-4 of the catalogue; no dispersion when abbe is 0; the CDF ends at 1 and is
monotone; sampled wavelengths follow the pdf (histogram chi-square over 200,000 samples);
the inverse is exact (pdf integral up to the sample equals u); hero wavelengths are the
rotations of u.

    python scripts/spectral_test.py
"""

import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location(
    "spectral", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "addon", "mirage", "spectral.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")


for name, nd, vd in (("BK7", 1.5168, 64.17), ("SF11", 1.78472, 25.68)):
    n_d, n_f, n_c = S.ior_at(nd, vd, [S.LAMBDA_D, S.LAMBDA_F, S.LAMBDA_C])
    abbe = (n_d - 1) / (n_f - n_c)
    check(f"{name}: n(d) and Abbe reproduced", abs(n_d - nd) < 1e-12 and abs(abbe - vd) < 1e-9,
          f"n(d) {n_d:.6f}, Abbe {abbe:.4f}")
_, n_f, n_c = S.ior_at(1.5168, 64.17, [S.LAMBDA_D, S.LAMBDA_F, S.LAMBDA_C])
check("BK7 n(F), n(C) near the catalogue (1.52238, 1.51432)", abs(n_f - 1.52238) < 2e-4 and abs(n_c - 1.51432) < 2e-4,
      f"{n_f:.5f} {n_c:.5f}")
check("no dispersion for abbe 0", np.allclose(S.ior_at(1.5, 0.0, [400, 700]), 1.5))

lam, cdf = table = S.sampling_table()
check("CDF monotone, 0 to 1", cdf[0] == 0.0 and abs(cdf[-1] - 1.0) < 1e-12 and np.all(np.diff(cdf) >= 0))
rng = np.random.default_rng(5)
u = rng.random(200_000)
w = S.sample(u, table)
check("samples in range", w.min() >= S.LAMBDA_MIN and w.max() <= S.LAMBDA_MAX)
edges = np.linspace(S.LAMBDA_MIN, S.LAMBDA_MAX, 48)
hist, _ = np.histogram(w, edges)
fine = np.linspace(S.LAMBDA_MIN, S.LAMBDA_MAX, 47 * 64 + 1)
pf = S.pdf(fine, table)
expect = np.array([np.trapezoid(pf[i * 64:(i + 1) * 64 + 1], fine[i * 64:(i + 1) * 64 + 1]) for i in range(47)]) * len(w)
mask = expect > 20
chi2 = float(np.sum((hist[mask] - expect[mask]) ** 2 / expect[mask]))
dof = int(mask.sum()) - 1
check("samples follow the pdf (chi-square)", chi2 < dof + 4 * np.sqrt(2 * dof), f"chi2 {chi2:.1f}, dof {dof}")
uu = np.array([0.0, 0.1, 0.37, 0.5, 0.9, 0.999])
ww = S.sample(uu, table)
fine = np.linspace(S.LAMBDA_MIN, S.LAMBDA_MAX, 200_001)
c = np.concatenate([[0.0], np.cumsum(0.5 * (S.pdf(fine[1:], table) + S.pdf(fine[:-1], table)) * np.diff(fine))])
back = np.interp(ww, fine, c)
check("inverse CDF exact", np.allclose(back, uu, atol=2e-4), np.round(back, 5).tolist())
h = S.hero([0.1, 0.8], table)
check("hero wavelengths are the rotations", h.shape == (2, S.HERO)
      and np.allclose(h[0], S.sample([0.1, 0.35, 0.6, 0.85], table)) and np.allclose(h[1], S.sample([0.8, 0.05, 0.3, 0.55], table)))
print("PASS" if all(results) else "FAIL")
