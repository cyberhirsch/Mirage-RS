"""Dispersion tables (milestone 12), CPU side: index of refraction per wavelength from an
IOR and an Abbe number, and hero-wavelength sampling tables; the reference for
scripts/dispersion_render_test.py. The kernel (device.cu, sampleWavelength) uses the same
Cauchy fit and colour matching fit: a path takes one wavelength when it first meets a
dispersive surface, sampled from the fit's positive lobes directly (no table).

Blender 5.2 has no Dispersion input on its BSDF nodes and Cycles has no dispersion, so
there is no Cycles convention to match: the Abbe number is Mirage's own material property,
Material.mirage_abbe (0 for none), exported as MaterialTable.dispersion.

IOR: two-term Cauchy, n(lambda) = A + B / lambda^2, fitted so that n(d) = ior and
(n(d) - 1) / (n(F) - n(C)) = abbe, at the Fraunhofer d, F and C lines.

Sampling: wavelengths in [360, 830] nm with a pdf proportional to the sum of the CIE 1931
colour matching functions (the multi-lobe Gaussian fit of Wyman, Sloan and Shirley 2013),
by inverse CDF over a table; hero wavelengths: the sample and its rotations by k/4 of the
range (Wilkie et al. 2014)."""

import numpy as np

LAMBDA_D, LAMBDA_F, LAMBDA_C = 587.56, 486.13, 656.27  # nm
LAMBDA_MIN, LAMBDA_MAX = 360.0, 830.0
HERO = 4


def cauchy(ior, abbe):
    """(A, B) with B in nm^2; B = 0 (no dispersion) for abbe <= 0 or infinite."""
    if not abbe or abbe <= 0.0 or not np.isfinite(abbe):
        return ior, 0.0
    b = (ior - 1.0) / (abbe * (LAMBDA_F ** -2 - LAMBDA_C ** -2))
    return ior - b / LAMBDA_D ** 2, b


def ior_at(ior, abbe, wavelength):
    a, b = cauchy(ior, abbe)
    return a + b / np.asarray(wavelength, np.float64) ** 2


def _g(x, mu, s1, s2):
    return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)


def cie_xyz(wavelength):
    """CIE 1931 colour matching functions, multi-lobe fit (Wyman, Sloan, Shirley 2013)."""
    x = np.asarray(wavelength, np.float64)
    xb = 1.056 * _g(x, 599.8, 37.9, 31.0) + 0.362 * _g(x, 442.0, 16.0, 26.7) - 0.065 * _g(x, 501.1, 20.4, 26.2)
    yb = 0.821 * _g(x, 568.8, 46.9, 40.5) + 0.286 * _g(x, 530.9, 16.3, 31.1)
    zb = 1.217 * _g(x, 437.0, 11.8, 36.0) + 0.681 * _g(x, 459.0, 26.0, 13.8)
    return np.stack([xb, yb, zb], axis=-1)


def sampling_table(n=1024):
    """(wavelengths (n + 1,), cdf (n + 1,)) of the pdf proportional to x + y + z, for
    inverse-CDF sampling (piecewise linear pdf over n cells)."""
    lam = np.linspace(LAMBDA_MIN, LAMBDA_MAX, n + 1)
    p = cie_xyz(lam).sum(axis=1)
    cells = 0.5 * (p[1:] + p[:-1]) * np.diff(lam)
    cdf = np.concatenate([[0.0], np.cumsum(cells)])
    return lam, cdf / cdf[-1]


def pdf(wavelength, table=None):
    lam, cdf = table or sampling_table()
    p = cie_xyz(lam).sum(axis=1)
    norm = np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(lam))
    return cie_xyz(wavelength).sum(axis=-1) / norm


def sample(u, table=None):
    """Wavelengths for uniform u in [0, 1): inverse of the table's CDF, exact for the
    piecewise linear pdf in each cell."""
    lam, cdf = table or sampling_table()
    u = np.asarray(u, np.float64)
    i = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, len(lam) - 2)
    p = cie_xyz(lam).sum(axis=1)
    norm = np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(lam))
    p0, p1, h = p[i] / norm, p[i + 1] / norm, lam[i + 1] - lam[i]
    r = u - cdf[i]  # area to cover within the cell: p0 t + (p1 - p0) t^2 / (2 h)
    a = (p1 - p0) / (2.0 * h)
    t = np.where(np.abs(a) > 1e-12, (-p0 + np.sqrt(np.maximum(p0 * p0 + 4.0 * a * r, 0.0))) / (2.0 * np.where(np.abs(a) > 1e-12, a, 1.0)),
                 r / np.maximum(p0, 1e-30))
    return lam[i] + t


def hero(u, table=None):
    """HERO wavelengths per u: the samples of (u + k / HERO) mod 1, k = 0 .. HERO - 1."""
    u = np.asarray(u, np.float64)[..., None]
    return sample((u + np.arange(HERO) / HERO) % 1.0, table)
