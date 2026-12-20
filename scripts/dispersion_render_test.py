"""Milestone 12: dispersion against the analytic spectral reference. An orthographic camera
looks through a prism (extruded along Z; apex 60 degrees, 35 for diamond; near minimum deviation)
at a thin white emissive strip placed in the deviated direction (one bounce: the two refractions
only, as the reference; light reflected inside the prism is left out): each wavelength sees the
strip through different columns, so the strip spreads into a spectrum across the image.

The reference traces the same geometry in 2D in numpy for 4096 wavelengths and 16 positions
per pixel column: Snell refraction with the Cauchy IOR (addon/mirage/spectral.py), exact
unpolarised Fresnel transmission at both faces, the strip's hit, and each wavelength's
colour from the CIE 1931 fit in linear Rec.709, normalised as Mirage's so that white stays
white. Both glasses (dense flint SF11 and diamond) are compared column by column with G1's
criterion: mean ratio per channel within 1 %, block error at most 1.25 times the expected
noise (two Mirage seeds) plus 0.02 %. Reported also: the column of each Fraunhofer line in
the render (colour centroid) against the reference.

    blender -b --factory-startup --python scripts/dispersion_render_test.py -- [samples] [case ...]
"""

import importlib.util
import math
import os
import sys

import bmesh
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

spec = importlib.util.spec_from_file_location("spectral", os.path.join(T.ROOT, "addon", "mirage", "spectral.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 4096
ONLY = argv[1:]
OUT = os.path.join(T.ROOT, "build", "dispersion")
W, H = 480, 16
STRIP_WIDTH, STRIP_DIST, STRENGTH = 0.06, 6.0, 10.0
CASES = (("sf11", 1.78472, 25.68, 60.0), ("diamond", 2.4175, 55.3, 35.0),  # IOR at d, Abbe, apex angle
         ("sf11_abbe0", 1.78472, 0.0, 60.0), ("diamond_abbe0", 2.4175, 0.0, 35.0))  # controls: no dispersion
M709 = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                 [0.0556434, -0.2040259, 1.0572252]])


def geometry(ior, apex_angle):
    """Prism corners (2D, xy), the camera's view (+y), and the strip: centre and direction
    along it, placed where the d line leaves at minimum deviation."""
    a = math.radians(apex_angle)
    theta1 = math.asin(ior * math.sin(a / 2))  # incidence at minimum deviation
    # Face 1's outward normal makes theta1 with -y (the incoming ray is +y).
    n1 = np.array([-math.sin(theta1), -math.cos(theta1)])
    t1 = np.array([n1[1], -n1[0]])  # along face 1
    apex = np.array([0.0, 0.0])
    side = 2.0
    p1 = apex - t1 * side  # face 1 from apex to p1
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    p2 = apex + rot @ (p1 - apex)  # face 2 from apex to p2 (apex angle a)
    corners = np.array([apex, p1, p2])
    corners -= 0.5 * (corners[0] + corners[1])  # the middle of face 1 at the origin: the camera's centre
    # d line through the centre column: trace it
    o, d, ok, _ = trace(corners, np.array([[0.0, -5.0]]), np.array([ior]))
    assert ok, "the centre ray misses the prism"
    centre = o[0] + d[0] * STRIP_DIST
    along = np.array([d[0][1], -d[0][0]])
    return corners, centre, along


def _refract(d, n, eta):
    """d unit, n unit facing against d, eta = n_in / n_out; (direction, cos_i, cos_t, ok)."""
    cos_i = -np.sum(d * n, axis=-1)
    sin2_t = eta ** 2 * (1.0 - cos_i ** 2)
    ok = sin2_t < 1.0
    cos_t = np.sqrt(np.maximum(1.0 - sin2_t, 0.0))
    t = eta[..., None] * d + (eta * cos_i - cos_t)[..., None] * n
    return t, cos_i, cos_t, ok


def _fresnel_t(cos_i, cos_t, eta):
    """Unpolarised transmittance from medium 1 to 2 with eta = n1 / n2."""
    rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t)
    rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t)
    return 1.0 - 0.5 * (rs * rs + rp * rp)


def _hit_segment(o, d, a, b):
    """t along rays o + t d to segment a-b, inf where missed."""
    e = b - a
    den = d[..., 0] * e[1] - d[..., 1] * e[0]
    w = a - o
    t = (w[..., 0] * e[1] - w[..., 1] * e[0]) / np.where(np.abs(den) > 1e-12, den, np.inf)
    s = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / np.where(np.abs(den) > 1e-12, den, np.inf)
    return np.where((t > 1e-6) & (s >= 0.0) & (s <= 1.0), t, np.inf)


def trace(corners, origins, iors):
    """Rays from origins along +y through the prism (faces 0-1 in, 0-2 out) for each IOR;
    exit origin, direction, ok and Fresnel transmittance (broadcast over origins x iors)."""
    o = origins[:, None, :] * np.ones((1, len(iors), 1))
    d = np.zeros_like(o)
    d[..., 1] = 1.0
    n_in = np.array([corners[1][1] - corners[0][1], -(corners[1][0] - corners[0][0])])
    n_in /= np.linalg.norm(n_in)
    if np.dot(n_in, corners[2] - corners[0]) > 0:
        n_in = -n_in  # outward
    t = _hit_segment(o, d, corners[0], corners[1])
    p = o + d * t[..., None]
    eta = np.broadcast_to(1.0 / iors, t.shape)
    d2, ci, ct, ok1 = _refract(d, np.broadcast_to(n_in, d.shape), eta)
    tr = _fresnel_t(ci, ct, eta)
    n_out = np.array([corners[2][1] - corners[0][1], -(corners[2][0] - corners[0][0])])
    n_out /= np.linalg.norm(n_out)
    if np.dot(n_out, corners[1] - corners[0]) > 0:
        n_out = -n_out
    t2 = _hit_segment(p, d2, corners[0], corners[2])
    q = p + d2 * t2[..., None]
    eta2 = np.broadcast_to(iors, t.shape)
    d3, ci2, ct2, ok2 = _refract(d2, np.broadcast_to(-n_out, d.shape), eta2)
    tr = tr * _fresnel_t(ci2, ct2, eta2)
    ok = np.isfinite(t) & np.isfinite(t2) & ok1 & ok2
    if origins.shape[0] == 1 and len(iors) == 1:
        return q[0], d3[0], ok[0], tr[0]
    return q, d3, ok, tr


def reference(ior, abbe, apex_angle, ortho_scale):
    corners, centre, along = geometry(ior, apex_angle)
    lam = np.linspace(360.0, 830.0, 4097)
    lam = 0.5 * (lam[1:] + lam[:-1])
    dl = 470.0 / 4096
    n = S.ior_at(ior, abbe, lam)
    rgb = S.cie_xyz(lam) @ M709.T
    norm = (S.cie_xyz(np.linspace(360, 830, 470001)) @ M709.T)
    norm = np.trapezoid(norm, np.linspace(360, 830, 470001), axis=0)
    rgb = rgb / norm  # white stays white
    sub = 16
    xs = ((np.arange(W * sub) + 0.5) / (W * sub) - 0.5) * ortho_scale
    origins = np.stack([xs, np.full_like(xs, -5.0)], axis=1)
    q, d3, ok, tr = trace(corners, origins, n)
    a, b = centre - along * STRIP_WIDTH / 2, centre + along * STRIP_WIDTH / 2
    hit = np.isfinite(_hit_segment(q, d3, a, b)) & ok
    col = (hit * tr) @ rgb * dl * STRENGTH  # (W * sub, 3)
    return col.reshape(W, sub, 3).mean(axis=1), corners, centre, along


def build(ior=None, abbe=None, corners=None, centre=None, along=None, ortho_scale=2.4):
    """The prism scene; without arguments the SF11 case (rt_parity.py)."""
    if ior is None:
        _, ior, abbe, apex = CASES[0]
        corners, centre, along = geometry(ior, apex)
    scene = T.empty_scene(W, H)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    mesh = bpy.data.meshes.new("prism")
    zl, zh = -5.0, 5.0
    v = [(c[0], c[1], z) for z in (zl, zh) for c in corners]
    mesh.from_pydata(v, [], [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)])
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)  # outward, for the glass's inside
    bm.to_mesh(mesh)
    bm.free()
    glass, _ = T.principled_material("glass", base_color=(1, 1, 1), roughness=0.0, transmission_weight=1.0,
                                     ior=ior)
    glass.mirage_abbe = abbe
    mesh.materials.append(glass)
    prism = bpy.data.objects.new("prism", mesh)
    scene.collection.objects.link(prism)
    strip = bpy.data.meshes.new("strip")
    a, b = centre - along * STRIP_WIDTH / 2, centre + along * STRIP_WIDTH / 2
    strip.from_pydata([(a[0], a[1], -8.0), (b[0], b[1], -8.0), (b[0], b[1], 8.0), (a[0], a[1], 8.0)], [],
                      [(0, 1, 2, 3)])
    strip.materials.append(T.emission_material("strip", (1, 1, 1), STRENGTH))
    so = bpy.data.objects.new("strip", strip)
    scene.collection.objects.link(so)
    T.add_camera(scene, (0.0, -5.0, 0.0), (math.radians(90), 0, 0), ortho_scale=ortho_scale)
    return scene


if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for name, ior, abbe, apex in CASES:
        if ONLY and name not in ONLY:
            continue
        ortho = 2.4
        ref, corners, centre, along = reference(ior, abbe, apex, ortho)
        scene = build(ior, abbe, corners, centre, along, ortho)
        T.setup_mirage(scene, SAMPLES, bounces=1)  # the two refractions only: no internal reflections
        m1 = T.render(scene, os.path.join(OUT, name, "mirage.exr"))[0]
        T.setup_mirage(scene, SAMPLES, bounces=1, seed=1)
        m2 = T.render(scene, os.path.join(OUT, name, "mirage_seed1.exr"))[0]
        p1, p2 = m1.mean(axis=0), m2.mean(axis=0)  # column profiles (rows are the same)
        refimg = np.repeat(ref[None], H, axis=0)
        ratio = p1.sum(axis=0) / np.maximum(ref.sum(axis=0), 1e-12)
        err = T.block_error(m1, refimg)
        expected = T.block_error(m1, m2) / math.sqrt(2.0)
        passed = bool(np.all(np.abs(ratio - 1.0) < 0.01) and err <= 1.25 * expected + 0.0002)
        ok_all = ok_all and passed
        lit = ref.sum(axis=1) > 0
        cols = np.arange(W)
        cen_ref = [float((ref[:, k] * cols).sum() / ref[:, k].sum()) for k in range(3)]
        cen = [float((p1[:, k] * cols).sum() / p1[:, k].sum()) for k in range(3)]
        print(f"DISPERSION {name:8s} ratio {' '.join(f'{r:.4f}' for r in ratio)} | block error {err * 100:.3f} %, "
              f"expected {expected * 100:.3f} % | RGB centroid column render {' '.join(f'{c:.2f}' for c in cen)}, "
              f"reference {' '.join(f'{c:.2f}' for c in cen_ref)} | lit columns {int(lit.sum())} | "
              f"{'PASS' if passed else 'FAIL'}", flush=True)
        T.save_png([np.repeat(p1[None], 40, 0), np.repeat(ref[None], 40, 0)], os.path.join(OUT, f"{name}.png"))
    print("PASS" if ok_all else "FAIL")
