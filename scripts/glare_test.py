"""Milestone 9.1: glare from the aperture's diffraction pattern.

1. A small, very bright emitter in a dark scene: the Glare pass shows one ray per edge
   normal of the aperture polygon (6 blades: 6 rays, 5 blades: 10), at the angles of the
   analytic pattern (the edges' normals); rotation turns them, a smaller f-stop shortens them.
2. Energy: with the veil off, the glare moves light without making it (image sums agree).
   With pixels small enough to resolve them, the rays carry coloured fringes by wavelength;
   at the default pixel a plain tint.
3. Cost in real time at 1920 x 1080 (target <= 2 ms).

    blender -b --factory-startup --python scripts/glare_test.py -- [out_dir]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
OUT = os.path.abspath(argv[0] if argv else os.path.join(T.ROOT, "build", "glare"))
W, H = 640, 480
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def build():
    scene = T.empty_scene(W, H)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    lamp = T.emission_material("lamp", (1.0, 1.0, 1.0), 2e6)
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, lamp, radius=0.002, location=(0, 0, 0))
    T.add_camera(scene, (0, -10, 0), (math.radians(90), 0, 0), lens=50)
    return scene


def session_for(scene):
    from mirage import core, export
    session = core.Session()
    _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
    return session, world, core, export


def render(session, world, core, glare):
    session.set_settings(world_color=world, max_bounces=0, glare=glare)
    color = session.render(W, H, 16).reshape(H, W, 4)
    out = session.get_pass(core.PASS_COMBINED, W, H).reshape(H, W, 4)
    g = session.get_pass(core.PASS_GLARE, W, H).reshape(H, W, 4)
    return color, out, g


def ray_angles(glare, r0=25, r1=120, bins=720):
    """Directions (degrees, y up) where the glare's angular profile peaks."""
    lum = glare[:, :, :3].sum(axis=2)
    ys, xs = np.nonzero(np.ones_like(lum, bool))
    cy, cx = np.unravel_index(np.argmax(lum), lum.shape)
    # the source: brightest point of the image itself is better; use the centre of mass of the
    # strongest pixels
    dx, dy = xs - W / 2 + 0.5, ys - H / 2 + 0.5
    r = np.hypot(dx, dy)
    m = (r > r0) & (r < r1)
    ang = np.degrees(np.arctan2(dy[m], dx[m])) % 360
    prof = np.bincount((ang * bins / 360).astype(int), weights=lum.ravel()[m] * r[m] ** 2, minlength=bins)
    cnt = np.bincount((ang * bins / 360).astype(int), minlength=bins)
    prof = prof / np.maximum(cnt, 1)
    k = 9  # smooth over 4.5 degrees
    sm = np.convolve(np.concatenate([prof[-k:], prof, prof[:k]]), np.ones(k) / k, "same")[k:-k]
    peaks = [i for i in range(bins) if sm[i] >= sm[i - 1] and sm[i] > sm[(i + 1) % bins]
             and sm[i] > 0.2 * sm.max()]
    # Neighbouring maxima of one ray (pixel steps along an oblique line): the strongest.
    merged = []
    for i in sorted(peaks, key=lambda i: -sm[i]):
        if all(min(abs(i - j), bins - abs(i - j)) * 360 / bins > 10 for j in merged):
            merged.append(i)
    return sorted(i * 360 / bins for i in merged), sm


def expected(blades, rotation):
    """Edge normals of the aperture polygon (corners at rotation + (2k - 1) pi / n), and their
    opposites: the directions of the diffraction rays."""
    a = {round((math.degrees(rotation + 2 * math.pi * k / blades)) % 360, 3) for k in range(blades)}
    a |= {round((x + 180) % 360, 3) for x in a}
    return sorted(a)


def match(found, want, tol=3.0):
    def d(a, b):
        return abs((a - b + 180) % 360 - 180)
    return len(found) == len(want) and all(min(d(f, w) for f in found) < tol for w in want)


def length(glare):
    lum = glare[:, :, :3].sum(axis=2)
    ys, xs = np.nonzero(lum > 1e-3 * lum.max())
    return float(np.percentile(np.hypot(xs - W / 2, ys - H / 2), 99))


if __name__ == "__main__":
    T.register_addon()
    os.makedirs(OUT, exist_ok=True)
    scene = build()
    session, world, core, export = session_for(scene)
    pitch = 36e-3 / W
    sheets = []
    for blades, rot in ((6, 0.0), (6, 0.35), (5, 0.0)):
        base = dict(strength=1.0, veil=0.0, fstop=8.0, pixel_pitch=pitch, blades=blades, rotation=rot)
        color, out, g = render(session, world, core, base)
        found, _ = ray_angles(g)
        want = expected(blades, rot)
        check(f"{blades} blades, rotation {rot}", match(found, want),
              f"{len(found)} rays at {', '.join(f'{a:.1f}' for a in found)}; analytic {len(want)} at "
              f"{', '.join(f'{a:.1f}' for a in want)}")
        sheets.append(g[:, :, :3])
        if blades == 6 and rot == 0.0:
            moved = float(out[:, :, :3].sum() - color[:, :, :3].sum()) / float(color[:, :, :3].sum())
            check("glare moves light, makes none", abs(moved) < 0.01,
                  f"image sum changes by {moved * 100:.3f} %")
            _, _, g16 = render(session, world, core, dict(base, fstop=16.0))
            _, _, g4 = render(session, world, core, dict(base, fstop=4.0))
            e4, e8, e16 = (float(x[:, :, :3].clip(0).sum()) for x in (g4, g, g16))
            check("stopping down strengthens the rays", 1.8 < e8 / e4 < 2.2 and 1.8 < e16 / e8 < 2.2,
                  f"light in the rays at f/4, f/8, f/16: {e4:.4g}, {e8:.4g}, {e16:.4g} (lines scale with N)")
    # Fringes: the colour along a ray, at a pixel that resolves lambda N and at the default.
    spread = {}
    for label, pixel, stop in (("fine", 1.5e-6, 22.0), ("default", pitch, 8.0)):
        _, _, g = render(session, world, core, dict(strength=1.0, veil=0.0, fstop=stop, pixel_pitch=pixel, blades=6))
        found, _ = ray_angles(g)
        a = math.radians(found[0])
        rs = np.arange(3, 30)  # the bands wash out over a few periods: channels span a band of wavelengths
        px = np.clip((W / 2 - 0.5 + rs * math.cos(a)).round().astype(int), 0, W - 1)
        py = np.clip((H / 2 - 0.5 + rs * math.sin(a)).round().astype(int), 0, H - 1)
        c = np.stack([g[np.clip(py + d, 0, H - 1), px, :3] for d in (-1, 0, 1)]).sum(axis=0)
        c = c[c.sum(axis=1) > 0]
        spread[label] = float(np.std(c[:, 0] / np.maximum(c.sum(axis=1), 1e-30)))
        if label == "fine":
            sheets.append(g[:, :, :3])
    check("fringes by wavelength where a pixel resolves them", spread["fine"] > 0.02 and spread["default"] < 0.01,
          f"spread of red's share along a ray: {spread['fine']:.4f} at 1.5 um, f/22; {spread['default']:.4f} at the default")
    T.save_png([np.log1p(1e4 * s) / np.log1p(1e4 * max(s.max(), 1e-9)) for s in sheets],
               os.path.join(OUT, "glare_rays.png"))
    session.close()

    # Cost in real time at 1080p.
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    session, world, core, export = session_for(scene)
    times = {}
    for label, glare in (("off", None), ("on", dict(strength=1.0, veil=0.02, blades=6, fstop=8.0))):
        session.set_settings(world_color=world, max_bounces=1, glare=glare)
        t = []
        for f in range(40):
            session.render_frame_pinned(1920, 1080, core.Realtime.make(f, reset=f == 0, denoise=2, max_bounces=1))
            if f >= 10:
                t.append(session.frame_stats()["total_ms"])
        times[label] = float(np.median(t))
    session.close()
    cost = times["on"] - times["off"]
    check("glare cost at 1080p in RT", cost <= 2.0,
          f"{cost:.2f} ms (frame {times['off']:.1f} ms without, {times['on']:.1f} ms with)")
    print(f"=== Glare: {sum(results)} of {len(results)} checks pass ===")
    print("PASS" if all(results) else "FAIL")
