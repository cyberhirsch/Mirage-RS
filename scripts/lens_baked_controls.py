"""T-68 controls of Baked against Full. blender -b --factory-startup --python scripts/lens_baked_controls.py -- tiles|maxs|sharp|bake|mottle [spp]"""
import math
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, "G:/Code/Mirage/scripts")
args = sys.argv[sys.argv.index("--") + 1:]
what, spp = args[0], int(args[1]) if len(args) > 1 else 128
sys.argv = [sys.argv[0], "--", "G:/Code/Mirage/build/lens_vig", str(spp)]
import lens_baked_test as L
import tlx_testing as T
from mirage import core, export

OUT = "G:/Code/Mirage/build/owed/"
import os
os.makedirs(OUT, exist_ok=True)
FIVE = ("agfa_solagon_50_f2_us2745315_ex1", "nikon_af_nikkor_18_f28d_wo2021039813", "zeiss_distagon_28_f2_de2359156",
        "panasonic_leica_dg_summilux_25_f14_ii_jp2013003324", "schneider_super_angulon_75_f56_us3376091")


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()


def renders(scene, jobs, samples):
    """jobs: (name, baked, seed)."""
    session = core.Session()
    _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
    out = {}
    for name, baked, seed in jobs:
        session.set_settings(world_color=world, max_bounces=4, lens_baked=baked, seed=seed)
        out[name] = session.render(L.W, L.H, samples).reshape(L.H, L.W, 4)[:, :, :3].astype(np.float64)
    session.close()
    return out


def tile_rows(a, b, select):
    """As lens_baked_test.tile_shifts, the tiles chosen on select: (shift, x, y, eigen ratio, peak corr, corr at 0 / peak, counted)."""
    tile = 32
    ga, gb, gs = L.blur(a.mean(axis=2)), L.blur(b.mean(axis=2)), L.blur(select.mean(axis=2))
    rows = []
    for y in range(0, L.H - tile + 1, tile):
        for x in range(0, L.W - tile + 1, tile):
            s = gs[y:y + tile, x:x + tile]
            if s.std() < 0.05 * max(gs.mean(), 1e-6):
                continue
            p, q = ga[y:y + tile, x:x + tile], gb[y:y + tile, x:x + tile]
            p, q = p - p.mean(), q - q.mean()
            c = np.real(np.fft.ifft2(np.fft.fft2(p) * np.conj(np.fft.fft2(q))))
            iy, ix = np.unravel_index(np.argmax(c), c.shape)

            def sub(v0, v1, v2):
                d = v0 - 2 * v1 + v2
                return 0.5 * (v0 - v2) / d if d != 0 else 0.0
            dy = sub(c[iy - 1, ix], c[iy, ix], c[(iy + 1) % tile, ix])
            dx = sub(c[iy, ix - 1], c[iy, ix], c[iy, (ix + 1) % tile])
            sy = (iy + dy + tile / 2) % tile - tile / 2
            sx = (ix + dx + tile / 2) % tile - tile / 2
            t = s - s.mean()
            gy, gx = np.gradient(t)
            e = np.linalg.eigvalsh([[(gx * gx).sum(), (gx * gy).sum()], [(gx * gy).sum(), (gy * gy).sum()]])
            norm = max(math.sqrt((p * p).sum() * (q * q).sum()), 1e-12)
            rows.append((math.hypot(sx, sy), x, y, e[0] / max(e[1], 1e-12), c[iy, ix] / norm, c[0, 0] / max(c[iy, ix], 1e-12)))
    return rows


if what == "tiles":
    for lens in FIVE:
        for samples in (spp, spp * 8):
            fresh()
            im = renders(L.scene_main(lens), (("full", False, 0), ("full2", False, 1000), ("baked", True, 0)), samples)
            for label, a, b in (("Full/Full", im["full"], im["full2"]), ("Full/Baked", im["full"], im["baked"])):
                r = tile_rows(a, b, im["baked"])  # the same tiles for both: chosen on Baked, the clean image
                every = np.array([v[0] for v in r])
                kept = sorted((v for v in r if v[3] >= 0.02), reverse=True)
                s = np.array([v[0] for v in kept])
                print(f"CONTROL {lens[:8]} {samples} spp {label}: counted {len(s)} of {len(every)}, 95th {np.percentile(s, 95):.3f}, "
                      f"max {s.max():.3f}; all tiles 95th {np.percentile(every, 95):.3f}", flush=True)
                if label == "Full/Baked":
                    for v in kept[:3]:
                        print(f"    shift {v[0]:6.2f} at ({v[1]},{v[2]}) eigen ratio {v[3]:.3f} peak corr {v[4]:.3f} corr at 0 / peak {v[5]:.4f}", flush=True)
            if samples != spp:
                v = kept[0]
                x, y = v[1], v[2]
                crop = lambda i: np.kron(np.clip(i[max(y - 16, 0):y + 48, max(x - 16, 0):x + 48], 0, 1), np.ones((4, 4, 1)))
                T.save_png([crop(im["full"]), crop(im["baked"])], OUT + f"maxtile_{lens[:8]}.png",
                           labels=[f"Full {samples} spp tile {x},{y}", f"Baked {v[0]:.2f} px"])
elif what == "sharp":
    L.W, L.H = 960, 640
    lens = FIVE[1]
    fresh()
    scene = L.scene_main(lens)
    im = renders(scene, (("f1", False, 0), ("f2", False, 1000), ("b1", True, 0), ("b2", True, 1000)), spp)
    # Gradient energy across two seeds, so noise cancels: <grad a, grad a'>. Tiles on the wall's checker only.
    def energy(a, b, y0, y1, x0, x1):
        ga = np.gradient(a.mean(axis=2)[y0:y1, x0:x1])
        gb = np.gradient(b.mean(axis=2)[y0:y1, x0:x1])
        return float((ga[0] * gb[0] + ga[1] * gb[1]).mean())
    bw = im["b1"].mean(axis=2)
    gy, gx = np.gradient(L.blur(bw, 1))
    print(f"SHARP Nikon {spp} spp, 960 x 640, 11 m focus:", flush=True)
    wall = []
    for y in range(0, L.H - 64 + 1, 64):
        for x in range(0, L.W - 64 + 1, 64):
            ef, eb = energy(im["f1"], im["f2"], y, y + 64, x, x + 64), energy(im["b1"], im["b2"], y, y + 64, x, x + 64)
            wall.append((y, x, eb / max(ef, 1e-12), ef))
    top = np.percentile([w[3] for w in wall], 75)
    wall = [w for w in wall if w[3] >= top and w[3] > 0]
    print(f'SHARP energy cut {top:.6f}', flush=True)
    ratios = np.array([w[2] for w in wall])
    print(f"SHARP tiles with structure {len(wall)}: Baked / Full gradient energy median {np.median(ratios):.3f}, 5th {np.percentile(ratios, 5):.3f}, 95th {np.percentile(ratios, 95):.3f}", flush=True)
    for w in sorted(wall, key=lambda t: t[2])[:3] + sorted(wall, key=lambda t: t[2])[-3:]:
        print(f"    tile y {w[0]} x {w[1]}: ratio {w[2]:.3f}, Full energy {w[3]:.4f}", flush=True)
    T.save_png([im["f1"], im["b1"]], OUT + "nikon_sharp.png", labels=[f"Full {spp} spp", "Baked"])
    on_wall = [w for w in wall if w[0] >= 320 and 224 <= w[1] and w[1] + 64 <= 736]
    wr = np.array([w[2] for w in on_wall])
    print(f"SHARP wall tiles (array rows run bottom to top) {len(wr)}: ratio median {np.median(wr):.3f}, min {wr.min():.3f}, max {wr.max():.3f}", flush=True)
    y0, x0 = 400, 300
    crop = lambda i: np.kron(np.clip(i[y0:y0 + 128, x0:x0 + 200], 0, 1), np.ones((3, 3, 1)))
    T.save_png([crop(im["f1"]), crop(im["b1"])], OUT + "nikon_sharp_crop.png", labels=["Full, wall", "Baked, wall"])
elif what == "maxs":
    lens = FIVE[4]
    for samples in (spp, spp * 4):
        fresh()
        im = renders(L.scene_main(lens), (("full", False, 0), ("full2", False, 1000), ("baked", True, 0)), samples)
        for label, a_, b_ in (("Full/Full", im["full"], im["full2"]), ("Full/Baked", im["full"], im["baked"])):
            for v in tile_rows(a_, b_, im["baked"]):
                if v[1] == 0 and v[2] in (160, 192):
                    print(f"MAXS {samples} spp {label} tile (0,{v[2]}): shift {v[0]:.2f}, eigen ratio {v[3]:.3f}, peak corr {v[4]:.3f}, corr at 0 / peak {v[5]:.4f}", flush=True)
        ga, gb = L.blur(im["full"].mean(axis=2)), L.blur(im["baked"].mean(axis=2))
        p, q = ga[160:192, 0:32], gb[160:192, 0:32]
        print(f"MAXS {samples} spp tile (0,160) Baked rms against Full {np.sqrt(((p - q) ** 2).mean()):.5f}, tile mean {q.mean():.4f}, std {q.std():.4f}", flush=True)
        z = lambda i: np.kron(np.clip(i[150:210, 0:60] * 4.0, 0, 1), np.ones((6, 6, 1)))
        T.save_png([z(im["full"]), z(im["baked"])], OUT + f"schneider_tile_{samples}.png", labels=[f"Full x4 {samples}", "Baked x4"])
elif what == "bake":
    for lens in FIVE:
        got = []
        for _ in range(3):
            fresh()
            scene = L.scene_main(lens)
            session = core.Session()
            _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
            session.set_settings(world_color=world, max_bounces=4, lens_baked=False)
            session.render(64, 64, 1)  # compiled and warm
            session.set_settings(world_color=world, max_bounces=4, lens_baked=True)
            t = time.perf_counter()
            session.render(64, 64, 1)
            first = time.perf_counter() - t
            t = time.perf_counter()
            session.render(64, 64, 1)
            second = time.perf_counter() - t
            session.close()
            got.append(first - second)
        print(f"BAKE {lens[:8]} (untimed conditions): first render less second, {' '.join(f'{g * 1e3:.0f}' for g in got)} ms", flush=True)
elif what == "mottle":
    for lens in FIVE:
        fresh()
        g = renders(L.scene_white(lens), (("b", True, 0),), 512)["b"].mean(axis=2)
        r = (L.blur(g, 2) / L.blur(g, 24) - 1.0)[32:-32, 32:-32]
        print(f"MOTTLE {lens[:8]} 512 spp: std {r.std() * 100:.3f} %, min {r.min() * 100:.2f} %, max {r.max() * 100:.2f} %", flush=True)
