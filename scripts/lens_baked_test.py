"""Milestone 9.1: baked lens mode against the full lens shader, on five blenser lenses.

    distortion  the milestone 7 scene at 1024 spp: shift between Baked and Full per 32 x 32 tile
                (cross-correlation, sub-pixel), on tiles chosen once from a 4096 spp Full image and
                kept in lens_baked_tiles.json: structure in both directions, as along an edge or a
                gradient no shift can be measured; target <= 0.5 px, against Full's own second seed
    vignetting  a uniform white world: Baked / Full by image radius; target within 2 %
    bokeh       small bright emitters far behind the focus: side-by-side images and their
                correlation
    aperture    one lens with five blades, focused close: spots stacked, Baked's shape against
                Full's and against itself mirrored

    blender -b --factory-startup --python scripts/lens_baked_test.py -- [out_dir] [samples]
    blender -b --factory-startup --python scripts/lens_baked_test.py -- pick-tiles
"""

import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
OUT = os.path.abspath(argv[0] if argv and argv[0] != "pick-tiles" else os.path.join(T.ROOT, "build", "lens_baked"))
SAMPLES = int(argv[1]) if len(argv) > 1 and argv[0] != "pick-tiles" else 256
W, H = 480, 320
PICK = bool(argv) and argv[0] == "pick-tiles"
if PICK:
    argv = []
TILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lens_baked_tiles.json")
LENSES = tuple(a for a in argv[2:]) or ("agfa_solagon_50_f2_us2745315_ex1", "nikon_af_nikkor_18_f28d_wo2021039813",
          "zeiss_distagon_28_f2_de2359156", "panasonic_leica_dg_summilux_25_f14_ii_jp2013003324",
          "schneider_super_angulon_75_f56_us3376091")
results = []

T.register_addon()
from mirage import core, export  # noqa: E402
import blenser_sweep as S  # noqa: E402

with open(os.path.join(S.BLENSER, "catalogue.json"), encoding="utf-8") as f:
    CATALOGUE = {x["id"]: x for x in json.load(f)}


def check(name, ok, detail):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)


def camera(scene, lens, focus):
    cam = T.add_camera(scene, (0, -7.0, 1.4), (1.45, 0, 0.0), lens=35)
    cam.data.sensor_width = 36.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = focus
    S.apply_lens(cam.data, CATALOGUE[lens])
    scene.cycles.shading_system = True


def scene_main(lens):
    scene = T.empty_scene(W, H)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.6)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=40)
    tex = T.diffuse_material("tiles", (0.8, 0.8, 0.8))
    nt = tex.node_tree
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 12.0
    nt.links.new(chk.outputs["Color"], next(n for n in nt.nodes if n.type == "BSDF_DIFFUSE").inputs["Color"])
    wall = T.add_object(bpy.ops.mesh.primitive_plane_add, tex, size=12, location=(0, 4.0, 3.0))
    wall.rotation_euler = (math.radians(90), 0, 0)
    colours = ((0.8, 0.2, 0.1), (0.1, 0.6, 0.2), (0.2, 0.3, 0.8), (0.8, 0.7, 0.1))
    for i, c in enumerate(colours):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material(f"ball{i}", c), smooth=True,
                     radius=0.6, location=(-2.4 + 1.6 * i, 1.5 * i - 1.0, 0.6))
    camera(scene, lens, 11.0)
    return scene


def scene_white(lens):
    scene = T.empty_scene(W, H)
    T.set_world(scene, (1.0, 1.0, 1.0), 1.0)
    camera(scene, lens, 11.0)
    return scene


def scene_bokeh(lens):
    scene = T.empty_scene(W, H)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    lamp = T.emission_material("lamp", (1.0, 1.0, 1.0), 3000.0)
    for x in (-6.0, 0.0, 6.0):
        for z in (-2.0, 1.4, 5.0):
            T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, lamp, radius=0.03, location=(x, 30.0, z))
    camera(scene, lens, 2.0)
    return scene


def scene_spots(lens, blades):
    scene = T.empty_scene(W, H)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    lamp = T.emission_material("lamp", (1.0, 1.0, 1.0), 3000.0)
    for i in range(-2, 3):
        for j in range(-2, 3):
            T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, lamp, radius=0.03,
                         location=(i * 5.04, 30.0, -3.1 + j * 3.24))
    camera(scene, lens, 0.35)
    p = scene.camera.data.cycles_custom
    p["blades"] = blades
    p["dispersion"] = 0
    return scene


def spot_stack(img):
    """The middle nine spots of scene_spots, each centred on its centroid: noise out, shape left."""
    g = img.mean(axis=2)
    out = np.zeros((81, 81))
    for y in range(1, 4):
        for x in range(1, 4):
            y0, y1, x0, x1 = y * H // 5, (y + 1) * H // 5, x * W // 5, (x + 1) * W // 5
            w = g[y0:y1, x0:x1]
            yy, xx = np.mgrid[y0:y1, x0:x1]
            cy, cx = int((yy * w).sum() / w.sum()), int((xx * w).sum() / w.sum())
            out += g[cy - 40:cy + 41, cx - 40:cx + 41]
    out = blur(out / out.max(), 1)
    return out > 0.5 * np.percentile(out, 99)


def render_pair(scene, samples=0, control=False):
    session = core.Session()
    _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
    out = {}
    for baked in (False, True):
        session.set_settings(world_color=world, max_bounces=4, lens_baked=baked)
        out[baked] = session.render(W, H, samples or SAMPLES).reshape(H, W, 4)[:, :, :3].astype(np.float64)
    if control:
        session.set_settings(world_color=world, max_bounces=4, lens_baked=False, seed=1000)
        out[None] = session.render(W, H, samples or SAMPLES).reshape(H, W, 4)[:, :, :3].astype(np.float64)
    session.close()
    return (out[False], out[True], out[None]) if control else (out[False], out[True])


def blur(g, k=2):
    """Box blur of (2k + 1) pixels each way: the Full image's noise would decide the peaks."""
    c = np.cumsum(np.cumsum(np.pad(g, k + 1, mode="edge"), axis=0), axis=1)
    n = 2 * k + 1
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n])[:g.shape[0], :g.shape[1]] / (n * n)


def pick_tiles(full, tile=32):
    """The tiles of an image with structure in both directions: [x, y] each."""
    g = blur(full.mean(axis=2))
    picked = []
    for y in range(0, H - tile + 1, tile):
        for x in range(0, W - tile + 1, tile):
            q = g[y:y + tile, x:x + tile]
            if q.std() < 0.05 * max(g.mean(), 1e-6):
                continue
            gy, gx = np.gradient(q - q.mean())
            e = np.linalg.eigvalsh([[(gx * gx).sum(), (gx * gy).sum()], [(gx * gy).sum(), (gy * gy).sum()]])
            if e[0] >= 0.02 * e[1]:
                picked.append([x, y])
    return picked


def tile_shifts(a, b, tiles, tile=32):
    ga, gb = blur(a.mean(axis=2)), blur(b.mean(axis=2))
    shifts = []
    for x, y in tiles:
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
        shifts.append(math.hypot(sx, sy))
    return np.array(shifts)


def radial(img, bins=12):
    lum = img.mean(axis=2)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - W / 2 + 0.5, yy - H / 2 + 0.5) / math.hypot(W / 2, H / 2)
    k = np.minimum((r * bins).astype(int), bins - 1)
    return np.bincount(k.ravel(), lum.ravel(), bins) / np.maximum(np.bincount(k.ravel(), minlength=bins), 1)


def main_pick():
    picked = {}
    for lens in LENSES:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        T.register_addon()
        session = core.Session()
        scene = scene_main(lens)
        _, _, world = export.export_scene(session, bpy.context.evaluated_depsgraph_get())
        session.set_settings(world_color=world, max_bounces=4, lens_baked=False)
        full = session.render(W, H, 4096).reshape(H, W, 4)[:, :, :3].astype(np.float64)
        session.close()
        picked[lens] = pick_tiles(full)
        print(f"TILES {lens}: {len(picked[lens])} of {(W // 32) * (H // 32)}", flush=True)
    with open(TILES, "w") as f:
        json.dump(picked, f)


if __name__ == "__main__" and PICK:
    main_pick()
elif __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with open(TILES) as f:
        FIXED = json.load(f)
    rows = []
    for lens in LENSES:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        T.register_addon()
        full, baked, again = render_pair(scene_main(lens), 1024, True)
        T.save_png([full, baked], os.path.join(OUT, f"{lens}_main.png"))
        tiles = FIXED[lens]
        s, own = tile_shifts(full, baked, tiles), tile_shifts(full, again, tiles)
        whole = (W // 32) * (H // 32)
        check(f"{lens} distortion", len(s) > 10 and np.percentile(s, 95) <= 0.5,
              f"tile shift median {np.median(s):.3f} px, 95th {np.percentile(s, 95):.3f}, max {s.max():.3f}; "
              f"Full against itself 95th {np.percentile(own, 95):.3f}, max {own.max():.3f}; "
              f"{len(s)} of {whole} tiles, {(1 - len(s) / whole) * 100:.0f} % of the frame unmeasured")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        T.register_addon()
        wf, wb = render_pair(scene_white(lens))
        T.save_png([wf, wb, np.clip(wb / np.maximum(blur(wf.mean(axis=2), 4)[:, :, None], 1e-6) * 0.5, 0, 1)],
                   os.path.join(OUT, f"{lens}_white.png"))
        rf, rb = radial(wf), radial(wb)
        m = rf > 0.05 * rf.max()
        ratio = rb[m] / rf[m]
        check(f"{lens} vignetting", np.all(np.abs(ratio - 1.0) <= 0.02),
              f"Baked / Full by radius: {' '.join(f'{x:.3f}' for x in ratio)}")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        T.register_addon()
        bf, bb = render_pair(scene_bokeh(lens))
        corr = float(np.corrcoef(bf.mean(axis=2).ravel(), bb.mean(axis=2).ravel())[0, 1])
        print(f"INFO {lens} bokeh: correlation Baked / Full {corr:.3f}; energy ratio {bb.sum() / max(bf.sum(), 1e-9):.3f}")
        scale = 1.0 / max(np.percentile(bf, 99.5), 1e-6)
        rows.append(np.concatenate([full, baked, wf, wb, np.clip(bf * scale, 0, 1), np.clip(bb * scale, 0, 1)], axis=1))
    T.save_png([np.concatenate(rows[::-1], axis=0)], os.path.join(OUT, "baked_vs_full.png"))
    W, H, SAMPLES = 960, 640, max(SAMPLES, 512)  # the shape needs Full free of noise
    lens = LENSES[-2 if len(LENSES) > 1 else 0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    T.register_addon()
    full, baked = render_pair(scene_spots(lens, 5))
    a, b = spot_stack(full), spot_stack(baked)
    same = (a & b).sum() / max((a | b).sum(), 1)
    mirrored = (a & b[:, ::-1]).sum() / max((a | b[:, ::-1]).sum(), 1)
    T.save_png([a[:, :, None].repeat(3, axis=2).astype(np.float64), b[:, :, None].repeat(3, axis=2).astype(np.float64)],
               os.path.join(OUT, "aperture_stack.png"), labels=["Full, 5 blades", "Baked, 5 blades"])
    T.save_png([np.clip(full, 0, 1), np.clip(baked, 0, 1)], os.path.join(OUT, "aperture.png"),
               labels=["Full, 5 blades", "Baked, 5 blades"])
    check(f"{lens} aperture", same >= 0.9 and same > mirrored + 0.05,
          f"stacked spots, overlap {same:.3f}, with Baked mirrored {mirrored:.3f}")
    print(f"=== Baked lens: {sum(results)} of {len(results)} checks pass ===")
    print("PASS" if all(results) else "FAIL")
