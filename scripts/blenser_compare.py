"""Milestone 8.2, correctness: blenser lenses rendered by Cycles (OSL on) and Mirage in the
milestone 7 scene, each with two seeds, judged by the milestone 7 criterion: the
Mirage-Cycles difference must be no larger than Cycles' own seed-to-seed difference
(times a margin), over the whole frame and in a blurred version that hides the noise.

    blender -b --factory-startup --python scripts/blenser_compare.py -- out_dir [--samples n]
        [--res WxH] [--set id:param=value,...] [lens_id[:param=value,...] ...]

Without lens ids it runs the 30-lens sample in SAMPLE below. Writes per lens a PNG strip
(Cycles, Mirage, difference x10), compare.json and summary.txt."""

import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
import blenser_sweep as S  # noqa: E402  (scene and Apply Lens)

args = T.script_args()
positional = [a for i, a in enumerate(args)
              if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--samples", "--res"))]
OUT = os.path.abspath(positional[0] if positional else os.path.join(T.ROOT, "build", "blenser_compare"))
SAMPLES, RES = 256, (320, 200)
for i, a in enumerate(args):
    if a == "--samples":
        SAMPLES = int(args[i + 1])
    if a == "--res":
        RES = tuple(int(x) for x in args[i + 1].split("x"))

# 30 lenses: primes and zooms across formats, fisheye, anamorphic both ways, f/0.95, effects.
SAMPLE = [
    # primes across formats and types
    "7artisans_25_f095_cn216526482", "zhongyi_speedmaster_50_f095_m_cn111965793",
    "farrand_super_farron_76_f087_us2846923", "canon_50_f095_mukai_jp3910178",
    "agfa_solagon_50_f2_us2745315_ex1", "angenieux_us2649021_f115", "canon_ef_100_f28l_macro_is_us7864451",
    "canon_soft_focus_34_f145_us10551599_ex1", "apple_iphone_main_6element_f168",
    "canon_ts_e_135_f4l_macro_jp2018132674_ex1", "canon_powershot_g1x_15_60_us20130176385",
    "angenieux_retrofocus_28_f35_r11_gb720808",
    # zooms
    "angenieux_zoom_21_80_f25", "canon_ef_100_400_l_is_jp2000047107",
    # fisheye
    "laowa_8_15_f28_ff_zoom_fisheye_cn119805722", "canon_ef_15_f28_fisheye_jps6317421",
    "canon_ef_8_15_f4l_fisheye_us20120013996", "kinoptik_super_tegea_1_9_f19",
    # anamorphic, de-squeezed and as on the sensor
    "atlas_15x_42_us20240053589_t2", "atlas_15x_42_us20240053589_t2:desqueeze=0",
    "cooke_anamorphic_i_40_us10078201", "cooke_anamorphic_i_40_us10078201:desqueeze=0",
    "canon_rear_anamorphic_zoom_25_125_us3990785",
    # effects
    "agfa_solagon_50_f2_us2745315_ex1:f_number=4.0,blades=6,blade_roundness=0.2,starburst=0.3",
    "agfa_solagon_50_f2_us2745315_ex1:ghosts=5.0",
    "agfa_solagon_50_f2_us2745315_ex1:glare=0.05",
    "agfa_solagon_50_f2_us2745315_ex1:onion=0.5,onion_surface=-2",
    "agfa_solagon_50_f2_us2745315_ex1:dust=0.3,smudge=0.5,scratches=0.5",
    "agfa_solagon_50_f2_us2745315_ex1:dispersion=0",
    # dark in the sweep
    "nikon_ultra_micro_nikkor_29_5_f12_gb1050055",
]


def parse(spec):
    lens, _, rest = spec.partition(":")
    params = {}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        if v == "@dirt":
            params[k] = dirt_map()
        else:
            params[k] = float(v) if "." in v else int(v)
    return lens, params


def dirt_map(size=256):
    """A test dirt image for the dirt_map parameter: R grease smears, G scratch lines,
    B dust specks, written once as an 8-bit PNG in the output directory."""
    path = os.path.join(OUT, "dirt_map.png")
    if not os.path.exists(path):
        rng = np.random.default_rng(7)
        y, x = np.mgrid[0:size, 0:size] / size
        img = np.zeros((size, size, 4), dtype=np.float32)
        for cx, cy, r in rng.random((6, 3)):
            img[:, :, 0] += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (0.01 + 0.02 * r))
        for a, c in rng.random((5, 2)):
            img[:, :, 1] += np.abs(np.cos(a * 3) * (x - 0.5) + np.sin(a * 3) * (y - 0.5) - (c - 0.5) * 0.6) < 0.004
        img[:, :, 2] = rng.random((size, size)) > 0.995
        img[:, :, 3] = 1.0
        image = bpy.data.images.new("dirt_map", size, size)
        image.pixels.foreach_set(np.clip(img, 0, 1).ravel())
        image.filepath_raw = path
        image.file_format = "PNG"
        image.save()
        bpy.data.images.remove(image)
    return path


def render(scene, engine, seed, path):
    # The milestone 7 settings: no clamping, no glossy blur, box filter, 12 bounces of
    # every kind in Cycles (on OptiX, which runs OSL cameras), the same bounces in Mirage.
    if engine == "CYCLES":
        T.setup_cycles(scene, SAMPLES, seed=seed)
    else:
        T.setup_mirage(scene, SAMPLES, seed=seed)
    scene.render.filepath = path
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    seconds = time.perf_counter() - t0
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    return px, seconds


def blur(img, r=4):
    k = 2 * r + 1
    out = img.copy()
    for axis in (0, 1):
        pad = [(r, r) if a == axis else (0, 0) for a in range(3)]
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
        out = (np.take(c, range(k, c.shape[axis]), axis=axis) - np.take(c, range(0, c.shape[axis] - k), axis=axis)) / k
    return out


def main():
    T.register_addon()
    with open(os.path.join(S.BLENSER, "catalogue.json"), encoding="utf-8") as f:
        by_id = {e["id"]: e for e in json.load(f)}
    specs = [p for p in positional[1:]] or SAMPLE
    os.makedirs(OUT, exist_ok=True)
    results, lines = [], []
    for spec in specs:
        lens, params = parse(spec)
        e = by_id[lens]
        scene = S.build_scene(RES)
        cam = scene.camera.data
        S.apply_lens(cam, e)
        for k, v in params.items():
            cam.cycles_custom[k] = v
        name = lens + "".join(f"_{k}{'map' if isinstance(v, str) else v}" for k, v in params.items())
        imgs, times = {}, {}
        for engine in ("CYCLES", "MIRAGE"):
            for seed in (1, 2):
                imgs[engine, seed], times[engine, seed] = render(
                    scene, engine, seed, os.path.join(OUT, "exr", f"{name}_{engine.lower()}_{seed}.exr"))
        c1, c2, m1, m2 = imgs["CYCLES", 1], imgs["CYCLES", 2], imgs["MIRAGE", 1], imgs["MIRAGE", 2]
        cyc, mir = (c1 + c2) / 2, (m1 + m2) / 2
        noise = float(np.abs(c1 - c2).mean()) / 2   # difference of two 2-seed means ~ half a seed difference
        diff = float(np.abs(cyc - mir).mean())
        bnoise = float(np.abs(blur(c1) - blur(c2)).mean()) / 2
        bdiff = float(np.abs(blur(cyc) - blur(mir)).mean())
        mean_c, mean_m = float(cyc.mean()), float(mir.mean())
        ok = diff <= 1.5 * noise * 2 ** 0.5 + 1e-4 and bdiff <= 2.0 * bnoise * 2 ** 0.5 + 0.002
        row = dict(id=lens, params=params, mean_cycles=mean_c, mean_mirage=mean_m, diff=diff, noise=noise,
                   blur_diff=bdiff, blur_noise=bnoise, cycles_s=times["CYCLES", 2], mirage_s=times["MIRAGE", 2],
                   ok=bool(ok))
        results.append(row)
        line = (f"{name[:60]:60s} mean C {mean_c:.4f} M {mean_m:.4f} | diff {diff:.4f} vs noise {noise:.4f} | "
                f"blurred {bdiff:.4f} vs {bnoise:.4f} | Cycles {row['cycles_s']:.1f} s Mirage {row['mirage_s']:.2f} s "
                f"| {'PASS' if ok else 'FAIL'}")
        print("COMPARE", line, flush=True)
        lines.append(line)
        strip = np.concatenate([cyc, mir, np.abs(cyc - mir) * 10], axis=1)
        T.save_png([strip], os.path.join(OUT, name + ".png"))
        with open(os.path.join(OUT, "compare.json"), "w") as f:
            json.dump(results, f, indent=1)
    passed = sum(r["ok"] for r in results)
    lines.append(f"overall {passed}/{len(results)} pass")
    print("COMPARE", lines[-1])
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


main()
