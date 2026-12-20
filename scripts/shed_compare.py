"""Milestone 11b done-when: the shed (blenser's the_shed.blend) in full, fog included, against
Cycles with the file's own render settings (its integrator, clamps, bounces, Light Tree
off; Mirage follows scene.cycles), at a fraction of its resolution: Cycles twice (seeds 1
and 2) and Mirage twice (seeds 0 and 1), no denoiser, fixed samples. Reported: mean ratio
per channel and the block error against the expected noise (both renderers' seed-to-seed
errors, as compare_with_cycles); G1's criterion (ratio within 1 %,
block error at most 1.25 times the expected noise plus 0.02 %). The file is never saved.

    blender -b <the_shed.blend> --python scripts/shed_compare.py -- [samples] [percent] [out_dir] [nofog]

nofog (diagnostic): the objects whose materials have a Volume output, and the world's
volume, left out of both renders; nolamps: the light objects left out (only=SUN or only=AREA: all
but that type); noworld: the world's
Background strengths set to 0; nothreshold: Light Threshold 0; noclamp: direct and indirect
clamping off; override: every surface a grey diffuse (the view layer's Material Override;
emitters go dark too); greyall: grey, the emitters too; grey[=a,b,...]: every material grey diffuse except the emitters (Emission
Sampling None), the volumes and the materials named, or with grey@k/n those in the k-th of
n slices of the other materials' sorted names (bisection); es=MODE:a,b: Emission Sampling of the
named materials set to MODE; mod=file.py: a script run on the scene first (diagnostics, combinable; the
Cycles settings both renderers follow).
"""

import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
PERCENT = int(argv[1]) if len(argv) > 1 else 25
OUT = os.path.abspath(argv[2] if len(argv) > 2 else os.path.join(T.ROOT, "build", "shed_compare"))
NOFOG = "nofog" in argv[3:]
NOLAMPS = any(a == "nolamps" or a.startswith("only=") for a in argv[3:])
ONLY_LAMP = next((a[5:] for a in argv[3:] if a.startswith("only=")), None)  # e.g. only=SUN: the other lights left out
NOWORLD = "noworld" in argv[3:]
NOTHRESHOLD = "nothreshold" in argv[3:]
NOCLAMP = "noclamp" in argv[3:]
OVERRIDE = "override" in argv[3:]
GREY = next((a for a in argv[3:] if a.startswith("grey")), None)
GREY_EMITTERS = GREY is not None and GREY.startswith("greyall")  # the emitters grey too
if GREY_EMITTERS:
    GREY = "grey" + GREY[7:]
# es=MODE:a,b: the named materials' Emission Sampling set to MODE (NONE, FRONT, BACK, FRONT_BACK)
ES = next((a[3:].split(":", 1) for a in argv[3:] if a.startswith("es=")), None)
# mod=file.py: a script run on the scene before rendering (diagnostic edits, e.g. a node graph)
MOD = next((a[4:] for a in argv[3:] if a.startswith("mod=")), None)
TAG = " ".join(a for a in argv[3:])


def _has_volume(nt):
    return nt is not None and any(n.type in ("OUTPUT_MATERIAL", "OUTPUT_WORLD") and "Volume" in n.inputs
                                  and n.inputs["Volume"].links for n in nt.nodes)


def remove_fog():
    """Hides the objects with a volume material from render (unlinking the Volume output
    would leave them as surfaces without a shader, black in Cycles) and unlinks the world's
    volume; returns the names."""
    names = []
    for obj in bpy.data.objects:
        if any(s.material is not None and _has_volume(s.material.node_tree) for s in obj.material_slots):
            obj.hide_render = True
            names.append(obj.name)
    world = bpy.context.scene.world
    if world is not None and _has_volume(world.node_tree):
        nt = world.node_tree
        for node in nt.nodes:
            if node.type == "OUTPUT_WORLD":
                for link in list(node.inputs["Volume"].links):
                    nt.links.remove(link)
        names.append("world")
    return names


def render(scene, path):
    t0 = time.perf_counter()
    img = T.render(scene, path)[0]
    return img, time.perf_counter() - t0


def cycles(scene, seed):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    c = scene.cycles
    c.device = "GPU"
    c.samples = SAMPLES
    c.seed = seed
    c.use_animated_seed = False
    c.use_adaptive_sampling = False
    c.use_denoising = False
    return render(scene, os.path.join(OUT, f"cycles_seed{seed}.exr"))


def mirage(scene, seed=0):
    scene["tlx_cycles_setup"] = True  # keep the file's integrator settings
    scene.render.engine = "MIRAGE"
    p = scene.mirage
    p.samples = SAMPLES
    p.seed = seed
    p.use_adaptive_sampling = False
    p.use_denoising = False
    return render(scene, os.path.join(OUT, f"mirage_seed{seed}.exr"))


if __name__ == "__main__":
    T.register_addon()
    scene = bpy.context.scene
    scene.render.resolution_percentage = PERCENT
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "IMAGE"  # the file renders multilayer EXR
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    if NOFOG:
        print(f"SHED nofog: left out {remove_fog()}", flush=True)
    if NOLAMPS:
        lamps = [o for o in bpy.data.objects if o.type == "LIGHT" and (not ONLY_LAMP or o.data.type != ONLY_LAMP)]
        for o in lamps:
            o.hide_render = True
        print(f"SHED nolamps: {len(lamps)} lights left out", flush=True)
    if NOWORLD and scene.world is not None and scene.world.node_tree is not None:
        # The output's Surface unlinked: also covers Background nodes inside groups.
        n = 0
        for node in scene.world.node_tree.nodes:
            if node.type == "OUTPUT_WORLD":
                for link in list(node.inputs["Surface"].links):
                    scene.world.node_tree.links.remove(link)
                    n += 1
        print(f"SHED noworld: {n} world output links removed", flush=True)
    if NOTHRESHOLD:
        scene.cycles.light_sampling_threshold = 0.0
    if NOCLAMP:
        scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0.0
    if GREY is not None:
        keep = set(GREY.partition("=")[2].split(",")) - {""}
        if GREY.startswith("grey@"):
            k, n_slices = (int(x) for x in GREY[5:].split("/"))
            names = sorted({s.material.name for o in bpy.data.objects for s in o.material_slots
                            if s.material is not None and not _has_volume(s.material.node_tree)
                            and getattr(s.material.cycles, "emission_sampling", "AUTO") != "NONE"})
            size = -(-len(names) // n_slices)
            keep = set(names[k * size:(k + 1) * size])
        grey = T.diffuse_material("grey", (0.5, 0.5, 0.5))
        n = 0
        for obj in bpy.data.objects:
            for slot in obj.material_slots:
                m = slot.material
                if (m is None or m.name in keep or _has_volume(m.node_tree)
                        or (not GREY_EMITTERS and getattr(m.cycles, "emission_sampling", "AUTO") == "NONE")):
                    continue
                slot.link = "OBJECT"
                slot.material = grey
                n += 1
        print(f"SHED grey: {n} slots grey, kept {len(keep)}: {sorted(keep)[:3]} .. {sorted(keep)[-2:]}", flush=True)
    if ES is not None:
        named = set(ES[1].split(","))
        for m in bpy.data.materials:
            if m.name in named:
                m.cycles.emission_sampling = ES[0]
        print(f"SHED es: {ES[0]} on {sorted(named)}", flush=True)
    if MOD is not None:
        with open(MOD, encoding="utf-8") as f:
            exec(compile(f.read(), MOD, "exec"), {"bpy": bpy, "scene": scene})
        print(f"SHED mod: {MOD}", flush=True)
    if OVERRIDE:
        bpy.context.view_layer.material_override = T.diffuse_material("grey", (0.5, 0.5, 0.5))
    c1, tc = cycles(scene, 1)
    c2, _ = cycles(scene, 2)
    mirage(scene, 1)  # the first Mirage render loads the kernels: not timed
    m2, tm = mirage(scene, 1)
    m, _ = mirage(scene, 0)
    ratio = T.mean_ratio(m, c1)
    err = T.block_error(m, c1)
    floor_c, floor_m = T.block_error(c2, c1), T.block_error(m2, m)
    expected = float(np.sqrt((floor_c ** 2 + floor_m ** 2) / 2))  # as compare_with_cycles
    ok = bool(np.all(np.abs(ratio - 1.0) < 0.01) and err <= 1.25 * expected + 0.0002)
    T.save_png([c1, m, np.abs(m - c1) * 10.0], os.path.join(OUT, "shed_compare.png"),
               labels=[None, None, "|Mirage - Cycles| x 10"])
    print(f"SHED [{TAG}] ratio {' '.join(f'{r:.4f}' for r in ratio)} | block error {err * 100:.3f} %, "
          f"expected {expected * 100:.3f} % (seed-to-seed Cycles {floor_c * 100:.3f} %, Mirage {floor_m * 100:.3f} %) | "
          f"Cycles {tc:.1f} s, Mirage {tm:.1f} s (wall, warm) | "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
