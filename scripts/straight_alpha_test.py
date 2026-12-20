"""Straight-alpha image files against Cycles: 16-bit and 8-bit RGBA PNGs (sRGB, Alpha
Straight, colour ramps with alpha below 1) as Emission colour on a plane, the node's Alpha
output unused (Cycles: premultiplied colour) and used (divided), as the shed's leaf alpha
texture is read (tlx_testing.compare_with_cycles, two-seed criterion); and sharp black and
white steps magnified under Linear interpolation, which tell whether stored or decoded values
are filtered (Cycles: stored, for 8-bit and 16-bit files alike), also as a UDIM image.

    blender -b --factory-startup --python scripts/straight_alpha_test.py -- [samples]
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 16
OUT = os.path.join(T.ROOT, "build", "straight_alpha")


def write_steps(path, depth):
    """Sharp black / white steps (8 x 8 texels, alpha 1) for the filtering cases."""
    import OpenImageIO as oiio
    px = np.zeros((8, 8, 4), np.float32)
    px[:, ::2, :3] = 1.0
    px[..., 3] = 1.0
    fmt = oiio.UINT16 if depth == 16 else oiio.UINT8
    spec = oiio.ImageSpec(8, 8, 4, fmt)
    spec.attribute("oiio:UnassociatedAlpha", 1)
    out = oiio.ImageOutput.create(path)
    out.open(path, spec)
    scale = 65535.0 if depth == 16 else 255.0
    out.write_image(np.round(px * scale).astype(np.uint16 if depth == 16 else np.uint8))
    out.close()


def write_png(path, depth):
    """Stored (sRGB-encoded, straight) values written as they are: colour ramps, alpha 0.94
    in the top half and 0.5 in the bottom half."""
    import OpenImageIO as oiio
    w = h = 64
    x = np.linspace(0.0, 1.0, w)
    y = np.linspace(0.0, 1.0, h)
    px = np.zeros((h, w, 4), np.float32)
    px[..., 0] = x[None, :]
    px[..., 1] = 0.5
    px[..., 2] = y[:, None]
    px[..., 3] = 0.94
    px[h // 2:, :, 3] = 0.5
    fmt = oiio.UINT16 if depth == 16 else oiio.UINT8
    spec = oiio.ImageSpec(w, h, 4, fmt)
    spec.attribute("oiio:UnassociatedAlpha", 1)
    spec.attribute("oiio:ColorSpace", "sRGB")
    out = oiio.ImageOutput.create(path)
    out.open(path, spec)
    scale = 65535.0 if depth == 16 else 255.0
    out.write_image(np.round(px * scale).astype(np.uint16 if depth == 16 else np.uint8))
    out.close()


def build(depth, use_alpha, steps=False, udim=False):
    def make():
        scene = T.empty_scene(160, 160)
        T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
        os.makedirs(OUT, exist_ok=True)
        if udim:  # two tiles, 1001 and 1002; the plane's UVs show 1001
            for n in (1001, 1002):
                write_steps(os.path.join(OUT, f"udim{depth}.{n}.png"), depth)
            image = bpy.data.images.load(os.path.join(OUT, f"udim{depth}.1001.png"))
            image.source = "TILED"
            image.tiles.new(1002)
        else:
            path = os.path.join(OUT, f"{'steps' if steps else 'ramp'}{depth}.png")
            (write_steps if steps else write_png)(path, depth)
            image = bpy.data.images.load(path)
        image.colorspace_settings.name = "sRGB"
        image.alpha_mode = "STRAIGHT"
        mat = bpy.data.materials.new("tex")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.interpolation = "Linear" if steps else "Closest"
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
        if use_alpha:
            nt.links.new(tex.outputs["Alpha"], em.inputs["Strength"])
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=2.0)
        T.add_camera(scene, (0, 0, 3), (0, 0, 0), ortho_scale=2.0)
        return scene
    return make


if __name__ == "__main__":
    T.register_addon()
    ok_all = True
    for depth, udim in ((16, False), (8, False), (16, True)):
        name = f"{'udim' if udim else 'steps'}{depth}_linear"
        m = T.compare_with_cycles(name, build(depth, False, steps=True, udim=udim), OUT, SAMPLES, bounces=0)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
        ok_all = ok_all and ok
        print(f"ALPHA {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    for depth in (16, 8):
        for use_alpha in (False, True):
            name = f"png{depth}_{'alpha_used' if use_alpha else 'alpha_unused'}"
            m = T.compare_with_cycles(name, build(depth, use_alpha), OUT, SAMPLES, bounces=0)
            ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
            ok_all = ok_all and ok
            print(f"ALPHA {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
                  f"expected {m['expected'] * 100:.3f} % | {'PASS' if ok else 'FAIL'}", flush=True)
    print("PASS" if ok_all else "FAIL")
