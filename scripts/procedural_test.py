"""Milestone 11a: procedural textures against Cycles, with the two-seed criterion of
tlx_testing.compare_with_cycles. A 4 x 4 grid of emissive tiles seen from above, each
showing one texture on object coordinates:

Checker, Brick (offset and squashed rows), Magic (depth 4), Wave bands (sine, distorted),
Wave rings (saw), White Noise colour on snapped cells, Voronoi F1 distance, Voronoi F1
colour (Manhattan), Voronoi F2 position (2D), Voronoi Smooth F1 distance, Voronoi
distance to edge, Wave diagonal bands (triangle) with Magic colour, fractal Voronoi
(normalized F1, distance to edge), N-Sphere Radius, Chebychev F2 colour.

    blender -b --factory-startup --python scripts/procedural_test.py -- [samples] [out_dir]
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402
from nodes_test import new_material  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "procedural"))


def tile(name, make):
    """An emissive material whose colour is make(nt, object_coordinates)."""
    mat, nt, out = new_material(name)
    coord = nt.nodes.new("ShaderNodeTexCoord")
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(make(nt, coord.outputs["Object"]), e.inputs["Color"])
    nt.links.new(e.outputs[0], out.inputs["Surface"])
    return mat


def tex(nt, kind, vec, **settings):
    t = nt.nodes.new(kind)
    for key, value in settings.items():
        if key in t.inputs:
            t.inputs[key].default_value = value
        else:
            setattr(t, key, value)
    nt.links.new(vec, t.inputs["Vector"])
    return t


def checker(nt, v):
    return tex(nt, "ShaderNodeTexChecker", v, Scale=3.0, Color1=(0.9, 0.6, 0.1, 1), Color2=(0.1, 0.2, 0.7, 1)).outputs["Color"]


def brick(nt, v):
    return tex(nt, "ShaderNodeTexBrick", v, Scale=2.0, offset=0.4, offset_frequency=3, squash=0.6,
               squash_frequency=2, Bias=0.2, **{"Mortar Size": 0.03, "Mortar Smooth": 0.3}).outputs["Color"]


def magic(nt, v):
    return tex(nt, "ShaderNodeTexMagic", v, Scale=2.0, Distortion=1.5, turbulence_depth=4).outputs["Color"]


def wave_bands(nt, v):
    return tex(nt, "ShaderNodeTexWave", v, Scale=2.0, Distortion=4.0, Detail=2.5, bands_direction="Y").outputs["Color"]


def wave_rings(nt, v):
    return tex(nt, "ShaderNodeTexWave", v, Scale=1.5, wave_type="RINGS", rings_direction="SPHERICAL",
               wave_profile="SAW", **{"Phase Offset": 1.0}).outputs["Fac"]


def white_noise(nt, v):
    s = nt.nodes.new("ShaderNodeVectorMath")
    s.operation = "SCALE"
    s.inputs["Scale"].default_value = 6.0
    nt.links.new(v, s.inputs[0])
    f = nt.nodes.new("ShaderNodeVectorMath")
    f.operation = "FLOOR"
    nt.links.new(s.outputs[0], f.inputs[0])
    return tex(nt, "ShaderNodeTexWhiteNoise", f.outputs[0]).outputs["Color"]


def voronoi_f1(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=4.0).outputs["Distance"]


def voronoi_colour(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=3.0, distance="MANHATTAN", Randomness=0.8).outputs["Color"]


def voronoi_f2_position(nt, v):
    pos = tex(nt, "ShaderNodeTexVoronoi", v, Scale=3.0, voronoi_dimensions="2D", feature="F2").outputs["Position"]
    m = nt.nodes.new("ShaderNodeVectorMath")  # into positive colours: Mirage clamps negative emission
    m.operation = "MULTIPLY_ADD"
    m.inputs[1].default_value = (0.7, 0.7, 0.7)
    m.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(pos, m.inputs[0])
    return m.outputs[0]


def voronoi_smooth(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=4.0, feature="SMOOTH_F1", Smoothness=0.6).outputs["Distance"]


def voronoi_edge(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=4.0, feature="DISTANCE_TO_EDGE").outputs["Distance"]


def voronoi_fractal(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=2.0, Detail=2.5, Roughness=0.6, normalize=True).outputs["Distance"]


def voronoi_radius(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=4.0, feature="N_SPHERE_RADIUS").outputs["Radius"]


def voronoi_edge_fractal(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=3.0, feature="DISTANCE_TO_EDGE", Detail=1.5,
               normalize=True).outputs["Distance"]


def voronoi_chebychev_f2(nt, v):
    return tex(nt, "ShaderNodeTexVoronoi", v, Scale=3.0, distance="CHEBYCHEV", feature="F2",
               Detail=1.0).outputs["Color"]


def wave_diagonal(nt, v):
    w = tex(nt, "ShaderNodeTexWave", v, Scale=1.0, bands_direction="DIAGONAL", wave_profile="TRI")
    m = tex(nt, "ShaderNodeTexMagic", v, Scale=1.0, Distortion=2.0, turbulence_depth=2)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(w.outputs["Color"], mix.inputs[6])
    nt.links.new(m.outputs["Color"], mix.inputs[7])
    return mix.outputs[2]


TILES = [checker, brick, magic, wave_bands, wave_rings, white_noise, voronoi_f1, voronoi_colour,
         voronoi_f2_position, voronoi_smooth, voronoi_edge, wave_diagonal, voronoi_fractal, voronoi_radius,
         voronoi_edge_fractal, voronoi_chebychev_f2]


def build():
    scene = T.empty_scene(320)
    T.set_world(scene, (0.0, 0.0, 0.0), 0.0)
    for i, make in enumerate(TILES):
        x, y = i % 4, i // 4
        bpy.ops.mesh.primitive_plane_add(size=0.95, location=(x - 1.5, 1.5 - y, 0.0))
        bpy.context.active_object.data.materials.append(tile(make.__name__, make))
    T.add_camera(scene, (0, 0, 5), (0, 0, 0), ortho_scale=4.1)
    return scene


def load(path):
    img = bpy.data.images.load(path, check_existing=False)
    px = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)[..., :3]
    bpy.data.images.remove(img)
    return px


def tile_errors(folder):
    """Mean |Mirage - Cycles| / mean Cycles per tile, and the same between Cycles' two seeds."""
    cyc, cyc2, tlx = (load(os.path.join(folder, f)) for f in ("cycles_seed1.exr", "cycles_seed2.exr", "mirage.exr"))
    h, w = cyc.shape[:2]
    rows = []
    for i, make in enumerate(TILES):
        x, y = i % 4, i // 4
        cx, cy = w / 2 + (x - 1.5) * w / 4.1, h / 2 + (1.5 - y) * w / 4.1  # rows bottom-up
        r = int(0.4 * w / 4.1)
        sl = (slice(int(cy) - r, int(cy) + r), slice(int(cx) - r, int(cx) + r))
        ref = max(float(cyc[sl].mean()), 1e-6)
        rows.append((make.__name__, float(np.abs(tlx[sl] - cyc[sl]).mean()) / ref,
                     float(np.abs(cyc2[sl] - cyc[sl]).mean()) / ref))
    return rows


if __name__ == "__main__":
    m = T.compare_with_cycles("procedural", build, OUT, SAMPLES, bounces=0)
    ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.01) and m["error"] <= 1.3 * m["expected"] + 0.002)
    print("=== Procedural textures: Mirage vs Cycles ===")
    print(f"mean ratio Mirage/Cycles (R, G, B): {' '.join(f'{r:.4f}' for r in m['ratio'])}")
    print(f"block error: {m['error'] * 100:.3f} %, expected {m['expected'] * 100:.3f} %")
    for name, err, floor in tile_errors(os.path.join(OUT, "procedural")):
        print(f"  {name:22s} error {err * 100:7.3f} %, Cycles seed-to-seed {floor * 100:.3f} %")
    print(f"images: {os.path.join(OUT, 'procedural')}")
    print("PASS" if ok else "FAIL")
