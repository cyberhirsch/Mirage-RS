"""Milestone 8.2, compile sweep: every blenser lens shader is compiled for Mirage (Blender's
oslc, then tlx_osl_camera to OptiX PTX) and rendered once, small, in the milestone 7 scene.

    blender -b --factory-startup --python scripts/blenser_sweep.py -- out_dir [--shard k/n] [--limit n]

Each process writes sweep_<k>.jsonl in out_dir, one line per lens: compile seconds, PTX
size, render seconds, image mean, and the error if any. Lenses already in that file are
skipped, so an interrupted sweep resumes. Run several shards side by side to use more
cores; scripts/blenser_sweep_report.py merges them."""

import json
import os
import sys
import time
import traceback

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

BLENSER = r"G:\Code\Blender\blenser\dist\stage\blenser"
SENSOR_W = {"full-frame": 36.0, "medium": 36.0, "aps-c": 23.5, "s35": 24.9, "mft": 17.3}

args = T.script_args()
positional = [a for i, a in enumerate(args)
              if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--shard", "--limit"))]
OUT = os.path.abspath(positional[0] if positional else os.path.join(T.ROOT, "build", "blenser_sweep"))
shard, shards, limit = 0, 1, None
for i, a in enumerate(args):
    if a == "--shard":
        shard, shards = (int(x) for x in args[i + 1].split("/"))
    if a == "--limit":
        limit = int(args[i + 1])


def sensor_width(e):
    """blenser's suggested sensor width (library.sensor_width)."""
    if e["format"] == "phone":
        return round(0.8 * e["image_circle"], 2)
    w = SENSOR_W.get(e["format"], 36.0)
    if e["squeeze"] > 1.0:
        w = 24.9 * e["squeeze"]
    return w


def build_scene(res=(96, 64), fresh=True):
    """The milestone 7 scene: sky, floor, four coloured balls and a metal cube. fresh=False
    rebuilds it in the current scene instead of a factory reset (Blender windows keep their
    screen)."""
    if fresh:
        scene = T.empty_scene(*res)
    else:
        scene = bpy.context.scene
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        scene.render.resolution_x, scene.render.resolution_y = res
        scene.render.resolution_percentage = 100
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.6)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=40)
    colours = ((0.8, 0.2, 0.1), (0.1, 0.6, 0.2), (0.2, 0.3, 0.8), (0.8, 0.7, 0.1))
    for i, c in enumerate(colours):
        T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material(f"ball{i}", c), smooth=True,
                     radius=0.6, location=(-2.4 + 1.6 * i, 1.5 * i - 1.0, 0.6))
    metal, _ = T.principled_material("metal", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.15)
    T.add_object(bpy.ops.mesh.primitive_cube_add, metal, size=1.0, location=(0.8, -2.5, 0.5))
    cam = T.add_camera(scene, (0, -7.0, 1.4), (1.45, 0, 0.0), lens=35)
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = 7.0
    cam.data.clip_start = 0.001
    scene.cycles.shading_system = True
    return scene


def apply_lens(cam, e):
    """What blenser's Apply Lens does, with the shader file referenced externally."""
    import cycles.osl
    cam.type = "CUSTOM"
    cam.custom_mode = "EXTERNAL"
    cam.custom_filepath = os.path.join(BLENSER, "lenses", e["id"] + ".osl")
    cycles.osl.update_custom_camera_shader(cam, lambda kind, msg: None)
    p = cam.cycles_custom
    p["f_number"] = float(max(cam.dof.aperture_fstop, e["f_number"]))
    cam.dof.aperture_fstop = p["f_number"]
    if "desqueeze" in p:
        p["desqueeze"] = 1
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = sensor_width(e)


def main():
    T.register_addon()
    from mirage import osl_camera
    with open(os.path.join(BLENSER, "catalogue.json"), encoding="utf-8") as f:
        catalogue = json.load(f)
    mine = [e for i, e in enumerate(catalogue) if i % shards == shard][:limit]
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, f"sweep_{shard}.jsonl")
    done = set()
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    scene = build_scene()
    scene.render.engine = "MIRAGE"
    scene.mirage.samples = 4
    scene.mirage.use_denoising = False
    cam = scene.camera.data
    for n, e in enumerate(mine):
        if e["id"] in done:
            continue
        row = {"id": e["id"], "format": e["format"], "squeeze": e["squeeze"], "f_number": e["f_number"],
               "efl": e["efl"]}
        try:
            apply_lens(cam, e)
            t0 = time.perf_counter()
            ptx = osl_camera.compile_camera(cam)[0]
            row["compile_s"] = round(time.perf_counter() - t0, 3)
            row["ptx_bytes"] = len(ptx)
            path = os.path.join(OUT, "frames", e["id"] + ".png")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            scene.render.filepath = path
            scene.render.image_settings.file_format = "PNG"
            t0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            row["render_s"] = round(time.perf_counter() - t0, 3)
            img = bpy.data.images.load(path)
            px = np.array(img.pixels[:], dtype=np.float32)
            bpy.data.images.remove(img)
            row["mean"] = round(float(px.reshape(-1, 4)[:, :3].mean()), 4)
            row["ok"] = bool(np.isfinite(px).all() and row["mean"] > 0.002)
            if not row["ok"]:
                row["error"] = "black or non-finite image"
        except Exception as ex:  # noqa: BLE001  (every failure is recorded with its cause)
            row["ok"] = False
            row["error"] = f"{type(ex).__name__}: {ex}".strip()[:2000]
            traceback.print_exc()
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"SWEEP {shard}/{shards} {n + 1}/{len(mine)} {e['id']} "
              f"{'ok' if row['ok'] else 'FAIL ' + row.get('error', '')[:120]} "
              f"compile {row.get('compile_s', '-')} s render {row.get('render_s', '-')} s", flush=True)


if __name__ == "__main__":
    main()
