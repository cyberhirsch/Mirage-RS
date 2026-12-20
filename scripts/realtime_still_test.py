"""Milestone 8.1: does a still Mirage RT view keep refining? Headless.

    blender -b --factory-startup --python scripts/realtime_still_test.py -- out_dir [--seconds 60]
        [--size 960x540] [--label name] [--rs] [--no-still] [--rt key=value,...] [--ref-samples 32768] [--orbit]

A still camera on a scene with glossy metal and glass and plenty of silhouettes, rendered
with Session.render_frame at the viewport's defaults (Upscale 2x, ReSTIR, radiance cache,
4 bounces, history 32) for --seconds. At checkpoints the shown frame's error
against a 32,768-sample reference (same bounces) is measured (relative MSE) on three masks:
    glossy  interior pixels of the glossy objects
    edge    pixels on a silhouette (an object boundary passes through the pixel)
    all     every pixel
--rs adds the RS viewport for comparison: progressive samples, no denoiser, same time.
Writes <label>.json and a strip of frames at 1, 10 and 60 s next to the reference."""

import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath([a for a in args if not a.startswith("--")][0] if args else os.path.join(T.ROOT, "build", "still"))
OPTS = dict(zip(args, args[1:]))
SECONDS = float(OPTS.get("--seconds", 60))
W, H = (int(v) for v in OPTS.get("--size", "960x540").split("x"))
LABEL = OPTS.get("--label", "rt")
# A 4,096-sample reference's own noise (about 0.2 % glossy) is reached within 40 s.
REF_SAMPLES = int(OPTS.get("--ref-samples", 32768))
BOUNCES = 4
CHECKPOINTS = [0.5, 1, 2, 5, 10, 20, 40, 60, 120]
os.makedirs(OUT, exist_ok=True)

T.register_addon()
from mirage import core, export  # noqa: E402

GLOSSY = ("chrome", "brushed", "glass", "gold")


def build():
    scene = T.empty_scene(W, H)
    T.set_world_environment(scene, T.synthetic_sky(sun_radiance=300.0), 0.8, rotation=(0.0, 0.0, 0.9))
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.45, 0.45, 0.45)), size=30)
    mats = {
        "chrome": T.principled_material("chrome", base_color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.05)[0],
        "brushed": T.principled_material("brushed", base_color=(0.85, 0.85, 0.88), metallic=1.0, roughness=0.25)[0],
        "gold": T.principled_material("gold", base_color=(1.0, 0.766, 0.336), metallic=1.0, roughness=0.15)[0],
        "glass": T.principled_material("glass", base_color=(1, 1, 1), transmission_weight=1.0, roughness=0.0)[0],
        "red": T.principled_material("red", base_color=(0.8, 0.12, 0.1), roughness=0.5)[0],
        "white": T.diffuse_material("white", (0.8, 0.8, 0.8)),
    }
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mats["chrome"], smooth=True, segments=96, ring_count=48,
                 radius=0.7, location=(-1.6, 0.4, 0.7)).name = "chrome"
    T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, mats["glass"], smooth=True, segments=96, ring_count=48,
                 radius=0.6, location=(0.1, -0.6, 0.6)).name = "glass"
    T.add_object(bpy.ops.mesh.primitive_cube_add, mats["brushed"], size=1.0, location=(1.7, 0.6, 0.5),
                 rotation=(0, 0, 0.5)).name = "brushed"
    T.add_object(bpy.ops.mesh.primitive_torus_add, mats["gold"], major_radius=0.45, minor_radius=0.15,
                 location=(0.9, -1.6, 0.15)).name = "gold"
    # Thin geometry: many silhouettes.
    for i in range(9):
        post = T.add_object(bpy.ops.mesh.primitive_cylinder_add, mats["white" if i % 2 else "red"], vertices=24,
                            radius=0.04, depth=1.6, location=(-3.0 + 0.75 * i, 2.2, 0.8))
        post.name = f"post{i}"
    cam = T.add_camera(scene, (0.3, -7.0, 2.2), (0, 0, 0), lens=35)
    cam.rotation_euler = (Vector((0.0, 0.4, 0.6)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    return scene


def session_for(scene, seed=0):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    session = core.Session()
    _, _, world = export.export_scene(session, depsgraph)
    session.set_settings(world_color=world, max_bounces=BOUNCES, seed=seed)
    return session


def rgb(img):
    return img.reshape(H, W, 4)[:, :, :3].astype(np.float64)


def masks(scene):
    """Object ids rendered flat (each object emits its own colour, no lights): glossy
    interiors, and edge pixels where more than one object covers the pixel."""
    keep = {o.name: [s.material for s in o.material_slots] for o in scene.objects if o.type == "MESH"}
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    hidden = []
    for o in scene.objects:
        if o.type == "LIGHT":
            o.hide_render = True
            hidden.append(o)
    rng = np.random.default_rng(1)
    colours = {}
    for name in keep:
        c = tuple(rng.uniform(0.2, 1.0, 3)) if name not in GLOSSY else (1.0, 0.0, 1.0)
        colours[name] = c
        mat = T.emission_material(f"id_{name}", c, 1.0)
        obj = scene.objects[name]
        for s in obj.material_slots:
            s.material = mat
    session = session_for(scene)
    ids = rgb(session.render_samples(W, H, 0, 256))
    session.close()
    # Restore the scene.
    for name, mats in keep.items():
        for s, m in zip(scene.objects[name].material_slots, mats):
            s.material = m
    for o in hidden:
        o.hide_render = False
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    glossy_pure = (np.abs(ids - np.array([1.0, 0.0, 1.0])).max(axis=2) < 0.01)
    # Edge: the pixel is a blend, or a neighbour differs.
    pad = np.pad(ids, ((1, 1), (1, 1), (0, 0)), mode="edge")
    diff = np.zeros((H, W))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            diff = np.maximum(diff, np.abs(pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] - ids).max(axis=2))
    edge = diff > 0.05
    glossy = glossy_pure & ~edge
    return dict(glossy=glossy, edge=edge, all=np.ones((H, W), bool))


def errors(img, ref, m):
    """Relative MSE per mask, as the benchmark: mean of (x - ref)^2 / (ref^2 + 0.01)."""
    rel = ((img - ref) ** 2 / (ref ** 2 + 0.01)).mean(axis=2)
    return {k: float(rel[mask].mean()) for k, mask in m.items()}


def run_rt(session, ref, m, seconds, **kw):
    curve, shots = [], {}
    t0 = time.perf_counter()
    f = 0
    next_cp = 0
    while True:
        img = session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, max_bounces=BOUNCES, **kw))
        now = time.perf_counter() - t0
        f += 1
        if next_cp < len(CHECKPOINTS) and now >= CHECKPOINTS[next_cp]:
            cur = rgb(img)
            e = errors(cur, ref, m)
            curve.append(dict(t=now, frames=f, **e))
            print(f"STILL {LABEL:10s} t {now:6.1f} s frame {f:5d} | glossy {e['glossy'] * 100:7.3f} % edge "
                  f"{e['edge'] * 100:7.3f} % all {e['all'] * 100:7.3f} %", flush=True)
            if CHECKPOINTS[next_cp] in (1, 10, 60):
                shots[CHECKPOINTS[next_cp]] = cur
            next_cp += 1
        if now >= seconds:
            break
    return curve, shots, f / (time.perf_counter() - t0)


def run_rs(session, ref, m, seconds):
    curve = []
    t0 = time.perf_counter()
    n, next_cp, img = 0, 0, None
    while True:
        img = session.render_samples(W, H, n, 1)
        n += 1
        now = time.perf_counter() - t0
        if next_cp < len(CHECKPOINTS) and now >= CHECKPOINTS[next_cp]:
            e = errors(rgb(img), ref, m)
            curve.append(dict(t=now, samples=n, **e))
            print(f"STILL {'rs':10s} t {now:6.1f} s samples {n:5d} | glossy {e['glossy'] * 100:7.3f} % edge "
                  f"{e['edge'] * 100:7.3f} % all {e['all'] * 100:7.3f} %", flush=True)
            next_cp += 1
        if now >= seconds:
            break
    return curve


def orbit(scene, session, ref):
    """Criterion 3: still for 10 s, then orbit. The first moving frames of still mode and of
    milestone 8 (no still mode) should match in brightness and look alike."""
    cam = scene.camera
    pivot = Vector((0.0, 0.4, 0.6))
    start = cam.matrix_world.copy()
    out = {}
    for label, flags in (("still", 0), ("m8", 256)):
        cam.matrix_world = start
        session.set_camera(export._camera(bpy.context.evaluated_depsgraph_get()))
        t0, f = time.perf_counter(), 0
        while time.perf_counter() - t0 < 10.0:
            img = session.render_frame(W, H, core.Realtime.make(f, reset=f == 0, max_bounces=BOUNCES, denoise=2,
                                                                restir_flags=flags))
            f += 1
        frames = [rgb(img)]
        for k in range(1, 31):
            rot = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(0.5 * k), 4, "Z") @ Matrix.Translation(-pivot)
            cam.matrix_world = rot @ start
            session.set_camera(export._camera(bpy.context.evaluated_depsgraph_get()))
            frames.append(rgb(session.render_frame(W, H, core.Realtime.make(
                f, max_bounces=BOUNCES, denoise=2, restir_flags=flags))).copy())
            f += 1
        out[label] = frames
    cam.matrix_world = start
    result = dict(still_frames_mean=[float(x.mean()) for x in out["still"]],
                  m8_frames_mean=[float(x.mean()) for x in out["m8"]])
    for k in (0, 1, 2, 5, 30):
        a, b = out["still"][k], out["m8"][k]
        diff = float((((a - b) ** 2) / (b ** 2 + 0.01)).mean())
        result[f"frame{k}"] = dict(brightness_ratio=float(a.mean() / b.mean()), rel_mse_vs_m8=diff)
        print(f"STILL orbit frame {k:2d}: brightness still/m8 {a.mean() / b.mean():.4f}, "
              f"difference {diff * 100:.3f} %", flush=True)
    jump = [out["still"][k + 1].mean() / out["still"][k].mean() for k in range(30)]
    jump_m8 = [out["m8"][k + 1].mean() / out["m8"][k].mean() for k in range(30)]
    result["largest_step_still"] = float(max(abs(j - 1) for j in jump))
    result["largest_step_m8"] = float(max(abs(j - 1) for j in jump_m8))
    print(f"STILL orbit largest frame-to-frame brightness step: still {result['largest_step_still'] * 100:.2f} %, "
          f"m8 {result['largest_step_m8'] * 100:.2f} %", flush=True)
    with open(os.path.join(OUT, "orbit.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    T.save_png([np.clip(x, 0, 1) for x in (out["still"][0], out["still"][1], out["m8"][1], out["still"][5],
                                           out["m8"][5])], os.path.join(OUT, "orbit_frames.png"))


def main():
    scene = build()
    m = masks(scene)
    print(f"STILL masks: glossy {m['glossy'].sum()} px, edge {m['edge'].sum()} px", flush=True)
    session = session_for(scene)
    ref_path = os.path.join(OUT, f"ref_{W}x{H}_{REF_SAMPLES}.npy")
    if os.path.exists(ref_path):
        ref = np.load(ref_path)
    else:
        # Another seed, so the RS curve's noise is independent of the reference's.
        ref_session = session_for(scene, seed=7919)
        ref = rgb(ref_session.render_samples(W, H, 0, REF_SAMPLES))
        ref_session.close()
        np.save(ref_path, ref)
    if "--orbit" in args:
        orbit(scene, session, ref)
        session.close()
        return
    result = dict(size=[W, H], seconds=SECONDS, ref_samples=REF_SAMPLES, masks={k: int(v.sum()) for k, v in m.items()})
    flags = 256 if "--no-still" in args else 0  # TLX_REALTIME_NO_STILL: milestone 8 behaviour
    extra = {k: int(v) for k, v in (kv.split("=") for kv in OPTS.get("--rt", "").split(",") if kv)}
    curve, shots, fps = run_rt(session, ref, m, SECONDS, **{"denoise": 2, "restir_flags": flags, **extra})
    result["rt"] = dict(curve=curve, fps=fps)
    print(f"STILL {LABEL}: {fps:.1f} fps average", flush=True)
    if "--rs" in args:
        result["rs"] = dict(curve=run_rs(session, ref, m, min(SECONDS, 20)))
    session.close()
    with open(os.path.join(OUT, f"{LABEL}.json"), "w") as f:
        json.dump(result, f, indent=1)
    strip = [np.clip(ref, 0, 1)] + [np.clip(shots[k], 0, 1) for k in sorted(shots)]
    T.save_png(strip, os.path.join(OUT, f"{LABEL}_frames.png"))
    edge_vis = np.zeros((H, W, 3))
    edge_vis[m["edge"]] = (1, 1, 0)
    edge_vis[m["glossy"]] = (1, 0, 1)
    T.save_png([edge_vis], os.path.join(OUT, "masks.png"))


main()
