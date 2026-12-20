"""T-74 probe: why the VDB fire (vdb_render_test "fire") renders 20x slower in Mirage than in
Cycles. Renders the fire scene in Mirage at fixed samples with one factor removed at a time
and reports each time relative to the base (same machine, one process; the timings are for
the cause, not a speed figure): volume bounces 0, total bounces 1, no emission, no world
light, half density, and Cycles' time for the base; the first (cold) and second render's
wall time split into export and render (engine.render_stats).

    blender -b --factory-startup --python scripts/t74_probe.py -- [samples]
"""

import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if argv else 64
sys.argv = [sys.argv[0], "--", "16", os.path.join(T.ROOT, "build", "t74")]  # vdb_render_test's own arguments
import vdb_render_test as V  # noqa: E402

OUT = os.path.join(T.ROOT, "build", "t74")


def timed(scene, label):
    t0 = time.perf_counter()
    T.render(scene, os.path.join(OUT, f"{label}.exr"))
    t = time.perf_counter() - t0
    if scene.render.engine == "MIRAGE" and label in ("warm", "base"):
        from mirage import engine
        s = engine.render_stats
        print(f"T74 {label} wall {t:.2f} s: export {s.get('export_s', 0):.2f} s, render {s.get('render_s', 0):.2f} s, "
              f"passes {s.get('passes_s', 0):.2f} s", flush=True)
    return t


def pv(scene):
    mat = bpy.data.volumes["fire"].materials[0]
    return mat.node_tree.nodes["Principled Volume"]


if __name__ == "__main__":
    V.write_vdb(V.VDB)
    T.register_addon()
    scene = V.fire()
    V.configure(scene)  # volume bounces 4, as the comparison
    T.setup_mirage(scene, SAMPLES)
    V.configure(scene)
    from mirage import export  # noqa: E402
    if "steps" in argv:
        # With the step-count probe kernel (radiance = steps, majorant x span, steps at a
        # tight majorant), per camera sample.
        for label, d in (("base", 1.5), ("half_density", 0.75)):
            pv(scene).inputs["Density"].default_value = d
            px, _ = T.render(scene, os.path.join(OUT, f"steps_{label}.exr"))
            hit = px[:, :, 0] > 0
            m = px[hit].mean(axis=0)  # the image is already the per-sample mean
            print(f"T74 steps {label}: {hit.mean() * 100:.1f} % of pixels reach the fire; per sample there: "
                  f"steps {m[0]:.1f}, majorant x span {m[1]:.1f}, steps at the tight majorant {m[2]:.1f} "
                  f"(x{m[2] / m[0]:.2f})", flush=True)
        sys.exit(0)
    timed(scene, "warm")  # kernel load
    base = timed(scene, "base")
    print(f"T74 base {base:.2f} s at {SAMPLES} spp", flush=True)

    def variant(label, apply, undo):
        apply()
        t = timed(scene, label)
        undo()
        print(f"T74 {label:14s} {t:7.2f} s  x{t / base:.3f} of base", flush=True)

    c = scene.cycles
    variant("volume_b0", lambda: setattr(c, "volume_bounces", 0), lambda: setattr(c, "volume_bounces", 4))
    variant("bounces1", lambda: setattr(scene.mirage, "max_bounces", 1),
            lambda: setattr(scene.mirage, "max_bounces", 12))
    p = pv(scene)
    variant("no_emission", lambda: setattr(p.inputs["Blackbody Intensity"], "default_value", 0.0),
            lambda: setattr(p.inputs["Blackbody Intensity"], "default_value", 1.0))
    variant("no_world", lambda: T.set_world(scene, (0, 0, 0), 0.0),
            lambda: T.set_world(scene, (0.002, 0.002, 0.002), 1.0))
    variant("half_density", lambda: setattr(p.inputs["Density"], "default_value", 0.75),
            lambda: setattr(p.inputs["Density"], "default_value", 1.5))
    T.setup_cycles(scene, SAMPLES)
    V.configure(scene)
    timed(scene, "cycles_warm")
    print(f"T74 cycles base {timed(scene, 'cycles'):.2f} s", flush=True)
