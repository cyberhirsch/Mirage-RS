"""T-12 report: error-over-time curves (one PNG per scene) and the speed-up table from
scripts/benchmark.py's JSON.

    python scripts/benchmark_report.py results/<date>-benchmark

Time to an error level: log-log interpolation between the two sweep points around it. A
curve that starts below the level gives an upper bound (the first point's time, "<="), one
that never reaches it a lower bound (">"). Speed-up = Cycles' time / Mirage's time."""

import glob
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = sys.argv[1]
LEVELS = (0.01, 0.005)
CONFIGS = ("plain", "adaptive", "denoised")
ENGINES = (("mirage", "Mirage", "#d9480f"), ("cycles", "Cycles", "#1c7ed6"))


def time_to(points, level):
    """(seconds, kind): kind '=' interpolated, '<=' already below at the first point,
    '>' never reached."""
    pts = [(p["render_s"], p["error"]) for p in points if p["render_s"] > 0]
    if not pts:
        return None, "?"
    if pts[0][1] <= level:
        return pts[0][0], "<="
    for (t0, e0), (t1, e1) in zip(pts, pts[1:]):
        if e1 <= level < e0:
            if e0 <= 0 or e1 <= 0:
                return t1, "="
            f = (math.log(level) - math.log(e0)) / (math.log(e1) - math.log(e0))
            return math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0))), "="
    return pts[-1][0], ">"


def fmt_time(t, kind):
    if t is None:
        return "-"
    prefix = {"<=": "≤ ", ">": "> "}.get(kind, "")
    return f"{prefix}{t:.2f} s"


def speedup(c, m):
    """Cycles' time over Mirage's, with the direction a bound on either side allows."""
    (tc, kc), (tm, km) = c, m
    if tc is None or tm is None:
        return "-"
    s = tc / tm
    up = kc == ">" or km == "<="    # Cycles' true time longer, or Mirage's shorter
    down = kc == "<=" or km == ">"  # the reverse
    if up and down:
        return f"~{s:.1f}× (both bounds)"
    return f"≥ {s:.1f}×" if up else f"≤ {s:.1f}×" if down else f"{s:.1f}×"


rows, lines = [], []
for path in sorted(glob.glob(os.path.join(OUT, "sweep", "*.json"))):
    d = json.load(open(path))
    sid = d["scene"]
    ref = json.load(open(os.path.join(OUT, "ref", f"{sid}.json")))
    n = sum(any(k.endswith(c) for k in d["curves"]) for c in CONFIGS)
    fig, axes = plt.subplots(1, n, figsize=(5 + 5 * n, 4.4), sharey=True, squeeze=False)
    axes = axes[0]
    configs = [c for c in CONFIGS if any(k.endswith(c) for k in d["curves"])]
    for ax, config in zip(axes, configs):
        for key, label, colour in ENGINES:
            pts = d["curves"].get(f"{key}_{config}", [])
            xs = [p["render_s"] for p in pts if p["error"] > 0 and p["render_s"] > 0]
            ys = [p["error"] * 100 for p in pts if p["error"] > 0 and p["render_s"] > 0]
            ax.plot(xs, ys, "o-", color=colour, label=label, ms=4)
        for level in LEVELS:
            ax.axhline(level * 100, color="#868e96", lw=0.8, ls="--")
        ax.axhline(max(ref["noise_rel_mse"], 1e-6) * 100, color="#868e96", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(config)
        ax.set_xlabel("render time (s)")
        ax.grid(True, which="both", alpha=0.2)
    axes[0].set_ylabel("relative MSE vs reference (%)")
    axes[0].legend()
    fig.suptitle(f"{sid}: error over time (dashed: 1 % and 0.5 %; dotted: reference noise "
                 f"{ref['noise_rel_mse'] * 100:.4f} %, {ref['samples']:,} Cycles samples)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{sid}_error_over_time.png"), dpi=110)
    plt.close(fig)
    for config in configs:
        row = dict(scene=sid, config=config, ref_samples=ref["samples"], ref_noise=d["reference_noise"])
        for level in LEVELS:
            c = time_to(d["curves"].get(f"cycles_{config}", []), level)
            m = time_to(d["curves"].get(f"mirage_{config}", []), level)
            row[f"cycles_{level}"], row[f"mirage_{level}"], row[f"speedup_{level}"] = c, m, speedup(c, m)
        row["warmup"] = (d.get("mirage_warmup_s"), d.get("cycles_warmup_s"))
        rows.append(row)

head = ("| Scene | Config | Mirage to 1 % | Cycles to 1 % | Speed-up at 1 % | Mirage to 0.5 % | "
        "Cycles to 0.5 % | Speed-up at 0.5 % | Reference (samples, own noise) |")
lines = [head, "|" + "---|" * 9]
for r in rows:
    lines.append(f"| {r['scene']} | {r['config']} | {fmt_time(*r['mirage_0.01'])} | {fmt_time(*r['cycles_0.01'])} | "
                 f"{r['speedup_0.01']} | {fmt_time(*r['mirage_0.005'])} | {fmt_time(*r['cycles_0.005'])} | "
                 f"{r['speedup_0.005']} | {r['ref_samples']:,}, {r['ref_noise'] * 100:.4f} % |")
lines += ["", "| Scene | Mirage first render (export, compile, render) | Cycles first render (sync, kernels, render) |",
          "|---|---|---|"]
for r in [r for i, r in enumerate(rows) if i == 0 or rows[i - 1]["scene"] != r["scene"]]:
    tm, tc = r["warmup"]
    lines.append(f"| {r['scene']} | {tm:.2f} s | {tc:.2f} s |")
with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(rows, f, indent=1)
print("\n".join(lines))
