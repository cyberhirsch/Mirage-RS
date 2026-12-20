"""Milestone 8.1 report: error over time of a still view, from realtime_still_test.py's JSON.

    python scripts/realtime_still_report.py results/<date>-milestone-8.1 [label ...]

Plots glossy and edge error (relative MSE) of each label's RT curve and the RS curve found
in any of them, and writes error_over_time.png next to the JSON."""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = sys.argv[1]
LABELS = sys.argv[2:] or ["before", "after"]
COLOURS = {"before": "#868e96", "after": "#d9480f", "rs": "#1c7ed6"}
NAMES = {"before": "RT, milestone 8", "after": "RT, milestone 8.1 (still mode)", "rs": "RS viewport (no denoiser)"}

curves, rs = {}, None
for label in LABELS:
    d = json.load(open(os.path.join(OUT, f"{label}.json")))
    curves[label] = d["rt"]["curve"]
    rs = d.get("rs", {}).get("curve", rs)
if rs:
    curves["rs"] = rs

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, mask in zip(axes, ("glossy", "edge")):
    for label, pts in curves.items():
        ax.plot([p["t"] for p in pts], [p[mask] * 100 for p in pts], "o-", ms=4,
                color=COLOURS.get(label), label=NAMES.get(label, label))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"{mask} pixels")
    ax.set_xlabel("time since the view went still (s)")
    ax.grid(True, which="both", alpha=0.2)
axes[0].set_ylabel("relative MSE vs 32,768-sample reference (%)")
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "error_over_time.png"), dpi=110)
print(os.path.join(OUT, "error_over_time.png"))
