"""Merges the blenser sweep's shard logs (scripts/blenser_sweep.py) into sweep.json and
sweep_summary.txt: pass rate, every failure with its cause, compile and render times,
PTX sizes.

    python scripts/blenser_sweep_report.py results/<date>-milestone-8.2/sweep
"""

import glob
import json
import os
import statistics
import sys

out = sys.argv[1]
rows = {}
for path in sorted(glob.glob(os.path.join(out, "sweep_*.jsonl"))):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row  # a resumed shard's later line wins
rows = sorted(rows.values(), key=lambda r: r["id"])
ok = [r for r in rows if r["ok"]]
failed = [r for r in rows if not r["ok"]]


def spread(key):
    v = sorted(r[key] for r in rows if key in r)
    if not v:
        return "-"
    return (f"median {statistics.median(v):.2f}, 95th percentile {v[int(0.95 * (len(v) - 1))]:.2f}, "
            f"max {v[-1]:.2f}")


lines = [
    f"{len(ok)} of {len(rows)} lenses compile and render ({100 * len(ok) / max(1, len(rows)):.2f} %)",
    f"compile seconds (oslc + tlx_osl_camera, cold cache): {spread('compile_s')}",
    f"render seconds (96x64, 4 samples, includes export and pipeline build): {spread('render_s')}",
    f"PTX kB: median {statistics.median(r['ptx_bytes'] for r in rows if 'ptx_bytes' in r) / 1024:.0f}, "
    f"max {max(r['ptx_bytes'] for r in rows if 'ptx_bytes' in r) / 1024:.0f}",
    "",
    "Failures:",
] + [f"  {r['id']} ({r['format']}, {r['efl']} mm f/{r['f_number']}): {r.get('error')}"
     f"{' | image mean ' + str(r['mean']) if 'mean' in r else ''}" for r in failed]
with open(os.path.join(out, "sweep.json"), "w") as f:
    json.dump(rows, f, indent=1)
with open(os.path.join(out, "sweep_summary.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
