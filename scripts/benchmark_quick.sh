#!/bin/sh
# T-12 quick run: plain sampling only (fixed samples, no denoiser), one timed run per
# point, references capped at about a minute (existing ones are reused).
#     sh scripts/benchmark_quick.sh results/<date>-benchmark [scene ...]
OUT=$1; shift
SCENES=${*:-"cornell veach materials sky instances heavy lens"}
B="/c/Program Files/Blender Foundation/Blender 5.2/blender.exe"
mkdir -p "$OUT/logs"
for s in $SCENES; do
  [ -f "$OUT/ref/$s.json" ] || "$B" -b --factory-startup --python scripts/benchmark.py -- "$OUT" ref "$s" --ref-minutes 1 > "$OUT/logs/ref_$s.txt" 2>&1
  "$B" -b --factory-startup --python scripts/benchmark.py -- "$OUT" sweep "$s" --configs ${CONFIGS:-plain} --runs 1 > "$OUT/logs/sweep_${s}_${CONFIGS:-plain}.txt" 2>&1
  grep -E "BENCH ref" "$OUT/logs/ref_$s.txt" 2>/dev/null; grep -E "Error|Traceback" "$OUT/logs/sweep_${s}_${CONFIGS:-plain}.txt" | head -3
done
python scripts/benchmark_report.py "$OUT"
