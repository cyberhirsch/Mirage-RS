#!/bin/sh
# T-12: references, then sweeps, one Blender process per scene and stage, one at a time.
#     sh scripts/benchmark_run.sh results/<date>-benchmark [scene ...]
OUT=$1; shift
SCENES=${*:-"cornell veach materials sky instances heavy lens"}
B="/c/Program Files/Blender Foundation/Blender 5.2/blender.exe"
mkdir -p "$OUT/logs"
for s in $SCENES; do
  [ -f "$OUT/ref/$s.json" ] || "$B" -b --factory-startup --python scripts/benchmark.py -- "$OUT" ref "$s" --ref-minutes 12 > "$OUT/logs/ref_$s.txt" 2>&1
  grep BENCH "$OUT/logs/ref_$s.txt"
done
for s in $SCENES; do
  "$B" -b --factory-startup --python scripts/benchmark.py -- "$OUT" sweep "$s" > "$OUT/logs/sweep_$s.txt" 2>&1
  grep -c BENCH "$OUT/logs/sweep_$s.txt"; grep -E "Error|Traceback" "$OUT/logs/sweep_$s.txt" | head -3
done
