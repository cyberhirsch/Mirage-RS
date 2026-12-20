#!/bin/sh
# T-78 (a): Mirage render time with each ported Cycles method switched off (TLX_PORTS_OFF,
# see PortFlags in core/src/shared.h), median of RUNS, per scene.
#     sh scripts/port_timing.sh out_dir "masks" scene ...   (blender on PATH, or set B)
OUT=$1; MASKS=$2; shift 2
B=${B:-blender}
for s in "$@"; do
  for m in $MASKS; do
    TLX_PORTS_OFF=$m "$B" -b --factory-startup --python scripts/benchmark.py -- "$OUT" time "$s" --samples ${SAMPLES:-256} --runs ${RUNS:-5} 2>&1 | grep -E "BENCH time|Error|Traceback"
  done
done
