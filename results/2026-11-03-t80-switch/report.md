# T-80: switching between renderers

Switch timings: RTX 3090, Blender 5.2, `scripts/switch_time.py` (Blender with a window, time from
the engine switch to the first image in the viewport). Screenshots with burn-in and the JSON of
every run are in the four folders here. Cold = empty OptiX cache, warm = a new Blender with the
cache filled.

| Switch | Before, cold | After, cold | Before, warm | After, warm |
|---|---|---|---|---|
| Workbench → Mirage RS | 278 s | 151 s | 0.73 s | 0.61 s |
| Mirage RS → RT | 0.59 s | 0.25 s | 0.48 s | 0.25 s |
| Mirage RT → RS | 104 s | 0.20 s | 0.44 s | 0.20 s |
| Cycles → Mirage RS | 0.68 s | 0.40 s | 0.76 s | 0.41 s |

Warm target (2 s or less): met in the directions above. Mirage → Cycles is not in the table: the
detector can fire on an early redraw, and the screenshot proves only an image within about 3 s.

Cold first use still blocks Blender's main thread for about 150 s: the generic module has to
compile before the first frame. Whether that gets a shorter path is the Captain's decision. A
rasterised stand-in was measured (first pixels 0.62 s) and parked, not in this commit.

## What changed

- One OptiX context and one module store live for the whole Blender session, so a new renderer
  finds its modules instead of compiling them or waiting for its predecessor's compile.
- A module compiles with 4 threads (`TLX_COMPILE_THREADS`), about 25 % faster when cold.
- Background compiles run one at a time, newest first; a renderer that has to wait compiles an
  unstarted module on its own thread.
- Own OptiX cache in %LOCALAPPDATA%\Mirage\OptixCache (XDG on Linux), 3-4 GB; the shared NVIDIA
  cache could evict entries. `OPTIX_CACHE_PATH` still overrides it.
- The modules used most recently are compiled in the background after the add-on registers
  (`TLX_PREFETCH=0` turns that off). Viewport status shows a note while a compile runs.
- F12 no longer waits for the specialised module in a window: it starts on the generic module and
  moves over when the compile ends. `TLX_COMPILE_WAIT=1` waits, and the test scripts set it so
  their timings stay comparable.

## F12 from generic to special

`scripts/module_switch_test.py`, 2080 Ti, 4096 spp, empty cache: the render started on the generic
module (91.0 s to compile) and the special module arrived 30.0 s later, during the 188 s render.
Against a render on the special module throughout: ratio 0.99998 / 1.00000 / 1.00000, block error
0.0151 %, seed-to-seed 0.6940 %, PASS. See `f12_generic_vs_special.png`.

## Regressions and A/B

2080 Ti, job 1103-230816-e5bd: light visibility, NPR, section, section box, volume, SSS, persistent
data and specialize tests all pass. That job's tree also held AO Only Local, whose kernel change
costs +3.4 % on Cornell (11.67 -> 12.07 s) and +3.5 % on materials (5.17 -> 5.36 s). This commit
changes no kernel code, so that cost belongs to AO, which is committed separately behind a switch.
No A/B of this commit alone was run.
