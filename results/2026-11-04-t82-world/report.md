# T-82: a black world on Windows

Since T-59 the specialised kernel could show camera rays a black world on Windows. Bound launch
parameters compile in as zero, but the zero was 4 bytes and `envCameraTexture` is 8, so OptiX read 4
bytes beyond it. On Linux those happened to be zero. It depends on the build: a034c0e showed the
fault, 6c50174 did not. Fix b7d9295: 8 zero bytes, and a `static_assert` that fails the build if a
bound field is wider (tried at 4 bytes: it fails). `envCameraTexture` is the only field over 4 bytes.

`scripts/world_smoke_test.py`, sphere under a world colour against Cycles; real time after the
pipeline is specialised:

| Build | Machine | F12 mean ratio | Real-time corner ratio |
| --- | --- | --- | --- |
| a034c0e | 3090, Windows | 0.0433, fail | 0.0000, fail |
| b7d9295 | 3090, Windows | 1.0000, pass | 1.0000, pass |
| b7d9295 + 64-bit mask | 2080 Ti, Linux | 1.0000, pass | 1.0000, pass |

A pass on one unfixed build (6c50174) proves nothing: the `static_assert` is the guard, the smoke test
only checks the path.

the_shed, 64 spp, 25 %, against Cycles: mean ratio 1.0151 / 1.0105 / 1.0143 on the 3090, 1.0148 /
1.0101 / 1.0139 on Linux; block error 16.68 % and 16.71 %, expected 16.78 % and 16.82 %. Images:
`3090_shed`, `shuttle/shed.png`.

Viewport, real Blender window, 3090: world visible in RS and RT (`3090_switch`). That run stays on the
generic kernel. With a wait for the special kernel (`3090_switch_special`, bound 0xffeb7fff, a
modified copy of `switch_time.py`) the world is visible in RS; its 44.99 s is that wait. Real time on
the special kernel in a window is not shown, only in `world_smoke_test.py`, in a background session.

T-80 recheck, warm switches on this world scene: 0.08 to 0.58 s (T-80: 0.20 to 0.61 s).

Stale modules: same PTX with and without the fix, bound 0x7fffffff: 0.10 s (cache hit) before, 71.51 s
after, with the correct image. OptiX's cache key covers the bound bytes. The prefetch list holds only
motion, curves and the mask.

Means on the 3090 at b7d9295, 256 spp, against the shuttle's: within 0.5 % on all six scenes (T-78 (d)
rerun, its first stage).

The smoke test runs on the 3090 only after midnight until the Captain decides otherwise.
