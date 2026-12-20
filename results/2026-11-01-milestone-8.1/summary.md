# Milestone 8.1: RT converges when still (T-06)

Scene: `scripts/realtime_still_test.py`, 960 x 540. It has a sky, chrome, glass, a brushed cube, a gold torus and 9 thin posts. Settings are the viewport defaults: Upscale 2x, ReSTIR, radiance cache, history 32, and 4 bounces.

Error is relative MSE against a 32,768-sample reference rendered with a different seed. It is measured on glossy-interior pixels (83,122) and silhouette pixels (15,358). The reference's own noise is about 0.03 % glossy.

- "before" is milestone 8 behaviour, run with the `TLX_REALTIME_NO_STILL` flag.
- "after" is still mode.
- "RS" is the progressive viewport without a denoiser.

![error over time](error_over_time.png)

| t | before glossy / edge | after glossy / edge | RS glossy / edge |
|---|---|---|---|
| 1 s | 11.5 % / 8.1 % | 0.61 % / 0.23 % | 5.24 % / 3.69 % |
| 10 s | 10.7 % / 5.7 % | 0.118 % / 0.079 % | 0.52 % / 0.33 % |
| 20 s | 9.4 % / 5.7 % | 0.074 % / 0.056 % | 0.27 % / 0.15 % |
| 60 s | 11.9 % / 7.6 % | 0.051 % / 0.038 % | - |
| 120 s | - | 0.045 % / 0.029 % | - |

## Done-when

1. **Error keeps falling for 60 s or more: PASS.** It falls at every checkpoint to 120 s. Before still mode, it was flat at about 10 % glossy and 6 % edge.
2. **Edge error at 10 s is no worse than RS: PASS.** RT has 0.079 % against RS's 0.33 %; glossy is 0.118 % against 0.52 %.
3. **First frame after orbiting looks like milestone 8 RT: PASS, with a caveat** ([orbit.json](orbit.json), [orbit_frames.png](orbit_frames.png)). The view is still for 10 s, then orbits 0.5° per frame.
   - On the first moving frame, brightness is 0.986 of milestone 8's and the difference is 1.6 % relMSE. By frame 30 the ratio is 0.998.
   - The step from the converged still image to the first moving frame is 2.3 %; milestone 8's largest step is 0.67 %. This is the radiance cache's own bias (cache on vs off), which milestone 8 shows all the time.
   - The first moving frame also starts a fresh history, because the render switches back to half size.
4. **32 fps at 1080p while moving: PASS.** The fps test now moves the camera. Full settings with Upscale run at 42 fps (Cornell) and 47 fps (64 lights).
5. **Milestone 8 regressions: PASS, all 6** ([milestone8/summary.txt](milestone8/summary.txt)). In the temporal test the still camera now refines:
   - error with the temporal denoiser: 5.38 % → 2.12 %;
   - flicker: 1.21 % → 0.36 %.

   The "history, no denoiser" variant goes from 9.0 % to 10.1 %: frames 32–64 are the first unbiased ones and are noisier than the cached ones.

## What changed

- **Still detection** (renderer.cpp, renderFrame). A view is still when the camera, the output size and the scene are unchanged and a history is kept. `TLX_REALTIME_NO_STILL` (restir_flags 256) disables still mode, for tests.
- **Uncapped history.** While still, AUX_HISTORY keeps the pixel's own average whatever surface the jittered sample hit, so silhouettes anti-alias. It averages without a cap, weighted by samples.
- **Full size.** After 8 still frames, Upscale renders at full size. The radiance cache survives the size switch.
- **Unbiased after 32 still frames.** The cache and ReSTIR turn off and each frame traces 4 paths per pixel.
  - The cache is the glossy floor. Diagnostics in [diag/](diag), at 20 s glossy: default 9.6 %, no cache 1.37 %, no ReSTIR 8.96 %, neither 0.72 %.
  - The 32 biased frames fade out of the average as it grows.
- **Denoiser hand-over** (AUX_FADE). The denoised image blends toward the average with weight n / (n + 16,384), where n is the samples past 1,024. Linear fades over 32–1,024 and 256–4,096 samples showed the raw average too early, and error rose between 2 s and 5 s.
- **Frame rate.** Still frames run at about 48 fps at 960 x 540, against 121 fps in milestone 8.

Files: [realtime_still_test.py](../../scripts/realtime_still_test.py) (with `--no-still`, `--rt`, `--orbit` and `--ref-samples`), [realtime_still_report.py](../../scripts/realtime_still_report.py) and [milestone8_tests.py](../../scripts/milestone8_tests.py) (fps test moves the camera).
