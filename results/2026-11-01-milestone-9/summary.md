# Milestone 9: OSL lenses in real time (T-03, T-04)

Test: [milestone9_tests.py](../../scripts/milestone9_tests.py). Scene: the milestone 7 scene (sky with a sun, floor, four balls, a metal cube), 320 x 200 for the error tests. The camera orbits 2° per frame about the scene's centre. Errors are relative RMSE of the display-range image (clipped at 1) against 1024-sample references at frames 16, 32 and 47. Without clipping, the visible sun outweighs every other pixel.

## How it works

- **Bake** (`Renderer::bakeLens`, AUX_LENS_BAKE). When the shader, framing, sensor, aperture or focus changes, the lens is traced on a 512 × 512 film grid. Each vertex stores its chief ray (camera space): the throughput-weighted mean of 16 lens samples. The table is smoothed over 5 × 5 vertices, but not across seams. An octahedral 256 × 256 direction map holds a film position per direction (AUX_LENS_INVERT). A bake takes 10–90 ms and restarts the history.
- **Reprojection** (`lensPrevious`). For a world point or a background direction: transform into the previous camera's frame, look up a first guess in the direction map, then take 4 Newton steps on the forward table. Ray origins are included, so lenses whose rays start on the front element work too. A result counts only if it converges to within 0.25 px; otherwise the pixel has no motion vector.
- **Fold test.** The orientation of mapped directions is checked across film cells 4 vertices wide, skipping seams. If more than 0.1 % of cells flip, the lens has no inverse. A moving camera then starts each frame's history afresh, and the temporal denoiser gets no previous frame. A still camera accumulates as in 8.1.
- **Killed samples** (blenser: about half of the samples die at the aperture stop). The G-buffer takes the pixel's chief ray from the table, so the pixel keeps its surface and history; the sample still adds black.
- **Background history**, a milestone 8 defect found here. Looking at the sun, history blurred the HDR sun a little more each frame. Error rose from 3.15 % to 14.8 %, and the image came out 1.9 % too bright. Background pixels now keep no history while moving, because an environment lookup has no noise. The exception is lenses whose samples vary (vignetting, spectral tracing; the bake measures the throughput spread). Those keep history, clamped to the current frame's 3 × 3 neighbourhood. Result: 3.16 %, brightness ratio 1.0008.
- **Viewport:** the RT viewport's camera view now runs the OSL camera (`engine._view_camera`).
- Test hooks: `TLX_REALTIME_NO_LENS` (512) gives milestone 8 behaviour; `TLX_PASS_FLOW` reads the motion vectors; frame stats gain `lens_reprojection`, `lens_bake_ms`, `lens_folded` and `lens_noisy`.

## Done-when

1. **Template cameras at ≥ 30 fps in RT at 1080p: PASS.** Full settings with Upscale, while orbiting:

   | Camera | fps |
   | --- | --- |
   | perspective | 43 |
   | basic | 42 |
   | advanced | 40 |
   | cubemap | 45 |
   | blenser Agfa Solagon 50 (extra) | 39 |

   These figures come from a run on an idle GPU. The final run shared the GPU with another job (74 % busy) and still passed: 32–44 fps, see summary.txt.

2. **Error while orbiting no worse than a perspective camera's: PASS.** The test runs without a denoiser, so it measures the history's reprojection directly: error with history divided by error with none (lower is better).

   | Camera | With lens inverse | Zero motion vectors (milestone 8) |
   | --- | --- | --- |
   | perspective | 0.457 | – |
   | basic (same field of view) | 0.448 | 0.673 |
   | advanced (distortion, swirl, depth of field) | 0.499 | 0.706 |
   | cubemap | 0.642 | 1.171 (ghosting) |
   | perspective with the cubemap's 1.1° pixels | 0.658 | – |

   With the temporal denoiser, basic reaches 11.28 % against perspective's 11.05 %. The cubemap is compared with a perspective camera whose pixels are as wide as the cubemap's (1.1°). Wide pixels lose more history to the surface test on the grazing floor, and that baseline gains 0.658, slightly less than the cubemap. The basic camera's motion vectors match the perspective camera's to a median of 0.00006 px (probe).

3. **A non-invertible lens falls back without artefacts: PASS** ([fold.png](fold.png)). The fold lens mirrors the left half of the film onto the right; 49.6 % of its cells flip, and no reprojection is used.
   - Temporal error: 12.25 %, against 12.52 % for the per-frame denoiser.
   - Still: 8.42 % after 1 frame, 1.89 % after 128.
   - With milestone 8's zero motion vectors, history alone smears: 20.4 %.

## Regressions

- Milestone 8: 6/6 pass ([milestone8/summary.txt](milestone8/summary.txt)); the numbers equal 8.1's.
- Milestone 7: 4/4 pass against Cycles ([milestone7](milestone7)).

## Open: blenser lenses with the temporal denoiser

Through the Agfa lens, history works (0.552 against 0.644 with zero motion vectors; 97 % of pixels get a motion vector). But OptiX's temporal denoiser handles its 1-spp spectral noise badly: 83 % error against 29 % for the per-frame denoiser. That happens with or without the lens inverse, so it is the denoiser's limit, not the reprojection's. Candidates:
- the per-frame (AOV) denoiser on the history average for noisy lenses (`lens_noisy`);
- more samples per frame for such lenses.

## Viewport in a Blender window

Command: `realtime_viewport_test.py --osl`, with the advanced template in camera view at 2560 × 1341; output in [viewport_osl](viewport_osl).

The first run showed only sky. `export_scene` loaded the camera shader for the RS viewport only, so RT fell back to a degenerate perspective ray. Fixed: both viewport modes load it.

| Phase | Frame rate | Frame time |
| --- | --- | --- |
| Orbit, Upscale | 24 fps drawn | 53 ms |
| Camera view, still | 7–8 fps | 140–162 ms |

The image converges to the RS view ([realtime_0_still_upscale.png](viewport_osl/realtime_0_still_upscale.png)). The still frames are full size with 4 lens-traced samples each (milestone 8.1). The first frame after a move drops back to half size and 1 sample.
