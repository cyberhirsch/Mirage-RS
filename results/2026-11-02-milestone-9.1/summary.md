# Milestone 9.1: lens look (2026-11-02)

## 1. Aperture model on the plain camera

Perspective cameras now have Cycles' thin-lens depth of field: f-stop, blades, rotation,
anamorphic ratio, focus distance or focus object (`scripts/dof_test.py`, against Cycles,
256 spp, two-seed criterion):

| Case | Mean ratio Mirage / Cycles | Block error | Expected | |
|---|---|---|---|---|
| round, f/1.4 | 1.0000 1.0000 1.0000 | 0.075 % | 0.067 % | PASS |
| 6 blades, rotation 0.3 | 0.9996 0.9997 0.9997 | 0.073 % | 0.065 % | PASS |
| 5 blades, ratio 1.6 | 1.0000 1.0000 1.0000 | 0.072 % | 0.062 % | PASS |

The glare reads the same aperture (blades, rotation, ratio, f-stop) from the scene camera.
For blenser lenses the glare also uses the Blender camera's Depth of Field settings; taking
the aperture from the lens bake is **not done**.

## 2. Glare and bloom

`core/src/glare.cu`: convolution by FFT (own shared-memory radix-2 FFT, no cuFFT) at half
resolution, after denoising; the centre of the pattern stays in the sharp full-resolution
image, the rest is moved into the glare (energy kept: image sum changes by 0.000 %).
Kernel: Fraunhofer diffraction of the aperture polygon away from its centre, in closed form
(one line per edge along its normal, L lambda N / (2 pi^2 r^2 area) per unit length,
integrated across the pixel), Airy ring average for round apertures, channel wavelengths
600 / 550 / 450 nm; plus a veil 1 / (1 + r^2/4)^1.5. Settings: Glare on/off, Strength
(1 = physical), Veil, Threshold (off), Glare pass. `scripts/glare_test.py`: 6 of 6.

| Check | Result |
|---|---|
| 6 blades | 6 rays at 1.0, 60.0, 119.5, 178.5, 239.5, 300.0 deg (analytic 0, 60, ..., 300) |
| 6 blades, rotation 0.35 | 6 rays at 21.0 ... 320.5 (analytic 20.1 ... 320.1) |
| 5 blades | 10 rays at 1.0, 36.5, ..., 324.5 (analytic 0, 36, ..., 324) |
| f-number | light in the rays doubles per two stops (5917 / 11830 / 23670 at f/4, 8, 16) |
| Cost at 1080p in RT | 1.49 ms (target <= 2 ms) |

Not done: coloured fringes along the rays (the line model has no ripple; channels differ
only in strength).

## 3. Baked lens mode

Lens setting Auto / Full / Baked (Auto: Baked in viewport and RT, Full in F12). The bake
traces 16 x 16 lens samples per film vertex (512 x 512): per channel chief ray (chromatic
aberration) and vignetting; per vertex pupil radius and focus vergence (5 x 5 median).

RS keeps one colour channel per sample (chromatic aberration); RT, with one sample per pixel,
takes green's chief ray with all three channels' vignetting (no chromatic aberration in RT).

`scripts/lens_baked_test.py`, 480 x 320, 128 spp, Baked vs Full:

| Lens | Tile shift median / 95th pct | Vignetting Baked / Full by radius | Bokeh correlation, energy |
|---|---|---|---|
| Agfa Solagon 50 f/2 | 0.049 / 3.79 px (FAIL) | 1.006 ... 1.035 (FAIL) | 0.753, 1.035 |
| Nikon AF 18 f/2.8D | 0.030 / 0.116 px (PASS) | 1.009 ... 1.021 (FAIL) | 0.831, 1.244 |
| Zeiss Distagon 28 f/2 | 0.023 / 0.149 px (PASS) | 1.014 ... 1.046 (FAIL) | 0.810, 0.976 |
| Panasonic Leica 25 f/1.4 II | 0.074 / 6.96 px (FAIL) | 1.021 ... 1.074 (FAIL) | 0.871, 1.143 |
| Schneider Super-Angulon 75 f/5.6 | 0.042 / 0.261 px (PASS) | 1.008 ... 1.029 (FAIL) | 0.891, 1.023 |

- Distortion: median under 0.08 px on all five; the 95th percentile fails on two lenses at
  residual smudges where the lens starts to vignette (pupil/focus outliers, reduced by a
  5 x 5 median but not gone).
- Vignetting: Baked is 1-7 % brighter than Full on every lens. Cause not found (not negative
  spectral weights: signed sums changed nothing). Open.
- Bokeh: images in `baked_vs_full.png` (columns: scene Full, Baked; white Full, Baked; bokeh
  Full, Baked).

RT (`milestone9_tests.py motion --baked`, orbiting, error against references):

| Camera | none | per-frame | temporal | temporal / per-frame |
|---|---|---|---|---|
| basic | 30.03 % | 13.39 % | 11.99 % | 0.896 |
| advanced | 35.26 % | 16.60 % | 15.75 % | 0.949 |
| cubemap | 28.17 % | 9.20 % | 10.24 % | 1.113 |
| blenser (Agfa) | 38.12 % | 18.30 % | 20.27 % | 1.108 (Full mode: 2.880) |

T-43 (temporal no worse than per-frame through a blenser lens): **not met**, 1.108; much
better than Full mode's 2.880.

T-44 (`milestone9_tests.py fps --blenser --baked --wide`, 2560 x 1341, orbiting, upscale
denoiser): blenser lens 43.2 ms = 23 fps, perspective 41.3 ms = 24 fps. Baked is at
perspective speed, but **30 fps is not met at this size by any camera**: the denoiser alone
takes 19 ms.

## 4. Regressions (Full mode)

- Milestone 7 (`milestone7_tests.py`, F12 vs Cycles): basic, advanced, cubemap, perspective PASS.
- Milestone 9 (`motion fold`, Full mode): motion PASS (basic matches perspective's 11.07 %), fold PASS; numbers as before.
- Milestone 8.2 (`blenser_mirage_test.py`, needs the UI): not run. Its F12 path is unchanged
  (Full is the default in F12), but with Lens on Auto the RS viewport of a blenser lens is
  now Baked, so "RS viewport = F12" holds only with Lens: Full.

## Open

- Vignetting bias of Baked (1-7 %), distortion smudges on two lenses, T-43 (1.108), T-44
  (denoiser-bound at 2560 x 1341).
- Glare: no coloured fringes; aperture of blenser lenses from the bake; viewport pixel pitch
  is the render's, not the viewport's.
