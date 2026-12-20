# NPR-2: painted strokes (2026-11-02)

Run: `blender -b --factory-startup --python scripts/strokes_test.py -- build/strokes` (log: `strokes_test.txt`).

| Done-when item | Result |
|---|---|
| 1. Long, unbroken strokes at Stretch 3 | **Partly.** No cut-off (Mirage searches farther shells). Median aspect on a camera-facing plane: 1.68 at Stretch 3 vs 1.48 at Stretch 1; sphere 2.17 vs 1.96; Suzanne (subdivided) 1.93 vs 1.79 (check FAILS: 1.08x < 1.1x). mNPR's metric with random 3D directions gives blobby strokes, not long brush strokes. Look question for the Captain. |
| 2. No smooth patches | PASS: 0 of 931 (sphere) and 0 of 562 (Suzanne) lit 8x8 blocks smooth. Stroke tilt does not trigger bump shadowing; cells the export's samples miss (0.5 % of surface) shade flat with the triangle normal. |
| 3. Fixed to moving / deforming objects | PASS: Anchor Object, object+camera+sun moved together: 0.003 % pixels changed (Anchor World 27.9 %). Shape-key deformation: identical stroke cells (1478), keyed by rest position (`rest_position` attribute, else the original vertices). |
| 4. Silhouette erodes and spills | PASS: 4036 pixels changed, 1878 spilled, 2158 eroded, 0 away from silhouettes. |
| 4b. Same stroke layout as mNPR | Not tested: needs mNPR's Blender build side by side. Cell search is an exact port, verified against the numpy table (0.5 % of fresh surface samples land in cells the table lacks, all slivers). |
| 5. RT >= 30 fps at 1080p with strokes | PASS: Cornell full + upscale 33.1 ms (30 fps; 32.4 ms without strokes), lights 24.4 ms (41 fps). |
| 6. Bands only, Strokes only, both | PASS: all render; mean differences 0.040-0.089. |
| 6. NPR-1 regressions | PASS (scripts/npr_test.py with strokes off: viewport mean 0.474, outlines 1.74 %; NPR-1 run 0.474, 1.81 %). |

Images: `combinations.png` (bands / strokes / both), `sphere_stretch3.png`, `suzanne_stretch3.png`,
`plane_stretch1.png` / `plane_stretch3.png` (value jitter 1), `brush_off.png` / `brush_on.png`.

Notes:
- mNPR's `mnpr_use_strokes` defaults to on, so Mirage NPR now paints strokes by default (mNPR's default). Strokes act in NPR mode, and in RS and RT with "Strokes in RS and RT".
- Erode / spill and the outline pass run on the resolved image (RS viewport and F12 in NPR mode); RT mode has neither pass.
- Viewport UI not exercised headless.
