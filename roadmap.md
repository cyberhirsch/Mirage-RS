# Mirage (Mirage) — roadmap

Order of work. Owned by the planner session. Source plan: the doc *How to write a path-tracing renderer for Blender* (https://claude.ai/artifact/KRiQRhQjeeuerwbGgyVqMf); changes to its order are marked as such.
Last updated: 2026-11-01.

The plan's rule: every milestone ends with something rendered in Blender, plus a test script whose results go to `results/<date>-<topic>/`.

## Where we are

Milestones 1–9 (with 8.1 and 8.2) and NPR-1 are done. Order from here, set by the Captain on 2026-11-01: **milestone 11a (materials)**, then NPR-2 (painterly strokes, raised by the Captain), then 9.1 (lens look), then 11b (scene features), then 11c (heavy scenes), then 12 (dispersion), then 13 (sharp caustics), then 10 (speed pass, with the benchmark). The numbers stay as they are; only the order changed.

```
1 ██ 2 ██ 3 ██ 4 ██ 5 ██ 6 ██ 7 ██ 8 ██ 8.1 ██ 8.2 ██ | NPR-1 ██ | 9 ██ | 11a ██ | NPR-2 ▓░ | 9.1 ▓░ | 11b ▓░ | 12 ██ → **0.7** → 11c ▓░ → 13 ░░ → 10 ░░
```

## Done

| # | Milestone | Finished | Proof |
| --- | --- | --- | --- |
| 1 | First pixel | 2026-10-31 | Exact normal colours in Blender |
| 2 | Diffuse path tracer | 2026-10-31 | Cornell box vs Cycles: ratio 1.0001 |
| 3 | Materials (Principled subset, textures, MIS, emissive meshes) + Sobol | 2026-10-31 | Furnace for 10 materials; Veach and emissive scenes match Cycles |
| 4 | World and instancing | 2026-10-31 | Environment furnace 0.9999; 900 instances match |
| 5 | Interactive viewport | 2026-10-31 | First frame 27–38 ms after an edit; viewport = F12 |
| 6 | Production output | 2026-10-31 | Adaptive, denoiser, passes, CLI all pass |
| 7 | OSL cameras, final mode | 2026-11-01 | Three template cameras match Cycles |
| 8 | Real-time RTX mode | 2026-11-01 | 32 fps at 1080p in a window |
| NPR-1 | Mirage NPR, first version *(added, not in plan)* | 2026-11-01 | `results/2026-11-01-mirage-npr`, all checks pass |
| 8.1 | RT refines when still *(added)* | 2026-11-01 | Glossy error 0.045 %, edge 0.029 % after 120 s still (milestone 8: flat about 10 % / 6 %); 42–47 fps moving. `results/2026-11-01-milestone-8.1` |
| 8.2 | blenser lenses in Mirage RS *(added)* | 2026-11-01 | 1,295 compile; 30/30 match Cycles; RS viewport = F12; Ghosts & Glow works. (Its 3.4× speed claim is superseded: the benchmark shows parity.) `results/2026-11-01-milestone-8.2` |
| 9 | OSL lenses in real time | 2026-11-01 | Template cameras 40–45 fps at 1080p moving; orbit history gain equal to perspective (basic 0.448, perspective 0.457); folding lens detected and falls back cleanly. Commit b5c0227. `results/2026-11-01-milestone-9` |
| 11a | Materials and world | 2026-11-02 | Shed (124 materials) and hidden alley (24) render without magenta; Cycles integrator settings and F12 defaults; persistent F12 data (second export 1.6-1.9 s); normal/bump, alpha, shader-graph nodes, world nodes, coat, sheen, anisotropy, random-walk SSS each pass a Cycles comparison and RT parity. Open: T-48, T-53, T-59, T-61, T-62, T-64, T-65. Commit f0111c6 |

## Next

### Milestone 8.1 — RT converges when still *(added at the Captain's request, ahead of 9)* — **DONE 2026-11-01**, see Done table
**Goal:** Mirage RT itself keeps refining a still view, as RS does: glossy noise keeps falling and edges keep getting smoother. It stays real time and switches to no other renderer.

**Symptom (Captain, 2026-11-01):** in RT, the noise on glossy reflections stays at a constant level, and anti-aliasing does not improve.

**Causes, from reading the code** (`core/kernels/device.cu`, the AUX_HISTORY pass; not yet measured):
1. **History cap.** Each pixel's average is capped at `historyFrames` frames: the History Frames setting, default 32, maximum 256. Past the cap it becomes a moving average, so the noise freezes at about 1/√63 of one frame after about 1 s. Glossy reflections show it most, because their single frames are the noisiest.
2. **Silhouettes lose their history every frame.** The camera ray is jittered inside the pixel each frame, which is correct for anti-aliasing. But at an edge the jittered sample hits the foreground one frame and the background the next. The history's surface test then rejects the old average and starts that pixel again. Edges are exactly where the averaging is needed, so anti-aliasing never builds up.
3. **Upscale 2× (the default) traces at half resolution.** Edges in the final image are whatever OptiX's upscaler reconstructs. The build log already notes jagged silhouettes in this mode.
4. **Sharp mirrors** keep history only while the camera stands still. That is correct, and with the cap removed they will converge too.
5. **Two smaller limits, which stay:** the radiance cache caps at 32 samples, and ReSTIR's reuse adds bias within 0.1 %.

**Plan:**
- Detect "still": camera matrix, viewport size and the scene digest unchanged since the last frame. The viewport already computes the digest.
- While still:
  - no cap on the history count, so the average converges like RS;
  - render at full resolution instead of Upscale 2× once still for N frames (start with 8), so the accumulation sees real sub-pixel edges;
  - the surface test compares against the pixel's own previous frames, not against the jittered sample, so edge pixels keep their history.
- As the sample count grows, the denoiser runs on the accumulated image (per-frame model, not temporal) and fades out, as in RS.
- On any change, return to capped history and Upscale 2× on the next frame.
- Optional: once still for long enough, stop reading the radiance cache, so the result converges to the unbiased F12 image instead of RT's own (within 0.1 %).

**Done when:**
1. In a still view, the error of glossy pixels and edge pixels against a 4096-spp reference keeps falling for at least 60 s, with no plateau.
2. The edge error at 10 s is no worse than the RS viewport's at 10 s.
3. Orbiting after a still phase looks like milestone 8 RT on the very next frame.
4. 32 fps at 1080p while moving, as before.
5. Milestone 8 regressions pass.

### Milestone 8.2 — blenser lenses in Mirage RS *(added at the Captain's request, 2026-11-01)* — **DONE 2026-11-01**, see Done table
**Goal:** every lens of the blenser add-on (`G:\Code\Blender\blenser\dist\stage\blenser`, v1.0.0, 1,295 real lens prescriptions) renders in Mirage RS, in the viewport and in F12, looking the same as in Cycles.

**What blenser is, read from its files:**
- Each lens is a generated OSL camera shader of about 557 lines in `lenses/`.
- Each shader traces sequentially through the lens elements, spectrally. It supports:
  - coating and Fresnel loss;
  - dispersion and distortion;
  - bladed apertures and starburst;
  - ghosts and veiling glare;
  - onion-ring bokeh;
  - dust, smudge and scratches.
- The shaders use only `getattribute("cam:focal_distance")`, `getattribute("cam:sensor_size")` and OSL's noise functions. Mirage supports all of these since milestone 7.
- `texture()` is called only for the optional `dirt_map` parameter. Mirage's texture service is a stub that returns 0, so a dirt map would vanish silently.
- The add-on is tied to Cycles:
  - `ops.py` sets `render.engine = "CYCLES"` when a lens is applied;
  - `ui.py`'s panel polls `context.engine == "CYCLES"`;
  - `scene_problems` flags any other engine.
- Ghosts & Glow post-processing (`core/flare.py`, `core/postfx.py`) runs on a rendered image with `bpy.ops.render.render`, so it should not depend on the engine. To be verified.

**Work, Mirage side:**
1. **Compatibility sweep.** Compile every lens through Mirage's OSL path, which is `tlx_osl_camera.exe` plus OptiX module creation. Record failures, compile time and PTX size; the shaders are long, so cache the PTX per lens.
2. **Correctness.** Compare against Cycles with OSL, using the two-seed criterion on the milestone 7 scene, for a sample of about 30 lenses covering:
   - spherical primes and zooms;
   - fisheye;
   - anamorphic, with squeeze and de-squeeze;
   - f/0.95 lenses;
   - effects on: blades, ghosts, glare, onion, dust.
3. **Custom camera in the RS viewport.** Camera view runs the OSL shader instead of a plain perspective view. This piece is pulled forward from milestone 9; the RT part stays there.
4. **Texture service for OSL cameras.** Load `dirt_map` images through the core's texture path, or at the very least warn by name instead of returning black.
5. **Speed.** Per-lens timings, Mirage against Cycles. Lens tracing per camera ray is much heavier than for the template cameras.

**Work, blenser side** (source in `G:\Code\Blender\blenser\addon`, not `dist`). **Done 2026-11-01** against a stand-in engine; the real-engine run is task T-08b:
- Accept Mirage (`render.engine == "MIRAGE"`) alongside Cycles: keep the user's engine if it is either one, show the panel for both, and make `scene_problems` treat Mirage as valid.
- Read the OSL toggle and parameters the same way. Mirage already reads `cycles_custom`.
- Check that Ghosts & Glow runs with Mirage as the engine.

**Done when:**
1. ≥ 99 % of the 1,295 lenses compile and render in Mirage; every failure is listed with its cause.
2. The 30-lens sample matches Cycles within noise in F12.
3. The RS viewport in camera view shows the lens and converges to the F12 image.
4. Applying a lens in blenser with Mirage active keeps Mirage.
5. Milestone 7 regressions pass.

### Milestone 9 — OSL lenses in real time — **DONE 2026-11-01**, see Done table
**Goal:** a custom OSL camera runs in Mirage RT at frame rate, without smearing.
- Bake each lens into an inverse lookup (world direction → film position) so motion vectors exist for OSL cameras.
- Fall back to plain accumulation, without reprojection, when a lens cannot be inverted (for example a swirl with folds).
- Show the OSL camera in the viewport's camera view in RS too, which is open item R12.

**Done when:** the three template cameras run at ≥ 30 fps in RT at 1080p; the error while orbiting is no worse than a perspective camera's (currently 7.2 %); a non-invertible lens falls back without artefacts.

### Hygiene block (after 9) *(added)*
These are small, and the later milestones' measurements depend on them:
- ~~Put the project under git (T-01).~~ Done (cb9bd05).
- Move `cornell_test.py` to the two-seed criterion (T-02).
- Write the time-to-quality benchmark (T-12): it is the yardstick milestone 10 needs. Medians of 3 finishing now; the final benchmark waits until the features are in (Captain), so it runs at the start of milestone 10.

### Milestone 10 — Speed pass *(runs after 11a–11c, Captain 2026-11-01)*
**Goal:** measured speed-ups, profile first.
**Baseline (benchmark, 2026-11-01):** at equal quality Mirage RS is only 1.0–1.3× faster than Cycles on realistic scenes. Its noise per sample is equal to Cycles', and about 20 % worse on materials. Exporting the 8.4 M-triangle scene takes 8.15 s against Cycles' 1.32 s. A lead over Cycles must therefore come from this milestone. The first targets are the per-sample variance on materials, then throughput per sample, then big-mesh export.
- Profile the megakernel on the benchmark scenes.
- Candidates, each kept only if it measures faster:
  - light tree, or a spatially varying light-selection table (first in line: the shed shows the cost of one global power CDF);
  - OptiX build flags: prefer fast trace and compaction for static geometry (T-57; check what is set now);
  - wavefront splitting;
  - texture compression;
  - out-of-core data;
  - DLSS through a Vulkan island (optional).
- **RT final render** (replaces the RS "Fast preset", by the Captain's principle: approximations belong in RT). F12 and animation rendering through the RT pipeline: radiance cache, ReSTIR, temporal denoising across frames, optionally baked procedurals and BC textures. RS stays the quality path.
  Done when an animation renders through RT at least 10× faster than RS per frame, and its difference from RS is measured and shown.
- Real-time items collected from milestone 8:
  - rendering off the main thread;
  - CUDA–OpenGL interop;
  - a transform-only export path;
  - pairwise-MIS ReSTIR;
  - jittered upscale samples.

**Done when:** the benchmark shows time to equal error below Cycles on each reference scene; RT holds 30 fps with moving objects.

### Milestone 11a — Breadth: materials and world *(done 2026-11-02, f0111c6; split from 11 and moved ahead of 10, Captain 2026-11-01)*
**Goal:** downloaded assets and production materials render correctly, without magenta.

Order, by how often real scenes use each:
1. Finish the shed (T-46): combined-light gap (T-48), film exposure (T-49), area Spread (T-21).
   - **Cycles' integrator settings first (T-55):** bounce limits per type (diffuse, glossy, transmission, transparent), direct and indirect clamping, Filter Glossy, reflective and refractive caustics switches, light threshold, Simplify texture limit. RS matches Cycles by default: each value follows the scene's Cycles setting, and each can be overridden individually in Mirage's panel (for example clamping off for the cleanest result). The shed uses diffuse bounces 4, indirect clamp 5 and Filter Glossy 1.0, which Mirage ignores today. Re-measure T-48 once this is in: the shed's Cycles reference is clamped.
   - **T-42 raised:** RT's 2.3 % brightness step when orbiting starts breaks "the same look"; fix it here rather than in milestone 10.
   - Export time first: the shed spends about 96 s in export against Cycles' 16 s for the whole frame. Byte textures and an atlas cache (T-52), then the bulk mesh and instance read pulled forward from 11c (T-53), with mesh export parallelised, then persistent data across F12 renders (T-56).
   - Low-power emitters out of light sampling as an interim fix for the shed's 212k emissive dust triangles (T-54), until the light tree.
2. Normal and bump maps (in progress; T-47 bump shadowing term), then alpha.
   - Alongside: warnings that name every unsupported node and ignored input (T-50, goal G4).
3. Shader-graph compiler: Mix Shader, Mix Color, Math, Vector Math, ColorRamp, Separate/Combine, Mapping, procedural textures (Voronoi, Wave, Musgrave …), replacing the node-by-node approach.
   - Must also cover what Dekal's generated graphs use (list in the Dekal spec, section 8): nested node groups with group inputs; Math (MAXIMUM, LESS_THAN, SUBTRACT, DIVIDE, MULTIPLY, MULTIPLY_ADD, SQRT, ADD, with clamp); Vector Math (incl. DOT, CROSS, NORMALIZE, LENGTH, ABSOLUTE, FRACTION, SCALE); Combine/Separate XYZ; Mapping (POINT, socket-driven); Vector Rotate (Z, inverted); Image Texture (Linear, EXTEND, alpha); Mix RGBA (MIX, MULTIPLY, OVERLAY); Attribute (OBJECT); Geometry (Position, Normal); Displacement; Normal Map; Value and RGB.
   - Socket values driven by drivers must be read from the depsgraph-evaluated material, not the original.
4. World nodes: Sky Texture, gradients, Light Path in world, Mirror Ball.
5. Coat, sheen, anisotropy.
6. Subsurface scattering.

**Done when:** the shed's materials and those of one more of the Captain's production scenes render with no magenta and an empty unsupported-node list (T-50); every new node and lobe passes a Cycles comparison (white furnace for the new lobes); earlier milestone tests pass as regressions. **RT parity (Captain's principle):** every new feature also works in RT, approximated if need be, and its RT image is compared with RS on the test scene, with the difference reported.

### Milestone 9.1 — Lens look: glare and a fast baked lens *(added: Captain, 2026-11-01; after 11a)*
**Goal:** Unreal-quality bloom and glare that follow the actual aperture, live in RT, RS and F12; and real-lens character at perspective-camera speed.

1. **Aperture model on the plain camera.** Read Blender's camera aperture settings (blades, rotation, ratio) for depth of field and glare. For blenser lenses, take the aperture from the lens bake (where rays pass the stop).
2. **Glare and bloom post step.** The kernel is the aperture's diffraction pattern (the squared magnitude of its Fourier transform), summed over wavelengths so the rays get coloured fringes, plus a wide, faint veil for lens and sensor scatter. The kernel is rebuilt only when the aperture or f-number changes. It is applied with an FFT convolution (cuFFT) to the linear HDR image after denoising and before the display transform. It also goes out as its own Glare pass for compositing. Settings: Strength, Veil, and an optional threshold (off by default, so the result stays physical). Ghosts stay with blenser's Ghosts & Glow for now.
3. **Baked lens mode.** Milestone 9's lens bake drives primary rays directly:
   - per-pixel ray origin and direction from the chief-ray table;
   - three tables (R, G, B) for chromatic aberration;
   - a vignetting table;
   - depth of field by sampling the aperture shape around each pixel's chief ray, scaled per pixel from the bake.
   A camera setting, Lens: Full, Baked or Auto. Auto uses Baked in the viewport and RT and Full in F12.

**Done when:**
1. A point light seen through a 6-blade aperture shows 6 glare rays, and a 5-blade one shows 10, matching the analytic diffraction pattern; blade count, rotation and f-number change it as expected; the step costs ≤ 2 ms at 1080p in RT.
2. Baked mode on five blenser lenses against the full trace: distortion within 0.5 px, vignetting within 2 %, bokeh shape visibly the same (side-by-side images).
3. Through a blenser lens in Baked mode, a still RT view runs at ≥ 30 fps at 2560×1341 (T-44), and the temporal denoiser is no worse than the per-frame one (T-43).
4. F12 in Full mode renders unchanged (regression on milestones 7, 8.2 and 9).

### Milestone 11b — Breadth: scene features *(after 11a)*
**Goal:** the scene-level features production files rely on.

Order:
1. Motion blur (camera and object).
2. Holdout and object ray visibility (camera, shadow, glossy, transmission); light linking.
3. Volumes (the shed's fog; homogeneous first, then VDB):
   - absorption, scattering (Henyey-Greenstein) and emission, including Principled Volume's blackbody for fire;
   - light shafts: next-event estimation inside the medium, with equiangular sampling toward point and spot lights so beams converge quickly;
   - emissive volumes as light sources for other surfaces (a fire lighting a wall);
   - RT approximation: a camera-aligned grid of in-scattered light, updated per frame and reused through history. *Dropped 2026-11-02: built and measured, it was no faster than path-tracing media in RT (one froxel per pixel) and more biased (14-27 % dark with volume bounces); RT path-traces media, parity measured. Kept on branch rt-froxel-grid; shed-fog speed check in milestone 10.*
4. Displacement (true), then adaptive subdivision (micro-displacement) if the Captain wants it.
5. Hair curves; point clouds.
6. *(moved to 9.1: bladed apertures on the plain camera)*
7. **Decals through Dekal** (interface spec: `G:\Code\Blender\Dekal\docs\mirage_interface.md`) (`G:\Code\Blender\Dekal`, the Captain's box-projector decal add-on, brought in with the Dekal session):
   - phase 1, compatibility: Dekal's shader-composited decals (`DCL_Surface` node groups, Position-based projection with driven vectors, atlas pages, Reoriented Normal Mapping) render in Mirage as in Cycles. Needs 11a's node compiler; Dekal's test scene (200 decals, `tests/test_scene.blend`) is the test;
   - phase 2, native: the core reads Dekal's projectors (`obj.dcl` settings and atlas) and projects decals itself at each hit, through a small BVH of projector boxes. That removes the per-material decal limits that Cycles and EEVEE impose on Dekal (SVM stack, uniform buffers), and moving a projector updates without rebuilding node groups. Native decals render every decal, ignoring the budget drops Dekal records for EEVEE (`mat["dcl_dropped"]`) (Captain, 2026-11-01).
8. **Clipper / section planes:** planes or boxes that cut objects away for rays (cutaway and architectural sections), per object or global, with an optional cap colour on the cut. Done with an any-hit or intersection test; RT and RS alike.

**Done when:** the shed renders in full, fog included, matching Cycles; a motion-blur and a holdout test match Cycles; Dekal's 200-decal test scene matches Cycles (phase 1) and renders natively with more decals per material than Cycles allows (phase 2); a section plane cuts a test scene in RS and RT; earlier milestone tests pass as regressions. **RT parity (Captain's principle):** every new feature also works in RT, approximated if need be, and its RT image is compared with RS on the test scene, with the difference reported.

### Milestone 11c — Heavy scenes: scatter, proxies, out-of-core *(added: Captain, 2026-11-01; postponed to after release 0.7, Captain 2026-11-02. Groundwork committed: bulk instance read 82411f8, on-disk mesh cache 0eb6c8c, GPU memory budget 14640cd)*
**Goal:** scenes far larger than today's render, without passing every triangle through Blender's Python and without fitting everything in 24 GB.

1. **Scatter, millions of instances.** Read Geometry Nodes and particle instances in bulk (instance transforms and IDs as arrays, not one Python object per instance). Build the instance BVH on the GPU. Per-instance random value and ID for Object Info. OptiX itself takes up to 2^28 instances at about 80 bytes each, so 10 M instances cost about 0.8 GB.
2. **Fast mesh read** *(pulled forward into 11a as T-53; 11c extends it to 10 M-instance scatters)*: mesh arrays copied in bulk from Blender into the core, no per-vertex Python.
3. **Proxies.** A Mirage proxy file holding a mesh ready for the GPU: quantized positions, compressed normals and UVs, material slots. The core loads it from disk in C++, without Blender. In Blender a proxy object shows a bounding box or a low-resolution preview. Sources: any mesh in a .blend (export button), plus Alembic and USD files read directly. The same loader is the first step toward the standalone renderer (ideas inbox).
4. **Block-compressed textures** (BC1/BC3 colour, BC4 single-channel, BC6H HDR), sampled natively by CUDA at a quarter to an eighth of RGBA8 memory. Compressed once on the GPU and cached; opt-in, with colour error against Cycles reported.
5. **Out-of-core textures.** Load texture tiles and mip levels on demand, only where rays look, with a fixed-size GPU cache (sparse or demand-loaded textures, for example the BSD-licensed OptiX Toolkit's demand loading; adding it needs the Captain's yes to download). Textures usually outweigh geometry in production scenes.
6. **Geometry memory.** Compacted acceleration structures; quantized vertices; instance deduplication. Vertex attributes (UVs, colours, normals) may live in host memory read over PCIe when the GPU is full. The BVH itself must stay on the GPU, so geometry is not fully out-of-core: the limit rises, it does not vanish.

**Done when:**
- a Geometry Nodes scatter of 10 M instances (a few tree meshes) exports in under 5 s and renders in RS and in RT at ≥ 30 fps while orbiting;
- an 8.4 M-triangle mesh reaches its first frame no slower than in Cycles (T-16: 8.15 s now against 1.32 s);
- a scene with 100 M triangles in proxies plus 40 GB of textures renders on the 24 GB card and matches the same scene rendered in memory, where that fits;
- earlier milestone tests pass as regressions;
- **RT parity (Captain's principle):** every new feature also works in RT, approximated if need be, and its RT image is compared with RS on the test scene, with the difference reported.

### Milestone 12 — Dispersion *(added: Captain, 2026-11-01; beyond-Cycles quality for RS)*
**Goal:** glass, gems and prisms split white light into colours.
- Spectral transport where it is needed: a path carries several wavelengths (hero-wavelength sampling) and splits to one wavelength only when it meets a dispersive interface, so scenes without dispersion keep their RGB speed.
- RGB colours and textures converted to smooth spectra and back, with no visible colour shift.
- Source: a Mirage material property, the Abbe number (`mirage_abbe`, default 0 = none), in a Mirage Dispersion panel; applies to refracting closures (Principled with transmission, Glass BSDF). Blender 5.2 and Cycles have no dispersion, so files from Cycles render as in Cycles (Captain, 2026-11-02: "Mirage material property"). Done 00e871e, export side.
- Shares its wavelengths with blenser's spectral lenses, so lens and scene dispersion are one spectral image.
- RT: three wavelengths as an approximation.

**Done when:** a prism and a diamond scene match the analytic spectral reference (refraction angle per wavelength from the Cauchy fit, colour spread from CIE 1931) within G1's tolerance, and agree with blenser's spectral lens path on the same glass; with Abbe 0 every scene renders exactly as before; non-dispersive scenes render unchanged (round-trip colour error ≤ 0.1 %) and at most 3 % slower; RT shows the same colour split, with its difference from RS reported.

### Milestone 13 — Sharp caustics *(added: Captain, 2026-11-01; design adopted from Corona's published caustics solver)*
**Goal:** focused light through glass and off mirrors (a lens focusing the sun, light through a water surface, a ring from a metal cup) converges in RS instead of staying as noise, with one switch and no tuning.

Design (after Šik and Křivánek, "Implementing One-Click Caustics in Corona Renderer", EG 2019):
1. **Photon merging into camera paths.** Each pass traces photons from the lights through specular chains and stores where they land; camera paths look them up at their diffuse hits. The photon estimate is combined with ordinary path tracing by multiple importance sampling, so it only takes over where path tracing is weak, and it converges as the gather radius shrinks over passes (progressive photon mapping). This also covers caustics seen indirectly, for example a pool floor seen through the water.
2. **Guided photons.** Photons are steered toward the parts of the scene the camera sees (Metropolis-style guidance, or a learned light-side distribution), so none are wasted on unseen areas.
3. **One switch.** Caustics: on or off. Where a region has no caustics the method costs nothing and behaves as if off.
4. **Control, as in Corona:** reflective caustics for all materials automatically, refractive caustics enabled per material; caustics off per light; caustics in their own render pass.
5. **Cycles compatibility:** MNEE only to honour Cycles' per-object and per-light Shadow Caustics flags, so scenes made for Cycles keep matching (RS matches Cycles by default).
6. **RT approximation:** caustic photons splatted into the radiance cache's hash grid each frame.
7. GPU path guiding stays a later investigation, no longer part of this milestone.

**Done when:** with only the Caustics switch on, a glass sphere under a point light and under the sun shows a focused caustic matching a long reference render within G1's tolerance; a swimming-pool scene's caustics, seen directly and through the water, converge visibly faster than plain path tracing at equal time; a caustic-free scene renders no slower with the switch on (≤ 3 %); the Shadow Caustics scene matches Cycles; the Caustics pass adds up with the rest to the beauty image; RT shows the caustics, with its difference from RS reported.

### NPR-2 — Painterly strokes *(direction set by the Captain, 2026-11-01; raised to run right after 11a)*
**Goal:** Mirage NPR renders surfaces as brush strokes. Each stroke is a flat facet with its own normal and a small colour shift, fixed to the object, and object silhouettes break up like paint. This works in the RS viewport, in RT and in F12.

**Source:** the stroke-normal design from the Captain's mNPR project (an EEVEE-based build, retired once NPR-2 was complete, T-72). Background: painted object-space normals (Cody Gindy's video) and Meier 1996, painterly rendering with particles.

**The mNPR algorithm, as given:** a screen-space pass between the G-buffer and lighting.
1. The world position P is divided by Size, so one grid unit is one stroke width.
2. Each cell of a 3D grid holds a hashed feature point and a hashed direction.
3. The nearest feature point under a stretched distance wins: along² / Stretch² + |perp|². The 27 cells around P are searched, and the winner's cell ID is the pixel's stroke.
4. The stroke normal is the average of 25 screen samples around the projected feature point. Only samples in the same stroke count.
5. The output normal is N = normalize(mix(N_pixel, N_stroke, Strength)).

mNPR lists three known weaknesses:
- strokes cut off when Stretch is above about 1.5;
- smooth patches where the feature point's projection misses the surface;
- only the first closure layer is changed.

**How Mirage does it instead.** Mirage is a ray tracer, so the stroke can be found at the hit point in object space, without screen samples:
- **Stroke ID at the hit.** In closest-hit, the object-space position goes through the same stretched cellular search. That makes strokes fixed to the object for rigid motion. For deforming meshes, the rest position (the original coordinates, as a vertex attribute) is exported and interpolated at the hit.
- **Stroke normal from the mesh, not the screen.** At export, every triangle's area-weighted normal is accumulated into a per-mesh table keyed by stroke ID (cell ID). This is the same idea as the node-group option's Accumulate Field. The kernel looks the normal up by ID, so the result is exact, stable between frames, and the same in every view. This removes weakness 2. Off-screen or hidden centres stop mattering.
- **Long strokes not cut off.** Either search ⌈Stretch⌉ cells along the dominant axis of the stroke direction, or put the stretch into the grid itself: an anisotropic grid per direction bucket. This removes weakness 1. The kernel cost must be measured.
- **All lobes.** The stroke normal replaces the shading normal before the BSDF is evaluated. Diffuse, specular and coat all see it, which removes weakness 3.
- **Colour per stroke.** A hash of the stroke ID shifts hue and brightness slightly, with controls for both amounts.
- **Silhouette break-up.** A post pass on the final image, using depth and object ID:
  - erode inward, where noise bites into the outline;
  - spill outward, where colour is pushed past the edge along noise, like a brush overshoot.

  The pass runs after accumulation and denoising. Mirage has no depth of field or motion blur pass to order it against, except through blenser lenses. Those lenses are in the camera, so the pass still sits at the end.
- **Settings:** Size, Stretch, Strength, Hue jitter, Value jitter, Rest position (on or off), Erode, Spill and Noise scale. All live in the existing NPR panel; per-material overrides come later.

**Decided (Captain, 2026-11-01):** strokes and toon bands are independent features, usable alone or combined: one NPR mode with two switches, Bands and Strokes. A test covers all three combinations.

**Decided (Captain, 2026-11-01): match mNPR's look**, so a .blend renders alike in both. That means:
- **Shared settings.** Mirage reads mNPR's own scene properties: `mnpr_use_strokes`, `mnpr_stroke_size` (0.1 m), `mnpr_stroke_stretch` (3), `mnpr_stroke_strength` (1), with the same defaults and meaning, and shows them in its panel. Mirage-only settings (hue and value jitter, erode, spill, rest position) default to off, so a file from mNPR looks the same.
- **The same strokes.** The stretched 3D Voronoi cell search (`mnpr::stroke::find_cell`, with its hash and per-cell random direction) is ported exactly, so both engines put the same strokes in the same places.
- **Anchor setting:** World (mNPR's behaviour today, the match mode) or Object (Mirage's fix for strokes that swim on moving objects). Default World until mNPR also anchors to objects, which mNPR lists as a planned change; then both switch together.
- **Allowed differences, only where mNPR has known weaknesses:** no cut-off strokes at screen edges or behind occluders, no smooth patches (normal from the mesh table, not screen samples), the stroke normal on every lobe. Each is reported as a side-by-side difference, not hidden.
- Changes in either engine's stroke look are made in both (coordinate with the mNPR session).

**Done when:**
1. A sphere and a character mesh show long, unbroken strokes at Stretch 3.
2. There are no smooth patches.
3. Strokes stay fixed to a moving and to a deforming object, with zero stroke-ID change on the surface between frames.
4. The silhouette erodes and spills.
4b. Match with mNPR: the same .blend with the same settings, Anchor World, renders the same stroke layout in mNPR and Mirage (side by side; stroke ID per pixel identical where both see the surface), with differences only at the listed mNPR weaknesses.
5. RT keeps ≥ 30 fps at 1080p with strokes on.
6. Bands only, Strokes only, and both together each render correctly.
6. NPR-1 regressions pass.

## Later / unscheduled
- Release packaging: trim the OSL DLLs, clean-room paper trail. Mirage is closed source (T-66), so not on Blender's Extensions platform, which accepts only GPL-compatible free software; release 0.7 goes to the private GitHub repo.
- Speed target (Captain 2026-11-04): 0.7 is faster than Cycles, time to equal error, on the same card (G2). Release 0.3 (b5c0227) stays a diagnostic. Current distance, 2080 Ti, 531b961: 2.20 times Cycles, the_shed 2.58 (results/2026-11-04-cycles-compare).
- Rename internal IDs to Mirage (Q2: Mirage is final): engine ID, DLL, add-on folder. Breaks render settings saved in existing .blend files, so it goes in before the release (T-45).
- Time-to-quality benchmark against Cycles, final version (T-12 tier 3, Q5): waits until the features are in (Captain, 2026-11-01).
- Light groups, cryptomatte, AO and shadow-catcher passes.
- NPR-3 (unscoped): per-material overrides, hatching, paper texture, ink lines, ID outlines, and a brush library (painted brush images shaping and texturing each NPR-2 stroke).

## Change log
| Date | Change | Reason |
| --- | --- | --- |
| 2026-11-01 | Roadmap file created from the plan doc and the build log | Planner role assigned |
| 2026-11-01 | NPR-1 recorded as done; NPR-2 added as unscoped | Mode built ahead of plan |
| 2026-11-01 | Hygiene block inserted before milestone 10 | Speed claims need git history and a benchmark |
| 2026-11-01 | Milestone 8.1 "RT converges when still" inserted ahead of 9 | Captain's feedback: a still RT view should keep accumulating |
| 2026-11-01 | Milestone 8.1 done; git in place | Mirage session report, results checked |
| 2026-11-01 | NPR-2 scoped as painterly strokes, adapted from mNPR's stroke-normal design to object space | Captain's NPR direction (pasted mNPR notes) |
| 2026-11-01 | Benchmark baseline added to milestone 10; 8.2 speed claim superseded | Quick benchmark: parity with Cycles |
| 2026-11-01 | Milestone 8.2 done | Mirage and Blenser sessions' reports, results checked |
| 2026-11-01 | Milestone 8.2 "blenser lenses in Mirage RS" inserted; RS-viewport OSL camera pulled forward from 9 | Captain: "integrate the lenses into the mirage rs" |
| 2026-11-01 | 8.1 rewritten: RT refines itself (uncapped history, edge-safe history, full resolution when still); handover to RS dropped | Captain: the handover misread the request; glossy noise and AA plateau in RT |
| 2026-11-01 | Milestone 9 done (commit b5c0227); 8.1 committed (fdb9542). Order from here: hygiene block, 10, 11, NPR-2 | Mirage session report, results checked; Captain confirmed: "yes, all milestones" |
| 2026-11-01 | NPR-2: bands and strokes independent, alone or combined; Mirage is the final name; public release planned, not yet; the benchmark waits until the features are in | Captain's answers to Q1 rest, Q2, Q4, Q5 |
| 2026-11-01 | Milestone 11 moved ahead of 10 | Captain: "Yes, 11 first"; the benchmark waits until the features are in, and 10 depends on it |
| 2026-11-01 | Milestone 11 split into 11a (materials and world) and 11b (scene features) | Captain: "Yes, split it"; 11 was 2–3× any earlier milestone |
| 2026-11-01 | Milestone 11c "Heavy scenes" added (scatter, proxies, out-of-core) | Captain: "Proxies, scatter for millions of instances, out-of-core GPU memory, what we need" |
| 2026-11-01 | Decals (Dekal integration, two phases) and clipper/section planes added to 11b | Captain: "Decal projector, clipper/section planes, we bring in Dekal from the other session" |
| 2026-11-01 | Milestone 9.1 "Lens look" added after 11a: glare and bloom from the aperture, baked lens mode; bladed apertures moved there from 11b | Captain: "Yes, plan both" (Unreal-style bloom and glare; a simple blenser-style lens that renders fast) |
| 2026-11-01 | Shed export speed (T-52, T-53) and an interim emitter cut (T-54) added to 11a; block-compressed textures added to 11c; light tree ranked first in 10 | Speed proposals from the shed measurements (Cheater session) |
| 2026-11-01 | Cycles integrator settings (T-55), persistent data (T-56) and Cycles-matching defaults (T-58) added to 11a; OptiX build flags (T-57) and an opt-in Fast preset added to 10 | Second batch of speed proposals (Cheater session), sent with the Captain's approval |
| 2026-11-01 | Mode principle applied: RS matches Cycles' settings by default with each value overridable (T-55); RS Fast preset replaced by an RT final-render mode in 10; RT parity added to the done-when of 11a–11c; T-42 raised into 11a | Captain: RS best quality, RT best speed with the same look, NPR creative; "Yes, apply all three"; "Mirage RS match Cycles by default, but have individual values that can be changed" |
| 2026-11-01 | Milestones 12 (dispersion) and 13 (sharp caustics) added after 11c, before 10; 11b volumes specified in detail (light shafts, emission, RT approximation) | Captain: "Dispersion and sharp caustics as milestones." and "how are volume lights done?" |
| 2026-11-01 | Milestone 13 redesigned after Corona's one-click caustics (photon merging into camera paths, guided photons, one switch, per-material and per-light control, Caustics pass); MNEE kept for Cycles' Shadow Caustics; path guiding dropped to later | Captain: "Yes, adopt it" |
| 2026-11-01 | NPR-2 moved from last to right after 11a | Captain: "can you give npr2 a higher priority?" |
| 2026-11-01 | NPR-2 matches mNPR's look: shared mnpr_* settings, exact port of the cell search, Anchor World/Object, differences only at mNPR's known weaknesses | Captain: "Yes, match mNPR" |
| 2026-11-02 | Milestone 11a done (f0111c6, pushed); NPR-2 next | Mirage session report; push verified |
| 2026-11-02 | NPR-2 committed (46fb361) with item 1 partly met and 4b untested; 9.1 next | Mirage session report; push verified |
| 2026-11-02 | 9.1 committed (606f413) with items 2 and 3 partly met (T-68, T-69); after the 06:00 GPU curfew: CPU-only work | Mirage session report; push verified |
| 2026-11-02 | 11b started: holdout, ray visibility, camera motion blur, section planes, light linking done; rest waits for GPU | Mirage session report; pushes verified |
| 2026-11-02 | Milestone 12 corrected: Blender 5.2 and Cycles have no Dispersion input; source is a Mirage material property (Abbe number); done-when against the analytic reference instead of Cycles | Captain: "Mirage material property"; my earlier spec said "as in Cycles" in error |
| 2026-11-02 | Brush library added to NPR-3 (unscheduled) | Captain: "yes" to using painted brush strokes in the NPR shader |
| 2026-11-02 | Release 0.8 defined: finish 11b, 11c, 12, NPR-2, 9.1, then the release block (rename, OSL trim, manifest, licence); 13 and 10 move to 0.9; nothing published without the Captain's word | Captain: "finish all incomplete features and then prepare a release on github mirage 0.8", scope "Only started milestones" |
| 2026-11-02 | First release renamed 0.7 and 11c (heavy scenes) postponed to after it: 0.7 = finish 11b, 12, NPR-2, 9.1, then the release block; after 0.7: 11c, 13, 10. T-53 (shed export speed) stays in 0.7 as an 11a item | Captain: "let's postpone the heavy scene features to after the release and make it a 0.7 release" |
| 2026-11-02 | 11b RT volume grid dropped: RT path-traces media | Froxel grid measured equal speed, worse error (shaft 11.0 % vs 17.6 % after 64 frames but ratio 1.15; 14-27 % dark with bounces); planner decision on the session's recommendation |
| 2026-11-03 | Milestone 12 done (RT blue aff00a8); T-59 cut the path cost by 63 % (registers, feature specialisation, background compile); 0.7 order from here: roulette decision, T-53, NPR-2, T-72, T-65, T-64, T-62, T-68, release block; T-70's RT dark bias closed as plausible | Planner, after the T-59 and T-78 measurements |
| 2026-11-03 | Speed first, plausible look: G1 loosened to mean within 2 % and no visible artefacts; "match Cycles" limited to T-55's integrator values; T-48 closed as plausible, T-76 parked, T-59 profiling and T-78 (benchmark, time the 11b kernel changes, A/B per kernel change) added to 0.7 ahead of the rest | Captain: "mirage needs to be faster and look plausible"; "i ment only those values we talked about at that moment. not in general." |
| 2026-11-03 | Releases 0.3 (b5c0227, before the slowdown and the match-Cycles order) and 0.5 (2a116d1, end of 11-02) cut from history as private pre-releases; 0.3 is 0.7's speed reference; 0.7 work now leads with speed | Captain: "make a release 0.3 and a 0.5 and then work towards the 0.7 optimizing speed"; 0.5 cut chosen by the Captain |
| 2026-11-04 | 0.7's speed gate is faster than Cycles, not 'no slower than 0.3'; release 0.4 added: 0.3 with only the materials fixed (T-83); all releases stay private | Captain: "speed target is faster than cycles, keep everything private for now. make a 0.4 based on 0.3 where nothing is changed, but the  materials are fixed." |
| 2026-11-02 | Mirage closed source; mNPR removed after NPR-2 (T-72); Cycles-port audit (T-71) | Captain: "mnpr will never be shipped, delete it, once it is part of mirage. mirage should be closed source." |
