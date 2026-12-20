# Mirage (Mirage) — product requirements

Owner of this file: the planner session. Changes come from the Captain's feedback; implementation sessions read it, they do not edit it.
Last updated: 2026-11-01.

Related: [roadmap.md](roadmap.md) (order and state of milestones), [features.md](features.md) (feature inventory), [task.md](task.md) (concrete work and feedback inbox).
Evidence of what is built: the *Mirage build log* doc (https://claude.ai/artifact/E9fBCxhVszAHf6YhHiAhZo) and `results/<date>-<topic>/`.

## 1. What it is

A GPU render engine for Blender, shown in Blender as **Mirage**, built internally as **Mirage**. A Python `RenderEngine` add-on drives a C++/CUDA core that traces rays with OptiX. NVIDIA RTX only.

One engine, three modes, chosen at the top of Render Properties:

| Mode | Purpose | Viewport | F12 |
| --- | --- | --- | --- |
| Mirage RS | Reference path tracing | Progressive, converges to the F12 image | Path tracer |
| Mirage RT | Real time | One path per pixel, ReSTIR, radiance cache, temporal denoise, 30 fps at 1080p | Path tracer |
| Mirage NPR | Non-photorealistic | Toon bands, outlines | Toon shading |

**Principle (the Captain, 2026-11-01):** Mirage RS provides the best visual quality; Mirage RT the best speed, with a good approximation of the same look; Mirage NPR is creative. Decision rules that follow from it:
- **Mirage must be faster than Cycles and look plausible** (the Captain, 2026-11-03: "mirage needs to be faster and look plausible"). Speed comes first; the Cycles comparison checks plausibility, it is not a target to copy.
- RS takes Cycles' values for the integrator settings by default (bounce limits, Clamp Direct/Indirect, Filter Glossy, caustics switches, light threshold, Simplify texture limit; T-55), each overridable in Mirage. That is the whole of the "match Cycles by default" rule (Captain, 2026-11-03: it meant only those values). Mirage's sampling methods are its own: it does not port Cycles' internal heuristics unless that is the fastest way to a plausible image.
- Under clamping the image depends on the method; a small measured difference from Cycles is accepted there rather than paid for with speed.
- Every kernel change is timed against the previous version; a change that is slower must be faster to equal quality or be off by default.
- Every comparison image carries its render time and graphics card burned into the picture (plus engine and commit), and is kept in `results/` with its report, committed, for later comparison.
- Approximations belong in RT. Every feature that reaches RS also reaches RT, approximated if need be, so a scene looks the same in both; the difference between them is measured.
- NPR is judged by look and control, not by error against a reference.

## 2. Users and use

- **Primary user:** the Captain, as artist and lecturer, on an RTX 3090 workstation with Blender 5.2.
- **Use cases:**
  1. Final frames and animations that match Cycles, faster.
  2. Look development in a viewport that answers within about 35 ms of an edit.
  3. Interactive presentation and review at 30 fps (RT).
  4. Custom lens work: Blender's OSL camera shaders, in F12 and later in real time.
  5. Stylised (toon) renders from the same scene without re-authoring materials.
  6. Batch and farm rendering from the command line.

## 3. Goals

| ID | Goal | Measure |
| --- | --- | --- |
| G1 | Plausible: looks like Cycles on supported features | Mean ratio within 2 % per channel on the test scenes, and no visible artefact (leak, firefly, missing feature) side by side. The noise-level block-error criterion is a diagnostic, no longer a gate (2026-11-03) |
| G2 | **Fast to final (first priority, 2026-11-03)** | Time to equal error below Cycles. **Release 0.7 must meet this (Captain 2026-11-04).** Status 2026-11-04, same 2080 Ti, 531b961: 2.20 times Cycles by time x error, the_shed 2.58 times in time (results/2026-11-04-cycles-compare). **Status 2026-11-03 (3090, 9b566fa, results/2026-11-03-benchmark):** not met. Plain, time to 1 %: Mirage 0.3-0.6× Cycles' speed (Cornell 2.48 s vs 0.71 s, materials 3.68 vs 1.31, sky 17.35 vs 6.59, lens 30.48 vs 19.56, heavy 14.19 vs 5.72); adaptive about parity (0.8-1.3×); Mirage 2.5-4.7× slower than itself on 11-01, Cycles unchanged; Cycles ports explain at most ~12 % (T-78), the rest is T-59. Earlier on the test scenes. **Status 2026-11-01:** each renderer's best configuration against the other's at 0.5 % error: 1.0–1.75× (sky 1.75, Cornell 1.3, heavy 1.2, materials and lens 1.0). A small lead at best. Noise per sample equal to Cycles, about 20 % worse on the materials scene |
| G3 | Interactive | First viewport frame ≤ 50 ms after an edit; RT ≥ 30 fps at 1920×1080 while orbiting |
| G4 | Honest about gaps | Unsupported nodes render magenta or warn by name; nothing silently wrong |
| G5 | Drop-in | Existing Cycles scenes render without changes for the supported subset; OSL cameras behave as in Cycles |

## 4. Non-goals (for now)

- AMD, Intel or Apple GPUs; CPU rendering.
- Replacing Cycles feature for feature before the speed pass (milestone 10). Breadth comes in milestone 11.
- Network or distributed rendering inside the engine (SheepIt and the command line cover it).
- Any use of `Functional Specification.docx` or `docs/` (clean room; see §7).

## 5. Requirements

### 5.1 Rendering (RS and F12)
- R1 Principled BSDF subset: diffuse, dielectric specular, metal, rough glass, emission; image textures; emissive meshes; MIS. **Met.**
- R2 Lights: point, spot, sun, area (all shapes), HDRI world with importance sampling. **Met**, with open measurement items (spot falloff, Spread, Normalize off).
- R3 Principled completeness: coat, sheen, subsurface, anisotropy, alpha, normal and bump maps. **Not met** (milestone 11, partly earlier: see roadmap).
- R4 World nodes beyond Background + Environment Texture + Mapping. **Not met.**
- R20 Beyond Cycles in RS: dispersion (milestone 12) and sharp caustics that converge (milestone 13). **Not met.**
- R5 Adaptive sampling with Cycles' threshold semantics, OptiX denoiser, standard passes. **Met.**

### 5.2 Interaction
- R6 Progressive viewport with incremental depsgraph export. **Met.**
- R7 Viewport off Blender's main thread; CUDA–OpenGL interop instead of the Python texture upload. **Not met.**

### 5.3 Real time (RT)
- R8 ≥ 30 fps at 1080p, still or orbiting. **Met** (32 fps in a window).
- R9 ≥ 30 fps with moving objects and deforming meshes. **Not met** (26.5 and 10 fps).
- R10 OSL lenses in RT with motion vectors. **Met** (milestone 9): 40–45 fps at 1080p, orbit error equal to perspective; open: temporal denoiser through blenser lenses (T-43).
- R18 RT refines when nothing changes. While the camera and scene stay the same, every new RT frame improves the image, as RS does: glossy noise keeps falling and anti-aliasing keeps improving. Any change returns to normal real-time behaviour on the next frame. **Met** (milestone 8.1): a still view keeps refining and passes RS at equal time; leaving still mode shows a 2.3 % brightness step (T-42).

### 5.4 Cameras
- R11 OSL camera shaders compiled to PTX, matching Cycles in F12. **Met.**
- R12 Custom cameras shown correctly in the viewport; bladed apertures; camera motion blur. **Partly met**: RS viewport done (8.2); bladed apertures work through blenser's lens shaders; RT viewport done (9); motion blur not done.
- R19 blenser's lens library renders in Mirage, matching Cycles. **Met** (8.2).

### 5.5 NPR
- R13 Toon shading with N bands, shadows on/off, specular, fill, outlines from depth and crease angle. **First version built and tested** (2026-11-01).
- R14 NPR-2 painterly strokes: flat per-stroke normals from an anisotropic cellular pattern in object space; per-stroke colour shift; strokes fixed to moving and deforming objects; silhouette erode and spill. Works in RS, RT and F12. **Not met** (roadmap NPR-2).

### 5.6 Production
- R15 Command-line and animation rendering. **Met.**
- R16 Installable add-on package (manifest, DLLs, OSL tool trimmed). **Partly**: the OSL tool ships 209 MB.
- R17 Version control. **Met**: git, first commit cb9bd05.

## 6. Quality bar

- Every milestone ends with something rendered in Blender and a test script whose outputs land in `results/<date>-<topic>/`.
- Each new feature has a Cycles comparison or an analytic test (white furnace); earlier milestone tests rerun as regressions.
- Measurements are reported as numbers with the noise floor beside them.

## 7. Constraints

- Hardware: RTX 3090 24 GB, shared with other agents and the user; heavy jobs check free resources first and run one at a time.
- Toolchain: CUDA 12.9.1, OptiX 9.0, MSVC 14.44, Blender 5.2, OSL 1.15.3 built in `external/`.
- Clean room: `Functional Specification.docx` and `docs/` were reconstructed from a commercial binary. They are not read, and no output goes into `docs/`.
- No AI attribution in commits, docs or file headers.

## 8. Open questions for the Captain

| ID | Question | Why it matters |
| --- | --- | --- |
| Q1 | ~~What should NPR become?~~ **Answered 2026-11-01: painterly brush strokes** (mNPR's design). Strokes and toon bands are independent features, alone or combined (2026-11-01). Mirage matches mNPR's look (shared settings, same strokes; 2026-11-01) | Sets R14 and the NPR-2 scope |
| Q2 | ~~Is the product name Mirage final?~~ **Answered 2026-11-01: yes.** Internal names follow before the release (T-45) | Renaming the engine ID breaks saved .blend settings; better early |
| Q3 | ~~Which matters more after milestone 9?~~ **Settled 2026-11-01:** "do all milestones" in roadmap order, speed first | The plan's order is speed first; breadth items such as normal maps may be wanted sooner |
| Q4 | ~~Is a public release intended?~~ **Answered 2026-11-01: planned, not yet.** Channel, licence and date still open | Decides licence, packaging, OSL DLL trimming and the clean-room paper trail |
| Q5 | Which reference scenes define "faster than Cycles" (G2)? **Deferred 2026-11-01:** benchmarking waits until the features are in | Without fixed scenes the benchmark cannot be written |
