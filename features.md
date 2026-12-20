# Mirage (Mirage) — features

Inventory of every feature, built or wanted. Owned by the planner session; updated from the Captain's feedback and the build log.
Last updated: 2026-12-20.

Status: **Done** (tested, results saved) · **Partial** (works with known gaps) · **Planned** (on the roadmap) · **Idea** (not scheduled; needs the Captain's yes).
Milestone numbers refer to [roadmap.md](roadmap.md).

## Core and integration

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| RenderEngine add-on, C ABI DLL via ctypes, PTX kernels | Done | 1 | |
| One GAS per mesh, one IAS; instancing | Done | 1, 4 | 900-instance test matches Cycles |
| Mesh and texture cache across renders (content digest) | Done | 4 | Cached frame equals fresh render bit for bit; still reads every mesh through Python to compute the digest |
| Persistent data across F12 renders (skip unchanged objects, like Cycles' Persistent Data) | Done | 11a | T-56, uncommitted: second F12 of the shed exports in 1.6-1.9 s (was 27 s) |
| Incremental export from depsgraph updates | Done | 5 | 4–9 ms per edit |
| GAS refit for deforming meshes, IAS refit | Done | 8 | Refit equals rebuild |
| Separate sessions for viewport and F12 | Done | 5 | Costs a second geometry copy on the GPU |
| Scatter: millions of instances (bulk instance read, GPU instance BVH) | Planned | 11c | 900 instances tested today |
| Fast bulk mesh read (no per-vertex Python) | In progress | 11a | T-53: shed export 92.5 s -> 22.4 s cold, 3.1 s warm; target < 16 s |
| Proxies: mesh files loaded by the core from disk (own format, Alembic, USD) | Planned | 11c | Also the first step to the standalone renderer |
| Out-of-core textures (tiles and mips on demand, fixed GPU cache) | Planned | 11c | |
| Geometry memory: compaction, quantization, attributes in host memory | Planned | 11c | BVH stays on the GPU |
| Viewport rendering off the main thread | Planned | 10 | Holds the UI up to 50 ms per redraw now |
| CUDA–OpenGL interop for display | Planned | 10 | Python texture upload costs 7–9 ms per frame |
| Point splat pass: billions of points (whitewater, foam, spray) composited into the normal image, limited shading | Done (first build, 7e3793b) | — | Captain 2026-11-21: "render billions of dots into the normal image for whitewater and foam, with limited shading". Design: compute splat beside the path tracer, no BVH; nearest point per pixel by 64-bit atomic min; depth-tested against the first hit and composited before the denoiser, kept out of its albedo guide; sun plus world SH, shadow from a shadow map or one ray per cell, constant albedo; opacity accumulated per pixel; motion blur and depth of field by per-sample jitter; points streamed in chunks (1e9 x 16 B = 16 GB, over 11 GB); the core reads whitewater caches directly. Limits: not in reflections or refractions, casts no light. Today points export as 20-80-triangle icospheres (addon/mirage/curves.py:250). Tasks T-94, T-95. Built 2026-11-21/22: Morton-sorted 8 B points, 16 samples per chunk read, direct light plus ambient x AO (Captain's choice), AO and light visibility from hashed grids; 2080 Ti: 1.87 ms per sample per 100 M, +13 % render time; bit-equal in any order. Open: T-98 |
| Version control (git) | Done | — | First commit cb9bd05; private GitHub repo cyberhirsch/Mirage |

## Sampling and integration

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| Megakernel path tracer, NEE, Russian roulette | Done | 2 | |
| MIS (power heuristic) | Done | 3 | |
| Owen-scrambled Sobol sampler | Done | 3 | Veach noise 0.28× of the old sampler; the benchmark shows noise per sample equal to Cycles' (materials about 20 % worse) |
| Adaptive sampling (Cycles metric) | Done | 6 | Stops at 793 spp where Cycles stops at 786; on by default like Cycles (T-58, uncommitted) |
| Cycles integrator settings: per-type bounces, clamping, Filter Glossy, caustics switches, light threshold, Simplify texture limit. Follow the scene's Cycles values by default, each overridable in Mirage | Done | 11a | T-55, uncommitted; Transparent Max = 1 still differs from Cycles |
| RT final render (F12 and animation through the RT pipeline) | Planned | 10 | Replaces the RS Fast preset; RS stays the quality path |
| Light tree / many-light sampling | Planned | 10 | Linear CDF today; first in milestone 10. Interim cut of low-power emitters in 11a (T-54) |
| Block-compressed GPU textures (BC1/3/4/6H), opt-in | Planned | 11c | 4–8× less texture memory |
| Texture read as bytes; atlas cache across renders | Done | 11a | T-52, uncommitted: textures on a second export 25 s -> 0.27 s |
| Wavefront path tracer | Idea | 10 | Only if profiling demands |

## Materials

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| Diffuse, GGX specular layer, metal, rough glass, emission | Done | 3 | All pass the white furnace; glass matches Cycles over IOR 1.0-2.4 and roughness 0-0.8 (8c01326, ed11f87) |
| Energy compensation tables (GPU-built) | Done | 3 | Glass at roughness 1 reads −0.74 % |
| Image textures (Repeat, Clip, Extend) | Done | 3 | Mirror renders as Repeat |
| UDIM tiled images | Done | 11a | Padded atlas (T-46, 1265a12) |
| Noise (3D fBm), Gradient, Fresnel, Object Info, Camera Data, Color Attribute, Light Path Ray Length | Done | 11a | T-46 (1265a12); Object Info Random matches Cycles exactly |
| View-layer Material Override | Done | 11a | T-46 (1265a12) |
| Emissive meshes as lights | Done | 3 | |
| Normal and bump maps | Done | 11a | T-47, uncommitted: bump shadowing term as Cycles |
| Alpha / transparency | Done | 11a | Uncommitted; Cycles' association rules per colour space and alpha mode. Leftovers: invalid premultiplied bytes, float images tagged sRGB |
| Coat, sheen, anisotropy | Done | 11a | Uncommitted; layers_test 7 spheres pass. Open: sheen roughness < 0.1 (T-64), Coat Normal, glass anisotropy (T-65) |
| Subsurface scattering | Done | 11a | Uncommitted; random walk ported from Cycles, sss_test 0.254 % vs 0.246 %. Burley rendered as random walk (T-65) |
| Shader-graph compiler (Mix, Math, ColorRamp, procedural textures) | In progress | 11a | The most essential gap: almost every downloaded material needs it. 7 nodes for the shed (T-46); since then Geometry, Layer Weight, White Noise, Checker, Brick, Magic, Wave, Voronoi (ported from Cycles, Apache-2.0: T-63) |
| Unsupported nodes and inputs named in a warning (not only magenta); ignored Principled inputs (coat, sheen, …) reported | Planned | 11a | PRD G4; T-50 |
| Volumes: absorption, scattering, emission (blackbody); light shafts with equiangular sampling; emissive volumes lighting surfaces | Partial | 11b | Homogeneous (08e8508) and node-driven heterogeneous media (b661961) match Cycles: 8 cases incl. camera inside a medium. VDB grids (ed11f87, 6601afd): grid, scaled and colour cases match Cycles (0.9998-1.0003), attribute 1.002. Blackbody from temperature and the Blackbody node (d171d2c) match Cycles, RT 1.0000. Not covered: modifier/GN grids, Volume without material. Light shafts with equiangular sampling for point, spot and area lights, Volume Sampling setting honoured (03b406f): pass Cycles, RT 0.997. Emissive volumes lighting surfaces (85992b7): fire cases match Cycles (VDB fire 4.1x Cycles' time warm on the 2080 Ti, T-74). Open: nested media. RT path-traces media (froxel grid measured and dropped) |
| Dispersion (spectral hero-wavelength paths; Abbe number as a Mirage material property, since Blender and Cycles have none) | Done | 12 | RS matches the analytic prism and diamond (2a116d1; SF11 0.621 % vs 0.555 %, diamond 2.166 % vs 1.881 %), Abbe 0 exact, non-dispersive scenes not slower (2080 Ti). RT samples wavelengths as RS with non-negative weights (aff00a8): blue restored, the spectrum looks the same side by side (RT/RS signed 1.003 / 0.902 / 1.415; the signed RS image has no displayable reference, judged plausible by eye), no speed cost. Note: the diamond case's block error (2.19 % vs 1.33 %) fails the old noise criterion since 9b566fa; diagnostic only under the plausibility rule |
| Sharp caustics: one switch; photon merging into camera paths with guided photons (Corona's design); per-material and per-light control; Caustics pass; MNEE for Cycles' Shadow Caustics | Planned | 13 | Caustic switches and clamping from Cycles: T-55 |
| Hair curves | Done | 11b | Native OptiX curves in the scene's shape (adeff3c): Rounded Ribbons (Cycles' ribbon intersection) and 3D Curves (round Catmull-Rom); every case within Cycles' noise; RT uses native curves too (as fast as tubes). Curves Info node matches Cycles (T-73, c12703a) |
| Displacement (true, not bump) | Done | 11b | b371733: Displacement Only and Displacement and Bump match Cycles; RT/RS 1.0000. Micro-displacement remains an idea |
| Holdout, object ray visibility (camera, shadow, glossy), light linking | Partial | 11b | Holdout, ray visibility (ccf010e) and light linking by receiver collection (ba87807) and shadow linking by blocker collection (f82ce1f; 0.179 % vs 0.186 % expected) pass Cycles. Open: linking on emissive meshes |
| Point clouds | Done | 11b | Spheres (8c7c00b), pass Cycles |
| Decals via Dekal: compatibility (node graph), then native projection | Done | 11b | Phase 1 (f5bb7de) and phase 2 (a164d5f): native projection matches Cycles (block error 0.339 % vs 0.285 %), RT/RS 0.9999. Decal count (ffbcd11): Mirage renders all 2,304 decals on one receiver in 2.9 s; Cycles keeps Dekal's budget of 102, and with the budget lifted 1,024 decals did not finish in 20 min. Open: local re-time (14.5 s vs Cycles 12.4 s, GPU shared); height under true displacement; layer factors other than 0/1 |
| Clipper / section planes (cutaways, optional cap colour) | Done | 11b | Planes in RS and RT (2fd3945); caps pass Cycles, RT 0.9993-1.0000 (8c7c00b); boxes (f0425bf): Keep Inside and Cut Inside, up to 4, caps trimmed per face, match Cycles' Exact Boolean (0.042 % vs 0.039 %, 0.006 % vs 0.004 %), RT 0.046 % |

## Lights and world

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| Point, spot, sun, area (square, rectangle, disc, ellipse) | Done | 2 | Units measured in Cycles |
| Spot cone falloff measured off-axis | Partial | — | Task T-20 |
| Area Spread < 180°, Normalize off | Partial | — | Tasks T-21, T-22 |
| HDRI environment, importance-sampled, Mapping rotation | Done | 4 | |
| Sky Texture, gradients, Mix, Light Path in world | Planned | 11a | Render magenta today |
| Mirror Ball projection | Planned | 11a | Read as equirectangular |

## Cameras

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| Perspective, orthographic, shift, sensor fit | Done | 1 | From `view_frame` |
| Depth of field (thin lens) | Done | 7 | Through OSL camera attributes |
| OSL camera shaders, F12 | Done | 7 | Basic, advanced, cubemap match Cycles |
| OSL camera in viewport camera view (RS and RT) | Done | 8.2, 9 | RS converges to F12; RT since 9 |
| blenser lens library (1,295 real lenses) in Mirage RS | Done | 8.2 | 30/30 match Cycles; speed equal to Cycles at 960×600 (benchmark; the earlier 3.4× was overhead) |
| OSL `texture()` for camera shaders (blenser dirt maps) | Done | 8.2 | No mip-mapping; matches Cycles at width 0 |
| Compiled lens PTX cache on disk | Done | 8.2 | Median cold compile 0.59 s |
| OSL lenses in RT (baked inverse, motion vectors) | Done | 9 | 512² chief-ray table + octahedral inverse, Newton reprojection; folding lenses fall back. blenser lenses: temporal denoiser weak (T-43), still view 7–8 fps (T-44) |
| Bladed apertures (plain camera, from Blender's aperture settings) | Planned | 9.1 | Available through blenser lenses (8.2) |
| Baked lens mode (Full / Baked / Auto): real-lens distortion, vignetting, CA, bokeh from the milestone 9 bake | Planned | 9.1 | Fixes T-43 and T-44 for viewport and RT |
| Camera and object motion blur | Done | 11b | Camera (ccf010e) and object motion blur (90b1858): slide, turn, spin, scale at shutter 1.0 and 0.5 match Cycles 1.0000. RT parity not reported |

## Output

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| OptiX denoiser (albedo and normal guides) | Done | 6 | 2.1–3.9× lower error |
| Passes: Combined, Depth, Normal, Denoising Albedo/Normal, Noisy, Sample Count | Done | 6 | Sample Count stores raw counts, Cycles a fraction |
| Light groups, cryptomatte, AO, shadow catcher | Idea | — | Needs the Captain's yes |
| Diffuse / glossy / transmission / emission component passes, shader AOVs | Idea | — | Added 2026-11-01; compositing workflows need them |
| Animation and command-line rendering | Done | 6 | `scripts/mirage_cli.py` |
| Progressive denoise preview during F12 | Idea | — | Denoiser runs once at the end |
| Glare and bloom from the aperture's diffraction pattern (FFT convolution), live in RT, RS and F12; Glare pass | Planned | 9.1 | Today: compositor Glare node or blenser Ghosts & Glow |
| Esc stops a final render | Partial | 5 | Coded, not tested |

## Real time (Mirage RT)

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| ReSTIR DI (temporal and spatial reuse) | Done | 8 | 4× lower single-frame noise, unbiased within 0.1 % |
| World-space radiance cache | Done | 8 | |
| Reprojected 32-frame history | Done | 8 | Background keeps no history while moving since 9 (fixed an HDR sun halo, +1.9 %) |
| OptiX temporal denoiser, 2× upscaling | Done | 8 | 32 fps at 1080p in a window |
| Viewport header popover | Done | 8 | |
| RT refines when still: uncapped history, edge-safe history, full resolution when still | Done | 8.1 | Cache and ReSTIR switch off after 32 still frames; orbit brightness step 0.86 % (T-42, uncommitted; was 2.3-3 %) |
| Pairwise-MIS ReSTIR (unbiased visibility reuse) | Planned | 10 | |
| Jittered half-size samples for upscale mode | Planned | 10 | Fixes jagged silhouettes |
| Transform-only export path; fast mesh read | Planned | 10 | Moving objects 26.5 fps, deforming 10 fps |
| DLSS through a Vulkan island | Idea | 10 | Plan lists it as optional |

## Mirage NPR

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| Mode switch RS / RT / NPR | Done | — | Render Properties and viewport |
| Toon bands (count), shadows on/off, fill, specular | Done | NPR-1 | `scripts/npr_test.py`, results/2026-11-01-mirage-npr |
| Outlines from depth and crease angle, width, colour | Done | NPR-1 | 1.4–1.8 % outline pixels on the test scenes |
| NPR in F12 | Done | NPR-1 | |
| Painterly stroke normals (anisotropic cellular strokes, flat facet per stroke) | Planned | NPR-2 | From mNPR's design, moved to object space; stroke normal accumulated per mesh at export |
| Long strokes without cut-off (search along the stretch) | Planned | NPR-2 | mNPR weakness 1 |
| No smooth patches (normal from the mesh, not screen samples) | Planned | NPR-2 | mNPR weakness 2 |
| Stroke normal on every BSDF lobe | Planned | NPR-2 | mNPR weakness 3 |
| Strokes fixed to objects (object space; rest position for deforming meshes) | Planned | NPR-2 | |
| Colour per stroke (hue and value jitter) | Planned | NPR-2 | |
| Silhouette break-up: erode inward, spill outward | Planned | NPR-2 | Post pass on depth and object ID |
| Per-material NPR overrides | Idea | NPR-3 | |
| Hatching, paper texture, ink line styles | Idea | NPR-3 | |
| Brush library: painted brush images shape each stroke (alpha along/across the stroke), ink density as relief on the stroke normal, random brush per stroke with flip and stretch | Idea | NPR-3 | Captain 2026-11-02. First set: 5 strokes, horizontal, transparent, in the Captain's Downloads/strokes (*_alpha.png); AI-generated (Gemini), record the source in the release notes |
| Object-ID / material-ID outlines | Idea | NPR-3 | |

## Distribution

| Feature | Status | MS | Notes |
| --- | --- | --- | --- |
| Blender extension manifest | Partial | — | `blender_manifest.toml` exists |
| Trim OSL tool (209 MB of DLLs) | Planned | — | Task T-30 |
| Rename internal IDs to Mirage | Planned | release | Q2 answered: Mirage is final. Task T-45 |
| Public release | Planned | release | 0.7 first release, on the private GitHub repo, binaries only. Closed source (Captain 2026-11-02, T-66); Apache notices for Cycles ports and libraries shipped |

## Ideas inbox

New ideas land here first, one line each with the date and source, before they are sorted into a table above.

| Date | Idea | Source |
| --- | --- | --- |
| 2026-11-01 | **Standalone renderer, no Blender needed:** USD scene loader; UsdPreviewSurface or MaterialX mapped onto the Principled subset; a `mirage scene.usd -o out.exr` command-line program; optionally a Hydra render delegate for Houdini Solaris and USD viewers. The core DLL's C interface already has no dependence on Blender. Size estimate: about one milestone, comparable to milestone 4 | Captain's question "would it work standalone?" |
| 2026-11-01 | Micro-displacement (adaptive subdivision); milestone 11 plans only plain displacement | Captain asked |
