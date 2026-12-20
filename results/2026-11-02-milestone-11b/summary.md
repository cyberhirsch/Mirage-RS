# Milestone 11b: scene features, progress (2026-11-02, stopped at the 06:00 GPU curfew)

All comparisons against Cycles use the two-seed criterion: Mirage's block error against
Cycles seed 1 must be at most 1.3 × (seed 2 against seed 1) + 0.002.

| Feature | Test | Result |
|---|---|---|
| Holdout (material, object, collection) and ray visibility (camera, shadow, glossy), RGBA | `holdout_test.py`, 256 spp | RGBA block error 0.0024 (seeds 0.0023); alpha identical. PASS |
| Camera motion blur (Render > Motion Blur, shutter and position) | `motion_blur_test.py` | slide 0.061 % (seeds 0.056 %); slide + turn 0.050 % (seeds 0.051 %). PASS |
| Section planes (empties with Mirage Section Plane, up to 4, RS and RT) | `section_test.py`, against Cycles on bisected meshes | 0.191 % (seeds 0.068 %, limit 0.288 %). PASS. RT vs RS 0.121 % |
| Light linking (receiver collection, Include and Exclude, RS, RT and ReSTIR) | `light_link_test.py`, 256 spp | ratio 0.9997 0.9998 0.9998, block error 0.205 % (seeds 0.165 %). PASS. RT vs RS 0.944 % at 64 frames, no denoiser (the same scene unlinked: 1.385 %) |

Regressions after light linking (05:48): holdout, section and motion blur tests pass again;
RT parity world 0.041 %, bump 0.071 % (unchanged).

Commits: ccf010e (holdout, camera motion blur), 2fd3945 (section planes), ba87807 (light linking).

## Not done

- Object motion blur (needs OptiX motion transforms and the ray time in every trace).
- Shadow linking (blocker collection).
- Volumes: homogeneous and VDB, next-event estimation in the medium, equiangular sampling,
  emissive volumes, RT approximation. The shed with fog therefore does not match Cycles yet.
- True displacement; adaptive subdivision.
- Hair curves; point clouds.
- Dekal decals, phases 1 and 2.
- Section caps, per-object sections, section boxes.
- Light linking on emissive meshes (only lamp objects are linked).
