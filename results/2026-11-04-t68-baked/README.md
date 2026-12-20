# T-68: Baked lens against Full

scripts/lens_baked_test.py, five lenses, 128 spp, RTX 3090. Before 3 of 10, after 10 of 10.

Three causes in the bake, each found by a run:
- Vignetting bias: a regular 16 x 16 lens grid. The lens shader's "per-pixel" shift floors a raster position in
  0..1, so it is constant, and a clipped pupil radius can only take 1/16 steps of the grid's rings. Panasonic white
  world, Baked / Full 1.058 at any spp with the grid; centre 1.0004 with Sobol. Now Sobol, shifted per vertex.
- Blur patches in focus (nikon_before_grid.png): the rays' narrowest point, which lateral colour pulls towards the
  lens. Nikon's table had 1.39 m at the centre and 80 % of vertices at infinity. Now slope against offset in the pupil.
- Vignetting mottling: a random wavelength per sample, 1.04 % std on Panasonic at 512 spp. Host smoothing brings it
  to 0.41 %, measured before the smoothing was narrowed at the film edge.

The distortion check changed: only tiles with structure in both directions count. Along an edge or gradient no shift
can be measured, and Full against Full read 8.65 px on Agfa there. The log gives the 95th over all tiles as well.

Bokeh is not a checked criterion: correlation 0.76 to 0.90, energy 0.95 to 1.11.
Images carry the commit they were built on, with +MOD: the change itself, before committing.

## Aperture from the lens

A table per coarse film vertex (32 x 32): how far the samples that get through reach from the chief ray, at 64 angles.
A disk sample is stretched to it, so blades and cat's eyes come from the lens, not from the camera's settings.
Check: Panasonic, five blades, spots stacked, 512 spp: overlap with Full 0.947, with Baked mirrored 0.787 (aperture_stack.png).
11 of 11 checks. Real time drops the area weight: with it Blenser's temporal error was 24.24 %, without 21.76 %, before
the table 21.36 %. Real time's motion check fails as on 2026-11-02 (realtime_motion.log).

## Controls (scripts/lens_baked_controls.py, control_*.log)

Distortion, plain: 8 of 10 by the check with every tile, 10 of 10 with the 0.02 tile selection; 0.02 was set after the failures.
Full against Full on the counted tiles, 95th: at 128 spp Agfa 0.308, Nikon 0.187, Zeiss 0.149, Panasonic 4.073, Schneider 5.115 px,
so the control fails on two lenses at the test's 128 spp. At 1024 spp 0.109, 0.032, 0.037, 0.055, 0.183, all under 0.5;
Full against Baked there 0.043, 0.033, 0.049, 0.046, 0.090.
Largest shifts: Agfa 3.75 px at 128 spp is 0.05 at 1024 on that tile. Schneider (0,160) reads 15.65, 9.68, then 0.17 px at 128, 1024 and
4096 spp, Full against Full 4.93 then 0.21: a nearly flat tile with one edge, noise lifting it over the threshold. Not a displacement.
Mottling, committed code, 512 spp, std: 0.341, 0.593, 0.403, 0.409, 0.412 %.
Nikon at the 11 m wall, 1024 spp, gradient energy across two seeds, Baked / Full: median 1.132, 1.050 to 1.448, on 28 tiles. Baked is the sharper.
Bake, with other work on the card: 0.6 to 1.1 s per lens, not a speed figure.

## Distortion at 1024 spp on fixed tiles (Planner's ruling on the 128 spp result)

Tiles chosen once from a 4096 spp Full image, threshold 0.02, in scripts/lens_baked_tiles.json. 5 of 5 pass, and Full against its
second seed is the control. 95th Baked / control, Agfa 0.049 / 0.103, Nikon 0.034 / 0.035, Zeiss 0.052 / 0.036, Panasonic 0.062 / 0.096,
Schneider 0.087 / 0.125 px. Unmeasured frame 57, 49, 31, 62, 59 %. Schneider's largest, 9.683 px at tile (0,160), stays in the set:
the control reads 13.836 px at its largest. The 128 spp result above does not count.
