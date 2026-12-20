# Third-party notices

Mirage contains code ported from **Cycles**, the path tracer in Blender, read from the
kernel source that ships with Blender (`scripts/addons_core/cycles/source/kernel/`).

- Copyright 2011-2022 Blender Foundation
- Licence: Apache License, Version 2.0 (<https://www.apache.org/licenses/LICENSE-2.0>)

Each file below keeps the Blender Foundation copyright and SPDX lines at its top. The
ports were adapted to Mirage's node VM and kernels. Every future port is added to this list
in the same commit as the port.

| Mirage file | Ported from (intern/cycles/kernel/...) | What |
|---|---|---|
| `core/kernels/noise.h` | `svm/voronoi.h` | Voronoi Texture: PCG cell hashes, F1, F2, Smooth F1, Distance to Edge, N-Sphere Radius, fractal octaves |
| `core/kernels/noise.h` | `svm/white_noise.h`, `svm/checker.h`, `svm/brick.h`, `svm/magic.h`, `svm/wave.h` | White Noise, Checker, Brick, Magic and Wave textures |
| `core/kernels/noise.h` | `util/hash.h` | Integer and float hashes used by the procedural textures |
| `core/kernels/device.cu` | `integrator/subsurface_random_walk.h`, `integrator/subsurface_disk.h`, `integrator/subsurface.h`, `closure/bssrdf.h` | Subsurface scattering: random walk (albedo remapping, Dwivedi guiding, entry bounce, skin radius) and Christensen-Burley by disk sampling (profile, root find, axis MIS, resampling) |
| `core/kernels/device.cu` | `svm/displace.h`, `svm/bump.h` | Bump node and Displacement node maths |
| `core/kernels/device.cu` | `svm/ao.h` | Ambient Occlusion node, Only Local (scene_intersect_local) |
| `core/kernels/device.cu` | `light/sample.h` | Shadow terminator geometry offset: `shadow_ray_smooth_surface_offset` and the cutoff blend of `shadow_ray_offset` |
| `core/kernels/device.cu` | `util/color.h` | `rgbToHsv`, `hsvToRgb` |
| `core/kernels/device.cu` | `svm/color_util.h`, `svm/mix.h` | Mix node blend modes (`blendColor`) |
| `core/kernels/device.cu` | `svm/math_util.h` | Math and Vector Math node operations (`mathOp` and the vector ops) |
| `core/kernels/device.cu` | `svm/map_range.h` | Map Range node (`mapRange`) |
| `core/kernels/device.cu` | `film/adaptive_sampling.h` | Adaptive sampling convergence test (full mean against the half-sample mean) |
| `core/kernels/noise.h` | `svm/noise.h`, `svm/fractal_noise.h`, `svm/noise_texture.h` | Noise Texture: gradient noise (`fade`, `grad`, `perlin`), fractal sums (`fbm`), distortion and channel offsets |
| `core/kernels/noise.h` | `svm/gradient.h` | Gradient Texture types |
| `core/kernels/bsdf.h` | `closure/bsdf_microfacet.h`, `closure/bsdf_util.h` | GGX Smith lambda, visible-normal sampling, dielectric Fresnel, F82-tint Schlick for Principled metal |
| `core/kernels/device.cu` | `svm/bump.h`, `geom/primitive.h` | Displacement and Bump: bump heights evaluated on the undisplaced surface (`svm_node_enter_bump_eval`, `primitive_normal_set_undisplaced`) |
| `core/kernels/device.cu` | `camera/camera.h`, `sample/mapping.h` | Perspective depth of field: `camera_sample_aperture`, `sample_uniform_disk`, `regular_polygon_sample` (`apertureSample`) |
| `core/kernels/device.cu` | `svm/math_util.h`, `tables.h`, `svm/closure.h` (Apache-2.0) | Blackbody: `svm_math_blackbody_color_rec709` and its fit tables (`blackbodyRec709`), and Principled Volume's Stefan-Boltzmann blackbody emission from `svm_node_principled_volume` (`OP_BLACKBODY`) |
| `core/kernels/device.cu` | `light/triangle.h` | Triangle lights: the choice between solid-angle and area sampling (`triangleBySolidAngle`), Arvo's spherical-triangle sampling as in `triangle_light_sample` (`sampleTriangleLight`), and the matching pdf (`triangleLightPdf`) |
| `addon/mirage/nodes.py` | `svm/closure.h` | Glossy BSDF anisotropy: alphas r (1 - a) and r / (1 - a) along and across the tangent, reversed for negative a (`glossy_anisotropy`) |
| `core/kernels/device.cu`, `core/kernels/bsdf.h` | `svm/closure.h` | Principled Coat Normal: the coat closure on its own normal, defaulting to the Normal input, made a valid specular reflection, and its layering cosine taken against it (`coatNormalLocal`, the coat lobe in `evalBsdf` / `sampleBsdf`) |
| `core/kernels/device.cu` | `light/area.h` | Area light spread: the rectangle branch of `area_light_spread_clamp_light`, the light clamped to the region its spread lets reach the shading point (`spreadRect`) |
| `core/kernels/device.cu` | `geom/curve_intersect.h` (Apache-2.0; adapted there from Embree, Intel Corporation, Apache-2.0) | Hair: rounded ribbons (`ribbon_intersect`, `ribbon_intersect_quad`, as `__intersection__curve_ribbon` and `ribbonQuad`), the Catmull-Rom basis and its derivative (`crEval`, `crDerivative`), and `curve_shader_setup` for ribbons and thick curves (`ribbonHit`, `curveHit`) |

Behaviour matched by measurement or by reading the source, without copying code (formulas
re-derived and written anew): the Principled layering of coat, sheen and specular
(`svm/closure.h`), the specular-reflection normal correction (`closure/bsdf_util.h`), the
sheen LTC evaluation (Zeltner, Burley and Chiang 2022; Mirage's table is fitted to Cycles
renders, not copied), image alpha association, Light Path and world shading conventions,
the glass transmission tint and IOR 1 handling, hair curve keys (end keys repeated) and ribbon subdivisions (2^n quads per segment), the rough-refraction evaluation without a
validity check (`closure/bsdf_microfacet.h`), volume tracking, the majorant estimate of
unbakeable volume shaders (`integrator/shade_volume.h`) and Principled Volume grid
attributes (`svm/closure.h`) with one-tap stochastic filtering of the temperature grid
(`util/image_3d.h`), sphere point and spot lights: the spot cone along each sampled direction
and the inside of the sphere (`light/spot.h`, `light/point.h`), the light selection of Cycles' light distribution with Light
Tree off, the MIS weight of light samples through Light Path transparency
(`light/distribution.h`, `light/triangle.h`), the Transparent Max Bounces limits of paths
and shadow rays (`integrator/path_state.h`, `bvh/intersect_filter.h`), 16-bit sRGB images
held as stored values and decoded after filtering, and byte premultiplication truncated
(measured), the light threshold's survival probability with the MIS weight and, for light
shaders that are not constant, the largest emission times the BSDF's average
(`light/sample.h`, `integrator/shade_light.h`), Auto Emission Sampling leaving out materials
whose estimated emission is at most 0.5 (measured), Russian roulette with Cycles'
continuation probability at each surface after its emission (`integrator/path_state.h`,
`integrator/intersect_closest.h`; the minimum bounces shifted by one, measured), the ray
visibility of light objects: lights hidden from rays after a diffuse, glossy, transmission or
volume scattering bounce, and the closures next-event estimation leaves out towards them
(`light/common.h`, `integrator/surface_shader.h`, `integrator/path_state.h`), the light pdf
of a BSDF ray's light hit seen from the path's last vertex, which transparent surfaces do not
move (`integrator/shade_surface.h`, `integrator/shade_light.h`), and true
displacement without subdivision
(vertices moved along their normals, normals recomputed from unit face normals, Generated
coordinates from the undisplaced shape).

## Painted strokes

The stroke cell search of Mirage's painted strokes (`strokePcg3` and `strokeCell` in
`core/kernels/device.cu`, `pcg3` and `findCell` in `core/src/strokes.cpp`, `_pcg3` and `find_cells` in `scripts/strokes_reference.py`) comes from
Seb Hirsch's own earlier work and is part of Mirage under Mirage's licence; it is not
third-party code.

## Apache License 2.0

The full licence text: <https://www.apache.org/licenses/LICENSE-2.0.txt>

## Libraries shipped with the OSL camera tool

`lib/osl/` holds the tool that compiles OSL camera shaders (a separate process). Licences are the
ones recorded for these builds by their conda packages. OSL itself is built from source here.

| Library | Version | Licence |
| --- | --- | --- |
| Open Shading Language (`oslexec`, `oslnoise`, `oslquery`) | 1.15.3.0, built here | BSD-3-Clause |
| LLVM and Clang, linked into `oslexec` | conda build | Apache-2.0 WITH LLVM-exception |
| OpenImageIO | 2.5.18.0 | BSD-3-Clause |
| OpenEXR (`Iex`, `IlmThread`, `OpenEXR`, `OpenEXRCore`) | 3.4.15 | BSD-3-Clause |
| Imath | 3.2.2 | BSD-3-Clause |
| Boost (`filesystem`, `thread`) | 1.90.0 | BSL-1.0 |
| oneTBB | 2022.3.0 | Apache-2.0 |
| LERC | 4.3.0 | Apache-2.0 |
| FreeType | 2.14.3 | GPL-2.0-only OR FTL, used under the FreeType License |
| libpng | 1.6.59 | zlib-acknowledgement |
| libjpeg-turbo | 3.2.1 | IJG AND BSD-3-Clause AND Zlib |
| libtiff | 4.7.2 | HPND |
| libwebp | 1.6.0 | BSD-3-Clause |
| OpenJPEG | 2.5.4 | BSD-2-Clause |
| OpenJPH | 0.31.0 | BSD-2-Clause |
| giflib | 5.2.2 | MIT |
| libdeflate | 1.25 | MIT |
| pugixml | 1.15 | MIT |
| liblzma | 5.8.3 | 0BSD |
| zlib | 1.3.2 | Zlib |
| Zstandard | 1.5.7 | BSD-3-Clause |
| Microsoft Visual C++ runtime | 14.51 | Microsoft redistributable licence |

`avcodec-61`, `avformat-61`, `avutil-59`, `swscale-8`, `heif` and `raw` in that folder are Mirage's own
stand-ins, a few kilobytes each, with no code from FFmpeg, libheif or LibRaw: their names and exported
symbol names only, so that OpenImageIO loads (T-30).
