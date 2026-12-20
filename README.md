# Mirage

A CUDA/OptiX path tracer for Blender, following the plan in the doc *How to write a path-tracing renderer for Blender*. Python `RenderEngine` add-on in [addon/mirage](addon/mirage), native core in [core](core).

Current state: milestone 2 (diffuse path tracer). Lambertian surfaces from Principled/Diffuse base colours, point, spot, sun and area lights with next-event estimation, a constant world colour, Russian roulette after bounce 3. Unsupported materials and textured worlds render magenta. The Cornell box matches Cycles within noise (`scripts/cornell_test.py`).

## Requirements

- NVIDIA RTX GPU and a recent driver (OptiX ships in the driver)
- CUDA Toolkit 12.x with Visual Studio integration
- OptiX headers in `external/optix-dev` (the public [NVIDIA/optix-dev](https://github.com/NVIDIA/optix-dev) repository, or an OptiX SDK's root via `-OptiX`)
- Visual Studio 2022 (C++ workload), CMake 3.26+
- Blender 4.2 or later

## Build

```powershell
git clone --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev external/optix-dev
.\scripts\build.ps1
```

The build copies `mirage_core.dll` and `device.ptx` into `addon/mirage/lib`. Close Blender first if it has the add-on loaded; Windows locks the DLL.

## Test

```powershell
python scripts\smoke_test.py
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup --python scripts\blender_render_test.py
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup --python scripts\cornell_test.py
```

## Layout

| Path | Contents |
| --- | --- |
| `addon/mirage/engine.py` | `RenderEngine` subclass, settings, panels |
| `addon/mirage/export.py` | Depsgraph to core: meshes, instances, camera |
| `addon/mirage/core.py` | ctypes binding for the C ABI |
| `core/include/mirage.h` | C ABI |
| `core/src/renderer.*` | OptiX context, pipeline, GAS/IAS, launches |
| `core/kernels/device.cu` | OptiX programs (compiled to PTX) |
| `results/<date>-<milestone>/` | Saved test renders, EXRs and logs; `build/` is scratch |

The build log, with measurements and decisions, is the doc *Mirage build log*: https://claude.ai/artifact/E9fBCxhVszAHf6YhHiAhZo
