import os, sys
out = sys.argv[sys.argv.index("--") + 1]
sys.argv = sys.argv[:sys.argv.index("--") + 1] + [out, "none"]
sys.path.insert(0, r"G:\Code\Mirage\scripts")
import tlx_testing as T
import milestone3_tests as M

for name, build, spp in (("materials", M.build_materials, 2048), ("emissive", M.build_emissive, 4096)):
    scene = build()
    T.setup_mirage(scene, spp)
    times = [T.render(scene, os.path.join(out, "t.exr"))[1] for _ in range(3)]
    print(f"TIME {name} {min(times):.2f} s (runs {', '.join(f'{t:.2f}' for t in times)})")
