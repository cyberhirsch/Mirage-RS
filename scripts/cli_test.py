"""Command-line rendering check: saves a two-frame scene set to Mirage, renders it
with a plain `blender -b ... -P scripts/mirage_cli.py -a` subprocess and checks the frames.

    blender -b --factory-startup --python scripts/cli_test.py -- [out_dir]
"""

import os
import subprocess
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

args = T.script_args()
OUT = os.path.abspath(args[0] if args else os.path.join(T.ROOT, "build", "cli"))
os.makedirs(OUT, exist_ok=True)

scene = T.empty_scene(320, 200)
T.set_world_environment(scene, T.synthetic_sky(sun_radiance=200.0), 0.6)
T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.5, 0.5, 0.5)), size=12)
ball = T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, T.diffuse_material("ball", (0.8, 0.2, 0.1)),
                    smooth=True, radius=0.6, location=(0, 0, 0.6))
ball.keyframe_insert("location", frame=1)
ball.location = (1.0, 0, 0.6)
ball.keyframe_insert("location", frame=2)
T.add_camera(scene, (0, -6.0, 1.4), (1.40, 0, 0), lens=35)
T.setup_mirage(scene, 64)
scene.mirage.use_denoising = True
scene.frame_start, scene.frame_end = 1, 2
for image in bpy.data.images:
    image.pack()  # generated images are not saved otherwise; the scene would be unlit
blend = os.path.join(OUT, "cli_scene.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend)

cli = os.path.join(T.ROOT, "scripts", "mirage_cli.py")
cmd = [bpy.app.binary_path, "-b", blend, "-P", cli, "-E", "MIRAGE",
       "-o", os.path.join(OUT, "cli_####"), "-F", "OPEN_EXR", "-a"]
t0 = time.perf_counter()
proc = subprocess.run(cmd, capture_output=True, text=True)
seconds = time.perf_counter() - t0
with open(os.path.join(OUT, "cli_stdout.log"), "w") as f:
    f.write(" ".join(cmd) + "\n\n" + proc.stdout + proc.stderr)

frames = []
for f in (1, 2):
    path = os.path.join(OUT, f"cli_{f:04d}.exr")
    if os.path.exists(path):
        img = bpy.data.images.load(path)
        w, h = img.size
        frames.append(np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3])
        bpy.data.images.remove(img)
used = "Mirage:" in proc.stdout
ok = proc.returncode == 0 and len(frames) == 2 and used and np.abs(frames[0] - frames[1]).mean() > 1e-3
line = (f"cli           exit {proc.returncode}, {len(frames)} frames written, Mirage log lines "
        f"{proc.stdout.count('Mirage:')}, {seconds:.1f} s incl. Blender start | {'PASS' if ok else 'FAIL'}")
print(line)
with open(os.path.join(OUT, "summary.txt"), "w") as f:
    f.write(line + "\n")
