import os, sys
import bpy
import numpy as np
sys.path.insert(0, r"G:\Code\Mirage\scripts")
import tlx_testing as T

d = sys.argv[sys.argv.index("--") + 1]

def load(name):
    img = bpy.data.images.load(os.path.join(d, name))
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(img)
    return px

c1, c2 = load("cycles_tree_seed1.exr"), load("cycles_tree_seed2.exr")
t1, t2 = load("mirage_seed1.exr"), load("mirage_seed2.exr")
mean = (c1 + c2) / 2
bc = np.abs(T.blocks(c1, 8) - T.blocks(c2, 8)).mean(axis=2)
bt = np.abs(T.blocks(t1, 8) - T.blocks(t2, 8)).mean(axis=2)
bm = T.blocks(mean, 8).mean(axis=2)
lit = bm > 0.01
ratio = bt / np.maximum(bc, 1e-6)
print("blocks lit", lit.sum(), "median ratio", np.median(ratio[lit]))
for q in (10, 25, 50, 75, 90, 99):
    print("pct", q, np.percentile(ratio[lit], q))
# Where is the excess? Rows are bottom-up; print a coarse map of log2 ratio.
H, W = ratio.shape
for y in range(H - 1, -1, -1):
    print("".join(("." if not lit[y, x] else str(int(np.clip(np.log2(ratio[y, x]) + 2, 0, 9)))) for x in range(W)))
# Brightness per row band for reference
print("mean brightness per row band:")
for y in range(H - 1, -1, -1):
    print(y, " ".join(f"{v:5.2f}" for v in bm[y, ::4]))
