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

c1, c2 = load("cycles_seed1.exr"), load("cycles_seed2.exr")
t1, t2 = load("mirage.exr"), load("mirage_seed1.exr")
B = 8
bc1, bc2, bt1, bt2 = (T.blocks(x, B) for x in (c1, c2, t1, t2))
H, W, _ = bc1.shape
lit = bc1 > 0.01
def err(a, b, m):
    mm = lit & m[:, :, None]
    return float(np.mean(np.abs(a - b)[mm] / b[mm])) if mm.any() else float("nan")
cols = np.arange(W)
print("strip  ratioT/C  err  expected  (columns)")
n = 10
for k in range(n):
    m = np.zeros((H, W), bool)
    m[:, (cols >= k * W // n) & (cols < (k + 1) * W // n)] = True
    e = err(bt1, bc1, m); fc = err(bc2, bc1, m); ft = err(bt2, bt1, m)
    ratio = bt1[m].mean() / bc1[m].mean()
    print(f"REG {k}: ratio {ratio:.4f} err {e*100:.3f} exp {np.sqrt((fc**2+ft**2)/2)*100:.3f}")
# rows (vertical position) within whole image
for k in range(5):
    m = np.zeros((H, W), bool)
    m[k * H // 5:(k + 1) * H // 5, :] = True
    e = err(bt1, bc1, m); fc = err(bc2, bc1, m); ft = err(bt2, bt1, m)
    print(f"ROW {k} (bottom-up): ratio {bt1[m].mean()/bc1[m].mean():.4f} err {e*100:.3f} exp {np.sqrt((fc**2+ft**2)/2)*100:.3f}")
# signed relative difference per block, coarse map
rel = (bt1.mean(axis=2) + bt2.mean(axis=2)) / (bc1.mean(axis=2) + bc2.mean(axis=2)) - 1
for y in range(H - 1, -1, -1):
    print("MAP " + "".join(" " if bc1[y, x].mean() < 0.01 else ("+" if rel[y, x] > 0.01 else "-" if rel[y, x] < -0.01 else ".") for x in range(W)))
