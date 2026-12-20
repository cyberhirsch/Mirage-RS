"""Renders a unit cube through the core without Blender and checks the result.

    python scripts/smoke_test.py [out.ppm]
"""

import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "mirage_core", os.path.join(ROOT, "addon", "mirage", "core.py"))
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def cube():
    """Flat-shaded unit cube: 24 vertices, 12 triangles, face normals per corner."""
    faces = [  # (normal, u axis, v axis)
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    ]
    pos, idx, nrm = [], [], []
    for n, u, v in faces:
        n, u, v = map(np.array, (n, u, v))
        base = len(pos)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pos.append(n + su * u + sv * v)
        for tri in ((0, 1, 2), (0, 2, 3)):
            idx.append([base + t for t in tri])
            nrm.append([n, n, n])
    return np.array(pos), np.array(idx), np.array(nrm)


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "smoke.ppm")
    w, h = 320, 240

    s = core.Session()
    s.set_materials([core.diffuse((1.0, 1.0, 1.0))])
    mesh = s.add_mesh(*cube())
    s.add_instance(mesh, np.eye(4))
    shifted = np.eye(4)
    shifted[:3, 3] = (3.0, 0.0, 0.0)
    s.add_instance(mesh, shifted)  # second instance of the same GAS

    # Camera at z=8 looking down -Z, 40 degree vertical field of view.
    half_h = np.tan(np.radians(20.0))
    half_w = half_h * w / h
    s.set_camera(core.Camera.make(
        origin=(1.5, 0, 8), lower_left=(-half_w, -half_h, -1),
        right=(2 * half_w, 0, 0), up=(0, 2 * half_h, 0), forward=(0, 0, -1)))
    # Sun straight overhead with irradiance pi on albedo 1: the +Z face has radiance
    # (1/pi) * pi = 1 exactly. Direct light only, which includes the world: the face
    # sees the open upper hemisphere of radiance 0.05, so it reads 1.05 exactly.
    sun = core.Light()
    sun.type = core.LIGHT_SUN
    sun.direction[:] = (0.0, 0.0, 1.0)
    sun.emission[:] = (np.pi, np.pi, np.pi)
    sun.weight = 1.0
    s.set_lights([sun])
    s.set_settings(world_color=(0.05, 0.05, 0.05), max_bounces=0)
    img = s.render(w, h, 4).reshape(h, w, 4)
    s.close()

    center = img[h // 2, int(w * 0.30)]  # on the first cube's +Z face
    corner = img[2, 2]                   # background
    print(f"center {center}, corner {corner}")
    ok = np.allclose(center[:3], 1.05, atol=1e-4) and np.allclose(corner[:3], 0.05, atol=1e-6)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rgb = (np.clip(img[::-1, :, :3], 0, 1) * 255 + 0.5).astype(np.uint8)  # top row first
    with open(out_path, "wb") as f:
        f.write(f"P6 {w} {h} 255\n".encode())
        f.write(rgb.tobytes())
    print(f"wrote {out_path}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
