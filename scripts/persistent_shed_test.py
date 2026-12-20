"""T-56 on a real scene: between two F12 renders, change one thing; the second render
(reusing the session) must equal a cold full export of the same state. Also reports
the second render's export time. The .blend is never saved.

Run: blender -b <scene.blend> --python scripts/persistent_shed_test.py"""

import os
import shutil
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import engine, export  # noqa: E402

OUT = os.path.join(tempfile.gettempdir(), "mirage_persistent_shed")
os.makedirs(OUT, exist_ok=True)
scene = bpy.context.scene
scene.render.engine = "MIRAGE"
scene.render.resolution_percentage = 10
if hasattr(scene.render.image_settings, "media_type"):
    scene.render.image_settings.media_type = "IMAGE"  # the scene may be set to multilayer
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"
props = scene.mirage
props.samples = 4
props.use_adaptive_sampling = False
props.use_denoising = False

last_stats = []
_export = export.export_scene


def recording_export(*args, **kwargs):
    result = _export(*args, **kwargs)
    last_stats.append(result[0])
    return result


export.export_scene = recording_export

# An image whose file the test may overwrite: a copy of one of the scene's textures.
images = [i for i in bpy.data.images if i.source == "FILE" and not i.packed_file and i.users
          and os.path.exists(bpy.path.abspath(i.filepath, library=i.library)) and i.size[0] >= 256]
swap_image = max(images, key=lambda i: i.users)
src = bpy.path.abspath(swap_image.filepath, library=swap_image.library)
copy = os.path.join(OUT, "swap" + os.path.splitext(src)[1])
shutil.copyfile(src, copy)
swap_image.filepath = copy
other = next(i for i in images if i != swap_image and os.path.splitext(i.filepath)[1] == os.path.splitext(src)[1])

meshes = [o for o in scene.objects if o.type == "MESH" and o.visible_get() and not o.hide_render]
mover = max(meshes, key=lambda o: o.dimensions.length)
# The mover gets its own material, glowing in its Object Info colour once the material
# step turns the emission on: visible material and object-colour changes.
material = bpy.data.materials.new("t56")
material.use_nodes = True
principled = material.node_tree.nodes["Principled BSDF"]
info = material.node_tree.nodes.new("ShaderNodeObjectInfo")
material.node_tree.links.new(info.outputs["Color"], principled.inputs["Emission Color"])
principled.inputs["Emission Strength"].default_value = 0.0
mover.data = mover.data.copy()
mover.data.materials.clear()
mover.data.materials.append(material)
mover.material_slots[0].link = "DATA"
mover.color = (1.0, 0.5, 0.2, 1.0)
modded = next((o for o in meshes if any(m.type in {"SUBSURF", "BEVEL", "SOLIDIFY", "ARRAY"} for m in o.modifiers)), None)
keep = {mover.name, (modded or mover).name}
children = [c for c in scene.collection.children_recursive if not c.hide_render and not c.children
            and not keep & {o.name for o in c.all_objects}]
collection = max(children, key=lambda c: len(c.all_objects))  # a leaf: not most of the scene
hidden = max((o for o in meshes if o.name not in keep and "blocker" not in o.name
              and o.name not in collection.all_objects),
             key=lambda o: o.dimensions.length)


def render(tag):
    path = os.path.join(OUT, f"{tag}.exr")
    img, _ = T.render(scene, path)
    return img, last_stats[-1], engine.render_stats["export_s"]


def reads(stats):
    return stats.split("(")[1].split(")")[0]


bpy.context.view_layer.update()
engine.free_session()
reference, stats, seconds = render("first")
print(f"SHED first: export {seconds:.2f} s | {stats}")
failures = 0


def step(name, change):
    global failures, reference
    change()
    bpy.context.view_layer.update()
    reused, stats, seconds = render(f"{name}_reused")
    engine.free_session()
    fresh, _, cold = render(f"{name}_fresh")
    d = np.abs(reused - fresh)
    diff = float(d.max())
    moved = float(np.abs(fresh - reference).mean())
    # Cold exports already differ: Blender's 1-ulp evaluation differences (T-61) send a few
    # 4-sample paths elsewhere, single pixels off by up to their whole value, more of them
    # the more the session has reused. So the count of such pixels only has a loose cap
    # (1 % of the image); staleness is judged by the mean: a stale render differs from the
    # cold one by the change itself, a current one by a small fraction of it (at most 6 %
    # measured, at f0111c6 and c05deaf). The change must show above the cold-vs-cold floor.
    pixels = int((d.max(2) > 1e-4).sum())
    if name == "nothing":
        ok = d.mean() <= max(3 * floor[0], 1e-6)
    else:
        ok = moved > 20 * floor[0] and d.mean() <= 0.1 * moved
    ok = ok and pixels <= max(10, 0.01 * d.shape[0] * d.shape[1])
    failures += not ok
    print(f"SHED {'PASS' if ok else 'FAIL'} {name}: reused vs cold max {diff:.2e}, mean {d.mean():.2e}, "
          f"pixels > 1e-4: {int((d.max(2) > 1e-4).sum())}, change {moved:.2e}; "
          f"export {seconds:.2f} s (cold {cold:.2f} s), meshes {reads(stats)}")
    reference = fresh  # the next step reuses the session of this cold render


def move():
    mover.location.z += 0.25


def material_value():
    principled.inputs["Emission Strength"].default_value = 0.3


def swap_file():
    shutil.copyfile(bpy.path.abspath(other.filepath, library=other.library), copy)
    st = os.stat(copy)
    os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
    swap_image.reload()


def hide_object():
    hidden.hide_render = True


def hide_collection():
    collection.hide_render = True


def modifier():
    if modded is None:
        m = mover.modifiers.new("t56", "BEVEL")
        m.width = 0.02
        return
    m = next(m for m in modded.modifiers if m.type in {"SUBSURF", "BEVEL", "SOLIDIFY", "ARRAY"})
    if m.type == "SUBSURF":
        m.render_levels = m.render_levels + 1
    elif m.type == "BEVEL":
        m.width *= 2.0
    elif m.type == "SOLIDIFY":
        m.thickness *= 2.0
    else:
        m.count += 1


def object_colour():
    # Read only by the instance loop (Object Info Color), never cached.
    mover.color = (0.2, 0.9, 0.3, 1.0)


def keyframe():
    # A keyframe on the current frame: the animation now moves the object there.
    mover.location.x += 0.3
    mover.keyframe_insert("location", frame=scene.frame_current)


def frame():
    scene.frame_set(scene.frame_current + 1)


print(f"SHED moving {mover.name}, material {material.name}, image {swap_image.name} -> {other.name}, "
      f"hiding {hidden.name} and collection {collection.name}, modifier on {(modded or mover).name}")
def cold_floor(n=3):
    """The noise floor: n cold exports of one state, the largest of their pairwise
    differences (one pair alone varies from 4 to 12 pixels, mean 2e-8 to 1e-5)."""
    images = []
    for k in range(n):
        engine.free_session()
        images.append(render(f"cold_{k}")[0])
    worst = [0.0, 0, 0.0]
    for i in range(n):
        for j in range(i + 1, n):
            d = np.abs(images[i] - images[j])
            worst = [max(worst[0], float(d.mean())), max(worst[1], int((d.max(2) > 1e-4).sum())),
                     max(worst[2], float(d.max()))]
    floor[:] = worst[:2]
    print(f"SHED floor cold vs cold ({n} renders): max {worst[2]:.2e}, mean {worst[0]:.2e}, "
          f"pixels > 1e-4: {worst[1]}")


floor = [0.0, 0]


cold_floor()
for name, change in (("nothing", lambda: None), ("move", move), ("material", material_value), ("swap_file", swap_file),
                     ("hide_object", hide_object), ("hide_collection", hide_collection),
                     ("modifier", modifier), ("object_colour", object_colour), ("keyframe", keyframe),
                     ("frame", frame)):
    step(name, change)
print(f"SHED {'ALL PASS' if not failures else f'{failures} FAILED'}")
