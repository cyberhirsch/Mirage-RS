"""T-56: final renders reuse what did not change since the last one.

Each step changes one thing, renders with F12 (reusing the session), then renders again
from a fresh session; the two images must agree, and the reused render must read only
what changed. Run: blender -b --factory-startup --python scripts/persistent_test.py"""

import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import tlx_testing as T  # noqa: E402

T.register_addon()
from mirage import engine, export  # noqa: E402

OUT = os.path.join(tempfile.gettempdir(), "mirage_persistent")
os.makedirs(OUT, exist_ok=True)
TEX = os.path.join(OUT, "stripes.png")
SAMPLES = 16

last_stats = []
_export = export.export_scene


def recording_export(*args, **kwargs):
    result = _export(*args, **kwargs)
    last_stats.append(result[0])
    return result


export.export_scene = recording_export


def write_texture(color):
    img = bpy.data.images.new("stripes_src", 64, 64)
    px = np.ones((64, 64, 4), np.float32)
    px[:, ::8, :3] = color
    img.pixels.foreach_set(px.reshape(-1))
    img.filepath_raw = TEX
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    # A new modification time even within the file system's resolution.
    st = os.stat(TEX)
    os.utime(TEX, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000 * write_texture.count))
    write_texture.count += 1


write_texture.count = 1


def build():
    scene = T.empty_scene(96, 64)
    T.set_world(scene, (0.3, 0.3, 0.35), 1.0)
    write_texture((0.9, 0.1, 0.1))
    mat, nodes = T.principled_material("tex")
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(TEX)
    mat.node_tree.links.new(tex.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    T.add_object(bpy.ops.mesh.primitive_plane_add, mat, size=8.0)
    grey = T.diffuse_material("grey", (0.6, 0.6, 0.6))
    T.add_object(bpy.ops.mesh.primitive_cube_add, grey, size=1.0, location=(-1.5, 0, 0.5)).name = "A"
    a2 = bpy.data.objects["A"].copy()  # linked duplicate: shares the mesh
    a2.name = "A2"
    a2.location = (-1.5, 1.5, 0.5)
    scene.collection.objects.link(a2)
    b = T.add_object(bpy.ops.mesh.primitive_uv_sphere_add, grey, smooth=True, location=(1.0, 0, 0.8))
    b.name = "B"
    sub = b.modifiers.new("sub", "SUBSURF")
    sub.levels = sub.render_levels = 1
    coll = bpy.data.collections.new("inst")
    bpy.ops.mesh.primitive_cone_add(location=(0, 0, 0))
    cone = bpy.context.active_object
    for c in cone.users_collection:
        c.objects.unlink(cone)
    coll.objects.link(cone)
    for i in range(3):
        e = bpy.data.objects.new(f"inst{i}", None)
        e.instance_type = "COLLECTION"
        e.instance_collection = coll
        e.location = (0.0, -1.5 + 0.0 * i, 0.5 + 1.2 * i)
        e.scale = (0.4, 0.4, 0.4)
        scene.collection.objects.link(e)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(0.5, 0.3, 0))
    T.add_camera(scene, (0, -9, 5), (1.05, 0, 0))
    T.setup_mirage(scene, SAMPLES)
    return scene


def render(scene, tag):
    img, _ = T.render(scene, os.path.join(OUT, f"{tag}.exr"))
    return img, last_stats[-1]


def reads(stats):
    return int(stats.split("(")[1].split("reused, ")[1].split(" read")[0])


scene = build()
bpy.context.view_layer.update()
engine.free_session()
first, stats = render(scene, "first")
print(f"PERSIST first: {stats}")

failures = 0


def step(name, change, max_reads, must_differ=True):
    global failures, first
    change()
    bpy.context.view_layer.update()
    reused, stats = render(scene, f"{name}_reused")
    engine.free_session()
    fresh, fresh_stats = render(scene, f"{name}_fresh")
    diff = float(np.abs(reused - fresh).max())
    moved = float(np.abs(reused - first).mean())
    ok = diff < 1e-4 and reads(stats) <= max_reads and (moved > 1e-4 or not must_differ)
    failures += not ok
    print(f"PERSIST {'PASS' if ok else 'FAIL'} {name}: reused vs fresh max {diff:.2e}, change {moved:.2e}, "
          f"read {reads(stats)} (allowed {max_reads}) | {stats}")
    first = fresh


def edit_mesh():
    mesh = bpy.data.objects["A"].data
    mesh.vertices[0].co.z += 0.6
    mesh.update()


def move_object():
    bpy.data.objects["B"].location.x += 0.7


def subsurf_levels():
    bpy.data.objects["B"].modifiers["sub"].render_levels = 3


def retexture():
    write_texture((0.1, 0.2, 0.9))
    bpy.data.images[os.path.basename(TEX)].reload()


def material_colour():
    bpy.data.materials["grey"].node_tree.nodes["Diffuse BSDF"].inputs["Color"].default_value = (0.2, 0.7, 0.2, 1)


def hide_render():
    bpy.data.objects["A2"].hide_render = True


def modifier_off():
    bpy.data.objects["B"].modifiers["sub"].show_render = False


def new_object():
    bpy.ops.mesh.primitive_ico_sphere_add(radius=0.5, location=(2.5, -1.5, 0.5))


step("nothing", lambda: None, 0, must_differ=False)
step("edit_mesh", edit_mesh, 2)
step("move_object", move_object, 0)
step("subsurf_levels", subsurf_levels, 1)
step("retexture", retexture, 0)
step("material_colour", material_colour, 0)
step("hide_render", hide_render, 0)
step("modifier_off", modifier_off, 1)
step("new_object", new_object, 1)
print(f"PERSIST {'ALL PASS' if not failures else f'{failures} FAILED'}")
