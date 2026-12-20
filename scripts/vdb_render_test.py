"""Milestone 11b, VDB grid volumes against Cycles (tlx_testing.compare_with_cycles). The
grids are made here with Blender's OpenVDB module (a seeded cloud of soft blobs, voxel
size 0.05, index origin off centre), written to out_dir/cloud.vdb and shown by a Volume
object on a floor under a sun and a dim world:

- grid: Principled Volume, density from the "density" grid (Density Attribute);
- scaled: the same object scaled 1.5, turned 30 degrees (object-space density);
- color: also the "color" grid as Color Attribute (absorption from the gridded colour);
- attribute: density from an Attribute node times 3 into Volume Scatter (the extinction
  bound is not known to the exporter and is estimated per ray);
- blackbody: Principled Volume's blackbody emission, Temperature 1500 K times the
  "temperature" grid (0.8-2 over the blobs), tinted;
- blackbody_node: a Blackbody node of the same temperature (Attribute node) as Emission Color;
- fire: the blackbody cloud (density 1.5) as the only light, beside a wall over a floor in
  a near-black world: emissive media lighting surfaces;
- fire_homogeneous: the same with a box of constant Principled Volume emission;
- no_material: the cloud without a material;
- modifier: a Volume object with no file, its grid from a Mesh to Volume modifier;
- displaced: the cloud through a Volume Displace modifier;
- nodes: a mesh object whose geometry nodes turn it into a volume, and no mesh left.

Criterion as the other comparisons: mean ratio within 2 %, block error at most 1.3 times
the seed-to-seed expectation plus 0.002 ("attribute" is reported only).

    blender -b --factory-startup --python scripts/vdb_render_test.py -- [samples] [out_dir] [case ...]
"""

import math
import os
import sys

import bpy
import numpy as np
import openvdb as vdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tlx_testing as T  # noqa: E402

argv = T.script_args()
SAMPLES = int(argv[0]) if len(argv) > 0 else 256
OUT = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(T.ROOT, "build", "vdb_render"))
ONLY = argv[2:]
VDB = os.path.join(OUT, "cloud.vdb")


def write_vdb(path):
    """density (x, y, z) 48 x 40 x 32 voxels of soft blobs, a vec3 color grid and a
    temperature grid."""
    rng = np.random.default_rng(7)
    i, j, k = np.meshgrid(np.arange(48), np.arange(40), np.arange(32), indexing="ij")
    density = np.zeros(i.shape, np.float32)
    for _ in range(9):
        c = rng.uniform((10, 10, 8), (38, 30, 22))
        r = rng.uniform(4.0, 8.0)
        density += rng.uniform(0.6, 1.4) * np.exp(-((i - c[0]) ** 2 + (j - c[1]) ** 2 + (k - c[2]) ** 2) / (r * r))
    density = np.clip(density, 0.0, None).astype(np.float32)
    color = np.stack([0.4 + 0.6 * i / 47.0, 0.9 - 0.5 * k / 31.0, 0.5 + 0.0 * j], axis=-1).astype(np.float32)
    transform = vdb.createLinearTransform(voxelSize=0.05)
    d = vdb.FloatGrid()
    d.copyFromArray(density, ijk=(-24, -20, 0))
    d.name, d.transform = "density", transform
    col = vdb.Vec3SGrid()
    col.copyFromArray(color * (density[..., None] > 1e-3), ijk=(-24, -20, 0))
    col.name, col.transform = "color", transform
    temp = vdb.FloatGrid()
    temp.copyFromArray(np.where(density > 1e-3, 0.8 + 1.2 * np.clip(density / 1.5, 0.0, 1.0), 0.0)
                       .astype(np.float32), ijk=(-24, -20, 0))
    temp.name, temp.transform = "temperature", transform
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vdb.write(path, grids=[d, col, temp])


def cloud(make_material, scale=1.0, rotation=0.0):
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.05, 0.06, 0.08), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)), size=20,
                 location=(0, 0, -0.3))
    data = bpy.data.volumes.new("cloud")
    data.filepath = VDB
    data.materials.append(make_material())
    obj = bpy.data.objects.new("cloud", data)
    obj.location = (0.1, 0.0, -0.2)
    obj.scale = (scale,) * 3
    obj.rotation_euler = (0.0, 0.0, rotation)
    scene.collection.objects.link(obj)
    T.add_light(scene, "SUN", (0, 0, 5), 3.0, rotation=(math.radians(40), 0, math.radians(30)))
    T.add_camera(scene, (0, -4.2, 1.0), (math.radians(78), 0, 0), lens=40)
    return scene


def principled(color_attr="", blackbody=False, blackbody_node=False):
    mat = bpy.data.materials.new("smoke")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    pv.inputs["Density"].default_value = 6.0
    pv.inputs["Color"].default_value = (0.9, 0.8, 0.7, 1)
    pv.inputs["Anisotropy"].default_value = 0.3
    if color_attr:
        pv.inputs["Color Attribute"].default_value = color_attr
        pv.inputs["Color"].default_value = (1, 1, 1, 1)
    else:
        pv.inputs["Absorption Color"].default_value = (0.5, 0.7, 0.9, 1)
    if blackbody:
        pv.inputs["Blackbody Intensity"].default_value = 1.0
        pv.inputs["Temperature"].default_value = 1500.0
        pv.inputs["Blackbody Tint"].default_value = (1.0, 0.8, 0.6, 1)
        pv.inputs["Temperature Attribute"].default_value = "temperature"
    if blackbody_node:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "temperature"
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 1500.0
        bb = nt.nodes.new("ShaderNodeBlackbody")
        nt.links.new(attr.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs[0], bb.inputs["Temperature"])
        nt.links.new(bb.outputs[0], pv.inputs["Emission Color"])
        pv.inputs["Emission Strength"].default_value = 0.5
    nt.links.new(pv.outputs[0], out.inputs["Volume"])
    return mat


def attribute_scatter():
    mat = bpy.data.materials.new("smoke")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "density"
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 3.0
    sc = nt.nodes.new("ShaderNodeVolumeScatter")
    sc.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
    nt.links.new(attr.outputs["Fac"], mul.inputs[0])
    nt.links.new(mul.outputs[0], sc.inputs["Density"])
    nt.links.new(sc.outputs[0], out.inputs["Volume"])
    return mat


def fire(homogeneous=False):
    """An emissive volume as the only light (11b: a fire lighting a wall): the blackbody
    cloud (thinner) or a box of constant Principled Volume emission, beside a wall and over
    a floor, in a near-black world; the light on the surfaces reaches them only by paths
    through the medium's emission."""
    scene = T.empty_scene(320, 240)
    T.set_world(scene, (0.002, 0.002, 0.002), 1.0)
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("floor", (0.6, 0.6, 0.6)), size=20,
                 location=(0, 0, -0.3))
    T.add_object(bpy.ops.mesh.primitive_plane_add, T.diffuse_material("wall", (0.7, 0.65, 0.6)), size=20,
                 location=(0, 1.6, 0), rotation=(math.radians(90), 0, 0))
    if homogeneous:
        mat = bpy.data.materials.new("glow")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Density"].default_value = 0.5
        pv.inputs["Emission Strength"].default_value = 4.0
        pv.inputs["Emission Color"].default_value = (1.0, 0.45, 0.15, 1)
        nt.links.new(pv.outputs[0], out.inputs["Volume"])
        T.add_object(bpy.ops.mesh.primitive_cube_add, mat, size=0.8, location=(0.1, 0.3, 0.15))
    else:
        mat = principled(blackbody=True)
        mat.node_tree.nodes["Principled Volume"].inputs["Density"].default_value = 1.5
        data = bpy.data.volumes.new("fire")
        data.filepath = VDB
        data.materials.append(mat)
        obj = bpy.data.objects.new("fire", data)
        obj.location = (0.1, 0.3, -0.25)
        scene.collection.objects.link(obj)
    T.add_camera(scene, (0, -4.2, 1.0), (math.radians(78), 0, 0), lens=40)
    return scene


def no_material():
    scene = cloud(principled)
    bpy.data.objects["cloud"].data.materials.clear()
    return scene


def modifier_volume():
    scene = cloud(principled)
    obj = bpy.data.objects["cloud"]
    obj.data.filepath = ""
    target = T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, T.diffuse_material("unseen", (1, 1, 1)), radius=0.8,
                          location=(0.1, 0.0, 0.7), subdivisions=3)
    target.hide_render = True
    m = obj.modifiers.new("to volume", "MESH_TO_VOLUME")
    m.object = target
    m.voxel_size = 0.04
    m.density = 0.5
    obj.location = (0.0, 0.0, 0.0)
    return scene


def displaced():
    scene = cloud(principled)
    obj = bpy.data.objects["cloud"]
    tex = bpy.data.textures.new("push", "CLOUDS")
    tex.noise_scale = 0.4
    m = obj.modifiers.new("displace", "VOLUME_DISPLACE")
    m.texture = tex
    m.strength = 0.25
    return scene


def nodes_volume():
    scene = cloud(principled)
    mat = bpy.data.objects["cloud"].data.materials[0]
    bpy.data.objects.remove(bpy.data.objects["cloud"])
    host = T.add_object(bpy.ops.mesh.primitive_ico_sphere_add, mat, radius=0.8, location=(0.1, 0.0, 0.7), subdivisions=3)
    tree = bpy.data.node_groups.new("to volume", "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    a, z = tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")
    v = tree.nodes.new("GeometryNodeMeshToVolume")
    v.inputs["Density"].default_value = 0.5
    v.inputs["Voxel Size"].default_value = 0.04
    s = tree.nodes.new("GeometryNodeSetMaterial")
    s.inputs["Material"].default_value = mat
    tree.links.new(a.outputs[0], v.inputs["Mesh"])
    tree.links.new(v.outputs[0], s.inputs["Geometry"])
    tree.links.new(s.outputs[0], z.inputs[0])
    host.modifiers.new("nodes", "NODES").node_group = tree
    return scene


CASES = (
    ("grid", lambda: cloud(principled)),
    ("scaled", lambda: cloud(principled, 1.5, math.radians(30))),
    ("color", lambda: cloud(lambda: principled("color"))),
    ("attribute", lambda: cloud(attribute_scatter)),
    ("blackbody", lambda: cloud(lambda: principled(blackbody=True))),
    ("blackbody_node", lambda: cloud(lambda: principled(blackbody_node=True))),
    ("fire", lambda: fire()),
    ("fire_homogeneous", lambda: fire(homogeneous=True)),
    ("no_material", no_material),
    ("modifier", modifier_volume),
    ("displaced", displaced),
    ("nodes", nodes_volume),
)
REPORT_ONLY = {"attribute"}



def build():
    """rt_parity.py: the blackbody case."""
    write_vdb(VDB)
    return cloud(lambda: principled(blackbody=True))


def configure(scene):
    scene.cycles.volume_bounces = 4


if __name__ == "__main__":
    write_vdb(VDB)
    T.register_addon()
    results = []
    for name, build in CASES:
        if ONLY and name not in ONLY:
            continue
        m = T.compare_with_cycles(name, build, OUT, SAMPLES, configure=configure)
        ok = bool(np.all(np.abs(np.asarray(m["ratio"]) - 1.0) < 0.02) and m["error"] <= 1.3 * m["expected"] + 0.002)
        if name not in REPORT_ONLY:
            results.append(ok)
        print(f"VDB {name}: ratio {' '.join(f'{r:.4f}' for r in m['ratio'])} | block error {m['error'] * 100:.3f} %, "
              f"expected {m['expected'] * 100:.3f} % | Cycles {m['t_cycles']:.1f} s, Mirage {m['t_mirage']:.1f} s"
              f" | {'PASS' if ok else 'FAIL'}{' (report only)' if name in REPORT_ONLY else ''}")
    print("PASS" if results and all(results) else "FAIL")
