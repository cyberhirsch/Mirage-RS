"""Scatter: millions of instances, export side (milestone 11c). Geometry Nodes instances are
read in bulk from the evaluated geometry set (GeometrySet.instances_pointcloud, its
instance_transform and .reference_index attributes) with foreach_get, instead of one
Python iteration per instance over depsgraph.object_instances.

Layout per instance: a 3x4 float32 world transform (48 bytes, the rows of OptiX's
instance transform) and an int32 reference index (4 bytes): 52 bytes, 520 MB for 10 M.
Quantising the transform is left for when memory demands it."""

import time

import numpy as np


def read_instances(obj):
    """Instances of an evaluated object's geometry, or None if it has none:
    {"transforms": (n, 3, 4) float32 world, "reference": (n,) int32,
     "references": the instance references (objects, collections or geometry sets),
     "seconds": read time}. Nested instances are not expanded (their reference is a
    geometry set holding instances)."""
    t0 = time.perf_counter()
    from bpy.types import GeometrySet
    geo = GeometrySet.from_evaluated_object(obj)
    points = geo.instances_pointcloud()
    if points is None or len(points.points) == 0:
        return None
    n = len(points.points)
    local = np.empty(n * 16, np.float32)
    points.attributes["instance_transform"].data.foreach_get("value", local)
    # Attribute 4x4 matrices are column-major: element [c * 4 + r].
    local = local.reshape(n, 4, 4).transpose(0, 2, 1)
    world = np.asarray(obj.matrix_world, np.float32)
    transforms = np.matmul(world[None], local)[:, :3, :]
    ref = np.zeros(n, np.int32)
    attr = points.attributes.get(".reference_index")
    if attr is not None:
        attr.data.foreach_get("value", ref)
    return {"transforms": np.ascontiguousarray(transforms), "reference": ref,
            "references": list(geo.instance_references()), "seconds": time.perf_counter() - t0}


def bytes_per_instance(instances):
    return (instances["transforms"].nbytes + instances["reference"].nbytes) / max(len(instances["reference"]), 1)
