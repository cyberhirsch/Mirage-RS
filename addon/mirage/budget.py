"""GPU memory budget, export side (milestone 11c): the bytes an export puts on the GPU,
accounted from element counts as the core stores them (renderer.cpp addMesh, Texture,
instances), before upload, and reported against the free memory.

Ledger wraps a session: every upload call is counted, then forwarded. Exact for the
buffers; the acceleration structures are an estimate (BVH_BYTES_PER_TRIANGLE, OptiX's
compacted triangle GAS, to be calibrated once the GPU is free)."""

from . import core

BVH_BYTES_PER_TRIANGLE = 64  # estimate, not measured
INSTANCE_BYTES = 80  # OptixInstance
INSTANCE_INFO_BYTES = 20 * 4  # tlx_set_instance_info: 20 floats
TEXEL_BYTES = {core.TEX_RGBA8_SRGB: 4, core.TEX_RGBA8_LINEAR: 4, core.TEX_RGBA16F: 8, core.TEX_RGBA32F: 16,
               core.TEX_RGBA16_SRGB: 8}


class Ledger:
    def __init__(self, session):
        self.session = session
        self.bytes = {"geometry": 0, "bvh (estimate)": 0, "textures": 0, "instances": 0}

    def __getattr__(self, name):
        return getattr(self.session, name)

    def add_mesh(self, positions, indices, corner_normals, corner_uvs=None, triangle_materials=None):
        v, t = len(positions), len(indices)
        b = v * 12 + t * 12 + t * 36  # float3 positions, uint3 indices, float3 per corner normals
        if corner_uvs is not None:
            b += t * 24  # float2 per corner
        if triangle_materials is not None:
            b += t * 4
        self.bytes["geometry"] += b
        self.bytes["bvh (estimate)"] += t * BVH_BYTES_PER_TRIANGLE
        return self.session.add_mesh(positions, indices, corner_normals, corner_uvs, triangle_materials)

    def set_mesh_rest(self, mesh_id, corner_positions):
        if corner_positions is not None:
            self.bytes["geometry"] += len(corner_positions) * 36
        return self.session.set_mesh_rest(mesh_id, corner_positions)

    def add_texture(self, pixels, width, height, fmt, *args, **kwargs):
        self.bytes["textures"] += width * height * TEXEL_BYTES[fmt]
        return self.session.add_texture(pixels, width, height, fmt, *args, **kwargs)

    def add_instances(self, mesh_ids, matrices, visibility):
        self.bytes["instances"] += len(mesh_ids) * INSTANCE_BYTES
        return self.session.add_instances(mesh_ids, matrices, visibility)

    def set_instance_info(self, info):
        self.bytes["instances"] += len(info) * INSTANCE_INFO_BYTES
        return self.session.set_instance_info(info)

    @property
    def total(self):
        return sum(self.bytes.values())

    def report(self, free_bytes):
        """One line per category and the total against free_bytes; flags an overrun."""
        gib = 2 ** 30
        lines = [f"{k:16s} {v / gib:8.3f} GiB" for k, v in self.bytes.items()]
        share = self.total / free_bytes if free_bytes else float("inf")
        lines.append(f"{'total':16s} {self.total / gib:8.3f} GiB of {free_bytes / gib:.1f} GiB free ({share:.0%})"
                     + ("  OVER BUDGET" if share > 1.0 else ""))
        return "\n".join(lines)
