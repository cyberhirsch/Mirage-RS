"""Mirage: a CUDA/OptiX path tracer for Blender."""

from . import engine


def register():
    engine.register()


def unregister():
    engine.unregister()
