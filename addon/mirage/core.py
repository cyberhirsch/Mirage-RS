"""ctypes binding for the native core (lib/mirage_core.dll). No bpy imports here,
so tests can load it from a plain Python interpreter."""

import ctypes
import os

import numpy as np

LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
LIB_NAME = "mirage_core.dll" if os.name == "nt" else "libmirage_core.so"

_c_float_p = ctypes.POINTER(ctypes.c_float)
_c_uint32_p = ctypes.POINTER(ctypes.c_uint32)

_vec3 = ctypes.c_float * 3


CAMERA_PERSPECTIVE, CAMERA_ORTHOGRAPHIC, CAMERA_OSL = 0, 1, 2


class Camera(ctypes.Structure):
    _fields_ = [
        ("origin", _vec3),
        ("lower_left", _vec3),
        ("right", _vec3),
        ("up", _vec3),
        ("forward", _vec3),
        ("ortho", ctypes.c_int32),
        ("sensor_size", ctypes.c_float * 2),
        ("aperture_size", ctypes.c_float),
        ("aperture_ratio", ctypes.c_float),
        ("focal_distance", ctypes.c_float),
        ("raster", ctypes.c_float * 4),
        ("lens_radius", ctypes.c_float),
        ("aperture_blades", ctypes.c_int32),
        ("aperture_rotation", ctypes.c_float),
        ("motion", ctypes.c_int32),
        ("origin1", _vec3),
        ("lower_left1", _vec3),
        ("right1", _vec3),
        ("up1", _vec3),
        ("forward1", _vec3),
    ]

    @classmethod
    def make(cls, origin, lower_left, right, up, forward, ortho=False):
        cam = cls()
        for name, value in (("origin", origin), ("lower_left", lower_left),
                            ("right", right), ("up", up), ("forward", forward)):
            getattr(cam, name)[:] = [float(v) for v in value]
        cam.ortho = CAMERA_ORTHOGRAPHIC if ortho else CAMERA_PERSPECTIVE
        cam.aperture_ratio = 1.0
        return cam

    def set_motion(self, close):
        """Camera motion blur: self is the pose at shutter open, close the one at shutter close."""
        self.motion = 1
        for name in ("origin", "lower_left", "right", "up", "forward"):
            getattr(self, name + "1")[:] = list(getattr(close, name))
        return self

    def set_dof(self, lens_radius, focal_distance, blades=0, rotation=0.0, ratio=1.0):
        """Thin-lens depth of field of a perspective camera, as Cycles samples it."""
        self.lens_radius = float(lens_radius)
        self.focal_distance = float(focal_distance)
        self.aperture_blades = int(blades)
        self.aperture_rotation = float(rotation)
        self.aperture_ratio = float(ratio) if ratio > 0 else 1.0
        return self

    @classmethod
    def make_osl(cls, origin, right, up, forward, sensor_size, aperture_size, aperture_ratio,
                 focal_distance):
        """Camera for an OSL camera shader: right, up, forward are the unit axes of
        Cycles' camera space (x right, y up, z forward) in the world."""
        cam = cls.make(origin, (0, 0, 0), right, up, forward)
        cam.ortho = CAMERA_OSL
        cam.sensor_size[:] = [float(v) for v in sensor_size]
        cam.aperture_size = float(aperture_size)
        cam.aperture_ratio = float(aperture_ratio)
        cam.focal_distance = float(focal_distance)
        return cam


MAT_CONSTANT_METAL_FRESNEL = 1
MAT_FULL_TRANSMISSION_TINT = 2  # Glass BSDF; Principled tints refraction by sqrt(base colour)
NORMAL_TANGENT, NORMAL_OBJECT, NORMAL_WORLD, NORMAL_DIRECT = range(4)
VISIBLE_CAMERA, VISIBLE_SHADOW, VISIBLE_DIFFUSE, VISIBLE_GLOSSY, VISIBLE_TRANSMISSION = 1, 2, 4, 8, 16
VISIBLE_ALL = 31


class Material(ctypes.Structure):
    _fields_ = [
        ("base_color", _vec3),
        ("base_color_tex", ctypes.c_int32),
        ("specular_tint", _vec3),
        ("roughness_tex", ctypes.c_int32),
        ("emission_color", _vec3),
        ("emission_tex", ctypes.c_int32),
        ("roughness", ctypes.c_float),
        ("metallic", ctypes.c_float),
        ("ior", ctypes.c_float),
        ("specular_ior_level", ctypes.c_float),
        ("transmission", ctypes.c_float),
        ("emission_strength", ctypes.c_float),
        ("metallic_tex", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("normal_tex", ctypes.c_int32),
        ("normal_space", ctypes.c_int32),
        ("normal_strength", ctypes.c_float),
        ("bump_tex", ctypes.c_int32),
        ("bump_strength", ctypes.c_float),
        ("bump_distance", ctypes.c_float),
        ("bump_step", ctypes.c_float * 2),
        ("closure", ctypes.c_int32),
        ("num_closures", ctypes.c_int32),
        ("extra_closures", ctypes.c_int32),
        ("weight", ctypes.c_float),
        ("weight_reg", ctypes.c_int32),
        ("program", ctypes.c_int32),
        ("program_length", ctypes.c_int32),
        ("material_flags", ctypes.c_int32),
        ("base_color_reg", ctypes.c_int32),
        ("roughness_reg", ctypes.c_int32),
        ("metallic_reg", ctypes.c_int32),
        ("transmission_reg", ctypes.c_int32),
        ("emission_color_reg", ctypes.c_int32),
        ("emission_strength_reg", ctypes.c_int32),
        ("normal_reg", ctypes.c_int32),
        ("bump_reg", ctypes.c_int32),
        ("specular_reg", ctypes.c_int32),
        ("coat_weight", ctypes.c_float),
        ("coat_roughness", ctypes.c_float),
        ("coat_ior", ctypes.c_float),
        ("coat_tint", _vec3),
        ("sheen_weight", ctypes.c_float),
        ("sheen_roughness", ctypes.c_float),
        ("sheen_tint", _vec3),
        ("anisotropic", ctypes.c_float),
        ("anisotropic_rotation", ctypes.c_float),
        ("coat_weight_reg", ctypes.c_int32),
        ("coat_roughness_reg", ctypes.c_int32),
        ("coat_tint_reg", ctypes.c_int32),
        ("sheen_weight_reg", ctypes.c_int32),
        ("sheen_tint_reg", ctypes.c_int32),
        ("anisotropic_reg", ctypes.c_int32),
        ("tangent_reg", ctypes.c_int32),
        ("displace_reg", ctypes.c_int32),
        ("subsurface_weight", ctypes.c_float),
        ("subsurface_radius", ctypes.c_float * 3),
        ("subsurface_anisotropy", ctypes.c_float),
        ("subsurface_ior", ctypes.c_float),
        ("subsurface_method", ctypes.c_int32),
        ("subsurface_weight_reg", ctypes.c_int32),
        ("subsurface_scale_reg", ctypes.c_int32),
        ("anisotropic_rotation_reg", ctypes.c_int32),
        ("displace_vector_reg", ctypes.c_int32),
        ("abbe", ctypes.c_float),  # dispersion: Abbe number, 0 = none
        ("coat_normal_reg", ctypes.c_int32),
    ]


REG_FIELDS = ("weight_reg", "base_color_reg", "roughness_reg", "metallic_reg", "transmission_reg",
              "emission_color_reg", "emission_strength_reg", "normal_reg", "bump_reg", "specular_reg",
              "coat_weight_reg", "coat_roughness_reg", "coat_tint_reg", "sheen_weight_reg", "sheen_tint_reg",
              "anisotropic_reg", "tangent_reg", "displace_reg", "subsurface_weight_reg",
              "subsurface_scale_reg", "anisotropic_rotation_reg", "displace_vector_reg", "coat_normal_reg")
SSS_RANDOM_WALK, SSS_RANDOM_WALK_SKIN, SSS_BURLEY = range(3)
CLOSURE_PRINCIPLED, CLOSURE_TRANSLUCENT, CLOSURE_TRANSPARENT, CLOSURE_EMISSION, CLOSURE_HOLDOUT = range(5)
# Volume closures (compile_volume, export.volume_for). Their weight is mix weight times
# density. Scatter: base_color = scattering colour, anisotropic = Henyey-Greenstein g.
# Absorption: base_color = absorption colour. Emission closures are shared with surfaces.
CLOSURE_VOLUME_SCATTER, CLOSURE_VOLUME_ABSORPTION = 5, 6
MATERIAL_TRANSPARENT, MATERIAL_LIGHT_PATH, MATERIAL_NO_NEE, MATERIAL_VOLUME_BOUNDARY = 1, 2, 4, 8


class NodeOp(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int32) for name in ("op", "dst", "a", "b", "c", "i0", "flags", "pad")] + [
        ("k", ctypes.c_float * 4)]


def material(base_color=(0.8, 0.8, 0.8), roughness=0.5, metallic=0.0, ior=1.5,
             specular_ior_level=0.5, specular_tint=(1.0, 1.0, 1.0), transmission=0.0,
             emission_color=(1.0, 1.0, 1.0), emission_strength=0.0, base_color_tex=-1,
             roughness_tex=-1, metallic_tex=-1, emission_tex=-1, flags=0, normal_tex=-1,
             normal_space=0, normal_strength=1.0, bump_tex=-1, bump_strength=1.0, bump_distance=1.0,
             bump_step=(1.0 / 1024, 1.0 / 1024), closure=CLOSURE_PRINCIPLED, weight=1.0, sheen_weight=0.0, **regs):
    """A core Material with Principled BSDF defaults."""
    m = Material()
    m.base_color[:] = [float(c) for c in base_color[:3]]
    m.specular_tint[:] = [float(c) for c in specular_tint[:3]]
    m.emission_color[:] = [float(c) for c in emission_color[:3]]
    m.roughness = roughness
    m.metallic = metallic
    m.ior = ior
    m.specular_ior_level = specular_ior_level
    m.transmission = transmission
    m.emission_strength = emission_strength
    m.base_color_tex = base_color_tex
    m.roughness_tex = roughness_tex
    m.metallic_tex = metallic_tex
    m.emission_tex = emission_tex
    m.flags = flags
    m.normal_tex = normal_tex
    m.normal_space = normal_space
    m.normal_strength = normal_strength
    m.bump_tex = bump_tex
    m.bump_strength = bump_strength
    m.bump_distance = bump_distance
    m.bump_step[:] = [float(v) for v in bump_step]
    m.coat_roughness = 0.03
    m.coat_ior = 1.5
    m.coat_tint[:] = [1.0, 1.0, 1.0]
    m.sheen_weight = sheen_weight
    m.sheen_roughness = 0.5
    m.sheen_tint[:] = [1.0, 1.0, 1.0]
    m.closure = closure
    m.num_closures = 1
    m.weight = weight
    m.program = -1
    for name in REG_FIELDS:
        setattr(m, name, int(regs.pop(name, -1)))
    if regs:
        raise TypeError(f"unknown material fields: {sorted(regs)}")
    return m


def diffuse(color):
    """Pure Lambertian material, as Blender's Diffuse BSDF."""
    return material(base_color=color, specular_ior_level=0.0)


LIGHT_POINT, LIGHT_SPOT, LIGHT_SUN, LIGHT_AREA_RECT, LIGHT_AREA_DISK = range(5)
LIGHT_VISIBLE_CAMERA = 1
LIGHT_LINKED = 2
VOLUME_SAMPLE_MIS, VOLUME_SAMPLE_DISTANCE, VOLUME_SAMPLE_EQUIANGULAR = range(3)
LIGHT_SHADOW_LINKED = 4  # blocker set in bits 16-20, see Session.set_shadow_sets
LIGHT_HIDE_DIFFUSE, LIGHT_HIDE_GLOSSY, LIGHT_HIDE_TRANSMISSION, LIGHT_HIDE_SCATTER = 1 << 24, 1 << 25, 1 << 26, 1 << 27
MESH_ROUND = 1  # Session.set_mesh_flags: hair tubes, point spheres


class Light(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int32),
        ("position", _vec3),
        ("direction", _vec3),
        ("u", _vec3),
        ("v", _vec3),
        ("radius", ctypes.c_float),
        ("emission", _vec3),
        ("spot_cos_half", ctypes.c_float),
        ("spot_smooth", ctypes.c_float),
        ("area", ctypes.c_float),
        ("weight", ctypes.c_float),
        ("flags", ctypes.c_int32),
        ("spread", ctypes.c_float),
    ]


# Cycles' defaults for Session.set_settings(integrator=...).
INTEGRATOR_DEFAULTS = dict(max_diffuse_bounces=4, max_glossy_bounces=4, max_transmission_bounces=12,
                           max_transparent_bounces=8, clamp_direct=0.0, clamp_indirect=10.0,
                           filter_glossy=1.0, caustics_reflective=True, caustics_refractive=True,
                           light_threshold=0.01, max_volume_bounces=0,
                           min_light_bounces=0, min_transparent_bounces=0)


class Settings(ctypes.Structure):
    _fields_ = [
        ("world_color", _vec3),
        ("max_bounces", ctypes.c_uint32),
        ("transparent_background", ctypes.c_int32),
        ("seed", ctypes.c_uint32),
        ("adaptive_threshold", ctypes.c_float),
        ("adaptive_min_samples", ctypes.c_uint32),
        ("npr", ctypes.c_int32),
        ("npr_bands", ctypes.c_uint32),
        ("npr_shadows", ctypes.c_int32),
        ("npr_specular", ctypes.c_float),
        ("npr_line_width", ctypes.c_float),
        ("npr_line_color", _vec3),
        ("npr_crease_angle", ctypes.c_float),
        ("npr_depth_threshold", ctypes.c_float),
        ("npr_fill", ctypes.c_float),
        ("use_integrator", ctypes.c_int32),
        ("max_diffuse_bounces", ctypes.c_uint32),
        ("max_glossy_bounces", ctypes.c_uint32),
        ("max_transmission_bounces", ctypes.c_uint32),
        ("max_transparent_bounces", ctypes.c_uint32),
        ("clamp_direct", ctypes.c_float),
        ("clamp_indirect", ctypes.c_float),
        ("filter_glossy", ctypes.c_float),
        ("caustics_reflective", ctypes.c_int32),
        ("caustics_refractive", ctypes.c_int32),
        ("light_threshold", ctypes.c_float),
        ("npr_use_bands", ctypes.c_int32),
        ("npr_strokes", ctypes.c_int32),
        ("npr_stroke_size", ctypes.c_float),
        ("npr_stroke_stretch", ctypes.c_float),
        ("npr_stroke_strength", ctypes.c_float),
        ("npr_stroke_anchor", ctypes.c_int32),
        ("npr_stroke_shape", ctypes.c_int32),
        ("npr_stroke_hue", ctypes.c_float),
        ("npr_stroke_value", ctypes.c_float),
        ("npr_erode", ctypes.c_float),
        ("npr_spill", ctypes.c_float),
        ("npr_brush_noise", ctypes.c_float),
        ("glare_strength", ctypes.c_float),
        ("glare_veil", ctypes.c_float),
        ("glare_threshold", ctypes.c_float),
        ("glare_fstop", ctypes.c_float),
        ("glare_pixel_pitch", ctypes.c_float),
        ("glare_blades", ctypes.c_int32),
        ("glare_rotation", ctypes.c_float),
        ("glare_ratio", ctypes.c_float),
        ("lens_baked", ctypes.c_int32),
        ("clip_count", ctypes.c_int32),
        ("clip_planes", ctypes.c_float * 16),
        ("max_volume_bounces", ctypes.c_uint32),
        ("light_path_full_weight", ctypes.c_int32),
        ("light_selection", ctypes.c_int32),
        ("clip_box_count", ctypes.c_int32),
        ("clip_boxes", ctypes.c_float * 48),
        ("clip_box_cut", ctypes.c_uint32),
        ("min_light_bounces", ctypes.c_uint32),
        ("min_transparent_bounces", ctypes.c_uint32),
        ("launch_samples", ctypes.c_uint32),
    ]


class Volume(ctypes.Structure):
    """TlxVolume: a homogeneous medium inside a material's meshes."""
    _fields_ = [
        ("material", ctypes.c_uint32),
        ("scatter", ctypes.c_float * 3),
        ("absorption", ctypes.c_float * 3),
        ("emission", ctypes.c_float * 3),
        ("anisotropy", ctypes.c_float),
        ("closures", ctypes.c_int32),
        ("num_closures", ctypes.c_int32),
        ("no_extinction", ctypes.c_int32),
        ("majorant", ctypes.c_float),
        ("sampling", ctypes.c_int32),  # VOLUME_SAMPLE_*
    ]


class Stats(ctypes.Structure):
    _fields_ = [("samples", ctypes.c_uint32), ("active_pixels", ctypes.c_uint32)]


class Realtime(ctypes.Structure):
    """Real-time frame settings (TlxRealtime)."""
    _fields_ = [
        ("frame", ctypes.c_uint32),
        ("reset", ctypes.c_int32),
        ("restir", ctypes.c_int32),
        ("restir_candidates", ctypes.c_uint32),
        ("restir_spatial", ctypes.c_uint32),
        ("restir_temporal", ctypes.c_int32),
        ("radiance_cache", ctypes.c_int32),
        ("denoise", ctypes.c_int32),
        ("cache_cell_scale", ctypes.c_float),
        ("restir_flags", ctypes.c_int32),
        ("max_bounces", ctypes.c_uint32),
        ("readback", ctypes.c_int32),
        ("history_frames", ctypes.c_uint32),
    ]

    @classmethod
    def make(cls, frame, reset=False, restir=True, candidates=8, spatial=3, temporal=True,
             radiance_cache=True, denoise=True, cache_cell_scale=0.01, restir_flags=0, max_bounces=0,
             history_frames=32):
        """denoise: False/0 off, True/1 temporal, 2 half-size render with 2x upscaling."""
        return cls(frame, int(reset), int(restir), candidates, spatial, int(temporal), int(radiance_cache),
                   int(denoise), cache_cell_scale, restir_flags, max_bounces, 0, history_frames)


class FrameStats(ctypes.Structure):
    _fields_ = [(n, ctypes.c_float) for n in ("build_ms", "restir_ms", "path_ms", "cache_ms", "denoise_ms",
                                              "total_ms")] + [("ias_refit", ctypes.c_int32),
                                                              ("gas_refits", ctypes.c_uint32),
                                                              ("enqueue_ms", ctypes.c_float),
                                                              ("lens_reprojection", ctypes.c_int32),
                                                              ("lens_bake_ms", ctypes.c_float),
                                                              ("lens_folded", ctypes.c_float),
                                                              ("lens_noisy", ctypes.c_int32),
                                                              ("pipeline_bound", ctypes.c_uint32),
                                                              ("still_samples", ctypes.c_uint32)]

    def as_dict(self):
        return {name: getattr(self, name) for name, _ in self._fields_}


class PointStats(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint64), ("resident", ctypes.c_int32)] + [
        (n, ctypes.c_float) for n in ("read_ms", "sort_ms", "encode_ms", "upload_ms", "shade_ms", "splat_ms")] + [
        ("samples", ctypes.c_uint32), ("device_bytes", ctypes.c_uint64), ("host_bytes", ctypes.c_uint64)]

    def as_dict(self):
        return {name: getattr(self, name) for name, _ in self._fields_}


PASS_COMBINED, PASS_ALBEDO, PASS_DENOISING_NORMAL, PASS_NORMAL, PASS_DENOISED, PASS_FLOW, PASS_GLARE = range(7)


TEX_RGBA8_SRGB, TEX_RGBA8_LINEAR, TEX_RGBA16F, TEX_RGBA32F, TEX_RGBA16_SRGB = range(5)
FILTER_LINEAR, FILTER_CLOSEST = range(2)
WRAP_REPEAT, WRAP_EXTEND, WRAP_CLIP = range(3)

_lib = None


def lib():
    global _lib
    if _lib is not None:
        return _lib
    path = os.path.join(LIB_DIR, LIB_NAME)
    if not os.path.exists(path):
        raise RuntimeError(f"Native core not built: {path} is missing")
    l = ctypes.CDLL(path)
    l.tlx_version.restype = ctypes.c_char_p
    l.tlx_last_error.restype = ctypes.c_char_p
    l.tlx_create.argtypes = [ctypes.c_char_p]
    l.tlx_create.restype = ctypes.c_void_p
    l.tlx_destroy.argtypes = [ctypes.c_void_p]
    l.tlx_destroy.restype = None
    l.tlx_pending_compiles.argtypes = []
    l.tlx_pending_compiles.restype = ctypes.c_uint
    l.tlx_prefetch_modules.argtypes = [ctypes.c_void_p]
    l.tlx_kernel_ready.argtypes = [ctypes.c_char_p]
    l.tlx_stroke_cell_capacity.argtypes = [ctypes.c_uint32]
    l.tlx_stroke_cell_capacity.restype = ctypes.c_uint32
    l.tlx_build_stroke_cells.argtypes = [ctypes.POINTER(ctypes.c_int32), _c_float_p, ctypes.c_uint32,
                                         ctypes.POINTER(ctypes.c_int32), _c_float_p]
    l.tlx_set_stroke_cells.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), _c_float_p, ctypes.c_uint32]
    l.tlx_stroke_table.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                   ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
                                   ctypes.c_longlong, ctypes.c_float, ctypes.POINTER(ctypes.c_int32),
                                   ctypes.POINTER(ctypes.c_float)]
    l.tlx_clear_scene.argtypes = [ctypes.c_void_p]
    l.tlx_clear_instances.argtypes = [ctypes.c_void_p]
    l.tlx_remove_mesh.argtypes = [ctypes.c_void_p, ctypes.c_int]
    l.tlx_remove_texture.argtypes = [ctypes.c_void_p, ctypes.c_int]
    l.tlx_bake_world.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
                                 ctypes.c_uint32, ctypes.c_uint32, _c_float_p]
    l.tlx_set_decals.argtypes = [ctypes.c_void_p, _c_float_p, ctypes.c_uint32, _c_uint32_p, ctypes.c_uint32]
    l.tlx_set_points.argtypes = [ctypes.c_void_p, ctypes.c_char_p, _c_float_p, ctypes.c_float, _c_float_p,
                                 ctypes.c_float, ctypes.c_float, ctypes.c_uint32, _c_float_p, ctypes.c_float,
                                 ctypes.c_uint32, ctypes.c_uint32]
    l.tlx_clear_points.argtypes = [ctypes.c_void_p]
    l.tlx_get_point_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(PointStats)]
    l.tlx_set_stroke_table.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), _c_float_p, ctypes.c_uint32]
    l.tlx_set_camera_environment.argtypes = [ctypes.c_void_p, _c_float_p, ctypes.c_uint32, ctypes.c_uint32]
    l.tlx_set_environment.argtypes = [ctypes.c_void_p, _c_float_p, ctypes.c_uint32, ctypes.c_uint32,
                                      _c_float_p, _c_float_p]
    l.tlx_set_environment_transform.argtypes = [ctypes.c_void_p, _c_float_p, _c_float_p]
    l.tlx_add_mesh.argtypes = [ctypes.c_void_p, _c_float_p, ctypes.c_uint32,
                               _c_uint32_p, ctypes.c_uint32, _c_float_p, _c_float_p, _c_uint32_p]
    l.tlx_add_curves.argtypes = [ctypes.c_void_p, _c_float_p, ctypes.c_uint32, _c_uint32_p, ctypes.c_uint32,
                                 _c_uint32_p, ctypes.c_uint32, _c_float_p]
    l.tlx_update_curves.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_float_p, ctypes.c_uint32, _c_float_p]
    l.tlx_add_instance.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_float_p]
    l.tlx_add_instance_visible.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_float_p, ctypes.c_uint32]
    l.tlx_add_instances.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), _c_float_p,
                                    ctypes.POINTER(ctypes.c_uint32)]
    l.tlx_set_instance_motion.argtypes = [ctypes.c_void_p, ctypes.c_uint32, _c_uint32_p, _c_float_p, _c_float_p]
    l.tlx_add_texture.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    l.tlx_add_texture3d.argtypes = [ctypes.c_void_p, _c_float_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                    ctypes.c_uint32, ctypes.c_int32]
    l.tlx_set_mesh_colors.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_float_p]
    l.tlx_set_mesh_rest.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_float_p]
    l.tlx_set_mesh_rest_normals.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_float_p]
    l.tlx_set_mesh_flags.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    l.tlx_eval_displacement.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, _c_float_p, _c_float_p,
                                        _c_float_p, _c_float_p]
    l.tlx_set_instance_info.argtypes = [ctypes.c_void_p, _c_float_p, ctypes.c_uint32]
    l.tlx_set_shadow_sets.argtypes = [ctypes.c_void_p, _c_uint32_p, ctypes.c_uint32]
    l.tlx_set_emitter_links.argtypes = [ctypes.c_void_p, _c_uint32_p, ctypes.c_uint32]
    l.tlx_set_texture_tiles.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32]
    l.tlx_set_texture_associated.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    l.tlx_set_materials.argtypes = [ctypes.c_void_p, ctypes.POINTER(Material), ctypes.c_uint32]
    l.tlx_set_volumes.argtypes = [ctypes.c_void_p, ctypes.POINTER(Volume), ctypes.c_uint32]
    l.tlx_set_node_program.argtypes = [ctypes.c_void_p, ctypes.POINTER(NodeOp), ctypes.c_uint32, _c_float_p,
                                       ctypes.c_uint32]
    l.tlx_set_lights.argtypes = [ctypes.c_void_p, ctypes.POINTER(Light), ctypes.c_uint32]
    l.tlx_set_emissive_triangles.argtypes = [ctypes.c_void_p, _c_float_p, _c_float_p,
                                             _c_uint32_p, ctypes.c_uint32]
    l.tlx_set_emissive_instances.argtypes = [ctypes.c_void_p, _c_uint32_p, ctypes.c_uint32]
    l.tlx_set_camera.argtypes = [ctypes.c_void_p, ctypes.POINTER(Camera)]
    l.tlx_set_camera_shader.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    l.tlx_set_camera_textures.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    l.tlx_set_settings.argtypes = [ctypes.c_void_p, ctypes.POINTER(Settings)]
    l.tlx_render.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                             ctypes.c_uint32, _c_float_p]
    l.tlx_render_samples.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                     ctypes.c_uint32, ctypes.c_uint32, _c_float_p]
    l.tlx_get_pass.argtypes = [ctypes.c_void_p, ctypes.c_int32, _c_float_p]
    l.tlx_denoise.argtypes = [ctypes.c_void_p]
    l.tlx_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(Stats)]
    l.tlx_render_frame.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(Realtime),
                                   _c_float_p]
    l.tlx_get_frame_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(FrameStats)]
    l.tlx_frame_pixels.argtypes = [ctypes.c_void_p, ctypes.POINTER(_c_float_p)]
    l.tlx_update_mesh.argtypes = [ctypes.c_void_p, ctypes.c_int, _c_float_p, ctypes.c_uint32, _c_float_p]
    _lib = l
    return l


def pending_compiles():
    """Kernel modules compiling in the background right now (shared by every session)."""
    return int(lib().tlx_pending_compiles())


def kernel_ready():
    """Whether a new Session starts at once; if not, its kernel compile starts in the background."""
    return lib().tlx_kernel_ready(LIB_DIR.encode("utf-8")) != 0


def stroke_table(points, units, normals, ids, stretch):
    """Painted strokes' table (no GPU): keys (n, 4) int32 and summed normals (n, 3) float32, sorted by key."""
    p = np.ascontiguousarray(points, np.float32)
    u = None if units is None else np.ascontiguousarray(units, np.float32)
    n = np.ascontiguousarray(normals, np.float64)
    i = np.ascontiguousarray(ids, np.int32)
    keys = np.empty((len(p), 4), np.int32)
    summed = np.empty((len(p), 3), np.float32)
    rows = lib().tlx_stroke_table(_ptr(p, ctypes.c_float), None if u is None else _ptr(u, ctypes.c_float),
                                  _ptr(n, ctypes.c_double), _ptr(i, ctypes.c_int32), len(p), stretch,
                                  _ptr(keys, ctypes.c_int32), _ptr(summed, ctypes.c_float))
    if rows < 0:
        raise RuntimeError(lib().tlx_last_error().decode("utf-8", "replace"))
    return keys[:rows].copy(), summed[:rows].copy()


def stroke_cells(keys, normals):
    """The stroke table's hash table (no GPU, any thread), for Session.set_stroke_cells."""
    k = np.ascontiguousarray(keys, dtype=np.int32).reshape(-1)
    n = _floats(normals)
    count = len(k) // 4
    capacity = lib().tlx_stroke_cell_capacity(count)
    out_k = np.empty(capacity * 4, np.int32)
    out_n = np.empty(capacity * 4, np.float32)
    _check(lib().tlx_build_stroke_cells(_ptr(k, ctypes.c_int32), _ptr(n, ctypes.c_float), count,
                                        _ptr(out_k, ctypes.c_int32), _ptr(out_n, ctypes.c_float)))
    return out_k, out_n, capacity


def _check(result):
    if result < 0:
        raise RuntimeError(lib().tlx_last_error().decode("utf-8", "replace"))
    return result


def _ptr(array, ctype):
    return array.ctypes.data_as(ctypes.POINTER(ctype))


def _floats(a):
    return np.ascontiguousarray(a, dtype=np.float32).reshape(-1)


def _uints(a):
    return np.ascontiguousarray(a, dtype=np.uint32).reshape(-1)


class Session:
    def __init__(self):
        self._h = None
        l = lib()
        self._h = l.tlx_create(LIB_DIR.encode("utf-8"))
        if not self._h:
            raise RuntimeError(l.tlx_last_error().decode("utf-8", "replace"))

    def close(self):
        if self._h:
            lib().tlx_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def prefetch_modules(self):
        """Queues background compiles of the kernel modules used recently."""
        _check(lib().tlx_prefetch_modules(self._h))

    def clear_scene(self):
        _check(lib().tlx_clear_scene(self._h))

    def clear_instances(self):
        """Drops instances; meshes and textures stay for reuse."""
        _check(lib().tlx_clear_instances(self._h))

    def remove_mesh(self, mesh_id):
        _check(lib().tlx_remove_mesh(self._h, int(mesh_id)))

    def remove_texture(self, texture_id):
        _check(lib().tlx_remove_texture(self._h, int(texture_id)))

    def bake_world(self, program, length, result_reg, ray_flags, width, height):
        """(height, width, 4) float32 of a world program over an equirectangular map."""
        out = np.empty((height, width, 4), dtype=np.float32)
        _check(lib().tlx_bake_world(self._h, program, length, result_reg, ray_flags, width, height,
                                    _ptr(out, ctypes.c_float)))
        return out

    def set_decals(self, decals=None, instance_layers=None):
        """Dekal decals: decals (n, 48) float32 (decals.export), instance_layers (instances,)
        receiver layer bits; None or empty removes them."""
        d = _floats(decals) if decals is not None and len(decals) else None
        layers = _uints(instance_layers) if instance_layers is not None and len(instance_layers) else None
        _check(lib().tlx_set_decals(self._h, _ptr(d, ctypes.c_float) if d is not None else None,
                                    0 if d is None else d.size // 48,
                                    _ptr(layers, ctypes.c_uint32) if layers is not None else None,
                                    0 if layers is None else layers.size))

    def set_points(self, path, transform=None, radius=0.01, albedo=(0.8, 0.8, 0.8), opacity=1.0, g=0.0, samples=64,
                   ambient=(0.0, 0.0, 0.0), ao_distance=0.0, ao_rays=1, ao_smooth=0):
        """Point splats from a TLXP file (core/src/points.h) into final renders. transform:
        object to world, 3 x 4 (or 4 x 4) row major; None = identity. ambient: rgb radiance
        around the points, times their AO by the scene within ao_distance (0 = no AO)."""
        t = np.eye(4, dtype=np.float32)[:3] if transform is None else np.asarray(transform, np.float32)[:3]
        t = np.ascontiguousarray(t.reshape(12))
        a = np.ascontiguousarray(np.asarray(albedo, np.float32).reshape(3))
        amb = np.ascontiguousarray(np.asarray(ambient, np.float32).reshape(3))
        _check(lib().tlx_set_points(self._h, os.fsencode(path), _ptr(t, ctypes.c_float), float(radius),
                                    _ptr(a, ctypes.c_float), float(opacity), float(g), int(samples),
                                    _ptr(amb, ctypes.c_float), float(ao_distance), int(ao_rays), int(ao_smooth)))

    def clear_points(self):
        _check(lib().tlx_clear_points(self._h))

    def point_stats(self):
        s = PointStats()
        _check(lib().tlx_get_point_stats(self._h, ctypes.byref(s)))
        return s.as_dict()

    def set_stroke_table(self, keys=None, normals=None):
        """Painted-stroke cells: keys (n, 4) int32 (x, y, z, mesh id or -1), normals (n, 3)."""
        if keys is None or len(keys) == 0:
            _check(lib().tlx_set_stroke_table(self._h, None, None, 0))
            return
        k = np.ascontiguousarray(keys, dtype=np.int32).reshape(-1)
        n = _floats(normals)
        _check(lib().tlx_set_stroke_table(self._h, _ptr(k, ctypes.c_int32), _ptr(n, ctypes.c_float), len(k) // 4))

    def set_stroke_cells(self, keys, normals, capacity):
        """Uploads stroke_cells' result."""
        _check(lib().tlx_set_stroke_cells(self._h, _ptr(keys, ctypes.c_int32), _ptr(normals, ctypes.c_float), capacity))

    def set_camera_environment(self, pixels=None, width=0, height=0):
        """What camera rays see of the world (None: the environment)."""
        data = _floats(pixels) if pixels is not None else None
        _check(lib().tlx_set_camera_environment(self._h, _ptr(data, ctypes.c_float) if data is not None else None,
                                                width, height))

    def set_environment(self, pixels=None, width=0, height=0, scale=(1, 1, 1), rotation=None):
        """pixels: (H, W, 4) or flat float32 RGBA, linear, rows bottom to top; None removes it.
        rotation: 3x3 world-to-texture rotation or None."""
        if pixels is None:
            _check(lib().tlx_set_environment(self._h, None, 0, 0, None, None))
            return
        data = _floats(pixels)
        if data.size != width * height * 4:
            raise ValueError("environment must hold width * height RGBA pixels")
        s = _floats(scale)
        r = _floats(rotation) if rotation is not None else None
        _check(lib().tlx_set_environment(self._h, _ptr(data, ctypes.c_float), width, height,
                                         _ptr(s, ctypes.c_float),
                                         _ptr(r, ctypes.c_float) if r is not None else None))

    def set_environment_transform(self, scale, rotation):
        """Strength and rotation of the current map, as in set_environment; keeps its importance grid."""
        s, r = _floats(scale), _floats(rotation)
        _check(lib().tlx_set_environment_transform(self._h, _ptr(s, ctypes.c_float), _ptr(r, ctypes.c_float)))

    def add_mesh(self, positions, indices, corner_normals, corner_uvs=None, triangle_materials=None):
        """positions (N,3), indices (T,3), corner_normals (T,3,3), corner_uvs (T,3,2) or None,
        triangle_materials (T,) material ids or None."""
        pos = _floats(positions)
        idx = _uints(indices)
        nrm = _floats(corner_normals)
        num_tris = idx.size // 3
        if nrm.size != num_tris * 9:
            raise ValueError("corner_normals must hold 3 normals per triangle")
        uv_ptr = mat_ptr = None
        if corner_uvs is not None:
            uvs = _floats(corner_uvs)
            if uvs.size != num_tris * 6:
                raise ValueError("corner_uvs must hold 3 UVs per triangle")
            uv_ptr = _ptr(uvs, ctypes.c_float)
        if triangle_materials is not None:
            mats = _uints(triangle_materials)
            if mats.size != num_tris:
                raise ValueError("triangle_materials must hold one id per triangle")
            mat_ptr = _ptr(mats, ctypes.c_uint32)
        return _check(lib().tlx_add_mesh(self._h, _ptr(pos, ctypes.c_float), pos.size // 3,
                                         _ptr(idx, ctypes.c_uint32), num_tris,
                                         _ptr(nrm, ctypes.c_float), uv_ptr, mat_ptr))

    def add_instance(self, mesh_id, matrix, visibility=VISIBLE_ALL):
        """matrix: 4x4 or 3x4 object-to-world, row-major; visibility: VISIBLE_* bits."""
        m = np.ascontiguousarray(np.asarray(matrix, dtype=np.float32)[:3, :4]).reshape(-1)
        _check(lib().tlx_add_instance_visible(self._h, int(mesh_id), _ptr(m, ctypes.c_float), int(visibility)))

    def add_instances(self, mesh_ids, matrices, visibility):
        """Many instances at once: mesh ids (n), 3x4 or 4x4 matrices (n, 3|4, 4), VISIBLE_* bits (n)."""
        ids = np.ascontiguousarray(mesh_ids, dtype=np.int32)
        if len(ids) == 0:
            return
        m = np.ascontiguousarray(np.asarray(matrices, dtype=np.float32).reshape(len(ids), -1, 4)[:, :3, :])
        vis = np.ascontiguousarray(visibility, dtype=np.uint32)
        if len(vis) != len(ids):
            raise ValueError("one visibility mask per instance")
        _check(lib().tlx_add_instances(self._h, len(ids), _ptr(ids, ctypes.c_int32), _ptr(m, ctypes.c_float),
                                       _ptr(vis, ctypes.c_uint32)))

    def set_instance_motion(self, instances, opens, closes):
        """Object motion blur: instance indices (n) and their matrices at shutter open and
        close ((n, 3|4, 4) each); empty clears."""
        idx = np.ascontiguousarray(instances, dtype=np.uint32)
        if len(idx) == 0:
            _check(lib().tlx_set_instance_motion(self._h, 0, None, None, None))
            return
        o = np.ascontiguousarray(np.asarray(opens, dtype=np.float32).reshape(len(idx), -1, 4)[:, :3, :])
        c = np.ascontiguousarray(np.asarray(closes, dtype=np.float32).reshape(len(idx), -1, 4)[:, :3, :])
        _check(lib().tlx_set_instance_motion(self._h, len(idx), _ptr(idx, ctypes.c_uint32), _ptr(o, ctypes.c_float),
                                             _ptr(c, ctypes.c_float)))

    def add_texture(self, pixels, width, height, fmt, filter=FILTER_LINEAR, wrap=WRAP_REPEAT):
        """pixels: uint8 (RGBA8 formats), uint16 (RGBA16_SRGB), float16 (RGBA16F) or float32 (RGBA32F) array,
        rows bottom to top."""
        dtype = {TEX_RGBA16F: np.float16, TEX_RGBA32F: np.float32, TEX_RGBA16_SRGB: np.uint16}.get(fmt, np.uint8)
        data = np.ascontiguousarray(pixels, dtype=dtype).reshape(-1)
        if data.size != width * height * 4:
            raise ValueError("texture must hold width * height RGBA pixels")
        return _check(lib().tlx_add_texture(self._h, data.ctypes.data_as(ctypes.c_void_p),
                                            width, height, fmt, filter, wrap))

    def add_texture3d(self, values, filter=FILTER_LINEAR):
        """values: (depth, height, width) or (depth, height, width, 4) float32 voxels."""
        data = np.ascontiguousarray(values, dtype=np.float32)
        channels = 1 if data.ndim == 3 else data.shape[3]
        if data.ndim not in (3, 4) or channels not in (1, 4):
            raise ValueError("3D texture must be (d, h, w) or (d, h, w, 4)")
        d, h, w = data.shape[:3]
        return _check(lib().tlx_add_texture3d(self._h, _ptr(data.reshape(-1), ctypes.c_float), w, h, d, channels,
                                              filter))

    def set_mesh_colors(self, mesh_id, corner_colors):
        """corner_colors: (triangles, 3, 4) linear RGBA, or None to remove."""
        if corner_colors is None:
            _check(lib().tlx_set_mesh_colors(self._h, mesh_id, None))
            return
        data = _floats(corner_colors)
        _check(lib().tlx_set_mesh_colors(self._h, mesh_id, _ptr(data, ctypes.c_float)))

    def eval_displacement(self, material, positions, normals, uvs, object_to_world, texture_space=None):
        """True displacement: material's Displacement output at mesh vertices (object-space
        positions and normals (n, 3), UVs (n, 2)); texture_space: 8 floats as in
        set_instance_info, or None; returns object-space offsets (n, 3)."""
        n = len(positions)
        pts = np.zeros((n, 8), np.float32)
        pts[:, 0:3], pts[:, 3:6], pts[:, 6:8] = positions, normals, uvs
        m = np.ascontiguousarray(np.asarray(object_to_world, np.float32)[:3, :4])
        out = np.zeros((n, 3), np.float32)
        tex = None if texture_space is None else np.ascontiguousarray(np.asarray(texture_space, np.float32))
        _check(lib().tlx_eval_displacement(self._h, int(material), n, _ptr(pts, ctypes.c_float),
                                           _ptr(m, ctypes.c_float),
                                           _ptr(tex, ctypes.c_float) if tex is not None else None,
                                           _ptr(out, ctypes.c_float)))
        return out

    def set_mesh_flags(self, mesh_id, flags):
        """MESH_ROUND: the mesh stands for a round surface (hair tubes, point spheres)."""
        _check(lib().tlx_set_mesh_flags(self._h, mesh_id, int(flags)))

    def set_mesh_rest_normals(self, mesh_id, corner_normals):
        """corner_normals: (triangles, 3, 3) undisplaced object-space normals, or None."""
        data = None if corner_normals is None else _floats(corner_normals)
        _check(lib().tlx_set_mesh_rest_normals(self._h, mesh_id,
                                               _ptr(data, ctypes.c_float) if data is not None else None))

    def set_mesh_rest(self, mesh_id, corner_positions):
        """corner_positions: (triangles, 3, 3) object-space rest positions, or None to remove."""
        if corner_positions is None:
            _check(lib().tlx_set_mesh_rest(self._h, mesh_id, None))
            return
        data = _floats(corner_positions)
        _check(lib().tlx_set_mesh_rest(self._h, mesh_id, _ptr(data, ctypes.c_float)))

    def set_instance_info(self, info):
        """info: (instances, 20) floats, see tlx_set_instance_info."""
        data = _floats(info if len(info) else np.zeros((1, 20), dtype=np.float32))
        _check(lib().tlx_set_instance_info(self._h, _ptr(data, ctypes.c_float), len(info)))

    def set_shadow_sets(self, masks=None):
        """Shadow linking: a uint32 blocker mask per instance (tlx_set_shadow_sets); None clears."""
        data = np.ascontiguousarray(masks if masks is not None and len(masks) else np.zeros(1), dtype=np.uint32)
        count = len(masks) if masks is not None else 0
        _check(lib().tlx_set_shadow_sets(self._h, _ptr(data, ctypes.c_uint32), count))

    def set_emitter_links(self, links=None):
        """Linking of emissive meshes, a uint32 per instance: receiver set + 1 in the low 16 bits,
        blocker set + 1 above; None clears."""
        data = np.ascontiguousarray(links if links is not None and len(links) else np.zeros(1), dtype=np.uint32)
        count = len(links) if links is not None else 0
        _check(lib().tlx_set_emitter_links(self._h, _ptr(data, ctypes.c_uint32), count))

    def set_texture_tiles(self, texture, cols, rows):
        """Marks texture as a UDIM atlas of cols x rows bordered tiles (tlx_set_texture_tiles)."""
        _check(lib().tlx_set_texture_tiles(self._h, texture, cols, rows))

    def set_texture_associated(self, texture, associated):
        """Marks texture's colour as premultiplied by alpha (tlx_set_texture_associated)."""
        _check(lib().tlx_set_texture_associated(self._h, texture, int(bool(associated))))

    def set_node_program(self, ops, consts):
        """ops: list of NodeOp; consts: (N, 4) float array of matrices and lookup tables."""
        arr = (NodeOp * max(len(ops), 1))(*ops)
        c = _floats(consts if len(consts) else np.zeros((1, 4), dtype=np.float32))
        _check(lib().tlx_set_node_program(self._h, arr, len(ops), _ptr(c, ctypes.c_float), c.size // 4))

    def set_materials(self, materials):
        """materials: sequence of core.Material; index = material id."""
        arr = (Material * len(materials))(*materials)
        _check(lib().tlx_set_materials(self._h, arr, len(materials)))

    def set_volumes(self, volumes):
        """volumes: sequence of core.Volume, at most one per material id."""
        arr = (Volume * max(len(volumes), 1))(*volumes)
        _check(lib().tlx_set_volumes(self._h, arr, len(volumes)))

    def set_lights(self, lights):
        arr = (Light * len(lights))(*lights)
        _check(lib().tlx_set_lights(self._h, arr, len(lights)))

    def set_emissive_triangles(self, positions, corner_uvs, materials, instances=None):
        """positions (T,3,3) world space, corner_uvs (T,3,2) or None, materials (T,),
        instances (T,) or None: each triangle's instance, for object-space emission."""
        mats = _uints(materials)
        if mats.size == 0:
            _check(lib().tlx_set_emissive_triangles(self._h, None, None, None, 0))
            return
        pos = _floats(positions)
        uv_ptr = None
        if corner_uvs is not None:
            uvs = _floats(corner_uvs)
            uv_ptr = _ptr(uvs, ctypes.c_float)
        _check(lib().tlx_set_emissive_triangles(self._h, _ptr(pos, ctypes.c_float), uv_ptr,
                                                _ptr(mats, ctypes.c_uint32), mats.size))
        if instances is not None:
            inst = _uints(instances)
            _check(lib().tlx_set_emissive_instances(self._h, _ptr(inst, ctypes.c_uint32), inst.size))

    def set_camera(self, camera):
        _check(lib().tlx_set_camera(self._h, ctypes.byref(camera)))

    def set_camera_shader(self, camera_ptx=None, entry=None, shadeops_ptx=None):
        """OSL camera shader compiled for OptiX (see osl_camera.py); None removes it."""
        enc = lambda t: t.encode("utf-8") if t is not None else None  # noqa: E731
        _check(lib().tlx_set_camera_shader(self._h, enc(camera_ptx), enc(entry), enc(shadeops_ptx)))

    def set_camera_textures(self, ids=()):
        """Texture ids for the camera shader's texture() slots (-1 = none)."""
        arr = np.ascontiguousarray(list(ids) or [0], dtype=np.int32)
        _check(lib().tlx_set_camera_textures(self._h, arr.ctypes.data_as(ctypes.c_void_p), len(ids)))

    def set_settings(self, world_color=(0, 0, 0), max_bounces=12,
                     transparent_background=False, seed=0, adaptive_threshold=0.0,
                     adaptive_min_samples=16, npr=None, integrator=None, strokes=None, glare=None,
                     lens_baked=False, clip_planes=(), clip_boxes=(), light_path_full_weight=False,
                     light_selection="MIRAGE", launch_samples=0):
        """adaptive_threshold: noise level at which pixels stop sampling, 0 = off.
        integrator: None, or Cycles' integrator settings as a dict with keys
        max_diffuse_bounces, max_glossy_bounces, max_transmission_bounces,
        max_transparent_bounces, clamp_direct, clamp_indirect, filter_glossy,
        caustics_reflective, caustics_refractive, light_threshold (missing keys take
        Cycles' defaults).
        npr: None for path tracing, or a dict of toon settings (keys as TlxSettings'
        npr_* fields without the prefix: bands, shadows, specular, line_width,
        line_color, crease_angle in radians, depth_threshold, fill, use_bands, erode,
        spill, brush_noise).
        strokes: None, or painted strokes in any mode: a dict with keys size, stretch,
        strength, anchor (0 world, 1 object), hue, value; the cells come from
        set_stroke_table.
        light_path_full_weight: light samples through surfaces transparent to some ray
        types only (Light Path tricks) count in full instead of with Cycles' MIS weight.
        light_selection: "MIRAGE" (by power and estimated irradiance) or "DISTRIBUTION"
        (as Cycles with Light Tree off: lamps alike, emissive triangles by area).
        clip_boxes: section boxes, up to 4 (12 floats: the world-to-box 3 x 4 rows, cut inside):
            the box is |q| <= 1 of q = M p; cut inside cuts it away, else everything outside it
        clip_planes: section planes, up to 4 (nx, ny, nz, d): surfaces where n . p + d > 0
        are cut away.
        glare: None, or glare and bloom on the final image: a dict with keys strength (1 =
        physical), veil, threshold, fstop, pixel_pitch (sensor metres per pixel, 0 = 36 mm
        across), blades (0 = round), rotation, ratio."""
        s = Settings()
        s.world_color[:] = [float(x) for x in world_color[:3]]
        s.max_bounces = int(max_bounces)
        s.transparent_background = 1 if transparent_background else 0
        s.seed = int(seed) & 0xFFFFFFFF
        s.adaptive_threshold = float(adaptive_threshold)
        s.adaptive_min_samples = int(adaptive_min_samples)
        if npr is not None:
            n = dict(bands=3, shadows=True, specular=0.5, line_width=1.5, line_color=(0, 0, 0),
                     crease_angle=0.7, depth_threshold=0.05, fill=0.15)
            n.update(npr)
            s.npr = 1
            s.npr_bands = max(1, int(n["bands"]))
            s.npr_shadows = 1 if n["shadows"] else 0
            s.npr_specular = float(n["specular"])
            s.npr_line_width = float(n["line_width"])
            s.npr_line_color[:] = [float(x) for x in n["line_color"][:3]]
            s.npr_crease_angle = float(n["crease_angle"])
            s.npr_depth_threshold = float(n["depth_threshold"])
            s.npr_fill = float(n["fill"])
            s.npr_use_bands = 1 if n.get("use_bands", True) else 0
            s.npr_erode = float(n.get("erode", 0.0))
            s.npr_spill = float(n.get("spill", 0.0))
            s.npr_brush_noise = float(n.get("brush_noise", 8.0))
        if strokes is not None:
            k = dict(size=0.1, stretch=3.0, strength=1.0, anchor=0, shape=0, hue=0.0, value=0.0)
            k.update(strokes)
            s.npr_strokes = 1
            s.npr_stroke_size = float(k["size"])
            s.npr_stroke_stretch = float(k["stretch"])
            s.npr_stroke_strength = float(k["strength"])
            s.npr_stroke_anchor = int(k["anchor"])
            s.npr_stroke_shape = int(k["shape"])
            s.npr_stroke_hue = float(k["hue"])
            s.npr_stroke_value = float(k["value"])
        s.lens_baked = 2 if lens_baked == "realtime" else 1 if lens_baked else 0
        s.light_path_full_weight = 1 if light_path_full_weight else 0
        s.light_selection = 1 if light_selection == "DISTRIBUTION" else 0
        s.launch_samples = int(launch_samples)
        planes = list(clip_planes)[:4]
        s.clip_count = len(planes)
        for i, plane in enumerate(planes):
            s.clip_planes[4 * i:4 * i + 4] = [float(x) for x in plane]
        boxes = list(clip_boxes)[:4]
        s.clip_box_count = len(boxes)
        for i, (rows, cut) in enumerate(boxes):
            s.clip_boxes[12 * i:12 * i + 12] = [float(x) for x in rows]
            s.clip_box_cut |= (1 << i) if cut else 0
        if glare is not None:
            g = dict(strength=1.0, veil=0.0, threshold=0.0, fstop=8.0, pixel_pitch=0.0, blades=0,
                     rotation=0.0, ratio=1.0)
            g.update(glare)
            s.glare_strength = float(g["strength"])
            s.glare_veil = float(g["veil"])
            s.glare_threshold = float(g["threshold"])
            s.glare_fstop = float(g["fstop"])
            s.glare_pixel_pitch = float(g["pixel_pitch"])
            s.glare_blades = int(g["blades"])
            s.glare_rotation = float(g["rotation"])
            s.glare_ratio = float(g["ratio"])
        if integrator is not None:
            i = dict(INTEGRATOR_DEFAULTS)
            i.update(integrator)
            s.use_integrator = 1
            for key, value in i.items():
                setattr(s, key, type(getattr(s, key))(value))
        _check(lib().tlx_set_settings(self._h, ctypes.byref(s)))

    def render(self, width, height, samples):
        """Returns float32 RGBA, width*height*4, rows bottom to top."""
        out = np.empty(width * height * 4, dtype=np.float32)
        _check(lib().tlx_render(self._h, width, height, samples, _ptr(out, ctypes.c_float)))
        return out

    def render_samples(self, width, height, first, count, out=None, readback=True):
        """Adds samples [first, first + count) to the accumulation (first = 0 restarts it).
        Returns the average so far as float32 RGBA (into out if given), or None
        when readback is False."""
        if not readback:
            _check(lib().tlx_render_samples(self._h, width, height, first, count, None))
            return None
        if out is None:
            out = np.empty(width * height * 4, dtype=np.float32)
        _check(lib().tlx_render_samples(self._h, width, height, first, count, _ptr(out, ctypes.c_float)))
        return out

    def get_pass(self, kind, width, height, out=None):
        """One pass (PASS_*) of the current accumulation as float32 RGBA, rows bottom to top."""
        if out is None:
            out = np.empty(width * height * 4, dtype=np.float32)
        _check(lib().tlx_get_pass(self._h, kind, _ptr(out, ctypes.c_float)))
        return out

    def denoise(self):
        """Denoises the current accumulation; read it with PASS_DENOISED."""
        _check(lib().tlx_denoise(self._h))

    def render_frame(self, width, height, realtime, out=None, readback=True):
        """One real-time frame (Realtime settings); returns float32 RGBA, or None
        without readback."""
        if not readback:
            _check(lib().tlx_render_frame(self._h, width, height, ctypes.byref(realtime), None))
            return None
        if out is None:
            out = np.empty(width * height * 4, dtype=np.float32)
        _check(lib().tlx_render_frame(self._h, width, height, ctypes.byref(realtime), _ptr(out, ctypes.c_float)))
        return out

    def render_frame_pinned(self, width, height, realtime, pipelined=False):
        """One real-time frame read back into the core's page-locked buffer; returns a
        float32 view of it, valid until the next frame. pipelined: the copy overlaps the
        caller's work until the next call, which returns this frame (one frame late)."""
        realtime.readback = 2 if pipelined else 1
        _check(lib().tlx_render_frame(self._h, width, height, ctypes.byref(realtime), None))
        pixels = _c_float_p()
        _check(lib().tlx_frame_pixels(self._h, ctypes.byref(pixels)))
        return np.ctypeslib.as_array(pixels, shape=(width * height * 4,))

    def frame_stats(self):
        st = FrameStats()
        _check(lib().tlx_get_frame_stats(self._h, ctypes.byref(st)))
        return st.as_dict()

    def add_curves(self, points, segments, segment_materials=None, ribbons=0, point_info=None):
        """Hair as Catmull-Rom curves: points (N,4) x, y, z, radius; segments (S,) the first of
        each segment's 4 points; segment_materials (S,) material ids or None; ribbons 0 for
        round curves, else ray-facing strips of that many quads per segment; point_info (N,4)
        Curves Info data (intercept, length, random, 0) or None. Returns a mesh id."""
        info = _floats(point_info) if point_info is not None else None
        pts = _floats(points)
        seg = _uints(segments)
        mat_ptr = None
        if segment_materials is not None:
            mats = _uints(segment_materials)
            if mats.size != seg.size:
                raise ValueError("segment_materials must hold one id per segment")
            mat_ptr = _ptr(mats, ctypes.c_uint32)
        return _check(lib().tlx_add_curves(self._h, _ptr(pts, ctypes.c_float), pts.size // 4,
                                           _ptr(seg, ctypes.c_uint32), seg.size, mat_ptr, int(ribbons),
                                           _ptr(info, ctypes.c_float) if info is not None else None))

    def update_curves(self, mesh_id, points, point_info=None):
        """New points (N,4) (and Curves Info data) for curves of unchanged topology; refits their tree."""
        pts = _floats(points)
        info = _floats(point_info) if point_info is not None else None
        _check(lib().tlx_update_curves(self._h, mesh_id, _ptr(pts, ctypes.c_float), pts.size // 4,
                                       _ptr(info, ctypes.c_float) if info is not None else None))

    def update_mesh(self, mesh_id, positions, corner_normals=None):
        """New positions (and corner normals) for a mesh of unchanged topology; refits its tree."""
        pos = _floats(positions)
        normals = _floats(corner_normals) if corner_normals is not None else None
        _check(lib().tlx_update_mesh(self._h, mesh_id, _ptr(pos, ctypes.c_float), pos.size // 3,
                                     _ptr(normals, ctypes.c_float) if normals is not None else None))

    def stats(self):
        """(samples since the last restart, pixels still sampling)."""
        st = Stats()
        _check(lib().tlx_get_stats(self._h, ctypes.byref(st)))
        return st.samples, st.active_pixels
