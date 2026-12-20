import math
import os
import threading
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Vector

from . import core, export, preview, strokes

_session = None
_session_lock = threading.Lock()


def get_session():
    """The final-render session: one per Blender process, so OptiX setup is paid once.
    Viewports have their own sessions; final renders run on another thread. Every session
    shares the process's compiled kernel modules (T-80)."""
    global _session
    with _session_lock:
        if _session is None:
            _session = core.Session()
        return _session


def _compiling_note():
    """' | compiling kernels (n)' while kernel modules compile in the background, else ''."""
    try:
        n = core.pending_compiles()
    except Exception:
        return ""
    return f" | compiling kernels ({n})" if n else ""


def _start_prefetch():
    """T-80: in a Blender window, the kernel modules used recently start compiling in the
    background at once (a new build needs them all again), so a switch to Mirage finds
    them ready. TLX_PREFETCH=0 turns it off."""
    if bpy.app.background or os.environ.get("TLX_PREFETCH", "1") == "0":
        return

    def work():
        try:
            get_session().prefetch_modules()
        except Exception as e:
            print(f"Mirage: kernel prefetch failed: {e}")

    threading.Thread(target=work, name="mirage-prefetch", daemon=True).start()


def free_session():
    global _session
    if _session is not None:
        _session.close()
        _session = None


# Final renders read only the objects that changed since the last one's export
# (export.Changes, from depsgraph updates). None: unknown, read everything.
_final_changes = None
_final_state = None  # what else the last export depended on (_final_render_state)


def _final_render_state(scene, depsgraph):
    """Settings that change render-evaluated geometry without updating the objects
    in the viewport's depsgraph: then everything is read again."""
    r = scene.render
    return (scene.as_pointer(), depsgraph.view_layer.name, scene.frame_current, scene.frame_subframe,
            r.use_simplify, r.simplify_subdivision_render, r.simplify_child_particles_render)


@persistent
def _collect_updates(scene, depsgraph):
    if _final_changes is not None and depsgraph.mode != "RENDER":
        _final_changes.add(depsgraph)


@persistent
def _forget_updates(*args):
    """After loading or undo, addresses may name other objects: read everything."""
    global _final_changes
    _final_changes = None


_HANDLERS = ((bpy.app.handlers.depsgraph_update_post, _collect_updates),
             (bpy.app.handlers.load_post, _forget_updates),
             (bpy.app.handlers.undo_post, _forget_updates),
             (bpy.app.handlers.redo_post, _forget_updates))


# Blender's Noise Threshold to the kernel's per-pixel error bound. Cycles scales its
# setting by 5 before the convergence test; the same factor makes equal settings stop
# pixels at similar sample counts (scripts/milestone6_tests.py, adaptive).
ADAPTIVE_SCALE = 5.0
VIEW_BUDGET = 0.05  # seconds of rendering per viewport redraw
VIEW_TEXTURE_FORMAT = "RGBA16F"  # GPU texture the viewport image is drawn from
PROGRESS_INTERVAL = 1.0  # seconds between result updates in final renders
FINAL_LAUNCH_SAMPLES = 1  # samples per launch in final renders; viewports keep the core's default

# Last viewport's state, for tests and the status line: perf_counter times of the last
# view_update and of the first sample after the last restart, and the sample count.
viewport_stats = {}
# Last final render: samples taken and seconds spent, for tests.
render_stats = {}


def _view_camera(rv3d, depsgraph=None):
    """core.Camera matching what the 3D viewport shows, camera view included:
    the corners of the near plane in view space, rotated into the world. With the
    depsgraph, the camera view of a Custom (OSL) camera runs its shader."""
    if depsgraph is not None and rv3d.view_perspective == "CAMERA":
        scene = depsgraph.scene
        if scene.camera is not None and scene.camera.data.type == "CUSTOM":
            return export.osl_view_camera(depsgraph, rv3d.perspective_matrix)
    inv_window = rv3d.window_matrix.inverted()
    view_inv = rv3d.view_matrix.inverted()

    def corner(x, y):
        p = inv_window @ Vector((x, y, -1.0, 1.0))
        return p.xyz / p.w

    c00, c10, c01 = corner(-1.0, -1.0), corner(1.0, -1.0), corner(-1.0, 1.0)
    rot = view_inv.to_3x3()
    forward = (rot @ Vector((0.0, 0.0, -1.0))).normalized()
    if rv3d.is_perspective:
        # Scale the near plane to distance 1 to keep precision with a small clip start.
        s = -1.0 / c00.z
        c00, c10, c01 = c00 * s, c10 * s, c01 * s
        return core.Camera.make(view_inv.translation, rot @ c00, rot @ (c10 - c00),
                                rot @ (c01 - c00), forward)
    return core.Camera.make((0.0, 0.0, 0.0), view_inv @ c00, rot @ (c10 - c00),
                            rot @ (c01 - c00), forward, ortho=True)


def glare_settings(scene, width=None):
    """Glare for Session.set_settings(glare=...): the scene camera's aperture, or None."""
    props = scene.mirage
    if not props.use_glare:
        return None
    g = dict(strength=props.glare_strength, veil=props.glare_veil, threshold=props.glare_threshold)
    cam = scene.camera.data if scene.camera is not None and scene.camera.type == "CAMERA" else None
    if cam is not None:
        dof = cam.dof
        width = width or scene.render.resolution_x * scene.render.resolution_percentage // 100
        g.update(fstop=dof.aperture_fstop, blades=dof.aperture_blades, rotation=dof.aperture_rotation,
                 ratio=dof.aperture_ratio,
                 pixel_pitch=export.osl_camera.sensor_size(cam, scene)[0] * 1e-3 / max(width, 1))
    return g


def section_planes(scene):
    """Section planes: empties marked Mirage Section cut away everything on their +Z side,
    as (nx, ny, nz, d) with n . p + d > 0 on the cut side (Cube empties are boxes)."""
    return export.caps.section_planes(scene)


def section_boxes(scene):
    """Section boxes: Cube empties marked Mirage Section, as caps.section_boxes."""
    return export.caps.section_boxes(scene)


def _npr_settings(props):
    """Toon settings for Session.set_settings in Mirage NPR, else None."""
    if props.mode != "NPR":
        return None
    return dict(bands=props.npr_bands, shadows=props.npr_shadows, specular=props.npr_specular,
                line_width=props.npr_line_width if props.npr_use_lines else 0.0,
                line_color=tuple(props.npr_line_color), crease_angle=props.npr_crease_angle,
                depth_threshold=props.npr_depth_threshold, fill=props.npr_fill,
                use_bands=props.npr_use_bands, erode=props.npr_erode, spill=props.npr_spill,
                brush_noise=props.npr_brush_noise)


# Cycles' integrator settings Mirage honours: (Mirage setting, scene.cycles property, label,
# description). Each follows the scene's Cycles value unless overridden in Mirage's panel.
INTEGRATOR = (
    ("max_bounces", "max_bounces", "Total", "Bounces after the camera hit; 0 = direct light only"),
    ("max_diffuse_bounces", "diffuse_bounces", "Diffuse", "Diffuse bounces"),
    ("max_glossy_bounces", "glossy_bounces", "Glossy", "Glossy reflections"),
    ("max_transmission_bounces", "transmission_bounces", "Transmission", "Glossy refractions"),
    ("max_transparent_bounces", "transparent_max_bounces", "Transparent", "Transparent surfaces a ray passes"),
    ("max_volume_bounces", "volume_bounces", "Volume", "Volume scattering bounces"),
    ("clamp_direct", "sample_clamp_direct", "Clamp Direct",
     "Largest direct light a sample adds (sum of RGB); 0 = no clamp"),
    ("clamp_indirect", "sample_clamp_indirect", "Clamp Indirect",
     "Largest indirect light a sample adds (sum of RGB); 0 = no clamp"),
    ("filter_glossy", "blur_glossy", "Filter Glossy",
     "Blurs glossy reflections after blurry bounces, against fireflies; 0 = off"),
    ("caustics_reflective", "caustics_reflective", "Reflective Caustics",
     "Glossy reflections after a diffuse bounce"),
    ("caustics_refractive", "caustics_refractive", "Refractive Caustics",
     "Glossy refractions after a diffuse bounce"),
    ("light_threshold", "light_sampling_threshold", "Light Threshold",
     "Light samples worth less than this are culled by unbiased roulette; 0 = off"),
    ("min_light_bounces", "min_light_bounces", "Min Light Bounces",
     "Bounces before paths may end by Russian roulette"),
    ("min_transparent_bounces", "min_transparent_bounces", "Min Transparent Bounces",
     "Transparent surfaces before paths may end by Russian roulette"),
)
INTEGRATOR_DEFAULTS = dict(core.INTEGRATOR_DEFAULTS, max_bounces=12)


def integrator_value(scene, key):
    """A Cycles integrator setting as Mirage uses it: Mirage's own value if overridden,
    else the scene's Cycles value (Cycles' default without the Cycles add-on)."""
    props = scene.mirage
    attr = dict((k, a) for k, a, _, _ in INTEGRATOR)[key]
    cycles = getattr(scene, "cycles", None)
    if getattr(props, "override_" + key) or cycles is None or not hasattr(cycles, attr):
        return getattr(props, key) if getattr(props, "override_" + key) else INTEGRATOR_DEFAULTS[key]
    if key == "light_threshold" and getattr(cycles, "use_light_tree", False):
        return 0.0  # Cycles ignores the threshold while its light tree samples the lights
    return getattr(cycles, attr)


def light_selection(scene):
    """Cycles' light distribution when the scene's Cycles Light Tree is off, else Mirage's
    own pick (closer to the light tree)."""
    cycles = getattr(scene, "cycles", None)
    return "DISTRIBUTION" if cycles is not None and not getattr(cycles, "use_light_tree", True) else "MIRAGE"


def _stroke_changed(self, context):
    strokes.stroke_edit()


def _set_settings(session, scene, world_color, seed_offset=0, final=False, cache=None):
    """Passes the scene's settings to the session; returns them, so callers can tell
    whether they changed. cache: the viewport's, whose stroke table may lag the scene."""
    props = scene.mirage
    adaptive = final and props.use_adaptive_sampling
    integrator = {key: integrator_value(scene, key) for key, _, _, _ in INTEGRATOR}
    settings = dict(world_color=tuple(world_color), max_bounces=integrator.pop("max_bounces"),
                    launch_samples=FINAL_LAUNCH_SAMPLES if final else 0,
                    integrator=integrator,
                    transparent_background=scene.render.film_transparent,
                    seed=props.seed + seed_offset,
                    adaptive_threshold=ADAPTIVE_SCALE * props.adaptive_threshold if adaptive else 0.0,
                    adaptive_min_samples=props.adaptive_min_samples or max(4, int(math.sqrt(props.samples))),
                    npr=_npr_settings(props),
                    strokes=strokes.view_settings(scene, cache) if cache is not None else strokes.stroke_settings(scene),
                    glare=glare_settings(scene),
                    lens_baked=True if props.lens_mode == "BAKED" else "realtime" if props.lens_mode == "AUTO" else False,
                    clip_planes=section_planes(scene), clip_boxes=section_boxes(scene),
                    light_path_full_weight=props.light_path_full_weight,
                    light_selection=light_selection(scene))
    session.set_settings(**settings)
    return settings


class MirageRenderEngine(bpy.types.RenderEngine):
    bl_idname = "MIRAGE"
    bl_label = "Mirage"
    bl_use_preview = False
    bl_use_shading_nodes_custom = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._view = None  # viewport session, created on the first view_update
        self._view_world = (0.0, 0.0, 0.0)  # world colour of the last view_update
        self._preview = None  # the rasterised stand-in while the kernel compiles (T-80)
        self._view_key = None  # (width, height, camera) the accumulation belongs to
        self._view_samples = 0
        self._sample_time = 0.0  # seconds per sample, smoothed
        self._view_pixels = None
        self._view_texture = None
        self._view_error = None
        self._rt_frame = 0  # real-time frames since the last reset
        self._rt_reset = True
        self._rt_shading = None  # shading signature the real-time history belongs to
        self._rt_last = 0.0  # perf_counter of the previous real-time frame
        self._rt_fps = 0.0
        # A still real-time view stops at Viewport Samples: the view it stopped on, and whether
        # anything changed since (an update or a draw with another camera or size renders again).
        self._rt_key = None
        self._rt_done = False
        self._rt_reached = False
        self._rt_dirty = True
        self._view_settings = None  # last settings given to the viewport session

    def __del__(self):
        view = getattr(self, "_view", None)
        if view is not None:
            view.close()

    # --- Final render -------------------------------------------------------------

    def update_render_passes(self, scene=None, renderlayer=None):
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", "COLOR")
        if renderlayer.use_pass_z:
            self.register_pass(scene, renderlayer, "Depth", 1, "Z", "VALUE")
        if renderlayer.use_pass_normal:
            self.register_pass(scene, renderlayer, "Normal", 3, "XYZ", "VECTOR")
        props = scene.mirage
        if props.use_pass_denoising_data:
            self.register_pass(scene, renderlayer, "Denoising Albedo", 3, "RGB", "COLOR")
            self.register_pass(scene, renderlayer, "Denoising Normal", 3, "XYZ", "VECTOR")
            if props.use_denoising:
                self.register_pass(scene, renderlayer, "Noisy Image", 4, "RGBA", "COLOR")
        if props.use_pass_sample_count:
            self.register_pass(scene, renderlayer, "Debug Sample Count", 1, "X", "VALUE")
        if props.use_pass_glare:
            self.register_pass(scene, renderlayer, "Glare", 4, "RGBA", "COLOR")

    def render(self, depsgraph):
        global _final_changes, _final_state
        scene = depsgraph.scene
        r = scene.render
        scale = r.resolution_percentage / 100.0
        width = max(1, int(r.resolution_x * scale))
        height = max(1, int(r.resolution_y * scale))
        props = scene.mirage
        samples = props.samples

        try:
            session = get_session()
            self.update_stats("", "Mirage | Exporting scene")
            t0 = time.perf_counter()
            state = _final_render_state(scene, depsgraph)
            changes = _final_changes if state == _final_state and _final_changes and                 not _final_changes.everything else None
            _final_changes, _final_state = export.Changes(new_depsgraph=True), state  # until the next render
            motion = export.instance_motion(scene, depsgraph, self.frame_set)
            stats, warnings, world_color = export.export_scene(session, depsgraph, changes,
                                                                camera=self._motion_camera(scene, depsgraph),
                                                                motion=motion)
            for message in warnings:
                self.report({"WARNING"}, f"Mirage: {message}")
                print(f"Mirage warning: {message}")
            _set_settings(session, scene, world_color, scene.frame_current, final=True)
            t1 = time.perf_counter()
            if self.test_break():
                return

            result = self.begin_result(0, 0, width, height)
            layer = result.layers[0]
            combined = layer.passes["Combined"]
            pixels = np.empty(width * height * 4, dtype=np.float32)
            done, chunk, active = 0, 1, width * height
            first_end, first_count, slowest = t1, 0, 0.0
            last_update = time.perf_counter()
            cancelled = False
            while done < samples and active > 0:
                count = min(chunk, samples - done)
                ts = time.perf_counter()
                session.render_samples(width, height, done, count, readback=False)
                elapsed = time.perf_counter() - ts
                done += count
                if elapsed / count > 2.0 * slowest:  # holds a kernel compile or first-launch work
                    first_end, first_count, slowest = ts + elapsed, done, elapsed / count
                _, active = session.stats()
                # Chunks of about a quarter second keep Esc responsive.
                chunk = max(1, min(256, int(count * 0.25 / max(elapsed, 1e-4))))
                self.update_progress(done / samples)
                still = f" | {active:,} pixels sampling" if props.use_adaptive_sampling else ""
                self.update_stats("", f"Mirage | Sample {done}/{samples}{still} | {stats}")
                if self.test_break():
                    cancelled = True
                    break
                if done < samples and time.perf_counter() - last_update > PROGRESS_INTERVAL:
                    session.get_pass(core.PASS_COMBINED, width, height, pixels)
                    combined.rect.foreach_set(_expose(pixels, film_exposure(scene)))
                    self.update_result(result)
                    last_update = time.perf_counter()
            t2 = time.perf_counter()
            if done > 0:
                self._write_passes(session, layer, width, height, scene)
            self.end_result(result)
            t3 = time.perf_counter()

            # sampling_s leaves compiles out: the chunks up to the last one that held one count at the
            # later chunks' rate.
            sampling_s = t2 - t1
            if done > first_count:
                sampling_s = (t2 - first_end) * done / (done - first_count)
            render_stats.update(samples=done, render_s=t2 - t1, sampling_s=sampling_s, passes_s=t3 - t2,
                                export_s=t1 - t0)
            print(f"Mirage: {stats}; export {t1 - t0:.2f} s, render {t2 - t1:.2f} s, "
                  f"passes and denoising {t3 - t2:.2f} s "
                  f"({width}x{height}, {done} spp{', cancelled' if cancelled else ''})")
        except Exception as e:
            self.report({"ERROR"}, f"Mirage: {e}")
            print(f"Mirage error: {e}")
            if os.environ.get("TLX_TRACE"):
                import traceback
                traceback.print_exc()

    def _motion_camera(self, scene, depsgraph):
        """With Motion Blur on: the scene camera at shutter open, moving to its pose at shutter
        close (camera motion only); else None (the exporter reads the camera)."""
        r = scene.render
        if not r.use_motion_blur or scene.camera is None or r.motion_blur_shutter <= 0.0:
            return None
        frame, sub = scene.frame_current, scene.frame_subframe
        start = {"START": 0.0, "CENTER": -0.5, "END": -1.0}.get(r.motion_blur_position, -0.5) * r.motion_blur_shutter
        poses = []
        for t in (start, start + r.motion_blur_shutter):
            f = frame + sub + t
            self.frame_set(int(math.floor(f)), f - math.floor(f))
            poses.append(export._camera(depsgraph))
        self.frame_set(frame, sub)
        if poses[0].ortho == core.CAMERA_OSL:
            return None
        return poses[0].set_motion(poses[1])

    def _write_passes(self, session, layer, width, height, scene):
        props = scene.mirage
        n = width * height
        passes = {p.name: p for p in layer.passes}
        exposure = film_exposure(scene)
        color = _expose(session.get_pass(core.PASS_COMBINED, width, height), exposure)
        if "Noisy Image" in passes:
            passes["Noisy Image"].rect.foreach_set(color)
        if props.use_denoising:
            self.update_stats("", "Mirage | Denoising")
            session.denoise()
            color = _expose(session.get_pass(core.PASS_DENOISED, width, height), exposure)
        passes["Combined"].rect.foreach_set(color)
        if "Glare" in passes:
            passes["Glare"].rect.foreach_set(_expose(session.get_pass(core.PASS_GLARE, width, height), exposure))
        if "Depth" in passes or "Denoising Albedo" in passes:
            albedo = session.get_pass(core.PASS_ALBEDO, width, height).reshape(n, 4)
            if "Depth" in passes:
                passes["Depth"].rect.foreach_set(np.ascontiguousarray(albedo[:, 3]).ravel())
            if "Denoising Albedo" in passes:
                passes["Denoising Albedo"].rect.foreach_set(np.ascontiguousarray(albedo[:, :3]).ravel())
        if "Normal" in passes or "Debug Sample Count" in passes:
            normal = session.get_pass(core.PASS_NORMAL, width, height).reshape(n, 4)
            if "Normal" in passes:
                passes["Normal"].rect.foreach_set(np.ascontiguousarray(normal[:, :3]).ravel())
            if "Debug Sample Count" in passes:
                passes["Debug Sample Count"].rect.foreach_set(np.ascontiguousarray(normal[:, 3]).ravel())
        if "Denoising Normal" in passes:
            normal = session.get_pass(core.PASS_DENOISING_NORMAL, width, height).reshape(n, 4)
            passes["Denoising Normal"].rect.foreach_set(np.ascontiguousarray(normal[:, :3]).ravel())

    # --- Viewport -------------------------------------------------------------------

    def _view_update_strokes(self, depsgraph):
        """A stroke setting and nothing else changed: no scene export. False: this is not that."""
        cache = export.SceneCache.of(self._view)
        inputs = getattr(cache, "stroke_inputs", None)
        if inputs is None or not all(isinstance(u.id, bpy.types.Scene)
                                    or (isinstance(u.id, bpy.types.Object) and not u.is_updated_geometry)
                                    for u in depsgraph.updates):
            return False
        version = getattr(cache, "stroke_version", 0)
        t0 = time.perf_counter()
        strokes.export_strokes(self._view, cache, depsgraph.scene, *inputs, background=True)
        settings = _set_settings(self._view, depsgraph.scene, self._view_world, cache=cache)
        if settings != self._view_settings or version != getattr(cache, "stroke_version", 0):
            self._view_key = None  # restart the accumulation
            self._rt_reset = True
        self._view_settings = settings
        self._rt_dirty = True
        viewport_stats.update(update_time=t0, export_ms=(time.perf_counter() - t0) * 1000, restart=self._view_key is None)
        return True

    def view_update(self, context, depsgraph):
        try:
            first = self._view is None
            if strokes.take_edit() and not first and self._view_update_strokes(depsgraph):
                self.tag_redraw()
                return
            if first:
                if not core.kernel_ready():  # never freeze Blender on the kernel compile
                    self._preview = preview.Preview(depsgraph)
                    self.tag_redraw()
                    return
                self._preview = None
                self._view = core.Session()
            changes = None if first else export.Changes.from_updates(depsgraph)
            cache = export.SceneCache.of(self._view)
            before = cache.signature
            t0 = time.perf_counter()
            camera = _view_camera(context.region_data, depsgraph)
            realtime = depsgraph.scene.mirage.mode == "RT"
            stats, warnings, world_color = export.export_scene(self._view, depsgraph, changes, camera,
                                                               refit=realtime, background=True)
            self._view_world = world_color
            settings = _set_settings(self._view, depsgraph.scene, world_color, cache=cache)
            self._view_error = None
            if first or cache.signature != before or settings != self._view_settings:
                self._view_key = None  # restart the accumulation
            self._view_settings = settings
            if cache.shading_signature != self._rt_shading:
                # Reservoirs index lights and the cache holds old lighting; moved objects
                # keep the history, which rejects pixels whose surface changed.
                self._rt_shading = cache.shading_signature
                self._rt_reset = True
            viewport_stats.update(update_time=t0, export_ms=(time.perf_counter() - t0) * 1000,
                                  restart=self._view_key is None, stats=stats)
            for message in warnings:
                print(f"Mirage warning: {message}")
        except Exception as e:
            self._view_error = str(e)
            print(f"Mirage error: {e}")
        self._rt_dirty = True
        self.tag_redraw()

    def view_draw(self, context, depsgraph):
        if self._view is None:
            if self._preview is not None:
                if core.kernel_ready():
                    self.tag_update()  # view_update creates the session now
                self._preview.draw(context)
                viewport_stats["preview_time"] = time.perf_counter()
                self.update_stats("", "Mirage | Preview: compiling kernels, the render starts by itself")
                self.tag_redraw()
            return
        scene = depsgraph.scene
        region = context.region
        try:
            cache = export.SceneCache.of(self._view)
            uploaded, building = strokes.poll_build(self._view, cache)
            if uploaded:
                viewport_stats["strokes_uploaded"] = time.perf_counter()
                self._view_settings = _set_settings(self._view, scene, self._view_world, cache=cache)
                self._view_key = None  # restart the accumulation
                self._rt_reset = True
                self._rt_dirty = True
                if scene.mirage.mode != "RT" and self._view_pixels is not None:
                    # The upload was this draw's share of the stall: the first sample waits for the next.
                    self.tag_redraw()
                    self._draw_texture(scene, region.width, region.height)
                    return
            if building:
                self.tag_redraw()
        except Exception as e:
            self._view_error = str(e)
        if self._view_error:
            self.update_stats("", f"Mirage | Error: {self._view_error}")
            return
        pixel_size = self.get_preview_pixel_size(scene)
        width = max(1, region.width // pixel_size)
        height = max(1, region.height // pixel_size)
        camera = _view_camera(context.region_data, depsgraph)
        if scene.mirage.mode == "RT":
            self._draw_realtime(scene, region, width, height, camera)
            return
        key = (width, height, bytes(camera))
        if key != self._view_key:
            self._view.set_camera(camera)
            self._view_key = key
            self._view_samples = 0
            self._view_restart = time.perf_counter()
            if self._view_pixels is None or self._view_pixels.size != width * height * 4:
                self._view_pixels = np.empty(width * height * 4, dtype=np.float32)

        target = scene.mirage.preview_samples or 1 << 30
        if self._view_samples < target:
            # One sample right after a restart, then as many as fit the time budget.
            count = 1 if self._view_samples == 0 else max(
                1, int(VIEW_BUDGET / max(self._sample_time, 1e-5)))
            count = min(count, target - self._view_samples)
            t0 = time.perf_counter()
            try:
                self._view.render_samples(width, height, self._view_samples, count, self._view_pixels)
            except Exception as e:
                self._view_error = str(e)
                print(f"Mirage error: {e}")
                return
            per_sample = (time.perf_counter() - t0) / count
            self._sample_time = per_sample if self._sample_time == 0.0 else \
                0.7 * self._sample_time + 0.3 * per_sample
            self._view_samples += count
            now = time.perf_counter()
            if self._view_samples == count:
                self._first_frame = now - self._view_restart
                viewport_stats["first_sample_time"] = now
            viewport_stats.update(samples=self._view_samples, sample_ms=self._sample_time * 1000,
                                  width=width, height=height, pixels=self._view_pixels,
                                  camera=camera, draw_time=now)
            if scene.mirage.use_viewport_denoising:
                self._view.denoise()
                self._view.get_pass(core.PASS_DENOISED, width, height, self._view_pixels)
            self._upload_texture(width, height)
            if self._view_samples < target:
                self.tag_redraw()
            note = _compiling_note()
            self.update_stats("", f"Mirage | Sample {self._view_samples}"
                              f"{'' if target >= 1 << 30 else f'/{target}'} | "
                              f"first frame {self._first_frame * 1000:.0f} ms{note}")
            if note:
                self.tag_redraw()  # the faster kernel is picked up at the next sample
        self._draw_texture(scene, region.width, region.height)

    def _draw_realtime(self, scene, region, width, height, camera):
        """Real-time mode: one frame per redraw, then asks for the next."""
        props = scene.mirage
        self._view_key = None  # progressive mode restarts when it is switched back on
        key = (width, height, bytes(camera))
        if self._rt_done and key == self._rt_key and not self._rt_dirty:
            # A still view at Viewport Samples: the last frame stays, the GPU rests.
            self.update_stats("", f"Mirage | Real-time | still, {props.preview_samples} samples, done"
                                  f" | {width}x{height}")
            self._draw_texture(scene, region.width, region.height)
            return
        self._rt_dirty = False
        self._view.set_camera(camera)
        rt = core.Realtime.make(
            self._rt_frame, reset=self._rt_reset, restir=props.realtime_restir,
            candidates=props.realtime_candidates, spatial=props.realtime_spatial,
            temporal=props.realtime_restir, radiance_cache=props.realtime_radiance_cache,
            denoise=REALTIME_DENOISE[props.realtime_denoise], max_bounces=props.realtime_max_bounces,
            history_frames=props.realtime_history)
        t0 = time.perf_counter()
        try:
            self._view_pixels = self._view.render_frame_pinned(width, height, rt, pipelined=True)
        except Exception as e:
            self._view_error = str(e)
            print(f"Mirage error: {e}")
            return
        t1 = time.perf_counter()
        self._upload_texture(width, height)
        t2 = time.perf_counter()
        self._rt_reset = False
        self._rt_frame += 1
        if self._rt_last:
            fps = 1.0 / max(t0 - self._rt_last, 1e-6)
            self._rt_fps = fps if self._rt_fps == 0.0 else 0.9 * self._rt_fps + 0.1 * fps
        self._rt_last = t0
        frame = self._view.frame_stats()
        viewport_stats.update(realtime=True, frames=self._rt_frame, fps=self._rt_fps,
                              frame_ms=(t1 - t0) * 1000, upload_ms=(t2 - t1) * 1000, frame_stats=frame,
                              width=width, height=height, pixels=self._view_pixels, draw_time=t2)
        self.update_stats("", f"Mirage | Real-time {self._rt_fps:.0f} fps | frame {frame['total_ms']:.1f} ms"
                              f" (denoise {frame['denoise_ms']:.1f}) | {width}x{height}{_compiling_note()}")
        self._draw_texture(scene, region.width, region.height)
        # Viewport Samples (0 = keep refining) ends a still view, one frame after the target:
        # the pipelined readback shows each frame one call late.
        target = props.preview_samples
        reached = target > 0 and frame.get("still_samples", 0) >= target
        self._rt_done = reached and self._rt_reached
        self._rt_reached = reached
        self._rt_key = key
        if not self._rt_done:
            self.tag_redraw()

    def _upload_texture(self, width, height):
        import gpu
        pixels = _expose(self._view_pixels, film_exposure(bpy.context.scene))
        buffer = gpu.types.Buffer("FLOAT", width * height * 4, pixels)
        self._view_texture = gpu.types.GPUTexture((width, height), format=VIEW_TEXTURE_FORMAT, data=buffer)

    def _draw_texture(self, scene, width, height):
        import gpu
        from gpu_extras.presets import draw_texture_2d
        if self._view_texture is None:
            return
        gpu.state.blend_set("ALPHA_PREMULT")
        self.bind_display_space_shader(scene)
        draw_texture_2d(self._view_texture, (0, 0), width, height)
        self.unbind_display_space_shader()
        gpu.state.blend_set("NONE")


REALTIME_DENOISE = {"OFF": 0, "TEMPORAL": 1, "UPSCALE": 2}


def film_exposure(scene):
    """Film > Exposure, a linear scale on the image. Mirage shares Cycles' setting, so a
    scene set up for Cycles looks the same."""
    cycles = getattr(scene, "cycles", None)
    return float(getattr(cycles, "film_exposure", 1.0)) if cycles is not None else 1.0


def _expose(pixels, exposure):
    """RGBA pixels with RGB scaled by exposure (a new array; alpha unchanged)."""
    if exposure == 1.0:
        return pixels
    out = np.array(pixels, dtype=np.float32).reshape(-1, 4)
    out[:, :3] *= exposure
    return out.reshape(-1)


class MirageRenderSettings(bpy.types.PropertyGroup):
    samples: bpy.props.IntProperty(
        name="Samples", description="Samples per pixel for final renders (with Noise Threshold: at most)",
        default=4096, min=1, soft_max=4096)
    use_adaptive_sampling: bpy.props.BoolProperty(
        name="Noise Threshold", description="Stop sampling pixels whose noise is below the threshold",
        default=True)
    adaptive_threshold: bpy.props.FloatProperty(
        name="Threshold", description="Noise level at which a pixel stops sampling (as in Cycles)",
        default=0.01, min=0.0001, max=1.0, precision=4)
    adaptive_min_samples: bpy.props.IntProperty(
        name="Min Samples", description="Samples every pixel takes before its noise is measured; "
        "0 = automatic (the square root of Samples, at least 4)",
        default=0, min=0, soft_max=4096)
    use_denoising: bpy.props.BoolProperty(
        name="Denoise", description="Denoise final renders with the OptiX AI denoiser",
        default=True)
    use_viewport_denoising: bpy.props.BoolProperty(
        name="Denoise Viewport", description="Denoise the viewport with the OptiX AI denoiser",
        default=False)
    use_pass_denoising_data: bpy.props.BoolProperty(
        name="Denoising Data", description="Write Denoising Albedo, Denoising Normal and Noisy Image passes",
        default=False)
    light_path_full_weight: bpy.props.BoolProperty(
        name="Full-Weight Light Path Tricks",
        description="Light samples that pass a surface transparent to some ray types only (for "
        "example transparent to shadow rays, opaque otherwise) count in full, so the light behind "
        "it arrives unweakened. Off: weighted as in Cycles, which loses part of that light",
        default=False)
    lens_mode: bpy.props.EnumProperty(
        name="Lens", description="How an OSL camera (blenser lens) makes its rays",
        items=(("AUTO", "Auto", "Baked in real time (RT), Full in RS (viewport and final renders)"),
               ("FULL", "Full", "Trace the lens shader for every ray"),
               ("BAKED", "Baked", "Rays from tables baked from the lens shader: per-colour chief rays "
                "(chromatic aberration), vignetting, pupil and focus per film position; as fast as a "
                "perspective camera")),
        default="AUTO")
    use_glare: bpy.props.BoolProperty(
        name="Glare", description="Glare and bloom from the camera's aperture: its diffraction pattern "
        "(blades, rotation, f-stop of the camera's Depth of Field settings) and a faint veil, added "
        "after denoising", default=False)
    glare_strength: bpy.props.FloatProperty(
        name="Strength", description="1 = the physical amount of diffracted light", default=1.0, min=0.0,
        soft_max=20.0)
    glare_veil: bpy.props.FloatProperty(
        name="Veil", description="Share of light scattered into a wide, faint veil (lens and sensor scatter)",
        default=0.02, min=0.0, max=0.5, subtype="FACTOR")
    glare_threshold: bpy.props.FloatProperty(
        name="Threshold", description="Only light brighter than this glares; 0 = all light (physical)",
        default=0.0, min=0.0, soft_max=10.0)
    use_pass_glare: bpy.props.BoolProperty(
        name="Glare", description="Write the light the glare added as a Glare pass", default=False)
    use_pass_sample_count: bpy.props.BoolProperty(
        name="Sample Count", description="Write the number of samples each pixel took (Debug Sample Count)",
        default=False)
    preview_samples: bpy.props.IntProperty(
        name="Viewport Samples", description="Samples per pixel in the viewport; 0 = keep refining. In real-time "
        "mode a view that stands still stops once its still frames have added this many",
        default=1024, min=0, soft_max=4096)
    seed: bpy.props.IntProperty(
        name="Seed", description="Noise pattern; the frame number is added to it",
        default=0, min=0)
    mode: bpy.props.EnumProperty(
        name="Mode", description="How Mirage renders the viewport",
        items=(("RS", "Mirage RS", "Rendering system: the viewport refines progressively towards the "
                "final render"),
               ("RT", "Mirage RT", "Real-time: one sample per pixel and frame, reused across pixels and "
                "frames, with a temporal denoiser"),
               ("NPR", "Mirage NPR", "Non-photorealistic: toon shading in hard light bands with outlines, "
                "in the viewport and in final renders")),
        default="RS")
    npr_use_bands: bpy.props.BoolProperty(
        name="Bands", description="Toon shading in hard light bands; off, the path tracer shades "
        "(with painted strokes, outlines and silhouette break-up still on)", default=True)
    npr_strokes_all_modes: bpy.props.BoolProperty(
        name="Strokes in RS and RT", description="Painted strokes also in the Mirage RS and RT modes",
        default=False, update=_stroke_changed)
    npr_stroke_anchor: bpy.props.EnumProperty(
        name="Anchor", description="What the strokes are fixed to",
        items=(("WORLD", "World", "Strokes fixed in space, as mNPR places them (moving objects pass "
                "through them)"),
               ("OBJECT", "Object", "Strokes fixed to each object's rest shape: they move and deform "
                "with it")),
        default="WORLD", update=_stroke_changed)
    npr_stroke_shape: bpy.props.EnumProperty(
        name="Shape", description="How the strokes lie on the surface",
        items=(("MNPR", "mNPR", "Each stroke's direction is random in 3D, as mNPR's: strokes that "
                "point into the surface look short and round"),
               ("TANGENT", "Tangent", "Each stroke's direction is turned into the surface's plane: "
                "every stroke shows its full length")),
        default="MNPR", update=_stroke_changed)
    npr_stroke_hue: bpy.props.FloatProperty(
        name="Hue Jitter", description="Random hue shift per stroke", default=0.0, min=0.0, max=1.0,
        subtype="FACTOR", update=_stroke_changed)
    npr_stroke_value: bpy.props.FloatProperty(
        name="Value Jitter", description="Random brightness change per stroke", default=0.0, min=0.0,
        max=1.0, subtype="FACTOR", update=_stroke_changed)
    npr_erode: bpy.props.FloatProperty(
        name="Erode", description="Pixels by which noise bites into object silhouettes; 0 = off",
        default=0.0, min=0.0, soft_max=16.0)
    npr_spill: bpy.props.FloatProperty(
        name="Spill", description="Pixels by which colour spills past object silhouettes; 0 = off",
        default=0.0, min=0.0, soft_max=16.0)
    npr_brush_noise: bpy.props.FloatProperty(
        name="Noise Scale", description="Size of the erode and spill noise, in pixels",
        default=8.0, min=1.0, soft_max=64.0)
    npr_bands: bpy.props.IntProperty(
        name="Light Bands", description="Brightness steps each light makes on a surface",
        default=3, min=1, max=16)
    npr_shadows: bpy.props.BoolProperty(
        name="Shadows", description="Lights cast hard shadows", default=True)
    npr_fill: bpy.props.FloatProperty(
        name="Fill", description="Share of each light's strength that reaches every surface, lit or not, "
        "so shadow sides keep their colour", default=0.15, min=0.0, max=1.0, subtype="FACTOR")
    npr_specular: bpy.props.FloatProperty(
        name="Highlights", description="Strength of the hard highlight on smooth surfaces; 0 = none",
        default=0.5, min=0.0, soft_max=2.0)
    npr_use_lines: bpy.props.BoolProperty(
        name="Outlines", description="Draw lines at silhouettes, between objects and at folds", default=True)
    npr_line_width: bpy.props.FloatProperty(
        name="Line Width", description="Outline width in pixels", default=1.5, min=0.5, max=8.0)
    npr_line_color: bpy.props.FloatVectorProperty(
        name="Line Colour", subtype="COLOR", size=3, default=(0.0, 0.0, 0.0), min=0.0, max=1.0)
    npr_crease_angle: bpy.props.FloatProperty(
        name="Crease Angle", description="Folds sharper than this draw a line",
        subtype="ANGLE", default=0.7, min=0.05, max=3.1)
    npr_depth_threshold: bpy.props.FloatProperty(
        name="Depth Step", description="Relative jump in depth that draws a line",
        default=0.05, min=0.001, max=1.0)
    realtime_denoise: bpy.props.EnumProperty(
        name="Denoiser", description="Temporal denoiser of the real-time viewport",
        items=(("UPSCALE", "Upscale 2x", "Render at half width and height; the OptiX temporal denoiser "
                "upscales to full size (fastest)"),
               ("TEMPORAL", "Temporal", "OptiX temporal denoiser at full resolution"),
               ("OFF", "Off", "Show the noisy frames")),
        default="UPSCALE")
    realtime_restir: bpy.props.BoolProperty(
        name="ReSTIR", description="Resample direct light across pixels and frames (ReSTIR DI)",
        default=True)
    realtime_candidates: bpy.props.IntProperty(
        name="Light Candidates", description="Light samples per pixel and frame for ReSTIR",
        default=8, min=1, max=64)
    realtime_spatial: bpy.props.IntProperty(
        name="Spatial Neighbours", description="Neighbouring pixels each pixel reuses light samples from",
        default=3, min=0, max=16)
    realtime_radiance_cache: bpy.props.BoolProperty(
        name="Radiance Cache", description="End most paths after the first bounce in a world-space cache "
        "of indirect light",
        default=True)
    realtime_max_bounces: bpy.props.IntProperty(
        name="Max Bounces", description="Bounces in real-time mode",
        default=4, min=0, max=64)
    realtime_history: bpy.props.IntProperty(
        name="History Frames", description="Frames a pixel's noisy colour is averaged over before denoising, "
        "following motion; 0 = off. Longer is steadier, shorter follows lighting changes faster",
        default=32, min=0, max=256)


def _draw_realtime_settings(layout, props):
    col = layout.column()
    col.prop(props, "realtime_denoise")
    col.prop(props, "realtime_restir")
    sub = col.column()
    sub.active = props.realtime_restir
    sub.prop(props, "realtime_candidates")
    sub.prop(props, "realtime_spatial")
    col.prop(props, "realtime_radiance_cache")
    col.prop(props, "realtime_max_bounces")
    col.prop(props, "realtime_history")


def _draw_stroke_settings(layout, scene):
    props = scene.mirage
    col = layout.column(heading="Painted Strokes")
    if not hasattr(scene, "mnpr_use_strokes"):
        return
    col.prop(scene, "mnpr_use_strokes", text="Strokes")
    sub = col.column()
    sub.active = scene.mnpr_use_strokes
    sub.prop(scene, "mnpr_stroke_size", text="Size")
    sub.prop(scene, "mnpr_stroke_stretch", text="Stretch")
    sub.prop(scene, "mnpr_stroke_strength", text="Strength")
    sub.prop(props, "npr_stroke_anchor")
    sub.prop(props, "npr_stroke_shape")
    sub.prop(props, "npr_stroke_hue")
    sub.prop(props, "npr_stroke_value")
    sub.prop(props, "npr_strokes_all_modes")


def _draw_npr_settings(layout, props):
    col = layout.column()
    col.prop(props, "npr_use_bands")
    sub = col.column()
    sub.active = props.npr_use_bands
    sub.prop(props, "npr_bands")
    sub.prop(props, "npr_shadows")
    sub.prop(props, "npr_fill")
    sub.prop(props, "npr_specular")
    col.prop(props, "npr_use_lines")
    sub = col.column()
    sub.active = props.npr_use_lines
    sub.prop(props, "npr_line_width")
    sub.prop(props, "npr_line_color")
    sub.prop(props, "npr_crease_angle")
    sub.prop(props, "npr_depth_threshold")
    col.prop(props, "npr_erode")
    col.prop(props, "npr_spill")
    sub = col.column()
    sub.active = props.npr_erode > 0.0 or props.npr_spill > 0.0
    sub.prop(props, "npr_brush_noise")


def _integrator_properties():
    """Mirage's own value and override switch of each Cycles integrator setting."""
    out = {}
    for key, _, label, desc in INTEGRATOR:
        default = INTEGRATOR_DEFAULTS[key]
        if isinstance(default, bool):
            prop = bpy.props.BoolProperty(name=label, description=desc, default=default)
        elif isinstance(default, int):
            prop = bpy.props.IntProperty(name=label, description=desc, default=default, min=0, max=1024)
        else:
            prop = bpy.props.FloatProperty(name=label, description=desc, default=default, min=0.0,
                                           soft_max=100.0 if key.startswith("clamp") else 10.0)
        out[key] = prop
        out["override_" + key] = bpy.props.BoolProperty(
            name="Override", description=f"Use Mirage's own {label} instead of the scene's Cycles value",
            default=False)
    return out


MirageRenderSettings.__annotations__.update(_integrator_properties())


class RENDER_PT_mirage_light_paths(bpy.types.Panel):
    """Cycles' integrator settings: each follows the scene's Cycles value (shown) unless
    its box is ticked, which switches to Mirage's own value."""
    bl_label = "Light Paths"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    bl_options = {"DEFAULT_CLOSED"}
    COMPAT_ENGINES = {"MIRAGE"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        scene = context.scene
        props = scene.mirage
        cycles = getattr(scene, "cycles", None)
        layout.label(text="Ticked: Mirage's own value; else the scene's Cycles value")
        for key, attr, label, _ in INTEGRATOR:
            row = layout.row(heading=label)
            row.prop(props, "override_" + key, text="")
            sub = row.row()
            if getattr(props, "override_" + key) or cycles is None or not hasattr(cycles, attr):
                sub.active = getattr(props, "override_" + key)
                sub.prop(props, key, text="")
            else:
                sub.prop(cycles, attr, text="")
        layout.prop(props, "light_path_full_weight")


class RENDER_PT_mirage_mode(bpy.types.Panel):
    """Top of Render Properties: the Mirage mode and its settings. Final renders (F12)
    use the path tracer in RS and RT, toon shading in NPR."""
    bl_label = "Mirage"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    COMPAT_ENGINES = {MirageRenderEngine.bl_idname}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        props = context.scene.mirage
        layout.prop(props, "mode")
        if props.mode == "RT":
            _draw_realtime_settings(layout, props)
        elif props.mode == "NPR":
            _draw_npr_settings(layout, props)
        _draw_stroke_settings(layout, context.scene)
        col = layout.column(heading="Lens")
        col.prop(props, "lens_mode")
        col.prop(props, "use_glare")
        sub = col.column()
        sub.active = props.use_glare
        sub.prop(props, "glare_strength")
        sub.prop(props, "glare_veil")
        sub.prop(props, "glare_threshold")


class RENDER_PT_mirage_sampling(bpy.types.Panel):
    bl_label = "Sampling"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    COMPAT_ENGINES = {MirageRenderEngine.bl_idname}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        props = context.scene.mirage
        col = layout.column(heading="Viewport")
        col.prop(props, "preview_samples")
        col.prop(props, "use_viewport_denoising")
        col = layout.column(heading="Render")
        col.prop(props, "samples")
        col.prop(props, "use_adaptive_sampling")
        sub = col.column()
        sub.active = props.use_adaptive_sampling
        sub.prop(props, "adaptive_threshold")
        sub.prop(props, "adaptive_min_samples")
        col.prop(props, "use_denoising")
        layout.prop(props, "seed")
        if getattr(context.scene, "cycles", None) is not None:
            layout.prop(context.scene.cycles, "film_exposure", text="Film Exposure")


class VIEWLAYER_PT_mirage_passes(bpy.types.Panel):
    bl_label = "Mirage Passes"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "view_layer"
    COMPAT_ENGINES = {MirageRenderEngine.bl_idname}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        view_layer = context.view_layer
        col = layout.column(heading="Include")
        col.prop(view_layer, "use_pass_combined")
        col.prop(view_layer, "use_pass_z")
        col.prop(view_layer, "use_pass_normal")
        col.prop(context.scene.mirage, "use_pass_denoising_data")
        col.prop(context.scene.mirage, "use_pass_sample_count")
        col.prop(context.scene.mirage, "use_pass_glare")


class OBJECT_PT_mirage_section(bpy.types.Panel):
    """Object Properties of an empty: Mirage section plane (or box, for a Cube empty) and its caps."""
    bl_label = "Mirage Section"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"
    COMPAT_ENGINES = {"MIRAGE"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES and context.object is not None and context.object.type == "EMPTY"

    def draw_header(self, context):
        self.layout.prop(context.object, "mirage_section", text="")

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.active = context.object.mirage_section
        if context.object.empty_display_type == "CUBE":
            layout.prop(context.object, "mirage_section_box")
        layout.prop(context.object, "mirage_section_caps")


class VIEW3D_PT_mirage_realtime(bpy.types.Panel):
    """Header popover of the 3D viewport: real-time mode and its settings."""
    bl_label = "Mirage"
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_ui_units_x = 12

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        props = context.scene.mirage
        layout.prop(props, "mode")
        if props.mode == "NPR":
            _draw_npr_settings(layout, props)
        if props.mode != "RT":
            return
        _draw_realtime_settings(layout, props)
        if viewport_stats.get("realtime"):
            frame = viewport_stats["frame_stats"]
            box = layout.box().column(align=True)
            box.label(text=f"{viewport_stats['fps']:.0f} fps, {viewport_stats['width']} x "
                           f"{viewport_stats['height']}")
            box.label(text=f"Frame {frame['total_ms']:.1f} ms: paths {frame['path_ms']:.1f}, "
                           f"denoise {frame['denoise_ms']:.1f}")


def _draw_header(self, context):
    if context.engine != MirageRenderEngine.bl_idname:
        return
    props = context.scene.mirage
    label = next(item.name for item in props.bl_rna.properties["mode"].enum_items if item.identifier == props.mode)
    self.layout.popover(panel="VIEW3D_PT_mirage_realtime", text=label,
                        icon={"RT": "LIGHT_SUN", "NPR": "BRUSH_DATA"}.get(props.mode, "SHADING_RENDERED"))


def _compatible_panels():
    """Engine-agnostic built-in panels (format, output, etc.)."""
    for panel in bpy.types.Panel.__subclasses__():
        engines = getattr(panel, "COMPAT_ENGINES", None)
        if engines is not None and "BLENDER_RENDER" in engines:
            yield panel


class MATERIAL_PT_mirage_dispersion(bpy.types.Panel):
    """Mirage's own glass dispersion (Blender's BSDFs have no dispersion input): the Abbe
    number of the material's refraction, 0 for none."""
    bl_label = "Mirage Dispersion"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"
    bl_options = {"DEFAULT_CLOSED"}
    COMPAT_ENGINES = {"MIRAGE"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES and context.material is not None

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(context.material, "mirage_abbe")


classes = (MirageRenderEngine, MirageRenderSettings, RENDER_PT_mirage_mode, RENDER_PT_mirage_sampling,
           RENDER_PT_mirage_light_paths, OBJECT_PT_mirage_section,
           VIEWLAYER_PT_mirage_passes, VIEW3D_PT_mirage_realtime, MATERIAL_PT_mirage_dispersion)


# mNPR's scene properties, with its names, defaults and meaning.
_MNPR_PROPS = {
    "mnpr_use_strokes": bpy.props.BoolProperty(
        name="Painted Strokes", description="Shade surfaces in brush-stroke patches, each lit as one flat facet",
        default=True, update=_stroke_changed),
    "mnpr_stroke_size": bpy.props.FloatProperty(
        name="Stroke Size", description="Width of a stroke in scene units",
        default=0.1, min=0.001, soft_max=1.0, subtype="DISTANCE", unit="LENGTH", update=_stroke_changed),
    "mnpr_stroke_stretch": bpy.props.FloatProperty(
        name="Stroke Stretch", description="Length of a stroke relative to its width",
        default=3.0, min=1.0, soft_max=8.0, update=_stroke_changed),
    "mnpr_stroke_strength": bpy.props.FloatProperty(
        name="Stroke Strength",
        description="How flat each stroke is shaded: 0 keeps the smooth surface, 1 is fully flat",
        default=1.0, min=0.0, max=1.0, subtype="FACTOR", update=_stroke_changed),
}
_MNPR_OWNED = []


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mirage = bpy.props.PointerProperty(type=MirageRenderSettings)
    _start_prefetch()
    bpy.types.Object.mirage_section = bpy.props.BoolProperty(
        name="Mirage Section", description="This empty cuts away everything on its +Z side in Mirage "
        "(camera rays, bounces and shadows; up to 4 planes); shown as a Cube it is a section box "
        "(up to 4)", default=False)
    bpy.types.Object.mirage_section_box = bpy.props.EnumProperty(
        name="Box", description="What a section box cuts away",
        items=(("KEEP", "Keep Inside", "Cut away everything outside the box"),
               ("CUT", "Cut Inside", "Cut away everything inside the box (a cutaway)")), default="KEEP")
    bpy.types.Object.mirage_section_caps = bpy.props.BoolProperty(
        name="Caps", description="Close the cut of every closed mesh this plane cuts with a cap in the "
        "mesh's first material", default=True)
    bpy.types.Material.mirage_abbe = bpy.props.FloatProperty(
        name="Abbe Number", description="Dispersion of the material's refraction as an Abbe number "
        "(crown glass about 60, dense flint about 25; lower disperses more); 0 for none",
        default=0.0, min=0.0, soft_min=10.0, soft_max=100.0)
    # mNPR's own stroke settings, shared so a file renders alike in both (registered here
    # unless mNPR's Blender build already has them).
    for name, prop in _MNPR_PROPS.items():
        if not hasattr(bpy.types.Scene, name):
            setattr(bpy.types.Scene, name, prop)
            _MNPR_OWNED.append(name)
    for panel in _compatible_panels():
        panel.COMPAT_ENGINES.add(MirageRenderEngine.bl_idname)
    bpy.types.VIEW3D_HT_header.append(_draw_header)
    for handlers, fn in _HANDLERS:
        handlers.append(fn)


def unregister():
    for handlers, fn in _HANDLERS:
        if fn in handlers:
            handlers.remove(fn)
    bpy.types.VIEW3D_HT_header.remove(_draw_header)
    for panel in _compatible_panels():
        panel.COMPAT_ENGINES.discard(MirageRenderEngine.bl_idname)
    del bpy.types.Scene.mirage
    del bpy.types.Object.mirage_section
    del bpy.types.Object.mirage_section_caps
    del bpy.types.Object.mirage_section_box
    del bpy.types.Material.mirage_abbe
    while _MNPR_OWNED:
        delattr(bpy.types.Scene, _MNPR_OWNED.pop())
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    free_session()
