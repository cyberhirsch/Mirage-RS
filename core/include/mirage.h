/* Mirage core: C ABI used by the Blender add-on (via ctypes). */
#pragma once
#include <stdint.h>

#ifdef _WIN32
#  ifdef TLX_BUILDING
#    define TLX_API __declspec(dllexport)
#  else
#    define TLX_API __declspec(dllimport)
#  endif
#else
#  define TLX_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TlxSession TlxSession;

/* World-space camera. Perspective: ray = origin -> lower_left + u*right + v*up.
   Orthographic: ray = origin + lower_left + u*right + v*up along forward.
   u, v run 0..1 from the bottom-left pixel, matching Blender's pixel order.
   OSL camera (ortho = TLX_CAMERA_OSL): the shader set with tlx_set_camera_shader
   makes the rays in camera space; right, up and forward are that space's unit x, y
   and z axes in the world, and the remaining fields answer the shader's cam:
   attributes. */
enum { TLX_CAMERA_PERSPECTIVE = 0, TLX_CAMERA_ORTHOGRAPHIC = 1, TLX_CAMERA_OSL = 2 };

typedef struct TlxCamera {
    float origin[3];
    float lower_left[3];
    float right[3];
    float up[3];
    float forward[3];
    int32_t ortho;
    float sensor_size[2];   /* mm, after sensor fit */
    float aperture_size;    /* lens radius / focal length; 0 = pinhole */
    float aperture_ratio;   /* anamorphic bokeh ratio */
    float focal_distance;   /* m */
    /* OSL camera: the shader's sensor position is raster[0..1] + raster[2..3] * the image
       position (0..1 from the bottom left). All zero = the image is the sensor; the
       viewport's camera view maps its frame to the sensor this way. */
    float raster[4];
    /* Perspective depth of field (Cycles' thin lens): lens radius in scene units (0 = off),
       aperture blades (0 = round) and their rotation in radians; aperture_ratio and
       focal_distance as above. */
    float lens_radius;
    int32_t aperture_blades;
    float aperture_rotation;
    /* Camera motion blur: 1 = the shutter closes at the pose below (the fields above are
       the pose at shutter open); each sample takes a uniform time between them. */
    int32_t motion;
    float origin1[3];
    float lower_left1[3];
    float right1[3];
    float up1[3];
    float forward1[3];
} TlxCamera;

enum { TLX_MAT_CONSTANT_METAL_FRESNEL = 1, TLX_MAT_FULL_TRANSMISSION_TINT = 2 };

/* Normal map spaces, as Blender's Normal Map node. */
enum { TLX_NORMAL_TANGENT = 0, TLX_NORMAL_OBJECT = 1, TLX_NORMAL_WORLD = 2 };

/* Principled BSDF subset, Blender parameter meanings. Texture fields hold a
   texture id from tlx_add_texture or -1; a texture replaces the constant
   (for roughness and metallic its luminance is used; for emission it
   multiplies emission_color). normal_tex is a normal map (Normal Map node);
   bump_tex a height map whose luminance drives a Bump node applied after it,
   bump_step its texel size in UV (width, height). */
typedef struct TlxMaterial {
    float base_color[3];
    int32_t base_color_tex;
    float specular_tint[3];
    int32_t roughness_tex;
    float emission_color[3];
    int32_t emission_tex;
    float roughness;
    float metallic;
    float ior;
    float specular_ior_level;  /* 0.5 = IOR unchanged, 0 = no specular layer */
    float transmission;
    float emission_strength;
    int32_t metallic_tex;
    int32_t flags;
    int32_t normal_tex;
    int32_t normal_space;
    float normal_strength;
    int32_t bump_tex;
    float bump_strength;
    float bump_distance;   /* negative = inverted */
    float bump_step[2];
    /* Closures and node programs (see tlx_set_node_program). A material is
       num_closures entries: the one its id names, then extra_closures onwards. *_reg fields name a
       register the material's program fills, -1 = use the constant or texture. */
    int32_t closure;          /* TLX_CLOSURE_* */
    int32_t num_closures;     /* first entry: entries in this material (0 counts as 1) */
    int32_t extra_closures;   /* first entry: index of the material's closures 2..n */
    float weight;             /* closure weight, times weight_reg if bound */
    int32_t weight_reg;
    int32_t program;          /* first entry: first node op, -1 = none */
    int32_t program_length;
    int32_t material_flags;   /* first entry: TLX_MATERIAL_* */
    int32_t base_color_reg;
    int32_t roughness_reg;
    int32_t metallic_reg;
    int32_t transmission_reg;
    int32_t emission_color_reg;
    int32_t emission_strength_reg;
    int32_t normal_reg;
    int32_t bump_reg;
    int32_t specular_reg;
    /* Principled layers, as Cycles: a coat (GGX dielectric over the rest, tinted by
       absorption), a sheen, and anisotropic roughness of the specular lobes along a tangent
       (radial around the object's Z axis unless tangent_reg holds one). */
    float coat_weight;
    float coat_roughness;
    float coat_ior;
    float coat_tint[3];
    float sheen_weight;
    float sheen_roughness;
    float sheen_tint[3];
    float anisotropic;
    float anisotropic_rotation;
    int32_t coat_weight_reg;
    int32_t coat_roughness_reg;
    int32_t coat_tint_reg;
    int32_t sheen_weight_reg;
    int32_t sheen_tint_reg;
    int32_t anisotropic_reg;
    int32_t tangent_reg;
    /* The material's displaced normal (Displacement output rendered as bump), read from the
       first closure: it replaces the shading normal of every closure, as Cycles' sd->N. */
    int32_t displace_reg;
    /* Principled subsurface (random walk): weight (or weight_reg), radius already times
       Subsurface Scale, anisotropy, IOR (skin), method TLX_SSS_*. */
    float subsurface_weight;
    float subsurface_radius[3];
    float subsurface_anisotropy;
    float subsurface_ior;
    int32_t subsurface_method;
    int32_t subsurface_weight_reg;
    int32_t subsurface_scale_reg;          /* multiplies subsurface_radius when set */
    int32_t anisotropic_rotation_reg;
    int32_t displace_vector_reg;           /* first closure: the Displacement output's world-space
                                              offset (true displacement, tlx_eval_displacement); -1 = none */
    float abbe;                            /* dispersion of a refracting closure: Abbe number at the
                                              d line (ior there), 0 = none (Mirage's own, milestone 12) */
    int32_t coat_normal_reg;               /* Principled Coat Normal: register of the world normal its
                                              graph computes; -1 = the coat uses the shading normal */
} TlxMaterial;

/* A medium inside the closed meshes of a material (its Volume output). Coefficients per
   unit length, linear RGB. Homogeneous: the constants below. Heterogeneous: volume
   closures in the material table (TLX_CLOSURE_VOLUME_*, TLX_CLOSURE_EMISSION; weight times
   colour, from registers where bound), num_closures from closures on, the first holding
   the node program, evaluated at points inside. */
typedef struct TlxVolume {
    uint32_t material;     /* the material's id (its first entry) */
    float scatter[3];      /* scattering coefficient, sigma_s */
    float absorption[3];   /* absorption coefficient, sigma_a */
    float emission[3];     /* emitted radiance per unit length */
    float anisotropy;      /* Henyey-Greenstein g, -1..1 */
    int32_t closures;      /* heterogeneous: first closure's index in the material table; -1 = homogeneous */
    int32_t num_closures;
    int no_extinction;     /* heterogeneous: no scattering or absorption closure, emission proven at most 1/3 */
    float majorant;        /* heterogeneous: bound on the extinction (largest component of
                              sigma_s + sigma_a) anywhere inside; 0 = estimated along each ray */
    int32_t sampling;      /* direct light in a homogeneous medium (Cycles' Volume > Sampling):
                              TLX_VOLUME_SAMPLE_* */
} TlxVolume;

/* TLX_VOLUME_SAMPLE_MIS: distance and equiangular sampling toward point, spot and area lights,
   combined by multiple importance sampling; DISTANCE: distance sampling only; EQUIANGULAR:
   equiangular toward those lights (distance sampling for the others). */
enum { TLX_VOLUME_SAMPLE_MIS = 0, TLX_VOLUME_SAMPLE_DISTANCE = 1, TLX_VOLUME_SAMPLE_EQUIANGULAR = 2 };

enum { TLX_SSS_RANDOM_WALK = 0, TLX_SSS_RANDOM_WALK_SKIN = 1, TLX_SSS_LEGACY = 2 };

enum {
    TLX_CLOSURE_PRINCIPLED = 0, TLX_CLOSURE_TRANSLUCENT = 1, TLX_CLOSURE_TRANSPARENT = 2,
    TLX_CLOSURE_EMISSION = 3, TLX_CLOSURE_HOLDOUT = 4
};
/* TLX_MATERIAL_NO_NEE: emissive triangles of the material are not light-sampled (leave
   them out of tlx_set_emissive_triangles); rays that hit them count them in full.
   TLX_MATERIAL_VOLUME_BOUNDARY: no surface, only a volume (Cycles): rays pass without
   counting a transparent bounce. */
enum { TLX_MATERIAL_TRANSPARENT = 1, TLX_MATERIAL_LIGHT_PATH = 2, TLX_MATERIAL_NO_NEE = 4,
       TLX_MATERIAL_VOLUME_BOUNDARY = 8 };

/* One node-program instruction; opcodes and operands as tlx::NodeOp in shared.h. */
typedef struct TlxNodeOp {
    int32_t op, dst, a, b;
    int32_t c, i0, flags, pad;
    float k[4];
} TlxNodeOp;

enum {
    TLX_LIGHT_POINT = 0,
    TLX_LIGHT_SPOT = 1,
    TLX_LIGHT_SUN = 2,
    TLX_LIGHT_AREA_RECT = 3,
    TLX_LIGHT_AREA_DISK = 4
};

/* TLX_LIGHT_LINKED: light linking; bits 8-12 of flags give the light's receiver set k, and the
   light reaches only instances whose receiver mask (instance info float 19, as uint32 bits)
   has bit k.
   TLX_LIGHT_SHADOW_LINKED: shadow linking; bits 16-20 of flags give the light's blocker set k,
   and only instances whose blocker mask (tlx_set_shadow_sets) has bit k cast its shadows.
   TLX_LIGHT_HIDE_*: the light's ray visibility (Object > Visibility > Ray Visibility) off for
   rays after a diffuse, glossy, transmission or volume scattering bounce: such rays do not
   see it, and next-event estimation leaves out the closures of that kind. */
enum { TLX_LIGHT_VISIBLE_CAMERA = 1, TLX_LIGHT_LINKED = 2, TLX_LIGHT_SHADOW_LINKED = 4,
       TLX_LIGHT_HIDE_DIFFUSE = 1 << 24, TLX_LIGHT_HIDE_GLOSSY = 1 << 25,
       TLX_LIGHT_HIDE_TRANSMISSION = 1 << 26, TLX_LIGHT_HIDE_SCATTER = 1 << 27 };

/* Emission is radiometric and already includes colour, power and exposure:
   point/spot = intensity (W/sr), sun = irradiance (W/m^2), area = radiance. */
typedef struct TlxLight {
    int32_t type;
    float position[3];   /* point/spot/area centre */
    float direction[3];  /* spot/area: unit emission axis; sun: unit direction towards the sun */
    float u[3];          /* area: full extent along local X */
    float v[3];          /* area: full extent along local Y */
    float radius;        /* point/spot: sphere radius; sun: angular radius in radians */
    float emission[3];
    float spot_cos_half; /* spot: cos of half the cone angle */
    float spot_smooth;   /* spot: (1 - spot_cos_half) * blend */
    float area;          /* area lights: surface area in m^2 */
    float weight;        /* relative probability of sampling this light, > 0 */
    int32_t flags;       /* TLX_LIGHT_VISIBLE_CAMERA, TLX_LIGHT_HIDE_* */
    float spread;        /* area: Blender's Spread in radians; 0 or >= pi = a plain Lambertian emitter */
} TlxLight;

typedef struct TlxSettings {
    float world_color[3];  /* constant environment radiance */
    uint32_t max_bounces;  /* 0 = direct light only */
    int32_t transparent_background;
    uint32_t seed;
    float adaptive_threshold;       /* noise level at which a pixel stops; 0 = off */
    uint32_t adaptive_min_samples;  /* samples before the first convergence test */
    /* Toon shading and outlines (Mirage NPR) instead of path tracing. */
    int32_t npr;
    uint32_t npr_bands;          /* brightness levels per light, >= 1 */
    int32_t npr_shadows;         /* lights cast hard shadows */
    float npr_specular;          /* strength of the hard highlight; 0 = none */
    float npr_line_width;        /* outline width in pixels; 0 = none */
    float npr_line_color[3];
    float npr_crease_angle;      /* radians: a fold sharper than this draws a line */
    float npr_depth_threshold;   /* relative depth step that draws a line */
    float npr_fill;              /* unshadowed share of each light's strength on every surface */
    /* Cycles' integrator settings, as Cycles applies them; ignored unless use_integrator
       (then bounces are limited only by max_bounces, 16 transparent surfaces, no clamps). */
    int32_t use_integrator;
    uint32_t max_diffuse_bounces;      /* per bounce type, counted by the lobe sampled */
    uint32_t max_glossy_bounces;
    uint32_t max_transmission_bounces;
    uint32_t max_transparent_bounces;  /* transparent surfaces a ray passes */
    float clamp_direct;                /* sample clamp of direct light (sum of RGB); 0 = off */
    float clamp_indirect;              /* of indirect light; 0 = off */
    float filter_glossy;               /* blur of glossy lobes after blurry bounces; 0 = off */
    int32_t caustics_reflective;       /* glossy reflection after a diffuse bounce */
    int32_t caustics_refractive;       /* glossy refraction after a diffuse bounce */
    float light_threshold;             /* light samples below it are culled by roulette; 0 = off */
    /* Mirage NPR: npr_use_bands switches the toon bands above (off: the path tracer shades,
       outlines stay). Painted strokes work in every mode: each stroke is one flat facet, its
       cell's normal from tlx_set_stroke_table. */
    int32_t npr_use_bands;
    int32_t npr_strokes;
    float npr_stroke_size;             /* world units per grid cell (one stroke width) */
    float npr_stroke_stretch;          /* length / width of a stroke, >= 1 */
    float npr_stroke_strength;         /* mix of the stroke normal into the surface normal */
    int32_t npr_stroke_anchor;         /* 0 world (mNPR), 1 object */
    int32_t npr_stroke_shape;          /* 0 mNPR (3D directions), 1 tangent (directions in the surface) */
    float npr_stroke_hue;              /* per-stroke hue jitter (turns); 0 = off */
    float npr_stroke_value;            /* per-stroke brightness jitter; 0 = off */
    float npr_erode;                   /* NPR: pixels noise bites into silhouettes; 0 = off */
    float npr_spill;                   /* NPR: pixels colour spills past silhouettes; 0 = off */
    float npr_brush_noise;             /* NPR: size of the erode and spill noise, in pixels */
    /* Glare and bloom: the aperture's diffraction pattern and a veil, added to the final
       image (after denoising) and given as TLX_PASS_GLARE. */
    float glare_strength;              /* 1 = physical; 0 = off */
    float glare_veil;                  /* share of light in the wide veil */
    float glare_threshold;             /* only light above it glares; 0 = all */
    float glare_fstop;
    float glare_pixel_pitch;           /* sensor metres per pixel at this render size; 0 = 36 mm / width */
    int32_t glare_blades;              /* 0 = round */
    float glare_rotation;
    float glare_ratio;
    /* OSL camera: 1 = baked lens (rays from tables baked from the shader: chief rays per
       colour channel, vignetting, pupil and focus per film position), 0 = the full shader,
       2 = baked in real time only (tlx_render_frame), the full shader otherwise. */
    int32_t lens_baked;
    /* Section planes: up to 4; plane i is (nx, ny, nz, d) and cuts away every surface where
       n . p + d > 0, for every ray (camera, bounces, shadows). */
    int32_t clip_count;
    float clip_planes[16];
    uint32_t max_volume_bounces;       /* volume scattering events past which a path only collects emission */
    /* Surfaces whose transparency depends on the ray type (Light Path tricks, e.g. transparent
       to shadow rays only): 0 = as Cycles, light samples through them keep their usual MIS
       weight; 1 = light samples through them count in full and BSDF rays through them not at
       all (unbiased for what such a surface means, brighter than Cycles). */
    int32_t light_path_full_weight;
    /* How next-event estimation picks a light: 0 = Mirage's (by power, analytic lights by
       their estimated irradiance at the shading point); 1 = as Cycles' light distribution
       (Light Tree off): half of the samples to lamps (each light and the environment
       alike), half to emissive triangles by area, the whole to one kind if the other is
       missing. */
    int32_t light_selection;
    /* Section boxes: up to 4; box i is the unit cube |q| <= 1 of q = M p with M the 3 x 4
       world-to-box matrix clip_boxes[12 i .. 12 i + 11] (rows); bit i of clip_box_cut set:
       everything inside the box is cut away, else everything outside it. */
    int32_t clip_box_count;
    float clip_boxes[48];
    uint32_t clip_box_cut;
    /* Russian roulette as Cycles (use_integrator): a path is ended with probability
       1 - min(sqrt(max throughput), 1) at surfaces past these many bounces (transparent ones
       counted apart), the survivors weighted up. */
    uint32_t min_light_bounces;
    uint32_t min_transparent_bounces;
    /* Samples per launch; 0 = about 2^21 paths per launch, up to 64. */
    uint32_t launch_samples;
} TlxSettings;

/* The painted-stroke normal table: count entries of keys (x, y, z, mesh) of stroke cells
   (mesh -1 for world anchoring, cells of world positions; else cells of the mesh's rest
   positions) and their normals (xyz, unnormalised sums; object space for mesh keys).
   Empty removes it. */
TLX_API int tlx_set_stroke_table(TlxSession* session, const int32_t* keys, const float* normals, uint32_t count);

/* tlx_set_stroke_table in two steps, so the first can run on another thread: the hash table of
   count rows (no GPU, no session) into tlx_stroke_cell_capacity(count) keys (4 ints) and
   normals (4 floats), then its upload. */
TLX_API uint32_t tlx_stroke_cell_capacity(uint32_t count);
TLX_API int tlx_build_stroke_cells(const int32_t* keys, const float* normals, uint32_t count, int32_t* out_keys,
                                   float* out_normals);
TLX_API int tlx_set_stroke_cells(TlxSession* session, const int32_t* keys, const float* normals, uint32_t capacity);

/* Dekal decals projected natively (node op OP_DECAL in materials with Dekal's surface group),
   48 floats per decal in compositing order: inverse-ish axes Inv_i (C_i / |C_i|^2) with the
   translation, as rows (Inv_0 xyz, T.x), (Inv_1, T.y), (Inv_2, T.z); world box low xyz and
   layer; high xyz and flags (DECAL_* bits); atlas rect (u0, v0, du, dv); texture ids of the
   Color, Data, Normal and Slope pages (-1 none); 0.5 tiling xy, depth fade, uv rotation;
   0.5 + offset xy, angle fade K and B; colour opacity, roughness value, roughness opacity,
   normal opacity; bump distance x strength, displacement scale, midlevel and opacity;
   displacement blend (0 add, 1 max, 2 replace), colour blend (0 mix, 1 multiply, 2 overlay),
   cos and sin of the uv rotation. instance_layers: receiver layer bits per instance (bit n:
   the object's dcl_layer_<n>); instances past num_instances receive every layer. */
TLX_API int tlx_set_decals(TlxSession* session, const float* decals, uint32_t count,
                           const uint32_t* instance_layers, uint32_t num_instances);

/* Point splats (T-95): a TLXP point file (see core/src/points.h) splatted into final renders
   (tlx_render_samples), not into real-time frames. transform: object to world, 3 x 4 row
   major. radius: world units (scaled per point when the file carries radii); albedo: rgb;
   opacity 0..1; g: 0 = each point a small diffuse sphere (Lambert sphere phase), else the
   Henyey-Greenstein phase with that g (-0.95..0.95, e.g. 0.8 for spray); samples: point
   samples per render. ambient: rgb radiance around the points (may be null = black), times
   their ambient occlusion by the scene within ao_distance (0 = no occlusion; other points do
   not occlude), ao_rays rays per point, the AO averaged over ao_smooth groups of 64 sorted
   points on each side (0 = none). The set stays loaded across scene rebuilds until tlx_clear_points;
   the same file and transform again keep the sorted set. */
typedef struct TlxPointStats {
    uint64_t count;
    int32_t resident;        /* 1 = on the card, 0 = streamed from pinned host memory */
    float read_ms, sort_ms, encode_ms, upload_ms;
    float shade_ms, splat_ms;  /* last final render */
    uint32_t samples;
    uint64_t device_bytes, host_bytes;
} TlxPointStats;
TLX_API int tlx_set_points(TlxSession* session, const char* path, const float* transform, float radius,
                           const float* albedo, float opacity, float g, uint32_t samples, const float* ambient,
                           float ao_distance, uint32_t ao_rays, uint32_t ao_smooth);
TLX_API int tlx_clear_points(TlxSession* session);
TLX_API int tlx_get_point_stats(TlxSession* session, TlxPointStats* stats);

/* Per-pixel averages, width * height * 4 floats each, rows bottom to top. */
enum {
    TLX_PASS_COMBINED = 0,  /* RGBA */
    TLX_PASS_ALBEDO = 1,    /* denoising albedo RGB, A = depth along the camera axis (1e10 = no hit) */
    TLX_PASS_DENOISING_NORMAL = 2,  /* world-space normal of the first non-specular hit */
    TLX_PASS_NORMAL = 3,    /* world-space shading normal of the first hit, A = samples taken */
    TLX_PASS_DENOISED = 4,  /* RGBA from the last tlx_denoise */
    TLX_PASS_FLOW = 5,      /* real-time: motion vector in pixels (previous -> this frame) in RG, for tests */
    TLX_PASS_GLARE = 6      /* light the glare added to the final image (denoised if denoised) */
};

typedef struct TlxStats {
    uint32_t samples;        /* samples rendered since the last restart */
    uint32_t active_pixels;  /* pixels still sampling after the last adaptive test */
} TlxStats;

/* Real-time mode: one sample per pixel and frame (tlx_render_frame). */
typedef struct TlxRealtime {
    uint32_t frame;              /* frame counter; decorrelates the frames' random numbers */
    int32_t reset;               /* 1 = drop history: reservoirs, radiance cache, denoiser */
    int32_t restir;              /* ReSTIR DI for direct light at the first vertex */
    uint32_t restir_candidates;  /* light samples per pixel and frame */
    uint32_t restir_spatial;     /* neighbours merged per pixel */
    int32_t restir_temporal;     /* reuse the previous frame's reservoirs */
    int32_t radiance_cache;      /* end paths past the first bounce in the radiance cache */
    int32_t denoise;             /* TLX_REALTIME_DENOISE_* */
    float cache_cell_scale;      /* cell size = 2^floor(log2(distance * scale)); 0 = 0.01 */
    int32_t restir_flags;        /* TLX_RESTIR_* */
    uint32_t max_bounces;        /* 0 = the session's max_bounces */
    int32_t readback;            /* out_rgba null: 1 = copy into the core's page-locked buffer (tlx_frame_pixels);
                                    2 = pipelined: the copy overlaps the caller's work and the next frame,
                                    tlx_frame_pixels gives the previous frame (one frame of latency) */
    uint32_t history_frames;     /* reprojected running average of the noisy frames over up to this
                                    many frames, before the denoiser; 0 or 1 = off */
} TlxRealtime;

enum {
    TLX_REALTIME_DENOISE_OFF = 0,
    TLX_REALTIME_DENOISE_TEMPORAL = 1,  /* OptiX temporal denoiser at full resolution */
    TLX_REALTIME_DENOISE_UPSCALE = 2,   /* render at half width and height, temporal 2x upscaling denoiser */
};

enum {
    TLX_RESTIR_VISIBILITY_REUSE = 1,  /* shadow-test the chosen sample before sharing it */
    TLX_RESTIR_SPATIAL_HISTORY = 2,   /* next frame reuses the spatially merged reservoir */
    TLX_REALTIME_NO_STILL = 256,      /* treat every frame as moving (milestone 8 behaviour), for tests */
    TLX_REALTIME_NO_LENS = 512,       /* OSL camera: no lens reprojection (milestone 8 behaviour), for tests */
};

/* Timings of the last tlx_render_frame, in milliseconds (pipelined readback: of the frame
   tlx_frame_pixels returns; total_ms is then GPU time up to the end of its copy). */
typedef struct TlxFrameStats {
    float build_ms;     /* acceleration structures and scene upload */
    float restir_ms;    /* first hit, motion vectors, candidates, temporal reuse */
    float path_ms;      /* spatial reuse, shading, paths */
    float cache_ms;     /* radiance cache update */
    float denoise_ms;
    float total_ms;     /* including the readback */
    int32_t ias_refit;  /* 1 = the instance tree was refitted, not rebuilt */
    uint32_t gas_refits;  /* mesh trees refitted since the previous frame */
    float enqueue_ms;     /* host time of this call until all its GPU work was enqueued */
    /* OSL camera (milestone 9): 1 = reprojected through the baked lens inverse, 0 = the lens
       folds and moving frames start a fresh history, -1 = no OSL camera. */
    int32_t lens_reprojection;
    float lens_bake_ms;   /* time of the last lens bake, 0 if this frame did not bake */
    float lens_folded;    /* fraction of the lens's film cells with flipped orientation */
    int32_t lens_noisy;   /* 1 = the lens's samples vary (vignetting, spectral): background keeps history */
    uint32_t pipeline_bound;  /* launch parameters the frame's pipeline compiled out (bits); 0 = generic */
    uint32_t still_samples;   /* paths per pixel a still view has added so far (unbiased still frames); 0 otherwise */
} TlxFrameStats;

enum {
    TLX_TEX_RGBA8_SRGB = 0,    /* 4 bytes per pixel, sRGB-encoded colour */
    TLX_TEX_RGBA8_LINEAR = 1,  /* 4 bytes per pixel, linear data */
    TLX_TEX_RGBA16F = 2,       /* 4 halfs per pixel, linear */
    TLX_TEX_RGBA32F = 3,       /* 4 floats per pixel, linear */
    TLX_TEX_RGBA16_SRGB = 4    /* 4 uint16 per pixel, sRGB-encoded colour (16-bit files) */
};
enum { TLX_FILTER_LINEAR = 0, TLX_FILTER_CLOSEST = 1 };
enum { TLX_WRAP_REPEAT = 0, TLX_WRAP_EXTEND = 1, TLX_WRAP_CLIP = 2 };

TLX_API const char* tlx_version(void);
/* Message of the last failed call on this thread, or "" if none. */
TLX_API const char* tlx_last_error(void);

/* kernel_dir holds device.ptx. Returns NULL on failure. */
TLX_API TlxSession* tlx_create(const char* kernel_dir);
TLX_API void tlx_destroy(TlxSession* session);

/* Painted strokes' table (no GPU, no session): count samples in stroke-grid space (3 floats),
   unit normals for the Tangent shape (3 floats) or NULL, normals to sum (3 doubles), the keys'
   fourth column (one int each). Writes up to count rows sorted by key: keys (4 ints), summed
   normals (3 floats). Returns the rows written, or -1. */
TLX_API int tlx_stroke_table(const float* points, const float* units, const double* normals, const int* ids,
                             long long count, float stretch, int* out_keys, float* out_normals);

/* Kernel modules (T-80) are shared by every session of the process and compiled once.
   Background compiles queued or running right now: */
TLX_API unsigned int tlx_pending_compiles(void);
/* 1 if tlx_create would not compile the generic module; 0 if not: its compile then starts
   in the background. */
TLX_API int tlx_kernel_ready(const char* kernel_dir);
/* Queues background compiles of the modules used recently (after an update, say). */
TLX_API int tlx_prefetch_modules(TlxSession* session);

/* All int-returning calls: >= 0 on success, -1 on failure (see tlx_last_error). */

/* Drops meshes, instances, textures, emissive triangles and the environment. */
TLX_API int tlx_clear_scene(TlxSession* session);

/* Drops instances only. Meshes and textures stay for the next render, so an
   exporter can keep what did not change and remove the rest. */
TLX_API int tlx_clear_instances(TlxSession* session);
TLX_API int tlx_remove_mesh(TlxSession* session, int mesh_id);
TLX_API int tlx_remove_texture(TlxSession* session, int texture_id);

/* positions: num_vertices * 3 floats. indices: num_triangles * 3.
   corner_normals: num_triangles * 3 * 3 floats (one normal per triangle corner).
   corner_uvs: num_triangles * 3 * 2 floats, or NULL.
   triangle_materials: num_triangles material ids, or NULL for 0.
   Returns the mesh id. */
TLX_API int tlx_add_mesh(TlxSession* session,
                         const float* positions, uint32_t num_vertices,
                         const uint32_t* indices, uint32_t num_triangles,
                         const float* corner_normals,
                         const float* corner_uvs,
                         const uint32_t* triangle_materials);

/* Hair as Catmull-Rom curves. points: num_points * 4 floats (x, y, z, radius, object
   space). segments: num_segments indices, each the first of the 4 points that define a
   segment (the curve runs between the 2nd and 3rd). segment_materials: num_segments material
   ids, or NULL for 0. ribbons: 0 for round curves (Cycles' 3D Curves), else flat strips facing
   the ray with that many quads per segment (Cycles' Rounded Ribbons and its Subdivisions).
   point_info: num_points * 4 floats for the Curves Info node (intercept, the curve's length,
   the curve's random, 0), or NULL for zeros. Returns a mesh id, instanced as meshes are. */
TLX_API int tlx_add_curves(TlxSession* session, const float* points, uint32_t num_points,
                           const uint32_t* segments, uint32_t num_segments, const uint32_t* segment_materials,
                           uint32_t ribbons, const float* point_info);

/* transform_3x4: row-major object-to-world matrix (top three rows). */
TLX_API int tlx_add_instance(TlxSession* session, int mesh_id, const float* transform_3x4);

/* Object ray visibility, as Blender's: which kinds of rays see an instance. */
enum {
    TLX_VISIBLE_CAMERA = 1, TLX_VISIBLE_SHADOW = 2, TLX_VISIBLE_DIFFUSE = 4, TLX_VISIBLE_GLOSSY = 8,
    TLX_VISIBLE_TRANSMISSION = 16, TLX_VISIBLE_ALL = 31
};
/* tlx_add_instance with a TLX_VISIBLE_* mask. */
TLX_API int tlx_add_instance_visible(TlxSession* session, int mesh_id, const float* transform_3x4,
                                     uint32_t visibility);
/* count instances at once: mesh ids, 12 floats each of transforms, visibility masks. */
TLX_API int tlx_add_instances(TlxSession* session, uint32_t count, const int32_t* mesh_ids,
                              const float* transforms_3x4, const uint32_t* visibility);

/* Object motion blur: instances (indices in tlx_add_instance order since the last
   tlx_clear_instances) that move during the shutter, with their transforms at shutter open
   and close (12 floats each). Each sample of a final render takes one time in the shutter
   for its camera and all its rays; the instance moves between the two poses, its rotation
   interpolated spherically and its translation and scale linearly (as Cycles). Replaces
   the motion set before; count 0 clears it. */
TLX_API int tlx_set_instance_motion(TlxSession* session, uint32_t count, const uint32_t* instances,
                                    const float* open_3x4, const float* close_3x4);

/* Colour attribute of a mesh for the Color Attribute node: RGBA per triangle corner
   (12 floats per triangle), linear. Null removes it (the node then reads white). */
TLX_API int tlx_set_mesh_colors(TlxSession* session, int mesh_id, const float* corner_colors);

/* Rest position of a mesh for painted strokes anchored to objects: object-space xyz per
   triangle corner (9 floats per triangle), the undeformed shape, so strokes stay put while
   the mesh deforms. Null removes it (strokes then follow the current positions). */
TLX_API int tlx_set_mesh_rest(TlxSession* session, int mesh_id, const float* corner_positions);

/* Undisplaced normals of a truly displaced mesh: object-space xyz per triangle corner (9
   floats per triangle), with tlx_set_mesh_rest holding the undisplaced positions. Displacement
   and Bump then bumps from the undisplaced surface, as Cycles. Null removes them. */
TLX_API int tlx_set_mesh_rest_normals(TlxSession* session, int mesh_id, const float* corner_normals);

/* Mesh flags: 1 = round (hair tubes, point spheres): its interpolated normals are also its
   geometric normals, as Cycles' curves and points have a single normal. */
TLX_API int tlx_set_mesh_flags(TlxSession* session, int mesh_id, uint32_t flags);

/* Object Info for node programs, 20 floats per instance in the order of
   tlx_add_instance calls: location xyz, random, colour rgba, pass index, 3 unused, then the
   Generated texture space: low corner xyz, holdout (1 = the object is a holdout), 1 / size
   xyz, unused (Generated =
   (object position - low) * (1 / size)). Instances past count read location 0, colour 1,
   random 0, Generated from the unit box [-1, 1]. */
TLX_API int tlx_set_instance_info(TlxSession* session, const float* info, uint32_t count);

/* Shadow linking: one blocker mask per instance, in the order of tlx_add_instance calls; bit k
   set when the instance casts shadows of lights with blocker set k (TLX_LIGHT_SHADOW_LINKED).
   Instances past count block every light. count 0 clears the masks. */
TLX_API int tlx_set_shadow_sets(TlxSession* session, const uint32_t* masks, uint32_t count);

/* Linking of emissive meshes: a value per instance, the receiver set + 1 in the low 16 bits and
   the blocker set + 1 above; 0 = none (the sets as lights' above). count 0 clears. */
TLX_API int tlx_set_emitter_links(TlxSession* session, const uint32_t* links, uint32_t count);

/* Rows bottom to top, as Blender stores them. Returns the texture id. */
TLX_API int tlx_add_texture(TlxSession* session, const void* pixels, uint32_t width, uint32_t height,
                            int32_t format, int32_t filter, int32_t wrap);

/* A 3D texture (volume grid): values x fastest, then y, then z; channels 1 or 4 floats per
   voxel. Read by node op OP_TEXTURE3D at coordinates in [0, 1]^3 (voxel centres at
   (i + 0.5) / size), zero outside. filter: TLX_FILTER_*. Returns the texture id, from the
   same ids as tlx_add_texture (tlx_remove_texture frees it). */
TLX_API int tlx_add_texture3d(TlxSession* session, const float* values, uint32_t width, uint32_t height,
                              uint32_t depth, uint32_t channels, int32_t filter);

/* Marks a texture as an atlas of UDIM tiles: cols x rows cells (tile 1001 + col + 10 * row,
   row 0 at the bottom), each holding a tile with a one-pixel border wrapped from its
   opposite edge. UV (u, v) then reads tile (floor(u), floor(v)) at the fractional part;
   UVs outside the grid read zero. cols = 0 makes it a plain texture again. */
TLX_API int tlx_set_texture_tiles(TlxSession* session, int texture, uint32_t cols, uint32_t rows);

/* Marks a texture's colour as premultiplied by its alpha (associated): lookups filter the
   premultiplied values and then divide by the filtered alpha (0 where alpha is 0), as
   Cycles does, so colour does not bleed from transparent texels. */
TLX_API int tlx_set_texture_associated(TlxSession* session, int texture, int associated);

/* Replace the node programs that materials point into: ops, and constants (float4
   each: matrices, lookup tables). Set before or with the materials that use them. */
TLX_API int tlx_set_node_program(TlxSession* session, const TlxNodeOp* ops, uint32_t num_ops,
                                 const float* consts, uint32_t num_consts);

/* Replace the material table. Ids outside it render with material 0. */
TLX_API int tlx_set_materials(TlxSession* session, const TlxMaterial* materials, uint32_t count);

/* True displacement: runs material's Displacement output (displace_vector_reg, after
   tlx_set_materials and tlx_set_node_program) at count mesh vertices. points: 8 floats per
   vertex, object-space position, object-space normal and UV; object_to_world: 3x4 row-major;
   texture_space: the object's Generated texture space as in tlx_set_instance_info (low corner
   xyz, 0, 1 / size xyz, 0), or NULL for [-1, 1]. offsets: 3 floats per vertex, the
   displacement in object space. */
TLX_API int tlx_eval_displacement(TlxSession* session, uint32_t material, uint32_t count, const float* points,
                                  const float* object_to_world, const float* texture_space, float* offsets);

/* Replace the volumes: at most one per material id. Rays inside a mesh of that material
   pass through the medium. Kept across tlx_set_materials. */
TLX_API int tlx_set_volumes(TlxSession* session, const TlxVolume* volumes, uint32_t count);

/* Analytic lights and emissive triangles are sampled together, by weight.
   Emissive triangles: world-space positions (count * 9 floats), corner UVs
   (count * 6 floats or NULL) and material ids; their weight is
   pi * area * luminance(emission_color * emission_strength). */
TLX_API int tlx_set_lights(TlxSession* session, const TlxLight* lights, uint32_t count);
TLX_API int tlx_set_emissive_triangles(TlxSession* session, const float* positions,
                                       const float* corner_uvs, const uint32_t* materials,
                                       uint32_t count);
/* The instance (tlx_add_instances order) of each emissive triangle of the last
   tlx_set_emissive_triangles, count equal to its: a light sample then evaluates the
   emission at the triangle's object-space point (Generated, Object and Object Info
   coordinates). Without it (or 0xFFFFFFFF) only UV coordinates are known. */
TLX_API int tlx_set_emissive_instances(TlxSession* session, const uint32_t* instances, uint32_t count);

/* Equirectangular environment, replacing settings.world_color, importance-sampled
   together with the lights. rgba: width * height * 4 linear floats, rows bottom
   to top, or NULL to remove it. scale: RGB multiplier (Background strength).
   rotation: row-major 3x3 mapping world directions to texture directions
   (Blender's Mapping node), or NULL for identity. */
/* Evaluates a world node program (ops [program, program + length) of tlx_set_node_program,
   its colour in register result_reg) for each texel of a width x height equirectangular map,
   rows bottom to top as tlx_set_environment takes them, with ray_flags (TLX node ray
   bits) as the Light Path the program sees. Writes width * height RGBA floats to out. */
TLX_API int tlx_bake_world(TlxSession* session, int program, int length, int result_reg, uint32_t ray_flags,
                           uint32_t width, uint32_t height, float* out);

/* What camera rays see of the world instead of the environment (a world whose Light Path
   tells camera rays apart), same layout as tlx_set_environment; null removes it. */
TLX_API int tlx_set_camera_environment(TlxSession* session, const float* rgba, uint32_t width, uint32_t height);

TLX_API int tlx_set_environment(TlxSession* session, const float* rgba, uint32_t width, uint32_t height,
                                const float* scale, const float* rotation);

/* The current environment's scale and rotation, as in tlx_set_environment, keeping its map
   and importance grid. Both are required; fails without an environment. */
TLX_API int tlx_set_environment_transform(TlxSession* session, const float* scale, const float* rotation);

TLX_API int tlx_set_camera(TlxSession* session, const TlxCamera* camera);

/* Camera shader for TLX_CAMERA_OSL, as OSL compiled it for OptiX: the shader group's
   PTX, its direct-callable entry name and OSL's shadeops library PTX. Null camera_ptx
   removes the shader. Rebuilds the pipeline; the shadeops module is kept while the
   same library is passed again. */
TLX_API int tlx_set_camera_shader(TlxSession* session, const char* camera_ptx, const char* entry,
                                  const char* shadeops_ptx);
/* Textures for the camera shader's texture() calls: ids[k] is the texture (from
   tlx_add_texture, -1 = none, reads black) for slot k of the shader's textures.txt.
   At most 8 slots; count 0 clears them. */
TLX_API int tlx_set_camera_textures(TlxSession* session, const int32_t* ids, uint32_t count);
TLX_API int tlx_set_settings(TlxSession* session, const TlxSettings* settings);

/* Writes width * height RGBA floats, scene-linear, rows bottom to top. */
TLX_API int tlx_render(TlxSession* session, uint32_t width, uint32_t height,
                       uint32_t samples, float* out_rgba);

/* Progressive rendering: adds samples [first_sample, first_sample + num_samples)
   to the accumulation buffer (first_sample = 0 restarts it; otherwise it must equal
   the samples so far, at the same size) and writes the average of all samples so
   far, or skips the readback when out_rgba is NULL. */
TLX_API int tlx_render_samples(TlxSession* session, uint32_t width, uint32_t height,
                               uint32_t first_sample, uint32_t num_samples, float* out_rgba);

/* Copies one pass (TLX_PASS_*) of the current accumulation. */
TLX_API int tlx_get_pass(TlxSession* session, int32_t pass, float* out_rgba);

/* Runs the OptiX AI denoiser on the current accumulation, guided by albedo and
   normal; read the result with TLX_PASS_DENOISED. */
TLX_API int tlx_denoise(TlxSession* session);

TLX_API int tlx_get_stats(TlxSession* session, TlxStats* stats);

/* Renders one real-time frame into out_rgba (width * height * 4 floats, may be null).
   History (reservoirs, cache, denoiser) carries over between calls of the same size. */
TLX_API int tlx_render_frame(TlxSession* session, uint32_t width, uint32_t height, const TlxRealtime* realtime,
                             float* out_rgba);
TLX_API int tlx_get_frame_stats(TlxSession* session, TlxFrameStats* stats);
/* The last frame rendered with readback = 1 (RGBA float, width * height * 4); valid until
   the next tlx_render_frame. */
TLX_API int tlx_frame_pixels(TlxSession* session, const float** pixels);

/* New vertex positions and corner normals for a mesh with unchanged topology: the mesh's
   tree is refitted instead of rebuilt (deforming meshes in real-time mode). */
TLX_API int tlx_update_mesh(TlxSession* session, int mesh_id, const float* positions, uint32_t num_vertices,
                            const float* corner_normals);

/* New points (x, y, z, radius) for curves with unchanged topology: their tree is refitted.
   point_info as in tlx_add_curves, or NULL to keep it. */
TLX_API int tlx_update_curves(TlxSession* session, int mesh_id, const float* points, uint32_t num_points,
                              const float* point_info);

#ifdef __cplusplus
}
#endif
