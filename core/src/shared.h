// Data shared between host code and OptiX programs.
#pragma once
#include <optix_types.h>
#include <texture_types.h>
#include <vector_types.h>

namespace tlx {

enum LightType : int {
    LIGHT_POINT = 0,
    LIGHT_SPOT = 1,
    LIGHT_SUN = 2,
    LIGHT_AREA_RECT = 3,
    LIGHT_AREA_DISK = 4,
    LIGHT_ENVIRONMENT = 5,  // added by the core when an environment map is set
};

enum LightFlags : int {
    LIGHT_VISIBLE_CAMERA = 1,
    LIGHT_LINKED = 2,  // see TLX_LIGHT_LINKED
    LIGHT_SHADOW_LINKED = 4,  // see TLX_LIGHT_SHADOW_LINKED
    LIGHT_HIDE_DIFFUSE = 1 << 24,  // see TLX_LIGHT_HIDE_*
    LIGHT_HIDE_GLOSSY = 1 << 25,
    LIGHT_HIDE_TRANSMISSION = 1 << 26,
    LIGHT_HIDE_SCATTER = 1 << 27,
};

// Ported Cycles sampling methods that the environment variable TLX_PORTS_OFF (a bit mask)
// switches off, for timing them (T-78); Mirage's own method is used instead.
enum PortFlags : unsigned int {
    PORT_SOLID_ANGLE = 1,   // triangle lights by solid angle: area sampling only
    PORT_ROULETTE = 2,      // Cycles' Russian roulette: Mirage's own after depth 3
    PORT_VISIBILITY = 4,    // light objects' ray visibility: ignored
    PORT_SPREAD = 8,        // spread clamp: the whole rectangle sampled
    PORT_LAST_VERTEX = 16,  // light pdfs from the ray's origin, not the path's last vertex
    PORT_THRESHOLD = 32,    // light threshold off
    PORT_SELECTION = 64,    // Cycles' light distribution: Mirage's local selection
    // Per-vertex work 11-01 did not do, for timing (T-59):
    PORT_TERMINATOR = 128,      // shadow terminator offset of shadow-ray origins
    PORT_BUMP_SHADOWING = 256,  // bump shadowing term of bumped diffuse lobes
    PORT_VALID_NORMAL = 512,    // shading normal made valid for glossy lobes
    PORT_CLAMP = 1024,          // Clamp Direct / Indirect
};

enum MaterialFlags : int {
    MAT_CONSTANT_METAL_FRESNEL = 1,  // Glossy BSDF: reflectance = colour at every angle
    MAT_FULL_TRANSMISSION_TINT = 2,  // Glass BSDF: refraction tinted by the colour, not its square root
};

struct MeshRecord {
    const float3* vertices;           // object space
    const uint3* indices;
    const float3* cornerNormals;      // 3 per triangle, object space
    const float2* cornerUVs;          // 3 per triangle, may be null
    const float4* cornerColors;       // 3 per triangle, may be null (Color Attribute)
    const unsigned int* triMaterials; // global material id per triangle, may be null
    const float3* cornerRest;         // 3 per triangle, may be null (painted strokes' rest position)
    const float3* cornerRestNormals;  // 3 per triangle, may be null (undisplaced normals, true displacement)
    const float4* curveInfo;          // curves: per point intercept, curve length, curve random, 0
    unsigned int flags;               // MESH_ROUND
};

// MeshRecord::flags. ROUND: triangles that stand for a round surface (hair tubes, point
// spheres): the interpolated normal is the geometric normal too, as Cycles' curves and
// points have one normal.
// CURVES: Catmull-Rom hair; primitives are curve segments, and triMaterials holds one
// material per segment. Round (OptiX curves) or, with RIBBON, flat strips facing the ray
// (Cycles' rounded ribbons) of (flags >> MESH_RIBBON_SHIFT) quads per segment;
// vertices then holds x, y, z, radius per point and indices each segment's first point.
enum { MESH_ROUND = 1, MESH_CURVES = 2, MESH_RIBBON = 4, MESH_RIBBON_SHIFT = 8 };

enum { SSS_RANDOM_WALK = 0, SSS_RANDOM_WALK_SKIN = 1, SSS_BURLEY = 2 };  // Material::subsurfaceMethod
enum { NORMAL_TANGENT = 0, NORMAL_OBJECT = 1, NORMAL_WORLD = 2, NORMAL_DIRECT = 3 };  // DIRECT: normalReg holds the world normal  // Material::normalSpace

// Principled-style parameters. A texture index of -1 means "use the constant".
struct Material {
    float3 baseColor;
    int baseColorTex;
    float3 specularTint;
    int roughnessTex;
    float3 emissionColor;
    int emissionTex;
    float roughness;
    float metallic;
    float ior;
    float specularIorLevel;
    float transmission;
    float emissionStrength;
    int metallicTex;
    int flags;
    int normalTex;         // normal map, -1 = none
    int normalSpace;       // NORMAL_TANGENT / OBJECT / WORLD
    float normalStrength;
    int bumpTex;           // bump height (luminance), -1 = none
    float bumpStrength;
    float bumpDistance;    // negative = inverted
    float2 bumpStep;       // UV step for the height gradient, a quarter texel

    // Closures and node programs. A material is numClosures entries: the first, then
    // extraClosures onwards. The first holds the program, which runs once per shading point and fills registers
    // that the *Reg fields read (-1 = use the constant or texture field instead).
    int closure;           // CLOSURE_*
    int numClosures;       // first entry only: closures in this material
    int extraClosures;     // first entry only: index of closures 2..n (consecutive)
    float weight;          // closure weight, times register weightReg if bound
    int weightReg;
    int program;           // first entry only: first NodeOp, -1 = none
    int programLength;
    int materialFlags;     // first entry only: MATERIAL_*
    int baseColorReg;
    int roughnessReg;
    int metallicReg;
    int transmissionReg;
    int emissionColorReg;
    int emissionStrengthReg;
    int normalReg;         // normal map colour
    int bumpReg;           // bump height
    int specularReg;       // specular IOR level
    float emissionWeight;  // first entry: luminance of the constant emission, for light picking
    float coatWeight, coatRoughness, coatIor;
    float3 coatTint;
    float sheenWeight, sheenRoughness;
    float3 sheenTint;
    float anisotropic, anisotropicRotation;
    int coatWeightReg, coatRoughnessReg, coatTintReg, sheenWeightReg, sheenTintReg, anisotropicReg;
    int coatNormalReg;     // world normal of the coat; -1 = the shading normal
    int tangentReg;        // world tangent; -1 = radial around the object's Z axis
    int displaceReg;       // first closure: the displaced normal replacing the shading normal; -1 = none
    float cauchyB;         // dispersion: n(lambda) = ior + cauchyB (1 / lambda^2 - 1 / lambda_d^2), nm^2; 0 = none
    int displaceVectorReg; // first closure: the Displacement output's world offset (true displacement); -1 = none
    float subsurfaceWeight;
    float3 subsurfaceRadius;
    float subsurfaceAnisotropy, subsurfaceIor;
    int subsurfaceMethod, subsurfaceWeightReg;
    int subsurfaceScaleReg, anisotropicRotationReg;
    int volume;            // first entry: index into LaunchParams::volumes, -1 = none
};

// A homogeneous medium (TlxVolume).
struct Volume {
    float3 sigmaS;
    float g;
    float3 sigmaA;
    float3 emission;
    int closures;     // heterogeneous: first volume closure in materials, -1 = homogeneous
    int numClosures;
    int noExtinction; // heterogeneous, emission only and proven at most 1/3: the majorant is its floor
    float majorant;   // heterogeneous: extinction bound, 0 = estimate per ray
    int sampling;     // VOLUME_SAMPLE_*, see TLX_VOLUME_SAMPLE_*
};

enum { VOLUME_SAMPLE_MIS = 0, VOLUME_SAMPLE_DISTANCE = 1, VOLUME_SAMPLE_EQUIANGULAR = 2 };

enum {
    CLOSURE_VOLUME_SCATTER = 5,     // volume closures (Volume::closures): colour times weight
    CLOSURE_VOLUME_ABSORPTION = 6,
};

enum {
    CLOSURE_PRINCIPLED = 0,  // also Diffuse, Glossy, Glass as Principled settings
    CLOSURE_TRANSLUCENT = 1, // baseColor
    CLOSURE_TRANSPARENT = 2, // baseColor tints what is behind
    CLOSURE_EMISSION = 3,    // emissionColor * emissionStrength only
    CLOSURE_HOLDOUT = 4,
};

enum {
    MATERIAL_TRANSPARENT = 1,  // has a transparent closure: shadow rays look closer
    MATERIAL_LIGHT_PATH = 2,   // its program reads the ray type
    MATERIAL_NO_NEE = 4,
    MATERIAL_VOLUME_BOUNDARY = 8,  // no surface: rays pass without a transparent bounce       // emissive, but not light-sampled: BSDF hits count it in full
};

// One node-program instruction: dst = f(registers a, b, c; i0; constants k).
// Registers hold float4; scalars live in x.
struct NodeOp {
    int op, dst, a, b;
    int c, i0, flags, pad;
    float4 k;
};

// Instance visibility mask bits, one per ray kind (Blender's object ray visibility).
enum { VISIBLE_CAMERA = 1, VISIBLE_SHADOW = 2, VISIBLE_DIFFUSE = 4, VISIBLE_GLOSSY = 8, VISIBLE_TRANSMISSION = 16 };

enum {
    NODE_REGISTERS = 32,
    NODE_RAY_CAMERA = 1, NODE_RAY_SHADOW = 2, NODE_RAY_DIFFUSE = 4, NODE_RAY_GLOSSY = 8,
    NODE_RAY_TRANSMISSION = 16, NODE_RAY_REFLECTION = 32, NODE_RAY_SINGULAR = 64,
};

enum NodeOpCode {
    OP_CONST = 0,     // k
    OP_UV,            // (u, v, 0, 1)
    OP_OBJECT,        // object-space position
    OP_GENERATED,     // object position in the instance's texture space (instanceInfo)
    OP_NORMAL,        // world shading normal
    OP_MATRIX,        // consts[i0..i0+2] rows times (a.xyz, flags ? 0 : 1)
    OP_TEXTURE,       // texture i0 at a.xy, rgba
    OP_MIX,           // blend mode i0 of a, b by c.x; flags: 1 clamp result, 2 clamp factor
    OP_MIX_FLOAT,     // lerp(a, b, c) per component (float and vector Mix)
    OP_SEPARATE,      // a.component i0 (0-3) splatted; flags 1: from HSV
    OP_COMBINE,       // (a.x, b.x, c.x, 1); flags 1: from HSV
    OP_GRAY,          // luminance(a) splatted; flags 1: average (vector to float)
    OP_SPLAT,         // a.x splatted
    OP_HSV,           // colour a shifted by hue/sat/val in k.xyz, fac k.w (flags: b.xyz and c.x)
    OP_RAMP,          // consts[i0 .. i0+255] at a.x; flags 1: constant interpolation
    OP_CURVES,        // per channel LUTs consts[i0..i0+255] at a, mixed by fac c.x
    OP_MATH,          // operation i0 of a.x, b.x, c.x; flags 1 clamp
    OP_VMATH,         // vector operation i0 of a, b, c (k.x = scale)
    OP_INVERT,        // lerp(a, 1 - a, c.x)
    OP_MAP_RANGE,     // a.x from (k.x, k.y) to (k.z, k.w); flags 1 clamp, i0 interpolation
    OP_LIGHT_PATH,    // ray type bits & i0 ? 1 : 0; i0 0 ray depth, -1 transparent depth, -2 ray length
    OP_BRIGHT_CONTRAST, // a with bright k.x, contrast k.y
    OP_GAMMA,         // a ^ b.x
    OP_CLAMP,         // clamp(a.x, b.x, c.x); flags 1: range mode
    OP_NOISE,         // Noise Texture 3D fBm of a * k.x; k.yzw detail, roughness, lacunarity; consts[i0].x
                      // distortion; flags 1 normalize, 2 colour output
    OP_GRADIENT,      // Gradient Texture of vector a, kind i0
    OP_FRESNEL,       // dielectric Fresnel, IOR a.x, normal b (or the shading normal if b < 0)
    OP_OBJECT_INFO,   // i0: 0 location, 1 colour, 2 alpha, 3 random, 4 pass index, 5 Object attribute
    OP_CAMERA,        // i0: 0 view vector (camera space), 1 view Z depth, 2 view distance, 3 camera-space
                      // position (Texture Coordinate Camera)
    OP_ATTRIBUTE,     // the mesh's colour attribute (white without one)
    OP_GEOMETRY,      // i0: 0 position, 1 normal, 2 true normal, 3 incoming, 4 backfacing, 5 reflection
    OP_LAYER_WEIGHT,  // blend a.x, normal b (or the shading normal if b < 0); i0 0 Fresnel, 1 Facing
    OP_WHITE_NOISE,   // White Noise of vector a and w b.x (k.x if b < 0) in i0 dimensions; flags 1 colour
    OP_CHECKER,       // Checker Texture of a * k.x: 1 on colour 1's cells, else 0
    OP_BRICK,         // Brick Texture of a: (tint, mortar); k scale, mortar size, smooth, bias; consts[i0]
                      // width, row height, offset, squash; flags offset frequency | squash frequency << 8
    OP_MAGIC,         // Magic Texture colour of a; k scale, distortion; i0 depth
    OP_WAVE,          // Wave Texture of a; k scale, distortion, detail, detail scale; consts[i0] detail
                      // roughness, phase; flags rings | direction << 1 | profile << 3
    OP_ENV_UV,        // texture coordinates of direction a: i0 0 equirectangular, 1 mirror ball
    OP_BUMP_OFFSET,   // the following ops see the shading point moved along bump axis i0 (0 = back)
    OP_BUMP,          // Bump node: a = heights (centre, axis 1, axis 2), base normal b if flags & 1,
                      // k = (strength, distance); flags & 2: normal of the displacement vectors a, b, c
    OP_NORMAL_MAP,    // Normal Map node: colour a, strength b, space i0 (NORMAL_TANGENT / OBJECT / WORLD)
    OP_DISPLACE,      // Displacement node: (height a - midlevel b) * scale c along the normal; flags & 1 object space
    OP_AO,            // Ambient Occlusion node: colour a, distance b, normal c if flags & 4, samples i0;
                      // flags & 1 inside, & 8 the AO output (else Color), & 16 only local
    OP_VORONOI,       // Voronoi Texture of a; k scale, detail, roughness, lacunarity; consts[i0]
                      // smoothness, exponent, randomness; flags feature | metric << 3 | 2D << 5 |
                      // normalize << 6 | output << 7 (distance, colour, position, radius)
    OP_TEXTURE3D,     // 3D texture i0 (tlx_add_texture3d) at a.xyz in [0, 1]^3, rgba; zero outside;
                      // flags 1: one channel, splatted; flags 2: one-tap stochastic trilinear
                      // (Cycles' volume attributes), k.xyz = the texture's width, height, depth
    OP_DECAL,         // Dekal decals composited onto a: channel i0 (0 colour, 1 roughness, 2 normal,
                      // 3 height with midlevel k.y); flags 1: displacement decals act as bump
    OP_HAIR_INFO,     // Curves Info output i0: 0 Is Strand, 1 Intercept, 2 Length, 3 Thickness,
                      // 4 Tangent Normal, 5 Random (zero off curves, as Cycles)
    OP_BLACKBODY,     // blackbody colour of temperature a.x (Kelvin); i0 0: the Blackbody node
                      // (clamped at 0); i0 1: Principled Volume emission, colour times
                      // sigma / pi * mix(1, T^4, intensity) with intensity b.x (k.y unlinked)
};

// Dekal decals (tlx_set_decals): DECAL_FLOAT4S float4 per decal, layout in mirage.h.
enum { DECAL_FLOAT4S = 12 };
enum {
    DECAL_MAP_COLOR = 1, DECAL_MAP_MASK = 2, DECAL_MAP_ROUGH = 4, DECAL_MAP_NORMAL = 8, DECAL_MAP_BUMP = 16,
    DECAL_MAP_DISP = 32, DECAL_CH_COLOR = 64, DECAL_CH_ROUGH = 128, DECAL_CH_NORMAL = 256, DECAL_CH_HEIGHT = 512,
    DECAL_SAMPLE_COLOR = 1024
};

// Emission is already radiometric: point/spot intensity (W/sr), sun irradiance
// (W/m^2), area radiance (W/m^2/sr).
struct Light {
    float3 position;   // point/spot/area centre
    int type;
    float3 direction;  // spot/area: emission axis; sun: direction towards the sun
    float radius;      // point/spot: sphere radius; sun: angular radius (rad)
    float3 axisU;      // area: full extent along local X
    float spotCosHalf;
    float3 axisV;      // area: full extent along local Y
    float spotSmooth;
    float3 emission;
    float area;
    int flags;
    float spreadTan;   // area: tan(spread / 2); 0 = no spread limit
    float spreadNorm;  // area: tan(a) / (tan(a) - a), keeping the power as Spread narrows
};

// One emissive triangle in world space, for next-event estimation.
struct TriangleLight {
    float3 p0, p1, p2;
    float2 uv0, uv1, uv2;
    unsigned int material;
    float area;
    unsigned int instance;  // its instance (object-space emission), ~0u = unknown
};

// Precomputed microfacet albedo tables (see __raygen__tables).
constexpr int TABLE_GGX_N = 32;     // E(roughness, mu), F = 1
constexpr int TABLE_3D_N = 16;      // E(roughness, mu, eta)
constexpr int TABLE_GGX_E = 0;
constexpr int TABLE_GGX_EAVG = TABLE_GGX_E + TABLE_GGX_N * TABLE_GGX_N;
constexpr int TABLE_SPEC = TABLE_GGX_EAVG + TABLE_GGX_N;  // dielectric reflection, eta in [1, 3]
constexpr int TABLE_GLASS_IN = TABLE_SPEC + TABLE_3D_N * TABLE_3D_N * TABLE_3D_N;   // eta in [1, 3]
constexpr int TABLE_GLASS_OUT = TABLE_GLASS_IN + TABLE_3D_N * TABLE_3D_N * TABLE_3D_N;  // eta in [1/3, 1]
constexpr int TABLE_SIZE = TABLE_GLASS_OUT + TABLE_3D_N * TABLE_3D_N * TABLE_3D_N;

enum AuxPass : unsigned int {
    AUX_CHECK = 0,    // adaptive sampling: per-pixel convergence test into convergedTmp
    AUX_DILATE = 1,   // converged = own and all 8 neighbours converged; counts active pixels
    AUX_RESOLVE = 2,  // per-pixel averages into the out* buffers
    AUX_CACHE = 3,    // radiance cache: fold this frame's samples into each cell's value
    AUX_HISTORY = 4,  // real-time: reprojected running average of outColor over frames
    AUX_OUTLINE = 5,  // NPR: lines where object, depth or surface angle changes, over outColor
    AUX_FADE = 6,     // still view: blend the denoised image toward the running average (fadeOut)
    AUX_LENS_BAKE = 7,    // OSL camera: chief ray per film vertex into lensDir / lensOrigin
    AUX_LENS_INVERT = 8,  // OSL camera: scatter film positions into the direction map lensInverse
    AUX_HALVE = 9,    // full size -> Upscale 2x: prev* buffers (2 x size) down 2 x 2 into history, gbuffer, gnormal
    AUX_WORLD_BAKE = 10,  // a world node program per equirectangular texel into bakeOut
    AUX_BRUSH = 11,   // NPR: silhouettes erode and spill along noise, nprSrc -> outColor
    AUX_LENS_BAKE_FULL = 12,  // OSL camera: baked lens mode tables (lensBDir, lensBOrg, lensBPupil)
    AUX_LENS_BAKE_SHAPE = 13,  // OSL camera: baked lens mode aperture (lensBShape), after AUX_LENS_BAKE_FULL
    AUX_POINT_SHADE = 14,  // point splats (T-95): light per group of kPointGroup sorted points into ptsShade
};

// Baked lens mode's aperture: a coarse film grid, the pupil's reach by angle at each vertex.
constexpr int kLensShapeRes = 32, kLensShapeAngles = 64;

// LaunchParams::textureFlags bits.
enum : unsigned char {
    TEXTURE_SRGB = 1,        // values are sRGB-encoded: decode after filtering
    TEXTURE_ASSOCIATED = 2,  // colour premultiplied by alpha: divide after filtering
};

// ReSTIR DI reservoir, in primary sample space: the chosen sample is a light index and
// the two random numbers that place a point on it, so any pixel can replay it.
struct Reservoir {
    int light;    // -1 = empty
    float u1, u2;
    float wSum;   // sum of resampling weights
    float M;      // candidates seen
    float W;      // unbiased contribution weight of the chosen sample
    float pad0, pad1;
};

// Radiance cache: open-addressing hash grid of world-space cells.
constexpr unsigned int CACHE_SIZE = 1u << 20;  // entries
constexpr unsigned int CACHE_PROBES = 8;       // linear probing distance
constexpr float CACHE_MAX_SAMPLES = 32.0f;     // history length of a cell's running average
constexpr float CACHE_MIN_SAMPLES = 4.0f;      // a cell answers lookups from this many samples on

// Hashed 3D grid of point values (pointgrid.h). mask 0: no grid.
struct PointGrid {
    unsigned long long* keys;
    unsigned long long* sums;
    unsigned int* counts;
    int* overflow;
    unsigned int mask;
    float invH;  // 1 / cell size
    float3 lo;   // cell (0, 0, 0) starts here
};

struct LaunchParams {
    // Per-pixel sums over the samples each pixel took (width * height each).
    float4* accum;        // radiance, alpha
    float4* accumHalf;    // radiance and alpha of one half of the samples (see __raygen__path)
    float4* accumAlbedo;  // denoising albedo, w = depth along the camera axis
    float4* accumNormal;  // denoising normal (world space, first non-specular hit)
    float4* accumPassNormal;  // Normal pass: shading normal of the first hit
    unsigned int* pixelSamples;
    unsigned char* converged;     // adaptive: 1 = pixel takes no more samples
    unsigned char* convergedTmp;
    unsigned int* activeCount;    // AUX_DILATE: pixels still sampling
    unsigned int* activeList;     // AUX_DILATE: their indices; raygen walks it when useActiveList
    int useActiveList;            // 1-D launch over activeList instead of the full image
    int adaptive;                 // honour converged flags
    float adaptiveThreshold;
    unsigned int auxPass;         // __raygen__aux mode
    float4* outColor;             // AUX_RESOLVE outputs
    float4* outAlbedo;
    float4* outNormal;
    float4* outPassNormal;        // w = samples taken by the pixel

    unsigned int width;
    unsigned int height;
    unsigned int sampleIndex;       // first sample of this launch
    unsigned int samplesPerLaunch;  // each thread takes samples sampleIndex .. + samplesPerLaunch - 1
    unsigned int seed;

    float3 camOrigin;
    float3 camLowerLeft;
    float3 camRight;
    float3 camUp;
    float3 camForward;
    int camOrtho;                   // 0 perspective, 1 orthographic, 2 OSL camera shader
    float2 oslSensorSize;           // OSL camera: cam:sensor_size (mm)
    float oslApertureSize;          // cam:aperture_size
    float camLensRadius;            // perspective depth of field: lens radius, 0 = pinhole
    float camFocalDistance;
    float camBlades, camBladeRotation, camInvRatio;
    int camMotion;                  // camera motion blur: the pose at shutter close below
    float3 camOrigin1, camLowerLeft1, camRight1, camUp1, camForward1;
    float oslApertureRatio;         // cam:aperture_aspect_ratio
    float oslFocalDistance;         // cam:focal_distance
    float4 oslRaster;               // sensor position = xy + zw * image position
    int oslTextures[8];             // OSL camera texture() slot -> texture id, -1 = none

    float3 worldColor;              // used when there is no environment map
    unsigned int maxBounces;
    unsigned int maxDiffuse, maxGlossy, maxTransmission;  // per bounce type
    unsigned int maxTransparent;    // transparent surfaces a ray passes
    unsigned int maxVolume;         // volume scattering bounces
    float clampDirect, clampIndirect;  // largest sum of RGB per light contribution; 0 = off
    float filterGlossy;             // Cycles' Filter Glossy; 0 = off
    int causticsReflective, causticsRefractive;
    float lightThreshold;           // light sample roulette below this; 0 = off
    int russianRoulette;            // Cycles' path termination (integrator settings)
    unsigned int minBounces, minTransparent;  // no roulette up to these bounces
    int transparentBackground;
    int lightPathFullWeight;        // TlxSettings::light_path_full_weight

    // Equirectangular environment map (Blender's Environment Texture convention).
    cudaTextureObject_t envTexture; // 0 = none
    cudaTextureObject_t envCameraTexture;  // what camera rays see instead (world Light Path); 0 = none
    unsigned int envWidth;
    unsigned int envHeight;
    float3 envScale;                // Background strength (and colour)
    float3 envRotX, envRotY, envRotZ;  // rows of the world -> texture rotation
    const float* envMarginalCdf;    // envHeight, over rows bottom to top
    const float* envMarginalPdf;    // probability of each row
    const float* envConditionalCdf; // envWidth per row
    const float* envConditionalPdf; // probability of each pixel within its row
    int envLightIndex;              // index among the analytic lights, -1 if none

    OptixTraversableHandle handle;  // 0 = empty scene
    const MeshRecord* meshes;       // indexed by instance id
    const Material* materials;
    unsigned int numMaterials;      // >= 1
    const Volume* volumes;          // Material::volume indexes these
    unsigned int numVolumes;
    const NodeOp* nodeOps;          // node programs of all materials
    const float4* nodeConsts;       // their matrices and lookup tables
    int anyTransparent;             // some material has MATERIAL_TRANSPARENT
    // Some material uses the lobe (Renderer::setMaterials); 0 lets the pipeline compile
    // it out (Renderer::specialize).
    int anySubsurface, anyDispersion, anyCoat, anySheen, anyAnisotropic;
    int anyAo;                      // some node program has Ambient Occlusion
    int anyCoatNormal;              // some coat has its own normal (Coat Normal)
    int anyHeterogeneous;           // some volume has Volume::closures
    const cudaTextureObject_t* textures;
    const unsigned char* textureFlags;  // TEXTURE_* bits per texture
    // AUX_WORLD_BAKE: program bakeProgram (bakeLength ops), result in register bakeReg,
    // run with ray flags bakeFlags for each texel of a bakeWidth-wide equirectangular map.
    int bakeProgram, bakeLength, bakeReg;
    unsigned int bakeFlags, bakeWidth, bakeHeight;
    float4* bakeOut;
    float* rayTimes;                   // object motion blur: shutter time of each pixel's current sample
    unsigned int numRayTimes;
    const float4* instanceInfo;        // per instance, 5 each: (location, random), colour, (pass index, ...),
                                       // Generated low corner, Generated 1 / size
    unsigned int numInstanceInfo;      // instances described in instanceInfo
    const unsigned int* shadowSets;    // shadow linking: blocker mask per instance (tlx_set_shadow_sets)
    unsigned int numShadowSets;
    const unsigned int* emitterLinks;  // emissive meshes, per instance: receiver set + 1, blocker set + 1 << 16
    unsigned int numEmitterLinks;
    const float4* textureTiles;        // UDIM atlases: (cols, rows, border u, border v); cols 0 = plain

    // Light selection runs over analytic lights first, then emissive triangles.
    const Light* lights;
    unsigned int numLights;
    const TriangleLight* triangleLights;
    unsigned int numTriangleLights;
    const float* lightCdf;          // numLights + numTriangleLights entries, last = 1
    const float* lightPickPdf;      // same length
    float lightWeightTotal;         // for emissive triangles hit by BSDF rays
    int lightDistribution;          // Cycles' light distribution (TlxSettings::light_selection 1)
    unsigned int portsOff;          // PORT_* bits: ported Cycles methods switched off (TLX_PORTS_OFF)
    float triangleAreaPdf;          // then: an emissive triangle's pick pdf per unit area

    float* tables;                  // TABLE_SIZE floats

    // True displacement (__raygen__displace): dispCount vertices of 8 floats in, 3 out.
    const float* dispIn;
    float* dispOut;
    unsigned int dispCount, dispMaterial;
    float4 dispMatrix[3];           // object to world, rows
    float4 dispTexSpace[2];         // Generated texture space: low corner, 1 / size

    // Real-time mode (Renderer::renderFrame): one sample per pixel and frame.
    int realtime;
    unsigned int frame;             // frame counter, decorrelates random numbers
    int restir;                     // ReSTIR DI at the first vertex
    unsigned int restirCandidates;  // light samples per pixel and frame
    unsigned int restirSpatial;     // neighbours merged in the spatial pass
    int restirTemporal;             // merge the previous frame's reservoir
    int restirVisibility;           // shadow-test the chosen sample before sharing it
    Reservoir* reservoirs;          // __raygen__restir: initial + temporal
    Reservoir* outReservoirs;       // after spatial reuse; next frame's history
    const Reservoir* prevReservoirs;
    float4* gbuffer;                // first hit: position, w = distance (-1 miss, -2 mirror-like)
    float4* gnormal;                // first hit: shading normal
    const float4* prevGbuffer;
    const float4* prevGnormal;
    float2* flow;                   // pixel motion, previous frame -> this frame
    float4* history;                // AUX_HISTORY: running average, w = frames behind it
    const float4* prevHistory;
    const float4* frameColor;       // AUX_HISTORY: this frame's colour before the pass overwrites outColor
    unsigned int historyFrames;     // cap of the running average's length
    int historyStill;               // 1: camera and scene unchanged since the last frame
    float historyWeight;            // still: samples this frame adds to the average
    float4* fadeOut;                // AUX_FADE: the denoiser's output, same size as history
    float fadeStart, fadeHalf;      // AUX_FADE: average length (samples) where the fade starts, and
                                    // the length past fadeStart where it is half done
    int prevValid;                  // previous frame's buffers and camera are usable
    float3 prevCamOrigin, prevCamLowerLeft, prevCamRight, prevCamUp, prevCamForward;
    int prevCamOrtho;
    // OSL camera reprojection (milestone 9). The lens in camera space: chief ray direction
    // (w = 1 where the shader makes a ray) and origin per vertex of a lensRes^2 film grid,
    // and lensInverse, an octahedral map of directions (lensInvRes^2) to film positions,
    // NaN where none lands. lensValid: the previous camera is an OSL camera with this lens.
    float4* lensDir;
    float4* lensOrigin;
    float2* lensInverse;
    int lensRes, lensInvRes;
    // Baked lens mode (9.1): per film vertex, per channel c, chief ray direction (w: valid)
    // at lensBDir[c * n], its origin (w: vignetting) at lensBOrg[c * n], pupil radius and
    // vergence (1 / focus distance along the chief ray) at lensBPupil; n = lensRes^2.
    // The pupil's reach around the chief ray at lensBShape: kLensShapeAngles radii per vertex
    // of kLensShapeRes^2, then their mean square.
    int clipCount;                  // section planes, see TlxSettings::clip_planes
    float4 clipPlanes[4];
    int clipBoxCount;               // section boxes, see TlxSettings::clip_boxes
    unsigned int clipBoxCut;
    float4 clipBoxes[12];           // 3 rows of the world-to-box matrix per box
    int lensBaked;                  // 1 per-channel rays (RS), 2 green ray with RGB vignetting (RT)
    float4* lensBDir;
    float4* lensBOrg;
    float2* lensBPupil;
    float* lensBShape;
    int lensValid;
    int backgroundHistory;          // AUX_HISTORY: background keeps (clamped) history while moving

    int cache;                      // radiance cache on
    int warmOnly;                   // still view: ReSTIR and the cache keep learning, unused
    unsigned long long* cacheKeys;  // CACHE_SIZE, 0 = free
    float4* cacheAccum;             // this frame: radiance sum, w = count
    float4* cacheValue;             // running average, w = samples behind it
    float cacheCellScale;           // cell size = 2^floor(log2(distance to camera * scale))

    // NPR (Mirage NPR): toon shading at the first hit, outlines after the resolve.
    int npr;
    unsigned int nprBands;
    int nprShadows;
    float nprSpecular;
    float nprLineWidth;
    float3 nprLineColor;
    float nprCosCrease;             // cos of the crease angle
    float nprDepthThreshold;
    float nprFill;
    float3 envSH[9];                // environment radiance in real spherical harmonics, texture space
    float envIrradianceMax;         // brightest luminance of the SH irradiance, before envScale
    unsigned int* nprId;            // instance seen by the pixel's last camera ray; ~0 = none
    int nprUseBands, nprStrokes;    // NPR switches: toon bands, painted strokes
    float strokeInvSize, strokeStretch, strokeStrength, strokeHue, strokeValue;
    int strokeAnchor;               // 0 world, 1 object (keys carry the instance)
    int strokeShape;                // 0 mNPR's 3D directions, 1 directions in the surface's plane
    const float4* decals;           // Dekal decals, DECAL_FLOAT4S each, in compositing order
    unsigned int numDecals;
    const unsigned int* decalLayers;  // receiver layer bits per instance (numDecalLayers)
    unsigned int numDecalLayers;
    const int4* strokeKeys;         // stroke cell table (Renderer::setStrokeTable), strokeMask + 1 slots
    const float4* strokeNormals;
    unsigned int strokeMask;
    float nprErode, nprSpill, nprBrushNoise;  // silhouette break-up, in pixels
    const float4* nprSrc;           // outColor before AUX_BRUSH
    // Point splats (T-95). depthMin: nearest first-hit depth along camForward over a final
    // render's samples, as float bits (null = not kept). The rest feeds AUX_POINT_SHADE, one
    // chunk per launch: 8 B points (16-bit x, y, z in the chunk's box, 16-bit radius code),
    // one thread per group of kPointGroup points, light into ptsShade[ptsGroupBase + group].
    unsigned int* depthMin;
    const uint2* ptsData;
    unsigned int ptsCount;          // points in this chunk
    unsigned int ptsGroupBase;      // first group of the chunk
    unsigned int ptsIndexBase;      // first point of the chunk, in the sorted set
    float3 ptsMin, ptsScale;        // position = ptsMin + q * ptsScale
    float ptsG;                     // 0: Lambert sphere phase; else Henyey-Greenstein g
    float3 ptsAlbedo;
    unsigned int ptsAoRays;         // AO rays per point
    float ptsAoDistance;            // AO ray length; 0 = no AO (ambient unoccluded)
    float4* ptsShade;               // rgb: radiance toward the camera; w: AO (share unoccluded)
    float4* ptsUnshadowed;          // rgb: the same light without shadows (per group)
    PointGrid ptsVis;               // per point light visibility (mask 0 = off), see pointgrid.h
};

constexpr unsigned int kPointGroup = 64;  // sorted points that share one light estimate

}  // namespace tlx
