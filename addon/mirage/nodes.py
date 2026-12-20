"""Shader node trees to Mirage closures and node programs.

A material becomes a list of closures (core.Material entries) whose parameters are
constants or registers of a small per-material program (core.NodeOp), run once per
shading point by the kernel. Node groups, reroutes and muted nodes are looked through.
Opcodes and the order of the operation lists match NodeOpCode and the switches in
core/kernels/device.cu.
"""

import functools
import math
import sys
import types

import bpy
from mathutils import Euler, Matrix, Vector

from . import core, decals

(OP_CONST, OP_UV, OP_OBJECT, OP_GENERATED, OP_NORMAL, OP_MATRIX, OP_TEXTURE, OP_MIX, OP_MIX_FLOAT,
 OP_SEPARATE, OP_COMBINE, OP_GRAY, OP_SPLAT, OP_HSV, OP_RAMP, OP_CURVES, OP_MATH, OP_VMATH, OP_INVERT,
 OP_MAP_RANGE, OP_LIGHT_PATH, OP_BRIGHT_CONTRAST, OP_GAMMA, OP_CLAMP, OP_NOISE, OP_GRADIENT, OP_FRESNEL,
 OP_OBJECT_INFO, OP_CAMERA, OP_ATTRIBUTE, OP_GEOMETRY, OP_LAYER_WEIGHT, OP_WHITE_NOISE, OP_CHECKER,
 OP_BRICK, OP_MAGIC, OP_WAVE, OP_ENV_UV, OP_BUMP_OFFSET, OP_BUMP, OP_NORMAL_MAP, OP_DISPLACE, OP_AO,
 OP_VORONOI, OP_TEXTURE3D, OP_DECAL, OP_HAIR_INFO, OP_BLACKBODY) = range(48)

BLEND_MODES = ["MIX", "DARKEN", "MULTIPLY", "BURN", "LIGHTEN", "SCREEN", "DODGE", "ADD", "OVERLAY",
               "SOFT_LIGHT", "LINEAR_LIGHT", "DIFFERENCE", "EXCLUSION", "SUBTRACT", "DIVIDE", "HUE",
               "SATURATION", "VALUE", "COLOR"]
MATH_OPS = ["ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "POWER", "LOGARITHM", "SQRT",
            "INVERSE_SQRT", "ABSOLUTE", "EXPONENT", "MINIMUM", "MAXIMUM", "LESS_THAN", "GREATER_THAN",
            "SIGN", "COMPARE", "SMOOTH_MIN", "SMOOTH_MAX", "ROUND", "FLOOR", "CEIL", "TRUNC", "FRACT",
            "MODULO", "FLOORED_MODULO", "WRAP", "SNAP", "PINGPONG", "SINE", "COSINE", "TANGENT", "ARCSINE",
            "ARCCOSINE", "ARCTANGENT", "ARCTAN2", "SINH", "COSH", "TANH", "RADIANS", "DEGREES"]
VECTOR_OPS = ["ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "CROSS_PRODUCT", "DOT_PRODUCT",
              "DISTANCE", "LENGTH", "SCALE", "NORMALIZE", "ABSOLUTE", "MINIMUM", "MAXIMUM", "FLOOR", "CEIL",
              "FRACTION", "SINE", "COSINE"]
VECTOR_SCALAR_OPS = {"DOT_PRODUCT", "DISTANCE", "LENGTH"}
LIGHT_PATH = {"Is Camera Ray": 1, "Is Shadow Ray": 2, "Is Diffuse Ray": 4, "Is Glossy Ray": 8,
              "Is Transmission Ray": 16, "Is Reflection Ray": 32, "Is Singular Ray": 64,
              "Ray Depth": 0, "Transparent Depth": -1, "Ray Length": -2}
GRADIENT_TYPES = ["LINEAR", "QUADRATIC", "EASING", "DIAGONAL", "RADIAL", "QUADRATIC_SPHERE", "SPHERICAL"]
VORONOI_FEATURES = ["F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE", "N_SPHERE_RADIUS"]
VORONOI_METRICS = ["EUCLIDEAN", "MANHATTAN", "CHEBYCHEV", "MINKOWSKI"]
VORONOI_OUTPUTS = {"Distance": 0, "Color": 1, "Position": 2, "Radius": 3}
WAVE_DIRECTIONS = {"X": 0, "Y": 1, "Z": 2, "DIAGONAL": 3, "SPHERICAL": 3}
WAVE_PROFILES = ["SIN", "SAW", "TRI"]
GEOMETRY = {"Position": 0, "Normal": 1, "True Normal": 2, "Incoming": 3, "Backfacing": 4}
OBJECT_INFO = {"Location": 0, "Color": 1, "Alpha": 2, "Random": 3, "Object Index": 4}
CAMERA_DATA = {"View Vector": 0, "View Z Depth": 1, "View Distance": 2}
NODE_REGISTERS = 32
LUT_SIZE = 256
MAGENTA = (1.0, 0.0, 1.0)


# --- Graph traversal ----------------------------------------------------------------

_LINKS_TO = {}  # tree pointer -> {input socket pointer: links}, during one compile only
_SCOPE = [False]  # inside a compile: _LINKS_TO and _CONST_MEMO are in use


def _compile_scope(fn):
    """Runs a compile with the link index and constant memo (both valid only while the
    trees cannot change) and room for deep graphs: Dekal chains hundreds of nodes and
    the compiler recurses per node, so Python's recursion limit is raised to at least
    10000 (and left there)."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        if sys.getrecursionlimit() < 10000:
            sys.setrecursionlimit(10000)
        _LINKS_TO.clear()
        _CONST_MEMO.clear()
        _SCOPE[0] = True
        try:
            return fn(*args, **kwargs)
        finally:
            _SCOPE[0] = False
            _LINKS_TO.clear()
            _CONST_MEMO.clear()
    return run


def _links(sock):
    if not sock.is_linked:
        return []
    if sock.is_output or not _SCOPE[0]:
        links = sock.links
    else:
        # NodeSocket.links scans the whole tree per call; Dekal's trees made that most of
        # the compile time. Index each tree's links once, in Blender's order.
        tree = sock.id_data
        index = _LINKS_TO.get(tree.as_pointer())
        if index is None:
            index = _LINKS_TO[tree.as_pointer()] = {}
            for l in tree.links:
                index.setdefault(l.to_socket.as_pointer(), []).append(l)
            for ls in index.values():
                ls.sort(key=lambda link: link.multi_input_sort_id, reverse=True)
        links = index.get(sock.as_pointer(), ())
    return [l for l in links if not getattr(l, "is_muted", False) and getattr(l, "is_valid", True)]


def _group_output(tree):
    outs = [n for n in tree.nodes if n.type == "GROUP_OUTPUT"]
    for n in outs:
        if getattr(n, "is_active_output", False):
            return n
    return outs[0] if outs else None


def _by_identifier(sockets, identifier, index):
    for s in sockets:
        if s.identifier == identifier:
            return s
    return sockets[index] if index < len(sockets) else None


def follow(sock, ctx=()):
    """(node, output socket, ctx) feeding the input sock, looking through reroutes, groups
    and muted nodes; (None, socket, ctx) when nothing does, the socket then holding the
    value. ctx is the stack of group nodes entered."""
    while True:
        links = _links(sock)
        if not links:
            return None, sock, ctx
        link = links[0]
        node, out = link.from_node, link.from_socket
        if node.type == "REROUTE":
            sock = node.inputs[0]
            continue
        if node.mute:
            through = next((l for l in node.internal_links if l.to_socket == out), None)
            if through is None:
                return None, out, ctx
            sock = through.from_socket
            continue
        if node.type == "GROUP" and decals.NATIVE and decals.is_surface(node):
            return node, out, ctx  # Dekal's DCL_Surface: the native decal op (Program.n_group)
        if node.type == "GROUP":
            tree = node.node_tree
            gout = _group_output(tree) if tree else None
            inner = _by_identifier(gout.inputs, out.identifier, list(node.outputs).index(out)) if gout else None
            if inner is None:
                return None, out, ctx
            sock, ctx = inner, ctx + (node,)
            continue
        if node.type == "GROUP_INPUT":
            if not ctx:
                return None, out, ctx
            group, ctx = ctx[-1], ctx[:-1]
            outer = _by_identifier(group.inputs, out.identifier, list(node.outputs).index(out))
            if outer is None:
                return None, out, ctx
            sock = outer
            continue
        return node, out, ctx


def _default(sock):
    v = getattr(sock, "default_value", None)
    if v is None:
        return 0.0
    if hasattr(v, "__len__"):
        return tuple(float(x) for x in v)
    return float(v)


_CONST_MEMO = {}  # constant() results during one compile only (_compile_scope)


def constant(sock, ctx=(), depth=0):
    """The value of an input if it folds to a constant (unlinked, Value, RGB, Combine XYZ,
    Math of constants), else None. Folding stops 8 nodes deep (Dekal chains hundreds)."""
    node, out, ctx = follow(sock, ctx)
    if node is None:
        return _default(out)
    if not _SCOPE[0]:
        return _constant(node, out, ctx, depth)
    key = (node.as_pointer(), out.identifier, tuple(n.as_pointer() for n in ctx), depth)
    if key in _CONST_MEMO:
        return _CONST_MEMO[key]
    v = _CONST_MEMO[key] = _constant(node, out, ctx, depth)
    return v


def _constant(node, out, ctx, depth):
    if node.type == "VALUE":
        return float(out.default_value)
    if node.type == "RGB":
        return tuple(out.default_value)
    if depth > 8:
        return None
    if node.type == "COMBXYZ":
        parts = [constant(node.inputs[i], ctx, depth + 1) for i in range(3)]
        return None if any(p is None for p in parts) else tuple(parts)
    if node.type == "MATH":
        parts = [constant(node.inputs[i], ctx, depth + 1) for i in range(3)]
        if any(p is None or isinstance(p, tuple) for p in parts):
            return None
        a, b, c = parts
        simple = {"ADD": a + b, "SUBTRACT": a - b, "MULTIPLY": a * b, "DIVIDE": a / b if b else 0.0,
                  "RADIANS": math.radians(a), "DEGREES": math.degrees(a), "MULTIPLY_ADD": a * b + c,
                  "MINIMUM": min(a, b), "MAXIMUM": max(a, b)}
        v = simple.get(node.operation)
        if v is not None and node.use_clamp:
            v = min(max(v, 0.0), 1.0)
        return v
    if node.type == "SEPXYZ":
        v = constant(node.inputs[0], ctx, depth + 1)
        return float(v["XYZ".index(out.name)]) if isinstance(v, tuple) and out.name in ("X", "Y", "Z") else None
    if node.type == "VECT_MATH":
        return _vector_math_constant(node, out, ctx, depth + 1)
    return None


def _vector_math_constant(node, out, ctx, depth):
    """Vector Math of constants (Dekal's DCL_Core feeds Mapping through it), else None."""
    names = [i for i in node.inputs if i.enabled]
    vals = [constant(i, ctx, depth) for i in names]
    if any(v is None for v in vals):
        return None
    vec = [tuple(float(x) for x in v[:3]) for v in vals if isinstance(v, tuple)]
    num = [float(v) for v in vals if not isinstance(v, tuple)]
    a = vec[0] if vec else None
    b = vec[1] if len(vec) > 1 else None
    op = node.operation
    if op == "ADD" and b:
        r = tuple(x + y for x, y in zip(a, b))
    elif op == "SUBTRACT" and b:
        r = tuple(x - y for x, y in zip(a, b))
    elif op == "MULTIPLY" and b:
        r = tuple(x * y for x, y in zip(a, b))
    elif op == "SCALE" and a is not None and num:
        r = tuple(x * num[0] for x in a)
    elif op == "DOT_PRODUCT" and b:
        r = sum(x * y for x, y in zip(a, b))
    elif op == "LENGTH" and a is not None:
        r = math.sqrt(sum(x * x for x in a))
    else:
        return None
    if out.name == "Value":
        return float(r) if not isinstance(r, tuple) else None
    return r if isinstance(r, tuple) else None


# --- Values ---------------------------------------------------------------------------

class Value:
    """A compile-time constant (tuple of 4) or a register, with Blender's socket kind."""

    def __init__(self, kind, const=None, reg=-1):
        self.kind = kind  # "float", "color", "vector"
        self.const = const
        self.reg = reg

    @property
    def is_const(self):
        return self.reg < 0


def _quad(v):
    if isinstance(v, tuple):
        v = tuple(v) + (0.0, 0.0, 0.0, 1.0)[len(v):] if len(v) < 4 else tuple(v[:4])
        return v
    return (v, v, v, v)


def C(kind, v):
    return Value(kind, const=_quad(v))


class Program:
    """Builds one material's node program. Registers are allocated once and never reused."""

    def __init__(self, compiler, mat_name):
        self.c = compiler
        self.mat_name = mat_name
        self.mat = None  # the material, for material compiles (MaterialBuilder)
        self.ops = []
        self.next_reg = 0
        self.cache = {}
        self.light_path = False
        self.overflow = False
        self.uv_reg = None
        self.generated_reg = None
        self.world = False  # a world program: coordinates are the ray direction

    def warn(self, text):
        self.c.warnings.add(f"{'World' if self.world else 'Material'} '{self.mat_name}': {text}")

    def emit(self, op, a=-1, b=-1, c=-1, i0=0, flags=0, k=(0.0, 0.0, 0.0, 0.0)):
        """Appends an op writing a new virtual register; allocate() maps them to the kernel's."""
        o = core.NodeOp()
        o.op, o.a, o.b, o.c, o.i0, o.flags = op, a, b, c, i0, flags
        o.k[:] = [float(x) for x in k]
        o.dst = self.next_reg
        self.next_reg += 1
        self.ops.append(o)
        return o.dst

    def allocate(self, closures):
        """Maps virtual registers to NODE_REGISTERS physical ones, reusing a register once its
        last reader has run. Registers the closures read stay live to the end. Rewrites the
        ops and the closures' *_reg fields; sets overflow if the program does not fit."""
        end = len(self.ops)
        last = {}
        for i, o in enumerate(self.ops):
            for r in (o.a, o.b, o.c):
                if r >= 0:
                    last[r] = i
        for m in closures:
            for name in core.REG_FIELDS:
                r = getattr(m, name)
                if r >= 0:
                    last[r] = end
        free = list(range(NODE_REGISTERS - 1, -1, -1))
        phys = {}
        expiring = {}
        for i, o in enumerate(self.ops):
            o.a, o.b, o.c = (phys[r] if r >= 0 else -1 for r in (o.a, o.b, o.c))
            # Inputs whose last use is this op free their registers before its output is placed:
            # the kernel reads all operands before it writes.
            for r in expiring.pop(i, []):
                free.append(phys[r])
            if not free:
                self.overflow = True
                return
            v = o.dst
            phys[v] = free.pop()
            o.dst = phys[v]
            lu = last.get(v)
            if lu is None:
                free.append(phys[v])  # never read
            elif lu < end:
                expiring.setdefault(lu, []).append(v)
        for m in closures:
            for name in core.REG_FIELDS:
                r = getattr(m, name)
                if r >= 0:
                    setattr(m, name, phys[r])

    def reg(self, v):
        """Register holding v (constants get an OP_CONST)."""
        if not v.is_const:
            return v.reg
        return self.emit(OP_CONST, k=v.const)

    def operand(self, v):
        """(register, constant) pair for an op input: a register, or -1 and the constant in k."""
        return (v.reg, None) if not v.is_const else (-1, v.const)

    def convert(self, v, kind):
        if v.kind == kind or kind is None:
            return v
        if kind == "float" and v.kind in ("color", "vector"):
            if v.is_const:
                x = v.const
                f = (x[0] + x[1] + x[2]) / 3.0 if v.kind == "vector" else 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]
                return C("float", f)
            return Value("float", reg=self.emit(OP_GRAY, a=v.reg, flags=1 if v.kind == "vector" else 0))
        if v.kind == "float":  # registers of floats are splatted already
            return Value(kind, const=(v.const[0],) * 3 + (1.0,)) if v.is_const else Value(kind, reg=v.reg)
        return Value(kind, const=v.const, reg=v.reg)  # colour <-> vector

    # Inputs ---------------------------------------------------------------------------

    def input(self, sock, ctx, kind):
        node, out, ctx2 = follow(sock, ctx)
        if node is None:
            d = _default(out)
            if isinstance(d, tuple):
                return self.convert(C("color" if len(d) == 4 else "vector", d), kind)
            return self.convert(C("float", d), kind)
        key = (node.as_pointer(), out.identifier, tuple(n.as_pointer() for n in ctx2))
        v = self.cache.get(key)
        if v is None:
            v = self.node(node, out, ctx2)
            self.cache[key] = v
        return self.convert(v, kind)

    def const_in(self, node, name, ctx, kind="float"):
        """A node input that must be constant: its value, with a warning if it is not."""
        sock = node.inputs[name] if isinstance(name, (str, int)) else name
        v = constant(sock, ctx)
        if v is None:
            self.warn(f"{node.bl_label} {sock.name} driven by nodes; its own value is used")
            v = _default(sock)
        return v

    def folded(self, node, name, ctx):
        """A vector input that must be constant, folded through the node program where
        constant() cannot see (e.g. Combine XYZ of group inputs, as Dekal's DCL_Core
        drives Mapping); with a warning and its own value if it is not constant."""
        sock = node.inputs[name]
        v = constant(sock, ctx)
        if v is None:
            folded = self.input(sock, ctx, "vector")
            if folded.is_const:
                return tuple(folded.const[:3])
        return self.const_in(node, name, ctx)

    def generated(self):
        if self.generated_reg is None:
            self.generated_reg = self.emit(OP_OBJECT if self.world else OP_GENERATED)
        return Value("vector", reg=self.generated_reg)

    def texture_vector(self, node, ctx):
        """A procedural texture's Vector input; Generated coordinates when unlinked."""
        sock = node.inputs["Vector"]
        return self.input(sock, ctx, "vector") if _links(sock) else self.generated()

    def uv(self):
        if self.uv_reg is None:
            self.uv_reg = self.emit(OP_UV)
        return Value("vector", reg=self.uv_reg)

    # Nodes ----------------------------------------------------------------------------

    def node(self, node, out, ctx):
        t = node.type
        handler = getattr(self, "n_" + t.lower(), None)
        if handler is None:
            self.warn(f"{node.bl_label} node is not supported yet (magenta)")
            return C("color", MAGENTA + (1.0,))
        return handler(node, out, ctx)

    def n_value(self, node, out, ctx):
        return C("float", float(out.default_value))

    def n_rgb(self, node, out, ctx):
        return C("color", tuple(out.default_value))

    def n_tex_coord(self, node, out, ctx):
        if out.name == "UV":
            return self.uv()
        if out.name == "Object":
            other = getattr(node, "object", None)
            if other is not None:  # world position in that object's space
                m = other.matrix_world.inverted_safe()
                rows = self.c.add_consts([tuple(m[i]) for i in range(3)])
                return Value("vector", reg=self.emit(OP_MATRIX, a=self.emit(OP_GEOMETRY, i0=0), i0=rows))
            return Value("vector", reg=self.emit(OP_OBJECT))
        if out.name == "Generated":
            return self.generated()
        if out.name == "Normal":
            return Value("vector", reg=self.emit(OP_NORMAL))
        if out.name == "Camera":
            return Value("vector", reg=self.emit(OP_CAMERA, i0=3))
        if out.name == "Reflection":
            return Value("vector", reg=self.emit(OP_GEOMETRY, i0=5))
        self.warn(f"Texture Coordinate {out.name} is not supported; UV is used")
        return self.uv()

    def n_uvmap(self, node, out, ctx):
        if node.uv_map:
            self.warn(f"UV Map '{node.uv_map}' is read from the render UV map")
        return self.uv()

    def n_mapping(self, node, out, ctx):
        vec = self.input(node.inputs["Vector"], ctx, "vector")
        loc = Vector(self.folded(node, "Location", ctx)) if "Location" in node.inputs else Vector((0, 0, 0))
        rot = Euler(self.folded(node, "Rotation", ctx), "XYZ").to_matrix()
        scale = Vector(self.folded(node, "Scale", ctx))
        kind = node.vector_type
        s = Matrix.Diagonal(scale)
        if kind == "POINT":
            m = rot @ s
            offset = loc
        elif kind == "TEXTURE":
            try:
                m = (rot @ s).inverted()
            except ValueError:
                m = Matrix.Identity(3)
            offset = -(m @ loc)
        elif kind == "VECTOR":
            m, offset = rot @ s, Vector((0, 0, 0))
        else:  # NORMAL
            try:
                m = (rot @ s).inverted().transposed()
            except ValueError:
                m = Matrix.Identity(3)
            offset = Vector((0, 0, 0))
        if all(abs(m[i][j] - (1.0 if i == j else 0.0)) < 1e-7 for i in range(3) for j in range(3))                 and offset.length == 0.0:
            return vec
        rows = [tuple(m[i]) + (offset[i],) for i in range(3)]
        base = self.c.add_consts(rows)
        a = self.reg(vec)
        return Value("vector", reg=self.emit(OP_MATRIX, a=a, i0=base, flags=1 if kind in ("VECTOR", "NORMAL") else 0))

    def n_vector_rotate(self, node, out, ctx):
        vec = self.input(node.inputs["Vector"], ctx, "vector")
        center = Vector(self.const_in(node, "Center", ctx))
        kind = node.rotation_type
        if kind == "EULER_XYZ":
            m = Euler(self.const_in(node, "Rotation", ctx), "XYZ").to_matrix()
            if node.invert:
                m.transpose()
        else:
            axis = {"X_AXIS": Vector((1, 0, 0)), "Y_AXIS": Vector((0, 1, 0)),
                    "Z_AXIS": Vector((0, 0, 1))}.get(kind) or Vector(self.const_in(node, "Axis", ctx))
            if axis.length == 0.0:
                return vec
            angle = float(self.const_in(node, "Angle", ctx))
            m = Matrix.Rotation(-angle if node.invert else angle, 3, axis.normalized())
        offset = center - m @ center  # R (v - c) + c
        rows = [tuple(m[i]) + (offset[i],) for i in range(3)]
        return Value("vector", reg=self.emit(OP_MATRIX, a=self.reg(vec), i0=self.c.add_consts(rows)))

    def n_tex_image(self, node, out, ctx):
        vsock = node.inputs["Vector"]
        vec = self.input(vsock, ctx, "vector") if _links(vsock) else self.uv()
        if node.projection != "FLAT":
            self.warn(f"Image Texture projection {node.projection} is read as Flat")
        tex = self.c.textures.id_for(node)
        if tex < 0:
            self.warn(f"Image Texture '{getattr(node.image, 'name', '?')}' could not be used (magenta)")
            return C("color", MAGENTA + (1.0,))
        key = ("tex", node.as_pointer(), tuple(n.as_pointer() for n in ctx))
        reg = self.cache.get(key)
        if reg is None:
            reg = self.cache[key] = self.emit(OP_TEXTURE, a=self.reg(vec), i0=tex)
        if out.name == "Alpha":
            return Value("float", reg=self.emit(OP_SEPARATE, a=reg, i0=3))
        return Value("color", reg=reg)

    def offsets(self, sock, ctx, kind):
        """(centre, axis 1, axis 2) registers of sock: its subgraph run at the shading point and
        at the two bump steps beside it (OP_BUMP_OFFSET), as Cycles evaluates a Bump height."""
        saved = self.cache, self.uv_reg, self.generated_reg
        regs = []
        for axis in (1, 2):
            self.emit(OP_BUMP_OFFSET, i0=axis)
            self.cache, self.uv_reg, self.generated_reg = {}, None, None
            regs.append(self.reg(self.input(sock, ctx, kind)))
        self.emit(OP_BUMP_OFFSET, i0=0)
        self.cache, self.uv_reg, self.generated_reg = saved
        return self.reg(self.input(sock, ctx, kind)), regs[0], regs[1]

    def n_bump(self, node, out, ctx):
        strength = float(self.const_in(node, "Strength", ctx))
        dist = float(self.const_in(node, "Distance", ctx))
        hc, hx, hy = self.offsets(node.inputs["Height"], ctx, "float")
        heights = self.emit(OP_COMBINE, a=hc, b=hx, c=hy)
        base = self.reg(self.input(node.inputs["Normal"], ctx, "vector")) if _links(node.inputs["Normal"]) else -1
        return Value("vector", reg=self.emit(OP_BUMP, a=heights, b=base, flags=1 if base >= 0 else 0,
                                             k=(strength, -dist if node.invert else dist, 0.0, 0.0)))

    def n_normal_map(self, node, out, ctx):
        col = self.input(node.inputs["Color"], ctx, "color")
        s = self.input(node.inputs["Strength"], ctx, "float")
        if node.space == "TANGENT" and node.uv_map:
            self.warn(f"Normal Map UV map '{node.uv_map}' is read from the render UV map")
        space = {"OBJECT": core.NORMAL_OBJECT, "BLENDER_OBJECT": core.NORMAL_OBJECT, "WORLD": core.NORMAL_WORLD,
                 "BLENDER_WORLD": core.NORMAL_WORLD}.get(node.space, core.NORMAL_TANGENT)
        sreg, sk = self.operand(s)
        return Value("vector", reg=self.emit(OP_NORMAL_MAP, a=self.reg(col), b=sreg, i0=space,
                                             k=(sk[0] if sk else 0.0, 0.0, 0.0, 0.0)))

    def n_displacement(self, node, out, ctx):
        if _links(node.inputs["Normal"]):
            self.warn("Displacement Normal input is ignored (the shading normal is used)")
        h, mid, sc = (self.reg(self.input(node.inputs[n], ctx, "float")) for n in ("Height", "Midlevel", "Scale"))
        return Value("vector", reg=self.emit(OP_DISPLACE, a=h, b=mid, c=sc, flags=1 if node.space == "OBJECT" else 0))

    def n_group(self, node, out, ctx):
        """Dekal's DCL_Surface group (follow() enters every other group), as a pass-through
        whose outputs get the scene's decals composited by OP_DECAL (decals.py; Dekal's
        interface, sections 4 and 6). i0 is the channel: 0 colour, 1 roughness, 2 normal,
        3 height (k.y the midlevel of the Displacement node it feeds)."""
        method = getattr(self.mat, "displacement_method", None) or getattr(
            getattr(self.mat, "cycles", None), "displacement_method", "BUMP")
        bump = method == "BUMP"
        name = out.name
        if name == "Color":
            a = self.reg(self.input(node.inputs["Color"], ctx, "color"))
            return Value("color", reg=self.emit(OP_DECAL, a=a, i0=0))
        if name == "Roughness":
            a = self.reg(self.input(node.inputs["Roughness"], ctx, "float"))
            return Value("float", reg=self.emit(OP_DECAL, a=a, i0=1))
        if name == "Normal":
            sock = node.inputs["Normal"]
            n = self.reg(self.input(sock, ctx, "vector")) if _links(sock) else self.emit(OP_GEOMETRY, i0=1)
            # flags 1: displacement decals act as bump (Bump Only material)
            return Value("vector", reg=self.emit(OP_DECAL, a=n, i0=2, flags=1 if bump else 0))
        if name in ("Height", "Displacement"):
            if bump:  # decal heights are not routed (they act through the normal)
                return self.input(node.inputs["Height"], ctx, "float") if name == "Height" \
                    else C("vector", (0.0, 0.0, 0.0))
            base = 0.0
            if name == "Height":
                for link in node.outputs["Height"].links:
                    if link.to_node.type == "DISPLACEMENT":
                        base = constant(link.to_node.inputs["Midlevel"], ctx) or 0.0
            h = self.reg(self.input(node.inputs["Height"], ctx, "float")) if name == "Height" \
                else self.emit(OP_CONST, k=(0.0, 0.0, 0.0, 0.0))
            reg = self.emit(OP_DECAL, a=h, i0=3, k=(0.0, float(base), 0.0, 0.0))
            if name == "Height":
                return Value("float", reg=reg)
            # dcl_direct: Dekal's own Displacement node, world space, midlevel 0, scale 1
            return Value("vector", reg=self.emit(OP_DISPLACE, a=reg, b=self.emit(OP_CONST, k=(0.0,) * 4),
                                                 c=self.emit(OP_CONST, k=(1.0,) * 4), flags=0))
        self.warn(f"Dekal surface output {name} is not supported (magenta)")
        return C("color", MAGENTA + (1.0,))

    def n_hair_info(self, node, out, ctx):
        # Every output reads zero off curves, as in Cycles.
        which = ("Is Strand", "Intercept", "Length", "Thickness", "Tangent Normal", "Random").index(out.name)
        return Value("vector" if which == 4 else "float", reg=self.emit(OP_HAIR_INFO, i0=which))

    def n_blackbody(self, node, out, ctx):
        treg, tk = self.operand(self.input(node.inputs["Temperature"], ctx, "float"))
        return Value("color", reg=self.emit(OP_BLACKBODY, a=treg, i0=0, k=(*(tk or (0.0,))[:1], 0.0, 0.0, 0.0)))

    def n_ambient_occlusion(self, node, out, ctx):
        col = self.input(node.inputs["Color"], ctx, "color")
        dreg, dk = self.operand(self.input(node.inputs["Distance"], ctx, "float"))
        nreg = self.reg(self.input(node.inputs["Normal"], ctx, "vector")) if _links(node.inputs["Normal"]) else -1
        flags = (1 if node.inside else 0) | (4 if nreg >= 0 else 0) | (8 if out.name == "AO" else 0) | (16 if node.only_local else 0)
        reg = self.emit(OP_AO, a=self.reg(col), b=dreg, c=nreg, i0=int(node.samples), flags=flags,
                        k=(dk[0] if dk else 0.0, 0.0, 0.0, 0.0))
        return Value("float" if out.name == "AO" else "color", reg=reg)

    def n_tex_environment(self, node, out, ctx):
        tex = self.c.textures.id_for(node) if node.image is not None else -1
        if tex < 0:
            self.warn(f"Environment Texture '{getattr(node.image, 'name', '?')}' could not be used (magenta)")
            return C("color", MAGENTA + (1.0,))
        vsock = node.inputs["Vector"]
        vec = self.input(vsock, ctx, "vector") if _links(vsock) else self.generated()
        uv = self.emit(OP_ENV_UV, a=self.reg(vec), i0=0 if node.projection == "EQUIRECTANGULAR" else 1)
        reg = self.emit(OP_TEXTURE, a=uv, i0=tex)
        if out.name == "Alpha":
            return Value("float", reg=self.emit(OP_SEPARATE, a=reg, i0=3))
        return Value("color", reg=reg)

    def _mix_inputs(self, node):
        by_id = {s.identifier: s for s in node.inputs}
        return by_id

    def n_mix(self, node, out, ctx):
        ins = self._mix_inputs(node)
        dt = node.data_type
        if dt == "RGBA":
            fac = self.input(ins["Factor_Float"], ctx, "float")
            a = self.input(ins["A_Color"], ctx, "color")
            b = self.input(ins["B_Color"], ctx, "color")
            flags = (1 if node.clamp_result else 0) | (2 if node.clamp_factor else 0)
            return Value("color", reg=self.emit(OP_MIX, a=self.reg(a), b=self.reg(b), c=self.reg(fac),
                                                i0=BLEND_MODES.index(node.blend_type), flags=flags))
        if dt == "FLOAT":
            fac = self.input(ins["Factor_Float"], ctx, "float")
            a, b = self.input(ins["A_Float"], ctx, "float"), self.input(ins["B_Float"], ctx, "float")
            fac = self._clamp01(fac) if node.clamp_factor else fac
            return Value("float", reg=self.emit(OP_MIX_FLOAT, a=self.reg(a), b=self.reg(b), c=self.reg(fac)))
        if dt == "VECTOR":
            uniform = getattr(node, "factor_mode", "UNIFORM") == "UNIFORM"
            fac = self.input(ins["Factor_Float"] if uniform else ins["Factor_Vector"], ctx,
                             "float" if uniform else "vector")
            a, b = self.input(ins["A_Vector"], ctx, "vector"), self.input(ins["B_Vector"], ctx, "vector")
            return Value("vector", reg=self.emit(OP_MIX_FLOAT, a=self.reg(a), b=self.reg(b), c=self.reg(fac),
                                                 flags=0 if uniform else 4))
        self.warn(f"Mix of {dt} is not supported (magenta)")
        return C("color", MAGENTA + (1.0,))

    def _clamp01(self, v):
        if v.is_const:
            return C(v.kind, tuple(min(max(x, 0.0), 1.0) for x in v.const))
        return Value(v.kind, reg=self.emit(OP_MATH, a=v.reg, i0=MATH_OPS.index("ADD"), flags=1))  # a + 0, clamped

    def n_mix_rgb(self, node, out, ctx):
        fac = self.input(node.inputs["Fac"], ctx, "float")
        a = self.input(node.inputs["Color1"], ctx, "color")
        b = self.input(node.inputs["Color2"], ctx, "color")
        return Value("color", reg=self.emit(OP_MIX, a=self.reg(a), b=self.reg(b), c=self.reg(fac),
                                            i0=BLEND_MODES.index(node.blend_type),
                                            flags=1 if node.use_clamp else 0))

    def _separate(self, node, out, ctx, sock, kind, hsv=False):
        names = [o.name for o in node.outputs]
        src = self.input(sock, ctx, kind)
        return Value("float", reg=self.emit(OP_SEPARATE, a=self.reg(src), i0=names.index(out.name),
                                            flags=1 if hsv else 0))

    def n_separate_color(self, node, out, ctx):
        mode = getattr(node, "mode", "RGB")
        if mode == "HSL":
            self.warn("Separate Color HSL is read as HSV")
        return self._separate(node, out, ctx, node.inputs["Color"], "color", hsv=mode != "RGB")

    def n_seprgb(self, node, out, ctx):
        return self._separate(node, out, ctx, node.inputs["Image"], "color")

    def n_sepxyz(self, node, out, ctx):
        return self._separate(node, out, ctx, node.inputs["Vector"], "vector")

    def _combine(self, node, ctx, kind, hsv=False):
        a, b, c = (self.input(node.inputs[i], ctx, "float") for i in range(3))
        return Value(kind, reg=self.emit(OP_COMBINE, a=self.reg(a), b=self.reg(b), c=self.reg(c),
                                         flags=1 if hsv else 0))

    def n_combine_color(self, node, out, ctx):
        mode = getattr(node, "mode", "RGB")
        if mode == "HSL":
            self.warn("Combine Color HSL is read as HSV")
        return self._combine(node, ctx, "color", hsv=mode != "RGB")

    def n_combrgb(self, node, out, ctx):
        return self._combine(node, ctx, "color")

    def n_combxyz(self, node, out, ctx):
        return self._combine(node, ctx, "vector")

    def n_hue_sat(self, node, out, ctx):
        col = self.input(node.inputs["Color"], ctx, "color")
        parts = [constant(node.inputs[n], ctx) for n in ("Hue", "Saturation", "Value", "Fac")]
        if all(p is not None for p in parts):
            return Value("color", reg=self.emit(OP_HSV, a=self.reg(col), k=tuple(parts)))
        regs = [self.reg(self.input(node.inputs[n], ctx, "float")) for n in ("Hue", "Saturation", "Value", "Fac")]
        hsv = self.emit(OP_COMBINE, a=regs[0], b=regs[1], c=regs[2])
        return Value("color", reg=self.emit(OP_HSV, a=self.reg(col), b=hsv, c=regs[3], flags=1))

    def n_valtorgb(self, node, out, ctx):
        fac = self.input(node.inputs["Fac"], ctx, "float")
        ramp = node.color_ramp
        rows = [tuple(ramp.evaluate(i / (LUT_SIZE - 1))) for i in range(LUT_SIZE)]
        base = self.c.add_consts(rows)
        reg = self.emit(OP_RAMP, a=self.reg(fac), i0=base, flags=1 if ramp.interpolation == "CONSTANT" else 0)
        if out.name == "Alpha":
            return Value("float", reg=self.emit(OP_SEPARATE, a=reg, i0=3))
        return Value("color", reg=reg)

    def n_curve_rgb(self, node, out, ctx):
        fac = self.input(node.inputs["Fac"], ctx, "float")
        col = self.input(node.inputs["Color"], ctx, "color")
        mapping = node.mapping
        mapping.initialize()
        curves = mapping.curves
        rows = []
        for i in range(LUT_SIZE):
            x = i / (LUT_SIZE - 1)
            c = mapping.evaluate(curves[3], x) if len(curves) > 3 else x
            rows.append(tuple(mapping.evaluate(curves[ch], c) for ch in range(3)) + (1.0,))
        if tuple(mapping.black_level[:3]) != (0.0, 0.0, 0.0) or tuple(mapping.white_level[:3]) != (1.0, 1.0, 1.0):
            self.warn("RGB Curves black and white levels are ignored")
        base = self.c.add_consts(rows)
        return Value("color", reg=self.emit(OP_CURVES, a=self.reg(col), c=self.reg(fac), i0=base))

    def n_math(self, node, out, ctx):
        if node.operation not in MATH_OPS:
            self.warn(f"Math {node.operation} is not supported (0)")
            return C("float", 0.0)
        a, b, c = (self.input(node.inputs[i], ctx, "float") for i in range(3))
        return Value("float", reg=self.emit(OP_MATH, a=self.reg(a), b=self.reg(b), c=self.reg(c),
                                            i0=MATH_OPS.index(node.operation), flags=1 if node.use_clamp else 0))

    def n_vect_math(self, node, out, ctx):
        if node.operation not in VECTOR_OPS:
            self.warn(f"Vector Math {node.operation} is not supported (0)")
            return C("vector", (0.0, 0.0, 0.0))
        a, b, c = (self.input(node.inputs[i], ctx, "vector") for i in range(3))
        scale = constant(node.inputs["Scale"], ctx) if "Scale" in node.inputs else 1.0
        flags = 0
        if scale is None:  # Scale from a node (Dekal: a Dot Product): its register, in b (unused by Scale)
            b = self.input(node.inputs["Scale"], ctx, "float")
            flags = 1
        reg = self.emit(OP_VMATH, a=self.reg(a), b=self.reg(b), c=self.reg(c), i0=VECTOR_OPS.index(node.operation),
                        flags=flags, k=(scale if scale is not None else 1.0, 0.0, 0.0, 0.0))
        if out.name == "Value":
            return Value("float", reg=reg if node.operation in VECTOR_SCALAR_OPS else self.emit(OP_SPLAT, a=reg))
        return Value("vector", reg=reg)

    def n_invert(self, node, out, ctx):
        fac = self.input(node.inputs["Fac"], ctx, "float")
        col = self.input(node.inputs["Color"], ctx, "color")
        return Value("color", reg=self.emit(OP_INVERT, a=self.reg(col), c=self.reg(fac)))

    def n_map_range(self, node, out, ctx):
        if node.data_type != "FLOAT":
            self.warn("Map Range on vectors is not supported (0)")
            return C("float", 0.0)
        v = self.input(node.inputs["Value"], ctx, "float")
        k = tuple(self.const_in(node, n, ctx) for n in ("From Min", "From Max", "To Min", "To Max"))
        mode = {"LINEAR": 0, "SMOOTHSTEP": 1, "SMOOTHERSTEP": 2}.get(node.interpolation_type)
        if mode is None:
            self.warn("Map Range Stepped is read as Linear")
            mode = 0
        return Value("float", reg=self.emit(OP_MAP_RANGE, a=self.reg(v), i0=mode, flags=1 if node.clamp else 0, k=k))

    def n_light_path(self, node, out, ctx):
        bit = LIGHT_PATH.get(out.name)
        if bit is None:
            self.warn(f"Light Path {out.name} is not supported (0)")
            return C("float", 0.0)
        self.light_path = True
        return Value("float", reg=self.emit(OP_LIGHT_PATH, i0=bit))

    def n_tex_noise(self, node, out, ctx):
        if node.noise_dimensions != "3D":
            self.warn(f"Noise Texture {node.noise_dimensions} is rendered as 3D")
        if getattr(node, "noise_type", "FBM") != "FBM":
            self.warn(f"Noise Texture type {node.noise_type} is rendered as fBm")
        vec = self.texture_vector(node, ctx)
        linked = {}  # Scale and Roughness may come from nodes
        for name in ("Scale", "Roughness"):
            if name in node.inputs and constant(node.inputs[name], ctx) is None:
                linked[name] = self.reg(self.input(node.inputs[name], ctx, "float"))
        k = tuple(0.0 if n in linked else float(self.const_in(node, n, ctx))
                  for n in ("Scale", "Detail", "Roughness", "Lacunarity"))
        distortion = float(self.const_in(node, "Distortion", ctx))
        colour = out.name == "Color"
        flags = (1 if getattr(node, "normalize", True) else 0) | (2 if colour else 0)
        reg = self.emit(OP_NOISE, a=self.reg(vec), b=linked.get("Roughness", -1), c=linked.get("Scale", -1),
                        i0=self.c.add_consts([(distortion, 0.0, 0.0, 0.0)]), flags=flags, k=k)
        return Value("color" if colour else "float", reg=reg)

    def n_tex_gradient(self, node, out, ctx):
        vec = self.texture_vector(node, ctx)
        reg = self.emit(OP_GRADIENT, a=self.reg(vec), i0=GRADIENT_TYPES.index(node.gradient_type))
        return Value("color" if out.name == "Color" else "float", reg=reg)

    def n_tex_white_noise(self, node, out, ctx):
        dims = int(node.noise_dimensions[0])
        vec = self.texture_vector(node, ctx) if dims > 1 else C("vector", (0.0, 0.0, 0.0))
        w, wk = (-1, 0.0)
        if dims in (1, 4):
            wv = self.input(node.inputs["W"], ctx, "float")
            w, wk = (wv.reg, 0.0) if not wv.is_const else (-1, float(wv.const))
        colour = out.name == "Color"
        reg = self.emit(OP_WHITE_NOISE, a=self.reg(vec), b=w, i0=dims, flags=1 if colour else 0, k=(wk, 0.0, 0.0, 0.0))
        return Value("color" if colour else "float", reg=reg)

    def n_tex_checker(self, node, out, ctx):
        vec = self.texture_vector(node, ctx)
        f = self.emit(OP_CHECKER, a=self.reg(vec), k=(float(self.const_in(node, "Scale", ctx)), 0.0, 0.0, 0.0))
        if out.name != "Color":
            return Value("float", reg=f)
        c1 = self.reg(self.input(node.inputs["Color1"], ctx, "color"))
        c2 = self.reg(self.input(node.inputs["Color2"], ctx, "color"))
        return Value("color", reg=self.emit(OP_MIX_FLOAT, a=c2, b=c1, c=f))

    def n_tex_brick(self, node, out, ctx):
        vec = self.texture_vector(node, ctx)
        k = tuple(float(self.const_in(node, n, ctx)) for n in ("Scale", "Mortar Size", "Mortar Smooth", "Bias"))
        shape = (float(self.const_in(node, "Brick Width", ctx)), float(self.const_in(node, "Row Height", ctx)),
                 node.offset, node.squash)
        flags = (node.offset_frequency & 255) | ((node.squash_frequency & 255) << 8)
        tm = self.emit(OP_BRICK, a=self.reg(vec), i0=self.c.add_consts([shape]), flags=flags, k=k)
        mortar = self.emit(OP_SEPARATE, a=tm, i0=1)
        if out.name != "Color":
            return Value("float", reg=mortar)
        tint = self.emit(OP_SEPARATE, a=tm, i0=0)
        c1 = self.reg(self.input(node.inputs["Color1"], ctx, "color"))
        c2 = self.reg(self.input(node.inputs["Color2"], ctx, "color"))
        m = self.reg(self.input(node.inputs["Mortar"], ctx, "color"))
        brick = self.emit(OP_MIX_FLOAT, a=c1, b=c2, c=tint)
        return Value("color", reg=self.emit(OP_MIX_FLOAT, a=brick, b=m, c=mortar))

    def n_tex_magic(self, node, out, ctx):
        vec = self.texture_vector(node, ctx)
        k = (float(self.const_in(node, "Scale", ctx)), float(self.const_in(node, "Distortion", ctx)), 0.0, 0.0)
        colour = self.emit(OP_MAGIC, a=self.reg(vec), i0=int(node.turbulence_depth), k=k)
        if out.name == "Color":
            return Value("color", reg=colour)
        return Value("float", reg=self.emit(OP_GRAY, a=colour, flags=1))

    def n_tex_wave(self, node, out, ctx):
        vec = self.texture_vector(node, ctx)
        k = tuple(float(self.const_in(node, n, ctx)) for n in ("Scale", "Distortion", "Detail", "Detail Scale"))
        extra = (float(self.const_in(node, "Detail Roughness", ctx)), float(self.const_in(node, "Phase Offset", ctx)))
        rings = node.wave_type == "RINGS"
        direction = WAVE_DIRECTIONS[node.rings_direction if rings else node.bands_direction]
        flags = int(rings) | direction << 1 | WAVE_PROFILES.index(node.wave_profile) << 3
        reg = self.emit(OP_WAVE, a=self.reg(vec), i0=self.c.add_consts([extra]), flags=flags, k=k)
        return Value("color" if out.name == "Color" else "float", reg=reg)

    def n_tex_voronoi(self, node, out, ctx):
        dims = node.voronoi_dimensions
        if dims not in ("2D", "3D"):
            self.warn(f"Voronoi Texture {dims} is rendered as 3D")
        which = VORONOI_OUTPUTS.get(out.name)
        if which is None:
            self.warn(f"Voronoi Texture {out.name} is not supported (0)")
            return C("float", 0.0)
        vec = self.texture_vector(node, ctx)
        feature = VORONOI_FEATURES.index(node.feature)
        metric = VORONOI_METRICS.index(node.distance) if feature not in (3, 4) else 0
        def value(name, default=0.0):  # Blender drops the sockets a feature does not use
            return float(self.const_in(node, name, ctx)) if name in node.inputs else default
        k = (value("Scale"), value("Detail"), value("Roughness"), value("Lacunarity", 2.0))
        extra = (value("Smoothness") if feature == 2 else 0.0, value("Exponent") if metric == 3 else 0.0,
                 value("Randomness", 1.0))
        flags = feature | metric << 3 | (dims == "2D") << 5 | bool(node.normalize) << 6 | which << 7
        reg = self.emit(OP_VORONOI, a=self.reg(vec), i0=self.c.add_consts([extra]), flags=flags, k=k)
        return Value({0: "float", 1: "color", 2: "vector", 3: "float"}[which], reg=reg)

    def n_fresnel(self, node, out, ctx):
        ior = self.input(node.inputs["IOR"], ctx, "float")
        nsock = node.inputs["Normal"]
        normal = self.reg(self.input(nsock, ctx, "vector")) if _links(nsock) else -1
        return Value("float", reg=self.emit(OP_FRESNEL, a=self.reg(ior), b=normal))

    def n_new_geometry(self, node, out, ctx):
        which = GEOMETRY.get(out.name)
        if which is None:
            self.warn(f"Geometry {out.name} is not supported (0)")
            return C("float", 0.0)
        return Value("float" if which == 4 else "vector", reg=self.emit(OP_GEOMETRY, i0=which))

    def n_layer_weight(self, node, out, ctx):
        blend = self.input(node.inputs["Blend"], ctx, "float")
        nsock = node.inputs["Normal"]
        normal = self.reg(self.input(nsock, ctx, "vector")) if _links(nsock) else -1
        return Value("float", reg=self.emit(OP_LAYER_WEIGHT, a=self.reg(blend), b=normal,
                                            i0=0 if out.name == "Fresnel" else 1))

    def n_object_info(self, node, out, ctx):
        which = OBJECT_INFO.get(out.name)
        if which is None:
            self.warn(f"Object Info {out.name} is not supported (0)")
            return C("float", 0.0)
        kind = {0: "vector", 1: "color"}.get(which, "float")
        return Value(kind, reg=self.emit(OP_OBJECT_INFO, i0=which))

    def n_camera(self, node, out, ctx):
        which = CAMERA_DATA[out.name]
        return Value("vector" if which == 0 else "float", reg=self.emit(OP_CAMERA, i0=which))

    def n_vertex_color(self, node, out, ctx):
        # Meshes carry one colour attribute, the render one, whatever layer the node names.
        reg = self.emit(OP_ATTRIBUTE)
        if out.name == "Alpha":
            return Value("float", reg=self.emit(OP_SEPARATE, a=reg, i0=3))
        return Value("color", reg=reg)

    def grid(self, name, stochastic=False):
        """A grid of the Volume object being compiled (Compiler.grids) at the shading point,
        trilinear, zero outside its voxels; None if it has no grid of that name. stochastic:
        one voxel per lookup, picked with its trilinear weight, as Cycles' volume attributes
        (matters where the value feeds a nonlinear function)."""
        g = self.c.grids.get(name) if name else None
        if g is None:
            return None
        tex, rows, channels, _, dims = g
        key = ("grid", name, stochastic)
        reg = self.cache.get(key)
        if reg is None:
            uvw = self.emit(OP_MATRIX, a=self.emit(OP_OBJECT), i0=rows)
            reg = self.cache[key] = self.emit(OP_TEXTURE3D, a=uvw, i0=tex,
                                              flags=(1 if channels == 1 else 0) | (2 if stochastic else 0),
                                              k=(*dims, 0.0) if stochastic else (0.0, 0.0, 0.0, 0.0))
        return Value("float" if channels == 1 else "color", reg=reg)

    def n_attribute(self, node, out, ctx):
        name, kind = node.attribute_name, node.attribute_type
        if out.name == "Alpha":
            return C("float", 1.0)
        if kind == "GEOMETRY" and name in self.c.grids:
            v = self.grid(name).reg
            if out.name == "Fac":
                return Value("float", reg=self.emit(OP_SEPARATE, a=v, i0=0) if self.c.grids[name][2] == 1
                             else self.emit(OP_GRAY, a=v, flags=1))
            return Value("vector" if out.name == "Vector" else "color", reg=v)
        if kind == "OBJECT" and name in ("color", "location", "pass_index"):
            # RNA paths the instance info carries already.
            v = self.emit(OP_OBJECT_INFO, i0={"location": 0, "color": 1, "pass_index": 4}[name])
        elif kind == "OBJECT":
            names = self.c.object_attrs
            if name not in names:
                names.append(name)
            if names[0] != name:
                self.warn(f"Attribute '{name}': one Object attribute per scene ('{names[0]}'); 0 is used")
                return C("float", 0.0)
            v = self.emit(OP_OBJECT_INFO, i0=5)
        elif kind == "GEOMETRY" and _uv_name(name):
            if name and name != _uv_name(name):
                self.warn(f"Attribute '{name}' is read from the render UV map")
            v = self.uv().reg
        elif kind == "GEOMETRY" and _color_name(name):
            v = self.emit(OP_ATTRIBUTE)
        else:
            self.warn(f"Attribute '{name}' ({kind}) is not supported (0)")
            return C("float", 0.0)
        if out.name == "Fac":
            return Value("float", reg=self.emit(OP_GRAY, a=v, flags=1))
        return Value("vector" if out.name == "Vector" else "color", reg=v)

    def n_rgbtobw(self, node, out, ctx):
        return self.input(node.inputs["Color"], ctx, "float")

    def n_bright_contrast(self, node, out, ctx):
        col = self.input(node.inputs["Color"], ctx, "color")
        k = (self.const_in(node, "Bright", ctx), self.const_in(node, "Contrast", ctx), 0.0, 0.0)
        return Value("color", reg=self.emit(OP_BRIGHT_CONTRAST, a=self.reg(col), k=k))

    def n_gamma(self, node, out, ctx):
        col = self.input(node.inputs["Color"], ctx, "color")
        g = self.input(node.inputs["Gamma"], ctx, "float")
        return Value("color", reg=self.emit(OP_GAMMA, a=self.reg(col), b=self.reg(g)))

    def n_clamp(self, node, out, ctx):
        v = self.input(node.inputs["Value"], ctx, "float")
        lo, hi = self.input(node.inputs["Min"], ctx, "float"), self.input(node.inputs["Max"], ctx, "float")
        return Value("float", reg=self.emit(OP_CLAMP, a=self.reg(v), b=self.reg(lo), c=self.reg(hi),
                                            flags=1 if node.clamp_type == "RANGE" else 0))


# --- Closures -------------------------------------------------------------------------

class Compiler:
    """Shared state of one export: textures, warnings and the constant pool."""

    def __init__(self, textures, warnings):
        self.textures = textures
        self.warnings = warnings
        self.consts = []
        self.object_attrs = []  # Attribute node names of type Object; the first is exported
        # While compiling a Volume object's volume (export): its grids by name, each
        # (texture id, consts row of the object-to-texture matrix, channels, largest value),
        # the object's density scale, and per volume closure a bound on its extinction
        # (None where nodes make it unknown).
        self.grids = {}
        self.volume_density = 1.0
        self.extinction_bounds = []

    def add_consts(self, rows):
        base = len(self.consts)
        self.consts.extend(tuple(float(x) for x in (tuple(r) + (0.0, 0.0, 0.0, 0.0))[:4]) for r in rows)
        return base


def _uv_name(name):
    """name if some mesh has a UV map of that name (or the render one, for ''), else None."""
    for mesh in bpy.data.meshes:
        for uv in mesh.uv_layers:
            if uv.name == name or (not name and uv.active_render):
                return uv.name
    return None


def _color_name(name):
    for mesh in bpy.data.meshes:
        if any(a.name == name for a in getattr(mesh, "color_attributes", ())):
            return name
    return None


def _output_node(tree, kind):
    outputs = [n for n in tree.nodes if n.type == kind and getattr(n, "is_active_output", True)]
    for n in outputs:
        if getattr(n, "target", "ALL") in {"ALL", "CYCLES"}:
            return n
    return outputs[0] if outputs else None


def _input(node, *names):
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            return sock
    return None


class MaterialBuilder:
    """Closures of one material: core.Material entries plus the program they read."""

    def __init__(self, compiler, mat):
        self.c = compiler
        self.name = mat.name
        self.mat = mat
        self.p = Program(compiler, mat.name)
        self.p.mat = mat
        self.closures = []
        self.volume = False  # compiling a Volume output (compile_volume)

    def warn(self, text):
        self.p.warn(text)

    # Weights ----------------------------------------------------------------------------

    def mul(self, a, b):
        if a.is_const and b.is_const:
            return C("float", a.const[0] * b.const[0])
        if a.is_const and a.const[0] == 1.0:
            return b
        if b.is_const and b.const[0] == 1.0:
            return a
        return Value("float", reg=self.p.emit(OP_MATH, a=self.p.reg(a), b=self.p.reg(b),
                                              i0=MATH_OPS.index("MULTIPLY")))

    def one_minus(self, f):
        if f.is_const:
            return C("float", 1.0 - f.const[0])
        return Value("float", reg=self.p.emit(OP_MATH, a=-1, b=f.reg, i0=MATH_OPS.index("SUBTRACT"),
                                              k=(1.0, 1.0, 1.0, 1.0)))

    def add(self, m, weight, closure):
        m.closure = closure
        if weight.is_const:
            m.weight = max(weight.const[0], 0.0)
            m.weight_reg = -1
            if m.weight == 0.0:
                return
        else:
            m.weight, m.weight_reg = 1.0, weight.reg
        self.closures.append(m)

    # Parameters -------------------------------------------------------------------------

    def color(self, m, field, sock, ctx):
        v = self.p.input(sock, ctx, "color")
        if v.is_const:
            getattr(m, field)[:] = list(v.const[:3])
        else:
            setattr(m, field + "_reg", v.reg)

    def scalar(self, m, field, reg_field, sock, ctx):
        v = self.p.input(sock, ctx, "float")
        if v.is_const:
            setattr(m, field, v.const[0])
        else:
            setattr(m, reg_field, v.reg)

    def displacement(self, sock):
        """(bump normal register or None, displacement vector register or None) of a
        material's Displacement output, by its Displacement method: Bump Only bumps the
        shading normal; Displacement Only moves the mesh's vertices (export: true
        displacement) and leaves the normal to the moved surface; Displacement and Bump does
        both, as Cycles."""
        if not _links(sock):
            return None, None
        method = getattr(self.mat, "displacement_method", None) or getattr(
            getattr(self.mat, "cycles", None), "displacement_method", "BUMP")
        vector = self.p.reg(self.p.input(sock, (), "vector")) if method != "BUMP" else None
        bump = None
        if method == "BUMP":
            dc, dx, dy = self.p.offsets(sock, (), "vector")
            bump = self.p.emit(OP_BUMP, a=dc, b=dx, c=dy, flags=2)
        elif method == "BOTH":
            # Cycles bumps from the undisplaced surface (svm_node_enter_bump_eval): all three
            # heights and the bump itself there (OP_BUMP_OFFSET flag 2), then back.
            p = self.p
            saved = p.cache, p.uv_reg, p.generated_reg
            regs = []
            for axis in (1, 2, 0):
                p.emit(OP_BUMP_OFFSET, i0=axis, flags=2)
                p.cache, p.uv_reg, p.generated_reg = {}, None, None
                regs.append(p.reg(p.input(sock, (), "vector")))
            bump = p.emit(OP_BUMP, a=regs[2], b=regs[0], c=regs[1], flags=2)
            p.emit(OP_BUMP_OFFSET, i0=0)
            p.cache, p.uv_reg, p.generated_reg = saved
        return bump, vector

    def direct(self, m, sock, ctx):
        """Any node graph into a Normal input: the world normal it computes."""
        m.normal_reg = self.p.reg(self.p.input(sock, ctx, "vector"))
        m.normal_space = core.NORMAL_DIRECT

    def normal(self, m, sock, ctx):
        if sock is None:
            return
        node, out, nctx = follow(sock, ctx)
        if node is None:
            return
        if node.type == "BUMP":
            hnode, hout, hctx = follow(node.inputs["Height"], nctx)
            if hnode is None or hnode.type != "TEX_IMAGE" or hout.name != "Color" or _links(hnode.inputs["Vector"]):
                return self.direct(m, sock, ctx)  # a procedural height: the Bump node's own op
            tex = self.c.textures.id_for(hnode)
            if tex >= 0:  # an image height on the UV map: bumped in the closure (bump_tex)
                w, h = hnode.image.size
                dist = float(self.p.const_in(node, "Distance", nctx))
                m.bump_tex = tex
                m.bump_strength = float(self.p.const_in(node, "Strength", nctx))
                m.bump_distance = -dist if node.invert else dist
                m.bump_step[:] = [1.0 / max(w, 1), 1.0 / max(h, 1)]
            sock, ctx = node.inputs["Normal"], nctx
            node, out, nctx = follow(sock, ctx)
            if node is None:
                return
        if node.type != "NORMAL_MAP":
            return self.direct(m, sock, ctx)
        ctx = nctx
        v = self.p.input(node.inputs["Color"], ctx, "color")
        if v.is_const and node.space == "TANGENT" and all(abs(a - b) < 1e-6 for a, b in zip(v.const, (0.5, 0.5, 1.0))):
            return  # the neutral tangent-space colour: nothing to perturb
        m.normal_reg = self.p.reg(v)  # a constant colour still tilts the normal
        m.normal_space = {"TANGENT": core.NORMAL_TANGENT, "OBJECT": core.NORMAL_OBJECT,
                          "WORLD": core.NORMAL_WORLD, "BLENDER_OBJECT": core.NORMAL_OBJECT,
                          "BLENDER_WORLD": core.NORMAL_WORLD}.get(node.space, core.NORMAL_TANGENT)
        m.normal_strength = float(self.p.const_in(node, "Strength", ctx))
        if node.space == "TANGENT" and node.uv_map:
            self.warn(f"Normal Map UV map '{node.uv_map}' is read from the render UV map")

    # Shaders ----------------------------------------------------------------------------

    def shader(self, sock, ctx, weight):
        node, out, ctx = follow(sock, ctx)
        if node is None:
            return
        t = node.type
        if t == "MIX_SHADER":
            fac = self.p.input(node.inputs[0], ctx, "float")
            self.shader(node.inputs[1], ctx, self.mul(weight, self.one_minus(fac)))
            self.shader(node.inputs[2], ctx, self.mul(weight, fac))
            return
        if t == "ADD_SHADER":
            self.shader(node.inputs[0], ctx, weight)
            self.shader(node.inputs[1], ctx, weight)
            return
        handler = getattr(self, "s_" + t.lower(), None)
        if t in VOLUME_SHADERS and not self.volume:
            handler = None  # volume closures only in compile_volume; the kernel has no surface use for them
        if handler is None:
            self.warn(f"{node.bl_label} is not supported yet (magenta)")
            self.add(core.diffuse(MAGENTA), weight, core.CLOSURE_PRINCIPLED)
            return
        handler(node, ctx, weight)

    def s_bsdf_principled(self, node, ctx, weight):
        m = core.material()
        self.color(m, "base_color", node.inputs["Base Color"], ctx)
        self.scalar(m, "roughness", "roughness_reg", node.inputs["Roughness"], ctx)
        self.scalar(m, "metallic", "metallic_reg", node.inputs["Metallic"], ctx)
        m.ior = float(self.p.const_in(node, _input(node, "IOR"), ctx))
        spec = _input(node, "Specular IOR Level", "Specular")
        if spec is not None:
            self.scalar(m, "specular_ior_level", "specular_reg", spec, ctx)
        tint = _input(node, "Specular Tint")
        if tint is not None:
            tv = constant(tint, ctx)
            if isinstance(tv, tuple):
                m.specular_tint[:] = list(tv[:3])
            elif tv is None:
                self.warn("Specular Tint driven by nodes; its own value is used")
        self.scalar(m, "transmission", "transmission_reg", _input(node, "Transmission Weight", "Transmission"), ctx)
        em = _input(node, "Emission Color", "Emission")
        if em is not None:
            self.color(m, "emission_color", em, ctx)
        strength = _input(node, "Emission Strength")
        if strength is not None:
            self.scalar(m, "emission_strength", "emission_strength_reg", strength, ctx)
        else:
            m.emission_strength = 1.0
        self.layers(m, node, ctx)
        self.subsurface(m, node, ctx)
        self.ignored(node, (("Diffuse Roughness", ("Diffuse Roughness",)), ("Thin Film", ("Thin Film Thickness",)),
                            ("Thin Wall", ("Thin Wall",))))
        self.normal(m, _input(node, "Normal"), ctx)
        alpha_sock = _input(node, "Alpha")
        alpha = self.p.input(alpha_sock, ctx, "float") if alpha_sock is not None else C("float", 1.0)
        if alpha.is_const and alpha.const[0] >= 1.0:
            self.add(m, weight, core.CLOSURE_PRINCIPLED)
            return
        self.add(m, self.mul(weight, alpha), core.CLOSURE_PRINCIPLED)
        self.add(core.material(base_color=(1.0, 1.0, 1.0)), self.mul(weight, self.one_minus(alpha)),
                 core.CLOSURE_TRANSPARENT)

    def layers(self, m, node, ctx):
        """Coat, sheen and anisotropy of a Principled BSDF."""
        def sock(name):
            return _input(node, name)
        if sock("Coat Weight") is not None:
            self.scalar(m, "coat_weight", "coat_weight_reg", sock("Coat Weight"), ctx)
            self.scalar(m, "coat_roughness", "coat_roughness_reg", sock("Coat Roughness"), ctx)
            m.coat_ior = float(self.p.const_in(node, sock("Coat IOR"), ctx))
            self.color(m, "coat_tint", sock("Coat Tint"), ctx)
            if _links(sock("Coat Normal")) and (m.coat_weight > 0.0 or m.coat_weight_reg >= 0):
                # Any graph (Normal Map, Bump, ...): the world normal it computes, as direct().
                m.coat_normal_reg = self.p.reg(self.p.input(sock("Coat Normal"), ctx, "vector"))
        if sock("Sheen Weight") is not None:
            self.scalar(m, "sheen_weight", "sheen_weight_reg", sock("Sheen Weight"), ctx)
            m.sheen_roughness = float(self.p.const_in(node, sock("Sheen Roughness"), ctx))
            self.color(m, "sheen_tint", sock("Sheen Tint"), ctx)
        if sock("Anisotropic") is not None:
            self.scalar(m, "anisotropic", "anisotropic_reg", sock("Anisotropic"), ctx)
            rot = self.p.input(sock("Anisotropic Rotation"), ctx, "float")
            if rot.is_const:
                m.anisotropic_rotation = float(rot.const[0])
            else:
                m.anisotropic_rotation_reg = rot.reg
            tangent = sock("Tangent")
            if _links(tangent):
                m.tangent_reg = self.p.reg(self.p.input(tangent, ctx, "vector"))

    def subsurface(self, m, node, ctx):
        """Principled subsurface, rendered by Cycles' random walk."""
        w = _input(node, "Subsurface Weight", "Subsurface")
        if w is None:
            return
        self.scalar(m, "subsurface_weight", "subsurface_weight_reg", w, ctx)
        if m.subsurface_weight <= 0.0 and m.subsurface_weight_reg < 0:
            return
        radius = self.p.const_in(node, _input(node, "Subsurface Radius"), ctx)
        scale = 1.0
        if _input(node, "Subsurface Scale") is not None:
            sv = self.p.input(_input(node, "Subsurface Scale"), ctx, "float")
            if sv.is_const:
                scale = float(sv.const[0])
            else:
                m.subsurface_scale_reg = sv.reg
        m.subsurface_radius[:] = [max(float(r), 0.0) * scale for r in tuple(radius)[:3]]
        aniso = _input(node, "Subsurface Anisotropy")
        m.subsurface_anisotropy = float(self.p.const_in(node, aniso, ctx)) if aniso is not None else 0.0
        sior = _input(node, "Subsurface IOR")
        m.subsurface_ior = float(self.p.const_in(node, sior, ctx)) if sior is not None else 1.4
        method = getattr(node, "subsurface_method", "RANDOM_WALK")
        m.subsurface_method = {"RANDOM_WALK_SKIN": core.SSS_RANDOM_WALK_SKIN,
                               "BURLEY": core.SSS_BURLEY}.get(method, core.SSS_RANDOM_WALK)

    def ignored(self, node, inputs):
        """Warns, by name, for each (label, socket names) input that is set but not rendered yet."""
        for label, names in inputs:
            sock = _input(node, *names)
            if sock is not None and (_links(sock) or float(sock.default_value) > 0.0):
                self.warn(f"{node.bl_label}: {label} is not supported yet and is ignored")

    def s_bsdf_diffuse(self, node, ctx, weight):
        m = core.material(specular_ior_level=0.0)
        self.color(m, "base_color", node.inputs["Color"], ctx)
        self.normal(m, _input(node, "Normal"), ctx)
        self.add(m, weight, core.CLOSURE_PRINCIPLED)

    def s_bsdf_glossy(self, node, ctx, weight):
        m = core.material(metallic=1.0, flags=core.MAT_CONSTANT_METAL_FRESNEL)
        self.color(m, "base_color", node.inputs["Color"], ctx)
        self.scalar(m, "roughness", "roughness_reg", node.inputs["Roughness"], ctx)
        self.glossy_anisotropy(m, node, ctx)
        self.normal(m, _input(node, "Normal"), ctx)
        self.add(m, weight, core.CLOSURE_PRINCIPLED)

    s_bsdf_anisotropic = s_bsdf_glossy

    def glossy_anisotropy(self, m, node, ctx):
        """Glossy BSDF Anisotropy as Cycles: a in (-0.99, 0.99), alphas r (1 - a), r / (1 - a)
        along and across the tangent for a > 0 (the reverse below 0), their product r^2. The
        kernel's Principled form (alpha / s, alpha s, s = sqrt(1 - 0.9 a')) gives the same
        lobe with a' = (1 - (1 - |a|)^2) / 0.9, a quarter turn for a > 0."""
        sock = _input(node, "Anisotropy")
        if sock is None:
            return
        v = self.p.input(sock, ctx, "float")
        if not v.is_const:
            self.warn("Glossy BSDF: Anisotropy driven by nodes is ignored (rendered isotropic)")
            return
        a = max(-0.99, min(0.99, float(v.const[0])))
        if abs(a) <= 1e-4:
            return
        m.anisotropic = (1.0 - (1.0 - abs(a)) ** 2) / 0.9
        turn = 0.25 if a > 0.0 else 0.0
        rot = self.p.input(_input(node, "Rotation"), ctx, "float")
        if rot.is_const:
            m.anisotropic_rotation = float(rot.const[0]) + turn
        elif turn == 0.0:
            m.anisotropic_rotation_reg = rot.reg
        else:
            self.warn("Glossy BSDF: Rotation driven by nodes with positive Anisotropy is rendered unrotated")
            m.anisotropic_rotation = turn
        tangent = _input(node, "Tangent")
        if _links(tangent):
            m.tangent_reg = self.p.reg(self.p.input(tangent, ctx, "vector"))

    def s_bsdf_sheen(self, node, ctx, weight):
        # The Sheen BSDF is Principled's sheen layer alone (nothing below it).
        m = core.material(base_color=(0.0, 0.0, 0.0), specular_ior_level=0.0, sheen_weight=1.0)
        if node.distribution != "MICROFIBER":
            self.warn(f"Sheen BSDF {node.distribution} is rendered as Microfiber")
        self.color(m, "sheen_tint", node.inputs["Color"], ctx)
        m.sheen_roughness = float(self.p.const_in(node, "Roughness", ctx))
        self.normal(m, _input(node, "Normal"), ctx)
        self.add(m, weight, core.CLOSURE_PRINCIPLED)

    def s_bsdf_glass(self, node, ctx, weight):
        m = core.material(transmission=1.0, flags=core.MAT_FULL_TRANSMISSION_TINT)
        color = constant(node.inputs["Color"], ctx)
        self.color(m, "base_color", node.inputs["Color"], ctx)
        if isinstance(color, tuple):
            m.specular_tint[:] = list(color[:3])
        self.scalar(m, "roughness", "roughness_reg", node.inputs["Roughness"], ctx)
        m.ior = float(self.p.const_in(node, "IOR", ctx))
        self.ignored(node, (("Thin Film", ("Thin Film Thickness",)),))
        self.normal(m, _input(node, "Normal"), ctx)
        self.add(m, weight, core.CLOSURE_PRINCIPLED)

    def s_emission(self, node, ctx, weight):
        m = core.material(base_color=(0.0, 0.0, 0.0), specular_ior_level=0.0)
        self.color(m, "emission_color", node.inputs["Color"], ctx)
        self.scalar(m, "emission_strength", "emission_strength_reg", node.inputs["Strength"], ctx)
        self.add(m, weight, core.CLOSURE_EMISSION)

    def s_bsdf_translucent(self, node, ctx, weight):
        m = core.material(specular_ior_level=0.0)
        self.color(m, "base_color", node.inputs["Color"], ctx)
        self.normal(m, _input(node, "Normal"), ctx)
        self.add(m, weight, core.CLOSURE_TRANSLUCENT)

    def s_bsdf_transparent(self, node, ctx, weight):
        m = core.material()
        self.color(m, "base_color", node.inputs["Color"], ctx)
        self.add(m, weight, core.CLOSURE_TRANSPARENT)

    def s_holdout(self, node, ctx, weight):
        self.add(core.material(), weight, core.CLOSURE_HOLDOUT)

    # Volume shaders (compile_volume), as Cycles' svm_node_principled_volume and the
    # Volume Scatter / Absorption nodes: extinction = scattering + absorption.

    def _density(self, node, ctx, weight):
        density = self.p.input(node.inputs["Density"], ctx, "float")
        if density.is_const:
            return self.mul(weight, C("float", max(density.const[0], 0.0)))
        return self.mul(weight, density)

    def _bound(self, w, color, scale=1.0):
        """Extinction bound of a volume closure of weight w and constant colour (or None)."""
        ok = w.is_const and isinstance(color, tuple)
        self.c.extinction_bounds.append(w.const[0] * scale * max(max(color[:3]), 0.0) if ok else None)

    def s_principled_volume(self, node, ctx, weight):
        w = dw = self._density(node, ctx, weight)  # dw: without the grid, for the bound
        # Grids of a Volume object (Cycles: attributes of these names, when found).
        attr = lambda name: node.inputs[name].default_value if name in node.inputs else ""
        dgrid, cgrid = self.p.grid(attr("Density Attribute")), self.p.grid(attr("Color Attribute"))
        gmax = 1.0
        if dgrid is not None:
            gmax = max(self.c.grids[attr("Density Attribute")][3], 0.0)
            w = self.mul(w, dgrid)
        scatter = core.material(specular_ior_level=0.0)
        if cgrid is not None:
            col = self.p.input(node.inputs["Color"], ctx, "color")
            scatter.base_color_reg = self.p.emit(OP_VMATH, a=self.p.reg(col), b=cgrid.reg,
                                                 i0=VECTOR_OPS.index("MULTIPLY"))
        else:
            self.color(scatter, "base_color", node.inputs["Color"], ctx)
        scatter.anisotropic = float(self.p.const_in(node, "Anisotropy", ctx))
        self.add(scatter, w, core.CLOSURE_VOLUME_SCATTER)
        color, absorb = constant(node.inputs["Color"], ctx), constant(node.inputs["Absorption Color"], ctx)
        if cgrid is None and isinstance(color, tuple) and isinstance(absorb, tuple):
            # (1 - colour) * (1 - sqrt(absorption colour)), both clamped at 0 (Cycles)
            a = core.material(specular_ior_level=0.0)
            a.base_color[:] = [max(1.0 - c, 0.0) * max(1.0 - math.sqrt(max(k, 0.0)), 0.0)
                               for c, k in zip(color[:3], absorb[:3])]
            self.add(a, w, core.CLOSURE_VOLUME_ABSORPTION)
            self._bound(dw, tuple(c + x for c, x in zip(color[:3], a.base_color[:3])), gmax)
        elif cgrid is not None and isinstance(absorb, tuple):
            # The colour times the grid's, then the same absorption from it in ops; extinction
            # (c + (1 - c) k, k <= 1) is at most max(c, 1).
            k = [max(1.0 - math.sqrt(max(x, 0.0)), 0.0) for x in absorb[:3]]
            vop = VECTOR_OPS.index
            one_minus = self.p.emit(OP_VMATH, a=-1, b=scatter.base_color_reg, i0=vop("SUBTRACT"), k=(1.0, 1.0, 1.0, 1.0))
            clamped = self.p.emit(OP_VMATH, a=one_minus, b=-1, i0=vop("MAXIMUM"), k=(0.0, 0.0, 0.0, 0.0))
            a = core.material(specular_ior_level=0.0)
            a.base_color_reg = self.p.emit(OP_VMATH, a=clamped, b=-1, i0=vop("MULTIPLY"), k=(*k, 0.0))
            self.add(a, w, core.CLOSURE_VOLUME_ABSORPTION)
            cmax = self.c.grids[attr("Color Attribute")][3]
            if isinstance(color, tuple):
                cmax *= max(max(color[:3]), 0.0)
            self._bound(dw, (max(cmax, 1.0),), gmax)
        else:
            self.warn("Principled Volume: Color or Absorption Color driven by nodes; absorption is left out")
            self.c.extinction_bounds.append(None)
        if "Emission Strength" in node.inputs:
            e = core.material(base_color=(0.0, 0.0, 0.0), specular_ior_level=0.0)
            self.color(e, "emission_color", node.inputs["Emission Color"], ctx)
            self.scalar(e, "emission_strength", "emission_strength_reg", node.inputs["Emission Strength"], ctx)
            if e.emission_strength_reg >= 0 or e.emission_strength > 0.0:
                self.add(e, weight, core.CLOSURE_EMISSION)
        self._blackbody(node, ctx, weight, attr("Temperature Attribute"))

    def _blackbody(self, node, ctx, weight, temperature_attr):
        """Principled Volume's blackbody emission (Cycles): the Temperature input times the
        temperature grid (clamped at 0) when there is one, Stefan-Boltzmann intensity mixed
        by Blackbody Intensity, times Blackbody Tint."""
        intensity = self.p.input(node.inputs["Blackbody Intensity"], ctx, "float")
        if intensity.is_const and intensity.const[0] <= 0.0:
            return
        T = self.p.input(node.inputs["Temperature"], ctx, "float")
        tgrid = self.p.grid(temperature_attr, stochastic=True)  # T^4: per voxel, as Cycles
        if tgrid is not None:
            if tgrid.kind != "float":
                tgrid = self.p.convert(tgrid, "float")
            g = Value("float", reg=self.p.emit(OP_MATH, a=tgrid.reg, b=-1, i0=MATH_OPS.index("MAXIMUM"),
                                               k=(0.0, 0.0, 0.0, 0.0)))
            T = self.mul(T, g)
        treg, tk = self.p.operand(T)
        ireg, ik = self.p.operand(intensity)
        reg = self.p.emit(OP_BLACKBODY, a=treg, b=ireg, i0=1,
                          k=(tk[0] if tk else 0.0, ik[0] if ik else 0.0, 0.0, 0.0))
        tint = self.p.input(node.inputs["Blackbody Tint"], ctx, "color")
        if not (tint.is_const and tuple(tint.const[:3]) == (1.0, 1.0, 1.0)):
            reg = self.p.emit(OP_VMATH, a=reg, b=self.p.reg(tint), i0=VECTOR_OPS.index("MULTIPLY"))
        e = core.material(base_color=(0.0, 0.0, 0.0), specular_ior_level=0.0)
        e.emission_color_reg = reg
        e.emission_strength = 1.0
        self.add(e, weight, core.CLOSURE_EMISSION)

    def s_volume_scatter(self, node, ctx, weight):
        m = core.material(specular_ior_level=0.0)
        self.color(m, "base_color", node.inputs["Color"], ctx)
        m.anisotropic = float(self.p.const_in(node, "Anisotropy", ctx))
        if getattr(node, "phase", "HENYEY_GREENSTEIN") != "HENYEY_GREENSTEIN":
            self.warn(f"Volume Scatter phase {node.phase} is rendered as Henyey-Greenstein")
        w = self._density(node, ctx, weight)
        self.add(m, w, core.CLOSURE_VOLUME_SCATTER)
        self._bound(w, constant(node.inputs["Color"], ctx))

    def s_volume_absorption(self, node, ctx, weight):
        color = constant(node.inputs["Color"], ctx)
        m = core.material(specular_ior_level=0.0)
        if isinstance(color, tuple):
            m.base_color[:] = [max(1.0 - c, 0.0) for c in color[:3]]
        else:
            self.warn("Volume Absorption: Color driven by nodes; its own value is used")
            m.base_color[:] = [max(1.0 - c, 0.0) for c in node.inputs["Color"].default_value[:3]]
        w = self._density(node, ctx, weight)
        self.add(m, w, core.CLOSURE_VOLUME_ABSORPTION)
        self._bound(w, tuple(m.base_color[:3]))


def _world_shader(p, sock, ctx):
    """Radiance of a world's shader socket as a colour value."""
    node, out, ctx = follow(sock, ctx)
    if node is None:
        return C("color", (0.0, 0.0, 0.0, 1.0))
    t = node.type
    if t in ("BACKGROUND", "EMISSION"):
        col = p.input(node.inputs["Color"], ctx, "color")
        strength = p.input(node.inputs["Strength"], ctx, "color")
        return Value("color", reg=p.emit(OP_VMATH, a=p.reg(col), b=p.reg(strength), c=-1,
                                         i0=VECTOR_OPS.index("MULTIPLY")))
    if t == "MIX_SHADER":
        fac = p.input(node.inputs["Fac"], ctx, "float")
        a, b = _world_shader(p, node.inputs[1], ctx), _world_shader(p, node.inputs[2], ctx)
        return Value("color", reg=p.emit(OP_MIX_FLOAT, a=p.reg(a), b=p.reg(b), c=p.reg(fac)))
    if t == "ADD_SHADER":
        a, b = _world_shader(p, node.inputs[0], ctx), _world_shader(p, node.inputs[1], ctx)
        return Value("color", reg=p.emit(OP_VMATH, a=p.reg(a), b=p.reg(b), c=-1, i0=VECTOR_OPS.index("ADD")))
    p.warn(f"{node.bl_label} is not a world shader (black)")
    return C("color", (0.0, 0.0, 0.0, 1.0))


@_compile_scope
def compile_world(compiler, world):
    """(ops, result register, uses Light Path) of a world's node tree, None if it has none."""
    out = _output_node(world.node_tree, "OUTPUT_WORLD") if world.node_tree is not None else None
    if out is None:
        return None
    p = Program(compiler, world.name)
    p.world = True
    holder = core.material()
    holder.base_color_reg = p.reg(_world_shader(p, out.inputs["Surface"], ()))
    p.allocate([holder])
    if p.overflow:
        p.warn(f"node program needs more than {NODE_REGISTERS} registers (magenta)")
        return None
    return p.ops, holder.base_color_reg, p.light_path


VOLUME_SHADERS = {"PRINCIPLED_VOLUME", "VOLUME_SCATTER", "VOLUME_ABSORPTION"}


@_compile_scope
def compile_volume(compiler, mat):
    """(closures, program ops) of a material's Volume output, or None without one
    (core.CLOSURE_VOLUME_* and emission closures; export.volume_for)."""
    out = _output_node(mat.node_tree, "OUTPUT_MATERIAL") if mat.node_tree else None
    if out is None or "Volume" not in out.inputs or not out.inputs["Volume"].is_linked:
        return None
    b = MaterialBuilder(compiler, mat)
    b.volume = True
    compiler.extinction_bounds = []
    # Cycles scales a Volume object's whole volume shader by its density scale.
    b.shader(out.inputs["Volume"], (), C("float", compiler.volume_density))
    b.p.allocate(b.closures)
    if b.p.overflow:
        b.warn(f"volume program needs more than {NODE_REGISTERS} registers")
        return None
    return b.closures, b.p.ops


DEFAULT_VOLUME = types.SimpleNamespace(name="Default Volume", node_tree=None)


@_compile_scope
def compile_default_volume(compiler):
    """A Volume object without a material, as in Cycles: Principled Volume at its defaults
    (colour 0.5, density 1 times the density grid, no absorption colour)."""
    b = MaterialBuilder(compiler, DEFAULT_VOLUME)
    b.volume = True
    compiler.extinction_bounds = []
    weight = C("float", compiler.volume_density)
    grid = b.p.grid("density")
    w = weight if grid is None else b.mul(weight, grid)
    scatter = core.material(specular_ior_level=0.0)
    scatter.base_color[:] = [0.5, 0.5, 0.5]
    b.add(scatter, w, core.CLOSURE_VOLUME_SCATTER)
    absorb = core.material(specular_ior_level=0.0)
    absorb.base_color[:] = [0.5, 0.5, 0.5]
    b.add(absorb, w, core.CLOSURE_VOLUME_ABSORPTION)
    b._bound(weight, (1.0,), max(compiler.grids["density"][3], 0.0) if grid is not None else 1.0)
    b.p.allocate(b.closures)
    return b.closures, b.p.ops


@_compile_scope
def compile_material(compiler, mat):
    """(closures, program ops, material flags) for a node material."""
    b = MaterialBuilder(compiler, mat)
    out = _output_node(mat.node_tree, "OUTPUT_MATERIAL")
    if out is None:
        return [core.diffuse(MAGENTA)], [], 0
    if not out.inputs["Surface"].is_linked and out.inputs["Volume"].is_linked:
        # A volume-only mesh has no surface in Cycles: rays pass its boundary untouched,
        # into the medium (export.volume_for).
        m = core.material(base_color=(1.0, 1.0, 1.0))
        m.closure = core.CLOSURE_TRANSPARENT
        return [m], [], core.MATERIAL_TRANSPARENT | core.MATERIAL_VOLUME_BOUNDARY
    b.shader(out.inputs["Surface"], (), C("float", 1.0))
    disp, disp_vector = b.displacement(out.inputs["Displacement"]) if "Displacement" in out.inputs else (None, None)
    if disp is not None and b.closures:
        b.closures[0].displace_reg = disp
    if disp_vector is not None and b.closures:
        b.closures[0].displace_vector_reg = disp_vector
    b.p.allocate(b.closures)
    if b.p.overflow:
        b.warn(f"node program needs more than {NODE_REGISTERS} registers (magenta)")
        return [core.diffuse(MAGENTA)], [], 0
    if not b.closures:
        # Cycles renders an empty or all-zero surface black.
        return [core.material(base_color=(0.0, 0.0, 0.0), specular_ior_level=0.0)], [], 0
    flags = 0
    if any(m.closure == core.CLOSURE_TRANSPARENT for m in b.closures):
        flags |= core.MATERIAL_TRANSPARENT
    if b.p.light_path:
        flags |= core.MATERIAL_LIGHT_PATH
    return b.closures, b.p.ops, flags
