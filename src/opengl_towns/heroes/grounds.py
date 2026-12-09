"""The outbuildings and grounds of the Sleeping Wyrm: the stable, the woodpile, the chopping place and the kitchen garden.

Each model is a function that draws into a :class:`~opengl_towns.frame.Frame` at its origin (on the ground, centred on
its footprint, +z the front, y up, metres) and reads ``frame.detail``: 0 draws everything, 1 about two fifths of the
triangles with nothing small, 2 a massing that reads from 100 m. :data:`GROUNDS` names them and :func:`grounds_model`
builds one at the three levels.

The shapes that repeat by the hundred (logs, cabbages, stakes, leaves) are templates stamped into the mesh a material
at a time by :class:`Stamps`, so a garden of a hundred thousand triangles is built in a few array operations.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from opengl_extrusions import Primitive

from opengl_towns.frame import Frame
from opengl_towns.heroes.model import Model, build_model
from opengl_towns.leafcards import card_uv
from opengl_towns.materials import MaterialLibrary
from opengl_towns.parts import EYE, beam
from opengl_towns.rng import Stream, hash_u64

__all__ = ['GROUNDS', 'Furnishing', 'Solid', 'Stamps', 'blade_solid', 'cylinder_solid', 'disc_solid', 'grounds_model', 'sphere_solid', 'yaw_axes']

Vec = Sequence[float] | np.ndarray
UP = np.array([0.0, 1.0, 0.0])

#: The seed every model of the grounds draws its variety from.
SEED = 0x57ee91


@dataclass(frozen=True)
class Furnishing:
    """A model of the grounds: how to draw it, how big it is (width, height, depth in metres) and what it holds."""

    name: str
    build: Callable[[Frame], None]
    size: tuple[float, float, float]
    notes: str


# ---------------------------------------------------------------------------------------------------------------------
# Templates and stamping
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Solid:
    """A template of unit size, stamped many times: positions, normals, tangents, texture coordinates, triangles.

    ``height`` runs 0 to 1 over the template's vertical extent and lets an instance shade its underside darker than its top.
    """

    positions: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    uvs: np.ndarray
    height: np.ndarray
    indices: np.ndarray

    @property
    def triangles(self) -> int:
        return len(self.indices) // 3


def _solid(positions: list, normals: list, tangents: list, uvs: list, height: list, indices: list) -> Solid:
    """A solid with every triangle turned to face the way its vertex normals point."""
    p = np.asarray(positions, dtype='f8')
    n = np.asarray(normals, dtype='f8')
    tri = np.asarray(indices, dtype='u4').reshape(-1, 3)
    face = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    agree = np.einsum('ij,ij->i', face, n[tri].sum(axis=1))
    tri = np.where((agree < 0)[:, None], tri[:, ::-1], tri)
    return Solid(p, n, np.asarray(tangents, dtype='f8'), np.asarray(uvs, dtype='f8'), np.asarray(height, dtype='f8'),
                 np.ascontiguousarray(tri.reshape(-1)))


@lru_cache(maxsize=None)
def cylinder_solid(sides: int = 8, top: float = 1.0, caps: str = 'both', smooth: bool = True) -> Solid:
    """A cylinder or cone frustum of radius 1 at y = 0 and ``top`` at y = 1.

    ``caps`` is ``'both'``, ``'top'``, ``'bottom'`` or ``'none'``; ``smooth`` shares one normal across each corner, as for a
    log, and ``False`` leaves the facets flat, as for a post.
    """
    p, n, t, uv, h, idx = [], [], [], [], [], []
    slope = 1.0 - top
    for k in range(sides):
        a0, a1 = 2 * math.pi * k / sides, 2 * math.pi * (k + 1) / sides
        mid = (a0 + a1) / 2
        base = len(p)
        for a, y, r, column in ((a0, 0.0, 1.0, 0), (a1, 0.0, 1.0, 1), (a1, 1.0, top, 1), (a0, 1.0, top, 0)):
            p.append((r * math.cos(a), y, r * math.sin(a)))
            angle = a if smooth else mid
            n.append((math.cos(angle), slope, math.sin(angle)))
            t.append((-math.sin(angle), 0.0, math.cos(angle)))
            uv.append(((k + column) * 2 * math.pi / sides, y))
            h.append(y)
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    for end, y, r, wanted in ((0, 0.0, 1.0, caps in ('both', 'bottom')), (1, 1.0, top, caps in ('both', 'top'))):
        if not wanted or r <= 1e-6:
            continue
        centre = len(p)
        p.append((0.0, y, 0.0))
        n.append((0.0, 1.0 if end else -1.0, 0.0))
        t.append((1.0, 0.0, 0.0))
        uv.append((0.0, 0.0))
        h.append(y)
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides
            p.append((r * math.cos(a), y, r * math.sin(a)))
            n.append((0.0, 1.0 if end else -1.0, 0.0))
            t.append((1.0, 0.0, 0.0))
            uv.append((r * math.cos(a), r * math.sin(a)))
            h.append(y)
        for k in range(sides):
            idx += [centre, centre + 1 + k, centre + 2 + k]
    return _solid(p, n, t, uv, h, idx)


@lru_cache(maxsize=None)
def sphere_solid(sides: int = 8, rings: int = 5) -> Solid:
    """A sphere of radius 1: ``rings`` bands of latitude, ``sides`` around."""
    p, n, t, uv, h, idx = [], [], [], [], [], []
    for r in range(rings + 1):
        phi = -math.pi / 2 + math.pi * r / rings
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides
            point = (math.cos(phi) * math.cos(a), math.sin(phi), math.cos(phi) * math.sin(a))
            p.append(point)
            n.append(point)
            t.append((-math.sin(a), 0.0, math.cos(a)))
            uv.append((a, phi + math.pi / 2))
            h.append((math.sin(phi) + 1.0) / 2.0)
    for r in range(rings):
        for k in range(sides):
            a = r * (sides + 1) + k
            idx += [a, a + 1, a + sides + 2, a, a + sides + 2, a + sides + 1]
    return _solid(p, n, t, uv, h, idx)


@lru_cache(maxsize=None)
def disc_solid(sides: int = 10) -> Solid:
    """A flat disc of radius 1 in the xz plane, facing +y: the cut end of a log, a lid, a pad."""
    p = [(0.0, 0.0, 0.0)] + [(math.cos(2 * math.pi * k / sides), 0.0, math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    idx = [i for k in range(sides) for i in (0, 1 + k, 1 + (k + 1) % sides)]
    return _solid(p, [(0.0, 1.0, 0.0)] * len(p), [(1.0, 0.0, 0.0)] * len(p), [(x, z) for x, _y, z in p], [0.0] * len(p), idx)


@lru_cache(maxsize=None)
def blade_solid(bend: float = 0.35, segments: int = 3, both: bool = True) -> Solid:
    """A leaf blade of height 1 and width 1 at its base, curving over by ``bend`` and tapering to a point; both faces when ``both``."""
    p, n, t, uv, h, idx = [], [], [], [], [], []
    for s in range(segments + 1):
        v = s / segments
        width = 0.5 * (1.0 - v) if s < segments else 0.0
        x, y = bend * v * v, v
        slope = math.hypot(1.0, 2 * bend * v)
        normal = (1.0 / slope, -2 * bend * v / slope, 0.0)
        for side in (-1.0, 1.0):
            p.append((x, y, side * width))
            n.append(normal)
            t.append((0.0, 0.0, 1.0))
            uv.append(((side + 1) / 2, v))
            h.append(v)
    for s in range(segments):
        a = s * 2
        idx += [a, a + 1, a + 3, a, a + 3, a + 2]
    solid = _solid(p, n, t, uv, h, idx)
    if not both:
        return solid
    back = solid.indices.reshape(-1, 3)[:, ::-1].reshape(-1) + len(solid.positions)
    return Solid(np.concatenate([solid.positions, solid.positions]), np.concatenate([solid.normals, -solid.normals]),
                 np.concatenate([solid.tangents, solid.tangents]), np.concatenate([solid.uvs, solid.uvs]),
                 np.concatenate([solid.height, solid.height]), np.concatenate([solid.indices, back]).astype('u4'))


def yaw_axes(yaw: float) -> np.ndarray:
    """The rows (along, up, out) of a box turned ``yaw`` radians about +y."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def basis(axis: Vec, roll: float = 0.0) -> np.ndarray:
    """A rotation that turns +y along ``axis`` and then rolls about it by ``roll`` radians (columns x', y', z')."""
    y = np.asarray(axis, dtype='f8')
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    reference = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    x = np.cross(reference, y)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    c, s = math.cos(roll), math.sin(roll)
    return np.stack([x * c + z * s, y, -x * s + z * c], axis=1)


def noise(stream: Stream) -> np.random.Generator:
    """A NumPy generator seeded from ``stream``, for the per-vertex variation a stream's scalar draws cannot give."""
    return np.random.default_rng(stream.integer(0, 2 ** 31 - 1))


class Stamps:
    """Instances of templates, collected per material and added to the mesh together when the block ends.

    Everything is given in the frame's local coordinates. The frame's warp and dirt colouring, where it has them, are applied to
    the instances as they are to the boxes and quads of the kit.
    """

    def __init__(self, frame: Frame) -> None:
        self.frame = frame
        self._items: dict[str, list[tuple[np.ndarray, ...]]] = {}
        self._count = 0

    def __enter__(self) -> Stamps:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.flush()

    def add(self, material: str, solid: Solid, position: Vec, *, scale: float | Vec = 1.0, axis: Vec = UP, roll: float = 0.0,
            colour: Vec | None = None, shade: tuple[float, float] = (1.0, 1.0), rotation: np.ndarray | None = None,
            wobble: np.random.Generator | None = None, wobble_amount: float = 0.0) -> None:
        """One instance of ``solid`` with its origin at ``position``, ``scale`` along its own x, y, z (a number for all three),
        its y along ``axis`` and turned ``roll`` about it; ``rotation`` gives the whole 3x3 turn instead.

        ``colour`` multiplies the material, ``shade`` darkens the base against the top, and ``wobble_amount`` moves each vertex
        radially by that share of the instance's size, drawn from ``wobble``.
        """
        s = np.broadcast_to(np.asarray(scale, dtype='f8'), (3,))
        turn = basis(axis, roll) if rotation is None else rotation
        local = solid.positions * s
        if wobble is not None and wobble_amount:
            local = local * (1.0 + wobble_amount * wobble.uniform(-1.0, 1.0, (len(local), 1)))
        positions = local @ turn.T + np.asarray(position, dtype='f8')
        normals = (solid.normals / s) @ turn.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        tangents = solid.tangents @ turn.T
        uvs = solid.uvs * np.array([(s[0] + s[2]) / 2.0, s[1]])
        factor = shade[0] + (shade[1] - shade[0]) * solid.height
        tint = np.ones(3) if colour is None else np.asarray(colour, dtype='f8')
        colours = factor[:, None] * tint[None, :]
        self._push(material, positions, normals, tangents, uvs, colours, solid.indices)

    def rod(self, material: str, a: Vec, b: Vec, r0: float, r1: float | None = None, *, sides: int = 6, caps: str = 'both',
            smooth: bool | None = None, colour: Vec | None = None, shade: tuple[float, float] = (1.0, 1.0), roll: float = 0.0,
            wobble: np.random.Generator | None = None, wobble_amount: float = 0.0) -> None:
        """A round rod or cone from ``a`` to ``b``, radius ``r0`` at ``a`` and ``r1`` at ``b``."""
        a_, b_ = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
        length = float(np.linalg.norm(b_ - a_))
        if length < 1e-5:
            return
        top = 1.0 if r1 is None else r1 / max(r0, 1e-9)
        solid = cylinder_solid(sides, round(top, 3), caps, sides > 6 if smooth is None else smooth)
        self.add(material, solid, a_, scale=(r0, length, r0), axis=b_ - a_, roll=roll, colour=colour, shade=shade, wobble=wobble,
                 wobble_amount=wobble_amount)

    def ball(self, material: str, centre: Vec, radii: float | Vec, *, sides: int = 8, rings: int = 5, yaw: float = 0.0,
             colour: Vec | None = None, shade: tuple[float, float] = (1.0, 1.0), tilt: Vec = UP) -> None:
        """An ellipsoid of the given radii (x, y, z) centred on ``centre``."""
        self.add(material, sphere_solid(sides, rings), centre, scale=radii, axis=tilt, roll=yaw, colour=colour, shade=shade)

    def card(self, clump: str, centre: Vec, width: float, height: float, rotation: np.ndarray | None = None, *,
             colour: Vec | None = None) -> None:
        """One alpha-masked card of ``width`` by ``height`` centred on ``centre``, in the plane of the rotation's x and y columns,
        carrying the leaf picture of ``clump`` (a name of :data:`~opengl_towns.leafcards.CLUMPS`); two triangles, visible from both sides."""
        turn = np.eye(3) if rotation is None else rotation
        corners = np.array([(-width / 2, -height / 2, 0.0), (width / 2, -height / 2, 0.0), (width / 2, height / 2, 0.0),
                            (-width / 2, height / 2, 0.0)]) @ turn.T + np.asarray(centre, dtype='f8')
        tint = np.ones(3) if colour is None else np.asarray(colour, dtype='f8')
        self._push('clump_' + clump, corners, np.tile(UP, (4, 1)), np.tile(turn[:, 0], (4, 1)), np.asarray(card_uv(clump)),
                   np.tile(tint, (4, 1)), np.array([0, 1, 2, 0, 2, 3], dtype='u4'))

    def cards(self, clump: str, centre: Vec, width: float, height: float, *, yaw: float = 0.0, count: int = 3,
              colour: Vec | None = None) -> None:
        """``count`` upright cards crossing at ``centre``, turned ``yaw`` radians."""
        for k in range(count):
            a = yaw + k * math.pi / count
            self.card(clump, centre, width, height, np.array([[math.cos(a), 0.0, -math.sin(a)], [0.0, 1.0, 0.0],
                                                              [math.sin(a), 0.0, math.cos(a)]]), colour=colour)

    def flat(self, clump: str, centre: Vec, size: float, *, yaw: float = 0.0, tilt: float = 0.0, colour: Vec | None = None) -> None:
        """One card lying nearly flat, ``size`` across, turned ``yaw`` and tipped ``tilt`` radians toward +x."""
        c, s = math.cos(yaw), math.sin(yaw)
        flat = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        tip = np.array([[math.cos(tilt), -math.sin(tilt), 0.0], [math.sin(tilt), math.cos(tilt), 0.0], [0.0, 0.0, 1.0]])
        self.card(clump, centre, size, size, np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) @ tip @ flat, colour=colour)

    def _push(self, material: str, positions: np.ndarray, normals: np.ndarray, tangents: np.ndarray, uvs: np.ndarray,
              colours: np.ndarray, indices: np.ndarray, cards: bool = False) -> None:
        self._items.setdefault(material, []).append((positions, normals, tangents, uvs, colours, indices))
        self._count += 1
        if self._count % 4096 == 0:
            self.flush()

    def flush(self) -> None:
        """Add what has been stamped to the mesh, one primitive for each material."""
        frame = self.frame
        mesh = frame.mesh
        for material, items in self._items.items():
            mat = mesh.materials[material]
            counts = np.cumsum([0] + [len(item[0]) for item in items])
            positions = np.concatenate([item[0] for item in items]) @ frame.rotation.T + frame.origin
            normals = np.concatenate([item[1] for item in items]) @ frame.rotation.T
            tangents = np.concatenate([item[2] for item in items]) @ frame.rotation.T
            uvs = np.concatenate([item[3] for item in items])
            colours = np.concatenate([item[4] for item in items])
            indices = np.concatenate([item[5].astype('u4') + np.uint32(offset) for item, offset in zip(items, counts)])
            if not material.startswith('clump_'):
                # a texture repeats every ``scale`` metres; the template's texture coordinates are in metres
                shifts = np.repeat(np.array([(hash_u64(SEED, material, i) % 1000) / 1000.0 for i in range(len(items))]),
                                   np.diff(counts))
                uvs = uvs / mat.scale + shifts[:, None]
            if mesh.warp is not None:
                positions = mesh.warp(positions)
            if mesh.color is not None:
                colours = colours * mesh.color(positions, mat)
            rgba = np.concatenate([np.clip(colours, 0.0, 1.0), np.ones((len(colours), 1))], axis=1)
            tangent4 = np.concatenate([tangents, np.ones((len(tangents), 1))], axis=1)
            mesh.add_primitive(material, Primitive({'POSITION': positions, 'NORMAL': normals, 'TEXCOORD_0': uvs,
                                                    'TANGENT': tangent4, 'COLOR_0': rgba}, indices))
        self._items = {}


def oriented_box(frame: Frame, material: str, base: Vec, size: Sequence[float], yaw: float = 0.0, **keywords: object) -> None:
    """A box of ``size`` (along, up, out) standing on ``base`` (the middle of its underside), turned ``yaw`` about +y."""
    axes = yaw_axes(yaw)
    origin = np.asarray(base, dtype='f8') - axes[0] * size[0] / 2 - axes[2] * size[2] / 2
    frame.box(material, origin, axes, size, **keywords)


def rod_between(frame: Frame, material: str, a: Vec, b: Vec, width: float, depth: float | None = None, **keywords: object) -> None:
    """A square-sectioned member from ``a`` to ``b``, ``width`` across and ``depth`` (default the same) the other way."""
    a_, b_ = np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')
    along = b_ - a_
    side = np.cross(along, UP) if abs(along[1]) < 0.95 * np.linalg.norm(along) else np.array([1.0, 0.0, 0.0])
    side = side / np.linalg.norm(side)
    out = np.cross(side, along / np.linalg.norm(along))
    beam(frame, material, a_, b_, width, depth if depth is not None else width, out, **keywords)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------------------------------
# The woodpile
# ---------------------------------------------------------------------------------------------------------------------

WOOD_RADIUS = (0.052, 0.088)
BARK = 'oak_weathered'
CUT = 'oak_mid'


def _log(stamps: Stamps, rng: np.random.Generator, stream: Stream, start: Vec, axis: Vec, radius: float, length: float, *,
         sides: int = 10, end: bool = True, bark: str = BARK) -> None:
    """A split log from ``start`` along ``axis``: bark a little out of round, and a pale cut end when ``end``."""
    toward = np.asarray(axis, dtype='f8')
    toward = toward / np.linalg.norm(toward)
    grey = stream.uniform(0.6, 0.95)
    stamps.add(bark, cylinder_solid(sides, 1.0, 'none', True), start, scale=(radius, length, radius), axis=toward,
               roll=stream.uniform(0.0, 6.28), colour=(grey, grey * 0.95, grey * 0.9), wobble=rng, wobble_amount=0.06)
    if end:
        light = stream.uniform(0.8, 1.0)
        stamps.add(CUT, disc_solid(sides), np.asarray(start, dtype='f8') + toward * (length + 0.002), scale=radius * 0.96,
                   axis=toward, roll=stream.uniform(0.0, 6.28), colour=(light, light * 0.96, light * 0.88))


def _woodpile_logs(frame: Frame, stamps: Stamps, stream: Stream) -> None:
    """The stack, two logs deep, 3.9 m long and fourteen rows high, each row set half a log across from the one below."""
    rng = noise(stream.child('shape'))
    detail = frame.detail
    half, z_back, length = 1.95, -1.05, 0.5
    for layer in (0, 1):
        if layer == 0 and detail > 0:
            continue
        z0 = z_back + layer * length
        for row in range(14):
            y = 0.09 + row * 0.123
            x = -half + (0.07 if row % 2 else 0.0)
            while x < half - 0.06:
                s = stream.child('log', layer, row, int(x * 100))
                radius = s.uniform(*WOOD_RADIUS)
                centre = x + radius
                x += 2 * radius + 0.01
                if layer == 1 and row >= 10 and centre < -1.0:
                    continue             # a corner of the stack has slumped, and its logs lie in front
                reach = length * s.uniform(0.93, 1.03) if layer == 1 else length
                if layer == 0:
                    _log(stamps, rng, s, (centre, y, z0), (0.0, 0.0, 1.0), radius, reach, sides=6, end=False)
                else:
                    _log(stamps, rng, s, (centre, y + s.uniform(-0.008, 0.008), z0), (s.uniform(-0.01, 0.01), 0.0, 1.0), radius,
                         reach, sides=10 if detail == 0 else 6)


def _woodpile_fallen(frame: Frame, stamps: Stamps, stream: Stream) -> None:
    """Logs that have come off the slumped corner and a few that were never stacked, lying in front of the pile."""
    rng = noise(stream.child('fallen'))
    spots = [(-1.45, 0.34, 1.2), (-1.2, 0.62, 0.3), (-0.95, 0.28, 1.9), (-1.6, 0.8, 0.8), (-0.6, 0.55, 1.5), (-1.75, 0.5, 0.05),
             (0.9, 0.5, 0.2), (1.35, 0.72, 0.9)]
    for k, (x, z, yaw) in enumerate(spots):
        s = stream.child('fallen', k)
        radius = s.uniform(0.055, 0.09)
        length = s.uniform(0.4, 0.55)
        a = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
        start = np.array([x, radius, z]) - a * length / 2
        _log(stamps, rng, s, start, a, radius, length, sides=10 if frame.detail == 0 else 6)
    for k in range(5):
        s = stream.child('lean', k)
        radius = s.uniform(0.06, 0.085)
        x = -1.9 + 0.07 * k
        _log(stamps, rng, s, (x, radius, 0.06 + 0.09 * (k % 2)), (0.0, 0.18, 1.0), radius, 0.46, sides=10)


def _bark_chips(stamps: Stamps, stream: Stream, centre: Vec, spread: tuple[float, float], count: int, name: str,
                scale: float = 1.0) -> None:
    """Flat chips of bark and wood on the ground round ``centre``."""
    for k in range(count):
        s = stream.child(name, k)
        size = s.uniform(0.012, 0.04) * scale
        angle, reach = s.uniform(0.0, 6.28), s.uniform(0.0, 1.0) ** 0.7
        x, z = centre[0] + math.cos(angle) * reach * spread[0], centre[2] + math.sin(angle) * reach * spread[1]
        tint = s.uniform(0.7, 1.0)
        material = s.choice((BARK, CUT, 'oak_dark'), (2.0, 3.0, 1.0))
        stamps.add(material, disc_solid(5), (x, 0.004 + s.uniform(0.0, 0.01), z), scale=(size * 1.6, 1.0, size),
                   axis=(s.uniform(-0.3, 0.3), 1.0, s.uniform(-0.3, 0.3)), roll=s.uniform(0.0, 6.28), colour=(tint, tint, tint))


def build_woodpile(frame: Frame) -> None:
    """Firewood stacked two logs deep under a lean-to of shakes, with logs fallen from the corner and chips on the ground."""
    stream = Stream(SEED, 'woodpile')
    detail = frame.detail
    with Stamps(frame) as stamps:
        if detail < 2:
            _woodpile_logs(frame, stamps, stream)
            if detail == 0:
                _woodpile_fallen(frame, stamps, stream)
                _bark_chips(stamps, stream, (-1.2, 0.0, 0.5), (1.3, 0.8), 60, 'chips')
                _bark_chips(stamps, stream, (0.4, 0.0, 0.7), (1.6, 0.5), 25, 'more-chips')
            for x in (-2.0, 2.0):
                for z in (-0.08, -1.0):
                    stamps.rod('oak_dark', (x, 0.0, z), (x + stream.child('stake', x, z).uniform(-0.02, 0.02), 1.95, z), 0.05, 0.04,
                               sides=6)
    if detail == 1:
        frame.box('oak_dark', np.array([-1.95, 0.0, -1.05]), EYE, (3.9, 1.7, 0.5), long_axis=0)
    if detail == 2:
        frame.box(BARK, np.array([-1.95, 0.0, -1.05]), EYE, (3.9, 1.8, 1.0), long_axis=0)
    _lean_to(frame, stream)


def _lean_to(frame: Frame, stream: Stream) -> None:
    """The posts, back wall, rafters and shake roof over the stack: 4.4 m long, 2.4 m deep, falling toward the front."""
    detail = frame.detail
    back_y, front_y = 2.38, 1.9
    z_back, z_front = -1.2, 1.2
    slope = math.atan2(back_y - front_y, z_front - z_back)
    c, s = math.cos(slope), math.sin(slope)
    for x in (-2.1, 2.1):
        beam(frame, 'oak_dark', np.array([x, 0.0, -1.1]), np.array([x, back_y - 0.1, -1.1]), 0.15, 0.15, np.array([0, 0, 1.0]))
        beam(frame, 'oak_dark', np.array([x, 0.0, 1.05]), np.array([x, front_y - 0.12, 1.05]), 0.14, 0.14, np.array([0, 0, 1.0]))
        beam(frame, 'oak_dark', np.array([x, back_y - 0.12, -1.1]), np.array([x, front_y - 0.14, 1.05]), 0.1, 0.12, np.array([1.0, 0, 0]))
    if detail > 1:
        frame.box('oak_dark', np.array([-2.2, 1.85, -1.2]), EYE, (4.4, 0.1, 2.4))
        return
    frame.box('oak_weathered', np.array([-2.1, 0.0, -1.18]), EYE, (4.2, back_y - 0.14, 0.06), long_axis=1)
    for z, y in ((-1.1, back_y - 0.12), (1.05, front_y - 0.12)):
        beam(frame, 'oak_dark', np.array([-2.15, y, z]), np.array([2.15, y, z]), 0.14, 0.12, UP)
    if detail == 0:
        for x in np.linspace(-1.9, 1.9, 6):
            beam(frame, 'oak_dark', np.array([x, back_y - 0.1, -1.18]), np.array([x, front_y - 0.12, 1.12]), 0.08, 0.1, np.array([1.0, 0, 0]))
    up = np.array([0.0, c, s])
    down = np.array([0.0, -s, c])
    axes = np.stack([np.array([1.0, 0.0, 0.0]), up, down])
    courses = 11 if detail == 0 else 3
    run = math.hypot(z_front - z_back, back_y - front_y) + 0.12
    step = run / courses
    for k in range(courses):
        origin = np.array([-2.2, back_y - 0.04, z_back - 0.02]) + down * (k * step) + up * (0.012 * k)
        frame.box('roof_planks', origin, axes, (4.4, 0.045, step * 1.35 if k < courses - 1 else step), long_axis=2 if detail == 0 else None,
                  faces='XyYzZ' if detail == 0 else 'yYZ')


# ---------------------------------------------------------------------------------------------------------------------
# The chopping place
# ---------------------------------------------------------------------------------------------------------------------

def _axe(frame: Frame, top: np.ndarray, stream: Stream) -> None:
    """An axe with its blade sunk in the block at ``top`` and its helve leaning out over the rim."""
    lean = 1.05
    toward = np.array([math.cos(0.6) * math.sin(lean), math.cos(lean), math.sin(0.6) * math.sin(lean)])
    side = np.cross(toward, UP)
    side /= np.linalg.norm(side)
    blade = np.cross(toward, side)
    foot = top + np.array([0.0, -0.035, 0.0])
    beam(frame, 'oak_mid', foot, foot + toward * 0.66, 0.034, 0.028, blade)
    axes = np.stack([side, toward, blade])
    frame.box('iron', foot - side * 0.02 - blade * 0.015, axes, (0.04, 0.085, 0.055))
    frame.box('iron', foot - side * 0.005 - blade * 0.015 - toward * 0.04, axes, (0.01, 0.11, 0.13))


def build_chopping_block(frame: Frame) -> None:
    """A stump with an axe in it and kindling beside, two unsplit rounds, a saw horse with a half-sawn log and a bucksaw, and chips."""
    stream = Stream(SEED, 'chopping_block')
    detail = frame.detail
    rng = noise(stream.child('shape'))
    stump = np.array([-0.12, 0.0, 0.2])
    top = 0.46
    sides = 12 if detail == 0 else 8
    with Stamps(frame) as stamps:
        stamps.add(BARK, cylinder_solid(sides, 0.78, 'none', True), stump, scale=(0.27, 0.12, 0.27), colour=(0.75, 0.72, 0.68),
                   wobble=rng, wobble_amount=0.05)
        stamps.add(BARK, cylinder_solid(sides, 1.0, 'none', True), stump + UP * 0.115, scale=(0.21, top - 0.115, 0.21), colour=(0.85, 0.8, 0.75),
                   wobble=rng, wobble_amount=0.04)
        stamps.add(CUT, disc_solid(sides), stump + UP * (top + 0.002), scale=0.205, colour=(0.78, 0.74, 0.68))
        if detail == 0:
            for k in range(7):
                s = stream.child('scar', k)
                a = s.uniform(0.0, math.pi)
                offset = np.array([s.uniform(-0.1, 0.1), 0.0, s.uniform(-0.1, 0.1)])
                stamps.add('oak_dark', disc_solid(4), stump + offset + UP * (top + 0.004), scale=(s.uniform(0.07, 0.15), 1.0, 0.007),
                           roll=a, colour=(0.8, 0.8, 0.8))
        rounds = ((0.52, -0.2, 0.3), (0.62, 0.06, 0.24))
        for k, (x, z, h) in enumerate(rounds[: 2 if detail < 2 else 2]):
            s = stream.child('round', k)
            stamps.add(BARK, cylinder_solid(sides, 1.0, 'none', True), (x, 0.0, z), scale=(0.15, h, 0.15), colour=(0.8, 0.77, 0.72),
                       wobble=rng, wobble_amount=0.05)
            stamps.add(CUT, disc_solid(sides), (x, h + 0.002, z), scale=0.145, colour=(0.85, 0.8, 0.72))
        if detail < 2:
            sticks = 30 if detail == 0 else 10
            for k in range(sticks):
                s = stream.child('kindling', k)
                length = s.uniform(0.2, 0.34)
                angle = s.uniform(0.0, 6.28)
                pile = s.uniform(0.0, 1.0) ** 0.8
                x = 0.34 + math.cos(angle) * pile * 0.2
                z = 0.38 + math.sin(angle) * pile * 0.17
                y = 0.025 + (1.0 - pile) * 0.07 + s.uniform(0.0, 0.03)
                yaw = s.uniform(0.0, 3.14)
                direction = np.array([math.cos(yaw), s.uniform(-0.15, 0.25), math.sin(yaw)])
                radius = s.uniform(0.013, 0.022)
                tone = s.uniform(0.8, 1.0)
                stamps.rod(CUT, (x, y, z), np.array([x, y, z]) + direction / np.linalg.norm(direction) * length, radius, radius * 0.9,
                           sides=5, colour=(tone, tone * 0.95, tone * 0.85), smooth=False)
        if detail == 0:
            _bark_chips(stamps, stream, (-0.05, 0.0, 0.25), (0.6, 0.5), 70, 'chips', scale=1.1)
            _bark_chips(stamps, stream, (-0.2, 0.0, -0.4), (0.5, 0.2), 25, 'dust', scale=0.6)
    _axe(frame, stump + UP * top + np.array([0.09, 0.0, -0.02]), stream)
    # the saw horse: two crossed pairs of legs and a stretcher
    base_x, base_z = -0.18, -0.38
    with Stamps(frame) as stamps:
        for x in (base_x - 0.32, base_x + 0.32):
            for sign in (-1, 1):
                stamps.rod('oak_dark', (x, 0.0, base_z + sign * 0.23), (x, 0.68, base_z - sign * 0.1), 0.027, 0.024, sides=5, smooth=False)
        stamps.rod('oak_dark', (base_x - 0.34, 0.3, base_z), (base_x + 0.34, 0.3, base_z), 0.02, sides=5, smooth=False)
        log_y = 0.72
        stamps.rod(BARK, (base_x - 0.5, log_y, base_z), (base_x + 0.5, log_y, base_z), 0.075, 0.07, sides=10, caps='none', colour=(0.85, 0.8, 0.75),
                   wobble=rng, wobble_amount=0.04)
        stamps.add(CUT, disc_solid(10), (base_x + 0.5, log_y, base_z), scale=0.072, axis=(1, 0, 0), colour=(0.85, 0.8, 0.72))
        stamps.add(CUT, disc_solid(10), (base_x - 0.5, log_y, base_z), scale=0.075, axis=(-1, 0, 0), colour=(0.85, 0.8, 0.72))
        if detail == 0:
            cut = base_x + 0.12
            stamps.add('plain_dark', disc_solid(4), (cut, log_y + 0.0, base_z), scale=(0.075, 1.0, 0.075), axis=(1, 0, 0))
            for blade_x in (cut,):
                stamps.rod('iron', (blade_x, log_y - 0.05, base_z - 0.3), (blade_x, log_y - 0.05, base_z + 0.3), 0.012, sides=4, smooth=False)
            for z in (base_z - 0.3, base_z + 0.3):
                stamps.rod('oak_mid', (cut, log_y - 0.05, z), (cut, log_y + 0.28, z + 0.0), 0.016, 0.013, sides=6)
            stamps.rod('oak_mid', (cut, log_y + 0.28, base_z - 0.3), (cut, log_y + 0.28, base_z + 0.3), 0.014, sides=6)
            stamps.rod('leather', (cut, log_y + 0.28, base_z - 0.06), (cut, log_y + 0.28, base_z + 0.06), 0.012, sides=5)


# ---------------------------------------------------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------------------------------------------------

GROUNDS: dict[str, Furnishing] = {f.name: f for f in (
    Furnishing('woodpile', build_woodpile, (4.4, 2.2, 2.4), 'firewood 4 m long and 1.8 m high under a lean-to of shakes'),
    Furnishing('chopping_block', build_chopping_block, (1.4, 1.0, 1.2), 'a stump with an axe, kindling, a saw horse and chips'),
)}


def grounds_model(library: MaterialLibrary, name: str) -> Model:
    """The model ``name`` of :data:`GROUNDS` at detail 0, 1 and 2."""
    return build_model(library, name, GROUNDS[name].build, levels=(0, 1, 2))
