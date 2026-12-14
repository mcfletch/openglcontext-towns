"""The outbuildings and grounds of the Wyvern's Nest: the stable, the woodpile, the chopping place and the kitchen garden.

Each model is a function that draws into a :class:`~openglcontext_towns.frame.Frame` at its origin (on the ground, centred on
its footprint, +z the front, y up, metres) and reads ``frame.detail``: 0 draws everything, 1 about two fifths of the
triangles with nothing small, 2 a massing that reads from 100 m. :data:`GROUNDS` names them and :func:`grounds_model`
builds one at the three levels.

The shapes that repeat by the hundred (logs, cabbages, stakes, leaves) are templates stamped into the mesh a material
at a time by :class:`Stamps`, so a garden of a hundred thousand triangles is built in a few array operations.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
from opengl_extrusions import Primitive

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.model import Model, build_model
from openglcontext_towns.leafcards import card_uv
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.parts import EYE, beam, gable_roof
from openglcontext_towns.rng import Stream, hash_u64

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


@cache
def cylinder_solid(sides: int = 8, top: float = 1.0, caps: str = 'both', smooth: bool = True) -> Solid:
    """A cylinder or cone frustum of radius 1 at y = 0 and ``top`` at y = 1.

    ``caps`` is ``'both'``, ``'top'``, ``'bottom'`` or ``'none'``; ``smooth`` shares one normal across each corner, as for a
    log, and ``False`` leaves the facets flat, as for a post.
    """
    p: list[Any] = []
    n: list[Any] = []
    t: list[Any] = []
    uv: list[Any] = []
    h: list[Any] = []
    idx: list[Any] = []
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


@cache
def sphere_solid(sides: int = 8, rings: int = 5) -> Solid:
    """A sphere of radius 1: ``rings`` bands of latitude, ``sides`` around."""
    p: list[Any] = []
    n: list[Any] = []
    t: list[Any] = []
    uv: list[Any] = []
    h: list[Any] = []
    idx: list[Any] = []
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


@cache
def disc_solid(sides: int = 10) -> Solid:
    """A flat disc of radius 1 in the xz plane, facing +y: the cut end of a log, a lid, a pad."""
    p = [(0.0, 0.0, 0.0)] + [(math.cos(2 * math.pi * k / sides), 0.0, math.sin(2 * math.pi * k / sides)) for k in range(sides)]
    idx = [i for k in range(sides) for i in (0, 1 + k, 1 + (k + 1) % sides)]
    return _solid(p, [(0.0, 1.0, 0.0)] * len(p), [(1.0, 0.0, 0.0)] * len(p), [(x, z) for x, _y, z in p], [0.0] * len(p), idx)


@cache
def blade_solid(bend: float = 0.35, segments: int = 3, both: bool = True) -> Solid:
    """A leaf blade of height 1 and width 1 at its base, curving over by ``bend`` and tapering to a point; both faces when ``both``."""
    p: list[Any] = []
    n: list[Any] = []
    t: list[Any] = []
    uv: list[Any] = []
    h: list[Any] = []
    idx: list[Any] = []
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
    """A rotation that turns +y along ``axis`` and then rolls about it by ``roll`` radians (columns x', y', z'); +y itself gives the identity."""
    y = np.asarray(axis, dtype='f8')
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    reference = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(y, reference)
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
            wobble: np.random.Generator | None = None, wobble_amount: float = 0.0, box_uv: bool = False) -> None:
        """One instance of ``solid`` with its origin at ``position``, ``scale`` along its own x, y, z (a number for all three),
        its y along ``axis`` and turned ``roll`` about it; ``rotation`` gives the whole 3x3 turn instead.

        ``colour`` multiplies the material, ``shade`` darkens the base against the top, and ``wobble_amount`` moves each vertex
        radially by that share of the instance's size, drawn from ``wobble``. ``box_uv`` maps the texture by projecting each
        face along its dominant axis in metres, which keeps a stretched block's picture undistorted; without it the template's
        own coordinates are scaled.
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
        if box_uv:
            scaled = solid.positions * s
            dominant = np.abs(solid.normals).argmax(axis=1)
            uvs = np.where((dominant == 0)[:, None], scaled[:, [2, 1]], np.where((dominant == 1)[:, None], scaled[:, [0, 2]], scaled[:, [0, 1]]))
        else:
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
        carrying the leaf picture of ``clump`` (a name of :data:`~openglcontext_towns.leafcards.CLUMPS`); two triangles, visible from both sides."""
        turn = np.eye(3) if rotation is None else rotation
        corners = np.array([(-width / 2, -height / 2, 0.0), (width / 2, -height / 2, 0.0), (width / 2, height / 2, 0.0),
                            (-width / 2, height / 2, 0.0)]) @ turn.T + np.asarray(centre, dtype='f8')
        tint = np.ones(3) if colour is None else np.asarray(colour, dtype='f8')
        # The engine flips the shading normal of a back face, which turns a card shaded as foliage dark from behind. Each card is
        # therefore two quads, 2 mm apart and wound opposite ways, so that every viewer sees a front face.
        out = turn[:, 2] * 0.002
        both = np.concatenate([corners + out, corners - out])
        uv = np.asarray(card_uv(clump))
        self._push('clump_' + clump, both, np.tile(UP, (8, 1)), np.tile(turn[:, 0], (8, 1)), np.concatenate([uv, uv]), np.tile(tint, (8, 1)),
                   np.array([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6], dtype='u4'))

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


def _faggots(stamps: Stamps, stream: Stream, detail: int) -> None:
    """Five bundles of kindling, each a sheaf of twigs 0.8 m long tied with two bands, leaning on the lean-to's front post."""
    for k in range(5):
        base = np.array([-1.72 + 0.17 * k, 0.0, 1.02 + 0.05 * (k % 2)])
        lean = np.array([0.0, 1.0, -0.22 - 0.03 * (k % 3)])
        lean = lean / np.linalg.norm(lean)
        side = np.array([1.0, 0.0, 0.0])
        sticks = 14 if detail == 0 else 3
        for j in range(sticks):
            t = stream.child('twig', k, j)
            a = t.uniform(0.0, 6.28)
            r = 0.045 * math.sqrt(t.uniform(0.0, 1.0))
            offset = side * math.cos(a) * r + np.cross(side, lean) * math.sin(a) * r
            stamps.rod(CUT, base + offset, base + offset + lean * t.uniform(0.7, 0.85), 0.012, 0.008, sides=4 if detail == 0 else 3, caps='none', smooth=False,
                       colour=tone(t, 0.75, 1.0, warm=0.1))
        if detail == 0:
            for h in (0.22, 0.52):
                stamps.rod('sack', base + lean * h - side * 0.058, base + lean * h + side * 0.058, 0.01, sides=4, caps='none', smooth=False)
                stamps.rod('sack', base + lean * h - np.cross(side, lean) * 0.058, base + lean * h + np.cross(side, lean) * 0.058, 0.01, sides=4, caps='none', smooth=False)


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
            _faggots(stamps, stream, detail)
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
    _shake_roof(frame, -2.2, 2.2, z_back, z_front, back_y, front_y, courses=11 if detail == 0 else 3)


def _shake_roof(frame: Frame, x0: float, x1: float, z_back: float, z_front: float, y_back: float, y_front: float, *, courses: int) -> None:
    """A single slope of overlapping courses of shakes from ``y_back`` at ``z_back`` down to ``y_front`` at ``z_front``."""
    detail = frame.detail
    slope = math.atan2(y_back - y_front, z_front - z_back)
    c, s = math.cos(slope), math.sin(slope)
    up, down = np.array([0.0, c, s]), np.array([0.0, -s, c])
    axes = np.stack([np.array([1.0, 0.0, 0.0]), up, down])
    run = math.hypot(z_front - z_back, y_back - y_front)
    step = run / courses
    for k in range(courses):
        origin = np.array([x0, y_back - 0.04, z_back]) + down * (k * step) + up * (0.012 * k)
        frame.box('roof_planks', origin, axes, (x1 - x0, 0.045, step * 1.3 if k < courses - 1 else step), long_axis=2 if detail == 0 else None,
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


def _chopping_massing(frame: Frame, stump: np.ndarray, top: float) -> None:
    """The stump, the rounds and the saw horse with its log as three blocks."""
    with Stamps(frame) as stamps:
        stamps.add(BARK, cylinder_solid(6, 1.0, 'top', False), stump, scale=(0.22, top, 0.22))
    frame.box(BARK, np.array([0.35, 0.0, -0.3]), EYE, (0.3, 0.28, 0.3))
    frame.box('oak_dark', np.array([-0.66, 0.0, -0.45]), EYE, (1.0, 0.8, 0.18), faces='xXyYzZ')


def build_chopping_block(frame: Frame) -> None:
    """A stump with an axe in it and kindling beside, two unsplit rounds, a saw horse with a half-sawn log and a bucksaw, and chips."""
    stream = Stream(SEED, 'chopping_block')
    detail = frame.detail
    rng = noise(stream.child('shape'))
    stump = np.array([-0.12, 0.0, 0.12])
    top = 0.46
    if detail == 2:
        _chopping_massing(frame, stump, top)
        return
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
        rounds = ((0.5, -0.2, 0.3), (0.56, 0.06, 0.24))
        for k, (x, z, h) in enumerate(rounds[: 2 if detail < 2 else 2]):
            s = stream.child('round', k)
            stamps.add(BARK, cylinder_solid(sides, 1.0, 'none', True), (x, 0.0, z), scale=(0.15, h, 0.15), colour=(0.8, 0.77, 0.72),
                       wobble=rng, wobble_amount=0.05)
            stamps.add(CUT, disc_solid(sides), (x, h + 0.002, z), scale=0.145, colour=(0.85, 0.8, 0.72))
        if detail < 2:
            sticks = 30 if detail == 0 else 10
            for k in range(sticks):
                s = stream.child('kindling', k)
                length = s.uniform(0.2, 0.3)
                angle = s.uniform(0.0, 6.28)
                pile = s.uniform(0.0, 1.0) ** 0.8
                x = 0.34 + math.cos(angle) * pile * 0.18
                z = 0.26 + math.sin(angle) * pile * 0.12
                y = 0.025 + (1.0 - pile) * 0.07 + s.uniform(0.0, 0.03)
                yaw = s.uniform(0.0, 3.14)
                direction = np.array([math.cos(yaw), s.uniform(-0.15, 0.25), math.sin(yaw)])
                radius = s.uniform(0.013, 0.022)
                tone = s.uniform(0.8, 1.0)
                stamps.rod(CUT, (x, y, z), np.array([x, y, z]) + direction / np.linalg.norm(direction) * length, radius, radius * 0.9,
                           sides=5, colour=(tone, tone * 0.95, tone * 0.85), smooth=False)
        if detail == 0:
            _bark_chips(stamps, stream, (-0.05, 0.0, 0.2), (0.55, 0.38), 70, 'chips', scale=1.1)
            _bark_chips(stamps, stream, (-0.2, 0.0, -0.4), (0.5, 0.14), 25, 'dust', scale=0.6)
    _axe(frame, stump + UP * top + np.array([0.09, 0.0, -0.02]), stream)
    # the saw horse: two crossed pairs of legs and a stretcher
    base_x, base_z = -0.18, -0.36
    with Stamps(frame) as stamps:
        for x in (base_x - 0.32, base_x + 0.32):
            for sign in (-1, 1):
                stamps.rod('oak_dark', (x, 0.0, base_z + sign * 0.19), (x, 0.68, base_z - sign * 0.09), 0.027, 0.024, sides=5, smooth=False)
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
                stamps.rod('iron', (blade_x, log_y - 0.05, base_z - 0.25), (blade_x, log_y - 0.05, base_z + 0.25), 0.012, sides=4, smooth=False)
            for z in (base_z - 0.25, base_z + 0.25):
                stamps.rod('oak_mid', (cut, log_y - 0.05, z), (cut, log_y + 0.28, z + 0.0), 0.016, 0.013, sides=6)
            stamps.rod('oak_mid', (cut, log_y + 0.28, base_z - 0.25), (cut, log_y + 0.28, base_z + 0.25), 0.014, sides=6)
            stamps.rod('leather', (cut, log_y + 0.28, base_z - 0.06), (cut, log_y + 0.28, base_z + 0.06), 0.012, sides=5)


# ---------------------------------------------------------------------------------------------------------------------
# The rest of the woodyard: a drying stack, unsplit rounds and a barrow of logs
# ---------------------------------------------------------------------------------------------------------------------

def build_drying_stack(frame: Frame) -> None:
    """Split logs laid crosswise in a square stack 1.3 m on a side and 1.3 m high on two sleepers, open to the wind, under a cap of bark slabs."""
    stream = Stream(SEED, 'drying_stack')
    detail = frame.detail
    rng = noise(stream.child('shape'))
    if detail == 2:
        frame.box(BARK, np.array([-0.65, 0.0, -0.65]), EYE, (1.3, 1.3, 1.3), faces='xXyYzZ')
        return
    layers = 15 if detail == 0 else 8
    pitch = 1.22 / layers
    with Stamps(frame) as stamps:
        for x in (-0.5, 0.5):
            stamps.rod('oak_dark', (x, 0.05, -0.75), (x, 0.05, 0.75), 0.06, sides=6, colour=(0.8, 0.78, 0.75))
        for layer in range(layers):
            y = 0.14 + layer * pitch
            along_x = layer % 2 == 0
            for k in range(4):
                s = stream.child('log', layer, k)
                radius = s.uniform(0.04, 0.062)
                offset = -0.55 + k * 0.37 + s.uniform(-0.03, 0.03)
                length = s.uniform(1.18, 1.3)
                tilt = s.uniform(-0.02, 0.02)
                if along_x:
                    start, axis = (-length / 2, y + s.uniform(0.0, 0.02), offset), (1.0, tilt, 0.0)
                else:
                    start, axis = (offset, y + s.uniform(0.0, 0.02), -length / 2), (0.0, tilt, 1.0)
                _log(stamps, rng, s, start, axis, radius, length, sides=8 if detail == 0 else 5)
        for k in range(5):
            s = stream.child('cap', k)
            x = -0.5 + k * 0.25
            stamps.add(BARK, cylinder_solid(6, 0.9, 'both', False), (x, 1.39, -0.7), scale=(0.13, 1.4, 0.03), axis=(0.0, 0.0, 1.0), roll=s.uniform(0.0, 3.0), colour=(0.7, 0.68, 0.64))
        if detail == 0:
            _bark_chips(stamps, stream, (0.0, 0.0, 0.0), (0.8, 0.8), 30, 'chips')


def build_round_logs(frame: Frame) -> None:
    """Fifteen unsplit rounds 2.4 m long, stacked in three courses of six, five and four on two skids, bark on and ends sawn, with a peavey leaning on them."""
    stream = Stream(SEED, 'round_logs')
    detail = frame.detail
    rng = noise(stream.child('shape'))
    if detail == 2:
        frame.box(BARK, np.array([-1.2, 0.0, -0.8]), EYE, (2.4, 0.85, 1.6), faces='xXyYzZ')
        return
    sides = 12 if detail == 0 else 6
    with Stamps(frame) as stamps:
        for x in (-1.0, 1.0):
            stamps.rod('oak_dark', (x, 0.05, -1.05), (x, 0.05, 1.05), 0.07, sides=6)
        rows = ((6, 0.0, 0.17), (5, 0.18 + 0.14, 0.17), (4, 0.18 + 0.14 + 0.28, 0.16))
        for course, (count, y, radius) in enumerate(rows):
            span = count * 2 * radius * 1.03
            for k in range(count):
                s = stream.child('round', course, k)
                r = radius * s.uniform(0.88, 1.08)
                z = -span / 2 + radius * 1.03 + k * 2 * radius * 1.03
                length = s.uniform(2.3, 2.5)
                _log(stamps, rng, s, (-length / 2 + s.uniform(-0.05, 0.05), y + r * 0.9, z), (1.0, 0.0, s.uniform(-0.01, 0.01)), r, length, sides=sides)
        if detail == 0:
            _bark_chips(stamps, stream, (0.0, 0.0, 0.0), (1.3, 1.0), 26, 'chips', scale=1.4)
            # the peavey: an ash handle with an iron spike and a hinged hook
            stamps.rod('oak_mid', (0.6, 0.6, 0.85), (1.1, 0.08, 1.1), 0.025, 0.022, sides=6)
            stamps.rod('iron', (1.1, 0.08, 1.1), (1.15, 0.0, 1.14), 0.014, 0.004, sides=5)
            stamps.rod('iron', (0.95, 0.25, 1.0), (0.92, 0.18, 0.88), 0.008, sides=4, caps='none')
    if detail == 1:
        for z in (-0.45, 0.45):
            frame.box(BARK, np.array([-1.2, 0.0, z - 0.45]), EYE, (2.4, 0.4, 0.9), faces='xXyYzZ')


def build_woodyard_barrow(frame: Frame) -> None:
    """A barrow loaded with split logs, handles up, standing where it was left."""
    stream = Stream(SEED, 'woodyard_barrow')
    detail = frame.detail
    rng = noise(stream.child('shape'))
    if detail == 2:
        frame.box('oak_weathered', np.array([-0.5, 0.3, -0.32]), EYE, (1.1, 0.5, 0.64), faces='xXyYzZ')
        return
    with Stamps(frame) as stamps:
        _wheelbarrow(frame, stamps, 0.0, 0.0, 0.0, stream.child('barrow'), load='logs')
        for layer in range(3):
            for k in range(5 - layer):
                s = stream.child('load', layer, k)
                radius = s.uniform(0.04, 0.06)
                z = -0.2 + layer * 0.06 + k * 0.1
                length = s.uniform(0.45, 0.52)
                if layer == 2 and detail > 0:
                    continue
                _log(stamps, rng, s, (-length / 2 + 0.02 + s.uniform(-0.02, 0.02), 0.44 + layer * 0.085, z), (1.0, 0.0, 0.0), radius, length, sides=8 if detail == 0 else 5)
        if detail == 0:
            _bark_chips(stamps, stream, (0.0, 0.0, 0.0), (0.7, 0.4), 16, 'chips')


# ---------------------------------------------------------------------------------------------------------------------
# The kitchen garden
# ---------------------------------------------------------------------------------------------------------------------

#: Half the garden's width and its depth, to the centre line of the fence.
HALF_WIDTH, DEPTH = 17.0, 26.0
#: Height of the soil in a raised bed and of the planks that edge it, metres.
SOIL, EDGE = 0.21, 0.30


@dataclass(frozen=True)
class Bed:
    """A raised bed: what grows in it and where it lies (x from ``x0`` to ``x1``, z from ``z0`` at the front back to ``z1``)."""

    name: str
    crop: str
    x0: float
    x1: float
    z0: float
    z1: float

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.z0 + self.z1) / 2


_COLUMNS = {'L1': (-5.3, -1.7), 'L2': (-9.8, -6.2), 'L3': (-14.3, -10.7), 'R1': (1.7, 5.3), 'R2': (6.2, 9.8), 'R3': (10.7, 14.3)}
_ROWS = {1: (-1.7, -7.4), 2: (-8.6, -14.4), 3: (-15.7, -21.5)}


def _bed(name: str, crop: str, column: str, row: int) -> Bed:
    return Bed(name, crop, *_COLUMNS[column], *_ROWS[row])


#: The fourteen raised beds; the gate is at the origin and the main path runs back along x = 0.
BEDS: tuple[Bed, ...] = (
    _bed('herbs', 'herb', 'L1', 1), _bed('lettuce', 'lettuce', 'L2', 1), _bed('strawberries', 'strawberry', 'R1', 1),
    _bed('carrots', 'carrot', 'R2', 1), _bed('runner beans', 'teepee', 'R3', 1),
    _bed('cabbages', 'cabbage', 'L1', 2), _bed('leeks', 'leek', 'L2', 2), _bed('beetroot', 'beetroot', 'R1', 2),
    _bed('late cabbages', 'cabbage', 'R2', 2),
    _bed('onions', 'onion', 'L1', 3), _bed('bean canes', 'cane', 'L2', 3), _bed('potatoes', 'potato', 'L3', 3),
    _bed('parsnips', 'carrot', 'R1', 3), _bed('winter leeks', 'leek', 'R2', 3),
)

#: Where the larger things stand: the pumpkin patch and cold frames, the potting corner, compost heap, shed and well.
PUMPKIN_PATCH = (-14.3, -10.7, -8.6, -14.4)
COLD_FRAMES = ((-12.5, -3.4), (-12.5, -6.0))
COMPOST = (11.8, -18.6)
SHED = (14.0, -24.3)
WELL = (0.0, -23.6)
SCARECROW = (-12.5, -18.6)
SKEP_BENCH = (-12.6, -24.5)


def splay(azimuth: float, tilt: float) -> np.ndarray:
    """A turn that leans +y by ``tilt`` radians toward ``azimuth`` (about +y) and points +x outward along the lean."""
    ca, sa, ct, st = math.cos(azimuth), math.sin(azimuth), math.cos(tilt), math.sin(tilt)
    y = np.array([st * ca, ct, st * sa])
    x = np.array([ct * ca, -st, ct * sa])
    return np.stack([x, y, np.cross(x, y)], axis=1)


def tone(stream: Stream, low: float = 0.78, high: float = 1.0, warm: float = 0.0) -> tuple[float, float, float]:
    """A grey multiplier between ``low`` and ``high``, shifted toward red and away from blue by ``warm``."""
    t = stream.uniform(low, high)
    return (min(1.0, t * (1.0 + warm)), t, t * (1.0 - warm))


@cache
def ribbed_solid(ribs: int = 10, rings: int = 6, depth: float = 0.07) -> Solid:
    """A sphere of radius 1 with ``ribs`` shallow grooves running from pole to pole: a pumpkin or a squash."""
    sides = ribs * 2
    p: list[Any] = []
    n: list[Any] = []
    t: list[Any] = []
    uv: list[Any] = []
    h: list[Any] = []
    idx: list[Any] = []
    for r in range(rings + 1):
        phi = -math.pi / 2 + math.pi * r / rings
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides
            groove = 1.0 - depth * (0.5 - 0.5 * math.cos(ribs * a)) * math.cos(phi)
            point = (math.cos(phi) * math.cos(a) * groove, math.sin(phi), math.cos(phi) * math.sin(a) * groove)
            p.append(point)
            n.append((math.cos(phi) * math.cos(a), math.sin(phi), math.cos(phi) * math.sin(a)))
            t.append((-math.sin(a), 0.0, math.cos(a)))
            uv.append((a, phi + math.pi / 2))
            h.append((math.sin(phi) + 1.0) / 2.0)
    for r in range(rings):
        for k in range(sides):
            a = r * (sides + 1) + k
            idx += [a, a + 1, a + sides + 2, a, a + sides + 2, a + sides + 1]
    return _solid(p, n, t, uv, h, idx)


def _rows(bed: Bed, pitch_x: float, pitch_z: float, stream: Stream, *, margin: float = 0.22, miss: float = 0.04) -> Iterator[tuple[float, float, int, Stream]]:
    """Planting places in rows along the bed: ``(x, z, row, stream)`` for each, the rows a little uneven and a few places empty."""
    width = bed.x1 - bed.x0 - 2 * margin
    length = bed.z0 - bed.z1 - 2 * margin
    rows = max(1, round(width / pitch_x))
    count = max(1, round(length / pitch_z))
    for row in range(rows):
        base = bed.x0 + margin + (row + 0.5) * width / rows
        r = stream.child('row', row)
        drift, wave = r.uniform(-0.07, 0.07), r.uniform(0.0, 6.28)
        for k in range(count):
            s = stream.child('plant', row, k)
            if s.chance(miss):
                continue
            z = bed.z0 - margin - (k + 0.5) * length / count + s.normal(0.0, pitch_z * 0.07)
            x = base + drift * math.sin(0.5 * (bed.z0 - z) + wave) + s.normal(0.0, pitch_x * 0.07)
            yield x, z, row, s


# --- the plants ----------------------------------------------------------------------------------------------------

def _cabbage(st: Stamps, at: Vec, s: Stream, grown: float) -> None:
    """A cabbage: a heart and a wrap of overlapping squashed balls in two greens, and a few loose outer leaves."""
    x, y, z = at
    r = 0.16 + 0.13 * grown
    heart = s.choice((('leaf_light', 0.85), ('leaf', 1.0)))
    st.ball(heart[0], (x, y + r * 0.55, z), (r * 0.62, r * 0.55, r * 0.62), sides=6, rings=3, colour=tone(s, 0.8, 1.0))
    turn = s.uniform(0.0, 6.28)
    for k in range(5 if grown > 0.45 else 3):
        a = turn + k * 2 * math.pi / (5 if grown > 0.45 else 3) + s.uniform(-0.3, 0.3)
        material = s.choice(('leaf', 'leaf_light', 'leaf_dark'), (3.0, 2.0, 2.0))
        d = r * s.uniform(0.38, 0.55)
        st.ball(material, (x + math.cos(a) * d, y + r * s.uniform(0.38, 0.55), z + math.sin(a) * d),
                (r * 0.58, r * s.uniform(0.42, 0.55), r * 0.58), sides=6, rings=3, yaw=a, colour=tone(s, 0.75, 1.0))
    for k in range(4):
        a = turn + 0.8 + k * math.pi / 2 + s.uniform(-0.3, 0.3)
        st.add('leaf_dark', blade_solid(0.5, 2, True), (x + math.cos(a) * r * 0.5, y + r * 0.12, z + math.sin(a) * r * 0.5),
               scale=(r * 1.2, r * 1.15, r * 1.25), rotation=splay(a, 1.15), colour=tone(s, 0.7, 1.0))


def _leek(st: Stamps, at: Vec, s: Stream) -> None:
    x, y, z = at
    height = s.uniform(0.17, 0.26)
    st.rod('flower_white', (x, y - 0.03, z), (x, y + height, z), 0.022, 0.026, sides=5, caps='none', colour=tone(s, 0.85, 1.0))
    base = s.uniform(0.0, 6.28)
    for k in range(5):
        a = base + k * 2 * math.pi / 5 + s.uniform(-0.3, 0.3)
        length = s.uniform(0.32, 0.5)
        st.add(s.choice(('leaf', 'leaf_dark', 'leaf_light'), (3.0, 2.0, 1.0)), blade_solid(0.3, 2, True), (x, y + height - 0.02, z),
               scale=(length, length, 0.07), rotation=splay(a, s.uniform(0.2, 0.5)), colour=tone(s, 0.7, 1.0))


def _onion(st: Stamps, at: Vec, s: Stream) -> None:
    x, y, z = at
    r = s.uniform(0.04, 0.07)
    st.ball('hay', (x, y + r * 0.35, z), (r, r * 0.8, r), sides=5, rings=2, colour=(1.0, s.uniform(0.7, 0.95), s.uniform(0.55, 0.9)))
    flop = s.chance(0.5)
    for k in range(3):
        a = s.uniform(0.0, 6.28)
        length = s.uniform(0.18, 0.3)
        material = 'hay' if flop and k else 'leaf_light'
        st.add(material, blade_solid(0.6 if flop else 0.25, 2, True), (x, y + r * 0.7, z), scale=(length, length, 0.03),
               rotation=splay(a, 1.0 if flop else s.uniform(0.15, 0.4)), colour=tone(s, 0.75, 1.0))


def _carrot(st: Stamps, at: Vec, s: Stream) -> None:
    x, y, z = at
    st.cards('leaf_light', (x, y + 0.12, z), 0.24, 0.26, yaw=s.uniform(0.0, 3.14), count=2, colour=tone(s, 0.8, 1.0))
    st.add('flower_yellow', disc_solid(5), (x, y + 0.012, z), scale=0.03, colour=(1.0, 0.5, 0.28))


def _beetroot(st: Stamps, at: Vec, s: Stream) -> None:
    x, y, z = at
    r = s.uniform(0.045, 0.07)
    st.ball('flower_pink', (x, y + r * 0.4, z), (r, r * 0.9, r), sides=5, rings=2, colour=(0.55, 0.16, 0.38))
    base = s.uniform(0.0, 6.28)
    for k in range(5):
        a = base + k * 2 * math.pi / 5 + s.uniform(-0.3, 0.3)
        length = s.uniform(0.22, 0.34)
        ruby = s.chance(0.55)
        st.add('flower_pink' if ruby else 'leaf_dark', blade_solid(0.4, 2, True), (x, y + r * 0.8, z), scale=(length, length, 0.1),
               rotation=splay(a, s.uniform(0.5, 0.9)), colour=(0.45, 0.18, 0.24) if ruby else tone(s, 0.8, 1.0))


def _lettuce(st: Stamps, at: Vec, s: Stream) -> None:
    x, y, z = at
    red = s.chance(0.25)
    base = s.uniform(0.0, 6.28)
    count = 6
    for k in range(count):
        a = base + k * 2 * math.pi / count
        st.add('flower_pink' if red else 'leaf_light', blade_solid(0.7, 2, True), (x, y + 0.01, z),
               scale=(s.uniform(0.11, 0.16), s.uniform(0.13, 0.18), 0.16), rotation=splay(a, 0.9 - 0.4 * (k % 2)),
               colour=(0.5, 0.2, 0.18) if red else tone(s, 0.65, 1.0))
    st.ball('leaf_light', (x, y + 0.06, z), (0.06, 0.06, 0.06), sides=5, rings=2, colour=tone(s, 0.8, 1.0))


def _strawberry(st: Stamps, at: Vec, s: Stream, berries: bool = True) -> None:
    x, y, z = at
    st.cards('leaf', (x, y + 0.06, z), 0.3, 0.12, yaw=s.uniform(0.0, 3.14), count=2, colour=tone(s, 0.8, 1.0))
    st.flat('leaf_light', (x, y + 0.1, z), 0.26, yaw=s.uniform(0.0, 6.28), colour=tone(s, 0.8, 1.0))
    if berries:
        for _ in range(s.integer(0, 3)):
            a = s.uniform(0.0, 6.28)
            d = s.uniform(0.05, 0.12)
            st.ball('flower_red', (x + math.cos(a) * d, y + 0.045, z + math.sin(a) * d), 0.02, sides=5, rings=3, colour=tone(s, 0.85, 1.0))
    if s.chance(0.25):
        st.ball('flower_white', (x + s.uniform(-0.06, 0.06), y + 0.1, z + s.uniform(-0.06, 0.06)), 0.015, sides=4, rings=2)


def _potato(st: Stamps, at: Vec, s: Stream) -> None:
    x, y, z = at
    st.cards('leaf', (x, y + 0.2, z), 0.5, 0.42, yaw=s.uniform(0.0, 3.14), count=2, colour=tone(s, 0.6, 0.85, warm=0.12))
    st.ball('leaf_dark', (x, y + 0.12, z), (0.18, 0.1, 0.18), sides=6, rings=3, colour=tone(s, 0.6, 0.85, warm=0.12))


def _teepee(st: Stamps, at: Vec, s: Stream, height: float = 1.8, poles: int = 4) -> None:
    """Bean poles lashed at the top with a ring of twine, vines of leaf cards climbing them, flowers and pods."""
    x, y, z = at
    apex = np.array([x + s.uniform(-0.03, 0.03), y + height, z + s.uniform(-0.03, 0.03)])
    turn = s.uniform(0.0, 6.28)
    for k in range(poles):
        a = turn + k * 2 * math.pi / poles
        foot = np.array([x + math.cos(a) * 0.62, y - 0.02, z + math.sin(a) * 0.62])
        st.rod('oak_dark', foot, apex + np.array([0.0, 0.05, 0.0]), 0.022, 0.017, sides=5, colour=tone(s, 0.75, 1.0))
        for j in range(9):
            t = 0.08 + j * 0.1 + s.uniform(-0.02, 0.02)
            point = foot + (apex - foot) * t
            side = s.uniform(-0.05, 0.05)
            st.cards('leaf' if j % 2 else 'leaf_light', point + np.array([side, 0.0, -side]), s.uniform(0.17, 0.26), s.uniform(0.18, 0.25),
                     yaw=s.uniform(0.0, 3.14), count=2, colour=tone(s, 0.75, 1.0))
            if j % 3 == 1:
                st.ball('flower_red', point + np.array([0.04, 0.04, 0.03]), 0.016, sides=4, rings=2)
            if j % 3 == 2:
                st.rod('leaf_light', point + np.array([0.02, -0.04, 0.0]), point + np.array([0.03, -0.2 - s.uniform(0.0, 0.1), 0.0]), 0.008, 0.007,
                       sides=3, caps='none', colour=tone(s, 0.8, 1.0))
    st.rod('sack', apex - np.array([0.0, 0.18, 0.0]) + np.array([0.06, 0.0, 0.0]), apex - np.array([0.0, 0.18, 0.0]) - np.array([0.06, 0.0, 0.0]),
           0.05, sides=6)


def _cane_row(st: Stamps, bed: Bed, stream: Stream) -> None:
    """A double row of canes crossed in pairs, a ridge cane across their crossings, and bean vines on them."""
    cx = (bed.x0 + bed.x1) / 2
    count = 9
    pitch = (bed.z0 - bed.z1 - 0.8) / (count - 1)
    for k in range(count):
        z = bed.z0 - 0.4 - k * pitch
        s = stream.child('cane', k)
        for side in (-1, 1):
            foot = np.array([cx + side * 0.7, SOIL - 0.02, z + s.uniform(-0.04, 0.04)])
            top = np.array([cx - side * 0.12, 1.9 + s.uniform(-0.08, 0.03), z + s.uniform(-0.04, 0.04)])
            st.rod('oak_mid', foot, top, 0.013, 0.01, sides=5, colour=tone(s, 0.8, 1.0))
            for j in range(6):
                t = 0.12 + j * 0.14 + s.uniform(-0.03, 0.03)
                point = foot + (top - foot) * t
                st.cards('leaf' if (j + k) % 2 else 'leaf_light', point, s.uniform(0.2, 0.3), s.uniform(0.2, 0.28), yaw=s.uniform(0, 3.14),
                         count=2, colour=tone(s, 0.7, 1.0, warm=0.05))
    st.rod('oak_mid', (cx, 1.82, bed.z0 - 0.2), (cx, 1.82, bed.z1 + 0.2), 0.016, sides=5)


# --- beds ----------------------------------------------------------------------------------------------------------

#: What each crop draws at detail 1 as masses: leaf material, height of the mass, rows to the metre of width, and a tint.
_MASSES: dict[str, tuple[str, float, float, tuple[float, float, float]]] = {
    'herb': ('leaf_light', 0.22, 2.0, (0.95, 0.95, 0.9)), 'lettuce': ('leaf_light', 0.14, 2.0, (1.0, 1.0, 1.0)),
    'strawberry': ('leaf', 0.14, 2.0, (1.0, 1.0, 1.0)), 'carrot': ('leaf_light', 0.22, 2.0, (0.9, 0.95, 0.9)),
    'cabbage': ('leaf', 0.32, 1.6, (0.95, 1.0, 0.95)), 'leek': ('leaf_dark', 0.45, 1.6, (1.0, 1.0, 1.0)),
    'beetroot': ('leaf_dark', 0.25, 1.8, (1.0, 0.8, 0.8)), 'onion': ('leaf_light', 0.3, 1.8, (0.95, 0.9, 0.7)),
    'potato': ('leaf', 0.4, 1.4, (0.8, 0.75, 0.55)), 'teepee': ('leaf', 0.3, 0.8, (1.0, 1.0, 1.0)),
    'cane': ('leaf', 0.3, 0.8, (1.0, 1.0, 1.0)),
}


def _bed_frame(frame: Frame, st: Stamps, bed: Bed, stream: Stream) -> None:
    """The plank edging, corner stakes and soil of one raised bed."""
    detail = frame.detail
    t = tone(stream.child('plank'), 0.72, 1.0)
    width, length = bed.x1 - bed.x0, bed.z0 - bed.z1
    frame.box('soil', np.array([bed.x0, 0.0, bed.z1]), EYE, (width, SOIL, length), faces='Y', color=(1.0, 1.0, 1.0))
    if detail == 2:
        return
    thickness = 0.045
    frame.box('oak_weathered', np.array([bed.x0 - thickness, 0.0, bed.z1 - thickness]), EYE, (thickness, EDGE, length + 2 * thickness),
              long_axis=2, color=t, faces='xXyYzZ' if detail == 0 else 'xXYzZ')
    frame.box('oak_weathered', np.array([bed.x1, 0.0, bed.z1 - thickness]), EYE, (thickness, EDGE, length + 2 * thickness), long_axis=2, color=t,
              faces='xXyYzZ' if detail == 0 else 'xXYzZ')
    for z in (bed.z1 - thickness, bed.z0):
        frame.box('oak_weathered', np.array([bed.x0, 0.0, z]), EYE, (width, EDGE, thickness), long_axis=0, color=t,
                  faces='xXYzZ' if detail == 0 else 'YzZ')
    if detail == 0:
        for x in (bed.x0 - thickness, bed.x1):
            for z in (bed.z1 - thickness, bed.z0):
                frame.box('oak_dark', np.array([x - 0.015, 0.0, z - 0.015]), EYE, (thickness + 0.03, EDGE + 0.06, thickness + 0.03), long_axis=1,
                          color=(0.85, 0.85, 0.85))
        # the soil is lifted into a ridge under each row of a row crop
        if bed.crop in ('cabbage', 'leek', 'carrot', 'beetroot', 'onion', 'lettuce', 'potato', 'strawberry'):
            rows = max(2, round((width - 0.4) / {'cabbage': 0.62, 'leek': 0.6, 'carrot': 0.45, 'beetroot': 0.5, 'onion': 0.42,
                                                  'lettuce': 0.45, 'potato': 0.75, 'strawberry': 0.6}[bed.crop]))
            for r in range(rows):
                x = bed.x0 + 0.22 + (r + 0.5) * (width - 0.44) / rows
                st.rod('soil', (x, SOIL - 0.02, bed.z1 + 0.05), (x, SOIL - 0.02, bed.z0 - 0.05), 0.1, 0.09, sides=5, caps='none',
                       colour=tone(stream.child('ridge', r), 0.8, 1.3))


def _bed_masses(st: Stamps, bed: Bed, stream: Stream) -> None:
    """A crop as a few squashed balls along each row: the medium level of detail."""
    material, height, density, colour = _MASSES[bed.crop]
    width, length = bed.x1 - bed.x0 - 0.4, bed.z0 - bed.z1 - 0.4
    rows = max(1, round(width * density / 2.0))
    count = max(2, round(length / 1.1))
    for r in range(rows):
        x = bed.x0 + 0.2 + (r + 0.5) * width / rows
        for k in range(count):
            s = stream.child('mass', r, k)
            z = bed.z0 - 0.2 - (k + 0.5) * length / count
            st.ball(material, (x + s.uniform(-0.05, 0.05), SOIL + height * 0.35, z), (width / rows * 0.5, height * 0.6, length / count * 0.48),
                    sides=6, rings=3, colour=tuple(c * s.uniform(0.8, 1.0) for c in colour))


def _plant_bed(frame: Frame, st: Stamps, bed: Bed, stream: Stream) -> None:
    """The crop of ``bed``, plant by plant."""
    crop = bed.crop
    y = SOIL
    if crop == 'cabbage':
        for x, z, _row, s in _rows(bed, 0.62, 0.62, stream):
            _cabbage(st, (x, y, z), s, s.uniform(0.15, 1.0))
    elif crop == 'leek':
        for x, z, _row, s in _rows(bed, 0.34, 0.36, stream, miss=0.08):
            _leek(st, (x, y, z), s)
    elif crop == 'onion':
        for x, z, _row, s in _rows(bed, 0.26, 0.25, stream, miss=0.08):
            _onion(st, (x, y, z), s)
    elif crop == 'carrot':
        for x, z, _row, s in _rows(bed, 0.22, 0.24, stream, miss=0.1):
            _carrot(st, (x, y, z), s)
    elif crop == 'beetroot':
        for x, z, _row, s in _rows(bed, 0.36, 0.32, stream, miss=0.07):
            _beetroot(st, (x, y, z), s)
    elif crop == 'lettuce':
        for x, z, _row, s in _rows(bed, 0.4, 0.4, stream, miss=0.05):
            _lettuce(st, (x, y, z), s)
    elif crop == 'strawberry':
        for x, z, _row, s in _rows(bed, 0.5, 0.42, stream):
            _strawberry(st, (x, y, z), s)
    elif crop == 'potato':
        for x, z, _row, s in _rows(bed, 0.72, 0.62, stream, miss=0.1):
            _potato(st, (x, y, z), s)
    elif crop == 'teepee':
        cx, cz = bed.centre
        for k, dz in enumerate((-1.9, 0.0, 1.9)):
            _teepee(st, (cx + stream.child('t', k).uniform(-0.2, 0.2), y, cz + dz), stream.child('teepee', k))
        for x, z, _row, s in _rows(Bed('', '', bed.x0, bed.x1, bed.z0, bed.z1), 0.7, 0.7, stream.child('under'), miss=0.5):
            _lettuce(st, (x, y, z), s)
    elif crop == 'cane':
        _cane_row(st, bed, stream)
    elif crop == 'herb':
        _herb_bed(frame, st, bed, stream)


def _herb_bed(frame: Frame, st: Stamps, bed: Bed, stream: Stream) -> None:
    """Mixed herbs and small flowers round a sundial on a flagged ring."""
    cx, cz = bed.centre
    blooms = ('flower_yellow', 'flower_pink', 'flower_white', 'flower_red')
    for x, z, _row, s in _rows(bed, 0.5, 0.5, stream, margin=0.2, miss=0.03):
        if math.hypot(x - cx, z - cz) < 0.85:
            continue
        kind = s.integer(0, 5)
        r = s.uniform(0.1, 0.17)
        if kind <= 1:                                     # sage and mint: low mounds of leaf
            st.ball('leaf_light' if kind else 'leaf', (x, SOIL + r * 0.3, z), (r * 1.2, r * 0.6, r * 1.2), sides=6, rings=3,
                    colour=tone(s, 0.65, 0.95, warm=-0.05 if kind else 0.0))
            st.cards('leaf_light', (x, SOIL + r * 0.6, z), r * 2.2, r * 1.3, yaw=s.uniform(0, 3), count=2, colour=tone(s, 0.7, 1.0))
        elif kind == 2:                                   # chives: upright blades with a pink head
            for _blade in range(6):
                a = s.uniform(0.0, 6.28)
                st.add('leaf', blade_solid(0.15, 2, True), (x, SOIL, z), scale=(0.3, 0.3, 0.025), rotation=splay(a, s.uniform(0.0, 0.3)),
                       colour=tone(s, 0.8, 1.0))
            st.cards('flower_pink', (x, SOIL + 0.33, z), 0.14, 0.1, count=2)
        else:                                             # flowers: a ball of leaf and a card of blossom
            bloom = blooms[(kind + _row) % 4]
            st.ball('leaf', (x, SOIL + r * 0.4, z), (r, r * 0.6, r), sides=6, rings=3, colour=tone(s, 0.7, 1.0))
            st.cards(bloom, (x, SOIL + r * 1.1, z), r * 2.6, r * 1.9, yaw=s.uniform(0, 3), count=2, colour=tone(s, 0.88, 1.0))
            st.flat(bloom, (x, SOIL + r * 1.9, z), r * 2.0, yaw=s.uniform(0, 6))
    st.add('flagstone', disc_solid(14), (cx, SOIL + 0.01, cz), scale=0.78)
    _sundial(frame, st, cx, cz)


def _sundial(frame: Frame, st: Stamps, x: float, z: float) -> None:
    """A stone pedestal under a brass dial and gnomon."""
    y = SOIL + 0.01
    st.rod('stone_warm', (x, y, z), (x, y + 0.12, z), 0.3, 0.26, sides=8, caps='top', smooth=False)
    st.rod('stone_warm', (x, y + 0.12, z), (x, y + 0.74, z), 0.15, 0.12, sides=8, caps='none', smooth=False)
    st.rod('stone_warm', (x, y + 0.74, z), (x, y + 0.8, z), 0.2, 0.2, sides=8, caps='top', smooth=False)
    st.add('brass', cylinder_solid(14, 1.0, 'top', False), (x, y + 0.8, z), scale=(0.24, 0.025, 0.24), axis=(0.0, 1.0, 0.12))
    top = np.array([x, y + 0.84, z])
    frame.polygon('brass', [top + np.array([0.0, 0.0, 0.0]), top + np.array([0.0, 0.0, 0.17]), top + np.array([0.0, 0.14, 0.0])])
    frame.polygon('brass', [top + np.array([0.0, 0.0, 0.0]), top + np.array([0.0, 0.14, 0.0]), top + np.array([0.0, 0.0, 0.17])])


def _pumpkin_patch(frame: Frame, st: Stamps, stream: Stream) -> None:
    """Ten pumpkins among vines and big leaves on a patch of turned earth."""
    x0, x1, z0, z1 = PUMPKIN_PATCH
    frame.quad('soil', (x0, 0.012, z0), (x1, 0.012, z0), (x1, 0.012, z1), (x0, 0.012, z1), cell=6.0)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    detail = frame.detail
    for k in range(10):
        s = stream.child('pumpkin', k)
        a = k * 2 * math.pi / 10 * 1.0 + s.uniform(-0.3, 0.3)
        d = 0.6 + (k % 3) * 0.55 + s.uniform(-0.15, 0.15)
        x, z = cx + math.cos(a) * d * 1.05, cz + math.sin(a) * d * 1.45
        r = s.uniform(0.2, 0.36) if k < 8 else 0.14
        ripe = k < 8
        colour = (1.0, s.uniform(0.46, 0.6), s.uniform(0.25, 0.38)) if ripe else (0.55, 0.9, 0.6)
        material = 'flower_yellow' if ripe else 'leaf_light'
        if detail == 2:
            continue
        sides = 10 if detail == 0 else 6
        st.add(material, ribbed_solid(sides if detail == 0 else 6, 6 if detail == 0 else 3, 0.08), (x, r * 0.78, z), scale=(r, r * 0.8, r),
               roll=s.uniform(0.0, 6.28), colour=colour, shade=(0.7, 1.0))
        st.rod('leaf_dark', (x, r * 1.5, z), (x + 0.03, r * 1.5 + 0.1, z + 0.02), 0.025, 0.018, sides=5, colour=(0.8, 0.75, 0.6))
    if detail == 2:
        return
    for k in range(6 if detail == 0 else 0):
        s = stream.child('vine', k)
        heading = k * 2 * math.pi / 6 + s.uniform(-0.3, 0.3)
        p = np.array([cx, 0.05, cz])
        for j in range(8):
            heading += s.uniform(-0.45, 0.45)
            q = p + np.array([math.cos(heading) * 0.42, s.uniform(-0.01, 0.03), math.sin(heading) * 0.42])
            q[0] = min(max(q[0], x0 + 0.15), x1 - 0.15)
            q[2] = min(max(q[2], z1 + 0.15), z0 - 0.15)
            st.rod('leaf_dark', p, q, 0.014, 0.012, sides=4, caps='none', colour=tone(s, 0.8, 1.0))
            if j % 2 == 0:
                st.cards('leaf', q + np.array([0.0, 0.3, 0.0]), s.uniform(0.5, 0.7), s.uniform(0.45, 0.6), yaw=s.uniform(0, 3), count=2,
                         colour=tone(s, 0.7, 1.0))
            st.flat('leaf_light', q + np.array([0.0, 0.17, 0.0]), s.uniform(0.5, 0.7), yaw=s.uniform(0, 6.28), tilt=s.uniform(-0.2, 0.2),
                    colour=tone(s, 0.75, 1.0))
            p = q
    if detail == 1:
        st.ball('leaf', (cx, 0.3, cz), (1.6, 0.35, 2.4), sides=8, rings=3, colour=(0.8, 0.9, 0.8))


# --- the fence, gate and paths --------------------------------------------------------------------------------------

def _fence_run(frame: Frame, st: Stamps, a: tuple[float, float], b: tuple[float, float], stream: Stream) -> None:
    """A wattle hurdle fence 1.2 m high from ``a`` to ``b`` (x, z): willow withies woven in and out between stakes."""
    detail = frame.detail
    p, q = np.array([a[0], 0.0, a[1]]), np.array([b[0], 0.0, b[1]])
    length = float(np.linalg.norm(q - p))
    along = (q - p) / length
    out = np.array([-along[2], 0.0, along[0]])
    if detail == 2:
        frame.box('oak_weathered', p - out * 0.04, np.stack([along, UP, out]), (length, 1.15, 0.08), long_axis=0, faces='xXyYzZ')
        return
    pitch = 0.6 if detail == 0 else 1.5
    count = max(1, round(length / pitch))
    rods = 10 if detail == 0 else 3
    heights = [0.1 + i * (0.98 / (rods - 1)) for i in range(rods)]
    stakes = [p + along * (length * k / count) for k in range(count + 1)]
    for k, base in enumerate(stakes):
        s = stream.child('stake', k)
        top = 1.2 + s.uniform(-0.05, 0.06)
        st.rod('oak_dark', base, base + UP * top + np.array([s.uniform(-0.015, 0.015), 0.0, s.uniform(-0.015, 0.015)]), 0.026, 0.02,
               sides=5 if detail == 0 else 4, caps='none', colour=tone(s, 0.75, 1.0))
    for i, height in enumerate(heights):
        for k in range(count):
            s = stream.child('withy', i, k)
            sign = 1.0 if (k + i) % 2 == 0 else -1.0
            a_ = stakes[k] + out * 0.042 * sign + UP * (height + s.uniform(-0.012, 0.012))
            b_ = stakes[k + 1] - out * 0.042 * sign + UP * (height + s.uniform(-0.012, 0.012))
            st.rod('oak_mid', a_, b_, 0.027 if detail == 0 else 0.03, sides=4, caps='none', smooth=False, colour=tone(s, 0.6, 0.95))


def _gate(frame: Frame) -> None:
    """A plank gate between two posts in the front fence, at the origin."""
    detail = frame.detail
    for x in (-0.95, 0.95):
        frame.box('oak_dark', np.array([x - 0.09, 0.0, -0.09]), EYE, (0.18, 1.55, 0.18), long_axis=1)
        if detail == 0:
            frame.box('oak_dark', np.array([x - 0.11, 1.55, -0.11]), EYE, (0.22, 0.05, 0.22))
    if detail == 2:
        frame.box('oak_weathered', np.array([-0.8, 0.12, -0.02]), EYE, (1.6, 1.0, 0.04), long_axis=1)
        return
    boards = 8
    w = 1.6 / boards
    for k in range(boards):
        s = Stream(SEED, 'gate', k)
        frame.box('oak_weathered', np.array([-0.8 + k * w + 0.004, 0.12 + s.uniform(0.0, 0.03), -0.02]), EYE,
                  (w - 0.008, 1.0 - s.uniform(0.0, 0.05), 0.035), long_axis=1, color=tone(s, 0.72, 1.0))
    for y in (0.24, 1.0):
        frame.box('oak_dark', np.array([-0.8, y, 0.015]), EYE, (1.6, 0.11, 0.04), long_axis=0)
    if detail == 0:
        a, b = np.array([-0.78, 0.3, 0.06]), np.array([0.78, 0.98, 0.06])
        beam(frame, 'oak_dark', a, b, 0.1, 0.035, UP + np.array([0.0, 0.0, 1.0]))
        for y in (0.24, 1.0):
            frame.box('iron', np.array([-0.95, y + 0.02, 0.0]), EYE, (0.55, 0.07, 0.014))
            frame.box('iron', np.array([-0.97, y + 0.015, -0.02]), EYE, (0.05, 0.08, 0.05))
        frame.box('iron', np.array([0.72, 0.62, 0.05]), EYE, (0.16, 0.04, 0.02))
        frame.box('iron', np.array([0.86, 0.6, 0.03]), EYE, (0.06, 0.09, 0.04))


def _paths(frame: Frame, stream: Stream) -> None:
    """The ground within the fence, the main path of boards, and two gravel cross paths."""
    detail = frame.detail
    frame.quad('grass', (-HALF_WIDTH, 0.0, 0.05), (HALF_WIDTH, 0.0, 0.05), (HALF_WIDTH, 0.0, -DEPTH), (-HALF_WIDTH, 0.0, -DEPTH), cell=12.0,
               color=(0.9, 0.9, 0.9))
    for z in (-8.0, -15.0):
        frame.quad('gravel', (-HALF_WIDTH + 0.4, 0.012, z + 0.5), (HALF_WIDTH - 0.4, 0.012, z + 0.5), (HALF_WIDTH - 0.4, 0.012, z - 0.5),
                   (-HALF_WIDTH + 0.4, 0.012, z - 0.5), cell=6.0, color=(0.9, 0.88, 0.82))
    end = -25.4
    if detail == 2:
        frame.box('oak_weathered', np.array([-0.6, 0.0, end]), EYE, (1.2, 0.04, -end + 0.1), long_axis=2, faces='Y')
        return
    frame.box('oak_dark', np.array([-0.62, 0.0, end]), EYE, (0.08, 0.05, -end + 0.1), long_axis=2)
    frame.box('oak_dark', np.array([0.54, 0.0, end]), EYE, (0.08, 0.05, -end + 0.1), long_axis=2)
    if detail == 1:
        frame.box('oak_weathered', np.array([-0.55, 0.0, end]), EYE, (1.1, 0.045, -end + 0.1), long_axis=2, faces='Y')
        return
    z = 0.1
    k = 0
    while z > end + 0.2:
        s = stream.child('board', k)
        w = s.uniform(0.17, 0.21)
        frame.box('oak_weathered', np.array([-0.55 + s.uniform(-0.01, 0.01), 0.0, z - w]), EYE, (1.1 + s.uniform(-0.02, 0.02), 0.04 + s.uniform(0.0, 0.012), w - 0.012),
                  long_axis=0, color=tone(s, 0.7, 1.0), faces='xXyYzZ')
        z -= w
        k += 1


# --- things in the garden -------------------------------------------------------------------------------------------

def _crow(st: Stamps, at: Vec, yaw: float, s: Stream) -> None:
    """A crow perched at ``at`` (its feet), facing ``yaw``."""
    x, y, z = at
    c, d = math.cos(yaw), math.sin(yaw)
    forward = np.array([c, 0.0, d])
    st.ball('plain_dark', (x, y + 0.09, z), (0.12, 0.065, 0.07), sides=6, rings=3, yaw=-yaw, tilt=(0.0, 1.0, 0.0), colour=(1.0, 1.0, 1.1))
    centre = np.array([x, y + 0.09, z])
    st.ball('plain_dark', centre + forward * 0.1 + UP * 0.05, 0.04, sides=6, rings=3, colour=(1.0, 1.0, 1.1))
    st.rod('iron', centre + forward * 0.13 + UP * 0.05, centre + forward * 0.2 + UP * 0.04, 0.014, 0.003, sides=4, caps='none')
    st.add('plain_dark', blade_solid(0.0, 1, True), centre - forward * 0.1, scale=(0.03, 0.14, 0.07),
           rotation=basis(-forward * 1.0 + UP * 0.25) @ np.eye(3))
    for side in (-1, 1):
        foot = np.array([x, y, z]) + np.array([-d, 0.0, c]) * 0.03 * side
        st.rod('iron', foot, foot + UP * 0.05, 0.006, sides=3, caps='none')


def _scarecrow(frame: Frame, st: Stamps, x: float, z: float, stream: Stream) -> None:
    """A scarecrow in a patched tunic and a straw hat on a pole and crossbar, stuffing at hem and cuffs, and two crows."""
    detail = frame.detail
    y0 = SOIL
    if detail == 2:
        st.rod('oak_dark', (x, y0, z), (x, y0 + 1.7, z), 0.04, sides=4)
        return
    s = stream.child('scarecrow')
    st.rod('oak_dark', (x, y0 - 0.05, z), (x, y0 + 1.72, z), 0.042, 0.034, sides=6, colour=(0.8, 0.8, 0.8))
    arm = y0 + 1.3
    st.rod('oak_dark', (x - 0.78, arm + 0.02, z), (x + 0.78, arm - 0.04, z), 0.03, sides=5)
    st.rod('wool_grey', (x - 0.6, arm, z), (x + 0.6, arm - 0.03, z), 0.075, 0.07, sides=8, caps='both', colour=(0.95, 0.95, 0.95))
    st.ball('wool_grey', (x, y0 + 1.12, z), (0.21, 0.3, 0.15), sides=8, rings=4, colour=(0.9, 0.9, 0.9))
    st.rod('wool_grey', (x, y0 + 0.74, z), (x, y0 + 0.98, z), 0.27, 0.22, sides=8, caps='none', colour=(0.9, 0.9, 0.9))
    st.rod('leather', (x, y0 + 0.96, z), (x, y0 + 1.0, z), 0.225, 0.225, sides=8, caps='none')
    for k, (px, py, colour, material) in enumerate(((0.07, 0.2, (1, 1, 1), 'wool_red'), (-0.09, -0.12, (1, 1, 1), 'linen'),
                                                     (0.1, -0.2, (0.9, 0.9, 0.9), 'wool_red'))):
        ps = stream.child('patch', k)
        frame.quad(material, (x + px - 0.05, y0 + 1.12 + py, z + 0.158), (x + px + 0.05, y0 + 1.12 + py, z + 0.158),
                   (x + px + 0.05, y0 + 1.12 + py + 0.1, z + 0.158), (x + px - 0.05, y0 + 1.12 + py + 0.1, z + 0.158), cell=2.0,
                   color=tuple(c * ps.uniform(0.9, 1.0) for c in colour))
    st.ball('sack', (x, y0 + 1.57, z), (0.125, 0.14, 0.12), sides=8, rings=4, colour=(1.0, 0.95, 0.85))
    for sx in (-0.045, 0.045):
        st.ball('plain_dark', (x + sx, y0 + 1.6, z + 0.108), 0.014, sides=4, rings=2)
    for k in range(5):
        st.ball('plain_dark', (x - 0.05 + k * 0.025, y0 + 1.53 - 0.008 * abs(k - 2), z + 0.11), 0.009, sides=4, rings=2)
    st.rod('sack', (x, y0 + 1.57, z + 0.12), (x, y0 + 1.56, z + 0.17), 0.025, 0.01, sides=4, caps='none')
    st.add('hay', cylinder_solid(12, 1.0, 'both', True), (x, y0 + 1.66, z), scale=(0.34, 0.025, 0.34), axis=(0.06, 1.0, 0.04), colour=(0.95, 0.9, 0.8))
    st.add('hay', cylinder_solid(10, 0.8, 'top', True), (x, y0 + 1.665, z), scale=(0.17, 0.17, 0.17), colour=(0.95, 0.9, 0.8))
    st.rod('wool_red', (x, y0 + 1.7, z), (x, y0 + 1.74, z), 0.176, 0.176, sides=10, caps='none')
    for k in range(34):
        s2 = stream.child('stuff', k)
        a = s2.uniform(0.0, 6.28)
        if k < 14:
            base = np.array([x + math.cos(a) * 0.23, y0 + 0.76, z + math.sin(a) * 0.19])
            tip = base + np.array([math.cos(a) * 0.05, -s2.uniform(0.1, 0.2), math.sin(a) * 0.05])
        else:
            end = -1 if k % 2 else 1
            base = np.array([x + end * 0.62, arm - 0.03, z + s2.uniform(-0.03, 0.03)])
            tip = base + np.array([end * s2.uniform(0.05, 0.14), s2.uniform(-0.12, 0.08), s2.uniform(-0.08, 0.08)])
        st.rod('hay', base, tip, 0.008, 0.004, sides=3, caps='none', colour=tone(s2, 0.8, 1.0))
    _crow(st, (x + 0.7, arm + 0.03, z), 0.9, s.child('a'))
    st.rod('oak_dark', (x + 1.25, y0 - 0.05, z + 0.4), (x + 1.25, y0 + 1.1, z + 0.4), 0.025, sides=5)
    _crow(st, (x + 1.25, y0 + 1.1, z + 0.4), 2.6, s.child('b'))


def _cold_frame(frame: Frame, st: Stamps, x: float, z: float, stream: Stream, open_lid: bool) -> None:
    """A timber box with a sloped glass lid, the lid propped open on one of the pair, seedlings inside."""
    detail = frame.detail
    w, d, hb, hf = 1.3, 2.2, 0.55, 0.32
    x0, x1, zb, zf = x - w / 2, x + w / 2, z - d / 2, z + d / 2
    if detail == 2:
        frame.box('oak_weathered', np.array([x0, 0.0, zb]), EYE, (w, hf + 0.1, d), long_axis=2)
        return
    frame.box('soil', np.array([x0, 0.0, zb]), EYE, (w, 0.12, d), faces='Y')
    frame.box('oak_weathered', np.array([x0, 0.0, zb]), EYE, (w, hb, 0.04), long_axis=0, faces='xXyYzZ')
    frame.box('oak_weathered', np.array([x0, 0.0, zf - 0.04]), EYE, (w, hf, 0.04), long_axis=0)
    for xs in (x0, x1):
        pts = [(xs, 0.0, zb), (xs, 0.0, zf), (xs, hf, zf), (xs, hb, zb)]
        frame.polygon('oak_weathered', pts, u_axis=np.array([0, 0, 1.0]))
        frame.polygon('oak_weathered', pts[::-1], u_axis=np.array([0, 0, 1.0]))
    hinge = np.array([0.0, hb + 0.01, zb + 0.01])
    length = math.hypot(d, hb - hf)
    rise = 0.65 if open_lid else -math.atan2(hb - hf, d)         # the lid's slope from the hinge: propped up, or falling to the front
    direction = np.array([0.0, math.sin(rise), math.cos(rise)])
    far = hinge + direction * length
    lid: list[np.ndarray] = [np.array([x0 - 0.03, hinge[1], hinge[2]]), np.array([x1 + 0.03, hinge[1], hinge[2]]),
           np.array([x1 + 0.03, far[1], far[2]]), np.array([x0 - 0.03, far[1], far[2]])]
    frame.quad('glass', lid[0], lid[1], lid[2], lid[3], cell=2.0)
    frame.quad('glass', lid[1], lid[0], lid[3], lid[2], cell=2.0)
    for a, b in ((lid[0], lid[3]), (lid[1], lid[2]), (lid[0], lid[1]), (lid[3], lid[2])):
        rod_between(frame, 'oak_dark', a + UP * 0.012, b + UP * 0.012, 0.045, 0.04)
    mid = (lid[0] + lid[1]) / 2, (lid[3] + lid[2]) / 2
    rod_between(frame, 'oak_dark', mid[0] + UP * 0.01, mid[1] + UP * 0.01, 0.03, 0.03)
    if open_lid:
        st.rod('oak_mid', (x0 + 0.12, hf + 0.05, z + 0.5), (x0 + 0.12, far[1] - 0.05, far[2] + 0.1), 0.015, sides=5)
    if detail == 0:
        for k in range(12):
            s = stream.child('seed', x, z, k)
            _lettuce(st, (x0 + 0.2 + s.uniform(0.0, w - 0.4), 0.12, zb + 0.2 + s.uniform(0.0, d - 0.4)), s)


def _compost(frame: Frame, st: Stamps, x: float, z: float, stream: Stream) -> None:
    """A three-sided plank bin with a heap of mixed stuff in it and a fork stuck in the top."""
    detail = frame.detail
    if detail == 2:
        st.ball('manure', (x, 0.3, z), (0.9, 0.45, 0.9), sides=6, rings=3)
        return
    w = 1.7
    for k in range(5):
        y = 0.05 + k * 0.17
        frame.box('oak_weathered', np.array([x - w / 2, y, z - w / 2]), EYE, (w, 0.15, 0.04), long_axis=0, color=tone(stream.child('b', k), 0.65, 0.9))
        frame.box('oak_weathered', np.array([x - w / 2, y, z - w / 2]), EYE, (0.04, 0.15, w), long_axis=2, color=tone(stream.child('c', k), 0.65, 0.9))
        frame.box('oak_weathered', np.array([x + w / 2 - 0.04, y, z - w / 2]), EYE, (0.04, 0.15, w), long_axis=2, color=tone(stream.child('d', k), 0.65, 0.9))
    for dx in (-w / 2, w / 2 - 0.08):
        for dz in (-w / 2, w / 2 - 0.08):
            frame.box('oak_dark', np.array([x + dx, 0.0, z + dz]), EYE, (0.08, 0.95, 0.08), long_axis=1)
    pieces = 100 if detail == 0 else 24
    for k in range(pieces):
        s = stream.child('bit', k)
        r = 0.78 * math.sqrt(s.uniform(0.0, 1.0))
        a = s.uniform(0.0, 6.28)
        top = 0.78 * (1.0 - (r / 0.8) ** 2) + 0.05
        px, pz = x + math.cos(a) * r * 0.9 * 1.0, z + math.sin(a) * r * 0.95
        py = 0.08 + top * s.uniform(0.55, 1.0)
        material = s.choice(('manure', 'hay', 'leaf_dark', 'soil', 'leaf_light', 'rubbish', 'sack'), (3.0, 2.0, 1.5, 2.0, 1.0, 1.0, 0.5))
        size = s.uniform(0.07, 0.15) if detail == 0 else s.uniform(0.2, 0.35)
        st.ball(material, (px, py, pz), (size, size * 0.6, size * s.uniform(0.8, 1.4)), sides=5, rings=2, yaw=s.uniform(0, 6), colour=tone(s, 0.7, 1.0))
    if detail == 0:
        for k in range(7):
            s = stream.child('cut', k)
            a = s.uniform(0.0, 6.28)
            r = s.uniform(0.0, 0.5)
            st.cards('leaf_dark', (x + math.cos(a) * r, 0.7 - r * 0.6 + 0.1, z + math.sin(a) * r), 0.3, 0.2, yaw=s.uniform(0, 3), count=2)
        base = np.array([x + 0.1, 0.62, z + 0.1])
        st.rod('oak_mid', base, base + np.array([0.06, 1.2, 0.08]) * 0.9, 0.018, 0.015, sides=5)
        for dx in (-0.06, 0.0, 0.06):
            st.rod('iron', base + np.array([dx, 0.0, 0.0]), base + np.array([dx, -0.25, 0.0]), 0.009, 0.004, sides=3, caps='none')
        st.rod('iron', base + np.array([-0.07, 0.0, 0.0]), base + np.array([0.07, 0.0, 0.0]), 0.012, sides=3, caps='none')


def _barrel(st: Stamps, x: float, z: float, radius: float, height: float, stream: Stream) -> None:
    """An open barrel of staves and iron hoops, filled with water to near the brim."""
    bands = ((0.0, 0.88), (0.3, 0.98), (0.55, 1.0), (0.8, 0.98), (1.0, 0.88))
    for (y0, r0), (y1, r1) in zip(bands, bands[1:]):
        st.rod('oak_mid', (x, y0 * height, z), (x, y1 * height, z), radius * r0, radius * r1, sides=10, caps='none', colour=tone(stream, 0.75, 0.95))
    for frac in (0.1, 0.45, 0.85):
        r = radius * (0.88 + 0.12 * math.sin(math.pi * frac)) * 1.03
        st.rod('iron', (x, frac * height - 0.02, z), (x, frac * height + 0.02, z), r, sides=10, caps='none')
    st.add('water', disc_solid(10), (x, height - 0.05, z), scale=radius * 0.84)


def _shed(frame: Frame, st: Stamps, x: float, z: float, stream: Stream) -> None:
    """A small plank tool shed with its door open, tools in it and against it, a gutter along the eave and a rain barrel under the spout."""
    detail = frame.detail
    w, d, hb, hf = 2.0, 1.5, 1.95, 1.65
    x0, x1, zb, zf = x - w / 2, x + w / 2, z - d / 2, z + d / 2
    if detail == 2:
        frame.box('oak_weathered', np.array([x0, 0.0, zb]), EYE, (w, hf, d), long_axis=1)
        frame.box('roof_planks', np.array([x0 - 0.15, hf, zb - 0.15]), EYE, (w + 0.3, 0.2, d + 0.3))
        return
    frame.box('oak_weathered', np.array([x0, 0.0, zb]), EYE, (w, hb, 0.05), long_axis=1)
    frame.box('oak_weathered', np.array([x0, 0.0, zf - 0.05]), EYE, (0.9, hf, 0.05), long_axis=1, color=(0.9, 0.9, 0.9))
    frame.box('oak_weathered', np.array([x0 + 0.9, 1.5, zf - 0.05]), EYE, (0.8, hf - 1.5, 0.05), long_axis=0)
    frame.box('oak_weathered', np.array([x1 - 0.3, 0.0, zf - 0.05]), EYE, (0.3, hf, 0.05), long_axis=1)
    frame.box('oak_dark', np.array([x0 + 0.9, 0.0, zf - 0.06]), EYE, (0.06, 1.55, 0.07), long_axis=1)
    frame.box('oak_dark', np.array([x1 - 0.36, 0.0, zf - 0.06]), EYE, (0.06, 1.55, 0.07), long_axis=1)
    for xs, outward in ((x0, -1.0), (x1, 1.0)):
        pts = [(xs, 0.0, zb), (xs, 0.0, zf), (xs, hf, zf), (xs, hb, zb)]
        frame.polygon('oak_weathered', pts if outward < 0 else pts[::-1], u_axis=np.array([0.0, 0.0, 1.0]))
        frame.polygon('oak_weathered', pts[::-1] if outward < 0 else pts, u_axis=np.array([0.0, 0.0, 1.0]))
    frame.box('oak_weathered', np.array([x0, 0.0, zb]), EYE, (0.05, 0.05, d), faces='Y')
    # the door, hung on the right and swung open
    hinge = np.array([x1 - 0.3, 0.0, zf - 0.02])
    open_angle = math.radians(72.0)
    along = np.array([-math.cos(open_angle), 0.0, math.sin(open_angle)])
    yaw = math.atan2(-along[2], along[0])
    oriented_box(frame, 'door_oak', hinge + along * 0.38, (0.76, 1.52, 0.045), yaw, long_axis=1)
    oriented_box(frame, 'oak_dark', hinge + along * 0.38 + np.array([along[2], 0.0, -along[0]]) * 0.04 + UP * 1.2, (0.76, 0.1, 0.04), yaw, long_axis=0)
    oriented_box(frame, 'oak_dark', hinge + along * 0.38 + np.array([along[2], 0.0, -along[0]]) * 0.04 + UP * 0.3, (0.76, 0.1, 0.04), yaw, long_axis=0)
    # the roof, falling to the front
    _shake_roof(frame, x0 - 0.2, x1 + 0.2, zb - 0.2, zf + 0.25, hb + 0.06, hf + 0.06, courses=5 if detail == 0 else 2)
    gutter_y = hf + 0.02
    st.rod('oak_dark', (x0 - 0.1, gutter_y - 0.02, zf + 0.27), (x1 + 0.1, gutter_y - 0.06, zf + 0.27), 0.05, sides=6)
    st.rod('iron', (x1 + 0.1, gutter_y - 0.06, zf + 0.27), (x1 + 0.1, 0.78, zf + 0.27), 0.022, sides=6, caps='none')
    _barrel(st, x1 + 0.1, zf + 0.27, 0.36, 0.9, stream.child('barrel'))
    if detail == 0:
        # tools: a spade and a hoe against the side, a rake inside the door
        st.rod('oak_mid', (x0 - 0.12, 0.0, zf - 0.35), (x0 - 0.12, 1.45, zf - 0.38), 0.02, sides=5)
        frame.box('iron', np.array([x0 - 0.2, 0.0, zf - 0.4]), EYE, (0.18, 0.28, 0.015))
        st.rod('oak_mid', (x0 - 0.12, 0.0, zf - 0.7), (x0 - 0.1, 1.5, zf - 0.72), 0.02, sides=5)
        frame.box('iron', np.array([x0 - 0.17, 1.4, zf - 0.76]), EYE, (0.14, 0.04, 0.16))
        st.rod('oak_mid', (x + 0.6, 0.0, zb + 0.1), (x + 0.5, 1.55, zb + 0.1), 0.02, sides=5)
        frame.box('iron', np.array([x + 0.25, 1.5, zb + 0.07]), EYE, (0.5, 0.04, 0.05))


def _skeps(frame: Frame, st: Stamps, x: float, z: float, stream: Stream) -> None:
    """A bench of three straw bee skeps, each in coiled bands with a low entrance."""
    detail = frame.detail
    if detail == 2:
        return
    frame.box('oak_dark', np.array([x - 0.9, 0.46, z - 0.2]), EYE, (1.8, 0.05, 0.4), long_axis=0)
    for dx in (-0.8, 0.8):
        for dz in (-0.14, 0.14):
            frame.box('oak_dark', np.array([x + dx - 0.035, 0.0, z + dz - 0.035]), EYE, (0.07, 0.47, 0.07), long_axis=1)
    if detail == 1:
        for k in range(3):
            st.ball('hay', (x - 0.55 + k * 0.55, 0.7, z), (0.2, 0.22, 0.2), sides=8, rings=3)
        return
    profile = ((0.0, 0.2), (0.07, 0.215), (0.14, 0.215), (0.21, 0.19), (0.27, 0.15), (0.32, 0.09), (0.355, 0.0))
    for k in range(3):
        cx = x - 0.55 + k * 0.55
        s = stream.child('skep', k)
        for band, ((y0, r0), (y1, r1)) in enumerate(zip(profile, profile[1:])):
            st.rod('hay', (cx, 0.51 + y0, z), (cx, 0.51 + y1, z), r0, r1, sides=10, caps='none' if r1 > 0 else 'none',
                   colour=tone(s.child(band), 0.65, 0.95) if band % 2 else (1.0, 0.92, 0.75))
        st.add('plain_dark', disc_solid(6), (cx, 0.56, z + 0.2), scale=(0.035, 1.0, 0.025), axis=(0.0, 0.0, 1.0), roll=0.0)
    st.rod('oak_dark', (x - 0.8, 0.51, z), (x - 0.8, 0.54, z), 0.07, sides=6)


def _well(frame: Frame, st: Stamps, x: float, z: float, stream: Stream) -> None:
    """A stone ring well with two posts, a windlass, a hooded roof and a bucket on its rope."""
    detail = frame.detail
    if detail == 2:
        st.rod('stone_rubble', (x, 0.0, z), (x, 0.85, z), 0.68, 0.64, sides=8, caps='top', smooth=False)
        frame.box('oak_dark', np.array([x - 0.8, 1.8, z - 0.5]), EYE, (1.6, 0.2, 1.0))
        return
    stones = 12
    for course in range(4):
        for k in range(stones):
            s = stream.child('stone', course, k)
            a = (k + 0.5 * (course % 2)) * 2 * math.pi / stones + s.uniform(-0.03, 0.03)
            r = 0.58 + s.uniform(-0.02, 0.025)
            width = 2 * math.pi * r / stones * 0.96
            axes = yaw_axes(math.pi / 2 - a)
            base = np.array([x + math.cos(a) * r, course * 0.2, z + math.sin(a) * r])
            frame.box('stone_rubble', base - axes[0] * width / 2 - axes[2] * 0.15, axes, (width, 0.2 - s.uniform(0.0, 0.015), 0.3 + s.uniform(0.0, 0.04)),
                      color=tone(s, 0.75, 1.0), long_axis=None)
    st.add('water', disc_solid(12), (x, 0.52, z), scale=0.44)
    for sx in (-0.82, 0.82):
        frame.box('oak_dark', np.array([x + sx - 0.07, 0.0, z - 0.07]), EYE, (0.14, 1.85, 0.14), long_axis=1)
    frame.box('oak_dark', np.array([x - 0.92, 1.8, z - 0.1]), EYE, (1.84, 0.12, 0.2), long_axis=0)
    st.rod('oak_mid', (x - 0.9, 1.42, z), (x + 0.9, 1.42, z), 0.06, 0.06, sides=8)
    st.rod('iron', (x + 0.9, 1.42, z), (x + 1.06, 1.42, z), 0.012, sides=4)
    st.rod('iron', (x + 1.06, 1.42, z), (x + 1.06, 1.2, z + 0.08), 0.012, sides=4)
    st.rod('sack', (x - 0.1, 1.42, z), (x - 0.1, 0.78, z), 0.012, sides=4, caps='none')
    st.rod('oak_dark', (x - 0.1, 0.5, z), (x - 0.1, 0.74, z), 0.13, 0.15, sides=8, caps='bottom', colour=(0.85, 0.85, 0.85))
    st.rod('iron', (x - 0.1, 0.55, z), (x - 0.1, 0.57, z), 0.137, sides=8, caps='none')
    st.rod('iron', (x - 0.1, 0.68, z), (x - 0.1, 0.7, z), 0.145, sides=8, caps='none')
    for side in (-1, 1):
        pts = [(x - 1.0, 1.9, z + side * 0.55), (x + 1.0, 1.9, z + side * 0.55), (x + 1.0, 2.12, z), (x - 1.0, 2.12, z)]
        frame.quad('roof_planks', *(pts if side > 0 else [pts[1], pts[0], pts[3], pts[2]]), cell=1.0)
        frame.quad('roof_planks', *([pts[1], pts[0], pts[3], pts[2]] if side > 0 else pts), cell=1.0)
    for sx in (-1.0, 1.0):
        frame.polygon('oak_dark', [(x + sx, 1.9, z - 0.55), (x + sx, 1.9, z + 0.55), (x + sx, 2.12, z)][::int(sx)], u_axis=np.array([0.0, 0.0, 1.0]))


def _wheelbarrow(frame: Frame, st: Stamps, x: float, z: float, yaw: float, stream: Stream, load: str = 'weeds') -> None:
    """A wooden barrow on an iron-shod wheel, loaded with weeds (``load='weeds'``) or empty for the caller to load (``'logs'``)."""
    detail = frame.detail
    if detail == 2:
        return
    axes = yaw_axes(yaw)
    c = np.array([x, 0.0, z])

    def at(a: float, y: float, b: float) -> np.ndarray:
        return c + axes[0] * a + axes[2] * b + UP * y

    oriented_box(frame, 'oak_weathered', at(0.0, 0.34, 0.0), (0.8, 0.04, 0.5), yaw, long_axis=0)
    for b in (-0.27, 0.27):
        oriented_box(frame, 'oak_weathered', at(0.0, 0.36, b), (0.9, 0.24, 0.035), yaw, long_axis=0)
    oriented_box(frame, 'oak_weathered', at(0.43, 0.36, 0.0), (0.035, 0.22, 0.58), yaw, long_axis=2)
    oriented_box(frame, 'oak_weathered', at(-0.45, 0.36, 0.0), (0.035, 0.2, 0.58), yaw, long_axis=2)
    st.add('oak_dark', cylinder_solid(12, 1.0, 'both', False), at(0.58, 0.22, -0.03), scale=(0.22, 0.05, 0.22), axis=axes[2], colour=(0.9, 0.9, 0.9))
    st.add('iron', cylinder_solid(12, 1.0, 'none', True), at(0.58, 0.22, -0.03), scale=(0.226, 0.055, 0.226), axis=axes[2])
    for b in (-0.22, 0.22):
        st.rod('oak_mid', at(0.5, 0.4, b), at(-0.7, 0.88, b * 1.1), 0.022, 0.026, sides=6)
        st.rod('oak_dark', at(-0.4, 0.38, b), at(-0.46, 0.0, b * 1.1), 0.025, sides=5)
    st.rod('iron', at(0.58, 0.22, -0.2), at(0.58, 0.22, 0.2), 0.012, sides=4, caps='none')
    if detail == 0 and load == 'weeds':
        for k in range(10):
            s = stream.child('weed', k)
            p = at(s.uniform(-0.3, 0.3), 0.42 + s.uniform(0.0, 0.1), s.uniform(-0.18, 0.18))
            st.ball(s.choice(('leaf', 'leaf_light', 'soil', 'hay')), p, (0.1, 0.06, 0.1), sides=5, rings=2, colour=tone(s, 0.7, 1.0))
        st.cards('leaf_dark', at(0.0, 0.56, 0.0), 0.5, 0.3, yaw=yaw, count=2)


def _watering_can(frame: Frame, st: Stamps, x: float, z: float, yaw: float, *, tipped: bool = False) -> None:
    """A copper watering can with a long spout, a rose and an arched handle."""
    detail = frame.detail
    if detail > 1:
        return
    axes = yaw_axes(yaw)
    c = np.array([x, 0.0, z])
    lift = 0.0 if not tipped else 0.1

    def at(a: float, y: float) -> np.ndarray:
        return c + axes[0] * a + UP * (y + lift)

    st.rod('copper', at(0.0, 0.0), at(0.0, 0.27), 0.115, 0.1, sides=12, caps='both', colour=(0.95, 0.9, 0.9))
    st.rod('copper', at(0.1, 0.06), at(0.4, 0.34), 0.026, 0.016, sides=8, caps='none')
    st.add('copper', cylinder_solid(10, 1.0, 'top', True), at(0.4, 0.34), scale=(0.045, 0.02, 0.045), axis=at(0.4, 0.34) - at(0.1, 0.06))
    for a, b in (((-0.11, 0.05), (-0.17, 0.2)), ((-0.17, 0.2), (-0.12, 0.3)), ((-0.12, 0.3), (-0.02, 0.29))):
        st.rod('copper', at(*a), at(*b), 0.011, sides=4, caps='none')


def _espalier(frame: Frame, st: Stamps, at: Vec, along: Vec, stream: Stream, fruit: str) -> None:
    """A fruit tree trained flat against the fence: a stem, three tiers of horizontal arms, spurs, leaf cards and fruit."""
    detail = frame.detail
    x, _, z = at
    a = np.asarray(along, dtype='f8')
    base = np.array([x, 0.0, z])
    if detail == 2:
        return
    if detail == 1:
        st.rod('oak_dark', base, base + UP * 1.5, 0.04, sides=4)
        st.ball('leaf', base + UP * 0.95, (0.65, 0.55, 0.15), sides=6, rings=3, yaw=-math.atan2(a[2], a[0]))
        return
    st.rod('oak_dark', base, base + UP * 1.2, 0.036, 0.026, sides=6, colour=tone(stream, 0.7, 0.9))
    for tier in range(3):
        y = 0.38 + tier * 0.3
        for side in (-1, 1):
            s = stream.child('arm', tier, side)
            reach = s.uniform(0.85, 1.25) - 0.1 * tier
            previous = base + UP * y
            for step in range(3):
                nxt = base + a * side * reach * (step + 1) / 3 + UP * (y + s.uniform(-0.03, 0.04))
                st.rod('oak_dark', previous, nxt, 0.02 - 0.003 * step, 0.017 - 0.003 * step, sides=5, caps='none', colour=tone(s, 0.7, 0.95))
                p = (previous + nxt) / 2
                st.cards('leaf' if step % 2 else 'leaf_light', p + UP * 0.02, 0.32, 0.26, yaw=math.atan2(a[2], a[0]) * -1 + 1.57, count=2,
                         colour=tone(s.child(step), 0.7, 1.0, warm=0.1 if tier == 0 else 0.0))
                if s.child('f', step).chance(0.7):
                    st.ball(fruit, p + np.array([0.0, -0.07, 0.07]) + a * s.uniform(-0.05, 0.05), 0.04, sides=6, rings=3,
                            colour=(1.0, s.uniform(0.7, 1.0), 0.8) if fruit == 'flower_red' else tone(s, 0.8, 1.0))
                previous = nxt


def _sunflower(st: Stamps, x: float, z: float, height: float, facing: Vec, s: Stream) -> None:
    """A sunflower in early autumn: a hairy stalk, big leaves, and a heavy head with a dark disc, nodding toward ``facing``."""
    stem = np.array([x, 0.0, z])
    lean = np.asarray(facing, dtype='f8') * s.uniform(0.04, 0.12)
    top = stem + UP * height + lean
    st.rod('leaf', stem, top, 0.024, 0.018, sides=5, caps='none', colour=tone(s, 0.7, 0.95))
    for k in range(6):
        t = 0.2 + k * 0.12
        a = s.uniform(0.0, 6.28)
        st.add('leaf', blade_solid(0.4, 2, True), stem + (top - stem) * t, scale=(0.4, 0.34, 0.2), rotation=splay(a, 1.15),
               colour=tone(s, 0.6, 0.9))
    head = top + UP * 0.02
    out = np.asarray(facing, dtype='f8')
    out = out / np.linalg.norm(out)
    normal = out * 0.8 + UP * 0.45
    r = s.uniform(0.11, 0.15)
    st.add('soil', cylinder_solid(14, 1.0, 'top', False), head, scale=(r, 0.035, r), axis=normal, colour=(1.3, 1.1, 0.9))
    turn = basis(normal, s.uniform(0, 6))
    for k in range(18):
        a = k * 2 * math.pi / 18
        st.add('flower_yellow', blade_solid(0.0, 1, True), head + turn @ np.array([math.cos(a) * r * 0.95, 0.012, math.sin(a) * r * 0.95]),
               scale=(r * 0.9, r * 0.75, r * 0.34), rotation=turn @ splay(a, 1.45), colour=tone(s, 0.85, 1.0, warm=0.0))
    st.add('leaf', cylinder_solid(10, 1.0, 'bottom', True), head - normal * 0.002, scale=(r * 1.02, 0.045, r * 1.02), axis=-normal * 1.0 + normal * 2.0,
           colour=tone(s, 0.5, 0.8))


def _tufts(st: Stamps, frame: Frame, stream: Stream) -> None:
    """Grass growing along the fence line and the path edges."""
    if frame.detail > 0:
        return
    spots = []
    for k in range(70):
        s = stream.child('tuft', k)
        side = k % 4
        if side == 0:
            spots.append((s.uniform(-16.6, 16.6), -0.5 - s.uniform(0.0, 0.25)))
        elif side == 1:
            spots.append((s.uniform(-16.6, 16.6), -25.5 + s.uniform(0.0, 0.25)))
        elif side == 2:
            spots.append((-16.6 + s.uniform(0.0, 0.25), s.uniform(-25.5, -0.5)))
        else:
            spots.append((16.6 - s.uniform(0.0, 0.25), s.uniform(-25.5, -0.5)))
    for k, (x, z) in enumerate(spots):
        s = stream.child('tufts', k)
        st.cards(s.choice(('leaf_light', 'leaf', 'leaf_light')), (x, 0.11, z), s.uniform(0.25, 0.4), s.uniform(0.2, 0.32), yaw=s.uniform(0, 3), count=2,
                 colour=tone(s, 0.7, 1.0, warm=0.1))


def build_garden(frame: Frame) -> None:
    """A fenced vegetable garden in early autumn: fourteen raised beds, cold frames, a pumpkin patch and the things a gardener keeps."""
    detail = frame.detail
    stream = Stream(SEED, 'garden')
    _paths(frame, stream.child('paths'))
    _gate(frame)
    with Stamps(frame) as st:
        fence = stream.child('fence')
        corners = ((-HALF_WIDTH, 0.0), (-0.95, 0.0)), ((0.95, 0.0), (HALF_WIDTH, 0.0)), ((HALF_WIDTH, 0.0), (HALF_WIDTH, -DEPTH)), \
            ((HALF_WIDTH, -DEPTH), (-HALF_WIDTH, -DEPTH)), ((-HALF_WIDTH, -DEPTH), (-HALF_WIDTH, 0.0))
        for k, (a, b) in enumerate(corners):
            _fence_run(frame, st, a, b, fence.child(k))
        for k, bed in enumerate(BEDS):
            _bed_frame(frame, st, bed, stream.child('bed', k))
            if detail == 0:
                _plant_bed(frame, st, bed, stream.child('plants', k))
            elif detail == 1:
                if bed.crop == 'teepee':
                    for j, dz in enumerate((-1.9, 0.0, 1.9)):
                        _teepee(st, (bed.centre[0], SOIL, bed.centre[1] + dz), stream.child('teepee', k, j))
                elif bed.crop == 'cane':
                    _cane_row(st, bed, stream.child('cane'))
                else:
                    _bed_masses(st, bed, stream.child('mass', k))
        _pumpkin_patch(frame, st, stream.child('pumpkins'))
        for k, (x, z) in enumerate(COLD_FRAMES):
            _cold_frame(frame, st, x, z, stream.child('frame', k), open_lid=k == 1)
        _scarecrow(frame, st, *SCARECROW, stream.child('scarecrow'))
        _compost(frame, st, *COMPOST, stream.child('compost'))
        _shed(frame, st, *SHED, stream.child('shed'))
        _skeps(frame, st, *SKEP_BENCH, stream.child('skeps'))
        _well(frame, st, *WELL, stream.child('well'))
        _wheelbarrow(frame, st, 12.6, -11.4, 0.5, stream.child('barrow'))
        _watering_can(frame, st, 11.4, -12.6, 0.3)
        _watering_can(frame, st, 13.5, -10.7, 2.2, tipped=True)
        for k, (x, z, along) in enumerate(((-14.4, -25.35, (1.0, 0.0, 0.0)), (-10.3, -25.35, (1.0, 0.0, 0.0)), (-7.0, -25.35, (1.0, 0.0, 0.0)),
                                           (6.0, -25.35, (1.0, 0.0, 0.0)), (9.0, -25.35, (1.0, 0.0, 0.0)))):
            _espalier(frame, st, (x, 0.0, z), along, stream.child('espalier', k), 'flower_red' if k % 2 else 'flower_yellow')
        if detail < 2:
            for k in range(13 if detail == 0 else 6):
                s = stream.child('sunflower', k)
                right = k < 9
                x = 16.2 if right else -16.2
                z = -2.5 - (k if right else k - 9) * (2.2 if right else 2.6) + s.uniform(-0.3, 0.3)
                _sunflower(st, x, z, s.uniform(1.55, 1.9), (-1.0 if right else 1.0, 0.0, s.uniform(-0.3, 0.3)), s)
        _tufts(st, frame, stream.child('tufts'))


# ---------------------------------------------------------------------------------------------------------------------
# The back court: a washing line, a hen coop and a kennel
# ---------------------------------------------------------------------------------------------------------------------

def _hen(st: Stamps, at: Vec, yaw: float, s: Stream) -> None:
    """A hen standing at ``at`` facing ``yaw``: body, tail, wings, head with comb and beak, legs."""
    x, y, z = at
    forward = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    side = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    plumage = s.choice(('hay', 'copper', 'sack', 'linen', 'leather'), (3.0, 2.0, 2.0, 1.0, 1.0))
    c = np.array([x, y + 0.17, z])
    st.ball(plumage, c, (0.15, 0.11, 0.1), sides=7, rings=4, yaw=yaw, colour=tone(s, 0.75, 1.0))
    st.add(plumage, blade_solid(0.4, 2, True), c - forward * 0.12 + UP * 0.03, scale=(0.08, 0.17, 0.09), rotation=basis(-forward * 0.6 + UP * 0.8),
           colour=tone(s, 0.6, 0.9))
    head = c + forward * 0.13 + UP * 0.11
    st.ball(plumage, head, 0.04, sides=6, rings=3, colour=tone(s, 0.75, 1.0))
    st.ball('flower_red', head + UP * 0.04, (0.012, 0.025, 0.02), sides=4, rings=2)
    st.rod('flower_yellow', head + forward * 0.03, head + forward * 0.07, 0.01, 0.002, sides=4, caps='none')
    for k in (-1, 1):
        foot = np.array([x, y, z]) + side * 0.04 * k
        st.rod('flower_yellow', foot, foot + UP * 0.09, 0.006, sides=3, caps='none')


def build_hen_coop(frame: Frame) -> None:
    """A plank hen house on legs with a ramp and a nest box, shake roof, and a wattle run with four hens."""
    stream = Stream(SEED, 'hen_coop')
    detail = frame.detail
    hut = (-1.2, 0.1, -0.7, 0.7)
    x0, x1, z0, z1 = hut
    if detail == 2:
        frame.box('oak_weathered', np.array([x0, 0.3, z0]), EYE, (x1 - x0, 0.9, z1 - z0))
        frame.box('roof_planks', np.array([x0 - 0.1, 1.2, z0 - 0.15]), EYE, (x1 - x0 + 0.2, 0.5, z1 - z0 + 0.3))
        frame.box('oak_mid', np.array([0.15, 0.0, z0]), EYE, (1.05, 0.9, z1 - z0), faces='Y')
        return
    with Stamps(frame) as st:
        for x in (x0 + 0.08, x1 - 0.08):
            for z in (z0 + 0.08, z1 - 0.08):
                st.rod('oak_dark', (x, 0.0, z), (x, 0.4, z), 0.045, 0.04, sides=5, caps='none')
        frame.box('oak_weathered', np.array([x0, 0.36, z0]), EYE, (x1 - x0, 0.06, z1 - z0), long_axis=0)
        for k in range(8 if detail == 0 else 3):
            w = (x1 - x0) / (8 if detail == 0 else 3)
            tint = tone(stream.child('b', k), 0.7, 1.0)
            frame.box('oak_weathered', np.array([x0 + k * w + 0.004, 0.42, z1 - 0.05]), EYE, (w - 0.008, 0.78, 0.04), long_axis=1, color=tint)
            frame.box('oak_weathered', np.array([x0 + k * w + 0.004, 0.42, z0]), EYE, (w - 0.008, 0.78, 0.04), long_axis=1, color=tint)
        for xs in (x0, x1 - 0.04):
            frame.box('oak_weathered', np.array([xs, 0.42, z0]), EYE, (0.04, 0.78, z1 - z0), long_axis=1)
        frame.box('oak_dark', np.array([x0 + 0.5, 0.42, z1 - 0.07]), EYE, (0.32, 0.4, 0.03), faces='xXYz')
        frame.box('plain_dark', np.array([x0 + 0.52, 0.45, z1 - 0.045]), EYE, (0.28, 0.34, 0.01), faces='Z')
        gable_roof(frame, tile='roof_planks', edge='oak_dark', x0=x0, x1=x1, z_back=z0, z_front=z1, y_eave=1.2, ridge_axis='x', pitch=24.0,
                   eave_over=0.18, gable_over=0.14, thick=0.05, cell=0.8)
        # the ramp and the nest box
        # a run of stakes and woven withies, 1 m high
        run = (x1, x1 + 1.1, z0, z1)
        corners = [(run[0], run[2]), (run[1], run[2]), (run[1], run[3]), (run[0], run[3])]
        for (ax, az), (bx, bz) in ((corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[3])):
            length = math.hypot(bx - ax, bz - az)
            count = max(2, round(length / 0.4))
            for k in range(count + 1):
                t = k / count
                st.rod('oak_dark', (ax + (bx - ax) * t, 0.0, az + (bz - az) * t), (ax + (bx - ax) * t, 1.0, az + (bz - az) * t), 0.022, 0.018, sides=4, caps='none')
            if detail == 0:
                for i in range(7):
                    for k in range(count):
                        a_, b_ = k / count, (k + 1) / count
                        sign = 1.0 if (k + i) % 2 == 0 else -1.0
                        out = np.array([-(bz - az), 0.0, bx - ax]) / length * 0.03 * sign
                        st.rod('oak_mid', np.array([ax + (bx - ax) * a_, 0.1 + i * 0.14, az + (bz - az) * a_]) + out,
                               np.array([ax + (bx - ax) * b_, 0.1 + i * 0.14, az + (bz - az) * b_]) - out, 0.016, sides=4, caps='none', smooth=False)
        if detail == 0:
            for k in range(4):
                s = stream.child('hen', k)
                _hen(st, (x1 + 0.25 + s.uniform(0.0, 0.7), 0.0, s.uniform(z0 + 0.2, z1 - 0.2)), s.uniform(0.0, 6.28), s)
            for k in range(20):
                s = stream.child('straw', k)
                st.add('hay', disc_solid(4), (x1 + 0.1 + s.uniform(0.0, 1.0), 0.01 + 0.001 * k, s.uniform(z0 + 0.1, z1 - 0.1)), scale=(s.uniform(0.08, 0.18), 1.0, 0.012),
                       roll=s.uniform(0, 3), colour=tone(s, 0.7, 1.0))


def _dog(st: Stamps, at: Vec, yaw: float, s: Stream) -> None:
    """A dog asleep on its side at ``at``, nose toward ``yaw``: body, chest, head, ears, four legs and a tail."""
    x, y, z = at
    forward = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    side = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    coat = s.choice(('sack', 'leather', 'hay'))
    base = np.array([x, y, z])
    st.ball(coat, base + UP * 0.12, (0.3, 0.12, 0.14), sides=8, rings=4, yaw=yaw, colour=tone(s, 0.8, 1.0))
    st.ball(coat, base + forward * 0.22 + UP * 0.14, (0.13, 0.12, 0.12), sides=7, rings=4, colour=tone(s, 0.8, 1.0))
    head = base + forward * 0.38 + UP * 0.09
    st.ball(coat, head, (0.1, 0.07, 0.07), sides=7, rings=4, yaw=yaw, colour=tone(s, 0.8, 1.0))
    st.ball('plain_dark', head + forward * 0.09 + UP * 0.01, 0.022, sides=5, rings=3)
    for k in (-1, 1):
        st.ball('leather', head - forward * 0.03 + side * 0.06 * k + UP * 0.03, (0.04, 0.07, 0.025), sides=5, rings=3, colour=(0.8, 0.8, 0.8))
        st.rod(coat, base + forward * 0.16 + side * 0.09 * k + UP * 0.05, base + forward * (0.3 - 0.35 * (k > 0)) + side * 0.13 * k + UP * 0.03, 0.03, 0.022,
               sides=5, caps='top', colour=tone(s, 0.8, 1.0))
    st.rod(coat, base - forward * 0.28 + UP * 0.1, base - forward * 0.5 + side * 0.12 + UP * 0.05, 0.03, 0.012, sides=5, caps='none')


def build_kennel(frame: Frame) -> None:
    """A plank dog kennel with a gabled shake roof, a chain and a bowl."""
    stream = Stream(SEED, 'kennel')
    detail = frame.detail
    w, d, h = 0.9, 1.2, 0.8
    x0, z0 = -w / 2, -d / 2
    if detail == 2:
        frame.box('oak_weathered', np.array([x0, 0.0, z0]), EYE, (w, h + 0.2, d))
        return
    door = (-0.26, 0.26, 0.0, 0.62)
    for xa, xb, ya, yb in ((x0, door[0], 0.0, h), (door[1], w / 2, 0.0, h), (door[0], door[1], door[3], h)):
        frame.box('oak_weathered', np.array([xa, ya, d / 2 - 0.04]), EYE, (xb - xa, yb - ya, 0.04), long_axis=1, color=tone(stream.child('f', int(xa * 10)), 0.75, 1.0))
    frame.box('oak_weathered', np.array([x0, 0.0, z0]), EYE, (w, h, 0.04), long_axis=1)
    for xs in (x0, w / 2 - 0.04):
        frame.box('oak_weathered', np.array([xs, 0.0, z0]), EYE, (0.04, h, d), long_axis=1)
    frame.box('oak_dark', np.array([x0, 0.0, z0]), EYE, (w, 0.04, d), faces='Y', color=(0.8, 0.8, 0.8))
    for xs in (x0 - 0.02, w / 2 - 0.02):
        frame.box('oak_dark', np.array([xs, 0.0, d / 2 - 0.06]), EYE, (0.06, h, 0.06), long_axis=1)
    gable_roof(frame, tile='roof_planks', edge='oak_dark', x0=z0, x1=z0 + d, z_back=x0, z_front=w / 2, y_eave=h, ridge_axis='z', pitch=30.0, eave_over=0.12,
               gable_over=0.12, thick=0.05, ridge_cap='oak_dark', cell=0.5)
    if detail == 0:
        with Stamps(frame) as st:
            start, end = np.array([w / 2 + 0.05, 0.3, d / 2 - 0.05]), np.array([w / 2 + 0.6, 0.03, d / 2 + 0.2])
            for k in range(10):
                a, b = start + (end - start) * k / 10, start + (end - start) * (k + 0.8) / 10
                st.rod('iron', a, b, 0.007, sides=4, caps='none')
                st.ball('iron', (a + b) / 2, (0.012, 0.008, 0.012), sides=4, rings=2)
            _dog(st, (0.78, 0.0, d / 2 + 0.2), 3.4, stream.child('dog'))
            st.add('pewter', cylinder_solid(10, 0.85, 'bottom', True), (0.0, 0.0, d / 2 + 0.35), scale=(0.11, 0.07, 0.11))
            st.add('water', disc_solid(10), (0.0, 0.058, d / 2 + 0.35), scale=0.095)
            for k in range(6):
                s = stream.child('straw', k)
                st.rod('hay', (s.uniform(-0.2, 0.2), 0.045, s.uniform(-0.1, 0.4)), (s.uniform(-0.3, 0.3), 0.05, s.uniform(-0.1, 0.5)), 0.01, sides=3, caps='none')


def build_washing_line(frame: Frame) -> None:
    """Two posts and a rope with linen hung out to dry: a sheet, shirts, a pair of hose, pegs."""
    stream = Stream(SEED, 'washing_line')
    detail = frame.detail
    half = 1.75
    top = 1.9
    if detail == 2:
        for x in (-half, half):
            frame.quad('oak_dark', (x - 0.06, 0.0, 0.0), (x + 0.06, 0.0, 0.0), (x + 0.06, top, 0.0), (x - 0.06, top, 0.0), cell=4.0)
        frame.quad('linen', (-1.5, 0.8, 0.0), (-0.6, 0.8, 0.0), (-0.6, top - 0.1, 0.0), (-1.5, top - 0.1, 0.0), cell=4.0)
        return
    with Stamps(frame) as st:
        for x in (-half, half):
            st.rod('oak_dark', (x, 0.0, 0.0), (x, top, 0.0), 0.055, 0.045, sides=6, caps='top', colour=tone(stream.child('post', int(x)), 0.7, 0.95))
            if detail == 0:
                for lean in (-0.35, 0.35):
                    st.rod('oak_dark', (x, top - 0.25, 0.0), (x + (0.5 if x < 0 else -0.5), top - 0.9, lean), 0.02, sides=4, caps='none')
        sag = 0.18
        points = [(x, top - 0.08 - sag * (1.0 - (x / half) ** 2), 0.0) for x in np.linspace(-half, half, 17 if detail == 0 else 5)]
        for a, b in zip(points, points[1:]):
            st.rod('sack', a, b, 0.006, sides=3, caps='none')

    def line_y(x: float) -> float:
        return top - 0.08 - sag * (1.0 - (x / half) ** 2)
    items = ((-1.1, 0.95, 1.05, 'linen'), (-0.35, 0.3, 0.4, 'wool_grey'), (0.0, 0.62, 0.8, 'wool_red'), (0.45, 0.28, 0.42, 'wool_grey'),
             (0.8, 0.5, 0.75, 'linen'), (1.2, 0.22, 0.5, 'wool_grey'), (1.45, 0.22, 0.5, 'wool_grey'))
    for k, (x, width, height, material) in enumerate(items):
        if detail == 1 and k % 2:
            continue
        s = stream.child('cloth', k)
        w2 = width / 2
        belly = 0.05 + s.uniform(0.0, 0.04)
        y0, y1 = line_y(x) - height, line_y(x) - 0.02
        frame.quad(material, (x - w2, y0, 0.0), (x, y0, belly), (x, y1, belly * 0.4), (x - w2, y1, 0.0), cell=1.0, color=tone(s, 0.8, 1.0))
        frame.quad(material, (x, y0, belly), (x + w2, y0, 0.0), (x + w2, y1, 0.0), (x, y1, belly * 0.4), cell=1.0, color=tone(s, 0.8, 1.0))
        if detail == 0:
            for px in (x - w2 * 0.8, x + w2 * 0.8):
                frame.box('oak_mid', np.array([px - 0.012, line_y(px) - 0.07, -0.02]), EYE, (0.024, 0.1, 0.04))
    if detail == 0:
        with Stamps(frame) as st:
            st.rod('oak_mid', (-0.9, 0.0, 0.35), (-0.9, 0.34, 0.35), 0.2, 0.17, sides=10, caps='bottom')
            st.rod('iron', (-0.9, 0.08, 0.35), (-0.9, 0.1, 0.35), 0.206, sides=10, caps='none')
            st.rod('iron', (-0.9, 0.26, 0.35), (-0.9, 0.28, 0.35), 0.176, sides=10, caps='none')
            st.add('linen', sphere_solid(6, 3), (-0.9, 0.36, 0.35), scale=(0.15, 0.06, 0.15))


def _build_stable(frame: Frame) -> None:
    """The stable, drawn by :func:`openglcontext_towns.heroes.stable.build_stable`."""
    from openglcontext_towns.heroes.stable import build_stable
    build_stable(frame)


# ---------------------------------------------------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------------------------------------------------

GROUNDS: dict[str, Furnishing] = {f.name: f for f in (
    Furnishing('hen_coop', build_hen_coop, (2.6, 1.5, 1.75), 'a hen house on legs, a wattle run and four hens'),
    Furnishing('kennel', build_kennel, (2.0, 1.2, 1.65), 'a plank dog kennel with a chain and a bowl'),
    Furnishing('washing_line', build_washing_line, (3.8, 1.9, 0.9), 'two posts, a rope and linen hung out to dry'),
    Furnishing('stable', _build_stable, (10.0, 5.2, 5.5), 'two stalls, a tack nook and a hayloft under thatch, with the interior drawn'),
    Furnishing('woodpile', build_woodpile, (4.4, 2.2, 2.4), 'firewood 4 m long and 1.8 m high under a lean-to of shakes'),
    Furnishing('chopping_block', build_chopping_block, (1.4, 1.0, 1.2), 'a stump with an axe, kindling, a saw horse and chips'),
    Furnishing('drying_stack', build_drying_stack, (1.4, 1.5, 1.5), 'split logs laid crosswise on sleepers, open to the wind, under a cap of bark'),
    Furnishing('round_logs', build_round_logs, (2.5, 0.9, 2.4), 'fifteen unsplit rounds stacked on skids with a peavey'),
    Furnishing('woodyard_barrow', build_woodyard_barrow, (1.7, 1.0, 0.7), 'a wheelbarrow of split logs'),
    Furnishing('garden', build_garden, (34.0, 2.0, 26.0), 'the vegetable garden: fourteen raised beds in a wattle fence, the gate at the origin'),
)}


def grounds_model(library: MaterialLibrary, name: str) -> Model:
    """The model ``name`` of :data:`GROUNDS` at detail 0, 1 and 2."""
    return build_model(library, name, GROUNDS[name].build, levels=(0, 1, 2))
