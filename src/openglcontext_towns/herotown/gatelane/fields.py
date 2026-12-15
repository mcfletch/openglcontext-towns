"""The fields round the town: their parcels, what grows in them with height, and what the farmers have left about.

The parcels and the furnishings are plain data (:func:`plan_fields`, :func:`plan_things`). :func:`draw_fields` draws the fences,
gates and ricks of one quarter, the crops standing in rows near the palisade, and the things left in the fields. Metres, x east and
z south; no GL.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.farmland import FieldMap, Parcel
from openglcontext_towns.frame import Frame
from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.gatelane import layout as gl
from openglcontext_towns.materials import Material, MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.outbuildings import ShedSpec, build_shed
from openglcontext_towns.parts import beam, prism
from openglcontext_towns.rng import Stream
from openglcontext_towns.wayside_farm import scarecrow
from openglcontext_towns.yard import cart

__all__ = ['Thing', 'QUARTERS', 'CENTRE', 'CLEAR', 'NEAR', 'plan_fields', 'plan_things', 'draw_fields', 'field_materials', 'gate_road']

Array = np.ndarray
Ground = Callable[[Array, Array], Array]

#: The middle of the town, which the fields are measured from, (x, z).
CENTRE = (0.0, 40.0)
#: The nearest a field comes to the palisade, metres.
CLEAR = 7.0
#: Crops stand with height within this of the palisade, metres; further out the field is its painted ground.
NEAR = 60.0
#: How far from the middle of the town the fields go, metres, and the size of one, east to west and north to south.
REACH = 200.0
FIELD = (32.0, 26.0)
#: The quarters the fields are drawn in, each a tile: its x and z of the north-west corner, then of the south-east.
QUARTERS = {
    'fields-south': (-200.0, 95.0, 200.0, 260.0),
    'fields-north': (-200.0, -190.0, 200.0, -20.0),
    'fields-west': (-200.0, -20.0, 0.0, 95.0),
    'fields-east': (0.0, -20.0, 200.0, 95.0),
}
#: How each crop stands: the distance between rows and between plants, a plant's width and height, and its material.
_PLANTS = {
    'wheat': (0.9, 0.45, 0.42, 0.8, 'blade_gold'),
    'barley': (0.9, 0.45, 0.4, 0.7, 'blade_pale'),
    'oats': (0.9, 0.5, 0.42, 0.85, 'blade_pale'),
    'beans': (1.1, 0.55, 0.5, 0.6, 'blade_green'),
    'flax': (0.9, 0.45, 0.36, 0.55, 'blade_green'),
    'stubble': (0.9, 0.5, 0.24, 0.16, 'blade_pale'),
    'meadow': (1.0, 0.9, 0.55, 0.45, 'blade_green'),
    'fallow': (1.3, 1.1, 0.5, 0.3, 'blade_green'),
    'pasture': (1.6, 1.4, 0.3, 0.14, 'blade_green'),
}
#: The blades a tuft of a crop is made of.
_BLADES = 5
#: The furrows of ploughed land: the distance between ridges, a ridge's width and height.
_FURROW = (1.0, 0.7, 0.2)
_CROPS = (('wheat', 3.0), ('barley', 1.5), ('oats', 1.0), ('beans', 2.0), ('ploughed', 3.0), ('stubble', 1.5), ('meadow', 1.0))
_TOOLS = ('rake', 'fork', 'hoe', 'spade', 'bucket', 'barrow')


@dataclass(frozen=True)
class Thing:
    """Something standing in a field: its kind, where, and how it is turned."""

    kind: str
    x: float
    z: float
    yaw: float


def gate_road() -> Array:
    """The road out of the gate."""
    return np.array([(0.0, gl.GATE_Z - 4.0), (0.0, 176.0), (-6.0, 205.0), (-3.0, 262.0)])


def plan_fields(seed: int) -> list[Parcel]:
    """Small fields on a crooked grid, from ``CLEAR`` metres outside the palisade to ``REACH`` from the middle of the town, clear of
    the road out of the gate. Neighbours share their corners, so one fence stands between them."""
    wall, road = gl.village_polygon(), gate_road()
    stream = Stream(seed, 'town-fields')
    wide, deep = FIELD
    columns, rows = int(REACH // wide) + 1, int(REACH // deep) + 1
    corners = {(i, k): np.array((CENTRE[0] + i * wide, CENTRE[1] + k * deep))
                       + (stream.child('dx', i, k).uniform(-3.5, 3.5), stream.child('dz', i, k).uniform(-3.5, 3.5))
               for i in range(-columns, columns + 1) for k in range(-rows, rows + 1)}
    names, weights = [n for n, _ in _CROPS], [w for _, w in _CROPS]
    out = []
    for i in range(-columns, columns):
        for k in range(-rows, rows):
            # anticlockwise in (x, z), as a parcel's polygon is
            polygon = np.array([corners[i, k], corners[i + 1, k], corners[i + 1, k + 1], corners[i, k + 1]])
            a, b = polygon, np.roll(polygon, -1, axis=0)
            probes = np.concatenate([a + (b - a) * t for t in np.linspace(0.0, 1.0, 8, endpoint=False)] + [polygon.mean(axis=0)[None]])
            if (np.linalg.norm(polygon.mean(axis=0) - CENTRE) > REACH or points_in_polygon(probes, wall).any()
                    or distance_to_polyline(probes, wall).min() < CLEAR or distance_to_polyline(probes, road).min() < 4.0):
                continue
            s = stream.child(i, k)
            edge = polygon[1] - polygon[0] if s.child('across').chance(0.5) else polygon[3] - polygon[0]
            out.append(Parcel('f%d' % len(out), polygon, s.child('crop').choice(names, weights), math.atan2(edge[1], edge[0]),
                              s.child('edge').choice(('fence', 'hedge', 'open'), (7.0, 1.0, 1.0)), s.child('gate').integer(0, 3)))
    return out


def _near(parcel: Parcel) -> bool:
    return bool(distance_to_polyline(parcel.polygon.mean(axis=0)[None], gl.village_polygon())[0] < NEAR)


def _inside(parcel: Parcel, points: Array, margin: float) -> Array:
    ring = np.vstack([parcel.polygon, parcel.polygon[:1]])
    return points_in_polygon(points, parcel.polygon) & (distance_to_polyline(points, ring) >= margin)  # type: ignore[no-any-return]


def _spot(parcel: Parcel, stream: Stream, margin: float) -> tuple[float, float] | None:
    low, high = parcel.polygon.min(axis=0), parcel.polygon.max(axis=0)
    for n in range(24):
        s = stream.child(n)
        point = np.array([[s.child('x').uniform(low[0], high[0]), s.child('z').uniform(low[1], high[1])]])
        if _inside(parcel, point, margin)[0]:
            return float(point[0, 0]), float(point[0, 1])
    return None


def plan_things(seed: int, parcels: Sequence[Parcel]) -> list[Thing]:
    """Scarecrows, tools, a few sheds and carts, in the fields near the palisade."""
    stream = Stream(seed, 'town-things')
    things: list[Thing] = []
    sheds = carts = 0
    for p in parcels:
        if not _near(p):
            continue
        s = stream.child(p.id)
        wanted: list[tuple[str, float]] = []
        if p.crop not in ('ploughed', 'meadow') and s.child('crow').chance(0.55):
            wanted.append(('scarecrow', 3.0))
        if s.child('tool').chance(0.6):
            wanted.append((s.child('which').choice(_TOOLS), 1.2))
        if sheds < 4 and s.child('shed').chance(0.16):
            wanted.append(('shed', 4.0))
            sheds += 1
        if carts < 3 and s.child('cart').chance(0.14):
            wanted.append(('cart', 2.5))
            carts += 1
        for k, (kind, margin) in enumerate(wanted):
            spot = _spot(p, s.child('spot', k), margin)
            if spot is not None:
                things.append(Thing(kind, spot[0], spot[1], s.child('yaw', k).uniform(0.0, math.tau)))
    return things


def field_materials(library: MaterialLibrary) -> None:
    """Add the materials the standing crops are drawn with."""
    for name, tint in (('blade_gold', (0.6, 0.45, 0.16)), ('blade_pale', (0.46, 0.41, 0.24)), ('blade_green', (0.12, 0.23, 0.07))):
        library.add(Material(name, tint=tint, double_sided=True, plain_roughness=1.0))


def _rows(parcel: Parcel, row: float, step: float, rng: np.random.Generator) -> Array:
    """Points (n, 2) along the rows of ``parcel``, ``row`` apart and ``step`` along each, a little astray."""
    u = np.array([math.cos(parcel.angle), math.sin(parcel.angle)])
    n = np.array([-u[1], u[0]])
    a, b = parcel.polygon @ u, parcel.polygon @ n
    along, across = np.meshgrid(np.arange(a.min(), a.max(), step), np.arange(b.min(), b.max(), row))
    points = along.reshape(-1, 1) * u + across.reshape(-1, 1) * n
    points += rng.uniform(-0.1, 0.1, points.shape)
    return points[_inside(parcel, points, 1.6)]  # type: ignore[no-any-return]


def _plants(mesh: MeshBuilder, height: Ground, points: Array, width: float, tall: float, material: str, rng: np.random.Generator) -> None:
    """A tuft at each point: ``_BLADES`` narrow pointed blades standing within ``width`` of it, each turned and leaning its own way."""
    if not len(points):
        return
    count = len(points) * _BLADES
    ground = np.repeat(np.asarray(height(points[:, 0], points[:, 1]), dtype='f8'), _BLADES)
    foot = np.repeat(points, _BLADES, axis=0) + rng.uniform(-width / 2.0, width / 2.0, (count, 2))
    angle = rng.uniform(0.0, math.pi, count)
    h = tall * rng.uniform(0.65, 1.2, count)
    side = np.stack([np.cos(angle), np.sin(angle)], axis=1) * width * 0.11
    lean = rng.uniform(-0.18, 0.18, (count, 2)) * h[:, None]
    positions = np.zeros((count, 3, 3))
    positions[:, :, 0] = foot[:, 0:1]
    positions[:, :, 2] = foot[:, 1:2]
    positions[:, :, 1] = ground[:, None]
    positions[:, 0, [0, 2]] -= side
    positions[:, 1, [0, 2]] += side
    positions[:, 2, [0, 2]] += lean
    positions[:, 2, 1] += h
    # leaning the normal upward lights a blade as a stand of them is lit
    face = np.stack([-np.sin(angle), np.full(count, 1.5), np.cos(angle)], axis=1) / math.sqrt(3.25)
    normals = np.repeat(face[:, None], 3, axis=1)
    uvs = np.tile(np.array([(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)]), (count, 1))
    mesh.triangles(material, positions.reshape(-1, 3), normals.reshape(-1, 3), uvs, np.arange(count * 3).reshape(-1, 3))


def _furrows(mesh: MeshBuilder, height: Ground, parcel: Parcel, rng: np.random.Generator) -> None:
    """The turned ridges of a ploughed field."""
    row, width, tall = _FURROW
    step = 2.0
    points = _rows(parcel, row, step, rng)
    if not len(points):
        return
    u = np.array([math.cos(parcel.angle), math.sin(parcel.angle)])
    n = np.array([-u[1], u[0]])
    size = mesh.materials['dirt_dark'].scale
    for side in (-1.0, 1.0):
        foot_a, foot_b = points + n * side * width / 2.0, points + u * step * 1.05 + n * side * width / 2.0
        top_a, top_b = points, points + u * step * 1.05
        corners = [foot_a, foot_b, top_b, top_a] if side > 0 else [foot_b, foot_a, top_a, top_b]
        lifts = (0.0, 0.0, tall, tall)
        positions = np.stack([np.stack([c[:, 0], np.asarray(height(c[:, 0], c[:, 1])) + lift, c[:, 1]], axis=1)
                              for c, lift in zip(corners, lifts)], axis=1)
        normal = np.array([n[0] * side * tall, width / 2.0, n[1] * side * tall])
        normals = np.broadcast_to(normal / np.linalg.norm(normal), positions.shape)
        uvs = positions[:, :, [0, 2]] / size
        base = np.arange(len(points))[:, None] * 4
        indices = np.concatenate([base + (0, 1, 2), base + (0, 2, 3)])
        mesh.triangles('dirt_dark', positions.reshape(-1, 3), normals.reshape(-1, 3), uvs.reshape(-1, 2), indices)


def _thing(mesh: MeshBuilder, height: Ground, thing: Thing, stream: Stream) -> None:
    ground = float(height(np.array(thing.x), np.array(thing.z)))
    frame = Frame(mesh, (thing.x, ground, thing.z), thing.yaw, None, detail=0)
    if thing.kind == 'scarecrow':
        scarecrow(frame, stream)
    elif thing.kind == 'shed':
        build_shed(frame, ShedSpec(), stream)
    elif thing.kind == 'cart':
        cart(frame, 0.0, 0.0, 0.0, stream)
    else:
        _tool(frame, thing.kind)


def _tool(frame: Frame, kind: str) -> None:
    """A cheap tool left standing or lying: rake, fork, hoe, spade, bucket or hand barrow."""
    front = np.array([0.0, 0.0, 1.0])
    if kind == 'bucket':
        prism(frame, 'oak_weathered', (0.0, 0.0, 0.0), 0.2, 0.32, sides=10, radius_top=0.24, cap=False)
        beam(frame, 'iron', np.array([-0.24, 0.32, 0.0]), np.array([0.24, 0.32, 0.0]), 0.02, 0.02, front)
        return
    if kind == 'barrow':
        for side in (-0.3, 0.3):
            beam(frame, 'oak_weathered', np.array([side, 0.22, -0.8]), np.array([side, 0.42, 0.9]), 0.07, 0.07, front)
            beam(frame, 'oak_weathered', np.array([side, 0.0, 0.45]), np.array([side, 0.34, 0.45]), 0.06, 0.06, front)
        for k in range(5):
            z = -0.55 + 0.22 * k
            beam(frame, 'oak_weathered', np.array([-0.34, 0.32 + 0.02 * k, z]), np.array([0.34, 0.32 + 0.02 * k, z]), 0.16, 0.03, front)
        prism(frame, 'oak_dark', (0.0, 0.08, -0.8), 0.14, 0.09, sides=10)
        return
    # a long handle stuck in the ground at a lean, the working end up
    top = np.array([0.35, 1.45, 0.1])
    beam(frame, 'oak_weathered', np.array([0.0, -0.1, 0.0]), top, 0.045, 0.045, front)
    if kind == 'rake':
        beam(frame, 'oak_dark', top - (0.3, 0.0, 0.0), top + (0.3, 0.0, 0.0), 0.06, 0.05, front)
        for k in range(6):
            at = top + (-0.27 + 0.108 * k, 0.0, 0.0)
            beam(frame, 'oak_dark', at, at + (0.02, 0.13, 0.0), 0.02, 0.02, front)
    elif kind == 'fork':
        beam(frame, 'iron', top - (0.12, 0.0, 0.0), top + (0.12, 0.0, 0.0), 0.03, 0.03, front)
        for k in (-0.11, 0.0, 0.11):
            beam(frame, 'iron', top + (k, 0.0, 0.0), top + (k + 0.07, 0.3, 0.0), 0.018, 0.018, front)
    elif kind == 'hoe':
        beam(frame, 'iron', top, top + (0.2, -0.08, 0.0), 0.16, 0.02, front)
    else:  # spade
        beam(frame, 'iron', top, top + (0.08, 0.32, 0.02), 0.2, 0.02, front)


def draw_fields(mesh: MeshBuilder, fieldmap: FieldMap, things: Sequence[Thing], height: Ground, quarter: str, seed: int) -> None:
    """One quarter's fences and gates, its standing crops and ridges near the palisade, and the things left in it."""
    x0, z0, x1, z1 = QUARTERS[quarter]
    fieldmap.furniture(mesh, (x0, z0, x1, z1), height, detail=1, stream_seed=seed)
    stream = Stream(seed, 'town-crops')
    kept = [t for t in things if x0 <= t.x < x1 and z0 <= t.z < z1]
    clear = np.array([(t.x, t.z) for t in things if t.kind in ('shed', 'cart', 'scarecrow')]).reshape(-1, 2)
    for p in fieldmap.parcels:
        middle = p.polygon.mean(axis=0)
        if not (x0 <= middle[0] < x1 and z0 <= middle[1] < z1) or not _near(p):
            continue
        rng = np.random.default_rng(stream.child(p.id).integer(0, 2 ** 31 - 1))
        if p.crop == 'ploughed':
            _furrows(mesh, height, p, rng)
            continue
        row, step, width, tall, material = _PLANTS[p.crop]
        points = _rows(p, row, step, rng)
        if len(clear) and len(points):
            points = points[np.min(np.linalg.norm(points[:, None] - clear[None], axis=2), axis=1) > 2.6]
        _plants(mesh, height, points, width, tall, material, rng)
    for k, thing in enumerate(kept):
        _thing(mesh, height, thing, stream.child('thing', k))
