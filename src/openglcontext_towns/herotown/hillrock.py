"""The hero town's hill, drawn: its rock faces, the boulders and scree at their feet, the grass and shrubs on their ledges, the flank's ground
graded from scree to turf, and the causeway's surface, revetment and edge stones.

:func:`hill_materials` adds the hill's materials to a library, and :func:`draw_hill` draws the part of the hill inside a region at a level of
detail. The shapes are :mod:`openglcontext_towns.cliffs`'s (the faces and the walls) and every height they stand on is the hill's own height
function, so what is drawn is what a walker meets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache, cached_property
from typing import TYPE_CHECKING

import numpy as np
from opengl_extrusions import Primitive

from openglcontext_towns.cliffs import STEPS, CliffHill, causeway_walls, rock_face
from openglcontext_towns.frame import Frame
from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder, rotation_y
from openglcontext_towns.noise import value_noise
from openglcontext_towns.rng import Stream

if TYPE_CHECKING:
    from openglcontext_towns.herotown.town import HeroGeometry

__all__ = ['hill_materials', 'draw_hill', 'HillRock', 'Stone', 'HILL_MATERIALS']

Array = np.ndarray
Bounds = tuple[float, float, float, float]

#: The materials the hill draws with, by the name a face's ``rock`` gives them.
FACE_MATERIAL = {'rock_strata': 'hero_rock_strata', 'rock_cracked': 'hero_rock_cracked'}
HILL_MATERIALS = tuple(FACE_MATERIAL.values()) + ('hero_boulder', 'hero_scree', 'hero_flank', 'hero_wall', 'flagstone')
#: Columns of the face strips, metres apart, and the rows of a riser and of a tread, at each level of detail.
FACE_DETAIL = ((0.75, 3, 2), (1.5, 2, 1), (3.0, 1, 1))
#: The shapes of stone, as the radii of the ellipsoid the engine's stone is made from.
STONE_SHAPES = {'block': (1.0, 0.8, 0.95), 'slab': (1.0, 0.5, 0.85), 'round': (1.0, 0.9, 1.05)}
STONE_VARIANTS = 5
#: Spacing of the stations the stones and plants are set at along the edge, metres.
STATION = 1.5


def hill_materials(library: MaterialLibrary) -> None:
    """Add the hill's materials to ``library``: two rocks for the faces, boulders, scree, the grass of the flank and the revetment's stone.

    Their names start with ``hero_`` so that the distant levels of the tile set keep their pictures.
    """
    for source, name in FACE_MATERIAL.items():
        library.add(replace(library[source], name=name))
    library.add(replace(library['rock_pale'], name='hero_boulder'))
    library.add(replace(library['rock_pale'], name='hero_scree', scale=1.6, tint=(0.72, 0.68, 0.62)))
    library.add(replace(library['grass'], name='hero_flank'))
    library.add(replace(library['stone_grey'], name='hero_wall', scale=1.3))


def _smooth(t: Array | float) -> Array:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)  # type: ignore[no-any-return]


# -- stones ----------------------------------------------------------------------------------------------------------------


@cache
def _stone_primitive(shape: str, variant: int, divisions: int) -> Primitive:
    """Stone number ``variant`` of ``shape``, a metre in radius: the engine's lumped, grained stone."""
    from OpenGLContext.scenegraph import natural
    rng = np.random.default_rng(Stream('hillstone', shape, variant, divisions).integer(0, 2 ** 31 - 1))
    a, b, c = STONE_SHAPES[shape]
    geometry = natural.stone(rng, (a, b * rng.uniform(0.85, 1.1), c * rng.uniform(0.9, 1.15)), divisions=divisions)
    return Primitive({'POSITION': geometry.positions, 'NORMAL': geometry.normals, 'TEXCOORD_0': geometry.texcoords,
                      'TANGENT': geometry.tangents}, np.asarray(geometry.indices, dtype='u4'))


def place_stone(mesh: MeshBuilder, material: str, shape: str, variant: int, divisions: int, position: tuple[float, float, float],
                radius: float, yaw: float, detail: int) -> None:
    """A stone ``radius`` metres across at ``position``, sunk a little into the ground there."""
    centre = (position[0], position[1] + 0.1 * radius, position[2])
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_y(yaw) * radius
    matrix[:3, 3] = centre
    key = ('hillstone', material, shape, variant, divisions)
    component = Frame(mesh, (0.0, 0.0, 0.0), 0.0, None, detail=detail).cached(
        key, lambda f: f.mesh.add_primitive(material, _stone_primitive(shape, variant, divisions)))
    if component is not None:
        mesh.place(component, matrix)
    else:
        mesh.add_primitive(material, _stone_primitive(shape, variant, divisions), matrix)


@dataclass(frozen=True)
class Stone:
    """A boulder or a piece of scree: where it lies, its radius in metres, its shape and variant."""

    x: float
    z: float
    radius: float
    yaw: float
    shape: str
    variant: int
    scree: bool


class HillRock:
    """What stands on the hill's ground: the stones at the foot of the faces and the plants on the lip, the ledges and the flank.

    Every place is chosen once for the whole hill from the seed, whatever region is drawn, so a stone is in the same place in every tile
    that shows it.
    """

    def __init__(self, hill: CliffHill, seed: int) -> None:
        self.hill = hill
        self.seed = seed

    @cached_property
    def stations(self) -> tuple[Array, Array, Array, Array, Array]:
        """Stations along the edge: the lip's point, the outward normal, the distance along, and the distances to the foot of the face and to
        the toe of the flank."""
        cols = self.hill.columns(STATION)
        foot, toe = self.hill._extent(cols.lip[:, 0], cols.lip[:, 1], np.zeros(len(cols.lip)))
        return cols.points, cols.normals, cols.along, foot, toe

    def _clear(self, x: Array, z: Array) -> Array:
        """Whether each place is clear of the causeway and the earth beside it."""
        return ~self.hill.on_causeway(x, z, 4.5)  # type: ignore[no-any-return]

    @cached_property
    def stones(self) -> list[Stone]:
        """Boulders, and the broken stone round them, along the foot of the faces."""
        points, normals, along, foot, toe = self.stations
        hill = self.hill
        chosen: list[tuple[int, float, float, float, bool]] = []
        for k in range(len(points)):
            s = Stream(self.seed, 'foot', k)
            cluster = float(value_noise(self.seed + 3, np.array([along[k]]), np.array([0.5]), 14.0)[0])
            if s.chance(0.12 + 0.55 * max(0.0, cluster - 0.45)):
                chosen.append((k, foot[k] + s.uniform(0.5, 3.8), s.uniform(-0.7, 0.7) * STATION, s.uniform(0.7, 1.7), False))
            for _ in range(2 + int(4.0 * cluster)):
                reach = (toe[k] - foot[k]) * 0.8
                chosen.append((k, foot[k] + s.uniform(0.0, 1.0) ** 1.8 * reach, s.uniform(-0.75, 0.75) * STATION, 0.1 + s.uniform(0.0, 1.0) ** 2.0 * 0.5, True))
        index = np.array([c[0] for c in chosen])
        out = np.array([c[1] for c in chosen])
        side = np.array([c[2] for c in chosen])
        where = hill.platform.offset_along(points[index], normals[index], out)[0]
        tangent = np.stack([-normals[index, 1], normals[index, 0]], axis=1)
        where = where + tangent * side[:, None]
        keep = self._clear(where[:, 0], where[:, 1])
        stones = []
        for n, (k, _, _, radius, scree) in enumerate(chosen):
            if not keep[n]:
                continue
            s = Stream(self.seed, 'stone', k, n)
            stones.append(Stone(float(where[n, 0]), float(where[n, 1]), radius, s.uniform(0.0, math.tau),
                                s.choice(('block', 'slab', 'round'), (3, 3 if scree else 1, 2)), s.integer(0, STONE_VARIANTS - 1), scree))
        return stones

    # -- drawing -----------------------------------------------------------------------------------------------------------

    def draw_stones(self, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        """The stones inside ``bounds``; the distant levels keep only the large ones."""
        x0, z0, x1, z1 = bounds
        least = (0.0, 0.3, 0.9)[detail]
        for stone in self.stones:
            if stone.radius < least or not (x0 <= stone.x < x1 and z0 <= stone.z < z1):
                continue
            divisions = 0 if detail == 2 or stone.radius < 0.35 else 1 if stone.radius < 0.9 or detail == 1 else 2
            y = float(self.hill.terrain_height(np.array([stone.x]), np.array([stone.z]))[0])
            material = 'hero_scree' if stone.scree else 'hero_boulder'
            place_stone(mesh, material, stone.shape, stone.variant, divisions, (stone.x, y, stone.z), stone.radius, stone.yaw, detail)

    def draw_growth(self, geometry: HeroGeometry, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
        """Grass tufts along the lip, on the ledges and over the flank, and small shrubs on the lip and the flank, inside ``bounds``."""
        trees = geometry.hero_trees
        if detail == 2 or not trees.cards:
            return
        hill = self.hill
        x0, z0, x1, z1 = bounds
        points, normals, along, foot, toe = self.stations
        cols = hill.columns(STATION)
        count = len(points)
        want: list[tuple[int, float, float, float, bool]] = []
        for k in range(count):
            s = Stream(self.seed, 'growth', k)
            # the lip: turf on the platform's edge
            for _ in range(2):
                if s.chance(0.7):
                    want.append((k, -s.uniform(0.1, 1.1), s.uniform(-0.7, 0.7) * STATION, s.uniform(0.9, 1.6), False))
            # the ledges: a tuft on a tread now and then
            if detail == 0:
                for i in range(STEPS - 1):
                    if s.chance(0.5):
                        mid = (cols.runs[k, 3 + 2 * i] + cols.runs[k, 4 + 2 * i]) / 2.0
                        want.append((k, float(mid), s.uniform(-0.6, 0.6) * STATION, s.uniform(0.6, 1.1), False))
            # the flank: sparse near the scree, thicker toward the toe
            for _ in range(3 if detail == 0 else 1):
                if s.chance(0.7):
                    want.append((k, foot[k] + (toe[k] - foot[k]) * (0.12 + 0.85 * s.uniform() ** 0.7), s.uniform(-0.75, 0.75) * STATION, s.uniform(0.9, 1.7), False))
        index = np.array([w[0] for w in want])
        distance = np.array([w[1] for w in want])
        side = np.array([w[2] for w in want])
        scale = np.array([w[3] for w in want])
        where = hill.platform.offset_along(points[index], normals[index], distance)[0]
        where = where + np.stack([-normals[index, 1], normals[index, 0]], axis=1) * side[:, None]
        keep = (where[:, 0] >= x0) & (where[:, 0] < x1) & (where[:, 1] >= z0) & (where[:, 1] < z1) & self._clear(where[:, 0], where[:, 1])
        if not keep.any():
            return
        where, scale = where[keep], scale[keep]
        y = np.asarray(hill.terrain_height(where[:, 0], where[:, 1]), dtype='f8') - 0.03
        n = len(where)
        pick = np.array([Stream(self.seed, 'pick', int(round(a * 10)), int(round(b * 10))).uniform() for a, b in where])
        yaw = pick * math.pi * 7.0 % math.pi
        saved = mesh.color
        mesh.color = None
        trees.tufts(mesh, where[:, 0], y, where[:, 1], scale, yaw, np.mod(pick * 13.0, 1.0))
        self._shrubs(geometry, mesh, bounds, detail, n)
        mesh.color = saved

    def _shrubs(self, geometry: HeroGeometry, mesh: MeshBuilder, bounds: Bounds, detail: int, _count: int) -> None:
        """Small shrubs along the lip and on the flank: crossed cards of a maple's picture, a metre and a half tall."""
        models = geometry.hero_trees.models.get('maple') or []
        models = [m for m in models if getattr(m, 'card_material', None)]
        if not models or detail > 1:
            return
        hill = self.hill
        x0, z0, x1, z1 = bounds
        points, normals, _along, foot, toe = self.stations
        for k in range(len(points)):
            s = Stream(self.seed, 'shrub', k)
            for lip in (True, False):
                if not s.chance(0.11 if lip else 0.07):
                    continue
                d = -s.uniform(0.7, 1.7) if lip else foot[k] + (toe[k] - foot[k]) * s.uniform(0.2, 0.7)
                p = hill.platform.offset_along(points[k:k + 1], normals[k:k + 1], np.array([d]))[0][0]
                p = p + np.array([-normals[k, 1], normals[k, 0]]) * s.uniform(-0.7, 0.7) * STATION
                if not (x0 <= p[0] < x1 and z0 <= p[1] < z1) or not bool(self._clear(np.array([p[0]]), np.array([p[1]]))[0]):
                    continue
                y = float(hill.terrain_height(np.array([p[0]]), np.array([p[1]]))[0]) - 0.05
                model = s.choice(models)
                height = s.uniform(1.1, 2.0)
                half = height * float(getattr(model, 'card_aspect', 0.8)) / 2.0
                yaw = s.uniform(0.0, math.pi)
                for q in (0.0, math.pi / 2.0):
                    ux, uz = math.cos(yaw + q) * half, math.sin(yaw + q) * half
                    mesh.quad(model.card_material, (p[0] - ux, y, p[1] - uz), (p[0] + ux, y, p[1] + uz), (p[0] + ux, y + height, p[1] + uz),
                              (p[0] - ux, y + height, p[1] - uz), cell=40.0, uv=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], shade=(0.0, 1.0, 0.0))


# -- the flank -------------------------------------------------------------------------------------------------------------


def draw_flank(geometry: HeroGeometry, mesh: MeshBuilder, bounds: Bounds, cell: float) -> None:
    """The ground of the hill's flank inside ``bounds``, on the lattice of ``cell`` metres that the town's ground uses, each cell cut into
    four. It is scree where it is steep and turf where it eases out, brown near the rock and green at the toe."""
    hill = geometry.site.hill
    x0, z0, x1, z1 = bounds
    i0, i1 = math.ceil(x0 / cell - 0.5), math.ceil(x1 / cell - 0.5)
    j0, j1 = math.ceil(z0 / cell - 0.5), math.ceil(z1 / cell - 0.5)
    if i1 <= i0 or j1 <= j0:
        return
    sub = 2
    step = cell / sub
    xs = i0 * cell + np.arange((i1 - i0) * sub + 1) * step
    zs = j0 * cell + np.arange((j1 - j0) * sub + 1) * step
    cx, cz = np.meshgrid(((i0 + np.arange(i1 - i0)) + 0.5) * cell, ((j0 + np.arange(j1 - j0)) + 0.5) * cell)
    coarse = hill.in_band(cx, cz)
    if not coarse.any():
        return
    gx, gz = np.meshgrid(xs, zs)
    heights = np.asarray(hill.bed_height(gx, gz), dtype='f8') - 0.03 - hill.tuck(gx, gz)
    dz, dx = np.gradient(heights, step)
    normals = np.stack([-dx, np.ones_like(dx), -dz], axis=2)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    points = np.stack([gx, heights, gz], axis=2)
    cells = np.repeat(np.repeat(coarse, sub, axis=0), sub, axis=1)
    # a cell is steep when the slope across its corners is
    mid = np.hypot(dx, dz)[:-1, :-1] + np.hypot(dx, dz)[1:, 1:]
    patch = value_noise(geometry.seed + 11, (gx[:-1, :-1] + gx[1:, 1:]) / 2.0, (gz[:-1, :-1] + gz[1:, 1:]) / 2.0, 5.0)
    steep = (mid / 2.0 + 0.16 * (patch - 0.5)) > 0.42
    steep &= ~hill.in_face((gx[:-1, :-1] + gx[1:, 1:]) / 2.0, (gz[:-1, :-1] + gz[1:, 1:]) / 2.0)
    uv = np.stack([gx / 1.6, gz / 1.6], axis=2)
    saved = mesh.color
    soil = np.array([0.60, 0.52, 0.40])

    def tint(positions: Array, material: object) -> Array:
        d, reach = hill.band(positions[:, 0], positions[:, 2])
        t = _smooth(d / np.maximum(reach, 1e-3) * 1.6)
        return soil[None, :] * (1.0 - t[:, None]) + t[:, None]  # type: ignore[no-any-return]

    for name, mask in (('hero_scree', cells & steep), ('hero_flank', cells & ~steep)):
        if not mask.any():
            continue
        mesh.materials[name] = geometry._materials[name]
        mesh.color = tint if name == 'hero_flank' else None
        mesh.surface(name, points, normals, uv, cells=mask)
    mesh.color = saved


# -- the causeway ----------------------------------------------------------------------------------------------------------


def _road_line(hill: CliffHill, step: float = 1.5, extra: float = 4.0) -> tuple[Array, Array, Array, Array]:
    """The causeway's centre line sampled every ``step`` metres with ``extra`` more at each end: x, z, the half width and the distance along."""
    path = np.asarray(hill.causeway.points, dtype='f8')
    half = hill._half
    head = path[0] + (path[0] - path[1]) / max(float(np.linalg.norm(path[0] - path[1])), 1e-9) * extra
    tail = path[-1] + (path[-1] - path[-2]) / max(float(np.linalg.norm(path[-1] - path[-2])), 1e-9) * extra
    pts = np.vstack([head, path, tail])
    widths = np.concatenate([[half[0]], half, [half[-1]]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], max(2, int(s[-1] / step)))
    return np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1]), np.interp(t, s, widths), t


def draw_causeway(geometry: HeroGeometry, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
    """The road's surface, level across at the road's height and as wide as the causeway is there, the revetment walls where the road stands
    above the ground, and the stones that edge the road."""
    hill = geometry.site.hill
    x0, z0, x1, z1 = bounds
    saved = mesh.color
    mesh.color = None
    mesh.materials['flagstone'] = geometry._materials['flagstone']
    scale = geometry._materials['flagstone'].scale
    x, z, half, t = _road_line(hill)
    tx, tz = np.gradient(x), np.gradient(z)
    norm = np.maximum(np.hypot(tx, tz), 1e-9)
    nx, nz = -tz / norm, tx / norm
    level = np.asarray(hill.road_level(x, z), dtype='f8')
    for i in range(len(x) - 1):
        mx, mz = (x[i] + x[i + 1]) / 2.0, (z[i] + z[i + 1]) / 2.0
        if not (x0 <= mx < x1 and z0 <= mz < z1):
            continue
        a = np.array([x[i] - nx[i] * half[i], level[i], z[i] - nz[i] * half[i]])
        b = np.array([x[i] + nx[i] * half[i], level[i], z[i] + nz[i] * half[i]])
        c = np.array([x[i + 1] + nx[i + 1] * half[i + 1], level[i + 1], z[i + 1] + nz[i + 1] * half[i + 1]])
        d = np.array([x[i + 1] - nx[i + 1] * half[i + 1], level[i + 1], z[i + 1] - nz[i + 1] * half[i + 1]])
        uv = [(t[i] / scale, -half[i] / scale), (t[i] / scale, half[i] / scale), (t[i + 1] / scale, half[i + 1] / scale), (t[i + 1] / scale, -half[i + 1] / scale)]
        mesh.quad('flagstone', a, b, c, d, cell=40.0, uv=[uv[0], uv[1], uv[2], uv[3]])
    mesh.materials['hero_wall'] = geometry._materials['hero_wall']
    size = geometry._materials['hero_wall'].scale
    for a_top, a_foot, b_top, b_foot in causeway_walls(hill):
        mid = (a_top + b_top) / 2.0
        if not (x0 <= mid[0] < x1 and z0 <= mid[2] < z1):
            continue
        length = float(np.hypot(*(b_top - a_top)[[0, 2]]))
        ha, hb = float(a_top[1] - a_foot[1]), float(b_top[1] - b_foot[1])
        outward = (a_foot + b_foot - a_top - b_top)[[0, 2]] / 2.0
        along = (b_top - a_top)
        facing = float(along[0] * outward[1] - along[2] * outward[0])
        uv = [(0.0, 0.0), (length / size, 0.0), (length / size, hb / size), (0.0, ha / size)]
        corners = [a_foot, b_foot, b_top, a_top]
        if facing > 0.0:
            mesh.quad('hero_wall', *corners, cell=40.0, uv=uv)
        else:
            mesh.quad('hero_wall', *reversed(corners), cell=40.0, uv=list(reversed(uv)))
    mesh.color = saved
    if detail > 1:
        return
    _edge_stones(geometry, mesh, bounds, detail)


def _edge_stones(geometry: HeroGeometry, mesh: MeshBuilder, bounds: Bounds, detail: int) -> None:
    """Flat stones along both edges of the road, a few metres apart: the coping of the walls and the kerb where there is no wall."""
    hill = geometry.site.hill
    x0, z0, x1, z1 = bounds
    x, z, half, _t = _road_line(hill, step=1.0, extra=0.0)
    tx, tz = np.gradient(x), np.gradient(z)
    norm = np.maximum(np.hypot(tx, tz), 1e-9)
    nx, nz = -tz / norm, tx / norm
    level = np.asarray(hill.road_level(x, z), dtype='f8')
    mesh.materials['hero_boulder'] = geometry._materials['hero_boulder']
    gap = 0.0
    for side in (-1.0, 1.0):
        s = Stream(geometry.seed, 'kerb', side)
        along = 0.0
        for i in range(len(x)):
            along += 1.0
            if along < gap:
                continue
            along = 0.0
            gap = s.uniform(1.4, 2.8)
            radius = s.uniform(0.16, 0.3)
            # the stone's inner half lies on the road and its outer half on the coping of the wall
            reach = half[i] - 0.3 * radius
            px, pz = x[i] + nx[i] * side * reach, z[i] + nz[i] * side * reach
            if not (x0 <= px < x1 and z0 <= pz < z1):
                continue
            place_stone(mesh, 'hero_boulder', 'block', s.integer(0, STONE_VARIANTS - 1), 0 if detail else 1,
                        (px, float(level[i]) - 0.02, pz), radius, s.uniform(0.0, math.tau), detail)


# -- the whole hill --------------------------------------------------------------------------------------------------------


def draw_hill(geometry: HeroGeometry, mesh: MeshBuilder, bounds: Bounds, detail: int, cell: float) -> None:
    """The hill's rock faces, flank, stones, plants and causeway inside ``bounds`` at level of detail ``detail`` (0 near, 2 far).

    ``cell`` is the town's ground cell at that level: the flank is drawn on the same lattice, so the flank and the ground beside it meet.
    """
    hill = geometry.site.hill
    for name in HILL_MATERIALS:
        mesh.materials[name] = geometry._materials[name]
    spacing, riser_rows, tread_rows = FACE_DETAIL[detail]
    rock_face(mesh, hill, bounds, spacing=spacing, riser_rows=riser_rows, tread_rows=tread_rows, materials=FACE_MATERIAL, talus='hero_scree',
              skip=lambda x, z: hill.on_causeway(x, z, 0.3))
    draw_flank(geometry, mesh, bounds, cell)
    draw_causeway(geometry, mesh, bounds, detail)
    rock = geometry.__dict__.get('_hillrock')
    if rock is None:
        rock = geometry.__dict__['_hillrock'] = HillRock(hill, geometry.seed)
    rock.draw_stones(mesh, bounds, detail)
    rock.draw_growth(geometry, mesh, bounds, detail)
