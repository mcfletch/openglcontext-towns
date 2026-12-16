"""The empire's paved road from the gate, through the fields and into the forest: where it runs, the ground it is built on, and
its stones.

It is the road whose slabs show through the gate lane. Outside the gate it runs straight and due south on a raised, cambered
bed, with a kerb, a shoulder and a shallow ditch each side, in a cutting where the land stands above its grade and on a bank
where the land falls below it. The paving is large fitted stones. Some have been taken for building, more of them near the
town, and the gravel of the bed shows where they were; a milestone leans beside it. Metres, x east and z south; no GL.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.materials import MaterialLibrary
from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.rng import Stream

__all__ = ['ImperialRoad', 'Stone', 'road_materials', 'ROAD_X', 'START', 'PAVED', 'END', 'HALF', 'KERB', 'CORRIDOR', 'BED_DEPTH',
           'COLUMNS', 'MILESTONES']

Array = np.ndarray
Height = Callable[[Array, Array], Array]

#: The road's middle, the gate's own axis, x.
ROAD_X = 0.0
#: Where the road's earthworks begin (the gate), where its stones begin, and where both end far past the deepest of the forest.
START = 156.0
PAVED = 160.0
END = 468.0
#: Metres from the middle to: the edge of the paving, of the kerb, of the shoulder, the bottom of the ditch, the foot of the
#: bank, and the edge of the ground the road shapes.
HALF = 2.5
KERB = 2.85
SHOULDER = 3.6
DITCH = 4.6
BANK = 6.0
CORRIDOR = 12.0
#: The fall from the crown to the edge of the paving, how far the bed lies under the stones' faces, and how high the crown is
#: raised over its grade in the open.
CAMBER = 0.08
BED_DEPTH = 0.07
LIFT = 0.36
#: The stations across the road at which its ground has a vertex, metres from the middle.
COLUMNS = tuple(sorted({sign * o for sign in (-1.0, 1.0) for o in (0.0, 1.25, HALF, KERB, SHOULDER, DITCH, BANK, 8.0, CORRIDOR)}))
#: The milestones: z, the side of the road they stand on, and how far they lean from upright, radians.
MILESTONES = ((214.0, 1.0, 0.16), (338.0, -1.0, 0.5))

#: The paving's three stones and their shares.
_STONES = (('road_stone', 0.55), ('road_stone_dark', 0.3), ('road_stone_moss', 0.15))


def _smooth(t: Array | float) -> Array:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def road_materials(library: MaterialLibrary) -> None:
    """Add the road's stones, the gravel of its bed and the earth of its shoulders."""
    stone = library['rock_pale']
    for name, tint, scale in (('road_stone', (0.56, 0.53, 0.48), 1.9), ('road_stone_dark', (0.40, 0.39, 0.37), 1.5),
                              ('road_stone_moss', (0.38, 0.43, 0.27), 1.7)):
        library.add(stone.tinted(name, tint, scale=scale))
    library.add(library['gravel'].tinted('road_gravel', (0.66, 0.58, 0.46)))
    library.add(library['gravel'].tinted('road_earth', (0.42, 0.34, 0.24)))


@dataclass(frozen=True)
class Stone:
    """One paving or kerb stone: its outline (n, 2) in (x, z), how far its face stands above the road's surface, the slope of its
    face along x and z, and its material."""

    outline: Array
    rise: float
    tilt: tuple[float, float]
    material: str


class ImperialRoad:
    """The road over the land ``terrain(x, z)`` gives, from the seed, with the forest beginning at z ``forest``."""

    def __init__(self, terrain: Height, seed: int, forest: float) -> None:
        self.terrain = terrain
        self.seed = seed
        self.forest = forest
        zs = np.arange(START - 48.0, END + 48.0, 4.0)
        raw = np.asarray(terrain(np.full(zs.shape, ROAD_X), zs), dtype='f8')
        kernel = np.exp(-0.5 * (np.arange(-12, 13) / 6.0) ** 2)
        smooth = np.convolve(np.pad(raw, 12, mode='edge'), kernel / kernel.sum(), mode='valid')
        # the grade leaves the land's own level over the first thirty metres and returns to it at the far end
        share = _smooth((zs - PAVED) / 30.0) * _smooth((END - zs) / 30.0)
        self._grade = (zs, raw + (smooth - raw) * share)

    def crown(self, z: Array) -> Array:
        """The height of the middle of the paving at ``z``."""
        z = np.asarray(z, dtype='f8')
        lift = np.interp(z, [START, PAVED, PAVED + 24.0, self.forest + 40.0, self.forest + 110.0, END - 16.0, END],
                         [0.03, 0.05, LIFT, LIFT - 0.06, 0.17, 0.1, 0.02])
        return np.interp(z, *self._grade) + lift  # type: ignore[no-any-return]

    def within(self, x: Array, z: Array) -> Array:
        """Whether each point is on the ground the road shapes."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        return (np.abs(x - ROAD_X) < CORRIDOR) & (z > START) & (z < END)

    def ground(self, x: Array, z: Array) -> Array:
        """The earth at (x, z): the land, and across the road its bed, shoulders, ditches and banks. Under the paving it is the
        bed, ``BED_DEPTH`` below the stones' faces."""
        x, z = np.broadcast_arrays(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8'))
        t = np.asarray(self.terrain(x, z), dtype='f8')
        o = np.abs(x - ROAD_X)
        crown = self.crown(z)
        edge = crown - CAMBER
        ends = _smooth((z - PAVED) / 10.0) * _smooth((END - z) / 24.0)
        depth = np.interp(z, [self.forest, self.forest + 60.0], [0.34, 0.14]) * ends
        ditch = np.minimum(t, edge) - depth
        middle = ditch + (t - ditch) * 0.5
        out = np.select(
            [o <= HALF, o <= KERB, o <= SHOULDER, o <= DITCH, o <= BANK, o < CORRIDOR],
            [crown - CAMBER * (o / HALF) ** 2 - BED_DEPTH,
             edge - BED_DEPTH,
             edge - 0.01 - 0.11 * (o - KERB) / (SHOULDER - KERB),
             edge - 0.12 + (ditch - edge + 0.12) * (o - SHOULDER) / (DITCH - SHOULDER),
             ditch + (middle - ditch) * (o - DITCH) / (BANK - DITCH),
             middle + (t - middle) * _smooth((o - BANK) / (CORRIDOR - BANK))],
            t)
        return np.where((z > START) & (z < END), out, t)  # type: ignore[no-any-return]

    def surface(self, x: Array, z: Array) -> Array:
        """What is stood on at (x, z): the faces of the paving where it runs, and the earth elsewhere."""
        x, z = np.broadcast_arrays(np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8'))
        o = np.abs(x - ROAD_X)
        paved = (o <= KERB) & (z >= PAVED) & (z <= END - 8.0)
        face = self.crown(z) - CAMBER * np.minimum(o / HALF, 1.0) ** 2
        return np.where(paved, face, self.ground(x, z))  # type: ignore[no-any-return]

    # -- the stones ----------------------------------------------------------------------------------------------------

    def stones(self) -> Iterator[Stone]:
        """The paving, row by row from the gate: fitted stones, each row's ends and sides shared with its neighbours, less those
        taken away; then the kerb."""
        yield from self._paving()
        yield from self._kerb()

    def _paving(self) -> Iterator[Stone]:
        stream = Stream(self.seed, 'imperial', 'paving')
        stations = np.linspace(-HALF, HALF, 9)
        names, shares = [n for n, _ in _STONES], [w for _, w in _STONES]

        def boundary(row: int, z: float) -> Array:
            s = stream.child('joint', row)
            return z + np.array([s.child(k).uniform(-0.13, 0.13) for k in range(len(stations))])

        z, row = PAVED, 0
        near = boundary(row, z)
        while z < END - 9.0:
            z += stream.child('length', row).uniform(0.7, 1.2)
            far = boundary(row + 1, z)
            cuts = [(-HALF, -HALF)]
            x = -HALF
            k = 0
            while True:
                s = stream.child('cut', row, k)
                x += s.child('width').uniform(0.72, 1.4)
                k += 1
                if x > HALF - 0.55:
                    break
                lean = s.child('lean').uniform(-0.14, 0.14)
                cuts.append((x - lean, x + lean))
            cuts.append((HALF, HALF))
            for index, ((a0, a1), (b0, b1)) in enumerate(zip(cuts, cuts[1:])):
                s = stream.child('stone', row, index)
                m0, m1 = (a0 + b0) / 2.0 + s.child('m0').uniform(-0.12, 0.12), (a1 + b1) / 2.0 + s.child('m1').uniform(-0.12, 0.12)
                front = [(x, float(np.interp(x, stations, near))) for x in (a0, m0, b0)]
                back = [(x, float(np.interp(x, stations, far))) for x in (b1, m1, a1)]
                if self._taken(s, ROAD_X + m0, z):
                    continue
                material = s.child('material').choice(names, shares)
                rise = s.child('rise').uniform(-0.016, 0.014)
                tilt = (s.child('tx').uniform(-0.018, 0.018), s.child('tz').uniform(-0.018, 0.018))
                if s.child('cracked').chance(0.09):
                    for half, out in ((front[:2] + back[1:], -1.0), (front[1:] + back[:2], 1.0)):
                        outline = np.array(half) + (ROAD_X + out * 0.012, 0.0)
                        yield Stone(outline, rise - 0.006 * (out > 0), (tilt[0] + out * 0.014, tilt[1]), material)
                else:
                    yield Stone(np.array(front + back) + (ROAD_X, 0.0), rise, tilt, material)
            near = far
            row += 1

    def _taken(self, stream: Stream, x: float, z: float) -> bool:
        """Whether the stone at (x, z) has been carried off: more of them near the town, and in patches."""
        patch = math.sin(z * 0.19 + 1.3 * x) * math.sin(z * 0.071 - 0.6 * x + 2.0)
        nearness = float(np.clip((230.0 - z) / 60.0, 0.0, 1.0))
        return stream.child('taken').chance(0.025 + 0.3 * max(patch - 0.45, 0.0) + 0.05 * nearness)

    def _kerb(self) -> Iterator[Stone]:
        stream = Stream(self.seed, 'imperial', 'kerb')
        for side in (-1.0, 1.0):
            z, k = PAVED, 0
            while z < END - 9.0:
                s = stream.child(int(side), k)
                length = s.child('length').uniform(0.8, 1.7)
                k += 1
                if not s.child('gone').chance(0.07 + 0.1 * float(np.clip((230.0 - z) / 60.0, 0.0, 1.0))):
                    out = s.child('shift').uniform(-0.02, 0.05) if s.child('loose').chance(0.85) else s.child('far').uniform(0.08, 0.3)
                    a, b = HALF + 0.015 + out, KERB + out
                    corners = [(side * a, z), (side * b, z + 0.02), (side * b, z + length - 0.04), (side * a, z + length - 0.02)]
                    yield Stone(np.array(corners) + (ROAD_X, 0.0), 0.065 + s.child('rise').uniform(-0.03, 0.02),
                                (s.child('tx').uniform(-0.03, 0.03), s.child('tz').uniform(-0.03, 0.03)), 'road_stone_dark')
                z += length

    # -- drawing -------------------------------------------------------------------------------------------------------

    def draw(self, mesh: MeshBuilder, z0: float, z1: float) -> None:
        """The stones whose middle lies in z ``z0`` to ``z1``, and the milestones among them."""
        parts: dict[str, list[tuple[Array, Array, Array]]] = {}
        for stone in self.stones():
            middle = stone.outline.mean(axis=0)
            if z0 <= middle[1] < z1:
                parts.setdefault(stone.material, []).append(self._solid(stone, middle))
        for material, faces in parts.items():
            _draw(mesh, material, faces)
        for z, side, lean in MILESTONES:
            if z0 <= z < z1:
                self._milestone(mesh, z, side, lean)
        self._spoil(mesh, z0, z1)

    def _solid(self, stone: Stone, middle: Array) -> tuple[Array, Array, Array]:
        """The stone's faces as flat triangles: a crowned top, worn edges round it and its sides down into the bed."""
        outline = stone.outline
        # clockwise in (x, z) faces up
        area = float(np.sum(outline[:, 0] * np.roll(outline[:, 1], -1) - np.roll(outline[:, 0], -1) * outline[:, 1]))
        if area > 0:
            outline = outline[::-1]
        away = outline - middle
        reach = np.maximum(np.linalg.norm(away, axis=1), 0.05)[:, None]
        rim = middle + away * (1.0 - 0.016 / reach)
        face = middle + away * (1.0 - 0.07 / reach)

        def lift(points: Array, drop: float) -> Array:
            y = self.surface(points[:, 0], points[:, 1]) + stone.rise - drop
            y = y + (points[:, 0] - middle[0]) * stone.tilt[0] + (points[:, 1] - middle[1]) * stone.tilt[1]
            return np.stack([points[:, 0], y, points[:, 1]], axis=1)  # type: ignore[no-any-return]

        top = lift(face, 0.0)
        edge = lift(rim, 0.022)
        foot = lift(rim, BED_DEPTH + 0.05)
        centre = lift(middle[None], -0.008)[0]
        n = len(outline)
        k = (np.arange(n) + 1) % n
        fan = np.stack([np.broadcast_to(centre, (n, 3)), top, top[k]], axis=1)
        worn = np.concatenate([np.stack([top, edge, edge[k]], axis=1), np.stack([top, edge[k], top[k]], axis=1)])
        sides = np.concatenate([np.stack([edge, foot, foot[k]], axis=1), np.stack([edge, foot[k], edge[k]], axis=1)])
        flat = np.concatenate([fan, worn])
        uv_flat = flat[:, :, [0, 2]]
        uv_sides = np.stack([sides[:, :, 0] + sides[:, :, 2], sides[:, :, 1]], axis=2)
        triangles = np.concatenate([flat, sides])
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        # each stone takes its own part of the picture
        shift = np.array([middle[1] * 0.37, middle[0] * 0.61])
        return triangles, normals, np.concatenate([uv_flat, uv_sides]) + shift

    def _spoil(self, mesh: MeshBuilder, z0: float, z1: float) -> None:
        """Paving stones prised up and left beside the road, lying askew on the shoulder and in the ditch."""
        stream = Stream(self.seed, 'imperial', 'spoil')
        for k in range(26):
            s = stream.child(k)
            z = PAVED + 4.0 + 230.0 * s.child('z').uniform(0.0, 1.0) ** 1.6
            if not z0 <= z < z1:
                continue
            x = ROAD_X + s.child('side').choice((-1.0, 1.0)) * s.child('o').uniform(3.2, 5.6)
            yaw = s.child('yaw').uniform(0.0, math.tau)
            turn = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            half = np.array([s.child('w').uniform(0.25, 0.5), s.child('d').uniform(0.22, 0.42)])
            outline = np.array([(-1, -1), (1, -0.8), (1.05, 0.9), (0.1, 1.1), (-0.9, 0.85)]) * half @ turn.T + (x, z)
            ground = float(self.ground(np.array(x), np.array(z)))
            rise = ground + 0.07 - float(self.surface(np.array(x), np.array(z)))
            tilt = (s.child('tx').uniform(-0.22, 0.22), s.child('tz').uniform(-0.22, 0.22))
            _draw(mesh, 'road_stone_dark', [self._solid(Stone(outline, rise, tilt, 'road_stone_dark'), outline.mean(axis=0))])

    def _milestone(self, mesh: MeshBuilder, z: float, side: float, lean: float) -> None:
        """A squat round stone pillar by the shoulder, leaning."""
        x = ROAD_X + side * 4.05
        foot = np.array([x, float(self.ground(np.array(x), np.array(z))) - 0.15, z])
        up = np.array([side * math.sin(lean), math.cos(lean), 0.25 * math.sin(lean)])
        up /= np.linalg.norm(up)
        across = np.cross(up, (0.0, 0.0, 1.0))
        across /= np.linalg.norm(across)
        along = np.cross(across, up)
        angle = np.arange(12) * math.tau / 12
        ring = np.cos(angle)[:, None] * across - np.sin(angle)[:, None] * along
        levels = ((0.0, 0.3), (0.3, 0.3), (0.34, 0.25), (1.25, 0.22), (1.4, 0.17), (1.47, 0.05))
        rings = [foot + up * h + ring * r for h, r in levels]
        k = (np.arange(12) + 1) % 12
        faces = np.concatenate([np.stack(tri, axis=1) for low, high in zip(rings, rings[1:])
                                for tri in ((low, low[k], high[k]), (low, high[k], high))])
        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        uv = np.stack([faces[:, :, 0] + faces[:, :, 2], faces[:, :, 1]], axis=2)
        _draw(mesh, 'road_stone_moss', [(faces, normals, uv)])


def _draw(mesh: MeshBuilder, material: str, faces: list[tuple[Array, Array, Array]]) -> None:
    """Add flat triangles (t, 3, 3) with their face normals (t, 3) and texture places in metres (t, 3, 2)."""
    positions = np.concatenate([f[0] for f in faces])
    normals = np.concatenate([f[1] for f in faces])
    uvs = np.concatenate([f[2] for f in faces]) / mesh.materials[material].scale
    count = len(positions)
    mesh.triangles(material, positions.reshape(-1, 3), np.repeat(normals, 3, axis=0), uvs.reshape(-1, 2),
                   np.arange(count * 3).reshape(-1, 3))
