"""A flat-topped hill with rock faces on some sides and one graded way up, as a terrain.

:class:`CliffHill` wraps a base terrain. The platform on its top is a rounded rectangle at a fixed height. Outside the platform's edge
the ground falls to the base terrain by a profile that depends on which way the edge faces:

* ``cliff``: a face about 80 degrees steep with crags and strata, and a talus apron at its foot;
* ``scree``: a broken slope of about 55 degrees, which opens between two cliffs where the edge turns a corner;
* ``scarp``: a dressed or earthen bank of about 56 degrees on the side the way up leaves from.

Every profile is steeper than the 50 degrees a walker climbs, so the only way onto the platform is the :class:`Causeway`: a
graded road on fill, 3 to 5 m wide, that starts at the platform's edge and ends on the base terrain. The causeway is part of the height
function, so a walker and a building both see it. Its sides are vertical; :func:`causeway_walls` draws the revetment that holds them.

:func:`rock_face` builds the mesh of the faces: strips along the platform's edge, each row on the true height function, so the face is
the surface a walker meets. The ground mesh leaves the band :meth:`CliffHill.in_band` to it.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.noise import fractal_noise
from openglcontext_towns.terrain import Terrain

__all__ = ['Platform', 'Face', 'Causeway', 'CliffHill', 'rock_face', 'causeway_walls', 'FACE_KINDS']

Array = np.ndarray

#: The kinds of face a platform edge can have.
FACE_KINDS = ('cliff', 'scree', 'scarp')
#: The steepest ground a walker climbs, rise over run: 50 degrees.
WALKABLE = math.tan(math.radians(50.0))


def _smooth(t: Array) -> Array:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Platform:
    """The hill's flat top: a rounded rectangle ``half`` metres each way from ``centre`` (x, z), its corners ``corner`` metres in radius, at ``top`` metres."""

    centre: tuple[float, float]
    half: tuple[float, float]
    corner: float
    top: float

    def signed_distance(self, x: Array, z: Array) -> Array:
        """Metres from the platform's edge: negative inside, positive outside."""
        qx = np.abs(np.asarray(x, dtype='f8') - self.centre[0]) - (self.half[0] - self.corner)
        qz = np.abs(np.asarray(z, dtype='f8') - self.centre[1]) - (self.half[1] - self.corner)
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qz, 0.0))
        return outside + np.minimum(np.maximum(qx, qz), 0.0) - self.corner

    def normal_angle(self, x: Array, z: Array) -> Array:
        """The direction the edge nearest each point faces, in radians from +z toward +x (0 faces +z, pi/2 faces +x)."""
        qx = np.asarray(x, dtype='f8') - self.centre[0]
        qz = np.asarray(z, dtype='f8') - self.centre[1]
        nx = np.sign(qx) * np.maximum(np.abs(qx) - (self.half[0] - self.corner), 0.0)
        nz = np.sign(qz) * np.maximum(np.abs(qz) - (self.half[1] - self.corner), 0.0)
        # inside the straight part of a side one of the two is zero; deep inside both are, and the larger offset names the side
        flat = (nx == 0.0) & (nz == 0.0)
        nx = np.where(flat, np.where(np.abs(qx) / self.half[0] > np.abs(qz) / self.half[1], np.sign(qx), 0.0), nx)
        nz = np.where(flat, np.where(np.abs(qx) / self.half[0] > np.abs(qz) / self.half[1], 0.0, np.sign(qz)), nz)
        return np.arctan2(nx, nz)

    def contour(self, spacing: float) -> tuple[Array, Array]:
        """Points on the edge about ``spacing`` metres apart, counter-clockwise from +z, and the outward unit normal at each (n, 2)."""
        r = self.corner
        ax, az = self.half[0] - r, self.half[1] - r
        pieces: list[tuple[Array, Array]] = []

        def side(a: Array, b: Array, normal: tuple[float, float]) -> None:
            n = max(1, round(float(np.linalg.norm(b - a)) / spacing))
            t = (np.arange(n) / n)[:, None]
            pieces.append((a + (b - a) * t, np.tile(normal, (n, 1))))

        def arc(centre: tuple[float, float], start: float) -> None:
            n = max(2, round(r * math.pi / 2.0 / spacing))
            angles = start + (np.arange(n) / n) * math.pi / 2.0
            normals = np.stack([np.sin(angles), np.cos(angles)], axis=1)
            pieces.append((np.array(centre) + normals * r, normals))

        cx, cz = self.centre
        # +z side (running toward +x as seen with z down is the angle sweep), then the corners in turn
        side(np.array([cx - ax, cz + self.half[1]]), np.array([cx + ax, cz + self.half[1]]), (0.0, 1.0))
        arc((cx + ax, cz + az), 0.0)
        side(np.array([cx + self.half[0], cz + az]), np.array([cx + self.half[0], cz - az]), (1.0, 0.0))
        arc((cx + ax, cz - az), math.pi / 2.0)
        side(np.array([cx + ax, cz - self.half[1]]), np.array([cx - ax, cz - self.half[1]]), (0.0, -1.0))
        arc((cx - ax, cz - az), math.pi)
        side(np.array([cx - self.half[0], cz - az]), np.array([cx - self.half[0], cz + az]), (-1.0, 0.0))
        arc((cx - ax, cz + az), 3.0 * math.pi / 2.0)
        return np.concatenate([p for p, _ in pieces]), np.concatenate([n for _, n in pieces])


@dataclass(frozen=True)
class Face:
    """One kind of face over a range of directions: ``kind`` for the edge facing ``angle`` (from +z toward +x) within ``half_width`` radians."""

    angle: float
    half_width: float
    kind: str


@dataclass(frozen=True)
class Causeway:
    """The graded way up: a polyline from the platform's edge to the base, ``width`` metres across, rising at a constant grade.

    ``points`` run from the top to the foot. The road's level falls linearly from the platform's height at the first point to the
    base terrain's height at the last, and is never below the base terrain plus ``clearance`` along the way.
    """

    points: tuple[tuple[float, float], ...]
    width: float = 4.4


#: How steep each kind of face is at its steepest, rise over run, and how far its talus apron reaches, metres.
PROFILES = {'cliff': (6.0, 8.0), 'scree': (1.45, 0.0), 'scarp': (1.5, 0.0)}
#: How much of a cliff's height is left as talus at its foot.
TALUS = 0.12


class CliffHill:
    """``base`` with a hill on it: a platform, its faces and the causeway.

    ``faces`` say what each side of the platform is; directions between them are ``scree``. The front is the direction the causeway
    leaves in, and faces it with a ``scarp``.
    """

    def __init__(self, base: Terrain, platform: Platform, faces: Sequence[Face], causeway: Causeway, *, seed: int = 1,
                 crag: float = 0.9, clearance: float = 0.15) -> None:
        self.base = base
        self.platform = platform
        self.faces = tuple(faces)
        self.causeway = causeway
        self.seed = seed
        self.crag = crag
        self._path = np.asarray(causeway.points, dtype='f8')
        seg = np.linalg.norm(np.diff(self._path, axis=0), axis=1)
        self._along = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self._along[-1])
        end = self._path[-1]
        foot = float(base.height(np.array([end[0]]), np.array([end[1]]))[0])
        self.foot_level = foot
        self.grade = (platform.top - foot) / self.length
        # the road's level at each vertex of its polyline: linear, lifted clear of the ground it crosses
        level = platform.top - (platform.top - foot) * self._along / self.length
        ground = base.height(self._path[:, 0], self._path[:, 1])
        lift = np.where(np.arange(len(level)) < len(level) - 1, ground + clearance, -np.inf)
        self._level = np.maximum(level, lift)
        self._level[0] = platform.top
        self._level[-1] = foot

    # -- the profile of each face --------------------------------------------------------------------------------------

    def run(self, kind: str, rise: Array | float) -> Array | float:
        """The horizontal reach of a ``kind`` face that falls ``rise`` metres."""
        steep = PROFILES[kind][0]
        if kind == 'cliff':
            return 0.2 * rise
        return 1.5 * rise / steep

    def _weights(self, angle: Array) -> dict[str, Array]:
        out: dict[str, Array] = {}
        for face in self.faces:
            delta = np.abs((angle - face.angle + math.pi) % (2.0 * math.pi) - math.pi)
            window = 1.0 - _smooth((delta - face.half_width) / math.radians(7.0))
            out[face.kind] = np.maximum(out.get(face.kind, 0.0), window)
        covered = np.zeros_like(angle)
        for w in out.values():
            covered = np.maximum(covered, w)
        out['scree'] = np.maximum(out.get('scree', 0.0), 1.0 - covered)
        return out

    def kind_at(self, x: Array, z: Array) -> Array:
        """The dominant kind of face (one of :data:`FACE_KINDS`) of the platform edge nearest each point."""
        weights = self._weights(self.platform.normal_angle(x, z))
        names = np.array(FACE_KINDS)
        stack = np.stack([weights.get(k, np.zeros(np.shape(x))) for k in FACE_KINDS])
        return names[np.argmax(stack, axis=0)]

    def ground(self, x: Array, z: Array) -> Array:
        """The hill's height without the causeway: the platform, its faces and the base terrain."""
        base = np.asarray(self.base.height(x, z), dtype='f8')
        sd = self.platform.signed_distance(x, z)
        d = np.maximum(sd, 0.0)
        rise = np.maximum(self.platform.top - base, 0.5)
        weights = self._weights(self.platform.normal_angle(x, z))
        total = sum(weights.values())
        crags = (fractal_noise(self.seed + 5, np.asarray(x) * 1.0, np.asarray(z) * 1.0, 11.0, 2) - 0.5) * 2.0
        f = np.zeros_like(base)
        for kind, w in weights.items():
            shape = d + (self.crag * crags if kind == 'cliff' else 0.0)
            shape = np.maximum(shape, 0.0)
            run = self.run(kind, rise)
            t = shape / run
            if kind == 'cliff':
                # the face, a few ledges where the strata break, and the talus tail
                face = 1.0 - _smooth(t) + 0.035 * np.sin(2.0 * math.pi * 5.0 * np.clip(t, 0, 1)) * (1.0 - np.abs(2.0 * np.clip(t, 0, 1) - 1.0))
                profile = (1.0 - TALUS) * face + TALUS * np.exp(-shape / PROFILES['cliff'][1])
            else:
                profile = 1.0 - _smooth(t)
            f = f + w * profile
        f = np.where(sd <= 0.0, 1.0, np.clip(f / np.maximum(total, 1e-6), 0.0, 1.0))
        return base + (self.platform.top - base) * f

    # -- the causeway --------------------------------------------------------------------------------------------------

    def _nearest(self, x: Array, z: Array) -> tuple[Array, Array]:
        """For each point, its distance to the causeway's centre line and the road's level at the nearest point on it."""
        shape = np.broadcast(x, z).shape
        px = np.broadcast_to(np.asarray(x, dtype='f8'), shape).ravel()
        pz = np.broadcast_to(np.asarray(z, dtype='f8'), shape).ravel()
        best = np.full(px.shape, np.inf)
        level = np.zeros(px.shape)
        for i in range(len(self._path) - 1):
            a, b = self._path[i], self._path[i + 1]
            ab = b - a
            t = np.clip(((px - a[0]) * ab[0] + (pz - a[1]) * ab[1]) / float(ab @ ab), 0.0, 1.0)
            d = np.hypot(px - (a[0] + t * ab[0]), pz - (a[1] + t * ab[1]))
            closer = d < best
            best = np.where(closer, d, best)
            level = np.where(closer, self._level[i] + (self._level[i + 1] - self._level[i]) * t, level)
        return best.reshape(shape), level.reshape(shape)

    def on_causeway(self, x: Array, z: Array, margin: float = 0.0) -> Array:
        """Whether each point is within the causeway's width (plus ``margin`` each side)."""
        d, _ = self._nearest(x, z)
        return d <= self.causeway.width / 2.0 + margin

    def road_level(self, x: Array, z: Array) -> Array:
        """The causeway's surface level at the nearest point on its centre line."""
        return self._nearest(x, z)[1]

    # -- the terrain protocol ------------------------------------------------------------------------------------------

    def height(self, x: Array, z: Array) -> Array:
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        h = self.ground(x, z)
        d, level = self._nearest(x, z)
        # the causeway's surface lies over whatever is there, but not through the platform's own ground beyond its edge
        return np.where(d <= self.causeway.width / 2.0, np.maximum(h, level), h)

    def water(self, x: Array, z: Array) -> Array:
        return self.base.water(x, z)

    # -- where the faces are -------------------------------------------------------------------------------------------

    def band(self, x: Array, z: Array) -> tuple[Array, Array]:
        """For each point, how far outside the platform's edge it is, and how far the face and its talus reach there (metres)."""
        d = self.platform.signed_distance(x, z)
        base = np.asarray(self.base.height(x, z), dtype='f8')
        rise = np.maximum(self.platform.top - base, 0.5)
        weights = self._weights(self.platform.normal_angle(x, z))
        reach = np.zeros_like(d)
        for kind, w in weights.items():
            run = self.run(kind, rise)
            reach = np.maximum(reach, np.where(w > 0.05, run + (PROFILES['cliff'][1] * 1.2 if kind == 'cliff' else 0.0) + 1.5, 0.0))
        return d, reach

    def in_band(self, x: Array, z: Array, inside: float = 1.2) -> Array:
        """Whether each point is on the hill's top-edge band or on a face and its apron: ground there is drawn by :func:`rock_face`."""
        d, reach = self.band(x, z)
        return (d > -inside) & (d < reach)

    def on_platform(self, x: Array, z: Array) -> Array:
        """Whether each point is on the flat top."""
        return self.platform.signed_distance(x, z) <= 0.0


# -- meshes ------------------------------------------------------------------------------------------------------------

#: The material of each kind of face.
FACE_MATERIAL = {'cliff': 'stone_grey', 'scree': 'stone_rubble', 'scarp': 'stone_blocks'}


def rock_face(mesh: MeshBuilder, hill: CliffHill, bounds: tuple[float, float, float, float], *, spacing: float = 1.25,
              materials: dict[str, str] | None = None, skip: Callable[[Array, Array], Array] | None = None) -> int:
    """Add the hill's faces inside ``bounds`` (x0, z0, x1, z1) to ``mesh``, as strips along the platform's edge; returns the quads added.

    Each strip runs from just inside the lip to the foot of the talus. Its rows lie on the hill's own height function, so the strip is the
    surface a walker meets, and its texture coordinates are metres along the edge and metres up, which keeps the rock's strata level.
    ``skip(x, z)`` says where a column is left out (where the causeway joins the hill).
    """
    material = {**FACE_MATERIAL, **(materials or {})}
    x0, z0, x1, z1 = bounds
    points, normals = hill.platform.contour(spacing)
    count = len(points)
    angle = hill.platform.normal_angle(points[:, 0] + normals[:, 0] * 0.01, points[:, 1] + normals[:, 1] * 0.01)
    weights = hill._weights(angle)
    kinds = np.array(FACE_KINDS)[np.argmax(np.stack([weights.get(k, np.zeros(count)) for k in FACE_KINDS]), axis=0)]
    base = np.asarray(hill.base.height(points[:, 0], points[:, 1]), dtype='f8')
    rise = np.maximum(hill.platform.top - base, 0.5)
    # rows: just inside the lip, the lip, then the face in even steps of height, then the talus
    unit = np.array([-1.0, 0.0, 0.08, 0.2, 0.35, 0.5, 0.65, 0.8, 0.92, 1.0, 1.25, 1.7, 2.3, 3.0, 4.0])
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0, append=points[:1]), axis=1)[:-1])])
    added = 0
    saved = mesh.color
    mesh.color = None
    rows = []
    for k in range(count):
        run = hill.run(str(kinds[k]), rise[k])
        d = np.where(unit < 0, unit * 1.0, np.minimum(unit, 1.0) * run + np.maximum(unit - 1.0, 0.0) * (PROFILES['cliff'][1] * 0.6 if kinds[k] == 'cliff' else run * 0.8))
        xs = points[k, 0] + normals[k, 0] * d
        zs = points[k, 1] + normals[k, 1] * d
        ys = hill.height(xs, zs)
        rows.append((np.stack([xs, ys, zs], axis=1), kinds[k], np.abs(d)))
    for k in range(count):
        a, kind_a, out_a = rows[k]
        b, _kind_b, out_b = rows[(k + 1) % count]
        mid_x, mid_z = (a[:, 0].mean() + b[:, 0].mean()) / 2.0, (a[:, 2].mean() + b[:, 2].mean()) / 2.0
        if not (x0 - 25.0 <= mid_x <= x1 + 25.0 and z0 - 25.0 <= mid_z <= z1 + 25.0):
            continue
        s0 = float(along[k])
        s1 = float(along[k + 1]) if k + 1 < count else float(along[k] + spacing)
        name = material[str(kind_a)]
        scale = mesh.materials[name].scale if name in mesh.materials else 1.6
        for j in range(len(unit) - 1):
            if skip is not None and bool(skip(np.array([a[j, 0], b[j, 0], a[j + 1, 0], b[j + 1, 0]]),
                                              np.array([a[j, 2], b[j, 2], a[j + 1, 2], b[j + 1, 2]])).any()):
                continue
            inside = [a[j], b[j], b[j + 1], a[j + 1]]
            cx = sum(p[0] for p in inside) / 4.0
            cz = sum(p[2] for p in inside) / 4.0
            if not (x0 <= cx < x1 and z0 <= cz < z1):
                continue
            # up the face the picture follows the height; across the talus, where the ground is nearly level, it follows the distance out
            uv = [(s0 / scale, (a[j, 1] + out_a[j]) / scale), (s1 / scale, (b[j, 1] + out_b[j]) / scale), (s1 / scale, (b[j + 1, 1] + out_b[j + 1]) / scale),
                  (s0 / scale, (a[j + 1, 1] + out_a[j + 1]) / scale)]
            # wound so the face looks outward: the outward normal points the way the strip's rows run
            mesh.quad(name, inside[3], inside[2], inside[1], inside[0], cell=40.0, uv=[uv[3], uv[2], uv[1], uv[0]])
            added += 1
    mesh.color = saved
    return added


def causeway_walls(hill: CliffHill, *, step: float = 2.0) -> list[tuple[Array, Array, Array, Array]]:
    """The revetment on each side of the causeway as segments ``(a_top, a_foot, b_top, b_foot)``, each a 3-vector, where the road stands above the ground.

    The top of a wall is the road's level and its foot is the ground beside the road, so the wall is as tall as the fill.
    """
    path = np.asarray(hill.causeway.points, dtype='f8')
    half = hill.causeway.width / 2.0
    out: list[tuple[Array, Array, Array, Array]] = []
    total = hill.length
    samples = max(2, int(total / step) + 1)
    s = np.linspace(0.0, total, samples)
    x = np.interp(s, hill._along, path[:, 0])
    z = np.interp(s, hill._along, path[:, 1])
    level = np.interp(s, hill._along, hill._level)
    tangent = np.stack([np.gradient(x), np.gradient(z)], axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    for side in (-1.0, 1.0):
        ex = x + normal[:, 0] * side * (half + 0.05)
        ez = z + normal[:, 1] * side * (half + 0.05)
        fx = x + normal[:, 0] * side * (half + 1.5)
        fz = z + normal[:, 1] * side * (half + 1.5)
        foot = np.asarray(hill.ground(fx, fz), dtype='f8') - 0.35
        for i in range(samples - 1):
            if level[i] - foot[i] < 0.25 and level[i + 1] - foot[i + 1] < 0.25:
                continue
            out.append((np.array([ex[i], level[i], ez[i]]), np.array([ex[i], foot[i], ez[i]]),
                        np.array([ex[i + 1], level[i + 1], ez[i + 1]]), np.array([ex[i + 1], foot[i + 1], ez[i + 1]])))
    return out
