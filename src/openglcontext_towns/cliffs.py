"""A hill with a flat top, rock faces round its sides, a soil and scree flank, and one graded way up, as a terrain.

:class:`CliffHill` wraps a base terrain. The platform on its top has an irregular outline: a rounded rectangle whose edge is moved in
and out by :class:`Outline`, a different amount on each side. Outside the edge the ground falls to the base terrain in two parts:

* the face, ``Face.height`` metres of rock in :data:`STEPS` ledges. Each ledge is a near vertical riser with a narrow tread under it;
  their heights and widths change along the edge, vertical joints cut the face back, and the face's lean, height and tread differ
  from one :class:`Face` to the next;
* the flank, a talus slope of :data:`FLANK_SLOPE` at the foot of the face that eases out to the base terrain.

The face is steeper than the 50 degrees a walker climbs everywhere, so the only way onto the platform is the :class:`Causeway`: a
graded road on fill, 3 to 6 m wide, whose spur of earth rises beside it. The causeway is part of the height function, so a walker and
a building both see it. Its sides are vertical; :func:`causeway_walls` draws the revetment that holds them.

:func:`rock_face` builds the mesh of the faces: columns along the platform's edge, one row at each break of the ledges, every vertex on
the true height function, so the face is the surface a walker meets. The ground mesh leaves the band :meth:`CliffHill.in_band` to the
hill's own parts.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.meshbuilder import MeshBuilder
from openglcontext_towns.noise import fractal_noise, value_noise
from openglcontext_towns.terrain import Terrain

__all__ = ['Lobe', 'Outline', 'Platform', 'Face', 'Causeway', 'CliffHill', 'Columns', 'FaceRows', 'rock_face', 'causeway_walls', 'FACE_KINDS', 'STEPS']

Array = np.ndarray

#: The kinds of face a platform edge can have: a cliff, and the lower bank the causeway leaves by.
FACE_KINDS = ('cliff', 'bank')
#: The steepest ground a walker climbs, rise over run: 50 degrees.
WALKABLE = math.tan(math.radians(50.0))
#: The ledges in a face's height.
STEPS = 4
#: The turf lip at the top of a face: how far it reaches out and drops, metres.
LIP = (0.32, 0.22)
#: How steeply a tread falls away from the face, rise over run.
TREAD_FALL = 0.2
#: The talus under a face starts this steep, rise over run, and eases out as ``(1 - e) ** FLANK_EXPONENT`` to the base terrain.
FLANK_SLOPE = 0.6
FLANK_EXPONENT = 1.6
#: The least height of flank left under a face, metres.
FLANK_LEAST = 0.8
#: How far the strips of :func:`rock_face` reach out past the foot of the face, metres, and the rows they use there.
TALUS_ROWS = (0.25, 0.6, 1.1, 1.8, 2.6, 3.5)
#: Beyond this far from the edge the hill has no effect, metres.
HILL_REACH = 24.0


def _smooth(t: Array | float) -> Array:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _partition(angle: Array, centres: Sequence[float]) -> Array:
    """Weights (len(centres), n) that sum to 1 at every angle: each centre's weight is cos squared of the angle from it, to 90 degrees."""
    out = []
    for c in centres:
        delta = np.abs((angle - c + math.pi) % (2.0 * math.pi) - math.pi)
        out.append(np.where(delta < math.pi / 2.0, np.cos(np.minimum(delta, math.pi / 2.0)) ** 2, 0.0))
    stack = np.stack(out)
    return stack / np.maximum(stack.sum(axis=0), 1e-9)


@dataclass(frozen=True)
class Lobe:
    """How the edge facing ``angle`` (radians from +z toward +x) is moved: ``bulge`` metres outward on average and ``swing`` more or less
    on a noise of about ``scale`` metres."""

    angle: float
    bulge: float = 0.0
    swing: float = 2.0
    scale: float = 50.0


@dataclass(frozen=True)
class Outline:
    """The irregular edge of a platform: the distance the edge moves out (negative: in) at each point, from one :class:`Lobe` for each side."""

    lobes: tuple[Lobe, ...]
    seed: int = 1

    def offset(self, x: Array, z: Array, angle: Array) -> Array:
        """Metres the edge is moved outward where the rounded rectangle's edge faces ``angle``; the field is smooth in (x, z)."""
        weights = _partition(angle, [lobe.angle for lobe in self.lobes])
        total = np.zeros(np.shape(angle))
        for k, lobe in enumerate(self.lobes):
            coarse = np.clip(3.0 * (value_noise(self.seed + 40 + 13 * k, x, z, lobe.scale) - 0.5), -1.0, 1.0)
            fine = np.clip(3.0 * (value_noise(self.seed + 41 + 13 * k, x, z, lobe.scale * 0.4) - 0.5), -1.0, 1.0)
            total = total + weights[k] * (lobe.bulge + lobe.swing * (coarse + 0.5 * fine) / 1.5)
        return total


@dataclass(frozen=True)
class Platform:
    """The hill's flat top: a rounded rectangle ``half`` metres each way from ``centre`` (x, z), its corners ``corner`` metres in radius, at
    ``top`` metres, with its edge moved by ``outline`` where there is one."""

    centre: tuple[float, float]
    half: tuple[float, float]
    corner: float
    top: float
    outline: Outline | None = None

    def rounded_distance(self, x: Array, z: Array) -> Array:
        """Metres from the edge of the rounded rectangle alone: negative inside, positive outside."""
        qx = np.abs(np.asarray(x, dtype='f8') - self.centre[0]) - (self.half[0] - self.corner)
        qz = np.abs(np.asarray(z, dtype='f8') - self.centre[1]) - (self.half[1] - self.corner)
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qz, 0.0))
        return outside + np.minimum(np.maximum(qx, qz), 0.0) - self.corner

    def signed_distance(self, x: Array, z: Array) -> Array:
        """Metres from the platform's edge: negative inside, positive outside. Beyond a few metres of the edge it is the rounded rectangle's."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        sd = self.rounded_distance(x, z)
        if self.outline is None:
            return sd
        shape = sd.shape
        flat = sd.ravel().copy()
        near = flat < HILL_REACH
        if near.any():
            xs, zs = np.broadcast_to(x, shape).ravel()[near], np.broadcast_to(z, shape).ravel()[near]
            flat[near] = flat[near] - self.outline.offset(xs, zs, self.normal_angle(xs, zs))
        return flat.reshape(shape)

    def normal_angle(self, x: Array, z: Array) -> Array:
        """The direction the rounded rectangle's edge nearest each point faces, in radians from +z toward +x (0 faces +z, pi/2 faces +x)."""
        qx = np.asarray(x, dtype='f8') - self.centre[0]
        qz = np.asarray(z, dtype='f8') - self.centre[1]
        nx = np.sign(qx) * np.maximum(np.abs(qx) - (self.half[0] - self.corner), 0.0)
        nz = np.sign(qz) * np.maximum(np.abs(qz) - (self.half[1] - self.corner), 0.0)
        # inside the straight part of a side one of the two is zero; deep inside both are, and the larger offset names the side
        flat = (nx == 0.0) & (nz == 0.0)
        nx = np.where(flat, np.where(np.abs(qx) / self.half[0] > np.abs(qz) / self.half[1], np.sign(qx), 0.0), nx)
        nz = np.where(flat, np.where(np.abs(qx) / self.half[0] > np.abs(qz) / self.half[1], 0.0, np.sign(qz)), nz)
        return np.arctan2(nx, nz)

    @property
    def perimeter(self) -> float:
        """The length of the rounded rectangle's edge, metres."""
        return 4.0 * self._quarter

    @property
    def _quarter(self) -> float:
        return (self.half[0] - self.corner) + self.corner * math.pi / 2.0 + (self.half[1] - self.corner)

    def along(self, x: Array, z: Array) -> Array:
        """Metres along the rounded rectangle's edge to the point nearest each (x, z), from the middle of the +z side toward +x, in [0, perimeter)."""
        ax, az, r = self.half[0] - self.corner, self.half[1] - self.corner, self.corner
        px = np.asarray(x, dtype='f8') - self.centre[0]
        pz = np.asarray(z, dtype='f8') - self.centre[1]
        a, b = np.abs(px), np.abs(pz)
        corner = (a > ax) & (b > az)
        angle = np.arctan2(np.maximum(a - ax, 0.0), np.maximum(b - az, 0.0))
        z_side = np.where((a <= ax) & (b > az), True, np.where((a > ax) & (b <= az), False, (self.half[1] - b) < (self.half[0] - a)))
        side = np.where(z_side, a, ax + r * math.pi / 2.0 + (az - np.minimum(b, az)))
        ell = np.where(corner, ax + r * angle, side)
        q = self._quarter
        out = np.where(px >= 0, np.where(pz >= 0, ell, 2.0 * q - ell), np.where(pz < 0, 2.0 * q + ell, 4.0 * q - ell))
        return out % (4.0 * q)

    def contour(self, spacing: float) -> tuple[Array, Array]:
        """Points on the edge about ``spacing`` metres apart (in the rounded rectangle's arc length), counter-clockwise from +z, and the
        outward unit normal at each (n, 2)."""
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
        points = np.concatenate([p for p, _ in pieces])
        normals = np.concatenate([n for _, n in pieces])
        if self.outline is None:
            return points, normals
        return self.offset_along(points, normals, np.zeros(len(points)))

    def offset_along(self, points: Array, normals: Array, distance: Array) -> tuple[Array, Array]:
        """Where each ray from a rounded-rectangle edge ``point`` along its ``normal`` crosses the outline's level ``distance`` (metres outside
        the platform's edge), and the outward unit normal of the outline there.

        A point at ``s`` along the ray is ``s`` metres outside the rounded rectangle, and the outline moves the edge by a smooth
        field, so ``s = distance + offset`` is solved by iterating.
        """
        distance = np.asarray(distance, dtype='f8')
        if self.outline is None:
            return points + normals * np.broadcast_to(distance, points.shape[:1])[:, None], normals
        s = np.broadcast_to(distance, points.shape[:1]).copy()
        for _ in range(6):
            p = points + normals * s[:, None]
            s = distance + self.outline.offset(p[:, 0], p[:, 1], self.normal_angle(p[:, 0], p[:, 1]))
        p = points + normals * s[:, None]
        step = 0.25
        gx = self.signed_distance(p[:, 0] + step, p[:, 1]) - self.signed_distance(p[:, 0] - step, p[:, 1])
        gz = self.signed_distance(p[:, 0], p[:, 1] + step) - self.signed_distance(p[:, 0], p[:, 1] - step)
        g = np.stack([gx, gz], axis=1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        return p, g


@dataclass(frozen=True)
class Face:
    """One side of the hill: the rock facing ``angle`` (radians from +z toward +x), and its character.

    ``height`` is the face's height in metres, ``lean`` its horizontal run for each metre of height, ``tread`` the mean width in metres of
    the ledges under its risers, ``rock`` the material it is drawn in, and ``kind`` is one of :data:`FACE_KINDS`.
    """

    angle: float
    kind: str = 'cliff'
    height: float = 4.6
    lean: float = 0.18
    tread: float = 0.3
    rock: str = 'rock_strata'


@dataclass(frozen=True)
class Causeway:
    """The graded way up: a polyline from the platform's edge to the base, ``width`` metres across, rising at a constant grade.

    ``points`` run from the top to the foot. The road's level falls linearly from the platform's height at the first point to the
    base terrain's height at the last, and is never below the base terrain plus ``clearance`` along the way. ``widths`` gives the width
    at each point where it is not ``width`` throughout.
    """

    points: tuple[tuple[float, float], ...]
    width: float = 4.4
    widths: tuple[float, ...] | None = None


@dataclass(frozen=True)
class FaceRows:
    """The rows of the faces' strips: the points (columns, rows, 3), the outward normal of each column and the distance out of each row."""

    points: Array
    normals: Array
    out: Array
    material: list[str]
    along: Array


@dataclass(frozen=True)
class Columns:
    """Stations along the platform's edge: the rounded rectangle's point and outward normal of each, the point of the outline's edge, the
    distance along the edge, the profile of the face there (distances out and drops, from :meth:`CliffHill.steps`) and its material."""

    points: Array
    normals: Array
    lip: Array
    along: Array
    runs: Array
    drops: Array
    rock: list[str]


class CliffHill:
    """``base`` with a hill on it: a platform, its faces, the flank under them and the causeway.

    ``faces`` say what each side of the platform is; the parameters of the faces blend across the corners. The causeway leaves the
    platform on the side its first point is on.
    """

    #: How far the earth of the spur rises beside the causeway: its side slope, rise over run, and how far below the road its top stands,
    #: along the road and at the platform's edge, metres.
    SPUR = (math.tan(math.radians(24.0)), 1.5, 3.4)

    def __init__(self, base: Terrain, platform: Platform, faces: Sequence[Face], causeway: Causeway, *, seed: int = 1,
                 clearance: float = 0.15) -> None:
        self.base = base
        self.platform = platform
        self.faces = tuple(faces)
        self.causeway = causeway
        self.seed = seed
        self._path = np.asarray(causeway.points, dtype='f8')
        seg = np.linalg.norm(np.diff(self._path, axis=0), axis=1)
        self._along = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self._along[-1])
        widths = np.full(len(self._path), causeway.width) if causeway.widths is None else np.asarray(causeway.widths, dtype='f8')
        self._half = widths / 2.0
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

    # -- the faces ---------------------------------------------------------------------------------------------------------

    def signed_distance(self, x: Array, z: Array) -> Array:
        """Metres from the platform's edge (negative inside)."""
        return self.platform.signed_distance(x, z)

    def _weights(self, angle: Array) -> Array:
        return _partition(angle, [face.angle for face in self.faces])

    def _blend(self, weights: Array, name: str) -> Array:
        return sum(weights[k] * getattr(face, name) for k, face in enumerate(self.faces))  # type: ignore[no-any-return]

    def kind_at(self, x: Array, z: Array) -> Array:
        """The dominant kind of face (one of :data:`FACE_KINDS`) of the platform edge nearest each point."""
        weights = self._weights(self.platform.normal_angle(x, z))
        kinds = np.array([face.kind for face in self.faces])
        return kinds[np.argmax(weights, axis=0)]

    def rock_at(self, x: Array, z: Array) -> Array:
        """The material of the dominant face of the platform edge nearest each point."""
        weights = self._weights(self.platform.normal_angle(x, z))
        rocks = np.array([face.rock for face in self.faces])
        return rocks[np.argmax(weights, axis=0)]

    def _noise(self, k: int, s: Array, scale: float) -> Array:
        """Noise in [0, 1) along the edge, a different one for each ``k``."""
        return value_noise(self.seed + 17 * k, s, np.full(np.shape(s), 1.9 * k), scale)

    def _crack(self, s: Array) -> Array:
        """How far the face is cut back by a vertical joint at each place along the edge, metres."""
        return 0.38 * np.clip((self._noise(23, s, 2.3) - 0.78) / 0.22, 0.0, 1.0)

    def _buttress(self, x: Array, z: Array) -> Array:
        """How far the face is cut back into a recess at each place, metres: a noise of about 9 m that leaves the rest standing as buttresses."""
        return 0.6 * np.clip(3.0 * (fractal_noise(self.seed + 12, x, z, 9.0, 2) - 0.5), 0.0, 1.0)  # type: ignore[no-any-return]

    def overhang(self, s: Array, step: int) -> Array:
        """How far the face is cut back under tread ``step`` at each place ``s`` along the edge, metres: zero except where a noise rises past a
        threshold, so overhangs are few."""
        gate = (self._noise(30 + step, s, 9.0) - 0.62) / 0.38
        return np.clip(gate, 0.0, 1.0) * 0.55  # type: ignore[no-any-return]

    def _face_height(self, s: Array, weights: Array, rise: Array) -> tuple[Array, Array, Array]:
        """The face's height, lean and tread at each place along the edge, the height kept ``FLANK_LEAST`` under the local rise."""
        height = self._blend(weights, 'height') * (1.0 + 0.14 * (2.0 * self._noise(3, s, 17.0) - 1.0))
        return np.minimum(height, rise - FLANK_LEAST), self._blend(weights, 'lean'), self._blend(weights, 'tread')

    def steps(self, s: Array, height: Array, lean: Array, tread: Array) -> tuple[Array, Array]:
        """The profile of a face at each place ``s`` along the edge: (n, K) distances out and the drops below the top, from the lip down.

        The profile is the lip, then a riser and a tread for each ledge but the last, then the last riser. Distances increase along a row.
        """
        n = len(s)
        treads = tread[:, None] * (0.25 + 1.5 * np.stack([self._noise(10 + i, s, 4.5) for i in range(STEPS - 1)], axis=1))
        tread_drop = treads * TREAD_FALL
        raw = 0.75 + 0.75 * np.stack([self._noise(i, s, 13.0) for i in range(STEPS)], axis=1)
        total = height - LIP[1] - tread_drop.sum(axis=1)
        risers = total[:, None] * raw / raw.sum(axis=1, keepdims=True)
        lean_run = lean[:, None] * risers * (0.6 + 0.8 * np.stack([self._noise(20 + i, s, 6.0) for i in range(STEPS)], axis=1))
        runs = [np.full(n, LIP[0] * 0.4), np.full(n, LIP[0] * 0.6)]
        drops = [np.full(n, LIP[1] * 0.14), np.full(n, LIP[1] * 0.86)]
        for i in range(STEPS):
            runs.append(lean_run[:, i])
            drops.append(risers[:, i])
            if i < STEPS - 1:
                runs.append(treads[:, i])
                drops.append(tread_drop[:, i])
        zeros = np.zeros((n, 1))
        return (np.concatenate([zeros, np.cumsum(np.stack(runs, axis=1), axis=1)], axis=1),
                np.concatenate([zeros, np.cumsum(np.stack(drops, axis=1), axis=1)], axis=1))

    def _hill(self, x: Array, z: Array, base: Array, sd: Array) -> Array:
        """The height of the hill's faces and flank at points ``sd`` > 0 metres outside the edge."""
        top = self.platform.top
        theta = self.platform.normal_angle(x, z)
        s = self.platform.along(x, z)
        weights = self._weights(theta)
        rise = top - base
        height, lean, tread = self._face_height(s, weights, rise)
        runs, drops = self.steps(s, height, lean, tread)
        fade = np.minimum(1.0, sd / 0.3)
        rough = 0.07 * (2.0 * fractal_noise(self.seed + 5, x, z, 1.7, 2) - 1.0) * np.minimum(1.0, sd / 0.5)
        d = np.maximum(sd + (self._crack(s) + self._buttress(x, z)) * fade + rough, 0.0)
        foot = runs[:, -1]
        row = np.arange(len(d))
        k = np.clip((d[:, None] >= runs[:, 1:]).sum(axis=1), 0, runs.shape[1] - 2)
        d0, d1 = runs[row, k], runs[row, k + 1]
        f = np.clip((d - d0) / np.maximum(d1 - d0, 1e-9), 0.0, 1.0)
        y_face = top - (drops[row, k] + (drops[row, k + 1] - drops[row, k]) * f)
        # the talus: from the foot of the face it falls to the base terrain, steepest at the foot
        delta = np.maximum(top - height - base, 0.2)
        length = FLANK_EXPONENT * delta / FLANK_SLOPE
        e = np.clip((d - foot) / length, 0.0, 1.0)
        shape = 4.0 * e * (1.0 - e)
        bumps = (0.35 * (2.0 * fractal_noise(self.seed + 9, x, z, 11.0, 2) - 1.0) * shape
                 + 0.12 * (2.0 * fractal_noise(self.seed + 7, x, z, 2.4, 2) - 1.0) * _smooth(e / 0.15) * (1.0 - e))
        y_flank = base + delta * (1.0 - e) ** FLANK_EXPONENT + bumps
        return np.where(d <= foot, y_face, y_flank)  # type: ignore[no-any-return]

    def _extent(self, x: Array, z: Array, sd: Array) -> tuple[Array, Array]:
        """For each point, the distance from the edge to the foot of the face and to the toe of the flank, metres (valid where ``sd`` is small)."""
        base = np.asarray(self.base.height(x, z), dtype='f8')
        s = self.platform.along(x, z)
        weights = self._weights(self.platform.normal_angle(x, z))
        height, lean, tread = self._face_height(s, weights, self.platform.top - base)
        runs, _ = self.steps(s, height, lean, tread)
        delta = np.maximum(self.platform.top - height - base, 0.2)
        return runs[:, -1], runs[:, -1] + FLANK_EXPONENT * delta / FLANK_SLOPE

    def ground(self, x: Array, z: Array) -> Array:
        """The hill's height without the causeway or its spur: the platform, its faces, its flank and the base terrain."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        shape = np.broadcast(x, z).shape
        xs, zs = np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()
        base = np.asarray(self.base.height(xs, zs), dtype='f8')
        sd = np.asarray(self.platform.signed_distance(xs, zs), dtype='f8')
        out = base.copy()
        out[sd <= 0.0] = self.platform.top
        outside = (sd > 0.0) & (sd < HILL_REACH)
        if outside.any():
            out[outside] = self._hill(xs[outside], zs[outside], base[outside], sd[outside])
        return out.reshape(shape)

    # -- the causeway --------------------------------------------------------------------------------------------------

    def _legs(self, x: Array, z: Array) -> Iterator[tuple[Array, Array, Array]]:
        """For each segment of the causeway: every point's distance to it, and the road's level and half width at the nearest point on it."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        px, pz = np.broadcast_arrays(x, z)
        for i in range(len(self._path) - 1):
            a, b = self._path[i], self._path[i + 1]
            ab = b - a
            t = np.clip(((px - a[0]) * ab[0] + (pz - a[1]) * ab[1]) / float(ab @ ab), 0.0, 1.0)
            yield (np.hypot(px - (a[0] + t * ab[0]), pz - (a[1] + t * ab[1])), self._level[i] + (self._level[i + 1] - self._level[i]) * t,
                   self._half[i] + (self._half[i + 1] - self._half[i]) * t)

    def _nearest(self, x: Array, z: Array) -> tuple[Array, Array, Array]:
        """For each point, its distance to the causeway's centre line, the road's level and half width at the nearest point on it."""
        shape = np.broadcast(x, z).shape
        best = np.full(shape, np.inf)
        level = np.zeros(shape)
        half = np.zeros(shape)
        for distance, at_level, width in self._legs(x, z):
            closer = distance < best
            best = np.where(closer, distance, best)
            level = np.where(closer, at_level, level)
            half = np.where(closer, width, half)
        return best, level, half

    def on_causeway(self, x: Array, z: Array, margin: float = 0.0) -> Array:
        """Whether each point is within the causeway's width (plus ``margin`` each side)."""
        d, _, half = self._nearest(x, z)
        return d <= half + margin

    def road_level(self, x: Array, z: Array) -> Array:
        """The causeway's surface level at the nearest point on its centre line."""
        return self._nearest(x, z)[1]

    def terrain_height(self, x: Array, z: Array) -> Array:
        """The ground: the hill and the spur of earth beside the causeway, without the road's own surface."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        h = self.ground(x, z)
        d, _level, half = self._nearest(x, z)
        slope, along_road, at_edge = self.SPUR
        sd = self.platform.signed_distance(x, z)
        wall = along_road + (at_edge - along_road) * (1.0 - _smooth(sd / 7.0))
        # the earth heaped against every leg of the road: the highest of them, so that no step is left where the nearest leg changes
        lift = np.full(h.shape, -np.inf)
        for distance, level, width in self._legs(x, z):
            lift = np.maximum(lift, level - np.maximum(distance - width, 0.0) * slope)
        return np.where(d - half > -0.0, np.maximum(h, lift - wall), h)  # type: ignore[no-any-return]

    def bed_height(self, x: Array, z: Array) -> Array:
        """The ground as a mesh lays it: :meth:`terrain_height`, held under the road's surface within the causeway's width."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        d, level, half = self._nearest(x, z)
        return np.where(d <= half, np.minimum(self.terrain_height(x, z), level - 0.1), self.terrain_height(x, z))  # type: ignore[no-any-return]

    def tuck(self, x: Array, z: Array, depth: float = 1.5) -> Array:
        """How far a coarse mesh of the ground is sunk at each point to lie under the strips of :func:`rock_face`, metres: ``depth`` on the
        face and the lip, easing to nothing across the first metre and a half of the talus.

        A mesh of a metre or more per cell passes above the ledges' concave places; sunk by this much it stays under them.
        """
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        shape = np.broadcast(x, z).shape
        xs, zs = np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()
        sd = np.asarray(self.platform.signed_distance(xs, zs), dtype='f8')
        out = np.zeros(sd.shape)
        near = (sd < HILL_REACH) & (sd > -1.2)
        if near.any():
            foot, _toe = self._extent(xs[near], zs[near], sd[near])
            out[near] = depth * _smooth((sd[near] + 1.2) / 1.2) * _smooth((foot + 1.5 - sd[near]) / 1.5)
        return out.reshape(shape)

    # -- the terrain protocol ------------------------------------------------------------------------------------------

    def height(self, x: Array, z: Array) -> Array:
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        h = self.terrain_height(x, z)
        d, level, half = self._nearest(x, z)
        # the causeway's surface lies over whatever is there, but not through the platform's own ground beyond its edge
        return np.where(d <= half, np.maximum(h, level), h)  # type: ignore[no-any-return]

    def water(self, x: Array, z: Array) -> Array:
        return self.base.water(x, z)

    # -- where the faces are -------------------------------------------------------------------------------------------

    def columns(self, spacing: float) -> Columns:
        """Stations about ``spacing`` metres apart along the platform's edge, counter-clockwise from +z, with the face's profile at each."""
        platform = self.platform
        points, normals = _rr_contour(platform, spacing)
        lip = platform.offset_along(points, normals, np.zeros(len(points)))[0] if platform.outline else points
        s = platform.along(lip[:, 0], lip[:, 1])
        weights = self._weights(platform.normal_angle(lip[:, 0], lip[:, 1]))
        base = np.asarray(self.base.height(lip[:, 0], lip[:, 1]), dtype='f8')
        height, lean, tread = self._face_height(s, weights, platform.top - base)
        runs, drops = self.steps(s, height, lean, tread)
        return Columns(points, normals, lip, s, runs, drops, [str(r) for r in self.rock_at(lip[:, 0], lip[:, 1])])

    def band(self, x: Array, z: Array) -> tuple[Array, Array]:
        """For each point, how far it is outside the platform's edge, and how far the face and its flank reach there (metres)."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        shape = np.broadcast(x, z).shape
        xs, zs = np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()
        sd = np.asarray(self.platform.signed_distance(xs, zs), dtype='f8')
        reach = np.zeros(sd.shape)
        near = sd < HILL_REACH
        if near.any():
            _foot, toe = self._extent(xs[near], zs[near], sd[near])
            reach[near] = toe
        return sd.reshape(shape), reach.reshape(shape)

    def in_face(self, x: Array, z: Array, inside: float = 1.2) -> Array:
        """Whether each point is on the top-edge band or on a face and its first talus, the ground :func:`rock_face` draws."""
        x, z = np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')
        shape = np.broadcast(x, z).shape
        xs, zs = np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()
        sd = np.asarray(self.platform.signed_distance(xs, zs), dtype='f8')
        out = np.zeros(sd.shape, dtype=bool)
        near = (sd < HILL_REACH) & (sd > -inside)
        if near.any():
            foot, _toe = self._extent(xs[near], zs[near], sd[near])
            out[near] = sd[near] < foot + TALUS_ROWS[-1]
        return out.reshape(shape)

    def in_band(self, x: Array, z: Array, inside: float = 1.2) -> Array:
        """Whether each point is on the hill's top-edge band, on a face, or on its flank: ground there is drawn by the hill's own parts."""
        d, reach = self.band(x, z)
        return (d > -inside) & (d < reach)

    def in_flank(self, x: Array, z: Array) -> Array:
        """Whether each point is on the flank beyond the strips of :func:`rock_face`."""
        return self.in_band(x, z) & ~self.in_face(x, z)

    def on_platform(self, x: Array, z: Array) -> Array:
        """Whether each point is on the flat top."""
        return self.platform.signed_distance(x, z) <= 0.0


# -- meshes ------------------------------------------------------------------------------------------------------------

#: How many rows each part of a face's profile is drawn with: the two lip segments, then the risers and the treads under them.
LIP_ROWS = (1, 1)
RISER_ROWS = 3
TREAD_ROWS = 2
#: The rows inside the lip, metres inside the edge.
INSIDE_ROWS = (-1.2, -0.5)


def face_rows(hill: CliffHill, spacing: float, *, riser_rows: int = RISER_ROWS, tread_rows: int = TREAD_ROWS) -> FaceRows:
    """The grid of points of the faces' strips: a column every ``spacing`` metres along the edge and a row for each break and part of a
    break of the ledges, from just inside the lip to the foot of the talus.

    Every point is on the hill's height function (:meth:`CliffHill.height`), so the strips are the surface a walker meets.
    """
    platform = hill.platform
    cols = hill.columns(spacing)
    runs = cols.runs
    count = len(cols.points)
    pieces = [np.tile(np.array(INSIDE_ROWS), (count, 1)), np.zeros((count, 1))]
    counts = list(LIP_ROWS)
    for i in range(STEPS):
        counts.append(riser_rows)
        if i < STEPS - 1:
            counts.append(tread_rows)
    for j, n in enumerate(counts):
        start, stop = runs[:, j], runs[:, j + 1]
        pieces.append(start[:, None] + (stop - start)[:, None] * (np.arange(1, n + 1) / n)[None, :])
    pieces.append(runs[:, -1:] + np.array(TALUS_ROWS)[None, :])
    target = np.concatenate(pieces, axis=1)
    # a vertical joint cuts the face back where it is, so a row lies at its profile distance less the cut
    profile = target
    fade = np.minimum(1.0, np.maximum(profile, 0.0) / 0.3)
    cut = hill._crack(cols.along)[:, None] * fade
    xs = np.empty(target.shape)
    zs = np.empty(target.shape)
    # a recess moves the break with it, and where it is depends on where the row lies: a few passes settle the two
    for _ in range(3):
        target = profile - cut
        for r in range(target.shape[1]):
            p = platform.offset_along(cols.points, cols.normals, target[:, r])[0]
            xs[:, r], zs[:, r] = p[:, 0], p[:, 1]
        cut = (hill._crack(cols.along)[:, None] + hill._buttress(xs, zs)) * fade
    target = profile - cut
    for r in range(target.shape[1]):
        p = platform.offset_along(cols.points, cols.normals, target[:, r])[0]
        xs[:, r], zs[:, r] = p[:, 0], p[:, 1]
    ys = hill.height(xs, zs)
    # an overhang: under some treads the face is cut back, so the strip's vertices lie inside the height function there
    cut = np.zeros(target.shape)
    row = len(INSIDE_ROWS) + 1 + sum(LIP_ROWS)
    for i in range(STEPS):
        if 0 < i < STEPS - 1:
            depth = hill.overhang(cols.along, i)
            fraction = (np.arange(1, riser_rows + 1) / riser_rows) ** 1.5
            cut[:, row:row + riser_rows] = depth[:, None] * fraction[None, :]
            cut[:, row + riser_rows:row + riser_rows + tread_rows] = depth[:, None] * (1.0 - np.arange(1, tread_rows + 1) / tread_rows)[None, :]
        row += riser_rows + (tread_rows if i < STEPS - 1 else 0)
    xs = xs - cols.normals[:, 0:1] * cut
    zs = zs - cols.normals[:, 1:2] * cut
    grid = np.stack([xs, ys, zs], axis=2)
    return FaceRows(grid, cols.normals, target, cols.rock, cols.along)


def _rr_contour(platform: Platform, spacing: float) -> tuple[Array, Array]:
    """The rounded rectangle's edge points and normals, without the outline."""
    return Platform(platform.centre, platform.half, platform.corner, platform.top).contour(spacing)


def rock_face(mesh: MeshBuilder, hill: CliffHill, bounds: tuple[float, float, float, float], *, spacing: float = 0.75,
              materials: dict[str, str] | None = None, skip: Callable[[Array, Array], Array] | None = None, riser_rows: int = RISER_ROWS,
              tread_rows: int = TREAD_ROWS, scale: float = 3.2, talus: str | None = None, talus_scale: float = 1.6) -> int:
    """Add the hill's faces inside ``bounds`` (x0, z0, x1, z1) to ``mesh``, as strips along the platform's edge; returns the quads added.

    Each strip runs from just inside the lip to the foot of the talus. Its rows lie on the hill's own height function, so the strip is the
    surface a walker meets. A face's picture runs along the edge in metres and up the face in metres, ``scale`` metres to the picture,
    which keeps the rock's strata level. ``materials`` renames a face's rock and ``skip(x, z)`` says where a cell is left out (where the
    causeway joins the hill). With ``talus`` the rows past the foot of the face are drawn in that material, its picture laid flat over the
    ground ``talus_scale`` metres to the picture.
    """
    x0, z0, x1, z1 = bounds
    rows = face_rows(hill, spacing, riser_rows=riser_rows, tread_rows=tread_rows)
    closed = np.concatenate([rows.points, rows.points[:1]], axis=0)
    out = np.concatenate([rows.out, rows.out[:1]], axis=0)
    outward = np.concatenate([rows.normals, rows.normals[:1]], axis=0)
    names = rows.material
    steps = closed.shape[1]
    # the cell's normal is along-the-edge cross out-and-down; it must point out of the hill
    cell_normal = np.cross(closed[1:, :-1] - closed[:-1, :-1], closed[:-1, 1:] - closed[:-1, :-1])
    reverse = float((cell_normal[:, :, 0] * outward[:-1, None, 0] + cell_normal[:, :, 2] * outward[:-1, None, 1]).mean()) < 0.0
    centre = (closed[:-1, :-1] + closed[1:, :-1] + closed[1:, 1:] + closed[:-1, 1:]) / 4.0
    inside = (centre[:, :, 0] >= x0) & (centre[:, :, 0] < x1) & (centre[:, :, 2] >= z0) & (centre[:, :, 2] < z1)
    if skip is not None and inside.any():
        hit = np.asarray(skip(centre[:, :, 0][inside], centre[:, :, 2][inside]), dtype=bool)
        blocked = np.zeros(inside.shape, dtype=bool)
        blocked[inside] = hit
        inside &= ~blocked
    lip_row = INSIDE_ROWS.__len__()
    chord = np.linalg.norm(np.diff(closed[:, lip_row, [0, 2]], axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(chord)])
    saved = mesh.color
    mesh.color = None
    added = 0
    first_talus = steps - 1 - len(TALUS_ROWS)
    on_talus = np.zeros(inside.shape, dtype=bool)
    on_talus[:, first_talus:] = talus is not None
    flat = np.stack([closed[:, :, 0], closed[:, :, 2]], axis=2) / talus_scale
    for name in sorted(set(names)):
        in_rock = inside & np.array([n == name for n in names])[:, None]
        u = np.repeat((along / scale)[:, None], steps, axis=1)
        v = (closed[:, :, 1] + 0.6 * out) / scale
        layers = [((materials or {}).get(name, name), in_rock & ~on_talus, np.stack([u, v], axis=2))]
        if talus is not None:
            layers.append((talus, in_rock & on_talus, flat))
        for material, cells, picture in layers:
            if not cells.any():
                continue
            points, uv, mask = closed, picture, cells
            if reverse:
                points, uv, mask = points[::-1], uv[::-1], mask[::-1]
            grid_u, grid_v = np.gradient(points, axis=0), np.gradient(points, axis=1)
            normals = np.cross(grid_u, grid_v)
            normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-9)
            mesh.surface(material, np.ascontiguousarray(points), normals, np.ascontiguousarray(uv), cells=mask)
            added += int(cells.sum())
    mesh.color = saved
    return added


#: A revetment leans back from its foot: the foot is this much farther out from the road for each metre of wall height.
BATTER = 0.16


def causeway_walls(hill: CliffHill, *, step: float = 2.0) -> list[tuple[Array, Array, Array, Array]]:
    """The revetment on each side of the causeway as segments ``(a_top, a_foot, b_top, b_foot)``, each a 3-vector, where the road stands above the ground.

    The top of a wall is the road's level and its foot is the ground beside the road, so the wall is as tall as the fill. The foot stands
    :data:`BATTER` metres farther from the road for each metre of height.
    """
    path = np.asarray(hill.causeway.points, dtype='f8')
    out: list[tuple[Array, Array, Array, Array]] = []
    total = hill.length
    samples = max(2, int(total / step) + 1)
    s = np.linspace(0.0, total, samples)
    x = np.interp(s, hill._along, path[:, 0])
    z = np.interp(s, hill._along, path[:, 1])
    level = np.interp(s, hill._along, hill._level)
    half = np.interp(s, hill._along, hill._half)
    tangent = np.stack([np.gradient(x), np.gradient(z)], axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    for side in (-1.0, 1.0):
        ex = x + normal[:, 0] * side * (half + 0.05)
        ez = z + normal[:, 1] * side * (half + 0.05)
        fx = x + normal[:, 0] * side * (half + 1.5)
        fz = z + normal[:, 1] * side * (half + 1.5)
        foot = np.asarray(hill.terrain_height(fx, fz), dtype='f8') - 0.35
        lean = np.maximum(level - foot, 0.0) * BATTER
        bx = ex + normal[:, 0] * side * lean
        bz = ez + normal[:, 1] * side * lean
        for i in range(samples - 1):
            if level[i] - foot[i] < 0.25 and level[i + 1] - foot[i + 1] < 0.25:
                continue
            out.append((np.array([ex[i], level[i], ez[i]]), np.array([bx[i], foot[i], bz[i]]),
                        np.array([ex[i + 1], level[i + 1], ez[i + 1]]), np.array([bx[i + 1], foot[i + 1], bz[i + 1]])))
    return out
