"""Roads cut into the ground: each way has a level along it, and the ground follows it.

The level at a point on a way is the height of the ground across it. Where the ground is level from side to side the road lies at
its mean height; where it falls away to one side the road lies near the lower edge, with the ground on the upper side held back
by a retaining wall. :class:`RoadGrading` works the levels out once for a town and answers the ground's height with every road
cut or filled to its level, so buildings, paths and props that stand beside a road follow the same ground the road lies on.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon

__all__ = ['RoadGrading', 'RoadProfile', 'level_across', 'SINK', 'WAY_WIDTH', 'way_widths']

#: The width of the paved way, metres, by kind of way.
WAY_WIDTH = {'main': 7.4, 'street': 5.0, 'lane': 2.6, 'wall': 6.0}

#: How much narrower a street and a lane are in a fully crowded town, metres; the main road and the wall's walk are as wide as ever.
CROWDED_NARROWING = {'street': 1.4, 'lane': 0.8}


def way_widths(crowding: float = 0.0) -> dict[str, float]:
    """The width of the paved way by kind of way in a town of this crowding (0 open, 1 packed): :data:`WAY_WIDTH`, with streets and lanes narrowed."""
    return {kind: width - CROWDED_NARROWING.get(kind, 0.0) * crowding for kind, width in WAY_WIDTH.items()}


Heights = Callable[[np.ndarray, np.ndarray], np.ndarray]

#: A fall of this much across a road is ignored; it is level from side to side.
FLAT = 0.3
#: How far the ground blends into a road's level where it is not held by a wall, metres.
SHOULDER = 2.5
#: How far it takes where a wall holds it back.
WALL_SHOULDER = 0.6
#: How far past a road's edge its surface still lies over the ground, metres.
SURFACE_EDGE = 0.8
#: How far the ground mesh is sunk under a road's surface, metres.
SINK = 0.22
#: How far short of a wider way a way's level is drawn to the wider way's, metres.
JOIN = 6.0
#: How far the ground blends into a flat area's level beyond its outline, metres.
PAD_SHOULDER = 4.0


def level_across(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The road's height from the ground at its two edges: their mean on level ground, sinking toward the lower one as the fall grows."""
    fall = np.abs(left - right)
    return (left + right) / 2.0 - np.maximum(fall / 2.0 - FLAT / 2.0, 0.0)


@dataclass
class RoadProfile:
    """One way sampled along its length: centre points (n, 2), their unit tangents and normals, road levels (n,) and the half width."""

    kind: str
    centre: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    level: np.ndarray
    half: float
    spacing: float
    #: Which samples lie inside the corridor of a wider way (or an earlier way of the same width): the surface is drawn once, by that way.
    covered: np.ndarray | None = None


def _resample(points: np.ndarray, spacing: float) -> np.ndarray:
    """Points ``spacing`` metres apart along the polyline, ends included."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    if along[-1] < 1e-6:
        return points[:1]
    count = max(2, int(np.ceil(along[-1] / spacing)) + 1)
    s = np.linspace(0.0, along[-1], count)
    return np.stack([np.interp(s, along, points[:, 0]), np.interp(s, along, points[:, 1])], axis=1)


class RoadGrading:
    """The ground of a town with its roads cut or filled to level, by 48 m block on demand.

    ``ways`` are ``(kind, points)`` polylines in plan; ``widths`` gives each kind's road width; ``ground`` is the terrain's height
    function and ``wet`` says which points are under water, where a way is not graded.
    """

    BLOCK = 48.0
    #: Raster cell side for the blended heights, metres.
    CELL = 1.0

    def __init__(self, ground: Heights, wet: Callable[[np.ndarray, np.ndarray], np.ndarray], ways: Sequence[tuple[str, np.ndarray]],
                 widths: dict[str, float], *, spacing: float = 1.5, pads: Sequence[np.ndarray] = ()) -> None:
        self.ground = ground
        #: Flat areas (a market, a square): an outline (n, 2) and the level the ground is cut or filled to, the mean of the
        #: terrain over the outline and its middle.
        self.pads: list[tuple[np.ndarray, float]] = []
        for outline in pads:
            outline = np.asarray(outline, dtype='f8')
            sample = np.concatenate([outline, outline.mean(axis=0, keepdims=True)])
            self.pads.append((outline, float(np.mean(ground(sample[:, 0], sample[:, 1])))))
        self.spacing = spacing
        self.profiles: list[RoadProfile] = []
        for kind, points in ways:
            profile = self._profile(kind, np.asarray(points, dtype='f8'), widths.get(kind, 5.0), wet)
            if profile is not None:
                self.profiles.append(profile)
        self._join_ways()
        self._blocks: dict[tuple[int, int], np.ndarray] = {}
        self._lock = threading.Lock()

    def _join_ways(self) -> None:
        """Where a way runs into another, take the other's level there and let the other draw the crossing.

        The way ranks below any wider way, and any earlier one of its own width. Its samples inside the other's corridor are
        marked ``covered`` and its level is drawn to the other's across ``JOIN`` metres short of it, so the two surfaces meet
        at one height instead of lying across each other.
        """
        order = sorted(range(len(self.profiles)), key=lambda i: (-self.profiles[i].half, i))
        for rank, i in enumerate(order):
            mine = self.profiles[i]
            covered = np.zeros(len(mine.centre), dtype=bool)
            level = mine.level.copy()
            for j in order[:rank]:
                other = self.profiles[j]
                if (other.centre[:, 0].max() < mine.centre[:, 0].min() - other.half - JOIN or other.centre[:, 0].min() > mine.centre[:, 0].max() + other.half + JOIN
                        or other.centre[:, 1].max() < mine.centre[:, 1].min() - other.half - JOIN or other.centre[:, 1].min() > mine.centre[:, 1].max() + other.half + JOIN):
                    continue
                ok = ~np.isnan(other.level)
                if not bool(ok.any()):
                    continue
                dx = mine.centre[:, None, 0] - other.centre[None, ok, 0]
                dz = mine.centre[:, None, 1] - other.centre[None, ok, 1]
                dist = np.hypot(dx, dz)
                nearest = np.argmin(dist, axis=1)
                d = dist[np.arange(len(dist)), nearest]
                theirs = other.level[ok][nearest]
                inside = d <= other.half + 0.1
                covered |= inside
                blend = np.clip(1.0 - (d - other.half) / JOIN, 0.0, 1.0)
                level = np.where((blend > 0.0) & ~np.isnan(level), level * (1.0 - blend) + theirs * blend, level)
            mine.level = level
            mine.covered = covered

    # -- the levels ------------------------------------------------------------

    def _profile(self, kind: str, points: np.ndarray, width: float, wet: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> RoadProfile | None:
        if len(points) < 2:
            return None
        centre = _resample(points, self.spacing)
        if len(centre) < 2:
            return None
        tangent = np.gradient(centre, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        half = width / 2.0
        left, right = centre + normal * (half + 0.4), centre - normal * (half + 0.4)
        hl, hr = self.ground(left[:, 0], left[:, 1]), self.ground(right[:, 0], right[:, 1])
        level = level_across(hl, hr)
        window = 5
        padded = np.pad(level, window // 2, mode='edge')
        level = np.convolve(padded, np.ones(window) / window, mode='valid')
        dry = ~(wet(left[:, 0], left[:, 1]) | wet(right[:, 0], right[:, 1]) | wet(centre[:, 0], centre[:, 1]))
        if not bool(dry.any()):
            return None
        level = np.where(dry, level, np.nan)
        return RoadProfile(kind, centre, tangent, normal, level, half, self.spacing)

    # -- the ground ----------------------------------------------------------------

    def delta(self, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        """How far the graded ground is above the terrain at each point, in the shape of ``x``."""
        return self._sample(0, x, z)

    def sink(self, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        """0 to 1: how far a point is under a road's surface, 1 across the road and falling to 0 at its edge.

        The ground mesh is lowered by ``SINK`` metres times this, so the road's surface lies clear of the ground under it.
        """
        return self._sample(1, x, z)

    def _sample(self, channel: int, x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        xs, zs = np.atleast_1d(np.asarray(x, dtype='f8')), np.atleast_1d(np.asarray(z, dtype='f8'))
        shape = np.broadcast(xs, zs).shape
        xs, zs = np.broadcast_to(xs, shape).ravel(), np.broadcast_to(zs, shape).ravel()
        out = np.zeros(len(xs))
        cell = self.CELL
        bx = np.floor(xs / self.BLOCK).astype(int)
        bz = np.floor(zs / self.BLOCK).astype(int)
        for key in {(int(a), int(b)) for a, b in zip(bx, bz)}:
            pick = (bx == key[0]) & (bz == key[1])
            raster = self._raster(*key)[channel]
            n = raster.shape[0]
            fx = np.clip((xs[pick] - key[0] * self.BLOCK) / cell, 0.0, n - 1.001)
            fz = np.clip((zs[pick] - key[1] * self.BLOCK) / cell, 0.0, n - 1.001)
            i, j = fx.astype(int), fz.astype(int)
            tx, tz = fx - i, fz - j
            out[pick] = (raster[j, i] * (1 - tx) * (1 - tz) + raster[j, i + 1] * tx * (1 - tz)
                         + raster[j + 1, i] * (1 - tx) * tz + raster[j + 1, i + 1] * tx * tz)
        return out.reshape(shape) if np.ndim(x) or np.ndim(z) else out.reshape(())

    def _raster(self, bx: int, bz: int) -> np.ndarray:
        """The block's two rasters, (2, n, n): the height change and the sink."""
        with self._lock:
            found = self._blocks.get((bx, bz))
        if found is not None:
            return found
        n = int(self.BLOCK / self.CELL) + 2
        gx = bx * self.BLOCK + np.arange(n) * self.CELL
        gz = bz * self.BLOCK + np.arange(n) * self.CELL
        px, pz = np.meshgrid(gx, gz)
        flat_x, flat_z = px.ravel(), pz.ravel()
        raster = np.zeros(len(flat_x))
        under = np.zeros(len(flat_x))
        terrain = None
        best = np.full(len(flat_x), np.inf)
        reach = 4.0 + SHOULDER
        lo = np.array([gx[0] - reach, gz[0] - reach])
        hi = np.array([gx[-1] + reach, gz[-1] + reach])
        for profile in self.profiles:
            c = profile.centre
            inside = (c[:, 0] >= lo[0] - profile.half) & (c[:, 0] <= hi[0] + profile.half) & (c[:, 1] >= lo[1] - profile.half) & (c[:, 1] <= hi[1] + profile.half)
            ok = inside & ~np.isnan(profile.level)
            if not bool(ok.any()):
                continue
            if terrain is None:
                terrain = self.ground(flat_x, flat_z)
            idx = np.nonzero(ok)[0]
            for start in range(0, len(idx), 400):
                sel = idx[start:start + 400]
                dx = flat_x[:, None] - c[sel, 0][None, :]
                dz = flat_z[:, None] - c[sel, 1][None, :]
                along = dx * profile.tangent[sel, 0][None, :] + dz * profile.tangent[sel, 1][None, :]
                lateral = np.abs(dx * profile.normal[sel, 0][None, :] + dz * profile.normal[sel, 1][None, :])
                dist = np.hypot(lateral, np.maximum(np.abs(along) - profile.spacing / 2.0, 0.0))
                nearest = np.argmin(dist, axis=1)
                d = dist[np.arange(len(flat_x)), nearest]
                level = profile.level[sel][nearest]
                above = terrain > level + 0.15
                shoulder = np.where(above, WALL_SHOULDER, SHOULDER)
                weight = np.clip(1.0 - (d - profile.half) / shoulder, 0.0, 1.0)
                weight = weight * weight * (3.0 - 2.0 * weight)
                better = (d < best) & (weight > 0.0)
                raster = np.where(better, weight * (level - terrain), raster)
                best = np.where(better, d, best)
            covered = np.clip(1.0 - (best - profile.half) / SURFACE_EDGE, 0.0, 1.0)
            under = np.maximum(under, covered * covered * (3.0 - 2.0 * covered))
        for outline, level in self.pads:
            if outline[:, 0].max() < gx[0] - PAD_SHOULDER or outline[:, 0].min() > gx[-1] + PAD_SHOULDER \
                    or outline[:, 1].max() < gz[0] - PAD_SHOULDER or outline[:, 1].min() > gz[-1] + PAD_SHOULDER:
                continue
            if terrain is None:
                terrain = self.ground(flat_x, flat_z)
            inside = points_in_polygon(np.stack([flat_x, flat_z], axis=1), outline)
            edge = distance_to_polyline(np.stack([flat_x, flat_z], axis=1), np.vstack([outline, outline[:1]]))
            weight = np.where(inside, 1.0, np.clip(1.0 - edge / PAD_SHOULDER, 0.0, 1.0))
            weight = weight * weight * (3.0 - 2.0 * weight)
            raster = np.where(weight > 0.0, weight * (level - terrain), raster)
            covered = np.where(inside, 1.0, np.clip(1.0 - edge / SURFACE_EDGE, 0.0, 1.0))
            under = np.maximum(under, covered * covered * (3.0 - 2.0 * covered))
        result = np.stack([raster.reshape(n, n), under.reshape(n, n)])
        with self._lock:
            self._blocks[(bx, bz)] = result
        return result
