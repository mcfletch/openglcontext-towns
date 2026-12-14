"""Where the grass tufts of the meadow stand: thick under and round the tree clumps, thinner across the open ground near the camera.

The tufts are chosen on a jittered grid whose cells are numbered over the whole land, so two tiles that meet cut one pattern and the
same tuft is chosen whichever tile asks. Each cell holds a candidate, kept with the probability the density at its place calls for.
A candidate on a field, a way, the village, the hill or the causeway is dropped. There is no GL here: the arrays that come out are
drawn by :meth:`~openglcontext_towns.herotown.trees.HeroTrees.tufts`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.herotown.layout import HeroLayout
from openglcontext_towns.rng import unit_array

__all__ = ['Meadow', 'Tufts', 'DENSITY', 'MARGINS']

Array = np.ndarray
Bounds = tuple[float, float, float, float]

#: Tufts per square metre by band (0 within the near distance, 1 at walking distance): the open meadow, and under the trees of a clump.
DENSITY = {0: (0.35, 0.90), 1: (0.10, 0.32)}
#: The size of a tuft as a multiple of the picture's own: walking-distance tufts are larger so fewer of them cover the ground.
SIZE = {0: (1.1, 2.0), 1: (2.4, 4.0)}
#: How far from the edge of a clump's trees the extra density reaches before it falls to the open meadow's, metres.
CLUMP_FADE = 12.0
#: Metres a tuft keeps from a field's edge, the centre line of the road, a track or a path, and the palisade ring.
MARGINS = {'field': 4.0, 'road': 6.0, 'track': 4.0, 'path': 3.0, 'village': 14.0, 'hill': 22.0}
#: The numbers drawn for each cell of the grid, one per property of the tuft.
_DRAWS = 6


@dataclass(frozen=True)
class Tufts:
    """The tufts chosen for a region: places, size multiples, turns and the draw that picks each one's picture."""

    x: Array
    z: Array
    scale: Array
    yaw: Array
    pick: Array

    def __len__(self) -> int:
        return len(self.x)


class Meadow:
    """The grass of a layout's land: ``tufts(bounds, band)`` lists those that stand in a region, ``allowed`` says where grass may grow."""

    def __init__(self, layout: HeroLayout) -> None:
        self.layout = layout
        self.seed = layout.seed
        self.clumps = np.array([(c.x, c.z, c.radius) for c in layout.clumps], dtype='f8').reshape(-1, 3)
        self.parcels = [(p.polygon, p.polygon.min(axis=0) - MARGINS['field'] - 1.0, p.polygon.max(axis=0) + MARGINS['field'] + 1.0) for p in layout.parcels]
        self.ways = [(np.asarray(layout.road, dtype='f8'), MARGINS['road'])]
        self.ways += [(np.asarray(t, dtype='f8'), MARGINS['track']) for t in layout.tracks]
        self.ways += [(np.asarray(p, dtype='f8'), MARGINS['path']) for p in layout.paths]
        self.ring = np.asarray(layout.site.ring, dtype='f8')

    def allowed(self, x: Array, z: Array) -> Array:
        """Whether grass may stand at each point: clear of fields, ways, the village and the hill."""
        points = np.stack([np.asarray(x, dtype='f8'), np.asarray(z, dtype='f8')], axis=1)
        ok = np.ones(len(points), dtype=bool)
        site = self.layout.site
        ok &= site.hill_distance(points[:, 0], points[:, 1]) > MARGINS['hill']
        ok &= ~(points_in_polygon(points, self.ring) | (distance_to_polyline(points, np.vstack([self.ring, self.ring[:1]])) < MARGINS['village']))
        for line, margin in self.ways:
            if ok.any():
                near = (points[:, 0] > line[:, 0].min() - margin) & (points[:, 0] < line[:, 0].max() + margin) \
                    & (points[:, 1] > line[:, 1].min() - margin) & (points[:, 1] < line[:, 1].max() + margin)
                check = ok & near
                if check.any():
                    ok[check] &= distance_to_polyline(points[check], line) >= margin
        for polygon, low, high in self.parcels:
            check = ok & (points[:, 0] > low[0]) & (points[:, 0] < high[0]) & (points[:, 1] > low[1]) & (points[:, 1] < high[1])
            if check.any():
                inside = points_in_polygon(points[check], polygon)
                near = distance_to_polyline(points[check], np.vstack([polygon, polygon[:1]])) < MARGINS['field']
                ok[check] &= ~(inside | near)
        return ok

    def density(self, x: Array, z: Array, band: int) -> Array:
        """Tufts per square metre at each point: the clump density under a clump's trees, falling to the meadow's by ``CLUMP_FADE`` beyond them."""
        meadow, clump = DENSITY[band]
        out = np.full(len(x), meadow)
        if len(self.clumps):
            reach = np.hypot(x[:, None] - self.clumps[None, :, 0], z[:, None] - self.clumps[None, :, 1]) - self.clumps[None, :, 2]
            nearest = reach.min(axis=1)
            share = np.clip(1.0 - nearest / CLUMP_FADE, 0.0, 1.0)
            out = meadow + (clump - meadow) * share
        return out

    def tufts(self, bounds: Bounds, band: int) -> Tufts:
        """The tufts standing in ``bounds`` (x0, z0, x1, z1) at ``band``, 0 or 1."""
        x0, z0, x1, z1 = bounds
        top = DENSITY[band][1]
        spacing = 1.0 / np.sqrt(top)
        i0, i1 = int(np.floor(x0 / spacing)), int(np.ceil(x1 / spacing))
        j0, j1 = int(np.floor(z0 / spacing)), int(np.ceil(z1 / spacing))
        gi, gj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        gi, gj = gi.ravel().astype(np.int64), gj.ravel().astype(np.int64)
        cell = ((gi + 100_000) * 200_003 + (gj + 100_000)) * _DRAWS + band * 7_919 * _DRAWS
        draws = [unit_array(self.seed, cell + k) for k in range(_DRAWS)]
        x = (gi + draws[0]) * spacing
        z = (gj + draws[1]) * spacing
        inside = (x >= x0) & (x < x1) & (z >= z0) & (z < z1)
        x, z = x[inside], z[inside]
        draws = [d[inside] for d in draws]
        keep = draws[2] < self.density(x, z, band) / top
        return self._finish(x[keep], z[keep], [d[keep] for d in draws], band)

    def _finish(self, x: Array, z: Array, draws: list[Array], band: int) -> Tufts:
        ok = self.allowed(x, z) if len(x) else np.zeros(0, dtype=bool)
        low, high = SIZE[band]
        return Tufts(x[ok], z[ok], low + (high - low) * draws[3][ok], draws[4][ok] * np.pi, draws[5][ok])
