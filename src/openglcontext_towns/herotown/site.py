"""The ground of the hero town: rolling hills, the hill the Wyvern's Nest stands on, the way up it and the palisade round the village.

Metres, x east and z south, the origin at the middle of the tavern's tower. The tavern's own frame (``heroes.tavern``) is the world's:
its street is toward +z. The platform holds the tavern's court, curtain wall, stable, annex and garden with a margin; three of its sides
are cliffs and the fourth, toward +z, is a scarp with the causeway climbing it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.cliffs import Causeway, CliffHill, Face, Platform
from openglcontext_towns.terrain import Calmed, RollingTerrain

__all__ = ['Site', 'make_site', 'palisade_ring', 'ROLLING_RELIEF', 'PLATFORM_HALF', 'TOP_RISE', 'PALISADE_CENTRE', 'PALISADE_AXES',
           'WELL', 'PLAZA_RADIUS', 'GATE', 'ROAD_Z']

Array = np.ndarray

#: The land's relief (metres either side of the mean) and the width of its hills: hills 5 to 10 m from foot to crest.
ROLLING_RELIEF = 10.0
ROLLING_SCALE = 170.0
#: How much of the hills' height is kept in the village, and how far from its centre the village ground is calmed to.
VILLAGE_KEEP = 0.28
VILLAGE_INNER, VILLAGE_OUTER = 150.0, 260.0

#: The platform's half sizes, metres: the tavern's curtain wall spans x -21.8 to 22.4 and z -51.5 to +23, its street gate at z = +23 and the
#: forecourt's cobbles to z = +27.
PLATFORM_CENTRE = (0.0, -11.0)
PLATFORM_HALF = (28.0, 44.0)
PLATFORM_CORNER = 14.0
#: How far the platform stands over the ground at the middle of the hill, metres.
TOP_RISE = 8.0

#: The palisade: an oval round the hill and the houses.
PALISADE_CENTRE = (0.0, 28.0)
PALISADE_AXES = (110.0, 128.0)
PALISADE_EXPONENT = 2.3
PALISADE_SIDES = 48

#: The well and the open ground round it.
WELL = (0.0, 108.0)
PLAZA_RADIUS = 8.5


def palisade_ring(centre: tuple[float, float] = PALISADE_CENTRE, axes: tuple[float, float] = PALISADE_AXES,
                  exponent: float = PALISADE_EXPONENT, sides: int = PALISADE_SIDES) -> Array:
    """The palisade's corners (n, 2), counter-clockwise by signed area, with edge 0 horizontal and its middle on the south axis (the gate)."""
    theta = math.pi / 2.0 + (np.arange(sides) - 0.5) * 2.0 * math.pi / sides
    c, s = np.cos(theta), np.sin(theta)
    x = axes[0] * np.sign(c) * np.abs(c) ** (2.0 / exponent)
    z = axes[1] * np.sign(s) * np.abs(s) ** (2.0 / exponent)
    ring = np.stack([centre[0] + x, centre[1] + z], axis=1)
    # the first edge lies on the south axis: its two corners are mirror images, so its middle is at x = 0
    return ring


#: The gate: the middle of the palisade's south edge.
GATE = (0.0, float(palisade_ring()[0][1]))
#: The road runs east and west at this z, 13 m outside the gate.
ROAD_Z = GATE[1] + 13.0


@dataclass(frozen=True)
class Site:
    """The land and what stands on it that does not move: the terrain, the hill and its way up, the palisade, the well and the gate."""

    seed: int
    base: RollingTerrain
    calmed: Calmed
    hill: CliffHill
    ring: Array
    gate: Array
    well: Array

    @property
    def terrain(self) -> CliffHill:
        return self.hill

    @property
    def top(self) -> float:
        return self.hill.platform.top

    def hill_distance(self, x: Array, z: Array) -> Array:
        """Metres from the hill's platform edge (negative on it)."""
        return self.hill.platform.signed_distance(x, z)


def make_site(seed: int = 7) -> Site:
    """The site for ``seed``: the same seed gives the same hills, the same cliffs and the same causeway."""
    base = RollingTerrain(seed, relief=ROLLING_RELIEF, scale=ROLLING_SCALE)
    calmed = Calmed(base, (PLATFORM_CENTRE[0], PALISADE_CENTRE[1] + 30.0), VILLAGE_INNER, VILLAGE_OUTER, VILLAGE_KEEP)
    datum = float(calmed.height(np.array([0.0]), np.array([0.0]))[0])
    platform = Platform(PLATFORM_CENTRE, PLATFORM_HALF, PLATFORM_CORNER, datum + TOP_RISE)
    quarter = math.radians(34.0)
    faces = (Face(0.0, quarter, 'scarp'), Face(math.pi / 2.0, quarter, 'cliff'), Face(math.pi, quarter, 'cliff'),
             Face(-math.pi / 2.0, quarter, 'cliff'))
    front = PLATFORM_CENTRE[1] + PLATFORM_HALF[1]
    way = Causeway(((0.0, front), (0.0, front + 12.0), (4.0, front + 28.0), (3.0, front + 44.0), (-3.0, front + 58.0), (-2.0, WELL[1] - PLAZA_RADIUS)), 4.6)
    hill = CliffHill(calmed, platform, faces, way, seed=seed, crag=1.8)
    well = np.array(WELL)
    return Site(seed, base, calmed, hill, palisade_ring(), np.array(GATE), well)
