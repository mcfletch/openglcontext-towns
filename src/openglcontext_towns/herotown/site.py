"""The ground of the hero town: rolling hills, the hill the Wyvern's Nest stands on, the way up it and the palisade round the village.

Metres, x east and z south, the origin at the middle of the tavern's tower. The tavern's own frame (``heroes.tavern``) is the world's:
its street is toward +z. The platform holds the tavern's court, curtain wall, stable, annex and garden with a margin; three of its sides
are cliffs and the fourth, toward +z, is a scarp with the causeway climbing it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from openglcontext_towns.cliffs import Causeway, CliffHill, Face, Lobe, Outline, Platform
from openglcontext_towns.enclosure import grown_outline
from openglcontext_towns.herotown.network import (
    GATE,
    HALF_WIDTH,
    PLAZA_RADIUS,
    ROAD_Z,
    WELL,
    Lane,
    hill_clearance,
    lane_network,
)
from openglcontext_towns.terrain import Calmed, RollingTerrain, Terrain

__all__ = ['Site', 'make_site', 'palisade_ring', 'ROLLING_RELIEF', 'PLATFORM_HALF', 'TOP_RISE', 'PALISADE_CENTRE', 'PALISADE_CLEAR', 'PALISADE_TOWER_EVERY',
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
#: How far the platform stands over the ground at the middle of the hill, metres: the height of the stronghold's hill, which the
#: faces, the way up and the tower seen from the village all follow.
TOP_RISE = 15.0

#: The middle of the land the village stands in: fields, tree clumps and the walkable region are measured from it.
PALISADE_CENTRE = (0.0, 28.0)
#: How far inside the palisade a plot stands at the least, metres.
PALISADE_CLEAR = 4.5
#: How far the palisade stands from the hill's talus on the sides with no houses, metres.
HILL_WALL = 13.0
#: The gate-house spans this far each side of the gate, so the straight gate edge of the ring is twice it.
GATE_EDGE_HALF = 9.0
#: Watch towers stand on the palisade's sharp corners and at most this far apart along it, metres.
PALISADE_TOWER_EVERY = 48.0


def _along(line: Array, spacing: float) -> Array:
    """Points on a polyline (n, 2) every ``spacing`` metres, both ends included."""
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.unique(np.minimum(np.append(np.arange(0.0, along[-1], spacing), along[-1]), along[-1]))
    return np.stack([np.interp(s, along, line[:, 0]), np.interp(s, along, line[:, 1])], axis=1)


def palisade_ring(hill: CliffHill, lanes: Sequence[Lane], seed: int = 7, plots: Sequence[Array] | None = None,
                  yards: Sequence[Array] = ()) -> Array:
    """The palisade's corners (n, 2), counter-clockwise by signed area, drawn round the hill, the lanes and the plots.

    Edge 0 is the straight gate edge, 18 m long and centred on ``GATE``. The ring keeps the hill's talus and ``HILL_WALL`` metres
    beyond it inside, and is otherwise the irregular outline ``enclosure.grown_outline`` makes, off the steep ground. With ``plots``
    (outlines, (n, 2) each) it stands ``PALISADE_CLEAR`` plus two metres outside every one of them, 3.5 m outside every outline of
    ``yards`` and 5 m outside every lane; without them it stands ``reach`` metres off each lane (see ``Lane``), which is room for the
    plots a lane takes.
    """
    probes: list[Array] = []
    margins: list[float] = []
    for lane in lanes:
        for p in _along(lane.points, 6.0):
            probes.append(p)
            margins.append(HALF_WIDTH[lane.kind] + 5.0 if plots is not None else lane.reach + PALISADE_CLEAR)
    for plot in plots or ():
        for p in _along(np.vstack([plot, plot[:1]]), 2.5):
            probes.append(p)
            margins.append(PALISADE_CLEAR + 2.0)
    for yard in yards:
        for p in _along(np.vstack([yard, yard[:1]]), 2.5):
            probes.append(p)
            margins.append(3.5)
    rim, normals = hill.platform.contour(8.0)
    clear = hill_clearance(hill)
    for p, n in zip(rim, normals):
        probes.append(p + n * clear)
        margins.append(HILL_WALL)
    return grown_outline(np.array(probes), np.array(margins), gate=GATE, outward=(0.0, 1.0), gate_half=GATE_EDGE_HALF, seed=seed,
                         centre=(0.0, 40.0), height=hill.base.height)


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
    lanes: tuple[Lane, ...] = ()

    def fitted(self, plots: Sequence[Array], yards: Sequence[Array] = ()) -> Site:
        """This site with the palisade drawn round ``plots`` and ``yards`` (outlines) and the lanes instead of round the room the lanes allow."""
        return replace(self, ring=palisade_ring(self.hill, self.lanes, self.seed, plots, yards))

    @property
    def terrain(self) -> CliffHill:
        return self.hill

    @property
    def top(self) -> float:
        return self.hill.platform.top

    def hill_distance(self, x: Array, z: Array) -> Array:
        """Metres from the hill's platform edge (negative on it)."""
        return self.hill.platform.signed_distance(x, z)


def make_hill(calmed: Terrain, top: float, seed: int) -> CliffHill:
    """The hill: a platform at ``top`` metres with an irregular edge, a cliff on its west, north and east sides and a lower bank on the south,
    the flank under them, and the causeway that climbs the spur on the south."""
    outline = Outline((Lobe(0.0, 0.4, 1.2, 40.0), Lobe(math.pi / 2.0, 3.0, 3.8, 42.0), Lobe(math.pi, 3.2, 5.4, 32.0),
                       Lobe(-math.pi / 2.0, 3.0, 3.8, 38.0)), seed)
    platform = Platform(PLATFORM_CENTRE, PLATFORM_HALF, PLATFORM_CORNER, top, outline)
    # bare rock for most of the hill's height on every side, standing on a short apron of scree
    faces = (Face(0.0, 'bank', 0.82 * TOP_RISE, 0.20, 0.20, 'rock_cracked'), Face(math.pi / 2.0, 'cliff', 0.88 * TOP_RISE, 0.06, 0.34, 'rock_strata'),
             Face(math.pi, 'cliff', 0.85 * TOP_RISE, 0.115, 0.30, 'rock_cracked'), Face(-math.pi / 2.0, 'cliff', 0.82 * TOP_RISE, 0.20, 0.36, 'rock_strata'))
    # the road starts on the platform's edge where it crosses x = 0, at the platform's own level
    edge = platform.offset_along(np.array([[0.0, PLATFORM_CENTRE[1] + PLATFORM_HALF[1]]]), np.array([[0.0, 1.0]]), np.zeros(1))[0][0, 1]
    front = float(edge)
    line = ((0.0, front), (-1.5, front + 10.0), (5.0, front + 22.0), (10.0, front + 34.0), (8.0, front + 46.0), (0.0, front + 55.0),
            (-4.0, front + 62.0), (-2.0, WELL[1] - PLAZA_RADIUS))
    way = Causeway(line, 4.6, (5.6, 5.0, 4.4, 4.0, 4.2, 4.6, 4.8, 5.0))
    return CliffHill(calmed, platform, faces, way, seed=seed)


def make_site(seed: int = 7) -> Site:
    """The site for ``seed``: the same seed gives the same hills, the same cliffs and the same causeway."""
    base = RollingTerrain(seed, relief=ROLLING_RELIEF, scale=ROLLING_SCALE)
    calmed = Calmed(base, (PLATFORM_CENTRE[0], PALISADE_CENTRE[1] + 30.0), VILLAGE_INNER, VILLAGE_OUTER, VILLAGE_KEEP)
    datum = float(calmed.height(np.array([0.0]), np.array([0.0]))[0])
    hill = make_hill(calmed, datum + TOP_RISE, seed)
    well = np.array(WELL)
    lanes = lane_network(hill, seed)
    return Site(seed, base, calmed, hill, palisade_ring(hill, lanes, seed), np.array(GATE), well, tuple(lanes))
