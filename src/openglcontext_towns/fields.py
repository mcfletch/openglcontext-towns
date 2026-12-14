"""Wealth, age, density and centrality: stateless fields over the town's ground.

Each field is a function of position, the plan and the seed. Nothing is accumulated
or simulated, so a point's value does not depend on any other point's, and an edit
changes a field only where the edited thing reaches.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.geometry import distance_to_polyline, points_in_polygon
from openglcontext_towns.noise import fractal_noise
from openglcontext_towns.plan import TownPlan

__all__ = ['Fields', 'NUCLEUS_KINDS']

#: Features that a town grows around, with how strongly each pulls wealth toward it.
NUCLEUS_KINDS = {'market': 1.0, 'cathedral': 0.8, 'church': 0.5, 'townhall': 0.9, 'guildhall': 0.8,
                 'castle': 0.7, 'cross': 0.4, 'well': 0.2}

#: Wealth a zone pulls toward, and how hard.
ZONE_WEALTH = {'noble': 0.92, 'merchant': 0.66, 'craft': 0.40, 'market': 0.60, 'tenements': 0.16,
               'slum': 0.04, 'docks': 0.28, 'thieves': 0.10, 'religious': 0.5}


#: The crowding of a thieves' quarter however open the town round it is.
THIEVES_CROWDING = 0.75


class Fields:
    """Field evaluation for one plan."""

    def __init__(self, plan: TownPlan, main_roads: list[np.ndarray] | None = None) -> None:
        self.plan = plan
        self.seed = plan.world.seed
        self.centre = np.array(plan.world.centre, dtype='f8')
        self.radius = plan.world.radius
        nuclei = [(np.array(f.position, dtype='f8'), NUCLEUS_KINDS[f.kind])
                  for f in plan.features if f.kind in NUCLEUS_KINDS]
        self.nuclei = nuclei or [(self.centre, 1.0)]
        self.main_roads = main_roads or []
        self._zones = [(np.array(z.polygon, dtype='f8'), ZONE_WEALTH.get(z.kind), z.kind, z.strength)
                       for z in plan.zones]

    def set_main_roads(self, roads: list[np.ndarray]) -> None:
        self.main_roads = roads

    def distance_to_core(self, pts: np.ndarray) -> np.ndarray:
        best = np.full(len(pts), np.inf)
        for p, _ in self.nuclei:
            if True:
                best = np.minimum(best, np.linalg.norm(pts - p, axis=1))
        return best

    def centrality(self, pts: np.ndarray) -> np.ndarray:
        """1 at the market, falling over about a third of the town's radius; roads add a ridge."""
        scale = self.radius * 0.38
        pull = np.zeros(len(pts))
        for p, weight in self.nuclei:
            pull = np.maximum(pull, weight * np.exp(-np.linalg.norm(pts - p, axis=1) / scale))
        for road in self.main_roads:
            pull = np.maximum(pull, 0.78 * np.exp(-distance_to_polyline(pts, road) / 22.0)
                              * np.exp(-self.distance_to_core(pts) / (self.radius * 0.9)))
        return np.clip(pull, 0.0, 1.0)

    def wealth(self, pts: np.ndarray) -> np.ndarray:
        """0 for the poorest ground, 1 for the richest."""
        centre = self.centrality(pts)
        noise = fractal_noise(self.seed + 7, pts[:, 0], pts[:, 1], 70.0, 3) - 0.5
        edge = np.clip(self.distance_to_core(pts) / self.radius, 0.0, 1.4)
        w = 0.10 + 0.78 * centre ** 0.9 + 0.30 * noise - 0.12 * np.clip(edge - 0.7, 0, 1)
        for polygon, target, _kind, strength in self._zones:
            if target is None:
                continue
            inside = points_in_polygon(pts, polygon)
            w = np.where(inside, w * (1 - 0.85 * strength) + target * 0.85 * strength, w)
        return np.clip(w, 0.0, 1.0)

    def age(self, pts: np.ndarray) -> np.ndarray:
        """0 for the oldest ground (the nucleus), 1 for the newest (the edge and the suburbs)."""
        noise = fractal_noise(self.seed + 13, pts[:, 0], pts[:, 1], 110.0, 2) - 0.5
        d = self.distance_to_core(pts) / self.radius
        return np.clip(d ** 0.9 + 0.35 * noise, 0.0, 1.0)

    def density(self, pts: np.ndarray) -> np.ndarray:
        """How built-up the ground is, 1 in the core falling to the edge."""
        d = self.distance_to_core(pts) / self.radius
        noise = fractal_noise(self.seed + 29, pts[:, 0], pts[:, 1], 90.0, 2) - 0.5
        return np.clip(1.15 - d + 0.25 * noise, 0.05, 1.0)

    def crowding_at(self, pts: np.ndarray) -> np.ndarray:
        """How crowded the ground is, 0 for open to 1 for packed: the town's density, raised toward the core and to at least
        :data:`THIEVES_CROWDING` in a thieves' quarter.
        """
        base = self.plan.world.crowding
        core = np.clip(self.density(pts), 0.0, 1.0)
        crowding = base * (0.55 + 0.45 * core)
        for polygon, _target, kind, _strength in self._zones:
            if kind == 'thieves':
                crowding = np.where(points_in_polygon(pts, polygon), np.maximum(crowding, THIEVES_CROWDING), crowding)
        return crowding

    def zone_kind_at(self, pts: np.ndarray) -> list[str]:
        """The kind of the first zone covering each point, or ''."""
        kinds = [''] * len(pts)
        for polygon, _target, kind, _strength in self._zones:
            inside = points_in_polygon(pts, polygon)
            for i in np.flatnonzero(inside):
                if not kinds[i]:
                    kinds[i] = kind
        return kinds
