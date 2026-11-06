"""Burgage plots: long narrow plots along each frontage of a block, the house on the street edge."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opengl_towns.blocks import Block
from opengl_towns.fields import Fields
from opengl_towns.geometry import area, clip_convex, polygon_bounds
from opengl_towns.graph import RANK
from opengl_towns.rng import Stream, hash_u64

__all__ = ['Plot', 'plots_for_block']


@dataclass
class Plot:
    """A plot: its outline and the frontage the building stands on."""

    id: str
    block: str
    polygon: np.ndarray
    #: The frontage in the order it is walked (the block's interior is on the left).
    front: tuple[np.ndarray, np.ndarray]
    inward: np.ndarray
    depth: float
    kind: str
    wealth: float
    age: float
    centrality: float

    @property
    def width(self) -> float:
        return float(np.linalg.norm(self.front[1] - self.front[0]))

    @property
    def centre(self) -> np.ndarray:
        return (self.front[0] + self.front[1]) / 2 + self.inward * self.depth * 0.5


def plots_for_block(block: Block, fields: Fields, seed: int) -> list[Plot]:
    """The plots of a block, frontage by frontage, longest and most important edge first."""
    poly = block.polygon
    n = len(poly)
    order = sorted(range(n), key=lambda i: (-RANK[block.kinds[i]], -float(np.linalg.norm(poly[(i + 1) % n] - poly[i])), i))
    accepted: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []
    plots: list[Plot] = []
    for i in order:
        a, b = poly[i], poly[(i + 1) % n]
        length = float(np.linalg.norm(b - a))
        if length < 3.8 or block.kinds[i] == 'edge':
            continue
        u = (b - a) / length
        inward = np.array([-u[1], u[0]])
        mid = (a + b) / 2
        probe = mid + inward * 6.0
        wealth = float(fields.wealth(probe[None, :])[0])
        age = float(fields.age(probe[None, :])[0])
        centrality = float(fields.centrality(probe[None, :])[0])
        kind = block.kinds[i]
        target = 4.8 + 7.2 * wealth ** 1.1
        target *= {'main': 1.15, 'street': 1.05, 'lane': 0.9, 'wall': 0.95}[kind]
        if kind in ('main', 'street'):
            target *= 1.0 + 0.6 * centrality ** 1.5
        count = max(1, round(length / target))
        stream = Stream(seed, 'plots', block.id, i)
        cuts = [0.0] + [length * (k + stream.child('cut', k).uniform(-0.22, 0.22)) / count for k in range(1, count)] + [length]
        depth0 = 9.5 + 11.5 * wealth
        for k in range(count):
            s0, s1 = cuts[k], cuts[k + 1]
            if s1 - s0 < 2.8:
                continue
            p0, p1 = a + u * s0, a + u * s1
            s = stream.child('plot', k)
            depth = depth0 * (0.85 + 0.3 * s.uniform())
            result = None
            for attempt in range(4):
                d = depth * (0.82 ** attempt)
                if d < 6.5:
                    break
                quad = np.array([p0, p1, p1 + inward * d, p0 + inward * d])
                clipped = clip_convex(poly, quad)
                if len(clipped) < 3 or area(clipped) < 0.6 * area(quad):
                    continue
                overlap = 0.0
                bq = polygon_bounds(quad)
                for other, ob in accepted:
                    if bq[2] < ob[0] or bq[0] > ob[2] or bq[3] < ob[1] or bq[1] > ob[3]:
                        continue
                    shared = clip_convex(quad, other)
                    if len(shared) >= 3:
                        overlap += area(shared)
                if overlap < 0.08 * area(quad):
                    result = (clipped, quad, d)
                    break
            if result is None:
                continue
            clipped, quad, d = result
            accepted.append((quad, polygon_bounds(quad)))
            pid = 'p%012x' % (hash_u64(seed, block.id, i, k) & 0xFFFFFFFFFFFF)
            plots.append(Plot(pid, block.id, clipped, (p0, p1), inward, d, kind, wealth, age, centrality))
    return plots
