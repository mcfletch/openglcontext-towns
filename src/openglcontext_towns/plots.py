"""Burgage plots: long narrow plots along each frontage of a block, the house on the street edge."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openglcontext_towns.blocks import Block
from openglcontext_towns.fields import Fields
from openglcontext_towns.geometry import area, clip_convex, oriented_box, polygon_bounds
from openglcontext_towns.graph import RANK
from openglcontext_towns.rng import Stream, hash_u64

__all__ = ['Plot', 'plots_for_block']

#: The least depth of a plot, metres.
MIN_DEPTH = 6.5
#: The narrowest a plot is, metres.
MIN_WIDTH = 3.4
#: How much of a block's thickness one frontage takes at most, so the frontage opposite keeps room for plots too.
SHARE = 0.5
#: How much of a plot may lie over plots on other frontages of its block, and how much over those on the frontages either side of its own,
#: where a bend or a corner makes the two run into each other.
OVERLAP = 0.08
CORNER = 0.2
#: How much narrower the plots of a fully crowded frontage are, as a share, and how much deeper they are cut, metres.
NARROWING = 0.38
DEEPENING = 8.0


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
    #: How crowded the ground is, 0 open to 1 packed (:meth:`~openglcontext_towns.fields.Fields.crowding_at`).
    crowding: float = 0.0

    @property
    def width(self) -> float:
        return float(np.linalg.norm(self.front[1] - self.front[0]))

    @property
    def centre(self) -> np.ndarray:
        return (self.front[0] + self.front[1]) / 2 + self.inward * self.depth * 0.5


def _merged(cuts: list[float], least: float = MIN_WIDTH) -> list[float]:
    """``cuts`` (positions along a frontage, first and last its ends) without the cuts that leave a piece too narrow to build on:
    a piece that narrow is taken into the next one.
    """
    kept = list(cuts)
    while len(kept) > 2:
        widths = [b - a for a, b in zip(kept[:-1], kept[1:])]
        narrowest = min(range(len(widths)), key=lambda k: widths[k])
        if widths[narrowest] >= least:
            break
        # drop the cut between it and its shorter neighbour (an end piece has only one neighbour)
        if narrowest == 0:
            del kept[1]
        elif narrowest == len(widths) - 1:
            del kept[-2]
        else:
            del kept[narrowest if widths[narrowest - 1] <= widths[narrowest + 1] else narrowest + 1]
    return kept


def plots_for_block(block: Block, fields: Fields, seed: int) -> list[Plot]:
    """The plots of a block, frontage by frontage, longest and most important edge first."""
    poly = block.polygon
    n = len(poly)
    order = sorted(range(n), key=lambda i: (-RANK[block.kinds[i]], -float(np.linalg.norm(poly[(i + 1) % n] - poly[i])), i))
    accepted: list[tuple[np.ndarray, tuple[float, float, float, float], int]] = []
    plots: list[Plot] = []
    # a block can be built on from both sides only if each side keeps to its own half of it
    room = max(MIN_DEPTH, SHARE * min(oriented_box(poly)[2]))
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
        crowding = float(fields.crowding_at(probe[None, :])[0])
        kind = block.kinds[i]
        target = (4.8 + 7.2 * wealth ** 1.1) * (1.0 - NARROWING * crowding)
        target *= {'main': 1.15, 'street': 1.05, 'lane': 0.9, 'wall': 0.95}[kind]
        if kind in ('main', 'street'):
            target *= 1.0 + 0.6 * centrality ** 1.5
        count = max(1, round(length / target))
        stream = Stream(seed, 'plots', block.id, i)
        cuts = [0.0] + [length * (k + stream.child('cut', k).uniform(-0.22, 0.22)) / count for k in range(1, count)] + [length]
        cuts = _merged(cuts, MIN_WIDTH - 1.0 * crowding)
        depth0 = min(8.5 + 9.5 * wealth + DEEPENING * crowding, room)

        def fit(p0: np.ndarray, p1: np.ndarray, depth: float, i: int = i, inward: np.ndarray = inward) -> tuple[np.ndarray, np.ndarray, float] | None:
            """The plot on the frontage p0-p1 that keeps clear of the plots already made, shallower until it does."""
            for attempt in range(4):
                d = depth * (0.82 ** attempt)
                if d < MIN_DEPTH:
                    break
                quad = np.array([p0, p1, p1 + inward * d, p0 + inward * d])
                clipped = clip_convex(poly, quad)
                if len(clipped) < 3 or area(clipped) < 0.6 * area(quad):
                    continue
                corner = overlap = 0.0
                bq = polygon_bounds(quad)
                for other, ob, beside in accepted:
                    if bq[2] < ob[0] or bq[0] > ob[2] or bq[3] < ob[1] or bq[1] > ob[3]:
                        continue
                    shared = clip_convex(clipped, other)
                    if len(shared) >= 3:
                        if (beside - i) % n in (1, n - 1):
                            corner += area(shared)
                        else:
                            overlap += area(shared)
                if overlap < OVERLAP * area(clipped) and corner < CORNER * area(clipped):
                    return clipped, quad, d
            return None

        for k in range(len(cuts) - 1):
            s0, s1 = cuts[k], cuts[k + 1]
            p0, p1 = a + u * s0, a + u * s1
            s = stream.child('plot', k)
            # open ground varies its plots' depths; crowded ground cuts them toward the whole of the block's half
            variation = 0.85 + 0.3 * s.uniform()
            depth = depth0 * (variation + (1.0 - variation) * 0.8 * crowding)
            result = fit(p0, p1, depth)
            # a plot that runs into its neighbours at a corner is narrowed from the end that does, not left empty
            for shave in (1.5, 3.0):
                if result is not None or s1 - s0 - shave < MIN_WIDTH - crowding:
                    break
                for q0, q1 in ((p0 + u * shave, p1), (p0, p1 - u * shave)):
                    result = fit(q0, q1, depth)
                    if result is not None:
                        p0, p1 = q0, q1
                        break
            if result is None:
                continue
            clipped, quad, d = result
            accepted.append((quad, polygon_bounds(quad), i))
            pid = 'p%012x' % (hash_u64(seed, block.id, i, k) & 0xFFFFFFFFFFFF)
            plots.append(Plot(pid, block.id, clipped, (p0, p1), inward, d, kind, wealth, age, centrality, crowding))
    return plots
