"""Tree clumps: groups of 5 to 10 trees with open ground between them, placed so that every direction from the village has trees in it.

The centres are a Poisson-disc sample over the ground trees may stand on, with a minimum spacing, and then more centres are put where
the open ground is widest until no allowed point is farther than ``max_gap`` metres from a clump. :func:`direction_coverage` measures,
from a viewpoint, what share of the compass has a clump within a range.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.rng import Stream

__all__ = ['Tree', 'Clump', 'clump_centres', 'make_clumps', 'direction_coverage', 'SPECIES']

Array = np.ndarray
Predicate = Callable[[Array, Array], Array]

#: The kinds of tree a clump draws from, each with its share and its usual height range in metres.
SPECIES = {'maple': (0.58, (8.0, 15.0)), 'fir': (0.30, (9.0, 17.0)), 'oak': (0.12, (8.0, 14.0))}


@dataclass(frozen=True)
class Tree:
    """One tree: where it stands relative to its clump's centre, its kind, its height in metres and the way it faces."""

    dx: float
    dz: float
    species: str
    height: float
    yaw: float


@dataclass(frozen=True)
class Clump:
    """A group of trees round ``(x, z)`` within ``radius`` metres."""

    id: str
    x: float
    z: float
    radius: float
    trees: tuple[Tree, ...]


def clump_centres(bounds: tuple[float, float, float, float], allowed: Predicate, *, seed: int, spacing: float = 78.0, max_gap: float = 120.0,
                  fixed: Sequence[tuple[float, float]] = (), step: float = 12.0) -> Array:
    """Centres (n, 2) of clumps over ``bounds`` (x0, z0, x1, z1), on ground where ``allowed(x, z)`` holds.

    No two are closer than ``spacing * 0.85`` metres, and every allowed point within ``bounds`` is within ``max_gap`` of one, as far as
    a ``step`` metre grid of the ground can tell. ``fixed`` clumps are kept where they are and count toward both rules.
    """
    x0, z0, x1, z1 = bounds
    stream = Stream(seed, 'clump-centres')
    grid_x, grid_z = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(z0, z1 + step, step))
    ok = np.asarray(allowed(grid_x.ravel(), grid_z.ravel()), dtype=bool)
    candidates = np.stack([grid_x.ravel()[ok], grid_z.ravel()[ok]], axis=1)
    if not len(candidates):
        return np.zeros((0, 2))
    chosen: list[Array] = [np.array(p, dtype='f8') for p in fixed]
    minimum = spacing * 0.85
    order = np.array([stream.child('order', k).uniform() for k in range(len(candidates))]).argsort()
    # dart throwing over the allowed grid, each point with a jitter, takes the points in a random order that keep their distance
    taken = np.array(chosen).reshape(-1, 2)
    for k in order:
        p = candidates[k] + np.array([stream.child('jx', int(k)).uniform(-step, step) / 2, stream.child('jz', int(k)).uniform(-step, step) / 2])
        if len(taken) and float(np.min(np.hypot(taken[:, 0] - p[0], taken[:, 1] - p[1]))) < minimum:
            continue
        taken = np.vstack([taken, p])
    # then every allowed point is brought within the gap of a clump, widest open ground first
    nearest = _nearest(candidates, taken)
    while float(nearest.max()) > max_gap:
        far = candidates[int(np.argmax(nearest))]
        taken = np.vstack([taken, far])
        nearest = np.minimum(nearest, np.hypot(candidates[:, 0] - far[0], candidates[:, 1] - far[1]))
    return taken[len(fixed):] if len(fixed) else taken


def _nearest(points: Array, taken: Array) -> Array:
    if not len(taken):
        return np.full(len(points), np.inf)
    out = np.full(len(points), np.inf)
    for p in taken:
        out = np.minimum(out, np.hypot(points[:, 0] - p[0], points[:, 1] - p[1]))
    return out


def make_clumps(centres: Array, *, seed: int, trees: tuple[int, int] = (5, 10), radius: tuple[float, float] = (7.0, 15.0)) -> list[Clump]:
    """A clump of ``trees[0]`` to ``trees[1]`` trees at each centre, of mixed kinds and heights, none closer than 2.6 m to another.

    A clump is mostly one or two kinds with a few of another, as a wood's edge is: the kinds and the sizes come from the clump's own stream.
    """
    out: list[Clump] = []
    names = list(SPECIES)
    for k, (cx, cz) in enumerate(centres):
        s = Stream(seed, 'clump', k)
        count = s.integer(trees[0], trees[1])
        reach = s.uniform(*radius) * (0.7 + 0.3 * count / trees[1])
        lead = s.choice(names, [SPECIES[n][0] for n in names])
        others = [n for n in names if n != lead]
        second = s.child('second').choice(others, [SPECIES[n][0] for n in others])
        placed: list[Tree] = []
        for t in range(count):
            for attempt in range(40):
                p = s.child('tree', t, attempt)
                a, r = p.uniform(0.0, math.tau), reach * math.sqrt(p.uniform(0.0, 1.0))
                dx, dz = r * math.cos(a), r * math.sin(a)
                if all(math.hypot(dx - o.dx, dz - o.dz) >= 2.6 for o in placed):
                    break
            else:
                continue
            roll = s.child('kind', t).uniform()
            species = lead if t == 0 else second if t == 1 else lead if roll < 0.55 else second if roll < 0.85 else s.child('kind', t, 'other').choice(names, [SPECIES[n][0] for n in names])
            lo, hi = SPECIES[species][1]
            # the trees at the middle of a clump are the tallest, as in a stand that has grown up together
            lift = 1.0 - 0.45 * (r / max(reach, 1e-6))
            placed.append(Tree(dx, dz, species, lo + (hi - lo) * p.uniform(0.0, 1.0) * lift, p.uniform(0.0, math.tau)))
        out.append(Clump('c%03d' % k, float(cx), float(cz), reach + 3.0, tuple(placed)))
    return out


def direction_coverage(viewpoint: tuple[float, float], clumps: Sequence[Clump], *, reach: float = 400.0, sectors: int = 36,
                       near: float = 20.0) -> float:
    """The share of ``sectors`` equal slices of the compass round ``viewpoint`` that have a clump in them between ``near`` and ``reach`` metres off.

    A clump covers the slices its own width spans: a clump of radius ``r`` at distance ``d`` takes in the bearings within ``atan(r / d)``
    of its centre's.
    """
    covered = np.zeros(sectors, dtype=bool)
    width = 2.0 * math.pi / sectors
    for c in clumps:
        dx, dz = c.x - viewpoint[0], c.z - viewpoint[1]
        d = math.hypot(dx, dz)
        if d < near or d > reach:
            continue
        bearing = math.atan2(dx, dz) % (2.0 * math.pi)
        half = math.atan2(c.radius, d)
        lo, hi = bearing - half, bearing + half
        for k in range(int(math.floor(lo / width)), int(math.floor(hi / width)) + 1):
            covered[k % sectors] = True
    return float(covered.mean())
