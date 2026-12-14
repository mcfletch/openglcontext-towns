"""Least-cost routes across the ground: slope and water make a path longer, so streets bend round them."""
from __future__ import annotations

import heapq
import math

import numpy as np

from openglcontext_towns.geometry import chaikin, simplify_polyline
from openglcontext_towns.noise import fractal_noise
from openglcontext_towns.terrain import Terrain, slope

__all__ = ['CostGrid']

SQRT2 = math.sqrt(2.0)
_STEPS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2),
          (-1, -1, SQRT2)]


class CostGrid:
    """A coarse grid of the cost of walking each cell: 1 on flat ground, more on a slope, blocked on water."""

    def __init__(self, terrain: Terrain, bounds: tuple[float, float, float, float], seed: int, cell: float = 6.0,
                 wiggle: float = 0.45, steep: float = 0.22, bridge_cost: float | None = 14.0) -> None:
        x0, z0, x1, z1 = bounds
        self.cell = cell
        self.x0, self.z0 = x0, z0
        self.nx = int((x1 - x0) / cell) + 1
        self.nz = int((z1 - z0) / cell) + 1
        xs = x0 + (np.arange(self.nx) + 0.5) * cell
        zs = z0 + (np.arange(self.nz) + 0.5) * cell
        gx, gz = np.meshgrid(xs, zs)
        self.height = terrain.height(gx, gz)
        grade = slope(terrain, gx, gz, step=cell * 0.5)
        water = terrain.water(gx, gz)
        # a water cell next to dry ground is blocked too, so a road does not hug the bank
        wet = water.copy()
        wet[1:, :] |= water[:-1, :]
        wet[:-1, :] |= water[1:, :]
        wet[:, 1:] |= water[:, :-1]
        wet[:, :-1] |= water[:, 1:]
        wobble = fractal_noise(seed + 3, gx, gz, 55.0, 2)
        cost = 1.0 + (grade / steep) ** 2 * 6.0 + wiggle * wobble * 2.0
        #: What a cell of water costs to cross: a bridge is long, but it is cheaper than no road. None forbids it.
        cost[wet] = np.inf if bridge_cost is None else cost[wet] + bridge_cost
        self.cost = cost
        self.water = wet

    def cell_of(self, p: np.ndarray) -> tuple[int, int]:
        i = int((p[0] - self.x0) / self.cell)
        j = int((p[1] - self.z0) / self.cell)
        return min(max(i, 0), self.nx - 1), min(max(j, 0), self.nz - 1)

    def centre(self, i: int, j: int) -> np.ndarray:
        return np.array([self.x0 + (i + 0.5) * self.cell, self.z0 + (j + 0.5) * self.cell])

    def blocked(self, p: np.ndarray) -> bool:
        i, j = self.cell_of(p)
        return bool(np.isinf(self.cost[j, i]))

    def nearest_open(self, p: np.ndarray, radius: int = 6) -> np.ndarray | None:
        i, j = self.cell_of(p)
        if not np.isinf(self.cost[j, i]):
            return p
        best, best_d = None, 1e18
        for dj in range(-radius, radius + 1):
            for di in range(-radius, radius + 1):
                ii, jj = i + di, j + dj
                if 0 <= ii < self.nx and 0 <= jj < self.nz and not np.isinf(self.cost[jj, ii]):
                    d = di * di + dj * dj
                    if d < best_d:
                        best, best_d = self.centre(ii, jj), d
        return best

    def route(self, start: np.ndarray, goal: np.ndarray, margin: float = 60.0) -> np.ndarray | None:
        """The cheapest path from ``start`` to ``goal``, smoothed, or None when water cuts them apart."""
        s = self.cell_of(start)
        g = self.cell_of(goal)
        if np.isinf(self.cost[s[1], s[0]]) or np.isinf(self.cost[g[1], g[0]]):
            return None
        pad = int(margin / self.cell)
        lo_i, hi_i = max(min(s[0], g[0]) - pad, 0), min(max(s[0], g[0]) + pad, self.nx - 1)
        lo_j, hi_j = max(min(s[1], g[1]) - pad, 0), min(max(s[1], g[1]) + pad, self.nz - 1)
        cost = self.cost
        best: dict[tuple[int, int], float] = {s: 0.0}
        came: dict[tuple[int, int], tuple[int, int]] = {}
        heap: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, s)]
        while heap:
            _, g_cost, cur = heapq.heappop(heap)
            if cur == g:
                break
            if g_cost > best.get(cur, 1e18):
                continue
            ci, cj = cur
            for di, dj, step in _STEPS:
                ni, nj = ci + di, cj + dj
                if ni < lo_i or ni > hi_i or nj < lo_j or nj > hi_j:
                    continue
                c = cost[nj, ni]
                if c == np.inf:
                    continue
                new = g_cost + step * 0.5 * (c + cost[cj, ci])
                if new < best.get((ni, nj), 1e18):
                    best[(ni, nj)] = new
                    came[(ni, nj)] = cur
                    h = math.hypot(g[0] - ni, g[1] - nj)
                    heapq.heappush(heap, (new + h, new, (ni, nj)))
        if g not in came and s != g:
            return None
        path = [g]
        while path[-1] != s:
            path.append(came[path[-1]])
        cells = path[::-1]
        pts = np.array([self.centre(i, j) for i, j in cells])
        pts[0], pts[-1] = start, goal
        pts = simplify_polyline(pts, self.cell * 0.4)
        # corner-cutting rounds the grid's right angles into the curve of a worn track
        return chaikin(pts, 2) if len(pts) > 2 else pts
