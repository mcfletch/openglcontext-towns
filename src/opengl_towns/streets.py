"""The street skeleton: gates joined to the market, features joined to the network, infill streets and loops.

Streets are routed over a cost grid of slope and water, so on a hillside they follow the
contour and round a pond. The network grows as a tree (each new street runs to the nearest
existing one), then dead ends are joined to nearby streets that are far away by road, which is
what makes blocks. Every choice comes from the hash random source at a structural address.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from opengl_towns.fields import Fields
from opengl_towns.geometry import points_in_polygon, polyline_length, resample_polyline
from opengl_towns.noise import fractal_noise
from opengl_towns.plan import TownPlan
from opengl_towns.rng import Stream
from opengl_towns.routing import CostGrid
from opengl_towns.terrain import Terrain

__all__ = ['StreetNetwork', 'generate_streets']

VERTEX_SPACING = 12.0


@dataclass
class StreetNetwork:
    """The ways of a town: each a polyline with a kind and a stable id, and the boundary around them."""

    lines: list[tuple[str, str, np.ndarray]] = field(default_factory=list)
    boundary: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    gates: list[np.ndarray] = field(default_factory=list)
    core: np.ndarray = field(default_factory=lambda: np.zeros(2))
    grid: CostGrid | None = None
    #: Spans where a way crosses water: (start, end, width of the way), in x, z.
    bridges: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)

    def polylines(self) -> list[tuple[np.ndarray, str]]:
        return [(pts, kind) for _id, kind, pts in self.lines]

    def vertices(self) -> np.ndarray:
        if not self.lines:
            return np.zeros((0, 2))
        return np.vstack([pts for _i, _k, pts in self.lines])


def _boundary(plan: TownPlan, terrain: Terrain, centre: np.ndarray, radius: float) -> np.ndarray:
    seed = plan.world.seed
    angles = np.linspace(0, 2 * math.pi, 56, endpoint=False)
    ring = []
    for a in angles:
        r = radius * (0.88 + 0.24 * fractal_noise(seed + 41, np.array([math.cos(a) * 90.0]),
                                                    np.array([math.sin(a) * 90.0]), 70.0, 2)[0])
        for _ in range(12):
            p = centre + r * np.array([math.cos(a), math.sin(a)])
            if not terrain.water(np.array([p[0]]), np.array([p[1]]))[0]:
                break
            r *= 0.92
        ring.append(centre + r * np.array([math.cos(a), math.sin(a)]))
    return np.array(ring)


def _nearest(vertices: np.ndarray, p: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray | None:
    if len(vertices) == 0:
        return None
    d = np.linalg.norm(vertices - p, axis=1)
    if exclude is not None and len(exclude):
        d = np.where(np.isin(np.round(vertices, 3).view([('', 'f8'), ('', 'f8')]).ravel(),
                             np.round(exclude, 3).view([('', 'f8'), ('', 'f8')]).ravel()), np.inf, d)
    k = int(np.argmin(d))
    return vertices[k] if np.isfinite(d[k]) else None


def generate_streets(plan: TownPlan, terrain: Terrain, fields: Fields) -> StreetNetwork:
    """Lay out the town's streets for a plan on a terrain."""
    world = plan.world
    seed = world.seed
    stream = Stream(seed, 'streets')
    markets = plan.of_kind('market')
    core = np.array(markets[0].position if markets else world.centre, dtype='f8')
    centre = np.array(world.centre, dtype='f8')
    radius = world.radius
    boundary = _boundary(plan, terrain, centre, radius)
    extent = radius * 1.25
    cell = 6.0 if radius <= 300 else 10.0
    grid = CostGrid(terrain, (centre[0] - extent, centre[1] - extent, centre[0] + extent, centre[1] + extent), seed,
                    cell=cell)
    net = StreetNetwork(boundary=boundary, core=core, grid=grid)
    counter = 0

    def add(kind: str, pts: np.ndarray, name: str | None = None) -> None:
        nonlocal counter
        counter += 1
        dense = resample_polyline(pts, VERTEX_SPACING) if len(pts) > 1 else pts
        dense[0], dense[-1] = pts[0], pts[-1]
        net.lines.append((name or '%s%d' % (kind[0], counter), kind, dense))

    # streets the plan draws are kept as they are
    for road in plan.roads:
        pts = np.array(road.points, dtype='f8')
        if len(pts) >= 2:
            add(road.kind, pts, road.id)

    # the market square's edge, a ring street where the roads from the gates end
    market_r = (math.hypot(*markets[0].size) * 0.5 + 3.0) if markets else 14.0
    ring_ends: list[np.ndarray] = []

    def toward_core(p: np.ndarray) -> np.ndarray:
        d = core - p
        n = np.linalg.norm(d)
        return core if n < market_r else p + d / n * (n - market_r)

    # gates, evenly spread round the boundary with a hash jitter
    count = 4 + int(radius / 110)
    base = stream.child('gates').uniform(0, 2 * math.pi)
    for k in range(count):
        s = stream.child('gate', k)
        angle = base + 2 * math.pi * (k + s.uniform(-0.28, 0.28)) / count
        direction = np.array([math.cos(angle), math.sin(angle)])
        hit = None
        for m in range(len(boundary)):
            a, b = boundary[m] - centre, boundary[(m + 1) % len(boundary)] - centre
            cross = a[0] * b[1] - a[1] * b[0]
            if abs(cross) < 1e-9:
                continue
            # ray from the centre against the boundary edge
            t = (a[0] * direction[1] - a[1] * direction[0])
            u = (direction[0] * (b[1] - a[1]) - direction[1] * (b[0] - a[0]))
            den = direction[0] * (b[1] - a[1]) - direction[1] * (b[0] - a[0])
            if abs(den) < 1e-9:
                continue
            ss = (a[0] * (b[1] - a[1]) - a[1] * (b[0] - a[0])) / den
            tt = (a[0] * direction[1] - a[1] * direction[0]) / den
            if ss > 0 and 0 <= tt <= 1:
                hit = centre + direction * ss
                break
            del t, u
        if hit is None:
            continue
        p = grid.nearest_open(hit)
        if p is None:
            continue
        net.gates.append(p)
    order = sorted(range(len(net.gates)), key=lambda i: np.linalg.norm(net.gates[i] - core))
    placed_gates: list[np.ndarray] = []
    for i in order:
        g = net.gates[i]
        verts = net.vertices()
        target = _nearest(verts, g)
        goal = toward_core(g)
        # join the nearest existing way when it is much nearer than the core
        if target is not None and np.linalg.norm(target - g) < 0.55 * np.linalg.norm(goal - g):
            goal = target
        goal_open = grid.nearest_open(goal)
        route = grid.route(g, goal_open) if goal_open is not None else None
        if route is None:
            continue
        add('main', route)
        placed_gates.append(g)
        if np.linalg.norm(route[-1] - core) < market_r * 1.05:
            ring_ends.append(route[-1])
    net.gates = placed_gates

    angles = sorted({round(2 * math.pi * k / 28, 6) for k in range(28)}
                    | {round(math.atan2(*(e - core)[::-1]) % (2 * math.pi), 6) for e in ring_ends})
    ring = np.array([core + market_r * np.array([math.cos(a), math.sin(a)]) for a in angles])
    add('street', np.vstack([ring, ring[:1]]), 'market-ring')

    # features: each landmark is joined to the nearest way by a street
    for f in plan.features:
        if f.kind in ('market', 'gate', 'bridge', 'well', 'cross'):
            continue
        p = np.array(f.position, dtype='f8')
        front = np.array([math.sin(f.angle), math.cos(f.angle)])
        entrance = p + front * (max(f.size) * 0.5 + 4.0)
        verts = net.vertices()
        q = _nearest(verts, entrance)
        if q is None or np.linalg.norm(q - entrance) < 8.0:
            continue
        start_cell = grid.nearest_open(entrance)
        goal_cell = grid.nearest_open(q)
        route = grid.route(start_cell, goal_cell) if start_cell is not None and goal_cell is not None else None
        if route is not None:
            add('street', route)

    # infill: seeds on a jittered grid, thinned by the density field, each joined to the nearest way
    spacing = float(np.clip(radius * 0.30, 46.0, 82.0)) / math.sqrt(max(world.density, 0.3))
    n = int(2 * radius / spacing) + 1
    seeds = []
    for iz in range(n):
        for ix in range(n):
            s = stream.child('seed', ix, iz)
            p = centre + np.array([(ix - (n - 1) / 2) * spacing, (iz - (n - 1) / 2) * spacing]) \
                + np.array([s.uniform(-0.38, 0.38), s.uniform(-0.38, 0.38)]) * spacing
            if not points_in_polygon(p[None, :], boundary)[0]:
                continue
            if fields.density(p[None, :])[0] < 0.2 + 0.5 * s.uniform():
                continue
            seeds.append((s.uniform(), p))
    seeds.sort(key=lambda t: t[0])
    endpoints: list[np.ndarray] = []
    for _, p in seeds:
        verts = net.vertices()
        if len(verts) and np.linalg.norm(verts - p, axis=1).min() < spacing * 0.5:
            continue
        q = _nearest(verts, p)
        a = grid.nearest_open(p)
        if q is None or a is None:
            continue
        b = grid.nearest_open(q)
        route = grid.route(a, b, margin=40.0) if b is not None else None
        if route is None or polyline_length(route) > spacing * 2.2:
            continue
        add('street', route)
        endpoints.append(route[0])

    # loops: a dead end joins a street that is near but far away by road
    adjacency = _adjacency(net)
    for k, p in enumerate(endpoints):
        verts = net.vertices()
        d = np.linalg.norm(verts - p, axis=1)
        near = np.flatnonzero((d > spacing * 0.25) & (d < spacing * 1.45))
        if not len(near):
            continue
        dist = _graph_distances(adjacency, tuple(np.round(p, 3)))
        choices = []
        for j in near:
            key = tuple(np.round(verts[j], 3))
            road = dist.get(key, 1e9)
            if road > 2.6 * d[j]:
                choices.append((d[j], j))
        if not choices:
            continue
        choices.sort()
        _, j = choices[min(len(choices) - 1, stream.child('loop', k).integer(0, 1))]
        a, b = grid.nearest_open(p), grid.nearest_open(verts[j])
        route = grid.route(a, b, margin=30.0) if a is not None and b is not None else None
        if route is not None and polyline_length(route) < 1.9 * d[j] + 20.0:
            add('street', route)
            adjacency = _adjacency(net)
    net.bridges = _find_bridges(net, terrain)
    return net


def _find_bridges(net: StreetNetwork, terrain: Terrain) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """The stretches of each way that cross water, extended onto the banks."""
    widths = {'main': 7.4, 'street': 5.0, 'lane': 2.8}
    found: list[tuple[np.ndarray, np.ndarray, float]] = []
    for _i, kind, pts in net.lines:
        dense = resample_polyline(pts, 2.0)
        wet = terrain.water(dense[:, 0], dense[:, 1])
        k = 0
        while k < len(dense):
            if not wet[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(dense) and wet[j + 1]:
                j += 1
            lo, hi = max(0, k - 2), min(len(dense) - 1, j + 2)
            found.append((dense[lo].copy(), dense[hi].copy(), widths.get(kind, 5.0)))
            k = j + 1
    return _merge_bridges(found)


#: Spans meeting at a point within this many degrees of straight on or of the same heading are one span.
BRIDGE_MERGE_DEGREES = 25.0


def _merge_bridges(spans: list[tuple[np.ndarray, np.ndarray, float]]) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """``spans`` with each pair that meets at an end made one.

    Ways that meet in the water give a span each. Two that continue each other make one longer span, and two that leave the
    meeting point the same way make one, the longer, so a junction in a river does not leave overlapping decks.
    """
    spans = list(spans)
    limit = math.cos(math.radians(BRIDGE_MERGE_DEGREES))
    merged = True
    while merged:
        merged = False
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                joined = _joined(spans[i], spans[j], limit)
                if joined is not None:
                    spans[i] = joined
                    del spans[j]
                    merged = True
                    break
            if merged:
                break
    return spans


def _joined(first: tuple[np.ndarray, np.ndarray, float], second: tuple[np.ndarray, np.ndarray, float],
            limit: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    """The one span two spans that meet at an end make, or None where they do not meet or part at an angle."""
    width = max(first[2], second[2])
    ends_first, ends_second = (first[0], first[1]), (second[0], second[1])
    for p in (0, 1):
        for q in (0, 1):
            if float(np.linalg.norm(ends_first[p] - ends_second[q])) > 1.0:
                continue
            away_first, away_second = ends_first[1 - p] - ends_first[p], ends_second[1 - q] - ends_second[q]
            length_first, length_second = float(np.linalg.norm(away_first)), float(np.linalg.norm(away_second))
            if min(length_first, length_second) < 1e-6:
                continue
            cosine = float(np.dot(away_first, away_second)) / (length_first * length_second)
            if cosine < -limit:
                return ends_first[1 - p].copy(), ends_second[1 - q].copy(), width
            if cosine > limit:
                longer = ends_first if length_first >= length_second else ends_second
                return longer[0], longer[1], width
    return None


def _adjacency(net: StreetNetwork) -> dict[tuple[float, float], list[tuple[tuple[float, float], float]]]:
    adj: dict[tuple[float, float], list[tuple[tuple[float, float], float]]] = {}
    for _i, _k, pts in net.lines:
        for a, b in zip(pts[:-1], pts[1:]):
            ka, kb = tuple(np.round(a, 3)), tuple(np.round(b, 3))
            w = float(np.linalg.norm(b - a))
            adj.setdefault(ka, []).append((kb, w))
            adj.setdefault(kb, []).append((ka, w))
    return adj


def _graph_distances(adj: dict, source: tuple[float, float], limit: float = 400.0) -> dict:
    import heapq
    best = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > best.get(u, 1e18) or d > limit:
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < best.get(v, 1e18):
                best[v] = nd
                heapq.heappush(heap, (nd, v))
    return best
