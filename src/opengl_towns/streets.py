"""The street skeleton: a radial town or a planned grid, with landmarks joined to the network.

A radial town has routes from its gates to the market and rings of streets across them; a grid town has straight streets
round the market. Radial routes are laid over a cost grid of slope and water, so on a hillside they follow the contour
and round a pond. Every choice comes from the hash random source at a structural address.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field

import numpy as np

from opengl_towns.fields import Fields
from opengl_towns.geometry import points_in_polygon, polyline_length, resample_polyline
from opengl_towns.noise import fractal_noise
from opengl_towns.plan import TownPlan
from opengl_towns.rng import Stream
from opengl_towns.routing import CostGrid
from opengl_towns.terrain import Terrain

__all__ = ['LAYOUT_BY_STYLE', 'StreetNetwork', 'generate_streets', 'join_ways', 'prune_dead_ends']

#: The street layout of each style: ``radial`` is routes from the gates to the market with rings crossing them, ``grid`` a planned grid.
LAYOUT_BY_STYLE = {'italian': 'grid'}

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


#: How far from the water's edge the street along a river runs, metres: the embankment, and half the street.
QUAY_SETBACK = 4.0


def _quays(add: Callable[..., None], terrain: Terrain, boundary: np.ndarray) -> None:
    """A street along each bank of a river where it runs through the town, for the streets that reach the water to end on.

    A way that ran into the water would stop at a wall and a drop; these carry the traffic along the bank to a bridge.
    """
    from opengl_towns.rivers import river_course
    low, high = boundary.min(axis=0), boundary.max(axis=0)
    course = river_course(terrain, (float(low[0]), float(low[1]), float(high[0]), float(high[1])), step=8.0, reach=0.0)
    if course is None:
        return
    points, widths = course
    centre = points[:, [0, 2]]
    direction = np.gradient(centre, axis=0)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    for side in (-1.0, 1.0):
        line = centre + normal * side * (widths / 2.0 + QUAY_SETBACK)[:, None]
        usable = points_in_polygon(line, boundary) & ~terrain.water(line[:, 0], line[:, 1]) & (widths > 1.0)
        edge = np.diff(np.concatenate([[False], usable, [False]]).astype(int))
        for n, (a, b) in enumerate(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1))):
            if b - a >= 4:
                add('street', line[a:b], 'quay%d%s' % (n, 'l' if side < 0 else 'r'))


def _angle_of(points: np.ndarray, core: np.ndarray) -> float:
    """The direction, radians from 0 to 2 pi, from ``core`` to the far end of a way that runs out from it."""
    end = points[0] if np.linalg.norm(points[0] - core) > np.linalg.norm(points[-1] - core) else points[-1]
    return math.atan2(end[1] - core[1], end[0] - core[0]) % (2 * math.pi)


def _at_radius(points: np.ndarray, core: np.ndarray, radius: float) -> np.ndarray | None:
    """Where a way first comes ``radius`` metres from ``core``, on the way itself, or None where it never does."""
    d = np.linalg.norm(points - core, axis=1)
    for k in range(len(points) - 1):
        if (d[k] - radius) * (d[k + 1] - radius) <= 0.0 and d[k] != d[k + 1]:
            t = (radius - d[k]) / (d[k + 1] - d[k])
            return np.asarray(points[k] + (points[k + 1] - points[k]) * t)
    return None


#: The ground between one ring street and the next, metres at 230 m radius; a denser town has them closer.
RING_GAP = 0.19
#: The arc of a ring between two radials that has a street of its own where it is longer, metres.
RADIAL_SPACING = 80.0


def _radial_streets(net: StreetNetwork, grid: CostGrid, add: Callable[..., None], core: np.ndarray, boundary: np.ndarray,
                    radius: float, market_r: float, density: float) -> None:
    """Rings of streets crossing the routes from the gates, and routes from the first ring to the wall between them.

    The routes from the gates are the town's radials: where two are far apart another runs between them. A ring street
    joins each pair of neighbouring radials at a fixed distance from the market, following the ground where it must, and is
    left out where the ground would send it a long way round.
    """
    gap = float(np.clip(radius * RING_GAP, 34.0, 52.0)) / math.sqrt(max(density, 0.3))
    radii = [market_r + gap * k for k in range(1, 24) if market_r + gap * k < radius * 0.9]
    radials = [(_angle_of(pts, core), pts) for _i, kind, pts in net.lines if kind == 'main' and len(pts) >= 2]
    if not radii or not radials:
        return
    radials.sort(key=lambda item: item[0])
    for (a0, _), (a1, _) in zip(radials, radials[1:] + radials[:1]):
        span = (a1 - a0) % (2 * math.pi) or 2 * math.pi
        for j in range(1, int(span * radii[-1] * 0.7 // RADIAL_SPACING) + 1):
            angle = a0 + span * j / (int(span * radii[-1] * 0.7 // RADIAL_SPACING) + 1)
            direction = np.array([math.cos(angle), math.sin(angle)])
            out = max((r for r in np.arange(radii[0], radius * 1.2, 4.0) if points_in_polygon((core + direction * r)[None, :], boundary)[0]),
                      default=None)
            start = core + direction * radii[0]
            first, last = grid.nearest_open(start), grid.nearest_open(core + direction * float(out)) if out is not None else None
            route = grid.route(first, last, margin=40.0) if first is not None and last is not None else None
            if route is None:
                continue
            route[0] = start
            add('street', route)
            radials.append((angle, net.lines[-1][2]))
    radials.sort(key=lambda item: item[0])
    for r in radii:
        reached = [(angle, point) for angle, pts in radials if (point := _at_radius(pts, core, r)) is not None]
        for (a0, p0), (a1, p1) in zip(reached, reached[1:] + reached[:1]):
            arc = r * ((a1 - a0) % (2 * math.pi))
            if len(reached) < 3 or arc < 12.0:
                continue
            open_a, open_b = grid.nearest_open(p0), grid.nearest_open(p1)
            route = grid.route(open_a, open_b, margin=30.0) if open_a is not None and open_b is not None else None
            if route is None or polyline_length(route) > 1.45 * arc + 10.0:
                continue
            route[0], route[-1] = p0, p1
            add('street', route)


def _grid_streets(net: StreetNetwork, add: Callable[..., None], terrain: Terrain, plan: TownPlan, core: np.ndarray, boundary: np.ndarray,
                  radius: float, density: float, stream: Stream) -> None:
    """A planned grid of straight streets turned a little from the axes, with the market in the middle of one block.

    The four streets round the market are main streets, and the gates are at the ends of the two on one side of each axis.
    Streets stop at a landmark's ground, and every second one stops at water, so a river is crossed by some and not all.
    """
    markets = plan.of_kind('market')
    size = markets[0].size if markets else (24.0, 24.0)
    spacing = max(max(size) + 16.0, float(np.clip(radius * 0.2, 38.0, 50.0)) / math.sqrt(max(density, 0.3)))
    tilt = stream.child('grid').uniform(-0.35, 0.35)
    held: list[np.ndarray] = []
    for f in plan.features:
        if f.kind in ('market', 'well', 'cross', 'gate', 'bridge'):
            continue
        half = np.array(f.size) / 2 + 3.0
        c, s = math.cos(f.angle), math.sin(f.angle)
        corners = np.array([[-half[0], -half[1]], [half[0], -half[1]], [half[0], half[1]], [-half[0], half[1]]])
        held.append(corners @ np.array([[c, s], [-s, c]]) + np.array(f.position))
    reach = radius * 1.3
    ts = np.arange(-reach, reach + 1e-6, 1.0)
    count = int(reach / spacing) + 1
    for axis in (0, 1):
        direction = np.array([math.cos(tilt + axis * math.pi / 2), math.sin(tilt + axis * math.pi / 2)])
        across = np.array([-direction[1], direction[0]])
        for k in range(-count, count):
            offset = (k + 0.5) * spacing
            if abs(offset) > radius * 1.15:
                continue
            points = core + across * offset + ts[:, None] * direction
            usable = points_in_polygon(points, boundary)
            for polygon in held:
                usable &= ~points_in_polygon(points, polygon)
            if k % 2 and k not in (-1, 0):
                usable &= ~terrain.water(points[:, 0], points[:, 1])
            edge = np.diff(np.concatenate([[False], usable, [False]]).astype(int))
            runs = list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))
            for a, b in runs:
                if b - a < 12:
                    continue
                line = points[a:b].copy()
                # a street that runs out of the wall is let a metre through it, so that it crosses the wall
                if a > 0 and not points_in_polygon(points[a - 1:a], boundary)[0]:
                    line = np.vstack([points[a - 1], line])
                if b < len(points) and not points_in_polygon(points[b:b + 1], boundary)[0]:
                    line = np.vstack([line, points[b]])
                add('main' if k in (-1, 0) else 'street', line)
                if k == 0 and (b - a) == max(y - x for x, y in runs):
                    net.gates.extend([line[0].copy(), line[-1].copy()])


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

    layout = world.layout or LAYOUT_BY_STYLE.get(world.style, 'radial')
    if layout == 'grid':
        _grid_streets(net, add, terrain, plan, core, boundary, radius, world.density, stream)
    else:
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

    if layout != 'grid':
        _radial_streets(net, grid, add, core, boundary, radius, market_r, world.density)
    _quays(add, terrain, boundary)
    anchors = [*net.gates, core]
    for f in plan.features:
        if f.kind in ('market', 'well', 'cross', 'gate', 'bridge'):
            continue
        p = np.array(f.position, dtype='f8')
        anchors.extend([p, p + np.array([math.sin(f.angle), math.cos(f.angle)]) * (max(f.size) * 0.5 + 4.0)])
    net.lines = prune_dead_ends(join_ways(net.lines, 5.0), boundary, anchors, terrain.water, {road.id for road in plan.roads})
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


#: A way's end this close to another way, metres, is taken up to it.
JOIN_REACH = 4.0


def join_ways(lines: list[tuple[str, str, np.ndarray]], reach: float = JOIN_REACH) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` with each end that stops within ``reach`` metres of another way moved onto it, and a vertex put in that way to meet it.

    Routes end on the cells of a grid, so a way meant to run into another stops a little way short and the two would never
    form a junction: the gap shows as a seam in the paving and the dead end bounds no block.
    """
    lines = [(ident, kind, np.array(points, dtype='f8')) for ident, kind, points in lines]
    for i, (_ident, _kind, points) in enumerate(lines):
        for end in (0, -1):
            here = points[end]
            best: tuple[float, int, int, np.ndarray] | None = None
            for j, (_other, _k, theirs) in enumerate(lines):
                if j == i:
                    continue
                for segment, (a, b) in enumerate(zip(theirs[:-1], theirs[1:])):
                    ab = b - a
                    t = float(np.clip(np.dot(here - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
                    nearest = a + ab * t
                    d = float(np.linalg.norm(nearest - here))
                    if best is None or d < best[0]:
                        best = (d, j, segment, nearest)
            if best is None or best[0] < 1e-9 or best[0] > reach:
                continue
            _d, j, segment, nearest = best
            points[end] = nearest
            theirs = lines[j][2]
            if not (np.allclose(theirs[segment], nearest) or np.allclose(theirs[segment + 1], nearest)):
                lines[j] = (lines[j][0], lines[j][1], np.insert(theirs, segment + 1, nearest, axis=0))
    return lines


#: How near the wall, or an anchor, the end of a way is to count as ending somewhere, metres.
END_REACH = 8.0


def _crossing(a: np.ndarray, b: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray | None:
    """Where the segment a-b first crosses any of the segments ``starts``-``ends`` from a, or None."""
    r = b - a
    s = ends - starts
    denom = r[0] * s[:, 1] - r[1] * s[:, 0]
    ok = np.abs(denom) > 1e-9
    d = starts - a
    t = np.where(ok, (d[:, 0] * s[:, 1] - d[:, 1] * s[:, 0]) / np.where(ok, denom, 1.0), -1.0)
    u = np.where(ok, (d[:, 0] * r[1] - d[:, 1] * r[0]) / np.where(ok, denom, 1.0), -1.0)
    hit = ok & (t > 1e-6) & (t <= 1.0 + 1e-9) & (u >= -1e-9) & (u <= 1.0 + 1e-9)
    if not bool(hit.any()):
        return None
    return np.asarray(a + r * float(t[hit].min()))


def prune_dead_ends(lines: list[tuple[str, str, np.ndarray]], boundary: np.ndarray, anchors: Sequence[np.ndarray] = (),
                    wet: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
                    keep: Collection[str] = ()) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` without the stretches of way that lead nowhere.

    An end is somewhere where it touches another way, comes within :data:`END_REACH` of the wall, or comes within it of an
    anchor (a gate, a landmark's entrance). Any other end is cut back to the last place the way meets another, and a way that
    meets none is dropped; so is an end that stands in water, where ``wet`` says. A way named in ``keep`` (one the plan draws) is
    left as it is. Cutting one way back can leave another's end in nothing, so it repeats until nothing changes.
    """
    from opengl_towns.geometry import distance_to_polyline
    wall = np.vstack([boundary, boundary[:1]])
    lines = [(i, k, np.array(p, dtype='f8')) for i, k, p in lines]
    for _ in range(8):
        changed = False
        kept: list[tuple[str, str, np.ndarray]] = []
        for index, (ident, kind, pts) in enumerate(lines):
            if ident in keep:
                kept.append((ident, kind, pts))
                continue
            others = [p for j, (_i, _k, p) in enumerate(lines) if j != index]
            starts = np.concatenate([p[:-1] for p in others]) if others else np.zeros((0, 2))
            ends = np.concatenate([p[1:] for p in others]) if others else np.zeros((0, 2))
            for end in (-1, 0):
                if len(pts) < 2:
                    break
                tip = pts[end][None, :]
                somewhere = float(distance_to_polyline(tip, wall)[0]) < END_REACH or any(
                    float(np.linalg.norm(tip[0] - a)) < END_REACH for a in anchors)
                if not somewhere and len(starts):
                    somewhere = min(float(distance_to_polyline(tip, p)[0]) for p in others) < 0.05
                if somewhere and not (wet is not None and bool(wet(tip[:, 0], tip[:, 1])[0])):
                    continue
                walked = pts if end == -1 else pts[::-1]
                cut = None
                for k in range(len(walked) - 2, -1, -1):
                    hit = _crossing(walked[k], walked[k + 1], starts, ends) if len(starts) else None
                    if hit is not None:
                        cut = np.vstack([walked[:k + 1], hit])
                        break
                changed = True
                pts = np.zeros((0, 2)) if cut is None else (cut if end == -1 else cut[::-1])
            if len(pts) >= 2:
                kept.append((ident, kind, pts))
        lines = kept
        if not changed:
            break
    return lines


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
