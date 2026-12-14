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

from openglcontext_towns.fields import Fields
from openglcontext_towns.geometry import points_in_polygon, polyline_length, resample_polyline
from openglcontext_towns.noise import fractal_noise
from openglcontext_towns.plan import TownPlan
from openglcontext_towns.rng import Stream
from openglcontext_towns.routing import CostGrid
from openglcontext_towns.terrain import Terrain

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
    #: The ways that reach the town wall where there is no gate and stop short of it: the point on the wall and the way's heading
    #: toward it. Each ends in steps up to the wall walk.
    wall_ends: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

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
    from openglcontext_towns.rivers import river_course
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
    planned = {road.id for road in plan.roads}
    net.lines = regularise(join_ways(net.lines, 5.0), boundary=boundary, wet=terrain.water)
    net.lines = prune_dead_ends(join_ways(net.lines, 5.0), boundary, anchors, terrain.water, planned)
    # a town has one bridge where a river is crossed and no street a block's depth from another: cut what does not, then tidy the ends
    net.lines = join_ways(collapse_parallels(regularise(drop_crowded_bridges(net.lines, terrain.water), boundary=boundary, wet=terrain.water)), 9.0)
    chaotic = _chaotic(net.lines, fields)
    crowding = plan.world.crowding
    relaxed = straighten(net.lines, wet=terrain.water, chaotic=chaotic, crowding=crowding)
    if layout != 'grid':
        # a grid is planned; only an organic town's alleys and poor ground wander
        relaxed = wobble(relaxed, chaotic, plan.world.seed)
    net.lines = prune_dead_ends(join_ways(remove_slivers(square_junctions(relaxed, chaotic), keep=planned, crowding=crowding),
                                          5.0), boundary, anchors, terrain.water, planned)
    net.lines, net.wall_ends = stand_off_wall(net.lines, boundary, net.gates)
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
            best: tuple[float, float, int, int, np.ndarray] | None = None   # rank, distance, way, segment, point
            for j, (_other, _k, theirs) in enumerate(lines):
                if j == i:
                    continue
                for segment, (a, b) in enumerate(zip(theirs[:-1], theirs[1:])):
                    ab = b - a
                    t = float(np.clip(np.dot(here - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
                    nearest = a + ab * t
                    d = float(np.linalg.norm(nearest - here))
                    # the side of a way is a place to join; the end of another way is somewhere two ways stop, so it ranks after any side
                    at_an_end = (segment == 0 and t == 0.0) or (segment == len(theirs) - 2 and t == 1.0)
                    rank = d + (reach if at_an_end else 0.0)
                    if best is None or rank < best[0]:
                        best = (rank, d, j, segment, nearest)
            if best is None or best[1] < 1e-9 or best[1] > reach:
                continue
            _rank, _d, j, segment, nearest = best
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
    from openglcontext_towns.geometry import distance_to_polyline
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


#: Two bridges whose middles are nearer than this, metres, are one too many: the lesser way stops at the bank.
BRIDGE_SPACING = 55.0

_RANK = {'main': 3, 'street': 2, 'lane': 1}


def drop_crowded_bridges(lines: list[tuple[str, str, np.ndarray]], wet: Callable[[np.ndarray, np.ndarray], np.ndarray],
                         spacing: float = BRIDGE_SPACING) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` with the crossings of water that stand within ``spacing`` metres of a more important crossing cut at the banks.

    The more important way keeps its bridge: a main way before a street, a longer span before a shorter, and then the earlier
    way. The other way is cut where it goes into the water and where it comes out, and so is two ways that end at the banks.
    """
    crossings: list[tuple[int, int, int, np.ndarray, tuple[int, float]]] = []
    dense_of: dict[int, np.ndarray] = {}
    for index, (_ident, kind, pts) in enumerate(lines):
        dense = resample_polyline(pts, 2.0)
        dense_of[index] = dense
        flags = wet(dense[:, 0], dense[:, 1])
        k = 0
        while k < len(dense):
            if not flags[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(dense) and flags[j + 1]:
                j += 1
            middle = (dense[k] + dense[j]) / 2.0
            crossings.append((index, k, j, middle, (_RANK.get(kind, 0), -float(np.linalg.norm(dense[j] - dense[k])))))
            k = j + 1
    kept_middles: list[np.ndarray] = []
    dropped: dict[int, list[tuple[int, int]]] = {}
    for index, k, j, middle, _rank in sorted(crossings, key=lambda c: (c[4], -c[0]), reverse=True):
        if any(float(np.linalg.norm(middle - other)) < spacing for other in kept_middles):
            dropped.setdefault(index, []).append((k, j))
        else:
            kept_middles.append(middle)
    out: list[tuple[str, str, np.ndarray]] = []
    for index, (ident, kind, pts) in enumerate(lines):
        if index not in dropped:
            out.append((ident, kind, pts))
            continue
        dense = dense_of[index]
        start = 0
        piece = 0
        for k, j in sorted(dropped[index]):
            end = max(start, k - 1)
            if end - start >= 1:
                out.append(('%s%s' % (ident, 'abcdefgh'[piece % 8]), kind, dense[start:end + 1]))
                piece += 1
            start = min(len(dense) - 1, j + 1)
        if len(dense) - start >= 2:
            out.append(('%s%s' % (ident, 'abcdefgh'[piece % 8]), kind, dense[start:]))
    return out


#: A block thinner or smaller than this, metres and square metres, has no room for plots on both sides of it.
MIN_BLOCK_WIDTH = 12.0
MIN_BLOCK_AREA = 500.0
#: How much less a fully crowded town asks of a block, metres and square metres: packed quarters have blocks that are one house deep.
CROWDED_BLOCK_WIDTH = 4.0
CROWDED_BLOCK_AREA = 250.0


def remove_slivers(lines: list[tuple[str, str, np.ndarray]], *, keep: Collection[str] = (), crowding: float = 0.0) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` without the short streets and lanes that bound a block too thin or too small to build on.

    For each such block the way along its edge that is lowest in rank, and then shortest, is removed whole; the plan's own ways
    (``keep``), main ways, the market ring and the quays stay. It repeats, since removing one way merges two blocks. A town with
    ``crowding`` (0 open, 1 packed) takes thinner and smaller blocks.
    """
    least_width = MIN_BLOCK_WIDTH - CROWDED_BLOCK_WIDTH * crowding
    least_area = MIN_BLOCK_AREA - CROWDED_BLOCK_AREA * crowding
    from openglcontext_towns.geometry import area, distance_to_polyline, oriented_box
    from openglcontext_towns.graph import build_graph
    lines = [(i, k, np.asarray(p, dtype='f8')) for i, k, p in lines]
    for _ in range(8):
        graph = build_graph([(p, k) for _i, k, p in lines])
        worst: tuple[tuple[int, float, str], str] | None = None
        for face in graph.faces():
            polygon = np.asarray(face.polygon)
            if abs(area(polygon)) >= least_area and min(oriented_box(polygon)[2]) >= least_width:
                continue
            along: dict[str, float] = {}
            for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
                middle = (a + b) / 2.0
                best = min(((float(distance_to_polyline(middle[None, :], p)[0]), i) for i, _k, p in lines), default=None)
                if best is not None and best[0] < 0.6:
                    along[best[1]] = along.get(best[1], 0.0) + float(np.linalg.norm(b - a))
            for ident, length in along.items():
                kind = next(k for i, k, _p in lines if i == ident)
                if kind not in ('street', 'lane') or ident in keep or ident.startswith(('quay', 'market-ring')):
                    continue
                candidate = ((_RANK[kind], length, ident), ident)
                if worst is None or candidate[0] < worst[0]:
                    worst = candidate
        if worst is None:
            break
        lines = [entry for entry in lines if entry[0] != worst[1]]
    return lines


#: A way whose two ends are nearer than this share of its length, and than this many metres, is a ring that stops short and is closed.
CLOSE_SHARE = 0.25
CLOSE_GAP = 60.0
#: A way that stops in nothing is carried on along its own heading to another way within this many metres.
EXTEND_REACH = 40.0
#: The least angle, degrees, between a way carried on and the way it meets: a way is not run along another.
EXTEND_ANGLE = 25.0


def _closed(pts: np.ndarray) -> np.ndarray:
    """``pts`` made a closed ring: along the circle they lie on where they are circular to within a few percent, else straight."""
    # the circle through the points, by least squares: x^2 + z^2 = 2 a x + 2 b z + c
    design = np.column_stack([2.0 * pts[:, 0], 2.0 * pts[:, 1], np.ones(len(pts))])
    (cx, cz, c), *_ = np.linalg.lstsq(design, (pts ** 2).sum(axis=1), rcond=None)
    radius = math.sqrt(max(c + cx * cx + cz * cz, 0.0))
    centre = np.array([cx, cz])
    if radius < 1.0 or float(np.abs(np.linalg.norm(pts - centre, axis=1) - radius).max()) > 0.06 * radius:
        return np.vstack([pts, pts[:1]])
    first, last = (math.atan2(*(pts[k] - centre)[::-1]) for k in (0, -1))
    turn = (math.atan2(*(pts[1] - centre)[::-1]) - first + math.pi) % (2 * math.pi) - math.pi      # the way the ring is walked
    sign = 1.0 if turn >= 0.0 else -1.0
    sweep = (sign * (first - last)) % (2 * math.pi)
    count = max(1, int(math.ceil(sweep * radius / VERTEX_SPACING)))
    fill = [centre + radius * np.array([math.cos(last + sign * sweep * k / count), math.sin(last + sign * sweep * k / count)])
            for k in range(1, count)]
    snapped = centre + (pts - centre) / np.maximum(np.linalg.norm(pts - centre, axis=1, keepdims=True), 1e-9) * radius
    ring = np.vstack([snapped, *fill, snapped[:1]]) if fill else np.vstack([snapped, snapped[:1]])
    return ring


def regularise(lines: list[tuple[str, str, np.ndarray]], *, boundary: np.ndarray,
               wet: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` as a town's roads would have been laid, not as a router left them.

    A ring that stops a little short of its own start is closed. A way that ends in nothing, with another way ahead of it
    within :data:`EXTEND_REACH` metres, is carried to that way, as long as the stretch is dry and does not run along it. Ends at
    the wall and ends at another way are left. Roads are laid out before the blocks between them are cut, so a gap left here is a
    block that cannot close.
    """
    from openglcontext_towns.geometry import distance_to_polyline, segment_intersection
    wall = np.vstack([boundary, boundary[:1]])
    lines = [(i, k, np.array(p, dtype='f8')) for i, k, p in lines]

    def dry_between(a: np.ndarray, b: np.ndarray) -> bool:
        steps = max(2, int(float(np.linalg.norm(b - a)) / 2.0) + 1)
        along = a + (b - a) * np.linspace(0.0, 1.0, steps)[:, None]
        return not bool(np.any(wet(along[:, 0], along[:, 1])))

    for index, (ident, kind, pts) in enumerate(lines):
        if len(pts) < 3:
            continue
        gap = float(np.linalg.norm(pts[0] - pts[-1]))
        if 0.5 < gap < min(CLOSE_GAP, CLOSE_SHARE * polyline_length(pts)) and dry_between(pts[-1], pts[0]):
            lines[index] = (ident, kind, _closed(pts))
    for index, (ident, kind, pts) in enumerate(lines):
        for end in (-1, 0):
            pts = lines[index][2]
            if len(pts) < 2:
                continue
            walked = pts if end == -1 else pts[::-1]
            tip = walked[-1]
            others = [p for j, (_i, _k, p) in enumerate(lines) if j != index]
            near_another = any(float(distance_to_polyline(tip[None, :], p)[0]) < 0.5 for p in others)
            if near_another or float(distance_to_polyline(tip[None, :], wall)[0]) < END_REACH or float(np.linalg.norm(walked[0] - tip)) < 1e-6:
                continue
            back = next((walked[k] for k in range(len(walked) - 2, -1, -1) if float(np.linalg.norm(walked[k] - tip)) >= 6.0), walked[0])
            heading = (tip - back) / max(float(np.linalg.norm(tip - back)), 1e-9)
            far = tip + heading * EXTEND_REACH
            best: tuple[float, np.ndarray] | None = None
            for p in others:
                for c, d in zip(p[:-1], p[1:]):
                    hit = segment_intersection(tip, far, c, d)
                    if hit is None or hit[0] < 1e-3:
                        continue
                    way = (d - c) / max(float(np.linalg.norm(d - c)), 1e-9)
                    if abs(float(np.dot(way, heading))) > math.cos(math.radians(EXTEND_ANGLE)):
                        continue
                    if best is None or hit[0] < best[0]:
                        best = (hit[0], tip + (far - tip) * hit[0])
            if best is None or not dry_between(tip, best[1]):
                continue
            carried = np.vstack([walked, best[1]])
            lines[index] = (ident, kind, carried if end == -1 else carried[::-1])
    return lines


#: A way that meets another at less than this many degrees from along it is bent in its last stretch to arrive square, by the
#: kind of the way bent: a main way is made nearly square, a lane is left to meet as it will.
SQUARE_BELOW_BY_KIND = {'main': 88.0, 'street': 80.0, 'lane': 65.0}
#: The stretch of a way, metres, that is bent to meet another squarely; a way shorter than twice this is left as it is.
SQUARE_TAIL = 22.0


def square_junctions(lines: list[tuple[str, str, np.ndarray]], chaotic: Collection[str] = ()) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` with each way that runs into the side of another at a sharp angle bent so that it arrives at a right angle.

    Roads are laid to meet squarely where they can, and the bend is further along the road, not at the junction: the last
    :data:`SQUARE_TAIL` metres are a smooth curve from the way's own heading to the right angle, ending where the way ended. How
    sharp an angle is bent depends on the kind of the way (:data:`SQUARE_BELOW_BY_KIND`); ways named in ``chaotic`` are not.
    """
    lines = [(i, k, np.array(p, dtype='f8')) for i, k, p in lines]
    for index, (ident, kind, pts) in enumerate(lines):
        for end in (-1, 0):
            pts = lines[index][2]
            walked = pts if end == -1 else pts[::-1]
            if len(walked) < 3 or ident in chaotic:
                continue
            tip = walked[-1]
            target = None
            for j, (_other, _k, theirs) in enumerate(lines):
                if j == index:
                    continue
                for segment, (a, b) in enumerate(zip(theirs[:-1], theirs[1:])):
                    ab = b - a
                    t = float(np.clip(np.dot(tip - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
                    at_an_end = (segment == 0 and t == 0.0) or (segment == len(theirs) - 2 and t == 1.0)
                    if float(np.linalg.norm(a + ab * t - tip)) < 1e-6 and not at_an_end:
                        target = ab / float(np.linalg.norm(ab))
                        break
                if target is not None:
                    break
            if target is None:
                continue
            steps = np.linalg.norm(np.diff(walked, axis=0), axis=1)
            along = np.concatenate([[0.0], np.cumsum(steps[::-1])])            # arc length back from the tip
            if along[-1] < 2.0 * SQUARE_TAIL:
                continue
            back = walked[-1 - int(np.searchsorted(along, 6.0))]
            arrive = (tip - back) / max(float(np.linalg.norm(tip - back)), 1e-9)
            if math.degrees(math.acos(min(1.0, abs(float(np.dot(arrive, target)))))) >= SQUARE_BELOW_BY_KIND.get(kind, 80.0):
                continue
            k0 = len(walked) - 1 - int(np.searchsorted(along, SQUARE_TAIL))
            start = walked[k0]
            heading = walked[k0 + 1] - walked[k0]
            heading = heading / max(float(np.linalg.norm(heading)), 1e-9)
            normal = np.array([-target[1], target[0]])
            if float(np.dot(normal, start - tip)) < 0.0:
                normal = -normal
            reach = float(np.linalg.norm(start - tip))
            p1, p2 = start + heading * 0.4 * reach, tip + normal * 0.4 * reach
            count = max(3, int(math.ceil(reach / 4.0)))
            u = np.linspace(0.0, 1.0, count + 1)[1:, None]
            curve = (1 - u) ** 3 * start + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * tip
            bent = np.vstack([walked[:k0 + 1], curve])
            lines[index] = (ident, kind, bent if end == -1 else bent[::-1])
    return lines


#: Two ways that run side by side nearer than this, metres, for at least :data:`COLLAPSE_RUN` metres are one way.
COLLAPSE_DISTANCE = 8.0
COLLAPSE_RUN = 12.0
#: How far, degrees, a way's heading may be from that of the way beside it to count as running beside it, not crossing it.
COLLAPSE_ANGLE = 40.0


def collapse_parallels(lines: list[tuple[str, str, np.ndarray]]) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` with every stretch of a way that runs close beside a more important way taken out of it.

    A way is more important for its kind, and then its length. Roads are not laid a few metres apart; two that are were a router
    finding the same ground twice. Quays, the market ring and the plan's ways are never cut, and two ways that cross are not beside
    one another where they pass. What is left of a way on either side of the stretch is kept when it is at least
    :data:`COLLAPSE_RUN` metres long; the joining of its ends to the way beside it is :func:`join_ways`'s.
    """
    from openglcontext_towns.geometry import distance_to_polyline
    keyed = [((_RANK.get(kind, 0), polyline_length(pts), -index), index) for index, (_i, kind, pts) in enumerate(lines)]
    out: list[tuple[str, str, np.ndarray]] = []
    for ident, kind, pts in lines:
        index = next(k for k, (i, _kk, _p) in enumerate(lines) if i == ident)
        mine = next(key for key, k in keyed if k == index)
        if ident.startswith(('quay', 'market-ring')):
            out.append((ident, kind, pts))
            continue
        dense = resample_polyline(np.asarray(pts, dtype='f8'), 3.0)
        better = [lines[k][2] for key, k in keyed if key > mine]
        near = np.zeros(len(dense), dtype=bool)
        for other in better:
            near |= distance_to_polyline(dense, np.asarray(other, dtype='f8')) < COLLAPSE_DISTANCE
        cut = np.zeros(len(dense), dtype=bool)
        k = 0
        while k < len(dense):
            if not near[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(dense) and near[j + 1]:
                j += 1
            run = float(np.linalg.norm(dense[j] - dense[k]))
            if run >= COLLAPSE_RUN:
                heading = (dense[j] - dense[k]) / run
                middle = dense[(k + j) // 2]
                aligned = False
                for other in better:
                    other = np.asarray(other, dtype='f8')
                    if float(distance_to_polyline(middle[None, :], other)[0]) >= COLLAPSE_DISTANCE:
                        continue
                    nearest = int(np.argmin(np.linalg.norm((other[:-1] + other[1:]) / 2.0 - middle, axis=1)))
                    way = other[nearest + 1] - other[nearest]
                    way = way / max(float(np.linalg.norm(way)), 1e-9)
                    aligned |= abs(float(np.dot(way, heading))) > math.cos(math.radians(COLLAPSE_ANGLE))
                if aligned:
                    cut[k:j + 1] = True
            k = j + 1
        if not cut.any():
            out.append((ident, kind, pts))
            continue
        pieces: list[np.ndarray] = []
        start = None
        for k in range(len(dense) + 1):
            kept = k < len(dense) and not cut[k]
            if kept and start is None:
                start = k
            if not kept and start is not None:
                piece = dense[start:k]
                if len(piece) >= 2 and polyline_length(piece) >= COLLAPSE_RUN:
                    pieces.append(piece)
                start = None
        for number, piece in enumerate(pieces):
            out.append((ident if len(pieces) == 1 else '%s%s' % (ident, 'abcdefgh'[number % 8]), kind, piece))
    return out


#: How far a way may stray from the straight line between two vertices, metres, before it keeps the vertex between them, by kind:
#: a main way is laid nearly straight, a lane follows the ground.
STRAIGHTEN_BY_KIND = {'main': 8.0, 'street': 4.0, 'lane': 1.5}


def straighten(lines: list[tuple[str, str, np.ndarray]], tolerance: float | None = None,
               wet: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
               chaotic: Collection[str] = (), crowding: float = 0.0) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` with each way's wandering taken out: vertices that lie within ``tolerance`` metres (:data:`STRAIGHTEN_BY_KIND`
    where it is not given) of the line between the ones either side are dropped. Ways named in ``chaotic`` (alleys, and the ways of a
    thieves' quarter or a poor one) keep every bend. The ends and the vertices where another way meets one stay, and rings (the market's, and any way that
    closes on itself) are as they were, and so are the quays, which follow the bank. A way that straightening would take into
    water, where ``wet`` says, is left as it was. On ground with ``crowding`` (0 open, 1 packed) the tolerance is lessened by up to 60%,
    so the ways of a packed town keep more of their bends.
    """
    from openglcontext_towns.geometry import distance_to_polyline, simplify_polyline
    out: list[tuple[str, str, np.ndarray]] = []
    for index, (ident, kind, pts) in enumerate(lines):
        pts = np.asarray(pts, dtype='f8')
        if len(pts) < 3 or ident in chaotic or ident.startswith(('market-ring', 'quay')) or float(np.linalg.norm(pts[0] - pts[-1])) < 1e-6:
            out.append((ident, kind, pts))
            continue
        others = [np.asarray(p, dtype='f8') for j, (_i, _k, p) in enumerate(lines) if j != index]
        pinned = {0, len(pts) - 1}
        for v in range(1, len(pts) - 1):
            if any(float(distance_to_polyline(pts[v][None, :], other)[0]) < 0.05 for other in others):
                pinned.add(v)
        marks = sorted(pinned)
        kept = [pts[0]]
        for a, b in zip(marks[:-1], marks[1:]):
            simple = simplify_polyline(pts[a:b + 1], (tolerance if tolerance is not None else STRAIGHTEN_BY_KIND.get(kind, 4.0)) * (1.0 - 0.6 * crowding))
            kept.extend(simple[1:])
        straight = np.array(kept)
        if wet is not None:
            def soaked(line: np.ndarray) -> int:
                sampled = resample_polyline(line, 2.0)
                return int(np.sum(wet(sampled[:, 0], sampled[:, 1])))
            if soaked(straight) > soaked(pts):
                straight = pts
        out.append((ident, kind, straight))
    return out


#: How far a vertex of a chaotic way is moved off its line, metres at most.
WOBBLE = 1.6


def wobble(lines: list[tuple[str, str, np.ndarray]], chaotic: Collection[str], seed: int, amount: float = WOBBLE) -> list[tuple[str, str, np.ndarray]]:
    """``lines`` with the vertices of the ways named in ``chaotic`` moved sideways by up to ``amount`` metres, so alleys and the ways of a
    thieves' quarter or a poor one bend as they do in old towns. The ends, the vertices where another way meets one, rings and quays stay,
    and the same seed moves the same vertices the same way.
    """
    from openglcontext_towns.geometry import distance_to_polyline
    out: list[tuple[str, str, np.ndarray]] = []
    for index, (ident, kind, pts) in enumerate(lines):
        pts = np.asarray(pts, dtype='f8')
        if ident not in chaotic or len(pts) < 3 or ident.startswith(('market-ring', 'quay')) or float(np.linalg.norm(pts[0] - pts[-1])) < 1e-6:
            out.append((ident, kind, pts))
            continue
        others = [np.asarray(p, dtype='f8') for j, (_i, _k, p) in enumerate(lines) if j != index]
        moved = pts.copy()
        stream = Stream(seed, 'wobble', ident)
        for v in range(1, len(pts) - 1):
            if any(float(distance_to_polyline(pts[v][None, :], other)[0]) < 0.05 for other in others):
                continue
            tangent = pts[v + 1] - pts[v - 1]
            length = float(np.linalg.norm(tangent))
            if length < 1e-9:
                continue
            normal = np.array([-tangent[1], tangent[0]]) / length
            moved[v] = pts[v] + normal * stream.child('v', v).uniform(-amount, amount)
        out.append((ident, kind, moved))
    return out


#: How far short of the wall a way that reaches it without a gate stops, metres.
WALL_STANDOFF = 6.0


def stand_off_wall(lines: list[tuple[str, str, np.ndarray]], boundary: np.ndarray, gates: Sequence[np.ndarray],
                   standoff: float = WALL_STANDOFF) -> tuple[list[tuple[str, str, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """``lines`` with each way that reaches the wall away from a gate cut back ``standoff`` metres, and where each one met it.

    A road does not run into a wall: at a gate it goes through, and elsewhere it stops at something, here the foot of steps up to
    the wall walk. The second value is, for each way cut back, the point on the wall it reached and its heading toward it.
    """
    from openglcontext_towns.geometry import distance_to_polyline
    wall = np.vstack([boundary, boundary[:1]])
    out: list[tuple[str, str, np.ndarray]] = []
    ends: list[tuple[np.ndarray, np.ndarray]] = []
    for ident, kind, pts in lines:
        pts = np.asarray(pts, dtype='f8')
        for end in (-1, 0):
            walked = pts if end == -1 else pts[::-1]
            tip = walked[-1]
            if len(walked) < 2 or float(distance_to_polyline(tip[None, :], wall)[0]) > 2.0:
                continue
            if any(float(np.linalg.norm(tip - g)) < 6.0 for g in gates):
                continue
            steps = np.linalg.norm(np.diff(walked, axis=0), axis=1)
            along = np.concatenate([[0.0], np.cumsum(steps[::-1])])
            if along[-1] < standoff + 6.0:
                continue
            at = int(np.searchsorted(along, standoff))
            before = walked[-1 - at]
            after = walked[-at] if at > 0 else tip
            share = (standoff - along[at - 1]) / max(along[at] - along[at - 1], 1e-9) if at > 0 else 0.0
            new_tip = after + (before - after) * share
            cut = np.vstack([walked[:len(walked) - at], new_tip]) if at > 0 else walked
            heading = (tip - new_tip) / max(float(np.linalg.norm(tip - new_tip)), 1e-9)
            ends.append((tip.copy(), heading))
            pts = cut if end == -1 else cut[::-1]
        out.append((ident, kind, pts))
    return out, ends


#: A way through ground this poor, 0 to 1, or through a thieves' quarter, is laid as it fell, not relaxed.
CHAOTIC_WEALTH = 0.2


def _chaotic(lines: list[tuple[str, str, np.ndarray]], fields: Fields) -> set[str]:
    """The ids of the ways that run through a thieves' quarter or poor ground, from the field at each way's middle."""
    ids: set[str] = set()
    for ident, _kind, pts in lines:
        middle = np.asarray(pts, dtype='f8')[len(pts) // 2][None, :]
        if fields.zone_kind_at(middle)[0] == 'thieves' or float(fields.wealth(middle)[0]) < CHAOTIC_WEALTH:
            ids.add(ident)
    return ids
