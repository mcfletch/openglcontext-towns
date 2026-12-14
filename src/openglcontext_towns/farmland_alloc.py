"""Field parcels: irregular fields in a ring of land round a village, each with a crop, a row direction and a boundary.

The ring is divided by a Voronoi diagram of seeds thrown with a spacing that grows from the village outward, so fields are
small and long near the houses and large and squarer farther out. Each cell is then carved convex against the ground the
fields may not take (cliffs, water, the village, road corridors), long cells near the village are cut into strips, and the
crops follow a three-field rotation by sector with pasture and meadow beyond the arable and on slopes.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.geometry import area, distance_to_polyline, points_in_polygon, polygon_bounds
from openglcontext_towns.noise import fractal_noise
from openglcontext_towns.rng import Stream, hash_u64, unit_array

__all__ = ['Parcel', 'allocate_parcels', 'parcel_neighbours', 'fall_line', 'MIN_AREA', 'ROAD_CLEARANCE', 'BOUNDARIES', 'CONTOUR_SLOPE']

Array = np.ndarray
Predicate = Callable[[Array, Array], Array]

#: The smallest parcel kept, square metres.
MIN_AREA = 3000.0
#: The largest parcel made, square metres; a bigger cell is halved.
MAX_AREA = 52000.0
#: How far a field stays from the middle of a road, metres.
ROAD_CLEARANCE = 7.0
#: Spacing of the ground samples fields are checked against, metres.
STEP = 4.0
#: A gap in the parcels gets a seed of its own when it is this fraction of the local seed spacing from every seed.
GAP_FILL = 0.55
BOUNDARIES = ('hedge', 'wall', 'fence', 'open')
#: From this slope (rise over run, 3 degrees) a parcel's rows follow the contours; on gentler ground they follow its longest side.
CONTOUR_SLOPE = 0.05
#: The style of each edge of a parcel, drawn by the parcel's own style: the weights of ``BOUNDARIES`` in order.
EDGE_STYLES: dict[str, tuple[float, float, float, float]] = {
    'wall': (0.12, 0.74, 0.04, 0.10),
    'hedge': (0.52, 0.14, 0.10, 0.24),
    'fence': (0.18, 0.04, 0.64, 0.14),
    'open': (0.0, 0.0, 0.0, 1.0),
}
CEREALS = ('wheat', 'barley', 'oats')
#: The crops each year of the three-field rotation sows, with weights: winter corn, spring corn and pulse, and the resting field.
ROTATION: tuple[tuple[tuple[str, float], ...], ...] = (
    (('wheat', 0.5), ('barley', 0.25), ('oats', 0.1), ('stubble', 0.15)),
    (('beans', 0.3), ('flax', 0.25), ('oats', 0.25), ('barley', 0.2)),
    (('fallow', 0.5), ('ploughed', 0.4), ('stubble', 0.1)),
)


@dataclass(frozen=True)
class _Site:
    """Where a polygon lies: its centroid, how far across the ring it is (0 to 1), the slope of its ground and its mean height."""

    centre: Array
    t: float
    slope: float
    height: float


@dataclass(frozen=True, eq=False)
class Parcel:
    """One field: a convex counter-clockwise polygon in metres, its crop, the direction its rows run and what bounds it.

    ``angle`` is the direction of the rows in radians from +x toward +z. ``boundary`` is ``'hedge'``, ``'wall'``, ``'fence'``
    or ``'open'``, the style most of its edges have; ``edges`` is the style of each edge (polygon[i] to polygon[i + 1]), or None where
    every edge has ``boundary``; ``gate`` is the index of the edge that has a gate or gap, or None.
    """

    id: str
    polygon: Array
    crop: str
    angle: float
    boundary: str
    gate: int | None
    edges: tuple[str, ...] | None = None


# -- ground the fields may take ----------------------------------------------------------------------------------------

class _Raster:
    """A grid of ground samples, True where a field may stand, eroded by a sample so a parcel keeps off the edge of bad ground."""

    def __init__(self, centre: Array, reach: float, step: float, valid: Predicate) -> None:
        self.step = step
        self.n = int(math.ceil(2.0 * reach / step)) + 1
        self.origin = centre - reach
        axis = np.arange(self.n) * step
        gx, gz = np.meshgrid(self.origin[0] + axis, self.origin[1] + axis)
        ok = np.asarray(valid(gx.ravel(), gz.ravel()), dtype=bool).reshape(gx.shape)
        padded = np.pad(ok, 1, constant_values=False)
        eroded = ok.copy()
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                eroded &= padded[1 + dz:1 + dz + self.n, 1 + dx:1 + dx + self.n]
        self.ok = eroded
        self.gx, self.gz = gx, gz

    def at(self, points: Array) -> Array:
        """Whether each point of ``points`` (n, 2) is on ground a field may take."""
        i = np.rint((points[:, 0] - self.origin[0]) / self.step).astype(int)
        j = np.rint((points[:, 1] - self.origin[1]) / self.step).astype(int)
        inside = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        out = np.zeros(len(points), dtype=bool)
        out[inside] = self.ok[j[inside], i[inside]]
        return out


def _halfplane(poly: Array, point: Array, normal: Array) -> Array:
    """The part of the polygon on the side of the line through ``point`` that ``normal`` points away from."""
    d = (poly - point) @ normal
    out: list[Array] = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = d[i], d[(i + 1) % n]
        if da <= 0.0:
            out.append(a)
        if (da < 0.0 < db) or (db < 0.0 < da):
            out.append(a + (b - a) * (da / (da - db)))
    return np.array(out, dtype='f8').reshape(-1, 2)


def _clean(poly: Array, tolerance: float = 0.75) -> Array:
    """The polygon without vertices that lie within ``tolerance`` of the line between their neighbours."""
    pts = [p for k, p in enumerate(poly) if k == 0 or float(np.hypot(*(p - poly[k - 1]))) > 1e-6]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for k in range(len(pts)):
            a, b, c = pts[k - 1], pts[k], pts[(k + 1) % len(pts)]
            ac = c - a
            length = float(np.hypot(*ac))
            offset = abs(float(ac[0] * (b[1] - a[1]) - ac[1] * (b[0] - a[0]))) / max(length, 1e-9)
            if offset < tolerance or float(np.hypot(*(b - a))) < tolerance:
                del pts[k]
                changed = True
                break
    return np.array(pts, dtype='f8').reshape(-1, 2)


def _voronoi_cell(i: int, seeds: Array, box: Array) -> Array:
    p = seeds[i]
    d = np.hypot(seeds[:, 0] - p[0], seeds[:, 1] - p[1])
    poly = box
    for j in np.argsort(d)[1:]:
        radius = float(np.max(np.hypot(poly[:, 0] - p[0], poly[:, 1] - p[1])))
        if d[j] > 2.0 * radius:
            break
        poly = _halfplane(poly, (p + seeds[j]) / 2.0, (seeds[j] - p) / d[j])
        if len(poly) < 3:
            break
    return poly


def _carve(poly: Array, seed: Array, raster: _Raster) -> Array | None:
    """The part of a convex cell that a field may cover, convex and holding ``seed``.

    Each cut is a line across the cell at the first bad ground met on the way out from the seed, square to that way, so
    a circular keep-out leaves a many-sided parcel hugging it and a straight cliff leaves a straight edge.
    """
    x0, z0, x1, z1 = polygon_bounds(poly)
    gx, gz = np.meshgrid(np.arange(x0, x1 + STEP, STEP), np.arange(z0, z1 + STEP, STEP))
    pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
    pts = pts[points_in_polygon(pts, poly)]
    bad = pts[~raster.at(pts)]
    for _ in range(60):
        if len(bad) == 0:
            break
        offset = bad - seed
        dist = np.hypot(offset[:, 0], offset[:, 1])
        k = int(np.argmin(dist))
        direction = offset[k] / max(float(dist[k]), 1e-9)
        lo, hi = 0.0, float(dist[k])
        for _ in range(6):
            mid = (lo + hi) / 2.0
            if raster.at((seed + direction * mid)[None, :])[0]:
                lo = mid
            else:
                hi = mid
        point = seed + direction * lo
        poly = _halfplane(poly, point, direction)
        if len(poly) < 3:
            return None
        bad = bad[(bad - point) @ direction <= 0.0]
    return _clean(poly)


# -- seeds -------------------------------------------------------------------------------------------------------------

def _spacing(t: Array | float, target: tuple[float, float]) -> Array:
    """The distance between seeds at a fraction ``t`` of the way across the ring: the cell's area is about 1.44 times its square."""
    lo, hi = target
    cell = lo * 3.6 + (hi * 2.0 - lo * 3.6) * np.clip(t, 0.0, 1.0) ** 1.8
    return np.sqrt(np.asarray(cell) / 1.44)


def _throw_seeds(centre: Array, inner: float, outer: float, raster: _Raster, target: tuple[float, float], seed: int,
                 count: int = 30000) -> Array:
    """Seeds on good ground by dart throwing, the minimum distance between two growing with distance from the village."""
    key = hash_u64(seed, 'fields', 'seeds')
    u = unit_array(key, np.arange(2 * count, dtype=np.uint64))
    radius = np.sqrt(inner ** 2 + u[:count] * (outer ** 2 - inner ** 2))
    angle = u[count:] * 2.0 * math.pi
    cand = np.stack([centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)], axis=1)
    cand = cand[raster.at(cand)]
    spacing = _spacing((np.hypot(cand[:, 0] - centre[0], cand[:, 1] - centre[1]) - inner) / (outer - inner), target)
    kept = np.zeros((0, 2))
    reach = np.zeros(0)
    for p, d in zip(cand, spacing):
        if len(kept) and float(np.min(np.hypot(kept[:, 0] - p[0], kept[:, 1] - p[1]) - 0.5 * (reach + d))) < 0.0:
            continue
        kept = np.vstack([kept, p])
        reach = np.append(reach, d)
    return kept


# -- splitting ---------------------------------------------------------------------------------------------------------

def _axes(poly: Array) -> tuple[Array, Array, float, float]:
    """The long axis of a polygon, the axis across it and the polygon's extent along each."""
    c = poly - poly.mean(axis=0)
    values, vectors = np.linalg.eigh(c.T @ c)
    u = vectors[:, 1]
    n = vectors[:, 0]
    return u, n, float(np.ptp(c @ u)), float(np.ptp(c @ n))


def _split_strips(poly: Array, count: int, stream: Stream) -> list[Array]:
    """``count`` strips side by side, cut parallel to the long axis."""
    u, n, _length, _width = _axes(poly)
    w = poly @ n
    lo, hi = float(w.min()), float(w.max())
    cuts = [lo + (hi - lo) * (k + stream.uniform(-0.12, 0.12)) / count for k in range(1, count)]
    pieces = []
    rest = poly
    for cut in cuts:
        point = n * cut
        pieces.append(_halfplane(rest, point, n))
        rest = _halfplane(rest, point, -n)
    pieces.append(rest)
    return [p for p in pieces if len(p) >= 3]


def _halve(poly: Array, stream: Stream) -> list[Array]:
    """The polygon cut across its long axis near the middle."""
    u, _n, _l, _w = _axes(poly)
    point = poly.mean(axis=0) + u * stream.uniform(-0.1, 0.1) * 40.0
    return [p for p in (_halfplane(poly, point, u), _halfplane(poly, point, -u)) if len(p) >= 3]


def _ccw(poly: Array) -> Array:
    return poly if area(poly) >= 0.0 else poly[::-1].copy()


# -- neighbours --------------------------------------------------------------------------------------------------------

def _ring_points(poly: Array, spacing: float) -> Array:
    pts: list[Array] = []
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / spacing)))
        pts.extend(a + (b - a) * (s / n) for s in range(n))
    return np.array(pts)


def parcel_neighbours(parcels: Sequence[Parcel], tolerance: float = 1.5) -> list[set[int]]:
    """For each parcel the indices of those sharing at least a few metres of boundary with it, to within ``tolerance`` metres."""
    boxes = [polygon_bounds(p.polygon) for p in parcels]
    rings = [np.vstack([p.polygon, p.polygon[:1]]) for p in parcels]
    samples = [_ring_points(p.polygon, 3.0) for p in parcels]
    result: list[set[int]] = [set() for _ in parcels]
    for i in range(len(parcels)):
        for j in range(i + 1, len(parcels)):
            a, b = boxes[i], boxes[j]
            if a[0] > b[2] + tolerance or b[0] > a[2] + tolerance or a[1] > b[3] + tolerance or b[1] > a[3] + tolerance:
                continue
            if int(np.sum(distance_to_polyline(samples[i], rings[j]) < tolerance)) >= 2:
                result[i].add(j)
                result[j].add(i)
    return result


# -- the allocation ----------------------------------------------------------------------------------------------------

def allocate_parcels(centre: Sequence[float], inner_radius: float, outer_radius: float, *, seed: int, allowed: Predicate,
                     keep_out: Sequence[Array] = (), roads: Sequence[Array] = (),
                     target_area: tuple[float, float] = (8000.0, 40000.0),
                     height: Callable[[Array, Array], Array] | None = None) -> list[Parcel]:
    """Field parcels in the ring between ``inner_radius`` and ``outer_radius`` metres of ``centre`` (x, z).

    ``allowed(x, z)`` takes arrays and answers a bool array, False where a field may not go. ``keep_out`` are polygons (n, 2)
    that no field may overlap and ``roads`` polylines (n, 2) that fields keep :data:`ROAD_CLEARANCE` metres from.
    ``target_area`` is the range of parcel areas, square metres, small near the village and large at the edge. ``height(x, z)``
    is optional; with it, steep ground (a slope over 0.12) is pasture and high or steep ground is walled. The result depends on
    ``seed`` and the arguments only.
    """
    c = np.asarray(centre, dtype='f8')
    lo, hi = target_area
    keep = [np.asarray(k, dtype='f8') for k in keep_out]
    lines = [np.asarray(r, dtype='f8') for r in roads]

    def valid(x: Array, z: Array) -> Array:
        pts = np.stack([x, z], axis=1)
        r = np.hypot(x - c[0], z - c[1])
        ok = (r >= inner_radius) & (r <= outer_radius) & np.asarray(allowed(x, z), dtype=bool)
        for poly in keep:
            ok &= ~points_in_polygon(pts, poly)
        for line in lines:
            ok &= distance_to_polyline(pts, line) >= ROAD_CLEARANCE
        return ok

    raster = _Raster(c, outer_radius + 2.0 * STEP, STEP, valid)
    seeds = _throw_seeds(c, inner_radius, outer_radius, raster, target_area, seed)
    reach = outer_radius * 1.1
    box = np.array([[c[0] - reach, c[1] - reach], [c[0] + reach, c[1] - reach], [c[0] + reach, c[1] + reach], [c[0] - reach, c[1] + reach]])
    cut_stream = Stream(seed, 'fields', 'cut')
    shapes: list[tuple[int, Array]] = []
    for turn in range(4):
        shapes = []
        for i in range(len(seeds)):
            cell = _carve(_voronoi_cell(i, seeds, box), seeds[i], raster)
            if cell is None or abs(area(cell)) < (MIN_AREA if turn == 3 else 0.8 * lo):
                continue
            shapes.extend((i, piece) for piece in _subdivide(cell, c, inner_radius, outer_radius, target_area, cut_stream.child(i)))
        shapes = [(i, p) for i, p in shapes if abs(area(p)) >= MIN_AREA]
        alive = {i for i, _ in shapes}
        gaps = _gap_seeds(c, raster, [p for _, p in shapes], seeds[sorted(alive)], inner_radius, outer_radius, target_area)
        lost = [seeds[i] for i in range(len(seeds)) if i not in alive]
        if turn == 3 or (not lost and len(gaps) == 0):
            break
        seeds = np.vstack([seeds[sorted(alive)], gaps]) if len(gaps) else seeds[sorted(alive)]
    polygons = [_ccw(p) for _, p in shapes]
    return _dress(polygons, c, inner_radius, outer_radius, seed, lines, height)


def _gap_seeds(c: Array, raster: _Raster, polygons: list[Array], seeds: Array, inner: float, outer: float,
               target: tuple[float, float]) -> Array:
    """Seeds for good ground no parcel covers, spread so they do not crowd the seeds already thrown."""
    pts = np.stack([raster.gx.ravel(), raster.gz.ravel()], axis=1)[raster.ok.ravel()][::2]
    covered = np.zeros(len(pts), dtype=bool)
    for poly in polygons:
        x0, z0, x1, z1 = polygon_bounds(poly)
        near = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= z0) & (pts[:, 1] <= z1) & ~covered
        idx = np.nonzero(near)[0]
        if len(idx):
            covered[idx[points_in_polygon(pts[idx], poly)]] = True
    left = pts[~covered]
    if len(left) == 0:
        return np.zeros((0, 2))
    local = _spacing((np.hypot(left[:, 0] - c[0], left[:, 1] - c[1]) - inner) / (outer - inner), target)
    nearest = np.min(np.hypot(left[:, None, 0] - seeds[None, :, 0], left[:, None, 1] - seeds[None, :, 1]), axis=1)
    chosen: list[Array] = []
    for _ in range(40):
        ratio = nearest / local
        k = int(np.argmax(ratio))
        if ratio[k] < GAP_FILL:
            break
        chosen.append(left[k][None, :])
        nearest = np.minimum(nearest, np.hypot(left[:, 0] - left[k, 0], left[:, 1] - left[k, 1]))
    return np.vstack(chosen) if chosen else np.zeros((0, 2))


def _subdivide(cell: Array, c: Array, inner: float, outer: float, target: tuple[float, float], stream: Stream) -> list[Array]:
    """The parcels a carved cell becomes: furlong strips near the village, halves where it is too large, itself otherwise."""
    lo = target[0]
    a = abs(area(cell))
    r = float(np.hypot(*(cell.mean(axis=0) - c)))
    t = (r - inner) / (outer - inner)
    pieces = [cell]
    if t < 0.5 and a >= 2.0 * lo * 0.95 and stream.chance(0.85):
        _u, _n, _length, width = _axes(cell)
        count = int(min(a // (lo * 0.95), max(2, round(width / stream.uniform(42.0, 62.0))), 4))
        if count >= 2:
            pieces = _split_strips(cell, count, stream)
    out: list[Array] = []
    for piece in pieces:
        stack = [piece]
        while stack:
            p = stack.pop()
            if abs(area(p)) > MAX_AREA:
                stack.extend(_halve(p, stream))
            else:
                out.append(p)
    return out


def _dress(polygons: list[Array], c: Array, inner: float, outer: float, seed: int, roads: list[Array],
           height: Callable[[Array, Array], Array] | None) -> list[Parcel]:
    """Give each polygon a crop, a row angle, a boundary and a gate."""
    # order by angle round the village so ids run round the ring
    polygons = sorted(polygons, key=lambda p: math.atan2(p.mean(axis=0)[1] - c[1], p.mean(axis=0)[0] - c[0]))
    n = len(polygons)
    info: list[_Site] = []
    for poly in polygons:
        centre = _centroid(poly)
        t = (math.hypot(centre[0] - c[0], centre[1] - c[1]) - inner) / (outer - inner)
        info.append(_Site(centre, float(np.clip(t, 0.0, 1.0)), _slope(poly, height), _mean_height(poly, height)))
    heights = np.array([i.height for i in info])
    high = heights > (heights.mean() + 0.8 * heights.std()) if height is not None and n else np.zeros(n, dtype=bool)
    parcels = [Parcel('f%d' % k, poly, 'fallow', 0.0, 'hedge', None) for k, poly in enumerate(polygons)]
    neighbours = parcel_neighbours(parcels)
    crops: list[str] = []
    phase0 = hash_u64(seed, 'fields', 'rotation') % 3
    for k in range(n):
        s = Stream(seed, 'fields', 'crop', k)
        centre, t, slope = info[k].centre, info[k].t, info[k].slope
        wobble = float(fractal_noise(seed + 31, np.array([centre[0]]), np.array([centre[1]]), 180.0, 2)[0])
        sector = (math.atan2(centre[1] - c[1], centre[0] - c[0]) + math.pi + 0.5 * (wobble - 0.5)) / (math.pi / 3.0)
        phase = (int(sector) + phase0) % 3
        used = {crops[j] for j in neighbours[k] if j < k}
        arable = slope < 0.12 and t + 0.5 * (wobble - 0.5) < 0.62
        if not arable or (t < 0.2 and s.chance(0.12)):
            crop = 'meadow' if (t > 0.25 and slope < 0.12 and s.chance(0.4) and 'meadow' not in used) else 'pasture'
        else:
            pool = list(ROTATION[phase])
            order = []
            while pool:
                pick = s.choice([name for name, _ in pool], [w for _, w in pool])
                order.append(pick)
                pool = [(name, w) for name, w in pool if name != pick]
            crop = next((name for name in order if name not in used), None) or next(
                (name for name in ('wheat', 'barley', 'oats', 'beans', 'flax', 'fallow', 'ploughed', 'stubble') if name not in used), order[0])
        crops.append(crop)
    result = []
    for k, poly in enumerate(polygons):
        s = Stream(seed, 'fields', 'edge', k)
        u, _n, length, width = _axes(poly)
        t, slope = info[k].t, info[k].slope
        angle = _row_angle(poly, u, length / max(width, 1.0), fall_line(poly, height))
        crop = crops[k]
        stony = float(fractal_noise(seed + 37, np.array([info[k].centre[0]]), np.array([info[k].centre[1]]), 120.0, 2)[0]) > 0.68
        grass = crop in ('pasture', 'meadow')
        if slope > 0.10 or bool(high[k]) or stony:
            boundary = 'wall'
        elif grass and t < 0.5 and s.chance(0.85):
            boundary = 'fence'
        elif (length / max(width, 1.0) >= 3.0 and t < 0.4 and s.chance(0.35)) or (t > 0.5 and s.chance(0.22)):
            boundary = 'open'
        else:
            boundary = 'hedge'
        edges = tuple(_edge_style(boundary, s.child('style', e)) for e in range(len(poly)))
        gate = None if boundary == 'open' or s.chance(0.1) else _gate_edge(poly, c, roads)
        result.append(Parcel('f%d' % k, poly, crop, angle, boundary, gate, edges))
    return result


def _centroid(poly: Array) -> Array:
    x, z = poly[:, 0], poly[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cross = x * z1 - x1 * z
    a = 0.5 * float(cross.sum())
    if abs(a) < 1e-9:
        return poly.mean(axis=0)
    return np.array([np.sum((x + x1) * cross), np.sum((z + z1) * cross)]) / (6.0 * a)


def _interior_samples(poly: Array, count: int = 5) -> Array:
    x0, z0, x1, z1 = polygon_bounds(poly)
    gx, gz = np.meshgrid(np.linspace(x0, x1, count + 2)[1:-1], np.linspace(z0, z1, count + 2)[1:-1])
    pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
    inside = pts[points_in_polygon(pts, poly)]
    return inside if len(inside) else poly.mean(axis=0)[None, :]


def _slope(poly: Array, height: Callable[[Array, Array], Array] | None) -> float:
    if height is None:
        return 0.0
    p = _interior_samples(poly)
    d = 4.0
    dx = (np.asarray(height(p[:, 0] + d, p[:, 1])) - np.asarray(height(p[:, 0] - d, p[:, 1]))) / (2 * d)
    dz = (np.asarray(height(p[:, 0], p[:, 1] + d)) - np.asarray(height(p[:, 0], p[:, 1] - d))) / (2 * d)
    return float(np.mean(np.hypot(dx, dz)))


def _mean_height(poly: Array, height: Callable[[Array, Array], Array] | None) -> float:
    if height is None:
        return 0.0
    p = _interior_samples(poly)
    return float(np.mean(height(p[:, 0], p[:, 1])))


def _edge_style(boundary: str, stream: Stream) -> str:
    """The style of one edge of a parcel whose own style is ``boundary``."""
    return stream.choice(list(BOUNDARIES), list(EDGE_STYLES[boundary]))


def fall_line(poly: Array, height: Callable[[Array, Array], Array] | None) -> Array:
    """The mean gradient (dh/dx, dh/dz) of the ground over a polygon, which points up the slope; zero without a ``height`` function."""
    if height is None:
        return np.zeros(2)
    p = _interior_samples(poly)
    d = 4.0
    dx = (np.asarray(height(p[:, 0] + d, p[:, 1])) - np.asarray(height(p[:, 0] - d, p[:, 1]))) / (2 * d)
    dz = (np.asarray(height(p[:, 0], p[:, 1] + d)) - np.asarray(height(p[:, 0], p[:, 1] - d))) / (2 * d)
    return np.array([float(np.mean(dx)), float(np.mean(dz))])


def _row_angle(poly: Array, axis: Array, aspect: float, fall: Array | None = None) -> float:
    """The direction rows run, folded into [0, pi): along the contours where the ground's slope (``fall``) is :data:`CONTOUR_SLOPE` or more,
    else along the longest edge, or the long axis for an elongated strip."""
    if fall is not None and float(np.hypot(*fall)) >= CONTOUR_SLOPE:
        return float(math.atan2(fall[0], -fall[1]) % math.pi)
    if aspect >= 2.0:
        direction = axis
    else:
        edges = np.roll(poly, -1, axis=0) - poly
        direction = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
    return float(math.atan2(direction[1], direction[0]) % math.pi)


def _gate_edge(poly: Array, c: Array, roads: list[Array]) -> int | None:
    """The index of the edge, at least 8 m long, whose middle is nearest the village or a road."""
    best, best_edge = math.inf, None
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        if float(np.hypot(*(b - a))) < 8.0:
            continue
        mid = ((a + b) / 2.0)[None, :]
        score = float(np.hypot(mid[0, 0] - c[0], mid[0, 1] - c[1]))
        for line in roads:
            score = min(score, float(distance_to_polyline(mid, line)[0]) + 120.0)
        if score < best:
            best, best_edge = score, k
    return best_edge
