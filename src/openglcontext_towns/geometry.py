"""Plane geometry on (x, z) points: polygons, clipping, splitting, insetting, polylines.

Polygons are ``(n, 2)`` float arrays, counter-clockwise when seen from above with x to
the right and z toward the viewer (positive signed area). The functions are pure and
take no randomness, so a town's layout depends only on its inputs.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    'area', 'ensure_ccw', 'centroid', 'point_in_polygon', 'points_in_polygon', 'clip_convex',
    'split_polygon', 'inset_polygon', 'oriented_box', 'polyline_length', 'resample_polyline',
    'chaikin', 'segment_intersection', 'distance_to_polyline', 'rotate', 'is_convex',
    'polygon_bounds', 'simplify_polyline', 'offset_polyline', 'convex_hull',
]

Array = np.ndarray
EPS = 1e-9


def area(poly: Array) -> float:
    """Signed area: positive for counter-clockwise."""
    x, z = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))


def ensure_ccw(poly: Array) -> Array:
    return poly if area(poly) >= 0 else poly[::-1].copy()


def centroid(poly: Array) -> Array:
    a = area(poly)
    if abs(a) < EPS:
        return poly.mean(axis=0)
    x, z = poly[:, 0], poly[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cross = x * z1 - x1 * z
    return np.array([np.sum((x + x1) * cross), np.sum((z + z1) * cross)]) / (6.0 * a)


def polygon_bounds(poly: Array) -> tuple[float, float, float, float]:
    return float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())


def rotate(points: Array, angle: float) -> Array:
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def point_in_polygon(point: Array | tuple[float, float], poly: Array) -> bool:
    return bool(points_in_polygon(np.asarray(point, dtype='f8')[None, :], poly)[0])


def points_in_polygon(points: Array, poly: Array) -> Array:
    """Even-odd containment of each point."""
    x, z = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    n = len(poly)
    for i in range(n):
        x0, z0 = poly[i]
        x1, z1 = poly[(i + 1) % n]
        if z0 == z1:
            continue
        crosses = (z0 > z) != (z1 > z)
        xi = x0 + (z - z0) * (x1 - x0) / (z1 - z0)
        inside ^= crosses & (x < xi)
    return inside


def is_convex(poly: Array) -> bool:
    n = len(poly)
    sign = 0.0
    for i in range(n):
        a, b, c = poly[i], poly[(i + 1) % n], poly[(i + 2) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) < 1e-9:
            continue
        if sign == 0.0:
            sign = cross
        elif cross * sign < 0:
            return False
    return True


def clip_convex(subject: Array, clip: Array) -> Array:
    """The part of ``subject`` inside the convex counter-clockwise polygon ``clip`` (Sutherland-Hodgman)."""
    out = [tuple(p) for p in subject]
    n = len(clip)
    for i in range(n):
        if not out:
            break
        a, b = clip[i], clip[(i + 1) % n]
        edge = b - a
        incoming, out = out, []
        previous = incoming[-1]
        for current in incoming:
            side_c = edge[0] * (current[1] - a[1]) - edge[1] * (current[0] - a[0])
            side_p = edge[0] * (previous[1] - a[1]) - edge[1] * (previous[0] - a[0])
            if side_c >= 0:
                if side_p < 0:
                    out.append(_cross(previous, current, a, b))
                out.append(current)
            elif side_p >= 0:
                out.append(_cross(previous, current, a, b))
            previous = current
    return np.array(out, dtype='f8').reshape(-1, 2)


def _cross(p: tuple, q: tuple, a: Array, b: Array) -> tuple[float, float]:
    r = (q[0] - p[0], q[1] - p[1])
    s = (b[0] - a[0], b[1] - a[1])
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < EPS:
        return p
    t = ((a[0] - p[0]) * s[1] - (a[1] - p[1]) * s[0]) / denom
    return (p[0] + t * r[0], p[1] + t * r[1])


def segment_intersection(a: Array, b: Array, c: Array, d: Array) -> tuple[float, float] | None:
    """Parameters ``(t, u)`` where a + t (b - a) meets c + u (d - c), both within [0, 1], or None."""
    r = b - a
    s = d - c
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < EPS:
        return None
    t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / denom
    u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / denom
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return float(t), float(u)
    return None


def split_polygon(poly: Array, point: Array, direction: Array) -> tuple[Array, Array, tuple[Array, Array]] | None:
    """Cut a simple polygon along a line; returns the two parts and the chord, or None.

    The chord is the longest stretch of the line that lies inside the polygon.
    """
    direction = direction / max(float(np.linalg.norm(direction)), EPS)
    normal = np.array([-direction[1], direction[0]])
    n = len(poly)
    side = (poly - point) @ normal
    hits: list[tuple[float, int, Array]] = []
    for i in range(n):
        j = (i + 1) % n
        if (side[i] > 0) != (side[j] > 0) and abs(side[i] - side[j]) > EPS:
            t = side[i] / (side[i] - side[j])
            p = poly[i] + t * (poly[j] - poly[i])
            hits.append((float((p - point) @ direction), i, p))
    if len(hits) < 2:
        return None
    hits.sort(key=lambda h: h[0])
    best = max(range(0, len(hits) - 1, 2), key=lambda k: hits[k + 1][0] - hits[k][0])
    (_, i0, p0), (_, i1, p1) = hits[best], hits[best + 1]
    # walk the boundary from p0's edge to p1's edge, and back
    def walk(start_edge: int, end_edge: int, first: Array, last: Array) -> Array:
        pts = [first]
        k = (start_edge + 1) % n
        guard = 0
        while k != (end_edge + 1) % n and guard <= n:
            pts.append(poly[k])
            k = (k + 1) % n
            guard += 1
        pts.append(last)
        return np.array(pts)
    left = walk(i0, i1, p0, p1)
    right = walk(i1, i0, p1, p0)
    if len(left) < 3 or len(right) < 3:
        return None
    return ensure_ccw(left), ensure_ccw(right), (p0, p1)


def inset_polygon(poly: Array, distances: Array | float) -> Array | None:
    """Move each edge inward by its own distance and re-meet the neighbours (a mitred inset).

    Returns None where the result collapses or turns inside out.
    """
    poly = ensure_ccw(poly)
    n = len(poly)
    d = np.broadcast_to(np.asarray(distances, dtype='f8'), (n,))
    edges = np.roll(poly, -1, axis=0) - poly
    lengths = np.linalg.norm(edges, axis=1)
    if (lengths < EPS).any():
        keep = lengths >= 1e-6
        return inset_polygon(poly[keep], d[keep]) if keep.sum() >= 3 else None
    unit = edges / lengths[:, None]
    normals = np.stack([-unit[:, 1], unit[:, 0]], axis=1)  # left of travel = inside for ccw
    out = np.zeros_like(poly)
    for i in range(n):
        p = (i - 1) % n
        a0 = poly[p] + normals[p] * d[p]
        b0 = poly[i] + normals[i] * d[i]
        r, s = unit[p], unit[i]
        denom = r[0] * s[1] - r[1] * s[0]
        if abs(denom) < 1e-6:
            out[i] = poly[i] + normals[i] * d[i]
            continue
        t = ((b0[0] - a0[0]) * s[1] - (b0[1] - a0[1]) * s[0]) / denom
        point = a0 + t * r
        # keep a very sharp corner from shooting off
        limit = 4.0 * max(d[p], d[i], 1.0)
        if np.linalg.norm(point - poly[i]) > limit:
            point = poly[i] + (normals[p] * d[p] + normals[i] * d[i])
        out[i] = point
    a_before, a_after = area(poly), area(out)
    if a_after <= 0.05 * a_before or a_after > a_before:
        return None
    if _self_intersects(out):
        return None
    return out


def _self_intersects(poly: Array) -> bool:
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            hit = segment_intersection(a, b, poly[j], poly[(j + 1) % n])
            if hit is not None and 1e-6 < hit[0] < 1 - 1e-6 and 1e-6 < hit[1] < 1 - 1e-6:
                return True
    return False


def oriented_box(poly: Array) -> tuple[Array, Array, Array]:
    """The smallest-area rectangle holding the polygon: ``(centre, axes (2, 2), extents)``.

    ``axes[0]`` is the long axis; ``extents`` are the full lengths along each axis.
    """
    hull = _hull(poly)
    best = None
    for i in range(len(hull)):
        edge = hull[(i + 1) % len(hull)] - hull[i]
        length = float(np.linalg.norm(edge))
        if length < EPS:
            continue
        u = edge / length
        v = np.array([-u[1], u[0]])
        pu, pv = hull @ u, hull @ v
        size = (pu.max() - pu.min(), pv.max() - pv.min())
        if best is None or size[0] * size[1] < best[0]:
            centre = u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2
            best = (size[0] * size[1], u, v, size, centre)
    assert best is not None
    _, u, v, size, centre = best
    if size[1] > size[0]:
        u, v, size = v, -u, (size[1], size[0])
    return centre, np.stack([u, v]), np.array(size)


def _hull(points: Array) -> Array:
    pts = sorted(map(tuple, points))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o: tuple, a: tuple, b: tuple) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def convex_hull(points: Array) -> Array:
    """The convex hull of ``points`` (n, 2) as a counter-clockwise polygon (positive signed area)."""
    return _hull(np.asarray(points, dtype='f8'))


def polyline_length(line: Array) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def resample_polyline(line: Array, spacing: float) -> Array:
    """Points along the polyline at equal arc-length steps, including both ends."""
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    total = float(seg.sum())
    if total < EPS:
        return line[:1].copy()
    count = max(1, round(total / spacing))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, count + 1)
    x = np.interp(targets, cum, line[:, 0])
    z = np.interp(targets, cum, line[:, 1])
    return np.stack([x, z], axis=1)


def chaikin(line: Array, rounds: int = 2) -> Array:
    """Corner-cutting smoothing that keeps both ends."""
    for _ in range(rounds):
        if len(line) < 3:
            break
        q = 0.75 * line[:-1] + 0.25 * line[1:]
        r = 0.25 * line[:-1] + 0.75 * line[1:]
        mid = np.empty((2 * len(q), 2))
        mid[0::2], mid[1::2] = q, r
        line = np.vstack([line[:1], mid[1:-1], line[-1:]])
    return line


def simplify_polyline(line: Array, tolerance: float) -> Array:
    """Douglas-Peucker."""
    if len(line) < 3:
        return line
    keep = np.zeros(len(line), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(line) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = line[i], line[j]
        ab = b - a
        norm = max(float(np.linalg.norm(ab)), EPS)
        d = np.abs(ab[0] * (line[i + 1:j, 1] - a[1]) - ab[1] * (line[i + 1:j, 0] - a[0])) / norm
        k = int(np.argmax(d))
        if d[k] > tolerance:
            keep[i + 1 + k] = True
            stack.append((i, i + 1 + k))
            stack.append((i + 1 + k, j))
    return line[keep]


def distance_to_polyline(points: Array, line: Array) -> Array:
    """Distance from each point to the polyline."""
    best = np.full(len(points), np.inf)
    for a, b in zip(line[:-1], line[1:]):
        ab = b - a
        denom = max(float(ab @ ab), EPS)
        t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
        nearest = a + t[:, None] * ab
        best = np.minimum(best, np.linalg.norm(points - nearest, axis=1))
    return best


def offset_polyline(line: Array, distance: float) -> Array:
    """The polyline moved sideways by ``distance`` (left of travel positive), mitred at corners."""
    n = len(line)
    if n < 2:
        return line.copy()
    seg = np.diff(line, axis=0)
    length = np.maximum(np.linalg.norm(seg, axis=1), EPS)
    unit = seg / length[:, None]
    normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
    out = np.zeros_like(line)
    out[0] = line[0] + normal[0] * distance
    out[-1] = line[-1] + normal[-1] * distance
    for i in range(1, n - 1):
        m = normal[i - 1] + normal[i]
        norm = float(np.linalg.norm(m))
        if norm < 1e-6:
            out[i] = line[i] + normal[i] * distance
        else:
            m = m / norm
            scale = 1.0 / max(float(m @ normal[i]), 0.35)
            out[i] = line[i] + m * distance * scale
    return out
