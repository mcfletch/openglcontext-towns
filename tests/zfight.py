"""Finding surfaces that lie in one plane and overlap: what a depth buffer cannot tell apart, so that it flickers between them."""
from __future__ import annotations

import collections
from collections.abc import Iterable

import numpy as np

#: How far apart two surfaces in a plane may lie and still fight, metres, and the least area of overlap that shows.
EPSILON = 0.002
LEAST_AREA = 0.02


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """The area two triangles in a plane share (Sutherland-Hodgman)."""
    if _cross2(b[1] - b[0], b[2] - b[0]) < 0.0:
        b = b[::-1]
    polygon = list(a)
    for i in range(3):
        c0, c1 = b[i], b[(i + 1) % 3]
        clipped: list[np.ndarray] = []
        for k in range(len(polygon)):
            p, q = polygon[k], polygon[(k + 1) % len(polygon)]
            sp, sq = _cross2(c1 - c0, p - c0), _cross2(c1 - c0, q - c0)
            if sp >= 0.0:
                clipped.append(p)
            if (sp >= 0.0) != (sq >= 0.0):
                clipped.append(p + (q - p) * (sp / (sp - sq)))
        polygon = clipped
        if not polygon:
            return 0.0
    if len(polygon) < 3:
        return 0.0
    pts = np.array(polygon)
    return abs(float(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))) / 2.0


def coplanar_overlaps(primitives: Iterable[tuple[str, np.ndarray]], *, ignore: Iterable[frozenset[str]] = ()) -> list[tuple[str, str, float, float]]:
    """The pairs of triangles of different materials that face one way, lie within :data:`EPSILON` of one plane and overlap by at least
    :data:`LEAST_AREA` square metres: each as the two materials, the distance apart in millimetres and the area. ``primitives`` are
    ``(material, triangles)`` with triangles as an (n, 3, 3) array.
    """
    skip = set(ignore)
    triangles: list[tuple[np.ndarray, str]] = []
    for material, tris in primitives:
        triangles.extend((tri, material) for tri in np.asarray(tris, dtype='f8'))
    buckets: dict[tuple[float, ...], list[int]] = collections.defaultdict(list)
    normals = []
    for i, (tri, _material) in enumerate(triangles):
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = float(np.linalg.norm(n))
        normals.append(n / length if length > 1e-12 else None)
        if length <= 1e-12:
            continue
        unit = n / length
        buckets[(round(unit[0], 2), round(unit[1], 2), round(unit[2], 2), round(float(unit @ tri[0]) / 0.004))].append(i)
    found = []
    for ids in buckets.values():
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                ta, ma = triangles[ids[x]]
                tb, mb = triangles[ids[y]]
                if ma == mb or frozenset((ma, mb)) in skip:
                    continue
                n = normals[ids[x]]
                assert n is not None
                m = normals[ids[y]]
                if m is None or float(n @ m) < 0.999:
                    continue
                gap = float(np.abs([n @ (tb[i] - ta[0]) for i in range(3)]).max())
                if gap > EPSILON or float(np.abs([m @ (ta[i] - tb[0]) for i in range(3)]).max()) > EPSILON:
                    continue
                u = np.cross(n, [0.0, 1.0, 0.0])
                if np.linalg.norm(u) < 1e-6:
                    u = np.array([1.0, 0.0, 0.0])
                u = u / np.linalg.norm(u)
                v = np.cross(n, u)
                pa = np.array([[p @ u, p @ v] for p in ta])
                pb = np.array([[p @ u, p @ v] for p in tb])
                area = _overlap(pa, pb)
                if area >= LEAST_AREA:
                    found.append((ma, mb, gap * 1000.0, area))
    return found
