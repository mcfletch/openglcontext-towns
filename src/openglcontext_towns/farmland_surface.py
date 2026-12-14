"""The drawn surface of a field: a parcel cut into convex pieces and each piece laid over a lattice of cells with its outline kept exact.

A parcel is a headland ring along its boundary and, inside that, strips side by side across the rows. :func:`parcel_pieces` cuts the
parcel into those pieces, each a convex polygon. :func:`cover_cells` says which cells of a lattice a piece fills whole and gives the
polygon of every cell its outline cuts, so a surface made of the whole cells and the cut ones ends exactly on the outline and shares its
vertices with the cells beside it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openglcontext_towns.geometry import area, clip_convex

__all__ = ['Piece', 'parcel_pieces', 'cover_cells', 'fan_triangles']

Array = np.ndarray

#: The smallest area of a piece or of a cut cell kept, square metres.
MIN_PIECE = 1e-4


@dataclass(frozen=True, eq=False)
class Piece:
    """One convex part of a parcel: ``polygon`` (n, 2), counter-clockwise, and ``strip``, the index of its strip or None for the headland."""

    polygon: Array
    strip: int | None


def _keep_side(poly: Array, point: Array, normal: Array) -> Array:
    """The part of a convex polygon where ``(p - point) . normal`` is not negative."""
    d = (poly - point) @ normal
    out: list[Array] = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = d[i], d[(i + 1) % n]
        if da >= 0.0:
            out.append(a)
        if (da > 0.0 > db) or (da < 0.0 < db):
            out.append(a + (b - a) * (da / (da - db)))
    return np.array(out, dtype='f8').reshape(-1, 2)


def _worth(poly: Array) -> bool:
    return len(poly) >= 3 and abs(area(poly)) > MIN_PIECE


def _distinct(poly: Array) -> Array:
    """The polygon without a vertex that repeats the one before it."""
    if len(poly) < 2:
        return poly
    same = np.hypot(*(poly - np.roll(poly, 1, axis=0)).T) < 1e-9
    return poly[~same]


def parcel_pieces(polygon: Array, *, headland: float, across: Array, origin: float, width: float, count: int) -> list[Piece]:
    """The convex pieces of a convex counter-clockwise ``polygon``: the headland, then the strips of the ground inside it.

    The headland is the part within ``headland`` metres of an edge, cut into one piece for each edge. The rest is cut into ``count`` strips
    ``width`` metres wide along the unit vector ``across``, the first starting where ``polygon @ across`` equals ``origin``; the first and
    last strip take whatever lies beyond their outer line. The pieces share no area and cover the polygon.
    """
    pieces: list[Piece] = []
    rest = np.asarray(polygon, dtype='f8')
    n = len(rest)
    for k in range(n):
        a, b = polygon[k], polygon[(k + 1) % n]
        edge = b - a
        length = float(np.hypot(*edge))
        if length < 1e-9:
            continue
        inward = np.array([-edge[1], edge[0]]) / length
        point = a + inward * headland
        ring = _keep_side(rest, point, -inward)
        if _worth(ring):
            pieces.append(Piece(ring, None))
        rest = _keep_side(rest, point, inward)
        if not _worth(rest):
            return pieces
    for s in range(count):
        part = rest
        if s > 0:
            part = _keep_side(part, across * (origin + s * width), across)
        if s < count - 1 and len(part) >= 3:
            part = _keep_side(part, across * (origin + (s + 1) * width), -across)
        if _worth(part):
            pieces.append(Piece(part, s))
    return pieces


def cover_cells(polygon: Array, xs: Array, zs: Array) -> tuple[Array, list[Array]]:
    """How a convex counter-clockwise ``polygon`` meets the lattice of cells between the lines ``xs`` and ``zs``.

    Returns ``whole``, a bool array (len(zs) - 1, len(xs) - 1) true for each cell the polygon fills entirely, and the polygons (n, 2) of the
    part of the polygon inside every other cell it touches. Cell ``[j, i]`` spans ``xs[i]`` to ``xs[i + 1]`` and ``zs[j]`` to ``zs[j + 1]``.
    """
    nx, nz = len(xs) - 1, len(zs) - 1
    whole = np.zeros((nz, nx), dtype=bool)
    x0, z0 = polygon.min(axis=0)
    x1, z1 = polygon.max(axis=0)
    i0 = max(0, int(np.searchsorted(xs, x0, side='right')) - 1)
    i1 = min(nx, int(np.searchsorted(xs, x1, side='left')))
    j0 = max(0, int(np.searchsorted(zs, z0, side='right')) - 1)
    j1 = min(nz, int(np.searchsorted(zs, z1, side='left')))
    if i1 <= i0 or j1 <= j0:
        return whole, []
    gx, gz = np.meshgrid(xs[i0:i1 + 1], zs[j0:j1 + 1])
    corner_in = np.ones(gx.shape, dtype=bool)
    apart = np.zeros((j1 - j0, i1 - i0), dtype=bool)
    m = len(polygon)
    for k in range(m):
        a, b = polygon[k], polygon[(k + 1) % m]
        edge = b - a
        length = float(np.hypot(*edge))
        if length < 1e-9:
            continue
        side = ((gx - a[0]) * -edge[1] + (gz - a[1]) * edge[0]) / length
        corner_in &= side >= 0.0
        # a cell whose four corners lie beyond one edge is clear of the polygon
        apart |= np.maximum(np.maximum(side[:-1, :-1], side[:-1, 1:]), np.maximum(side[1:, :-1], side[1:, 1:])) < 0.0
    full = corner_in[:-1, :-1] & corner_in[:-1, 1:] & corner_in[1:, :-1] & corner_in[1:, 1:]
    whole[j0:j1, i0:i1] = full
    cut: list[Array] = []
    for j, i in zip(*np.nonzero(~apart & ~full)):
        xa, xb, za, zb = xs[i0 + i], xs[i0 + i + 1], zs[j0 + j], zs[j0 + j + 1]
        part = _distinct(clip_convex(polygon, np.array([[xa, za], [xb, za], [xb, zb], [xa, zb]])))
        if _worth(part):
            cut.append(part)
    return whole, cut


def fan_triangles(polygons: list[Array]) -> tuple[Array, Array]:
    """The vertices (n, 2) and triangles (t, 3) of convex counter-clockwise ``polygons``, each cut into a fan.

    Every triangle runs clockwise in (x, z), so as a surface in (x, y, z) it faces up.
    """
    if not polygons:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype='i4')
    counts = [len(p) for p in polygons]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    triangles = np.concatenate([np.stack([np.full(c - 2, s), s + np.arange(2, c), s + np.arange(1, c - 1)], axis=1) for s, c in zip(starts, counts)])
    return np.concatenate(polygons), triangles.astype('i4')
