"""A mesh cut by planes, or picked over triangle by triangle, for a building whose parts are shown and hidden apart.

A triangle that crosses a plane is cut along it, and the vertices made at the cut take every attribute in proportion
along the edge, so the pieces drawn together look as the whole did.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from opengl_extrusions import Mesh, Primitive

__all__ = ['clipped', 'selected', 'wedges', 'Plane']

#: A plane as ``(normal, offset)``; the side kept is where ``normal . point >= offset``.
Plane = tuple[tuple[float, float, float], float]

#: How near a plane a vertex counts as lying on it, in metres.
ON_PLANE = 1e-6


def clipped(mesh: Mesh, planes: Sequence[Plane]) -> Mesh:
    """The part of ``mesh`` on the kept side of every plane, with a primitive for each material that has anything there."""
    primitives: list[Primitive] = []
    for primitive in mesh.primitives:
        attributes = dict(primitive.attributes)
        triangles = np.asarray(primitive.triangles, dtype='i8')
        for normal, offset in planes:
            attributes, triangles = _cut(attributes, triangles, np.asarray(normal, dtype='f8'), offset)
        _add(primitives, primitive, attributes, triangles)
    return Mesh(primitives, mesh.name, [{'name': p.extras['material']} for p in primitives])


def selected(mesh: Mesh, keep: Callable[[np.ndarray], np.ndarray]) -> Mesh:
    """The whole triangles of ``mesh`` that ``keep`` chooses.

    ``keep`` is given the corners of a primitive's triangles as an ``(n, 3, 3)`` array and answers ``n`` booleans.
    """
    primitives: list[Primitive] = []
    for primitive in mesh.primitives:
        triangles = np.asarray(primitive.triangles, dtype='i8')
        chosen = triangles[keep(primitive.attributes['POSITION'].astype('f8')[triangles])]
        _add(primitives, primitive, dict(primitive.attributes), chosen)
    return Mesh(primitives, mesh.name, [{'name': p.extras['material']} for p in primitives])


def wedges(mesh: Mesh, angles: Sequence[float]) -> list[Mesh]:
    """``mesh`` cut into the wedges between the half-planes through the y axis at ``angles``, radians from +z toward +x.

    The wedges are in the order of the sorted angles: wedge ``k`` runs from the ``k``-th angle to the next, and the last
    from the greatest round to the least. Each is less than half a turn wide.
    """
    ordered = sorted(angles)
    out = []
    for k, start in enumerate(ordered):
        end = ordered[(k + 1) % len(ordered)]
        if (end - start) % (2.0 * math.pi) >= math.pi:
            raise ValueError('a wedge must be less than half a turn wide: %g to %g radians' % (start, end))
        out.append(clipped(mesh, [(_turning(start), 0.0), (_turning(end, -1.0), 0.0)]))
    return out


def _add(primitives: list[Primitive], source: Primitive, attributes: dict[str, np.ndarray], triangles: np.ndarray) -> None:
    """Add to ``primitives`` the ``triangles`` of ``source``, with only the vertices they use; nothing where there are none."""
    if not len(triangles):
        return
    used, indices = np.unique(triangles.ravel(), return_inverse=True)
    primitives.append(Primitive({name: values[used] for name, values in attributes.items()}, indices.astype('u4'),
                                material=len(primitives), extras=dict(source.extras)))


def _turning(angle: float, sign: float = 1.0) -> tuple[float, float, float]:
    """The normal of the half-plane at ``angle``, toward greater angles, or toward smaller ones with ``sign`` -1."""
    return (sign * math.cos(angle), 0.0, -sign * math.sin(angle))


def _cut(attributes: dict[str, np.ndarray], triangles: np.ndarray, normal: np.ndarray,
         offset: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The triangles on the kept side of one plane, and the attributes with the vertices the cut made added at the end."""
    distance = attributes['POSITION'].astype('f8') @ normal - offset
    distance[np.abs(distance) <= ON_PLANE] = 0.0
    corners = distance[triangles]
    outside = (corners < 0.0).any(axis=1)
    whole = triangles[~outside]
    crossing = triangles[outside & (corners > 0.0).any(axis=1)]
    if not len(crossing):
        return attributes, whole
    first = len(distance)
    edges: list[tuple[int, int, float]] = []
    made: dict[tuple[int, int], int] = {}

    def on_edge(a: int, b: int) -> int:
        """The vertex where the edge from ``a`` to ``b`` meets the plane, shared by the triangles that meet along it."""
        key = (min(a, b), max(a, b))
        if key not in made:
            low, high = key
            made[key] = first + len(edges)
            edges.append((low, high, float(distance[low] / (distance[low] - distance[high]))))
        return made[key]

    pieces: list[tuple[int, int, int]] = []
    for triangle in crossing.tolist():
        polygon: list[int] = []
        for k, a in enumerate(triangle):
            b = triangle[(k + 1) % 3]
            if distance[a] >= 0.0:
                polygon.append(a)
            if distance[a] * distance[b] < 0.0:
                polygon.append(on_edge(a, b))
        pieces.extend((polygon[0], polygon[k], polygon[k + 1]) for k in range(1, len(polygon) - 1))
    low = np.array([e[0] for e in edges], dtype='i8')
    high = np.array([e[1] for e in edges], dtype='i8')
    share = np.array([e[2] for e in edges], dtype='f8')[:, None]
    extended = {}
    for name, values in attributes.items():
        between = values[low] * (1.0 - share) + values[high] * share
        if name in ('NORMAL', 'TANGENT'):
            length = np.linalg.norm(between[:, :3], axis=1, keepdims=True)
            between[:, :3] /= np.where(length > 0.0, length, 1.0)
        extended[name] = np.concatenate([values, between.astype(values.dtype)])
    return extended, np.concatenate([whole, np.array(pieces, dtype='i8').reshape(-1, 3)])
