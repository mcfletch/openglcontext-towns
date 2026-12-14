"""Shapes the trades' props are made of beyond the furnishing kit's boxes and lathes: surfaces given by a function, tubes along a path, lumpy solids.

All of them draw into a :class:`~openglcontext_towns.frame.Frame` and wind every face outward, whatever order its corners were
computed in, so a shape can be given as points. A shape that is solid takes the point it surrounds (``centre``) and a
shape that is hollow (a basket, a bowl) takes a ``want`` function that says which side of a cell faces out.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, face, unit
from openglcontext_towns.rng import Stream
from openglcontext_towns.vecmath import cross

__all__ = ['ShapeFn', 'lathe', 'profile_arc', 'spindle', 'parametric', 'blob', 'tube', 'ring', 'frames_along', 'arc', 'smooth_path', 'lumpiness']

#: Maps ``(u, v)``, each 0 to 1, to a point: ``u`` runs round a closed shape or across an open one, ``v`` from one end to the other.
ShapeFn = Callable[[float, float], np.ndarray]


def _texture_coordinates(points: np.ndarray, scale: float) -> np.ndarray:
    """Texture coordinates (columns + 1, rows + 1, 2) that follow a grid of points, in tiles of ``scale`` metres.

    ``u`` is the distance along the longest line of the grid across its columns, shared by every row, and ``v`` the mean distance
    along the lines of the grid down its rows, so the picture keeps its proportions on the broad part of a rounded shape and draws
    out only toward a pole.
    """
    along_u = np.linalg.norm(np.diff(points, axis=0), axis=2)
    along_v = np.linalg.norm(np.diff(points, axis=1), axis=2)
    longest = int(np.argmax(along_u.sum(axis=0)))
    uvs = np.zeros(points.shape[:2] + (2,))
    uvs[1:, :, 0] = np.cumsum(along_u[:, longest] / scale)[:, None]
    uvs[:, 1:, 1] = np.cumsum(along_v.mean(axis=0) / scale)[None, :]
    return uvs


def _vertex_normals(points: np.ndarray) -> np.ndarray:
    """Unit normals for a grid of points (columns + 1, rows + 1, 3).

    Each vertex takes the area-weighted mean of the cells round it, and vertices at one position (the seam of a closed surface, a
    pole) share it, so the surface is shaded as one piece.
    """
    first = np.cross(points[1:, :-1] - points[:-1, :-1], points[1:, 1:] - points[:-1, :-1])
    second = np.cross(points[1:, 1:] - points[:-1, :-1], points[:-1, 1:] - points[:-1, :-1])
    cell = first + second
    total = np.zeros_like(points)
    for columns, rows in ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None)), (slice(None, -1), slice(1, None))):
        total[columns, rows] += cell
    keys = np.round(points.reshape(-1, 3) / 1e-7).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    summed = np.zeros((int(inverse.max()) + 1, 3))
    np.add.at(summed, inverse, total.reshape(-1, 3))
    shared = summed[inverse].reshape(points.shape)
    length = np.linalg.norm(shared, axis=2, keepdims=True)
    return np.where(length > 1e-14, shared / np.maximum(length, 1e-14), np.array([0.0, 1.0, 0.0]))


def _emit(f: Frame, material: str, points: np.ndarray, normals: np.ndarray | None, wanted: np.ndarray, mapping: str = 'surface') -> None:
    """Draw a grid of points as one smooth surface facing along ``wanted`` (one direction for each cell).

    The grid is turned over when most of its cells face against ``wanted``. Without ``normals`` they come from the grid. The picture
    follows the surface by distance (``surface``), is laid on it from above (``top``), or follows the surface and is laid from
    above where it faces within 52 degrees of up, changing over the 8 degrees beyond (``blend``), which keeps a solid's crown from drawing the picture out round its pole.
    """
    # both triangles of a cell, so a cell with one empty triangle at a pole still says which way it faces
    geometric = (np.cross(points[1:, :-1] - points[:-1, :-1], points[1:, 1:] - points[:-1, :-1])
                 + np.cross(points[1:, 1:] - points[:-1, :-1], points[:-1, 1:] - points[:-1, :-1]))
    if float(np.einsum('ijk,ijk->', geometric, wanted)) < 0.0:
        points = points[::-1]
        normals = None if normals is None else normals[::-1]
    scale = f.mesh.materials[material].scale
    uvs = _texture_coordinates(points, scale)
    shading = _vertex_normals(points) if normals is None else normals
    if mapping != 'surface':
        top = points[..., [0, 2]] / scale
        if mapping == 'blend':
            weight = np.clip((shading[..., 1] - 0.5) / 0.12, 0.0, 1.0)
        else:
            weight = np.ones(points.shape[:2])
        weight = weight * weight * (3.0 - 2.0 * weight)
        uvs = uvs + (top - uvs) * weight[..., None]
    f.mesh.surface(material, f.origin + points @ f.rotation.T, shading @ f.rotation.T, uvs, skip_empty=True)


def parametric(f: Frame, material: str, shape: ShapeFn, columns: int, rows: int, *, centre: Point | None = None,
               want: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, closed: bool = True, mapping: str = 'surface') -> None:
    """A surface of ``columns`` by ``rows`` cells over ``shape``, shaded smoothly; ``mapping`` says how the picture lies on it (see :func:`_emit`).

    ``closed`` joins the last column to the first. The surface faces away from ``centre`` for a solid, or the way
    ``want(centroid, normal)`` says (it returns the direction wanted) for a surface with no inside to point away from; the
    side most cells face is the side the whole surface faces. A cell whose corners meet at a pole is one triangle.
    """
    points = np.array([[shape((i % columns) / columns if closed else i / columns, j / rows) for j in range(rows + 1)] for i in range(columns + 1)], dtype='f8')
    cells = (points[:-1, :-1] + points[1:, :-1] + points[1:, 1:] + points[:-1, 1:]) / 4.0
    geometric = np.cross(points[1:, :-1] - points[:-1, :-1], points[:-1, 1:] - points[:-1, :-1])
    if want is not None:
        wanted = np.array([[want(cells[i, j], geometric[i, j]) for j in range(rows)] for i in range(columns)])
    elif centre is not None:
        wanted = cells - np.asarray(centre, dtype='f8')
    else:
        wanted = geometric
    _emit(f, material, points, None, wanted, mapping)


def lumpiness(stream: Stream, amount: float, *, terms: int = 4) -> Callable[[float, float], float]:
    """A smooth bumpy function of ``(u, v)`` returning a factor near 1, varying by about ``amount``.

    It is periodic in ``u`` and does not depend on ``u`` at ``v`` = 0 and 1, so the ends of a solid it shapes stay points.
    """
    waves = [(stream.integer(1, 4), stream.integer(1, 3), stream.uniform(0.0, 2 * math.pi), stream.uniform(0.0, 2 * math.pi),
              stream.uniform(0.4, 1.0)) for _ in range(terms)]

    def bump(u: float, v: float) -> float:
        total = sum(a * math.sin(2 * math.pi * m * u + p) * math.sin(math.pi * v) * math.sin(math.pi * n * v + q) for m, n, p, q, a in waves)
        total += math.sin(math.pi * v * 1.5 + waves[0][2])
        return 1.0 + amount * total / terms * 2.0

    return bump


def blob(f: Frame, material: str, centre: Point, radii: Point, *, columns: int = 10, rows: int = 6, stream: Stream | None = None,
         lump: float = 0.0, flat: float = 0.0, base: float | None = None, turn: float = 0.0,
         pinch: Callable[[float], float] | None = None) -> None:
    """A solid ellipsoid of half-sizes ``radii`` about ``centre``, optionally lumpy.

    ``lump`` is how far (a fraction of the radius) a seeded bumpiness moves the surface. ``flat`` cuts the underside flat, removing
    that fraction of the height from the bottom; ``base`` then sets the height of the flat, and the ellipsoid's centre is moved to
    suit, so a loaf lies on a table at ``base=0`` whatever its ``flat``. ``turn`` is a rotation about y in radians; ``pinch(v)`` scales
    the radius along the height (``v`` 0 at the base and 1 at the crown).
    """
    c = np.asarray(centre, dtype='f8')
    rx, ry, rz = (float(r) for r in radii)
    if base is not None:
        c = c.copy()
        c[1] = base + ry * (1.0 - 2.0 * flat)
    bump = lumpiness(stream, lump) if stream is not None and lump > 0.0 else (lambda u, v: 1.0)
    cs, sn = math.cos(turn), math.sin(turn)

    def shape(u: float, v: float) -> np.ndarray:
        phi = math.pi * v
        theta = 2 * math.pi * u
        scale = bump(u, v) * (pinch(v) if pinch is not None else 1.0)
        y = -math.cos(phi)
        if flat and y < -1.0 + 2.0 * flat:
            y = -1.0 + 2.0 * flat
        ring_radius = math.sin(phi) * scale
        x, z = ring_radius * math.cos(theta) * rx, ring_radius * math.sin(theta) * rz
        return c + np.array([x * cs + z * sn, y * ry * scale, -x * sn + z * cs])

    parametric(f, material, shape, columns, rows, centre=c, mapping='blend')


def spindle(f: Frame, material: str, centre: Point, half: Point, *, power: float = 0.55, flat: float = 0.0, base: float | None = None, columns: int = 12,
            rows: int = 8, stream: Stream | None = None, lump: float = 0.0, turn: float = 0.0) -> None:
    """A solid longer than it is wide, its ends blunt points: a long loaf, a sausage, a fish's body, a cheese roll.

    ``half`` is the half-length along x, half-height and half-depth about ``centre``. ``power`` shapes the ends (0.5 is an
    ellipse, lower is blunter). ``flat`` and ``base`` cut the underside flat at a height, as for :func:`blob`. ``turn`` rotates about y.
    """
    c = np.asarray(centre, dtype='f8')
    a, b, d = (float(v) for v in half)
    if base is not None:
        c = c.copy()
        c[1] = base + b * (1.0 - 2.0 * flat)
    bump = lumpiness(stream, lump) if stream is not None and lump > 0.0 else (lambda u, v: 1.0)
    cs, sn = math.cos(turn), math.sin(turn)

    def shape(u: float, v: float) -> np.ndarray:
        t = math.pi * v
        ring_radius = math.sin(t) ** power * bump(u, v)
        theta = 2 * math.pi * u
        y = math.sin(theta)
        if flat and y < -1.0 + 2.0 * flat:
            y = -1.0 + 2.0 * flat
        x, z = -a * math.cos(t), math.cos(theta) * d * ring_radius
        return c + np.array([x * cs + z * sn, y * b * ring_radius, -x * sn + z * cs])

    parametric(f, material, shape, columns, rows, centre=c, mapping='blend')


def profile_arc(radius_x: float, radius_y: float, start: float, end: float, steps: int, *, x0: float = 0.0, y0: float = 0.0) -> list[tuple[float, float]]:
    """Points ``(radius, height)`` along an elliptical arc for a :func:`lathe` profile, from angle ``start`` to ``end`` in radians.

    The angle runs from the horizontal axis at 0 to straight up at pi / 2; the arc is centred on ``(x0, y0)``. A dome is
    ``profile_arc(r, h, 0, pi / 2, 8)`` and a bowl's belly runs from ``-pi / 2`` to 0.
    """
    return [(x0 + radius_x * math.cos(start + (end - start) * k / steps), y0 + radius_y * math.sin(start + (end - start) * k / steps)) for k in range(steps + 1)]


def lathe(f: Frame, material: str, base: Point, profile: Sequence[tuple[float, float]], columns: int = 12, *, materials: Sequence[str] | None = None,
          crease: float = 40.0, turn: float = 0.0) -> None:
    """A smooth surface of revolution about the vertical axis through ``base``: a pot, a candle, a dome, a barrel.

    ``profile`` is ``(radius, height)`` points, heights measured up from ``base``, with the outside on the right of the direction of
    travel: up the outside of a pot, in across the rim, down the inside. ``materials`` names the material of each segment between
    two points. A corner that turns more than ``crease`` degrees, and a change of material, starts a new surface, so a rim stays
    sharp while a belly is shaded round. A point at radius 0 is a pole. ``turn`` rotates the columns about the axis, so the seam
    can be put at the back.
    """
    b = np.asarray(base, dtype='f8')
    count = len(profile)
    names = [material] * (count - 1) if materials is None else list(materials)
    steps = [np.array(profile[k + 1], dtype='f8') - np.array(profile[k], dtype='f8') for k in range(count - 1)]
    breaks = [0]
    for k in range(1, count - 1):
        a, c = steps[k - 1], steps[k]
        cosine = float(np.dot(a, c) / max(float(np.linalg.norm(a) * np.linalg.norm(c)), 1e-12))
        if names[k - 1] != names[k] or math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) > crease:
            breaks.append(k)
    breaks.append(count - 1)
    angles = [turn + 2 * math.pi * i / columns for i in range(columns + 1)]
    for start, end in zip(breaks, breaks[1:], strict=False):
        run = profile[start:end + 1]
        grid = np.array([[b + np.array([r * math.cos(a), h, r * math.sin(a)]) for r, h in run] for a in angles])
        wanted = np.zeros((columns, len(run) - 1, 3))
        for j in range(len(run) - 1):
            dr, dh = steps[start + j]
            for i in range(columns):
                mid = (angles[i] + angles[i + 1]) / 2
                wanted[i, j] = np.array([math.cos(mid) * dh, -dr, math.sin(mid) * dh])
        _emit(f, names[start], grid, None, wanted)


def frames_along(points: Sequence[Point], up: Point = (0.0, 1.0, 0.0)) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A (tangent, side, normal) frame at each point of a path, carried along it so it turns as little as it can."""
    p = [np.asarray(q, dtype='f8') for q in points]
    out = []
    reference = unit(up)
    for i, here in enumerate(p):
        before = here - p[i - 1] if i > 0 else p[1] - here
        after = p[i + 1] - here if i + 1 < len(p) else here - p[i - 1]
        t = unit(unit(before) + unit(after))
        if abs(float(np.dot(reference, t))) > 0.95:
            reference = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        side = unit(cross(t, reference))
        normal = cross(side, t)
        reference = normal
        out.append((t, side, normal))
    return out


def tube(f: Frame, material: str, points: Sequence[Point], radius: float | Sequence[float], sides: int = 6, *, caps: bool = True, closed: bool = False,
         squash: float = 1.0, up: Point = (0.0, 1.0, 0.0)) -> None:
    """A smooth tube of ``radius`` along the path ``points`` (a rope, a sausage link, a tong's arm, a candle wick); ``closed`` joins the ends.

    ``radius`` is one figure or one for each point. ``squash`` is the thickness along the frame's normal over the width, for a flat
    strap. ``caps`` closes an open tube's two ends flat. The material's picture runs round and along the tube by distance.
    """
    p = [np.asarray(q, dtype='f8') for q in points]
    n = len(p)
    radii = [float(radius)] * n if isinstance(radius, int | float) else [float(r) for r in radius]
    frames = frames_along(p, up)
    angles = [2 * math.pi * k / sides for k in range(sides + 1)]
    path = p + [p[0]] if closed else p
    path_radii = radii + [radii[0]] if closed else radii
    path_frames = frames + [frames[0]] if closed else frames
    grid = np.zeros((sides + 1, len(path), 3))
    radial = np.zeros_like(grid)
    for i, (centre, r, (_t, side, normal)) in enumerate(zip(path, path_radii, path_frames, strict=True)):
        for k, a in enumerate(angles):
            grid[k, i] = centre + (side * math.cos(a) + normal * math.sin(a) * squash) * r
            radial[k, i] = unit(side * math.cos(a) + normal * math.sin(a) / max(squash, 1e-3))
    middle = np.array([[path[i] for i in range(len(path))]] * sides)
    wanted = (grid[:-1, :-1] + grid[1:, 1:]) / 2.0 - middle[:, :-1]
    _emit(f, material, grid, radial, wanted)
    if caps and not closed:
        for index, direction in ((0, p[0] - p[1]), (n - 1, p[-1] - p[-2])):
            face(f, material, [grid[k, index] for k in range(sides)], direction)


def arc(centre: Point, radius: float, start: float, end: float, steps: int, *, plane: str = 'xy', depth: float = 0.0) -> list[np.ndarray]:
    """Points on a circular arc of ``radius`` about ``centre`` from angle ``start`` to ``end`` (radians), in the plane ``xy``, ``xz`` or ``yz``."""
    c = np.asarray(centre, dtype='f8')
    out = []
    for k in range(steps + 1):
        a = start + (end - start) * k / steps
        u, v = radius * math.cos(a), radius * math.sin(a)
        if plane == 'xy':
            out.append(c + np.array([u, v, depth]))
        elif plane == 'xz':
            out.append(c + np.array([u, depth, v]))
        else:
            out.append(c + np.array([depth, u, v]))
    return out


def ring(f: Frame, material: str, centre: Point, major: float, minor: float, *, axis: str = 'z', sides: int = 6, segments: int = 14) -> None:
    """A torus of centreline radius ``major`` and tube radius ``minor`` about ``centre`` with its hole along ``axis`` (``x``, ``y`` or ``z``)."""
    plane = {'x': 'yz', 'y': 'xz', 'z': 'xy'}[axis]
    pts = arc(centre, major, 0.0, 2 * math.pi * (1 - 1 / segments), segments - 1, plane=plane)
    tube(f, material, pts, minor, sides, closed=True, up={'x': (1.0, 0.0, 0.0), 'y': (0.0, 1.0, 0.0), 'z': (0.0, 0.0, 1.0)}[axis])


def smooth_path(points: Sequence[Point], steps: int = 4) -> list[np.ndarray]:
    """A Catmull-Rom curve through ``points``, ``steps`` samples between each pair; the ends are kept."""
    p = [np.asarray(q, dtype='f8') for q in points]
    if len(p) < 3:
        return p
    padded = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    out = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        for s in range(steps):
            t = s / steps
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-1])
    return out
