"""Mouldings and the pieces that join things: a section swept along a path, with the profiles a timber building is trimmed in.

A moulding is a profile (a polyline of ``(out, along)`` offsets from a surface) swept along a path of points. ``out`` is
the distance from the surface along the path's normal and ``along`` the distance across the surface, along the direction
``m`` given for the path; a skirting runs along a wall with ``out`` into the room and ``along`` up it, a cornice has
negative ``along`` and hangs from the ceiling, an architrave runs round an opening with ``along`` away from the opening. The
profile starts and ends on the surface; the faces drawn are the ones the room sees.

:func:`line`, :func:`ring`, :func:`loop` and :func:`opening` put a profile on a straight wall, a round one, a closed outline and
round an opening. :func:`corbel` and :func:`knee_brace` are what carry a beam or a gallery from a wall or a post.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import polar
from openglcontext_towns.parts import WallFrame

__all__ = ['Profile', 'sweep', 'line', 'ring', 'loop', 'opening', 'corbel', 'knee_brace', 'cove', 'SKIRTING', 'CORNICE', 'DADO_RAIL', 'ARCHITRAVE',
           'BEAD', 'TORUS', 'RAIL_CAP', 'NOSING', 'PLINTH', 'STRING_COURSE', 'FASCIA', 'CROWN']

#: ``(out, along)`` points from the surface, out and back to it.
Profile = Sequence[tuple[float, float]]
#: A point or direction in three dimensions.
Point = Sequence[float] | np.ndarray


def cove(depth: float, height: float, steps: int = 4) -> list[tuple[float, float]]:
    """The points of a quarter circle's cove from the surface at the top to the ceiling-side edge: ``depth`` out, ``height`` down."""
    return [(depth * math.sin(0.5 * math.pi * k / steps), -height * (1.0 - math.cos(0.5 * math.pi * k / steps))) for k in range(steps + 1)]


#: A board along the foot of a wall, with a bevelled top.
SKIRTING: Profile = [(0.0, 0.0), (0.035, 0.0), (0.035, 0.2), (0.02, 0.225), (0.0, 0.225)]
#: A crown moulding where a wall meets a ceiling: a cove under a fillet; ``along`` is negative, down from the ceiling.
CORNICE: Profile = [(0.0, 0.0), (0.2, 0.0), (0.2, -0.025), (0.17, -0.06), (0.12, -0.11), (0.07, -0.16), (0.04, -0.2), (0.0, -0.2)]
#: A heavier cornice for the eaves of the room: a plain board, a cove and a drip.
CROWN: Profile = [(0.0, 0.0), (0.3, 0.0), (0.3, -0.04), (0.26, -0.07), (0.26, -0.11), (0.2, -0.15), (0.13, -0.2), (0.08, -0.26), (0.05, -0.3), (0.05, -0.32),
                  (0.0, -0.32)]
#: A rail at the height of a chair back, rounded on top.
DADO_RAIL: Profile = [(0.0, 0.0), (0.05, 0.0), (0.055, 0.015), (0.05, 0.035), (0.035, 0.05), (0.0, 0.05)]
#: The casing of a door or window: a flat band with a bead on its inner edge, ``along`` away from the opening.
ARCHITRAVE: Profile = [(0.0, 0.0), (0.012, 0.0), (0.03, 0.012), (0.03, 0.026), (0.018, 0.03), (0.04, 0.03), (0.045, 0.1), (0.04, 0.14), (0.0, 0.14)]
#: A half-round bead.
BEAD: Profile = [(0.0, 0.0), (0.012, 0.004), (0.018, 0.012), (0.012, 0.02), (0.0, 0.024)]
#: The roll at the foot of a column.
TORUS: Profile = [(0.0, 0.0), (0.04, 0.0), (0.07, 0.015), (0.08, 0.04), (0.07, 0.065), (0.04, 0.08), (0.0, 0.08)]
#: The cap of a gallery rail: a flat board with rounded edges.
RAIL_CAP: Profile = [(-0.07, 0.0), (0.07, 0.0), (0.085, 0.02), (0.085, 0.045), (0.06, 0.065), (-0.06, 0.065), (-0.085, 0.045), (-0.085, 0.02)]
#: The nosing of a counter or a stair tread: a rounded front edge.
NOSING: Profile = [(0.0, 0.0), (0.05, 0.0), (0.07, 0.015), (0.07, 0.035), (0.05, 0.05), (0.0, 0.05)]
#: The cap of a plinth: a splay from a wide course to a narrow one.
PLINTH: Profile = [(0.0, 0.0), (0.16, 0.0), (0.16, 0.1), (0.1, 0.2), (0.0, 0.2)]
#: A stone string course that carries a timber stage: a corbelled cove.
STRING_COURSE: Profile = [(0.0, 0.0), (0.12, 0.0), (0.2, 0.1), (0.24, 0.2), (0.24, 0.3), (0.12, 0.3), (0.0, 0.3)]
#: The fascia and drip of an eave.
FASCIA: Profile = [(0.0, 0.0), (0.04, 0.0), (0.04, 0.2), (0.07, 0.23), (0.07, 0.26), (0.0, 0.26)]


def _unit(v: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(v))
    return v / length if length > 1e-12 else v


def sweep(frame: Frame, material: str, points: Sequence[np.ndarray], normals: Sequence[np.ndarray], along: Sequence[np.ndarray], profile: Profile, *,
          closed: bool = False, scale: float | None = None) -> None:
    """Sweep ``profile`` along ``points``.

    At each point ``normals`` give the direction ``out`` goes and ``along`` the vector one unit of ``along`` is (a unit
    vector for a straight run, a longer one at a mitred corner). The faces are wound to look away from the section's inside.
    """
    count = len(points)
    if count < 2:
        return
    mat_scale = scale if scale is not None else frame.mesh.materials[material].scale
    pts = [np.asarray(p, dtype='f8') for p in points]
    ns = [np.asarray(n, dtype='f8') for n in normals]
    ms = [np.asarray(m, dtype='f8') for m in along]

    def at(index: int, k: int) -> np.ndarray:
        out, up = profile[k]
        return pts[index] + ns[index] * out + ms[index] * up

    centroid0 = np.mean([at(0, k) for k in range(len(profile))], axis=0)
    segments = count if closed else count - 1
    lengths = [float(np.linalg.norm(pts[(i + 1) % count] - pts[i])) for i in range(segments)]
    edge_lengths = [math.hypot(profile[k + 1][0] - profile[k][0], profile[k + 1][1] - profile[k][1]) for k in range(len(profile) - 1)]
    flips = []
    for k in range(len(profile) - 1):
        a, b = at(0, k), at(0, k + 1)
        c = pts[1 % count] - pts[0]
        normal = np.cross(c, b - a)
        middle = (a + b) / 2.0
        flips.append(float(np.dot(normal, middle - centroid0)) < 0.0)
    run = 0.0
    for i in range(segments):
        j = (i + 1) % count
        u0, u1 = run / mat_scale, (run + lengths[i]) / mat_scale
        run += lengths[i]
        v = 0.0
        for k in range(len(profile) - 1):
            v0, v1 = v / mat_scale, (v + edge_lengths[k]) / mat_scale
            v += edge_lengths[k]
            if edge_lengths[k] < 1e-6 or lengths[i] < 1e-6:
                continue
            p00, p10, p11, p01 = at(i, k), at(j, k), at(j, k + 1), at(i, k + 1)
            if flips[k]:
                frame.quad(material, p00, p01, p11, p10, uv=[(u0, v0), (u0, v1), (u1, v1), (u1, v0)])
            else:
                frame.quad(material, p00, p10, p11, p01, uv=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)])


def line(frame: Frame, material: str, a: Point, b: Point, profile: Profile, toward: Point, up: Point = (0.0, 1.0, 0.0)) -> None:
    """Sweep ``profile`` along the straight run from ``a`` to ``b`` on a wall that faces ``toward``; ``along`` is ``up``."""
    n, m = _unit(np.asarray(toward, dtype='f8')), _unit(np.asarray(up, dtype='f8'))
    sweep(frame, material, [np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')], [n, n], [m, m], profile)


def ring(frame: Frame, material: str, radius: float, y: float, profile: Profile, *, a0: float = 0.0, a1: float = 2.0 * math.pi,
         step: float = math.radians(4.0), inward: bool = True) -> None:
    """Sweep ``profile`` round a circle of ``radius`` at height ``y``; ``out`` goes toward the axis where ``inward`` and away from it otherwise."""
    count = max(1, math.ceil((a1 - a0) / step))
    angles = [a0 + (a1 - a0) * k / count for k in range(count + 1)]
    points = [polar(radius, a, y) for a in angles]
    sign = -1.0 if inward else 1.0
    normals = [sign * polar(1.0, a, 0.0) for a in angles]
    up = np.array([0.0, 1.0, 0.0])
    full = abs((a1 - a0) - 2.0 * math.pi) < 1e-6
    if full:
        points, normals = points[:-1], normals[:-1]
    sweep(frame, material, points, normals, [up] * len(points), profile, closed=full)


def loop(frame: Frame, material: str, outline: Sequence[tuple[float, float]], y: float, profile: Profile, *, outward: bool = True,
         skip: object = None) -> None:
    """Sweep ``profile`` along a clockwise outline of ``(x, z)`` points (see :func:`~openglcontext_towns.heroes.masonry.rounded_loop`).

    ``outward`` puts ``out`` away from the inside of the outline. A segment is left out where ``skip(x, z)`` is true of its middle.
    """
    count = len(outline)
    up = np.array([0.0, 1.0, 0.0])
    pts = [np.array([x, y, z]) for x, z in outline]
    for i in range(count):
        j = (i + 1) % count
        mid = (pts[i] + pts[j]) / 2.0
        if callable(skip) and skip(mid[0], mid[2]):
            continue
        prev, nxt = pts[(i - 1) % count], pts[(j + 1) % count]
        n_i = _unit(np.cross(pts[j] - prev, up))
        n_j = _unit(np.cross(nxt - pts[i], up))
        if not outward:
            n_i, n_j = -n_i, -n_j
        sweep(frame, material, [pts[i], pts[j]], [n_i, n_j], [up, up], profile)


def opening(frame: Frame, material: str, wall: WallFrame, s0: float, t0: float, s1: float, t1: float, profile: Profile, *, offset: float = 0.0,
            sill: bool = True) -> None:
    """Case the rectangle ``s0, t0`` to ``s1, t1`` of a wall with ``profile``, ``along`` going away from the opening, the corners mitred.

    ``sill`` False leaves the bottom run out, for a door.
    """
    corners = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)]
    signs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    points = [wall.at(s, t, offset) for s, t in corners]
    normals = [wall.normal] * 4
    along = [sx * wall.right + sy * wall.up for sx, sy in signs]
    if sill:
        sweep(frame, material, points, normals, along, profile, closed=True)
    else:
        # up the left jamb, across the head, down the right jamb; the feet of the jambs are square to the floor
        sweep(frame, material, [points[0], points[3], points[2], points[1]], normals, [-wall.right, along[3], along[2], wall.right], profile)


def corbel(frame: Frame, material: str, origin: Point, toward: Point, width: float, drop: float, reach: float, *, steps: int = 3,
          carved: str | None = None) -> None:
    """A stepped bracket on a wall: its top at ``origin`` and ``reach`` out along ``toward``, narrowing to the foot ``drop`` below in ``steps`` courses.

    ``carved`` is a material drawn as a face strip on the front of the lowest course.
    """
    n = _unit(np.asarray(toward, dtype='f8'))
    side = _unit(np.cross(n, np.array([0.0, 1.0, 0.0])))
    axes = np.stack([side, np.array([0.0, 1.0, 0.0]), n])
    o = np.asarray(origin, dtype='f8')
    for k in range(steps):
        out = reach * (steps - k) / steps
        h = drop / steps
        w = width * (1.0 - 0.1 * (steps - 1 - k))
        base = o - side * w / 2 - np.array([0.0, drop * (k + 1) / steps, 0.0])
        frame.box(material, base, axes, (w, h, out), long_axis=2)
    if carved:
        base = o - side * width * 0.4 - np.array([0.0, drop, 0.0]) + n * (reach / steps + 0.002)
        frame.box(carved, base, axes, (width * 0.8, min(drop / steps, 0.12), 0.01), faces='Z')


def knee_brace(frame: Frame, material: str, post: Point, beam: Point, width: float, depth: float, up: Point = (0.0, 1.0, 0.0)) -> None:
    """A diagonal brace from a post (below) up to the beam it carries (above), with a small foot block at each end."""
    a, b = np.asarray(post, dtype='f8'), np.asarray(beam, dtype='f8')
    along = _unit(b - a)
    n = _unit(np.cross(along, np.asarray(up, dtype='f8')))
    across = _unit(np.cross(along, n))
    axes = np.stack([along, across, n])
    length = float(np.linalg.norm(b - a))
    frame.box(material, a - across * depth / 2 - n * width / 2, axes, (length, depth, width), long_axis=0)
    for end in (a, b):
        frame.box(material, end - np.array([0.06, 0.06, 0.06]), np.eye(3), (0.12, 0.12, 0.12))
