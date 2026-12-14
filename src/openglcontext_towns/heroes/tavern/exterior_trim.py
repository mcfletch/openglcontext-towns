"""Mouldings, brackets and ironwork for the outside of the Wyvern's Nest.

The pieces here are the ones that join one part of the building to another: a stone course under a timber stage, a casing
round a window, a bracket under a beam, a strap on a door, a quoin at a corner. :func:`moulding` sweeps a convex or notched
profile along a path and closes its open ends. Profiles are ``(out, along)`` offsets from the surface, as in
:mod:`openglcontext_towns.heroes.trim`.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.masonry import TAU, polar
from openglcontext_towns.heroes.trim import Profile
from openglcontext_towns.parts import Opening, WallFrame, beam

__all__ = [
    'UP', 'CASING', 'SILL', 'LINTEL', 'DRIP', 'PLINTH_CAP', 'PLINTH_BASE', 'GUTTER', 'SURROUND', 'SIGN_FRAME', 'LABEL', 'CAPITAL', 'FOOT',
    'tangent_of', 'radial_of', 'stand', 'slope_stand', 'moulding', 'run', 'arc_run', 'path_run', 'spans_outside', 'carved_quad', 'carved_ring',
    'case', 'iron_bar', 'studs', 'pipe', 'bracket', 'quoins', 'quoin_corner', 'casement', 'strap_hinge', 'cresset', 'finial', 'scroll', 'spike',
]

#: A point or direction: a coordinate sequence or an array.
Vec = Sequence[float] | np.ndarray

UP = np.array([0.0, 1.0, 0.0])

#: The casing of a window: a bead on the inner edge and a broad flat band, ``along`` away from the opening.
CASING: Profile = [(0.0, 0.0), (0.025, 0.0), (0.05, 0.025), (0.05, 0.05), (0.075, 0.06), (0.075, 0.15), (0.05, 0.18), (0.0, 0.18)]
#: A stone or timber sill under a window, ``along`` negative (down) from the opening's foot: a sloped top, a lip and a drip bevel.
SILL: Profile = [(0.0, 0.0), (0.15, -0.025), (0.16, -0.05), (0.16, -0.08), (0.11, -0.115), (0.0, -0.115)]
#: A moulded lintel over an opening, ``along`` up from the head: a flat soffit, a fillet and a cove.
LINTEL: Profile = [(0.0, 0.0), (0.13, 0.0), (0.13, 0.05), (0.1, 0.1), (0.1, 0.15), (0.06, 0.2), (0.0, 0.2)]
#: A plain stone drip course: a flat underside and a bevelled top.
DRIP: Profile = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.05), (0.06, 0.09), (0.0, 0.09)]
#: The cap of a plinth, from the wide course below up to the wall: a drip lip at the foot and a splay.
PLINTH_CAP: Profile = [(0.0, 0.0), (0.23, 0.0), (0.23, 0.035), (0.15, 0.1), (0.07, 0.16), (0.0, 0.2)]
#: A plinth for a straight wall: upright, then splayed at the top.
PLINTH_BASE: Profile = [(0.0, 0.0), (0.14, 0.0), (0.14, 0.32), (0.09, 0.42), (0.0, 0.46)]
#: A gutter: a half-round roll on a fascia.
GUTTER: Profile = [(0.0, 0.0), (0.08, 0.0), (0.14, 0.04), (0.16, 0.09), (0.14, 0.14), (0.08, 0.17), (0.0, 0.17)]
#: The dressing of a stone window or door: a chamfered flat band, ``along`` away from the opening.
SURROUND: Profile = [(0.0, 0.0), (0.03, 0.0), (0.06, 0.03), (0.06, 0.14), (0.0, 0.15)]
#: The frame of a painted sign.
SIGN_FRAME: Profile = [(0.0, 0.0), (0.02, 0.0), (0.035, 0.015), (0.035, 0.05), (0.0, 0.055)]
#: A hood moulding over an arch, ``along`` away from the opening.
LABEL: Profile = [(0.0, 0.0), (0.07, 0.0), (0.1, 0.03), (0.1, 0.07), (0.06, 0.11), (0.0, 0.12)]
#: The cap of a pier under its abacus, ``along`` down from the abacus: a cove.
CAPITAL: Profile = [(0.0, 0.0), (0.1, 0.0), (0.1, -0.03), (0.075, -0.075), (0.04, -0.12), (0.0, -0.14)]
#: The foot of a pier: a torus and a splay, ``along`` up from the ground.
FOOT: Profile = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.05), (0.07, 0.11), (0.03, 0.16), (0.0, 0.17)]


def tangent_of(angle: float) -> np.ndarray:
    """The horizontal direction along the circle at ``angle``, the way the angle grows."""
    return np.array([math.cos(angle), 0.0, -math.sin(angle)])


def radial_of(angle: float) -> np.ndarray:
    """The horizontal direction away from the axis at ``angle``."""
    return np.array([math.sin(angle), 0.0, math.cos(angle)])


def stand(angle: float, radius: float, y: float = 0.0) -> WallFrame:
    """A flat wall facing outward at ``angle``, touching the circle of ``radius`` at height ``y``; ``s`` runs along the angle."""
    return WallFrame(polar(radius, angle, y), tangent_of(angle))


def slope_stand(angle: float, radius: float, y: float, batter: float) -> WallFrame:
    """Like :func:`stand` for a face that leans in ``batter`` metres for every metre of height."""
    up = (UP - batter * radial_of(angle))
    return WallFrame(polar(radius, angle, y), tangent_of(angle), up)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def moulding(frame: Frame, material: str, points: Sequence[np.ndarray], normals: Sequence[np.ndarray], along: Sequence[np.ndarray], profile: Profile,
             *, closed: bool = False, caps: bool | tuple[bool, bool] = True) -> None:
    """Sweep ``profile`` along ``points``: ``normals`` give where ``out`` goes and ``along`` where ``along`` goes at each point.

    The faces look away from the section's inside whatever its shape, and an open run has its two ends closed.
    """
    count = len(points)
    if count < 2:
        return
    scale = frame.mesh.materials[material].scale
    pts = [np.asarray(p, dtype='f8') for p in points]
    ns = [np.asarray(n, dtype='f8') for n in normals]
    ms = [np.asarray(m, dtype='f8') for m in along]
    area = sum(profile[k][0] * profile[(k + 1) % len(profile)][1] - profile[(k + 1) % len(profile)][0] * profile[k][1] for k in range(len(profile)))
    sign = 1.0 if area > 0 else -1.0

    def at(index: int, k: int) -> np.ndarray:
        out, up = profile[k]
        return pts[index] + ns[index] * out + ms[index] * up

    segments = count if closed else count - 1
    lengths = [float(np.linalg.norm(pts[(i + 1) % count] - pts[i])) for i in range(segments)]
    edge_lengths = [math.hypot(profile[k + 1][0] - profile[k][0], profile[k + 1][1] - profile[k][1]) for k in range(len(profile) - 1)]
    # which way each profile edge must be wound to face out of the section, read at the first point
    flips = []
    travel = _unit(pts[1 % count] - pts[0])
    out0, along0 = _unit(ns[0]), _unit(ms[0] - travel * float(np.dot(ms[0], travel)))
    for k in range(len(profile) - 1):
        de, da = profile[k + 1][0] - profile[k][0], profile[k + 1][1] - profile[k][1]
        outward = sign * (out0 * da - along0 * de)
        edge = out0 * de + along0 * da
        flips.append(float(np.dot(np.cross(travel, edge), outward)) < 0.0)
    run_length = 0.0
    for i in range(segments):
        j = (i + 1) % count
        u0, u1 = run_length / scale, (run_length + lengths[i]) / scale
        run_length += lengths[i]
        v = 0.0
        for k in range(len(profile) - 1):
            v0, v1 = v / scale, (v + edge_lengths[k]) / scale
            v += edge_lengths[k]
            if edge_lengths[k] < 1e-6 or lengths[i] < 1e-6:
                continue
            p00, p10, p11, p01 = at(i, k), at(j, k), at(j, k + 1), at(i, k + 1)
            if flips[k]:
                frame.quad(material, p00, p01, p11, p10, uv=[(u0, v0), (u0, v1), (u1, v1), (u1, v0)])
            else:
                frame.quad(material, p00, p10, p11, p01, uv=[(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
    if closed:
        return
    wanted = (caps, caps) if isinstance(caps, bool) else caps
    for wish, (index, direction) in zip(wanted, ((0, _unit(pts[0] - pts[1])), (count - 1, _unit(pts[-1] - pts[-2])))):
        if not wish:
            continue
        poly = [at(index, k) for k in range(len(profile))]
        normal = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        if float(np.dot(normal, direction)) < 0.0:
            poly = poly[::-1]
        frame.polygon(material, poly)


def run(frame: Frame, material: str, a: Vec, b: Vec, profile: Profile, toward: Vec,
        up: Vec = UP) -> None:
    """A moulding along the straight run from ``a`` to ``b`` on a wall that faces ``toward``; ``along`` is ``up``."""
    n, m = _unit(np.asarray(toward, dtype='f8')), _unit(np.asarray(up, dtype='f8'))
    moulding(frame, material, [np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8')], [n, n], [m, m], profile)


def arc_run(frame: Frame, material: str, radius: float, y: float, profile: Profile, *, a0: float = 0.0, a1: float = TAU,
            step: float = math.radians(4.0), inward: bool = False, ends: bool = True) -> None:
    """A moulding round the circle of ``radius`` at ``y`` from ``a0`` to ``a1``; ``out`` is away from the axis unless ``inward``."""
    full = abs((a1 - a0) - TAU) < 1e-6
    count = max(1, math.ceil((a1 - a0) / step))
    angles = [a0 + (a1 - a0) * k / count for k in range(count + (0 if full else 1))]
    sign = -1.0 if inward else 1.0
    moulding(frame, material, [polar(radius, a, y) for a in angles], [sign * radial_of(a) for a in angles], [UP] * len(angles), profile,
             closed=full, caps=ends)


def path_run(frame: Frame, material: str, outline: Sequence[tuple[float, float]], y: float, profile: Profile, *, closed: bool = False,
             skip: object = None) -> None:
    """A moulding along ``outline`` ((x, z) points, clockwise seen from above) with its corners mitred; ``out`` is away from the inside.

    ``skip(x, z)`` is true of a segment's middle that is left out. The ends of the run, and the ends beside a skipped segment, are closed.
    """
    count = len(outline)
    pts = [np.array([x, y, z]) for x, z in outline]
    dirs = [_unit(pts[(i + 1) % count] - pts[i]) for i in range(count)]
    norms = [np.cross(d, UP) for d in dirs]

    def omitted(i: int) -> bool:
        if not closed and not 0 <= i < count - 1:
            return True
        mid = (pts[i % count] + pts[(i + 1) % count]) / 2.0
        return callable(skip) and bool(skip(mid[0], mid[2]))

    def corner(i: int) -> np.ndarray:
        before, after = norms[(i - 1) % count], norms[i % count]
        if omitted(i - 1) or omitted(i):
            return after if not omitted(i) else before
        bisector = _unit(before + after)
        return bisector / max(float(np.dot(bisector, after)), 0.3)

    for i in range(count if closed else count - 1):
        if omitted(i):
            continue
        j = (i + 1) % count
        moulding(frame, material, [pts[i], pts[j]], [corner(i), corner(j)], [UP, UP], profile, caps=(omitted(i - 1), omitted(i + 1)))


def spans_outside(total: Vec, skips: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of the angle span ``total`` (start, end) left after removing each of ``skips``."""
    spans = [(total[0], total[1])]
    for s0, s1 in sorted(skips):
        nxt = []
        for a, b in spans:
            if s1 <= a or s0 >= b:
                nxt.append((a, b))
                continue
            if s0 > a:
                nxt.append((a, s0))
            if s1 < b:
                nxt.append((s1, b))
        spans = nxt
    return spans


def carved_quad(frame: Frame, p0: np.ndarray, p1: np.ndarray, up: np.ndarray, height: float, *, material: str = 'relief_band', tile: float = 4.0,
                lift: float = 0.0, normal: np.ndarray | None = None) -> None:
    """A strip of runic relief from ``p0`` to ``p1`` and ``height`` up, one picture to ``tile`` times the height; ``lift`` raises it off the face."""
    length = float(np.linalg.norm(p1 - p0))
    repeat = max(1.0, round(length / (height * tile)))
    n = np.zeros(3) if normal is None else normal * lift
    frame.quad(material, p0 + n, p1 + n, p1 + up * height + n, p0 + up * height + n, uv=[(0.0, 1.0), (repeat, 1.0), (repeat, 0.0), (0.0, 0.0)])


def carved_ring(frame: Frame, radius: float, y0: float, y1: float, *, a0: float = 0.0, a1: float = TAU, step: float = math.radians(5.0),
                material: str = 'relief_band', tile: float = 4.0) -> None:
    """A strip of relief on the outside of a cylinder, its picture continuing from one segment to the next."""
    count = max(1, math.ceil((a1 - a0) / step))
    height = y1 - y0
    total = radius * (a1 - a0)
    repeat = max(1.0, round(total / (height * tile)))
    for k in range(count):
        l0, l1 = a0 + (a1 - a0) * k / count, a0 + (a1 - a0) * (k + 1) / count
        u0, u1 = repeat * k / count, repeat * (k + 1) / count
        frame.quad(material, polar(radius, l0, y0), polar(radius, l1, y0), polar(radius, l1, y1), polar(radius, l0, y1),
                   uv=[(u0, 1.0), (u1, 1.0), (u1, 0.0), (u0, 0.0)])


def case(frame: Frame, material: str, wall: WallFrame, s0: float, t0: float, s1: float, t1: float, profile: Profile, *, sill: bool = True,
         offset: float = 0.0) -> None:
    """Case the rectangle ``s0, t0`` to ``s1, t1`` of ``wall`` with ``profile``, ``along`` going away from the opening and the corners mitred.

    ``sill`` False leaves the foot out, for a door or a slit whose sill is a separate piece.
    """
    corners = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)]
    signs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    points = [wall.at(s, t, offset) for s, t in corners]
    along = [sx * wall.right + sy * wall.up for sx, sy in signs]
    normals = [wall.normal] * 4
    if sill:
        moulding(frame, material, points, normals, along, profile, closed=True)
    else:
        moulding(frame, material, [points[0], points[3], points[2], points[1]], normals, [-wall.right, along[3], along[2], wall.right], profile)


def iron_bar(frame: Frame, a: Vec, b: Vec, width: float, thick: float, normal: Vec, *, material: str = 'iron') -> None:
    """A flat bar from ``a`` to ``b``, ``width`` across and ``thick`` along ``normal``."""
    n = np.asarray(normal, dtype='f8')
    beam(frame, material, np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8'), width, thick, n)


def studs(frame: Frame, start: Vec, stop: Vec, count: int, normal: Vec, size: float = 0.04) -> None:
    """``count`` iron studs, small cubes standing proud along ``normal``, from ``start`` to ``stop``."""
    a, b, n = np.asarray(start, dtype='f8'), np.asarray(stop, dtype='f8'), _unit(np.asarray(normal, dtype='f8'))
    side = _unit(np.cross(n, UP)) if abs(float(np.dot(n, UP))) < 0.99 else np.array([1.0, 0.0, 0.0])
    axes = np.stack([side, np.cross(n, side), n])
    for k in range(count):
        t = k / max(count - 1, 1)
        centre = a + (b - a) * t
        frame.box('iron', centre - side * size / 2 - axes[1] * size / 2, axes, (size, size, size * 0.8), faces='xXyYZ')


def pipe(frame: Frame, a: Vec, b: Vec, size: float, normal: Vec, *, material: str = 'iron') -> None:
    """A square-section pipe from ``a`` to ``b``."""
    beam(frame, material, np.asarray(a, dtype='f8'), np.asarray(b, dtype='f8'), size, size, np.asarray(normal, dtype='f8'))


def bracket(frame: Frame, material: str, corner: Vec, along: Vec, normal: Vec, reach: float, drop: float,
            thickness: float, *, steps: int = 5) -> None:
    """A carved bracket under a beam: ``corner`` is where the post meets the beam's underside, ``along`` the horizontal way the bracket reaches.

    Its edge is a cove from the beam ``reach`` out to the post ``drop`` down; ``normal`` is the way its faces look.
    """
    o = np.asarray(corner, dtype='f8')
    a = _unit(np.asarray(along, dtype='f8'))
    n = _unit(np.asarray(normal, dtype='f8'))
    arc = [(reach + reach * math.cos(t), -drop + drop * math.sin(t)) for t in (math.radians(90.0 + 90.0 * i / steps) for i in range(steps + 1))]
    shape = [(0.0, 0.0), *arc]
    half = n * thickness / 2
    centre = o + a * reach - UP * drop

    def point(x: float, y: float) -> np.ndarray:
        return o + a * x + UP * y

    front = [point(x, y) + half for x, y in shape]
    if float(np.dot(np.cross(front[1] - front[0], front[2] - front[0]), n)) < 0.0:
        front = front[::-1]
    frame.polygon(material, front)
    frame.polygon(material, [p - half * 2 for p in front][::-1])
    # the cove edge faces the air, toward the centre of the ellipse it is cut from
    for (x0, y0), (x1, y1) in zip(arc, arc[1:]):
        pa, pb = point(x0, y0), point(x1, y1)
        quad = [pa + half, pb + half, pb - half, pa - half]
        if float(np.dot(np.cross(quad[1] - quad[0], quad[3] - quad[0]), centre - (pa + pb) / 2)) < 0.0:
            quad = quad[::-1]
        frame.quad(material, *quad)


def _box_corner(frame: Frame, material: str, corner: np.ndarray, d_a: np.ndarray, d_b: np.ndarray, y: float, la: float, lb: float, h: float,
                proud: float) -> None:
    """A block at an outside corner, ``la`` along face A and ``lb`` along face B, standing ``proud`` off both faces."""
    origin = corner - d_a * proud - d_b * proud + np.array([0.0, y, 0.0])
    axes = np.stack([d_a, UP, d_b])
    size = (la + proud, h, lb + proud)
    if np.linalg.det(axes) < 0:
        axes = np.stack([d_b, UP, d_a])
        size = (lb + proud, h, la + proud)
    frame.box(material, origin, axes, size, faces='xXzZ')


def quoin_corner(frame: Frame, material: str, corner: Vec, d_a: Vec, d_b: Vec, y0: float, y1: float, *,
                 course: float = 0.36, long: float = 0.55, short: float = 0.28, proud: float = 0.03, first: int = 0) -> None:
    """Dressed corner stones from ``y0`` to ``y1`` at an outside corner whose two faces run away from it along ``d_a`` and ``d_b``.

    The stones alternate between long on face A and long on face B.
    """
    c = np.asarray(corner, dtype='f8')
    a, b = _unit(np.asarray(d_a, dtype='f8')), _unit(np.asarray(d_b, dtype='f8'))
    count = max(1, round((y1 - y0) / course))
    h = (y1 - y0) / count
    for k in range(count):
        la, lb = (long, short) if (k + first) % 2 == 0 else (short, long)
        _box_corner(frame, material, c, a, b, y0 + k * h, la, lb, h - 0.012, proud)


def quoins(frame: Frame, material: str, corners: Sequence[tuple[Vec, Vec, Vec]], y0: float, y1: float, **keywords: float) -> None:
    """:func:`quoin_corner` at each ``(corner, d_a, d_b)``."""
    for k, (corner, d_a, d_b) in enumerate(corners):
        quoin_corner(frame, material, corner, d_a, d_b, y0, y1, first=k, **keywords)


def scroll(frame: Frame, centre: Vec, radius: float, normal: Vec, start: float, sweep_angle: float, *, thick: float = 0.02,
           segments: int = 6, up: Vec = UP, material: str = 'iron') -> None:
    """A curl of iron bar: an arc of ``sweep_angle`` radians from angle ``start`` about ``centre``, in the plane facing ``normal``."""
    n = _unit(np.asarray(normal, dtype='f8'))
    u = _unit(np.asarray(up, dtype='f8') - n * float(np.dot(up, n)))
    s = np.cross(u, n)
    c = np.asarray(centre, dtype='f8')
    pts = [c + (s * math.cos(start + sweep_angle * k / segments) + u * math.sin(start + sweep_angle * k / segments)) * radius for k in range(segments + 1)]
    for p, q in zip(pts, pts[1:]):
        beam(frame, material, p, q, thick, thick, n)


def finial(frame: Frame, material: str, base: Vec, height: float, radius: float = 0.05) -> None:
    """A turned finial standing on ``base``: a collar, a ball and a spike."""
    from openglcontext_towns.parts import prism
    x, y, z = base
    prism(frame, material, (x, y, z), radius * 0.8, height * 0.25, sides=6, radius_top=radius * 0.5, cap=False)
    prism(frame, material, (x, y + height * 0.25, z), radius * 1.4, height * 0.3, sides=6, radius_top=radius * 0.6, cap=True)
    spike(frame, material, (x, y + height * 0.55, z), radius * 0.4, height * 0.45)


def spike(frame: Frame, material: str, base: Vec, radius: float, height: float, *, sides: int = 4) -> None:
    """A pointed spike standing on ``base``: ``sides`` triangles meeting at the tip, which is below the base where ``height`` is negative."""
    x, y, z = base
    tip = np.array([x, y + height, z])
    ring = [np.array([x + radius * math.cos(TAU * k / sides), y, z + radius * math.sin(TAU * k / sides)]) for k in range(sides)]
    for k in range(sides):
        pair = [ring[(k + 1) % sides], ring[k]]
        frame.polygon(material, [*pair, tip] if height > 0 else [*pair[::-1], tip])


def cresset(frame: Frame, base: Vec, toward: Vec, reach: float = 0.4) -> None:
    """A torch bracket: an iron arm from a wall at ``base`` along ``toward`` with a brace under it and a cup of iron at its end."""
    from openglcontext_towns.parts import prism
    b = np.asarray(base, dtype='f8')
    d = _unit(np.asarray(toward, dtype='f8'))
    end = b + d * reach
    iron_bar(frame, b, end, 0.035, 0.03, UP)
    iron_bar(frame, b - UP * 0.25, b + d * reach * 0.8 - UP * 0.01, 0.025, 0.025, UP)
    iron_bar(frame, b - UP * 0.04, b + UP * 0.04, 0.09, 0.02, d)
    prism(frame, 'iron', (end[0], end[1] + 0.02, end[2]), 0.05, 0.03, sides=6, radius_top=0.03, cap=False)
    prism(frame, 'iron', (end[0], end[1] + 0.05, end[2]), 0.08, 0.1, sides=8, radius_top=0.115, cap=False)


def strap_hinge(frame: Frame, wall: WallFrame, s: float, t: float, length: float, *, side: float = 1.0, width: float = 0.07, depth: float = 0.0) -> None:
    """A strap hinge lying on a wall at ``s``, ``t``: a bar of ``length`` along the wall running toward ``side`` (+1 right, -1 left), a pintle and two studs."""
    a = wall.at(s, t, depth)
    b = wall.at(s + side * length, t, depth)
    iron_bar(frame, a, b, width, 0.02, wall.normal)
    pin = wall.at(s, t, depth)
    frame.box('iron', pin - wall.right * 0.035 - wall.up * 0.05 - wall.normal * 0.01, np.stack([wall.right, wall.up, wall.normal]), (0.07, 0.1, 0.05))
    studs(frame, wall.at(s + side * length * 0.4, t, depth + 0.01), wall.at(s + side * length * 0.85, t, depth + 0.01), 2, wall.normal, 0.035)


def casement(frame: Frame, wall: WallFrame, o: Opening, *, lintel: bool = True, casing: float = 1.0) -> None:
    """A leaded casement in a timber wall: lead cames, a timber frame, a moulded casing, a sill, a carved lintel and iron stays and hinges.

    The glass is set back 2 cm from the face of the plaster; the casing, sill and lintel stand out of it. ``casing`` scales the casing's width.
    """
    n = wall.normal
    d = -0.02
    detail = frame.detail
    axes = np.stack([wall.right, wall.up, wall.normal])
    frame.quad('glass_clear', wall.at(o.s0, o.t0, d), wall.at(o.s1, o.t0, d), wall.at(o.s1, o.t1, d), wall.at(o.s0, o.t1, d), cell=9.0)
    width, height = o.s1 - o.s0, o.t1 - o.t0
    for k in range(1, 4 if detail == 0 else 1):
        s = o.s0 + width * k / 4
        beam(frame, 'lead', wall.at(s, o.t0, d + 0.01), wall.at(s, o.t1, d + 0.01), 0.018, 0.02, n, both_sides=True)
    for k in range(1, 6 if detail == 0 else 1):
        t = o.t0 + height * k / 6
        beam(frame, 'lead', wall.at(o.s0, t, d + 0.01), wall.at(o.s1, t, d + 0.01), 0.018, 0.02, n, both_sides=True)
    for t in (o.t0 + 0.04, o.t1 - 0.04):
        beam(frame, 'oak_dark', wall.at(o.s0 - 0.04, t, 0.02), wall.at(o.s1 + 0.04, t, 0.02), 0.09, 0.1, n, both_sides=True)
    for s in (o.s0 + 0.04, o.s1 - 0.04, (o.s0 + o.s1) / 2):
        beam(frame, 'oak_dark', wall.at(s, o.t0, 0.02), wall.at(s, o.t1, 0.02), 0.09 if s != (o.s0 + o.s1) / 2 else 0.12, 0.1, n, both_sides=True)
    if detail >= 2:
        return
    # the casing, mitred at the corners, with the sill under it
    profile = [(out * 1.0, along * casing) for out, along in CASING]
    case(frame, 'oak_mid', wall, o.s0, o.t0, o.s1, o.t1, profile)
    reach = 0.1 + 0.18 * casing
    sill_y = o.t0 - 0.18 * casing
    run(frame, 'stone_warm', wall.at(o.s0 - reach, sill_y, 0.0), wall.at(o.s1 + reach, sill_y, 0.0), SILL, n, wall.up)
    if lintel:
        top = o.t1 + 0.18 * casing
        a, b = wall.at(o.s0 - reach, top, 0.0), wall.at(o.s1 + reach, top, 0.0)
        run(frame, 'oak_dark', a, b, LINTEL, n, wall.up)
        if detail == 0:
            carved_quad(frame, a + n * 0.1 + wall.up * 0.0, b + n * 0.1, wall.up, 0.1, lift=0.002, normal=n)
    if detail > 0:
        return
    # iron: two hinge straps on the left jamb, a stay from the sill to the leaf and a latch plate on the right
    for t in (o.t0 + height * 0.2, o.t0 + height * 0.8):
        strap_hinge(frame, wall, o.s0 + 0.02, t, min(0.3, width * 0.3), side=1.0, depth=0.085)
    stay_a, stay_b = wall.at(o.s0 + width * 0.62, o.t0 + 0.04, 0.09), wall.at(o.s0 + width * 0.34, o.t0 + height * 0.42, 0.12)
    iron_bar(frame, stay_a, stay_b, 0.02, 0.012, n)
    frame.box('iron', wall.at(o.s1 - 0.05, o.t0 + height * 0.5 - 0.06, 0.08), axes, (0.05, 0.12, 0.02))
    frame.box('iron', wall.at(o.s0 + width * 0.62 - 0.02, o.t0, 0.085), axes, (0.04, 0.04, 0.03))
