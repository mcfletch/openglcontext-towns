"""Forged tools and iron work drawn in a pose: hammers, tongs, punches, swages, horseshoes, blades and straps.

Each function draws its tool in the local space of a :class:`~openglcontext_towns.heroes.furnishings_base.Pose`: the tool lies along local +y
from its butt at y = 0, local x is across it and local z is its thickness. A tool that lies on a counter is drawn in
:func:`flat`, which turns local z up; a tool that hangs on a rack is drawn in :func:`hanging`, which turns local +y down from the
nail it hangs on. The goods of the smithy and its tool rack are made of these.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import Point, Pose, extrude, face, unit
from openglcontext_towns.heroes.trades.shapes import parametric, smooth_path, tube

__all__ = ['flat', 'hanging', 'hammer', 'tongs', 'punch', 'swage', 'horseshoe', 'blade', 'rolled_eye', 'handle', 'rivet', 'rivet_head', 'prism', 'shaped_bar', 'ribbon', 'frustum', 'rod', 'sub_pose', 'IRON', 'STEEL', 'ASH', 'WORLD', 'coarser', 'file_tool']

IRON = 'iron_forged'
STEEL = 'steel_bright'
ASH = 'ash_pale'

#: The pose of the model itself, for tubes drawn in model coordinates.
WORLD = Pose((0.0, 0.0, 0.0))


def flat(origin: Point, yaw: float = 0.0) -> Pose:
    """A pose that lays a tool on a surface: local +y runs along -z turned by ``yaw`` about the vertical, local z points up."""
    lay = Pose.about((1.0, 0.0, 0.0), -math.pi / 2, (0.0, 0.0, 0.0))
    if yaw == 0.0:
        return Pose(origin, lay.rotation)
    turn = Pose.about((0.0, 1.0, 0.0), yaw, (0.0, 0.0, 0.0))
    return Pose(origin, turn.rotation @ lay.rotation)


def hanging(origin: Point, yaw: float = 0.0) -> Pose:
    """A pose that hangs a tool from ``origin``: local +y points down and local z toward the viewer, turned ``yaw`` about the vertical."""
    drop = Pose.about((0.0, 0.0, 1.0), math.pi, (0.0, 0.0, 0.0))
    turn = Pose.about((0.0, 1.0, 0.0), yaw, (0.0, 0.0, 0.0))
    return Pose(origin, turn.rotation @ drop.rotation)


def sub_pose(pose: Pose, origin: Point, angle: float = 0.0) -> Pose:
    """``pose`` moved to the local ``origin`` and turned ``angle`` radians about its local z."""
    turn = Pose.about((0.0, 0.0, 1.0), angle, (0.0, 0.0, 0.0))
    return Pose(pose.point(origin), pose.rotation @ turn.rotation)


def coarser(f: Frame, steps: int = 1) -> Frame:
    """A frame drawing into the same mesh as ``f`` at ``steps`` levels less detail, for the small parts of a large piece."""
    other = Frame(f.mesh, f.origin, f.yaw, f.weathering, detail=min(2, f.detail + steps))
    other.hollow = f.hollow
    return other


def _ring(f: Frame, fine: int, coarse: int) -> int:
    return fine if f.detail == 0 else coarse


def _path(pose: Pose, points: Sequence[Point]) -> list[np.ndarray]:
    return [pose.point(p) for p in points]


def rod(f: Frame, pose: Pose, material: str, points: Sequence[Point], radius: float | Sequence[float], sides: int = 8, *, squash: float = 1.0,
        caps: bool = True, smooth: int = 1) -> None:
    """A tube along local ``points`` (smoothed through them ``smooth`` samples to a span), thin along local z when ``squash`` is below 1."""
    path = smooth_path(points, smooth) if smooth > 1 else [np.asarray(p, dtype='f8') for p in points]
    if not isinstance(radius, int | float):
        # carry a radius for each control point along the smoothed path
        count = len(path)
        radii = [float(np.interp(k / (count - 1), np.linspace(0.0, 1.0, len(radius)), radius)) for k in range(count)]
    else:
        radii = [float(radius)] * len(path)
    tube(f, material, _path(pose, path), radii, sides, squash=squash, caps=caps, up=pose.direction((0.0, 0.0, 1.0)))


def rivet_head(f: Frame, pose: Pose, at: Point, radius: float = 0.006) -> None:
    """A domed rivet head standing up from the local point ``at`` along z."""
    if f.detail >= 2:
        return
    x, y, z = at
    rod(f, pose, IRON, [(x, y, z - 0.0005), (x, y, z + radius * 0.35), (x, y, z + radius * 0.62)], [radius, radius * 0.9, radius * 0.4], _ring(f, 8, 5))


def rivet(f: Frame, pose: Pose, at: Point, radius: float = 0.006, length: float = 0.02, *, material: str = IRON) -> None:
    """A rivet through local ``at`` along z: a short shank with a domed head at each end."""
    x, y, z = at
    if f.detail >= 2:
        return
    sides = _ring(f, 8, 5)
    rod(f, pose, material, [(x, y, z - length / 2), (x, y, z + length / 2)], radius * 0.7, sides)
    for sign in (-1.0, 1.0):
        rod(f, pose, material, [(x, y, z + sign * length * 0.4), (x, y, z + sign * length * 0.5), (x, y, z + sign * (length * 0.5 + radius * 0.55))],
            [radius * 0.95, radius, radius * 0.45], sides)


def handle(f: Frame, pose: Pose, length: float, radius: float, *, material: str = ASH, swell: float = 0.2, sides: int = 8, flare: float = 1.25,
           oval: float = 0.85) -> None:
    """A turned wooden handle along local +y from 0 to ``length``: a swelling grip near the butt and a slimmer neck toward the head."""
    steps = _ring(f, 7, 3)
    ys = [length * k / steps for k in range(steps + 1)]
    radii = []
    for y in ys:
        t = y / length
        grip = 1.0 + swell * math.exp(-((t - 0.15) / 0.12) ** 2)
        body = flare - (flare - 0.85) * min(1.0, t * 1.6) if t < 0.62 else 0.85 + 0.1 * (t - 0.62)
        radii.append(radius * grip * body)
    # a rounded butt: two short steps in from the first full radius
    knob = radii[0]
    ys = [0.0, 0.0035, *ys[1:]]
    radii = [knob * 0.55, knob * 0.9, *radii[1:]]
    rod(f, pose, material, [(0.0, y, 0.0) for y in ys], radii, sides, squash=oval)


def _chamfered(points: list[tuple[float, float]], cut: float) -> list[tuple[float, float]]:
    """A convex outline with each corner cut by ``cut``: each corner gives a point toward the previous corner and one toward the next."""
    out = []
    n = len(points)
    for i, p in enumerate(points):
        a, b = np.array(points[i - 1]), np.array(points[(i + 1) % n])
        q = np.array(p)
        for r in (a, b):
            d = r - q
            length = float(np.linalg.norm(d))
            c = q + d / length * min(cut, length * 0.4)
            out.append((float(c[0]), float(c[1])))
    return out


def prism(f: Frame, pose: Pose, material: str, outline: Sequence[tuple[float, float]], z0: float, z1: float, *, chamfer: float = 0.0) -> None:
    """A convex outline in local (x, y) extruded from ``z0`` to ``z1``; corners are cut by ``chamfer`` at detail 0."""
    section = list(outline) if chamfer <= 0.0 or f.detail > 0 else _chamfered(list(outline), chamfer)
    extrude(f, material, section, pose.point((0.0, 0.0, z0)), pose.direction((1.0, 0.0, 0.0)), pose.direction((0.0, 1.0, 0.0)),
            pose.direction((0.0, 0.0, z1 - z0)), grain=pose.direction((1.0, 0.0, 0.0)))


def shaped_bar(f: Frame, pose: Pose, material: str, x0: float, x1: float, half_y: Callable[[float], float], half_z: Callable[[float], float], *,
               power: float = 3.0, centre: tuple[float | Callable[[float], float], float] = (0.0, 0.0), columns: int = 12, rows: int = 6, caps: bool = True) -> None:
    """A smooth solid along local x from ``x0`` to ``x1`` whose section is a rounded rectangle of half-sizes ``half_y(x)`` and ``half_z(x)`` about ``centre``.

    ``power`` squares the section: 2 is an ellipse and higher is a squarer corner. ``centre`` is the height and depth of the axis, the
    height optionally a function of ``x``. ``caps`` closes both ends flat.
    """
    cy_of, cz = centre

    def point(u: float, v: float) -> np.ndarray:
        x = x0 + (x1 - x0) * v
        a = 2 * math.pi * u
        c, s = math.cos(a), math.sin(a)
        cy = cy_of(x) if callable(cy_of) else cy_of
        return pose.point((x, cy + half_y(x) * math.copysign(abs(s) ** (2 / power), s), cz + half_z(x) * math.copysign(abs(c) ** (2 / power), c)))

    def outward(cell: np.ndarray, _normal: np.ndarray) -> np.ndarray:
        axis = pose.direction((1.0, 0.0, 0.0))
        base = pose.point((x0, cy_of(x0) if callable(cy_of) else cy_of, cz))
        return cell - (base + axis * float(np.dot(cell - base, axis)))

    parametric(f, material, point, columns, rows, want=outward)
    if caps:
        for v, sign in ((0.0, -1.0), (1.0, 1.0)):
            face(f, material, [point(k / columns, v) for k in range(columns)], pose.direction((sign, 0.0, 0.0)))


def ribbon(f: Frame, pose: Pose, material: str, centres: Sequence[Point], half_widths: Sequence[float], thickness: float | Sequence[float], *,
           bevel: float = 0.0, closed: bool = False) -> None:
    """A strip of rectangular section along a path in local x and y: ``half_widths`` across it (in the plane), ``thickness`` along z.

    Each corner of the section is cut by ``bevel``. The strip is drawn as flat quads, so the path wants enough points to look round.
    """
    pts = [np.array([c[0], c[1], 0.0]) for c in centres]
    n = len(pts)
    thick = [float(thickness)] * n if isinstance(thickness, int | float) else [float(t) for t in thickness]
    b = bevel if f.detail == 0 else 0.0
    rings = []
    for i, c in enumerate(pts):
        before = c - pts[i - 1] if i > 0 else (pts[1] - c if not closed else c - pts[-1])
        after = pts[i + 1] - c if i + 1 < n else (c - pts[i - 1] if not closed else pts[0] - c)
        t = unit(unit(before) + unit(after))
        across = np.array([-t[1], t[0], 0.0])
        w, h = half_widths[i], thick[i] / 2
        corners = [(-w, -h + b), (-w + b, -h), (w - b, -h), (w, -h + b), (w, h - b), (w - b, h), (-w + b, h), (-w, h - b)] if b > 0.0 else [(-w, -h), (w, -h), (w, h), (-w, h)]
        rings.append([c + across * s + np.array([0.0, 0.0, 1.0]) * z for s, z in corners])
    count = len(rings[0])
    last = n if closed else n - 1
    for i in range(last):
        j = (i + 1) % n
        for k in range(count):
            m = (k + 1) % count
            quad = [rings[i][k], rings[i][m], rings[j][m], rings[j][k]]
            mid = np.mean(quad, axis=0)
            ring_centre = (np.mean(rings[i], axis=0) + np.mean(rings[j], axis=0)) / 2
            face(f, material, [pose.point(p) for p in quad], pose.direction(mid - ring_centre))
    if not closed:
        for index, direction in ((0, pts[0] - pts[1]), (n - 1, pts[-1] - pts[-2])):
            face(f, material, [pose.point(p) for p in rings[index]], pose.direction(direction))


def frustum(f: Frame, material: str, lower: tuple[float, float, float, float, float], upper: tuple[float, float, float, float, float], *,
            bottom: bool = True, top: bool = True) -> None:
    """A solid between two horizontal rectangles ``(x0, x1, z0, z1, y)``: a forged anvil's foot or waist, a tapering block."""
    def corners(r: tuple[float, float, float, float, float]) -> list[np.ndarray]:
        x0, x1, z0, z1, y = r
        return [np.array(p) for p in ((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1))]

    lo, up = corners(lower), corners(upper)
    centre = np.mean([*lo, *up], axis=0)
    for i in range(4):
        j = (i + 1) % 4
        quad = [lo[i], lo[j], up[j], up[i]]
        face(f, material, quad, np.mean(quad, axis=0) - centre, u_axis=unit(quad[1] - quad[0]), v_up=unit(quad[3] - quad[0]))
    if top:
        face(f, material, up, np.array([0.0, 1.0, 0.0]))
    if bottom:
        face(f, material, lo, np.array([0.0, -1.0, 0.0]))


def hammer(f: Frame, pose: Pose, length: float = 0.33, *, peen: bool = True) -> None:
    """A smith's hammer: an ash handle from y = 0 to ``length`` with a head across its top, a flat face toward -x and a cross peen toward +x."""
    head_y = length - 0.03
    if f.detail >= 2:
        pose.bar(f, ASH, (0.0, 0.0, 0.0), (0.0, length, 0.0), 0.026, 0.024)
        pose.box(f, IRON, (-0.06, head_y - 0.02, -0.016), (0.065, head_y + 0.02, 0.016))
        return
    handle(f, pose, length - 0.008, 0.0112, sides=_ring(f, 8, 6), swell=0.1, flare=1.1)
    # the head: a squared face end, the eye swelling over the handle, the peen drawn out toward a rounded edge
    def half_y(x: float) -> float:
        if peen:
            return 0.0185 + 0.007 * math.exp(-((x - 0.0) / 0.03) ** 2) - (0.0 if x < 0.012 else 0.0155 * ((x - 0.012) / 0.058) ** 1.4)
        return 0.0185 + 0.007 * math.exp(-((x - 0.0) / 0.03) ** 2) - 0.0 * x

    def half_z(x: float) -> float:
        return 0.0165 - (0.0 if x < 0.012 else 0.002 * ((x - 0.012) / 0.058))

    shaped_bar(f, pose, IRON, -0.0625, 0.07, lambda x: half_y(x), half_z, power=4.0, centre=(head_y, 0.0), columns=_ring(f, 12, 8), rows=_ring(f, 10, 5))
    # the polished face and the wedge that holds the handle in the eye
    if f.detail == 0:
        pose.box(f, STEEL, (-0.0645, head_y - 0.0165, -0.0135), (-0.0615, head_y + 0.0165, 0.0135))
        pose.box(f, 'oak_mid', (-0.0035, length - 0.011, -0.011), (0.0035, length - 0.0075, 0.011), grain=2)


def tongs(f: Frame, pose: Pose, length: float = 0.38, *, spread: float = 0.05) -> None:
    """Smith's tongs: two flat arms crossing at a rivet 0.4 of the way up, closed jaws at y = 0 and reins ``spread`` out at ``length``."""
    pivot = length * 0.40
    sides = _ring(f, 6, 5)
    for sign in (-1.0, 1.0):
        z = sign * 0.0043
        # the arm goes from the rein across the pivot to the jaw on the other side; the jaw bends in to meet its pair
        pts = [(sign * spread, length, z), (sign * spread * 0.92, length * 0.84, z), (sign * spread * 0.4, pivot + length * 0.2, z), (0.0, pivot, z),
               (-sign * 0.011, pivot * 0.62, z * 0.6), (-sign * 0.0125, pivot * 0.3, z * 0.15), (-sign * 0.0035, 0.0, 0.0)]
        radii = [0.0098, 0.0086, 0.0078, 0.0105, 0.01, 0.0118, 0.0112]
        rod(f, pose, IRON, pts, radii, sides, squash=0.66, smooth=2 if f.detail == 0 else 1)
    if f.detail < 2:
        rivet(f, pose, (0.0, pivot, 0.0), 0.0066, 0.0225)


def punch(f: Frame, pose: Pose, length: float = 0.2, *, point: float = 0.003, thick: float = 0.0095) -> None:
    """A punch or drift: an octagonal steel bar from a mushroomed head at y = 0 to a tip at ``length``."""
    sides = _ring(f, 8, 6)
    steps = [(0.0, 0.0, 0.0), (0.0, 0.006, 0.0), (0.0, length * 0.35, 0.0), (0.0, length * 0.8, 0.0), (0.0, length, 0.0)]
    rod(f, pose, STEEL, steps, [thick * 1.25, thick * 1.15, thick * 0.95, thick * 0.7, point], max(6, sides))


def swage(f: Frame, pose: Pose, length: float = 0.3) -> None:
    """A top swage: an iron block with a half-round groove across its face on a wooden handle that rises from it."""
    block = 0.052
    if f.detail >= 2:
        pose.box(f, IRON, (-block / 2, length - 0.05, -0.022), (block / 2, length, 0.022))
        pose.bar(f, ASH, (0.0, 0.0, 0.0), (0.0, length - 0.05, 0.0), 0.024, 0.024)
        return
    handle(f, pose, length - 0.046, 0.0105, sides=_ring(f, 8, 6), swell=0.1, flare=1.1)
    pose.box(f, IRON, (-block / 2, length - 0.056, -0.022), (block / 2, length, 0.022), bevel=0.003, grain=1)
    # the groove: a dark half-round channel across the working face
    rod(f, pose, 'soot', [(-block / 2 + 0.002, length - 0.0565, 0.0), (block / 2 - 0.002, length - 0.0565, 0.0)], 0.0085, _ring(f, 8, 5), squash=0.5)


def file_tool(f: Frame, pose: Pose, length: float = 0.24) -> None:
    """A smith's file: a tapering steel blade from y = 0.07 to ``length`` on an ash handle from y = 0; the blade's face is toward +z."""
    if f.detail >= 2:
        pose.bar(f, STEEL, (0.0, 0.0, 0.0), (0.0, length, 0.0), 0.022, 0.014)
        return
    handle(f, pose, 0.085, 0.0105, sides=_ring(f, 7, 5), swell=0.05, flare=1.1)
    prism(f, pose, IRON, [(-0.012, 0.082), (0.012, 0.082), (0.012, 0.09), (-0.012, 0.09)], -0.007, 0.007)
    prism(f, pose, STEEL, [(-0.0115, 0.09), (0.0115, 0.09), (0.0085, length * 0.96), (0.0, length), (-0.0085, length * 0.96)], -0.0035, 0.0035)
    if f.detail == 0:
        # the cut teeth: fine dark lines across the face
        for k in range(1, 7):
            y = 0.1 + (length - 0.12) * k / 7
            w = 0.0115 - 0.0030 * (y - 0.09) / (length - 0.09)
            pose.box(f, 'soot', (-w, y, 0.0034), (w, y + 0.0012, 0.0039))


def horseshoe(f: Frame, pose: Pose, size: float = 1.0) -> None:
    """A horseshoe lying in local x and y, toe toward -y: a broad web, calkins at the heels, a toe clip and nail holes along each branch."""
    a, b = 0.0575 * size, 0.0605 * size
    sweep = 2.2
    steps = 26 if f.detail == 0 else 12 if f.detail == 1 else 8
    pts, widths = [], []
    for k in range(steps + 1):
        s = -1.0 + 2.0 * k / steps
        t = -math.pi / 2 + s * sweep
        tight = 1.0 - 0.06 * max(0.0, abs(s) - 0.5)
        pts.append((a * tight * math.cos(t), b * math.sin(t)))
        widths.append((0.0112 - 0.0034 * abs(s) ** 1.5) * size)
    thick = 0.0094 * size
    ribbon(f, pose, IRON, pts, widths, thick, bevel=0.0018 * size)
    if f.detail >= 1:
        return
    for end, w in ((pts[0], widths[0]), (pts[-1], widths[-1])):
        pose.box(f, IRON, (end[0] - w, end[1] - 0.0065 * size, -thick / 2 - 0.0035), (end[0] + w, end[1] + 0.0065 * size, 0.0), bevel=0.001)
    toe = pts[steps // 2]
    pose.box(f, IRON, (toe[0] - 0.0075, toe[1] - 0.006, 0.0), (toe[0] + 0.0075, toe[1] + 0.012, thick / 2 + 0.0035), bevel=0.001)
    for k in (3, 5, 7, 9):
        for x, y in (pts[k], pts[steps - k]):
            pose.box(f, 'soot', (x - 0.0028, y - 0.0028, thick / 2 - 0.0003), (x + 0.0028, y + 0.0028, thick / 2 + 0.0006))


def blade(f: Frame, pose: Pose, material: str, spine: Sequence[Point], edge: Sequence[Point], thickness: float, *, tip: bool = True) -> None:
    """A single-edged blade lying in local x and y: the back follows ``spine``, ``thickness`` thick, and slopes to nothing along ``edge``.

    ``spine`` and ``edge`` are paths with the same number of points from the heel to the point; the two meet at the point when ``tip``.
    """
    half = thickness / 2
    n = len(spine)
    s = [np.array([p[0], p[1], 0.0]) for p in spine]
    e = [np.array([p[0], p[1], 0.0]) for p in edge]
    side = np.array([0.0, 0.0, 1.0])
    for i in range(n - 1):
        a0, a1 = s[i], s[i + 1]
        b0, b1 = e[i], e[i + 1]
        outward = (a0 + a1) / 2 - (b0 + b1) / 2
        quads = [([a0 + side * half, a1 + side * half, b1, b0], side + unit(outward) * 0.3),
                 ([a0 - side * half, a1 - side * half, b1, b0], -side + unit(outward) * 0.3),
                 ([a0 + side * half, a1 + side * half, a1 - side * half, a0 - side * half], unit(outward))]
        for pts, want in quads:
            keep = [p for k, p in enumerate(pts) if not any(np.allclose(p, q) for q in pts[:k])]
            if len(keep) >= 3:
                face(f, material, [pose.point(p) for p in keep], pose.direction(want))
    # the heel: the end of the spine closed with the edge's first point
    face(f, material, [pose.point(s[0] + side * half), pose.point(s[0] - side * half), pose.point(e[0])], pose.direction(s[0] - s[1]))
    if not tip:
        face(f, material, [pose.point(s[-1] + side * half), pose.point(s[-1] - side * half), pose.point(e[-1])], pose.direction(s[-1] - s[-2]))


def rolled_eye(f: Frame, pose: Pose, centre: Point, radius: float, width: float, *, material: str = IRON, thickness: float = 0.005,
               start: float = math.pi / 2, sweep: float = 5.2) -> None:
    """A strap rolled round a pin along local z: an eye of ``radius`` and ``width`` about ``centre``, from angle ``start`` turning ``sweep`` radians."""
    cx, cy, cz = centre
    steps = _ring(f, 16, 8)
    pts = [(cx + radius * math.cos(a), cy + radius * math.sin(a), cz) for a in np.linspace(start, start + sweep, steps)]
    tube(f, material, _path(pose, pts), width / 2, _ring(f, 8, 4), squash=thickness / width, caps=True,
         up=pose.direction((math.cos(start), math.sin(start), 0.0)))
