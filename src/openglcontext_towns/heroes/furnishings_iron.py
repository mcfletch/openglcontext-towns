"""Wrought iron and fire: torches, baskets and cressets, the hearth irons, door and window ironwork and the small forged fittings.

Flat work is drawn as strips: a path in a drawing plane swept sideways by a width and along the plane's normal by a thickness, so
a scroll or a hook is one run of quads with mitred joints. Round work is surfaces of revolution (torch heads, cups, rings seen
end on, domed rivets). Fires are three crossed cards of the emissive ``flame`` material, drawn from both sides.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import (
    Point,
    bar,
    box,
    chain,
    extrude,
    face,
    furnishing,
    massing,
    obox,
    revolve,
    sides,
    unit,
)
from openglcontext_towns.heroes.furnishings_vessels import candle
from openglcontext_towns.vecmath import cross

__all__ = ['flame_cards']

Vec2 = tuple[float, float]

# --- drawing planes and curves ----------------------------------------------------------------


class _Plane:
    """A drawing plane: the point ``(s, t)`` lands at ``origin + s * e1 + t * e2``; ``normal`` is the way a strip is given thickness."""

    def __init__(self, origin: Point, e1: Point, e2: Point) -> None:
        self.origin = np.asarray(origin, dtype='f8')
        self.e1 = unit(e1)
        self.e2 = unit(e2)
        self.normal = cross(self.e1, self.e2)

    def at(self, s: float, t: float) -> np.ndarray:
        return self.origin + self.e1 * s + self.e2 * t

    def line(self, points: Sequence[Vec2]) -> list[np.ndarray]:
        return [self.at(s, t) for s, t in points]


def _side(x: float = 0.0) -> _Plane:
    """The plane at ``x`` seen from the side: ``s`` runs out along +z, ``t`` up."""
    return _Plane((x, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))


def _front(z: float = 0.0) -> _Plane:
    """The plane at depth ``z`` seen from the front: ``s`` runs along +x, ``t`` up."""
    return _Plane((0.0, 0.0, z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


def _plan(y: float = 0.0) -> _Plane:
    """The horizontal plane at height ``y``: ``s`` runs along +x, ``t`` along +z."""
    return _Plane((0.0, y, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def _count(f: Frame, n: int, floor: int = 3) -> int:
    """How many segments a curve gets: ``n`` at detail 0, half of it above."""
    return n if f.detail == 0 else max(floor, n // 2)


def _arc(c: Vec2, r: float, a0: float, a1: float, steps: int) -> list[Vec2]:
    """Points of a circular arc about ``c`` from angle ``a0`` to ``a1`` (radians)."""
    return [(c[0] + r * math.cos(a0 + (a1 - a0) * k / steps), c[1] + r * math.sin(a0 + (a1 - a0) * k / steps)) for k in range(steps + 1)]


def _spiral(c: Vec2, r0: float, r1: float, a0: float, turns: float, steps: int) -> list[Vec2]:
    """A scroll from radius ``r0`` at angle ``a0`` inward (or outward) to ``r1``; ``turns`` is signed, positive counter-clockwise."""
    out = []
    for k in range(steps + 1):
        t = k / steps
        a = a0 + turns * 2 * math.pi * t
        r = r0 + (r1 - r0) * t
        out.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    return out


def _bezier(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, steps: int) -> list[Vec2]:
    """A cubic curve through ``p0`` and ``p3`` pulled toward ``p1`` and ``p2``."""
    out = []
    for k in range(steps + 1):
        t = k / steps
        u = 1 - t
        out.append((u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
                    u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1]))
    return out


# --- solid parts ------------------------------------------------------------------------------


def _strip(f: Frame, material: str, points: Sequence[Point], normal: Point, width: float | Sequence[float], depth: float, *,
           closed: bool = False) -> None:
    """A flat bar of ``width`` (in the plane, across the path) and ``depth`` (along ``normal``) following ``points``, mitred at the joints."""
    p = [np.asarray(q, dtype='f8') for q in points]
    n = unit(normal)
    count = len(p)
    widths = [float(width)] * count if isinstance(width, int | float) else [max(0.002, float(w)) for w in width]
    across: list[np.ndarray] = []
    scale: list[float] = []
    for i in range(count):
        before = p[i] - p[i - 1] if closed or i > 0 else p[i + 1] - p[i]
        after = p[(i + 1) % count] - p[i] if closed or i < count - 1 else p[i] - p[i - 1]
        s0, s1 = unit(cross(n, before)), unit(cross(n, after))
        s = unit(s0 + s1)
        across.append(s)
        scale.append(1.0 / max(float(np.dot(s, s0)), 0.5))
    lift = n * depth / 2
    corners = []
    for i in range(count):
        half = across[i] * widths[i] * scale[i] / 2
        corners.append((p[i] + half + lift, p[i] - half + lift, p[i] - half - lift, p[i] + half - lift))
    for i in range(count if closed else count - 1):
        j = (i + 1) % count
        a, b = corners[i], corners[j]
        side = across[i] + across[j]
        face(f, material, [a[0], a[1], b[1], b[0]], n)
        face(f, material, [a[3], a[2], b[2], b[3]], -n)
        face(f, material, [a[0], a[3], b[3], b[0]], side)
        face(f, material, [a[1], a[2], b[2], b[1]], -side)
    if not closed:
        face(f, material, list(corners[0]), p[0] - p[1])
        face(f, material, list(corners[-1]), p[-1] - p[-2])


def _hoop(f: Frame, material: str, centre: Point, e1: Point, e2: Point, radius: float, width: float, depth: float, steps: int = 16) -> None:
    """A closed ring of flat bar about ``centre`` in the plane of ``e1`` and ``e2``; ``width`` is radial, ``depth`` along the axis."""
    c = np.asarray(centre, dtype='f8')
    a, b = unit(e1), unit(e2)
    n = max(6, steps if f.detail == 0 else steps // 2)
    points = [c + radius * (math.cos(2 * math.pi * k / n) * a + math.sin(2 * math.pi * k / n) * b) for k in range(n)]
    _strip(f, material, points, cross(a, b), width, depth, closed=True)


def _band(f: Frame, material: str, centre: Point, axis: Point, r_in: float, r_out: float, d0: float, d1: float, count: int = 10) -> None:
    """A short collar about ``axis``: from distance ``d0`` to ``d1`` along it, between the radii ``r_in`` and ``r_out``."""
    revolve(f, material, centre, [(r_in, d0), (r_out, d0), (r_out, d1), (r_in, d1), (r_in, d0)], sides(f, count, floor=6), axis=axis)


def _dome(f: Frame, material: str, centre: Point, axis: Point, radius: float, height: float, count: int = 6) -> None:
    """A round-headed rivet or stud standing from ``centre`` along ``axis``."""
    if f.detail > 0:
        return
    revolve(f, material, centre, [(radius, 0.0), (radius * 0.82, height * 0.62), (0.0, height)], count, axis=axis)


def _spike(f: Frame, x: float, y: float, z: float, *, head: float = 0.011, shank: float = 0.04) -> None:
    """A wall nail driven in at ``(x, y, z)``: a round head on the face and a square shank going back into the wall."""
    _dome(f, 'iron', (x, y, z), (0.0, 0.0, 1.0), head, head * 0.7, 8)
    if f.detail == 0:
        box(f, 'iron', (x - 0.005, y - 0.005, z - shank), (x + 0.005, y + 0.005, z), grain=2)


def _axes(along: Point) -> np.ndarray:
    """Rows (``along``, a perpendicular, their cross product): a right-handed frame whose first axis runs along the given direction."""
    e0 = unit(along)
    ref = np.array([1.0, 0.0, 0.0]) if abs(e0[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = unit(ref - e0 * float(np.dot(ref, e0)))
    return np.stack([e0, e1, cross(e0, e1)])


def _plate(f: Frame, material: str, outline: Sequence[Vec2], z0: float, thick: float) -> None:
    """A flat plate cut to a convex ``outline`` in (x, y), from depth ``z0`` forward by ``thick``."""
    extrude(f, material, outline, (0.0, 0.0, z0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, thick))


# --- fire ---------------------------------------------------------------------------------------


def flame_cards(f: Frame, base: Point, height: float, width: float | None = None) -> None:
    """A flame standing on ``base``: three crossed tapered cards of the emissive ``flame`` material, a tall one and two tongues.

    Each card is drawn from both sides. Detail 1 draws two crossed cards and detail 2 one.
    """
    w = width if width is not None else height * 0.55
    b = np.asarray(base, dtype='f8')
    cards: tuple[tuple[float, float, float, float], ...]
    if f.detail >= 2:
        cards = ((0.0, 1.0, 1.0, 0.0),)
    elif f.detail == 1:
        cards = ((0.0, 1.0, 1.0, 0.0), (math.pi / 2, 0.8, 0.8, 0.0))
    else:
        cards = ((0.0, 1.0, 1.0, 0.0), (math.radians(60), 0.6, 0.75, 0.3), (math.radians(-60), 0.5, 0.65, -0.3))
    for yaw, h_scale, w_scale, offset in cards:
        u = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
        n = np.array([-math.sin(yaw), 0.0, math.cos(yaw)])
        centre = b + n * offset * w
        h, ww = height * h_scale, w * w_scale
        outline = [(-0.5 * ww, 0.0), (0.5 * ww, 0.0), (0.32 * ww, 0.5 * h), (0.0, h), (-0.32 * ww, 0.5 * h)]
        points = [centre + u * s + np.array([0.0, t, 0.0]) for s, t in outline]
        face(f, 'flame', points, n)
        face(f, 'flame', points, -n)


def _torch(f: Frame, base: Point, axis: Point, length: float, flame: float) -> np.ndarray:
    """A pitch-soaked wooden torch from ``base`` along ``axis``: iron-banded, a charred head with a glowing crown, a flame on top.

    Returns the point at the top of the head, where the flame starts.
    """
    b = np.asarray(base, dtype='f8')
    d = unit(axis)
    n = sides(f, 10, floor=6)
    h = length - 0.17
    profile = [(0.0, 0.0), (0.016, 0.0), (0.0195, 0.7 * h), (0.022, h), (0.03, h + 0.04), (0.043, h + 0.1), (0.0455, h + 0.13),
               (0.037, h + 0.165), (0.0, length)]
    mats = ['oak_dark'] * 3 + ['plain_dark'] * 4 + ['tavern_ember']
    revolve(f, 'oak_dark', b, profile, n, axis=d, materials=mats)
    _band(f, 'iron', b, d, 0.0205, 0.0255, h - 0.045, h - 0.02, 10)
    _band(f, 'iron', b, d, 0.0245, 0.0315, h + 0.012, h + 0.036, 10)
    _band(f, 'iron', b, d, 0.042, 0.049, h + 0.085, h + 0.105, 10)
    top = b + d * length
    flame_cards(f, top + np.array([0.0, 0.004, 0.0]), flame)
    return top


# --- torches ------------------------------------------------------------------------------------


@furnishing('wall_torch', (0.16, 0.75, 0.42), 'a wrought-iron torch bracket bolted to the wall: a back plate with four nails, a scrolled arm and a cresset ring '
            'holding a banded pitch torch that leans out 20 degrees with a flame on top, and a soot streak on the wall above; the origin is at the wall, '
            '+z away from it, the height measured up from the origin')
def wall_torch(f: Frame) -> None:
    lean = math.radians(20)
    d = np.array([0.0, math.cos(lean), math.sin(lean)])
    base = np.array([0.0, 0.13, 0.125])
    length = 0.56
    soot = [(-0.02, 0.5, 0.004), (0.02, 0.5, 0.004), (0.08, 0.62, 0.004), (0.06, 0.74, 0.004), (0.0, 0.82, 0.004), (-0.06, 0.74, 0.004),
            (-0.08, 0.62, 0.004)]
    if f.detail >= 2:
        massing(f, ('iron', (-0.05, 0.04, 0.0), (0.05, 0.47, 0.014)), ('iron', (-0.012, 0.12, 0.0), (0.012, 0.14, 0.13)))
        obox(f, 'oak_dark', base + d * length / 2, _axes(d), (length / 2, 0.03, 0.03))
        flame_cards(f, base + d * length, 0.1)
        face(f, 'plain_dark', [np.asarray(p) for p in soot], np.array([0.0, 0.0, 1.0]))
        return
    _plate(f, 'iron', [(-0.04, 0.04), (0.04, 0.04), (0.05, 0.14), (0.05, 0.34), (0.0, 0.47), (-0.05, 0.34), (-0.05, 0.14)], 0.0, 0.014)
    for x, y in ((-0.03, 0.09), (0.03, 0.09), (-0.03, 0.34), (0.03, 0.34)):
        _spike(f, x, y, 0.014)
    side = _side()
    steps = _count(f, 10)
    _strip(f, 'iron', side.line([(0.014, 0.13), (0.115, 0.13)]), side.normal, 0.022, 0.02)
    _strip(f, 'iron', side.line(_bezier((0.014, 0.33), (0.075, 0.33), (0.02, 0.16), (0.092, 0.141), steps)), side.normal, 0.016, 0.016)
    _strip(f, 'iron', side.line(_bezier((0.014, 0.44), (0.11, 0.46), (0.19, 0.46), (0.18, 0.386), steps)), side.normal, 0.02, 0.018)
    if f.detail == 0:
        _strip(f, 'iron', side.line(_spiral((0.09, 0.385), -0.05, -0.012, math.pi / 2, 1.25, 14)), side.normal, 0.012, 0.012)
    revolve(f, 'iron', base, [(0.0, -0.015), (0.03, -0.015), (0.041, 0.045), (0.034, 0.045), (0.0, 0.0)], sides(f, 10, floor=6), axis=d)
    ring_at = base + d * 0.26
    _hoop(f, 'iron', ring_at, (1.0, 0.0, 0.0), (0.0, -math.sin(lean), math.cos(lean)), 0.036, 0.009, 0.022, 14)
    _torch(f, base, d, length, 0.1)
    face(f, 'plain_dark', [np.asarray(p) for p in soot], np.array([0.0, 0.0, 1.0]))


@furnishing('standing_torch', (0.5, 1.9, 0.5), 'an iron tripod stand, three ring braces and a pole carrying a cresset at 1.6 m with a banded pitch torch and its flame')
def standing_torch(f: Frame) -> None:
    feet = [(0.27 * math.cos(math.radians(90 + 120 * k)), 0.27 * math.sin(math.radians(90 + 120 * k))) for k in range(3)]
    if f.detail >= 2:
        massing(f, ('iron', (-0.02, 0.0, -0.02), (0.02, 1.6, 0.02)), ('iron', (-0.25, 0.0, -0.25), (0.25, 0.04, 0.25)),
                ('plain_dark', (-0.04, 1.55, -0.04), (0.04, 1.84, 0.04)))
        flame_cards(f, (0.0, 1.84, 0.0), 0.075)
        return
    for fx, fz in feet:
        bar(f, 'iron', (fx, 0.02, fz), (0.03 * fx / 0.27, 0.95, 0.03 * fz / 0.27), 0.032, 0.032, bevel=0.004)
        box(f, 'iron', (fx - 0.035, 0.0, fz - 0.035), (fx + 0.035, 0.014, fz + 0.035), bevel=0.003, grain=0)
    n = sides(f, 8, floor=5)
    revolve(f, 'iron', (0.0, 0.55, 0.0), [(0.03, 0.0), (0.025, 0.4), (0.021, 0.97)], n)
    _band(f, 'iron', (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.02, 0.042, 0.92, 0.99, 10)
    for y in (0.62, 0.3):
        r = 0.03 + 0.24 * (0.95 - y) / 0.95
        _hoop(f, 'iron', (0.0, y, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), r, 0.02, 0.014, 18)
    _band(f, 'iron', (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.016, 0.03, 1.28, 1.31, 10)
    revolve(f, 'iron', (0.0, 1.52, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.06, 0.04), (0.07, 0.1), (0.062, 0.1), (0.05, 0.045), (0.0, 0.025)], sides(f, 12, floor=6))
    _hoop(f, 'iron', (0.0, 1.6, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.068, 0.012, 0.02, 14)
    _torch(f, (0.0, 1.55, 0.0), (0.0, 1.0, 0.0), 0.28, 0.075)


@furnishing('fire_basket', (0.64, 1.06, 0.62), 'an iron brazier on three legs, a hooped basket of bars heaped with glowing coals and burning, for the porch and the yard')
def fire_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.3, 0.55, -0.3), (0.3, 0.9, 0.3)), ('iron', (-0.26, 0.0, -0.26), (0.26, 0.55, 0.26)),
                ('tavern_ember', (-0.2, 0.86, -0.2), (0.2, 0.9, 0.2)))
        flame_cards(f, (0.0, 0.88, 0.0), 0.18, 0.22)
        return
    feet = [(math.cos(math.radians(90 + 120 * k)), math.sin(math.radians(90 + 120 * k))) for k in range(3)]
    for cx, cz in feet:
        bar(f, 'iron', (0.26 * cx, 0.01, 0.26 * cz), (0.2 * cx, 0.27, 0.2 * cz), 0.03, 0.03, bevel=0.004)
        bar(f, 'iron', (0.2 * cx, 0.27, 0.2 * cz), (0.12 * cx, 0.56, 0.12 * cz), 0.03, 0.03, bevel=0.004)
        box(f, 'iron', (0.26 * cx - 0.04, 0.0, 0.26 * cz - 0.04), (0.26 * cx + 0.04, 0.016, 0.26 * cz + 0.04), bevel=0.003, grain=0)
    revolve(f, 'iron', (0.0, 0.54, 0.0), [(0.0, 0.0), (0.13, 0.0), (0.2, 0.05), (0.0, 0.05)], sides(f, 14, floor=7))
    rings = ((0.14, 0.56), (0.26, 0.73), (0.3, 0.9))
    for r, y in rings:
        _hoop(f, 'iron', (0.0, y, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), r, 0.025, 0.02, 18)
    for k in range(10 if f.detail == 0 else 6):
        a = 2 * math.pi * k / (10 if f.detail == 0 else 6)
        c, s = math.cos(a), math.sin(a)
        lo, mid, hi = (0.14 * c, 0.56, 0.14 * s), (0.26 * c, 0.73, 0.26 * s), (0.3 * c, 0.9, 0.3 * s)
        bar(f, 'iron', lo, mid, 0.014, 0.014)
        bar(f, 'iron', mid, hi, 0.014, 0.014)
    if f.detail == 0:
        for x in (-1, 1):
            _hoop(f, 'iron', (x * 0.312, 0.84, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), 0.04, 0.01, 0.012, 12)
    revolve(f, 'plain_dark', (0.0, 0.58, 0.0), [(0.0, 0.0), (0.2, 0.0), (0.27, 0.12), (0.26, 0.2), (0.15, 0.25), (0.0, 0.26)], sides(f, 12, floor=6))
    revolve(f, 'tavern_ember', (0.0, 0.82, 0.0), [(0.0, 0.0), (0.2, 0.0), (0.12, 0.04), (0.0, 0.05)], sides(f, 12, floor=6))
    if f.detail == 0:
        for k in range(12):
            a = 2.4 * k
            r = 0.04 + 0.025 * (k % 4) + 0.05 * (k % 2)
            lump = np.array([r * math.cos(a), 0.845 + 0.015 * (k % 3), r * math.sin(a)])
            obox(f, 'tavern_ember' if k % 3 else 'plain_dark', lump, _axes((math.cos(a * 1.7), 0.4, math.sin(a * 1.3))), (0.034, 0.022, 0.028))
    # a low core: a scene that wants the fire to move stands particles over it (openglcontext_towns.heroes.flames)
    flame_cards(f, (0.0, 0.86, 0.0), 0.2, 0.22)
    if f.detail == 0:
        flame_cards(f, (0.11, 0.86, 0.06), 0.14, 0.13)
        flame_cards(f, (-0.1, 0.86, -0.07), 0.12, 0.11)


@furnishing('cresset_hanging', (0.5, 1.2, 0.5), 'an iron fire cage on three chains for a porch ceiling or a stable: the cage hangs at y = 2.2 to 2.6 with flames inside, '
            'the chains meet a ring at y = 3.4; the origin is on the floor under it')
def cresset_hanging(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.22, 2.2, -0.22), (0.22, 2.6, 0.22)), ('iron', (-0.02, 2.6, -0.02), (0.02, 3.4, 0.02)))
        flame_cards(f, (0.0, 2.3, 0.0), 0.28)
        return
    n = sides(f, 12, floor=6)
    revolve(f, 'iron', (0.0, 2.2, 0.0), [(0.0, 0.0), (0.012, 0.0), (0.06, 0.03), (0.1, 0.07), (0.0, 0.07)], n)
    rings = ((0.1, 2.27), (0.22, 2.42), (0.13, 2.59))
    for r, y in rings:
        _hoop(f, 'iron', (0.0, y, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), r, 0.018, 0.014, 16)
    bars = 8 if f.detail == 0 else 5
    for k in range(bars):
        a = 2 * math.pi * k / bars
        c, s = math.cos(a), math.sin(a)
        pts = [(0.1 * c, 2.27, 0.1 * s), (0.22 * c, 2.42, 0.22 * s), (0.13 * c, 2.59, 0.13 * s)]
        bar(f, 'iron', pts[0], pts[1], 0.014, 0.014)
        bar(f, 'iron', pts[1], pts[2], 0.014, 0.014)
    revolve(f, 'tavern_ember', (0.0, 2.28, 0.0), [(0.0, 0.0), (0.09, 0.0), (0.075, 0.03), (0.0, 0.04)], n)
    flame_cards(f, (0.0, 2.3, 0.0), 0.26, 0.15)
    for k in range(3):
        a = 2 * math.pi * k / 3 + math.pi / 6
        top = (0.13 * math.cos(a), 2.6, 0.13 * math.sin(a))
        chain(f, top, (0.0, 3.36, 0.0), link=0.06)
    revolve(f, 'iron', (0.0, 3.34, 0.0), [(0.05, 0.0), (0.075, 0.0), (0.075, 0.03), (0.05, 0.03), (0.05, 0.0)], sides(f, 10, floor=6))
    revolve(f, 'iron', (0.0, 3.36, 0.0), [(0.0, 0.0), (0.012, 0.0), (0.012, 0.04), (0.0, 0.04)], 6)


# --- the hearth ---------------------------------------------------------------------------------


@furnishing('firedogs', (1.3, 0.7, 0.6), 'a pair of iron andirons with scrolled uprights, a spit across their uprights and a charred log laid across their arms, '
            'on a heap of ash and embers; the origin is on the hearth floor and the long axis is x')
def firedogs(f: Frame) -> None:
    xs = (-0.5, 0.5)
    if f.detail >= 2:
        for x in xs:
            massing(f, ('iron', (x - 0.02, 0.0, -0.28), (x + 0.02, 0.04, 0.28)), ('iron', (x - 0.02, 0.0, 0.23), (x + 0.02, 0.7, 0.27)),
                    ('iron', (x - 0.015, 0.28, -0.28), (x + 0.015, 0.32, 0.25)))
        massing(f, ('oak_dark', (-0.6, 0.32, -0.09), (0.6, 0.46, 0.07)), ('iron', (-0.65, 0.44, 0.24), (0.65, 0.47, 0.26)))
        return
    for x in xs:
        inward = -1.0 if x > 0 else 1.0
        bar(f, 'iron', (x, 0.02, -0.27), (x, 0.02, 0.27), 0.04, 0.04, bevel=0.004)
        bar(f, 'iron', (x, 0.15, 0.25), (x, 0.62, 0.25), 0.032, 0.032, bevel=0.004)
        bar(f, 'iron', (x, 0.3, -0.27), (x, 0.3, 0.25), 0.03, 0.03, bevel=0.004)
        bar(f, 'iron', (x, 0.04, -0.27), (x, 0.3, -0.27), 0.03, 0.03)
        bar(f, 'iron', (x, 0.04, 0.0), (x, 0.3, 0.0), 0.022, 0.022)
        side = _side(x)
        _strip(f, 'iron', side.line(_spiral((0.17, 0.62), 0.08, 0.012, 0.0, 1.25, _count(f, 16))), side.normal, 0.024, 0.026)
        _strip(f, 'iron', side.line(_spiral((0.3, 0.15), -0.05, -0.01, math.pi / 2, -1.0, _count(f, 12))), side.normal, 0.02, 0.022)
        bar(f, 'iron', (x + inward * 0.017, 0.43, 0.25), (x + inward * 0.075, 0.43, 0.25), 0.024, 0.016)
    revolve(f, 'iron', (-0.65, 0.452, 0.25), [(0.0, 0.0), (0.011, 0.0), (0.011, 1.3), (0.0, 1.3)], sides(f, 8, floor=5), axis=(1.0, 0.0, 0.0))
    log = [(0.0, 0.0), (0.066, 0.0), (0.072, 0.2), (0.076, 0.55), (0.07, 0.9), (0.062, 1.2), (0.0, 1.2)]
    mats = ['oak_mid', 'oak_dark', 'oak_dark', 'plain_dark', 'oak_dark', 'oak_mid']
    revolve(f, 'oak_dark', (-0.6, 0.385, -0.01), log, sides(f, 12, floor=6), axis=(1.0, 0.0, 0.0), materials=mats)
    ash = [(0.22, 0.0), (0.12, 0.025), (0.0, 0.045)]
    for x, z, s in ((-0.22, 0.0, 1.0), (0.2, -0.12, 0.8), (0.02, 0.12, 0.9)):
        revolve(f, 'wool_grey', (x, 0.0, z), [(r * s, y) for r, y in ash], sides(f, 10, floor=5))
    revolve(f, 'tavern_ember', (0.0, 0.0, -0.01), [(0.11, 0.0), (0.08, 0.02), (0.0, 0.035)], sides(f, 10, floor=5))


@furnishing('fireback', (1.5, 1.0, 0.08), 'a cast-iron plate for the back of a firebox, standing on the floor: an arched plate with a raised border and a coiled wyrm '
            'of bars on a flat plate, its spines up the back')
def fireback(f: Frame) -> None:
    steps = _count(f, 14)
    arch = [(0.75 * math.cos(math.pi * k / steps), 0.82 + 0.18 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
    if f.detail >= 2:
        massing(f, ('iron', (-0.75, 0.0, 0.0), (0.75, 1.0, 0.03)), ('iron', (-0.3, 0.12, 0.03), (0.3, 0.8, 0.07)))
        return
    _plate(f, 'iron', [(-0.75, 0.0), (0.75, 0.0), *arch], 0.0, 0.03)
    front = _front(0.0425)
    border = [(-0.66, 0.08), (0.66, 0.08)] + [(0.66 * math.cos(math.pi * k / steps), 0.82 + 0.1 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
    _strip(f, 'iron', front.line(border), front.normal, 0.05, 0.025, closed=True)
    if f.detail == 0:
        inner = [(-0.58, 0.16), (0.58, 0.16)] + [(0.58 * math.cos(math.pi * k / steps), 0.82 + 0.06 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
        _strip(f, 'iron', _front(0.0375).line(inner), front.normal, 0.014, 0.015, closed=True)
        for x, y in ((-0.66, 0.08), (0.66, 0.08), (-0.66, 0.82), (0.66, 0.82)):
            _dome(f, 'iron', (x, y, 0.055), (0.0, 0.0, 1.0), 0.03, 0.02, 8)
    body = _front(0.05)
    count = _count(f, 44, 14)
    centre = (-0.05, 0.42)
    coil = _spiral(centre, 0.04, 0.27, math.pi, 1.5, count)
    neck = _bezier(coil[-1], (coil[-1][0], coil[-1][1] + 0.2), (coil[-1][0], 0.8), (0.12, 0.8), _count(f, 10))
    path = coil + neck[1:]
    widths = [0.012 + 0.07 * min(1.0, k / (0.8 * count)) for k in range(len(coil))] + [0.082 - 0.02 * k / (len(neck) - 1) for k in range(1, len(neck))]
    _strip(f, 'iron', body.line(path), body.normal, widths, 0.04)
    head = np.array([0.12, 0.8])
    outline = [(head[0] - a, head[1] + b) for a, b in ((-0.0, -0.045), (0.07, -0.032), (0.14, -0.012), (0.14, 0.014), (0.07, 0.034), (0.0, 0.05))]
    extrude(f, 'iron', outline, (0.0, 0.0, 0.03), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.042))
    if f.detail > 0:
        return
    _dome(f, 'iron', (head[0] - 0.05, head[1] + 0.015, 0.072), (0.0, 0.0, 1.0), 0.01, 0.008, 8)
    for k in range(6, len(coil) - 2, 3):
        p = np.array(coil[k])
        out = unit(p - np.array(centre))
        along = np.array([-out[1], out[0]])
        edge = p + out * widths[k] / 2
        base = np.array([edge[0], edge[1], 0.03])
        extrude(f, 'iron', [(-0.018, 0.0), (0.018, 0.0), (0.0, 0.045)], base, (along[0], along[1], 0.0), (out[0], out[1], 0.0), (0.0, 0.0, 0.045))


@furnishing('iron_hooks', (0.8, 0.35, 0.2), 'an iron rail pinned to the wall with four forged hooks that drop from it and turn up at the tip; the origin is at the wall')
def iron_hooks(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.4, 0.28, 0.0), (0.4, 0.35, 0.02)))
        for x in (-0.27, -0.09, 0.09, 0.27):
            massing(f, ('iron', (x - 0.01, 0.1, 0.0), (x + 0.01, 0.33, 0.18)))
        return
    box(f, 'iron', (-0.4, 0.28, 0.0), (0.4, 0.35, 0.02), bevel=0.004, grain=0)
    for x in (-0.36, -0.12, 0.12, 0.36):
        _spike(f, x, 0.315, 0.02, head=0.012)
    for x in (-0.27, -0.09, 0.09, 0.27):
        side = _side(x)
        steps = _count(f, 8)
        run = [(0.015, 0.31), (0.10, 0.31)] + _arc((0.10, 0.25), 0.06, math.pi / 2, 0.0, steps)[1:] + [(0.16, 0.08)]
        run += _arc((0.11, 0.08), 0.05, 0.0, -math.pi, steps)[1:] + [(0.06, 0.14)]
        _strip(f, 'iron', side.line(run), side.normal, 0.014, 0.014)
        _dome(f, 'iron', side.at(0.06, 0.14) + np.array([0.0, 0.0, 0.0]), (0.0, 1.0, 0.0), 0.014, 0.012, 8)


@furnishing('candle_arm', (0.45, 0.5, 0.45), 'a wrought double arm on a wall plate: two scrolled arms curve out to drip dishes and spikes, each with a lit candle; the origin is at the wall')
def candle_arm(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.05, 0.0, 0.0), (0.05, 0.46, 0.014)), ('iron', (-0.18, 0.23, 0.0), (0.18, 0.26, 0.34)))
        for s in (-1, 1):
            massing(f, ('candle', (s * 0.17 - 0.02, 0.27, 0.31), (s * 0.17 + 0.02, 0.39, 0.35)))
        return
    _plate(f, 'iron', [(-0.04, 0.0), (0.04, 0.0), (0.05, 0.1), (0.05, 0.3), (0.0, 0.46), (-0.05, 0.3), (-0.05, 0.1)], 0.0, 0.014)
    revolve(f, 'iron', (0.0, 0.46, 0.007), [(0.0, 0.0), (0.016, 0.01), (0.02, 0.03), (0.012, 0.045), (0.0, 0.05)], sides(f, 8, floor=5))
    for x, y in ((-0.03, 0.06), (0.03, 0.06), (-0.03, 0.3), (0.03, 0.3)):
        _spike(f, x, y, 0.014, head=0.01)
    plan = _plan(0.24)
    for s in (-1, 1):
        curve = [(s * a, b) for a, b in _bezier((0.0, 0.014), (-0.1, 0.014), (-0.05, 0.27), (-0.17, 0.33), _count(f, 14))]
        _strip(f, 'iron', plan.line([(-a, b) for a, b in curve]), plan.normal, 0.016, 0.018)
        if f.detail == 0:
            scroll = [(s * a, b) for a, b in _spiral((-0.075, 0.085), 0.05, 0.01, 0.0, 1.25, 12)]
            _strip(f, 'iron', plan.line([(-a, b) for a, b in scroll]), plan.normal, 0.01, 0.012)
        x, z = s * 0.17, 0.33
        revolve(f, 'iron', (x, 0.24, z), [(0.0, 0.0), (0.05, 0.0), (0.055, 0.008), (0.05, 0.012), (0.03, 0.01), (0.0, 0.01)], sides(f, 12, floor=6))
        revolve(f, 'iron', (x, 0.25, z), [(0.0, 0.0), (0.008, 0.0), (0.008, 0.03), (0.0, 0.03)], 4)
        candle(f, x, 0.25, z, 0.12, 0.017)


# --- doors and windows --------------------------------------------------------------------------


def _strap(f: Frame, y: float, x0: float, x1: float, half: float) -> None:
    """A strap hinge on a door at height ``y`` from the hinge edge ``x0`` to ``x1``: tapering, rivetted, ending in a spade, rolled about the pintle."""
    he = half * 0.45
    extrude(f, 'iron', [(x0, y - half), (x1 - 0.07, y - he), (x1 - 0.07, y + he), (x0, y + half)], (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.014))
    extrude(f, 'iron', [(x1 - 0.1, y), (x1 - 0.05, y - 0.034), (x1 + 0.01, y), (x1 - 0.05, y + 0.034)], (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 0.014))
    revolve(f, 'iron', (x0 + 0.004, y - 0.045, 0.012), [(0.0, 0.0), (0.026, 0.0), (0.026, 0.09), (0.0, 0.09)], sides(f, 10, floor=6))
    revolve(f, 'iron', (x0 + 0.004, y + 0.045, 0.012), [(0.0, 0.0), (0.009, 0.0), (0.009, 0.035), (0.0, 0.035)], 6)
    for k in range(5):
        x = x0 + 0.13 + (x1 - x0 - 0.3) * k / 4
        _dome(f, 'iron', (x, y, 0.014), (0.0, 0.0, 1.0), 0.013, 0.01, 6)


@furnishing('door_furniture', (1.7, 2.5, 0.12), 'ironwork for the inside face of a 1.7 m door leaf: two long strap hinges on pintles, a latch bar, a ring handle on a back plate, '
            'a knocker ring on a boss and a border of studs; the origin is at the foot of the leaf, at its centre, on the face; the leaf is not part of it')
def door_furniture(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.86, 0.3, 0.0), (0.12, 0.4, 0.016)), ('iron', (-0.86, 2.1, 0.0), (0.12, 2.2, 0.016)),
                ('iron', (0.5, 1.0, 0.0), (0.85, 1.34, 0.05)), ('iron', (-0.07, 1.4, 0.0), (0.07, 1.64, 0.1)))
        return
    _strap(f, 0.35, -0.84, 0.12, 0.048)
    _strap(f, 2.15, -0.84, 0.12, 0.048)
    plate = [(0.56, 0.98), (0.68, 0.98), (0.7, 1.1), (0.68, 1.22), (0.56, 1.22), (0.54, 1.1)]
    extrude(f, 'iron', plate, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.01))
    _dome(f, 'iron', (0.62, 1.1, 0.01), (0.0, 0.0, 1.0), 0.03, 0.03, 8)
    for x, y in ((0.575, 1.0), (0.665, 1.0), (0.575, 1.2), (0.665, 1.2)):
        _dome(f, 'iron', (x, y, 0.01), (0.0, 0.0, 1.0), 0.009, 0.008, 6)
    _hoop(f, 'iron', (0.62, 1.04, 0.06), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.05, 0.012, 0.014, 16)
    bar(f, 'iron', (0.5, 1.29, 0.014), (0.85, 1.29, 0.014), 0.018, 0.016, bevel=0.003)
    box(f, 'iron', (0.78, 1.2, 0.0), (0.84, 1.36, 0.036), bevel=0.003)
    _dome(f, 'iron', (0.52, 1.29, 0.022), (0.0, 0.0, 1.0), 0.018, 0.014, 8)
    _dome(f, 'iron', (0.0, 1.6, 0.0), (0.0, 0.0, 1.0), 0.055, 0.085, 10)
    _hoop(f, 'iron', (0.0, 1.5, 0.09), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.075, 0.014, 0.016, 18)
    _dome(f, 'iron', (0.0, 1.4, 0.0), (0.0, 0.0, 1.0), 0.026, 0.02, 8)
    stride = 1 if f.detail == 0 else 2
    studs = [(-0.72 + 0.144 * k, y) for y in (0.08, 2.42) for k in range(11)] + [(0.78, 0.3 + 0.2 * k) for k in range(10) if not 0.9 < 0.3 + 0.2 * k < 1.45]
    for x, y in studs[::stride]:
        _dome(f, 'iron', (x, y, 0.0), (0.0, 0.0, 1.0), 0.016, 0.014, 6)
        if f.detail > 0:
            f.quad('iron', (x - 0.01, y - 0.01, 0.01), (x + 0.01, y - 0.01, 0.01), (x + 0.01, y + 0.01, 0.01), (x - 0.01, y + 0.01, 0.01))


@furnishing('boot_scraper', (0.35, 0.3, 0.2), 'an iron blade on two posts set in a stone block, with scrolled stays and ball finials; stands by a door')
def boot_scraper(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('stone_grey', (-0.175, 0.0, -0.1), (0.175, 0.1, 0.1)), ('iron', (-0.15, 0.1, -0.012), (-0.11, 0.3, 0.012)),
                ('iron', (0.11, 0.1, -0.012), (0.15, 0.3, 0.012)), ('iron', (-0.12, 0.15, -0.005), (0.12, 0.2, 0.005)))
        return
    box(f, 'stone_grey', (-0.175, 0.0, -0.1), (0.175, 0.1, 0.1), bevel=0.01, grain=0)
    for s in (-1, 1):
        x = s * 0.13
        bar(f, 'iron', (x, 0.095, 0.0), (x, 0.27, 0.0), 0.024, 0.024, bevel=0.003)
        revolve(f, 'iron', (x, 0.27, 0.0), [(0.0, 0.0), (0.016, 0.005), (0.022, 0.02), (0.016, 0.035), (0.0, 0.04)], sides(f, 8, floor=5))
        side = _side(x)
        for sign in (1, -1):
            curl = [(sign * a, b) for a, b in _spiral((0.05, 0.2), -0.05, -0.01, math.pi, 1.25, _count(f, 12))]
            _strip(f, 'iron', side.line(curl), side.normal, 0.012, 0.014)
    bar(f, 'iron', (-0.13, 0.17, 0.0), (0.13, 0.17, 0.0), 0.012, 0.05, bevel=0.002)
    box(f, 'pewter', (-0.12, 0.195, -0.0055), (0.12, 0.199, 0.0055))
    bar(f, 'iron', (-0.13, 0.115, 0.0), (0.13, 0.115, 0.0), 0.012, 0.016)


@furnishing('hitching_ring', (0.25, 0.25, 0.1), 'a heavy ring hanging from a staple in a hexagonal iron plate with four nails, for a wall; the origin is at the wall')
def hitching_ring(f: Frame) -> None:
    lean = math.radians(15)
    down = np.array([0.0, -math.cos(lean), math.sin(lean)])
    staple = np.array([0.0, 0.25, 0.03])
    if f.detail >= 2:
        massing(f, ('iron', (-0.065, 0.17, 0.0), (0.065, 0.29, 0.012)), ('iron', (-0.1, 0.05, 0.02), (0.1, 0.25, 0.04)))
        return
    _plate(f, 'iron', [(-0.04, 0.17), (0.04, 0.17), (0.065, 0.23), (0.04, 0.29), (-0.04, 0.29), (-0.065, 0.23)], 0.0, 0.012)
    for x, y in ((-0.032, 0.19), (0.032, 0.19), (-0.032, 0.27), (0.032, 0.27)):
        _spike(f, x, y, 0.012, head=0.01, shank=0.02)
    side = _side()
    _strip(f, 'iron', side.line([(0.012, 0.25), (0.03, 0.25)]), side.normal, 0.014, 0.014)
    _hoop(f, 'iron', staple + down * 0.1, (1.0, 0.0, 0.0), down, 0.1, 0.022, 0.022, 20)


@furnishing('window_grille', (0.8, 1.3, 0.1), 'wrought iron window bars in a flat-bar frame with a mid rail, hinge straps on one side and a box lock on the other, '
            'for the stable window; the origin is at the wall')
def window_grille(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.4, 0.0, 0.0), (0.4, 0.04, 0.03)), ('iron', (-0.4, 1.26, 0.0), (0.4, 1.3, 0.03)), ('iron', (-0.4, 0.04, 0.0), (-0.36, 1.26, 0.03)),
                ('iron', (0.36, 0.04, 0.0), (0.4, 1.26, 0.03)), ('iron', (0.3, 0.58, 0.0), (0.4, 0.72, 0.09)), ('iron', (-0.3, 0.04, 0.01), (0.3, 1.26, 0.02)))
        return
    box(f, 'iron', (-0.4, 0.0, 0.0), (0.4, 0.04, 0.03), bevel=0.004, grain=0)
    box(f, 'iron', (-0.4, 1.26, 0.0), (0.4, 1.3, 0.03), bevel=0.004, grain=0)
    box(f, 'iron', (-0.4, 0.04, 0.0), (-0.36, 1.26, 0.03), bevel=0.004)
    box(f, 'iron', (0.36, 0.04, 0.0), (0.4, 1.26, 0.03), bevel=0.004)
    box(f, 'iron', (-0.36, 0.635, 0.006), (0.36, 0.665, 0.024), bevel=0.003, grain=0)
    for k in range(7):
        x = -0.3 + 0.1 * k
        box(f, 'iron', (x - 0.008, 0.04, 0.007), (x + 0.008, 1.26, 0.023), grain=1)
        box(f, 'iron', (x - 0.014, 0.62, 0.002), (x + 0.014, 0.68, 0.028), bevel=0.003)
    for x, y in ((-0.38, 0.02), (0.38, 0.02), (-0.38, 1.28), (0.38, 1.28)):
        _spike(f, x, y, 0.03, head=0.012, shank=0.05)
    for y in (0.2, 1.08):
        box(f, 'iron', (-0.4, y - 0.02, 0.03), (-0.14, y + 0.02, 0.042), bevel=0.003, grain=0)
        revolve(f, 'iron', (-0.4, y - 0.04, 0.036), [(0.0, 0.0), (0.016, 0.0), (0.016, 0.08), (0.0, 0.08)], sides(f, 8, floor=5))
        _dome(f, 'iron', (-0.2, y, 0.042), (0.0, 0.0, 1.0), 0.011, 0.008, 6)
    box(f, 'iron', (0.28, 0.58, 0.03), (0.4, 0.72, 0.09), bevel=0.006, grain=0)
    box(f, 'pewter', (0.325, 0.62, 0.09), (0.355, 0.68, 0.094))
    f.quad('plain_dark', (0.337, 0.625, 0.0945), (0.343, 0.625, 0.0945), (0.343, 0.675, 0.0945), (0.337, 0.675, 0.0945))
    box(f, 'iron', (0.18, 0.64, 0.03), (0.3, 0.66, 0.04), bevel=0.003, grain=0)


# --- forged fittings ----------------------------------------------------------------------------


@furnishing('pot_trammel', (0.23, 1.28, 0.04), 'an adjustable pot hook: a ratcheted bar with a hook over the crane bar at y = 2.1 and a sliding sleeve carrying the pot '
            'hook; hangs from y = 2.17 down to y = 0.9, the origin on the floor under it')
def pot_trammel(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.014, 0.9, -0.006), (0.014, 2.1, 0.006)), ('iron', (-0.1, 1.0, -0.006), (0.1, 1.4, 0.006)))
        return
    box(f, 'iron', (-0.014, 0.9, -0.006), (0.014, 2.1, 0.006), bevel=0.002)
    front = _front()
    steps = _count(f, 10)
    top = [(0.0, 2.0), (0.0, 2.12)] + _arc((0.05, 2.12), 0.05, math.pi, 0.0, steps)[1:] + [(0.1, 2.06)]
    _strip(f, 'iron', front.line(top), front.normal, 0.016, 0.012)
    if f.detail == 0:
        for k in range(18):
            y = 1.9 - 0.055 * k
            extrude(f, 'iron', [(0.014, y), (0.036, y - 0.03), (0.014, y - 0.03)], (0.0, 0.0, -0.006), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.012))
    box(f, 'iron', (-0.026, 1.28, -0.015), (0.026, 1.42, 0.015), bevel=0.004)
    _dome(f, 'iron', (0.0, 1.35, 0.015), (0.0, 0.0, 1.0), 0.012, 0.01, 8)
    low = [(0.0, 1.3), (0.0, 1.1)] + _arc((-0.055, 1.1), 0.055, 0.0, -math.pi, steps)[1:] + [(-0.11, 1.18)]
    _strip(f, 'iron', front.line(low), front.normal, 0.018, 0.014)
    _hoop(f, 'iron', (0.0, 0.93, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.022, 0.008, 0.01, 10)


@furnishing('bell_bracket', (0.28, 0.7, 0.38), 'a brass bell hung from a scrolled wrought-iron bracket on a wall plate, with a clapper and a pull cord that hangs to near the floor; '
            'the origin is at the wall')
def bell_bracket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.05, 0.4, 0.0), (0.05, 0.7, 0.014)), ('iron', (-0.012, 0.62, 0.0), (0.012, 0.66, 0.22)),
                ('brass', (-0.13, 0.31, 0.09), (0.13, 0.56, 0.35)))
        return
    _plate(f, 'iron', [(-0.04, 0.4), (0.04, 0.4), (0.05, 0.5), (0.05, 0.62), (0.0, 0.7), (-0.05, 0.62), (-0.05, 0.5)], 0.0, 0.014)
    for x, y in ((-0.03, 0.45), (0.03, 0.45), (-0.03, 0.62), (0.03, 0.62)):
        _spike(f, x, y, 0.014, head=0.01)
    side = _side()
    steps = _count(f, 12)
    _strip(f, 'iron', side.line(_bezier((0.014, 0.63), (0.09, 0.66), (0.16, 0.66), (0.22, 0.63), steps)), side.normal, 0.02, 0.018)
    _strip(f, 'iron', side.line(_bezier((0.014, 0.5), (0.1, 0.5), (0.07, 0.6), (0.17, 0.645), steps)), side.normal, 0.014, 0.014)
    if f.detail == 0:
        _strip(f, 'iron', side.line(_spiral((0.07, 0.57), 0.035, 0.008, -math.pi / 2, 1.25, 12)), side.normal, 0.01, 0.01)
    _hoop(f, 'iron', (0.0, 0.6, 0.22), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), 0.03, 0.01, 0.012, 12)
    n = sides(f, 14, floor=7)
    outer = [(0.13, 0.0), (0.124, 0.03), (0.1, 0.1), (0.075, 0.17), (0.05, 0.21), (0.03, 0.235), (0.0, 0.24)]
    inner = [(0.0, 0.24), (0.026, 0.222), (0.045, 0.2), (0.068, 0.165), (0.092, 0.1), (0.114, 0.03), (0.118, 0.0)]
    revolve(f, 'brass', (0.0, 0.31, 0.22), [*outer, *inner], n)
    bar(f, 'iron', (0.0, 0.545, 0.22), (0.0, 0.58, 0.22), 0.016, 0.016)
    revolve(f, 'iron', (0.0, 0.3, 0.22), [(0.0, 0.0), (0.02, 0.01), (0.022, 0.035), (0.0, 0.06)], sides(f, 8, floor=5))
    revolve(f, 'sack', (0.0, 0.03, 0.22), [(0.007, 0.0), (0.007, 0.27)], 5)
    revolve(f, 'sack', (0.0, 0.01, 0.22), [(0.0, 0.0), (0.018, 0.01), (0.02, 0.03), (0.0, 0.045)], sides(f, 8, floor=5))


@furnishing('lantern_pole', (0.06, 2.29, 0.2), 'an ash pole with an iron ferrule and a forged hook for lifting lanterns down, leaning against the wall: the head touches the wall at the top; '
            'the origin is at the wall')
def lantern_pole(f: Frame) -> None:
    foot = np.array([0.0, 0.0, 0.17])
    head = np.array([0.0, 2.1, 0.03])
    d = unit(head - foot)
    if f.detail >= 2:
        obox(f, 'oak_weathered', (foot + head) / 2, _axes(d), (float(np.linalg.norm(head - foot)) / 2, 0.02, 0.02))
        massing(f, ('iron', (-0.012, 2.1, 0.02), (0.012, 2.3, 0.12)))
        return
    n = sides(f, 8, floor=5)
    length = float(np.linalg.norm(head - foot))
    revolve(f, 'oak_weathered', foot, [(0.0, 0.0), (0.024, 0.0), (0.026, 0.4), (0.022, 1.4), (0.019, length), (0.0, length)], n, axis=d)
    _band(f, 'iron', foot, d, 0.022, 0.03, 0.0, 0.09, 8)
    if f.detail == 0:
        _band(f, 'iron', foot, d, 0.017, 0.026, length - 0.2, length - 0.02, 8)
        _band(f, 'leather', foot, d, 0.022, 0.028, 1.0, 1.3, 8)
    side = _side()
    steps = _count(f, 10)
    tip = (head[2], head[1])
    run = [(tip[0], tip[1] + 0.02), (tip[0] + 0.01, tip[1] + 0.12)] + _arc((tip[0] + 0.065, tip[1] + 0.12), 0.055, math.pi, 0.0, steps)[1:] + [(tip[0] + 0.12, tip[1] + 0.06)]
    _strip(f, 'iron', side.line(run), side.normal, 0.016, 0.016)
    _dome(f, 'iron', side.at(tip[0] + 0.12, tip[1] + 0.06), (0.0, -1.0, 0.0), 0.014, 0.014, 8)


@furnishing('fire_irons', (0.35, 0.84, 0.26), 'a stand for the hearth tools: a weighted foot, a post with a scrolled cross arm, and a poker, tongs and shovel hanging from hooks')
def fire_irons(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.13, 0.0, -0.13), (0.13, 0.03, 0.13)), ('iron', (-0.014, 0.03, -0.014), (0.014, 0.74, 0.014)),
                ('iron', (-0.16, 0.72, -0.01), (0.16, 0.75, 0.01)), ('iron', (-0.125, 0.1, -0.01), (-0.095, 0.7, 0.01)),
                ('iron', (-0.02, 0.08, -0.01), (0.02, 0.7, 0.01)), ('iron', (0.07, 0.1, -0.01), (0.15, 0.7, 0.01)))
        return
    n = sides(f, 12, floor=6)
    revolve(f, 'iron', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.13, 0.0), (0.13, 0.02), (0.08, 0.035), (0.0, 0.035)], n)
    revolve(f, 'iron', (0.0, 0.03, 0.0), [(0.022, 0.0), (0.014, 0.1), (0.012, 0.72), (0.0, 0.72)], sides(f, 8, floor=5))
    bar(f, 'iron', (-0.15, 0.74, 0.0), (0.15, 0.74, 0.0), 0.018, 0.018, bevel=0.003)
    front = _front()
    for s in (-1, 1):
        scroll = [(s * a, b) for a, b in _spiral((0.15, 0.79), -0.04, -0.01, -math.pi / 2, 1.0, _count(f, 10))]
        _strip(f, 'iron', front.line([(s * 0.15, 0.74), *scroll]), front.normal, 0.01, 0.012)
    thin = sides(f, 6, floor=4)
    # poker: a rod with a ring head and a point
    x = -0.11
    revolve(f, 'iron', (x, 0.08, 0.0), [(0.0, 0.0), (0.008, 0.05), (0.008, 0.62), (0.0, 0.62)], thin)
    if f.detail == 0:
        _hoop(f, 'iron', (x, 0.7, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.022, 0.008, 0.008, 10)
    # tongs: two legs crossed at a rivet, rings at the handles
    for sgn in (-1, 1):
        bar(f, 'iron', (0.0, 0.47, 0.0), (sgn * 0.035, 0.7, 0.0), 0.012, 0.01)
        bar(f, 'iron', (0.0, 0.47, 0.0), (-sgn * 0.016, 0.09, 0.0), 0.012, 0.01)
    _dome(f, 'iron', (0.0, 0.47, 0.007), (0.0, 0.0, 1.0), 0.012, 0.008, 8)
    # shovel: a rod and a flat blade
    x = 0.11
    revolve(f, 'iron', (x, 0.28, 0.0), [(0.0, 0.0), (0.008, 0.0), (0.008, 0.42), (0.0, 0.42)], thin)
    box(f, 'iron', (x - 0.04, 0.09, -0.004), (x + 0.04, 0.29, 0.004), bevel=0.002)
    if f.detail == 0:
        _hoop(f, 'iron', (x, 0.73, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.02, 0.008, 0.008, 10)
