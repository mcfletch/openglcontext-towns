"""Tracery: the flowing bars of the elvish church, as strokes on a wall, and the stone ribbons they become.

A :class:`Stroke` is a line in a wall's coordinates ``(s, t)`` with the width of its bar and a rank: 0 for the bars that carry the figure, 1 for those that
fill it, 2 for the finest cusps and veins. The figures here return strokes for one opening, and :func:`ribbons` draws them as bars of stone (or of silver, on
the doors) with a face front and back and two sides. A level of detail further off draws the lower ranks only, in longer pieces.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from opengl_extrusions import Primitive

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.arches import Arch
from openglcontext_towns.parts import WallFrame

__all__ = ['Stroke', 'head_lace', 'window_lace', 'wheel_lace', 'parapet_lace', 'tree_lace', 'portal_lace', 'crest_lace', 'finial_lace', 'of_rank', 'shifted', 'between', 'outside', 'ribbons', 'dress', 'PENDANT', 'BAR']

#: How far a pendant drop hangs below the line a hanging screen starts at.
PENDANT = 0.45
#: The material of a stone bar.
BAR = 'marble_carved'


@dataclass(frozen=True, eq=False)
class Stroke:
    """A bar ``width`` metres wide along ``points`` (an ``(n, 2)`` array of ``(s, t)``)."""

    points: np.ndarray
    width: float
    rank: int = 0


def of_rank(strokes: Sequence[Stroke], rank: int) -> list[Stroke]:
    """The strokes of ``rank`` and below."""
    return [s for s in strokes if s.rank <= rank]


def shifted(strokes: Sequence[Stroke], ds: float, dt: float = 0.0) -> list[Stroke]:
    """The strokes moved ``ds`` along the wall and ``dt`` up."""
    return [Stroke(s.points + [ds, dt], s.width, s.rank) for s in strokes]


def _runs(stroke: Stroke, keep: Callable[[np.ndarray, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]) -> list[Stroke]:
    """The stretches of ``stroke`` for which ``keep(a, b)`` returns a piece of each segment ``a`` to ``b`` (or None), joined where they meet."""
    out: list[Stroke] = []
    run: list[np.ndarray] = []
    for a, b in zip(stroke.points[:-1], stroke.points[1:]):
        for piece in keep(a, b):
            if run and np.allclose(run[-1], piece[0]):
                run.append(piece[1])
            else:
                if len(run) > 1:
                    out.append(Stroke(np.array(run), stroke.width, stroke.rank))
                run = [piece[0], piece[1]]
    if len(run) > 1:
        out.append(Stroke(np.array(run), stroke.width, stroke.rank))
    return out


def _span(a: np.ndarray, b: np.ndarray, low: float, high: float, axis: int) -> tuple[float, float] | None:
    """The part ``(u0, u1)`` of the segment ``a`` to ``b`` whose coordinate ``axis`` lies between ``low`` and ``high``."""
    d = float(b[axis] - a[axis])
    if abs(d) < 1e-12:
        return (0.0, 1.0) if low <= a[axis] <= high else None
    u0, u1 = sorted(((low - a[axis]) / d, (high - a[axis]) / d))
    u0, u1 = max(u0, 0.0), min(u1, 1.0)
    return (float(u0), float(u1)) if u1 - u0 > 1e-9 else None


def between(strokes: Sequence[Stroke], s0: float, s1: float) -> list[Stroke]:
    """The strokes cut to ``s0 <= s <= s1``."""
    def keep(a, b):
        part = _span(a, b, s0, s1, 0)
        return [] if part is None else [(a + (b - a) * part[0], a + (b - a) * part[1])]

    return [piece for stroke in strokes for piece in _runs(stroke, keep)]


def outside(strokes: Sequence[Stroke], s0: float, s1: float, t0: float, t1: float) -> list[Stroke]:
    """The strokes with what lies inside the rectangle ``s0..s1`` by ``t0..t1`` cut away."""
    def keep(a, b):
        across, up = _span(a, b, s0, s1, 0), _span(a, b, t0, t1, 1)
        hidden = None
        if across is not None and up is not None:
            u0, u1 = max(across[0], up[0]), min(across[1], up[1])
            hidden = (u0, u1) if u1 - u0 > 1e-9 else None
        if hidden is None:
            return [(a, b)]
        parts = ((0.0, hidden[0]), (hidden[1], 1.0))
        return [(a + (b - a) * u0, a + (b - a) * u1) for u0, u1 in parts if u1 - u0 > 1e-9]

    return [piece for stroke in strokes for piece in _runs(stroke, keep)]


# ---- curves ----------------------------------------------------------------------------------------------------------------------------

def _bezier(p0: ArrayLike, p1: ArrayLike, p2: ArrayLike, p3: ArrayLike, count: int = 12) -> np.ndarray:
    t = np.linspace(0.0, 1.0, count + 1)[:, None]
    a, b, c, d = (np.asarray(p, dtype='f8') for p in (p0, p1, p2, p3))
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d


def _circle(centre: ArrayLike, radius: float, count: int = 24, start: float = 0.0, sweep: float = 2.0 * math.pi) -> np.ndarray:
    a = start + np.linspace(0.0, sweep, count + 1)
    return np.asarray(centre, dtype='f8') + radius * np.stack([np.cos(a), np.sin(a)], axis=1)


def _arch_line(arch: Arch, count: int = 20) -> np.ndarray:
    return np.asarray(arch.points(count), dtype='f8')


def _leaf(base: ArrayLike, tip: ArrayLike, belly: float, width: float, rank: int = 1) -> list[Stroke]:
    """A pointed leaf from ``base`` to ``tip``, ``belly`` wide on each side, with its midrib."""
    foot, point = np.asarray(base, dtype='f8'), np.asarray(tip, dtype='f8')
    along = point - foot
    across = np.array([-along[1], along[0]]) / max(float(np.linalg.norm(along)), 1e-9) * belly
    sides = [Stroke(_bezier(foot, foot + along * 0.2 + across * 1.3, foot + along * 0.7 + across, point, 8), width, rank),
             Stroke(_bezier(foot, foot + along * 0.2 - across * 1.3, foot + along * 0.7 - across, point, 8), width, rank)]
    return [*sides, Stroke(_bezier(foot, foot + along * 0.35, foot + along * 0.6, foot + along * 0.85, 4), width * 0.6, 2)]


def _cusps(line: np.ndarray, inward_to: ArrayLike, size: float, depth: float, width: float, rank: int = 2) -> list[Stroke]:
    """A scalloped edge hanging from ``line`` toward the point ``inward_to``: arcs ``size`` long that reach ``depth`` in."""
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    run = np.concatenate([[0.0], np.cumsum(steps)])
    count = max(2, int(round(run[-1] / size)))
    count += count % 2
    marks = np.linspace(0.0, run[-1], count + 1)
    nodes = np.stack([np.interp(marks, run, line[:, 0]), np.interp(marks, run, line[:, 1])], axis=1)
    out = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        middle = (a + b) / 2.0
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / max(float(np.linalg.norm(edge)), 1e-9)
        if float(np.dot(np.asarray(inward_to) - middle, normal)) < 0.0:
            normal = -normal
        out.append(Stroke(_bezier(a, a + normal * depth * 1.33, b + normal * depth * 1.33, b, 6), width, rank))
    return out


def _flower(centre: ArrayLike, radius: float, petals: int, width: float) -> list[Stroke]:
    """A ring holding pointed petals about a small eye."""
    centre = np.asarray(centre, dtype='f8')
    out = [Stroke(_circle(centre, radius, 32), width * 1.4, 0), Stroke(_circle(centre, radius * 0.2, 12), width * 0.8, 1)]
    for k in range(petals):
        a = math.pi / 2.0 + 2.0 * math.pi * k / petals
        d = np.array([math.cos(a), math.sin(a)])
        out += _leaf(centre + d * radius * 0.2, centre + d * radius * 0.94, radius * 0.9 * math.pi / petals * 0.62, width * 0.7, 1)
    return out


def _mirror(strokes: Sequence[Stroke], middle: float) -> list[Stroke]:
    return [Stroke(s.points * [-1.0, 1.0] + [2.0 * middle, 0.0], s.width, s.rank) for s in strokes]


def _inset(arch: Arch, by: float) -> Arch:
    return Arch(arch.centre, arch.span - 2.0 * by, arch.spring, arch.rise - by * 1.3, arch.sharp)


# ---- figures ---------------------------------------------------------------------------------------------------------------------------

def _lancet(centre: float, span: float, spring: float, rise: float, sharp: float, width: float) -> list[Stroke]:
    """A daughter arch with a scalloped edge, two lesser arches inside it and a leaf standing in its head."""
    arch = Arch(centre, span, spring, rise, sharp)
    line = _arch_line(arch)
    out = [Stroke(line, width, 0)]
    out += _cusps(_arch_line(_inset(arch, width * 0.6)), (centre, spring), span * 0.17, span * 0.065, width * 0.45)
    for side in (-1.0, 1.0):
        small = Arch(centre + side * span * 0.23, span * 0.42, spring, rise * 0.44, sharp)
        out.append(Stroke(_arch_line(small, 10), width * 0.6, 1))
        out += _cusps(_arch_line(_inset(small, width * 0.4), 10), (small.centre, spring), span * 0.12, span * 0.045, width * 0.35)
    out += _leaf((centre, spring + rise * 0.4), (centre, spring + rise * 0.86), span * 0.13, width * 0.55)
    return out


def head_lace(arch: Arch, bottom: float, *, bar: float = 0.085) -> list[Stroke]:
    """The head of ``arch`` filled from the height ``bottom``: a scalloped rim, two daughter arches, a flower under the crown, leaves
    between them and a drop hanging where the daughters meet."""
    a, c = arch.span / 2.0, arch.centre
    rim = _inset(arch, bar / 2.0)
    line = _arch_line(rim, 28)
    if bottom < rim.spring:
        line = np.concatenate([[[rim.left, bottom]], line, [[rim.right, bottom]]])
    else:
        line = line[line[:, 1] >= bottom - 1e-9]
    out = [Stroke(line, bar, 0)]
    out += _cusps(_arch_line(_inset(arch, bar * 1.2), 28), (c, arch.spring), 0.34, 0.13, bar * 0.4)
    inner = _inset(arch, bar)
    foot = max(bottom, arch.spring)
    daughter_rise = (arch.crown - foot) * 0.5
    reach = min(inner.half_width(foot), a - bar)
    for side in (-1.0, 1.0):
        out += _lancet(c + side * reach / 2.0, reach - bar * 0.4, foot, daughter_rise, arch.sharp, bar * 0.8)
    # the flower in the space over the daughters
    height = foot + (arch.crown - foot) * 0.68
    radius = min(inner.half_width(height) * 0.62, (arch.crown - foot) * 0.17)
    out += _flower((c, height), radius, 7, bar * 0.6)
    # boughs that sweep from each daughter's crown past the flower to the rim, and the leaves they bear
    shoulder = foot + (arch.crown - foot) * 0.78
    edge = c - inner.half_width(shoulder) + 0.04
    tip = foot + (arch.crown - foot) * 0.9
    boughs = [Stroke(_bezier((c - reach / 2.0, foot + daughter_rise), (c - reach * 0.62, foot + daughter_rise * 1.35), (c - radius * 1.5, height - radius * 0.2), (edge, shoulder), 14), bar * 0.6, 0),
              Stroke(_bezier((c - radius, height), (c - radius * 1.5, height + radius * 0.8), (c - radius * 0.3, tip - 0.05), (c, arch.crown - bar * 1.6), 12), bar * 0.5, 1)]
    mid = np.array([(c - reach * 0.5 + c - radius) / 2.0 - radius * 0.35, (foot + daughter_rise + height) / 2.0 + radius * 0.15])
    leaf_tip = mid + [-radius * 0.5, radius * 0.75]
    # the leaf's tip and belly stay inside the rim
    leaf_tip[0] = max(leaf_tip[0], c - inner.half_width(leaf_tip[1]) + radius * 0.45)
    boughs += _leaf(mid, leaf_tip, radius * 0.2, bar * 0.4)
    boughs += _leaf((c - radius * 0.35, foot + daughter_rise * 1.06), (c - radius * 0.15, height - radius * 1.03), radius * 0.2, bar * 0.4, 2)
    out += boughs + _mirror(boughs, c)
    out.append(Stroke(np.array([[c, foot + daughter_rise * 0.62], [c, height - radius]]), bar * 0.6, 1))
    # the drop where the two daughters share a foot
    out += _leaf((c, foot + 0.05), (c, foot - PENDANT * 0.95), 0.09, bar * 0.55)
    return out


def window_lace(arch: Arch, sill: float, *, bar: float = 0.07) -> list[Stroke]:
    """The tracery of a tall window: the head over the springing, a mullion from the sill and two leaning boughs that cross it."""
    start = arch.spring - arch.span * 0.15
    out = list(head_lace(arch, max(start, sill + 0.3), bar=bar))
    c, a = arch.centre, arch.span / 2.0 - bar
    foot = max(start, sill + 0.3)
    out.append(Stroke(np.array([[c, sill], [c, foot]]), bar, 0))
    for side in (-1.0, 1.0):
        out.append(Stroke(np.array([[c + side * (a + bar / 2.0), sill], [c + side * (a + bar / 2.0), foot]]), bar, 0))
    height = foot - sill
    cells = max(1, int(height / (arch.span * 0.95)))
    step = height / cells
    for k in range(cells):
        low, high = sill + k * step, sill + (k + 1) * step
        for side in (-1.0, 1.0):
            x = c + side * a
            # an ogee sweep from the jamb to the mullion and back, so the lights read as a chain of pointed leaves
            out.append(Stroke(_bezier((x, low), (x, low + step * 0.45), (c, high - step * 0.45), (c, high), 14), bar * 0.55, 1))
            out.append(Stroke(_bezier((c, low), (c, low + step * 0.45), (x, high - step * 0.45), (x, high), 14), bar * 0.55, 1))
            out += _leaf((c + side * a * 0.5, low + step * 0.5), (c + side * a * 0.5, low + step * 0.86), a * 0.13, bar * 0.35, 2)
    return out


def wheel_lace(centre: tuple[float, float], radius: float, *, petals: int = 12, bar: float = 0.09) -> list[Stroke]:
    """A round window as a wheel of boughs: two rings, long petals between them, a ring of small circles and a flower at the hub."""
    o = np.asarray(centre, dtype='f8')
    out = [Stroke(_circle(o, radius - bar / 2.0, 64), bar * 1.3, 0), Stroke(_circle(o, radius * 0.72, 56), bar * 0.8, 0)]
    out += _flower(o, radius * 0.3, 8, bar * 0.7)
    for k in range(petals):
        a = math.pi / 2.0 + 2.0 * math.pi * k / petals
        d = np.array([math.cos(a), math.sin(a)])
        out += _leaf(o + d * radius * 0.3, o + d * radius * 0.72, radius * 0.7 * math.pi / petals * 0.55, bar * 0.7, 0 if k % 2 == 0 else 1)
        b = a + math.pi / petals
        e = np.array([math.cos(b), math.sin(b)])
        out.append(Stroke(_circle(o + e * radius * 0.855, radius * 0.1, 16), bar * 0.55, 1))
        for turn in (-1.0, 1.0):
            n = np.array([-d[1], d[0]]) * turn
            out.append(Stroke(_bezier(o + d * radius * 0.72, o + d * radius * 0.82 + n * radius * 0.02, o + d * radius * 0.9 + n * radius * 0.08, o + d * radius * 0.84 + n * radius * 0.16, 8), bar * 0.4, 2))
    return out


def parapet_lace(s0: float, s1: float, t0: float, t1: float, *, bar: float = 0.055) -> list[Stroke]:
    """A pierced parapet: crossing ogee boughs with a ring where each pair crosses and a leaf standing between."""
    height = t1 - t0
    count = max(2, int(round((s1 - s0) / (height * 0.52))))
    step = (s1 - s0) / count
    low, high, middle = t0 + bar / 2.0, t1 - bar / 2.0, t0 + height / 2.0
    out = [Stroke(np.array([[s0, low], [s1, low]]), bar, 0), Stroke(np.array([[s0, high], [s1, high]]), bar, 0)]
    for k in range(count + 1):
        x = s0 + k * step
        out.append(Stroke(np.array([[min(max(x, s0 + bar / 2), s1 - bar / 2), low], [min(max(x, s0 + bar / 2), s1 - bar / 2), high]]), bar * 0.7, 0 if k in (0, count) else 1))
    for k in range(count):
        a, b = s0 + k * step, s0 + (k + 1) * step
        out.append(Stroke(_bezier((a, low), (a, middle), (b, middle), (b, high), 12), bar, 0))
        out.append(Stroke(_bezier((b, low), (b, middle), (a, middle), (a, high), 12), bar, 0))
        out.append(Stroke(_circle(((a + b) / 2.0, middle), step * 0.2, 14), bar * 0.7, 1))
        out += _leaf(((a + b) / 2.0, low), ((a + b) / 2.0, middle - step * 0.2), step * 0.12, bar * 0.5, 2)
        out += _leaf(((a + b) / 2.0, high), ((a + b) / 2.0, middle + step * 0.2), step * 0.12, bar * 0.5, 2)
    return out


def tree_lace(s0: float, s1: float, t0: float, t1: float, *, bar: float = 0.07) -> list[Stroke]:
    """A tree filling a door leaf: a trunk from the sill, boughs curving out and up on both sides, each ending in a spray of leaves."""
    c, w, h = (s0 + s1) / 2.0, (s1 - s0) / 2.0, t1 - t0
    out = [Stroke(_bezier((c, t0 + 0.05), (c - w * 0.06, t0 + h * 0.3), (c + w * 0.06, t0 + h * 0.6), (c, t0 + h * 0.84), 24), bar * 1.8, 0)]
    for side in (-1.0, 1.0):
        out.append(Stroke(_bezier((c, t0 + h * 0.1), (c + side * w * 0.2, t0 + h * 0.07), (c + side * w * 0.55, t0 + h * 0.03), (c + side * w * 0.82, t0 + h * 0.045), 10), bar, 1))
    for k, (low, reach, rise) in enumerate(((0.2, 0.82, 0.16), (0.34, 0.84, 0.19), (0.49, 0.8, 0.18), (0.63, 0.66, 0.17), (0.75, 0.42, 0.13))):
        for side in (-1.0, 1.0):
            start = np.array([c, t0 + h * low])
            end = np.array([c + side * w * reach, t0 + h * (low + rise)])
            bough = _bezier(start, start + [side * w * 0.45, h * 0.01], end + [-side * w * 0.12, -h * 0.09], end, 18)
            out.append(Stroke(bough, bar * (1.1 - 0.12 * k), 0))
            curl = end + [-side * w * 0.2, h * 0.012]
            out.append(Stroke(_bezier(end, end + [-side * w * 0.02, h * 0.04], curl + [side * w * 0.06, h * 0.035], curl, 8), bar * 0.5, 1))
            for at in (4, 8, 12, 16):
                p = bough[at]
                for turn in (-1.0, 1.0):
                    tip = p + np.array([side * w * 0.06 - turn * side * w * 0.09, turn * h * 0.022 + h * 0.012])
                    tip[0] = min(max(tip[0], s0 + 0.03), s1 - 0.03)
                    out += _leaf(p, tip, w * 0.04, bar * 0.35, 1 if at in (8, 16) else 2)
    out += _leaf((c, t0 + h * 0.84), (c, t0 + h * 0.97), w * 0.14, bar * 0.8, 0)
    return out


def portal_lace(arch: Arch, bottom: float, depth: float, *, bar: float = 0.09) -> list[Stroke]:
    """The orders round a great door: three boughs concentric with its arch reaching ``depth`` outward, laced to each other with ogees and
    leaves, their feet on the ground at ``bottom``."""
    orders = []
    for k in range(3):
        grown = arch.offset(depth * (0.08 + 0.45 * k))
        line = np.concatenate([[[grown.left, bottom]], _arch_line(grown, 36), [[grown.right, bottom]]])
        orders.append(line)
    out = [Stroke(line, bar * (1.2 - 0.2 * k), 0) for k, line in enumerate(orders)]
    for inner, outer in zip(orders[:-1], orders[1:]):
        def along(line: np.ndarray, count: int) -> np.ndarray:
            run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
            marks = np.linspace(0.0, run[-1], count + 1)
            return np.stack([np.interp(marks, run, line[:, 0]), np.interp(marks, run, line[:, 1])], axis=1)

        near, far = along(inner, 36), along(outer, 36)
        for k in range(36):
            a, b = near[k], far[k + 1]
            c, d = far[k], near[k + 1]
            out.append(Stroke(_bezier(a, a + (c - a) * 0.6, b + (d - b) * 0.6, b, 6), bar * 0.4, 1))
            out.append(Stroke(_bezier(c, c + (a - c) * 0.6, d + (b - d) * 0.6, d, 6), bar * 0.4, 1))
            middle = (a + b) / 2.0
            out += _leaf(middle, middle + (d - c) * 0.3 + (c - a) * 0.1, depth * 0.045, bar * 0.28, 2)
    outer = orders[-1][1:-1]
    for k in range(3, len(outer) - 3, 6):
        p = outer[k]
        out_dir = p - np.array([arch.centre, arch.spring - arch.rise * 0.4])
        out_dir /= max(float(np.linalg.norm(out_dir)), 1e-9)
        out += _leaf(p, p + out_dir * depth * 0.34, depth * 0.08, bar * 0.45, 1)
    return out


def crest_lace(start: tuple[float, float], end: tuple[float, float], *, spacing: float = 0.9, size: float = 0.65, bar: float = 0.07) -> list[Stroke]:
    """Slender leaves standing up out of the edge from ``start`` to ``end``, tall and short by turns."""
    a, b = np.asarray(start, dtype='f8'), np.asarray(end, dtype='f8')
    count = max(1, int(np.linalg.norm(b - a) / spacing))
    out = []
    for k in range(count):
        foot = a + (b - a) * (k + 0.5) / count
        height = size if k % 2 == 0 else size * 0.65
        out += _leaf(foot, foot + [0.0, height], height * 0.17, bar, 0)
    return out


def finial_lace(height: float, *, bar: float = 0.05) -> list[Stroke]:
    """The leaves of a spike ``height`` high about ``s = 0``: a long leaf at its tip and two pairs sweeping out and up below it."""
    out = _leaf((0.0, height * 0.7), (0.0, height), height * 0.07, bar)
    for low, reach in ((0.42, 0.13), (0.56, 0.09)):
        for side in (-1.0, 1.0):
            out += _leaf((0.0, height * low), (side * height * reach, height * (low + 0.17)), height * 0.032, bar * 0.8)
    return out


# ---- the bars --------------------------------------------------------------------------------------------------------------------------

def dress(f: Frame, wall: WallFrame, strokes: Sequence[Stroke], depth: float, *, material: str = BAR, thickness: float = 0.07, back: bool = True,
          afar: bool = False) -> None:
    """The bars at the frame's level of detail: every stroke close to, the first two ranks in longer pieces further off, and none at level 2.

    ``afar`` is for tracery that is only seen from some distance (the outside of a window, a lantern on a tower): every stroke in pieces twice
    as long close to, and the carrying bars alone further off.
    """
    if f.detail == 0:
        ribbons(f, wall, strokes, depth, material=material, thickness=thickness, back=back, every=2 if afar else 1)
    elif f.detail == 1:
        ribbons(f, wall, strokes, depth, material=material, thickness=thickness, back=back, rank=0 if afar else 1, every=3 if afar else 2)


def ribbons(f: Frame, wall: WallFrame, strokes: Sequence[Stroke], depth: float, *, material: str = BAR, thickness: float = 0.07, rank: int = 2, every: int = 1,
            back: bool = True) -> None:
    """Draw the strokes of ``rank`` and below as bars ``thickness`` deep, centred ``depth`` metres along the wall's normal.

    ``every`` keeps one point in that many (and both ends), for a coarser level. A bar has a front, a back and two sides; its ends are open.
    ``back=False`` leaves the back off, for bars that stand against glass or a wall.
    """
    positions: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    count = 0
    right, up, out = (np.asarray(v, dtype='f8') for v in (wall.right, wall.up, wall.normal))
    origin = np.asarray(wall.origin, dtype='f8')
    scale = f.mesh.materials[material].scale
    for stroke in of_rank(strokes, rank):
        p = stroke.points
        if every > 1 and len(p) > 2:
            p = np.concatenate([p[:-1:every], p[-1:]])
        keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6])
        p = p[keep]
        if len(p) < 2:
            continue
        along = np.diff(p, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        tangent = np.concatenate([along[:1], along[:-1] + along[1:], along[-1:]])
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        side = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) * stroke.width / 2.0
        left, other = p + side, p - side
        flat = side / max(stroke.width / 2.0, 1e-9)
        across = flat[:, :1] * right + flat[:, 1:] * up

        def at(q: np.ndarray, d: float) -> np.ndarray:
            return origin + q[:, :1] * right + q[:, 1:] * up + out * d

        front, rear = depth + thickness / 2.0, depth - thickness / 2.0
        n = len(p)
        # each face as two rows of points, wound so that it looks away from the bar
        faces = [(at(other, front), at(left, front), np.tile(out, (n, 1)), other, left),
                 (at(left, front), at(left, rear), across, left, left),
                 (at(other, rear), at(other, front), -across, other, other)]
        if back:
            faces.append((at(left, rear), at(other, rear), np.tile(-out, (n, 1)), left, other))
        for first, second, normal, uv_first, uv_second in faces:
            positions.append(np.concatenate([first, second]))
            normals.append(np.concatenate([normal, normal]))
            uvs.append(np.concatenate([uv_first, uv_second]) / scale)
            a = np.arange(n - 1) + count
            b = a + n
            triangles.append(np.stack([a, a + 1, b + 1, a, b + 1, b], axis=1).reshape(-1, 3))
            count += 2 * n
    if not positions:
        return
    world = np.concatenate(positions) @ f.rotation.T + f.origin
    facing = np.concatenate(normals) @ f.rotation.T
    index = np.concatenate(triangles)
    # the winding is checked against the normal once, for a wall whose axes turn the other way
    corners = world[index[:2]]
    if float(np.dot(np.cross(corners[0, 1] - corners[0, 0], corners[0, 2] - corners[0, 0]), facing[index[0, 0]])) < 0.0:
        index = index[:, ::-1]
    tangents = np.tile(np.array([*(right @ f.rotation.T), 1.0]), (len(world), 1))
    attributes = {'POSITION': world.astype('f4'), 'NORMAL': facing.astype('f4'), 'TEXCOORD_0': np.concatenate(uvs).astype('f4'), 'TANGENT': tangents.astype('f4')}
    f.mesh.add_primitive(material, Primitive(attributes, index.reshape(-1).astype('u4')))
