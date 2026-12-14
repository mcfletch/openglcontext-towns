"""Bakery goods: loaves in their shapes, a basket of rolls, trenchers, buns and pies."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import box
from openglcontext_towns.heroes.trades.containers import sack, wicker_basket
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import blob, lathe, parametric, smooth_path, spindle, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()

CRUST = 'bread_crust'


def _score(f: Frame, centre: np.ndarray, radii: tuple[float, float, float], cuts: list[list[tuple[float, float]]], *, width: float = 0.006) -> None:
    """Pale cuts laid on the top of an ellipsoid loaf: each cut is a path of ``(x, z)`` offsets from the centre, lifted onto the crust."""
    if f.detail > 0:
        return
    rx, ry, rz = radii
    for path in cuts:
        # sampled finely so the cut follows the dome and does not cut across it
        fine = [(a[0] + (b[0] - a[0]) * t / 5, a[1] + (b[1] - a[1]) * t / 5) for a, b in zip(path, path[1:], strict=False) for t in range(5)] + [path[-1]]
        points = [centre + np.array([x, ry * math.sqrt(max(0.0, 1.0 - (x / rx) ** 2 - (z / rz) ** 2)) + 0.001, z]) for x, z in fine]
        tube(f, 'crumb', points, width, 4, squash=0.3, caps=False)


@good('loaf_round', 'bakery', (0.196, 0.108, 0.19), 'a round loaf with its crown cut crosswise', weight=2.0, circular=True, triangles=400)
def loaf_round(f: Frame) -> None:
    radii = (0.098, 0.068, 0.098)
    c = np.array([0.0, radii[1] * 0.5, 0.0])
    if f.detail >= 2:
        blob(f, CRUST, c, radii, columns=6, rows=3, flat=0.25, base=0.0)
        return
    blob(f, CRUST, c, radii, columns=14 if f.detail == 0 else 8, rows=8 if f.detail == 0 else 4, flat=0.25, base=0.0, stream=Stream('loaf_round'), lump=0.04)
    _score(f, c, radii, [[(-0.05, -0.05), (0.0, 0.0), (0.05, 0.05)], [(-0.05, 0.05), (0.0, 0.0), (0.05, -0.05)]])


@good('loaf_long', 'bakery', (0.34, 0.078, 0.11), 'a long loaf slashed on the diagonal', weight=2.0, aligned=True, triangles=650)
def loaf_long(f: Frame) -> None:
    c = np.array([0.0, 0.0, 0.0])
    if f.detail >= 2:
        spindle(f, CRUST, c, (0.17, 0.05, 0.054), columns=6, rows=4, flat=0.3, base=0.0)
        return
    spindle(f, CRUST, c, (0.17, 0.05, 0.054), columns=12 if f.detail == 0 else 8, rows=12 if f.detail == 0 else 6, flat=0.3, base=0.0, stream=Stream('loaf_long'), lump=0.04)
    if f.detail == 0:
        for k in range(5):
            x = -0.095 + 0.0475 * k
            points = [np.array([x + 0.016 * s, 0.0, 0.021 * s]) for s in np.linspace(-1.0, 1.0, 9)]
            for p in points:
                p[1] = 0.02 + 0.05 * math.sqrt(max(0.0, 1.0 - (p[0] / 0.17) ** 2)) * math.sqrt(max(0.0, 1.0 - (p[2] / 0.054) ** 2)) + 0.001
            tube(f, 'crumb', points, 0.0045, 4, squash=0.3, caps=False)


@good('loaf_plait', 'bakery', (0.31, 0.077, 0.104), 'a plaited loaf of three strands, glazed', weight=1.0, aligned=True, triangles=850)
def loaf_plait(f: Frame) -> None:
    length = 0.15
    steps = 16 if f.detail == 0 else 9 if f.detail == 1 else 3
    sides = 8 if f.detail == 0 else 5 if f.detail == 1 else 3
    waves = 3.0 if f.detail < 2 else 1.5
    for strand in range(3):
        phase = strand * 2 * math.pi / 3
        pts, radii = [], []
        for k in range(steps + 1):
            t = k / steps
            x = -length + 2 * length * t
            a = waves * 2 * math.pi * t + phase
            taper = math.sin(math.pi * min(max(t, 0.02), 0.98)) ** 0.6
            pts.append(np.array([x, 0.04 + 0.012 * math.cos(a) * taper, 0.03 * math.sin(a) * taper]))
            radii.append(max(0.008, 0.026 * taper))
        tube(f, CRUST, pts, radii, sides)


@good('loaf_flat', 'bakery', (0.258, 0.067, 0.25), 'a flat round trencher loaf', weight=1.0, circular=True, stack=4, triangles=200)
def loaf_flat(f: Frame) -> None:
    blob(f, CRUST, (0.0, 0.0, 0.0), (0.128, 0.045, 0.128), columns=14 if f.detail == 0 else 8 if f.detail == 1 else 6, rows=6 if f.detail == 0 else 3 if f.detail == 1 else 2,
         flat=0.3, base=0.0, stream=Stream('loaf_flat'), lump=0.03)


def _detail(f: Frame, fine: int, medium: int, coarse: int) -> int:
    """``fine`` at detail 0, ``medium`` at detail 1 and ``coarse`` beyond."""
    return fine if f.detail == 0 else medium if f.detail == 1 else coarse


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


#: Rolls in the basket as (x, z) of the centre; the roll radius is 0.036 m and the crown 0.096 m above the floor.
_ROLL_SPOTS = [(0.0, 0.0), (0.075, 0.03), (-0.07, 0.04), (0.02, -0.08), (-0.04, -0.07), (0.08, -0.05), (-0.09, -0.02), (0.0, 0.075)]
_ROLL_RADIUS = 0.036
#: The cloth lies over the rolls on the +z side of the basket, within this angle of +z, and hangs over the rim.
_CLOTH_SWEEP = 1.15
#: The cloth's section from the basket's middle outward: (radius, height) of the line a fold hangs along.
_CLOTH_SECTION = [(0.05, 0.088), (0.1, 0.091), (0.128, 0.105), (0.144, 0.119), (0.157, 0.114), (0.164, 0.094), (0.165, 0.068), (0.157, 0.05)]


def _under_cloth(x: float, z: float) -> bool:
    """Whether the roll at ``(x, z)`` is hidden by the cloth."""
    return math.hypot(x, z) > 0.05 and abs(math.atan2(x, z)) < _CLOTH_SWEEP


def _cloth_height(x: float, z: float) -> float:
    """The lift of the cloth over the floor of the basket at ``(x, z)``: the bumps of the rolls it lies on."""
    lift = 0.0
    for sx, sz in _ROLL_SPOTS:
        d = math.hypot(x - sx, z - sz) / (_ROLL_RADIUS * 1.25)
        if d < 1.0:
            lift += 0.02 * (1.0 - d * d) ** 2
    return lift


def _cloth_tab(f: Frame) -> None:
    """A linen cloth laid over the rolls on one side, following their bumps, rising over the rim and hanging in folds down the outside."""
    columns, rows = _detail(f, 18, 9, 4), _detail(f, 12, 7, 2)

    def shape(u: float, v: float) -> np.ndarray:
        angle = (u - 0.5) * 2.0 * _CLOTH_SWEEP
        position = v * (len(_CLOTH_SECTION) - 1)
        k = min(int(position), len(_CLOTH_SECTION) - 2)
        t = position - k
        radius = _CLOTH_SECTION[k][0] * (1 - t) + _CLOTH_SECTION[k + 1][0] * t
        height = _CLOTH_SECTION[k][1] * (1 - t) + _CLOTH_SECTION[k + 1][1] * t
        radius += 0.012 * math.sin(3.0 * angle + 0.5) * max(0.0, 1.0 - v * 3.0)
        x, z = radius * math.sin(angle), radius * math.cos(angle)
        inner = 1.0 - _smoothstep(0.1, 0.13, radius)
        height += _cloth_height(x, z) * inner
        hang = _smoothstep(0.62, 1.0, v)
        radius += 0.005 * hang * math.sin(7.0 * angle)
        height -= 0.012 * hang * (1.0 + math.sin(5.0 * angle + 1.0))
        return np.array([radius * math.sin(angle), height, radius * math.cos(angle)])

    def outward(c: np.ndarray, n: np.ndarray) -> np.ndarray:
        return np.array([c[0], 0.0, c[2]]) / max(math.hypot(c[0], c[2]), 1e-6) * 0.5 + np.array([0.0, 1.0, 0.0])

    parametric(f, 'cloth_fine_linen', shape, columns, rows, want=outward, closed=False)


@good('rolls_basket', 'bakery', (0.33, 0.12, 0.33), 'a wicker basket of rolls with a linen cloth laid over half of them and hanging over the rim', weight=1.5, circular=True, triangles=1500)
def rolls_basket(f: Frame) -> None:
    wicker_basket(f, (0.0, 0.0, 0.0), 0.15, 0.11, 0.1, handle=False, lining='linen', fill=0.4)
    stream = Stream('rolls_basket')
    if f.detail >= 2:
        blob(f, CRUST, (0.0, 0.07, 0.0), (0.1, 0.03, 0.1), columns=5, rows=2, flat=0.3, base=0.06)
        _cloth_tab(f)
        return
    spots = _ROLL_SPOTS if f.detail == 0 else _ROLL_SPOTS[:6]
    for x, z in spots:
        turn = stream.uniform(0, 3)
        if _under_cloth(x, z):
            continue
        blob(f, CRUST, (x, 0.07, z), (_ROLL_RADIUS, 0.026, _ROLL_RADIUS), columns=_detail(f, 10, 6, 4), rows=_detail(f, 4, 3, 2),
             stream=stream.child(x, z), lump=0.06, turn=turn)
    _cloth_tab(f)


def _dust_cap(f: Frame, centre: np.ndarray, radii: tuple[float, float, float], reach: float, stream: Stream) -> None:
    """A ragged cap of flour over the crown of a smooth ellipsoid loaf: ``reach`` is the polar angle (radians) it spreads to."""
    rx, ry, rz = radii
    edge = [stream.uniform(-0.12, 0.12) for _ in range(3)]
    phase = [stream.uniform(0, 2 * math.pi) for _ in range(3)]

    def shape(u: float, v: float) -> np.ndarray:
        theta = 2 * math.pi * u
        angle = v * reach * (1.0 + sum(e * math.sin((k + 2) * theta + p) for k, (e, p) in enumerate(zip(edge, phase, strict=True))))
        lift = 1.018 + 0.012 * (1.0 - v)
        return centre + np.array([rx * math.sin(angle) * math.cos(theta), ry * math.cos(angle), rz * math.sin(angle) * math.sin(theta)]) * lift

    parametric(f, 'dust', shape, _detail(f, 20, 10, 6), _detail(f, 4, 2, 1), centre=centre)


@good('loaf_cob', 'bakery', (0.21, 0.11, 0.21), 'a smooth cob loaf with a cap of flour and one slash across the crown', weight=1.5, circular=True, triangles=650)
def loaf_cob(f: Frame) -> None:
    radii = (0.104, 0.073, 0.104)
    c = np.array([0.0, radii[1] * 0.5, 0.0])
    blob(f, CRUST, c, radii, columns=_detail(f, 20, 10, 6), rows=_detail(f, 9, 5, 3), flat=0.25, base=0.0)
    if f.detail >= 2:
        return
    _dust_cap(f, c, radii, 0.72, Stream('loaf_cob'))
    _score(f, c, radii, [[(-0.055, -0.012), (-0.02, 0.01), (0.02, 0.012), (0.055, -0.01)]], width=0.007)


@good('loaf_rye', 'bakery', (0.22, 0.07, 0.14), 'a dark rye loaf, oval, with three slashes', weight=1.0, aligned=True, triangles=550)
def loaf_rye(f: Frame) -> None:
    half = (0.11, 0.0475, 0.07)
    if f.detail >= 2:
        spindle(f, 'crust_dark', (0.0, 0.0, 0.0), half, power=0.5, columns=6, rows=4, flat=0.3, base=0.0)
        return
    spindle(f, 'crust_dark', (0.0, 0.0, 0.0), half, power=0.5, columns=_detail(f, 14, 8, 6), rows=_detail(f, 12, 6, 4), flat=0.3, base=0.0,
            stream=Stream('loaf_rye'), lump=0.03)
    if f.detail == 0:
        for k in range(3):
            x = -0.05 + 0.05 * k
            points = []
            for s in np.linspace(-1.0, 1.0, 9):
                px, pz = x + 0.012 * s, 0.032 * s
                y = 0.0475 * 0.4 + 0.0475 * math.sqrt(max(0.0, 1.0 - (px / 0.11) ** 2 - (pz / 0.07) ** 2)) + 0.001
                points.append(np.array([px, y, pz]))
            tube(f, 'crumb', points, 0.0045, 4, squash=0.3, caps=False)


@good('pretzel', 'bakery', (0.195, 0.05, 0.172), 'a glazed pretzel knot with salt', weight=1.0, aligned=True, triangles=850)
def pretzel(f: Frame) -> None:
    """One rope of dough: the left tail crosses over the right and runs round the bow; the ends rest on the bow's flanks."""
    if f.detail >= 2:
        blob(f, CRUST, (0.0, 0.0, 0.0), (0.095, 0.022, 0.085), columns=6, rows=2, base=0.0)
        return
    r = 0.0125
    scale = 0.085
    # (x, z, height of the rope's centre in rope radii)
    key = [(-0.86, 0.14, 2.6), (-0.5, 0.4, 1.6), (0.0, 0.6, 3.0), (0.55, 0.8, 1.2), (0.86, 0.62, 1.0), (0.99, 0.2, 1.0), (0.96, -0.3, 1.0), (0.6, -0.74, 1.0),
           (0.0, -0.94, 1.0), (-0.6, -0.74, 1.0), (-0.96, -0.3, 1.0), (-0.99, 0.2, 1.0), (-0.86, 0.62, 1.0), (-0.55, 0.8, 1.2), (0.0, 0.6, 1.0),
           (0.5, 0.4, 1.6), (0.86, 0.14, 2.6)]
    pts = smooth_path([np.array([x * scale, h * r, z * scale]) for x, z, h in key], _detail(f, 3, 1, 1))
    count = len(pts)
    # the rope is a little thinner toward its two ends
    radii = [r * min(1.0, 0.6 + 0.4 * min(k, count - 1 - k) / 3.0) for k in range(count)]
    tube(f, CRUST, pts, radii, _detail(f, 7, 5, 3))
    if f.detail == 0:
        stream = Stream('pretzel')
        for _ in range(14):
            p = pts[stream.integer(2, count - 3)]
            blob(f, 'flour', (p[0] + stream.uniform(-0.004, 0.004), p[1] + r * 0.82, p[2] + stream.uniform(-0.004, 0.004)), (0.0042, 0.0025, 0.0042), columns=4, rows=2)


@good('bun_tray', 'bakery', (0.4, 0.058, 0.3), 'a baker\'s tray of twelve glazed buns in three rows', weight=1.5, aligned=True, triangles=800)
def bun_tray(f: Frame) -> None:
    if f.detail >= 2:
        box(f, 'oak_weathered', (-0.2, 0.0, -0.15), (0.2, 0.014, 0.15))
        blob(f, CRUST, (0.0, 0.0, 0.0), (0.18, 0.026, 0.12), columns=6, rows=2, base=0.014)
        return
    bevel = 0.003
    box(f, 'oak_weathered', (-0.2, 0.0, -0.15), (0.2, 0.014, 0.15), bevel=bevel, grain=0)
    for z0, z1 in ((-0.15, -0.138), (0.138, 0.15)):
        box(f, 'oak_dark', (-0.2, 0.014, z0), (0.2, 0.034, z1), bevel=bevel, grain=0)
    for x0, x1 in ((-0.2, -0.188), (0.188, 0.2)):
        box(f, 'oak_dark', (x0, 0.014, -0.138), (x1, 0.034, 0.138), bevel=bevel, grain=2)
    stream = Stream('bun_tray')
    for row in range(3):
        for col in range(4):
            x, z = -0.135 + 0.09 * col, -0.085 + 0.085 * row
            blob(f, CRUST, (x + stream.uniform(-0.004, 0.004), 0.0, z + stream.uniform(-0.004, 0.004)), (0.038, 0.027, 0.038), columns=_detail(f, 8, 6, 4),
                 rows=_detail(f, 4, 3, 2), base=0.014, flat=0.2, stream=stream.child(row, col), lump=0.05, turn=stream.uniform(0, 3))


@good('pie', 'bakery', (0.258, 0.076, 0.258), 'a pie in its dish with a pastry lid crimped at the rim, a steam hole and pastry leaves', weight=1.5, circular=True, triangles=1000)
def pie(f: Frame) -> None:
    columns = _detail(f, 20, 12, 7)
    dish = [(0.0, 0.0), (0.085, 0.0), (0.1, 0.012), (0.118, 0.03), (0.126, 0.034), (0.126, 0.039), (0.112, 0.036), (0.0, 0.036)]
    if f.detail >= 2:
        lathe(f, 'terracotta', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.1, 0.0), (0.126, 0.034), (0.1, 0.07), (0.0, 0.075)], 6, crease=0)
        return
    lathe(f, 'terracotta', (0.0, 0.0, 0.0), dish, columns)
    lid = [(0.112, 0.034), (0.111, 0.046), (0.095, 0.06), (0.06, 0.071), (0.02, 0.075), (0.0, 0.0755)]
    lathe(f, CRUST, (0.0, 0.0, 0.0), lid, columns, crease=90.0)
    if f.detail == 0:
        # the edge pinched into twelve flutes
        steps, flutes = 36, 12
        angles = [2 * math.pi * k / steps for k in range(steps)]
        ring = [np.array([(0.108 + 0.004 * math.sin(flutes * a)) * math.cos(a), 0.037, (0.108 + 0.004 * math.sin(flutes * a)) * math.sin(a)]) for a in angles]
        tube(f, CRUST, ring, 0.0085, 5, closed=True)
        lathe(f, 'soot', (0.0, 0.0, 0.0), [(0.0, 0.0762), (0.009, 0.0752), (0.009, 0.0742), (0.0, 0.0742)], 7, crease=180.0)
        for k in range(5):
            a = 2 * math.pi * k / 5 + 0.3
            cx, cz = 0.045 * math.cos(a), 0.045 * math.sin(a)
            blob(f, 'dough', (cx, 0.0, cz), (0.022, 0.004, 0.009), columns=6, rows=3, base=0.067, turn=-a)
    else:
        tube(f, CRUST, [np.array([0.112 * math.cos(2 * math.pi * k / 10), 0.037, 0.112 * math.sin(2 * math.pi * k / 10)]) for k in range(10)], 0.008, 4, closed=True)


@good('honey_cake', 'bakery', (0.21, 0.066, 0.21), 'a round honey cake glazed with honey and studded with almonds', weight=1.0, circular=True, stack=3, triangles=550)
def honey_cake(f: Frame) -> None:
    profile = [(0.0, 0.0), (0.098, 0.0), (0.104, 0.006), (0.105, 0.04), (0.098, 0.051), (0.06, 0.055), (0.0, 0.056)]
    names = ['crust_dark', 'crust_dark', 'crust_dark', 'honey', 'honey', 'honey']
    if f.detail >= 2:
        lathe(f, 'honey', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.105, 0.0), (0.105, 0.045), (0.0, 0.056)], 6, crease=0)
        return
    lathe(f, 'crust_dark', (0.0, 0.0, 0.0), profile, _detail(f, 28, 14, 6), materials=names, crease=50.0)
    if f.detail >= 1:
        return
    stream = Stream('honey_cake')
    for k in range(9):
        a = 2 * math.pi * k / 9 + 0.2
        radius = 0.062 if k < 8 else 0.0
        x, z = radius * math.cos(a), radius * math.sin(a)
        blob(f, 'bone', (x, 0.0, z), (0.011, 0.005, 0.0075), columns=6, rows=3, base=0.0555 - 0.0035 * (radius / 0.06) ** 2, turn=a + 1.57 + stream.uniform(-0.3, 0.3))


@good('flour_sack', 'bakery', (0.3, 0.337, 0.185), 'a sack of flour with its mouth rolled down and heaped, a wooden scoop in it', weight=0.8, triangles=700)
def flour_sack(f: Frame) -> None:
    stream = Stream('flour_sack')
    sack(f, (0.0, 0.0, 0.0), 0.3, 0.3, stream, material='burlap_fine', contents='dust', turn=0.2)
    if f.detail >= 2:
        return
    # the mouth rolled down into a cuff
    cuff = [np.array([0.131 * math.cos(2 * math.pi * k / 12 + 0.2) * math.cos(0.2) + 0.081 * math.sin(2 * math.pi * k / 12 + 0.2) * math.sin(0.2), 0.288,
                      -0.131 * math.cos(2 * math.pi * k / 12 + 0.2) * math.sin(0.2) + 0.081 * math.sin(2 * math.pi * k / 12 + 0.2) * math.cos(0.2)]) for k in range(12)]
    tube(f, 'burlap_fine', cuff, 0.017, _detail(f, 6, 4, 3), closed=True)
    # a scoop lying on the flour: a shallow turned bowl and its handle
    lathe(f, 'oak_mid', (0.03, 0.315, 0.0), [(0.0, 0.0), (0.035, 0.0), (0.04, 0.012), (0.034, 0.022), (0.028, 0.022), (0.032, 0.012), (0.0, 0.004)], _detail(f, 10, 6, 4), crease=60.0)
    if f.detail == 0:
        box(f, 'oak_mid', (0.065, 0.31, -0.008), (0.16, 0.322, 0.008), bevel=0.002, grain=0)


@good('wheat_sheaf', 'bakery', (0.17, 0.4, 0.17), 'a sheaf of wheat tied with a band of hemp, the ears fanned out at the top', weight=0.6, circular=True, triangles=800)
def wheat_sheaf(f: Frame) -> None:
    if f.detail >= 2:
        lathe(f, 'wheat', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.024, 0.15), (0.08, 0.36), (0.0, 0.4)], 6, crease=0)
        return
    count = _detail(f, 14, 9, 9)
    # (radius from the axis, height, thickness) down the stalk and through the ear
    section = [(0.036, 0.0, 0.0035), (0.022, 0.15, 0.0035), (0.04, 0.24, 0.0035), (0.064, 0.3, 0.004), (0.073, 0.345, 0.0095), (0.08, 0.392, 0.0015)]
    if f.detail == 1:
        section = [section[0], section[1], section[3], section[4], section[5]]
    stream = Stream('wheat_sheaf')
    for k in range(count):
        a = 2 * math.pi * k / count + stream.uniform(-0.15, 0.15)
        lean = stream.uniform(0.8, 1.1)
        top = stream.uniform(0.93, 1.0)
        pts = [np.array([r * lean * math.cos(a), y * (top if y > 0.2 else 1.0), r * lean * math.sin(a)]) for r, y, _w in section]
        tube(f, 'wheat', pts, [w for _r, _y, w in section], _detail(f, 4, 3, 3))
    tie = [np.array([0.0255 * math.cos(2 * math.pi * k / 8), 0.15, 0.0255 * math.sin(2 * math.pi * k / 8)]) for k in range(8)]
    tube(f, 'hemp', tie, 0.007, _detail(f, 4, 3, 3), closed=True)
