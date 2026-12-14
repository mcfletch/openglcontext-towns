"""Fish and dairy goods: herring, trout and pike on boards and in baskets, smoked fish, a herring barrel, cheeses, eggs, butter, milk and curds."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import disc, face, massing
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.trades.butcher_tools import (
    board,
    count,
    hanger_stand,
    oriented,
    place_coarser,
    rounded_block,
    stave_vessel,
    taper,
    turned,
)
from openglcontext_towns.heroes.trades.containers import heap_points, wicker_basket
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import arc, blob, lathe, parametric, smooth_path, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ()


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------------------------------------------------------------------
# fish
# ---------------------------------------------------------------------------------------------------------------------------------------

def _fish(f: Frame, name: str, x: float, y: float, z: float, length: float, heading: float, *, steps: int = 1) -> None:
    """A fish of the organic model ``name`` laid belly down along the x axis, standing on height ``y`` at ``(x, z)``.

    ``heading`` is the turn from the head pointing along +x, in radians; the stored models differ in which axis their length lies along,
    and the turn takes that into account.
    """
    place_coarser(f, name, (x, y, z), steps=steps, length=length, anchor='base', **oriented(name, 'x', heading))


@good('herring_board', 'fish', (0.46, 0.075, 0.38), 'four fresh herring laid side by side on a board, heads alternating', weight=3.0, aligned=True, triangles=2200)
def herring_board(f: Frame) -> None:
    top = board(f, 0.0, 0.0, 0.46, 0.38)
    if f.detail >= 2:
        massing(f, ('fish_silver', (-0.125, top, -0.16), (0.125, top + 0.035, 0.16)))
        return
    stream = Stream('herring_board')
    for k, z in enumerate((-0.12, -0.04, 0.04, 0.12)):
        _fish(f, 'fish_herring', stream.uniform(-0.02, 0.02), top, z, 0.25, (0.0 if k % 2 == 0 else math.pi) + stream.uniform(-0.08, 0.08))


@good('trout_basket', 'fish', (0.44, 0.17, 0.44), 'a shallow wicker basket lined with straw, two trout lying in it', weight=2.0, circular=True, triangles=2400)
def trout_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('wicker', (-0.19, 0.0, -0.19), (0.19, 0.06, 0.19)), ('fish_silver', (-0.17, 0.06, -0.12), (0.17, 0.1, 0.12)))
        return
    height = 0.075
    wicker_basket(f, (0.0, 0.0, 0.0), 0.215, 0.17, height, lining='hay', fill=0.6)
    level = 0.012 + (height - 0.012) * 0.6
    stream = Stream('trout_basket')
    for z, heading in ((-0.06, 0.1), (0.07, math.pi - 0.12)):
        _fish(f, 'fish_trout', stream.uniform(-0.01, 0.01), level, z, 0.34, heading)


@good('pike_board', 'fish', (0.84, 0.18, 0.24), 'a long pike lying on a board, its head over the end', weight=1.0, aligned=True, triangles=1300)
def pike_board(f: Frame) -> None:
    top = board(f, 0.0, 0.0, 0.84, 0.24)
    if f.detail >= 2:
        massing(f, ('fish_dark', (-0.36, top, -0.05), (0.36, top + 0.07, 0.05)))
        return
    _fish(f, 'fish_pike', 0.0, top, 0.0, 0.7, 0.04, steps=0)


def _smoked(f: Frame, x: float, top: float, z: float, turn: float, *, length: float = 0.2) -> None:
    """A smoked herring hanging tail up from the height ``top`` at ``(x, z)``: a golden body narrowing into the tail, a head with an eye and a forked fin."""
    r = length / 2
    columns, rows = count(f, 9, 6, 4), count(f, 7, 5, 3)

    def pinch(v: float) -> float:
        return 1.0 - 0.45 * _smooth((v - 0.55) / 0.45)

    blob(f, 'rind', (x, top - r, z), (0.016, r, 0.027), columns=columns, rows=rows, pinch=pinch, turn=turn)
    if f.detail >= 2:
        return
    # the eye, on the side the fish faces
    eye = turned(0.014, 0.0, -turn)
    blob(f, 'plain_dark', (x + eye[0], top - length + 0.04, z + eye[1] + 0.006), (0.004, 0.004, 0.004), columns=5, rows=3)
    # the forked tail
    for side in (-1, 1):
        tip = turned(side * 0.016, 0.0, -turn)
        base = turned(side * 0.002, 0.0, -turn)
        face(f, 'rind', [np.array([x + base[0], top - 0.045, z + base[1]]), np.array([x + tip[0], top + 0.014, z + tip[1]]), np.array([x + base[0], top - 0.012, z + base[1]])], np.array([0.0, 0.0, 1.0]))


@good('smoked_fish_string', 'fish', (0.34, 0.43, 0.09), 'three pairs of smoked herring, each pair tied by the tails and hung from a hook on a small counter gallows', weight=1.5, triangles=1500)
def smoked_fish_string(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.08, 0.0, -0.045), (0.08, 0.03, 0.045)), ('oak_mid', (-0.015, 0.03, -0.015), (0.015, 0.4, 0.015)), ('oak_mid', (-0.17, 0.38, -0.014), (0.17, 0.404, 0.014)),
                ('rind', (-0.15, 0.1, -0.03), (0.15, 0.31, 0.03)))
        return
    xs = (-0.11, 0.0, 0.11)
    hooks = hanger_stand(f, 0.34, 0.416, xs, hook_drop=0.04)
    for hook in hooks:
        knot = np.array([hook[0], hook[1] + 0.012, hook[2]])
        tube(f, 'hemp', [knot, knot + np.array([0.0, -0.035, 0.0])], 0.0028, 3, caps=False)
        for sign in (-1, 1):
            _smoked(f, hook[0] + sign * 0.026, hook[1] - 0.012, hook[2], sign * 0.5)


@good('herring_barrel', 'fish', (0.55, 0.62, 0.55), 'an iron-hooped barrel of salted herring packed head to tail in rings, two more laid on top', weight=1.5, circular=True, triangles=3200)
def herring_barrel(f: Frame) -> None:
    height = 0.62
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.26, 0.0, -0.26), (0.26, height, 0.26)))
        return
    cask(f, (0.0, height / 2, 0.0), height, 0.265, 0.225, staves=14, hoops=(0.07, 0.19), hoop_width=0.035, open_top=True, rows=6)
    level = height - 0.06
    disc(f, 'fish_silver', (0.0, level, 0.0), 0.212, count(f, 18, 10, 6))
    stream = Stream('herring_barrel')
    # the packed layer: bodies laid in a ring, heads outward
    ring_count = count(f, 10, 7, 5)
    for k in range(ring_count):
        a = 2 * math.pi * (k + stream.uniform(-0.1, 0.1)) / ring_count
        r = 0.115
        taper(f, 'fish_silver' if k % 3 else 'fish_dark', (r * math.cos(a), 0.0, r * math.sin(a)), (0.105, 0.018, 0.016), lambda t: math.sin(math.pi * t) ** 0.6, columns=count(f, 7, 5, 4),
              rows=count(f, 7, 5, 3), base=level, turn=-a)
    for z, heading in ((-0.05, 0.3), (0.06, math.pi - 0.45)):
        _fish(f, 'fish_herring', 0.0, level + 0.004, z, 0.25, heading)


# ---------------------------------------------------------------------------------------------------------------------------------------
# cheese
# ---------------------------------------------------------------------------------------------------------------------------------------

def _wheel_profile(radius: float, height: float, edge: float, steps: int = 3) -> list[tuple[float, float]]:
    """The outline of a cheese wheel's section, ``(radius, height)`` from the middle of the base round the rounded edge to the middle of the top."""
    if steps == 0:
        return [(0.0, 0.0), (radius, 0.0), (radius, height), (0.0, height)]
    points = [(0.0, 0.0)]
    for k in range(steps + 1):
        t = -math.pi / 2 + (math.pi / 2) * k / steps
        points.append((radius - edge + edge * math.cos(t), edge + edge * math.sin(t)))
    for k in range(steps + 1):
        t = (math.pi / 2) * k / steps
        points.append((radius - edge + edge * math.cos(t), height - edge + edge * math.sin(t)))
    points.append((0.0, height))
    return points


def _sector(f: Frame, radius: float, height: float, start: float, end: float, *, at: tuple[float, float] = (0.0, 0.0), edge: float = 0.014) -> None:
    """The part of a cheese wheel between the angles ``start`` and ``end`` (radians, 0 along +x and a quarter turn along +z), cut faces open.

    The rind covers the base, the edge and the top; each cut face shows a thin rind round the paste. ``at`` moves the wheel's axis.
    """
    profile = _wheel_profile(radius, height, edge, count(f, 3, 2, 0))
    rows = len(profile) - 1
    ox, oz = at
    columns = max(2, round((end - start) / (2 * math.pi) * count(f, 28, 16, 8)))

    def shape(u: float, v: float) -> np.ndarray:
        r, h = profile[round(v * rows)]
        a = start + (end - start) * u
        return np.array([ox + r * math.cos(a), h, oz + r * math.sin(a)])

    parametric(f, 'cheese_rind', shape, columns, rows, closed=False, centre=(ox, height / 2, oz))
    if end - start >= 2 * math.pi - 1e-6:
        return
    inner = _wheel_profile(radius - 0.006, height - 0.012, edge * 0.6, count(f, 3, 2, 0))
    for angle, sign in ((start, -1.0), (end, 1.0)):
        radial = np.array([math.cos(angle), 0.0, math.sin(angle)])
        outward = sign * np.array([-math.sin(angle), 0.0, math.cos(angle)])
        for outline, material, lift in ((profile, 'cheese_rind', 0.0), ([(r, h + 0.006) for r, h in inner], 'cheese_paste', 0.0007)):
            points = [np.array([ox, 0.0, oz]) + radial * r + np.array([0.0, h, 0.0]) + outward * lift for r, h in outline]
            face(f, material, points, outward, u_axis=tuple(radial), v_up=(0.0, 1.0, 0.0))


@good('cheese_wheel', 'dairy', (0.31, 0.095, 0.31), 'a whole hard cheese with a rounded rind edge; stacks', weight=2.0, circular=True, stack=3, triangles=500)
def cheese_wheel(f: Frame) -> None:
    _sector(f, 0.155, 0.095, 0.0, 2 * math.pi)


@good('cheese_cut', 'dairy', (0.31, 0.095, 0.31), 'a cheese wheel with a wedge cut out of its front, the pale paste and the rind showing in the cut', weight=1.5, circular=True, triangles=700)
def cheese_cut(f: Frame) -> None:
    gap = math.radians(70.0)
    _sector(f, 0.155, 0.095, math.pi / 2 + gap / 2, math.pi / 2 - gap / 2 + 2 * math.pi)


@good('cheese_wedge', 'dairy', (0.16, 0.095, 0.14), 'a wedge cut from a hard cheese, standing on its rind side', weight=2.0, triangles=450)
def cheese_wedge(f: Frame) -> None:
    half = math.radians(27.0)
    _sector(f, 0.155, 0.095, -half, half, at=(-0.078, 0.0))


def _bundle_profile(v: float) -> tuple[float, float]:
    """``(radius, height)`` of a cloth bundle at ``v`` 0 to 1 from its base to the frayed top: a flat round, a shoulder, a gathered neck, a knot and a flare."""
    stops = [(0.0, 0.0, 0.0), (0.12, 0.062, 0.002), (0.3, 0.078, 0.022), (0.5, 0.064, 0.052), (0.68, 0.026, 0.078), (0.78, 0.0135, 0.092), (0.86, 0.0175, 0.102), (1.0, 0.034, 0.125)]
    for (v0, r0, h0), (v1, r1, h1) in zip(stops, stops[1:], strict=False):
        if v <= v1:
            t = (v - v0) / (v1 - v0)
            return r0 + (r1 - r0) * t, h0 + (h1 - h0) * t
    return stops[-1][1], stops[-1][2]


@good('cheese_cloth', 'dairy', (0.155, 0.125, 0.155), 'a round of soft cheese gathered up in a linen cloth, the neck tied with cord', weight=1.5, circular=True, triangles=800)
def cheese_cloth(f: Frame) -> None:
    columns, rows = count(f, 20, 12, 8), count(f, 14, 8, 5)
    if f.detail >= 2:
        massing(f, ('cloth_linen', (-0.07, 0.0, -0.07), (0.07, 0.06, 0.07)), ('cloth_linen', (-0.02, 0.06, -0.02), (0.02, 0.12, 0.02)))
        return

    def shape(u: float, v: float) -> np.ndarray:
        r, h = _bundle_profile(v)
        # pleats: the cloth is drawn into folds toward the neck and flares loose at the top
        folds = 0.0 if v < 0.3 else math.sin(math.pi * min(1.0, (v - 0.3) / 0.7)) * 0.12 + (0.55 * _smooth((v - 0.86) / 0.14))
        r *= 1.0 + folds * math.cos(2 * math.pi * 6 * u)
        return np.array([r * math.cos(2 * math.pi * u), h, r * math.sin(2 * math.pi * u)])

    parametric(f, 'cloth_linen', shape, columns, rows, centre=(0.0, 0.05, 0.0))
    if f.detail == 0:
        for y, r in ((0.0925, 0.0165), (0.0985, 0.0178)):
            loop = arc((0.0, y, 0.0), r, 0.0, 2 * math.pi * 0.96, 10, plane='xz')
            tube(f, 'hemp', loop, 0.0028, 4, closed=True)


# ---------------------------------------------------------------------------------------------------------------------------------------
# eggs, butter, milk
# ---------------------------------------------------------------------------------------------------------------------------------------

def _egg_profile(t: float) -> float:
    return math.sin(math.pi * min(max(t, 0.0), 1.0)) ** 0.55 * (1.0 + 0.15 * (1.0 - 2.0 * t))


@good('egg_basket', 'dairy', (0.28, 0.23, 0.28), 'a wicker basket with a bow handle, lined with straw, heaped with brown and cream hen eggs', weight=3.0, circular=True, triangles=1900)
def egg_basket(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('wicker', (-0.12, 0.0, -0.12), (0.12, 0.09, 0.12)), ('egg_cream', (-0.09, 0.09, -0.09), (0.09, 0.14, 0.09)), ('wicker', (-0.12, 0.1, -0.012), (0.12, 0.22, 0.012)))
        return
    height = 0.09
    wicker_basket(f, (0.0, 0.0, 0.0), 0.135, 0.105, height, handle=True, lining='hay', fill=0.5)
    level = 0.012 + (height - 0.012) * 0.5
    stream = Stream('egg_basket')
    for k, (x, y, z) in enumerate(heap_points(stream, 0.1, 0.0235, 2, spacing=1.0, jitter=0.2)):
        if y > 0.06:
            continue
        taper(f, 'egg_brown' if k % 3 == 0 else 'egg_cream', (x, 0.0, z), (0.03, 0.0225, 0.0225), _egg_profile, columns=count(f, 8, 6, 4), rows=count(f, 7, 5, 3), base=level + y - 0.0235,
              turn=stream.uniform(0.0, math.pi))
    if f.detail == 0:
        for _ in range(7):
            a = stream.uniform(0.0, 2 * math.pi)
            p = np.array([0.1 * math.cos(a), height - 0.004, 0.1 * math.sin(a)])
            tube(f, 'hay', [p, p + np.array([0.025 * math.cos(a), 0.014, 0.025 * math.sin(a)])], 0.0016, 3, caps=False)


@good('butter_board', 'dairy', (0.34, 0.05, 0.22), 'three stamped pats of butter on a board with a wooden butter paddle', weight=2.0, aligned=True, triangles=800)
def butter_board(f: Frame) -> None:
    top = board(f, 0.0, 0.0, 0.34, 0.22)
    if f.detail >= 2:
        massing(f, ('tallow', (-0.14, top, -0.06), (0.04, top + 0.03, 0.06)), ('oak_mid', (0.06, top, -0.02), (0.16, top + 0.012, 0.02)))
        return
    columns, rows = count(f, 12, 8, 5), count(f, 5, 4, 2)
    for x, z in ((-0.11, -0.05), (-0.03, 0.04), (0.04, -0.045)):
        rounded_block(f, 'tallow', (x, 0.0, z), (0.034, 0.014, 0.027), roundness=0.35, columns=columns, rows=rows, base=top)
        if f.detail == 0:
            # the stamp: a cross cut in the top of each pat
            for dx, dz in ((0.026, 0.0), (0.0, 0.02)):
                tube(f, 'beeswax', [np.array([x - dx, top + 0.0285, z - dz]), np.array([x + dx, top + 0.0285, z + dz])], 0.0016, 3, squash=0.4, caps=False)
    # the paddle: a flat blade and a turned handle
    blob(f, 'oak_mid', (0.115, 0.0, 0.015), (0.04, 0.0045, 0.026), columns=count(f, 10, 6, 4), rows=count(f, 4, 3, 2), base=top, turn=0.1)
    tube(f, 'oak_mid', [np.array([0.08, top + 0.008, 0.01]), np.array([0.01, top + 0.011, 0.075])], 0.0085, count(f, 6, 4, 3))


@good('butter_crock', 'dairy', (0.18, 0.165, 0.24), 'a brown-glazed crock of butter with its wooden lid leaning against the rim', weight=1.5, triangles=900)
def butter_crock(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('glaze_brown', (-0.085, 0.0, -0.085), (0.085, 0.15, 0.085)), ('oak_mid', (-0.08, 0.0, 0.08), (0.08, 0.15, 0.1)))
        return
    columns = count(f, 20, 12, 8)
    lathe(f, 'glaze_brown', (0.0, 0.0, -0.01), [(0.0, 0.0), (0.062, 0.0), (0.076, 0.03), (0.084, 0.085), (0.08, 0.135), (0.088, 0.15), (0.078, 0.152), (0.069, 0.14), (0.069, 0.01), (0.0, 0.01)], columns, crease=45.0)
    lathe(f, 'tallow', (0.0, 0.118, -0.01), [(0.07, 0.0), (0.05, 0.012), (0.02, 0.02), (0.0, 0.022)], columns, crease=70.0)
    lean = math.radians(14.0)
    radius, thickness = 0.082, 0.014
    across = np.array([1.0, 0.0, 0.0])
    slope = np.array([0.0, math.cos(lean), -math.sin(lean)])
    normal = np.array([0.0, math.sin(lean), math.cos(lean)])
    foot = np.array([0.0, 0.0, 0.078 + 0.152 * math.tan(lean) + 0.012])
    centre = foot + slope * radius + normal * thickness / 2

    def lid(sign: float) -> Callable[[float, float], np.ndarray]:
        def shape(u: float, v: float) -> np.ndarray:
            a = 2 * math.pi * u
            return centre + normal * sign * thickness / 2 + (across * math.cos(a) + slope * math.sin(a)) * radius * v
        return shape

    def outward(sign: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return lambda _centroid, _normal: normal * sign

    for sign in (1.0, -1.0):
        parametric(f, 'oak_mid', lid(sign), columns, 1, want=outward(sign))
    parametric(f, 'oak_dark', lambda u, v: centre + normal * (v - 0.5) * thickness + (across * math.cos(2 * math.pi * u) + slope * math.sin(2 * math.pi * u)) * radius, columns, 1,
               want=lambda c, n: c - centre)


@good('milk_jug', 'dairy', (0.19, 0.23, 0.15), 'a green-glazed jug of milk with a flared lip and a strap handle', weight=2.5, triangles=700)
def milk_jug(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('glaze_green', (-0.07, 0.0, -0.065), (0.07, 0.22, 0.065)), ('glaze_green', (0.07, 0.07, -0.01), (0.1, 0.2, 0.01)))
        return
    columns = count(f, 20, 12, 8)
    profile = [(0.0, 0.0), (0.05, 0.0), (0.066, 0.02), (0.075, 0.07), (0.07, 0.12), (0.052, 0.178), (0.046, 0.192), (0.05, 0.208), (0.064, 0.226), (0.059, 0.228), (0.046, 0.214),
               (0.04, 0.2), (0.0, 0.19)]
    lathe(f, 'glaze_green', (-0.02, 0.0, 0.0), profile, columns, crease=42.0)
    disc(f, 'glaze_white', (-0.02, 0.185, 0.0), 0.04, count(f, 14, 8, 5))
    handle = [np.array([x - 0.02, y, 0.0]) for x, y in ((0.05, 0.196), (0.095, 0.205), (0.108, 0.17), (0.1, 0.11), (0.074, 0.075))]
    tube(f, 'glaze_green', smooth_path(handle, count(f, 4, 3, 2)), 0.0075, count(f, 6, 4, 3), squash=0.55, up=(0.0, 0.0, 1.0))


@good('milk_pail', 'dairy', (0.245, 0.37, 0.24), 'a stave pail with two raised ears and an iron bail, filled with milk', weight=2.0, circular=True, triangles=1000)
def milk_pail(f: Frame) -> None:
    height = 0.2
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.115, 0.0, -0.115), (0.115, height, 0.115)), ('iron_forged', (-0.12, height, -0.004), (0.12, height + 0.16, 0.004)))
        return
    stave_vessel(f, (0.0, 0.0, 0.0), 0.095, 0.12, height, staves=14, hoops=(0.14, 0.62), hoop_material='oak_dark', ears=0.05, floor=0.02)
    disc(f, 'glaze_white', (0.0, height - 0.035, 0.0), 0.105, count(f, 16, 10, 6))
    pivot_y = height + 0.03
    bail = [np.array([math.cos(t) * 0.118, pivot_y + 0.14 * math.sin(t), 0.0]) for t in np.linspace(0.0, math.pi, count(f, 12, 8, 5))]
    tube(f, 'iron_forged', bail, 0.0035, count(f, 5, 4, 3), caps=True)
