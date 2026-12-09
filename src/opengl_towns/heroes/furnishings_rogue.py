"""Mirelle's trophies: her leathers on a slender stand over the hearth's far side, and the tools of her first trade hung beside them.

The cuirass is dark brown studded leather, close-fitting, laced at the sides and mended in two places; the cowl is black with a half-mask in the
studded hide; the belt carries pouches and a ring of keys; boots stand on the shelf. :mod:`~opengl_towns.heroes.trophy_mount` is the board, shelf and
stays, the same as the keeper's. ``rogue_kit`` hangs on the board's right: two thin daggers crossed, a short curved blade, a roll of lockpicks, a grapnel
and a coil of silk rope.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.armour_parts import (
    Section,
    blade_grid,
    lathe,
    res,
    section_grid,
    skin,
    stud,
    surface_point,
    torso_section,
    without_arc,
)
from opengl_towns.heroes.furnishings_base import bar, box, furnishing, massing, revolve, unit
from opengl_towns.heroes.trophy_mount import (
    BOARD_FRONT,
    SHELF_TOP,
    Mount,
    bolt,
    build_mount,
    mount_massing_boxes,
    w,
)

__all__ = ['ROGUE_MOUNT', 'ROGUE_X', 'ROGUE_Z', 'rogue_leathers', 'rogue_kit']

#: Her board: 1.5 m wide, 1.65 m up from the shelf, with plain oak and stays at world heights 3.9 and 3.2.
ROGUE_MOUNT = Mount(width=1.5, height=1.65, upper_stay=w(3.9), lower_stay=w(3.2))
#: Where the stand's axis is across the board and in front of it.
ROGUE_X, ROGUE_Z = -0.22, 0.27

_TORSO = tuple((w(y), *rest) for y, *rest in (
    (3.20, 0.170, 0.092, 0.078), (3.30, 0.158, 0.090, 0.076), (3.40, 0.138, 0.086, 0.070), (3.52, 0.150, 0.100, 0.074),
    (3.62, 0.162, 0.112, 0.078), (3.72, 0.162, 0.095, 0.074), (3.79, 0.140, 0.075, 0.066), (3.85, 0.070, 0.055, 0.050),
))


def _section(grow: float = 0.0) -> Section:
    """Her torso section, thickened by ``grow``."""
    return torso_section(_TORSO, z=ROGUE_Z, grow=grow, ridge=0.006, ridge_at=w(3.62), exponent=2.4)


def _rows(lo: float, hi: float, count: int) -> list[float]:
    return [w(lo) + (w(hi) - w(lo)) * k / (count - 1) for k in range(count)]


def _patch(f: Frame, material: str, y0: float, y1: float, degrees: tuple[float, float], lift: float, *, section: Section | None = None) -> None:
    """A strip of the torso's surface from world height ``y0`` to ``y1`` between two angles (degrees from +x, the front at 90), ``lift`` metres proud."""
    rows = _rows(y0, y1, res(f, 3, floor=2))
    grid = section_grid(rows, res(f, 5, floor=2), section or _section(lift), arc=(math.radians(degrees[0]), math.radians(degrees[1])), x0=ROGUE_X)
    skin(f, material, grid, closed=False, centres=np.array([(ROGUE_X, y, ROGUE_Z) for y in rows]), scale=0.3)


def _cuirass(f: Frame) -> None:
    rows = _rows(3.20, 3.85, res(f, 24, floor=6))
    centres = np.array([(ROGUE_X, y, ROGUE_Z) for y in rows])
    grid = section_grid(rows, res(f, 48, floor=14), _section(), x0=ROGUE_X)
    skin(f, 'leather_studded', grid, centres=centres, scale=0.3)
    # a rolled collar and a hem bound in black
    for y0, y1, grow in ((3.2, 3.222, 0.004), (3.832, 3.855, 0.004)):
        rim = _rows(y0, y1, 2)
        skin(f, 'leather_black', section_grid(rim, res(f, 48, floor=14), _section(grow), x0=ROGUE_X), centres=np.array([(ROGUE_X, y, ROGUE_Z) for y in rim]), scale=0.2)
    if f.detail > 0:
        return
    # side lacing: eyelets up each flank and the cord crossing between them
    for side in (-1, 1):
        for k in range(8):
            y = 3.28 + 0.065 * k
            a, _front, _back, zc, _e, _r = _section()(w(y))
            stud(f, (ROGUE_X + side * (a + 0.003), w(y), zc), (side, 0.0, 0.0), 0.005, 0.004, 'brass')
            if k < 7:
                a2 = _section()(w(y + 0.065))[0]
                bar(f, 'leather_black', (ROGUE_X + side * (a + 0.006), w(y), zc + 0.012), (ROGUE_X + side * (a2 + 0.006), w(y + 0.065), zc - 0.012), 0.006, 0.004)
    # two mends: a patch of black hide stitched over the left breast and another low on the right
    _patch(f, 'leather_black', 3.55, 3.61, (118.0, 134.0), 0.004)
    _patch(f, 'leather_black', 3.34, 3.4, (48.0, 62.0), 0.004)


def _baldric(f: Frame) -> None:
    """A strap from the left shoulder to the right hip across the breast, with a brass buckle and two studs."""
    if f.detail > 0:
        return
    section = _section()
    path = [surface_point(section, -0.12 + 0.24 * t, w(3.76 - 0.4 * t), 0.008, x0=ROGUE_X) for t in np.linspace(0.0, 1.0, 7)]
    for a, b in zip(path, path[1:]):
        bar(f, 'leather_black', a, b, 0.036, 0.008, up=(0.0, 0.0, 1.0))
    mid = path[3]
    box(f, 'brass', (mid[0] - 0.02, mid[1] - 0.02, mid[2] + 0.002), (mid[0] + 0.02, mid[1] + 0.02, mid[2] + 0.012), bevel=0.003)
    for p in (path[1], path[5]):
        stud(f, p + (0.0, 0.0, 0.004), (0.0, 0.0, 1.0), 0.006, 0.004)


def _belt(f: Frame) -> None:
    rows = _rows(3.375, 3.425, 2)
    skin(f, 'leather_black', section_grid(rows, res(f, 48, floor=14), _section(0.012), x0=ROGUE_X), centres=np.array([(ROGUE_X, y, ROGUE_Z) for y in rows]), scale=0.25)
    if f.detail > 0:
        return
    section = _section(0.012)
    # the buckle at the front, three pouches, a ring of keys and a coin purse
    front = surface_point(section, 0.0, w(3.4), 0.0, x0=ROGUE_X)
    box(f, 'brass', (front[0] - 0.028, w(3.372), front[2] - 0.001), (front[0] + 0.028, w(3.428), front[2] + 0.009), bevel=0.003)
    box(f, 'plain_dark', (front[0] - 0.015, w(3.38), front[2] + 0.008), (front[0] + 0.015, w(3.42), front[2] + 0.012), grain=0)
    for x, width, drop in ((0.095, 0.07, 0.085), (-0.1, 0.06, 0.07), (0.15, 0.045, 0.06)):
        p = surface_point(section, x, w(3.4), 0.0, x0=ROGUE_X)
        box(f, 'leather_stitched', (p[0] - width / 2, w(3.375) - drop, p[2] + 0.002), (p[0] + width / 2, w(3.425), p[2] + 0.036), bevel=0.005, grain=1)
        box(f, 'leather_black', (p[0] - width / 2 - 0.002, w(3.425) - drop * 0.45, p[2] + 0.034), (p[0] + width / 2 + 0.002, w(3.425), p[2] + 0.042), bevel=0.004, grain=1)
        stud(f, (p[0], w(3.425) - drop * 0.45, p[2] + 0.043), (0.0, 0.0, 1.0), 0.006, 0.004)
    p = surface_point(section, -0.045, w(3.4), 0.0, x0=ROGUE_X)
    revolve(f, 'leather_stitched', (p[0], w(3.375) - 0.095, p[2] + 0.02), [(0.0, 0.0), (0.024, 0.006), (0.034, 0.03), (0.026, 0.06), (0.008, 0.075), (0.0, 0.08)], 10)
    for k in range(4):
        q = p + np.array([0.012 * (k - 1.5), -0.02, 0.014])
        revolve(f, 'iron', (q[0], q[1] - 0.04 - 0.012 * (k % 2), q[2]), [(0.007, 0.0), (0.009, 0.004), (0.007, 0.04), (0.0, 0.05)], 6)
    revolve(f, 'brass', (p[0], p[1] - 0.03, p[2] + 0.014), [(0.014, 0.0), (0.016, 0.003), (0.014, 0.006), (0.0, 0.006)], 8, axis=(0.0, 0.0, 1.0))


def _skirt(f: Frame) -> None:
    """Leather strips hanging from the hip over the front and sides."""
    section = _section(0.01)
    count = res(f, 9, floor=5)
    for k in range(count):
        degrees = 8.0 + (164.0 / count) * k
        rows = _rows(3.1, 3.22, 3)
        grid = section_grid(rows, 2, section, arc=(math.radians(degrees), math.radians(degrees + 164.0 / count - 2.0)), x0=ROGUE_X)
        skin(f, 'leather_stitched', grid, closed=False, centres=np.array([(ROGUE_X, y, ROGUE_Z) for y in rows]), scale=0.25, offset=(0.1 * k, 0.0))
        if f.detail == 0 and k % 2 == 0:
            mid = grid[0].mean(axis=0)
            stud(f, (mid[0], mid[1] + 0.02, mid[2] + 0.004), (0.0, 0.0, 1.0), 0.005, 0.004, 'iron')


def _arm(f: Frame, side: int) -> None:
    """A black leather sleeve on a wooden arm, a laced leather bracer on the forearm and a wooden hand."""
    shoulder = np.array([ROGUE_X + side * 0.185, w(3.74), ROGUE_Z])
    upper = unit((side * math.sin(math.radians(14.0)), -math.cos(math.radians(14.0)), 0.02))
    lower = unit((-side * math.sin(math.radians(10.0)), -math.cos(math.radians(10.0)), 0.07))
    elbow = shoulder + upper * 0.26
    wrist = elbow + lower * 0.24
    count = res(f, 12, floor=5)
    skin(f, 'leather_black', lathe(shoulder, upper, [(0.04, -0.02), (0.044, 0.04), (0.042, 0.16), (0.036, 0.26)], count),
         centres=np.array([shoulder + upper * y for y in (-0.02, 0.04, 0.16, 0.26)]), scale=0.4)
    profile = [(0.036, 0.0), (0.04, 0.03), (0.034, 0.14), (0.029, 0.24)]
    skin(f, 'leather_black', lathe(elbow, lower, profile, count), centres=np.array([elbow + lower * y for _r, y in profile]), scale=0.4)
    # the bracer: a stitched cuff over the lower half of the forearm
    cuff = [(0.039, 0.09), (0.043, 0.095), (0.039, 0.18), (0.032, 0.235), (0.036, 0.24)]
    skin(f, 'leather_studded', lathe(elbow, lower, cuff, count), centres=np.array([elbow + lower * y for _r, y in cuff]), scale=0.2)
    if f.detail > 0:
        return
    across = unit(np.cross(lower, (0.0, 0.0, 1.0)))
    for k in range(3):
        stud(f, elbow + lower * (0.12 + 0.045 * k) + (0.0, 0.0, 0.041), (0.0, 0.0, 1.0), 0.006, 0.004, 'brass')
    bar(f, 'leather_black', elbow + lower * 0.13 + (0.0, 0.0, 0.043) + across * 0.02, elbow + lower * 0.2 + (0.0, 0.0, 0.037) - across * 0.02, 0.01, 0.006)
    hand = wrist + lower * 0.005
    bar(f, 'oak_mid', hand, hand + lower * 0.1, 0.05, 0.024, bevel=0.005, up=(0.0, 0.0, 1.0))
    for off in (-0.018, -0.006, 0.006, 0.018):
        base = hand + lower * 0.1 + across * off
        bar(f, 'oak_mid', base, base + lower * 0.055 + across * off * 0.2, 0.012, 0.014, bevel=0.002, up=(0.0, 0.0, 1.0))


def _head(f: Frame) -> None:
    """A wooden head in a black hooded cowl whose peak falls back, with the half-mask over the lower face."""
    base = w(3.84)
    x, z = ROGUE_X, ROGUE_Z + 0.005
    count = 24
    head = [(0.03, 0.0), (0.066, 0.025), (0.082, 0.07), (0.078, 0.12), (0.05, 0.158), (0.0, 0.17)]
    skin(f, 'oak_mid', lathe((x, base - 0.01, z), (0.0, 1.0, 0.0), head, 14, across=(1.0, 1.15)), centres=np.array([(x, base - 0.01 + y, z) for _r, y in head]), scale=0.25)
    # the cowl: a cape over the shoulders narrowing to the neck, the hood round the head with its opening to the front, the peak falling backward
    profile = [(0.2, -0.13), (0.185, -0.1), (0.15, -0.06), (0.1, -0.015), (0.098, 0.02), (0.106, 0.07), (0.108, 0.12), (0.095, 0.165), (0.06, 0.2), (0.025, 0.225), (0.0, 0.232)]
    grid = lathe((x, base, z), (0.0, 1.0, 0.0), profile, count, across=(1.0, 1.12))
    for i, (_r, y) in enumerate(profile):
        grid[i, :, 2] -= max(0.0, y - 0.12) ** 2 * 3.2
    low, high = math.radians(235.0), math.radians(305.0)
    if f.detail > 0:
        grid = grid[::2]
        sub = [p for k, p in enumerate(profile) if k % 2 == 0]
        centres = np.array([(x, base + y, z) for _r, y in sub])
    else:
        centres = np.array([(x, base + y, z) for _r, y in profile])
    skin(f, 'leather_black', without_arc(grid, count, low, high), closed=False, centres=centres, scale=0.3)
    # the dark lining inside the opening
    inner = lathe((x, base, z - 0.01), (0.0, 1.0, 0.0), [(0.09, 0.02), (0.1, 0.09), (0.08, 0.16), (0.0, 0.2)], 12, across=(1.0, 1.1))
    skin(f, 'plain_dark', inner, centres=np.array([(x, base + y, z - 0.01) for y in (0.02, 0.09, 0.16, 0.2)]), scale=0.3)
    if f.detail > 0:
        return
    # the half-mask: a studded cup over the face from the nose down, with a strap round the head
    mask_rows = [base + 0.03 + 0.016 * k for k in range(5)]
    angles = np.linspace(math.radians(215.0), math.radians(325.0), 9)
    mask = np.zeros((5, 9, 3))
    for i, y in enumerate(mask_rows):
        t = (y - base) / 0.17
        radius = 0.082 * (1.0 - 0.5 * (t - 0.5) ** 2) + 0.005 * (1.0 if i in (0, 4) else 1.4)
        for j, a in enumerate(angles):
            mask[i, j] = (x + math.cos(a) * radius, y, z + math.sin(a) * -radius * 1.15)
    skin(f, 'leather_studded', mask, closed=False, centres=np.array([(x, y, z) for y in mask_rows]), scale=0.2)
    bar(f, 'leather_black', (x - 0.088, base + 0.075, z + 0.005), (x + 0.088, base + 0.075, z + 0.005), 0.014, 0.008)
    stud(f, (x, base + 0.05, z + 0.099), (0.0, 0.0, 1.0), 0.006, 0.004)


def _stand(f: Frame) -> None:
    z = ROGUE_Z
    foot = [(0.0, 0.0), (0.11, 0.0), (0.12, 0.01), (0.1, 0.024), (0.05, 0.04), (0.035, 0.07), (0.03, 0.1)]
    revolve(f, 'oak_dark', (ROGUE_X, SHELF_TOP, z), foot if f.detail == 0 else [foot[0], foot[1], foot[3], foot[5], foot[6]], res(f, 14, floor=7))
    revolve(f, 'oak_mid', (ROGUE_X, SHELF_TOP + 0.1, z), [(0.032, 0.0), (0.028, 0.5), (0.028, 0.62)], res(f, 10, floor=5))
    if f.detail == 0:
        bar(f, 'iron', (ROGUE_X, w(3.84), z - 0.04), (ROGUE_X, w(3.84), BOARD_FRONT + 0.07), 0.024, 0.01)
        bolt(f, ROGUE_X, w(3.84), BOARD_FRONT, 0.02)


def _boot(f: Frame, x: float, z: float, yaw: float) -> None:
    """A soft boot standing on the shelf with its toe toward +z (turned ``yaw``): a foot of lofted sections, a shaft folded over at the top, laces."""
    c, s = math.cos(yaw), math.sin(yaw)

    def at(px: float, py: float, pz: float) -> tuple[float, float, float]:
        return (x + px * c + pz * s, SHELF_TOP + py, z - px * s + pz * c)

    stations = [(-0.07, 0.04, 0.05), (-0.03, 0.05, 0.06), (0.04, 0.047, 0.05), (0.11, 0.04, 0.037), (0.16, 0.026, 0.026), (0.185, 0.012, 0.012)]
    rows = len(stations)
    cols = res(f, 10, floor=6)
    grid = np.zeros((rows, cols, 3))
    for i, (pz, half, high) in enumerate(stations):
        for j in range(cols):
            a = 2 * math.pi * j / cols
            grid[i, j] = at(half * math.cos(a), high * (0.9 + math.sin(a)) + 0.002, pz)
    skin(f, 'leather_stitched', grid, centres=np.array([at(0.0, st[2], st[0]) for st in stations]), scale=0.3)
    bar(f, 'leather_black', at(0.0, 0.006, -0.075), at(0.0, 0.006, 0.19), 0.11, 0.012, bevel=0.004)
    shaft = [(0.048, 0.04), (0.046, 0.12), (0.043, 0.22), (0.05, 0.285), (0.056, 0.29)]
    origin = at(0.0, 0.0, -0.03)
    skin(f, 'leather_stitched', lathe(origin, (0.0, 1.0, 0.0), shaft, res(f, 12, floor=6), across=(1.0, 1.0)),
         centres=np.array([(origin[0], origin[1] + y, origin[2]) for _r, y in shaft]), scale=0.3)
    if f.detail > 0:
        return
    fold = [(0.052, 0.255), (0.064, 0.262), (0.064, 0.3), (0.052, 0.305)]
    skin(f, 'leather_black', lathe(origin, (0.0, 1.0, 0.0), fold, 12), centres=np.array([(origin[0], origin[1] + y, origin[2]) for _r, y in fold]), scale=0.2)
    for k in range(4):
        p = at(0.0, 0.066 - 0.004 * k, 0.03 + 0.03 * k)
        bar(f, 'leather_black', (p[0] - 0.03, p[1], p[2]), (p[0] + 0.03, p[1], p[2]), 0.006, 0.004)


def _boots(f: Frame) -> None:
    for x, z, yaw in ((-0.52, 0.1, 0.2), (-0.41, 0.18, -0.12)):
        _boot(f, x, z, yaw)


@furnishing('rogue_leathers', (1.6, 1.97, 1.03), "Mirelle's leathers on their board: a studded brown cuirass laced at the sides and mended in two places, a black cowl and "
            'half-mask, a belt with pouches, keys and a coin purse, bracers, and soft boots on the shelf, with two candles and a brass plaque')
def rogue_leathers(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, *mount_massing_boxes(ROGUE_MOUNT), ('leather_studded', (ROGUE_X - 0.17, w(3.2), ROGUE_Z - 0.08), (ROGUE_X + 0.17, w(3.85), ROGUE_Z + 0.12)),
                ('leather_black', (ROGUE_X - 0.11, w(3.83), ROGUE_Z - 0.12), (ROGUE_X + 0.11, w(4.07), ROGUE_Z + 0.1)),
                ('leather_stitched', (-0.7, SHELF_TOP, 0.12), (-0.43, SHELF_TOP + 0.3, 0.3)))
        return
    build_mount(f, ROGUE_MOUNT)
    _stand(f)
    _cuirass(f)
    _skirt(f)
    _belt(f)
    _baldric(f)
    _head(f)
    for side in (-1, 1):
        _arm(f, side)
    _boots(f)


def _plane(origin: tuple[float, float, float], angle: float) -> tuple[Callable[..., np.ndarray], np.ndarray, np.ndarray]:
    """A map from a part drawn along +x in the board's plane to the board, turned ``angle`` radians and moved to ``origin``, and the directions it carries."""
    c, s = math.cos(angle), math.sin(angle)

    def at(x: float, y: float, z: float = 0.0) -> np.ndarray:
        return np.array([origin[0] + c * x - s * y, origin[1] + s * x + c * y, origin[2] + z])

    return at, np.array([c, s, 0.0]), np.array([-s, c, 0.0])


def _hilt(f: Frame, at: Callable[..., np.ndarray], along: np.ndarray, start: float, grip: float, guard: float) -> None:
    """A grip wound in black leather from ``start`` along ``along``, a brass cross-guard ``guard`` wide and a round pommel."""
    sides = res(f, 8, floor=4)
    wrap = [(0.0, 0.0), (0.009, 0.0)]
    for k in range(int(grip / 0.012)):
        wrap += [(0.0115, 0.012 * k + 0.004), (0.0095, 0.012 * k + 0.01)]
    wrap += [(0.0095, grip), (0.0, grip)]
    revolve(f, 'leather_black', at(start, 0.0), wrap if f.detail == 0 else [(0.0, 0.0), (0.0105, 0.0), (0.0105, grip), (0.0, grip)], sides, axis=tuple(along))
    revolve(f, 'brass', at(start - 0.018, 0.0), [(0.0, 0.0), (0.013, 0.004), (0.016, 0.012), (0.011, 0.02), (0.0, 0.02)], sides, axis=tuple(along))
    bar(f, 'brass', at(start + grip + 0.004, -guard / 2), at(start + grip + 0.004, guard / 2), 0.012, 0.014, bevel=0.002)


def _dagger(f: Frame, origin: tuple[float, float, float], angle: float) -> None:
    """A thin dagger with its point toward ``angle`` (radians from +x in the board's plane)."""
    at, along, flat = _plane(origin, angle)
    length = 0.27
    rows = res(f, 10, floor=4)
    grid = blade_grid(lambda s: at(0.1 + length * s, 0.0), lambda s: 0.012 * (1.0 - s**2.4) + 0.0012, lambda s: 0.0035 * (1.0 - 0.8 * s) + 0.0006, rows,
                      across=(0.0, 0.0, 1.0), flat=flat)
    skin(f, 'steel_bright', grid, centres=np.array([at(0.1 + length * i / (rows - 1), 0.0) for i in range(rows)]), scale=0.2)
    _hilt(f, at, along, -0.03, 0.12, 0.07)


def _curved_blade(f: Frame, origin: tuple[float, float, float]) -> None:
    """A short curved blade lying along the board's plane with its edge on the underside and its grip to the left."""
    radius, sweep = 0.5, 0.72
    rows = res(f, 16, floor=5)

    def spine(s: float) -> np.ndarray:
        a = sweep * s
        return np.array([origin[0] + radius * math.sin(a), origin[1] + radius * (1.0 - math.cos(a)), origin[2]])

    def normal(s: float) -> np.ndarray:
        a = sweep * s
        return np.array([-math.sin(a), math.cos(a), 0.0])

    grid = blade_grid(spine, lambda s: 0.017 * (1.0 - 0.45 * s**3) * (1.0 - s**14) + 0.002, lambda s: 0.0042 * (1.0 - 0.6 * s) + 0.0008, rows, flat=normal)
    skin(f, 'steel_blued', grid, centres=np.array([spine(i / (rows - 1)) for i in range(rows)]), scale=0.2)
    at, along, _ = _plane(origin, 0.0)
    _hilt(f, at, along, -0.13, 0.1, 0.085)
    if f.detail == 0:
        for k in range(2):
            stud(f, spine(0.15 + 0.2 * k) + (0.0, 0.0, 0.0042), (0.0, 0.0, 1.0), 0.004, 0.003, 'brass')


def _lockpick_roll(f: Frame, origin: tuple[float, float, float]) -> None:
    """A leather roll of lockpicks hung from a thong, tied, with five picks showing at its right end."""
    x, y, z = origin
    sides = res(f, 12, floor=6)
    roll = [(0.0, 0.0), (0.027, 0.0), (0.031, 0.01), (0.031, 0.27), (0.027, 0.28), (0.0, 0.28)]
    revolve(f, 'leather_stitched', (x - 0.14, y, z), roll, sides, axis=(1.0, 0.0, 0.0))
    if f.detail > 0:
        return
    for tx in (-0.07, 0.06):
        revolve(f, 'leather_black', (x + tx, y, z), [(0.0315, 0.0), (0.0315, 0.014)], 12, axis=(1.0, 0.0, 0.0))
    for k in range(5):
        dy = 0.012 * (k - 2)
        bar(f, 'iron', (x + 0.12, y + dy, z - 0.01 + 0.004 * k), (x + 0.2 - 0.008 * (k % 2), y + dy * 1.8, z - 0.01 + 0.004 * k), 0.006, 0.003)
        bar(f, 'iron', (x + 0.2 - 0.008 * (k % 2), y + dy * 1.8, z - 0.01 + 0.004 * k), (x + 0.2 - 0.008 * (k % 2) + 0.008, y + dy * 1.8 + 0.008, z - 0.01 + 0.004 * k), 0.006, 0.003)
    # the thong: two strands from the roll up to a peg
    peg = (x - 0.03, y + 0.15, 0.0)
    bar(f, 'iron', peg, (peg[0], peg[1], z - 0.02), 0.012, 0.012)
    for tx in (-0.1, 0.04):
        bar(f, 'leather_black', (x + tx, y + 0.031, z), (peg[0], peg[1], z - 0.02), 0.008, 0.004)


def _torus(f: Frame, material: str, centre: tuple[float, float, float], major: float, minor: float, sides: int) -> None:
    """A ring of rope lying in the board's plane: a circle of radius ``major`` with a round section ``minor``."""
    profile = [(major + minor * math.cos(a), minor * math.sin(a)) for a in np.linspace(0.0, 2 * math.pi, 7)]
    revolve(f, material, centre, profile, sides, axis=(0.0, 0.0, 1.0))


def _grapnel_and_rope(f: Frame, origin: tuple[float, float, float]) -> None:
    """A coil of silk rope on an iron peg and a four-hooked grapnel hanging from its end."""
    x, y, z = origin
    sides = res(f, 16, floor=8)
    bar(f, 'iron', (x, y, 0.0), (x, y, z + 0.06), 0.022, 0.022, bevel=0.003)
    bolt(f, x, y, 0.0, 0.015)
    for k in range(4 if f.detail == 0 else 3):
        _torus(f, 'rope_silk', (x + 0.004 * k, y, z - 0.018 + 0.022 * k), 0.1 - 0.004 * k, 0.0075, sides)
    if f.detail > 0:
        return
    top = (x + 0.02, y - 0.108, z + 0.02)
    shank_top = (x + 0.02, y - 0.27, z + 0.02)
    prev = top
    for k in range(1, 5):
        t = k / 4.0
        p = (top[0] + 0.012 * math.sin(math.pi * t), top[1] + (shank_top[1] - top[1]) * t, z + 0.02)
        bar(f, 'rope_silk', prev, p, 0.014, 0.014)
        prev = p
    _torus(f, 'iron', (shank_top[0], shank_top[1] - 0.012, shank_top[2]), 0.016, 0.004, 10)
    base = (shank_top[0], shank_top[1] - 0.036, shank_top[2])
    foot = (base[0], base[1] - 0.12, base[2])
    bar(f, 'iron', base, foot, 0.016, 0.016, bevel=0.003)
    for k in range(4):
        a = math.pi / 2 * k + math.pi / 4
        out = np.array([math.cos(a), 0.0, math.sin(a)])
        p0 = np.array(foot)
        p1 = p0 + out * 0.045 + (0.0, 0.012, 0.0)
        p2 = p0 + out * 0.075 + (0.0, 0.05, 0.0)
        p3 = p0 + out * 0.07 + (0.0, 0.09, 0.0)
        for a_, b_ in ((p0, p1), (p1, p2), (p2, p3)):
            bar(f, 'iron', a_, b_, 0.012, 0.012)


@furnishing('rogue_kit', (0.54, 1.34, 0.14), "the thief's tools hung on the board: two thin daggers crossed, a short curved blade, a roll of lockpicks, a grapnel and a coil of silk rope; "
            'the origin is the front of the board, at the bottom of the grapnel')
def rogue_kit(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('steel_bright', (-0.2, 0.86, 0.02), (0.2, 1.2, 0.05)), ('steel_blued', (-0.28, 1.25, 0.02), (0.26, 1.42, 0.05)),
                ('leather_stitched', (-0.15, 0.6, 0.02), (0.2, 0.68, 0.07)), ('rope_silk', (-0.1, 0.3, 0.02), (0.1, 0.5, 0.07)))
        return
    # from the bottom: the rope and grapnel, the lockpicks, the daggers crossed and the curved blade
    _grapnel_and_rope(f, (0.0, 0.5, 0.06))
    _lockpick_roll(f, (0.0, 0.68, 0.06))
    _dagger(f, (-0.2, 0.86, 0.04), math.radians(50.0))
    _dagger(f, (0.2, 0.86, 0.058), math.radians(130.0))
    _curved_blade(f, (-0.15, 1.28, 0.05))
    for x, y in ((-0.2, 0.86), (0.2, 0.86), (-0.2, 1.24), (0.17, 1.24)):
        bolt(f, x, y, 0.0, 0.01)
        bar(f, 'iron', (x, y, 0.0), (x, y, 0.036), 0.012, 0.012)
