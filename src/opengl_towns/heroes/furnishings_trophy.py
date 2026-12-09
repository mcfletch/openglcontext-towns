"""The keeper's trophies: his harness on its oak board over the hearth, and the battle axe hung below it.

Torvald Hask's plate is heavy and well kept. It is steel dented in the field, oiled and polished by hand, with a crease in the left pauldron where a
wyvern's jaw closed on it, brass rivets, black leather straps, and a tabard of faded blue wool bearing a gold wyvern. The board, shelf and stays are
:mod:`~opengl_towns.heroes.trophy_mount`; the plate is drawn with the skins of :mod:`~opengl_towns.heroes.armour_parts`. Both pieces hang on the stack of the
hearth: the model's origin is the ridge toward the door, :data:`~opengl_towns.heroes.trophy_mount.BASE` metres up, and +z is away from the hearth.
"""
from __future__ import annotations

import math

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.heroes.armour_parts import (
    Dent,
    Section,
    basis,
    bevelled_plate,
    dent,
    lathe,
    plate,
    res,
    section_grid,
    skin,
    stud,
    torso_section,
)
from opengl_towns.heroes.furnishings_base import bar, box, furnishing, massing, nail, revolve, sheet, unit
from opengl_towns.heroes.trophy_mount import (
    BOARD_BACK,
    BOARD_FRONT,
    SHELF_TOP,
    Mount,
    bolt,
    build_mount,
    mount_massing_boxes,
    w,
)

__all__ = ['KEEPER_MOUNT', 'KEEPER_Z', 'keeper_harness', 'battle_axe']

#: The board of the keeper's harness: 1.5 m wide and 1.8 m up from the shelf, with stays at world heights 3.95 and 3.2.
KEEPER_MOUNT = Mount(width=1.5, height=1.8, upper_stay=w(3.95), lower_stay=w(3.2), relief='relief_wyvern')
#: How far in front of the ridge the harness's axis stands: the back of the plate clears the board's moulding.
KEEPER_Z = 0.3

_TORSO = tuple((w(y), *rest) for y, *rest in (
    (3.30, 0.215, 0.130, 0.105), (3.38, 0.200, 0.135, 0.108), (3.48, 0.190, 0.140, 0.110), (3.60, 0.210, 0.155, 0.115),
    (3.72, 0.215, 0.145, 0.115), (3.80, 0.195, 0.115, 0.100), (3.87, 0.125, 0.080, 0.075), (3.91, 0.090, 0.070, 0.066),
))


def _section(grow: float = 0.0, ridge: float = 0.012) -> Section:
    """The keeper's torso section: the table above, thickened by ``grow``, with a peascod ridge down the breast."""
    return torso_section(_TORSO, z=KEEPER_Z, grow=grow, ridge=ridge, ridge_at=w(3.66))


def _rows(lo: float, hi: float, count: int) -> list[float]:
    return [w(lo) + (w(hi) - w(lo)) * k / (count - 1) for k in range(count)]


def _blows() -> list[Dent]:
    """The dents of the breastplate, in the model's frame: blows taken in the field."""
    z = KEEPER_Z
    return [Dent((0.07, w(3.62), z + 0.16), 0.05, 0.013), Dent((-0.11, w(3.52), z + 0.15), 0.035, 0.011), Dent((0.13, w(3.7), z + 0.14), 0.03, 0.009),
            Dent((0.02, w(3.42), z + 0.145), 0.04, 0.01), Dent((0.19, w(3.56), z + 0.11), 0.03, 0.009)]


#: The dome of a pauldron as ``(radius, distance down its axis)`` from the crown.
_DOME = [(0.0, 0.0), (0.04, 0.012), (0.082, 0.035), (0.115, 0.07), (0.135, 0.112), (0.147, 0.15)]


def _shoulder(side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The shoulder joint, the direction the pauldron's axis runs down the arm, and the crown of its dome, for ``side`` (-1 left, 1 right)."""
    shoulder = np.array([side * 0.285, w(3.78), KEEPER_Z])
    axis = unit((side * math.sin(math.radians(18.0)), -math.cos(math.radians(18.0)), 0.04))
    return shoulder, axis, shoulder - axis * 0.06


def _dome_point(side: int, depth: float, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """A point on the dome of a pauldron ``depth`` metres down its axis and ``degrees`` round it from the front, and the direction out of the surface there."""
    _joint, axis, crown = _shoulder(side)
    u, v, _ = basis(axis)
    front = v if float(np.dot(v, (0.0, 0.0, 1.0))) > 0.0 else -v
    sideways = np.cross(axis, front)
    radius = float(np.interp(depth, [d for _r, d in _DOME], [r for r, _d in _DOME]))
    around = math.cos(math.radians(degrees)) * front + math.sin(math.radians(degrees)) * sideways
    # the dome is 10 percent longer front to back than it is wide
    stretch = 1.0 + 0.1 * abs(float(np.dot(around, v)))
    return crown + axis * depth + around * radius * stretch, unit(around)


def _bite_marks() -> list[tuple[np.ndarray, np.ndarray]]:
    """Where the wyvern's teeth went through the left pauldron: a point on the dome and the direction out of it, for each puncture."""
    return [_dome_point(-1, d, degrees) for d in (0.09, 0.11) for degrees in (0.0, 35.0, -35.0, 180.0)]


def _bite() -> list[Dent]:
    """The crease over the left pauldron where a wyvern's jaw closed: dents along a line from the front over the crown to the back, and a puncture for each tooth."""
    arc = [_dome_point(-1, d, degrees)[0] for d, degrees in ((0.12, 0.0), (0.092, 0.0), (0.066, 0.0), (0.045, 0.0), (0.045, 180.0), (0.066, 180.0), (0.092, 180.0),
                                                              (0.12, 180.0))]
    crease = [Dent((float(p[0]), float(p[1]), float(p[2])), 0.024, 0.02) for p in arc]
    return [*crease, *(Dent((float(p[0]), float(p[1]), float(p[2])), 0.01, 0.02) for p, _n in _bite_marks())]


def _cuirass(f: Frame) -> None:
    rows = _rows(3.30, 3.91, res(f, 24, floor=6))
    columns = res(f, 56, floor=14)
    centres = np.array([(0.0, y, KEEPER_Z) for y in rows])
    grid = section_grid(rows, columns, _section())
    skin(f, 'plate_steel', dent(grid, _blows() if f.detail == 0 else [], centres=centres), centres=centres, scale=0.7)
    if f.detail > 0:
        return
    # a polished rolled edge at the neck, the hem and each arm-hole, and the rivets of the lames at the sides
    for y, grow in ((3.31, 0.004), (3.905, 0.004)):
        rim = section_grid([w(y), w(y) + 0.012], 56, _section(grow, 0.0))
        skin(f, 'steel_bright', rim, centres=np.array([(0.0, w(y), KEEPER_Z), (0.0, w(y) + 0.012, KEEPER_Z)]), scale=0.3)
    for y in (3.4, 3.55, 3.7):
        for s in (-1, 1):
            a, front, back, zc, e, _ = _section(0.0, 0.0)(w(y))
            stud(f, (s * a, w(y), zc), (s, 0.0, 0.0), 0.009, 0.007)
            stud(f, (s * a * 0.6, w(y), zc + front * 0.97), (0.0, 0.0, 1.0), 0.008, 0.006)


def _gorget(f: Frame) -> None:
    for k, (y, r) in enumerate(((3.865, 0.115), (3.9, 0.105))):
        profile = [(r - 0.012, 0.0), (r + 0.004, 0.012), (r + 0.004, 0.05), (r - 0.012, 0.056)]
        grid = lathe((0.0, w(y), KEEPER_Z), (0.0, 1.0, 0.0), profile, res(f, 24, floor=8), across=(1.0, 1.05))
        skin(f, 'plate_steel', grid, scale=0.5, offset=(0.0, 0.3 * k))
        if f.detail == 0:
            stud(f, (0.0, w(y) + 0.03, KEEPER_Z + r * 1.05 + 0.004), (0.0, 0.0, 1.0), 0.007, 0.005)


def _pauldron(f: Frame, side: int) -> None:
    """A dome over the shoulder and three lames overlapping down the arm, joined with brass rivets."""
    _joint, axis, top = _shoulder(side)
    count = res(f, 22, floor=8)
    dome = _DOME
    grid = lathe(top, axis, dome if f.detail == 0 else [dome[0], dome[2], dome[4], dome[5]], count, across=(1.0, 1.1))
    centres = np.array([top + axis * y for _r, y in (dome if f.detail == 0 else [dome[0], dome[2], dome[4], dome[5]])])
    skin(f, 'plate_steel', dent(grid, _bite() if side < 0 and f.detail == 0 else [], centres=centres), centres=centres, scale=0.5)
    if side < 0 and f.detail == 0:
        for p, outward in _bite_marks():
            stud(f, p - outward * 0.019, outward, 0.007, 0.003, 'plain_dark')
    lames = 3 if f.detail == 0 else 2
    for j in range(lames):
        start = 0.13 + 0.048 * j
        r = 0.141 - 0.011 * j
        profile = [(r - 0.006, start), (r + 0.008, start + 0.012), (r + 0.008, start + 0.062), (r - 0.002, start + 0.07)]
        ring = lathe(top, axis, profile, count, across=(1.0, 1.1))
        ring_centres = np.array([top + axis * y for _r, y in profile])
        skin(f, 'plate_steel', ring, centres=ring_centres, scale=0.5, offset=(0.2 * j, 0.0))
        if f.detail == 0:
            for k in range(3):
                angle = math.pi * (0.25 + 0.25 * k) + (math.pi if side < 0 else 0.0)
                u, v, _ = basis(axis)
                outward = unit(math.cos(angle) * u + math.sin(angle) * v * 1.1)
                stud(f, top + axis * (start + 0.036) + outward * (r + 0.008), outward, 0.008, 0.006)


def _arm(f: Frame, side: int) -> None:
    """The arm: upper arm, the elbow's cop, vambrace with a flared cuff, and the gauntlet with four fingers and a thumb."""
    shoulder = np.array([side * 0.285, w(3.78), KEEPER_Z])
    upper = unit((side * math.sin(math.radians(20.0)), -math.cos(math.radians(20.0)), 0.03))
    lower = unit((-side * math.sin(math.radians(12.0)), -math.cos(math.radians(12.0)), 0.08))
    count = res(f, 14, floor=6)
    start = shoulder + upper * 0.1
    elbow = shoulder + upper * 0.29
    for origin, axis, profile in ((start, upper, [(0.05, 0.0), (0.052, 0.1), (0.046, 0.19)]),
                                  (elbow, lower, [(0.046, -0.02), (0.05, 0.03), (0.045, 0.11), (0.037, 0.2), (0.034, 0.235), (0.05, 0.262)])):
        centres = np.array([origin + axis * y for _r, y in profile])
        skin(f, 'plate_steel', lathe(origin, axis, profile, count), centres=centres, scale=0.4)
    cop = [(0.03, -0.04), (0.062, -0.02), (0.066, 0.01), (0.05, 0.04), (0.03, 0.05)]
    skin(f, 'plate_steel', lathe(elbow, unit(np.cross(upper, (0.0, 0.0, 1.0))) * side, cop, count), scale=0.3)
    # a black strap round the upper arm under the pauldron, with a brass buckle
    band = shoulder + upper * 0.215
    strap = [(0.054, 0.0), (0.058, 0.004), (0.058, 0.026), (0.054, 0.03)]
    skin(f, 'leather_black', lathe(band, upper, strap, count), centres=np.array([band + upper * y for _r, y in strap]), scale=0.2)
    stud(f, band + upper * 0.015 + (0.0, 0.0, 0.058), (0.0, 0.0, 1.0), 0.008, 0.005)
    wrist = elbow + lower * 0.262
    # the hand: a back plate and knuckles, then four fingers and the thumb
    across = unit(np.cross(lower, (0.0, 0.0, 1.0)))
    bar(f, 'plate_steel', wrist, wrist + lower * 0.085, 0.082, 0.034, bevel=0.005, up=(0.0, 0.0, 1.0))
    if f.detail >= 1:
        bar(f, 'plate_steel', wrist + lower * 0.085, wrist + lower * 0.16, 0.074, 0.03)
        return
    for k, off in enumerate((-0.03, -0.01, 0.01, 0.03)):
        base = wrist + lower * 0.085 + across * off * side
        length = (0.07, 0.078, 0.075, 0.06)[k]
        tip = base + lower * length + across * off * side * 0.2
        bar(f, 'plate_steel', base, tip, 0.017, 0.02, bevel=0.003, up=(0.0, 0.0, 1.0))
    thumb = wrist + lower * 0.04 + across * 0.045 * side
    bar(f, 'plate_steel', thumb, thumb + lower * 0.05 + across * 0.02 * side, 0.02, 0.022, bevel=0.003, up=(0.0, 0.0, 1.0))
    stud(f, wrist + lower * 0.02 + (0.0, 0.0, 0.019), (0.0, 0.0, 1.0), 0.008, 0.005)


def _helm(f: Frame) -> None:
    """A bascinet with a pointed visor: skull, snout with an eye slit and breaths, pivot rivets and a comb along the crown."""
    base = w(3.93)
    z = KEEPER_Z + 0.01
    skull = [(0.128, 0.0), (0.122, 0.02), (0.114, 0.08), (0.11, 0.14), (0.098, 0.2), (0.07, 0.248), (0.035, 0.274), (0.0, 0.284)]
    count = res(f, 26, floor=8)
    shape = skull if f.detail == 0 else skull[::2]
    centres = np.array([(0.0, base + y, z) for _r, y in shape])
    grid = lathe((0.0, base, z), (0.0, 1.0, 0.0), shape, count, across=(1.0, 1.12))
    dents = [Dent((0.05, base + 0.17, z + 0.12), 0.04, 0.01), Dent((-0.1, base + 0.12, z + 0.04), 0.03, 0.008)] if f.detail == 0 else []
    skin(f, 'plate_steel', dent(grid, dents, centres=centres), centres=centres, scale=0.4)
    nose = np.array([0.0, base + 0.115, z + 0.12])
    axis = unit((0.0, -0.1, 1.0))
    snout = [(0.082, 0.0), (0.072, 0.045), (0.05, 0.11), (0.024, 0.17), (0.0, 0.205)]
    snout = snout if f.detail == 0 else [snout[0], snout[2], snout[4]]
    skin(f, 'plate_steel', lathe(nose, axis, snout, res(f, 14, floor=6), across=(1.0, 1.0)), centres=np.array([nose + axis * y for _r, y in snout]), scale=0.4)
    if f.detail > 0:
        return
    # the eye slit above the snout, rows of dark breaths down each side of it, and the pivot rivets either side of the skull
    box(f, 'plain_dark', (-0.042, base + 0.2, z + 0.097), (0.042, base + 0.212, z + 0.103), grain=0)
    radii = [r for r, _d in snout]
    depths = [d for _r, d in snout]
    for d in (0.05, 0.075, 0.1, 0.125):
        r = float(np.interp(d, depths, radii))
        for side in (-1, 1):
            stud(f, nose + axis * d + (side * r, 0.0, 0.0), (side, 0.0, 0.0), 0.004, 0.002, 'plain_dark')
    for side in (-1, 1):
        stud(f, (side * 0.131, base + 0.12, z + 0.01), (side, 0.0, 0.0), 0.012, 0.01)
    # the comb: a thin bright ridge over the crown from the brow to the nape
    front = [(0.0, base + d, z + r * 1.12 + 0.006) for r, d in skull[3:]]
    rear = [(0.0, base + d, z - r * 1.12 - 0.006) for r, d in skull[3:]][::-1]
    path = front + rear[1:]
    for a, b in zip(path, path[1:]):
        bar(f, 'steel_bright', a, b, 0.012, 0.012, up=(1.0, 0.0, 0.0))


def _tabard(f: Frame) -> None:
    """The tabard: a front and a back panel hanging from the belt, folded, the faded wyvern on the front."""
    cols = res(f, 14, floor=3)
    rows = res(f, 8, floor=2)
    for side, z, flare in ((1, KEEPER_Z + 0.172, 0.03), (-1, KEEPER_Z - 0.138, -0.03)):
        grid = np.zeros((cols + 1, rows + 1, 3))
        for j in range(rows + 1):
            t = j / rows
            y = w(2.98) + (w(3.5) - w(2.98)) * t
            half = 0.17 + 0.03 * (1.0 - t)
            for i in range(cols + 1):
                s = i / cols
                fold = 0.012 * math.sin(2 * math.pi * 3.0 * s + side) * (1.0 - t * 0.6) if f.detail == 0 else 0.0
                grid[i, j] = (-half + 2 * half * s, y, z + flare * (1.0 - t) * 0.5 * side + fold * side)
        sheet(f, 'tabard_faded', grid, (0.0, 0.0, 1.0, 1.0), facing=(0.0, 0.0, float(side)))


def _belt(f: Frame) -> None:
    rows = [w(3.455), w(3.505)]
    grid = section_grid(rows, res(f, 56, floor=14), _section(0.022, 0.0))
    centres = np.array([(0.0, y, KEEPER_Z) for y in rows])
    skin(f, 'leather_black', grid, centres=centres, scale=0.3)
    if f.detail > 0:
        return
    front = float(KEEPER_Z + _section(0.022, 0.0)(w(3.48))[1])
    box(f, 'brass', (-0.032, w(3.455) - 0.004, front - 0.002), (0.032, w(3.505) + 0.004, front + 0.014), bevel=0.004)
    box(f, 'plain_dark', (-0.018, w(3.462), front + 0.013), (0.018, w(3.498), front + 0.017), grain=0)
    box(f, 'leather_black', (0.04, w(3.3), front - 0.002), (0.07, w(3.46), front + 0.006), bevel=0.003)
    for k in range(3):
        nail(f, (0.055, w(3.34 + 0.04 * k), front + 0.0075), size=0.012, material='brass')


def _stand(f: Frame) -> None:
    """The wooden stand: a turned foot on the shelf, a post up the middle of the harness and a neck block under the helm."""
    z = KEEPER_Z
    foot = [(0.0, 0.0), (0.15, 0.0), (0.16, 0.012), (0.14, 0.03), (0.06, 0.05), (0.045, 0.08), (0.04, 0.12)]
    revolve(f, 'oak_dark', (0.0, SHELF_TOP, z), foot if f.detail == 0 else [foot[0], foot[1], foot[3], foot[5], foot[6]], res(f, 16, floor=8))
    revolve(f, 'oak_mid', (0.0, SHELF_TOP + 0.12, z), [(0.04, 0.0), (0.034, 0.6), (0.034, 0.74)], res(f, 10, floor=5))
    revolve(f, 'oak_mid', (0.0, w(3.78), z), [(0.045, 0.0), (0.05, 0.1), (0.0, 0.1)], 8)
    if f.detail == 0:
        # an iron strap from the neck block back to the board
        bar(f, 'iron', (0.0, w(3.9), z - 0.05), (0.0, w(3.9), BOARD_BACK + 0.07), 0.03, 0.012)
        bolt(f, 0.0, w(3.9), BOARD_FRONT, 0.02)


@furnishing('keeper_harness', (1.6, 2.12, 1.23), "the keeper's plate on its board: a dented, oiled and polished harness with a crease where a wyvern bit the left pauldron, "
            'a bascinet, brass rivets, black straps and a faded blue tabard with a gold wyvern, on a shelf with a brass plaque and two candles')
def keeper_harness(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, *mount_massing_boxes(KEEPER_MOUNT), ('plate_steel', (-0.22, w(3.3), KEEPER_Z - 0.11), (0.22, w(3.9), KEEPER_Z + 0.15)),
                ('plate_steel', (-0.11, w(3.93), KEEPER_Z - 0.12), (0.11, w(4.21), KEEPER_Z + 0.2)),
                ('plate_steel', (-0.42, w(3.62), KEEPER_Z - 0.14), (-0.17, w(3.9), KEEPER_Z + 0.14)),
                ('plate_steel', (0.17, w(3.62), KEEPER_Z - 0.14), (0.42, w(3.9), KEEPER_Z + 0.14)),
                ('tabard_faded', (-0.2, w(2.98), KEEPER_Z - 0.14), (0.2, w(3.5), KEEPER_Z + 0.17)))
        return
    build_mount(f, KEEPER_MOUNT)
    _stand(f)
    _tabard(f)
    _cuirass(f)
    _belt(f)
    _gorget(f)
    _helm(f)
    for side in (-1, 1):
        _pauldron(f, side)
        _arm(f, side)


#: The haft's axis above the beard's tip, and in front of the board, in the axe's model.
_HAFT_Y, _HAFT_Z = 0.24, 0.06
#: The axe head's outline in metres along the haft (x) and up from the haft's axis (y): the eye, a short poll, the horn, a nicked edge and the beard.
_HEAD_RAW = [(0.405, 0.045), (0.49, 0.05), (0.53, 0.085), (0.575, 0.16), (0.605, 0.185), (0.628, 0.15), (0.638, 0.1), (0.629, 0.088), (0.64, 0.076),
         (0.645, 0.03), (0.64, -0.03), (0.629, -0.052), (0.641, -0.066), (0.646, -0.09), (0.632, -0.15), (0.6, -0.2), (0.57, -0.235), (0.545, -0.22),
         (0.53, -0.17), (0.51, -0.1), (0.49, -0.05), (0.405, -0.045), (0.385, 0.0)]
_HEAD = [(0.5 + (x - 0.5) * 1.35 if x > 0.5 else x, y) for x, y in _HEAD_RAW]


def _axe_head(f: Frame) -> None:
    z = _HAFT_Z
    outline = [(x, y + _HAFT_Y) for x, y in _HEAD]
    axes = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    if f.detail == 0:
        bevelled_plate(f, 'plate_steel', 'plate_steel', outline, axes, (0.0, 0.0, z), 0.03, 0.022)
    else:
        plate(f, 'plate_steel', outline, axes, (0.0, 0.0, z), 0.03)
    # the eye: an iron collar on the haft
    revolve(f, 'iron', (0.395, _HAFT_Y, z), [(0.03, 0.0), (0.038, 0.01), (0.038, 0.09), (0.03, 0.1)], res(f, 10, floor=5), axis=(1.0, 0.0, 0.0))
    if f.detail > 0:
        return
    # the sharpened edge, bright, along the nicked front of the blade
    edge = [p for p in outline if p[0] > 0.6]
    for a, b in zip(edge, edge[1:]):
        bar(f, 'steel_bright', (a[0], a[1], z), (b[0], b[1], z), 0.012, 0.006, up=(0.0, 0.0, 1.0))
    # the runed cheek-plate, framed in brass and riveted on
    x0, x1, y0, y1 = 0.545, 0.645, _HAFT_Y - 0.115, _HAFT_Y + 0.115
    top = z + 0.0158
    f.quad('axe_cheek', (x0, y0, top), (x1, y0, top), (x1, y1, top), (x0, y1, top), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        bar(f, 'brass', (ax, ay, top), (bx, by, top), 0.008, 0.004, up=(0.0, 0.0, 1.0))
    for k in range(3):
        stud(f, (0.42 + 0.034 * k, _HAFT_Y + 0.036, z + 0.012), (0.0, 0.0, 1.0), 0.008, 0.006)
    # langets: iron strips down the haft from the eye
    for sy in (-1, 1):
        bar(f, 'iron', (0.12, _HAFT_Y + sy * 0.026, z), (0.4, _HAFT_Y + sy * 0.026, z), 0.012, 0.014, bevel=0.002, up=(0.0, 0.0, 1.0))


def _axe_haft(f: Frame) -> None:
    z = _HAFT_Z
    sides = res(f, 10, floor=5)
    haft = [(0.02, 0.0), (0.0235, 0.04), (0.022, 0.1), (0.0215, 0.95), (0.0235, 1.0)]
    revolve(f, 'oak_mid', (-0.6, _HAFT_Y, z), haft, sides, axis=(1.0, 0.0, 0.0))
    if f.detail > 0:
        return
    # the grip: leather wound in a spiral, drawn as a ridged sleeve, with a bound end and a thong with a brass bead
    wrap = [(0.0215, 0.12)]
    for k in range(15):
        wrap += [(0.0262, 0.12 + 0.02 * k + 0.008), (0.0225, 0.12 + 0.02 * k + 0.014)]
    wrap.append((0.0215, 0.12 + 0.3))
    revolve(f, 'leather_black', (-0.6, _HAFT_Y, z), wrap, 10, axis=(1.0, 0.0, 0.0))
    revolve(f, 'iron', (-0.6, _HAFT_Y, z), [(0.0, -0.004), (0.026, -0.004), (0.026, 0.02), (0.022, 0.03), (0.0, 0.03)], 10, axis=(1.0, 0.0, 0.0))
    prev = (-0.6, _HAFT_Y, z - 0.026)
    for k in range(1, 6):
        t = k / 5.0
        p = (-0.6 + 0.03 * t, _HAFT_Y - 0.12 * math.sin(math.pi * t) - 0.02 * t, z - 0.026 - 0.01 * math.sin(math.pi * t))
        bar(f, 'leather_black', prev, p, 0.012, 0.006)
        prev = p
    revolve(f, 'brass', (prev[0], prev[1] - 0.012, prev[2]), [(0.0, 0.0), (0.012, 0.006), (0.012, 0.018), (0.0, 0.024)], 8, axis=(0.0, 1.0, 0.0))


def _axe_brackets(f: Frame) -> None:
    for x in (-0.28, 0.2):
        box(f, 'iron', (x - 0.03, _HAFT_Y - 0.06, 0.0), (x + 0.03, _HAFT_Y - 0.02, 0.012), bevel=0.003, grain=0)
        bar(f, 'iron', (x, _HAFT_Y - 0.036, 0.006), (x, _HAFT_Y - 0.036, _HAFT_Z + 0.036), 0.024, 0.012, bevel=0.002, up=(0.0, 1.0, 0.0))
        bar(f, 'iron', (x, _HAFT_Y - 0.036, _HAFT_Z + 0.036), (x, _HAFT_Y + 0.02, _HAFT_Z + 0.036), 0.024, 0.012, bevel=0.002, up=(0.0, 0.0, 1.0))
        if f.detail == 0:
            bolt(f, x, _HAFT_Y - 0.04, 0.012, 0.009)


@furnishing('battle_axe', (1.31, 0.43, 0.1), 'a long-hafted bearded axe with a nicked edge and a runed cheek, its haft wrapped at the grip, lying on two iron brackets; '
            'the origin is the front of the board it hangs on, under the beard')
def battle_axe(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.6, _HAFT_Y - 0.022, _HAFT_Z - 0.022), (0.4, _HAFT_Y + 0.022, _HAFT_Z + 0.022)),
                ('plate_steel', (0.385, 0.0, _HAFT_Z - 0.015), (0.697, 0.43, _HAFT_Z + 0.015)), ('iron', (-0.31, _HAFT_Y - 0.06, 0.0), (0.23, _HAFT_Y - 0.02, 0.1)))
        return
    _axe_haft(f)
    _axe_head(f)
    _axe_brackets(f)
