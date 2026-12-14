"""The bakery's oven and its firewood: a domed brick oven built against a wall, with its iron door and peel, and a rick of split logs."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import box, extrude, face, furnishing, massing, obox
from openglcontext_towns.heroes.trades.shapes import blob, lathe, parametric, ring
from openglcontext_towns.rng import Stream

__all__ = ['PIECES']

PIECES: tuple[str, ...] = ('bakery_oven', 'bakery_woodstack')

#: The oven's mouth: half width, height of the springing of the arch above the floor of the oven, and the oven floor's height.
MOUTH_HALF = 0.3
MOUTH_SPRING = 1.14
OVEN_FLOOR = 0.97
#: Where the front of the masonry face stands (z) and how thick it is.
FACE_Z = 0.5
FACE_DEPTH = 0.14
#: The dome: centre z, radii and height, over the oven floor.
DOME_Z = -0.05
DOME_RX = 0.98
DOME_RZ = 0.88
DOME_HEIGHT = 0.8


def _voussoirs(f: Frame, material: str, centre: tuple[float, float], inner: float, outer: float, z0: float, z1: float, count: int) -> None:
    """A half ring of arch stones about ``centre`` (x, y), from ``inner`` to ``outer`` radius, across z from ``z0`` to ``z1``."""
    cx, cy = centre
    mid = (inner + outer) / 2
    step = math.pi / count
    for k in range(count):
        a = step * (k + 0.5)
        r_hat = np.array([math.cos(a), math.sin(a), 0.0])
        t_hat = np.array([-math.sin(a), math.cos(a), 0.0])
        axes = np.stack([r_hat, t_hat, np.array([0.0, 0.0, 1.0])])
        half = ((outer - inner) / 2, mid * step / 2 * 0.97, (z1 - z0) / 2)
        obox(f, material, (cx + r_hat[0] * mid, cy + r_hat[1] * mid, (z0 + z1) / 2), axes, half, bevel=0.006, grain=1)


def _spandrel(f: Frame, side: float, centre: tuple[float, float], radius: float, top: float, edge: float, z0: float, z1: float, material: str) -> None:
    """The wall between an arch of ``radius`` about ``centre`` and a square corner at ``(edge, top)``, on the side ``side`` (1 right, -1 left)."""
    cx, cy = centre
    steps = 8 if f.detail == 0 else 4
    corner = (side * edge, top)
    arc = [(cx + side * radius * math.cos(math.pi / 2 * (1 - k / steps)), cy + radius * math.sin(math.pi / 2 * (1 - k / steps))) for k in range(steps + 1)]
    section = [corner, (cx, top), *arc, (side * edge, cy)]
    extrude(f, material, section, (0.0, 0.0, z0), (1, 0, 0), (0, 1, 0), (0, 0, z1 - z0), grain=(0.0, 1.0, 0.0))


def _mouth(f: Frame) -> None:
    """The masonry face of the oven: two piers, a ring of arch stones over the mouth, the wall above and a stone cornice."""
    z0, z1 = FACE_Z, FACE_Z + FACE_DEPTH
    reach = 0.78
    spring = MOUTH_SPRING
    for side in (-1, 1):
        lo, hi = sorted((side * MOUTH_HALF, side * reach))
        box(f, 'brick_oven', (lo, OVEN_FLOOR, z0), (hi, spring, z1), bevel=0.006, grain=0)
    outer = MOUTH_HALF + 0.12
    _voussoirs(f, 'brick_oven', (0.0, spring), MOUTH_HALF, outer, z0, z1, 9 if f.detail == 0 else 5)
    for side in (-1, 1):
        _spandrel(f, side, (0.0, spring), outer, 1.7, reach, z0, z1, 'brick_oven')
    box(f, 'stone_warm', (-0.86, 1.7, z0 - 0.04), (0.86, 1.78, z1 + 0.06), bevel=0.008, grain=0)
    # the sill, a stone worn smooth where the loaves are drawn out
    box(f, 'stone_warm', (-MOUTH_HALF - 0.04, OVEN_FLOOR, z0 + 0.02), (MOUTH_HALF + 0.04, OVEN_FLOOR + 0.015, 0.86), bevel=0.004, grain=0)


def _inside(f: Frame) -> None:
    """The baking chamber seen through the mouth: sooted walls, a vault, and a bed of embers on the floor."""
    if f.detail >= 2:
        return
    half, spring, floor = MOUTH_HALF, MOUTH_SPRING, OVEN_FLOOR + 0.004
    front, back = FACE_Z + FACE_DEPTH + 0.005, -0.2
    soot = 'brick_sooted'
    face(f, 'soot', [np.array([-half, floor, front]), np.array([half, floor, front]), np.array([half, floor, back]), np.array([-half, floor, back])], np.array([0.0, 1.0, 0.0]))
    for side in (-1, 1):
        face(f, soot, [np.array([side * half, floor, front]), np.array([side * half, spring, front]), np.array([side * half, spring, back]),
                       np.array([side * half, floor, back])], np.array([-side, 0.0, 0.0]))
    steps = 8 if f.detail == 0 else 4
    for k in range(steps):
        a0, a1 = math.pi * k / steps, math.pi * (k + 1) / steps
        p0 = np.array([half * math.cos(a0), spring + half * math.sin(a0)])
        p1 = np.array([half * math.cos(a1), spring + half * math.sin(a1)])
        mid = (a0 + a1) / 2
        face(f, soot, [np.array([p0[0], p0[1], front]), np.array([p1[0], p1[1], front]), np.array([p1[0], p1[1], back]), np.array([p0[0], p0[1], back])],
             np.array([-math.cos(mid), -math.sin(mid), 0.0]))
    face(f, 'soot', [np.array([-half, floor, back]), np.array([half, floor, back]), np.array([half, spring, back]), np.array([-half, spring, back])],
         np.array([0.0, 0.0, 1.0]))
    face(f, 'soot', [np.array([half * math.cos(math.pi * k / steps), spring + half * math.sin(math.pi * k / steps), back]) for k in range(steps + 1)],
         np.array([0.0, 0.0, 1.0]))
    stream = Stream('oven_embers')
    spots = [(-0.14, 0.12), (0.05, 0.2), (0.15, 0.02), (-0.05, -0.05), (0.0, 0.08)] if f.detail == 0 else [(-0.1, 0.1), (0.1, 0.0)]
    for x, z in spots:
        blob(f, 'embers', (x, 0.0, z), (stream.uniform(0.06, 0.1), 0.025, stream.uniform(0.05, 0.08)), columns=7 if f.detail == 0 else 5,
             rows=3, base=floor, stream=stream.child(x, z), lump=0.15, turn=stream.uniform(0, 3))
    if f.detail == 0:
        for x, z in ((-0.2, 0.0), (0.2, 0.15), (0.12, -0.1)):
            blob(f, 'coal', (x, 0.0, z), (0.035, 0.02, 0.03), columns=6, rows=3, base=floor, stream=stream.child(z, x), lump=0.2)


def _dome(f: Frame) -> None:
    """The brick dome: a half ellipsoid over the oven floor, open at the front where the masonry face cuts it, so the mouth looks into the chamber."""
    columns, rows = (30, 10) if f.detail == 0 else (16, 5)
    reach = (FACE_Z - DOME_Z) / DOME_RZ

    def shape(u: float, v: float) -> np.ndarray:
        phi = v * math.pi / 2
        r = math.cos(phi)
        cut = math.asin(min(1.0, reach / max(r, 1e-6)))
        theta = math.pi - cut + u * (math.pi + 2.0 * cut)
        return np.array([DOME_RX * r * math.cos(theta), OVEN_FLOOR + DOME_HEIGHT * math.sin(phi) ** 0.9, DOME_Z + DOME_RZ * r * math.sin(theta)])

    parametric(f, 'brick_oven', shape, columns, rows, centre=(0.0, OVEN_FLOOR + 0.2, DOME_Z), closed=False)


def _base(f: Frame) -> None:
    """The plastered base: a plinth, two piers round a wood-store niche with a lintel, and a stone slab for the floor of the oven."""
    box(f, 'stone_grey', (-1.13, 0.0, -0.97), (1.13, 0.1, 0.84), bevel=0.01, grain=0)
    for lo, hi in (((-1.1, 0.1, -0.95), (-0.5, 0.92, 0.8)), ((0.5, 0.1, -0.95), (1.1, 0.92, 0.8)), ((-0.5, 0.1, -0.95), (0.5, 0.92, -0.35)),
                   ((-0.5, 0.58, -0.35), (0.5, 0.92, 0.8))):
        box(f, 'plaster_worn', lo, hi, bevel=0.008, grain=1)
    box(f, 'oak_dark', (-0.52, 0.52, 0.76), (0.52, 0.6, 0.84), bevel=0.006, grain=0)
    box(f, 'soot', (-0.5, 0.1, -0.35), (0.5, 0.58, -0.34))
    box(f, 'stone_warm', (-1.12, 0.92, -0.97), (1.12, OVEN_FLOOR, 0.82), bevel=0.008, grain=0)


def _log(f: Frame, material_bark: str, material_cut: str, x: float, y: float, z0: float, length: float, radius: float, stream: Stream, *, sides: int = 7) -> None:
    """One split log lying along z from ``z0``: a half or a quarter of a round log, bark on the curve and pale split faces on the flats, resting at height ``y``."""
    turn = stream.uniform(0.0, 2 * math.pi)
    quarter = stream.chance(0.3)
    spread = math.pi / 2 if quarter else math.pi
    arc = [(radius * math.cos(turn + spread * k / (sides - 1)) * stream.uniform(0.96, 1.04), radius * math.sin(turn + spread * k / (sides - 1)) * stream.uniform(0.96, 1.04))
           for k in range(sides)]
    if quarter:
        section = [(0.0, 0.0), *arc]
        mats = [material_cut] + [material_bark] * (sides - 1) + [material_cut]
    else:
        section = arc
        mats = [material_bark] * (sides - 1) + [material_cut]
    extrude(f, mats, section, (x, y, z0), (1, 0, 0), (0, 1, 0), (0, 0, length), grain=(0.0, 0.0, 1.0))


def _niche_logs(f: Frame) -> None:
    """Firewood stored in the niche under the oven."""
    if f.detail > 0:
        box(f, 'oak_weathered', (-0.42, 0.1, -0.3), (0.42, 0.45, 0.6))
        return
    stream = Stream('oven_niche_logs')
    for row, count in enumerate((5, 4, 3)):
        for k in range(count):
            x = -0.4 + (k + 0.5 + (0.5 if row == 1 else 0.0)) * 0.8 / 5 if row != 2 else -0.2 + k * 0.2
            _log(f, 'oak_dark', 'oak_mid', x, 0.2 + row * 0.15, -0.3, 0.9, 0.07, stream.child(row, k), sides=5)


def _door(f: Frame) -> None:
    """The iron door of the mouth, leaning against the face beside the mouth, its top tipped back."""
    half, height = 0.3, 0.52
    steps = 8 if f.detail == 0 else 4
    arch = [(half * math.cos(math.pi * k / steps), height + half * 0.5 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
    section = [(-half, 0.0), (half, 0.0), *arch]
    tilt = math.radians(14)
    up = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
    out = np.array([0.0, math.sin(tilt), math.cos(tilt)])
    origin = np.array([-0.8, OVEN_FLOOR + 0.03, 0.8])
    extrude(f, 'iron_forged', section, origin, (1, 0, 0), up, out * 0.02, grain=up)
    if f.detail == 0:
        for k in (0.18, 0.4):
            box_axes = np.stack([np.array([1.0, 0.0, 0.0]), up, out])
            obox(f, 'iron', origin + up * k + out * 0.026, box_axes, (half * 0.96, 0.02, 0.008), bevel=0.003, grain=0)
        ring(f, 'iron', tuple(origin + up * (height * 0.7) + out * 0.04), 0.04, 0.006, axis='z', sides=5, segments=10)


def _peel(f: Frame) -> None:
    """The baker's peel standing on the platform in the back left corner, its top leaning on the wall: a long handle and a wide thin blade at the foot."""
    foot = np.array([-1.0, OVEN_FLOOR + 0.004, -0.7])
    top = np.array([-1.0, OVEN_FLOOR + 1.58, -0.95])
    axis = top - foot
    length = float(np.linalg.norm(axis))
    along = axis / length
    across = np.array([1.0, 0.0, 0.0])
    normal = np.cross(across, along)
    axes = np.stack([across, along, normal])
    if f.detail >= 2:
        obox(f, 'oak_mid', foot + along * 0.9, axes, (0.15, 0.9, 0.012))
        return
    blade = 0.45
    obox(f, 'oak_mid', foot + along * (blade + (length - blade) / 2), axes, (0.017, (length - blade) / 2, 0.017), bevel=0.004, grain=1)
    section = [(-0.15, 0.0), (0.15, 0.0), (0.15, 0.4), (0.1, 0.44), (0.0, 0.452), (-0.1, 0.44), (-0.15, 0.4)]
    extrude(f, 'oak_mid', section, foot - normal * 0.007, across, along, normal * 0.014, grain=along)
    if f.detail == 0:
        obox(f, 'oak_dark', foot + along * (blade + 0.02), axes, (0.03, 0.025, 0.02), bevel=0.003, grain=1)


def _stack(f: Frame) -> None:
    """The chimney: a sooted brick stack on the face, a stone cap and a clay pot."""
    box(f, 'brick_sooted', (-0.32, 1.3, 0.3), (0.32, 2.42, 0.64), bevel=0.008, grain=1)
    box(f, 'stone_warm', (-0.38, 2.42, 0.26), (0.38, 2.5, 0.68), bevel=0.008, grain=0)
    lathe(f, 'terracotta', (0.0, 2.5, 0.47), [(0.0, 0.0), (0.12, 0.0), (0.115, 0.05), (0.1, 0.14), (0.115, 0.17), (0.12, 0.2), (0.09, 0.2), (0.08, 0.17)], 14 if f.detail == 0 else 8)


@furnishing('bakery_oven', (2.28, 2.7, 1.83), 'a domed brick bread oven on a plastered base, its arched mouth glowing with embers, a brick stack above it, an iron door leaning '
            'beside the mouth and the long peel laid along the platform; the back stands against a wall and the front is the mouth, drawn out to the right and left for the baker')
def bakery_oven(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('plaster_worn', (-1.1, 0.0, -0.95), (1.1, 0.97, 0.8)), ('brick_oven', (-0.9, 0.97, -0.9), (0.9, 1.7, 0.5)),
                ('brick_oven', (-0.78, 0.97, 0.5), (0.78, 1.78, 0.64)), ('brick_sooted', (-0.32, 1.78, 0.3), (0.32, 2.5, 0.64)))
        return
    _base(f)
    _niche_logs(f)
    _dome(f)
    _mouth(f)
    _inside(f)
    _stack(f)
    _door(f)
    _peel(f)


@furnishing('bakery_woodstack', (1.54, 1.17, 0.7), 'a rick of split logs for the oven between two stakes, with a chopping block and a hatchet beside it; the log ends face the front')
def bakery_woodstack(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.7, 0.0, -0.2), (0.45, 1.1, 0.2)), ('oak_dark', (0.5, 0.0, -0.15), (0.74, 0.34, 0.3)))
        return
    stream = Stream('woodstack')
    rows = 8
    per_row = 8
    for row in range(rows):
        count = per_row - (1 if row % 2 else 0) - (2 if row > 5 else 0)
        for k in range(count):
            x = -0.62 + (k + 0.5 + (0.5 if row % 2 else 0.0)) * 1.1 / per_row
            y = 0.085 + row * 0.128
            wood = ('oak_dark', 'oak_mid')[(row + k) % 2]
            _log(f, 'oak_dark', 'oak_mid' if wood == 'oak_mid' else 'oak_weathered', x, y + stream.uniform(-0.01, 0.01), -0.22 + stream.uniform(-0.03, 0.03), 0.44 + stream.uniform(-0.04, 0.04),
                 stream.uniform(0.066, 0.078), stream.child(row, k), sides=6 if f.detail == 0 else 4)
    for x in (-0.72, 0.5):
        box(f, 'oak_dark', (x - 0.03, 0.0, -0.24), (x + 0.03, 1.15, -0.18), bevel=0.004, grain=1)
        box(f, 'oak_dark', (x - 0.03, 0.0, 0.18), (x + 0.03, 1.15, 0.24), bevel=0.004, grain=1)
    # the chopping block with a hatchet driven into it
    lathe(f, 'oak_weathered', (0.62, 0.0, 0.28), [(0.0, 0.0), (0.16, 0.0), (0.17, 0.2), (0.15, 0.34), (0.0, 0.34)], 12 if f.detail == 0 else 7, crease=60.0)
    if f.detail == 0:
        box(f, 'oak_mid', (0.54, 0.34, 0.26), (0.56, 0.62, 0.3), bevel=0.002, grain=1)
        box(f, 'steel_blued', (0.5, 0.52, 0.255), (0.6, 0.6, 0.305), bevel=0.002, grain=0)
