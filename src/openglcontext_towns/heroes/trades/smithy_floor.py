"""The smithy's heavy floor pieces: the anvil on its stump, the quench trough and the grindstone."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, disc, face, furnishing, massing, nail
from openglcontext_towns.heroes.trades.shapes import lathe, parametric, ring, tube
from openglcontext_towns.heroes.trades.smithy_tools import WORLD, frustum, rod, shaped_bar

__all__ = ['PIECES', 'FACE_HEIGHT']

PIECES: tuple[str, ...] = ('smithy_anvil', 'smithy_trough', 'smithy_grindstone')

#: The height of the anvil's working face above the floor, in metres.
FACE_HEIGHT = 0.8


def _count(f: Frame, fine: int, coarse: int, far: int) -> int:
    return fine if f.detail == 0 else coarse if f.detail == 1 else far


# --- anvil ----------------------------------------------------------------------------------------------------------

def _stump(f: Frame, x: float) -> None:
    """An oak stump 0.5 high, rooted wider at the foot, with an iron hoop near the top."""
    profile = [(0.0, 0.0), (0.29, 0.0), (0.262, 0.035), (0.238, 0.11), (0.23, 0.35), (0.236, 0.47), (0.23, 0.5), (0.0, 0.5)]
    lathe(f, 'oak_weathered', (x, 0.0, 0.0), profile, _count(f, 20, 10, 6), materials=['oak_weathered'] * 6 + ['oak_mid'])
    if f.detail == 0:
        ring(f, 'iron_forged', (x, 0.435, 0.0), 0.2365, 0.009, axis='y', sides=6, segments=24)
        # three splits running down from the top
        for a in (0.7, 2.6, 4.4):
            c, s = math.cos(a), math.sin(a)
            f.quad('soot', (x + c * 0.06, 0.5005, s * 0.06), (x + c * 0.2, 0.5005, s * 0.2), (x + c * 0.2 - s * 0.004, 0.5005, s * 0.2 + c * 0.004),
                   (x + c * 0.06 - s * 0.004, 0.5005, s * 0.06 + c * 0.004))


@furnishing('smithy_anvil', (0.7, FACE_HEIGHT, 0.58), 'a forged anvil with a horn toward -x, a steel face level at 0.8, a hardy hole and a pritchel hole, on an oak stump; the horn points left')
def smithy_anvil(f: Frame) -> None:
    dx = 0.04  # centres the whole piece on its footprint
    y0, y1 = 0.5, FACE_HEIGHT
    if f.detail >= 2:
        massing(f, ('oak_weathered', (dx - 0.17, 0.0, -0.29), (dx + 0.35, 0.5, 0.29)), ('iron_forged', (dx - 0.1, 0.5, -0.1), (dx + 0.2, 0.74, 0.1)),
                ('iron_forged', (dx - 0.38, 0.72, -0.05), (dx + 0.3, y1, 0.06)))
        return
    _stump(f, dx + 0.03)
    body = 'iron_forged'
    # the foot and waist: forged blocks drawn in toward the middle
    frustum(f, body, (dx - 0.14, dx + 0.21, -0.105, 0.105, y0), (dx - 0.11, dx + 0.18, -0.07, 0.07, 0.58), bottom=False)
    frustum(f, body, (dx - 0.09, dx + 0.15, -0.05, 0.05, 0.58), (dx - 0.07, dx + 0.2, -0.062, 0.062, 0.72))
    box(f, body, (dx - 0.08, 0.72, -0.066), (dx + 0.3, 0.775, 0.066), bevel=0.004, grain=0)
    # the steel face with the hardy hole cut in it
    box(f, 'steel_blued', (dx - 0.08, 0.775, -0.067), (dx + 0.187, y1, 0.067), bevel=0.003, grain=0)
    box(f, 'steel_blued', (dx + 0.213, 0.775, -0.067), (dx + 0.3, y1, 0.067), bevel=0.003, grain=0)
    for lo, hi in ((-0.067, -0.0135), (0.0135, 0.067)):
        box(f, 'steel_blued', (dx + 0.187, 0.775, lo), (dx + 0.213, y1, hi), bevel=0.002, grain=0)
    f.quad('soot', (dx + 0.187, 0.7752, 0.0135), (dx + 0.213, 0.7752, 0.0135), (dx + 0.213, 0.7752, -0.0135), (dx + 0.187, 0.7752, -0.0135))
    disc(f, 'soot', (dx + 0.262, y1 + 0.0006, 0.0), 0.0075, _count(f, 12, 8, 6))
    # the horn: a round cone drawn out from the face, its tip curling up a little
    rod_x = (dx - 0.08, dx - 0.38)

    def half(x: float) -> float:
        return 0.006 + 0.036 * ((x - rod_x[1]) / (rod_x[0] - rod_x[1])) ** 1.25

    shaped_bar(f, WORLD, body, rod_x[1], rod_x[0], half, lambda x: half(x) * 1.55, power=2.2, centre=(lambda x: y1 - 0.04 + 0.012 * ((rod_x[0] - x) / 0.3) ** 2, 0.0),
               columns=_count(f, 14, 8, 6), rows=_count(f, 8, 4, 3))
    box(f, 'steel_blued', (dx - 0.1, 0.775, -0.0675), (dx - 0.08, y1, 0.0675), bevel=0.002, grain=0)


# --- quench trough --------------------------------------------------------------------------------------------------

@furnishing('smithy_trough', (1.0, 0.569, 0.518), 'an oak quench trough on two bearers, bound with iron straps and filled with water to 0.4; the long side faces +z')
def smithy_trough(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.5, 0.0, -0.24), (0.5, 0.06, 0.24)), ('oak_mid', (-0.5, 0.06, -0.23), (0.5, 0.52, 0.23)))
        return
    t, y0, y1 = 0.05, 0.07, 0.52
    # two bearers, then the planked body
    for x in (-0.38, 0.38):
        box(f, 'oak_dark', (x - 0.06, 0.0, -0.24), (x + 0.06, y0, 0.24), bevel=0.008, grain=2)
    box(f, 'oak_mid', (-0.5, y0, -0.23), (0.5, y0 + 0.04, 0.23), bevel=0.006, grain=0)
    for z0, z1 in ((-0.23, -0.23 + t), (0.23 - t, 0.23)):
        box(f, 'oak_mid', (-0.5, y0 + 0.04, z0), (0.5, y1, z1), bevel=0.008, grain=0)
        if f.detail == 0:
            # the joint between the two planks of each long side
            box(f, 'oak_dark', (-0.5, (y0 + y1) / 2 + 0.02, z0 - 0.001), (0.5, (y0 + y1) / 2 + 0.024, z1 + 0.001), grain=0)
    for x0, x1 in ((-0.5, -0.5 + t), (0.5 - t, 0.5)):
        box(f, 'oak_mid', (x0, y0 + 0.04, -0.23 + t), (x1, y1, 0.23 - t), bevel=0.008, grain=2)
    f.quad('water', (-0.45, 0.42, 0.18), (0.45, 0.42, 0.18), (0.45, 0.42, -0.18), (-0.45, 0.42, -0.18))
    # iron straps round the trough at three places, riveted, and a rim strip along the top of each long side
    for x in (-0.32, 0.0, 0.32):
        for z, sign in ((-0.23, -1.0), (0.23, 1.0)):
            lo, hi = sorted((z, z + sign * 0.012))
            box(f, 'iron_forged', (x - 0.02, y0, lo), (x + 0.02, y1 + 0.004, hi), bevel=0.002, grain=1)
            nail(f, (x, y0 + 0.08, z + sign * 0.014), size=0.016)
            nail(f, (x, y1 - 0.08, z + sign * 0.014), size=0.016)
        for z in (-0.19, 0.19):
            box(f, 'iron_forged', (x - 0.02, y1, z - 0.04 if z < 0 else z - 0.04), (x + 0.02, y1 + 0.006, z + 0.04), grain=2)
    # a scoop with a turned handle lying across the rim
    rod(f, WORLD, 'oak_dark', [(0.16, y1 + 0.025, 0.265), (0.16, y1 + 0.035, 0.0), (0.16, y1 + 0.012, -0.25)], 0.014, _count(f, 6, 4, 3))


# --- grindstone -----------------------------------------------------------------------------------------------------

AXLE = 0.62  # height of the grindstone's axle


@furnishing('smithy_grindstone', (0.97, 0.93, 0.6), 'a sandstone grindstone 0.6 across on an oak trestle, turned by a crank at +x, running in a water trough; stand it with the '
            'crank toward the smith')
def smithy_grindstone(f: Frame) -> None:
    radius, width = 0.3, 0.1
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.3, 0.0, -0.27), (0.3, 0.1, 0.27)), ('stone_granite', (-0.05, 0.32, -0.3), (0.05, 0.92, 0.3)),
                ('oak_dark', (-0.3, 0.1, -0.27), (-0.22, 0.7, 0.27)), ('oak_dark', (0.22, 0.1, -0.27), (0.3, 0.7, 0.27)))
        return
    columns = _count(f, 32, 18, 8)

    def rim(u: float, v: float) -> np.ndarray:
        a = 2 * math.pi * u
        return np.array([-width / 2 + width * v, AXLE + radius * math.cos(a), radius * math.sin(a)])

    parametric(f, 'stone_granite', rim, columns, 1, want=lambda c, n: np.array([0.0, c[1] - AXLE, c[2]]))
    for x, sign in ((-width / 2, -1.0), (width / 2, 1.0)):
        face(f, 'stone_granite', [np.array([x, AXLE + radius * math.cos(2 * math.pi * k / columns), radius * math.sin(2 * math.pi * k / columns)]) for k in range(columns)],
             np.array([sign, 0.0, 0.0]), u_axis=(0.0, 0.0, 1.0), v_up=(0.0, 1.0, 0.0))
    # the axle, its washers and the crank
    steps = _count(f, 8, 5, 3)
    tube(f, 'iron_forged', [(-0.4, AXLE, 0.0), (0.5, AXLE, 0.0)], 0.022, steps)
    for x in (-0.07, 0.07):
        tube(f, 'iron_forged', [(x - 0.012 * np.sign(x), AXLE, 0.0), (x, AXLE, 0.0)], 0.06, steps + 4)
    arm = [(0.47, AXLE, 0.0), (0.47, AXLE + 0.045, 0.1), (0.47, AXLE + 0.045, 0.18)]
    rod(f, WORLD, 'iron_forged', arm, 0.014, steps, smooth=2)
    rod(f, WORLD, 'oak_mid', [(0.47, AXLE + 0.045, 0.18), (0.57, AXLE + 0.045, 0.18)], 0.02, steps)
    # the trestle: two frames each side of the water trough, joined by stretchers
    for x in (-0.28, 0.28):
        for z in (-0.25, 0.25):
            bar(f, 'oak_dark', (x, 0.02, z), (x, AXLE - 0.03, z * 0.2), 0.075, 0.05, bevel=0.006, up=(1.0, 0.0, 0.0))
        box(f, 'oak_dark', (x - 0.04, AXLE - 0.05, -0.08), (x + 0.04, AXLE + 0.07, 0.08), bevel=0.006, grain=1)
        box(f, 'oak_dark', (x - 0.025, 0.13, -0.2), (x + 0.025, 0.18, 0.2), bevel=0.004, grain=2)
    for z in (-0.25, 0.25):
        box(f, 'oak_dark', (-0.34, 0.08, z - 0.035), (0.34, 0.15, z + 0.035), bevel=0.006, grain=0)
    # the trough the stone dips into
    for z0, z1 in ((-0.21, -0.19), (0.19, 0.21)):
        box(f, 'oak_mid', (-0.19, 0.2, z0), (0.19, 0.4, z1), bevel=0.004, grain=0)
    for x0, x1 in ((-0.19, -0.17), (0.17, 0.19)):
        box(f, 'oak_mid', (x0, 0.2, -0.19), (x1, 0.4, 0.19), bevel=0.004, grain=2)
    box(f, 'oak_mid', (-0.19, 0.18, -0.21), (0.19, 0.2, 0.21), grain=0)
    f.quad('water', (-0.17, 0.355, 0.19), (0.17, 0.355, 0.19), (0.17, 0.355, -0.19), (-0.17, 0.355, -0.19))
