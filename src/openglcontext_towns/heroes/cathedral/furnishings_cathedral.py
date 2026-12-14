"""What stands in the church: the altar, the lectern, the communion rail, the font, the balcony's benches, candle stands, the great chandelier, a banner, the sanctuary lamp and the bell."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.furnishings_base import box, chain, massing, revolve
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, ring, tube

__all__ = ['candle']

STONE, CARVED, GILT, BRASS, SILVER = 'marble_carved', 'marble_statue', 'gilt', 'brass', 'silver'
EYE = np.eye(3)


def _fine(f: Frame, base: int) -> int:
    return base if f.detail == 0 else max(5, base // 2)


def candle(f: Frame, x: float, y: float, z: float, height: float = 0.2, radius: float = 0.012, *, lit: bool = True) -> None:
    """A wax candle standing on ``(x, y, z)``, with a flame where it is lit; at the coarsest detail nothing."""
    if f.detail >= 2:
        return
    revolve(f, 'wax_pale', (x, y, z), [(0.0, 0.0), (radius, 0.0), (radius, height), (radius * 0.6, height + 0.004), (0.0, height + 0.004)], 6)
    if lit and f.detail == 0:
        ellipsoid(f, 'flame', (x, y + height + 0.025, z), (0.007, 0.022, 0.007), count=6, rows=5)


@piece('cath_altar', (2.8, 1.67, 1.1), 'a marble altar table 2.4 m long with a leaf-carved frontal and a gilt crescent, a linen cloth, two candlesticks, a chalice and her emblem', kind='altar', budget=6000, tags=('altar',))
def altar(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (STONE, (-1.2, 0.0, -0.45), (1.2, 1.0, 0.45)), ('wax_pale', (-0.95, 1.02, -0.05), (-0.85, 1.35, 0.05)), ('wax_pale', (0.85, 1.02, -0.05), (0.95, 1.35, 0.05)))
        return
    box(f, 'marble_plinth', (-1.25, 0.0, -0.5), (1.25, 0.12, 0.5), grain=0)
    box(f, STONE, (-1.2, 0.12, -0.42), (1.2, 0.9, 0.42), grain=1)
    box(f, CARVED, (-1.4, 0.9, -0.55), (1.4, 1.02, 0.55), bevel=0.012, grain=0)
    if f.detail == 0:
        f.quad('relief_leaves', (-1.0, 0.2, 0.425), (1.0, 0.2, 0.425), (1.0, 0.45, 0.425), (-1.0, 0.45, 0.425), uv=[(0.0, 1.0), (3.0, 1.0), (3.0, 0.0), (0.0, 0.0)])
        f.quad('relief_leaves', (-1.0, 0.7, 0.425), (1.0, 0.7, 0.425), (1.0, 0.85, 0.425), (-1.0, 0.85, 0.425), uv=[(0.0, 1.0), (4.0, 1.0), (4.0, 0.0), (0.0, 0.0)])
        for sx in (-1.0, 1.0):
            revolve(f, GILT, (sx * 0.6, 0.55, 0.43), [(0.0, 0.0), (0.12, 0.0), (0.12, 0.02), (0.0, 0.02)], 10, axis=(0.0, 0.0, 1.0))
        revolve(f, GILT, (0.0, 0.58, 0.43), [(0.0, 0.0), (0.17, 0.0), (0.17, 0.025), (0.0, 0.025)], 14, axis=(0.0, 0.0, 1.0))
        revolve(f, 'altar_cloth', (0.0, 0.58, 0.455), [(0.0, 0.0), (0.12, 0.0), (0.12, 0.01), (0.0, 0.01)], 12, axis=(0.0, 0.0, 1.0))
    # the cloth hangs over the front and back edges of the top, with a gilt hem
    box(f, 'altar_cloth', (-1.2, 1.02, -0.5), (1.2, 1.035, 0.5), grain=0)
    box(f, 'altar_cloth', (-1.2, 0.72, 0.5), (1.2, 1.035, 0.52), grain=0)
    box(f, GILT, (-1.2, 0.7, 0.5), (1.2, 0.74, 0.525), grain=0)
    for sx in (-1.0, 1.0):
        x = sx * 0.9
        lathe(f, BRASS, (x, 1.035, 0.0), [(0.0, 0.0), (0.07, 0.0), (0.07, 0.02), (0.03, 0.06), (0.02, 0.2), (0.04, 0.24), (0.03, 0.3), (0.045, 0.31), (0.0, 0.31)], count=_fine(f, 14))
        candle(f, x, 1.345, 0.0, 0.28, 0.02)
    lathe(f, SILVER, (-0.3, 1.035, 0.1), [(0.0, 0.0), (0.06, 0.0), (0.06, 0.02), (0.015, 0.06), (0.015, 0.14), (0.05, 0.18), (0.055, 0.26), (0.0, 0.26)], count=_fine(f, 14))
    if f.detail == 0:
        # her emblem on its stand: a gilt crescent holding a star
        tube(f, GILT, [(0.4, 1.035, -0.05), (0.4, 1.3, -0.05)], 0.012, count=6)
        arc = [(0.4 + 0.13 * math.cos(a), 1.45 + 0.13 * math.sin(a), -0.05) for a in np.linspace(math.pi * 0.35, math.pi * 1.75, 12)]
        tube(f, GILT, arc, 0.02, count=6)
        revolve(f, GILT, (0.43, 1.45, -0.05), [(0.0, -0.03), (0.04, 0.0), (0.0, 0.03)], 8, axis=(0.0, 0.0, 1.0))
        # the sanctuary's book: closed, lying on a cushion
        box(f, 'velvet_red', (0.1, 1.035, 0.0), (0.46, 1.06, 0.22), bevel=0.006, grain=0)
        box(f, 'parchment', (0.12, 1.06, 0.02), (0.44, 1.095, 0.2), grain=0)


@piece('cath_lectern', (0.84, 1.22, 0.72), 'a lectern of marble with a brass desk holding an open book and a ribbon, on a stepped base', kind='lectern', budget=2500, tags=('lectern',))
def lectern(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (STONE, (-0.25, 0.0, -0.25), (0.25, 1.1, 0.25)), (BRASS, (-0.4, 1.1, -0.3), (0.4, 1.4, 0.3)))
        return
    box(f, STONE, (-0.35, 0.0, -0.3), (0.35, 0.12, 0.3), bevel=0.01, grain=0)
    lathe(f, STONE, (0.0, 0.12, 0.0), [(0.0, 0.0), (0.2, 0.0), (0.2, 0.06), (0.1, 0.14), (0.09, 0.8), (0.14, 0.9), (0.16, 0.98), (0.0, 0.98)], count=_fine(f, 16))
    # the desk: a board with a lip, holding an open book
    box(f, BRASS, (-0.42, 1.04, -0.32), (0.42, 1.12, 0.3), bevel=0.008, grain=0)
    box(f, 'parchment', (-0.32, 1.12, -0.22), (0.32, 1.15, 0.2), grain=0)
    box(f, BRASS, (-0.42, 1.12, 0.28), (0.42, 1.22, 0.32), bevel=0.01, grain=0)
    if f.detail == 0:
        box(f, 'velvet_red', (-0.02, 1.15, -0.2), (0.02, 1.152, 0.4))


@piece('cath_rail', (2.2, 0.98, 0.62), 'a section of the communion rail: a marble rail on turned balusters over a base, with a blue velvet cushion along the kneeling step before it', kind='rail', budget=3500, tags=('rail',))
def rail(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (STONE, (-1.1, 0.0, -0.1), (1.1, 0.95, 0.1)), ('velvet_blue', (-1.1, 0.0, 0.1), (1.1, 0.18, 0.5)))
        return
    box(f, STONE, (-1.1, 0.0, -0.12), (1.1, 0.1, 0.12), grain=0)
    box(f, CARVED, (-1.1, 0.88, -0.1), (1.1, 0.98, 0.1), bevel=0.02, grain=0)
    count = 11
    for k in range(count):
        x = -1.0 + 2.0 * k / (count - 1)
        lathe(f, CARVED, (x, 0.1, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.05, 0.05), (0.03, 0.16), (0.055, 0.3), (0.06, 0.4), (0.035, 0.55), (0.05, 0.65), (0.04, 0.78), (0.0, 0.78)], count=_fine(f, 10))
    box(f, STONE, (-1.1, 0.0, 0.12), (1.1, 0.1, 0.5), grain=0)
    box(f, 'velvet_blue', (-1.05, 0.1, 0.18), (1.05, 0.2, 0.42), bevel=0.04, grain=0)


@piece('cath_font', (1.28, 1.2, 1.28), 'the font: an eight-sided basin of marble on a stem and a stepped base, water in it, a silver ewer hung from its rim', kind='font', budget=3500, tags=('font',))
def font(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (STONE, (-0.5, 0.0, -0.5), (0.5, 1.1, 0.5)))
        return
    sides = 8
    lathe(f, STONE, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.62, 0.0), (0.62, 0.1), (0.5, 0.16), (0.5, 0.2), (0.2, 0.26), (0.16, 0.7), (0.22, 0.8), (0.4, 0.92), (0.62, 1.0), (0.64, 1.2), (0.54, 1.2), (0.0, 1.14)],
          count=sides if f.detail else 16)
    lathe(f, STONE, (0.0, 0.0, 0.0), [(0.0, 1.05), (0.54, 1.18)], count=sides if f.detail else 16)
    lathe(f, 'liquid_teal', (0.0, 1.14, 0.0), [(0.0, 0.0), (0.5, 0.0)], count=sides if f.detail else 16)
    if f.detail == 0:
        lathe(f, SILVER, (0.5, 1.0, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.06, 0.1), (0.04, 0.18), (0.0, 0.18)], count=10)


@piece('cath_bench_gallery', (3.66, 1.09, 0.62), 'a balcony bench for four: carved oak ends with her leaves, a high back, a seat with four blue cushions and a low screen of tracery behind the back', kind='seat', budget=4500,
       tags=('seat', 'reserved'))
def bench_gallery(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-1.8, 0.0, -0.3), (1.8, 0.45, 0.3)), ('oak_dark', (-1.8, 0.45, -0.3), (1.8, 1.05, -0.2)), ('velvet_blue', (-1.7, 0.45, -0.2), (1.7, 0.52, 0.3)))
        return
    body = 'oak_dark'
    for sx in (-1.0, 1.0):
        box(f, body, (sx * 1.78 - 0.04, 0.0, -0.3), (sx * 1.78 + 0.04, 1.05, 0.3), bevel=0.01, grain=1)
        if f.detail == 0:
            # a few millimetres out from the end's face, so the two do not share a plane
            ends = [(sx * 1.823, 0.2, -0.2), (sx * 1.823, 0.2, 0.2), (sx * 1.823, 0.9, 0.2), (sx * 1.823, 0.9, -0.2)]
            f.quad('relief_leaves', *(ends if sx < 0 else [ends[1], ends[0], ends[3], ends[2]]), uv=[(0.0, 1.0), (0.4, 1.0), (0.4, 0.0), (0.0, 0.0)])
    box(f, body, (-1.78, 0.4, -0.3), (1.78, 0.45, 0.3), grain=0)
    box(f, body, (-1.78, 0.45, -0.3), (1.78, 1.0, -0.24), grain=0)
    box(f, body, (-1.78, 0.2, 0.22), (1.78, 0.27, 0.3), grain=0)
    for k in range(4):
        x = -1.35 + k * 0.9
        box(f, 'velvet_blue', (x - 0.4, 0.45, -0.22), (x + 0.4, 0.53, 0.28), bevel=0.03, grain=0)
        if f.detail == 0:
            box(f, GILT, (x - 0.03, 0.53, -0.25), (x + 0.03, 0.54, 0.25))
    box(f, body, (-1.78, 0.98, -0.32), (1.78, 1.04, -0.2), bevel=0.012, grain=0)


@piece('cath_candelabrum', (1.83, 1.9, 0.44), 'a candelabrum of brass: a turned stem on three feet carrying seven candles on curved arms', kind='light', budget=3500, tags=('candles',))
def candelabrum(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BRASS, (-0.05, 0.0, -0.05), (0.05, 1.55, 0.05)), ('wax_pale', (-0.35, 1.55, -0.05), (0.35, 1.9, 0.05)))
        return
    sides = _fine(f, 12)
    lathe(f, BRASS, (0.0, 0.0, 0.0), [(0.0, 0.0), (0.22, 0.0), (0.2, 0.05), (0.08, 0.12), (0.05, 0.3), (0.07, 0.4), (0.035, 0.5), (0.04, 0.9), (0.06, 1.0), (0.03, 1.1), (0.035, 1.5), (0.05, 1.55), (0.0, 1.55)], count=sides)
    for k in range(7):
        reach = (k - 3) * 0.1
        tube(f, BRASS, [(0.0, 1.5, 0.0), (reach * 0.8, 1.58 + 0.02 * abs(k - 3), 0.0), (reach * 3.0, 1.6, 0.0)], 0.008, count=5)
        top = 1.6 if k != 3 else 1.55
        candle(f, reach * 3.0 if k != 3 else 0.0, top, 0.0, 0.25, 0.014)


@piece('cath_votive_stand', (0.9, 1.09, 0.4), 'a rack of iron holding a tray of sand with a dozen small candles lit for the dead, their wax run down', kind='light', budget=3000, tags=('candles', 'votive'))
def votive_stand(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.45, 0.0, -0.2), (0.45, 0.9, 0.2)), ('wax_pale', (-0.4, 0.9, -0.15), (0.4, 1.05, 0.15)))
        return
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            box(f, 'iron', (sx * 0.4 - 0.02, 0.0, sz * 0.15 - 0.02), (sx * 0.4 + 0.02, 0.88, sz * 0.15 + 0.02), grain=1)
    box(f, 'iron', (-0.45, 0.86, -0.2), (0.45, 0.9, 0.2), grain=0)
    box(f, 'iron', (-0.45, 0.9, -0.2), (0.45, 0.96, -0.17), grain=0)
    box(f, 'iron', (-0.45, 0.9, 0.17), (0.45, 0.96, 0.2), grain=0)
    box(f, 'iron', (-0.45, 0.9, -0.2), (-0.42, 0.96, 0.2), grain=0)
    box(f, 'iron', (0.42, 0.9, -0.2), (0.45, 0.96, 0.2), grain=0)
    box(f, 'cellar_chalk_mark', (-0.42, 0.9, -0.17), (0.42, 0.93, 0.17), grain=0)
    for k in range(12):
        x = -0.36 + (k % 6) * 0.145
        z = -0.07 + (k // 6) * 0.14
        h = 0.07 + 0.015 * ((k * 5) % 4)
        candle(f, x, 0.93, z, h, 0.014, lit=k % 3 != 2)
    if f.detail == 0:
        box(f, 'cellar_wax_drip', (-0.4, 0.93, 0.15), (0.4, 0.95, 0.17), grain=0)


@piece('cath_chandelier', (2.57, 10.66, 2.56), 'the great chandelier: an iron wheel 2.4 m across and a smaller ring inside it carrying thirty-six candles, hung from the vault on a chain of 10.1 m', kind='light', budget=9000, rests='hanging', tags=('chandelier',))
def chandelier(f: Frame) -> None:
    drop = 10.5
    if f.detail >= 2:
        massing(f, ('iron', (-1.25, -drop - 0.15, -1.25), (1.25, -drop + 0.05, 1.25)), ('iron', (-0.03, -drop, -0.03), (0.03, 0.0, 0.03)))
        return
    chain(f, (0.0, 0.0, 0.0), (0.0, -drop + 0.4, 0.0), link=0.07)
    ring(f, 'iron', (0.0, -drop, 0.0), 1.25, 0.03, count=_fine(f, 36), sides=6)
    ring(f, 'iron', (0.0, -drop + 0.2, 0.0), 0.7, 0.025, count=_fine(f, 24), sides=6)
    for k in range(4):
        a = k * math.pi / 2.0
        tube(f, 'iron', [(0.0, -drop + 0.4, 0.0), (0.5 * math.cos(a), -drop + 0.28, 0.5 * math.sin(a)), (1.25 * math.cos(a), -drop, 1.25 * math.sin(a))], 0.018, count=5)
    revolve(f, GILT, (0.0, -drop + 0.35, 0.0), [(0.0, 0.0), (0.12, 0.02), (0.1, 0.08), (0.0, 0.1)], 8)
    revolve(f, GILT, (0.0, -drop - 0.15, 0.0), [(0.0, 0.0), (0.08, 0.0), (0.0, 0.2)], 8)
    for r, n, y in ((1.25, 24, -drop), (0.7, 12, -drop + 0.2)):
        for k in range(n):
            a = 2.0 * math.pi * k / n
            x, z = r * math.cos(a), r * math.sin(a)
            revolve(f, BRASS, (x, y + 0.03, z), [(0.0, 0.0), (0.035, 0.0), (0.035, 0.03), (0.015, 0.045), (0.0, 0.045)], 6)
            candle(f, x, y + 0.075, z, 0.16, 0.014)


@piece('cath_banner', (1.56, 3.05, 0.09), 'a hanging of blue wool 1.2 m by 2.9 m with her crescent and star and a bough of silver leaves, from a pole with gilt ends and a pair of cords', kind='banner', budget=900,
       rests='hanging', tags=('banner',))
def banner(f: Frame) -> None:
    w, h = 1.2, 2.9
    f.quad('banner_moon', (-w / 2, -h - 0.15, 0.0), (w / 2, -h - 0.15, 0.0), (w / 2, -0.15, 0.0), (-w / 2, -0.15, 0.0), uv=[(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
    if f.detail >= 2:
        return
    box(f, 'oak_dark', (-0.72, -0.2, -0.04), (0.72, -0.12, 0.04), grain=0)
    if f.detail >= 1:
        return
    for sx in (-1.0, 1.0):
        revolve(f, GILT, (sx * 0.72, -0.16, 0.0), [(0.0, 0.0), (0.04, 0.0), (0.045, 0.03), (0.0, 0.06)], 6, axis=(sx, 0.0, 0.0))
        tube(f, 'rope_silk', [(sx * 0.6, -0.16, 0.0), (sx * 0.3, -0.04, 0.0), (0.0, 0.0, 0.0)], 0.006, count=4)


@piece('cath_sanctuary_lamp', (0.22, 17.75, 0.22), 'the sanctuary lamp: a red glass vessel in a brass cage on a long chain from the vault, its small flame always lit', kind='light', budget=1400, rests='hanging', tags=('lamp',))
def sanctuary_lamp(f: Frame) -> None:
    drop = 17.5
    if f.detail >= 2:
        massing(f, ('lamp_glass', (-0.1, -drop - 0.25, -0.1), (0.1, -drop, 0.1)), (BRASS, (-0.01, -drop, -0.01), (0.01, 0.0, 0.01)))
        return
    tube(f, 'iron', [(0.0, -(drop - 0.25) * k / 9.0, 0.0) for k in range(10)], 0.008, count=5, ends=False)
    lathe(f, 'lamp_glass', (0.0, -drop - 0.25, 0.0), [(0.0, 0.0), (0.07, 0.02), (0.11, 0.1), (0.1, 0.22), (0.07, 0.26), (0.0, 0.26)], count=_fine(f, 14))
    lathe(f, BRASS, (0.0, -drop + 0.0, 0.0), [(0.0, 0.0), (0.09, 0.0), (0.04, -0.03), (0.0, -0.05)], count=_fine(f, 12))
    if f.detail == 0:
        ellipsoid(f, 'flame', (0.0, -drop - 0.12, 0.0), (0.012, 0.03, 0.012), count=6, rows=5)


@piece('cath_bell', (1.4, 1.43, 1.14), 'a bronze bell 1.2 m across hung from an oak yoke, its clapper iron', kind='bell', budget=2000, rests='hanging', tags=('bell',))
def bell(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, (BRASS, (-0.55, -1.3, -0.55), (0.55, -0.3, 0.55)), ('oak_dark', (-0.7, -0.3, -0.08), (0.7, 0.0, 0.08)))
        return
    lathe(f, BRASS, (0.0, -1.3, 0.0), [(0.58, 0.0), (0.54, 0.05), (0.56, 0.1), (0.5, 0.3), (0.4, 0.6), (0.28, 0.85), (0.18, 0.98), (0.0, 1.0)], count=_fine(f, 18))
    lathe(f, BRASS, (0.0, -1.3, 0.0), [(0.0, 0.0), (0.58, 0.0)], count=_fine(f, 18), inside=True)
    box(f, 'oak_dark', (-0.7, -0.32, -0.09), (0.7, 0.0, 0.09), bevel=0.015, grain=0)
    tube(f, 'iron', [(0.0, -0.9, 0.0), (0.0, -1.35, 0.0)], 0.03, count=6)
    ellipsoid(f, 'iron', (0.0, -1.36, 0.0), (0.07, 0.07, 0.07), count=8, rows=6)
