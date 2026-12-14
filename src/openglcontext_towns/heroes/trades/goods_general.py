"""General goods: barrels and kegs, crates, sacks, baskets, a bucket, rope, a chest, a salt crock, faggots, a lantern and a water jug."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, face, massing, nail
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.trades.containers import slatted_crate, wicker_basket
from openglcontext_towns.heroes.trades.draper_cloth import sub_frame
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.shapes import (
    blob,
    lathe,
    lumpiness,
    parametric,
    ring,
    smooth_path,
    tube,
)
from openglcontext_towns.rng import Stream

__all__ = ['PIECES', 'arched_lid']

PIECES: tuple[str, ...] = ()


@good('barrel_small', 'general', (0.42, 0.52, 0.42), 'a small barrel standing on its end, oak staves with four iron hoops', weight=1.5, circular=True, triangles=1400)
def barrel_small(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.2, 0.0, -0.2), (0.2, 0.52, 0.2)))
        return
    cask(f, (0.0, 0.26, 0.0), 0.52, 0.205, 0.165, staves=12, hoops=(0.04, 0.12), hoop_width=0.026, rows=6)


@good('keg_lying', 'general', (0.42, 0.373, 0.35), 'a keg lying on its side on two wooden chocks, bung up', weight=1.0, aligned=True, triangles=1400)
def keg_lying(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.21, 0.04, -0.18), (0.21, 0.36, 0.18)), ('oak_dark', (-0.15, 0.0, -0.1), (0.15, 0.04, 0.1)))
        return
    for x in (-0.14, 0.14):
        box(f, 'oak_dark', (x - 0.025, 0.0, -0.1), (x + 0.025, 0.05, 0.1), bevel=0.004, grain=2)
    cask(f, (0.0, 0.2, 0.0), 0.42, 0.165, 0.135, axis=(1.0, 0.0, 0.0), staves=10, hoops=(0.04, 0.11), hoop_width=0.024, rows=5)
    if f.detail == 0:
        lathe(f, 'oak_dark', (0.0, 0.355, 0.0), [(0.03, -0.01), (0.03, 0.0), (0.024, 0.006), (0.0, 0.006)], 8)


@good('crate', 'general', (0.5, 0.3, 0.4), 'a slatted crate of weathered boards with corner posts', weight=1.5, aligned=True, stack=3, triangles=1400)
def crate(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.25, 0.0, -0.2), (0.25, 0.3, 0.2)))
        return
    slatted_crate(f, (0.0, 0.0, 0.0), (0.5, 0.3, 0.4), slats=3)


@good('crates_stacked', 'general', (0.56, 0.66, 0.44), 'three crates stacked, each turned a little on the one below', weight=0.8, aligned=True, triangles=2200)
def crates_stacked(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.27, 0.0, -0.21), (0.27, 0.62, 0.21)))
        return
    for k, (size, yaw, x) in enumerate((((0.54, 0.22, 0.4), 0.0, 0.0), ((0.5, 0.2, 0.38), 0.12, 0.02), ((0.46, 0.2, 0.34), -0.09, -0.02))):
        g = sub_frame(f, (x, 0.22 * k + (0.02 if k == 2 else 0.0), 0.0), yaw)
        slatted_crate(g, (0.0, 0.0, 0.0), size, slats=2, top=k < 2)


def _bag(f: Frame, material: str, half_width: float, half_depth: float, height: float, radius: Callable[[float], float], stream: Stream, *,
         lump: float = 0.05) -> None:
    """A cloth bag standing on y = 0: an elliptical section ``half_width`` by ``half_depth`` scaled by ``radius(v)`` (``v`` 0 at the base, 1 at the top), with a flat base."""
    columns = 14 if f.detail == 0 else 8
    rows = 12 if f.detail == 0 else 6
    bump = lumpiness(stream, lump)

    def shape(u: float, v: float) -> np.ndarray:
        r = radius(v) * bump(u, v)
        a = 2 * math.pi * u
        return np.array([half_width * r * math.cos(a), height * v, half_depth * r * math.sin(a)])

    parametric(f, material, shape, columns, rows, centre=np.array([0.0, height * 0.4, 0.0]))
    face(f, material, [shape(k / columns, 0.0) for k in range(columns)], np.array([0.0, -1.0, 0.0]))


@good('sack_grain', 'general', (0.38, 0.52, 0.29), 'a woollen sack of grain standing open, its mouth rolled over a heap of wheat', weight=1.5, circular=True, triangles=900)
def sack_grain(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('cloth_fine_undyed_wool', (-0.17, 0.0, -0.12), (0.17, 0.5, 0.12)))
        return
    a, b, height = 0.18, 0.13, 0.46

    def radius(v: float) -> float:
        base = 0.72 + 0.28 * math.sin(min(v / 0.12, 1.0) * math.pi / 2)
        return base * (1.0 - 0.1 * v ** 2.5) + 0.07 * math.sin(math.pi * v)

    _bag(f, 'cloth_fine_undyed_wool', a, b, height, radius, Stream('sack_grain'))
    mouth = [np.array([a * 0.9 * math.cos(t), height, b * 0.9 * math.sin(t)]) for t in np.linspace(0.0, 2 * math.pi * 17 / 18, 18 if f.detail == 0 else 9)]
    tube(f, 'cloth_fine_undyed_wool', mouth, 0.03, 6 if f.detail == 0 else 4, closed=True)
    blob(f, 'hay', (0.0, height + 0.012, 0.0), (a * 0.8, 0.05, b * 0.8), columns=12 if f.detail == 0 else 7, rows=5 if f.detail == 0 else 3, flat=0.35, base=height - 0.01,
         stream=Stream('sack_grain_heap'), lump=0.08)


@good('sack_tied', 'general', (0.4, 0.52, 0.26), 'a woollen sack tied at the neck with a cord, the top frilled above the knot', weight=1.5, circular=True, triangles=900)
def sack_tied(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('cloth_fine_undyed_wool', (-0.17, 0.0, -0.11), (0.17, 0.5, 0.11)))
        return
    a, b, height = 0.18, 0.12, 0.52

    def radius(v: float) -> float:
        if v < 0.76:
            return (0.7 + 0.3 * math.sin(min(v / 0.12, 1.0) * math.pi / 2)) * math.cos(math.pi / 2 * (v / 0.76) ** 2.2) ** 0.8 + 0.12
        if v < 0.88:
            return 0.12 - 0.02 * (v - 0.76) / 0.12
        return 0.1 + 0.34 * ((v - 0.88) / 0.12) ** 1.3

    _bag(f, 'cloth_fine_undyed_wool', a, b, height, radius, Stream('sack_tied'))
    if f.detail < 2:
        knot = [np.array([a * 0.1 * math.cos(t) * 1.15, height * 0.88, b * 0.1 * math.sin(t) * 1.15]) for t in np.linspace(0.0, 2 * math.pi * 7 / 8, 8)]
        tube(f, 'hemp', knot, 0.0045, 4, closed=True)


@good('basket_empty', 'general', (0.4, 0.434, 0.4), 'an empty wicker basket with a bow handle', weight=1.2, circular=True, triangles=1300)
def basket_empty(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('wicker', (-0.19, 0.0, -0.19), (0.19, 0.24, 0.19)), ('wicker', (-0.19, 0.24, -0.015), (0.19, 0.43, 0.015)))
        return
    wicker_basket(f, (0.0, 0.0, 0.0), 0.19, 0.14, 0.24, handle=True)


@good('bucket_stave', 'general', (0.34, 0.36, 0.3), 'an oak stave bucket with iron hoops and a rope handle', weight=1.2, circular=True, triangles=1000)
def bucket_stave(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.15, 0.0, -0.15), (0.15, 0.28, 0.15)))
        return
    cask(f, (0.0, 0.14, 0.0), 0.28, 0.155, 0.135, staves=10, hoops=(0.03, 0.09), hoop_width=0.02, open_top=True, rows=3)
    bail = [np.array([0.15 * math.cos(a), 0.28 + 0.085 * math.sin(a), 0.0]) for a in np.linspace(math.pi, 0.0, 9 if f.detail == 0 else 5)]
    tube(f, 'hemp', bail, 0.0065, 5 if f.detail == 0 else 3)


@good('rope_hemp_coil', 'general', (0.38, 0.036, 0.35), 'a coil of hemp rope lying flat with the loose end laid out', weight=1.0, circular=True, triangles=850)
def rope_hemp_coil(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('burlap', (-0.18, 0.0, -0.18), (0.18, 0.035, 0.18)))
        return
    turns = 3.5
    per = 16 if f.detail == 0 else 8
    steps = int(turns * per)
    path = []
    for k in range(steps + 1):
        t = k / steps
        a = 2 * math.pi * turns * t
        r = 0.172 - 0.118 * t
        path.append(np.array([r * math.cos(a), 0.0175 + 0.002 * t, r * math.sin(a)]))
    tube(f, 'burlap', path, 0.0172, 7 if f.detail == 0 else 4)
    if f.detail == 0:
        tube(f, 'burlap', [path[0], path[0] + np.array([0.018, 0.0, 0.022]), path[0] + np.array([0.018, 0.0, 0.06])], 0.0172, 7)


def arched_lid(f: Frame, material: str, x0: float, x1: float, z_centre: float, half_depth: float, base: float, rise: float, *, columns: int = 10,
               bands: tuple[float, ...] = (), band_width: float = 0.04, band_material: str = 'iron_forged') -> None:
    """The domed lid of a chest from ``x0`` to ``x1``: a half ellipse over the depth ``z_centre`` +- ``half_depth``, ``rise`` high above ``base``, closed at both ends.

    ``bands`` are the x positions of iron straps laid over the arch, each ``band_width`` wide.
    """

    def lid(u: float, v: float, lift: float = 1.0) -> np.ndarray:
        a = math.pi * u
        return np.array([x0 + (x1 - x0) * v, base + rise * lift * math.sin(a), z_centre + half_depth * lift * math.cos(a)])

    def outward(c: np.ndarray, _n: np.ndarray) -> np.ndarray:
        return np.array([0.0, c[1] - base, c[2] - z_centre])

    parametric(f, material, lid, columns, 1, want=outward, closed=False)
    for v, direction in ((0.0, -1.0), (1.0, 1.0)):
        face(f, material, [lid(k / columns, v) for k in range(columns + 1)], np.array([direction, 0.0, 0.0]))
    for x in bands:
        v0, v1 = (x - band_width / 2 - x0) / (x1 - x0), (x + band_width / 2 - x0) / (x1 - x0)

        def band(u: float, v: float, a: float = v0, b: float = v1) -> np.ndarray:
            return lid(u, a + (b - a) * v, 1.04)

        parametric(f, band_material, band, columns, 1, want=outward, closed=False)


@good('chest_small', 'general', (0.52, 0.34, 0.32), 'a small oak chest with a domed lid, two iron bands and a lock plate', weight=0.8, aligned=True, triangles=1000)
def chest_small(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.26, 0.0, -0.16), (0.26, 0.34, 0.16)))
        return
    box(f, 'oak_dark', (-0.26, 0.0, -0.16), (0.26, 0.2, 0.16), bevel=0.006, grain=0)
    arched_lid(f, 'oak_mid', -0.26, 0.26, 0.0, 0.16, 0.2, 0.14, columns=10 if f.detail == 0 else 5, bands=(-0.15, 0.15))
    for x in (-0.15, 0.15):
        box(f, 'iron_forged', (x - 0.02, 0.0, 0.158), (x + 0.02, 0.2, 0.166), bevel=0.0015, grain=1)
        if f.detail == 0:
            nail(f, (x, 0.05, 0.167), size=0.012)
            nail(f, (x, 0.15, 0.167), size=0.012)
    box(f, 'iron_forged', (-0.03, 0.13, 0.158), (0.03, 0.27, 0.168), bevel=0.002, grain=1)


@good('salt_crock', 'general', (0.31, 0.3, 0.24), 'a stone crock of salt with two ear handles and a wooden lid', weight=1.0, circular=True, triangles=800)
def salt_crock(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('stone_warm', (-0.11, 0.0, -0.11), (0.11, 0.26, 0.11)), ('oak_mid', (-0.1, 0.26, -0.1), (0.1, 0.3, 0.1)))
        return
    columns = 14 if f.detail == 0 else 8
    profile = [(0.0, 0.0), (0.085, 0.0), (0.108, 0.04), (0.118, 0.13), (0.108, 0.22), (0.096, 0.255), (0.1, 0.262), (0.09, 0.266), (0.0, 0.266)]
    lathe(f, 'stone_warm', (0.0, 0.0, 0.0), profile, columns, crease=55.0)
    lathe(f, 'oak_mid', (0.0, 0.0, 0.0), [(0.0, 0.262), (0.094, 0.262), (0.094, 0.288), (0.07, 0.3), (0.0, 0.3)], columns, crease=55.0)
    if f.detail == 0:
        for sx in (-1, 1):
            ear = [np.array([sx * (0.113 + 0.032 * math.cos(a)), 0.17 + 0.032 * math.sin(a), 0.0]) for a in np.linspace(-math.pi / 2, math.pi / 2, 7)]
            tube(f, 'stone_warm', ear, 0.009, 5)


@good('faggot_bundle', 'general', (0.7, 0.17, 0.21), 'a bundle of kindling sticks bound with two willow withies', weight=1.0, aligned=True, triangles=900)
def faggot_bundle(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-0.35, 0.0, -0.09), (0.35, 0.17, 0.09)))
        return
    stream = Stream('faggot_bundle')
    count = 17 if f.detail == 0 else 8
    for k in range(count):
        a = k * 2.399
        r = 0.066 * math.sqrt((k + 0.5) / count)
        y0, z = 0.08 + r * math.sin(a) * 0.9, r * math.cos(a) * 1.1
        length = 0.3 + 0.04 * stream.uniform(0.0, 1.0)
        shift = stream.uniform(-0.03, 0.03)
        tube(f, 'oak_weathered' if k % 3 else 'oak_dark', [np.array([-length + shift, y0, z]), np.array([shift, y0 + 0.004 * math.sin(k), z]), np.array([length + shift, y0, z])],
             0.0125 if f.detail == 0 else 0.016, 5 if f.detail == 0 else 3)
    if f.detail == 0:
        for x in (-0.2, 0.2):
            around = [np.array([x, 0.08 + 0.081 * math.sin(a) * 0.9, 0.088 * math.cos(a) * 1.1]) for a in np.linspace(0.0, 2 * math.pi * 11 / 12, 12)]
            tube(f, 'hay', around, 0.006, 4, closed=True)


@good('lantern', 'general', (0.15, 0.306, 0.15), 'an iron lantern with horn panes, a candle inside and a ring to carry it', weight=0.8, circular=True, triangles=800)
def lantern(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.06, 0.0, -0.06), (0.06, 0.26, 0.06)))
        return
    h = 0.2
    box(f, 'iron', (-0.06, 0.0, -0.06), (0.06, 0.02, 0.06), bevel=0.003, grain=0)
    for sx in (-1, 1):
        for sz in (-1, 1):
            bar(f, 'iron', (sx * 0.05, 0.02, sz * 0.05), (sx * 0.05, 0.02 + h, sz * 0.05), 0.008, 0.008)
    for y in (0.02 + h - 0.005, 0.12):
        box(f, 'iron', (-0.055, y, -0.055), (0.055, y + 0.008, 0.055), grain=0, faces='yY' if y > 0.1 else 'xXyYzZ')
    if f.detail == 0:
        # the four horn panes
        for z in (-0.0508, 0.0508):
            f.quad('parchment', (-0.044, 0.03, z), (0.044, 0.03, z), (0.044, 0.205, z), (-0.044, 0.205, z))
        for x in (-0.0508, 0.0508):
            f.quad('parchment', (x, 0.03, -0.044), (x, 0.03, 0.044), (x, 0.205, 0.044), (x, 0.205, -0.044))
        lathe(f, 'candle', (0.0, 0.02, 0.0), [(0.0, 0.0), (0.014, 0.0), (0.012, 0.1), (0.0, 0.1)], 8)
        lathe(f, 'flame', (0.0, 0.12, 0.0), [(0.0, 0.0), (0.006, 0.01), (0.0, 0.03)], 6)
    lathe(f, 'iron', (0.0, 0.21, 0.0), [(0.0, 0.0), (0.075, 0.0), (0.06, 0.03), (0.02, 0.045), (0.0, 0.05)], 8 if f.detail == 0 else 5, crease=50.0)
    ring(f, 'iron', (0.0, 0.282, 0.0), 0.022, 0.0035, axis='z', sides=4, segments=10 if f.detail == 0 else 6)


@good('water_jug', 'general', (0.24, 0.3, 0.2), 'a stoneware water jug with a pinched lip and a strap handle', weight=1.0, circular=True, triangles=700)
def water_jug(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('glaze_green', (-0.1, 0.0, -0.1), (0.1, 0.3, 0.1)))
        return
    columns = 14 if f.detail == 0 else 8
    profile = [(0.0, 0.0), (0.06, 0.0), (0.09, 0.03), (0.1, 0.12), (0.08, 0.21), (0.05, 0.25), (0.052, 0.285), (0.065, 0.3), (0.058, 0.3), (0.04, 0.286), (0.0, 0.25)]
    lathe(f, 'glaze_green', (0.0, 0.0, 0.0), profile, columns, crease=55.0)
    handle = smooth_path([np.array([-0.052, 0.27, 0.0]), np.array([-0.12, 0.26, 0.0]), np.array([-0.125, 0.17, 0.0]), np.array([-0.098, 0.09, 0.0])], 3 if f.detail == 0 else 1)
    tube(f, 'glaze_green', handle, 0.0085, 5 if f.detail == 0 else 3, squash=1.4)
