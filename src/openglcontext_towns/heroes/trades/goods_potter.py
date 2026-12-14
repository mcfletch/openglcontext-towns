"""Potter goods: jars, jugs, pitchers, pots, bowls, dishes, mugs, bottles, chamber pots, flower pots, cups and money pigs in the glazes of the trade.

Each shape is one builder that takes the clay and the glaze, and is registered once for every colour it is made in
(``jug_green``, ``jug_brown``): the same wheel, a different dip.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import box
from openglcontext_towns.heroes.trades.goods import good
from openglcontext_towns.heroes.trades.potter_parts import (
    GLAZES,
    curve,
    ear_handle,
    level_columns,
    rings_on,
    spout,
    strap_handle,
    thrown,
)
from openglcontext_towns.heroes.trades.shapes import blob, lathe, tube

__all__ = ['PIECES', 'SHAPES']

PIECES: tuple[str, ...] = ()

#: What each colour is called in a good's description.
COLOUR_WORDS = {
    'terracotta': 'unglazed terracotta', 'green': 'green lead glaze', 'amber': 'amber lead glaze', 'white': 'white tin glaze',
    'blue': 'cobalt blue glaze', 'brown': 'dark brown glaze', 'yellow': 'yellow lead glaze',
}


def _coats(colour: str) -> tuple[str, str]:
    """The bare clay and the material over it for ``colour``: the same material twice for terracotta."""
    return 'terracotta', GLAZES[colour]


def _steps(f: Frame, fine: int = 2) -> int:
    return fine if f.detail == 0 else 1


def _rings(f: Frame, outline: list[tuple[float, float]], count: int, amplitude: float = 0.007, *, start: float = 0.1, end: float = 0.9) -> list[tuple[float, float]]:
    return rings_on(outline, count, amplitude, start=start, end=end) if f.detail == 0 else outline


def _thin(f: Frame, outline: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """``outline`` with every other point dropped at detail 1 and reduced to at most four points at detail 2; the ends stay."""
    if f.detail == 0 or len(outline) <= 4:
        return outline
    if f.detail == 1:
        return [*outline[:-1:2], outline[-1]] if len(outline) > 4 else outline
    keep = sorted({0, len(outline) // 3, 2 * len(outline) // 3, len(outline) - 1})
    return [outline[k] for k in keep]


def _vessel(f: Frame, outline: list[tuple[float, float]], clay: str, glaze: str, *, columns: int, glazed_from: float = 0.0, wall: float = 0.005,
            depth: float | None = None, flat_rim: bool = False, at: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    """:func:`~openglcontext_towns.heroes.trades.potter_parts.thrown` with the outline thinned for the detail; the coarsest level is a closed solid."""
    cols = level_columns(f, columns)
    if f.detail >= 2:
        solid = _thin(f, outline)
        lathe(f, glaze if glazed_from < outline[-1][1] * 0.5 else clay, at, [*solid, (0.0, solid[-1][1])], cols)
        return
    thrown(f, at, _thin(f, outline), clay, glaze, glazed_from=glazed_from, wall=wall, depth=depth, columns=cols, flat_rim=flat_rim)


# --- jars and jugs --------------------------------------------------------------------------------------------


def jar_small(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.047, 0.0), (0.07, 0.025), (0.086, 0.085), (0.075, 0.14), (0.05, 0.178)], _steps(f))
    outline = _rings(f, outline, 2) + [(0.052, 0.186), (0.06, 0.194), (0.059, 0.205)]
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=0.045, depth=0.04)


def jar_large(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.1, 0.0), (0.15, 0.06), (0.172, 0.2), (0.15, 0.33), (0.1, 0.405)], _steps(f))
    outline = _rings(f, outline, 2, 0.006, start=0.2, end=0.8) + [(0.1, 0.42), (0.118, 0.435), (0.116, 0.455)]
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=0.14, wall=0.01, depth=0.05)
    if f.detail < 2:
        for yaw in (math.pi / 2, -math.pi / 2):
            ear_handle(f, glaze, (0.0, 0.0, 0.0), yaw, [(0.138, 0.34), (0.19, 0.345), (0.19, 0.295), (0.154, 0.28)], 0.013)


def amphora(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.03, 0.0), (0.07, 0.06), (0.1, 0.18), (0.085, 0.29), (0.044, 0.35)], _steps(f))
    outline = _rings(f, outline, 2, 0.005, start=0.2, end=0.8) + [(0.04, 0.37), (0.046, 0.385), (0.056, 0.4), (0.055, 0.41)]
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=0.1, depth=0.04)
    if f.detail < 2:
        for yaw in (0.0, math.pi):
            strap_handle(f, glaze, (0.0, 0.0, 0.0), yaw, [(0.044, 0.385), (0.1, 0.385), (0.115, 0.33), (0.092, 0.27)], 0.026, 0.01)


def jug(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.045, 0.0), (0.075, 0.03), (0.088, 0.085), (0.07, 0.14), (0.042, 0.18)], _steps(f))
    outline = _rings(f, outline, 2) + [(0.038, 0.19), (0.046, 0.2), (0.052, 0.215)]
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=0.04, depth=0.03)
    if f.detail < 2:
        strap_handle(f, glaze, (0.0, 0.0, 0.0), 0.0, [(0.045, 0.207), (0.105, 0.215), (0.12, 0.16), (0.09, 0.09)], 0.022, 0.008)


def pitcher(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.048, 0.0), (0.066, 0.04), (0.07, 0.12), (0.058, 0.21), (0.044, 0.25)], _steps(f))
    outline = _rings(f, outline, 2) + [(0.046, 0.262), (0.056, 0.282), (0.066, 0.296)]
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=0.03, depth=0.04)
    if f.detail < 2:
        spout(f, glaze, (0.0, 0.0, 0.0), math.pi, 0.296, 0.066, 0.032, 0.006, 0.05)
        strap_handle(f, glaze, (0.0, 0.0, 0.0), 0.0, [(0.055, 0.285), (0.108, 0.27), (0.112, 0.2), (0.07, 0.09)], 0.024, 0.009)


# --- pots -------------------------------------------------------------------------------------------------------


def cooking_pot(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.06, 0.0), (0.1, 0.03), (0.108, 0.08), (0.092, 0.12), (0.082, 0.135)], _steps(f))
    outline = _rings(f, outline, 1) + [(0.088, 0.14), (0.093, 0.15)]
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=0.05, depth=0.02)
    if f.detail >= 2:
        lathe(f, glaze, (0.0, 0.15, 0.0), [(0.093, 0.0), (0.04, 0.025), (0.0, 0.05)], 5)
        return
    lid = [(0.095, 0.0), (0.093, 0.007), (0.07, 0.018), (0.032, 0.027), (0.016, 0.03), (0.017, 0.043), (0.027, 0.048), (0.0, 0.05)]
    lathe(f, glaze, (0.0, 0.148, 0.0), lid if f.detail == 0 else [lid[0], lid[2], lid[4], lid[5], lid[7]], level_columns(f, 12))
    for yaw in (0.0, math.pi):
        ear_handle(f, glaze, (0.0, 0.0, 0.0), yaw, [(0.101, 0.115), (0.133, 0.125), (0.133, 0.09), (0.106, 0.075)], 0.0075)


def pipkin(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    lift, shift = 0.032, -0.03
    outline = curve([(0.04, 0.0), (0.062, 0.022), (0.07, 0.05), (0.06, 0.076), (0.054, 0.086)], _steps(f))
    outline = [(r, y + lift) for r, y in outline] + [(0.057, lift + 0.092), (0.06, lift + 0.098)]
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=lift + 0.01, depth=0.03, at=(shift, 0.0, 0.0))
    if f.detail >= 2:
        return
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.5
        lathe(f, clay, (shift + 0.046 * math.cos(a), 0.0, 0.046 * math.sin(a)), [(0.011, 0.0), (0.0125, 0.012), (0.0095, 0.034), (0.0, 0.04)], 6)
    handle = [np.array([shift + 0.062, lift + 0.07, 0.0]), np.array([shift + 0.1, lift + 0.082, 0.0]), np.array([shift + 0.148, lift + 0.098, 0.0])]
    tube(f, glaze, handle, [0.014, 0.0125, 0.01], 6 if f.detail == 0 else 4)


def _bowl_outline(radius: float, height: float, foot: float) -> list[tuple[float, float]]:
    return [(foot, 0.0), (foot * 1.12, height * 0.05), *curve([(radius * 0.55, height * 0.3), (radius * 0.82, height * 0.62), (radius, height)], 2)[0:]]


def bowl(f: Frame, colour: str, radius: float, height: float, foot: float) -> None:
    clay, glaze = _coats(colour)
    outline = _bowl_outline(radius, height, foot)
    _vessel(f, outline, clay, glaze, columns=16 if radius > 0.09 else 14, glazed_from=height * 0.14, wall=0.004 + radius * 0.02)


def dish(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = [(0.058, 0.0), (0.064, 0.004), (0.095, 0.012), (0.128, 0.024), (0.142, 0.034)]
    _vessel(f, outline, clay, glaze, columns=18, glazed_from=0.006, wall=0.005, flat_rim=True)


def mug(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.043, 0.0), (0.048, 0.015), (0.047, 0.07), (0.043, 0.112)], _steps(f))
    outline = _rings(f, outline, 1, 0.008, start=0.2, end=0.9)
    _vessel(f, outline, clay, glaze, columns=12, glazed_from=0.02, wall=0.004, at=(-0.02, 0.0, 0.0))
    if f.detail < 2:
        strap_handle(f, glaze, (-0.02, 0.0, 0.0), 0.0, [(0.046, 0.1), (0.08, 0.1), (0.086, 0.06), (0.048, 0.025)], 0.014, 0.008)


def bottle(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.034, 0.0), (0.046, 0.018), (0.048, 0.1), (0.04, 0.155), (0.022, 0.2)], _steps(f))
    outline = outline + [(0.0185, 0.212), (0.0185, 0.232), (0.0235, 0.238), (0.022, 0.246)]
    _vessel(f, outline, clay, glaze, columns=14, glazed_from=0.02, depth=0.02)


def chamber_pot(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = curve([(0.07, 0.0), (0.098, 0.03), (0.1, 0.07), (0.092, 0.098)], _steps(f))
    outline = outline + [(0.1, 0.106), (0.108, 0.11), (0.108, 0.116)]
    _vessel(f, outline, clay, glaze, columns=13, glazed_from=0.02, wall=0.006)
    if f.detail < 2:
        strap_handle(f, glaze, (0.0, 0.0, 0.0), 0.0, [(0.098, 0.1), (0.14, 0.098), (0.152, 0.062), (0.1, 0.034)], 0.024, 0.01)


def flower_pot(f: Frame, colour: str) -> None:
    outline = [(0.056, 0.0), (0.062, 0.003), (0.074, 0.11), (0.0795, 0.135), (0.0925, 0.137), (0.095, 0.15), (0.094, 0.17)]
    _vessel(f, outline, 'terracotta', 'terracotta', columns=16, wall=0.007)
    if f.detail < 2:
        lathe(f, 'soil', (0.0, 0.0, 0.0), [(0.086, 0.15), (0.0, 0.146)], level_columns(f, 16))


def cup(f: Frame, colour: str) -> None:
    clay, glaze = _coats(colour)
    outline = [(0.022, 0.0), (0.026, 0.004), *curve([(0.03, 0.012), (0.039, 0.04), (0.042, 0.066)], 2)]
    _vessel(f, outline, clay, glaze, columns=14, glazed_from=0.006, wall=0.0035)
    if f.detail < 2:
        ear_handle(f, glaze, (0.0, 0.0, 0.0), 0.0, [(0.04, 0.058), (0.066, 0.056), (0.066, 0.032), (0.036, 0.024)], 0.0055)


def pig(f: Frame, colour: str) -> None:
    m = GLAZES[colour]
    columns = level_columns(f, 12)
    rows = 6 if f.detail == 0 else 4 if f.detail == 1 else 3
    blob(f, m, (0.0, 0.078, 0.0), (0.088, 0.058, 0.052), columns=columns, rows=rows)
    blob(f, m, (0.096, 0.082, 0.0), (0.04, 0.038, 0.036), columns=columns, rows=rows)
    if f.detail >= 2:
        return
    blob(f, m, (0.134, 0.07, 0.0), (0.018, 0.02, 0.02), columns=8, rows=4)
    for sz in (-1, 1):
        blob(f, m, (0.092, 0.118, sz * 0.03), (0.014, 0.02, 0.008), columns=6, rows=3, turn=sz * 0.4)
        for sx in (-1, 1):
            lathe(f, m, (sx * 0.05, 0.0, sz * 0.03), [(0.016, 0.0), (0.014, 0.02), (0.012, 0.05), (0.0, 0.056)], 6 if f.detail == 0 else 4)
    if f.detail == 0:
        box(f, 'plain_dark', (-0.022, 0.129, -0.003), (0.018, 0.137, 0.003), grain=0)
        tube(f, m, [np.array([-0.082, 0.09, 0.0]), np.array([-0.1, 0.1, 0.006]), np.array([-0.104, 0.115, 0.0])], 0.005, 4)
        for sz in (-1, 1):
            blob(f, 'plain_dark', (0.118, 0.092, sz * 0.027), (0.004, 0.004, 0.004), columns=4, rows=3)


# --- registration ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    """A thrown shape and what is registered from it: the colours it is made in, its size, and how it sits on a shelf."""

    name: str
    build: Callable[[Frame, str], None]
    size: tuple[float, float, float]
    describe: str
    colours: tuple[str, ...]
    weight: float = 1.0
    triangles: int = 700
    stack: int = 1


def _sized(radius: float, height: float, foot: float) -> Callable[[Frame, str], None]:
    return lambda f, colour: bowl(f, colour, radius, height, foot)


#: Every shape the potter turns, by name.
SHAPES: dict[str, Shape] = {s.name: s for s in (
    Shape('jar_small', jar_small, (0.172, 0.208, 0.172), 'a small storage jar with a collared mouth and thrown rings', ('terracotta', 'green'), 2.0),
    Shape('jar_large', jar_large, (0.344, 0.46, 0.416), 'a large storage jar with two ear handles and a glaze from the shoulder up', ('terracotta', 'brown', 'green'), 1.0, 720),
    Shape('amphora', amphora, (0.256, 0.412, 0.2), 'a two-handled jar with a long neck and a small foot', ('terracotta', 'amber'), 1.0, 760),
    Shape('jug', jug, (0.219, 0.226, 0.175), 'a round-bellied jug with a flared lip and a strap handle', ('green', 'brown', 'white'), 2.0),
    Shape('pitcher', pitcher, (0.228, 0.31, 0.14), 'a tall pitcher with a pinched spout and a strap handle', ('blue', 'white', 'yellow'), 1.5),
    Shape('cooking_pot', cooking_pot, (0.288, 0.198, 0.216), 'a round cooking pot with two ear handles and a lid with a knob', ('terracotta', 'brown'), 1.5, 760),
    Shape('pipkin', pipkin, (0.221, 0.138, 0.14), 'a pipkin on three feet with a hollow handle, glazed inside', ('amber', 'terracotta'), 1.0),
    Shape('bowl_small', _sized(0.07, 0.055, 0.032), (0.14, 0.055, 0.14), 'a small bowl on a foot ring', ('terracotta', 'white', 'blue'), 2.0),
    Shape('bowl_medium', _sized(0.11, 0.075, 0.045), (0.22, 0.075, 0.22), 'a bowl on a foot ring', ('terracotta', 'white', 'yellow'), 2.0),
    Shape('bowl_large', _sized(0.17, 0.1, 0.07), (0.34, 0.1, 0.34), 'a large mixing bowl on a foot ring', ('terracotta', 'brown'), 1.0),
    Shape('dish', dish, (0.284, 0.034, 0.28), 'a shallow dish with a flat rim', ('white', 'yellow'), 2.0, 350, 3),
    Shape('mug', mug, (0.143, 0.114, 0.097), 'a tankard with thrown rings and a strap handle', ('brown', 'green'), 2.0),
    Shape('bottle', bottle, (0.096, 0.248, 0.094), 'a narrow-necked bottle with a lipped mouth', ('brown', 'white', 'green'), 1.5),
    Shape('chamber_pot', chamber_pot, (0.268, 0.119, 0.214), 'a wide chamber pot with a broad rim and a strap handle', ('white', 'amber'), 1.0),
    Shape('flower_pot', flower_pot, (0.19, 0.174, 0.19), 'a terracotta flower pot with a rolled rim, soil in it', ('terracotta',), 2.0),
    Shape('cup', cup, (0.117, 0.068, 0.082), 'a small drinking cup with a ring handle', ('white', 'blue'), 1.5),
    Shape('pig', pig, (0.261, 0.138, 0.104), 'a money box in the form of a pig with a slot along its back', ('terracotta', 'amber', 'green'), 1.0, 700),
)}


def _register() -> None:
    for shape in SHAPES.values():
        for colour in shape.colours:
            build = shape.build

            def make(f: Frame, build: Callable[[Frame, str], None] = build, colour: str = colour) -> None:
                build(f, colour)

            good('%s_%s' % (shape.name, colour), 'potter', shape.size, '%s, in %s' % (shape.describe, COLOUR_WORDS[colour]), weight=shape.weight,
                 circular=shape.name not in ('pig',), stack=shape.stack, triangles=shape.triangles)(make)


_register()
