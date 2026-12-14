"""The workshop's cages, jars and tanks, each holding one of the shopkeeper's creatures: on a table, or hanging from a beam on a chain."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, chain, nail, obox
from openglcontext_towns.heroes.furnishings_workshop_creatures import (
    bat,
    eyeball,
    jellyfish,
    snake_two_headed,
    spider,
    tentacles,
    toad,
)
from openglcontext_towns.heroes.furnishings_workshop_curios import spin_y
from openglcontext_towns.heroes.furnishings_workshop_shapes import lathe, ring, rough, tube, workshop
from openglcontext_towns.heroes.organics import place_organic

IRON = 'ws_iron_black'
BASE = 'ws_oak_stained'
#: How far a hanging cage's ring is above its model's lowest point: the chain carries it from a beam this far up.
HANG = 0.45


def box_cage(f: Frame, w: float, h: float, d: float, *, base: float = 0.03, pitch: float = 0.034, lid: bool = True) -> None:
    """A wire cage ``w`` by ``h`` by ``d`` on a wooden tray of ``base`` metres: square iron bars every ``pitch`` metres, a frame, a hinged door in the front and a handle ring."""
    hw, hd = w / 2, d / 2
    top = base + h
    if f.detail >= 2:
        rough(f, IRON, (w, h, d), lift=base)
        rough(f, BASE, (w + 0.02, base, d + 0.02))
        return
    box(f, BASE, (-hw - 0.01, 0.0, -hd - 0.01), (hw + 0.01, base, hd + 0.01), bevel=0.004, grain=0)
    step = pitch * (1.0 if f.detail == 0 else 2.0)
    thick = 0.0055 if f.detail == 0 else 0.009
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, IRON, (sx * hw - 0.008, base, sz * hd - 0.008), (sx * hw + 0.008, top, sz * hd + 0.008))
    for sz in (-1, 1):
        for k in range(1, int(w / step)):
            x = -hw + k * step
            box(f, IRON, (x - thick / 2, base, sz * hd - thick / 2), (x + thick / 2, top, sz * hd + thick / 2))
    for sx in (-1, 1):
        for k in range(1, int(d / step)):
            z = -hd + k * step
            box(f, IRON, (sx * hw - thick / 2, base, z - thick / 2), (sx * hw + thick / 2, top, z + thick / 2))
    for y in (base, top - 0.008):
        box(f, IRON, (-hw - 0.004, y, -hd - 0.004), (hw + 0.004, y + 0.008, -hd + 0.01))
        box(f, IRON, (-hw - 0.004, y, hd - 0.01), (hw + 0.004, y + 0.008, hd + 0.004))
        box(f, IRON, (-hw - 0.004, y, -hd), (-hw + 0.01, y + 0.008, hd))
        box(f, IRON, (hw - 0.01, y, -hd), (hw + 0.004, y + 0.008, hd))
    # the lid: crossed bars and a ring to carry it by
    for k in range(1, int(d / (step * 1.5))):
        z = -hd + k * step * 1.5
        box(f, IRON, (-hw, top, z - 0.003), (hw, top + 0.006, z + 0.003))
    if lid and f.detail == 0:
        ring(f, IRON, (0.0, top + 0.03, 0.0), 0.028, 0.0035, axis=(0.0, 0.0, 1.0), count=12, sides=3)
        # the door: a frame over the middle of the front with a hasp
        box(f, IRON, (-0.07, base + 0.02, hd + 0.004), (-0.063, top - 0.02, hd + 0.012))
        box(f, IRON, (0.063, base + 0.02, hd + 0.004), (0.07, top - 0.02, hd + 0.012))
        box(f, IRON, (-0.07, base + 0.02, hd + 0.004), (0.07, base + 0.027, hd + 0.012))
        box(f, IRON, (-0.07, top - 0.027, hd + 0.004), (0.07, top - 0.02, hd + 0.012))
        box(f, 'ws_brass_dark', (0.055, base + h * 0.5 - 0.012, hd + 0.012), (0.085, base + h * 0.5 + 0.012, hd + 0.02))
        nail(f, (0.07, base + h * 0.5, hd + 0.022), size=0.012)


def _dome_cage(f: Frame, radius: float, h: float, *, bars: int = 14, base: float = 0.035, hang: float = 0.0) -> None:
    """A round bird cage of ``h`` metres of bars bowing outward and gathering into a crown, on a turned wooden base; ``hang`` is the length of chain above it (0 for a standing one)."""
    top = base + h
    if f.detail >= 2:
        rough(f, IRON, (radius * 2, h, radius * 2), lift=base)
        rough(f, BASE, (radius * 2 + 0.02, base, radius * 2 + 0.02))
        return
    n = 14 if f.detail == 0 else 8
    lathe(f, BASE, (0.0, 0.0, 0.0), [(0.0, 0.0), (radius + 0.01, 0.0), (radius + 0.012, base * 0.6), (radius, base), (0.0, base)], count=n)
    count = bars if f.detail == 0 else max(6, bars // 2)
    crown = 0.035
    for k in range(count):
        a = 2 * math.pi * k / count
        c, s = math.cos(a), math.sin(a)
        path = [(radius * c, base, radius * s), (radius * 1.04 * c, base + h * 0.4, radius * 1.04 * s), (radius * 0.9 * c, base + h * 0.78, radius * 0.9 * s), (crown * c, top, crown * s)]
        for p, q in zip(path, path[1:], strict=False):
            bar(f, IRON, p, q, 0.0055 if f.detail == 0 else 0.009, 0.0055 if f.detail == 0 else 0.009)
    for y, r in ((base + h * 0.32, radius * 1.04), (base + h * 0.7, radius * 0.94)):
        ring(f, IRON, (0.0, y, 0.0), r, 0.0035, count=18 if f.detail == 0 else 10, sides=3)
    ring(f, IRON, (0.0, top, 0.0), crown + 0.004, 0.005, count=10, sides=4)
    ring(f, IRON, (0.0, top + 0.03, 0.0), 0.024, 0.0035, axis=(0.0, 0.0, 1.0), count=10, sides=3)
    if hang:
        chain(f, np.array([0.0, top + 0.055, 0.0]), np.array([0.0, top + 0.055 + hang, 0.0]), link=0.035)
        ring(f, IRON, (0.0, top + 0.055 + hang, 0.0), 0.022, 0.004, axis=(0.0, 0.0, 1.0), count=10, sides=3)


def _perch(f: Frame, radius: float, y: float) -> None:
    tube(f, 'oak_mid', [(-radius * 0.95, y, 0.0), (0.0, y, 0.0), (radius * 0.95, y, 0.0)], 0.008, count=5, ends=True)


# --- cages on tables -----------------------------------------------------------------------------


@workshop('ws_cage_rats', (0.38, 0.31, 0.31), 'an iron wire cage on an oak tray with two brown rats, one up on its hind legs sniffing, and a gnawed crust', kind='cage', budget=4800,
          tags=('cage', 'creature'))
def cage_rats(f: Frame) -> None:
    box_cage(f, 0.36, 0.22, 0.24)
    if f.detail >= 2:
        return
    place_organic(f, 'rat', (-0.055, 0.03, 0.025), length=0.19, yaw=1.2)
    place_organic(f, 'rat_up', (0.095, 0.03, -0.04), height=0.16, yaw=-0.4)
    if f.detail == 0:
        obox(f, 'ws_crust', (-0.12, 0.04, -0.07), spin_y(0.4), (0.025, 0.01, 0.018))


@workshop('ws_cage_raven', (0.36, 0.55, 0.36), 'a tall domed iron cage on a turned base holding a raven on a perch, its amber eye on the room', kind='cage', budget=4200, tags=('cage', 'creature'))
def cage_raven(f: Frame) -> None:
    _dome_cage(f, 0.17, 0.46)
    if f.detail >= 2:
        return
    _perch(f, 0.15, 0.2)
    place_organic(f, 'raven', (0.0, 0.205, 0.0), height=0.23, yaw=1.1)


@workshop('ws_cage_toads', (0.42, 0.25, 0.3), 'a low wire cage with a water dish, a stone and three warty toads with gold eyes', kind='cage', budget=4000, tags=('cage', 'creature'))
def cage_toads(f: Frame) -> None:
    box_cage(f, 0.4, 0.16, 0.26, pitch=0.04)
    if f.detail >= 2:
        return
    lathe(f, 'ws_oak_stained', (0.1, 0.03, -0.03), [(0.0, 0.0), (0.06, 0.0), (0.065, 0.02), (0.055, 0.02), (0.0, 0.005)], count=12 if f.detail == 0 else 7)
    lathe(f, 'puddle', (0.1, 0.044, -0.03), [(0.0, 0.0), (0.056, 0.0)], count=12 if f.detail == 0 else 7)
    toad(f, -0.1, 0.03, 0.02, -1.0)
    toad(f, -0.02, 0.03, -0.06, -2.0, 0.85)
    toad(f, 0.06, 0.03, 0.06, -1.7, 0.75)


@workshop('ws_cage_snake', (0.36, 0.35, 0.37), 'a wire cage with a two-headed snake in a green and black diamond pattern coiled on straw, both heads reared and tasting the air', kind='cage', budget=4800,
          tags=('cage', 'creature'))
def cage_snake(f: Frame) -> None:
    box_cage(f, 0.34, 0.26, 0.34, pitch=0.04)
    if f.detail >= 2:
        return
    snake_two_headed(f, 0.0, 0.03, 0.0, -1.0, 1.0)


@workshop('ws_cage_spider', (0.32, 0.33, 0.33), 'a small wire cage holding a hand-sized black spider with red eyes in a web strung between the bars', kind='cage', budget=3800, tags=('cage', 'creature'))
def cage_spider(f: Frame) -> None:
    box_cage(f, 0.3, 0.24, 0.3, pitch=0.04)
    if f.detail >= 2:
        return
    spider(f, 0.0, 0.03, 0.02, -1.3, 1.0)
    if f.detail == 0:
        for k in range(8):
            a = 2 * math.pi * k / 8
            tube(f, 'ws_web', [(0.0, 0.2, 0.0), (0.075 * math.cos(a), 0.2 + 0.012 * math.sin(a * 2), 0.075 * math.sin(a))], 0.0008, count=3)


@workshop('ws_cage_eyeball', (0.29, 0.45, 0.28), 'a small domed cage holding an eyeball on six jointed legs that stands looking out through the bars', kind='cage', budget=4200, tags=('cage', 'creature'))
def cage_eyeball(f: Frame) -> None:
    _dome_cage(f, 0.13, 0.36, bars=12)
    if f.detail >= 2:
        return
    eyeball(f, 0.0, 0.035, 0.0, -1.4, 1.1)


@workshop('ws_jar_jelly', (0.16, 0.29, 0.16), 'a tall glass jar of green water with a glowing jellyfish drifting in it, the cork waxed and wired', kind='jar', budget=2400, tags=('jar', 'creature', 'glow'))
def jar_jelly(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_gem_teal', (0.14, 0.26, 0.14))
        return
    n = 16 if f.detail == 0 else 8
    lathe(f, 'ws_glass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.06, 0.0), (0.075, 0.015), (0.078, 0.07), (0.078, 0.2), (0.07, 0.235), (0.045, 0.255), (0.04, 0.27)], count=n)
    lathe(f, 'ws_water_teal', (0.0, 0.0, 0.0), [(0.0, 0.01), (0.055, 0.01), (0.071, 0.02), (0.073, 0.07), (0.073, 0.2), (0.06, 0.225), (0.0, 0.225)], count=n)
    lathe(f, 'oak_dark', (0.0, 0.265, 0.0), [(0.0, 0.0), (0.038, 0.0), (0.045, 0.02), (0.0, 0.026)], count=n)
    if f.detail == 0:
        ring(f, 'ws_brass_dark', (0.0, 0.262, 0.0), 0.043, 0.003, count=12, sides=3)
        lathe(f, 'ws_wax_black', (0.0, 0.26, 0.0), [(0.045, 0.0), (0.05, 0.004), (0.046, 0.012), (0.04, 0.018)], count=12)
    jellyfish(f, 0.0, 0.12, 0.0, 1.0)


@workshop('ws_tank_tentacle', (0.32, 0.24, 0.27), 'a glass tank in an iron frame of dark water with a mound of wet rock and six olive tentacles curling from it, a pale eye watching between them', kind='tank',
          budget=3200, tags=('tank', 'creature'))
def tank_tentacle(f: Frame) -> None:
    w, h, d = 0.3, 0.24, 0.22
    hw, hd = w / 2, d / 2
    if f.detail >= 2:
        rough(f, 'ws_water_teal', (w, h, d))
        return
    box(f, IRON, (-hw - 0.01, 0.0, -hd - 0.01), (hw + 0.01, 0.015, hd + 0.01))
    for sx in (-1, 1):
        for sz in (-1, 1):
            box(f, IRON, (sx * hw - 0.007, 0.015, sz * hd - 0.007), (sx * hw + 0.007, h, sz * hd + 0.007))
    for y in (0.015, h - 0.01):
        box(f, IRON, (-hw, y, hd - 0.007), (hw, y + 0.01, hd + 0.007))
        box(f, IRON, (-hw, y, -hd - 0.007), (hw, y + 0.01, -hd + 0.007))
        box(f, IRON, (-hw - 0.007, y, -hd), (-hw + 0.007, y + 0.01, hd))
        box(f, IRON, (hw - 0.007, y, -hd), (hw + 0.007, y + 0.01, hd))
    for sx in (-1, 1):
        f.quad('ws_glass', (sx * hw, 0.015, -hd), (sx * hw, 0.015, hd), (sx * hw, h - 0.01, hd), (sx * hw, h - 0.01, -hd), fade=(0.2, 0.2))
    for sz in (-1, 1):
        f.quad('ws_glass', (-hw, 0.015, sz * hd), (hw, 0.015, sz * hd), (hw, h - 0.01, sz * hd), (-hw, h - 0.01, sz * hd), fade=(0.2, 0.2))
    f.quad('ws_water_teal', (-hw + 0.004, 0.19, hd - 0.004), (hw - 0.004, 0.19, hd - 0.004), (hw - 0.004, 0.19, -hd + 0.004), (-hw + 0.004, 0.19, -hd + 0.004), fade=(0.22, 0.22))
    tentacles(f, 0.0, 0.02, 0.0, 0.2, 0.75)


# --- hanging cages ---------------------------------------------------------------------------------


@workshop('ws_cage_bats', (0.3, 0.86, 0.3), 'a domed cage hung from a beam on an iron chain, three bats asleep head down from its crown with their wings folded and one red eye open', kind='cage',
          budget=5200, rests='hanging', tags=('cage', 'creature', 'hanging'))
def cage_bats(f: Frame) -> None:
    _dome_cage(f, 0.14, 0.3, bars=12, hang=HANG)
    if f.detail >= 2:
        return
    top = 0.035 + 0.3 - 0.02
    for x, z, yaw, s in ((0.0, 0.0, 0.3, 1.0), (0.055, 0.04, 2.0, 0.85), (-0.05, -0.04, 4.0, 0.9)):
        bat(f, x, top, z, yaw, s)


@workshop('ws_cage_imp', (0.38, 0.96, 0.36), 'a tall domed cage hung from a beam on an iron chain, a horned red imp crouched inside it with its tail round its feet, wings half open, glaring out', kind='cage',
          budget=6000, rests='hanging', tags=('cage', 'creature', 'hanging'))
def cage_imp(f: Frame) -> None:
    _dome_cage(f, 0.15, 0.4, bars=14, hang=HANG)
    if f.detail >= 2:
        return
    place_organic(f, 'imp', (0.0, 0.035, 0.0), height=0.27)
