"""The workshop's unwashed dishes: plates, bowls and cups with food left on them, a crusted pot, cutlery, and the flies."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, disc, obox, revolve
from openglcontext_towns.heroes.furnishings_vessels import bowl, loaf, mug
from openglcontext_towns.heroes.furnishings_workshop_curios import spin_y
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, lathe, rough, tube, workshop


def _plate(f: Frame, x: float, y: float, z: float, radius: float, material: str = 'pewter') -> None:
    n = 16 if f.detail == 0 else 8
    revolve(f, material, (x, y, z), [(radius * 0.7, 0.0), (radius, 0.012), (radius * 1.04, 0.016), (radius * 0.95, 0.014), (radius * 0.68, 0.004), (0.0, 0.004)], n)


def _knife(f: Frame, x: float, y: float, z: float, yaw: float, length: float = 0.18) -> None:
    """A table knife lying on the surface at height ``y`` with its blade along ``yaw`` (0 along +x)."""
    c, s = math.cos(yaw), math.sin(yaw)
    a = np.array([x - c * length / 2, y + 0.004, z + s * length / 2])
    b = np.array([x + c * length * 0.1, y + 0.004, z - s * length * 0.1])
    bar(f, 'steel_bright', a, b, 0.016, 0.004)
    bar(f, 'oak_dark', b, np.array([x + c * length / 2, y + 0.007, z - s * length / 2]), 0.016, 0.014, bevel=0.003)


def _fly(f: Frame, x: float, y: float, z: float, yaw: float) -> None:
    ellipsoid(f, 'ws_fly', (x, y, z), (0.005, 0.003, 0.004), axes=spin_y(yaw), count=5, rows=3)
    f.quad('ws_smoke', (x - 0.002, y + 0.003, z - 0.009), (x + 0.002, y + 0.003, z - 0.009), (x + 0.004, y + 0.006, z + 0.002), (x - 0.004, y + 0.006, z + 0.002))


@workshop('ws_plate_bone', (0.29, 0.05, 0.26), 'a pewter plate with a gnawed bone, scraps of grey meat, a skin of congealed grease and a fork left in it', kind='dish', budget=700, tags=('dish', 'food'))
def plate_bone(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'pewter', (0.26, 0.03, 0.26))
        return
    _plate(f, 0.0, 0.0, 0.0, 0.125)
    revolve(f, 'ws_grease', (0.0, 0.0045, 0.0), [(0.0, 0.0), (0.075, 0.0), (0.075, 0.002), (0.0, 0.004)], 10 if f.detail == 0 else 6)
    for end in (-1, 1):
        ellipsoid(f, 'bone', (end * 0.075, 0.03, 0.01), (0.021, 0.021, 0.021), count=8 if f.detail == 0 else 5, rows=5 if f.detail == 0 else 3)
    tube(f, 'bone', [(-0.075, 0.03, 0.01), (0.0, 0.028, 0.012), (0.075, 0.03, 0.01)], 0.012, count=6 if f.detail == 0 else 4, ends=False)
    for x, z in ((-0.02, 0.0), (0.03, 0.03), (0.0, -0.035)):
        ellipsoid(f, 'meat', (x, 0.012, z), (0.026, 0.01, 0.018), count=7 if f.detail == 0 else 5, rows=4 if f.detail == 0 else 3)
    if f.detail == 0:
        bar(f, 'steel_bright', (0.04, 0.02, 0.07), (0.13, 0.022, 0.1), 0.012, 0.003)
        for k in range(3):
            bar(f, 'steel_bright', (0.13 + 0.0, 0.022, 0.1 - 0.0), (0.16, 0.022, 0.1 + (k - 1) * 0.01), 0.003, 0.003)


@workshop('ws_bowl_stew', (0.2, 0.2, 0.2), 'a clay bowl of congealed stew under a skin of grease, a wooden spoon standing upright in it', kind='dish', budget=450, tags=('dish', 'food'))
def bowl_stew(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'clay_pot', (0.2, 0.2, 0.2))
        return
    bowl(f, 0.0, 0.0, 0.0, 0.1, 0.065, material='clay_pot', inner='clay_pot', count=14 if f.detail == 0 else 8)
    n = 12 if f.detail == 0 else 7
    disc(f, 'stew', (0.0, 0.052, 0.0), 0.082, n)
    disc(f, 'ws_gravy', (0.0, 0.053, 0.0), 0.05, n)
    bar(f, 'oak_mid', (0.02, 0.05, 0.0), (0.03, 0.2, 0.0), 0.012, 0.007, bevel=0.0, up=(0.0, 0.0, 1.0))
    ellipsoid(f, 'oak_mid', (0.02, 0.07, 0.0), (0.02, 0.03, 0.007), count=8 if f.detail == 0 else 5, rows=5 if f.detail == 0 else 3)


@workshop('ws_loaf_half', (0.4, 0.12, 0.26), 'a board with half a loaf eaten away, its cut face dry, crumbs and a bread knife', kind='dish', budget=500, tags=('dish', 'food'))
def loaf_half(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'loaf', (0.4, 0.08, 0.28))
        return
    box(f, 'oak_weathered', (-0.2, 0.0, -0.13), (0.2, 0.02, 0.13), bevel=0.004, grain=0)
    loaf(f, -0.06, 0.02, 0.0, 0.1, 0.17, 0.055)
    revolve(f, 'ws_crumb', (0.025, 0.02 + 0.047, 0.0), [(0.0, 0.0), (0.048, 0.0)], 10 if f.detail == 0 else 6, axis=(1.0, 0.0, 0.0))
    if f.detail == 0:
        rng = np.random.default_rng(3)
        for _ in range(9):
            box(f, 'ws_crumb', (0.04 + rng.uniform(0, 0.12), 0.02, rng.uniform(-0.1, 0.1)), (0.045 + rng.uniform(0, 0.12), 0.026, rng.uniform(-0.09, 0.1)))
        _knife(f, 0.0, 0.02, -0.1, -0.2, 0.22)


@workshop('ws_fruit_flies', (0.26, 0.21, 0.26), 'a wooden bowl of apples going soft with one rotted black, and flies hanging over it', kind='dish', budget=800, tags=('dish', 'food'))
def fruit_flies(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'oak_mid', (0.26, 0.1, 0.26))
        return
    bowl(f, 0.0, 0.0, 0.0, 0.13, 0.07, material='oak_mid', inner='oak_mid', count=14 if f.detail == 0 else 8)
    n, rows = (10, 6) if f.detail == 0 else (6, 4)
    for x, z, mat in ((-0.04, 0.0, 'ws_apple'), (0.05, 0.03, 'ws_apple'), (0.0, -0.05, 'ws_fruit_rot'), (0.03, -0.03, 'ws_apple_core')):
        ellipsoid(f, mat, (x, 0.07, z), (0.035, 0.033, 0.035), count=n, rows=rows, bumps=lambda d: 1.0 - 0.1 * np.exp(-8.0 * (d[:, 1] - 1.0) ** 2))
    if f.detail == 0:
        rng = np.random.default_rng(11)
        for _ in range(7):
            _fly(f, rng.uniform(-0.1, 0.1), 0.13 + rng.uniform(0.0, 0.08), rng.uniform(-0.1, 0.1), rng.uniform(0, 6.28))


@workshop('ws_apple_core', (0.16, 0.06, 0.16), 'a saucer with an apple core browned and a pip or two', kind='dish', budget=250, tags=('dish', 'food'))
def apple_core(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'clay_pot', (0.15, 0.04, 0.15))
        return
    _plate(f, 0.0, 0.0, 0.0, 0.075, 'clay_pot')
    n = 8 if f.detail == 0 else 5
    lathe(f, 'ws_apple_core', (0.0, 0.01, 0.0), [(0.0, 0.0), (0.028, 0.0), (0.012, 0.012), (0.014, 0.035), (0.03, 0.05), (0.0, 0.05)], count=n)
    if f.detail == 0:
        for sx in (-1, 1):
            ellipsoid(f, 'oak_dark', (sx * 0.03, 0.008, 0.02), (0.004, 0.002, 0.003), count=5, rows=3)


@workshop('ws_cups', (0.32, 0.15, 0.19), 'a pewter cup on its side in its own spill, one left upright with a dark ring dried in it, and a clay mug', kind='dish', budget=600, tags=('dish', 'spill'))
def cups(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'pewter', (0.3, 0.1, 0.2))
        return
    mug(f, -0.1, 0.0, -0.02, 0.5, full=False)
    mug(f, 0.1, 0.044, 0.0, 0.0, material='pewter', full=False)
    revolve(f, 'ws_gravy', (0.08, 0.001, 0.06), [(0.0, 0.0), (0.06, 0.0), (0.06, 0.001), (0.0, 0.001)], 12 if f.detail == 0 else 7)
    n = 10 if f.detail == 0 else 6
    lathe(f, 'clay_pot', (0.0, 0.0, 0.09), [(0.0, 0.0), (0.035, 0.0), (0.04, 0.03), (0.04, 0.09)], count=n)
    if f.detail == 0:
        revolve(f, 'ws_blood', (-0.1, 0.1, -0.02), [(0.0, 0.0), (0.034, 0.0)], 8)


@workshop('ws_pot_crusted', (0.34, 0.22, 0.3), 'a squat iron pot with a black crust boiled over its rim and a ladle left in it', kind='dish', budget=1100, tags=('dish', 'food'))
def pot_crusted(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'ws_iron_black', (0.3, 0.2, 0.3), centre=(-0.04, 0.0))
        return
    n = 14 if f.detail == 0 else 8
    cx = -0.04
    lathe(f, 'ws_iron_black', (cx, 0.0, 0.0), [(0.0, 0.0), (0.08, 0.0), (0.13, 0.06), (0.14, 0.14), (0.125, 0.18), (0.13, 0.185)], count=n)
    lathe(f, 'ws_iron_black', (cx, 0.0, 0.0), [(0.13, 0.185), (0.115, 0.178), (0.115, 0.12), (0.0, 0.12)], count=n, inside=True)
    disc(f, 'ws_gravy', (cx, 0.16, 0.0), 0.114, n)
    if f.detail == 0:
        for k in range(5):
            a = 0.4 + k * 1.1
            tube(f, 'ws_char', [(cx + 0.128 * math.cos(a), 0.18, 0.128 * math.sin(a)), (cx + 0.14 * math.cos(a), 0.15, 0.14 * math.sin(a)), (cx + 0.142 * math.cos(a), 0.1 + 0.02 * k, 0.142 * math.sin(a))],
                 [0.012, 0.01, 0.005], count=5)
        tube(f, 'steel_blued', [(cx - 0.02, 0.15, 0.0), (cx + 0.08, 0.22, 0.04), (cx + 0.2, 0.19, 0.08)], 0.006, count=5)
        ellipsoid(f, 'steel_blued', (cx - 0.02, 0.15, 0.0), (0.03, 0.012, 0.03), count=8, rows=4)
        obox(f, 'ws_iron_black', (cx + 0.14, 0.15, 0.0), spin_y(0.0), (0.03, 0.006, 0.01))


@workshop('ws_cutlery', (0.36, 0.01, 0.22), 'two forks, a spoon and a knife dropped in a scatter with a smear of grease', kind='dish', budget=250, tags=('dish',))
def cutlery(f: Frame) -> None:
    if f.detail >= 2:
        rough(f, 'steel_bright', (0.3, 0.012, 0.2))
        return
    _knife(f, -0.07, 0.0, 0.05, 0.4, 0.2)
    for x, z, yaw in ((0.06, -0.05, -0.5), (0.1, 0.06, 0.9)):
        c, s = math.cos(yaw), math.sin(yaw)
        a, b = np.array([x - c * 0.08, 0.004, z + s * 0.08]), np.array([x + c * 0.08, 0.004, z - s * 0.08])
        bar(f, 'steel_bright', a, b, 0.012, 0.004)
        if f.detail == 0:
            for k in (-1, 0, 1):
                bar(f, 'steel_bright', b, b + np.array([c * 0.05 - s * 0.0, 0.0, -s * 0.05]) + np.array([s * k * 0.01, 0.0, c * k * 0.01]), 0.003, 0.003)
    revolve(f, 'steel_bright', (-0.12, 0.004, -0.06), [(0.0, 0.0), (0.02, 0.0), (0.0, 0.008)], 8, axis=(0.0, 1.0, 0.0))
    if f.detail == 0:
        disc(f, 'ws_grease', (0.0, 0.0008, 0.0), 0.04, 8)
