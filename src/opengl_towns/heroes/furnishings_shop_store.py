"""The storeroom's furnishings and the magic items in them: planked racks, crates, barrels, a chest, a ladder, a barrow, the cellar hatch, the stair's half door, and the stock.

Every item here is for sale (see :func:`~opengl_towns.heroes.furnishings_shop.item`): wands, a staff, scrolls, potions, rings, amulets, boots, a folded cloak,
a dagger, an orb, tomes, a crystal ball, a lamp and a mask.
"""
from __future__ import annotations

import math

from opengl_towns.frame import Frame
from opengl_towns.heroes.furnishings_base import bar, box, massing, nail, revolve
from opengl_towns.heroes.furnishings_casks import cask
from opengl_towns.heroes.furnishings_shop import item, piece, sphere

__all__ = ['RACK_BAY']

#: The width of one bay of the storeroom's racks.
RACK_BAY = 1.0


# ------------------------------------------------------------------------------------------------ the racks and the crates


def _rack(f: Frame, depth: float, height: float, *, both: bool) -> None:
    """A bay of heavy planks on four posts: four boards, a back board where it stands against a wall."""
    w = RACK_BAY
    heights = (0.15, 0.85, 1.55, 2.2) if height > 2.3 else (0.15, 0.8, 1.45, 2.1)
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -depth / 2), (-w / 2 + 0.08, height, depth / 2)), ('oak_dark', (w / 2 - 0.08, 0.0, -depth / 2), (w / 2, height, depth / 2)),
                ('oak_weathered', (-w / 2, 1.5, -depth / 2), (w / 2, 1.55, depth / 2)))
        return
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            box(f, 'oak_dark', (sx * (w / 2 - 0.04) - 0.04, 0.0, sz * (depth / 2 - 0.04) - 0.04), (sx * (w / 2 - 0.04) + 0.04, height, sz * (depth / 2 - 0.04) + 0.04), bevel=0.006, grain=1)
    for y in heights:
        box(f, 'oak_weathered', (-w / 2, y - 0.04, -depth / 2), (w / 2, y, depth / 2), bevel=0.005, grain=0)
        box(f, 'oak_dark', (-w / 2, y - 0.1, depth / 2 - 0.05), (w / 2, y - 0.04, depth / 2), grain=0)
        if both:
            box(f, 'oak_dark', (-w / 2, y - 0.1, -depth / 2), (w / 2, y - 0.04, -depth / 2 + 0.05), grain=0)
    if not both:
        box(f, 'oak_dark', (-w / 2 + 0.05, 0.0, -depth / 2), (w / 2 - 0.05, height, -depth / 2 + 0.03), grain=1)


@piece('store_rack_wall', (1.0, 2.5, 0.45), 'a bay of storeroom racking against a wall: four heavy planks on posts and a back board')
def store_rack_wall(f: Frame) -> None:
    _rack(f, 0.45, 2.5, both=False)


@piece('store_rack_island', (1.0, 2.4, 0.8), 'a bay of free-standing storeroom racking with planks to both aisles')
def store_rack_island(f: Frame) -> None:
    _rack(f, 0.8, 2.4, both=True)


def _crate(f: Frame, w: float, h: float, d: float, label: float) -> None:
    """A slatted crate with an open top, corner battens and a painted label on its front."""
    if f.detail >= 2:
        massing(f, ('oak_weathered', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'oak_weathered', (-w / 2, 0.0, -d / 2), (w / 2, 0.02, d / 2), grain=0)
    for sz in (-1.0, 1.0):
        rows = 3 if f.detail == 0 else 1
        for r in range(rows):
            y0, y1 = h * r / rows, h * (r + 1) / rows - 0.01
            box(f, 'oak_weathered', (-w / 2, y0, sz * d / 2 - 0.012), (w / 2, y1, sz * d / 2 + 0.012), grain=0)
    for sx in (-1.0, 1.0):
        box(f, 'oak_weathered', (sx * w / 2 - 0.012, 0.0, -d / 2), (sx * w / 2 + 0.012, h, d / 2), grain=1)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            box(f, 'oak_dark', (sx * (w / 2 - 0.02) - 0.02, 0.0, sz * (d / 2 - 0.02) - 0.02), (sx * (w / 2 - 0.02) + 0.02, h, sz * (d / 2 - 0.02) + 0.02), grain=1)
    if f.detail == 0 and label > 0:
        f.quad('parchment', (-label / 2, h * 0.3, d / 2 + 0.014), (label / 2, h * 0.3, d / 2 + 0.014), (label / 2, h * 0.7, d / 2 + 0.014), (-label / 2, h * 0.7, d / 2 + 0.014))
        for k in range(3):
            f.quad('plain_dark', (-label * 0.4, h * (0.38 + 0.1 * k), d / 2 + 0.0145), (label * 0.3 - 0.02 * k, h * (0.38 + 0.1 * k), d / 2 + 0.0145),
                   (label * 0.3 - 0.02 * k, h * (0.4 + 0.1 * k), d / 2 + 0.0145), (-label * 0.4, h * (0.4 + 0.1 * k), d / 2 + 0.0145))


@piece('store_crate', (0.5, 0.26, 0.34), 'a slatted crate with a painted label')
def store_crate(f: Frame) -> None:
    _crate(f, 0.5, 0.26, 0.34, 0.2)


@piece('store_crate_tall', (0.34, 0.5, 0.34), 'a tall slatted crate for staffs and rolled things')
def store_crate_tall(f: Frame) -> None:
    _crate(f, 0.34, 0.5, 0.34, 0.16)


@piece('store_barrel', (0.42, 0.55, 0.42), 'a small iron-hooped barrel')
def store_barrel(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.2, 0.0, -0.2), (0.2, 0.55, 0.2)))
        return
    cask(f, (0.0, 0.275, 0.0), 0.55, 0.21, 0.17, staves=10 if f.detail == 0 else 7, hoops=(0.08, 0.2), rows=4)


@piece('store_chest', (0.9, 0.55, 0.55), 'a heavy iron-bound chest with two locks, the second one new')
def store_chest(f: Frame) -> None:
    w, h, d = 0.9, 0.55, 0.55
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, 0.34, d / 2), bevel=0.008, grain=0)
    box(f, 'oak_dark', (-w / 2, 0.34, -d / 2 + 0.03), (w / 2, h, d / 2 - 0.03), bevel=0.02, grain=0)
    for x in (-0.3, 0.0, 0.3):
        box(f, 'iron', (x - 0.035, 0.0, -d / 2 - 0.006), (x + 0.035, h, d / 2 + 0.006), grain=1)
    box(f, 'iron', (-w / 2 - 0.006, 0.0, -d / 2 - 0.006), (w / 2 + 0.006, 0.05, d / 2 + 0.006), grain=0)
    if f.detail == 0:
        for sx in (-0.18, 0.18):
            box(f, 'brass', (sx - 0.04, 0.3, d / 2 + 0.004), (sx + 0.04, 0.4, d / 2 + 0.03))
        box(f, 'steel_bright', (0.18 - 0.03, 0.31, d / 2 + 0.03), (0.18 + 0.03, 0.39, d / 2 + 0.036))
        for sx in (-1.0, 1.0):
            bar(f, 'iron', (sx * (w / 2 + 0.01), 0.4, -d / 2 + 0.1), (sx * (w / 2 + 0.01), 0.4, d / 2 - 0.1), 0.03, 0.01)


@piece('store_ladder', (0.49, 2.5, 0.05), 'a rail ladder leaning on a rack, the rails shod with iron')
def store_ladder(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.25, 0.0, -0.06), (0.25, 2.5, 0.06)))
        return
    for sx in (-1.0, 1.0):
        bar(f, 'oak_mid', (sx * 0.22, 0.0, 0.0), (sx * 0.22, 2.5, 0.0), 0.05, 0.05)
    for k in range(9 if f.detail == 0 else 5):
        y = 0.3 + k * 0.26
        bar(f, 'oak_dark', (-0.22, y, 0.0), (0.22, y, 0.0), 0.035, 0.035)


@piece('store_barrow', (0.57, 0.65, 1.08), 'a hand barrow with one wheel, its tray holding sacks, standing on its legs')
def store_barrow(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.3, 0.0, -0.65), (0.3, 0.7, 0.65)))
        return
    box(f, 'oak_weathered', (-0.27, 0.3, -0.35), (0.27, 0.34, 0.45), bevel=0.006, grain=2)
    for sx in (-1.0, 1.0):
        box(f, 'oak_weathered', (sx * 0.27 - 0.015, 0.34, -0.35), (sx * 0.27 + 0.015, 0.5, 0.45), grain=2)
        bar(f, 'oak_mid', (sx * 0.22, 0.4, 0.45), (sx * 0.22, 0.45, 0.65), 0.04, 0.04)
        bar(f, 'oak_dark', (sx * 0.22, 0.34, -0.3), (sx * 0.24, 0.0, -0.4), 0.04, 0.04)
    sphere(f, 'sack', (0.0, 0.5, 0.0), 0.2, 8, squash=0.7)


@piece('store_hatch', (0.9, 0.1, 0.9), 'the cellar trapdoor: planks on iron straps, a ring pull, a new padlock on an old hasp')
def store_hatch(f: Frame) -> None:
    w = 0.8
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -w / 2), (w / 2, 0.05, w / 2)))
        return
    box(f, 'oak_dark', (-0.45, 0.0, -0.45), (0.45, 0.02, 0.45), grain=0)
    box(f, 'oak_weathered', (-w / 2, 0.015, -w / 2), (w / 2, 0.05, w / 2), bevel=0.004, grain=0)
    for z in (-0.25, 0.25):
        box(f, 'iron', (-w / 2, 0.05, z - 0.04), (w / 2, 0.06, z + 0.04), grain=0)
    if f.detail == 0:
        revolve(f, 'iron', (0.0, 0.05, -0.1), [(0.05, 0.0), (0.05, 0.01), (0.04, 0.01), (0.04, 0.0)], 10)
        box(f, 'iron', (0.28, 0.05, -0.04), (0.38, 0.065, 0.04))
        box(f, 'brass', (0.3, 0.05, 0.0), (0.36, 0.1, 0.05), bevel=0.004)
        box(f, 'steel_bright', (0.3, 0.1, 0.0), (0.36, 0.105, 0.05))
        # drag marks across the boards toward the stair
        f.quad('stain', (-0.1, 0.052, -0.35), (0.0, 0.052, -0.35), (0.12, 0.052, 0.35), (0.02, 0.052, 0.35))


@piece('store_stair_gate', (0.9, 1.1, 0.08), 'a half-height plank door across the foot of the stair, a latch on the storeroom side, the planks stained dark low down')
def store_stair_gate(f: Frame) -> None:
    w, h = 0.9, 1.1
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -0.04), (w / 2, h, 0.04)))
        return
    box(f, 'door_oak', (-w / 2, 0.0, -0.03), (w / 2, h, 0.03), bevel=0.004, grain=1)
    for y in (0.2, 0.9):
        box(f, 'iron', (-w / 2, y - 0.05, 0.03), (w / 2, y + 0.05, 0.038), grain=0)
    if f.detail == 0:
        box(f, 'iron', (w / 2 - 0.15, 0.55, 0.03), (w / 2 - 0.05, 0.6, 0.06))
        f.quad('stain', (-w / 2, 0.0, 0.0395), (w / 2, 0.0, 0.0395), (w / 2, 0.35, 0.0395), (-w / 2, 0.3, 0.0395))


# ------------------------------------------------------------------------------------------------ the stock


def _wand(f: Frame, wood: str, length: float, tip: str) -> None:
    n = 6 if f.detail == 0 else 4
    bar(f, wood, (-length / 2, 0.012, 0.0), (length / 2, 0.012, 0.0), 0.016, 0.016)
    revolve(f, wood, (-length / 2 - 0.0, 0.012, 0.0), [(0.012, 0.0), (0.018, 0.02), (0.018, 0.06), (0.012, 0.07)], n, axis=(1.0, 0.0, 0.0))
    sphere(f, tip, (length / 2 + 0.005, 0.012, 0.0), 0.012, 6)


@item('wand_oak', (0.36, 0.034, 0.04), 'Oak wand', 95, ('wand', 'wood'), 'oak_mid', 'a polished oak wand with a pale tip')
def wand_oak(f: Frame) -> None:
    _wand(f, 'oak_mid', 0.34, 'glint_teal')


@item('wand_bone', (0.34, 0.034, 0.04), 'Bone wand', 140, ('wand', 'bone', 'dark'), 'bone', 'a wand turned from a long bone, the tip stained violet')
def wand_bone(f: Frame) -> None:
    _wand(f, 'bone', 0.32, 'glint_violet')


@item('staff_gnarled', (0.09, 1.68, 0.09), 'Gnarled staff', 260, ('staff', 'wood'), 'oak_dark', 'a staff of black thorn crowned with a clenched root holding a stone')
def staff_gnarled(f: Frame) -> None:
    for k in range(6 if f.detail == 0 else 3):
        y0, y1 = 0.0 + k * 0.28, 0.28 + k * 0.28
        bar(f, 'oak_dark', (0.012 * math.sin(k), y0, 0.0), (0.012 * math.sin(k + 1), y1, 0.0), 0.034 - 0.002 * k, 0.034 - 0.002 * k)
    for k in range(4):
        a = k * math.pi / 2
        bar(f, 'oak_dark', (0.0, 1.68, 0.0), (0.04 * math.cos(a), 1.58, 0.04 * math.sin(a)), 0.016, 0.016)
    sphere(f, 'glint_green', (0.0, 1.64, 0.0), 0.028, 8)


@item('scroll_single', (0.09, 0.09, 0.32), 'Sealed scroll', 55, ('scroll', 'sealed'), 'parchment', 'a rolled scroll tied with a cord and a wax seal')
def scroll_single(f: Frame) -> None:
    n = 9 if f.detail == 0 else 5
    revolve(f, 'parchment', (0.0, 0.04, -0.16), [(0.0, 0.0), (0.04, 0.0), (0.04, 0.32), (0.0, 0.32)], n, axis=(0.0, 0.0, 1.0))
    if f.detail == 0:
        revolve(f, 'rope_silk', (0.0, 0.04, -0.02), [(0.042, 0.0), (0.042, 0.02), (0.04, 0.02)], 8, axis=(0.0, 0.0, 1.0))
        sphere(f, 'candle_wax_old', (0.0, 0.082, 0.0), 0.016, 6, squash=0.4)


@item('scroll_case', (0.1, 0.1, 0.5), 'Leather scroll case', 85, ('scroll', 'case'), 'leather', 'a leather scroll case with a brass cap')
def scroll_case(f: Frame) -> None:
    n = 9 if f.detail == 0 else 5
    revolve(f, 'leather', (0.0, 0.05, -0.25), [(0.0, 0.0), (0.05, 0.0), (0.05, 0.46), (0.0, 0.46)], n, axis=(0.0, 0.0, 1.0))
    revolve(f, 'brass', (0.0, 0.05, 0.21), [(0.052, 0.0), (0.052, 0.04), (0.0, 0.04)], n, axis=(0.0, 0.0, 1.0))
    revolve(f, 'brass', (0.0, 0.05, -0.25), [(0.0, 0.0), (0.052, 0.0), (0.052, 0.03)], n, axis=(0.0, 0.0, 1.0))


def _flask(f: Frame, liquid: str, radius: float = 0.04, height: float = 0.16, *, cork: str = 'oak_mid') -> None:
    n = 10 if f.detail == 0 else 6
    r, h = radius, height
    revolve(f, 'jar_glass', (0.0, 0.0, 0.0), [(0.0, 0.0), (r * 0.8, 0.0), (r, h * 0.12), (r, h * 0.4), (r * 0.4, h * 0.62), (r * 0.3, h * 0.9), (r * 0.38, h), (0.0, h)], n)
    revolve(f, liquid, (0.0, 0.004, 0.0), [(0.0, 0.0), (r * 0.85, 0.0), (r * 0.94, h * 0.12), (r * 0.94, h * 0.34), (0.0, h * 0.36)], n)
    if f.detail == 0:
        revolve(f, cork, (0.0, h - 0.004, 0.0), [(0.03, 0.0), (0.03, 0.02), (0.0, 0.02)], 6)


@item('potion_red', (0.08, 0.18, 0.08), 'Draught of vigour', 70, ('potion', 'healing'), 'liquid_red', 'a round flask of red liquid')
def potion_red(f: Frame) -> None:
    _flask(f, 'liquid_red', 0.04, 0.16)


@item('potion_blue', (0.08, 0.22, 0.08), 'Draught of stillness', 75, ('potion', 'calm'), 'liquid_teal', 'a tall flask of blue-green liquid')
def potion_blue(f: Frame) -> None:
    _flask(f, 'liquid_teal', 0.035, 0.2)


@item('ring_gold', (0.03, 0.01, 0.04), 'Signet ring', 310, ('ring', 'gold'), 'gold', 'a gold signet ring cut with a closed eye')
def ring_gold(f: Frame) -> None:
    n = 10 if f.detail == 0 else 6
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        bar(f, 'gold', (0.012 * math.cos(a0), 0.0, 0.012 * math.sin(a0)), (0.012 * math.cos(a1), 0.0, 0.012 * math.sin(a1)), 0.005, 0.01, up=(1.0, 0.0, 0.0))
    box(f, 'gold', (-0.008, 0.0, 0.01), (0.008, 0.012, 0.022), bevel=0.002)


@item('ring_jade', (0.03, 0.01, 0.03), 'Jade ring', 190, ('ring', 'jade'), 'glint_green', 'a carved jade ring')
def ring_jade(f: Frame) -> None:
    n = 10 if f.detail == 0 else 6
    revolve(f, 'glint_green', (0.0, 0.0, 0.0), [(0.012, 0.0), (0.017, 0.0), (0.017, 0.008), (0.012, 0.008)], n)


@item('amulet_eye', (0.07, 0.09, 0.02), 'Amulet of the open eye', 420, ('amulet', 'eye', 'ward'), 'gold', 'a gold amulet on a chain, an eye in green stone')
def amulet_eye(f: Frame) -> None:
    box(f, 'gold', (-0.03, 0.0, -0.006), (0.03, 0.045, 0.006), bevel=0.004)
    sphere(f, 'glint_green', (0.0, 0.025, 0.006), 0.013, 6, squash=0.7)
    bar(f, 'gold', (-0.035, 0.045, 0.0), (0.0, 0.085, 0.0), 0.004, 0.004)
    bar(f, 'gold', (0.035, 0.045, 0.0), (0.0, 0.085, 0.0), 0.004, 0.004)


@item('amulet_moon', (0.06, 0.08, 0.02), 'Moon amulet', 240, ('amulet', 'moon'), 'steel_bright', 'a silver crescent on a cord')
def amulet_moon(f: Frame) -> None:
    steps = 6 if f.detail == 0 else 3
    for k in range(steps):
        a0, a1 = 0.8 + k * 3.0 / steps, 0.8 + (k + 1) * 3.0 / steps
        bar(f, 'steel_bright', (0.025 * math.cos(a0), 0.04 + 0.025 * math.sin(a0), 0.0), (0.025 * math.cos(a1), 0.04 + 0.025 * math.sin(a1), 0.0), 0.012, 0.006)
    bar(f, 'rope_silk', (-0.02, 0.07, 0.0), (0.0, 0.08, 0.0), 0.004, 0.004)


@item('boots_soft', (0.22, 0.32, 0.19), 'Boots of soft step', 380, ('boots', 'leather'), 'leather', 'a pair of soft grey boots with fur at the top')
def boots_soft(f: Frame) -> None:
    for sx in (-1.0, 1.0):
        box(f, 'leather', (sx * 0.06 - 0.045, 0.0, -0.05), (sx * 0.06 + 0.045, 0.3, 0.05), bevel=0.012, grain=1)
        box(f, 'leather', (sx * 0.06 - 0.045, 0.0, 0.03), (sx * 0.06 + 0.045, 0.07, 0.14), bevel=0.012, grain=2)
        box(f, 'fur_dark', (sx * 0.06 - 0.05, 0.26, -0.055), (sx * 0.06 + 0.05, 0.32, 0.055), bevel=0.012, grain=1)


@item('cloak_folded', (0.34, 0.14, 0.26), 'Folded cloak of shadow', 540, ('cloak', 'cloth'), 'wool_grey', 'a folded dark cloak with a silver clasp')
def cloak_folded(f: Frame) -> None:
    for k in range(4 if f.detail == 0 else 2):
        box(f, 'wool_grey', (-0.17, 0.035 * k, -0.13 + 0.004 * k), (0.17, 0.035 * (k + 1), 0.13), bevel=0.008, grain=0)
    box(f, 'steel_bright', (-0.02, 0.14, -0.02), (0.02, 0.145, 0.02))


@item('dagger_curved', (0.09, 0.03, 0.5), 'Curved dagger', 210, ('dagger', 'steel'), 'steel_bright', 'a curved dagger in an etched sheath')
def dagger_curved(f: Frame) -> None:
    for k in range(4):
        z0, z1 = -0.12 + k * 0.07, -0.12 + (k + 1) * 0.07
        bar(f, 'steel_bright', (0.012 * k * k * 0.3, 0.012, z0), (0.012 * (k + 1) ** 2 * 0.3, 0.012, z1), 0.026 - 0.004 * k, 0.008, up=(0.0, 0.0, 1.0))
    box(f, 'brass', (-0.025, 0.0, -0.15), (0.025, 0.026, -0.13), bevel=0.003)
    box(f, 'leather', (-0.014, 0.0, -0.32), (0.014, 0.026, -0.15), bevel=0.003, grain=2)
    sphere(f, 'glint_violet', (0.0, 0.013, -0.325), 0.014, 6)


@item('orb_glass', (0.12, 0.14, 0.12), 'Orb of fogged glass', 330, ('orb', 'glass'), 'jar_glass', 'a glass orb on a wooden ring, something grey turning in it')
def orb_glass(f: Frame) -> None:
    revolve(f, 'oak_dark', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.045, 0.0), (0.05, 0.015), (0.035, 0.03), (0.0, 0.03)], 10 if f.detail == 0 else 6)
    sphere(f, 'jar_glass', (0.0, 0.09, 0.0), 0.06, 12)
    sphere(f, 'light_orb', (0.0, 0.09, 0.0), 0.025, 8)


@item('crystal_ball', (0.24, 0.3, 0.24), 'Crystal ball', 700, ('orb', 'divination'), 'jar_glass', 'a large crystal ball on a clawed brass stand')
def crystal_ball(f: Frame) -> None:
    for k in range(4):
        a = k * math.pi / 2 + 0.4
        bar(f, 'brass', (0.09 * math.cos(a), 0.0, 0.09 * math.sin(a)), (0.04 * math.cos(a), 0.09, 0.04 * math.sin(a)), 0.03, 0.02)
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.05, 0.0), (0.06, 0.03), (0.0, 0.04)], 8 if f.detail == 0 else 5)
    sphere(f, 'jar_glass', (0.0, 0.2, 0.0), 0.1, 14)
    sphere(f, 'crystal_violet', (0.0, 0.2, 0.0), 0.05, 8)


@item('tome_blue', (0.2, 0.06, 0.28), 'Blue tome', 160, ('book', 'tome'), 'velvet_blue', 'a thick book bound in blue cloth with brass corners')
def tome_blue(f: Frame) -> None:
    box(f, 'velvet_blue', (-0.1, 0.0, -0.14), (0.1, 0.06, 0.14), bevel=0.006, grain=2)
    box(f, 'parchment', (-0.09, 0.006, -0.13), (0.1, 0.054, 0.13), grain=2)
    for sx in (-1.0, 1.0):
        box(f, 'brass', (sx * 0.1 - 0.012 if sx > 0 else -0.1, 0.0, -0.14), (0.1 if sx > 0 else -0.088, 0.062, -0.12))


@item('tome_skin', (0.2, 0.06, 0.28), 'Tome bound in pale hide', 190, ('book', 'tome', 'dark'), 'skin_pale', 'a book bound in something pale and lightly freckled')
def tome_skin(f: Frame) -> None:
    box(f, 'skin_pale', (-0.1, 0.0, -0.14), (0.1, 0.06, 0.14), bevel=0.006, grain=2)
    box(f, 'parchment', (-0.09, 0.006, -0.13), (0.1, 0.054, 0.13), grain=2)
    box(f, 'iron', (-0.1, 0.0, -0.01), (-0.09, 0.062, 0.01))
    if f.detail == 0:
        sphere(f, 'eyeball', (0.0, 0.062, 0.0), 0.016, 6, squash=0.4)


@item('lamp_brass', (0.2, 0.18, 0.1), 'Brass lamp', 480, ('lamp', 'binding'), 'brass', 'a brass oil lamp with a stopper that is sealed with wax')
def lamp_brass(f: Frame) -> None:
    revolve(f, 'brass', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.06, 0.03), (0.055, 0.07), (0.03, 0.09), (0.0, 0.09)], 10 if f.detail == 0 else 6)
    bar(f, 'brass', (0.04, 0.07, 0.0), (0.1, 0.1, 0.0), 0.04, 0.03)
    bar(f, 'brass', (-0.05, 0.06, 0.0), (-0.09, 0.14, 0.0), 0.012, 0.012)
    bar(f, 'brass', (-0.09, 0.14, 0.0), (-0.05, 0.17, 0.0), 0.012, 0.012)
    sphere(f, 'candle_wax_old', (0.0, 0.1, 0.0), 0.018, 6)


@item('mask_pale', (0.16, 0.22, 0.14), 'Pale mask', 290, ('mask', 'wearable'), 'bone', 'a pale full-face mask with no mouth and eyes of green glass')
def mask_pale(f: Frame) -> None:
    box(f, 'bone', (-0.08, 0.0, -0.01), (0.08, 0.22, 0.01), bevel=0.012, grain=1)
    sphere(f, 'bone', (0.0, 0.11, 0.015), 0.07, 8, squash=1.4)
    for sx in (-1.0, 1.0):
        sphere(f, 'glint_green', (sx * 0.035, 0.14, 0.055), 0.012, 6)
    box(f, 'bone', (-0.01, 0.07, 0.065), (0.01, 0.13, 0.08), bevel=0.004)
    nail(f, (0.0, 0.1, 0.0))
