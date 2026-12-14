"""The cellar's furnishings that are not for sale: the altar slab and its candles, a wine rack, barrels of salt, sacks, a chain post, wall shackles, a travelling trunk, the stone
that stands loose in the wall over a stash, the oak bar of the sewer door and the lanterns on their brackets.

Importing this module registers each piece in :data:`~openglcontext_towns.heroes.furnishings_shop.SHOP_PIECES` and records its kind and tags in :data:`CELLAR_PROPS`, which is what a
game reads from the node's ``extras.prop``. A piece is drawn at three levels, standing on the floor and centred on its footprint.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, chain, massing, nail, revolve
from openglcontext_towns.heroes.furnishings_casks import cask
from openglcontext_towns.heroes.furnishings_shop import piece, sphere
from openglcontext_towns.heroes.shop.cellar_plan import Prop

__all__ = ['CELLAR_PROPS', 'cellar_piece', 'bottle_lathe']

#: What a game reads of each cellar piece: its name, kind and tags.
CELLAR_PROPS: dict[str, Prop] = {}


def cellar_piece(name: str, size: tuple[float, float, float], notes: str, *, kind: str,
                 tags: Sequence[str] = ()) -> Callable[[Callable[[Frame], None]], Callable[[Frame], None]]:
    """Register the decorated builder as the cellar piece ``name`` of the given size (width, height, depth) and ``kind``."""
    registered = piece(name, size, notes)

    def register(build: Callable[[Frame], None]) -> Callable[[Frame], None]:
        CELLAR_PROPS[name] = Prop(name, kind, tuple(tags))
        return registered(build)

    return register


def bottle_lathe(f: Frame, x: float, y: float, z: float, radius: float, height: float, glass: str, liquid: str, *, fill: float = 0.6, cork: bool = True) -> None:
    """A wine bottle of glass with a punt, shoulders and a lipped neck, filled to ``fill`` of its height with ``liquid`` and stoppered."""
    n = 10 if f.detail == 0 else 6
    r, h = radius, height
    profile = [(0.0, 0.0), (r * 0.7, 0.0), (r, h * 0.04), (r, h * 0.55), (r * 0.62, h * 0.72), (r * 0.28, h * 0.8), (r * 0.26, h * 0.96), (r * 0.32, h * 0.97), (r * 0.32, h)]
    revolve(f, glass, (x, y, z), profile, n)
    revolve(f, liquid, (x, y + 0.004, z), [(0.0, 0.0), (r * 0.9, 0.0), (r * 0.94, h * 0.04), (r * 0.94, h * fill), (0.0, h * fill)], n)
    if cork and f.detail == 0:
        revolve(f, 'oak_mid', (x, y + h - 0.004, z), [(r * 0.24, 0.0), (r * 0.24, 0.02), (0.0, 0.02)], 6)


# ------------------------------------------------------------------------------------------------ the altar


@cellar_piece('cellar_altar', (1.4, 0.95, 0.7), 'a slab of dark stone on two blocks, its top stained and cut with a shallow groove, the edge carved with a row of runes', kind='altar', tags=('ritual', 'stone'))
def cellar_altar(f: Frame) -> None:
    w, h, d = 1.4, 0.95, 0.7
    if f.detail >= 2:
        massing(f, ('cellar_slab', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    for sx in (-1.0, 1.0):
        box(f, 'cellar_slab', (sx * 0.5 - 0.18, 0.0, -d / 2 + 0.06), (sx * 0.5 + 0.18, h - 0.14, d / 2 - 0.06), bevel=0.01, grain=1)
    box(f, 'cellar_slab', (-w / 2, h - 0.14, -d / 2), (w / 2, h, d / 2), bevel=0.015, grain=0)
    box(f, 'cellar_slab', (-0.5, 0.18, -d / 2 + 0.1), (0.5, h - 0.3, d / 2 - 0.1), grain=0)
    if f.detail == 0:
        # a groove across the top with a dark stain along it, and a row of cut runes on the front edge
        f.quad('cellar_stain', (-0.5, h + 0.002, 0.04), (0.5, h + 0.002, 0.04), (0.5, h + 0.002, -0.04), (-0.5, h + 0.002, -0.04))
        f.quad('cellar_stain', (0.45, h + 0.002, 0.04), (0.56, h + 0.002, 0.2), (0.62, h + 0.002, 0.15), (0.5, h + 0.002, 0.0))
        for k in range(11):
            x = -0.55 + k * 0.11
            box(f, 'plain_dark', (x - 0.012, h - 0.1, d / 2 + 0.0), (x + 0.012, h - 0.04, d / 2 + 0.006), grain=1)
            box(f, 'plain_dark', (x - 0.03, h - 0.075, d / 2 + 0.0), (x + 0.03, h - 0.065, d / 2 + 0.006), grain=0)


@cellar_piece('cellar_candles', (0.17, 0.2, 0.16), 'three candle stubs of grey wax on a saucer, guttered, with long drips of wax down their sides', kind='candle', tags=('ritual', 'light'))
def cellar_candles(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('cellar_wax_drip', (-0.13, 0.0, -0.08), (0.13, 0.16, 0.08)))
        return
    n = 8 if f.detail == 0 else 5
    revolve(f, 'pewter', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.075, 0.0), (0.08, 0.012), (0.0, 0.012)], 12 if f.detail == 0 else 8)
    for dx, dz, hh in ((-0.07, 0.0, 0.11), (0.05, 0.03, 0.15), (0.02, -0.045, 0.07)):
        revolve(f, 'cellar_wax_drip', (dx, 0.012, dz), [(0.0, 0.0), (0.024, 0.0), (0.02, hh), (0.0, hh + 0.004)], n)
        if f.detail == 0:
            revolve(f, 'flame', (dx, 0.012 + hh, dz), [(0.0, 0.0), (0.009, 0.008), (0.004, 0.026), (0.0, 0.034)], 5)
            bar(f, 'cellar_wax_drip', (dx + 0.02, 0.012 + hh * 0.2, dz), (dx + 0.022, 0.012, dz + 0.01), 0.012, 0.008)


# ------------------------------------------------------------------------------------------------ the wine rack


@cellar_piece('cellar_wine_rack', (0.45, 1.3, 1.4), 'a diamond-latticed rack of oak against a wall with a few bottles lying in it, two shelves of straw-wrapped flasks and a lock-up cupboard', kind='rack', tags=('wine', 'storage'))
def cellar_wine_rack(f: Frame) -> None:
    w, h, d = 0.45, 1.3, 1.4
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    for sz in (-1.0, 1.0):
        box(f, 'oak_dark', (-w / 2, 0.0, sz * (d / 2 - 0.03) - 0.03), (w / 2, h, sz * (d / 2 - 0.03) + 0.03), grain=1)
    for y in (0.0, h - 0.05):
        box(f, 'oak_dark', (-w / 2, y, -d / 2), (w / 2, y + 0.05, d / 2), grain=2)
    # the lattice: two directions of slats cross the open front (toward +x), making diamonds in which the bottles lie with their necks out
    slats = 7 if f.detail == 0 else 4
    for k in range(slats):
        z0 = -d / 2 + 0.03 + k * (d - 0.06) / slats
        bar(f, 'oak_mid', (w / 2 - 0.02, 0.08, z0), (w / 2 - 0.02, h - 0.08, z0 + (d - 0.06) / slats), 0.03, 0.02)
        bar(f, 'oak_mid', (w / 2 - 0.02, 0.08, z0 + (d - 0.06) / slats), (w / 2 - 0.02, h - 0.08, z0), 0.03, 0.02)
    box(f, 'oak_weathered', (-w / 2, 0.0, -d / 2 + 0.03), (-w / 2 + 0.02, h, d / 2 - 0.03), grain=1)
    count = 7 if f.detail == 0 else 3
    for k in range(count):
        row, col = divmod(k, 4)
        y = 0.18 + row * 0.2
        z = -d / 2 + 0.2 + col * 0.33 + (0.15 if row else 0.0)
        n = 8 if f.detail == 0 else 5
        profile = [(0.0, 0.0), (0.045, 0.0), (0.045, 0.22), (0.02, 0.3), (0.02, 0.36), (0.0, 0.36)]
        revolve(f, 'jar_glass', (-0.18, y, z), profile, n, axis=(1.0, 0.0, 0.0))
        revolve(f, 'liquid_red' if k % 3 else 'liquid_amber', (-0.18, y, z), [(0.0, 0.01), (0.04, 0.01), (0.04, 0.2), (0.0, 0.21)], n, axis=(1.0, 0.0, 0.0))


# ------------------------------------------------------------------------------------------------ barrels and sacks


@cellar_piece('cellar_barrel_salt', (0.62, 0.9, 0.62), 'a tall iron-hooped barrel with its lid off, filled with coarse grey salt heaped in the middle, a wooden scoop in it', kind='barrel', tags=('salt', 'ritual', 'storage'))
def cellar_barrel_salt(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_mid', (-0.31, 0.0, -0.31), (0.31, 0.9, 0.31)))
        return
    cask(f, (0.0, 0.45, 0.0), 0.9, 0.31, 0.27, staves=12 if f.detail == 0 else 8, hoops=(0.1, 0.24), rows=4, open_top=True)
    n = 12 if f.detail == 0 else 7
    revolve(f, 'cellar_salt', (0.0, 0.76, 0.0), [(0.0, 0.1), (0.1, 0.07), (0.2, 0.03), (0.26, 0.0)], n)
    if f.detail == 0:
        bar(f, 'oak_mid', (0.05, 0.88, 0.0), (0.2, 0.7, 0.03), 0.03, 0.02)
        box(f, 'oak_mid', (0.17, 0.66, 0.0), (0.24, 0.72, 0.07), grain=0)


@cellar_piece('cellar_sacks', (1.1, 0.8, 0.75), 'a pile of five fat sacks in coarse cloth, tied at the neck with cord, the top one slumped', kind='sacks', tags=('storage',))
def cellar_sacks(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('sack', (-0.55, 0.0, -0.37), (0.55, 0.8, 0.37)))
        return
    for dx, dz, dy, r, hh in ((-0.3, -0.12, 0.0, 0.26, 0.5), (0.3, -0.1, 0.0, 0.27, 0.52), (0.0, 0.2, 0.0, 0.25, 0.46), (-0.05, -0.05, 0.4, 0.25, 0.4), (-0.3, 0.2, 0.0, 0.2, 0.34)):
        sphere(f, 'sack', (dx, dy + hh / 2.0, dz), r, 10, squash=hh / (2.0 * r))
        if f.detail == 0:
            revolve(f, 'rope_silk', (dx, dy + hh * 0.93, dz), [(0.045, 0.0), (0.05, 0.03), (0.03, 0.06)], 6)


# ------------------------------------------------------------------------------------------------ chains


@cellar_piece('cellar_chain_post', (0.3, 1.2, 0.3), 'an oak post with an iron collar and a ring, a chain with a shackle hung from the ring and a coil of the chain at its foot', kind='post', tags=('chain', 'restraint'))
def cellar_chain_post(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.15, 0.0, -0.15), (0.15, 1.2, 0.15)))
        return
    box(f, 'oak_dark', (-0.1, 0.0, -0.1), (0.1, 1.2, 0.1), bevel=0.01, grain=1)
    box(f, 'oak_weathered', (-0.14, 0.0, -0.14), (0.14, 0.12, 0.14), grain=1)
    for y in (0.35, 1.05):
        box(f, 'iron', (-0.115, y, -0.115), (0.115, y + 0.06, 0.115), grain=0)
    revolve(f, 'iron', (0.0, 0.88, 0.12), [(0.045, 0.0), (0.045, 0.012), (0.03, 0.012), (0.03, 0.0)], 10, axis=(0.0, 0.0, 1.0))
    chain(f, (0.0, 0.88, 0.14), (0.1, 0.45, 0.14))
    if f.detail == 0:
        box(f, 'iron', (0.07, 0.4, 0.12), (0.14, 0.46, 0.16), grain=0)
        for k in range(14):
            a = k * 0.55
            r = 0.1 + 0.012 * k
            nail(f, (0.1 * math.cos(a) * r * 6, 0.018, 0.1 * math.sin(a) * r * 6 + 0.05), size=0.03)


@cellar_piece('cellar_wall_shackles', (0.44, 1.06, 0.11), 'a ring set in a wall plate at head height with two chains ending in open iron shackles that hang to knee height', kind='shackles', tags=('chain', 'restraint'))
def cellar_wall_shackles(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.22, 0.0, -0.09), (0.22, 1.06, 0.02)))
        return
    box(f, 'cellar_iron_black', (-0.07, 0.94, -0.09), (0.07, 1.06, -0.06), grain=0)
    revolve(f, 'iron', (0.0, 1.0, -0.06), [(0.05, 0.0), (0.05, 0.02), (0.035, 0.02), (0.035, 0.0)], 10, axis=(0.0, 0.0, 1.0))
    for sx in (-0.16, 0.16):
        chain(f, (sx * 0.3, 0.97, -0.02), (sx, 0.12, 0.0))
        if f.detail == 0:
            for a in range(9):
                t0, t1 = math.pi * a / 9, math.pi * (a + 1) / 9
                bar(f, 'iron', (sx + 0.05 * math.cos(t0), 0.06 - 0.05 * math.sin(t0), 0.0), (sx + 0.05 * math.cos(t1), 0.06 - 0.05 * math.sin(t1), 0.0), 0.025, 0.02)
            box(f, 'iron', (sx - 0.04, 0.08, -0.02), (sx + 0.04, 0.14, 0.02), grain=0)


# ------------------------------------------------------------------------------------------------ the trunk, the loose stone, the bar and the lanterns


@cellar_piece('cellar_trunk', (0.8, 0.55, 1.2), 'a travelling trunk with a domed lid, iron straps over the lid and round the body, two locks and a carrying handle on each end', kind='trunk', tags=('locked', 'storage'))
def cellar_trunk(f: Frame) -> None:
    w, h, d = 0.8, 0.55, 1.2
    if f.detail >= 2:
        massing(f, ('leather_black', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'leather_black', (-w / 2, 0.0, -d / 2), (w / 2, 0.34, d / 2), bevel=0.012, grain=2)
    steps = 6 if f.detail == 0 else 4
    for k in range(steps):
        a0, a1 = math.pi * k / steps, math.pi * (k + 1) / steps
        x0, x1 = -w / 2 + w / 2 * (1 - math.cos(a0)), -w / 2 + w / 2 * (1 - math.cos(a1))
        y0, y1 = 0.34 + 0.21 * math.sin(a0), 0.34 + 0.21 * math.sin(a1)
        box(f, 'leather_black', (min(x0, x1), 0.34, -d / 2), (max(x0, x1), max(y0, y1), d / 2), grain=2)
    for z in (-0.4, 0.0, 0.4):
        box(f, 'iron', (-w / 2 - 0.006, 0.0, z - 0.035), (w / 2 + 0.006, 0.34, z + 0.035), grain=1)
        box(f, 'iron', (-0.2, 0.34, z - 0.035), (0.2, 0.55, z + 0.035), grain=1)
    box(f, 'iron', (-w / 2 - 0.006, 0.0, -d / 2 - 0.006), (w / 2 + 0.006, 0.05, d / 2 + 0.006), grain=0)
    if f.detail == 0:
        for z in (-0.2, 0.2):
            box(f, 'brass', (w / 2 - 0.005, 0.28, z - 0.04), (w / 2 + 0.02, 0.4, z + 0.04))
            box(f, 'plain_dark', (w / 2 + 0.019, 0.32, z - 0.004), (w / 2 + 0.023, 0.36, z + 0.004))
        for sz in (-1.0, 1.0):
            bar(f, 'iron', (-0.1, 0.22, sz * (d / 2 + 0.025)), (0.1, 0.22, sz * (d / 2 + 0.025)), 0.025, 0.03)


@cellar_piece('cellar_loose_stone', (0.42, 0.24, 0.2), 'an ashlar block that stands a finger out of the wall, a dark gap round it, mortar chipped away at the edges', kind='stash', tags=('hidden', 'wall'))
def cellar_loose_stone(f: Frame) -> None:
    w, h, d = 0.42, 0.24, 0.2
    if f.detail >= 2:
        massing(f, ('cellar_ashlar', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'cellar_ashlar', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2), bevel=0.006, grain=0)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            box(f, 'cellar_dark', (sx * (w / 2 + 0.012) - 0.01, -0.01, -d / 2), (sx * (w / 2 + 0.012) + 0.01, h + 0.01, d / 2 - 0.01), grain=1)
        box(f, 'cellar_dark', (-w / 2 - 0.01, h, -d / 2), (w / 2 + 0.01, h + 0.02, d / 2 - 0.01), grain=0)
        box(f, 'cellar_dark', (-w / 2 - 0.01, -0.02, -d / 2), (w / 2 + 0.01, 0.0, d / 2 - 0.01), grain=0)


@cellar_piece('cellar_door_bar', (0.1, 1.3, 0.1), 'a bar of oak with iron shod ends and a hand-worn middle, stood upright against the wall beside the sewer door', kind='bar', tags=('door', 'lock'))
def cellar_door_bar(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.05, 0.0, -0.05), (0.05, 1.3, 0.05)))
        return
    box(f, 'oak_dark', (-0.045, 0.0, -0.045), (0.045, 1.3, 0.045), bevel=0.008, grain=1)
    for y in (0.0, 1.24):
        box(f, 'iron', (-0.05, y, -0.05), (0.05, y + 0.06, 0.05), grain=0)
    box(f, 'oak_weathered', (-0.047, 0.5, -0.047), (0.047, 0.85, 0.047), grain=1)


@cellar_piece('cellar_wall_lantern', (0.15, 0.55, 0.31), 'an iron bracket with a curled arm from which a horn lantern hangs by a ring, its flame in the middle', kind='lantern', tags=('light',))
def cellar_wall_lantern(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.1, 0.0, -0.15), (0.1, 0.55, 0.15)))
        return
    box(f, 'cellar_iron_black', (-0.04, 0.3, -0.15), (0.04, 0.55, -0.12), grain=1)
    bar(f, 'cellar_iron_black', (0.0, 0.5, -0.135), (0.0, 0.5, 0.1), 0.03, 0.03)
    bar(f, 'cellar_iron_black', (0.0, 0.5, 0.1), (0.0, 0.43, 0.12), 0.02, 0.02)
    n = 6 if f.detail == 0 else 4
    revolve(f, 'brass', (0.0, 0.0, 0.1), [(0.0, 0.0), (0.06, 0.0), (0.07, 0.03), (0.0, 0.03)], n)
    revolve(f, 'glint_amber', (0.0, 0.03, 0.1), [(0.07, 0.0), (0.075, 0.12), (0.055, 0.22), (0.0, 0.22)], n)
    revolve(f, 'brass', (0.0, 0.25, 0.1), [(0.0, 0.0), (0.07, 0.0), (0.05, 0.06), (0.0, 0.07)], n)
    if f.detail == 0:
        for k in range(4):
            a = k * math.pi / 2 + math.pi / 4
            bar(f, 'brass', (0.07 * math.cos(a), 0.03, 0.1 + 0.07 * math.sin(a)), (0.062 * math.cos(a), 0.25, 0.1 + 0.062 * math.sin(a)), 0.008, 0.008)
