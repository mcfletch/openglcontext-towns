"""The storeroom's treasure boxes: five chests of different sizes and finishes, two kinds of wrapped parcel and a hoist.

The chests are locked containers, not items for sale: :data:`CONTAINERS` records each one's kind, finish and what it is made to keep, and a layout writes that into the node's
``extras.container`` with the item kinds it holds. The boxes are an iron-banded coffer, a flat-topped brass-cornered casket, a leather-covered chest studded in brass, an inlaid
chest of red oak, and a small plain coffer. Each has an escutcheon over a keyhole on the front, toward +z. The parcels are items (see :func:`~openglcontext_towns.heroes.furnishings_shop.item`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, chain, massing, nail, revolve
from openglcontext_towns.heroes.furnishings_shop import item, piece, sphere

__all__ = ['CONTAINERS', 'Container', 'CHEST_SIZES']


@dataclass(frozen=True)
class Container:
    """What a game reads of a locked box: its kind, its finish, and the kinds of thing it is made to keep."""

    name: str
    kind: str
    finish: str
    keeps: tuple[str, ...]


#: The width, height and depth of each chest.
CHEST_SIZES: dict[str, tuple[float, float, float]] = {
    'store_chest_iron': (0.44, 0.3, 0.3), 'store_chest_flat': (0.34, 0.16, 0.22), 'store_chest_leather': (0.4, 0.26, 0.26),
    'store_chest_inlaid': (0.36, 0.22, 0.24), 'store_coffer_small': (0.26, 0.2, 0.18),
}
#: Every locked box by name.
CONTAINERS: dict[str, Container] = {
    'store_chest_iron': Container('store_chest_iron', 'chest', 'iron-banded oak', ('ring', 'amulet', 'coin')),
    'store_chest_flat': Container('store_chest_flat', 'casket', 'brass-cornered oak', ('ring', 'amulet', 'gem')),
    'store_chest_leather': Container('store_chest_leather', 'chest', 'studded leather', ('scroll', 'book')),
    'store_chest_inlaid': Container('store_chest_inlaid', 'chest', 'inlaid red oak', ('wand', 'dagger')),
    'store_coffer_small': Container('store_coffer_small', 'coffer', 'plain oak with brass bands', ('component', 'powder')),
}


def _escutcheon(f: Frame, x: float, y: float, z: float, plate: str = 'brass') -> None:
    """A plate over a keyhole on a front face at depth ``z``: a diamond of metal with a dark slot and a round hole."""
    if f.detail >= 2:
        return
    box(f, plate, (x - 0.025, y - 0.035, z), (x + 0.025, y + 0.035, z + 0.006), bevel=0.002, grain=1)
    if f.detail == 0:
        revolve(f, 'plain_dark', (x, y + 0.012, z + 0.006), [(0.0, 0.0), (0.007, 0.0), (0.007, 0.001), (0.0, 0.001)], 6, axis=(0.0, 0.0, 1.0))
        box(f, 'plain_dark', (x - 0.0025, y - 0.02, z + 0.006), (x + 0.0025, y + 0.012, z + 0.0068), grain=1)


def _arched_lid(f: Frame, material: str, w: float, y0: float, rise: float, d: float, strips: int = 5) -> None:
    """A lid curved across its width: ``strips`` boxes along the depth whose tops follow half an ellipse ``rise`` high, from ``y0``."""
    count = strips if f.detail == 0 else max(3, strips - 2)
    for k in range(count):
        a0, a1 = math.pi * k / count, math.pi * (k + 1) / count
        x0, x1 = -w / 2 + w / 2 * (1 - math.cos(a0)), -w / 2 + w / 2 * (1 - math.cos(a1))
        top = y0 + rise * math.sin((a0 + a1) / 2.0)
        box(f, material, (x0, y0, -d / 2), (x1, top, d / 2), grain=2)


@piece('store_chest_iron', CHEST_SIZES['store_chest_iron'], 'an oak coffer with a curved lid, three iron bands round it, brass corners, an escutcheon and a hasp with a small padlock')
def store_chest_iron(f: Frame) -> None:
    w, h, d = CHEST_SIZES['store_chest_iron']
    if f.detail >= 2:
        massing(f, ('oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    body = 0.18
    box(f, 'oak_dark', (-w / 2, 0.0, -d / 2), (w / 2, body, d / 2), bevel=0.006, grain=0)
    _arched_lid(f, 'oak_dark', w, body, h - body, d)
    for x in (-0.15, 0.0, 0.15):
        box(f, 'iron', (x - 0.02, 0.0, -d / 2 - 0.004), (x + 0.02, body, d / 2 + 0.004), grain=1)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                box(f, 'brass', (sx * (w / 2 - 0.02) - 0.02, 0.0, sz * (d / 2 - 0.02) - 0.02), (sx * (w / 2 - 0.02) + 0.02, 0.045, sz * (d / 2 - 0.02) + 0.02), grain=1)
        box(f, 'iron', (0.1 - 0.02, body - 0.02, d / 2), (0.1 + 0.02, body + 0.12, d / 2 + 0.006), grain=1)
        box(f, 'steel_bright', (0.1 - 0.017, body - 0.06, d / 2 + 0.006), (0.1 + 0.017, body - 0.02, d / 2 + 0.024), bevel=0.002)
    _escutcheon(f, -0.06, 0.12, d / 2 + 0.0)


@piece('store_chest_flat', CHEST_SIZES['store_chest_flat'], 'a flat-topped casket of oak with a brass cap on each corner, brass hinges, a drop handle on the lid and a brass lock plate')
def store_chest_flat(f: Frame) -> None:
    w, h, d = CHEST_SIZES['store_chest_flat']
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, 0.1, d / 2), bevel=0.004, grain=0)
    box(f, 'oak_mid', (-w / 2 - 0.004, 0.1, -d / 2 - 0.004), (w / 2 + 0.004, h, d / 2 + 0.004), bevel=0.006, grain=0)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                box(f, 'brass', (sx * (w / 2 - 0.015) - 0.018, 0.0, sz * (d / 2 - 0.015) - 0.018), (sx * (w / 2 - 0.015) + 0.018, 0.034, sz * (d / 2 - 0.015) + 0.018), grain=1)
                box(f, 'brass', (sx * (w / 2 - 0.015) - 0.018, h - 0.034, sz * (d / 2 - 0.015) - 0.018), (sx * (w / 2 - 0.015) + 0.018, h, sz * (d / 2 - 0.015) + 0.018), grain=1)
        for x in (-0.1, 0.1):
            box(f, 'brass', (x - 0.02, 0.08, -d / 2 - 0.006), (x + 0.02, 0.14, -d / 2 + 0.004), grain=1)
        bar(f, 'brass', (-0.04, h + 0.012, 0.0), (0.04, h + 0.012, 0.0), 0.012, 0.012)
        for sx in (-0.04, 0.04):
            box(f, 'brass', (sx - 0.006, h, -0.006), (sx + 0.006, h + 0.02, 0.006), grain=1)
    _escutcheon(f, 0.0, 0.1, d / 2 + 0.004)
    box(f, 'brass', (-0.045, 0.09, d / 2 + 0.002), (0.045, 0.128, d / 2 + 0.008), grain=0)


@piece('store_chest_leather', CHEST_SIZES['store_chest_leather'], 'a chest covered in studded leather with a rounded lid, rows of brass studs, a buckled strap over the lid and an escutcheon')
def store_chest_leather(f: Frame) -> None:
    w, h, d = CHEST_SIZES['store_chest_leather']
    if f.detail >= 2:
        massing(f, ('leather_studded', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    body = 0.15
    box(f, 'leather_studded', (-w / 2, 0.0, -d / 2), (w / 2, body, d / 2), bevel=0.008, grain=0)
    _arched_lid(f, 'leather_studded', w, body, h - body, d, strips=4)
    box(f, 'brass', (-w / 2, 0.0, -d / 2 - 0.003), (w / 2, 0.016, d / 2 + 0.003), grain=0)
    box(f, 'brass', (-w / 2, body - 0.016, -d / 2 - 0.003), (w / 2, body, d / 2 + 0.003), grain=0)
    if f.detail == 0:
        for k in range(9):
            x = -w / 2 + 0.04 + k * (w - 0.08) / 8.0
            nail(f, (x, 0.08, d / 2 + 0.004), size=0.014, material='brass')
        for sx in (-0.12, 0.12):
            box(f, 'leather', (sx - 0.02, 0.02, d / 2), (sx + 0.02, h - 0.02, d / 2 + 0.004), grain=1)
        box(f, 'brass', (0.1, 0.16, d / 2 + 0.003), (0.14, 0.2, d / 2 + 0.012), grain=1)
    _escutcheon(f, 0.0, 0.1, d / 2 + 0.0, plate='brass')


@piece('store_chest_inlaid', CHEST_SIZES['store_chest_inlaid'], 'a chest of red oak with a flat lid, panels of bone and gold inlay on the front and lid, a silver escutcheon and silver corner pieces')
def store_chest_inlaid(f: Frame) -> None:
    w, h, d = CHEST_SIZES['store_chest_inlaid']
    if f.detail >= 2:
        massing(f, ('oak_red', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    box(f, 'oak_red', (-w / 2, 0.0, -d / 2), (w / 2, 0.13, d / 2), bevel=0.005, grain=0)
    box(f, 'oak_red', (-w / 2 - 0.004, 0.13, -d / 2 - 0.004), (w / 2 + 0.004, h - 0.02, d / 2 + 0.004), bevel=0.006, grain=0)
    box(f, 'oak_red', (-w / 2 + 0.03, h - 0.02, -d / 2 + 0.03), (w / 2 - 0.03, h, d / 2 - 0.03), bevel=0.004, grain=0)
    if f.detail == 0:
        for x in (-0.11, 0.11):
            box(f, 'bone', (x - 0.05, 0.03, d / 2), (x + 0.05, 0.11, d / 2 + 0.003), grain=0)
            box(f, 'gold', (x - 0.035, 0.05, d / 2 + 0.003), (x + 0.035, 0.09, d / 2 + 0.005), grain=0)
        box(f, 'bone', (-0.12, h - 0.001, -0.07), (0.12, h + 0.003, 0.07), grain=0)
        box(f, 'gold', (-0.09, h + 0.003, -0.04), (0.09, h + 0.005, 0.04), grain=0)
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                box(f, 'steel_bright', (sx * (w / 2 - 0.012) - 0.015, 0.0, sz * (d / 2 - 0.012) - 0.015), (sx * (w / 2 - 0.012) + 0.015, 0.03, sz * (d / 2 - 0.012) + 0.015), grain=1)
    _escutcheon(f, 0.0, 0.135, d / 2 + 0.0, plate='steel_bright')


@piece('store_coffer_small', CHEST_SIZES['store_coffer_small'], 'a small plain oak coffer with a curved lid, two brass bands and a brass lock plate')
def store_coffer_small(f: Frame) -> None:
    w, h, d = CHEST_SIZES['store_coffer_small']
    if f.detail >= 2:
        massing(f, ('oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2)))
        return
    body = 0.12
    box(f, 'oak_mid', (-w / 2, 0.0, -d / 2), (w / 2, body, d / 2), bevel=0.004, grain=0)
    _arched_lid(f, 'oak_mid', w, body, h - body, d, strips=4)
    for x in (-0.08, 0.08):
        box(f, 'brass', (x - 0.012, 0.0, -d / 2 - 0.003), (x + 0.012, body, d / 2 + 0.003), grain=1)
    _escutcheon(f, 0.0, 0.1, d / 2 + 0.0)


# ------------------------------------------------------------------------------------------------ parcels


@item('parcel_wrapped', (0.2, 0.1, 0.14), 'Wrapped parcel', 35, ('parcel', 'sealed'), 'parchment', 'a parcel in brown paper tied with string, closed with a blob of black wax')
def parcel_wrapped(f: Frame) -> None:
    w, h, d = 0.2, 0.1, 0.14
    box(f, 'parchment', (-w / 2, 0.0, -d / 2), (w / 2, h, d / 2), bevel=0.008, grain=0)
    if f.detail >= 1:
        return
    for x in (-0.03, 0.03):
        box(f, 'rope_silk', (x - 0.003, 0.0, -d / 2 - 0.002), (x + 0.003, h + 0.002, d / 2 + 0.002), grain=1)
    box(f, 'rope_silk', (-w / 2 - 0.002, h / 2 - 0.003, -d / 2 - 0.002), (w / 2 + 0.002, h / 2 + 0.003, d / 2 + 0.002), grain=0)
    sphere(f, 'ws_wax_black', (0.0, h + 0.002, 0.0), 0.016, 6, squash=0.4)


@item('parcel_cloth', (0.18, 0.12, 0.18), 'Bundle in black cloth', 60, ('parcel', 'cloth', 'dark'), 'ws_cloth_black', 'a bundle wrapped in black cloth and knotted at the top with a cord')
def parcel_cloth(f: Frame) -> None:
    sphere(f, 'ws_cloth_black', (0.0, 0.055, 0.0), 0.085, 10, squash=0.7)
    if f.detail >= 1:
        return
    revolve(f, 'ws_cloth_black', (0.0, 0.1, 0.0), [(0.03, 0.0), (0.02, 0.015), (0.03, 0.03), (0.0, 0.034)], 6)
    revolve(f, 'rope_silk', (0.0, 0.1, 0.0), [(0.032, 0.0), (0.032, 0.008), (0.022, 0.008)], 6)


# ------------------------------------------------------------------------------------------------ the hoist


#: Where the hoist's chain and hook hang from, in the model's frame: the pulley's axle.
HOIST_PIVOT = (0.0, 0.77, 0.0)


@piece('store_hoist', (0.12, 1.0, 0.4), 'a block and tackle hung from a ceiling beam: an iron plate bolted to the beam, a pulley in oak cheeks, a chain and a hook')
def store_hoist(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('iron', (-0.06, 0.0, -0.2), (0.06, 1.0, 0.2)))
        return
    box(f, 'cellar_iron_black', (-0.05, 0.96, -0.2), (0.05, 1.0, 0.2), grain=2)
    if f.detail == 0:
        for z in (-0.16, 0.16):
            nail(f, (0.0, 1.0, z), size=0.025)
    chain(f, (0.0, 0.96, 0.0), (0.0, 0.82, 0.0))
    box(f, 'oak_dark', (-0.05, 0.7, -0.07), (0.05, 0.84, 0.07), bevel=0.004, grain=1)
    revolve(f, 'iron', (0.0, 0.77, 0.0), [(0.0, -0.045), (0.05, -0.045), (0.05, 0.045), (0.0, 0.045)], 12 if f.detail == 0 else 8, axis=(1.0, 0.0, 0.0))
    # the chain and the hook hang from the pulley's axle, and sway there
    tackle = f.split('tackle', HOIST_PIVOT)
    chain(tackle, (0.0, 0.7, 0.0), (0.0, 0.2, 0.0))
    for a in range(8):
        t0, t1 = math.pi * 1.15 * a / 8, math.pi * 1.15 * (a + 1) / 8
        bar(tackle, 'iron', (0.0, 0.2 - 0.07 * math.sin(t0) + 0.07 * 0.0, 0.05 - 0.07 * math.cos(t0)), (0.0, 0.2 - 0.07 * math.sin(t1), 0.05 - 0.07 * math.cos(t1)), 0.018, 0.018)
