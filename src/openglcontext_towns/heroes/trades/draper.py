"""The draper's props: cloth shelving, cutting table, hanging rail, thread cabinet, scales, stool, measuring counter and a stepped display."""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.furnishings_base import bar, box, disc, furnishing, massing, revolve
from openglcontext_towns.heroes.trades.draper_cloth import (
    cloth_sheet,
    folded_cloth,
    over_edge_path,
    over_rail_path,
    wound_bolt,
)
from openglcontext_towns.heroes.trades.draper_tools import ELL, brass_rule, draw_shears, thread_spool
from openglcontext_towns.heroes.trades.shapes import blob, lathe, tube
from openglcontext_towns.rng import Stream

__all__ = ['PIECES', 'SHELVES', 'SHELVING_TOPS']

#: The furnishings this module registers.
PIECES: tuple[str, ...] = ('draper_shelving', 'draper_table', 'draper_rail', 'draper_cabinet', 'draper_scales', 'draper_stool', 'draper_counter',
                           'draper_display')

#: Free shelf surfaces by furnishing: each is ``(y, x0, z0, x1, z1)``, the height of the board's top and the rectangle on it that is bare.
SHELVES: dict[str, list[tuple[float, float, float, float, float]]] = {}

#: The heights of the tops of the cloth shelving's boards, bottom to top.
SHELVING_TOPS = (0.14, 0.54, 0.94, 1.34, 1.74)
_COLUMNS = ((-0.865, -0.3025), (-0.2775, 0.2775), (0.3025, 0.865))

#: What each cubby of the shelving holds, as ``(row, column)`` to a kind and its materials from the bottom up.
_CUBBIES: dict[tuple[int, int], tuple[str, tuple[str, ...]]] = {
    (0, 0): ('folds', ('cloth_woad', 'cloth_russet', 'cloth_linen')),
    (0, 1): ('bolts', ('cloth_madder', 'cloth_woad', 'cloth_lincoln_green')),
    (0, 2): ('folds', ('cloth_madder', 'cloth_undyed_wool')),
    (1, 1): ('folds', ('cloth_lincoln_green', 'cloth_weld', 'cloth_murrey')),
    (1, 2): ('bolts', ('cloth_weld', 'cloth_undyed_wool', 'cloth_russet')),
    (2, 0): ('bolts', ('cloth_stripe_red', 'cloth_check_blue', 'cloth_madder')),
    (2, 1): ('folds', ('cloth_check_green', 'cloth_stripe_ochre', 'cloth_check_blue')),
    (3, 0): ('folds', ('cloth_murrey', 'cloth_walnut')),
    (3, 1): ('bolts', ('cloth_linen', 'cloth_linen', 'cloth_undyed_wool')),
    (3, 2): ('folds', ('cloth_woad', 'cloth_madder', 'cloth_linen')),
    (4, 0): ('folds', ('cloth_grey', 'cloth_russet', 'cloth_saffron')),
    (4, 2): ('bolts', ('cloth_woad', 'cloth_lincoln_green', 'cloth_weld')),
}


def _fold_stack(f: Frame, x0: float, x1: float, y: float, z0: float, z1: float, materials: tuple[str, ...], height: float) -> None:
    """Folded cloths of ``height`` each stacked from ``y`` across ``x0`` to ``x1`` and ``z0`` to ``z1``, each turned a little on the one below."""
    for k, material in enumerate(materials):
        shift = 0.012 * ((k * 5) % 3 - 1)
        folded_cloth(f, material, (x0 + 0.02 + abs(shift), y + height * k, z0), (x1 - 0.02 - abs(shift), y + height * (k + 1), z1 + 0.5 * shift),
                     layers=2, tuck=0.42, lay=0.03 * ((k * 7) % 3 - 1), fine=False)


def _bolt_pile(f: Frame, x_mid: float, y: float, materials: tuple[str, ...]) -> None:
    """Two bolts side by side and one on them, ends toward the front (+z), on a shelf at height ``y``."""
    top_half, side = 0.065, 0.128
    for x, material, level in ((x_mid - side, materials[0], 0.0), (x_mid + side, materials[1], 0.0), (x_mid, materials[2], 0.118)):
        wound_bolt(f, material, 0.4, 0.118, top_half, fine=False, x=x, z=0.01, y=y + level + top_half, yaw=math.pi / 2)


def _shelving_frame(f: Frame) -> None:
    """The carcass of the cloth shelving: plinth, sides, boards, dividers, back, cornice and a label at each cubby."""
    bevel = 0.004
    box(f, 'oak_dark', (-0.9, 0.0, -0.25), (0.9, 0.1, 0.25), bevel=0.006, grain=0)
    for sx in (-1, 1):
        x0, x1 = (-0.9, -0.865) if sx < 0 else (0.865, 0.9)
        box(f, 'oak_mid', (x0, 0.1, -0.25), (x1, 2.17, 0.25), bevel=bevel, grain=1)
    for y in SHELVING_TOPS:
        box(f, 'oak_mid', (-0.865, y - 0.035, -0.235), (0.865, y, 0.25), bevel=bevel, grain=0)
    box(f, 'oak_mid', (-0.9, 2.14, -0.25), (0.9, 2.17, 0.25), bevel=bevel, grain=0)
    for x in (-0.29, 0.29):
        box(f, 'oak_mid', (x - 0.0125, 0.14, -0.235), (x + 0.0125, 2.14, 0.24), grain=1)
    for x0, x1 in ((-0.865, -0.29), (-0.29, 0.29), (0.29, 0.865)):
        box(f, 'oak_weathered', (x0 + 0.002, 0.1, -0.25), (x1 - 0.002, 2.14, -0.235), grain=1)
    box(f, 'oak_dark', (-0.93, 2.17, -0.26), (0.93, 2.215, 0.28), bevel=0.006, grain=0)
    box(f, 'oak_mid', (-0.915, 2.215, -0.255), (0.915, 2.26, 0.265), bevel=0.006, grain=0)
    box(f, 'oak_dark', (-0.9, 2.26, -0.25), (0.9, 2.3, 0.25), bevel=0.006, grain=0)
    if f.detail > 0:
        return
    for y in SHELVING_TOPS:
        for x0, x1 in _COLUMNS:
            xm = (x0 + x1) / 2
            f.quad('parchment', (xm - 0.04, y - 0.027, 0.2505), (xm + 0.04, y - 0.027, 0.2505), (xm + 0.04, y - 0.008, 0.2505), (xm - 0.04, y - 0.008, 0.2505))
            for dx in (-0.045, 0.045):
                disc(f, 'brass', (xm + dx, y - 0.0175, 0.2507), 0.003, 5)


@furnishing('draper_shelving', (1.86, 2.3, 0.54), 'a tall wall unit of fifteen cubbies holding folded cloth and wound bolts in many dyes, three of them bare; the back is at -z against a wall')
def draper_shelving(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.9, 0.0, -0.25), (-0.865, 2.3, 0.25)), ('oak_dark', (0.865, 0.0, -0.25), (0.9, 2.3, 0.25)),
                ('oak_mid', (-0.9, 0.0, -0.25), (0.9, 2.3, -0.235)), ('oak_mid', (-0.9, 2.14, -0.25), (0.9, 2.3, 0.25)),
                ('cloth_woad', (-0.865, 0.14, -0.2), (0.865, 0.5, 0.2)), ('cloth_madder', (-0.865, 0.94, -0.2), (0.865, 1.3, 0.2)))
        return
    _shelving_frame(f)
    for (row, col), (kind, materials) in _CUBBIES.items():
        x0, x1 = _COLUMNS[col]
        y = SHELVING_TOPS[row]
        if kind == 'folds':
            _fold_stack(f, x0, x1, y, -0.18, 0.21, materials, 0.33 / len(materials) if len(materials) > 2 else 0.15)
        else:
            _bolt_pile(f, (x0 + x1) / 2, y, materials)


SHELVES['draper_shelving'] = [(SHELVING_TOPS[row], _COLUMNS[col][0], -0.22, _COLUMNS[col][1], 0.24) for row in range(5) for col in range(3) if (row, col) not in _CUBBIES]


@furnishing('draper_table', (2.4, 0.97, 0.89), 'a long cutting table, top at 0.9 m, with a brass ell-rule let into the front edge, shears and a cut length of cloth on it, two drawers under and a shelf of cloth below; the front is +z')
def draper_table(f: Frame) -> None:
    top = 0.9
    if f.detail >= 2:
        massing(f, ('oak_mid', (-1.2, 0.84, -0.41), (1.2, 0.9, 0.41)), ('oak_dark', (-1.15, 0.0, -0.36), (-1.05, 0.84, -0.26)), ('oak_dark', (1.05, 0.0, -0.36), (1.15, 0.84, -0.26)),
                ('oak_dark', (-1.15, 0.0, 0.26), (-1.05, 0.84, 0.36)), ('oak_dark', (1.05, 0.0, 0.26), (1.15, 0.84, 0.36)), ('cloth_woad', (-0.9, 0.2, -0.28), (-0.2, 0.3, 0.28)))
        return
    box(f, 'oak_mid', (-1.2, 0.84, -0.41), (1.2, top, 0.41), bevel=0.01, grain=0)
    if f.detail == 0:
        for z in (-0.137, 0.137):
            f.quad('oak_dark', (-1.2, top + 0.0006, z - 0.002), (1.2, top + 0.0006, z - 0.002), (1.2, top + 0.0006, z + 0.002), (-1.2, top + 0.0006, z + 0.002))
    for x in (-1.1, 1.1):
        for z in (-0.33, 0.33):
            box(f, 'oak_dark', (x - 0.045, 0.0, z - 0.045), (x + 0.045, 0.84, z + 0.045), bevel=0.006, grain=1)
    for z in (-0.33, 0.33):
        box(f, 'oak_dark', (-1.1, 0.72, z - 0.02), (1.1, 0.84, z + 0.02), bevel=0.004, grain=0)
        box(f, 'oak_dark', (-1.1, 0.16, z - 0.02), (1.1, 0.2, z + 0.02), bevel=0.004, grain=0)
    for x in (-1.1, 1.1):
        box(f, 'oak_dark', (x - 0.02, 0.72, -0.33), (x + 0.02, 0.84, 0.33), bevel=0.004, grain=2)
        box(f, 'oak_dark', (x - 0.02, 0.16, -0.33), (x + 0.02, 0.2, 0.33), bevel=0.004, grain=2)
    box(f, 'oak_weathered', (-1.1, 0.2, -0.33), (1.1, 0.225, 0.33), grain=0)
    for x in (-0.52, 0.52):
        box(f, 'oak_mid', (x - 0.24, 0.74, 0.33), (x + 0.24, 0.83, 0.348), bevel=0.003, grain=0)
        if f.detail == 0:
            disc(f, 'iron', (x, 0.785, 0.3485), 0.016, 8)
            tube(f, 'iron', [np.array([x + 0.022 * math.cos(a), 0.785 + 0.022 * math.sin(a), 0.352]) for a in np.linspace(0, 2 * math.pi * 11 / 12, 12)], 0.0035, 4, closed=True)
    brass_rule(f, -1.1, top, 0.385, ELL)
    folded_cloth(f, 'cloth_woad', (-1.0, 0.225, -0.27), (-0.5, 0.31, 0.12), layers=3, tuck=0.4, fine=False)
    folded_cloth(f, 'cloth_russet', (-0.35, 0.225, -0.25), (0.15, 0.3, 0.2), layers=2, tuck=0.4, lay=0.05, fine=False)
    wound_bolt(f, 'cloth_madder', 0.6, 0.12, 0.065, fine=False, x=0.65, z=0.0, y=0.225 + 0.065, yaw=0.0)
    folded_cloth(f, 'cloth_lincoln_green', (0.1, top, -0.3), (0.55, top + 0.07, 0.02), layers=3, tuck=0.4, lay=-0.04)
    cloth_sheet(f, 'cloth_madder', over_edge_path(top + 0.0035, -0.12, 0.41, 0.36), 0.72, 1.12, facing=(0.0, 1.0, 0.0), folds=2.6, amplitude=0.02, settle=0.15, columns=14, phase=0.8)
    draw_shears(f, (-0.55, top, 0.08), 0.35)


def _post(f: Frame, x: float, height: float) -> None:
    """A turned post of the hanging rail standing on a foot at ``x``, with a ball finial."""
    profile = [(0.0, 0.0), (0.045, 0.0), (0.045, 0.04), (0.03, 0.06), (0.03, 0.12), (0.042, 0.15), (0.03, 0.2), (0.028, height - 0.2), (0.038, height - 0.16), (0.03, height - 0.12),
               (0.026, height - 0.08), (0.04, height - 0.05), (0.044, height - 0.02), (0.03, height + 0.015), (0.0, height + 0.02)]
    lathe(f, 'oak_dark', (x, 0.07, 0.0), profile, 12 if f.detail == 0 else 7, crease=50.0)
    box(f, 'oak_dark', (x - 0.04, 0.0, -0.25), (x + 0.04, 0.07, 0.25), bevel=0.008, grain=2)


@furnishing('draper_rail', (1.9, 2.04, 0.5), 'a freestanding rail of two turned posts on foot timbers with a pole at 1.85 m and a lower stretcher, five cloths hung over the pole in folds, two of them patterned')
def draper_rail(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.95, 0.0, -0.25), (-0.85, 2.04, 0.25)), ('oak_dark', (0.85, 0.0, -0.25), (0.95, 2.04, 0.25)), ('cloth_madder', (-0.8, 0.75, -0.1), (0.8, 1.87, 0.1)))
        return
    pole_y = 1.86
    for x in (-0.9, 0.9):
        _post(f, x, 1.95)
    tube(f, 'oak_mid', [np.array([-0.9, pole_y, 0.0]), np.array([0.9, pole_y, 0.0])], 0.022, 8 if f.detail == 0 else 5)
    tube(f, 'oak_mid', [np.array([-0.9, 0.32, 0.0]), np.array([0.9, 0.32, 0.0])], 0.017, 6 if f.detail == 0 else 4)
    hangings = (('cloth_madder', 1.15, 0.9, 2.0), ('cloth_stripe_red', 1.0, 0.8, 2.4), ('cloth_woad', 1.2, 1.0, 2.0), ('cloth_check_blue', 0.95, 0.75, 2.4), ('cloth_lincoln_green', 1.1, 0.95, 2.0))
    for k, (material, front, back, folds) in enumerate(hangings):
        centre = -0.68 + 0.34 * k
        path = over_rail_path(pole_y, 0.0, 0.022, front, back, steps=3)
        cloth_sheet(f, material, path, centre - 0.155, centre + 0.155, facing=(0.0, 0.0, 1.0), folds=folds, amplitude=0.035, settle=0.5, columns=12, phase=k * 1.3, hem=0.018)


def _spool_drawer(f: Frame, x: float, y: float, z: float, kind: int) -> None:
    """The contents of a drawer pulled out at ``(x, y, z)``: ``kind`` 0 spools standing, 1 flat rolls of ribbon, 2 hanks of thread."""
    if f.detail > 0 and kind != 0:
        return
    if kind == 0:
        for k, thread in enumerate(('cloth_fine_madder', 'cloth_fine_woad', 'cloth_fine_weld')):
            thread_spool(f, (x - 0.07 + 0.07 * k, y, z), thread, columns=8 if f.detail == 0 else 5)
    elif kind == 1:
        for k, dye in enumerate(('madder', 'woad', 'weld', 'lincoln_green')):
            cx, cz = x - 0.04 + 0.08 * (k % 2), z - 0.05 + 0.1 * (k // 2)
            lathe(f, 'cloth_fine_' + dye, (cx, y, cz), [(0.012, 0.0), (0.04, 0.0), (0.04, 0.03), (0.012, 0.03)], 10, crease=60.0)
    else:
        stream = Stream('draper_cabinet_hanks')
        for k, dye in enumerate(('undyed_wool', 'saffron', 'russet')):
            blob(f, 'cloth_fine_' + dye, (x - 0.07 + 0.07 * k, y + 0.03, z), (0.04, 0.028, 0.05), columns=8, rows=5, stream=stream.child(k), lump=0.2)


@furnishing('draper_cabinet', (1.04, 1.32, 0.64), 'a cabinet of twenty-eight small drawers for thread and trimmings, each with a brass pull and label holder, three of them drawn out; the front is +z')
def draper_cabinet(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.5, 0.0, -0.21), (0.5, 1.32, 0.21)), ('oak_mid', (-0.48, 0.1, 0.21), (0.48, 1.26, 0.22)), ('cloth_fine_madder', (-0.3, 0.7, 0.22), (-0.1, 0.8, 0.4)))
        return
    box(f, 'oak_dark', (-0.5, 0.08, -0.21), (0.5, 1.28, 0.21), bevel=0.004, grain=1)
    box(f, 'oak_dark', (-0.48, 0.0, -0.19), (0.48, 0.08, 0.19), bevel=0.006, grain=0)
    box(f, 'oak_mid', (-0.515, 1.28, -0.225), (0.515, 1.32, 0.235), bevel=0.006, grain=0)
    columns, rows = 4, 7
    cell_w, cell_h = 0.94 / columns, 1.16 / rows
    pulled = {(1, 4): 0, (2, 2): 1, (0, 1): 2}
    for r in range(rows):
        for c in range(columns):
            cx = -0.47 + cell_w * (c + 0.5)
            cy = 0.1 + cell_h * (r + 0.5)
            wood = 'oak_mid' if r % 2 == 0 else 'oak_red'
            hw, hh = cell_w / 2 - 0.004, cell_h / 2 - 0.004
            if (c, r) in pulled:
                pull = 0.17
                box(f, 'plain_dark', (cx - hw, cy - hh, 0.2105), (cx + hw, cy + hh, 0.2106))
                z_front = 0.21 + pull
                box(f, wood, (cx - hw, cy - hh, z_front), (cx + hw, cy + hh, z_front + 0.016), bevel=0.002, grain=0)
                box(f, 'oak_weathered', (cx - hw + 0.008, cy - hh + 0.006, 0.21), (cx + hw - 0.008, cy - hh + 0.014, z_front), grain=2)
                for sx in (-1, 1):
                    xs = cx + sx * (hw - 0.012)
                    box(f, 'oak_weathered', (xs - 0.004, cy - hh + 0.006, 0.21), (xs + 0.004, cy + hh - 0.026, z_front), grain=2)
                _spool_drawer(f, cx, cy - hh + 0.014, 0.21 + pull / 2 + 0.01, pulled[(c, r)])
                x_pull = cx
                if f.detail == 0:
                    revolve(f, 'brass', (x_pull, cy - 0.02, z_front + 0.016), [(0.0, 0.0), (0.009, 0.0), (0.007, 0.01), (0.012, 0.016), (0.0, 0.016)], 6, axis=(0, 0, 1))
                continue
            box(f, wood, (cx - hw, cy - hh, 0.21), (cx + hw, cy + hh, 0.222), grain=0)
            if f.detail > 0:
                continue
            revolve(f, 'brass', (cx, cy - 0.028, 0.222), [(0.0, 0.0), (0.007, 0.0), (0.0045, 0.008), (0.009, 0.013), (0.0, 0.013)], 6, axis=(0, 0, 1))
            box(f, 'brass', (cx - 0.04, cy + 0.016, 0.222), (cx + 0.04, cy + 0.046, 0.2255), grain=0, faces='xXyYZ')
            f.quad('parchment', (cx - 0.034, cy + 0.0205, 0.2257), (cx + 0.034, cy + 0.0205, 0.2257), (cx + 0.034, cy + 0.0415, 0.2257), (cx - 0.034, cy + 0.0415, 0.2257))
    # the pulled drawers' neighbours would hide the recesses at detail 1, so the carcass front is closed there
    if f.detail > 0:
        for (c, r) in pulled:
            cx = -0.47 + cell_w * (c + 0.5)
            cy = 0.1 + cell_h * (r + 0.5)
            box(f, 'oak_red', (cx - cell_w / 2 + 0.004, cy - cell_h / 2 + 0.004, 0.2105), (cx + cell_w / 2 - 0.004, cy + cell_h / 2 - 0.004, 0.36))


@furnishing('draper_scales', (0.48, 0.355, 0.145), "a draper's beam balance on an oak foot: brass pillar and beam, two brass pans on cords, one holding weights and the other a heap of saffron; stands on a counter")
def draper_scales(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.06, 0.0, -0.06), (0.06, 0.03, 0.06)), ('brass', (-0.01, 0.03, -0.01), (0.01, 0.33, 0.01)), ('brass', (-0.24, 0.31, -0.01), (0.24, 0.335, 0.01)),
                ('brass', (-0.24, 0.12, -0.07), (-0.1, 0.14, 0.07)), ('brass', (0.1, 0.14, -0.07), (0.24, 0.16, 0.07)))
        return
    sides = 12 if f.detail == 0 else 7
    lathe(f, 'oak_dark', (0.0, 0.0, 0.0), [(0.0, 0.0), (0.07, 0.0), (0.072, 0.012), (0.06, 0.026), (0.03, 0.03), (0.0, 0.03)], sides, crease=50.0)
    lathe(f, 'brass', (0.0, 0.03, 0.0), [(0.0, 0.0), (0.03, 0.0), (0.017, 0.014), (0.011, 0.04), (0.0095, 0.2), (0.013, 0.215), (0.0095, 0.23), (0.011, 0.265), (0.017, 0.285), (0.0, 0.29)], 8 if f.detail == 0 else 6, crease=45.0)
    tilt = 0.07
    ends = [np.array([-0.17 * math.cos(tilt), 0.318 + 0.17 * math.sin(tilt), 0.0]), np.array([0.17 * math.cos(tilt), 0.318 - 0.17 * math.sin(tilt), 0.0])]
    ends = [ends[0], ends[1]]
    bar(f, 'brass', ends[0] + np.array([-0.012, 0.0, 0.0]), ends[1] + np.array([0.012, 0.0, 0.0]), 0.011, 0.013, bevel=0.002 if f.detail == 0 else 0.0)
    if f.detail == 0:
        tube(f, 'brass', [np.array([0.0, 0.32, -0.013]), np.array([0.0, 0.32, 0.013])], 0.0105, 8)
        bar(f, 'brass', np.array([0.0, 0.318, 0.0]), np.array([0.0, 0.352, 0.0]), 0.004, 0.003)
        for end in ends:
            revolve(f, 'brass', end + np.array([0.0, 0.0, 0.0]), [(0.0, -0.005), (0.007, -0.005), (0.0045, 0.006), (0.0, 0.006)], 6)
    for index, end in enumerate(ends):
        pan_y = float(end[1]) - 0.185
        centre = np.array([end[0], pan_y, 0.0])
        lathe(f, 'brass', centre, [(0.0, 0.0), (0.04, 0.0), (0.066, 0.017), (0.07, 0.02), (0.066, 0.02), (0.04, 0.004), (0.0, 0.004)], 14 if f.detail == 0 else 8, crease=45.0)
        count = 3 if f.detail == 0 else 2
        for k in range(count):
            a = 2 * math.pi * k / count + math.pi / 2
            rim = centre + np.array([0.068 * math.cos(a), 0.02, 0.068 * math.sin(a)])
            bar(f, 'iron', end + np.array([0.0, -0.004, 0.0]), rim, 0.0028, 0.0028)
        if index == 0:
            for k, (r, h) in enumerate(((0.016, 0.012), (0.012, 0.016), (0.009, 0.011))):
                x = float(end[0]) + (-0.028 + 0.028 * k)
                lathe(f, 'brass', (x, pan_y + 0.004, 0.012 * (k % 2) - 0.006), [(0.0, 0.0), (r, 0.0), (r, h), (r * 0.6, h + 0.004), (0.0, h + 0.004)], 8 if f.detail == 0 else 5, crease=45.0)
        else:
            blob(f, 'beeswax', (float(end[0]), pan_y + 0.012, 0.0), (0.05, 0.026, 0.05), columns=9 if f.detail == 0 else 6, rows=5 if f.detail == 0 else 3, stream=Stream('draper_scales'), lump=0.16)


@furnishing('draper_stool', (0.4, 0.6, 0.4), "a draper's stool: four turned legs, a round seat with a madder cushion and a ring of rungs")
def draper_stool(f: Frame) -> None:
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.19, 0.5, -0.19), (0.19, 0.56, 0.19)), ('cloth_madder', (-0.17, 0.56, -0.17), (0.17, 0.6, 0.17)), ('oak_dark', (-0.14, 0.0, -0.14), (0.14, 0.5, 0.14)))
        return
    sides = 10 if f.detail == 0 else 6
    legs = [(0.125 * math.cos(math.pi / 4 + k * math.pi / 2), 0.125 * math.sin(math.pi / 4 + k * math.pi / 2)) for k in range(4)]
    for x, z in legs:
        profile = [(0.0, 0.0), (0.026, 0.0), (0.025, 0.04), (0.033, 0.06), (0.024, 0.1), (0.023, 0.25), (0.034, 0.3), (0.024, 0.36), (0.03, 0.44), (0.032, 0.5), (0.0, 0.5)]
        lathe(f, 'oak_dark', (x, 0.0, z), profile, sides, crease=45.0)
    for (xa, za), (xb, zb) in zip(legs, legs[1:] + legs[:1], strict=True):
        tube(f, 'oak_dark', [np.array([xa, 0.22, za]), np.array([xb, 0.22, zb])], 0.013, 5 if f.detail == 0 else 4)
    lathe(f, 'oak_dark', (0.0, 0.0, 0.0), [(0.0, 0.5), (0.17, 0.5), (0.19, 0.515), (0.19, 0.545), (0.17, 0.56), (0.0, 0.56)], 16 if f.detail == 0 else 8, crease=50.0)
    blob(f, 'cloth_madder', (0.0, 0.56, 0.0), (0.17, 0.045, 0.17), columns=14 if f.detail == 0 else 8, rows=5 if f.detail == 0 else 3, flat=0.4, base=0.559)


@furnishing('draper_counter', (2.27, 1.4, 0.62), 'a measuring counter, top at 0.95 m, a brass rule let into the front edge and a bolt of cloth on an iron pin at the left end; three drawers over three panelled cupboards; the front is +z')
def draper_counter(f: Frame) -> None:
    top = 0.95
    if f.detail >= 2:
        massing(f, ('oak_dark', (-1.1, 0.0, -0.28), (1.1, 0.9, 0.26)), ('oak_mid', (-1.12, 0.9, -0.3), (1.12, top, 0.31)), ('cloth_woad', (-0.97, top, -0.12), (-0.83, 1.3, 0.02)),
                ('iron', (-0.91, top, -0.06), (-0.89, 1.4, -0.04)))
        return
    box(f, 'oak_dark', (-1.1, 0.08, -0.28), (1.1, 0.9, 0.26), bevel=0.004, grain=1)
    box(f, 'oak_dark', (-1.08, 0.0, -0.26), (1.08, 0.08, 0.24), bevel=0.006, grain=0)
    box(f, 'oak_mid', (-1.12, 0.9, -0.3), (1.12, top, 0.31), bevel=0.01, grain=0)
    for x in (-1.1, -0.38, 0.38, 1.1):
        box(f, 'oak_dark', (x - 0.035 if x < 1.0 else x - 0.06, 0.08, 0.26), (x + 0.06 if x < 1.0 else x + 0.035, 0.9, 0.29), bevel=0.004, grain=1)
    box(f, 'oak_dark', (-1.1, 0.76, 0.26), (1.1, 0.79, 0.29), bevel=0.004, grain=0)
    for x in (-0.74, 0.0, 0.74):
        box(f, 'oak_mid', (x - 0.3, 0.1, 0.262), (x + 0.3, 0.74, 0.282), bevel=0.01, grain=1)
        box(f, 'oak_red', (x - 0.24, 0.17, 0.282), (x + 0.24, 0.67, 0.292), bevel=0.01, grain=1)
        box(f, 'oak_mid', (x - 0.3, 0.8, 0.262), (x + 0.3, 0.89, 0.282), bevel=0.003, grain=0)
        if f.detail == 0:
            revolve(f, 'brass', (x, 0.845, 0.282), [(0.0, 0.0), (0.012, 0.0), (0.008, 0.012), (0.014, 0.02), (0.0, 0.02)], 8, axis=(0, 0, 1))
            revolve(f, 'brass', (x + 0.24 if x < 0.5 else x - 0.24, 0.45, 0.292), [(0.0, 0.0), (0.011, 0.0), (0.007, 0.01), (0.012, 0.017), (0.0, 0.017)], 8, axis=(0, 0, 1))
    brass_rule(f, -0.8, top, 0.285, 1.6)
    # the bolt on its pin: an oak block, an iron pin through a narrow bolt of cloth, a cord
    box(f, 'oak_dark', (-0.99, top, -0.15), (-0.81, top + 0.04, 0.03), bevel=0.005, grain=0)
    lathe(f, 'iron', (-0.9, top + 0.04, -0.06), [(0.0, 0.0), (0.012, 0.0), (0.009, 0.015), (0.008, 0.33), (0.004, 0.37), (0.0, 0.4)], 6 if f.detail == 0 else 4, crease=60.0)
    lathe(f, 'cloth_woad', (-0.9, top + 0.045, -0.06), [(0.026, 0.0), (0.078, 0.0), (0.078, 0.3), (0.026, 0.3)], 16 if f.detail == 0 else 8, crease=60.0)
    if f.detail == 0:
        tube(f, 'hemp', [np.array([-0.9 + 0.0805 * math.cos(a), top + 0.2, -0.06 + 0.0805 * math.sin(a)]) for a in np.linspace(0, 2 * math.pi * 15 / 16, 16)], 0.003, 4, closed=True)
    wound_bolt(f, 'cloth_madder', 0.5, 0.11, 0.06, fine=False, x=0.45, z=-0.05, y=top + 0.06, yaw=0.0)
    draw_shears(f, (-0.1, top, -0.08), -0.3)


@furnishing('draper_display', (1.46, 1.06, 0.9), 'a stepped display table in three tiers, the front tier at 0.45 m and the back at 0.95 m, a row of folded cloths on each; the back is at -z')
def draper_display(f: Frame) -> None:
    tiers = ((0.45, 0.14, 0.45), (0.7, -0.12, 0.14), (0.95, -0.45, -0.12))
    if f.detail >= 2:
        massing(f, ('oak_dark', (-0.7, 0.0, 0.14), (0.7, 0.45, 0.45)), ('oak_dark', (-0.7, 0.0, -0.12), (0.7, 0.7, 0.14)), ('oak_dark', (-0.7, 0.0, -0.45), (0.7, 0.95, -0.12)),
                ('cloth_woad', (-0.6, 0.45, 0.2), (0.6, 0.6, 0.4)), ('cloth_madder', (-0.6, 0.95, -0.4), (0.6, 1.0, -0.18)))
        return
    palette = (('cloth_madder', 'cloth_woad', 'cloth_weld', 'cloth_lincoln_green'), ('cloth_russet', 'cloth_linen', 'cloth_murrey', 'cloth_undyed_wool'),
               ('cloth_check_blue', 'cloth_stripe_red', 'cloth_check_green', 'cloth_stripe_ochre'))
    for index, (height, z0, z1) in enumerate(tiers):
        box(f, 'oak_mid', (-0.7, height - 0.04, z0), (0.7, height, z1), bevel=0.006, grain=0)
        box(f, 'oak_dark', (-0.68, 0.0, z0 + 0.01), (0.68, height - 0.04, z1 - 0.01), bevel=0.004, grain=1)
        if f.detail == 0:
            for x in (-0.36, 0.0, 0.36):
                box(f, 'oak_mid', (x - 0.14, 0.05, z1 - 0.012), (x + 0.14, height - 0.08, z1), bevel=0.006, grain=1)
        run = (z1 - z0) - 0.06
        for k, material in enumerate(palette[index]):
            x0 = -0.66 + k * 0.33
            rise = 0.09 + 0.02 * ((k + index) % 2)
            folded_cloth(f, material, (x0, height, z0 + 0.03), (x0 + 0.3, height + rise, z0 + 0.03 + run), layers=2, tuck=0.42, lay=0.03 * ((k + index) % 3 - 1), fine=False)
            if index == 1 and k % 2 == 0:
                folded_cloth(f, palette[2][k], (x0 + 0.01, height + rise, z0 + 0.04), (x0 + 0.29, height + rise + 0.07, z0 + 0.02 + run), layers=2, tuck=0.42, fine=False)
    for x in (-0.7, 0.7):
        box(f, 'oak_dark', (x - 0.03 if x < 0 else x - 0.03, 0.0, -0.45), (x + 0.03, 0.95, -0.4), bevel=0.004, grain=1)
