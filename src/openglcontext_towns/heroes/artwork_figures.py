"""Figures that dress the tapestries and the inn sign: stag, hound, huntsman, knight, songbird and the wyrm round a cask.

They share the drawing machinery of the beasts (:class:`~openglcontext_towns.heroes.artwork_beasts.Part` lists on a sheet 100
wide and 150 high), so ``render_beast`` rasterises them. Animals that run sideways sit within the sheet's top 110 units.
"""
from __future__ import annotations

import numpy as np

from openglcontext_towns.heroes.artwork_beasts import Beast, Part, outline, ribbon

__all__ = ['FIGURES']


def _antler(base: tuple[float, float], reach: float, spread: float) -> list[Part]:
    """A branched antler rising from ``base``: a beam bending back with three tines."""
    bx, by = base
    beam = [(bx, by), (bx - spread * 0.3, by - reach * 0.4), (bx - spread, by - reach * 0.75), (bx - spread * 1.1, by - reach)]
    parts = [ribbon('antler', beam, [2.4, 2.0, 1.6, 0.8], '', 0.9)]
    for f, tilt in ((0.35, 1.0), (0.6, 1.2), (0.85, 1.0)):
        x = bx - spread * f * 1.0
        y = by - reach * f * 0.95
        parts.append(ribbon('antler', [(x, y), (x + 3.5 * tilt, y - 5), (x + 5.5 * tilt, y - reach * 0.25)], [1.6, 1.3, 0.5], '', 0.9))
    return parts


def _stag() -> Beast:
    parts = [
        ribbon('leg', [(30, 84), (20, 94), (10, 102)], [8, 5, 3], '', 0.6),
        ribbon('leg', [(60, 84), (70, 96), (78, 104)], [7, 4, 3], '', 0.6),
        *_antler((88, 42), 34, -9),
        ribbon('tail', [(21, 72), (14, 68), (12, 62)], [5, 3, 1], '', 0.7),
        ribbon('body', [(22, 76), (40, 74), (58, 76), (70, 74)], [18, 21, 21, 16], 'fur', 0.8),
        ribbon('belly', [(30, 82), (46, 82), (60, 82)], [4, 5, 4], '', 0.85),
        ribbon('neck', [(66, 76), (76, 62), (84, 50)], [15, 11, 8], 'fur', 0.85),
        ribbon('leg', [(34, 84), (26, 98), (22, 108)], [8, 5, 3], '', 0.85),
        ribbon('leg', [(64, 84), (80, 90), (92, 96)], [7, 4, 3], '', 0.85),
        outline('head', [(82, 44), (90, 42), (99, 48), (98, 52), (88, 53), (82, 50)], True, 0.95),
        outline('ear', [(84, 43), (79, 36), (88, 40)], False, 0.95),
        outline('eye', [(88, 45), (90, 44), (91, 46), (89, 47)], True, 1.0),
        *_antler((86, 42), 30, -6),
    ]
    return Beast('stag', tuple(parts))


def _hound() -> Beast:
    parts = [
        ribbon('leg', [(26, 84), (14, 92), (4, 90)], [6, 4, 2], '', 0.6),
        ribbon('leg', [(58, 82), (68, 92), (78, 98)], [6, 4, 2], '', 0.6),
        ribbon('tail', [(22, 76), (14, 66), (10, 56)], [5, 3, 1.5], '', 0.7),
        ribbon('body', [(24, 78), (44, 74), (62, 76)], [12, 15, 13], 'fur', 0.8),
        ribbon('neck', [(60, 76), (72, 68)], [12, 10], 'fur', 0.85),
        ribbon('leg', [(30, 84), (20, 96), (10, 100)], [7, 4, 2], '', 0.85),
        ribbon('leg', [(62, 82), (76, 88), (88, 90)], [6, 4, 2], '', 0.85),
        outline('head', [(70, 64), (80, 62), (93, 68), (92, 72), (80, 73), (70, 71)], True, 0.95),
        outline('ear', [(74, 62), (70, 74), (79, 70)], True, 0.95),
        outline('eye', [(82, 65), (85, 64), (86, 66), (83, 67)], True, 1.0),
    ]
    return Beast('hound', tuple(parts))


def _horse(rider: bool) -> list[Part]:
    parts = [
        ribbon('leg', [(30, 92), (20, 104), (14, 118)], [8, 5, 4], '', 0.6),
        ribbon('leg', [(58, 92), (66, 106), (72, 120)], [8, 5, 4], '', 0.6),
        ribbon('tail', [(20, 82), (8, 92), (6, 112)], [7, 9, 4], 'fur', 0.7),
        ribbon('body', [(22, 84), (44, 82), (62, 84)], [24, 27, 24], 'fur', 0.8),
        ribbon('neck', [(60, 82), (72, 64), (80, 48)], [20, 15, 11], 'fur', 0.85),
        ribbon('leg', [(36, 94), (34, 108), (30, 122)], [8, 5, 4], '', 0.85),
        ribbon('leg', [(54, 94), (66, 106), (82, 112)], [8, 5, 4], '', 0.85),
        outline('head', [(76, 42), (86, 40), (99, 56), (96, 61), (86, 55), (78, 52)], True, 0.95),
        outline('ear', [(78, 42), (76, 33), (83, 40)], False, 0.95),
        ribbon('mane', [(68, 60), (72, 50), (78, 42)], [5, 4, 3], 'fur', 0.9),
        outline('eye', [(83, 44), (86, 43), (87, 45), (84, 46)], True, 1.0),
    ]
    return parts


def _huntsman() -> Beast:
    parts = [
        *_horse(True),
        ribbon('leg', [(50, 70), (56, 84), (54, 98)], [8, 6, 5], '', 0.9),
        outline('cloak', [(46, 54), (30, 58), (22, 76), (40, 70)], True, 0.8),
        ribbon('clothes', [(48, 74), (50, 60), (52, 48)], [12, 13, 11], '', 0.9),
        ribbon('arm', [(52, 54), (62, 50), (68, 44)], [5, 4, 4], '', 0.95),
        ribbon('horn', [(68, 44), (76, 40), (82, 34), (84, 28)], [3.2, 2.6, 2.0, 2.8], '', 1.0),
        outline('head', [(46, 36), (51, 33), (56, 37), (55, 44), (49, 45)], True, 1.0),
        outline('hat', [(44, 37), (49, 28), (57, 33), (58, 38)], False, 1.0),
    ]
    return Beast('huntsman', tuple(parts))


def _knight() -> Beast:
    parts = [
        *_horse(True),
        outline('drape', [(22, 84), (44, 80), (64, 84), (66, 100), (50, 104), (36, 96), (22, 104)], False, 0.7),
        ribbon('leg', [(52, 70), (60, 86), (60, 100)], [8, 6, 5], '', 0.9),
        ribbon('lance', [(30, 62), (60, 50), (100, 22)], [1.8, 2.2, 1.6], '', 0.95),
        ribbon('armour', [(48, 74), (50, 60), (52, 48)], [12, 14, 12], '', 0.9),
        outline('shield', [(40, 52), (52, 50), (54, 62), (46, 74), (40, 64)], True, 1.0),
        ribbon('arm', [(54, 54), (60, 54), (64, 50)], [5, 4, 4], '', 0.95),
        outline('head', [(46, 33), (52, 31), (57, 35), (57, 45), (48, 46)], True, 1.0),
        ribbon('plume', [(50, 32), (42, 24), (34, 26)], [4, 5, 2], '', 1.0),
    ]
    return Beast('knight', tuple(parts))


def _songbird() -> Beast:
    parts = [
        ribbon('tail', [(24, 78), (10, 84), (2, 92)], [8, 6, 3], '', 0.7),
        outline('body', [(22, 72), (40, 66), (60, 68), (64, 80), (50, 90), (32, 88)], True, 0.8),
        outline('wing', [(30, 74), (46, 70), (56, 78), (40, 86)], True, 0.9),
        outline('head', [(56, 62), (64, 58), (72, 62), (72, 70), (64, 74), (56, 70)], True, 0.95),
        outline('beak', [(72, 64), (80, 67), (72, 69)], False, 1.0),
        outline('eye', [(65, 63), (68, 62), (69, 65), (66, 66)], True, 1.0),
        ribbon('leg', [(42, 88), (42, 98)], [2, 2], '', 0.8),
        ribbon('leg', [(50, 88), (50, 98)], [2, 2], '', 0.8),
    ]
    return Beast('songbird', tuple(parts))


def _wyrm_cask() -> Beast:
    """A wyrm asleep: its body coiled twice about a cask, head on the cask's top, tail hanging."""
    cx, cy, radius = 50.0, 86.0, 22.0
    cask = [(cx - radius, cy - 28), (cx + radius, cy - 28), (cx + radius * 1.25, cy), (cx + radius, cy + 28), (cx - radius, cy + 28),
            (cx - radius * 1.25, cy)]
    hoops = [ribbon('hoop', [(cx - radius * 1.2, cy + dy), (cx, cy + dy + 4), (cx + radius * 1.2, cy + dy)],
                [3.0, 3.0, 3.0], '', 0.95) for dy in (-18, -2, 14)]
    back: list[Part] = []
    front: list[Part] = []
    turns = 2.5
    steps = 60
    pts = []
    for i in range(steps + 1):
        t = i / steps
        angle = t * turns * 2 * np.pi
        pts.append((cx + (radius + 4) * np.sin(angle), cy + 30 - t * 56, np.cos(angle)))
    start = 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or (pts[i][2] > 0) != (pts[start][2] > 0):
            segment = [(p[0], p[1]) for p in pts[start:i + (1 if i < len(pts) else 0)]]
            if len(segment) >= 3:
                widths = [8.5 - 3.0 * (k + start) / len(pts) for k in range(len(segment))]
                part = ribbon('body', segment[::2] if len(segment) > 7 else segment, widths[::2] if len(segment) > 7 else widths,
                          'scales', 0.8)
                (front if pts[start][2] > 0 else back).append(part)
            start = i
    tail = ribbon('tail', [(cx + 26, cy + 30), (cx + 34, cy + 40), (cx + 30, cy + 52), (cx + 40, cy + 58)], [7, 5, 3.5, 1.5], 'scales', 0.75)
    head = [
        outline('head', [(cx - 30, cy - 40), (cx - 18, cy - 46), (cx - 4, cy - 40), (cx - 2, cy - 33), (cx - 16, cy - 28), (cx - 30, cy - 31)],
           True, 0.9),
        outline('crest', [(cx - 22, cy - 46), (cx - 18, cy - 54), (cx - 12, cy - 47), (cx - 8, cy - 53), (cx - 4, cy - 42)], False, 0.9),
        ribbon('eyelid', [(cx - 14, cy - 39), (cx - 10, cy - 37), (cx - 7, cy - 39)], [1.4, 1.4, 1.0], '', 1.0),
    ]
    parts = [tail, *back, outline('cask', cask, True, 0.7), *hoops, *front,
             ribbon('neck', [(cx + 10, cy - 28), (cx - 6, cy - 40), (cx - 22, cy - 36)], [8, 8, 9], 'scales', 0.85), *head]
    return Beast('wyrm_cask', tuple(parts))


FIGURES: dict[str, Beast] = {b.name: b for b in (_stag(), _hound(), _huntsman(), _knight(), _songbird(), _wyrm_cask())}
