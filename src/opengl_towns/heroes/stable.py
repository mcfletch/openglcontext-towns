"""The stable of the Wyvern's Nest: two stalls, a tack nook and a hayloft under thatch, interior drawn.

The building is 9.6 m long and 5 m deep inside a fieldstone footing 1.3 m high, with a timber frame and plaster above it,
a thatched roof at 44 degrees, a raised gable over the hay door, and plank half-doors to the two stalls with their top
leaves open. The interior is drawn at detail 0 and 1 for the camera that looks through the doors: stall partitions,
mangers, straw, harness, a saddle, and the hay stacked in the loft.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np

from opengl_towns.frame import Frame, Weathering
from opengl_towns.heroes.grounds import (
    SEED,
    Stamps,
    cylinder_solid,
    disc_solid,
    oriented_box,
    tone,
)
from opengl_towns.parts import EYE, beam, gable_infill, gable_roof
from opengl_towns.rng import Stream

__all__ = ['build_stable']

UP = np.array([0.0, 1.0, 0.0])
#: Half the length and depth of the walls, the height of the stone footing and of the eaves, and the roof's pitch in degrees.
HALF_X, HALF_Z = 4.8, 2.5
STONE, EAVE, PITCH = 1.3, 2.55, 44.0
#: The stall doors: (centre, width); the tack door; the raised gable over the hay door (x from, x to); the partitions between bays.
STALLS = ((-3.3, 1.2), (-0.3, 1.2))
TACK = (2.5, 0.95)
DORMER = (0.1, 1.9)
PARTITIONS = (-1.8, 1.2)
DOOR_TOP = 2.05
LOFT = 2.6
RIDGE = (HALF_Z) * math.tan(math.radians(PITCH))


def _cells(x0: float, x1: float, y0: float, y1: float, openings: Sequence[tuple[float, float, float, float]]) -> Iterator[tuple[float, float, float, float]]:
    """The rectangles of a wall between ``x0`` and ``x1``, ``y0`` and ``y1`` that lie outside every opening ``(xa, xb, ya, yb)``."""
    xs = sorted({x0, x1, *(o[0] for o in openings if x0 < o[0] < x1), *(o[1] for o in openings if x0 < o[1] < x1)})
    ys = sorted({y0, y1, *(o[2] for o in openings if y0 < o[2] < y1), *(o[3] for o in openings if y0 < o[3] < y1)})
    for xa, xb in zip(xs, xs[1:]):
        for ya, yb in zip(ys, ys[1:]):
            cx, cy = (xa + xb) / 2, (ya + yb) / 2
            if not any(o[0] < cx < o[1] and o[2] < cy < o[3] for o in openings):
                yield xa, xb, ya, yb


def _openings() -> list[tuple[float, float, float, float]]:
    doors = [(c - w / 2, c + w / 2, 0.0, DOOR_TOP) for c, w in (*STALLS, TACK)]
    return doors


def _stone_wall(frame: Frame, along_x: bool, fixed: float, thick: float, a0: float, a1: float, openings: Sequence[tuple[float, float, float, float]],
                stream: Stream, outward: float = 1.0) -> None:
    """A fieldstone footing: boxes between the openings, the lowest course stained dark by splashing and damp."""
    detail = frame.detail
    for k, (xa, xb, ya, yb) in enumerate(_cells(a0, a1, 0.0, STONE, openings)):
        for lo, hi, stain in ((ya, min(yb, 0.45), 0.55), (max(ya, 0.45), yb, 1.0)):
            if hi - lo < 0.01:
                continue
            if detail == 0 or stain == 1.0:
                s = stream.child('stone', k, int(lo * 10))
                c = tone(s, 0.85, 1.0)
                shade = tuple(v * stain for v in c) if stain < 1.0 else c
                if along_x:
                    frame.box('fieldstone', np.array([xa, lo, fixed - thick / 2]), EYE, (xb - xa, hi - lo, thick), long_axis=None, color=shade)
                else:
                    frame.box('fieldstone', np.array([fixed - thick / 2, lo, xa]), EYE, (thick, hi - lo, xb - xa), long_axis=None, color=shade)
    if detail == 0:
        # quoins and boulders that stand out from the face
        rng = stream.child('boulders')
        for k in range(14 if along_x else 8):
            s = rng.child(k)
            a = s.uniform(a0 + 0.2, a1 - 0.2)
            if any(o[0] - 0.2 < a < o[1] + 0.2 for o in openings if along_x):
                continue
            side = outward
            position = (a, s.uniform(0.15, 1.1), fixed + side * thick / 2) if along_x else (fixed + side * thick / 2, s.uniform(0.15, 1.1), a)
            r = s.uniform(0.1, 0.19)
            with Stamps(frame) as st:
                st.ball('fieldstone', position, (r, r * 0.65, r), sides=7, rings=4, yaw=s.uniform(0, 6), colour=tone(s, 0.75, 1.0))


def _timber_wall(frame: Frame, along_x: bool, fixed: float, a0: float, a1: float, openings: Sequence[tuple[float, float, float, float]],
                 stream: Stream, *, outward: float) -> None:
    """The timber frame and plaster above the footing, up to the eaves, with posts, a sill, a head plate and braces."""
    detail = frame.detail
    face = fixed - outward * 0.1                                  # the plaster's outer face, set back of the timbers
    for k, (xa, xb, ya, yb) in enumerate(_cells(a0, a1, STONE, EAVE, openings)):
        tint = tone(stream.child('plaster', k), 0.8, 1.0)
        low = face - 0.1 if outward > 0 else face
        if along_x:
            frame.box('plaster_smoked', np.array([xa, ya, low]), EYE, (xb - xa, yb - ya, 0.1), color=tint)
        else:
            frame.box('plaster_smoked', np.array([low, ya, xa]), EYE, (0.1, yb - ya, xb - xa), color=tint)
    if detail == 2:
        return

    def member(a: float, b: float, y0: float, y1: float, material: str = 'oak_dark') -> None:
        """A timber from ``a`` to ``b`` along the wall, from height ``y0`` to ``y1``."""
        low = fixed - 0.2 if outward > 0 else fixed
        long_axis = (0 if along_x else 2) if b - a > y1 - y0 else 1
        if along_x:
            frame.box(material, np.array([a, y0, low]), EYE, (b - a, y1 - y0, 0.2), long_axis=long_axis)
        else:
            frame.box(material, np.array([low, y0, a]), EYE, (0.2, y1 - y0, b - a), long_axis=long_axis)

    member(a0, a1, EAVE - 0.2, EAVE)
    for xa, xb, _ya, _yb in _cells(a0, a1, STONE, STONE + 0.2, openings):
        member(xa, xb, STONE, STONE + 0.2)
    for o in openings:
        if a0 <= o[0] <= a1:
            member(o[0] - 0.12, o[0], 0.0, EAVE)
            member(o[1], o[1] + 0.12, 0.0, EAVE)
            member(o[0] - 0.12, o[1] + 0.12, o[3], o[3] + 0.2)
    for post in (a0, a1 - 0.22):
        member(post, post + 0.22, 0.0, EAVE)
    if detail == 0:
        spans = sorted({a0, a1, *(o[0] - 0.12 for o in openings), *(o[1] + 0.12 for o in openings)})
        spans = [v for v in spans if a0 <= v <= a1]
        for lo, hi in zip(spans, spans[1:]):
            if hi - lo < 0.9:
                continue
            count = max(1, round((hi - lo) / 1.3)) - 1
            for k in range(1, count + 1):
                x = lo + (hi - lo) * k / (count + 1)
                if not any(o[0] - 0.2 < x < o[1] + 0.2 for o in openings):
                    member(x - 0.07, x + 0.07, STONE, EAVE - 0.2)


def _hardware(frame: Frame, hinge: np.ndarray, along: np.ndarray, y: float, length: float) -> None:
    """An iron strap hinge from ``hinge`` along the leaf, with its pin."""
    out = np.array([along[2], 0.0, -along[0]])
    yaw = math.atan2(-along[2], along[0])
    oriented_box(frame, 'iron', hinge + along * length / 2 + out * 0.03 + UP * y, (length, 0.07, 0.012), yaw)
    oriented_box(frame, 'iron', hinge + out * 0.02 + UP * (y - 0.01), (0.04, 0.09, 0.04), yaw)


def _plank_leaf(frame: Frame, base: np.ndarray, yaw: float, width: float, y0: float, y1: float, stream: Stream, *, bow: float = 0.0,
                thick: float = 0.045) -> None:
    """A leaf of vertical planks standing on ``base`` (the middle of its lower edge) turned ``yaw``: boards a little bowed and uneven."""
    axes = yaw_axes_local(yaw)
    count = max(3, round(width / 0.15))
    w = width / count
    for k in range(count):
        s = stream.child('board', k)
        offset = -width / 2 + k * w
        bend = bow * math.sin(math.pi * (k + 0.5) / count) + s.uniform(-0.006, 0.006)
        origin = base + axes[0] * offset + axes[2] * (bend - thick / 2) + UP * (y0 + s.uniform(0.0, 0.01))
        frame.box('door_oak', origin, axes, (w - 0.006, y1 - y0 - s.uniform(0.0, 0.015), thick), long_axis=1, color=tone(s, 0.8, 1.0))


def yaw_axes_local(yaw: float) -> np.ndarray:
    """The rows (along, up, out) of a box turned ``yaw`` radians about +y."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _half_door(frame: Frame, c: float, w: float, stream: Stream, *, ajar: bool = False) -> None:
    """A stall's divided door: a shut lower leaf, an upper leaf swung open out from its hinge, iron hinges and a latch, a worn threshold."""
    detail = frame.detail
    z = HALF_Z - 0.18
    left = c - w / 2
    _plank_leaf(frame, np.array([c, 0.0, z]), 0.0, w, 0.04, 1.0, stream.child('low'), bow=0.012)
    frame.box('oak_dark', np.array([left, 0.98, z - 0.04]), EYE, (w, 0.08, 0.09), long_axis=0)
    swing = math.radians(58.0 if not ajar else 42.0)
    along = np.array([math.cos(swing), 0.0, math.sin(swing)])
    hinge = np.array([left, 0.0, z])
    yaw = -swing
    base = hinge + along * w / 2
    _plank_leaf(frame, base, yaw, w, 1.06, DOOR_TOP - 0.02, stream.child('top'), bow=0.01)
    if detail == 0:
        for y in (1.2, 1.88):
            _hardware(frame, hinge + np.array([0.0, 0.0, 0.0]), along, y, w * 0.55)
        # the lower leaf's straps, a latch, and a pale patch where hands have rubbed the boards
        for y in (0.2, 0.8):
            frame.box('iron', np.array([left + 0.02, y, z + 0.045]), EYE, (w * 0.5, 0.07, 0.012))
        frame.box('iron', np.array([left + w - 0.22, 0.88, z + 0.05]), EYE, (0.2, 0.035, 0.02))
        frame.box('iron', np.array([left + w - 0.08, 0.86, z + 0.045]), EYE, (0.06, 0.09, 0.03))
        frame.box('oak_mid', np.array([left + w - 0.42, 0.7, z + 0.024]), EYE, (0.34, 0.26, 0.004), color=(0.95, 0.9, 0.85))
        frame.box('oak_mid', np.array([left + w - 0.3, 0.2, z + 0.024]), EYE, (0.28, 0.2, 0.004), color=(0.8, 0.75, 0.7))
        # the threshold: a stone slab dished by hooves
        frame.box('stone_step', np.array([left - 0.1, 0.0, HALF_Z - 0.3]), EYE, (w + 0.2, 0.1, 0.62), color=(0.85, 0.85, 0.85))
        frame.box('stone_dark', np.array([left + 0.12, 0.098, HALF_Z - 0.12]), EYE, (w - 0.24, 0.006, 0.34), faces='Y', color=(0.75, 0.75, 0.75))
    else:
        frame.box('stone_step', np.array([left - 0.1, 0.0, HALF_Z - 0.3]), EYE, (w + 0.2, 0.1, 0.62))


def _tack_door(frame: Frame, c: float, w: float, stream: Stream) -> None:
    """A single plank door to the tack nook, ajar."""
    z = HALF_Z - 0.2
    left = c - w / 2
    swing = math.radians(40.0)
    along = np.array([math.cos(swing), 0.0, math.sin(swing)])
    hinge = np.array([left, 0.0, z])
    _plank_leaf(frame, hinge + along * w / 2, -swing, w, 0.04, DOOR_TOP - 0.02, stream, bow=0.014)
    if frame.detail == 0:
        for y in (0.3, 1.0, 1.7):
            _hardware(frame, hinge, along, y, w * 0.7)
        oriented_box(frame, 'oak_dark', hinge + along * (w - 0.15) + UP * 1.0, (0.18, 0.04, 0.03), -swing)
    frame.box('stone_step', np.array([left - 0.1, 0.0, HALF_Z - 0.3]), EYE, (w + 0.2, 0.1, 0.55))


def _walls(frame: Frame, stream: Stream) -> None:
    openings = _openings()
    _stone_wall(frame, True, HALF_Z - 0.25, 0.5, -HALF_X, HALF_X, openings, stream.child('front'), 1.0)
    _timber_wall(frame, True, HALF_Z, -HALF_X, HALF_X, openings, stream.child('front-t'), outward=1.0)
    _stone_wall(frame, True, -HALF_Z + 0.25, 0.5, -HALF_X, HALF_X, [], stream.child('back'), -1.0)
    _timber_wall(frame, True, -HALF_Z, -HALF_X, HALF_X, [], stream.child('back-t'), outward=-1.0)
    for side in (-1, 1):
        x = side * (HALF_X - 0.25)
        _stone_wall(frame, False, x, 0.5, -HALF_Z, HALF_Z, [], stream.child('side', side), float(side))
        _timber_wall(frame, False, side * HALF_X if side > 0 else side * HALF_X, -HALF_Z, HALF_Z, [], stream.child('side-t', side), outward=float(side))
    for end in (False, True):
        gable_infill(frame, plaster='plaster_smoked', timber='oak_dark', x0=-HALF_X, x1=HALF_X, z_back=-HALF_Z, z_front=HALF_Z, y_eave=EAVE,
                     ridge_axis='x', pitch=PITCH, front=end, stream=stream.child('gable', int(end)), framed=frame.detail < 2)
        if frame.detail < 2:
            x = (HALF_X - 0.03) * (1.0 if end else -1.0)
            pts = [(x, EAVE, -HALF_Z), (x, EAVE, HALF_Z), (x, EAVE + RIDGE, 0.0)]
            frame.polygon('plaster_smoked', pts, u_axis=np.array([0.0, 0.0, 1.0]))
            frame.polygon('plaster_smoked', pts[::-1], u_axis=np.array([0.0, 0.0, 1.0]))


def _underside_dormer(frame: Frame, x0: float, x1: float, zf: float, z_hit: float, top: float) -> None:
    """The inner faces of the raised gable's thatch."""
    if frame.detail == 2:
        return
    tanp = math.tan(math.radians(PITCH))
    peak = top + (x1 - x0) / 2 * tanp
    cx = (x0 + x1) / 2
    for a, b in ((x0 - 0.2, cx), (x1 + 0.2, cx)):
        d = 0.17
        p = [(a, top - 0.2 * tanp - d, zf + 0.2), (a, top - 0.2 * tanp - d, -0.05), (b, peak - d, -0.05), (b, peak - d, zf + 0.2)]
        frame.quad('thatch_edge', *p, cell=1.0)
        frame.quad('thatch_edge', p[1], p[0], p[3], p[2], cell=1.0)


def _dormer_door(frame: Frame, stream: Stream) -> None:
    """The raised gable over the hay door: its front wall, cheeks, a pair of open plank leaves, a hoist beam and a pulley."""
    detail = frame.detail
    x0, x1 = DORMER
    zf = HALF_Z
    top = 3.95
    opening = [(x0 + 0.3, x1 - 0.3, LOFT + 0.05, top - 0.1)]
    for xa, xb, ya, yb in _cells(x0, x1, EAVE, top, opening):
        frame.box('plaster_smoked', np.array([xa, ya, zf - 0.14]), EYE, (xb - xa, yb - ya, 0.12), color=tone(stream, 0.8, 1.0))
    tanp = math.tan(math.radians(PITCH))
    z_hit = zf - (top - EAVE) / tanp
    for xs, side in ((x0, 1.0), (x1, -1.0)):
        pts = [(xs, EAVE, zf), (xs, top, zf), (xs, top, z_hit)]
        frame.polygon('oak_weathered', pts if side < 0 else pts[::-1], u_axis=np.array([0.0, 0.0, 1.0]))
        frame.polygon('oak_weathered', pts[::-1] if side < 0 else pts, u_axis=np.array([0.0, 0.0, 1.0]))
    gable_roof(frame, tile='thatch_gold', edge='thatch_edge', x0=x0, x1=x1, z_back=-0.05, z_front=zf, y_eave=top, ridge_axis='z', pitch=PITCH,
               eave_over=0.2, gable_over=0.18, thick=0.2, ridge_cap='thatch_gold_ridge', cell=0.5)
    _underside_dormer(frame, x0, x1, zf, z_hit, top)
    half = (x1 - x0) / 2
    cx = (x0 + x1) / 2
    peak = top + half * tanp
    frame.polygon('plaster_smoked', [(x0, top, zf - 0.02), (x1, top, zf - 0.02), (cx, peak, zf - 0.02)], u_axis=np.array([1.0, 0.0, 0.0]))
    for xs in (x0 + 0.3, x1 - 0.3):
        frame.box('oak_dark', np.array([xs - 0.09, LOFT, zf - 0.17]), EYE, (0.18, top - LOFT, 0.2), long_axis=1)
    frame.box('oak_dark', np.array([x0 + 0.2, top - 0.2, zf - 0.17]), EYE, (x1 - x0 - 0.4, 0.2, 0.2), long_axis=0)
    frame.box('oak_dark', np.array([x0 + 0.3, LOFT - 0.0, zf - 0.17]), EYE, (x1 - x0 - 0.6, 0.12, 0.2), long_axis=0)
    # two plank leaves thrown back against the wall
    for side, x in ((-1.0, x0 + 0.32), (1.0, x1 - 0.32)):
        hinge = np.array([x, 0.0, zf - 0.04])
        leaf_w = (x1 - x0 - 0.6) / 2
        direction = np.array([-side * math.cos(math.radians(70.0)), 0.0, math.sin(math.radians(70.0))])
        yaw = math.atan2(-direction[2], direction[0])
        _plank_leaf(frame, hinge + direction * leaf_w / 2, yaw, leaf_w, LOFT + 0.1, top - 0.12, stream.child('hay', int(side)), bow=0.008)
    if detail == 0:
        beam(frame, 'oak_dark', np.array([cx, peak - 0.25, zf - 0.6]), np.array([cx, peak - 0.25, zf + 0.62]), 0.14, 0.14, UP)
        beam(frame, 'oak_dark', np.array([cx, peak - 0.45, zf + 0.0]), np.array([cx, peak - 0.28, zf + 0.5]), 0.09, 0.09, UP)
        with Stamps(frame) as st:
            st.add('iron', cylinder_solid(12, 1.0, 'both', False), (cx, peak - 0.34, zf + 0.62 - 0.06), scale=(0.11, 0.05, 0.11), axis=(1.0, 0.0, 0.0))
            st.rod('iron', (cx + 0.06, peak - 0.34, zf + 0.56), (cx + 0.06, peak - 1.4, zf + 0.56), 0.008, sides=4, caps='none')
            st.rod('iron', (cx + 0.06, peak - 1.4, zf + 0.56), (cx + 0.06, peak - 1.55, zf + 0.56), 0.03, 0.012, sides=6)
            st.add('sack', cylinder_solid(8, 0.8, 'both', True), (cx + 0.06, peak - 2.3, zf + 0.5), scale=(0.17, 0.4, 0.14), colour=(0.9, 0.9, 0.85))
            st.rod('sack', (cx + 0.06, peak - 1.9, zf + 0.5), (cx + 0.06, peak - 1.55, zf + 0.56), 0.008, sides=4, caps='none')
    else:
        beam(frame, 'oak_dark', np.array([cx, peak - 0.25, zf - 0.2]), np.array([cx, peak - 0.25, zf + 0.62]), 0.16, 0.16, UP)


def _underside(frame: Frame, x0: float, x1: float, drop: float, front: bool = True) -> None:
    """The inner face of the thatch between ``x0`` and ``x1``, seen from the loft; the outer faces are single-sided."""
    tanp = math.tan(math.radians(PITCH))
    zo, ye, top = HALF_Z + 0.25, EAVE - 0.25 * tanp - drop, EAVE + RIDGE - drop
    slopes = [((x1, ye, -zo), (x0, ye, -zo), (x0, top, 0.0), (x1, top, 0.0))]
    if front:
        slopes.append(((x0, ye, zo), (x1, ye, zo), (x1, top, 0.0), (x0, top, 0.0)))
    for p in slopes:
        frame.quad('thatch_edge', *p, cell=1.0)
        frame.quad('thatch_edge', p[1], p[0], p[3], p[2], cell=1.0)


def _roof(frame: Frame, stream: Stream) -> None:
    """The thatch: a slope each side of the raised gable, the back slope behind it, a roll of thatch along the ridge, and sag."""
    detail = frame.detail
    thick = 0.3 if detail < 2 else 0.2
    tanp = math.tan(math.radians(PITCH))
    for a, b in ((-5.0, DORMER[0]), (DORMER[1], 5.0)):
        gable_roof(frame, tile='thatch_gold', edge='thatch_edge', x0=a, x1=b, z_back=-HALF_Z, z_front=HALF_Z, y_eave=EAVE, ridge_axis='x', pitch=PITCH,
                   eave_over=0.25, gable_over=0.0, thick=thick, ridge_cap='thatch_gold_ridge', cell=0.5)
    a, b = DORMER
    zo, ye, top = HALF_Z + 0.25, EAVE - 0.25 * tanp, EAVE + RIDGE
    frame.quad('thatch_gold', (b, ye, -zo), (a, ye, -zo), (a, top, 0.0), (b, top, 0.0), cell=0.5)
    frame.quad('thatch_edge', (b, ye - thick, -zo), (a, ye - thick, -zo), (a, ye, -zo), (b, ye, -zo), cell=0.5)
    if detail < 2:
        _underside(frame, -5.0, a, thick - 0.03)
        _underside(frame, b, 5.0, thick - 0.03)
        _underside(frame, a, b, thick - 0.03, front=False)
    with Stamps(frame) as st:
        sides = 10 if detail == 0 else 6
        st.rod('thatch_gold_ridge', (-5.08, top + 0.05, 0.0), (5.08, top + 0.05, 0.0), 0.2, 0.2, sides=sides, caps='both', smooth=True)
        if detail == 0:
            rng = stream.child('spars')
            for k in range(17):
                x = -4.8 + k * 0.6 + rng.child(k).uniform(-0.05, 0.05)
                for side in (-1.0, 1.0):
                    st.rod('oak_mid', (x, top + 0.22, side * 0.05), (x + 0.1, top - 0.22, side * 0.5), 0.011, sides=3, caps='none', colour=(0.8, 0.8, 0.8))
    weathering = frame.weathering
    if weathering is not None:
        weathering.set_roof(0.14, EAVE, top, (-5.0, 5.0), 0)


def _plank_run(frame: Frame, x0: float, x1: float, y: float, z0: float, z1: float, material: str = 'oak_dark', thick: float = 0.06) -> None:
    frame.box(material, np.array([x0, y, z0]), EYE, (x1 - x0, thick, z1 - z0), long_axis=2)


def _straw(frame: Frame, st: Stamps, x0: float, x1: float, z0: float, z1: float, stream: Stream, count: int) -> None:
    """Straw bedding: loose sheets lying on the floor and low piles heaped toward the corners."""
    detail = frame.detail
    for k in range(count):
        s = stream.child('straw', k)
        x, z = s.uniform(x0, x1), s.uniform(z0, z1)
        size = s.uniform(0.3, 0.6)
        yaw = s.uniform(0.0, 3.14)
        c, d = math.cos(yaw), math.sin(yaw)
        frame.quad('hay', (x - c * size, 0.045 + 0.0005 * k, z + d * size * 0.25), (x + c * size, 0.045 + 0.0005 * k, z - d * size * 0.25),
                   (x + c * size - d * 0.2, 0.045 + 0.0005 * k, z - d * size * 0.25 - c * 0.2), (x - c * size - d * 0.2, 0.045 + 0.0005 * k, z + d * size * 0.25 - c * 0.2),
                   cell=2.0, color=tone(s, 0.7, 1.0))
    for k in range(3 if detail == 0 else 1):
        s = stream.child('pile', k)
        st.ball('hay', (s.uniform(x0 + 0.3, x1 - 0.3), 0.08, s.uniform(z0 + 0.3, z0 + 0.9)), (s.uniform(0.35, 0.55), 0.1, s.uniform(0.25, 0.4)),
                sides=8, rings=3, yaw=s.uniform(0, 3), colour=tone(s, 0.8, 1.0))


def _stall(frame: Frame, st: Stamps, x0: float, x1: float, stream: Stream) -> None:
    """The inside of a stall: a manger and hay rack on the back wall, straw, and a hay-wisped floor."""
    detail = frame.detail
    zb = -HALF_Z + 0.5
    cx = (x0 + x1) / 2
    frame.box('dirt_dark', np.array([x0 + 0.02, 0.0, -HALF_Z + 0.5]), EYE, (x1 - x0 - 0.04, 0.03, 2 * HALF_Z - 0.6), faces='Y')
    # manger: a trough of planks with a hay rack of slats above it
    frame.box('oak_dark', np.array([cx - 0.6, 0.62, zb]), EYE, (1.2, 0.08, 0.42), long_axis=0)
    frame.box('oak_dark', np.array([cx - 0.6, 0.7, zb]), EYE, (1.2, 0.22, 0.05), long_axis=0)
    frame.box('oak_dark', np.array([cx - 0.6, 0.7, zb + 0.37]), EYE, (1.2, 0.22, 0.05), long_axis=0)
    for xx in (cx - 0.6, cx + 0.55):
        frame.box('oak_dark', np.array([xx, 0.0, zb]), EYE, (0.05, 0.62, 0.42), long_axis=1)
    if detail < 2:
        frame.box('oak_mid', np.array([cx - 0.57, 0.9, zb + 0.06]), EYE, (1.14, 0.02, 0.3), faces='Y', color=(0.6, 0.45, 0.2))
        slats = 7 if detail == 0 else 3
        for k in range(slats):
            x = cx - 0.55 + k * 1.1 / (slats - 1)
            frame.box('oak_dark', np.array([x - 0.015, 1.2, zb + 0.02]), EYE, (0.03, 0.55, 0.03), long_axis=1)
        frame.box('oak_dark', np.array([cx - 0.6, 1.2, zb + 0.015]), EYE, (1.2, 0.04, 0.04), long_axis=0)
        frame.box('oak_dark', np.array([cx - 0.6, 1.72, zb + 0.015]), EYE, (1.2, 0.04, 0.04), long_axis=0)
        for k in range(10 if detail == 0 else 3):
            s = stream.child('rack', int(cx * 10), k)
            x = cx + s.uniform(-0.5, 0.5)
            st.rod('hay', (x, s.uniform(1.25, 1.6), zb + 0.05), (x + s.uniform(-0.08, 0.08), s.uniform(1.0, 1.15), zb + s.uniform(0.2, 0.34)), 0.012, 0.006,
                   sides=3, caps='none', colour=tone(s, 0.75, 1.0))
    _straw(frame, st, x0 + 0.3, x1 - 0.3, -HALF_Z + 1.0, HALF_Z - 0.8, stream.child('bed'), 40 if detail == 0 else 8)


def _partition(frame: Frame, st: Stamps, x: float, stream: Stream) -> None:
    """A stall partition of three heavy planks between turned posts, from the back wall to the front of the stall."""
    z0, z1 = -HALF_Z + 0.45, 0.9
    for k, y in enumerate((0.1, 0.62, 1.12)):
        frame.box('oak_dark', np.array([x - 0.04, y, z0]), EYE, (0.08, 0.36 if k == 0 else 0.32, z1 - z0), long_axis=2, color=tone(stream.child('p', k), 0.8, 1.0))
    for z in (z0, (z0 + z1) / 2, z1):
        if frame.detail == 0:
            st.rod('oak_dark', (x, 0.0, z), (x, 0.9, z), 0.095, 0.085, sides=10, caps='none')
            st.rod('oak_dark', (x, 0.9, z), (x, 1.05, z), 0.085, 0.11, sides=10, caps='none')
            st.rod('oak_dark', (x, 1.05, z), (x, 1.5, z), 0.11, 0.08, sides=10, caps='none')
            st.ball('oak_dark', (x, 1.54, z), 0.085, sides=10, rings=5)
        else:
            frame.box('oak_dark', np.array([x - 0.08, 0.0, z - 0.08]), EYE, (0.16, 1.5, 0.16), long_axis=1)
    if frame.detail == 0:
        for z in (z1, z0):
            frame.box('oak_mid', np.array([x - 0.03, 1.28, z - 0.0]), EYE, (0.06, 0.06, 0.06))


def _tack_nook(frame: Frame, st: Stamps, stream: Stream) -> None:
    """Harness on pegs, a saddle on a rail, a bucket, a pitchfork and the foot of the loft ladder."""
    detail = frame.detail
    x0, x1 = PARTITIONS[1], 3.8
    zb = -HALF_Z + 0.45
    frame.box('dirt_dark', np.array([x0, 0.0, -HALF_Z + 0.5]), EYE, (HALF_X - x0 - 0.3, 0.03, 2 * HALF_Z - 0.6), faces='Y')
    frame.box('oak_dark', np.array([x0, 1.3, zb - 0.02]), EYE, (x1 - x0, 0.14, 0.06), long_axis=0)
    if detail == 2:
        return
    for k in range(5):
        x = x0 + 0.3 + k * 0.45
        frame.box('oak_mid', np.array([x - 0.02, 1.2, zb + 0.04]), EYE, (0.04, 0.04, 0.16))
        s = stream.child('harness', k)
        if detail == 0:
            r = 0.15 + 0.03 * (k % 2)
            for j in range(8):
                a0, a1 = j * math.pi / 4, (j + 1) * math.pi / 4
                st.rod('leather', (x + math.cos(a0) * r, 1.0 + math.sin(a0) * r, zb + 0.1), (x + math.cos(a1) * r, 1.0 + math.sin(a1) * r, zb + 0.1), 0.016,
                       sides=4, caps='none', colour=tone(s, 0.8, 1.0))
            st.rod('leather', (x, 1.2, zb + 0.09), (x + 0.02, 1.14, zb + 0.1), 0.012, sides=4, caps='none')
        else:
            st.rod('leather', (x, 1.2, zb + 0.09), (x, 0.85, zb + 0.1), 0.03, sides=4, caps='none')
    # a saddle on a rail
    sx, sz = x0 + 0.8, zb + 0.5
    st.rod('oak_dark', (sx - 0.4, 0.8, sz), (sx + 0.4, 0.8, sz), 0.04, sides=6)
    for dx in (-0.35, 0.35):
        st.rod('oak_dark', (sx + dx, 0.0, sz), (sx + dx, 0.8, sz), 0.035, sides=6, caps='none')
    st.ball('leather', (sx, 0.9, sz), (0.28, 0.1, 0.16), sides=10, rings=4, colour=(0.9, 0.9, 0.9))
    st.ball('leather', (sx - 0.18, 0.96, sz), (0.07, 0.06, 0.12), sides=6, rings=3)
    st.ball('leather', (sx + 0.2, 0.97, sz), (0.08, 0.07, 0.13), sides=6, rings=3)
    if detail == 0:
        st.rod('iron', (sx + 0.02, 0.8, sz - 0.14), (sx + 0.02, 0.62, sz - 0.15), 0.012, sides=4, caps='none')
        st.rod('iron', (sx + 0.02, 0.62, sz - 0.15), (sx + 0.02, 0.6, sz - 0.1), 0.02, sides=6)
    # a bucket, and a pitchfork against the wall
    bx, bz = x0 + 1.7, -HALF_Z + 1.1
    st.rod('oak_mid', (bx, 0.0, bz), (bx, 0.3, bz), 0.15, 0.18, sides=10, caps='bottom')
    if detail == 0:
        st.rod('iron', (bx, 0.07, bz), (bx, 0.09, bz), 0.158, sides=10, caps='none')
        st.rod('iron', (bx, 0.22, bz), (bx, 0.24, bz), 0.176, sides=10, caps='none')
        st.add('water', disc_solid(10), (bx, 0.26, bz), scale=0.17)
        fx = x0 + 2.1
        st.rod('oak_mid', (fx, 0.0, zb + 0.15), (fx + 0.02, 1.7, zb + 0.07), 0.017, sides=6, caps='none')
        for dx in (-0.07, 0.0, 0.07):
            st.rod('iron', (fx + dx + 0.015, 1.3, zb + 0.09), (fx + dx + 0.015, 1.7, zb + 0.07), 0.007, 0.003, sides=3, caps='none')
        st.rod('iron', (fx - 0.07, 1.3, zb + 0.09), (fx + 0.09, 1.3, zb + 0.09), 0.01, sides=3, caps='none')
    # the foot of the loft ladder
    for dx in (-0.2, 0.2):
        st.rod('oak_dark', (x1 - 0.2 + dx, 0.0, -0.3), (x1 - 0.2 + dx, LOFT + 0.4, -0.7), 0.035, sides=6)
    for k in range(7):
        t = (k + 0.6) / 7.6
        y = t * (LOFT + 0.35)
        st.rod('oak_dark', (x1 - 0.4, y, -0.3 - 0.4 * t), (x1 - 0.0, y, -0.3 - 0.4 * t), 0.02, sides=4, caps='none')


def _loft(frame: Frame, st: Stamps, stream: Stream) -> None:
    """The loft floor with its open hatch, the hay stacked in bales, loose hay and the underside of the thatch above."""
    detail = frame.detail
    hatch = (3.2, 4.4, -0.9, 0.05)
    for z0, z1, x0, x1 in ((-HALF_Z, hatch[2], -HALF_X, HALF_X), (hatch[3], HALF_Z, -HALF_X, HALF_X), (hatch[2], hatch[3], -HALF_X, hatch[0]),
                           (hatch[2], hatch[3], hatch[1], HALF_X)):
        frame.box('oak_dark', np.array([x0 + 0.1, LOFT - 0.1, z0 + 0.1]), EYE, (x1 - x0 - 0.2, 0.1, z1 - z0 - 0.2), long_axis=2)
    if detail == 2:
        return
    for x in np.linspace(-4.0, 4.0, 5 if detail == 0 else 3):
        beam(frame, 'oak_dark', np.array([x, LOFT - 0.28, -HALF_Z + 0.1]), np.array([x, LOFT - 0.28, HALF_Z - 0.1]), 0.2, 0.2, UP)
    # stacked under the ridge, where the thatch leaves room: a stack of three at the middle, two a little to the side
    bales = [(-3.9, -0.45, 0), (-3.9, -0.45, 1), (-3.9, -0.45, 2), (-3.9, 0.0, 0), (-3.9, 0.0, 1), (-3.9, 0.0, 2), (-3.0, -0.45, 0), (-3.0, -0.45, 1),
             (-3.0, 0.0, 0), (-3.0, 0.0, 1), (-2.1, -0.45, 0), (-2.1, 0.0, 0), (-1.2, -0.45, 0), (-3.4, 0.62, 0), (-3.4, 0.62, 1), (-2.4, 0.62, 0)]
    for k, (bx, bz, level) in enumerate(bales if detail == 0 else bales[:11]):
        s = stream.child('bale', k)
        frame.box('hay', np.array([bx - 0.45 + s.uniform(-0.03, 0.03), LOFT + level * 0.42, bz - 0.22 + s.uniform(-0.03, 0.03)]), EYE, (0.9, 0.4, 0.44),
                  long_axis=0, color=tone(s, 0.75, 1.0))
        if detail == 0:
            for band in (-0.25, 0.25):
                frame.box('sack', np.array([bx + band - 0.012, LOFT + level * 0.42 - 0.005, bz - 0.225]), EYE, (0.024, 0.41, 0.45), color=(0.7, 0.65, 0.55))
    if detail == 0:
        for k in range(30):
            s = stream.child('loose', k)
            lx, lz = s.uniform(-4.5, 4.5), s.uniform(-2.2, 2.2)
            if hatch[0] - 0.2 < lx < hatch[1] + 0.2 and hatch[2] - 0.2 < lz < hatch[3] + 0.2:
                continue
            st.rod('hay', (lx, LOFT + 0.01, lz), (lx + s.uniform(-0.3, 0.3), LOFT + 0.02, lz + s.uniform(-0.3, 0.3)), 0.008, 0.004, sides=3, caps='none', colour=tone(s, 0.8, 1.0))
        for k in range(9):
            rx = -4.4 + k * 1.1
            for side in (-1.0, 1.0):
                beam(frame, 'oak_dark', np.array([rx, EAVE - 0.05, side * (HALF_Z - 0.05)]), np.array([rx, EAVE + RIDGE - 0.12, side * 0.1]), 0.1, 0.1,
                     np.array([1.0, 0, 0]))


def _massing(frame: Frame) -> None:
    """The building as seen from 100 m: a stone footing, plastered walls, the thatch with its raised gable and the dark of the doors."""
    frame.box('fieldstone', np.array([-HALF_X, 0.0, -HALF_Z]), EYE, (2 * HALF_X, STONE, 2 * HALF_Z), faces='xXzZY')
    frame.box('plaster_smoked', np.array([-HALF_X, STONE, -HALF_Z]), EYE, (2 * HALF_X, EAVE - STONE, 2 * HALF_Z), faces='xXzZ')
    for c, w in (*STALLS, TACK):
        frame.quad('opening_dark', (c - w / 2, 0.0, HALF_Z + 0.01), (c + w / 2, 0.0, HALF_Z + 0.01), (c + w / 2, 2.0, HALF_Z + 0.01), (c - w / 2, 2.0, HALF_Z + 0.01),
                   cell=4.0)
    gable_roof(frame, tile='thatch_gold', edge='thatch_edge', x0=-HALF_X, x1=HALF_X, z_back=-HALF_Z, z_front=HALF_Z, y_eave=EAVE, ridge_axis='x', pitch=PITCH,
               eave_over=0.25, gable_over=0.2, thick=0.2, ridge_cap='thatch_gold_ridge', cell=6.0)
    for end in (False, True):
        gable_infill(frame, plaster='plaster_smoked', timber='oak_dark', x0=-HALF_X, x1=HALF_X, z_back=-HALF_Z, z_front=HALF_Z, y_eave=EAVE, ridge_axis='x',
                     pitch=PITCH, front=end, stream=Stream(SEED, 'stable-gable', int(end)), framed=False)
    x0, x1 = DORMER
    frame.box('plaster_smoked', np.array([x0, EAVE, HALF_Z - 1.0]), EYE, (x1 - x0, 1.4, 1.0), faces='xXzZ')
    gable_roof(frame, tile='thatch_gold', edge='thatch_edge', x0=x0, x1=x1, z_back=-0.05, z_front=HALF_Z, y_eave=3.95, ridge_axis='z', pitch=PITCH,
               eave_over=0.2, gable_over=0.18, thick=0.2, cell=6.0)


def build_stable(frame: Frame) -> None:
    """A small stable for two horses and a pony, with its interior; centred on its footprint, the doors on +z."""
    detail = frame.detail
    stream = Stream(SEED, 'stable')
    if detail == 2:
        _massing(frame)
        return
    weathering = Weathering(stream.child('age'), age=0.9, height=5.2, size=(10.0, 5.5), irregularity=1.25, squalor=0.2)
    drawn = Frame(frame.mesh, frame.origin, frame.yaw, weathering, detail=detail)
    with drawn.active():
        _walls(drawn, stream.child('walls'))
        for k, (c, w) in enumerate(STALLS):
            _half_door(drawn, c, w, stream.child('door', k), ajar=k == 1)
        _tack_door(drawn, *TACK, stream.child('tack'))
        _dormer_door(drawn, stream.child('dormer'))
        _roof(drawn, stream.child('roof'))
        with Stamps(drawn) as st:
            _loft(drawn, st, stream.child('loft'))
            if True:
                drawn.quad('dirt_dark', (-HALF_X + 0.3, 0.025, HALF_Z - 0.3), (HALF_X - 0.3, 0.025, HALF_Z - 0.3), (HALF_X - 0.3, 0.025, -HALF_Z + 0.3),
                           (-HALF_X + 0.3, 0.025, -HALF_Z + 0.3), cell=4.0)
                _stall(drawn, st, -HALF_X + 0.3, PARTITIONS[0], stream.child('stall', 0))
                _stall(drawn, st, PARTITIONS[0], PARTITIONS[1], stream.child('stall', 1))
                for x in PARTITIONS:
                    _partition(drawn, st, x, stream.child('partition', int(x * 10)))
                _tack_nook(drawn, st, stream.child('tack-nook'))
