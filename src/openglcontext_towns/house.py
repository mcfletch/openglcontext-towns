"""A timber-framed or stone town house assembled from the kit."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from openglcontext_towns.arcade import arcade_bays, arcade_front, bay_arch
from openglcontext_towns.civic import cupola, entrance_steps
from openglcontext_towns.facades import BAY, TIMBER_SUFFIX
from openglcontext_towns.frame import Frame
from openglcontext_towns.parts import (
    BALCONY_DEPTH,
    DOOR_REVEAL,
    EYE,
    Opening,
    WallFrame,
    arched_doorway,
    balcony,
    beam,
    chimney,
    door,
    dormer,
    gable_infill,
    gable_roof,
    jetty_underside,
    oriel,
    prism,
    surround,
    timber_frame,
    wall_panel,
    window,
)
from openglcontext_towns.rng import Stream
from openglcontext_towns.roofline import quoins, roofline
from openglcontext_towns.roofs import rectangle_roof
from openglcontext_towns.ruins import burnt_roof, rubble, wall_tops
from openglcontext_towns.trades import shop_centre, trade_board, trade_front, trade_sign
from openglcontext_towns.vecmath import cross

__all__ = ['HouseSpec', 'build_house', 'front_door_span']

#: Where the back of an open shutter stands off a framed wall: past the timbers' 0.07 m relief.
FRAMED_SHUTTER = 0.095


@dataclass
class HouseSpec:
    width: float = 5.2
    depth: float = 8.0
    storeys: tuple[float, ...] = (2.7, 2.4, 2.3)
    jetty: tuple[float, ...] = (0.0, 0.5, 0.35)
    ridge_axis: str = 'x'
    pitch: float = 48.0
    roof: str = 'roof_tile_red'
    plaster: str = 'plaster_cream'
    timber: str = 'oak_dark'
    stone: str = 'stone_warm'
    ground: str = 'stone'
    stone_storeys: int = 0
    #: ``''`` standing, ``'burnt'`` roofless and blackened or ``'ruin'`` fallen to a low wall (:mod:`openglcontext_towns.ruins`).
    state: str = ''
    roof_edge: str = 'roof_edge'
    roof_thick: float = 0.11
    style: tuple[str, ...] = ('panel', 'panel', 'close')
    chimney: str = 'side'
    dormers: int = 0
    shutters: str | None = 'shutter_green'
    door_x: float = 0.3
    shop: bool = False
    sign: bool = False
    flowers: bool = False
    window_boxes: float = 0.3
    open_windows: float = 0.22
    ivy: float = 0.3
    pots: float = 0.35
    gable_overhang: float = 0.3
    hip: bool = False
    #: The roof's form when it is neither a plain gable nor a hip: ``half_hip`` or ``gambrel`` (ridge along x only).
    roof_kind: str = 'gable'
    oriel: float | None = None
    arch: float | None = None
    arch_width: float = 3.2
    arch_height: float = 3.1
    awning: str | None = None
    lanterns: int = 0
    barrels: int = 0
    plinth: float = 0.5
    #: An open timber balcony along the front at the first floor, as a fraction of the width it spans.
    balcony: float | None = None
    #: How the walls are made: ``'timber'`` (framed, plastered between), ``'plaster'`` (flat render with stone or
    #: painted surrounds to the openings) or ``'stone'`` (rubble or dressed stone throughout).
    facade: str = 'timber'
    #: Material of the surrounds of a flat facade's windows and doors.
    trim: str = 'trim_white'
    #: An outside stair along the front to a door on the first floor.
    ext_stair: bool = False
    #: Metres of stone footing below the front door's level, where the ground falls away.
    foundation: float = 0.0
    eave_overhang: float = 0.5
    rear: bool = True
    #: A lower wing running back from one end of the rear wall: its width as a fraction of the house's, the end
    #: it stands at (-1 left, 1 right, 0 both ends, round a court), how far it runs back and how many storeys it has. 0 for none.
    wing: float = 0.0
    wing_side: int = 1
    wing_depth: float = 0.0
    wing_storeys: int = 1
    #: A door and steps in the back wall.
    back_door: bool = True
    #: How far the front door is open, 0 shut to 1 swung in square to the wall (a story's ``open`` and ``close``).
    door_ajar: float = 0.0
    #: The name of the pictures of the full build's walls, which the medium and far builds wear (:mod:`openglcontext_towns.elevation`): the materials ``front_<name>``,
    #: ``back_<name>``, ``left_<name>`` and ``right_<name>`` that exist.
    pictures: str = ''
    #: The side, -1 left or +1 right, that a wing stands against: its wall is inside the wing and has no windows (set by :mod:`openglcontext_towns.compose`).
    covered_side: int = 0
    #: Whether a water butt may stand under the downpipe.
    water_butt: bool = True
    #: The stretch of the back wall, along x, that a wing built against it covers: no windows there (set by :mod:`openglcontext_towns.compose`).
    back_blind: tuple[float, float] = (0.0, 0.0)
    #: A doorway through the front wall, on every storey, that joins a main block to its cross wing: on a house with a cross wing any
    #: value asks for it, and on the main block :mod:`openglcontext_towns.compose` makes of it, the ``x`` of its left side. Left out of ``repr``,
    #: which names the house's random streams.
    wing_door: float | None = field(default=None, repr=False)
    #: A gabled bay on the front from an upper storey: its width as a fraction of the house's (0 for none), where it
    #: stands along the front (0 left to 1 right), and a turret at a front corner (-1 left, 1 right, 0 none).
    front_gable: float = 0.0
    front_gable_at: float = 0.5
    turret: int = 0
    #: A wing at the frontage line with the main block set back beside it, making an L in plan: its width as a fraction of the
    #: house's (0 for none), the end it stands at (-1 left, 1 right) and how far the main block is set back, in metres.
    cross_wing: float = 0.0
    cross_wing_side: int = 1
    cross_wing_proj: float = 0.0
    #: An open arcade of round arches across the ground floor, the upper floors standing over it (``jetty`` carries the setback).
    arcade: bool = False
    #: A civic building: a flight of steps to the door and, with ``clock``, a cupola with a clock on the ridge.
    civic: bool = False
    clock: bool = False
    #: The trade a shop or house carries: a sign on the wall and goods or tools on the footpath (:data:`openglcontext_towns.trades.TRADES`).
    trade: str = ''
    #: A lean-to annex against the back wall: how deep it is in metres (0 for none), the share of the back wall it covers, and the end it
    #: stands at (-1 left, 1 right, 0 in the middle).
    annex_depth: float = 0.0
    annex_span: float = 0.6
    annex_side: int = 1
    #: A bow window on the ground floor, as the position of its middle along the front (0 left to 1 right); None for none. It is left
    #: out where it would stand on the door.
    bay: float | None = None
    #: How deep the doorway is set back into a stone ground floor, metres (0 for a door in the wall's plane).
    recess: float = 0.0
    #: A small gabled porch over the door, on posts.
    porch: bool = False
    #: Whether the ground floor has an entrance door; a bay carried on brackets has none.
    entrance: bool = True
    #: The share of windows with a light behind them, as the hour of the town makes it.
    lit: float = 0.0
    notes: dict[str, str] = field(default_factory=dict)


def _windows(spec: HouseSpec, storey: int, width: float, stream: Stream, *, front: bool) -> list[Opening]:
    height = spec.storeys[storey]
    count = max(1, int(width / 1.9)) if front else max(0, int(width / 2.6))
    wins = []
    ww = 0.78 if storey == 0 else 0.85
    wh = min(1.05, height * 0.42)
    t0 = height * (0.36 if storey else 0.38)
    if spec.facade != 'timber':
        # a regular rhythm: tall openings in a row, the same on every floor, as a rendered or dressed-stone front has
        count = max(1, int((width + 0.5) / 2.1)) if front else max(0, int(width / 2.8))
        ww, wh = 0.92, min(1.35, height * 0.52)
        t0 = 0.85 if storey == 0 else height * 0.3
    for k in range(count):
        c = width * (k + 0.5) / count
        wins.append(Opening(c - ww / 2, t0, c + ww / 2, t0 + wh))
    return wins


def _bay_opening(spec: HouseSpec, width: float, openings: list[Opening]) -> Opening | None:
    """The ground-floor bow window's opening, or None where it would stand on the door."""
    bay_width = 2.0
    s0 = max(0.4, min(width - bay_width - 0.4, (spec.bay or 0.5) * width - bay_width / 2))
    bay = Opening(s0, 0.5, s0 + bay_width, 1.9, 'oriel')
    if any(o.kind == 'door' and o.overlaps(bay.s0, 0, bay.s1, 9, 0.35) for o in openings):
        return None
    return bay


def front_door_span(width: float, door_x: float, arch: tuple[float, float] | None = None) -> tuple[float, float]:
    """Where the front door of a house ``width`` metres wide stands along its front: its two sides, metres from the left.

    ``door_x`` is the fraction of the width asked for; ``arch`` is a carriage arch's two sides, which the door stands clear of.
    """
    door_w = 1.0
    ds = max(0.35, min(width - door_w - 0.35, door_x * width))
    if arch is not None and ds < arch[1] + 0.4 and ds + door_w > arch[0] - 0.4:
        ds = max(0.35, arch[0] - door_w - 0.5)
    return ds, ds + door_w


def _arcade_openings(width: float, storey: float, door_x: float) -> list[Opening]:
    """The ground floor's front behind an arcade: a door in the bay nearest ``door_x`` (a fraction of the width) and a window in each other bay, all in the middle of their bay.

    A window is under the springing of the arches, and it and its open shutters (each about half its width) are inside the arch's opening with a hand's breadth to spare.
    """
    centres = arcade_bays(width)
    door = min(range(len(centres)), key=lambda k: abs(centres[k] / width - door_x))
    radius, spring = bay_arch(width, storey)
    half = min(0.6, (radius - 0.1 - 0.03) / (1.0 + 0.98))
    head = min(storey - 0.6, 2.2, spring - 0.05)
    sill = min(0.9, head - 0.8)
    return [Opening(c - 0.5, 0.0, c + 0.5, 2.05, 'door') if k == door else Opening(c - half, sill, c + half, head)
            for k, c in enumerate(centres)]


def _upper_board(spec: HouseSpec, width: float, door: Opening | None, storeys: int, stair: Stair | None, detail: int) -> tuple[float, float] | None:
    """The span along the front of the trade's painted board on the first upper storey, frame included, or None where the house has no board there:
    a trade, two storeys or more, and no balcony or stair in the way (:func:`openglcontext_towns.trades.trade_board`)."""
    if not spec.trade or detail > 1 or storeys < 2 or (spec.balcony is not None and detail == 0 and stair is None):
        return None
    centre = shop_centre(width, door.s0 if door is not None else 0.4)
    half = min(1.6, width - 0.8) / 2 + 0.05
    return centre - half, centre + half


def build_house(frame: Frame, spec: HouseSpec, stream: Stream) -> dict[str, float]:
    """Build the house into ``frame``; returns the roof's ridge height and the top of its walls."""
    W, D = spec.width, spec.depth
    n_storeys = len(spec.storeys)
    _front_openings: list[Opening] = []
    ys = [0.0]
    for h in spec.storeys:
        ys.append(ys[-1] + h)
    zf = []
    acc = 0.0
    for i in range(n_storeys):
        acc += spec.jetty[i] if i < len(spec.jetty) else 0.0
        zf.append(acc)
    zb = -D
    plaster, timber, stone = spec.plaster, spec.timber, spec.stone
    if spec.foundation > 0.01:
        _foundation(frame, stone, W, D, spec.foundation, zf[0], zb)
    shutter = spec.shutters
    glass = 'glass'
    stair: Stair | None = None
    for i in range(n_storeys):
        y0, h = ys[i], spec.storeys[i]
        z_front = zf[i]
        stone_ground = (i == 0 and spec.ground == 'stone') or i < spec.stone_storeys or spec.facade == 'stone'
        plain = spec.facade == 'plaster' and not stone_ground
        flat = stone_ground or plain
        wall_mat = stone if stone_ground else plaster
        trim = 'stone_blocks' if stone_ground else spec.trim
        wall_style = spec.style[min(i, len(spec.style) - 1)]
        # ---- front wall
        fw = WallFrame((0, y0, z_front), (1, 0, 0))
        openings = _windows(spec, i, W, stream.child('fw', i), front=True)
        if i == 0:
            _front_openings = openings
        oriel_o: Opening | None = None
        if i == 1 and spec.oriel is not None:
            ow = 1.9
            os0 = max(0.4, min(W - ow - 0.4, spec.oriel * W - ow / 2))
            oriel_o = Opening(os0, h * 0.28, os0 + ow, h * 0.28 + 1.15, 'oriel')
            openings = [o for o in openings if not o.overlaps(oriel_o.s0, 0, oriel_o.s1, 9, 0.25)]
            openings.append(oriel_o)
        if i == 1 and stair is not None:
            upper_door = Opening(stair.door, 0.0, stair.door + DOOR_WIDTH, 2.05, 'door')
            openings = [o for o in openings if not o.overlaps(upper_door.s0, 0, upper_door.s1, 9, 0.35)]
            openings.append(upper_door)
        arch_o: Opening | None = None
        if i == 0 and spec.arch is not None:
            aw = spec.arch_width
            as0 = max(0.4, min(W - aw - 0.4, spec.arch * W - aw / 2))
            arch_o = Opening(as0, 0.0, as0 + aw, spec.arch_height, 'arch_way')
            openings = [o for o in openings if not o.overlaps(arch_o.s0, 0, arch_o.s1, 9, 0.5)]
            openings.append(arch_o)
        if i == 0 and spec.arcade and n_storeys > 1:
            openings = _arcade_openings(W, h, spec.door_x)
            _front_openings = openings
        elif i == 0:
            ds, de = front_door_span(W, spec.door_x, None if arch_o is None else (arch_o.s0, arch_o.s1))
            door_w = de - ds
            door_o = Opening(ds, 0.0, de, 2.05, 'door')
            openings = [o for o in openings if not o.overlaps(door_o.s0, 0, door_o.s1, 9, 0.35)]
            if spec.shop:
                sx0 = ds + door_w + 0.5
                shop_o = Opening(sx0, 0.95, W - 0.45, 2.3, 'shop')
                openings = [o for o in openings if not o.overlaps(shop_o.s0, 0, shop_o.s1, 9, 0.25)]
                if shop_o.s1 - shop_o.s0 > 0.8:
                    openings.append(shop_o)
            if spec.entrance:
                openings.append(door_o)
            if spec.ext_stair and frame.detail == 0 and n_storeys > 1:
                stair = _plan_stair(W, door_o, ys[1])
                if stair is not None:
                    lo, hi = _reach(stair, W)
                    if arch_o is not None and arch_o.overlaps(lo, 0, hi, 9, 0.3):
                        # the stair would stand across the carriage arch, which stays open
                        stair = None
                if stair is not None:
                    openings = [o for o in openings if o is door_o or o.s1 < lo or o.s0 > hi]
            _front_openings = openings
        if i == 0 and spec.bay is not None and not spec.arcade:
            bay_o = _bay_opening(spec, W, openings)
            if bay_o is not None:
                openings = [o for o in openings if not o.overlaps(bay_o.s0, 0, bay_o.s1, 9, 0.3)]
                openings.append(bay_o)
                _front_openings = openings
        if spec.wing_door is not None:
            wing_o = Opening(spec.wing_door, 0.0, spec.wing_door + DOOR_WIDTH, 2.05, 'door', leafless=True)
            openings = [o for o in openings if not o.overlaps(wing_o.s0, 0, wing_o.s1, 9, 0.3)] + [wing_o]
        recessed = i == 0 and flat and spec.recess > 0.0
        if flat:
            wall_panel(frame, wall_mat, fw, W, h, openings, reveal=0.2, door_reveal=spec.recess if recessed else 0.38)
            if i > 0:
                # a string course where the floors meet
                frame.box(trim, fw.at(-0.04, -0.08, 0.0), np.stack([fw.right, fw.up, fw.normal]), (W + 0.08, 0.16, 0.1))
        else:
            timber_frame(frame, fw, W, h, openings, stream.child('ft', i), timber=timber, plaster=plaster,
                         style=wall_style, foot=spec.plinth if i == 0 else 0.0)
            if i == 0 and spec.plinth > 0:
                _plinth(frame, stone, fw, W, spec.plinth, [o for o in openings if o.kind in ('door', 'arch_way')])
        board = _upper_board(spec, W, next((o for o in _front_openings if o.kind == 'door'), None), n_storeys, stair, frame.detail) if i == 1 else None
        for o in openings:
            if o.kind == 'door' and o.leafless:
                _doorway(frame, fw, o, timber)
            elif o.kind == 'door':
                hood = (not flat and i == 0 and stream.child('hood').chance(0.5))
                door(frame, fw, o, door_mat='door_oak', iron='iron', frame_mat=timber, stone='stone_step',
                     canopy=(spec.roof, spec.roof_edge) if hood else None, reveal=spec.recess if recessed else DOOR_REVEAL,
                     ajar=spec.door_ajar if i == 0 else 0.0, see_through=frame.hollow)
                if flat:
                    arched_doorway(frame, fw, o, stone='stone_blocks')
            elif o.kind == 'shop':
                _shop_front(frame, fw, o, timber, shutter, spec.trade)
            elif o.kind == 'arch_way':
                _archway_front(frame, fw, o, timber, stone)
            elif o.kind == 'oriel':
                oriel(frame, fw, o.s0, o.s1, o.t0, o.t1, stream.child('oriel', i), timber=timber, plaster=plaster,
                      glass=glass, tile=spec.roof, edge='roof_edge')
            else:
                frame_reveal = 0.2 if flat else 0.14
                ws = stream.child('wchoice', i, int(o.s0 * 10))
                sash = ws.choice(('left', 'right', 'both'), (1.0, 1.0, 1.5)) if ws.chance(spec.open_windows) else 'closed'
                greenery = None
                if (spec.flowers and i == 1) or ws.chance(spec.window_boxes * (1.3 if i > 0 else 0.6)):
                    greenery = ws.choice(('flowers', 'herbs', 'trailing'), (3.0, 1.0, 1.5))
                if greenery is not None and i == 1 and board is not None and o.s0 < board[1] and o.s1 > board[0]:
                    greenery = None                                           # the planter would hang over the trade's board
                window(frame, fw, o, ws, frame_mat=timber, glass=_pane(spec, ws), shutter_mat=shutter,
                       shutters='open' if shutter else 'none', reveal=frame_reveal,
                       flower_box=timber if greenery else None, greenery=greenery,
                       shutter_offset=0.015 if flat else FRAMED_SHUTTER, sash=sash, see_through=frame.hollow)
                if flat:
                    surround(frame, fw, o, trim)
        if stone_ground and spec.facade != 'stone':
            # oak lintels over openings
            for o in openings:
                if o.kind != 'shop':
                    beam(frame, timber, fw.at(o.s0 - 0.1, o.t1 + 0.08, 0.0), fw.at(o.s1 + 0.1, o.t1 + 0.08, 0.0),
                         0.16, 0.2, fw.normal)
        if i == 1 and stair is not None:
            _outside_stair(frame, stair, z_front, ys[1], W)
        if i == 1 and spec.balcony is not None and frame.detail == 0 and stair is None:
            bw = max(2.4, W * spec.balcony)
            bx = (W - bw) / 2
            way = next(((o.s0 - 0.35, o.s1 + 0.35) for o in _front_openings if o.kind == 'door'), None) if frame.hollow else None
            balcony(frame, fw, bx, bx + bw, 0.0, BALCONY_DEPTH, clear=way)
        if frame.openings is not None:
            frame.openings.append(('F', i, list(openings)))
        # ---- side and back walls
        side_len = z_front - zb
        covered_tag = {1: 'R', -1: 'L'}.get(spec.covered_side, '')
        for tag, o_pt, right in (('R', (W, y0, z_front), (0, 0, -1)), ('L', (0, y0, zb), (0, 0, 1))):
            sw = WallFrame(o_pt, right)
            wins = [Opening(side_len * k / 2 + side_len / 4 - 0.4, h * 0.38, side_len * k / 2 + side_len / 4 + 0.4,
                            h * 0.38 + min(1.0, h * 0.4)) for k in range(2)] if (i > 0 and side_len > 4 and covered_tag != tag) else []
            if frame.openings is not None:
                frame.openings.append((tag, i, list(wins)))
            if flat:
                wall_panel(frame, wall_mat, sw, side_len, h, wins, reveal=0.2)
            else:
                timber_frame(frame, sw, side_len, h, wins, stream.child('fs' + tag, i), timber=timber,
                             plaster=plaster, style=wall_style, foot=spec.plinth if i == 0 else 0.0)
                if i == 0 and spec.plinth > 0:
                    _plinth(frame, stone, sw, side_len, spec.plinth, [])
            for o in wins:
                wsx = stream.child('ws' + tag, i)
                window(frame, sw, o, wsx, frame_mat=timber, glass=_pane(spec, wsx), shutter_mat=shutter,
                       shutters='open' if shutter else 'none',
                       shutter_offset=0.015 if flat else FRAMED_SHUTTER,
                       sash='left' if wsx.chance(spec.open_windows * 0.7) else 'closed', see_through=frame.hollow)
                if flat:
                    surround(frame, sw, o, trim)
        back_wall = WallFrame((W, y0, zb), (-1, 0, 0))
        bwins = _back_openings(spec, i, W, h)
        if spec.back_blind[1] > spec.back_blind[0]:
            bwins = [o for o in bwins if o.kind == 'arch_way' or not (W - o.s1 < spec.back_blind[1] and W - o.s0 > spec.back_blind[0])]
        if i == 0 and arch_o is not None:
            bwins = [Opening(W - arch_o.s1, 0.0, W - arch_o.s0, arch_o.t1, 'arch_way')]
            _passage(frame, arch_o, zb, zf[0], plaster, timber, stone_ground, walls=not frame.hollow)
        if frame.openings is not None:
            frame.openings.append(('B', i, list(bwins)))
        if flat:
            wall_panel(frame, wall_mat, back_wall, W, h, bwins, reveal=0.2)
        else:
            timber_frame(frame, back_wall, W, h, bwins, stream.child('fb', i), timber=timber, plaster=plaster,
                         style=wall_style, foot=spec.plinth if i == 0 else 0.0)
            if i == 0 and spec.plinth > 0:
                _plinth(frame, stone, back_wall, W, spec.plinth, [o for o in bwins if o.kind in ('door', 'arch_way')])
        for o in bwins:
            if o.kind == 'arch_way':
                _archway_front(frame, back_wall, o, timber, stone)
                continue
            if o.kind == 'door':
                door(frame, back_wall, o, door_mat='door_oak', iron='iron', frame_mat=timber, stone='stone_step', canopy=None,
                     see_through=frame.hollow)
                continue
            window(frame, back_wall, o, stream.child('wb', i), frame_mat=timber, glass=_pane(spec, stream.child('wb', i, int(o.s0 * 7))), shutter_mat=shutter,
                   shutters='open' if shutter and stream.child('bs', i, int(o.s0 * 10)).chance(0.4) else 'none', see_through=frame.hollow)
        # ---- overhang of this storey over the one below
        if i > 0 and zf[i] > zf[i - 1] + 1e-3 and not (spec.arcade and i == 1):
            brackets = [0.0, W] if W < 6 else [0.0, W / 2, W]
            jetty_underside(frame, timber, timber, 0.0, W, zf[i - 1] - 0.0, zf[i], y0, stream.child('jet', i),
                            bracket_xs=[b if 0.05 < b < W - 0.05 else (0.12 if b == 0 else W - 0.12) for b in brackets])
    # ---- climbing ivy over a bare stretch of the front wall, and a hung pot by the door
    full = frame.detail == 0
    from openglcontext_towns.props import hanging_pot, ivy_patch
    ivy_stream = stream.child('ivy')
    if full and ivy_stream.chance(spec.ivy):
        top_ivy = (ys[-1] - 0.3 if spec.ivy > 0.35 else min(ys[1] + 0.8, ys[-1] - 0.5)) if n_storeys > 1 else ys[1]
        spans = sorted((o.s0 - 0.25, o.s1 + 0.25) for o in _front_openings)
        gaps, cursor = [], 0.0
        for a, b in spans + [(W, W)]:
            if a - cursor > 0.9:
                gaps.append((cursor, a))
            cursor = max(cursor, b)
        if gaps:
            g0, g1 = max(gaps, key=lambda g: g[1] - g[0])
            ivy_patch(frame, (g0, 0.0, zf[0] + 0.0), (1, 0, 0), g1 - g0, top_ivy, (0, 0, 1), ivy_stream.child('p'))
    pot_stream = stream.child('pots')
    if full and pot_stream.chance(spec.pots):
        pot_door = next((o for o in _front_openings if o.kind == 'door'), None)
        if pot_door is not None:
            px = pot_door.s1 + 0.55 if pot_door.s1 + 0.7 < W else pot_door.s0 - 0.55
            hanging_pot(frame, (px, 2.35, zf[0]), (0, 0, 1), pot_stream)
    if spec.arcade and n_storeys > 1 and frame.detail <= 1:
        arcade_front(frame, W, ys[1], z=zf[1], depth=zf[1] - zf[0])
    door_open = next((o for o in _front_openings if o.kind == 'door'), None)
    # a house that is walked into has its threshold at the street, with no steps up to it
    if spec.civic and door_open is not None and frame.detail <= 1 and not frame.hollow:
        entrance_steps(frame, door_open.s0 - 0.1, door_open.s1 + 0.1, zf[0])
    if spec.porch and door_open is not None and not spec.arcade and frame.detail <= 1:
        _porch(frame, door_open.s0, door_open.s1, zf[0], spec)
    if spec.trade and frame.detail <= 1:
        door_x = door_open.s0 if door_open is not None else 0.4
        # the goods stand up to 1.1 m either side of their middle, which on a narrow front reaches across the door
        across_the_way = (frame.hollow and door_open is not None
                          and abs(shop_centre(W, door_x) - (door_open.s0 + door_open.s1) / 2) < 1.1 + (door_open.s1 - door_open.s0) / 2)
        if spec.arch is not None:
            # and across a carriage arch, which stays clear
            arch_at = max(0.4, min(W - spec.arch_width - 0.4, spec.arch * W - spec.arch_width / 2)) + spec.arch_width / 2
            across_the_way = across_the_way or abs(shop_centre(W, door_x) - arch_at) < 1.1 + spec.arch_width / 2
        if not across_the_way:
            trade_front(frame, spec.trade, W, zf[0], door_x, stream.child('trade'), shop=spec.shop)
        trade_sign(frame, spec.trade, min(W - 0.5, max(0.5, (door_open.s1 + 0.7) if door_open is not None else W - 0.6)), ys[1] - 0.45, zf[0])
        # the painted board: on the upper wall just above the jetty beam of a house of two storeys or more and under the eaves of a low one;
        # hung between the posts of the balcony, which covers the upper wall, on a house that has one
        if n_storeys >= 2 and spec.balcony is not None and frame.detail == 0 and stair is None:
            reach = max(2.4, W * spec.balcony)
            trade_board(frame, spec.trade, W / 2, ys[1] + 1.55, zf[1] + BALCONY_DEPTH - 0.02, width=min(1.6, reach - 0.8))
        else:
            upper = n_storeys >= 2
            trade_board(frame, spec.trade, shop_centre(W, door_x), ys[1] + 0.45 if upper else ys[1] - 0.4, (zf[1] if upper else zf[0]) + 0.01,
                        width=min(1.6, W - 0.8))
    # ---- roof
    top = ys[-1]
    ztop = zf[-1]
    shaped = spec.roof_kind != 'gable' and spec.ridge_axis == 'x' and not spec.hip
    if spec.state:
        roof = burnt_roof(frame, spec, z_back=zb, z_front=ztop, top=top, stream=stream.child('rafters')) if spec.state == 'burnt' else {'ridge': 0.0}
        wall_tops(frame, spec, z_back=zb, z_front=ztop, top=top)
        if spec.state == 'ruin':
            rubble(frame, W, zb, ztop, stream.child('rubble'))
    elif shaped:
        built = rectangle_roof(frame, x0=0.0, x1=W, z_back=zb, z_front=ztop, y_plate=top, over=spec.eave_overhang,
                               gable_over=spec.gable_overhang, pitch=spec.pitch, kind=spec.roof_kind, tile=spec.roof,
                               edge_material=spec.roof_edge, thick=spec.roof_thick, wall_material=plaster)
        roof = {'ridge': built.ridge}
    else:
        roof = gable_roof(frame, tile=spec.roof, edge=spec.roof_edge, thick=spec.roof_thick, x0=0.0, x1=W, z_back=zb, z_front=ztop,
                          y_eave=top, ridge_axis=spec.ridge_axis, pitch=spec.pitch, eave_over=spec.eave_overhang,
                          gable_over=spec.eave_overhang if spec.hip else spec.gable_overhang,
                          ridge_cap=spec.roof + '_ridge', cell=0.45, hip=spec.hip)
    weathering = frame.weathering
    if weathering is not None and not spec.state:
        if spec.ridge_axis == 'x':
            weathering.set_roof(0.05 + 0.07 * weathering.age, top, top + roof['ridge'], (0.0, W), 0)
        else:
            weathering.set_roof(0.05 + 0.07 * weathering.age, top, top + roof['ridge'], (zb, ztop), 2)
    stone_gable = spec.facade == 'stone'
    for front in (() if spec.hip or shaped or spec.state == 'ruin' else (True, False)):
        gable_infill(frame, plaster=stone if stone_gable else plaster, timber=timber, x0=0.0, x1=W, z_back=zb, z_front=ztop, y_eave=top,
                     ridge_axis=spec.ridge_axis, pitch=spec.pitch, front=front, stream=stream.child('gable', int(front)),
                     framed=not stone_gable)
    # ---- gutters, downpipe, cornice and quoins
    flat_front = spec.facade != 'timber'
    if not spec.state:
        roofline(frame, width=W, z_back=zb, z_front=ztop, top=top, over=spec.eave_overhang,
                 gable_over=spec.eave_overhang if spec.hip else spec.gable_overhang, pitch=spec.pitch, ridge_axis=spec.ridge_axis,
                 flat=flat_front, trim=spec.trim, stream=stream.child('roofline'), butt=spec.water_butt)
    if flat_front:
        quoins(frame, width=W, z_fronts=list(zf), ys=ys)
    # ---- chimney
    ridge_y = top + roof['ridge']
    if spec.chimney == 'side':
        side = 1 if stream.child('chim').chance(0.5) else -1
        cx = W + 0.35 if side > 0 else -0.35
        chimney(frame, material=stone, cap=stone, x=cx, z=zb + D * 0.45, y0=0.0, y1=ridge_y + 1.0, size=(0.8, 1.2),
                pots=2, pot_mat='clay_pot')
        # a stepped shoulder where the stack leans onto the wall
    elif spec.chimney == 'ridge':
        rx, rz = _ridge_stack_at(spec, zb, ztop)
        chimney(frame, material='brick_chimney', cap=stone, x=rx, z=rz, y0=top, y1=ridge_y + 1.1, size=(0.75, 0.75), pots=2,
                pot_mat='clay_pot')
    # ---- dormers (ridge parallel to the street only)
    if spec.ridge_axis == 'x' and spec.dormers and not spec.state:
        for k in range(spec.dormers):
            dx = W * (k + 0.5) / spec.dormers
            dormer(frame, x=dx, width=1.25, base_y=top + 0.55, wall_h=1.15, z_front_wall=ztop - 0.15 - 0.0,
                   y_eave=top, z_eave_front=ztop, main_pitch=spec.pitch, plaster=plaster, timber=timber,
                   tile=spec.roof, edge='roof_edge', frame_mat=timber, glass=glass, stream=stream.child('dor', k),
                   shutter_mat=shutter)
    if spec.awning and spec.shop:
        shop = next((o for o in _front_openings if o.kind == 'shop'), None)
        if shop is not None:
            from openglcontext_towns.props import awning
            awning(frame, x0=shop.s0 - 0.1, x1=shop.s1 + 0.1, y=shop.t1 + 0.35, z=zf[0], material=spec.awning)
    from openglcontext_towns.props import barrel, bracket_lantern
    for k in range(spec.lanterns if frame.detail == 0 else 0):
        bracket_lantern(frame, (W * (0.08 if k == 0 else 0.92), ys[1] - 0.6, zf[0]), (0, 0, 1))
    carriage_arch = next((o for o in _front_openings if o.kind == 'arch_way'), None)
    if carriage_arch is not None and frame.detail == 0:
        # a lantern on a bracket beside the arch, on the side away from the front door
        street_door = next((o for o in _front_openings if o.kind == 'door'), None)
        beside_high = street_door is None or street_door.s1 <= carriage_arch.s0
        x = carriage_arch.s1 + 0.3 if beside_high else carriage_arch.s0 - 0.3
        if 0.1 < x < W - 0.1:
            bracket_lantern(frame, (x, ys[1] - 0.45, zf[0]), (0, 0, 1), length=0.5)
    door_centre = next((o.s0 + o.s1 for o in _front_openings if o.kind == 'door'), 0.0) / 2

    def clear_of_ways(x: float) -> bool:
        return abs(x - door_centre) > 1.5 and (carriage_arch is None or not carriage_arch.s0 - 0.45 < x < carriage_arch.s1 + 0.45)

    for k in range(spec.barrels if frame.detail == 0 else 0):
        bs = stream.child('barrel', k)
        x = W * bs.uniform(0.05, 0.95)
        for _ in range(8):
            if clear_of_ways(x):
                break
            x = W * bs.uniform(0.05, 0.95)
        if not clear_of_ways(x):
            # a front too narrow to leave a spot clear of the door and the arch has no barrel
            continue
        barrel(frame, (x, 0.0, zf[0] + 0.5 + bs.uniform(0, 0.3)), bs.uniform(0.28, 0.36))
    if spec.sign and not spec.trade and frame.detail == 0:
        _hanging_sign(frame, W, ys[1] - 0.35, zf[0], stream.child('sign'))
    if spec.wing > 0.0 and spec.wing_depth > 1.5:
        _build_wing(frame, spec, stream.child('wing'), zb, massing=False)
    if spec.front_gable > 0.0 and n_storeys >= 2 and frame.detail <= 1:
        _front_gable(frame, spec, stream.child('fgable'), ys, zf, massing=False)
    if spec.turret and n_storeys >= 2 and frame.detail <= 1:
        _turret(frame, spec, ys, zf, stream.child('turret'))
    if spec.clock and frame.detail <= 1 and spec.ridge_axis == 'x':
        cupola(frame, W / 2, ridge_y - 0.1, (zb + ztop) / 2, roof=spec.roof)
    return {'ridge': ridge_y, 'eave': top}


def _ridge_stack_at(spec: HouseSpec, z_back: float, z_front: float) -> tuple[float, float]:
    """Where a chimney on the ridge stands, as (x, z): along a ridge parallel to the street at 0.3 of the width, and on the ridge of a
    roof whose ridge runs front to back at its middle (a hipped roof's ridge is short, so there it is the middle of the depth)."""
    middle = (z_back + z_front) / 2.0
    if spec.ridge_axis == 'x':
        return spec.width * 0.3, middle
    return spec.width / 2.0, middle if spec.hip else z_back + 0.35 * (z_front - z_back)


def _porch(frame: Frame, x0: float, x1: float, z: float, spec: HouseSpec, *, massing: bool = False) -> None:
    """A small gabled porch over a door: two posts, a roof with a ridge toward the street and a bench either side.

    ``massing`` builds the posts, the roof and its gable alone, for a house seen from further off.
    """
    cx = (x0 + x1) / 2
    half, reach, rise = 1.05, 1.1, 0.7
    base = 2.35
    for sx in (-1, 1):
        frame.box(spec.timber, np.array([cx + sx * half - 0.06, 0.0, z + reach - 0.06]), np.eye(3), (0.12, base, 0.12))
        if not massing:
            frame.box(spec.timber, np.array([cx + sx * half - 0.03, base - 0.05, z]), np.eye(3), (0.06, 0.06, reach))
    if not massing:
        frame.box(spec.timber, np.array([cx - half, base, z + reach - 0.05]), np.eye(3), (2 * half, 0.1, 0.1))
    cell = 30.0 if massing else 0.5
    for sx in (-1, 1):
        a = (cx + sx * (half + 0.2), base + 0.02, z)
        b = (cx + sx * (half + 0.2), base + 0.02, z + reach + 0.15)
        ridge_a, ridge_b = (cx, base + rise, z), (cx, base + rise, z + reach + 0.15)
        if sx > 0:
            frame.quad(spec.roof, a, b, ridge_b, ridge_a, cell=cell)
        else:
            frame.quad(spec.roof, ridge_a, ridge_b, b, a, cell=cell)
    frame.polygon(spec.plaster, [(cx - half - 0.2, base, z + reach + 0.1), (cx + half + 0.2, base, z + reach + 0.1), (cx, base + rise, z + reach + 0.1)])


def _pane(spec: HouseSpec, stream: Stream) -> str:
    """The glass of a window: lit from inside for the share of windows the hour of the town asks for."""
    return 'glass_lit' if spec.lit > 0.0 and stream.child('lit').chance(spec.lit) else 'glass'


def _wing_spans(spec: HouseSpec) -> list[tuple[float, float]]:
    """The stretches of the rear wall, along x, that wings stand against: one end, or both for a house round a court."""
    width = spec.width * spec.wing
    left, right = (0.0, width), (spec.width - width, spec.width)
    return [left, right] if spec.wing_side == 0 else [left] if spec.wing_side < 0 else [right]


def _back_openings(spec: HouseSpec, storey: int, width: float, height: float) -> list[Opening]:
    """The windows and the door of the rear wall, measured along the wall from its right-hand end (x = width), clear of any wing."""
    spans = [(width - hi - 0.3, width - lo + 0.3) for lo, hi in _wing_spans(spec)] if spec.wing > 0.0 and spec.wing_depth > 1.5 else []
    count = max(1, int(width / 2.6))
    out: list[Opening] = []
    door_slot = count // 2 if (storey == 0 and spec.back_door) else -1
    for k in range(count):
        c = width * (k + 0.5) / count
        if any(a < c + 0.7 and c - 0.7 < b for a, b in spans):
            continue
        if k == door_slot:
            out.append(Opening(c - 0.5, 0.0, c + 0.5, 2.0, 'door'))
        else:
            t0 = 0.95 if storey == 0 else height * 0.36
            out.append(Opening(c - 0.4, t0, c + 0.4, t0 + min(1.05, height * 0.42)))
    return out


def _wing_spec(spec: HouseSpec) -> HouseSpec:
    storeys = spec.storeys[:max(1, min(spec.wing_storeys, len(spec.storeys) - 1 if len(spec.storeys) > 1 else 1))]
    return replace(spec, width=spec.width * spec.wing, depth=spec.wing_depth, pictures='', storeys=storeys, jetty=(0.0,) * len(storeys),
                   ridge_axis='z', chimney='none', dormers=0, shop=False, sign=False, awning=None, lanterns=0, barrels=0,
                   oriel=None, arch=None, balcony=None, ext_stair=False, wing=0.0, wing_depth=0.0, foundation=spec.foundation + 0.2, pots=0.0,
                   ivy=min(spec.ivy, 0.2), hip=False, back_door=True, style=spec.style[:len(storeys)],
                   trade='', arcade=False, porch=False, civic=False, clock=False, cross_wing=0.0, cross_wing_proj=0.0,
                   annex_depth=0.0, bay=None, recess=0.0)


def _build_wing(frame: Frame, spec: HouseSpec, stream: Stream, z_back: float, *, massing: bool) -> None:
    """The wing against the rear wall, built in the main house's frame and displaced with it."""
    for k, (lo, _hi) in enumerate(_wing_spans(spec)):
        wing_frame = Frame(frame.mesh, frame.point((lo, 0.0, z_back)), 0.0, None, detail=frame.detail)
        wing_frame.rotation = frame.rotation
        if massing:
            build_massing(wing_frame, _wing_spec(spec), stream.child('w', k))
        else:
            build_house(wing_frame, _wing_spec(spec), stream.child('w', k))


def _front_gable(frame: Frame, spec: HouseSpec, stream: Stream, ys: list[float], zf: list[float], *, massing: bool) -> None:
    """A bay with a gable of its own on the front, carried on brackets from an upper storey and rising through the main roof."""
    k = 1 if len(spec.storeys) <= 2 else 2
    bay_w = max(2.6, spec.width * spec.front_gable)
    x0 = (spec.width - bay_w) * spec.front_gable_at
    # the bay's face stands clear of the main eaves, which hang out over the top storey's front, so the gable shows whole
    proj = max(0.55, zf[-1] - zf[k] + spec.eave_overhang + 0.35)
    storeys = (*spec.storeys[k:], 1.3)
    styles = (*spec.style[k:], spec.style[-1])[:len(storeys)]
    bay = replace(spec, width=bay_w, depth=proj + 3.4, pictures='', storeys=storeys, jetty=(0.0,) * len(storeys), ridge_axis='z',
                  roof_kind='gable', hip=False, chimney='none', dormers=0, shop=False, sign=False, awning=None, lanterns=0,
                  barrels=0, oriel=None, arch=None, balcony=None, ext_stair=False, wing=0.0, wing_depth=0.0, foundation=0.0,
                  pots=0.0, ivy=0.0, back_door=False, entrance=False, turret=0, front_gable=0.0, plinth=0.0, style=styles,
                  trade='', arcade=False, porch=False, civic=False, clock=False, cross_wing=0.0, cross_wing_proj=0.0, ground='plaster', stone_storeys=0,
                  annex_depth=0.0, bay=None, recess=0.0)
    bay_frame = Frame(frame.mesh, frame.point((x0, ys[k], zf[k] + proj)), 0.0, None, detail=frame.detail)
    bay_frame.rotation = frame.rotation
    if massing:
        build_massing(bay_frame, bay, stream)
        return
    build_house(bay_frame, bay, stream)
    jetty_underside(frame, spec.timber, spec.timber, x0, x0 + bay_w, zf[k], zf[k] + proj, ys[k], stream.child('brackets'),
                    bracket_xs=[x0 + 0.12, x0 + bay_w - 0.12])


def _turret_soffit(frame: Frame, x: float, y: float, z: float, inner: float, outer: float, sides: int, material: str) -> None:
    """The underside of a turret's cone roof: the ring between the shaft, of radius ``inner``, and the eaves of the cone, of ``outer``, facing down,
    which closes the roof to the walls of the shaft."""
    for k in range(sides):
        a0, a1 = 2 * math.pi * k / sides, 2 * math.pi * (k + 1) / sides
        frame.quad(material, (x + outer * math.cos(a0), y, z + outer * math.sin(a0)), (x + outer * math.cos(a1), y, z + outer * math.sin(a1)),
                   (x + inner * math.cos(a1), y, z + inner * math.sin(a1)), (x + inner * math.cos(a0), y, z + inner * math.sin(a0)), cell=10.0)


def _turret(frame: Frame, spec: HouseSpec, ys: list[float], zf: list[float], stream: Stream, *, massing: bool = False) -> None:
    """An eight-sided turret on a front corner from the first floor up past the eaves, on a corbel, under a cone roof.

    ``massing`` builds the outline alone: the plastered shaft and the cone, at the size of the full turret, for a house seen from far off.
    """
    r, sides = 1.05, 8
    x = -0.05 if spec.turret < 0 else spec.width + 0.05
    z = zf[1]
    y0, y1 = ys[1], ys[-1] + 1.7
    prism(frame, 'oak_dark', (x, y0 - 0.9, z), 0.22, 0.9, sides, radius_top=r * 0.97)
    prism(frame, spec.plaster, (x, y0, z), r, y1 - y0, sides)
    _turret_soffit(frame, x, y1, z, r, r + 0.42, sides, spec.roof_edge)
    if massing:
        prism(frame, spec.roof, (x, y1, z), r + 0.42, r * 2.6, sides, radius_top=0.04)
        return
    for y in (y0 + 0.05, y1 - 0.12):
        prism(frame, 'oak_dark', (x, y, z), r + 0.04, 0.14, sides)
    reach = r * math.cos(math.pi / sides) + 0.02
    for storey in range(len(spec.storeys) - 1):
        y = ys[1 + storey] + 1.3
        for k in range(sides):
            a = 2 * math.pi * k / sides + math.pi / sides
            nx, nz = math.cos(a), math.sin(a)
            if nz < 0.25 or (nx * (1 if spec.turret < 0 else -1)) > 0.5:
                continue
            c = np.array([x + reach * nx, y, z + reach * nz])
            t = np.array([-nz, 0.0, nx])
            pts = [c - t * 0.24 - UP * 0.42, c + t * 0.24 - UP * 0.42, c + t * 0.24 + UP * 0.42, c - t * 0.24 + UP * 0.42]
            outward = np.array([nx, 0.0, nz])
            if float(np.dot(cross(pts[1] - pts[0], pts[2] - pts[1]), outward)) < 0:
                pts = pts[::-1]
            frame.quad(_pane(spec, stream.child('pane', storey, k)), *[tuple(p) for p in pts], cell=0.5)
            rim = [p + outward * 0.012 for p in (c - t * 0.3 - UP * 0.5, c + t * 0.3 - UP * 0.5, c + t * 0.3 + UP * 0.5, c - t * 0.3 + UP * 0.5)]
            if float(np.dot(cross(rim[1] - rim[0], rim[2] - rim[1]), outward)) < 0:
                rim = rim[::-1]
            frame.quad('oak_dark', *[tuple(p - outward * 0.004) for p in rim], cell=0.5)
    prism(frame, spec.roof, (x, y1, z), r + 0.42, r * 2.6, sides, radius_top=0.04)
    prism(frame, 'gold', (x, y1 + r * 2.6, z), 0.07, 0.5, 6, radius_top=0.02)


def _shop_front(frame: Frame, wall: WallFrame, o: Opening, timber: str, shutter: str | None, trade: str = '') -> None:
    axes = np.stack([wall.right, wall.up, wall.normal])
    w = o.s1 - o.s0
    # interior is dark; a counter board lies folded down from the sill
    if not frame.hollow:
        frame.box('plain_dark', wall.at(o.s0, o.t0, -0.3), axes, (w, o.t1 - o.t0, 0.02))
    if trade == 'smithy':
        # the forge: a bed of coals glowing at the back of the open front
        frame.box('forge_glow', wall.at(o.s0 + w * 0.3, o.t0 + 0.05, -0.27), axes, (w * 0.4, 0.45, 0.02))
    frame.box(timber, wall.at(o.s0 - 0.02, o.t0 - 0.02, -0.02), axes, (w + 0.04, 0.05, 0.6), long_axis=0)
    beam(frame, timber, wall.at(o.s0 - 0.1, o.t1 + 0.08, 0.0), wall.at(o.s1 + 0.1, o.t1 + 0.08, 0.0), 0.2, 0.25, wall.normal)
    for s in (o.s0 - 0.05, o.s1 + 0.05, (o.s0 + o.s1) / 2):
        beam(frame, timber, wall.at(s, o.t0, 0.0), wall.at(s, o.t1, 0.0), 0.1, 0.14, wall.normal)
    if shutter:
        frame.box(shutter, wall.at(o.s0, o.t1 - 0.05, 0.05), axes, (w, 0.05, 0.5))


def _hanging_sign(frame: Frame, width: float, y: float, z: float, stream: Stream) -> None:
    x = width + 0.05
    axes = EYE
    frame.box('iron', np.array([x - 0.02, y, z + 0.0]), axes, (0.05, 0.05, 1.0))
    frame.box('iron', np.array([x - 0.02, y - 0.35, z + 0.85]), axes, (0.03, 0.4, 0.03))
    frame.box('sign_board', np.array([x - 0.04, y - 0.7, z + 0.55]), axes, (0.07, 0.6, 0.65))


def _plinth(frame: Frame, stone: str, wall: WallFrame, width: float, height: float, doors: list[Opening]) -> None:
    """A stone footing along the foot of a framed wall, broken at doors."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    breaks = sorted([(o.s0 - 0.05, o.s1 + 0.05) for o in doors])
    start = 0.0
    for a, b in breaks + [(width, width)]:
        if a - start > 0.05:
            frame.box(stone, wall.at(start, 0.0, -0.06), axes, (a - start, height, 0.17))
        start = b


def _doorway(frame: Frame, wall: WallFrame, o: Opening, timber: str) -> None:
    """A timber lining round an opening that has no door."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    w, h, lining = o.s1 - o.s0, o.t1 - o.t0, 0.07
    frame.box(timber, wall.at(o.s0, o.t0, -DOOR_REVEAL), axes, (lining, h, DOOR_REVEAL + 0.035), long_axis=1)
    frame.box(timber, wall.at(o.s1 - lining, o.t0, -DOOR_REVEAL), axes, (lining, h, DOOR_REVEAL + 0.035), long_axis=1)
    frame.box(timber, wall.at(o.s0, o.t1 - lining, -DOOR_REVEAL), axes, (w, lining, DOOR_REVEAL + 0.035), long_axis=0)


def _archway_front(frame: Frame, wall: WallFrame, o: Opening, timber: str, stone: str) -> None:
    """The mouth of a carriage passage: a heavy lintel on posts with curved braces, and a stone threshold."""
    axes = np.stack([wall.right, wall.up, wall.normal])
    w, h = o.s1 - o.s0, o.t1
    for s in (o.s0 - 0.12, o.s1 + 0.12):
        beam(frame, timber, wall.at(s, 0.0, 0.0), wall.at(s, h, 0.0), 0.3, 0.34, wall.normal)
    beam(frame, timber, wall.at(o.s0 - 0.3, h + 0.15, 0.0), wall.at(o.s1 + 0.3, h + 0.15, 0.0), 0.34, 0.4, wall.normal)
    for side in (-1, 1):
        base = o.s0 if side < 0 else o.s1
        beam(frame, timber, wall.at(base - side * 0.05, h - 0.9, 0.05), wall.at(base + side * 0.85, h - 0.05, 0.05), 0.14,
             0.2, wall.normal)
    frame.box(stone, wall.at(o.s0 - 0.15, -0.05, -0.8), axes, (w + 0.3, 0.1, 1.2))


def _passage(frame: Frame, o: Opening, z_back: float, z_front: float, plaster: str, timber: str, stone: bool, walls: bool = True) -> None:
    """The inside of a carriage passage: two walls unless ``walls`` is false, a ceiling of joists and a cobbled floor line.

    A house built with its inside has no walls here: the plan puts them where the rooms beside the passage have their doors.
    """
    h = o.t1
    left = WallFrame((o.s0, 0.0, z_front), (0, 0, -1))
    right = WallFrame((o.s1, 0.0, z_back), (0, 0, 1))
    if walls:
        wall_panel(frame, 'stone_warm' if stone else plaster, left, z_front - z_back, h, [], reveal=0.1)
        wall_panel(frame, 'stone_warm' if stone else plaster, right, z_front - z_back, h, [], reveal=0.1)
    frame.quad('oak_dark', (o.s0, h, z_back), (o.s1, h, z_back), (o.s1, h, z_front), (o.s0, h, z_front), cell=2.0)
    frame.quad('oak_dark', (o.s0, h, z_front), (o.s1, h, z_front), (o.s1, h, z_back), (o.s0, h, z_back)) if False else None
    k = 0.0
    while k < z_front - z_back:
        beam(frame, timber, np.array([o.s0, h - 0.1, z_back + k]), np.array([o.s1, h - 0.1, z_back + k]), 0.2, 0.2,
             np.array([0, 1.0, 0]))
        k += 0.7
    frame.quad('cobble_warm', (o.s0, 0.01, z_front), (o.s1, 0.01, z_front), (o.s1, 0.01, z_back), (o.s0, 0.01, z_back),
               cell=4.0)


class Stair(NamedTuple):
    """An outside stair: where its door is along the wall, the end it climbs from and how many steps it has."""

    door: float
    from_right: bool
    steps: int


UP = np.array([0.0, 1.0, 0.0])
STAIR_RISE = 0.18
STAIR_TREAD = 0.27
STAIR_DEPTH = 1.05
DOOR_WIDTH = 1.0


def _plan_stair(width: float, ground_door: Opening, floor: float) -> Stair | None:
    """Where an outside stair to the first floor goes, or None when the wall is too short to hold it beside the ground door.

    The stair climbs along the front wall from the end of the wall away from the ground door, so it never crosses it.
    """
    steps = int(math.ceil(floor / STAIR_RISE))
    run = steps * STAIR_TREAD
    from_right = ground_door.s0 < width / 2
    if from_right:
        door_s0 = width - DOOR_WIDTH - 0.4
        if door_s0 - 0.2 - run < ground_door.s1 + 0.4:
            return None
    else:
        door_s0 = 0.4
        if door_s0 + DOOR_WIDTH + 0.2 + run > ground_door.s0 - 0.4:
            return None
    return Stair(door_s0, from_right, steps)


def _reach(stair: Stair, width: float) -> tuple[float, float]:
    """The stretch of front wall a stair covers, along the wall."""
    run = stair.steps * STAIR_TREAD
    if stair.from_right:
        return stair.door - 0.2 - run, width
    return 0.0, stair.door + DOOR_WIDTH + 0.2 + run


def _outside_stair(frame: Frame, stair: Stair, z_front: float, floor: float, width: float) -> None:
    """The stone stair and landing against the front wall that :func:`_stair_door` made a door for."""
    s0, steps = stair.door, stair.steps
    landing_a, landing_b = (s0 - 0.2, width - 0.05) if stair.from_right else (0.05, s0 + DOOR_WIDTH + 0.2)
    frame.box('stone_blocks', np.array([landing_a, -0.3, z_front]), EYE, (landing_b - landing_a, floor + 0.3, STAIR_DEPTH + 0.15))
    frame.box('stone_step', np.array([landing_a, floor - 0.04, z_front]), EYE, (landing_b - landing_a, 0.06, STAIR_DEPTH + 0.2))
    for k in range(steps - 1):
        top = (k + 1) * floor / steps
        x0 = landing_a - (steps - k) * STAIR_TREAD if stair.from_right else landing_b + (steps - k - 1) * STAIR_TREAD
        frame.box('stone_blocks', np.array([x0, -0.3, z_front]), EYE, (STAIR_TREAD, top + 0.3, STAIR_DEPTH))
        frame.box('stone_step', np.array([x0, top - 0.04, z_front]), EYE, (STAIR_TREAD + 0.02, 0.05, STAIR_DEPTH + 0.06))
    # a low parapet along the outer edge of the landing
    frame.box('stone_blocks', np.array([landing_a, floor, z_front + STAIR_DEPTH + 0.1]), EYE, (landing_b - landing_a, 0.9, 0.2))


def _foundation(frame: Frame, stone: str, width: float, depth: float, drop: float, z_front: float, z_back: float) -> None:
    """A stone footing under the whole footprint, down to where the ground is."""
    frame.box(stone, np.array([-0.06, -drop, z_back - 0.06]), EYE, (width + 0.12, drop, z_front - z_back + 0.12))


def _massing_windows(frame: Frame, width: float, z_fronts: Sequence[float], z_back: float, ys: list[float], storeys: Sequence[int], *,
                     front: bool = True, back: bool = True) -> None:
    """Dark panes on the front and back walls of the ``storeys`` built as plain walls, and a door in the front of the ground floor, so a far house is
    not a blank box. ``z_fronts`` is the front wall of each storey, the first the ground floor's."""
    count = max(1, int(width / 2.3))
    for storey in storeys:
        z_front = z_fronts[storey + 1]
        y0 = ys[storey] + (0.9 if storey == 0 else 0.8)
        y1 = min(y0 + 1.2, ys[storey + 1] - 0.3)
        for k in range(count):
            x = width * (k + 0.5) / count
            if storey == 0 and k == 0:
                if front:
                    frame.quad('door_oak', (x - 0.5, 0.0, z_front + 0.03), (x + 0.5, 0.0, z_front + 0.03),
                               (x + 0.5, 2.0, z_front + 0.03), (x - 0.5, 2.0, z_front + 0.03), cell=2.0)
                continue
            if front:
                frame.quad('glass', (x - 0.45, y0, z_front + 0.03), (x + 0.45, y0, z_front + 0.03),
                           (x + 0.45, y1, z_front + 0.03), (x - 0.45, y1, z_front + 0.03), cell=2.0)
            if back:
                frame.quad('glass', (x + 0.45, y0, z_back - 0.03), (x - 0.45, y0, z_back - 0.03),
                           (x - 0.45, y1, z_back - 0.03), (x + 0.45, y1, z_back - 0.03), cell=2.0)


def build_massing(frame: Frame, spec: HouseSpec, stream: Stream) -> dict[str, float]:
    """A building as walls and a roof only, for the far distance.

    A timber or plaster house is painted: each storey of each wall is one quad carrying the facade bays of
    :mod:`openglcontext_towns.facades` (posts, rails, windows and shutters), the front standing out at its jetties.
    """
    W, D = spec.width, spec.depth
    ys = [0.0]
    for height in spec.storeys:
        ys.append(ys[-1] + height)
    top = ys[-1]
    zf = 0.0
    zfs = [0.0]
    for k in range(len(spec.storeys)):
        zfs.append(zfs[-1] + (spec.jetty[k] if k < len(spec.jetty) else 0.0))
    jet = zfs[len(spec.storeys)]
    zb = -D
    plaster = spec.plaster
    if spec.foundation > 0.01 and spec.stone in frame.mesh.materials:
        _foundation(frame, spec.stone, W, D, spec.foundation, zf, zb)
    stone_walls = spec.facade == 'stone' and spec.stone in frame.mesh.materials
    ends = spec.stone if stone_walls else plaster                  # what the walls and the gable ends are made of when they are not painted
    tone = plaster[8:] if plaster.startswith('plaster_') else ''
    painted = spec.facade != 'stone' and 'facade_%s_panel' % tone in frame.mesh.materials
    stone = spec.stone if spec.stone in frame.mesh.materials else ends
    bays = max(1, round(W / BAY))
    plain_storeys: list[int] = []
    def worn(view: str) -> str:
        name = '%s_%s' % (view, spec.pictures)
        return name if spec.pictures and name in frame.mesh.materials else ''

    picture, back_picture, left_picture, right_picture = worn('front'), worn('back'), worn('left'), worn('right')
    reach = jet + D                                                      # the length of the side walls, from the back to the front of the top storey
    for i in range(len(spec.storeys)):
        y0, y1 = ys[i], ys[i + 1]
        z = zfs[i + 1]
        # a wall wearing its picture is that storey's part of the picture of the full build seen from that side, the horizontal
        # coordinate along the wall as the viewer sees it; the walls that wear none are built below
        v0, v1 = 1.0 - y0 / top, 1.0 - y1 / top
        if picture:
            frame.quad(picture, (0.0, y0, z), (W, y0, z), (W, y1, z), (0.0, y1, z), cell=30.0, uv=[(0.0, v0), (1.0, v0), (1.0, v1), (0.0, v1)])
        if back_picture:
            frame.quad(back_picture, (W, y0, zb), (0.0, y0, zb), (0.0, y1, zb), (W, y1, zb), cell=30.0, uv=[(0.0, v0), (1.0, v0), (1.0, v1), (0.0, v1)])
        if right_picture:
            u = (jet - z) / reach
            frame.quad(right_picture, (W, y0, z), (W, y0, zb), (W, y1, zb), (W, y1, z), cell=30.0, uv=[(u, v0), (1.0, v0), (1.0, v1), (u, v1)])
        if left_picture:
            u = (z - zb) / reach
            frame.quad(left_picture, (0.0, y0, zb), (0.0, y0, z), (0.0, y1, z), (0.0, y1, zb), cell=30.0, uv=[(0.0, v0), (u, v0), (u, v1), (0.0, v1)])
        # what each storey of the full build is: stone below a stone ground or in a stone storey, flat plaster in a plastered house, timber framing
        stone_storey = spec.facade == 'stone' or (i == 0 and spec.ground == 'stone') or i < spec.stone_storeys
        if stone_storey or spec.facade == 'plaster' or not painted:
            material = stone if stone_storey else plaster if spec.facade == 'plaster' else ends
            corners = [(0.0, z), (W, z), (W, zb), (0.0, zb)]
            skipped = (bool(picture), bool(right_picture), bool(back_picture), bool(left_picture))
            for side, ((xa, za), (xb, zc)) in enumerate(zip(corners, corners[1:] + corners[:1])):
                if skipped[side]:
                    continue                                                      # that wall is the picture's
                frame.quad(material, (xa, y0, za), (xb, y0, zc), (xb, y1, zc), (xa, y1, za), cell=30.0)
            plain_storeys.append(i)
        else:
            wall_style = spec.style[min(i, len(spec.style) - 1)] if spec.style else 'panel'
            timber = TIMBER_SUFFIX.get(spec.timber, '')
            facade, wall = 'facade_%s_%s%s' % (tone, wall_style, timber), 'wall_%s_%s%s' % (tone, wall_style, timber)
            if facade not in frame.mesh.materials:
                facade, wall = 'facade_%s_panel%s' % (tone, timber), 'wall_%s_panel%s' % (tone, timber)
            side_bays = float(max(1, round((z - zb) / BAY)))
            if not picture:
                frame.quad(facade, (0.0, y0, z), (W, y0, z), (W, y1, z), (0.0, y1, z), cell=30.0,
                           uv=[(0.0, 1.0), (float(bays), 1.0), (float(bays), 0.0), (0.0, 0.0)])
            if not back_picture:
                frame.quad(facade, (W, y0, zb), (0.0, y0, zb), (0.0, y1, zb), (W, y1, zb), cell=30.0,
                           uv=[(0.0, 1.0), (float(bays), 1.0), (float(bays), 0.0), (0.0, 0.0)])
            if not right_picture:
                frame.quad(wall, (W, y0, z), (W, y0, zb), (W, y1, zb), (W, y1, z), cell=30.0,
                           uv=[(0.0, 1.0), (side_bays, 1.0), (side_bays, 0.0), (0.0, 0.0)])
            if not left_picture:
                frame.quad(wall, (0.0, y0, zb), (0.0, y0, z), (0.0, y1, z), (0.0, y1, zb), cell=30.0,
                           uv=[(0.0, 1.0), (side_bays, 1.0), (side_bays, 0.0), (0.0, 0.0)])
        if i > 0 and zfs[i + 1] > zfs[i] + 1e-3:
            frame.quad('oak_dark', (0.0, y0, zfs[i + 1]), (W, y0, zfs[i + 1]), (W, y0, zfs[i]), (0.0, y0, zfs[i]), cell=4.0)
    _massing_windows(frame, W, zfs, zb, ys, plain_storeys, front=not picture, back=not back_picture)
    if 0 not in plain_storeys and not picture:
        frame.quad('door_oak', (0.1 + 0.5 * W / bays - 0.5, 0.0, zfs[1] + 0.03), (0.1 + 0.5 * W / bays + 0.5, 0.0, zfs[1] + 0.03),
                   (0.1 + 0.5 * W / bays + 0.5, 2.05, zfs[1] + 0.03), (0.1 + 0.5 * W / bays - 0.5, 2.05, zfs[1] + 0.03), cell=2.0)
    # the openings of the ground floor that are open at full detail: a carriage arch, the bays of an arcade
    front = zfs[1] + 0.04
    openings: list[tuple[float, float, float]] = []
    if spec.arch is not None:
        as0 = max(0.4, min(W - spec.arch_width - 0.4, spec.arch * W - spec.arch_width / 2))
        openings.append((as0, as0 + spec.arch_width, spec.arch_height))
    if spec.arcade and 'opening_dark' in frame.mesh.materials:
        centres = arcade_bays(W)
        half = (centres[1] - centres[0]) / 2 - 0.35
        openings.extend((c - half, c + half, min(spec.storeys[0] - 0.4, 3.0)) for c in centres)
    for x0, x1, height in (() if picture else openings):
        if 'opening_dark' in frame.mesh.materials:
            frame.quad('opening_dark', (x0, 0.0, front), (x1, 0.0, front), (x1, height, front), (x0, height, front), cell=30.0)
    if spec.porch and not spec.arcade:
        arch = None if spec.arch is None else (openings[0][0], openings[0][1])
        _porch(frame, *front_door_span(W, spec.door_x, arch), zfs[1], spec, massing=True)
    if spec.wing > 0.0 and spec.wing_depth > 1.5:
        _build_wing(frame, spec, stream, zb, massing=True)
    if spec.front_gable > 0.0 and len(spec.storeys) >= 2:
        _front_gable(frame, spec, stream.child('fgable'), ys, zfs, massing=True)
    if spec.turret and len(spec.storeys) >= 2:
        _turret(frame, spec, ys, zfs, stream.child('turret'), massing=True)
    shaped = spec.roof_kind != 'gable' and spec.ridge_axis == 'x' and not spec.hip
    if spec.state:
        roof = (burnt_roof(frame, spec, z_back=zb, z_front=zf + jet * 0.5, top=top, stream=stream.child('rafters')) if spec.state == 'burnt'
                else {'ridge': 0.0})
        wall_tops(frame, spec, z_back=zb, z_front=zf + jet * 0.5, top=top)
        if spec.state == 'ruin':
            rubble(frame, W, zb, zf + jet * 0.5, stream.child('rubble'))
    elif shaped:
        built = rectangle_roof(frame, x0=0.0, x1=W, z_back=zb, z_front=zf + jet * 0.5, y_plate=top, over=spec.eave_overhang,
                               gable_over=spec.gable_overhang, pitch=spec.pitch, kind=spec.roof_kind, tile=spec.roof,
                               edge_material=spec.roof_edge, thick=spec.roof_thick, wall_material=ends)
        roof = {'ridge': built.ridge}
    else:
        roof = gable_roof(frame, tile=spec.roof, edge=spec.roof_edge, thick=spec.roof_thick, x0=0.0, x1=W,
                          z_back=zb, z_front=zf + jet * 0.5, y_eave=top, ridge_axis=spec.ridge_axis, pitch=spec.pitch,
                          eave_over=spec.eave_overhang, gable_over=spec.gable_overhang if not spec.hip else spec.eave_overhang,
                          ridge_cap=None, cell=30.0, hip=spec.hip)
    if not spec.hip and not shaped and spec.state != 'ruin':
        # the triangular end walls under the gables, so a far roof is not open at its ends
        for front in (True, False):
            gable_infill(frame, plaster=ends, timber=spec.timber, x0=0.0, x1=W, z_back=zb, z_front=zf + jet * 0.5, y_eave=top,
                         ridge_axis=spec.ridge_axis, pitch=spec.pitch, front=front, stream=stream.child('gable', int(front)),
                         framed=False)
    if spec.chimney != 'none':
        side = spec.chimney == 'side'
        base = 0.0 if side else top
        if side:
            cx, cz = (W + 0.2 if stream.child('chim').chance(0.5) else -1.0), zb + D * 0.45
        else:
            cx, cz = _ridge_stack_at(spec, zb, zf + jet * 0.5)
            cx, cz = cx - 0.4, cz - 0.55
        frame.box('stone_warm', (cx, base, cz), np.eye(3), (0.8, top + roof['ridge'] + 0.9 - base, 1.1), cell=30.0)
    if spec.clock and spec.ridge_axis == 'x' and not spec.state:
        cupola(frame, W / 2, top + roof['ridge'] - 0.1, (zb + zf + jet * 0.5) / 2, roof=spec.roof)
    return {'ridge': top + roof['ridge'], 'eave': top}
