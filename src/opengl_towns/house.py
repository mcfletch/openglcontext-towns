"""A timber-framed or stone town house assembled from the kit."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from opengl_towns.frame import Frame
from opengl_towns.parts import (
    arched_doorway, oriel,
    EYE, Opening, WallFrame, beam, chimney, dormer, door, gable_infill, gable_roof, jetty_underside,
    timber_frame, wall_panel, window,
)
from opengl_towns.rng import Stream

__all__ = ['HouseSpec', 'build_house']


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
    gable_overhang: float = 0.3
    hip: bool = False
    oriel: float | None = None
    awning: str | None = None
    lanterns: int = 0
    barrels: int = 0
    plinth: float = 0.5
    eave_overhang: float = 0.5
    rear: bool = True
    notes: dict[str, str] = field(default_factory=dict)


def _windows(spec: HouseSpec, storey: int, width: float, stream: Stream, *, front: bool) -> list[Opening]:
    height = spec.storeys[storey]
    count = max(1, int(width / 1.9)) if front else max(0, int(width / 2.6))
    wins = []
    ww = 0.78 if storey == 0 else 0.85
    wh = min(1.05, height * 0.42)
    t0 = height * (0.36 if storey else 0.38)
    for k in range(count):
        c = width * (k + 0.5) / count
        wins.append(Opening(c - ww / 2, t0, c + ww / 2, t0 + wh))
    return wins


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
    shutter = spec.shutters
    glass = 'glass'
    for i in range(n_storeys):
        y0, h = ys[i], spec.storeys[i]
        z_front = zf[i]
        stone_ground = (i == 0 and spec.ground == 'stone') or i < spec.stone_storeys
        wall_mat = stone if stone_ground else plaster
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
        if i == 0:
            door_w = 1.0
            ds = max(0.35, min(W - door_w - 0.35, spec.door_x * W))
            door_o = Opening(ds, 0.0, ds + door_w, 2.05, 'door')
            openings = [o for o in openings if not o.overlaps(door_o.s0, 0, door_o.s1, 9, 0.35)]
            if spec.shop:
                sx0 = ds + door_w + 0.5
                shop_o = Opening(sx0, 0.95, W - 0.45, 2.3, 'shop')
                openings = [o for o in openings if not o.overlaps(shop_o.s0, 0, shop_o.s1, 9, 0.25)]
                if shop_o.s1 - shop_o.s0 > 0.8:
                    openings.append(shop_o)
            openings.append(door_o)
            _front_openings = openings
        if stone_ground:
            wall_panel(frame, stone, fw, W, h, openings, reveal=0.2)
        else:
            timber_frame(frame, fw, W, h, openings, stream.child('ft', i), timber=timber, plaster=plaster,
                         style=wall_style)
            if i == 0 and spec.plinth > 0:
                _plinth(frame, stone, fw, W, spec.plinth, [o for o in openings if o.kind == 'door'])
        for o in openings:
            if o.kind == 'door':
                door(frame, fw, o, door_mat='door_oak', iron='iron', frame_mat=timber, stone='stone_step')
                if stone_ground:
                    arched_doorway(frame, fw, o, stone='stone_blocks')
            elif o.kind == 'shop':
                _shop_front(frame, fw, o, timber, shutter)
            elif o.kind == 'oriel':
                oriel(frame, fw, o.s0, o.s1, o.t0, o.t1, stream.child('oriel'), timber=timber, plaster=plaster,
                      glass=glass, tile=spec.roof, edge='roof_edge')
            else:
                frame_reveal = 0.2 if stone_ground else 0.14
                window(frame, fw, o, stream.child('win', i), frame_mat=timber, glass=glass, shutter_mat=shutter,
                       shutters='open' if shutter else 'none', reveal=frame_reveal,
                       flower_box=timber if (spec.flowers and i == 1) else None)
        if stone_ground:
            # oak lintels over openings
            for o in openings:
                if o.kind != 'shop':
                    beam(frame, timber, fw.at(o.s0 - 0.1, o.t1 + 0.08, 0.0), fw.at(o.s1 + 0.1, o.t1 + 0.08, 0.0),
                         0.16, 0.2, fw.normal)
        # ---- side and back walls
        side_len = z_front - zb
        for tag, o_pt, right in (('R', (W, y0, z_front), (0, 0, -1)), ('L', (0, y0, zb), (0, 0, 1))):
            sw = WallFrame(o_pt, right)
            wins = [Opening(side_len * k / 2 + side_len / 4 - 0.4, h * 0.38, side_len * k / 2 + side_len / 4 + 0.4,
                            h * 0.38 + min(1.0, h * 0.4)) for k in range(2)] if (i > 0 and side_len > 4) else []
            if stone_ground:
                wall_panel(frame, stone, sw, side_len, h, wins, reveal=0.2)
            else:
                timber_frame(frame, sw, side_len, h, wins, stream.child('fs' + tag, i), timber=timber,
                             plaster=plaster, style=wall_style)
                if i == 0 and spec.plinth > 0:
                    _plinth(frame, stone, sw, side_len, spec.plinth, [])
            for o in wins:
                window(frame, sw, o, stream.child('ws' + tag, i), frame_mat=timber, glass=glass, shutter_mat=shutter,
                       shutters='open' if shutter else 'none')
        bw = WallFrame((W, y0, zb), (-1, 0, 0))
        bwins = [Opening(W * 0.5 - 0.4, h * 0.38, W * 0.5 + 0.4, h * 0.38 + min(1.0, h * 0.4))] if i > 0 else []
        if stone_ground:
            wall_panel(frame, stone, bw, W, h, bwins, reveal=0.2)
        else:
            timber_frame(frame, bw, W, h, bwins, stream.child('fb', i), timber=timber, plaster=plaster,
                         style=wall_style)
        for o in bwins:
            window(frame, bw, o, stream.child('wb', i), frame_mat=timber, glass=glass)
        # ---- overhang of this storey over the one below
        if i > 0 and zf[i] > zf[i - 1] + 1e-3:
            brackets = [0.0, W] if W < 6 else [0.0, W / 2, W]
            jetty_underside(frame, timber, timber, 0.0, W, zf[i - 1] - 0.0, zf[i], y0, stream.child('jet', i),
                            bracket_xs=[b if 0.05 < b < W - 0.05 else (0.12 if b == 0 else W - 0.12) for b in brackets])
    # ---- roof
    top = ys[-1]
    ztop = zf[-1]
    roof = gable_roof(frame, tile=spec.roof, edge=spec.roof_edge, thick=spec.roof_thick, x0=0.0, x1=W, z_back=zb, z_front=ztop, y_eave=top,
                      ridge_axis=spec.ridge_axis, pitch=spec.pitch, eave_over=spec.eave_overhang,
                      gable_over=spec.eave_overhang if spec.hip else spec.gable_overhang,
                      ridge_cap=spec.roof + '_ridge', cell=0.45, hip=spec.hip)
    weathering = frame.weathering
    if weathering is not None:
        if spec.ridge_axis == 'x':
            weathering.set_roof(0.05 + 0.07 * weathering.age, top, top + roof['ridge'], (0.0, W), 0)
        else:
            weathering.set_roof(0.05 + 0.07 * weathering.age, top, top + roof['ridge'], (zb, ztop), 2)
    for front in (() if spec.hip else (True, False)):
        gable_infill(frame, plaster=plaster, timber=timber, x0=0.0, x1=W, z_back=zb, z_front=ztop, y_eave=top,
                     ridge_axis=spec.ridge_axis, pitch=spec.pitch, front=front, stream=stream.child('gable', int(front)),
                     framed=True)
    # ---- chimney
    ridge_y = top + roof['ridge']
    if spec.chimney == 'side':
        side = 1 if stream.child('chim').chance(0.5) else -1
        cx = W + 0.35 if side > 0 else -0.35
        chimney(frame, material=stone, cap=stone, x=cx, z=zb + D * 0.45, y0=0.0, y1=ridge_y + 1.0, size=(0.8, 1.2),
                pots=2, pot_mat='clay_pot')
        # a stepped shoulder where the stack leans onto the wall
    elif spec.chimney == 'ridge':
        chimney(frame, material='brick_chimney', cap=stone, x=W * 0.3, z=(zb + ztop) / 2, y0=ridge_y - 1.0,
                y1=ridge_y + 1.1, size=(0.75, 0.75), pots=2, pot_mat='clay_pot')
    # ---- dormers (ridge parallel to the street only)
    if spec.ridge_axis == 'x' and spec.dormers:
        for k in range(spec.dormers):
            dx = W * (k + 0.5) / spec.dormers
            dormer(frame, x=dx, width=1.25, base_y=top + 0.55, wall_h=1.15, z_front_wall=ztop - 0.15 - 0.0,
                   y_eave=top, z_eave_front=ztop, main_pitch=spec.pitch, plaster=plaster, timber=timber,
                   tile=spec.roof, edge='roof_edge', frame_mat=timber, glass=glass, stream=stream.child('dor', k),
                   shutter_mat=shutter)
    if spec.awning and spec.shop:
        shop = next((o for o in _front_openings if o.kind == 'shop'), None)
        if shop is not None:
            from opengl_towns.props import awning
            awning(frame, x0=shop.s0 - 0.1, x1=shop.s1 + 0.1, y=shop.t1 + 0.35, z=zf[0], material=spec.awning)
    from opengl_towns.props import bracket_lantern, barrel
    for k in range(spec.lanterns):
        bracket_lantern(frame, (W * (0.08 if k == 0 else 0.92), ys[1] - 0.6, zf[0]), (0, 0, 1))
    for k in range(spec.barrels):
        bs = stream.child('barrel', k)
        barrel(frame, (W * bs.uniform(0.05, 0.95), 0.0, zf[0] + 0.5 + bs.uniform(0, 0.3)), bs.uniform(0.28, 0.36))
    if spec.sign:
        _hanging_sign(frame, W, ys[1] - 0.35, zf[0], stream.child('sign'))
    return {'ridge': ridge_y, 'eave': top}


def _shop_front(frame: Frame, wall: WallFrame, o: Opening, timber: str, shutter: str | None) -> None:
    axes = np.stack([wall.right, wall.up, wall.normal])
    w = o.s1 - o.s0
    # interior is dark; a counter board lies folded down from the sill
    frame.box('plain_dark', wall.at(o.s0, o.t0, -0.3), axes, (w, o.t1 - o.t0, 0.02))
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
            frame.box(stone, wall.at(start, 0.0, -0.06), axes, (a - start, height, 0.13))
        start = b
