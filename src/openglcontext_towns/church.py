"""A parish church: a west tower with a banded spire, a nave with aisles and clerestory, a porch and a chancel."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.gothic import arch_rect, facing, gothic_doorway, lancet_window
from openglcontext_towns.parts import (
    EYE,
    Opening,
    WallFrame,
    beam,
    gable_infill,
    gable_roof,
    prism,
    wall_panel,
)
from openglcontext_towns.rng import Stream

__all__ = ['build_church']

STONE = 'stone_blocks'
RUBBLE = 'stone_warm'
UP = np.array([0.0, 1.0, 0.0])
#: What the inside of a wall is faced with, and how thick the walls are, metres.
INNER = 'plaster_white'
THICKNESS = 0.5


def _wall(frame: Frame, material: str, wall: WallFrame, width: float, height: float, openings: Sequence[Opening] = (),
          reveal: float = 0.12) -> None:
    """A wall faced on both sides: ``wall_panel`` outside, and the same openings in a plastered face inside."""
    wall_panel(frame, material, wall, width, height, openings, reveal=reveal)
    back = WallFrame(wall.at(width, 0.0, -THICKNESS), -wall.right, wall.up)
    wall_panel(frame, INNER, back, width, height, [replace(o, s0=width - o.s1, s1=width - o.s0) for o in openings],
               reveal=reveal)


def _axes(wall: WallFrame) -> np.ndarray:
    return np.stack([wall.right, wall.up, wall.normal])


def _buttress(frame: Frame, wall: WallFrame, s: float, height: float, stages: int = 3, width: float = 0.72,
              reach: float = 0.95) -> None:
    """A stepped buttress: each stage narrower and shallower, capped by a sloping weathering."""
    axes = _axes(wall)
    y0 = 0.0
    for k in range(stages):
        y1 = height * (k + 1) / stages
        w = width * (1.0 - 0.12 * k)
        proj = reach * (1.0 - 0.3 * k)
        nxt = reach * (1.0 - 0.3 * (k + 1)) if k + 1 < stages else 0.0
        frame.box(STONE, wall.at(s - w / 2, y0, -0.03), axes, (w, y1 - y0, proj + 0.03))
        a = 0.28
        frame.quad(STONE, wall.at(s - w / 2, y1, proj), wall.at(s + w / 2, y1, proj),
                   wall.at(s + w / 2, y1 + a, max(nxt, 0.0) if k + 1 < stages else 0.0),
                   wall.at(s - w / 2, y1 + a, max(nxt, 0.0) if k + 1 < stages else 0.0), cell=1.0)
        y0 = y1


def _string_course(frame: Frame, half: float, y: float, thickness: float = 0.26, over: float = 0.12) -> None:
    frame.box(STONE, np.array([-half - over, y - thickness / 2, -half - over]), EYE,
              (2 * half + 2 * over, thickness, 2 * half + 2 * over))


def _quoins(frame: Frame, walls: list[WallFrame], width: float, height: float, start: float = 0.0) -> None:
    """Dressed corner stones, long and short in turn, down both faces of every corner."""
    for wall in walls:
        axes = _axes(wall)
        t = start
        k = 0
        while t < height - 0.3:
            long_stone = k % 2 == 0
            ext = 0.7 if long_stone else 0.42
            frame.box(STONE, wall.at(0.0, t, 0.0), axes, (ext, 0.5, 0.06))
            frame.box(STONE, wall.at(width - ext, t, 0.0), axes, (ext, 0.5, 0.06))
            t += 0.56
            k += 1


def _clock(frame: Frame, wall: WallFrame, c: float, t: float, r: float) -> None:
    pts = [wall.at(c + r * math.cos(2 * math.pi * k / 28), t + r * math.sin(2 * math.pi * k / 28), 0.05)
           for k in range(28)]
    frame.polygon('clock_face', [tuple(p) for p in pts], u_axis=wall.right, v_up=wall.up)
    for k in range(28):
        a0, a1 = 2 * math.pi * k / 28, 2 * math.pi * (k + 1) / 28
        beam(frame, 'gold', wall.at(c + r * math.cos(a0), t + r * math.sin(a0), 0.06),
             wall.at(c + r * math.cos(a1), t + r * math.sin(a1), 0.06), 0.1, 0.07, wall.normal)
    for h in range(12):
        a = 2 * math.pi * h / 12
        beam(frame, 'iron', wall.at(c + r * 0.78 * math.cos(a), t + r * 0.78 * math.sin(a), 0.07),
             wall.at(c + r * 0.9 * math.cos(a), t + r * 0.9 * math.sin(a), 0.07), 0.05, 0.03, wall.normal)
    beam(frame, 'iron', wall.at(c, t, 0.09), wall.at(c + r * 0.55 * math.cos(1.0), t + r * 0.55 * math.sin(1.0), 0.09),
         0.06, 0.03, wall.normal)
    beam(frame, 'iron', wall.at(c, t, 0.1), wall.at(c + r * 0.8 * math.cos(-0.6), t + r * 0.8 * math.sin(-0.6), 0.1),
         0.04, 0.03, wall.normal)


def _crenellations(frame: Frame, wall: WallFrame, length: float, y: float) -> None:
    axes = _axes(wall)
    n = max(3, round(length / 0.95))
    pitch = length / n
    for k in range(n):
        frame.box(STONE, wall.at(k * pitch + 0.08, y, -0.3), axes, (pitch * 0.58, 0.75, 0.3))
    frame.box(STONE, wall.at(0.0, y - 0.25, -0.34), axes, (length, 0.28, 0.4))


def _spire(frame: Frame, y0: float, radius: float, height: float, stream: Stream, material: str = 'roof_slate') -> None:
    """An octagonal spire: faces at the cardinal points, rib at every angle, bands and two tiers of lucarnes."""
    vs = [(radius * math.cos(math.pi / 8 + k * math.pi / 4), radius * math.sin(math.pi / 8 + k * math.pi / 4))
          for k in range(8)]
    tip = (0.0, y0 + height, 0.0)
    for k in range(8):
        a, b = vs[k], vs[(k + 1) % 8]
        frame.polygon(material, [(b[0], y0, b[1]), (a[0], y0, a[1]), tip], u_axis=np.array([a[0] - b[0], 0.0, a[1] - b[1]]))
    for k in range(8):
        a = vs[k]
        beam(frame, STONE, np.array([a[0], y0, a[1]]), np.array([0.02, y0 + height, 0.02]), 0.13, 0.1,
             np.array([a[0], 0.0, a[1]]))
    for frac in (0.18, 0.42, 0.66, 0.84):
        r = radius * (1 - frac) + 0.05
        h = y0 + height * frac
        for k in range(8):
            a0, a1 = math.pi / 8 + k * math.pi / 4, math.pi / 8 + (k + 1) * math.pi / 4
            beam(frame, STONE, np.array([r * math.cos(a0), h, r * math.sin(a0)]),
                 np.array([r * math.cos(a1), h, r * math.sin(a1)]), 0.1, 0.1, UP)
    for tier, frac in enumerate((0.2, 0.52)):
        for face in range(4):
            phi = face * math.pi / 2 + (math.pi / 4 if tier else 0.0)
            apothem = radius * math.cos(math.pi / 8) * (1 - frac)
            radial = np.array([math.cos(phi), 0.0, math.sin(phi)])
            t = np.array([math.sin(phi), 0.0, -math.cos(phi)])
            axes = np.stack([t, UP, radial])
            base = np.array([0.0, y0 + height * frac, 0.0]) + radial * (apothem - 0.12)
            w = 0.5 - 0.1 * tier
            frame.box(STONE, base - t * w / 2, axes, (w, 0.75, 0.42))
            frame.box('plain_dark', base - t * (w * 0.3) + UP * 0.12 + radial * 0.42, axes, (w * 0.6, 0.45, 0.02))
            # a little gable over the lucarne
            ridge = base + UP * 1.1 + radial * 0.22
            apex = ridge
            lo_a = base - t * (w / 2 + 0.05) + UP * 0.75 + radial * 0.46
            lo_b = base + t * (w / 2 + 0.05) + UP * 0.75 + radial * 0.46
            back = base + UP * 0.75 - radial * 0.0
            frame.polygon(material, [tuple(lo_a), tuple(lo_b), tuple(apex)])
            frame.polygon(material, [tuple(back - t * (w / 2 + 0.05)), tuple(lo_a), tuple(apex)][::-1])
            frame.polygon(material, [tuple(lo_b), tuple(back + t * (w / 2 + 0.05)), tuple(apex)][::-1])
    top = y0 + height
    beam(frame, 'iron', np.array([0.0, top - 0.1, 0.0]), np.array([0.0, top + 1.6, 0.0]), 0.05, 0.05, np.array([1.0, 0, 0]))
    frame.box('gold', np.array([-0.35, top + 1.3, -0.02]), EYE, (0.7, 0.05, 0.04))
    frame.box('gold', np.array([-0.2, top + 1.0, -0.02]), EYE, (0.4, 0.3, 0.03))


def _tower(frame: Frame, stream: Stream, t: float, h: float, roof: str) -> None:
    half = t / 2
    faces = {
        'F': WallFrame((-half, 0, half), (1, 0, 0)),
        'R': WallFrame((half, 0, half), (0, 0, -1)),
        'B': WallFrame((half, 0, -half), (-1, 0, 0)),
        'L': WallFrame((-half, 0, -half), (0, 0, 1)),
    }
    mid = t / 2
    levels = [(0.0, 8.2), (8.2, 13.4), (13.4, h)]
    for tag, wall in faces.items():
        # level 0: the west doorway and its window on the front, a slit window elsewhere
        if tag == 'F':
            door = arch_rect(mid - 1.0, mid + 1.0, 0.0, 2.55, 1.15)
            win = arch_rect(mid - 0.95, mid + 0.95, 4.6, 6.3, 1.45)
            ops0 = [door, win]
        else:
            ops0 = [arch_rect(mid - 0.3, mid + 0.3, 3.0, 4.2, 1.5)]
        _wall(frame, STONE, wall, t, levels[0][1], ops0, reveal=0.4)
        if tag == 'F':
            gothic_doorway(frame, wall, mid, 2.0, 2.55, stone=STONE, sharp=1.15, reveal=0.55)
            lancet_window(frame, wall, mid, 1.9, 4.6, 6.3, sharp=1.45, reveal=0.4, mouldings=2)
            # a niche with a figure over the window
            frame.box(STONE, wall.at(mid - 0.3, levels[0][1] - 0.9, -0.05), _axes(wall), (0.6, 0.8, 0.28))
            frame.box('plain_dark', wall.at(mid - 0.22, levels[0][1] - 0.85, 0.22), _axes(wall), (0.44, 0.68, 0.02))
            frame.box(STONE, wall.at(mid - 0.09, levels[0][1] - 0.82, 0.12), _axes(wall), (0.18, 0.5, 0.12))
            prism(frame, STONE, tuple(wall.at(mid, levels[0][1] - 0.32, 0.18)), 0.09, 0.14, sides=6)
        else:
            lancet_window(frame, wall, mid, 0.6, 3.0, 4.2, sharp=1.5, reveal=0.4, mouldings=1)
        # level 1: a clock on two faces, slit windows on the rest
        y1a, y1b = levels[1]
        wall1 = WallFrame(wall.at(0, y1a, 0), wall.right, wall.up)
        if tag in ('F', 'R'):
            _wall(frame, STONE, wall1, t, y1b - y1a, [], reveal=0.3)
            _clock(frame, wall1, mid, (y1b - y1a) * 0.5, 1.15)
        else:
            op = arch_rect(mid - 0.22, mid + 0.22, 1.4, 2.4, 1.6)
            _wall(frame, STONE, wall1, t, y1b - y1a, [op], reveal=0.3)
            lancet_window(frame, wall1, mid, 0.44, 1.4, 2.4, sharp=1.6, reveal=0.3, mouldings=1)
        # level 2: the belfry, two louvred lights on every face
        y2a, y2b = levels[2]
        wall2 = WallFrame(wall.at(0, y2a, 0), wall.right, wall.up)
        lights = [mid - 0.85, mid + 0.85]
        ops2 = [arch_rect(c - 0.5, c + 0.5, 1.0, 3.2, 1.45) for c in lights]
        _wall(frame, STONE, wall2, t, y2b - y2a, ops2, reveal=0.45)
        for c in lights:
            lancet_window(frame, wall2, c, 1.0, 1.0, 3.2, sharp=1.45, reveal=0.45, louvres=True, mouldings=2)
        # corbel table under the parapet, and a gargoyle at the middle of the face
        axes = _axes(wall2)
        top = y2b - y2a
        for k in range(int(t / 0.42)):
            frame.box(STONE, wall2.at(0.1 + k * 0.42, top - 0.55, 0.0), axes, (0.22, 0.28, 0.22 + 0.06 * (k % 2)))
        beam(frame, STONE, wall2.at(mid, top - 0.5, 0.0), wall2.at(mid, top - 0.8, 0.8), 0.2, 0.2, wall2.right)
        _crenellations(frame, wall2, t, top + 0.05)
        # stepped buttresses at the corners, one against each face
        _buttress(frame, wall, 0.38, 11.0)
        _buttress(frame, wall, t - 0.38, 11.0)
    _quoins(frame, [faces['F'], faces['B']], t, h - 0.8)
    for y in (levels[0][1], levels[1][1]):
        _string_course(frame, half, y)
    _string_course(frame, half, h - 0.4, 0.3, 0.2)
    # pinnacles on the parapet corners
    for sx in (-1, 1):
        for sz in (-1, 1):
            cx, cz = sx * (half - 0.05), sz * (half - 0.05)
            frame.box(STONE, np.array([cx - 0.28, h, cz - 0.28]), EYE, (0.56, 1.0, 0.56))
            prism(frame, STONE, (cx, h + 1.0, cz), 0.4, 1.1, sides=4, radius_top=0.03, cap=False)
    # stair turret on the north-east corner
    tx, tz = half - 0.25, -half + 0.25
    prism(frame, STONE, (tx, 0.0, tz), 0.95, h + 1.6, sides=8, cap=False)
    for y in (3.0, 7.0, 11.0, 15.0):
        frame.box('plain_dark', np.array([tx + 0.93, y, tz - 0.05]), EYE, (0.05, 0.5, 0.1))
    prism(frame, roof, (tx, h + 1.6, tz), 1.15, 2.0, sides=8, radius_top=0.03)
    # the spire stands on a low drum inside the parapet
    _spire(frame, h + 0.9, half * 0.78, 11.5, stream.child('spire'), roof)


def _lean_roof(frame: Frame, x0: float, x1: float, z0: float, z1: float, y_wall: float, y_eave: float, outward: int,
               roof: str) -> None:
    """A single-slope aisle roof: ``y_wall`` at the nave wall (side ``-outward``) falling to ``y_eave`` outside.

    The roof is a slab with a soffit, a fascia along the eave and a board across each end, so it is seen from below as well.
    """
    over, drop = 0.4, 0.14
    xa, xb = x0, x1
    xe = xb + outward * over
    ye = y_eave - over * (y_wall - y_eave) / abs(x1 - x0)
    za, zb = z0 - over, z1 + over
    above = np.array([(xa + xe) / 2, y_wall + 5.0, (za + zb) / 2])
    below = np.array([(xa + xe) / 2, ye - 5.0, (za + zb) / 2])
    facing(frame, roof, [np.array([xe, ye, zb]), np.array([xe, ye, za]), np.array([xa, y_wall, za]), np.array([xa, y_wall, zb])], above, cell=0.5)
    facing(frame, 'oak_dark', [np.array([xe, ye - drop, zb]), np.array([xe, ye - drop, za]), np.array([xa, y_wall - drop, za]),
                               np.array([xa, y_wall - drop, zb])], below, cell=1.0)
    facing(frame, 'oak_dark', [np.array([xe, ye - drop, za]), np.array([xe, ye - drop, zb]), np.array([xe, ye, zb]), np.array([xe, ye, za])],
           np.array([xe + outward * 5.0, ye, (za + zb) / 2]), cell=1.0)
    for z, sign in ((za, -1.0), (zb, 1.0)):
        facing(frame, 'oak_dark', [np.array([xe, ye - drop, z]), np.array([xa, y_wall - drop, z]), np.array([xa, y_wall, z]), np.array([xe, ye, z])],
               np.array([(xa + xe) / 2, ye, z + sign * 5.0]), cell=1.0)


def _paving(frame: Frame, half_width: float, z_east: float, z_west: float, margin: float = 2.4) -> None:
    """A flagstone floor under a church and a paved walk ``margin`` metres wide round it, on a low plinth.

    ``half_width`` is half the width across the aisles, and ``z_east`` and ``z_west`` the ends of the building along z.
    """
    x0, x1 = -half_width - margin, half_width + margin
    z0, z1 = z_east - margin, z_west + margin
    top = 0.1
    frame.box('flagstone', np.array([x0, -1.2, z0]), np.eye(3), (x1 - x0, 1.2 + top, z1 - z0), cell=2.0, faces='xXyYzZ')
    frame.box('stone_dark', np.array([x0 - 0.1, -1.2, z0 - 0.1]), np.eye(3), (x1 - x0 + 0.2, 1.2 + top - 0.02, z1 - z0 + 0.2), cell=2.0, faces='xXzZ')


def church_proportions(size: tuple[float, float]) -> tuple[float, float]:
    """The nave length and tower height of a church whose footprint is ``size`` (width, length) metres; (14, 34) gives 17 and 19.5."""
    return max(5.0, size[1] * 0.72 - 7.5), 12.0 + 7.5 * max(0.5, min(1.4, size[0] / 14.0))


def church_origin(position: tuple[float, float], angle: float, nave_l: float = 17.0) -> tuple[float, float]:
    """Where the west tower stands for a church whose footprint is centred on ``position``.

    The tower is at the origin of ``build_church`` and the building runs ``nave_l + 7.5`` metres
    toward the chancel, so the origin sits half that length from the centre, toward the west front.
    """
    reach = (nave_l + 7.5) / 2.0
    return (position[0] + math.sin(angle) * reach, position[1] + math.cos(angle) * reach)


def build_church(frame: Frame, stream: Stream, *, roof: str = 'roof_slate', nave_l: float = 17.0,
                 tower_h: float = 19.5) -> None:
    """The west tower stands on the origin, facing +z; the nave, aisles and chancel run to -z."""
    t = 6.4
    nave_w, aisle_w = t, 2.9
    half = t / 2
    nave_h, aisle_h = 8.6, 4.5
    z_w, z_e = -half, -half - nave_l
    ch_l, ch_w, ch_h = 7.5, 5.0, 6.6
    z_ce = z_e - ch_l
    _tower(frame, stream, t, tower_h, roof)

    # --- nave: long walls (mostly hidden by the aisles) with clerestory windows above the aisle roofs
    for side in (-1, 1):
        x = side * nave_w / 2
        wall = WallFrame((x, 0, z_w), (0, 0, -1)) if side > 0 else WallFrame((x, 0, z_e), (0, 0, 1))
        length = nave_l
        bays = 5
        pitch = length / bays
        centres = [pitch * (k + 0.5) for k in range(bays)]
        ops = [arch_rect(c - 0.5, c + 0.5, 5.9, 6.7, 1.5) for c in centres]
        _wall(frame, RUBBLE, wall, length, nave_h, ops, reveal=0.4)
        for c in centres:
            lancet_window(frame, wall, c, 1.0, 5.9, 6.7, sharp=1.5, reveal=0.4, mouldings=1)
        for k in range(bays + 1):
            _buttress(frame, wall, min(max(pitch * k, 0.3), length - 0.3), 7.0, stages=2, width=0.6, reach=0.55)
    # --- aisles: outer wall with lancets between buttresses, a lean-to roof and a west wall
    for side in (-1, 1):
        x0, x1 = side * nave_w / 2, side * (nave_w / 2 + aisle_w)
        outer = WallFrame((x1, 0, z_w), (0, 0, -1)) if side > 0 else WallFrame((x1, 0, z_e), (0, 0, 1))
        bays = 5
        pitch = nave_l / bays
        centres = [pitch * (k + 0.5) for k in range(bays)]
        ops = [arch_rect(c - 0.65, c + 0.65, 1.0, 2.9, 1.3) for c in centres]
        _wall(frame, RUBBLE, outer, nave_l, aisle_h, ops, reveal=0.45)
        for c in centres:
            lancet_window(frame, outer, c, 1.3, 1.0, 2.9, sharp=1.3, reveal=0.45, mouldings=2)
        for k in range(bays + 1):
            _buttress(frame, outer, min(max(pitch * k, 0.4), nave_l - 0.4), aisle_h - 0.4, stages=3)
        _lean_roof(frame, x0, x1, z_e, z_w, 5.3, aisle_h, side, roof)
        # the aisle's west wall faces +z
        if side > 0:
            fw = WallFrame((half, 0, z_w), (1, 0, 0))
        else:
            fw = WallFrame((-half - aisle_w, 0, z_w), (1, 0, 0))
        _wall(frame, RUBBLE, fw, aisle_w, aisle_h, [arch_rect(aisle_w / 2 - 0.45, aisle_w / 2 + 0.45, 1.2, 2.8, 1.35)],
                   reveal=0.4)
        lancet_window(frame, fw, aisle_w / 2, 0.9, 1.2, 2.8, sharp=1.35, reveal=0.4, mouldings=1)
    # --- the porch on the south aisle
    porch_z = z_w - nave_l * 0.35
    px = nave_w / 2 + aisle_w
    pw, pd, ph = 3.2, 2.8, 3.6
    pf = WallFrame((px + pd, 0, porch_z + pw / 2), (0, 0, -1))
    ops = [arch_rect(pw / 2 - 0.9, pw / 2 + 0.9, 0.0, 2.2, 1.2)]
    _wall(frame, RUBBLE, pf, pw, ph, ops, reveal=0.4)
    gothic_doorway(frame, pf, pw / 2, 1.8, 2.2, sharp=1.2, reveal=0.5)
    for o_pt, right in (((px, 0, porch_z + pw / 2), (1, 0, 0)), ((px + pd, 0, porch_z - pw / 2), (-1, 0, 0))):
        _wall(frame, RUBBLE, WallFrame(o_pt, right), pd, ph, [], reveal=0.3)
    gable_roof(frame, tile=roof, edge='oak_dark', x0=px, x1=px + pd, z_back=porch_z - pw / 2, z_front=porch_z + pw / 2,
               y_eave=ph, ridge_axis='x', pitch=48, eave_over=0.3, gable_over=0.25, thick=0.1,
               ridge_cap='roof_slate_ridge', cell=0.5)
    for front in (True, False):
        gable_infill(frame, plaster=RUBBLE, timber='oak_dark', x0=px, x1=px + pd, z_back=porch_z - pw / 2, z_front=porch_z + pw / 2,
                     y_eave=ph, ridge_axis='x', pitch=48, front=front, stream=stream.child('porch', int(front)), framed=False)
    # --- nave and chancel roofs
    gable_roof(frame, tile=roof, edge='oak_dark', x0=-nave_w / 2, x1=nave_w / 2, z_back=z_e, z_front=z_w, y_eave=nave_h,
               ridge_axis='z', pitch=47, eave_over=0.45, gable_over=0.25, thick=0.14, ridge_cap='roof_slate_ridge', cell=0.7)
    # --- the east wall of the nave, above and beside the chancel, and of each aisle
    _wall(frame, RUBBLE, WallFrame((nave_w / 2, 0, z_e), (-1, 0, 0)), nave_w, nave_h, [], reveal=0.3)
    for side in (-1, 1):
        start = nave_w / 2 + aisle_w if side > 0 else -nave_w / 2
        _wall(frame, RUBBLE, WallFrame((start, 0, z_e), (-1, 0, 0)), aisle_w, aisle_h, [], reveal=0.3)
    # --- chancel
    cw = WallFrame((ch_w / 2, 0, z_e), (0, 0, -1))
    ccw = WallFrame((-ch_w / 2, 0, z_ce), (0, 0, 1))
    bays = 3
    pitch = ch_l / bays
    for wall in (cw, ccw):
        centres = [pitch * (k + 0.5) for k in range(bays)]
        ops = [arch_rect(c - 0.55, c + 0.55, 1.4, 3.3, 1.35) for c in centres]
        _wall(frame, RUBBLE, wall, ch_l, ch_h, ops, reveal=0.4)
        for c in centres:
            lancet_window(frame, wall, c, 1.1, 1.4, 3.3, sharp=1.35, reveal=0.4, mouldings=1)
        for k in range(bays + 1):
            _buttress(frame, wall, min(max(pitch * k, 0.3), ch_l - 0.3), ch_h - 0.6, stages=2)
    east = WallFrame((ch_w / 2, 0, z_ce), (-1, 0, 0))
    east_ops = [arch_rect(ch_w / 2 - 1.0, ch_w / 2 + 1.0, 1.6, 3.8, 1.5)]
    _wall(frame, RUBBLE, east, ch_w, ch_h, east_ops, reveal=0.5)
    lancet_window(frame, east, ch_w / 2, 2.0, 1.6, 3.8, sharp=1.5, reveal=0.5, mouldings=3)
    gable_roof(frame, tile=roof, edge='oak_dark', x0=-ch_w / 2, x1=ch_w / 2, z_back=z_ce, z_front=z_e, y_eave=ch_h,
               ridge_axis='z', pitch=47, eave_over=0.4, gable_over=0.25, thick=0.12, ridge_cap='roof_slate_ridge', cell=0.6)
    # chancel and nave gables over the east end of the nave
    gable_infill(frame, plaster=RUBBLE, timber='oak_dark', x0=-ch_w / 2, x1=ch_w / 2, z_back=z_ce, z_front=z_e, y_eave=ch_h,
                 ridge_axis='z', pitch=47, front=False, stream=stream.child('ce'), framed=False)
    gable_infill(frame, plaster=RUBBLE, timber='oak_dark', x0=-nave_w / 2, x1=nave_w / 2, z_back=z_e, z_front=z_w,
                 y_eave=nave_h, ridge_axis='z', pitch=47, front=False, stream=stream.child('ne'), framed=False)
    _paving(frame, half + aisle_w, z_ce, half)
    weathering = frame.weathering
    if weathering is not None:
        weathering.set_roof(0.0, nave_h, nave_h + 4.5, (z_e, z_w), 2)
