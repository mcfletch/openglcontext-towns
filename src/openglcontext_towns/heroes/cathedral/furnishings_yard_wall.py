"""The close wall: three bays of limewashed rubble, a buttress pier, the gate under its arch and a postern.

Every model is drawn in the wall's own frame: its length along x, the centre line of the wall on the plane ``z = 0`` and the outside toward
+z, the ground at ``y = 0``. The wall is 0.5 m thick and 2.8 m high to the top of its coping, a plinth of bare stone 0.5 m high under lime
wash, a coping of three slabs a bay that overhangs the faces by 6 cm. The gate has two piers 1.0 m wide and 0.9 m deep, a loosely Gothic arch
2.6 m between its jambs with 13 voussoirs, a limewashed spandrel under a coping, a silver crescent over the keystone and iron pintles on the jambs
for the leaves. The postern is a bay 2.6 m long with a door 1.0 m wide under a pointed arch of dressed stone.
"""
from __future__ import annotations

import math

import numpy as np

from openglcontext_towns.frame import Frame
from openglcontext_towns.heroes.cathedral.arches import Arch
from openglcontext_towns.heroes.cathedral.pieces import piece
from openglcontext_towns.heroes.cathedral.yard_sizes import GATE_REACH, WALL_HEIGHT, WALL_THICK, YARD_SIZES
from openglcontext_towns.heroes.furnishings_base import face, obox
from openglcontext_towns.heroes.furnishings_workshop_shapes import ellipsoid, tube
from openglcontext_towns.heroes.yard_shapes import board
from openglcontext_towns.leafcards import card_uv
from openglcontext_towns.rng import Stream

__all__ = ['PLINTH', 'COPING', 'GATE_ARCH', 'POSTERN_ARCH']

HALF = WALL_THICK / 2.0
#: The plinth's height, the coping's thickness and how far it overhangs the faces.
PLINTH, COPING, OVERHANG = 0.5, 0.1, 0.06
#: The gate's arch: 2.6 m between jambs, springing at 2.2 m and rising a metre; the postern's: 1 m, springing at 1.85 m and rising 0.4 m.
GATE_ARCH = Arch(0.0, 2.6, 2.2, 1.0)
POSTERN_ARCH = Arch(0.0, 1.0, 1.85, 0.4)


def _front(f: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z: float, *, flip: bool = False) -> None:
    """A wall face from ``x0`` to ``x1`` and ``y0`` to ``y1`` at depth ``z``; it faces +z, or -z with ``flip``."""
    corners = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
    if flip:
        corners = [corners[1], corners[0], corners[3], corners[2]]
    f.quad(material, *corners, cell=10.0, u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))


def _both(f: Frame, material: str, x0: float, x1: float, y0: float, y1: float, z: float = HALF) -> None:
    """The same face on the outside (+z) and the inside (-z) of the wall."""
    _front(f, material, x0, x1, y0, y1, z)
    _front(f, material, x0, x1, y0, y1, -z, flip=True)


def _coping(f: Frame, x0: float, x1: float, top: float) -> None:
    """Slabs of coping about a metre long laid along the top from ``x0`` to ``x1`` with a finger's gap between them."""
    count = max(1, round((x1 - x0) / 1.0))
    width = (x1 - x0) / count
    for k in range(count):
        a, b = x0 + k * width + 0.005, x0 + (k + 1) * width - 0.005
        obox(f, 'coping_stone', np.array([(a + b) / 2.0, top - COPING / 2.0, 0.0]), np.eye(3), ((b - a) / 2.0, COPING / 2.0, HALF + OVERHANG),
             bevel=0.012 if f.detail == 0 else 0.0, grain=0)


def _plinth(f: Frame, x0: float, x1: float) -> None:
    """The bare stone plinth under the lime wash, 3 cm proud of the face on both sides."""
    board(f, 'well_stone', (x0, 0.0, -HALF - 0.03), (x1, PLINTH, HALF + 0.03), grain=0)
    if f.detail == 0:
        board(f, 'coping_stone', (x0, PLINTH, -HALF - 0.035), (x1, PLINTH + 0.05, HALF + 0.035), grain=0)


def _quoins(f: Frame, x_corner: float, z_corner: float, y0: float, courses: int, height: float, *, long: float = 0.26, short: float = 0.14) -> None:
    """Dressed corner stones of a square shaft, a course ``height`` metres tall each, alternately long on the x face and long on the z face, 1.2 cm proud.

    ``x_corner`` and ``z_corner`` are the corner's coordinates; the stones run inward from it.
    """
    sx, sz = math.copysign(1.0, x_corner), math.copysign(1.0, z_corner)
    for k in range(courses):
        a, b = (long, short) if k % 2 == 0 else (short, long)
        xs = sorted((x_corner + sx * 0.012, x_corner - sx * a))
        zs = sorted((z_corner + sz * 0.012, z_corner - sz * b))
        board(f, 'coping_stone', (xs[0], y0 + k * height, zs[0]), (xs[1], y0 + (k + 1) * height - 0.012, zs[1]), grain=1)


def _hip(f: Frame, x0: float, x1: float, z0: float, z1: float, y: float, height: float) -> None:
    """A four-sided pyramid of coping stone over the rectangle ``x0`` to ``x1`` by ``z0`` to ``z1``, its base at ``y``."""
    apex = np.array([(x0 + x1) / 2.0, y + height, (z0 + z1) / 2.0])
    corners = [np.array([x0, y, z0]), np.array([x1, y, z0]), np.array([x1, y, z1]), np.array([x0, y, z1])]
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        centre = (a + b) / 2.0
        face(f, 'coping_stone', [a, b, apex], np.array([centre[0] - apex[0], 0.3, centre[2] - apex[2]]))


def _bay(f: Frame, variant: str) -> None:
    """A bay 3 m long: plinth, lime wash above it, coping; ``b`` has the wash rubbed through to the stone and ``c`` has ivy on its outside."""
    top = WALL_HEIGHT
    x0, x1 = -1.5, 1.5
    if f.detail >= 2:
        board(f, 'limewash', (x0, 0.0, -HALF), (x1, top, HALF), grain=0)
        return
    _plinth(f, x0, x1)
    _both(f, 'limewash', x0, x1, PLINTH + (0.05 if f.detail == 0 else 0.0), top - COPING)
    board(f, 'limewash', (x0, top - COPING - 0.01, -HALF), (x1, top - COPING, HALF), grain=0)
    _coping(f, x0, x1, top)
    if f.detail >= 1:
        return
    stream = Stream('yard-bay', variant)
    for side in (1.0, -1.0):
        for k in range(3):
            s = stream.child('moss', side, k)
            x = s.uniform(x0 + 0.3, x1 - 0.3)
            ellipsoid(f, 'moss_green', (x, PLINTH + 0.02, side * (HALF + 0.032)), (s.uniform(0.12, 0.25), 0.07, 0.006), count=6, rows=3, axes=np.eye(3))
    if variant == 'b':
        # a patch where the wash has come off and the rubble shows
        patch = [(-0.55, 0.9), (-0.1, 0.78), (0.35, 0.95), (0.6, 1.5), (0.2, 1.95), (-0.35, 2.0), (-0.7, 1.5)]
        f.polygon('stone_rubble', [(x, y, HALF + 0.004) for x, y in patch], u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))
        f.polygon('stone_rubble', [(x, y, -HALF - 0.004) for x, y in reversed(patch)], u_axis=(-1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))
    if variant == 'c':
        uv = card_uv('ivy')
        for k in range(6):
            s = stream.child('ivy', k)
            cx, cy, size = -1.0 + 0.4 * k + s.uniform(-0.05, 0.05), s.uniform(0.9, 2.1), s.uniform(0.6, 0.8)
            f.quad('clump_ivy', (cx - size / 2, cy - size / 2, HALF + 0.03), (cx + size / 2, cy - size / 2, HALF + 0.03), (cx + size / 2, cy + size / 2, HALF + 0.03),
                   (cx - size / 2, cy + size / 2, HALF + 0.03), uv=uv, cell=10.0, shade=(0.0, 1.0, 0.0))


@piece('yard_wall_bay_a', YARD_SIZES['yard_wall_bay_a'], 'three metres of the close wall: limewashed rubble 2.8 m high on a bare stone plinth under three slabs of coping', kind='wall', budget=900, tags=('wall',))
def wall_bay_a(f: Frame) -> None:
    """A plain bay with a little moss on its plinth."""
    _bay(f, 'a')


@piece('yard_wall_bay_b', YARD_SIZES['yard_wall_bay_b'], 'a bay of the close wall where the lime wash has rubbed off and the rubble shows through', kind='wall', budget=900, tags=('wall',))
def wall_bay_b(f: Frame) -> None:
    """A bay with a patch of bare stone on each face."""
    _bay(f, 'b')


@piece('yard_wall_bay_c', YARD_SIZES['yard_wall_bay_c'], 'a bay of the close wall with ivy climbing its outside face', kind='wall', budget=1200, tags=('wall',))
def wall_bay_c(f: Frame) -> None:
    """A bay with six cards of ivy on its outside face."""
    _bay(f, 'c')


@piece('yard_wall_pier', YARD_SIZES['yard_wall_pier'], 'a buttress pier 0.8 m square and 3.3 m high at the corners and every second joint of the wall: a stone plinth, lime-washed shaft, a stepped cap and a pyramid', kind='wall', budget=1100,
       tags=('wall',))
def wall_pier(f: Frame) -> None:
    """A pier 0.9 m square at its foot and cap, standing 0.15 m proud of the wall's faces."""
    if f.detail >= 2:
        board(f, 'limewash', (-0.4, 0.0, -0.4), (0.4, 3.0, 0.4), grain=1)
        _hip(f, -0.45, 0.45, -0.45, 0.45, 3.0, 0.3)
        return
    board(f, 'well_stone', (-0.45, 0.0, -0.45), (0.45, 0.55, 0.45), grain=1)
    board(f, 'coping_stone', (-0.46, 0.55, -0.46), (0.46, 0.62, 0.46), grain=0)
    board(f, 'limewash', (-0.39, 0.62, -0.39), (0.39, 2.82, 0.39), grain=1)
    board(f, 'coping_stone', (-0.47, 2.82, -0.47), (0.47, 2.9, 0.47), grain=0)
    board(f, 'coping_stone', (-0.4, 2.9, -0.4), (0.4, 2.96, 0.4), grain=0)
    _hip(f, -0.4, 0.4, -0.4, 0.4, 2.96, 0.34)
    if f.detail == 0:
        for sx, sz in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            _quoins(f, sx * 0.39, sz * 0.39, 0.62, 5, 0.44)
        for side in (-1.0, 1.0):
            ellipsoid(f, 'moss_green', (side * 0.1, 0.62, side * 0.4), (0.18, 0.1, 0.01), count=6, rows=3, axes=np.eye(3))


def _voussoirs(f: Frame, arch: Arch, count: int, thick: float, depth: float, *, material: str = 'coping_stone', keystone: float = 0.0) -> None:
    """Dressed blocks round an arch: ``count`` blocks ``thick`` deep from the intrados outward, each the wall's ``depth`` through, the middle one ``keystone`` taller."""
    points = arch.points(count // 2 + 3)
    # sample the intrados evenly by arc length, springing to springing, and set a block at each of ``count`` midpoints
    path = np.array(points)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    stops = np.linspace(0.0, cum[-1], count + 1)
    xs = np.interp(stops, cum, path[:, 0])
    ys = np.interp(stops, cum, path[:, 1])
    for k in range(count):
        a, b = np.array([xs[k], ys[k]]), np.array([xs[k + 1], ys[k + 1]])
        mid = (a + b) / 2.0
        along = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-along[1], along[0]])
        if normal[1] < 0:
            normal = -normal
        length = float(np.linalg.norm(b - a))
        grow = thick + (keystone if k == count // 2 else 0.0)
        centre = mid + normal * grow / 2.0
        axes = np.stack([np.array([along[0], along[1], 0.0]), np.array([normal[0], normal[1], 0.0]), np.array([0.0, 0.0, 1.0])])
        obox(f, material, np.array([centre[0], centre[1], 0.0]), axes, (length / 2.0 * 0.985, grow / 2.0, depth / 2.0), bevel=0.008 if f.detail == 0 else 0.0, grain=0)


def _spandrel(f: Frame, arch: Arch, grow: float, top: float, z: float = HALF) -> None:
    """The lime-washed wall above an arch's outer ring up to ``top``, on both faces."""
    outer = arch.offset(grow)
    pts = outer.points(10)
    for (xa, ya), (xb, yb) in zip(pts, pts[1:], strict=False):
        if xb - xa < 1e-6:
            continue
        for side in (1.0, -1.0):
            corners = [(xa, ya, side * z), (xb, yb, side * z), (xb, top, side * z), (xa, top, side * z)]
            if side < 0:
                corners = [corners[1], corners[0], corners[3], corners[2]]
            f.quad('limewash', *corners, cell=10.0, u_axis=(1.0, 0.0, 0.0), v_up=(0.0, 1.0, 0.0))


@piece('yard_gate', YARD_SIZES['yard_gate'], 'the close gate: two limewashed piers with stepped caps either side of a stone arch 2.6 m clear, a spandrel under coping with a silver crescent over the keystone, iron pintles for the leaves',
       kind='gate', budget=5200, tags=('wall', 'gate'))
def gate(f: Frame) -> None:
    """The gate's structure without its leaves: the arch springs at 2.2 m and crowns at 3.2 m."""
    reach = GATE_REACH['yard_gate']
    jamb = reach - 1.0
    top = 3.9
    arch = GATE_ARCH
    for sx in (-1.0, 1.0):
        x0, x1 = (jamb, reach) if sx > 0 else (-reach, -jamb)
        if f.detail >= 2:
            board(f, 'limewash', (x0, 0.0, -0.45), (x1, top, 0.45), grain=1)
            continue
        board(f, 'well_stone', (x0 - 0.03, 0.0, -0.48), (x1 + 0.03, 0.55, 0.48), grain=1)
        board(f, 'limewash', (x0, 0.55, -0.45), (x1, top, 0.45), grain=1)
        board(f, 'coping_stone', (x0 - 0.05, top, -0.5), (x1 + 0.05, top + 0.1, 0.5), grain=0)
        _hip(f, x0 - 0.03, x1 + 0.03, -0.47, 0.47, top + 0.1, 0.42)
        if f.detail == 0:
            xo = x1 if sx > 0 else x0
            for sz in (-1.0, 1.0):
                _quoins(f, xo, sz * 0.45, 0.55, 8, 0.4, long=0.26, short=0.15)
    if f.detail >= 2:
        board(f, 'limewash', (-jamb, 2.2, -HALF), (jamb, top - 0.1, HALF), grain=0)
        board(f, 'limewash', (-jamb, 3.0, -HALF), (jamb, 3.2, HALF), grain=0)
        return
    _voussoirs(f, arch, 13 if f.detail == 0 else 7, 0.22, WALL_THICK, keystone=0.06)
    _spandrel(f, arch, 0.22, top - 0.1)
    board(f, 'limewash', (-jamb, 2.2, -HALF), (-jamb + 0.02, top - 0.1, HALF), grain=1)
    board(f, 'coping_stone', (-jamb, top - 0.1, -HALF - OVERHANG), (jamb, top, HALF + OVERHANG), grain=0)
    # the threshold stone and the jambs' dressed reveals
    board(f, 'flagstone', (-jamb, 0.0, -0.4), (jamb, 0.035, 0.4), grain=0)
    for sx in (-1.0, 1.0):
        board(f, 'coping_stone', (sx * jamb - (0.02 if sx > 0 else -0.0), 0.0, -HALF), (sx * jamb + (0.0 if sx > 0 else 0.02), 2.2, HALF), grain=1)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            for y in (0.45, 1.85):
                board(f, 'iron', (sx * jamb - (0.1 if sx > 0 else 0.0), y, 0.16), (sx * jamb + (0.0 if sx > 0 else 0.1), y + 0.05, 0.24), grain=0)
                board(f, 'iron', (sx * jamb - (0.04 if sx > 0 else 0.0), y - 0.03, 0.18), (sx * jamb + (0.0 if sx > 0 else 0.04), y + 0.08, 0.22), grain=1)
    # a silver crescent over the keystone, the horns up
    crescent = [(0.16 * math.cos(t), 3.58 + 0.16 * math.sin(t), HALF + 0.03) for t in np.linspace(math.radians(200), math.radians(340), 11)]
    crescent = [(-p[0], 3.45 - (p[1] - 3.58) + 0.12, p[2]) for p in crescent]
    tube(f, 'steel_bright', crescent, [0.006, 0.014, 0.02, 0.026, 0.03, 0.032, 0.03, 0.026, 0.02, 0.014, 0.006], count=6 if f.detail == 0 else 4)
    if f.detail == 0:
        tube(f, 'steel_bright', [(p[0], p[1], -p[2]) for p in crescent], [0.006, 0.014, 0.02, 0.026, 0.03, 0.032, 0.03, 0.026, 0.02, 0.014, 0.006], count=6)
        for sx in (-1.0, 1.0):
            ellipsoid(f, 'moss_green', (sx * (jamb + 0.4), 0.58, 0.455), (0.2, 0.09, 0.01), count=6, rows=3, axes=np.eye(3))


@piece('yard_wall_postern', YARD_SIZES['yard_wall_postern'], 'a postern in the close wall: a doorway 1 m wide under a pointed arch of dressed stone, stone jambs and a limewashed face', kind='gate', budget=2500, tags=('wall', 'gate'))
def postern(f: Frame) -> None:
    """A bay 2.6 m long with a doorway 1.0 m wide and 1.85 m to its springing, crowning at 2.25 m, with a sill stone."""
    top = WALL_HEIGHT
    reach = GATE_REACH['yard_wall_postern']
    jamb = POSTERN_ARCH.span / 2.0
    surround = 0.2
    if f.detail >= 2:
        for x0, x1 in ((-reach, -jamb), (jamb, reach)):
            board(f, 'limewash', (x0, 0.0, -HALF), (x1, top, HALF), grain=0)
        board(f, 'limewash', (-jamb, 2.3, -HALF), (jamb, top, HALF), grain=0)
        return
    for x0, x1 in ((-reach, -jamb - surround), (jamb + surround, reach)):
        _plinth(f, x0, x1)
        _both(f, 'limewash', x0, x1, PLINTH + (0.05 if f.detail == 0 else 0.0), top - COPING)
    _spandrel(f, POSTERN_ARCH, surround, top - COPING)
    for sx in (-1.0, 1.0):
        x0, x1 = (jamb, jamb + surround) if sx > 0 else (-jamb - surround, -jamb)
        for k in range(5 if f.detail == 0 else 2):
            height = 1.85 / (5 if f.detail == 0 else 2)
            w = surround + (0.07 if k % 2 == 0 else 0.0)
            xa, xb = (x0, x0 + w) if sx > 0 else (x1 - w, x1)
            board(f, 'coping_stone', (xa, k * height, -HALF - 0.02), (xb, (k + 1) * height - 0.01, HALF + 0.02), grain=1)
        board(f, 'limewash', (x0, 0.0, -HALF), (x1, 0.0, HALF), grain=1)
    _voussoirs(f, POSTERN_ARCH, 9 if f.detail == 0 else 5, surround, WALL_THICK + 0.04, keystone=0.05)
    board(f, 'limewash', (-reach, top - COPING - 0.01, -HALF), (reach, top - COPING, HALF), grain=0)
    board(f, 'coping_stone', (-jamb, 0.0, -HALF), (-jamb + 0.01, 1.85, HALF), grain=1)
    board(f, 'coping_stone', (-jamb, 0.0, -0.3), (jamb, 0.045, 0.3), grain=0)
    _coping(f, -reach, reach, top)
    if f.detail == 0:
        for sx in (-1.0, 1.0):
            for y in (0.4, 1.6):
                board(f, 'iron', (sx * jamb - (0.08 if sx > 0 else 0.0), y, 0.14), (sx * jamb + (0.0 if sx > 0 else 0.08), y + 0.04, 0.2), grain=0)
